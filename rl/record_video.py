"""Draw replay videos of scored episodes, or watch an agent live in a window.

Videos are made with `evaluate.py --record crashes` or `--record all`, which
replays the scored layouts here, so every video is an episode in the score. To
watch instead, with nothing saved:
    python -m rl.record_video --watch                  # newest run, layouts 0, 1, 2
    python -m rl.record_video runs/<run> --watch --seed 11 --episodes 1

Videos land in `<run folder>/videos/` named by layout, outcome and reward, like
`layout-00_finished_19.27.mp4` or `layout-11_crashed_1.62.mp4`, replacing any
earlier video of the same layout. Each has a
caption of the decision being carried out: its action, the reward from the decision
before it, and the running total. The last frame holds so the ending can be read.
Below the road is a panel of what the model saw for that same decision. For numbers,
that's the exact values it was given, what they mean, and a map drawn only from
them. For images, it's the frames themselves. For DQN, a last panel shows its Q-value
for each action and how its prediction compares with the target training aims for.
Nothing is trained here, so that target is only worked out to be shown.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import highway_env
import imageio
import numpy as np
import torch
from highway_env.road.lane import AbstractLane
from PIL import Image, ImageDraw, ImageFont

import config
from rl.evaluate import FixedLayouts, latest_run, load_best, trained_env_id, trained_reward

gym.register_envs(highway_env)

CAPTION_FONT = ImageFont.load_default(size=14)
PANEL_FONT = ImageFont.load_default(size=12)
PANEL_BACKGROUND = (20, 20, 24)
PANEL_TEXT = (230, 230, 230)
PANEL_FADED = (120, 120, 130)
YOUR_CAR = (80, 220, 120)
OTHER_CAR = (90, 170, 255)
TITLE_HEIGHT = 22
ROW_HEIGHT = 16
MAP_HEIGHT = 64
MAP_METRES = (-20, 200)  # the most it can see: a little behind, up to 200 m ahead


class FrameCollector:
    """Keeps every simulated frame, not just the one after each decision.

    highway-env calls `_capture_frame` on this for the frames between decisions.
    """

    def __init__(self, env):
        self.env = env
        self.frames = []
        self.caption = ""
        self.panel = None
        self.q_panel = None
        env.unwrapped.set_record_video_wrapper(self)

    def _capture_frame(self) -> None:
        frame = Image.fromarray(self.env.render())
        draw = ImageDraw.Draw(frame)
        draw.text((8, 6), self.caption, font=CAPTION_FONT, fill="white", stroke_width=2, stroke_fill="black")
        panels = [] if self.q_panel is None else [self.q_panel]
        self.frames.append(np.vstack([np.asarray(frame), self.panel, *panels]))


def _car_meaning(car: dict) -> str:
    """Put one decoded row of the observation into words."""
    side = round(car["y"] / AbstractLane.DEFAULT_WIDTH)
    lane = "same lane"
    if side:
        lane = f"{abs(side)} lane{'s' if abs(side) > 1 else ''} {'right' if side > 0 else 'left'}"
    where = "ahead" if car["x"] >= 0 else "behind"
    return f"{abs(car['x']):.0f} m {where}, {lane}, {car['vx']:+.0f} m/s vs you"


def _draw_map(draw: ImageDraw.ImageDraw, top: int, width: int, cars: list[dict], lanes: int) -> None:
    """Draw the road using only the observation, so unseen cars are simply missing."""
    lane_height = (MAP_HEIGHT - ROW_HEIGHT) / lanes
    low, high = MAP_METRES

    def to_pixel(x: float, y: float) -> tuple[float, float]:
        along = 24 + (x - low) / (high - low) * (width - 48)
        return along, top + (y / AbstractLane.DEFAULT_WIDTH + 0.5) * lane_height

    road_bottom = top + lanes * lane_height
    for lane in range(lanes + 1):
        y = top + lane * lane_height
        draw.line((24, y, width - 24, y), fill=PANEL_FADED)
    for metres in range(0, high + 1, 50):
        x, _ = to_pixel(metres, 0)
        draw.line((x, top, x, road_bottom), fill=(50, 50, 58))
        draw.text((x, road_bottom + 1), f"{metres} m", font=PANEL_FONT, fill=PANEL_FADED, anchor="ma")

    you = cars[0]
    for number, car in enumerate(cars):
        if not car["presence"]:
            continue
        x, y = to_pixel(0, you["y"]) if number == 0 else to_pixel(car["x"], you["y"] + car["y"])
        draw.rectangle((x - 7, y - 4, x + 7, y + 4), fill=YOUR_CAR if number == 0 else OTHER_CAR)
        if number:
            draw.text((x, y), str(number), font=PANEL_FONT, fill="black", anchor="mm")


def _table_panel(env, obs: np.ndarray, width: int, title: str) -> Image.Image:
    """Show a table of numbers: one row per car, with one column per feature."""
    observation_type = env.unwrapped.observation_type
    features = observation_type.features
    # Only these settings can be turned back into metres and speeds.
    decodable = (
        observation_type.normalize
        and not observation_type.absolute
        and {"presence", "x", "y", "vx"} <= set(features)
    )
    ranges = observation_type.features_range if decodable else {}
    cars = [
        {
            name: np.interp(value, (-1, 1), ranges[name]) if name in ranges else value
            for name, value in zip(features, row)
        }
        for row in obs
    ]
    lanes = env.unwrapped.config["lanes_count"]

    table_bottom = TITLE_HEIGHT + ROW_HEIGHT * (len(obs) + 1)
    height = table_bottom + (MAP_HEIGHT + 6 if decodable else 0)
    panel = Image.new("RGB", (width, height + height % 2), PANEL_BACKGROUND)
    draw = ImageDraw.Draw(panel)
    draw.text((8, 4), title, font=PANEL_FONT, fill=PANEL_TEXT)

    columns = [52 + index * 54 for index in range(len(features))]
    meaning_column = columns[-1] + 56
    draw.text((8, TITLE_HEIGHT), "row", font=PANEL_FONT, fill=PANEL_FADED)
    for x, name in zip(columns, features):
        draw.text((x, TITLE_HEIGHT), name, font=PANEL_FONT, fill=PANEL_FADED)
    if decodable:
        draw.text((meaning_column, TITLE_HEIGHT), "what that means", font=PANEL_FONT, fill=PANEL_FADED)

    for number, (row, car) in enumerate(zip(obs, cars)):
        y = TITLE_HEIGHT + ROW_HEIGHT * (number + 1)
        seen = row[0] != 0
        colour = YOUR_CAR if number == 0 else PANEL_TEXT if seen else PANEL_FADED
        draw.text((8, y), "you" if number == 0 else f"car {number}", font=PANEL_FONT, fill=colour)
        for x, value in zip(columns, row):
            draw.text((x, y), f"{value:+.2f}", font=PANEL_FONT, fill=colour)
        if decodable:
            if number == 0:
                lane = round(car["y"] / AbstractLane.DEFAULT_WIDTH) + 1
                meaning = f"lane {lane} of {lanes}, {car['vx']:.0f} m/s"
            else:
                meaning = _car_meaning(car) if seen else "empty slot"
            draw.text((meaning_column, y), meaning, font=PANEL_FONT, fill=colour)

    if decodable:
        _draw_map(draw, table_bottom + 4, width, cars, lanes)
    return panel


def _image_panel(obs: np.ndarray, width: int, title: str) -> Image.Image:
    """Show image layers side by side. highway-env stores them as (stack, width, height)."""
    tile_width = width // len(obs)
    tiles = []
    for layer in obs:
        low, high = layer.min(), layer.max()
        pixels = layer if obs.dtype == np.uint8 else (layer - low) / max(high - low, 1e-6) * 255
        tile = Image.fromarray(pixels.T.astype(np.uint8))
        tile_height = max(tile.height * tile_width // tile.width, 1)
        tiles.append(tile.resize((tile_width, tile_height), Image.Resampling.NEAREST))

    height = TITLE_HEIGHT + tiles[0].height
    panel = Image.new("RGB", (width, height + height % 2), PANEL_BACKGROUND)
    ImageDraw.Draw(panel).text((8, 4), title, font=PANEL_FONT, fill=PANEL_TEXT)
    for index, tile in enumerate(tiles):
        panel.paste(tile.convert("RGB"), (index * tile_width, TITLE_HEIGHT))
    return panel


def _observation_panel(env, obs: np.ndarray, action: int, step: int) -> np.ndarray:
    """Draw what the model was given for one decision, and what it chose."""
    name = env.unwrapped.action_type.actions[action]
    title = f"What the model saw at decision {step}, and chose {name}"
    width = env.unwrapped.config["screen_width"]
    if hasattr(env.unwrapped.observation_type, "features") and obs.ndim == 2:
        panel = _table_panel(env, obs, width, title)
    else:
        panel = _image_panel(obs, width, title)
    return np.asarray(panel)


def _q_values(model, network, obs: np.ndarray) -> np.ndarray:
    """Get one DQN network's estimate of the future reward of each action."""
    with torch.no_grad():
        return network(model.policy.obs_to_tensor(obs)[0])[0].cpu().numpy()


def _target_text(model, step: int, predicted: float, reward: float, next_obs: np.ndarray, terminated: bool) -> str:
    """Fill in the target for a finished decision, using the target network as training does."""
    if terminated:  # nothing follows a crash, so there's no future reward to add
        target = reward
        sum_text = f"{reward:.2f} (episode over)"
    else:
        future = _q_values(model, model.q_net_target, next_obs).max()
        target = reward + model.gamma * future
        sum_text = f"{reward:.2f} + {model.gamma:.2f} x {future:.2f} = {target:.2f}"
    return f"Decision {step}: predicted {predicted:.2f}, target {sum_text}, error {target - predicted:+.2f}"


def _q_panel(env, q_values: np.ndarray, action: int, target_text: str) -> np.ndarray:
    """Draw each action's Q-value, marking the chosen one, above the latest target."""
    width = env.unwrapped.config["screen_width"]
    panel = Image.new("RGB", (width, TITLE_HEIGHT + ROW_HEIGHT * 2), PANEL_BACKGROUND)
    draw = ImageDraw.Draw(panel)
    draw.text((8, 4), "Q-values: its estimate of the future reward of each action", font=PANEL_FONT, fill=PANEL_TEXT)
    column_width = (width - 16) / len(q_values)
    for index, value in enumerate(q_values):
        name = env.unwrapped.action_type.actions[index]
        colour = YOUR_CAR if index == action else PANEL_FADED
        draw.text((8 + index * column_width, TITLE_HEIGHT), f"{name} {value:.2f}", font=PANEL_FONT, fill=colour)
    draw.text((8, TITLE_HEIGHT + ROW_HEIGHT), target_text, font=PANEL_FONT, fill=PANEL_TEXT)
    return np.asarray(panel)


def _caption(
    env, action: int, step: int, total: float, reward: float | None = None, crashed: bool = False
) -> str:
    """Describe a decision. `reward` is the latest finished one's, as this one's isn't known yet."""
    name = env.unwrapped.action_type.actions[action]
    speed = env.unwrapped.vehicle.speed
    outcome = "" if reward is None else f"last reward {reward:+.2f}  "
    ending = "  CRASHED" if crashed else ""
    return f"step {step}/{config.max_episode_steps()}  {speed:.0f} m/s  {name}  {outcome}total {total:.2f}{ending}"


def play_episode(env, model, collector: FrameCollector | None = None) -> tuple[float, int, bool]:
    """Play one episode; return its reward, decisions made, and whether it crashed."""
    obs, _info = env.reset()
    show_q = collector is not None and hasattr(model, "q_net")
    target_text = "Decision 1: its target is known once it finishes"

    total_reward = 0.0
    last_reward = None
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        if collector:
            collector.panel = _observation_panel(env, obs, int(action), steps + 1)
            collector.caption = _caption(env, int(action), steps + 1, total_reward, last_reward)
            if show_q:
                q_values = _q_values(model, model.q_net, obs)
                collector.q_panel = _q_panel(env, q_values, int(action), target_text)
            if steps == 0:
                collector._capture_frame()
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        last_reward = reward
        steps += 1
        if collector:
            collector.caption = _caption(env, int(action), steps, total_reward, reward, info["crashed"])
            if show_q:
                target_text = _target_text(model, steps, q_values[int(action)], reward, obs, terminated)
                collector.q_panel = _q_panel(env, q_values, int(action), target_text)
            collector._capture_frame()
    if collector:
        collector.frames.extend(collector.frames[-1:] * config.VIDEO_END_HOLD_FRAMES)
    return total_reward, steps, info["crashed"]


def record_episodes(run_dir: Path, model, episodes: list[dict]) -> None:
    """Replay scored episodes with video, checking each one ends as it did in the score."""
    env = gym.make(config.ENV_ID, render_mode="rgb_array", config=config.ENV_CONFIG)
    collector = FrameCollector(env)
    env = FixedLayouts(env)
    folder = run_dir / "videos"
    folder.mkdir(parents=True, exist_ok=True)

    for scored in episodes:
        layout = scored["layout"]
        env.set_layouts([layout])
        collector.frames = []
        reward, steps, crashed = play_episode(env, model, collector)
        for old in folder.glob(f"layout-{layout:02d}_*.mp4"):
            old.unlink()
        outcome = "crashed" if crashed else "finished"
        path = folder / f"layout-{layout:02d}_{outcome}_{reward:.2f}.mp4"
        imageio.mimsave(path, collector.frames, fps=env.unwrapped.config["simulation_frequency"], macro_block_size=1)
        print(f"{path}: {steps} steps")
        if (steps, crashed) != (scored["steps"], scored["crashed"]):
            print(f"  Differs from the score: {scored['steps']} steps, crashed {scored['crashed']}")
    env.close()


class ReplayThenModel:
    """Plays a pre-crash start's recorded actions up to its start step, then the model's.

    Everything else (its Q-values for the panel) comes from the model.
    """

    def __init__(self, model, start: dict):
        self.model = model
        self.replay = start["actions"][: start["start_step"]]
        self.made = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict(self, obs, deterministic=True):
        self.made += 1
        if self.made <= len(self.replay):
            return np.array(self.replay[self.made - 1]), None
        return self.model.predict(obs, deterministic=deterministic)


def _label(frame: np.ndarray, text: str, colour) -> np.ndarray:
    image = Image.fromarray(frame)
    ImageDraw.Draw(image).text((8, 26), text, font=CAPTION_FONT, fill=colour, stroke_width=2, stroke_fill="black")
    return np.asarray(image)


def record_precrash(model, starts: list[dict], folder: Path) -> None:
    """Film pre-crash starts: the lead-up, then the model driving from the start point.

    Each video begins PRECRASH_CONTEXT decisions before the start point. Until the
    start point the recorded actions are replayed, labelled "lead-up"; from there the
    model drives, labelled as taking over. A crash within PRECRASH_LEAD decisions of
    the start has no lead-up, which its label says. With the model that made the
    crashes, each video ends in the same crash, which is checked.
    """
    env = gym.make(config.ENV_ID, render_mode="rgb_array", config=config.ENV_CONFIG)
    collector = FrameCollector(env)
    env = FixedLayouts(env)
    folder.mkdir(parents=True, exist_ok=True)
    per_decision = env.unwrapped.config["simulation_frequency"] // env.unwrapped.config["policy_frequency"]
    for start in starts:
        env.set_layouts([start["layout"]])
        collector.frames = []
        _reward, steps, crashed = play_episode(env, ReplayThenModel(model, start), collector)
        first = max(start["start_step"] - config.PRECRASH_CONTEXT, 0) * per_decision
        handover = start["start_step"] * per_decision
        if start["start_step"]:
            takeover = f"model takes over here (step {start['start_step'] + 1})"
        else:
            takeover = f"no lead-up: the crash was at step {start['crash_step']}, so the model drives from step 1"
        frames = [
            _label(frame, "lead-up (replayed)", (255, 210, 90))
            if i < handover
            else _label(frame, takeover, (120, 255, 140))
            for i, frame in enumerate(collector.frames)
            if i >= first
        ]
        outcome = "crashed" if crashed else "avoided"
        name = f"layout-{start['layout']}_start{start['start_step']}_crash{start['crash_step']}_{outcome}-at{steps}.mp4"
        imageio.mimsave(folder / name, frames, fps=env.unwrapped.config["simulation_frequency"], macro_block_size=1)
    env.close()
    print(f"Saved {len(starts)} pre-crash videos to {folder}")


def watch(run_dir: Path, episodes: int, seed: int) -> None:
    model = load_best(run_dir)
    env = gym.make(config.ENV_ID, render_mode="human", config={**config.ENV_CONFIG, "real_time_rendering": True})
    env = FixedLayouts(env, range(seed, seed + episodes))
    for layout in range(seed, seed + episodes):
        reward, steps, crashed = play_episode(env, model)
        print(f"layout {layout}: reward {reward:.2f}, steps {steps}, crashed {crashed}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", help="Run folder. Defaults to the newest.")
    parser.add_argument("--episodes", type=int, default=config.WATCH_EPISODES)
    parser.add_argument("--seed", type=int, default=config.EVAL_SEED, help="First traffic layout, as in evaluate.py.")
    parser.add_argument("--watch", action="store_true", help="Show a live window. Videos come from evaluate.py --record.")
    args = parser.parse_args()

    if not args.watch:
        parser.error("to save videos, use evaluate.py --record crashes (or all); add --watch to watch live")
    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    config.ENV_ID = trained_env_id(run_dir)
    config.ENV_CONFIG = trained_reward(run_dir)
    watch(run_dir, args.episodes, args.seed)
