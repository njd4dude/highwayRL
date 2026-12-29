"""Take over a model's crashes with the keyboard, to teach it what it should have done.

Each crash is a pre-crash start from evaluate.py --save-precrash. The window
plays the model's last few decisions before the start point, then hands you the
car `--lead` decisions before it crashed (by default 15 s: 15 decisions at 1 a second,
30 at 2). The simulator uses the run's own settings, its decision rate included.
Pick a move for each decision:

    left / right arrow  change lane      up arrow    faster
    down arrow          slower           space       keep going (idle)
    R  restart this crash    S  skip it    Q  save and quit

Each key press plays one decision (1 simulated second, or half at 2 a second). You
drive until `--after` decisions (3 s by default) past the point where the model crashed. If you get through,
your moves are saved; if you crash, press R to try again or S to skip.

Your corrections go to <run>/corrections.json (each decision's observation, your
move, its reward and the next observation). The layout and the moves are enough
to replay a crash exactly, so no simulator state is saved. Crashes already
in the file are passed over, so you can stop and carry on later. Doing a crash
again replaces what was saved for it (a skip too):
    python -m rl.correct_crashes runs/<run>
    python -m rl.correct_crashes runs/<run> --hint    # also show the move the model would make
    python -m rl.correct_crashes runs/<run> --redo-skipped    # go back over the ones you skipped
    python -m rl.correct_crashes runs/<run> --crash 6 12      # do crashes 6 and 12 (again), replacing what was saved
    python -m rl.correct_crashes runs/<run> --list            # every crash and its status
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pygame

import config
from rl.evaluate import load_best, trained_env_id, trained_reward
from rl.record_video import observation_panel, table_panel, gym

# Which key picks which move (LEFT=0, IDLE=1, RIGHT=2, FASTER=3, SLOWER=4).
MOVE_KEYS = {pygame.K_LEFT: 0, pygame.K_SPACE: 1, pygame.K_RIGHT: 2, pygame.K_UP: 3, pygame.K_DOWN: 4}
CONTROL_KEYS = (pygame.K_r, pygame.K_s, pygame.K_q)  # restart, skip, quit
SCALE = 1.5  # the road is drawn at 600 x 150; bigger is easier to read
SMOOTH = 5  # frames drawn per simulated frame, sliding each car between its positions, so playback runs at about 30 a second
LINE_HEIGHT = 26

WHITE = (230, 230, 230)
GREY = (140, 140, 150)
GREEN = (120, 230, 140)
RED = (255, 110, 110)
YELLOW = (255, 220, 120)
BACKGROUND = (20, 20, 24)
HELP = ("arrows: lane / faster / slower   space: keep going   R restart   S skip   Q quit", GREY)


class Frames:
    """Collects where every car is at each simulated frame between decisions, to draw
    them back smoothly (see Window.play). highway-env calls `_capture_frame` for them
    (the name is highway-env's, so it can't change)."""

    def __init__(self, env):
        self.env = env
        self.frames = []
        env.unwrapped.set_record_video_wrapper(self)

    def state(self) -> dict:
        """Every car's position and heading now, by the car's id."""
        cars = {}
        for car in self.env.unwrapped.road.vehicles:
            cars[id(car)] = (car, car.position.copy(), car.heading)
        return cars

    def _capture_frame(self) -> None:
        self.frames.append(self.state())


class Window:
    def __init__(self, lines: int = 3):
        pygame.init()
        self.font = pygame.font.SysFont("consolas", 18)
        self.screen = None
        self.line_count = lines  # the most text lines shown so far: the text area keeps that height, so nothing jumps
        # One simulator for every crash: closing one would shut pygame, and this window, down.
        self.env = gym.make(config.ENV_ID, render_mode="rgb_array", config=config.ENV_CONFIG)
        self.frames = Frames(self.env)
        self.frame_seconds = 1 / self.env.unwrapped.config["simulation_frequency"]  # play frames in real time

    def show(self, road: np.ndarray, panel: np.ndarray, lines: list[tuple[str, tuple]]) -> None:
        """Draw text lines on top, then the road, then the panel of what the model sees."""
        road_height, road_width = road.shape[0], road.shape[1]
        road = pygame.surfarray.make_surface(road.swapaxes(0, 1))
        road = pygame.transform.smoothscale(road, (int(road_width * SCALE), int(road_height * SCALE)))
        panel = pygame.surfarray.make_surface(panel[..., :3].swapaxes(0, 1))

        self.line_count = max(self.line_count, len(lines))
        text_height = LINE_HEIGHT * self.line_count + 10
        width = max(road.get_width(), panel.get_width())
        height = road.get_height() + panel.get_height() + text_height
        if self.screen is None or self.screen.get_size() != (width, height):
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Correct the model's crashes")

        self.screen.fill(BACKGROUND)
        y = 6
        for text, colour in lines:
            self.screen.blit(self.font.render(text, True, colour), (10, y))
            y += LINE_HEIGHT
        self.screen.blit(road, (0, text_height))
        self.screen.blit(panel, (0, text_height + road.get_height()))
        pygame.display.flip()

    def play(self, states: list[dict], panel: np.ndarray, lines) -> None:
        """Draw the simulated frames since `states[0]` in real time, with SMOOTH frames
        between each pair where every car slides from one position to the next. Only
        the drawing moves the cars; they're put back exactly where the simulator has them."""
        now = self.frames.state()
        states = states + [now]
        try:
            for before, after in zip(states, states[1:]):
                for k in range(1, SMOOTH + 1):
                    share = k / SMOOTH  # how far from `before` to `after`
                    for car_id, (car, old_position, old_heading) in before.items():
                        if car_id not in after:
                            continue
                        _, new_position, new_heading = after[car_id]
                        car.position = old_position + (new_position - old_position) * share
                        car.heading = old_heading + (new_heading - old_heading) * share
                    self.show(self.env.render(), panel, lines)
                    pygame.event.pump()
                    pygame.time.wait(int(self.frame_seconds / SMOOTH * 1000))
        finally:
            for car, position, heading in now.values():
                car.position = position
                car.heading = heading

    @staticmethod
    def key() -> int:
        """Wait for a key press. Closing the window counts as Q."""
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return pygame.K_q
                if event.type == pygame.KEYDOWN:
                    return event.key
            pygame.time.wait(20)


def wait_for_key(window: Window, allowed) -> int:
    """Wait until one of the `allowed` keys is pressed."""
    key = window.key()
    while key not in allowed:
        key = window.key()
    return key


def correct(window: Window, model, start: dict, lead: int, after: int, hint: bool, number: str) -> str | dict:
    """Drive one crash. Returns the saved record, or 'skip', 'quit' or 'restart'."""
    env, frames = window.env, window.frames
    obs, _info = env.reset(seed=start["layout"])
    sim = env.unwrapped
    move_names = sim.action_type.actions
    crash_at = start["crash_step"]
    take_over = max(0, crash_at - lead)  # the actions run right up to the crash
    show_from = max(0, take_over - config.PRECRASH_CONTEXT * config.decisions_per_second())
    title = f"Crash {number}: layout {start['layout']}, the model crashed at decision {crash_at}"

    # The model's own moves up to the start point: the last few shown, so you see how it got there.
    for i, action in enumerate(start["actions"][:take_over]):
        if i == show_from:
            frames.frames = [frames.state()]
        obs, _reward, _terminated, _truncated, _info = env.step(action)
        if i >= show_from:
            lines = [(title, WHITE), (f"The model drives: decision {i + 1}, {move_names[action]}", GREY), HELP]
            window.play(frames.frames, observation_panel(env, obs, action, i + 1), lines)
            frames.frames = [frames.state()]

    # You drive from here, one key press per decision.
    last = min(crash_at + after, config.max_episode_steps())
    decisions = []
    step = take_over
    while step < last:
        step += 1
        lines = [(title, WHITE), (f"YOU DRIVE: decision {step} (until {last}), {sim.vehicle.speed:.0f} m/s", YELLOW), HELP]
        if hint:
            model_move = int(model.predict(obs, deterministic=True)[0])
            lines.insert(2, (f"The model would choose {move_names[model_move]}", GREY))
        panel = np.asarray(table_panel(env, obs, sim.config["screen_width"], f"What the model sees at decision {step}"))
        window.show(env.render(), panel, lines)

        key = wait_for_key(window, list(MOVE_KEYS) + list(CONTROL_KEYS))
        if key == pygame.K_q:
            return "quit"
        if key == pygame.K_s:
            return "skip"
        if key == pygame.K_r:
            return "restart"

        action = MOVE_KEYS[key]
        frames.frames = [frames.state()]
        next_obs, reward, terminated, truncated, info = env.step(action)
        decisions.append(dict(step=step, action=action, obs=obs.tolist(), reward=float(reward),
                              next_obs=next_obs.tolist(), terminated=bool(terminated)))
        window.play(frames.frames, observation_panel(env, next_obs, action, step),
                    [(title, WHITE), (f"You chose {move_names[action]}", YELLOW), HELP])
        obs = next_obs

        if info["crashed"]:
            window.show(env.render(), panel, [(title, WHITE), ("You crashed.  R try again   S skip   Q quit", RED), HELP])
            key = wait_for_key(window, CONTROL_KEYS)
            if key == pygame.K_r:
                return "restart"
            if key == pygame.K_s:
                return "skip"
            return "quit"
        if terminated or truncated:
            break

    window.show(env.render(), panel, [(title, WHITE), ("Got through. Saved.  Any key for the next crash", GREEN), HELP])
    window.key()
    return dict(layout=start["layout"], crash_step=crash_at, start_step=take_over,
                lead_up_actions=start["actions"][:take_over], decisions=decisions)


def crash_status(saved: dict, layout: int) -> str:
    """Whether a crash is corrected, skipped or not done yet."""
    for correction in saved["corrections"]:
        if correction["layout"] == layout:
            decisions_before = correction["crash_step"] - correction["start_step"]
            return f"corrected, taken over {decisions_before} decisions before"
    if layout in saved["skipped"]:
        return "skipped"
    return "not done"


def crashes_to_do(starts: list[dict], saved: dict, args, parser) -> list[dict]:
    """The crashes to drive this time: the ones asked for, the skipped ones, or the ones not done."""
    if args.crash:
        bad = [n for n in args.crash if not 1 <= n <= len(starts)]
        if bad:
            parser.error(f"crash numbers run from 1 to {len(starts)}: {bad}")
        return [starts[n - 1] for n in args.crash]

    skipped = set(saved["skipped"])
    if args.redo_skipped:  # only the crashes skipped before, in their usual order
        return [start for start in starts if start["layout"] in skipped]

    done = skipped.copy()
    for correction in saved["corrections"]:
        done.add(correction["layout"])
    return [start for start in starts if start["layout"] not in done]


def save_result(saved: dict, layout: int, result: str | dict) -> None:
    """Record a skip or a correction. A crash done again replaces what was saved for it before."""
    kept = []
    for correction in saved["corrections"]:
        if correction["layout"] != layout:
            kept.append(correction)
    saved["corrections"] = kept
    if layout in saved["skipped"]:
        saved["skipped"].remove(layout)

    if result == "skip":
        saved["skipped"].append(layout)
    else:
        saved["corrections"].append(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="The run whose model crashed (its precrash.json is used).")
    parser.add_argument("--model", type=Path, help="Its .zip, for --hint. Defaults to the run's model.zip.")
    parser.add_argument("--precrash", type=Path, help="Pre-crash starts. Defaults to <run>/precrash.json.")
    parser.add_argument("--split", default="train", choices=["train", "heldout"])
    parser.add_argument("--lead", type=int, help="Decisions before the model's crash that you take over. Defaults to 15 s' worth.")
    parser.add_argument("--after", type=int, help="Decisions to drive past where the model crashed. Defaults to 3 s' worth.")
    parser.add_argument("--crash", type=int, nargs="+", help="Crash numbers to do (again), as the window shows them.")
    parser.add_argument("--list", action="store_true", help="List every crash and whether it's corrected, skipped or not done.")
    parser.add_argument("--redo-skipped", action="store_true", help="Go back over the crashes you skipped.")
    parser.add_argument("--hint", action="store_true", help="Show the move the model would make.")
    args = parser.parse_args()

    # Drive the run's own simulator: its reward and decision rate.
    config.ENV_ID = trained_env_id(args.run_dir)
    config.ENV_CONFIG = trained_reward(args.run_dir)
    lead = args.lead or 15 * config.decisions_per_second()
    after = args.after or 3 * config.decisions_per_second()

    precrash_file = args.precrash or args.run_dir / "precrash.json"
    starts = json.loads(precrash_file.read_text())[args.split]
    out = args.run_dir / "corrections.json"
    if out.exists():
        saved = json.loads(out.read_text())
    else:
        saved = dict(split=args.split, corrections=[], skipped=[])

    # The crash number the window shows, by layout.
    crash_number = {}
    for i, start in enumerate(starts):
        crash_number[start["layout"]] = i + 1

    if args.list:
        for start in starts:
            layout = start["layout"]
            print(f"crash {crash_number[layout]:>3}  layout {layout}  model crashed at decision "
                  f"{start['crash_step']:>2}  {crash_status(saved, layout)}")
        return

    todo = crashes_to_do(starts, saved, args, parser)
    model = None
    if args.hint:
        model = load_best(args.run_dir, args.model or args.run_dir / "model.zip")
    print(f"{len(saved['corrections'])} corrected and {len(saved['skipped'])} skipped so far; {len(todo)} to go.")

    window = Window(lines=4 if args.hint else 3)  # the hint is a fourth line
    for start in todo:
        layout = start["layout"]
        result = "restart"
        while result == "restart":
            result = correct(window, model, start, lead, after, args.hint, f"{crash_number[layout]} of {len(starts)}")
        if result == "quit":
            break
        save_result(saved, layout, result)
        out.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    pygame.quit()
    print(f"{len(saved['corrections'])} corrected, {len(saved['skipped'])} skipped, saved in {out}")


if __name__ == "__main__":
    main()
