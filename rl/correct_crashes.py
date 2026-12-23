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
move, its reward and the next observation, plus a snapshot of the simulator so
the same states can be shown to a model with a different view). Crashes already
in the file are passed over, so you can stop and carry on later. Doing a crash
again replaces what was saved for it (a skip too):
    python -m rl.correct_crashes runs/<run>
    python -m rl.correct_crashes runs/<run> --hint    # also show the move the model would make
    python -m rl.correct_crashes runs/<run> --redo-skipped    # go back over the ones you skipped
    python -m rl.correct_crashes runs/<run> --crash 6 12      # do crashes 6 and 12 (again), replacing what was saved
    python -m rl.correct_crashes runs/<run> --list            # every crash and its status
"""
import argparse
import base64
import json
import pickle
from pathlib import Path

import numpy as np
import pygame

import config
from rl.evaluate import load_best, trained_env_id, trained_reward
from rl.record_video import _observation_panel, _table_panel, gym

KEYS = {pygame.K_LEFT: 0, pygame.K_SPACE: 1, pygame.K_RIGHT: 2, pygame.K_UP: 3, pygame.K_DOWN: 4}
SCALE = 1.5  # the road is drawn at 600 x 150; bigger is easier to read


SMOOTH = 5  # frames drawn per simulated frame, sliding each car between its positions, so playback runs at about 30 a second


class Frames:
    """Collects where every car is at each simulated frame between decisions, to draw
    them back smoothly (see Window.play). highway-env calls `_capture_frame` for them."""

    def __init__(self, env):
        self.env, self.frames = env, []
        env.unwrapped.set_record_video_wrapper(self)

    def state(self) -> dict:
        """Every car's position and heading now."""
        return {id(v): (v, v.position.copy(), v.heading) for v in self.env.unwrapped.road.vehicles}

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
        road = pygame.transform.smoothscale(
            pygame.surfarray.make_surface(road.swapaxes(0, 1)), (int(road.shape[1] * SCALE), int(road.shape[0] * SCALE)))
        panel = pygame.surfarray.make_surface(panel[..., :3].swapaxes(0, 1))
        self.line_count = max(self.line_count, len(lines))
        text_height = 26 * self.line_count + 10
        size = (max(road.get_width(), panel.get_width()), road.get_height() + panel.get_height() + text_height)
        if self.screen is None or self.screen.get_size() != size:
            self.screen = pygame.display.set_mode(size)
            pygame.display.set_caption("Correct the model's crashes")
        self.screen.fill((20, 20, 24))
        y = 6
        for text, colour in lines:
            self.screen.blit(self.font.render(text, True, colour), (10, y))
            y += 26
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
                    t = k / SMOOTH
                    for key, (car, p0, h0) in before.items():
                        if key in after:
                            _, p1, h1 = after[key]
                            car.position, car.heading = p0 + (p1 - p0) * t, h0 + (h1 - h0) * t
                    self.show(self.env.render(), panel, lines)
                    pygame.event.pump()
                    pygame.time.wait(int(self.frame_seconds / SMOOTH * 1000))
        finally:
            for car, position, heading in now.values():
                car.position, car.heading = position, heading

    @staticmethod
    def key() -> int:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return pygame.K_q
                if event.type == pygame.KEYDOWN:
                    return event.key
            pygame.time.wait(20)


WHITE, GREY, GREEN, RED, YELLOW = (230, 230, 230), (140, 140, 150), (120, 230, 140), (255, 110, 110), (255, 220, 120)
HELP = ("arrows: lane / faster / slower   space: keep going   R restart   S skip   Q quit", GREY)


def save_state(sim) -> str:
    state = pickle.dumps((sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random))
    return base64.b64encode(state).decode()


def correct(window: Window, model, start: dict, lead: int, after: int, hint: bool, number: str) -> str | dict:
    """Drive one crash. Returns the saved record, or 'skip', 'quit' or 'restart'."""
    env, frames = window.env, window.frames
    obs, _info = env.reset(seed=start["layout"])
    sim = env.unwrapped
    names = sim.action_type.actions
    take_over = max(0, start["crash_step"] - lead)  # the actions run right up to the crash
    crash_at = start["crash_step"]
    lead_up = max(0, take_over - config.PRECRASH_CONTEXT * config.decisions_per_second())
    title = f"Crash {number}: layout {start['layout']}, the model crashed at decision {crash_at}"

    # The model's own moves up to the start point: the last few shown, so you see how it got there.
    for i, action in enumerate(start["actions"][:take_over]):
        if i == lead_up:
            frames.frames = [frames.state()]
        obs, _r, _t, _tr, _info = env.step(action)
        if i >= lead_up:
            window.play(frames.frames, _observation_panel(env, obs, action, i + 1),
                        [(title, WHITE), (f"The model drives: decision {i + 1}, {names[action]}", GREY), HELP])
            frames.frames = [frames.state()]

    last = min(crash_at + after, config.max_episode_steps())
    decisions = []
    step = take_over
    while step < last:
        step += 1
        lines = [(title, WHITE), (f"YOU DRIVE: decision {step} (until {last}), {sim.vehicle.speed:.0f} m/s", YELLOW), HELP]
        if hint:
            lines.insert(2, (f"The model would choose {names[int(model.predict(obs, deterministic=True)[0])]}", GREY))
        panel = np.asarray(_table_panel(env, obs, sim.config["screen_width"], f"What the model sees at decision {step}"))
        window.show(env.render(), panel, lines)
        key = window.key()
        while key not in KEYS and key not in (pygame.K_r, pygame.K_s, pygame.K_q):
            key = window.key()
        if key == pygame.K_q:
            return "quit"
        if key == pygame.K_s:
            return "skip"
        if key == pygame.K_r:
            return "restart"
        action = KEYS[key]
        state = save_state(sim)
        frames.frames = [frames.state()]
        next_obs, reward, terminated, truncated, info = env.step(action)
        decisions.append(dict(step=step, action=action, obs=obs.tolist(), reward=float(reward),
                              next_obs=next_obs.tolist(), terminated=bool(terminated), state=state))
        window.play(frames.frames, _observation_panel(env, next_obs, action, step),
                    [(title, WHITE), (f"You chose {names[action]}", YELLOW), HELP])
        obs = next_obs
        if info["crashed"]:
            window.show(env.render(), panel, [(title, WHITE), ("You crashed.  R try again   S skip   Q quit", RED), HELP])
            key = window.key()
            while key not in (pygame.K_r, pygame.K_s, pygame.K_q):
                key = window.key()
            return {pygame.K_r: "restart", pygame.K_s: "skip", pygame.K_q: "quit"}[key]
        if terminated or truncated:
            break
    window.show(env.render(), panel, [(title, WHITE), ("Got through. Saved.  Any key for the next crash", GREEN), HELP])
    window.key()
    return dict(layout=start["layout"], crash_step=crash_at, start_step=take_over,
                lead_up_actions=start["actions"][:take_over], decisions=decisions)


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
    config.ENV_ID = trained_env_id(args.run_dir)  # drive the run's own simulator: its reward and decision rate
    config.ENV_CONFIG = trained_reward(args.run_dir)
    args.lead = args.lead or 15 * config.decisions_per_second()
    args.after = args.after or 3 * config.decisions_per_second()

    starts = json.loads((args.precrash or args.run_dir / "precrash.json").read_text())[args.split]
    out = args.run_dir / "corrections.json"
    saved = json.loads(out.read_text()) if out.exists() else dict(split=args.split, corrections=[], skipped=[])
    number = {s["layout"]: i + 1 for i, s in enumerate(starts)}  # the crash number the window shows

    def status(layout: int) -> str:
        for c in saved["corrections"]:
            if c["layout"] == layout:
                return f"corrected, taken over {c['crash_step'] - c['start_step']} decisions before"
        return "skipped" if layout in saved["skipped"] else "not done"

    if args.list:
        for s in starts:
            print(f"crash {number[s['layout']]:>3}  layout {s['layout']}  model crashed at decision {s['crash_step']:>2}  {status(s['layout'])}")
        return
    done = {c["layout"] for c in saved["corrections"]} | set(saved["skipped"])
    if args.crash:
        bad = [n for n in args.crash if not 1 <= n <= len(starts)]
        if bad:
            parser.error(f"crash numbers run from 1 to {len(starts)}: {bad}")
        todo = [starts[n - 1] for n in args.crash]
    elif args.redo_skipped:  # only the crashes skipped before, in their usual order
        todo = [s for s in starts if s["layout"] in set(saved["skipped"])]
    else:
        todo = [s for s in starts if s["layout"] not in done]
    model = load_best(args.run_dir, args.model or args.run_dir / "model.zip") if args.hint else None
    print(f"{len(saved['corrections'])} corrected and {len(saved['skipped'])} skipped so far; {len(todo)} to go.")

    window = Window(lines=4 if args.hint else 3)  # the hint is a fourth line
    for start in todo:
        layout = start["layout"]
        while True:
            result = correct(window, model, start, args.lead, args.after, args.hint, f"{number[layout]} of {len(starts)}")
            if result != "restart":
                break
        if result == "quit":
            break
        # A crash done again replaces what was saved for it before.
        saved["corrections"] = [c for c in saved["corrections"] if c["layout"] != layout]
        if layout in saved["skipped"]:
            saved["skipped"].remove(layout)
        if result == "skip":
            saved["skipped"].append(layout)
        else:
            saved["corrections"].append(result)
        out.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    pygame.quit()
    print(f"{len(saved['corrections'])} corrected, {len(saved['skipped'])} skipped, saved in {out}")

if __name__ == "__main__":
    main()
