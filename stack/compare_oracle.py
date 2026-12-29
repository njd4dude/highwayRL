"""Film a model and the Oracle (stack/oracle.py) side by side on the layouts the model crashed on.

Plays the model on each layout, and replays the planner's saved moves from a
oracle.py run on the same layout, then puts the two videos side by side. The
planner's video stops a few decisions after the point where the model crashed, so
the pair ends together. Saves one video per layout and all.mp4 with them back to
back, in the lookahead run's folder:
    python -m stack.compare_oracle runs/<run> runs/fast_highway/lookahead/<lookahead run>
    python -m stack.compare_oracle runs/<run> runs/fast_highway/lookahead/<lookahead run> --model runs/<run>/model.zip

Both sides show the usual panel of what the model sees. The planner doesn't use
it: it plans on copies of the simulator (see oracle.py).
"""
import argparse
import json
from pathlib import Path

import imageio
import numpy as np

import config
from tools.compare_videos import PAUSE, side_by_side
from rl.evaluate import load_best, play_layouts, make_eval_envs
from rl.record_video import FrameCollector, caption, observation_panel, gym

AFTER = 3  # decisions the planner's video runs past the model's crash


def film(layout: int, choose, decisions: int | None = None) -> tuple[list[np.ndarray], int, bool]:
    """Drive a layout with `choose(obs, step)` for at most `decisions` decisions.

    Returns the frames, the decisions made, and whether it crashed.
    """
    env = gym.make(config.ENV_ID, render_mode="rgb_array", config=config.ENV_CONFIG)
    collector = FrameCollector(env)
    obs, _info = env.reset(seed=layout)

    steps = 0
    total = 0.0
    last_reward = None
    crashed = False
    over = False
    while not over:
        if decisions is not None and steps >= decisions:
            break
        action = int(choose(obs, steps))
        collector.panel = observation_panel(env, obs, action, steps + 1)
        collector.caption = caption(env, action, steps + 1, total, last_reward)
        if steps == 0:
            collector._capture_frame()

        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        last_reward = reward
        steps += 1
        crashed = info["crashed"]
        over = terminated or truncated

        collector.caption = caption(env, action, steps, total, reward, crashed)
        collector._capture_frame()

    # Hold the last frame so the ending can be read.
    collector.frames.extend(collector.frames[-1:] * config.VIDEO_END_HOLD_FRAMES)
    env.close()
    return collector.frames, steps, crashed


def video_name(layout: int, crashed: bool, steps: int) -> str:
    outcome = "crashed" if crashed else "avoided"
    return f"layout-{layout}_start0_{outcome}-at{steps}.mp4"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="The model's run folder.")
    parser.add_argument("lookahead", type=Path, help="A oracle.py run folder (with results.json).")
    parser.add_argument("--model", type=Path, help="A .zip to use instead of the run's best_model.zip.")
    parser.add_argument("--label", default="model", help="The model's label in the videos.")
    args = parser.parse_args()

    # The Oracle's saved drive for each layout.
    oracle_results = json.loads((args.lookahead / "results.json").read_text())
    planned = {}
    for episode in oracle_results["episodes"]:
        planned[episode["layout"]] = episode

    # Score the model on the same layouts, to find where it crashes.
    model = load_best(args.run_dir, args.model)
    print(f"Scoring the model on the planner's {len(planned)} layouts...")
    env = make_eval_envs()
    played = play_layouts(model, env, list(planned))
    env.close()
    crashes = [episode for episode in played if episode["crashed"]]
    oracle_crashes = 0
    for episode in crashes:
        if planned[episode["layout"]]["crashed"]:
            oracle_crashes += 1
    print(f"The model crashed on {len(crashes)}; the planner on {oracle_crashes} of those.")

    out = args.lookahead / f"compare_{args.label.replace(' ', '_')}"
    model_dir = out / "model"
    planner_dir = out / "planner"
    model_dir.mkdir(parents=True, exist_ok=True)
    planner_dir.mkdir(parents=True, exist_ok=True)
    fps = config.SIMULATION_FREQUENCY[config.ENV_ID]

    def model_moves(obs, step):
        return model.predict(obs, deterministic=True)[0]

    combined = []
    for scored in crashes:
        layout = scored["layout"]
        plan = planned[layout]

        # Left: the model, to its crash.
        frames, steps, crashed = film(layout, model_moves)
        if (steps, crashed) != (scored["steps"], scored["crashed"]):
            print(f"  layout {layout}: video differs from the score ({steps} steps, crashed {crashed})")
        left = model_dir / video_name(layout, crashed, steps)
        imageio.mimsave(left, frames, fps=fps, macro_block_size=1)

        # Right: the Oracle's saved moves, until a few decisions past the model's crash.
        def oracle_moves(obs, step):
            return plan["actions"][step]

        oracle_decisions = min(steps + AFTER, plan["steps"])
        frames, oracle_steps, oracle_crashed = film(layout, oracle_moves, oracle_decisions)
        right = planner_dir / video_name(layout, oracle_crashed, oracle_steps)
        imageio.mimsave(right, frames, fps=fps, macro_block_size=1)

        pair = side_by_side(left, right, [args.label, "lookahead"])
        imageio.mimsave(out / f"layout-{layout}.mp4", pair, fps=fps, macro_block_size=1)
        pause = [pair[-1]] * int(PAUSE * fps)
        combined += pair + pause
        print(f"  layout {layout}: model crashed at decision {steps} ({scored['distance']:.0f} m), "
              f"planner {plan['distance']:.0f} m without crashing")

    if combined:
        imageio.mimsave(out / "all.mp4", combined, fps=fps, macro_block_size=1)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
