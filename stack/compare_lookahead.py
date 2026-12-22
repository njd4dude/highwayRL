"""Film a model and the lookahead planner side by side on the layouts the model crashed on.

Plays the model on each layout, and replays the planner's saved moves from a
lookahead.py run on the same layout, then puts the two videos side by side. The
planner's video stops a few decisions after the point where the model crashed, so
the pair ends together. Saves one video per layout and all.mp4 with them back to
back, in the lookahead run's folder:
    python -m stack.compare_lookahead runs/<run> runs/fast_highway/lookahead/<lookahead run>
    python -m stack.compare_lookahead runs/<run> runs/fast_highway/lookahead/<lookahead run> --model runs/<run>/model.zip

Both sides show the usual panel of what the model sees. The planner doesn't use
it: it plans on copies of the simulator (see lookahead.py).
"""
import argparse
import json
from pathlib import Path

import imageio
import numpy as np

import config
from tools.compare_videos import PAUSE, side_by_side
from rl.evaluate import load_best, play_layouts, make_eval_envs
from rl.record_video import FrameCollector, _caption, _observation_panel, gym

AFTER = 3  # decisions the planner's video runs past the model's crash


def film(layout: int, choose, decisions: int | None = None) -> tuple[list[np.ndarray], int, bool]:
    """Drive a layout with `choose(obs, step)` for at most `decisions` decisions; frames, steps, crashed."""
    env = gym.make(config.ENV_ID, render_mode="rgb_array", config=config.ENV_CONFIG)
    collector = FrameCollector(env)
    obs, _info = env.reset(seed=layout)
    steps, total, last, crashed, over = 0, 0.0, None, False, False
    while not over and (decisions is None or steps < decisions):
        action = int(choose(obs, steps))
        collector.panel = _observation_panel(env, obs, action, steps + 1)
        collector.caption = _caption(env, action, steps + 1, total, last)
        if steps == 0:
            collector._capture_frame()
        obs, reward, terminated, truncated, info = env.step(action)
        total, last, steps = total + reward, reward, steps + 1
        crashed, over = info["crashed"], terminated or truncated
        collector.caption = _caption(env, action, steps, total, reward, crashed)
        collector._capture_frame()
    collector.frames.extend(collector.frames[-1:] * config.VIDEO_END_HOLD_FRAMES)
    env.close()
    return collector.frames, steps, crashed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="The model's run folder.")
    parser.add_argument("lookahead", type=Path, help="A lookahead.py run folder (with results.json).")
    parser.add_argument("--model", type=Path, help="A .zip to use instead of the run's best_model.zip.")
    parser.add_argument("--label", default="model", help="The model's label in the videos.")
    args = parser.parse_args()

    planned = {e["layout"]: e for e in json.loads((args.lookahead / "results.json").read_text())["episodes"]}
    model = load_best(args.run_dir, args.model)
    print(f"Scoring the model on the planner's {len(planned)} layouts...")
    env = make_eval_envs()
    played = play_layouts(model, env, list(planned))
    env.close()
    crashes = [e for e in played if e["crashed"]]
    print(f"The model crashed on {len(crashes)}; the planner on {sum(planned[e['layout']]['crashed'] for e in crashes)} of those.")

    out = args.lookahead / f"compare_{args.label.replace(' ', '_')}"
    model_dir, planner_dir = out / "model", out / "planner"
    for folder in (model_dir, planner_dir):
        folder.mkdir(parents=True, exist_ok=True)
    fps = config.SIMULATION_FREQUENCY[config.ENV_ID]
    combined = []
    for scored in crashes:
        layout, plan = scored["layout"], planned[scored["layout"]]
        frames, steps, crashed = film(layout, lambda obs, step: model.predict(obs, deterministic=True)[0])
        if (steps, crashed) != (scored["steps"], scored["crashed"]):
            print(f"  layout {layout}: video differs from the score ({steps} steps, crashed {crashed})")
        left = model_dir / f"layout-{layout}_start0_{'crashed' if crashed else 'avoided'}-at{steps}.mp4"
        imageio.mimsave(left, frames, fps=fps, macro_block_size=1)

        frames, p_steps, p_crashed = film(layout, lambda obs, step: plan["actions"][step], min(steps + AFTER, plan["steps"]))
        right = planner_dir / f"layout-{layout}_start0_{'crashed' if p_crashed else 'avoided'}-at{p_steps}.mp4"
        imageio.mimsave(right, frames, fps=fps, macro_block_size=1)

        pair = side_by_side(left, right, [args.label, "lookahead"])
        imageio.mimsave(out / f"layout-{layout}.mp4", pair, fps=fps, macro_block_size=1)
        combined += pair + [pair[-1]] * int(PAUSE * fps)
        print(f"  layout {layout}: model crashed at decision {steps} ({scored['distance']:.0f} m), "
              f"planner {plan['distance']:.0f} m without crashing")
    if combined:
        imageio.mimsave(out / "all.mp4", combined, fps=fps, macro_block_size=1)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
