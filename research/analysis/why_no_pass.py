"""Why doesn't the Planner change lane? Replays roads exactly as a run drove them and, at every
second where it kept its lane but a lane change was allowed, asks why the best lane-change plan lost.

    venv/Scripts/python.exe research/analysis/why_no_pass.py <run folder> [roads]

Reasons (the first that applies, as the Plan viewer's why_not_line):
  too close          the lane-change plan comes inside the too-close box of a guessed path
  braking: hard      after the move, braking can't stop in time if a car ahead brakes hard (--brake-ahead)
  braking: guess     after the move, braking comes too close to a guessed path
  less distance      it's clear and safe, but goes 1+ m less in the plan
  room               it goes as far or farther, but costs more --room
  same               about the same, ranked just below
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
import gymnasium as gym  # noqa: E402
from stack import planner as pp  # noqa: E402
from stack import plan_viewer as pv  # noqa: E402

RUN = None


def setup(run_dir):
    global RUN
    results = json.loads((Path(run_dir) / "results.json").read_text())
    RUN = results
    args = argparse.Namespace(**results["args"])
    pp.start_worker(results["env_config"], args.paths if args.predict == "paths" else None)


def one_road(episode):
    args = argparse.Namespace(**RUN["args"])
    env = gym.make(config.ENV_ID, config=RUN["env_config"])
    env.reset(seed=episode["layout"])
    sim = env.unwrapped
    history = {}
    reasons = Counter()
    frames = pp.frames_per_decision()
    for recorded in episode["actions"]:
        paths, cars, probs, likely = pp.guessed_paths(sim, args.predict, args.min_prob, details=True,
                                                      drift=getattr(args, "drift", 0.0), history=history)
        history = pp.snapshot(sim)
        ego = pp.Ego(sim)
        weights = (cars, probs) if getattr(args, "room_prob", False) else None
        hard = pp.braking_paths(sim, paths, cars, args.brake_ahead) if getattr(args, "brake_ahead", 0) else None
        if hasattr(pp, "expire_long_shots"):
            paths = pp.expire_long_shots(paths, probs, likely, args)
        walls = pp.wall_paths(paths, probs, likely, args)
        value, moves = pp.plan(ego, paths, ego.save(), args.depth, 0, args, weights, hard, walls)
        assert moves[0] == recorded

        start = ego.save()
        lane_moves = [m for m in ego.allowed_moves() if m in (pp.LEFT, pp.RIGHT)]
        if recorded not in (pp.LEFT, pp.RIGHT) and lane_moves:
            pad = lambda seq: seq + [pp.IDLE] * (args.depth - len(seq) + args.tail)
            chosen = pv.measure(sim, paths, cars, probs, pad(list(moves)), args, weights, hard)
            best = None
            for move in lane_moves:
                ego.load(start)
                for _ in ego.drive(move, frames):
                    pass
                rest = pp.plan(ego, paths, ego.save(), args.depth - 1, frames, args, weights)[1] if args.depth > 1 else []
                ego.load(start)
                m = pv.measure(sim, paths, cars, probs, pad([move] + rest), args, weights, hard)
                key = (m["hit"] is None, not m["no_brake"], m["metres"])
                if best is None or key > best[0]:
                    best = (key, m)
            m = best[1]
            gain = m["metres"] - chosen["metres"]
            extra = max([c - chosen["room"].get(car, 0) for car, c in m["room"].items()] or [0])
            if m["hit"] is not None:
                j = pv.first_too_close_path(paths, m["route"][m["hit"] + 1], m["hit"], args)
                chance = probs[j]
                band = "under 5%" if chance < 0.05 else "5-20%" if chance < 0.2 else "20%+"
                when = "in 1st s" if m["hit"] < frames else "later"
                reasons[f"too close: {band} guess, {when}"] += 1
            elif m["no_brake"] and not chosen["no_brake"]:
                reasons["braking: hard" if m["brake_block"][2] else "braking: guess"] += 1
            elif gain < -1:
                reasons["less distance"] += 1
            elif extra > 0.5:
                reasons["room"] += 1
            else:
                reasons["same"] += 1
            reasons["(decisions kept lane)"] += 1
        ego.load(start)
        if recorded != pp.FASTER and pp.FASTER in ego.allowed_moves() and sim.vehicle.speed < 27:
            pad = lambda seq: seq + [pp.IDLE] * (args.depth - len(seq) + args.tail)
            chosen = pv.measure(sim, paths, cars, probs, pad(list(moves)), args, weights, hard)
            ego.load(start)
            for _ in ego.drive(pp.FASTER, frames):
                pass
            rest = pp.plan(ego, paths, ego.save(), args.depth - 1, frames, args, weights)[1] if args.depth > 1 else []
            ego.load(start)
            m = pv.measure(sim, paths, cars, probs, pad([pp.FASTER] + rest), args, weights, hard)
            gain = m["metres"] - chosen["metres"]
            extra = max([c - chosen["room"].get(car, 0) for car, c in m["room"].items()] or [0])
            if m["hit"] is not None:
                j = pv.first_too_close_path(paths, m["route"][m["hit"] + 1], m["hit"], args)
                band = "under 5%" if probs[j] < 0.05 else "5-20%" if probs[j] < 0.2 else "20%+"
                faster = f"too close: {band} guess"
            elif m["no_brake"] and not chosen["no_brake"]:
                faster = "braking: hard" if m["brake_block"][2] else "braking: guess"
            elif gain < -1:
                faster = "less distance"
            elif extra > 0.5:
                faster = "room"
            else:
                faster = "same"
            reasons["FASTER> " + faster] += 1
            reasons["(seconds below 27 m/s, FASTER allowed, not picked)"] += 1
        ego.load(start)
        _obs, _r, terminated, truncated, _info = env.step(recorded)
        if terminated or truncated:
            break
    env.close()
    return reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("roads", type=int, nargs="?", default=40)
    a = parser.parse_args()
    episodes = json.loads((Path(a.run_dir) / "results.json").read_text())["episodes"][: a.roads]
    total = Counter()
    with Pool(config.N_ENVS, initializer=setup, initargs=(a.run_dir,)) as pool:
        for reasons in pool.imap_unordered(one_road, episodes):
            total += reasons
    n = total.pop("(decisions kept lane)")
    f = total.pop("(seconds below 27 m/s, FASTER allowed, not picked)", 0)
    print(f"{a.roads} roads: {n} seconds kept the lane while a lane change was allowed. Why the best lane change lost:")
    for reason, count in total.most_common():
        if not reason.startswith("FASTER> "):
            print(f"  {reason:34} {count:5}  ({count / n:.0%})")
    print(f"\n{f} seconds below 27 m/s where FASTER was allowed but not picked. Why the best FASTER plan lost:")
    for reason, count in total.most_common():
        if reason.startswith("FASTER> "):
            print(f"  {reason[8:]:34} {count:5}  ({count / f:.0%})")


if __name__ == "__main__":
    main()
