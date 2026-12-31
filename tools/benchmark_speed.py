"""Measure how fast the simulator runs: steps a second, all parallel copies together.

Simulation only: random moves, no learning, so it shows the simulator's own speed.
Two measurements, as in docs/case_studies/training_speed.md:

    changes  highway-v0 with each of highway-fast-v0's changes on its own (12 copies)
    envs     both envs at 1, 4, 8, 12, 16 and 20 parallel copies

    venv/Scripts/python.exe -m tools.benchmark_speed changes
    venv/Scripts/python.exe -m tools.benchmark_speed envs
    venv/Scripts/python.exe -m tools.benchmark_speed both --seconds 30

Close other programs first: anything else using the CPU lowers the numbers.
Results are printed and saved to runs/benchmarks/speed_<time>.json.
"""

import config  # noqa: F401  (one math thread per process; must load before numpy)

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import highway_env
import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

gym.register_envs(highway_env)

BASE = dict(duration=config.EPISODE_SECONDS)
FAST_CONFIG = dict(simulation_frequency=5, lanes_count=3, vehicles_count=20, ego_spacing=1.5)

# (label, env id, config changes). Each highway-v0 row changes one thing from the default.
CHANGES = [
    ("highway-v0 (default)", "highway-v0", {}),
    ("highway-v0, 5 physics frames a second (not 15)", "highway-v0", dict(simulation_frequency=5)),
    ("highway-v0, 3 lanes and 20 cars (not 4 and 50)", "highway-v0", dict(lanes_count=3, vehicles_count=20)),
    ("highway-v0, all four of fast's config changes", "highway-v0", FAST_CONFIG),
    ("highway-fast-v0 (also skips crash checks between other cars)", "highway-fast-v0", {}),
    ("highway-fast-v0 at 15 physics frames a second", "highway-fast-v0", dict(simulation_frequency=15)),
]
ENV_COUNTS = [1, 4, 8, 12, 16, 20]


def steps_per_second(env_id: str, changes: dict, n_envs: int, seconds: float) -> float:
    """Run random moves in n_envs parallel copies for `seconds`; return steps a second, all copies together."""
    envs = make_vec_env(env_id, n_envs=n_envs, seed=0, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(config={**BASE, **changes}))
    try:
        envs.reset()
        rng = np.random.default_rng(0)
        for _ in range(5):  # warm up: let every process finish starting
            envs.step(rng.integers(0, 5, n_envs))
        steps, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds:
            envs.step(rng.integers(0, 5, n_envs))  # finished episodes reset automatically
            steps += n_envs
        return steps / (time.perf_counter() - start)
    finally:
        envs.close()


def measure_changes(seconds: float) -> list[dict]:
    print(f"\nEach of highway-fast-v0's changes on its own, 12 copies, {seconds:.0f} s each")
    rows, base = [], None
    for label, env_id, changes in CHANGES:
        speed = steps_per_second(env_id, changes, 12, seconds)
        base = base or speed
        rows.append(dict(setting=label, env=env_id, changes=changes, steps_per_second=round(speed, 1),
                         against_highway_v0=round(speed / base, 2)))
        print(f"  {label:<62} {speed:7.1f} steps/s  {speed / base:4.1f}x")
    return rows


def measure_envs(seconds: float) -> list[dict]:
    print(f"\nParallel copies, {seconds:.0f} s at each count")
    rows = []
    for env_id in ("highway-v0", "highway-fast-v0"):
        one = None
        for n in ENV_COUNTS:
            speed = steps_per_second(env_id, {}, n, seconds)
            one = one or speed
            rows.append(dict(env=env_id, n_envs=n, steps_per_second=round(speed, 1),
                             speedup_over_1=round(speed / one, 2)))
            print(f"  {env_id:<16} {n:3d} copies {speed:7.1f} steps/s  {speed / one:4.1f}x over 1")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["changes", "envs", "both"])
    parser.add_argument("--seconds", type=float, default=30, help="timed seconds per setting (default 30)")
    args = parser.parse_args()

    results = dict(measured=datetime.now().isoformat(timespec="seconds"), seconds_per_setting=args.seconds)
    if args.what in ("changes", "both"):
        results["changes"] = measure_changes(args.seconds)
    if args.what in ("envs", "both"):
        results["envs"] = measure_envs(args.seconds)

    out = Path(config.RUNS_FOLDER) / "benchmarks" / f"speed_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
