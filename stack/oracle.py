"""The Oracle: plans by trying moves on copies of the simulator, so it knows the true future. No learning.

Once per second it does this:
1. Copy the simulator.
2. Try every sequence of moves --depth seconds ahead on the copy (skipping moves that
   aren't allowed), and score each by the metres it covers without crashing.
3. Check each finished sequence --tail more seconds: keep the lane, or brake if that
   crashes. So a plan that only crashes just past its end still counts as a crash.
4. Drive the first move of the best sequence, and plan again from scratch next second.

The copies give the exact future: the other cars react to our moves exactly as they will
on the real road. So the Oracle shows how far a driver could go when it knows what traffic
will do. It's the ceiling for the Planner (stack/planner.py), which only has guesses.
A deeper search could do even better.

Usage (every run needs --hypothesis and --change, as in rl/train.py):
    python -m stack.oracle --hypothesis "..." --change "..."   # roads 2,000,000 to 2,000,099, depth 3
    python -m stack.oracle --episodes 1000 --depth 4 ...
    python -m stack.oracle --seed 0 --episodes 200 ...  # the 200 fixed roads
    python -m stack.oracle --guide runs/<run> --top-k 2 --depth 5 ...  # guided search, below

--keep-brake: a first move is only fully allowed if, after it, braking every second for
the rest of the plan and its check doesn't crash (the Planner's fail-safe rule). Moves
that fail rank below every move that passes.

--guide (guided search): instead of trying every move at every step, a trained DQN driver
ranks the moves by how good it thinks they are (its Q-values), and only its top --top-k
are tried. With 2 moves, a 5-second plan tries 32 sequences instead of 3,125. Real
planners also only search promising candidates, since trying everything is out of reach
once moves are finer or plans longer.

Distance and crashes are measured the same way as rl/evaluate.py, so the scores compare
with the DQN driver's on the same roads. Each run makes a folder in
runs/fast_highway/lookahead/ with every road's result and moves (to replay as video) and
an about.txt, and adds a line to that folder's eval.txt.
"""
import argparse
import json
import pickle
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import config  # first, to limit math threads before numpy loads
from tools.about import write_about

import gymnasium as gym
import highway_env
import numpy as np

gym.register_envs(highway_env)

IDLE, SLOWER = 1, 4
CRASH_SCORE = -10_000.0  # worse than any distance, so any plan that doesn't crash beats one that does
NO_BRAKE_PENALTY = 5_000.0  # --keep-brake: ranks a move below every move with a safe way to brake, above any crash

# Each worker process sets these once (see start_worker).
worker_env = None
guide_model = None  # the DQN driver that ranks moves, with --guide
guide_top_k = None
keep_brake = False


def start_worker(env_config: dict, guide: str | None = None, top_k: int = 2, use_keep_brake: bool = False) -> None:
    """Runs once in each worker process: the road settings, --keep-brake, and the --guide model."""
    global guide_model, guide_top_k, keep_brake
    config.ENV_CONFIG = env_config
    keep_brake = use_keep_brake
    if guide:
        from stable_baselines3 import DQN  # loads torch, so only when needed
        path = Path(guide) / "best_model.zip"
        if not path.is_file():
            path = Path(guide) / "model.zip"
        guide_model = DQN.load(path, device="cpu")
        guide_top_k = top_k


def get_env() -> gym.Env:
    """This worker's simulator, made the first time it's needed."""
    global worker_env
    if worker_env is None:
        worker_env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    return worker_env


def moves_to_try(sim) -> list[int]:
    """The moves to try from here: every allowed one, or with --guide, the guide's top few of them."""
    allowed = sim.action_type.get_available_actions()
    if guide_model is None:
        return allowed

    import torch as th
    obs = sim.observation_type.observe()
    with th.no_grad():
        q_values = guide_model.q_net(guide_model.policy.obs_to_tensor(obs)[0])[0].numpy()
    best_first = sorted(allowed, key=lambda move: -q_values[move])
    return best_first[:guide_top_k]


def save(sim) -> bytes:
    """A copy of the whole simulator, to come back to."""
    return pickle.dumps((sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random))


def load(sim, state: bytes) -> None:
    """Put the simulator back to a saved copy."""
    sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random = pickle.loads(state)


def step(sim, move: int) -> tuple[float, bool, bool]:
    """Drive one second on the simulator. Returns (metres covered, crashed, road over)."""
    _obs, _reward, terminated, truncated, info = sim.step(move)
    metres = info["speed"] / config.decisions_per_second()
    return metres, bool(info["crashed"]), terminated or truncated


def check_tail(sim, state: bytes, tail: int) -> float:
    """Metres over `tail` more seconds keeping the lane (IDLE), or braking (SLOWER) if keeping the lane crashes.

    CRASH_SCORE if both crash.
    """
    for fallback_move in (IDLE, SLOWER):
        load(sim, state)
        metres = 0.0
        crashed = False
        for _ in range(tail):
            gained, crashed, over = step(sim, fallback_move)
            if crashed:
                break
            metres += gained
            if over:
                break  # the road ended without a crash
        if not crashed:
            return metres
    return CRASH_SCORE


def can_brake(sim, state: bytes, seconds: int) -> bool:
    """From `state`, does braking every second for `seconds` seconds avoid a crash?"""
    load(sim, state)
    for _ in range(seconds):
        _metres, crashed, over = step(sim, SLOWER)
        if crashed:
            return False
        if over:
            break
    return True


def plan(sim, state: bytes, depth: int, tail: int, check_braking: bool = False) -> tuple[float, int | None]:
    """The best score reachable from `state` in `depth` seconds, and its first move.

    check_braking (--keep-brake, first move only): moves after which braking alone crashes lose NO_BRAKE_PENALTY.
    """
    load(sim, state)
    best_score, best_move = None, None

    for move in moves_to_try(sim):
        load(sim, state)
        metres, crashed, over = step(sim, move)

        penalty = 0.0
        if check_braking and not crashed and not over:
            after_move = save(sim)
            if not can_brake(sim, after_move, depth - 1 + tail):
                penalty = NO_BRAKE_PENALTY
            load(sim, after_move)

        if crashed:
            score = CRASH_SCORE + metres
        elif over:
            score = metres
        elif depth > 1:
            score = metres + plan(sim, save(sim), depth - 1, tail)[0]
        elif tail:
            score = metres + check_tail(sim, save(sim), tail)
        else:
            score = metres
        score -= penalty

        if best_score is None or score > best_score:
            best_score, best_move = score, move

    return best_score, best_move


def drive_one_road(job: tuple[int, int, int]) -> dict:
    """Drive one road with the Oracle. Returns the same fields rl/evaluate.py does."""
    layout, depth, tail = job
    env = get_env()
    env.reset(seed=layout)
    sim = env.unwrapped
    started = time.time()

    distance = 0.0
    steps = 0
    crashed = False
    actions = []
    while True:
        state = save(sim)
        _score, move = plan(sim, state, depth, tail, keep_brake)
        load(sim, state)
        metres, crashed, over = step(sim, move)
        distance += metres
        steps += 1
        actions.append(int(move))
        if crashed or over:
            break

    return dict(layout=layout, steps=steps, distance=distance, crashed=crashed,
                actions=actions, seconds=round(time.time() - started, 1))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2_000_000, help="First layout (the unseen-layout set by default).")
    parser.add_argument("--depth", type=int, default=3, help="Decisions planned ahead.")
    parser.add_argument("--tail", type=int, default=2, help="Decisions each plan is checked past its end.")
    parser.add_argument("--guide", type=Path, help="An RL run folder whose model ranks the moves (guided search); "
                                                   "without it every available move is tried.")
    parser.add_argument("--keep-brake", action="store_true",
                        help="Prefer first moves after which braking alone doesn't crash (the Planner's fail-safe).")
    parser.add_argument("--top-k", type=int, default=2, help="With --guide, how many of its top moves to explore at each step.")
    parser.add_argument("--workers", type=int, default=config.N_ENVS)
    parser.add_argument("--target-speeds", type=float, nargs="+",
                        help="Speeds FASTER and SLOWER step between, like 0 5 10 15 20 25 30. Defaults to highway-env's 20 25 30.")
    parser.add_argument("--hypothesis", required=True, help="Why this run: what it should show. Goes in about.txt.")
    parser.add_argument("--change", required=True, help="What this run is, or what differs from the last one. Goes in about.txt.")
    return parser.parse_args()


def main():
    args = parse_args()
    layouts = list(range(args.seed, args.seed + args.episodes))

    speeds = ""
    if args.target_speeds:
        action_config = {"type": "DiscreteMetaAction", "target_speeds": args.target_speeds}
        config.ENV_CONFIG = {**config.ENV_CONFIG, "action": action_config}
        speeds = "_speeds" + "-".join(f"{speed:g}" for speed in args.target_speeds)

    name = f"{datetime.now():%Y%m%d_%H%M%S}_perfect_depth{args.depth}_tail{args.tail}"
    if args.guide:
        name += f"_guide{args.top_k}"
    if args.keep_brake:
        name += "_keepbrake"
    name += f"{speeds}_seed{args.seed}_n{args.episodes}"
    out = Path(config.RUNS_FOLDER, config.ENV_FOLDERS[config.ENV_ID], "lookahead") / name
    out.mkdir(parents=True)
    write_about(out, args.change, args.hypothesis, more="Running; the result is added when it ends.")
    print(f"Driving {len(layouts)} layouts from {args.seed}, depth {args.depth}, tail {args.tail}, "
          f"{args.workers} workers -> {out}")

    started = time.time()
    results = []
    guide = str(args.guide) if args.guide else None
    jobs = [(layout, args.depth, args.tail) for layout in layouts]
    with Pool(args.workers, initializer=start_worker,
              initargs=(config.ENV_CONFIG, guide, args.top_k, args.keep_brake)) as pool:
        for done, result in enumerate(pool.imap(drive_one_road, jobs), 1):
            results.append(result)
            if done % max(1, len(layouts) // 20) == 0 or done == len(layouts):
                crash_rate = np.mean([r["crashed"] for r in results])
                mean_distance = np.mean([r["distance"] for r in results])
                print(f"  {done}/{len(layouts)}  crash_rate={crash_rate:.0%}  mean_distance={mean_distance:.0f}m"
                      f"  ({time.time() - started:.0f}s)", flush=True)

    steps = np.array([r["steps"] for r in results])
    distance = np.array([r["distance"] for r in results])
    crash_rate = np.mean([r["crashed"] for r in results])
    mean_speed = distance.sum() / steps.sum() * config.decisions_per_second()
    summary = (f"mean_steps={steps.mean():.1f}/{config.max_episode_steps()}, crash_rate={crash_rate:.0%}, "
               f"mean_speed={mean_speed:.1f}m/s, mean_distance={distance.mean():.0f}m")
    print(summary)

    saved = dict(args=vars(args), env_id=config.ENV_ID, env_config=config.ENV_CONFIG, summary=summary, episodes=results)
    (out / "results.json").write_text(json.dumps(saved, indent=1, default=str))
    with open(out.parent / "eval.txt", "a") as log:
        log.write(f"{datetime.now():%Y-%m-%dT%H:%M}  {out.name}  episodes={len(layouts)}  seed={args.seed}  "
                  f"predict=perfect  depth={args.depth}  tail={args.tail}  {summary}  ({time.time() - started:.0f}s)\n")
    write_about(out, args.change, args.hypothesis,
                result=f"{crash_rate:.0%} crashes, {distance.mean():,.0f} m, {mean_speed:.1f} m/s "
                       f"({len(layouts)} layouts from {args.seed:,})")


if __name__ == "__main__":
    main()
