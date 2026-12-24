"""A driver that plans by trying moves on copies of the simulator: no learning.

Before each decision it copies the simulator, tries every sequence of moves
`--depth` decisions ahead (skipping moves the env says aren't available), and
scores each by the metres it covers without crashing. It drives the first move
of the best sequence, then plans again from scratch next decision (receding
horizon planning). Each finished sequence is then checked `--tail` decisions
further by holding the lane, braking if that crashes, so a plan that only
crashes just past the horizon still counts as a crash.

With --predict perfect (the default) the copies give the exact future: the other cars react to its moves exactly as
they will in the real episode. So it shows how far a driver could go on these
layouts when it knows what traffic will do: a floor for the best possible
distance, not a realistic driver. A deeper search could do better.

Usage (every run needs --hypothesis and --change, as in train.py):
    python -m stack.lookahead --hypothesis "..." --change "..."   # layouts 2,000,000 to 2,000,099, depth 3
    python -m stack.lookahead --episodes 1000 --depth 4 ...
    python -m stack.lookahead --seed 0 --episodes 200 ...  # the 200 fixed layouts
    python -m stack.lookahead --predict constant-velocity ...       # guess other cars keep their speed and heading
    python -m stack.lookahead --predict learned --predictor runs/fast_highway/predictor/<net> ...  # stack/predictor.py
    python -m stack.lookahead --guide runs/<run> --top-k 2 --depth 5 ...  # guided search, below

Guided search (--guide): instead of trying every move at every step of a plan, a
trained RL model ranks the moves by its Q-values from what it would see there, and
only its top `--top-k` are explored. With 2 moves, a 5-decision plan tries 32
sequences, against 3,125 for every sequence; real planners likewise search only
promising candidates (sampled, optimised or suggested by a network), since every
sequence is out of reach once moves are finer or plans longer.

Layouts, distance and crash rate are measured the same way as evaluate.py, so the
scores compare with the models' on the same layouts. Each run makes a folder in
runs/<env>/lookahead/ (runs/fast_highway/lookahead/ for highway-fast-v0) with every episode's result and actions (to replay as video)
and an about.txt saying what the run is, why it was made and how it scored, and
adds a line to that folder's eval.txt.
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
from highway_env.vehicle.kinematics import Vehicle

gym.register_envs(highway_env)

IDLE, SLOWER = 1, 4
CRASH = -10_000.0  # worse than any distance, so any plan that survives beats one that crashes

_env = None  # one simulator per worker process
_net = None  # the learned predictor, with --predict learned
_guide, _top_k = None, None  # the RL model that ranks moves, with --guide


def use_env_config(env_config: dict, predictor: str | None = None, guide: str | None = None, top_k: int = 2) -> None:
    """Set each worker's env settings (workers start fresh, from config.py's), and load the predictor and guide."""
    global _net, _guide, _top_k
    config.ENV_CONFIG = env_config
    if predictor:
        from stack.predictor import Net
        _net = Net.load(Path(predictor) / "net.npz")
    if guide:
        from stable_baselines3 import DQN
        path = Path(guide) / "best_model.zip"
        _guide, _top_k = DQN.load(path if path.is_file() else Path(guide) / "model.zip", device="cpu"), top_k


def candidate_moves(sim) -> list[int]:
    """The moves to explore from here: every available one, or the guide's top few among them."""
    available = sim.action_type.get_available_actions()
    if _guide is None:
        return available
    import torch as th
    obs = sim.observation_type.observe()
    with th.no_grad():
        q = _guide.q_net(_guide.policy.obs_to_tensor(obs)[0])[0].numpy()
    return sorted(available, key=lambda a: -q[a])[:_top_k]


def get_env() -> gym.Env:
    global _env
    if _env is None:
        _env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    return _env


def save(sim) -> bytes:
    return pickle.dumps((sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random))


def load(sim, state: bytes) -> None:
    sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random = pickle.loads(state)


def step(sim, action: int) -> tuple[float, bool, bool]:
    """One decision on the simulator: metres covered, crashed, episode over."""
    if _net is not None:
        from stack.predictor import prepare
        prepare(sim, _net)  # predicted cars choose their next decision; real ones are left alone
    _obs, _reward, terminated, truncated, info = sim.step(action)
    return info["speed"] / config.decisions_per_second(), bool(info["crashed"]), terminated or truncated


def tail_value(sim, state: bytes, tail: int) -> float:
    """Metres over `tail` more decisions holding the lane, or braking if holding crashes."""
    for fallback in (IDLE, SLOWER):
        load(sim, state)
        metres = 0.0
        for _ in range(tail):
            gained, crashed, over = step(sim, fallback)
            if crashed:
                break
            metres += gained
            if over:
                return metres
        else:
            return metres
    return CRASH


def plan(sim, state: bytes, depth: int, tail: int) -> tuple[float, int | None]:
    """The best value reachable from `state` in `depth` decisions, and its first move."""
    load(sim, state)
    best, best_action = None, None
    for action in candidate_moves(sim):
        load(sim, state)
        metres, crashed, over = step(sim, action)
        if crashed:
            value = CRASH + metres
        elif over:
            value = metres
        elif depth > 1:
            value = metres + plan(sim, save(sim), depth - 1, tail)[0]
        elif tail:
            value = metres + tail_value(sim, save(sim), tail)
        else:
            value = metres
        if best is None or value > best:
            best, best_action = value, action
    return best, best_action


def imagine(sim, state: bytes, predict: str) -> bytes:
    """The world the planner searches: the real one, or a guess at it.

    "perfect" plans on exact copies, so it knows what traffic will do. "constant-velocity"
    plans on a copy where every other car keeps its current speed and heading, the
    simplest prediction a real car could make: no braking, no reacting to us.
    """
    if predict == "perfect":
        return state
    load(sim, state)
    if predict == "learned":
        from stack.predictor import make_learned
        make_learned(sim)
        return save(sim)
    for vehicle in sim.road.vehicles:
        if vehicle is not sim.vehicle:
            vehicle.__class__ = Vehicle  # no driver: it just keeps going
            vehicle.action = {"steering": 0, "acceleration": 0}
    return save(sim)


def drive(args: tuple[int, int, int, str]) -> dict:
    """Drive one layout with the planner. Returns the same fields evaluate.py does."""
    layout, depth, tail, predict = args
    env = get_env()
    env.reset(seed=layout)
    sim = env.unwrapped
    started = time.time()
    distance, steps, crashed, actions = 0.0, 0, False, []
    while True:
        state = save(sim)
        _value, action = plan(sim, imagine(sim, state, predict), depth, tail)
        load(sim, state)
        metres, crashed, over = step(sim, action)
        distance += metres
        steps += 1
        actions.append(int(action))
        if crashed or over:
            break
    return dict(layout=layout, steps=steps, distance=distance, crashed=crashed,
                actions=actions, seconds=round(time.time() - started, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2_000_000, help="First layout (the unseen-layout set by default).")
    parser.add_argument("--depth", type=int, default=3, help="Decisions planned ahead.")
    parser.add_argument("--tail", type=int, default=2, help="Decisions each plan is checked past its end.")
    parser.add_argument("--predict", choices=["perfect", "constant-velocity", "learned"], default="perfect",
                        help="Plan on exact copies (perfect), guess every other car keeps its speed and heading "
                             "(constant-velocity), or drive them by a trained predictor (learned, with --predictor).")
    parser.add_argument("--predictor", type=Path, help="A stack/predictor.py net folder, for --predict learned.")
    parser.add_argument("--guide", type=Path, help="An RL run folder whose model ranks the moves (guided search); "
                                                   "without it every available move is tried.")
    parser.add_argument("--top-k", type=int, default=2, help="With --guide, how many of its top moves to explore at each step.")
    parser.add_argument("--workers", type=int, default=config.N_ENVS)
    parser.add_argument("--target-speeds", type=float, nargs="+",
                        help="Speeds FASTER and SLOWER step between, like 0 5 10 15 20 25 30. Defaults to highway-env's 20 25 30.")
    parser.add_argument("--hypothesis", required=True, help="Why this run: what it should show. Goes in about.txt.")
    parser.add_argument("--change", required=True, help="What this run is, or what differs from the last one. Goes in about.txt.")
    args = parser.parse_args()
    if (args.predict == "learned") != (args.predictor is not None):
        parser.error("--predictor goes with --predict learned, and only with it")

    layouts = list(range(args.seed, args.seed + args.episodes))
    speeds = ""
    if args.target_speeds:
        config.ENV_CONFIG = {**config.ENV_CONFIG, "action": {"type": "DiscreteMetaAction", "target_speeds": args.target_speeds}}
        speeds = "_speeds" + "-".join(f"{s:g}" for s in args.target_speeds)
    guided = f"_guide{args.top_k}" if args.guide else ""
    out = Path(config.RUNS_FOLDER, config.ENV_FOLDERS[config.ENV_ID], "lookahead") / f"{datetime.now():%Y%m%d_%H%M%S}_{args.predict}_depth{args.depth}_tail{args.tail}{guided}{speeds}_seed{args.seed}_n{args.episodes}"
    out.mkdir(parents=True)
    write_about(out, args.change, args.hypothesis, more="Running; the result is added when it ends.")
    print(f"Driving {len(layouts)} layouts from {args.seed}, {args.predict} prediction, depth {args.depth}, tail {args.tail}, "
          f"{args.workers} workers -> {out}")

    started = time.time()
    results = []
    with Pool(args.workers, initializer=use_env_config,
              initargs=(config.ENV_CONFIG, str(args.predictor) if args.predictor else None,
                        str(args.guide) if args.guide else None, args.top_k)) as pool:
        for i, result in enumerate(pool.imap(drive, [(layout, args.depth, args.tail, args.predict) for layout in layouts]), 1):
            results.append(result)
            if i % max(1, len(layouts) // 20) == 0 or i == len(layouts):
                crash_rate = np.mean([r["crashed"] for r in results])
                print(f"  {i}/{len(layouts)}  crash_rate={crash_rate:.0%}  mean_distance={np.mean([r['distance'] for r in results]):.0f}m"
                      f"  ({time.time() - started:.0f}s)", flush=True)

    steps = np.array([r["steps"] for r in results])
    distance = np.array([r["distance"] for r in results])
    crash_rate = np.mean([r["crashed"] for r in results])
    mean_speed = distance.sum() / steps.sum() * config.decisions_per_second()
    summary = (f"mean_steps={steps.mean():.1f}/{config.max_episode_steps()}, crash_rate={crash_rate:.0%}, "
               f"mean_speed={mean_speed:.1f}m/s, mean_distance={distance.mean():.0f}m")
    print(summary)
    (out / "results.json").write_text(json.dumps(dict(args=vars(args), env_id=config.ENV_ID, env_config=config.ENV_CONFIG,
                                                      summary=summary, episodes=results), indent=1, default=str))
    with open(out.parent / "eval.txt", "a") as log:
        log.write(f"{datetime.now():%Y-%m-%dT%H:%M}  {out.name}  episodes={len(layouts)}  seed={args.seed}  "
                  f"predict={args.predict}  depth={args.depth}  tail={args.tail}  {summary}  ({time.time() - started:.0f}s)\n")
    write_about(out, args.change, args.hypothesis,
                result=f"{crash_rate:.0%} crashes, {distance.mean():,.0f} m, {mean_speed:.1f} m/s "
                       f"({len(layouts)} layouts from {args.seed:,})")


if __name__ == "__main__":
    main()
