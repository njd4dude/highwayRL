"""The Forecaster: predict each other car's path for the next 6 s: several possible paths, each with a probability.

This is the kind of prediction real driving stacks use. Once per decision, from what a
sensor could see around each car (28 features: its speed,
lateral motion, and the gap and speed difference to the nearest car ahead and behind in
its own and neighbouring lanes; with history, also how its speed and sideways position
changed over the last second), a network gives MODES possible paths: its position at
each of the next HORIZON seconds, and how likely each path is. Paths are predicted all
at once, not step by step, so errors don't feed back into later steps, but the cars
don't react to what our car plans next (stack/planner.py plans against them with a
safety margin instead, and plans again every decision).

Training uses the usual loss for several paths ("winner takes all"): for each example
only the path closest to what the car really did is moved toward it, and the
probabilities learn which path is right, so the paths spread over different behaviours
(keeping on, braking, changing lane).

    python -m stack.forecaster collect --episodes 2000 --hypothesis ... --change ...
    python -m stack.forecaster train <data folder> --hypothesis ... --change ...
    python -m stack.forecaster score <net folder> --episodes 100

collect drives layouts from 3,000,000 with the 1 decision a second RL model plus 10%
random moves, recording every car's position each second.
score measures, on layouts from 3,900,000 and for cars within 100 m of ours: minADE and
minFDE (the error of the best of the paths, the standard multi-path score), the error
of the most likely path, and constant velocity's, at 3 s and 6 s.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import config  # first, to limit math threads before numpy loads
from tools.about import write_about

import gymnasium as gym
import highway_env
import numpy as np
from highway_env.vehicle.kinematics import Vehicle

gym.register_envs(highway_env)

EGO_RUN = Path("runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/"
               "20261214_195844_dqn_900k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed")
DATA_SEED = 3_000_000
SCORE_SEED = 3_900_000
GAP = 100.0  # metres: gaps beyond this, or no car, read as this
LANE_WIDTH = 4.0
NEAR = 100.0  # metres: cars this close to ours are scored


def lane_count(sim) -> int:
    return sim.config["lanes_count"]


def state_arrays(vehicles) -> dict:
    """What can be seen of each car, as arrays."""
    return dict(
        x=np.array([v.position[0] for v in vehicles]),
        y=np.array([v.position[1] for v in vehicles]),
        speed=np.array([v.speed for v in vehicles]),
        vy=np.array([v.speed * np.sin(v.heading) for v in vehicles]),
        acc=np.array([v.action.get("acceleration", 0.0) if v.action else 0.0 for v in vehicles]),
        lane=np.array([v.lane_index[2] for v in vehicles]),
    )


def snapshot(sim) -> dict:
    """Each car's speed and sideways position now, for the next decision's history."""
    return {id(v): (v.speed, v.position[1]) for v in sim.road.vehicles}


def features(sim, history: dict | None = None) -> tuple[list, np.ndarray]:
    """The other cars and one feature row each (our car is among their neighbours).

    With `history` (a snapshot from one decision ago, empty at the start), each row ends with
    HISTORY_FEATURES more: the change in speed and in sideways position since then, and
    whether the car was seen then.
    """
    vehicles = sim.road.vehicles
    s = state_arrays(vehicles)
    lanes = lane_count(sim)
    others = [i for i, v in enumerate(vehicles) if v is not sim.vehicle]
    dx = s["x"][None, :] - s["x"][:, None]  # [i, j]: how far car j is ahead of car i
    dv = s["speed"][None, :] - s["speed"][:, None]
    length = Vehicle.LENGTH
    rows = []
    for i in others:
        row = [s["speed"][i] / 30, s["acc"][i] / 5, (s["y"][i] - LANE_WIDTH * s["lane"][i]) / LANE_WIDTH,
               s["vy"][i] / 5]
        row += list(np.eye(lanes)[s["lane"][i]])
        for side in (-1, 0, 1):
            lane = s["lane"][i] + side
            exists = 0 <= lane < lanes
            row.append(float(exists))
            in_lane = (s["lane"] == lane)
            in_lane[i] = False
            for ahead in (True, False):
                mask = in_lane & ((dx[i] > 0) if ahead else (dx[i] <= 0))
                if exists and mask.any():
                    j = np.where(mask)[0][np.argmin(np.abs(dx[i][mask]))]
                    gap = min(abs(dx[i, j]) - length, GAP)
                    row += [gap / GAP, dv[i, j] / 10, 1.0]
                else:
                    row += [1.0, 0.0, 0.0]
        if history is not None:
            v = vehicles[i]
            if id(v) in history:
                speed, y = history[id(v)]
                row += [(v.speed - speed) / 10, (v.position[1] - y) / LANE_WIDTH, 1.0]
            else:
                row += [0.0, 0.0, 0.0]
        rows.append(row)
    return [vehicles[i] for i in others], np.array(rows, dtype=np.float32)


def ego_model():
    from stable_baselines3 import DQN
    return DQN.load(EGO_RUN / "best_model.zip", device="cpu")


HISTORY_FEATURES = 3
HORIZON = 6  # seconds of path predicted
MODES = 3  # paths per car, unless train is given --modes
SCALE = 5.0  # metres: targets are divided by this for training
FOLDER = Path(config.RUNS_FOLDER, config.ENV_FOLDERS[config.ENV_ID], "paths")


def velocities(vehicles) -> np.ndarray:
    return np.array([[v.speed * np.cos(v.heading), v.speed * np.sin(v.heading)] for v in vehicles])


def drive(layout: int, env, model, rng) -> dict:
    """One episode: each decision's features for the other cars, and every car's position each second."""
    obs, _ = env.reset(seed=layout)
    sim = env.unwrapped
    others = [i for i, v in enumerate(sim.road.vehicles) if v is not sim.vehicle]
    ego = sim.road.vehicles.index(sim.vehicle)
    xs, vels, positions = [], [], [np.array([v.position.copy() for v in sim.road.vehicles])]
    history = {}
    while True:
        _vehicles, x = features(sim, history)
        history = snapshot(sim)
        xs.append(x)
        vels.append(velocities([sim.road.vehicles[i] for i in others]))
        action = int(rng.integers(5)) if rng.random() < 0.1 else int(model.predict(obs, deterministic=True)[0])
        obs, _r, terminated, truncated, _info = env.step(action)
        positions.append(np.array([v.position.copy() for v in sim.road.vehicles]))
        if terminated or truncated:
            break
    positions = np.array(positions)
    return dict(x=np.array(xs), vel=np.array(vels), pos=positions[:, others], ego=positions[:, ego])


def samples(ep: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, true future offsets (cars x HORIZON x 2) and start velocities, for decisions with a full horizon ahead."""
    T = len(ep["x"])
    xs, ys, vs = [], [], []
    for t in range(T - HORIZON + 1):
        start = ep["pos"][t]
        future = ep["pos"][t + 1:t + 1 + HORIZON] - start[None]  # HORIZON x cars x 2
        xs.append(ep["x"][t])
        ys.append(future.transpose(1, 0, 2))
        vs.append(ep["vel"][t])
    if not xs:
        return np.zeros((0, ep["x"].shape[2])), np.zeros((0, HORIZON, 2)), np.zeros((0, 2))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)


def constant_velocity(vel: np.ndarray) -> np.ndarray:
    """Offsets (cars x HORIZON x 2) if every car keeps its velocity."""
    t = np.arange(1, HORIZON + 1)[None, :, None]
    return vel[:, None, :] * t


def collect(args) -> None:
    out = FOLDER / f"{datetime.now():%Y%m%d_%H%M%S}_data_history_n{args.episodes}"
    out.mkdir(parents=True)
    write_about(out, args.change, args.hypothesis, more="Running; the result is added when it ends.")
    model, rng = ego_model(), np.random.default_rng(0)
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    xs, ys, vs = [], [], []
    started = time.time()
    for n, layout in enumerate(range(DATA_SEED, DATA_SEED + args.episodes), 1):
        x, y, v = samples(drive(layout, env, model, rng))
        xs.append(x), ys.append(y), vs.append(v)
        if n % max(1, args.episodes // 10) == 0:
            print(f"  {n}/{args.episodes} episodes, {sum(len(x) for x in xs):,} samples ({time.time() - started:.0f}s)", flush=True)
    x, y, v = np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)
    np.savez_compressed(out / "data.npz", x=x.astype(np.float32), y=y.astype(np.float32), vel=v.astype(np.float32),
                        history=np.array(True))
    cv = np.linalg.norm(constant_velocity(v) - y, axis=2)
    result = (f"{len(x):,} samples from {args.episodes} layouts, each with {HORIZON} s of path; constant velocity "
              f"ADE {cv.mean():.2f} m, FDE {cv[:, -1].mean():.2f} m on them")
    print(result, "->", out)
    write_about(out, args.change, args.hypothesis, result=result)


class PathNet:
    """The trained network in numpy: features and velocities in, MODES paths and their probabilities out."""

    def __init__(self, weights: dict):
        self.w = weights
        self.inputs = len(weights["mean"])
        last = sorted(k for k in weights if k.startswith("b"))[-1]
        self.modes = len(weights[last]) // (HORIZON * 2 + 1)

    @classmethod
    def load(cls, path: Path) -> "PathNet":
        return cls(dict(np.load(path)))

    def __call__(self, x: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Offsets (cars x MODES x HORIZON x 2) from each car's position now, and probabilities (cars x MODES)."""
        h = (x[:, :self.inputs] - self.w["mean"]) / self.w["std"]  # a net without history ignores those columns
        layers = sorted(k for k in self.w if k.startswith("W"))
        for k in layers[:-1]:
            h = np.maximum(h @ self.w[k] + self.w["b" + k[1:]], 0)
        out = h @ self.w[layers[-1]] + self.w["b" + layers[-1][1:]]
        m = self.modes
        paths = out[:, :m * HORIZON * 2].reshape(-1, m, HORIZON, 2) * SCALE
        paths = paths + constant_velocity(vel)[:, None]
        logits = out[:, m * HORIZON * 2:]
        p = np.exp(logits - logits.max(1, keepdims=True))
        return paths, p / p.sum(1, keepdims=True)


def train(args) -> None:
    import torch as th
    data = np.load(args.data / "data.npz")
    x, y, vel = data["x"], data["y"], data["vel"]
    has_history = "history" in data
    if args.history and not has_history:
        raise SystemExit("--history needs data collected with history")
    if has_history and not args.history:
        x = x[:, :-HISTORY_FEATURES]
    MODES = args.modes
    residual = (y - constant_velocity(vel)) / SCALE  # what to learn: how the path differs from keeping on
    order = np.random.default_rng(0).permutation(len(x))  # the same held-out examples for every seed
    rng = np.random.default_rng(args.seed)
    th.manual_seed(args.seed)
    val, tr = order[: len(x) // 10], order[len(x) // 10:]
    mean, std = x[tr].mean(0), x[tr].std(0) + 1e-6
    sizes = [x.shape[1]] + [args.hidden] * args.layers + [MODES * HORIZON * 2 + MODES]
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [th.nn.Linear(a, b), th.nn.ReLU()]
    net = th.nn.Sequential(*layers[:-1])
    xt, rt = th.tensor((x - mean) / std), th.tensor(residual)
    opt = th.optim.Adam(net.parameters(), lr=1e-3)
    started = time.time()

    def losses(idx):
        out = net(xt[idx])
        paths = out[:, :MODES * HORIZON * 2].reshape(-1, MODES, HORIZON, 2)
        err = (paths - rt[idx][:, None]).norm(dim=3).mean(dim=2)  # examples x MODES
        best = err.argmin(dim=1)
        return err.gather(1, best[:, None]).mean(), th.nn.functional.cross_entropy(out[:, MODES * HORIZON * 2:], best)

    for epoch in range(1, args.epochs + 1):
        net.train()
        for batch in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
            path_loss, mode_loss = losses(th.tensor(batch))
            opt.zero_grad()
            (path_loss + 0.1 * mode_loss).backward()
            opt.step()
        net.eval()
        with th.no_grad():
            path_loss, mode_loss = losses(th.tensor(val))
        print(f"  epoch {epoch}: held-out best-path error {path_loss.item() * SCALE:.3f} m, mode loss {mode_loss.item():.3f} "
              f"({time.time() - started:.0f}s)", flush=True)

    out_dir = FOLDER / (f"{datetime.now():%Y%m%d_%H%M%S}_net_{args.layers}x{args.hidden}_modes{MODES}"
                        f"{'_history' if args.history else ''}_epochs{args.epochs}{f'_seed{args.seed}' if args.seed else ''}")
    out_dir.mkdir(parents=True)
    weights = dict(mean=mean, std=std)
    for k, m in enumerate(m for m in net if isinstance(m, th.nn.Linear)):
        weights[f"W{k}"] = m.weight.detach().numpy().T
        weights[f"b{k}"] = m.bias.detach().numpy()
    np.savez(out_dir / "net.npz", **weights)
    pn = PathNet.load(out_dir / "net.npz")
    paths, p = pn(x[val], vel[val])
    err = np.linalg.norm(paths - y[val][:, None], axis=3)  # examples x MODES x HORIZON
    best = err.mean(2).argmin(1)
    likely = p.argmax(1)
    rows = np.arange(len(val))
    result = (f"held-out examples: best of {MODES} paths ADE {err[rows, best].mean():.2f} m, FDE {err[rows, best, -1].mean():.2f} m; "
              f"most likely path ADE {err[rows, likely].mean():.2f} m; constant velocity ADE "
              f"{np.linalg.norm(constant_velocity(vel[val]) - y[val], axis=2).mean():.2f} m ({HORIZON} s)")
    print(result, "->", out_dir)
    (out_dir / "train.json").write_text(json.dumps(dict(data=str(args.data), epochs=args.epochs, hidden=args.hidden,
                                                        layers=args.layers, modes=MODES, history=args.history, seed=args.seed,
                                                        horizon=HORIZON, result=result), indent=1))
    write_about(out_dir, args.change, args.hypothesis, result=result)


def score(args) -> None:
    net = PathNet.load(args.model / "net.npz")
    model, rng = ego_model(), np.random.default_rng(1)
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    rows = []  # per car-prediction: errors and whether it braked or changed lane
    for layout in range(SCORE_SEED, SCORE_SEED + args.episodes):
        ep = drive(layout, env, model, rng)
        x, y, vel = samples(ep)
        if not len(x):
            continue
        T = len(ep["x"]) - HORIZON + 1
        cars = ep["pos"].shape[1]
        ego_x = np.repeat(ep["ego"][:T, 0], cars)
        near = np.abs(ep["pos"][:T, :, 0].reshape(-1) - ego_x) < NEAR
        speed_now = np.linalg.norm(vel, axis=1)
        moved = (np.abs(y[:, 2, 1]) > 2) | (np.linalg.norm(y[:, 2] - y[:, 1], axis=1) < speed_now - 2)
        paths, p = net(x, vel)
        err = np.linalg.norm(paths - y[:, None], axis=3)
        cv = np.linalg.norm(constant_velocity(vel) - y, axis=2)
        rows.append(dict(err=err[near], p=p[near], cv=cv[near], moved=moved[near]))
    err = np.concatenate([r["err"] for r in rows])
    p = np.concatenate([r["p"] for r in rows])
    cv = np.concatenate([r["cv"] for r in rows])
    moved = np.concatenate([r["moved"] for r in rows])
    n = np.arange(len(err))
    lines = [f"{len(err):,} car-predictions within {NEAR:.0f} m of ours on layouts {SCORE_SEED:,} to "
             f"{SCORE_SEED + args.episodes - 1:,}; {moved.mean():.0%} braked by over 2 m/s or moved over 2 m sideways within 3 s"]
    for h in (3, HORIZON):
        best = err[:, :, :h].mean(2).argmin(1)
        likely = p.argmax(1)
        for name, mask in (("all", np.ones(len(err), bool)), ("braked or changed lane", moved)):
            lines.append(f"{h} s, {name}: best of {net.modes} ADE {err[n, best, :h][mask].mean():.2f} / FDE {err[n, best, h - 1][mask].mean():.2f} m; "
                         f"most likely ADE {err[n, likely, :h][mask].mean():.2f} / FDE {err[n, likely, h - 1][mask].mean():.2f} m; "
                         f"constant velocity ADE {cv[:, :h][mask].mean():.2f} / FDE {cv[:, h - 1][mask].mean():.2f} m")
    print("\n".join(lines))
    (args.model / f"score_n{args.episodes}.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("collect")
    p.add_argument("--episodes", type=int, default=2000)
    p.set_defaults(func=collect)
    p = sub.add_parser("train")
    p.add_argument("data", type=Path)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--modes", type=int, default=MODES, help="Paths per car.")
    p.add_argument("--seed", type=int, default=0, help="Starting weights and example order.")
    p.add_argument("--history", action="store_true", help="Also use the last second's change (data must have it).")
    p.set_defaults(func=train)
    p = sub.add_parser("score")
    p.add_argument("model", type=Path)
    p.add_argument("--episodes", type=int, default=100)
    p.set_defaults(func=score)
    for name in ("collect", "train"):
        sub.choices[name].add_argument("--hypothesis", required=True, help="Why this run. Goes in about.txt.")
        sub.choices[name].add_argument("--change", required=True, help="What this run is. Goes in about.txt.")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
