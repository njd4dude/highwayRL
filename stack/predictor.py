"""Learned prediction of the other cars, for the planner (stack/lookahead.py --predict learned).

The other cars in highway-env follow fixed rules (IDM for speed, MOBIL for lane
changes), but a real car can't know them. Each car's desired speed and its
lane-change timing are hidden. This module learns how cars behave from what can be
seen: each car's speed, lateral position and motion, its acceleration over the last
simulated frame (what a tracker measures), and the gap and speed difference to the
nearest car ahead and behind in its own lane and each neighbouring lane.

A small network predicts, for each car and each decision, its mean acceleration
over the next decision and whether it starts a lane change left, right or not at
all. In the planner, every other car is replaced by a LearnedVehicle that drives
those predictions, asked again before each decision, so predicted cars react to
the planned moves of our car and of each other (closed loop).

    python -m stack.predictor collect --episodes 1000 --hypothesis ... --change ...
    python -m stack.predictor train <data folder> --hypothesis ... --change ...
    python -m stack.predictor score <model folder> --episodes 100   # ADE/FDE of each prediction

collect drives layouts from 3,000,000 (kept apart from training and test layouts)
with a 1 decision a second RL model plus 10% random moves, and saves every other
car's features and what it did next. score replays held-out episodes and, from
every decision, predicts each nearby car 3 decisions ahead with constant velocity
and with the network, our car repeating its real moves, against where cars really
went: ADE (mean error of predicted positions, metres) and FDE (error at the end).
"""
import argparse
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import config  # first, to limit math threads before numpy loads
from tools.about import write_about

import gymnasium as gym
import highway_env
import numpy as np
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.kinematics import Vehicle

gym.register_envs(highway_env)

EGO_RUN = Path("runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/"
               "20261214_195844_dqn_900k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed")
DATA_SEED = 3_000_000
SCORE_SEED = 3_900_000
GAP = 100.0  # metres: gaps beyond this, or no car, read as this
LANE_WIDTH = 4.0
HORIZON = 3  # decisions predicted ahead when scoring
NEAR = 100.0  # metres: cars this close to ours are scored
FOLDER = Path(config.RUNS_FOLDER, config.ENV_FOLDERS[config.ENV_ID], "predictor")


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


def features(sim) -> tuple[list, np.ndarray]:
    """The other cars and one feature row each (our car is among their neighbours)."""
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
        rows.append(row)
    return [vehicles[i] for i in others], np.array(rows, dtype=np.float32)


class Net:
    """A small network in numpy: fast enough to call before every planned decision."""

    def __init__(self, weights: dict):
        self.w = weights

    @classmethod
    def load(cls, path: Path) -> "Net":
        return cls(dict(np.load(path)))

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = (x - self.w["mean"]) / self.w["std"]
        layers = sorted(k for k in self.w if k.startswith("W"))
        for k in layers[:-1]:
            h = np.maximum(h @ self.w[k] + self.w["b" + k[1:]], 0)
        out = h @ self.w[layers[-1]] + self.w["b" + layers[-1][1:]]
        logits = out[:, 1:]
        p = np.exp(logits - logits.max(1, keepdims=True))
        return out[:, 0] * self.w["acc_scale"], p / p.sum(1, keepdims=True)


class LearnedVehicle(ControlledVehicle):
    """A car that drives what the predictor said: a set acceleration, and a lane to steer to."""

    planned_acc = 0.0

    def act(self, action=None):
        Vehicle.act(self, {"steering": self.steering_control(self.target_lane_index),
                           "acceleration": self.planned_acc})


def make_learned(sim) -> None:
    """Replace every other car with a LearnedVehicle, guessing the lane it's heading for from its motion."""
    lanes = lane_count(sim)
    for v in sim.road.vehicles:
        if v is sim.vehicle:
            continue
        heading_y = v.position[1] + v.speed * np.sin(v.heading) * 1.5
        lane = int(np.clip(round(heading_y / LANE_WIDTH), 0, lanes - 1))
        v.target_lane_index = (*v.lane_index[:2], lane)
        v.__class__ = LearnedVehicle


def prepare(sim, net: Net) -> None:
    """Ask the network what each LearnedVehicle does over the next decision."""
    if not any(isinstance(v, LearnedVehicle) for v in sim.road.vehicles):
        return
    vehicles, x = features(sim)
    acc, p = net(x)
    lanes = lane_count(sim)
    for v, a, probs in zip(vehicles, acc, p):
        if not isinstance(v, LearnedVehicle):
            continue
        v.planned_acc = float(a)
        changing = v.target_lane_index[2] != v.lane_index[2]
        move = int(np.argmax(probs)) - 1  # -1 left, 0 none, 1 right
        if move and not changing and 0 <= v.lane_index[2] + move < lanes:
            v.target_lane_index = (*v.lane_index[:2], v.lane_index[2] + move)


# ---- collecting data -------------------------------------------------------------------------

def ego_model():
    from stable_baselines3 import DQN
    return DQN.load(EGO_RUN / "best_model.zip", device="cpu")


def collect(args) -> None:
    out = FOLDER / f"{datetime.now():%Y%m%d_%H%M%S}_data_n{args.episodes}"
    out.mkdir(parents=True)
    write_about(out, args.change, args.hypothesis, more="Running; the result is added when it ends.")
    model, rng = ego_model(), np.random.default_rng(0)
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    xs, accs, moves, episodes = [], [], [], []
    started = time.time()
    for n, layout in enumerate(range(DATA_SEED, DATA_SEED + args.episodes), 1):
        obs, _ = env.reset(seed=layout)
        sim, actions = env.unwrapped, []
        while True:
            vehicles, x = features(sim)
            speed = np.array([v.speed for v in vehicles])
            target = np.array([v.target_lane_index[2] for v in vehicles])
            action = int(rng.integers(5)) if rng.random() < 0.1 else int(model.predict(obs, deterministic=True)[0])
            obs, _r, terminated, truncated, _info = env.step(action)
            actions.append(action)
            xs.append(x)
            accs.append((np.array([v.speed for v in vehicles]) - speed) * config.decisions_per_second())
            moves.append(np.array([v.target_lane_index[2] for v in vehicles]) - target + 1)
            if terminated or truncated:
                break
        episodes.append(dict(layout=layout, actions=actions))
        if n % max(1, args.episodes // 10) == 0:
            print(f"  {n}/{args.episodes} episodes, {sum(len(x) for x in xs):,} samples ({time.time() - started:.0f}s)", flush=True)
    x, acc, move = np.concatenate(xs), np.concatenate(accs), np.concatenate(moves)
    np.savez_compressed(out / "data.npz", x=x, acc=acc.astype(np.float32), move=move.astype(np.int64))
    (out / "episodes.json").write_text(json.dumps(dict(ego=str(EGO_RUN), episodes=episodes)))
    counts = np.bincount(move, minlength=3)
    result = (f"{len(x):,} samples from {args.episodes} layouts; lane changes left {counts[0]:,}, none {counts[1]:,}, "
              f"right {counts[2]:,}; acceleration mean {acc.mean():.2f}, std {acc.std():.2f} m/s2")
    print(result, "->", out)
    write_about(out, args.change, args.hypothesis, result=result)


# ---- training --------------------------------------------------------------------------------

def train(args) -> None:
    import torch as th
    data = np.load(args.data / "data.npz")
    x, acc, move = data["x"], data["acc"], data["move"]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(x))
    val = order[: len(x) // 10]
    tr = order[len(x) // 10:]
    mean, std = x[tr].mean(0), x[tr].std(0) + 1e-6
    acc_scale = float(acc[tr].std())
    sizes = [x.shape[1]] + [args.hidden] * args.layers + [4]
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [th.nn.Linear(a, b), th.nn.ReLU()]
    net = th.nn.Sequential(*layers[:-1])
    xt = th.tensor((x - mean) / std)
    at = th.tensor(acc / acc_scale)
    mt = th.tensor(move)
    weight = th.tensor(len(tr) / (3 * np.bincount(move[tr], minlength=3).clip(1)), dtype=th.float32) ** 0.5
    opt = th.optim.Adam(net.parameters(), lr=1e-3)
    started = time.time()

    def losses(idx):
        out = net(xt[idx])
        return (th.nn.functional.mse_loss(out[:, 0], at[idx]),
                th.nn.functional.cross_entropy(out[:, 1:], mt[idx], weight=weight))

    for epoch in range(1, args.epochs + 1):
        net.train()
        for batch in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
            a_loss, m_loss = losses(th.tensor(batch))
            opt.zero_grad()
            (a_loss + m_loss).backward()
            opt.step()
        net.eval()
        with th.no_grad():
            a_loss, m_loss = losses(th.tensor(val))
        print(f"  epoch {epoch}: held-out acceleration error {a_loss.sqrt().item() * acc_scale:.3f} m/s2, "
              f"lane loss {m_loss.item():.3f} ({time.time() - started:.0f}s)", flush=True)

    with th.no_grad():
        out = net(xt[th.tensor(val)]).numpy()
    rmse = float(np.sqrt(np.mean((out[:, 0] * acc_scale - acc[val]) ** 2)))
    rmse_zero = float(np.sqrt(np.mean(acc[val] ** 2)))
    rmse_now = float(np.sqrt(np.mean((x[val, 1] * 5 - acc[val]) ** 2)))
    pred = out[:, 1:].argmax(1)
    truth = move[val]
    changes = truth != 1
    caught = float(np.mean(pred[changes] == truth[changes])) if changes.any() else float("nan")
    false = float(np.mean(pred[~changes] != 1))
    result = (f"held-out acceleration error {rmse:.2f} m/s2 (keeping speed {rmse_zero:.2f}, keeping the last "
              f"frame's acceleration {rmse_now:.2f}); lane changes caught {caught:.0%} of {changes.sum():,}, "
              f"false alarms {false:.1%} of {(~changes).sum():,}")
    print(result)
    out_dir = FOLDER / f"{datetime.now():%Y%m%d_%H%M%S}_net_{args.layers}x{args.hidden}_epochs{args.epochs}"
    out_dir.mkdir(parents=True)
    weights = dict(mean=mean, std=std, acc_scale=np.array(acc_scale))
    linears = [m for m in net if isinstance(m, th.nn.Linear)]
    for k, m in enumerate(linears):
        weights[f"W{k}"] = m.weight.detach().numpy().T
        weights[f"b{k}"] = m.bias.detach().numpy()
    np.savez(out_dir / "net.npz", **weights)
    (out_dir / "train.json").write_text(json.dumps(dict(data=str(args.data), **{k: v for k, v in vars(args).items()
                                                        if k not in ("func", "data")}, result=result), indent=1))
    write_about(out_dir, args.change, args.hypothesis, result=result)
    print("->", out_dir)


# ---- scoring ---------------------------------------------------------------------------------

def save(sim) -> bytes:
    return pickle.dumps((sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random))


def load(sim, state: bytes) -> None:
    sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random = pickle.loads(state)


def score(args) -> None:
    from stack.lookahead import imagine
    net = Net.load(args.model / "net.npz")
    model, rng = ego_model(), np.random.default_rng(1)
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    errors = {name: [] for name in ("constant-velocity", "learned")}
    moved = []  # whether each scored car braked or changed lane over the horizon
    for layout in range(SCORE_SEED, SCORE_SEED + args.episodes):
        obs, _ = env.reset(seed=layout)
        sim = env.unwrapped
        states, actions, positions = [], [], []
        while True:  # the real episode
            states.append(save(sim))
            positions.append({id(v): v.position.copy() for v in sim.road.vehicles})
            action = int(rng.integers(5)) if rng.random() < 0.1 else int(model.predict(obs, deterministic=True)[0])
            obs, _r, terminated, truncated, _info = env.step(action)
            actions.append(action)
            if terminated or truncated:
                break
        states.append(save(sim))
        for t in range(len(actions) - HORIZON):
            load(sim, states[t])
            real = []
            for k in range(1, HORIZON + 1):
                load(sim, states[t + k])
                real.append(np.array([v.position.copy() for v in sim.road.vehicles]))
            load(sim, states[t])
            ego_x = sim.vehicle.position[0]
            near = np.array([v is not sim.vehicle and abs(v.position[0] - ego_x) < NEAR for v in sim.road.vehicles])
            start_speed = np.array([v.speed for v in sim.road.vehicles])
            lane_now = np.array([v.lane_index[2] for v in sim.road.vehicles])
            load(sim, states[t + HORIZON])
            end_speed = np.array([v.speed for v in sim.road.vehicles])
            lane_end = np.array([v.lane_index[2] for v in sim.road.vehicles])
            moved.append(((end_speed < start_speed - 2) | (lane_end != lane_now))[near])
            for name in errors:
                load(sim, states[t])
                if name == "learned":
                    make_learned(sim)
                else:
                    load(sim, imagine(sim, states[t], "constant-velocity"))
                guess = []
                for k in range(HORIZON):
                    if name == "learned":
                        prepare(sim, net)
                    sim.step(actions[t + k])
                    guess.append(np.array([v.position.copy() for v in sim.road.vehicles]))
                err = np.stack([np.linalg.norm(g - r, axis=1) for g, r in zip(guess, real)], 1)  # cars x horizon
                errors[name].append(err[near])
    moved = np.concatenate(moved)
    lines = [f"{len(moved):,} car-predictions within {NEAR:.0f} m of ours, {HORIZON} decisions ahead, "
             f"layouts {SCORE_SEED:,} to {SCORE_SEED + args.episodes - 1:,}; {moved.mean():.0%} of them braked by "
             f"over 2 m/s or changed lane"]
    for name, errs in errors.items():
        e = np.concatenate(errs)
        lines.append(f"{name}: ADE {e.mean():.2f} m, FDE {e[:, -1].mean():.2f} m; cars that braked or changed lane "
                     f"ADE {e[moved].mean():.2f} m, FDE {e[moved, -1].mean():.2f} m")
    print("\n".join(lines))
    (args.model / f"score_n{args.episodes}.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("collect")
    p.add_argument("--episodes", type=int, default=1000)
    p.set_defaults(func=collect)
    p = sub.add_parser("train")
    p.add_argument("data", type=Path)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.set_defaults(func=train)
    p = sub.add_parser("score")
    p.add_argument("model", type=Path)
    p.add_argument("--episodes", type=int, default=50)
    p.set_defaults(func=score)
    for p in sub.choices.values():
        if p.get_default("func") is not score:
            p.add_argument("--hypothesis", required=True, help="Why this run. Goes in about.txt.")
            p.add_argument("--change", required=True, help="What this run is. Goes in about.txt.")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
