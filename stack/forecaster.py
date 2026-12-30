"""The Forecaster: guesses each other car's path for the next 6 seconds, several possible paths, each with a chance.

This is the kind of prediction real self-driving cars use.

What goes in: once per second, for each other car, 28 numbers a sensor could see:
  - its speed, acceleration, sideways position in its lane, and sideways speed
  - which lane it's in
  - for its own lane and the lanes either side: the gap and speed difference to the
    nearest car ahead and behind
  - (with --history, 3 more: how its speed and sideways position changed in the last second)

What comes out: MODES possible paths per car (its position 1, 2, ... 6 seconds from now)
and a chance for each path, like "keeps going 60%, brakes 25%, changes lane 15%".
(With data from collect --fine: its position every 0.2 s instead, 30 points per path. Cars here
change lane in about a second, so straight lines between 1-second points cut the corners.)

All 6 seconds are guessed at once, not step by step, so a mistake early on doesn't snowball.
The guesses don't react to what our car does: the Planner (stack/planner.py) keeps a safety
margin instead, and plans again every second.

How it learns ("winner takes all", the usual way for several paths): for each example,
only the guessed path closest to what the car really did is moved toward it, and the
chances learn which path tends to be right. So the paths spread out over different
behaviours (keeping on, braking, changing lane) instead of all guessing the average.

    python -m stack.forecaster collect --episodes 2000 [--fine] --hypothesis ... --change ...
    python -m stack.forecaster train <data folder> --hypothesis ... --change ...
    python -m stack.forecaster score <net folder> --episodes 100

collect: drives roads from 3,000,000 with the DQN driver (plus 10% random moves) and records
         every car's position each second (--fine: every frame, 0.2 s).
train:   trains the net on collected data. 10% of the examples are held out to check it.
score:   on roads from 3,900,000, for cars within 100 m of ours, measures how far off the guesses are:
         the best of the paths (minADE / minFDE, the usual score for several paths), the most likely
         path, and "constant velocity" (every car just keeps its speed), at 3 s and 6 s.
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

# The DQN driver that drives our car while data is collected.
EGO_RUN = Path("runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/"
               "20261214_195844_dqn_900k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed")
DATA_SEED = 3_000_000  # first road for collect
SCORE_SEED = 3_900_000  # first road for score
RANDOM_MOVES = 0.1  # share of random moves while collecting

GAP = 100.0  # metres: gaps beyond this, or no car at all, read as this
LANE_WIDTH = 4.0  # metres
NEAR = 100.0  # metres: score only counts cars this close to ours

HISTORY_FEATURES = 3  # extra numbers per car with --history
HORIZON = 6  # seconds of path guessed
MODES = 3  # paths per car, unless train is given --modes
SCALE = 5.0  # metres: training targets are divided by this, so the net sees numbers near 1
FOLDER = Path(config.RUNS_FOLDER, config.ENV_FOLDERS[config.ENV_ID], "paths")


# ---------------------------------------------------------------------------------------------
# What the Forecaster sees of each car
# ---------------------------------------------------------------------------------------------

def snapshot(sim) -> dict:
    """Each car's speed and sideways position now, to work out next second's history numbers."""
    return {id(car): (car.speed, car.position[1]) for car in sim.road.vehicles}


def nearest_car(me, cars, lane: int, ahead: bool):
    """The nearest car to `me` in `lane`, ahead of it (or behind it, if ahead is False). None if there isn't one.

    "Behind" includes a car exactly level with `me`.
    """
    nearest = None
    nearest_distance = None
    for other in cars:
        if other is me or other.lane_index[2] != lane:
            continue
        distance_ahead = other.position[0] - me.position[0]  # negative if behind
        if ahead and not distance_ahead > 0:
            continue
        if not ahead and not distance_ahead <= 0:
            continue
        if nearest is None or abs(distance_ahead) < nearest_distance:
            nearest = other
            nearest_distance = abs(distance_ahead)
    return nearest


def car_features(car, cars, lanes: int, history: dict | None) -> list[float]:
    """The numbers the Forecaster sees for one car (28, or 31 with history)."""
    lane = car.lane_index[2]
    speed = car.speed
    acceleration = car.action.get("acceleration", 0.0) if car.action else 0.0
    sideways_speed = car.speed * np.sin(car.heading)
    offset_in_lane = car.position[1] - LANE_WIDTH * lane  # metres from the lane's centre

    row = [speed / 30, acceleration / 5, offset_in_lane / LANE_WIDTH, sideways_speed / 5]
    row += [1.0 if lane_number == lane else 0.0 for lane_number in range(lanes)]  # which lane, as 1s and 0s

    for side in (-1, 0, +1):  # the lane on one side, its own lane, the lane on the other side
        neighbour_lane = lane + side
        lane_exists = 0 <= neighbour_lane < lanes
        row.append(float(lane_exists))
        for ahead in (True, False):
            other = nearest_car(car, cars, neighbour_lane, ahead) if lane_exists else None
            if other is None:
                row += [1.0, 0.0, 0.0]  # gap "as far as we look", no speed difference, no car
                continue
            distance_ahead = other.position[0] - car.position[0]
            gap = min(abs(distance_ahead) - Vehicle.LENGTH, GAP)  # bumper to bumper
            speed_difference = other.speed - car.speed
            row += [gap / GAP, speed_difference / 10, 1.0]

    if history is not None:
        if id(car) in history:
            speed_before, y_before = history[id(car)]
            row += [(car.speed - speed_before) / 10, (car.position[1] - y_before) / LANE_WIDTH, 1.0]
        else:
            row += [0.0, 0.0, 0.0]  # not seen a second ago
    return row


def features(sim, history: dict | None = None) -> tuple[list, np.ndarray]:
    """The other cars (not ours), and the Forecaster's numbers for each, one row per car.

    Our car counts as a neighbour of the others.
    history: a snapshot from one second ago (empty at the start), to add the history numbers;
             None to leave them out.
    """
    cars = sim.road.vehicles
    lanes = sim.config["lanes_count"]
    other_cars = [car for car in cars if car is not sim.vehicle]
    rows = [car_features(car, cars, lanes, history) for car in other_cars]
    return other_cars, np.array(rows, dtype=np.float32)


def velocities(cars) -> np.ndarray:
    """Each car's velocity: (along the road, across the road) in m/s."""
    return np.array([[car.speed * np.cos(car.heading), car.speed * np.sin(car.heading)] for car in cars])


def constant_velocity(velocity: np.ndarray, per_second: int = 1) -> np.ndarray:
    """Where each car would be at each point of the next HORIZON seconds if it kept its velocity.

    per_second points a second: 1 gives 1, 2, ... 6 s (cars x 6 x 2); 5 gives 0.2, 0.4, ... 6 s (cars x 30 x 2).
    """
    times = np.arange(1, HORIZON * per_second + 1)[None, :, None] / per_second
    return velocity[:, None, :] * times


# ---------------------------------------------------------------------------------------------
# Collecting data
# ---------------------------------------------------------------------------------------------

def load_dqn_driver():
    from stable_baselines3 import DQN  # loads torch, so only when needed
    return DQN.load(EGO_RUN / "best_model.zip", device="cpu")


def drive(layout: int, env, model, rng, per_second: int = 1) -> dict:
    """Drive one road with the DQN driver. Returns, for each second:
    the Forecaster's numbers for every other car and their velocities; and every car's position, and ours.

    per_second: positions recorded this many times a second. Above 1, `env` must step one frame at a
    time (see one_frame_env); the driver still decides once a second and keeps its move in between,
    so the drive is the same as with one step a second.
    """
    obs, _ = env.reset(seed=layout)
    sim = env.unwrapped
    cars = sim.road.vehicles
    other_indexes = [i for i, car in enumerate(cars) if car is not sim.vehicle]
    our_index = cars.index(sim.vehicle)

    feature_rows = []
    car_velocities = []
    positions = [np.array([car.position.copy() for car in cars])]
    history = {}
    frame = 0

    while True:
        if frame % per_second == 0:  # a whole second: record the Forecaster's numbers and choose a move
            _cars, rows = features(sim, history)
            history = snapshot(sim)
            feature_rows.append(rows)
            car_velocities.append(velocities([cars[i] for i in other_indexes]))

            if rng.random() < RANDOM_MOVES:
                action = int(rng.integers(5))
            else:
                action = int(model.predict(obs, deterministic=True)[0])
        else:
            action = 1  # IDLE: keep doing the move chosen at the whole second
        obs, _reward, terminated, truncated, _info = env.step(action)
        frame += 1

        positions.append(np.array([car.position.copy() for car in cars]))
        if terminated or truncated:
            break

    positions = np.array(positions)  # (seconds x per_second) x cars x (x, y)
    return dict(x=np.array(feature_rows), vel=np.array(car_velocities),
                pos=positions[:, other_indexes], ego=positions[:, our_index])


def samples(episode: dict, per_second: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training examples from one drive, one per car per second that has a full HORIZON seconds after it.

    Returns (features, future, velocity):
      features: the Forecaster's numbers
      future:   where the car really went, as offsets from where it was: examples x points x 2
                (points = HORIZON x per_second, the positions drive() recorded)
      velocity: its velocity at the time
    """
    seconds = len(episode["x"])
    points = HORIZON * per_second
    all_features, all_futures, all_velocities = [], [], []
    for t in range(seconds - HORIZON + 1):
        now = t * per_second
        if now + points >= len(episode["pos"]):
            break  # the drive ended before a full HORIZON after this second
        start = episode["pos"][now]  # cars x 2
        future = episode["pos"][now + 1:now + 1 + points] - start[None]  # points x cars x 2
        all_features.append(episode["x"][t])
        all_futures.append(future.transpose(1, 0, 2))  # cars x points x 2
        all_velocities.append(episode["vel"][t])
    if not all_features:
        return np.zeros((0, episode["x"].shape[2])), np.zeros((0, points, 2)), np.zeros((0, 2))
    return np.concatenate(all_features), np.concatenate(all_futures), np.concatenate(all_velocities)


def one_frame_env():
    """The simulator, but each step is one frame (0.2 s) instead of one second."""
    frames_per_second = config.ENV_CONFIG.get("simulation_frequency", 5)
    return gym.make(config.ENV_ID, config={**config.ENV_CONFIG, "policy_frequency": frames_per_second})


def collect(args) -> None:
    fine = "_fine" if args.fine else ""
    out = FOLDER / f"{datetime.now():%Y%m%d_%H%M%S}_data_history{fine}_n{args.episodes}"
    out.mkdir(parents=True)
    write_about(out, args.change, args.hypothesis, more="Running; the result is added when it ends.")
    model = load_dqn_driver()
    rng = np.random.default_rng(0)
    if args.fine:
        env = one_frame_env()
        per_second = config.ENV_CONFIG.get("simulation_frequency", 5)
    else:
        env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
        per_second = 1

    all_features, all_futures, all_velocities = [], [], []
    started = time.time()
    for done, layout in enumerate(range(DATA_SEED, DATA_SEED + args.episodes), 1):
        x, future, velocity = samples(drive(layout, env, model, rng, per_second), per_second)
        all_features.append(x)
        all_futures.append(future)
        all_velocities.append(velocity)
        if done % max(1, args.episodes // 10) == 0:
            count = sum(len(x) for x in all_features)
            print(f"  {done}/{args.episodes} episodes, {count:,} samples ({time.time() - started:.0f}s)", flush=True)

    x = np.concatenate(all_features)
    future = np.concatenate(all_futures)
    velocity = np.concatenate(all_velocities)
    np.savez_compressed(out / "data.npz", x=x.astype(np.float32), y=future.astype(np.float32),
                        vel=velocity.astype(np.float32), history=np.array(True), per_second=np.array(per_second))

    whole_seconds = future[:, per_second - 1::per_second]  # 1, 2, ... 6 s, to compare with other data
    constant_velocity_error = np.linalg.norm(constant_velocity(velocity) - whole_seconds, axis=2)  # examples x HORIZON
    result = (f"{len(x):,} samples from {args.episodes} layouts, each with {HORIZON} s of path; constant velocity "
              f"ADE {constant_velocity_error.mean():.2f} m, FDE {constant_velocity_error[:, -1].mean():.2f} m on them")
    print(result, "->", out)
    write_about(out, args.change, args.hypothesis, result=result)


# ---------------------------------------------------------------------------------------------
# The trained net
# ---------------------------------------------------------------------------------------------

class PathNet:
    """The trained net, in plain numpy: the Forecaster's numbers and velocities in, paths and chances out.

    Weights (saved in net.npz): mean and std to scale the inputs, then W0, b0, W1, b1, ... per layer.
    """

    def __init__(self, weights: dict):
        self.weights = weights
        self.inputs = len(weights["mean"])
        last_bias = sorted(name for name in weights if name.startswith("b"))[-1]
        outputs = len(weights[last_bias])
        self.per_second = int(weights.get("per_second", 1))  # points per second of each path
        self.points = HORIZON * self.per_second
        self.modes = outputs // (self.points * 2 + 1)  # each path has points x 2 numbers, plus 1 for its chance

    @classmethod
    def load(cls, path: Path) -> "PathNet":
        return cls(dict(np.load(path)))

    def __call__(self, x: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (paths, chances):
          paths:   offsets from each car's position now: cars x modes x points x 2
                   (points: 6, one a second; or 30, one a frame, for a net trained on --fine data)
          chances: cars x modes, adding up to 1 for each car
        """
        w = self.weights
        hidden = (x[:, :self.inputs] - w["mean"]) / w["std"]  # a net trained without history ignores those columns

        layer_names = sorted(name for name in w if name.startswith("W"))  # W0, W1, ...
        for name in layer_names[:-1]:
            bias = w["b" + name[1:]]
            hidden = np.maximum(hidden @ w[name] + bias, 0)  # a layer, then ReLU (negatives become 0)
        last = layer_names[-1]
        out = hidden @ w[last] + w["b" + last[1:]]

        # The first modes x HORIZON x 2 outputs are the paths: how each differs from keeping the same velocity.
        m = self.modes
        path_numbers = m * self.points * 2
        paths = out[:, :path_numbers].reshape(-1, m, self.points, 2) * SCALE
        paths = paths + constant_velocity(velocity, self.per_second)[:, None]

        # The last `modes` outputs are the chances, before softmax.
        scores = out[:, path_numbers:]
        exp = np.exp(scores - scores.max(1, keepdims=True))  # softmax (minus the max so exp can't overflow)
        chances = exp / exp.sum(1, keepdims=True)
        return paths, chances


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------

def train(args) -> None:
    import torch as th  # loads slowly, so only when training

    data = np.load(args.data / "data.npz")
    x, future, velocity = data["x"], data["y"], data["vel"]
    data_has_history = "history" in data
    if args.history and not data_has_history:
        raise SystemExit("--history needs data collected with history")
    if data_has_history and not args.history:
        x = x[:, :-HISTORY_FEATURES]  # drop the history numbers
    modes = args.modes
    per_second = int(data["per_second"]) if "per_second" in data else 1
    points = HORIZON * per_second

    # What the net learns: how each path differs from keeping the same velocity (scaled down by SCALE).
    target = (future - constant_velocity(velocity, per_second)) / SCALE

    # Hold out 10% of the examples to check the net. The same 10% for every seed.
    order = np.random.default_rng(0).permutation(len(x))
    rng = np.random.default_rng(args.seed)
    th.manual_seed(args.seed)
    held_out, training = order[: len(x) // 10], order[len(x) // 10:]

    # Scale every input to mean 0 and spread 1 (using the training examples only).
    mean = x[training].mean(0)
    std = x[training].std(0) + 1e-6

    # The net: layers of `hidden` units with ReLU between, and a last layer with the paths and chances.
    sizes = [x.shape[1]] + [args.hidden] * args.layers + [modes * points * 2 + modes]
    layers = []
    for size_in, size_out in zip(sizes, sizes[1:]):
        layers += [th.nn.Linear(size_in, size_out), th.nn.ReLU()]
    net = th.nn.Sequential(*layers[:-1])  # no ReLU after the last layer

    inputs = th.tensor((x - mean) / std)
    targets = th.tensor(target)
    optimizer = th.optim.Adam(net.parameters(), lr=1e-3)
    started = time.time()

    def losses(examples):
        """(path_loss, chance_loss) for these examples.

        path_loss:   how far off the best of the paths is (only the best path learns: "winner takes all")
        chance_loss: how well the chances pick out that best path
        """
        out = net(inputs[examples])
        paths = out[:, :modes * points * 2].reshape(-1, modes, points, 2)
        error = (paths - targets[examples][:, None]).norm(dim=3).mean(dim=2)  # examples x modes
        best = error.argmin(dim=1)
        path_loss = error.gather(1, best[:, None]).mean()
        chance_loss = th.nn.functional.cross_entropy(out[:, modes * points * 2:], best)
        return path_loss, chance_loss

    for epoch in range(1, args.epochs + 1):
        net.train()
        batches = np.array_split(rng.permutation(training), max(1, len(training) // 256))  # about 256 each
        for batch in batches:
            path_loss, chance_loss = losses(th.tensor(batch))
            optimizer.zero_grad()
            (path_loss + 0.1 * chance_loss).backward()
            optimizer.step()

        net.eval()
        with th.no_grad():
            path_loss, chance_loss = losses(th.tensor(held_out))
        print(f"  epoch {epoch}: held-out best-path error {path_loss.item() * SCALE:.3f} m, "
              f"mode loss {chance_loss.item():.3f} ({time.time() - started:.0f}s)", flush=True)

    # Save the weights for PathNet.
    name = f"{datetime.now():%Y%m%d_%H%M%S}_net_{args.layers}x{args.hidden}_modes{modes}"
    if args.history:
        name += "_history"
    if per_second > 1:
        name += "_fine"
    name += f"_epochs{args.epochs}"
    if args.seed:
        name += f"_seed{args.seed}"
    out_dir = FOLDER / name
    out_dir.mkdir(parents=True)

    weights = dict(mean=mean, std=std, per_second=np.array(per_second))
    linear_layers = [layer for layer in net if isinstance(layer, th.nn.Linear)]
    for k, layer in enumerate(linear_layers):
        weights[f"W{k}"] = layer.weight.detach().numpy().T
        weights[f"b{k}"] = layer.bias.detach().numpy()
    np.savez(out_dir / "net.npz", **weights)

    result = held_out_result(PathNet.load(out_dir / "net.npz"), x[held_out], future[held_out], velocity[held_out])
    print(result, "->", out_dir)
    saved = dict(data=str(args.data), epochs=args.epochs, hidden=args.hidden, layers=args.layers, modes=modes,
                 history=args.history, seed=args.seed, horizon=HORIZON, per_second=per_second, result=result)
    (out_dir / "train.json").write_text(json.dumps(saved, indent=1))
    write_about(out_dir, args.change, args.hypothesis, result=result)


def held_out_result(net: PathNet, x, future, velocity) -> str:
    """One line on how far off the saved net's guesses are on the held-out examples.

    Measured at 1, 2, ... 6 s, so nets with 6 and 30 points per path compare.
    """
    paths, chances = net(x, velocity)
    k = net.per_second
    paths, future = paths[:, :, k - 1::k], future[:, k - 1::k]  # the whole seconds only
    error = np.linalg.norm(paths - future[:, None], axis=3)  # examples x modes x HORIZON
    best = error.mean(2).argmin(1)  # each example's best path
    likeliest = chances.argmax(1)  # each example's most likely path
    rows = np.arange(len(x))
    constant_velocity_error = np.linalg.norm(constant_velocity(velocity) - future, axis=2).mean()
    return (f"held-out examples: best of {net.modes} paths ADE {error[rows, best].mean():.2f} m, "
            f"FDE {error[rows, best, -1].mean():.2f} m; most likely path ADE {error[rows, likeliest].mean():.2f} m; "
            f"constant velocity ADE {constant_velocity_error:.2f} m ({HORIZON} s)")


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------

def score(args) -> None:
    net = PathNet.load(args.model / "net.npz")
    model = load_dqn_driver()
    rng = np.random.default_rng(1)
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)

    # For every guess about a car near ours: the errors, the chances, and whether the car braked or changed lane.
    per_road = []
    for layout in range(SCORE_SEED, SCORE_SEED + args.episodes):
        episode = drive(layout, env, model, rng)
        x, future, velocity = samples(episode)
        if not len(x):
            continue

        seconds = len(episode["x"]) - HORIZON + 1
        cars = episode["pos"].shape[1]
        our_x = np.repeat(episode["ego"][:seconds, 0], cars)  # lined up with the examples (second by second, car by car)
        near = np.abs(episode["pos"][:seconds, :, 0].reshape(-1) - our_x) < NEAR

        # "Braked or changed lane" within 3 s: moved over 2 m sideways, or went over 2 m less in
        # the third second than its speed at the start.
        speed_now = np.linalg.norm(velocity, axis=1)
        moved_sideways = np.abs(future[:, 2, 1]) > 2
        third_second = np.linalg.norm(future[:, 2] - future[:, 1], axis=1)
        braked = third_second < speed_now - 2
        braked_or_changed = moved_sideways | braked

        paths, chances = net(x, velocity)
        paths = paths[:, :, net.per_second - 1::net.per_second]  # the whole seconds only
        error = np.linalg.norm(paths - future[:, None], axis=3)  # examples x modes x HORIZON
        cv_error = np.linalg.norm(constant_velocity(velocity) - future, axis=2)  # examples x HORIZON
        per_road.append(dict(err=error[near], p=chances[near], cv=cv_error[near], moved=braked_or_changed[near]))

    error = np.concatenate([r["err"] for r in per_road])
    chances = np.concatenate([r["p"] for r in per_road])
    cv_error = np.concatenate([r["cv"] for r in per_road])
    braked_or_changed = np.concatenate([r["moved"] for r in per_road])
    rows = np.arange(len(error))

    lines = [f"{len(error):,} car-predictions within {NEAR:.0f} m of ours on layouts {SCORE_SEED:,} to "
             f"{SCORE_SEED + args.episodes - 1:,}; {braked_or_changed.mean():.0%} braked by over 2 m/s or moved "
             f"over 2 m sideways within 3 s"]
    for h in (3, HORIZON):  # first 3 seconds, then all 6
        best = error[:, :, :h].mean(2).argmin(1)
        likeliest = chances.argmax(1)
        for name, mask in (("all", np.ones(len(error), bool)), ("braked or changed lane", braked_or_changed)):
            best_ade = error[rows, best, :h][mask].mean()
            best_fde = error[rows, best, h - 1][mask].mean()
            likely_ade = error[rows, likeliest, :h][mask].mean()
            likely_fde = error[rows, likeliest, h - 1][mask].mean()
            cv_ade = cv_error[:, :h][mask].mean()
            cv_fde = cv_error[:, h - 1][mask].mean()
            lines.append(f"{h} s, {name}: best of {net.modes} ADE {best_ade:.2f} / FDE {best_fde:.2f} m; "
                         f"most likely ADE {likely_ade:.2f} / FDE {likely_fde:.2f} m; "
                         f"constant velocity ADE {cv_ade:.2f} / FDE {cv_fde:.2f} m")

    print("\n".join(lines))
    (args.model / f"score_n{args.episodes}.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("collect")
    command.add_argument("--episodes", type=int, default=2000)
    command.add_argument("--fine", action="store_true", help="Record positions every frame (0.2 s), not every second.")
    command.set_defaults(func=collect)

    command = commands.add_parser("train")
    command.add_argument("data", type=Path)
    command.add_argument("--epochs", type=int, default=15)
    command.add_argument("--hidden", type=int, default=256)
    command.add_argument("--layers", type=int, default=2)
    command.add_argument("--modes", type=int, default=MODES, help="Paths per car.")
    command.add_argument("--seed", type=int, default=0, help="Starting weights and example order.")
    command.add_argument("--history", action="store_true", help="Also use the last second's change (data must have it).")
    command.set_defaults(func=train)

    command = commands.add_parser("score")
    command.add_argument("model", type=Path)
    command.add_argument("--episodes", type=int, default=100)
    command.set_defaults(func=score)

    for name in ("collect", "train"):
        commands.choices[name].add_argument("--hypothesis", required=True, help="Why this run. Goes in about.txt.")
        commands.choices[name].add_argument("--change", required=True, help="What this run is. Goes in about.txt.")

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
