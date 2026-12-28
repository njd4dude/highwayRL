"""The Planner, built like a real car's: predicted paths, our own car's motion, and a geometry check.

No simulator inside the planner. Once per decision:

(The Forecaster is stack/forecaster.py; the Oracle, stack/oracle.py, is the same search
on exact simulator copies, the ceiling to aim for.)


1. Prediction: each other car gets one or more possible paths for the next 6 s
   (`--predict paths`, from stack/forecaster.py, keeping paths at least `--min-prob` likely;
   or `--predict constant-velocity`, one straight path at its current velocity).
   They're predicted once and don't react to the plans tried below.
2. Candidates: every move sequence `--depth` decisions ahead (each then held
   `--tail` more decisions, keeping on or braking, as in stack/oracle.py).
3. Our car's motion: each sequence is driven by a copy of our car alone (highway-env's
   car model for one car, no traffic), the way a real car knows its own dynamics.
4. Safety check: every frame (0.2 s), a sequence fails if our car comes within the
   car's size plus `--margin-x` metres along the road and `--margin-y` across it of
   any predicted path at that moment. The sequence that goes farthest without failing
   is chosen, its first move driven, and everything is planned again next decision.
   With --keep-brake, a first move is only fully allowed if, after it, braking every
   decision (for the rest of the plan and its check) also stays clear of every car not
   behind us: a fail-safe, so the planner can't count on a lane change it hasn't
   started (being hit from behind while braking is the follower's to avoid). Moves
   that fail this rank below every move that passes, above any that comes too close.
   With --brake-ahead A, that braking check must also stay clear if each car ahead
   brakes at A m/s^2 from now (on each of its forecast sideways tracks): the car ahead
   might slam on its brakes at any time, as real safety rules (e.g. RSS) assume. With
   --brake-if-stuck, when every move comes too close, the Planner brakes. With
   --brake-rank, among moves that fail the braking check, the one whose braking stays
   clear longest wins (before distance), so the check still steers when nothing passes.
   With --wall-prob P, a plan need only stay clear of paths at least P likely (and each
   car's likeliest); the braking check still counts every path, as a backstop.
   With --drift D, a forecast path that drifts more than D metres sideways also gets a
   copy that finishes the lane change (over 2 s from where its drift starts), since a
   car that starts to drift may go all the way: the Forecaster often guesses a half
   lane change for a car that then changes fully.
   With --room R, among sequences that stay clear, room counts too: each second spent with
   less than R metres bumper to bumper to a path in our lane costs --room-weight metres
   of distance for every metre short, so a plan that squeezes in at the minimum loses
   to one with space to spare unless it goes clearly farther. With --room-prob, each car's
   paths count by their probability, so an unlikely path costs little room.
   If every sequence fails, the one that stays clear longest is chosen (usually
   braking or moving away), not the one that goes farthest.

    python -m stack.planner --predict paths --paths runs/fast_highway/paths/<net> --hypothesis ... --change ...
    python -m stack.planner --predict constant-velocity ...

Scores and folders match stack/oracle.py: runs/fast_highway/path_planner/, with
results.json, about.txt and a line in eval.txt.
"""
import argparse
import copy
import json
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import config  # first, to limit math threads before numpy loads
from tools.about import write_about

import gymnasium as gym
import highway_env
import numpy as np
from highway_env.road.road import Road

from stack.forecaster import HORIZON, LANE_WIDTH, PathNet, features, snapshot

gym.register_envs(highway_env)

NAMES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
IDLE, SLOWER = 1, 4
CRASH = -1_000_000.0  # any plan that stays clear beats any that doesn't
LATER = 1_000.0  # among plans that don't stay clear, each frame longer clear is worth more than any distance
NO_BRAKE = 100_000.0  # with --keep-brake: a clear plan with no safe way to brake ranks below every one with it
LENGTH, WIDTH = 5.0, 2.0
DRIFT_START = 0.25  # metres sideways: where a drifting path's lane change is taken to begin
CHANGE_SECONDS = 2.0  # how long that lane change takes

_env = None
_net = None


def init(env_config: dict, paths: str | None) -> None:
    global _net
    config.ENV_CONFIG = env_config
    if paths:
        _net = PathNet.load(Path(paths) / "net.npz")


def get_env() -> gym.Env:
    global _env
    if _env is None:
        _env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    return _env


def frames_per_decision() -> int:
    return config.ENV_CONFIG.get("simulation_frequency", 5) // config.decisions_per_second()


def lane_changes(paths: np.ndarray, seconds: np.ndarray, lanes: int, drift: float) -> tuple[np.ndarray, np.ndarray]:
    """For each path drifting more than `drift` metres sideways, the same path finishing the lane change.

    The full change starts where the path first drifts DRIFT_START metres that way and reaches the next
    lane's centre CHANGE_SECONDS later. Returns the new paths and the index of the path each came from.
    """
    new, source = [], []
    top = LANE_WIDTH * (lanes - 1)
    for i, path in enumerate(paths):
        y = path[:, 1]
        y0 = y[0]
        for sign in (-1, 1):
            side = sign * (y - y0)
            if side.max() <= drift:
                continue
            target = (np.ceil((y0 + drift) / LANE_WIDTH) if sign > 0 else np.floor((y0 - drift) / LANE_WIDTH)) * LANE_WIDTH
            if not 0 <= target <= top or np.abs(y - target).min() < drift:
                continue  # no lane there, or the path already makes the change
            start = int(np.argmax(side > DRIFT_START))
            t0, ys = seconds[start], y[start]
            changed = path.copy()
            changed[start:, 1] = ys + (target - ys) * np.clip((seconds[start:] - t0) / CHANGE_SECONDS, 0, 1)
            new.append(changed)
            source.append(i)
    if not new:
        return np.zeros((0, *paths.shape[1:])), np.zeros(0, int)
    return np.stack(new), np.array(source)


def predicted_paths(sim, predict: str, min_prob: float, details: bool = False, drift: float = 0.0,
                    history: dict | None = None):
    """Every path to keep clear of: (paths x frames x 2) positions, one per frame over HORIZON seconds.

    With `details`, also each path's car (an index into the other cars), its probability,
    and whether it's that car's most likely path.
    """
    fpd = frames_per_decision()
    vehicles, x = features(sim, history)
    now = np.array([v.position for v in vehicles])
    vel = np.array([[v.speed * np.cos(v.heading), v.speed * np.sin(v.heading)] for v in vehicles])
    seconds = np.arange(1, HORIZON * fpd + 1) / fpd  # frame times
    if predict == "constant-velocity":
        paths = now[:, None, :] + vel[:, None, :] * seconds[None, :, None]
        n = len(vehicles)
        return (paths, np.arange(n), np.ones(n), np.ones(n, bool)) if details else paths
    offsets, p = _net(x, vel)  # cars x modes x HORIZON x 2
    keep = p >= min_prob
    keep[np.arange(len(p)), p.argmax(1)] = True  # always the most likely path
    knots = np.concatenate([np.zeros((*offsets.shape[:2], 1, 2)), offsets], axis=2)  # with t=0
    t_knots = np.arange(HORIZON + 1)
    cars, modes = np.where(keep)
    lerp = np.stack([np.stack([np.interp(seconds, t_knots, knots[..., d][c, m]) for d in range(2)], -1)
                     for c, m in zip(cars, modes)])
    paths = now[cars][:, None, :] + lerp
    probs, likely = p[cars, modes], modes == p.argmax(1)[cars]
    if drift > 0:  # a car drifting toward a lane might go all the way: keep clear of that too
        extra, source = lane_changes(paths, seconds, sim.config["lanes_count"], drift)
        paths = np.concatenate([paths, extra])
        cars, probs = np.concatenate([cars, cars[source]]), np.concatenate([probs, probs[source]])
        likely = np.concatenate([likely, np.zeros(len(source), bool)])
    if details:
        return paths, cars, probs, likely
    return paths


def hard_brakes(sim, paths: np.ndarray, cars: np.ndarray, decel: float) -> np.ndarray:
    """For --brake-ahead: each path of a car ahead of us, but with the car braking at `decel` m/s^2 from now until
    it stops (same sideways track), so the keep-brake check holds even if the car ahead brakes as hard as it can."""
    fpd = frames_per_decision()
    seconds = np.arange(1, paths.shape[1] + 1) / fpd
    others = [v for v in sim.road.vehicles if v is not sim.vehicle]
    x0 = np.array([others[c].position[0] for c in cars])
    v0 = np.array([max(others[c].speed * np.cos(others[c].heading), 0.0) for c in cars])
    ahead = x0 > sim.vehicle.position[0]
    t = np.minimum(seconds[None, :], (v0 / decel)[:, None])  # braking stops once the car stands still
    hard = paths.copy()
    hard[:, :, 0] = x0[:, None] + v0[:, None] * t - 0.5 * decel * t ** 2
    return hard[ahead]


class Ego:
    """Our car alone on the road, to work out where each move sequence takes it."""

    def __init__(self, sim):
        self.car = copy.copy(sim.vehicle)
        self.car.road = Road(network=sim.road.network, vehicles=[self.car], np_random=sim.road.np_random)
        self.car.position = sim.vehicle.position.copy()
        self.car.action = dict(sim.vehicle.action)
        self.lanes = sim.config["lanes_count"]
        self.dt = 1 / config.ENV_CONFIG.get("simulation_frequency", 5)

    def save(self) -> tuple:
        c = self.car
        return (c.position.copy(), c.heading, c.speed, c.lane_index, c.target_lane_index, c.target_speed,
                c.speed_index, dict(c.action))

    def load(self, state: tuple) -> None:
        c = self.car
        (pos, c.heading, c.speed, c.lane_index, c.target_lane_index, c.target_speed, c.speed_index, action) = state
        c.position, c.action = pos.copy(), dict(action)
        c.lane = c.road.network.get_lane(c.lane_index)

    def moves(self) -> list[int]:
        c = self.car
        moves = [IDLE]
        if c.lane_index[2] > 0:
            moves.append(0)
        if c.lane_index[2] < self.lanes - 1:
            moves.append(2)
        if c.speed_index < c.target_speeds.size - 1:
            moves.append(3)
        if c.speed_index > 0:
            moves.append(SLOWER)
        return moves

    def drive(self, move: int, frames: int):
        """Positions frame by frame over one decision, as the simulator would drive our car."""
        self.car.act(NAMES[move])
        for _ in range(frames):
            self.car.act()
            self.car.step(self.dt)
            yield self.car.position


def blocked(pos: np.ndarray, paths: np.ndarray, frame: int, mx: float, my: float) -> bool:
    if frame >= paths.shape[1]:
        return False  # past what's predicted
    d = np.abs(paths[:, frame] - pos)
    return bool(np.any((d[:, 0] < LENGTH + mx) & (d[:, 1] < WIDTH + my)))


def run(ego: Ego, paths: np.ndarray, move: int, start_frame: int, args, weights=None,
        walls=None) -> tuple[float, int | None]:
    """Drive one decision from the ego's current state: metres covered (less the --room cost), and the frame it came too close (None if it didn't)."""
    fpd = frames_per_decision()
    x0 = ego.car.position[0]
    room, cost = getattr(args, "room", 0.0), 0.0
    for k, pos in enumerate(ego.drive(move, fpd)):
        if blocked(pos, paths if walls is None else walls, start_frame + k, args.margin_x, args.margin_y):
            return ego.car.position[0] - x0 - cost, start_frame + k
        if room and start_frame + k < paths.shape[1]:
            cost += args.room_weight * tight(pos, paths, start_frame + k, room, args.margin_y, weights) / fpd
    return ego.car.position[0] - x0 - cost, None


def tight(pos: np.ndarray, paths: np.ndarray, frame: int, room: float, my: float, weights=None) -> float:
    """Metres short of `room` between our car and the paths in our lane, bumper to bumper (0 if none is that close).

    Without `weights`, the nearest such path counts in full. With weights (each path's car and probability, for
    --room-prob), each car counts its paths' shortfalls weighted by their probability, and the worst car counts.
    """
    d = np.abs(paths[:, frame] - pos)
    same_lane = d[:, 1] < WIDTH + my
    if not same_lane.any():
        return 0.0
    short = np.clip(room - (d[:, 0] - LENGTH), 0, None) * same_lane
    if weights is None:
        return float(short[same_lane].max())
    cars, probs = weights
    return float(np.bincount(cars, short * probs).max())


def failed(frame: int, metres: float) -> float:
    """The value of a plan that came too close at `frame`: later is better, then farther."""
    return CRASH + LATER * frame + metres


def tail_value(ego: Ego, paths: np.ndarray, state: tuple, frame: int, args, weights=None,
               walls=None) -> tuple[float, int | None]:
    """Metres over `tail` more decisions keeping on, or braking if that comes too close; and the frame it came too close."""
    latest = None
    for fallback in (IDLE, SLOWER):
        ego.load(state)
        metres, f = 0.0, frame
        for _ in range(args.tail):
            gained, hit = run(ego, paths, fallback, f, args, weights, walls)
            if hit is not None:
                latest = hit if latest is None else max(latest, hit)
                break
            metres += gained
            f += frames_per_decision()
        else:
            return metres, None
    return 0.0, latest


def can_brake(ego: Ego, front: np.ndarray, frame: int, decisions: int, args, frames: bool = False):
    """From the ego's current state, does braking every decision stay clear of `front` (the paths not behind us)?

    With `frames`, also how many frames braking stays clear before it comes too close.
    """
    state, start = ego.save(), frame
    for _ in range(decisions):
        _metres, hit = run(ego, front, SLOWER, frame, args)
        if hit is not None:
            ego.load(state)
            return (False, hit - start) if frames else False
        frame += frames_per_decision()
    ego.load(state)
    return (True, frame - start) if frames else True


def plan(ego: Ego, paths: np.ndarray, state: tuple, depth: int, frame: int, args, weights=None,
         hard=None, walls=None) -> tuple[float, list[int]]:
    """The best plan's value and its moves (fewer than `depth` if it comes too close before the end).

    `hard` (top level only, for --brake-ahead): extra paths the keep-brake check must also stay clear of.
    `walls` (for --wall-prob): the paths a plan must not come too close to, if not all of them; the
    keep-brake check still uses all of them.
    """
    ego.load(state)
    best, best_moves = None, [IDLE]
    top = frame == 0 and depth == args.depth
    keep_brake = getattr(args, "keep_brake", False) and top
    if keep_brake:
        front = paths[paths[:, 0, 0] > ego.car.position[0] - LENGTH]
        if hard is not None and len(hard):
            front = np.concatenate([front, hard])
    for move in ego.moves():
        ego.load(state)
        metres, hit = run(ego, paths, move, frame, args, weights, walls)
        rest_moves = []
        no_brake, brake_clear = False, 0
        if keep_brake and hit is None:
            ok, brake_clear = can_brake(ego, front, frame + frames_per_decision(), args.depth - 1 + args.tail, args,
                                        frames=True)
            no_brake = not ok
        if hit is not None:
            value = failed(hit, metres)
        elif depth > 1:
            rest, rest_moves = plan(ego, paths, ego.save(), depth - 1, frame + frames_per_decision(), args, weights,
                                    walls=walls)
            value = rest + metres if rest > CRASH / 2 else rest  # a failed rest keeps its frame-based value
        elif args.tail:
            tail, hit = tail_value(ego, paths, ego.save(), frame + frames_per_decision(), args, weights, walls)
            value = metres + tail if hit is None else failed(hit, metres)
        else:
            value = metres
        if no_brake and value > CRASH / 2:
            value -= NO_BRAKE
            if getattr(args, "brake_rank", False):  # the longer braking stays clear, the better, before distance
                value += LATER * brake_clear
        if best is None or value > best:
            best, best_moves = value, [move] + rest_moves
    if top and getattr(args, "brake_if_stuck", False) and best < CRASH / 2 and SLOWER in ego.moves():
        best_moves = [SLOWER]  # every move comes too close: brake rather than take whichever ranked first
    return best, best_moves


def wall_paths(paths, probs, likely, args):
    """For --wall-prob: the paths a plan must not come too close to (each car's likeliest, and any at least that
    likely); None means all of them."""
    p = getattr(args, "wall_prob", 0.0)
    return paths[(probs >= p) | likely] if p else None


def drive(job: tuple) -> dict:
    layout, args = job
    env = get_env()
    env.reset(seed=layout)
    sim = env.unwrapped
    started = time.time()
    distance, steps, crashed, actions = 0.0, 0, False, []
    history = {}  # each car's speed and sideways position one decision ago, for a Forecaster that uses it
    while True:
        paths, cars, probs, likely = predicted_paths(sim, args.predict, args.min_prob, details=True,
                                                     drift=getattr(args, "drift", 0.0), history=history)
        weights = (cars, probs) if getattr(args, "room_prob", False) else None
        history = snapshot(sim)
        ego = Ego(sim)
        hard = hard_brakes(sim, paths, cars, args.brake_ahead) if getattr(args, "brake_ahead", 0) else None
        walls = wall_paths(paths, probs, likely, args)
        _value, moves = plan(ego, paths, ego.save(), args.depth, 0, args, weights, hard, walls)
        action = moves[0]
        _obs, _r, terminated, truncated, info = env.step(action)
        distance += info["speed"] / config.decisions_per_second()
        steps += 1
        actions.append(int(action))
        crashed = bool(info["crashed"])
        if crashed or terminated or truncated:
            break
    return dict(layout=layout, steps=steps, distance=distance, crashed=crashed, actions=actions,
                seconds=round(time.time() - started, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2_000_000, help="First layout (the unseen-layout set by default).")
    parser.add_argument("--predict", choices=["paths", "constant-velocity"], default="paths")
    parser.add_argument("--paths", type=Path, help="A stack/forecaster.py net folder, for --predict paths.")
    parser.add_argument("--min-prob", type=float, default=0.1, help="Paths less likely than this are ignored.")
    parser.add_argument("--depth", type=int, default=3, help="Decisions planned ahead.")
    parser.add_argument("--tail", type=int, default=2, help="Decisions each plan is checked past its end.")
    parser.add_argument("--margin-x", type=float, default=2.0, help="Metres kept clear along the road, beyond touching.")
    parser.add_argument("--margin-y", type=float, default=0.5, help="Metres kept clear across the road, beyond touching.")
    parser.add_argument("--drift", type=float, default=0.0,
                        help="Metres: a path drifting this far sideways also gets a copy that finishes the lane change (0: off).")
    parser.add_argument("--room", type=float, default=0.0,
                        help="Metres bumper to bumper the planner would like to keep to any path in our lane: each second "
                             "closer costs --room-weight metres of distance for every metre short (0: off).")
    parser.add_argument("--room-weight", type=float, default=1.0)
    parser.add_argument("--room-prob", action="store_true",
                        help="Weight the --room cost by each path's probability (summed per car) instead of counting "
                             "the nearest path in full, so unlikely paths cost little.")
    parser.add_argument("--brake-ahead", type=float, default=0.0,
                        help="With --keep-brake: the braking check must also stay clear if each car ahead brakes "
                             "this hard (m/s^2; the simulator's cars can brake at most 6) from now on.")
    parser.add_argument("--brake-rank", action="store_true",
                        help="With --keep-brake: among moves with no safe way to brake, prefer the one whose braking "
                             "stays clear longest, before distance (instead of distance alone).")
    parser.add_argument("--brake-if-stuck", action="store_true",
                        help="If every move comes too close, brake (instead of the first move tried).")
    parser.add_argument("--wall-prob", type=float, default=0.0,
                        help="Plans need only stay clear of paths at least this likely (and each car's likeliest); "
                             "the keep-brake check and room cost still count every path (0: every path is a wall).")
    parser.add_argument("--keep-brake", action="store_true",
                        help="Prefer first moves after which braking alone still stays clear (a fail-safe).")
    parser.add_argument("--target-speeds", type=float, nargs="+",
                        help="Speeds FASTER and SLOWER step between, like 0 5 10 15 20 25 30. Defaults to highway-env's 20 25 30.")
    parser.add_argument("--workers", type=int, default=config.N_ENVS)
    parser.add_argument("--hypothesis", required=True, help="Why this run. Goes in about.txt.")
    parser.add_argument("--change", required=True, help="What this run is. Goes in about.txt.")
    args = parser.parse_args()
    if (args.predict == "paths") != (args.paths is not None):
        parser.error("--paths goes with --predict paths, and only with it")

    layouts = list(range(args.seed, args.seed + args.episodes))
    speeds = ""
    if args.target_speeds:
        config.ENV_CONFIG = {**config.ENV_CONFIG, "action": {"type": "DiscreteMetaAction", "target_speeds": args.target_speeds}}
        speeds = "_speeds" + "-".join(f"{s:g}" for s in args.target_speeds)
    out = Path(config.RUNS_FOLDER, config.ENV_FOLDERS[config.ENV_ID], "path_planner") / (
        f"{datetime.now():%Y%m%d_%H%M%S}_{args.predict}_depth{args.depth}_tail{args.tail}_mx{args.margin_x:g}{'_keepbrake' if args.keep_brake else ''}{f'_drift{args.drift:g}' if args.drift else ''}{f'_room{args.room:g}w{args.room_weight:g}' if args.room else ''}{'prob' if getattr(args, 'room_prob', False) else ''}{f'_brakeahead{args.brake_ahead:g}' if args.brake_ahead else ''}{'_stuckbrake' if args.brake_if_stuck else ''}{'_brakerank' if args.brake_rank else ''}{f'_wall{args.wall_prob:g}' if args.wall_prob else ''}"
        f"_my{args.margin_y:g}{f'_p{args.min_prob:g}' if args.paths else ''}{speeds}_seed{args.seed}_n{args.episodes}")
    out.mkdir(parents=True)
    write_about(out, args.change, args.hypothesis, more="Running; the result is added when it ends.")
    print(f"Driving {len(layouts)} layouts from {args.seed}, {args.predict} paths -> {out}", flush=True)
    started = time.time()
    results = []
    with Pool(args.workers, initializer=init, initargs=(config.ENV_CONFIG, str(args.paths) if args.paths else None)) as pool:
        for i, r in enumerate(pool.imap(drive, [(layout, args) for layout in layouts]), 1):
            results.append(r)
            if i % max(1, len(layouts) // 10) == 0 or i == len(layouts):
                print(f"  {i}/{len(layouts)}  crash_rate={np.mean([r['crashed'] for r in results]):.0%}  "
                      f"mean_distance={np.mean([r['distance'] for r in results]):.0f}m  ({time.time() - started:.0f}s)", flush=True)
    steps = np.array([r["steps"] for r in results])
    distance = np.array([r["distance"] for r in results])
    crash_rate = np.mean([r["crashed"] for r in results])
    mean_speed = distance.sum() / steps.sum() * config.decisions_per_second()
    summary = (f"mean_steps={steps.mean():.1f}/{config.max_episode_steps()}, crash_rate={crash_rate:.1%}, "
               f"mean_speed={mean_speed:.1f}m/s, mean_distance={distance.mean():.0f}m")
    print(summary)
    (out / "results.json").write_text(json.dumps(dict(args=vars(args), env_id=config.ENV_ID, env_config=config.ENV_CONFIG,
                                                      summary=summary, episodes=results), indent=1, default=str))
    with open(out.parent / "eval.txt", "a") as log:
        log.write(f"{datetime.now():%Y-%m-%dT%H:%M}  {out.name}  {summary}  ({time.time() - started:.0f}s)\n")
    write_about(out, args.change, args.hypothesis,
                result=f"{crash_rate:.1%} crashes, {distance.mean():,.0f} m, {mean_speed:.1f} m/s "
                       f"({len(layouts)} layouts from {args.seed:,})")


if __name__ == "__main__":
    main()
