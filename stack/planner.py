"""The Planner: picks our car's move once per second, using the Forecaster's guesses.

Once per second it does this:

1. Guess where the other cars will go.
   The Forecaster (stack/forecaster.py) gives each car up to 6 possible paths for the
   next 6 seconds, each with a chance (like 38%). The guesses don't react to our plans.
   (Or, with --predict constant-velocity, each car simply keeps its current speed.)

2. Try every plan.
   A plan is 3 moves in a row, one per second, like FASTER, LEFT, IDLE (--depth).
   After its last move, each plan is checked for 2 more seconds (--tail): keep going,
   or brake if keeping going comes too close.

3. Drive each plan in our head.
   A copy of our car, alone on an empty road, drives the plan, 5 frames per second.
   (No simulator of the other cars inside: like a real car, we only know our own car.)

4. Throw out plans that come too close.
   At every frame, a plan is "too close" if our car is within the car's size plus
   --margin-x metres along the road AND --margin-y metres across it of any guessed path.
   With the defaults that's about 7 m along the road and 2.5 m across.

5. Pick the plan that goes farthest, and drive only its first move.
   One second later, everything is planned again.
   If every plan comes too close, pick the one that stays clear the longest.

Options (all off unless you ask for them):
  --keep-brake      Safety check: after the first move, could we still brake every second
                    and stay clear of every car ahead? Moves that fail rank below every move
                    that passes (but above any move that comes too close).
  --brake-ahead A   The braking check must also stay clear if each car ahead brakes at
                    A m/s^2 from now (the simulator's cars can brake at most 6).
  --brake-rank      Among moves that fail the braking check, prefer the one whose braking
                    stays clear the longest, before distance.
  --brake-if-stuck  If every move comes too close, brake.
  --room R          Prefer R metres of space, bumper to bumper, to any path in our lane:
                    each second with less costs --room-weight metres of distance per metre short.
  --room-prob       For --room, count each guessed path by its chance, so unlikely paths cost little.
  --wall-prob P     Plans only need to stay clear of paths at least P likely (and each car's
                    likeliest). The braking check still counts every path.
  --drift D         A guessed path drifting more than D metres sideways also gets a copy that
                    finishes the lane change.
  --min-prob P      Ignore guessed paths less likely than P (each car's likeliest is always kept).
  --cancel          Allow the move back halfway through a lane change out of the top or bottom lane
                    (moves were counted from the lane we're in, so "back" looked like leaving the road).
  --same-merge R    The same-merge check: each car within R metres of us along the road also gets a path where it starts a
                    lane change now, into each lane next to it (simulator's own steering). Only cars
                    in other lanes than ours, into lanes other than ours.
  --same-merge-ours For --same-merge, also into the lane we're in.
                    (--cut-in and --cut-in-ours are the old names, still accepted.)
  --check-every N   Between decisions, every N frames (0.2 s each): get fresh guesses and check the
                    plan we're following still stays clear (and, with --keep-brake, can still brake).
                    If it doesn't, plan again right away. The next decision is then 1 s later.

Example:
    python -m stack.planner --predict paths --paths runs/fast_highway/paths/<net> --hypothesis ... --change ...

Results go in runs/fast_highway/path_planner/<run>/: results.json, about.txt, and a line in eval.txt.
(The Oracle, stack/oracle.py, is the same search on exact copies of the simulator: the best we could hope for.)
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
from highway_env.vehicle.controller import ControlledVehicle

from stack.forecaster import HORIZON, LANE_WIDTH, PathNet, features, snapshot

gym.register_envs(highway_env)

# The 5 moves our car can make.
LEFT, IDLE, RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
MOVE_NAMES = {LEFT: "LANE_LEFT", IDLE: "IDLE", RIGHT: "LANE_RIGHT", FASTER: "FASTER", SLOWER: "SLOWER"}

# How plans are scored. A plan that stays clear scores its distance in metres (a few hundred at most).
TOO_CLOSE_SCORE = -1_000_000.0  # a plan that comes too close scores about this, so it loses to every clear plan
PER_FRAME_CLEAR = 1_000.0  # among plans that come too close, each frame longer clear beats any distance
NO_BRAKE_PENALTY = 100_000.0  # --keep-brake: a clear move with no safe way to brake loses this much

CAR_LENGTH, CAR_WIDTH = 5.0, 2.0  # metres
DRIFT_START = 0.25  # metres sideways: where a drifting path's lane change is taken to begin (--drift)
CHANGE_SECONDS = 2.0  # how long that lane change takes (--drift)

# Each worker process loads these once (see start_worker).
worker_env = None
one_frame_env = None  # for --check-every: the same road, but one frame per step
forecaster_net = None
stepwise_net = None  # for --predict stepwise


def start_worker(env_config: dict, net_folder: str | None, stepwise_folder: str | None = None) -> None:
    """Runs once in each worker process: remember the road settings and load the Forecaster."""
    global forecaster_net, stepwise_net
    config.ENV_CONFIG = env_config
    if net_folder:
        forecaster_net = PathNet.load(Path(net_folder) / "net.npz")
    if stepwise_folder:
        from stack import stepwise
        stepwise_net = stepwise.Net.load(Path(stepwise_folder) / "net.npz")


def get_env() -> gym.Env:
    """This worker's simulator, made the first time it's needed."""
    global worker_env
    if worker_env is None:
        worker_env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
    return worker_env


def get_one_frame_env() -> gym.Env:
    """For --check-every: the same simulator, but each step is one frame (0.2 s), so we can look between decisions.

    The cars move exactly as they do with one step a second; only how often we get to act changes.
    """
    global one_frame_env
    if one_frame_env is None:
        frames_per_second = config.ENV_CONFIG.get("simulation_frequency", 5)
        one_frame_config = {**config.ENV_CONFIG, "policy_frequency": frames_per_second}
        one_frame_env = gym.make(config.ENV_ID, config=one_frame_config)
    return one_frame_env


def frames_per_decision() -> int:
    """Simulator frames per decision (5: the simulator runs at 5 frames a second, and we decide once a second)."""
    frames_per_second = config.ENV_CONFIG.get("simulation_frequency", 5)
    return frames_per_second // config.decisions_per_second()


def option(args, name: str, default):
    """An option's value, or `default` if `args` doesn't have it.

    The Plan viewer replays old runs whose saved options are from before some options existed.
    """
    return getattr(args, name, default)


# ---------------------------------------------------------------------------------------------
# Guessing where the other cars go
# ---------------------------------------------------------------------------------------------

def finished_lane_changes(paths: np.ndarray, frame_times: np.ndarray, lanes: int, drift: float):
    """For --drift: for each path that drifts more than `drift` metres sideways, a copy that finishes the lane change.

    The finished lane change starts at the first frame the path has drifted DRIFT_START metres that way,
    and reaches the next lane's centre CHANGE_SECONDS later.

    Returns (new_paths, came_from): the new paths, and for each one the index of the path it was copied from.
    """
    new_paths = []
    came_from = []
    top_lane_y = LANE_WIDTH * (lanes - 1)

    for index, path in enumerate(paths):
        y = path[:, 1]
        start_y = y[0]

        for direction in (-1, +1):  # -1: drifting toward a lower y, +1: toward a higher y
            sideways = direction * (y - start_y)
            if sideways.max() <= drift:
                continue  # doesn't drift far enough this way

            if direction > 0:
                target_y = np.ceil((start_y + drift) / LANE_WIDTH) * LANE_WIDTH
            else:
                target_y = np.floor((start_y - drift) / LANE_WIDTH) * LANE_WIDTH

            no_lane_there = not (0 <= target_y <= top_lane_y)
            already_changes_lane = np.abs(y - target_y).min() < drift
            if no_lane_there or already_changes_lane:
                continue

            start = int(np.argmax(sideways > DRIFT_START))  # first frame drifted DRIFT_START metres
            change_start_time = frame_times[start]
            change_start_y = y[start]
            progress = np.clip((frame_times[start:] - change_start_time) / CHANGE_SECONDS, 0, 1)  # 0 -> 1

            changed = path.copy()
            changed[start:, 1] = change_start_y + (target_y - change_start_y) * progress
            new_paths.append(changed)
            came_from.append(index)

    if not new_paths:
        return np.zeros((0, *paths.shape[1:])), np.zeros(0, int)
    return np.stack(new_paths), np.array(came_from)


def guessed_paths(sim, predict: str, min_prob: float, details: bool = False, drift: float = 0.0,
                  history: dict | None = None, same_merge: float = 0.0, same_merge_ours: bool = False):
    """Every guessed path of the other cars, as an array: paths x frames x (x, y).

    There's one position per frame (0.2 s) for the next HORIZON seconds.

    With details=True, returns (paths, path_car, path_chance, path_is_likeliest):
      path_car:          which car each path belongs to (an index into the other cars)
      path_chance:       each path's chance, from 0 to 1
      path_is_likeliest: True if it's that car's most likely path
    """
    frames = frames_per_decision()
    cars, car_features = features(sim, history)
    positions = np.array([car.position for car in cars])
    velocities = np.array([[car.speed * np.cos(car.heading), car.speed * np.sin(car.heading)] for car in cars])
    frame_times = np.arange(1, HORIZON * frames + 1) / frames  # 0.2, 0.4, ... 6.0 seconds

    if predict == "stepwise":
        # One path per car: the step-by-step predictor drives every car for HORIZON seconds (stack/stepwise.py).
        from stack import stepwise
        paths = stepwise.rolled_paths(sim, stepwise_net, HORIZON)
        n = len(cars)
        if details:
            return paths, np.arange(n), np.ones(n), np.ones(n, bool)
        return paths

    if predict == "constant-velocity":
        # One path per car: it keeps its current velocity. position + velocity * time, for every frame.
        paths = positions[:, None, :] + velocities[:, None, :] * frame_times[None, :, None]
        n = len(cars)
        if details:
            return paths, np.arange(n), np.ones(n), np.ones(n, bool)
        return paths

    # The Forecaster: for each car, 6 guesses of where it will be 1, 2, ... 6 seconds from now
    # (as offsets from where it is now), and each guess's chance.
    offsets, chances = forecaster_net(car_features, velocities)  # cars x guesses x seconds x (x, y)

    # Which guesses to keep: those at least min_prob likely, and always each car's likeliest.
    likeliest_guess = chances.argmax(1)
    keep = chances >= min_prob
    keep[np.arange(len(chances)), likeliest_guess] = True
    path_car, path_guess = np.where(keep)  # car 0's kept guesses, then car 1's, and so on

    if forecaster_net.per_second == frames:
        # A Forecaster trained on --fine data gives a point every frame already.
        paths = positions[path_car][:, None, :] + offsets[path_car, path_guess]
    else:
        # The Forecaster gives one point per second; fill in the frames in between with straight lines.
        seconds = np.arange(HORIZON + 1)  # 0, 1, ... 6
        path_list = []
        for car, guess in zip(path_car, path_guess):
            points = np.concatenate([np.zeros((1, 2)), offsets[car, guess]])  # starts at offset (0, 0) now
            x_offsets = np.interp(frame_times, seconds, points[:, 0])
            y_offsets = np.interp(frame_times, seconds, points[:, 1])
            path_list.append(positions[car] + np.stack([x_offsets, y_offsets], -1))
        paths = np.stack(path_list)
    path_chance = chances[path_car, path_guess]
    path_is_likeliest = path_guess == likeliest_guess[path_car]

    if drift > 0:  # a car drifting toward a lane might go all the way: keep clear of that too
        extra, came_from = finished_lane_changes(paths, frame_times, sim.config["lanes_count"], drift)
        paths = np.concatenate([paths, extra])
        path_car = np.concatenate([path_car, path_car[came_from]])
        path_chance = np.concatenate([path_chance, path_chance[came_from]])
        path_is_likeliest = np.concatenate([path_is_likeliest, np.zeros(len(came_from), bool)])

    if same_merge > 0:  # the same-merge check: a car near a lane we could move into might move into it too, now
        extra, came_from = same_merge_paths(sim, cars, same_merge, same_merge_ours, len(frame_times))
        if len(extra):
            paths = np.concatenate([paths, extra])
            path_car = np.concatenate([path_car, came_from])
            path_chance = np.concatenate([path_chance, np.full(len(came_from), SAME_MERGE_CHANCE)])
            path_is_likeliest = np.concatenate([path_is_likeliest, np.zeros(len(came_from), bool)])

    if details:
        return paths, path_car, path_chance, path_is_likeliest
    return paths


SAME_MERGE_CHANCE = 0.01  # the chance given to a --same-merge path (it only matters for --room-prob)


def same_merge(args) -> tuple[float, bool]:
    """The --same-merge options (runs saved before the rename call them cut_in)."""
    return (option(args, "same_merge", option(args, "cut_in", 0.0)),
            option(args, "same_merge_ours", option(args, "cut_in_ours", False)))


def same_merge_paths(sim, cars: list, reach: float, ours_too: bool, frame_count: int):
    """For --same-merge (the same-merge check): for each car within `reach` metres of us along the road, a path where it starts a lane
    change now, into each lane next to it, keeping its speed. The lane change uses the simulator's own steering.

    Only cars in other lanes than ours, and only into lanes other than ours, unless ours_too.
    Returns (paths, path_car): frame_count positions per path, one per frame from 0.2 s on.
    """
    seconds_per_frame = 1 / config.ENV_CONFIG.get("simulation_frequency", 5)
    lanes = sim.config["lanes_count"]
    our_lane = sim.vehicle.lane_index[2]
    paths, path_car = [], []
    for index, other in enumerate(cars):
        if abs(other.position[0] - sim.vehicle.position[0]) > reach:
            continue
        start, end, lane = other.lane_index
        if lane == our_lane and not ours_too:
            continue  # a car in our lane moving out can't cut into a lane we're entering beside it
        for new_lane in (lane - 1, lane + 1):
            if not 0 <= new_lane < lanes or (new_lane == our_lane and not ours_too):
                continue
            car = copy.copy(other)
            car.position = other.position.copy()
            car.action = dict(other.action)
            car.impact, car.crashed = None, False
            car.target_lane_index = (start, end, new_lane)
            car.target_speed = other.speed
            path = np.zeros((frame_count, 2))
            for frame in range(frame_count):
                ControlledVehicle.act(car)
                car.step(seconds_per_frame)
                path[frame] = car.position
            paths.append(path)
            path_car.append(index)
    if not paths:
        return np.zeros((0, frame_count, 2)), np.zeros(0, int)
    return np.stack(paths), np.array(path_car)


def braking_paths(sim, paths: np.ndarray, path_car: np.ndarray, deceleration: float) -> np.ndarray:
    """For --brake-ahead: each path of a car ahead of us, redone as if that car brakes at `deceleration` m/s^2
    from now until it stops (keeping the same sideways track).

    So the braking check holds even if the car ahead slams on its brakes.
    """
    frames = frames_per_decision()
    frame_times = np.arange(1, paths.shape[1] + 1) / frames
    other_cars = [car for car in sim.road.vehicles if car is not sim.vehicle]
    my_x = sim.vehicle.position[0]

    braked_paths = []
    for path, car_index in zip(paths, path_car):
        car = other_cars[car_index]
        start_x = car.position[0]
        if not start_x > my_x:
            continue  # only cars ahead of us
        start_speed = max(car.speed * np.cos(car.heading), 0.0)  # speed along the road
        braking_time = np.minimum(frame_times, start_speed / deceleration)  # it stops braking once it stands still
        braked = path.copy()
        braked[:, 0] = start_x + start_speed * braking_time - 0.5 * deceleration * braking_time ** 2
        braked_paths.append(braked)

    if not braked_paths:
        return paths[:0].copy()
    return np.stack(braked_paths)


def wall_paths(paths, path_chance, path_is_likeliest, args):
    """For --wall-prob: the only paths a plan must stay clear of (each car's likeliest, and any at least that likely).

    None means every path (the usual).
    """
    wall_prob = option(args, "wall_prob", 0.0)
    if not wall_prob:
        return None
    return paths[(path_chance >= wall_prob) | path_is_likeliest]


# ---------------------------------------------------------------------------------------------
# Our own car
# ---------------------------------------------------------------------------------------------

class Ego:
    """A copy of our car alone on an empty road, to work out where each plan takes it.

    save() and load() let a plan be tried, then our car put back to try the next one.
    """

    def __init__(self, sim, cancel: bool = False):
        """cancel: for --cancel, count lanes from the lane we're heading to (see allowed_moves)."""
        self.cancel = cancel
        self.car = copy.copy(sim.vehicle)
        self.car.road = Road(network=sim.road.network, vehicles=[self.car], np_random=sim.road.np_random)
        self.car.position = sim.vehicle.position.copy()
        self.car.action = dict(sim.vehicle.action)
        self.lanes = sim.config["lanes_count"]
        self.seconds_per_frame = 1 / config.ENV_CONFIG.get("simulation_frequency", 5)

    def save(self) -> tuple:
        car = self.car
        return (car.position.copy(), car.heading, car.speed, car.lane_index, car.target_lane_index,
                car.target_speed, car.speed_index, dict(car.action))

    def load(self, state: tuple) -> None:
        car = self.car
        (position, car.heading, car.speed, car.lane_index, car.target_lane_index, car.target_speed,
         car.speed_index, action) = state
        car.position = position.copy()
        car.action = dict(action)
        car.lane = car.road.network.get_lane(car.lane_index)

    def allowed_moves(self) -> list[int]:
        """The moves our car can make now: no LEFT in the left lane, no FASTER at top speed, and so on.

        Lanes are counted from the lane we're in. With --cancel, from the lane we're heading to, as the
        simulator does: so halfway through a lane change out of an edge lane, the move back is allowed.
        """
        car = self.car
        lane = car.lane_index[2]
        if self.cancel:
            lane = car.target_lane_index[2]
        moves = [IDLE]
        if lane > 0:
            moves.append(LEFT)
        if lane < self.lanes - 1:
            moves.append(RIGHT)
        if car.speed_index < car.target_speeds.size - 1:
            moves.append(FASTER)
        if car.speed_index > 0:
            moves.append(SLOWER)
        return moves

    def drive(self, move: int, frames: int):
        """Make `move`, then yield our car's position at each of the next `frames` frames."""
        self.car.act(MOVE_NAMES[move])
        for _ in range(frames):
            self.car.act()
            self.car.step(self.seconds_per_frame)
            yield self.car.position


# ---------------------------------------------------------------------------------------------
# Checking a plan
# (too_close and room_shortfall run millions of times, so they work on every path at once with numpy.
#  Their docstrings show the plain loop that gives the same answer.)
# ---------------------------------------------------------------------------------------------

def too_close(my_position, paths: np.ndarray, frame: int, margin_x: float, margin_y: float) -> bool:
    """Is our car too close to any guessed path at this frame?

    Plain version (same answer, 2.3x slower):
        for path in paths:
            other_x, other_y = path[frame]
            if abs(other_x - my_x) < CAR_LENGTH + margin_x and abs(other_y - my_y) < CAR_WIDTH + margin_y:
                return True
        return False
    """
    frames_guessed = paths.shape[1]
    if frame >= frames_guessed:
        return False  # no guesses this far ahead

    my_x, my_y = my_position
    others_x = paths[:, frame, 0]  # every path's x at this frame
    others_y = paths[:, frame, 1]  # every path's y at this frame

    gap_along_road = abs(others_x - my_x)
    gap_across_road = abs(others_y - my_y)

    too_close_along = gap_along_road < CAR_LENGTH + margin_x
    too_close_across = gap_across_road < CAR_WIDTH + margin_y
    return bool((too_close_along & too_close_across).any())  # any path close both ways?


def room_shortfall(my_position, paths: np.ndarray, frame: int, room: float, margin_y: float, weights=None) -> float:
    """For --room: how many metres short of `room` we are, bumper to bumper, to the paths in our lane.

    0 if no path in our lane is that close.
    Without weights, the closest path counts in full.
    With weights (path_car, path_chance), for --room-prob: each path's shortfall is multiplied by its
    chance, the results are added up for each car, and the worst car counts.

    Plain version without weights (same answer, slower):
        worst = 0
        for path in paths:
            other_x, other_y = path[frame]
            if abs(other_y - my_y) < CAR_WIDTH + margin_y:           # in our lane
                bumper_gap = abs(other_x - my_x) - CAR_LENGTH
                worst = max(worst, room - bumper_gap)
        return worst
    """
    my_x, my_y = my_position
    gap_across_road = abs(paths[:, frame, 1] - my_y)
    in_our_lane = gap_across_road < CAR_WIDTH + margin_y
    if not in_our_lane.any():
        return 0.0

    bumper_gap = abs(paths[:, frame, 0] - my_x) - CAR_LENGTH
    shortfall = np.clip(room - bumper_gap, 0, None) * in_our_lane  # 0 for paths not in our lane

    if weights is None:
        return float(shortfall[in_our_lane].max())

    path_car, path_chance = weights
    shortfall_per_car = np.bincount(path_car, weights=shortfall * path_chance)  # added up for each car
    return float(shortfall_per_car.max())


def try_move(ego: Ego, paths: np.ndarray, move: int, start_frame: int, args, weights=None, walls=None):
    """Drive one move for one second, from where our car is now.

    Returns (metres, frame_too_close):
      metres:          how far we went, minus the --room cost
      frame_too_close: the frame where we came too close, or None if we stayed clear
    walls: for --wall-prob, the only paths we must stay clear of (None means all of them).
    """
    frames = frames_per_decision()
    start_x = ego.car.position[0]
    room = option(args, "room", 0.0)
    must_avoid = paths if walls is None else walls
    room_cost = 0.0

    for step, position in enumerate(ego.drive(move, frames)):
        frame = start_frame + step
        if too_close(position, must_avoid, frame, args.margin_x, args.margin_y):
            return ego.car.position[0] - start_x - room_cost, frame
        if room and frame < paths.shape[1]:
            shortfall = room_shortfall(position, paths, frame, room, args.margin_y, weights)
            room_cost += args.room_weight * shortfall / frames

    return ego.car.position[0] - start_x - room_cost, None


def score_too_close(frame: int, metres: float) -> float:
    """The score of a plan that came too close at `frame`: coming too close later is better, then going farther."""
    return TOO_CLOSE_SCORE + PER_FRAME_CLEAR * frame + metres


def check_tail(ego: Ego, paths: np.ndarray, state: tuple, frame: int, args, weights=None, walls=None):
    """After a plan's last move, keep going (IDLE) for --tail more seconds, or brake (SLOWER) if that comes too close.

    Returns (metres, frame_too_close).
    If braking also comes too close, metres is 0 and frame_too_close is the later of the two.
    """
    latest_too_close = None

    for fallback_move in (IDLE, SLOWER):
        ego.load(state)
        metres = 0.0
        current_frame = frame
        stayed_clear = True

        for _ in range(args.tail):
            gained, frame_too_close = try_move(ego, paths, fallback_move, current_frame, args, weights, walls)
            if frame_too_close is not None:
                if latest_too_close is None or frame_too_close > latest_too_close:
                    latest_too_close = frame_too_close
                stayed_clear = False
                break
            metres += gained
            current_frame += frames_per_decision()

        if stayed_clear:
            return metres, None

    return 0.0, latest_too_close


def can_brake(ego: Ego, front_paths: np.ndarray, frame: int, seconds: int, args, frames: bool = False):
    """If our car brakes (SLOWER) every second for `seconds` seconds from here, does it stay clear of `front_paths`?

    Returns True or False. With frames=True, returns (True or False, how many frames braking stayed clear).
    Our car is put back where it started afterwards.
    """
    state = ego.save()
    start_frame = frame

    for _ in range(seconds):
        _metres, frame_too_close = try_move(ego, front_paths, SLOWER, frame, args)
        if frame_too_close is not None:
            ego.load(state)
            if frames:
                return False, frame_too_close - start_frame
            return False
        frame += frames_per_decision()

    ego.load(state)
    if frames:
        return True, frame - start_frame
    return True


# ---------------------------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------------------------

def plan(ego: Ego, paths: np.ndarray, state: tuple, depth: int, frame: int, args, weights=None,
         hard=None, walls=None):
    """Find the best plan from `state`. Returns (score, moves).

    Tries every move, then every move after it, and so on, `depth` moves deep.
    A plan that stays clear scores its distance in metres. A plan that comes too close scores
    about TOO_CLOSE_SCORE (more if it comes too close later), so any clear plan beats any that isn't.
    `moves` can be shorter than `depth` if the best plan comes too close before its end.

    For the first move only (the one we'll actually make), with --keep-brake, the move must also
    pass the braking check, or it loses NO_BRAKE_PENALTY.
      hard:  for --brake-ahead, extra paths (cars ahead braking hard) the braking check must also avoid
      walls: for --wall-prob, the only paths a plan must avoid (None means all of them)
    """
    frames = frames_per_decision()
    ego.load(state)
    best_score, best_moves = None, [IDLE]

    is_first_move = frame == 0 and depth == args.depth
    check_braking = option(args, "keep_brake", False) and is_first_move
    if check_braking:
        # Braking only has to stay clear of cars not behind us (a car behind us must avoid us).
        not_behind = paths[:, 0, 0] > ego.car.position[0] - CAR_LENGTH
        brake_paths = paths[not_behind]
        if hard is not None and len(hard):
            brake_paths = np.concatenate([brake_paths, hard])

    for move in ego.allowed_moves():
        ego.load(state)
        metres, frame_too_close = try_move(ego, paths, move, frame, args, weights, walls)
        later_moves = []

        # The braking check: only for the first move, and only if the move itself stayed clear.
        braking_fails = False
        frames_braking_clear = 0
        if check_braking and frame_too_close is None:
            braking_seconds = args.depth - 1 + args.tail
            braking_ok, frames_braking_clear = can_brake(ego, brake_paths, frame + frames, braking_seconds, args,
                                                         frames=True)
            braking_fails = not braking_ok

        # Score the plan starting with this move.
        if frame_too_close is not None:
            score = score_too_close(frame_too_close, metres)
        elif depth > 1:
            later_score, later_moves = plan(ego, paths, ego.save(), depth - 1, frame + frames, args, weights,
                                            walls=walls)
            if later_score > TOO_CLOSE_SCORE / 2:  # the rest of the plan stays clear
                score = later_score + metres
            else:  # the rest comes too close: keep its "how late" score as it is
                score = later_score
        elif args.tail:
            tail_metres, tail_too_close = check_tail(ego, paths, ego.save(), frame + frames, args, weights, walls)
            if tail_too_close is None:
                score = metres + tail_metres
            else:
                score = score_too_close(tail_too_close, metres)
        else:
            score = metres

        if braking_fails and score > TOO_CLOSE_SCORE / 2:
            score -= NO_BRAKE_PENALTY
            if option(args, "brake_rank", False):
                score += PER_FRAME_CLEAR * frames_braking_clear  # the longer braking stays clear, the better

        if best_score is None or score > best_score:
            best_score = score
            best_moves = [move] + later_moves

    # Every move comes too close: brake, rather than take whichever scored best.
    # (Note: allowed_moves() here sees our car where the last move tried left it, not at `state`.)
    every_move_too_close = best_score < TOO_CLOSE_SCORE / 2
    if is_first_move and option(args, "brake_if_stuck", False) and every_move_too_close and SLOWER in ego.allowed_moves():
        best_moves = [SLOWER]

    return best_score, best_moves


# ---------------------------------------------------------------------------------------------
# Driving a road
# ---------------------------------------------------------------------------------------------

def plan_still_safe(ego: Ego, paths: np.ndarray, moves: list, frames_left: int, args, hard=None, walls=None) -> bool:
    """For --check-every: with fresh guesses, does the plan we're following still stay clear?

    Our car finishes its current move (frames_left more frames), then makes the plan's later moves,
    then the tail, all checked against the fresh guesses. With --keep-brake, it must also still be
    able to brake after the current move, as when the plan was chosen.
    """
    frames = frames_per_decision()
    must_avoid = paths if walls is None else walls

    # Braking only has to stay clear of cars not behind us (as in plan()).
    not_behind = paths[:, 0, 0] > ego.car.position[0] - CAR_LENGTH
    brake_paths = paths[not_behind]
    if hard is not None and len(hard):
        brake_paths = np.concatenate([brake_paths, hard])

    # The rest of the current move. IDLE keeps doing what the move started (a lane change, a new speed).
    for step, position in enumerate(ego.drive(IDLE, frames_left)):
        if too_close(position, must_avoid, step, args.margin_x, args.margin_y):
            return False
    frame = frames_left

    if option(args, "keep_brake", False):
        braking_seconds = args.depth - 1 + args.tail
        if not can_brake(ego, brake_paths, frame, braking_seconds, args):
            return False

    for move in moves[1:]:
        _metres, frame_too_close = try_move(ego, paths, move, frame, args, walls=walls)
        if frame_too_close is not None:
            return False
        frame += frames

    if args.tail:
        _metres, frame_too_close = check_tail(ego, paths, ego.save(), frame, args, walls=walls)
        if frame_too_close is not None:
            return False
    return True


def fresh_guesses(sim, args, history):
    """The Forecaster's guesses now, plus what the options build from them: (paths, weights, hard, walls)."""
    paths, path_car, path_chance, path_is_likeliest = guessed_paths(
        sim, args.predict, args.min_prob, details=True, drift=option(args, "drift", 0.0), history=history,
        same_merge=same_merge(args)[0], same_merge_ours=same_merge(args)[1])
    weights = (path_car, path_chance) if option(args, "room_prob", False) else None
    hard = None
    if option(args, "brake_ahead", 0):
        hard = braking_paths(sim, paths, path_car, args.brake_ahead)
    walls = wall_paths(paths, path_chance, path_is_likeliest, args)
    return paths, weights, hard, walls


def drive_one_road_checking(layout, args) -> dict:
    """drive_one_road with --check-every: one simulator step per frame, checking the plan between decisions."""
    env = get_one_frame_env()
    env.reset(seed=layout)
    sim = env.unwrapped
    started = time.time()
    frames = frames_per_decision()

    distance = 0.0
    frame_count = 0
    crashed = False
    actions = []  # one per frame: the move made then, or IDLE (keep going with the current move)
    replans = 0
    recent = []  # snapshots of the last `frames` frames: the oldest is one second ago, for history
    moves = None
    frames_left = 0  # frames until the current move's second is over

    while True:
        history = recent[0] if len(recent) == frames else {}
        frames_since_plan = frames - frames_left
        action = IDLE

        if frames_left == 0:
            paths, weights, hard, walls = fresh_guesses(sim, args, history)
            ego = Ego(sim, option(args, "cancel", False))
            _score, moves = plan(ego, paths, ego.save(), args.depth, 0, args, weights, hard, walls)
            action = moves[0]
            frames_left = frames
        elif frames_since_plan % args.check_every == 0:
            paths, weights, hard, walls = fresh_guesses(sim, args, history)
            ego = Ego(sim, option(args, "cancel", False))
            if not plan_still_safe(ego, paths, moves, frames_left, args, hard, walls):
                replans += 1
                ego = Ego(sim, option(args, "cancel", False))
                _score, moves = plan(ego, paths, ego.save(), args.depth, 0, args, weights, hard, walls)
                action = moves[0]
                frames_left = frames

        recent.append(snapshot(sim))
        recent = recent[-frames:]

        _obs, _reward, terminated, truncated, info = env.step(action)
        frames_left -= 1
        frame_count += 1
        actions.append(int(action))
        crashed = bool(info["crashed"])
        ended = crashed or terminated or truncated
        # Distance is counted as with one decision a second: the speed at the end of each second
        # (and at the end of the drive), so results compare with runs without --check-every.
        if frame_count % frames == 0 or ended:
            distance += info["speed"]
        if ended:
            break

    steps = -(-frame_count // frames)  # seconds driven, as with one decision a second
    return dict(layout=layout, steps=steps, frames=frame_count, replans=replans, distance=distance,
                crashed=crashed, actions=actions, seconds=round(time.time() - started, 1))


def drive_one_road(job: tuple) -> dict:
    """Drive one road layout with the Planner, from start to crash or end. Runs in a worker process."""
    layout, args = job
    if option(args, "check_every", 0):
        return drive_one_road_checking(layout, args)
    env = get_env()
    env.reset(seed=layout)
    sim = env.unwrapped
    started = time.time()

    distance = 0.0
    steps = 0
    crashed = False
    actions = []
    history = {}  # each car's speed and sideways position one decision ago, for a Forecaster that uses it

    while True:
        paths, path_car, path_chance, path_is_likeliest = guessed_paths(
            sim, args.predict, args.min_prob, details=True, drift=option(args, "drift", 0.0), history=history,
            same_merge=same_merge(args)[0], same_merge_ours=same_merge(args)[1])
        history = snapshot(sim)

        weights = (path_car, path_chance) if option(args, "room_prob", False) else None
        hard = None
        if option(args, "brake_ahead", 0):
            hard = braking_paths(sim, paths, path_car, args.brake_ahead)
        walls = wall_paths(paths, path_chance, path_is_likeliest, args)

        ego = Ego(sim, option(args, "cancel", False))
        _score, moves = plan(ego, paths, ego.save(), args.depth, 0, args, weights, hard, walls)
        action = moves[0]

        _obs, _reward, terminated, truncated, info = env.step(action)
        distance += info["speed"] / config.decisions_per_second()
        steps += 1
        actions.append(int(action))
        crashed = bool(info["crashed"])
        if crashed or terminated or truncated:
            break

    return dict(layout=layout, steps=steps, distance=distance, crashed=crashed, actions=actions,
                seconds=round(time.time() - started, 1))


def run_folder_name(args, speeds: str) -> str:
    """The run folder's name: the time, then every option that's on, like ..._keepbrake_room15w1prob_..."""
    name = f"{datetime.now():%Y%m%d_%H%M%S}_{args.predict}_depth{args.depth}_tail{args.tail}_mx{args.margin_x:g}"
    if args.keep_brake:
        name += "_keepbrake"
    if args.drift:
        name += f"_drift{args.drift:g}"
    if args.room:
        name += f"_room{args.room:g}w{args.room_weight:g}"
    if args.room_prob:
        name += "prob"
    if args.brake_ahead:
        name += f"_brakeahead{args.brake_ahead:g}"
    if args.brake_if_stuck:
        name += "_stuckbrake"
    if args.brake_rank:
        name += "_brakerank"
    if args.wall_prob:
        name += f"_wall{args.wall_prob:g}"
    if args.check_every:
        name += f"_check{args.check_every}"
    if args.cancel:
        name += "_cancel"
    if same_merge(args)[0]:
        name += f"_samemerge{same_merge(args)[0]:g}" + ("ours" if same_merge(args)[1] else "")
    name += f"_my{args.margin_y:g}"
    if args.paths:
        name += f"_p{args.min_prob:g}"
    name += speeds
    name += f"_seed{args.seed}_n{args.episodes}"
    return name


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2_000_000, help="First layout (the unseen-layout set by default).")
    parser.add_argument("--predict", choices=["paths", "constant-velocity", "stepwise"], default="paths")
    parser.add_argument("--stepwise", type=Path,
                        help="For --predict stepwise: a step-by-step predictor net folder (stack/stepwise.py).")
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
    parser.add_argument("--same-merge", "--cut-in", dest="same_merge", type=float, default=0.0,
                        help="The same-merge check, in metres: each car this close along the road, in another lane, also gets paths where it changes lanes now (0: off).")
    parser.add_argument("--same-merge-ours", "--cut-in-ours", dest="same_merge_ours", action="store_true",
                        help="For --same-merge, also into the lane we're in (otherwise only into other lanes).")
    parser.add_argument("--cancel", action="store_true",
                        help="Halfway through a lane change out of an edge lane, allow the move back.")
    parser.add_argument("--check-every", type=int, default=0,
                        help="Between decisions, check the plan every N frames (0.2 s each) with fresh guesses, "
                             "and plan again if it no longer stays clear. 0 = off.")
    parser.add_argument("--target-speeds", type=float, nargs="+",
                        help="Speeds FASTER and SLOWER step between, like 0 5 10 15 20 25 30. Defaults to highway-env's 20 25 30.")
    parser.add_argument("--workers", type=int, default=config.N_ENVS)
    parser.add_argument("--hypothesis", required=True, help="Why this run. Goes in about.txt.")
    parser.add_argument("--change", required=True, help="What this run is. Goes in about.txt.")
    args = parser.parse_args()
    if (args.predict == "paths") != (args.paths is not None):
        parser.error("--paths goes with --predict paths, and only with it")
    if (args.predict == "stepwise") != (args.stepwise is not None):
        parser.error("--stepwise goes with --predict stepwise, and only with it")
    return args


def main():
    args = parse_args()
    layouts = list(range(args.seed, args.seed + args.episodes))

    speeds = ""
    if args.target_speeds:
        action_config = {"type": "DiscreteMetaAction", "target_speeds": args.target_speeds}
        config.ENV_CONFIG = {**config.ENV_CONFIG, "action": action_config}
        speeds = "_speeds" + "-".join(f"{speed:g}" for speed in args.target_speeds)

    out = Path(config.RUNS_FOLDER, config.ENV_FOLDERS[config.ENV_ID], "path_planner") / run_folder_name(args, speeds)
    out.mkdir(parents=True)
    write_about(out, args.change, args.hypothesis, more="Running; the result is added when it ends.")
    print(f"Driving {len(layouts)} layouts from {args.seed}, {args.predict} paths -> {out}", flush=True)

    started = time.time()
    results = []
    net_folder = str(args.paths) if args.paths else None
    jobs = [(layout, args) for layout in layouts]
    with Pool(args.workers, initializer=start_worker, initargs=(config.ENV_CONFIG, net_folder, str(args.stepwise) if args.stepwise else None)) as pool:
        for done, result in enumerate(pool.imap(drive_one_road, jobs), 1):
            results.append(result)
            if done % max(1, len(layouts) // 10) == 0 or done == len(layouts):
                crash_rate = np.mean([r["crashed"] for r in results])
                mean_distance = np.mean([r["distance"] for r in results])
                print(f"  {done}/{len(layouts)}  crash_rate={crash_rate:.0%}  mean_distance={mean_distance:.0f}m  "
                      f"({time.time() - started:.0f}s)", flush=True)

    steps = np.array([r["steps"] for r in results])
    distance = np.array([r["distance"] for r in results])
    crash_rate = np.mean([r["crashed"] for r in results])
    mean_speed = distance.sum() / steps.sum() * config.decisions_per_second()
    summary = (f"mean_steps={steps.mean():.1f}/{config.max_episode_steps()}, crash_rate={crash_rate:.1%}, "
               f"mean_speed={mean_speed:.1f}m/s, mean_distance={distance.mean():.0f}m")
    print(summary)

    saved = dict(args=vars(args), env_id=config.ENV_ID, env_config=config.ENV_CONFIG, summary=summary, episodes=results)
    (out / "results.json").write_text(json.dumps(saved, indent=1, default=str))
    with open(out.parent / "eval.txt", "a") as log:
        log.write(f"{datetime.now():%Y-%m-%dT%H:%M}  {out.name}  {summary}  ({time.time() - started:.0f}s)\n")
    write_about(out, args.change, args.hypothesis,
                result=f"{crash_rate:.1%} crashes, {distance.mean():,.0f} m, {mean_speed:.1f} m/s "
                       f"({len(layouts)} layouts from {args.seed:,})")


if __name__ == "__main__":
    main()
