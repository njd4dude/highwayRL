"""The step-by-step predictor, brought back for a fair comparison with the Forecaster.

It was removed on 2026-12-24 (last in git at 29f4422, stack/predictor.py). Its network
predicts, for each other car, its acceleration over the next second and whether it
starts a lane change. It used to drive the cars inside a copy of the simulator for
every plan of the simulator-based planner. Here it makes paths for the simulator-free
Planner instead, so both predictors are tested in the same Planner:

    once per decision: copy the road, let the predictor drive every other car for 6 s,
    asking it again every second (our car keeps its speed and lane), and record each
    car's position every frame (0.2 s). That gives one 6 s path per car.

The copy only moves the cars (highway-env's car physics, as the predictor always used);
the Planner's search then checks these paths the same way as the Forecaster's.

    python -m stack.planner --predict stepwise --stepwise runs/fast_highway/predictor/<net> ...

features, Net, LearnedVehicle and make_learned are unchanged from stack/predictor.py.
"""
import copy
from types import SimpleNamespace

import numpy as np
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.kinematics import Vehicle

GAP = 100.0  # metres: gaps beyond this, or no car, read as this
LANE_WIDTH = 4.0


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
    """A small network in numpy."""

    def __init__(self, weights: dict):
        self.w = weights

    @classmethod
    def load(cls, path) -> "Net":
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
    """Ask the network what each LearnedVehicle does over the next second."""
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


def rolled_paths(sim, net: Net, seconds: int) -> np.ndarray:
    """One path per other car: where the predictor drives it, every frame for `seconds`. cars x frames x (x, y).

    The cars come in the same order as the Planner's (sim.road.vehicles without ours).
    """
    road = copy.deepcopy(sim.road)
    me = road.vehicles[sim.road.vehicles.index(sim.vehicle)]
    world = SimpleNamespace(road=road, vehicle=me, config=sim.config)
    for v in road.vehicles:
        v.collidable = False  # the copy only moves cars; the Planner does the safety check
    make_learned(world)
    me.__class__ = LearnedVehicle  # our car keeps its speed and the lane it's heading for
    me.planned_acc = 0.0
    others = [v for v in road.vehicles if v is not me]

    frames = sim.config["simulation_frequency"]
    path = np.zeros((len(others), seconds * frames, 2))
    for frame in range(seconds * frames):
        if frame % frames == 0:
            prepare(world, net)  # asked again every second, as in the planner it was built for
        road.act()
        road.step(1 / frames)
        path[:, frame] = [v.position for v in others]
    return path
