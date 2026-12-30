"""Straight-line check: how far off are the in-between frames the Planner fills in with straight lines?

The Forecaster guesses each car's position at 1, 2, ... 6 s ahead; the Planner joins those points
with straight lines to get a position every frame (0.2 s). This measures the error of that alone:
it takes the cars' TRUE positions at each whole second, joins them with straight lines, and
compares with their TRUE positions at every frame in between. (A perfect Forecaster would still
have this error.)

    venv/Scripts/python.exe research/analysis/straight_line_check.py [roads]

Drives fresh roads (from 3,900,000, never trained on). Our car just keeps its lane and speed;
what matters is how the other cars move.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
import gymnasium as gym  # noqa: E402
import highway_env  # noqa: E402,F401
from stack import forecaster as fc  # noqa: E402

FRAMES = 5  # frames a second
HORIZON = 6  # seconds
IDLE = 1
LANE_CHANGE = 3.0  # metres sideways within the 6 s: counted as a lane change


def drive(layout, env):
    """Every car's position at every frame: frames x cars x 2 (NaN where a car isn't on the road)."""
    env.reset(seed=layout)
    sim = env.unwrapped
    cars = list(sim.road.vehicles)
    positions = []
    while True:
        frame = np.full((len(cars), 2), np.nan)
        for i, car in enumerate(cars):
            if car in sim.road.vehicles:
                frame[i] = car.position
        positions.append(frame)
        _obs, _reward, terminated, truncated, _info = env.step(IDLE)
        if terminated or truncated:
            break
    return np.array(positions)


def main():
    roads = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    one_frame = {**config.ENV_CONFIG, "policy_frequency": FRAMES}
    env = gym.make(config.ENV_ID, config=one_frame)

    errors_x, errors_y, changing = [], [], []
    for layout in range(fc.SCORE_SEED, fc.SCORE_SEED + roads):
        pos = drive(layout, env)
        window = HORIZON * FRAMES
        for start in range(0, len(pos) - window, FRAMES):  # each whole second
            true = pos[start:start + window + 1]  # frames x cars x 2, from now to 6 s ahead
            whole = true[::FRAMES]  # now, 1 s, ... 6 s
            times = np.arange(window + 1) / FRAMES
            for car in range(pos.shape[1]):
                if np.isnan(true[:, car]).any():
                    continue
                x = np.interp(times, np.arange(HORIZON + 1), whole[:, car, 0])
                y = np.interp(times, np.arange(HORIZON + 1), whole[:, car, 1])
                errors_x.append(np.abs(x - true[:, car, 0]).max())
                errors_y.append(np.abs(y - true[:, car, 1]).max())
                changing.append(np.ptp(true[:, car, 1]) >= LANE_CHANGE)

    ex, ey, ch = np.array(errors_x), np.array(errors_y), np.array(changing)
    print(f"{roads} roads, {len(ex)} 6-second car paths, {ch.sum()} with a lane change.")
    print("Largest error over each 6 s path from the straight lines (true points at each whole second):")
    for name, keep in [("all paths", np.ones_like(ch)), ("lane changes", ch), ("no lane change", ~ch)]:
        print(f"  {name:>15}: sideways median {np.median(ey[keep]):.2f} m, 95% under {np.quantile(ey[keep], 0.95):.2f} m, "
              f"max {ey[keep].max():.2f} m | along median {np.median(ex[keep]):.2f} m, 95% under "
              f"{np.quantile(ex[keep], 0.95):.2f} m, max {ex[keep].max():.2f} m")
    print("For scale: the Planner's too-close margins are 0.5 m sideways and 2 m along the road.")


if __name__ == "__main__":
    main()
