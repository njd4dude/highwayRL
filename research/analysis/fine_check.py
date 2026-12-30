"""Fine check: how far off are the Forecaster's guesses at every 0.2 s, not just every second?

On fresh roads (from 3,900,000, never trained on), for each car each second, compares where it
really was every 0.2 s for the next 6 s with the closest of the Forecaster's guessed paths.
A 6-point Forecaster's paths get straight lines between its points (as the Planner draws them);
a 30-point one (trained on collect --fine data) is used as it is.

    venv/Scripts/python.exe research/analysis/fine_check.py [roads] forecaster_folder [forecaster_folder ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stack import forecaster as fc  # noqa: E402

FRAMES = 5  # frames a second
LANE_CHANGE = 3.0  # metres sideways within the 6 s: counted as a lane change


def every_frame(net, x, velocity):
    """The net's paths with a point every frame: examples x modes x 30 x 2."""
    paths, _chances = net(x, velocity)
    if net.per_second == FRAMES:
        return paths
    frame_times = np.arange(1, fc.HORIZON * FRAMES + 1) / FRAMES
    seconds = np.arange(fc.HORIZON + 1)
    start = np.zeros(paths.shape[:2] + (1, 2))
    points = np.concatenate([start, paths], axis=2)  # starts at offset (0, 0) now
    out = np.empty(paths.shape[:2] + (len(frame_times), 2))
    for i in range(paths.shape[0]):
        for m in range(paths.shape[1]):
            out[i, m, :, 0] = np.interp(frame_times, seconds, points[i, m, :, 0])
            out[i, m, :, 1] = np.interp(frame_times, seconds, points[i, m, :, 1])
    return out


def main():
    roads = int(sys.argv[1])
    folders = [Path(f) for f in sys.argv[2:]]
    nets = [fc.PathNet.load(f / "net.npz") for f in folders]
    model = fc.load_dqn_driver()
    rng = np.random.default_rng(1)
    env = fc.one_frame_env()

    xs, futures, vels = [], [], []
    for layout in range(fc.SCORE_SEED, fc.SCORE_SEED + roads):
        x, future, velocity = fc.samples(fc.drive(layout, env, model, rng, FRAMES), FRAMES)
        xs.append(x)
        futures.append(future)
        vels.append(velocity)
    x, future, velocity = np.concatenate(xs), np.concatenate(futures), np.concatenate(vels)
    changing = np.ptp(future[:, :, 1], axis=1) >= LANE_CHANGE
    print(f"{roads} roads, {len(x):,} car paths, {changing.sum():,} with a lane change.")

    for folder, net in zip(folders, nets):
        paths = every_frame(net, x, velocity)
        error = np.linalg.norm(paths - future[:, None], axis=3)  # examples x modes x 30
        best = error.mean(2).argmin(1)
        rows = np.arange(len(x))
        best_paths = paths[rows, best]  # examples x 30 x 2
        sideways = np.abs(best_paths[:, :, 1] - future[:, :, 1]).max(1)  # largest sideways miss per path
        ade = error[rows, best].mean(1)
        print(f"{folder.name} ({net.points} points):")
        for name, keep in [("all", np.ones_like(changing)), ("lane changes", changing)]:
            print(f"  {name:>12}: best path ADE {ade[keep].mean():.2f} m | largest sideways miss median "
                  f"{np.median(sideways[keep]):.2f} m, 95% under {np.quantile(sideways[keep], 0.95):.2f} m")


if __name__ == "__main__":
    main()
