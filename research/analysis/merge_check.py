"""Merge check: how early does the Forecaster see a lane change coming?

Drives fresh roads (from 3,900,000, the Forecaster's scoring roads, never trained on) with the
same DQN driver used to collect its training data. Finds every car near ours that changed lane,
and the last second before it started moving sideways. Then asks: 0, 1, 2 and 3 seconds before
that, what chance did the Forecaster give to "this car ends up in the other lane"?

    venv/Scripts/python.exe research/analysis/merge_check.py [roads] [forecaster folder]

A car "changed lane" if, from one second to the next, it moved sideways by more than 0.5 m and
within the next 3 s ended up 3 m or more (most of a lane) from where it was.
A guessed path "sees" it if it ends up 2 m or more (half a lane) to the same side within 6 s.
The chance it was seen = the total chance of the paths that see it.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
import gymnasium as gym  # noqa: E402
from stack import forecaster as fc  # noqa: E402

FIRST_ROAD = fc.SCORE_SEED
NEAR_US = 100.0  # metres along the road: only cars this close to ours count
STARTS_MOVING = 0.5  # metres sideways in one second
ENDS_IN_OTHER_LANE = 3.0  # metres sideways within 3 s
SEEN_SHIFT = 2.0  # metres sideways a guessed path must reach
SECONDS_BEFORE = [0, 1, 2, 3]


def find_lane_changes(episode):
    """Each lane change as (car, second it was last still, direction +1 or -1)."""
    pos = episode["pos"]  # seconds x cars x 2
    ego = episode["ego"]
    changes = []
    seconds, cars, _ = pos.shape
    for car in range(cars):
        t = 0
        while t < seconds - 1:
            step = pos[t + 1, car, 1] - pos[t, car, 1]
            later = pos[min(t + 3, seconds - 1), car, 1] - pos[t, car, 1]
            near = abs(pos[t, car, 0] - ego[t, 0]) < NEAR_US
            if abs(step) > STARTS_MOVING and abs(later) >= ENDS_IN_OTHER_LANE and near:
                changes.append((car, t, int(np.sign(later))))
                t += 4  # skip past this lane change
            else:
                t += 1
    return changes


def seen_chance(net, episode, car, second, direction):
    """The chance the Forecaster, at `second`, gave to this car ending up 2 m+ to `direction`."""
    x = episode["x"][second][car:car + 1]
    velocity = episode["vel"][second][car:car + 1]
    paths, chances = net(x, velocity)  # 1 x modes x HORIZON x 2, 1 x modes
    sideways = paths[0, :, :, 1] * direction  # modes x HORIZON
    sees = (sideways >= SEEN_SHIFT).any(axis=1)
    return float(chances[0][sees].sum())


def main():
    roads = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/fast_highway/paths/20261226_234733_net_2x256_modes6_epochs15")
    net = fc.PathNet.load(folder / "net.npz")
    model = fc.load_dqn_driver()
    rng = np.random.default_rng(0)
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)

    chances = {k: [] for k in SECONDS_BEFORE}
    steering_at_0 = []  # sideways speed (m/s, toward the new lane) at the last still second
    false_alarm = []  # chance given to a lane change (either side) for cars that stay in lane for 4 s
    lane_changes = 0
    for layout in range(FIRST_ROAD, FIRST_ROAD + roads):
        episode = fc.drive(layout, env, model, rng)
        for car, second, direction in find_lane_changes(episode):
            lane_changes += 1
            for k in SECONDS_BEFORE:
                if second - k >= 0:
                    chances[k].append(seen_chance(net, episode, car, second - k, direction))
            steering_at_0.append(float(episode["vel"][second][car, 1]) * direction)
        # False alarms: every 5th second, nearby cars that keep their lane for the next 4 s.
        pos = episode["pos"]
        for second in range(0, len(pos) - 4, 5):
            for car in range(pos.shape[1]):
                near = abs(pos[second, car, 0] - episode["ego"][second, 0]) < NEAR_US
                stays = np.abs(pos[second:second + 5, car, 1] - pos[second, car, 1]).max() < 1.0
                if near and stays and second < len(episode["x"]):
                    both_sides = seen_chance(net, episode, car, second, +1) + seen_chance(net, episode, car, second, -1)
                    false_alarm.append(both_sides)

    print(f"{roads} roads, {lane_changes} lane changes by cars within {NEAR_US:.0f} m of ours. Forecaster: {folder.name}")
    print("Chance the Forecaster gave to the lane change, N seconds before the car started moving sideways:")
    print(f"  {'before':>8} {'cases':>6} {'median':>7} {'under 5%':>9} {'under 10%':>10} {'30%+':>6}")
    for k in SECONDS_BEFORE:
        c = np.array(chances[k])
        print(f"  {k:>6} s {len(c):>6} {np.median(c):>7.0%} {np.mean(c < 0.05):>9.0%} {np.mean(c < 0.10):>10.0%} {np.mean(c >= 0.30):>6.0%}")
    s = np.array(steering_at_0)
    print(f"At 0 s, already moving sideways toward the new lane (over 0.3 m/s): {np.mean(s > 0.3):.0%} (median {np.median(s):.2f} m/s)")
    f = np.array(false_alarm)
    print(f"False alarms: cars that stayed in lane 4 s ({len(f)} cases): median chance of a lane change {np.median(f):.0%}, "
          f"10%+ for {np.mean(f >= 0.10):.0%}, 30%+ for {np.mean(f >= 0.30):.0%}")


if __name__ == "__main__":
    main()
