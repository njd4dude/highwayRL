# Case study: comparing four forecasters for a highway Planner

A self-driving Planner needs a forecast of where the other cars will go. I tested four forecasters in the same Planner on the same 1,000 roads. The step-by-step one, which looks one second ahead and repeats, crashed **22.3%**, 3× more than the simple constant-velocity baseline (7.4%), despite half its average error. Forecasting each car's whole path at once cut crashes to **2.8%**, and forecasting 6 possible paths per car to **0.6%**.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives.
- **Test:** 1,000 fixed roads never used in training. Crash rate and distance per drive.
- **One Planner for every forecaster**, so only the forecast changes:
  - every second it tries every 3-move plan (up to 125) and drives the first move of the plan that goes farthest without coming too close (7 m along the road, 2.5 m across) to any forecast path;
  - speeds 0–30 m/s, no safety rules.

## The four forecasters

Each gives the Planner a 6 s path for every other car. What differs is how the path is made:

| Forecaster | Path for each car |
|---|---|
| **Constant velocity** (baseline) | Keeps its current speed and direction |
| **Step-by-step** | A network forecasts only the **next second** (acceleration, and whether it starts a lane change). The cars are moved one second and it's asked again, 6 times, so each second builds on its own last guess |
| **1-path** | A network forecasts the **whole 6 s path in one go** |
| **Multi-path** (the project's Forecaster) | The same, with 3 or 6 paths per car, each with a probability ("keeps going 60%, brakes 25%, changes lane 15%"). The plan must stay clear of all of them (with 3, of those at least 10% likely) |

The three networks learned from the same data: traffic around the project's DQN driver, as a sensor would see it.

**On average error, every learned forecaster beats the baseline.** 3 s ahead: constant velocity 0.6 m, step-by-step 0.33 m, multi-path (most likely path) 0.22 m.

## Results: same Planner, same 1,000 roads

| Forecaster | Crashes | Distance per drive |
|---|---|---|
| Constant velocity | 7.4% | 1,069 m |
| **Step-by-step** | **22.3%** | **942 m** |
| 1-path | 2.8% | 1,114 m |
| Multi-path, 3 paths | 1.9% | 1,121 m |
| **Multi-path, 6 paths** | **0.6%** | **1,092 m** |

1. **Low average error didn't mean safe driving.** Step-by-step has half the baseline's average error but crashed 3× as often: what matters is which mistakes a forecaster makes.
2. **Forecasting the whole path at once made the biggest difference:** 22.3% → 2.8%, with one path per car in both.
3. **More paths per car helped further:** 2.8% → 1.9% → 0.6%, for some distance (more possible futures block more of the road). One training seed each.

## Why the step-by-step forecaster failed

**Its typical mistake** (from replaying crashes in the first test, below): in 60 crashes the car we hit had slowed by 8.7 m/s, but the forecast had it 3.5 m/s faster than it really was. In 40 of those, the forecast showed no crash 3 s earlier. It missed hard braking, and the Planner drove into a gap it thought would stay open.

**Likely causes** (not tested apart). Only things that differ from the 1-path forecaster can explain the gap, since both give one path per car from the same data:
1. **It builds on its own guesses.** After the first second it forecasts from a world its own errors made, one it never saw in training, so errors grow.
2. **It was only trained on the next second,** never on where cars end up 3–6 s later, which is what the Planner uses.
3. **It holds one acceleration for a whole second,** so sudden hard braking is smoothed out: the exact mistake in its crashes.
4. **Lane changes are yes or no.** It decides whether a car starts a lane change, so a wrong call puts the car fully in the wrong lane, as in the road 2000000 example below.

**To tell these apart (not done):** compare each forecaster's error at 1, 2, ... 6 s ahead. If the step-by-step error grows much faster, causes 1 and 2 dominate.

**History.** The step-by-step forecaster was first tested in an older planner that copied the simulator for each plan and only chose 20–30 m/s: 25.1% crashes against 8.4% for constant velocity. The next design changed the forecaster and the planner together, so I re-ran every forecaster in the same Planner (the table above). The step-by-step one's 22.3% there confirms the problem was the forecaster.

## What each forecaster improved on

One example per step, each on the same road with the same Planner, in the Plan viewer: our car and plan in blue, each nearby car's forecast paths (more solid = more likely), and why each other move lost.

### Constant velocity → 1-path: forecasting what cars will do (road 2000321)

- *Constant velocity* assumes car 4, ahead of us, keeps its speed, so the Planner speeds up behind it. Car 4 slows, and at second 11 no safe plan is left.
- *1-path* forecasts car 4 slowing, so the Planner stays back.

![Constant velocity vs 1-path on road 2000321](media/forecasters_cv_vs_1path_road2000321.gif)

([MP4](media/forecasters_cv_vs_1path_road2000321.mp4))

### Step-by-step → 1-path: the whole path at once (road 2000000)

- *Step-by-step* forecasts car 1, just ahead and slower, moving two lanes right, out of our way. The Planner speeds up behind it; car 1 stays, and we crash at second 3.
- *1-path* forecasts car 1 staying in our lane, so the Planner changes lane and passes.

![Step-by-step vs 1-path on road 2000000](media/forecasters_stepwise_vs_1path_road2000000.gif)

([MP4](media/forecasters_stepwise_vs_1path_road2000000.mp4))

### 1-path → 6 paths: several possible futures (road 2000378)

Both drives make the same moves until second 3, so the cars are in the same places when they decide.

- *1-path* gives car 1 one path, and it ends **between two lanes** (2.2 m from its lane centre, lanes are 4 m apart), where no car in the simulator drives. Unsure whether car 1 stays or moves over, a single guess trained for the smallest average error splits the difference. The Planner changes left into the middle lane; car 1 moves over, and we crash at second 3.
- *6 paths per car* keeps the two futures apart: car 1 stays in its lane (83%) or moves into the middle lane (17%). The moving-over paths make changing left too close, so the Planner keeps its lane.

![1-path vs 6 paths on road 2000378](media/forecasters_1path_vs_6path_road2000378.gif)

([MP4](media/forecasters_1path_vs_6path_road2000378.mp4))

### 3 paths → 6 paths: keeping the unlikely futures (road 2000025)

The 3-path run also drops paths under 10% likely; the 6-path run keeps every path. Both drives make the same moves until second 6, when we want to change left into the middle lane, just behind car 2, which is leaving it.

- *3 paths*: 94% sure car 2 leaves quickly; its "stays" paths (6% in all) are dropped. The Planner moves in behind it; car 2 leaves more slowly than forecast, and we hit it.
- *6 paths*: 55% that car 2 stays, so changing left is too close. The Planner waits one second, then changes lane once car 2 has gone.

![3 paths vs 6 paths on road 2000025](media/forecasters_3path_vs_6path_road2000025.gif)

([MP4](media/forecasters_3path_vs_6path_road2000025.mp4))

## Takeaways

- **Average error can hide the mistakes that matter.** Half the error, 3× the crashes, because it missed hard braking.
- **Forecast whole paths, not steps:** 22.3% → 2.8%.
- **Plan against several futures:** 2.8% → 0.6%.
- **Change one thing at a time.** The first comparison changed two things; the same-Planner re-test showed which mattered.

## Reproduce

```
venv/Scripts/python.exe -m stack.planner --predict constant-velocity --target-speeds 0 5 10 15 20 25 30 --episodes 1000
venv/Scripts/python.exe -m stack.planner --predict stepwise --stepwise runs/fast_highway/predictor/20261223_203503_net_2x128_epochs20 --target-speeds 0 5 10 15 20 25 30 --episodes 1000
venv/Scripts/python.exe -m stack.planner --predict paths --paths runs/fast_highway/paths/20261227_135633_net_2x256_modes1_epochs15 --target-speeds 0 5 10 15 20 25 30 --episodes 1000
venv/Scripts/python.exe -m stack.planner --predict paths --paths runs/fast_highway/paths/20261224_160603_net_2x256_modes3_epochs15 --target-speeds 0 5 10 15 20 25 30 --episodes 1000
venv/Scripts/python.exe -m stack.planner --predict paths --paths runs/fast_highway/paths/20261226_234733_net_2x256_modes6_epochs15 --min-prob 0 --target-speeds 0 5 10 15 20 25 30 --episodes 1000
```

Step-by-step forecaster: `stack/stepwise.py`. 1-path and multi-path: `stack/forecaster.py`.
