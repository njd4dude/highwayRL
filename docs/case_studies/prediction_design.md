# Case study: step-by-step predictor vs multi-path Forecaster

A step-by-step predictor of other cars was more accurate than a simple baseline, yet it made the Planner crash **3× more** (22.3% against 7.4%). In the same Planner, a Forecaster that predicts each car's whole path at once crashed **2.8%**, and with 6 possible paths per car **0.6%**.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives.
- **Test:** 1,000 fixed roads never used in training. Crash rate and distance per drive.
- **One Planner for every predictor**, so only the prediction changes:
  - every second it tries every 3-move plan (up to 125) and drives the first move of the plan that goes farthest without coming too close (7 m along the road, 2.5 m across) to any predicted path;
  - speeds 0–30 m/s, no safety rules.

## The four predictors

The Planner always gets a full 6 s path for each other car. What differs is how that path is made:

| Predictor | Path for each car |
|---|---|
| **Constant velocity** (baseline) | Keeps its current speed and direction |
| **Step-by-step predictor** | A network predicts only the **next second** (acceleration, and whether it starts a lane change). The cars are moved one second and it's asked again, 6 times, so each second builds on its own last guess |
| **1-path Forecaster** | A network predicts the **whole 6 s path in one go** |
| **Multi-path Forecaster** | The same, with 3 or 6 paths per car, each with a probability ("keeps going 60%, brakes 25%, changes lane 15%"). The plan must stay clear of all of them (with 3, of those at least 10% likely) |

All learned from the same data: traffic around the project's DQN driver, as a sensor would see it.

**On accuracy alone, every learned predictor beats the baseline.** Average error 3 s ahead: constant velocity 0.6 m, step-by-step 0.33 m, Forecaster 0.22 m.

## Results: same Planner, same 1,000 roads

| Predictor | Crashes | Distance per drive |
|---|---|---|
| Constant velocity | 7.4% | 1,069 m |
| **Step-by-step predictor** | **22.3%** | **942 m** |
| 1-path Forecaster | 2.8% | 1,114 m |
| Multi-path Forecaster, 3 paths | 1.9% | 1,121 m |
| **Multi-path Forecaster, 6 paths** | **0.6%** | **1,092 m** |

1. **Accuracy isn't what matters most.** The step-by-step predictor has half the error of the baseline, but crashed 3× as often.
2. **Predicting the whole path at once made the biggest difference:** 22.3% → 2.8%, with one path per car in both.
3. **More paths per car helped further:** 2.8% → 1.9% → 0.6%, for some distance (more possible futures block more of the road). One training seed each.

## Why the step-by-step predictor failed

**Its typical mistake** (from replaying crashes in the first test, below): in 60 crashes the car we hit had slowed by 8.7 m/s, but the predictor had it 3.5 m/s faster than it really was. In 40 of those, its imagined future showed no crash 3 s earlier. It missed hard braking, and the Planner drove into a gap it thought would stay open.

**Likely causes** (not tested apart). Only things that differ from the 1-path Forecaster can explain the gap, since both give one path per car from the same data:
1. **It builds on its own guesses.** After the first second it predicts from a world its own errors made, one it never saw in training, so errors grow.
2. **It was only trained on the next second,** never on where cars end up 3–6 s later, which is what the Planner uses.
3. **It holds one acceleration for a whole second,** so sudden hard braking is smoothed out: the exact mistake in its crashes.

**To tell these apart (not done):** compare each predictor's error at 1, 2, ... 6 s ahead. If the step-by-step error grows much faster, causes 1 and 2 dominate.

## History

The step-by-step predictor was first tested in an older planner that copied the simulator for each plan and only chose 20–30 m/s. There it crashed 25.1% against 8.4% for constant velocity. The redesign changed the predictor and the planner together, so I later re-ran every predictor in the same Planner (the table above). Its 22.3% there confirms the problem was the predictor.

## Before / after, road 2000000

*Before:* the step-by-step predictor; the car ahead slows, we stay at 30 m/s and crash at 2.4 s (from the first test; it also crashes here in the same-Planner test). *After:* the multi-path Forecaster moves over and slows.

![Before and after on road 2000000](media/prediction_road2000000.gif)

([MP4](media/prediction_road2000000.mp4))

What the Forecaster gives the Planner, 1 s into the "after" drive: each car's guessed paths (more solid = more likely), our plan in blue, and why each other move lost:

![Plan viewer: guessed paths and the chosen plan](media/prediction_road2000000_planview.png)

## Takeaways

- **Accuracy metrics aren't the goal.** Half the error, 3× the crashes.
- **Predict whole paths, not steps:** 22.3% → 2.8%.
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

Step-by-step predictor: `stack/stepwise.py`. Forecasters: `stack/forecaster.py`.
