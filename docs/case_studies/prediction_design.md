# Case study: step-by-step predictor vs multi-path Forecaster

A learned step-by-step predictor of other cars was more accurate than the simple baseline, yet it made the Planner crash **3× more** (22.3% against 7.4%). Tested in the same Planner on the same 1,000 roads, a Forecaster that predicts each car's whole path at once crashed **2.8%**; with 3 possible paths per car **1.9%**, and with 6 paths, every one kept, **0.6%**. Most of the gain came from predicting the whole path at once.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives.
- **The question:** the Planner needs to know where the other cars will go. A real car can't know that, so it has to be predicted. Which way of predicting works best?
- **Test:** 1,000 fixed roads never used in training (seeds 2,000,000–2,000,999). Crash rate and distance per 40 s drive.

**One Planner for every predictor.** Only the prediction changes between the rows of the results table:
- **The search:** every second, try every 3-move plan (up to 125, from left, right, faster, slower and keep going), check each for 2 s past its end, and drive the first move of the plan that goes farthest without coming too close.
- **Our own car:** a simple model of our car alone works out where each plan takes it. It matches the simulator exactly (0.000 m over 193 decisions with random moves), but only because it reuses the simulator's own car code. A real car's model would have errors.
- **Too close:** within 7 m along the road and 2.5 m across (centre to centre) of any predicted path at the same moment.
- **Speeds:** 0–30 m/s, so braking hard is possible.
- **No safety rules:** these runs show the predictors alone. The rules that later took crashes to zero are in [Getting a highway Planner to zero crashes](zero_crashes.md).

## The four predictors

| Predictor | What it gives the Planner for each other car |
|---|---|
| **Constant velocity** (baseline) | One path: it keeps its current speed and direction |
| **Step-by-step predictor** | One path, built a second at a time. A network (2 layers of 128, trained on 1.1 million examples from 2,000 roads) predicts each car's acceleration over the next second and whether it starts a lane change. The cars are moved one second, the network is asked again, and so on for 6 s, so each second builds on the guesses before it. |
| **1-guess Forecaster** | One path for the whole 6 s, predicted in one go by a network (2 layers of 256) |
| **Multi-path Forecaster** | The same network with 3 (or 6) paths per car, each with a probability, for example "keeps going 60%, brakes 25%, changes lane 15%". It's trained "winner takes all": only the guess closest to what really happened learns from each example, so the guesses spread over different behaviours instead of averaging them. With 3 paths, the plan must stay clear of every path at least 10% likely; with 6, of every path, however unlikely. |

All the networks learn from what a sensor could see: each car's speed, sideways position and motion, and the gaps to the nearest cars around it.

**Accuracy, 3 s ahead** (cars within 100 m of ours, measured when each was built, so on different test sets):

| | Average error | Cars that braked or changed lane |
|---|---|---|
| Constant velocity | 0.59–0.60 m | 4.19–4.56 m |
| Step-by-step predictor | 0.33 m | 1.79 m |
| Multi-path Forecaster (3 paths), most likely path | 0.22 m | 1.59 m |
| Multi-path Forecaster, best of its 3 paths | 0.11 m | 1.00 m |

Every learned predictor is far more accurate than constant velocity.

## Results: same Planner, same 1,000 roads

| Predictor | Crashes | Distance per drive |
|---|---|---|
| Constant velocity | 7.4% | 1,069 m |
| **Step-by-step predictor** | **22.3%** | **942 m** |
| 1-guess Forecaster | 2.8% | 1,114 m |
| Multi-path Forecaster, 3 paths (those at least 10% likely) | 1.9% | 1,121 m |
| **Multi-path Forecaster, 6 paths, every one kept** | **0.6%** | **1,092 m** |

**What it shows:**
1. **Accuracy isn't what matters most.** The step-by-step predictor has about half the error of constant velocity, but crashed 3× as often. 162 of its 223 crashes came in the first 10 seconds of a drive.
2. **Predicting the whole path at once made the biggest difference:** from 22.3% to 2.8%, with one guess per car in both. So one guess per car isn't the problem by itself; how the guess is made is.
3. **Several paths per car helped further:** 2.8% with 1 path, 1.9% with 3 (28 crashes to 19, close to what luck alone can do on 1,000 roads), and **0.6% with 6 paths, every one kept** (6 crashes). Keeping every path costs some distance (1,092 m against 1,121 m), because more possible futures block more of the road. One training seed each.

## Why the step-by-step predictor failed

From replaying its crashes in the first test (see "History" below):
- In 60 crashes, the car we hit had slowed by a median 8.7 m/s over the last 3 s, but the predictor had it 3.5 m/s faster than it really was.
- In 40 of those 60, the predictor's imagined future showed **no crash** 3 s beforehand.

**Likely causes**, from the notes at the time. The head-to-head shows the step-by-step design is the problem, but not which of these matters most:
1. **The Planner exploits the predictor's mistakes.** Out of 125 plans it picks the one that looks best, which tends to be exactly where the predictor is wrong in its favour: a gap that stays open, a car that brakes to let it in.
2. **Distribution shift.** The predictor learned from traffic around a different driver. The Planner drives closer and changes lanes differently, where the predictor is less accurate, above all for hard braking.
3. **One acceleration per second.** Predicted cars hold their acceleration for a whole second, while real ones adjust 5 times a second, so sudden braking is smoothed out.

The Forecasters avoid the third cause, and they never build on their own earlier guesses: they are trained directly on where cars really were 1 to 6 s later.

## History: how this was first tested

The step-by-step predictor was first tested in a different, **simulator-based** planner. It copied the whole simulator for each plan, let the predictor drive the other cars inside the copy, used the simulator's own crash check, and only chose speeds of 20–30 m/s. There it crashed 25.1%, against 8.4% for constant velocity (and 1.4% for perfect knowledge of the future), and a 1,000-road test took 2.5 hours.

The redesign then changed the predictor *and* the planner at once: the simulator-free Planner above, which takes about 4 minutes per test. So 25.1% against 1.9% didn't show how much the predictor alone mattered. On 2026-12-30 I brought the step-by-step predictor back from git history and ran all four predictors in the same Planner. Its 22.3% there confirms the first result wasn't caused by the old planner.

## Before / after, road 2000000

*Before:* the step-by-step predictor, where the car ahead slows and we stay at 30 m/s, crashing at 2.4 s. *After:* the multi-path Forecaster on the same road, where the Planner moves over and slows.

![Before and after on road 2000000](media/prediction_road2000000.gif)

([MP4](media/prediction_road2000000.mp4))

The "before" drive is from the first, simulator-based test. In the head-to-head the step-by-step predictor also crashes on this road, at about the same time (decision 3).

What the Forecaster gives the Planner, 1 s into the "after" drive. Each coloured car has its guessed paths (more solid = more likely); our plan is in blue, and the text says why each other move lost:

![Plan viewer: guessed paths and the chosen plan](media/prediction_road2000000_planview.png)

## Takeaways

- **Accuracy metrics aren't the goal.** A predictor with half the error made driving 3× worse, because the Planner leaned on its mistakes.
- **Predict whole paths, not steps.** This made the biggest difference here: 22.3% to 2.8% crashes.
- **Plan against several futures, not one guess.** It cut crashes again, from 2.8% to 0.6% with 6 paths per car, and it's how real self-driving stacks handle uncertainty.
- **Change one thing at a time.** The first comparison changed the predictor and the planner together; re-testing in one Planner showed which change mattered.
- **Always keep a simple baseline.** Without constant velocity in the table, 22% wouldn't look as bad as it is.

## Reproduce

```
venv/Scripts/python.exe -m stack.planner --predict constant-velocity --target-speeds 0 5 10 15 20 25 30 --episodes 1000 --hypothesis ... --change ...
venv/Scripts/python.exe -m stack.planner --predict stepwise --stepwise runs/fast_highway/predictor/20261223_203503_net_2x128_epochs20 --target-speeds 0 5 10 15 20 25 30 --episodes 1000 --hypothesis ... --change ...
venv/Scripts/python.exe -m stack.planner --predict paths --paths runs/fast_highway/paths/20261227_135633_net_2x256_modes1_epochs15 --target-speeds 0 5 10 15 20 25 30 --episodes 1000 --hypothesis ... --change ...
venv/Scripts/python.exe -m stack.planner --predict paths --paths runs/fast_highway/paths/20261224_160603_net_2x256_modes3_epochs15 --target-speeds 0 5 10 15 20 25 30 --episodes 1000 --hypothesis ... --change ...
venv/Scripts/python.exe -m stack.planner --predict paths --paths runs/fast_highway/paths/20261226_234733_net_2x256_modes6_epochs15 --min-prob 0 --target-speeds 0 5 10 15 20 25 30 --episodes 1000 --hypothesis ... --change ...
```

The step-by-step predictor is in `stack/stepwise.py`, brought back unchanged from `stack/predictor.py` (removed on 2026-12-24, last in git at commit 29f4422), plus a function that rolls it forward 6 s to make one path per car. Training the Forecasters: `stack/forecaster.py collect` and `train`.
