# Case study: step-by-step predictor vs multi-path Forecaster

A learned predictor of other cars beat the simple baseline on every accuracy metric, yet it made the planner crash **25%** of the time against **8.4%** for the baseline. A redesign, the multi-path Forecaster, crashed **1.9%** of the time against **7.4%** for the same baseline. Each predictor is compared with the baseline inside its own planner, since the planner also changed between the two (see below).

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives.
- **Planner:** search-based. Every second it tries every 3-move plan (up to 125), imagines a few seconds ahead, and drives the first move of the plan that goes farthest without crashing.
- **The question:** how should the planner imagine the other cars? Perfect knowledge isn't available in a real car, so it has to be predicted.
- **Test:** 1,000 fixed roads never used in training.

**One search, two ways of imagining the future.** Both attempts use the same search. What changed is how each plan's future is imagined:

| | Attempt 1: step-by-step predictor | Attempt 2: multi-path Forecaster |
|---|---|---|
| The search | every 3-move plan, best one wins | the same |
| The world it imagines in | a **copy of the simulator** for each plan | **no simulator** |
| How the other cars move | the predictor decides each car's speed and lane change, one second at a time, inside the copy | the Forecaster gives each car several 6 s paths at once, each with a probability |
| How our car moves | the simulator copy | a simple model of our own car |
| What counts as a crash | the simulator's own crash check | coming too close to any likely path (7 m along the road, 2.5 m across) |
| Speeds it can choose | 20–30 m/s | 0–30 m/s |
| Baseline in the same planner | constant velocity: every car keeps its speed and lane | the same idea, as paths |

## Attempt 1: a step-by-step predictor

**Design:**
- A network (2 layers of 128) learned each car's **next-second** acceleration and lane change.
- It learned from what a sensor could see: speed, sideways motion, and the gaps to nearby cars.
- It was trained on 1.1 million examples from 2,000 roads.
- Inside the planner it drove every other car **one second at a time**, feeding its own predictions back in.

**On paper it was better than the baseline:**

| Predicting 3 s ahead (cars within 100 m) | Average error | Error at 3 s |
|---|---|---|
| Constant velocity (every car keeps its speed) | 0.59 m | 1.05 m |
| Step-by-step predictor | **0.33 m** | **0.57 m** |

It also caught 89% of lane changes.

**In driving it was much worse.** Same planner, same 1,000 roads:

| Planner's picture of other cars | Crashes | Distance per drive |
|---|---|---|
| Perfect (exact simulator copies) | 1.4% | 1,155 m |
| Constant velocity | 8.4% | 1,080 m |
| **Step-by-step predictor** | **25.1%** | **932 m** |

**Diagnosis:**
- 188 of the 251 crashes came in the first 10 seconds of a drive.
- In 60 crashes, the car we hit had slowed by a median 8.7 m/s over the last 3 s, but the predictor had it 3.5 m/s faster than it really was.
- In 40 of those 60, the predictor's imagined world showed **no crash** 3 s beforehand.

**Likely causes:**
1. **The planner exploits the predictor's mistakes.** Out of 125 plans it picks the one that looks best, which tends to be exactly where the predictor is wrong in its favour: a gap that stays open, a car that brakes to let it in. A single confident guess invites this; constant velocity promises less.
2. **Distribution shift.** The predictor learned from traffic around a different driver. The planner drives closer and changes lanes differently, where the predictor is less accurate, above all for hard braking.
3. **One acceleration per second.** Predicted cars held their acceleration for a whole second, while real ones adjust 5 times a second, so sudden braking was smoothed out.

**Lesson:** lower prediction error did not mean safer driving. What matters is how the planner *uses* the prediction.

## The redesign: a multi-path Forecaster

The fix was a different design, not more training:
- **The whole 6 s at once.** The Forecaster outputs each car's path for the next 6 s in one go, so it never feeds its own guesses back in.
- **Several possible paths, each with a probability**, for example "keeps going 60%, brakes 25%, changes lane 15%". It's trained "winner takes all": only the guess closest to what really happened learns from each example, so the guesses spread over different behaviours instead of averaging them.
- **Plan against every likely future.** A plan must stay clear of *every* path at least 10% likely, keeping a gap of the car's length plus 2 m along the road (7 m centre to centre) and 0.5 m across. The planner can no longer bet on one optimistic guess.
- **No simulator inside the planner.** Our car's motion comes from a model of our own car, and other cars are just predicted paths, like a real car. A 1,000-road test went from 2.5 hours to about 4 minutes.

**Accuracy, 3 s ahead:**

| | Average error (all cars) | Cars that braked or changed lane |
|---|---|---|
| Constant velocity | 0.60 m | 4.56 m |
| Forecaster, most likely path | 0.22 m | 1.59 m |
| Forecaster, best of its 3 paths | **0.11 m** | **1.00 m** |

**Driving.** Simulator-free planner, same 1,000 roads, speeds 0–30 m/s:

| Planner's picture of other cars | Crashes | Distance per drive |
|---|---|---|
| Constant velocity | 7.4% | 1,069 m |
| **Multi-path Forecaster** | **1.9%** | **1,121 m** |

The step-by-step predictor was 3× *worse* than constant velocity. The multi-path Forecaster is 4× *better* than constant velocity, and it drives farther.

## Before / after, road 2000000

*Before:* the step-by-step predictor, where the car ahead slows and we stay at 30 m/s, crashing at 2.4 s. *After:* the multi-path Forecaster on the same road, where the planner moves over and slows.

![Before and after on road 2000000](media/prediction_road2000000.gif)

([MP4](media/prediction_road2000000.mp4))

What the Forecaster gives the Planner, 1 s into the "after" drive. Each coloured car has its guessed paths (more solid = more likely); our plan is in blue, and the text says why each other move lost:

![Plan viewer: guessed paths and the chosen plan](media/prediction_road2000000_planview.png)

**Note on the comparison:** the two drives also differ in planner type (simulator-based vs simulator-free) and speed options (20–30 vs 0–30 m/s), so the video illustrates the change rather than isolating it. The controlled comparison is each predictor against constant velocity inside the *same* planner: 25.1% vs 8.4% for the step-by-step predictor, and 1.9% vs 7.4% for the Forecaster.

## Takeaways

- **Accuracy metrics aren't the goal.** A predictor with half the error made driving 3× worse, because the planner leaned on its mistakes.
- **Plan against several futures, not one guess.** This is how real self-driving stacks handle uncertainty, and it made the biggest difference.
- **Predict whole paths, not steps.** Predicting the whole 6 s at once means the predictor never builds on its own earlier guesses.
- **Always keep a simple baseline.** Without constant velocity in the table, 25% wouldn't have looked as bad as it was.

## Reproduce

```
venv/Scripts/python.exe -m stack.forecaster collect --episodes 2000 --hypothesis ... --change ...
venv/Scripts/python.exe -m stack.forecaster train <data folder> --hypothesis ... --change ...
venv/Scripts/python.exe -m stack.planner --predict paths --paths <net folder> --target-speeds 0 5 10 15 20 25 30 --episodes 1000 --hypothesis ... --change ...
```

The step-by-step predictor (`stack/predictor.py`) was removed on 2026-12-24 and is in git history up to commit 29f4422. Its run's saved moves were replayed for the video.
