# Case study: cutting a highway Planner's crashes from 33 to 3

Two changes, each found by watching crash replays and checked on 3,000 test drives, cut crashes from 33 to 3 (1.1% to 0.1%) without losing distance.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives.
- **Forecaster:** a neural network giving each nearby car up to 6 possible 6 s paths, each with a probability.
- **Planner:** every second it tries every 3-move plan (up to 125), throws out any that comes too close to a predicted path (7 m along the road, 2.5 m across) or leaves no safe way to brake, and drives the first move of the one that goes farthest.
- **Test:** 1,000 fixed unseen roads with each of 3 Forecasters (3 training seeds), 3,000 drives per setup.

## Fix 1: check the plan every 0.2 s

**Problem.** Most crashes were surprise merges: a car moves into our lane just after the once-a-second decision.

**Why the Forecaster can't fix it:** about 10% of lane changes looked under 10% likely just before the car began to move. Longer training, a bigger network and twice the data all left that at 8–10%. So the fix is to notice sooner once the car starts moving.

**Fix.** Every 0.2 s between decisions: get fresh predictions, re-check only the current plan (about 1% of a full search), and re-plan if it's no longer safe. With the check forced to pass, it drives exactly as before, so nothing else changed.

**Before / after, road 2000641.** *Before:* the car moves back into the middle lane as car 1 merges into it, and crashes. *After:* the check re-plans twice in the first second and the car stays clear.

![Fix 1: before and after on road 2000641](media/check_every_road641.gif)

([MP4](media/check_every_road641.mp4))

## Fix 2: let the car back out of a lane change

**Problem.** Halfway through a lane change out of the bottom lane, a car merged into the same target lane and the Planner reported "no safe plan", although going back was free.

**Cause: a bug.** The Planner listed moves from the lane the car is *in* (no "change right" in the rightmost lane). The simulator counts from the lane it's *heading to*, where "change right" means "go back". So the escape existed but was never considered.

**Fix.** Count lanes as the simulator does: a one-line change behind a `--cancel` option.

**Before / after, road 2000687:** with the fix, the Planner goes back to the bottom lane and drives on.

![Fix 2: before and after on road 2000687](media/cancel_road687.gif)

([MP4](media/cancel_road687.mp4))

## Results

| Planner | Crashes per Forecaster | Crash rate | Distance per drive |
|---|---|---|---|
| Keep-brake + brake-rank (start) | 8 / 12 / 13 | 1.1% | 1,079 m |
| + check every 0.2 s | 2 / 1 / 3 | 0.2% | 1,084 m |
| + cancel fix | **1 / 0 / 2** | **0.1%** | **1,085 m** |
| *Most cautious Planner, for reference* | *0 / 0 / 0* | *0%* | *842 m* |

About 240 m farther per drive than the most cautious Planner, with 3 crashes in 3,000 drives.

**What didn't help:** a Forecaster predicting a point every 0.2 s instead of every 1 s (2 crashes and 1,083 m against 2 and 1,084 m). The big miss is not predicting the lane change at all, not the shape of the path between points.

## Reproduce

```
venv/Scripts/python.exe research/judge.py full --keep-brake --brake-rank --target-speeds 0 5 10 15 20 25 30 --check-every 1 --cancel
venv/Scripts/python.exe -m stack.plan_viewer runs/fast_highway/path_planner/<run> --layouts 2000687 --simple --until 7
```

Code: `stack/planner.py` (`--check-every`, `--cancel`), `stack/plan_viewer.py`.
