# Case study: cutting a highway Planner's crashes from 33 to 3

Two changes to a self-driving Planner in a highway simulator. Each was found by watching crash replays and checked on 3,000 test drives. Together they cut crashes from 33 to 3 (1.1% to 0.1%) without losing any distance.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives. Goal: no crashes first, then the most distance.
- **Forecaster:** a neural network that predicts other cars. For each nearby car it gives up to 6 possible paths for the next 6 s, each with a probability (multi-modal trajectory prediction, trained "winner takes all").
- **Planner:** no learning, just search. Every second it tries all 125 three-move plans (left, right, keep going, faster, slower) on a model of our car. It throws out any plan that comes within about 2 m of a predicted path, or that leaves no safe way to brake. Then it drives the first move of the plan that goes farthest.
- **Test:** a locked judge script. It drives 1,000 fixed unseen roads with each of 3 Forecasters, the same network trained from 3 random seeds, so a result can't come from one lucky Forecaster. 3,000 drives per setup.
- **Debugging tool:** the Plan viewer replays any drive from above. It shows every car's predicted paths, our plan, and in plain words why each other move was rejected.

## Fix 1: check the plan every 0.2 s

**Symptom.** Most crashes were "surprise merges": a car moves into our lane right after the Planner's once-a-second decision.

**Diagnosis (measured, not guessed):**
- A merge check over 1,000 lane changes found that about 10% got under a 10% probability at the Forecaster's last look before the car began to move.
- Training longer, using a bigger network, and using twice the data all left this at 8–10%: the same as just changing the random seed.
- So the surprise can't be predicted from one snapshot. What helps is noticing sooner once the car starts moving.

**Fix.** Between the once-a-second decisions, every 0.2 s:
1. get fresh predictions;
2. re-check only the plan we're already following (about 1% of the work of a full search);
3. if it's no longer safe, re-plan right away.

**Verification:**
- With the check forced to always pass, the new frame-by-frame loop drives identically to the old one: same moves, same crashes, same distance.
- It re-plans about 8 times per drive.

**Before / after, road 2000641.** *Before:* the car changes back into the middle lane just as car 1 merges into it, and crashes at 3 s. *After:* the check re-plans twice in the first second and the car stays out of the way.

![Fix 1: before and after on road 2000641](media/check_every_road641.gif)

([MP4](media/check_every_road641.mp4))

## Fix 2: let the car back out of a lane change

**Symptom.** One replay showed the car starting a lane change out of the bottom lane. Car 1 began merging into the same target lane, and the Planner reported "no safe plan left". Yet going back to the bottom lane was obviously free.

**Root cause: a bug.**
- The Planner listed possible moves from the lane the car is *in*: no "change right" in the rightmost lane.
- But the simulator measures a lane change from the lane the car is *heading to*. Halfway through a change out of the bottom lane, "change right" means "go back", and it's allowed.
- So the escape existed but was never considered. This hits every lane change that starts from an edge lane.

**Fix.** Count lanes from the target lane, as the simulator does. It's a one-line change behind a new `--cancel` option, so earlier results stay reproducible.

**Before / after, road 2000687.** Same road, same moment (1.6 s): with the fix, the Planner re-plans to go back to the bottom lane and drives on.

![Fix 2: before and after on road 2000687](media/cancel_road687.gif)

([MP4](media/cancel_road687.mp4))

## Results

The same 1,000 unseen roads with each of the 3 Forecasters (3,000 drives per row):

| Planner | Crashes per Forecaster | Crash rate | Distance per 40 s drive |
|---|---|---|---|
| Keep-brake + brake-rank (start) | 8 / 12 / 13 | 1.1% | 1,079 m |
| + check every 0.2 s | 2 / 1 / 3 | 0.2% | 1,084 m |
| + cancel fix | **1 / 0 / 2** | **0.1%** | **1,085 m** |
| *For reference: most cautious Planner (all safety rules)* | *0 / 0 / 0* | *0%* | *842 m* |

The new Planner drives about 240 m farther per drive than the most cautious one, with 3 crashes left in 3,000 drives.

## What didn't work (also measured)

- **More Forecaster training** (longer, bigger, twice the data, history input): surprise merges stayed at 8–10%.
- **A Forecaster that predicts a point every 0.2 s** instead of every 1 s. Straight lines between 1-second points do cut corners in lane changes (0.78 m sideways). But the bigger miss (about 2.5 m) is not predicting the lane change at all. The finer Forecaster gave 2 crashes and 1,083 m, against 2 crashes and 1,084 m: no gain.

## Reproduce

```
venv/Scripts/python.exe research/judge.py full --keep-brake --brake-rank --target-speeds 0 5 10 15 20 25 30 --check-every 1 --cancel
venv/Scripts/python.exe -m stack.plan_viewer runs/fast_highway/path_planner/<run> --simple --last 8              # crash replays
venv/Scripts/python.exe -m stack.plan_viewer runs/fast_highway/path_planner/<run> --layouts 2000687 --simple --until 7
```

Code: `stack/planner.py` (`--check-every`, `--cancel`), `stack/plan_viewer.py`, `research/analysis/merge_check.py`, `research/analysis/fine_check.py`.
