# Case study: getting a highway Planner to zero crashes

Starting from a Planner that crashed on 1.9% of drives, I added safety rules one at a time, each from replaying crashes. The result was **0 crashes in 3,000 test drives**, confirmed on 3,000 fresh ones, at a cost of 280 m per drive. An ablation measured what each rule costs.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives.
- **Forecaster:** a neural network giving each nearby car several possible 6 s paths, each with a probability.
- **Planner:** every second it tries every 3-move plan (up to 125), throws out any that comes too close to a predicted path (7 m along the road, 2.5 m across), and drives the first move of the one that goes farthest.
- **Test:** 1,000 fixed unseen roads with each of 3 Forecasters (the same network, 3 training seeds). A rule only counts if it holds on all 3.

## Why the 19 crashes happened

Replaying all 19 crashes of the rule-free Planner showed two kinds:
- **13 were the Planner's own fault.** Safety was pass/fail and the farthest plan won, so it always chose "keep going now, slow down *next* second". Re-planning each second pushed the slow-down off again until no safe plan was left.
- **6 were surprise lane changes** by other cars early in the drive.

## Rule 1: keep-brake

**Rule:** a move is only fully allowed if, after it, braking for the rest of the plan stays clear of every car ahead. (Real planners keep a similar fail-safe; Mobileye's RSS is one form.)

**Result:** 1.9% → **0.6%**; 15 of the 19 crashes gone, for 37 m less per drive.

**Before / after, road 2000143.** *Before:* it stays at 30 m/s behind a slower car, always planning to slow "next second", and crashes. *After:* it moves to the free lane in time.

![Keep-brake: before and after on road 2000143](media/zero_crash_keepbrake_road143.gif)

([MP4](media/zero_crash_keepbrake_road143.mp4))

**The Planner's view of the "before" drive.** At seconds 14 and 15, turning right was safe but tied with keeping going (150 m each in 5 s), and the tie went to keep going. At second 17 no safe plan was left. So it never chose to crash; the turn kept being put off.

![Plan viewer: road 2000143 before keep-brake](media/zero_crash_planview_road143.gif)

([MP4](media/zero_crash_planview_road143.mp4))

## Rules 2–4

Each targets a pattern found in the remaining crashes:
- **Prefer room:** among safe plans, give up a little distance to keep about 15 m ahead.
- **6-path Forecaster, keep every guess:** plan against unlikely paths too (with room cost weighted by each path's probability).
- **Brake-ahead:** the braking check must also hold if the car ahead brakes hard (5 m/s²).
- **Brake-if-stuck:** if every plan comes too close, brake.
- **Brake-rank:** if no move passes keep-brake, pick the one where braking stays clear longest.

**Before / after, road 2000442.** *Before:* it changes lane close behind a slower car and can't stop in time. *After* (brake-ahead): it must be able to stop if that car brakes hard, so it stays back.

![Brake-ahead: before and after on road 2000442](media/zero_crash_brakeahead_road442.gif)

([MP4](media/zero_crash_brakeahead_road442.mp4))

## Results

![Crash rate and distance after each step](media/zero_crash_tradeoff.png)

| Step | Crashes | Distance |
|---|---|---|
| No safety rules (1 Forecaster) | 1.9% | 1,121 m |
| + keep-brake (1 Forecaster) | 0.6% | 1,084 m |
| + prefer room | 2 / 4 / 3 | 1,031 m |
| 6-path Forecaster, every guess kept | 1 / 1 / 0 | 952 m |
| + brake-ahead (6 m/s²) + brake-if-stuck | 0 / 0 / 2 | 845 m |
| + brake-rank, brake-ahead eased to 5 m/s² | **0 / 0 / 0** | **841 m** |
| **Confirm: 1,000 fresh roads** | **0 / 0 / 0** | **841 m** |

(Crashes per Forecaster where 3 were used, 1,000 roads each.)

## What each rule costs (ablation)

Removing one rule at a time from the final Planner (0 crashes, 842 m on these roads):

| Rule removed | Crashes | Distance gained |
|---|---|---|
| Brake-ahead | 1 | +85 m |
| Keep every guess (3 Forecasters) | 0 / 1 / 2 | +19 m |
| Brake-rank | 2 | +9 m |
| Prefer room | 0 | −1 m (no longer needed) |

Every rule but "prefer room" still earns its place.

**What came next:** zero crashes made the Planner cautious. Later fixes got the distance back with 3 crashes in 3,000 drives at 1,085 m: see [Planner crash fixes](planner_crash_fixes.md).

## Takeaways

- **Find the cause before adding a rule:** each rule came from replaying specific crashes.
- **Pass/fail safety plus "go farthest" waits until the last safe moment.** A fail-safe (keep-brake) fixes that.
- **Test on several seeds and fresh roads,** and **measure what each rule costs.**

## Reproduce

```
venv/Scripts/python.exe research/judge.py full --min-prob 0 --keep-brake --room 15 --room-weight 1 --room-prob --brake-ahead 5 --brake-if-stuck --brake-rank --target-speeds 0 5 10 15 20 25 30
```

Plan viewer: `stack/plan_viewer.py`.
