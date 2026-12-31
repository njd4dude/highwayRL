# Case study: getting a highway Planner to zero crashes

Starting from a Planner that crashed on 1.9% of drives, I added safety rules one at a time, each chosen by replaying crashes and finding why they happened. The result was **0 crashes in 3,000 test drives**, confirmed again on 3,000 fresh drives. The cost was distance, and I measured exactly what each rule costs and what it buys.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives.
- **Forecaster:** a neural network giving each nearby car several possible paths for the next 6 s, each with a probability.
- **Planner:** every second it tries every 3-move plan (up to 125). It throws out any plan that comes too close to a predicted path (within 7 m along the road and 2.5 m across, centre to centre), then drives the first move of the plan that goes farthest.
- **Test:** 1,000 fixed unseen roads with each of 3 Forecasters, the same network trained from 3 random seeds. A rule only counts if it holds on all 3. The final check uses 1,000 *fresh* roads never used before.

## Why the 19 crashes happened

Replaying all 19 crashes of the rule-free Planner (1.9%) in the Plan viewer showed two kinds:

- **13 were the Planner's own fault.** The car it hit did roughly what was forecast. But safety was pass/fail, and among passing plans the farthest one won, so it always picked "keep going now, slow down *next* second", the last moment that still passed. Re-planning every second pushed the slow-down off again, until no safe plan was left. In 11 of the 13, braking alone had already been too late for 1–4 seconds.
- **6 were surprise lane changes** by other cars early in the drive.

## Rule 1: keep-brake (always keep a safe way to brake)

**Rule:** a first move is only fully allowed if, after it, braking every second for the rest of the plan would stay clear of every car ahead. Moves that fail rank below every move that passes. Real planners keep a similar fail-safe trajectory (Mobileye's RSS is one form).

**Result:** 1.9% → **0.6%**, and 15 of the 19 crashes were gone. Distance fell from 1,121 m to 1,084 m.

**Before / after, road 2000143** (from 9 s into the drive). *Before:* it keeps going at 30 m/s behind a slower car, always planning to slow "next second", and crashes at 16.4 s. *After:* every move must leave a safe way to brake, so it moves to the free lane in time.

![Keep-brake: before and after on road 2000143](media/zero_crash_keepbrake_road143.gif)

([MP4](media/zero_crash_keepbrake_road143.mp4))

**Why it didn't just turn right: the Planner's view.** The same "before" drive in the Plan viewer, last 6 s. Each frame shows the plan (blue), the guessed paths of nearby cars, why every other move lost, and a ranking of every move it could make now, with how far each one's best plan goes in 5 s:

![Plan viewer: road 2000143 before keep-brake](media/zero_crash_planview_road143.gif)

([MP4](media/zero_crash_planview_road143.mp4))

- **Seconds 14 and 15:** turning right was safe ("clear of every guess"), but the ranking shows it tied with keeping going (150 m each), and the tie went to keep going. So the plan was always "keep going, *then* change right".
- **Second 17:** no safe plan was left: every move came too close to the car ahead's guessed path. With no rule for that case it did its default move, keep going, and crashed.

So it never chose to ram the car: the turn kept being put off until it was too late. Keep-brake stops this, because keeping going at 30 m/s behind a slower car fails the "can I still brake safely?" check early.

## Rules 2–4: closing the last gaps

Each remaining crash was replayed, and each rule targets one pattern:

- **Prefer room:** among safe plans, give up a little distance to keep about 15 m of space ahead.
- **6-path Forecaster, keep every guess:** plan against even unlikely paths, not only those at least 10% likely. With every guess kept, the room cost counts each path by its probability, so a 5% guess doesn't cost as much room as a 90% one.
- **Brake-ahead:** the braking check must also hold if the car ahead **brakes hard** (5 m/s²), not just if it follows its forecast.
- **Brake-if-stuck:** if every plan comes too close, brake.
- **Brake-rank:** if no move passes keep-brake, pick the one where braking stays clear the *longest*, instead of the farthest.

**Before / after, road 2000442.** *Before* (keep-brake but no brake-ahead): it changes left in close behind a slower car, and even braking can't stop in time, crashing at 3.6 s. *After* (brake-ahead): it must be able to stop even if the car ahead brakes hard, so it stays back.

![Brake-ahead: before and after on road 2000442](media/zero_crash_brakeahead_road442.gif)

([MP4](media/zero_crash_brakeahead_road442.mp4))

## Results

![Crash rate and distance after each step](media/zero_crash_tradeoff.png)

| Step | Crashes | Distance |
|---|---|---|
| Forecaster, no safety rules (1 Forecaster) | 1.9% | 1,121 m |
| + keep-brake (1 Forecaster) | 0.6% | 1,084 m |
| + prefer room | 2 / 4 / 3 | 1,031 m |
| 6-path Forecaster, keep every guess, room cost by probability | 1 / 1 / 0 | 952 m |
| + brake-ahead + brake-if-stuck | 0 / 0 / 2 | 845 m |
| + brake-rank, brake-ahead eased from 6 to 5 m/s² | **0 / 0 / 0** | **841 m** |
| **Confirm: 1,000 fresh roads** | **0 / 0 / 0** | **841 m** |

(Crashes per Forecaster where 3 were used. 1,000 roads each.)

## What each rule costs and buys (ablation)

With zero crashes reached, I removed one rule at a time from the final Planner. That shows whether every rule is still needed and what it costs. Same 1,000 roads, 1 Forecaster unless noted (the final Planner scores 0 crashes and 842 m there):

| Rule removed | Crashes | Distance gained |
|---|---|---|
| Brake-ahead | 1 | +85 m |
| Keep every guess (drop paths under 10%), 3 Forecasters | 0 / 1 / 2 | +19 m |
| Brake-rank | 2 | +9 m |
| Prefer room | 0 | −1 m (no longer needed) |

Every rule but one still earns its place. "Prefer room" had become redundant once the stronger rules were in.

## The trade-off, and what came next

Zero crashes cost about 280 m per drive (1,121 → 841 m). The Planner became cautious: it changed lanes only about 1.5 times per drive. Later work got most of that distance back while staying near zero: re-checking the plan every 0.2 s and fixing a lane-change bug led to 3 crashes in 3,000 drives at 1,085 m. See [Planner crash fixes](planner_crash_fixes.md).

## Takeaways

- **Find the cause before adding a rule.** Each rule came from replaying specific crashes, not from guessing.
- **Pass/fail safety plus "go farthest" makes a planner wait until the last safe moment.** A fail-safe trajectory (keep-brake) fixes that.
- **Test on several seeds and fresh data.** A result counted only at 0 crashes on all 3 Forecasters, and was confirmed on new roads.
- **Measure what each rule costs.** The ablation shows the price of every rule, and found one that was no longer needed.

## Reproduce

```
venv/Scripts/python.exe research/judge.py full --min-prob 0 --keep-brake --room 15 --room-weight 1 --room-prob --brake-ahead 5 --brake-if-stuck --brake-rank --target-speeds 0 5 10 15 20 25 30
```

The videos replay each run's saved moves in the simulator (same road, same start); the Plan viewer (`stack/plan_viewer.py`) shows the Planner's reasoning for any drive.
