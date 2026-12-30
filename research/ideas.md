# Ideas

Ranked, best first. The loop takes the top open idea, and adds new ones as it learns.
Mark one done with the notebook entry numbers that tested it.

## Open

1. **Reaction time.** The stop test waits 1 decision before braking. Safer and more realistic; expect less distance. Not run: crashes are already 0, so it can only lose distance. Worth it only if the goal becomes realism.

## Needs a human

- **Better merge forecasts.** The brake-ahead check for cars beside us covers merges the Forecaster doesn't see coming (road 2000641: one second before a car moved in ahead of us, no guess gave it a merge). It now blocks most speed-ups (69% once long shots expire). A Forecaster that predicts merges earlier is the likely way to more distance at 0 crashes, but the judge's Forecasters are fixed.

- Retraining the Forecaster (more data, longer training): the judge's 3 Forecasters are fixed.
- **Judge training step (after the supervised session):** let experiments change the Forecaster's code. The judge trains it on 3 seeds with fixed data (roads 3,000,000+ only) and a fixed budget (about 2 min each), caches the nets by code hash, then drives as usual. Later: a cheap screening version for long training like the DQN driver.
- Our car braking harder (about 10 m/s per second, like a real car): changes the simulator, so it isn't comparable.

## Done

- **Check the plan every 0.2 s** (`--check-every 1`, 2026-12-29/30, run with the judge directly, not through the loop). Between decisions, every frame: fresh guesses, and plan again at once if the current plan no longer stays clear or can no longer brake. Checked first that with a check that always passes it drives exactly like the normal Planner. Results:
  - 2-rule Planner (`--keep-brake --brake-rank`, min-prob 0.1), full: **2/1/3 crashes (0.2%), 1,084.3 m**, against 8/12/13 (1.1%), 1,079.1 m without the check. About 8 re-plans a drive, runs about 1.7x slower.
  - Best Planner, screen: 0 crashes, 837.2 m (842.1 without): costs 5 m where there were no crashes to prevent.
  - Next: the 2-rule Planner with the check, plus one cheap rule to clear the last 6 crashes, could beat the best (840 m) by about 240 m at 0 crashes. Watch the 6 crash videos first (needs the Plan viewer to replay one-frame runs).
- **Forecaster with a point every 0.2 s** (2026-12-30). Straight lines between true 1-second points miss lane changes by 0.78 m sideways (median; `research/analysis/straight_line_check.py`); a smooth curve doesn't help. So collected 0.2 s data (`collect --fine`, 20261229_234659) and trained a 30-point net (20261230_111951, same score at whole seconds, 0.15 m). On 300 fresh roads (`research/analysis/fine_check.py`), in lane changes its closest guess misses by 2.69 m sideways (median) against 2.47 m for the judge's: the miss is not seeing the lane change at all, not the corner-cutting. In the 2-rule Planner with the check: 2 crashes, 1,083 m, against 2 crashes, 1,084 m. Dead end.

- **What each rule costs** (ablation, entries 45-50: today's best with one rule off, same 1,000 roads, 1 Forecaster unless noted):
  - brake-ahead off: 926.7 m (+85), 1 crash (2000442), 5.2 lane changes vs 1.5. The biggest cost, and it's what stops passing.
  - min-prob 0.1 instead of 0 (ignore guesses under 10%): 860.9 m (+19), 0 crashes on screen, but 0/1/2 on full (2000641, 2000297, 2000713). Needed.
  - room off: 841.0 m (-1), 0 crashes. Does nothing now; a simplification if it ever needs a full run.
  - brake-rank off: 851.5 m (+9), 2 crashes (2000211, 2000586). Needed.
  So of the 297 m to the Oracle, brake-ahead explains about 85 m and keeping every guess about 19 m; the rest is the Forecaster's guesses themselves (the Planner must avoid many possible paths, the Oracle only the real one).

- Room 10 instead of 15: tie (841.6 m, net -448 m on 300 roads); room 5 and 0 skipped. Entries 38-39.
- Depth 4: worse (834.6 m, 3x slower) because the braking check grows to 5 s; depth 4 with tail 1 (same 4 s check): tie (840.2 m, 2x slower). Planning deeper doesn't help. Entries 40-44.

- Brake-ahead by lane (`--brake-ahead-side 3`), 3 versions, entries 28-37. v1 (gentle for cars not in our lane now): 1 crash on 2000641, 846.1 m, lane moves 3.4: we changed lane behind a car assumed to brake gently. v2 (gentle only when we keep our lane): 1 crash on 2000641, 844.3 m: a car from the next lane moved in ahead of us. v3 (gentle only for guesses that never enter our lane): 0 crashes but identical to the best (4 roads changed), since nearly every car has some merge guess. A threshold between v2 and v3 can't help: the merge on 2000641 had no guess a second before. Dead. Code in research/diffs/31.patch, 34.patch, 37.patch.

- Long shots expire (`--expire-prob 0.05 --expire-after 2`): screen better (844.4 m, +2.3, 150 roads gained, 53 lost), full tie (0/0/0, 841.9 vs 840.6). The long-shot blocks vanished but the brake-ahead check took over the same seconds (32% -> 69%). Safe; kept as a building block. Entries 25-27, research/diffs/27.patch.

- Lane-speed credit (`--lane-speed 30`): end-of-plan credit for the speed the lane allows. Tie, 842.08 m, but lane moves 1.74 vs 1.50 (397 roads changed, net -3 m). More lane changes, no more speed; entries 23-24, code in research/diffs/24.patch.
- **Why doesn't it speed up?** (analysis after 3 ties, same script). Over 200 roads, 6,813 seconds below 27 m/s where FASTER was allowed and not picked; every one was blocked by a safety rule: a long-shot (<5%) guess too close 46%, the braking check vs a hard-braking car 32%, the braking check vs a guess 9%, likelier guesses 14%; less distance or room 0%. So ideas that only change which safe plan wins (near-miss, lane-speed) can't add distance; only loosening a safety rule carefully can.

- **Compared with the Oracle** (analysis, 2026-12-29; script `research/analysis/why_no_pass.py`). On the screen roads the Planner is behind the Oracle on all 1,000 (296 m on average): 21.1 vs 28.5 m/s, 1.5 vs 7.1 lane moves a drive, and it picks SLOWER more than FASTER (5,117 vs 4,210). Over 200 roads, 7,715 seconds kept the lane while a lane change was allowed. Why the best lane change lost: a long-shot guess (<5%) too close after the first second 22%; a likely guess (20%+) too close in the first second 20% (a real car beside us: correct); less distance within the 5 s plan 16% (safe, but a pass pays off later: led to lane-speed credit); braking check vs a hard-braking car (brake-ahead) 15%; room 6%; others smaller. Long-shot guesses were tried as non-walls before (wall-prob 0.03, entry 7: tie), probably because the braking check, which still counts every path, then blocks the same lane changes.

- Near misses cost something (`--near`): a cost for coming within a few metres of the too-close box, by path chance. Zone 3 m, weight 10: tie (842.2 m, 23 roads changed); zone 5 m, weight 30: tie (841.8 m, 117 roads changed, net -267 m). Works but doesn't help; entries 19-22, code in research/diffs/22.patch.

- Weighted stop test (`--stop-limit`): 10% crashed once on full (road 2000297), 5% passed full (0/0/0, 853 m) but crashed once on the fresh roads (854 m). Not promoted; entries 11-17, code in research/diffs/17.patch. Could come back paired with the near-miss cost.

- Room by probability, brake-ahead 6/5/4, brake-if-stuck, brake-rank, wall-prob, 3 paths: notebook entries 1-8.
