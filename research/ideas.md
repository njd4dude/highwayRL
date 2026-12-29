# Ideas

Ranked, best first. The loop takes the top open idea, and adds new ones as it learns.
Mark one done with the notebook entry numbers that tested it.

## Open

1. **Near misses cost something.** The 7 m rule is pass/fail. On road 2000297 the plan missed car 1's 38% guess by about 1 m, counted as fully clear, and crashed. Add a cost for coming within a few metres of any guess, including cars merging in beside us, not just cars ahead in our lane like the room cost.
2. **Compare with the Oracle.** Find roads where the Oracle passes and the Planner stays behind; record what blocked the Planner there (stop test, 7 m rule, room cost). Analysis, not a judged run: use it to pick ideas.
3. **Brake-ahead by lane.** Hard braking (5) only for the car ahead in our lane; gentler (like 3) for cars in the lanes beside us.
4. **Lower or drop the room cost.** room 10, room 5, room 0.
5. **Plan 4 moves ahead** (depth 4) so a pass can pay off inside the plan. Check how much slower it is first.
6. **Reaction time.** The stop test waits 1 decision before braking. Safer and more realistic; expect less distance.

## Needs a human

- Retraining the Forecaster (more data, longer training): the judge's 3 Forecasters are fixed.
- **Judge training step (after the supervised session):** let experiments change the Forecaster's code. The judge trains it on 3 seeds with fixed data (roads 3,000,000+ only) and a fixed budget (about 2 min each), caches the nets by code hash, then drives as usual. Later: a cheap screening version for long training like the DQN driver.
- Our car braking harder (about 10 m/s per second, like a real car): changes the simulator, so it isn't comparable.

## Done

- Weighted stop test (`--stop-limit`): 10% crashed once on full (road 2000297), 5% passed full (0/0/0, 853 m) but crashed once on the fresh roads (854 m). Not promoted; entries 11-17, code in research/diffs/17.patch. Could come back paired with the near-miss cost.

- Room by probability, brake-ahead 6/5/4, brake-if-stuck, brake-rank, wall-prob, 3 paths: notebook entries 1-8.
