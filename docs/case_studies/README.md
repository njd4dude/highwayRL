# Case studies

Short write-ups of problems solved (and one that wasn't) in this project. Each one shows the problem, the fix, before/after videos or charts on the same roads, and the measured results.

All work is in [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0` (3 lanes, dense traffic, 40 s drives), tested on fixed roads never used in training.

| Case study | In one line | Headline |
|---|---|---|
| [Step-by-step predictor vs multi-path Forecaster](prediction_design.md) | The step-by-step predictor (one guess per car) was more accurate than the simple baseline but crashed 3× more: the planner picked plans that relied on its mistakes. The multi-path Forecaster (several guesses per car, plans must be safe against all) crashed 4× less than the baseline | 3× worse than the simple baseline → 4× better (25.1% vs 8.4%, then 1.9% vs 7.4% crashes) |
| [Getting a highway Planner to zero crashes](zero_crashes.md) | Safety rules added one at a time from replayed crashes, with an ablation of what each costs | 1.9% → 0 of 3,000 drives, confirmed on fresh roads |
| [Planner crash fixes: a 0.2 s check and a lane-change bug](planner_crash_fixes.md) | Re-checking the plan between decisions, and letting the car back out of a lane change | 33 → 3 crashes in 3,000 drives |
| [Training a reinforcement-learning driver on its own crashes](precrash_starts.md) | Restarting training just before past crashes, with exact replay | Unseen crash situations: 100% → 38% crashed |
| [Teaching it with keyboard corrections (negative result)](keyboard_corrections.md) | DQfD-style imitation of 104 human corrections made driving worse, and why | 9% vs 5% crashes for the control |
| [Measuring before optimising: 7× faster experiments](training_speed.md) | Profiling showed the simulator was 95% of the time; ablated what made the fast simulator fast | 7–8× faster training, Planner tests 2.5 h → 4 min |

Names used throughout: **Forecaster** (predicts other cars' possible paths), **Planner** (search-based driver using the Forecaster), **Oracle** (planner with perfect knowledge, for comparison), **DQN driver** (reinforcement learning), **Plan viewer** (replays a drive showing the Planner's reasoning).
