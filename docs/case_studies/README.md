# Case studies

Short write-ups of problems solved (and one that wasn't) in this project. Each one shows the problem, the fix, before/after videos or charts on the same roads, and the measured results.

All work is in [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0` (3 lanes, dense traffic, 40 s drives), tested on fixed roads never used in training.

| Case study | In one line | Headline |
|---|---|---|
| [Step-by-step predictor vs multi-path Forecaster](prediction_design.md) | A step-by-step predictor was more accurate than the simple baseline but made the Planner crash 3× more. In the same Planner, predicting each car's whole path at once fixed most of it, and several paths per car cut crashes again | 22.3% → 2.8% → 0.6% crashes (baseline 7.4%) |
| [Getting a highway Planner to zero crashes](zero_crashes.md) | Safety rules added one at a time from replayed crashes, with an ablation of what each costs | 1.9% → 0 of 3,000 drives, confirmed on fresh roads |
| [Planner crash fixes: a 0.2 s check and a lane-change bug](planner_crash_fixes.md) | Re-checking the plan between decisions, and letting the car back out of a lane change | 33 → 3 crashes in 3,000 drives |
| [Training a reinforcement-learning driver on its own crashes](precrash_starts.md) | Restarting training just before past crashes, with exact replay | Unseen crash situations: 100% → 38% crashed |
| [Teaching it with keyboard corrections (negative result)](keyboard_corrections.md) | DQfD-style imitation of 104 human corrections made driving worse, and why | 9% vs 5% crashes for the control |
| [Measuring before optimising: 7× faster experiments](training_speed.md) | Profiling showed the simulator was 95% of the time; ablated what made the fast simulator fast | 7–8× faster training, Planner tests 2.5 h → 4 min |

Names used throughout: **Forecaster** (predicts other cars' possible paths), **Planner** (search-based driver using the Forecaster), **Oracle** (planner with perfect knowledge, for comparison), **DQN driver** (reinforcement learning), **Plan viewer** (replays a drive showing the Planner's reasoning).
