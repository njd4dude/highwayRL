# Case studies

Problems solved (and one that wasn't), each with the fix, before/after videos on the same roads, and measured results.

All work is in [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0` (3 lanes, dense traffic, 40 s drives), tested on fixed roads never used in training.

| Case study | In one line | Headline |
|---|---|---|
| [Comparing four forecasters for a highway Planner](forecaster_comparison.md) | The step-by-step forecaster had half the baseline's average error but crashed 3× more, because it missed hard braking; forecasting whole paths, several per car, fixed it | 22.3% → 2.8% → 0.6% crashes (baseline 7.4%) |
| [Getting a highway Planner to zero crashes](zero_crashes.md) | Safety rules added one at a time from replayed crashes, and what each costs | 1.9% → 0 of 3,000 drives, confirmed on fresh roads |
| [Planner crash fixes: a 0.2 s check and a lane-change bug](planner_crash_fixes.md) | Re-checking the plan between decisions, and letting the car back out of a lane change | 33 → 3 crashes in 3,000 drives |
| [Training a reinforcement-learning driver on its own crashes](precrash_starts.md) | Restarting training just before past crashes, with exact replay | Unseen crash situations: 100% → 38% crashed |
| [Teaching it with keyboard corrections (negative result)](keyboard_corrections.md) | Imitating 104 human corrections made driving worse, and why | 9% vs 5% crashes for the control |
| [Measuring before optimising: 7× faster experiments](training_speed.md) | The simulator was 95% of the time; finding what made the fast one fast | 7–8× faster training, Planner tests 2.5 h → 4 min |

Names used throughout: **Forecaster** (predicts other cars' possible paths), **Planner** (search-based driver using the Forecaster), **Oracle** (planner with perfect knowledge, for comparison), **DQN driver** (reinforcement learning), **Plan viewer** (replays a drive showing the Planner's reasoning).
