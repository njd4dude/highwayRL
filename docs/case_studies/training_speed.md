# Case study: measuring before optimising, and making experiments 7× faster

My first guesses about where training time went were wrong. I had assumed network updates took about half the time and a faster simulator would give about 2×. Measuring showed the **simulator was 95% of the time**, and a lighter simulator configuration trained **7× faster**. That turned a multi-seed test from hours into minutes, and changed which experiments were affordable.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv), pure Python. `highway-v0` is the default; `highway-fast-v0` is a lighter variant.
- **Training:** DQN (stable-baselines3) with 12 simulator copies running in parallel processes.
- **Machine:** 8 physical cores (16 logical), CPU only.

## 1. Where the time goes

I timed the simulator alone (random moves) and full training separately:

| Simulator | Simulation only | Full training | Share of time in simulation |
|---|---|---|---|
| highway-v0 | 45 steps/s | 43 steps/s | **about 95%** |
| highway-fast-v0 | 452 steps/s | 308 steps/s | about 70% |

One network update takes 0.9 ms. On highway-v0, cutting updates from 12 a round to 1 only raised speed from 43 to 45 steps/s. **Optimising the learning code would have been wasted effort**; the simulator was the bottleneck.

## 2. Why highway-fast-v0 is fast

highway-fast-v0 changes four settings and one piece of code. To find out which mattered, I applied each change to highway-v0 on its own:

![Simulation speed for each change](media/training_speed_env_changes.png)

- **Fewer lanes and cars is the biggest lever** (3 lanes and 20 cars instead of 4 and 50: about 4×), because every car checks the cars around it every frame.
- 5 physics frames a second instead of 15 gives 2.4×.
- Together the config changes give 8×. Skipping crash checks between non-player cars adds the last 14%.

**The catch:** a different simulator is a different task. Fewer cars and coarser physics change the driving, so after switching I re-baselined and never compared results across the two.

## 3. How many parallel copies

![Speed-up over 1 env](media/training_speed_envs.png)

- Speed grows almost in step with copies up to the **8 physical cores**, then much more slowly: going from 8 to 16 copies adds only 22–38%.
- 16 copies is fastest, 8–15% over 12. 20 is slower again, from contention.
- Training stayed at 12 copies; the measurement showed 16 would be slightly faster.

## 4. A 34% slowdown hiding in a new feature

[Pre-crash starts](precrash_starts.md) begin training episodes just before past crashes. They do this by resetting the road and **replaying** the moves that led there. Training dropped from 296 to 192 steps/s.

Measuring narrowed it down:
- Replaying and then *throwing the replay away* was just as slow, so shorter episodes and extra resets cost nothing (a reset is a third of a step).
- The replay was only about 15% more simulation, but it cost 34% of the time. The parallel copies run in lock-step, so **all 12 wait while one replays**.

**Fix:** save a snapshot of the simulator at each start point once, cache it next to the starts file, and load it instead of replaying. I checked it on all 540 starts: the snapshot played out **identically, step for step**, to the replay.

![Training speed with pre-crash starts](media/training_speed_precrash.png)

## 5. The same lesson in the Planner: 2.5 hours → 4 minutes

The first search-based planner imagined the future by **copying the simulator** for each candidate plan. A 1,000-road test took **2.5 hours**. The redesigned Planner replaces those copies with a simple model of our own car plus the Forecaster's predicted paths for other cars, and the same test took **about 4 minutes** (about 35× faster).

That speed is what made the later work possible. The [zero-crash](zero_crashes.md) and [crash-fix](planner_crash_fixes.md) case studies each ran dozens of 3,000-drive tests.

## Results

| Change | Before | After |
|---|---|---|
| highway-v0 → highway-fast-v0 (DQN training, real runs) | about 32 steps/s | about 250 steps/s (**7–8×**) |
| Pre-crash starts: replay → snapshot | 192 steps/s | 283 steps/s (**+47%**) |
| Planner: simulator copies → predicted paths (1,000 roads) | 2.5 h | about 4 min (**about 35×**) |

## Takeaways

- **Measure, don't guess.** My estimates of where time went (half in updates, 2× from the faster env) were both wrong.
- **Time the parts separately:** simulation alone vs full training immediately showed the bottleneck.
- **Ablate a speed-up like any other result.** It showed *which* change mattered (fewer cars) and what it costs (a different task).
- **Parallel lock-step has a hidden cost:** one slow copy holds back all the others.
- **Verify an optimisation didn't change behaviour.** The snapshot matched the replay step for step on all 540 starts.
- **Speed buys experiments.** A 35× faster test is the difference between one run a day and a research loop.

## Reproduce

Measurements and dates: `docs/EXPERIMENTS.md`, section "Training speed". Pre-crash snapshot code: `rl/evaluate.py` (`with_snapshots`).
