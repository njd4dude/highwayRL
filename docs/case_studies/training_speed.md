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

## How it was measured

**Simulator speed (sections 2 and 3)** is measured by [`tools/benchmark_speed.py`](../../tools/benchmark_speed.py). It starts the parallel copies, warms them up, then makes random moves for a fixed time and counts steps a second, all copies together. There's no learning, so this is the simulator's own speed.

```
venv/Scripts/python.exe -m tools.benchmark_speed changes   # each of highway-fast-v0's changes on its own, 12 copies
venv/Scripts/python.exe -m tools.benchmark_speed envs      # 1, 4, 8, 12, 16 and 20 copies, both envs
```

Close other programs first: anything else using the CPU lowers the numbers. Results are saved to `runs/benchmarks/`.

The charts show the original measurements (2026-12-10). I wrote the script later and re-ran it on 2026-12-30 on the same machine. It agreed on every conclusion:

| | Original | Re-run |
|---|---|---|
| highway-v0, 12 copies | 45 steps/s | 42 steps/s |
| 5 physics frames a second | 2.4× | 2.5× |
| 3 lanes and 20 cars | 3.9× | 4.0× |
| All four config changes | 8.1× | 8.9× |
| highway-fast-v0 | 9.2× | 10.5× |
| highway-v0, 4 / 8 / 16 copies | 24 / 41 / 50 steps/s | 24 / 38 / 47 steps/s |
| highway-fast-v0, 4 / 8 / 16 copies | 168 / 359 / 494 steps/s | 167 / 339 / 501 steps/s |
| Fastest number of copies | 16 | 16 |

One re-run came out lower at 4 and 8 copies (15 and 29 steps/s on highway-v0), probably because something else was using the CPU; a second re-run matched the original.

**Training speed (section 1)** was measured with real DQN training, 12 copies, the settings in `config.py`, with simulation-only speed timed the same way for comparison. Training speed in real runs comes from TensorBoard's `time/fps`, which also counts mid-training tests and checkpoints, so it's lower: about 32 steps/s on highway-v0 and 250 on highway-fast-v0.

**Pre-crash starts (section 4):** 20k training steps from the same model, 12 copies, 30% of episodes from the 148 pre-crash starts, each setting run twice (296/297, 192/193, 195/197 with the replay thrown away, 277/289 with snapshots). The snapshot code is in `rl/evaluate.py` (`with_snapshots`).

**Planner (section 5):** the run times of the 1,000-road tests, as each run records them.

All original numbers and dates: `docs/EXPERIMENTS.md`, section "Training speed".
