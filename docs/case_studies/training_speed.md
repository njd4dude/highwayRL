# Case study: measuring before optimising, and making experiments 7× faster

I had guessed network updates took half the training time and a faster simulator would give 2×. Measuring showed the **simulator was 95% of the time**, and a lighter simulator configuration trained **7× faster**, turning multi-seed tests from hours into minutes.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv), pure Python: `highway-v0` (default) and `highway-fast-v0` (lighter).
- **Training:** DQN with 12 simulator copies in parallel, on 8 CPU cores.

## 1. Where the time goes

| Simulator | Simulation only | Full training | Time in simulation |
|---|---|---|---|
| highway-v0 | 45 steps/s | 43 steps/s | **about 95%** |
| highway-fast-v0 | 452 steps/s | 308 steps/s | about 70% |

Cutting network updates from 12 a round to 1 only raised highway-v0 from 43 to 45 steps/s. Optimising the learning code would have been wasted effort.

## 2. Why highway-fast-v0 is fast

Each of its changes applied to highway-v0 on its own:

![Simulation speed for each change](media/training_speed_env_changes.png)

- **Fewer lanes and cars** (3 and 20 instead of 4 and 50) is the biggest lever, about 4×: every car checks the cars around it each frame.
- **5 physics frames a second instead of 15:** 2.4×.
- All together about 9×. But it's a different task, so I never compared results across the two simulators.

## 3. How many parallel copies

![Speed-up over 1 env](media/training_speed_envs.png)

Speed grows almost in step with copies up to the 8 cores, then slowly; 16 is fastest, 20 slower again.

## 4. A 34% slowdown hiding in a new feature

[Pre-crash starts](precrash_starts.md) replay the moves leading up to past crashes, and training dropped from 296 to 192 steps/s. The replay was only 15% more simulation, but the 12 copies run in lock-step, so **all wait while one replays**. **Fix:** save a snapshot of the simulator at each start once and load it. It matched the replay step for step on all 540 starts.

![Training speed with pre-crash starts](media/training_speed_precrash.png)

## 5. The same lesson in the Planner

The first planner copied the simulator for every candidate plan: 2.5 hours per 1,000-road test. Replacing the copies with a model of our own car plus predicted paths cut it to **about 4 minutes**. That made the dozens of 3,000-drive tests in the [zero-crash](zero_crashes.md) and [crash-fix](planner_crash_fixes.md) work possible.

## Results

| Change | Before | After |
|---|---|---|
| highway-v0 → highway-fast-v0 (real training runs) | 32 steps/s | 250 steps/s (**7–8×**) |
| Pre-crash starts: replay → snapshot | 192 steps/s | 283 steps/s (**+47%**) |
| Planner: simulator copies → predicted paths | 2.5 h | 4 min (**about 35×**) |

## Takeaways

- **Measure, don't guess:** both of my estimates were wrong.
- **Time the parts separately:** simulation alone vs full training showed the bottleneck at once.
- **Lock-step parallelism has a hidden cost:** one slow copy holds back the rest.
- **Check an optimisation doesn't change behaviour:** the snapshot matched step for step.

## How it was measured

Simulator speed (sections 2 and 3): [`tools/benchmark_speed.py`](../../tools/benchmark_speed.py), random moves for a fixed time, counting steps a second across all copies. Close other programs first.

```
venv/Scripts/python.exe -m tools.benchmark_speed changes
venv/Scripts/python.exe -m tools.benchmark_speed envs
```

The charts are the original measurements (2026-12-10). A re-run with the script on 2026-12-30 agreed: highway-v0 42 steps/s (45 before), the fast env 10.5× (9.2×), fewer lanes and cars 4.0× (3.9×), and 16 copies fastest.

Training and pre-crash speeds come from real training runs (12 copies, `config.py` settings; pre-crash: 20k steps, each setting run twice). Planner times are each 1,000-road run's recorded time. All original numbers: `docs/EXPERIMENTS.md`, "Training speed".
