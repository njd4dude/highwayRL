# Goal: drive as far as possible in 40 s on highway-fast-v0

Started 2026-12-10 · **Status: open.** RL has levelled off near 1,065 m; a
simple planner goes farther.

## The goal

The farthest distance per 40 s episode on highway-fast-v0 (3 lanes, 20 cars).
The maximum is 1,200 m: 30 m/s, the top speed, for all 40 decisions. Two things
cost distance: crashing (the episode ends) and driving below top speed.

Drivers are ranked by mean distance on the same 1,000 unseen layouts (seeds
2,000,000 to 2,000,999), where a crash rate is good to about ±2 points. Reward
isn't used to rank, since it depends on each run's reward settings. How to read
scores: [EXPERIMENTS.md, Reading scores](../EXPERIMENTS.md#reading-scores).

## Where we are

| Driver | First 200 unseen | All 1,000 unseen |
|---|---|---|
| Planner with perfect prediction (`stack/oracle.py`) | 0.5% (1 crash), 1,162 m, 29.1 m/s | 1.4% (14 crashes), 1,155 m, 29.1 m/s |
| Planner with constant-velocity prediction (`--predict constant-velocity` (removed 2026-12-24; in git history up to 29f4422)) | 5.5% (11 crashes), 1,112 m, 29.1 m/s | 8.4% (84 crashes), 1,080 m, 29.0 m/s |
| Planner with learned prediction (`--predict learned`, `stack/predictor.py` (removed 2026-12-24; in git history up to 29f4422)) | — | 25% (251 crashes), 932 m, 29.0 m/s |
| Planner with perfect prediction, guided search (RL model's top 2 moves), depth 5 | 0% (0 crashes), 1,171 m, 29.3 m/s | not run |
| Realistic planner: learned paths, geometry check, speeds 0 to 30 (`stack/planner.py`) | — | 1.9% (19 crashes), 1,121 m, 28.4 m/s |
| The same plus a safe way to brake (`--keep-brake`) | — | 0.6% (6 crashes), 1,084 m, 27.2 m/s |
| The same plus full lane change for drifting paths (`--drift 0.5`) | — | 0.8% (8 crashes), 1,079 m, 27.1 m/s |
| Fail-safe Planner, 8 m gap (`--margin-x 3`) | — | 0.6% (6 crashes), 1,071 m, 26.9 m/s |
| Fail-safe Planner, 9 m gap (`--margin-x 4`) | — | 0.7% (7 crashes), 1,053 m, 26.5 m/s |
| Fail-safe Planner, prefer room (`--room 15 --room-weight 1`) | — | 0.2% (2 crashes), 1,030 m, 25.8 m/s |
| Fail-safe Planner, prefer room, weight 3 | — | 0.3% (3 crashes), 982 m, 24.6 m/s |
| Fail-safe Planner, prefer room, Forecaster with last-second history | — | 0.1%, 0.5%, 0.4% over 3 training seeds (mean 0.33%), about 1,030 m |
| The same, Forecaster with 1 path per car | — | 1.0% (10 crashes), 1,030 m, 26.0 m/s |
| The same, 6 paths per car, keeping every path (`--min-prob 0`), 3 seeds | — | 0.1%, 0.1%, 0% (mean 0.07%), 906 / 933 / 922 m |
| The same, 6 paths, room cost weighted by probability (`--room-prob`), 3 seeds | — | 0.1%, 0.1%, 0% (mean 0.07%), 929 / 968 / 958 m |
| The same, + `--brake-ahead 6 --brake-if-stuck`, 3 seeds | — | 0%, 0%, 0.2% (mean 0.07%), 853 / 840 / 843 m |
| The same, + `--brake-rank`, 3 seeds | — | **0%, 0%, 0%**, 833 / 828 / 832 m |
| The same, `--brake-ahead 5`, 3 seeds | — | **0%, 0%, 0%**, 842 / 838 / 842 m |
| The same, `--brake-ahead 4`, 3 seeds | — | 0.1%, 0%, 0%, 852 / 854 / 856 m |
| The same, `--brake-ahead 5 --wall-prob 0.03`, 3 seeds | — | 0%, 0%, 0%, 842 / 839 / 842 m |
| The zero-crash setup (`--brake-ahead 5`) with 3 paths per car, 3 seeds | — | 0.2%, 0.2%, 0%, 858 / 859 / 860 m |
| The same, 3 paths per car, keeping every path, 3 seeds | — | 0.2%, 0.5%, 0.2% (mean 0.3%), 1,022 / 1,023 / 1,020 m |
| The same, Forecaster without history, 3 seeds | — | 0.2%, 0.4%, 0.3% (mean 0.30%), about 1,030 m |
| Planner with perfect prediction, speeds 0 to 30, `--keep-brake` (fair Oracle) | 0% | 0% (0 crashes), 1,139 m, 28.5 m/s |
| Top RL model: DQN at 2 decisions a second, speeds 10 to 30, after three practice rounds on its own crashes (1.28M, `best_model.zip`) | 4%, 1,129 m, 29.2 m/s | 5%, 1,126 m, 29.2 m/s |
| RL at 2 decisions a second after one round of pre-crash starts (960k, `best_model.zip`) | 9%, 1,113 m, 29.3 m/s | 11%, 1,103 m, 29.3 m/s |
| Best at 1 decision a second: round 3 of pre-crash starts (900k, `best_model.zip`) | 12%, 1,077 m, 28.6 m/s | 11%, 1,067 m, 28.5 m/s |
| RL, round 1 (580k, `model.zip`) | 10%, 1,076 m, 28.4 m/s | 10%, 1,064 m, 28.5 m/s |

Each cell is crash rate, mean distance and mean speed, on the first 200 unseen
layouts (seeds 2,000,000 to 2,000,199), where a crash rate is good to about ±4
to 5 points. The planners were scored on the other 800 later (2026-12-23):
the first 200 flattered the constant-velocity planner, which crashed on 9% of
the rest. On all 1,000 it is level with typical RL on crashes (RL's falling
learning rate pair: 9 to 13%) and about 20 to 30 m behind on distance. The two 1 a
second RL models are level on both. The 2 a second models drive faster (29.2 to
29.3 against 28.5 m/s). The top one now beats the constant-velocity planner on
both crashes and distance (4% and 1,129 m against 5.5% and 1,112 m); only the
planner with perfect prediction is ahead. On the first 100 alone, round 1 looked much better
(7% against 12%), which shows how much 100 layouts can vary.

The constant-velocity planner has about half the RL models' crashes and goes
about 35 m farther. 9 of its 11 crashes came in the first 10 decisions.

**Why the perfect planner isn't at 0%:** knowing the future only helps as far as
it looks. Its one crash (layout 2,000,199, decision 12) came from a lane change
at decision 7 behind a car doing 19.5 m/s, which ours can't slow below (20 m/s is
its lowest speed). Over its 5-second window the gap shrank to 0.3 m but didn't
close, so the plan counted as safe, and it beat braking by 1 cm. The cars touched
one second after the window ended. It only checks whether a plan crashes, not
how close it comes.

Every driver here uses highway-env's default controls: 5 moves (`LANE_LEFT`,
`IDLE`, `LANE_RIGHT`, `FASTER`, `SLOWER`), target speeds of 20, 25 and 30 m/s,
and 1 decision a second, except the 2 a second RL models (which also simulate
6 physics frames a second instead of 5). The results hold for those controls only.

## What's been tried

Scores on the 1,000 unseen layouts unless marked. One run each, so small gaps are noise.

| Approach | Result | Verdict |
|---|---|---|
| DQN from scratch to 500k: no normalizing, -2 crash, learning rate 2.5e-4 | 17%, 1,051 m | The starting point. Levelled off from about 340k |
| Pre-crash starts: 30% of episodes start 5 decisions before the model's own crashes, with 10% exploration and -5 crash | 10%, 1,064 m (round 1, 580k) | Cut crashes, but the car drove slower, so distance stayed flat. Confounded with the -5 crash reward ([PRECRASH_STARTS.md](../PRECRASH_STARTS.md)) |
| 10% exploration and -5 crash without pre-crash starts (control) | 13%, 1,051 m | Within noise of pre-crash starts; needs more seeds |
| Rounds 2 and 3 of pre-crash starts | 14%, 1,056 m; 11%, 1,067 m | No better than round 1 |
| Learning rate falling to 2.5e-5 | 11%, 1,068 m | The last step became dependable, not better |
| Speed reward 0.6 or 1.0 instead of 0.4 | 14%, 1,072 m; 15 to 16%, 1,052 to 1,063 m | No faster at 1.0, more crashes. The reward's balance isn't what holds distance back |
| Gamma 0.9 instead of 0.8 | Looked worse | Confounded with a crash reward change |
| Target speeds down to 0 m/s instead of 20 | 16%, 1,044 m | Used the low speeds, crashed as often |
| 2 decisions a second instead of 1 | 16%, 1,069 m | About level |
| 2 decisions a second, trained on to 2M steps | 18%, 1,074 m | No better than at 1M |
| 2 decisions a second + one round of pre-crash starts | 11%, 1,103 m | Farthest RL model: crashes cut as at 1 a second, and faster |
| Same, without the pre-crash starts (control: -5 crash, 10% exploration only) | 21%, 1,044 m | Worse: the pre-crash starts did the work |
| 2 decisions a second, second round of pre-crash starts (596 starts) | 17%, 1,073 m | Worse than round 1, as at 1 a second |
| Round 1 at 2 a second continued with gamma 0.9 a second instead of 0.8 | 16%, 1,083 m (`model.zip` 12%, 1,101 m); 160k more: 16%, 1,087 m (12%, 1,100 m) | Level with round 1, and longer didn't change it |
| Round 1 at 2 a second with 50% of episodes from pre-crash starts instead of 30% | 15%, 1,077 m (`model.zip` 14%, 1,078 m) | No better than 30%; better only on the held-out starts |
| Round 1 at 2 a second continued with target speeds 10 to 30 instead of 20 to 30 | 10%, 1,110 m (`model.zip` 16%, 1,070 m) | Level with round 1; it used the low speeds in 16% of episodes |
| That model plus another practice round on 113 of its own fresh crashes | 5%, 1,126 m (`model.zip` 7%, 1,113 m) | Top RL model file, but a lucky run: the same round with seed 2 scored 15% (below) |
| The same, 160k longer on the same starts | 15%, 1,078 m (`model.zip` 31%, 991 m) | Much worse: practising the same starts longer undoes the gain |
| The same two practice rounds at speeds 20 to 30 instead of 10 to 30 | 14%, 1,082 m (`model.zip` 19%, 1,062 m) | Looked like the lower speeds made the difference, but the seed repeat below scored the same 15% |
| The 5% model plus a round on its own 118 fresh crashes | 14%, 1,092 m (`model.zip` 11%, 1,111 m) | Worse: the 5% model looks like a high point, not a level to build on |
| The 5% model's round again with seed 2 | 15%, 1,086 m (`model.zip` 19%, 1,061 m) | The 5% was luck; the round typically lands near 15%, like the speeds 20 to 30 version |
| The same round with the learning rate falling from 2.5e-4 to 2.5e-5, seeds 1 and 2 | 12%, 1,097 m and 10%, 1,110 m (`model.zip` 13% and 9%) | Settled: the seeds agree and `model.zip` matches the best snapshot, but at round 1's level |
| The same plus keyboard corrections (1,796 decisions from 104 crashes, DQfD margin loss) | 9%, 1,094 m (`model.zip` 11%, 1,098 m) | Worse than without them; it learned the moves but drove worse overall ([KEYBOARD_CORRECTIONS.md](../KEYBOARD_CORRECTIONS.md)) |
| Smaller network: 64-64 instead of 256-256 | 23%, 939 m | Clearly worse |
| Bigger network: 3 layers of 512 instead of 256-256 | 28%, 988 m | Worse, not better. With 64-64, this shows network size isn't what holds RL back |
| Planner, perfect prediction | 0.5%, 1,162 m (first 200) | The bar: what knowing the future is worth |
| Planner, constant-velocity prediction | 5.5%, 1,112 m (first 200) | Beats RL with no learning. 9 of 11 crashes came in the first 10 decisions; on the first 100, perfect prediction avoided every one, so they're prediction failures |
| Seeing more cars than the nearest 4 | Dropped, not run | Crash videos showed the car it hit was nearly always already seen |

## What holds distance back now

- **RL:** now 5% crashes at 29.2 m/s (one run, not yet repeated). Before that it
  sat at about 10% crashes and 28.5 m/s, which cost about as much distance as the
  crashes. Neither more reward for speed, more training, a
  lower learning rate nor a bigger network moved it past about 1,065 m at 1
  decision a second; deciding 2 times a second plus pre-crash starts reached
  1,103 m by driving faster (29.3 m/s), and a further practice round at speeds
  10 to 30 brought crashes to 5% and distance to 1,126 m in one run, but the same
  round with seed 2 scored 15%, so that model is a lucky draw. It
  isn't what it sees: in videos of its crashes the car it hit was nearly always
  among its 4 observed cars. It sees slowing traffic ahead and doesn't brake in
  time (see EXPERIMENTS.md).
- **Planner:** it only looks 3 decisions ahead (plus a 2-decision check), so it
  can't see trouble coming further out. And it only asks whether a plan crashes,
  not how close it comes: its one crash in 200 layouts came from a plan that ended
  its window 30 cm behind a slower car and counted as safe (see EXPERIMENTS.md).
  A safety margin is the fix to try. The RL model went farther on 11 of the
  100 layouts. With constant-velocity prediction, its crashes come from the early
  seconds when traffic is still bunching and braking.

## Next steps

The [realistic stack goal](realistic_stack.md) comes first for now; it also
works toward this one, since its planner is the strongest driver here.

- A deeper or guided search: roadmap step 7 has the RL model's Q-values judge
  where each plan ends up, so the planner can see past 3 decisions.
- RL ideas left from [EXPERIMENTS.md, Next experiments](../EXPERIMENTS.md#next-experiments-ranked):
  pre-crash starts at a -2 crash reward, starting them 3 to 10 decisions
  before each crash instead of always 5, and more exploration only near crashes.
- A training run on the crash corrections.

## Details

- [EXPERIMENTS.md](../EXPERIMENTS.md): every finding, the full ranking and training speed
- [PRECRASH_STARTS.md](../PRECRASH_STARTS.md): the pre-crash starts write-up
- [KEYBOARD_CORRECTIONS.md](../KEYBOARD_CORRECTIONS.md): the keyboard corrections write-up
- [RUN_LOG.md](../RUN_LOG.md): every run's hypothesis, change, result and conclusion
