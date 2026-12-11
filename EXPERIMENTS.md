# Experiments

The goal is the farthest distance per 40 s episode. The maximum is 1,200 m: 30
m/s, the top speed, for all 40 steps.

**From 2026-12-10 new runs use highway-fast-v0** (3 lanes, 20 cars, 5 physics
frames a second, episodes kept at 40 s), which trains about 9 times faster. Its
scores don't compare with highway-v0's: its traffic is much lighter (see the
highway-fast-v0 findings). Best model, Starting recipe and the highway-v0 tables
below are all highway-v0; the fast-env runs have their own table under Ranking.

This file is the summary: what we've learned, what's still open, and every run
ranked. The full entry for each run (hypothesis, change, result, conclusion) is
in [RUN_LOG.md](RUN_LOG.md), where `train.py` adds new runs.

## Best model

There's no single best model: the leaders are tied within scoring noise. Scored
on the same 200 fixed layouts on 2026-12-10, the 240k-penalty2-lr25 model and the
six models trained on from it all went 1,053 to 1,098 m with 14% to 20% crashes
(see Fixed-layout scores under Ranking). They're DQN, no normalizing, -2 crash,
gamma 0.8, learning rate 2.5e-4, after 240k to 320k steps in a chain of resumes.

The farthest on those layouts is
`raw_crash2/penalty2_chain/20261109_102942_dqn_320k-penalty2-lr25-buffer50k-seed1-resumed`:
1,098 m, 14% crashes, 29.8 m/s. The model they all started from,
`raw_crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed`,
went 1,083 m with 18%, so 80k more steps didn't clearly help any of them.

They already drive at top speed, so crashes cost nearly all of the missing
distance: the farthest one's episodes last 36.8 of 40 steps, and the 3.2 lost
steps are about 95 of its missing 102 m.

## Starting recipe

The settings to build new experiments on, and how sure each one is:

| Setting | Value | How sure |
|---|---|---|
| Algorithm | DQN, two layers of 256 | Shown: PPO was safer but much slower |
| Reward | No normalizing, -2 crash, defaults otherwise (0.4 speed, 0.1 right lane) | Shown over normalizing at 40k and 80k on 3 seeds; -2 against -5 is one run |
| Gamma | 0.8 | 0.9 was no better (one run); 0.99 was unstable |
| Learning rate | 5e-4 to 160k, then 2.5e-4 | One chain; the drop came with 80k more steps, so they aren't separated |
| Replay buffer | 15k, or 50k from 240k on | 50k slightly ahead on 3 runs against 2, within noise |
| Decisions a second | 1 | 2 was no better (one run) |
| Training | About 240k steps, resuming from `model.zip` with its replay buffer | One chain; 80k more on 6 branches didn't clearly help |
| Scoring | `best_model.zip` over 200 episodes on the fixed layouts | Fixed layouts since 2026-12-10 |

To start from the best point rather than from scratch, resume
`raw_crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip`.

## Reading scores

- **Distance, speed and crash rate compare across all runs.** Reward doesn't: it
  depends on the reward settings each run trained with.
- **Scoring noise:** over 200 episodes a crash rate is good to about ±6 to ±7
  points, so gaps under about 10 points can be luck. 48-episode scores have been
  off by 10 to 17 points either way (too kind on `120k-default-gamma09-seed2`,
  `320k-penalty2-lr125` and `320k-penalty2-lr25`, too harsh on
  `320k-penalty2-lr25-buffer50k`). Rank only on 200-episode scores.
- **Training luck is bigger still:** identical settings gave 17% and 49% crashes
  (`dqn_40k` and `40k-default-reward-repeat`). One run per setting can't show a
  difference; compare over 3 seeds.
- **Fixed traffic from 2026-12-10:** `evaluate.py` now replays the same starting
  layouts (seeds 0 to 199 for 200 episodes), so models are compared on the same
  roads. Earlier scores used fresh random traffic each time, and the same model
  can score differently on the two: the original buffer50k model went from 14% to
  20% crashes.

## Findings

Each one says how sure it is. "Shown" means it held across seeds or beyond
scoring noise; "one run" means a single run each, so it could be luck.

**Reward**

- **Not normalizing goes farther early on (shown, 3 seeds).** At 40k it was ahead
  on every seed, 939 m against 840 m on average, and at 80k by more, 1,014 m
  against 861 m. Normalizing pays about 0.7 a step just for surviving, so
  normalized runs first learn to drive safely but slowly, near always braking's
  20 m/s.
- **But normalized runs do reach full speed with more training (one run each).**
  The default reward reached 29.5 m/s by 120k (`120k-default-resumed`, 1,053 m,
  23%; seed 2 977 m, 34%), and its best chain reached 1,069 m. The two rewards
  are the same up to scale and shift (x 1.11 + 2.22), so they share the same best
  driving; the gap is in how fast DQN learns it.
- **Raising the speed reward in normalized runs makes them reckless (shown, 3
  seeds for -3).** Speed 2 with -2 crash: 70% crashes at 40k. With -3: 56% on
  average, still behind not normalized -2 on every seed. With -5 it drove like
  the default reward (18%, 23.4 m/s).
- **Crash penalty -2 against -5, not normalized: no difference (one run each).**
  44% against 42% at 40k.
- **Right lane reward: unresolved (one seed).** With it set to 0 instead of 0.1,
  not normalized -2 was behind at 40k and 80k (892 against 979 m, 963 against
  1,041 m) and ahead at 120k (1,040 against 954 m). Raising it to 0.5 in a
  normalized run moved the car right but didn't cut crashes (78%).

**Training length and learning rate**

- **More steps helped the not normalized -2 chain up to about 120k (one chain).**
  921, 992, 1,049, then 1,057 m, with crashes 46%, 32%, 22%, 21%, at 40k, 80k,
  120k and 160k. It plateaued at 160k.
- **Halving the learning rate after the plateau helped, mixed with extra steps
  (one run).** 160k to 240k at 2.5e-4 gave 14% and 1,102 m. The same change helped
  the 2 decisions a second chain (34% to 24%) but not the default reward chain
  (23% to 25%). Another 80k at 2.5e-4 or 1.25e-4, with a 15k or 50k buffer, on
  six branches, didn't clearly improve on it: on the fixed layouts the start
  scored 18% and 1,083 m, and the branches 14% to 20% and 1,053 to 1,098 m. That
  chain has levelled off.
- **Resuming with an empty replay buffer caused no dip** (`80k-penalty2-resumed`).
- **The last model can be much worse than the best one**, so runs keep
  `best_model.zip` from mid-training evals. Those evals have used 48 episodes
  since 2026-11-07; 24 episodes misjudged checkpoints by 15 to 20 points.

**Replay buffer**

- **50k against 15k: no clear difference (3 runs against 2).** All trained 80k
  more steps from the same 240k model, then scored on the same 200 fixed layouts.
  50k: 20%, 14% and 16% crashes, 1,066, 1,098 and 1,093 m, averaging 17% and
  1,086 m. 15k: 20% and 20%, 1,070 and 1,053 m, averaging 20% and 1,062 m. 50k
  is a little ahead, but by less than scoring noise. The original run's lead (14%
  against 24%) was mostly luck of its random traffic: on the fixed layouts it
  scored 20%. One 50k run stopped at about 305k of 320k and was scored from its
  `best_model.zip`. The earlier 15k run without a set seed, `320k-penalty2-lr25`
  (24% on random traffic), wasn't rescored.

**Training on hard cases**

- **Starting 30% of training episodes from layouts the model crashed on didn't
  help (one run).** 18% and 1,077 m against the matching 15k repeat's 20% and
  1,070 m, within noise. The hard layouts were the 171 of 1,000 training-only
  layouts (seeds 1,000,000 and up) the 240k model crashed on after step 4. It may
  be too weak a signal: most steps of a hard episode are ordinary driving, and
  exploration stays at 5% when continuing from 240k.

**DQN settings that didn't help**

- **Gamma 0.9 instead of 0.8: no clear change (one run).** 28% against 34% at 120k,
  within noise. Training on to 160k traded speed for safety (19%, 27.3 m/s).
- **Gamma 0.99 is unstable.** With target updates every 50 steps, mid-training
  evals swung between 0% and 100% crashes. Every 500 steps was steadier to 30k,
  then swung again by 60k. Its best models only crawled at 20 m/s. Dropped.
- **Exploring longer (epsilon over 30% of steps) was worse (one run):** 40%
  against 28%.
- **Slower settings from scratch (learning rate 1e-4, 50k buffer, target updates
  every 1,000) were worse at 40k:** 50% against 20%, with three changes at once.
- **Two decisions a second didn't react better (one run):** 34%, the same as one
  decision a second, with the 15k buffer holding half as much driving.
- **Scaling car distances to 100 m instead of 200 m** fixed the Q-values for a car
  close behind at 40k but not crashes (68% against 70%), and by 80k both matched.

**PPO**

- **PPO was safer but slower than DQN, and was dropped.** Its best,
  `ppo_40k-lr3e-4`, went 819 m with 8% crashes. Learning rate 1e-4 just crawled
  like always braking, 3e-4 did better, and 200k on the default reward reached
  825 m, about level with 20k of DQN.

**Training speed**

- **The simulator is about 95% of training time** (see below), so fewer network
  updates barely help. highway-fast-v0 trains about 7 times faster, but it's an
  easier task, so its results don't compare.
- **Fewer cars is the biggest speedup, then fewer physics frames** (see Which
  changes make highway-fast-v0 fast). 12 envs is close to the best on this
  8-core machine: 16 is 8 to 15% faster, 20 is slower.

**highway-fast-v0**

- **Training through a dip paid off (one chain).** From scratch on the starting
  recipe's reward and 2.5e-4: 36% crashes at 80k, 28% at 130k, 23% at 180k, a
  dip to 37% at 230k as it drove faster, then 16% and 1,040 m at 340k. 48-episode
  scores missed the dip (27%), so rank on 200-episode scores here too.
- **The physics frame rate doesn't matter (one model).** The 340k model, trained
  at 5 frames a second, scored 16% and 1,040 m at 5 and 18% and 1,051 m at 15 on
  the same 200 layouts. The agent decides once a second either way, and NPCs
  only consider lane changes once a second too.
- **The lighter traffic does (one model).** The same model on 4 lanes and 50
  cars crashed 44% (882 m) at 5 frames a second and 47% (856 m) at 15, against
  16% on its own road. So fast-env scores show which settings help in light
  traffic, not how a model would do on highway-v0. Its observation's y scale
  was fixed to the 3-lane ±12 m for this; with highway-env's default 4-lane
  scale it crashed 52%.

## Next experiments, ranked

Ranked by how much distance each could gain for its cost. Crashes cost about 95
of the farthest model's missing 102 m, so anything aimed at crashes comes first.
Training runs at about 32 steps a second, so 80k steps take about 45 minutes,
and a 200-episode score about 4 minutes.

1. **Done 2026-12-10: rescored on the fixed layouts.** The leaders tie within
   noise, and the 50k buffer is at most a small gain. See Fixed-layout scores
   under Ranking.
2. **Watch how the leading models crash (no training).** The original buffer50k
   model, `320k-penalty2-lr25-buffer50k-resumed`, crashed on 6 of the first 48
   layouts (11, 12, 13, 30, 36 and 46). Their videos are in its `videos/` folder,
   named like `layout-11_crashed_1.62.mp4`. Whether the crashes come from its own
   lane changes, cars cutting in, or closing too fast on a slower car decides
   what to try in 3.
3. **A change aimed at those crashes (about 45 minutes a seed).** Resume
   `240k-penalty2-lr25`'s `model.zip` for 80k steps with one change on 2 seeds,
   against the 15k and 50k repeats as the control (17% to 20% crashes on the
   fixed layouts). Candidates, depending on the
   videos: a lane change penalty, seeing more cars or farther ahead, or a bigger
   crash penalty.
4. **A reward that pays for distance (about 45 minutes a seed).** No right lane
   reward and a speed reward from 0 to 30 m/s, so each step's reward matches the
   metres covered. It also answers whether the right lane reward matters, which
   one seed left open. Resumed the same way as 3, on 2 seeds.
5. **Check the recipe isn't luck (about 2 hours a seed).** The best chain is one
   run. Rebuilding it from scratch to 240k on 2 more seeds shows whether about
   18% crashes is repeatable. Expensive, so do it once 1 to 4 have picked the
   settings to repeat.
6. **2 decisions a second with a 30k buffer (about 2 hours).** Agreed as
   `240k-default-2hz-buffer30k-seed2`, not yet run. Low priority: the 2 a second
   chain is behind (1,069 m against about 1,100 m on random traffic), and this only tests whether its
   buffer held it back.

## Ranking

### Fixed-layout scores

Scored on 2026-12-10 over the same 200 fixed layouts (seeds 0 to 199), so these
compare most fairly. All trained with no normalizing, -2 crash, learning rate
2.5e-4 unless noted, and all in `raw_crash2/penalty2_chain/`. Sorted by distance.

| Run | Buffer | Distance | Crash rate | Mean speed | Own reward |
|---|---|---|---|---|---|
| `20261109_102942_dqn_320k-penalty2-lr25-buffer50k-seed1-resumed` | 50k | 1098 m | 14% | 29.8 m/s | 17.10 / 20 |
| `20261109_120015_dqn_320k-penalty2-lr25-buffer50k-seed2-resumed` (stopped at about 305k) | 50k | 1093 m | 16% | 29.6 m/s | 16.90 / 20 |
| `20261107_161057_dqn_240k-penalty2-lr25-resumed` (the start for the rest) | 15k | 1083 m | 18% | 29.5 m/s | 16.56 / 20 |
| `20261108_111309_dqn_320k-penalty2-lr125-resumed` (learning rate 1.25e-4) | 15k | 1076 m | 15% | 29.6 m/s | 16.53 / 20 |
| `20261109_093833_dqn_320k-penalty2-lr25-buffer15k-seed1-resumed` | 15k | 1070 m | 20% | 29.6 m/s | 16.42 / 20 |
| `20261108_190824_dqn_320k-penalty2-lr25-buffer50k-resumed` | 50k | 1066 m | 20% | 29.7 m/s | 16.43 / 20 |
| `20261109_111445_dqn_320k-penalty2-lr25-buffer15k-seed2-resumed` | 15k | 1053 m | 20% | 29.7 m/s | 16.21 / 20 |
| `20261210_143039_dqn_320k-penalty2-lr25-hard30-seed1-resumed` (30% of episodes from hard layouts) | 15k | 1077 m | 18% | 29.5 m/s | 16.42 / 20 |

### highway-fast-v0, fixed layouts

The same 200 fixed layouts (seeds 0 to 199), on highway-fast-v0 with 40 s
episodes. One chain from scratch, DQN, no normalizing, -2 crash, learning rate
2.5e-4, 15k buffer, seed 1, in
`fast_raw_crash2/fast-penalty2-lr25-seed1_chain/`. `best_model.zip` unless noted.

| Run | Distance | Crash rate | Mean speed | Own reward |
|---|---|---|---|---|
| `20261210_173610_dqn_340k-fast-penalty2-lr25-seed1-resumed` | 1040 m | 16% | 28.9 m/s | 15.02 / 20 |
| same, `model.zip` | 1043 m | 20% | 28.9 m/s | 15.00 / 20 |
| `20261210_172107_dqn_180k-fast-penalty2-lr25-seed1-resumed` | 1002 m | 23% | 28.2 m/s | 13.76 / 20 |
| `20261210_171601_dqn_130k-fast-penalty2-lr25-seed1-resumed` | 968 m | 28% | 28.4 m/s | 13.29 / 20 |
| `20261210_172956_dqn_230k-fast-penalty2-lr25-seed1-resumed` | 959 m | 37% | 29.1 m/s | 13.42 / 20 |
| same, `model.zip` | 950 m | 40% | 29.2 m/s | 13.37 / 20 |
| `20261210_165801_dqn_80k-fast-penalty2-lr25-seed1` | 864 m | 36% | 27.0 m/s | 10.42 / 20 |

### All runs, random traffic

Sorted by distance per episode. Distance, speed and crash rate don't depend on
the reward, so they compare across every run. Own reward is the score on the
reward that run trained with, so those only compare between runs with the same
reward. It's shown out of the most that reward allows in an episode: 20 without
normalizing (0.5 a step for 40 steps), 16 without normalizing or the right lane
reward, 40 normalized, and 80 normalized at 2 decisions a second. All are `evaluate.py` over 200 episodes, on `best_model.zip`
(the smoke test has only `model.zip`).

Always `SLOWER` crawls at 20 m/s for about 800 m. The maximum is 1,200 m: 30 m/s
for 40 steps. Crash rates are accurate to about ±6 to ±7 points at the higher
rates, and two scores of the same model can differ by more than that. Each result
is one training run, with no repeat seeds.

| Run | Trained with | Distance | Crash rate | Mean speed | Own reward |
|---|---|---|---|---|---|
| `raw_crash2/penalty2_chain/20261108_190824_dqn_320k-penalty2-lr25-buffer50k-resumed` | No normalizing, -2 crash, learning rate 2.5e-4, 50,000 step buffer | 1107 m | 14% | 29.8 m/s | 17.19 / 20 |
| `raw_crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed` | No normalizing, -2 crash, learning rate 2.5e-4 | 1102 m | 14% | 29.5 m/s | 16.96 / 20 |
| `raw_crash2/penalty2_chain/20261108_111309_dqn_320k-penalty2-lr125-resumed` | No normalizing, -2 crash, learning rate 1.25e-4 | 1075 m | 18% | 29.5 m/s | 16.35 / 20 |
| `norm_crash1_2hz/default_2hz_chain/20261107_095805_dqn_320k-default-2hz-seed2-lr25-resumed` | Normalized, -1 crash, 2 decisions a second, gamma 0.9, learning rate 2.5e-4 | 1069 m | 24% | 29.7 m/s | 69.99 / 80 |
| `raw_crash2/penalty2_chain/20261105_170129_dqn_160k-penalty2-resumed` | No normalizing, -2 crash | 1057 m | 21% | 29.6 m/s | 15.84 / 20 |
| `raw_crash2/penalty2_chain/20261108_142659_dqn_320k-penalty2-lr25-resumed` | No normalizing, -2 crash, learning rate 2.5e-4 | 1056 m | 24% | 29.7 m/s | 16.14 / 20 |
| `norm_crash1/default_chain/20261106_130918_dqn_120k-default-resumed` | Normalized, -1 crash | 1053 m | 23% | 29.5 m/s | 33.95 / 40 |
| `raw_crash2/penalty2_chain/20261105_163251_dqn_120k-penalty2-resumed` | No normalizing, -2 crash | 1049 m | 22% | 29.3 m/s | 15.59 / 20 |
| `raw_crash2/off2_seeds_chain/20261108_154243_dqn_80k-off2-seed1-resumed` | No normalizing, -2 crash, 80k, seed 1 | 1041 m | 32% | 29.6 m/s | 15.40 / 20 |
| `raw_crash2_right0/off2_noright_chain/20261108_221622_dqn_120k-off2-noright-seed1-resumed` | No normalizing, -2 crash, no right lane reward, 120k, seed 1 | 1040 m | 30% | 29.8 m/s | 13.06 / 16 |
| `norm_crash1/default_chain/20261107_165432_dqn_200k-default-lr25-resumed` | Normalized, -1 crash, learning rate 2.5e-4 | 1017 m | 25% | 29.2 m/s | 33.42 / 40 |
| `norm_crash1_2hz/default_2hz_chain/20261106_215013_dqn_240k-default-2hz-seed2` | Normalized, -1 crash, 2 decisions a second, gamma 0.9 | 1009 m | 34% | 29.6 m/s | 65.17 / 80 |
| `raw_crash2/off2_seeds_chain/20261108_162851_dqn_80k-off2-seed2-resumed` | No normalizing, -2 crash, 80k, seed 2 | 1006 m | 34% | 29.6 m/s | 14.84 / 20 |
| `norm_crash1/default_gamma09_chain/20261106_155133_dqn_120k-default-gamma09-seed2` | Normalized, -1 crash, gamma 0.9 | 1001 m | 28% | 28.9 m/s | 32.54 / 40 |
| `raw_crash2/off2_seeds_chain/20261108_171729_dqn_80k-off2-seed3-resumed` | No normalizing, -2 crash, 80k, seed 3 | 995 m | 36% | 29.6 m/s | 14.37 / 20 |
| `raw_crash2/penalty2_chain/20261105_160009_dqn_80k-penalty2-resumed` | No normalizing, -2 crash | 992 m | 32% | 29.4 m/s | 14.62 / 20 |
| `norm_crash1/default_gamma09_chain/20261106_212422_dqn_160k-default-gamma09-seed2-resumed` | Normalized, -1 crash, gamma 0.9 | 986 m | 19% | 27.3 m/s | 32.79 / 40 |
| `raw_crash2/off2_seeds_chain/20261108_122129_dqn_40k-off2-seed1` | No normalizing, -2 crash, 40k, seed 1 | 979 m | 44% | 29.5 m/s | 13.99 / 20 |
| `norm_crash1/20261106_142353_dqn_120k-default-seed2` | Normalized, -1 crash | 977 m | 34% | 29.6 m/s | 31.76 / 40 |
| `norm_crash2_speed2/normalized_speed2_chain/20261105_215327_dqn_120k-normalized-speed2-resumed` | Normalized, -2 crash, 2 full speed | 972 m | 42% | 29.7 m/s | 31.83 / 40 |
| `norm_crash2_speed2/normalized_speed2_xrange100_chain/20261106_120112_dqn_80k-normalized-speed2-xrange100-resumed` | Normalized, -2 crash, 2 full speed, car distance scaled to 100 m | 972 m | 38% | 29.8 m/s | 31.75 / 40 |
| `norm_crash1/20261107_104023_dqn_120k-default-gamma09-explore03-seed2` | Normalized, -1 crash, gamma 0.9, epsilon decays over 30% of steps | 970 m | 40% | 29.7 m/s | 31.34 / 40 |
| `raw_crash2/off2_seeds_chain/20261108_134724_dqn_40k-off2-seed3` | No normalizing, -2 crash, 40k, seed 3 | 964 m | 39% | 29.3 m/s | 13.63 / 20 |
| `raw_crash2_right0/off2_noright_chain/20261108_214723_dqn_80k-off2-noright-seed1-resumed` | No normalizing, -2 crash, no right lane reward, 80k, seed 1 | 963 m | 39% | 29.8 m/s | 11.83 / 16 |
| `raw_crash2/off2_seeds_chain/20261108_224203_dqn_120k-off2-seed1-resumed` | No normalizing, -2 crash, 120k, seed 1 | 954 m | 44% | 29.6 m/s | 13.52 / 20 |
| `norm_crash2_speed2/normalized_speed2_chain/20261105_200605_dqn_80k-normalized-speed2-resumed` | Normalized, -2 crash, 2 full speed | 947 m | 42% | 29.6 m/s | 30.87 / 40 |
| `raw_crash2/penalty2_chain/20261104_210951_dqn_penalty2` | No normalizing, -2 crash | 921 m | 46% | 29.2 m/s | 12.84 / 20 |
| `raw_crash5/20261104_215246_dqn_penalty5` | No normalizing, -5 crash | 916 m | 40% | 27.9 m/s | 10.74 / 20 |
| `norm_crash2/norm2_seeds_chain/20261108_152042_dqn_80k-norm2-seed1-resumed` | Normalized, -2 crash, 80k, seed 1 | 904 m | 13% | 24.2 m/s | 33.53 / 40 |
| `norm_crash3_speed2/20261108_175722_dqn_40k-norm-speed2-crash3-seed1` | Normalized, -3 crash, 2 full speed, 40k, seed 1 | 902 m | 42% | 28.2 m/s | 29.22 / 40 |
| `raw_crash2_right0/off2_noright_chain/20261108_212609_dqn_40k-off2-noright-seed1` | No normalizing, -2 crash, no right lane reward, 40k, seed 1 | 892 m | 59% | 29.6 m/s | 10.38 / 16 |
| `norm_crash2/norm2_seeds_chain/20261108_160553_dqn_80k-norm2-seed2-resumed` | Normalized, -2 crash, 80k, seed 2 | 889 m | 22% | 25.3 m/s | 31.87 / 40 |
| `raw_crash2/off2_seeds_chain/20261108_130435_dqn_40k-off2-seed2` | No normalizing, -2 crash, 40k, seed 2 | 873 m | 52% | 28.9 m/s | 11.93 / 20 |
| `norm_crash1/default_chain/20261104_171828_dqn_40k` | Normalized, -1 crash | 864 m | 17% | 23.9 m/s | 29.59 / 40 |
| `norm_crash5_speed2/20261106_135856_dqn_40k-normalized-speed2-crash5` | Normalized, -5 crash, 2 full speed | 853 m | 18% | 23.4 m/s | 29.36 / 40 |
| `norm_crash2/norm2_seeds_chain/20261108_115946_dqn_40k-norm2-seed1` | Normalized, -2 crash, 40k, seed 1 | 849 m | 6% | 21.9 m/s | 32.89 / 40 |
| `norm_crash2/norm2_seeds_chain/20261108_132555_dqn_40k-norm2-seed3` | Normalized, -2 crash, 40k, seed 3 | 840 m | 8% | 22.2 m/s | 32.39 / 40 |
| `norm_crash2/normalized_penalty2_chain/20261105_172705_dqn_80k-normalized-penalty2-resumed` | Normalized, -2 crash | 839 m | 27% | 24.3 m/s | 30.60 / 40 |
| `norm_crash2/normalized_penalty2_chain/20261105_135955_dqn_40k-normalized-penalty2` | Normalized, -2 crash | 836 m | 17% | 23.0 m/s | 31.37 / 40 |
| `20261105_153008_dqn_20k-norm2-seed2` | Normalized, -2 crash | 832 m | 2% | 21.1 m/s | 32.78 / 40 |
| `norm_crash2/norm2_seeds_chain/20261108_124242_dqn_40k-norm2-seed2` | Normalized, -2 crash, 40k, seed 2 | 832 m | 20% | 23.5 m/s | 31.23 / 40 |
| `norm_crash1/20261105_133450_dqn_40k-default-reward-repeat` | Normalized, -1 crash | 830 m | 49% | 27.1 m/s | 27.08 / 40 |
| `norm_crash1/20261104_190015_ppo_200k` | Normalized, -1 crash | 825 m | 22% | 24.1 m/s | 28.26 / 40 |
| `norm_crash1/20261104_161334_dqn_20k` | Normalized, -1 crash | 824 m | 20% | 23.2 m/s | 28.31 / 40 |
| `raw_crash5/ppo_lr3e-4_chain/20261105_113120_ppo_40k-lr3e-4` | No normalizing, -5 crash | 819 m | 8% | 21.4 m/s | 4.55 / 20 |
| `20261105_144614_dqn_20k-norm1-seed2` | Normalized, -1 crash | 818 m | 6% | 21.4 m/s | 28.22 / 40 |
| `norm_crash1/default_gamma099_target500_chain/20261107_180111_dqn_30k-default-gamma099-target500-seed2` | Normalized, -1 crash, gamma 0.99, target update every 500 steps, 30k steps | 808 m | 1% | 20.2 m/s | 29.12 / 40 |
| `norm_crash3_speed2/20261108_183901_dqn_40k-norm-speed2-crash3-seed3` | Normalized, -3 crash, 2 full speed, 40k, seed 3 | 801 m | 64% | 29.0 m/s | 25.97 / 40 |
| `20261105_154440_dqn_20k-norm2-seed3` | Normalized, -2 crash | 800 m | 2% | 20.2 m/s | 32.78 / 40 |
| `norm_crash1/default_gamma099_target500_chain/20261107_202041_dqn_60k-default-gamma099-target500-seed2-resumed` | Normalized, -1 crash, gamma 0.99, target update every 500 steps, 60k steps | 800 m | 4% | 20.4 m/s | 28.92 / 40 |
| `20261105_102757_ppo_20k-lr1e-4` | No normalizing, -5 crash | 798 m | 2% | 20.1 m/s | 2.26 / 20 |
| **Always `SLOWER` (baseline, no model)** | Not trained | 795 m | 2% | 20.0 m/s | 27.85 / 40 normalized, -1; 1.96 / 20 no normalizing, -5 |
| `20261105_105138_ppo_20k-lr1e-4-default-reward` | Normalized, -1 crash | 794 m | 1% | 20.0 m/s | 27.79 / 40 |
| `norm_crash1/20261107_174508_dqn_30k-default-gamma099-seed2` | Normalized, -1 crash, gamma 0.99, 30k steps | 792 m | 3% | 20.1 m/s | 28.66 / 40 |
| `norm_crash2/norm2_seeds_chain/20261108_165537_dqn_80k-norm2-seed3-resumed` | Normalized, -2 crash, 80k, seed 3 | 789 m | 58% | 27.9 m/s | 26.46 / 40 |
| `norm_crash3_speed2/20261108_181823_dqn_40k-norm-speed2-crash3-seed2` | Normalized, -3 crash, 2 full speed, 40k, seed 2 | 789 m | 63% | 29.1 m/s | 25.54 / 40 |
| `20261105_111332_ppo_20k-lr3e-4` | No normalizing, -5 crash | 786 m | 8% | 20.8 m/s | 2.71 / 20 |
| `norm_crash2_speed2/normalized_speed2_xrange100_chain/20261106_112536_dqn_40k-normalized-speed2-xrange100` | Normalized, -2 crash, 2 full speed, car distance scaled to 100 m | 780 m | 68% | 28.7 m/s | 24.99 / 40 |
| `norm_crash2_speed2/normalized_speed2_chain/20261105_193556_dqn_40k-normalized-speed2` | Normalized, -2 crash, 2 full speed | 779 m | 70% | 29.5 m/s | 25.11 / 40 |
| `20261105_150125_dqn_20k-norm1-seed3` | Normalized, -1 crash | 770 m | 18% | 21.9 m/s | 26.65 / 40 |
| `20261104_180445_dqn_40k-slow-settings` | Normalized, -1 crash | 765 m | 40% | 24.0 m/s | 25.68 / 40 |
| `raw_crash5/ppo_lr3e-4_chain/20261105_121448_ppo_65k-lr3e-4-resumed` | No normalizing, -5 crash | 752 m | 30% | 22.3 m/s | 4.35 / 20 |
| `20261105_143119_dqn_20k-norm1-seed1` | Normalized, -1 crash | 739 m | 30% | 22.6 m/s | 25.40 / 40 |
| `norm_crash2_speed2_right0.5/20261106_124654_dqn_40k-normalized-speed2-right05` | Normalized, -2 crash, 2 full speed, 0.5 right lane | 709 m | 78% | 29.4 m/s | 22.05 / 40 |
| `20261105_151550_dqn_20k-norm2-seed1` | Normalized, -2 crash | 678 m | 43% | 22.2 m/s | 25.82 / 40 |
| `20261104_161212_dqn_smoke-test` | Normalized, -1 crash | 288 m | 100% | 28.5 m/s | 8.73 / 40 |


## Seed comparison

DQN for 20k steps on seeds 1, 2 and 3, scored over 200 episodes. Averages are of the
three runs. Own rewards aren't compared, since they're on different scales.

| Reward | Seed 1 | Seed 2 | Seed 3 | Mean distance | Mean crash rate | Mean speed |
|---|---|---|---|---|---|---|
| Normalized, -1 crash | 739 m, 30% | 818 m, 6% | 770 m, 18% | 776 m | 18% | 21.9 m/s |
| Normalized, -2 crash | 678 m, 43% | 832 m, 2% | 800 m, 2% | 770 m | 16% | 21.2 m/s |

No clear difference: the spread between seeds is far larger than the gap between the
rewards. Medians favor -2 (2% against 18% crashes), but seed 1 went the other way, at
43%. Seed 3 on -2 ran at 20.2 m/s, close to crawling. At 20k, none of these beat the
always `SLOWER` baseline on speed by much. Three seeds can't separate these two.

### Normalizing on or off, 40k

DQN for 40k steps on seeds 1, 2 and 3, both with a -2 crash, scored over 200
episodes. Mid-training evals were 48 episodes every 5,000 steps.

| Reward | Seed 1 | Seed 2 | Seed 3 | Mean distance | Mean crash rate | Mean speed |
|---|---|---|---|---|---|---|
| Normalized, -2 crash | 849 m, 6% | 832 m, 20% | 840 m, 8% | 840 m | 11% | 22.5 m/s |
| Not normalized, -2 crash | 979 m, 44% | 873 m, 52% | 964 m, 39% | 939 m | 45% | 29.2 m/s |

Not normalizing went farther on every seed, by 41 to 130 m, the first setting to
beat seed-to-seed spread. The two learn different things first: normalized runs
drive safely but slowly, close to always braking's 20 m/s, since surviving pays
about 0.7 a step; not normalized runs drive at nearly full speed and crash about
half the time. At 40k that trade favors speed. It may not hold with more training:
normalized chains later reached full speed too, and the best of each style ended
close, at 1,102 m not normalized against 1,069 m normalized.

Resumed to 80k with their replay buffers, same reward and seed:

| Reward | Seed 1 | Seed 2 | Seed 3 | Mean distance | Mean crash rate | Mean speed |
|---|---|---|---|---|---|---|
| Normalized, -2 crash | 904 m, 13% | 889 m, 22% | 789 m, 58% | 861 m | 31% | 25.8 m/s |
| Not normalized, -2 crash | 1,041 m, 32% | 1,006 m, 34% | 995 m, 36% | 1,014 m | 34% | 29.6 m/s |

Not normalizing again went farther on every seed, and the gap grew from 99 to 153 m.
Normalized runs sped up, from 22.5 to 25.8 m/s, but crashed more, from 11% to 31%,
so they gained only 21 m. Not normalized runs cut crashes from 45% to 34% at full
speed and gained 75 m, and their three seeds landed within 46 m of each other.

### Normalized with speed 2 and -3 crash, 40k

Same 40k setup and seeds, normalized with high_speed_reward 2 and collision_reward
-3, meant to sit between normalized -2 (too slow) and speed 2 with -2 (too reckless).

| Reward | Seed 1 | Seed 2 | Seed 3 | Mean distance | Mean crash rate | Mean speed |
|---|---|---|---|---|---|---|
| Normalized, 2 speed, -3 crash | 902 m, 42% | 789 m, 63% | 801 m, 64% | 831 m | 56% | 28.8 m/s |

Still too reckless: it drove at full speed but crashed more than half the time, and
lost to not normalized -2 on every seed (902 against 979, 789 against 873, 801
against 964 m). Its 831 m mean is about level with normalized -2's 840 m. A -3
crash wasn't enough to balance a speed reward of 2.

## Training speed

Measured on 2026-11-09 with 12 parallel copies, DQN settings from config.py, and
the not normalized -2 crash reward. Mid-training evals and checkpoints aren't
included, so real runs are slower: about 32 steps a second on highway-v0.

| Env | Simulation only | Training, 12 updates a round (current) | Training, 1 update a round |
|---|---|---|---|
| highway-v0 | 45 steps/s (3.8 per copy) | 43 steps/s | 45 steps/s |
| highway-fast-v0 | 452 steps/s (37.7 per copy) | 308 steps/s | 410 steps/s |

One network update on a batch of 32 takes 0.9 ms. On highway-v0 simulation is
about 95% of training time, so cutting updates barely helps, from 43 to 45 steps
a second. highway-fast-v0 trains about 7 times faster with the same settings, but
it's an easier task (3 lanes, 20 cars, 30 s episodes, 5 simulated frames a
second), so its results don't compare with highway-v0's.

### Number of envs

Measured on 2026-12-10 with nothing else running: simulation only, random
actions, the not normalized -2 crash reward, one math thread per process, a
minute at each count. The machine has 8 physical cores (16 logical). Steps a
second, all envs together:

| Envs | highway-v0 | highway-fast-v0 |
|---|---|---|
| 1 | 6.6 | 69 |
| 4 | 24.4 | 168 |
| 8 | 40.6 | 359 |
| 12 (current) | 45.9 | 431 |
| 16 | 49.6 | 494 |
| 20 | 44.2 | 448 |

Speed grows almost in step with envs up to the 8 physical cores, then flattens.
16 envs is the fastest for both, about 8 to 15% over 12; 20 is slower than 16.
Fewer than 12 envs is slower overall. In training, TensorBoard's `time/fps`
on highway-v0 runs about 30 to 33, all envs together, since it also counts
network updates, mid-training evals and checkpoints.

### Which changes make highway-fast-v0 fast

Measured on 2026-12-10 with 12 envs, simulation only, random actions, half a
minute each. Each row changes highway-v0's config, except the last two.

| Env | Steps a second | Against highway-v0 |
|---|---|---|
| highway-v0 | 45 | 1x |
| highway-v0, 5 physics frames a second | 108 | 2.4x |
| highway-v0, 3 lanes and 20 cars | 178 | 3.9x |
| highway-v0, all four of fast's config changes | 363 | 8.1x |
| highway-fast-v0 (also skips crash checks between NPCs) | 416 | 9.2x |
| highway-fast-v0 at 15 physics frames a second | 197 | 4.4x |

Fewer cars helps most, since every car checks the cars around it each frame.
fast's config changes are 5 physics frames a second, 3 lanes, 20 cars and a
starting spacing of 1.5 instead of 2; the crash-check skip is code, not config.
