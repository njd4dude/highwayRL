# Experiments

The goal is the farthest distance per 40 s episode on highway-fast-v0. The
maximum is 1,200 m: 30 m/s, the top speed, for all 40 steps.

New runs use highway-fast-v0 since 2026-12-10: 3 lanes, 20 cars and 5 physics
frames a second, with episodes kept at 40 s instead of its default 30. It trains
about 9 times faster than highway-v0 (see Training speed). Its scores don't
compare with highway-v0's, since its traffic is much lighter. Everything learned
on highway-v0 is in [EXPERIMENTS_highway_v0.md](EXPERIMENTS_highway_v0.md),
which is frozen.

This file is the summary: what we've learned, what's still open, and every run
ranked. For the goal's status at a glance, see
[goals/max_distance.md](goals/max_distance.md). The full entry for each run (hypothesis, change, result, conclusion) is
in [RUN_LOG.md](RUN_LOG.md), where `rl/train.py` adds new runs.

## Best model

`fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-eps10-speeds10-15-20-25-30-crash5/20261223_140251_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1`:
1,126 m, 5% crashes, 29.2 m/s on the 1,000 unseen layouts, with
`best_model.zip` (its `model.zip`: 1,113 m, 7%); first 200: 4%, 1,129 m. It
decides 2 times a second with target speeds 10 to 30 m/s: the 2 a second model
from scratch, one round of pre-crash starts (to 960k), 160k steps at speeds 10
to 30 on round 1's crashes at those speeds, then 160k on 113 of its own fresh
crashes. 10% exploration, -5 crash. One run.

The previous best, round 1 at 2 a second
(`fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-eps10-crash5/20261222_195051_dqn_960k-fast-penalty5-lr25-2hz-precrash30-eps10-seed1`),
scored 1,103 m and 11% (`model.zip` 1,081 m, 14%), about 35 m ahead of the
best 1 a second models below, from speed, not fewer crashes.

The best at 1 decision a second is
`fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-740k-combined-eps10-crash5/20261214_165248_dqn_900k-fast-penalty5-lr25-precrashcomb2-30-eps10-seed1-resumed`:
1,067 m, 11% crashes, 28.5 m/s with `best_model.zip` (its `model.zip`: 1,035 m,
20%). It's the 500k model after three rounds of pre-crash starts, 10%
exploration and a -5 crash reward.

It leads the 1 a second models only by luck: on the same 1,000 layouts the model after one round
(580k, 10% exploration, `model.zip`) scored 1,064 m and 10%, and the previous
best (740k, 10% exploration, `best_model.zip`) 1,059 m and 11%. What pre-crash
starts reliably did is cut crashes, from 17% to 10 to 11%; distance has stayed
within about 15 m of the 500k model's 1,051 m. One seed each; see
[PRECRASH_STARTS.md](PRECRASH_STARTS.md).

## Starting recipe

The settings to build new experiments on, and how sure each one is. Most come
from highway-v0 and haven't been retested here.

| Setting | Value | How sure |
|---|---|---|
| Algorithm | DQN, two layers of 256 | From highway-v0: PPO was safer but much slower |
| Reward | No normalizing, -5 crash from the pre-crash runs on (-2 to 500k), defaults otherwise (0.4 speed, 0.1 right lane) | Not normalizing from highway-v0, shown there on 3 seeds. -5 came in by accident with pre-crash starts; going back to -2 from it raised crashes (two confounded runs) |
| Gamma | 0.8 | 0.9 was no better on highway-v0 and 0.99 unstable there. Here 0.9 looked worse, but that run also lowered the crash reward from -5 to -2 |
| Learning rate | 2.5e-4 throughout | One chain here; highway-v0's best used 5e-4 to 160k, then 2.5e-4 |
| Replay buffer | 15k | Untested here; 50k was slightly ahead on highway-v0, within noise |
| Decisions a second | 1 | From highway-v0: 2 was no better (one run) |
| Training | About 500k steps, resuming from `model.zip` with its replay buffer | One chain; it dipped at 230k, then levelled off from 340k |
| Then pre-crash starts | 30% of episodes from 5 decisions before the model's own crashes, one round | Probably help, not proven: one seed, with -5 crash. On 1,000 unseen layouts, crashes averaged 12.5% with them against 18% for the control without (each over `model.zip` and `best_model.zip`), within checkpoint noise, and distance didn't clearly improve. Two more rounds of fresh starts didn't improve on the first (1,000 unseen layouts) |
| Exploration with pre-crash starts | 10% | Chosen, not proven (2026-12-14): one seed each, 10% and 20% both about 11 to 12% crashes against 17% at 5%; 10% had the best distance. Not checked on more seeds, for time |
| Scoring | Checkpoint curves on the 200 fixed layouts; final comparisons on 1,000 unseen layouts (seeds 2,000,000 up) | 200 layouts ranked a lucky checkpoint first (2026-12-14) |

To start from the best point rather than from scratch, resume
`fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/20261214_185539_dqn_740k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed/model.zip`
(11% crashes, 1,068 m on the 1,000 unseen layouts, -5 crash, 10% exploration,
with its replay buffer): one round of pre-crash starts with a falling learning
rate, so its last step is as good as its best. A run resumed from it carries on
at its final learning rate, 2.5e-5, unless given another.
A resumed run keeps its parent's reward. To try something else from before
pre-crash training, resume the 500k `model.zip` (16%, 1,065 m, -2 crash) in
`base/20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed`.

## Reading scores

- **Distance, speed and crash rate compare across runs on the same env.**
  Reward doesn't: it depends on the reward settings each run trained with.
  Nothing compares with highway-v0's scores.
- **Scoring noise:** over 200 episodes a crash rate is good to about ±6 to ±7
  points, so gaps under about 10 points can be luck. 48-episode scores are off
  by 10 to 17 points either way: here the 80k run's said 48% (36% on 200) and
  the 230k run's said 27% (37%).
- **Final comparisons use 1,000 unseen layouts** (seeds 2,000,000 to
  2,000,999, about 1.5 minutes a model), where a crash rate is good to about
  ±2 points. Since 2026-12-14, checkpoint curves still use the 200 fixed
  layouts, which show trends, but a single 200-layout score can't rank models
  this close: round 3's chosen checkpoint scored 4% there and 11% on the 1,000,
  and checkpoints 20k steps apart differed by 10 points.
- **Training luck is bigger still:** on highway-v0, identical settings gave 17%
  and 49% crashes. One run per setting can't show a difference; compare over 3
  seeds.
- **Fixed layouts:** `rl/evaluate.py` replays the same starting traffic (seeds 0 to
  199 for 200 episodes), so models are compared on the same roads.

## Findings

Each one says how sure it is. "Shown" means it held across seeds or beyond
scoring noise; "one run" means a single run each, so it could be luck.

**highway-fast-v0**

- **Training through a dip paid off (one chain).** From scratch on the starting
  recipe's reward and 2.5e-4: 36% crashes at 80k, 28% at 130k, 23% at 180k, a
  dip to 37% at 230k as it drove faster, then 16% and 1,040 m at 340k.
- **Training on to 500k didn't improve on 340k (one chain).** model.zip scored
  16% and 1,065 m, level with 340k; best_model.zip fell to 28% and 993 m.
- **Training from pre-crash starts with a -5 crash reward cut crashes, but not
  distance (one seed).** Resuming 500k with 30% of episodes starting 5
  decisions before its own crashes, and the crash reward raised from -2 to -5
  by mistake (see the correction under Best model): at 580k best_model.zip crashed from 38% of 37 held-out pre-crash
  starts (was 100%), and scored 12% and 1,080 m on the 200 layouts. At 5%
  exploration that didn't last: by 740k the checkpoints were back to 15 to 20%.
- **More exploration with pre-crash starts lowered crashes (one seed each, all
  at -5 crash, so this comparison is fair).**
  Checkpoints from 540k to 740k averaged about 17% crashes at 5% exploration,
  12% at 10% and 11% at 20%. Distance stayed between 1,035 and 1,085 m, near the
  500k start's 1,065 m: fewer crashes, slightly slower driving. All three levelled
  off by about 580k. See `PRECRASH_STARTS.md`.
- **Pre-crash starts may have done part of the work (one run each).** 10% exploration
  and -5 crash without pre-crash starts, from the same 500k model: 15 to 17%
  crashes and 1,022 to 1,035 m at 540k to 580k (best_model.zip 12%, 1,065 m),
  no better than the 500k start, against 9 to 12% and 1,049 to 1,071 m with
  them. From the 500k model's 37 held-out pre-crash starts, 49 to 62% crashed
  without, 35 to 43% with. But on the 1,000 unseen layouts (scored
  2026-12-22) the gap is within checkpoint noise: without, `best_model.zip`
  13% and 1,051 m and `model.zip` 23% and 1,004 m; with, `model.zip` 10% and
  1,064 m and `best_model.zip` 15% and 1,036 m. Averaged over both models,
  18% against 12.5%, but a run's two models differ by 5 to 10 points, so
  this needs more seeds to call.
- **A higher speed reward traded a little safety for speed, within noise
  (one run and a control).** 0.6 at full speed instead of 0.4, from the falling
  learning rate model to 900k: 14% and 1,072 m at 29.1 m/s (`model.zip`: 15%,
  1,057 m) on the 1,000 unseen layouts, against 13% and 1,065 m at 28.7 m/s
  for the same training at 0.4 (`model.zip`: 14%, 1,049 m). The control was no
  better than the model it resumed from, so the extra steps didn't help.
  At 1.0 it drove no faster (29.1 m/s) and crashed more: 15 to 16% and 1,052
  to 1,063 m. So the reward's balance isn't what holds distance back.
- **A falling learning rate made the last step dependable, not better (one
  run).** From the 580k 10% exploration model to 740k on the same starts, with
  the rate falling from 2.5e-4 to 2.5e-5: `model.zip` 11% and 1,068 m on the
  1,000 unseen layouts, against 16% and 1,041 m at a constant rate, whose
  `best_model.zip` scored 11% and 1,059 m. No run has beaten about 10 to 11%
  and 1,065 m there.
- **Repeating pre-crash rounds didn't add to the first (one run each).** Each
  round collects the latest model's crashes on new layouts, keeps the earlier
  training starts it still fails, and trains 160k steps on them. On the same
  1,000 unseen layouts: the 500k model 17% and 1,051 m; after round 1 (580k)
  10% and 1,064 m; after round 2 (740k) 14% and 1,056 m; after round 3 (900k,
  639 starts) 11% and 1,067 m with `best_model.zip`, 20% and 1,035 m with
  `model.zip`. Round 1 cut crashes beyond noise; rounds 2 and 3 didn't improve
  on it, and distance moved about 15 m throughout.
  Rounds 2 and 3 kept only the earlier starts the model still failed, and it
  then crashed on 24 to 31% of the dropped ones it had handled. Keeping all
  996 starts in round 3 cut that to 16 to 20%, but scored no better on the
  1,000 layouts (12%, 1,064 m): fixed starts trade for new crashes elsewhere.
- **More, fresher pre-crash starts helped a little, within noise (one run).**
  410 starts (370 from the 580k model's own crashes on 4,000 new layouts, plus
  40 old ones it still failed) against the 500k model's 148, from 580k to 740k:
  checkpoints averaged about 11% and 1,076 m against 13% and 1,055 m. Its 620k
  checkpoint scored 6% and 1,103 m, the best single score so far. No clear
  difference on 130 held-out starts (35 to 37% crashed against 28 to 39%).
  On 1,000 unseen layouts it was worse than the model it resumed from: 14%
  against 10% (see above).
- **The right lane reward made little difference to distance (one run,
  confounded).** This run also lowered the crash reward from -5 to -2. Without
  the lane reward, from the 580k 10% exploration model: 16% and 1,055 m at 660k, a dip while it
  relearned its values, then 14 to 16% and 1,042 to 1,080 m by 700k to 760k,
  averaging 15% and 1,059 m against 13% and 1,060 m for the lane-reward run at
  the same steps. It moved out of the right lane (27 to 33% of decisions there,
  against 47%) but drove no farther. Between 20 and 30 m/s the speed reward
  already pays per metre, so the reward isn't what limits distance; crashes are.
- **Gamma 0.9 looked worse than 0.8 (one run, confounded).** This run also
  lowered the crash reward from -5 to -2, which may explain the extra crashes.
  From the 580k 10% exploration model to 740k: checkpoints averaged about 18% crashes and 1,050 m, against
  about 13% and 1,055 m at gamma 0.8 over the same steps. Crashes fell from 22%
  to 16% as it relearned, but never reached 0.8's.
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
- **A planner that sees the future drove 1,167 m with no crashes (100
  layouts).** `stack/lookahead.py` copies the simulator before each decision, tries
  every 3-move sequence (each checked 2 more decisions by holding the lane or
  braking), and drives the first move of the farthest one that doesn't crash.
  On the first 100 unseen layouts (seeds 2,000,000 to 2,000,099): 0% crashes,
  29.2 m/s, 1,167 m. The best model (round 1, 580k, `model.zip`) scored 7% and
  1,094 m at 28.5 m/s on the same 100, easier than the full 1,000 for it (10%,
  1,064 m). The top model on the 1,000 (round 3, 900k, `best_model.zip`) scored
  12% and 1,073 m at 28.6 m/s on these 100 (2026-12-22), so the 580k model was
  the more favourable comparison. Of the 73 m gap, 48 m came from its 7 crashes and 25 m from
  slower driving in episodes it finished (1,141 m against 1,167 m). The
  planner is only a floor for the best possible distance: the model went
  farther on 11 of the 100 layouts, so a deeper search would do better.
- **Planning on a simple guess of the future beat the best model (100
  layouts).** `stack/lookahead.py --predict constant-velocity` (removed 2026-12-24; in git history up to 29f4422) plans the same way, but in
  copies where every other car keeps its current speed and heading, so it
  doesn't know the future. On the same 100 unseen layouts: 6% crashes and
  1,104 m at 29.2 m/s, against 0% and 1,167 m with perfect foresight and 7% and
  1,094 m for the best model. All 6 crashes came in the first 10 decisions
  (at 2, 3, 3, 3, 6 and 10), and its finished episodes averaged 1,167 m, the
  same as perfect foresight. It and the model crashed on different layouts:
  only 2 (layouts 0 and 13) of its 6 and the model's 7 were the same.
- **On 200 layouts the planners held their lead (2026-12-22).** On the first
  200 unseen layouts (seeds 2,000,000 to 2,000,199): perfect prediction 0.5% (1
  crash, at decision 12 on layout 2,000,199) and 1,162 m, constant-velocity
  prediction 5.5% (11 crashes) and 1,112 m, both at 29.1 m/s. The RL models on the
  same 200: round 3's 900k `best_model.zip` 12% and 1,077 m, round 1's 580k
  `model.zip` 10% and 1,076 m. 9 of the 11 constant-velocity crashes came in the
  first 10 decisions (at 2, 2, 2, 3, 3, 3, 3, 6 and 10), the others at 12 and 35.
  All drivers here use the default 5 moves, target speeds 20, 25 and 30 m/s and
  1 decision a second.
- **The perfect planner's one crash came from a 1-centimetre tie, 5 seconds
  earlier.** On layout 2,000,199 it crashed at decision 12. At decision 7 two
  moves looked safe within its 5-second window: LANE_LEFT scored 116.415 m and
  SLOWER 116.404 m, so it changed lanes. A full search from there (every move to
  decision 15) found LANE_LEFT crashes whatever follows, while SLOWER escapes;
  after the lane change every move crashed. Speeding up at decision 6 (FASTER
  126 m against SLOWER 121 m) had left SLOWER as the only escape at decision 7.
  Driving it by keyboard (`rl/correct_crashes.py`) confirmed both: braking at
  decision 6, or copying the planner through decision 6 and braking at decision
  7, got through to decision 15. So it's the search, not prediction, that failed:
  a 5-second window can't see the consequence, and nothing makes it prefer the
  move that keeps room when scores tie. A safety margin (roadmap step 5) or an
  estimate of where each plan ends up (step 7) would address it.
  Why the window missed it: after the lane change the car was behind one doing
  19.4 to 19.7 m/s, and ours can't go below 20 m/s (the lowest target speed). The
  gap shrank 12.9, 4.9, 1.4, 0.6 then 0.3 m after decisions 7 to 11, the last
  second the window checks, and hit 0 at decision 12. So the plan ended its
  window 30 cm behind a slower car and still counted as safe: the planner only
  asks whether a plan crashes, not how close it comes. A longer window only moves
  the edge; a penalty for ending close behind a slower car works at any length.
  With target speeds 0 to 30 (`--target-speeds`) both planners got through this
  layout, but neither went below 20 m/s: they took a different route, since the
  extra speeds changed their near-tie scores. That shows how fragile its choices
  are, not that lower speeds help.
- **Letting the car slow below 20 m/s didn't cut crashes (one run).**
  highway-env's car only steps between target speeds 20, 25 and 30 m/s by
  default, so it can't slow for traffic below 20. `--target-speeds 0 5 10 15
  20 25 30`, from scratch to 500k on the base chain's settings: `best_model.zip`
  16% and 1,044 m on the 1,000 unseen layouts, `model.zip` 37% and 930 m,
  against the base chain's 500k `model.zip` at 17% and 1,051 m. It used the
  lower speeds (below 20 m/s in 33 of the first 100 layouts) but crashed as
  often.
- **Network size isn't what holds the model back: 256-256 did better than
  both smaller and bigger (one run each).** From scratch to 500k on the base
  chain's settings: 64-64 (about 6,100 weights) scored 23% and 939 m on the
  1,000 unseen layouts with `best_model.zip` (`model.zip` 33%, 934 m); 3 layers of
  512 (about 540,000 weights) 28% and 988 m at 29.1 m/s (`model.zip` 33%, 971 m);
  against 16 to 17% and 1,044 to 1,069 m for 256-256 runs. The bigger network
  drove a little faster but crashed much more. It might need its own learning
  rate or more steps, so this doesn't show bigger is worse, only that capacity
  isn't the missing piece. It also trained at 116 steps a second on the CPU,
  against about 275 for 64-64.
- **The top model's crashes aren't from not seeing the car (judged by video).**
  The 12 crashes of round 3's 900k `best_model.zip` on the first 100 unseen
  layouts were filmed with the panel of what it saw (2026-12-22). In nearly all,
  the car it hit was among its 4 observed cars beforehand, so letting it see more
  cars was dropped. Layout 2,000,063, traced decision by decision: it saw the car
  it hit from about 50 m away, sped to 30 m/s into slowing traffic, moved into the
  leftmost lane behind a car down to 15 m/s, then chose LEFT there (a move that
  does nothing) instead of braking. One decision before the crash every move
  scored negative. So the crashes are judgment, not perception: it doesn't take a
  slowing car ahead seriously until it's too late.
- **Two decisions a second was about level with one (one run).** From
  scratch to the same 500,000 s of driving, with everything counted in steps
  doubled (1M steps, 30k buffer, target updates every 100) and gamma 0.894:
  `best_model.zip` 16% and 1,069 m at 29.4 m/s on the 1,000 unseen layouts,
  `model.zip` 24% and 1,032 m, against the base chain's 500k `model.zip` at 17%
  and 1,051 m at 29.0 m/s. A little faster, same crashes, within noise.
  Training on to 2M steps (1,000,000 s of driving) didn't help: `best_model.zip`
  18% and 1,074 m at 29.5 m/s, `model.zip` 24% and 1,031 m. The physics also ran
  6 frames a second instead of 5 so each half-second decision gets exactly 3, so
  this comparison changes the physics a little too.
- **Pre-crash starts at 2 decisions a second gave the farthest RL model (one
  run).** One round as at 1 a second: 154 training starts 5 s (10 decisions)
  before the 2 a second model's crashes on layouts 1,000,000 to 1,000,999, 30% of
  episodes, 10% exploration, -5 crash, 160k steps (80,000 s) from its
  `best_model.zip`. On the 1,000 unseen layouts `best_model.zip` 11% and 1,103 m
  at 29.3 m/s, `model.zip` 14% and 1,081 m; first 200: 9% and 1,113 m. Crashes
  fell from 16% as they did at 1 a second, to the same level; distance beat the 1
  a second models by about 35 m because it holds 29.3 m/s against 28.5. 32% of 38
  held-out starts crashed, against 43% (`best_model.zip`) for round 1 at 1 a second.
  A control the same in all but the pre-crash starts (-5 crash, 10% exploration,
  160k steps from the same model) got worse instead: `best_model.zip` 21% and
  1,044 m, `model.zip` 24% and 1,038 m, and 55% of the held-out starts crashed.
  So at 2 a second the pre-crash starts did the work, not the crash reward,
  exploration or the extra steps. This is the clearest evidence for pre-crash
  starts so far; the 1 a second control's gap was within noise.
- **A second round at 2 decisions a second made it worse (one run).** Round 1's
  154 training starts kept, plus 442 from round 1's own crashes on 4,000 layouts
  (seeds 1,001,000 up), 596 in all; 320k steps (160,000 s) on round 1's
  `model.zip` with its replay buffer, otherwise the same. On the 1,000 unseen
  layouts `best_model.zip` 17% and 1,073 m, `model.zip` 16% and 1,068 m, against
  round 1's 11% and 1,103 m. 24% of 148 held-out starts crashed. As at 1 a second,
  later rounds didn't add to the first. Each start was drawn only about 3.5 times
  (7 in round 1), which may be part of why.
- **Gamma 0.9 a second instead of 0.8 didn't help (one run).** Continuing round
  1's `model.zip` with its buffer on the same 154 starts for 160k steps at gamma
  0.949 a decision: `best_model.zip` 16% and 1,083 m, `model.zip` 12% and 1,101 m
  on the 1,000 unseen layouts, level with round 1 (11% and 1,103 m, `model.zip`
  14% and 1,081 m). Its checkpoints varied less. 160k steps more (to 1.28M)
  changed nothing: `best_model.zip` 16% and 1,087 m, `model.zip` 12% and
  1,100 m. So it wasn't still adjusting; the longer horizon just didn't help.
  A from-scratch run at gamma 0.9 is the one test left.
- **50% of episodes from pre-crash starts was no better than 30% (one run).**
  Round 1 again from the same 800k model, with only the share changed: 0% 21%
  and 1,044 m, 30% 11% and 1,103 m (`model.zip` 14%, 1,081 m), 50% 15% and
  1,077 m (`model.zip` 14%, 1,078 m), all `best_model.zip` on the 1,000 unseen
  layouts. At 50% each start was drawn about 12 times and held-out starts
  crashed least (21% against 29 to 32%), but overall driving didn't improve.
  Practising pre-crash moments more makes the model better at those, not at
  traffic in general.
- **Target speeds down to 10 m/s were level with 20 to 30 (one run).** Round 1's
  `model.zip` continued 160k steps with target speeds 10, 15, 20, 25, 30, on 110
  pre-crash starts from its own crashes at those speeds (layouts 1,005,000 up):
  `best_model.zip` 10% and 1,110 m, `model.zip` 16% and 1,070 m, against round
  1's 11% and 1,103 m (14%, 1,081 m). It did learn to go below 20 m/s, in 16 of
  the first 100 unseen episodes (about 1% of decisions). The extra speeds didn't
  cost distance, but didn't clearly cut crashes either. Round 1 itself, driven
  with speeds 10 to 30 and no retraining, scored the same: `best_model.zip` 10%
  and 1,103 m, `model.zip` 14% and 1,085 m. So the fine-tune added nothing
  overall; it got better only at its practised starts (7 of 28 held out crashed,
  against all 28 for round 1). A from-scratch run with them is untested at 2 a
  second.
- **Another practice round on the speeds 10 to 30 model's own crashes gave the
  best RL model (one run).** 160k steps from its `model.zip` with 30% of episodes
  from 113 of its own crashes (layouts 1,006,000 up): `best_model.zip` 5% and
  1,126 m at 29.2 m/s, `model.zip` 7% and 1,113 m, on the 1,000 unseen layouts;
  first 200 4% and 1,129 m. Both models are far below any earlier run (10 to 16%),
  so it isn't a lucky pick. Round 2 at speeds 20 to 30 made things worse, so why
  this round worked is open: it used only fresh crashes (113, not 596 old and new)
  and 160k steps (not 320k), and came after the model learned the lower speeds.
  Another 160k on the same 113 starts undid it: `best_model.zip` 15% and 1,078 m,
  `model.zip` 31% and 991 m. So stop each round at about 160k; practising the
  same starts longer makes the model worse, as at 1 a second.
- **The lower speeds, not the fresh-crash rounds, made the 5% model (one run
  each; overturned by the seed repeat below).** The same two rounds after round 1 at speeds 20 to 30 (160k on 99 of
  round 1's own crashes, then 160k on 96 of that model's own crashes on the same
  layouts, 1,006,000 up): first round `best_model.zip` 14% and 1,094 m
  (`model.zip` 12%, 1,101 m), second round 14% and 1,082 m (19%, 1,062 m),
  against 10% then 5% and 1,126 m at speeds 10 to 30. The first round was level
  at either speed range; the second helped only once braking below 20 m/s was
  possible and the model had learned the move. One seed each, and training swings
  a lot (8 to 23% between test drives), so a repeat would firm this up.
- **A further round on the 5% model's own crashes made it worse (one run).** 160k
  steps on 118 of its own crashes (2,000 layouts from 1,007,000; it crashed on 7%
  of them): `best_model.zip` 14% and 1,092 m, `model.zip` 11% and 1,111 m. Both
  runs continued from the 5% model (this one and 160k more on its old starts) came
  out worse, so it looks like a high point of swinging training, not a level to
  build on. A seed repeat of its round, or a falling learning rate to settle a
  round at its best, are the open tests.
- **The 5% round was luck: with seed 2 it scored 15% and 1,086 m** (`model.zip`
  19%, 1,061 m), the same as the speeds 20 to 30 version (14%). So neither the
  lower speeds nor the later practice rounds are shown to help; round 1 at 2
  decisions a second (11%, 1,103 m) is the level they all hover around, and the
  5% model is one lucky draw from swinging training. It is still the best model
  file there is. Settling training (a falling learning rate, a larger test to pick
  the snapshot) matters more than another round.
- **A falling learning rate settles the round, at round 1's level (2 seeds).**
  The same round with the rate falling from 2.5e-4 to 2.5e-5: seed 1
  `best_model.zip` 12% and 1,097 m (`model.zip` 13%, 1,096 m), seed 2 10% and
  1,110 m (9%, 1,112 m), against 5% and 15% at a constant rate. The seeds land 3
  points apart instead of 10, and the last step is as good as the best snapshot,
  as at 1 a second. But about 10 to 12% and 1,100 m is where round 1 already was:
  the round itself doesn't add much. Use a falling rate for rounds from now on.
- **Keyboard corrections made it worse than the same training without them (one
  run).** The run above, plus DQfD's margin loss on 1,796 decisions from 104 of
  those 113 crashes, driven by hand at speeds 10 to 30 (4 per batch, margin
  0.8): `best_model.zip` 9% and 1,094 m at 28.7 m/s, `model.zip` 11% and 1,098 m.
  It learned the moves (agreement with them rose from 62% to 94 to 98%), but its
  test drives worsened through training (9% to 20% crashes) while the control's
  didn't, and it drove slower. Each correction was drawn about 350 times, so it
  may have memorised them at the cost of normal driving. Fewer draws (a smaller
  margin weight or batch share) are untested. Checked against the model they
  trained (replaying each crash from its layout and moves): 903 of the 1,796
  moves (50%) changed what the car did compared with the model's own choice, and
  another 474 differed only in name (FASTER at top speed and the like). The
  commonest real differences were the model changing lane right or speeding up
  where the correction held its lane and speed, so the corrections taught a
  general driving style more than crash escapes. The model's score gap between
  its move and the correction's was small (median 0.18), against the 0.8 margin
  the loss demanded. See [KEYBOARD_CORRECTIONS.md](KEYBOARD_CORRECTIONS.md).

**Carried over from highway-v0, not yet retested here**

- Not normalizing goes farther than normalizing early on (3 seeds).
- Halving the learning rate after a plateau helped (one chain, mixed with extra
  steps).
- 50k against 15k buffer: no clear difference.
- Starting 30% of episodes from crashed layouts didn't help (one run).
- Gamma 0.9 was no better, 0.99 unstable, and longer exploration was worse.
- The last model can be much worse than the best one, so runs keep
  `best_model.zip`.

**Training speed**

- **The simulator is most of training time,** so fewer network updates barely
  help (about 95% on highway-v0).
- **Fewer cars is the biggest speedup, then fewer physics frames** (see Which
  changes make highway-fast-v0 fast). 12 envs is close to the best on this
  8-core machine: 16 is 8 to 15% faster, 20 is slower.

## Next experiments, ranked

Ranked by what each could gain for its cost. Training runs at about 250 steps a
second, so 80k steps take about 5 minutes, and a 200-episode score about a
minute.

1. **Speed.** Crashes are down to about 10%, but the model drives at about
   28.5 m/s against a 30 m/s maximum, which costs about as much distance as
   crashing does. Raise the speed reward, or pay for distance directly, from
   the round 1 model.
2. **Pre-crash starts at -2 crash.** Exploration and -5 alone didn't cut
   crashes, but pre-crash starts have only been tried at -5. Resume the 500k
   `model.zip` with pre-crash starts and 10% exploration at -2 to see whether
   -5 is needed alongside them.
3. **Randomise the lead.** Start 3 to 10 decisions before each crash, not
   always 5. The early crashes (in the first 5 decisions) are the ones the
   model still fails most: 18 of 29 it trained on.
4. **Explore more only near crashes.** 20% for the first 5 decisions after a
   pre-crash start takes over, 5% everywhere else. Needs a small DQN subclass
   that sets exploration per env. Shows whether the gain from 10% exploration
   comes from exploring near crashes or everywhere.
5. **Heavier traffic at 5 physics frames a second.** 4 lanes and 50 cars, about
   2.4 times faster than highway-v0 instead of 9, if results need to carry over
   to highway-v0's traffic.

## Ranking

### Unseen-layout scores

The same 1,000 layouts (seeds 2,000,000 to 2,000,999), 40 s episodes, scored
2026-12-14. A crash rate here is good to about ±2 points.

| Model | Distance | Crash rate | Mean speed |
|---|---|---|---|
| Round 3, 900k (`precrash30-740k-combined-eps10-crash5/20261214_165248_…`), `best_model.zip` | 1067 m | 11% | 28.5 m/s |
| Falling learning rate, 740k (`precrash30-500k-lrto2.5-eps10-crash5/20261214_185539_…`), `model.zip` | 1068 m | 11% | 28.6 m/s |
| Round 1, 580k 10% exploration (`20261211_164314_…`), `model.zip` | 1064 m | 10% | 28.5 m/s |
| Round 1 continued, 740k 10% exploration (`20261211_183530_…`), `best_model.zip` | 1059 m | 11% | 28.5 m/s |
| Round 2, 740k combined (`20261214_152649_…`), `model.zip` | 1056 m | 14% | 28.7 m/s |
| Falling learning rate, 740k, `best_model.zip` | 1051 m | 12% | 28.6 m/s |
| 500k, before pre-crash starts (`base/20261210_183135_…`), `model.zip` | 1051 m | 17% | 29.0 m/s |
| No pre-crash starts (control), 580k 10% exploration -5 crash (`eps10-crash5/20261214_154355_…`), `best_model.zip` | 1051 m | 13% | 28.6 m/s |
| Round 1 continued, 740k 10% exploration, `model.zip` | 1041 m | 16% | 28.7 m/s |
| Round 1, 580k 10% exploration, `best_model.zip` | 1036 m | 15% | 28.6 m/s |
| Round 3, 900k, `model.zip` | 1035 m | 20% | 29.1 m/s |
| No pre-crash starts (control), 580k, `model.zip` | 1004 m | 23% | 28.7 m/s |

### Fixed-layout scores

The same 200 fixed layouts (seeds 0 to 199), with 40 s episodes. One chain from
scratch, DQN, no normalizing, -2 crash, learning rate 2.5e-4, 15k buffer, seed
1, in `fast_highway/crash2/fast-penalty2-lr25-seed1_chain/`, grouped there into a
folder per settings. The pre-crash runs at 5, 10 and 20% exploration (580k and
740k) trained with a -5 crash instead. `best_model.zip` unless noted. Sorted by
distance.

| Run | Distance | Crash rate | Mean speed | Own reward |
|---|---|---|---|---|
| `precrash30-740k-combined-eps10-crash5/20261214_165248_dqn_900k-fast-penalty5-lr25-precrashcomb2-30-eps10-seed1-resumed` | 1119 m | 4% | 28.5 m/s | 15.83 / 20 |
| `20261211_183530_dqn_740k-fast-penalty2-lr25-precrash30-eps10-seed1-resumed` | 1085 m | 9% | 28.5 m/s | 15.12 / 20 |
| `precrash30-580k-combined-eps10-crash5/20261214_152649_dqn_740k-fast-penalty5-lr25-precrashcomb30-eps10-seed1-resumed`, `model.zip | 1085 m | 10% | 28.6 m/s | 15.27 / 20 |
| `20261211_165157_dqn_580k-fast-penalty2-lr25-precrash30-eps20-seed1`, `model.zip | 1082 m | 8% | 28.3 m/s | 14.68 / 20 |
| `20261211_155100_dqn_580k-fast-penalty2-lr25-precrash30-seed1` (30% from pre-crash starts) | 1080 m | 12% | 28.6 m/s | 14.90 / 20 |
| `20261211_185233_dqn_740k-fast-penalty2-lr25-precrash30-eps20-seed1-resumed` | 1078 m | 9% | 28.5 m/s | 14.80 / 20 |
| `20261211_165157_dqn_580k-fast-penalty2-lr25-precrash30-eps20-seed1` (20% exploration) | 1074 m | 9% | 28.3 m/s | 14.61 / 20 |
| `20261211_181851_dqn_740k-fast-penalty2-lr25-precrash30-seed1-resumed` | 1072 m | 14% | 28.7 m/s | 14.86 / 20 |
| `20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1`, `model.zip | 1071 m | 9% | 28.4 m/s | 14.72 / 20 |
| `20261211_181851_dqn_740k-fast-penalty2-lr25-precrash30-seed1-resumed`, `model.zip | 1070 m | 15% | 28.7 m/s | 14.87 / 20 |
| `20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1` (10% exploration) | 1069 m | 12% | 28.5 m/s | 14.58 / 20 |
| `precrash30-580k-combined-eps10-crash5/20261214_152649_dqn_740k-fast-penalty5-lr25-precrashcomb30-eps10-seed1-resumed` (410 combined pre-crash starts) | 1068 m | 11% | 28.6 m/s | 14.80 / 20 |
| `20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed`, `model.zip` | 1065 m | 16% | 28.8 m/s | 15.23 / 20 |
| `eps10-crash5/20261214_154355_dqn_580k-fast-penalty5-lr25-eps10-seed1-resumed` (10% exploration, -5 crash, no pre-crash starts) | 1065 m | 12% | 28.4 m/s | 14.52 / 20 |
| `20261214_135117_dqn_760k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed`, `model.zip | 1059 m | 15% | 28.8 m/s | 12.71 / 16 |
| `20261214_141013_dqn_740k-fast-penalty2-gamma09-lr25-precrash30-eps10-seed1-resumed`, `model.zip | 1057 m | 18% | 28.6 m/s | 14.95 / 20 |
| `20261214_132731_dqn_660k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed`, `model.zip | 1055 m | 16% | 28.6 m/s | 12.38 / 16 |
| `20261214_135117_dqn_760k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed` (no right lane reward) | 1054 m | 14% | 28.6 m/s | 12.46 / 16 |
| `20261211_183530_dqn_740k-fast-penalty2-lr25-precrash30-eps10-seed1-resumed`, `model.zip | 1052 m | 16% | 28.6 m/s | 14.20 / 20 |
| `20261210_173610_dqn_340k-fast-penalty2-lr25-seed1-resumed`, `model.zip` | 1043 m | 20% | 28.9 m/s | 15.00 / 20 |
| `20261210_173610_dqn_340k-fast-penalty2-lr25-seed1-resumed` | 1040 m | 16% | 28.9 m/s | 15.02 / 20 |
| `eps10-crash5/20261214_154355_dqn_580k-fast-penalty5-lr25-eps10-seed1-resumed`, `model.zip | 1035 m | 17% | 28.5 m/s | 13.91 / 20 |
| `20261211_185233_dqn_740k-fast-penalty2-lr25-precrash30-eps20-seed1-resumed`, `model.zip | 1034 m | 12% | 27.9 m/s | 13.67 / 20 |
| `20261214_132731_dqn_660k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed` (no right lane reward) | 1025 m | 21% | 28.8 m/s | 12.14 / 16 |
| `20261210_172107_dqn_180k-fast-penalty2-lr25-seed1-resumed` | 1002 m | 23% | 28.2 m/s | 13.76 / 20 |
| `20261214_141013_dqn_740k-fast-penalty2-gamma09-lr25-precrash30-eps10-seed1-resumed` (gamma 0.9) | 1001 m | 24% | 28.9 m/s | 14.26 / 20 |
| `20261211_155100_dqn_580k-fast-penalty2-lr25-precrash30-seed1`, `model.zip` | 998 m | 24% | 28.6 m/s | 13.26 / 20 |
| `20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed` | 993 m | 28% | 28.9 m/s | 14.00 / 20 |
| `20261210_171601_dqn_130k-fast-penalty2-lr25-seed1-resumed` | 968 m | 28% | 28.4 m/s | 13.29 / 20 |
| `20261210_172956_dqn_230k-fast-penalty2-lr25-seed1-resumed` | 959 m | 37% | 29.1 m/s | 13.42 / 20 |
| `20261210_172956_dqn_230k-fast-penalty2-lr25-seed1-resumed`, `model.zip` | 950 m | 40% | 29.2 m/s | 13.37 / 20 |
| `20261210_165801_dqn_80k-fast-penalty2-lr25-seed1` | 864 m | 36% | 27.0 m/s | 10.42 / 20 |

## Training speed

Measured on 2026-11-09 with 12 parallel copies, DQN settings from config.py, and
the not normalized -2 crash reward. Mid-training evals and checkpoints aren't
included, so real runs are slower: about 32 steps a second on highway-v0 and
about 250 on highway-fast-v0.

| Env | Simulation only | Training, 12 updates a round (current) | Training, 1 update a round |
|---|---|---|---|
| highway-v0 | 45 steps/s (3.8 per copy) | 43 steps/s | 45 steps/s |
| highway-fast-v0 | 452 steps/s (37.7 per copy) | 308 steps/s | 410 steps/s |

One network update on a batch of 32 takes 0.9 ms. On highway-v0 simulation is
about 95% of training time, so cutting updates barely helps, from 43 to 45 steps
a second.

### Pre-crash starts

Measured on 2026-12-14: 20k training steps from the 580k 10% exploration model,
12 envs, 30% of episodes from the 148 pre-crash starts, each setting twice.

| Setting | Steps a second |
|---|---|
| No pre-crash starts | 296, 297 |
| Pre-crash starts, lead-up replayed | 192, 193 |
| Lead-up replayed, then thrown away (normal episodes) | 195, 197 |
| Pre-crash starts from saved snapshots (current) | 277, 289 |

Replaying each start's lead-up was the whole slowdown: replaying and then
starting the layout normally was just as slow, so shorter episodes and extra
resets cost nothing (a reset is a third of a step). The replay is about 15% more
simulation, but cost 34% of the time, because the other envs wait while one
replays. Training now starts each pre-crash episode from a snapshot of the
simulator at its start point, made once and cached next to the .json. On all
540 combined starts it played out identically to the replay, step for step.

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
counts all envs together, plus network updates, mid-training evals and
checkpoints: about 30 to 33 on highway-v0 and about 250 on highway-fast-v0.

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
