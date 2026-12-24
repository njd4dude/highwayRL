# Run log

Every training run, oldest first, with its hypothesis, change, result and
conclusion. `train.py` appends each new run here; write its conclusion once
you've looked at the results. The summary, findings and ranking are in
[EXPERIMENTS.md](EXPERIMENTS.md) for highway-fast-v0, the env since 2026-12-10,
and in [EXPERIMENTS_highway_v0.md](EXPERIMENTS_highway_v0.md) for the runs
before it.

Each run's folder under `runs/` has its videos, models and eval scores. Runs
are grouped by the reward they trained with, such as `runs/highway_v0/crash2/`, and
runs that continue another sit in a `*_chain/` folder with it. On 2026-12-10 these runs' folders
were deleted, so only their entries below remain: smoke-test, 40k-slow-settings,
the three PPO 20k runs, the six 20k norm1 and norm2 seed runs, and a stopped
first try at 40k-off2-seed1 that has no entry.

The first seven runs' rewards are scored with no normalizing and a -5 crash
penalty, so their scale can differ from the ranking's. Their hypotheses were
reconstructed afterwards from commits and notes, not written before training.

### 20261104_161212_dqn_smoke-test

- **Hypothesis:** The training pipeline runs end to end.
- **Change:** First run, 600 steps with highway-env's documented DQN settings.
- **Result:** mean_reward=-0.84, crash_rate=100% (200 episodes)
- **Conclusion:** The pipeline works. This score is only a floor.

### highway_v0/norm_crash1/20261104_161334_dqn_20k

- **Hypothesis:** DQN with the documented settings learns to avoid crashes in 20k steps.
- **Change:** 20,000 steps, up from 600.
- **Result:** mean_reward=5.69, crash_rate=24% (200 episodes, best model at about 15k steps)
- **Conclusion:** It learns, but got worse late on: the final model crashed 62%
  in its 48-episode eval. Keep the best model from now on.

### highway_v0/norm_crash1/default_chain/20261104_171828_dqn_40k

- **Hypothesis:** Doubling training to 40k steps cuts crashes further.
- **Change:** 40,000 steps, up from 20,000.
- **Result:** mean_reward=6.88, crash_rate=20% (200 episodes)
- **Conclusion:** Not shown. 20% against 24% is within noise.

### 20261104_180445_dqn_40k-slow-settings

- **Hypothesis:** Slower DQN settings steady the late-training decline.
- **Change:** learning_rate 5e-4 to 1e-4, buffer_size 15,000 to 50,000,
  target_update_interval 50 to 1,000.
- **Result:** mean_reward=4.17, crash_rate=50% (200 episodes)
- **Conclusion:** Wrong at this length: far more crashes than the 40k run. Three
  settings changed at once, so it can't say which one hurt.

### highway_v0/norm_crash1/20261104_190015_ppo_200k

- **Hypothesis:** PPO drives better than DQN.
- **Change:** PPO for 200,000 steps, with its documented settings.
- **Result:** mean_reward=7.15, crash_rate=24% (200 episodes)
- **Conclusion:** Tied with the best DQN on the same reward. Its eval reward stayed
  flat from the first eval at 10k steps. The only PPO run on the new reward so far
  is the 20k one with the lower learning rate.
- **Near 40k steps:** PPO saved no 40k model, so its nearest checkpoints stand in
  for it, against the 40k DQN run's 6.88 reward and 20% crashes. Over 200 episodes,
  25k scored 4.19 with 24% crashes, and 50k scored 4.52 with 22%. DQN looks ahead
  on reward, with crashes level, but its model is the best of 16 evals, while
  these checkpoints weren't selected.

### highway_v0/crash2/penalty2_chain/20261104_210951_dqn_penalty2

- **Hypothesis:** Removing normalizing stops survival alone from scoring well, so
  the agent learns to drive faster.
- **Change:** normalize_reward True to False, and collision_reward -1 to -2.
- **Result:** mean_reward=11.26, crash_rate=44% (200 episodes)
- **Conclusion:** It drives faster, earning about twice the reward per step of the
  default-reward runs, but crashes about twice as often as the 40k run. Why isn't
  settled: two settings changed at once, and best-model selection changed too.

### highway_v0/crash5/20261104_215246_dqn_penalty5

- **Hypothesis:** A stronger crash penalty cuts crashes without losing speed.
- **Change:** collision_reward -2 to -5.
- **Result:** mean_reward=10.85, crash_rate=42% (200 episodes)
- **Conclusion:** Not shown: 42% against 44% is within noise. At gamma 0.8 this
  reward trains about like the default one (around -6), so that doesn't explain
  the gap to the default-reward runs. Repeat seeds would help.

### 20261105_102757_ppo_20k-lr1e-4

- **Hypothesis:** A lower learning rate gets PPO to a better 20k score than its 25k checkpoint (4.19 reward, 24% crashes)
- **Change:** PPO for 20,000 steps, learning_rate 5e-4 to 1e-4, on the new reward (no normalizing, -5 crash)
- **Result:** mean_reward=1.92 +/- 1.70, mean_steps=39.6/40, crash_rate=1% (200 episodes)
- **Conclusion:** Wrong on reward: 1.92 is well below the checkpoint's 4.19. The score
  matches always `SLOWER` (about 1.9 with 1% crashes), so it looks like it learned to
  crawl. Two things changed from the checkpoint, so this can't blame the learning rate alone.
- **Videos:** 3 episodes from `best_model.zip` in the run's `videos/` folder. All lasted
  40 steps with no crash, with rewards of 1.37, 4.24 and 2.71.

### 20261105_105138_ppo_20k-lr1e-4-default-reward

- **Hypothesis:** On the default reward, a lower learning rate beats the PPO 25k checkpoint (4.19 reward, 24% crashes)
- **Change:** 20k low learning rate PPO, with the default reward instead of the new one
- **Result:** mean_reward=2.00 +/- 1.69, mean_steps=39.5/40, crash_rate=2% (200 episodes,
  new reward scale). On the default reward's scale: 28.00, 0% crashes (48 episodes).
- **Conclusion:** Wrong on reward: 2.00 is well below the checkpoint's 4.19. It tied the
  new-reward 20k run and matched always `SLOWER`, so the reward isn't what caused the
  apparent crawling. The lower learning rate or the short run is more likely, and one
  run each can't separate those.

### 20261105_111332_ppo_20k-lr3e-4

- **Hypothesis:** A higher learning rate gets 20k PPO past crawling, beating the 1e-4 run's 1.92 reward on the new reward
- **Change:** learning_rate 1e-4 to 3e-4, compared with 20261105_102757_ppo_20k-lr1e-4
- **Result:** mean_reward=3.16 +/- 2.63, mean_steps=38.2/40, crash_rate=8% (200 episodes)
- **Conclusion:** Supported: 3.16 beats the 1e-4 run's 1.92 by more than noise, and the
  score is now above always `SLOWER`, with more crashes (8% against 1%). It's still
  slow driving, at about 0.09 reward per step before crash penalties. One run each,
  so repeat seeds would confirm this.

### highway_v0/crash5/ppo_lr3e-4_chain/20261105_113120_ppo_40k-lr3e-4

- **Hypothesis:** Doubling steps to 40k lifts PPO past the 20k run's 3.16 reward, and toward DQN penalty5's 10.85
- **Change:** timesteps 20,000 to 40,000, compared with 20261105_111332_ppo_20k-lr3e-4
- **Result:** mean_reward=4.31 +/- 3.02, mean_steps=37.6/40, crash_rate=10% (200 episodes)
- **Conclusion:** Partly supported: 4.31 beats 20k's 3.16 by more than noise, but it's
  far from DQN penalty5's 10.85 at the same step count. PPO is much safer (10% crashes
  against 42%) but slower, at about 0.13 reward per step before crash penalties against
  0.40. Mid-training evals rose to 4.73, then gave 4.18 at the end. One run each.

### highway_v0/crash5/ppo_lr3e-4_chain/20261105_121448_ppo_65k-lr3e-4-resumed

- **Hypothesis:** More steps let PPO catch DQN penalty5's speed (10.85 reward) while staying safer than its 42% crashes
- **Change:** Resumed the 40k run's best model (about 30k steps) on the same learning rate and reward. Planned 100k, stopped by hand at about 65k, so it has no `model.zip`.
- **Result:** mean_reward=5.19 +/- 3.83, mean_steps=36.4/40, crash_rate=18% (200 episodes, best model at about 60k steps)
- **Conclusion:** Partly supported, on too few steps to judge: reward rose from 4.31 and crashes from 10%, as it drove a little faster, at about 0.17 reward per step before crash penalties. It's still far from penalty5's 10.85 and 0.40. `ep_rew_mean` showed no clear trend, while evals rose slowly. One run.
- **Rescore:** A second 200 episodes on the same model and reward gave 4.35 with 30% crashes, so the first score ran high. Over both, it's about 4.77 with 24% crashes, level with the 40k run on reward and crashing more. That undoes the gain above.

### highway_v0/norm_crash1/20261105_133450_dqn_40k-default-reward-repeat

- **Hypothesis:** On the default reward, penalty2's settings drive slower but crash less, matching dqn_40k (864 m, 17% crashes)
- **Change:** Reward back to default from penalty2. Same settings as dqn_40k, so this repeats it with new random luck
- **Result:** mean_reward=27.08 +/- 10.97, mean_steps=30.6/40, crash_rate=49%, mean_speed=27.1m/s, mean_distance=830m (200 episodes)
- **Conclusion:** Wrong: it didn't match `dqn_40k`. With identical settings it crashed 49% against 17%, and drove 27.1 m/s against 23.9. That's far beyond scoring noise, so training luck moves single DQN runs a lot. It looks like `penalty2` and `penalty5`, which fits the math that this reward trains like about -5. So the new reward may not be what made those runs faster. Compare settings over several seeds from now on.

### highway_v0/norm_crash2/normalized_penalty2_chain/20261105_135955_dqn_40k-normalized-penalty2

- **Hypothesis:** Normalizing with a -2 crash penalty drives more cautiously than the default reward, with fewer crashes and lower speed
- **Change:** collision_reward -1 to -2, keeping normalizing
- **Result:** mean_reward=31.37 +/- 8.09, mean_steps=36.3/40, crash_rate=17%, mean_speed=23.0m/s, mean_distance=836m (200 episodes)
- **Conclusion:** Consistent so far: 17% crashes against 49% for the -1 repeat, and slower, at 23.0 m/s against 27.1. But `dqn_40k` got the same 17% on -1, so one run can't separate this from luck. The 20k seed comparison tests it. It didn't crawl, which was my prediction.

### 20261105_143119_dqn_20k-norm1-seed1

- **Hypothesis:** Baseline for the seed comparison: normalized, -1 crash, 20k steps
- **Change:** Seed 1 of 3, on the -1 crash reward
- **Result:** mean_reward=25.40 +/- 8.96, mean_steps=32.7/40, crash_rate=30%, mean_speed=22.6m/s, mean_distance=739m (200 episodes)
- **Conclusion:** See the seed comparison in EXPERIMENTS_highway_v0.md.

### 20261105_144614_dqn_20k-norm1-seed2

- **Hypothesis:** Baseline for the seed comparison: normalized, -1 crash, 20k steps
- **Change:** Seed 2 of 3, on the -1 crash reward
- **Result:** mean_reward=28.22 +/- 5.39, mean_steps=38.2/40, crash_rate=6%, mean_speed=21.4m/s, mean_distance=818m (200 episodes)
- **Conclusion:** See the seed comparison in EXPERIMENTS_highway_v0.md.

### 20261105_150125_dqn_20k-norm1-seed3

- **Hypothesis:** Baseline for the seed comparison: normalized, -1 crash, 20k steps
- **Change:** Seed 3 of 3, on the -1 crash reward
- **Result:** mean_reward=26.65 +/- 8.05, mean_steps=35.2/40, crash_rate=18%, mean_speed=21.9m/s, mean_distance=770m (200 episodes)
- **Conclusion:** See the seed comparison in EXPERIMENTS_highway_v0.md.

### 20261105_151550_dqn_20k-norm2-seed1

- **Hypothesis:** Normalized, -2 crash, drives more safely than -1 across seeds
- **Change:** Seed 1 of 3, collision_reward -1 to -2, keeping normalizing
- **Result:** mean_reward=25.82 +/- 10.64, mean_steps=30.5/40, crash_rate=43%, mean_speed=22.2m/s, mean_distance=678m (200 episodes)
- **Conclusion:** See the seed comparison in EXPERIMENTS_highway_v0.md.

### 20261105_153008_dqn_20k-norm2-seed2

- **Hypothesis:** Normalized, -2 crash, drives more safely than -1 across seeds
- **Change:** Seed 2 of 3, collision_reward -1 to -2, keeping normalizing
- **Result:** mean_reward=32.78 +/- 3.20, mean_steps=39.5/40, crash_rate=2%, mean_speed=21.1m/s, mean_distance=832m (200 episodes)
- **Conclusion:** See the seed comparison in EXPERIMENTS_highway_v0.md.

### 20261105_154440_dqn_20k-norm2-seed3

- **Hypothesis:** Normalized, -2 crash, drives more safely than -1 across seeds
- **Change:** Seed 3 of 3, collision_reward -1 to -2, keeping normalizing
- **Result:** mean_reward=32.78 +/- 2.78, mean_steps=39.6/40, crash_rate=2%, mean_speed=20.2m/s, mean_distance=800m (200 episodes)
- **Conclusion:** See the seed comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/penalty2_chain/20261105_160009_dqn_80k-penalty2-resumed

- **Hypothesis:** penalty2 was still improving at 40k, so 40k more steps lift it past its 921 m without more crashes
- **Change:** 40,000 more steps on penalty2's model.zip, same no normalizing, -2 crash reward, empty replay buffer (resumed from runs/highway_v0/crash2/penalty2_chain/20261104_210951_dqn_penalty2/model.zip)
- **Result:** mean_reward=14.62 +/- 6.06, mean_steps=33.8/40, crash_rate=32%, mean_speed=29.4m/s, mean_distance=992m (200 episodes)
- **Conclusion:** Supported: 992 m against 921 m at the same speed, with crashes down from 46% to 32%. It kept high speed and got safer, the first run to do both. There was no dip from the empty replay buffer. One run, so it needs repeating, though the training curve kept rising.

### highway_v0/crash2/penalty2_chain/20261105_163251_dqn_120k-penalty2-resumed

- **Hypothesis:** Another 40k steps keeps cutting crashes below 32% while holding about 29 m/s
- **Change:** 40,000 more steps on the 80k run's model.zip with its saved replay buffer, same reward (resumed from runs/highway_v0/crash2/penalty2_chain/20261105_160009_dqn_80k-penalty2-resumed/model.zip)
- **Result:** mean_reward=15.59 +/- 5.50, mean_steps=35.8/40, crash_rate=22%, mean_speed=29.3m/s, mean_distance=1049m (200 episodes)
- **Conclusion:** Supported: crashes fell again, from 32% to 22%, at the same speed, and distance rose to 1,049 m. Crashes have gone 46%, 32%, 22% as steps went 40k, 80k, 120k. The saved replay buffer loaded with 15,000 steps. One run, so it needs repeating on other seeds.

### highway_v0/crash2/penalty2_chain/20261105_170129_dqn_160k-penalty2-resumed

- **Hypothesis:** Another 40k steps cuts crashes below 22% while holding about 29 m/s
- **Change:** 40,000 more steps on the 120k run's model.zip with its saved replay buffer, same reward (resumed from runs/highway_v0/crash2/penalty2_chain/20261105_163251_dqn_120k-penalty2-resumed/model.zip)
- **Result:** mean_reward=15.84 +/- 5.42, mean_steps=35.7/40, crash_rate=21%, mean_speed=29.6m/s, mean_distance=1057m (200 episodes)
- **Conclusion:** Not shown: 21% against 22% is within noise, and distance barely moved. `ep_rew_mean` stayed about 10 to 14 and evals about 12 to 17, with no trend, so this line of training looks to have plateaued around 120k. Going further on these settings probably won't cut crashes much.

### highway_v0/norm_crash2/normalized_penalty2_chain/20261105_172705_dqn_80k-normalized-penalty2-resumed

- **Hypothesis:** With 40k more steps, normalized -2 gets faster and safer, as penalty2 did with normalizing off
- **Change:** 40,000 more steps on the normalized -2 run's model.zip, same reward, empty replay buffer (resumed from runs/highway_v0/norm_crash2/normalized_penalty2_chain/20261105_135955_dqn_40k-normalized-penalty2/model.zip)
- **Result:** mean_reward=30.60 +/- 9.19, mean_steps=34.6/40, crash_rate=27%, mean_speed=24.3m/s, mean_distance=839m (200 episodes)
- **Conclusion:** Wrong: distance stayed about the same at 839 m, and crashes rose from 17% to 27%, near the edge of noise. `ep_rew_mean` stayed flat around 24 to 28, so more steps didn't help as they did with normalizing off. At 80k, normalizing off is 153 m farther and 5 m/s faster, at a similar crash rate (32%). One run each.

### highway_v0/norm_crash2_speed2/normalized_speed2_chain/20261105_193556_dqn_40k-normalized-speed2

- **Hypothesis:** Raising high_speed_reward to 2 gives normalized -2 the same speed vs crash balance as normalizing off, so it drives near 29 m/s and beats the 40k normalized run's 836 m
- **Change:** Normalized -2 crash with high_speed_reward 2 instead of 0.4, 40k steps from scratch
- **Result:** mean_reward=25.11 +/- 12.09, mean_steps=26.4/40, crash_rate=70%, mean_speed=29.5m/s, mean_distance=779m (200 episodes)
- **Conclusion:** Half right: speed rose from 23.0 to 29.5 m/s, matching normalizing off, so the alive bonus was what kept normalized runs slow. But crashes reached 70%, so distance fell to 779 m, below the 836 m it was meant to beat and well below `dqn_penalty2`'s 921 m and 46% at the same speed and steps. One run, and identical settings have given 17% and 49%, so the crash gap may be luck.

### highway_v0/norm_crash2_speed2/normalized_speed2_chain/20261105_200605_dqn_80k-normalized-speed2-resumed

- **Hypothesis:** With 40k more steps crashes fall from 70% while holding about 29 m/s, as normalizing off fell from 46% to 32%
- **Change:** 40,000 more steps on the 40k run's model.zip with its saved replay buffer, same reward (resumed from runs/highway_v0/norm_crash2_speed2/normalized_speed2_chain/20261105_193556_dqn_40k-normalized-speed2/model.zip)
- **Result:** mean_reward=30.87 +/- 11.77, mean_steps=31.9/40, crash_rate=42%, mean_speed=29.6m/s, mean_distance=947m (200 episodes)
- **Conclusion:** Right: crashes fell from 70% to 42% and speed held at 29.6 m/s, so distance rose from 779 to 947 m, the best of any normalized run. Normalizing off at 80k is still ahead at 992 m and 32%, though that crash gap is about the size of the scoring noise. One run each.

### highway_v0/norm_crash2_speed2/normalized_speed2_chain/20261105_215327_dqn_120k-normalized-speed2-resumed

- **Hypothesis:** Another 40k steps cuts crashes below 42% while holding about 29 m/s, closing on normalizing off's 1049 m and 22% at 120k
- **Change:** 40,000 more steps on the 80k run's model.zip with its saved replay buffer, same reward (resumed from runs/highway_v0/norm_crash2_speed2/normalized_speed2_chain/20261105_200605_dqn_80k-normalized-speed2-resumed/model.zip)
- **Result:** mean_reward=31.83 +/- 11.12, mean_steps=32.7/40, crash_rate=42%, mean_speed=29.7m/s, mean_distance=972m (200 episodes)
- **Conclusion:** Wrong: crashes stayed at 42%, and distance only rose from 947 to 972 m, within noise. Normalizing off dropped to 22% and 1049 m at 120k, so the gap widened from 10 points to 20 and is now larger than scoring noise. Speed matches normalizing off, but crash avoidance doesn't yet. One run each.

### highway_v0/norm_crash2_speed2/normalized_speed2_xrange100_chain/20261106_112536_dqn_40k-normalized-speed2-xrange100

- **Hypothesis:** Scaling car distances by 100 m instead of 200 m makes close gaps easier to separate, so Q(LANE_RIGHT) with a car 5-20 m behind gets closer to its real return, and crashes stay below the 40k run's 70%
- **Change:** x features_range +/-100 m instead of +/-200 m, on normalized -2 crash with high_speed_reward 2, 40k steps from scratch
- **Result:** mean_reward=24.99 +/- 11.74, mean_steps=27.2/40, crash_rate=68%, mean_speed=28.7m/s, mean_distance=780m (200 episodes)
- **Conclusion:** Half right: the Q-values improved but the driving didn't. With a car 5-20 m behind in the right lane and none just ahead there, Q(LANE_RIGHT) averaged 3.58 against a real return of 3.66 (256 states, bias -0.07, mean error 0.92), where the 200 m run gave 1.37 against 3.81 (269 states, bias -2.44, mean error 2.47). Negative Q-values there fell from 21% to 2%, though true Q-values can't go below 0. Crashes and distance matched the 200 m run at 68% and 780 m against 70% and 779 m, so fixing this estimate didn't fix crashes. One run each.

### highway_v0/norm_crash2_speed2/normalized_speed2_xrange100_chain/20261106_120112_dqn_80k-normalized-speed2-xrange100-resumed

- **Hypothesis:** With 40k more steps crashes fall from 68% and at least match the 200 m run's 42% at 80k, now that Q-values with a car close behind are accurate
- **Change:** 40,000 more steps on the 40k run's model.zip with its saved replay buffer, same reward and +/-100 m distance scale (resumed from runs/highway_v0/norm_crash2_speed2/normalized_speed2_xrange100_chain/20261106_112536_dqn_40k-normalized-speed2-xrange100/model.zip)
- **Result:** mean_reward=31.75 +/- 11.43, mean_steps=32.7/40, crash_rate=38%, mean_speed=29.8m/s, mean_distance=972m (200 episodes)
- **Conclusion:** Supported, but not as a clear win: crashes fell from 68% to 38% and distance rose from 780 to 972 m, against 42% and 947 m for the 200 m run at 80k, which is within scoring noise. The Q-value gain had also mostly gone: with a car 5-20 m behind, bias was -0.49 and mean error 1.38 here against -0.69 and 1.32 on the 200 m run. So the narrower range seems to have sped up learning those values at 40k rather than ended up somewhere better. One run each.

### highway_v0/norm_crash2_speed2_right0.5/20261106_124654_dqn_40k-normalized-speed2-right05

- **Hypothesis:** Raising right_lane_reward to 0.5 restores the 25% lane-to-speed ratio of no normalizing, so it weaves less and crashes below the 40k normalized speed2 run's 70% while holding about 29 m/s
- **Change:** right_lane_reward 0.1 to 0.5, on normalized -2 crash with high_speed_reward 2, 40k steps from scratch
- **Result:** mean_reward=22.05 +/- 11.19, mean_steps=24.1/40, crash_rate=78%, mean_speed=29.4m/s, mean_distance=709m (200 episodes)
- **Conclusion:** Wrong: it moved right but didn't crash less. Over 40 matching episodes against the 40k run with 0.1, time in the right two lanes rose from 36% to 61%, but lane changes went from 44 to 49 per 100 steps, so it didn't weave less. Crashes were 78% against 70%, which is within scoring noise, at the same speed. So lane position doesn't look like the reason normalizing crashes more than no normalizing. These rewards also match no normalizing, -2 crash, under one scale and shift (x 1.11 + 2.22), so apart from the 40-step limit both have the same best driving, and a different goal can't explain the gap. Untested guess: normalized crash targets sit near the network's starting values, so crashes only look bad once safe Q-values climb. One run, on seed 1, at 40k rather than the 120k where the gap was measured.

### highway_v0/norm_crash1/default_chain/20261106_130918_dqn_120k-default-resumed

- **Hypothesis:** On the default reward, 80k more steps cut crashes below dqn_40k's 17% and raise speed above 23.9 m/s, as extra steps did with normalizing off
- **Change:** 80,000 more steps on dqn_40k's model.zip, same default reward and DQN settings, empty replay buffer because that run saved none (resumed from runs/highway_v0/norm_crash1/default_chain/20261104_171828_dqn_40k/model.zip)
- **Result:** mean_reward=33.95 +/- 9.44, mean_steps=35.7/40, crash_rate=23%, mean_speed=29.5m/s, mean_distance=1053m (200 episodes)
- **Conclusion:** Half right, and a surprise: speed rose from 23.9 to 29.5 m/s, but crashes went up from 17% to 23%, which is within noise of it. Distance rose from 864 to 1,053 m, level with the best no-normalizing runs (1,049 m and 22% at 120k) and well ahead of normalized speed2 at 120k (972 m, 42%). So the default reward reaches full speed on its own with more steps, and the alive bonus doesn't keep it slow as the 40k runs suggested. One run, and this model's 40k start was the lucky 17% one.

### highway_v0/norm_crash5_speed2/20261106_135856_dqn_40k-normalized-speed2-crash5

- **Hypothesis:** A 2.5:1 crash to speed ratio cuts crashes well below the 40k normalized speed2 run's 70%, though the smaller speed gain probably lowers speed from 29.5 m/s
- **Change:** collision_reward -2 to -5, on normalized with high_speed_reward 2, 40k steps from scratch
- **Result:** mean_reward=29.36 +/- 6.87, mean_steps=36.4/40, crash_rate=18%, mean_speed=23.4m/s, mean_distance=853m (200 episodes)
- **Conclusion:** Right on both counts: crashes fell from 70% to 18%, and speed fell from 29.5 to 23.4 m/s. Distance rose from 779 to 853 m. It drove almost exactly like `dqn_40k` (864 m, 17%, 23.9 m/s), whose gain from full speed is similar at 0.33 against 0.29 a step. So at 40k this reward behaves like the default one, and the real test is whether it also reaches full speed by 120k. One run.

### highway_v0/norm_crash1/20261106_142353_dqn_120k-default-seed2

- **Hypothesis:** A new seed on the default reward also reaches about 1,050 m and 23% crashes at 120k, so dqn_120k-default-resumed wasn't luck
- **Change:** Repeats the 120k default reward run on seed 2, in one go from scratch rather than 40k then an 80k resume with an empty replay buffer
- **Result:** mean_reward=31.76 +/- 11.63, mean_steps=33.0/40, crash_rate=34%, mean_speed=29.6m/s, mean_distance=977m (200 episodes)
- **Conclusion:** Partly: it reached the same 29.6 m/s, so the default reward does get to full speed by 120k, but crashes were 34% against 23% and distance 977 m against 1,053 m, about 1.5 to 2 times scoring noise. So `dqn_120k-default-resumed` was partly luck, and it also differs in training: it was 40k then an 80k resume with an empty buffer, against one run from scratch here. The gap to normalized speed2 at 120k (972 m, 42%) is now within noise, so the default reward isn't clearly safer at this length.

### highway_v0/norm_crash1/default_gamma09_chain/20261106_155133_dqn_120k-default-gamma09-seed2

- **Hypothesis:** Looking about 10 seconds ahead instead of 5 lets it move over earlier for slow traffic, cutting crashes well below 120k-default-seed2's 34% at about the same speed
- **Change:** gamma 0.8 to 0.9, same default reward, seed 2 and 120k steps as 120k-default-seed2
- **Result:** mean_reward=32.54 +/- 10.15, mean_steps=34.6/40, crash_rate=28%, mean_speed=28.9m/s, mean_distance=1001m (200 episodes)
- **Conclusion:** Not shown: 28% against 34% and 1,001 m against 977 m are both within scoring noise, and speed was 0.7 m/s lower. The 48-episode score of 17% and 1,075 m was far too kind, so judge only on the 200-episode score. Gamma 0.9 doesn't look harmful, but one run per setting can't show a gain this small.

### highway_v0/norm_crash1/default_gamma09_chain/20261106_212422_dqn_160k-default-gamma09-seed2-resumed

- **Hypothesis:** 40k more steps at gamma 0.9 cut crashes below its 28% at 120k, since longer horizons can take longer to learn
- **Change:** 40,000 more steps on the 120k gamma 0.9 run's model.zip with its saved replay buffer, same reward, gamma and seed (resumed from runs/highway_v0/norm_crash1/default_gamma09_chain/20261106_155133_dqn_120k-default-gamma09-seed2/model.zip)
- **Result:** mean_reward=32.79 +/- 8.40, mean_steps=36.2/40, crash_rate=19%, mean_speed=27.3m/s, mean_distance=986m (200 episodes)
- **Conclusion:** Partly: crashes fell from 28% to 19%, near the edge of scoring noise, but speed fell from 28.9 to 27.3 m/s, so distance stayed about level at 986 m against 1,001 m. It looks like a safety for speed trade rather than better driving. One run.

### highway_v0/norm_crash1_2hz/default_2hz_chain/20261106_215013_dqn_240k-default-2hz-seed2

- **Hypothesis:** Deciding twice a second lets it react to traffic sooner, cutting crashes well below 120k-default-seed2's 34% at about the same speed
- **Change:** 2 decisions a second instead of 1, with gamma 0.9 for the same horizon and 240k steps for the same driving time, same default reward and seed as 120k-default-seed2
- **Result:** mean_reward=65.17 +/- 19.99, mean_steps=68.3/80, crash_rate=34%, mean_speed=29.6m/s, mean_distance=1009m (200 episodes)
- **Conclusion:** Wrong: crashes matched `120k-default-seed2` exactly at 34%, at the same 29.6 m/s, and distance was within noise at 1,009 m against 977 m. Deciding twice as often didn't make it react better, at least with the same driving time and a 15,000 step buffer, which now holds half as much driving. Its reward isn't comparable with 1-decision runs, since episodes have 80 steps. Training was paused for 10.4 hours overnight, so `train_seconds` and TensorBoard's wall time include that; it really trained for about 74 minutes. One run.

### highway_v0/norm_crash1_2hz/default_2hz_chain/20261107_095805_dqn_320k-default-2hz-seed2-lr25-resumed

- **Hypothesis:** Halving the learning rate lets the 240k model settle, cutting crashes below its 34% at the same speed
- **Change:** 80,000 more steps on the 240k two-decisions run's model.zip with its saved replay buffer, learning_rate 5e-4 to 2.5e-4, same reward, decision rate, gamma and seed (resumed from runs/highway_v0/norm_crash1_2hz/default_2hz_chain/20261106_215013_dqn_240k-default-2hz-seed2/model.zip)
- **Result:** mean_reward=69.99 +/- 16.94, mean_steps=72.0/80, crash_rate=24%, mean_speed=29.7m/s, mean_distance=1069m (200 episodes)
- **Conclusion:** Supported, though not proven: crashes fell from 34% to 24% and distance rose from 1,009 to 1,069 m at the same 29.7 m/s, the farthest of any run so far. The crash drop is at the edge of scoring noise, and it came with 80k more steps too, so the lower learning rate and the extra training can't be separated. Mid-training evals were best early on (17% and 21% at 245k and 265k) and drifted to 42% by 320k, so best_model.zip is probably an early checkpoint and the lucky pick of noisy 24-episode evals. One run.
  Rescoring the best-looking checkpoints over 200 episodes found nothing better: 245k scored 32% and 1,002 m, 255k 38% and 982 m, 295k 28% and 1,045 m, and 315k 34% and 1,011 m. best_model.zip is the 265k checkpoint, and it stayed best at 24% and 1,069 m, so the pick held up here. The two 17% evals at 245k and 255k were luck, which shows how far a 24-episode eval can be off.

### highway_v0/norm_crash1/20261107_104023_dqn_120k-default-gamma09-explore03-seed2

- **Hypothesis:** Exploring longer before settling finds safer lane changes, cutting crashes below 120k-default-gamma09-seed2's 28% at about the same speed
- **Change:** exploration_fraction 0.1 to 0.3, so epsilon decays over 36k steps instead of 12k, same default reward, gamma 0.9, seed 2 and 120k steps as 120k-default-gamma09-seed2
- **Result:** mean_reward=31.34 +/- 10.96, mean_steps=32.6/40, crash_rate=40%, mean_speed=29.7m/s, mean_distance=970m (200 episodes)
- **Conclusion:** Not supported: crashes rose from 28% to 40% and distance fell from 1,001 to 970 m, though speed was 0.8 m/s higher. The crash gap is beyond scoring noise, but identical settings have given 17% and 49% before, so one run can't show that slower exploration hurts. The 48-episode score of 31% and 1,021 m was again too kind. One run.

### highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed

- **Hypothesis:** Halving the learning rate lets the model settle, cutting crashes below 160k-penalty2's 21% at the same speed, as it did on the two-decisions run
- **Change:** 80,000 more steps on 160k-penalty2's model.zip with its saved replay buffer, learning_rate 5e-4 to 2.5e-4, same no-normalizing -2 crash reward and gamma 0.8; mid-training evals now 48 episodes every 5,000 steps (resumed from runs/highway_v0/crash2/penalty2_chain/20261105_170129_dqn_160k-penalty2-resumed/model.zip)
- **Result:** mean_reward=16.96 +/- 4.62, mean_steps=37.3/40, crash_rate=14%, mean_speed=29.5m/s, mean_distance=1102m (200 episodes)
- **Conclusion:** Supported: crashes fell from 21% to 14% and distance rose from 1,057 to 1,102 m at about the same speed, the farthest of any run so far. Like the two-decisions run, it got 80k more steps as well as the lower learning rate, so the two can't be separated, and the same change didn't help 200k-default-lr25. One run.

### highway_v0/norm_crash1/default_chain/20261107_165432_dqn_200k-default-lr25-resumed

- **Hypothesis:** Halving the learning rate lets the model settle, cutting crashes below 120k-default-resumed's 23% at the same speed, as it did on the two-decisions run
- **Change:** 80,000 more steps on 120k-default-resumed's model.zip with its saved replay buffer, learning_rate 5e-4 to 2.5e-4, same default reward and gamma 0.8; mid-training evals now 48 episodes every 5,000 steps (resumed from runs/highway_v0/norm_crash1/default_chain/20261106_130918_dqn_120k-default-resumed/model.zip)
- **Result:** mean_reward=33.42 +/- 10.59, mean_steps=34.9/40, crash_rate=25%, mean_speed=29.2m/s, mean_distance=1017m (200 episodes)
- **Conclusion:** Not supported: crashes stayed level at 25% against 23%, and distance fell from 1,053 to 1,017 m, both within noise. Halving the learning rate helped the penalty2 and two-decisions chains but not this one, so it isn't a reliable gain on its own. One run.

### highway_v0/norm_crash1/20261107_174508_dqn_30k-default-gamma099-seed2

- **Hypothesis:** Looking about 100 steps ahead, the whole episode, makes a crash cost the agent what it costs in distance; this quarter-way check shows whether DQN learns stably at gamma 0.99 before training further
- **Change:** gamma 0.9 to 0.99, same default reward and seed as 120k-default-gamma09-seed2, stopped at 30k steps with exploration_fraction 0.4 so epsilon still decays over 12k steps; mid-training evals now 48 episodes every 5,000 steps
- **Result:** best_model.zip: mean_reward=28.66 +/- 2.89, mean_steps=39.4/40, crash_rate=3%, mean_speed=20.1m/s, mean_distance=792m; model.zip at 30k: crash_rate=30%, mean_speed=21.9m/s, mean_distance=729m (200 episodes each)
- **Conclusion:** Not yet driving well, and unstable: best_model.zip just crawls at 20 m/s like always braking, and the last model crashed 30% at 21.9 m/s. Mid-training evals swung between 0% and 90 to 100% crashes, which looks like the instability a fast target update causes at this horizon. gamma 0.9 at the same point (its 29,952-step checkpoint) scored 44% at 24.8 m/s and 781 m, so 30k steps is early for any gamma. One run.

### highway_v0/norm_crash1/default_gamma099_target500_chain/20261107_180111_dqn_30k-default-gamma099-target500-seed2

- **Hypothesis:** Updating the target network 10 times less often keeps gamma 0.99 stable, so it drives better at 30k steps than 30k-default-gamma099-seed2
- **Change:** target_update_interval 50 to 500, otherwise the same as 30k-default-gamma099-seed2
- **Result:** best_model.zip: mean_reward=29.12 +/- 1.10, mean_steps=39.9/40, crash_rate=1%, mean_speed=20.2m/s, mean_distance=808m; model.zip at 30k: crash_rate=38%, mean_speed=21.9m/s, mean_distance=673m (200 episodes each)
- **Conclusion:** Partly: mid-training evals improved steadily, 100%, 69%, 19%, 67%, 21% then 12% crashes, rather than swinging as with updates every 50 steps, so it looks more stable. But it hasn't learned to drive fast yet: best_model.zip crawls at 20 m/s, and the last model's 200-episode score of 38% was far worse than its 12% 48-episode eval. Worth training on to 120k. One run.

### highway_v0/norm_crash1/default_gamma099_target500_chain/20261107_202041_dqn_60k-default-gamma099-target500-seed2-resumed

- **Hypothesis:** With more training, gamma 0.99 with slow target updates learns to drive fast without crashing, beating gamma 0.9's 44% and 781 m at 30k and heading toward its 28% and 1,001 m at 120k
- **Change:** 30,000 more steps on 30k-default-gamma099-target500-seed2's model.zip with its saved replay buffer, exploration_fraction back to 0.1 so epsilon stays at 0.05, same reward, gamma 0.99, target updates every 500 steps and seed (resumed from runs/highway_v0/norm_crash1/default_gamma099_target500_chain/20261107_180111_dqn_30k-default-gamma099-target500-seed2/model.zip)
- **Result:** best_model.zip: mean_reward=28.92 +/- 3.54, mean_steps=39.1/40, crash_rate=4%, mean_speed=20.4m/s, mean_distance=800m; model.zip at 60k: crash_rate=92%, mean_speed=27.4m/s, mean_distance=546m (200 episodes each)
- **Conclusion:** Not yet: mid-training evals swung between crawling and crashing, 77%, 98%, 25%, 2%, 48% then 94% crashes, so the steady improvement seen up to 30k didn't continue. best_model.zip still crawls at 20 m/s, and the last model drives fast but crashed 92% of the time. Epsilon stayed at 0.05, so this isn't extra exploration. gamma 0.9 at the same point (120k-default-gamma09-seed2's 59,904-step checkpoint) scored 42% at 27.3 m/s and 869 m over 200 episodes, so gamma 0.99 was clearly behind, and it wasn't continued to 120k. One run.

### highway_v0/crash2/penalty2_chain/20261108_111309_dqn_320k-penalty2-lr125-resumed

- **Hypothesis:** Halving the learning rate again lets the model settle further, cutting crashes below 240k-penalty2-lr25's 14% at the same speed
- **Change:** 80,000 more steps on 240k-penalty2-lr25's model.zip with its saved replay buffer, learning_rate 2.5e-4 to 1.25e-4, same no-normalizing -2 crash reward and gamma 0.8 (resumed from runs/highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip)
- **Result:** mean_reward=16.35 +/- 5.49, mean_steps=36.5/40, crash_rate=18%, mean_speed=29.5m/s, mean_distance=1075m (200 episodes)
- **Conclusion:** Not supported: 18% and 1,075 m against 14% and 1,102 m, within scoring noise, so halving the learning rate again didn't help. Mid-training evals stayed between 6% and 33% throughout, steadier than earlier chains, which suggests this chain has levelled off around 15% rather than still improving. The 48-episode score of 8% and 1,132 m was again too kind. One run.

### highway_v0/norm_crash2/norm2_seeds_chain/20261108_115946_dqn_40k-norm2-seed1

- **Hypothesis:** Normalizing on or off, with a -2 crash, at 40k steps over seeds 1 to 3: this is the normalized side
- **Change:** Seed 1 of 3, normalized reward with collision_reward -2, 40k steps
- **Result:** mean_reward=32.89 +/- 4.50, mean_steps=38.9/40, crash_rate=6%, mean_speed=21.9m/s, mean_distance=849m (200 episodes)
- **Conclusion:** See the 40k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/off2_seeds_chain/20261108_122129_dqn_40k-off2-seed1

- **Hypothesis:** Normalizing on or off, with a -2 crash, at 40k steps over seeds 1 to 3: this is the not normalized side
- **Change:** Seed 1 of 3, normalize_reward off with collision_reward -2, 40k steps
- **Result:** mean_reward=13.99 +/- 5.64, mean_steps=33.2/40, crash_rate=44%, mean_speed=29.5m/s, mean_distance=979m (200 episodes)
- **Conclusion:** See the 40k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/norm_crash2/norm2_seeds_chain/20261108_124242_dqn_40k-norm2-seed2

- **Hypothesis:** Normalizing on or off, with a -2 crash, at 40k steps over seeds 1 to 3: this is the normalized side
- **Change:** Seed 2 of 3, normalized reward with collision_reward -2, 40k steps
- **Result:** mean_reward=31.23 +/- 9.42, mean_steps=35.4/40, crash_rate=20%, mean_speed=23.5m/s, mean_distance=832m (200 episodes)
- **Conclusion:** See the 40k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/off2_seeds_chain/20261108_130435_dqn_40k-off2-seed2

- **Hypothesis:** Normalizing on or off, with a -2 crash, at 40k steps over seeds 1 to 3: this is the not normalized side
- **Change:** Seed 2 of 3, normalize_reward off with collision_reward -2, 40k steps
- **Result:** mean_reward=11.93 +/- 6.10, mean_steps=30.2/40, crash_rate=52%, mean_speed=28.9m/s, mean_distance=873m (200 episodes)
- **Conclusion:** See the 40k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/norm_crash2/norm2_seeds_chain/20261108_132555_dqn_40k-norm2-seed3

- **Hypothesis:** Normalizing on or off, with a -2 crash, at 40k steps over seeds 1 to 3: this is the normalized side
- **Change:** Seed 3 of 3, normalized reward with collision_reward -2, 40k steps
- **Result:** mean_reward=32.39 +/- 6.63, mean_steps=37.9/40, crash_rate=8%, mean_speed=22.2m/s, mean_distance=840m (200 episodes)
- **Conclusion:** See the 40k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/off2_seeds_chain/20261108_134724_dqn_40k-off2-seed3

- **Hypothesis:** Normalizing on or off, with a -2 crash, at 40k steps over seeds 1 to 3: this is the not normalized side
- **Change:** Seed 3 of 3, normalize_reward off with collision_reward -2, 40k steps
- **Result:** mean_reward=13.63 +/- 6.05, mean_steps=32.8/40, crash_rate=39%, mean_speed=29.3m/s, mean_distance=964m (200 episodes)
- **Conclusion:** See the 40k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/penalty2_chain/20261108_142659_dqn_320k-penalty2-lr25-resumed

- **Hypothesis:** Training 80k more steps at the same 2.5e-4 cuts crashes below 240k-penalty2-lr25's 14%, unlike halving the learning rate again (320k-penalty2-lr125, 18%)
- **Change:** 80,000 more steps on 240k-penalty2-lr25's model.zip with its saved replay buffer, same learning_rate 2.5e-4, no-normalizing -2 crash reward and gamma 0.8 (resumed from runs/highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip)
- **Result:** mean_reward=16.14 +/- 5.45, mean_steps=35.5/40, crash_rate=24%, mean_speed=29.7m/s, mean_distance=1056m (200 episodes)
- **Conclusion:** Not supported: 24% and 1,056 m against 14% and 1,102 m. With 320k-penalty2-lr125 at 18% and 1,075 m from the same starting model, neither learning rate improved on 240k-penalty2-lr25, so the chain has levelled off rather than being held back by the learning rate. Mid-training evals stayed between 12% and 35% without a trend. The 48-episode score of 17% and 1,135 m was again too kind. One run.

### highway_v0/norm_crash2/norm2_seeds_chain/20261108_152042_dqn_80k-norm2-seed1-resumed

- **Hypothesis:** With more training, normalized runs speed up from about 22 m/s and close the gap to not normalizing's 939 m mean at 40k
- **Change:** 40,000 more steps on 40k-norm2-seed1's model.zip with its saved replay buffer, same normalized -2 crash reward, learning rate and seed (resumed from runs/highway_v0/norm_crash2/norm2_seeds_chain/20261108_115946_dqn_40k-norm2-seed1/model.zip)
- **Result:** mean_reward=33.53 +/- 7.16, mean_steps=37.4/40, crash_rate=13%, mean_speed=24.2m/s, mean_distance=904m (200 episodes)
- **Conclusion:** See the 80k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/off2_seeds_chain/20261108_154243_dqn_80k-off2-seed1-resumed

- **Hypothesis:** With more training, not normalized runs cut their 45% mean crash rate at 40k while keeping full speed
- **Change:** 40,000 more steps on 40k-off2-seed1's model.zip with its saved replay buffer, same not normalized -2 crash reward, learning rate and seed (resumed from runs/highway_v0/crash2/off2_seeds_chain/20261108_122129_dqn_40k-off2-seed1/model.zip)
- **Result:** mean_reward=15.40 +/- 5.07, mean_steps=35.1/40, crash_rate=32%, mean_speed=29.6m/s, mean_distance=1041m (200 episodes)
- **Conclusion:** See the 80k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/norm_crash2/norm2_seeds_chain/20261108_160553_dqn_80k-norm2-seed2-resumed

- **Hypothesis:** With more training, normalized runs speed up from about 22 m/s and close the gap to not normalizing's 939 m mean at 40k
- **Change:** 40,000 more steps on 40k-norm2-seed2's model.zip with its saved replay buffer, same normalized -2 crash reward, learning rate and seed (resumed from runs/highway_v0/norm_crash2/norm2_seeds_chain/20261108_124242_dqn_40k-norm2-seed2/model.zip)
- **Result:** mean_reward=31.87 +/- 9.29, mean_steps=35.2/40, crash_rate=22%, mean_speed=25.3m/s, mean_distance=889m (200 episodes)
- **Conclusion:** See the 80k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/off2_seeds_chain/20261108_162851_dqn_80k-off2-seed2-resumed

- **Hypothesis:** With more training, not normalized runs cut their 45% mean crash rate at 40k while keeping full speed
- **Change:** 40,000 more steps on 40k-off2-seed2's model.zip with its saved replay buffer, same not normalized -2 crash reward, learning rate and seed (resumed from runs/highway_v0/crash2/off2_seeds_chain/20261108_130435_dqn_40k-off2-seed2/model.zip)
- **Result:** mean_reward=14.84 +/- 5.94, mean_steps=34.0/40, crash_rate=34%, mean_speed=29.6m/s, mean_distance=1006m (200 episodes)
- **Conclusion:** See the 80k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/norm_crash2/norm2_seeds_chain/20261108_165537_dqn_80k-norm2-seed3-resumed

- **Hypothesis:** With more training, normalized runs speed up from about 22 m/s and close the gap to not normalizing's 939 m mean at 40k
- **Change:** 40,000 more steps on 40k-norm2-seed3's model.zip with its saved replay buffer, same normalized -2 crash reward, learning rate and seed (resumed from runs/highway_v0/norm_crash2/norm2_seeds_chain/20261108_132555_dqn_40k-norm2-seed3/model.zip)
- **Result:** mean_reward=26.46 +/- 11.87, mean_steps=28.2/40, crash_rate=58%, mean_speed=27.9m/s, mean_distance=789m (200 episodes)
- **Conclusion:** See the 80k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/off2_seeds_chain/20261108_171729_dqn_80k-off2-seed3-resumed

- **Hypothesis:** With more training, not normalized runs cut their 45% mean crash rate at 40k while keeping full speed
- **Change:** 40,000 more steps on 40k-off2-seed3's model.zip with its saved replay buffer, same not normalized -2 crash reward, learning rate and seed (resumed from runs/highway_v0/crash2/off2_seeds_chain/20261108_134724_dqn_40k-off2-seed3/model.zip)
- **Result:** mean_reward=14.37 +/- 6.00, mean_steps=33.6/40, crash_rate=36%, mean_speed=29.6m/s, mean_distance=995m (200 episodes)
- **Conclusion:** See the 80k normalizing comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/norm_crash3_speed2/20261108_175722_dqn_40k-norm-speed2-crash3-seed1

- **Hypothesis:** Normalized with a 2 full-speed reward and -3 crash balances speed against crashes better than either normalized -2 (840 m mean at 40k, too slow) or speed 2 with -2 (too reckless), beating not normalized -2's 939 m mean
- **Change:** Seed 1 of 3, normalized reward with high_speed_reward 2 and collision_reward -3, 40k steps
- **Result:** mean_reward=29.22 +/- 10.85, mean_steps=31.9/40, crash_rate=42%, mean_speed=28.2m/s, mean_distance=902m (200 episodes)
- **Conclusion:** See the speed 2, -3 crash comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/norm_crash3_speed2/20261108_181823_dqn_40k-norm-speed2-crash3-seed2

- **Hypothesis:** Normalized with a 2 full-speed reward and -3 crash balances speed against crashes better than either normalized -2 (840 m mean at 40k, too slow) or speed 2 with -2 (too reckless), beating not normalized -2's 939 m mean
- **Change:** Seed 2 of 3, normalized reward with high_speed_reward 2 and collision_reward -3, 40k steps
- **Result:** mean_reward=25.54 +/- 12.63, mean_steps=27.2/40, crash_rate=63%, mean_speed=29.1m/s, mean_distance=789m (200 episodes)
- **Conclusion:** See the speed 2, -3 crash comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/norm_crash3_speed2/20261108_183901_dqn_40k-norm-speed2-crash3-seed3

- **Hypothesis:** Normalized with a 2 full-speed reward and -3 crash balances speed against crashes better than either normalized -2 (840 m mean at 40k, too slow) or speed 2 with -2 (too reckless), beating not normalized -2's 939 m mean
- **Change:** Seed 3 of 3, normalized reward with high_speed_reward 2 and collision_reward -3, 40k steps
- **Result:** mean_reward=25.97 +/- 11.86, mean_steps=27.6/40, crash_rate=64%, mean_speed=29.0m/s, mean_distance=801m (200 episodes)
- **Conclusion:** See the speed 2, -3 crash comparison in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/penalty2_chain/20261108_190824_dqn_320k-penalty2-lr25-buffer50k-resumed

- **Hypothesis:** A 50k replay buffer keeps rare close calls long enough to learn from, cutting crashes below 240k-penalty2-lr25's 14%, where 80k more steps with the 15k buffer gave 24% (lr 2.5e-4) and 18% (lr 1.25e-4)
- **Change:** 80,000 more steps on 240k-penalty2-lr25's model.zip with its saved replay buffer copied into a 50,000-step buffer instead of 15,000, same learning_rate 2.5e-4, no-normalizing -2 crash reward and gamma 0.8 (resumed from runs/highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip)
- **Result:** mean_reward=17.19 +/- 4.66, mean_steps=37.2/40, crash_rate=14%, mean_speed=29.8m/s, mean_distance=1107m (200 episodes)
- **Conclusion:** Partly: 14% and 1,107 m ties 240k-penalty2-lr25's 14% and 1,102 m rather than beating it, but it clearly beat the same 80k steps with the 15k buffer (320k-penalty2-lr25, 24% and 1,056 m). Mid-training evals averaged 19% crashes against 23% with the 15k buffer, and best_model.zip came from 310k, late in the run, so it isn't just the starting model. A bigger buffer looks like it stops the decline that more training caused with 15k. Its 48-episode final score was 31% and 975 m, far harsher than the 200-episode score, so 48 episodes can be off in either direction. One run.

### highway_v0/crash2_right0/off2_noright_chain/20261108_212609_dqn_40k-off2-noright-seed1

- **Hypothesis:** The right lane reward doesn't add distance, so removing it frees the agent to use any lane; this is the first 40k of an 80k run
- **Change:** right_lane_reward 0.1 to 0, otherwise the same not normalized -2 crash reward, seed and settings as 40k-off2-seed1
- **Result:** mean_reward=10.38 +/- 5.29, mean_steps=30.2/40, crash_rate=59%, mean_speed=29.6m/s, mean_distance=892m (200 episodes)
- **Conclusion:** Worse than with the right lane reward: 892 m and 59% crashes against 40k-off2-seed1's 979 m and 44%, at the same speed. The first 40k of 80k-off2-noright-seed1-resumed; see its conclusion.

### highway_v0/crash2_right0/off2_noright_chain/20261108_214723_dqn_80k-off2-noright-seed1-resumed

- **Hypothesis:** Without the right lane reward, it goes farther than 80k-off2-seed1-resumed's 1,041 m and 32% crashes, trained the same way
- **Change:** 40,000 more steps on 40k-off2-noright-seed1's model.zip with its saved replay buffer, right_lane_reward 0, otherwise the same as 80k-off2-seed1-resumed (resumed from runs/highway_v0/crash2_right0/off2_noright_chain/20261108_212609_dqn_40k-off2-noright-seed1/model.zip)
- **Result:** mean_reward=11.83 +/- 5.48, mean_steps=32.4/40, crash_rate=39%, mean_speed=29.8m/s, mean_distance=963m (200 episodes)
- **Conclusion:** Not supported: 963 m and 39% crashes against 80k-off2-seed1-resumed's 1,041 m and 32%, trained the same way, and below all three seeds with the right lane reward at 80k (995 to 1,041 m). It was behind at 40k too, by 87 m. Removing the bonus made it crash more at the same speed, so the right lane reward may help, perhaps by giving it a steady lane to settle in. One seed, so not proven.

### highway_v0/crash2_right0/off2_noright_chain/20261108_221622_dqn_120k-off2-noright-seed1-resumed

- **Hypothesis:** Without the right lane reward it just learns more slowly, so with 40k more steps it catches up with the right lane reward's 1,041 m at 80k
- **Change:** 40,000 more steps on 80k-off2-noright-seed1-resumed's model.zip with its saved replay buffer, same reward without the right lane bonus, learning rate and seed (resumed from runs/highway_v0/crash2_right0/off2_noright_chain/20261108_214723_dqn_80k-off2-noright-seed1-resumed/model.zip)
- **Result:** mean_reward=13.06 +/- 4.85, mean_steps=34.9/40, crash_rate=30%, mean_speed=29.8m/s, mean_distance=1040m (200 episodes)
- **Conclusion:** It kept improving, from 963 m and 39% at 80k to 1,040 m and 30%, and at 120k it beat the same seed with the right lane reward (120k-off2-seed1-resumed, 954 m and 44%). That reverses the 40k and 80k results, so on one seed neither reward is clearly better; see that run's conclusion.

### highway_v0/crash2/off2_seeds_chain/20261108_224203_dqn_120k-off2-seed1-resumed

- **Hypothesis:** Control for 120k-off2-noright-seed1-resumed: the right lane reward run trained to the same 120k steps
- **Change:** 40,000 more steps on 80k-off2-seed1-resumed's model.zip with its saved replay buffer, same not normalized -2 crash reward with the right lane bonus, learning rate and seed (resumed from runs/highway_v0/crash2/off2_seeds_chain/20261108_154243_dqn_80k-off2-seed1-resumed/model.zip)
- **Result:** mean_reward=13.52 +/- 6.24, mean_steps=32.2/40, crash_rate=44%, mean_speed=29.6m/s, mean_distance=954m (200 episodes)
- **Conclusion:** Got worse with 40k more steps, from 1,041 m and 32% at 80k to 954 m and 44%, and fell behind the run without the right lane reward at 120k (1,040 m and 30%). With the right lane reward ahead at 40k and 80k and behind at 120k, single runs swing too much to say whether the bonus matters. Repeat seeds would be needed. One run.

### highway_v0/crash2/penalty2_chain/20261109_093833_dqn_320k-penalty2-lr25-buffer15k-seed1-resumed

- **Hypothesis:** Repeat of 320k-penalty2-lr25-resumed (15k buffer, 24%) on seed 1, to check whether the 50k buffer's 14% was a real gain
- **Change:** 80,000 more steps on 240k-penalty2-lr25's model.zip with its saved 15k replay buffer, learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1 (resumed from runs/highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip)
- **Result:** mean_reward=16.54 +/- 5.01, mean_steps=36.4/40, crash_rate=21%, mean_speed=29.7m/s, mean_distance=1080m (48 episodes). On the 200 fixed layouts (2026-12-10): crash_rate=20%, mean_speed=29.6m/s, mean_distance=1070m
- **Conclusion:** Level with the other 15k run (20% on seed 2) and the original 50k run (20%) on the fixed layouts, and no better than its 240k start (18%). See the buffer finding in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/penalty2_chain/20261109_102942_dqn_320k-penalty2-lr25-buffer50k-seed1-resumed

- **Hypothesis:** Repeat of 320k-penalty2-lr25-buffer50k-resumed (14%) on seed 1: a 50k buffer keeps the model from getting worse with more training, unlike the 15k buffer
- **Change:** 80,000 more steps on 240k-penalty2-lr25's model.zip with its saved replay buffer copied into a 50,000-step buffer, learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1 (resumed from runs/highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip)
- **Result:** mean_reward=15.91 +/- 5.82, mean_steps=35.2/40, crash_rate=25%, mean_speed=29.7m/s, mean_distance=1044m (48 episodes). On the 200 fixed layouts (2026-12-10): crash_rate=14%, mean_speed=29.8m/s, mean_distance=1098m
- **Conclusion:** Partly supported: the farthest of the 7 models scored on the fixed layouts, though within noise of the rest. Its 48-episode score (25%) was far too harsh. The three 50k runs averaged 17% against 20% for the two 15k runs, a gap smaller than scoring noise.

### highway_v0/crash2/penalty2_chain/20261109_111445_dqn_320k-penalty2-lr25-buffer15k-seed2-resumed

- **Hypothesis:** Repeat of 320k-penalty2-lr25-resumed (15k buffer, 24%) on seed 2, to check whether the 50k buffer's 14% was a real gain
- **Change:** 80,000 more steps on 240k-penalty2-lr25's model.zip with its saved 15k replay buffer, learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 2 (resumed from runs/highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip)
- **Result:** mean_reward=15.42 +/- 6.22, mean_steps=34.2/40, crash_rate=29%, mean_speed=29.6m/s, mean_distance=1014m (48 episodes). On the 200 fixed layouts (2026-12-10): crash_rate=20%, mean_speed=29.7m/s, mean_distance=1053m
- **Conclusion:** Same 20% as the seed 1 15k run on the fixed layouts, so the two 15k repeats agree. See the buffer finding in EXPERIMENTS_highway_v0.md.

### highway_v0/crash2/penalty2_chain/20261109_120015_dqn_320k-penalty2-lr25-buffer50k-seed2-resumed

- **Hypothesis:** Repeat of 320k-penalty2-lr25-buffer50k-resumed on seed 2, as for seed 1
- **Change:** As 320k-penalty2-lr25-buffer50k-seed1-resumed, on seed 2. Stopped at about 305k of 320k, so it has no model.zip, replay buffer or run.txt, and train.py didn't log it; this entry was added by hand.
- **Result:** best_model.zip on the 200 fixed layouts (2026-12-10): crash_rate=16%, mean_speed=29.6m/s, mean_distance=1093m
- **Conclusion:** Close to the seed 1 50k run (14%, 1,098 m). Incomplete, so it can't be resumed.

### highway_v0/crash2/penalty2_chain/20261210_143039_dqn_320k-penalty2-lr25-hard30-seed1-resumed

- **Hypothesis:** Starting 30% of training episodes from layouts the 240k model crashed on cuts crashes below the 15k repeats' 20% on seed 1
- **Change:** 80,000 more steps on 240k-penalty2-lr25's model.zip with its saved 15k replay buffer, learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1, with 30% of training episodes starting from the hard layouts the 240k model crashed on (from 1,000 layouts at seeds 1,000,000 and up, leaving out crashes before step 5) (resumed from runs/highway_v0/crash2/penalty2_chain/20261107_161057_dqn_240k-penalty2-lr25-resumed/model.zip). train.py stalled before its final score, so the score below is evaluate.py's over 200 fixed layouts
- **Result:** mean_reward=16.42 +/- 5.14, mean_steps=36.5/40, crash_rate=18%, mean_speed=29.5m/s, mean_distance=1077m (200 episodes)
- **Conclusion:** Not supported: 18% and 1,077 m against the 15k repeat's 20% and 1,070 m on the same seed, and level with the 240k start (18%, 1,083 m), all within noise. Two reasons it may have had little effect: only the last few steps of a hard episode are the critical moment, and continuing from 240k leaves exploration at 5%, so the model rarely tries a different move there. One run.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_165801_dqn_80k-fast-penalty2-lr25-seed1

- **Hypothesis:** A fresh 80k DQN run on highway-fast-v0 with the best highway-v0 settings sets the baseline for the fast env, in about 5 minutes
- **Change:** First run on highway-fast-v0 (3 lanes, 20 cars, 5 frames a second, 40 s episodes), fresh: no normalizing, -2 crash reward, learning_rate 2.5e-4, 15k buffer, seed 1
- **Result:** mean_reward=8.94 +/- 6.27, mean_steps=27.6/40, crash_rate=48%, mean_speed=27.3m/s, mean_distance=754m (48 episodes)
- **Conclusion:** Baseline set. On the 200 fixed layouts it scores 36% crashes and 864 m at 27.0 m/s; the 48-episode 48% above was 12 points too harsh. Trained in 5.4 minutes at about 250 fps, against about 45 minutes on highway-v0.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_171601_dqn_130k-fast-penalty2-lr25-seed1-resumed

- **Hypothesis:** Training 50k more steps on highway-fast-v0 keeps cutting the 80k run's 48% crash rate and raising its 754 m distance
- **Change:** 50,000 more steps on 80k-fast-penalty2-lr25-seed1's model.zip with its saved 15k replay buffer, same learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_165801_dqn_80k-fast-penalty2-lr25-seed1/model.zip)
- **Result:** mean_reward=13.49 +/- 5.83, mean_steps=34.3/40, crash_rate=23%, mean_speed=28.4m/s, mean_distance=973m (48 episodes)
- **Conclusion:** Supported: 28% crashes and 968 m on the 200 fixed layouts, against 36% and 864 m at 80k. Trained in 3.5 minutes.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_172107_dqn_180k-fast-penalty2-lr25-seed1-resumed

- **Hypothesis:** 50k more steps on highway-fast-v0 keeps improving on the 130k run's 23% crash rate and 973 m
- **Change:** 50,000 more steps on 130k-fast-penalty2-lr25-seed1-resumed's model.zip with its saved 15k replay buffer, same learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_171601_dqn_130k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=13.42 +/- 5.50, mean_steps=35.3/40, crash_rate=25%, mean_speed=28.0m/s, mean_distance=989m (48 episodes)
- **Conclusion:** Supported, but slowing: 23% crashes and 1,002 m on the 200 fixed layouts, against 28% and 968 m at 130k (+34 m after +104 m).

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_172956_dqn_230k-fast-penalty2-lr25-seed1-resumed

- **Hypothesis:** 50k more steps on highway-fast-v0 still improves on the 180k run's 23% crash rate and 1,002 m on the 200 fixed layouts, or shows it levelling off
- **Change:** 50,000 more steps on 180k-fast-penalty2-lr25-seed1-resumed's model.zip with its saved 15k replay buffer, same learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_172107_dqn_180k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=14.38 +/- 5.71, mean_steps=35.0/40, crash_rate=27%, mean_speed=29.0m/s, mean_distance=1013m (48 episodes)
- **Conclusion:** Not supported: it got worse. 37% crashes and 959 m on the 200 fixed layouts with best_model.zip, 40% and 950 m with model.zip, both at about 29.1 m/s against 180k's 28.2. It drove faster and crashed more; the 48-episode 27% above hid the drop.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_173610_dqn_340k-fast-penalty2-lr25-seed1-resumed

- **Hypothesis:** Training on to 340k on highway-fast-v0 recovers from the 230k dip (37% crashes, 959 m) and beats 180k's 23% and 1,002 m on the 200 fixed layouts
- **Change:** 110,000 more steps on 230k-fast-penalty2-lr25-seed1-resumed's model.zip with its saved 15k replay buffer, same learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_172956_dqn_230k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=15.47 +/- 5.12, mean_steps=37.2/40, crash_rate=10%, mean_speed=28.7m/s, mean_distance=1069m (48 episodes)
- **Conclusion:** Supported: the dip passed. 16% crashes and 1,040 m on the 200 fixed layouts with best_model.zip, 20% and 1,043 m with model.zip, the best fast-env model so far. Trained in under 8 minutes.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed

- **Hypothesis:** Training on to 500k on highway-fast-v0 improves on the 340k run's 16% crashes and 1,040 m on the 200 fixed layouts
- **Change:** 160,000 more steps on 340k-fast-penalty2-lr25-seed1-resumed's model.zip with its saved 15k replay buffer, same learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_173610_dqn_340k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=14.00 +/- 5.64, mean_steps=34.8/40, crash_rate=27%, mean_speed=28.7m/s, mean_distance=997m (48 episodes)
- **Conclusion:** Not supported, though not a step back either: on the 200 fixed layouts best_model.zip fell to 28% crashes and 993 m, while model.zip scored 16% and 1,065 m, level with the 340k run's 16% and 1,040 m within noise. On 1,000 fresh layouts (seeds 1,000,000 up) model.zip scored 18% and 1,033 m. Its 185 crashes there became the pre-crash starts for the next run. One chain.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-crash5/20261211_155100_dqn_580k-fast-penalty2-lr25-precrash30-seed1

- **Hypothesis:** Starting 30% of training episodes 5 decisions before the 500k model's own crashes cuts its crashes from the held-out pre-crash starts (100%) and on the 200 fixed layouts (model.zip 16%, 1,065 m)
- **Change:** 80,000 more steps on 500k-fast-penalty2-lr25-seed1-resumed's model.zip with its saved 15k replay buffer, same learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1, exploration left at 5%, with 30% of training episodes starting from the 148 training pre-crash starts (5 decisions before crashes on 1,000 layouts at seeds 1,000,000 and up, early crashes included; 37 held out) (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=15.11 +/- 4.69, mean_steps=38.7/40, crash_rate=6%, mean_speed=28.3m/s, mean_distance=1096m (48 episodes)
- **Conclusion:** Supported for best_model.zip, one run: on the 200 fixed layouts 12% crashes and 1,080 m, against the 500k model.zip's 16% and 1,065 m, the best fast-env score so far, but the 4-point drop is only about 1.2 standard errors of the difference, so it could be luck. From the 37 held-out pre-crash starts it crashed 38% (was 100%), and 41% from the 148 it trained on, so it learned to get out of these spots in general, not just the ones it saw. The final model.zip was worse: 24% and 998 m, and 70% held-out against 32% trained-on starts, a sign it had fitted the training starts. Exploration was left at 5%.
- **Correction (2026-12-14):** this run trained with a -5 crash reward, not -2 as written above. Resumed runs then took config.py's default reward instead of their parent's (fixed in train.py). Its distance and crash scores stand; what it changed from the 500k run is pre-crash starts and the crash reward together.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-crash5/20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1

- **Hypothesis:** Raising exploration to 10% while training from pre-crash starts beats the 5% run (best_model.zip 12% crashes, 1,080 m on the 200 fixed layouts; 38% crashed from the 37 held-out pre-crash starts), because the model tries more moves at the moment before a crash
- **Change:** Same as 580k-fast-penalty2-lr25-precrash30-seed1 (80,000 more steps on 500k-fast-penalty2-lr25-seed1-resumed's model.zip with its 15k replay buffer, learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1, 30% of training episodes from the 148 training pre-crash starts) but with exploration_final_eps 10% instead of 5% for the whole run (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=15.09 +/- 5.02, mean_steps=38.3/40, crash_rate=8%, mean_speed=28.5m/s, mean_distance=1092m (48 episodes)
- **Conclusion:** Mixed, one run: on the 200 fixed layouts best_model.zip scored 12% and 1,069 m, level with the 5% run's 12% and 1,080 m, while model.zip scored 9% and 1,071 m against the 5% run's final 24% and 998 m. Held-out pre-crash starts: 43% crashed with best_model.zip, 35% with model.zip (5% run: 38%). Trained-on starts: 31% and 27% (5% run: 41%). More exploration mainly stopped the final model from getting worse. Exploration was raised for every episode, not only pre-crash ones.
- **Correction (2026-12-14):** this run trained with a -5 crash reward, not -2 as written above. Resumed runs then took config.py's default reward instead of their parent's (fixed in train.py). Its distance and crash scores stand; what it changed from the 500k run is pre-crash starts and the crash reward together.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps20-crash5/20261211_165157_dqn_580k-fast-penalty2-lr25-precrash30-eps20-seed1

- **Hypothesis:** Raising exploration to 20% while training from pre-crash starts beats the 5% run (best_model.zip 12% crashes, 1,080 m on the 200 fixed layouts; 38% crashed from the 37 held-out pre-crash starts), because the model tries more moves at the moment before a crash
- **Change:** Same as 580k-fast-penalty2-lr25-precrash30-seed1 (80,000 more steps on 500k-fast-penalty2-lr25-seed1-resumed's model.zip with its 15k replay buffer, learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1, 30% of training episodes from the 148 training pre-crash starts) but with exploration_final_eps 20% instead of 5% for the whole run (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=14.20 +/- 5.56, mean_steps=38.0/40, crash_rate=8%, mean_speed=27.9m/s, mean_distance=1062m (48 episodes)
- **Conclusion:** Supported, one run, within noise: on the 200 fixed layouts model.zip scored 8% and 1,082 m and best_model.zip 9% and 1,074 m, against the 5% run's best 12% and 1,080 m, about 1.3 standard errors of the difference, so it could be luck. Mean speed 28.3 m/s against 28.6. Held-out pre-crash starts: 30% crashed with best_model.zip, 41% with model.zip (5% run: 38%); trained-on 30% and 22% (5% run: 41%). The final model no longer fell apart as at 5%. Exploration was raised for every episode, not only pre-crash ones.
- **Correction (2026-12-14):** this run trained with a -5 crash reward, not -2 as written above. Resumed runs then took config.py's default reward instead of their parent's (fixed in train.py). Its distance and crash scores stand; what it changed from the 500k run is pre-crash starts and the crash reward together.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-crash5/20261211_181851_dqn_740k-fast-penalty2-lr25-precrash30-seed1-resumed

- **Hypothesis:** Training on to 740k shows whether 5% exploration with pre-crash starts keeps improving, levels off or falls back; scored at checkpoints along the way
- **Change:** 160,000 more steps on 580k-fast-penalty2-lr25-precrash30-seed1's model.zip with its 15k replay buffer, same settings: learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1, exploration 5%, 30% of training episodes from the 148 training pre-crash starts (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-crash5/20261211_155100_dqn_580k-fast-penalty2-lr25-precrash30-seed1/model.zip)
- **Result:** mean_reward=15.51 +/- 4.95, mean_steps=38.3/40, crash_rate=8%, mean_speed=28.7m/s, mean_distance=1097m (48 episodes)
- **Conclusion:** Levelled off and stayed noisy, one run: on the 200 fixed layouts the checkpoints scored 20% and 1,022 m at 620k, 16% and 1,056 m at 660k, 16% and 1,050 m at 700k, and model.zip 15% and 1,070 m at 740k; best_model.zip 14% and 1,072 m. No better than the 500k start (16%, 1,065 m). At 5% exploration pre-crash starts gave no lasting gain.
- **Correction (2026-12-14):** this run trained with a -5 crash reward, not -2 as written above. Resumed runs then took config.py's default reward instead of their parent's (fixed in train.py). Its distance and crash scores stand; what it changed from the 500k run is pre-crash starts and the crash reward together.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-crash5/20261211_183530_dqn_740k-fast-penalty2-lr25-precrash30-eps10-seed1-resumed

- **Hypothesis:** Training on to 740k shows whether 10% exploration with pre-crash starts keeps improving, levels off or falls back; scored at checkpoints along the way
- **Change:** 160,000 more steps on 580k-fast-penalty2-lr25-precrash30-eps10-seed1's model.zip with its 15k replay buffer, same settings: learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1, exploration 10%, 30% of training episodes from the 148 training pre-crash starts (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-crash5/20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=14.78 +/- 5.84, mean_steps=37.7/40, crash_rate=10%, mean_speed=28.4m/s, mean_distance=1070m (48 episodes)
- **Conclusion:** Levelled off, one run: on the 200 fixed layouts the checkpoints scored 12% and 1,041 m at 620k, 11% and 1,075 m at 660k, 12% and 1,053 m at 700k, and model.zip 16% and 1,052 m at 740k. best_model.zip scored 9% and 1,085 m, the longest distance so far but within the checkpoints' swing. Crashes average about 12% from 540k on, against about 17% at 5% exploration; distance stays near the 500k start's 1,065 m.
- **Correction (2026-12-14):** this run trained with a -5 crash reward, not -2 as written above. Resumed runs then took config.py's default reward instead of their parent's (fixed in train.py). Its distance and crash scores stand; what it changed from the 500k run is pre-crash starts and the crash reward together.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps20-crash5/20261211_185233_dqn_740k-fast-penalty2-lr25-precrash30-eps20-seed1-resumed

- **Hypothesis:** Training on to 740k shows whether 20% exploration with pre-crash starts keeps improving, levels off or falls back; scored at checkpoints along the way
- **Change:** 160,000 more steps on 580k-fast-penalty2-lr25-precrash30-eps20-seed1's model.zip with its 15k replay buffer, same settings: learning_rate 2.5e-4, no-normalizing -2 crash reward, seed 1, exploration 20%, 30% of training episodes from the 148 training pre-crash starts (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps20-crash5/20261211_165157_dqn_580k-fast-penalty2-lr25-precrash30-eps20-seed1/model.zip)
- **Result:** mean_reward=14.59 +/- 5.32, mean_steps=37.9/40, crash_rate=8%, mean_speed=28.2m/s, mean_distance=1071m (48 episodes)
- **Conclusion:** Levelled off, then slipped, one run: on the 200 fixed layouts the checkpoints scored 9% and 1,078 m at 620k, 10% and 1,072 m at 660k, 17% and 1,048 m at 700k, and model.zip 12% and 1,034 m at 740k, at 27.9 m/s, the slowest. best_model.zip scored 9% and 1,078 m. Crashes average about 11% from 540k on, against about 17% at 5%, but distance doesn't beat the 500k start's 1,065 m.
- **Correction (2026-12-14):** this run trained with a -5 crash reward, not -2 as written above. Resumed runs then took config.py's default reward instead of their parent's (fixed in train.py). Its distance and crash scores stand; what it changed from the 500k run is pre-crash starts and the crash reward together.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-right0/20261214_132731_dqn_660k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed

- **Hypothesis:** Removing the right lane reward (up to 0.1 a step for the rightmost lane) adds distance over 580k-fast-penalty2-lr25-precrash30-eps10-seed1 (model.zip 9% crashes, 1,071 m; best_model.zip 12%, 1,069 m on the 200 fixed layouts), because the model stops holding the right lane behind slower cars
- **Change:** 80,000 more steps on 580k-fast-penalty2-lr25-precrash30-eps10-seed1's model.zip with its 15k replay buffer, right_lane_reward 0 instead of 0.1, otherwise the same: no-normalizing -2 crash reward, 0.4 speed reward, learning_rate 2.5e-4, seed 1, 10% exploration, 30% of training episodes from the 148 training pre-crash starts. The buffer starts with steps scored under the old reward (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-crash5/20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=12.02 +/- 4.83, mean_steps=35.9/40, crash_rate=21%, mean_speed=28.7m/s, mean_distance=1027m (48 episodes)
- **Conclusion:** Not supported, one run: on the 200 fixed layouts model.zip scored 16% and 1,055 m and best_model.zip 21% and 1,025 m, against 9% and 1,071 m at the 580k start and 11% and 1,075 m for the control (the 740k 10% run's 660k checkpoint, same steps with the lane reward kept). It did leave the right lane more, from 47 to 48% of decisions to 36 to 37% (left lane 14 to 15% up to 20 to 25%), but that added crashes, not distance. Speed was unchanged at 28.6 to 28.8 m/s. The replay buffer started with old-reward steps.
- **Correction (2026-12-14):** confounded. It resumed a model trained with a -5 crash reward (see that run's correction), so setting -2 here also lowered the crash reward, not only the change named above. The extra crashes may come from that.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-right0/20261214_135117_dqn_760k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed

- **Hypothesis:** With 100k more steps to relearn its values without the right lane reward, the model recovers to at least the lane-reward control's level (740k 10% run: 11 to 12% crashes, 1,053 to 1,075 m at its 660k to 700k checkpoints) on the 200 fixed layouts
- **Change:** 100,000 more steps on 660k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed's model.zip with its 15k replay buffer, same settings: right_lane_reward 0, no-normalizing -2 crash reward, 0.4 speed reward, learning_rate 2.5e-4, seed 1, 10% exploration, 30% of training episodes from the 148 training pre-crash starts (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-right0/20261214_132731_dqn_660k-fast-penalty2-right0-lr25-precrash30-eps10-seed1-resumed/model.zip)
- **Result:** mean_reward=11.85 +/- 4.96, mean_steps=35.9/40, crash_rate=17%, mean_speed=28.5m/s, mean_distance=1022m (48 episodes)
- **Conclusion:** Partly supported, one run: distance recovered, crashes mostly did. On the 200 fixed layouts the 700k checkpoint scored 14% and 1,080 m, 740k 16% and 1,042 m, model.zip 15% and 1,059 m, best_model.zip 14% and 1,054 m. The lane-reward control's checkpoints at the same steps scored 11 to 16% and 1,052 to 1,075 m. Averaged, distance is level (about 1,059 m against 1,060 m) and crashes about 2 points higher (15% against 13%), within noise. So the 660k drop was mostly relearning or luck, and the right lane reward neither helps nor hurts distance much. Without it the model kept moving out of the right lane: 27 to 33% of decisions there, against 47% with it, at 28.6 to 28.9 m/s.
- **Correction (2026-12-14):** confounded. It resumed a model trained with a -5 crash reward (see that run's correction), so setting -2 here also lowered the crash reward, not only the change named above. The extra crashes may come from that.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-gamma09-eps10/20261214_141013_dqn_740k-fast-penalty2-gamma09-lr25-precrash30-eps10-seed1-resumed

- **Hypothesis:** Gamma 0.9 instead of 0.8 cuts crashes and adds distance over the gamma 0.8 control (740k 10% run: about 13% crashes and 1,060 m across its 620k to 740k checkpoints) on the 200 fixed layouts, because the model counts more of the driving a crash throws away
- **Change:** 160,000 more steps on 580k-fast-penalty2-lr25-precrash30-eps10-seed1's model.zip with its 15k replay buffer, gamma 0.9 instead of 0.8, otherwise the same: no-normalizing -2 crash reward, 0.4 speed and 0.1 right lane reward, learning_rate 2.5e-4, seed 1, 10% exploration, 30% of training episodes from the 148 training pre-crash starts (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-crash5/20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=14.58 +/- 5.44, mean_steps=35.6/40, crash_rate=21%, mean_speed=28.8m/s, mean_distance=1025m (48 episodes)
- **Conclusion:** Not supported, one run: on the 200 fixed layouts the checkpoints scored 22% and 1,027 m at 620k, 18% and 1,058 m at 660k, 16% and 1,057 m at 700k, and model.zip 18% and 1,057 m at 740k, averaging about 18% and 1,050 m against about 13% and 1,055 m for the gamma 0.8 control at the same steps. best_model.zip was a poor pick at 24% and 1,001 m. Crashes were still falling from 620k to 700k, so it may not have finished relearning its values for the new gamma, but it never reached the control.
- **Correction (2026-12-14):** confounded. It resumed a model trained with a -5 crash reward (see that run's correction), so setting -2 here also lowered the crash reward, not only the change named above. The extra crashes may come from that.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-580k-combined-eps10-crash5/20261214_152649_dqn_740k-fast-penalty5-lr25-precrashcomb30-eps10-seed1-resumed

- **Hypothesis:** Training from 410 pre-crash starts (370 from the current model's own crashes plus 40 old ones it still fails) cuts crashes below the run with the 148 old starts (740k 10% exploration run: about 12% crashes and 1,060 m across its 620k to 740k checkpoints) on the 200 fixed layouts, and on the 130 held-out starts
- **Change:** 160,000 more steps on 580k-fast-penalty2-lr25-precrash30-eps10-seed1's model.zip with its 15k replay buffer, pre-crash starts from precrash_combined.json (410 training starts: the 40 of the 500k model's 148 that this model still crashes from, plus 370 from its own crashes on 4,000 layouts at seeds 1,001,000 up; 130 held out) instead of the 500k model's 148, otherwise the same: -5 crash reward kept from its parent, no normalizing, learning_rate 2.5e-4, seed 1, 10% exploration, 30% of episodes from pre-crash starts (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-crash5/20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=14.36 +/- 6.15, mean_steps=37.0/40, crash_rate=10%, mean_speed=28.4m/s, mean_distance=1048m (48 episodes)
- **Conclusion:** Slightly better, within noise, one run: on the 200 fixed layouts the checkpoints scored 6% and 1,103 m at 620k (the farthest so far), 15% and 1,055 m at 660k, 12% and 1,060 m at 700k, and model.zip 10% and 1,085 m at 740k; best_model.zip 11% and 1,068 m. That averages about 11% and 1,076 m, against about 13% and 1,055 m for the run with the 148 old starts at the same steps (also -5 crash, 10% exploration). From the 130 held-out starts: 35 to 37% crashed, against 28 to 39% for the old-starts run, no clear difference.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/eps10-crash5/20261214_154355_dqn_580k-fast-penalty5-lr25-eps10-seed1-resumed

- **Hypothesis:** Exploration and the -5 crash reward alone, without pre-crash starts, cut crashes as much as the pre-crash run with them (580k 10% exploration pre-crash run: model.zip 9% crashes, 1,071 m; best_model.zip 12%, 1,069 m on the 200 fixed layouts), which would mean pre-crash starts aren't needed
- **Change:** 80,000 more steps on 500k-fast-penalty2-lr25-seed1-resumed's model.zip with its 15k replay buffer, 10% exploration and a -5 crash reward instead of 5% and -2, no pre-crash starts; otherwise as the 580k 10% pre-crash run: no normalizing, learning_rate 2.5e-4, seed 1 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/base/20261210_183135_dqn_500k-fast-penalty2-lr25-seed1-resumed/model.zip)
- **Result:** mean_reward=14.73 +/- 4.95, mean_steps=38.6/40, crash_rate=8%, mean_speed=28.1m/s, mean_distance=1086m (48 episodes)
- **Conclusion:** Not supported: exploration and -5 alone did not match pre-crash starts, one run. On the 200 fixed layouts the 540k checkpoint scored 15% and 1,022 m, model.zip 17% and 1,035 m, best_model.zip 12% and 1,065 m, against 12% and 1,049 m, 9% and 1,071 m, and 12% and 1,069 m for the pre-crash run at the same steps, and no better than the 500k start (16%, 1,065 m). From the 500k model's 37 held-out pre-crash starts: 49 to 62% crashed, against 35 to 43% with pre-crash starts. So pre-crash starts did part of the work.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-740k-combined-eps10-crash5/20261214_165248_dqn_900k-fast-penalty5-lr25-precrashcomb2-30-eps10-seed1-resumed

- **Hypothesis:** A second loop of fresh pre-crash starts (from the 740k combined model's own crashes on 4,000 new layouts, plus the earlier starts it still fails) cuts crashes and adds distance over the first loop (740k combined run: about 11% crashes and 1,076 m across its 620k to 740k checkpoints) on the 200 fixed layouts
- **Change:** 160,000 more steps on 740k-fast-penalty5-lr25-precrashcomb30-eps10-seed1-resumed's model.zip with its 15k replay buffer, pre-crash starts from that run's precrash_combined.json (the first loop's training starts it still crashes from, plus its own crashes on 4,000 layouts at seeds 1,005,000 up) instead of the first loop's, otherwise the same: -5 crash reward kept from its parent, no normalizing, learning_rate 2.5e-4, seed 1, 10% exploration, 30% of episodes from pre-crash starts. First run with snapshot starts, 204-episode evals every 20k steps, and best_model.zip picked by distance (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-580k-combined-eps10-crash5/20261214_152649_dqn_740k-fast-penalty5-lr25-precrashcomb30-eps10-seed1-resumed/model.zip)
- **Result:** mean_reward=15.60 +/- 4.06, mean_steps=39.3/40, crash_rate=6%, mean_speed=28.4m/s, mean_distance=1116m (48 episodes)
- **Conclusion:** Not supported: a third loop didn't beat the first, one run. On the 200 fixed layouts the checkpoints from 760k to 880k scored 6 to 16% and 1,052 to 1,112 m, and the 900k checkpoint (also best_model.zip) 4% and 1,119 m, the best 200-layout score so far, but model.zip, 60 steps later, 16% and 1,070 m. On 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 11% and 1,067 m and model.zip 20% and 1,035 m, against 17% and 1,051 m for the 500k base, 10% and 1,064 m after the first loop (580k 10% exploration) and 14% and 1,056 m after the second (740k combined). So the first loop cut crashes, later loops didn't add to it, and distance barely moved. The 200-layout scores flattered the chosen checkpoint (4% against 11% unseen), and checkpoints minutes apart differ by 10 points, so single 200-layout scores can't rank models this close.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-740k-all-eps10-crash5/20261214_181137_dqn_900k-fast-penalty5-lr25-precrashall30-eps10-seed1-resumed

- **Hypothesis:** Keeping every earlier round's training starts, instead of only those the model still fails, stops it forgetting the dropped ones (round 3 crashed on 24 to 31% of dropped starts it had handled) and cuts crashes on 1,000 unseen layouts below round 3's 11% and round 1's 10%
- **Change:** Round 3 again (160,000 more steps on the 740k combined model.zip with its replay buffer, -5 crash, 10% exploration, 30% of episodes from pre-crash starts), but training on all 996 earlier training starts (rounds 1, 2 and 3, from precrash_all.json) instead of round 3's 639 (dropping starts the model had handled) (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-580k-combined-eps10-crash5/20261214_152649_dqn_740k-fast-penalty5-lr25-precrashcomb30-eps10-seed1-resumed/model.zip)
- **Result:** mean_reward=15.42 +/- 3.81, mean_steps=39.2/40, crash_rate=4%, mean_speed=28.3m/s, mean_distance=1109m (48 episodes)
- **Conclusion:** Not supported, one run. Keeping every earlier start cut forgetting of round 1's dropped starts (16% crashed against round 3's 30%; round 2's: 20% against 24%, within noise), but they still drifted from 0%, and on 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 12% and 1,064 m and model.zip 17% and 1,040 m, no better than round 3 (11%, 1,067 m) or round 1 (10%, 1,064 m).

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/20261214_185539_dqn_740k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed

- **Hypothesis:** Lowering the learning rate from 2.5e-4 to 2.5e-5 over the run lets the model settle: checkpoints vary less than the constant-rate run's (580k to 740k on the same starts), and it ends with fewer crashes and more distance on 1,000 unseen layouts than that run (best_model.zip 11%, 1,059 m)
- **Change:** The 580k 10% exploration model.zip trained on to 740k exactly as before (its replay buffer, the 500k model's 148 pre-crash starts in 30% of episodes, -5 crash, 10% exploration), but with the learning rate falling in a straight line from 2.5e-4 to 2.5e-5 over the 160,000 steps instead of staying at 2.5e-4 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-eps10-crash5/20261211_164314_dqn_580k-fast-penalty2-lr25-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=14.96 +/- 4.98, mean_steps=38.5/40, crash_rate=6%, mean_speed=28.2m/s, mean_distance=1084m (48 episodes)
- **Conclusion:** Partly supported, one run. Its final model.zip scored 11% and 1,068 m on 1,000 unseen layouts (seeds 2,000,000 up), as good as its best_model.zip (12%, 1,051 m), while the constant-rate run's model.zip scored 16% and 1,041 m against its best_model.zip's 11% and 1,059 m. So the falling rate made the last step dependable, but no better than the best models so far (10 to 11%, about 1,065 m). On the 200 fixed layouts its checkpoints from 680k to 740k stayed within 8 to 10% and 1,068 to 1,091 m, the constant run's within 8 to 12% and 1,053 to 1,089 m.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5-speed0.6/20261214_194528_dqn_900k-fast-penalty5-speed06-lr25to2.5-precrash30-eps10-seed1-resumed

- **Hypothesis:** Paying more for speed (0.6 at full speed instead of 0.4, against a -5 crash) makes the model take a little more risk for speed and drive farther on 1,000 unseen layouts than the same training at 0.4 (the control), even if it crashes a little more
- **Change:** 160,000 more steps on the falling learning rate run's model.zip (740k) with its replay buffer, the learning rate falling again from 2.5e-4 to 2.5e-5, the 500k model's 148 pre-crash starts in 30% of episodes, -5 crash, 10% exploration, with the full-speed reward raised from 0.4 to 0.6 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/20261214_185539_dqn_740k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed/model.zip)
- **Result:** mean_reward=20.76 +/- 8.69, mean_steps=36.0/40, crash_rate=17%, mean_speed=28.8m/s, mean_distance=1036m (48 episodes)
- **Conclusion:** Partly supported, one run. On 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 14% and 1,072 m at 29.1 m/s and model.zip 15% and 1,057 m at 29.1 m/s, against the control's 13% and 1,065 m at 28.7 m/s and 14% and 1,049 m at 28.8 m/s. The reward moved the balance as intended, 0.3 to 0.4 m/s faster for about 1 point more crashes, and both models went 7 to 8 m farther, but that is within noise.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/20261214_195844_dqn_900k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed

- **Hypothesis:** Control for the 0.6 speed reward run: the same training at the usual 0.4, to separate the reward's effect from 160,000 more steps
- **Change:** 160,000 more steps on the falling learning rate run's model.zip (740k) with its replay buffer, the learning rate falling again from 2.5e-4 to 2.5e-5, the 500k model's 148 pre-crash starts in 30% of episodes, -5 crash, 10% exploration, reward unchanged (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/20261214_185539_dqn_740k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed/model.zip)
- **Result:** mean_reward=14.76 +/- 5.16, mean_steps=38.3/40, crash_rate=10%, mean_speed=28.3m/s, mean_distance=1083m (48 episodes)
- **Conclusion:** Control. On 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 13% and 1,065 m at 28.7 m/s and model.zip 14% and 1,049 m at 28.8 m/s, no better than the model it resumed from (11%, 1,068 m): 160,000 more steps on the same settings didn't help.

### fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5-speed1/20261214_201953_dqn_900k-fast-penalty5-speed1-lr25to2.5-precrash30-eps10-seed1-resumed

- **Hypothesis:** A bigger push for speed (1.0 at full speed instead of 0.4, against a -5 crash) drives farther on 1,000 unseen layouts than the 0.4 control (13%, 1,065 m at 28.7 m/s) and the 0.6 run (14%, 1,072 m at 29.1 m/s): if distance keeps rising with speed, the reward's balance was holding it back
- **Change:** 160,000 more steps on the falling learning rate run's model.zip (740k) with its replay buffer, the learning rate falling again from 2.5e-4 to 2.5e-5, the 500k model's 148 pre-crash starts in 30% of episodes, -5 crash, 10% exploration, with the full-speed reward raised from 0.4 to 1.0 (resumed from runs/fast_highway/crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-lrto2.5-eps10-crash5/20261214_185539_dqn_740k-fast-penalty5-lr25to2.5-precrash30-eps10-seed1-resumed/model.zip)
- **Result:** mean_reward=33.71 +/- 11.84, mean_steps=36.6/40, crash_rate=19%, mean_speed=28.8m/s, mean_distance=1054m (48 episodes)
- **Conclusion:** Not supported, one run. On 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 16% and 1,052 m and model.zip 15% and 1,063 m, both at 29.1 m/s: no faster than the 0.6 run (29.1 m/s, 14 to 15%, 1,057 to 1,072 m) and no farther than the 0.4 control (13 to 14%, 1,049 to 1,065 m). Past 0.6 a bigger speed reward bought only more crashes.

### fast_highway/crash2/20261222_103952_dqn_500k-fast-penalty2-lr25-speeds0to30-seed1

- **Hypothesis:** Letting the car slow below 20 m/s (target speeds 0 to 30 in 5s instead of 20, 25, 30) cuts crashes where every lane is blocked by cars slower than 20 m/s, so from scratch to 500k it crashes less and goes farther on the 1,000 unseen layouts than the base chain's 500k model (17%, 1,051 m)
- **Change:** Target speeds 0, 5, 10, 15, 20, 25, 30 m/s instead of highway-env's 20, 25, 30, from scratch to 500k in one run, otherwise the base chain's settings: -2 crash, no normalizing, learning rate 2.5e-4, seed 1, exploration falling over the first 8k steps
- **Result:** mean_reward=16.38 +/- 3.61, mean_steps=39.1/40, crash_rate=8%, mean_speed=28.5m/s, mean_distance=1115m (48 episodes)
- **Conclusion:** Not supported, one run. On 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 16% and 1,044 m at 28.7 m/s and model.zip 37% and 930 m, against the base chain's 500k model.zip at 17% and 1,051 m. Its evals during training were close to the base chain's at the same steps. It did use the new speeds: on the first 100 unseen layouts it went below 20 m/s in 33 episodes (3% of decisions, down to 5.7 m/s), but crashed just as often (17% there).

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/base/20261222_113548_dqn_1000k-fast-penalty2-lr25-2hz-seed1

- **Hypothesis:** Deciding twice a second gives finer control (react within half a second, change speed or lane sooner), so from scratch to the same 500,000 s of driving it crashes less and goes farther on the 1,000 unseen layouts than the base chain's 500k model at once a second (17%, 1,051 m)
- **Change:** 2 decisions a second instead of 1 (6 physics frames a second, 3 a decision), with everything that counts in steps doubled to keep the same seconds: 1,000,000 steps, 30k buffer, target updates every 100 steps, exploration falling over the first 16k steps, gamma 0.894 (0.8 per second). From scratch in one run, otherwise the base chain's settings: -2 crash, no normalizing, learning rate 2.5e-4, seed 1, target speeds 20, 25, 30
- **Result:** mean_reward=31.26 +/- 11.19, mean_steps=70.7/80, crash_rate=19%, mean_speed=29.2m/s, mean_distance=1034m (48 episodes)
- **Conclusion:** Not clearly supported, one run. On 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 16% and 1,069 m at 29.4 m/s and model.zip 24% and 1,032 m, against the base chain's 500k model.zip at 17% and 1,051 m at 29.0 m/s. Its best model drove a little faster and 18 m farther with the same crash rate, within noise for one run. On the first 100 unseen layouts best_model.zip crashed 8 times (8%, 1,108 m).

### fast_highway/crash2/20261222_151317_dqn_500k-fast-penalty2-lr25-net64-seed1

- **Hypothesis:** If the 256-256 network's size limits the model, a 64-64 network (12 times fewer weights) does clearly worse from scratch to 500k on the 1,000 unseen layouts than the base chain's 500k model (17%, 1,051 m). If it does about as well, network size isn't what holds the model back, and a bigger one is unlikely to help
- **Change:** Hidden layers 64, 64 instead of 256, 256, from scratch to 500k in one run, otherwise the base chain's settings: -2 crash, no normalizing, learning rate 2.5e-4, seed 1, exploration falling over the first 8k steps
- **Result:** mean_reward=11.35 +/- 5.39, mean_steps=35.0/40, crash_rate=29%, mean_speed=27.0m/s, mean_distance=942m (48 episodes)
- **Conclusion:** Supported: the smaller network did clearly worse, so network size matters at least between 64 and 256, one run. On the 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 23% and 939 m at 26.9 m/s and model.zip 33% and 934 m, against the base chain's 500k model.zip at 17% and 1,051 m and other from-scratch 500k runs at 16% and 1,044 to 1,069 m. It doesn't show 256 is too small: only a bigger network can.

### fast_highway/crash2/20261222_155639_dqn_500k-fast-penalty2-lr25-net512x3-seed1

- **Hypothesis:** If the 256-256 network's size limits the model, a bigger network (3 layers of 512, about 7 times the weights) does clearly better from scratch to 500k on the 1,000 unseen layouts than the base chain's 500k model (17%, 1,051 m). If it does about the same, 256-256 is big enough; a 64-64 network did clearly worse (23%, 939 m)
- **Change:** Hidden layers 512, 512, 512 instead of 256, 256, from scratch to 500k in one run, otherwise the base chain's settings: -2 crash, no normalizing, learning rate 2.5e-4, seed 1, exploration falling over the first 8k steps
- **Result:** mean_reward=15.01 +/- 5.74, mean_steps=35.5/40, crash_rate=21%, mean_speed=28.9m/s, mean_distance=1026m (48 episodes)
- **Conclusion:** Not supported: the bigger network did worse, not better, one run. On the 1,000 unseen layouts (seeds 2,000,000 up) best_model.zip scored 28% and 988 m at 29.1 m/s and model.zip 33% and 971 m, against the base chain's 500k model.zip at 17% and 1,051 m. It drove a little faster but crashed much more. With 64-64 at 23% and 939 m, 256-256 looks big enough: network size isn't what holds the model back. A bigger network might need its own learning rate or more steps, so this doesn't show bigger is worse, only that it isn't the missing piece. Trained at 116 steps a second on the CPU against about 275 for 64-64.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/base/20261222_183731_dqn_2000k-fast-penalty2-lr25-2hz-seed1

- **Hypothesis:** The 2-decisions-a-second model was still improving at 1M steps (its test drives were noisy and hadn't levelled off), so another 1M steps (500,000 s more driving) lowers crashes and raises distance on the 1,000 unseen layouts below its best_model.zip's 16% and 1,069 m
- **Change:** 1,000,000 more steps from the 1M model.zip with its 30k replay buffer, settings unchanged (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/base/20261222_113548_dqn_1000k-fast-penalty2-lr25-2hz-seed1/model.zip)
- **Result:** mean_reward=32.25 +/- 9.81, mean_steps=71.6/80, crash_rate=25%, mean_speed=29.5m/s, mean_distance=1056m (48 episodes)
- **Conclusion:** Not supported (one run). On the 1,000 unseen layouts `best_model.zip` (picked at about 1.96M) scored 18% and 1,074 m at 29.5 m/s, `model.zip` 24% and 1,031 m at 29.6 m/s, level with the 1M run's `best_model.zip` (16%, 1,069 m). Its test drives wandered between 900 and 1,061 m through the second 1M and never beat the first half's 1,082 m at 800k.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-eps10-crash5/20261222_195051_dqn_960k-fast-penalty5-lr25-2hz-precrash30-eps10-seed1

- **Hypothesis:** Pre-crash starts do for the 2-decisions-a-second model what round 1 did at 1 a second (17% to 10%): from its best_model.zip (picked at 800k; 16%, 1,069 m), crashes on the 1,000 unseen layouts fall clearly below 16%, and with finer control it ends at or below round 1's 10% and 1,064 m
- **Change:** Round 1 of pre-crash training at 2 decisions a second: 160,000 more steps (80,000 s, as round 1's 80k at 1 a second) from the 1M run's best_model.zip (saved at 800k) with an empty replay buffer (none saved for it), 30% of training episodes from its 154 training pre-crash starts 10 decisions (5 s) before its crashes on layouts 1,000,000 to 1,000,999, exploration 10%, crash reward -5 instead of -2 (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/base/20261222_113548_dqn_1000k-fast-penalty2-lr25-2hz-seed1/best_model.zip)
- **Result:** mean_reward=31.97 +/- 9.96, mean_steps=74.1/80, crash_rate=12%, mean_speed=29.2m/s, mean_distance=1083m (48 episodes)
- **Conclusion:** Supported for distance, one run. On the 1,000 unseen layouts `best_model.zip` (picked at 880k) scored 11% and 1,103 m at 29.3 m/s, `model.zip` 14% and 1,081 m: the farthest RL model so far, about 35 m beyond the best 1 a second models (round 1 10%, 1,064 m; round 3 11%, 1,067 m), with crashes level with them rather than below. On the first 200: 9%, 1,113 m, level in distance with the constant-velocity planner (5.5%, 1,112 m). From the 38 held-out pre-crash starts 32% crashed (`model.zip` 29%), against 100% before. Pre-crash starts cut crashes from 16% to 11%, as at 1 a second; the gain over 1 a second is speed (29.3 against 28.5 m/s).

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/eps10-crash5/20261222_201839_dqn_960k-fast-penalty5-lr25-2hz-eps10-seed1

- **Hypothesis:** Control for the 2-decisions-a-second pre-crash run (11%, 1,103 m): with the same -5 crash and 10% exploration but no pre-crash starts, crashes on the 1,000 unseen layouts stay near the start point's 16% and 1,069 m, so the pre-crash starts did the work
- **Change:** Same as 960k-fast-penalty5-lr25-2hz-precrash30-eps10-seed1 (160,000 more steps from the 1M run's best_model.zip, saved at 800k, with an empty replay buffer; exploration 10%; crash reward -5 instead of -2) but with no pre-crash starts: every episode starts from fresh traffic (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/base/20261222_113548_dqn_1000k-fast-penalty2-lr25-2hz-seed1/best_model.zip)
- **Result:** mean_reward=31.42 +/- 11.54, mean_steps=71.1/80, crash_rate=21%, mean_speed=29.4m/s, mean_distance=1046m (48 episodes)
- **Conclusion:** Supported: the pre-crash starts did the work. Without them, on the 1,000 unseen layouts `best_model.zip` scored 21% and 1,044 m at 29.4 m/s, `model.zip` 24% and 1,038 m: worse than the 800k start (16%, 1,069 m), against 11% and 1,103 m with them. From the 38 held-out pre-crash starts 55% crashed (`model.zip` 37%), against 32% (29%) with them. The -5 crash and 10% exploration alone didn't cut crashes.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-combined-eps10-crash5/20261222_205831_dqn_1280k-fast-penalty5-lr25-2hz-precrashcomb30-eps10-seed1

- **Hypothesis:** A second round of pre-crash starts helps at 2 decisions a second, where the first clearly did (16% to 11%, control 21%): training on round 1's starts plus the round 1 model's own new crashes cuts crashes on the 1,000 unseen layouts below round 1's 11% (best_model.zip) and 14% (model.zip), and goes past 1,103 m
- **Change:** Round 2 of pre-crash starts at 2 decisions a second: 320,000 more steps (160,000 s, as round 2's 160k at 1 a second) on round 1's model.zip with its replay buffer, 30% of episodes from precrash_combined.json: all 154 round 1 training starts kept (not only those it still fails, so it can't forget the rest) plus 442 from its own crashes on 4,000 layouts at seeds 1,001,000 to 1,004,999, 596 in all (148 held out). Otherwise the same: -5 crash, 10% exploration (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-eps10-crash5/20261222_195051_dqn_960k-fast-penalty5-lr25-2hz-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=31.84 +/- 11.04, mean_steps=71.8/80, crash_rate=19%, mean_speed=29.5m/s, mean_distance=1057m (48 episodes)
- **Conclusion:** Not supported (one run): worse than round 1. On the 1,000 unseen layouts `best_model.zip` scored 17% and 1,073 m at 29.5 m/s, `model.zip` 16% and 1,068 m, against round 1's 11% and 1,103 m (`model.zip` 14%, 1,081 m). From the 148 held-out starts 24% crashed (`model.zip` 26%); 110 of those came from round 1's own crashes, so it got better at that kind of start while getting worse overall, as round 2 did at 1 a second (10% to 14%). Each start was drawn about 3.5 times in training (about 2,100 pre-crash episodes over 596 starts), against about 7 in round 1.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-gamma0949-eps10-crash5/20261222_223927_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-gamma09-seed1

- **Hypothesis:** Caring further ahead lets the model brake for slowing traffic in time: continuing round 1 at 2 decisions a second with gamma 0.9 per second (0.949 a decision) instead of 0.8 crashes less on the 1,000 unseen layouts than round 1 (best_model.zip 11%, 1,103 m; model.zip 14%, 1,081 m)
- **Change:** 160,000 more steps on round 1's model.zip with its replay buffer, on the same 154 pre-crash starts, with gamma 0.949 a decision (0.9 per second) instead of 0.894 (0.8 per second); otherwise the same: -5 crash, 10% exploration, 30% of episodes from pre-crash starts, learning rate 2.5e-4 (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-eps10-crash5/20261222_195051_dqn_960k-fast-penalty5-lr25-2hz-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=32.01 +/- 8.83, mean_steps=75.7/80, crash_rate=15%, mean_speed=28.9m/s, mean_distance=1095m (48 episodes)
- **Conclusion:** Not supported (one run): level with round 1. On the 1,000 unseen layouts `best_model.zip` (picked at 1.04M) scored 16% and 1,083 m at 29.4 m/s, `model.zip` 12% and 1,101 m at 29.3 m/s, against round 1's 11% and 1,103 m (`model.zip` 14%, 1,081 m): each run has one model near 11 to 12% and 1,100 m and one worse. Held-out starts: 32% crashed (`model.zip` 24%), against round 1's 32% (29%). Its test drives were steadier (1,086 to 1,099 m after the first), and the switch caused no dip. 160k steps may be short for the values to adjust, and it also had 160k more steps on the same starts.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-gamma0949-eps10-crash5/20261222_230207_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-gamma09-seed1

- **Hypothesis:** The gamma 0.9 run was still adjusting to the longer horizon at 1.12M: 160k more steps on the same settings take it clearly past round 1 (11%, 1,103 m) on the 1,000 unseen layouts
- **Change:** 160,000 more steps on 1120k-fast-penalty5-lr25-2hz-precrash30-eps10-gamma09-seed1's model.zip with its replay buffer, settings unchanged: gamma 0.949, same 154 pre-crash starts at 30%, -5 crash, 10% exploration (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-gamma0949-eps10-crash5/20261222_223927_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-gamma09-seed1/model.zip)
- **Result:** mean_reward=30.66 +/- 11.23, mean_steps=70.6/80, crash_rate=23%, mean_speed=29.6m/s, mean_distance=1044m (48 episodes)
- **Conclusion:** Not supported (one run): no change. On the 1,000 unseen layouts `best_model.zip` scored 16% and 1,087 m at 29.5 m/s, `model.zip` 12% and 1,100 m, the same as at 1.12M (16%, 1,083 m; 12%, 1,101 m) and level with round 1 (11%, 1,103 m). Held-out starts: 32% crashed (`model.zip` 29%). Its test drives were less steady this time (995 to 1,067 m). So gamma 0.9 wasn't still adjusting; it just doesn't help here.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash50-1000k-eps10-crash5/20261223_104322_dqn_960k-fast-penalty5-lr25-2hz-precrash50-eps10-seed1

- **Hypothesis:** Each pre-crash start gets too little practice at 30%: starting 50% of episodes from them (each start drawn about 12 times instead of 7) cuts crashes on the 1,000 unseen layouts below round 1's 11% (best_model.zip) and 14% (model.zip)
- **Change:** Round 1 at 2 decisions a second again, with 50% of training episodes from the 154 pre-crash starts instead of 30%; otherwise the same: 160,000 more steps from the 1M run's best_model.zip (saved at 800k) with an empty replay buffer, -5 crash, 10% exploration, gamma 0.894 (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/base/20261222_113548_dqn_1000k-fast-penalty2-lr25-2hz-seed1/best_model.zip)
- **Result:** mean_reward=31.33 +/- 9.79, mean_steps=73.9/80, crash_rate=15%, mean_speed=29.1m/s, mean_distance=1076m (48 episodes)
- **Conclusion:** Not supported (one run): no better than 30%. On the 1,000 unseen layouts `best_model.zip` scored 15% and 1,077 m at 29.3 m/s, `model.zip` 14% and 1,078 m, against round 1's 11% and 1,103 m (`model.zip` 14%, 1,081 m) and the 0% control's 21% and 1,044 m. It did best of the three on the 38 held-out starts (21% crashed with both models, against 32% and 29%). About 1,900 pre-crash episodes, so each start was drawn about 12 times. More practice made it better at pre-crash moments but not at driving overall, as round 2 did.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-speeds10-30-eps10-speeds10-15-20-25-30-crash5/20261223_120753_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1

- **Hypothesis:** Being able to slow below 20 m/s lets the model get out of traps behind slow cars: continuing round 1 at 2 decisions a second with target speeds 10, 15, 20, 25, 30 instead of 20, 25, 30, on pre-crash starts from its own crashes at those speeds, cuts crashes on the 1,000 unseen layouts below round 1's 11% (best_model.zip) and 14% (model.zip) without losing much distance from 1,103 m
- **Change:** Target speeds 10, 15, 20, 25, 30 instead of 20, 25, 30: 160,000 more steps on round 1's model.zip with its replay buffer, 30% of episodes from precrash_speeds10-30.json (110 training starts from round 1's own crashes at the new speeds on layouts 1,005,000 to 1,005,999, 5 s before each), otherwise the same: -5 crash, 10% exploration, gamma 0.894 (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-eps10-crash5/20261222_195051_dqn_960k-fast-penalty5-lr25-2hz-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=32.78 +/- 9.63, mean_steps=74.6/80, crash_rate=10%, mean_speed=29.2m/s, mean_distance=1090m (48 episodes)
- **Conclusion:** Not clearly supported (one run): level with round 1. On the 1,000 unseen layouts `best_model.zip` (picked at 1.08M) scored 10% and 1,110 m at 29.3 m/s, `model.zip` 16% and 1,070 m, against round 1's 11% and 1,103 m (`model.zip` 14%, 1,081 m). It learned to use the low speeds, sparingly: on the first 100 unseen layouts its target was below 20 m/s on about 1% of decisions, in 16 of 100 episodes, and it chose SLOWER at 20 on 15 to 35% of decisions there. Held-out starts (its own crashes at the new speeds, which round 1 always crashed from): 18% crashed (`model.zip` 25%). Resumed, so a model trained from scratch with these speeds might use them more. Round 1 driven with speeds 10 to 30 and no retraining scored the same on the 1,000 (`best_model.zip` 10%, 1,103 m; `model.zip` 14%, 1,085 m), so the fine-tune added nothing overall.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-teach104-eps10-speeds10-15-20-25-30-crash5/20261223_134729_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-teach104-seed1

- **Hypothesis:** Being shown the right moves fixes what trial and error didn't: training the speeds 10-30 model on 1,796 keyboard-corrected decisions from 104 of its own crashes (DQfD margin loss), alongside pre-crash starts from those crashes, cuts crashes on the 1,000 unseen layouts below the same training without corrections, and below the model's own 10% (best_model.zip) and 16% (model.zip), and cuts crashes from its 28 held-out crash starts that weren't corrected
- **Change:** 160,000 more steps on the speeds 10-30 model's model.zip with its replay buffer, 30% of episodes from its own 113 pre-crash starts (layouts 1,006,000 up), plus the DQfD margin loss on 1,796 decisions from 104 keyboard-corrected crashes (4 per batch, margin 0.8, weight 1). Otherwise the same: speeds 10, 15, 20, 25, 30, -5 crash, 10% exploration (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-speeds10-30-eps10-speeds10-15-20-25-30-crash5/20261223_120753_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1/model.zip)
- **Result:** mean_reward=29.14 +/- 9.09, mean_steps=73.8/80, crash_rate=15%, mean_speed=28.9m/s, mean_distance=1067m (48 episodes)
- **Conclusion:** Not supported (one run): the corrections made it worse than the same training without them. On the 1,000 unseen layouts `best_model.zip` scored 9% and 1,094 m at 28.7 m/s, `model.zip` 11% and 1,098 m at 29.0 m/s, against the control's 5% and 1,126 m (7%, 1,113 m). Held-out starts (not corrected): 14% crashed (`model.zip` 7%), against the control's 11% (18%). It learned the moves (teacher agreement rose from about 62% to 94 to 98%) and drove a little slower, but its test drives got worse through training (9% crashes at 1.16M, 20% at 1.28M) while the control's didn't. 1,796 decisions drawn about 350 times each may have been memorised at the cost of normal driving.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-eps10-speeds10-15-20-25-30-crash5/20261223_140251_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1

- **Hypothesis:** Control for the corrections run: the same 160k steps with pre-crash starts from the speeds 10-30 model's 113 crashes but no corrections. If it scores like the corrections run, the practice did the work, not the corrections
- **Change:** Same as 1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-teach104-seed1 (160,000 more steps on the speeds 10-30 model's model.zip with its replay buffer, 30% of episodes from its 113 pre-crash starts, speeds 10 to 30, -5 crash, 10% exploration) but without the corrections (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-speeds10-30-eps10-speeds10-15-20-25-30-crash5/20261223_120753_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1/model.zip)
- **Result:** mean_reward=33.32 +/- 8.67, mean_steps=76.0/80, crash_rate=8%, mean_speed=29.1m/s, mean_distance=1106m (48 episodes)
- **Conclusion:** Supported, and the best RL model so far (one run). On the 1,000 unseen layouts `best_model.zip` scored 5% and 1,126 m at 29.2 m/s, `model.zip` 7% and 1,113 m at 29.3 m/s, against the model it continued (10%, 1,110 m; 16%, 1,070 m) and the corrections run (9%, 1,094 m; 11%, 1,098 m). First 200: 4% and 1,129 m, ahead of the constant-velocity planner (5.5%, 1,112 m). Both of its models are far below every earlier one, so it isn't a lucky pick. Why this practice round worked when round 2 didn't is untested: it trained on a small set of the model's own fresh crashes (113) for 160k steps, where round 2 used 596 old and new starts for 320k. One seed.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-eps10-speeds10-15-20-25-30-crash5/20261223_150514_dqn_1440k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1

- **Hypothesis:** The speeds 10-30 model was still improving at 1.28M (5%, 1,126 m; model.zip 7%, 1,113 m): 160k more steps on the same 113 starts lower crashes or raise distance further on the 1,000 unseen layouts
- **Change:** 160,000 more steps on 1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1's model.zip with its replay buffer, settings unchanged: the same 113 pre-crash starts at 30%, speeds 10 to 30, -5 crash, 10% exploration (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-eps10-speeds10-15-20-25-30-crash5/20261223_140251_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1/model.zip)
- **Result:** mean_reward=31.04 +/- 12.63, mean_steps=69.9/80, crash_rate=17%, mean_speed=29.4m/s, mean_distance=1029m (48 episodes)
- **Conclusion:** Not supported (one run): much worse. On the 1,000 unseen layouts `best_model.zip` scored 15% and 1,078 m, `model.zip` 31% and 991 m, against 5% and 1,126 m (7%, 1,113 m) at 1.28M. 5 of 28 held-out starts crashed (`model.zip` 11). Practising the same 113 starts for another 160k undid the gain, as more practice on the same starts did at 1 a second.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-1001k-eps10-crash5/20261223_152004_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-fresh99-seed1

- **Hypothesis:** Speed control, step A: the same as the speeds 10-30 run (round 1 + 160k on about 110 of round 1's own fresh crashes) but at speeds 20-30. Paired with step B, it tests whether the speeds or the two fresh-crash rounds made the 5% model
- **Change:** 160,000 more steps on round 1's model.zip with its replay buffer, 30% of episodes from 99 of round 1's own crashes at speeds 20-30 (layouts 1,001,000 to 1,001,999, from precrash_1001k.json), speeds 20, 25, 30 kept; otherwise as the speeds 10-30 run: -5 crash, 10% exploration (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1000k-eps10-crash5/20261222_195051_dqn_960k-fast-penalty5-lr25-2hz-precrash30-eps10-seed1/model.zip)
- **Result:** mean_reward=31.47 +/- 10.20, mean_steps=72.9/80, crash_rate=17%, mean_speed=29.4m/s, mean_distance=1071m (48 episodes)
- **Conclusion:** Level with its speeds 10 to 30 match (one run). On the 1,000 unseen layouts `best_model.zip` 14% and 1,094 m, `model.zip` 12% and 1,101 m, against 10% and 1,110 m (16%, 1,070 m) for the same round at speeds 10 to 30. It then crashed on 12% of layouts 1,006,000 to 1,006,999, giving 96 training starts for step B.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-eps10-crash5/20261223_153919_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-fresh-seed1

- **Hypothesis:** Speed control, step B: the same as the 5% model's run (160k on the previous model's own fresh crashes on layouts 1,006,000 to 1,006,999) but at speeds 20-30. If it also reaches about 5 to 7% on the 1,000 unseen layouts, the two fresh-crash rounds did it, not the lower speeds
- **Change:** 160,000 more steps on step A's model.zip with its replay buffer, 30% of episodes from step A's own crashes on layouts 1,006,000 to 1,006,999, speeds 20, 25, 30; otherwise as the 5% model's run: -5 crash, 10% exploration (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-1001k-eps10-crash5/20261223_152004_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-fresh99-seed1/model.zip)
- **Result:** mean_reward=33.42 +/- 8.74, mean_steps=75.6/80, crash_rate=12%, mean_speed=29.3m/s, mean_distance=1108m (48 episodes)
- **Conclusion:** Supported (one run each): the lower speeds, not the two fresh-crash rounds, made the 5% model. At speeds 20 to 30 the same second round scored 14% and 1,082 m (`model.zip` 19%, 1,062 m) on the 1,000 unseen layouts, against 5% and 1,126 m (7%, 1,113 m) at speeds 10 to 30. Its test drives swung between 14% and 35% crashes. Only one seed each, and training swings a lot, so a repeat of the speeds 10 to 30 round would make this firmer.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1280k-eps10-speeds10-15-20-25-30-crash5/20261223_160740_dqn_1440k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-round3-seed1

- **Hypothesis:** One more practice round on the 5% model's own fresh crashes (the recipe that made it) lowers crashes further on the 1,000 unseen layouts below its 5% (best_model.zip) and 7% (model.zip)
- **Change:** 160,000 more steps on the 5% model's model.zip with its replay buffer, 30% of episodes from its own crashes on 2,000 new layouts (1,007,000 to 1,008,999) instead of the previous model's 113; otherwise the same: speeds 10 to 30, -5 crash, 10% exploration (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-eps10-speeds10-15-20-25-30-crash5/20261223_140251_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1/model.zip)
- **Result:** mean_reward=32.08 +/- 9.43, mean_steps=74.4/80, crash_rate=15%, mean_speed=29.1m/s, mean_distance=1081m (48 episodes)
- **Conclusion:** Not supported (one run): worse than the 5% model it continued. On the 1,000 unseen layouts `best_model.zip` scored 14% and 1,092 m, `model.zip` 11% and 1,111 m, against 5% and 1,126 m (7%, 1,113 m). From its 29 held-out starts 55% crashed (`model.zip` 31%). The 5% model crashed on 7% of the 2,000 collection layouts (1,110 m), so its own level held up there. Every run continued from the 5% model has scored worse, so it may sit at a high point of swinging training rather than a level more training builds on.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-eps10-speeds10-15-20-25-30-crash5/20261223_164958_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed2

- **Hypothesis:** The 5% model's round (5%, 1,126 m; model.zip 7%, 1,113 m) is typical, not a lucky draw: the same round with seed 2 also scores well below 10% on the 1,000 unseen layouts
- **Change:** Seed repeat of 1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1: the same 160,000 steps on the speeds 10-30 model's model.zip with its replay buffer and the same 113 pre-crash starts at 30%, speeds 10 to 30, -5 crash, 10% exploration, but seed 2 instead of 1 (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-speeds10-30-eps10-speeds10-15-20-25-30-crash5/20261223_120753_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1/model.zip)
- **Result:** mean_reward=33.64 +/- 8.19, mean_steps=75.9/80, crash_rate=8%, mean_speed=29.2m/s, mean_distance=1107m (48 episodes)
- **Conclusion:** Not supported: the 5% round doesn't repeat. With seed 2 the same round scored 15% and 1,086 m (`model.zip` 19%, 1,061 m) on the 1,000 unseen layouts, against 5% and 1,126 m (7%, 1,113 m) with seed 1; 4 and 5 of 28 held-out starts crashed (seed 1: 3 and 5). Its test drives ran 17 to 29%. So the 5% model was a lucky run; the round's typical result is near 15%, no better than the step before it (10%, `model.zip` 16%). The speeds 20 to 30 comparison (14%) now looks like the same typical level, so it no longer shows the lower speeds helped.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-lrto2.5-eps10-speeds10-15-20-25-30-crash5/20261223_192141_dqn_1280k-fast-penalty5-lr25to2.5-2hz-precrash30-eps10-speeds10to30-seed1

- **Hypothesis:** A learning rate falling from 2.5e-4 to 2.5e-5 over the round stops the swinging that made the same round score 5% with seed 1 and 15% with seed 2: both seeds land close together, and model.zip is as good as best_model.zip on the 1,000 unseen layouts
- **Change:** The 5% model's round (160,000 steps on the speeds 10-30 model's model.zip with its replay buffer, the same 113 pre-crash starts at 30%, speeds 10 to 30, -5 crash, 10% exploration) with the learning rate falling in a straight line from 2.5e-4 to 2.5e-5 instead of staying at 2.5e-4; seed 1 (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-speeds10-30-eps10-speeds10-15-20-25-30-crash5/20261223_120753_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1/model.zip)
- **Result:** mean_reward=33.80 +/- 9.93, mean_steps=74.9/80, crash_rate=8%, mean_speed=29.4m/s, mean_distance=1101m (48 episodes)
- **Conclusion:** Partly supported (one of a pair; see seed 2). Seed 1: `best_model.zip` 12% and 1,097 m, `model.zip` 13% and 1,096 m. Seed 2: 10% and 1,110 m, `model.zip` 9% and 1,112 m (all on the 1,000 unseen layouts). The constant-rate pair scored 5% and 15% (`model.zip` 7% and 19%). The falling rate brought the seeds within 3 points and made `model.zip` as good as `best_model.zip`, but no better than round 1 at 2 decisions a second (11%, 1,103 m). Held out: 8 of 28 crashed for both models.

### fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-1120k-lrto2.5-eps10-speeds10-15-20-25-30-crash5/20261223_193615_dqn_1280k-fast-penalty5-lr25to2.5-2hz-precrash30-eps10-speeds10to30-seed2

- **Hypothesis:** A learning rate falling from 2.5e-4 to 2.5e-5 over the round stops the swinging that made the same round score 5% with seed 1 and 15% with seed 2: both seeds land close together, and model.zip is as good as best_model.zip on the 1,000 unseen layouts
- **Change:** The 5% model's round (160,000 steps on the speeds 10-30 model's model.zip with its replay buffer, the same 113 pre-crash starts at 30%, speeds 10 to 30, -5 crash, 10% exploration) with the learning rate falling in a straight line from 2.5e-4 to 2.5e-5 instead of staying at 2.5e-4; seed 2 (resumed from runs/fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-speeds10-30-eps10-speeds10-15-20-25-30-crash5/20261223_120753_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1/model.zip)
- **Result:** mean_reward=34.38 +/- 8.12, mean_steps=76.4/80, crash_rate=6%, mean_speed=29.3m/s, mean_distance=1121m (48 episodes)
- **Conclusion:** Partly supported (one of a pair; see seed 1). Seed 1: `best_model.zip` 12% and 1,097 m, `model.zip` 13% and 1,096 m. Seed 2: 10% and 1,110 m, `model.zip` 9% and 1,112 m (all on the 1,000 unseen layouts). The constant-rate pair scored 5% and 15% (`model.zip` 7% and 19%). Held out: 5 and 8 of 28 crashed. Settled, but at round 1's level.
