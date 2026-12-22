# Training from pre-crash starts

2026-12-11 · highway-fast-v0, 40 s episodes, DQN

Starting 30% of training episodes 5 decisions before the model's own crashes
taught it to get out of most of them. From 37 crash situations it never trained
on, it went from crashing every time to crashing 38% of the time. On the 200
fixed layouts, crashes fell from 16% to about 11 to 12% on average, but only with
exploration raised to 10% or 20%. Distance did not improve: it stayed near
1,065 m, because the model drove slightly slower. All runs levelled off by
about 580k steps. Each setting is one run on one seed.

**Correction (2026-12-14):** every pre-crash run here trained with a -5 crash
reward, not the -2 of the 500k model it resumed. Resumed runs then took
config.py's default reward instead of their parent's (since fixed). So the
drop in crashes came from pre-crash starts and a harsher crash reward together,
and this write-up can't say how much each did. The 5%, 10% and 20% exploration
runs all used -5, so comparing them with each other is fair.

## Hypothesis

Training the 500k model from just before its own crashes teaches it to get out
of those situations. That should lower its crash rate from held-out pre-crash
starts (100% before) and on the 200 fixed layouts (16%, 1,065 m before).

### Why we expected it to work

The earlier hard-layout run (highway-v0, `320k-penalty2-lr25-hard30-seed1-resumed`)
started 30% of training episodes from layouts the model had crashed on. It
scored 18% crashes and 1,077 m. The runs it was compared with scored 20% and
1,070 m, and 18% and 1,083 m, so it made no real difference. We put that down
to two things:

1. **The crash was a small part of each episode.** A hard layout restarts the
   whole 40-decision episode, but only the few decisions before the crash
   matter. The model might not even reach the same situation, because the
   traffic reacts to what it does.
2. **The model explored very little.** A resumed run picks a random move only
   5% of the time, so it rarely tried anything different at the key moment.

Pre-crash starts fix the first problem: each episode starts right before the
crash, in exactly the same traffic. This run left exploration at 5% on purpose,
to test the start point on its own.

## Method

### Building the starts

1. Score the 500k model (`model.zip`) on 1,000 layouts, seeds 1,000,000 to
   1,000,999. These are separate from the 200 layouts used for scoring
   (seeds 0 to 199). It crashed 18% of the time, which gave 185 crashes.
2. Save a start for each crash: the layout seed, the model's actions up to the
   crash, and a start step 5 decisions before the crash
   (`start_step = max(crash_step - 5, 0)`).
3. Split the starts once, with a fixed seed: 148 for training and 37 held out.
   Held-out starts are never trained on.

Example entry in `precrash.json`:

```json
{"layout": 1000006, "crash_step": 33, "start_step": 28,
 "actions": [3, 3, 3, 3, 1, 1, 3, 3, 4, 0, 3, 1, 2, 4, 4, 1, 2, 2, 2, 2, 4, 0, 2, 4, 0, 2, 1, 1, 1, 1, 1, 3, 4]}
```

Actions are 0 left lane, 1 idle, 2 right lane, 3 faster, 4 slower.

### Getting back to the same moment

The seed fixes only the starting traffic. Where the cars are at step 28
depends on what our car did, because other cars react to it. So a start resets
to the layout and replays the saved actions up to `start_step`, and the model
drives from there. highway-env is deterministic, so this reaches exactly the
same traffic. The 500k model crashed from all 185 replayed starts, which
confirms it. This is the same idea as restarting from points along a recorded
run (Salimans & Chen 2018, Montezuma's Revenge from a single demonstration).

### Early crashes

The first version left out crashes before step 5, assuming the car started
too close to another to do anything. We watched all 33 of them, and every one
could have been avoided, so they are included. Their starts begin at step 0,
with no lead-up. 29 are in the training set and 7 are held out.

### Training

| Setting | Value |
|---|---|
| Resumed from | 500k `model.zip`, with its 15k replay buffer |
| Steps | 80,000 (500k to 580k), 469 s |
| Episodes from pre-crash starts | 30%, from the 148 training starts only |
| Exploration | 5%, unchanged |
| Learning rate | 2.5e-4 |
| Reward | no normalizing, -5 crash (the 500k model trained at -2; see the correction) |
| Seed | 1 |

Run folder: `runs/fast_highway/raw_crash2/fast-penalty2-lr25-seed1_chain/precrash30-500k-crash5/20261211_155100_dqn_580k-fast-penalty2-lr25-precrash30-seed1`

## Results

### 200 fixed layouts, driving from step 0

| Model | Crash rate | Distance | Mean speed |
|---|---|---|---|
| **580k `best_model.zip`** | **12%** | **1,080 m** | 28.6 m/s |
| 500k `model.zip` (before) | 16% | 1,065 m | 28.8 m/s |
| 340k `best_model.zip` | 16% | 1,040 m | 28.9 m/s |
| 580k `model.zip` (final) | 24% | 998 m | 28.6 m/s |

The 4-point drop is only about 1.2 standard errors of the difference between
two 200-episode scores, so on its own it could be luck. The longer runs below
show it did not last at 5% exploration.

### Pre-crash starts

| Model | Held-out (37) | Trained on (148) |
|---|---|---|
| 500k `model.zip` (before) | 100% crashed | 100% crashed |
| **580k `best_model.zip`** | **38% crashed** | 41% crashed |
| 580k `model.zip` (final) | 70% crashed | 32% crashed |

- **`best_model.zip` learned something general.** It does as well on spots it
  never saw as on spots it trained on.
- **The final `model.zip` partly memorised its training starts.** It does
  best on them but much worse on held-out starts and on the 200 layouts.
  Choosing the checkpoint by mid-training evals mattered here.

## What the videos show

Each start was filmed for both models. The two models play the same replayed
lead-up, then each drives on its own. The side-by-side videos are in the run
folder's `compare_heldout/` and `compare_train/`. Each folder has one video
per start, plus `all.mp4` with every start back to back.

Where the videos are, in a run's folder:

| Folder | Who drives | Made by |
|---|---|---|
| `precrash/train`, `precrash/heldout` | The run's own model, from its own crashes: it always crashes again | `evaluate.py --save-precrash` |
| `tested_on_<run>/train`, `/heldout` | The run's model, from the starts `<run>` made | `evaluate.py --precrash <run>/precrash.json --record all` |
| `compare_train`, `compare_heldout` | Both side by side: the model that crashed, then the trained one | `compare_videos.py` |

What `best_model.zip` did compared with the 500k model:

| Outcome | Held-out (37) | Trained on (148) |
|---|---|---|
| Avoided the crash | 23 | 88 |
| Crashed at the same step | 10 | 34 |
| Crashed later | 4 | 21 |
| Crashed earlier | 0 | 5 |
| No-lead-up starts that crashed | 3 of 7 | 18 of 29 |
| Starts with a lead-up that crashed | 11 of 30 | 42 of 119 |

- **Early crashes are the hardest.** The model still crashed from 18 of the 29
  it trained on, though these were judged avoidable.
- **In 5 trained-on starts it made things worse**, crashing 1 to 3 decisions
  sooner than the 500k model: layouts 1000218, 1000333, 1000455, 1000552 and 1000933.
- **Example, layout 1000071** (no lead-up): with a car 22 m ahead in its lane,
  the 500k model chose FASTER at decision 1 and crashed at step 2. The 580k
  model chose IDLE and drove all 40 steps.

## More exploration and longer training

The 5% run's gain could have been luck, and the hard-layout run suggested the
model explored too little near crashes. So two more runs repeated the 580k run
with exploration at 10% and 20%, for every episode, not only pre-crash ones.
Then all three continued to 740k with the same settings, scored at checkpoints.

### 200 fixed layouts along each run (crash rate / distance)

| Steps | 5% exploration | 10% | 20% |
|---|---|---|---|
| 500k (start) | 16% / 1,065 m | 16% / 1,065 m | 16% / 1,065 m |
| 540k | 16% / 1,049 m | 12% / 1,049 m | 12% / 1,048 m |
| 580k | 24% / 998 m | 9% / 1,071 m | 8% / 1,082 m |
| 620k | 20% / 1,022 m | 12% / 1,041 m | 9% / 1,078 m |
| 660k | 16% / 1,056 m | 11% / 1,075 m | 10% / 1,072 m |
| 700k | 16% / 1,050 m | 12% / 1,053 m | 17% / 1,048 m |
| 740k | 15% / 1,070 m | 16% / 1,052 m | 12% / 1,034 m |
| `best_model.zip`, 580k–740k | 14% / 1,072 m | 9% / 1,085 m | 9% / 1,078 m |

Rows 540k to 740k are checkpoints and `model.zip` files, not `best_model.zip`.
The 580k `best_model.zip` scores were 12% / 1,080 m, 12% / 1,069 m and
9% / 1,074 m.

- **More exploration lowered crashes.** From 540k to 740k, crashes averaged
  about 17% at 5%, 12% at 10% and 11% at 20%. Six checkpoints a run make this
  firmer than one end point, though they come from one seed each.
- **Distance did not improve.** Nearly every score sits between 1,035 and
  1,085 m, around the 500k start's 1,065 m. Speed fell slightly with more
  exploration, to 27.9 to 28.5 m/s at 20%, cancelling out the fewer crashes.
- **All three levelled off by about 580k.** After that, scores swing by about
  ±4 points from checkpoint to checkpoint, as much as the gaps between settings.
- **At 5% the final model no longer fell apart for good.** Its 24% at 580k
  recovered to 15 to 16%, but never beat the start.
- **Held-out pre-crash starts at 580k:** 38% crashed at 5%, 43% at 10% and 30%
  at 20% (`best_model.zip`). With 37 starts, each is worth about 3 points, too
  few to separate these.

## Caveats

- **One run per setting, one seed.** Single DQN runs have varied widely before,
  from 17% to 49% crashes with identical settings.
- **Exploration was raised everywhere.** These runs don't show whether the gain
  comes from exploring near crashes or in ordinary driving.
- **The held-out starts are similar to the training ones.** They come from the
  same 1,000 layouts and the same 500k model. The 200 fixed layouts remain the
  main score.
- **The starts only fit the current env settings.** Changing the frame rate,
  traffic or lanes means rebuilding `precrash.json`. Changing the reward does not.

## Next steps

1. **Repeat 5% and 20% on other seeds** to see whether the drop from about 17%
   to 11% crashes holds.
2. **Explore more only near crashes**: 20% for the first 5 decisions after a
   pre-crash start takes over, 5% elsewhere. This needs a small DQN subclass
   that sets exploration per env.
3. **Reward distance** if the goal is distance, since fewer crashes alone did
   not add any.
4. **Randomise the lead**, starting 3 to 10 decisions before the crash, or move
   the start further back as the model improves.
5. **Repeat the loop**: build new pre-crash starts from a newer model's own
   crashes and train on those.
