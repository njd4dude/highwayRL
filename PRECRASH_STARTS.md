# Training from pre-crash starts

2026-12-11 · highway-fast-v0, 40 s episodes, DQN

Starting 30% of training episodes 5 decisions before the model's own crashes
cut crashes on the 200 fixed layouts from 16% to 12% and raised distance from
1,065 m to 1,080 m. That makes it the best highway-fast-v0 model so far. From 37
crash situations it never trained on, it went from crashing every time to
crashing 38% of the time. This is one run on one seed, and only the checkpoint
chosen by the mid-training evals (`best_model.zip`) improved.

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
| Reward | no normalizing, -2 crash |
| Seed | 1 |

Run folder: `runs/fast_raw_crash2/fast-penalty2-lr25-seed1_chain/20261211_155100_dqn_580k-fast-penalty2-lr25-precrash30-seed1`

## Results

### 200 fixed layouts, driving from step 0

| Model | Crash rate | Distance | Mean speed |
|---|---|---|---|
| **580k `best_model.zip`** | **12%** | **1,080 m** | 28.6 m/s |
| 500k `model.zip` (before) | 16% | 1,065 m | 28.8 m/s |
| 340k `best_model.zip` | 16% | 1,040 m | 28.9 m/s |
| 580k `model.zip` (final) | 24% | 998 m | 28.6 m/s |

The 4-point drop is about 2 standard errors on 200 episodes, so it is
probably real but not certain. Speed barely changed, so it did not get safer
by driving slower.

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

## Caveats

- **One run, one seed.** Single DQN runs have varied widely before, from 17% to
  49% crashes with identical settings.
- **The held-out starts are similar to the training ones.** They come from the
  same 1,000 layouts and the same 500k model. The 200 fixed layouts remain the
  main score.
- **The starts only fit the current env settings.** Changing the frame rate,
  traffic or lanes means rebuilding `precrash.json`. Changing the reward does not.

## Next steps

1. **Repeat on other seeds** to see whether 12% holds.
2. **Raise exploration** (`--exploration-final-eps 0.1` or `0.2`) so the model
   tries more moves at the key moment.
3. **Randomise the lead**, starting 3 to 10 decisions before the crash, or move
   the start further back as the model improves.
4. **Repeat the loop**: build new pre-crash starts from the 580k model's own
   crashes and train on those.
