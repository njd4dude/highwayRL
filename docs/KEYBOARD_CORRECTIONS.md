# Training on keyboard corrections

2026-12-23 · highway-fast-v0, 40 s episodes, 2 decisions a second, target speeds 10 to 30 m/s, DQN

We drove 104 of the model's own crashes by keyboard and trained it on the 1,796
decisions that got through, with DQfD's margin loss alongside the usual reward
learning. It learned the moves (it ended up picking the corrected move in 94 to
98% of them) but drove worse: 9% crashes and 1,094 m on the 1,000 unseen
layouts, against 5% and 1,126 m for the same training without the corrections.
The corrections turned out to teach a whole driving style, not just crash
escapes, and the loss pushed them much harder than the model's own scores
supported. One run each, one seed.

## Hypothesis

Pre-crash starts let the model practise just before its own crashes, but it
still has to find the way out by trial and error: 90% of the time it makes its
usual move, 10% a random one. Escaping often takes a sequence (brake early, then
change lane), which one random move at a time rarely finds. More practice on the
same starts made the model better at those starts but not at driving in general
(round 2, 50% of episodes from starts). Showing it the right moves directly
should fix the crashes trial and error didn't, and carry over to similar crashes
it was never shown.

## Method

### The model corrected

`fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/precrash30-960k-speeds10-30-eps10-speeds10-15-20-25-30-crash5/20261223_120753_dqn_1120k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1`
(`model.zip`): the 2 decisions a second model after one round of pre-crash
starts, then 160k steps with target speeds 10, 15, 20, 25, 30 instead of 20, 25,
30. On the 1,000 unseen layouts: `best_model.zip` 10% and 1,110 m, `model.zip`
16% and 1,070 m. The lower speeds were chosen so the person correcting could
brake below 20 m/s, which they found they needed behind slow cars.

### Collecting the crashes

Its `model.zip` drove 1,000 new layouts (seeds 1,006,000 to 1,006,999) with
`evaluate.py --save-precrash` and crashed on 14%: 113 training crashes and 28
held out, split at random. The held-out crashes were never corrected, so they
test whether the model learned something general.

### Correcting them

`rl/correct_crashes.py --lead 10 --hint`: for each crash the tool replays the
model's own moves from the layout, shows the last 3 s, and hands over the car 10
decisions (5 s) before the crash, the same point the pre-crash starts begin. The
person drives until 3 s (6 decisions) past where the model crashed; only a drive
that gets through is saved. `--hint` shows the move the model would make. The
window draws 5 frames per simulated frame so the motion is smooth, and keeps its
text area a fixed height so the hint doesn't make it jump.

104 of the 113 were corrected and none skipped, giving 1,796 decisions:

| Move | IDLE | FASTER | SLOWER | LEFT | RIGHT |
|---|---|---|---|---|---|
| Count | 945 | 539 | 156 | 108 | 48 |

Each saved decision is what the model saw, the move pressed, its reward, what
the model saw next and whether the episode ended. The layout and the moves are
enough to rebuild any situation exactly, so no simulator state is saved.

### Training

`rl/train.py --corrections <run>/corrections.json` continues `model.zip` with its
replay buffer for 160k steps (`rl/demos.py`, `DemoDQN`). Each update takes 32
transitions from the replay buffer and 4 random corrections, and minimises

    loss = TD loss (all 36)  +  1.0 × margin loss (the 4 corrections)
    margin loss = max over moves of (Q(move) + 0.8 if it isn't the corrected move)  -  Q(corrected move)

The margin loss is 0 once the corrected move scores highest by 0.8; until then
it raises the corrected move and lowers the strongest rival. Over about 160,000
updates each correction was drawn about 350 times. 30% of episodes also started
from the 113 pre-crash starts, so the model practised in the same spots. All
other settings were the model's own: -5 crash, 10% exploration, gamma 0.894,
learning rate 2.5e-4.

**Control:** the same run without `--corrections`.

## Results

On the 1,000 unseen layouts (seeds 2,000,000 to 2,000,999), and from the 28
held-out crashes:

| | `best_model.zip` | `model.zip` | Held-out crashed |
|---|---|---|---|
| Before (speeds 10 to 30 model) | 10%, 1,110 m, 29.3 m/s | 16%, 1,070 m | — |
| **With corrections** | 9%, 1,094 m, 28.7 m/s | 11%, 1,098 m, 29.0 m/s | 4 (14%) / 2 (7%) |
| **Control, without** | **5%, 1,126 m, 29.2 m/s** | **7%, 1,113 m, 29.3 m/s** | 3 (11%) / 5 (18%) |

Test drives during training (204 layouts every 40k steps), distance and crash rate:

| Steps | With corrections | Control |
|---|---|---|
| 1.16M | 1,070 m, 9% | 1,087 m, 14% |
| 1.20M | 1,058 m, 13% | 1,124 m, 8% |
| 1.24M | 1,045 m, 18% | 1,046 m, 23% |
| 1.28M | 1,043 m, 20% | 1,125 m, 4% |

The share of corrections where the model's top move matched the corrected one
(`train/teacher_agreement`) rose from about 62% to 94 to 98% within the run.

Run folders, in `fast_highway/crash2_2hz/fast-penalty2-lr25-2hz-seed1_chain/`:

- With corrections: `precrash30-1120k-teach104-eps10-speeds10-15-20-25-30-crash5/20261223_134729_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-teach104-seed1`
- Control: `precrash30-1120k-eps10-speeds10-15-20-25-30-crash5/20261223_140251_dqn_1280k-fast-penalty5-lr25-2hz-precrash30-eps10-speeds10to30-seed1`

## Analysis

**How the corrections differ from the model.** Each correction was compared with
the move the corrected model would have made in the same situation, rebuilding
each situation by replaying its crash (all 1,796 matched the saved observations):

| | Count | Share |
|---|---|---|
| Same move as the model | 419 | 23% |
| A different move with the same effect (FASTER at top speed, RIGHT in the rightmost lane and the like) | 474 | 26% |
| **A move that changed what the car did** | **903** | **50%** |

576 of the 903 real differences came before the crash point and 327 after. The
commonest:

| Model's move | Corrected move | Times |
|---|---|---|
| Change lane right | Keep going | 204 |
| Faster | Keep going | 179 |
| Change lane right | Faster | 163 |
| Slower | Keep going | 87 |
| Change lane left | Keep going | 52 |
| Faster | Change lane left | 38 |

Where they differed, the model's score for its own move led the corrected move's
by a median of only 0.18.

**Why it did worse (likely, not proven):**

1. **The corrections taught a style, not just escapes.** Half of them changed
   what the car did, mostly holding lane and speed where the model would move
   right (which the reward pays a little for) or speed up. Most decisions were
   ordinary driving before and after the danger, weighted the same as the few
   moves that avoided each crash. The model slowed from 29.2 to 28.7 m/s.
2. **The margin was far bigger than the model's own preferences.** Forcing a 0.8
   lead where the scores were 0.18 apart made up large score gaps the rewards
   didn't support, so the margin and TD losses pulled against each other. DQN
   builds each score from the next situation's, so distorted scores spread to
   similar situations.
3. **The pressure was heavy.** Each correction was drawn about 350 times with a
   margin weight equal to the reward loss. The longer it trained, the more it
   agreed with the corrections and the worse it drove (9% to 20% in its test
   drives), while the control didn't decline.
4. **The person sees more than the model.** The screen shows the whole road; the
   model sees its own car and the 4 nearest. Some corrected moves may depend on
   cars it can't see.

**The held-out crashes don't separate them.** With corrections 4 and 2 of 28
crashed, the control 3 and 5: too few to tell apart.

**The control is the best RL model so far,** which is its own result: see
EXPERIMENTS.md. Training it 160k longer on the same starts undid the gain (15%,
`model.zip` 31%), so its test drives swing a lot and it may have ended on a high.

## Conclusion

As set up here, training on keyboard corrections made the model worse than the
same training without them (9% against 5% crashes, 1,094 against 1,126 m). It
copied the corrections closely but took on a slower, more lane-holding style
along with them.

## What could make corrections help (untested)

- **Margin only on the moves that matter:** decisions in the last 2 to 3 s
  before each crash point, or only those that changed what the car did.
- **A lighter touch:** a margin near the model's own score gaps (about 0.2) and a
  smaller weight or fewer corrections per batch, so they nudge rather than
  override.
- **Imitation first, then RL:** train on the corrections alone, then the usual
  pre-crash RL, as a comparison with this mixed approach.

The 104 corrections stay in the corrected run's `corrections.json`, so each of
these can be tried without driving them again. Earlier corrections (9 at 1
decision a second, 5 on the 2 a second model at speeds 20 to 30) belong to models
with other controls and weren't used.
