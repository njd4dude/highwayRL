# Case study (negative result): teaching a reinforcement-learning driver with keyboard corrections

I drove 104 of a DQN driver's own crashes by keyboard and trained it on the 1,796 moves that got through, using DQfD's margin loss. The model **learned to copy the moves** (94–98% agreement) but **drove worse**: 9% crashes and 1,094 m, against 5% and 1,126 m for the same training without corrections. The analysis shows why, and what would need to change.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives, 2 decisions a second.
- **Driver:** a DQN agent (stable-baselines3) picking one of 5 moves: left, right, keep going, faster, slower.
- **Starting model:** already trained with [pre-crash starts](precrash_starts.md), scoring 10% crashes and 1,110 m on 1,000 unseen roads.

## The idea

Pre-crash starts let the model practise just before its crashes, but it still has to **find** the escape by trial and error: 90% of the time it makes its usual move, 10% a random one. An escape is often a sequence (brake early, *then* change lane), which one random move at a time rarely finds. Showing it the right moves directly should fix what trial and error didn't, and carry over to similar crashes it was never shown.

## Method

1. **Collect crashes.** The model drove 1,000 new roads and crashed on 14%: 113 for correcting, 28 held out and never corrected.
2. **Correct them by keyboard.** A tool I wrote (`rl/correct_crashes.py`) replays the model's own moves on the road, shows the last 3 s, and hands over the car a few seconds before the crash. A person drives until 3 s past where the model crashed. Only a drive that gets through is saved. All 104 attempted were corrected, giving 1,796 decisions.
3. **Train with DQfD's margin loss** (Hester et al. 2018). The model continues for 160k steps. Each update mixes 32 normal replay transitions with 4 corrections, and adds a loss that pushes the corrected move's score at least 0.8 above every other move.
4. **Control:** the identical run without corrections.

**One correction, before and after.** The model changes left into the car beside it at 29 s. On the same road, the person takes over at 21.5 s, holds the lane and slows behind the traffic.

![The model's crash and the keyboard correction on road 1006006](media/keyboard_correction_road1006006.gif)

([MP4](media/keyboard_correction_road1006006.mp4))

## Results

On 1,000 unseen roads, and from the 28 held-out crashes:

| | Best checkpoint | Final model | Held-out: crashed of 28, best checkpoint | Held-out: crashed of 28, final model |
|---|---|---|---|---|
| Before | 10%, 1,110 m | 16%, 1,070 m | not tested | 28 (its own crashes) |
| **With corrections** | **9%, 1,094 m** | 11%, 1,098 m | 4 | 2 |
| **Control, without** | **5%, 1,126 m** | 7%, 1,113 m | 3 | 5 |

**The 28 held-out crashes** are crashes of the starting model that were never corrected and never trained on. Each model restarts 5 s before the crash, in the same traffic, and drives on its own. Both new models got through most of them (4 and 3 of 28 still crashed, at the best checkpoints), but the corrections added nothing over the control. Both had practised from the 113 other crash starts, so they may have learned something general from those, but no run without that practice was tested, so this doesn't prove it. With only 28, a difference of one crash is luck.

**The 113 trained-on crashes** (checked later, on 2026-12-30): the same test from the crashes both models practised on, 104 of them with keyboard corrections.

| | Crashed of 113, best checkpoint | Crashed of 113, final model |
|---|---|---|
| Before | not tested | 113 (its own crashes) |
| With corrections | 5 (4%) | 7 (6%) |
| Control, without | 8 (7%) | 15 (13%) |

On the exact situations it was shown, the corrected model did a little better, most clearly at the final checkpoint (7 against 15). But that edge didn't carry over to the held-out crashes or to new roads. So the corrections taught it those spots a bit, without anything general.

The model learned the corrections: the share where its top move matched the person's rose from 62% to 94–98%. But it drove worse than the control, and **the longer it trained, the worse it got**:

![Crash rate in test drives during training](media/keyboard_correction_training.png)

The control swings a lot from one test to the next, so one point means little. But the corrected run's steady climb from 9% to 20% is a clear trend.

**Caveat:** one run each, one seed. The control's 5% was later shown to be partly luck: the same recipe on a second seed scored 15%. So the 9% vs 5% gap overstates the harm. The stronger evidence is the corrected run getting steadily worse the longer it trained, while the corrections it copied got closer to 100%.

## Why it did worse

I rebuilt each of the 1,796 corrected situations by replaying, and compared the person's move with what the model would have done:

| | Share |
|---|---|
| Same move as the model | 23% |
| A different move with the same effect (e.g. "faster" at top speed) | 26% |
| **A move that changed what the car did** | **50%** |

The commonest changes were "change right → keep going" (204) and "faster → keep going" (179). Where the moves differed, the model's own scores for the two were only **0.18** apart.

Likely causes (not proven):
1. **The corrections taught a driving style, not just escapes.** Most corrected decisions were ordinary driving before and after the danger, weighted the same as the few moves that actually avoided the crash. The model took on a slower, lane-holding style: 28.7 m/s against 29.2 for the control.
2. **The margin was 4× bigger than the model's real preferences.** Forcing a 0.8 lead where scores were 0.18 apart created score gaps the rewards didn't support. DQN builds each score from the next situation's, so the distortion spreads.
3. **Too much pressure.** Each correction was seen about 350 times, with a weight equal to the reward loss.
4. **The person sees more than the model.** The screen shows the whole road; the model sees only the 4 nearest cars.

## What I'd try next

- **Margin only on the moves that matter:** the last 2–3 s before each crash, or only moves that changed what the car did.
- **A lighter touch:** a margin near the model's own score gaps (about 0.2), and a smaller weight.
- **Imitation first, then RL,** instead of mixing them.

The 104 corrections are saved, so each of these can be tried without driving them again.

## Takeaways

- **A control run is essential.** Without the identical run minus corrections, "9% crashes, down from 10%" would have looked like a small win.
- **One seed isn't enough, for the control too.** The control's 5% didn't repeat on a second seed (15%).
- **Agreement with the teacher isn't the goal.** 98% agreement came with worse driving.
- **Demonstrations carry more than you mean to teach.** Half the corrections changed ordinary driving, not just the escape.
- **Negative results are worth writing up.** This one says exactly what to change before trying again.

## Reproduce

```
venv/Scripts/python.exe -m rl.correct_crashes runs/<run> --lead 10 --hint        # drive the crashes by keyboard
venv/Scripts/python.exe -m rl.train ... --corrections runs/<run>/corrections.json  # DQfD margin loss (rl/demos.py)
```

Full method, run folders and numbers: [KEYBOARD_CORRECTIONS.md](../KEYBOARD_CORRECTIONS.md).
