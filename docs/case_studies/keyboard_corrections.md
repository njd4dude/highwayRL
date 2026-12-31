# Case study (negative result): teaching a reinforcement-learning driver with keyboard corrections

I drove 104 of a DQN driver's crashes by keyboard and trained it on the 1,796 moves that got through. It **learned to copy them** (94–98% agreement) but **drove worse**: 9% crashes against 5% for the same training without corrections.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives, 2 decisions a second.
- **Driver:** a DQN agent, already trained with [pre-crash starts](precrash_starts.md): 10% crashes on 1,000 unseen roads.

## The idea

Pre-crash starts let the model practise just before its crashes, but it must still find the escape by trial and error, and an escape is often a sequence (brake, *then* change lane) that random moves rarely find. Showing it the right moves should help, including on crashes it was never shown.

## Method

1. **Collect crashes:** the model drove 1,000 new roads and crashed 141 times: 113 to correct and train on, 28 held out.
2. **Correct them by keyboard:** a tool replays the model's moves and hands the car to a person a few seconds before the crash. Only drives that get through are kept: 104 corrections, 1,796 moves.
3. **Train with DQfD's margin loss** (Hester et al. 2018) for 160k steps: each update adds 4 corrections to 32 normal samples, and pushes the corrected move's score at least 0.8 above the others.
4. **Control:** the identical run without corrections.

**One correction.** The model changes left into the car beside it at 29 s; the person takes over at 21.5 s, holds the lane and slows.

![The model's crash and the keyboard correction on road 1006006](media/keyboard_correction_road1006006.gif)

([MP4](media/keyboard_correction_road1006006.mp4))

## Results

| | 1,000 unseen roads (best checkpoint) | Final model | 28 held-out crashes: still crashed (best / final) | 113 trained-on crashes: still crashed (best / final) |
|---|---|---|---|---|
| Before | 10%, 1,110 m | 16%, 1,070 m | not tested / all 28 (its own) | not tested / all 113 (its own) |
| **With corrections** | **9%, 1,094 m** | 11%, 1,098 m | 4 / 2 | 5 / 7 |
| **Control** | **5%, 1,126 m** | 7%, 1,113 m | 3 / 5 | 8 / 15 |

- **On new roads it drove worse than the control,** and got worse the longer it trained (9% → 20% in test drives), while matching the corrections more and more.
- **On the 28 held-out crashes, no difference** from the control (one crash is luck at this size).
- **On the 113 crashes it was shown, a little better** (7 vs 15 at the final checkpoint): it learned those spots, nothing general.

![Crash rate in test drives during training](media/keyboard_correction_training.png)

**Caveat:** one run each. The control's 5% was partly luck (15% on a second seed), so the gap is overstated; the steady decline is the stronger evidence.

## Why it did worse

Comparing each corrected move with what the model would have done: 23% were the same, 26% different but with the same effect, and **50% changed what the car did**, mostly "keep going" where the model would change right or speed up. Where they differed, the model's scores for the two moves were only 0.18 apart.

Likely causes (not proven):
1. **It copied a driving style, not just escapes.** Most corrected moves were ordinary driving around the danger, weighted the same as the few that avoided the crash.
2. **The margin was 4× the model's real preferences** (0.8 against 0.18), distorting its scores.
3. **The person sees the whole road; the model sees only the 4 nearest cars.**

**Next to try:** margin only on the last 2–3 s before each crash, a much smaller margin, or imitation first and RL after. The 104 corrections are saved.

## Takeaways

- **A control run is essential:** without it, "9%, down from 10%" looks like a win.
- **Agreement with the teacher isn't the goal:** 98% agreement, worse driving.
- **Demonstrations carry more than you mean to teach.**

## Reproduce

```
venv/Scripts/python.exe -m rl.correct_crashes runs/<run> --lead 10 --hint
venv/Scripts/python.exe -m rl.train ... --corrections runs/<run>/corrections.json
```

Full method and numbers: [KEYBOARD_CORRECTIONS.md](../KEYBOARD_CORRECTIONS.md).
