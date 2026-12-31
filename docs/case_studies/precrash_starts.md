# Case study: training a reinforcement-learning driver on its own crashes

A DQN driver crashed on 16% of drives. I restarted 30% of its training episodes a few seconds before its *own* past crashes. On crash situations it had never trained on, it went from crashing **every time** to crashing **38%** of the time, and with more exploration (10–20%) its overall crash rate fell to about 11–12%. The write-up also records a confound I found afterwards, which limits what can be claimed.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives (one decision a second).
- **Driver:** a DQN agent (stable-baselines3) that sees the nearby cars and picks one of 5 moves: left, right, keep going, faster, slower.
- **Starting point:** a 500k-step model with **16% crashes** and 1,065 m per drive on 200 fixed test roads.

## The idea

Crashes are rare, and only the last few seconds before a crash matter. In normal training the agent spends almost all its time in easy traffic.

An earlier attempt restarted whole episodes on roads the model had crashed on, and **made no difference**. Two likely reasons:
1. The crash was a small part of a 40-second episode, and the traffic reacts to the agent, so it often never reached the same situation again.
2. It explored too little (5% random moves) to try anything different at the key moment.

**Pre-crash starts** fix the first problem: start the episode **5 decisions before the crash, in exactly the same traffic**.

## Method

1. **Collect crashes.** Drive the 500k model on 1,000 separate roads. It crashed 185 times (18%).
2. **Save a start for each crash:** the road's seed, the model's moves up to the crash, and a start point 5 decisions earlier.
3. **Get back to the exact moment.** The seed only fixes the *starting* traffic, and other cars react to ours. So each start resets the road and **replays the saved moves** up to the start point. The simulator is deterministic, so this reaches identical traffic: the 500k model crashed from all 185 replayed starts. This is the same idea as Salimans & Chen (2018), who restarted from points along a demonstration in Montezuma's Revenge.
4. **Hold some out.** 148 starts for training, **37 never trained on**, to test whether it learned something general.
5. **Train:** resume the 500k model for 80k steps, with 30% of episodes beginning at a training start.

I had first left out crashes in the first 5 seconds, assuming they were unavoidable. I watched all 33, judged every one avoidable, and put them back in.

## Results

**On the 37 held-out crash situations (never trained on):**

| Model | Crashed |
|---|---|
| 500k model (before) | 37 of 37 (100%) |
| **580k, best checkpoint** | **38%** |
| 580k, final checkpoint | 70% |

- The best checkpoint did as well on held-out starts (38%) as on its training starts (41%), so it **learned something general**.
- The final checkpoint did best on its training starts (32%) but much worse on held-out ones (70%): it **partly memorised** them. Picking the checkpoint by mid-training evaluation mattered.

**Before / after, held-out road 1000044.** Both models replay the same lead-up. At decision 28 the replay ends and each drives on its own. The 500k model crashes at decision 33; the trained model gets through and finishes the drive. Each panel also shows what the model saw and its Q-value for each move.

![Held-out road 1000044: the 500k model (left) and the trained model (right)](media/precrash_heldout_1000044.gif)

([MP4](media/precrash_heldout_1000044.mp4))

**Held-out road 1000071** (crash at the very start). With a car 22 m ahead, the 500k model chose FASTER and crashed at step 2. The trained model chose to keep its speed and drove all 40 steps.

![Held-out road 1000071](media/precrash_heldout_1000071.gif)

([MP4](media/precrash_heldout_1000071.mp4))

**On the 200 fixed test roads (whole drives):**

![Crash rate before and after pre-crash training, for 3 exploration settings](media/precrash_training.png)

Each "after" bar is the average of 6 checkpoints from 540k to 740k steps, because single checkpoints are noisy: on 200 roads one crash is 0.5%, and scores swung by about ±4 points from one checkpoint to the next.

- **At 5% exploration it didn't help:** about 18% on average, against 16% before. (The run's `best_model.zip` at 580k scored 12%, but no later checkpoint kept that.)
- **At 10% or 20% exploration crashes fell** to about **12% and 11%** on average. Even so, single checkpoints still ranged from 8% to 17%.
- **Distance didn't improve.** It stayed around 1,035–1,085 m, because the model drove slightly slower, which cancelled out the fewer crashes.

## A correction I found later

The pre-crash runs trained with a **−5 crash penalty**, while the 500k model they resumed had trained with **−2**. Resumed runs had silently picked up the config's default reward instead of their parent's (now fixed). So the drop in crashes came from **pre-crash starts and a harsher crash penalty together**, and I can't say how much each contributed. The 5%, 10% and 20% runs all used −5, so comparing them with each other is still fair.

I added this correction to the top of the original write-up rather than quietly rerunning. The finding as first reported was overstated.

## Caveats

- **One run per setting, one seed.** Identical DQN runs have varied from 17% to 49% crashes in this project. The best DQN driver later (also trained with pre-crash starts) scored 5% crashes on 1,000 unseen roads, but the same recipe on a second seed scored 15%.
- **Exploration was raised everywhere**, so the runs don't show whether the gain comes from exploring near crashes or in ordinary driving.
- Held-out starts come from the same roads and model as the training ones, so they're similar. The fixed test roads remain the main score.

## Takeaways

- **Train where the failures are.** Restarting exactly before past crashes made rare, decisive moments common in training.
- **Deterministic replay is a powerful tool:** it reaches the exact same traffic from a seed and a list of moves.
- **Hold out test cases.** The held-out starts separated real learning from memorising.
- **Check what changed besides your idea.** A config default changed the reward under the experiment. Finding and reporting that matters more than the headline number.

## Reproduce

```
venv/Scripts/python.exe -m rl.evaluate runs/<run> --model runs/<run>/model.zip --episodes 1000 --seed 1000000 --record none --save-precrash precrash.json
venv/Scripts/python.exe -m rl.train ... --precrash runs/<run>/precrash.json      # 30% of episodes from the training starts
venv/Scripts/python.exe -m rl.evaluate runs/<new run> --precrash runs/<run>/precrash.json --split heldout
venv/Scripts/python.exe -m tools.compare_videos runs/<run>/precrash/heldout runs/<new run>/tested_on_<run>/heldout --labels "500k" "580k best" --out runs/<new run>/compare_heldout
```

Full method and numbers: [PRECRASH_STARTS.md](../PRECRASH_STARTS.md).
