# Case study: training a reinforcement-learning driver on its own crashes

A DQN driver crashed on 16% of drives. I started 30% of its training episodes a few seconds before its own past crashes. On crash situations it never trained on, it went from crashing **every time** to **38%**, and with more exploration its overall crash rate fell to about 11–12%. A confound found later limits what can be claimed.

## The setup

- **Simulator:** [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, dense traffic, 40 s drives, one decision a second.
- **Driver:** a DQN agent picking one of 5 moves (left, right, keep going, faster, slower).
- **Start:** a 500k-step model with 16% crashes on 200 fixed test roads.

## The idea

Crashes are rare, and only the last seconds before one matter, so normal training rarely practises them. Restarting whole episodes on crash roads had made no difference: traffic reacts to the car, so it seldom reached the same moment again. **Pre-crash starts** begin the episode 5 decisions before the crash, in exactly the same traffic.

## Method

1. **Collect crashes:** the model drove 1,000 roads and crashed 185 times.
2. **Get back to the exact moment:** reset the road and replay the model's saved moves up to 5 decisions before the crash. The simulator is deterministic, so the traffic is identical (the model crashed from all 185).
3. **Hold some out:** 148 for training, 37 never trained on.
4. **Train:** 80k more steps, 30% of episodes from a training start, with exploration left at its usual 5% (5% of moves random).

## Results

**On the 37 held-out crash situations** (the 5% exploration run; these results and both videos below are from it):

| Model | Crashed |
|---|---|
| 500k (before) | 37 of 37 (100%) |
| **580k, best checkpoint** | **38%** |
| 580k, final checkpoint | 70% |

The best checkpoint did as well on held-out starts as on training ones (38% vs 41%), so it learned something general. The final one did best on training starts (32%) but worst on held-out ones: it partly memorised them.

The 10% and 20% exploration runs, added later (see below), crashed from 43% and 30% of the held-out situations at 580k (best checkpoints). With only 37 situations each one is worth about 3 points, so the three can't really be told apart.

**Held-out road 1000044.** Both models replay the same lead-up; at decision 28 each drives on its own. The 500k model crashes; the trained one finishes.

![Held-out road 1000044: the 500k model (left) and the trained model (right)](media/precrash_heldout_1000044.gif)

([MP4](media/precrash_heldout_1000044.mp4))

**Held-out road 1000071.** With a car 22 m ahead, the 500k model sped up and crashed at step 2; the trained model kept its speed and drove all 40 steps.

![Held-out road 1000071](media/precrash_heldout_1000071.gif)

([MP4](media/precrash_heldout_1000071.mp4))

**On the 200 fixed test roads (whole drives):**

![Crash rate before and after pre-crash training, for 3 exploration settings](media/precrash_training.png)

Each bar averages 6 checkpoints (540k–740k steps), because single checkpoints swing by about ±4 points.
- **5% exploration didn't help:** about 18%, against 16% before. So the run above learned to escape the crash situations it practised, but whole drives didn't get safer.
- **10% and 20% exploration:** about **12% and 11%**.
- **Distance didn't improve** (1,035–1,085 m): it drove slightly slower.

## Correction and caveats

- **A harsher crash penalty came in by accident.** The runs trained with a −5 crash penalty; the model they resumed had used −2 (resumed runs picked up the config default; now fixed). So the drop came from pre-crash starts and the penalty together. The 5/10/20% runs all used −5, so they compare fairly with each other.
- **One run per setting.** Identical DQN runs here have ranged from 17% to 49% crashes.
- **Exploration was raised everywhere,** so the runs don't show whether exploring near crashes is what helped.

## Takeaways

- **Train where the failures are:** pre-crash starts make rare, decisive moments common.
- **Deterministic replay** reaches the exact same traffic from a seed and a list of moves.
- **Hold out test cases:** they separated learning from memorising.
- **Check what else changed:** a config default changed the reward under the experiment.

## Reproduce

```
venv/Scripts/python.exe -m rl.evaluate runs/<run> --model runs/<run>/model.zip --episodes 1000 --seed 1000000 --record none --save-precrash precrash.json
venv/Scripts/python.exe -m rl.train ... --precrash runs/<run>/precrash.json
venv/Scripts/python.exe -m rl.evaluate runs/<new run> --precrash runs/<run>/precrash.json --split heldout
```

Full method and numbers: [PRECRASH_STARTS.md](../PRECRASH_STARTS.md).
