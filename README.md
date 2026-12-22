# highwayRL: driving on highway-fast-v0

Experiments with [highway-env](https://highway-env.farama.org/)'s
[`highway-fast-v0`](https://highway-env.farama.org/environments/highway/): drive
along a busy multi-lane road, going fast and avoiding crashes.

Runs from 2026-12-10 on use `highway-fast-v0` with 40 s episodes: 3 lanes, 20 cars
and 5 physics frames a second, so it simulates about 10 times faster. Earlier runs
used `highway-v0` (4 lanes, 50 cars, 15 frames a second), and their scores don't
compare with the new ones. `evaluate.py` scores each run on the env its `run.txt` names.

## The task

- **Observation:** a 5x5 array. One row per vehicle (you first, then the 4
  nearest), with columns `presence, x, y, vx, vy`. Other cars are relative to
  yours, and cars behind you are mostly left out (`see_behind` is off).
- **Actions:** 5 high-level choices: `LANE_LEFT`, `IDLE`, `LANE_RIGHT`,
  `FASTER`, `SLOWER`.
- **Episode:** ends on a crash, or after 40 decisions (one per simulated second).
- **Reward:** mostly for driving fast, plus a bonus for keeping right, with a
  penalty for crashing.

## Setup

Set up its venv, with the package versions it was developed on in `requirements-lock.txt`:

```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements-lock.txt   # or requirements.txt for the latest versions
```

Run commands from the repo's top folder.

## Usage

```bash
python try_env.py           # random actions, saves a video to runs/baselines/
python try_env.py --watch   # same, in a window

# train DQN, or PPO with --algo ppo
python train.py --name penalty10 --hypothesis "Fewer crashes" --change "Crash penalty -10"
# continue a saved model for 60,000 more steps, in a new run folder
python train.py --resume runs/<run>/model.zip --timesteps 60000 --name ... --hypothesis ... --change ...
python evaluate.py          # score the newest run on the reward it trained with
python evaluate.py                    # score, then save videos of the crashes and 3 finished episodes, with what the model saw and DQN's Q-values
python evaluate.py --record all       # videos of every scored episode (or crashes, or none)
python record_video.py --watch        # watch the newest run live in a window

tensorboard --logdir runs   # watch training
```

Runs also log `eval/crash_rate`, `eval/mean_speed` and `eval/mean_distance`, which
compare across rewards, unlike `eval/mean_reward`.

## Experiments

Every run tests one idea. `train.py` requires a name, hypothesis and change,
and adds an entry to [RUN_LOG.md](RUN_LOG.md); fill in its conclusion after
looking at the results, and update the findings and ranking in
[EXPERIMENTS.md](EXPERIMENTS.md). Both are tracked by git, while `runs/` isn't.

Everything from a run stays in its folder:

```
runs/<reward group>/<timestamp>_<algo>_<name>/
    run.txt             hypothesis, change, settings, final eval
    eval.txt            every evaluate.py score
    videos/             replays
    best_model.zip      top mid-training eval
    model.zip           the last step
    train_output.txt    console log, when saved
    tb/, checkpoints/
```

`runs/baselines/` holds the random-agent video and fixed-action scores.
Runs are grouped by the reward they trained with, so the reward curves in one
group compare fairly: `tensorboard --logdir runs/raw_crash2` shows every run with
no normalizing and a -2 crash penalty. The name lists normalizing (`norm` or
`raw`), the crash penalty, then any other change, such as `speed2`, `right0` or
`2hz`. Inside a group, folders ending in `_chain` hold a run and its `--resume`
continuations, so `tensorboard --logdir runs/raw_crash2/penalty2_chain` shows one
line of training from step 0. Newer chains are split by settings: `base/` holds
runs with the chain's first settings, and a resumed run that changes any (such
as exploration, gamma, the reward or pre-crash starts) goes in a folder named
by what differs from `base/`, such as `precrash30-500k-eps10-crash5/`. A resumed
run keeps its parent's reward unless an option changes it. A run's own reward
curves can then differ from its chain's group name, so check `run.txt`.
`train.py` puts each new run in the right place itself. Crash rate, speed and distance curves compare across every group.

## Files

| File              | Purpose                                                  |
|-------------------|----------------------------------------------------------|
| `config.py`       | All settings: env id, DQN and PPO hyperparameters, eval and video |
| `EXPERIMENTS.md`  | Best model, findings, open questions and the ranking     |
| `EXPERIMENTS_highway_v0.md` | The same for the highway-v0 runs before 2026-12-10, frozen |
| `RUN_LOG.md`      | Hypothesis, change, result and conclusion of every run   |
| `train.py`        | Trains DQN or PPO, keeping the best-scoring model under `runs/` |
| `evaluate.py`     | Scores a run: reward, steps survived, crash rate         |
| `record_video.py` | Draws the videos for `--record`, and `--watch` shows a run live |
| `compare_videos.py` | Plays two models' pre-crash videos side by side, per start and all in one |
| `try_env.py`      | Plays random actions, to check the install               |

## Notes

- The simulator is slow, so training runs 12 envs in parallel. PPO manages about
  44 steps a second with one math thread per process, against 38 by default, and
  16 envs reached 48. `config.py` sets the one-thread limit.
- DQN can get worse late in training, so each run keeps `best_model.zip`, the
  mid-training eval with the farthest mean distance, beside `model.zip`, the
  last step. `evaluate.py` and `record_video.py` use the best one. The eval that
  picks it plays 204 episodes every 20k steps on its own layouts, so its score
  runs a little high: score it on the 200 fixed layouts with `evaluate.py`.
- `crash_rate` counts episodes where the car crashed.
- Findings and the current ranking are in [EXPERIMENTS.md](EXPERIMENTS.md), and
  every run's details in [RUN_LOG.md](RUN_LOG.md).
- Fixed-action baselines over 200 episodes, with the default reward: always `SLOWER` scores 28.09 with
  0% crashes, always `IDLE` 16.06 with 94%, always `FASTER` 8.86 with 100%. A
  model has to beat 28.09 to be driving better than crawling along.
