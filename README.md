# highwayRL: driving on highway-fast-v0

Experiments with [highway-env](https://highway-env.farama.org/)'s
[`highway-fast-v0`](https://highway-env.farama.org/environments/highway/): drive
along a busy multi-lane road, going fast and avoiding crashes.

Runs from 2026-12-10 on use `highway-fast-v0` with 40 s episodes: 3 lanes, 20 cars
and 5 physics frames a second, so it simulates about 10 times faster. Earlier runs
used `highway-v0` (4 lanes, 50 cars, 15 frames a second), and their scores don't
compare with the new ones. `evaluate.py` scores each run on the env its `run.txt` names.

## Goals

Each goal has its own page with its status, best results, what's been tried and next steps:

| Goal | Status |
|---|---|
| [Drive as far as possible in 40 s](docs/goals/max_distance.md) | Open. RL's best model file reached 1,126 m at 2 decisions a second (5% crashes), past the constant-velocity planner, but a seed repeat of its training scored 15%, so it was a lucky run; the planner with perfect prediction goes farther |
| [A driver built like a real autonomous vehicle stack](docs/goals/realistic_stack.md) | Open, the current focus. Step 1, perception, is next |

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

Run commands from the repo's top folder. Scripts live in packages, so they run
with `python -m`, such as `python -m rl.train` for `rl/train.py`.

## Usage

```bash
python -m tools.try_env           # random actions, saves a video to runs/highway_v0/baselines/
python -m tools.try_env --watch   # same, in a window

# train DQN, or PPO with --algo ppo
python -m rl.train --name penalty10 --hypothesis "Fewer crashes" --change "Crash penalty -10"
# continue a saved model for 60,000 more steps, in a new run folder
python -m rl.train --resume runs/<run>/model.zip --timesteps 60000 --name ... --hypothesis ... --change ...
python -m rl.evaluate                    # score the newest run on the reward it trained with, then save videos of the crashes and 3 finished episodes, with what the model saw and DQN's Q-values
python -m rl.evaluate --record all       # videos of every scored episode (or crashes, or none)
python -m rl.record_video --watch        # watch the newest run live in a window

python -m stack.oracle                     # the oracle planner on 100 unseen layouts: plans on exact simulator copies
python -m stack.forecaster collect|train|score ...  # the path predictor: each car's possible paths for the next 6 s
python -m stack.planner --paths runs/fast_highway/paths/<net> ...  # the realistic planner: predicted paths, no simulator inside
python -m stack.plan_viewer runs/fast_highway/path_planner/<run>  # videos of what it predicted and planned

tensorboard --logdir runs   # watch training
```

Runs also log `eval/crash_rate`, `eval/mean_speed` and `eval/mean_distance`, which
compare across rewards, unlike `eval/mean_reward`.

## Experiments

Every run tests one idea. `rl/train.py` requires a name, hypothesis and change,
and adds an entry to [docs/RUN_LOG.md](docs/RUN_LOG.md); fill in its conclusion after
looking at the results, and update the findings and ranking in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Both are tracked by git, while `runs/` isn't.

Everything from a run stays in its folder:

```
runs/<env>/<reward group>/<timestamp>_<algo>_<name>/
    about.txt           in short: what the run is, why, and how it did
    run.txt             hypothesis, change, settings, final eval
    eval.txt            every evaluate.py score
    videos/             replays
    best_model.zip      top mid-training eval
    model.zip           the last step
    train_output.txt    console log, when saved
    tb/, checkpoints/
```

Everything in `runs/` is split first by env, since scores don't compare between
them: `runs/fast_highway/` for highway-fast-v0 (the env since 2026-12-10) and
`runs/highway_v0/` for the earlier highway-v0 runs. `runs/fast_highway/lookahead/`
holds the planner's results, and `runs/highway_v0/baselines/` the random-agent
video and fixed-action scores.
Inside an env, runs are grouped by the reward they trained with, so the reward
curves in one group compare fairly: `tensorboard --logdir runs/fast_highway/crash2`
shows every run with no normalizing and a -2 crash penalty. The name starts with `norm_` if the
reward is normalized (left out if it isn't), then the crash penalty, then any other change, such as `speed2`, `right0` or
`2hz`. Inside a group, folders ending in `_chain` hold a run and its `--resume`
continuations, so `tensorboard --logdir runs/highway_v0/crash2/penalty2_chain` shows one
line of training from step 0. Newer chains are split by settings: `base/` holds
runs with the chain's first settings, and a resumed run that changes any (such
as exploration, gamma, the reward or pre-crash starts) goes in a folder named
by what differs from `base/`, such as `precrash30-500k-eps10-crash5/`. A resumed
run keeps its parent's reward unless an option changes it. A run's own reward
curves can then differ from its chain's group name, so check `run.txt`.
`rl/train.py` puts each new run in the right place itself. Every folder in
`runs/` has an `about.txt` saying in short what it holds. Crash rate, speed and
distance curves compare across every group of the same env.

## Files

| File | Purpose |
|---|---|
| `README.md` | This page |
| `config.py` | All settings: env id, DQN and PPO hyperparameters, eval and video |
| **`rl/`** | **Reinforcement learning** |
| `rl/train.py` | Trains DQN or PPO, keeping the best-scoring model under `runs/` |
| `rl/evaluate.py` | Scores a run: distance, speed, crash rate, reward |
| `rl/record_video.py` | Draws the videos for `--record`, and `--watch` shows a run live |
| `rl/correct_crashes.py` | Correct a model's crashes by keyboard, saving the moves as demonstrations |
| `rl/demos.py` | Trains on rewards plus those corrections (DQfD margin loss) |
| **`stack/`** | **The driving stack from the roadmap** |
| `stack/forecaster.py` | **The Forecaster**: a network that predicts each other car's possible paths for the next 6 s |
| `stack/planner.py` | **The Planner**: picks moves that stay clear of the Forecaster's paths (or the straight-line forecast). No simulator inside |
| `stack/plan_viewer.py` | **The Plan viewer**: videos of what the Planner predicted and planned at each decision |
| `stack/oracle.py` | **The Oracle**: the same kind of search on exact simulator copies, so it knows the future. A cheating ceiling, not a real driver |
| `stack/compare_oracle.py` | A model and the Oracle side by side on the model's crashes |
| **`tools/`** | **Helpers** |
| `tools/compare_videos.py` | Plays two models' pre-crash videos side by side, per start and all in one |
| `tools/try_env.py` | Plays random actions, to check the install |
| `tools/about.py` | Rewrites the `about.txt` in each run folder (from `docs/RUN_LOG.md`, after you fill in conclusions) and in each env, reward group, chain and branch folder |
| **`docs/`** | **Results** |
| `docs/goals/max_distance.md` | Goal: drive as far as possible in 40 s. Status, best drivers, what's been tried, next steps |
| `docs/goals/realistic_stack.md` | Goal: build the driver like a real autonomous vehicle stack. The roadmap |
| `docs/EXPERIMENTS.md` | Best model, findings, open questions and the ranking |
| `docs/EXPERIMENTS_highway_v0.md` | The same for the highway-v0 runs before 2026-12-10, frozen |
| `docs/PRECRASH_STARTS.md` | Write-up of training from pre-crash starts |
| `docs/KEYBOARD_CORRECTIONS.md` | Write-up of training on crashes corrected by keyboard |
| `docs/RUN_LOG.md` | Hypothesis, change, result and conclusion of every run |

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
- Findings and the current ranking are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), and
  every run's details in [docs/RUN_LOG.md](docs/RUN_LOG.md).
- Fixed-action baselines over 200 episodes, with the default reward: always `SLOWER` scores 28.09 with
  0% crashes, always `IDLE` 16.06 with 94%, always `FASTER` 8.86 with 100%. A
  model has to beat 28.09 to be driving better than crawling along.
