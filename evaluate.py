"""Score a trained agent with its best actions, reporting reward and crash rate.

Usage:
    python evaluate.py                  # newest run
    python evaluate.py runs/<run>       # a specific run folder
    python evaluate.py --config-reward  # on config.py's reward, not the run's own
    python evaluate.py runs/<run> --model runs/<run>/checkpoints/dqn_100000_steps.zip

Runs are scored on the reward they trained with by default. Mean speed, distance
and crash rate don't depend on the reward, so they compare across all runs. Each
score is added to `eval.txt` in the run folder.

Every score replays the same starting traffic layouts (from `--seed`, 0 by
default), so models are compared on the same roads and the same model always
scores the same. Scores before 2026-12-10 used fresh random traffic each time.
"""

import argparse
import ast
from datetime import datetime
from pathlib import Path

import config  # first, to limit math threads before numpy and torch load

import gymnasium as gym
import highway_env
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

gym.register_envs(highway_env)


def make_envs(seed: int | None = None):
    """Parallel copies of the game, since one alone is very slow."""
    return make_vec_env(
        config.ENV_ID,
        n_envs=config.N_ENVS,
        seed=seed,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=dict(config=config.ENV_CONFIG),
    )


class FixedLayouts(gym.Wrapper):
    """Starts each episode from the next seed in a fixed sequence: first, first + step, ...

    The traffic is random only when an episode starts, so the same seed gives the
    same starting layout, whatever seed the caller asks for.
    """

    def __init__(self, env: gym.Env, first: int, step: int):
        super().__init__(env)
        self.next_seed = first
        self.step_size = step

    def reset(self, *, seed=None, options=None):
        seed, self.next_seed = self.next_seed, self.next_seed + self.step_size
        return self.env.reset(seed=seed, options=options)


def make_eval_envs(first_seed: int):
    """Parallel copies that replay the same traffic layouts on every call.

    Copy i plays seeds first_seed + i, + i + N_ENVS, ..., so a given number of
    episodes always covers the same layouts while N_ENVS stays the same.
    """
    env_id, env_config, n_envs = config.ENV_ID, dict(config.ENV_CONFIG), config.N_ENVS

    def maker(index: int):
        return lambda: Monitor(FixedLayouts(gym.make(env_id, config=env_config), first_seed + index, n_envs))

    return SubprocVecEnv([maker(index) for index in range(n_envs)])


def latest_run() -> Path:
    # Run folders start with a timestamp, and resumed runs sit in a chain folder.
    models = sorted(Path(config.RUNS_FOLDER).glob("**/model.zip"), key=lambda path: path.parent.name)
    if not models:
        raise SystemExit(f"No trained models under {config.RUNS_FOLDER}/. Run train.py first.")
    return models[-1].parent


def run_algo(run_dir: Path) -> str:
    """Read the algorithm from a folder named <date>_<time>_<algo>[_<name>]."""
    return run_dir.name.split("_")[2]


def load_best(run_dir: Path, path: Path | None = None) -> DQN | PPO:
    """Load a run's best model, or its last one if it has no best saved, or `path` if given.

    Training can get worse late on, so the last step is often not the best.
    """
    if path is None:
        path = run_dir / "best_model.zip"
    if not path.is_file():
        path = run_dir / "model.zip"
    print(f"Loading {path}")
    model_class = PPO if run_algo(run_dir) == "ppo" else DQN
    return model_class.load(path, device="cpu")


def trained_reward(run_dir: Path) -> dict:
    """Read a run's reward settings. Runs from before they were logged used the default."""
    run_log = run_dir / "run.txt"
    if not run_log.is_file():  # stopped before it finished
        return config.ENV_CONFIG
    for line in run_log.read_text(encoding="utf-8").splitlines():
        if line.startswith("env_config: "):
            return ast.literal_eval(line.removeprefix("env_config: "))
    return {}


class DrivingStats:
    """Adds up what happened in eval episodes, whichever reward they were scored on."""

    def __init__(self, n_envs: int):
        self.travelled = np.zeros(n_envs)
        self.steps = np.zeros(n_envs, dtype=int)
        self.distances = []
        self.lengths = []

    def update(self, local_vars: dict, _globals: dict | None = None) -> None:
        """Take one env's step, as evaluate_policy passes it to a callback."""
        i = local_vars["i"]
        # Each decision lasts a fixed simulated time, so speed gives the metres covered.
        self.travelled[i] += local_vars["info"]["speed"] / config.decisions_per_second()
        self.steps[i] += 1
        if local_vars["done"]:
            self.distances.append(float(self.travelled[i]))
            self.lengths.append(int(self.steps[i]))
            self.travelled[i] = 0
            self.steps[i] = 0

    def results(self) -> dict:
        lengths = np.array(self.lengths)
        return {
            "crash_rate": float(np.mean(lengths < config.max_episode_steps())),
            "mean_distance": float(np.mean(self.distances)),
            "mean_speed": float(np.sum(self.distances) / (np.sum(lengths) / config.decisions_per_second())),
        }


def score(model: DQN | PPO, episodes: int = config.EVAL_EPISODES, seed: int = config.EVAL_SEED) -> dict:
    env = make_eval_envs(seed)
    stats = DrivingStats(env.num_envs)
    rewards, lengths = evaluate_policy(
        model,
        env,
        n_eval_episodes=episodes,
        deterministic=True,
        return_episode_rewards=True,
        callback=stats.update,
    )
    env.close()
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(lengths)),
        **stats.results(),
    }


def describe(results: dict) -> str:
    return (
        f"mean_reward={results['mean_reward']:.2f} +/- {results['std_reward']:.2f}, "
        f"mean_steps={results['mean_steps']:.1f}/{config.max_episode_steps()}, "
        f"crash_rate={results['crash_rate']:.0%}, "
        f"mean_speed={results['mean_speed']:.1f}m/s, mean_distance={results['mean_distance']:.0f}m"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", help="Run folder. Defaults to the newest.")
    parser.add_argument("--episodes", type=int, default=config.EVAL_EPISODES)
    parser.add_argument("--model", type=Path, help="A .zip to score instead of the run's best_model.zip.")
    parser.add_argument(
        "--seed",
        type=int,
        default=config.EVAL_SEED,
        help="First traffic layout. Keep the default so every model drives the same roads.",
    )
    parser.add_argument("--config-reward", action="store_true", help="Use config.py's reward, not the run's own.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    if not args.config_reward:
        config.ENV_CONFIG = trained_reward(run_dir)
    print(f"Scoring {run_dir} over {args.episodes} episodes...")
    if args.model and not args.model.is_file():
        parser.error(f"--model file not found: {args.model}")
    result = describe(score(load_best(run_dir, args.model), args.episodes, args.seed))
    print(result)
    stamp = datetime.now().isoformat(timespec="minutes")
    with (run_dir / "eval.txt").open("a", encoding="utf-8") as log:
        model_note = f"  model={args.model.as_posix()}" if args.model else ""
        log.write(f"{stamp}{model_note}  episodes={args.episodes}  seed={args.seed}  reward={config.ENV_CONFIG}  {result}\n")
