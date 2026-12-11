"""Score a trained agent with its best actions, reporting reward and crash rate.

Usage:
    python evaluate.py                  # newest run
    python evaluate.py runs/<run>       # a specific run folder
    python evaluate.py --config-reward  # on config.py's reward, not the run's own
    python evaluate.py runs/<run> --model runs/<run>/checkpoints/dqn_100000_steps.zip
    python evaluate.py runs/<run> --record all       # videos of every episode
    python evaluate.py runs/<run> --record none      # just the score, no videos
    python evaluate.py runs/<run> --episodes 1000 --seed 1000000 --record none --save-crashes hard.json
                                                     # find hard layouts for train.py --hard-layouts

Runs are scored on the reward they trained with by default. Mean speed, distance
and crash rate don't depend on the reward, so they compare across all runs. Each
score is added to `eval.txt` in the run folder.

Every score replays the same starting traffic layouts: N episodes are layouts
`--seed` to `--seed` + N - 1 (0 to N - 1 by default). So models are compared on the
same roads, and the same model always scores the same. Scores before 2026-12-10
used fresh random traffic each time.

After scoring, it replays some of the scored layouts with video, so each video
is exactly an episode in the score. By default that's every crash plus the
first 3 finished episodes; `--record crashes`, `all` or `none` change it. Videos
are saved in `<run>/videos/` as, for example, `layout-11_crashed_1.62.mp4`, and
each replay is checked against the score.
"""

import argparse
import ast
import json
from datetime import datetime
from pathlib import Path

import config  # first, to limit math threads before numpy and torch load

import gymnasium as gym
import highway_env
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv

gym.register_envs(highway_env)


class HardLayouts(gym.Wrapper):
    """Starts a share of training episodes from layouts the model has crashed on.

    The rest start from fresh random traffic, as without it.
    """

    def __init__(self, env: gym.Env, layouts: list[int], fraction: float):
        super().__init__(env)
        self.layouts = layouts
        self.fraction = fraction
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:  # the first reset seeds the env's own random numbers
            self.rng = np.random.default_rng(seed)
        if self.layouts and self.rng.random() < self.fraction:
            seed = int(self.rng.choice(self.layouts))
        return self.env.reset(seed=seed, options=options)


def make_envs(seed: int | None = None, hard_layouts: list[int] | None = None, hard_fraction: float = 0.0):
    """Parallel copies of the game, since one alone is very slow."""
    wrapper = dict(wrapper_class=HardLayouts, wrapper_kwargs=dict(layouts=hard_layouts, fraction=hard_fraction))
    return make_vec_env(
        config.ENV_ID,
        n_envs=config.N_ENVS,
        seed=seed,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=dict(config=config.ENV_CONFIG),
        **(wrapper if hard_layouts else {}),
    )


class FixedLayouts(gym.Wrapper):
    """Starts each episode from the next layout in its list.

    A layout is the seed the episode starts from. The traffic is random only when
    an episode starts, so the same seed always gives the same starting layout.
    Once the list runs out, episodes start from fresh random traffic.
    """

    def __init__(self, env: gym.Env, layouts=()):
        super().__init__(env)
        self.set_layouts(layouts)

    def set_layouts(self, layouts) -> None:
        self.layouts = list(layouts)

    def reset(self, *, seed=None, options=None):
        seed = self.layouts.pop(0) if self.layouts else None
        return self.env.reset(seed=seed, options=options)


def make_eval_envs() -> SubprocVecEnv:
    """Parallel copies for scoring. `play_layouts` gives each one its layouts."""
    env_id, env_config = config.ENV_ID, dict(config.ENV_CONFIG)
    return SubprocVecEnv([lambda: FixedLayouts(gym.make(env_id, config=env_config))] * config.N_ENVS)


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


def trained_env_id(run_dir: Path) -> str:
    """Read which env a run trained on. Runs stopped before run.txt keep the current one."""
    run_log = run_dir / "run.txt"
    if run_log.is_file():
        for line in run_log.read_text(encoding="utf-8").splitlines():
            if line.startswith("env: "):
                return line.removeprefix("env: ")
    return config.ENV_ID


def trained_reward(run_dir: Path) -> dict:
    """Read a run's reward settings. Runs from before they were logged used the default."""
    run_log = run_dir / "run.txt"
    if not run_log.is_file():  # stopped before it finished
        return config.ENV_CONFIG
    for line in run_log.read_text(encoding="utf-8").splitlines():
        if line.startswith("env_config: "):
            return ast.literal_eval(line.removeprefix("env_config: "))
    return {}


def play_layouts(model: DQN | PPO, env: VecEnv, layouts: list[int]) -> list[dict]:
    """Play each layout once with the model's best actions, spread over the copies.

    Returns one result per layout, in order: its reward, decisions made, metres
    covered and whether it crashed.
    """
    n_envs = env.num_envs
    # Each copy plays its own block in order: with 200 layouts and 12 copies,
    # copy 0 plays 0-16, copy 1 plays 17-33, and so on. 200 doesn't divide by 12,
    # so the first 8 blocks have 17 layouts and the last 4 have 16.
    queues = [block.tolist() for block in np.array_split(np.array(layouts, dtype=int), n_envs)]
    for i, queue in enumerate(queues):
        env.env_method("set_layouts", queue, indices=[i])
    playing = [queue.pop(0) if queue else None for queue in queues]
    reward = np.zeros(n_envs)
    distance = np.zeros(n_envs)
    steps = np.zeros(n_envs, dtype=int)
    results = {}

    obs = env.reset()
    while len(results) < len(layouts):
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(actions)
        for i in range(n_envs):
            if playing[i] is None:  # this copy has finished its layouts
                continue
            reward[i] += rewards[i]
            # Each decision lasts a fixed simulated time, so speed gives the metres covered.
            distance[i] += infos[i]["speed"] / config.decisions_per_second()
            steps[i] += 1
            if dones[i]:
                results[playing[i]] = dict(
                    layout=playing[i],
                    reward=float(reward[i]),
                    steps=int(steps[i]),
                    distance=float(distance[i]),
                    crashed=bool(infos[i]["crashed"]),
                )
                reward[i] = distance[i] = steps[i] = 0
                playing[i] = queues[i].pop(0) if queues[i] else None
    return [results[layout] for layout in layouts]


def score(
    model: DQN | PPO,
    episodes: int = config.EVAL_EPISODES,
    seed: int = config.EVAL_SEED,
    env: VecEnv | None = None,
) -> dict:
    """Score the model on layouts seed to seed + episodes - 1.

    Pass `env` to reuse one set of copies, as mid-training evals do.
    """
    own_env = env is None
    if own_env:
        env = make_eval_envs()
    episodes_played = play_layouts(model, env, list(range(seed, seed + episodes)))
    if own_env:
        env.close()
    rewards = np.array([episode["reward"] for episode in episodes_played])
    steps = np.array([episode["steps"] for episode in episodes_played])
    distances = np.array([episode["distance"] for episode in episodes_played])
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(steps)),
        "crash_rate": float(np.mean([episode["crashed"] for episode in episodes_played])),
        "mean_distance": float(np.mean(distances)),
        "mean_speed": float(np.sum(distances) / (np.sum(steps) / config.decisions_per_second())),
        "episodes": episodes_played,
    }


RECORD_CHOICES = ["some", "crashes", "all", "none"]


def episodes_to_record(episodes: list[dict], which: str) -> list[dict]:
    """Pick the scored episodes to film: see config.RECORD."""
    if which == "all":
        return episodes
    crashes = [episode for episode in episodes if episode["crashed"]]
    if which == "crashes":
        return crashes
    if which == "some":
        finished = [episode for episode in episodes if not episode["crashed"]][: config.RECORD_FINISHED]
        return sorted(crashes + finished, key=lambda episode: episode["layout"])
    return []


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
    parser.add_argument(
        "--record",
        choices=RECORD_CHOICES,
        default=config.RECORD,
        help="Which scored episodes get videos: crashes plus a few finished ones (some), or the others.",
    )
    parser.add_argument(
        "--save-crashes",
        type=Path,
        help="Save the crashed layouts to this .json, for train.py --hard-layouts. Use a --seed far from 0.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    config.ENV_ID = trained_env_id(run_dir)
    if not args.config_reward:
        config.ENV_CONFIG = trained_reward(run_dir)
    print(f"Scoring {run_dir} over {args.episodes} episodes...")
    if args.model and not args.model.is_file():
        parser.error(f"--model file not found: {args.model}")
    model = load_best(run_dir, args.model)
    results = score(model, args.episodes, args.seed)
    result = describe(results)
    print(result)
    stamp = datetime.now().isoformat(timespec="minutes")
    with (run_dir / "eval.txt").open("a", encoding="utf-8") as log:
        model_note = f"  model={args.model.as_posix()}" if args.model else ""
        log.write(f"{stamp}{model_note}  episodes={args.episodes}  seed={args.seed}  reward={config.ENV_CONFIG}  {result}\n")
    if args.save_crashes:
        hard = [e["layout"] for e in results["episodes"] if e["crashed"] and e["steps"] >= config.HARD_MIN_STEPS]
        args.save_crashes.write_text(json.dumps(hard) + "\n", encoding="utf-8")
        print(f"Saved {len(hard)} crashed layouts to {args.save_crashes}, leaving out crashes before step {config.HARD_MIN_STEPS}")
    chosen = episodes_to_record(results["episodes"], args.record)
    if chosen:
        from record_video import record_episodes  # draws frames, so only loaded when needed

        record_episodes(run_dir, model, chosen)
