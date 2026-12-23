"""Score a trained agent with its best actions, reporting reward and crash rate.

Usage:
    python -m rl.evaluate                  # newest run
    python -m rl.evaluate runs/<run>       # a specific run folder
    python -m rl.evaluate --config-reward  # on config.py's reward, not the run's own
    python -m rl.evaluate runs/<run> --model runs/<run>/checkpoints/dqn_100000_steps.zip
    python -m rl.evaluate runs/<run> --record all       # videos of every episode
    python -m rl.evaluate runs/<run> --record none      # just the score, no videos
    python -m rl.evaluate runs/<run> --episodes 1000 --seed 1000000 --record none --save-crashes hard.json
                                                     # find hard layouts for train.py --hard-layouts
    python -m rl.evaluate runs/<run> --model runs/<run>/model.zip --episodes 1000 --seed 1000000 \
        --record none --save-precrash precrash.json  # pre-crash starts for train.py --precrash, with videos
    python -m rl.evaluate runs/<run> --precrash precrash.json --split heldout
                                                     # score from the held-out pre-crash starts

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
import hashlib
import json
import pickle
import re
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


def reset_to(env: gym.Env, start, options=None):
    """Reset to a start: a layout seed, or a pre-crash start.

    A pre-crash start is a dict with a layout and the actions the model took in it:
    the first `start_step` of them are replayed straight away, so the episode picks
    up a few decisions before the crash. The same layout and actions always give the
    same traffic. They're stepped on the unwrapped env so the Monitor doesn't count them.
    """
    if not isinstance(start, dict):
        return env.reset(seed=start, options=options)
    obs, info = env.reset(seed=start["layout"], options=options)
    if "snapshot" in start:  # the simulator as it was after the replay: no replay needed
        sim = env.unwrapped
        sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random = pickle.loads(start["snapshot"])
        return sim.observation_type.observe(), info
    for action in start["actions"][: start["start_step"]]:
        obs, _reward, terminated, truncated, info = env.unwrapped.step(action)
        if terminated or truncated:  # the replay is exact, so this shouldn't happen
            return env.reset(seed=start["layout"], options=options)
    return obs, info


def snapshot_after_replay(env: gym.Env, start: dict) -> bytes:
    """The simulator's state once a pre-crash start's lead-up has been replayed."""
    reset_to(env, start)
    sim = env.unwrapped
    return pickle.dumps((sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random))


def with_snapshots(starts: list[dict], precrash: Path) -> list[dict]:
    """Pre-crash starts that carry a snapshot of the simulator at their start point.

    Training starts these from the snapshot rather than replaying the lead-up,
    which made pre-crash training a third slower: while one of the parallel envs
    replays, the others wait. Snapshots are made once and cached next to the
    .json, for these env settings and this highway-env version.
    """
    key = hashlib.sha256(
        repr((json.dumps(starts), config.ENV_ID, sorted(config.ENV_CONFIG.items()), highway_env.__version__)).encode()
    ).hexdigest()[:16]
    cache = precrash.with_name(f"{precrash.stem}.snapshots-{key}.pkl")
    if cache.is_file():
        snapshots = pickle.loads(cache.read_bytes())
    else:
        print(f"Making snapshots of {len(starts)} pre-crash starts (once, cached in {cache.name})...")
        env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
        snapshots = [snapshot_after_replay(env, start) for start in starts]
        env.close()
        cache.write_bytes(pickle.dumps(snapshots))
    return [{**start, "snapshot": snapshot} for start, snapshot in zip(starts, snapshots)]


def precrash_starts(episodes: list[dict], lead: int | None = None) -> list[dict]:
    """Pre-crash starts from scored episodes: each crash, `lead` decisions before it
    (config.precrash_lead() by default: PRECRASH_LEAD seconds at the current decision rate).

    Early crashes are kept, unlike for --save-crashes: watching all 33 left out of the
    first set (before step HARD_MIN_STEPS) showed every one could have been avoided.
    A crash within `lead` decisions of the start begins at step 0.
    """
    if lead is None:
        lead = config.precrash_lead()
    return [
        dict(
            layout=episode["layout"],
            crash_step=episode["steps"],
            start_step=max(episode["steps"] - lead, 0),
            actions=episode["actions"],
        )
        for episode in episodes
        if episode["crashed"]
    ]


def split_precrash(starts: list[dict]) -> dict:
    """Hold out a share of pre-crash starts for testing, the same way every time."""
    order = np.random.default_rng(config.PRECRASH_SPLIT_SEED).permutation(len(starts))
    held = set(order[: round(len(starts) * config.PRECRASH_HELDOUT)].tolist())
    return dict(
        lead=config.precrash_lead(),
        train=[start for i, start in enumerate(starts) if i not in held],
        heldout=[start for i, start in enumerate(starts) if i in held],
    )


def precrash_video_folder(run_dir: Path, precrash: Path) -> Path:
    """Where videos of a model driving from a .json's pre-crash starts go.

    The run's own starts (its own crashes, made with --save-precrash) go in
    precrash/. Starts from another run go in tested_on_<that run>/, named after the
    run that crashed, plus the file's name if it isn't precrash.json, so the two
    kinds of pre-crash video never share a folder.
    """
    source = precrash.resolve().parent
    if source == run_dir.resolve() and precrash.stem == "precrash":
        return run_dir / "precrash"
    label = re.sub(r"^\d{8}_\d{6}_[a-z]+_", "", source.name)
    if precrash.stem != "precrash":
        label += f"_{precrash.stem}"
    return run_dir / f"tested_on_{label}"


class HardLayouts(gym.Wrapper):
    """Starts a share of training episodes from hard starts: layouts the model has
    crashed on, or pre-crash starts (see reset_to).

    The rest start from fresh random traffic, as without it.
    """

    def __init__(self, env: gym.Env, layouts: list, fraction: float):
        super().__init__(env)
        self.layouts = layouts
        self.fraction = fraction
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:  # the first reset seeds the env's own random numbers
            self.rng = np.random.default_rng(seed)
        if self.layouts and self.rng.random() < self.fraction:
            return reset_to(self.env, self.layouts[int(self.rng.integers(len(self.layouts)))], options)
        return self.env.reset(seed=seed, options=options)


def make_envs(seed: int | None = None, hard_layouts: list | None = None, hard_fraction: float = 0.0):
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
    An entry can also be a pre-crash start (see reset_to). Once the list runs out,
    episodes start from fresh random traffic.
    """

    def __init__(self, env: gym.Env, layouts=()):
        super().__init__(env)
        self.set_layouts(layouts)

    def set_layouts(self, layouts) -> None:
        self.layouts = list(layouts)

    def reset(self, *, seed=None, options=None):
        if self.layouts:
            return reset_to(self.env, self.layouts.pop(0), options)
        return self.env.reset(seed=None, options=options)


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


def play_layouts(model: DQN | PPO, env: VecEnv, layouts: list) -> list[dict]:
    """Play each layout once with the model's best actions, spread over the copies.

    A layout can also be a pre-crash start (see reset_to); its counts start from the
    point it picks up. Returns one result per layout, in order: its reward, decisions
    made, metres covered, whether it crashed, and the actions taken.
    """
    n_envs = env.num_envs
    # Each copy plays its own block in order: with 200 layouts and 12 copies,
    # copy 0 plays 0-16, copy 1 plays 17-33, and so on. 200 doesn't divide by 12,
    # so the first 8 blocks have 17 layouts and the last 4 have 16.
    queues = [block.tolist() for block in np.array_split(np.arange(len(layouts)), n_envs)]
    for i, queue in enumerate(queues):
        env.env_method("set_layouts", [layouts[k] for k in queue], indices=[i])
    playing = [queue.pop(0) if queue else None for queue in queues]
    reward = np.zeros(n_envs)
    distance = np.zeros(n_envs)
    steps = np.zeros(n_envs, dtype=int)
    taken = [[] for _ in range(n_envs)]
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
            taken[i].append(int(actions[i]))
            if dones[i]:
                start = layouts[playing[i]]
                results[playing[i]] = dict(
                    layout=start["layout"] if isinstance(start, dict) else int(start),
                    reward=float(reward[i]),
                    steps=int(steps[i]),
                    distance=float(distance[i]),
                    crashed=bool(infos[i]["crashed"]),
                    actions=taken[i],
                )
                if isinstance(start, dict):
                    results[playing[i]]["start"] = start
                reward[i] = distance[i] = steps[i] = 0
                taken[i] = []
                playing[i] = queues[i].pop(0) if queues[i] else None
    return [results[k] for k in range(len(layouts))]


def score(
    model: DQN | PPO,
    episodes: int = config.EVAL_EPISODES,
    seed: int = config.EVAL_SEED,
    env: VecEnv | None = None,
) -> dict:
    """Score the model on layouts seed to seed + episodes - 1.

    Pass `env` to reuse one set of copies, as mid-training evals do.
    """
    return score_starts(model, list(range(seed, seed + episodes)), env)


def score_starts(model: DQN | PPO, starts: list, env: VecEnv | None = None) -> dict:
    """Score the model on a list of starts: layout seeds or pre-crash starts."""
    own_env = env is None
    if own_env:
        env = make_eval_envs()
    episodes_played = play_layouts(model, env, starts)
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
        "--target-speeds",
        type=float,
        nargs="+",
        help="Drive with these target speeds instead of the run's own, like 10 15 20 25 30.",
    )
    parser.add_argument(
        "--record",
        choices=RECORD_CHOICES,
        default=config.RECORD,
        help="Which scored episodes get videos: crashes plus a few finished ones (some), or the others.",
    )
    parser.add_argument(
        "--save-precrash",
        type=Path,
        help=f"Save pre-crash starts ({config.PRECRASH_LEAD} s before each crash) to this .json, "
        "split into train and held-out, for train.py --precrash, and film them all into "
        "<run>/<the file's name>/. Use a --seed far from 0, and the --model that will be trained on.",
    )
    parser.add_argument("--precrash", type=Path, help="Score from the pre-crash starts in this .json instead.")
    parser.add_argument("--split", choices=["train", "heldout"], default="heldout", help="Which --precrash starts.")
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
    if args.target_speeds:
        config.ENV_CONFIG = dict(config.ENV_CONFIG, action={"type": "DiscreteMetaAction", "target_speeds": args.target_speeds})
    print(f"Scoring {run_dir} over {args.episodes} episodes...")
    if args.model and not args.model.is_file():
        parser.error(f"--model file not found: {args.model}")
    model = load_best(run_dir, args.model)
    stamp = datetime.now().isoformat(timespec="minutes")
    model_note = f"  model={args.model.as_posix()}" if args.model else ""
    if args.precrash:
        saved = json.loads(args.precrash.read_text(encoding="utf-8"))
        starts = saved[args.split]
        results = score_starts(model, starts)
        crashes = sum(episode["crashed"] for episode in results["episodes"])
        result = (
            f"{crashes} of {len(starts)} crashed ({results['crash_rate']:.0%}) from {saved.get('lead', config.PRECRASH_LEAD)} "
            f"decisions before the original crash, {results['mean_steps']:.1f} decisions on average"
        )
        print(result)
        with (run_dir / "eval.txt").open("a", encoding="utf-8") as log:
            log.write(f"{stamp}{model_note}  precrash={args.precrash.as_posix()}  split={args.split}  {result}\n")
        chosen = episodes_to_record(results["episodes"], args.record)
        if chosen:
            from rl.record_video import record_precrash

            record_precrash(model, [episode["start"] for episode in chosen], precrash_video_folder(run_dir, args.precrash) / args.split)
        raise SystemExit
    results = score(model, args.episodes, args.seed)
    result = describe(results)
    print(result)
    with (run_dir / "eval.txt").open("a", encoding="utf-8") as log:
        log.write(f"{stamp}{model_note}  episodes={args.episodes}  seed={args.seed}  reward={config.ENV_CONFIG}  {result}\n")
    if args.save_precrash:
        split = split_precrash(precrash_starts(results["episodes"]))
        args.save_precrash.write_text(json.dumps(split) + "\n", encoding="utf-8")
        print(
            f"Saved {len(split['train'])} training and {len(split['heldout'])} held-out pre-crash starts to "
            f"{args.save_precrash}, early crashes included"
        )
        from rl.record_video import record_precrash

        for name in ("train", "heldout"):
            record_precrash(model, split[name], run_dir / args.save_precrash.stem / name)  # precrash.json: precrash/
    if args.save_crashes:
        hard = [e["layout"] for e in results["episodes"] if e["crashed"] and e["steps"] >= config.HARD_MIN_STEPS]
        args.save_crashes.write_text(json.dumps(hard) + "\n", encoding="utf-8")
        print(f"Saved {len(hard)} crashed layouts to {args.save_crashes}, leaving out crashes before step {config.HARD_MIN_STEPS}")
    chosen = episodes_to_record(results["episodes"], args.record)
    if chosen:
        from rl.record_video import record_episodes  # draws frames, so only loaded when needed

        record_episodes(run_dir, model, chosen)
