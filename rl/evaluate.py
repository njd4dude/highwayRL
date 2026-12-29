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

RECORD_CHOICES = ["some", "crashes", "all", "none"]


# ---------------------------------------------------------------- starting an episode


def reset_to(env: gym.Env, start, options=None):
    """Reset to a start: a layout seed, or a pre-crash start.

    A pre-crash start is a dict with a layout and the actions the model took in it:
    the first `start_step` of them are replayed straight away, so the episode picks
    up a few decisions before the crash. The same layout and actions always give the
    same traffic. They're stepped on the unwrapped env so the Monitor doesn't count them.
    """
    is_layout_seed = not isinstance(start, dict)
    if is_layout_seed:
        return env.reset(seed=start, options=options)

    obs, info = env.reset(seed=start["layout"], options=options)

    # Fast way: the simulator was saved as it was after the replay, so just load it.
    if "snapshot" in start:
        sim = env.unwrapped
        saved = pickle.loads(start["snapshot"])
        sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random = saved
        return sim.observation_type.observe(), info

    # Slow way: replay the moves that led up to the start point.
    moves_before_start = start["actions"][: start["start_step"]]
    for action in moves_before_start:
        obs, _reward, terminated, truncated, info = env.unwrapped.step(action)
        if terminated or truncated:  # the replay is exact, so this shouldn't happen
            return env.reset(seed=start["layout"], options=options)
    return obs, info


def snapshot_after_replay(env: gym.Env, start: dict) -> bytes:
    """The simulator's state once a pre-crash start's lead-up has been replayed."""
    reset_to(env, start)
    sim = env.unwrapped
    state = (sim.road, sim.controlled_vehicles, sim.time, sim.steps, sim.done, sim._np_random)
    return pickle.dumps(state)


def with_snapshots(starts: list[dict], precrash: Path) -> list[dict]:
    """Pre-crash starts that carry a snapshot of the simulator at their start point.

    Training starts these from the snapshot rather than replaying the lead-up,
    which made pre-crash training a third slower: while one of the parallel envs
    replays, the others wait. Snapshots are made once and cached next to the
    .json, for these env settings and this highway-env version.
    """
    # The cache file's name changes whenever the starts or the env settings change.
    settings = (json.dumps(starts), config.ENV_ID, sorted(config.ENV_CONFIG.items()), highway_env.__version__)
    key = hashlib.sha256(repr(settings).encode()).hexdigest()[:16]
    cache = precrash.with_name(f"{precrash.stem}.snapshots-{key}.pkl")

    if cache.is_file():
        snapshots = pickle.loads(cache.read_bytes())
    else:
        print(f"Making snapshots of {len(starts)} pre-crash starts (once, cached in {cache.name})...")
        env = gym.make(config.ENV_ID, config=config.ENV_CONFIG)
        snapshots = []
        for start in starts:
            snapshots.append(snapshot_after_replay(env, start))
        env.close()
        cache.write_bytes(pickle.dumps(snapshots))

    starts_with_snapshots = []
    for start, snapshot in zip(starts, snapshots):
        starts_with_snapshots.append({**start, "snapshot": snapshot})
    return starts_with_snapshots


# ---------------------------------------------------------------- pre-crash starts


def precrash_starts(episodes: list[dict], lead: int | None = None) -> list[dict]:
    """Pre-crash starts from scored episodes: each crash, `lead` decisions before it
    (config.precrash_lead() by default: PRECRASH_LEAD seconds at the current decision rate).

    Early crashes are kept, unlike for --save-crashes: watching all 33 left out of the
    first set (before step HARD_MIN_STEPS) showed every one could have been avoided.
    A crash within `lead` decisions of the start begins at step 0.
    """
    if lead is None:
        lead = config.precrash_lead()
    starts = []
    for episode in episodes:
        if not episode["crashed"]:
            continue
        starts.append(
            dict(
                layout=episode["layout"],
                crash_step=episode["steps"],
                start_step=max(episode["steps"] - lead, 0),
                actions=episode["actions"],
            )
        )
    return starts


def split_precrash(starts: list[dict]) -> dict:
    """Hold out a share of pre-crash starts for testing, the same way every time."""
    shuffled = np.random.default_rng(config.PRECRASH_SPLIT_SEED).permutation(len(starts))
    how_many_held_out = round(len(starts) * config.PRECRASH_HELDOUT)
    held_out_numbers = set(shuffled[:how_many_held_out].tolist())

    train = []
    heldout = []
    for i, start in enumerate(starts):
        if i in held_out_numbers:
            heldout.append(start)
        else:
            train.append(start)
    return dict(lead=config.precrash_lead(), train=train, heldout=heldout)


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
    # Drop the "<date>_<time>_<algo>_" part of the folder name.
    label = re.sub(r"^\d{8}_\d{6}_[a-z]+_", "", source.name)
    if precrash.stem != "precrash":
        label += f"_{precrash.stem}"
    return run_dir / f"tested_on_{label}"


# ---------------------------------------------------------------- the envs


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
            pick = int(self.rng.integers(len(self.layouts)))
            return reset_to(self.env, self.layouts[pick], options)
        return self.env.reset(seed=seed, options=options)


def make_envs(seed: int | None = None, hard_layouts: list | None = None, hard_fraction: float = 0.0):
    """Parallel copies of the game, since one alone is very slow."""
    extra = {}
    if hard_layouts:
        extra["wrapper_class"] = HardLayouts
        extra["wrapper_kwargs"] = dict(layouts=hard_layouts, fraction=hard_fraction)
    return make_vec_env(
        config.ENV_ID,
        n_envs=config.N_ENVS,
        seed=seed,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=dict(config=config.ENV_CONFIG),
        **extra,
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
            next_layout = self.layouts.pop(0)
            return reset_to(self.env, next_layout, options)
        return self.env.reset(seed=None, options=options)


def make_eval_envs() -> SubprocVecEnv:
    """Parallel copies for scoring. `play_layouts` gives each one its layouts."""
    env_id = config.ENV_ID
    env_config = dict(config.ENV_CONFIG)

    def make_one_copy():
        return FixedLayouts(gym.make(env_id, config=env_config))

    return SubprocVecEnv([make_one_copy] * config.N_ENVS)


# ---------------------------------------------------------------- finding a run's model and settings


def latest_run() -> Path:
    """The newest run folder with a model.zip."""
    # Run folders start with a timestamp, and resumed runs sit in a chain folder,
    # so sort by the run folder's own name, not the full path.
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
    if run_algo(run_dir) == "ppo":
        return PPO.load(path, device="cpu")
    return DQN.load(path, device="cpu")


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


# ---------------------------------------------------------------- playing and scoring


def play_layouts(model: DQN | PPO, env: VecEnv, layouts: list) -> list[dict]:
    """Play each layout once with the model's best actions, spread over the copies.

    A layout can also be a pre-crash start (see reset_to); its counts start from the
    point it picks up. Returns one result per layout, in order: its reward, decisions
    made, metres covered, whether it crashed, and the actions taken.
    """
    n_copies = env.num_envs

    # Each copy plays its own block of layouts in order: with 200 layouts and 12
    # copies, copy 0 plays 0-16, copy 1 plays 17-33, and so on. 200 doesn't divide
    # by 12, so the first 8 blocks have 17 layouts and the last 4 have 16.
    # waiting[i] lists the layout numbers copy i still has to play.
    waiting = []
    for block in np.array_split(np.arange(len(layouts)), n_copies):
        waiting.append(block.tolist())
    for i in range(n_copies):
        layouts_for_copy = [layouts[number] for number in waiting[i]]
        env.env_method("set_layouts", layouts_for_copy, indices=[i])

    # playing[i] is the layout number copy i is on now, or None once it's done.
    playing = []
    for i in range(n_copies):
        playing.append(waiting[i].pop(0) if waiting[i] else None)

    # Running totals for the episode each copy is on.
    reward = np.zeros(n_copies)
    distance = np.zeros(n_copies)
    steps = np.zeros(n_copies, dtype=int)
    moves = [[] for _ in range(n_copies)]
    results = {}  # layout number -> result

    obs = env.reset()
    while len(results) < len(layouts):
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(actions)
        for i in range(n_copies):
            if playing[i] is None:  # this copy has finished its layouts
                continue
            reward[i] += rewards[i]
            # Each decision lasts a fixed simulated time, so speed gives the metres covered.
            distance[i] += infos[i]["speed"] / config.decisions_per_second()
            steps[i] += 1
            moves[i].append(int(actions[i]))
            if not dones[i]:
                continue

            # The episode is over: save its result and move this copy to its next layout.
            start = layouts[playing[i]]
            is_precrash_start = isinstance(start, dict)
            result = dict(
                layout=start["layout"] if is_precrash_start else int(start),
                reward=float(reward[i]),
                steps=int(steps[i]),
                distance=float(distance[i]),
                crashed=bool(infos[i]["crashed"]),
                actions=moves[i],
            )
            if is_precrash_start:
                result["start"] = start
            results[playing[i]] = result

            reward[i] = 0
            distance[i] = 0
            steps[i] = 0
            moves[i] = []
            playing[i] = waiting[i].pop(0) if waiting[i] else None

    in_order = []
    for number in range(len(layouts)):
        in_order.append(results[number])
    return in_order


def score(
    model: DQN | PPO,
    episodes: int = config.EVAL_EPISODES,
    seed: int = config.EVAL_SEED,
    env: VecEnv | None = None,
) -> dict:
    """Score the model on layouts seed to seed + episodes - 1.

    Pass `env` to reuse one set of copies, as mid-training evals do.
    """
    layouts = list(range(seed, seed + episodes))
    return score_starts(model, layouts, env)


def score_starts(model: DQN | PPO, starts: list, env: VecEnv | None = None) -> dict:
    """Score the model on a list of starts: layout seeds or pre-crash starts."""
    made_own_env = env is None
    if made_own_env:
        env = make_eval_envs()
    episodes = play_layouts(model, env, starts)
    if made_own_env:
        env.close()

    rewards = np.array([episode["reward"] for episode in episodes])
    steps = np.array([episode["steps"] for episode in episodes])
    distances = np.array([episode["distance"] for episode in episodes])
    crashed = [episode["crashed"] for episode in episodes]
    seconds_driven = np.sum(steps) / config.decisions_per_second()
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(steps)),
        "crash_rate": float(np.mean(crashed)),
        "mean_distance": float(np.mean(distances)),
        "mean_speed": float(np.sum(distances) / seconds_driven),
        "episodes": episodes,
    }


def episodes_to_record(episodes: list[dict], which: str) -> list[dict]:
    """Pick the scored episodes to film: see config.RECORD."""
    if which == "all":
        return episodes
    crashes = [episode for episode in episodes if episode["crashed"]]
    if which == "crashes":
        return crashes
    if which == "some":
        finished = [episode for episode in episodes if not episode["crashed"]]
        first_finished = finished[: config.RECORD_FINISHED]
        return sorted(crashes + first_finished, key=lambda episode: episode["layout"])
    return []


def describe(results: dict) -> str:
    """One line with the score, as printed and saved in eval.txt."""
    return (
        f"mean_reward={results['mean_reward']:.2f} +/- {results['std_reward']:.2f}, "
        f"mean_steps={results['mean_steps']:.1f}/{config.max_episode_steps()}, "
        f"crash_rate={results['crash_rate']:.0%}, "
        f"mean_speed={results['mean_speed']:.1f}m/s, mean_distance={results['mean_distance']:.0f}m"
    )


# ---------------------------------------------------------------- the command line


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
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
    return parser.parse_args()


def use_run_settings(run_dir: Path, args: argparse.Namespace) -> None:
    """Drive on the env and reward the run trained with, unless told otherwise."""
    config.ENV_ID = trained_env_id(run_dir)
    if not args.config_reward:
        config.ENV_CONFIG = trained_reward(run_dir)
    if args.target_speeds:
        action = {"type": "DiscreteMetaAction", "target_speeds": args.target_speeds}
        config.ENV_CONFIG = dict(config.ENV_CONFIG, action=action)


def add_to_eval_log(run_dir: Path, line: str) -> None:
    with (run_dir / "eval.txt").open("a", encoding="utf-8") as log:
        log.write(line + "\n")


def score_precrash_file(model, run_dir: Path, args, log_start: str) -> None:
    """--precrash: score from the pre-crash starts in a .json, and film some of them."""
    saved = json.loads(args.precrash.read_text(encoding="utf-8"))
    starts = saved[args.split]
    results = score_starts(model, starts)

    crashes = sum(episode["crashed"] for episode in results["episodes"])
    lead = saved.get("lead", config.PRECRASH_LEAD)
    result = (
        f"{crashes} of {len(starts)} crashed ({results['crash_rate']:.0%}) from {lead} "
        f"decisions before the original crash, {results['mean_steps']:.1f} decisions on average"
    )
    print(result)
    add_to_eval_log(run_dir, f"{log_start}  precrash={args.precrash.as_posix()}  split={args.split}  {result}")

    chosen = episodes_to_record(results["episodes"], args.record)
    if chosen:
        from rl.record_video import record_precrash  # draws frames, so only loaded when needed

        chosen_starts = [episode["start"] for episode in chosen]
        folder = precrash_video_folder(run_dir, args.precrash) / args.split
        record_precrash(model, chosen_starts, folder)


def save_precrash_file(model, run_dir: Path, episodes: list[dict], path: Path) -> None:
    """--save-precrash: save pre-crash starts from the crashes, and film them all."""
    split = split_precrash(precrash_starts(episodes))
    path.write_text(json.dumps(split) + "\n", encoding="utf-8")
    print(
        f"Saved {len(split['train'])} training and {len(split['heldout'])} held-out pre-crash starts to "
        f"{path}, early crashes included"
    )
    from rl.record_video import record_precrash

    for name in ("train", "heldout"):
        record_precrash(model, split[name], run_dir / path.stem / name)  # precrash.json: precrash/


def save_crash_layouts(episodes: list[dict], path: Path) -> None:
    """--save-crashes: save the layouts it crashed on, leaving out very early crashes."""
    hard = []
    for episode in episodes:
        if episode["crashed"] and episode["steps"] >= config.HARD_MIN_STEPS:
            hard.append(episode["layout"])
    path.write_text(json.dumps(hard) + "\n", encoding="utf-8")
    print(f"Saved {len(hard)} crashed layouts to {path}, leaving out crashes before step {config.HARD_MIN_STEPS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parse_args(parser)

    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    use_run_settings(run_dir, args)
    print(f"Scoring {run_dir} over {args.episodes} episodes...")
    if args.model and not args.model.is_file():
        parser.error(f"--model file not found: {args.model}")
    model = load_best(run_dir, args.model)

    # Every eval.txt line starts with the time, and the model if it isn't the default.
    log_start = datetime.now().isoformat(timespec="minutes")
    if args.model:
        log_start += f"  model={args.model.as_posix()}"

    if args.precrash:
        score_precrash_file(model, run_dir, args, log_start)
        return

    results = score(model, args.episodes, args.seed)
    result = describe(results)
    print(result)
    add_to_eval_log(
        run_dir, f"{log_start}  episodes={args.episodes}  seed={args.seed}  reward={config.ENV_CONFIG}  {result}"
    )

    if args.save_precrash:
        save_precrash_file(model, run_dir, results["episodes"], args.save_precrash)
    if args.save_crashes:
        save_crash_layouts(results["episodes"], args.save_crashes)

    chosen = episodes_to_record(results["episodes"], args.record)
    if chosen:
        from rl.record_video import record_episodes  # draws frames, so only loaded when needed

        record_episodes(run_dir, model, chosen)


if __name__ == "__main__":
    main()
