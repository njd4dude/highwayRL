"""Train a DQN or PPO agent on highway-v0.

Every run says what it tests, with all three of these:
    python -m rl.train --name penalty10 --hypothesis "Fewer crashes" --change "Crash penalty -10"

Also takes `--algo ppo` for PPO, `--timesteps 50000` for a chosen length,
`--learning-rate 1e-4` or `--gamma 0.9` to override config.py, `--exploration-fraction 0.3`
for a DQN's epsilon to decay over 30% of the run instead of 10%, `--target-update-interval 500`
for a DQN's target network to update every 500 steps instead of 50, `--buffer-size 200000`
for a DQN to learn from its last 200,000 steps instead of 15,000, `--decisions-per-second 2`
to choose more often than once a second, `--default-reward` to train on
highway-env's reward rather than ENV_CONFIG, and `--collision-reward -2` or
`--high-speed-reward 2` to set the crash penalty or full-speed reward on top of
either, with `--right-lane-reward 0.5` doing the same for the rightmost lane's
reward. `--x-range 100` scales car distances by 100 m instead of 200 m, and can't
be combined with resuming a run that used another range. `--seed 1` sets the
run's random seed, so compare settings over several seeds, since one run can be
luck. When the run ends, it records videos of the final score's crashes and its
first 3 finished episodes; `--record crashes`, `all` or `none` change that.

To continue from a saved model, in a new run folder:
    python -m rl.train --resume runs/<run>/model.zip --timesteps 60000 --name ...

`--resume` also takes a file from a run's `checkpoints/`. `--timesteps` then means
additional steps, and the model keeps its saved learning rate unless you pass one.
Step counts carry on from the saved model, and so does its reward and other env
settings (config.py's ENV_CONFIG is only for new runs); options such as
`--collision-reward` change them, and the run prints what changed. A resumed DQN reloads the run's
`replay_buffer.pkl` when resuming from its `model.zip`. Other files, and runs from
before that was saved, start with an empty buffer.

Runs are grouped by env, then reward, in `runs/<env>/<reward group>/`, such as
`fast_highway/crash2`, so `tensorboard --logdir runs/fast_highway/crash2`
only shows reward curves that compare.
A resumed run goes in the same chain folder as the run it continues, so
`tensorboard --logdir runs/<env>/<group>/<chain>` shows the whole lineage from step 0.
If that run isn't in a chain yet, it moves into a new `<its name>_chain/base/`
folder in its group first, and the logs are updated to its new path. Inside a
chain, runs are grouped by settings: `base/` holds runs with the chain's first
settings, and a run that changes any (exploration, gamma, reward, pre-crash
starts...) goes in a branch folder named by what differs from `base/`, such as
`precrash30-500k-eps10/`. A resumed run that changes nothing stays in its
parent's folder. Chains from before branches (highway-v0's) stay flat.

Each run writes a unique folder under `runs/` and adds an entry to
docs/RUN_LOG.md. Ctrl+C stops early and still saves. Watch it with
`tensorboard --logdir runs`.
"""

import argparse
import ast
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import config  # first, to limit math threads before torch loads

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.save_util import load_from_pkl
from rl.demos import DemoDQN, load_corrections
from tools.about import about_from_log, describe_folders, write_about
import numpy as np

from rl.evaluate import (
    RECORD_CHOICES, describe, episodes_to_record, load_best, make_envs, make_eval_envs, run_algo, score, trained_env_id,
    trained_reward, with_snapshots,
)

MODELS = {"dqn": DQN, "ppo": PPO}

# Settings that put a resumed run in a different branch of its chain when they change.
BRANCH_HYPERPARAMETERS = (
    "learning_rate", "learning_rate_final", "gamma", "exploration_final_eps", "exploration_fraction",
    "target_update_interval", "buffer_size",
)

# Options named after the highway-env reward weights they set.
REWARD_OPTIONS = ("collision_reward", "high_speed_reward", "right_lane_reward")



# ---------------------------------------------------------------- during training


class LayoutEvalCallback(BaseCallback):
    """Scores the model on fixed layouts every `eval_freq` calls and keeps the best one.

    It's the same scoring as evaluate.py, on its own set of layouts, so the layouts
    that pick best_model.zip aren't the ones it's then scored on. Best means the
    farthest mean distance, the goal; reward depends on each run's reward settings.
    """

    def __init__(self, eval_env, episodes: int, seed: int, eval_freq: int, best_path: Path):
        super().__init__()
        self.eval_env = eval_env
        self.episodes = episodes
        self.seed = seed
        self.eval_freq = eval_freq
        self.best_path = best_path
        self.best_distance = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True
        results = score(self.model, self.episodes, self.seed, self.eval_env)
        for name in ("mean_reward", "crash_rate", "mean_distance", "mean_speed"):
            self.logger.record(f"eval/{name}", results[name])
        self.logger.record("eval/mean_ep_length", results["mean_steps"])
        self.logger.dump(self.num_timesteps)
        if results["mean_distance"] > self.best_distance:
            self.best_distance = results["mean_distance"]
            self.model.save(self.best_path / "best_model.zip")
        return True


def copy_into_buffer(old: ReplayBuffer, new: ReplayBuffer) -> None:
    """Copy a saved replay buffer into one of another size, oldest steps first.

    Each array is (steps per env, envs, ...). If the new one is smaller, only the
    newest steps fit.
    """
    if old.n_envs != new.n_envs:
        raise ValueError(f"Saved buffer has {old.n_envs} envs, this run has {new.n_envs}")

    # The buffer is a ring: once full, `pos` is where the oldest step is.
    # So oldest to newest is pos..end, then 0..pos.
    if old.full:
        oldest_first = np.r_[old.pos : old.buffer_size, 0 : old.pos]
    else:
        oldest_first = np.arange(old.pos)
    kept = oldest_first[-new.buffer_size :]  # the newest ones that fit

    for name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
        old_array = getattr(old, name, None)
        new_array = getattr(new, name, None)
        if old_array is not None and new_array is not None:
            new_array[: len(kept)] = old_array[kept]
    new.pos = len(kept) % new.buffer_size
    new.full = len(kept) == new.buffer_size


def linear_decay(start: float, final: float, from_progress: float):
    """A learning rate falling in a straight line from `start` to `final` over this run.

    SB3 passes the share of training left, counted from step 0 even on a resumed
    run, so `from_progress` is that share at this run's first step.
    """
    def schedule(progress_remaining: float) -> float:
        share_left = max(progress_remaining, 0.0) / from_progress
        return final + (start - final) * share_left

    schedule.start = start
    schedule.final = final
    return schedule


# ---------------------------------------------------------------- logs


def write_run_txt(
    run_dir: Path,
    model: BaseAlgorithm,
    algo: str,
    seconds: float,
    results: dict,
    hypothesis: str,
    change: str,
    seed: int | None,
    hard_note: str | None = None,
    teacher_note: str | None = None,
) -> None:
    """Write run.txt: what the run tested, its settings and its result."""
    lines = [
        f"hypothesis: {hypothesis}",
        f"change: {change}",
        f"env: {config.ENV_ID}",
        f"algo: {algo}",
        f"env_config: {config.ENV_CONFIG}",
        f"seed: {seed}",
        f"hard_layouts: {hard_note}",
        f"teacher: {teacher_note}",
        f"trained_at: {datetime.now().isoformat(timespec='seconds')}",
        f"total_steps: {model.num_timesteps}",
        f"train_seconds: {seconds:.0f}",
        f"result: {describe(results)}",
        "",
        "hyperparameters:",
    ]

    # A falling learning rate is a schedule function with .start and .final.
    learning_rate = model.learning_rate
    is_falling = callable(learning_rate)
    hyperparameters = dict(config.ALGORITHMS[algo]["kwargs"])
    hyperparameters["policy_kwargs"] = model.policy_kwargs  # the network it really has, from --net-arch or a resumed model
    hyperparameters["learning_rate"] = learning_rate.start if is_falling else learning_rate
    hyperparameters["gamma"] = model.gamma
    if is_falling:
        hyperparameters["learning_rate_final"] = learning_rate.final
    if isinstance(model, DQN):
        hyperparameters["exploration_fraction"] = model.exploration_fraction
        hyperparameters["exploration_final_eps"] = model.exploration_final_eps
        hyperparameters["target_update_interval"] = model.target_update_interval
        hyperparameters["buffer_size"] = model.buffer_size
    for key, value in hyperparameters.items():
        lines.append(f"  {key}: {value}")

    (run_dir / "run.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_to_run_log(run_dir: Path, results: dict, hypothesis: str, change: str) -> None:
    """Add the run's entry to docs/RUN_LOG.md, with its conclusion left as TODO."""
    entry = (
        f"\n### {run_dir.relative_to(config.RUNS_FOLDER).as_posix()}\n\n"
        f"- **Hypothesis:** {hypothesis}\n"
        f"- **Change:** {change}\n"
        f"- **Result:** {describe(results)} ({config.EVAL_EPISODES} episodes)\n"
        "- **Conclusion:** TODO\n"
    )
    with Path(config.RUN_LOG_FILE).open("a", encoding="utf-8") as log:
        log.write(entry)


def move_in_logs(old: str, new: str) -> None:
    """Point the logs' paths and names for a run folder at its new place under runs/."""
    # The old path, after "runs/", "`" or "### ", and not followed by more of a name.
    old_path = re.compile(rf"(runs/|`|### ){re.escape(old)}\b")
    for log_file in (config.RUN_LOG_FILE, config.EXPERIMENTS_SUMMARY_FILE, config.EXPERIMENTS_ARCHIVE_FILE):
        path = Path(log_file)
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as file:  # keep its line endings
            text = file.read()
        new_text = old_path.sub(rf"\g<1>{new}", text)
        if new_text != text:
            with path.open("w", encoding="utf-8", newline="") as file:
                file.write(new_text)


# ---------------------------------------------------------------- where a run goes: chains and branches


def starts_label(path: Path) -> str:
    """`500k` for runs/.../<stamp>_dqn_500k-.../precrash.json, plus the file's name if not precrash.json."""
    steps_in_name = re.match(r"^\d{8}_\d{6}_[a-z]+_(\d+k)-", path.parent.name)  # "20261210_183135_dqn_500k-"
    if steps_in_name:
        label = steps_in_name.group(1)
    else:
        label = re.sub(r"[^A-Za-z0-9]+", "", path.parent.name)  # letters and digits only
    stem = path.stem.removeprefix("precrash").strip("_")
    if stem:
        return f"{label}-{stem}"
    return label


def teacher_label(note: str) -> str:
    """`teach120` for a run.txt teacher line about 120 corrected crashes."""
    match = re.search(r"in (\d+) corrected crashes", note)
    if match:
        return f"teach{match.group(1)}"
    return "teach"


def run_settings(run_dir: Path) -> dict:
    """The settings a run trained with that decide its branch, read from its run.txt."""
    settings = {"env_config": {}, "starts": None, "teacher": None}
    # "120 pre-crash starts from runs/.../precrash.json, 30% of episodes"
    starts_line = re.compile(r"\d+ (pre-crash starts|layouts) from (.+), (\d+)% of episodes$")
    in_hyperparameters = False
    for line in (run_dir / "run.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("env_config: "):
            settings["env_config"] = ast.literal_eval(line.removeprefix("env_config: "))
        elif line.startswith("hard_layouts: "):
            match = starts_line.match(line.removeprefix("hard_layouts: "))
            if match:
                kind = "precrash" if match.group(1) == "pre-crash starts" else "hard"
                settings["starts"] = (kind, starts_label(Path(match.group(2))), int(match.group(3)))
        elif line.startswith("teacher: ") and line != "teacher: None":
            settings["teacher"] = teacher_label(line.removeprefix("teacher: "))
        elif line == "hyperparameters:":
            in_hyperparameters = True
        elif in_hyperparameters and line.startswith("  "):
            key, value = line.strip().split(": ", 1)
            if key in BRANCH_HYPERPARAMETERS:
                settings[key] = ast.literal_eval(value)
    return settings


def folder_tag(key: str, value) -> str:
    """A short folder-name word for one setting, like `eps10` or `crash2`."""
    # A setting the base had and this run doesn't. The usual one: a run resumed
    # from a falling learning rate carries on at a steady one, so it has no final rate.
    if value is None:
        if key == "learning_rate_final":
            return "lrsteady"
        return f"no{re.sub(r'[^A-Za-z0-9]+', '', key)}"[:24]
    if key == "learning_rate":
        return f"lr{value * 1e5:g}"
    if key == "learning_rate_final":
        return f"lrto{value * 1e5:g}"
    if key == "gamma":
        return f"gamma{value:g}".replace("0.", "0")
    if key == "exploration_final_eps":
        return f"eps{value * 100:g}"
    if key == "exploration_fraction":
        return f"expfrac{value * 100:g}"
    if key == "target_update_interval":
        return f"target{value}"
    if key == "buffer_size":
        return f"buffer{value / 1000:g}k"
    if key == "collision_reward":
        return f"crash{abs(value):g}"
    if key == "right_lane_reward":
        return f"right{value:g}"
    if key == "high_speed_reward":
        return f"speed{value:g}"
    if key == "normalize_reward":
        return "norm" if value else "raw"
    if key == "policy_frequency":
        return f"{value}hz"
    if key == "action":
        speeds = []
        for speed in value.get("target_speeds", []):
            speeds.append(f"{speed:g}")
        return "speeds" + "-".join(speeds)
    # Anything else: the key and value, letters, digits and dots only, at most 24 long.
    return re.sub(r"[^A-Za-z0-9.]+", "", f"{key}{value}")[:24]


def branch_name(base: dict, settings: dict) -> str:
    """`base`, or a name for what these settings change from the chain's base settings."""
    tags = []
    if settings["starts"] != base["starts"]:
        if settings["starts"] is None:
            tags.append("nostarts")
        else:
            kind, label, percent = settings["starts"]
            tags.append(f"{kind}{percent}-{label}")
    if settings.get("teacher") != base.get("teacher"):
        tags.append(settings.get("teacher") or "noteacher")
    for key in BRANCH_HYPERPARAMETERS:
        if settings.get(key) != base.get(key):
            tags.append(folder_tag(key, settings.get(key)))
    old_env, new_env = base["env_config"], settings["env_config"]
    for key in sorted(set(old_env) | set(new_env)):
        if old_env.get(key) != new_env.get(key):
            tags.append(folder_tag(key, new_env.get(key)))
    return "-".join(tags) or "base"


def chain_base(chain: Path) -> dict:
    """Settings of a chain's first run: the one in base/ with the fewest steps.

    Only base/ counts when it exists: a branch resumed from an early checkpoint can
    end on fewer steps than the base run it came from.
    """
    search_in = chain / "base" if (chain / "base").is_dir() else chain
    runs = []
    for run_txt in search_in.rglob("run.txt"):
        found = re.search(r"^total_steps: (\d+)$", run_txt.read_text(encoding="utf-8"), re.M)
        steps = int(found.group(1)) if found else 0
        runs.append((steps, run_txt.parent))
    fewest_steps = min(runs)  # ties go to the first path in sort order
    return run_settings(fewest_steps[1])


def run_folder_of(resume: Path) -> Path:
    """The run folder a saved .zip belongs to: its own, or the one above checkpoints/."""
    if resume.parent.name == "checkpoints":
        return resume.parent.parent
    return resume.parent


def move_into_new_chain(source: Path, resume: Path) -> tuple[Path, Path]:
    """Move a run not in a chain yet into a new chain folder's base/. Returns the chain and the moved resume file."""
    runs = Path(config.RUNS_FOLDER)
    # 20261106_142353_dqn_120k-default-seed2 -> default-seed2_chain
    label = re.sub(r"^\d{8}_\d{6}_[a-z]+_(\d+k-)?", "", source.name)
    chain = source.parent / f"{label}_chain"
    moved = chain / "base" / source.name
    moved.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(moved))
    print(f"Moved {source} into {moved.parent}")
    move_in_logs(source.relative_to(runs).as_posix(), moved.relative_to(runs).as_posix())
    return chain, moved / resume.relative_to(source)


def choose_run_folder(resume: Path | None, settings: dict | None = None) -> tuple[Path, Path | None]:
    """Where a new run goes, and the resume file's path after any move.

    Runs sit in a folder per env and reward, runs/<env>/<reward group>/, so the reward curves in
    one folder compare fairly. A run continuing another goes in that run's chain
    folder, in the branch for its settings (see branch_name). If the run it
    continues isn't in a chain yet, that run first moves into a new chain
    folder's base/, and the logs follow. Chains made before branches are flat:
    a run continuing one of those goes next to it.
    """
    if resume is None:
        return Path(config.RUNS_FOLDER) / config.reward_group(config.ENV_CONFIG), None

    source = run_folder_of(resume)
    if source.parent.name.endswith("_chain"):  # a flat chain from before branches
        return source.parent, resume
    if source.parent.parent.name.endswith("_chain"):  # chain/<branch>/<run>
        chain = source.parent.parent
    else:
        chain, resume = move_into_new_chain(source, resume)

    if settings:
        branch = branch_name(chain_base(chain), settings)
    else:
        branch = resume.parent.parent.name
    return chain / branch, resume


def settings_for_branch(
    resume: Path, chosen: dict, precrash: Path | None, hard_layouts: Path | None, hard_fraction: float
) -> dict:
    """The settings this resumed run will train with, to pick its branch folder.

    They start from the run it continues; options given now replace them.
    """
    settings = run_settings(run_folder_of(resume))
    settings["env_config"] = dict(config.ENV_CONFIG)
    if "learning_rate_final" in settings:  # a decayed parent: carry on at its final rate
        settings["learning_rate"] = settings.pop("learning_rate_final")
    for key, value in chosen.items():
        if value is not None:
            settings[key] = value

    starts_file = precrash or hard_layouts
    if starts_file:
        kind = "precrash" if precrash else "hard"
        settings["starts"] = (kind, starts_label(starts_file), round(hard_fraction * 100))
    else:
        settings["starts"] = None
    return settings


# ---------------------------------------------------------------- making the model


def model_overrides(learning_rate, net_arch, dqn_options: dict) -> dict:
    """The model settings this run changes from config.py's."""
    overrides = {}
    if learning_rate:
        overrides["learning_rate"] = learning_rate
    for key, value in dqn_options.items():
        if value is not None:
            overrides[key] = value
    if net_arch is not None:
        overrides["policy_kwargs"] = dict(net_arch=net_arch)
    return overrides


def load_for_resume(algo: str, resume: Path, env, seed, overrides: dict, buffer_size) -> BaseAlgorithm:
    """Load a saved model to keep training, with its replay buffer when there is one."""
    model = MODELS[algo].load(resume, env=env, device="cpu", custom_objects=overrides)
    model.set_random_seed(seed)
    buffer = resume.parent / "replay_buffer.pkl"
    if resume.name == "model.zip" and buffer.is_file():
        if buffer_size is None:
            model.load_replay_buffer(buffer)
        else:  # a different size: copy the steps across
            copy_into_buffer(load_from_pkl(buffer), model.replay_buffer)
        print(f"Loaded {buffer}: {model.replay_buffer.size() * config.N_ENVS} steps")
    return model


def set_learning_rate(model, learning_rate, learning_rate_final, timesteps, resumed: bool) -> None:
    """Fix the learning rate: carry on from a decayed parent, or fall over this run."""
    if callable(model.learning_rate) and learning_rate_final is None:  # a decayed parent
        model.learning_rate = learning_rate or model.learning_rate.final
        model._setup_lr_schedule()
    if learning_rate_final is not None:
        if callable(model.learning_rate):
            start_rate = model.learning_rate.final
        else:
            start_rate = model.learning_rate
        from_progress = timesteps / (model.num_timesteps + timesteps) if resumed else 1.0
        model.learning_rate = linear_decay(learning_rate or start_rate, learning_rate_final, from_progress)
        model._setup_lr_schedule()
        print(f"Learning rate falls from {model.learning_rate.start:g} to {learning_rate_final:g} over this run")


def make_callbacks(algo_settings: dict, algo: str, eval_env, run_dir: Path) -> list:
    """Save checkpoints, and score the model now and then to keep the best one.

    These count calls, and each call is one step of every env.
    """
    checkpoint_calls = max(algo_settings["checkpoint_steps"] // config.N_ENVS, 1)
    eval_calls = max(algo_settings["eval_steps"] * config.decisions_per_second() // config.N_ENVS, 1)
    return [
        CheckpointCallback(save_freq=checkpoint_calls, save_path=str(run_dir / "checkpoints"), name_prefix=algo),
        LayoutEvalCallback(
            eval_env,
            episodes=config.TRAIN_EVAL_EPISODES,
            seed=config.TRAIN_EVAL_SEED,
            eval_freq=eval_calls,
            best_path=run_dir,
        ),
    ]


# ---------------------------------------------------------------- one run, start to finish


def train(
    algo: str,
    timesteps: int | None,
    name: str,
    hypothesis: str,
    change: str,
    learning_rate: float | None = None,
    resume: Path | None = None,
    seed: int | None = None,
    gamma: float | None = None,
    exploration_fraction: float | None = None,
    target_update_interval: int | None = None,
    buffer_size: int | None = None,
    record: str = config.RECORD,
    hard_layouts: Path | None = None,
    hard_fraction: float = config.HARD_FRACTION,
    precrash: Path | None = None,
    exploration_final_eps: float | None = None,
    learning_rate_final: float | None = None,
    corrections: Path | None = None,
    demo_batch: int = 4,
    margin: float = 0.8,
    margin_weight: float = 1.0,
    net_arch: list[int] | None = None,
) -> Path:
    algo_settings = config.ALGORITHMS[algo]
    timesteps = timesteps or algo_settings["timesteps"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dqn_options = dict(
        gamma=gamma, exploration_fraction=exploration_fraction, exploration_final_eps=exploration_final_eps,
        target_update_interval=target_update_interval, buffer_size=buffer_size,
    )

    # 1. The settings that pick a resumed run's branch folder.
    branch_settings = None
    if resume:
        chosen = dict(learning_rate=learning_rate, learning_rate_final=learning_rate_final, **dqn_options)
        branch_settings = settings_for_branch(resume, chosen, precrash, hard_layouts, hard_fraction)

    # 2. Corrected crashes to learn from, if any.
    teacher_note = None
    if corrections:
        demos = load_corrections(corrections)
        n_crashes = len(json.loads(corrections.read_text(encoding="utf-8"))["corrections"])
        teacher_note = (f"{len(demos['actions'])} decisions in {n_crashes} corrected crashes from {corrections.as_posix()}, "
                        f"{demo_batch} a batch, margin {margin:g}, weight {margin_weight:g}")
    if branch_settings is not None:
        branch_settings["teacher"] = teacher_label(teacher_note) if teacher_note else None

    # 3. The run folder.
    folder, resume = choose_run_folder(resume, branch_settings)
    run_dir = folder / f"{stamp}_{algo}_{name}"
    run_dir.mkdir(parents=True)
    write_about(run_dir, change, hypothesis, more="Training; the result is added when it ends.")
    print(f"Run folder: {run_dir}")

    # 4. The envs, with hard starts mixed in if asked.
    hard = None
    if hard_layouts:
        hard = json.loads(hard_layouts.read_text(encoding="utf-8"))
    if precrash:  # only the training share: the held-out starts are for testing
        train_starts = json.loads(precrash.read_text(encoding="utf-8"))["train"]
        hard = with_snapshots(train_starts, precrash)
    env = make_envs(seed, hard, hard_fraction)
    if hard:
        kind = "pre-crash starts" if precrash else "hard layouts"
        print(f"{hard_fraction:.0%} of training episodes start from {len(hard)} {kind} in {precrash or hard_layouts}")
    eval_env = make_eval_envs()

    # 5. The model: new, or loaded to carry on.
    overrides = model_overrides(learning_rate, net_arch, dqn_options)
    if resume:
        model = load_for_resume(algo, resume, env, seed, overrides, buffer_size)
        change = f"{change} (resumed from {resume.as_posix()})"
    else:
        model = MODELS[algo](env=env, device="cpu", seed=seed, **{**algo_settings["kwargs"], **overrides})
    set_learning_rate(model, learning_rate, learning_rate_final, timesteps, resumed=resume is not None)
    if corrections:  # the same DQN, plus the margin loss on the corrections (see demos.py)
        model.__class__ = DemoDQN
        model.set_demos(demos, demo_batch, margin, margin_weight)
        print(f"Teacher: {teacher_note}")
    model.set_logger(configure(str(run_dir / "tb"), ["stdout", "tensorboard"]))

    # 6. Train.
    start = datetime.now()
    try:
        model.learn(
            total_timesteps=timesteps,
            callback=make_callbacks(algo_settings, algo, eval_env, run_dir),
            log_interval=algo_settings["log_interval"],
            reset_num_timesteps=resume is None,
        )
    except KeyboardInterrupt:
        print("\nInterrupted; saving the partially trained model.")
    seconds = (datetime.now() - start).total_seconds()

    model.save(run_dir / "model.zip")
    if isinstance(model, DQN):
        model.save_replay_buffer(run_dir / "replay_buffer.pkl")
    env.close()
    eval_env.close()

    # 7. Score the best model, film some episodes, and write the logs.
    print(f"Final eval over {config.EVAL_EPISODES} episodes...")
    best = load_best(run_dir)
    results = score(best)
    print(describe(results))
    chosen_episodes = episodes_to_record(results["episodes"], record)
    if chosen_episodes:
        from rl.record_video import record_episodes  # draws frames, so only loaded when needed

        record_episodes(run_dir, best, chosen_episodes)

    hard_note = None
    if hard:
        kind = "pre-crash starts" if precrash else "layouts"
        hard_note = f"{len(hard)} {kind} from {(precrash or hard_layouts).as_posix()}, {hard_fraction:.0%} of episodes"
    write_run_txt(run_dir, model, algo, seconds, results, hypothesis, change, seed, hard_note, teacher_note)
    add_to_run_log(run_dir, results, hypothesis, change)
    about_from_log(run_dir)
    describe_folders()  # its group, chain and branch folders
    print(f"Saved models to {run_dir}")
    return run_dir


# ---------------------------------------------------------------- the command line


def env_config_from_args(args: argparse.Namespace, parent: dict | None = None) -> dict:
    """The env settings for this run: its options applied to ENV_CONFIG, or for a
    resumed run to the settings of the run it continues, so a resumed run keeps
    its reward unless an option changes it."""
    if args.default_reward:
        env_config = {"duration": config.EPISODE_SECONDS}
    elif parent is not None:
        env_config = dict(parent)
    else:
        env_config = dict(config.ENV_CONFIG)
    for name in REWARD_OPTIONS:
        value = getattr(args, name)
        if value is not None:
            env_config[name] = value
    if args.decisions_per_second is not None:
        env_config.update(config.decision_rate_config(args.decisions_per_second))
    if args.x_range is not None:
        env_config["observation"] = config.observation_with_x_range(args.x_range)
    if args.target_speeds is not None:
        env_config["action"] = {"type": "DiscreteMetaAction", "target_speeds": args.target_speeds}
    return env_config


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--algo", choices=config.ALGORITHMS, default="dqn")
    parser.add_argument("--timesteps", type=int, help="Defaults to the algorithm's value in config.py.")
    parser.add_argument("--learning-rate", type=float, help="Defaults to the algorithm's value in config.py.")
    parser.add_argument(
        "--learning-rate-final",
        type=float,
        help="Lower the learning rate in a straight line over this run, from --learning-rate (or the "
        "resumed model's) to this, so the model settles. A run resumed from it carries on at this rate.",
    )
    parser.add_argument("--gamma", type=float, help="Defaults to the algorithm's value in config.py.")
    parser.add_argument(
        "--exploration-fraction",
        type=float,
        help="DQN only: share of this run's steps that epsilon decays over. Defaults to 0.1.",
    )
    parser.add_argument(
        "--exploration-final-eps",
        type=float,
        help="DQN only: the share of random actions epsilon settles at. Defaults to 0.05. "
        "A resumed run is already there, so this sets its exploration.",
    )
    parser.add_argument(
        "--target-update-interval",
        type=int,
        help="DQN only: steps between target network updates. Defaults to 50.",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        help="DQN only: steps the replay buffer holds. Defaults to 15,000. Resuming keeps the saved steps.",
    )
    parser.add_argument("--default-reward", action="store_true", help="Ignore ENV_CONFIG for this run.")
    parser.add_argument("--collision-reward", type=float, help="Crash reward, like -2. Works with --default-reward.")
    parser.add_argument("--high-speed-reward", type=float, help="Full-speed reward, like 2. Works with --default-reward.")
    parser.add_argument("--right-lane-reward", type=float, help="Rightmost lane reward, like 0.5. Works with --default-reward.")
    parser.add_argument("--decisions-per-second", type=int, help="Defaults to 1. Scale --timesteps and --gamma to match.")
    parser.add_argument(
        "--target-speeds",
        type=float,
        nargs="+",
        help="Speeds (m/s) faster/slower step between, like 0 5 10 15 20 25 30. Defaults to highway-env's 20 25 30.",
    )
    parser.add_argument("--x-range", type=float, help="Metres that car distances are scaled by. Defaults to 200.")
    parser.add_argument(
        "--hard-layouts",
        type=Path,
        help="A .json of layouts from evaluate.py --save-crashes. Some training episodes start from them.",
    )
    parser.add_argument(
        "--precrash",
        type=Path,
        help="A .json from evaluate.py --save-precrash. Some training episodes start from its training "
        "starts, a few decisions before a crash; its held-out ones aren't used.",
    )
    parser.add_argument(
        "--hard-fraction",
        type=float,
        default=config.HARD_FRACTION,
        help="Share of training episodes that start from a hard layout or pre-crash start. Defaults to 0.3.",
    )
    parser.add_argument(
        "--record",
        choices=RECORD_CHOICES,
        default=config.RECORD,
        help="Which of the final score's episodes get videos: crashes plus a few finished ones (some), or the others.",
    )
    parser.add_argument(
        "--corrections",
        type=Path,
        help="A corrections.json from correct_crashes.py. Adds DQfD's margin loss on its moves (see demos.py). DQN only.",
    )
    parser.add_argument("--demo-batch", type=int, default=4, help="Corrections added to each training batch. Defaults to 4.")
    parser.add_argument("--margin", type=float, default=0.8, help="How far the teacher's move must lead. Defaults to 0.8.")
    parser.add_argument("--margin-weight", type=float, default=1.0, help="The margin loss's weight against the TD loss. Defaults to 1.")
    parser.add_argument("--net-arch", type=int, nargs="+",
                        help="Hidden layer sizes, like 64 64. Defaults to config.py's 256 256. DQN from scratch only.")
    parser.add_argument("--seed", type=int, help="Repeat a setting with different seeds to see how much is luck.")
    parser.add_argument("--resume", type=Path, help="A saved .zip to continue from. Sets the algorithm too.")
    parser.add_argument("--name", required=True, help="Short label for the folder, like penalty10.")
    parser.add_argument("--hypothesis", required=True, help="What this run should show.")
    parser.add_argument("--change", required=True, help="What differs from the run it builds on.")
    return parser


def print_env_changes(parent: dict, now: dict) -> None:
    """Say which env settings a resumed run changes from the run it continues."""
    changed = {}
    for key in set(parent) | set(now):
        if parent.get(key) != now.get(key):
            changed[key] = (parent.get(key), now.get(key))
    if changed:
        print(f"Env settings changed from the resumed run: {changed}")
    else:
        print("Env settings kept from the resumed run")


def check_options(parser, args, algo: str) -> None:
    """Refuse options that don't go together."""
    dqn_only = (args.exploration_fraction, args.exploration_final_eps, args.target_update_interval, args.buffer_size)
    uses_dqn_only = False
    for option in dqn_only:
        if option is not None:
            uses_dqn_only = True
    if algo != "dqn" and uses_dqn_only:
        parser.error("--exploration-fraction, --exploration-final-eps, --target-update-interval and "
                     "--buffer-size only apply to DQN")
    if args.net_arch and (algo != "dqn" or args.resume):
        parser.error("--net-arch only applies to DQN runs from scratch: a resumed model keeps its network")
    if args.corrections and algo != "dqn":
        parser.error("--corrections only applies to DQN")
    if args.hard_layouts and args.precrash:
        parser.error("use --hard-layouts or --precrash, not both")


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()

    # A resumed run takes its algorithm and env settings from the run it continues.
    algo = args.algo
    parent_env_config = None
    if args.resume:
        if not args.resume.is_file():
            parser.error(f"--resume file not found: {args.resume}")
        source = run_folder_of(args.resume)
        algo = run_algo(source)
        if trained_env_id(source) != config.ENV_ID:
            parser.error(f"{args.resume} trained on {trained_env_id(source)}, but config.py uses {config.ENV_ID}")
        parent_env_config = trained_reward(source)
    config.ENV_CONFIG = env_config_from_args(args, parent_env_config)
    if parent_env_config is not None:
        print_env_changes(parent_env_config, config.ENV_CONFIG)

    check_options(parser, args, algo)
    train(
        algo, args.timesteps, args.name, args.hypothesis, args.change,
        learning_rate=args.learning_rate,
        resume=args.resume,
        seed=args.seed,
        gamma=args.gamma,
        exploration_fraction=args.exploration_fraction,
        target_update_interval=args.target_update_interval,
        buffer_size=args.buffer_size,
        record=args.record,
        hard_layouts=args.hard_layouts,
        hard_fraction=args.hard_fraction,
        precrash=args.precrash,
        exploration_final_eps=args.exploration_final_eps,
        learning_rate_final=args.learning_rate_final,
        corrections=args.corrections,
        demo_batch=args.demo_batch,
        margin=args.margin,
        margin_weight=args.margin_weight,
        net_arch=args.net_arch,
    )


if __name__ == "__main__":
    main()
