"""Write a short about.txt in each run folder, and in the folders that group them.

A trained run's about.txt says what it is and why it was made, from its entry in
docs/RUN_LOG.md, shortened to the first sentence of each part. train.py writes it
when a run starts and ends, and oracle.py writes its own.

The folders above runs get one too, worked out from their names and the runs in
them: each env, reward group, chain and chain branch. train.py refreshes them
after each run. Run this after filling in conclusions in the log, to bring every
about.txt up to date:

    python -m tools.about
"""

import re
from pathlib import Path

import config

ABOUT_FILE = "about.txt"

# Text patterns. Each one has an example of what it matches.

# An aside in brackets, with the space before it, even with one more bracket
# inside: " (on 48 roads (seed 0))".
ASIDE_IN_BRACKETS = re.compile(r"\s*\([^()]*(\([^()]*\)[^()]*)*\)")

# Where a sentence ends: after ". " ": " or "; " when the next word starts with a
# capital letter, a digit or a backtick, or at any "; ".
SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z0-9`])|;\s")

# A run folder's name starts with its date and time: "20261210_183135_".
RUN_NAME = re.compile(r"^\d{8}_\d{6}_")

# A run folder's name with its steps, for runs stopped by hand: "20261210_183135_dqn_65k-...".
RUN_NAME_WITH_STEPS = re.compile(r"^\d{8}_\d{6}_[a-z]+_(\d+)k-")

# One field of a run log entry: "- **Change:** some text".
LOG_FIELD = re.compile(r"- \*\*(\w+):\*\* (.*)")


def short(text: str, limit: int = 200) -> str:
    """The first sentence of a log field, without asides in brackets, at most `limit` characters."""
    text = ASIDE_IN_BRACKETS.sub("", text).strip()
    first_sentence = SENTENCE_END.split(text)[0].rstrip(".;: ")
    if len(first_sentence) <= limit:
        return first_sentence
    # Too long: cut at the last whole word before the limit.
    cut = first_sentence[:limit].rsplit(" ", 1)[0]
    return cut + " ..."


def score_line(result: str) -> str | None:
    """`19% crashes, 1,034 m, 29.2 m/s (48 episodes)` from a log Result field."""
    crash = re.search(r"crash_rate=(\d+)%", result)  # "crash_rate=19%"
    distance = re.search(r"mean_distance=(\d+)m", result)  # "mean_distance=1034m"
    if not (crash and distance):
        return None
    speed = re.search(r"mean_speed=([\d.]+)m/s", result)  # "mean_speed=29.2m/s"
    episodes = re.search(r"\((\d+) episodes\)", result)  # "(48 episodes)"

    line = f"{crash.group(1)}% crashes, {int(distance.group(1)):,} m"
    if speed:
        line += f", {speed.group(1)} m/s"
    if episodes:
        line += f" ({episodes.group(1)} episodes)"
    return line


def write_about(run_dir: Path, what: str, why: str, result: str | None = None,
                outcome: str | None = None, more: str | None = None) -> None:
    lines = [f"What: {short(what)}", f"Why: {short(why)}"]
    if result:
        lines.append(f"Result: {result}")
    if outcome:
        lines.append(f"Outcome: {short(outcome)}")
    if more:
        lines.append(more)
    (run_dir / ABOUT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def log_entries() -> dict[str, dict[str, str]]:
    """Each run's fields in the run log, by its path under runs/.

    An entry starts with "### <run path>" and has lines like "- **Change:** ...".
    """
    text = Path(config.RUN_LOG_FILE).read_text(encoding="utf-8")
    entries = {}
    blocks = text.split("\n### ")[1:]  # [0] is the text before the first entry
    for block in blocks:
        heading, _, body = block.partition("\n")
        fields = {}
        for name, value in LOG_FIELD.findall(body):
            fields[name] = value
        entries[heading.strip()] = fields
    return entries


def about_from_log(run_dir: Path, entries: dict | None = None) -> bool:
    """Write a trained run's about.txt from its log entry. False if it has none."""
    if entries is None:
        entries = log_entries()
    fields = entries.get(run_dir.relative_to(config.RUNS_FOLDER).as_posix())
    if not fields:
        return False

    score = score_line(fields.get("Result", ""))
    result = f"{score} in the end-of-training eval" if score else None
    conclusion = fields.get("Conclusion", "")
    has_conclusion = conclusion and conclusion != "TODO"
    write_about(
        run_dir,
        what=fields.get("Change", ""),
        why=fields.get("Hypothesis", ""),
        result=result,
        outcome=conclusion if has_conclusion else None,
        more=f"Full entry: {config.RUN_LOG_FILE}",
    )
    return True


# ---------------------------------------------------------------- folders that group runs

FIXED_FOLDERS = {
    "": ("Every run, split first by env, since scores from different envs don't compare.",
         "Inside each env, trained runs are grouped by the reward they trained with."),
    "fast_highway": ("Runs on highway-fast-v0: 3 lanes, 20 cars, 40 s episodes. The env since 2026-12-10.",
                     "Each folder here is a reward group, apart from lookahead/ (the Oracle), path_planner/ (the Planner) and paths/ (the Forecaster)."),
    "highway_v0": ("Runs on highway-v0: 4 lanes, 50 cars, before 2026-12-10. Frozen; scores don't compare with highway-fast-v0's.",
                   "Each folder here is a reward group, apart from baselines/. Findings: docs/EXPERIMENTS_highway_v0.md"),
    "fast_highway/lookahead": ("Runs of stack/oracle.py, the Oracle (this folder kept its old name): no learning, on exact simulator copies it tries every short sequence of moves and drives the best.",
                               "Each run's about.txt says what it tested; eval.txt has one score line per run."),
    "highway_v0/baselines": ("Fixed-action and random-action baselines on highway-v0, from tools/try_env.py and early checks.",
                             "eval.txt: always SLOWER, IDLE or FASTER over 200 layouts. random/: videos of random driving."),
}


def group_reward(name: str) -> str:
    """`no normalizing, -2 crash reward, 2 decisions a second` for the group `crash2_2hz`."""
    if name.startswith("norm_"):
        parts = ["normalized reward"]
    else:
        parts = ["no normalizing"]

    for piece in name.removeprefix("norm_").split("_"):
        crash = re.fullmatch(r"crash([\d.]+)", piece)  # "crash2"
        speed = re.fullmatch(r"speed([\d.]+)", piece)  # "speed0.8"
        right = re.fullmatch(r"right([\d.]+)", piece)  # "right0"
        rate = re.fullmatch(r"(\d+)hz", piece)  # "2hz"
        if crash:
            parts.append(f"-{crash.group(1)} crash reward")
        elif speed:
            parts.append(f"speed reward {speed.group(1)} instead of 0.4")
        elif right:
            parts.append(f"right-lane reward {right.group(1)} instead of 0.1")
        elif rate:
            parts.append(f"{rate.group(1)} decisions a second instead of 1")
        else:
            parts.append(piece)
    return ", ".join(parts)


def steps_trained(run_dir: Path) -> int:
    """Steps trained, from run.txt, or from the name (`65k`) for runs stopped by hand."""
    run_log = (run_dir / "run.txt").read_text(encoding="utf-8")
    for line in run_log.splitlines():
        found = re.fullmatch(r"total_steps: (\d+)", line)
        if found:
            return int(found.group(1))
    named = RUN_NAME_WITH_STEPS.match(run_dir.name)
    if named:
        return int(named.group(1)) * 1000
    return 0


def runs_in(folder: Path) -> list[Path]:
    """Every trained run under a folder, oldest first (names start with the date)."""
    runs = []
    for run_log in folder.rglob("run.txt"):
        runs.append(run_log.parent)
    return sorted(runs, key=lambda run: run.name)


def what_line(run_dir: Path) -> str:
    """The What line of a run's about.txt, without `What: `."""
    about = run_dir / ABOUT_FILE
    if about.is_file():
        for line in about.read_text(encoding="utf-8").splitlines():
            if line.startswith("What: "):
                return line.removeprefix("What: ")
    return ""


def setting_in_words(key: str, value) -> str:
    """`10% exploration` for one setting a branch changes."""
    if key == "starts":
        if value is None:
            return "no pre-crash starts"
        kind, label, percent = value
        what = "pre-crash starts" if kind == "precrash" else "hard layouts"
        return f"{percent}% of episodes from {what} of the {label} run"
    if key == "teacher":
        if value:
            return f"trained on corrected crashes ({value})"
        return "no corrected crashes"
    if value is None:
        if key == "learning_rate_final":
            return "a steady learning rate"
        return f"{key} {value}"

    if key == "learning_rate":
        return f"learning rate {value:g}"
    if key == "learning_rate_final":
        return f"learning rate falling to {value:g}"
    if key == "gamma":
        return f"gamma {value:g}"
    if key == "exploration_final_eps":
        return f"{value:.0%} exploration"
    if key == "exploration_fraction":
        return f"exploration falling over the first {value:.0%} of steps"
    if key == "target_update_interval":
        return f"target updates every {value} steps"
    if key == "buffer_size":
        return f"{value:,} replay buffer"
    if key == "collision_reward":
        return f"{value:g} crash reward"
    if key == "right_lane_reward":
        return f"right-lane reward {value:g}"
    if key == "high_speed_reward":
        return f"speed reward {value:g}"
    if key == "normalize_reward":
        return "normalized reward" if value else "no normalizing"
    if key == "policy_frequency":
        return f"{value} decisions a second"
    if key == "action":
        speeds = []
        for speed in value.get("target_speeds", []):
            speeds.append(f"{speed:g}")
        return "target speeds " + ", ".join(speeds)
    return f"{key} {value}"


def branch_changes(base: dict, settings: dict) -> list[str]:
    """What a branch's settings change from its chain's base settings, in words."""
    from rl.train import BRANCH_HYPERPARAMETERS  # loads torch, so only when needed

    changes = []
    for key in ("starts", "teacher"):
        if settings.get(key) != base.get(key):
            changes.append(setting_in_words(key, settings.get(key)))
    for key in BRANCH_HYPERPARAMETERS:
        if settings.get(key) != base.get(key):
            changes.append(setting_in_words(key, settings.get(key)))

    old_env, new_env = base["env_config"], settings["env_config"]
    for key in sorted(set(old_env) | set(new_env)):
        if old_env.get(key) != new_env.get(key):
            changes.append(setting_in_words(key, new_env.get(key)))
    return changes


def chain_lines(folder: Path, runs: list[Path], count: str) -> list[str]:
    """about.txt for a chain folder: a run and the runs resumed from it."""
    first = runs[0]
    furthest = max(runs, key=steps_trained)
    starts_with = f"Starts with: {first.name}"
    if what_line(first):
        starts_with += f" ({what_line(first)})"
    lines = [
        f"A chain: a run and the runs resumed from it ({count}), so TensorBoard on this folder shows one line of training from step 0.",
        starts_with,
    ]
    if furthest != first:
        lines.append(f"Furthest: {furthest.name}, {steps_trained(furthest):,} steps")

    has_branch_folders = False
    for child in folder.iterdir():
        if child.is_dir() and not RUN_NAME.match(child.name):
            has_branch_folders = True
    if has_branch_folders:
        lines.append("base/ holds runs with the first run's settings; each other folder, runs resumed with settings changed from base/.")
    return lines


def branch_lines(folder: Path, runs: list[Path], count: str) -> list[str]:
    """about.txt for a folder inside a chain: base/, or a branch with changed settings."""
    if folder.name == "base":
        return [f"Runs with the chain's first settings ({count}).", "Each run's about.txt says what it tested."]

    from rl.train import run_settings  # loads torch, so only when needed

    base_settings = run_settings(runs_in(folder.parent / "base")[0])
    changes = branch_changes(base_settings, run_settings(runs[0]))
    changes_text = ", ".join(changes) or "none found"
    return [f"Runs resumed with settings changed from the chain's base/ ({count}): {changes_text}.",
            "Each run's about.txt says what it tested."]


def folder_about_lines(folder: Path) -> list[str] | None:
    """The about.txt lines for a folder that groups runs, or None if it isn't one."""
    if folder == Path(config.RUNS_FOLDER):
        path_in_runs = ""
    else:
        path_in_runs = folder.relative_to(config.RUNS_FOLDER).as_posix()
    if path_in_runs in FIXED_FOLDERS:
        return list(FIXED_FOLDERS[path_in_runs])

    runs = runs_in(folder)
    if not runs:
        return None
    count = f"{len(runs)} run" if len(runs) == 1 else f"{len(runs)} runs"

    if folder.name.endswith("_chain"):
        return chain_lines(folder, runs, count)
    if folder.parent.name.endswith("_chain"):
        return branch_lines(folder, runs, count)
    if folder.parent.name in ("fast_highway", "highway_v0"):
        return [f"Reward group: {group_reward(folder.name)} ({count}).",
                "Reward curves only compare between runs with the same reward, so they're grouped by it. "
                "A run resumed into a chain here can change its reward, so check its run.txt."]
    return None


def is_run_or_inside_one(folder: Path, root: Path) -> bool:
    for part in folder.relative_to(root).parts:
        if RUN_NAME.match(part):
            return True
    return False


def describe_folders() -> int:
    """Write about.txt in every folder that groups runs. Returns how many."""
    root = Path(config.RUNS_FOLDER)
    folders = [root]
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            folders.append(path)

    written = 0
    for folder in folders:
        if is_run_or_inside_one(folder, root):
            continue
        lines = folder_about_lines(folder)
        if lines:
            (folder / ABOUT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
            written += 1
    return written


def main():
    entries = log_entries()
    written = 0
    missing = 0
    for path in sorted(entries):
        run_dir = Path(config.RUNS_FOLDER, path)
        if not run_dir.is_dir():
            missing += 1
            continue
        about_from_log(run_dir, entries)
        written += 1
    print(f"Wrote {written} run about.txt files; {missing} log entries have no run folder (deleted runs).")
    print(f"Wrote {describe_folders()} folder about.txt files.")


if __name__ == "__main__":
    main()
