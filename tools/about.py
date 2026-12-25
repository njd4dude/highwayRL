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


def short(text: str, limit: int = 200) -> str:
    """The first sentence of a log field, without asides in brackets, at most `limit` characters."""
    text = re.sub(r"\s*\([^()]*(\([^()]*\)[^()]*)*\)", "", text).strip()
    first = re.split(r"(?<=[.;:])\s+(?=[A-Z0-9`])|;\s", text)[0].rstrip(".;: ")
    return first if len(first) <= limit else first[:limit].rsplit(" ", 1)[0] + " ..."


def score_line(result: str) -> str | None:
    """`19% crashes, 1,034 m, 29.2 m/s (48 episodes)` from a log Result field."""
    crash = re.search(r"crash_rate=(\d+)%", result)
    distance = re.search(r"mean_distance=(\d+)m", result)
    if not (crash and distance):
        return None
    speed = re.search(r"mean_speed=([\d.]+)m/s", result)
    episodes = re.search(r"\((\d+) episodes\)", result)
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
    """Each run's fields in the run log, by its path under runs/."""
    text = Path(config.RUN_LOG_FILE).read_text(encoding="utf-8")
    entries = {}
    for block in re.split(r"\n### ", text)[1:]:
        head, _, body = block.partition("\n")
        entries[head.strip()] = dict(re.findall(r"- \*\*(\w+):\*\* (.*)", body))
    return entries


def about_from_log(run_dir: Path, entries: dict | None = None) -> bool:
    """Write a trained run's about.txt from its log entry. False if it has none."""
    entries = log_entries() if entries is None else entries
    fields = entries.get(run_dir.relative_to(config.RUNS_FOLDER).as_posix())
    if not fields:
        return False
    conclusion = fields.get("Conclusion", "")
    score = score_line(fields.get("Result", ""))
    write_about(
        run_dir,
        what=fields.get("Change", ""),
        why=fields.get("Hypothesis", ""),
        result=f"{score} in the end-of-training eval" if score else None,
        outcome=conclusion if conclusion and conclusion != "TODO" else None,
        more=f"Full entry: {config.RUN_LOG_FILE}",
    )
    return True


# --- Folders that group runs ---

RUN_NAME = re.compile(r"^\d{8}_\d{6}_")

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
    parts = ["normalized reward" if name.startswith("norm_") else "no normalizing"]
    for token in name.removeprefix("norm_").split("_"):
        if match := re.fullmatch(r"crash([\d.]+)", token):
            parts.append(f"-{match.group(1)} crash reward")
        elif match := re.fullmatch(r"speed([\d.]+)", token):
            parts.append(f"speed reward {match.group(1)} instead of 0.4")
        elif match := re.fullmatch(r"right([\d.]+)", token):
            parts.append(f"right-lane reward {match.group(1)} instead of 0.1")
        elif match := re.fullmatch(r"(\d+)hz", token):
            parts.append(f"{match.group(1)} decisions a second instead of 1")
        else:
            parts.append(token)
    return ", ".join(parts)


def _steps(run_dir: Path) -> int:
    """Steps trained, from run.txt, or from the name (`65k`) for runs stopped by hand."""
    found = re.search(r"^total_steps: (\d+)$", (run_dir / "run.txt").read_text(encoding="utf-8"), re.M)
    if found:
        return int(found.group(1))
    named = re.match(r"^\d{8}_\d{6}_[a-z]+_(\d+)k-", run_dir.name)
    return int(named.group(1)) * 1000 if named else 0


def _runs_in(folder: Path) -> list[Path]:
    """Every trained run under a folder, oldest first (names start with the date)."""
    return sorted((txt.parent for txt in folder.rglob("run.txt")), key=lambda run: run.name)


def _what(run_dir: Path) -> str:
    """The What line of a run's about.txt, without `What: `."""
    about = run_dir / ABOUT_FILE
    if about.is_file():
        for line in about.read_text(encoding="utf-8").splitlines():
            if line.startswith("What: "):
                return line.removeprefix("What: ")
    return ""


def _setting_phrase(key: str, value) -> str:
    """`10% exploration` for one setting a branch changes."""
    if key == "starts":
        if value is None:
            return "no pre-crash starts"
        kind, label, percent = value
        what = "pre-crash starts" if kind == "precrash" else "hard layouts"
        return f"{percent}% of episodes from {what} of the {label} run"
    if key == "teacher":
        return f"trained on corrected crashes ({value})" if value else "no corrected crashes"
    phrases = {
        "learning_rate": lambda v: f"learning rate {v:g}",
        "learning_rate_final": lambda v: f"learning rate falling to {v:g}",
        "gamma": lambda v: f"gamma {v:g}",
        "exploration_final_eps": lambda v: f"{v:.0%} exploration",
        "exploration_fraction": lambda v: f"exploration falling over the first {v:.0%} of steps",
        "target_update_interval": lambda v: f"target updates every {v} steps",
        "buffer_size": lambda v: f"{v:,} replay buffer",
        "collision_reward": lambda v: f"{v:g} crash reward",
        "right_lane_reward": lambda v: f"right-lane reward {v:g}",
        "high_speed_reward": lambda v: f"speed reward {v:g}",
        "normalize_reward": lambda v: "normalized reward" if v else "no normalizing",
        "policy_frequency": lambda v: f"{v} decisions a second",
        "action": lambda v: "target speeds " + ", ".join(f"{s:g}" for s in v.get("target_speeds", [])),
    }
    return phrases[key](value) if key in phrases and value is not None else f"{key} {value}"


def branch_changes(base: dict, settings: dict) -> list[str]:
    """What a branch's settings change from its chain's base settings, in words."""
    from rl.train import BRANCH_HYPERPARAMETERS  # loads torch, so only when needed

    changes = [_setting_phrase(key, settings.get(key)) for key in ("starts", "teacher")
               if settings.get(key) != base.get(key)]
    changes += [_setting_phrase(key, settings.get(key)) for key in BRANCH_HYPERPARAMETERS
                if settings.get(key) != base.get(key)]
    old, new = base["env_config"], settings["env_config"]
    changes += [_setting_phrase(key, new.get(key)) for key in sorted(set(old) | set(new)) if old.get(key) != new.get(key)]
    return changes


def _folder_lines(folder: Path) -> list[str] | None:
    """The about.txt lines for a folder that groups runs, or None if it isn't one."""
    rel = folder.relative_to(config.RUNS_FOLDER).as_posix() if folder != Path(config.RUNS_FOLDER) else ""
    if rel in FIXED_FOLDERS:
        return list(FIXED_FOLDERS[rel])
    runs = _runs_in(folder)
    if not runs:
        return None
    count = f"{len(runs)} run{'s' if len(runs) != 1 else ''}"
    if folder.name.endswith("_chain"):
        first, last = runs[0], max(runs, key=_steps)
        lines = [f"A chain: a run and the runs resumed from it ({count}), so TensorBoard on this folder shows one line of training from step 0.",
                 f"Starts with: {first.name}" + (f" ({_what(first)})" if _what(first) else "")]
        if last != first:
            lines.append(f"Furthest: {last.name}, {_steps(last):,} steps")
        if any(child.is_dir() and not RUN_NAME.match(child.name) for child in folder.iterdir()):
            lines.append("base/ holds runs with the first run's settings; each other folder, runs resumed with settings changed from base/.")
        return lines
    if folder.parent.name.endswith("_chain"):
        if folder.name == "base":
            return [f"Runs with the chain's first settings ({count}).", "Each run's about.txt says what it tested."]
        from rl.train import run_settings  # loads torch, so only when needed

        changes = branch_changes(run_settings(_runs_in(folder.parent / "base")[0]), run_settings(runs[0]))
        return [f"Runs resumed with settings changed from the chain's base/ ({count}): " + (", ".join(changes) or "none found") + ".",
                "Each run's about.txt says what it tested."]
    if folder.parent.name in ("fast_highway", "highway_v0"):
        return [f"Reward group: {group_reward(folder.name)} ({count}).",
                "Reward curves only compare between runs with the same reward, so they're grouped by it. "
                "A run resumed into a chain here can change its reward, so check its run.txt."]
    return None


def describe_folders() -> int:
    """Write about.txt in every folder that groups runs. Returns how many."""
    root = Path(config.RUNS_FOLDER)
    written = 0
    for folder in [root, *sorted(path for path in root.rglob("*") if path.is_dir())]:
        if RUN_NAME.match(folder.name) or any(RUN_NAME.match(part) for part in folder.relative_to(root).parts):
            continue  # a run, or a folder inside one
        lines = _folder_lines(folder)
        if lines:
            (folder / ABOUT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
            written += 1
    return written


def main():
    entries = log_entries()
    written = missing = 0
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
