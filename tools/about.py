"""Write a short about.txt in each run folder: what the run is and why it was made.

A trained run's about.txt comes from its entry in docs/RUN_LOG.md, shortened to
the first sentence of each part. train.py writes it when a run starts and ends,
and lookahead.py writes its own. Run this after filling in conclusions in the
log to bring every trained run's about.txt up to date:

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
    print(f"Wrote {written} about.txt files; {missing} log entries have no run folder (deleted runs).")


if __name__ == "__main__":
    main()
