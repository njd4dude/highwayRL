"""The locked judge for the research loop: drives a Planner setup and prints its result card.

    python research/judge.py STAGE [Planner flags...]

Stages (same roads every time, all with the first 6-path Forecaster):
    smoke    5 roads                    a quick "does it run" check, never ranked
    screen   1,000 roads                ~7 min: drop bad ideas cheaply
    full     3,000 roads                ~14 min more: the screen's 1,000 (reused from cache) + 2,000 more
    confirm  3,000 FRESH roads          ~21 min, only for a likely new best; shows totals only
One Forecaster on more roads, since 2026-12-31: the 3 Forecasters' distances were within ~15 m of
each other, and different roads test the Planner on more situations than re-driving the same roads.

Prints the Planner's progress, then one last line `CARD {json}` with:
    crashes      crashes on all the stage's roads
    distance_m   mean distance per 40 s drive over all the stage's roads
    crashes_each crashes in each block of roads (full: the screen's 1,000, then the 2,000 more)
    per_block, lane_moves_per_drive and run folders (not for confirm)

The loop must not edit this file (research-loop checks its fingerprint).
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NETS = ["runs/fast_highway/paths/20261226_234733_net_2x256_modes6_epochs15",
        "runs/fast_highway/paths/20261227_143927_net_2x256_modes6_epochs15_seed1",
        "runs/fast_highway/paths/20261227_144117_net_2x256_modes6_epochs15_seed2"]
NET = NETS[0]  # the only Forecaster the stages use (the other two stay listed for history)
STAGES = {  # blocks of (first road, roads, Forecaster)
    "smoke": [(2_000_000, 5, NET)],
    "screen": [(2_000_000, 1000, NET)],
    "full": [(2_000_000, 1000, NET), (2_001_000, 2000, NET)],  # first block = screen, reused from cache
    # 5,000,000+ and 6,000,000+ were opened by hand on 2026-12-31, so confirm moved to unused roads.
    "confirm": [(7_000_000, 3000, NET)],  # no other part of the project uses 7,000,000+
}
# Options only the judge may set: they decide how hard the test is.
FIXED = {"--episodes", "--seed", "--paths", "--predict", "--workers", "--hypothesis", "--change"}
# The driving code. A change to any of it means cached results no longer count.
CODE = ["stack/*.py", "config.py"]
LEFT, RIGHT = 0, 2


def code_hash():
    """A fingerprint of the driving code. Line endings are ignored, so Windows and Unix agree."""
    h = hashlib.sha256()
    for pattern in CODE:
        for file in sorted(ROOT.glob(pattern)):
            h.update(file.name.encode())
            h.update(file.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def planner_command(stage, seed, n, net, flags):
    """The command that drives `n` roads from `seed` with one Forecaster."""
    flags_text = " ".join(flags) or "(defaults)"
    command = [sys.executable, "-m", "stack.planner",
               "--predict", "paths", "--paths", net,
               "--episodes", str(n), "--seed", str(seed),
               "--hypothesis", "research loop judge",
               "--change", f"research loop {stage}: {flags_text}",
               *flags]
    if stage == "smoke":
        command += ["--workers", "2"]
    return command


def run_planner(command, net):
    """Run the Planner, passing its progress through. Returns its run folder.

    The Planner prints its folder on a line ending `-> <folder>`.
    """
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    folder = None
    for line in process.stdout:
        print(line, end="", file=sys.stderr, flush=True)
        match = re.search(r"-> (.+)$", line.strip())
        if match and folder is None:
            folder = ROOT / match.group(1)
    if process.wait() != 0 or folder is None:
        sys.exit(f"the Planner failed on {net}")
    return folder


def summarize(net, folder):
    """One Forecaster's result: crashes, mean distance and lane changes per drive."""
    episodes = json.loads((folder / "results.json").read_text())["episodes"]
    crashes = 0
    crash_roads = []
    distances = []
    lane_moves = []
    for episode in episodes:
        if episode["crashed"]:
            crashes += 1
            crash_roads.append(episode["layout"])
        distances.append(episode["distance"])
        moves = 0
        for action in episode["actions"]:
            if action in (LEFT, RIGHT):
                moves += 1
        lane_moves.append(moves)
    return dict(
        forecaster=Path(net).name,
        run=folder.relative_to(ROOT).as_posix(),
        crashes=crashes,
        distance_m=round(float(np.mean(distances)), 2),
        lane_moves_per_drive=round(float(np.mean(lane_moves)), 2),
        crash_roads=crash_roads,
    )


def drive(stage, seed, n, net, flags):
    """Drive one Forecaster's roads, or reuse the saved result if nothing has changed."""
    # Same roads, Forecaster, flags and driving code -> same result, so it's cached.
    key_parts = [seed, n, net, flags, code_hash()]
    key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()[:16]
    cache = ROOT / "research" / "cache" / f"{key}.json"
    if cache.exists():
        print(f"(cached) {Path(net).name}", file=sys.stderr, flush=True)
        return json.loads(cache.read_text())

    folder = run_planner(planner_command(stage, seed, n, net, flags), net)
    result = summarize(net, folder)
    if stage != "smoke":
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(result))
    return result


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(__doc__)
    stage = sys.argv[1]
    flags = sys.argv[2:]

    # Refuse options that would change the test itself ("--seed 5" or "--seed=5").
    refused = []
    for flag in flags:
        if flag.split("=")[0] in FIXED:
            refused.append(flag)
    if refused:
        sys.exit(f"the judge sets {', '.join(sorted(FIXED))} itself; remove {refused}")

    results = []
    roads = []
    for seed, n, net in STAGES[stage]:
        result = drive(stage, seed, n, net, flags)
        result["first_road"] = seed
        results.append(result)
        roads.append(n)

    card = dict(
        crashes=sum(result["crashes"] for result in results),
        distance_m=round(float(np.average([result["distance_m"] for result in results], weights=roads)), 2),
        crashes_each=[result["crashes"] for result in results],
        roads=sum(roads),
        stage=stage,
    )
    if stage != "confirm":  # confirm shows totals only
        card["per_block"] = results
        lane_moves = [result["lane_moves_per_drive"] for result in results]
        card["lane_moves_per_drive"] = round(float(np.average(lane_moves, weights=roads)), 2)
    print("CARD " + json.dumps(card), flush=True)


if __name__ == "__main__":
    main()
