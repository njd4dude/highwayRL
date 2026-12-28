"""The locked judge for the research loop: drives a Planner setup and prints its result card.

    python research/judge.py STAGE [Planner flags...]

Stages (same roads every time; the Forecasters are the three 6-path nets):
    smoke    5 roads, first Forecaster        a quick "does it run" check, never ranked
    screen   1,000 roads, first Forecaster    ~7 min: drop bad ideas cheaply
    full     1,000 roads, all 3 Forecasters   ~21 min (the screen Forecaster is reused from cache)
    confirm  1,000 FRESH roads, all 3         only for a likely new best; shows totals only

Prints the Planner's progress, then one last line `CARD {json}` with:
    crashes      crashes added over the Forecasters (0 means 0 on every one)
    distance_m   average of the Forecasters' mean distances per 40 s drive
    per_forecaster, lane_moves_per_drive and run folders (not for confirm)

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
STAGES = {  # first road, roads, Forecasters
    "smoke": (2_000_000, 5, NETS[:1]),
    "screen": (2_000_000, 1000, NETS[:1]),
    "full": (2_000_000, 1000, NETS),
    "confirm": (5_000_000, 1000, NETS),  # no other part of the project uses 5,000,000+
}
FIXED = {"--episodes", "--seed", "--paths", "--predict", "--workers", "--hypothesis", "--change"}
CODE = ["stack/*.py", "config.py"]
LEFT, RIGHT = 0, 2


def code_hash():
    h = hashlib.sha256()
    for pat in CODE:
        for f in sorted(ROOT.glob(pat)):
            h.update(f.name.encode())
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def drive(stage, seed, n, net, flags):
    key = hashlib.sha256(json.dumps([seed, n, net, flags, code_hash()]).encode()).hexdigest()[:16]
    cache = ROOT / "research" / "cache" / f"{key}.json"
    if cache.exists():
        print(f"(cached) {Path(net).name}", file=sys.stderr, flush=True)
        return json.loads(cache.read_text())
    cmd = [sys.executable, "-m", "stack.planner", "--predict", "paths", "--paths", net,
           "--episodes", str(n), "--seed", str(seed), "--hypothesis", "research loop judge",
           "--change", f"research loop {stage}: {' '.join(flags) or '(defaults)'}", *flags]
    if stage == "smoke":
        cmd += ["--workers", "2"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    folder = None
    for line in proc.stdout:
        print(line, end="", file=sys.stderr, flush=True)
        m = re.search(r"-> (.+)$", line.strip())
        if m and folder is None:
            folder = ROOT / m.group(1)
    if proc.wait() != 0 or folder is None:
        sys.exit(f"the Planner failed on {net}")
    eps = json.loads((folder / "results.json").read_text())["episodes"]
    out = dict(forecaster=Path(net).name, run=folder.relative_to(ROOT).as_posix(),
               crashes=int(sum(e["crashed"] for e in eps)),
               distance_m=round(float(np.mean([e["distance"] for e in eps])), 2),
               lane_moves_per_drive=round(float(np.mean([sum(a in (LEFT, RIGHT) for a in e["actions"]) for e in eps])), 2),
               crash_roads=[e["layout"] for e in eps if e["crashed"]])
    if stage != "smoke":
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(out))
    return out


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(__doc__)
    stage, flags = sys.argv[1], sys.argv[2:]
    bad = [f for f in flags if f.split("=")[0] in FIXED]
    if bad:
        sys.exit(f"the judge sets {', '.join(sorted(FIXED))} itself; remove {bad}")
    seed, n, nets = STAGES[stage]
    per = [drive(stage, seed, n, net, flags) for net in nets]
    card = dict(crashes=sum(p["crashes"] for p in per),
                distance_m=round(float(np.mean([p["distance_m"] for p in per])), 2),
                crashes_each=[p["crashes"] for p in per], roads=n, stage=stage)
    if stage != "confirm":
        card.update(per_forecaster=per,
                    lane_moves_per_drive=round(float(np.mean([p["lane_moves_per_drive"] for p in per])), 2))
    print("CARD " + json.dumps(card), flush=True)


if __name__ == "__main__":
    main()
