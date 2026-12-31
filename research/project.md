# highwayRL notes for the research loop

What the loop must know that the code doesn't say.

## The project

- A Planner (`stack/planner.py`) drives in highway-env using a Forecaster's guessed paths for the other cars. Experiments are mostly new Planner options.
- Names: say Forecaster, Planner, Oracle, DQN driver, Plan viewer. Never "old/new planner".
- The user ranks by **crashes first, then distance**. Since 2026-12-31 the judge uses one Forecaster (the first) on more roads: screen 1,000 roads, full 3,000, confirm 3,000 fresh. Report crashes per block of roads where it helps (like 0/1 for the screen's 1,000 and the 2,000 more). Results from before then used 3 Forecasters on 1,000 roads: not comparable.

## Past experiments: check before testing an idea

- `research/notebook.jsonl`: the loop's own experiments, plus the zero-crash milestones (entries 1-8).
- `research/history.md`: **every Planner and Oracle run from before the loop** (29 rows from 55 runs of 100+ roads; seeds and overlapping runs merged), with settings, crashes, distance and lane moves. Before picking an idea, search it for the same option (like `--room`, `--margin-x`, `--drift`, `--depth`). If it was tried, say what happened there in the prediction, and only re-test it if the setup around it has changed enough to matter. These rows used other roads, road counts and Forecasters: history to learn from, never the score to beat.
- `docs/EXPERIMENTS.md` (Findings section) and `docs/RUN_LOG.md`: the DQN driver's experiments. Rarely relevant to Planner ideas, but read the Findings before an idea about rewards, braking or passing.
- Every run folder under `runs/fast_highway/path_planner/` and `runs/fast_highway/lookahead/` has `results.json` with every road's moves, for a closer look or a Plan viewer video.

## How to add an idea to the Planner

- Add it as a new command-line option that is **off by default**, so the best setup's results don't change (the sanity check proves it).
- Add its folder-name part in `run_folder_name()` and a line to the docstring.
- Pass it to the judge as Planner flags after `--`, on top of the best setup's flags.
- Use `research/judge.py smoke` (5 roads) to check it runs before spending 7 minutes on screen.

## Off limits

- `research/judge.py`, `research/research.json`, `research/locks.json`, `research/best.json`: never edit.
- Runs from the confirm stage (roads 7,000,000+): never open their folders or results. (Roads 5,000,000+ and 6,000,000+ were confirm roads until 2026-12-31 and have been opened; never use them for confirm again.)
- `runs/fast_highway/paths/` (the Forecasters): never change.

## Git

- Commit straight to main.
- Commit only ideas that were promoted. A failed idea's code is saved by rloop in `research/diffs/`; undo it with `git checkout -- stack/`.
- Don't edit `docs/goals/` during a session; the user updates the goal pages after reading the report.

## Videos for the report

For a new crash or a big gain, make a Plan viewer video of the road:
`venv/Scripts/python.exe -m stack.plan_viewer <run folder> --layouts <road>`
(the run folder is in the card's `per_forecaster[].run`). The user judges by watching, so a video beats a paragraph.
