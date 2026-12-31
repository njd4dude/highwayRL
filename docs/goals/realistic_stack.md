# Goal: a driver built the way real autonomous vehicles are

Started 2026-12-22 · **Status: open, the current focus.** A learned predictor is built (steps 4 and 6). It predicts better but drives worse (25% crashes): the planner exploits its errors. A realistic planner (learned paths for each car, geometry check, no simulator inside) reached 1.9% crashes and 1,121 m on the 1,000 unseen layouts, and **0.6% (6 crashes), 1,084 m** with a fail-safe rule (`--keep-brake`), **0.2% (2 crashes), 1,030 m** when it also prefers room (`--room 15`), about 0.3% (0.1 to 0.5% across Forecaster training seeds; history adds nothing), **0.07% (0, 1, 1 crashes over 3 seeds), about 920 m** with 6 paths per car keeping every path (952 m with the room cost weighted by probability), safer than the old Oracle (1.4%). The fair Oracle (same speeds and fail-safe) scores 0% and 1,139 m: the remaining gap is forecast error.

**Names used here (2026-12-24):**

| Name | What it is | File | Run folder |
|---|---|---|---|
| **Forecaster** | Network that predicts each other car's possible paths for the next 6 s | `stack/forecaster.py` | `runs/fast_highway/paths/` |
| **Straight-line forecast** | Every car keeps its speed and lane: the baseline | `stack/planner.py --predict constant-velocity` | |
| **Planner** | Picks moves that stay clear of the forecast paths, no simulator inside | `stack/planner.py` | `runs/fast_highway/path_planner/` |
| **Oracle** | The same kind of search on exact simulator copies: knows the future, a ceiling | `stack/oracle.py` | `runs/fast_highway/lookahead/` |
| **DQN driver** | The RL model, trained by trial and error | `rl/train.py` | reward groups in `runs/fast_highway/` |
| **Plan viewer** | Videos of what the Planner predicted and planned | `stack/plan_viewer.py` | `<Planner run>/plan_view/` |

Until 2026-12-24 these were `stack/paths.py`, `stack/path_planner.py`,
`stack/lookahead.py` and `stack/plan_view.py`; older text below may say "lookahead
planner" or "realistic planner". Run folders kept their old names.

The goal is to learn the skills of working on real autonomous vehicles,
especially debugging them under real-world constraints, by turning this
project into a small version of a real driving stack. Realism and debugging
practice matter more here than the best score, which is the
[max distance goal](max_distance.md). Results go in
[EXPERIMENTS.md](../EXPERIMENTS.md) as usual.

## Where we are (2026-12-22)

On the first 200 unseen layouts (seeds 2,000,000 to 2,000,199):

| Driver | Knows the future? | Learning? | Crashes | Distance |
|---|---|---|---|---|
| `stack/oracle.py`, perfect foresight | yes (exact simulator copies) | no | 0.5% | 1,162 m |
| `stack/oracle.py --predict constant-velocity` (removed 2026-12-24; in git history up to 22fe01a) | no: every other car keeps its speed and heading | no | 5.5% | 1,112 m |
| Top RL model on the 1,000 unseen layouts (round 3, 900k, `best_model.zip`) | no | yes (DQN) | 12% | 1,077 m |
| RL, round 1 (580k, `model.zip`) | no | yes (DQN) | 10% | 1,076 m |

9 of the 11 constant-velocity crashes came in the first 10 decisions, when
traffic is still bunching and braking. On the first 100 layouts, perfect
prediction didn't crash where it did, so those are prediction failures, not
planning failures. That swap
is the first piece of module-by-module debugging below.

**Why the perfect planner isn't at 0%:** knowing the future only helps as far as
it looks. Its one crash (layout 2,000,199, decision 12) came from a lane change
at decision 7 behind a car doing 19.5 m/s, which ours can't slow below (20 m/s is
its lowest speed). Over its 5-second window the gap shrank to 0.3 m but didn't
close, so the plan counted as safe, and it beat braking by 1 cm. The cars touched
one second after the window ended. It only checks whether a plan crashes, not
how close it comes.

The planner still knows every car's exact position and speed, even far away.
That is perfect perception, which a real car doesn't have.

## How real driving stacks are organised

Most real systems are built as a chain of modules (fully end-to-end learned
systems are also emerging, but the modules are still how failures get reasoned
about):

| Module | Job | Real-world constraints | In this project |
|---|---|---|---|
| Perception | Find cars, lanes and obstacles from cameras, lidar and radar | Limited range, noise, missed objects, occlusion (a car hidden behind another), delay | Missing: the planner sees the true state |
| Tracking | Follow each object over time, estimate its speed | Noisy speeds, especially for objects just seen | Missing |
| Prediction | Forecast what others will do in the next few seconds | The future is uncertain and has several possibilities | Learned multi-path forecasts (`stack/forecaster.py`); constant velocity as the baseline |
| Planning | Choose a trajectory that's safe, makes progress and is comfortable | A compute budget (about 100 ms), safety margins, comfort limits, traffic rules | `stack/planner.py`: every 3-move sequence, farthest without coming too close to a predicted path (`stack/oracle.py` is the same search on exact simulator copies, the oracle) |
| Control | Steer, brake and accelerate to follow the trajectory | Vehicle dynamics, actuator delay | highway-env's car controller |

## How professionals debug these systems

1. **Blame one module by swapping in perfect data.** Replace one module's
   output with the truth (perfect perception, perfect prediction) and replay
   the failure. If it goes away, that module caused it.
2. **Scenario libraries and regression tests.** Collections of hard
   situations (cut-ins, sudden braking, merges), rerun after every change to
   catch fixes that break something else. Our pre-crash starts and held-out
   crashes are this kind of library.
3. **Log replay vs closed-loop simulation.** Prediction can be tested on
   recorded data. Planning has to be tested where other cars react to you,
   since a planner that looks fine on logs can fail once traffic reacts.
4. **Standard metrics.** Prediction: ADE and FDE, the average and final error
   of predicted positions in metres. Planning: collisions, progress, comfort
   (hard braking, jerk), rule violations. Real fleets also report distance
   driven between human takeovers.
5. **Visualisation tools.** Scenes replayed with every module's output drawn
   on top: what perception saw, predicted paths, the chosen plan, what really
   happened. Most debugging happens by watching these.
6. **Safety layers.** A rule-based check on top of the planner that vetoes
   unsafe plans and falls back to a safe manoeuvre, because prediction is
   never perfect. Mobileye's published RSS model, which defines safe
   following distances formally, is one example.
7. **A data engine.** Find failures, collect many similar cases, label them,
   retrain, check the fix against the scenario library. The crash-then-correct
   loop (`rl/correct_crashes.py`) is a small version.

## Progress (2026-12-23)

Steps 4 and 6 came first, ahead of perception. `stack/predictor.py` (removed 2026-12-24; in git history up to 22fe01a) learned each
car's next-second acceleration and lane change from what a sensor could see (its
speed, lateral motion, and the gap and speed difference to the nearest car ahead
and behind in its own and neighbouring lanes), from 1.1 million examples on
2,000 layouts. `stack/oracle.py --predict learned` lets it drive every other
car in the planner's imagined futures, while the simulator still moves the cars
and checks for crashes. Predicting cars within 100 m of ours 3 s ahead on 100
new layouts:

| Prediction | ADE | FDE | Cars that braked or changed lane: ADE / FDE |
|---|---|---|---|
| Constant velocity | 0.59 m | 1.05 m | 4.19 m / 7.09 m |
| Learned (2 layers of 128) | 0.33 m | 0.57 m | 1.79 m / 2.64 m |

It catches 89% of lane changes, with false alarms on 1.5% of cars that keep
their lane, so it imagines about as many lane changes that never come as real
ones. The planner runs it about as fast as constant velocity (55 to 65 s a
layout), twice as fast as perfect prediction. On all 1,000 unseen layouts the
planners score: perfect prediction 1.4% and 1,155 m, constant velocity 8.4% and
1,080 m.

**The learned planner drove much worse: 25% crashes and 932 m** on the same
1,000 layouts. 188 of its 251 crashes came in the first 10 decisions (constant
velocity: 66 of 84). In 60 of its crashes, the car it hit slowed by a median
8.7 m/s over the last 3 decisions, and the predictor had it 3.5 m/s faster than
it really was at the crash, in the wrong lane half the time. In 40 of the 60,
the predictor's imagined world showed no crash from 3 decisions before. Likely
causes, not yet tested apart:

1. **The planner exploits the predictor's errors.** Of 125 plans it picks the one
   that looks best, which tends to be where the predictor is wrong in its favour
   (a gap that stays open, a car that brakes to let it in). Constant velocity
   promises less.
2. **Distribution shift.** The predictor learned from traffic around the RL
   model, and was scored there too. The planner drives closer and changes lane
   differently, where the predictor is less accurate, above all for hard braking.
3. **One acceleration per second.** Predicted cars hold their acceleration for a
   whole decision; real ones adjust every frame (5 a second), so sudden braking
   is smoothed out.

So lower ADE and FDE did not mean safer driving. Ways forward: plan only moves
that are safe under several predictions or a worst case, add a safety margin,
retrain the predictor on traffic around the planner itself, and predict at frame
rate.

**Guided search instead of trying every sequence (2026-12-24).** Trying every
move sequence only works because there are 5 moves and 3 decisions; real planners
search only promising candidates. `stack/oracle.py --guide <run> --top-k 2` has
the 900k 1-a-second RL model rank the moves by Q-value at every step of a plan, and
explores only its top 2. With perfect prediction, on the first 200 unseen layouts:

| Search | Sequences per decision | Crashes | Distance | Time |
|---|---|---|---|---|
| Every sequence, depth 3 | up to 125 | 0.5% (1) | 1,162 m | 1,587 s |
| Guided top 2, depth 3 | 8 | 1.5% (3) | 1,163 m | 497 s |
| Guided top 2, depth 5 | 32 | **0% (0)** | **1,171 m** | 1,933 s |

At depth 3 the guide cost 2 crashes for a third of the time (moves outside its top
2 were sometimes needed). Spending the savings on looking 5 decisions ahead gave no
crashes and the longest distance yet, for about the same time as every sequence at
depth 3 (which would need 3,125 sequences at depth 5). 200 layouts only.

Sequence counts overstate the difference in work. Every sequence at depth 3 rarely
reaches 125: moves that aren't available are skipped (no FASTER at top speed, where
it mostly drives) and a branch stops when it crashes. Over two whole drives both
searches simulated about 110 decisions per real decision (102 to 116), at about
15 ms each; ranking moves added about 3 ms per ranking. So for the same work,
guided search sees 5 decisions ahead instead of 3.

**A planner built like a real car's, with no simulator inside (2026-12-24).**
`stack/planner.py`: once per decision each other car gets predicted paths
for 6 s, our car's motion for each move sequence comes from a model of our car
alone (it matches the real car exactly, 0.000 m over 98 decisions), and a
sequence fails if it comes within the car's size plus 2 m along the road or 0.5 m
across of any predicted path, checked every 0.2 s. A 1,000-layout run takes about
4 minutes, against 2.5 hours for the simulator-based planner.

`stack/forecaster.py` predicts 3 possible paths per car with probabilities (2 layers of
256, winner-takes-all loss, 900,000 examples from 2,000 layouts). For cars within
100 m of ours on 100 new layouts:

| Prediction | 3 s ADE / FDE | 3 s, cars that braked or changed lane | 6 s, cars that braked or changed lane |
|---|---|---|---|
| Constant velocity | 0.60 / 1.06 m | 4.56 / 7.64 m | 8.93 / 16.05 m |
| Learned, most likely path | 0.22 / 0.39 m | 1.59 / 2.71 m | 3.07 / 5.42 m |
| Learned, best of 3 | 0.11 / 0.19 m | 1.00 / 1.63 m | 1.91 / 3.27 m |

On all 1,000 unseen layouts (depth 3, tail 2):

| Paths | Speeds | Crashes | Distance |
|---|---|---|---|
| Constant velocity | 20 to 30 | 11.0% | 1,059 m |
| Constant velocity | 0 to 30 | 7.4% | 1,069 m |
| Learned, 3 per car (those at least 10% likely) | 0 to 30 | 1.9% | 1,121 m |
| **Learned, plus a safe way to brake (`--keep-brake`)** | **0 to 30** | **0.6%** | **1,084 m** |
| Learned, fail-safe, plus full lane change for paths drifting over 0.5 m (`--drift 0.5`) | 0 to 30 | 0.8% | 1,079 m |
| Learned, fail-safe, 8 m gap along the road (`--margin-x 3`) | 0 to 30 | 0.6% | 1,071 m |
| Learned, fail-safe, 9 m gap (`--margin-x 4`) | 0 to 30 | 0.7% | 1,053 m |
| **Learned, fail-safe, prefer room (`--room 15 --room-weight 1`)** | **0 to 30** | **0.2%** | **1,030 m** |
| Learned, fail-safe, prefer room, stronger (`--room 15 --room-weight 3`) | 0 to 30 | 0.3% | 982 m |
| **Learned with last-second history, fail-safe, prefer room** | **0 to 30** | **0.1%** | **1,031 m** |
| Learned, 6 paths per car, with history, fail-safe, prefer room | 0 to 30 | 0.5% | 1,031 m |
| Learned, 6 paths per car, no history, fail-safe, prefer room | 0 to 30 | 0.5% | 1,026 m |
| *Oracle (perfect prediction)* | *20 to 30* | *1.4%* | *1,155 m* |
| *Oracle, plus a safe way to brake (fair ceiling)* | *0 to 30* | *0%* | *1,139 m* |

With 20 to 30 m/s, a car ahead slower than 20 m/s blocked every plan; constant
velocity also missed cars already braking (traced on layouts 2,000,013 and
2,000,015). Learned paths see the braking, and planning against every likely path
rather than one guess keeps the planner from betting on a single future, the
trap the step-by-step learned predictor fell into (25%). This realistic planner
is nearly as safe as the one that knows the future, though about 35 m shorter.

**Head-to-head in one Planner (2026-12-30).** The step-by-step predictor, brought back as `stack/stepwise.py` and rolled forward 6 s into one path per car, in the simulator-free Planner with no safety rules, speeds 0 to 30, all 1,000 layouts: **22.3%, 942 m**. Same Planner: constant velocity 7.4%, 1,069 m; 1-path Forecaster 2.8%, 1,114 m; 3-path Forecaster 1.9%, 1,121 m (both old results reproduced exactly); 6-path Forecaster keeping every path (`--min-prob 0`) 0.6%, 1,092 m. So the step-by-step design, not the old simulator-based planner, caused its 25%; predicting the whole path at once gave most of the gain.

**Why the 19 crashes happened (2026-12-24, `stack/plan_viewer.py` and traces).**
13 were the Planner's fault: the car it hit followed its forecast within about 0.5 m,
but it kept choosing "keep going now, slow down or change lane next second". Safety
was pass/fail and distance decided among passing plans, so it always waited until the
last moment that still passed, and replanning each second put the slow-down or lane
change off again. In 11 of the 13, braking alone had already been too late for 1 to 4
seconds. Then small changes in the fresh forecasts left no clear plan. On layout
2,000,143 the right lane was open at decision 15 (turning right there, or even at 16,
finishes the drive in the simulator), but it kept going at 30 m/s behind a 19 m/s car
and crashed at 17. The other 6 were missed lane changes early in the drive (decisions
2 to 6): another car moved 2 to 3.5 m sideways off its forecast, usually into the lane
we were moving into. The Oracle drove all 19 layouts without crashing.

**Fail-safe (`--keep-brake`).** A first move is only fully allowed if, after it,
braking every decision for the rest of the plan and its check stays clear of every
car not behind us (being hit from behind while braking is the follower's to avoid;
the forecasts don't react to us). Moves that fail this rank below every move that
passes. Real planners keep such a fail-safe or safe-stop trajectory (Mobileye's RSS
is one form). Result: **0.6% (6 crashes), 1,084 m, 27.2 m/s**, against 1.9% and
1,121 m. 15 of the 19 crashes are gone; the 4 left (2,000,088, 2,000,361, 2,000,582,
2,000,796) are all from the missed-lane-change group, and 2 are new (2,000,229 at
decision 27, 2,000,442 at 4). It costs 37 m a drive, from braking earlier.

**Fair Oracle (2026-12-26).** The Oracle with the same speeds (0 to 30) and the
same fail-safe: **0% (0 crashes), 1,139 m, 28.5 m/s** on all 1,000 layouts (2.9 h on
12 workers). So with the future known, this search and fail-safe never crash; our
Planner's 6 crashes and 55 m shortfall come from forecast errors and the safety
buffer they force. The Oracle's earlier 1.4% came from its 20 to 30 m/s speed limit
and waiting until the last moment.

**Drift rule (`--drift 0.5`, 2026-12-26), didn't help.** Any forecast path drifting
over 0.5 m sideways also got a copy finishing the lane change over 2 s. Result: **0.8%
(8 crashes), 1,079 m**, against 0.6% and 1,084 m. It fixed 2,000,361 but added
2,000,184, 2,000,438 and 2,000,636; 2,000,088 can't be fixed this way (the drift only
shows in the forecast one second after we sped up, already too close). Off by default.

**Bigger gap (2026-12-26), didn't help.** Layout 2,000,184 (with `--drift`) crashed
after a lane change planned to pass the car ahead at exactly the 7 m minimum. Raising
the gap to 8 m (`--margin-x 3`): 0.6%, 1,071 m; to 9 m: 0.7%, 1,053 m. Same crash rate
or worse, less distance, and the crashed layouts mostly change rather than disappear
(2,000,361 and 2,000,796 crash in all three). A stricter rule everywhere leaves fewer
clear plans, so the Planner falls back on "stay clear longest" more often.

**Prefer room (`--room`, 2026-12-26): 0.2%.** Keep 7 m as the hard limit, but among
clear plans, each second with less than 15 m bumper to bumper to a path in our lane
costs a metre of distance per metre short (`--room-weight 1`), so a plan that squeezes
in at the minimum loses unless it goes clearly farther (real planners add such
proximity costs). Result: **0.2% (2 crashes: 2,000,442 at decision 4, 2,000,796 at 3),
1,030 m, 25.8 m/s**, against 0.6% and 1,084 m. It costs 54 m a drive. Weight 3: 0.3%,
982 m, too cautious. Both crashes left are in the first 4 decisions, where the
Forecaster has seen the cars for the least time.

**Forecaster with history (2026-12-27): 0.1%.** In both crashes left, the car ahead
slowed behind traffic, moved into the lane we moved into, and braked hard (to -12 to
-14 m/s²) within the last second; the acceleration it showed at each decision was
calm (-1.5 to +0.6). New data (same 2,000 layouts and driver, 14 min) adds each car's
change in speed and sideways position over the last second (`features(sim, history)`,
`collect` now records it; `train --history`, `train --modes`). Three Forecasters,
each driving with `--keep-brake --room 15`:

- history, 3 paths (`20261226_234346_net_2x256_modes3_history_epochs15`): **0.1% (1
  crash, 2,000,442 at decision 4), 1,031 m**. Best-of-3 error 0.18 m (was 0.19 m).
- history, 6 paths: 0.5%, 1,031 m. 6 paths, no history: 0.5%, 1,026 m. With the
  probability spread over 6 paths, more fall under the 10% cut and are ignored.

One crash fewer is within luck on 1,000 layouts; 2,000,442 is left (the sudden brake
no history shows).

**Seed check (2026-12-27): history doesn't help; the 0.1% was luck.** Two more
Forecasters each way on the same data, differing only in the random start
(`train --seed`), each driving with `--keep-brake --room 15`:

| Forecaster | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| With history | 0.1% | 0.5% | 0.4% | 0.33% |
| Without history | 0.2% (the first net, first data) | 0.4% | 0.3% | 0.30% |

Distance is 1,028 to 1,032 m for all. The random start alone moves the crash rate
between 0.1% and 0.5%, so single-run differences under about 0.4 points mean
nothing; this stack is at about 0.3%. 2,000,442 and 2,000,957 crash with almost every
net. Six paths per car (0.5%) failed for a measurable reason: on held-out examples
four of the six paths each win 3 to 7% of the time and carry 2 to 6% probability, and
they hold most lane changes, so the 10% cut drops them.

**One path per car (2026-12-27): 1.0%.** A Forecaster trained the same way with one
path (`train --modes 1`, `20261227_135633_net_2x256_modes1_epochs15`), driving with
`--keep-brake --room 15`: **1.0% (10 crashes), 1,030 m**, against 0.1 to 0.5% for
three paths. Outside that seed range, so the extra paths are worth it. Its one path is
as accurate as the three-path net's most likely path (0.33 m against 0.35 m average
error over 6 s); what helps is planning against the less likely paths too. 9 of the
10 crashes come by decision 7.

**Six paths, keeping every one (2026-12-27): 0.1%, but 906 m.** The 6-path Forecaster
(no history) with `--min-prob 0`: **0.1% (1 crash, 2,000,442), 906 m, 22.7 m/s**, one
seed. Keeping the small paths fixed what the 10% cut broke, but with 6 paths per car to
keep clear of, the Planner drives 124 m a drive shorter than with 3 (about 1,030 m).

Speed, measured in one process on 30 layouts: the DQN driver takes 18 ms a decision
(mostly the simulator step), the Planner with the Forecaster 70 ms, 4 times as long.

**Keeping every path, 3 seeds each (2026-12-27): 6 paths are safer, about 100 m shorter.**
All with `--min-prob 0 --keep-brake --room 15`, Forecasters without history:

| Paths per car | Seed 0 | Seed 1 | Seed 2 | Mean crashes | Mean distance |
|---|---|---|---|---|---|
| 3 | 2 | 5 | 2 | 3.0 (0.3%) | 1,022 m |
| 6 | 1 | 1 | **0** | **0.7 (0.07%)** | 920 m |

Every 6-path run is at or below the best 3-path run, so the gain is beyond seed luck;
seed 2 is the first run of any driver with no crash on all 1,000 layouts. With 3 paths
the 10% cut barely matters (2 crashes and 1,030 m with it, for seed 0). The cost is
distance: each car's 6 paths together block more of the road, so the Planner passes
less (23 m/s against 25.6). The one crash left is 2,000,442.

**Room cost weighted by probability (`--room-prob`, 2026-12-27): +32 m, same crashes.**
The room cost counted the nearest path in our lane in full, so with every path kept a
5% guess cost as much room as a 90% one (seen on 2,000,123 at second 35: speeding up went
5 m farther but lost on room to car 5's unlikely lane-change guess). With `--room-prob`
each car's paths count by their probability. 6 paths, keeping every path, 3 seeds:

| | Seed 0 | Seed 1 | Seed 2 | Mean crashes | Mean distance |
|---|---|---|---|---|---|
| Room cost, nearest path in full | 1 | 1 | 0 | 0.7 | 920 m |
| **Room cost by probability** | 1 | 1 | 0 | **0.7 (0.07%)** | **952 m** |

The same layouts crash (2,000,442). The hard 7 m limit still applies to every path.

**Keep a gap to stop even if the car ahead brakes hard (`--brake-ahead 6 --brake-if-stuck`,
2026-12-27): same crash count, 107 m less.** 2,000,442 crashed because we followed car 1
12 m back at 25 m/s while it went 20 and it then moved over and braked; stopping behind a
car braking at 6 m/s^2 (the simulator's limit for other cars; ours brakes about 5) needs
about 34 m there. With `--brake-ahead 6` the keep-brake check also stays clear of a copy of
each forecast path of each car ahead braking at 6 m/s^2; `--brake-if-stuck` brakes when
every move comes too close (before, ties went to the first move tried). Best setup plus
both, 3 seeds:

| | Seed 0 | Seed 1 | Seed 2 | Mean crashes | Mean distance |
|---|---|---|---|---|---|
| Best setup (room by probability) | 1 | 1 | 0 | 0.7 | 952 m |
| + brake-ahead 6 + brake-if-stuck | 0 | 0 | 2 | 0.7 | 845 m |

2,000,442 no longer crashes, but seed 2 crashes on 2,000,211 and 2,000,575 (seconds 4-5,
after speeding up to 30 m/s and changing lanes behind slower cars).

**Rank by how long braking stays clear (`--brake-rank`, 2026-12-27): 0 crashes on all 3 seeds.**
Both crashes above came from the braking check failing for every move (the start puts
cars close enough that, counting the hard-brake copies, nothing passes); the check then
couldn't tell moves apart and the Planner took the farthest, speeding up and cutting in
behind slower cars. With `--brake-rank`, among moves that fail it, the one whose braking
stays clear longest wins before distance.

| | Seed 0 | Seed 1 | Seed 2 | Mean crashes | Mean distance |
|---|---|---|---|---|---|
| Best setup (room by probability) | 1 | 1 | 0 | 0.7 | 952 m |
| + brake-ahead 6 + brake-if-stuck | 0 | 0 | 2 | 0.7 | 845 m |
| **+ brake-rank** | **0** | **0** | **0** | **0 (0 in 3,000)** | **831 m** |

For scale, on the same 1,000 layouts: always keep going 99.6% crashes, 370 m; random
moves 77.6%, 295 m; always slow down 0%, 54 m; the Oracle 0%, 1,139 m. Holding a steady
speed in the starting lane: 10 m/s 0%, 417 m; 15 m/s 0%, 607 m; 20 m/s 3.0%, 791 m. So
the zero-crash Planner is only 40 m ahead of a steady 20 m/s (which crashes 3%), and
224 m ahead of the fastest steady speed with no crashes.

**What stops it passing (2026-12-27).** Replaying 300 drives of the zero-crash setup,
every move that would have gone 3 m or more farther than the chosen one, and what turned
it down: 12,643 such moves, 75% of them speeding up. 76% failed the stop test against the
car ahead braking hard, mostly on that car's likely paths (30% or more: 4,763; under 10%:
2,248); 14% the 7 m limit; 10% the stop test against a guess itself. So skipping unlikely
guesses would free little; the gap the stop test asks for (the car ahead braking at
6 m/s^2 while ours brakes about 5) is what blocks speeding up to pass.

**Assuming the car ahead brakes less hard (`--brake-ahead 5` / `4`): small gains.** 3 seeds each:

| `--brake-ahead` | Crashes (per seed) | Mean distance | Lane changes per drive |
|---|---|---|---|
| 6 | 0, 0, 0 | 831 m | 1.2 |
| 5 | 0, 0, 0 | 841 m | 1.4 |
| 4 | 1, 0, 0 (2,000,641) | 854 m | 2.3 |

5 keeps zero crashes for +10 m; 4 changes lanes twice as often but adds only 23 m and
brings back a crash. The braking gap is not the main thing holding distance down.

**Ignore paths under 3% for the 7 m limit (`--wall-prob 0.03`, with `--brake-ahead 5`): no change.**
0, 0, 0 crashes; 842 / 839 / 842 m (841 m without it); 1.4 lane changes per drive either
way. The braking check, which still counts every path, turns the same moves down.

**3 paths per car with every braking rule (`--brake-ahead 5`): crashes come back for 18 m.**
2, 2, 0 crashes (2,000,586, 2,000,796; 2,000,562, 2,000,984, all in seconds 2-3);
858 / 859 / 860 m against 0, 0, 0 and 841 m with 6 paths. The braking rules don't make up for the
missing paths, and with them on 3 paths no longer drives much farther.

## The plan

Each step keeps the old version available as an option, so results compare.

1. **Perception layer.** A module between the world and the planner that
   reports only what a sensor would: cars within a range (about 150 m), with
   noise on position and speed, cars hidden behind others left out, and
   optionally a short delay. The planner may only use what it reports.
2. **Debug viewer.** Videos showing, at each decision, what perception
   reported, the predicted paths, the plan chosen, and what really happened.
   This is the view a Tesla shows on its screen, and the main debugging tool.
3. **Triage report.** For each crash, rerun it with perfect perception, then
   perfect prediction, and report which swap fixes it, so every failure is
   blamed on a module.
4. **Prediction metrics.** ADE and FDE of the constant-velocity guess against
   what cars really did, as the baseline any learned predictor must beat.
5. **Planner realism.** A safety margin or an RSS-style gap rule, a compute
   budget (a cap on sequences tried per decision), and a cost for harsh
   braking.
6. **Learned prediction.** A network trained on simulator data to predict
   where cars will be 1 to 3 s ahead, including braking and lane changes,
   scored with the same metrics and plugged into the planner.
7. **Learning joins the planner.** The RL model's Q-values judge where each
   planned trajectory ends up (so the planner can see past 3 s), and its
   preferred moves guide which sequences to try.
8. **Scenario suite.** The crash library as a regression test, rerun after
   every change, with a summary of what got better and what got worse.

Start with step 1, then step 2: perception adds the main real-world
constraint, and the viewer is how failures get found and understood.

## Related work in this repo

- `stack/oracle.py`: the planner (`--predict perfect` or `constant-velocity`).
- `stack/compare_oracle.py`: a model and the planner side by side on the model's
  crashes.
- `rl/correct_crashes.py` and `rl/demos.py`: correct a model's crashes by keyboard,
  and train on rewards plus the corrections (DQfD margin loss). Built and
  tested; 9 crashes corrected so far, no training run yet.

**Cleanup (2026-12-24).** Removed the step-by-step learned predictor
(`stack/predictor.py`) and `stack/oracle.py`'s `--predict constant-velocity` and
`--predict learned`. Both kept the simulator inside the planner (it still moved the
cars and checked for crashes), so neither was a realistic driver, and
`stack/planner.py` replaces them (its own `--predict constant-velocity` is the
baseline). The code to describe each car to a network moved to `stack/forecaster.py`.
`stack/oracle.py` stays as the oracle: the same search on exact simulator copies,
the ceiling for the realistic planner. `stack/plan_viewer.py` films what the realistic
planner predicted and planned at each decision. Results above stay as they were;
the removed code is in git history up to 22fe01a.
