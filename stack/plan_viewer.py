"""The Plan viewer: videos that show what the Planner (stack/planner.py) saw and planned.

For each layout it replays the planner's drive (checking every decision against
results.json) and draws, frame by frame, from above:

- every car where it really is (grey; ours blue, red once crashed);
- at each decision, the paths predicted for the other cars (orange lines, darker =
  more likely), kept on screen until the next decision so you can see whether the
  cars followed them; a hollow outline marks where each car's most likely path says
  it should be right now;
- the plan chosen at that decision (thick blue line for the planned moves, dashed for
  the keep-on-or-brake check after them);
- dots on every path at 1 s, 2 s, ... 6 s, coloured by second: a blue-plan dot and an
  orange-path dot of the same colour are the same moment, so a near miss is two
  same-coloured dots close together;
- if the plan comes too close to a predicted path, a red cross where, and the red
  outline of the car it was too close to.

With --simple: forecasts only for cars near ours, the plan in plain words, every car
numbered, and no time dots. Each nearby car's guesses are coloured by rank, the same
colours for every car (orange = likeliest, then green, red, purple, pink, brown),
likelier ones wider and underneath so guesses on top of each other show as stripes; a
see-through box with its number shows where each guess puts it in 1 s. Our chosen plan is the solid blue line (with a see-through box where we'll be in
1 s); for each other first move, the best plan starting with it, which the Planner
didn't choose, is a dotted navy line.

The road is stretched across (lanes look wider than they are) so 200 m fit.

    python -m stack.plan_viewer runs/fast_highway/path_planner/<run>              # its crashes
    python -m stack.plan_viewer runs/fast_highway/path_planner/<run> --layouts 2000009 2000025

Writes <run>/plan_view/layout-<id>.mp4 and all.mp4.
"""
import argparse
import json
from pathlib import Path

import config  # first, to limit math threads before numpy loads

import gymnasium as gym
import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from stack import planner as pp

SECOND_COLOURS = ["#e6194b", "#f58231", "#ffe119", "#3cb44b", "#42d4f4", "#911eb4"]  # 1 s .. 6 s
BEHIND, AHEAD = 40, 160  # metres shown around our car
FPS = 5
DECISION_HOLD = 2  # extra frames on each new plan, to read it
END_HOLD = 10
PLAIN = {0: "change left", 1: "keep going", 2: "change right", 3: "speed up", 4: "slow down"}
NEAR = 60  # metres: with --simple, forecasts shown only for cars this close
GUESS_COLOURS = ["#ff8c00", "#2ca02c", "#d62728", "#9467bd", "#e377c2", "#8c564b"]  # each car's guesses, likeliest first
GUESS_NAMES = ["1st", "2nd", "3rd", "4th", "5th", "6th"]


def plan_path(sim, paths, moves, args) -> dict:
    """Where our car goes under the chosen plan, frame by frame, and where it first comes too close."""
    ego = pp.Ego(sim)
    fpd = pp.frames_per_decision()
    planned, tail, hit = [ego.car.position.copy()], [], None
    frame = 0
    for move in moves:
        for pos in ego.drive(move, fpd):
            planned.append(pos.copy())
            if hit is None and pp.blocked(pos, paths, frame, args.margin_x, args.margin_y):
                hit = frame
            frame += 1
    if len(moves) == args.depth and hit is None and args.tail:
        state = ego.save()
        for fallback in (pp.IDLE, pp.SLOWER):  # as tail_value: keep on, else brake
            ego.load(state)
            tail, f, tail_hit = [ego.car.position.copy()], frame, None
            for _ in range(args.tail):
                for pos in ego.drive(fallback, fpd):
                    tail.append(pos.copy())
                    if tail_hit is None and pp.blocked(pos, paths, f, args.margin_x, args.margin_y):
                        tail_hit = f
                    f += 1
            if tail_hit is None:
                break
        hit = tail_hit
    return dict(planned=np.array(planned), tail=np.array(tail) if tail else None, hit=hit)


def options(sim, paths, moves, args) -> list[tuple[int, np.ndarray]]:
    """For each first move other than the chosen one: the best plan starting with it, as a route (kept on after)."""
    fpd = pp.frames_per_decision()
    ego = pp.Ego(sim)
    start = ego.save()
    out = []
    for move in ego.moves():
        if move == moves[0]:
            continue
        ego.load(start)
        route = [ego.car.position.copy()] + [p.copy() for p in ego.drive(move, fpd)]
        rest = []
        if args.depth > 1:
            _v, rest = pp.plan(ego, paths, ego.save(), args.depth - 1, fpd, args)
            ego.load(start)
            route = [ego.car.position.copy()] + [p.copy() for p in ego.drive(move, fpd)]
        for m in rest + [pp.IDLE] * (args.depth - 1 - len(rest) + args.tail):
            route += [p.copy() for p in ego.drive(m, fpd)]
        out.append((move, np.array(route)))
    return out


def blocker(paths, pos, frame, args) -> int | None:
    d = np.abs(paths[:, frame] - pos)
    near = np.where((d[:, 0] < pp.LENGTH + args.margin_x) & (d[:, 1] < pp.WIDTH + args.margin_y))[0]
    return int(near[0]) if len(near) else None


class View:
    def __init__(self, sim, simple: bool = False):
        self.simple = simple
        self.sim = sim
        self.lanes = sim.config["lanes_count"]
        self.fig, self.ax = plt.subplots(figsize=(16, 4.2), dpi=80)
        self.fig.subplots_adjust(left=0.02, right=0.99, top=0.80, bottom=0.17)
        self.frames = []
        self.decision = None  # what was predicted and planned at the last decision
        self.k = 0  # frames since that decision
        self.caption = ""
        self.recording = False

    def _capture_frame(self) -> None:  # highway-env calls this between decisions
        self.k += 1
        if self.recording:
            self.draw()

    def car(self, pos, colour, fill=True, style="-", width=1.5, label=None):
        self.ax.add_patch(Rectangle((pos[0] - pp.LENGTH / 2, pos[1] - pp.WIDTH / 2), pp.LENGTH, pp.WIDTH,
                                    facecolor=colour if fill else "none", edgecolor=colour if not fill else "black",
                                    linestyle=style, linewidth=width, zorder=5 if fill else 6))
        if label is not None:
            self.ax.text(pos[0], pos[1], label, ha="center", va="center", fontsize=9, fontweight="bold",
                         color="white", zorder=7, clip_on=True)

    def ghost(self, pos, colour, alpha, label=None, z=3.0):
        """A see-through box where a car will be, with its number."""
        self.ax.add_patch(Rectangle((pos[0] - pp.LENGTH / 2, pos[1] - pp.WIDTH / 2), pp.LENGTH, pp.WIDTH,
                                    facecolor=colour, edgecolor=colour, alpha=alpha, linewidth=1, zorder=z))
        if label is not None:
            self.ax.text(pos[0], pos[1], label, ha="center", va="center", fontsize=7, color="black",
                         alpha=min(1.0, 0.3 + alpha), zorder=3.5, clip_on=True)

    def draw(self) -> None:
        ax, sim, d = self.ax, self.sim, self.decision
        ax.clear()
        ego_x = sim.vehicle.position[0]
        x0 = ego_x - BEHIND
        for i in range(self.lanes + 1):  # lane lines
            y = (i - 0.5) * 4
            edge = i in (0, self.lanes)
            ax.plot([x0, x0 + BEHIND + AHEAD], [y, y], color="black" if edge else "#999",
                    linestyle="-" if edge else (0, (6, 6)), linewidth=1.5 if edge else 1, zorder=1)
        fpd = pp.frames_per_decision()
        if d is not None:
            paths, probs, likely, cars = d["paths"], d["probs"], d["likely"], d["cars"]
            labelled = {}  # car: where its number is already written, so overlapping boxes share one
            rank = {}  # car: how many of its paths are drawn so far (paths go likeliest first)
            for j in np.argsort(-probs):
                if self.simple and np.abs(d["start"][cars[j]] - d["plan"]["planned"][0])[0] > NEAR:
                    continue
                line = np.vstack([d["start"][cars[j]], paths[j]])
                if self.simple:
                    r = rank.get(cars[j], 0)
                    rank[cars[j]] = r + 1
                    colour = GUESS_COLOURS[min(r, len(GUESS_COLOURS) - 1)]
                    # likelier guesses wider and underneath, so guesses on top of each other show as stripes
                    ax.plot(line[:, 0], line[:, 1], color=colour, linewidth=max(1.2, 7 - 1.2 * r), zorder=2 + 0.05 * r,
                            solid_capstyle="butt")
                    pos = paths[j, fpd - 1]
                    near = labelled.setdefault(cars[j], [])
                    new = all(np.abs(pos - q).max() > 2.5 for q in near)
                    if new:
                        near.append(pos)
                    self.ghost(pos, colour, 0.15 + 0.3 * probs[j], str(cars[j] + 1) if new else None, z=3.3 - 0.05 * r)
                    continue
                ax.plot(line[:, 0], line[:, 1], color="#ff8c00", alpha=0.25 + 0.75 * probs[j], linewidth=1.5, zorder=2)
                for s in range(1, len(SECOND_COLOURS) + 1 if not self.simple else 1):
                    p = paths[j, s * fpd - 1]
                    ax.plot(*p, "o", color=SECOND_COLOURS[s - 1], markersize=4, markeredgecolor="black",
                            markeredgewidth=0.4, alpha=0.4 + 0.6 * probs[j], zorder=3)
                if likely[j] and not self.simple and 1 <= self.k <= paths.shape[1]:
                    self.car(paths[j, self.k - 1], "#ff8c00", fill=False, style="--", width=1)
            plan = d["plan"]
            if self.simple:
                for move, alt in d.get("options", []):
                    ax.plot(alt[:, 0], alt[:, 1], color="#0b1f5c", linewidth=1.5, linestyle=(0, (2, 2)), zorder=4.2)
            ax.plot(plan["planned"][:, 0], plan["planned"][:, 1], color="#1f5fd6", linewidth=3.5, zorder=4)
            if plan["tail"] is not None:
                ax.plot(plan["tail"][:, 0], plan["tail"][:, 1], color="#1f5fd6", linewidth=2 if self.simple else 2,
                        linestyle="-" if self.simple else "--", zorder=4)
            route = np.vstack([plan["planned"]] + ([plan["tail"][1:]] if plan["tail"] is not None else []))
            if self.simple and fpd < len(route):
                self.ghost(route[fpd], "#1f5fd6", 0.3, "1s")
            for s in range(1, len(SECOND_COLOURS) + 1 if not self.simple else 1):
                if s * fpd < len(route):
                    ax.plot(*route[s * fpd], "o", color=SECOND_COLOURS[s - 1], markersize=8,
                            markeredgecolor="#1f5fd6", markeredgewidth=1.5, zorder=7)
            if plan["hit"] is not None:
                at = route[plan["hit"] + 1]
                ax.plot(*at, "x", color="red", markersize=16, markeredgewidth=3, zorder=8)
                j = blocker(paths, at, plan["hit"], d["args"])
                if j is not None and not self.simple:
                    self.car(paths[j, plan["hit"]], "red", fill=False, width=2.5)
        others = [v for v in sim.road.vehicles if v is not sim.vehicle]  # numbered as the forecasts are
        for v in sim.road.vehicles:
            if x0 - 10 < v.position[0] < x0 + BEHIND + AHEAD + 10:
                ours = v is sim.vehicle
                label = None if not self.simple else ("us" if ours else str(others.index(v) + 1))
                self.car(v.position, ("red" if v.crashed else "#1f5fd6") if ours else "#888", label=label)
        ax.set_xlim(x0, x0 + BEHIND + AHEAD)
        ax.set_ylim((self.lanes - 0.5) * 4 + 0.5, -2.5)  # lane 0 at the top, as in the simulator
        ax.set_yticks([])
        ax.set_xticks(np.arange(np.ceil(x0 / 20) * 20, x0 + BEHIND + AHEAD, 20))
        ax.tick_params(labelsize=8)
        ax.set_title(self.caption, fontsize=12, loc="left")
        legend = ("orange: predicted paths (darker = likelier), dashed outline = where the likeliest path says the car is now   "
                  "blue: the chosen plan (dashed = keep-on-or-brake check)   red X: plan comes too close   "
                  "dot colour = time ahead: " + "  ".join(f"{s} s" for s in range(1, 7)))
        if self.simple:
            legend = ("SOLID BLUE = our plan   DOTTED NAVY = plans it didn't choose   COLOURED LINES = each car's guesses "
                      "(colour = how likely, see top right)   SEE-THROUGH BOXES = where each car will be in 1 s")
            self.fig.text(0.74, 0.86, "Each car's guesses, most to least likely:", fontsize=9, ha="right")
            for r, (c, name) in enumerate(zip(GUESS_COLOURS, GUESS_NAMES)):
                self.fig.text(0.745 + 0.04 * r, 0.86, f"\u25A0 {name}", color=c, fontsize=10, fontweight="bold")
        ax.set_xlabel(legend, fontsize=8 if not self.simple else 10)
        for s, c in enumerate(SECOND_COLOURS if not self.simple else [], 1):  # colour key under the legend
            self.fig.patches.append(Rectangle((0.78 + 0.025 * s, 0.015), 0.012, 0.03, transform=self.fig.transFigure,
                                              facecolor=c, edgecolor="black", linewidth=0.4))
        self.fig.canvas.draw()
        self.frames.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())
        self.fig.patches.clear()
        self.fig.texts.clear()


def film(layout: int, episode: dict, args, last: int, simple: bool = False) -> list[np.ndarray]:
    env = gym.make(config.ENV_ID, render_mode="rgb_array", config=config.ENV_CONFIG)
    env.reset(seed=layout)
    sim = env.unwrapped
    view = View(sim, simple)
    sim.set_record_video_wrapper(view)
    names = pp.NAMES
    start = max(0, episode["steps"] - last)
    distance, crashed = 0.0, False
    history = {}
    for step, recorded in enumerate(episode["actions"]):
        paths, cars, probs, likely = pp.predicted_paths(sim, args.predict, args.min_prob, details=True,
                                                        drift=getattr(args, "drift", 0.0), history=history)
        history = pp.snapshot(sim)
        ego = pp.Ego(sim)
        value, moves = pp.plan(ego, paths, ego.save(), args.depth, 0, args)
        assert moves[0] == recorded, f"layout {layout} decision {step + 1}: planned {moves[0]}, recorded {recorded}"
        others = [v for v in sim.road.vehicles if v is not sim.vehicle]
        view.decision = dict(paths=paths, cars=cars, probs=probs, likely=likely, args=args,
                             start=np.array([v.position for v in others]), plan=plan_path(sim, paths, moves, args))
        if simple and step >= start:
            view.decision["options"] = options(sim, paths, moves, args)
        view.k = 0
        view.recording = step >= start
        clear = value > pp.CRASH / 2
        hit = view.decision["plan"]["hit"]
        status = "plan stays clear" if clear else (
            f"NO CLEAR PLAN: every plan comes too close; this one stays clear for {(hit + 1) / pp.frames_per_decision():.1f} s")
        view.caption = (f"layout {layout}   decision {step + 1}   {sim.vehicle.speed:.1f} m/s   {distance:.0f} m   "
                        f"chose {names[recorded]}   plan: {', '.join(names[m] for m in moves)}   {status}")
        if simple:
            plain = "  then  ".join(PLAIN[m] for m in moves)
            safe = "safe" if clear else "NO SAFE PLAN LEFT"
            view.caption = (f"Second {step + 1}   {sim.vehicle.speed:.0f} m/s   Plan: {plain}   ({safe})   "
                            f"Does now: {PLAIN[recorded].upper()}")
        if view.recording:
            for _ in range(1 + DECISION_HOLD * (3 if simple else 1)):
                view.draw()
        env.render()  # turns on highway-env's frame-by-frame capture
        _obs, _r, terminated, truncated, info = env.step(recorded)
        distance += info["speed"] / config.decisions_per_second()
        crashed = info["crashed"]
        if crashed:
            view.caption = (f"CRASHED in second {step + 1}" if simple else f"layout {layout}   CRASHED at decision {step + 1}   {distance:.0f} m")
        view._capture_frame()
        if crashed or terminated or truncated:
            break
    assert crashed == episode["crashed"], f"layout {layout}: crashed {crashed}, recorded {episode['crashed']}"
    view.frames.extend(view.frames[-1:] * END_HOLD)
    plt.close(view.fig)
    env.close()
    return view.frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="A stack/planner.py run folder.")
    parser.add_argument("--layouts", type=int, nargs="+", help="Layouts to film. Defaults to the ones it crashed on.")
    parser.add_argument("--last", type=int, default=10, help="Decisions to show before the end.")
    parser.add_argument("--simple", action="store_true", help="Fewer lines: no time dots or outlines, nearby cars' forecasts only, plain-words plan.")
    cli = parser.parse_args()

    res = json.loads((cli.run_dir / "results.json").read_text())
    args = argparse.Namespace(**res["args"])
    pp.init(res["env_config"], args.paths if args.predict == "paths" else None)
    episodes = {e["layout"]: e for e in res["episodes"]}
    layouts = cli.layouts or [e["layout"] for e in res["episodes"] if e["crashed"]]
    out = cli.run_dir / ("plan_view_simple" if cli.simple else "plan_view")
    out.mkdir(exist_ok=True)
    combined = []
    for layout in layouts:
        frames = film(layout, episodes[layout], args, cli.last, cli.simple)
        imageio.mimsave(out / f"layout-{layout}.mp4", frames, fps=FPS, macro_block_size=1)
        combined += frames
        print(f"  layout {layout}: {len(frames)} frames", flush=True)
    if len(layouts) > 1:
        imageio.mimsave(out / "all.mp4", combined, fps=FPS, macro_block_size=1)
    print(f"Videos in {out}")


if __name__ == "__main__":
    main()
