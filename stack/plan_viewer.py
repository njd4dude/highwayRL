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

With --simple, made to see why the Planner chose its plan:
- faint lines for the whole route of each guess (each car in its own colour) and of
  our plan;
- at each decision, first the Planner's imagined future, played forward 0 to 5 s, the
  boxes sliding along those lines: our car where the plan puts it (blue), the farthest plan it turned down (dashed blue
  outline), and each guess for every car that matters (its own colour, more solid =
  more likely); a box turns red-edged where it's too close at that moment;
- then the real second, the cars that matter in colour and the rest grey;
- a plain-words line saying which car and guess ruled out each plan that would have
  gone farther. Cars that never come within 15 m of any plan at the same moment are
  left out.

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
CAR_COLOURS = ["#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#7f7f7f", "#d4a017",
               "#006400", "#ff69b4", "#a0522d", "#808000", "#4b0082", "#ff4500"]  # nothing blue (ours) or red (crash)


def car_colour(n: int) -> str:
    """Each other car's own colour (by its number), for the car and its future boxes."""
    return CAR_COLOURS[n % len(CAR_COLOURS)]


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


RELEVANT = 15.0  # metres bumper to bumper: cars whose guesses come this close to a plan at the same moment are shown


def route_of(plan: dict) -> np.ndarray:
    return np.vstack([plan["planned"]] + ([plan["tail"][1:]] if plan["tail"] is not None else []))


def explain(sim, paths, cars, probs, moves, plan, args) -> dict:
    """Why this plan: for each other first move, the best plan starting with it and why it lost (too close to which
    car's guess and when, or how much shorter); the farthest of them (to draw), and the cars that matter."""
    fpd = pp.frames_per_decision()
    ego = pp.Ego(sim)
    start = ego.save()
    chosen = route_of(plan)
    turned_down = []
    for move in ego.moves():
        if move == moves[0]:
            continue
        ego.load(start)
        for _ in ego.drive(move, fpd):
            pass
        rest = pp.plan(ego, paths, ego.save(), args.depth - 1, fpd, args)[1] if args.depth > 1 else []
        # the whole plan, kept on to the end even past where it comes too close, so its length compares fairly
        ego.load(start)
        route, hit = [ego.car.position.copy()], None
        for m in [move] + rest + [pp.IDLE] * (args.depth - 1 - len(rest) + args.tail):
            for pos in ego.drive(m, fpd):
                if hit is None and pp.blocked(pos, paths, len(route) - 1, args.margin_x, args.margin_y):
                    hit = len(route) - 1
                route.append(pos.copy())
        turned_down.append((move, np.array(route), hit, rest))
    lines, runner_up = [], None
    # the ones that come too close first, then the farthest
    for move, route, hit, rest in sorted(turned_down, key=lambda t: (t[2] is None, -t[1][-1, 0])):
        if runner_up is None or route[-1, 0] > runner_up[-1, 0]:
            runner_up = route
        short = chosen[-1, 0] - route[-1, 0]
        if hit is not None:
            j = blocker(paths, route[hit + 1], hit, args)
            lines.append(f"Not '{PLAIN[move]}': car {cars[j] + 1}'s {probs[j]:.0%} guess too close in {(hit + 1) / fpd:.1f} s")
        elif short > 1:
            later = " (it would have to slow down later)" if pp.SLOWER in rest else ""
            lines.append(f"Not '{PLAIN[move]}': {short:.0f} m less in 5 s{later}")
        else:
            lines.append(f"Not '{PLAIN[move]}': as far, but less room or no safe way to brake")
    why = "   ".join(lines)
    relevant = set()
    for route in [chosen] + [t[1] for t in turned_down]:
        n = min(len(route) - 1, paths.shape[1])
        d = np.abs(paths[:, :n] - route[None, 1:n + 1])
        near = ((d[..., 0] < pp.LENGTH + RELEVANT) & (d[..., 1] < pp.WIDTH + args.margin_y)).any(1)
        relevant |= set(cars[near].tolist())
    return dict(why=why, farthest=runner_up, relevant=relevant)


def blocker(paths, pos, frame, args) -> int | None:
    d = np.abs(paths[:, frame] - pos)
    near = np.where((d[:, 0] < pp.LENGTH + args.margin_x) & (d[:, 1] < pp.WIDTH + args.margin_y))[0]
    return int(near[0]) if len(near) else None


class View:
    def __init__(self, sim, simple: bool = False):
        self.simple = simple
        self.sim = sim
        self.lanes = sim.config["lanes_count"]
        self.fig, self.ax = plt.subplots(figsize=(16, 4.6 if simple else 4.2), dpi=80)
        self.fig.subplots_adjust(left=0.02, right=0.99, top=0.76 if simple else 0.80, bottom=0.15 if simple else 0.17)
        self.frames = []
        self.decision = None  # what was predicted and planned at the last decision
        self.k = 0  # frames since that decision
        self.caption = ""
        self.recording = False
        self.dt = 1 / config.ENV_CONFIG.get("simulation_frequency", 5)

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

    def draw_simple(self, f: int | None = None) -> None:
        """The real scene now (f None), or the Planner's imagined scene f frames ahead of the last decision."""
        ax, sim, d = self.ax, self.sim, self.decision
        ax.clear()
        x0 = (d["plan"]["planned"][0, 0] if f is not None else sim.vehicle.position[0]) - BEHIND
        for i in range(self.lanes + 1):  # lane lines
            y = (i - 0.5) * 4
            edge = i in (0, self.lanes)
            ax.plot([x0, x0 + BEHIND + AHEAD], [y, y], color="black" if edge else "#999",
                    linestyle="-" if edge else (0, (6, 6)), linewidth=1.5 if edge else 1, zorder=1)
        relevant = d["relevant"] if d is not None and "relevant" in d else set()
        if d is not None and "relevant" in d:  # faint lines: the whole route of each guess, and of our plans
            for j in range(len(d["paths"])):
                if d["cars"][j] in relevant:
                    line = np.vstack([d["start"][d["cars"][j]], d["paths"][j]])
                    ax.plot(line[:, 0], line[:, 1], color=car_colour(d["cars"][j]), linewidth=2,
                            alpha=0.2 + 0.5 * d["probs"][j], zorder=2, solid_capstyle="round")
            route = route_of(d["plan"])
            ax.plot(route[:, 0], route[:, 1], color="#1f5fd6", linewidth=2.5, alpha=0.5, zorder=2.2)
            if d.get("farthest") is not None:
                ax.plot(d["farthest"][:, 0], d["farthest"][:, 1], color="#1f5fd6", linewidth=1.5, linestyle=(0, (3, 3)),
                        alpha=0.7, zorder=2.2)
        if f is None:
            others = [v for v in sim.road.vehicles if v is not sim.vehicle]
            for v in sim.road.vehicles:
                if x0 - 10 < v.position[0] < x0 + BEHIND + AHEAD + 10:
                    if v is sim.vehicle:
                        self.car(v.position, "red" if v.crashed else "#1f5fd6", label="us")
                    else:
                        n = others.index(v)
                        shown = n in relevant
                        self.car(v.position, car_colour(n) if shown else "#ddd", label=str(n + 1) if shown else None)
            legend = ("BLUE = us and our plan   COLOURED = cars that matter, with their guessed paths (more solid = more likely)   "
                      "GREY = cars that don't")
        else:
            args, paths, cars, probs = d["args"], d["paths"], d["cars"], d["probs"]
            route, alt = route_of(d["plan"]), d.get("farthest")
            ours = route[min(f, len(route) - 1)]
            theirs = alt[min(f, len(alt) - 1)] if alt is not None else None
            close = lambda a, b: abs(a[0] - b[0]) < pp.LENGTH + args.margin_x and abs(a[1] - b[1]) < pp.WIDTH + args.margin_y
            for j in np.argsort(probs):  # likeliest drawn last, on top
                if cars[j] not in relevant:
                    continue
                pos = paths[j, f - 1] if f >= 1 else d["start"][cars[j]]
                hit = close(pos, ours) or (theirs is not None and close(pos, theirs))
                ax.add_patch(Rectangle((pos[0] - pp.LENGTH / 2, pos[1] - pp.WIDTH / 2), pp.LENGTH, pp.WIDTH,
                                       facecolor=car_colour(cars[j]), alpha=0.2 + 0.7 * probs[j], zorder=3,
                                       edgecolor="red" if hit else "none", linewidth=3 if hit else 0))
                ax.text(pos[0], pos[1], f"{cars[j] + 1}", ha="center", va="center", fontsize=8, fontweight="bold",
                        alpha=0.4 + 0.6 * probs[j], zorder=3.5, clip_on=True)
            if theirs is not None:
                self.car(theirs, "#1f5fd6", fill=False, style="--", width=2)
            self.car(ours, "#1f5fd6", label="us")
            ax.text(0.995, 0.93, f"IMAGINED  +{f * self.dt:.1f} s", transform=ax.transAxes, ha="right", va="top",
                    fontsize=16, fontweight="bold", color="#1f5fd6")
            legend = ("LINES = whole guessed paths   BOXES = where everyone is at this moment (blue = us, dashed = the plan "
                      "turned down)   more solid = more likely   RED EDGE = too close now")
        ax.set_xlim(x0, x0 + BEHIND + AHEAD)
        ax.set_ylim((self.lanes - 0.5) * 4 + 0.5, -2.5)  # lane 0 at the top, as in the simulator
        ax.set_yticks([])
        ax.set_xticks(np.arange(np.ceil(x0 / 20) * 20, x0 + BEHIND + AHEAD, 20))
        ax.tick_params(labelsize=8)
        ax.set_title(self.caption + ("\n" + d["why"] if d is not None and "why" in d else ""), fontsize=12, loc="left")
        ax.set_xlabel(legend, fontsize=10)
        self.fig.canvas.draw()
        self.frames.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())

    def draw(self) -> None:
        if self.simple:
            return self.draw_simple()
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
            for j in range(len(paths)):
                line = np.vstack([d["start"][cars[j]], paths[j]])
                ax.plot(line[:, 0], line[:, 1], color="#ff8c00", alpha=0.25 + 0.75 * probs[j], linewidth=1.5, zorder=2)
                for s in range(1, len(SECOND_COLOURS) + 1):
                    p = paths[j, s * fpd - 1]
                    ax.plot(*p, "o", color=SECOND_COLOURS[s - 1], markersize=4, markeredgecolor="black",
                            markeredgewidth=0.4, alpha=0.4 + 0.6 * probs[j], zorder=3)
                if likely[j] and 1 <= self.k <= paths.shape[1]:
                    self.car(paths[j, self.k - 1], "#ff8c00", fill=False, style="--", width=1)
            plan = d["plan"]
            route = route_of(plan)
            ax.plot(plan["planned"][:, 0], plan["planned"][:, 1], color="#1f5fd6", linewidth=3.5, zorder=4)
            if plan["tail"] is not None:
                ax.plot(plan["tail"][:, 0], plan["tail"][:, 1], color="#1f5fd6", linewidth=2, linestyle="--", zorder=4)
            for s in range(1, len(SECOND_COLOURS) + 1):
                if s * fpd < len(route):
                    ax.plot(*route[s * fpd], "o", color=SECOND_COLOURS[s - 1], markersize=8,
                            markeredgecolor="#1f5fd6", markeredgewidth=1.5, zorder=7)
            if plan["hit"] is not None:
                at = route[plan["hit"] + 1]
                ax.plot(*at, "x", color="red", markersize=16, markeredgewidth=3, zorder=8)
                j = blocker(paths, at, plan["hit"], d["args"])
                if j is not None:
                    self.car(paths[j, plan["hit"]], "red", fill=False, width=2.5)
        for v in sim.road.vehicles:
            if x0 - 10 < v.position[0] < x0 + BEHIND + AHEAD + 10:
                ours = v is sim.vehicle
                self.car(v.position, ("red" if v.crashed else "#1f5fd6") if ours else "#888")
        ax.set_xlim(x0, x0 + BEHIND + AHEAD)
        ax.set_ylim((self.lanes - 0.5) * 4 + 0.5, -2.5)  # lane 0 at the top, as in the simulator
        ax.set_yticks([])
        ax.set_xticks(np.arange(np.ceil(x0 / 20) * 20, x0 + BEHIND + AHEAD, 20))
        ax.tick_params(labelsize=8)
        ax.set_title(self.caption, fontsize=12, loc="left")
        legend = ("orange: predicted paths (darker = likelier), dashed outline = where the likeliest path says the car is now   "
                  "blue: the chosen plan (dashed = keep-on-or-brake check)   red X: plan comes too close   "
                  "dot colour = time ahead: " + "  ".join(f"{s} s" for s in range(1, 7)))
        ax.set_xlabel(legend, fontsize=8)
        for s, c in enumerate(SECOND_COLOURS, 1):  # colour key under the legend
            self.fig.patches.append(Rectangle((0.78 + 0.025 * s, 0.015), 0.012, 0.03, transform=self.fig.transFigure,
                                              facecolor=c, edgecolor="black", linewidth=0.4))
        self.fig.canvas.draw()
        self.frames.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())
        self.fig.patches.clear()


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
                view.decision.update(explain(sim, paths, cars, probs, moves, view.decision["plan"], args))
                imagined = list(range(0, len(route_of(view.decision["plan"])), 2))  # every 0.4 s
                for f in [0] * DECISION_HOLD + imagined + [imagined[-1]] * DECISION_HOLD:
                    view.draw_simple(f)
        elif view.recording:
            for _ in range(1 + DECISION_HOLD):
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
