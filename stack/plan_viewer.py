"""The Plan viewer: videos that show what the Planner (stack/planner.py) saw and planned.

For each road it replays the Planner's drive (checking every move against results.json)
and draws it from above, frame by frame.

The full view shows:
- every car where it really is (grey; ours blue, red once crashed);
- at each decision, the paths guessed for the other cars (orange lines, darker = more
  likely), kept on screen until the next decision so you can see whether the cars
  followed them; a dashed outline marks where each car's likeliest path says it is now;
- the plan chosen at that decision (thick blue line for the planned moves, dashed for
  the keep-going-or-brake check after them);
- dots on every path at 1 s, 2 s, ... 6 s, coloured by second: a blue-plan dot and an
  orange-path dot of the same colour are the same moment, so a near miss is two
  same-coloured dots close together;
- if the plan comes too close to a guessed path, a red cross where, and a red outline
  of the car it came too close to.

With --simple, made to see WHY the Planner chose its plan:
- our plan (blue line);
- the cars that matter in their own colours, with a line for each guess (more solid =
  more likely); other cars grey (cars that never come within 15 m of any plan at the
  same moment);
- a plain-words line saying, for each other first move, why its best plan lost: which
  car's guess came too close and when, or how much shorter it was.

With --simple --meet, made to see WHERE each too-close plan meets the other car:
- for the chosen plan and the best plan for each other first move, if it comes too close, dashed
  boxes of our car and the other car at the first too-close moment, joined by a red line; a move
  that lost also gets its route as a thin dotted blue line;
- on RE-PLANNED frames, the old plan (the one the 0.2 s check rejected) as black dashes, driven
  from now as the check drives it, with its box where it first meets the fresh guesses;
- plans that hit the same guess at the same moment share one numbered red circle, and a panel under
  the road lists each number: which plans (by their full move sequence), whose guess, when, and the
  bumper and side gaps.
  (Not shown: plans that lost only on distance, later clashes of a plan, braking-check failures.)

The road is stretched across (lanes look wider than they are) so 200 m fit.

    python -m stack.plan_viewer runs/fast_highway/path_planner/<run>              # its crashes
    python -m stack.plan_viewer runs/fast_highway/path_planner/<run> --layouts 2000009 2000025

Writes <run>/plan_view/layout-<id>.mp4 (or plan_view_simple/), and all.mp4 if there's more than one road.

Runs with --check-every are replayed one frame at a time, as they were driven: a new plan is
shown at each whole decision and whenever the 0.2 s check made it plan again ("RE-PLANNED").
"""
import argparse
import json
import textwrap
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
OUR_BLUE = "#1f5fd6"
BEHIND, AHEAD = 40, 160  # metres shown behind and ahead of our car
FPS = 5
DECISION_HOLD = 2  # extra frames on each new plan, to read it
END_HOLD = 10  # extra frames at the end
PLAIN = {0: "change left", 1: "keep going", 2: "change right", 3: "speed up", 4: "slow down"}
NEAR = 60  # metres: with --simple, forecasts shown only for cars this close
LANE_GAP = 5.0  # metres sideways: less than this from us means our lane or the next one
RELEVANT = 15.0  # metres bumper to bumper: with --simple, cars whose guesses come this close to a plan are shown
CAR_COLOURS = ["#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#00a86b", "#d4a017",
               "#006400", "#ff69b4", "#a0522d", "#808000", "#4b0082", "#ff4500"]  # nothing blue (ours) or red (crash)


def car_colour(number: int) -> str:
    """Each other car's own colour (by its number)."""
    return CAR_COLOURS[number % len(CAR_COLOURS)]


# ---------------------------------------------------------------------------------------------
# Working out what the plan does
# ---------------------------------------------------------------------------------------------

def plan_route(sim, paths, moves, args) -> dict:
    """Where our car goes under the chosen plan, frame by frame, and where it first comes too close.

    Returns dict(planned=positions during the planned moves, tail=positions during the
    keep-going-or-brake check after them (or None), hit=frame it first comes too close (or None)).
    Does the same as the Planner's try_move and check_tail, but keeps every position to draw.
    """
    ego = pp.Ego(sim, getattr(args, "cancel", False))
    frames = pp.frames_per_decision()
    planned = [ego.car.position.copy()]
    tail = []
    hit = None
    frame = 0

    for move in moves:
        for position in ego.drive(move, frames):
            planned.append(position.copy())
            if hit is None and pp.too_close(position, paths, frame, args.margin_x, args.margin_y):
                hit = frame
            frame += 1

    plan_finished_clear = len(moves) == args.depth and hit is None
    if plan_finished_clear and args.tail:
        state = ego.save()
        for fallback_move in (pp.IDLE, pp.SLOWER):  # as the Planner's check_tail: keep going, else brake
            ego.load(state)
            tail = [ego.car.position.copy()]
            tail_frame = frame
            tail_hit = None
            for _ in range(args.tail):
                for position in ego.drive(fallback_move, frames):
                    tail.append(position.copy())
                    if tail_hit is None and pp.too_close(position, paths, tail_frame, args.margin_x, args.margin_y):
                        tail_hit = tail_frame
                    tail_frame += 1
            if tail_hit is None:
                break
        hit = tail_hit

    return dict(planned=np.array(planned), tail=np.array(tail) if tail else None, hit=hit)


def full_route(plan: dict) -> np.ndarray:
    """The planned moves' positions followed by the tail check's."""
    if plan["tail"] is None:
        return np.vstack([plan["planned"]])
    return np.vstack([plan["planned"], plan["tail"][1:]])


def first_too_close_path(paths, position, frame, args) -> int | None:
    """The index of the first path our car is too close to at this frame, or None."""
    gap = np.abs(paths[:, frame] - position)
    too_close = (gap[:, 0] < pp.CAR_LENGTH + args.margin_x) & (gap[:, 1] < pp.CAR_WIDTH + args.margin_y)
    indexes = np.where(too_close)[0]
    if len(indexes) == 0:
        return None
    return int(indexes[0])


def braking_blocker(ego, front, who, frame, args):
    """Like the Planner's can_brake, but says which path braking first comes too close to.

    Returns that path's (car, chance, is it a --brake-ahead copy), or None if braking stays clear.
    """
    state = ego.save()
    for _ in range(args.depth - 1 + args.tail):
        for position in ego.drive(pp.SLOWER, pp.frames_per_decision()):
            if pp.too_close(position, front, frame, args.margin_x, args.margin_y):
                ego.load(state)
                return who[first_too_close_path(front, position, frame, args)]
            frame += 1
    ego.load(state)
    return None


def brake_reason(block) -> str:
    """Why braking isn't safe, in plain words."""
    car, chance, is_hard_brake = block
    if is_hard_brake:
        return f"can't stop in time if car {car + 1} brakes hard"
    return f"braking after it comes too close to car {car + 1}'s {chance:.0%} guess"


def measure(sim, paths, cars, probs, moves, args, weights, hard=None) -> dict:
    """Drive a move sequence to its end (even past coming too close) and measure it.

    Returns dict(
      route:       our positions, frame by frame
      hit:         the frame it first comes too close, or None
      metres:      how far it goes
      room:        the --room cost, split by which car caused it ({car: metres})
      no_brake:    True if braking after the first move doesn't stay clear (--keep-brake)
      brake_block: what braking comes too close to (see braking_blocker), or None
    )
    """
    frames = pp.frames_per_decision()
    ego = pp.Ego(sim, getattr(args, "cancel", False))
    route = [ego.car.position.copy()]
    hit = None
    room = {}
    no_brake = False
    brake_block = None

    # What the braking check must stay clear of: paths of cars not behind us (and --brake-ahead copies),
    # with who each one belongs to.
    not_behind = paths[:, 0, 0] > ego.car.position[0] - pp.CAR_LENGTH
    front = paths[not_behind]
    who = [(int(car), float(chance), False) for car, chance in zip(cars[not_behind], probs[not_behind])]
    if hard is not None and len(hard):
        other_cars = [car for car in sim.road.vehicles if car is not sim.vehicle]
        ahead = np.array([other_cars[c].position[0] > sim.vehicle.position[0] for c in cars], bool)
        front = np.concatenate([front, hard])
        who += [(int(car), float(chance), True) for car, chance in zip(cars[ahead], probs[ahead])]

    for move_number, move in enumerate(moves):
        for position in ego.drive(move, frames):
            frame = len(route) - 1
            if hit is None and pp.too_close(position, paths, frame, args.margin_x, args.margin_y):
                hit = frame
            if getattr(args, "room", 0) and frame < paths.shape[1]:
                add_room_cost(room, position, paths, frame, cars, probs, args, weights)
            route.append(position.copy())

        if move_number == 0 and getattr(args, "keep_brake", False) and hit is None:
            brake_block = braking_blocker(ego, front, who, frames, args)
            no_brake = brake_block is not None

    return dict(route=np.array(route), hit=hit, metres=route[-1][0] - route[0][0], room=room,
                no_brake=no_brake, brake_block=brake_block)


def add_room_cost(room: dict, position, paths, frame, cars, probs, args, weights) -> None:
    """Add this frame's --room cost to `room`, under the car that causes it (as the Planner's room_shortfall)."""
    frames = pp.frames_per_decision()
    gap = np.abs(paths[:, frame] - position)
    in_our_lane = gap[:, 1] < pp.CAR_WIDTH + args.margin_y
    shortfall = np.clip(args.room - (gap[:, 0] - pp.CAR_LENGTH), 0, None) * in_our_lane

    if weights is not None:  # --room-prob: weighted by chance, added up per car; the worst car counts
        per_car = np.bincount(cars, shortfall * probs)
        if per_car.max() > 0:
            car = int(per_car.argmax())
            room[car] = room.get(car, 0) + args.room_weight * per_car[car] / frames
    elif shortfall.max() > 0:  # the closest path counts
        car = int(cars[shortfall.argmax()])
        room[car] = room.get(car, 0) + args.room_weight * shortfall.max() / frames


def why_not_line(name, measured, chosen, rest, paths, cars, probs, args) -> str:
    """One plain-words reason why a first move lost to the chosen one."""
    frames = pp.frames_per_decision()
    gain = measured["metres"] - chosen["metres"]
    extra_room = {car: cost - chosen["room"].get(car, 0) for car, cost in measured["room"].items()}
    nearer = None  # the car it gets noticeably closer to than the chosen plan does
    if extra_room and max(extra_room.values()) > 0.5:
        nearer = max(extra_room, key=extra_room.get)

    if measured["hit"] is not None:
        j = first_too_close_path(paths, measured["route"][measured["hit"] + 1], measured["hit"], args)
        seconds = (measured["hit"] + 1) / frames
        return f"Not '{name}': car {cars[j] + 1}'s {probs[j]:.0%} guess too close in {seconds:.1f} s"
    if measured["no_brake"] and not chosen["no_brake"]:
        return f"Not '{name}': {brake_reason(measured['brake_block'])}"
    if gain > 1 and nearer is not None:
        return f"Not '{name}': {gain:.0f} m farther, but closer to car {nearer + 1}'s guess (prefer room)"
    if gain < -1:
        later = " (it would have to slow down later)" if pp.SLOWER in rest else ""
        return f"Not '{name}': {-gain:.0f} m less in 5 s{later}"
    if nearer is not None:
        return f"Not '{name}': as far, but closer to car {nearer + 1}'s guess (prefer room)"
    return f"Not '{name}': about the same, ranked just below"


def explain(sim, paths, cars, probs, moves, plan, args, weights=None, hard=None) -> dict:
    """Why this plan: for each other first move, the best plan starting with it, and why it lost.

    Returns dict(why=the plain-words lines, relevant=the cars worth showing, brake_block=see measure).
    """
    frames = pp.frames_per_decision()
    ego = pp.Ego(sim, getattr(args, "cancel", False))
    start = ego.save()

    def measured_with_tail(sequence):
        """Measure the whole plan plus its tail. Like the Planner's check_tail, the tail keeps going,
        or brakes if keeping going comes too close during the tail."""
        plan_frames = args.depth * frames
        keep = measure(sim, paths, cars, probs, sequence + [pp.IDLE] * (args.depth - len(sequence) + args.tail),
                       args, weights, hard)
        if not args.tail or keep["hit"] is None or keep["hit"] < plan_frames or len(sequence) < args.depth:
            return keep
        brake = measure(sim, paths, cars, probs, sequence + [pp.SLOWER] * args.tail, args, weights, hard)
        return brake if brake["hit"] is None else keep

    chosen = measured_with_tail(list(moves))

    # The best plan for each other first move.
    turned_down = []
    for move in ego.allowed_moves():
        if move == moves[0]:
            continue
        ego.load(start)
        for _ in ego.drive(move, frames):
            pass
        rest = []
        if args.depth > 1:
            rest = pp.plan(ego, paths, ego.save(), args.depth - 1, frames, args, weights)[1]
        measured = measured_with_tail([move] + rest)
        turned_down.append((move, rest, measured))

    # Moves that came too close first, then the ones that went farthest.
    turned_down.sort(key=lambda t: (t[2]["hit"] is None, -t[2]["metres"]))
    lines = [why_not_line(PLAIN[move], measured, chosen, rest, paths, cars, probs, args)
             for move, rest, measured in turned_down]
    why = "\n".join(textwrap.wrap("   ".join(lines), 160, break_on_hyphens=False))

    # The cars worth showing: any whose guess comes within RELEVANT metres of one of these plans at the same moment.
    relevant = set()
    for route in [chosen["route"]] + [measured["route"] for _move, _rest, measured in turned_down]:
        n = min(len(route) - 1, paths.shape[1])
        gap = np.abs(paths[:, :n] - route[None, 1:n + 1])
        near = ((gap[..., 0] < pp.CAR_LENGTH + RELEVANT) & (gap[..., 1] < pp.CAR_WIDTH + args.margin_y)).any(1)
        relevant |= set(cars[near].tolist())
    # Also any car right beside us now (our lane or the next one), even if its guesses move away:
    # a guess that wrongly moves a car out of our way is worth seeing.
    us = sim.vehicle.position
    for number, car in enumerate(c for c in sim.road.vehicles if c is not sim.vehicle):
        if abs(car.position[0] - us[0]) < pp.CAR_LENGTH + RELEVANT and abs(car.position[1] - us[1]) < LANE_GAP:
            relevant.add(number)

    result = dict(why=why, relevant=relevant, brake_block=chosen["brake_block"],
                  ranking=ranking_line(moves[0], chosen, turned_down, frames))
    if SHOW_MEET:
        add_meets(result, sim, paths, cars, probs, moves, chosen, turned_down, args)
    return result


SHOW_MEET = False  # --meet
PREVIOUS_DECISION = {}  # for --meet: the frame and moves of the last decision (reset for each road)
PANEL_INCHES = 1.6  # for --meet: room under the road for the numbered list


def old_plan_route(sim, moves, frames_left, args) -> np.ndarray:
    """For --meet: where our car goes on the old plan from now, as the Planner's 0.2 s check drives it:
    finish the current move, then the plan's later moves, then the tail (keep going)."""
    frames = pp.frames_per_decision()
    ego = pp.Ego(sim, getattr(args, "cancel", False))
    route = [ego.car.position.copy()]
    route += [p.copy() for p in ego.drive(pp.IDLE, frames_left)]
    for move in moves[1:]:
        route += [p.copy() for p in ego.drive(move, frames)]
    route += [p.copy() for p in ego.drive(pp.IDLE, args.tail * frames)]
    return np.array(route)


def add_meets(result, sim, paths, cars, probs, moves, chosen, turned_down, args) -> None:
    """For --meet: add `meets` (where each too-close plan first meets a guess) and `old` (on a re-plan,
    the plan the check rejected) to explain()'s result, and the cars they meet to `relevant`."""
    frames = pp.frames_per_decision()
    meets = []
    entries = [(list(moves), chosen, True)] + [([m] + list(rest), measured, False) for m, rest, measured in turned_down]
    for sequence, measured, is_chosen in entries:
        hit = measured["hit"]
        if hit is None or hit >= paths.shape[1]:
            continue
        ours = measured["route"][hit + 1]
        j = first_too_close_path(paths, ours, hit, args)
        if j is None:
            continue
        words = " > ".join(PLAIN[x] for x in sequence)
        meets.append(dict(move=words.upper() if is_chosen else words, chosen=is_chosen, seconds=(hit + 1) / frames,
                          ours=ours, theirs=paths[j, hit], car=int(cars[j]), chance=float(probs[j]), path=int(j),
                          route=measured["route"][:hit + 2]))

    # A re-plan (less than a second since the last decision): the old plan, and where it meets the fresh guesses.
    result["old"] = None
    now = round(sim.time * sim.config["policy_frequency"])  # frames so far
    if PREVIOUS_DECISION and 0 < now - PREVIOUS_DECISION["frame"] < frames:
        old_moves = PREVIOUS_DECISION["moves"]
        route = old_plan_route(sim, old_moves, frames - (now - PREVIOUS_DECISION["frame"]), args)
        old = dict(route=route, words=" > ".join(PLAIN[m] for m in old_moves), meet=None)
        for g in range(min(len(route) - 1, paths.shape[1])):
            j = first_too_close_path(paths, route[g + 1], g, args)
            if j is not None:
                old["meet"] = dict(move="OLD PLAN", words=old["words"], chosen=False, seconds=(g + 1) / frames,
                                   ours=route[g + 1], theirs=paths[j, g], car=int(cars[j]), chance=float(probs[j]),
                                   path=int(j))
                meets.insert(0, old["meet"])
                break
        result["old"] = old
    PREVIOUS_DECISION.update(frame=now, moves=list(moves))
    result["meets"] = meets
    result["relevant"] = set(result["relevant"]) | {m["car"] for m in meets}


def group_meets(meets: list) -> list:
    """For --meet: plans that hit the same guess at the same moment become one group."""
    groups = []
    for m in meets:
        for g in groups:
            if g["path"] == m["path"] and abs(g["seconds"] - m["seconds"]) < 0.01:
                g["members"].append(m)
                break
        else:
            groups.append(dict(path=m["path"], seconds=m["seconds"], car=m["car"], chance=m["chance"],
                               theirs=m["theirs"], members=[m]))
    return groups


SHOW_RANKING = False  # --ranking


def ranking_line(chosen_move, chosen, turned_down, frames) -> str:
    """For --ranking: every move we could make now, the chosen one first, then the rest best first.

    Each shows how far the best plan starting with it goes in 5 s, or when it first comes too close.
    """
    def words(move, measured, chosen=False):
        name = PLAIN[move].upper() if chosen else PLAIN[move]
        if measured["hit"] is not None:
            return f"{name}: too close in {(measured['hit'] + 1) / frames:.1f} s"
        extra = " (no safe way to brake)" if measured["no_brake"] else ""
        return f"{name} {measured['metres']:.0f} m{extra}"

    # Clear moves by distance, then those with no safe way to brake, then those that come too close (later is better).
    rest = sorted(turned_down, key=lambda t: (t[2]["hit"] is not None, t[2]["no_brake"],
                                              -(t[2]["hit"] or 0), -t[2]["metres"]))
    entries = [words(chosen_move, chosen, chosen=True) + " (chosen)"] + [words(m, measured) for m, _r, measured in rest]
    return "Ranking: " + "   ".join(f"{i}. {e}" for i, e in enumerate(entries, 1))


# ---------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------

class View:
    """Draws frames of one road. highway-env calls _capture_frame between decisions."""

    def __init__(self, sim, simple: bool = False):
        self.simple = simple
        self.sim = sim
        self.lanes = sim.config["lanes_count"]
        tall = simple and SHOW_RANKING  # one more line of text on top
        self.fig, self.ax = plt.subplots(figsize=(16, 5.4 if tall else 4.9 if simple else 4.2), dpi=80)
        if simple:
            self.fig.subplots_adjust(left=0.02, right=0.99, top=0.66 if tall else 0.72, bottom=0.13 if tall else 0.14)
        else:
            self.fig.subplots_adjust(left=0.02, right=0.99, top=0.80, bottom=0.17)
        self.frames = []
        self.decision = None  # what was guessed and planned at the last decision
        self.k = 0  # frames since that decision
        self.caption = ""
        self.recording = False
        self.panel_texts = []
        if simple and SHOW_MEET:  # room under the road for the numbered list
            width, height = self.fig.get_size_inches()
            top_in = (1 - self.fig.subplotpars.top) * height
            bottom_in = self.fig.subplotpars.bottom * height
            new_height = height + PANEL_INCHES
            self.fig.set_size_inches(width, new_height)
            self.fig.subplots_adjust(top=1 - top_in / new_height, bottom=(bottom_in + PANEL_INCHES) / new_height)
            self.panel_top = PANEL_INCHES / new_height

    def _capture_frame(self) -> None:
        """highway-env calls this at every frame between decisions."""
        self.k += 1
        if self.recording:
            self.draw()

    def car(self, position, colour, fill=True, style="-", width=1.5, label=None):
        """A car-sized box at `position`, filled or just an outline, with an optional label."""
        corner = (position[0] - pp.CAR_LENGTH / 2, position[1] - pp.CAR_WIDTH / 2)
        self.ax.add_patch(Rectangle(corner, pp.CAR_LENGTH, pp.CAR_WIDTH,
                                    facecolor=colour if fill else "none", edgecolor=colour if not fill else "black",
                                    linestyle=style, linewidth=width, zorder=5 if fill else 6))
        if label is not None:
            self.ax.text(position[0], position[1], label, ha="center", va="center", fontsize=9, fontweight="bold",
                         color="white", zorder=7, clip_on=True)

    def draw_lanes(self, left_x) -> None:
        for i in range(self.lanes + 1):
            y = (i - 0.5) * 4
            is_edge = i in (0, self.lanes)
            self.ax.plot([left_x, left_x + BEHIND + AHEAD], [y, y], color="black" if is_edge else "#999",
                         linestyle="-" if is_edge else (0, (6, 6)), linewidth=1.5 if is_edge else 1, zorder=1)

    def set_axes(self, left_x) -> None:
        ax = self.ax
        ax.set_xlim(left_x, left_x + BEHIND + AHEAD)
        ax.set_ylim((self.lanes - 0.5) * 4 + 0.5, -2.5)  # lane 0 at the top, as in the simulator
        ax.set_yticks([])
        ax.set_xticks(np.arange(np.ceil(left_x / 20) * 20, left_x + BEHIND + AHEAD, 20))
        ax.tick_params(labelsize=8)

    def save_frame(self) -> None:
        if self.simple and SHOW_MEET:
            self.draw_meets()
        self.fig.canvas.draw()
        self.frames.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())

    def draw_meets(self) -> None:
        """--meet: the boxes where too-close plans meet a guess, numbered, and the list under the road."""
        for text in self.panel_texts:
            text.remove()
        self.panel_texts = []
        d = self.decision
        if d is None or "meets" not in d:
            return
        ax, fig = self.ax, self.fig
        left, right = ax.get_xlim()
        old = d.get("old")
        if old is not None:
            ax.plot(old["route"][:, 0], old["route"][:, 1], color="black", linewidth=2.5, linestyle=(0, (6, 3)),
                    alpha=0.75, zorder=2.3)
        lines = []
        for number, g in enumerate(group_meets(d["meets"]), 1):
            theirs = g["theirs"]
            colour = car_colour(g["car"])
            ax.add_patch(Rectangle((theirs[0] - pp.CAR_LENGTH / 2, theirs[1] - pp.CAR_WIDTH / 2), pp.CAR_LENGTH,
                                   pp.CAR_WIDTH, facecolor=colour, alpha=0.18, edgecolor=colour, linestyle="--",
                                   linewidth=2, zorder=6))
            texts = []
            for m in g["members"]:
                ours = m["ours"]
                is_old = m["move"] == "OLD PLAN"
                if m.get("route") is not None and not m["chosen"]:
                    ax.plot(m["route"][:, 0], m["route"][:, 1], color=OUR_BLUE, linewidth=1.6, linestyle=":",
                            alpha=0.9, zorder=2.25)
                our_colour = "black" if is_old else OUR_BLUE
                ax.add_patch(Rectangle((ours[0] - pp.CAR_LENGTH / 2, ours[1] - pp.CAR_WIDTH / 2), pp.CAR_LENGTH,
                                       pp.CAR_WIDTH, facecolor=our_colour, alpha=0.18, edgecolor=our_colour,
                                       linestyle="--", linewidth=2, zorder=6))
                ax.plot([ours[0], theirs[0]], [ours[1], theirs[1]], color="red", linewidth=1.5, zorder=7)
                bumper = max(abs(theirs[0] - ours[0]) - pp.CAR_LENGTH, 0)
                side = max(abs(theirs[1] - ours[1]) - pp.CAR_WIDTH, 0)
                name = f"OLD PLAN ({m['words']})" if is_old else m["move"]
                texts.append(f"{name} [{bumper:.1f} m bumper, {side:.1f} m side]")
            spot = np.mean([g["theirs"]] + [m["ours"] for m in g["members"]], axis=0)
            if left < spot[0] < right:
                ax.text(spot[0], spot[1], str(number), ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white", zorder=10, clip_on=True,
                        bbox=dict(boxstyle="circle,pad=0.25", facecolor="red", edgecolor="white"))
            plans = "1 plan" if len(texts) == 1 else f"{len(texts)} plans"
            lines.append(f"{number}.  {plans} hit car {g['car'] + 1}'s {g['chance']:.0%} guess at {g['seconds']:.1f} s:  "
                         + ";   ".join(texts))
        header = ("TOO CLOSE (numbered red circles on the road):  dashed boxes = where we and the other car would be;  "
                  "dotted blue = a move that lost" + (";  black dashes = the OLD plan that stopped being safe" if old else ""))
        if lines:
            body = [header] + [textwrap.fill(line, 210, subsequent_indent="       ") for line in lines]
        else:
            body = [header, "   (every plan considered here stays clear of every guess)"]
        self.panel_texts.append(fig.text(0.02, self.panel_top - 0.01, "\n".join(body), ha="left", va="top",
                                         fontsize=9.5, color="#222", linespacing=1.45))

    def draw_simple(self) -> None:
        """--simple: the real scene now, the guessed paths of the cars that matter, our plan, and why."""
        ax, sim, d = self.ax, self.sim, self.decision
        ax.clear()
        left_x = sim.vehicle.position[0] - BEHIND
        self.draw_lanes(left_x)

        explained = d is not None and "relevant" in d
        relevant = d["relevant"] if explained else set()
        if explained:  # faint lines: the whole route of each guess, and our plan
            for j in range(len(d["paths"])):
                car = d["cars"][j]
                if d["probs"][j] == pp.SAME_MERGE_CHANCE:  # a --same-merge path ("might change lanes now"): red dashes
                    line = np.vstack([d["start"][car], d["paths"][j]])
                    ax.plot(line[:, 0], line[:, 1], color="red", linewidth=2.5, linestyle=(0, (4, 3)),
                            alpha=0.9, zorder=2.1)
                elif car in relevant:
                    line = np.vstack([d["start"][car], d["paths"][j]])
                    ax.plot(line[:, 0], line[:, 1], color=car_colour(car), linewidth=2,
                            alpha=0.3 + 0.6 * d["probs"][j], zorder=2, solid_capstyle="round")
            route = full_route(d["plan"])
            ax.plot(route[:, 0], route[:, 1], color=OUR_BLUE, linewidth=3, alpha=0.8, zorder=2.2)

        other_cars = [car for car in sim.road.vehicles if car is not sim.vehicle]
        for car in sim.road.vehicles:
            if not (left_x - 10 < car.position[0] < left_x + BEHIND + AHEAD + 10):
                continue  # off screen
            if car is sim.vehicle:
                self.car(car.position, "red" if car.crashed else OUR_BLUE, label="us")
            else:
                number = other_cars.index(car)
                shown = number in relevant
                self.car(car.position, car_colour(number) if shown else "#ddd", label=str(number + 1) if shown else None)

        self.set_axes(left_x)
        title = self.caption
        if d is not None and "why" in d:
            title += "\n" + d["why"]
        if d is not None and d.get("ranking") and SHOW_RANKING:
            title += "\n" + d["ranking"]
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xlabel("BLUE = us and our plan   COLOURED = cars that matter, with their guessed paths "
                      "(more solid = more likely)   GREY = cars that don't"
                      + ("   RED DASHES = same-merge check: might change lanes now"
                         if d is not None and (np.asarray(d.get("probs", [])) == pp.SAME_MERGE_CHANCE).any() else ""),
                      fontsize=10)
        self.save_frame()

    def draw(self) -> None:
        """The full view (see the top of this file)."""
        if self.simple:
            return self.draw_simple()
        ax, sim, d = self.ax, self.sim, self.decision
        ax.clear()
        left_x = sim.vehicle.position[0] - BEHIND
        self.draw_lanes(left_x)
        if d is not None:
            self.draw_guesses(d)
            self.draw_plan(d)

        for car in sim.road.vehicles:
            if left_x - 10 < car.position[0] < left_x + BEHIND + AHEAD + 10:
                if car is sim.vehicle:
                    self.car(car.position, "red" if car.crashed else OUR_BLUE)
                else:
                    self.car(car.position, "#888")

        self.set_axes(left_x)
        ax.set_title(self.caption, fontsize=12, loc="left")
        legend = ("orange: predicted paths (darker = likelier), dashed outline = where the likeliest path says the car is now   "
                  "blue: the chosen plan (dashed = keep-on-or-brake check)   red X: plan comes too close   "
                  "dot colour = time ahead: " + "  ".join(f"{s} s" for s in range(1, 7)))
        ax.set_xlabel(legend, fontsize=8)
        for second, colour in enumerate(SECOND_COLOURS, 1):  # the colour key under the legend
            self.fig.patches.append(Rectangle((0.78 + 0.025 * second, 0.015), 0.012, 0.03, transform=self.fig.transFigure,
                                              facecolor=colour, edgecolor="black", linewidth=0.4))
        self.save_frame()
        self.fig.patches.clear()

    def draw_guesses(self, d) -> None:
        """Full view: every guessed path, its 1 s ... 6 s dots, and where the likeliest path says the car is now."""
        frames = pp.frames_per_decision()
        paths, probs, likely, cars = d["paths"], d["probs"], d["likely"], d["cars"]
        for j in range(len(paths)):
            line = np.vstack([d["start"][cars[j]], paths[j]])
            self.ax.plot(line[:, 0], line[:, 1], color="#ff8c00", alpha=0.25 + 0.75 * probs[j], linewidth=1.5, zorder=2)
            for second in range(1, len(SECOND_COLOURS) + 1):
                point = paths[j, second * frames - 1]
                self.ax.plot(*point, "o", color=SECOND_COLOURS[second - 1], markersize=4, markeredgecolor="black",
                             markeredgewidth=0.4, alpha=0.4 + 0.6 * probs[j], zorder=3)
            if likely[j] and 1 <= self.k <= paths.shape[1]:
                self.car(paths[j, self.k - 1], "#ff8c00", fill=False, style="--", width=1)

    def draw_plan(self, d) -> None:
        """Full view: our plan, its 1 s ... 6 s dots, and a red cross where it comes too close."""
        frames = pp.frames_per_decision()
        plan = d["plan"]
        route = full_route(plan)
        self.ax.plot(plan["planned"][:, 0], plan["planned"][:, 1], color=OUR_BLUE, linewidth=3.5, zorder=4)
        if plan["tail"] is not None:
            self.ax.plot(plan["tail"][:, 0], plan["tail"][:, 1], color=OUR_BLUE, linewidth=2, linestyle="--", zorder=4)
        for second in range(1, len(SECOND_COLOURS) + 1):
            if second * frames < len(route):
                self.ax.plot(*route[second * frames], "o", color=SECOND_COLOURS[second - 1], markersize=8,
                             markeredgecolor=OUR_BLUE, markeredgewidth=1.5, zorder=7)
        if plan["hit"] is not None:
            at = route[plan["hit"] + 1]
            self.ax.plot(*at, "x", color="red", markersize=16, markeredgewidth=3, zorder=8)
            j = first_too_close_path(d["paths"], at, plan["hit"], d["args"])
            if j is not None:
                self.car(d["paths"][j, plan["hit"]], "red", fill=False, width=2.5)


# ---------------------------------------------------------------------------------------------
# Filming a road
# ---------------------------------------------------------------------------------------------

def simple_safety_words(args, clear: bool, no_brake: bool) -> str:
    """--simple: how safe the chosen plan is, in plain words."""
    if not clear:
        return "NO SAFE PLAN LEFT: every plan comes too close to a guess"
    if no_brake:
        return "clear of every guess, but braking after it isn't"
    if getattr(args, "keep_brake", False):
        even = ", even if the car ahead brakes hard" if getattr(args, "brake_ahead", 0) else ""
        return f"clear of every guess, and braking after it stays clear{even}"
    return "clear of every guess"


def film(layout: int, episode: dict, args, last: int, simple: bool = False, until: float | None = None) -> list[np.ndarray]:
    """Replay one road and return its video frames: the last `last` seconds, or with `until`, the first `until` seconds."""
    frames = pp.frames_per_decision()
    check_every = getattr(args, "check_every", 0)
    env_config = config.ENV_CONFIG
    steps_per_second = 1
    if check_every:  # the run stepped one frame at a time (see the Planner's drive_one_road_checking)
        steps_per_second = frames
        env_config = {**config.ENV_CONFIG, "policy_frequency": config.ENV_CONFIG.get("simulation_frequency", 5)}
    env = gym.make(config.ENV_ID, render_mode="rgb_array", config=env_config)
    env.reset(seed=layout)
    sim = env.unwrapped
    view = View(sim, simple)
    sim.set_record_video_wrapper(view)
    PREVIOUS_DECISION.clear()
    names = pp.MOVE_NAMES
    first_recorded_step = max(0, len(episode["actions"]) - last * steps_per_second)
    stop_step = None
    if until is not None:  # the first `until` seconds, to compare with another run on the same road
        first_recorded_step = 0
        stop_step = int(round(until * steps_per_second))
    distance = 0.0
    crashed = False
    recent = []  # snapshots, one per step: the oldest is one second ago, for history
    moves = None
    frames_left = 0  # with --check-every: frames until the current move's second is over

    for step, recorded in enumerate(episode["actions"]):
        if step == stop_step:
            break
        history = recent[0] if len(recent) == steps_per_second else {}
        if steps_per_second == 1:
            when = f"Second {step + 1}"
        else:
            when = f"{step / steps_per_second:.1f} s"

        # Plan exactly as the Planner did, and check it makes the same move.
        decide = frames_left == 0 or not check_every
        checking = check_every and not decide and (frames - frames_left) % check_every == 0
        replanned = False
        if decide or checking:
            paths, cars, probs, likely = pp.guessed_paths(sim, args.predict, args.min_prob, details=True,
                                                          drift=getattr(args, "drift", 0.0), history=history,
                                                          same_merge=pp.same_merge(args)[0],
                                                          same_merge_ours=pp.same_merge(args)[1])
            weights = (cars, probs) if getattr(args, "room_prob", False) else None
            hard = pp.braking_paths(sim, paths, cars, args.brake_ahead) if getattr(args, "brake_ahead", 0) else None
            walls = pp.wall_paths(paths, probs, likely, args)
        if checking and not pp.plan_still_safe(pp.Ego(sim, getattr(args, "cancel", False)), paths, moves, frames_left, args, hard, walls):
            replanned = True
        recent.append(pp.snapshot(sim))
        recent = recent[-steps_per_second:]

        if not (decide or replanned):  # between decisions: keep going with the current move
            assert recorded == pp.IDLE, f"layout {layout} step {step + 1}: kept going, recorded {recorded}"
            view.recording = step >= first_recorded_step
            env.render()
            _obs, _reward, terminated, truncated, info = env.step(recorded)
            frames_left -= 1
            if (step + 1) % steps_per_second == 0:
                distance += info["speed"]
            crashed = info["crashed"]
            if crashed:
                view.caption = f"CRASHED at {when}"
            view._capture_frame()
            if crashed or terminated or truncated:
                break
            continue

        ego = pp.Ego(sim, getattr(args, "cancel", False))
        value, moves = pp.plan(ego, paths, ego.save(), args.depth, 0, args, weights, hard, walls)
        assert moves[0] == recorded, f"layout {layout} step {step + 1}: planned {moves[0]}, recorded {recorded}"
        frames_left = frames

        other_cars = [car for car in sim.road.vehicles if car is not sim.vehicle]
        view.decision = dict(paths=paths, cars=cars, probs=probs, likely=likely, args=args,
                             start=np.array([car.position for car in other_cars]),
                             plan=plan_route(sim, paths, moves, args))
        view.k = 0
        view.recording = step >= first_recorded_step

        clear = value > pp.TOO_CLOSE_SCORE / 2
        hit = view.decision["plan"]["hit"]
        if clear:
            status = "plan stays clear"
        else:
            if hit is None:  # the redrawn route didn't find the frame (it happens on the frame a collision is locked in)
                status = "NO CLEAR PLAN: every plan comes too close"
            else:
                seconds_clear = (hit + 1) / pp.frames_per_decision()
                status = f"NO CLEAR PLAN: every plan comes too close; this one stays clear for {seconds_clear:.1f} s"
        if replanned:
            status = "RE-PLANNED (the plan stopped being safe)   " + status
        view.caption = (f"layout {layout}   {when}   {sim.vehicle.speed:.1f} m/s   {distance:.0f} m   "
                        f"chose {names[recorded]}   plan: {', '.join(names[m] for m in moves)}   {status}")

        if simple:
            plain_plan = "  then  ".join(PLAIN[m] for m in moves)
            no_brake = clear and getattr(args, "keep_brake", False) and value < -pp.NO_BRAKE_PENALTY / 2

            def caption(safety):
                again = "RE-PLANNED: the plan stopped being safe   " if replanned else ""
                return (f"{again}{when}   {sim.vehicle.speed:.0f} m/s   Plan: {plain_plan}   ({safety})   "
                        f"Does now: {PLAIN[recorded].upper()}")

            view.caption = caption(simple_safety_words(args, clear, no_brake))
            if view.recording and sim.vehicle.impact is not None:
                # The simulator has already registered the collision (it shows next frame). Copies of our car would
                # inherit it, so their distances mean nothing here: say so instead of explaining the plan.
                view.decision.update(why="The simulator has already found the cars will touch within 0.2 s, whatever the move: the reasons are in the frames before",
                                     ranking="", relevant=explain(sim, paths, cars, probs, moves, view.decision["plan"],
                                                                  args, weights, hard)["relevant"])
                view.caption = f"{when}   {sim.vehicle.speed:.0f} m/s   COLLISION LOCKED IN"
                for _ in range(1 + DECISION_HOLD * 3):
                    view.draw_simple()
            elif view.recording:
                view.decision.update(explain(sim, paths, cars, probs, moves, view.decision["plan"], args, weights, hard))
                if no_brake and view.decision.get("brake_block") is not None:
                    view.caption = caption("clear of every guess, but " + brake_reason(view.decision["brake_block"]))
                for _ in range(1 + DECISION_HOLD * 3):
                    view.draw_simple()
        elif view.recording:
            for _ in range(1 + DECISION_HOLD):
                view.draw()

        env.render()  # turns on highway-env's frame-by-frame capture
        _obs, _reward, terminated, truncated, info = env.step(recorded)
        frames_left -= 1
        if (step + 1) % steps_per_second == 0:
            distance += info["speed"]
        crashed = info["crashed"]
        if crashed:
            if simple:
                view.caption = f"CRASHED at {when}"
            else:
                view.caption = f"layout {layout}   CRASHED at {when}   {distance:.0f} m"
        view._capture_frame()
        if crashed or terminated or truncated:
            break

    if stop_step is None or crashed:
        assert crashed == episode["crashed"], f"layout {layout}: crashed {crashed}, recorded {episode['crashed']}"
    view.frames.extend(view.frames[-1:] * END_HOLD)
    plt.close(view.fig)
    env.close()
    return view.frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="A stack/planner.py run folder.")
    parser.add_argument("--layouts", type=int, nargs="+", help="Layouts to film. Defaults to the ones it crashed on.")
    parser.add_argument("--last", type=int, default=10, help="Seconds to show before the end.")
    parser.add_argument("--until", type=float, help="Show the first N seconds instead (for before/after videos).")
    parser.add_argument("--simple", action="store_true",
                        help="Fewer lines: no time dots or outlines, nearby cars' forecasts only, plain-words plan.")
    parser.add_argument("--ranking", action="store_true",
                        help="With --simple: add a line ranking every move we could make now, with how far its best plan goes.")
    parser.add_argument("--meet", action="store_true",
                        help="With --simple: boxes where each too-close plan meets the other car, numbered, listed "
                             "under the road (and the old plan on re-plans).")
    cli = parser.parse_args()
    global SHOW_RANKING, SHOW_MEET
    SHOW_RANKING = cli.ranking and cli.simple
    SHOW_MEET = cli.meet and cli.simple
    if cli.meet and not cli.simple:
        parser.error("--meet needs --simple")

    results = json.loads((cli.run_dir / "results.json").read_text())
    args = argparse.Namespace(**results["args"])  # the options the run used
    pp.start_worker(results["env_config"], args.paths if args.predict == "paths" else None,
                    getattr(args, "stepwise", None) if args.predict == "stepwise" else None)
    episodes = {episode["layout"]: episode for episode in results["episodes"]}
    layouts = cli.layouts or [episode["layout"] for episode in results["episodes"] if episode["crashed"]]

    out = cli.run_dir / ("plan_view_simple" if cli.simple else "plan_view")
    if SHOW_RANKING:
        out = out.with_name(out.name + "_ranking")
    if SHOW_MEET:
        out = out.with_name(out.name + "_meet")
    if cli.until is not None:
        out = out.with_name(out.name + f"_first{cli.until:g}s")
    out.mkdir(exist_ok=True)
    all_frames = []
    for layout in layouts:
        frames = film(layout, episodes[layout], args, cli.last, cli.simple, cli.until)
        imageio.mimsave(out / f"layout-{layout}.mp4", frames, fps=FPS, macro_block_size=1)
        all_frames += frames
        print(f"  layout {layout}: {len(frames)} frames", flush=True)
    if len(layouts) > 1:
        imageio.mimsave(out / "all.mp4", all_frames, fps=FPS, macro_block_size=1)
    print(f"Videos in {out}")


if __name__ == "__main__":
    main()
