"""Replan several phases of the season as a single set of physical walks.

A campaign consists of one state at departure, the paths towards the second
merit tower, a small set of special moves and the final walks. The crew that
does not spend a merit charge simply keeps walking. Its pre-flight and
post-flight work can be exchanged with other crews. No serialized prefix,
route or score is loaded.
"""

from __future__ import annotations

from random import Random
from time import perf_counter

import networkx as nx
import numpy as np

from solver.alternative.alternating import Grid
from solver.sweep.stitch import projected_cost
from solver.sweep.sweep_pricing import realized_trails


def jobs(lines):
    """Extract only purposeful actions. Owned paths will be computed afresh."""
    flight = None
    for line in lines:
        p = line.split()
        if not p:
            continue
        if p[0] == "SCROLL_TELEPORT":
            flight = (int(p[1][1:]), int(p[2]))
        if p[0] in ("OCCUPY", "TRADE", "TRAIN"):
            t, u = int(p[1][1:]), int(p[2])
            fly = (t, u) == flight
            if fly:
                flight = None
            yield t, u, fly


def bridge_cells(before, commands):
    """Preserve only those old cells actually needed to reach the prizes."""
    m = before.mm
    owned = set(before.s.occupied_tiles)
    pos = {t.team_id: t.tile_id for t in before.s.teams}
    mandatory = set()
    for t, u, fly in commands:
        if fly:
            with_access = sorted(owned.intersection(m.G[u]))
            if with_access:
                mandatory.add(with_access[0])
        elif pos[t] != u:
            path = nx.shortest_path(m.G.subgraph(owned | {u}), pos[t], u)
            mandatory.update(path[:-1])
        owned.add(u)
        pos[t] = u
    # Some walks run through a prize just earned by the other crew.
    # Only cells already on the board before the first charge have to
    # be preserved by the approach planner.
    return mandatory.intersection(before.s.occupied_tiles)


def supply_blocks(m, steps):
    """Keep the successful charge window on each physical crew."""
    starts = dict(m.supply_towers)
    blocked = set()
    left = {}
    for t, u, fly in steps:
        if left.get(t, 0):
            blocked.add(u)
            left[t] -= 1
        if u in starts:
            blocked.add(u)
            left[t] = starts[u]
    return blocked


def placements(walk, order):
    """Find an ordered subsequence of visits, keeping multiple visits distinct."""
    index = 0
    for goal in order:
        index = walk.index(goal, index + 1)
        yield index


class Campaign:
    """One continuous connection across the two teams' waiting periods."""

    def __init__(self, base, final):
        self.roads, self.before, self.first = base._live_stages
        early = self.early = self.roads.s
        self.base = base
        m = self.m = base.mm
        self.crews = list(self.roads.actor)
        self.commands = list(jobs(base.lines[len(self.before.lines) :]))
        taken = {u for _, u, _ in self.commands}
        self.awards = taken
        self.owner = next(t for t, u, _ in self.commands if u in dict(m.wm_towers))
        self.idle = next(t for t in self.crews if t != self.owner)
        self.station = max(t.team_id for t in base.s.teams) + 1
        self.cut = {self.owner: self.station, self.idle: self.idle}
        self.paving = realized_trails(early, self.before)
        tails = realized_trails(base, final)
        if not tails or not self.paving:
            raise ValueError(
                "The working segments must be walks with fixed portals only"
            )
        self.origins = {t: p[0] for t, p in tails.items()}
        self.anchor = {t: self.before.s.team(t).tile_id for t in self.crews}
        if tails[self.idle][0] != self.anchor[self.idle]:
            raise ValueError("The standby team did not wait at its original location")
        self.initial = dict(tails)
        self.initial[self.station] = self.paving[self.owner]
        self.initial[self.idle] = self.paving[self.idle][:-1] + tails[self.idle]
        self.bridge = bridge_cells(self.before, self.commands)
        self.frozen = supply_blocks(
            m, jobs(self.before.lines[len(early.lines) : len(self.before.lines)])
        )
        self.required = set(m.camps) | set(m.portals) | self.frozen | self.bridge
        self.orders = {}
        self.ap = {}
        self.surplus = {}
        self.guards = {}
        self.recovery = m.d.season["daily_action_recovery"]
        old = early.s.occupied_tiles
        for t in self.crews:
            move = self.paving[t]
            todo = self.required | {self.anchor[t]}
            positions = [(i, u) for i, u in enumerate(move) if i and u in todo]
            key = self.cut[t]
            self.orders[key] = [u for i, u in positions]
            self.guards[key] = [i for i, u in positions]
            self.ap[key] = early.team_ap_avail(t) + self.recovery * (
                m.s2_end - early.s.day
            )
            self.surplus[key] = early.team_ap_avail(t) + self.recovery * (
                self.before.s.day - early.s.day
            )
        # Captures during the merit excursion have a fixed value and all
        # their charged visits appear separately from the moving paths.
        view = early.clone()
        view.s.occupied_tiles = set(old) | taken
        self.grid = Grid(view)
        self.grid.total = projected_cost(view, self.initial) + final.s.food
        self.fresh = set(m.camps) - old
        self.room = {
            t.team_id: base.team_ap_avail(t.team_id)
            + (base.eng.season_days - base.s.day) * self.recovery
            for t in base.s.teams
        }
        self.references = {}
        self.timetable = {}
        self.cash_margin = 75
        self.reserve = 0
        self.window = 0

    def policy(self, paths, crews, tour, finish, rules, lock, ap):
        limits = []
        for u in self.awards:
            # Do not move a later prize to the approach to its own tower.
            rules[self.grid.ix[u], 6] = 1
        for j, t in enumerate(crews):
            path = paths[t]
            load = np.cumsum([0] + [ap[i] for i in tour[t]])
            total = int(load[-1])
            available = self.room.get(t, 0)
            if t not in self.orders:
                limits.append(max(available, total))
                continue
            rules[finish - len(crews) + j, 6] = int(bool(self.orders[t]))
            prices = np.cumsum([0] + [rules[i, 3] for i in tour[t]])
            # The pre-tower approach must preserve its own terminus, but
            # the uncharged crew can exchange ends with either final crew.
            if t == self.station:
                rules[finish + j, 0] = j + 1
                lock[finish + j] = 1
            last = 0
            for k, i in enumerate(placements(path, self.orders[t]), 1):
                u = path[i]
                v = tour[t][i - 1]
                last = int(load[i])
                cap = 0
                if u in self.fresh:
                    wanted = self.ap[t] + self.window
                    cap = max(1, last, wanted)
                if k == len(self.orders[t]):
                    cap = (
                        max(1, last, self.surplus[t] + self.reserve) if not cap else cap
                    )
                rules[v, :3] = (j + 1, k, cap)
                baseline = self.timetable.setdefault((t, k), int(prices[i]))
                if u in self.fresh or k == len(self.orders[t]):
                    rules[v, 4] = max(int(prices[i]), baseline + self.cash_margin)
                if k == len(self.orders[t]):
                    rules[v, 5] = 1 + max(total - last, available)
                if u in self.frozen:
                    lock[v] = 1
            initial = max(last, self.surplus[t] + self.reserve)
            limits.append(max(total, available + initial))
            self.references[t] = last
        return np.array(limits, np.int32)

    def split(self, paths):
        t = self.idle
        stop = list(placements(paths[t], self.orders[t]))
        where = stop[-1] if stop else 0
        head = {self.owner: paths[self.station], t: paths[t][: where + 1]}
        tail = {v: p for v, p in paths.items() if v != self.station}
        tail[t] = paths[t][where:]
        if any(p[-1] != self.anchor[u] for u, p in head.items()):
            raise ValueError("A fixed endpoint moved")
        return head, tail

    def release(self, paths, *, alternate=False):
        head, tail = self.split(paths)
        walks = [head[t][1:] for t in self.crews]
        z = self.roads.materialize(walks, {"first": self.first ^ int(alternate)})
        if z is None:
            return None, "calendar"
        if z.camp_food_gained < self.before.camp_food_gained - 50:
            return None, "camp"
        if z.supply_saved < self.before.supply_saved - 8:
            return None, "supply"
        if not self.bridge.issubset(z.s.occupied_tiles):
            return None, "bridge"
        for t, u, flight in self.commands:
            if u in z.s.occupied_tiles:
                return None, "early"
            if not (z.scroll_and_resolve(t, u) if flight else z.move_and_resolve(t, u)):
                return None, "flight" if flight else "merit"
        if z.wm_gained != self.base.wm_gained:
            return None, "bonus"
        if any(z.s.team(t).tile_id != p[0] for t, p in tail.items()):
            return None, "origin"
        return (z, tail), None


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.fourth import sweep as route
    from solver.alternative.fourth_circuit import dispatch
    from solver.alternative.recombine import value

    if not hasattr(base, "_live_stages"):
        raise ValueError("A joint walk needs a live mesh opening")
    start = perf_counter()
    deadline = start + seconds
    rng = Random(seed + 234)
    r, summary = route(
        base, seed=seed, toll=toll, seconds=max(87, min(153, 0.35 * seconds)), log=log
    )
    try:
        plan = Campaign(base, r)
    except (ValueError, nx.NetworkXNoPath) as exc:
        log("no campaign", str(exc))
        return r, summary
    options = plan.initial
    test, reason = plan.release(options)
    if not test:
        log("invalid road extraction", reason)
        return r, summary
    check, _initial = test
    log(
        "stages",
        plan.owner,
        plan.idle,
        [len(p) for p in options.values()],
        "anchors",
        {t: len(v) for t, v in plan.orders.items()},
        "verified",
        check.s.day,
        check.s.food,
        check.wm_gained,
        check.camp_food_gained,
        "difference",
        check.total_otm - base.total_otm,
    )
    active = options
    current_base = base
    bestpaths = options
    bank = plan.grid
    gain = value(bank.base, options)
    records = []
    for j in range(82):
        if j and perf_counter() > deadline - 5:
            break
        now = perf_counter()
        heat = (0.1, 2.3, 4.2, 0.74, 2.7, 1.1, 5.5)[j % 7]
        plan.window = (0, 0, 1, 0, 0, 3, 0)[j % 7]
        plan.reserve = (0, 6, 0, 3, 6, 0, 3)[j % 7]
        trial, meta = bank.optimize(
            active,
            rng.randrange(1000000000),
            iterations=22000 if j == 0 else 95000,
            heat=heat,
            policy=plan.policy,
        )
        meta.update(k=j, heat=heat)
        rank = value(bank.base, trial)
        if (meta["gain"] > 0.01 or j % 9 == 8) and rank > gain - 18:
            try:
                tested, reason = plan.release(trial, alternate=j % 11 == 7)
                if tested:
                    z, tails = tested
                    meta.update(
                        day=z.s.day,
                        camp=z.camp_food_gained,
                        otm=z.total_otm,
                        diff=len(z.s.occupied_tiles) - len(base.s.occupied_tiles),
                    )
                    r, detail = dispatch(z, r, tails, seed + j * 29, log, hard=True)
                    meta["live"] = detail
                    if detail.get("promoted"):
                        current_base = z
                        bestpaths = trial
                        gain = rank
                else:
                    meta["rejected"] = reason
            except ValueError as exc:
                meta["rejected"] = str(exc)
        if j % 6 == 5 or rank < gain - 21:
            active = bestpaths
        else:
            active = trial
        meta["seconds"] = round(perf_counter() - now, 3)
        records.append(meta)
        log("full walk", meta)
    summary.update(
        steps=records,
        score=r.pure_exp(),
        new_origin_day=current_base.s.day,
        seconds=round(perf_counter() - start, 3),
    )
    return r, summary
