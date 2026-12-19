"""Cross-day exchanges with all four walk fragments reconnected on the hex map.

The two flights are physical breaks. Before and after each break one crew
can change territory with the other crews. The master prices first claims,
while the live scheduling pass checks timing, bonus ownership and every
moving target. Session boundaries below are outputs of this same launch.
"""

from __future__ import annotations

from copy import copy
from itertools import pairwise
from random import Random
from time import perf_counter

import numpy as np

from solver.alternative.alternating import Grid
from solver.alternative.full_walk import bridge_cells, jobs, placements, supply_blocks
from solver.alternative.recombine import value
from solver.opening.junction import _execute
from solver.sweep.global_milp import macro_inventory
from solver.sweep.stitch import projected_cost
from solver.sweep.sweep_pricing import realized_trails


def take_stages(source, *boundaries):
    full = {t.team_id: [t.tile_id] for t in source.s.teams}
    for end in boundaries:
        if end.lines[: len(source.lines)] != source.lines:
            raise ValueError("This campaign did not generate the specified prefix")
        stage = realized_trails(source, end)
        if not stage:
            raise ValueError("A stage included a flight between fixed walk endpoints")
        for t, row in stage.items():
            if full[t][-1] != row[0] or row[-1] != end.s.team(t).tile_id:
                raise ValueError("Discontinuity in the captured walk")
            full[t].extend(row[1:])
        source = end
    return full


def income_limits(source, early, inland):
    """Gross spending possible from the shared purse at both camp deadlines.

    The last camp's award cannot pay for the approach to that same camp.
    This uses the current high-level food band. Replaying from source is
    still necessary to check intermediate balances and AP storage.
    """
    m = source.mm
    daily = int(m.d.level_row(source.s.level)["daily_food"])
    initial = source.camp_food_gained
    one = early.camp_food_gained - initial
    two = inland.camp_food_gained - initial
    stage1 = max(source.s.day, early.s.day)
    stage2 = max(stage1, m.s2_end)
    first = source.s.food + daily * (stage1 - source.s.day) + one
    last = source.s.food + daily * (stage2 - source.s.day) + two
    if one:
        first -= m.eng.camp_food(stage1)
    if two > one:
        last -= m.eng.camp_food(stage2)
    return max(1, first), max(1, last)


def editable_source(early, actors):
    """Preserve any early duty performed by a crew outside the two road paths.

    The third crew can now spend its remaining charges after the last badge.
    The two-path editor cannot replay that excursion. In that case anchor
    the shared map after all three workers have finished the early duties.
    """
    source = getattr(early, "_badge_frontier", early)
    if source is early:
        return early
    if early.lines[: len(source.lines)] != source.lines:
        raise ValueError("The badge frontier is outside this campaign")
    for line in early.lines[len(source.lines) :]:
        row = line.split()
        if (
            len(row) >= 2
            and row[0]
            in {"MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRAIN", "TRADE"}
            and int(row[1][1:]) not in actors
        ):
            return early
    return source


class Union:
    payout_slack = 0

    def __init__(self, base, result, *, flexible=False):
        self.base = base
        self.roads, self.inland, self.lead = base._live_stages
        self.plane = base._post_airlift
        self.early = self.roads.s
        self.source = editable_source(self.early, self.roads.actor)
        self.m = m = base.mm
        self.before = self.initial_segments = take_stages(
            self.source, self.early, self.inland
        )
        self.land = take_stages(self.source, self.early)
        self.after = take_stages(self.plane, base)
        self.trips = list(jobs(self.plane.lines[len(self.inland.lines) :]))
        self.earned = {v for _, v, _ in self.trips}
        self.owner = next(t for t, v, _ in self.trips if v in dict(m.wm_towers))
        self.standby = next(t for t in self.roads.actor if t != self.owner)
        self.extra = 1 + max(self.before)
        self.virtual = {self.owner: self.extra, self.standby: self.standby}
        self.before_order = {self.extra: self.owner, self.standby: self.standby}
        self.towers = set(dict(m.supply_towers))
        self.landing = bridge_cells(self.inland, self.trips)
        self.supply = (
            supply_blocks(m, jobs(base.lines[len(self.plane.lines) :])) | self.towers
        )
        self.ready = set(m.camps) | set(m.portals)
        self.access = None
        if flexible:
            from solver.alternative.flight_access import Access

            self.access = Access().compile(
                self.source, self.inland, self.trips, self.towers
            )
        else:
            self.ready.update(self.landing)
        self.natural = take_stages(self.plane, base, result)
        idle = self.standby
        if self.natural[idle][0] != self.before[idle][-1]:
            raise ValueError("A ground crew took an airborne assignment")
        self.working = dict(self.natural)
        self.working[idle] = self.before[idle][:-1] + self.natural[idle]
        self.working[self.extra] = self.before[self.owner]
        self.gaps = {}
        self.required = {}
        self.head = {}
        self.earlier = {}
        self.depots = {}
        self.charge_order = set()
        self.limits = {}
        self.load = {}
        self.speed = self.m.d.season["daily_action_recovery"]
        self.tied = set()
        for crew, p in self.working.items():
            self.depots[crew] = p[0]
            if crew in self.before_order:
                real = self.before_order[crew]
                a = len(self.land[real]) - 1
                b = len(self.before[real]) - 1
                checkpoints = [
                    j
                    for j, u in enumerate(p[: b + 1])
                    if j > 0 and (u in self.ready or j == b or j == a)
                ]
                self.earlier[crew] = sum(i <= a for i in checkpoints)
                self.head[crew] = len(checkpoints)
                self.gaps[crew] = a, b
                self.load[crew] = self.source.team_ap_avail(real) + self.speed * (
                    self.inland.s.day - self.source.s.day
                )
                self.limits[crew] = (
                    0 if crew == self.extra else self.room(self.plane, real)
                )
            else:
                a = len(self.after[crew]) - 1
                checkpoints = [
                    j
                    for j, u in enumerate(p[: a + 1])
                    if j > 0 and (u in self.supply or j == a)
                ]
                self.earlier[crew] = 0
                self.head[crew] = len(checkpoints)
                self.gaps[crew] = 0, a
                self.load[crew] = self.plane.team_ap_avail(crew) + self.speed * (
                    base.s.day - self.plane.s.day
                )
                self.limits[crew] = self.room(base, crew)
                self.charge_order.add(crew)
            self.required[crew] = [p[i] for i in checkpoints]
            if checkpoints:
                self.tied.add(crew)
        view = self.source.clone()
        view.s.occupied_tiles = set(view.s.occupied_tiles) | self.earned
        self.grid = Grid(view)
        self.grid.total = projected_cost(view, self.working) + result.s.food
        self.existing = {}
        self.delay = 0
        self.reservation = 96
        self.open_supply = False
        self.common = set(self.early.s.occupied_tiles) - self.source.s.occupied_tiles
        self.remaining_camps = set(m.camps) - self.early.s.occupied_tiles
        self.flights = {u for _, u, f in self.trips if f}
        self.budgets = income_limits(self.source, self.early, self.inland)
        self.float = 0

    def room(self, s, t):
        return s.team_ap_avail(t) + (s.eng.season_days - s.s.day) * self.speed

    def policy(self, paths, crews, tour, finish, rules, lock, ap):
        limit = []
        amounts = [0, 0]
        root = finish - len(crews)
        for v in self.earned:
            rules[self.grid.ix[v], 6] = 1
        for j, t in enumerate(crews):
            row = tour[t]
            if t in self.before_order:
                for q, (a, b) in zip(row, pairwise(paths[t])):
                    if self.m.portals.get(a) == b:
                        rules[q, 3] = 0
            loads = np.cumsum([0] + [ap[u] for u in row])
            costs = np.cumsum([0] + [rules[u, 3] for u in row])
            total = int(loads[-1])
            if t == self.extra:
                rules[finish + j, 0] = j + 1
                lock[finish + j] = 1
            if t in self.before_order:
                rules[finish - len(crews) + j, 6] = 1
                lastcamp = max(
                    (
                        i
                        for i, u in enumerate(self.required[t], 1)
                        if u in self.remaining_camps
                    ),
                    default=self.earlier[t],
                )
            last = 0
            for k, step in enumerate(placements(paths[t], self.required[t]), 1):
                q = row[step - 1]
                u = paths[t][step]
                last = int(loads[step])
                cap = 0
                if t in self.before_order:
                    real = self.before_order[t]
                    if rules.shape[1] >= 10 and k == self.earlier[t]:
                        rules[q, 7] |= 1
                        amounts[0] += int(costs[step])
                    if rules.shape[1] >= 10 and k == lastcamp:
                        rules[q, 7] |= 2
                        amounts[1] += int(costs[step])
                    if u in self.m.camps:
                        until = self.m.s1_end if k <= self.earlier[t] else self.m.s2_end
                        cap = self.source.team_ap_avail(real) + self.speed * (
                            until - self.source.s.day
                        )
                    if k == self.earlier[t]:
                        cap = self.source.team_ap_avail(real) + self.speed * (
                            self.early.s.day - self.source.s.day
                        )
                if k == self.head[t]:
                    cap = max(self.load[t], cap)
                    rules[q, 5] = 1 + max(self.limits[t], total - last)
                if cap:
                    cap = max(1, last, cap + self.delay)
                    spent = self.existing.setdefault((t, k), int(costs[step]))
                    if t in self.before_order:
                        rules[q, 4] = max(int(costs[step]), spent + self.reservation)
                rules[q, :3] = (j + 1, k, cap)
                if t in self.charge_order and u in self.supply:
                    lock[q] = 1
            limit.append(
                max(total, self.limits[t] + max(last, self.load[t] + self.delay))
            )
        if rules.shape[1] >= 10:
            for stage, cost in enumerate(amounts):
                rules[root, 8 + stage] = max(cost, self.budgets[stage] + self.float)
        return np.array(limit, np.int32)

    def divide(self, paths):
        pre = {}
        lead = {}
        post = {}
        tail = {}
        for t, p in paths.items():
            cut = [0, *placements(p, self.required[t])]
            a, b = cut[self.earlier[t]], cut[self.head[t]]
            if t in self.before_order:
                real = self.before_order[t]
                pre[real] = p[1 : a + 1]
                lead[real] = p[a + 1 : b + 1]
            else:
                post[t] = p[1 : b + 1]
            if t != self.extra:
                tail[t] = p[b:]
        return pre, lead, post, tail

    def airlift(self, paths, priority):
        """Restore both camp deadlines and all flights on the real calendar."""
        pre, approach, post, tail = self.divide(paths)
        z = self.source.clone()
        if any(pre.values()) and not _execute(z, pre, self.early.s.day + 2, priority):
            return None, "first deadline"
        if z.camp_food_gained + self.payout_slack < self.early.camp_food_gained:
            return None, "first payout"
        board = copy(self.roads)
        board.s = z
        heads = [approach[t] for t in board.actor]
        main = board.materialize(heads, {"first": self.lead})
        if main is None:
            return None, "inland"
        if main.camp_food_gained + self.payout_slack < self.inland.camp_food_gained:
            return None, "last payout"
        if self.access is not None:
            if not self.access.test(main.s.occupied_tiles):
                return None, "rerouted access"
        elif not self.landing <= main.s.occupied_tiles:
            return None, "mission access"
        moved = main.clone()
        for t, u, f in self.trips:
            if u in moved.s.occupied_tiles:
                return None, "preclaimed"
            if not (
                moved.scroll_and_resolve(t, u) if f else moved.move_and_resolve(t, u)
            ):
                return None, "flight" if f else "ground"
        if moved.wm_gained < self.base.wm_gained:
            return None, "merit"
        return (board, main, moved, post, tail), None

    def launch(self, paths, priority):
        start, reason = self.airlift(paths, priority)
        if start is None:
            return None, reason
        board, main, moved, post, tail = start
        board.s = moved
        board.actor = sorted(post)
        board.reserve_camps = False
        post_paths = [post[t] for t in board.actor]
        supply = board.materialize(post_paths, {"first": 0})
        if supply is None or not macro_inventory(supply)["sweep_eligible"]:
            return None, "late supply"
        if supply.supply_saved < self.base.supply_saved - 12:
            return None, "supply loss"
        if any(p[0] != supply.s.team(t).tile_id for t, p in tail.items()):
            return None, "sweep positions"
        supply._live_stages = (self.roads, main, self.lead)
        supply._post_airlift = moved
        return (supply, tail), None


def improve(base, result, seed, deadline, log):
    """Generate and validate complete combined timetables, from the current live prefix."""
    from solver.alternative.fourth_circuit import dispatch

    rng = Random(seed + 636)
    plan = Union(base, result)
    grid = plan.grid
    paths = plan.working
    seen = set()
    top = paths
    high = value(grid.base, top)
    initial = []
    for t in (0, 2):
        check, reason = plan.launch(paths, t)
        if check:
            z, _ = check
            delta = (
                z.s.food
                + (base.s.day - z.s.day) * base.d.level_row(z.s.level)["daily_food"]
                - base.s.food
            )
            initial.append((delta, t))
        else:
            log("start rejected", t, reason)
    if not initial:
        log("stage reconstruction rejected before trajectory search")
        return result, [{"launch": "no faithful reconstruction"}]
    credit, likely = max(initial)
    log(
        "joined",
        plan.source.s.day,
        plan.early.s.day,
        plan.inland.s.day,
        plan.plane.s.day,
        base.s.day,
        len(plan.earned),
        [len(r) for r in paths.values()],
        credit,
        likely,
        plan.budgets,
    )
    records = []
    for k in range(104):
        now = perf_counter()
        if now > deadline - 5:
            break
        if k % 6 == 0:
            paths = top
        plan.delay = (0, 0, 2, 0, 4, 0)[k % 6]
        plan.reservation = (0, 46, 120, 36, 92, 300)[k % 6]
        plan.float = (0, 0, 8, 0, 0, 32)[k % 6]
        heat = (0.15, 1.9, 4.2, 0.5, 3.1, 5.7)[k % 6]
        try:
            timed_order = {t: paths[t] for t in (*plan.before_order, *paths)}
            trial, meta = grid.optimize(
                timed_order,
                rng.randrange(1 << 29),
                iterations=14500 if not k else 73000,
                heat=heat,
                policy=plan.policy,
            )
        except ValueError as exc:
            if paths is top:
                log("combined path constraint", str(exc))
                break
            paths = top
            continue
        score = value(grid.base, trial)
        margin = score - high
        meta.update(round=k, margin=round(margin, 3), heat=heat)
        if margin >= -20 and (margin > 0.01 or meta["gain"] > 0.01 or k % 8 == 7):
            try:
                pre, heads, post, tail = plan.divide(trial)
                key = tuple(
                    tuple(row)
                    for lane in (pre, heads, post, tail)
                    for row in lane.values()
                )
                if key not in seen:
                    seen.add(key)
                    for primary in (likely, 2 - likely):
                        supply, why = plan.launch(trial, primary)
                        if not supply:
                            meta["rejected"] = why
                            continue
                        z, tails = supply
                        meta.update(
                            actual=z.s.day,
                            paid=z.total_otm,
                            merit=z.wm_gained,
                            saved=z.supply_saved,
                            camp=z.camp_food_gained,
                        )
                        result, detail = dispatch(
                            z, result, tails, seed + 123 * k, log, hard=True
                        )
                        meta["replay"] = detail
                        if detail.get("promoted"):
                            high = score
                            top = trial
                            likely = primary
                        break
            except (ValueError, IndexError) as exc:
                meta["rejected"] = str(exc)
        meta["seconds"] = round(perf_counter() - now, 3)
        paths = trial if score >= high - 22 else top
        records.append(meta)
        log("combined try", k, meta)
    return result, records
