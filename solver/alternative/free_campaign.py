"""Reassign walks between camp deadlines and the end of the season.

The only physical discontinuities are the merit missions. The two supply
towers are ordinary optional visits with path-dependent credits, so they
can change crew, order and day. A calendar is reconstructed from the
discount event for every proposed combination before accepting it.
"""

from __future__ import annotations

from random import Random
from time import perf_counter

from solver.alternative.floating_supply import ration, reopen_supply, repair
from solver.alternative.full_walk import placements
from solver.alternative.recombine import value
from solver.alternative.road_union import Union
from solver.alternative.terminal_exchange import exchange, rank
from solver.sweep.stitch import projected_cost
from solver.sweep.sweep_pricing import realized_trails


class Campaign(Union):
    def __init__(self, base, result, *, flexible=False):
        super().__init__(base, result, flexible=flexible)
        if flexible:
            self.payout_slack = max(0, self.m.eng.camp_food(self.m.s1_end)
                                    - self.m.eng.camp_food(self.m.s2_end))
        self.charge_order.clear()
        for crew in self.natural:
            if crew in self.before_order:
                continue
            self.head[crew] = 0
            self.required[crew] = []
            self.load[crew] = 0
            self.limits[crew] = self.room(self.plane, crew)
        self.grid.total -= result.supply_saved - self.plane.supply_saved

    def policy(self, paths, crews, tour, finish, rules, lock, ap):
        limits = super().policy(paths, crews, tour, finish, rules, lock, ap)
        # Before the merit missions there is no budget entry for the
        # saving, so keep towers on a post-flight leg. No owner is fixed.
        for u in self.towers:
            rules[self.grid.ix[u], 6] = 1
        return limits

    def price(self, walks):
        board = self.grid.base
        timed = {t: walks[t] for t in (*self.before_order, *walks)}
        credit, _ = ration(self.m, board.s.occupied_tiles, timed)
        return value(board, timed) + credit

    def restore(self, paths, priority):
        launch, reason = self.airlift(paths, priority)
        if not launch:
            return None, reason
        _, _, moved, post, tail = launch
        if any(post.values()):
            return None, "unexpected supply boundary"
        if any(p[0] != moved.s.team(t).tile_id for t, p in tail.items()):
            return None, "departure mismatch"
        if moved.supply_saved != self.plane.supply_saved:
            return None, "early supply"
        return (moved, tail), None

    def align(self, paths, moved, result):
        """Keep the ordered camp legs and replace every suffix by its live replay."""
        tail = realized_trails(moved, result)
        if not tail:
            return None
        idle = self.standby
        cut = max(placements(paths[idle], self.required[idle]), default=0)
        if paths[idle][cut] != tail[idle][0]:
            return None
        return {**tail, idle: paths[idle][:cut] + tail[idle], self.extra: paths[self.extra]}

    def focus(self, paths, rng):
        """Penalize a connected cluster of marginal losses before the airlift."""
        from solver.alternative.recombine import hot_spots

        m = self.m
        avoid = self.ready | self.earned | self.towers
        hot = hot_spots(self.grid.base, paths)
        paved = set()
        for t in self.before_order:
            end = max(placements(paths[t], self.required[t]), default=0)
            paved.update(paths[t][1:end + 1])
        targets = sorted((hot.keys() & paved) - avoid, key=lambda u: (-hot[u], u))
        if not targets:
            return set(), {}
        d = m.bfs_dist(rng.choice(targets[:12]))
        adjust = {}
        for u, dist in d.items():
            if dist > 8 or u in avoid:
                continue
            loss = m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff
            if loss > 0:
                adjust[u, False] = -min(loss, 6.0)
            elif u not in paved:
                adjust[u, False] = rng.uniform(0, 0.7)
            adjust[u, True] = -2.5
        return set(targets), adjust


def improve(plan, result, seed, deadline, log):
    from solver.alternative.strips import campaign_cut

    rng = Random(2570 + seed)
    working = peak = plan.working
    high = plan.price(peak)
    crew = sorted(plan.before_order.values())
    starts = []
    for t in crew:
        restored, reason = plan.restore(peak, t)
        if restored is None:
            log("baseline rejected", t, reason)
            continue
        z, _ = restored
        money = (
            z.s.food
            + (plan.plane.s.day - z.s.day) * z.d.level_row(z.s.level)["daily_food"]
        )
        starts.append((money - plan.plane.s.food, t))
    if not starts:
        return result, [{"error": "unable to reproduce live calendar"}]
    cash, first = max(starts)
    log(
        "fluid",
        plan.source.s.day,
        plan.early.s.day,
        plan.inland.s.day,
        plan.plane.s.day,
        plan.budgets,
        [len(r) for r in working.values()],
        cash,
        first,
    )
    records = []
    tried = set()
    for k in range(450):
        began = perf_counter()
        if began >= deadline - 7:
            break
        i = k % 9
        if i in (0, 5):
            working = peak
        plan.delay = (0, 0, 2, 1, 0, 0, 2, 1, 0)[i]
        plan.reservation = (0, 40, 106, 30, 0, 50, 180, 120, 24)[i]
        plan.float = (0, 0, 12, 6, 0, 0, 38, 12, 0)[i]
        heat = (0.25, 2.1, 5.1, 3.8, 0.6, 1.7, 5.5, 4.2, 1.0)[i]
        pool = (0, 0.06, 0.0, 0.095, 0, 0.02, 0.16, 0.0, 0.076)[i]
        offset = {}
        focus = set()
        if i in (3, 7):
            focus, offset = plan.focus(working, rng)
        elif i in (2, 6):
            # Move the price perturbation between the handover corridors.
            anchor = rng.choice(sorted(plan.landing | plan.towers | set(plan.m.camps)))
            for u, d in plan.m.bfs_dist(anchor).items():
                if d <= 13:
                    offset[u, False] = rng.uniform(-4.5, 4.5)
        ordered = {t: working[t] for t in (*plan.before_order, *working)}
        cut = None
        if focus:
            ordered, cut = campaign_cut(
                plan, ordered, rng, focus, stop=min(deadline - 6, began + 1.4)
            )
        try:
            trial, meta = plan.grid.optimize(
                ordered,
                rng.randrange(1 << 29),
                iterations=27900 if k == 0 else 84700,
                heat=heat,
                policy=plan.policy,
                reuse=pool,
                reserve=0 if i in (0, 4, 8) else -(44 + 37 * i),
                vouchers=True,
                access=plan.access,
                adjust=offset,
            )
        except ValueError as err:
            log("fluid constraint", k, str(err))
            if working is peak and i == 0:
                break
            working = peak
            continue
        current = plan.price(trial)
        delta = current - high
        meta.update(k=k, margin=round(delta, 3), heat=heat)
        if focus:
            meta["camp_cut"] = cut
        if delta > 0.001 or (delta > -6 and (i in (0, 4, 8) or meta["gain"] > 0.01)):
            try:
                key = tuple(tuple(trial[t]) for t in sorted(trial))
                if key not in tried:
                    tried.add(key)
                    for t in [first, *(a for a in crew if a != first)]:
                        rec, why = plan.restore(trial, t)
                        if rec is None:
                            meta["rejected"] = why
                            continue
                        z, paths = rec
                        meta.pop("rejected", None)
                        # The path objective assumes the original camp dates.
                        # Price the actual calendar before updating the search leader.
                        rebate = z.camp_food_gained - plan.inland.camp_food_gained
                        net = current + rebate
                        meta.update(payout_delta=rebate, adjusted_margin=round(net-high, 3))
                        if perf_counter() + 2 >= deadline:
                            break
                        checked, detail = repair(z, paths, seed + 3109 * k,
                                                 seconds=min(3.8, deadline-perf_counter()))
                        meta.update(
                            landed=z.s.day,
                            camp=z.camp_food_gained,
                            paid=z.total_otm,
                            timetable=detail,
                        )
                        if checked is None:
                            break
                        if rank(checked) > rank(result):
                            checked._repair_base = z
                            result = checked
                            meta["accepted"] = True
                            if hasattr(log, "offer"):
                                log.offer(result, "whole season supply")
                            aligned = plan.align(trial, z, checked)
                            if aligned:
                                # Repair may have sold several visits to pay
                                # for this proposal. Carry the replayed balance
                                # and road geometry into the next grid round.
                                peak = trial = aligned
                                high = plan.price(peak) + rebate
                                credit = checked.supply_saved - z.supply_saved
                                plan.grid.total = (
                                    projected_cost(plan.grid.base, peak) + checked.s.food - credit
                                )
                                first = t
                        break
            except (ValueError, IndexError) as err:
                meta["rejected"] = str(err)
        working = trial if current >= high - 24 and meta["slack"] >= 0 else peak
        meta["seconds"] = round(perf_counter() - began, 3)
        records.append(meta)
        if k % 8 == 0 or delta > 0.01 or "timetable" in meta:
            log("fluid pass", k, meta)
    return result, records


def sweep(base, *, seed, toll, seconds, log, flexible=False, initial=None):
    from solver.alternative.alternating import sweep as weave

    start = perf_counter()
    deadline = start + seconds
    # A terminal pass may require several CP solves and full calendar replays.
    # Keep at least two fifths of a long campaign for the joint road search.
    use_strips = seconds >= 300
    reserve = min(32, seconds * 0.05) if use_strips else min(12, seconds * 0.15)
    weave_cap = min(320, seconds * (0.30 if use_strips else 0.54))
    fluid_end = deadline - reserve - (seconds * 0.23 if use_strips else 0)
    if initial is not None and seconds < 360:
        result, report = initial, {}
    elif seconds < 210:
        from solver.alternative.campaign_tournament import screen
        result, report = screen(base, seed, toll, deadline - reserve, log)
    else:
        result, report = weave(
            base, seed=seed, toll=toll, seconds=weave_cap, log=log
        )
        if initial is not None and rank(initial) > rank(result):
            result = initial
    if (
        perf_counter() + 10 < fluid_end
        and hasattr(base, "_live_stages")
        and hasattr(base, "_post_airlift")
        and realized_trails(base, result)
    ):
        plan = Campaign(base, result, flexible=flexible)
        if plan.access is not None:
            log(
                "road choices",
                len(plan.landing),
                len(plan.access.variables),
                len(plan.access.gates),
                plan.access.distances,
            )
        result, records = improve(plan, result, seed, fluid_end, log)
        report.update(
            fluid=records,
            score=result.pure_exp(),
            seconds=round(perf_counter() - start, 3),
        )
    reopen_supply(base, result)
    strip_left = (deadline - reserve) - perf_counter()
    if use_strips and strip_left > 25:
        from solver.alternative.strips import optimize as strip_optimize

        repair_anchor = getattr(result, "_repair_base", base)
        if result.lines[: len(repair_anchor.lines)] == repair_anchor.lines:
            stripped, strip_records = strip_optimize(
                repair_anchor, result, perf_counter(), strip_left, seed, log
            )
            report["strips"] = len(strip_records)
            report["strip_replays"] = sum("play" in row for row in strip_records)
            report["strip_promotions"] = sum(
                bool(row.get("play", {}).get("promoted")) for row in strip_records
            )
            if rank(stripped) > rank(result):
                stripped._repair_base = repair_anchor
                result = stripped
                if hasattr(log, "offer"):
                    log.offer(result, "strip rethread")
    result, edits = exchange(base, result, deadline=deadline, log=log)
    report.update(terminal=edits, score=result.pure_exp(), seconds=round(perf_counter()-start, 3))
    return result, report


def reroute(base, *, seed, toll, seconds, log):
    return sweep(base, seed=seed, toll=toll, seconds=seconds, log=log, flexible=True)
