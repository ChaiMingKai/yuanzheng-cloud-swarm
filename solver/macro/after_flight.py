"""Let the two airlift crews activate supply savings after the main prizes.

This changes the order of whole districts. Reach the inland merit tower
without first traversing the supply district. Then send the crews that have
just landed through new ground towards the unoccupied supply towers.
"""

from __future__ import annotations

from copy import copy
from itertools import permutations
from random import Random
from time import perf_counter

import numpy as np

from solver.macro import mesh_kernel as kernel
from solver.macro.fringe_roads import FringeRoads
from solver.macro.mesh import Roads, draw, search
from solver.macro.road_network import merchant_debt
from solver.macro.spatial_islands import disconnected_food
from solver.macro.throughways import cover_prices
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


class SupplyFront(Roads):
    def __init__(self, prior, live, actors):
        # Share read-only topology. Every resource field is rebuilt from
        # this live boundary, even when two offers finish on the same day.
        self.__dict__ = vars(copy(prior)).copy()
        self.s = live
        self.reserve_camps = False
        self.actor = list(actors)
        self.pos = np.array([self.ix[live.s.team(t).tile_id] for t in actors], np.int64)
        self.ap = np.array([live.team_ap_avail(t) for t in actors], np.int64)
        self.world = prior.world.copy()
        self.world[:2] = live.s.day, live.s.food
        self.world[6:8] = self.ap
        self.old = np.array([v in live.s.occupied_tiles for v in self.ids], np.uint8)
        self.prices = prior.prices.copy()
        self.prices[:, 2:] = 0
        self.spare = next(t.tile_id for t in live.s.teams if t.team_id not in actors)
        self.left = set(dict(self.m.supply_towers)) - live.s.occupied_tiles
        self.shops = set(self.m.merchants) - live.s.occupied_tiles
        self.deferred = frozenset()
        self.held = set()
        self.credit = self.shopdebt.copy()
        self.credit[self.old != 0] = 0

    def jobs(self):
        """Choose the owner of each tower and nearby desirable waypoints."""
        m = self.m
        loc = [self.ids[k] for k in self.pos]
        bids = []
        for p in permutations(sorted(self.left)):
            for cut in range(len(p) + 1):
                orders = (p[:cut], p[cut:])
                price = 0
                for t, row in enumerate(orders):
                    u = loc[t]
                    for v in row:
                        price += m.bfs_dist(u).get(v, 1000)
                        u = v
                bids.append((price, orders))
        seen = set()
        for price, order in sorted(bids):
            if price > min(bids)[0] + 16:
                break
            if order not in seen:
                seen.add(order)
                yield order
            near = []
            for t, row in enumerate(order):
                if not row:
                    continue
                a, b = loc[t], row[0]
                da = m.bfs_dist(a)
                db = m.bfs_dist(b)
                corridor = sorted(
                    (da[u] + db[u] - da[b], u) for u in self.shops if u in da
                )
                for delta, u in corridor[:7]:
                    if delta > 9:
                        continue
                    near.append((t, u))
                    jobs = list(order)
                    jobs[t] = (u, *row)
                    if tuple(jobs) not in seen:
                        seen.add(tuple(jobs))
                        yield tuple(jobs)
            for (t, u), (r, v) in permutations(near, 2):
                if t != r:
                    continue
                a, b = loc[t], order[t][0]
                d = m.bfs_dist(a)
                if d[u] + m.bfs_dist(u)[v] + m.bfs_dist(v)[b] - d[b] > 8:
                    continue
                jobs = list(order)
                jobs[t] = (u, v, *jobs[t])
                if tuple(jobs) not in seen:
                    seen.add(tuple(jobs))
                    yield tuple(jobs)

    def offer(self, order, rates, offset):
        ok, steps, count, end = self.construct(order, rates, offset)
        if not ok or not all(end[self.ix[v]] for v in self.left):
            return
        bids = []
        for first in (0, 1):
            clock = kernel.calendar(
                self.nb,
                self.port,
                self.land,
                self.old,
                self.pos,
                steps,
                count,
                self.world,
                self.food,
                self.prices,
                first,
                self.m.s2_end,
            )
            if clock[0]:
                bids.append((*clock[1:], first))
        if not bids:
            return
        charge, paid, _, saved, day, first = min(bids)
        if saved <= 0 or day > self.m.s3_end + 8:
            return
        roots = np.array(
            [steps[j, i - 1] if i else self.pos[j] for j, i in enumerate(count)]
            + [self.ix[self.spare]],
            np.int64,
        )
        future, pieces = kernel.sections(self.nb, end, self.gain, roots, self.walk)
        sparse = kernel.edge_debt(self.nb, self.land, end, self.prices, self.fee)
        debt = float(np.sum(self.credit * (1 - end)))
        # When the outer path finishes at a merchant there are only two
        # productive crews left. Long waits on one crew lose stored actions.
        delay = max(0, day - self.s.s.day - 3) * 3.0 + max(0, day - 41) * 6.0
        cost = charge + 0.58 * debt + 1.12 * future + 0.7 * sparse + delay
        paths = tuple(
            tuple(self.ids[i] for i in row[:n]) for row, n in zip(steps, count)
        )
        details = {
            "day": day,
            "first": first,
            "saved": saved,
            "paid": paid,
            "orders": order,
            "remaining": round(future, 3),
            "markets": round(debt, 3),
            "pieces": pieces,
            "score_proxy": round(cost, 3),
        }
        return cost, paths, details


def planning(
    model,
    source,
    seed,
    attempts=250,
    *,
    catalog=False,
    log=None,
    coast=None,
    reach=False,
    deadline=float("inf"),
    pricing=None,
):
    base = source
    m = base.mm
    active = base._live_stages[0]
    owner = active.actor[active.other]
    actors = [owner, active.merit.active]
    if coast is not None:
        from solver.macro.shoreline import complete

        branch = complete(model, base, coast)
        if not branch:
            return
        base, actors, summary = branch
        log("coast transfer", summary)
    rng = Random(seed)
    if reach:
        from solver.macro.charged_reach import ReachableSupply

        plan = ReachableSupply(model, base, actors, rng)
    elif catalog:
        from solver.macro.supply_chain import Outlets

        plan = Outlets(model, base, actors)
        plan.catalog(rng, log)
    else:
        plan = SupplyFront(model, base, actors)
    orders = list(plan.jobs())
    if not orders:
        return
    offers = {}
    for i in range(attempts):
        if perf_counter() >= deadline:
            break
        rates = list(draw(rng))
        rates[2] = rng.uniform(0.5, 5.2)
        rates[3] = rng.uniform(1.4, 17)
        rates[5] = rng.uniform(-0.8, 1.0)
        rates[7] = rng.uniform(0.1, 2.1)
        rates[8] = rng.uniform(-0.2, 2.0)
        task = orders[i % len(orders)] if i % 5 else orders[0]
        result = plan.offer(task, rates, rng.randrange(len(plan.ids)))
        if result:
            cost, paths, details = result
            offers[paths] = cost, details
    if reach:
        log(
            "reached",
            plan.offers,
            plan.crossed,
            plan.peak,
            plan.best_on_roads,
            len(offers),
        )
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    for paths, (_, details) in sorted(offers.items(), key=lambda p: p[1][0])[:8]:
        if perf_counter() >= deadline:
            break
        z = plan.materialize(paths, details)
        if z is None or not macro_inventory(z)["sweep_eligible"]:
            continue
        if model.deferred - set(z.s.occupied_tiles):
            continue
        z._live_stages = base._live_stages
        z._post_airlift = source
        prices = portfolio_estimate(z, ledger)
        due = pricing.evaluate(z, deadline=deadline).remaining if pricing else 0.95 * merchant_debt(z)
        value = prices - m.marginal_ev_cutoff * (
            due
            + 0.67 * disconnected_food(z)
            + max(0, z.s.day - 41) * 7
            + max(0, z.s.day - base.s.day - 3) * 2
        )
        desc = details | {
            "actual_day": z.s.day,
            "access_due": round(due, 3),
            "actual_supply": z.supply_saved,
            "total_otm": z.total_otm,
            "camp": z.camp_food_gained,
            "active": actors,
            "slots": [z.team_ap_avail(t) for t in actors],
            "count": len(offers),
            "rank": round(value, 3),
        }
        if coast is not None:
            desc["coast"] = summary
        yield value, z, desc


def solve(m, parts, seed, iterations, log):
    if "joint" in parts:
        from solver.opening.rendezvous import departures

        if "district" in parts:
            from solver.opening.forecourt import departures
        elif "lines" in parts:
            from solver.opening.paired_lines import departures
        elif "price" in parts:
            from solver.opening.crossing_prices import departures
        elif "third" in parts:
            from solver.opening.three_ways import departures
        elif "clock" in parts:
            from solver.opening.time_network import departures
        elif "shoreparty" in parts:
            from solver.opening.island_exchange import departures
        elif "lattice" in parts:
            from solver.opening.birth_lattice import departures
        elif "deck" in parts:
            from solver.opening.shuttle import departures
        elif "trees" in parts:
            from solver.opening.two_trees import departures

        state = next(departures(m, parts, seed, log), None)
        if not state:
            return
        _, early, detail = state
    else:
        from solver.opening.passage import choose_passage

        state = choose_passage(m, "camps-trade", log)
        if not state:
            return
        badge, detail, _, (early, _) = state
        early._badge_frontier = badge
    yield from continue_from(m, early, detail, parts, seed, iterations, log)


def continue_from(m, early, detail, parts, seed, iterations, log, *,
                  deadline=float("inf"), pricing=None):
    bounded = deadline != float("inf")
    fast = deadline - perf_counter() < 40
    pair = "paired" in parts
    model = FringeRoads(early, seed, regions=True, reserve_camps=True, split=pair)
    if "cape" in parts:
        model.outer_exit = detail["exit"]
    if not model.prepare(parts, seed, log, deadline=deadline, rounds=2 if fast else 5):
        return
    far = model.merit.tours[0][-1]
    towers = sorted(dict(m.supply_towers), key=lambda u: m.bfs_dist(far).get(u, 1000))
    model.deferred = frozenset(
        ()
        if "none" in parts
        else towers
        if "both" in parts
        else towers[-1:]
        if "near" in parts
        else towers[:1]
    )
    log("supplies after airlift", sorted(model.deferred))
    offers = []
    if "layout" in parts:
        from solver.macro.co_design import expeditions

        # Cold compilation of the supply kernel is part of the first trial.
        # Reserve it even if a long peninsula solve consumed its full limit.
        reserve = 0 if not bounded else min(14, max(10, (deadline - perf_counter()) * 0.28))
        source = expeditions(model, seed, iterations, log, parts,
                             deadline=deadline - reserve, pricing=pricing, brief=fast)
    else:
        source = search(
            early,
            seed,
            log,
            iterations=iterations,
            regions=True,
            split=pair,
            model=model,
        )
    for i, (base, meta) in enumerate(source):
        if i >= (3 if fast else 9) or perf_counter() >= deadline:
            break
        if not model.deferred:
            yield base, meta | {"opening": detail, "delayed": None, "lift": base.s.day}
            return
        coast = None
        if "strand" in parts:
            coast = tuple(meta["orders"][model.wing])
            if coast not in model.plans:
                continue
        offers.extend(
            (price, z, meta | {"opening": detail, "delayed": step, "lift": base.s.day})
            for price, z, step in planning(
                model,
                base,
                seed + 117 * i,
                attempts=60 if fast else 430 if "stock" in parts else 250,
                deadline=deadline,
                pricing=pricing,
                catalog="stock" in parts,
                reach="through" in parts,
                log=log,
                coast=coast,
            )
        )
        if offers:
            best = max(offers, key=lambda row: row[0])
            log("reassignment", i, len(offers), best[2]["delayed"])
    if bounded:
        # Keep different merit approaches, even if their supply forecasts tie.
        seen = set()
        for _, z, meta in sorted(offers, key=lambda p: -p[0]):
            key = (frozenset(z._post_airlift.s.occupied_tiles),
                   tuple(t.tile_id for t in z.s.teams))
            if key not in seen:
                seen.add(key)
                yield z, meta
            if len(seen) == 6:
                break
        return
    if ("network" in parts or "layout" in parts) and offers:
        from solver.macro.entry_cost import choose

        if "pool" in parts:
            yield from choose(offers, log, quick=96, finalists=32)
        else:
            yield from choose(offers, log)
        return
    top = []
    for price, z, meta in sorted(offers, key=lambda p: -p[0])[:14]:
        fee, _ = cover_prices(m, z.s.occupied_tiles, [t.tile_id for t in z.s.teams])
        top.append((price - 0.19 * fee, z, meta | {"exit_fee": round(fee, 3)}))
    if top:
        _, z, meta = max(top, key=lambda p: p[0])
        yield z, meta
