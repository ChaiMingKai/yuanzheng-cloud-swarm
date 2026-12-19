"""Split remote camp exits and trade stops across three active crews.

Form assignments in an in-process Bagua state. A carrier may spend some
of its merit counts immediately if the detour shortens the combined trip.
The remaining count is handed to the two-carrier harvest planner.
"""

from __future__ import annotations

from solver.macro.deferred_rewards import retime
from solver.macro.road_network import merchant_debt
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def assignments(sim, jobs, plan):
    """Price an early island exit, a second exit, or a complete change of crews."""
    m = sim.mm
    component = m.mg.component_of
    remaining = set(m.merchants) - sim.s.occupied_tiles
    if plan == "wait":
        yield jobs, None
        return
    for team in sim.s.teams:
        carrier = team.team_id
        zone = component[team.tile_id]
        if not sim.team_has_wm(carrier) or zone == m.start_comp or carrier in jobs:
            continue
        local = sorted(u for u in remaining if component[u] == zone)
        if not local:
            continue

        def distance(u, v):
            return m.bfs_dist(u).get(v, len(m.G))

        def route(start, stops):
            pos = start
            order = []
            pending = set(stops)
            while pending:
                pos = min(
                    pending, key=lambda node, here=pos: (distance(here, node), node)
                )
                pending.remove(pos)
                order.append(pos)
            return order

        for runner, seq in jobs.items():
            start = sim.s.team(runner).tile_id
            if component[start] != zone:
                continue
            homes = [u for u in seq if component[u] == zone]
            away = [u for u in seq if component[u] != zone]
            if not homes or not away:
                continue
            if plan == "courier":
                for p in (route(team.tile_id, local), route(team.tile_id, local)[::-1]):
                    yield {**jobs, carrier: p}, carrier
                for u in local:
                    yield {**jobs, carrier: [u]}, carrier
            if plan == "split":
                # Split jobs on the island. The crew leaving last can also
                # pick up the first stops after the fixed-portal crossing.
                close = min(homes, key=lambda u: distance(start, u))
                rest = [u for u in homes if u != close]
                for count in (0, 1, len(away)):
                    first = route(team.tile_id, rest + local)
                    for p in (first, rest + route(team.tile_id, local), rest):
                        yield (
                            {
                                **jobs,
                                carrier: p + away[:count],
                                runner: [close] + away[count:],
                            },
                            carrier,
                        )
            if plan == "shore":
                for u in local:
                    other = [v for v in local if u != v]
                    yield {**jobs, carrier: [u], runner: homes + other + away}, carrier


def shore_macros(sim, plan, log=None, keep=24):
    """Stage the search to spend simulation time on distinct island designs."""
    m = sim.mm
    ledger = {
        "weekly_exp": len(
            {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
        )
        * m.eng.weekly_plan.total
    }

    def measure(b):
        return portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * merchant_debt(b)

    orders = list(retime(sim, keep=keep))
    if not orders:
        return

    def build(jobs, prices):
        rush, delay, toll, fee, speed = prices
        return pave_districts(
            sim,
            jobs,
            pace=1.0,
            toll=8.0,
            interior=0.0,
            priority=0.0,
            rush=rush,
            mid_rush=speed,
            merchants=0.14,
            foreign=(delay, toll, fee),
        )

    footprints = set()

    def attempt(jobs, prices, who):
        b = build(jobs, prices)
        if b is None:
            return
        signature = (
            frozenset(b.s.occupied_tiles),
            b.total_otm,
            b.wm_gained,
            b.supply_saved,
            b.camp_food_gained,
            tuple((t.tile_id, b.team_wm_remaining(t.team_id)) for t in b.s.teams),
        )
        if signature in footprints:
            return
        footprints.add(signature)
        return measure(b), b, {"orders": jobs, "params": prices, "carrier": who}

    params = [
        (7.0, 1.0, 7.0, 0.84, 0.0),
        (2.0, 0.6, 13.0, 0.5, 0.0),
        (0.7, 0.4, 16.0, 0.2, 0.0),
    ]
    if plan == "wait":
        params.extend(
            [
                (6.0, 0.4, 18.0, 0.8, 0.0),
                (0.4, 0.4, 9.0, 0.9, 0.0),
                (1.0, 1.0, 8.0, 1.8, 0.0),
                (8.0, 2.0, 21.0, 1.0, 0.0),
                (2.0, 2.0, 6.0, 0.12, 0.0),
            ]
        )

    def status(title, itr, row):
        if log:
            v, b, details = row
            log(
                title,
                itr,
                round(v, 2),
                b.s.day,
                b.total_otm,
                b.camp_food_gained,
                b.wm_gained,
                [t.tile_id for t in b.s.teams],
                details["params"],
                details["orders"].get(details["carrier"]),
            )

    attempts = []
    first, info = orders[0]
    for j, (jobs, carrier) in enumerate(assignments(sim, first, plan)):
        for k, prices in enumerate(params):
            res = attempt(jobs, prices, carrier)
            if res:
                status("departure", (j, k), res)
                attempts.append((*res, j, k))
    if not attempts:
        return
    ranking = sorted(attempts, key=lambda x: -x[0])
    options = []
    initial = set()
    for v, b, details, j, k in ranking:
        sig = (
            tuple(details["orders"].get(details["carrier"], [])),
            tuple(t.tile_id for t in b.s.teams),
            b.camp_food_gained,
            b.total_otm,
        )
        if sig in initial:
            continue
        initial.add(sig)
        options.append((j, k))
        if len(options) >= 3:
            break
    pool = [row[:3] for row in attempts]
    for i, (base, info) in enumerate(orders[1:], 1):
        variants = list(assignments(sim, base, plan))
        for j, k in options:
            if j >= len(variants):
                continue
            jobs, carrier = variants[j]
            res = attempt(jobs, params[k], carrier)
            if res:
                if res[0] > max(r[0] for r in pool):
                    status("camp shift", i, res)
                pool.append(res)
    finalists = []
    for i, (_, b, details) in enumerate(sorted(pool, key=lambda x: -x[0])[:12]):
        if (
            execute_live_coupled_wm_harvest(b, allow_l5_bridge=True)
            and macro_inventory(b)["sweep_eligible"]
        ):
            row = measure(b), b, details
            status("harvest", i, row)
            finalists.append(row)
    for _, b, details in sorted(finalists, key=lambda x: -x[0]):
        yield b, details
