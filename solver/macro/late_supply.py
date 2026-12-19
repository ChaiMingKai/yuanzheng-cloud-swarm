"""Trade a cluster of early boosts for extra actions before the second deadline.

Remove supply stations and merit-tower parking from the camp order. Reassign
them in all permutations to the two return routes. Preserve the access paths
needed for a later two-carrier tour without fixing the identity of its starter.
"""

from __future__ import annotations

from itertools import pairwise, permutations
from math import inf

from solver.macro.deferred_rewards import retime
from solver.macro.road_network import merchant_debt
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def switch_orders(s, jobs, mode):
    """Detach a pair of supply jobs and the subsequent launch from a camp tour."""
    m = s.mm
    camps = set(m.camps)
    posts = set(dict(m.supply_towers)) - s.s.occupied_tiles
    parked = set(dict(m.wm_towers)) - s.s.occupied_tiles
    if len(parked) != 1 or not 1 <= len(posts) <= 3 or len(jobs) != 2:
        return
    (tower,) = parked
    a = next((t for t in jobs if tower in jobs[t]), None)
    if a is None:
        return
    b = next(t for t in jobs if t != a)
    early = next((u for u in jobs[a] if u in posts), None)
    if not early:
        return
    main, side = ([u for u in jobs[t] if u not in posts | parked] for t in (a, b))
    if not main or not side:
        return
    late = max((i for i, u in enumerate(main) if u in camps), default=-1)
    if late < 0:
        return
    # Reversing the order of the last camps can finish near the tower
    # instead of stranding the paver at an outer boundary.
    links = range(max(1, late - 4), late + 1)
    origins = {t: s.s.team(t).tile_id for t in (a, b)}

    def dist(u, v):
        if u in posts and m.supply_best_chains.get(u):
            u = m.supply_best_chains[u][-1]
        return m.bfs_dist(u, True).get(v, inf)

    def cost(t, p):
        return sum(dist(u, v) for u, v in pairwise([origins[t], *p]))

    trials = {}
    for i in links:
        path = main[:i] + main[i : late + 1][::-1] + main[late + 1 :]
        for perm in permutations(sorted(posts)):
            for k in range(len(perm) + 1):
                tail, arm = list(perm[:k]), list(perm[k:])
                if mode == "relay" and early not in arm:
                    continue
                if mode == "return" and arm:
                    continue
                for owner in (a, b):
                    if (
                        mode == "relay"
                        and owner != b
                        or mode == "return"
                        and owner != a
                    ):
                        continue
                    # Allow the second approach to take the entire reward circuit
                    # if doing so releases the original crew next to rich cells.
                    for pos in {len(path), late + 1} if owner == b else {len(path)}:
                        p = path[:pos] + tail + ([tower] if owner == a else [])
                        branch = (
                            side + path[pos:] + arm + ([tower] if owner == b else [])
                        )
                        if mode == "parallel" and (not arm or not tail or owner != a):
                            continue
                        lengths = cost(a, p), cost(b, branch)
                        before = cost(a, path[: late + 1])
                        score = before * 1.5 + sum(lengths) + 0.25 * max(lengths)
                        trials[tuple(p), tuple(branch)] = (
                            score,
                            {
                                "lead": owner,
                                "stations": perm,
                                "shift": k,
                                "before": before,
                                "camp_end": path[late],
                                "transfer": len(path) - pos,
                            },
                        )
    groups = set()
    for (p, q), (v, stats) in sorted(trials.items(), key=lambda row: row[1][0]):
        key = stats["lead"], stats["camp_end"], stats["shift"], stats["transfer"]
        if key not in groups:
            yield {a: list(p), b: list(q)}, stats
            groups.add(key)
            if len(groups) >= 4:
                break


def late_macros(s, mode, log=None, count=52, finals=10):
    m = s.mm
    weekly = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(weekly) * m.eng.weekly_plan.total}

    def value(b):
        return portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * merchant_debt(b)

    pool = []
    groups = set()
    for jobs, meta in retime(s, keep=48):
        for orders, stats in switch_orders(s, jobs, mode):
            key = tuple((t, tuple(seq)) for t, seq in orders.items())
            if key in groups:
                continue
            groups.add(key)
            for speed in (0.0, 4.0):
                params = {
                    "pace": 1.0,
                    "interior": 0.0,
                    "toll": 8.0,
                    "priority": 0.0,
                    "rush": 7.0,
                    "merchants": 0.14,
                    "foreign": (1.0, 7.0, 0.84),
                    "mid_rush": speed,
                }
                b = pave_districts(s, orders, **params)
                if b is None:
                    continue
                v = value(b)
                if log and (not pool or v > max(x[0] for x in pool)):
                    log(
                        "supply",
                        len(groups),
                        round(v, 2),
                        b.s.day,
                        b.camp_food_gained,
                        b.total_otm,
                        b.supply_saved,
                        stats,
                    )
                pool.append((v, b, dict(**stats, orders=orders, params=params)))
            if len(groups) >= count:
                break
        if len(groups) >= count:
            break
    seen = set()
    options = []
    for _, b, details in sorted(pool, key=lambda row: -row[0]):
        key = frozenset(b.s.occupied_tiles), tuple(t.tile_id for t in b.s.teams)
        if key in seen:
            continue
        seen.add(key)
        if (
            execute_live_coupled_wm_harvest(b, allow_l5_bridge=True)
            and macro_inventory(b)["sweep_eligible"]
        ):
            v = value(b)
            if log:
                log(
                    "harvest",
                    len(seen),
                    round(v, 2),
                    b.s.day,
                    b.camp_food_gained,
                    b.total_otm,
                    b.wm_gained,
                )
            options.append((v, b, details))
        if len(options) >= finals or len(seen) >= 3 * finals:
            break
    for _, b, details in sorted(options, key=lambda row: -row[0]):
        yield b, details
