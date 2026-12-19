"""Reconnect island districts through a different gate on the way back.

Use the map graph to find opposite ends of a two-portal tour. The departing
crew keeps its nearest local camp and reverses direction on the mainland.
The return can be an open end for the sweep, or extend through a third gate.
"""

from __future__ import annotations

from itertools import pairwise, permutations
from math import inf

from solver.macro.deferred_rewards import retime
from solver.macro.road_network import merchant_debt
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def circuits(s, jobs):
    m = s.mm
    zone = m.mg.component_of
    for t, p in jobs.items():
        src = s.s.team(t).tile_id
        away = zone[src]
        if away == m.start_comp or set(p) & dict(m.wm_towers).keys():
            continue
        local = [v for v in p if zone[v] == away]
        land = [v for v in p if zone[v] == m.start_comp]
        if (
            len(local) < 2
            or not land
            or len(land) > 7
            or len(local) + len(land) != len(p)
        ):
            continue
        shops = set(m.merchants) - s.s.occupied_tiles
        shops = sorted(u for u in shops if zone[u] == away and u not in p)
        gates = [
            v
            for v, w in m.portals.items()
            if zone[v] == away
            and zone[w] == m.start_comp
            and v not in s.s.occupied_tiles
        ]
        if len(gates) < 2:
            continue
        near = min(local, key=lambda u: (m.bfs_dist(src)[u], u))
        entry = min(gates, key=lambda u: (m.bfs_dist(near)[u], u))
        stay = [u for u in local if u != near]

        def length(seq):
            return sum(m.bfs_dist(u).get(v, inf) for u, v in pairwise(seq))

        opts = []
        for exit_pad in gates:
            if exit_pad == entry:
                continue
            for order in permutations(land):
                segment = [m.portals[entry], *order, m.portals[exit_pad]]
                dist = length(segment) + length([exit_pad, *stay])
                if dist < inf:
                    opts.append((dist, exit_pad, segment))
        considered = set()
        for distance, pad, segment in sorted(opts):
            if pad in considered:
                continue
            considered.add(pad)
            route = [near, entry, *segment, pad, *stay]
            paths = [()]
            if 0 < len(shops) <= 4:
                paths.append(
                    min(permutations(shops), key=lambda tail: length([stay[-1], *tail]))
                )
            for tail in paths:
                yield (
                    {**jobs, t: route + list(tail)},
                    {
                        "actor": t,
                        "entry": entry,
                        "exit": pad,
                        "tail": tail,
                        "leg": distance,
                    },
                )
            if len(considered) >= 2:
                break


def ring_macros(s, *, log=None, count=18):
    m = s.mm
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }

    def price(b):
        return portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * merchant_debt(b)

    variants = []
    tried = set()
    orders = list(retime(s, keep=count))
    if not orders:
        return
    selected = []
    for i, (jobs, summary) in enumerate(orders):
        for assignment, meta in circuits(s, jobs):
            for urgency in (0.0, 5.0):
                sig = meta["entry"], meta["exit"], meta["tail"], urgency
                if selected and sig not in selected:
                    continue
                params = {
                    "pace": 1.0,
                    "toll": 8.0,
                    "interior": 0.0,
                    "priority": 0.0,
                    "rush": 7.0,
                    "mid_rush": urgency,
                    "merchants": 0.21,
                    "foreign": (0.5, 10.0, 0.5),
                }
                b = pave_districts(s, assignment, **params)
                if b is None or not {meta["entry"], meta["exit"]} <= b.s.occupied_tiles:
                    continue
                key = frozenset(b.s.occupied_tiles), b.total_otm, b.camp_food_gained
                if key in tried:
                    continue
                tried.add(key)
                v = price(b)
                if log and (
                    not i or v > max((row[0] for row in variants), default=-inf)
                ):
                    log(
                        "circuit",
                        i,
                        round(v, 2),
                        b.s.day,
                        b.total_otm,
                        b.camp_food_gained,
                        meta,
                        urgency,
                    )
                variants.append(
                    (v, b, dict(**meta, orders=assignment, params=params), sig)
                )
        if i == 0:
            selected = [
                row[-1] for row in sorted(variants, key=lambda row: -row[0])[:3]
            ]
    options = []
    for _, b, info, _ in sorted(variants, key=lambda row: -row[0])[:9]:
        if (
            execute_live_coupled_wm_harvest(b, allow_l5_bridge=True)
            and macro_inventory(b)["sweep_eligible"]
        ):
            v = price(b)
            if log:
                log(
                    "harvest",
                    round(v, 2),
                    b.s.day,
                    b.total_otm,
                    b.wm_gained,
                    b.camp_food_gained,
                )
            options.append((v, b, info))
    for _, b, info in sorted(options, key=lambda row: -row[0]):
        yield b, info


def across(m, style, log):
    """Fit both merchant legs across the first discount and the second crossing."""
    from solver.macro.backbone import Lanes, access
    from solver.macro.road_network import merit_roads
    from solver.macro.spatial_islands import branch_shops, disconnected_food

    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    options = branch_shops(m, log=log, scout=style == "scout")
    s, op = max(options, key=lambda pair: portfolio_estimate(pair[0], ledger))
    log("shop approach", s.s.day, s.s.food, s.total_otm, op)
    credit = merit_roads(s)
    proposals = []
    tried = set()
    for i, (jobs, details) in enumerate(retime(s, keep=17)):
        # A merchant can be served on the way to the final island camp,
        # with no requirement to walk back to a mainland gate.
        arms = [(p, q) for p, q in circuits(s, jobs) if q["tail"]]
        if not arms:
            continue
        plan, meta = min(arms, key=lambda pair: pair[1]["leg"])
        actor = meta["actor"]
        seq = plan[actor]
        k = seq.index(meta["exit"]) + 1
        tail = list(meta["tail"])
        for direction in ("out", "back"):
            order = seq if direction == "back" else seq[:k] + tail + seq[k : -len(tail)]
            assignment = {**plan, actor: order}
            for strength, urgency in ((0.0, 5.0), (0.37, 6.0), (0.16, 0.0)):
                if i >= 9 and not strength:
                    continue
                cfg = {
                    "pace": 1.0,
                    "toll": 8.0,
                    "interior": 0.0,
                    "priority": 0.0,
                    "rush": 7.0,
                    "mid_rush": urgency,
                    "merchants": 0.21,
                    "foreign": (0.5, 10.0, 0.5),
                }
                b = pave_districts(
                    s,
                    assignment,
                    reprice=Lanes(s, credit, strength, strength * 1.6)
                    if strength
                    else None,
                    **cfg,
                )
                if b is None or set(tail) - b.s.occupied_tiles:
                    continue
                key = frozenset(b.s.occupied_tiles), b.camp_food_gained, b.total_otm
                if key in tried:
                    continue
                tried.add(key)
                debt = merchant_debt(b) + 0.5 * disconnected_food(b)
                v = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * debt
                if not proposals or v > max(row[0] for row in proposals):
                    log(
                        "pass",
                        i,
                        direction,
                        strength,
                        urgency,
                        b.s.day,
                        b.camp_food_gained,
                        b.total_otm,
                        round(v, 2),
                    )
                proposals.append(
                    (
                        v,
                        b,
                        {
                            "approach": op,
                            "order": assignment,
                            "direction": direction,
                            "strength": strength,
                            "params": cfg,
                            "return_gate": meta["exit"],
                            "later": details["later"],
                        },
                    )
                )
    finals = []
    for _, b, info in sorted(proposals, key=lambda row: -row[0])[:14]:
        if (
            execute_live_coupled_wm_harvest(b, allow_l5_bridge=True)
            and macro_inventory(b)["sweep_eligible"]
        ):
            tree = access(b)
            rate = m.marginal_ev_cutoff
            v = portfolio_estimate(b, ledger) - rate * (
                tree + disconnected_food(b) * 0.55
            )
            log(
                "harvest",
                round(v, 2),
                b.s.day,
                b.total_otm,
                b.wm_gained,
                b.camp_food_gained,
                round(tree, 1),
            )
            finals.append((v, b, info))
    for _, b, info in sorted(finals, key=lambda row: -row[0]):
        yield b, info


def tide(s, log, *, count=13):
    """Keep enough shared food to serve both sides of the map before the drop."""
    from solver.macro.backbone import access
    from solver.macro.spatial_islands import disconnected_food

    m = s.mm
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    orders = list(retime(s, keep=count))
    records = []
    occupied = set()
    params = [
        (7.0, 5.0, 0.3, 1.0, 0.0),
        (6.0, 5.5, 0.65, 0.8, 0.0),
        (7.0, 6.0, 0.0, 0.8, 4.0),
        (10.0, 5.0, 0.25, 1.0, 9.0),
        (7.0, 4.0, 0.0, 1.0, 18.0),
        (5.0, 5.0, 0.2, 1.0, 30.0),
        (7.0, 6.0, 0.4, 0.8, 16.0),
        (10.0, 4.5, 0.1, 0.75, 1.0),
    ]

    def urgency(plan, t, after, score):
        d = plan.sim.s.day
        if d <= m.s1_end or d > m.s2_end:
            return score
        camp = next((u for u in after if u in plan.camps and u not in plan.occ), None)
        if camp is None:
            return 200.0 + score
        distance = plan._dist(plan.pos(t)).get(camp, 100)
        cap = (
            plan.sim.team_ap_avail(t)
            + (m.s2_end - d) * m.d.season["daily_action_recovery"]
        )
        # Near the deadline, prioritize camps in reach. Before it, prevent
        # action overflow by dispatching whichever crew has more capacity.
        if d >= m.s2_end - 2:
            return 0.8 * distance - 0.45 * cap + int(distance > cap + 3) * 60
        return score

    selected = list(range(len(params)))

    def expand(j, variant, job, route):
        hurry, speed, inner, delay, avoid = params[variant]

        def stop_prices(plan, t, target, entry):
            if t == route["actor"] and plan.sim.s.day <= m.s2_end:
                for v in set(m.merchants) - plan.occ:
                    if m.d.tiles[v].level == 1 and v != target:
                        entry[v] += avoid

        cfg = {
            "pace": delay,
            "toll": 8.0,
            "interior": inner,
            "priority": 0.0,
            "rush": hurry,
            "mid_rush": speed,
            "merchants": 0.21,
            "foreign": (0.5, 10.0, 0.5),
        }
        b = pave_districts(s, job, **cfg, rank_job=urgency, reprice=stop_prices)
        if b is None:
            return
        key = frozenset(b.s.occupied_tiles), b.camp_food_gained, b.total_otm
        if key in occupied:
            return
        occupied.add(key)
        price = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * (
            merchant_debt(b) + 0.6 * disconnected_food(b)
        )
        if j < 2 or price > max((p[0] for p in records), default=-inf):
            log(
                "tide",
                j,
                variant,
                b.s.day,
                b.camp_food_gained,
                b.total_otm,
                round(price, 2),
            )
        records.append(
            (
                price,
                b,
                dict(**route, orders=job, params=cfg, avoid=avoid, variant=variant),
            )
        )

    for j, (jobs, _) in enumerate(orders):
        routes = [(p, q) for p, q in circuits(s, jobs) if q["tail"]]
        if not routes:
            continue
        assignment, route = min(routes, key=lambda pair: pair[1]["leg"])
        for variant in selected:
            expand(j, variant, assignment, route)
        if j == 2:
            ranked = sorted(records, key=lambda row: -row[0])
            selected = list(dict.fromkeys(r[2]["variant"] for r in ranked))[:4]
    finals = []
    for _, b, info in sorted(records, key=lambda row: -row[0])[:12]:
        if (
            execute_live_coupled_wm_harvest(b, allow_l5_bridge=True)
            and macro_inventory(b)["sweep_eligible"]
        ):
            tree = access(b)
            v = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * (
                tree + 0.55 * disconnected_food(b)
            )
            log(
                "tide harvest",
                round(v, 2),
                b.s.day,
                b.total_otm,
                b.wm_gained,
                b.camp_food_gained,
                info["variant"],
            )
            finals.append((v, b, info))
    for _, b, info in sorted(finals, key=lambda row: -row[0]):
        yield b, info
