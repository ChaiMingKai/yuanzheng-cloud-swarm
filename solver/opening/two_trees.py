"""Simultaneously choose the two post-discount departures on a pair of trees."""

from __future__ import annotations

from itertools import pairwise, permutations
from random import Random
from time import perf_counter

import networkx as nx

from solver.macro.fringe_roads import return_paths
from solver.macro.road_network import merchant_debt
from solver.opening.junction import _execute
from solver.opening.paired_lines import births
from solver.opening.season_tree import Demand, Forest, lay_out
from solver.opening.steiner_milp import _rank_wm_towers
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def price(
    s,
    region,
    seed,
    *,
    range1=0.01,
    range2=0.01,
    saving=0.1,
    mix=1.0,
    vigor=1.0,
    old=None,
):
    """Avoid treating later low-grade access as pre-discount construction."""
    m = s.mm
    exists = s.s.occupied_tiles if old is None else old
    rng = Random(seed)
    fee, soon, far = {}, {}, {}
    for u in sorted(region):
        if u in exists:
            fee[u] = soon[u] = far[u] = 0.0001
            continue
        food = m.post_cost[u]
        grade = max(0.0, food - m.base_exp[u] / m.marginal_ev_cutoff) * mix
        if u in m.camps:
            grade = 0.0
        levy = m.pre_tax[u]
        if u in m.merchants:
            levy = max(0.1, levy - 45 * vigor)
        noise = rng.uniform(-saving, saving)
        fee[u] = max(0.02, levy + grade + range1 * (food + m.pre_tax[u]) + noise)
        soon[u] = max(0.02, grade + range2 * food + noise)
        far[u] = max(0.02, grade + 0.001 * food + noise)
    return fee, soon, far


def terms(s, door):
    m = s.mm
    home = set(m.bfs_dist(m.start_tile))
    nodes = home & m.badge_set
    reserve = min(set(m.camps) & home, key=m.bfs_dist(s.s.team(0).tile_id).get)
    near = min(
        home & set(m.camps) - {reserve},
        key=lambda u: min(m.bfs_dist(v)[u] for v in nodes),
    )
    pier = min(
        (u for u in m.portals if u in home and u != door),
        key=lambda u: min(m.bfs_dist(u)[v] for v in nodes),
    )
    return home, reserve, near, pier


def settings(seed, i):
    app = (
        0.009,
        0.031,
        0.005,
        0.021,
        0.003,
        0.055,
        0.017,
        0.002,
        0.009,
        0.021,
        0.033,
        0.008,
    )[i % 12]
    later = (
        0.01,
        0.062,
        0.02,
        0.093,
        0.056,
        0.08,
        0.015,
        0.094,
        0.035,
        0.15,
        0.07,
        0.024,
    )[i % 12]
    return {
        "seed": seed + 127 * i,
        "range1": app,
        "range2": later,
        "saving": (0.05, 0.22, 0.98, 1.33)[i % 4],
        "mix": (0.97, 0.7, 0.38, 1.22, 1.5)[i % 5],
        "vigor": (1.0, 0.4, 0.6)[i % 3],
    }


def mainland(s, door, seed, *, variant="wait", rank=0, count=6):
    """Contract the outward and return island trip into one optional road.
    The common village may start a third pre-discount branch of length zero."""
    m = s.mm
    home, out, near, pier = terms(s, door)
    tower = _rank_wm_towers(m)[rank][0]
    badges = sorted(home & m.badge_set)
    first, last = (out, near) if variant == "early" else (near, out)
    old = s.s.occupied_tiles
    start = s.s.team(1).tile_id
    reserve = s.s.team(0).tile_id
    banned = (
        set(m.wm_super_targets)
        | set(dict(m.supply_towers + m.wm_towers))
        | (set(m.portals) - {door, pier})
        | (set(m.camps) - {first, last})
    ) - old
    g = nx.Graph(m.G.subgraph(home - banned))
    g.add_edge(door, pier)
    extra = [{first}]
    if variant == "late":
        extra = []
    critical = [{u} for u in badges] + extra
    n = len(critical)
    # T1 heads through both portals to the station, T2 to the outward
    # portal only. T0 may finish at an arbitrary vertex of the main island.
    fixed = [
        *critical,
        set(m.G[tower]) & set(g),
        {door},
        {reserve},
        set(g) - {last, door, pier},
        {last},
    ]
    stops = [n + 4]
    if variant == "late":
        fixed.append({first})
        stops.append(n + 5)
    problem = Forest(g, start, fixed)
    req = Demand(
        ((None, n), (None, n + 1), (n + 2, n + 3)),
        (),
        tuple(pairwise([n + 3, *stops])),
        (),
        tuple(range(n + 2)),
    )
    seen = set()
    for j in range(count):
        cfg = settings(seed, j)
        best = problem.solve(
            req,
            price(s, problem.g, **cfg),
            set(old),
            old_price=(10, 12, 8)[j % 3],
            late_price=(8, 6, 11)[j % 3],
        )
        if not best:
            continue
        grade, tree, chosen = best
        end = chosen[n + 3]
        goals = [chosen[k] for k in range(n)]
        slots = {0: (reserve, end), 1: (start, chosen[n]), 2: (start, door)}
        branch = lay_out(tree, slots, goals, bias=j % 3)
        if pier not in branch[1] or door not in branch[1]:
            continue
        i = branch[1].index(door)
        if branch[1][i + 1 : i + 2] != [pier]:
            continue
        if any(pier in branch[t] for t in (2, 0)):
            continue
        branch[1].append(tower)
        shore = [end]
        for k in stops:
            shore.extend(nx.shortest_path(tree, shore[-1], chosen[k])[1:])
        if any({a, b} == {door, pier} for a, b in pairwise(shore)):
            continue
        if set(m.camps).intersection(set().union(*branch.values())) & set(shore[-1:]):
            continue
        key = tuple(tuple(v) for v in [*branch.values(), shore])
        if key in seen:
            continue
        seen.add(key)
        yield (
            branch,
            shore,
            {
                "choice": j,
                "estimate": round(grade, 1),
                "end": end,
                "legs": tuple(len(q) - 1 for q in [*branch.values(), shore]),
                "tower": tower,
                "variant": variant,
            },
        )


def island(s, door, seed, *, count=8, reversed_order=False, second=0, rare=False):
    """Charge for traversing a shared branch separately on each side of the discount."""
    m = s.mm
    home, reserve, near, pier = terms(s, door)
    remote = set(m.G) - home
    start = m.portals[door]
    finish = m.portals[pier]
    bosses = set(m.badge_bosses)
    links = sorted(
        (sum(m.bfs_dist(a)[b] for a, b in pairwise(order)), order)
        for order in permutations(bosses)
    )
    flight = links[0][1] if reversed_order else links[1][1]
    hidden = [next(iter(m.G[v])) for v in flight]
    anchors = sorted((m.badge_set & remote) - bosses)
    camps = sorted(set(m.camps) & remote, key=m.bfs_dist(flight[0]).get)
    if second:
        camps.reverse()
    main = set(m.camps) & home - {near, reserve}
    viable = sorted(
        (m.bfs_dist(camps[-1])[u] + min(m.bfs_dist(v)[c] for c in main), u)
        for u, v in m.portals.items()
        if u in remote and u not in (start, finish)
    )
    ferry = viable[0][1]
    banned = (set(m.portals) - {start, ferry, finish}) | bosses
    g = nx.Graph(m.G.subgraph(remote - banned))
    anchors.extend(hidden)
    n = len(anchors)
    fixed = [{u} for u in anchors] + [
        {finish},
        set(g) - set(m.portals) - set(m.camps),
        *[{u} for u in camps],
        {ferry},
    ]
    if rare:
        shops = set(m.merchants) & remote
        for u in sorted(
            shops, key=lambda u: min(m.bfs_dist(u)[v] for v in anchors), reverse=True
        )[:2]:
            fixed.append({u})
    problem = Forest(g, start, fixed)
    trip = tuple(pairwise(range(n - len(hidden), n)))
    req = Demand(
        ((None, n), (None, n + 1)),
        trip,
        tuple(pairwise(range(n + 1, n + 2 + len(camps)))),
        ((n + 1 + len(camps), n + 2 + len(camps)),),
        tuple(range(n + 1)),
    )
    dedup = set()
    for j in range(count):
        cfg = settings(seed, j)
        prof = price(s, problem.g, **cfg)
        solve = problem.solve(
            req,
            prof,
            set(),
            old_price=(10, 11, 9)[j % 3],
            late_price=(8, 7, 12)[j % 3],
            war_scale=(1.0, 0.5, 1.3, 0.2)[j % 4],
        )
        if not solve:
            continue
        grade, tree, chosen = solve
        spot = chosen[n + 1]
        slots = {1: (start, finish), 2: (start, spot)}
        legs = lay_out(tree, slots, anchors, bias=(1 if j % 3 else 2), initial={1: 42})
        if any(set(p) & set(m.camps) for p in legs.values()):
            continue
        landing = [spot]
        for camp in camps:
            landing.extend(nx.shortest_path(tree, landing[-1], camp)[1:])
        if ferry in set().union(*legs.values(), landing):
            continue
        key = tuple(legs[1]), tuple(legs[2]), tuple(landing)
        if key in dedup:
            continue
        dedup.add(key)
        yield (
            legs,
            landing,
            flight,
            {
                "choice": j,
                "estimate": round(grade, 1),
                "end": spot,
                "legs": [len(p) - 1 for p in (*legs.values(), landing)],
                "exit": ferry,
            },
        )


def combine_routes(land, remote, gate):
    arms, local, _fields = land
    legs, camp, flight, _details = remote
    if arms[2][-1] != gate or gate not in arms[1]:
        return None
    pivot = arms[1].index(gate) + 1
    return (
        {
            0: arms[0],
            1: arms[1][:pivot] + legs[1] + arms[1][pivot:],
            2: arms[2] + legs[2],
        },
        {0: local, 2: camp},
        flight,
    )


def departures(m, parts, seed, log):
    """Pair newly generated sleeves, apply real purchases and test both deadlines."""
    from solver.opening.three_ways import remote_markets

    home = set(m.bfs_dist(m.start_tile))
    away = set(m.G) - home
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    t = perf_counter()
    choices = []
    for (pos, gate, delay), s in births(m):
        if delay is None:
            continue
        distance = min(m.bfs_dist(gate)[v] for v in set(m.badge_set) & home)
        priority = m.bfs_dist(pos[0])[delay]
        choices.append(((distance, priority), gate, delay, s))
    if not choices:
        return
    choices.sort(key=lambda item: item[0])
    _, g, d, initial = choices[1 if "first" in parts and len(choices) > 1 else 0]
    front = []
    for rare in (False, True):
        front.extend(
            island(
                initial, g, seed + 198 * rare, count=12, rare=rare, reversed_order=True
            )
        )
    zones = ["wait"]
    if "late" in parts:
        zones = ["late"]
    if "early" in parts:
        zones = ["early"]
    if "mix" in parts:
        zones = ["wait", "late", "early"]
    land = [
        a for v in zones for a in mainland(initial, g, seed + 511, count=11, variant=v)
    ]
    log(
        "branch alternatives", g, d, len(land), len(front), round(perf_counter() - t, 2)
    )
    known = set()
    offers = []
    visited = set()
    played = 0
    for a in land:
        for b in front:
            solution = combine_routes(a, b, g)
            if not solution:
                continue
            pre, post, flight = solution
            port = b[-1]["exit"]
            roads = remote_markets(m, pre, away, initial.s.occupied_tiles)
            for paths in (roads, pre):
                sign = (
                    tuple(tuple(paths[t]) for t in sorted(paths)),
                    tuple(tuple(post[t]) for t in sorted(post)),
                )
                if sign in known:
                    continue
                known.add(sign)
                for lead in (1, 2):
                    s = initial.clone()
                    if not _execute(s, paths, m.s1_end, lead):
                        continue
                    if not s.scroll_and_resolve(1, flight[0]) or not all(
                        s.move_and_resolve(1, u) for u in flight[1:]
                    ):
                        continue
                    if (
                        not s.eng.has_bagua(s.s)
                        or s.s.day > m.s1_end
                        or s.team_wm_remaining(1) < 2
                    ):
                        continue
                    played += 1
                    tax = sum(
                        m.pre_tax[u]
                        for u in s.s.occupied_tiles - set(m.s0.occupied_tiles)
                        if u not in m.portals
                    )
                    for priority in (2, 0):
                        z = s.clone()
                        if not _execute(z, post, m.s1_end + 1, priority):
                            continue
                        key = (
                            z.s.day,
                            z.s.food,
                            frozenset(z.s.occupied_tiles),
                            tuple((q.tile_id, q.action_times) for q in z.s.teams),
                            z.wm_gained,
                        )
                        if key in visited:
                            continue
                        visited.add(key)
                        z._badge_frontier = s
                        banks = [
                            z.team_ap_avail(j)
                            + (m.s2_end - z.s.day) * m.d.season["daily_action_recovery"]
                            for j in (0, 2)
                        ]
                        balance = (
                            z.s.food
                            + (m.s2_end - z.s.day)
                            * m.d.level_row(z.s.level)["daily_food"]
                        )
                        if len(set(m.camps) & z.s.occupied_tiles) < 4:
                            continue
                        shops = away & set(m.merchants) - z.s.occupied_tiles
                        exits = []
                        for seq, payed, n in return_paths(z, 2, port, direct=True):
                            due = m.eng._bagua_move_occ * payed
                            unavailable = shops - set(seq)
                            load = (
                                sum(
                                    m.post_cost[u]
                                    for u in set(seq[:-1]) - z.s.occupied_tiles
                                )
                                + due
                            )
                            loss = (
                                due
                                + 50.67 * len(unavailable)
                                + max(0, n + 43 - banks[1]) * 14
                                + max(0, load + 13530 - balance) * 0.12
                            )
                            exits.append((loss, payed, n, sorted(unavailable), load))
                        if not exits:
                            continue
                        fee, payed, n, miss, gross = min(exits)
                        end = portfolio_estimate(z, ledger)
                        extra = max(0, 71 - banks[0]) * 13 + merchant_debt(z)
                        bonus = 0.0 if "wait" in parts else 0.015 * max(0, gross - 1950)
                        value = end - m.marginal_ev_cutoff * (fee + extra + bonus)
                        info = {
                            "land": a[-1],
                            "island": b[-1],
                            "delay": d,
                            "first": lead,
                            "second": priority,
                            "day": s.s.day,
                            "before": s.total_otm,
                            "tax": tax,
                            "home": z.s.day,
                            "camp": z.camp_food_gained,
                            "old": z.total_otm,
                            "savings": z.s.food,
                            "banks": banks,
                            "tip": [v.tile_id for v in z.s.teams],
                            "missing": sorted(shops),
                            "exit": port,
                            "expenditure": gross,
                            "repeated": payed,
                            "omitted": miss,
                            "proxy": round(value, 2),
                        }
                        offers.append((value, z, info))
                        if z.s.day <= m.s1_end:
                            break
    log("schedules", len(known), played, len(offers), round(perf_counter() - t, 3))
    for value, z, desc in sorted(offers, key=lambda a: -a[0]):
        legalize_opening(z)
        log("tree", desc)
        yield value, z, desc
