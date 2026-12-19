"""Optimize passage, badge exposure, carrier roads and camp return together.

Every directed path between two landmarks is a separate unit of flow. Visit
indicators tie all paths to a single first-capture cost per hex. A carrier
may use only roads that will be open when the scroll is spent. The two camp
legs may open new roads, which are cheap but delay the next camp. The graph
and all commodity endpoints are rebuilt from the current season.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise, permutations
from math import inf

import networkx as nx


def orders(m, origin, remote):
    """Select physically short orders with distinct open ends and tower use."""
    bosses = set(m.badge_bosses)
    needed = m.badge_set & remote
    if not 2 <= len(bosses) <= 4 or len(needed) > 6 or not bosses <= needed:
        return
    anchors = {v: sorted(m.G[v]) if v in bosses else [v] for v in needed}
    choices = {}
    for order in permutations(sorted(needed)):
        if order[-1] not in bosses:
            continue
        states = {origin: (0, (origin,))}
        for item in order:
            states = {
                v: min(
                    (value + m.bfs_dist(u).get(v, inf), seen + (v,))
                    for u, (value, seen) in states.items()
                )
                for v in anchors[item]
            }
        d, way = min(states.values())
        if not d < inf:
            continue
        k = order[-1]
        if (d, way) < choices.get(k, (inf, ())):
            choices[k] = d, way
    for tip, (d, way) in sorted(choices.items(), key=lambda pair: pair[1]):
        yield d, tip, way


def _commodity(model, graph, source, target, slack, *, monotone=0):
    """A simple connected path, with a geodesic corridor and an arrival order."""
    if source == target:
        return {}, {}, 0
    start = nx.single_source_shortest_path_length(graph, source)
    if target not in start:
        return
    end = nx.single_source_shortest_path_length(graph, target)
    bound = start[target] + slack
    nodes = [u for u in sorted(start) if start[u] + end[u] <= bound]
    if monotone:
        rank = {u: (start[u] - end[u], monotone * u) for u in nodes}
    else:
        rank = {u: model.new_int_var(start[u], bound - end[u], "") for u in nodes}
    arcs = {}
    outs = defaultdict(list)
    ins = defaultdict(list)
    for u in nodes:
        if u == target:
            continue
        for v in graph[u]:
            if v == source or v not in rank or start[u] + 1 + end[v] > bound:
                continue
            if monotone and rank[v] <= rank[u]:
                continue
            x = arcs[u, v] = model.new_bool_var("")
            outs[u].append(x)
            ins[v].append(x)
            if not monotone:
                model.add(rank[v] == rank[u] + 1).only_enforce_if(x)
    visits = {}
    if not monotone:
        model.add(rank[source] == 0)
    for v in nodes:
        if v == source:
            model.add(sum(outs[v]) == 1)
            continue
        take = visits[v] = model.new_bool_var("")
        model.add(sum(ins[v]) == take)
        if v == target:
            model.add(take == 1)
        else:
            model.add(sum(outs[v]) == take)
    if monotone:
        model.add(sum(visits.values()) <= bound)
        return arcs, visits, sum(visits.values())
    return arcs, visits, rank[target]


def _join(model, marks):
    if not marks:
        return 0
    if len(marks) == 1:
        return marks[0]
    b = model.new_bool_var("")
    model.add_max_equality(b, marks)
    return b


def price_island(
    m,
    origin,
    cross,
    road,
    carrier,
    back,
    *,
    scout=None,
    early=0.06,
    homeward=0.7,
    slack=5,
    seconds=2.4,
    seed=7,
    avoid=(),
    monotone=0,
):
    """Build a simultaneous island solution. Returned paths still need live play."""
    from ortools.sat.python import cp_model as cp

    remote = set(m.comp_nodes[m.mg.component_of[origin]])
    blocked = (set(m.portals) - {origin, cross, back[-1]}) | set(avoid)
    bosses = set(m.badge_bosses)
    blocked |= bosses
    graph = m.G.subgraph(remote - blocked)
    after = m.G.subgraph(remote - (blocked - bosses))
    model = cp.CpModel()
    walk = m.eng._move_occupied
    late = m.eng._bagua_move_occ
    tasks = []
    if cross is not None:
        tasks.append(("main", origin, cross, slack))
    for u, v in pairwise(road):
        tasks.append(("isle", u, v, slack))
    for a, b in pairwise(carrier):
        tasks.append(("merit", a, b, slack + 3))
    for a, b in pairwise(back):
        tasks.append(("camp" if b in m.camps else "return", a, b, slack + 2))
    saved = []
    incoming = defaultdict(lambda: defaultdict(list))
    billing = []
    for name, u, v, width in tasks:
        if name == "merit":
            local = m.G.subgraph(
                (set(graph) | {u, v}) - {z for z in m.camps if z not in road}
            )
        elif name in ("main", "isle"):
            local = graph
        else:
            local = after
        if u not in local or v not in local:
            return
        result = _commodity(model, local, u, v, width, monotone=monotone)
        if not result:
            return
        edges, takes, n = result
        for tile, mark in takes.items():
            incoming[tile][name].append(mark)
        saved.append((name, u, v, edges))
        if name in ("main", "isle"):
            billing.append(100 * walk * n)
        elif name == "merit":
            billing.append(100 * walk * (n - 1))
        else:
            billing.append(100 * late * n)
    represented = {}
    for v, names in incoming.items():
        pre = names["main"] + names["isle"]
        during = names["camp"]
        post = names["return"]
        old = _join(model, pre) if v not in bosses | {origin} else 1
        if names["merit"] and v not in bosses:
            for used in names["merit"]:
                model.add(used <= old)
        if v in bosses | {origin}:
            continue
        before = _join(model, pre + during)
        total = represented[v] = _join(model, pre + during + post)
        # Convert the first encounter from a paid walk to its net occupation.
        intrinsic = m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff
        loss = max(0, intrinsic)
        if v in m.camps:
            loss = 0
        if v in m.portals:
            loss = m.post_cost[v]
        prize = min(0, intrinsic)
        if v in m.merchants:
            billing.append(round(prize * 100) * total)
        billing.append(round((loss - late) * 100) * total)
        billing.append(round((m.pre_tax[v] + late - walk) * 100) * old)
        billing.append(round(early * m.post_cost[v] * 100) * (before - old))
        billing.append(round(homeward * 100) * (total - before))
        if v in m.camps:
            billing.append(-4500 * old)
        if v in m.portals and v == cross:
            model.add(old == 1)
    model.minimize(sum(billing))
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.linearization_level = 2
    solver.parameters.relative_gap_limit = 0.0005
    status = solver.solve(model)
    if status not in (cp.FEASIBLE, cp.OPTIMAL):
        return
    paths = {
        "main": [origin],
        "isle": [origin],
        "merit": [],
        "camp": [back[0]],
        "return": [],
    }
    for name, u, v, edges in saved:
        route = {i: j for (i, j), val in edges.items() if solver.value(val)}
        p = paths[name]
        if not p:
            p.append(u)
        if p[-1] != u:
            raise AssertionError("Broken commodity chain")
        while p[-1] != v:
            p.append(route[p[-1]])
    if scout is not None:
        paths["isle"].append(scout)
    extra = sorted(
        v for v in m.merchants if v in represented and solver.value(represented[v])
    )
    return paths, {
        "cost": round(solver.objective_value / 100, 3),
        "early": early,
        "shops": extra,
        "carrier": carrier,
        "ending": back[-1],
        "scout": scout,
        "status": solver.status_name(status),
        "seconds": round(solver.wall_time, 3),
    }


def configurations(m, *, scout=False, exits=3):
    """Choose crossings, camp orders, rolling destinations and badge endpoints."""
    home = set(m.comp_nodes[m.start_comp])
    d = m.bfs_dist(m.start_tile)
    near = sorted(
        (d[u], u) for u, v in m.portals.items() if u in home and v not in home
    )
    if not near:
        return
    for cost, gate in near:
        if cost > near[0][0] + 3:
            break
        origin = m.portals[gate]
        remote = set(m.comp_nodes[m.mg.component_of[origin]])
        camps = sorted(remote & set(m.camps))
        if not 1 <= len(camps) <= 3:
            continue
        options = sorted(
            (m.bfs_dist(origin)[v], v) for v in remote & set(m.portals) if v != origin
        )
        if not options:
            continue
        crossing = options[0][1]
        for length, tip, road in orders(m, origin, remote):
            held = set(m.badge_bosses) - ({tip} if scout else set())
            carrier = min(
                permutations(sorted(held)),
                key=lambda p: sum(m.bfs_dist(a)[b] for a, b in pairwise(p)),
            )
            start = tip if scout else road[-1]
            visit = min(
                permutations(camps),
                key=lambda seq: sum(
                    m.bfs_dist(u)[v] for u, v in pairwise((start,) + seq)
                ),
            )
            ends = sorted(
                (
                    m.bfs_dist(visit[-1])[v]
                    + min(m.bfs_dist(m.portals[v])[c] for c in home & set(m.camps)),
                    v,
                )
                for v in remote & set(m.portals)
                if v not in {origin, crossing}
            )
            for _, end in ends[:exits]:
                yield (
                    gate,
                    origin,
                    crossing,
                    road,
                    carrier,
                    (start, *visit, end),
                    tip if scout else None,
                )


def alternatives(m, cfg, *, wide=False):
    """Add short merchant branches in both directions and compare their cost."""
    gate, src, dst, road, wm, back, scout = cfg
    remote = set(m.comp_nodes[m.mg.component_of[src]])
    merchants = remote & set(m.merchants)

    def branches(seq, skip):
        for v in merchants - set(seq) - skip:
            cost, j = min(
                (m.bfs_dist(u)[v] + m.bfs_dist(w)[v] - m.bfs_dist(u)[w], i)
                for i, (u, w) in enumerate(pairwise(seq), 1)
            )
            if cost <= 5:
                yield cost, j, v

    variants = [(road, back)]
    way_opts = sorted(branches(road, set()))
    for cost, j, v in way_opts:
        if cost > 2:
            break
        variants.append((road[:j] + (v,) + road[j:], back))
    if wide:
        first, last = back[-2:]
        for v in sorted(merchants):
            if (
                m.bfs_dist(first)[v] + m.bfs_dist(v)[last] - m.bfs_dist(first)[last]
                <= 7
            ):
                variants.extend((p, b[:-1] + (v, last)) for p, b in variants[:2])
    seen = set()
    for outbound, homeward in variants:
        for monotone, speed in [(1, 0.025), (-1, 0.085), (-1, 0.038)]:
            result = price_island(
                m,
                src,
                dst,
                outbound,
                wm,
                homeward,
                scout=scout,
                early=speed,
                seconds=1.05,
                slack=4,
                monotone=monotone,
            )
            if not result:
                continue
            paths, info = result
            key = tuple(tuple(p) for p in paths.values())
            if key not in seen:
                seen.add(key)
                yield (
                    paths,
                    info
                    | {
                        "gate": gate,
                        "cross": dst,
                        "origin": src,
                        "orientation": monotone,
                    },
                )


def ready(m, style, log):
    """Choose a network based on live camps and the cost of the remaining exit."""
    from solver.core.named_moves import use_named_moves
    from solver.macro.camp_windows import _camp_paths
    from solver.macro.road_network import merchant_debt
    from solver.opening.estuary import _home
    from solver.opening.frontier_relay import frontier_relay
    from solver.opening.junction import _execute
    from solver.opening.planner import _execute_phase_b_exact
    from solver.opening.rush_relay import delayed_approaches
    from solver.opening.steiner_milp import _rank_wm_towers
    from solver.sweep.global_milp import legalize_opening, portfolio_estimate

    home = set(m.comp_nodes[m.start_comp])
    tower = _rank_wm_towers(m)[0][0]
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    gates = {}
    arrivals = {}
    entries = []
    for cfg in configurations(m, scout="scout" in style, exits=1):
        gate, src, cross, road = cfg[:4]
        land = m.portals[cross]
        if land not in arrivals:
            arrivals[land] = [p for p, _ in _home(m, home, land, tower)]
        if not arrivals[land]:
            continue
        if gate not in gates:
            births = []
            for path, delay in delayed_approaches(m, gate):
                if not set(path) & dict(m.swift_towers).keys():
                    continue
                start = frontier_relay(m, path[1:], defer_trade=True)
                if not start:
                    continue
                ss = use_named_moves(start[0])
                penalty = m.bfs_dist(ss.s.team(0).tile_id).get(delay, 0)
                births.append((penalty, delay, path, ss))
            gates[gate] = sorted(births, key=lambda x: x[0])[:2]
        if not gates[gate]:
            continue
        main_cost = min(sum(m.pre_tax[v] for v in set(p)) for p in arrivals[land])
        trip = sum(m.bfs_dist(u)[v] for u, v in pairwise(road))
        estimate = trip + main_cost / 34 + m.bfs_dist(src)[cross]
        entries.append((estimate, cfg))
    results = []
    best = -inf
    count = 0
    seen = set()
    for _, cfg in sorted(entries)[:3]:
        gate, src, cross, road, wm, back, _scout = cfg
        options = list(alternatives(m, cfg, wide=True))
        log("island flows", gate, cross, road, len(options))
        plans = sorted(
            arrivals[m.portals[cross]],
            key=lambda p: (-len(set(p) & set(m.camps)), len(p)),
        )
        choices = []
        for paths, meta in sorted(options, key=lambda item: item[1]["cost"]):
            for main in plans[:2]:
                for _, delay, path, blank in gates[gate]:
                    jobs = {1: path + paths["main"] + main, 2: path + paths["isle"]}
                    for first in (1, 2):
                        sig = (tuple(jobs[1]), tuple(jobs[2]), first)
                        if sig in seen:
                            continue
                        seen.add(sig)
                        s = blank.clone()
                        if not _execute(s, jobs, m.s1_end, first):
                            continue
                        if not _execute_phase_b_exact(
                            m, s, [(1, tower)], set(wm), allow_scroll=True
                        ):
                            continue
                        if not s.eng.has_bagua(s.s) or s.s.day > m.s1_end:
                            continue
                        if (
                            s.s.team(2).tile_id != back[0]
                            and back[0] not in s.s.occupied_tiles
                        ):
                            continue
                        price = portfolio_estimate(s, ledger)
                        choices.append(
                            (
                                price,
                                s,
                                paths,
                                meta | {"deferred": delay, "first": first},
                            )
                        )
                        break
        for _, s, paths, meta in sorted(choices, key=lambda row: -row[0])[:13]:
            pos = s.s.team(0).tile_id
            left = (set(m.camps) & home) - s.s.occupied_tiles
            if not left:
                continue
            goal = min(left, key=lambda u: (m.bfs_dist(pos)[u], u))
            for shore in _camp_paths(s, 0, [goal]):
                for lead in (0, 2):
                    b = s.clone()
                    task = {0: shore, 2: paths["camp"]}
                    if not _execute(
                        b, task, m.s1_end + (0 if "fast" in style else 2), lead
                    ):
                        continue
                    if len(set(m.camps) - b.s.occupied_tiles) > 13:
                        continue
                    exit_path = list(
                        dict.fromkeys(
                            u for u in paths["return"] if u not in b.s.occupied_tiles
                        )
                    )
                    trial = b.clone()
                    if not _execute(trial, {2: exit_path}, m.s2_end, 2):
                        continue
                    if not trial.fixed_teleport(2, meta["ending"]):
                        continue
                    if trial.s.day > m.s2_end:
                        continue
                    count += 1
                    left_behind = {
                        v
                        for v in set(m.merchants) - trial.s.occupied_tiles
                        if v not in home
                    }
                    value = portfolio_estimate(trial, ledger) - m.marginal_ev_cutoff * (
                        merchant_debt(trial)
                        + 45 * len(left_behind)
                        + 4 * max(0, trial.s.day - m.s1_end - 3)
                    )
                    if value > best:
                        best = value
                        log(
                            "island trade",
                            count,
                            round(value, 3),
                            s.s.day,
                            s.total_otm,
                            b.s.day,
                            b.total_otm,
                            trial.s.day,
                            trial.total_otm,
                            sorted(left_behind),
                            meta,
                        )
                    details = {
                        "home": shore,
                        "camp": paths["camp"],
                        "leave": exit_path,
                        "lead": lead,
                        "day": b.s.day,
                        "camp_food": b.camp_food_gained,
                        "stayed": sorted(left_behind),
                    }
                    results.append((value, s, meta, b, details))
                    if b.s.day <= m.s1_end:
                        break
        if results and "all" not in style:
            break
    if results:
        value, s, meta, b, details = max(results, key=lambda row: row[0])
        log("priced networks", count, round(value, 3), meta, details)
        legalize_opening(b)
        return s, meta, [], (b, details)
