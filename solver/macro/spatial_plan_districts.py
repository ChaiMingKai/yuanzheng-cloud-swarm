"""Two open camp tours with deadline pricing and a merit-tower exit.

Distances are on the live walkable graph with fixed portal arcs. A time label
is measured in fresh actions. The subset search keeps one label per endpoint,
so it proposes schedules and cannot certify optimality. Food, turn order,
supply chains and actual crossings are resolved entirely by the live engine.
"""

from __future__ import annotations

from heapq import heappop, heappush
from math import inf

import numpy as np

from solver.macro.logistics import _Macro
from solver.macro.spatial_plan import njit


@njit
def _camp_labels(costs, duration, n, start, cutoffs, drops, trade):
    """One route per subset for each of the two termination modes."""
    size = 1 << n
    cost = np.full((size, n + 1), 1e20)
    elapsed = np.zeros((size, n + 1))
    previous = np.full((size, n + 1), -1, dtype=np.int32)
    cost[0, n] = 0.0
    best = np.full((size, 2), 1e20)
    last = np.full((size, 2), -1, dtype=np.int32)
    for mask in range(size):
        for i in range(n + 1):
            v = cost[mask, i]
            if v >= 1e19:
                continue
            u = start if i == n else i
            if v < best[mask, 0]:
                best[mask, 0] = v
                last[mask, 0] = i
            end_cost = v + costs[u, n]
            if end_cost < best[mask, 1]:
                best[mask, 1] = end_cost
                last[mask, 1] = i
            for j in range(n):
                bit = 1 << j
                if mask & bit:
                    continue
                steps = elapsed[mask, i] + duration[u, j]
                opt = v + costs[u, j] + trade * steps
                for k in range(len(cutoffs)):
                    if steps > cutoffs[k]:
                        opt += drops[k]
                if opt < cost[mask | bit, j]:
                    cost[mask | bit, j] = opt
                    elapsed[mask | bit, j] = steps
                    previous[mask | bit, j] = i
    return best, last, previous


def _unpack(mask, mode, stops, label):
    _, last, prev = label
    u = int(last[mask, mode])
    result = []
    while mask:
        result.append(stops[u])
        u, mask = int(prev[mask, u]), mask ^ (1 << u)
    return result[::-1]


def _metrics(plan, jobs, pace, toll, interior):
    m = plan.mm
    old = plan.occ
    prize = set(m.wm_super_targets)
    stations = plan.supply.keys() - old
    gates = (prize | plan.wm.keys()) - old
    live = {u for u in m.G if u not in old and m.ev_ratio[u] >= plan.bucket - 1.0e-8}
    entry = {}
    for v in m.G:
        if v in old:
            entry[v] = toll
        elif v in gates:
            entry[v] = inf
        elif v in plan.camps or v in m.merchants:
            entry[v] = 0.2
        else:
            loss = max(0.0, m.post_cost[v] - m.base_exp[v] / plan.bucket)
            degree = sum(u in live for u in plan.nb[v])
            entry[v] = max(0.05, pace + loss + interior * max(0, degree - 3))
    cost, duration = {}, {}
    for src in jobs:
        u = src
        if src in stations:
            path = m.supply_best_chains.get(src, ())
            if path and old.isdisjoint(path):
                u = path[-1]
        dist = {u: 0.0}
        time = {u: 0}
        q = [(0.0, u)]
        while q:
            d, v = heappop(q)
            if d != dist[v]:
                continue
            for w in plan.nb[v]:
                p = d + entry[w]
                if p < dist.get(w, inf):
                    dist[w] = p
                    time[w] = time[v] + (w not in old)
                    heappush(q, (p, w))
            if v in plan.port:
                w = plan.port[v]
                if d < dist.get(w, inf):
                    dist[w] = d
                    time[w] = time[v]
                    heappush(q, (d, w))
        cost[src], duration[src] = {}, {}
        for target in jobs:
            v = target
            if target in gates:
                v = min(plan.nb[target], key=lambda w: dist.get(w, inf))
            cost[src][target] = dist.get(v, inf)
            duration[src][target] = time.get(v, 1e10)
    return cost, duration


def districts(
    sim, *, pace=3.0, toll=10.0, interior=0.4, trade=0.085, keep=12, deadline=1.0
):
    """Build balanced district assignments, varying which runner ends by merit."""
    if pace <= 0 or toll < 0 or trade < 0 or deadline < 0:
        raise ValueError(
            "Expected positive pace and nonnegative travel and deadline prices"
        )
    m = sim.mm
    crews = [
        t.team_id for t in sim.s.teams if t.unlocked and not sim.team_has_wm(t.team_id)
    ]
    old = sim.s.occupied_tiles
    towers = sorted(set(dict(m.wm_towers)) - old)
    stops = sorted(set(m.camps) - old)
    if (
        keep <= 0
        or not sim.eng.has_bagua(sim.s)
        or len(crews) != 2
        or len(towers) != 1
        or not 0 < len(stops) <= 15
    ):
        return
    plan = _Macro(sim, 20)
    n = len(stops)
    (tower,) = towers
    starts = [plan.pos(t) for t in crews]
    stations = plan.supply.keys() - old
    rewards = {v for v in plan.high if not plan.open(v)}
    tasks = sorted(stations | rewards)
    nodes = stops + [tower] + starts + tasks
    cost, duration = _metrics(plan, nodes, pace, toll, interior)
    prices = np.array([[cost[u][v] for v in nodes] for u in nodes])
    times = np.array([[duration[u][v] for v in nodes] for u in nodes])
    recovery = m.d.season["daily_action_recovery"]
    cliffs = [
        end for _, _, end, _ in m.camp_stages if sim.s.day <= end < m.playable_days
    ]
    drops = (
        np.array([m.eng.camp_food(d) - m.eng.camp_food(d + 1) for d in cliffs])
        * deadline
    )
    limits = [
        np.array(
            [sim.team_ap_avail(t) + recovery * (end - sim.s.day) for end in cliffs]
        )
        for t in crews
    ]
    labels = [
        _camp_labels(prices, times, n, n + 1 + i, limits[i], drops, trade)
        for i in range(2)
    ]
    full = (1 << n) - 1
    alternatives = []
    for sink in (0, 1):
        values = labels[0][0][:, 1 - sink] + labels[1][0][::-1, sink]
        for mask in np.argsort(values)[: max(26, keep * 5)]:
            if values[mask] >= 1e19:
                continue
            trails = [
                [
                    starts[i],
                    *_unpack(int(mask) ^ (full * i), int(i == sink), stops, labels[i]),
                ]
                for i in (0, 1)
            ]
            trails[sink].append(tower)
            for order in (tasks, tasks[::-1]):
                routes = [p.copy() for p in trails]
                price = values[mask]
                for v in order:
                    options = []
                    for i, p in enumerate(routes):
                        elapsed = 0
                        for j in range(1, len(p)):
                            a, b = p[j - 1 : j + 1]
                            extra = cost[a][v] + cost[v][b] - cost[a][b]
                            dt = (
                                duration[a][v]
                                + duration[v][b]
                                - duration[a][b]
                                + plan.supply.get(v, 0)
                            )
                            pending = sum(q in plan.camps for q in p[j:])
                            extra += max(0.0, dt) * pending * trade
                            if pending and len(cliffs) > 1 and elapsed < limits[i][1]:
                                extra += max(0.0, dt) * min(pending, 2) * 0.42
                            options.append((extra, i, j))
                            elapsed += duration[a][b] + plan.supply.get(b, 0)
                        if i != sink:
                            options.append((cost[p[-1]][v], i, len(p)))
                    extra, i, j = min(options)
                    routes[i].insert(j, v)
                    price += extra
                alternatives.append((float(price), sink, int(mask), routes))
    used = set()
    for price, sink, mask, routes in sorted(alternatives):
        if (sink, mask) in used:
            continue
        used.add((sink, mask))
        yield (
            {t: p[1:] for t, p in zip(crews, routes)},
            {"sink": crews[sink], "mask": mask, "district_estimate": price},
        )
        if len(used) >= keep:
            return


def _road_prices(plan, pace, interior, toll):
    m = plan.mm
    old = plan.occ
    high = {u for u in m.G if u not in old and m.ev_ratio[u] >= plan.bucket - 1.0e-8}
    entry = {}
    for v in m.G:
        if v in old:
            entry[v] = toll
        elif v in plan.high or v in plan.wm or v in plan.supply:
            entry[v] = inf
        elif v in plan.camps or v in m.merchants:
            entry[v] = 0.12
        else:
            loss = max(0.0, m.post_cost[v] - m.base_exp[v] / plan.bucket)
            degree = sum(u in high for u in plan.nb[v])
            touch = sum(u in old for u in plan.nb[v])
            entry[v] = max(
                0.25,
                pace + loss + interior * (max(0, degree - 3) - 0.55 * min(2, touch)),
            )
    return entry


def _via_merchants(plan, src, costs, goals, baseline, path, weight):
    """Reconsider one profitable side stop before leaving a corridor.

    The reverse search charges the vertex being left. This matters next to
    fixed portals, where hopping is free and walking onto a pad is not.
    """
    if not weight or baseline == inf or not path:
        return path
    old = plan.occ
    candidates = set(plan.mm.merchants) - old
    if not candidates or any(v in candidates for _, v, _ in path):
        return path
    forward = plan._dijkstra(src, costs, 0.01)
    backward = {v: 0.0 for v in goals}
    queue = [(0.0, v) for v in sorted(goals)]
    while queue:
        d, v = heappop(queue)
        if d != backward[v]:
            continue
        hop = d + costs[v]
        for u in plan.nb[v]:
            if hop < backward.get(u, inf):
                backward[u] = hop
                heappush(queue, (hop, u))
        if v in plan.port:
            u = plan.port[v]
            if d + 0.01 < backward.get(u, inf):
                backward[u] = d + 0.01
                heappush(queue, (d + 0.01, u))
    best = baseline
    goal = None
    for v in sorted(candidates):
        gain = plan.mm.base_exp[v] / plan.bucket - plan.mm.post_cost[v]
        degree = sum(
            u not in old and plan.mm.ev_ratio[u] >= plan.bucket for u in plan.nb[v]
        )
        # A merchant between multiple productive cells is often free on
        # the eventual sweep. Prefer capturing isolated merchants now.
        advantage = weight * max(0.0, gain) / (1.0 + 0.7 * degree)
        detour = forward.get(v, inf) + backward.get(v, inf) - advantage
        if detour < best:
            best = detour
            goal = v
    if goal is None:
        return path
    _, first = plan._dijkstra(src, costs, 0.01, {goal})
    return first or path


def pave_districts(
    sim,
    jobs,
    *,
    pace=3.0,
    interior=0.6,
    toll=10.0,
    priority=1.0,
    rush=0.0,
    mid_rush=0.0,
    price_ports=None,
    merchants=0.0,
    foreign=None,
    reprice=None,
    rank_job=None,
):
    """Lay corridors from the two free crews. Approach the reserved tower last."""
    if toll < 0 or (price_ports is not None and price_ports < 0):
        raise ValueError("Expected nonnegative occupied and portal prices")
    s = sim.clone()
    plan = _Macro(s, 20)
    m = plan.mm
    gates = plan.high | plan.wm.keys()
    ptr = {t: 0 for t in jobs}
    paths = {t: [] for t in jobs}
    n = 0
    while s.s.day < m.playable_days and n < len(m.G) * 2:
        n += 1
        order = []
        for t, p in jobs.items():
            while ptr[t] < len(p):
                v = p[ptr[t]]
                if v in plan.wm:
                    if plan.pos(t) not in plan.nb[v]:
                        break
                elif not plan._is_job_done(v):
                    break
                ptr[t] += 1
                paths[t] = []
            if ptr[t] >= len(p) and not s.team_has_supply(t):
                continue
            after = p[ptr[t] :]
            camp = next(
                (u for u in after if u in plan.camps and u not in plan.occ), None
            )
            steps = 100 if camp is None else plan._dist(plan.pos(t)).get(camp, 100)
            rank = priority * steps - s.team_ap_avail(t)
            if camp is not None and rush and s.s.day <= m.s1_end:
                rank = (
                    (0 if ptr[t] == 0 else 1) * 1000 + steps - 0.1 * s.team_ap_avail(t)
                )
            elif camp is not None and s.s.day in (m.s1_end, m.s2_end):
                rank = steps - 0.1 * s.team_ap_avail(t)
            if rank_job is not None:
                rank = rank_job(plan, t, after, rank)
            order.append((rank, t))
        if not order:
            return s
        for _, t in sorted(order):
            if s.team_ap_avail(t) <= 0:
                continue
            p = jobs[t]
            target = p[ptr[t]] if ptr[t] < len(p) else None
            if s.team_has_supply(t):
                v = plan._supply_chain(t, target)
                if v is None:
                    return
                paths[t] = [(plan.pos(t), v, False)]
            elif not paths[t]:
                speed = (
                    rush
                    if s.s.day <= m.s1_end
                    else (mid_rush if s.s.day <= m.s2_end else 0.0)
                )
                fee = merchants
                if foreign and m.mg.component_of[plan.pos(t)] != m.start_comp:
                    delay, crossing, fee = foreign
                    if crossing < 0:
                        raise ValueError("Expected nonnegative price for a crossing")
                    entry = _road_prices(plan, delay + speed, interior, crossing)
                else:
                    entry = _road_prices(plan, pace + speed, interior, toll)
                if price_ports is not None:
                    for u in plan.port.keys() - plan.occ:
                        entry[u] = m.post_cost[u] * price_ports + 0.2
                if reprice is not None:
                    reprice(plan, t, target, entry)
                if target not in gates:
                    entry[target] = 0.05
                goals = set(plan.nb[target]) if target in gates else {target}
                cost, paths[t] = plan._dijkstra(plan.pos(t), entry, 0.01, goals)
                if fee:
                    paths[t] = _via_merchants(
                        plan, plan.pos(t), entry, goals, cost, paths[t], fee
                    )
                if not paths[t]:
                    return
            path = paths[t]
            if target in plan.wm and all(
                v in plan.occ and not jump for _, v, jump in path
            ):
                if s.move_to_occupied(t, path[-1][1], wait_days_if_needed=False):
                    paths[t] = []
                    break
            else:
                ok, count = plan._act(t, path)
                if ok:
                    paths[t] = path[count:]
                    break
        else:
            s.end_day()


def connect_merchants(sim, jobs, *, max_add=6, range_limit=5, price=0.6):
    """Insert merchant visits across districts, scoring trips jointly.

    A merchant near a trail's final stop may make a good open endpoint.
    Keep the merit approach last. Discount side stops that would be easy
    to collect on a separate sweep through the high-level component.
    """
    m = sim.mm
    plan = _Macro(sim, 20)
    old = plan.occ
    towers = plan.wm.keys() - old
    stations = plan.supply.keys() - old
    free = set(m.merchants) - old
    paths = {t: [plan.pos(t), *p] for t, p in jobs.items()}

    # Use the ordinary graph in this pass to avoid proposing additional
    # portal crossings just to collect an optional merchant.
    def distance(a, b):
        return m.bfs_dist(a).get(b, inf)

    nodes = {u for p in paths.values() for u in p}
    free = {
        u for u in free - nodes if min(distance(v, u) for v in nodes) <= range_limit
    }
    high = {
        u
        for u in m.G
        if u not in old and m.ev_ratio[u] > plan.bucket + 1e-8 and u not in free
    }
    for _ in range(max_add):
        best = None
        for v in sorted(free):
            gain = m.base_exp[v] / plan.bucket - m.post_cost[v]
            linked = sum(u in high for u in plan.nb[v])
            prize = gain * price / (1.0 + linked)
            for t, p in paths.items():
                for j in range(1, len(p) + int(p[-1] not in towers)):
                    a, b = p[j - 1], p[j] if j < len(p) else None
                    if a in stations:
                        continue
                    if b is None:
                        detour = distance(a, v)
                    else:
                        before = distance(a, b)
                        if before == inf:
                            continue
                        detour = distance(a, v) + distance(v, b) - before
                    if detour > range_limit:
                        continue
                    urgency = min(4, sum(u in plan.camps for u in p[j:]))
                    score = detour * (5 + urgency) - prize
                    option = score, v, t, j
                    if best is None or option < best:
                        best = option
        if best is None or best[0] >= 0:
            break
        _, v, t, j = best
        paths[t].insert(j, v)
        free.remove(v)
    return {t: p[1:] for t, p in paths.items()}


def district_portfolio(s, *, keep=4, variants=3):
    """Solve region and merchant alternatives on this in-process opening.

    Each proposed split is re-evaluated in the live engine including both
    merit carriers. The yielded states are ready for a full sweep.
    """
    from solver.macro.access_tours import _pave
    from solver.macro.sector import execute_live_coupled_wm_harvest
    from solver.sweep.global_milp import macro_inventory

    if variants <= 0 or keep <= 0:
        return
    used = set()
    for jobs, info in districts(
        s, pace=3.0, toll=9, interior=0.4, trade=0.07, keep=keep
    ):
        alternatives = (
            connect_merchants(s, jobs, max_add=3, range_limit=3, price=0.5),
            jobs,
            connect_merchants(s, jobs, max_add=8, range_limit=4, price=0.65),
        )
        for variant, p in enumerate(alternatives[:variants]):
            key = tuple((t, tuple(q)) for t, q in p.items())
            if key in used:
                continue
            used.add(key)
            b = _pave(s, p, 1.0, 1.0, 8, 1)
            if b is None or not execute_live_coupled_wm_harvest(
                b, allow_l5_bridge=True
            ):
                continue
            if macro_inventory(b)["sweep_eligible"]:
                yield b, info | {"variant": variant, "jobs": p}


def shift_late_camps(start, paved, jobs, *, keep=3):
    """Offer a late camp to a crew finishing earlier near that camp.

    The input is a live itinerary generated in the same search. This mutates
    neither the session nor its orders. Each new assignment needs a replay.
    """
    from solver.macro.calendar import _itineraries

    m = start.mm
    recovery = m.d.season["daily_action_recovery"]
    events = _itineraries(paved, start, len(start.lines))
    cliffs = [
        end for _, _, end, _ in m.camp_stages if start.s.day <= end < m.playable_days
    ]
    options = []
    for actor, path in jobs.items():
        for event in events[actor]:
            u = event.tile
            if u not in m.camps or u not in path:
                continue
            for other, trail in jobs.items():
                if other == actor or not trail or not events[other]:
                    continue
                if trail[-1] in dict(m.wm_towers):
                    continue
                last = events[other][-1]
                steps = m.bfs_dist(last.tile).get(u, inf)
                for day in cliffs:
                    capacity = (
                        m.d.season["max_action_storage"] + (day - last.day) * recovery
                    )
                    if last.day <= day < event.day and steps <= capacity:
                        gain = m.eng.camp_food(day) - m.eng.camp_food(event.day)
                        options.append((steps - gain, actor, other, u))
    seen = set()
    for _, actor, other, u in sorted(options):
        if len(seen) >= keep:
            return
        if (other, u) in seen:
            continue
        seen.add((other, u))
        proposed = {t: list(path) for t, path in jobs.items()}
        proposed[actor].remove(u)
        proposed[other].append(u)
        yield proposed, {"camp": u, "previous": actor, "runner": other}
