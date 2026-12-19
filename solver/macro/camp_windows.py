"""Select camp walks for two disconnected crews with one shared food account."""

from __future__ import annotations

from heapq import heappop, heappush
from itertools import product
from math import inf

from solver.opening.junction import _execute


def _steps(m, origin, dest, paid, urgency, incentive, *, slack=8):
    """Price landing a merchant between two positions without negative cycles.

    Use a forward and a backward shortest-path tree with nonnegative costs.
    A merchant can be inserted once, after both trees have been computed.
    Charge a revisited vertex on the final schedule as owned territory.
    """
    left = m.bfs_dist(origin)
    if dest not in left:
        return
    right = m.bfs_dist(dest)
    blocked = (
        (
            set(m.portals)
            | set(m.camps)
            | set(m.wm_super_targets)
            | dict(m.supply_towers + m.wm_towers).keys()
        )
        - paid
        - {dest}
    )
    cap = left[dest] + slack
    region = {u for u, d in left.items() if d + right[u] <= cap} - blocked
    fees = {}
    for u in region:
        if u in paid:
            fees[u] = m.eng._bagua_move_occ * (1 + urgency)
        else:
            diff = max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
            fees[u] = diff + urgency * m.post_cost[u] + 0.035

    def labels(source, backward):
        costs = {source: 0.0}
        prev = {}
        queue = [(0.0, source)]
        while queue:
            d, u = heappop(queue)
            if costs[u] != d:
                continue
            for v in m.G[u]:
                if v not in region:
                    continue
                alt = d + fees[u if backward else v]
                if alt < costs.get(v, inf) - 1e-7:
                    costs[v] = alt
                    prev[v] = u
                    heappush(queue, (alt, v))
        return costs, prev

    f, forward = labels(origin, False)
    if dest not in f:
        return
    z, back = labels(dest, True)
    options = [(f[dest], dest)]
    for v in (set(m.merchants) & f.keys() & z.keys()) - paid:
        detour = (
            f[v]
            + z[v]
            - incentive * (m.base_exp[v] / m.marginal_ev_cutoff - m.post_cost[v])
        )
        if detour <= f[dest] + 0.001:
            options.append((detour, v))
    for _, v in sorted(options)[:4]:
        if v not in z:
            continue
        seq = [v]
        while seq[-1] != origin:
            seq.append(forward[seq[-1]])
        seq.reverse()
        while seq[-1] != dest:
            seq.append(back[seq[-1]])
        if dest in seq[:-1]:
            continue
        yield tuple(dict.fromkeys(u for u in seq if u not in paid))


def _camp_paths(s, crew, targets, *, island=False):
    """Include continuations on fresh ground that miss one camp tier."""
    m = s.mm
    pos = s.s.team(crew).tile_id
    prior = s.s.occupied_tiles
    active = [()]
    for goal in targets:
        best = {}
        for p in active:
            paid = prior | set(p)
            origin = p[-1] if p else pos
            if goal in paid:
                best[p] = 0
                continue
            rates = (0.0, 0.028, 0.065, 0.17) if island else (0.0, 0.035, 0.095, 0.6)
            for rate in rates:
                for lane in _steps(m, origin, goal, paid, rate, 0.8):
                    route = p + lane
                    if route in best:
                        continue
                    best[route] = len(route)
        if not best:
            return
        active = sorted(best, key=lambda r: (best[r], r))[:20]
    yield from active


def first_period(s, *, late=False):
    """Cross the two sets of early paths and test their action and food clocks."""
    m = s.mm
    idle = [crew for crew in s.s.teams if not s.team_has_wm(crew.team_id)]
    if len(idle) != 2:
        return
    camps = set(m.camps) - s.s.occupied_tiles
    pairs = []
    for crew in idle:
        pos = crew.tile_id
        comp = m.mg.component_of[pos]
        away = comp != m.start_comp
        eligible = sorted(
            camps & m.comp_nodes[comp], key=lambda u: (m.bfs_dist(pos)[u], u)
        )
        targets = eligible[: 2 if away else 1]
        if not targets:
            return
        paths = list(_camp_paths(s, crew.team_id, targets, island=away))
        pairs.append((crew.team_id, paths))
    (t, p), (u, q) = pairs
    seen = set()
    for (left, right), lead in product(product(p, q), (t, u)):
        b = s.clone()
        if not _execute(b, {t: left, u: right}, m.s1_end + (3 if late else 0), lead):
            continue
        key = (frozenset(b.s.occupied_tiles), b.s.food, b.camp_food_gained, b.s.day)
        if key in seen:
            continue
        seen.add(key)
        yield (
            b,
            {
                "food": b.s.food,
                "day": b.s.day,
                "camp": b.camp_food_gained,
                "orders": {t: left, u: right},
                "first": lead,
            },
        )
