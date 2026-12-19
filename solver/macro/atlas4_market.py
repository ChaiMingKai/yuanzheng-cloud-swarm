"""Price coastal trades jointly with the first camp and island crossing."""

from __future__ import annotations

from heapq import heappop, heappush
from math import inf

from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import portfolio_estimate


def first_market_paths(s, t, camp, *, shops=7):
    """Enumerate merchant subsets with several prices for spending food early.

    Limit the area by detour from the shortest distance to this camp. A label
    at a tile includes all trades so far. Distinct food shadow prices keep both
    fresh conquests and cheap returns along already cleared land. Repeated
    tiles are allowed only if a new trade was made in between.
    """
    m = s.mm
    paid = s.s.occupied_tiles
    origin = s.s.team(t).tile_id
    start = m.bfs_dist(origin)
    goal = m.bfs_dist(camp)
    if camp not in start or camp in paid:
        return
    banned = (
        (
            set(m.badges)
            | set(m.wm_super_targets)
            | set(dict(m.wm_towers + m.supply_towers))
            | set(m.portals)
            | set(m.camps)
        )
        - paid
        - {camp}
    )
    fees = {}
    for v, j in start.items():
        if v not in banned and j + goal[v] <= start[camp] + 10:
            fees[v] = max(0.0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff)
    picks = sorted(
        (set(m.merchants) - paid) & fees.keys(),
        key=lambda v: (start[v] + goal[v], -fees[v], v),
    )[:shops]
    bits = {v: 1 << i for i, v in enumerate(picks)}
    actions = (
        s.team_ap_avail(t) + (m.s1_end - s.s.day) * m.d.season["daily_action_recovery"]
    )
    max_food = s.s.food + (m.s1_end - s.s.day) * m.d.level_row(s.s.level)["daily_food"]
    walk = m.eng._bagua_move_occ
    seen = set()
    for price in (0.0, 0.03, 0.12, 0.3, 1.0):
        dist = {(origin, 0): 0.0}
        queue = [(0.0, origin, 0, 0, 0, (origin,))]
        while queue:
            cost, u, mask, ap, spent, path = heappop(queue)
            if cost != dist[u, mask]:
                continue
            if u == camp:
                fresh = tuple(dict.fromkeys(v for v in path if v not in paid))
                if fresh not in seen:
                    seen.add(fresh)
                    yield (
                        fresh,
                        {
                            "price": price,
                            "shops": [v for v in fresh if v in bits],
                            "food": spent,
                            "actions": ap,
                        },
                    )
                continue
            for v in m.G[u]:
                if v not in fees:
                    continue
                old = v in paid or v in path
                pay = walk if old else m.post_cost[v]
                steps = ap + int(not old)
                if steps > actions or spent + pay > max_food:
                    continue
                covered = mask | bits.get(v, 0)
                alt = cost + (walk if old else fees[v] + 0.08) + pay * price
                if alt >= dist.get((v, covered), inf):
                    continue
                dist[v, covered] = alt
                heappush(queue, (alt, v, covered, steps, spent + pay, path + (v,)))


def departures(s, jobs, ledger, *, keep=5, log=None):
    """Find first-camp routes with a joint budget across the two free crews."""
    m = s.mm
    home = [t for t in jobs if m.mg.component_of[s.s.team(t).tile_id] == m.start_comp]
    remote = [t for t in jobs if t not in home]
    if len(home) != 1 or len(remote) != 1:
        return
    a, b = home[0], remote[0]
    camps = set(m.camps) - s.s.occupied_tiles
    first = {}
    for t in (a, b):
        d = m.bfs_dist(s.s.team(t).tile_id)
        eligible = [v for v in jobs[t] if v in camps and v in d]
        if not eligible:
            return
        first[t] = min(eligible, key=lambda v: (d[v], v))
    shore = pave_districts(
        s, {b: [first[b]]}, pace=0.5, toll=8.0, interior=0.0, rush=8.0, merchants=0.1
    )
    if shore is None or shore.s.day > m.s1_end:
        return
    options = []
    best = {}
    for lane, meta in first_market_paths(shore, a, first[a]):
        trial = shore.clone()
        if (
            not all(trial.move_and_resolve(a, v) for v in lane)
            or trial.s.day > m.s1_end
        ):
            continue
        key = tuple(sorted(meta["shops"]))
        # Ranking only. Give isolated stores a share of their profit now,
        # because a return over these same cells is costly during the sweep.
        gain = sum(m.base_exp[v] - m.post_cost[v] * m.marginal_ev_cutoff for v in key)
        value = portfolio_estimate(trial, ledger) + 0.54 * gain
        if key not in best or best[key][0] < value:
            best[key] = (value, trial, meta)
        options.append((value, trial, meta))
    if not options:
        return
    ordered = sorted(best.values(), key=lambda p: -p[0])
    fastest = max(options, key=lambda p: p[1].s.food)
    cheapest = min(options, key=lambda p: (p[1].total_otm, -p[0]))
    seen = set()
    if log:
        log("markets", len(options), len(ordered), "camp", first)
    for score, trial, meta in (ordered[0], cheapest, fastest, *ordered[1:]):
        key = frozenset(trial.s.occupied_tiles)
        if key in seen:
            continue
        seen.add(key)
        if log:
            log("departure", round(score, 2), trial.total_otm, trial.s.food, meta)
        yield trial, meta | {"opening_otm": trial.total_otm, "remaining": trial.s.food}
        if len(seen) >= keep:
            break
