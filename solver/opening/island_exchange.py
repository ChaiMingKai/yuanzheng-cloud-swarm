"""Use the charged landing crew as a third dispatcher on the island.

Construct two independent arms from a live day-one purchase. For each
orientation of the reward chain, the island pioneer or the carrier takes
a camp, a market, or a corridor of new hexes. Their relative advantage
depends on the actual old territory. A reversed charged walk is legal only
if every intermediate first visit has already been paid for or budgeted.
"""

from __future__ import annotations

from itertools import permutations
from time import perf_counter

import networkx as nx

from solver.macro.fringe_roads import return_paths
from solver.macro.road_network import merchant_debt
from solver.opening.junction import _execute
from solver.opening.time_network import Atlas, JointClock, births, frames
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def launches(initial, paths, limit):
    m = initial.mm
    order = tuple(u for u in paths["award"] if u in m.badge_bosses)
    seen = set()
    for lead in (1, 2):
        b = initial.clone()
        if not _execute(b, {1: paths["land"], 2: paths["ocean"]}, m.s1_end + 1, lead):
            continue
        for seq in (order, order[::-1]):
            s = b.clone()
            if not s.scroll_and_resolve(1, seq[0]):
                continue
            if not all(s.move_and_resolve(1, v) for v in seq[1:]):
                continue
            key = (
                s.s.food,
                s.s.day,
                s.s.team(1).tile_id,
                s.s.team(2).tile_id,
                tuple(t.action_times for t in s.s.teams),
            )
            if key in seen:
                continue
            seen.add(key)
            if s.eng.has_bagua(s.s) and s.s.day <= limit:
                yield s, lead, seq


def travel(m, initial, origin, goals, *, cap=0, permit=False):
    """Build roads using labels for recharge expenditure on each current path."""
    labels = [([origin], set(initial), 0, 0)]
    permitted = set(m.bfs_dist(origin)) - set(m.portals)
    near = m.G.subgraph(permitted)
    for goal in goals:
        items = {}
        for prefix, old, spent, paid in labels:
            for price in (
                (0.05, 2.5, 5.5, 8.1, 12.0, 80.0) if not cap else (6.5, 11, 26, 65)
            ):

                def fee(a, b, edge, price=price, old=old, goal=goal):
                    if b in old:
                        return 8.0
                    if b in m.camps and b != goal:
                        return 999.0
                    return price if b not in m.merchants or not permit else 0.18

                lane = nx.shortest_path(near, prefix[-1], goal, weight=fee)[1:]
                fresh = set(lane) - old
                if cap and spent + len(fresh) > cap:
                    continue
                if (set(m.camps) & fresh) - {goal}:
                    continue
                merged = prefix + lane
                items[tuple(merged)] = (
                    merged,
                    old | fresh,
                    spent + len(fresh),
                    paid + len(lane) - len(fresh),
                )
        labels = list(items.values())
    yield from labels


def offers(s, paths, mode):
    """Assign one excursion to the carrier and return the other crew to land."""
    m = s.mm
    home = set(m.bfs_dist(m.start_tile))
    away = set(m.G) - home
    base = s.s.occupied_tiles
    reserve = s.team_wm_remaining(1) - 2
    camps = (set(m.camps) & away) - base
    shops = (set(m.merchants) & away) - base
    if reserve <= 0 or not camps:
        return
    p = s.s.team(2).tile_id
    launch = s.s.team(1).tile_id
    # A short business branch may be preferable to losing a charge at a camp.
    batches = [(c,) for c in sorted(camps | shops)]
    for u in sorted(away - base - set(m.portals) - shops - camps):
        if m.bfs_dist(launch)[u] <= reserve and m.bfs_dist(p)[u] <= 5:
            batches.append((u,))
    offers = []
    for roles in batches:
        if mode == "camps" and roles[0] not in camps:
            continue
        if mode == "market" and roles[0] not in shops:
            continue
        for paid, claim, n, steps in travel(m, base, launch, roles, cap=reserve):
            if not n:
                continue
            remain = camps - claim
            if not remain:
                continue
            for way in permutations(sorted(remain)):
                for move, used, visits, again in travel(m, claim, p, way, permit=True):
                    if visits > 17 or len(move) > 52:
                        continue
                    found = claim - base
                    tax = sum(m.max_normal_wm - m.wm_bonus[u] for u in found)
                    problem = (
                        (steps + again) * 8
                        + tax / m.marginal_ev_cutoff
                        - 50 * len(used & shops)
                    )
                    offers.append((problem, paid, move, roles))
    seen = set()
    for _, paid, move, roles in sorted(offers)[:20]:
        for priority in (1, 2, 0):
            z = s.clone()
            if not _execute(
                z, {0: paths["home"], 2: move, 1: paid}, m.s1_end + 1, priority
            ):
                continue
            if z.team_wm_remaining(1) < 2 or z.team_wm_remaining(
                1
            ) == s.team_wm_remaining(1):
                continue
            if not camps <= z.s.occupied_tiles:
                continue
            signature = (
                z.s.food,
                z.s.day,
                frozenset(z.s.occupied_tiles),
                tuple((t.tile_id, t.action_times) for t in z.s.teams),
                z.wm_gained,
                z.team_wm_remaining(1),
            )
            if signature in seen:
                continue
            seen.add(signature)
            z._badge_frontier = s
            yield z, roles, priority


def departures(m, parts, seed, log):
    start = perf_counter()
    atlas = Atlas(m)
    home = set(m.bfs_dist(m.start_tile))
    far = set(m.G) - home
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    allowed = []
    for (pos, gate, delay), s in births(m):
        if delay is None:
            continue
        key = (
            min(m.bfs_dist(gate)[v] for v in home & m.badge_set),
            m.bfs_dist(pos[0])[delay],
        )
        allowed.append((key, gate, delay, s))
    if not allowed:
        return
    _, gate, _, initial = min(allowed, key=lambda p: p[0])
    candidates = []
    visited = set()
    mode = "camps" if "camps" in parts else "market" if "market" in parts else "open"
    for i in range(6):
        pack = next(
            frames(
                initial,
                atlas,
                home_rank=int(i != 4),
                scout="scout" in parts,
                simple=True,
            )
        )
        graph = JointClock(initial, atlas, pack)
        if not graph.build(
            seed + 235 * i,
            mode="shared" if i % 2 else "open",
            market=True,
            width=(2, 3, 2, 3, 3, 4)[i],
            axis=1 if i % 2 else -1,
        ):
            continue
        if i in (1, 4, 5):
            graph.add_shops(distance=1, local=i == 5)
        graph.price(
            seed + 71 * i,
            rush=(0.006, 0.015, 0.046, 0.06, 0.01, 0.043)[i],
            merchant=0.56 if i % 2 else 0.88,
            room=130,
            bulk=0.15,
            bonus=0,
        )
        paths, desc = graph.fit(12, seed + 17 * i, linear=True)
        if not paths:
            continue
        for s, lead, sequence in launches(initial, paths, m.s1_end):
            for z, role, who in offers(s, paths, mode):
                k = (
                    z.s.food,
                    z.s.day,
                    frozenset(z.s.occupied_tiles),
                    tuple(t.tile_id for t in z.s.teams),
                    z.wm_gained,
                )
                if k in visited:
                    continue
                visited.add(k)
                if len(set(m.camps) & z.s.occupied_tiles) < 4:
                    continue
                pending = (set(m.merchants) & far) - z.s.occupied_tiles
                target = pack.back[-1]
                boats = list(return_paths(z, 2, target, direct=True))
                prices = []
                for row, paid, taken in boats:
                    ap = (
                        z.team_ap_avail(2)
                        + (m.s2_end - z.s.day) * m.d.season["daily_action_recovery"]
                    )
                    missing = pending - set(row)
                    prices.append(
                        (
                            paid * m.eng._bagua_move_occ
                            + 51 * len(missing)
                            + max(0, 38 + taken - ap) * 10,
                            paid,
                            taken,
                        )
                    )
                if not prices:
                    continue
                cost, walk, ap = min(prices)
                payout = 50 * max(0, z.s.day - m.s1_end)
                early = max(0, 11 - z.team_ap_avail(0)) * 3.75
                score = portfolio_estimate(z, ledger) - m.marginal_ev_cutoff * (
                    cost + merchant_debt(z) + early + payout
                )
                description = {
                    "gate": gate,
                    "number": i,
                    "camps": z.camp_food_gained,
                    "lead": lead,
                    "charged": sequence,
                    "branch": role,
                    "priority": who,
                    "date": s.s.day,
                    "turn": z.s.day,
                    "left": z.s.food,
                    "otm": z.total_otm,
                    "bonus": z.wm_gained,
                    "reserve": z.team_wm_remaining(1),
                    "missing": sorted(pending),
                    "paid": walk,
                    "ap": ap,
                    "locations": [t.tile_id for t in z.s.teams],
                    "estimate": round(score, 2),
                }
                candidates.append((score, z, description))
        log("exchange", i, len(candidates), round(perf_counter() - start, 2))
    for rank, z, desc in sorted(candidates, key=lambda e: -e[0]):
        legalize_opening(z)
        log("handover", desc)
        yield rank, z, desc
