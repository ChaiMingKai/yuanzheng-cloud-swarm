"""Joint pricing of two paving walks, a merit tour and the first camp deadlines.

Generate a new tree for each set of shadow prices. Every partial tree carries
the set of destinations on its far side. That cut tells us whether a paver
returns, whether a second paver must cross, and how often a subsequent merit
tour would cross the edge. Search uses the prices only to propose structures.
The season engine decides all real movements and rewards.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise, permutations
from random import Random

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from solver.opening.junction import _trails
from solver.opening.planner import _run_day1_relay


@dataclass(frozen=True)
class WalkBid:
    """The flight index skips a merit leg in the price model.

    Use -1 to charge every leg or -2 to fly a second paver onto a fork.
    Actual scroll use is enumerated again after the crew split.
    """

    tower: int
    terminal: int
    bosses: tuple[int, ...]
    flight: int
    repeat: float = 1.0
    camps: float = 8.0
    reserve: float = 4.0
    swift: int | None = None
    noise: float = 0.0
    seed: int = 0
    blocked_portals: tuple[int, ...] = ()


def _cut_charge(mask, sinks, transfers, bid, step):
    """Toll for traversing a rooted edge after its initial occupation."""
    downstream = (mask & sinks).bit_count()
    returns = abs(downstream - 1)
    if downstream == 2 and bid.flight == -2:
        returns = 0
    merit = sum(bool(mask & a) != bool(mask & b) for a, b in transfers)
    return (returns * bid.repeat + merit) * step


def priced_tree(m, bid):
    """Subset DP with source offsets implemented as one additional CSR row.

    Distinct ends of a portal are retained. Each has half of its acquisition
    cost, which is exact when the pair is activated. This is a proposal price
    only, including when a route merely visits one end.
    """
    leaves = {bid.tower, *bid.bosses, *m.badge_bosses}
    terminals = sorted(m.badge_set | leaves | ({bid.swift} if bid.swift else set()))
    if (
        len(terminals) > 11
        or bid.terminal not in terminals
        or bid.terminal == bid.tower
        or bid.tower not in dict(m.wm_towers)
        or set(terminals) - set(m.G)
        or set(bid.blocked_portals) - m.portals.keys()
    ):
        return
    mask_of = {u: 1 << i for i, u in enumerate(terminals)}
    sinks = mask_of[bid.tower] | mask_of[bid.terminal]
    transfers = [
        (mask_of[a], mask_of[b])
        for i, (a, b) in enumerate(zip((bid.tower, *bid.bosses), bid.bosses))
        if i != bid.flight
    ]
    blocked = set(m.wm_super_targets) | dict(m.wm_towers).keys() | dict(m.supply_towers).keys()
    blocked -= m.badge_set - leaves
    blocked.update(bid.blocked_portals)
    blocked.update(m.portals[u] for u in bid.blocked_portals)
    blocked.update(u for u in m.merchants if m.bfs_dist(m.start_tile).get(u, 999) < 6)
    tiles = sorted(set(m.G) - blocked)
    index = {u: i for i, u in enumerate(tiles)}
    if m.start_tile not in index:
        return
    rng = Random(bid.seed)

    def price(u):
        if u == m.start_tile:
            return 0.0
        if u in m.portals:
            return 0.5 * (m.pre_tax[u] + m.post_cost[u])
        if u in m.camps:
            return max(0.25, m.pre_tax[u] - bid.camps)
        loss = max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        return max(
            0.25,
            m.pre_tax[u]
            + loss
            + bid.reserve * (u in m.supply_reserved_tiles)
            + bid.noise * rng.uniform(-1, 1)
            - 0.18 * (6 - m.G.degree(u)),
        )

    weights = np.array([price(u) for u in tiles])
    n = len(tiles)
    step = m.eng._move_occupied
    hop = (
        m.max_normal_wm
        / m.marginal_ev_cutoff
        * m.eng.policy.fixed_teleport.strategic_buff_counts_consumed
    )
    dest = []
    ndx = [0]
    portal_links = []
    for u in tiles:
        for v in sorted((set(m.G[u]) | {m.portals.get(u)}) & index.keys()):
            if m.portals.get(u) == v:
                portal_links.append(len(dest))
            dest.append(index[v])
        ndx.append(len(dest))
    edge_count = len(dest)
    src = n
    dest.extend(range(n))
    ndx.append(len(dest))
    dest = np.array(dest, dtype=np.int32)
    adj = csr_matrix((np.zeros(len(dest)), dest, np.array(ndx, dtype=np.int32)), shape=(n + 1, n + 1))
    edge = weights[dest[:edge_count]]
    count = 1 << len(terminals)
    costs = np.full((count, n), np.inf)
    trace = np.zeros((count, n), np.int32)
    previous = {}
    for mask in range(1, count):
        dist = costs[mask]
        tr = trace[mask]
        if mask.bit_count() == 1:
            u = terminals[mask.bit_length() - 1]
            for v in m.G[u] if u in leaves else (u,):
                if v in index:
                    k = index[v]
                    dist[k] = weights[k]
        else:
            sub = (mask - 1) & mask
            while sub > (mask ^ sub):
                candidate = costs[sub] + costs[mask ^ sub] - weights
                take = candidate < dist
                tr[take] = sub
                np.minimum(candidate, dist, out=dist)
                sub = (sub - 1) & mask
        toll = _cut_charge(mask, sinks, transfers, bid, step)
        portal = _cut_charge(mask, sinks, transfers, bid, 1.0) - _cut_charge(mask, sinks, (), bid, 1.0)
        key = toll, portal
        if key not in previous:
            fees = edge + toll
            fees[portal_links] = edge[portal_links] + hop * portal
            previous[key] = fees
        adj.data[:edge_count] = previous[key]
        adj.data[edge_count:] = dist
        lengths, pred = dijkstra(adj, indices=src, return_predecessors=True)
        dist[:] = lengths[:n]
        move = (pred[:n] != src) & (pred[:n] >= 0)
        tr[move] = -(pred[:n][move] + 1)

    value = costs[-1, index[m.start_tile]]
    if not np.isfinite(value):
        return
    tree = nx.Graph()
    anchors = {}

    def visit(mask, u):
        while trace[mask, u] < 0:
            v = -1 - int(trace[mask, u])
            tree.add_edge(tiles[u], tiles[v])
            u = v
        a = int(trace[mask, u])
        if a:
            visit(a, u)
            visit(mask ^ a, u)
        else:
            anchors[terminals[mask.bit_length() - 1]] = tiles[u]

    visit(count - 1, index[m.start_tile])
    if not tree or not nx.is_tree(tree):
        return
    return tree, anchors, round(float(value), 2)


def bids(m, seed, rounds):
    """Rotate terminal assignments against the cost of subsequent merit legs."""
    if not m.badge_bosses or len(m.badge_bosses) > 6:
        return
    rng = Random(seed)
    camps = set(m.camps)
    normal = m.badge_set - set(m.badge_bosses)
    bosses = list(permutations(m.badge_bosses))
    for i in range(rounds):
        for tower, _ in m.wm_towers:
            d = m.bfs_dist(tower, True)
            tips = sorted(
                m.badge_set,
                key=lambda u: (
                    -d.get(u, 999),
                    min((m.bfs_dist(u, True).get(c, 999) for c in camps), default=0),
                    u,
                ),
            )
            for j in range(2):
                goal = tips[(2 * i + j) % len(tips)]
                if normal and i == 0 and j == 1:
                    goal = max(normal, key=lambda u: d.get(u, 999))
                flight = 0 if i == 0 else rng.choice((0, 0, 1, 2, -2, -1))

                def cost(order, i=i, tower=tower, flight=flight):
                    return sum(
                        m.bfs_dist(a, True).get(b, 999) + (rng.random() * 3 if i else 0)
                        for h, (a, b) in enumerate(zip((tower, *order), order))
                        if flight != h
                    )

                boss = min(bosses, key=cost)
                yield WalkBid(
                    tower,
                    goal,
                    boss,
                    flight,
                    repeat=(1.0, 1.75, 0.65, 1.3)[i % 4],
                    camps=(8.0, 20.0, 5.0)[i % 3],
                    reserve=(3.0, 8.0, 0.0)[i % 3],
                    noise=(0.0, 2.0, 4.0)[i % 3],
                    seed=seed + i,
                    swift=(
                        m.swift_towers[i % len(m.swift_towers)][0]
                        if i % 4 == 3 and m.swift_towers
                        else None
                    ),
                )


def dispatch(blank, walks, *, front, hold, jump, spawn_early=False):
    """Relay along the shared origin then split queues at a selectable cut."""
    m = blank.mm
    if (
        blank.purchased
        or blank.s.day != 1
        or blank.s.occupied_tiles != m.s0.occupied_tiles
        or len(m.d.teams["unlock_levels"]) < 3
        or m.playable_days < 2
    ):
        return
    from solver.opening.steiner_milp import _day1_unlock_amounts

    first, second = _day1_unlock_amounts(m)
    if m.purchase_exp < second or m.purchase_exp % 100:
        return
    sim = blank.clone()
    a, b = walks
    road = a if front == 0 else b
    if spawn_early:
        # Keep one birth closer to the first unvisited camp.
        for u in road[1 : 1 + max(0, sim.team_ap_avail(0) - 1)]:
            if not sim.move_and_resolve(0, u, wait_days_if_needed=False):
                return
        sim.buy_level(0, ((first - sim.s.exp + 99) // 100) * 100)
        for u in road:
            if u not in sim.s.occupied_tiles and not sim.move_and_resolve(
                1, u, wait_days_if_needed=False
            ):
                if sim.team_ap_avail(1) == 0:
                    sim.step_onto_frontier(1, u)
                break
        sim.buy_level(1, m.purchase_exp - sim.purchased)
        for u in road:
            if u not in sim.s.occupied_tiles and not sim.move_and_resolve(
                2, u, wait_days_if_needed=False
            ):
                break
        sim.end_day()
    else:
        _run_day1_relay(m, sim, road, set(pairwise(road)) & set(m.portals.items()))
    if len(sim.s.teams) != 3 or sim.purchased != m.purchase_exp:
        return
    ids = (2, 1) if front == 0 else (1, 2)
    paths = {ids[0]: a, ids[1]: b}
    cursor = {1: 0, 2: 0}
    wait = sim.s.day + hold
    # Start the second paver late only if the first arm is a long common stem.
    common = set(a) & set(b)
    for day in range(sim.s.day, min(m.s2_end, m.playable_days) + 1):
        for tid in (2, 1):
            path = paths[tid]
            if tid == 1 and day < wait:
                continue
            while cursor[tid] < len(path):
                i = cursor[tid]
                u = path[i]
                if u in sim.s.occupied_tiles:
                    cursor[tid] += 1
                    continue
                if tid == 1 and jump and u in common:
                    break
                if tid == 1 and jump:
                    ok = sim.scroll_and_resolve(tid, u, wait_days_if_needed=False)
                    if ok:
                        jump = False
                elif u in m.portals and i + 1 < len(path) and m.portals[u] == path[i + 1]:
                    if not sim.can_afford_now(tid, u):
                        break
                    ok = sim.fixed_teleport(tid, u, wait_days_if_needed=False)
                elif sim.s.team(tid).tile_id == u:
                    ok = sim.move_and_resolve(tid, u, wait_days_if_needed=False)
                else:
                    ok = sim.execute_occ_portal_capture(tid, u, wait_days_if_needed=False)
                if not ok:
                    break
                cursor[tid] += 1
        if all(cursor[t] == len(paths[t]) for t in paths):
            return sim, ids[0]
        if day < min(m.s2_end, m.playable_days):
            sim.end_day()


def merit_exits(start, tid, tower, *, keep=3):
    """Enumerate first scroll timing, order of badges and final carrier position."""
    m = start.mm
    s = start.clone()
    if not s.execute_occ_portal_capture(tid, tower, wait_days_if_needed=True):
        return
    ready = set(m.badge_bosses) - s.s.occupied_tiles
    pool = {}
    if len(ready) > 6:
        return
    for order in permutations(sorted(ready)):
        for flight in range(-1, len(order)) if s.s.teleport_scrolls else (-1,):
            b = s.clone()
            for i, u in enumerate(order):
                consume = b.scroll_and_resolve if flight == i else b.execute_occ_portal_capture
                if not consume(tid, u, wait_days_if_needed=True):
                    break
            else:
                if not b.eng.has_bagua(b.s) or b.wm_gained == 0:
                    continue
                pos = b.s.team(tid).tile_id
                rem = b.team_wm_remaining(tid)
                score = (
                    b.s.food
                    - (b.s.day - s.s.day) * b.d.level_row(b.s.level)["daily_food"]
                    + rem * m.max_normal_wm / m.marginal_ev_cutoff
                    + b.s.teleport_scrolls * 210
                )
                key = pos, b.s.teleport_scrolls
                if key not in pool or pool[key][0] < score:
                    pool[key] = score, b, {"order": order, "flight": flight, "end": pos}
    for _, b, meta in sorted(pool.values(), key=lambda x: -x[0])[:keep]:
        yield b, meta


def openings(blank, bid, *, keep=3):
    """Price a tree and replay its competing crew allocations from day one."""
    m = blank.mm
    if keep < 1:
        return
    option = priced_tree(m, bid)
    if not option:
        return
    tree, anchor, price = option
    tips = anchor[bid.tower], anchor[bid.terminal]
    if tips[0] == tips[1]:
        return
    pairs = list(_trails(tree, m.start_tile, tips))

    def rank(pair):
        u, v = map(set, pair)
        total = len(u | v)
        return max(total / 2, len(u - v), len(v - u)) + 0.05 * abs(len(u) - len(v))

    seen = set()
    for walks in sorted(pairs, key=rank)[:keep]:
        for front in (0, 1):
            result = dispatch(
                blank,
                walks,
                front=front,
                hold=0,
                jump=bid.flight == -2,
                spawn_early=bool(bid.seed % 3 == 0 and front),
            )
            if not result:
                continue
            s, tid = result
            key = (s.s.day, s.s.food, tid, tuple((t.tile_id, t.action_times) for t in s.s.teams))
            if key in seen:
                continue
            seen.add(key)
            for b, info in merit_exits(s, tid, bid.tower, keep=2):
                yield b, dict(**info, front=front, price=price, tree=len(tree), crews=tid)
