"""Price badge acquisition, crew positions, and camp access on one graph.

The first-day frontiers determine the roots, not the nearest portal. Keep
portal choice, shared and returning edges, and the side of each fork open
until all badges and a tower are connected. A landing can be on either side
of a contracted pair. Schedule the resulting walks on a fresh live session.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise, permutations
from math import inf

import networkx as nx
import numpy as np

from solver.core.named_moves import use_named_moves
from solver.macro.spatial_plan import BranchGraph, _connect, _edge_price
from solver.opening.confederate import split_tree
from solver.opening.frontier_relay import frontier_relay
from solver.opening.junction import _execute
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.rush_relay import delayed_approaches
from solver.sweep.global_milp import portfolio_estimate


def launches(m):
    """Try both immediate and postponed trading, keeping each unlock point."""
    home = m.bfs_dist(m.start_tile)
    gates = sorted(
        (home[u], u) for u, v in m.portals.items() if u in home and v not in home
    )
    seen = set()
    for length, gate in gates:
        if length > gates[0][0] + 6:
            break
        for path, late in delayed_approaches(m, gate):
            if not set(path) & dict(m.swift_towers).keys():
                continue
            found = frontier_relay(m, path[1:], defer_trade=True)
            if not found:
                continue
            s, _ = found
            pos = tuple(t.tile_id for t in s.s.teams)
            key = pos, frozenset(s.s.occupied_tiles)
            if key in seen or pos[1] != pos[2]:
                continue
            seen.add(key)
            yield (
                use_named_moves(s),
                {"direction": gate, "delayed": late, "unlocks": pos},
            )


def prices(g, old, *, urgency=0.0, trade=0.0, reward=0.0):
    """New cells have a permanent loss plus a tariff until all badges arrive.

    Urgency additionally prices cash spent before the first camp deadline.
    Cheap dead-end branches can incorporate a merchant. A camp touched early
    may be worth small detours even when it is outside the cheapest tree.
    """
    m = g.m
    values = []
    for u in g.nodes:
        cost = m.pre_tax[u] + max(
            0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff
        )
        if u in m.portals:
            cost = m.post_cost[u] + m.pre_tax[u]
        if u in m.merchants:
            cost -= trade
        cost += urgency * (m.post_cost[u] + m.pre_tax[u])
        if u in m.camps:
            cost -= m.post_cost[u] + reward
        if u in old:
            cost = m.eng._move_occupied
        values.append(max(0.05, cost))
    return np.array(values)


def extract(g, root, trace, tips):
    """Expand only crossings that actually connect different portal sides."""
    tree = nx.Graph()
    tree.add_node(root)
    anchors = {}
    stack = [(len(trace) - 1, g.nodes.index(root))]
    while stack:
        mask, j = stack.pop()
        op = int(trace[mask, j])
        if op == 0:
            t = g.targets[mask.bit_length() - 1]
            anchors[t] = next(v for v in g.groups[j] if v == t or v in g.m.G[t])
        elif op < 0:
            v = -op - 1
            tree.add_edge(*g.edges[j, v])
            stack.append((mask, v))
        else:
            stack.extend([(op, j), (mask ^ op, j)])
    involved = set(tree) | set(anchors.values())
    for a, b in g.m.portal_pairs:
        if a in involved and b in involved:
            tree.add_edge(a, b)
    if not nx.is_connected(tree) or not set(anchors.values()) <= tree.nodes:
        return
    if not nx.is_tree(tree):
        tree = nx.bfs_tree(tree, root).to_undirected()
    return tree, tuple(anchors[t] for t in tips)


def trees(m, births, *, scout=False, log=None, depth=2):
    """Generate road networks from each distinct second-team birthplace."""
    bosses = set(m.badge_bosses)
    if not 2 <= len(bosses) <= 4 or not births:
        return
    for tower, _ in m.wm_towers:
        by_root = defaultdict(list)
        for s, data in births:
            by_root[s.s.team(1).tile_id].append((s, data))
        queue = []
        for root in by_root:
            dist = m.bfs_dist(root, True)
            if not bosses <= dist.keys():
                continue
            tips = sorted(bosses, key=lambda v: (-dist[v], v))
            for tip in tips[:depth]:
                held = bosses - ({tip} if scout else set())
                seq = min(
                    permutations(sorted(held)),
                    key=lambda p: sum(m.bfs_dist(a, True)[b] for a, b in pairwise(p)),
                )
                queue.append((root, tip, held, seq))
        graph_cache = {}
        seen = set()
        for root, tip, held, seq in queue:
            key = frozenset(held)
            if key not in graph_cache:
                graph_cache[key] = BranchGraph(m, tower, held=held)
            graph = graph_cache[key]
            if root not in graph.nodes:
                continue
            candidates = [
                ((), 0.0, 0.0, 1.0),
                ((), 0.17, 8.0, 1.5),
                ((), 0.0, 9.0, 0.65),
            ]
            tried = set()
            while candidates:
                extra, hurry, claim, scale = candidates.pop(0)
                k = key, extra
                if k not in graph_cache:
                    graph_cache[k] = (
                        graph
                        if not extra
                        else BranchGraph(m, tower, held=held, extra=extra)
                    )
                g = graph_cache[k]
                idx = g.targets.index
                tips = (tower, tip)
                fees = _edge_price(
                    len(g.targets),
                    [idx(e) for e in tips],
                    [(idx(a), idx(b)) for a, b in pairwise(seq)],
                    m.eng._move_occupied * scale,
                    1.0,
                    1.0,
                )
                old = set.intersection(
                    *(set(a.s.occupied_tiles) for a, _ in by_root[root])
                )
                values = prices(g, old, urgency=hurry, trade=claim, reward=10.0)
                start_idx = g.nodes.index(root)
                values[start_idx] = 0.0
                cost, trace = _connect(values, g.adj, g.anchors, fees)
                if cost[start_idx] >= 1e19:
                    continue
                found = extract(g, root, trace, tips)
                if not found:
                    continue
                tree, end = found
                if not extra and not tried:
                    near = sorted(
                        (min(m.bfs_dist(c).get(u, inf) for u in tree), c)
                        for c in set(m.camps) - tree.nodes
                    )
                    for d, camp in near[:2]:
                        if d <= 3:
                            candidates.append(((camp,), 0.0, 7.0, 1.0))
                tried.add(end)
                portals = tuple(
                    sorted((a, b) for a, b in m.portal_pairs if tree.has_edge(a, b))
                )
                for a, b in split_tree(tree, root, end):
                    walks = (tuple(a), tuple(b))
                    sig = (tower, walks, key)
                    if sig in seen:
                        continue
                    seen.add(sig)
                    overlap = len(set(a) & set(b)) - 1
                    volume = len(set(a) | set(b))
                    for s, info in by_root[root]:
                        meta = info | {
                            "tower": tower,
                            "tip": tip,
                            "scout": scout,
                            "early": extra,
                            "doors": portals,
                            "shared": overlap,
                            "volume": volume,
                        }
                        yield s, {1: a, 2: b}, meta
        if log:
            log("networks", tower, len(seen))


def quality(s, ledger):
    """Charge exit distance to remaining island traders and the nearest camp."""
    m = s.mm
    value = portfolio_estimate(s, ledger)
    charge = 0.0
    for crew in s.s.teams:
        if s.team_has_wm(crew.team_id):
            continue
        pos = crew.tile_id
        comp = m.comp_nodes[m.mg.component_of[pos]]
        camps = (set(m.camps) & comp) - s.s.occupied_tiles
        if camps:
            charge += min(m.bfs_dist(pos)[u] for u in camps) * 1.8
        if m.start_tile not in comp:
            shops = (set(m.merchants) & comp) - s.s.occupied_tiles
            exits = {v for v in m.portals if v in comp}
            for u in shops:
                near = min(m.bfs_dist(u)[v] for v in camps | exits | {pos})
                charge += min(50, 3.5 * near)
    return value - charge * m.marginal_ev_cutoff


def generated(m, *, scout=False, depth=2, log=None, quota=12):
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    births = list(launches(m))
    if log:
        log("births", len(births))
    seen = set()
    top = {}
    freq = defaultdict(int)
    for blank, paths, meta in trees(m, births, scout=scout, depth=depth, log=log):
        tower = meta["tower"]
        waiting = set(m.badge_bosses)
        if scout:
            waiting.remove(meta["tip"])
        branch = (tower, meta["doors"], meta["tip"], meta["unlocks"][1])
        if freq[branch] >= quota:
            continue
        active = set(paths[1]) | set(paths[2]) | waiting | {tower}
        if (
            len(active - blank.s.occupied_tiles)
            > 2 * (m.s1_end + 1) * m.s0.team(0).action_times + 6
        ):
            continue
        for lead in (1, 2):
            s = blank.clone()
            if not _execute(s, paths, m.s1_end + 1, lead):
                continue
            if not _execute_phase_b_exact(
                m, s, [(1, tower)], waiting, allow_scroll=True
            ):
                continue
            if not s.eng.has_bagua(s.s) or s.s.day > m.s1_end + 1:
                continue
            sig = (
                frozenset(s.s.occupied_tiles),
                s.s.food,
                s.s.day,
                tuple((t.tile_id, t.action_times) for t in s.s.teams),
            )
            if sig in seen:
                continue
            seen.add(sig)
            freq[branch] += 1
            value = quality(s, ledger)
            key = (tower, meta["doors"], meta["tip"])
            info = meta | {"lead": lead, "estimate": round(value, 3)}
            if value > top.get(key, -inf):
                top[key] = value
                if log:
                    log(
                        "network",
                        len(seen),
                        s.s.day,
                        s.s.food,
                        s.total_otm,
                        s.supply_saved,
                        s.camp_food_gained,
                        info,
                    )
            yield value, s, info
    if log:
        log("tested", len(seen))


def choose_distribution(m, style, log):
    """Compare actual schedules after the island camps, including late arrivals."""
    from solver.macro.atlas4_paths import Corridors
    from solver.macro.camp_windows import first_period
    from solver.macro.road_network import merchant_debt
    from solver.sweep.global_milp import legalize_opening

    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    pool = list(generated(m, scout="scout" in style, log=log))
    used = set()
    tours = {}
    staged = []
    counts = defaultdict(int)
    for _, s, info in sorted(pool, key=lambda r: -r[0]):
        tower = info["tower"]
        group = (tower, info["unlocks"][0], s.camp_food_gained)
        if counts[group] >= 6 or s.s.day > m.s1_end:
            continue
        key = (
            frozenset(s.s.occupied_tiles),
            tuple(
                (t.tile_id, min(12, t.action_times))
                for t in s.s.teams
                if not s.team_has_wm(t.team_id)
            ),
        )
        if key in used:
            continue
        used.add(key)
        counts[group] += 1
        if tower not in tours:
            tours[tower] = Corridors(s).tours[0][0]
        for b, data in first_period(s, late="late" in style):
            if len(set(m.camps) - b.s.occupied_tiles) > 13:
                continue
            base = portfolio_estimate(b, ledger)
            # When the first tier is still in effect, the remaining camps
            # will be visited in the second tier at the earliest.
            budget = (b.eng.camp_food(b.s.day) - b.eng.camp_food(m.s1_end + 1)) * len(
                set(m.camps) - b.s.occupied_tiles
            )
            charge = merchant_debt(b) + budget + tours[tower] * b.eng._bagua_move_occ
            # A second untouched island shop can require crossing the old
            # network before leaving. Price its cheapest link to the crew.
            for crew in b.s.teams:
                if b.team_has_wm(crew.team_id):
                    continue
                pos = crew.tile_id
                comp = m.mg.component_of[pos]
                if comp == m.start_comp:
                    continue
                stores = (set(m.merchants) & m.comp_nodes[comp]) - b.s.occupied_tiles
                if stores:
                    charge += min(48, 2.1 * max(m.bfs_dist(pos)[u] for u in stores))
            rank = base - charge * m.marginal_ev_cutoff
            if not staged or rank > max(x[0] for x in staged):
                log(
                    "period",
                    round(rank, 3),
                    s.s.day,
                    s.total_otm,
                    b.s.day,
                    b.total_otm,
                    b.camp_food_gained,
                    info,
                    data,
                )
            staged.append((rank, s, info, b, data))
    if not staged:
        return
    v, s, info, b, data = max(staged, key=lambda el: el[0])
    legalize_opening(b)
    log("chosen period", len(staged), round(v, 2), info, data)
    return s, info, [], (b, data)
