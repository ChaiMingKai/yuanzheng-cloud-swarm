"""Price three concurrent badge teams and their later camp assignments."""

from __future__ import annotations

from itertools import pairwise, permutations, product

import networkx as nx
import numpy as np

from solver.core.named_moves import use_named_moves
from solver.macro.spatial_plan import BranchGraph, _connect, _edge_price
from solver.opening.frontier_relay import frontier_relay
from solver.opening.junction import _execute
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.rush_relay import delayed_approaches
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def split_tree(tree, origin, tips):
    """Assign offshoots to one of the teams passing the parent.

    All runners keep their own route to their assigned destination. A side
    branch outside those routes is a return trip for exactly one runner.
    """
    arms = [nx.shortest_path(tree, origin, t) for t in tips]
    trunk = set().union(*arms)
    children = dict(nx.bfs_successors(tree, origin))
    spurs = [
        (u, v) for u in sorted(trunk) for v in children.get(u, ()) if v not in trunk
    ]

    def visit(u, v):
        yield v
        for child in children.get(v, ()):
            yield from visit(v, child)
        yield u

    choices = [[i for i, p in enumerate(arms) if u in p] for u, _ in spurs]
    for labels in product(*choices):
        owners = dict(zip(spurs, labels))

        def walk(i):
            for u in arms[i]:
                yield u
                for v in children.get(u, ()):
                    if owners.get((u, v)) == i:
                        yield from visit(u, v)

        yield tuple(list(walk(i)) for i in range(len(tips)))


def _propose(g, gate, tips, merit_order, pace):
    """Subset DP on the far side of the first portal with variable exits."""
    m = g.m
    key = g.targets.index
    fees = _edge_price(
        len(g.targets),
        list(map(key, tips)),
        [(key(u), key(v)) for u, v in pairwise(merit_order)],
        m.eng._move_occupied,
        1.0,
        1.0,
    )
    origin = m.portals[gate]
    root = g.nodes.index(min(gate, origin))
    costs = []
    for u in g.nodes:
        loss = max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        price = m.pre_tax[u] + loss + pace * (m.pre_tax[u] + m.post_cost[u])
        if u in m.camps:
            price = 0.5
        if u in m.portals:
            price = m.post_cost[u] + m.pre_tax[u]
        costs.append(price)
    costs[root] = 0.0
    values, trace = _connect(np.array(costs), g.adj, g.anchors, fees)
    if values[root] > 1.0e19:
        return
    tree = nx.Graph()
    anchors = {}
    stack = [(len(fees) - 1, root)]
    while stack:
        mask, j = stack.pop()
        if len(g.groups[j]) == 2:
            tree.add_edge(*g.groups[j])
        op = int(trace[mask, j])
        if op == 0:
            t = g.targets[mask.bit_length() - 1]
            anchors[t] = next(v for v in g.groups[j] if v == t or v in m.G[t])
        elif op < 0:
            tree.add_edge(*g.edges[j, -op - 1])
            stack.append((mask, -op - 1))
        else:
            stack.extend([(op, j), (mask ^ op, j)])
    if gate not in tree or tree.degree(gate) != 1 or not nx.is_tree(tree):
        return
    tree.remove_node(gate)
    if any(anchors[v] not in tree for v in tips):
        return
    return tree, [anchors[v] for v in tips], float(values[root])


def _launches(m, *, direct=False):
    start = m.bfs_dist(m.start_tile)
    gates = sorted(
        (start[u], u) for u, v in m.portals.items() if u in start and v not in start
    )
    for length, gate in gates:
        if length > gates[0][0] + 5:
            return
        routes = []
        for path, bypass in delayed_approaches(m, gate):
            speed = set(path) & dict(m.swift_towers).keys()
            if not speed or (not bypass and not direct):
                continue
            result = frontier_relay(m, path[1:], defer_trade=True)
            if not result:
                continue
            session, _ = result
            births = [t.tile_id for t in session.s.teams]
            routes.append(
                (
                    m.bfs_dist(bypass)[births[0]] if bypass else 0,
                    path,
                    use_named_moves(session),
                    dict(births=births, bypass=bypass, swift=sorted(speed)),
                )
            )
        if routes:
            yield gate, min(routes, key=lambda r: (r[0], r[1]))[1:]


def _merit_order(m, held):
    """Choose an undirected chain. The first scroll may enter at either end."""
    def length(seq):
        return sum(m.bfs_dist(a, True).get(b, len(m.G)) for a, b in pairwise(seq))

    return min(permutations(sorted(held)), key=length)


def openings(m, *, release=False, log=None, limit=12):
    """Try both first towers and let two separate scouts pave for the carrier."""
    bosses = set(m.badge_bosses)
    if not 2 <= len(bosses) <= 4 or len(m.badge_set) > 9 or limit < 1:
        return
    for gate, (path, blank, launch) in _launches(m):
        origin = m.portals[gate]
        distance = m.bfs_dist(origin, True)
        if not bosses.issubset(distance):
            continue
        near, *_, far = sorted(bosses, key=lambda v: (distance[v], v))
        direct = {near} if release else set()
        held = bosses - direct
        order = _merit_order(m, held)
        patterns = []
        for tower, _ in m.wm_towers:
            g = BranchGraph(m, tower, held=held)
            second = sorted(m.badge_set - {near, far})
            pairs = [(near, far)] + [(t, v) for t in (far, near) for v in second]
            for left, right in pairs:
                tips = [tower, left, right]
                solution = _propose(g, gate, tips, order, pace=0.03)
                if not solution:
                    continue
                tree, ends, cost = solution
                for walks in split_tree(tree, origin, ends):
                    loads = [len(set(p)) for p in walks]
                    rank = cost + 17 * max(loads) + 5 * sum(loads)
                    patterns.append((rank, tower, tips, walks))
        if log:
            log("built", gate, len(patterns))
        seen = set()
        for rank, tower, tips, walks in sorted(patterns):
            if len(seen) >= limit:
                break
            if sum(k[0] == tower for k in seen) >= (limit + 1) // 2:
                continue
            key = (tower, *map(tuple, walks))
            if key in seen:
                continue
            seen.add(key)
            for first in (1, 2):
                s = blank.clone()
                tasks = {i: path + p for i, p in zip((1, 2, 0), walks)}
                if not _execute(s, tasks, m.s2_end, first):
                    continue
                if not _execute_phase_b_exact(m, s, [(1, tower)], held, allow_scroll=True):
                    continue
                if not m.eng.has_bagua(s.s) or not s.team_has_wm(1):
                    continue
                data = launch | dict(
                    gate=gate, first=first, ends=tips, released=sorted(direct),
                    bagua=s.s.day, rank=round(rank, 2),
                )
                yield s, data
                break


def reserve(m, *, direct=False):
    """Price the third runner as a reserve that can stay on the mainland.

    Keep the portal rooted tree. Try giving the carrying team a choice of
    both ends of its first scroll trip, keeping charge and food in the score.
    """
    bosses = set(m.badge_bosses)
    if not 2 <= len(bosses) <= 4 or len(m.badge_set) > 8:
        return
    order = _merit_order(m, bosses)
    for gate, (path, blank, launch) in _launches(m, direct=direct):
        origin = m.portals[gate]
        distance = m.bfs_dist(origin, True)
        if not bosses.issubset(distance):
            continue
        tip = max(bosses, key=distance.get)
        for tower, _ in m.wm_towers:
            g = BranchGraph(m, tower)
            tips = [tower, tip]
            probe = _propose(g, gate, tips, order, pace=0.02)
            if not probe:
                continue
            closest = sorted(
                (min(m.bfs_dist(c).get(v, len(m.G)) for v in probe[0]), c)
                for c in m.camps if c not in probe[0]
            )
            options = [((), probe)]
            if closest and closest[0][0] <= 2:
                extra = (closest[0][1],)
                fresh = BranchGraph(m, tower, extra=extra)
                options.append((extra, _propose(fresh, gate, tips, order, pace=0.03)))
            for extra, result in options:
                if not result:
                    continue
                tree, ends, cost = result
                for walks in split_tree(tree, origin, ends):
                    stage = blank.clone()
                    tasks = {i: path + p for i, p in zip((1, 2), walks)}
                    if not _execute(stage, tasks, m.s1_end, 1):
                        continue
                    for end in (order[0], order[-1]):
                        s = stage.clone()
                        if not _execute_phase_b_exact(
                            m, s, [(1, tower)], bosses, allow_scroll=True, end_boss=end
                        ):
                            continue
                        if not m.eng.has_bagua(s.s) or s.s.day > m.s1_end:
                            continue
                        data = launch | dict(
                            gate=gate, ends=tips, early=extra, last=end,
                            bagua=s.s.day, rank=round(cost, 2),
                        )
                        yield s, data


def macros(m, style, log):
    """Return sweep-ready states from concurrent or reserve openings."""
    from solver.macro.backbone import Lanes, access, link_price
    from solver.macro.deferred_rewards import retime
    from solver.macro.final_camps import camp_first
    from solver.macro.road_network import merchant_debt, merit_roads
    from solver.macro.sector import execute_live_coupled_wm_harvest
    from solver.macro.spatial_islands import (
        disconnected_food, island_allocations, meet_first_deadline,
    )
    from solver.macro.spatial_plan_districts import districts, pave_districts

    cycles = {m.eng.calendar.cycle_of(i) for i in range(1, m.playable_days + 1)}
    ledger = dict(weekly_exp=m.eng.weekly_plan.total * len(cycles))
    ranked = []
    two = style.startswith("reserve")
    deadline = style == "reserve-deadline"
    candidates = (
        reserve(m, direct=style in ("reserve-direct", "reserve-deadline"))
        if two else openings(m, release=style.endswith("release"), log=log, limit=8)
    )
    for s, data in candidates:
        score = portfolio_estimate(s, ledger) - m.marginal_ev_cutoff * merchant_debt(s)
        log(style, round(score, 2), s.s.food, s.total_otm, data)
        if two:
            entry = next(retime(s, keep=12), None)
            pair = entry and meet_first_deadline(s, entry[0])
            if not pair and deadline:
                continue
            if pair:
                s, first = pair
                data = data | {"first": first}
                score = portfolio_estimate(s, ledger) - m.marginal_ev_cutoff * merchant_debt(s)
                log("deadline", round(score, 2), first)
        ranked.append((score, s, data))
    pool = []
    seen = set()
    width = 1 if deadline else 3
    for _, s, data in sorted(ranked, key=lambda r: -r[0])[:width]:
        choices = list(camp_first(s, keep=13))
        choices += list(districts(s, keep=7))
        credit = merit_roads(s)
        for j, (jobs, info) in enumerate(choices):
            if j % 2:
                offer = next(island_allocations(s, jobs), None)
                if offer:
                    jobs, _ = offer
            b = pave_districts(
                s, jobs, pace=1.0, toll=8.0, interior=0.08, priority=0.0, rush=8.0,
                mid_rush=6.0 if j % 3 else 0.0, merchants=0.14, foreign=(1.0, 7.0, 0.84),
                reprice=Lanes(s, credit, 0.28, 0.55),
            )
            if not b:
                continue
            key = (frozenset(b.s.occupied_tiles), b.total_otm, b.camp_food_gained)
            if key in seen:
                continue
            seen.add(key)
            value = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * (
                merchant_debt(b) + 0.6 * disconnected_food(b)
            )
            pool.append((value, b, dict(approach=data, orders=jobs, district=info)))
        log("districts", len(pool))
    finals = []
    depth = 6 if deadline else 10
    for _, b, info in sorted(pool, key=lambda r: -r[0])[:depth]:
        if not execute_live_coupled_wm_harvest(b, allow_l5_bridge=True):
            continue
        if not macro_inventory(b)["sweep_eligible"]:
            continue
        fee = 0.58 * access(b) + 0.39 * disconnected_food(b) + 0.68 * link_price(b)
        value = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * fee
        log("final", round(value, 2), b.s.day, b.wm_gained, b.total_otm, b.camp_food_gained)
        finals.append((value, b, info))
    for _, b, info in sorted(finals, key=lambda r: -r[0]):
        yield b, info
