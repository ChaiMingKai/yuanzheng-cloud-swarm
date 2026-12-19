"""Price the return across an island while building the outgoing badge tree.

The outward trip pays the pre-badge tariff, while the return can use fresh
land cheaply. Keep the two trips separate in the model and charge each tree
for the crossings it would force later. Nothing is loaded from a saved game.
"""

from __future__ import annotations

from itertools import combinations, pairwise, permutations
from math import inf

import networkx as nx

from solver.core.named_moves import use_named_moves
from solver.opening.frontier_relay import frontier_relay
from solver.opening.joint_next import walk_labels
from solver.opening.junction import _execute
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _rank_wm_towers
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def _return(m, remote, used, origin, home, hurry):
    """Estimate arrival at any door after visiting the camps and traders.

    A used node consumes food but no conquest action. Before the camp
    deadline the action price is large. It drops after the final camp.
    """
    shops = (set(m.merchants) & remote) - used
    camps = (set(m.camps) & remote) - used
    if len(shops) > 4 or len(camps) > 3:
        return inf, ()
    graph = m.G.subgraph(remote)
    goals = {v for v in remote if m.portals.get(v) in home}
    if not goals:
        return inf, ()
    walk = m.eng._bagua_move_occ
    lead = {}
    for early, sources in [(True, camps | {origin}), (False, camps | shops | {origin})]:

        def weight(u, v, attrs, early=early):
            if v in used:
                return walk
            if v in goals:
                return m.post_cost[v]
            return (hurry if early else 1.15) + max(
                0.0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff
            )

        for src in sources:
            lead[early, src] = nx.single_source_dijkstra_path_length(
                graph, src, weight=weight
            )
    best = (inf, ())
    for a in permutations(sorted(camps)):
        for b in permutations(sorted(shops)):
            seq = (origin,) + a + b
            value = sum(
                lead[i < len(a), u].get(v, inf)
                for i, (u, v) in enumerate(pairwise(seq))
            )
            for gate in goals:
                exits = m.bfs_dist(m.portals[gate])
                next_camp = min((exits[v] for v in set(m.camps) & home), default=0)
                # An already reached gate generally joins a corridor served by
                # the outward team. Allow an unused shortcut in the estimate.
                exit_cost = next_camp * 2 + (walk if gate in used else 0)
                candidate = (
                    value + lead[False, seq[-1]].get(gate, inf) + exit_cost,
                    seq[1:] + (gate,),
                )
                best = min(best, candidate)
    return best


def _island_pairs(m, origin, cross, remote, scout):
    """Compare remote forks over optional merchant subsets and boss orders."""
    bosses = sorted(m.badge_bosses)
    required = (m.badge_set & remote) | {cross}
    if not 1 <= len(bosses) <= 4 or not set(bosses) <= remote or len(required) > 8:
        return
    home = set(m.comp_nodes[m.start_comp])
    # A shop far from both the incoming trunk and the return exits is expensive
    # to defer. Enumerate the subsets closest to the outbound fork as anchors.
    peers = (set(m.merchants) & remote) - required
    anchor = {origin, cross, *required}
    options = sorted(peers, key=lambda v: (min(m.bfs_dist(v)[a] for a in anchor), v))[
        :5
    ]
    excluded = (set(m.portals) & remote) - {origin, cross}
    arrangements = []
    for order in permutations(bosses):
        if order[0] > order[-1]:
            continue
        for tip in (order[0], order[-1]):
            links = list(pairwise(order))
            if scout:
                links = [pair for pair in links if tip not in pair]
            scan = walk_labels(
                m, remote, required, tip, links, block=excluded, split=cross
            )
            result = scan(origin) if scan else None
            if result:
                arrangements.append((result[0], tip, links))
    seen = set()
    for _, tip, links in sorted(arrangements)[:3]:
        for size in range(1 + min(8 - len(required), 2)):
            for stops in combinations(options, size):
                scan = walk_labels(
                    m,
                    remote,
                    required | set(stops),
                    tip,
                    links,
                    block=excluded,
                    split=cross,
                    credit=0.05,
                )
                pair = scan(origin) if scan else None
                if not pair:
                    continue
                price, paths = pair
                for away, onward in paths:
                    key = tuple(away), tuple(onward)
                    if key in seen:
                        continue
                    seen.add(key)
                    used = set(away) | set(onward) | set(bosses)
                    finish = tip if scout else away[-1]
                    fee, back = _return(m, remote, used, finish, home, 7.0)
                    if fee < inf:
                        yield price + fee, away + ([tip] if scout else []), onward, back


def passages(m, *, scout=False, limit=8, log=None):
    """Rebuild the trunk, departure gate and both legs from live map data."""
    if not m.wm_towers or not m.inter_portals or limit <= 0:
        return
    home = set(m.comp_nodes[m.start_comp])
    start = m.bfs_dist(m.start_tile)
    access = sorted(
        (start[v], v) for v in set(m.portals) & home if m.portals[v] not in home
    )
    if not access:
        return
    tower = _rank_wm_towers(m)[0][0]
    required = (m.badge_set & home) | {tower}
    blocked = set(m.portals) & home
    candidates = []
    for distance, gate in access:
        if distance > access[0][0] + 3:
            break
        launches = []
        for road, delay in delayed_approaches(m, gate):
            if not set(road) & dict(m.swift_towers).keys() or delay is None:
                continue
            opening = frontier_relay(m, road[1:], defer_trade=True)
            if opening:
                launches.append((road, delay, use_named_moves(opening[0])))
        if not launches:
            continue
        origin = m.portals[gate]
        remote = set(m.comp_nodes[m.mg.component_of[origin]])
        for cross in sorted((remote & set(m.portals)) - {origin}):
            landing = m.portals[cross]
            if landing not in home:
                continue
            mandatory = set(required)
            for step in range(2):
                scan = walk_labels(
                    m, home, mandatory, tower, block=blocked - {landing}, credit=0.36
                )
                local = scan(landing) if scan else None
                if not local or step:
                    break
                d, extra = min(
                    (
                        (min(m.bfs_dist(v)[u] for u in local[1]), v)
                        for v in set(m.camps) & home
                    ),
                    default=(inf, None),
                )
                if d > 2 or extra in mandatory:
                    break
                mandatory.add(extra)
            if not local:
                continue
            local_price, path = local
            for value, away, onward, back in _island_pairs(
                m, origin, cross, remote, scout
            ):
                for trunk, delay, s in launches:
                    tasks = {1: trunk + onward + path, 2: trunk + away}
                    cost = local_price + value + sum(m.pre_tax[v] for v in trunk[1:])
                    data = {
                        "gate": gate,
                        "landing": landing,
                        "deferred": delay,
                        "scout": scout,
                        "back": back,
                    }
                    candidates.append((cost, s, tasks, data))
    if log:
        log("passages", len(candidates))
    seen = set()
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    for cost, blank, tasks, data in sorted(candidates, key=lambda x: x[0]):
        key = tuple(tasks[1]), tuple(tasks[2])
        if key in seen:
            continue
        seen.add(key)
        for first in (1, 2):
            s = blank.clone()
            if not _execute(s, tasks, m.s1_end, first):
                continue
            if not _execute_phase_b_exact(
                m, s, [(1, tower)], set(m.badge_bosses), allow_scroll=True
            ):
                continue
            if not m.eng.has_bagua(s.s) or s.s.day > m.s1_end:
                continue
            legalize_opening(s)
            if log:
                log(
                    "island",
                    len(seen),
                    round(cost, 2),
                    s.s.day,
                    s.total_otm,
                    s.s.food,
                    data,
                )
            yield (
                s,
                data
                | {"first": first, "value": round(portfolio_estimate(s, ledger), 4)},
            )
            break
        if len(seen) >= limit:
            break


def choose_passage(m, style, log):
    """Evaluate both sides of the camp deadline before releasing the crews."""
    from solver.macro.deferred_rewards import retime
    from solver.macro.road_network import merchant_debt
    from solver.macro.spatial_islands import meet_first_deadline

    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    staged = []
    for b, data in passages(m, scout=style.endswith("scout"), log=log, limit=18):
        proposals = list(retime(b, keep=24))
        if not proposals:
            continue
        pair = meet_first_deadline(b, proposals[0][0])
        if not pair:
            continue
        early, _ = pair
        todo = set(m.merchants) - early.s.occupied_tiles
        pending = [v for v in todo if m.mg.component_of[v] != m.start_comp]
        debt = merchant_debt(early)
        price = portfolio_estimate(early, ledger) - m.marginal_ev_cutoff * debt
        if "trade" in style:
            price -= 28 * len(pending)
        log(
            "priced",
            round(price, 2),
            sorted(pending),
            early.total_otm,
            early.s.food,
            data,
        )
        staged.append((price, b, data, proposals, pair))
    if staged:
        return max(staged, key=lambda row: row[0])[1:]
