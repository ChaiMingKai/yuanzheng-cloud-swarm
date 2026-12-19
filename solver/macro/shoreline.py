"""Jointly choose who stays on the coast and who heads inland.

An artificial link between two later starting positions turns the two
outgoing walks into one path. Its first half is walked backwards. No hex
of a saved route, path into a camp or issued command is an input.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise, permutations
from random import Random
from time import perf_counter

import networkx as nx

from solver.macro.co_design import directions, linked
from solver.macro.fringe import outline
from solver.opening.handoff import read_path


def split(path, land, air):
    """Remove the synthetic link. The flight can be in either orientation."""
    j = next(
        (k for k, (x, y) in enumerate(pairwise(path)) if {x, y} == {land, air}), -1
    )
    if j < 0 or land == air:
        raise ValueError("Unavailable flight endpoints")
    return {path[j]: path[j::-1], path[j + 1]: path[j + 1 :]}


def coasts(graph, origins, inner, markets, swap, width, side=1):
    """Admit short alternatives for both orientations of the future break."""
    arcs = set()
    for rev in [False, True] if swap is None else [swap]:
        a, b = origins if rev else origins[::-1]
        for head, other, ends, reverse in ((a, b, markets, True), (b, a, inner, False)):
            g = graph.subgraph(set(graph) - {other})
            start = nx.single_source_shortest_path_length(g, head)
            eligible = {v for v in ends if v in start}
            if not eligible:
                continue
            nearest = min(start[v] for v in eligible)
            # The inland crew should not follow the outline back round the
            # whole coast. Market endpoints can be arbitrarily far apart.
            for v in eligible:
                if not reverse and start[v] > nearest + 4 + width:
                    continue
                length = start[v] + width
                back = nx.single_source_shortest_path_length(g, v, cutoff=length)
                pool = {u for u in back if u in start and start[u] + back[u] <= length}
                rank = {u: (start[u] - back[u], side * u) for u in pool}
                for u in pool:
                    for w in g[u]:
                        if w not in pool or start[u] + 1 + back[w] > length:
                            continue
                        if side and rank[u] >= rank[w]:
                            continue
                        arcs.add((w, u) if reverse else (u, w))
    return arcs


def direct(m, legs, award, old):
    """Find a legal exposure along the directed camp walks, using no input tour."""
    chains = []
    for a, b, links in legs:
        graph = nx.DiGraph()
        for u, v in links:
            weight = 1.0 if v in old else 0.4 if v in m.merchants else 1.25
            graph.add_edge(u, v, weight=weight)
        if a not in graph or b not in graph:
            return
        front = nx.single_source_dijkstra_path(graph, a)
        back = nx.single_source_dijkstra_path(graph.reverse(), b)
        if b not in front:
            return
        options = {False: front[b]}
        possible = [
            front[u][:-1] + back[u][::-1]
            for u in m.G[award]
            if u in front and u in back
        ]
        if possible:
            options[True] = min(possible, key=len)
        chains.append(options)
    via = -1
    if not set(m.G[award]) & old:
        _, via = min(
            (
                (len(p[True]) - len(p[False]), i)
                for i, p in enumerate(chains)
                if True in p
            ),
            default=(0, -1),
        )
        if via < 0:
            return
    return [p[j == via] for j, p in enumerate(chains)]


def stitch(graph, origins, ends, shops, paid, maximum, *, swap):
    """Pair a merchant walk with a return corridor in either orientation."""
    offers = []
    for value in [True, False] if swap is None else [swap]:
        a, b = origins if value else origins[::-1]
        for fwd in (True, False):
            start, end = (a, b) if fwd else (b, a)
            left, right = (shops, ends) if fwd else (ends, shops)

            def charge(u, v, d):
                return 3.6 if v in paid else 0.05 if v in shops else 1

            paths = nx.single_source_dijkstra_path(
                graph.subgraph(set(graph) - {end}), start, weight=charge
            )
            feasible = sorted(
                (paths[u] for u in left if u in paths),
                key=lambda p: (-int(p[-1] in shops), len(p)),
            )
            for path in feasible[:5]:
                tail = nx.single_source_dijkstra_path(
                    graph.subgraph(set(graph) - set(path)), end, weight=charge
                )
                for v in right:
                    if v not in tail:
                        continue
                    order = path[::-1] + tail[v]
                    if len(order) > maximum:
                        continue
                    key = (
                        len(order)
                        + 5 * len((set(order) - set(origins)) & paid)
                        - 6 * len(set(order) & shops)
                    )
                    offers.append((key, order if fwd else order[::-1], value))
    if offers:
        _, path, swap = min(offers)
        return path, swap


def solve(
    s,
    source,
    award,
    *,
    seed,
    limit,
    cap=10.0,
    width=3,
    bias=0.6,
    switch=None,
    backwards=False,
    demand=0,
    depth=21,
    cash=None,
    narrow=False,
):
    """Physically route the shore, two exits and initial access to the landing.

    The first walk is constrained by remaining actions and the funds shared
    with the other inland crew. Before the flight, at least one neighbor of
    the training site must already be held. The later two walks are disjoint
    from each other but may use any paid path through earlier claims.
    """
    from ortools.sat.python import cp_model as cp

    started = perf_counter()
    m = s.mm
    old = s.s.occupied_tiles
    area = outline(m, old, source, award, depth=depth)
    if not area:
        return
    land, camps, beach, ends, reach = area
    if not 1 <= len(camps) <= 4 or not ends:
        return

    def travel(order):
        return sum(m.bfs_dist(a)[b] for a, b in pairwise((source, *beach, *order)))

    orders = sorted(permutations(camps), key=travel)
    todo = (source, *beach, *orders[int(backwards and len(orders) > 1)])
    last = todo[-1]
    if award in old or last in old or source == award:
        return
    model = cp.CpModel()
    rng = Random(seed)
    # Keep phase one and the flight approach in a single commodity ledger.
    early = defaultdict(list)
    legs = []
    graph = m.G.subgraph(land - {award})
    for j, (a, b) in enumerate(pairwise(todo)):
        corridor = graph.subgraph(set(graph) - set(todo) | {a, b})
        ans = directions(
            model, corridor, {a: 1}, {b: 1}, extra=width, axis=1 - 2 * ((seed + j) % 2)
        )
        if not ans:
            return
        edges, steps = ans
        legs.append((a, b, edges))
        for u, v in steps.items():
            early[u].append(v)
    if not set(m.G[award]) & old:
        access = [z for u in m.G[award] for z in early[u]]
        if not access:
            return
        model.add(sum(access) >= 1)
    # Grow the region using attainable low-grade markets rather than a
    # fixed polygon. Remove branches that cannot connect two of the gates.
    shops = (set(m.merchants) & land) - old
    d = m.bfs_dist(award)
    dd = m.bfs_dist(last)
    terminals = {
        u for u in shops if min(d[u], dd[u]) <= depth and reach.get(u, 100) >= 3
    }
    if not terminals:
        return
    deep = max(reach[u] for u in terminals)
    if demand:
        terminals = {u for u in terminals if reach[u] >= deep - demand + 1}
    late = {
        u
        for u in land
        if min(d[u], dd[u]) <= depth
        and (u in shops or reach.get(u, 99) <= deep + 2 or u in (award, last))
    }
    late |= terminals | {award, last}
    inner = set(ends) & late - {award, last, source}
    if not inner:
        return
    late_graph = m.G.subgraph(late)
    center = set(nx.node_connected_component(late_graph, award))
    center.update(nx.node_connected_component(late_graph, last))
    inner &= center
    terminals &= center
    if not inner or not terminals:
        return
    if narrow:
        allowed = coasts(
            late_graph,
            (award, last),
            inner,
            terminals,
            switch,
            width + 2,
            side=1 - 2 * (seed % 2),
        )
        center = {u for arc in allowed for u in arc}
        if not {award, last} <= center:
            return
        inner &= center
        terminals &= center
        if not inner or not terminals:
            return
    sites = {v: i for i, v in enumerate(sorted(center), 1)}
    transitions = {}
    entered = {}
    arcs = []
    launch = {}
    exit_at = {}
    for u, i in sites.items():
        x = entered[u] = model.new_bool_var("")
        arcs.append((i, i, ~x))
        if u in terminals:
            h = launch[u] = model.new_bool_var("")
            arcs.append((0, i, h))
        if u in inner:
            h = exit_at[u] = model.new_bool_var("")
            arcs.append((i, 0, h))
        for v in sorted(m.G[u]):
            if v not in sites or {u, v} == {award, last}:
                continue
            if narrow and (u, v) not in allowed:
                continue
            h = transitions[u, v] = model.new_bool_var("")
            arcs.append((i, sites[v], h))
    swapped = model.new_bool_var("")
    if switch is not None:
        model.add(swapped == int(switch))
    for u, v, x in ((award, last, swapped), (last, award, ~swapped)):
        arcs.append((sites[u], sites[v], x))
        transitions[u, v] = x
    model.add_circuit(arcs)
    model.add(sum(entered.values()) <= 2 * depth + 10)
    camp_hint = direct(m, legs, award, old)
    if camp_hint and not narrow:
        used = {u for r in camp_hint for u in r}
        suggestion = stitch(
            late_graph,
            (award, last),
            inner,
            terminals,
            used | set(old),
            2 * depth + 10,
            swap=switch,
        )
        if suggestion:
            chain, reverse = suggestion
            for (_, _, variables), leg in zip(legs, camp_hint):
                marks = set(pairwise(leg))
                for arc, x in variables.items():
                    model.add_hint(x, int(arc in marks))
            marks = set(pairwise(chain))
            model.add_hint(swapped, int(reverse))
            for arc, x in transitions.items():
                if set(arc) != {award, last}:
                    model.add_hint(x, int(arc in marks))
            for u, x in launch.items():
                model.add_hint(x, int(u == chain[0]))
            for u, x in exit_at.items():
                model.add_hint(x, int(u == chain[-1]))
            for u, x in entered.items():
                model.add_hint(x, int(u in chain))
    # A path may terminate in the merchant district even when the free
    # endpoint would be one of the unoccupied interior hexes.
    cost = []
    cash_terms = []
    ap = []
    penalty = {}
    walk = s.eng._bagua_move_occ
    for u in sorted(land):
        terms = early[u]
        p = entered.get(u, 0) if u not in (last, award) else 0
        if not terms and u not in entered:
            continue
        y = linked(model, terms) if u not in old and u != source else 0
        q = linked(model, [*terms, p]) if u not in old and u != source else 0
        zone = sum(terms)
        gross = walk * (zone - y) + m.post_cost[u] * y
        score = m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff
        if u in m.camps:
            score = 0.0
            gross -= s.eng.camp_food(m.s2_end) * y
            ap.append(-y)
        else:
            if u in shops:
                score = max(score, -(3.0 + walk * reach.get(u, 10)))
            else:
                score = max(-0.25, score)
            amount = int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
            ap.append(amount * y)
        cash_terms.append(gross)
        penalty[u] = score
        cost.append(100 * walk * (zone + p - q))
        cost.append(round(100 * (score + rng.uniform(-0.02, 0.04))) * q)
        cost.append(6 * p)
    model.add(sum(ap) <= limit)
    if cash is not None:
        model.add(sum(cash_terms) <= cash)
    model.minimize(sum(cost) + round(bias * 100) * sum(ap))
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.linearization_level = 2
    solver.parameters.hint_conflict_limit = 400
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.random_seed = seed
    solver.parameters.max_time_in_seconds = cap
    status = solver.solve(model)
    if status not in (cp.FEASIBLE, cp.OPTIMAL):
        return
    road = [source]
    for a, b, edges in legs:
        road.extend(read_path(solver, edges, a, b)[1:])
    start = next(v for v, x in launch.items() if solver.value(x))
    end = next(v for v, x in exit_at.items() if solver.value(x))
    route = read_path(solver, transitions, start, end)
    handles = split(route, last, award)
    walks = {"camps": road, "foot": handles[last], "air": handles[award]}
    captured = set(old) | {source, award}
    spent = 0
    grade = 0.0
    for path in walks.values():
        for v in path[1:]:
            if v in captured:
                spent += walk
            else:
                captured.add(v)
                grade += penalty[v]
    return walks, {
        "paid": spent,
        "ap": solver.value(sum(ap)),
        "early": solver.value(sum(cash_terms)),
        "steps": [len(w) - 1 for w in walks.values()],
        "missed": sorted(shops - captured),
        "loss": round(grade, 3),
        "value": round(spent + grade, 3),
        "region": len(sites),
        "ends": [handles[last][-1], handles[award][-1]],
        "swap": bool(solver.value(swapped)),
        "reverse": backwards,
        "status": solver.status_name(status),
        "seconds": round(perf_counter() - started, 3),
    }


def complete(board, source, coast):
    """Play the second arm only on the live state that exposed its landing."""
    _, air, metadata = board.plans[coast]
    start = air[0]
    fliers = [t.team_id for t in source.s.teams if t.tile_id == start]
    runner = board.actor[board.wing]
    if len(fliers) != 1 or source.s.team(runner).tile_id != coast[-1]:
        return
    flyer = fliers[0]
    if flyer == runner:
        return
    next_crew = runner if metadata["swap"] else flyer
    snapshot = source.clone()
    for u in air[1:]:
        if u not in snapshot.s.occupied_tiles and not snapshot.move_and_resolve(
            flyer, u
        ):
            return
    if snapshot.s.team(flyer).tile_id != air[-1] and not snapshot.move_to_occupied(
        flyer, air[-1]
    ):
        return
    snapshot._live_stages = source._live_stages
    active = [t.team_id for t in snapshot.s.teams if t.team_id not in (runner, flyer)]
    active.append(next_crew)
    return (
        snapshot,
        active,
        {
            "day": snapshot.s.day,
            "walk": snapshot.total_otm - source.total_otm,
            "steps": len(air) - 1,
            "ends": metadata["ends"],
            "active": active,
            "switched": metadata["swap"],
        },
    )
