"""Optimize an entire low-income peninsula, including both ends of a flight.

A pedestrian has to reach the camps before their next payout reduction.
A second crew will land at an exposed high award. Plan the camp approaches,
the free endpoint of the first crew and the exit of the flying crew at once.
The model charges once for every fresh hex, and for each repeated visit.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import permutations
from random import Random

import networkx as nx

from solver.opening.handoff import path_leg, read_path
from solver.opening.traffic import _join


def outline(m, old, source, award, *, depth=25, final_dock=False):
    """Find the sparse side of the high-income component from geography."""
    nodes = set(m.bfs_dist(source))
    earn = {
        u
        for u in nodes
        if m.d.tiles[u].type == 201 and m.ev_ratio[u] >= m.marginal_ev_cutoff - 1e-8
    }
    if not earn or award in earn:
        return
    main = max(nx.connected_components(m.G.subgraph(earn)), key=len)
    if award in main or award not in nodes:
        return
    peninsula = nx.node_connected_component(m.G.subgraph(nodes - main), award)
    d = m.bfs_dist(award)
    camps = sorted((set(m.camps) & peninsula) - set(old))
    if len(camps) < 2:
        return
    wanted = set(camps)
    if final_dock:
        # The last camp can lie outside the poor region on the road
        # back into the interior. Reserve the far end of this district.
        others = (set(m.camps) & nodes) - set(old) - wanted
        if others:
            wanted.add(min(others, key=lambda v: (d[v], v)))
    wanted.update(
        u for u in set(m.camps) - set(old) if u in nodes and m.bfs_dist(source)[u] <= 4
    )
    if len(wanted) > 4:
        return
    seats = sorted(v for v in wanted if v not in camps)
    # Include trails between the beach and the lower-income strip. Every
    # high-income end must be able to continue towards the rest of the map.
    radius = max([d[source] + 1, depth] + [d[v] + 2 for v in wanted])
    ground = {u for u in nodes if d[u] <= radius}
    banned = (
        (
            set(m.wm_super_targets)
            | set(dict(m.wm_towers + m.supply_towers))
            | set(m.camps)
            | set(m.portals)
        )
        - set(old)
        - wanted
        - {award, source}
    )
    ground -= banned
    base = {u for u in ground if u in main and d[u] <= depth and u not in old}
    interior = {u for u in base if sum(v in main and v not in old for v in m.G[u]) >= 3}
    if not interior:
        return
    interior_dist = nx.multi_source_dijkstra_path_length(
        m.G.subgraph(ground), interior, weight=None
    )
    shore = {u for u in ground if u in peninsula and d[u] <= depth}
    eligible = {
        v
        for v in interior
        if any(u in shore or u == source or u in seats for u in m.G[v])
    }
    if not eligible:
        eligible = {
            v for v in interior if any(w in shore for u in m.G[v] for w in m.G[u])
        }
    # Keep the nearby level-three roads and prune the distant mainland.
    coast = {
        u
        for u in ground
        if u not in main or d[u] <= d[source] + 5 or any(v in shore for v in m.G[u])
    }
    ends = sorted((eligible & coast) or (coast & interior))
    return coast, sorted(camps), seats, ends, interior_dist


def partition(
    s,
    source,
    award,
    *,
    reverse=False,
    returning=False,
    depth=25,
    slack=5,
    seconds=8.0,
    seed=37,
    ap_limit=45,
    speed=0.28,
    offset=0.0,
    return_length=16,
    free_length=24,
    direction=1,
    final_dock=False,
):
    """Use real arcs with separate crossing dates and a shared first-visit bill."""
    from ortools.sat.python import cp_model as cp

    m = s.mm
    old = s.s.occupied_tiles
    area = outline(m, old, source, award, depth=depth, final_dock=final_dock)
    if not area:
        return
    land, camps, beaches, ends, reach = area
    if not ends:
        return
    normal = m.G.subgraph(land - {award})
    if source not in normal:
        return
    if any(v not in normal for v in camps + beaches):
        return
    land = set(nx.node_connected_component(normal, source))
    if not set(camps + beaches) <= land:
        return
    normal = m.G.subgraph(land)
    free = m.G.subgraph(land | {award})
    model = cp.CpModel()
    seen = defaultdict(lambda: defaultdict(list))
    legs = []

    def put(section, graph, start, to, length=None):
        targets = {v: model.new_bool_var("") for v in to if v in graph}
        if not targets:
            return False
        model.add_exactly_one(list(targets.values()))
        out = path_leg(
            model, graph, {start: 1}, targets, slack, length=length, direction=direction
        )
        if not out:
            return False
        edges, visits = out
        if length is not None:
            model.add(sum(edges.values()) <= length)
        legs.append((section, start, targets, edges))
        for u, b in visits.items():
            seen[u][section].append(b)
        return True

    camps = list(
        min(
            permutations(camps),
            key=lambda p: m.bfs_dist(beaches[-1] if beaches else source)[p[0]],
        )
    )
    if reverse:
        camps.reverse()
    position = source
    itinerary = beaches + camps
    if final_dock:
        itinerary = min(
            permutations(itinerary),
            key=lambda row: sum(m.bfs_dist(u)[v] for u, v in zip((source, *row), row)),
        )
    for v in itinerary:
        if not put("camps", normal, position, [v]):
            return
        position = v
    # After the last camp, either the pedestrian or the flyer can finish
    # on a remote merchant. Leave a path for the other to enter the core.
    shops = sorted((set(m.merchants) & land) - set(old))
    choices = sorted({position, *shops, *ends})
    if not put("foot", normal, position, ends if returning else choices, free_length):
        return
    if not put("air", free, award, choices if returning else ends, return_length):
        return
    model.add(
        sum(x for u in m.G[award] for x in seen[u]["camps"] + seen[u]["foot"])
        + int(bool(set(m.G[award]) & old))
        >= 1
    )
    cost = []
    ap = []
    amount = []
    penalty = {}
    rng = Random(seed)
    for u in sorted(land):
        opening = seen[u]["camps"]
        later = seen[u]["foot"] + seen[u]["air"]
        uses = opening + later
        if not uses:
            continue
        cost.append(100 * m.eng._bagua_move_occ * sum(uses))
        if u in old or u == source:
            continue
        bit = _join(model, uses)
        first = _join(model, opening)
        if u in m.camps:
            loss = 0.0
            ap.append(-first)
            amount.append((m.post_cost[u] - s.eng.camp_food(m.s2_end)) * first)
        else:
            loss = m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff
            if u not in shops:
                loss = max(-0.7, loss)
            else:
                loss = max(loss, -(2.0 + reach.get(u, 10) * 8.0))
            q = m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0
            ap.append(q * first)
            amount.append(m.post_cost[u] * first)
        penalty[u] = loss
        cost.append(
            round(
                100
                * (
                    loss
                    - m.eng._bagua_move_occ
                    + 0.055
                    + offset * rng.uniform(-1.0, 1.0)
                )
            )
            * bit
        )
    model.add(sum(ap) <= ap_limit)
    model.minimize(sum(cost) + round(100 * speed) * sum(ap))
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 1
    solver.parameters.linearization_level = 2
    solver.parameters.random_seed = seed
    status = solver.solve(model)
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return
    walks = defaultdict(list)
    for tag, a, targets, edges in legs:
        b = next(v for v, x in targets.items() if solver.value(x))
        seq = read_path(solver, edges, a, b)
        walks[tag] += seq[1:] if walks[tag] else seq
    if walks["foot"][0] != walks["camps"][-1]:
        raise ValueError("Inconsistent camp endpoint")
    selected = set()
    paid = 0
    loss = 0.0
    for tag in ("camps", "foot", "air"):
        for u in walks[tag][1:]:
            if u in selected or u == source or u in old:
                paid += m.eng._bagua_move_occ
            else:
                selected.add(u)
                loss += penalty[u]
    missing = set(shops) - selected
    return dict(walks), {
        "paid": paid,
        "ap": solver.value(sum(ap)),
        "early": solver.value(sum(amount)),
        "steps": [len(p) - 1 for p in walks.values()],
        "missed": sorted(missing),
        "loss": round(loss, 3),
        "value": round(paid + loss, 3),
        "region": len(land),
        "ends": [walks["foot"][-1], walks["air"][-1]],
        "size": len(shops),
        "status": solver.status_name(status),
        "seconds": round(solver.wall_time, 3),
    }
