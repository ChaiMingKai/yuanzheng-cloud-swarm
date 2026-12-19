"""Choose a free transfer point between two island crews.

Build one path model for the approach, exposure of badge bosses, charged
walks, camps and exit. The pioneering crew may leave the last branch at any
eligible point. A carrier can take the last few fresh tiles after flying in.
The turn, the permitted encounters and the two outbound roads interact via
actual shared vertices. Only the live session can accept any of these plans.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

import networkx as nx

from solver.opening.traffic import _join


def path_leg(model, graph, starts, stops, slack, *, length=None, direction=0):
    """One simple path between selectable endpoint sets, including zero steps."""
    if not starts or not stops:
        return None
    d = nx.multi_source_dijkstra_path_length(graph, starts, weight=None)
    f = nx.multi_source_dijkstra_path_length(graph, stops, weight=None)
    bound = max(
        (
            z[b]
            for a in starts
            for z in [nx.single_source_shortest_path_length(graph, a)]
            for b in stops
            if b in z
        ),
        default=-1,
    )
    if bound < 0:
        return None
    bound += slack
    if length is not None:
        bound = min(bound, length)
    nodes = sorted(v for v in d if v in f and d[v] + f[v] <= bound)
    if not nodes:
        return
    index = {u: k + 1 for k, u in enumerate(nodes)}
    for row in (starts, stops):
        for u, lit in row.items():
            if u not in index:
                model.add(lit == 0)
    rank = {u: (d[u] - (f[u] if len(stops) == 1 else 0), direction * u) for u in nodes}
    arc, steps, incoming = [], {}, defaultdict(list)
    for u in nodes:
        if u in starts:
            arc.append((0, index[u], starts[u]))
        if u in stops:
            arc.append((index[u], 0, stops[u]))
        present = model.new_bool_var("")
        arc.append((index[u], index[u], ~present))
        for v in graph[u]:
            if v not in index or d[u] + 1 + f[v] > bound:
                continue
            if direction and rank[u] >= rank[v]:
                continue
            if (len(starts) == 1 and v in starts) or (len(stops) == 1 and u in stops):
                continue
            x = steps[u, v] = model.new_bool_var("")
            arc.append((index[u], index[v], x))
            incoming[v].append(x)
    model.add_circuit(arc)
    model.add(sum(steps.values()) <= bound)
    visits = {}
    for u, edges in incoming.items():
        bit = visits[u] = model.new_bool_var("")
        model.add(sum(edges) == bit)
    return steps, visits


def frontiers(graph, end, allowance):
    """Reserve each possible fresh suffix on the final ascent exactly once."""
    todo = [(end,)]
    while todo:
        p = todo.pop()
        yield tuple(reversed(p))
        if len(p) > allowance:
            continue
        for u in sorted(graph[p[-1]]):
            if u not in p:
                todo.append((*p, u))


def read_path(solver, vars_, begin, end):
    links = {u: v for (u, v), val in vars_.items() if solver.value(val)}
    seq = [begin]
    while seq[-1] != end:
        seq.append(links.pop(seq[-1]))
    if links:
        raise ValueError("Orphaned component in island path")
    return seq


def joint(
    m,
    origin,
    cross,
    road,
    carrier,
    returning,
    *,
    scout=None,
    allowance=3,
    seconds=3.0,
    slack=5,
    seed=1,
    hurry=0.05,
    after=1.25,
    hard_cash=None,
    force_relay=False,
    late_access=(),
):
    """Optimize all legs and choose where to hand over, with separate food clocks."""
    from ortools.sat.python import cp_model as cp

    region = set(m.bfs_dist(origin))
    bosses = set(m.badge_bosses)
    if not bosses <= region or len(road) < 2 or not returning:
        return
    oldcost, newcost = m.eng._move_occupied, m.eng._bagua_move_occ
    tip = road[-1]
    camps = region & set(m.camps)
    doors = region & set(m.portals)
    needed = region & m.badge_set - bosses
    excluded = doors - {origin, cross, returning[-1]}
    open_area = region - bosses - excluded
    outward = m.G.subgraph(open_area - {returning[-1]})
    if scout or tip not in m.G[carrier[0]]:
        allowance = 0
    if not set(road) <= set(outward):
        return
    choices = list(frontiers(outward, tip, allowance))
    if force_relay:
        choices = [seq for seq in choices if len(seq) > 1]
    if not choices:
        return
    model = cp.CpModel()
    arg = {seq: model.new_bool_var("") for seq in choices}
    model.add_exactly_one(list(arg.values()))
    split = {
        u: _join(model, [b for p, b in arg.items() if p[0] == u])
        for u in sorted({seq[0] for seq in choices})
    }
    present = defaultdict(lambda: defaultdict(list))
    extra = defaultdict(list)
    legs = []
    work = []

    def put(tag, graph, left, right, width):
        if not set(left) <= set(graph) or not set(right) <= set(graph):
            return False
        ans = path_leg(model, graph, left, right, width)
        if not ans:
            return False
        edges, visits = ans
        legs.append((tag, left, right, edges))
        for v, b in visits.items():
            present[v][tag].append(b)
        return True

    for seq, b in arg.items():
        for u in seq[1:]:
            extra[u].append(b)
    if cross is not None and not put("main", outward, {origin: 1}, {cross: 1}, slack):
        return
    for a, b in pairwise(road[:-1]):
        if not put("isle", outward, {a: 1}, {b: 1}, slack):
            return
    if not put("isle", outward, {road[-2]: 1}, split, slack):
        return
    for a, b in pairwise(carrier):
        available = outward.nodes | {a, b}
        if not put("award", m.G.subgraph(available), {a: 1}, {b: 1}, slack + 2):
            return
    root = {scout: 1} if scout else split
    late = False
    shore = m.G.subgraph(region - excluded)
    for v in returning:
        late |= v not in camps
        if not put(
            "exit" if late else "camp",
            shore,
            root,
            {v: 1},
            slack + 4 if late else slack + 1,
        ):
            return
        root = {v: 1}

    charge = []
    outflow = []
    early = []
    costs = []
    prizes = []
    for u in sorted(region):
        groups = present[u]
        advance = groups["main"] + groups["isle"]
        carried = groups["award"] + extra[u]
        before = advance + carried
        camp = groups["camp"]
        later = groups["exit"]
        allvis = before + camp + later
        if not allvis:
            if u in needed or u in late_access:
                return
            continue
        if u not in bosses and u != origin:
            fresh = _join(model, advance)
            pre = _join(model, before)
            bycamp = _join(model, before + camp)
            seen = _join(model, allvis)
            if u in needed:
                model.add(fresh == 1)
            if u in late_access:
                model.add(seen == 1)
            if extra[u]:
                model.add(sum(extra[u]) + fresh <= 1)
            if carried:
                if u in camps or u in doors:
                    model.add(pre == fresh)
                charge.append(pre - fresh)
                # Spending a charge on ordinary ground replaces a later filler.
                penalty = (
                    m.max_normal_wm - m.wm_bonus.get(u, 0)
                ) / m.marginal_ev_cutoff
                costs.append(round(100 * penalty) * (pre - fresh))
            preprice = m.pre_tax[u] + m.post_cost[u]
            postprice = m.post_cost[u]
            if u in camps:
                net = -50
                rebate = m.eng.camp_food(m.s1_end)
            else:
                net = postprice - m.base_exp[u] / m.marginal_ev_cutoff
                rebate = 0
            if u in doors:
                net = postprice
            elif u in m.merchants:
                prizes.append((u, seen))
            elif u not in camps:
                net = max(-1.0, net)
            outflow.append((preprice - oldcost - rebate) * pre)
            early.append((postprice - newcost - rebate) * (bycamp - pre))
            costs.append(round(100 * (net - newcost)) * seen)
            costs.append(100 * (m.pre_tax[u] + newcost - oldcost) * pre)
            costs.append(round(100 * after) * (seen - bycamp))
        elif u in bosses:
            # Charge each boss once outside this variable budget.
            before = []
        outflow.append(oldcost * sum(before))
        early.append(newcost * sum(camp))
        costs.append(100 * oldcost * sum(before))
        costs.append(100 * newcost * sum(camp + later))
    model.add(sum(charge) <= allowance)
    if force_relay:
        model.add(sum(charge) > 0)
    cash = sum(outflow) + sum(early)
    if hard_cash is not None:
        model.add(cash <= hard_cash)
    work.extend(costs)
    work.append(round(hurry * 100) * cash)
    model.minimize(sum(work))
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.linearization_level = 2
    solver.parameters.relative_gap_limit = 0.00005
    status = solver.solve(model)
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return
    result = defaultdict(list)
    for tag, left, right, edges in legs:
        a = next(k for k, x in left.items() if solver.value(x))
        b = next(k for k, x in right.items() if solver.value(x))
        seq = read_path(solver, edges, a, b)
        if result[tag] and result[tag][-1] != a:
            raise ValueError("Inconsistent endpoints in route")
        result[tag].extend(seq[1:] if result[tag] else seq)
    branch = next(p for p, b in arg.items() if solver.value(b))
    if scout:
        result["isle"].append(scout)
    if not result["award"]:
        result["award"] = [carrier[0]]
    result["award"] = list(branch[1:]) + result["award"]
    return dict(result), {
        "handoff": branch,
        "carrier": tuple(carrier),
        "tip": tip,
        "scout": scout,
        "charge": solver.value(sum(charge)),
        "exit": returning[-1],
        "cash": solver.value(cash),
        "alignment": round(solver.value(sum(costs)) / 100, 3),
        "shops": [v for v, bit in prizes if solver.value(bit)],
        "status": solver.status_name(status),
        "seconds": round(solver.wall_time, 3),
    }
