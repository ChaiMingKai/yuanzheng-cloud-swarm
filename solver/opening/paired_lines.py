"""Undirected multi-stage construction from a coincident pair of departures.

The badges can be collected by either expedition. A connected multigraph
with a tower and an island exposure as its two odd vertices has an Euler
trail between them. Breaking that trail at the common unlock gives the
two actual itineraries. No order of badges on either arm is prescribed.
The carrier walk and both post-discount camp runs share the same cells.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, pairwise, permutations
from math import inf
from random import Random
from time import perf_counter

import networkx as nx

from solver.core.named_moves import use_named_moves
from solver.opening.frontier_relay import frontier_relay
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _rank_wm_towers


def pair(u, v):
    return (u, v) if u < v else (v, u)


def births(m):
    """Use the map to find common points attainable with both purchases."""
    home = m.bfs_dist(m.start_tile)
    gates = sorted(
        (d, v) for v, d in home.items() if v in m.portals and m.portals[v] not in home
    )
    candidates = {}
    for length, u in gates:
        if length > gates[0][0] + 4:
            break
        for way, delay in delayed_approaches(m, u):
            if not set(dict(m.swift_towers)).intersection(way):
                continue
            played = frontier_relay(m, way[1:], defer_trade=True)
            if not played:
                continue
            state, _ = played
            p = tuple(t.tile_id for t in state.s.teams)
            if p[1] != p[2]:
                continue
            k = (p, u, delay)
            if k not in candidates:
                candidates[k] = use_named_moves(state)
    yield from candidates.items()


class Atlas:
    def __init__(self, m):
        self.m = m
        self.rep = {u: min(u, m.portals.get(u, u)) for u in m.G}
        self.keys = defaultdict(list)
        for u, v in self.rep.items():
            self.keys[v].append(u)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.keys)
        self.passage = {}
        for a, b in m.G.edges:
            u, v = self.rep[a], self.rep[b]
            if u != v:
                self.passage[u, v] = a, b
                self.passage[v, u] = b, a
                self.graph.add_edge(u, v)

    def expand(self, origin, line, stop=None):
        """Recover exact gate crossings, including approaches that use only one shore."""
        assert self.rep[origin] == line[0]
        trail = [origin]
        for u, v in pairwise(line):
            a, b = self.passage[u, v]
            if trail[-1] != a:
                if self.m.portals.get(trail[-1]) != a:
                    raise ValueError("Unconnected approach")
                trail.append(a)
            trail.append(b)
        if stop is not None and trail[-1] != stop:
            if self.m.portals.get(trail[-1]) != stop:
                raise ValueError("Unconnected landing")
            trail.append(stop)
        return trail


def sketch(graph, terminals, fees, *, extra=0, reach=1.2, ports=(), vias=()):
    """Choose a union of alternative corridors from several metric trees.

    Near geodesics of all selected links are admitted, not just paths
    belonging to one particular spanning tree.
    """
    anchors = sorted(set(terminals) | set(vias))
    if len(anchors) < 2 or not set(anchors) <= set(graph):
        return

    def w(u, v, attr):
        return (fees[u] + fees[v]) * 0.5

    d = {a: nx.single_source_dijkstra_path_length(graph, a, weight=w) for a in anchors}
    net = nx.Graph()
    net.add_nodes_from(anchors)
    for u, v in combinations(anchors, 2):
        if v in d[u]:
            net.add_edge(u, v, weight=d[u][v])
    if not nx.is_connected(net):
        return
    tree = nx.minimum_spanning_tree(net)
    footprint = set(anchors)
    for a, b in sorted(net.edges()):
        length = d[a][b]
        bottleneck = max(
            tree[u][v]["weight"] for u, v in pairwise(nx.shortest_path(tree, a, b))
        )
        if length > reach * bottleneck + extra * 1.5:
            continue
        footprint.update(
            u for u in d[a] if d[a][u] + d[b][u] <= length + extra + 1.0e-6
        )
    # Keep a path to each extra portal when it is helpful to part of the
    # network. This can admit an entrance outside the initial tree.
    for u in ports:
        close = sorted((d[a][u], a) for a in anchors if u in d[a])
        if len(close) > 1 and close[0][0] < extra * 2:
            for _, a in close[:2]:
                footprint.update(nx.shortest_path(graph, u, a, weight=w))
    return graph.subgraph(footprint).copy()


@dataclass
class Plan:
    start: int
    target: int
    required: set
    graph: nx.Graph
    weight: float = 1.0


def geometries(
    state,
    atlas,
    *,
    scout=False,
    entry=None,
    exit_rank=0,
    tower_rank=0,
    tip_rank=0,
    stretch=0,
    travel=1,
    homeward=0,
    seed=1,
    flex=False,
    cross=0,
    traders=0,
):
    m = state.mm
    rates = m.marginal_ev_cutoff
    rep = atlas.rep
    home = set(m.bfs_dist(m.start_tile))
    island = set(m.G) - home
    bosses = set(m.badge_bosses)
    if not bosses <= island:
        return
    old = state.s.occupied_tiles
    station = state.s.team(1).tile_id
    origin = state.s.team(0).tile_id
    if any(len(m.G[v]) != 1 for v in bosses):
        return
    anchor = {v: next(iter(m.G[v])) for v in bosses}
    tower = _rank_wm_towers(m)[tower_rank][0]
    options = sorted(
        bosses, key=lambda v: -nx.shortest_path_length(atlas.graph, station, v)
    )
    if tip_rank >= len(options):
        return
    tip = options[tip_rank]
    end = tip if scout else anchor[tip]
    ordinary = {tip} if scout else set()
    wanted = bosses - ordinary
    island_camps = island & set(m.camps)
    remote_camps = sorted(island_camps, key=m.bfs_dist(end).get)
    local = set(m.camps) & home
    if not remote_camps or not local:
        return
    outer = sorted(local, key=m.bfs_dist(origin).get)
    west = outer[0]
    mandatory = (
        (m.badge_set - bosses) | {anchor[u] for u in wanted} | {station, tower, end}
    )
    # Find an inland camp close enough to a required badge to justify the
    # first deadline, or leave it for the post-discount crew.
    under = min(
        local - {west}, key=lambda v: min(m.bfs_dist(v)[b] for b in home & m.badge_set)
    )
    if not homeward:
        mandatory.add(under)
    pending = {west} if not homeward else {west, under}
    if entry is not None:
        mandatory.add(rep[entry])
    first = m.bfs_dist(remote_camps[-1])
    gates = sorted(
        (first[u] + min(m.bfs_dist(v)[n] for n in local - {west, under}), u)
        for u, v in m.portals.items()
        if u in island and v in home and u != m.portals.get(entry)
    )
    if exit_rank >= len(gates):
        return
    door = gates[exit_rank][1]
    gate = rep[door]
    if cross and entry is not None:
        other = sorted(
            (
                m.bfs_dist(m.portals[entry])[u]
                + min(m.bfs_dist(v)[c] for c in home & m.badge_set),
                u,
            )
            for u, v in m.portals.items()
            if u in island and rep[u] not in {gate, rep[entry]}
        )
        if not other:
            return
        mandatory.add(rep[other[0][1]])
    shop_set = set(m.merchants) & island
    if traders and entry:
        # Optional markets close to the early tree. Keep the last ones
        # available to the trip that returns to the mainland.
        def via(v):
            d = m.bfs_dist(v)
            anchors = sorted(mandatory & island)
            return min(
                (d[u] + d[w] - m.bfs_dist(u)[w] for u, w in combinations(anchors, 2)),
                default=inf,
            )

        back = m.bfs_dist(door)

        def insertion(u):
            d = m.bfs_dist(u)
            bonus = (
                12
                if any(
                    d[v] + d[w] == m.bfs_dist(v)[w] for v, w in combinations(bosses, 2)
                )
                else 0
            )
            return via(u) - 0.88 * (back[u] + first[u] - first[door]) - bonus

        extra = sorted(shop_set, key=lambda u: (insertion(u), u))
        mandatory.update(extra[:traders])
    blocked = set(m.wm_super_targets) | set(dict(m.supply_towers + m.wm_towers))
    blocked -= {tower} | ordinary
    eligible = (set(atlas.graph) - blocked - {gate}) - (
        set(m.camps) - mandatory - island_camps
    )
    if cross > 1 and entry is not None:
        d = m.bfs_dist(station)
        eligible -= {u for u in m.G[entry] if d[u] >= d[entry] and u not in mandatory}
    rng = Random(seed)
    fee = {}
    for v in atlas.graph:
        loss = max(0.0, m.post_cost[v] - m.base_exp[v] / rates)
        toll = m.pre_tax[v] + loss + travel
        if v in m.camps:
            toll = 3.0
        if v in m.merchants:
            toll = 2.0
        if v in m.portals:
            toll = 50.0
        fee[v] = (10 if v in old else toll) * rng.uniform(0.99, 1.01)
    pre = sketch(
        atlas.graph.subgraph(eligible),
        mandatory,
        fee,
        extra=39 * stretch,
        reach=1.15 + 0.22 * stretch,
        ports=() if not flex else set(m.portals) & eligible,
    )
    if pre is None:
        return
    first_leg = Plan(tower, end, mandatory, pre)
    left = (home - set(m.portals) - blocked - {tower}) - (set(m.camps) - pending)
    if entry:
        left.add(entry)
    after = {origin, *pending}
    finish = max(pending, key=m.bfs_dist(origin).get)
    choices = {
        u: float(max(0, m.post_cost[u] - m.base_exp[u] / rates) + 3)
        if u not in old
        else 8.0
        for u in left
    }
    local_graph = sketch(
        m.G.subgraph(left | {origin}),
        after,
        choices,
        extra=18 + 10 * stretch,
        reach=1.45,
    )
    # Include the already opened roads to the station even when the first
    # shortest path chose a parallel lane. The fee of these roads is shared.
    if local_graph is None:
        return
    zone = set(local_graph)
    direct = m.bfs_dist(origin)
    goal = m.bfs_dist(finish)
    zone.update(u for u in left if direct[u] + goal[u] <= direct[finish] + 2 + stretch)
    local_graph = m.G.subgraph(zone).copy()
    far = set(island) - set(m.portals) - wanted | {door}
    last = {end, door, *remote_camps}
    if traders:
        last.update(shop_set - mandatory - set(pre))
    order = (end, *remote_camps, door)
    sea_cost = {v: (1.0 if v in m.merchants else 13.0) for v in far}
    sea_graph = sketch(
        m.G.subgraph(far), last, sea_cost, extra=28 + 27 * stretch, reach=1.35
    )
    if sea_graph is None:
        return
    marks = {
        t for t in m.merchants if t in island and t not in sea_graph and t not in pre
    }
    reserve = Plan(origin, finish, after, local_graph)
    outbound = Plan(end, door, last, sea_graph)
    carrier = min(
        permutations(sorted(wanted)),
        key=lambda row: sum(m.bfs_dist(a)[b] for a, b in pairwise(row)),
    )
    if not scout and carrier[-1] == tip:
        carrier = carrier[::-1]
    return (first_leg, reserve, outbound), carrier, order, marks


class Lines:
    """Two terminal units supply every mandatory vertex along used edges.

    Flow columns are continuous certificates of reachability. Route edges,
    captures and visits remain integers. A different pair of physical paths
    may certify each landmark, using the same selected edge capacities.
    """

    def __init__(self, model, plan, auxiliary, *, extra=(), flow=True):
        self.plan = plan
        a, b, g = plan.start, plan.target, plan.graph
        self.arc = arc = {pair(u, v): model.new_int_var(0, 2, "") for u, v in g.edges}
        self.visits = {}
        self.seen = {}
        self.active = set()
        for u in g:
            endpoint = int(u == a) + int(u == b)
            val = self.visits[u] = model.new_int_var(0, len(g[u]) + 1, "")
            lit = self.seen[u] = model.new_bool_var("")
            model.add(sum(arc[pair(u, v)] for v in g[u]) + endpoint == 2 * val)
            model.add(val <= min(len(g[u]) + 1, 2 if len(g[u]) < 5 else 3) * lit)
            model.add(val >= lit)
            for v in g[u]:
                model.add(arc[pair(u, v)] <= 2 * lit)
            if u in plan.required:
                model.add(lit == 1)
        self.model = model
        self.auxiliary = auxiliary
        self.requirements = set(plan.required) | set(extra)
        if flow:
            for t in sorted(self.requirements):
                self.prove(t)
        else:
            self.prove(a)
        self.cuts = set()

    def prove(self, u):
        if u in self.active:
            return
        self.active.add(u)
        model = self.model
        p = self.plan
        source = self.seen[u]
        ends = Counter([p.start, p.target])
        balance = defaultdict(list)
        for (v, w), x in self.arc.items():
            f = model.new_int_var(-2, 2, "")
            self.auxiliary.add(f.index)
            model.add(f <= x)
            model.add(f >= -x)
            balance[v].append(f)
            balance[w].append(-f)
        for v, out in balance.items():
            model.add(sum(out) == (ends[v] - 2 * int(v == u)) * source)

    def detach(self, solver):
        graph = nx.Graph()
        graph.add_nodes_from(u for u, b in self.seen.items() if solver.value(b))
        graph.add_edges_from(e for e, x in self.arc.items() if solver.value(x))
        if nx.is_connected(graph):
            return 0
        count = 0
        for c in nx.connected_components(graph):
            if self.plan.start in c:
                continue
            boundary = sum(
                self.arc[pair(u, v)]
                for u in c
                for v in self.plan.graph[u]
                if v not in c
            )
            need = 2 - int(self.plan.target in c)
            for u in c:
                self.model.add(boundary >= need * self.seen[u])
            self.cuts.add(frozenset(c))
            count += 1
        return count

    def traverse(self, solver, rng):
        g = nx.MultiGraph()
        items = list(self.arc.items())
        rng.shuffle(items)
        for (u, v), x in items:
            for _ in range(solver.value(x)):
                g.add_edge(u, v)
        if not g:
            return [self.plan.start]
        trail = [self.plan.start]
        for a, b in nx.eulerian_path(g, source=self.plan.start):
            if trail[-1] != a:
                raise ArithmeticError("Broken physical arm")
            trail.append(b)
        if trail[-1] != self.plan.target:
            raise ArithmeticError("Inconsistent trail endpoints")
        return trail


def split_legs(plans, order, *, slack):
    early, standby, voyage = plans
    a, *camps, door = order
    first = camps[-1]
    g = voyage.graph
    d = nx.single_source_shortest_path_length(g, first)
    e = nx.single_source_shortest_path_length(g, door)
    remainder = voyage.required - set(order)
    detour = max((d[v] + e[v] - d[door] for v in remainder), default=0)
    part = g.subgraph(
        {u for u in g if d[u] + e[u] <= d[door] + max(slack, detour)}
    ).copy()
    prefix = g.subgraph(set(g) - {door}).copy()
    return (
        early,
        standby,
        Plan(a, first, {a, *camps}, prefix),
        Plan(first, door, {first, door, *remainder}, part),
    )


def award_paths(m, model, carrier, old, pre, *, axis=1, slack=1, allowance=0):
    from solver.macro.co_design import directions, linked

    ban = set(m.portals) | set(m.camps) | set(m.badge_bosses)
    area = set(m.bfs_dist(carrier[0])) - ban
    rows = []
    cells = defaultdict(list)
    for a, b in pairwise(carrier):
        result = directions(
            model, m.G.subgraph(area | {a, b}), {a: 1}, {b: 1}, extra=slack, axis=axis
        )
        if not result:
            return
        edges, visits = result
        rows.append((a, b, edges))
        for u, z in visits.items():
            if u != b:
                cells[u].append(z)
    extra = {}
    price = []
    for u, items in cells.items():
        used = linked(model, items)
        paid = pre.seen.get(u, int(u in old))
        if not allowance or u in old or u in m.merchants:
            model.add(used <= paid)
            price.append(m.eng._move_occupied * sum(items))
        else:
            add = extra[u] = model.new_bool_var("")
            model.add(add <= used)
            model.add(add + paid <= 1)
            model.add(used <= paid + add)
            price.append(m.eng._move_occupied * (sum(items) - add))
            price.append(
                add * ((m.max_normal_wm - m.wm_bonus[u]) / m.marginal_ev_cutoff)
            )
    if extra:
        model.add(sum(extra.values()) <= allowance)
    return rows, extra, price


def optimize(
    state,
    atlas,
    data,
    *,
    seconds=8.0,
    seed=45,
    hold=0,
    rush=0.05,
    late=0.02,
    flow=True,
    shop_bias=0.78,
    bonus=0,
    gate_slack=10,
    reduce=True,
    margin=0.0,
    restrict=None,
    tight=False,
    log=None,
):
    """Find pairings that trade a longer first arm against the cost after the badges."""
    from solver.alternative.fourth import cp
    from solver.macro.co_design import linked
    from solver.macro.commodity import LinearSolution

    m = state.mm
    started = perf_counter()
    model = cp.CpModel()
    plans, carrier, order, not_served = data
    phases = split_legs(plans, order, slack=gate_slack)
    if restrict is not None:
        phases = tuple(
            Plan(p.start, p.target, p.required, p.graph.subgraph(mask).copy())
            for p, mask in zip(phases, restrict)
        )
    for p in phases:
        if not p.required <= set(p.graph) or not nx.is_connected(p.graph):
            return
    auxiliary = set()
    lines = [
        Lines(model, p, auxiliary, flow=flow or i > 0) for i, p in enumerate(phases)
    ]
    old = set(state.s.occupied_tiles)
    own = {atlas.rep[v] for v in old}
    early, _local, _sea, _finish = lines
    answer = award_paths(
        m,
        model,
        carrier,
        old,
        early,
        axis=-1 if seed % 2 else 1,
        slack=1 + (seed % 3 == 0),
        allowance=bonus,
    )
    if not answer:
        return
    steps, additional, charge = answer
    prior = state.s.team(1).tile_id
    price = [*charge]
    food = []
    extra = []
    current = state.s.day
    quota = (
        state.s.food + (m.s1_end - current) * m.d.level_row(state.s.level)["daily_food"]
    )
    # The flown-in first boss has no walking charge. All bosses themselves
    # are compulsory, with the ordinary one already on the first arm.
    quota -= (
        sum(m.post_cost[v] + m.pre_tax[v] for v in carrier) - m.eng._move_unoccupied
    )
    price0 = m.eng._move_occupied
    price1 = m.eng._bagua_move_occ
    visits = defaultdict(list)
    for i, item in enumerate(lines):
        for v, n in item.visits.items():
            u = atlas.rep[v]
            used = item.seen[v]
            count = n - int((i == 0 and v == prior) or (i > 0 and v == item.plan.start))
            visits[u].append((i, count, used))
    for u in additional:
        visits.setdefault(u, [])
    rng = Random(seed)
    for u, items in visits.items():
        first = [b for i, n, b in items if i == 0]
        middle = [b for i, n, b in items if i < 3]
        all_ = [b for i, n, b in items]
        if u in additional:
            first.append(additional[u])
            middle.append(additional[u])
            all_.append(additional[u])
        s = linked(model, first) if u not in own else 0
        b = linked(model, middle) if u not in own else 0
        z = linked(model, all_) if u not in own else 0
        early_steps = sum(n for i, n, _ in items if i == 0) + additional.get(u, 0)
        late_steps = sum(n for i, n, _ in items if i in (1, 2))
        last_steps = sum(n for i, n, _ in items if i == 3)
        repeated = price0 * (early_steps - s) + price1 * (late_steps - b + s)
        revisit = price1 * (last_steps - z + b)
        loss = max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        if u in m.camps:
            loss = 0.0
        elif u in m.merchants:
            loss = shop_bias * (m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        value = m.post_cost[u]
        if u in m.camps:
            value -= m.eng.camp_food(m.s1_end)
        food.append(repeated + value * b + m.pre_tax[u] * s)
        extra.append(revisit + m.post_cost[u] * (z - b))
        price.append(
            repeated
            + revisit
            + m.pre_tax[u] * s
            + (loss + rng.uniform(-0.045, 0.045)) * z
        )
    # Include all movement in the shared early cash constraint.
    award_road = price0 * (
        sum(x for _, _, edges in steps for x in edges.values())
        - len(steps)
        - sum(additional.values())
    )
    food.append(award_road)
    deficit = model.new_int_var(0, 4800, "")
    model.add(sum(food) <= int(quota - hold) + deficit)
    model.minimize(sum(price) + sum(food) * rush + sum(extra) * late + 0.12 * deficit)
    setup = perf_counter() - started
    notes = {
        "vertices": [len(p.graph) for p in phases],
        "setup": round(setup, 3),
        "budget": int(quota),
        "reserved": hold,
        "missed": sorted(not_served),
        "flow": len(auxiliary),
    }
    if reduce:
        relax = LinearSolution(max(2.0, seconds * 0.73), seed, auxiliary=auxiliary)
        relaxed = relax.solve(model, relax=True)
        notes.update(lp=round(perf_counter() - started - setup, 3))
        if relaxed not in (cp.FEASIBLE, cp.OPTIMAL):
            if log:
                log("relaxation failed", notes)
            return
        notes.update(lp_cost=round(relax.objective_value, 2))
        # Keep complete paths for every terminal. The variable edges
        # of the LP supply extra streets, including fractional branches.
        sizes = []
        keep = []
        for j, line in enumerate(lines):
            g = line.plan.graph
            req = line.plan.required
            x = relax.x

            def price(u, v, attr, line=line, x=x):
                activity = x[line.arc[pair(u, v)].index]
                return (
                    0.11
                    + max(0.0, 1.0 - activity)
                    + 0.2 * (1.0 - x[line.seen[v].index])
                )

            alive = {e for e, b in line.arc.items() if x[b.index] > 0.0001}
            for u in sorted(req):
                walk = nx.shortest_path(g, line.plan.start, u, weight=price)
                alive.update(pair(a, b) for a, b in pairwise(walk))
            used = {u for e in alive for u in e}
            if margin:
                used.update(
                    u
                    for u in list(g)
                    if u not in used
                    and rng.random() < margin
                    and sum(v in used for v in g[u]) >= 2
                )
            if tight:
                st = line.plan.start
                must = {v for v in used if x[line.seen[v].index] > 0.68}
                cover = {a for a, b in line.arc if x[line.arc[a, b].index] > 0.82}
                steps = {st}
                for end in sorted(req | must | cover):
                    steps.update(nx.shortest_path(g, st, end, weight=price))
                used = steps | {v for v in used if x[line.seen[v].index] >= 0.6}
            keep.append(used)
            sizes.append(len(used))
        notes.update(kept=sizes)
        if log:
            log("corridors", notes)
        if any(sz < len(item.plan.graph) for sz, item in zip(sizes, lines)):
            result = optimize(
                state,
                atlas,
                data,
                seconds=seconds,
                seed=seed,
                hold=hold,
                rush=rush,
                late=late,
                flow=flow,
                shop_bias=shop_bias,
                bonus=bonus,
                gate_slack=gate_slack,
                reduce=False,
                restrict=keep,
                log=log,
            )
            if result:
                result[-1]["relaxation"] = notes
            return result
    while perf_counter() - started < setup + seconds:
        elapsed = perf_counter() - started
        solver = LinearSolution(
            max(0.23, seconds + setup - elapsed), seed, auxiliary=auxiliary
        )
        result = solver.solve(model)
        notes.update(
            status=solver.status_name(result),
            seconds=round(perf_counter() - started, 3),
        )
        if result not in (cp.OPTIMAL, cp.FEASIBLE):
            if log:
                log("no lines", notes)
            return
        cuts = sum(segment.detach(solver) for segment in lines)
        if cuts:
            notes["cuts"] = notes.get("cuts", 0) + cuts
            continue
        notes.update(
            cash=solver.value(sum(food)),
            exit=solver.value(sum(extra)),
            price=round(solver.objective_value, 2),
            new=solver.value(sum(additional.values())),
        )
        if log:
            log("arms", notes)
        return lines, steps, solver, notes


def unfold(state, atlas, solution, seed, *, samples=6):
    """Different Euler decompositions have different departure calendars."""
    from solver.opening.handoff import read_path

    lines, steps, solver, _notes = solution
    rng = Random(seed)
    station = state.s.team(1).tile_id
    harvest = []
    for a, b, edges in steps:
        seq = read_path(solver, edges, a, b)
        harvest.extend(seq[1:] if harvest else seq)
    seen = set()
    for _ in range(samples):
        axis, home, side, late = [item.traverse(solver, rng) for item in lines]
        for i, u in enumerate(axis):
            if u != station:
                continue
            a = atlas.expand(station, axis[i::-1])
            b = atlas.expand(station, axis[i:])
            stamp = tuple(a), tuple(b), tuple(home), tuple(side), tuple(late)
            if stamp in seen:
                continue
            seen.add(stamp)
            yield a, b, harvest, home, side, late


def calendars(state, atlas, solution, seed, *, samples=6, repricing=False):
    """Only compare proposals that can be scheduled through real commands."""
    from itertools import product

    from solver.macro.camp_windows import _camp_paths
    from solver.opening.junction import _execute

    m = state.mm
    seen = set()
    after = set()
    for a, b, prizes, local, camps, exit_ in unfold(
        state, atlas, solution, seed, samples=samples
    ):
        if not prizes:
            continue
        for lead in (1, 2):
            s = state.clone()
            if not _execute(s, {1: a, 2: b}, m.s1_end + 2, lead):
                continue
            if not s.scroll_and_resolve(1, prizes[0]):
                continue
            if not all(
                v in s.s.occupied_tiles or s.move_and_resolve(1, v) for v in prizes[1:]
            ):
                continue
            if not s.eng.has_bagua(s.s) or s.team_wm_remaining(1) < 2:
                continue
            front = (
                tuple((t.tile_id, t.action_times) for t in s.s.teams),
                s.s.day,
                s.s.food,
                frozenset(s.s.occupied_tiles),
                s.wm_gained,
                tuple(exit_),
            )
            if front in after:
                continue
            after.add(front)
            west = [tuple(local)]
            wing = [tuple(camps)]
            if repricing:
                old = s.s.occupied_tiles
                left = list(
                    dict.fromkeys(v for v in local if v in m.camps and v not in old)
                )
                right = list(
                    dict.fromkeys(v for v in camps if v in m.camps and v not in old)
                )
                if left:
                    west.extend(list(_camp_paths(s, 0, left))[:4])
                if right:
                    wing.extend(list(_camp_paths(s, 2, right, island=True))[:4])
            for home_leg, remote_leg, owner in product(
                dict.fromkeys(west), dict.fromkeys(wing), (0, 2)
            ):
                z = s.clone()
                if not _execute(z, {0: home_leg, 2: remote_leg}, m.s1_end + 4, owner):
                    continue
                key = (
                    z.s.day,
                    tuple((t.tile_id, t.action_times) for t in z.s.teams),
                    z.s.food,
                    z.wm_gained,
                    frozenset(z.s.occupied_tiles),
                )
                if key in seen:
                    continue
                trial = z.clone()
                if not _execute(
                    trial, {2: exit_}, m.s2_end, 2
                ) or not trial.fixed_teleport(2, exit_[-1]):
                    continue
                seen.add(key)
                info = solution[-1] | {
                    "lengths": list(map(len, (a, b, home_leg, remote_leg, exit_))),
                    "first": lead,
                    "owner": owner,
                    "badge": s.s.day,
                    "toll": s.total_otm,
                    "day": z.s.day,
                    "food": z.s.food,
                    "otm": z.total_otm,
                    "camp": z.camp_food_gained,
                    "landing": trial.s.day,
                    "final_otm": trial.total_otm,
                    "door": exit_[-1],
                }
                yield z, trial, info


def departures(m, parts, seed, log):
    """Rank live island exits by food, used charges and remaining crew days."""
    from solver.macro.road_network import merchant_debt
    from solver.sweep.global_milp import legalize_opening, portfolio_estimate

    atlas = Atlas(m)
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    home = set(m.bfs_dist(m.start_tile))
    away = set(m.G) - home
    possible = []
    for (positions, via, delay), s in births(m):
        early = min((v for v in m.camps if v in home), key=m.bfs_dist(positions[0]).get)
        value = m.bfs_dist(early)[positions[0]] + min(
            m.bfs_dist(early)[v] for v in m.badge_set & home
        )
        value += min(m.bfs_dist(m.portals[via])[v] for v in away & m.badge_set)
        value += m.bfs_dist(positions[1])[via]
        if delay is None:
            value += 4
        else:
            value += m.bfs_dist(positions[0])[delay]
        possible.append((value, via, positions, delay, s))
    order = sorted(possible, key=lambda row: row[0])
    rng = Random(seed)
    top = {}
    count = 0
    log("unlocked", [(i, gate, p, delay) for i, gate, p, delay, _ in order])
    for j in range(14):
        slot = 0 if j < 6 else (j // 2) % min(len(order), 3)
        _, gate, pos, delay, state = order[slot]
        if "south" in parts:
            _, gate, pos, delay, state = min(
                order, key=lambda row: (row[1] == order[0][1], row[0])
            )
        width = (0.02, 0.1, 0.24, 0.13, 0.3, 0.25, 0.35)[j % 7]
        market_count = max(0, len(set(m.merchants) & away) - 1)
        cross = 0 if "open" in parts else 2 if j % 5 != 3 else 1
        k = seed + 77 * j
        board = geometries(
            state,
            atlas,
            entry=gate,
            cross=cross,
            traders=market_count if j % 6 != 4 else max(0, market_count - 1),
            seed=k,
            stretch=width,
            scout="scout" in parts,
            homeward=int("divide" in parts),
            travel=rng.choice([1, 1, 4, 8]),
        )
        if not board:
            continue
        solution = optimize(
            state,
            atlas,
            board,
            seconds=6.7,
            seed=k,
            hold=(210, 262, 315, 145)[j % 4],
            rush=(0.03, 0.068, 0.145, 0.018)[j % 4],
            late=rng.uniform(0.009, 0.045),
            shop_bias=(0.22, 0.38, 0.67, 0.17)[j % 4],
            tight=True,
            bonus=0 if j < 4 else j % 3,
            log=log,
        )
        if not solution:
            continue
        for z, trial, desc in calendars(
            state, atlas, solution, seed=k, samples=3, repricing=True
        ):
            if any(v in away and v not in z.s.occupied_tiles for v in m.camps):
                continue
            if z.s.team(2).tile_id not in away or z.s.team(0).tile_id not in home:
                continue
            count += 1
            left = set(m.camps) - trial.s.occupied_tiles
            stranded = sorted(set(m.merchants) & away - trial.s.occupied_tiles)
            estimate = portfolio_estimate(trial, ledger)
            saved = len(left) * (
                m.eng.camp_food(trial.s.day) - m.eng.camp_food(m.s2_end)
            )
            capacity = m.d.season["daily_action_recovery"]
            slots = [
                b.team_ap_avail(t) + (m.s2_end - b.s.day) * capacity
                for b, t in ((z, 0), (trial, 2))
            ]
            balance = (
                trial.s.food
                + (m.s2_end - trial.s.day) * m.d.level_row(trial.s.level)["daily_food"]
            )
            debt = merchant_debt(trial) + saved + 25 * len(stranded)
            lost = max(0, m.s2_end - z.s.day) * capacity
            delay_cost = (
                max(0, 4 - lost // max(1, capacity)) * 27
                + max(0, min(slots) - 50) * -0.8
            )
            value = estimate - m.marginal_ev_cutoff * (
                debt + delay_cost - 0.027 * balance
            )
            info = desc | {
                "gate": gate,
                "birth": pos,
                "delay": delay,
                "actions": slots,
                "omitted": stranded,
                "balance": balance,
                "estimate": round(value, 3),
                "id": j,
            }
            signature = (
                tuple(sorted((set(m.merchants) | set(m.camps)) & z.s.occupied_tiles)),
                z.s.day,
                z.s.team(2).tile_id,
                z.team_wm_remaining(1),
            )
            if not top or value > max(x[0] for x in top.values()):
                log("proven departure", count, info)
            if signature not in top or value > top[signature][0]:
                top[signature] = value, z, info
    log("schedules", count, len(top))
    for item in sorted(top.values(), key=lambda p: -p[0]):
        legalize_opening(item[1])
        yield item
