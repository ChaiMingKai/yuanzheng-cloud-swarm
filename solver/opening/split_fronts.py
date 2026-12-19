"""Two-front opening search for maps with badge bosses across a fixed portal.

Enumerate the first crossing and the merit tower independently. Rank each
component's waypoint permutations by the marginal cost of its growing road,
then schedule the two trails jointly against the live daily food and AP.
"""
from __future__ import annotations

from itertools import permutations, product
from heapq import heappush, heappop
from math import inf

from solver.core.model import SimSession
from solver.opening.planner import _run_day1_relay, _execute_phase_b_exact


def _road(adj, weights, old, src, targets, walk):
    q = [(0., src)]
    dist = {src: 0.}
    parent = {}
    while q:
        d, u = heappop(q)
        if d != dist[u]:
            continue
        if u in targets:
            path = []
            while u != src:
                path.append(u)
                u = parent[u]
            return path[::-1]
        for v in adj[u]:
            alt = d + (walk if v in old else weights[v])
            if alt < dist.get(v, inf):
                dist[v] = alt
                heappush(q, (alt, v))
                parent[v] = u
    return None


def branch_walks(mm, old, start, tip, end, *, avoid=(), before_bagua=True,
                 path_limit=128, keep=8):
    """Price inbound and outbound shortest routes through a required stop.

    Every repeated step pays the owned-tile movement cost. A shared stem
    can be cheaper than two separate shortest paths, even if an isolated
    inbound leg has a lower paving cost. Callers must replay timing, buffs
    and any other crews' approaches. Only regular movement is considered.
    """
    from itertools import islice
    import networkx as nx

    if path_limit < 1 or keep < 1:
        return
    forbidden = set(avoid) - {start, tip, end}
    graph = nx.subgraph_view(mm.G, filter_node=lambda u: u not in forbidden)
    if not all(u in graph for u in (start, tip, end)):
        return
    try:
        legs = [list(islice(nx.all_shortest_paths(graph, a, b), path_limit))
                for a, b in ((start, tip), (tip, end))]
    except nx.NetworkXNoPath:
        return

    prior = set(old) | {start}
    walk = mm.eng._move_occupied if before_bagua else mm.eng._bagua_move_occ
    rate = mm.marginal_ev_cutoff
    cells = {u for leg in legs for path in leg for u in path}
    costs = {u: ((mm.pre_tax[u] if before_bagua else 0)
                 + max(0., mm.post_cost[u] - mm.base_exp[u]/rate))
             for u in cells-prior}
    best = {}
    for incoming, outgoing in product(*legs):
        route = incoming + outgoing[1:]
        new = frozenset(route)-prior
        score = sum(costs[u] for u in new) + (len(route)-1-len(new))*walk
        if new not in best or (score, route) < best[new]:
            best[new] = score, route
    yield from sorted(best.values())[:keep]


def _fronts(mm, start, goals, terminal, trunk, adj, prices, radius, walk):
    # Cells can be visited several times, but only the first visit needs AP.
    old = set(trunk) | {start}
    camp = set(mm.camps)
    candidates = {}
    for order in permutations(goals):
        for mult in (0.85, 1.65):
            route = [start]
            seen = old.copy()
            for target in (*order, terminal):
                if target is None or target in seen:
                    continue
                goals_here = set(adj[target]) if target in mm.badge_bosses or target == terminal else {target}
                if seen & goals_here and target != terminal:
                    continue
                steps = _road(adj, prices, seen, route[-1], goals_here, walk * mult)
                if steps is None:
                    break
                route.extend(steps)
                seen.update(steps)
            else:
                # Detour via near camps only if the out-and-back fits the radius.
                for r in radius:
                    trail = list(route)
                    for c in sorted(camp - seen):
                        if not r:
                            break
                        dd = mm.bfs_dist(c)
                        d, j = min((dd.get(x, 999), k) for k, x in enumerate(trail))
                        if d > r:
                            continue
                        i, k = max(0, j-r-1), min(len(trail)-1, j+r+1)
                        before = old | set(trail[:i+1])
                        a = _road(adj, prices, before, trail[i], {c}, walk)
                        if not a:
                            continue
                        b = _road(adj, prices, before | set(a), c, {trail[k]}, walk)
                        if b is None:
                            continue
                        trial = trail[:i+1] + a + b + trail[k+1:]
                        taken = old | set(trial)
                        if all((set(adj[g]) & taken if g in mm.badge_bosses else g in taken) for g in goals):
                            trail = trial
                    fresh = set(trail) - old
                    loss = sum(prices[u] for u in fresh) + walk * (len(trail)-1-len(fresh))
                    sig = trail[-1], tuple(sorted(fresh & camp))
                    if sig not in candidates or loss < candidates[sig][0]:
                        candidates[sig] = (loss, trail)
    return sorted(candidates.values())


def split_openings(mm, *, radius=(0, 1, 2), keep=4, reverse=False):
    """Yield (session, metadata) from an empty map, without reading routes.

    Designed for high-buy openings. Each candidate uses a single fixed pair
    for access, with one unbuffed crew paving up to the badge bosses.
    """
    if not mm.badge_bosses or not mm.wm_towers or keep <= 0:
        return
    home = mm.start_comp
    comp = mm.mg.component_of
    local = [x for x in mm.badges if comp[x] == home]
    remote = [x for x in mm.badges if comp[x] != home]
    if not remote or max(len(local), len(remote)) > 6:
        return
    if any(comp[x] == home for x in mm.badge_bosses):
        return
    adj = {u: tuple(sorted(mm.G[u])) for u in mm.G}
    walk = mm.eng._move_occupied
    prices = {u: mm.pre_tax[u] + max(0., mm.post_cost[u] - mm.base_exp[u] / mm.marginal_ev_cutoff)
              for u in mm.G}
    for c in mm.camps:
        prices[c] = 1.
    for u in set(mm.trainings + mm.bosses) | set(dict(mm.wm_towers + mm.supply_towers)) | set(mm.portals):
        prices[u] = inf
    dist = mm.bfs_dist(mm.start_tile)
    for u in mm.merchants:
        if dist.get(u, 999) <= 5:
            prices[u] = inf

    for gate in sorted(mm.portals, key=lambda u: (dist.get(u, 999), u)):
        exit_tile = mm.portals[gate]
        if comp[gate] != home or any(comp[x] != comp[exit_tile] for x in remote):
            continue
        # Skip very distant entrances when an earlier exit is already local.
        if dist[gate] > min(dist[u] for u in mm.portals if u in dist) + 15:
            continue
        prices[gate] = mm.pre_tax[gate] + mm.post_cost[gate]
        path = _road(adj, prices, set(), mm.start_tile, {gate}, walk)
        prices[gate] = inf
        if not path:
            continue
        trunk = [mm.start_tile, *path]
        start = SimSession(mm)
        _run_day1_relay(mm, start, trunk, set())
        if len(start.s.teams) != 3 or start.purchased != mm.purchase_exp:
            continue
        far = _fronts(mm, exit_tile, remote, None, trunk, adj, prices, radius, walk)
        for tower, _ in mm.wm_towers:
            if comp[tower] != home:
                continue
            near = _fronts(mm, gate, local, tower, trunk, adj, prices, radius, walk)
            if not far or not near:
                continue
            combos = sorted(product(near, far), key=lambda z: sum(
                cost - 65 * len(set(path) & set(mm.camps)) for cost, path in z))
            for i, ((_, main), (_, away)) in enumerate(combos[:keep]):
                a, b = (2, 1) if reverse else (1, 2)
                tasks = {a: trunk[1:] + main[1:], b: trunk[1:] + away}
                sim = start.clone()
                cursor = {a: 0, b: 0}
                # Either marcher can lead the common road. After the split,
                # prefer the one with the longer remaining trail.
                deadline = min(mm.playable_days, mm.s2_end)
                for day in range(start.s.day, deadline + 1):
                    for t in sorted(tasks, key=lambda k: (-(len(tasks[k])-cursor[k]), -k)):
                        while cursor[t] < len(tasks[t]):
                            u = tasks[t][cursor[t]]
                            if u == exit_tile:
                                if not sim.fixed_teleport(t, gate, wait_days_if_needed=False):
                                    break
                            elif u not in sim.s.occupied_tiles and not sim.move_and_resolve(t, u, wait_days_if_needed=False):
                                break
                            cursor[t] += 1
                    if all(cursor[t] == len(seq) for t, seq in tasks.items()):
                        break
                    if day < deadline:
                        sim.end_day()
                else:
                    continue
                if _execute_phase_b_exact(mm, sim, [(a, tower)], set(mm.badge_bosses), allow_scroll=True):
                    if sim.eng.has_bagua(sim.s):
                        yield sim, dict(gate=gate, tower=tower, variant=i, reverse=reverse)
