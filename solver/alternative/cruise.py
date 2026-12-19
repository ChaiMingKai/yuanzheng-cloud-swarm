"""Route two crews by priced waypoint permutations on the full portal graph.

No common road is imposed after the first gate. Both trails use their own
growing surface of visited tiles. A scout may resolve a badge boss outright,
or only pave its approach and leave the fight to the merit carrier.
"""
from heapq import heappop, heappush
from itertools import combinations, permutations, product
from math import inf
from random import Random

from solver.core.model import SimSession
from solver.alternative.run import run, log, distinct
from solver.alternative.detours import build, opening_rank, side_trips
from solver.alternative.freight import optimize


def road(adj, portals, price, old, src, targets, walk):
    dist = {src: 0}
    parent = {}
    queue = [(0, src)]
    while queue:
        d, u = heappop(queue)
        if d != dist[u]:
            continue
        if u in targets:
            seq = []
            while u != src:
                seq.append(u)
                u = parent[u]
            return seq[::-1]
        for v in adj[u]:
            cost = d + (walk if v in old else price[v])
            if cost < dist.get(v, inf):
                dist[v], parent[v] = cost, u
                heappush(queue, (cost, v))
        v = portals.get(u)
        if v is not None and d < dist.get(v, inf):
            dist[v], parent[v] = d, u
            heappush(queue, (d, v))
    return None


def routes(m, adj, price, path, customers, tower, released, fee):
    """Enumerate orders, memoizing the identical subsequences as a trie."""
    entries = []
    held = (set(m.badge_bosses)-set(released)) | set(dict(m.wm_towers))
    price = dict(price)
    for u in released:
        price[u] = min(45, m.pre_tax[u])
    def expand(seq, old, remaining, order):
        if not remaining:
            if tower is not None and not order[-1] == tower:
                return
            new = old-set(path)
            loss = sum(price[u] for u in new if not (u in m.portals and m.portals[u] < u))
            loss += (len(seq)-len(path)-len(new))*m.eng._move_occupied
            entries.append((loss, order, seq))
            return
        for goal in sorted(remaining):
            if goal == tower and len(remaining) > 1:
                continue
            targets = adj[goal] if goal in held else {goal}
            if old.intersection(targets) and goal != tower:
                tail = []
            else:
                tail = road(adj, m.portals, price, old, seq[-1], targets, fee)
            if tail is not None:
                expand(seq + tail, old.union(tail), remaining-{goal}, order+(goal,))
    expand(path, set(path), set(customers) | ({tower} if tower is not None else set()), ())
    return sorted(entries)[:3]


def prospects(m, seed, *, modes=4):
    rng = Random(seed)
    start = m.start_tile
    local = {u for u in m.badges if m.mg.component_of[u] == m.start_comp}
    far = m.badge_set - local
    if not local or not far or len(local) > 6 or len(far) > 6:
        return
    g = {u: tuple(sorted(m.G[u])) for u in m.G}
    blocked = set(m.wm_super_targets) | set(dict(m.wm_towers + m.supply_towers))
    dist = m.bfs_dist(start)
    blocked.update(x for x in m.merchants if dist.get(x, inf) <= 5)
    gates = sorted((dist[u], u) for u in m.portals if u in dist)
    regular = {u: m.pre_tax[u] + max(0, m.post_cost[u]-m.base_exp[u]/m.marginal_ev_cutoff)
               for u in m.G}
    seen = set()
    for trial in range(modes):
        price = {}
        for u in m.G:
            wall = max(0, 6-len(g[u]))
            if u in blocked:
                price[u] = inf
            elif u in m.camps:
                price[u] = 1.
            else:
                price[u] = max(1., regular[u] - wall * (trial % 3) + (rng.uniform(-5, 5) if trial > 1 else 0))
        fee = m.eng._move_occupied * (1., .55, 1.55, .8)[trial%4]
        for _, gate in gates[:2]:
            first = road(g, {}, price, set(), start, {gate}, fee)
            if not first:
                continue
            trunk = [start, *first, m.portals[gate]]
            near = []
            for tower, _ in m.wm_towers:
                for loss, seq, p in routes(m, g, price, trunk, local, tower, (), fee):
                    near.append((loss, tower, seq, p))
            for released in [(), *combinations(m.badge_bosses, 1)]:
                away = routes(m, g, price, trunk, far, None, released, fee)
                pool = []
                for (a, tower, seq, p), (b, order, q) in product(near, away):
                    if set(released)-set(q):
                        continue
                    if tower not in m.G[p[-1]] or set(m.badge_bosses).intersection(p+q)-set(released):
                        continue
                    overlap = len(set(p[len(trunk):]).intersection(q[len(trunk):]))
                    pool.append((a+b-20*overlap, tower, seq, order, p, q))
                for loss, tower, seq, order, p, q in sorted(pool)[:2]:
                    key = (tower, tuple(p), tuple(q))
                    if key in seen:
                        continue
                    seen.add(key)
                    yield (p, q), dict(mode=trial, gate=gate, near=seq, away=order, released=released, tower=tower)


def openings(m, seed, modes=4):
    initial = SimSession(m)
    obj = []
    for i, (pair, meta) in enumerate(prospects(m, seed, modes=modes)):
        trial = side_trips(m, pair, 1+(i%2))
        s = build(m, initial, trial, meta["tower"])
        if s is None:
            continue
        value = opening_rank(s)
        obj.append((value, s, meta))
        log("priced", i, round(value, 1), s.s.day, s.total_otm, s.camp_food_gained, s.wm_gained,
            [v.tile_id for v in s.s.teams], meta)
    return distinct(obj, 12, lambda s, meta: (meta["gate"], meta["released"], meta["tower"],
                                               tuple(v.tile_id for v in s.s.teams)))


def solve(out, m, seed):
    fronts = openings(m, seed, modes=4)
    log("ranked", [(round(v), meta) for v, _, meta in fronts])
    if not fronts:
        return
    winners = distinct(fronts, 3, lambda s, meta: (meta["gate"], meta["tower"], meta["released"]))
    if not any(meta["released"] for v, s, meta in winners):
        winners += [x for x in fronts if x[2]["released"]][:1]
    optimize(out, winners, seed)


if __name__ == "__main__":
    run(solve)
