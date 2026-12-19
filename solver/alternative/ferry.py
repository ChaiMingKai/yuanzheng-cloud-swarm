"""Price a second exit from the far side against immediate return at first entry."""
from random import Random

from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.alternative.cruise import prospects, road
from solver.alternative.refine import exchange
from solver.alternative.detours import build, side_trips, opening_rank
from solver.alternative.run import emit, run, log, finish_sweep, distinct
from solver.alternative.colony import evolve


def ferries(m, pair, meta):
    gate = meta["gate"]
    exit0 = m.portals[gate]
    G = {u: tuple(sorted(m.G[u])) for u in m.G}
    walk = m.eng._move_occupied
    price = {u: m.pre_tax[u]+max(0, m.post_cost[u]-m.base_exp[u]/m.marginal_ev_cutoff)
             for u in G}
    near, far = pair
    pivot = near.index(exit0)
    trunk = near[:pivot+1]
    a = meta["near"][0]
    b = meta["away"][0]
    if a not in near:
        return
    locked = set(dict(m.wm_towers+m.supply_towers)) | set(m.wm_super_targets)
    for u in m.camps:
        price[u] = 1.
    for u in locked:
        price[u] = float("inf")
    local = m.mg.component_of
    viable = []
    for h in m.portals:
        if h == exit0 or local[h] != local[exit0] or local[m.portals[h]] != m.start_comp:
            continue
        via = m.bfs_dist(exit0).get(h, 999) + m.bfs_dist(m.portals[h]).get(a, 999)
        viable.append((via, h))
    for _, other in sorted(viable)[:2]:
        next_home = m.portals[other]
        y = road(G, {}, price, set(), next_home, {a}, walk)
        if not y:
            continue
        # Try pricing the first leg after the scout's departure and the
        # reverse ordering. The two crews can thus share an arbitrary part
        # of their approaches, including multiple disjoint stretches.
        for lead in (True, False):
            shared = set(far) if lead else set()
            x = road(G, {}, price, shared, exit0, {other}, walk)
            if not x:
                continue
            p = trunk + x + [next_home] + y + near[near.index(a)+1:]
            q = far
            if not lead and b in far:
                z = road(G, {}, price, set(p), exit0, {b}, walk)
                if z:
                    q = trunk + z + far[far.index(b)+1:]
            yield (p, q), dict(meta, second=next_home, lead=lead)


def crossings(m, seed):
    original = use_named_moves(SimSession(m))
    rng = Random(seed)
    pool = []
    seen = set()
    for base, origin in prospects(m, seed, modes=1):
        if origin["released"] and origin["released"][0] != origin["away"][-1]:
            continue
        for pair, meta in ferries(m, base, origin):
            key = tuple(map(tuple, pair))
            if key in seen:
                continue
            seen.add(key)
            for radius in (1, 2):
                path = side_trips(m, pair, radius)
                path = exchange(m, path, meta, rng, 75, 120)
                s = build(m, original, path, meta["tower"])
                if s is None:
                    continue
                value = opening_rank(s)
                log("ferry", round(value), s.s.day, s.total_otm, s.camp_food_gained,
                    [t.tile_id for t in s.s.teams], meta)
                pool.append((value, s, dict(meta, radius=radius)))
    return distinct(pool, 3, lambda s, meta: (meta["gate"], meta["released"],
                                              tuple(t.tile_id for t in s.s.teams)))


def solve(out, m, seed):
    contenders = []
    for j, (value, s, meta) in enumerate(crossings(m, seed)[:2]):
        log("start", round(value), meta)
        for rank, b, tour in evolve(s, Random(seed+j), 65):
            contenders.append((rank, b, dict(meta=meta, tour=tour)))
    if not contenders:
        raise RuntimeError("No viable ferry")
    rank, b, meta = max(contenders, key=lambda x: x[0])
    log("sweep", round(rank), meta)
    _, r, _ = finish_sweep(b, seed=seed, seconds=5, details={}, price_rounds=1, exchanges=1,
                           suffix=(), region_attempts=12, splice_attempts=12)
    emit(out, "ferry", r, meta)


if __name__ == "__main__":
    run(solve)
