"""Joint crew itinerary search with live camp cutoffs and a priced merit walk."""
from collections import deque
from itertools import permutations
from random import Random
import sys

from solver.alternative.refine import generated, merit_drag
from solver.alternative.run import run, log, estimate, emit, finish_sweep
from solver.macro.access_tours import _propose, _pave
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.sweep.global_milp import macro_inventory


def transitions(m, visits):
    """Candidate split tours ordered by ideal length, assuming both scrolls.

    The live joint DP still checks scroll availability and carrier charges.
    This cheap estimate only ranks the paving candidates.
    """
    towers = set(dict(m.wm_towers))-visits
    if len(towers) != 1:
        return ()
    origin, = towers
    jobs = sorted(set(m.wm_super_targets)-visits)
    if not 0 < len(jobs) <= 8:
        return ()
    dist = {u:m.bfs_dist(u) for u in [origin, *jobs]}
    group = {}
    for order in permutations(jobs):
        edges = [(dist[u].get(v, 999), u, v) for u, v in zip((origin, *order), order)]
        tokens = 0
        spends = []
        for i, (d, u, v) in enumerate(edges):
            if u in m.scroll_bosses:
                tokens += 1
            if tokens:
                # Existing crew on far side can fly to the first destination
                # of a new itinerary, so keep independent fragments.
                spends.append((d, i))
        used = set()
        for d, i in sorted(spends, reverse=True):
            if len(used) == tokens:
                break
            proposal = used | {i}
            if all(sum(h <= k for h in proposal) <= len(set(order[:k]).intersection(m.scroll_bosses))
                   for k in proposal):
                used.add(i)
        if len(used) < len(m.scroll_bosses):
            continue
        paid = tuple(sorted((u, v) for i, (d, u, v) in enumerate(edges) if i not in used))
        group[paid] = sum(dist[u].get(v, 999)-1 for u, v in paid)
    return sorted(group, key=lambda k: group[k])[:48]


def charge_toll(m, routes, covered):
    # Estimate the cost to finish a carrier walk over paid territory.
    # Ignore terminal cooldowns and cap extreme detours for bridge options.
    costs = {}
    for u in {e[0] for p in routes for e in p}:
        dist = {u: 0}
        queue = deque([u])
        while queue:
            v = queue.popleft()
            for w in m.G[v]:
                if w not in dist and w in covered:
                    dist[w] = dist[v]+1
                    queue.append(w)
        for v in m.wm_super_targets:
            if v not in covered:
                costs[u,v] = min(65, min(dist.get(w, 1000) for w in m.G[v]))
    return min((sum(costs[e] for e in p) for p in routes), default=0)


def mutate(jobs, m, rng):
    copies = {t: list(items) for t, items in jobs.items()}
    a, b = rng.sample(list(copies), 2)
    src = copies[a]
    n = len(src) - int(bool(src) and src[-1] in dict(m.wm_towers))
    if n < 2:
        return copies
    move = rng.randrange(6)
    i = rng.randrange(n)
    j = min(n, i+rng.randint(1, 4))
    piece = src[i:j]
    del src[i:j]
    dest = copies[b] if move == 0 else src
    bound = len(dest) - int(bool(dest) and dest[-1] in dict(m.wm_towers))
    if move == 1:
        h = i
        piece.reverse()
    else:
        if rng.choice((True, False)):
            piece.reverse()
        # Bias toward adjacent relocations by pricing the actual gap.
        d0 = m.bfs_dist(piece[0], True)
        d1 = m.bfs_dist(piece[-1], True)
        def price(h):
            prev = dest[h-1] if h else None
            after = dest[h] if h < len(dest) else None
            baseline = m.bfs_dist(prev, True).get(after, 0) if prev else 0
            return d0.get(prev, 8)+d1.get(after, 6)-baseline+rng.random()*13
        h = min(range(bound+1), key=price)
    dest[h:h] = piece
    return copies


def evolve(start, rng, count):
    m = start.mm
    routes = transitions(m, start.s.occupied_tiles)
    offers = list(_propose(start, rng, 28, supply_exits=True))
    seen = set()
    pool = []
    walk = m.eng._bagua_move_occ
    for i in range(count):
        if offers and (i < 12 or rng.random() < .25):
            jobs = offers.pop()
        elif pool:
            pidx = int(rng.random()**2 * min(8, len(pool)))
            jobs = pool[pidx][2]["jobs"]
            if rng.random() < .76:
                jobs = mutate(jobs, m, rng)
        else:
            continue
        params = (rng.choice((.55, 1.3, 2., 3.5, 5.5)),
                  rng.choice((.65, .9, 1.35)), rng.choice((8, 10, 13, 18)), rng.randrange(2))
        s = _pave(start, jobs, *params)
        if s is None:
            continue
        key = (s.s.food, s.s.day, frozenset(s.s.occupied_tiles), tuple(t.tile_id for t in s.s.teams))
        if key in seen:
            continue
        seen.add(key)
        rank = estimate(s)-m.marginal_ev_cutoff*merit_drag(s, jobs)
        if len(pool) >= 8 and rank-pool[7][0] < 40:
            continue
        projected = rank - walk*m.marginal_ev_cutoff*charge_toll(m, routes, s.s.occupied_tiles)
        if not pool or projected > pool[0][0]:
            log("lineage", i, round(projected), round(rank), s.camp_food_gained, s.total_otm)
        pool.append((projected, s, dict(jobs=jobs, params=params, index=i)))
        pool.sort(key=lambda x: -x[0])
        del pool[15:]
    for i, (score, b, info) in enumerate(pool[:6]):
        if execute_live_coupled_wm_harvest(b, allow_l5_bridge=True):
            if macro_inventory(b)["sweep_eligible"]:
                log("live", i, round(score), round(estimate(b)), b.wm_gained, b.supply_saved,
                    b.total_otm, b.s.day)
                yield estimate(b), b, info


def solve(out, m, seed):
    first = generated(m, seed, modes=1, rounds=120)
    if len(sys.argv) > 3:
        first = [x for x in first if bool(x[2]["released"]) == bool(int(sys.argv[3]))]
    matches = []
    for j, (score, s, meta) in enumerate(first[:1]):
        log("opening", j, round(score), meta)
        for v, b, detail in evolve(s, Random(seed+j), 90):
            matches.append((v, b, dict(front=meta, tour=detail)))
    if not matches:
        raise RuntimeError("No viable opening + paving pair")
    v, b, meta = max(matches, key=lambda x: x[0])
    log("sweep", round(v), meta)
    _, r, _ = finish_sweep(b, seed=seed, seconds=6, details={}, price_rounds=2, exchanges=2,
                           suffix=(), region_attempts=18, splice_attempts=20)
    emit(out, "colony", r, meta)


if __name__ == "__main__":
    run(solve)
