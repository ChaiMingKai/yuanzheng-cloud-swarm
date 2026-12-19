"""Cross-crew window replacement before the merit run.

All inputs are waypoint permutations from the current map. A window can
borrow either crew's road. The live scheduler enforces which captures must
precede reuse, so mutually dependent shortcuts that deadlock get dropped.
"""
from collections import Counter
from random import Random

from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.alternative.run import run, log, distinct, estimate, finish_sweep, emit
from solver.alternative.cruise import prospects, road
from solver.alternative.detours import side_trips, build, opening_rank
from solver.macro.access_tours import _propose, _pave
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.sweep.global_milp import macro_inventory


def exchange(m, paths, meta, rng, camp_credit, rounds):
    graph = {u: tuple(sorted(m.G[u])) for u in m.G}
    fees = {u: m.pre_tax[u]+max(0, m.post_cost[u]-m.base_exp[u]/m.marginal_ev_cutoff)
            for u in m.G}
    banned = set(dict(m.wm_towers+m.supply_towers)) | set(m.wm_super_targets)
    banned.update(v for v in m.merchants if m.bfs_dist(m.start_tile).get(v, 99) <= 5)
    prices = {u: (float("inf") if u in banned else max(1., fees[u]-camp_credit*(u in m.camps)))
              for u in m.G}
    count = Counter(u for p in paths for u in p)
    walk = m.eng._move_occupied

    def allowed(part):
        if (m.badge_set-set(m.badge_bosses) | set(meta["released"])) - part:
            return False
        return all(part.intersection(graph[x]) for x in (*m.badge_bosses, meta["tower"]) if x not in part)

    def cost(seq, outside):
        fresh = set(seq)-outside
        return sum(fees[u] - camp_credit*(u in m.camps) for u in fresh) + walk*(len(seq)-len(fresh))

    for _ in range(rounds):
        t = rng.randrange(2)
        p = paths[t]
        i = rng.randrange(len(p)-3)
        j = min(i+rng.randrange(3, 25), len(p)-1)
        if any(u in m.portals for u in p[i:j+1]) or p[j] in banned:
            continue
        prior = {u for u in p[i+1:j] if u in m.badge_set}
        if prior:
            continue
        count.subtract(p[i+1:j])
        old = {u for u in count if count[u] > 0}
        # An already paid cell can be re-used, never acquire a second
        # strategic target during this window.
        sub = road(graph, {}, prices, old-banned, p[i], {p[j]}, walk)
        if (sub and len(sub) <= j-i+3 and allowed(old.union(sub)) and
                cost(sub[:-1], old) < cost(p[i+1:j], old) - .001):
            p[i+1:j] = sub[:-1]
            j = i+len(sub)
        count.update(p[i+1:j])
    return paths


def generated(m, seed, *, modes=1, rounds=115):
    initial = use_named_moves(SimSession(m))
    rng = Random(seed)
    lines = set()
    pool = []
    for pair, meta in prospects(m, seed, modes=modes):
        if meta["released"] and meta["released"][0] != meta["away"][-1]:
            continue
        for camp_credit in (42, 72):
            path = side_trips(m, pair, 2)
            path = exchange(m, path, meta, rng, camp_credit, rounds)
            key = (meta["tower"], *map(tuple, path))
            if key in lines:
                continue
            lines.add(key)
            s = build(m, initial, path, meta["tower"])
            if s is not None:
                value = opening_rank(s)
                log("repair", len(pool), round(value), s.s.day, s.total_otm, s.camp_food_gained,
                    [v.tile_id for v in s.s.teams], meta)
                pool.append((value, s, dict(meta, camp_credit=camp_credit)))
    return distinct(pool, 4, lambda s, meta: (meta["tower"], meta["released"],
                                              tuple(t.tile_id for t in s.s.teams)))


def merit_drag(b, jobs):
    # Penalize extra distance to the tower if the jobs stopped nearby but
    # the terminal edge belongs to a different crew.
    m = b.mm
    tower = next(u for u, _ in m.wm_towers if u not in b.s.occupied_tiles)
    near = min(b.occ_portal_plan(b.s.team(t).tile_id, tower)[0] for t in jobs)
    return near - m.eng._bagua_move_unocc


def paving(s, rng, count):
    for i, jobs in enumerate(_propose(s, rng, count, supply_exits=True)):
        params = (rng.choice((1.2, 2.2, 3.5)), rng.choice((.8, 1.15, 1.6)), rng.choice((8, 12, 17)),
                  rng.randrange(2))
        b = _pave(s, jobs, *params)
        if b is None:
            continue
        metric = estimate(b) - s.mm.marginal_ev_cutoff*merit_drag(b, jobs)
        yield metric, b, dict(index=i, jobs=jobs, prices=params)


def solve(out, m, seed):
    opens = generated(m, seed)
    rng = Random(seed)
    pool = []
    for j, (value, s, meta) in enumerate(opens[:3]):
        lst = sorted(paving(s, rng, 18), key=lambda z: -z[0])[:3]
        for price, b, detail in lst:
            if not execute_live_coupled_wm_harvest(b, allow_l5_bridge=True, min_bridge_level=4):
                continue
            if not macro_inventory(b)["sweep_eligible"]:
                continue
            log("merit", j, round(price), round(estimate(b)), b.s.day, b.total_otm, b.camp_food_gained, b.wm_gained)
            pool.append((estimate(b), b, dict(opening=meta, tour=detail)))
    if not pool:
        raise RuntimeError("No complete plan")
    value, b, meta = max(pool, key=lambda z: z[0])
    log("sweep", round(value), meta)
    _, r, _ = finish_sweep(b, seed=seed, seconds=5, details={}, price_rounds=1,
                           exchanges=1, suffix=(), region_attempts=12, splice_attempts=12)
    emit(out, "exchange", r, meta)


if __name__ == "__main__":
    run(solve)
