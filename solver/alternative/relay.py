"""Select common trunk via a speed tower, including the last free action."""
from random import Random

from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.alternative.cruise import prospects, road
from solver.alternative.detours import side_trips, build, opening_rank
from solver.alternative.ferry import ferries
from solver.alternative.refine import exchange
from solver.alternative.colony import evolve
from solver.alternative.run import emit, run, log, finish_sweep, distinct


def relay_roads(m, gate):
    adj = {u: tuple(sorted(m.G[u])) for u in m.G}
    walk = m.eng._move_occupied
    banned = set(m.wm_super_targets) | set(dict(m.wm_towers + m.supply_towers))
    base = m.bfs_dist(m.start_tile)
    banned.update(u for u in m.merchants if base.get(u, 999) <= 5)
    price = {u: float("inf") if u in banned else
             m.pre_tax[u]+max(0., m.post_cost[u]-m.base_exp[u]/m.marginal_ev_cutoff) for u in adj}
    # Give the opening priority for isolated merchant branches, since
    # the other two crews may never pass this way again.
    for u in m.merchants:
        if u not in banned:
            price[u] = .1
    for u, charges in m.swift_towers:
        if base.get(u, 999) + m.bfs_dist(u).get(gate, 999) > base[gate] + 3:
            continue
        a = road(adj, {}, price, set(), m.start_tile, {u}, walk)
        if a:
            b = road(adj, {}, price, set(a), u, {gate}, walk)
            if b:
                yield [m.start_tile, *a, *b]


def relays(m, seed):
    rng = Random(seed)
    base = use_named_moves(SimSession(m))
    choices = []
    seen = set()
    for pair, plan in prospects(m, seed, modes=1):
        if plan["released"] and plan["released"][0] != plan["away"][-1]:
            continue
        gate = plan["gate"]
        for prefix in relay_roads(m, gate):
            for p, meta in ferries(m, pair, plan):
                if not meta["lead"]:
                    continue
                trial = [prefix + seq[seq.index(gate)+1:] for seq in p]
                for radius in (1, 2):
                    new = exchange(m, side_trips(m, trial, radius), meta, rng, 68, 175)
                    key = tuple(map(tuple, new))
                    if key in seen:
                        continue
                    seen.add(key)
                    s = build(m, base, new, meta["tower"])
                    if s is None:
                        continue
                    rank = opening_rank(s)
                    log("relay", round(rank), s.s.day, s.total_otm, s.camp_food_gained,
                        [v.tile_id for v in s.s.teams], meta)
                    choices.append((rank, s, dict(meta, radius=radius)))
    return distinct(choices, 2, lambda s, meta: (meta["tower"], tuple(v.tile_id for v in s.s.teams)))


def solve(out, m, seed):
    plans = []
    for j, (v, s, info) in enumerate(relays(m, seed)):
        log("opening", round(v), info)
        for score, b, tour in evolve(s, Random(seed+j), 120):
            plans.append((score, b, dict(opening=info, tour=tour)))
    if not plans:
        raise RuntimeError("No relay")
    score, b, meta = max(plans, key=lambda z: z[0])
    log("sweep", round(score), meta)
    _, r, _ = finish_sweep(b, seed=seed, seconds=5, details={}, price_rounds=1, exchanges=1,
                           suffix=(), region_attempts=18, splice_attempts=18)
    emit(out, "relay", r, meta)


if __name__ == "__main__":
    run(solve)
