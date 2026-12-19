"""Two-crew camp partitions for an in-memory post-Bagua opening.

Score covering orders on the full travel graph, working back from either
an unused merit tower or a free end. This is a proposal generator only.
Actors, food, camp payouts and occupation order still require a live replay.
"""
from math import inf

from solver.macro.logistics import _Macro


def _cover(dist, starts, stops, ends, *, visit_limit=16):
    """Minimum open tours of all subsets, with or without a required exit.

    Values for each crew are indexed by (mask, bool). Two different
    prefixes reaching the same last stop have identical continuation
    costs in this *static* metric. Never merge states in the live game.
    """
    n = len(stops)
    if n > visit_limit:
        raise ValueError("Too many stops for exhaustive subset search")
    for start, end in zip(starts, ends, strict=True):
        dp = [{} for _ in range(1 << n)]
        dp[0][start] = 0, ()
        out = {}
        for mask, states in enumerate(dp):
            if not states:
                continue
            out[mask, False] = min(states.values())
            out[mask, True] = min((val+dist[u][end], path) for u,(val,path) in states.items())
            left = ((1 << n)-1) ^ mask
            while left:
                bit = left & -left
                left ^= bit
                v = stops[bit.bit_length()-1]
                cost, path = min((val+dist[u][v], p) for u,(val,p) in states.items())
                if cost < inf:
                    dp[mask | bit][v] = cost, path+(v,)
        yield out


def camp_partitions(sim, *, pace=4., revisit=8., keep=10, visit_limit=15):
    """Partition all remaining camps, leaving one crew by the merit tower.

    Insert non-camp tasks into the resulting tours by incremental travel
    cost. A distance to an unopened boss represents the *approach*, not
    a challenge. The final job opens the tower, and the metadata identifies
    the intended carrier and approach. The caller must still walk up to
    the tower even if another crew opened its entrance earlier.
    """
    if keep <= 0 or not sim.eng.has_bagua(sim.s):
        return
    if pace <= 0 or revisit < 0:
        raise ValueError("Expected positive pace and nonnegative revisit cost")
    plan = _Macro(sim, 20)
    mm = sim.mm
    crews = [t for t in plan.teams if not sim.team_has_wm(t)]
    towers = sorted(plan.wm.keys()-plan.occ)
    stops = sorted(plan.camps-plan.occ)
    if len(crews) != 2 or len(towers) != 1 or len(stops) > visit_limit:
        return
    tower, = towers
    starts = [plan.pos(t) for t in crews]
    blocked = plan.high | plan.wm.keys()
    tasks = sorted((plan.supply.keys()-plan.occ) |
                   {u for u in plan.high if not plan.open(u)})
    cost = {v: pace + max(0., mm.post_cost[v]-mm.base_exp[v]/plan.bucket)
            for v in mm.G}
    for v in set(mm.merchants) | plan.camps:
        cost[v] = pace*.4
    cost.update(dict.fromkeys(blocked, inf))
    cost.update(dict.fromkeys(plan.occ, revisit))
    nodes = set(stops + starts + tasks + towers)
    dist = {}
    near = {}
    actions = {}
    fresh = {v:float(v not in plan.occ) for v in mm.G}
    for u in sorted(nodes):
        row = plan._dijkstra(u, cost, .01)
        actions[u] = plan._dijkstra(u, fresh, 0.)
        dist[u] = {v:row.get(v, inf) for v in nodes}
        for v in nodes & blocked:
            dist[u][v], near[u,v] = min(((row.get(w, inf), w) for w in plan.nb[v]),
                                         default=(inf, None))
    a, b = _cover(dist, starts, stops, towers*2, visit_limit=visit_limit)
    all_bits = (1 << len(stops))-1
    opts = []
    for (mask, finish), (c, p) in a.items():
        d, q = b.get((mask ^ all_bits, not finish), (inf, ()))
        if c+d < inf:
            opts.append((c+d, int(not finish), p, q))
    opts.sort()
    recovery = mm.d.season["daily_action_recovery"]
    budget = [sim.team_ap_avail(t) + recovery*max(0, mm.s2_end-sim.s.day) for t in crews]
    penalty = (max(0,mm.eng.camp_food(mm.s2_end)-mm.eng.camp_food(mm.s2_end+1))
               if sim.s.day <= mm.s2_end < mm.playable_days else 0)
    ranked = []
    # Give both choices of tower carrier a separate shortlist.
    count = [0,0]
    for base, sink, p, q in opts:
        if count[sink] >= max(32, keep*8):
            if min(count) >= max(32, keep*8):
                break
            continue
        count[sink] += 1
        for task_order in (tasks, tasks[::-1]):
            trails = [[starts[0], *p], [starts[1], *q]]
            trails[sink].append(tower)
            price = base
            for v in task_order:
                moves = []
                for i, seq in enumerate(trails):
                    for j in range(1,len(seq)):
                        x,y = seq[j-1:j+1]
                        moves.append((dist[x][v]+dist[v][y]-dist[x][y],i,j))
                    if i != sink:
                        moves.append((dist[seq[-1]][v], i, len(seq)))
                extra,i,j = min(moves)
                if not extra < inf:
                    break
                trails[i].insert(j,v)
                price += extra
            else:
                last = trails[sink][-2]
                approach = near[last,tower]
                if approach is None:
                    continue
                # Late arrivals are estimated in fresh actions only. Daily
                # income and sharing the road are accounted for on replay.
                for i,seq in enumerate(trails):
                    steps = 0
                    for x,y in zip(seq, seq[1:]):
                        steps += actions[x].get(y, inf)
                        if y in plan.camps and steps > budget[i]:
                            price += penalty
                paths = tuple(tuple(seq[1:]) for seq in trails)
                ranked.append((price, sink, paths, approach))
    seen = set()
    for score,sink,paths,approach in sorted(ranked):
        # Suppress near-identical tours within a partition.
        key = sink, tuple(v for v in paths[0] if v in plan.camps), tuple(
            v for v in paths[1] if v in plan.camps)
        if key in seen:
            continue
        seen.add(key)
        yield dict(zip(crews,paths)), dict(tower=tower, carrier=crews[sink],
                                          approach=approach, score=score)
        if len(seen) >= keep:
            break
