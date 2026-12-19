"""Joint camp and tower-access tours for a generated post-Bagua state."""
from __future__ import annotations

from math import inf
from random import Random

from solver.macro.logistics import _Macro
from solver.macro.sector import execute_live_coupled_wm_harvest


def _propose(sim, rng, tries, *, supply_exits=False):
    """Look for open paths through camps, supply towers and prize approaches.

    Local changes trade expected camp deadlines against duplicate travel.
    The remaining merit tower is a sink, so one crew is ready to activate it
    when the other has paved the distant bosses.
    """
    m = sim.mm
    old = sim.s.occupied_tiles
    cold = [t.team_id for t in sim.s.teams if t.unlocked and not sim.team_has_wm(t.team_id)]
    gates = set(m.wm_super_targets) - old
    gates = {u for u in gates if not old.intersection(m.G[u])}
    camps = set(m.camps)-old
    supply = set(dict(m.supply_towers))-old
    jobs = sorted(camps | supply | gates)
    towers = sorted(set(dict(m.wm_towers))-old)
    if len(cold) != 2 or len(towers) != 1 or not jobs:
        return
    wt = towers[0]
    starts = [sim.s.team(t).tile_id for t in cold]
    pts = sorted(set(jobs + starts + [wt]))
    d = {u: {v: m.bfs_dist(u, True).get(v, 999) for v in pts} for u in pts}
    # A supply tower can move the crew a substantial distance before the
    # next assignment. Price departures from the end of a prospective
    # discount chain. The live paver still recomputes every legal step.
    duration = {}
    if supply_exits:
        for u in sorted(supply):
            path = m.supply_best_chains.get(u, ())
            if path and old.isdisjoint(path):
                duration[u] = len(path)
                exit_dist = m.bfs_dist(path[-1], True)
                d[u] = {v: exit_dist.get(v, 999) for v in pts}
            else:
                duration[u] = dict(m.supply_towers)[u]
    # Optimize placement independently of the order in which crews are replayed.
    recovery = m.d.season["daily_action_recovery"]
    ap = [sim.team_ap_avail(t) for t in cold]
    def score(i, seq):
        cost = 0.
        here = starts[i]
        steps = 0
        for u in seq:
            leg = d[here][u]
            steps += leg
            cost += leg
            if u in camps:
                cost += slope * steps + late * (steps > ap[i]+recovery*(m.s2_end-sim.s.day))
            if u in supply:
                steps += duration.get(u, 5)
            here = u
        if i == sink:
            cost += d[here][wt] * end_weight
        return cost + drag * max(0, steps - limit)
    seen = set()
    for _ in range(tries):
        sink = rng.randrange(2)
        slope = rng.uniform(.012, .14)
        late = rng.choice((0, 0, 4, 9))
        drag = rng.choice((0, .15, .4))
        end_weight = rng.choice((.5, 1., 1.5))
        limit = rng.randrange(90, 151)
        seqs = [[], []]
        rng.shuffle(jobs)
        for u in jobs:
            _, t, j = min((score(i, p[:j]+[u]+p[j:])-score(i,p)+rng.random()*3,i,j)
                          for i,p in enumerate(seqs) for j in range(len(p)+1))
            seqs[t].insert(j,u)
        for __ in range(6):
            improved = False
            for i in (0,1):
                p = seqs[i]
                before = score(i,p)
                best,a,b = min(((score(i,p[:j]+p[j:k][::-1]+p[k:]), j, k)
                                for j in range(len(p)) for k in range(j+2,len(p)+1)), default=(before,0,0))
                if best < before - 1e-6:
                    p[a:b] = reversed(p[a:b])
                    improved = True
                q = seqs[1-i]
                base = score(i,p) + score(1-i,q)
                best,a,b = min(((score(i,p[:j]+p[j+1:])+score(1-i,q[:k]+[u]+q[k:]),j,k)
                                for j,u in enumerate(p) for k in range(len(q)+1)),default=(base,0,0))
                if best < base - 1e-6:
                    q.insert(b,p.pop(a))
                    improved = True
            if not improved:
                break
        seqs[sink].append(wt)
        key = tuple(map(tuple,seqs))
        if key not in seen:
            seen.add(key)
            yield dict(zip(cold,seqs))


def _pave(start, jobs, urgency, weight, toll, priority):
    s = start.clone()
    plan = _Macro(s, 20)
    m = s.mm
    gates = plan.high | plan.wm.keys()
    supply = plan.supply.keys()
    avoid = supply | gates
    prices = {u: urgency + weight * max(0, m.post_cost[u]-m.base_exp[u]/plan.bucket) for u in m.G}
    for u in plan.camps | set(m.merchants):
        prices[u] = .25
    for u in avoid:
        prices[u] = inf
    ptr = {t: 0 for t in jobs}
    while s.s.day < m.playable_days:
        acted = False
        ready = False
        def order(t):
            if priority == 0:
                return -s.team_ap_avail(t)
            q = jobs[t][ptr[t]:]
            n = next((j for j,u in enumerate(q) if u in plan.camps), 999)
            return n, -s.team_ap_avail(t)
        for t in sorted(jobs,key=order):
            p = jobs[t]
            while ptr[t] < len(p) and plan._is_job_done(p[ptr[t]]):
                ptr[t] += 1
                plan.path[t] = []
            target = p[ptr[t]] if ptr[t] < len(p) else None
            if s.team_has_supply(t):
                v = plan._supply_chain(t, target)
                if v is None:
                    return
                plan.path[t] = []
                path = [(plan.pos(t),v,False)]
            elif target is not None:
                if not plan.path[t]:
                    entry = prices.copy()
                    entry.update(dict.fromkeys(plan.occ, toll))
                    if target not in gates:
                        entry[target] = .25
                    goals = set(plan.nb[target]) if target in gates else {target}
                    _, plan.path[t] = plan._dijkstra(plan.pos(t), entry, .04, goals)
                    if not plan.path[t]:
                        return
                path = plan.path[t]
            else:
                continue
            ready = True
            ok,n = plan._act(t,path)
            if ok:
                plan.path[t] = plan.path[t][n:]
                acted = True
                break
        if not ready:
            return s
        if not acted:
            s.end_day()


def tour_portfolio(start, *, seed, tries=30, keep=5, supply_exits=False):
    """Stage live paving candidates before the joint merit DP.

    Replays an existing in-memory opening, leaving it unchanged. Requires two
    free crews and a single unclaimed merit tower. Unsupported shapes yield
    no candidates, so callers can retain their ordinary macro fallback.
    """
    if keep <= 0 or not start.eng.has_bagua(start.s):
        return
    rng = Random(seed)
    pool = []
    m = start.mm
    for i, jobs in enumerate(_propose(start, rng, tries, supply_exits=supply_exits)):
        params = (rng.choice((1., 2.5, 5., 7.)), rng.choice((.55,.85,1.15)),
                  rng.choice((8,11,16)), rng.randrange(2))
        s = _pave(start, jobs, *params)
        if s is None:
            continue
        old = s.s.occupied_tiles
        loss = sum(max(0, m.post_cost[u]-m.base_exp[u]/m.marginal_ev_cutoff)
                   for u in old-start.s.occupied_tiles if u not in m.portals)
        entry = min((s.occ_portal_plan(s.s.team(t).tile_id, w)[0]
                     for t in jobs for w,_ in m.wm_towers if w not in old), default=inf)
        if entry == inf:
            continue
        score = s.camp_food_gained + s.supply_saved - loss - s.total_otm - entry
        score -= sum(m.post_cost[u] for u in (old-start.s.occupied_tiles) & m.portals.keys()) / 2
        score -= 2 * s.s.day
        pool.append((score,i,s,jobs,params))
    for value,i,s,jobs,params in sorted(pool,reverse=True)[:keep]:
        if execute_live_coupled_wm_harvest(s,allow_l5_bridge=True):
            yield s, dict(index=i, jobs=jobs, prices=params, paving_score=value)
