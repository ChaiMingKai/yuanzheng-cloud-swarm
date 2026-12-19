"""Plan reciprocal access between a paving party and a second merit party.

A staging point is a prospective entrance to an untouched reward cell.
Pavers aim at the next entrance and create a cheap route for later merit
travel in the process. Compare plans after pricing isolated merchants.
"""
from __future__ import annotations

from heapq import heappush, heappop
from itertools import permutations, pairwise
from math import inf
from random import Random

from solver.macro.access_tours import _propose
from solver.macro.logistics import _Macro
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.sweep.global_milp import portfolio_estimate


def merit_roads(s):
    """Backchain a set of short merit legs and their best ordinary approaches.

    The currently active carrier can fly to a refund boss after another
    carrier wins the first scroll. Reserve that boss and one final flight.
    Only near-optimal permutations vote for first-clear paving costs.
    """
    m = s.mm
    new = set(m.wm_super_targets) - s.s.occupied_tiles
    towers = set(dict(m.wm_towers)) - s.s.occupied_tiles
    refunds = new & set(m.scroll_bosses)
    if len(towers) != 1 or len(refunds) != 2 or not 3 <= len(new) <= 8:
        return {}
    root, = towers
    d = {u: m.bfs_dist(u) for u in new | towers}
    options = []
    for reserve in sorted(refunds):
        for order in permutations(sorted(new - {reserve})):
            if order[-1] in refunds:
                continue
            seq = (root, *order[:-1])
            price = sum(d[u].get(v,inf) - 1 for u,v in pairwise(seq))
            if price < inf:
                options.append((price,seq))
    if not options:
        return {}
    best = min(options)[0]
    credit = {}
    for price,seq in sorted(options)[:6]:
        if price > best+4:
            break
        for u,v in pairwise(seq):
            for w,k in d[u].items():
                slack = k+d[v].get(w,inf)-d[u][v]
                if slack <= 1 and w not in new and w not in towers:
                    factor = (1 if slack == 0 else .4) / (1 + .5*(price-best))
                    credit[w] = max(credit.get(w,0),factor)
    return credit


def merchant_debt(s):
    """Price unswept shops by their cheapest path to a remaining dense area."""
    m = s.mm
    owned = s.s.occupied_tiles
    pending = set(m.merchants)-owned
    if not pending:
        return 0.
    price = m.marginal_ev_cutoff
    walk = m.eng._bagua_move_occ
    loss = {u: walk if u in owned else max(0, m.post_cost[u]-m.base_exp[u]/price) for u in m.G}
    anchors = {u for u in m.G if u not in owned and m.d.tiles[u].type == 201
               and m.ev_ratio[u] > price}
    anchors.update(t.tile_id for t in s.s.teams)
    q = [(0.,u) for u in sorted(anchors)]
    dist = dict.fromkeys(anchors,0.)
    while q:
        cost,u = heappop(q)
        if cost != dist[u] or cost >= 60:
            continue
        for v in m.G[u]:
            alt = cost + loss[v]
            if alt < dist.get(v,inf):
                dist[v] = alt
                heappush(q,(alt,v))
        if u in m.portals and cost < dist.get(m.portals[u],inf):
            dist[m.portals[u]] = cost
            heappush(q,(cost,m.portals[u]))
    return sum(min(max(0.,m.base_exp[u]/price-m.post_cost[u]),1.3*dist.get(u,inf))
               for u in pending)


def pave(source, jobs, credit, prices):
    """Play generation directly on a clone. Include the final tower approach."""
    sim = source.clone()
    plan = _Macro(sim,20)
    m = sim.mm
    pace, low, toll, bias, priority = prices
    gates = plan.high | plan.wm.keys()
    banned = gates | plan.supply.keys()
    rate = m.marginal_ev_cutoff
    base = {u: max(.1,pace*(1-bias*credit.get(u,0))) + low*max(0,m.post_cost[u]-m.base_exp[u]/rate)
            for u in m.G}
    for u in plan.camps | set(m.merchants):
        base[u] = .05
    base.update(dict.fromkeys(banned,inf))
    ptr = dict.fromkeys(jobs,0)
    while sim.s.day < m.playable_days:
        waiting = False
        def rank(t):
            idx = next((k for k,u in enumerate(jobs[t][ptr[t]:]) if u in plan.camps), 20)
            return idx*priority - sim.team_ap_avail(t)
        for t in sorted(jobs,key=rank):
            seq = jobs[t]
            while ptr[t] < len(seq):
                u = seq[ptr[t]]
                if u in plan.wm and u not in plan.occ:
                    done = plan.pos(t) in m.G[u]
                else:
                    done = plan._is_job_done(u)
                if not done:
                    break
                ptr[t] += 1
                plan.path[t] = []
            v = seq[ptr[t]] if ptr[t] < len(seq) else None
            if sim.team_has_supply(t):
                dst = plan._supply_chain(t,v)
                if dst is None:
                    return
                plan.path[t] = [(plan.pos(t),dst,False)]
            elif v is None:
                continue
            elif not plan.path[t]:
                cost = base.copy()
                cost.update(dict.fromkeys(plan.occ,toll))
                if v not in gates:
                    cost[v] = .05
                goals = set(plan.nb[v]) if v in gates else {v}
                _, plan.path[t] = plan._dijkstra(plan.pos(t),cost,.05,goals)
                if not plan.path[t]:
                    return
            waiting = True
            ok,n = plan._act(t,plan.path[t])
            if ok:
                plan.path[t] = plan.path[t][n:]
                break
            if v in plan.wm and all(b in plan.occ and not tp for a,b,tp in plan.path[t]):
                if sim.move_to_occupied(t,plan.path[t][-1][1],wait_days_if_needed=False):
                    plan.path[t] = []
                    break
        else:
            if not waiting:
                return sim
            sim.end_day()


def spot_score(s, ledger, *, before=False):
    m = s.mm
    rate = m.marginal_ev_cutoff
    return portfolio_estimate(s,ledger) - rate * (merchant_debt(s) + (max(0,s.s.day-m.s2_end)*2 if before else 0))


def generate(source, *, seed, tries=28, keep=5, log=None, job_options=None):
    """Yield the best simulated approaches after road pricing and merit DP."""
    m = source.mm
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1,m.playable_days+1)}
    ledger = dict(weekly_exp=len(cycles)*m.eng.weekly_plan.total)
    rng = Random(seed)
    credit = merit_roads(source)
    pool = []
    if job_options is None:
        job_options = _propose(source, rng, tries, supply_exits=True)
    seen = set()
    for i, jobs in enumerate(job_options):
        params = (rng.choice((1.4,2.5,4.8,7.5)), rng.choice((.65,1.,1.4)),
                  rng.choice((7,9,14)),rng.choice((.6,.9,.98)),rng.choice((0,2,10)))
        s = pave(source, jobs, credit, params)
        if s is None:
            continue
        key = (frozenset(s.s.occupied_tiles),tuple(t.tile_id for t in s.s.teams))
        if key in seen:
            continue
        seen.add(key)
        score = spot_score(s,ledger,before=True)
        if log:
            log('paving',i,s.s.day,s.camp_food_gained,s.total_otm,round(score,1))
        pool.append((score,i,s,jobs,params))
    for score,i,s,jobs,params in sorted(pool,reverse=True)[:keep]:
        if execute_live_coupled_wm_harvest(s,allow_l5_bridge=True):
            yield spot_score(s,ledger),s,dict(index=i, jobs=jobs, prices=params, estimate=score)
