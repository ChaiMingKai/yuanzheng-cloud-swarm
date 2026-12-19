"""Swap entire mainland missions between two crews returning from different gates."""
from __future__ import annotations

from itertools import pairwise
from math import inf
from solver.macro.spatial_plan_districts import districts, pave_districts
from solver.macro.road_network import merchant_debt
from solver.sweep.global_milp import portfolio_estimate


def assignments(start, *, keep=15):
    """Keep a local tour before returning. Price the remaining routes jointly.

    Generate paired changes of direction and cross-district reassignments,
    reserving a terminal approach to the remaining merit tower.
    """
    m = start.mm
    jobs,meta = next(districts(start,pace=3.,toll=9.,interior=.4,trade=.07,keep=10),(None,None))
    if jobs is None or keep<=0:
        return
    comp = m.mg.component_of
    a = meta['sink']
    b = next(t for t in jobs if t!=a)
    seq,other = jobs[a],jobs[b]
    x = next((i for i,v in enumerate(other) if comp[v]==m.start_comp),len(other))
    if x==0 or x==len(other):
        return
    prefix,branch = other[:x],other[x:]
    origin = {t:start.s.team(t).tile_id for t in jobs}
    yield jobs,dict(mechanism='district',**meta)
    if keep<=1:
        return
    distances = {u:m.bfs_dist(u,True) for u in set(seq+other+list(origin.values()))}
    def length(t,p):
        length = 0.
        loss = 0.
        for u,v in pairwise([origin[t],*p]):
            length += distances[u].get(v,inf)
            if v in m.camps:
                loss += .03*length
        return length+loss
    selected = {}
    for first in (branch,branch[::-1]):
        for split in range(len(seq)):
            for joint in range(len(first)+1):
                # Keep the original tower as an exit. The crew coming
                # through the portal may now inherit its whole district.
                p,q = (seq[:split]+first[joint:],prefix+first[:joint]+seq[split:])
                for sub in (p,p[::-1]):
                    if not sub:
                        continue
                    orders = {a:sub,b:q}
                    cost = length(a,sub) + length(b,q)
                    key = tuple(sub),tuple(q)
                    selected[key] = (cost, orders, dict(mechanism='transfer',sink=b,
                                                       cut=split,joint=joint,price=cost))
    # Preserve different distributions of early camp workload.
    seen = set()
    deferred = []
    for _,orders,info in sorted(selected.values(),key=lambda x:x[0]):
        cls = (info['cut'],orders[a][0],orders[b][x])
        if cls in seen:
            deferred.append((orders,info))
            continue
        seen.add(cls)
        yield orders,info
        if len(seen)+1>=keep:
            return
    yield from deferred[:keep-1-len(seen)]


def paving_options(start, *, keep=15, family='transfer', log=None):
    """Evaluate alternative work splits up to the last merit activation."""
    m = start.mm
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1,m.playable_days+1)}
    ledger = dict(weekly_exp=m.eng.weekly_plan.total*len(cycles))
    pool = []
    for i,(jobs,meta) in enumerate(assignments(start,keep=keep)):
        if family and meta["mechanism"] != family:
            continue
        for variant in (0,1):
            params = dict(pace=(1.,3.)[variant],toll=8.,interior=.0,priority=0.,
                          rush=7.,mid_rush=(0.,3.)[variant],merchants=(.14,.46)[variant],
                          foreign=(1.,7.,.84))
            b = pave_districts(start,jobs,**params)
            if b is None:
                continue
            price = portfolio_estimate(b,ledger)-m.marginal_ev_cutoff*merchant_debt(b)
            if log and (not pool or price>max(v for v,_,_ in pool)):
                log("transfer",i,variant,b.s.day,b.total_otm,b.camp_food_gained,round(price,2),meta)
            pool.append((price,b,dict(strategy=meta,jobs=jobs,params=params)))
    yield from sorted(pool,key=lambda item:-item[0])
