"""Optimize camp deadlines before committing to the entrances of later rewards."""
from itertools import combinations, pairwise

from solver.macro.spatial_plan_districts import districts, pave_districts
from solver.macro.road_network import merchant_debt
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.sweep.global_milp import portfolio_estimate, macro_inventory


def retime(s, *, keep=32):
    """Move optional visits to the return journey after visiting the camps.

    Maintain distinct orders for the camps. Backinsert any postponed
    approaches at low incremental length on the way to the merit tower.
    """
    m = s.mm
    jobs,meta = next(districts(s,pace=3.,toll=9.,interior=.4,trade=.07,keep=10),(None,None))
    if jobs is None:
        return
    t = meta['sink']
    seq = jobs[t]
    active = [u for u in seq if u in m.camps]
    if len(active)<3:
        return
    last = seq.index(active[-1])
    optional = [u for u in seq[:last] if u in m.wm_super_targets]
    if len(optional)>9:
        return
    positions = {u:m.bfs_dist(u,True) for u in seq+[s.s.team(t).tile_id]}
    def dist(u,v):
        return positions[u].get(v,1e9)
    def total(route):
        return sum(dist(u,v) for u,v in pairwise(route))
    choices = {}
    for size in range(len(optional)+1):
        for later in combinations(optional,size):
            front = [u for u in seq[:last+1] if u not in later]
            back = seq[last+1:]
            for k in range(max(1,len(front)-7),len(front)):
                # An open tour can approach the final cluster of camps
                # from either side. Keep the first, easy camps unchanged.
                journey = front[:k]+front[k:][::-1]
                for order in (later,later[::-1]):
                    p = [journey[-1],*back]
                    for u in order:
                        _,i = min((dist(a,u)+dist(u,b)-dist(a,b),j)
                                  for j,(a,b) in enumerate(pairwise(p),1))
                        p.insert(i,u)
                    route = journey+p[1:]
                    key = tuple(route)
                    d = total([s.s.team(t).tile_id,*journey])
                    cost = 3*d+total(p)
                    choices[key] = cost,later
    seen = set()
    for route,(cost,later) in sorted(choices.items(),key=lambda z:z[1]):
        if len(seen)>=keep:
            break
        signature = (later,tuple(u for u in route if u in m.camps))
        if signature in seen:
            continue
        seen.add(signature)
        yield {**jobs,t:list(route)},dict(sink=t,later=later,price=cost)


def timed_macros(s, *, keep=32, log=None):
    m = s.mm
    cycles = len({m.eng.calendar.cycle_of(d) for d in range(1,m.playable_days+1)})
    ledger = dict(weekly_exp=cycles*m.eng.weekly_plan.total)
    def value(b):
        return portfolio_estimate(b,ledger)-m.marginal_ev_cutoff*merchant_debt(b)
    variants = []
    seen = set()
    for i,(jobs,info) in enumerate(retime(s,keep=keep)):
        for speed in (0.,6.):
            cfg = dict(pace=1.,toll=8.,interior=0.,priority=0.,rush=7.,
                       mid_rush=speed,merchants=.14,foreign=(1.,7.,.84))
            b = pave_districts(s,jobs,**cfg)
            if b is None:
                continue
            key = frozenset(b.s.occupied_tiles),b.camp_food_gained,b.total_otm
            if key in seen:
                continue
            seen.add(key)
            cost = value(b)
            if log and (not variants or cost>max(row[0] for row in variants)):
                log("retime",i,round(cost,2),b.s.day,b.total_otm,b.camp_food_gained,info)
            variants.append((cost,b,dict(orders=jobs,params=cfg,**info)))
    finalists = []
    for _,b,meta in sorted(variants,key=lambda row:-row[0])[:10]:
        if not execute_live_coupled_wm_harvest(b,allow_l5_bridge=True):
            continue
        if not macro_inventory(b)['sweep_eligible']:
            continue
        v = value(b)
        if log:
            log('merit',round(v,2),b.s.day,b.total_otm,b.wm_gained,b.camp_food_gained,meta['later'])
        finalists.append((v,b,meta))
    for _,b,meta in sorted(finalists,key=lambda row:-row[0]):
        yield b,meta
