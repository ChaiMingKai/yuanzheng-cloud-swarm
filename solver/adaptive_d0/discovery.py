"""Independent starts with explicit movement families and asynchronous choices.

Direct trials are sampled from all gap-free offers. A more selective arm reuses
a map-derived network, optionally reconnecting an independently sampled start.
"""
from __future__ import annotations
from collections import Counter
from time import perf_counter
from random import Random
from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.core.economics import purchase_to_threshold
from solver.opening.progression import _frontier
from solver.opening.branch_births import gateways
from solver.macro.dispatch import replay_prefix
from solver.sweep.replay import polish

def line(a):
    k=a.kind.name
    f=[k]
    if k=='CLAIM_WEEKLY':return f'{k} {a.amount}'
    if k in ('END_DAY','PATROL'):return k
    if a.team_id is not None:f.append(f'T{a.team_id}')
    if a.target_tile_id is not None:f.append(str(a.target_tile_id))
    if a.family:f.append(a.family.name)
    return ' '.join(f)

def direct(origin,rng,length,counters,aim=None):
    s=origin.clone()
    m=s.mm
    unit=m.d.season['exp_per_level']
    thresholds=sorted((r['unlock_level']-1)*unit for r in m.d.teams['unlock_levels'])
    target=m.bfs_dist(aim) if aim is not None else {}
    for _ in range(length):
        if s.eng.season_over(s.s):break
        opts=[]
        for item in s.eng.legal_actions(s.s):
            if item.gaps:
                counters['gaps']+=1;continue
            a=item.action
            k=a.kind.name
            if k=='END_DAY' and (s.s.purchased_exp<m.purchase_exp or s.s.weekly_pool):continue
            v=a.target_tile_id
            if k in ('OCCUPY','TRADE','TRAIN','TELEPORT'):
                weight=110 if v not in s.s.occupied_tiles else 5
            elif k=='CLAIM_WEEKLY':weight=1.3
            elif k=='PATROL':weight=2.4
            elif k in ('MOVE','SCROLL_TELEPORT'):
                src=s.s.team(a.team_id).tile_id
                advance=target.get(src,0)-target.get(v,0)
                weight=(3 if k=='MOVE' else .09)
                weight*=1.8**max(-3,min(4,advance))
                weight*=1.6 if v in m.merchants or v in dict(m.swift_towers) else 1.
                if s.team_ap_avail(a.team_id)==0:weight*=.15
            else:weight=.2
            opts.append((weight,a))
        if s.s.day==1 and s.s.purchased_exp<m.purchase_exp:
            full=m.purchase_exp-s.s.purchased_exp
            count=len(s.s.unlocked_team_ids)
            need=purchase_to_threshold(s,thresholds[count]) if count<len(thresholds) else full
            for t in sorted(s.s.unlocked_team_ids):
                for x in sorted({need,full}):
                    if x:opts.append(((13 if s.team_ap_avail(t)<=1 else .45)*(1 if x==need else .18),(t,x)))
        counters['options']+=len(opts)
        while opts:
            idx=rng.randrange(len(opts)) if rng.random()<.09 else rng.choices(range(len(opts)),[w for w,a in opts])[0]
            _,a=opts.pop(idx)
            if isinstance(a,tuple):
                s.buy_level(*a)
                counters['BUY_LEVEL']+=1;break
            k=a.kind.name
            try:
                res=s.eng.apply(s.s,a,allow_gaps=False)
            except ValueError:
                counters['apply_declined']+=1
                continue
            if res.gaps:continue
            s.s=res.state
            s.lines.append(line(a));counters[k]+=1
            if k=='END_DAY' and not s.eng.season_over(s.s):s.lines.append(f'Day{s.s.day}')
            break
        else:break
    if s.s.day==1 and s.purchased<m.purchase_exp:
        s.buy_level(rng.choice(sorted(s.s.unlocked_team_ids)),m.purchase_exp-s.purchased)
    # Rebuild all live accounting fields from the sampled actions, with their original families.
    return replay_prefix(origin,s.lines,named_moves=True)

def frontier(z,rng,stop,deadline):
    while not z.eng.season_over(z.s) and perf_counter()<deadline and z.s.day<=stop:
        active=list(z.s.unlocked_team_ids)
        rng.shuffle(active)
        if rng.random()<.65:active.sort(key=lambda a:-z.team_ap_avail(a))
        for t in active:
            u=_frontier(z,t)
            if u is not None and z.move_and_resolve(t,u,wait_days_if_needed=False):break
        else:z.end_day()
    return z

def explore(m,args,log):
    rng=Random(args['seed']);deadline=perf_counter()+args['seconds']
    stats=Counter();rows=[];seen=set()
    origin=use_named_moves(SimSession(m))
    goals=[*gateways(m),*dict(m.swift_towers),*m.camps,None]
    i=0
    while perf_counter()+5<deadline:
        aim=rng.choice(goals)
        steps=rng.randint(4,42)
        i+=1
        start=perf_counter()
        s=direct(origin,rng,steps,stats,aim)
        if tuple(s.lines) in seen:continue
        seen.add(tuple(s.lines))
        log('direct',i,aim,steps,round(perf_counter()-start,3),len(s.s.occupied_tiles))
        if args['kind']=='roam':
            if i%3==2:frontier(s,rng,min(m.s2_end,m.playable_days),deadline)
            if i%3==1:frontier(s,rng,m.playable_days,deadline)
            if not s.eng.season_over(s.s):polish(s,variant=i,deadline=min(deadline,start+38))
            s.close_remaining_days()
            z=s
        else:
            from .network import complete
            z=complete(s,rng,deadline,log)
            if not z:
                stats['unable_to_rejoin']+=1
                continue
        log.offer(z)
        rows.append([i,aim,steps,z.pure_exp(),z.s.food,z.total_otm,z.bagua_day,z.camp_food_gained,z.wm_gained,round(perf_counter()-start,3)])
        log('row',rows[-1])
    return dict(rows=rows,stats=dict(stats),prefixes=len(seen))
