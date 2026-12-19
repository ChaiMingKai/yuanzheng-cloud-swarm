"""Exact crew path cover conditional on buff chains and scroll landing events."""
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from solver.sweep.blocks import _tasks
from solver.macro.dispatch import _day_two, _events, _roads


def matched_dispatch(source, *, alternatives=7, preserve_ends=False):
    base=_day_two(source)
    mm=base.mm
    events=_events(source,base)
    tasks=_tasks(source,base)
    teams=[t.team_id for t in base.s.teams]
    k,n=len(teams),len(events)
    if n==0:
        return []
    origins=[t.tile_id for t in base.s.teams]+[e.tile for e in events]
    fixed={}
    last={t:i for i,t in enumerate(teams)}
    leg=[]
    for j,item in enumerate(tasks):
        if item.wm or item.sup:
            fixed[j]=last[item.actor]
        leg.append(last[item.actor])
        last[item.actor]=k+j
    blocked={i:j for j,i in fixed.items()}
    if preserve_ends:
        blocked.update({i:-1 for i in last.values()})
    debit=int(bool(base.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    base_cost=np.full((n,n+k),np.inf)
    physical=np.zeros((n,n+k),np.int32)
    index_mode=np.zeros((n,n+k),np.uint8)
    allowed=np.zeros((n,n+k),bool)
    for j,e in enumerate(events):
        w,s=tasks[j].wm,tasks[j].sup
        tariff=debit*(w*mm.max_normal_wm/mm.marginal_ev_cutoff+s*max(mm.supply_save.values()))
        for i in ([fixed[j]] if j in fixed else range(k+j)):
            if i in blocked and blocked[i]!=j:
                continue
            allowed[j,i]=not e.portal
            for mode,(road,_) in enumerate(e.roads):
                span=road.get(origins[i])
                if span is None:
                    continue
                _,food,hops=span
                cost=food+e.base_move+hops*tariff
                if cost<base_cost[j,i]:
                    base_cost[j,i]=cost
                    physical[j,i]=food
                    index_mode[j,i]=mode
    original={int(p.split()[2]) for p in source.lines[source.lines.index("END_DAY")+1:]
              if p.startswith("SCROLL_TELEPORT ")}
    refills=set(mm.scroll_bosses)
    cap=mm.d.movement_rules["teleport_scroll"]["max_per_season"]
    def valid(fly):
        bank=base.s.teleport_scrolls
        for j,e in enumerate(events):
            bank-=int(j in fly)
            if bank<0:
                return False
            bank=min(cap,bank+int(e.tile in refills))
        return bank>=source.s.teleport_scrolls if preserve_ends else True
    initial=frozenset(j for j,e in enumerate(events) if e.tile in original)
    expensive=sorted((j for j,e in enumerate(events) if not e.portal),
                     key=lambda j:base_cost[j,leg[j]],reverse=True)[:14]
    plans=[initial]
    for j in expensive:
        for remove in [None,*sorted(initial)]:
            proposal=(initial-{remove})|{j}
            if proposal not in plans and valid(proposal):
                plans.append(proposal)
    # Each row gets exactly one predecessor. Forward arcs and distinct
    # predecessors imply at most k rooted paths with no subtours.
    found=[]
    for delay in (0.,.025,.1):
        matrix=base_cost.copy()
        for j in range(n):
            if j not in fixed:
                matrix[j]+=delay*np.minimum(40,np.maximum(0,j+k-np.arange(n+k)-6))**2
        orders=[]
        for fly in plans:
            cost=matrix.copy()
            for j in fly:
                cost[j]=np.where(allowed[j],0.,np.inf)
            try:
                rows,predecessor=linear_sum_assignment(cost)
            except ValueError:
                continue
            value=cost[rows,predecessor].sum()
            orders.append((value,fly,predecessor))
        for _,fly,pred in sorted(orders,key=lambda q:q[0])[:alternatives]:
            owner=list(teams)+[-1]*n
            queues={t:[] for t in teams}
            for j,(e,i) in enumerate(zip(events,pred)):
                t=owner[k+j]=owner[i]
                mode=2 if j in fly else int(index_mode[j,i])
                queues[t].append((j,e,mode,physical[j,i]))
            def simulate(interleave):
                sim=base.clone()
                work={t:deque(q) for t,q in queues.items()}
                completed=0
                first_post=next((j+1 for j,e in enumerate(events) if
                                e.tile in mm.badge_set and
                                not any(x.tile in mm.badge_set for x in events[j+1:])),0)
                while completed<n and sim.s.day<=min(mm.season_days,source.s.day+10):
                    if interleave:
                        eligible=sorted((q[0][0],t) for t,q in work.items() if q)
                    else:
                        eligible=[min((q[0][0],t) for t,q in work.items() if q)]
                    changed=False
                    for j,t in eligible:
                        _,e,mode,estimated=work[t][0]
                        if j>=first_post and first_post and not sim.eng.has_bagua(sim.s):
                            continue
                        u=e.tile
                        if mode==2:
                            ok=sim.scroll_and_resolve(t,u,wait_days_if_needed=False)
                            trial=sim
                        else:
                            gates=({mm.portals[u]} & sim.s.occupied_tiles if e.portal else
                                   sim.s.occupied_tiles.intersection(mm.G[u]))
                            if not gates:
                                continue
                            origins_now=sim.s.team(t).tile_id
                            if origins_now in gates:
                                pads=[]
                            elif interleave:
                                rate=sim.eng._bagua_move_occ if sim.eng.has_bagua(sim.s) else sim.eng._move_occupied
                                quote,parent=_roads(mm,sim.s.occupied_tiles,gates,rate,(.03,160.)[mode])
                                if origins_now not in quote or quote[origins_now][1]>estimated+rate:
                                    continue
                                pads=[]
                                p=origins_now
                                while p in parent:
                                    q=parent[p]
                                    if mm.portals.get(p)==q:
                                        pads.append(p)
                                    p=q
                            else:
                                p=origins_now
                                parent=e.roads[mode][1]
                                pads=[]
                                while p in parent:
                                    q=parent[p]
                                    if mm.portals.get(p)==q:
                                        pads.append(p)
                                    p=q
                            trial=sim.clone() if pads else sim
                            if not all(trial.fixed_teleport(t,p,wait_days_if_needed=False) for p in pads):
                                continue
                            ok=(trial.fixed_teleport(t,mm.portals[u],wait_days_if_needed=False) if e.portal else
                                trial.move_and_resolve(t,u,wait_days_if_needed=False))
                        if ok:
                            sim=trial
                            work[t].popleft()
                            completed+=1
                            changed=True
                            break
                    if not changed:
                        sim.end_day()
                return sim if completed==n and sim.s.occupied_tiles==source.s.occupied_tiles else None
            for parallel in (True,False):
                s=simulate(parallel)
                if s is not None:
                    found.append(s)
    return found
