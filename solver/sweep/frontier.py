"""Three-crew Bagua construction with concurrent tower and boss approaches."""
from heapq import heappop,heappush
from math import inf
from solver.macro.dispatch import _day_two
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


def frontier_opening(source,meta,flavor=0):
    mm=source.mm
    sim=_day_two(source)
    corridor=source.s.occupied_tiles
    towers={u for u,_ in mm.wm_towers if u in corridor}
    if not towers:
        return None
    bosses=set(mm.badge_bosses)
    badges=set(mm.badges)
    special=set(mm.bosses)|set(mm.trainings)|set(dict(mm.supply_towers))|set(dict(mm.wm_towers))
    graph=mm.G
    ports=mm.portals
    rho=mm.marginal_ev_cutoff
    step=sim.eng._move_occupied
    debit=int(bool(sim.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    spill=(6.,21.,52.,115.)[flavor%4]
    wm_extra=(1,3,5,7)[(flavor//4)%4]
    flight_price=(100,210,390,800)[(flavor//16)%4]
    since=sim.s.day
    economic={u:mm.pre_tax[u]+max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)
              + (0 if u in corridor else spill) for u in graph}
    for u in mm.camps:
        economic[u]=max(2.,economic[u]-45)
    ids=[t.team_id for t in sim.s.teams]
    focus={}
    while sim.s.day<=min(mm.s1_end+2,since+14) and not sim.eng.has_bagua(sim.s):
        occupied=sim.s.occupied_tiles
        pending=badges-occupied
        remaining_boss=bosses-occupied
        gates={u for u in remaining_boss if not occupied.intersection(graph[u])}
        tasks={u:"badge" for u in pending-bosses}
        for u in towers-occupied:
            tasks[u]="tower"
        for u in remaining_boss:
            tasks[u]="boss"
        for u in gates:
            for v in graph[u]:
                if v not in special and v not in occupied:
                    tasks.setdefault(v,"support")
        options=[]
        for t in ids:
            w=sim.team_wm_remaining(t)
            start=sim.s.team(t).tile_id
            allowance=max(0,min(wm_extra,w-len(remaining_boss))) if w else 0
            # The second resource dimension prevents an inexpensive route
            # that already spent its extra charges from blocking a legal one.
            origin=(start,0)
            dist={origin:0.}
            parent={}
            heap=[(0.,start,0)]
            good={}
            while heap:
                d,u,spent=heappop(heap)
                key=u,spent
                if dist[key]!=d:
                    continue
                if u in tasks and u not in good:
                    good[u]=(d,key)
                if u not in occupied and u in special:
                    continue
                for v in graph[u]:
                    ns=spent
                    if v in occupied:
                        cost=step
                    elif v in special:
                        if v not in tasks or (v in bosses and not w) or (v in towers and w):
                            continue
                        cost=0.
                    else:
                        if w:
                            if spent>=allowance:
                                continue
                            ns+=1
                        cost=economic[v]+(max(0,mm.max_normal_wm-mm.wm_bonus[v])/rho if w else 0)
                    nk=v,ns
                    z=d+cost+.02
                    if z<dist.get(nk,inf):
                        dist[nk]=z
                        parent[nk]=key
                        heappush(heap,(z,v,ns))
                v=ports.get(u)
                if v is not None:
                    ns=spent+int(bool(w))*debit
                    if ns<=allowance and d+.05+(45*debit if w else 0)<dist.get((v,ns),inf):
                        z=d+.05+(45*debit if w else 0)
                        dist[v,ns]=z
                        parent[v,ns]=key
                        heappush(heap,(z,v,ns))
            for u,kind in tasks.items():
                if (kind=="boss" and not w) or (kind=="tower" and w):
                    continue
                if w and kind!="boss" and remaining_boss:
                    continue
                can_fly=sim.s.teleport_scrolls and bool(occupied.intersection(graph[u]))
                d,end=good.get(u,(inf,None))
                flying=bool(can_fly and d>flight_price+(0 if kind=="boss" else 180))
                if end is None and not flying:
                    continue
                if flying:
                    path=[u]
                    d=flight_price
                else:
                    path=[]
                    while end!=origin:
                        path.append(end[0])
                        end=parent[end]
                    path.reverse()
                if not path:
                    continue
                first=next((v for v in path if v not in occupied),u)
                if w and first not in bosses and not allowance:
                    continue
                bias={"badge":0,"tower":-40,"boss":-60,"support":12}[kind]
                if focus.get(t)==u:
                    bias-=23
                if first in graph[start]:
                    bias-=22
                if kind=="support" and any(v in occupied for v in graph[u] if v in bosses):
                    continue
                options.append((d+bias,t,u,path,flying))
        change=False
        for _,t,target,path,flying in sorted(options,key=lambda a:a[0]):
            if flying:
                if sim.scroll_and_resolve(t,target,wait_days_if_needed=False):
                    change=True
                    focus[t]=target
                    break
                continue
            trial=sim
            prev=sim.s.team(t).tile_id
            for v in path:
                if ports.get(prev)==v:
                    if trial is sim:
                        trial=sim.clone()
                    fresh=v not in trial.s.occupied_tiles
                    if not trial.fixed_teleport(t,prev,wait_days_if_needed=False):
                        break
                    if fresh:
                        sim,change=trial,True
                        break
                elif v not in trial.s.occupied_tiles:
                    if trial.move_and_resolve(t,v,wait_days_if_needed=False):
                        sim,change=trial,True
                    break
                prev=v
            if change:
                focus[t]=target
                break
        if not change:
            sim.end_day()
    if not sim.eng.has_bagua(sim.s):
        return None
    detail=dict(meta,variant=f"{meta['variant']}_front{flavor}",bagua_day=sim.bagua_day,wm_at_bagua=sim.wm_gained,
                otm_at_bagua=sim.total_otm,camp_at_bagua=sim.camp_food_gained,food_at_bagua=sim.s.food,
                occ_at_bagua=len(sim.s.occupied_tiles),pre_tax_exact=_compute_exact_prebagua_tax(mm,sim.lines),
                scrolls_left=sim.s.teleport_scrolls,team_positions=[t.tile_id for t in sim.s.teams])
    return sim,detail
