"""Reconstruct a generated landmark schedule through a dynamically priced map."""
from collections import defaultdict
from heapq import heappop, heappush
from math import inf

from solver.macro.dispatch import _day_two, replay_prefix


def _landmarks(source,early,release):
    mm=source.mm
    owned={mm.start_tile}
    creators={}
    active={}
    merit=dict(mm.wm_towers)
    supplies=dict(mm.supply_towers)
    special=set(mm.bosses)|set(mm.trainings)|set(mm.camps)|merit.keys()|supplies.keys()
    special.update(mm.badges)
    cut=None
    d1=source.lines.index("END_DAY")
    pre_tiles=set()
    jobs=defaultdict(dict)
    for i,line in enumerate(source.lines):
        p=line.split()
        if len(p)<3 or p[0] not in ("OCCUPY","TRADE","TRAIN","TELEPORT"):
            continue
        kind,t,u=p[0],int(p[1][1:]),int(p[2])
        w,s=active.get(t,(0,0))
        debit=(kind!="TELEPORT" or bool(mm.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
        active[t]=(max(0,w-debit)+merit.get(u,0)*int(u not in owned),
                   max(0,s-debit)+supplies.get(u,0)*int(u not in owned))
        if u in owned:
            continue
        if cut is None:
            pre_tiles.add(u)
        if (i>d1 if early else cut is not None):
            if u in special or (w and not release) or s:
                jobs[t][u]=(i,u,bool(w),bool(s))
                if w or u in merit or u in mm.badge_set:
                    # A teammate's previously built access to this landmark is
                    # a legitimate paving task even when its tile is ordinary.
                    approaches=[v for v in mm.G[u] if v in owned]
                    if approaches and not any(v not in creators for v in approaches):
                        v=min(approaches,key=lambda x:creators[x][1])
                        crew,j=creators[v]
                        if crew!=t:
                            jobs[crew].setdefault(v,(j,v,False,False))
            creators[u]=(t,i)
        owned.add(u)
        if cut is None and mm.badge_set<=owned:
            cut=i
    if cut is None:
        raise ValueError("Expected a generated Bagua opening")
    base=_day_two(source) if early else replay_prefix(source,source.lines[:cut+1])
    return base,{t.team_id:sorted(jobs[t.team_id].values()) for t in base.s.teams},cut,pre_tiles


def rethread(source,flavor,*,plan=None,verbose=True,setup=None,advice=None,harvest=False,flight_schedule=None,
             wing=None,footprint=None,submarg_scale=1.0,enroute_302=False):
    early=flavor>=24
    release=flavor>=12
    if setup is None:
        sim,jobs,bagua_index,pre_tiles=_landmarks(source,early,release)
    else:
        initial,jobs,bagua_index,pre_tiles=setup
        sim=initial.clone()
    if plan is not None:
        jobs=plan
    mm=sim.mm
    camps=set(mm.camps)
    supers=set(mm.wm_super_targets)
    towers=dict(mm.wm_towers)|dict(mm.supply_towers)
    flags=supers|towers.keys()
    if wing is not None:
        from solver.macro.wings import WingMacro
        paving=WingMacro(sim,wing)
        jobs={t:[x for x in items if not x[3] or x[1] in flags|camps|mm.badge_set]
              for t,items in jobs.items()}
    rho=mm.marginal_ev_cutoff
    price={u:max(0.,mm.post_cost[u]-mm.base_exp[u]/rho) for u in mm.G}
    graph=mm.G
    portals=mm.portals
    old_cost=sim.eng._bagua_move_occ
    orig_cut=sim.total_otm
    moves=defaultdict(int)
    q={t:0 for t in jobs}
    flags_refund=set(mm.scroll_bosses)
    planned={item[1] for a in jobs.values() for item in a}
    corridors=set() if advice is None else advice["edges"]
    daylimit=min(mm.season_days-1,source.s.day+10)
    flights=(85.,155.,240.,320.)[(flavor//3)%4]
    def offers(t,goals,owned,w,s,allowance,pre):
        src=sim.s.team(t).tile_id
        fee=(2.,6.,12.)[flavor%3]
        if len(camps-owned)>2 and sim.s.day<=mm.s2_end:
            fee+=4.
        dist={src:0.}
        used={src:0}
        parent={}
        heap=[(0.,src)]
        prices={}
        while heap:
            d,u=heappop(heap)
            if dist[u]!=d:
                continue
            if u in goals:
                prices[u]=d
                if len(prices)==len(goals):
                    break
            if u!=src and u not in owned and (u in flags or (w and used[u]>=allowance and u not in goals)):
                # The last permitted intermediate can still step onto the
                # target, or return to the existing road.
                if u in flags:
                    continue
            if u in goals and u!=src and w and u not in owned and not allowance:
                continue
            for v in graph[u]:
                if v in owned:
                    cost=sim.eng._move_occupied if pre else old_cost
                elif v in goals:
                    cost=.02
                elif v in flags or (w and used[u]>=allowance):
                    continue
                else:
                    p_v=price[v]
                    if submarg_scale!=1.0 and not pre and not w and not s and p_v>0. and v not in portals:
                        p_v*=submarg_scale
                    cost=fee+p_v
                    if pre:
                        cost+=mm.pre_tax[v]+(0 if v in pre_tiles else 10.)
                    if w:
                        cost+=max(0.,mm.max_normal_wm-mm.wm_bonus[v])/rho
                    if v in camps:
                        cost=1.+(mm.max_normal_wm/rho if w else 0.)
                    if s:
                        cost+=max(0,max_save-mm.supply_save[v])*.7
                    if advice is not None and ((u,v) in corridors or (v,u) in corridors):
                        cost=max(.5,cost-advice["credit"])
                    if wing is not None and not pre and not w and not s:
                        degree=paving.degree_left.get(v)
                        cost=max(.4,cost+paving.cut_cost.get(v,0.)*.55
                                 -(3. if degree is not None and degree<=2 else 0.))
                    if footprint is not None and not pre and not w and not s:
                        cost=max(.45,cost+footprint.get(v,0.))
                z=d+cost+.001
                if z<dist.get(v,inf):
                    dist[v]=z
                    used[v]=used[u]+int(v not in owned)
                    parent[v]=u
                    heappush(heap,(z,v))
            v=portals.get(u)
            if v is not None:
                z=d+.03+(85 if w else 22 if s else 0)*debit
                if z<dist.get(v,inf):
                    dist[v]=z
                    used[v]=used[u]+debit
                    parent[v]=u
                    heappush(heap,(z,v))
        return prices,parent
    max_save=max(mm.supply_save.values())
    debit=int(bool(sim.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    while sim.s.day<=daylimit:
        owned=sim.s.occupied_tiles
        pre=not sim.eng.has_bagua(sim.s)
        outstanding=supers-owned
        if wing is not None:
            paving.sim=sim
            paving._topology()
            discounted=False
            for t in jobs:
                if sim.team_has_supply(t) and not sim.team_has_wm(t) and paving._discount(t):
                    discounted=True
                    break
            if discounted:
                continue
        inventory=sum(sim.team_wm_remaining(t) for t in jobs)+sum(n for u,n in mm.wm_towers if u not in owned)
        for t in jobs:
            while q[t]<len(jobs[t]) and jobs[t][q[t]][1] in owned:
                q[t]+=1
        if all(q[t]==len(jobs[t]) for t in jobs):
            break
        next_idx=min(items[q[t]][0] for t,items in jobs.items() if q[t]<len(items))
        options=[]
        for t,items in jobs.items():
            w=sim.team_wm_remaining(t)
            supply=sim.s.team(t).buff_remaining("兵粮")
            current=items[q[t]:q[t]+1]
            if pre and current and current[0][0]>bagua_index:
                current=[]
            # Route spare crews to a still-closed gate when a carrier cannot
            # legally fly to any neighbor of its next boss.
            support=[]
            for h,other in jobs.items():
                if t==h or q[h]>=len(other):
                    continue
                idx,u,was_w,_=other[q[h]]
                if pre and idx>bagua_index:
                    continue
                if not w and (was_w or sim.team_has_wm(h)) and u in supers and not owned.intersection(graph[u]):
                    for v in graph[u]:
                        if v not in flags and v not in owned:
                            support.append((idx,v,False,False))
            if advice is not None and not w and not supply:
                at=sim.s.team(t).tile_id
                open_goals=[x[1] for x in current+support]
                for h,group in jobs.items():
                    if q[h]<len(group) and sim.team_has_wm(h):
                        u=group[q[h]][1]
                        if not owned.intersection(graph[u]):
                            open_goals.append(u)
                distances=[advice["distance"][u] for u in open_goals if u in advice["distance"]]
                for v in graph[at]:
                    if v in owned or v in planned or v in flags or v not in advice["members"]:
                        continue
                    progress=max((d[at]-d[v] for d in distances),default=0)
                    if current and progress<=0:
                        continue
                    pair=(at,v) in corridors or (v,at) in corridors
                    rank=(13 if current else 19)-9*progress-7*pair+min(20,price[v])*.4
                    if "wings" in advice:
                        if v not in advice["wings"].get(t,set()):
                            continue
                        if not current and sim.s.day>mm.s1_end:
                            rank-=13
                    options.append((rank,t,v,False,[v]))
            available_supers={u for u in outstanding if owned.intersection(graph[u]) and (not pre or u in mm.badge_bosses)}
            opportunistic=available_supers if harvest and w else set()
            if not current and not support and not opportunistic:
                continue
            goals={x[1] for x in current+support}|opportunistic
            where=sim.s.team(t).tile_id
            nearby=set()
            if wing is not None and not pre and not w and not supply and sim.s.day<=mm.s2_end:
                distances=paving._dist(where)
                nearby={c for c in camps-owned if distances.get(c,999)<=5+wing%3}
                goals.update(nearby)
            if not w and not supply:
                goals.update(v for v in graph[where] if v in camps and v not in owned)
            future_super=0
            if w and release:
                for _,v,buffed,_ in items[q[t]:]:
                    if v in dict(mm.wm_towers):
                        break
                    if v not in owned and v in supers and buffed:
                        future_super+=1
            allowance=min(4,max(0,w-future_super)) if release else 0
            if harvest:
                allowance=min(allowance,max(0,inventory-len(outstanding)))
            prices,parent=offers(t,goals,owned,w,supply,allowance,pre)
            for u in goals:
                job=next((x for x in current if x[1]==u),None)
                mobile=u in opportunistic and job is None
                helping=job is None and u not in camps and not mobile
                idx=job[0] if job else next((j for j,v,_,_ in support if v==u),next_idx)
                if harvest and not w and u in supers and inventory>=len(outstanding):
                    continue
                if harvest and w and u not in supers and w<=future_super and inventory<=len(outstanding)+1:
                    continue
                if job and job[2] and not w and u in supers:
                    continue
                if u in supers and not w and source.wm_gained>sim.wm_gained and flavor<12:
                    continue
                is_frontier=bool(owned.intersection(graph[u]))
                can_fly=sim.s.teleport_scrolls and is_frontier
                if u not in prices and not can_fly:
                    continue
                d=prices.get(u,inf)
                if flight_schedule is not None and u in flight_schedule:
                    fly = bool(can_fly and flight_schedule[u])
                else:
                    fly = (can_fly and d > (0 if u in flags_refund and w else flights))
                if fly:
                    path=[u]
                    d=0 if u in flags_refund else flights
                else:
                    if u not in prices:
                        continue
                    path=[]
                    v=u
                    while v!=where:
                        path.append(v)
                        v=parent[v]
                    path.reverse()
                if not path:
                    continue
                urgency=0
                if u in camps:
                    urgency=45 if sim.s.day<=mm.s2_end else 10
                if helping:
                    urgency+=25 if not current else -15
                if u in nearby and job is None:
                    urgency-=6+max(0,paving._dist(where).get(u,999)-2)*2
                if mobile:
                    if u not in flags_refund and d>90 and current:
                        continue
                    urgency+=30+15*(mm.wm_bonus[u]/max(1,mm.max_normal_wm*10))
                fresh=sum(v not in owned for v in path)
                score=(idx-next_idx)*(.10,.25,.55)[(flavor//4)%3]+d*.18+fresh*.9-urgency
                options.append((score,t,u,bool(fly),path))
        changed=False
        for _,t,target,fly,path in sorted(options,key=lambda x:x[0]):
            if fly:
                if sim.scroll_and_resolve(t,target,wait_days_if_needed=False):
                    changed=True
                    moves["flight"]+=1
                    break
                continue
            prev=sim.s.team(t).tile_id
            trial=sim
            if (wing is not None and not pre and not sim.team_has_wm(t) and not sim.team_has_supply(t)
                    and path[0] in graph[prev] and path[0] not in owned):
                adjacent=set(graph[prev]).intersection(graph[path[0]],paving.high_yield)-owned-flags-camps
                ears=[(paving.degree_left[v],v) for v in adjacent if v not in planned
                      and paving.degree_left[v]<=1+int(sim.s.day>mm.s1_end)]
                if ears and sim.move_and_resolve(t,min(ears)[1],wait_days_if_needed=False):
                    moves["sweep"]+=1
                    changed=True
                    break
            for v in path:
                if (enroute_302 and not pre and not sim.team_has_wm(t) and not sim.team_has_supply(t)
                        and (portals.get(prev)==v or v not in trial.s.occupied_tiles)):
                    from solver.macro.sector import _find_occ_walk_inner_merchants, _merchant_cp_ok
                    if _merchant_cp_ok(trial):
                        cur_t=trial.s.team(t).tile_id
                        if prev in trial.s.occupied_tiles and cur_t!=prev:
                            _ms=_find_occ_walk_inner_merchants(trial,t,prev)
                            if _ms and trial.execute_occ_portal_capture(t,_ms[0],wait_days_if_needed=False):
                                sim=trial
                                changed=True
                                moves["enroute_302"]+=1
                                break
                        elif (cur_t==prev and v not in trial.s.occupied_tiles and v not in camps
                              and v in graph[prev] and (not (camps-trial.s.occupied_tiles) or trial.s.day>mm.s1_end)):
                            ears302=[
                                m for m in graph[prev]
                                if m in graph[v] and m not in trial.s.occupied_tiles
                                and mm.d.tiles[m].type==302 and mm.ev_ratio[m]>rho
                            ]
                            if ears302 and trial.move_and_resolve(t,min(ears302),wait_days_if_needed=False):
                                sim=trial
                                changed=True
                                moves["enroute_302"]+=1
                                break
                if portals.get(prev)==v:
                    if trial is sim:
                        trial=sim.clone()
                    fresh=v not in trial.s.occupied_tiles
                    if not trial.fixed_teleport(t,prev,wait_days_if_needed=False):
                        break
                    if fresh:
                        sim=trial
                        changed=True
                        moves["portal"]+=1
                        break
                elif v not in trial.s.occupied_tiles:
                    if trial.move_and_resolve(t,v,wait_days_if_needed=False):
                        sim=trial
                        changed=True
                        moves["capture"]+=1
                    break
                prev=v
            if changed:
                break
        if not changed:
            sim.end_day()
    if verbose:
        print("LANDMARK REPLAY",flavor,sim.s.day,sim.wm_gained,sim.camp_food_gained,
              sim.supply_saved,sim.total_otm,sim.total_otm-orig_cut,
              "pending",len(planned-sim.s.occupied_tiles),dict(moves),flush=True)
    return sim
