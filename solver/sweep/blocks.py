"""Schedule nearby occupations in arbitrary order with shared crews and scrolls.

The opened road graph depends on the completed subset within each block. A
reverse shortest-path tree is cached for each subset and legal next target.
Only labels retaining the stated merit and supply recipients are expanded.
"""
from collections import namedtuple
from functools import lru_cache
from heapq import nlargest
from math import inf

from solver.macro.dispatch import _day_two, _roads


Task=namedtuple("Task","tile actor portal wm sup")
Label=namedtuple("Label","pos ap wm sup swift bank day cash score path")


def _tasks(source,initial):
    mm=source.mm
    old=set(initial.s.occupied_tiles)
    wt=dict(mm.wm_towers); st=dict(mm.supply_towers)
    w=[initial.team_wm_remaining(t.team_id) for t in initial.s.teams]
    s=[t.buff_remaining("兵粮") for t in initial.s.teams]
    debit=bool(initial.eng.policy.fixed_teleport.strategic_buff_counts_consumed)
    tasks=[]
    for line in source.lines[source.lines.index("END_DAY")+1:]:
        p=line.split()
        if len(p)<3 or p[0] not in ("TELEPORT","OCCUPY","TRADE","TRAIN"):
            continue
        t,u=int(p[1][1:]),int(p[2])
        portal=p[0]=="TELEPORT"
        new=u not in old
        if new:
            tasks.append(Task(u,t,portal,bool(w[t]),bool(s[t])))
        charge=int(not portal or debit)
        w[t]=max(0,w[t]-charge)+(wt.get(u,0) if new else 0)
        s[t]=max(0,s[t]-charge)+(st.get(u,0) if new else 0)
        old.add(u)
    if old!=source.s.occupied_tiles:
        raise ValueError("Missing macro occupations")
    return tasks


def reorder_blocks(source,width=50,span=6,lookahead=2):
    initial=_day_two(source)
    mm=source.mm
    rho=mm.marginal_ev_cutoff
    wt=dict(mm.wm_towers); st=dict(mm.supply_towers); ft=dict(mm.swift_towers)
    camps=set(mm.camps); refunds=set(mm.scroll_bosses)
    gain=mm.d.season["daily_action_recovery"];cap=mm.d.season["max_action_storage"]
    daily=mm.d.level_row(initial.s.level)["daily_food"]
    bank_cap=mm.d.movement_rules["teleport_scroll"]["max_per_season"]
    debit=int(bool(initial.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    teams=initial.s.teams
    states=[Label(tuple(t.tile_id for t in teams),tuple(t.action_times for t in teams),
                  tuple(t.buff_remaining("战勋") for t in teams),tuple(t.buff_remaining("兵粮") for t in teams),
                  tuple(t.buff_remaining("迅疾") for t in teams),initial.s.teleport_scrolls,initial.s.day,
                  initial.s.food,0.,())]
    old=set(initial.s.occupied_tiles)
    events=_tasks(source,initial)
    ap={e.tile:int(mm.d.occupy_action_cost(mm.d.tiles[e.tile]).get("value") or 0) for e in events}
    def replace(p,t,a):
        return p[:t]+(a,)+p[t+1:]
    # Work with a small index neighborhood in the original calendar. Stop a
    # block exactly at the Bagua transition to price each first visit correctly.
    start=0
    while start<len(events):
        post=mm.badge_set<=old
        n=min(span,len(events)-start)
        if not post and mm.badge_set<=old|{e.tile for e in events[start:start+n]}:
            last=max(i for i in range(n) if events[start+i].tile in mm.badge_set-old)
            n=last+1
        block=events[start:start+n]
        step=initial.eng._bagua_move_occ if post else initial.eng._move_occupied
        landing=initial.eng._bagua_move_unocc if post else initial.eng._move_unoccupied
        value=[0 if e.portal else mm.post_cost[e.tile]+(0 if post else mm.pre_tax[e.tile])-landing for e in block]
        @lru_cache(None)
        def road(mask,j):
            owned=old|{e.tile for i,e in enumerate(block) if mask>>i&1}
            e=block[j];u=e.tile
            gates=({mm.portals[u]} & owned) if e.portal else owned.intersection(mm.G[u])
            if not gates:
                return ()
            return tuple(_roads(mm,owned,gates,step,fee)[0] for fee in ((.02,180.) if debit else (.02,)))
        future=events[start+n:start+n+15]
        future_by_team=[[mm.bfs_dist(e.tile,use_tp=True) for e in future if e.actor==t][:2] for t in range(len(teams))]
        init=[(0,state) for state in states]
        for depth in range(n):
            pool={}
            for mask,state in init:
                pos,aps,wm,sup,swift,bank,day,cash,score,trace=state
                for j,e in enumerate(block):
                    if mask>>j&1:
                        continue
                    u=e.tile
                    # Require the original order within a carrier's charged package.
                    if e.wm or e.sup or u in wt or u in st:
                        if any(not mask>>h&1 and b.actor==e.actor and (b.wm or b.sup or b.tile in wt or b.tile in st)
                               for h,b in enumerate(block[:j])):
                            continue
                        actors=(e.actor,)
                    else:
                        actors=range(len(teams))
                    roads=road(mask,j)
                    if not roads:
                        continue
                    next_mask=mask|(1<<j)
                    for t in actors:
                        choices=[]
                        for method,labels in enumerate(roads):
                            if pos[t] not in labels:
                                continue
                            _,paid,hops=labels[pos[t]]
                            pair=paid+(0 if e.portal else landing),(hops+int(e.portal))*debit
                            if not any(z[1:]==pair for z in choices):
                                choices.append((method,*pair))
                        if bank and not e.portal:
                            choices.append((2,0,0))
                        for method,paid,hops in choices:
                            w=max(0,wm[t]-hops);s=max(0,sup[t]-hops);f=max(0,swift[t]-hops)
                            if not e.portal and (bool(w)!=e.wm or bool(s)!=e.sup):
                                continue
                            if e.portal and debit and (bool(wm[t])!=e.wm or bool(sup[t])!=e.sup):
                                continue
                            use=int(not e.portal)
                            cost=value[j]+paid-(mm.supply_save[u] if s and use else 0)
                            need=0 if f or e.portal else ap[u]
                            wait=max(0,(need-aps[t]+gain-1)//gain,(cost-cash+daily-1)//daily)
                            when=day+wait
                            if when>min(mm.season_days,source.s.day+7):
                                continue
                            available=tuple(min(cap,a+wait*gain) for a in aps) if wait else aps
                            aa=replace(available,t,min(cap,available[t]-need+int(u in camps)))
                            pp=replace(pos,t,u)
                            ww=replace(wm,t,max(0,w-use)+wt.get(u,0))
                            ss=replace(sup,t,max(0,s-use)+st.get(u,0))
                            ff=replace(swift,t,max(0,f-use)+ft.get(u,0))
                            bb=min(bank_cap,bank-int(method==2)+int(u in refunds))
                            money=cash+wait*daily-cost+(initial.eng.camp_food(when) if u in camps else 0)
                            merit=score+(mm.wm_bonus[u] if w and use else 0)
                            key=(next_mask,pp,ww,ss,ff,bb,when,tuple(a//3 for a in aa))
                            # Charge inventories and forecast accesses are prices,
                            # never credited to a published replay.
                            rank=merit/rho+money-when*daily+bb*110-when*5+.45*sum(aa)
                            if lookahead:
                                rank-=lookahead*sum(min((D.get(p,len(mm.G)) for D in future_by_team[h]),default=0)
                                                    for h,p in enumerate(pp))
                            if key not in pool or rank>pool[key][0]:
                                pool[key]=rank,(next_mask,Label(pp,aa,ww,ss,ff,bb,when,money,merit,
                                                              trace+((start+j,t,method),)))
            if not pool:
                road.cache_clear()
                print("BLOCKS stalled",start,depth,flush=True)
                return source
            # Keep a small reserve for alternative scroll inventories and crew
            # endpoints, otherwise a single preferred ordering fills the beam.
            ranked=nlargest(width*3,pool.values(),key=lambda z:z[0])
            init=[]
            seen={}
            for rank,item in ranked:
                mask,state=item
                sig=(mask,state.pos,state.wm,state.sup,state.bank)
                if seen.get(sig,0)>=2:
                    continue
                init.append(item);seen[sig]=seen.get(sig,0)+1
                if len(init)>=width:
                    break
        states=[s for _,s in init]
        old.update(e.tile for e in block)
        road.cache_clear()
        start+=n
    best=None
    for state in states[:6]:
        sim=initial.clone()
        for i,t,method in state.path:
            e=events[i];u=e.tile
            if method==2:
                if not sim.scroll_and_resolve(t,u):
                    break
                continue
            occ=sim.s.occupied_tiles
            gates={mm.portals[u]} if e.portal else occ.intersection(mm.G[u])
            _,parents=_roads(mm,occ,gates,sim.eng._bagua_move_occ if sim.eng.has_bagua(sim.s)
                             else sim.eng._move_occupied,(.02,180.)[method])
            v=sim.s.team(t).tile_id
            ok=True
            while v in parents:
                z=parents[v]
                if mm.portals.get(v)==z and not sim.fixed_teleport(t,v):
                    ok=False;break
                v=z
            if not ok or not (sim.fixed_teleport(t,mm.portals[u]) if e.portal else sim.move_and_resolve(t,u)):
                break
        else:
            if sim.s.occupied_tiles!=source.s.occupied_tiles:
                continue
            score=sim.wm_gained/rho+sim.s.food-sim.s.day*daily+sim.s.teleport_scrolls*50
            if best is None or score>best[0]:
                best=score,sim
    return best[1] if best else source
