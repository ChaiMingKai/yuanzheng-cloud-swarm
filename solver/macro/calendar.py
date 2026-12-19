"""Reschedule three physical crew itineraries against camp deadlines and shared food."""
from dataclasses import dataclass

from solver.macro.dispatch import _day_two


@dataclass
class Job:
    index: int
    tile: int
    kind: str
    first: bool
    post: bool
    steps: int
    day: int


def _itineraries(source,base,offset=None):
    mm=base.mm
    old=set(base.s.occupied_tiles)
    pos={t.team_id:t.tile_id for t in base.s.teams}
    jobs={t:[] for t in pos}
    day=base.s.day
    def distance(a,b):
        if a==b:
            return 0
        seen={a}
        front=[a]
        for hops in range(1,len(old)+2):
            nxt=[]
            for u in front:
                for v in mm.G[u]:
                    if v==b:
                        return hops
                    if v in old and v not in seen:
                        seen.add(v)
                        nxt.append(v)
            if not nxt:
                break
            front=nxt
        raise ValueError("Disconnected generated crew itinerary")
    if offset is None:
        offset=source.lines.index('END_DAY')+1
    for i,line in enumerate(source.lines[offset:],offset):
        p=line.split()
        if not p:
            continue
        if p[0].startswith('Day'):
            day=int(p[0][3:])
            continue
        if p[0] not in ('OCCUPY','TRAIN','TRADE','TELEPORT','SCROLL_TELEPORT'):
            continue
        t,u=int(p[1][1:]),int(p[2])
        if p[0]=='SCROLL_TELEPORT':
            jobs[t].append(Job(i,u,"landing",False,mm.badge_set <= old,0,day))
            pos[t]=u
            continue
        portal=p[0]=='TELEPORT'
        flight = pos[t] == u and not portal
        if not portal and u in old:
            continue
        first=u not in old
        kind='portal' if portal else 'settle' if flight else 'walk'
        steps=0 if flight else distance(pos[t],mm.portals[u] if portal else u)-int(not portal)
        jobs[t].append(Job(i,u,kind,first,mm.badge_set<=old,steps,day))
        old.add(u)
        if portal:
            old.add(mm.portals[u])
        pos[t]=u
    return jobs


def retime_camps(source,attempts=10):
    base=_day_two(source)
    mm=base.mm
    if base.s.unlocked_team_ids != source.s.unlocked_team_ids:
        return []
    jobs=_itineraries(source,base)
    camps=set(mm.camps)
    focus=[]
    for t,tasks in jobs.items():
        for j,k in enumerate(tasks):
            if k.tile in camps:
                cliff=mm.s2_end if k.day>mm.s2_end else mm.s1_end
                if k.day>cliff:
                    focus.append((k.day-cliff,t,j,cliff))
    focus.sort()
    next_camp={}
    for t,tasks in jobs.items():
        food=float('inf')
        for i in reversed(range(len(tasks))):
            k=tasks[i]
            if k.tile in camps:
                food=0.
            elif food!=float('inf'):
                food+=(mm.post_cost[k.tile]+(0 if k.post else mm.pre_tax[k.tile])) if k.first else 0
            next_camp[t,i]=food
    results=[]
    seen=set()
    for design in range(attempts):
        sim=base.clone()
        cursor={t:0 for t in jobs}
        target=focus[(design-3)%len(focus)] if design>=3 and focus else None
        while any(cursor[t]<len(jobs[t]) for t in jobs) and sim.s.day<=min(mm.season_days,source.s.day+12):
            choices=[]
            owned=sim.s.occupied_tiles
            has_bagua=sim.eng.has_bagua(sim.s)
            step=sim.eng._bagua_move_occ if has_bagua else sim.eng._move_occupied
            for t,i in cursor.items():
                if i>=len(jobs[t]):
                    continue
                k=jobs[t][i]
                if k.post and not has_bagua:
                    continue
                tm=sim.s.team(t)
                if k.kind=='portal':
                    entry=mm.portals[k.tile]
                    if k.first!=(k.tile not in owned):
                        continue
                    food,path=sim.occ_path_cost(tm.tile_id,entry)
                    if path is None or food>sim.s.food:
                        continue
                    steps=len(path)-1
                elif k.kind=='landing':
                    if not sim.s.teleport_scrolls or k.tile not in sim.eng.flying_targets(sim.s,t):
                        continue
                    steps=0
                else:
                    if k.tile in owned or not sim.can_afford_now(t,k.tile):
                        continue
                    move,_,_=sim.capture_cost(t,k.tile)
                    steps=(move-sim.eng.move_food_cost(sim.s,k.tile))//step
                debt=max(0,steps-k.steps)
                calendar=next_camp[t,i]
                hurry=max(0.,1-min(calendar/mm.d.level_row(sim.s.level)['daily_food'],1.)) if sim.s.day<=mm.s2_end else 0.
                price=k.index*(.45,.9,.25)[design%3]+steps*.9+debt*14.-hurry*(36,70,95)[design%3]
                if target and target[1]==t and i<=target[2] and sim.s.day<=target[3]:
                    price-=100+max(0,sim.s.day-target[3]+6)*10
                if k.tile in mm.badge_set and not has_bagua:
                    price-=10.
                choices.append((price,t,k))
            for _,t,k in sorted(choices,key=lambda x:(x[0],x[1])):
                if k.kind=='portal':
                    ok=sim.fixed_teleport(t,mm.portals[k.tile],wait_days_if_needed=False)
                elif k.kind=='landing':
                    ok=sim.scroll_reposition(t,k.tile)
                else:
                    ok=sim.move_and_resolve(t,k.tile,wait_days_if_needed=False)
                if ok:
                    cursor[t]+=1
                    break
            else:
                if sim.s.day>=mm.season_days:
                    break
                sim.end_day()
        if any(cursor[t]!=len(jobs[t]) for t in jobs) or sim.s.occupied_tiles!=source.s.occupied_tiles:
            continue
        sig=(sim.bagua_day,sim.wm_gained,sim.camp_food_gained,sim.total_otm,sim.s.food,sim.s.day)
        if sig not in seen:
            seen.add(sig)
            results.append((sim,design))
    return results


def calendar_beam(source,width):
    """Search interleavings of fixed crew walks using a time-dependent owned-road graph."""
    from functools import lru_cache
    from math import ceil,inf
    from solver.macro.footprint import _distance
    base=_day_two(source)
    mm=base.mm
    ids=[t.team_id for t in base.s.teams]
    if base.s.unlocked_team_ids != source.s.unlocked_team_ids:
        return None
    itinerary=_itineraries(source,base)
    jobs=[itinerary[t] for t in ids]
    start=tuple(0 for _ in ids)
    origin=[base.s.team(t).tile_id for t in ids]
    daily=mm.d.level_row(base.s.level)['daily_food']
    recovery=mm.d.season['daily_action_recovery']
    ap_cap=mm.d.season['max_action_storage']
    max_scroll=mm.d.movement_rules['teleport_scroll']['max_per_season']
    refills=set(mm.scroll_bosses)
    camps=set(mm.camps)
    base_camp=base.eng.camp_food(1)
    calendar=[0]+[base.eng.camp_food(d) or 0 for d in range(1,mm.season_days+1)]
    stations=dict(mm.supply_towers)
    swift=dict(mm.swift_towers)
    prices=[]
    camp_indices=[]
    owners={}
    rates=[]
    for h,group in enumerate(jobs):
        wet=base.s.team(ids[h]).buff_remaining('兵粮')
        fast=base.s.team(ids[h]).buff_remaining('迅疾')
        rates.append([])
        expense=[0]
        indices=[]
        for i,k in enumerate(group):
            u=k.tile
            if k.first:
                owners[u]=h,i
            fg=mm.post_cost[u]-(mm.supply_save[u] if wet else 0) if k.kind!='portal' else 0
            if k.kind=='landing':
                rates[h].append((0,0))
                expense.append(expense[-1])
                continue
            if k.kind=='settle':
                fg-=base.eng._bagua_move_unocc
            ap=0 if fast or k.kind=='portal' else int(mm.d.occupy_action_cost(mm.d.tiles[u]).get('value') or 0)
            rates[h].append((fg,ap))
            expense.append(expense[-1]+fg)
            if u in camps:
                indices.append(i)
            debit=int(k.kind!='portal' or bool(base.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
            wet=max(0,wet-debit)+stations.get(u,0)*k.first
            fast=max(0,fast-debit)+swift.get(u,0)*k.first
        prices.append(expense)
        camp_indices.append(indices)
    badge_jobs=[owners[u] for u in mm.badge_set-base.s.occupied_tiles]

    @lru_cache(maxsize=width*8)
    def roads(q):
        owned=set(base.s.occupied_tiles)
        for h,group in enumerate(jobs):
            owned.update(k.tile for k in group[:q[h]] if k.first)
            owned.update(mm.portals[k.tile] for k in group[:q[h]] if k.kind=="portal")
        bagua=all(q[h]>i for h,i in badge_jobs)
        transitions=[]
        for h,group in enumerate(jobs):
            i=q[h]
            if i==len(group):
                continue
            k=group[i]
            if k.post and not bagua or (k.kind!="landing" and k.first!=(k.tile not in owned)):
                continue
            pos=group[i-1].tile if i else origin[h]
            entry_food = 0
            if k.kind=="landing":
                probe = base.s.clone()
                probe.occupied_tiles = owned
                probe.team(ids[h]).tile_id = pos
                distance = 0 if k.tile in base.eng.flying_targets(probe, ids[h]) else inf
            elif k.kind=="settle":
                distance = 0 if pos == k.tile else inf
            elif k.kind=='portal':
                gate=mm.portals[k.tile]
                distance = 0 if gate == pos else _distance(mm.G,owned,pos,gate)
                if gate not in owned and pos != gate:
                    distance -= 1
                    entry_food = base.eng._bagua_move_unocc if bagua else base.eng._move_unoccupied
            else:
                distance=_distance(mm.G,owned,pos,k.tile)-1
            if distance==inf:
                continue
            otm=distance*(base.eng._bagua_move_occ if bagua else base.eng._move_occupied)
            food,ap=rates[h][i]
            tax=0 if bagua or k.kind in ('portal','landing') else mm.pre_tax[k.tile]
            if not bagua and k.kind=='settle':
                tax-=base.eng._move_unoccupied-base.eng._bagua_move_unocc
            transitions.append((h,k,otm,tax,food+tax+otm+entry_food,ap))
        return transitions

    def promise(q,day,food):
        # Each crew's missing camp needs its physically preceding jobs paid
        # for. Use this optimistic arrival to rank labels before a reward cliff.
        loss=0.
        for h,indices in enumerate(camp_indices):
            for i in indices:
                if i>=q[h]:
                    spend=prices[h][i]-prices[h][q[h]]
                    arrival=min(mm.season_days,day+max(0,ceil((spend-food*.50)/(daily*.7))))
                    loss+=base_camp-calendar[arrival]
        return loss

    states=[(start,base.s.day,base.s.food,tuple(base.s.team(t).action_times for t in ids),base.s.teleport_scrolls,0,b'')]
    for _ in range(sum(map(len,jobs))):
        next_labels={}
        for q,day,cash,aps,bank,loss,order in states:
            for h,k,otm,tax,cost,action in roads(q):
                fly=k.kind=='landing'
                if fly and not bank:
                    continue
                wait=max(0,ceil((cost-cash)/daily),ceil((action-aps[h])/recovery))
                when=day+wait
                if when>min(mm.season_days,source.s.day+8):
                    continue
                budget=cash+wait*daily-cost
                ap=[min(ap_cap,a+wait*recovery) for a in aps]
                ap[h]=min(ap_cap,ap[h]-action+int(k.tile in camps))
                regret=loss+otm+tax
                if k.tile in camps:
                    budget+=calendar[when]
                    regret+=base_camp-calendar[when]
                nb=min(max_scroll,bank-int(fly)+int(k.tile in refills and k.first))
                steps=list(q)
                steps[h]+=1
                nxt=tuple(steps)
                estimate=regret+.68*promise(nxt,when,budget)+1.1*when-.09*sum(ap)
                key=nxt,nb
                label=(nxt,when,budget,tuple(ap),nb,regret,order+bytes([h]))
                if key not in next_labels or estimate<next_labels[key][0]:
                    next_labels[key]=estimate,label
        if not next_labels:
            return None
        states=[x[1] for x in sorted(next_labels.values(),key=lambda x:x[0])[:width]]
    order=min(states,key=lambda x:(x[5],x[1],-sum(x[3])))[-1]
    sim=base.clone()
    q=list(start)
    for h in order:
        k=jobs[h][q[h]]
        q[h]+=1
        t=ids[h]
        if k.kind=='portal':
            ok=sim.fixed_teleport(t,mm.portals[k.tile])
        elif k.kind=='landing':
            ok=sim.scroll_reposition(t,k.tile)
        else:
            ok=sim.move_and_resolve(t,k.tile)
        if not ok:
            return None
    return sim if sim.s.occupied_tiles==source.s.occupied_tiles else None
