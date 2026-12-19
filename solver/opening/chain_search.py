"""Reorder, reverse and exchange frontier chains between all three opening crews."""
from collections import deque
from heapq import heappush, heappop
from itertools import permutations

import networkx as nx
import numpy as np
from numba import njit

from solver.macro.dispatch import _roads, replay_prefix
from solver.opening.joint_opening import _chains
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


@njit(cache=False)
def _evaluate(order, actors, preferred, flights, data):
    (adj,pads,chain,size,owned0,pos0,wm0,ap0,nums,iw,properties,settings,premiums,premium_sites,
     fixed,keep_bonus,proximity) = data
    # Per-tile properties are the badge flag, merit tower size, bonus, gross
    # cost, reduced cost, AP, camp flag, refund flag and super-target flag.
    old=owned0.copy()
    pos=pos0.copy()
    wm=wm0.copy()
    duties=-ap0.copy()
    bank=int(settings[0])
    left=int(settings[1])
    rho,merit,step,arrival=settings[2:6]
    debit=int(settings[6])
    start_food,daily,recover,pace=settings[7:11]
    count=len(size)
    done=np.zeros(count,np.uint8)
    trace=np.zeros((count,6),np.int32)
    score=0.
    cash=0.
    emitted=0
    merit_weight=settings[13]
    earned=0.
    claimed=0
    reserved=np.zeros(len(pos),np.int32)
    if settings[16]:
        for k in range(count):
            if keep_bonus[k]:
                reserved[fixed[k]]+=1
    while left and emitted<count:
        j=-1
        for k in order:
            if done[k]:
                continue
            if keep_bonus[k] and not wm[fixed[k]]:
                continue
            for end in (chain[k,0],chain[k,size[k]-1]):
                if pads[end]>=0 and old[pads[end]]:
                    j=k
                    break
                for h in range(nums[end]):
                    if old[adj[end,h]]:
                        j=k
                        break
                if j>=0:
                    break
            if j>=0:
                break
        if j<0:
            return 1e8,trace,0
        t=fixed[j] if fixed[j]>=0 else actors[j]
        if settings[16] and fixed[j]<0 and wm[t] and wm[t]<=reserved[t]+size[j]+2:
            best_paver=1e9
            for h in range(len(pos)):
                if wm[h]:
                    continue
                reach=min(proximity[pos[h],chain[j,0]],proximity[pos[h],chain[j,size[j]-1]])
                price=reach+.035*max(0.,duties[h])
                if price<best_paver:
                    best_paver=price
                    t=h
        dist=np.full(len(old),1e9)
        road=np.zeros(len(old))
        hops=np.zeros(len(old),np.int32)
        src=pos[t]
        dist[src]=0.
        heap=[(0.,src)]
        while heap:
            d,u=heappop(heap)
            if d!=dist[u]:
                continue
            for h in range(nums[u]):
                v=adj[u,h]
                nd=d+step
                if old[v] and nd<dist[v]:
                    dist[v]=nd
                    road[v]=road[u]+step
                    hops[v]=hops[u]
                    heappush(heap,(nd,v))
            p=pads[u]
            if p>=0 and old[p]:
                nd=d+.025+(merit/rho if debit and wm[t]>hops[u] else 0.)
                if nd<dist[p]:
                    dist[p]=nd
                    road[p]=road[u]
                    hops[p]=hops[u]+debit
                    heappush(heap,(nd,p))
        best=1e9
        direction=method=-1
        paid=0.
        burns=0
        for flip in range(1+int(size[j]>1)):
            u=chain[j,0 if not flip else size[j]-1]
            gate=-1
            for h in range(nums[u]):
                v=adj[u,h]
                if old[v] and (gate<0 or dist[v]<dist[gate]):
                    gate=v
            pref=0. if flip==preferred[j] else 2.1*step
            if gate>=0:
                price=dist[gate]+pref
                if price<best:
                    best,direction,method,paid,burns=price,flip,0,road[gate],hops[gate]
                if bank and flights[j] and pref-arrival<best:
                    best,direction,method,paid,burns=pref-arrival,flip,1,0.,0
            p=pads[u]
            if p>=0 and old[p]:
                price=dist[p]+pref+(merit/rho if wm[t] and debit else 0.)-arrival
                if price<best:
                    best,direction,method,paid,burns=price,flip,2,road[p],hops[p]+debit
        if method<0:
            return 1e8,trace,0
        trace[emitted]=np.array((j,t,direction,method,int(paid),burns))
        emitted+=1
        if keep_bonus[j]:
            if wm[t]<=burns:
                return 1e8,trace,0
            reserved[t]-=1
        done[j]=1
        if merit_weight:
            score+=paid
        else:
            score+=paid+min(wm[t],burns)*merit/rho
        cash+=paid
        wm[t]=max(0,wm[t]-burns)
        if method==1:
            bank-=1
            score-=arrival
            cash-=arrival
        for i in range(size[j]):
            u=chain[j,size[j]-1-i if direction else i]
            old[u]=1
            pos[t]=u
            left-=int(properties[u,0])
            if method!=2:
                score+=properties[u,4]
                cash+=properties[u,3]
                duties[t]+=int(properties[u,5])-int(properties[u,6])
                if wm[t]:
                    earned+=properties[u,2]
                    if not merit_weight:
                        score+=max(0.,merit-properties[u,2])/rho
                    wm[t]-=1
                elif not merit_weight and properties[u,8]:
                    score+=max(0.,properties[u,2]-merit)/rho
                if not merit_weight and properties[u,1] and wm[t]:
                    score+=wm[t]*merit/rho
                wm[t]+=int(properties[u,1])
                claimed+=int(properties[u,1])
                bank=min(int(settings[12]),bank+int(properties[u,7]))
            if left==0:
                break
    elapsed=max(0.,np.max(duties)/recover,(cash-start_food)/daily)
    if merit_weight:
        capacity=int(settings[14])-claimed+np.sum(wm)
        ceiling=earned+capacity*merit
        for j in range(len(premiums)):
            if capacity<=0:
                break
            site=premium_sites[j]
            if site<0 or not old[site]:
                ceiling+=premiums[j]
                capacity-=1
        score+=merit_weight*(settings[15]-ceiling)/rho
    score+=pace*elapsed-settings[11]*bank
    # Retain a carrier close to a follow-on super and pavers close to a camp.
    for t in range(len(pos)):
        score+=iw[pos[t],int(wm[t]>0)]
    return score,trace,emitted


@njit(cache=False)
def _anneal(data, iterations, seed, starting):
    np.random.seed(seed)
    n=len(data[3])
    perm,actors,orient,flight=(starting[0].copy(),starting[1].copy(),starting[2].copy(),starting[3].copy())
    cost,_,_=_evaluate(perm,actors,orient,flight,data)
    best=cost
    saved=(perm.copy(),actors.copy(),orient.copy(),flight.copy())
    for i in range(iterations):
        p,a,d,f=perm.copy(),actors.copy(),orient.copy(),flight.copy()
        x,y=np.random.randint(n),np.random.randint(n)
        move=np.random.randint(14)
        if move<3:
            p[x],p[y]=p[y],p[x]
        elif move==3:
            l,h=min(x,y),max(x,y)
            p[l:h+1]=p[l:h+1][::-1].copy()
        elif move<7:
            a[x]=np.random.randint(3)
        elif move==7:
            a[x],a[y]=a[y],a[x]
        elif move==8:
            d[x]=1-d[x]
        elif move<11:
            if np.random.random()<.65:
                f[:]=0
            f[x]=1-f[x]
        elif move==11:
            item=p[x]
            if x<y:
                p[x:y]=p[x+1:y+1].copy()
            else:
                p[y+1:x+1]=p[y:x].copy()
            p[y]=item
        elif move==12:
            who=a[p[x]]
            other=np.random.randint(3)
            for h in range(min(x,y),max(x,y)+1):
                if a[p[h]]==who:
                    a[p[h]]=other
        else:
            # Transfer a whole local branch, including any future merit
            # activation at its end, between two crews.
            top=min(n,x+np.random.randint(2,6))
            other=np.random.randint(3)
            for h in range(x,top):
                a[p[h]]=other
        value,_,_=_evaluate(p,a,d,f,data)
        temp=max(2.,(1-i/iterations)**2*85.)
        if value<=cost or np.random.random()<np.exp(min(0.,(cost-value)/temp)):
            perm,actors,orient,flight=p,a,d,f
            cost=value
            if cost<best:
                best=cost
                saved=(p.copy(),a.copy(),d.copy(),f.copy())
    _,trace,used=_evaluate(*saved,data)
    return best,trace[:used]


def chain_search(source, meta, *, starts=8, iterations=2400, length=7, refunds=True, base=None, merit_weight=0.,
                 contracts=0):
    mm=source.mm
    if base is None:
        cut=max(i for i,s in enumerate(source.lines) if s.startswith("BUY_LEVEL "))
        base=replay_prefix(source,source.lines[:cut+1])
    territory=set(source.s.occupied_tiles)|base.s.occupied_tiles
    if refunds:
        # A nearby refill can replace a long badge transfer before the last
        # badge. Leaving its branch untouched is a decision in the search.
        g=mm.G.copy()
        g.add_edges_from(mm.portal_pairs)
        dist,paths=nx.multi_source_dijkstra(g,territory,weight=None)
        for u in set(mm.scroll_bosses)|dict(mm.wm_towers).keys():
            if u in dist and dist[u]<=5:
                territory.update(paths[u])
    seqs=_chains(mm,territory,base.s.occupied_tiles,length)
    # Refunds and optional towers must have their own frontier action.
    special=set(mm.wm_super_targets)|dict(mm.wm_towers).keys()|mm.portals.keys()
    chains=[]
    for seq in seqs:
        part=[]
        for v in seq:
            if v in special:
                if part:
                    chains.append(part)
                    part=[]
                chains.append([v])
            else:
                part.append(v)
        if part:
            chains.append(part)
    if not chains:
        return []
    ids=sorted(territory)
    ix={u:i for i,u in enumerate(ids)}
    n=len(ids)
    adj=np.full((n,max(len(mm.G[u]) for u in ids)),-1,np.int64)
    nums=np.zeros(n,np.int64)
    pads=np.full(n,-1,np.int64)
    props=np.zeros((n,9))
    iw=np.zeros((n,2))
    old=np.array([u in base.s.occupied_tiles for u in ids],np.uint8)
    towers=dict(mm.wm_towers)
    camps=set(mm.camps)
    rho=mm.marginal_ev_cutoff
    distances={u:mm.bfs_dist(u,use_tp=True) for u in set(mm.wm_super_targets)|camps}
    for i,u in enumerate(ids):
        nb=[ix[v] for v in mm.G[u] if v in ix]
        nums[i]=len(nb)
        adj[i,:len(nb)]=nb
        pads[i]=ix.get(mm.portals.get(u),-1)
        charge=mm.post_cost[u]+mm.pre_tax[u]
        deficit=max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)
        if u in camps:
            charge-=base.eng.camp_food(base.s.day)
            deficit=-45.
        props[i]=[u in mm.badge_set,towers.get(u,0),mm.wm_bonus[u],charge,
                  mm.pre_tax[u]+deficit,mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0,
                  u in camps,u in mm.scroll_bosses,u in mm.wm_super_targets]
        for mode,points in enumerate((camps-territory,set(mm.wm_super_targets)-territory)):
            iw[i,mode]=2.*min((distances[v].get(u,n) for v in points),default=0)
    array=np.zeros((len(chains),max(map(len,chains))),np.int64)
    for i,seq in enumerate(chains):
        array[i,:len(seq)]=[ix[u] for u in seq]
    ts=base.s.teams
    future=sum(k for u,k in towers.items() if u not in base.s.occupied_tiles)
    capacity=future+sum(base.team_wm_remaining(t.team_id) for t in ts)
    targets=sorted((u for u in mm.G if u not in base.s.occupied_tiles and mm.wm_bonus[u]>mm.max_normal_wm),
                   key=lambda u:(-mm.wm_bonus[u],u))
    premiums=np.array([mm.wm_bonus[u]-mm.max_normal_wm for u in targets],np.float64)
    premium_sites=np.array([ix.get(u,-1) for u in targets],np.int64)
    ceiling=capacity*mm.max_normal_wm+sum(premiums[:capacity])
    settings=np.array([base.s.teleport_scrolls,len(mm.badge_set-base.s.occupied_tiles),rho,
                       mm.max_normal_wm,base.eng._move_occupied,base.eng._move_unoccupied,
                       bool(base.eng.policy.fixed_teleport.strategic_buff_counts_consumed),base.s.food,
                       mm.d.level_row(base.s.level)["daily_food"],mm.d.season["daily_action_recovery"],
                       38.,100.,mm.d.movement_rules["teleport_scroll"]["max_per_season"],merit_weight,future,ceiling,contracts])
    fixed=np.full(len(chains),-1,np.int64)
    keep_bonus=np.zeros(len(chains),np.uint8)
    proximity=np.zeros((n,n),np.int32)
    if contracts:
        for u in ids:
            distance=mm.bfs_dist(u,use_tp=True)
            proximity[ix[u]]=[distance.get(v,len(mm.G)) for v in ids]
    data=(adj,pads,array,np.array(list(map(len,chains))),old,np.array([ix[t.tile_id] for t in ts]),
          np.array([base.team_wm_remaining(t.team_id) for t in ts]),
          np.array([base.team_ap_avail(t.team_id) for t in ts]),nums,iw,props,settings,premiums,premium_sites,
          fixed,keep_bonus,proximity)
    first={}
    flown=set()
    for line_no,line in enumerate(source.lines):
        p=line.split()
        if not p:
            continue
        if p[0]=="SCROLL_TELEPORT":
            flown.add(int(p[2]))
        if p[0] in ("OCCUPY","TRAIN","TRADE","TELEPORT"):
            first.setdefault(int(p[2]),(line_no,int(p[1][1:])))
    late=len(source.lines)+1
    order=np.array(sorted(range(len(chains)),key=lambda j:min(first.get(u,(late,0))[0] for u in chains[j])))
    crew_ids=[t.team_id for t in ts]
    actors=np.array([max(range(3),key=lambda t:sum(first.get(u,(late,-1))[1]==crew_ids[t] for u in seq))
                     for seq in chains])
    orient=np.array([int(first.get(seq[-1],(late,0))[0]<first.get(seq[0],(late,0))[0]) for seq in chains])
    flight=np.array([int(bool(flown.intersection(seq))) for seq in chains])
    starting=(order,actors,orient,flight)
    found=[]
    for seed in range(starts):
        if contracts:
            fixed[:]=-1
            keep_bonus[:]=0
            singleton={p[0]:j for j,p in enumerate(chains) if len(p)==1}
            stations=sorted(towers.keys()&singleton.keys(),key=lambda u:(u not in source.s.occupied_tiles,
                            min(proximity[ix[t.tile_id],ix[u]] for t in ts)))[:min(2,contracts)]
            if not stations:
                continue
            crew_orders=sorted(permutations(range(len(ts)),len(stations)),
                               key=lambda order:sum(proximity[ix[ts[h].tile_id],ix[u]] for h,u in zip(order,stations)))
            crew=crew_orders[(seed//2)%min(3,len(crew_orders))]
            for u,h in zip(stations,crew):
                fixed[singleton[u]]=h
            assigned=set()
            contract=[]
            for u in sorted(set(mm.badge_bosses)&singleton.keys(),key=lambda u:-min(proximity[ix[u],ix[v]] for v in stations)):
                j=min(range(len(stations)),key=lambda i:proximity[ix[u],ix[stations[i]]]+2*(i in assigned))
                assigned.add(j)
                contract.append((u,crew[j],proximity[ix[u],ix[stations[j]]]))
            dropped=max(contract,key=lambda v:v[2]-(mm.wm_bonus[v[0]]-mm.max_normal_wm)/(rho*base.eng._move_occupied))[0] if contract and seed%3==2 else None
            for u,h,_ in contract:
                if u!=dropped:
                    fixed[singleton[u]]=h
                    keep_bonus[singleton[u]]=1
        settings[10]=(30.,80.,16.,55.)[seed%4]
        settings[11]=(35.,130.,230.)[(seed//2)%3]
        value,solution=_anneal(data,iterations,seed,starting)
        work={t.team_id:deque() for t in ts}
        for j,t,flip,mode,paid,burns in solution:
            route=chains[j][::-1] if flip else chains[j]
            for h,u in enumerate(route):
                work[ts[t].team_id].append((u,int(mode) if h==0 else 0,paid if h==0 else 0,burns if h==0 else 0))
        sim=base.clone()
        while not sim.eng.has_bagua(sim.s) and sim.s.day<=mm.s1_end+4:
            changed=False
            offers=[]
            for t in work:
                while work[t] and work[t][0][0] in sim.s.occupied_tiles:
                    work[t].popleft()
                if not work[t]:
                    continue
                u,mode,paid,burns=work[t][0]
                tm=sim.s.team(t)
                if mode==1:
                    if sim.s.teleport_scrolls and sim.s.occupied_tiles.intersection(mm.G[u]):
                        offers.append((-sim.team_ap_avail(t)*.05,t,u,mode,()))
                else:
                    gates=({mm.portals[u]} & sim.s.occupied_tiles if mode==2
                           else sim.s.occupied_tiles.intersection(mm.G[u]))
                    if not gates:
                        continue
                    price=.025+int(sim.team_has_wm(t))*int(settings[6])*mm.max_normal_wm/rho
                    labels,parent=_roads(mm,sim.s.occupied_tiles,gates,sim.eng._move_occupied,price)
                    if tm.tile_id not in labels:
                        continue
                    _,food,hops=labels[tm.tile_id]
                    extra=food-paid+price*(hops+int(mode==2)-burns)
                    p=tm.tile_id
                    visits=[]
                    while p in parent:
                        q=parent[p]
                        if mm.portals.get(p)==q:
                            visits.append(p)
                        p=q
                    offers.append((max(0.,extra)-sim.team_ap_avail(t)*.05,t,u,mode,tuple(visits)))
            for regret,t,u,mode,hops in sorted(offers):
                # A teammate may open the intended cheap gate later today.
                if regret>sim.eng._move_occupied and any(x[0]<=0 for x in offers):
                    continue
                trial=sim.clone() if hops else sim
                if not all(trial.fixed_teleport(t,p,wait_days_if_needed=False) for p in hops):
                    continue
                if mode==1:
                    ok=trial.scroll_and_resolve(t,u,wait_days_if_needed=False)
                elif mode==2:
                    ok=trial.fixed_teleport(t,mm.portals[u],wait_days_if_needed=False)
                else:
                    ok=trial.move_and_resolve(t,u,wait_days_if_needed=False)
                if ok:
                    sim=trial
                    work[t].popleft()
                    changed=True
                    break
            if not changed:
                if not any(work.values()):
                    break
                sim.end_day()
        if not sim.eng.has_bagua(sim.s):
            continue
        label=(f"_merit{merit_weight:g}" if merit_weight else "")+(f"_carriers{contracts}" if contracts else "")
        m=dict(meta,variant=f"{meta['variant']}_chain{length}_{seed}{label}",bagua_day=sim.s.day,
               modeled_otm=base.total_otm+int(sum(x[4] for x in solution)),
               pre_tax_exact=_compute_exact_prebagua_tax(mm,sim.lines),otm_at_bagua=sim.total_otm,
               wm_at_bagua=sim.wm_gained,camp_at_bagua=sim.camp_food_gained,
               scrolls_left=sim.s.teleport_scrolls,food_at_bagua=sim.s.food,
               wm_rem_at_bagua=sum(sim.team_wm_remaining(t.team_id) for t in ts),
               team_positions=[t.tile_id for t in sim.s.teams],
               team_ap=[sim.team_ap_avail(t.team_id) for t in ts],
               occ_at_bagua=len(sim.s.occupied_tiles),
               free_teams=[t.team_id for t in ts if not sim.team_has_wm(t.team_id)])
        found.append((sim,m))
    return found
