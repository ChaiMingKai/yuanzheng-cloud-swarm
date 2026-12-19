"""Leave sweep gates open and absorb residual islands on actual macro itineraries."""
from collections import deque
from itertools import permutations
from math import inf

import networkx as nx

from solver.macro.calendar import Job, _itineraries
from solver.macro.rethread import _landmarks
from solver.macro.wings import high_tiles


def _distance(graph,owned,a,b):
    if a==b:
        return 0
    if b in graph[a]:
        return 1
    seen={a}
    queue=deque([(a,0)])
    while queue:
        u,depth=queue.popleft()
        for v in graph[u]:
            if v==b:
                return depth+1
            if v in owned and v not in seen:
                seen.add(v)
                queue.append((v,depth+1))
    return inf


def _trace(base,plan):
    """Exact occupied-step count for a fixed order of physical captures and hops."""
    mm=base.mm
    owned=set(base.s.occupied_tiles)
    pos={t.team_id:t.tile_id for t in base.s.teams}
    total=0
    for t,k in plan:
        u=k.tile
        if k.first!=(u not in owned):
            return inf
        if k.kind=='portal':
            entry=mm.portals[u]
            if entry not in owned:
                return inf
            dist=_distance(mm.G,owned,pos[t],entry)
        elif k.kind=='flight':
            if not owned.intersection(mm.G[u]):
                return inf
            dist=0
        else:
            dist=_distance(mm.G,owned,pos[t],u)-1
        if dist==inf:
            return inf
        total+=dist
        pos[t]=u
        owned.add(u)
    return total


def _pocket_orders(mm,group):
    nodes=sorted(group)
    if len(nodes)>10:
        graph=mm.G.subgraph(group)
        orders=set()
        for first in nodes:
            # Different physical entries produce different last leaves. One
            # path through a spanning tree stays open and side arms can retrace.
            distance=nx.single_source_shortest_path_length(graph,first)
            end=max(nodes,key=lambda u:(distance[u],u))
            trunk=nx.shortest_path(graph,first,end)
            for reverse in (False,True):
                reserved=set(trunk)
                seq=[]
                for u in trunk:
                    seq.append(u)
                    todo=sorted(graph[u],reverse=reverse)
                    while todo:
                        v=todo.pop()
                        if v in reserved:
                            continue
                        reserved.add(v)
                        seq.append(v)
                        todo.extend(sorted(graph[v],reverse=reverse))
                if len(seq)==len(nodes):
                    orders.add(tuple(seq))
        return sorted(orders)
    if len(nodes)<=5:
        fast=[p for p in permutations(nodes) if all(v in mm.G[u] for u,v in zip(p,p[1:]))]
        if fast:
            return fast
    index={u:i for i,u in enumerate(nodes)}
    adj=[[index[v] for v in mm.G[u] if v in index] for u in nodes]
    full=(1<<len(nodes))-1
    routes=set()
    for first in range(len(nodes)):
        start=first,1<<first
        parent={start:None}
        queue=deque([start])
        while queue:
            u,mask=queue.popleft()
            if mask==full:
                seq=[]
                key=u,mask
                while key is not None:
                    seq.append(nodes[key[0]])
                    key=parent[key]
                # Walking back through visited cells is priced by _trace at
                # the next capture. Only first occupations change inventory.
                routes.add(tuple(dict.fromkeys(reversed(seq))))
                continue
            for v in adj[u]:
                key=v,mask|(1<<v)
                if key not in parent:
                    parent[key]=u,mask
                    queue.append(key)
    return sorted(routes)


def shift_footprint(source,design=0):
    base,_,cut,_=_landmarks(source,False,True)
    mm=base.mm
    jobs=_itineraries(source,base,cut+1)
    plan=sorted(((t,k) for t,group in jobs.items() for k in group),key=lambda x:x[1].index)
    fresh=set(mm.G)-source.s.occupied_tiles
    high=high_tiles(mm)
    strategic=set(mm.camps)|set(mm.wm_super_targets)|dict(mm.wm_towers).keys()|dict(mm.supply_towers).keys()|mm.portals.keys()
    strategic|=set(dict(mm.swift_towers))
    landmarks=set(mm.camps)|set(mm.wm_super_targets)|dict(mm.wm_towers).keys()|dict(mm.supply_towers).keys()
    last_landmark=max((k.index for _,k in plan if k.first and k.tile in landmarks),default=cut)
    protected=set()
    for t,group in jobs.items():
        wm=base.team_wm_remaining(t)
        sup=base.s.team(t).buff_remaining('兵粮')
        for k in group:
            if wm or sup:
                protected.add(k.index)
            debit=int(k.kind!='portal' or bool(base.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
            wm=max(0,wm-debit)+dict(mm.wm_towers).get(k.tile,0)*k.first
            sup=max(0,sup-debit)+dict(mm.supply_towers).get(k.tile,0)*k.first
    def groups():
        return list(nx.connected_components(mm.G.subgraph(fresh)))
    original=len(groups())
    step=base.eng._bagua_move_occ
    current=_trace(base,plan)
    initial_steps=current
    reserved=set()
    rejected=set()
    while True:
        parts=groups()
        owner={u:i for i,part in enumerate(parts) for u in part}
        offers=[]
        contacts={}
        for i,(t,k) in enumerate(plan):
            u=k.tile
            if k.kind!='walk' or u in strategic or k.index in protected or k.index<0:
                continue
            touches={owner[v] for v in mm.G[u] if v in owner}
            if touches:
                contacts[u]=i,touches
            if len(touches)>1 and (u,) not in rejected:
                score=12*(len(touches)-1)+sum(8/(1+len(parts[j])) for j in touches)+max(0,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff)
                offers.append((-score,(i,),(u,)))
        if 2<=design<=6:
            for u,(i,touches) in contacts.items():
                for v in mm.G[u]:
                    if v<=u or v not in contacts or (u,v) in rejected:
                        continue
                    other,near=contacts[v]
                    ends=near|touches
                    if len(ends)>1 and near!=touches:
                        score=6*(len(ends)-1)+sum(5/(1+len(parts[j])) for j in ends)
                        offers.append((-score,tuple(sorted((i,other))),(u,v)))
        if not offers:
            break
        for _,indices,tiles in sorted(offers):
            trial=[entry for j,entry in enumerate(plan) if j not in indices]
            cost=_trace(base,trial)
            alternative=None
            limit=current+(2,5,8)[design%3]
            if cost>limit and 2<=design<=6:
                # Keep the corridor cells available to the future sweep by
                # building the parallel approach through a different boundary cell.
                for i in indices:
                    t,k=plan[i]
                    for v in sorted(set(mm.G[k.tile])&fresh-reserved):
                        if v in strategic:
                            continue
                        replacement=(t,Job(-1,v,'walk',True,True,0,k.day))
                        route=[replacement if j==i else entry for j,entry in enumerate(plan) if j==i or j not in indices]
                        d=_trace(base,route)
                        if d>=cost or d>limit:
                            continue
                        modified=(fresh|set(tiles))-{v}
                        if nx.number_connected_components(mm.G.subgraph(modified))<len(parts):
                            alternative=v
                            cost,trial=d,route
            if cost>limit:
                rejected.add(tiles)
                continue
            if alternative is not None:
                fresh.remove(alternative)
            reserved.update(tiles)
            fresh.update(tiles)
            plan=trial
            current=cost
            break
        else:
            break
    max_size=4+design%2 if design<2 else 8+design%3 if design<4 else (6 if design==6 else (5 if design==7 else 16+design))
    small=sorted((g for g in groups() if len(g)<=max_size and not reserved.intersection(g)),
                 key=lambda g:(-len(high & g)/len(g),len(g),min(g)))
    captured=0
    for group in small:
        loss=sum(max(0.,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff) for u in group)
        if loss>35+20*(0 if design==7 else design) and not high.intersection(group):
            continue
        paths=_pocket_orders(mm,group)
        if not paths:
            continue
        pos={tm.team_id:tm.tile_id for tm in base.s.teams}
        dist={u:mm.bfs_dist(u,use_tp=False) for u in group}
        offers=[]
        for i,(t,k) in enumerate(plan):
            if k.kind=='walk' and k.index not in protected and 0<=k.index<=last_landmark:
                if design in (6,7) and k.day<=mm.s1_end:
                    pos[t]=k.tile
                    continue
                for path in paths:
                    a=dist[path[0]].get(pos[t],999)
                    b=dist[path[-1]].get(k.tile,999)
                    penalty=1.5*len(group) if k.day<=mm.s1_end else 0.
                    offers.append((a+b-1-k.steps+penalty,i,t,path))
            pos[t]=k.tile
        best=None
        for _,i,t,path in sorted(offers)[:9]:
            k=plan[i][1]
            add=[(t,Job(-1,u,'walk',True,True,0,k.day)) for u in path]
            trial=plan[:i]+add+plan[i:]
            cost=_trace(base,trial)
            value=cost+int(k.day<=mm.s1_end)*len(group)*1.7
            allowance=1 if design==7 else ((1,3,6)[design%3]+(3 if design>=4 else 0))
            if cost<=current+allowance and (best is None or value<best[0]):
                best=value,cost,trial
        if best is not None:
            _,current,plan=best
            fresh.difference_update(group)
            captured+=1
    sim=base.clone()
    for t,k in plan:
        if k.kind=='flight':
            ok=sim.scroll_and_resolve(t,k.tile)
        elif k.kind=='portal':
            ok=sim.fixed_teleport(t,mm.portals[k.tile])
        else:
            ok=sim.move_and_resolve(t,k.tile)
        if not ok:
            return None
    if set(mm.G)-sim.s.occupied_tiles!=fresh:
        raise ValueError('The macro footprint differs from the replayed occupations')
    last=max((i for i,(_,k) in enumerate(plan) if k.first and k.tile in landmarks),default=-1)
    at_landmark=base.s.occupied_tiles|{k.tile for _,k in plan[:last+1] if k.first}
    return sim,dict(original_components=original,components=len(groups()),deferred_corridor_tiles=len(reserved),
                    visited_pockets=captured,modeled_movement_change=(current-initial_steps)*step,
                    last_landmark_components=nx.number_connected_components(mm.G.subgraph(set(mm.G)-at_landmark)))
