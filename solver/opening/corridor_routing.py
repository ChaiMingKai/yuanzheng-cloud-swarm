"""Three depot-to-gate routes on a metric closure of the blind Bagua corridor."""

import networkx as nx
import numpy as np
from numba import njit

from solver.macro.dispatch import replay_prefix
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


@njit(cache=False)
def _length(seq,dist,starts,ends,work,capacity,penalty):
    total=0.
    t=0
    pos=starts[0]
    ap=0.
    for u in seq:
        if u<0:
            total+=dist[pos,ends[t]]+max(0.,ap-capacity[t])*penalty
            t+=1
            pos=starts[t]
            ap=0.
        else:
            total+=dist[pos,u]
            pos=u
            ap+=work[u]
    return total+dist[pos,ends[t]]+max(0.,ap-capacity[t])*penalty


@njit(cache=False)
def _route_order(initial,dist,starts,ends,work,capacity,seed,iterations):
    np.random.seed(seed)
    seq=initial.copy()
    n=len(seq)
    best=seq.copy()
    penalty=18.+8.*(seed%3)
    value=_length(seq,dist,starts,ends,work,capacity,penalty)
    best_value=value
    period=max(5000,iterations//4)
    for it in range(iterations):
        if it%period==0:
            seq=best.copy()
            value=best_value
        trial=seq.copy()
        a,b=sorted((np.random.randint(n),np.random.randint(n)))
        mode=np.random.randint(6)
        if mode<2:
            trial[a:b+1]=seq[a:b+1][::-1]
        elif mode==2:
            trial[a],trial[b]=seq[b],seq[a]
        else:
            m=min(n-b,np.random.randint(1,9))
            if np.random.random()<.5:
                seg=seq[b:b+m].copy()
                trial[a+m:b+m]=seq[a:b]
                trial[a:a+m]=seg
            else:
                m=min(m,b-a+1)
                seg=seq[a:a+m].copy()
                trial[a:b+1-m]=seq[a+m:b+1]
                trial[b+1-m:b+1]=seg
        cost=_length(trial,dist,starts,ends,work,capacity,penalty)
        temp=.6+max(0.,1-(it%period)/period)**2*(27. if it<period else 18.)
        if cost<=value or np.random.random()<np.exp(min(0.,(value-cost)/temp)):
            seq=trial
            value=cost
            if value<best_value:
                best_value=value
                best=trial.copy()
    return best,best_value


def route_corridor(source,meta,*,origin=None,starts=5,iterations=80000):
    mm=source.mm
    captured=[]
    for i,line in enumerate(source.lines):
        p=line.split()
        if p and p[0] in ("OCCUPY","TELEPORT","TRAIN","TRADE"):
            captured.append((i,int(p[1][1:]),int(p[2]),p[0]))
    special=set(dict(mm.wm_towers))|set(mm.badge_bosses)
    # Freeze the terminal merit itinerary. The preceding geographic routes
    # may approach their three exit gates from any direction.
    last=next((i for i,t,u,k in reversed(captured) if u not in special),None)
    if last is None or not any(i>last for i,_,_,_ in captured):
        return []
    original=replay_prefix(source,source.lines[:last+1])
    if any(original.team_has_wm(t.team_id) for t in original.s.teams):
        return []
    if origin is None:
        buy=max(i for i,line in enumerate(source.lines) if line.startswith("BUY_LEVEL "))
        origin=replay_prefix(source,source.lines[:buy+1])
    if len(origin.s.teams)!=3:
        return []
    base=origin.s.occupied_tiles
    core=original.s.occupied_tiles | base
    mandatory=original.s.occupied_tiles-base
    if not mandatory:
        return []
    forbidden=(set(mm.wm_super_targets)|dict(mm.wm_towers).keys()|dict(mm.supply_towers).keys()
               |set(mm.badges)) - core
    graph=mm.G.subgraph(core|{v for u in core for v in mm.G[u] if v not in forbidden and
                              len(core.intersection(mm.G[v]))>=2}).copy()
    graph.add_edges_from((a,b) for a,b in mm.portal_pairs if a in graph and b in graph)
    ids=sorted(graph)
    ix={u:i for i,u in enumerate(ids)}
    step=source.eng._move_occupied
    optional={v:max(0,mm.post_cost[v]-mm.base_exp[v]/mm.marginal_ev_cutoff)+mm.pre_tax[v]
              for v in graph if v not in core}
    def edge(a,b,_):
        if mm.portals.get(a)==b:
            return .02
        return step+optional.get(b,0.)
    metric=np.zeros((len(ids)+1,len(ids)+1))
    road={}
    for i,v in enumerate(ids):
        dist,paths=nx.single_source_dijkstra(graph,v,weight=edge)
        if len(dist)!=len(ids):
            return []
        metric[i,:len(ids)]=[dist[u] for u in ids]
        road[v]=paths
    actors=[t.team_id for t in origin.s.teams]
    start=np.array([ix[t.tile_id] for t in origin.s.teams])
    end=np.array([ix[t.tile_id] for t in original.s.teams])
    ap=np.array([max(0,(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)-int(u in mm.camps))
                 for u in ids])
    left=set(mandatory)
    by_team={t:[] for t in actors}
    for i,t,u,k in captured:
        if i<=last and u in left:
            by_team[t].append(ix[u])
            left.remove(u)
    if left:
        return []
    arr=np.array(by_team[actors[0]]+[-1]+by_team[actors[1]]+[-1]+by_team[actors[2]],dtype=np.int64)
    all_flights={int(p.split()[2]) for p in source.lines[last+1:] if p.startswith("SCROLL_TELEPORT ")}
    tail=[(t,u,k) for i,t,u,k in captured if i>last and u not in original.s.occupied_tiles]
    recipients={t for t,u,_ in tail if u in dict(mm.wm_towers)}
    result=[]
    seen=set()
    for seed in range(starts):
        exits=end.copy()
        if seed%4:
            for i,t in enumerate(actors):
                if t not in recipients:
                    exits[i]=len(ids)
        deadline=max(origin.s.day,min(original.s.day,mm.s1_end)-(seed%3))
        capacity=np.array([origin.team_ap_avail(t)+(deadline-origin.s.day)*mm.d.season["daily_action_recovery"]
                           for t in actors])
        seq,_=_route_order(arr,metric,start,exits,ap,capacity,seed,iterations)
        s=origin.clone()
        team=0
        walks={t:[s.s.team(t).tile_id] for t in actors}
        for j in [*seq,-1]:
            t=actors[team]
            dest=j if j>=0 else exits[team]
            if dest!=len(ids):
                walks[t].extend(road[walks[t][-1]][ids[dest]][1:])
            team+=int(j<0)
        cursor={t:1 for t in actors}
        while s.s.day<=mm.s1_end+3 and any(cursor[t]<len(walks[t]) for t in actors):
            changed=False
            for t in sorted(actors,key=lambda a:-s.team_ap_avail(a)):
                p=walks[t]
                while cursor[t]<len(p):
                    a,b=p[cursor[t]-1:cursor[t]+1]
                    if mm.portals.get(a)==b:
                        if not s.fixed_teleport(t,a,wait_days_if_needed=False):
                            break
                    elif b not in s.s.occupied_tiles:
                        if not s.move_and_resolve(t,b,wait_days_if_needed=False):
                            break
                    cursor[t]+=1
                    changed=True
                    if b==s.s.team(t).tile_id:
                        break
            if not changed:
                s.end_day()
        if not mandatory<=s.s.occupied_tiles:
            continue
        # Ending on an already owned tile can be deferred until the next
        # real capture. This also saves a needless return to an empty gate.
        for t,u,k in tail:
            if u in s.s.occupied_tiles:
                continue
            if u in all_flights:
                ok=s.scroll_and_resolve(t,u)
            elif k=="TELEPORT":
                ok=s.fixed_teleport(t,mm.portals[u])
            else:
                ok=s.execute_occ_portal_capture(t,u,wait_days_if_needed=True)
            if not ok:
                break
        if not s.eng.has_bagua(s.s) or s.s.day>mm.s1_end+3:
            continue
        sig=(s.s.day,s.total_otm,s.wm_gained,s.s.teleport_scrolls,tuple(t.tile_id for t in s.s.teams))
        if sig in seen:
            continue
        seen.add(sig)
        m=dict(meta,variant=f"{meta['variant']}_routing{seed}",bagua_day=s.s.day,
               otm_at_bagua=s.total_otm,wm_at_bagua=s.wm_gained,pre_tax_exact=_compute_exact_prebagua_tax(mm,s.lines),
               food_at_bagua=s.s.food,camp_at_bagua=s.camp_food_gained,scrolls_left=s.s.teleport_scrolls,
               wm_rem_at_bagua=sum(s.team_wm_remaining(t) for t in actors),
               team_positions=[t.tile_id for t in s.s.teams],team_ap=[s.team_ap_avail(t) for t in actors],
               free_teams=[t for t in actors if not s.team_has_wm(t)],occ_at_bagua=len(s.s.occupied_tiles))
        result.append((s,m))
    return result
