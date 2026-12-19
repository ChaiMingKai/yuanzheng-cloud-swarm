"""Choose the Day 1 relay and split the remaining Bagua branches between the crews."""
from collections import deque

import networkx as nx

from solver.core.model import SimSession
from solver.opening.steiner_milp import (
    _compute_exact_prebagua_tax,
    _day1_unlock_amounts,
    _execute_phase_b_wm_exact,
    _optimize_leaf_partition,
)


def _forest(source):
    mm=source.mm
    lake=set(source.s.occupied_tiles)
    towers=set(dict(mm.wm_towers)) & lake
    if len(towers)!=1:
        return None
    special=set(mm.badge_bosses)|towers
    allowed=lake-special
    g=mm.G.subgraph(allowed).copy()
    pads={(u,v) for u,v in mm.portals.items() if u in allowed and v in allowed}
    g.add_edges_from(pads)
    root=mm.start_tile
    dist=nx.single_source_shortest_path_length(g,root)
    if not (set(mm.badges)-special)<=dist.keys():
        return None
    anchor={}
    for u in special:
        gate=min((v for v in mm.G[u] if v in dist),key=lambda v:(dist[v],v),default=None)
        if gate is None:
            return None
        anchor[u]=gate
    # Favor free portal hops over an equally long chain of paid hex steps.
    path=nx.single_source_dijkstra_path(g,root,weight=lambda a,b,d:.05 if (a,b) in pads else 1.)
    terminals=(set(mm.badges)-special)|set(anchor.values())|(set(mm.camps)&lake)
    tree=nx.DiGraph()
    for u in sorted(terminals & dist.keys()):
        nx.add_path(tree,path[u])
    parent={v:u for u,v in tree.edges()}
    parent[root]=None
    children={u:list(tree.successors(u)) for u in tree}
    return tree,parent,children,pads,anchor,towers,terminals


def _spawn_at_branches(mm,tree,pads,design):
    root=mm.start_tile
    initial=SimSession(mm)
    amount,_=_day1_unlock_amounts(mm)
    targets=[u for u in tree if not tree.out_degree(u)]
    roads=tree.to_undirected()
    paths={u:nx.shortest_path(roads,root,u)[1:] for u in targets}
    roots={}
    for target,p in paths.items():
        for offset in (0,2,4):
            sim=initial.clone()
            k=0
            for t in range(3):
                capacity=sim.team_ap_avail(t)
                use=max(0,capacity-(offset if t==design%2 else 0))
                while k<len(p):
                    u=p[k]
                    prev=sim.s.team(t).tile_id
                    if (prev,u) in pads:
                        if not sim.fixed_teleport(t,prev,wait_days_if_needed=False):
                            break
                    else:
                        cost=mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0
                        if cost>use:
                            break
                        if not sim.move_and_resolve(t,u,wait_days_if_needed=False):
                            break
                        use-=cost
                    k+=1
                if t<2:
                    buy=((max(0,amount-sim.s.exp)+99)//100)*100 if t==0 else mm.purchase_exp-sim.purchased
                    if buy > mm.purchase_exp - sim.purchased:
                        break
                    if buy:
                        sim.buy_level(t,buy)
                    if len(sim.s.teams)<=t+1:
                        break
            if sim.purchased!=mm.purchase_exp or len(sim.s.teams)!=3:
                continue
            # Finish unused AP on another branch of the already opened trunk.
            while True:
                offers=[]
                for t in sim.s.teams:
                    for u in tree:
                        if u in sim.s.occupied_tiles or not sim.s.occupied_tiles.intersection(mm.G[u]):
                            continue
                        ok,_,_=sim.can_afford_occ_portal_now(t.team_id,u)
                        if ok:
                            price,_=sim.occ_portal_plan(t.tile_id,u)
                            offers.append((price,-tree.out_degree(u),u,t.team_id))
                if not offers:
                    break
                _,_,u,t=min(offers)
                if not sim.execute_occ_portal_capture(t,u,wait_days_if_needed=False):
                    break
            sig=frozenset(sim.s.occupied_tiles),tuple(t.tile_id for t in sim.s.teams)
            origins=sim.s.occupied_tiles
            frontier={u for u in origins if u in tree and any(v not in origins for v in roads[u])}
            remaining=[u for u in targets if u not in origins]
            if frontier and remaining:
                # Nearest open approach plus terminal eccentricity anticipates
                # repeated walks to branches when the crews share one frontier.
                distances=[mm.bfs_dist(x.tile_id,use_tp=True) for x in sim.s.teams]
                access=sum(min(d.get(u,len(tree)) for d in distances) for u in frontier)
                depth=sum(min(d.get(u,len(tree)) for d in distances) for u in remaining)
            else:
                access=depth=0
            rank=sim.total_otm+5*access+2*depth-9*len(origins)
            if sig not in roots or rank<roots[sig][0]:
                sim.end_day()
                roots[sig]=rank,sim
    return [sim for _,sim in sorted(roots.values(),key=lambda item:item[0])]


def fork_openings(source,meta,design,limit=8):
    forest=_forest(source)
    if forest is None:
        return []
    tree,parent,children,pads,anchor,towers,terminals=forest
    mm=source.mm
    chosen=next(iter(towers))
    bosses=set(mm.badge_bosses)
    done={}
    for base in _spawn_at_branches(mm,tree,pads,design)[:limit]:
        for time_price in (16.,64.,175.):
            routes,_=_optimize_leaf_partition(mm,base,set(tree),parent,children,pads,(0,1,2),
                                               {chosen:anchor[chosen]},time_price)
            s=base.clone()
            jobs={t:deque(p) for t,p in routes.items()}
            while s.s.day<=min(mm.s1_end+3,18):
                old=s.s.occupied_tiles
                if (set(mm.badges)-bosses)<=old and all(old.intersection(mm.G[u]) for u in bosses|towers):
                    break
                offers=[]
                for t in sorted(jobs,reverse=True):
                    q=jobs[t]
                    while q and q[0] in old:
                        q.popleft()
                    if not q:
                        continue
                    u=q[0]
                    entrance=mm.portals.get(u)
                    if entrance in old:
                        offers.append((0,t,u,entrance))
                    elif old.intersection(mm.G[u]):
                        possible,_,_=s.can_afford_occ_portal_now(t,u)
                        if possible:
                            cost,_=s.occ_portal_plan(s.s.team(t).tile_id,u)
                            offers.append((cost-.01*len(q),t,u,None))
                change=False
                for _,t,u,pad in sorted(offers):
                    if pad is None:
                        ok=s.execute_occ_portal_capture(t,u,wait_days_if_needed=False)
                    else:
                        ok=s.fixed_teleport(t,pad,wait_days_if_needed=False)
                    if ok and u in s.s.occupied_tiles:
                        change=True
                        break
                if not change:
                    if not any(jobs.values()):
                        break
                    s.end_day()
            if not (set(mm.badges)-bosses)<=s.s.occupied_tiles:
                continue
            for tid in range(3):
                for scroll in (True,False):
                    trial=s.clone()
                    if not _execute_phase_b_wm_exact(mm,trial,[(tid,chosen)],bosses,allow_scroll=scroll,max_day=s.s.day+5):
                        continue
                    if not trial.eng.has_bagua(trial.s):
                        continue
                    key=(tuple(t.tile_id for t in trial.s.teams),tid,trial.s.teleport_scrolls,
                         frozenset(trial.s.occupied_tiles))
                    price=trial.total_otm+16*trial.s.day
                    if key not in done or price<done[key][0]:
                        done[key]=price,trial
    result=[]
    for j,(_,s) in enumerate(sorted(done.values(),key=lambda x:x[0])[:limit]):
        info=dict(meta,variant=f"{meta['variant']}_fork{design}_{j}",bagua_day=s.bagua_day,
                  pre_tax_exact=_compute_exact_prebagua_tax(mm,s.lines),camp_at_bagua=s.camp_food_gained,
                  wm_at_bagua=s.wm_gained,otm_at_bagua=s.total_otm,occ_at_bagua=len(s.s.occupied_tiles),
                  food_at_bagua=s.s.food,scrolls_left=s.s.teleport_scrolls,team_positions=[t.tile_id for t in s.s.teams])
        result.append((s,info))
    return result
