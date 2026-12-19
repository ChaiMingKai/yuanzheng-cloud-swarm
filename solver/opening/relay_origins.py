"""Choose both Day 1 crew births on branches of the computed opening graph."""
import networkx as nx

from solver.core.model import SimSession
from solver.opening.steiner_milp import _day1_unlock_amounts


def branch_origins(source, limit=3):
    mm=source.mm
    root=mm.start_tile
    avoid=set(mm.bosses)|set(mm.trainings)|dict(mm.wm_towers).keys()|dict(mm.supply_towers).keys()
    graph=mm.G.subgraph(source.s.occupied_tiles-avoid).copy()
    if root not in graph:
        return []
    graph.add_edges_from((a,b) for a,b in mm.portal_pairs if a in graph and b in graph)
    paths=nx.single_source_dijkstra_path(graph,root,weight=lambda a,b,_:.01 if mm.portals.get(a)==b else 1.)
    gates=set(mm.badges)-set(mm.badge_bosses)
    for u in set(mm.badge_bosses)|({t for t,k in mm.wm_towers}&source.s.occupied_tiles):
        valid=[v for v in mm.G[u] if v in paths]
        if valid:
            gates.add(min(valid,key=lambda v:len(paths[v])))
    tree=nx.Graph()
    for v in sorted(gates & paths.keys()):
        nx.add_path(tree,paths[v])
    if len(tree)<3:
        return []
    # The remaining open tree-walk length admits an exact partition by its
    # few terminal leaves. This prices an origin triple before macro replay.
    leaves=[u for u in tree if tree.degree(u)==1 and u!=root]
    d={u:nx.single_source_shortest_path_length(tree,u) for u in tree}
    sim0=SimSession(mm)
    ap=sim0.team_ap_avail(0)
    unlock,_=_day1_unlock_amounts(mm)
    bids=[]
    for endpoint in tree:
        path=paths[endpoint]
        costs=[0]
        for a,b in zip(path,path[1:]):
            costs.append(costs[-1]+(0 if mm.portals.get(a)==b else (mm.d.occupy_action_cost(mm.d.tiles[b]).get("value") or 0)))
        for k,u in enumerate(path):
            if costs[k]>ap or costs[-1]-costs[k]>ap:
                continue
            spawns=(u,endpoint,endpoint)
            # Award fork access only while the off-trunk directions survive.
            fork_debt=sum(max(0,tree.degree(v)-2)*min(d[v][s] for s in spawns)
                          for v in tree if v not in path or v in spawns)
            separations=sorted((min(d[l][s] for s in spawns) for l in leaves),reverse=True)
            rank=sum(separations)+.45*sum(separations[:2])+1.1*fork_debt-.55*len(path)
            rank+=.6*(2*ap-costs[-1])+.25*abs(costs[k]-(costs[-1]-costs[k]))
            bids.append((rank,path,k))
    origins=[]
    seen=set()
    for _,path,k in sorted(bids,key=lambda x:x[0]):
        sig=path[k],path[-1]
        if any(d[sig[0]][a]+d[sig[1]][b]<4 for a,b in seen):
            continue
        sim=sim0.clone()
        for t,segment in enumerate((path[:k+1],path[k:])):
            ok=True
            for a,b in zip(segment,segment[1:]):
                if mm.portals.get(a)==b:
                    ok=sim.fixed_teleport(t,a,wait_days_if_needed=False)
                else:
                    ok=sim.move_and_resolve(t,b,wait_days_if_needed=False)
                if not ok:
                    break
            if not ok:
                break
            buy=((max(0,unlock-sim.s.exp)+99)//100*100 if t==0 else mm.purchase_exp-sim.purchased)
            if buy:
                sim.buy_level(t,buy)
            if len(sim.s.teams)<=t+1:
                break
        else:
            if sim.purchased==mm.purchase_exp:
                origins.append(sim)
                seen.add(sig)
        if len(origins)>=limit:
            break
    return origins
