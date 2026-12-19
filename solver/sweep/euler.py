"""Prize- and food-constrained Euler tour relaxation and connected tour extraction.

An undirected edge has multiplicity 0, 1, or 2. At each vertex, half its
degree counts the number of visits. A fresh vertex earns its reward once.
Further visits and every visit to old territory are priced at the owned-step
rate. The sealed simulator validates the open three-team schedule extracted
from this closed spatial model.
"""
from __future__ import annotations

from collections import Counter
from itertools import permutations
from time import monotonic
import warnings

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def _distances(mm, nodes, ix, toll):
    rows,cols,weights=[],[],[]
    for i,u in enumerate(nodes):
        for v in mm.G[u]:
            rows.append(i)
            cols.append(ix[v])
            weights.append(toll[ix[v]])
        if u in mm.portals:
            rows.append(i)
            cols.append(ix[mm.portals[u]])
            weights.append(.02)
    a=coo_matrix((weights,(rows,cols)),shape=(len(nodes),len(nodes))).tocsr()
    return dijkstra(a,directed=True,return_predecessors=True)


def _patch(net,graph):
    swaps=0
    while True:
        cc=list(nx.connected_components(net))
        owner={v:i for i,g in enumerate(cc) for v in g}
        if len(cc)<=1:
            return swaps
        joined=False
        for a,b in list(net.edges()):
            for c in graph[a]:
                if c not in owner or owner[c]==owner[a]:
                    continue
                d=next((d for d in net[c] if graph.has_edge(b,d)),None)
                if d is not None:
                    net.remove_edge(a,b)
                    net.remove_edge(c,d)
                    net.add_edge(a,c)
                    net.add_edge(b,d)
                    joined=True
                    swaps+=1
                    break
            if joined:
                break
        if not joined:
            return swaps


def _connect(net,mm,nodes,ix,fee):
    """Splice two Euler circuits by replacing a pair of edges with metric paths."""
    dist,pred=_distances(mm,nodes,ix,fee)
    access=np.maximum(0.,dist-fee[None,:])
    bridges=0
    while True:
        parts=list(nx.connected_components(net))
        if len(parts)<=1:
            return bridges
        owners={u:i for i,p in enumerate(parts) for u in p}
        edges=list(net.edges())
        a=np.array([ix[u] for u,_ in edges])
        b=np.array([ix[v] for _,v in edges])
        part=np.array([owners[u] for u,_ in edges])
        fwd=access[np.ix_(a,a)]+access[np.ix_(b,b)]
        rev=access[np.ix_(a,b)]+access[np.ix_(b,a)]
        value=np.minimum(fwd,rev)
        value[part[:,None]==part[None,:]]=np.inf
        i,j=np.unravel_index(value.argmin(),value.shape)
        net.remove_edge(*edges[i])
        net.remove_edge(*edges[j])
        paired=((a[i],a[j]),(b[i],b[j])) if fwd[i,j]<=rev[i,j] else ((a[i],b[j]),(b[i],a[j]))
        for src,dst in paired:
            while dst!=src:
                p=int(pred[src,dst])
                if p<0:
                    raise ValueError("No physical connection between Euler components")
                net.add_edge(nodes[p],nodes[dst])
                dst=p
                bridges+=1


def _split(sim,cycle,nodes,ix,seed):
    """Optimize three open subarcs of a fixed Euler circuit with exact AP caps."""
    mm=sim.mm
    cycle=np.array([ix[u] for u in cycle],dtype=np.int32)
    size=len(cycle)
    owned=sim.s.occupied_tiles
    members=set(cycle)
    walk=sim.eng._bagua_move_occ
    toll=np.array([walk if u in owned or i in members else
                   12.+max(0.,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff)
                   for i,u in enumerate(nodes)])
    dist,pred=_distances(mm,nodes,ix,toll)
    teams=sim.s.teams
    origins=[ix[t.tile_id] for t in teams]
    cost=np.maximum(0,dist[np.ix_(origins,cycle)]-toll[cycle])
    # Each rotation can orient a segment in either direction. Repeated visits
    # need no AP. Splitting the AP of a vertex across its occurrences is used
    # for ranking, while the final simulator charges the actual first visit.
    freq=Counter(cycle)
    ap=np.array([0 if nodes[i] in owned else
                 int(mm.d.occupy_action_cost(mm.d.tiles[nodes[i]]).get("value") or 0)/freq[i] for i in cycle])
    prefix=np.r_[0.,np.cumsum(np.tile(ap,2))]
    capacity=[sim.team_ap_avail(t.team_id)+(mm.season_days-sim.s.day)*mm.d.season["daily_action_recovery"]
              for t in teams]
    # Candidate breaks combine all cheapest team entries with a regular grid
    # so that an overfull remote sector can be divided between two teams.
    cuts=set(range(seed%max(1,size//45),size,max(1,size//45)))
    for row in cost:
        cuts.update(np.argsort(row,kind="stable")[:max(24,size//25)].tolist())
        cuts.update((i+1)%size for i in np.argsort(row,kind="stable")[:20])
    cuts=sorted(cuts)
    best=None
    # Enumerate breakpoints in circular order, vectorizing the third cut.
    for ai,a in enumerate(cuts[:-2]):
        for bi in range(ai+1,len(cuts)-1):
            b=cuts[bi]
            cs=np.array(cuts[bi+1:])
            lengths=(prefix[b]-prefix[a],prefix[cs]-prefix[b],prefix[a+size]-prefix[cs])
            ends=((a,b-1),(b,cs-1),(cs,(a-1)%size))
            for assignment in permutations(range(len(teams))):
                if len(assignment)!=3:
                    raise ValueError("Three-team split requires three unlocked teams")
                total=np.zeros(len(cs))
                for t,length,(lo,hi) in zip(assignment,lengths,ends):
                    total+=np.minimum(cost[t,lo],cost[t,hi])+np.maximum(0,length-capacity[t]+8)*40
                j=int(total.argmin())
                value=float(total[j])
                if best is None or value<best[0]:
                    best=value,(a,b,int(cs[j])),assignment
    if best is None:
        raise ValueError("Euler circuit is too short to partition")
    value,(a,b,c),assignment=best
    trails={}
    for t,p in zip(assignment,(cycle[a:b],cycle[b:c],np.r_[cycle[c:],cycle[:a]])):
        first,last=int(p[0]),int(p[-1])
        src=origins[t]
        if dist[src,last]-toll[last]<dist[src,first]-toll[first]:
            p=p[::-1]
        j=int(p[0])
        route=[]
        while j!=src:
            route.append(nodes[j])
            j=int(pred[src,j])
        trails[teams[t].team_id]=[nodes[src],*reversed(route),*(nodes[i] for i in p[1:])]
    return trails,value


def euler_trails(sim,selected,*,time_limit=15.,seed=0):
    mm=sim.mm
    g=mm.G.copy()
    g.add_edges_from(mm.portal_pairs)
    nodes=sorted(g)
    ix={u:i for i,u in enumerate(nodes)}
    n=len(nodes)
    edges=sorted((min(a,b),max(a,b)) for a,b in g.edges())
    m=len(edges)
    fresh=set(nodes)-sim.s.occupied_tiles
    rho=mm.marginal_ev_cutoff
    walk=sim.eng._bagua_move_occ
    # The joint model can replace a marginal L3 anywhere on the map. Primary
    # ordinary high levels and the special EXP actions are mandatory.
    mandatory={u for u in fresh if (mm.d.tiles[u].type==201 and mm.ev_ratio[u]>rho+1e-7)
               or mm.d.tiles[u].type in (202,203,302,901)}
    required=mandatory|{t.tile_id for t in sim.s.teams}
    # x_e, first_i, repeated_i. Repeated visits are integral to enforce parity.
    lo=np.zeros(m+2*n)
    bridge_edges={tuple(sorted(e)) for e in nx.bridges(g)}
    hi=np.r_[[2. if e in bridge_edges else 1. for e in edges],np.ones(n),np.full(n,6.)]
    first=m+np.arange(n)
    repeat=m+n+np.arange(n)
    for i,u in enumerate(nodes):
        if u in required:
            lo[first[i]]=1
        elif u not in fresh:
            hi[first[i]]=0
    # On an owned start the fixed first visit is a constant with zero reward.
    rng=np.random.default_rng(seed)
    obj=np.zeros(m+2*n)
    obj[:m]=rng.uniform(.0001,.003,m)
    obj[first]=[-mm.base_exp[u] if u in fresh else 0 for u in nodes]
    # A tiny boundary preference guides ties along the seed polygon.
    for u in selected:
        obj[first[ix[u]]]-=.012
    obj[repeat]=.025
    cost=np.zeros(m+2*n)
    cost[first]=[mm.post_cost[u] if u in fresh else 0 for u in nodes]
    cost[repeat]=walk
    rows=[]; cols=[]; vals=[]; lower=[]; upper=[]
    def row(c,lb,ub):
        r=len(lower)
        for i,v in c:
            rows.append(r); cols.append(i); vals.append(v)
        lower.append(lb); upper.append(ub)
    incident=[[] for _ in nodes]
    for e,(u,v) in enumerate(edges):
        incident[ix[u]].append(e); incident[ix[v]].append(e)
    for i,u in enumerate(nodes):
        row([(e,1.) for e in incident[i]]+[(first[i],-2.),(repeat[i],-2.)],0,0)
        if u in fresh and u not in required:
            row([(repeat[i],1.),(first[i],-6.)],-np.inf,0)
    future=sim.s.food+(mm.season_days-sim.s.day)*mm.d.level_row(sim.s.level)["daily_food"]
    row([(i,cost[i]) for i in np.flatnonzero(cost)],-np.inf,future-(2600+900*(seed%3)))
    # Lower bound the perimeter around dense required clusters before separation.
    def crossing(group):
        return [(e,1.) for e,(u,v) in enumerate(edges) if (u in group)!=(v in group)]
    known=set()
    def cut(group):
        key=frozenset(group)
        if key in known or not (key & required) or not (required-key):
            return False
        known.add(key)
        row(crossing(key),2.,np.inf)
        return True
    for part in nx.connected_components(g.subgraph(mandatory)):
        cut(part)
        if len(part)<=12:
            ring=set(part)
            for _ in range(3):
                ring |= {v for u in list(ring) for v in g[u]}
                cut(ring)
    for nodeset in mm.comp_nodes.values():
        cut(nodeset)
    chosen=None
    history=[]
    stop=monotonic()+time_limit
    for turn in range(7):
        secs=stop-monotonic()
        if secs<=.2:
            break
        matrix=coo_matrix((vals,(rows,cols)),shape=(len(lower),len(obj))).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
            result=milp(obj,integrality=np.ones(len(obj),dtype=np.uint8),bounds=Bounds(lo,hi),
                        constraints=LinearConstraint(matrix,lower,upper),
                        options={"threads":1,"time_limit":min(secs,max(4.,time_limit*.55)),
                                 "mip_rel_gap":.0003,"random_seed":seed})
        if result.x is None:
            history.append({"status":int(result.status),"incumbent":False})
            continue
        x=np.rint(result.x).astype(int)
        if np.max(abs(x-result.x))>1e-5:
            continue
        net=nx.MultiGraph()
        for e in np.flatnonzero(x[:m]):
            for _ in range(x[e]):
                net.add_edge(*edges[e])
        if not required<=set(net):
            continue
        swaps=_patch(net,g)
        parts=list(nx.connected_components(net))
        extra_cuts=sum(cut(p) for p in parts)
        for p in parts:
            if p.isdisjoint(required):
                net.remove_nodes_from(p)
        fee=np.array([walk if u in sim.s.occupied_tiles or u in net else
                      3.+max(0.,mm.post_cost[u]-mm.base_exp[u]/rho) for u in nodes])
        bridges=_connect(net,mm,nodes,ix,fee)
        gain=sum(mm.base_exp[u] for u in net if u in fresh)
        used=sum(mm.post_cost[u] for u in net if u in fresh)
        used+=walk*(net.number_of_edges()-len(set(net)&fresh))
        score=gain-rho*used
        history.append({"status":int(result.status),"subtours_after_patching":len(parts),"exchanges":swaps,
                        "splice_steps":bridges,"new_cuts":extra_cuts,"planned_excess":used-future})
        if chosen is None or score>chosen[0]:
            chosen=score,net
        if not extra_cuts:
            break
    if chosen is None:
        return None,{"rounds":history}
    net=chosen[1]
    circuit=[u for u,_ in nx.eulerian_circuit(net)]
    trails,entry=_split(sim,circuit,nodes,ix,seed)
    return trails,{"rounds":history,"spatial_vertices":len(net),"tour_edges":len(circuit),
                   "required":len(mandatory),"entry_cost_estimate":entry}
