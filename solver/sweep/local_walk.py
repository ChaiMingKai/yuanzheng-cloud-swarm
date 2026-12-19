"""Integer walk optimization on overlapping neighborhoods of the physical sweep."""
from collections import Counter
from itertools import pairwise
from time import monotonic
import warnings

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from numba import njit

from solver.sweep.stitch import projected_cost


@njit(cache=False)
def _held_karp(d):
    k=len(d)-2
    count=1<<k
    cost=np.full((count,k+1),np.inf)
    parent=np.full((count,k+1),-1,np.int16)
    cost[0,0]=0.
    for mask in range(count):
        for last in range(k+1):
            before=cost[mask,last]
            if np.isinf(before):
                continue
            for j in range(k):
                if mask & (1<<j):
                    continue
                nxt=mask|(1<<j)
                v=before+d[last,j+1]
                if v<cost[nxt,j+1]:
                    cost[nxt,j+1]=v
                    parent[nxt,j+1]=last
    mask=count-1
    last=np.argmin(cost[mask]+d[:-1,-1])
    result=np.empty(k+2,np.int32)
    result[0]=0
    result[-1]=k+1
    for i in range(k,0,-1):
        result[i]=last
        prev=parent[mask,last]
        mask^=1<<(last-1)
        last=prev
    return result


def _metric_window(sim,path,other,required,fee,slack):
    mm=sim.mm
    a,b=path[0],path[-1]
    keys=[a,*dict.fromkeys(v for v in path[1:-1] if v not in (a,b) and v in required and not other[v]),b]
    if len(keys)>16:
        return None
    nodes=set(path)
    for u in path:
        nodes.update(mm.G[u])
    nodes=sorted(nodes)
    ix={u:i for i,u in enumerate(nodes)}
    old=sim.s.occupied_tiles
    rho=mm.marginal_ev_cutoff
    walk=sim.eng._bagua_move_occ
    member=set(keys)
    fees={u:(walk if u in old or other[u] or u in member else
             fee+max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)) for u in nodes}
    rows,cols,vals=[],[],[]
    for i,u in enumerate(nodes):
        for v in mm.G[u]:
            if v in ix:
                rows.append(i); cols.append(ix[v]); vals.append(fees[v]+.005)
    graph=coo_matrix((vals,(rows,cols)),shape=(len(nodes),len(nodes))).tocsr()
    key_indices=[ix[u] for u in keys]
    d,pred=dijkstra(graph,directed=True,indices=key_indices,return_predecessors=True)
    order=_held_karp(np.ascontiguousarray(d[:,key_indices]))
    route=[a]
    for i,j in pairwise(order):
        y=key_indices[j]
        back=[]
        while y!=key_indices[i]:
            if y<0:
                return None
            back.append(nodes[y])
            y=int(pred[i,y])
        route.extend(reversed(back))
    def value(p):
        fresh=set(p[1:])-old
        fresh={u for u in fresh if not other[u]}
        repeat=len(p)-1-len(fresh)
        actual=repeat*walk+sum(mm.post_cost[u] for u in fresh)
        regret=repeat*walk+sum(max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)+fee for u in fresh)
        return regret+.015*len(p),actual
    prev,paid=value(path)
    score,cost=value(route)
    if score<prev-.001 and cost<=paid+slack:
        return route
    return None


def _window(sim,path,other,required,fee,slack,seconds):
    mm=sim.mm
    a,b=path[0],path[-1]
    if a==b or any(mm.portals.get(u)==v for u,v in pairwise(path)):
        return None
    nodes=set(path)
    for u in path:
        nodes.update(mm.G[u])
    g=mm.G.subgraph(nodes)
    nodes=sorted(g)
    idx={u:i for i,u in enumerate(nodes)}
    n=len(nodes)
    edges=list(g.edges())
    m=len(edges)
    old=sim.s.occupied_tiles
    walk=sim.eng._bagua_move_occ
    rho=mm.marginal_ev_cutoff
    compulsory={u for u in path[1:] if u in required and not other[u]}|{b}
    first=m+np.arange(n)
    repeat=m+n+np.arange(n)
    price=np.zeros(m+2*n)
    food=price.copy()
    paid={u for u in nodes if u in old or other[u]}
    price[first]=[walk if u in paid else fee+max(0.,mm.post_cost[u]-mm.base_exp[u]/rho) for u in nodes]
    price[repeat]=walk
    price[:m]=.015
    food[first]=[walk if u in paid else mm.post_cost[u] for u in nodes]
    food[repeat]=walk
    original=np.zeros(m+2*n)
    counts=Counter(path[1:])
    for u,count in counts.items():
        original[first[idx[u]]]=1
        original[repeat[idx[u]]]=count-1
    previous=float(price@original+.015*(len(path)-1))
    allowance=float(food@original+slack)
    lo=np.zeros(len(price))
    hi=np.r_[np.full(m,2.),np.ones(n),np.full(n,5.)]
    for u in compulsory:
        lo[first[idx[u]]]=1.
    rows,cols,vals,low,high=[],[],[],[],[]
    def row(entries,lb,ub):
        r=len(low)
        for i,c in entries:
            rows.append(r)
            cols.append(i)
            vals.append(c)
        low.append(lb)
        high.append(ub)
    adj=[[] for _ in nodes]
    for e,(u,v) in enumerate(edges):
        adj[idx[u]].append(e)
        adj[idx[v]].append(e)
    for i,u in enumerate(nodes):
        sign=int(u==a)-int(u==b)
        row([(e,1.) for e in adj[i]]+[(first[i],-2.),(repeat[i],-2.)],sign,sign)
        row([(repeat[i],1.),(first[i],-5.)],-np.inf,0.)
    row([(i,food[i]) for i in np.flatnonzero(food)],-np.inf,allowance)
    # The original connected path is always an incumbent. Supplying its
    # cutoff avoids work on costlier disconnected relaxations.
    row([(i,price[i]) for i in np.flatnonzero(price)],-np.inf,previous-.001)
    deadline=monotonic()+seconds
    for _ in range(9):
        left=deadline-monotonic()
        if left<=.025:
            break
        A=coo_matrix((vals,(rows,cols)),shape=(len(low),len(price))).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
            res=milp(price,integrality=np.ones(len(price),dtype=np.uint8),bounds=Bounds(lo,hi),
                     constraints=LinearConstraint(A,low,high),
                     options={"threads":1,"time_limit":left,"mip_rel_gap":.002})
        if res.x is None:
            break
        net=nx.MultiGraph()
        for e in np.flatnonzero(res.x[:m]>.5):
            for _ in range(round(res.x[e])):
                net.add_edge(*edges[e])
        connected=nx.node_connected_component(net,a)
        if compulsory<=connected:
            part=net.subgraph(connected).copy()
            out=[a]+[v for _,v in nx.eulerian_path(part,source=a)]
            if out[-1]!=b:
                raise ValueError("Wrong endpoint in local integer walk")
            return out
        for group in nx.connected_components(net):
            if a in group or not compulsory.intersection(group):
                continue
            cross=[(e,1.) for e,(u,v) in enumerate(edges) if (u in group)!=(v in group)]
            row(cross,1. if b in group else 2.,np.inf)
    return None


def refine_windows(sim,trails,*,attempts,seed,reserve):
    mm=sim.mm
    step=sim.eng._bagua_move_occ
    old=sim.s.occupied_tiles
    rho=mm.marginal_ev_cutoff
    required={u for u in mm.G if u not in old and (mm.d.tiles[u].type in (202,203,302,305,306,901)
              or (mm.d.tiles[u].type==201 and mm.ev_ratio[u]>rho+1e-7))}
    count=Counter(v for p in trails.values() for v in p[1:])
    covered=required & count.keys()
    future=sim.s.food+(mm.season_days-sim.s.day)*mm.d.level_row(sim.s.level)["daily_food"]-reserve
    rng=np.random.default_rng(1+seed)
    original=projected_cost(sim,trails)
    seen=set()
    hits=0
    for _ in range(attempts):
        choices=[]
        radius=int(rng.integers(5,13))
        for t,p in trails.items():
            if len(p)<4:
                continue
            bad=np.array([0 if u in mm.portals else step if u in old or count[u]>1 else max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)
                          for u in p])
            totals=np.r_[0.,bad.cumsum()]
            for i in range(1,len(p)-1,2):
                l,h=max(0,i-radius),min(len(p)-1,i+radius)
                sig=tuple(p[l:h+1])
                if len(sig)<5 or sig in seen or sig[0]==sig[-1] or any(mm.portals.get(a)==b for a,b in pairwise(sig)):
                    continue
                penalty=totals[h+1]-totals[l+1]
                choices.append((penalty+rng.uniform(0.,28.),t,l,h,sig))
        if not choices:
            break
        _,t,l,h,sig=max(choices)
        seen.add(sig)
        others=count.copy()
        others.subtract(sig[1:])
        surplus=future-projected_cost(sim,trails)
        fee=max(.7,min(7.,2.8-surplus/1400.))
        slack=max(0,min(450,surplus+220))
        new=_metric_window(sim,sig,others,required,fee,slack)
        if new is None:
            new=_window(sim,sig,others,required,fee,slack,.5)
        if new is not None:
            count.subtract(sig[1:])
            count.update(new[1:])
            trails[t][l:h+1]=new
            hits+=1
    if any(count[u]==0 for u in covered):
        raise ValueError("Window optimization lost mandatory coverage")
    return {"attempts":attempts,"exchanges":hits,"initial_food":original,"final_food":projected_cost(sim,trails)}
