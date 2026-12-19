"""Budgeted degree-two cover with food-priced endpoints and optional filler."""
from collections import Counter
from time import monotonic
import warnings
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from solver.sweep.factor import _patch, _clean_order
from solver.sweep.stitch import projected_cost


def priced_cover(sim,required,*,seconds,seed,endpoint_price):
    mm=sim.mm
    owned=sim.s.occupied_tiles
    g=mm.G.copy()
    g.add_edges_from(mm.portal_pairs)
    nodes=sorted(g)
    ix={u:i for i,u in enumerate(nodes)}
    targets={ix[u] for u in required}
    adj=[{ix[v] for v in g[u]} for u in nodes]
    edges=[(i,j) for i,nb in enumerate(adj) for j in nb if i<j]
    m,n=len(edges),len(nodes)
    y=m+np.arange(n)
    end=m+n+np.arange(n)
    obj=np.zeros(m+2*n)
    lo=np.zeros(m+2*n); hi=np.r_[np.ones(m+n),np.full(n,2.)]
    real=np.zeros(m+2*n)
    rho=mm.marginal_ev_cutoff
    walk=sim.eng._bagua_move_occ
    rng=np.random.default_rng(seed)
    obj[:m]=rng.uniform(.0001,.006,m)
    for i,u in enumerate(nodes):
        lo[y[i]]=float(i in targets)
        obj[y[i]]=walk if u in owned else max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)+1.2
        real[y[i]]=walk if u in owned else mm.post_cost[u]
        obj[end[i]]=endpoint_price
    rr,cc,vv,lb,ub=[],[],[],[],[]
    def row(items,l,h):
        r=len(lb)
        for i,v in items:
            rr.append(r);cc.append(i);vv.append(v)
        lb.append(l);ub.append(h)
    incident=[[] for _ in nodes]
    for e,(i,j) in enumerate(edges):
        incident[i].append(e);incident[j].append(e)
    for i in range(n):
        row([(e,1.) for e in incident[i]]+[(end[i],1.),(y[i],-2.)],0.,0.)
    available=sim.s.food+(mm.season_days-sim.s.day)*mm.d.level_row(sim.s.level)["daily_food"]
    row([(i,real[i]) for i in np.flatnonzero(real)],-np.inf,available-550)
    known=set()
    def separate(group):
        frozen=frozenset(group)
        if frozen in known or not frozen & targets or not targets-frozen:
            return False
        known.add(frozen)
        cross=[(e,1.) for e,(a,b) in enumerate(edges) if (a in frozen)!=(b in frozen)]
        row(cross+[(end[i],1.) for i in frozen],2.,np.inf)
        return True
    for u in sorted(targets):
        group={u}
        # Isolated economic targets need a genuine exit or a priced endpoint.
        if sum(v in targets for v in adj[u])<=1:
            for _ in range(2):
                group |= {v for i in list(group) for v in adj[i]}
                separate(group)
    best=None
    history=[]
    stop=monotonic()+seconds
    for turn in range(5):
        left=stop-monotonic()
        if left<.25:
            break
        A=coo_matrix((vv,(rr,cc)),shape=(len(lb),len(obj))).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
            res=milp(obj,integrality=np.ones(len(obj),np.uint8),bounds=Bounds(lo,hi),
                     constraints=LinearConstraint(A,lb,ub),options={"threads":1,"time_limit":left,
                     "mip_rel_gap":.001,"random_seed":seed})
        if res.x is None:
            break
        active=list(res.x[y]>.5)
        selected={u for u,v in enumerate(active) if v}
        factor=[set() for _ in nodes]
        for e in np.flatnonzero(res.x[:m]>.5):
            i,j=edges[e];factor[i].add(j);factor[j].add(i)
        # Zero-food repairs are restricted to the selected set. An optional
        # bridge outside it would invalidate the master problem's food limit.
        inside=[nb & selected if i in selected else set() for i,nb in enumerate(adj)]
        stats=Counter()
        prizes=[-obj[y[i]] for i in range(n)]
        orders,cyclic=_patch(inside,factor,active,prizes,monotonic()+1.6,stats)
        paths=[]
        separated=0
        for path,cycle in zip(orders,cyclic):
            if not targets.intersection(path):
                continue
            if cycle:
                separated+=separate(path)
            chain=_clean_order(path,cycle,inside,targets,prizes)
            if chain:
                paths.append([nodes[i] for i in chain])
        if not required.issubset({u for path in paths for u in path}):
            raise ValueError("Budgeted degree cover lost compulsory tiles")
        value=sum(obj[y[ix[u]]] for p in paths for u in p)+2*endpoint_price*len(paths)
        history.append(dict(status=int(res.status),paths=len(paths),separated=separated,patches=dict(stats)))
        if best is None or value<best[0]:
            best=value,paths
        if not separated:
            break
    return (best[1] if best else None),{"rounds":history,"endpoint_price":endpoint_price}
