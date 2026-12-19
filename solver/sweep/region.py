"""Connected multi-walk MILP exchanges on overlapping physical map regions."""
from collections import Counter
from itertools import pairwise
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from solver.sweep.stitch import projected_cost


def _solve(sim,region,fragments,outside,required,fee,slack,seconds):
    from scipy.optimize._highspy import _core
    mm=sim.mm
    graph=mm.G.subgraph(region)
    nodes=sorted(graph)
    ix={u:i for i,u in enumerate(nodes)}
    arcs=list(graph.to_directed().edges())
    ai={e:i for i,e in enumerate(arcs)}
    n,m,k=len(nodes),len(arcs),len(fragments)
    block=2*m+n
    size=k*block+n
    y=k*block+np.arange(n)
    lo=np.zeros(size); hi=np.full(size,np.inf); obj=np.zeros(size)
    integer=np.ones(size,np.uint8)
    initial=np.zeros(size)
    food=np.zeros(size)
    step=sim.eng._bagua_move_occ
    owned=sim.s.occupied_tiles
    rho=mm.marginal_ev_cutoff
    inarc=[[] for _ in nodes]; outarc=[[] for _ in nodes]
    for e,(u,v) in enumerate(arcs):
        inarc[ix[v]].append(e);outarc[ix[u]].append(e)
    rows,cols,vals,lb,ub=[],[],[],[],[]
    def row(items,l,h):
        r=len(lb)
        for v,a in items:
            rows.append(r);cols.append(v);vals.append(a)
        lb.append(l);ub.append(h)
    arrived=set()
    for j,(_,_,_,p) in enumerate(fragments):
        src,dst=p[0],p[-1]
        x=j*block+np.arange(m)
        flow=x+m
        visit=j*block+2*m+np.arange(n)
        hi[x]=max(2,max(Counter(pairwise(p)).values(),default=0))
        hi[flow]=n*hi[x];integer[flow]=0
        hi[visit]=1.
        lo[visit[ix[src]]]=1
        obj[x]=step+.002;food[x]=step
        reached={src}
        pending=len(set(p)-reached)
        initial[visit[ix[src]]]=1.
        for u,v in pairwise(p):
            e=ai[u,v]
            initial[x[e]]+=1
            initial[flow[e]]+=pending
            arrived.add(v)
            if v not in reached:
                pending-=1;reached.add(v);initial[visit[ix[v]]]=1.
        for e in range(m):
            row([(flow[e],1.),(x[e],-n)],-np.inf,0.)
        for i,u in enumerate(nodes):
            delta=int(u==src)-int(u==dst)
            row([(x[e],1.) for e in outarc[i]]+[(x[e],-1.) for e in inarc[i]],delta,delta)
            row([(x[e],1.) for e in inarc[i]]+[(visit[i],-3*len(inarc[i]))],-np.inf,0.)
            demands=([(v,-1.) for h,v in enumerate(visit) if h!=i] if u==src else [(visit[i],1.)])
            row([(flow[e],1.) for e in outarc[i]]+[(flow[e],-1.) for e in inarc[i]]+demands,0.,0.)
    for i,u in enumerate(nodes):
        hi[y[i]]=1.
        if u in owned or outside[u]:
            hi[y[i]]=0.
            continue
        arrivals=[(j*block+e,1.) for j in range(k) for e in inarc[i]]
        row(arrivals+[(y[i],-1.)],0.,np.inf)
        row(arrivals+[(y[i],-max(3,3*k*len(inarc[i])))],-np.inf,0.)
        if u in arrived:
            initial[y[i]]=1.
            if u in required:
                lo[y[i]]=1.
        obj[y[i]]=max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)+fee-step
        food[y[i]]=mm.post_cost[u]-step
    initial_food=float(food@initial)
    row([(i,food[i]) for i in np.flatnonzero(food)],-np.inf,initial_food+slack)
    A=coo_matrix((vals,(rows,cols)),shape=(len(lb),size)).tocsr()
    solver=_core._Highs()
    solver.setOptionValue("output_flag",False)
    solver.setOptionValue("threads",1)
    solver.setOptionValue("time_limit",float(seconds))
    solver.setOptionValue("mip_rel_gap",.0001)
    empty=np.array([],np.int32)
    solver.addCols(size,obj,lo,hi,0,empty,empty,np.array([],float))
    solver.addRows(len(lb),np.array(lb),np.array(ub),A.nnz,A.indptr,A.indices,A.data)
    indices=np.flatnonzero(integer).astype(np.int32)
    solver.changeColsIntegrality(len(indices),indices,np.ones(len(indices),np.uint8))
    solver.setSolution(size,np.arange(size,dtype=np.int32),initial)
    solver.run()
    result=solver.getSolution()
    if not result.value_valid:
        return None
    values=np.array(result.col_value)
    if obj@values>=obj@initial-.005:
        return None
    changed=[]
    for j,(t,l,h,p) in enumerate(fragments):
        net=nx.MultiDiGraph()
        for e in np.flatnonzero(values[j*block:j*block+m]>.5):
            for _ in range(round(values[j*block+e])):
                net.add_edge(*arcs[e])
        if len(net):
            if not nx.is_weakly_connected(net):
                return None
            route=[p[0],*(b for _,b in nx.eulerian_path(net,source=p[0]))]
        else:
            route=[p[0]]
        if route[-1]!=p[-1]:
            return None
        changed.append((t,l,h,route))
    return changed


def improve_regions(sim,trails,*,attempts,seed,reserve):
    from solver.macro.wings import high_tiles
    mm=sim.mm
    owned=sim.s.occupied_tiles
    rng=np.random.default_rng(681+seed)
    required=high_tiles(mm,occupied=owned)|{u for u in mm.G if mm.d.tiles[u].type in (305,306)}
    start=projected_cost(sim,trails)
    budget=sim.s.food+(mm.season_days-sim.s.day)*mm.d.level_row(sim.s.level)["daily_food"]-reserve
    seen=set(); wins=0; solves=0
    for j in range(attempts):
        counts=Counter(v for p in trails.values() for v in p[1:])
        penalty={u:((sim.eng._bagua_move_occ*max(0,n-int(u not in owned)))+
                    (max(0.,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff) if u not in owned else 0))
                 for u,n in counts.items() if u not in mm.portals}
        centers=[u for u in penalty if penalty[u]>1 and u not in seen]
        if not centers:
            break
        center=max(centers,key=lambda v:penalty[v]+rng.uniform(0,60.))
        seen.add(center)
        region=set(nx.single_source_shortest_path_length(mm.G,center,cutoff=(3,4,5)[j%3]))
        fragments=[]
        outside=counts.copy()
        for t,p in trails.items():
            l=None
            for i in range(len(p)+1):
                inside=i<len(p) and p[i] in region
                split=inside and l is not None and mm.portals.get(p[i-1])==p[i]
                if l is not None and (not inside or split):
                    if i-l>=2:
                        segment=p[l:i]
                        fragments.append((t,l,i-1,segment))
                        outside.subtract(segment[1:])
                    l=None
                if inside and l is None:
                    l=i
        if not fragments or len(fragments)>6:
            continue
        # Restrict the free neighborhood around thin, disjoint strands.
        used={u for _,_,_,p in fragments for u in p}
        region=used|{v for u in used for v in mm.G[u] if v in region}
        surplus=budget-projected_cost(sim,trails)
        fresh_fee=max(.5,min(8.,2.5-surplus/900.))
        change=_solve(sim,region,fragments,outside,required,fresh_fee,max(0,min(500,surplus+200)),1.1)
        solves+=1
        if change:
            for t,l,h,p in sorted(change,key=lambda item:-item[1]):
                trails[t][l:h+1]=p
            wins+=1
    return {"local_models":solves,"exchanges":wins,"initial_food":start,"final_food":projected_cost(sim,trails)}
