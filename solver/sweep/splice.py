"""Connected regional sweep exchanges with free pairing of all incoming trails."""
from collections import Counter, defaultdict
from itertools import pairwise
from random import Random

import networkx as nx
import numpy as np
from scipy.optimize._highspy import _core
from scipy.sparse import coo_matrix

from solver.sweep.stitch import projected_cost


def _exchange(sim,trails,region,required,room,rng,seconds):
    mm=sim.mm
    hub=None
    # Compress immutable stretches outside the region to single directed arcs.
    # Keeping the original walk on each arc permits a different crew to resume it.
    ghosts=[]
    fixed={}
    warm=Counter()
    ends=Counter()
    outside=Counter(v for p in trails.values() for v in p[1:])
    for t,p in trails.items():
        indices=[i for i,u in enumerate(p) if u in region]
        if not indices:
            fixed[t]=p
            continue
        lo,hi=indices[0],indices[-1]
        ghosts.append((hub,p[lo],p[:lo+1],t))
        for i,j in pairwise(indices):
            a,b=p[i],p[j]
            if j==i+1 and mm.G.has_edge(a,b):
                warm[a,b]+=1
                outside[b]-=1
            else:
                ghosts.append((a,b,p[i:j+1],None))
        if hi<len(p)-1:
            ghosts.append((p[hi],hub,p[hi:],None))
        else:
            ends[p[hi]]+=1
    if not warm:
        return None
    nodes=sorted(region)
    ix={u:i for i,u in enumerate(nodes)}
    graph=mm.G.subgraph(nodes)
    arcs=list(graph.to_directed().edges())
    m,n=len(arcs),len(nodes)
    on=m+np.arange(n)
    end=m+n+np.arange(n)
    flow=m+2*n+np.arange(m+len(ghosts))
    size=m+2*n+len(flow)
    lo=np.zeros(size); hi=np.ones(size); obj=np.zeros(size)
    wf=np.zeros(size); food=np.zeros(size)
    recovery=mm.d.season["daily_action_recovery"]
    cap={t.team_id:sim.team_ap_avail(t.team_id)+(mm.season_days-sim.s.day)*recovery for t in sim.s.teams}
    step=sim.eng._bagua_move_occ
    rho=mm.marginal_ev_cutoff
    rows,cols,values,lower,upper=[],[],[],[],[]
    def row(terms,l,h):
        r=len(lower)
        for col,val in terms:
            rows.append(r);cols.append(col);values.append(val)
        lower.append(l);upper.append(h)
    ins=defaultdict(list); outs=defaultdict(list)
    fi=defaultdict(list); fo=defaultdict(list)
    ghi=Counter(); gho=Counter()
    adj=defaultdict(list)
    for j,(u,v) in enumerate(arcs):
        ins[v].append(j);outs[u].append(j)
        fo[u].append(flow[j]);fi[v].append(flow[j])
        wf[j]=warm[u,v]
        hi[j]=max(2,wf[j])
        hi[flow[j]]=n
        obj[j]=step+.001;food[j]=step
        row([(flow[j],1),(j,-n)],-np.inf,0)
        if wf[j]:
            adj[u].append((v,flow[j]))
    for j,(u,v,_,_) in enumerate(ghosts,m):
        ghi[v]+=1;gho[u]+=1
        fo[u].append(flow[j]);fi[v].append(flow[j])
        hi[flow[j]]=n if v is not hub else 0.
        if v is not hub:
            adj[u].append((v,flow[j]))
    parent={hub:None}
    fifo=[hub]
    for u in fifo:
        for v,col in adj[u]:
            if v not in parent:
                parent[v]=u,col
                fifo.append(v)
    loads=Counter()
    for v in reversed(fifo[1:]):
        u,col=parent[v]
        wf[col]=loads[v]+1
        loads[u]+=loads[v]+1
    bound=sum(ends.values())
    for i,u in enumerate(nodes):
        wf[on[i]]=int(u in parent);wf[end[i]]=ends[u]
        if ghi[u] or gho[u]:
            lo[on[i]]=1
        if u in required and u not in sim.s.occupied_tiles and not outside[u] and u in parent:
            lo[on[i]]=1
        hi[end[i]]=bound
        row([(j,1.) for j in outs[u]]+[(j,-1.) for j in ins[u]]+[(end[i],1.)],
            ghi[u]-gho[u],ghi[u]-gho[u])
        if not ghi[u]:
            row([(j,1.) for j in ins[u]]+[(on[i],-1.)],0.,np.inf)
        row([(j,1.) for j in ins[u]]+[(on[i],-sum(hi[j] for j in ins[u]))],-np.inf,0.)
        row([(j,1.) for j in fi[u]]+[(j,-1.) for j in fo[u]]+[(on[i],-1.)],0.,0.)
        if u not in sim.s.occupied_tiles and not outside[u] and not ghi[u]:
            food[on[i]]=mm.post_cost[u]-step
            obj[on[i]]=food[on[i]]-mm.base_exp[u]/rho+.02
    row([(j,1.) for j in end],bound,bound)
    row([(i,food[i]) for i in np.flatnonzero(food)],-np.inf,food@wf+room)
    A=coo_matrix((values,(rows,cols)),shape=(len(lower),size)).tocsr()
    solver=_core._Highs()
    solver.setOptionValue("output_flag",False)
    solver.setOptionValue("threads",1)
    solver.setOptionValue("time_limit",float(seconds))
    solver.setOptionValue("mip_rel_gap",.00001)
    empty=np.array([],dtype=np.int32)
    solver.addCols(size,obj,lo,hi,0,empty,empty,np.array([],float))
    solver.addRows(len(lower),np.asarray(lower),np.asarray(upper),A.nnz,A.indptr,A.indices,A.data)
    integer=np.arange(m+2*n,dtype=np.int32)
    solver.changeColsIntegrality(len(integer),integer,np.ones(len(integer),np.uint8))
    solver.setSolution(size,np.arange(size,dtype=np.int32),wf)
    solver.run()
    result=solver.getSolution()
    if not result.value_valid:
        return None
    sol=np.asarray(result.col_value)
    if obj@sol>=obj@wf-.5:
        return None
    outgoing=defaultdict(list)
    for j,(u,v) in enumerate(arcs):
        for _ in range(round(sol[j])):
            outgoing[u].append((v,[u,v],None))
    for u,v,p,t in ghosts:
        outgoing[u].append((v,p,t))
    for i,u in enumerate(nodes):
        for _ in range(round(sol[end[i]])):
            outgoing[u].append((hub,[u],None))
    def shortage(paths):
        return sum(max(0,sum(int(mm.d.occupy_action_cost(mm.d.tiles[v]).get("value") or 0)
                             for v in set(p[1:])-sim.s.occupied_tiles)-cap[t]) for t,p in paths.items())
    best=None
    for _ in range(24):
        lists={u:l.copy() for u,l in outgoing.items()}
        for l in lists.values():
            rng.shuffle(l)
        stack=[(hub,None,None)]
        reverse=[]
        while stack:
            u=stack[-1][0]
            if lists.get(u):
                stack.append(lists[u].pop())
            else:
                reverse.append(stack.pop())
        result_paths=dict(fixed)
        tid=None
        for _,p,t in reversed(reverse[:-1]):
            if t is not None:
                tid=t
                result_paths[tid]=p.copy()
            elif tid is not None:
                result_paths[tid].extend(p[1:])
        if result_paths.keys()!=trails.keys():
            continue
        loss=shortage(result_paths)
        if best is None or loss<best[0]:
            best=loss,result_paths
        if not loss:
            break
    return best[1] if best is not None and best[0]<=shortage(trails) else None


def splice_regions(sim,trails,attempts,seed,reserve):
    mm=sim.mm
    rng=Random(seed)
    from solver.macro.wings import high_tiles
    required=high_tiles(mm,occupied=sim.s.occupied_tiles)|{u for u in mm.G if mm.d.tiles[u].type in (305,306)}
    budget=sim.s.food+(mm.season_days-sim.s.day)*mm.d.level_row(sim.s.level)["daily_food"]-reserve
    def quality(p):
        us={u for path in p.values() for u in path[1:]}-sim.s.occupied_tiles
        return sum(mm.base_exp[u] for u in us)/mm.marginal_ev_cutoff-projected_cost(sim,p)
    initial=quality(trails)
    current=initial
    seen=set()
    wins=0
    for j in range(attempts):
        counts=Counter(u for p in trails.values() for u in p[1:])
        penalty={u:sim.eng._bagua_move_occ*max(0,n-int(u not in sim.s.occupied_tiles))+
                 (max(0.,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff)
                  if u not in sim.s.occupied_tiles and u not in required else 0.) for u,n in counts.items()}
        candidates=[u for u in penalty if u not in seen and penalty[u]>0]
        if not candidates:
            break
        center=max(candidates,key=lambda u:penalty[u]+rng.uniform(0,32))
        seen.add(center)
        group=set(nx.single_source_shortest_path_length(mm.G,center,cutoff=(3,4,3,5)[j%4]))
        new=_exchange(sim,trails,group,required,max(0,min(900,budget-projected_cost(sim,trails)+160)),rng,1.6)
        if new is not None and quality(new)>current+.3:
            current=quality(new);wins+=1
            trails.update(new)
    return {"models":len(seen),"improvements":wins,"food_equivalent_saved":round(current-initial,2)}
