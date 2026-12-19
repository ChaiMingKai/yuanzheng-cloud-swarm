"""Three open sweep walks with fixed team origins and a free last tile."""
from itertools import pairwise,permutations

import numpy as np
from numba import njit


@njit(cache=False)
def _cuts(order,sites,starts,capacity,ap,d):
    n=len(order)
    prefix=np.zeros(2*n+1)
    for i in range(2*n):
        prefix[i+1]=prefix[i]+ap[order[i%n]]
    best=1.e30
    answer=np.zeros(6,np.int64)
    for i in range(len(sites)-2):
        a=sites[i]
        for j in range(i+1,len(sites)-1):
            b=sites[j]
            for k in range(j+1,len(sites)):
                c=sites[k]
                cut=(a,b,c)
                stop=(b,c,a+n)
                saved=d[order[a-1],order[a]]+d[order[b-1],order[b]]+d[order[c-1],order[c]]
                for h in range(3):
                    for l in range(3):
                        if h==l:
                            continue
                        assignment=(h,l,3-h-l)
                        total=-saved
                        for m in range(3):
                            t=assignment[m]
                            load=prefix[stop[m]]-prefix[cut[m]]
                            total+=45.*max(0.,load-capacity[t])
                            total+=min(d[starts[t],order[cut[m]]],d[starts[t],order[(stop[m]-1)%n]])
                        if total<best:
                            best=total
                            answer[:3]=cut
                            answer[3:]=assignment
    return answer


def open_trails(sim,order,cost,prev,nodes,ix,seed):
    mm=sim.mm
    teams=sim.s.teams
    origins=np.array([ix[t.tile_id] for t in teams])
    owned=sim.s.occupied_tiles
    order=np.array([u for u in order if nodes[u] not in owned],dtype=np.int32)
    capacity=np.array([sim.team_ap_avail(t.team_id)+(mm.season_days-sim.s.day)*
                       mm.d.season["daily_action_recovery"]-6 for t in teams])
    embedded=set()
    for a,b in zip(np.roll(order,1),order):
        while b!=a:
            if nodes[b] not in owned:
                embedded.add(b)
            b=int(prev[a,b])
    fraction=min(1.,len(order)/max(1,len(embedded)))
    capacity=np.maximum(1,(capacity*fraction).astype(np.int32))
    ap=np.array([0 if u in owned else int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0) for u in nodes])
    last=len(cost)
    C=np.zeros((last+1,last+1))
    C[:last,:last]=cost
    n=len(order)
    cut=set(range(seed%max(1,n//43),n,max(1,n//43)))
    cut.update(np.argsort(cost[np.roll(order,1),order])[-36:].tolist())
    for pos in origins:
        near=np.argsort(cost[pos,order],kind="stable")[:24]
        cut.update(near.tolist())
        cut.update(((near+1)%n).tolist())
    a,b,c,*who=_cuts(order,np.array(sorted(cut)),origins,capacity,ap,C)
    routes={}
    for t,arc in zip(who,(order[a:b],order[b:c],np.r_[order[c:],order[:a]])):
        if C[origins[t],arc[-1]]<C[origins[t],arc[0]]:
            arc=arc[::-1]
        routes[t]=arc.copy()
    def total():
        return sum(C[np.r_[origins[t],p[:-1]],p].sum() if len(p) else 0. for t,p in routes.items())
    initial=total()
    for iteration in range(45):
        best=.001
        chosen=None
        ends={}
        loads={}
        for t,p in routes.items():
            ends[t]=np.r_[origins[t],p],np.r_[p,last]
            loads[t]=np.r_[0,np.cumsum(ap[p])]
            if len(p)<2:
                continue
            left,first=ends[t][0][:-1],p
            final,right=p,ends[t][1][1:]
            gain=C[left,first][:,None]+C[final,right][None,:]-C[np.ix_(left,final)]-C[np.ix_(first,right)]
            gain[np.tril_indices(len(p))]=-np.inf
            i,j=np.unravel_index(gain.argmax(),gain.shape)
            if gain[i,j]>best:
                best=float(gain[i,j]); chosen=("reverse",t,t,int(i),int(j),0,False)
        for t,p in routes.items():
            for h,q in routes.items():
                if t==h:
                    continue
                a,b=ends[t]
                u,v=ends[h]
                before=45*(max(0,loads[t][-1]-capacity[t])+max(0,loads[h][-1]-capacity[h]))
                if t<h:
                    new_a=loads[t][:,None]+loads[h][-1]-loads[h][None,:]
                    new_b=loads[t][-1]+loads[h][-1]-new_a
                    gain=(C[a,b][:,None]+C[u,v][None,:]-C[np.ix_(a,v)]-C[np.ix_(b,u)]
                          +before-45*(np.maximum(0,new_a-capacity[t])+np.maximum(0,new_b-capacity[h])))
                    i,j=np.unravel_index(gain.argmax(),gain.shape)
                    if gain[i,j]>best:
                        best=float(gain[i,j]); chosen=("tail",t,h,int(i),int(j),0,False)
                for size in (1,2,3,5,8):
                    if size>len(p):
                        continue
                    length=len(p)-size+1
                    left=a[:length]; first=p[:length]; final=p[size-1:]; right=b[size:]
                    credit=C[left,first]+C[final,right]-C[left,right]
                    shift=loads[t][size:]-loads[t][:-size]
                    balance=before-45*(np.maximum(0,loads[t][-1]-shift-capacity[t])+
                                       np.maximum(0,loads[h][-1]+shift-capacity[h]))
                    forward=C[np.ix_(first,u)]+C[np.ix_(final,v)]
                    back=C[np.ix_(final,u)]+C[np.ix_(first,v)]
                    gain=(credit+balance)[:,None]+C[u,v][None,:]-np.minimum(forward,back)
                    i,j=np.unravel_index(gain.argmax(),gain.shape)
                    if gain[i,j]>best:
                        best=float(gain[i,j]); chosen=("block",t,h,int(i),int(j),size,back[i,j]<forward[i,j])
        if chosen is None:
            break
        mode,t,h,i,j,size,rev=chosen
        p,q=routes[t],routes[h]
        if mode=="reverse":
            p[i:j+1]=p[i:j+1][::-1].copy()
        elif mode=="tail":
            routes[t],routes[h]=np.r_[p[:i],q[j:]],np.r_[q[:j],p[i:]]
        else:
            segment=p[i:i+size]
            if rev:
                segment=segment[::-1]
            routes[t]=np.r_[p[:i],p[i+size:]]
            routes[h]=np.r_[q[:j],segment,q[j:]]
    trails={}
    for t,p in routes.items():
        walk=[nodes[origins[t]]]
        for a,b in pairwise(np.r_[origins[t],p]):
            back=[]
            while b!=a:
                back.append(nodes[b])
                b=int(prev[a,b])
                if b<0:
                    raise ValueError("Unreachable open-walk link")
            walk.extend(reversed(back))
        trails[teams[t].team_id]=walk
    return trails,{"initial_open_metric":float(initial),"open_metric":float(total()),
                   "sweep_loads":[int(ap[routes[t]].sum()) for t in range(3)],
                   "sweep_capacities":capacity.tolist()}
