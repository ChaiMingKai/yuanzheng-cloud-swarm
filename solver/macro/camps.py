"""Subset dynamic program for the two open camp-collection walks."""
import numpy as np
from numba import njit


@njit(cache=False)
def _subsets(edge,start,latency):
    k=len(start)
    count=1<<k
    valuation=np.full((count,k),np.inf)
    distance=np.full((count,k),np.inf)
    parent=np.full((count,k),-1,dtype=np.int16)
    for j in range(k):
        valuation[1<<j,j]=start[j]*(1.+latency)
        distance[1<<j,j]=start[j]
    for mask in range(1,count):
        for last in range(k):
            if not (mask>>last)&1:
                continue
            before=mask^(1<<last)
            if not before:
                continue
            for prev in range(k):
                if not (before>>prev)&1:
                    continue
                route=distance[before,prev]+edge[prev,last]
                score=valuation[before,prev]+edge[prev,last]+latency*route
                if score<valuation[mask,last]:
                    valuation[mask,last]=score
                    distance[mask,last]=route
                    parent[mask,last]=prev
    return valuation,distance,parent


def camp_orders(planner,teams):
    """Enumerate partitions and last camps, including the second WM tower handoff."""
    known=planner.occ
    points=sorted(planner.camps-known)
    if len(teams)!=2 or not (1<=len(points)<=16):
        return {}
    k=len(points)
    entries=planner._paver_entry(teams[0])
    for u in points:
        entries[u]=5.
    starts=[planner.pos(t) for t in teams]
    cost={u:planner._dijkstra(u,entries,.1) for u in points+starts}
    # Paving through an unavailable boss is excluded by the path calculator.
    edge=np.array([[min(1e5,cost[u].get(v,1e5)) for v in points] for u in points])
    alpha=(.025,.07,.14,.22)[planner.stage_design%4]
    sets=[_subsets(edge,np.array([cost[u].get(v,1e5) for v in points]),alpha) for u in starts]
    terminal=np.array([min((min((cost[u].get(v,1e5) for v in planner.nb[w]),default=1e5)
                            for w in planner.wm if w not in known),default=0.) for u in points])
    full=(1<<k)-1
    best=None
    for mask in range(1,full):
        masks=mask,full^mask
        left=np.flatnonzero(np.isfinite(sets[0][0][mask]))
        right=np.flatnonzero(np.isfinite(sets[1][0][full^mask]))
        if not len(left) or not len(right):
            continue
        a,b=sets[0][0][mask,left],sets[1][0][full^mask,right]
        d0,d1=sets[0][1][mask,left],sets[1][1][full^mask,right]
        value=(a[:,None]+b[None,:]+.38*np.maximum(d0[:,None],d1[None,:])+
               .42*np.minimum(terminal[left,None],terminal[right][None,:]))
        i,j=np.unravel_index(value.argmin(),value.shape)
        x=float(value[i,j])
        if best is None or x<best[0]:
            best=x,masks,(int(left[i]),int(right[j]))
    if best is None:
        return {}
    by_team={}
    for s,(t,mask,last) in enumerate(zip(teams,best[1],best[2])):
        path=[]
        while last>=0:
            path.append(points[last])
            prev=int(sets[s][2][mask,last])
            mask^=1<<last
            last=prev
        by_team[t]=path[::-1]
    return by_team
