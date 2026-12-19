"""Metric tour refinement across every tile of the integer factor incumbent."""
from __future__ import annotations

from collections import Counter
from itertools import pairwise
import numpy as np
from numba import njit

from solver.sweep.euler import _distances, _split


@njit(cache=False)
def _improve(order, cost, rounds, seed):
    """2-opt and oriented block relocations, with zero-cost exchanges on plateaus."""
    np.random.seed(seed)
    n=len(order)
    best=order.copy()
    best_cost=0.
    for i in range(n):
        best_cost+=cost[order[i-1],order[i]]
    current=best_cost
    for round_no in range(rounds):
        saving=1e-7
        move=-1
        start=end=after=0
        reverse=False
        for i in range(n):
            a,b=order[i-1],order[i]
            for j in range(i+1,n):
                if i==0 and j==n-1:
                    continue
                c,d=order[j],order[(j+1)%n]
                delta=cost[a,b]+cost[c,d]-cost[a,c]-cost[b,d]
                if delta>saving:
                    saving=delta
                    start,end,move=i,j,0
        for length in (1,2,3,5,8):
            if length>=n-1:
                continue
            for i in range(n-length+1):
                j=i+length-1
                a,b,c,d=order[i-1],order[i],order[j],order[(j+1)%n]
                credit=cost[a,b]+cost[c,d]-cost[a,d]
                if credit < -20:
                    continue
                for k in range(n):
                    if i-1<=k<=j or (i==0 and k==n-1):
                        continue
                    e,f=order[k],order[(k+1)%n]
                    gain=credit+cost[e,f]
                    fast=gain-cost[e,b]-cost[c,f]
                    back=gain-cost[e,c]-cost[b,f]
                    delta=max(fast,back)
                    if delta>saving:
                        saving=delta
                        start,end,after,reverse,move=i,j,k,back>fast,1
        if move==0:
            order[start:end+1]=order[start:end+1][::-1].copy()
        elif move==1:
            block=order[start:end+1].copy()
            if reverse:
                block=block[::-1]
            updated=np.empty_like(order)
            cursor=0
            for i in range(n):
                if start<=i<=end:
                    continue
                updated[cursor]=order[i]
                cursor+=1
                if i==after:
                    for u in block:
                        updated[cursor]=u
                        cursor+=1
            order=updated
        else:
            if current>best_cost+54 or round_no%7==0:
                order=best.copy()
                current=best_cost
            # Most zero-priced edges belong to a dense hex region. Changing
            # their pairing exposes different exits without spending food.
            changed=0
            for _ in range(140*n):
                i=np.random.randint(0,n)
                j=np.random.randint(0,n)
                if i>j:
                    i,j=j,i
                if j<=i or (i==0 and j==n-1):
                    continue
                a,b,c,d=order[i-1],order[i],order[j],order[(j+1)%n]
                delta=cost[a,b]+cost[c,d]-cost[a,c]-cost[b,d]
                if delta>=(-.0001 if changed<3 else -8.001):
                    order[i:j+1]=order[i:j+1][::-1].copy()
                    current-=delta
                    changed+=1
                    if changed==6:
                        break
            if not changed:
                break
            continue
        current-=saving
        if current<best_cost-1e-7:
            best_cost=current
            best=order.copy()
    return best,best_cost


def _merge(pieces,cost):
    """Join two open/cyclic factor pieces at their best pair of metric edges."""
    while len(pieces)>1:
        best=None
        for i,p in enumerate(pieces):
            q=np.roll(p,-1)
            for j in range(i):
                a=pieces[j]
                b=np.roll(a,-1)
                credit=cost[p,q][:,None]+cost[a,b][None,:]
                forward=cost[np.ix_(p,a)]+cost[np.ix_(q,b)]-credit
                backward=cost[np.ix_(p,b)]+cost[np.ix_(q,a)]-credit
                matrix=np.minimum(forward,backward)
                x,y=np.unravel_index(matrix.argmin(),matrix.shape)
                delta=float(matrix[x,y])
                if best is None or delta<best[0]:
                    best=delta,i,j,int(x),int(y),forward[x,y]<=backward[x,y]
        _,i,j,x,y,flip=best
        p=np.roll(pieces[i],-x-1)
        a=np.roll(pieces[j],-y-1)
        pieces[j]=np.r_[p,a[::-1] if flip else a]
        pieces.pop(i)
    return pieces[0]


def metric_trails(sim,paths,*,seed=0,toll=5.,rounds=110,open_routes=False,three_opt=0):
    mm=sim.mm
    nodes=sorted(mm.G)
    ix={u:i for i,u in enumerate(nodes)}
    owned=sim.s.occupied_tiles
    target={u for p in paths for u in p}
    required={u for u in target if u not in owned}
    pieces=[np.array([ix[u] for u in p if u not in owned],dtype=np.int32)
            for p in paths if any(u not in owned for u in p)]
    for team in sim.s.teams:
        if team.tile_id not in target:
            pieces.append(np.array([ix[team.tile_id]],dtype=np.int32))
            target.add(team.tile_id)
    from solver.sweep.stitch import redundant_portals
    step=sim.eng._bagua_move_occ
    rho=mm.marginal_ev_cutoff
    redundant=redundant_portals(mm, owned)
    fee=np.array([step if u in owned or u in target else
                  (mm.post_cost[u]*3.0 if u in redundant else
                   toll+max(0., mm.post_cost[u]-mm.base_exp[u]/rho)) for u in nodes])
    distance,prev=_distances(mm,nodes,ix,fee)
    penalty=np.maximum(0.,distance-fee[None,:])
    cost=np.ascontiguousarray(.5*(penalty+penalty.T))
    np.fill_diagonal(cost,0.)
    order=_merge(pieces,cost)
    before=float(cost[np.roll(order,1),order].sum())
    order,score=_improve(order,cost,rounds,seed+29)
    if three_opt and len(order)>10:
        from solver.sweep.three_opt import improve
        nearest=np.argsort(cost[np.ix_(order,order)],axis=1,kind="stable")[:,:min(12,len(order))]
        near=np.zeros((len(cost),nearest.shape[1]),dtype=np.int32)
        near[order]=order[nearest]
        order,score=improve(order,cost,near,three_opt,seed+197)
    if open_routes:
        from solver.macro.vehicles import open_trails
        trails,details=open_trails(sim,order,cost,prev,nodes,ix,seed)
        return trails,{**details,"tour_metric_before":before,"tour_metric_after":float(score),"tile_targets":len(required)}
    cycle=[]
    for src,dst in zip(np.roll(order,1),order):
        j=dst
        path=[]
        while j!=src:
            path.append(nodes[j])
            j=int(prev[src,j])
        cycle.extend(reversed(path))
    seen=Counter(cycle)
    changed=True
    while changed:
        changed=False
        for i,b in enumerate(cycle):
            a,c=cycle[i-1],cycle[(i+1)%len(cycle)]
            if (b in owned or seen[b]>1) and (c in mm.G[a] or mm.portals.get(a)==c):
                cycle.pop(i)
                seen[b]-=1
                changed=True
                break
    if not required<=set(cycle):
        raise ValueError("Metric refinement lost a required occupation")
    trails,entry=_split(sim,cycle,nodes,ix,seed)
    return trails,{"tour_metric_before":before,"tour_metric_after":float(score),
                   "tile_targets":len(required),"walk_length":len(cycle),"entry_metric":entry}
