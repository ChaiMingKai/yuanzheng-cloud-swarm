"""Reprice optional bridges by their actual multiplicity on three open sweeps."""
from collections import Counter
from collections import deque

import numpy as np
from numba import njit

from solver.opening.corridor_routing import _length
from solver.sweep.euler import _distances
from solver.sweep.stitch import projected_cost
from solver.macro.wings import high_tiles


@njit(cache=False)
def _open_end_polish(best,cost,starts,ends,ap,cap):
    """Deterministically relocate dead-end blocks to open route ends (zero return cost)."""
    n=len(best)
    k=len(starts)
    best=best.copy()
    best_cost=_length(best,cost,starts,ends,ap,cap,45.)
    lo=np.zeros(k,np.int64)
    hi=np.zeros(k,np.int64)
    team_ap=np.zeros(k,np.float64)
    for _pass in range(6):
        t=0
        lo[0]=0
        team_ap[:]=0.
        for i in range(n):
            if best[i]<0:
                hi[t]=i
                t+=1
                if t<k:
                    lo[t]=i+1
            else:
                team_ap[t]+=ap[best[i]]
        hi[t]=n
        if t!=k-1:
            break
        improved=False
        for t_src in range(k):
            seg_len=hi[t_src]-lo[t_src]
            if seg_len<=0:
                continue
            max_sz=min(10,seg_len)
            for size in range(1,max_sz+1):
                for l in range(lo[t_src],hi[t_src]-size+1):
                    r=l+size
                    prev_u=starts[t_src] if l==lo[t_src] else best[l-1]
                    next_u=ends[t_src] if r==hi[t_src] else best[r]
                    b0=best[l]
                    b1=best[r-1]
                    rem_gain=cost[prev_u,b0]+cost[b1,next_u]-cost[prev_u,next_u]
                    if rem_gain<=.5 and team_ap[t_src]<=cap[t_src] and r<hi[t_src]:
                        continue
                    for t_dst in range(k):
                        if t_dst==t_src and r==hi[t_src] and size==1:
                            continue
                        for rev in range(2):
                            if rev==1 and size==1:
                                continue
                            # Quick lower-bound screen when staying on same team
                            if t_dst==t_src and r<hi[t_src]:
                                end_u=best[hi[t_src]-1]
                                entry=b1 if rev==1 else b0
                                if cost[end_u,entry]>=rem_gain-1e-6:
                                    continue
                            trial=np.empty(n,np.int64)
                            pos=0
                            ins_pos=hi[t_dst]
                            if t_dst==t_src and r==hi[t_src]:
                                for i in range(l):
                                    trial[pos]=best[i];pos+=1
                                if rev==1:
                                    for i in range(r-1,l-1,-1):
                                        trial[pos]=best[i];pos+=1
                                else:
                                    for i in range(l,r):
                                        trial[pos]=best[i];pos+=1
                                for i in range(r,n):
                                    trial[pos]=best[i];pos+=1
                            else:
                                for i in range(n):
                                    if i==ins_pos:
                                        if rev==1:
                                            for j in range(r-1,l-1,-1):
                                                trial[pos]=best[j];pos+=1
                                        else:
                                            for j in range(l,r):
                                                trial[pos]=best[j];pos+=1
                                    if l<=i<r:
                                        continue
                                    trial[pos]=best[i];pos+=1
                                if ins_pos==n:
                                    if rev==1:
                                        for j in range(r-1,l-1,-1):
                                            trial[pos]=best[j];pos+=1
                                    else:
                                        for j in range(l,r):
                                            trial[pos]=best[j];pos+=1
                            alt=_length(trial,cost,starts,ends,ap,cap,45.)
                            if alt<best_cost-1e-6:
                                best=trial
                                best_cost=alt
                                improved=True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return best,best_cost


@njit(cache=False)
def _guided(initial,cost,near,starts,ends,ap,cap,seed):
    np.random.seed(seed)
    best=initial.copy()
    n=len(best)
    where=np.zeros(len(cost),np.int64)
    best_cost=_length(best,cost,starts,ends,ap,cap,45.)
    for epoch in range(6):
        order=best.copy()
        value=best_cost
        for i in range(n):
            if order[i]>=0:
                where[order[i]]=i
        for iteration in range(15000):
            a=np.random.randint(n)
            if order[a]<0:
                continue
            if np.random.random()<.6:
                # Select a bad transfer from a small random sample. More
                # expensive links receive more geographic reconnection trials.
                credit=-1.
                for _ in range(8):
                    i=np.random.randint(n-1)
                    if order[i]>=0 and order[i+1]>=0:
                        val=cost[order[i],order[i+1]]
                        if val>credit:
                            a,credit=i,val
            u=order[a]
            if np.random.random()<.92:
                b=where[near[u,np.random.randint(near.shape[1])]]
            else:
                b=np.random.randint(n)
            if b==a or order[b]<0:
                continue
            trial=order.copy()
            l,h=min(a,b),max(a,b)
            method=np.random.randint(4)
            if method==0:
                trial[l+1:h+1]=order[l+1:h+1][::-1]
            elif method==1:
                trial[l:h]=order[l:h][::-1]
            else:
                size=min(np.random.randint(1,10),n-b)
                if b<=a<b+size:
                    continue
                block=order[b:b+size].copy()
                if method==3:
                    block=block[::-1]
                if b>a:
                    trial[a+1+size:b+size]=order[a+1:b]
                    trial[a+1:a+1+size]=block
                else:
                    trial[b:a+1-size]=order[b+size:a+1]
                    trial[a+1-size:a+1]=block
            alt=_length(trial,cost,starts,ends,ap,cap,45.)
            temp=.07+(3.+epoch*.45)*(1-iteration/15000)**2
            if alt<value or np.random.random()<np.exp(min(0.,(value-alt)/temp)):
                order=trial
                value=alt
                for i in range(n):
                    if order[i]>=0:
                        where[order[i]]=i
                if value<best_cost:
                    best_cost=value
                    best=trial.copy()
        best,best_cost=_open_end_polish(best,cost,starts,ends,ap,cap)
    return best


def refit_sweep(sim,trails,seed,rounds=2):
    mm=sim.mm
    mandatory=high_tiles(mm,occupied=sim.s.occupied_tiles)-sim.s.occupied_tiles
    nodes=sorted(mm.G)
    ix={u:i for i,u in enumerate(nodes)}
    teams=sorted(trails)
    def objective(paths):
        fresh={v for p in paths.values() for v in p}-sim.s.occupied_tiles
        paid=projected_cost(sim,paths)
        budget=sim.s.food+(mm.season_days-sim.s.day)*mm.d.level_row(sim.s.level)["daily_food"]
        return paid-sum(mm.base_exp[v] for v in fresh)/mm.marginal_ev_cutoff+max(0,paid-budget)*.65
    best=trails
    value=objective(best)
    universe=sorted(mandatory)
    if len(universe)<4:
        return best
    compact={u:i for i,u in enumerate(universe)}
    sites=universe+[sim.s.team(t).tile_id for t in teams]
    origin=np.arange(len(universe),len(sites))
    ends=np.full(3,len(sites),np.int64)
    ap=np.array([int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0) for u in sites])
    capacity=np.array([sim.team_ap_avail(t)+(mm.season_days-sim.s.day)*mm.d.season["daily_action_recovery"]
                       for t in teams])
    capacity=(capacity*len(mandatory)/max(len(mandatory),sum(len(set(p)-sim.s.occupied_tiles) for p in best.values()))).astype(np.int64)
    selected=np.array([ix[u] for u in sites])
    rng=np.random.default_rng(seed)
    from solver.sweep.stitch import redundant_portals
    redundant=redundant_portals(mm, sim.s.occupied_tiles)
    for epoch in range(rounds):
        counts=Counter(u for p in best.values() for u in p[1:])
        walk=sim.eng._bagua_move_occ
        fees=[]
        for u in nodes:
            if u in sim.s.occupied_tiles or u in mandatory:
                fees.append(walk)
            elif u in redundant:
                fees.append(mm.post_cost[u]*3.0)
            else:
                activation=max(0.,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff)+(1.8+epoch)*mm.post_cost[u]/140.
                fees.append(max(.1,walk+(activation-walk)/max(1,counts[u])))
        fee=np.array(fees)
        distances,prev=_distances(mm,nodes,ix,fee)
        d=np.maximum(0.,distances[np.ix_(selected,selected)]-fee[selected][None,:])
        cost=np.zeros((len(sites)+1,len(sites)+1))
        cost[:-1,:-1]=(d+d.T)*.5
        within=cost[:len(universe),:len(universe)].copy()
        within+=rng.uniform(0.,.03,within.shape)
        np.fill_diagonal(within,np.inf)
        near=np.argsort(within,axis=1)[:,:min(24,len(universe)-1)]
        order=[]
        seen=set()
        for t in teams:
            for u in best[t]:
                if u in mandatory and u not in seen:
                    order.append(compact[u])
                    seen.add(u)
            order.append(-1)
        if seen!=mandatory:
            return best
        seq=_guided(np.array(order[:-1]),cost,near,origin,ends,ap,capacity,seed+127*epoch)
        new={t:[sim.s.team(t).tile_id] for t in teams}
        crew=0
        for j in seq:
            if j<0:
                crew+=1
                continue
            p=new[teams[crew]]
            a,b=ix[p[-1]],ix[universe[j]]
            back=[]
            while a!=b:
                back.append(nodes[b])
                b=int(prev[a,b])
                if b<0:
                    raise ValueError("Sweep repair selected an unreachable target")
            p.extend(reversed(back))
        score=objective(new)
        if score<value:
            best,value=new,score
    return best


def realized_trails(start,final):
    """Expand the engine's paid shortcuts at their time of use, including final-day captures."""
    mm=start.mm
    owned=set(start.s.occupied_tiles)
    trails={t.team_id:[t.tile_id] for t in start.s.teams}
    for line in final.lines[len(start.lines):]:
        p=line.split()
        if not p or p[0] not in ('MOVE','TELEPORT','SCROLL_TELEPORT','OCCUPY','TRAIN','TRADE'):
            continue
        t,u=int(p[1][1:]),int(p[2])
        trail=trails[t]
        src=trail[-1]
        if p[0] in ('OCCUPY','TRAIN','TRADE'):
            owned.add(u)
        elif p[0]=='TELEPORT':
            if mm.portals.get(src)!=u:
                return None
            trail.append(u)
            if start.eng.policy.fixed_teleport.activates_near_endpoint_as_occupied:
                owned.add(src)
            if start.eng.policy.fixed_teleport.activates_remote_endpoint_as_occupied:
                owned.add(u)
        elif p[0]=='SCROLL_TELEPORT':
            # A nonlocal flight has no physical edge for an ear to replace.
            return None
        elif src!=u:
            if u in mm.G[src]:
                trail.append(u)
                continue
            parent={src:None}
            q=deque([src])
            while q and u not in parent:
                a=q.popleft()
                for b in mm.G[a]:
                    if b not in parent and (b in owned or b==u):
                        parent[b]=a
                        q.append(b)
            if u not in parent:
                return None
            path=[]
            v=u
            while v!=src:
                path.append(v)
                v=parent[v]
            trail.extend(reversed(path))
    return trails if owned==final.s.occupied_tiles else None
