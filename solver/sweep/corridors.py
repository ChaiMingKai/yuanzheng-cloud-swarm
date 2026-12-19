"""Reprice paid sweep transfers against unused tiles and the shared food budget."""
from collections import Counter
from heapq import heappop, heappush
from itertools import pairwise
from math import inf
import random

from solver.sweep.stitch import projected_cost


def smooth_trails(sim,trails,*,seed=0,reserve=600,passes=5):
    from solver.macro.wings import high_tiles
    mm=sim.mm
    old=sim.s.occupied_tiles
    rho=mm.marginal_ev_cutoff
    step=sim.eng._bagua_move_occ
    portals=mm.portals
    future=(sim.s.food+(mm.season_days-sim.s.day)*mm.d.level_row(sim.s.level)["daily_food"]-reserve)
    required=(high_tiles(mm,occupied=old)|{u for u in mm.G if mm.d.tiles[u].type in (305,306)})-old
    counts=Counter(u for route in trails.values() for u in route[1:])
    covered=required & counts.keys()
    price={u:max(0.,mm.post_cost[u]-mm.base_exp[u]/rho) for u in mm.G}
    rng=random.Random(seed)
    changes=0
    start=projected_cost(sim,trails)
    def cost_of_path(points,previous,fee):
        seen=set()
        spent=0.
        for u in points:
            if portals.get(previous)!=u:
                spent+=step if u in old or counts[u] or u in seen else fee+price[u]
            seen.add(u)
            previous=u
        return spent
    def segment(a,b,fee,bound):
        heap=[(0.,a)]
        parent={}
        dist={a:0.}
        while heap:
            d,u=heappop(heap)
            if d!=dist[u]:
                continue
            if u==b:
                out=[]
                while u!=a:
                    out.append(u)
                    u=parent[u]
                return out[::-1]
            if d>bound+.01:
                break
            for v in mm.G[u]:
                weight=step if v in old or counts[v] else price[v]+fee
                z=d+weight+.002
                if z<dist.get(v,inf) and z<=bound+.02:
                    dist[v]=z
                    parent[v]=u
                    heappush(heap,(z,v))
            v=portals.get(u)
            if v is not None and d+.002<dist.get(v,inf):
                dist[v]=d+.002
                parent[v]=u
                heappush(heap,(d+.002,v))
        return None
    def attempt(p,lo,hi,fee):
        nonlocal changes
        original=p[lo+1:hi+1]
        if not original:
            return
        counts.subtract(original)
        anchors=[u for u in dict.fromkeys(original[:-1]) if u in required and not counts[u] and u!=p[hi]]
        original_price=cost_of_path(original,p[lo],fee)
        best=original
        best_key=(original_price,len(original))
        orders=[anchors]
        if 1<len(anchors)<=4:
            orders.append(anchors[::-1])
        for order in orders:
            candidate=[]
            a=p[lo]
            for b in [*order,p[hi]]:
                s=segment(a,b,fee,original_price)
                if s is None:
                    break
                candidate.extend(s)
                a=b
            else:
                if candidate or p[lo]==p[hi]:
                    value=(cost_of_path(candidate,p[lo],fee),len(candidate))
                    if value<best_key:
                        best,best_key=candidate,value
        counts.update(best)
        if best!=original:
            p[lo+1:hi+1]=best
            changes+=1
    for turn in range(passes):
        initial_changes=changes
        for t,p in trails.items():
            # Half-overlapping neighborhoods permit a later pass to move an
            # exit through a different side of the same cluster.
            indexes=list(range(len(p)-2,0,-1))
            span=(4,8,13,19,24)[turn%5]
            for i in indexes:
                if i>=len(p)-1:
                    continue
                u=p[i]
                if u not in old and counts[u]==1 and price[u]<3.:
                    continue
                lo=max(0,i-rng.randint(1,span))
                hi=min(len(p)-1,i+rng.randint(1,span))
                # Price paths against the global capture budget. A path
                # through unowned marginal cells can spend a lot of food on
                # its own, while releasing a corresponding filler elsewhere.
                fee=(1.2,2.3,3.8,1.7,4.5)[(seed+turn)%5]
                if projected_cost(sim,trails)>future+1300:
                    fee+=3.
                attempt(p,lo,hi,fee)
        if changes==initial_changes and turn>=2:
            break
    remaining={u for p in trails.values() for u in p[1:]}
    if not covered<=remaining:
        raise ValueError("Corridor repricing lost a required visit")
    for p in trails.values():
        if any(v not in mm.G[u] and portals.get(u)!=v for u,v in pairwise(p)):
            raise ValueError("Disconnected physical sweep trail")
    return {"exchanges":changes,"initial_food":start,"final_food":projected_cost(sim,trails)}
