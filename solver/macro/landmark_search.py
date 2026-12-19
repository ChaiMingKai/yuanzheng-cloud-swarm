"""Improve the ordering and assignment of timed landmarks using live replay."""
from collections import Counter
from random import Random

import networkx as nx

from solver.sweep.global_milp import portfolio_estimate
from solver.macro.rethread import _landmarks, rethread


def search_landmarks(source,ledger,iterations,flavor=21):
    mm=source.mm
    setup=_landmarks(source,flavor>=24,flavor>=12)
    root,original,bagua_index,_=setup
    ids=[t.team_id for t in root.s.teams]
    start={t.team_id:t.tile_id for t in root.s.teams}
    original={t:list(original[t]) for t in ids}
    camps=set(mm.camps)
    supers=set(mm.wm_super_targets)
    strategic=set(dict(mm.wm_towers))|set(dict(mm.supply_towers))
    g=mm.G.copy()
    g.add_edges_from(mm.portal_pairs)
    goals={x[1] for a in original.values() for x in a}|set(start.values())
    dist={u:nx.single_source_shortest_path_length(g,u) for u in goals}
    rng=Random(3709+flavor)
    def signature(plan):
        return tuple(tuple(x[1] for x in plan[t]) for t in ids)
    def value(sim):
        # A partially harvested high-bonus package gives an overly optimistic
        # fractional relaxation. Price missing strategic and timed targets.
        missed=supers-sim.s.occupied_tiles
        est=portfolio_estimate(sim,ledger)
        penalty=sum(mm.wm_bonus[u] for u in missed)+100*len(camps-sim.s.occupied_tiles)
        penalty+=65*len(strategic-sim.s.occupied_tiles)
        pending_wm=sum(sim.team_wm_remaining(t) for t in ids)
        return est-penalty-3*pending_wm
    def proposals(plan):
        result=[]
        for t in ids:
            a=plan[t]
            for i,item in enumerate(a):
                u=item[1]
                if u not in camps|supers|strategic:
                    continue
                if flavor>=24 and item[0]<=bagua_index:
                    continue
                left=a[i-1][1] if i else start[t]
                right=a[i+1][1] if i+1<len(a) else None
                credit=dist[u][left]+(dist[u][right]-dist[left][right] if right is not None else 0)
                for h in ids:
                    b=a[:i]+a[i+1:] if h==t else plan[h]
                    if h!=t and u in strategic:
                        continue
                    for j in range(len(b)+1):
                        if h==t and i==j:
                            continue
                        prev=b[j-1] if j else None
                        nxt=b[j] if j<len(b) else None
                        rank=((prev[0]+nxt[0])*.5 if prev and nxt else
                              prev[0]+1 if prev else nxt[0]-1 if nxt else item[0])
                        if flavor>=24 and rank<=bagua_index:
                            continue
                        v=prev[1] if prev else start[h]
                        z=nxt[1] if nxt else None
                        if u in supers and not (nxt and nxt[2] or prev and (prev[2] or prev[1] in dict(mm.wm_towers))):
                            continue
                        if u in camps and nxt and (nxt[2] or nxt[3]):
                            continue
                        delta=dist[v][u]+(dist[u][z]-dist[v][z] if z is not None else 0)-credit
                        if u in camps:
                            delta+=.035*(rank-item[0])
                        quality=delta+rng.uniform(-12,12)
                        result.append((quality,t,i,h,j,rank))
        result.sort()
        for _,t,i,h,j,rank in result:
            new={t:list(v) for t,v in plan.items()}
            _,u,w,s=new[t].pop(i)
            new[h].insert(j,(rank,u,w,s))
            yield new
    candidates=[]
    seen={signature(original)}
    baseline=rethread(source,flavor,setup=setup,verbose=False)
    champion_score=value(baseline)
    winner=baseline
    champion=original
    def admit(score,plan):
        candidates.append([score,plan,proposals(plan),0])
        candidates.sort(key=lambda r:-r[0])
        del candidates[8:]
    admit(champion_score,original)
    for round_no in range(iterations):
        if not candidates:
            break
        coin=rng.random()
        which=0 if coin<.55 else min(len(candidates)-1,int(rng.expovariate(.7)))
        _,parent,generator,_=candidates[which]
        new=next((p for p in generator if signature(p) not in seen),None)
        if new is None:
            candidates.pop(which)
            continue
        seen.add(signature(new))
        sim=rethread(source,flavor,plan=new,setup=setup,verbose=False)
        score=value(sim)
        if score>champion_score+1e-7:
            champion_score,winner,champion=score,sim,new
            print("LANDMARK SEARCH",round_no+1,"rank",round(score,1),"day",sim.s.day,"wm",sim.wm_gained,
                  "camp",sim.camp_food_gained,"supply",sim.supply_saved,"otm",sim.total_otm,flush=True)
        if score>candidates[-1][0]+.2 or (len(candidates)<8 and score>champion_score-100):
            admit(score,new)
    return winner,{"evaluations":len(seen),"rank":champion_score,"flavor":flavor}
