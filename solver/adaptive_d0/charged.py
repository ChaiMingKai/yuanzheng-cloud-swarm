"""Optimize charged ownership along with the post-award physical circuit.

A finite counter travels on every used arc and is reset at the next crew origin.
The model predicts priority of shared visits via the principal copy. Re-execution
retains the real game rule: the first actual claimant consumes the charge.
"""
from __future__ import annotations
from time import perf_counter
from collections import Counter,defaultdict
from random import Random
from solver.alternative.fourth_circuit import circuit,dispatch,report
from solver.alternative.recombine import hot_spots,materialize,value
from solver.sweep.stitch import projected_cost,sweep_ap_room
from solver.sweep.global_milp import remaining_food
from solver.sweep.sweep_pricing import realized_trails

def flow(model,base,segments,sources,copies,edges,included,original):
    m=base.mm
    depots=set(sources.values())
    active={u:ids[0] for u,ids in copies.items()}
    before={};after={}
    cap={t:base.team_wm_remaining(t) for t in sources}
    maxq=max(cap.values(),default=0)
    if not maxq:return 0
    percent=base.eng._war_merit_percent
    old=base.s.occupied_tiles
    reward=[];charge={}
    amount={}
    for t,v in sources.items():after[v]=cap[t]
    for j in included:
        distinct=tuple(dict.fromkeys(u for u in segments[j] if u not in old and u not in m.portals and active.get(u,j)==j))
        bonus=[m.base_exp[u]*percent//100 for u in distinct[:maxq]]
        amount[j]=bonus
    # Avoid assigning credit to a segment that cannot be reached with charges.
    graph=defaultdict(set)
    for i,j in edges:
        if j not in depots:graph[i].add(j)
    maxin=defaultdict(int)
    work=[(s,cap[t])for t,s in sources.items() if cap[t]]
    while work:
        i,n=work.pop()
        for j in graph[i]:
            if n>maxin[j]:
                maxin[j]=n
                if n>len(amount[j]):work.append((j,n-len(amount[j])))
    current=0;start={}
    for t,row in original.items():
        q=cap[t]
        for i in row[1:]:
            start[i]=q
            current+=sum(amount[i][:q])
            q=max(0,q-len(amount[i]))
    for j in included:
        k=maxin[j]
        if not k:
            before[j]=after[j]=0
            continue
        n=before[j]=model.new_int_var(0,k,"")
        model.add_hint(n,min(k,start.get(j,0)))
        model.add(n<=k*included[j])
        prices=amount[j][:k]
        if not prices:
            after[j]=n;continue
        live=model.new_bool_var("")
        model.add_hint(live,int(start.get(j,0)>0))
        model.add(n>=live);model.add(n<=k*live)
        reward.append(prices[0]*live)
        for c,bonus in enumerate(prices[1:],2):
            valid=model.new_bool_var("")
            model.add_hint(valid,int(start.get(j,0)>=c))
            model.add(n>=c).only_enforce_if(valid)
            model.add(n<c).only_enforce_if(~valid)
            reward.append(bonus*valid)
        if k<=len(prices):after[j]=0
        elif len(prices)==1:after[j]=n-live
        else:
            out=after[j]=model.new_int_var(0,k-len(prices),"")
            model.add_max_equality(out,[0,n-len(prices)])
            model.add_hint(out,max(0,start.get(j,0)-len(prices)))
    for (i,j),x in edges.items():
        if j in depots:continue
        if type(before[j]) is int and type(after[i]) is int:continue
        model.add(before[j]==after[i]).only_enforce_if(x)
    return sum(reward)-current

def zones(base,paths,k,rng):
    m=base.mm; spots=hot_spots(base,paths)
    starts={paths[t][0] for t in paths if base.team_wm_remaining(t)}
    if not starts:return set()
    region=set(starts)
    for t,p in paths.items():
        if base.team_wm_remaining(t):
            region.update(p[:base.team_wm_remaining(t)+rng.choice([1,2,3,6])])
    center=set(region)
    if k%7==2:region.update(p[-1] for p in paths.values())
    if k%7==3:
        for u in sorted(spots,key=lambda u:-spots[u])[:8]:region.add(u)
    if k%7 in (1,4,5):
        region.update(rng.sample(sorted(spots),min(len(spots),rng.randint(1,5))))
    for _ in range(rng.choice((1,2,2,3))):
        region.update({v for u in region for v in m.G[u]})
    for _ in range(rng.choice((1,2,3,4,5))):
        center.update({v for u in center for v in m.G[u]})
    region.update(center)
    if k%11==10:
        region.update({u for p in paths.values() for u in p[1:] if u in spots})
    return region

def search(base,best,paths,args,deadline,log):
    rng=Random(args['seed']);rows=[];stats=Counter();seen=set()
    ref=paths;original=best;rank=lambda x:(x.pure_exp(),x.s.food,-x.total_otm)
    active={t:base.team_wm_remaining(t) for t in paths}
    log('unspent',active,report(base,paths))
    if not any(active.values()):return best,dict(skip='no charges')
    for k in range(200):
        if perf_counter()>deadline-3:break
        tic=perf_counter()
        if k%4==0:paths=ref
        zone=zones(base,paths,k,rng)
        stats['models']+=1
        hard=k%5 in (0,1,3)
        timeout=min(deadline-perf_counter()-1,max(1.7,min(13.0,len(zone)*.035)))
        if timeout<=.1:break
        q,detail=circuit(base,paths,zone,rng.randrange(100000000),timeout,budget=hard,
                         duplicates=k%4!=1,free_ends=k%6!=3,use_caps=k%3!=2,
                         explore=rng.randint(1,4) if k%5==4 else 0,
                         reward_model=flow if not args.get('control') else None)
        stats[detail.get('status',detail.get('reason','unknown'))]+=1
        if k%4==0:log('zone',k,len(zone),dict(stats),round(perf_counter()-tic,2))
        if not q:continue
        key=tuple(tuple(p) for t,p in sorted(q.items()))
        if key in seen:continue
        seen.add(key);stats['proposed']+=1
        if min(sweep_ap_room(base,q).values())<-2:continue
        slack=remaining_food(base)-projected_cost(base,q)
        if slack>=0 and slack<=160:
            cand,st=materialize(base,q,k)
            stats['direct']+=1
        elif perf_counter()<deadline-4:
            cand,st=dispatch(base,best,q,args['seed']+k,log)
            stats['dispatch']+=1
        else:break
        desc=[k,len(zone),hard,detail.get('objective'),slack,cand.pure_exp(),cand.s.food,cand.wm_gained,cand.total_otm,round(perf_counter()-tic,3)]
        rows.append(desc)
        if len(rows)%3==1 or rank(cand)>rank(best):log('live',desc)
        if rank(cand)>rank(best):
            best=cand;log.offer(best,'charged')
            ref=realized_trails(base,best) or ref
            paths=ref
        elif slack>=-100 and k%4!=3:paths=q
    return best,dict(rows=rows,stats=dict(stats),unique=len(seen),initial=original.pure_exp())

