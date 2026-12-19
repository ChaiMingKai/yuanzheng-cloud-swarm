"""Two walks for one live crossing, seeded with the actually paid paths.

Use local edge fixings away from the sampled region, seeded connectivity cuts
and a sparse penalty for transporting too many new claims before a price cliff.
None of these constraints are part of the rules. The direct branch is separate.
"""
from __future__ import annotations
from collections import Counter
from time import perf_counter
from random import Random
from itertools import pairwise
import networkx as nx
from .crossing import Walk,cp,domains,reshape
from .calendar import finish,day_beam,remaining
from .rebuild import play,extract,Visit
from solver.opening.island_circuits import flag,variable_stop

def expand(m,paths,spec):
    t,a,b,start,last,area,obs=spec
    road=paths[t]
    sep=max(j for j in range(a,b) if road[j].u in m.badge_set)
    x=[start];seen={start}
    for i in range(a+1,b+1):
        u=road[i].u if i<b else last
        if u not in area:return None
        if u in m.G[x[-1]]:x.append(u)
        else:
            try:foot=nx.shortest_path(m.G.subgraph(seen|{u}),x[-1],u)
            except nx.NetworkXNoPath:return None
            x+=foot[1:]
        seen.add(u)
        if i==sep:cut=len(x)
    return x[:cut],x[cut-1:]

def hint_walk(model,w,path,variable):
    prior=Counter(path[1:]);present=set(path)
    pairs=Counter(frozenset(e) for e in pairwise(path))
    for e,v in w.edges.items():
        n=pairs[frozenset(e)]
        model.add_hint(v,min(n,2))
        if e[0] not in variable and e[1] not in variable and n<=2:model.add(v==n)
    for u in w.on:
        model.add_hint(w.on[u],int(u in present))
        model.add_hint(w.count[u],prior[u])

def solve(m,paths,spec,legs,rng,k,end,stats,log):
    t,a,b,start,last,area,original=spec
    L,R=legs
    if not L or not R:return
    graph=nx.Graph(m.G.subgraph(sorted(area)))
    badges=m.badge_set & set(area)
    shops=set(m.merchants)&area
    camps=set(m.camps)&area
    low=set(area)-set(L)-set(R)
    prev=set(L)|set(R)
    repeat=[u for u,n in Counter(L+R).items() if n>1]
    old=Counter(L+R[1:])
    # A movable handover and a fixed handover are separate neighborhoods.
    cells=set(area)
    if k%6:
        seeds=[rng.choice(sorted(prev))]
        if repeat and k%2:seeds.append(rng.choice(repeat))
        if low and k%4<2:seeds.append(rng.choice(sorted(low)))
        if k%4==3:seeds.extend([L[-1],rng.choice(L)])
        cells=set(seeds)
        for _ in range(rng.randint(3,7)):cells.update({v for u in cells for v in graph[u]})
    model=cp.CpModel()
    bridge={L[-1]}
    if k%4==3 or k%6==0:bridge.update((cells&badges)-{start,last})
    joint=variable_stop(model,bridge)
    for u,p in joint.items():model.add_hint(p,int(u==L[-1]))
    early=set(badges)
    late={last}
    if k%5!=2:
        early|=(set(L)&camps)
        late|=(set(R)&camps)
    if k%4<2:
        early|=shops&set(L)
        late|=shops&set(R)
    w=Walk.make(model,graph,{start:1},joint,early,start)
    v=Walk.make(model,graph,joint,{last:1},late,last)
    model.add(w.count[last]==0);model.add(v.count[start]==0)
    hint_walk(model,w,L,cells);hint_walk(model,v,R,cells)
    coef=100;obj=[];fresh=[];ap=[];first=[];pieces=[];fees=[];price=m.marginal_ev_cutoff
    fee1=m.eng._move_occupied;fee2=m.eng._bagua_move_occ
    for u in sorted(area):
        begin=int(u==start)
        active=flag(model,[w.on[u],v.on[u]])
        model.add_hint(active,int(u in prev))
        if u in (start,last):continue
        fresh.append(active);first.append(w.on[u])
        if u in badges: model.add(w.on[u]==1)
        # Ignore positive unvisited ordinary surplus only as a heuristic.
        loss=m.post_cost[u]-m.base_exp[u]/price
        if u in camps:
            loss-=m.eng.camp_food(m.s2_end) or 0
            obj.append(-coef*((m.eng.camp_food(m.s1_end) or 0)-(m.eng.camp_food(m.s2_end) or 0))*w.on[u])
        if u in shops and rng.random()<.12:loss*=rng.uniform(.3,1.5)
        if k%4==3 and u not in shops|camps|badges:loss+=rng.uniform(-2.8,2.8)
        obj.append(round(loss*coef)*active)
        extras=w.count[u]-w.on[u]
        other=v.count[u]+w.on[u]-active
        obj.extend([coef*m.pre_tax[u]*w.on[u],fee1*coef*extras,fee2*coef*other])
        fees.append(m.post_cost[u]*active+m.pre_tax[u]*w.on[u]+fee1*extras+fee2*other)
        ap.append(int(m.d.occupy_action_cost(m.d.tiles[u]).get('value') or 0)*w.on[u])
        if u in shops|camps and u in prev and k%6!=4:model.add(active==1)
    shift=rng.choice([-4,-2,-1,0,0,0,1,1,2,4])
    model.add(sum(fresh)<=len(original)+shift)
    model.add(sum(fresh)>=len(original)-rng.choice([5,8,14,22]))
    if k%3!=2:model.add(sum(first)<=len(set(L))-1+(1 if k%4 else 0))
    if k%5==3:
        # Longer detours may be useful after the cliff but scarce before it.
        obj.append(rng.randint(2,10)*coef*sum(fresh))
    elif k%5==4:obj.append(-coef*rng.randint(1,3)*sum(first))
    model.minimize(sum(obj))
    engine=cp.CpSolver()
    opt=engine.parameters;opt.num_workers=1;opt.linearization_level=2
    opt.random_seed=rng.randrange(1<<26);opt.cp_model_probing_level=0
    opt.max_presolve_iterations=1;opt.symmetry_level=0
    if k%3==0:opt.cp_model_presolve=False
    if k%5==1:opt.repair_hint=True;opt.hint_conflict_limit=120
    cuts=0
    for j in range(24):
        budget=end-perf_counter()
        if budget<.12:break
        opt.max_time_in_seconds=min(budget,max(.65,budget*.38))
        result=engine.solve(model)
        stats[engine.status_name(result)]+=1
        if result not in (cp.OPTIMAL,cp.FEASIBLE):break
        x,n=w.decode(model,engine);y,o=v.decode(model,engine)
        cuts+=n+o
        if x and y:
            stats['connected']+=1
            return x,y,dict(size=len(cells),cuts=cuts,aps=engine.value(sum(ap)),price=engine.objective_value/coef,
                            food=engine.value(sum(fees)),shift=shift,claims=engine.value(sum(fresh)))
        if not n+o:break
        stats['cuts']+=n+o

def optimize(base,paths,best,args,log,deadline):
    rng=Random(args['seed']);m=base.mm
    specs=list(domains(m,paths,later=True));stats=Counter();seen=set();rows=[]
    if not specs:return dict(skip='no two-port region')
    spec=max(specs,key=lambda p:len(p[-1]))
    initial=expand(m,paths,spec)
    if not initial:return dict(skip='no paid walk')
    log('expanded',spec[:5],len(spec[-2]),[len(w) for w in initial])
    active=initial;high=-1;top=None;liquid=0
    tic=perf_counter()
    for k in range(200):
        if perf_counter()+2>=deadline:break
        legs=initial if k%4==0 else active
        ans=solve(m,paths,spec,legs,rng,k,min(deadline-1,perf_counter()+args.get('model_s',13)),stats,log)
        if not k%3:log('warm',k,dict(stats),round(perf_counter()-tic,2))
        if not ans:continue
        x,y,info=ans
        q,marks=reshape(m,paths,spec,x,y)
        sig=tuple(v.u for v in q[spec[0]])
        if sig in seen:continue
        seen.add(sig)
        if k%5==2:active=(x,y)
        runs=[(base,q,'elastic')]
        if k%3==2:
            group,details=day_beam(base,q,min(m.s2_end+1,m.playable_days),min(deadline,perf_counter()+4.7),rng,width=3,tilt=k)
            runs.extend((z,remaining(z,q,c),'original') for _,z,c in group[:1])
        for b,p,mode in runs:
            if perf_counter()+.6>=deadline:break
            z,r=finish(b,p,mode,deadline,k)
            if not z:stats['blocked']+=1;continue
            value=z.pure_exp()
            row=[k,mode,marks,info,value,z.s.food,z.total_otm,z.camp_food_gained,z.bagua_day,r['left']]
            rows.append(row)
            if len(rows)%4==1 or value>=high:log('isle',*row)
            if (value,z.s.food)>(high,liquid):
                high=value;liquid=z.s.food;top=z;active=(x,y)
                log.offer(z,'joint island')
    return dict(initial=best.pure_exp(),high=high,unique=len(seen),stats=dict(stats),rows=rows)

