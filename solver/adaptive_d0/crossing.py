"""Reconstruct a region between observed gate crossings with a movable discount cut.

This model retains a single visiting team, with two walks linked by a shared
end vertex. The exterior and other teams remain available for rescheduling.
"""
from __future__ import annotations
from collections import Counter
from random import Random
from time import perf_counter
import networkx as nx
from solver.opening.island_circuits import Walk,flag,variable_stop,corridor
from solver.macro.commodity import LinearSolution
from solver.alternative.fourth import cp
from .rebuild import Visit,play,extract
from .calendar import day_beam,remaining,finish

def domains(m,paths,*,later=False):
    for t,p in paths.items():
        ports=[i for i,v in enumerate(p) if v.portal]
        for a,b in zip(ports,ports[1:]):
            start=p[a].u;last=m.portals[p[b].u]
            area=set(m.bfs_dist(start))
            if last not in area or last==start:continue
            obs=set(v.u for v in p[a+1:b])
            if not obs or not (obs&m.badge_set):continue
            blocked=set(dict(m.supply_towers+m.wm_towers+m.swift_towers))|set(m.trainings)
            if obs&blocked:continue
            if any(v.fly or v.portal for v in p[a+1:b]):continue
            shared=[v for h,q in paths.items() if h!=t for v in q if v.u in area]
            if shared and (not later or min(v.line for v in shared)<=p[b].line):continue
            if later:
                # A later independent entry can have a different owner. Leave its
                # first claims untouched, reuse of today's cells is checked live.
                area=area-{v.u for v in shared+p[b+1:] if not v.portal}
                if not obs<=area:continue
            region=area-blocked-(set(m.portals)-{start,last})
            if len(region)>650:
                region=corridor(m.G.subgraph(region),{start,last}|(obs&(m.badge_set|set(m.camps))),extra=8)|obs
            if len(region)>650:continue
            yield t,a,b,start,last,region,obs

def joint(m,spec,rng,num,deadline,log):
    t,a,b,start,last,region,obs=spec
    badges=obs&m.badge_set
    bonus=set(m.camps)&region
    # Sample different mandatory sets only in this neighborhood.
    targets=(bonus&obs) if num%7 else {u for u in bonus if rng.random()>.35}
    market=set(m.merchants)&region
    graph=nx.Graph(m.G.subgraph(region))
    if not nx.is_connected(graph):
        vertices=nx.node_connected_component(graph,start)
        if not (badges|targets|{last})<=vertices:return
        graph=nx.Graph(graph.subgraph(vertices))
    model=cp.CpModel()
    if num%3==0:
        middle=(set(graph)-{start,last}) & badges
    elif num%3==1:
        middle=badges | {v for u in badges for v in graph[u]}
    else:middle=set(graph)-{start,last}
    if not middle:return
    join=variable_stop(model,middle)
    pre=Walk.make(model,graph,{start:1},join,badges,start)
    post=Walk.make(model,graph,join,{last:1},{last},last)
    model.add(pre.count[last]==0)
    model.add(post.count[start]==0)
    advance=max(.0,rng.uniform(-3.5,9))
    retreat=rng.uniform(-1.5,3.5)
    reward=rng.uniform(.65,1.7)
    rho=m.marginal_ev_cutoff
    objective=[]
    for u in sorted(graph):
        if u in (start,last):continue
        x,y=pre.on[u],post.on[u]
        taken=flag(model,[x,y])
        if u in targets:model.add(taken==1)
        if u in bonus:
            prize=m.eng.camp_food(m.s2_end) or 0
            extra=(m.eng.camp_food(m.s1_end) or 0)-prize
            objective.append(-float(prize-m.post_cost[u])*taken-extra*float(reward)*x)
        else:
            surplus=m.base_exp[u]/rho-m.post_cost[u]
            if u not in market:
                surplus=min(surplus,0)
            else:
                surplus*=reward
            objective.append(-float(surplus)*taken)
        # Pre arrivals pay the fresh tax once. A known tile is paid only as transit.
        before=pre.count[u]-x
        after=post.count[u]+x-taken
        objective.extend([x*float(m.pre_tax[u]+advance+rng.uniform(-.5,.5)),
                          before*float(m.eng._move_occupied),
                          after*float(m.eng._bagua_move_occ),
                          taken*(retreat+rng.uniform(-1.,1.))])
        if u in market or u in bonus:
            for arm in (pre,post):
                for depth in (0,2,5,8,12):
                    side=set(nx.single_source_shortest_path_length(graph,u,cutoff=depth))
                    if arm.root not in side:arm.cut(model,side,u)
    model.minimize(sum(objective))
    seed=rng.randrange(1,1<<29);cut=0
    for j in range(32):
        left=deadline-perf_counter()
        if left<.25:return
        lp=LinearSolution(min(12,left),seed+j)
        status=lp.solve(model)
        if status not in (cp.FEASIBLE,cp.OPTIMAL):
            log('model',num,j,lp.status_name(status))
            return
        x,n=pre.decode(model,lp)
        y,o=post.decode(model,lp)
        cut+=n+o
        if x and y:
            return x,y,dict(status=lp.status_name(status),cuts=cut,objective=round(lp.objective_value,2),n=[len(x),len(y)],end=x[-1])
        if not n+o:return

def reshape(m,paths,spec,first,second):
    t,a,b,start,last,_,obs=spec
    p=paths[t]
    phase=max(i for i,v in enumerate(p[:b]) if v.u in m.badge_set)
    new=p[:a+1]
    visited={start,last}
    marks=[]
    for road,lo,hi in [(first,a,phase),(second,phase,b-1)]:
        claims=[]
        for u in road:
            if u not in visited:
                claims.append(u);visited.add(u)
        for j,u in enumerate(claims):
            prior=p[min(hi,lo+1+int((hi-lo)*j/max(1,len(claims))))]
            new.append(Visit(u,prior.line,prior.day))
        marks.append(len(claims))
    return {**paths,t:new+p[b:]},marks

def optimize(base,paths,original,args,log,deadline):
    rng=Random(args['seed'])
    m=base.mm
    specs=list(domains(m,paths))
    log('districts',[(t,a,b,len(region)) for t,a,b,_,_,region,obs in specs])
    if not specs:return {'skip':'no isolated leg'}
    seen=set();rows=[];nums=Counter();winner=original
    predicted=-1;begin=perf_counter()
    for k in range(85):
        if perf_counter()+3>=deadline:break
        spec=rng.choice(specs)
        ans=joint(m,spec,rng,k,min(deadline-1,perf_counter()+args.get('model_s',17)),log)
        nums['models']+=1
        if not ans:continue
        x,y,info=ans
        routes,marks=reshape(m,paths,spec,x,y)
        key=tuple(v.u for v in routes[spec[0]])
        if key in seen:continue
        seen.add(key)
        log('circuit',k,info,marks)
        attempts=[('elastic',base,routes),('original',base,routes)]
        if args.get('beam',True) and perf_counter()+5<deadline:
            beam,detail=day_beam(base,routes,min(m.playable_days,m.s2_end+1),min(deadline-1,perf_counter()+10),rng,width=3,tilt=k)
            nums.update(detail)
            for val,s,cur in beam[:2]:
                attempts.append(('original',s,remaining(s,routes,cur)))
        for order,s,q in attempts:
            if perf_counter()+1>=deadline:break
            z,r=finish(s,q,order,deadline,k)
            if not z:
                nums['blocked']+=1;continue
            row=[k,s.s.day,order,z.bagua_day,z.camp_food_gained,z.total_otm,z.wm_gained,z.pure_exp(),z.s.food,r['left']]
            log('live',row);rows.append([row,info])
            if z.pure_exp()>predicted:
                predicted=z.pure_exp();log.offer(z,'two-period')
            if z.pure_exp()>winner.pure_exp():winner=z
    return dict(initial=original.pure_exp(),high=predicted,rows=rows,stats=dict(nums),unique=len(seen),runtime=perf_counter()-begin)

