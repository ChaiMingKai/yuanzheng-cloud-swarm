"""Paired connected path columns, with alternative early/late assignments.

A path's transit fee depends on the previous path. Keep the exact visited set
when pricing each pairing, including backward moves and a separately paid gate.
"""
from __future__ import annotations
from itertools import permutations, product
from random import Random
from time import perf_counter
from collections import Counter,defaultdict
import networkx as nx
from solver.opening.island_columns import lane
from .crossing import domains,reshape
from .calendar import day_beam,remaining,finish
from .rebuild import Visit,play,extract,polish,apply,offers,pack,dependencies

def paired(m,spec,rng,num,deadline,samples=65):
    t,a,b,start,last,area,obs=spec
    badges=set(m.badge_set)&area
    camps=set(m.camps)&area
    markets=set(m.merchants)&area
    early=nx.Graph(m.G.subgraph(area-{last}))
    late=nx.Graph(m.G.subgraph(area-{start}))
    rho=m.marginal_ev_cutoff
    def regret(u):
        if u in camps:return 0
        g=m.post_cost[u]-m.base_exp[u]/rho
        return g if u in markets else max(0.,g)
    prices={u:regret(u) for u in area}
    if not badges or len(badges)>6:return []
    pivot=sorted(badges,key=lambda x:-m.bfs_dist(start)[x])
    if num%4==0:cut=pivot[0]
    elif num%4==1:cut=rng.choice(pivot)
    elif num%4==2:cut=pivot[-1] if len(pivot)==1 else pivot[1]
    else:cut=rng.choice(sorted({x for u in pivot for x in m.G[u]}&area-{start,last}))
    if cut==start or cut==last:return []
    before={};after={}
    main=sorted(camps,key=m.bfs_dist(start).get)
    columns=[]
    left=sorted(markets)
    for i in range(samples):
        if perf_counter()>=deadline:break
        if i%5==0:
            prefix=set()
        elif i%5==1:
            prefix=set(main)
        elif i%5==2:
            prefix={x for x in main if rng.random()<.5}
        else:
            prefix=set(main[:1])
        known=[start]
        price={u:max(.03,1+rng.uniform(-1,1)*(i%11)*.095) for u in sorted(area)}
        tax=rng.uniform(.6,1.6)
        for u in markets:price[u]*=rng.choice([.01,.05,.3,1,1.5])
        ep=badges|prefix
        if i%3==0 and left:ep.add(rng.choice(left))
        if len(ep-{start,cut})>6:continue
        row=lane(early,start,cut,ep,lambda x,y,_:price[y]*max(.15,(m.pre_tax[y]*tax+prices[y])*.03),partial=i%2)
        if not row:continue
        pre=set(row);pre.discard(start)
        road=tuple(dict.fromkeys(row))
        base=sum(m.pre_tax[u]+prices[u] for u in pre)+(len(row)-1-len(pre))*m.eng._move_occupied
        if road not in before or base<before[road][0]:before[road]=(base,tuple(row),pre)
        points=camps-prefix
        if num%5==4 and rng.random()<.17:points={x for x in points if rng.random()>.5}
        if i%4 and left:points.update(rng.sample(left,min(len(left),rng.randint(1,3))))
        if len(points-{cut,last})>6:continue
        revive=rng.uniform(.3,2.2)
        trail=lane(late,cut,last,points,lambda x,y,_:price[y]*(revive if y in pre else 1),partial=i%3==2)
        if not trail:continue
        trail=tuple(trail);taken=set(trail)-{last}
        after[trail]=taken
    for (cost,x,pre),(y,active) in product(before.values(),after.items()):
        new=active-pre
        # The endpoint of each actual trip is its last fresh tile. Final reverse
        # moves absent from the serialized itinerary get repriced by live replay.
        repeat=(len(y)-2-len(new))*m.eng._bagua_move_occ
        val=cost+repeat+sum(prices[u] for u in new)
        val+=sum(m.eng.camp_food(m.s2_end) or 0 for u in (obs&camps)-pre-new)
        val-=(len(pre&camps))*((m.eng.camp_food(m.s1_end) or 0)-(m.eng.camp_food(m.s2_end) or 0))
        columns.append((round(val,3),x,y))
    return columns

def paired_search(base,paths,active,args,log,deadline):
    m=base.mm
    specs=list(domains(m,paths))
    rng=Random(args['seed'])
    counts=Counter();rows=[];seen=set();best=-1
    if not specs:return {'skip':'no crossing pair'}
    for cycle in range(10):
        if perf_counter()+3>deadline:break
        tic=perf_counter()
        pool={}
        for j in range(args.get('arms',5)):
            spec=rng.choice(specs)
            batch=paired(m,spec,rng,j+cycle*4,min(deadline,tic+22),args.get('samples',70))
            counts['pairs']+=len(batch)
            for index,(val,x,y) in enumerate(sorted(batch)[:200]):
                p,marks=reshape(m,paths,spec,x,y)
                h=tuple(v.u for v in p[spec[0]])
                if h in pool or h in seen:continue
                pool[h]=val,p,marks
        counts['shortlist']+=len(pool)
        log('pairing',cycle,dict(counts),round(perf_counter()-tic,2))
        if not pool:continue
        cand=sorted(pool.items(),key=lambda z:z[1][0])
        varied=set()
        for i in range(min(len(cand),args.get('survivors',13))):
            if perf_counter()+1>deadline:break
            idx=0 if i%3==0 else next((j for j,(_,(_,_,marks)) in enumerate(cand) if tuple(marks) not in varied),rng.randrange(min(12,len(cand))))
            h,(val,p,marks)=cand.pop(idx)
            seen.add(h);varied.add(tuple(marks))
            variations=[(base,p,'elastic')]
            if i<4 or i%4==0:
                beam,stats=day_beam(base,p,min(m.s2_end+1,m.playable_days),min(deadline-1,perf_counter()+8),rng,width=3,tilt=cycle+i)
                counts.update(stats)
                for _,s,cur in beam[:1]:variations.append((s,remaining(s,p,cur),'original'))
            for z,trail,order in variations:
                if perf_counter()+.6>deadline:break
                final,r=finish(z,trail,order,deadline,cycle)
                if not final:counts['blocked']+=1;continue
                row=[cycle,i,marks,order,val,final.pure_exp(),final.s.food,final.total_otm,final.camp_food_gained,final.bagua_day,r['left']]
                rows.append(row)
                if final.pure_exp()>best:
                    best=final.pure_exp()
                    log.offer(final,'paired paths')
                    log('progress',row)
    return dict(initial=active.pure_exp(),high=best,rows=rows,stats=dict(counts),unique=len(seen))
