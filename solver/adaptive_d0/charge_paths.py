"""Condition an existing sweep on a small number of high-value charged steps.

These short paths are optional search hypotheses only. The circuit decides the
rest of the map, and the game engine resolves actual visits and all charges.
"""
from __future__ import annotations
from collections import defaultdict,Counter
from time import perf_counter
from random import Random

from solver.alternative.fourth_circuit import circuit,dispatch
from solver.alternative.recombine import materialize,hot_spots
from solver.sweep.stitch import projected_cost,sweep_ap_room
from solver.sweep.global_milp import remaining_food
from solver.sweep.sweep_pricing import realized_trails


def paths_with_credit(base,paths,t,seed,max_repeat=1,cap=420):
    """Diverse short self-avoiding prefixes, retaining several per exit."""
    m=base.mm;orig=paths[t];old=base.s.occupied_tiles
    rng=Random(seed)
    quota=min(base.team_wm_remaining(t),10)
    if not quota:return []
    cost=base.eng._bagua_move_occ*m.marginal_ev_cutoff
    percent=base.eng._war_merit_percent
    # A few leaders per endpoint and charged count to avoid funneling the beam.
    live=[((orig[0],),0,0,0)];done=[]
    for _ in range(quota+max_repeat):
        buckets=defaultdict(list)
        for p,q,e,w in live:
            for v in sorted(m.G[p[-1]]):
                if v in p or v in m.portals:continue
                x=w+int(v in old)
                if x>max_repeat:continue
                r=q+int(v not in old)
                a=e+(m.base_exp[v]*percent//100 if v not in old else 0)
                item=(p+(v,),r,a,x)
                if r==quota:done.append(item)
                else:buckets[v,r].append(item)
        live=[]
        for pool in buckets.values():
            pool.sort(key=lambda y:y[2]+rng.random()*4,reverse=True)
            live.extend(pool[:8])
        if len(live)>cap:
            live.sort(key=lambda y:y[2]-cost*y[3]+rng.random()*7,reverse=True)
            live=live[:cap]
        if not live:break
    # Diversify roots and exits independently of instantaneous merit.
    done=[y for y in done if tuple(orig[:len(y[0])])!=y[0]]
    done.sort(key=lambda y:-(y[2]-cost*y[3]+rng.random()*.65))
    return done


def fix(t,p):
    def pin(model,base,segments,sources,copies,edges,included,original):
        j=sources[t]
        if tuple(segments[j])!=p[:len(segments[j])]:
            model.add(False);return 0
        for v in p[len(segments[j]):]:
            if not copies.get(v) or (j,copies[v][0]) not in edges:
                model.add(False);return 0
            k=copies[v][0]
            model.add(edges[j,k]==1);j=k
        # Offset to materialize neutral or temporarily worse trials as well.
        return 10000
    return pin


def ranked(base,ref,seed,max_repeat,log):
    arms=[]
    for t in ref:
        pool=paths_with_credit(base,ref,t,seed,max_repeat)
        if not pool:continue
        log('shortlist',t,len(pool),Counter((x[2],x[3]) for x in pool).most_common(8),pool[:2])
        arms.extend((t,p,e,w) for p,q,e,w in pool)
    if not arms:return []
    order=[];counts=Counter();rng=Random(seed)
    # Favor unsampled entrances and exits without imposing one single owner.
    while arms and len(order)<105:
        def utility(row):
            t,p,e,w=row
            return e-2*w-1.5*counts[t,p[-1]]-counts[t,p[:4]]*.65+rng.random()*2
        item=max(arms,key=utility)
        t,p,e,w=item;arms.remove(item);order.append(item)
        counts[t,p[-1]]+=1;counts[t,p[:4]]+=1
    return order


def solve(base,best,ref,args,deadline,log):
    seed=args['seed'];rng=Random(seed);m=base.mm
    pool=ranked(base,ref,seed,args.get('repeat',1),log)
    scores=[];stats=Counter();seen=set()
    if not pool:return best,dict(skip='no local alternatives')
    spots=hot_spots(base,ref)
    high=best.pure_exp()
    for k in range(320):
        if perf_counter()>deadline-3:break
        t,p,e,w=pool[(k if k%5 else rng.randrange(min(12,len(pool))))%len(pool)]
        zone=set(p)|set(ref[t][:len(p)+1])
        if k%5 in (1,3):
            zone.update(rng.sample(sorted(spots),min(len(spots),rng.randint(1,4))))
        if k%6==3:zone.update(row[-1] for row in ref.values())
        for _ in range(rng.choice((1,2,2,3,3,4))):
            zone.update(v for u in list(zone) for v in m.G[u])
        limit=min(deadline-perf_counter()-1,max(1.2,min(args.get('model_s',9),len(zone)*.039)))
        if limit<.2:break
        hard=k%7!=5
        q,info=circuit(base,ref,zone,rng.randrange(100000000),limit,budget=hard,
                       duplicates=k%4!=1,free_ends=k%6!=4,use_caps=k%5 in (1,4),
                       reward_model=fix(t,p))
        stats['models']+=1;stats[info.get('status',info.get('reason'))]+=1
        if k%6==0:log('arcs',k,len(zone),e,w,dict(stats),info)
        if not q:continue
        key=tuple(tuple(r) for _,r in sorted(q.items()))
        if key in seen:continue
        seen.add(key)
        if min(sweep_ap_room(base,q).values())<-1:
            stats['ap']+=1;continue
        slack=remaining_food(base)-projected_cost(base,q)
        if 0<=slack<=185:
            z,r=materialize(base,q,seed+k,first_claims={u:t for u in p[1:] if u not in base.s.occupied_tiles})
            stats['direct']+=1
        elif perf_counter()<deadline-4:
            z,r=dispatch(base,best,q,seed+k,log);stats['dispatch']+=1
        else:break
        row=[k,e,w,slack,z.pure_exp(),z.s.food,z.wm_gained,z.total_otm,len(zone),t,list(p)]
        if len(scores)%4==0 or z.pure_exp()>best.pure_exp():log('actual',row)
        scores.append(row)
        rank=lambda x:(x.pure_exp(),x.s.food,-x.total_otm)
        if rank(z)>rank(best):
            best=z;log.offer(best,'pins')
            ref=realized_trails(base,best) or ref
    return best,dict(rows=scores,stats=dict(stats),unique=len(seen),initial=high)

