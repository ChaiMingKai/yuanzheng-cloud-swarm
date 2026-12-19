"""Recombine separately developed openings and suffixes at live shared interfaces.

Dynamic matching is by latest shared service and actual position, with team
identities free to permute. Unmatched old captures may be discarded. Seal checks
are still run independently from the initial state, including every purchase.
"""
from itertools import permutations
from collections import Counter
from time import perf_counter
from random import Random
from .rebuild import extract,play,Visit,SimSession, use_named_moves, replay_prefix
from .calendar import finish,remaining,day_beam

def matches(m,base,paths,slack=8):
    """Generate possible cuts including those not tied to the same date."""
    ts=sorted(paths)
    if len(ts)>4 or len(base.s.unlocked_team_ids)!=len(ts):return []
    owned=base.s.occupied_tiles
    cost={}
    for t in ts:
        u=base.s.team(t).tile_id
        dist=m.bfs_dist(u)
        for source,path in paths.items():
            starts=[]
            for j,v in enumerate(path[:-1]):
                if v.day>base.s.day+slack:break
                if v.day+slack<base.s.day and v.u!=u:continue
                nxt=path[j+1]
                if nxt.u in owned and not nxt.portal:continue
                entry=m.portals[nxt.u] if nxt.portal else nxt.u
                d=dist.get(entry)
                if d is None and not nxt.fly:continue
                if not nxt.fly and (d or 0)>32:continue
                fee,way=base.occ_path_cost(u,entry)
                if not way and not nxt.fly:continue
                toll=0 if nxt.fly else fee-m.eng.move_food_cost(base.s,entry)
                lag=abs(base.s.day-nxt.day)*2.0
                reward=6 if v.u==u else 0
                dropped=sum(1 for x in path[1:j+1] if x.u not in owned and not x.portal)
                starts.append((toll+lag-reward+dropped*3,j+1))
            if starts:cost[t,source]=min(starts)
    options=[]
    for pi in permutations(ts):
        if any((t,a) not in cost for t,a in zip(ts,pi)):continue
        starts=tuple(cost[t,a][1] for t,a in zip(ts,pi))
        score=sum(cost[t,a][0] for t,a in zip(ts,pi))
        options.append((score,pi,starts))
    return sorted(options)

def search(best,parents,args,log,deadline):
    rng=Random(args['seed']);m=best.mm
    old=best.pure_exp()
    guide=best.lines
    lock=guide.index('Day2')+1
    reference,paths=extract(m,guide,lock)
    seen=set();stats=Counter();rows=[]
    high=-1;rich=-1;known=set()
    cutpoints=[int(x[3:]) for x in guide if x.startswith('Day')]
    days=args.get('days') or [min(m.playable_days,x) for x in (m.s2_end+2,m.s2_end+11,m.s1_end+1,m.s2_end+9,m.s3_end+3,3)]
    starts=perf_counter()
    for number,d in enumerate(days):
        if d not in cutpoints or perf_counter()>deadline-2:continue
        for h,donor in parents:
            if perf_counter()>=deadline-2:break
            if 'Day'+str(d) not in donor:continue
            pos=donor.index('Day'+str(d))+1
            if args.get('executed',0) and donor[:args['executed']]!=guide[:args['executed']]:continue
            b=replay_prefix(use_named_moves(SimSession(m)),donor[:pos],named_moves=True)
            stats['prefixes']+=1
            opts=matches(m,b,paths)
            for estimate,pi,starts_at in opts[:2]:
                if perf_counter()>deadline-1:break
                k=(tuple(b.lines),pi,starts_at)
                if k in seen:continue
                seen.add(k);stats['joined']+=1
                jobs={t:[Visit(b.s.team(t).tile_id,pos-1,d)]+paths[a][i:] for t,a,i in zip(sorted(paths),pi,starts_at)}
                cuts=[(b,jobs,'elastic')]
                if d<=m.s2_end and (number%3==2 or args.get('beam')):
                    beam,detail=day_beam(b,jobs,min(m.s2_end+1,m.playable_days),min(deadline,perf_counter()+4.5),rng,width=3,tilt=len(rows))
                    cuts.extend((z,remaining(z,jobs,c),'original') for _,z,c in beam[:1])
                for base,chain,order in cuts:
                    if perf_counter()>deadline-1:break
                    z,r=finish(base,chain,order,deadline,len(rows))
                    if not z:stats['blocked']+=1;continue
                    value=z.pure_exp()
                    row=[h[:10],d,order,pi,starts_at,estimate,value,z.s.food,z.total_otm,z.camp_food_gained,r['left']]
                    rows.append(row)
                    if len(rows)%6==1 or value>=high:log('joined',row)
                    if value>high or (value==high and (rich<z.s.food or (h not in known and len(known)<4))):
                        if value>high:rich=-1;known.clear()
                        high=value;rich=max(rich,z.s.food);known.add(h)
                        log.offer(z,'joined')
    return dict(initial=old,high=high,seconds=perf_counter()-starts,rows=rows,stats=dict(stats),unique=len(seen))

