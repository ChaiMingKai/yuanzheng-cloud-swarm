"""Counterfactual unlocks. Rejoin the same physical network at a portal or later stop."""
from collections import Counter
from random import Random
from time import perf_counter
from solver.core.economics import purchase_to_threshold
from solver.opening.steiner_milp import _day1_unlock_amounts
from .rebuild import SimSession, use_named_moves, Visit, extract, play, polish

def branches(origin,road,order,first,second,extra=()):
    s=origin.clone()
    m=s.mm
    if first>second or second>len(road):return
    for t,(a,b),limit in zip([0,1],[(0,first),(first,second)],_day1_unlock_amounts(m)):
        for v in road[a:b]:
            if not s.move_and_resolve(t,v,wait_days_if_needed=False):return
        parent=t
        if order[t] and b<len(road) and not s.step_onto_frontier(parent,road[b]):return
        amt=purchase_to_threshold(s,limit)
        if amt<=0:return
        s.buy_level(parent,amt)
        if t+1 not in s.s.unlocked_team_ids:return
    if s.purchased<m.purchase_exp:s.buy_level(2,m.purchase_exp-s.purchased)
    rest=[]
    for i,u in enumerate(road[second:],second):
        if not s.move_and_resolve(2,u,wait_days_if_needed=False):
            rest=road[i:]
            break
    for t,targets in extra:
        for u in targets:
            if not s.move_and_resolve(t,u,wait_days_if_needed=False):break
    s.end_day()
    return s,rest

def rebuild(origin,paths,road,cut,entry,old,mode,rng,until):
    counts=Counter()
    candidates=[]
    firsts=list(range(len(road)+1))
    rng.shuffle(firsts)
    for i in firsts:
        for j in range(i,len(road)+1):
            if perf_counter()>=until:return candidates,counts
            for bits in [(True,True),(False,True),(True,False),(False,False)]:
                res=branches(origin,road,bits,i,j)
                counts['attempts']+=1
                if not res:continue
                base,rest=res
                p={t:[Visit(base.s.team(t).tile_id,cut-1,base.s.day)]+v[1:] for t,v in paths.items()}
                p[2][1:entry]=[Visit(u,cut,base.s.day) for u in rest]
                if len(rest)>len(road)*.65 and rng.random()>.15:continue
                counts['played']+=1
                # Check point shortly after the old portal crossing.
                stop=max([v.day for v in p[2][:len(rest)+2]])
                z,report=play(base,p,'dated',stop=stop)
                spent=z.s.day
                u=z.s.occupied_tiles
                equivalent=z.pure_exp()+z.mm.marginal_ev_cutoff*z.s.food
                # Reward useful distinct positions, penalize actual transit to upcoming objectives.
                transit=0
                for t,trail in p.items():
                    nxt=next((v for v in trail[1:] if v.u not in u),None)
                    if nxt:
                        f,path=z.occ_path_cost(z.s.team(t).tile_id,nxt.u)
                        if path:transit+=max(0,f-z.eng.move_food_cost(z.s,nxt.u))
                value=equivalent - (transit+5*report['left'])*z.mm.marginal_ev_cutoff
                sig=(i,j,*bits)
                candidates.append((value,sig,base,p))
    return candidates,counts

def relaunch(best,args,log,deadline):
    """Replace the entire Day 1. The old plan is an optional continuation."""
    if args.get('executed',0):return {'skip':'executed prefix'}
    rng=Random(args['seed'])
    lines=best.lines
    m=best.mm
    origin=use_named_moves(SimSession(m))
    if len(m.d.teams['unlock_levels'])!=3 or 'Day2' not in lines:return {'skip':'unsupported topology'}
    lock=lines.index('Day2')+1
    seed,paths=extract(m,lines,lock)
    if 2 not in paths:return {'skip':'no third crew'}
    entry=next((i for i,v in enumerate(paths[2]) if v.portal),0)
    if not entry or paths[2][entry].day>seed.s.day+2:return {'skip':'no early crossing'}
    road=[int(l.split()[2]) for l in lines[:lock] if l.split()[0] in ('OCCUPY','TRADE','TRAIN')]
    road+=[v.u for v in paths[2][1:entry]]
    if args.get('other'):
        from solver.opening.rush_relay import delayed_approaches
        g=m.portals[paths[2][entry].u]
        roads=[p[1:-1] for p,_ in delayed_approaches(m,g) if list(p[1:-1])!=road]
        if roads:road=roads[args['seed']%len(roads)]
    pack,counts=rebuild(origin,paths,road,lock,entry,seed,args,rng,perf_counter()+.43*(deadline-perf_counter()))
    log('pool',dict(counts),len(pack),len(road))
    rng.shuffle(pack)
    pack.sort(key=lambda x:x[0],reverse=True)
    high=-1;rows=[];seen=set();shapes=set();saved=set();tie_food=-1
    while pack and perf_counter()+2<deadline:
        idx=rng.randrange(len(pack)) if len(rows)%6==5 else next((i for i,x in enumerate(pack) if x[1][:2] not in shapes),0)
        score,sig,base,p=pack.pop(idx)
        if base.lines==seed.lines:continue
        shapes.add(sig[:2])
        h=tuple(base.lines)
        if h in seen:continue
        seen.add(h)
        for policy in ['elastic','original'] if args.get('unleash') else ['elastic']:
            z,stats=play(base,p,policy)
            if stats['left']>20:
                counts['stalled']+=1;continue
            if z.s.food>65 or z.s.day<m.playable_days:
                polish(z,variant=len(rows),deadline=min(deadline,perf_counter()+2.5))
            z.close_remaining_days()
            row=[sig,round(score,2),policy,z.pure_exp(),z.s.food,z.bagua_day,z.camp_food_gained,z.total_otm,stats['left']]
            rows.append(row)
            log('launch',*row)
            if z.pure_exp()>high or (z.pure_exp()==high and (z.s.food>tie_food or (len(saved)<3 and h not in saved))):
                if z.pure_exp()>high:saved.clear();tie_food=-1
                saved.add(h);tie_food=max(tie_food,z.s.food)
                high=max(high,z.pure_exp())
                log.offer(z,'birth')
    return dict(initial=best.pure_exp(),high=high,rows=rows,counts=dict(counts),road=road)

