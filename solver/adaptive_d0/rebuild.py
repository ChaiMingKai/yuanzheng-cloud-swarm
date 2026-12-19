"""Joint pathway substitution on either side of the live discount transition.

The model predicts *deltas*, not a bound on achievable EXP. A full live calendar
checks hits, prices, ownership, scrolls and AP. No prefix is locked unless requested.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from dataclasses import dataclass
from random import Random
from time import perf_counter
from itertools import pairwise
import heapq
from solver.core.named_moves import use_named_moves
from solver.core.model import SimSession
from solver.macro.dispatch import replay_prefix
from solver.core.economic_ledger import snapshot
from solver.sweep.stitch import replay_ordered
from solver.sweep.sweep_pricing import realized_trails
from solver.sweep.replay import polish

@dataclass(frozen=True)
class Visit:
    u:int
    line:int
    day:int
    fly:bool=False
    portal:bool=False

def extract(m,lines,lock):
    """Keep actual capture targets, not every tile of a compressed paid MOVE."""
    source=use_named_moves(SimSession(m))
    base=replay_prefix(source,lines[:lock],named_moves=True)
    paths={a.team_id:[Visit(a.tile_id,lock-1,base.s.day)] for a in base.s.teams}
    day=base.s.day
    arrival={}
    for i in range(lock,len(lines)):
        f=lines[i].split()
        if not f:continue
        if f[0].startswith('Day'):day=int(f[0][3:]);continue
        if f[0] in ('MOVE','SCROLL_TELEPORT'):
            arrival[int(f[1][1:])]=(int(f[2]),f[0]=='SCROLL_TELEPORT')
            continue
        if f[0] not in ('OCCUPY','TRADE','TRAIN','TELEPORT'):continue
        t,u=int(f[1][1:]),int(f[2])
        portal=f[0]=='TELEPORT'
        fly=arrival.pop(t,None)==(m.portals[u] if portal else u,True)
        paths[t].append(Visit(u,i,day,fly,portal))
    return base,paths

def play(base,paths,order='original',stop=None,*,cursor=None):
    """Asynchronous per-crew cursors. Roll over only after all eligible bids fail."""
    z=base.clone()
    cur=dict.fromkeys(paths,1)
    stats=Counter()
    def priority(t):
        p=paths[t];j=cur[t]
        progress=p[j].line
        if order in ('original','dated','elastic'):return progress
        if order=='work':return -(len(p)-j)/(1+z.team_ap_avail(t)+(z.mm.playable_days-z.s.day)*z.d.season['daily_action_recovery'])
        k=next((k for k in range(j,min(len(p),j+24)) if p[k].u in z.mm.camps),None)
        if k is not None:return progress-(100 if order=='camp' else 250)/(k-j+1)**.5
        return progress
    while not z.eng.season_over(z.s):
        active=[t for t,p in paths.items() if cur[t]<len(p)]
        if not active:break
        if stop is not None and z.s.day>stop:break
        for t in sorted(active,key=priority):
            p=paths[t];v=p[cur[t]];u=v.u
            if order=='dated' and v.day>z.s.day:
                continue
            if order=='elastic' and v.day>z.s.day and (not z.eng.has_bagua(z.s) or z.s.day<z.mm.s2_end):
                continue
            if v.portal:
                if v.fly:
                    ok=z.scroll_and_resolve(t,z.mm.portals[u],wait_days_if_needed=False)
                else:
                    ok=z.fixed_teleport(t,z.mm.portals[u],wait_days_if_needed=False)
            elif u in z.s.occupied_tiles:
                ok=True
            elif not z.eng.can_initiate_occupation(z.s.team(t),z.d.tiles[u])[0]:
                continue
            elif z.s.food < z.mm.post_cost[u] and not v.fly and not z.team_has_supply(t) and z.s.team(t).tile_id!=u:
                continue
            elif v.fly:
                ok=z.scroll_and_resolve(t,u,wait_days_if_needed=False)
            else:
                ok=z.move_and_resolve(t,u,wait_days_if_needed=False)
            if ok:
                cur[t]+=1;stats['visits']+=1
                break
        else:
            if z.s.day>=z.mm.playable_days:break
            if stats['visits']==stats['last'] and z.s.food>=max(z.mm.post_cost.values())*7 and min(paths[t][cur[t]].day for t in active)<=z.s.day:
                stats['stalled']+=1
                if stats['stalled']>2:break
            else:stats['stalled']=0
            stats['last']=stats['visits']
            z.end_day()
    stats['left']=sum(len(p)-cur[t] for t,p in paths.items())
    if stats['left']:stats['blocked']=[(t,p[cur[t]].u) for t,p in paths.items() if cur[t]<len(p)]
    if cursor is not None:cursor.update(cur)
    return z,dict(stats)

@dataclass(frozen=True)
class Edit:
    team:int
    a:int
    b:int
    inside:tuple
    changes:tuple
    cost:int
    exp:int
    trials:int
    early:bool

def offers(m,paths,owned,rng,depth,scale,wide=False):
    rho=m.marginal_ev_cutoff
    old=set(owned)
    all_visits=sorted((v.line,t,v) for t,p in paths.items() for v in p[1:])
    for _,_,v in all_visits:
        old.add(v.u)
        if v.portal:old.add(m.portals[v.u])
    forbidden=set(m.portals)|set(dict(m.swift_towers+m.wm_towers+m.supply_towers))|set(m.camps)|set(m.wm_super_targets)|m.badge_set
    new=set(m.G)-old-forbidden
    before=set(m.badges)-set(owned)
    end=0 if not before else max((i for i,t,v in all_visits if v.u in before),default=10**9)
    if before-{v.u for _,_,v in all_visits}:end=10**9
    possible=defaultdict(list)
    for u in new:
        for k in m.G[u]:possible[k].append(u)
    for k in possible:possible[k].sort()
    outputs={}
    for t,p in paths.items():
        # Freeze strategic charge spans within this neighborhood only.
        guard=set();hold=0
        for j,v in enumerate(p):
            if hold or v.u in forbidden or v.fly or v.portal:
                guard.add(j)
            hold=max(0,hold-1)
            hold=max(hold,dict(m.swift_towers+m.supply_towers+m.wm_towers).get(v.u,0))
        def add(i,j,inner,toll=0):
            if i in guard and p[i].u not in forbidden:return
            if j<len(p) and (p[j].portal or p[j].fly):return
            gone=tuple(v.u for v in p[i+1:j])
            addset=set(inner)-set(gone)
            remove=set(gone)-set(inner)
            diff=tuple(sorted(addset|remove))
            if not diff:return
            early=p[i].line<end
            def fee(u):return m.post_cost[u]+(m.pre_tax[u] if early else 0)
            delta=sum(fee(u) for u in addset)-sum(fee(u) for u in remove)+toll
            exp=sum(m.base_exp[u] for u in addset)-sum(m.base_exp[u] for u in remove)
            if exp<=0 and delta>=0 or exp-rho*delta < (-32 if wide else -13):return
            tr=sum(m.d.tiles[u].type==203 for u in addset)-sum(m.d.tiles[u].type==203 for u in remove)
            key=(t,i,j,diff)
            e=Edit(t,i,j,tuple(inner),diff,delta,exp,tr,early)
            if key not in outputs or outputs[key].cost>delta:outputs[key]=e
        for i,v in enumerate(p):
            if i in guard and v.u not in forbidden or v.u in m.portals or v.fly:continue
            ends=defaultdict(list)
            for j in range(i+1,min(i+scale+2,len(p)+1)):
                if j>i+1 and j-1 in guard:break
                if j==len(p):
                    add(i,j,());ends[None].append(j)
                elif p[j].line<=end or v.line>=end:
                    u=p[j].u
                    if u in m.G[v.u]:add(i,j,())
                    for a in m.G[u]:ends[a].append(j)
            if not ends:continue
            frontier=[(0,(),v.u)]
            early=v.line<end
            for level in range(depth):
                nxt=[]
                for score,walk,a in frontier:
                    for w in possible[a]:
                        if w in walk:continue
                        seq=walk+(w,)
                        cost=score+max(-60,m.post_cost[w]-m.base_exp[w]/rho)+(m.pre_tax[w] if early else 0)
                        for j in ends.get(w,()):add(i,j,seq)
                        for j in ends.get(None,()):add(i,j,seq)
                        if level==0 and m.d.tiles[w].type==302 and i+1<len(p):
                            add(i,i+1,seq,m.eng._move_occupied if early else m.eng._bagua_move_occ)
                        if level+1<depth:nxt.append((cost+rng.uniform(-1.3,1.3),seq,w))
                frontier=heapq.nsmallest(14 if wide else 6,nxt)
                if not frontier:break
    return list(outputs.values())

def dependencies(m,paths,owned):
    """Extract the paid transit dependencies of the current itinerary.

    An edit which touches a chosen shortest path needs its fare recomputed.
    A conservative neighborhood freezes the path. A second one reopens it.
    """
    from collections import deque
    old=set(owned)
    keep=set()
    for _,t,i in sorted((p[i].line,t,i) for t,p in paths.items() for i in range(1,len(p))):
        v=paths[t][i];src=paths[t][i-1].u
        target=m.portals[v.u] if v.portal else v.u
        if target not in m.G[src] and target!=src:
            par={src:None}
            q=deque([src])
            while q and target not in par:
                a=q.popleft()
                for b in m.G[a]:
                    if b not in par and (b in old or b==target):
                        par[b]=a
                        q.append(b)
            if target in par:
                a=par[target]
                while a is not None:
                    if not v.fly or a in m.G[target]:keep.add(a)
                    a=par[a]
        old.update([target,v.u])
    return keep

def pack(m,options,food,free,rng,seconds,*,noise=0,ban=(),max_edits=28):
    from solver.alternative.fourth import cp
    model=cp.CpModel()
    slots=defaultdict(list);trial=defaultdict(list);food_terms=[];values=[]
    bits=[model.new_bool_var('') for _ in options]
    for i,e in enumerate(options):
        x=bits[i]
        for u in e.changes:slots[u].append(x)
        for j in range(e.a,e.b):slots[e.team,j].append(x)
        trial[e.team].append(x*e.trials)
        food_terms.append(x*e.cost)
        values.append(x*(100*e.exp-e.cost+round(rng.uniform(-noise,noise)*100)))
    for group in slots.values():
        if len(group)>1:model.add_at_most_one(group)
    for t,g in trial.items():model.add(sum(g)<=free[t])
    for i in ban:model.add(bits[i]==0)
    model.add(sum(food_terms)<=food)
    model.add(sum(bits)<=max_edits)
    model.maximize(sum(values))
    solver=cp.CpSolver();p=solver.parameters
    p.num_workers=int(__import__("os").environ.get("SOLVER_CP_WORKERS", "1"));p.max_time_in_seconds=seconds;p.random_seed=rng.randrange(2**30)
    p.cp_model_probing_level=0;p.max_presolve_iterations=1;p.symmetry_level=0;p.linearization_level=2
    status=solver.solve(model)
    if status in (cp.OPTIMAL,cp.FEASIBLE):
        return [i for i,x in enumerate(bits) if solver.value(x)],solver.status_name(status)
    return [],solver.status_name(status)

def apply(paths,changes):
    new={t:list(p) for t,p in paths.items()}
    for e in sorted(changes,key=lambda a:-a.a):
        p=new[e.team];v=p[e.a]
        p[e.a+1:e.b]=[Visit(u,v.line,v.day) for u in e.inside]
    return new

def boundary(m,lines):
    # Warm-start the residual sweep from the actual end of charged operations.
    j=lines.index('Day2')+1
    for i,l in enumerate(lines):
        f=l.split()
        if f[0]=='SCROLL_TELEPORT' or f[0] in ('OCCUPY','TRAIN') and int(f[2]) in set(m.camps)|set(m.wm_super_targets)|set(dict(m.wm_towers+m.supply_towers)):
            j=max(j,i+1)
    return j

def optimize(m,lines,args,log):
    start=perf_counter();deadline=start+args['seconds']
    rng=Random(args['seed'])
    best=replay_prefix(SimSession(m),lines,named_moves=True)
    old=best.pure_exp()
    mode=args['kind'];record=[]
    lock=max(lines.index('Day2')+1,args.get('executed',0))
    if args.get('executed') and mode in ('stairs','relaunch'):
        return dict(skip='D0 branch is disabled when a prefix is locked')
    if mode in ('circuit','metric','resweep','mosaic','bank','charged','pins'):
        from solver.alternative.fourth import metric,improve,sweep
        from solver.alternative.fourth_circuit import report
        j=boundary(m,lines)
        tail=args.get('tail',0)
        if tail:
            start=next(int(l[3:]) for l in reversed(lines[:j]) if l.startswith('Day'))
            d=min(m.playable_days-1,max(2,start+tail))
            j=lines.index('Day'+str(d))+1
        base=replay_prefix(best,lines[:max(j,lock)],named_moves=True)
        paths=realized_trails(base,best)
        if not paths and mode!='resweep':return dict(skip='non-local leg')
        log('pricing base',base.s.day,base.s.food,report(base,paths) if paths else None)
        if mode=='pins':
            from .charge_paths import solve as pins
            z,r=pins(base,best,paths,args,deadline,log)
        elif mode=='charged':
            from .charged import search as charged
            z,r=charged(base,best,paths,args,deadline,log)
        elif mode in ('bank','mosaic') and args.get('guard'):
            from .roundtrip import search as guarded
            z,r=guarded(base,best,paths,args,deadline,log)
        elif mode in ('bank','mosaic'):
            from solver.alternative.undirected import optimize as lattice
            from solver.alternative.patch_bank import pool
            z,r=(pool if mode=='bank' else lattice)(base,best,paths,args['seed'],deadline,log)
        elif mode=='resweep':
            z,r=sweep(base,seed=args['seed'],seconds=max(3,deadline-perf_counter()),log=log,mode=args.get('model','metric'))
        else:
            z,r=(metric if mode=='metric' else improve)(base,best,args['seed'],deadline,log)
        if z.pure_exp()>=old:log.offer(z,mode)
        return dict(initial=old,high=z.pure_exp(),report=r)
    if mode=='stock':
        from solver.alternative.terminal_exchange import exchange
        from solver.alternative.strips import optimize as strips
        j=max(lock,boundary(m,lines))
        base=replay_prefix(best,lines[:j],named_moves=True)
        log('baseline',old,base.s.day)
        z,r=exchange(base,best,deadline=deadline,log=log)
        if z.pure_exp()>best.pure_exp():best=z;log.offer(best,'terminal')
        if perf_counter()+5<deadline:
            z,info=strips(base,best,perf_counter(),max(1,deadline-perf_counter()-3),args['seed'],log)
            if z.pure_exp()>best.pure_exp():best=z;log.offer(best,'strips')
            record.append([len(r),len(info)])
    elif mode=='stairs':
        from .stairs import stairs
        return stairs(best,args,log,deadline)
    elif mode=='relaunch':
        from .launch import relaunch
        return relaunch(best,args,log,deadline)
    else:
        base,paths=extract(m,lines,lock)
        if mode=='spur':
            from .spur import optimize as branch
            return branch(base,paths,best,args,log,deadline)
        if mode=='tide':
            from .tide import optimize as tides
            return tides(base,paths,best,args,log,deadline)
        if args.get('residue'):
            from .residue import optimize as repair
            return repair(base,paths,best,args,log,deadline)
        if mode=='cross':
            if args.get('columns'):
                from .columns import paired_search
                return paired_search(base,paths,best,args,log,deadline)
            from .crossing import optimize as cross
            return cross(base,paths,best,args,log,deadline)
        active=best
        seen=set()
        iteration=0;ban=set()
        while perf_counter()+1<deadline:
            iteration+=1
            if mode=='calendar':
                from .calendar import search
                return search(base,paths,active,args,log,deadline)
            wide=iteration%2==0
            depth=rng.randint(3,8)
            tic=perf_counter()
            options=offers(m,paths,base.s.occupied_tiles,rng,depth,rng.randint(4,14),wide)
            built=perf_counter()
            keep=dependencies(m,paths,base.s.occupied_tiles)
            if iteration%4!=0:
                options=[e for e in options if keep.isdisjoint(e.changes)]
            if not options:break
            free={t.team_id:m.d.buffs['max_buffs_per_team']-len(t.buff_ids) for t in active.s.teams}
            trials=0
            for a in range(5):
                left=deadline-perf_counter()
                if left<.5:break
                noise=[0,.2,1.5,3,7][a]
                ids,stat=pack(m,options,active.s.food,free,rng,min(left,2.5),noise=noise,ban=ban,max_edits=rng.choice((8,16,32)))
                changes=[options[k] for k in ids]
                if not ids:continue
                prop=apply(paths,changes)
                sig=tuple(tuple(v.u for v in p) for p in prop.values())
                if sig in seen:continue
                seen.add(sig);trials+=1
                plan=active.pure_exp()+sum(x.exp for x in changes)
                z,r=play(base,prop,order=('dated','elastic','dated','camp','original')[a])
                if r['left']>12:
                    log('incomplete',r)
                    ban.add(rng.choice(ids));continue
                if z.s.food>50 or z.s.day<m.playable_days:polish(z,variant=iteration,deadline=deadline)
                z.close_remaining_days()
                actual=z.pure_exp()
                rec=[iteration,len(options),stat,len(ids),sum(e.early for e in changes),plan,actual,z.s.food,r['left'],z.camp_food_gained,z.total_otm]
                record.append(rec);log('joint',*rec)
                if actual>best.pure_exp():
                    best=z;log.offer(z,'joint edits')
                if actual>active.pure_exp() or (actual==active.pure_exp() and z.s.food>active.s.food) or (a>=3 and actual>=best.pure_exp()-rng.randint(3,32)):
                    active=z;base,paths=extract(m,z.lines,lock);break
                ban.add(rng.choice(ids))
            log('iteration',iteration,'built',round(built-tic,3),'sec',round(perf_counter()-tic,2),'trials',trials)
            ban.clear()
            if iteration>=3 and not trials:break
            if iteration%4==0 and active!=best:
                active=best;base,paths=extract(m,best.lines,lock)
    log('result',old,best.pure_exp(),round(perf_counter()-start,3))
    if best.pure_exp()>old:log.offer(best,'final')
    return dict(initial=old,score=best.pure_exp(),seconds=perf_counter()-start,replays=record)
