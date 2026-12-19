"""Diversified redesign of discount, camp and merit networks from live states."""
from __future__ import annotations
from itertools import islice
from collections import Counter,defaultdict
from time import perf_counter
from random import Random
import hashlib
import networkx as nx
from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.core.economic_ledger import snapshot
from solver.opening.corridors import play,order,trail,market_stops,departures,components
from solver.opening.rush_relay import delayed_approaches
from solver.opening.branch_births import gateways
from solver.macro.camp_tours import assignments,pave,paired_harvest,harvest_reserve
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.alternative.campaign_tournament import screen

def fingerprint(s):
    return hashlib.sha256('\n'.join(s.lines).encode()).hexdigest()

def reconnect(base,gate,rng):
    m=base.mm
    s=base.clone()
    here=gate
    there=m.portals[gate]
    home=set(m.bfs_dist(here));away=set(m.bfs_dist(there))
    if home==away:return
    starts={t.team_id:t.tile_id for t in s.s.teams if t.unlocked}
    if len(starts)<2:return
    candidates=[t for t in starts if starts[t] in home]
    if not candidates:return
    sea=[t for t in starts if starts[t] in away]
    if sea:sea=rng.choice(sea)
    else:
        sea=min(candidates,key=lambda t:m.bfs_dist(here)[starts[t]]-rng.uniform(0,9)-.4*s.team_ap_avail(t))
        candidates.remove(sea)
    if not candidates:return
    old=set(s.s.occupied_tiles)
    forbidden=(set(m.bosses)|set(m.trainings)|set(m.portals)|set(dict(m.wm_towers+m.supply_towers)))-{gate}
    def edge(u,v,_):
        if v in old:return m.eng._move_occupied
        if v in forbidden:return None
        if v in m.merchants or v in m.camps:return 1
        if v in dict(m.swift_towers):return .3
        return 1+m.pre_tax[v]+max(0,m.post_cost[v]-m.base_exp[v]/m.marginal_ev_cutoff)
    try:
        if starts[sea] in home:
            trunk=nx.dijkstra_path(m.G,starts[sea],gate,weight=edge)
            origin=there
        else:
            origin=starts[sea]
            trunk=[]
        land=min(candidates,key=lambda t:m.bfs_dist(here)[starts[t]]+rng.uniform(-6,6))
        remote=order(m,origin,(m.badge_set-old)&away)
        sites=(m.badge_set-old)&home
        if len(sites)>9 or len(remote)>9:return
        local=order(m,here,sites)
        camps=(set(m.camps)-old)
        if camps&home and rng.random()<.87:local=(min(camps&home,key=m.bfs_dist(here).get),*local)
        if camps&away and rng.random()<.87:remote=(*remote[:1],min(camps&away,key=m.bfs_dist(origin).get),*remote[1:])
        offshore=trail(m,origin,remote,old,beta=rng.uniform(.3,2))
        mainland=trail(m,starts[land],local,old|set(trunk),beta=rng.uniform(.3,2))
        if rng.random()<.87:
            mainland=market_stops(m,mainland,old|set(trunk))
            offshore=market_stops(m,offshore,old)
    except (nx.NetworkXNoPath,KeyError):return
    if play(s,{land:mainland,sea:trunk+offshore},deadline=m.playable_days) and s.eng.has_bagua(s.s):
        return s

def variant(s,jobs,rng,edits=1):
    """Change goal ownership, position or ordering. No fixed roles in the edit."""
    m=s.mm
    result={t:list(p) for t,p in jobs.items()}
    home=m.bfs_dist(m.start_tile)
    tasks=set(m.camps)|set(m.wm_super_targets)|set(dict(m.wm_towers+m.supply_towers))
    for _ in range(edits):
        src=rng.choice(list(jobs))
        row=result[src]
        if not row:continue
        possible=[(i,u) for i,u in enumerate(row) if u in home]
        if not possible:continue
        i,u=rng.choice(possible)
        mode=rng.randrange(7)
        if mode==0 and u in tasks:
            if len(row)>2:
                j=rng.randint(i,min(i+3,len(row)-1));row[i:j+1]=reversed(row[i:j+1])
            continue
        if mode==1:
            available=(set(m.merchants)&set(home))-s.s.occupied_tiles-{a for p in result.values() for a in p}
            if not available:continue
            u=min(available,key=m.bfs_dist(u).get)
        else:
            row.pop(i)
            if u not in tasks and rng.random()<.7:continue
        if mode==2:
            target=rng.choice(list(jobs))
            result[target].append(u)
            continue
        cost=[]
        d=m.bfs_dist(u)
        for t,p in result.items():
            for k in range(len(p)+1):
                x=p[k-1] if k else s.s.team(t).tile_id
                y=p[k] if k<len(p) else None
                if x not in home:continue
                if y is not None and y not in home:continue
                delta=d[x] if y is None else d[x]+d[y]-m.bfs_dist(x)[y]
                cost.append((delta+rng.uniform(0,9),t,k))
        if cost:
            _,t,k=min(cost)
            result[t].insert(k,u)
        else:row.insert(i,u)
    return result

def harvest(s,jobs,rng,flavor,*,keep=False):
    m=s.mm
    held=sorted(dict(m.supply_towers)) if flavor%11==7 else []
    p={} if flavor%6==0 else dict(urgency=10**rng.uniform(-.55,.95),drain=rng.uniform(.01,1.8),repeat=10**rng.uniform(-.35,.48),hurry=rng.random()<.25,
                                   return_trade=rng.random()<.28,
                                   return_weights=(rng.uniform(.5,9),.3,rng.uniform(.6,2)) if rng.random()<.5 else None)
    if keep:p.update(hurry=False)
    z=pave(s,jobs,reserve=held,**p)
    if not z:return
    if held and rng.random()<.7:return paired_harvest(z)
    if not execute_live_coupled_wm_harvest(z,prefer_max=rng.random()>.12,min_bridge_level=rng.choice([4,5,6,6])):return
    for u in held:
        z=harvest_reserve(z,u)
        if not z:return
    return z

def val(z):
    row=snapshot(z)
    # Relative score among proposals with the same unresolved objectives only.
    p=z.mm.marginal_ev_cutoff
    net=(row['merit']+p*(row['camp']+row['supply']-row['tax']-row['otm']-row['access']+row['movement_credit']))
    return round(net,3),[row[k] for k in ('day','merit','camp','supply','tax','otm','access','merchants')]

def complete(s,rng,deadline,log):
    m=s.mm
    gates=gateways(m)
    rng.shuffle(gates)
    for g in gates[:4]:
        if perf_counter()>deadline-16:return
        z=reconnect(s,g,rng)
        if not z:continue
        options=list(islice(assignments(z),12))
        rng.shuffle(options)
        for i,jobs in enumerate(options[:4]):
            if perf_counter()>deadline-16:return
            f=harvest(z,jobs,rng,i)
            if f:
                log('joined',g,val(f))
                log.prefix(f,'direct')
                end,report=screen(f,rng.randint(1,1000000),2.5,min(deadline,perf_counter()+40),log)
                return end

def sweep(z,seed,level,deadline,log):
    if level=='screen':
        end,report=screen(z,seed,2.5,min(deadline,perf_counter()+45),log)
        log.offer(end)
    else:
        from solver.sweep.polish import finish_sweep
        kwargs=dict(mode='pruned' if seed%3 else 'full',price_merchants=True,on_candidate=log.offer)
        if level=='medium':
            kwargs.update(suffix=(),exchanges=1,price_rounds=1,region_attempts=8,splice_attempts=8)
        if level=='short':
            kwargs.update(suffix=(),exchanges=0,price_rounds=0,region_attempts=6,splice_attempts=6)
        _,end,report=finish_sweep(z,seed,5,{},**kwargs)
        log.offer(end)
    return end

def relay(m,args,log):
    rng=Random(args['seed'])
    start=perf_counter();deadline=start+args['seconds']
    stop=start+args.get('build',.37*args['seconds'])
    gates=gateways(m)
    candidates=[];seen=set();states=set();rows=[];stats=Counter()
    if not gates:return {'skip':'no gateway'}
    roads={u:list(delayed_approaches(m,u)) for u in gates}
    origin=use_named_moves(SimSession(m))
    iteration=0
    while perf_counter()<stop and iteration<250:
        iteration+=1
        idx=(args['gate']%len(gates) if 'gate' in args and iteration%5!=0 else rng.randrange(len(gates)))
        gate=gates[idx]
        if not roads[gate]:continue
        approach=rng.randrange(len(roads[gate]))
        alt=iteration%6
        if alt in (2,5):
            from .launch import branches
            road=roads[gate][approach][0][1:-1]
            s=None
            for trial in range(10):
                i=rng.randrange(min(14,len(road)+1))
                data=branches(origin,road,(rng.random()<.5,rng.random()<.7),i,min(len(road),i+rng.randint(1,7)))
                if data:
                    s=reconnect(data[0],gate,rng);break
        else:
            s=departures(m,gate,variant=approach,markets=rng.random()<.83,flank_camps=rng.random()<.92,
                    split=rng.random()<.13,junctions=alt==4,share_badges=rng.random()<.17,beta=rng.uniform(.35,2.8))
        stats['tried']+=1
        if not s:continue
        use_named_moves(s)
        h=fingerprint(s)
        if h in seen:continue
        seen.add(h)
        plans=list(islice(assignments(s,return_markets=rng.random()<.25),18))
        if not plans:continue
        stats['opening']+=1
        for j in range(args.get('fanout',5)):
            if perf_counter()>=stop:break
            jobs=rng.choice(plans)
            if j>0:jobs=variant(s,jobs,rng,rng.randint(1,5))
            stats['networks']+=1
            z=harvest(s,jobs,rng,j)
            if not z:continue
            key=fingerprint(z)
            if key in states:continue
            states.add(key)
            v,features=val(z)
            row=[idx,approach,alt,j,s.bagua_day,v,features,key]
            candidates.append((v,key,h,z,row));rows.append(row)
            if len(candidates)==1 or v>max(a[0] for a in candidates[:-1]):
                log('provisional',row)
            if len(candidates)>64:
                candidates.sort(reverse=True);candidates.pop()
    log('pool',dict(stats),len(rows))
    candidates.sort(reverse=True)
    used=set();finished=[]
    for i in range(args.get('finalists',2)):
        if not candidates or perf_counter()+14>deadline:break
        which=next((j for j,p in enumerate(candidates) if p[2] not in used),0)
        v,key,h,z,row=candidates.pop(which)
        used.add(h)
        log.prefix(z,'network')
        log('selected',row)
        end=sweep(z,args['seed']+i,args.get('level','medium'),deadline,log)
        finished.append([key,end.pure_exp(),end.s.food,round(perf_counter()-start,3)])
    return dict(rows=rows,stats=dict(stats),finished=finished,elapsed=perf_counter()-start)
