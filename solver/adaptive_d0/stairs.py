"""Price the outbound approach, the second crew's exit and the homeward leg together.

A limited dynamic program proposes corridors. Closest shop is not obligatory.
All unlocks, conquest points, transfers and calendar charges go through SimSession.
A departure can be earlier than the opening from which a continuation was borrowed.
"""
from collections import Counter,defaultdict
from heapq import nsmallest
from random import Random
from time import perf_counter
from itertools import product
from .rebuild import SimSession,use_named_moves,extract,Visit,play
from .launch import branches
from .calendar import remaining,finish,day_beam

def roads(m,root,goal,ban,rng,slack=1,width=3):
    """Bounded detours with several labels per node, by visited special set."""
    dist=m.bfs_dist(goal)
    if root not in dist:return []
    interesting=set(m.merchants)|set(dict(m.swift_towers+m.supply_towers+m.wm_towers))
    ordinary=set(m.G)-set(ban)-set(m.portals)
    ordinary.add(goal)
    rho=m.marginal_ev_cutoff
    costs={u:m.post_cost[u]+m.pre_tax[u]-m.base_exp[u]/rho for u in ordinary}
    reach=dist[root]+slack
    front=[(0.,(root,),())]
    out=[]
    for step in range(1,reach+1):
        layer=defaultdict(list)
        for price,walk,flag in front:
            for u in m.G[walk[-1]]:
                if u not in ordinary or u in walk or step+dist.get(u,10**6)>reach:continue
                label=flag+(u,) if u in interesting else flag
                item=(price+costs[u]+rng.uniform(-1.,1.),walk+(u,),label)
                layer[u,label].append(item)
        front=[]
        for (u,flag),opts in layer.items():
            keep=nsmallest(width,opts)
            if u==goal:out.extend(keep)
            else:
                front.extend(keep)
                if len(opts)>width and rng.random()<.25:front.append(rng.choice(opts))
    return sorted(out)

def junction(m,paths,lines,lock,rng,args):
    # Derive interfaces from this continuation. Do not require them on other branches.
    entry=next((i for i,v in enumerate(paths[2]) if v.portal),None)
    if not entry or paths[2][entry].day>paths[2][0].day+2:return
    gate=m.portals[paths[2][entry].u]
    oldroad=[int(l.split()[2]) for l in lines[:lock] if l.split()[0] in ('OCCUPY','TRADE','TRAIN')]
    oldroad+=[v.u for v in paths[2][1:entry]]
    root=m.start_tile
    d,f=m.bfs_dist(root),m.bfs_dist(gate)
    if gate not in d:return
    nearby={u for u in m.merchants if u in d and d[u]+f[u]<=d[gate]+2}
    back=next((i for i,v in enumerate(paths[0][1:15],1) if v.u not in nearby and (v.u in m.merchants or i>=10)),None)
    leave=next((i for i,v in enumerate(paths[1][1:],1) if v.u not in nearby),None)
    if not back or not leave:return
    fore=paths[0][1:back+1]
    if any(v.portal or v.fly for v in fore):return
    end=fore[-1].u
    fixed={v.u for t,k in [(0,back+1),(1,leave),(2,entry)] for v in paths[t][k:] if not v.portal}
    banned=(m.badge_set | fixed | set(m.wm_super_targets))-{gate,root}
    graph=roads(m,root,gate,banned,rng,args.get('slack',1),args.get('width',4))
    seen=set()
    for price,trip,flags in graph+[(0,[root,*oldroad,gate],())]:
        road=tuple(trip[1:-1])
        if road in seen:continue
        seen.add(road)
        ban=banned|set(road)|nearby
        home=[]
        for src in (root,*road[:min(len(road),5)]):
            backwalks=roads(m,src,end,ban|{root},rng,0,2)
            if not backwalks:continue
            for value,track,_ in backwalks[:2]:
                home.append((value+(5 if src==root else 0),track[1:]))
        if not home:continue
        home.sort()
        missing=[u for u in sorted(nearby-fixed-set(road),key=d.get) if set(m.G[u]).intersection(road)]
        yield road,home[:4],missing,entry,back,leave

def stairs(best,args,log,deadline):
    if args.get('executed',0):return dict(skip='executed')
    m=best.mm
    if 'Day2' not in best.lines:return dict(skip='short')
    lock=best.lines.index('Day2')+1
    original,p=extract(m,best.lines,lock)
    if set(p)!={0,1,2}:return dict(skip='crew count')
    fresh=use_named_moves(SimSession(m));rng=Random(args['seed'])
    corridors=list(junction(m,p,best.lines,lock,rng,args))
    if not corridors:return dict(skip='no early gate')
    rng.shuffle(corridors)
    stats=Counter();rows=[];seen=set();candidates=[];started=perf_counter()
    until=started+args.get('share',.36)*(deadline-started)
    ceiling=m.d.season['daily_action_recovery']+max([v for u,v in m.swift_towers]+[0])
    def sample(road):
        end=min(len(road),ceiling)
        for i in range(end+1):
            for j in range(i,min(len(road),i+ceiling)+1):
                for bits in product((True,False),repeat=2):
                    yield i,j,bits
    pools={}
    for idx,(road,*_) in enumerate(corridors):
        choices=list(sample(road));rng.shuffle(choices)
        choices.sort(key=lambda item:-min(2*ceiling,item[1]+rng.uniform(-3,4)))
        pools[idx]=choices
    log('junctions',len(corridors),len(set(a[0][:6] for a in corridors)),ceiling)
    for sweep in range(max(map(len,pools.values()))):
        if perf_counter()>until:break
        for idx,(road,home,missing,entry,back,leave) in enumerate(corridors):
            if perf_counter()>until:break
            if sweep>=len(pools[idx]):continue
            i,j,bits=pools[idx][sweep]
            stats['tested']+=1
            res=branches(fresh,list(road),bits,i,j)
            if not res:continue
            b,tail=res
            stats['unlocked']+=1
            if len(tail)>sum(b.team_ap_avail(t) for t in (1,2))+1:continue
            # Try a handoff on the shared trunk. Either upper crew may enter the gate.
            flip=rng.random()<.22
            g,h=(1,2) if flip else (2,1)
            cut=max(0,len(tail)-b.team_ap_avail(g))
            if rng.random()<.32:cut=min(len(tail),cut+rng.randrange(5))
            track=rng.choice(home if rng.random()<.3 else home[:1])[1]
            side=defaultdict(list)
            for u in missing:
                who=min((0,1,2),key=lambda t:(b.occ_path_cost(b.s.team(t).tile_id,u)[0] or 500)+rng.uniform(0,18))
                if rng.random()<.3:who=rng.choice([0,h])
                if rng.random()<.91:side[who].append(u)
            sig=(tuple(b.lines),tail and tuple(tail) or (),tuple(track),cut,g,tuple((t,*v) for t,v in side.items()))
            if sig in seen:continue
            seen.add(sig)
            q={t:[Visit(b.s.team(t).tile_id,lock,b.s.day)] for t in p}
            # The order within a day is a suggestion. Re-evaluate feasibility after each capture.
            for t,head in [(h,tail[:cut]),(g,tail[cut:])]:
                q[t]+=[Visit(u,lock+1,b.s.day) for u in side[t]]
                q[t]+=[Visit(u,lock+(2 if t==h else 3),b.s.day) for u in head]
            q[h]+=p[1][leave:];q[g]+=p[2][entry:]
            for k,u in enumerate([*side[0],*track]):
                old=p[0][min(back,1+k)]
                q[0].append(Visit(u,old.line,old.day))
            q[0]+=p[0][back+1:]
            cursor={}
            stop=min(m.playable_days-1,p[2][entry].day+1)
            y,r=play(b,q,'dated',stop=stop,cursor=cursor)
            stats['early']+=1
            if cursor[g]<=len(side[g])+len(tail)-cut+1 or cursor[h]<=len(side[h])+cut:continue
            stats['gate']+=1
            owed=0
            for t in q:
                left=q[t][cursor[t]:]
                if left:
                    fee,path=y.occ_path_cost(y.s.team(t).tile_id,left[0].u)
                    if not path:owed+=250
                    else:owed+=max(0,fee-y.eng.move_food_cost(y.s,left[0].u))
                for v in left:
                    if v.day>max(m.s1_end,stop) and t!=0:break
                    if v.day>p[0][back].day:break
                    if not v.portal and v.u not in y.s.occupied_tiles:
                        owed+=m.post_cost[v.u]-m.base_exp[v.u]/m.marginal_ev_cutoff
                        if v.day<=best.bagua_day:owed+=m.pre_tax[v.u]
            lag=sum(1 for t in (g,h) for v in q[t][cursor[t]:] if v.day<=stop)
            value=y.pure_exp()/m.marginal_ev_cutoff+y.s.food-owed-lag*12
            kind=(idx,i,j,bits,cut,g,tuple(side[0]),tuple(side[h]),tuple(side[g]),track[0])
            candidates.append((value,kind,b,q))
            if len(candidates)>1800:
                candidates.sort(key=lambda x:x[0],reverse=True)
                candidates=candidates[:1080]+rng.sample(candidates[1080:],120)
    log('pass',len(candidates),dict(stats),round(perf_counter()-started,2))
    rng.shuffle(candidates);candidates.sort(key=lambda v:-v[0])
    front=[];high=-1;tie=-1;archived=0;used=set()
    while candidates and perf_counter()+2<deadline:
        idx=rng.randrange(len(candidates)) if len(rows)%9==8 else next((k for k,item in enumerate(candidates) if item[1][0] not in used),0)
        price,shape,b,q=candidates.pop(idx)
        used.add(shape[0])
        choices=[(b,q)]
        if len(rows)%13==12 and args.get('beam',True):
            ends,detail=day_beam(b,q,min(m.s2_end+1,m.playable_days-1),min(deadline,perf_counter()+5),rng,width=3,tilt=len(rows))
            choices.extend((z,remaining(z,q,c)) for _,z,c in ends[:2])
        for start,plan in choices:
            if perf_counter()+1>=deadline:break
            z,r=finish(start,plan,'elastic',deadline,len(rows))
            if not z:stats['blocked']+=1;continue
            value=z.pure_exp()
            rows.append([round(price,1),shape,value,z.s.food,z.bagua_day,z.camp_food_gained,z.total_otm,r['left'],start.s.day])
            if len(rows)%18==1 or value>=high:log('paired',*rows[-1])
            if value>high or (value==high and (tie<z.s.food or archived<3)):
                if value>high:tie=-1;archived=0
                high=value;tie=max(tie,z.s.food);archived+=1
                log.offer(z,'stairs')
    return dict(initial=best.pure_exp(),high=high,rows=rows,stats=dict(stats),unique=len(seen),corridors=len(corridors))

