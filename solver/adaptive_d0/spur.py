"""Co-design pre-tower service and the paid walk to a later prize.

Retain an observed physical target and flight interface locally. A low new-cell
cost before the tower can be preferable to an additional charged capture later.
Allow the same edge to be used in both directions, without charging two first hits.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from time import perf_counter
from random import Random
from itertools import pairwise
import networkx as nx
from .tide import Walk,flag,hint_walk,cp
from .rebuild import Visit,play,extract,apply,offers,dependencies
from .calendar import finish,remaining
from .residue import table,footprint,option_key

def spurs(m,p):
    towers=dict(m.wm_towers)
    for t,row in p.items():
        for j,v in enumerate(row):
            if v.u not in towers or j+2>=len(row) or row[j+1].fly:continue
            k=next((i for i in range(j+1,min(len(row),j+13)) if row[i].fly or row[i].portal),0)
            if not k or k-j<=1 or not row[k].fly or row[k-1].u not in m.wm_super_targets:continue
            if any(w.u in m.wm_super_targets for w in row[j+1:k-1]):continue
            indices=[i for i in range(max(1,j-42),j-2) if row[i].portal or row[i].fly or row[i].u in set(m.merchants)|set(m.camps) or i==j-10]
            if not indices:continue
            last=max([i for i in indices if row[i].portal or row[i].fly] or [indices[0]])
            for start in indices:
                if start<last:continue
                if any(w.u in set(dict(m.supply_towers+m.wm_towers+m.swift_towers))|m.badge_set or w.fly or w.portal for w in row[start+1:j]):continue
                yield t,start,j,k

def region(m,base,p,s,rng,k):
    t,a,b,c=s
    row=p[t];root=row[a].u;tower=row[b].u;tip=row[c-1].u
    old=set(base.s.occupied_tiles)|{w.u for q in p.values() for w in q if w.line<=row[a].line}
    old|={m.portals[w.u] for q in p.values() for w in q if w.portal and w.line<=row[a].line}
    elsewhere={w.u for h,q in p.items() for i,w in enumerate(q) if not (h==t and a<=i<c) and w.line>row[a].line}
    used={v.u for v in row[a:c]}
    avoid=(set(m.portals)|set(m.badge_set)|set(dict(m.supply_towers+m.wm_towers+m.swift_towers))|set(m.wm_super_targets)|elsewhere)-used
    nodes=used.copy()
    for i in range(rng.choice((1,2,2,3,4))):nodes.update({v for u in nodes for v in m.G[u]}-avoid)
    nodes-=avoid
    graph=nx.Graph(m.G.subgraph(sorted(nodes)))
    before=[root];after=[tower];history=old.copy()
    for i in range(a+1,c):
        u=row[i].u
        seq=before if i<=b else after
        if u in m.G[seq[-1]]:seq.append(u)
        else:
            try:seq.extend(nx.shortest_path(graph.subgraph(history|{u}),seq[-1],u)[1:])
            except (nx.NetworkXNoPath,nx.NodeNotFound):return
        history.add(u)
    return graph,old,before,after

def build(m,base,p,base_score,s,rng,k,deadline,stats):
    data=region(m,base,p,s,rng,k)
    if not data:return
    g,old,left,right=data
    t,a,b,c=s
    root=left[0];tower=left[-1];tip=right[-1]
    stages=Counter(left[1:]+right[1:]);used=set(stages)-old
    chores=used&(set(m.merchants)|set(m.camps))
    fixed=chores.copy()
    if k%6==4 and fixed:fixed.remove(rng.choice(sorted(fixed)))
    model=cp.CpModel()
    A=Walk.make(model,g,{root:1},{tower:1},{tower}|fixed,root)
    B=Walk.make(model,g,{tower:1},{tip:1},{tip},tower)
    model.add(A.on[tip]==0)
    hint_walk(model,A,left,set(g));hint_walk(model,B,right,set(g))
    cost=[];value=[];prize=[];post=[];trials=[];fresh=[];model_use={}
    walk=m.eng._bagua_move_occ;rho=m.marginal_ev_cutoff
    usual_cost=sum(m.post_cost[u] for u in used)+(sum(stages.values())-len(used))*walk
    usual_exp=sum(m.base_exp[u] for u in used)
    gap=max(0,dict(m.wm_towers)[tower]-(c-b))
    limit=0 if k%3==0 else rng.randint(1,min(6,gap)) if gap else 0
    charge_est=max((m.base_exp[u] for u in m.G if m.d.tiles[u].type in (201,203,303)),default=0)
    preferred=0 if k%4==0 else rng.choice([1,1,2,3])
    for u in sorted(g):
        hits=A.count[u]+B.count[u]
        if u in old:
            cost.append(walk*hits)
            continue
        take=flag(model,[A.on[u],B.on[u]])
        model.add_hint(take,int(u in used));model_use[u]=take
        cost.append(m.post_cost[u]*take+walk*(hits-take))
        value.append(m.base_exp[u]*take)
        fresh.append(take)
        if u not in (tower,tip):
            post.append(take-A.on[u])
            # Only a forecast. The real charge sequence is always evaluated in play().
            merit=round(.4*(m.base_exp[u]-charge_est))
            prize.append(merit*(take-A.on[u]))
        if m.d.tiles[u].type==203:trials.append(take-int(u in used))
        if u in set(m.camps)&used:model.add(take==1)
    model.add(sum(trials)<=m.d.buffs['max_buffs_per_team']-len(base_score.s.team(t).buff_ids))
    model.add(sum(post)<=limit)
    food=sum(cost)-usual_cost
    gain=sum(value)+sum(prize)-usual_exp
    if k%6==0:
        model.add(food<=base_score.s.food)
        model.maximize(5000*gain-food)
    else:
        model.add(food<=rng.choice([0,160,350,680,1024])+base_score.s.food)
        model.add(food>=-rng.choice([200,550,1200]))
        noise=sum(rng.randrange(-preferred,preferred+1)*y for u,y in model_use.items())
        model.maximize(136*gain-45*food+noise*48)
    engine=cp.CpSolver();opt=engine.parameters
    opt.num_workers=1;opt.random_seed=rng.randrange(1<<28)
    opt.linearization_level=2;opt.max_presolve_iterations=1
    opt.cp_model_probing_level=0;opt.symmetry_level=0
    opt.cp_model_presolve=k%4!=0
    cuts=0
    for n in range(24):
        left_time=deadline-perf_counter()
        if left_time<.1:break
        opt.max_time_in_seconds=min(left_time,max(.6,left_time*.38))
        res=engine.solve(model)
        stats[engine.status_name(res)]+=1
        if res not in (cp.FEASIBLE,cp.OPTIMAL):return
        x,n=A.decode(model,engine);y,l=B.decode(model,engine)
        cuts+=n+l;stats['cuts']+=n+l
        if x and y:
            rem=old.copy();items=[]
            for u in x[1:]+y[1:]:
                if u not in rem:items.append(u);rem.add(u)
            if len(items)<2:return
            stats['connected']+=1
            return items,engine.value(gain),engine.value(food),[len(g),cuts,engine.value(sum(post)),len(x),len(y)]
        if not n+l:break

def repairs(m,p,base,original,rng):
    opts=offers(m,p,base.s.occupied_tiles,rng,5,15,True)
    keep=dependencies(m,p,base.s.occupied_tiles)
    legal=defaultdict(list)
    for e in opts:
        if p[e.team][e.a].day<=m.s2_end+12 or e.trials>0 or e.cost==e.exp==0:continue
        if e.exp-e.cost*m.marginal_ev_cutoff< -3.5 or not keep.isdisjoint(e.changes):continue
        legal[option_key(e)].append(e)
    return legal,table(m,legal,depth=9,budget=1150)

def cashout(m,paths,initial,groups,prices,gain,delta,blocked,rng):
    eligible=[(g+gain,f+delta,ch) for g,f,ch in prices if f+delta<=initial.s.food and g+gain>=-25]
    eligible.sort(key=lambda x:(-x[0],len(x[2]),x[1]))
    for g,f,ch in eligible[:8]:
        patches=[];busy=set(blocked)
        for typ in sorted(ch,key=lambda x:len(groups[x])):
            items=groups[typ]
            rng.shuffle(items)
            for e in items:
                key=footprint(e)
                if not busy.isdisjoint(key):continue
                patches.append(e);busy.update(key);break
            else:break
        else:
            yield apply(paths,patches),g,f,len(patches)
            if not patches:return

def optimize(base,p,original,args,log,deadline):
    rng=Random(args['seed']);m=base.mm;regions=list(spurs(m,p))
    if not regions:return dict(skip='no tower flight interface')
    log('windows',regions)
    initial=original.pure_exp();hi=(-1,-1);stats=Counter();seen=set();rows=[]
    groups,prices=repairs(m,p,base,original,rng)
    for k in range(280):
        if perf_counter()+2>=deadline:break
        if k%len(regions)==0:rng.shuffle(regions)
        s=regions[k%len(regions)];t,a,b,c=s
        ans=build(m,base,p,original,s,rng,k,min(deadline-1,perf_counter()+args.get('model_s',6)),stats)
        if k%5==0:log('spur',k,dict(stats),len(seen))
        if not ans:continue
        items,gain,food,info=ans
        row=p[t]
        sig=tuple(v.u for v in row[:a+1])+tuple(items)
        if sig in seen:continue
        seen.add(sig)
        old=[v.u for v in row[a+1:c]]
        changes=[v for v in items if v not in old]
        tests=[(p,gain,food,0)]
        tests.extend(list(cashout(m,p,original,groups,prices,gain,food,changes,rng))[:2])
        if len(tests)>1 and tests[-1][-1]==0:tests.pop()
        for plan,pred,cost,patches in tests:
            if perf_counter()+.7>=deadline:break
            q={h:list(v) for h,v in plan.items()}
            n=items.index(row[b].u)
            timeline=[]
            for i,u in enumerate(items):
                j=a+1+int((b-a-1)*i/max(n,1)) if i<=n else b+1+int((c-b-2)*(i-n-1)/max(1,len(items)-n-2))
                when=row[min(j,c-1)]
                timeline.append(Visit(u,when.line,when.day))
            q[t][a+1:c]=timeline
            z,r=finish(base,q,'elastic',deadline,k)
            if not z:stats['blocked']+=1;continue
            value=(z.pure_exp(),z.s.food)
            rec=[k,s,info,pred,cost,patches,*value,z.total_otm,z.wm_gained,z.camp_food_gained,r['left']]
            rows.append(rec)
            if value>=hi or len(rows)%10==1:log('repriced',rec)
            if value>hi:
                hi=value;log.offer(z,'tower spur')
    return dict(initial=initial,high=hi,unique=len(seen),stats=dict(stats),rows=rows)

