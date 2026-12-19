"""Price individual network deviations against a sparse budget repair table."""
from __future__ import annotations
from time import perf_counter
from random import Random
from collections import Counter,defaultdict
from .rebuild import offers,apply,dependencies,extract,Visit,play,polish
from .calendar import finish,day_beam,remaining

def option_key(e):
    return e.exp,e.cost,e.trials
def footprint(e):
    return set(e.changes)|{(e.team,j) for j in range(e.a,e.b)}
def table(m,groups,depth=7,budget=660):
    """Anonymous knapsack. Units near a neutral exchange are cheap to combine.

    Repetition, overlap, AP, trial and reachability constraints are handled at
    instantiation or replay. The table is a proposal pool only.
    """
    states={(0,0):()}
    free=[k for k in groups if k[2]<=0 and (k[0] or k[1])]
    used={}
    for q in range(depth):
        fresh={}
        for (x,y),chain in states.items():
            for key in free:
                gain,cost,trial=key
                n=x+gain;d=y+cost
                if abs(d)>budget or n-m.marginal_ev_cutoff*d < -18:continue
                if (n,d) in used or (n,d) in fresh:continue
                if chain.count(key)>=len(groups[key]):continue
                fresh[n,d]=chain+(key,)
        used.update(states)
        states=fresh
    used.update(states)
    return [(x,y,ch) for (x,y),ch in used.items()]

def combinations(m,paths,owned,active,rng,stage,stats,offset=0):
    options=offers(m,paths,owned,rng,rng.randint(5,8),rng.randint(7,16),True)
    keep=dependencies(m,paths,owned)
    timely={t.team_id:m.d.buffs['max_buffs_per_team']-len(t.buff_ids) for t in active.s.teams}
    groups=defaultdict(list);entry=defaultdict(list)
    for e in options:
        if stage%4!=3 and not keep.isdisjoint(e.changes):continue
        reward=e.exp-e.cost*m.marginal_ev_cutoff
        day=paths[e.team][e.a].day
        if day>m.s2_end+4 and reward>=-4 and abs(e.cost)<800 and len(e.changes)<19 and e.trials<=timely[e.team]:
            groups[option_key(e)].append(e)
        if reward>=.05 or (stage%3==2 and reward>=-2 and e.early):
            entry[e.early,e.exp,e.cost,e.trials].append(e)
    summary=table(m,groups,depth=8)
    stats.update(options=len(options),unique_types=len(groups),states=len(summary),first=len(entry))
    plans=[]
    for typ,leads in entry.items():
        early,exp,fee,trial=typ
        compatible=[(gain+exp,cost+fee,ch) for gain,cost,ch in summary if cost+fee<=active.s.food+offset and gain+exp>0]
        compatible.sort(key=lambda v:(-v[0],len(v[2]),v[1]))
        for gain,cost,ch in compatible[:12]:
            plans.append((gain,cost,ch,leads))
    plans.sort(key=lambda x:(-x[0],len(x[2]),x[1]))
    stats['plans']+=len(plans)
    for j in range(140):
        if not plans:return
        if j<2*len(plans):gain,cost,ch,leads=plans[j%len(plans)]
        else:gain,cost,ch,leads=rng.choice(plans[:12])
        lead=rng.choice(leads);chosen=[lead]
        claimed=footprint(lead)
        free=timely.copy();free[lead.team]-=lead.trials
        if free[lead.team]<0:continue
        for key in sorted(ch,key=lambda k:len(groups[k])):
            items=groups[key]
            start=rng.randrange(len(items))
            for e in items[start:]+items[:start]:
                if e.trials>free[e.team] or not claimed.isdisjoint(footprint(e)):continue
                if paths[e.team][e.a].day>=m.playable_days and e.cost>0 and j%3:continue
                chosen.append(e);claimed.update(footprint(e));free[e.team]-=e.trials
                break
            else:break
        else:yield chosen,gain,cost

def optimize(base,paths,active,args,log,deadline):
    m=base.mm; rng=Random(args['seed'])
    initial=active.pure_exp();high=initial
    counters=Counter();seen=set();rows=[]
    lock=base.lines.copy()
    for stage in range(16):
        if perf_counter()+2>=deadline:break
        start=perf_counter()
        n=0
        for edits,gain,cost in combinations(m,paths,base.s.occupied_tiles,active,rng,stage,counters):
            if perf_counter()+1>=deadline:break
            sig=tuple(sorted((e.team,e.a,e.b,e.inside) for e in edits))
            if sig in seen:continue
            seen.add(sig)
            cand=apply(paths,edits)
            kind='elastic'
            cases=[(base,cand,kind)]
            if n%6==3 and any(e.early for e in edits):
                beam,stats=day_beam(base,cand,min(m.s2_end+1,m.playable_days),min(deadline,perf_counter()+6),rng,width=3,tilt=stage+n)
                counters.update(stats)
                for _,b,c in beam[:2]:cases.append((b,remaining(b,cand,c),'original'))
            for z,trial,order in cases:
                if perf_counter()+.8>=deadline:break
                y,r=finish(z,trial,order,deadline,stage)
                if not y:counters['blocked']+=1;continue
                value=y.pure_exp()
                rows.append([stage,z.s.day,order,len(edits),gain,cost,value,y.s.food,r['left'],y.camp_food_gained,y.total_otm,y.wm_gained])
                if n<3 or value>high:log('pricing',rows[-1])
                if value>high:
                    high=value;log.offer(y,'residue')
                    log('accepted edits',sig)
                    active=y;base,paths=extract(m,y.lines,len(lock))
                    break
            else:
                n+=1
                if n>=22:break
                continue
            break
        log('round',stage,n,len(seen),high,round(perf_counter()-start,2),dict(counters))
        if stage>=3 and n==0 and high==initial:break
    return dict(initial=initial,high=high,stats=dict(counters),rows=rows,unique=len(seen))

