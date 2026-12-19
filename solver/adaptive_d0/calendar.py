"""Calendar beam for a set of crew itineraries. Only actual game states are expanded."""
from __future__ import annotations
from collections import Counter
from itertools import permutations
from random import Random
from time import perf_counter
from .rebuild import Visit,extract,play,polish

def take(s,t,v):
    u=v.u
    if v.portal:
        entry=s.mm.portals[u]
        if v.fly:return s.scroll_and_resolve(t,entry,wait_days_if_needed=False)
        return s.fixed_teleport(t,entry,wait_days_if_needed=False)
    if u in s.s.occupied_tiles:return True
    if v.fly:return s.scroll_and_resolve(t,u,wait_days_if_needed=False)
    return s.move_and_resolve(t,u,wait_days_if_needed=False)

def remaining(z,paths,cursor):
    return {t:[Visit(z.s.team(t).tile_id,0,z.s.day)]+p[cursor[t]:] for t,p in paths.items()}

def day_beam(base,paths,stop,deadline,rng,width=3,tilt=0):
    """Ration competing legs by actual feasibility and the next camp price cliff."""
    m=base.mm
    teams=sorted(paths)
    orders=list(permutations(teams)) if len(teams)<5 else [tuple(teams)]
    camps=set(m.camps)
    cap=base.d.season['max_action_storage']
    daily=base.d.season['daily_action_recovery']
    rho=m.marginal_ev_cutoff
    reward={}
    for d in range(base.s.day,min(m.playable_days,stop+1)+1):reward[d]=base.eng.camp_food(d) or 0
    cpos={t:[i for i,v in enumerate(p) if v.u in camps] for t,p in paths.items()}
    unlock={t:max((i for i,v in enumerate(p) if v.u in m.badge_set),default=0) for t,p in paths.items()}
    stats=Counter()
    frontier=[(0.,base,dict.fromkeys(teams,1))]
    for d in range(base.s.day,min(m.playable_days,stop+1)):
        children=[]
        end=next((b for _,_,b,_ in m.camp_stages if b>=d),m.playable_days)
        for _,prior,begin in frontier:
            for i,order in enumerate(orders):
                if perf_counter()>deadline:return frontier,stats
                z=prior.clone()
                cur=begin.copy()
                for _turn in range(4):
                    prev=sum(cur.values())
                    for t in order:
                        p=paths[t]
                        while cur[t]<len(p):
                            j=cur[t];v=p[j]
                            if not z.eng.has_bagua(z.s) and j>unlock[t] and (i+tilt)%6!=5:break
                            if d<stop-1 and j>unlock[t] and not any(c>=j for c in cpos[t]) and v.day>stop:break
                            if (i+tilt)%3==2 and v.day>d+2 and j>unlock[t] and not any(j<=c<=j+10 for c in cpos[t]):break
                            if not take(z,t,v):break
                            cur[t]+=1
                            stats['visits']+=1
                            if v.u in camps and (i+tilt)%2:break
                    if sum(cur.values())<=prev:break
                # Estimate the value of having each chain within reach of the next bonus.
                soon=0;lag=0;waste=0
                for t in teams:
                    a=z.team_ap_avail(t)
                    lag+=max(0,unlock[t]-cur[t]+1)
                    waste+=max(0,a+daily-cap) if cur[t]<=unlock[t] else 0
                    w=next((c for c in cpos[t] if c>=cur[t]),None)
                    if w is not None:
                        shortage=max(0,w-cur[t]-a-daily*(end-d))
                        soon+=min(1.,max(0.,1.-shortage/7))*.45+1/(1+(w-cur[t])/5)
                z.end_day()
                amount=z.pure_exp()/rho+z.s.food
                value=amount+(z.camp_food_gained*.28 if d<end else 0)-lag*42-waste*4+soon*16
                children.append((value,z,cur))
                stats['calendar_branches']+=1
        children.sort(key=lambda a:-a[0])
        frontier=[];seen=set()
        # Keep complete decision-relevant states separate in the beam.
        for value,z,cursor in children:
            sig=(tuple(cursor.items()),z.s.food,z.s.exp,z.s.teleport_scrolls,z.s.conquest_points,
                 tuple((a.tile_id,a.action_times,tuple(a.buff_ids),tuple((b.kind,b.remaining) for b in a.strategic_buffs)) for a in z.s.teams),
                 frozenset(z.s.occupied_tiles))
            if sig in seen:continue
            seen.add(sig)
            frontier.append((value,z,cursor))
            if len(frontier)>=width:break
        if not frontier:break
    return frontier,stats

def finish(z,p,policy,deadline,seed):
    result,stats=play(z,p,policy)
    if stats['left']>60:return None,stats
    if result.s.food>55 or result.s.day<result.mm.playable_days:
        polish(result,variant=seed,deadline=min(deadline,perf_counter()+4))
    result.close_remaining_days()
    return result,stats

def search(base,paths,active,args,log,deadline):
    rng=Random(args['seed'])
    stats=[];seen=set()
    best=active
    for i in range(9):
        if perf_counter()+5>deadline:break
        stop=min(base.mm.s2_end+rng.randint(1,4),base.mm.playable_days-1)
        beam,details=day_beam(base,paths,stop,deadline-3,rng,width=rng.randint(3,7),tilt=i)
        log('calendar',i,dict(details))
        for value,z,cursor in beam:
            if perf_counter()+1>deadline:break
            h=tuple(z.lines)
            if h in seen:continue
            seen.add(h)
            p=remaining(z,paths,cursor)
            result,r=finish(z,p,'original' if i%3 else 'elastic',deadline,i)
            if not result:continue
            stats.append([i,value,result.pure_exp(),result.s.food,result.bagua_day,result.camp_food_gained,result.total_otm,r['left']])
            log('replay',stats[-1])
            if result.pure_exp()>best.pure_exp():
                best=result;log.offer(best,'calendar')
    return dict(initial=active.pure_exp(),best=best.pure_exp(),stats=stats)

