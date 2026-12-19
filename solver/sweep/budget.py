"""One shared integer food budget for exchanges along all three physical trails."""
from collections import Counter,defaultdict
from itertools import permutations
import warnings

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix


def trade_ears(base,trails,slack,*,seconds=5.,extra_ap=None,depth=0,windows=0,
               price_merchants=False):
    from solver.macro.wings import high_tiles
    mm=base.mm
    owned=base.s.occupied_tiles
    step=base.eng._bagua_move_occ
    counts=Counter(v for p in trails.values() for v in p[1:])
    mandatory=high_tiles(mm,occupied=owned)|{u for u in counts if mm.d.tiles[u].type in (301,304,305,306)}
    if price_merchants:
        mandatory.difference_update(mm.merchants)
    fresh={v for v in mm.G if v not in owned and not counts[v] and mm.base_exp[v]>0}
    max_buffs=int(mm.d.buffs["max_buffs_per_team"])
    team_trials={t:Counter(u for u in p[1:] if u not in owned and mm.d.tiles[u].type==203) for t,p in trails.items()}
    trial_room={t:max_buffs-len(base.s.team(t).buff_ids)-len(team_trials[t]) for t in trails}
    choices=[]
    slots=defaultdict(list)
    tiles=defaultdict(list)
    def offer(t,i,j,original,extra):
        delta=Counter(extra)
        delta.subtract(original)
        delta={u:n for u,n in delta.items() if n}
        if not delta:
            return
        food=xp=repeat=ap=d_tr=0
        for u,n in delta.items():
            before=counts[u]
            first=int(u not in owned)*(int(before+n>0)-int(before>0))
            if first<0 and u in mandatory:
                return
            food+=first*mm.post_cost[u]+(n-first)*step
            xp+=first*mm.base_exp[u]
            repeat+=n-first
            ap+=first*int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)
            if u not in owned and mm.d.tiles[u].type==203:
                bt=team_trials[t][u]
                d_tr+=int(bt+n>0)-int(bt>0)
        if food>=0 and xp<=0:
            return
        if d_tr>trial_room[t]:
            return
        k=len(choices)
        choices.append((t,i,j,tuple(extra),food,xp,repeat,ap,d_tr))
        for e in range(i,j):
            slots[t,e].append(k)
        for u in delta:
            tiles[u].append(k)
    def excursions(t,p,i):
        a=p[i]
        last=i+1==len(p)
        b=None if last else p[i+1]
        if b is not None and mm.portals.get(a)==b:
            return
        # Enumerate longer zero-OTM ears and attached loops. A loop pays
        # one owned step when it returns to the already visited entry.
        layer=[(0.,a,())]
        for size in range(1,depth+1):
            new=[]
            for price,u,walk in layer:
                for v in mm.G[u]:
                    if v not in fresh or v in walk:
                        continue
                    loss=mm.post_cost[v]-mm.base_exp[v]/mm.marginal_ev_cutoff
                    if price+loss>26.:
                        continue
                    new.append((price+loss,v,walk+(v,)))
            layer=[]
            ends=set()
            offers=[]
            for price,v,walk in sorted(new):
                if last or b in mm.G[v]:
                    offers.append((price,walk))
                elif a in mm.G[v] and size>=3:
                    offers.append((price+step,walk+(a,)))
                if v not in ends and len(layer)<12:
                    layer.append((price,v,walk))
                    ends.add(v)
            if size>=3 or last:
                for _,walk in sorted(offers)[:2]:
                    offer(t,i,i+1,(),walk)
            if not layer:
                break
    def district_columns():
        # A sweep exchange can span several compulsory tiles. Keep their
        # coverage and collect columns with different food/EXP trade-offs.
        candidates=[]
        for t,p in trails.items():
            for i in range(len(p)-4):
                for size in (4,6,8):
                    j=i+size
                    if j>=len(p) or p[i]==p[j] or any(mm.portals.get(a)==b for a,b in zip(p[i:j],p[i+1:j+1])):
                        continue
                    old=Counter(p[i+1:j])
                    keep={u for u,n in old.items() if u in mandatory and counts[u]==n}
                    if not 1<=len(keep)<=4:
                        continue
                    regret=sum(step*n if u in owned else step*(n-1)+max(0.,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff)
                               for u,n in old.items())
                    if regret>0:
                        candidates.append((-regret/size,t,i,j,keep))
        used=Counter()
        taken=0
        for _,t,i,j,keep in sorted(candidates,key=lambda a:a[:4]):
            if max(used[t,k] for k in range(i,j))>=2:
                continue
            for k in range(i,j):
                used[t,k]+=1
            taken+=1
            p=trails[t]
            a,b=p[i],p[j]
            original=p[i+1:j]
            old=Counter(original)
            anchors=sorted(keep-{a,b})
            bits={u:1<<n for n,u in enumerate(anchors)}
            full=(1<<len(anchors))-1
            distance={u:mm.bfs_dist(u,use_tp=False) for u in anchors+[b]}
            orders={}
            for mask in range(full+1):
                need=[u for u in anchors if not bits[u]&mask]
                orders[mask]=[(q[0],sum(distance[y].get(x,999) for x,y in zip(q,q[1:]+(b,))))
                              for q in permutations(need)] if need else [(b,0)]
            limit=j-i+3
            layer=[(a,(),0,0,0)]
            found={}
            for length in range(1,limit+1):
                pool={}
                for u,walk,mask,food,reward in layer:
                    for v in mm.G[u]:
                        if v==b:
                            if mask==full and walk:
                                found.setdefault((food,reward),walk)
                            continue
                        if v==a or v in walk:
                            continue
                        new_mask=mask|bits.get(v,0)
                        bound=min(distance[first].get(v,999)+tail for first,tail in orders[new_mask])
                        if length+bound>limit:
                            continue
                        paid=v in owned or counts[v]>old[v]
                        f=food+(step if paid else mm.post_cost[v])
                        x=reward+(0 if paid else mm.base_exp[v])
                        path=walk+(v,)
                        estimate=f-x/mm.marginal_ev_cutoff+bound*1.5
                        key=v,new_mask,f//80
                        val=(estimate,f,path,x)
                        if key not in pool or val<pool[key]:
                            pool[key]=val
                labels=sorted(pool.items(),key=lambda it:it[1])[:20]
                layer=[(v,path,m,f,x) for (v,m,_),(_,f,path,x) in labels]
                if not layer:
                    break
            best_x=-1
            for (f,x),walk in sorted(found.items(),key=lambda it:(it[0][0],-it[0][1])):
                if x>best_x:
                    offer(t,i,j,original,walk)
                    best_x=x
            if taken>=windows:
                break
    def reversals(t, p):
        # Reversing the middle keeps its complete prize set. Only the
        # junctions change. Reject a flip that reverses a portal crossing.
        for i in range(len(p)-3):
            for left in range(i+1, i+4):
                if left >= len(p) or p[left] in mm.portals:
                    break
                if left > i+1 and p[left-1] in mandatory:
                    break
                for right in range(left+1, min(left+64,len(p)-1)):
                    if p[right] in mm.portals:
                        break
                    if p[right] not in mm.G[p[i]]:
                        continue
                    for j in range(right+1,min(right+4,len(p))):
                        if j > right+1 and p[j-1] in mandatory:
                            break
                        if p[j] in mm.G[p[left]] and j-right+left-i>2:
                            offer(t,i,j,p[i+1:j],p[left:right+1][::-1])

    for t,p in trails.items():
        if price_merchants:
            reversals(t, p)
        # Include the terminal edge in the conflict set. A selected trim
        # must also prevent appending an extension to the deleted endpoint.
        for i in range(len(p)-2, max(-1,len(p)-10), -1):
            v=p[i+1]
            if v in mandatory or mm.portals.get(p[i])==v:
                break
            if v not in owned and mm.ev_ratio[v]>=mm.marginal_ev_cutoff:
                break
            offer(t,i,len(p),p[i+1:],())
        if depth:
            for i in range(len(p)):
                excursions(t,p,i)
        for i,a in enumerate(p[:-1]):
            b=p[i+1]
            if mm.portals.get(a)==b:
                continue
            na=set(mm.G[a])
            nb=set(mm.G[b])
            for v in na & nb & fresh:
                offer(t,i,i+1,(),(v,))
            # Two adjacent new visits form an interchangeable ear on an arc.
            for v in na & fresh:
                for w in set(mm.G[v]) & nb & fresh:
                    offer(t,i,i+1,(),(v,w))
            if i+2<len(p):
                c=p[i+2]
                if mm.portals.get(b)==c or b in mandatory:
                    continue
                nc=set(mm.G[c])
                if c in na:
                    offer(t,i,i+2,(b,),())
                for v in na & nc & fresh:
                    offer(t,i,i+2,(b,),(v,))
                for v in na & nc - {b}:
                    if v in owned or counts[v]:
                        offer(t,i,i+2,(b,),(v,))
                for v in na & fresh:
                    for w in set(mm.G[v]) & nc & fresh:
                        offer(t,i,i+2,(b,),(v,w))
            for j in range(i+3,min(len(p),i+10)):
                interior=p[i+1:j]
                if any(u in mandatory and counts[u]<=interior.count(u) for u in interior):
                    break
                if any(mm.portals.get(u)==v for u,v in zip(p[i:j],p[i+1:j+1])):
                    break
                c=p[j]
                if c in na:
                    offer(t,i,j,interior,())
                for v in na & set(mm.G[c]) & fresh:
                    offer(t,i,j,interior,(v,))
                if slack<0 or depth:
                    reach={a:None}
                    queue=[a]
                    for _ in range(min(6,len(interior)+3)):
                        layer=[]
                        for u in queue:
                            for v in mm.G[u]:
                                if v in reach or (v!=c and v not in owned and counts[v]<=interior.count(v)):
                                    continue
                                reach[v]=u
                                layer.append(v)
                        if c in reach:
                            via=[]
                            v=reach[c]
                            while v is not None and v!=a:
                                via.append(v)
                                v=reach[v]
                            offer(t,i,j,interior,via[::-1])
                            break
                        queue=layer
    if windows:
        district_columns()
    if not choices:
        return None,{}
    rows,cols,data,lb,ub=[],[],[],[],[]
    def constraint(c,lower,upper):
        r=len(lb)
        for i,x in c:
            rows.append(r);cols.append(i);data.append(x)
        lb.append(lower);ub.append(upper)
    for group in [*slots.values(),*tiles.values()]:
        if len(group)>1:
            constraint([(i,1.) for i in group],0.,1.)
    constraint([(i,e[4]) for i,e in enumerate(choices)],-np.inf,slack)
    if extra_ap is not None:
        for team,room in extra_ap.items():
            constraint([(i,e[7]) for i,e in enumerate(choices) if e[0]==team and e[7]],-np.inf,room)
    for team,room in trial_room.items():
        terms=[(i,e[8]) for i,e in enumerate(choices) if e[0]==team and e[8]]
        if terms:
            constraint(terms,-np.inf,max(0,room))
    obj=np.array([-v[5]+.00004*v[4]+.001*v[6] for v in choices])
    A=coo_matrix((data,(rows,cols)),shape=(len(lb),len(obj))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
        fit=milp(obj,integrality=np.ones(len(obj),np.uint8),bounds=Bounds(0.,1.),
                 constraints=LinearConstraint(A,lb,ub),options={"threads":1,"time_limit":seconds,"mip_rel_gap":0.})
    if fit.x is None:
        return None,{}
    selected=[choices[i] for i in np.flatnonzero(fit.x>.5)]
    if not selected:
        return None,{}
    new={t:list(p) for t,p in trails.items()}
    for t,i,j,extra,*_ in sorted(selected,key=lambda v:-v[1]):
        new[t][i+1:j]=extra
    return new,dict(options=len(choices),selected=len(selected),net_food=sum(v[4] for v in selected),
                    net_exp=sum(v[5] for v in selected),status=int(fit.status))
