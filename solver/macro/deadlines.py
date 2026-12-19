"""Geographic camp insertion at the two reward cliffs on a generated schedule."""
from itertools import pairwise,permutations

from solver.macro.rethread import _landmarks, rethread
from solver.macro.wings import high_tiles


def residual_prices(source):
    import networkx as nx
    mm=source.mm
    fresh=set(mm.G)-source.s.occupied_tiles
    charges={}
    high=high_tiles(mm)
    # Removing a candidate corridor can form an island even if none of its
    # vertices is an articulation point at the beginning of construction.
    # Price the contacts between components of the *forecast* final footprint.
    for members,scale in ((fresh,1.),(fresh & high,.65)):
        groups=list(nx.connected_components(mm.G.subgraph(members)))
        owner={u:i for i,part in enumerate(groups) for u in part}
        for u in source.s.occupied_tiles:
            adjacent={owner[v] for v in mm.G[u] if v in owner}
            if len(adjacent)>1:
                charges[u]=charges.get(u,0.)+scale*min(2,len(adjacent)-1)*12.
        for group in groups:
            if len(group)<=4 and group & high:
                for u in group:
                    charges[u]=charges.get(u,0.)-scale*5.
    return charges


def weave_camps(source,donor):
    """Merge a high-reward camp order with a second macro's ordered merit and supply jobs."""
    base,jobs,cut,pretiles=_landmarks(source,False,True)
    other,_,_,_=_landmarks(donor,False,True)
    mm=base.mm
    camps=set(mm.camps)-base.s.occupied_tiles
    actors=[t.team_id for t in base.s.teams]
    def crew_cost(order):
        return sum(mm.bfs_dist(other.s.team(t).tile_id,use_tp=True).get(base.s.team(h).tile_id,len(mm.G))+
                   18*int(other.team_has_wm(t)!=base.team_has_wm(h)) for t,h in zip(actors,order))
    mapping=dict(zip(actors,min(permutations(actors),key=crew_cost)))
    camp_order={t:[] for t in actors}
    desired={}
    day=1
    for line in donor.lines:
        p=line.split()
        if p and p[0].startswith('Day'):
            day=int(p[0][3:])
        if len(p)>=3 and p[0]=='OCCUPY' and int(p[2]) in camps:
            u=int(p[2])
            camp_order[mapping[int(p[1][1:])]].append(u)
            desired[u]=day
    days=[]
    day=1
    for line in source.lines:
        if line.startswith('Day'):
            day=int(line[3:])
        days.append(day)
    if set(desired)!=camps:
        return None
    routes={}
    for t in actors:
        fixed=[x for x in jobs[t] if x[1] not in camps]
        collection=camp_order[t]
        # Each label preserves the internal order of both input itineraries.
        # Its last endpoint is fixed by the two cursors and the last list used.
        states={(0,0,0):(0.,[],base.s.team(t).tile_id)}
        for _ in range(len(fixed)+len(collection)):
            new={}
            for (i,j,_),(cost,order,pos) in states.items():
                choices=[]
                if i<len(fixed):
                    choices.append((i+1,j,0,fixed[i][1],0.))
                if j<len(collection):
                    u=collection[j]
                    when=days[fixed[i-1][0]] if i else base.s.day
                    hot=fixed[i][2] if i<len(fixed) else False
                    delay=max(0,(source.eng.camp_food(desired[u]) or 0)-(source.eng.camp_food(when) or 0))
                    price=delay+4*max(0,when-desired[u])+55*hot
                    choices.append((i,j+1,1,u,price))
                for ni,nj,kind,u,price in choices:
                    score=cost+price+5*mm.bfs_dist(pos,use_tp=True).get(u,len(mm.G))
                    key=ni,nj,kind
                    if key not in new or score<new[key][0]:
                        new[key]=score,order+[kind],u
            states=new
        _,order,_=min(states.values(),key=lambda row:row[0])
        route=[]
        i=j=0
        pending=[]
        for kind in order+[0]:
            if kind:
                pending.append(collection[j])
                j+=1
                continue
            previous=fixed[i-1][0] if i else cut
            following=fixed[i][0] if i<len(fixed) else len(source.lines)+1
            route.extend((previous+(following-previous)*k/(len(pending)+1),u,False,False)
                         for k,u in enumerate(pending,1))
            pending=[]
            if i<len(fixed):
                route.append(fixed[i])
                i+=1
        routes[t]=route
    return rethread(source,21,setup=(base,routes,cut,pretiles),verbose=False,harvest=True)

def advance_camps(source, limit):
    mm=source.mm
    base,jobs,cut,pretiles=_landmarks(source,False,True)
    days=[]
    day=1
    for line in source.lines:
        if line.startswith("Day"):
            day=int(line[3:])
        days.append(day)
    camps=set(mm.camps)
    dist={u:mm.bfs_dist(u,use_tp=True) for u in set(mm.G) if
          u in camps or any(u==a[1] for group in jobs.values() for a in group)}
    for tm in base.s.teams:
        dist[tm.tile_id]=mm.bfs_dist(tm.tile_id,use_tp=True)
    candidates=[]
    for crew,items in jobs.items():
        for index,item in enumerate(items):
            when,u,w,s=item
            if u not in camps or days[when]<=mm.s1_end or w or s:
                continue
            for t,group in jobs.items():
                pos=base.s.team(t).tile_id
                previous=cut
                for j,(idx,v,hot,wet) in enumerate(group):
                    if v==u:
                        break
                    if not (hot or wet or days[previous]>=days[when]):
                        d1=dist[pos].get(u,999)
                        d2=dist[u].get(v,999)
                        detour=d1+d2-dist[pos].get(v,999)
                        early=days[previous]+d1/6
                        before=source.eng.camp_food(min(days[when],int(early+.5)))
                        benefit=before-source.eng.camp_food(days[when])
                        if benefit>0 and days[previous]<=mm.s2_end:
                            # Removed incoming and outgoing camp legs refund
                            # part of the insertion, especially on another wing.
                            left=items[index-1][1] if index else base.s.team(crew).tile_id
                            right=items[index+1][1] if index+1<len(items) else None
                            refund=dist[left].get(u,999)
                            if right is not None:
                                refund+=dist[u].get(right,999)-dist[left].get(right,999)
                            gain=benefit-6*detour+3*refund-d1
                            candidates.append((gain,crew,t,u,j,(previous+idx)/2))
                    pos,previous=v,idx
    alternatives=[]
    proposals=[]
    used=set()
    for cand in sorted(candidates,reverse=True):
        key=(cand[3],cand[2],cand[4])
        if key not in used:
            used.add(key)
            proposals.append([cand])
        if len(proposals)>=max(2,limit):
            break
    # Compatible insertions into separate legs can rescue multiple deadlines.
    singles=list(proposals)
    for a,b in pairwise(singles):
        if a[0][3]!=b[0][3]:
            proposals.append(a+b)
    charges=residual_prices(source)
    for spec in proposals[:limit]:
        plan={t:list(a) for t,a in jobs.items()}
        changes=[]
        for gain,old,t,u,j,new_index in spec:
            item=next(x for x in plan[old] if x[1]==u)
            plan[old].remove(item)
            plan[t].append((new_index,u,False,False))
            plan[t].sort()
            changes.append((old,t,round(gain,1)))
        trial=rethread(source,21,setup=(base,plan,cut,pretiles),verbose=False,
                       footprint=charges)
        alternatives.append((trial,changes))
    return alternatives
