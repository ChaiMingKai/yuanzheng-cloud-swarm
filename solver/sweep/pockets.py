"""Reserve sweep connections and absorb small residual regions at earlier landmarks."""
from itertools import permutations

import networkx as nx

from solver.macro.rethread import _landmarks, rethread
from solver.macro.wings import high_tiles


def protect_pockets(source, design=0):
    mm=source.mm
    base,jobs,cut,pretiles=_landmarks(source,False,True)
    old=source.s.occupied_tiles
    fresh=set(mm.G)-old
    high=high_tiles(mm)
    groups=list(nx.connected_components(mm.G.subgraph(fresh)))
    owner={u:i for i,part in enumerate(groups) for u in part}
    fixed=base.s.occupied_tiles | set(mm.camps) | set(mm.wm_super_targets) | dict(mm.wm_towers).keys() | dict(mm.supply_towers).keys()
    free=old-fixed
    contacts={u:{owner[v] for v in mm.G[u] if v in owner} for u in free}
    # A retained one- or two-cell passage can reconnect two future wings.
    # Kruskal avoids paying twice to preserve two equivalent passages.
    links=[]
    for u in sorted(free):
        if len(contacts[u])>1:
            links.append(((u,),contacts[u]))
        elif contacts[u]:
            for v in mm.G[u]:
                if v in free and v>u and contacts[v] and contacts[u]!=contacts[v]:
                    links.append(((u,v),contacts[u]|contacts[v]))
    union=nx.utils.UnionFind(range(len(groups)))
    penalties={}
    for path,ends in sorted(links,key=lambda q:(len(q[0]),-len(q[1]),q[0])):
        if len({union[i] for i in ends})>1:
            union.union(*ends)
            for u in path:
                penalties[u]=(32.,85.,160.)[design%3]
    day=1
    calendar=[]
    for line in source.lines:
        if line.startswith("Day"):
            day=int(line[3:])
        calendar.append(day)
    sites=[]
    for t,group in jobs.items():
        previous=cut
        pos=base.s.team(t).tile_id
        for ix,u,hot,wet in group:
            if not hot and not wet:
                sites.append((t,previous,ix,pos,u))
            previous,pos=ix,u
    slots={}
    candidates=[]
    for group in groups:
        if len(group)>4+design%2:
            continue
        loss=sum(max(0.,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff) for u in group)
        if loss>45+10*design and not group & high:
            continue
        paths=[p for p in permutations(sorted(group)) if all(b in mm.G[a] for a,b in zip(p,p[1:]))]
        if not paths:
            continue
        for idx,(t,lo,hi,a,b) in enumerate(sites):
            da=mm.bfs_dist(a,use_tp=True)
            db=mm.bfs_dist(b,use_tp=True)
            detour,seq=min((da.get(p[0],999)+len(p)-1+db.get(p[-1],999)-da.get(b,999),p) for p in paths)
            if detour>5+design:
                continue
            timing=2*len(group) if calendar[hi]<=mm.s1_end else 0.
            value=6*detour+loss+timing-6*len(group&high)
            candidates.append((value,min(group),idx,seq))
    assigned=set()
    additions={t:[] for t in jobs}
    for value,rep,idx,seq in sorted(candidates):
        if rep in assigned or idx in slots:
            continue
        t,lo,hi,_,_=sites[idx]
        assigned.add(rep)
        slots[idx]=seq
        for i,u in enumerate(seq,1):
            additions[t].append((lo+(hi-lo)*i/(len(seq)+1),u,False,False))
    protected=set(penalties)
    plan={t:sorted([x for x in a if x[1] not in protected or x[2] or x[3]]+additions[t]) for t,a in jobs.items()}
    trial=rethread(source,21,setup=(base,plan,cut,pretiles),footprint=penalties,verbose=False)
    return trial,dict(original_components=len(groups),reserved_connectors=len(protected),
                      scheduled_pockets=len(assigned),scheduled_cells=sum(map(len,additions.values())))
