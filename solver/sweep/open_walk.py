"""Joint directed open-walk MILP for the three crews before Bagua."""
from collections import Counter
from itertools import permutations
from random import Random
from time import monotonic
import warnings

import networkx as nx
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix

from solver.macro.dispatch import _day_two
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


def open_walks(source,meta,flavor,seconds):
    sim=_day_two(source)
    mm=sim.mm
    old=sim.s.occupied_tiles
    initial=[t.tile_id for t in sim.s.teams]
    starts=Counter(initial)
    corridor=set(source.s.occupied_tiles)
    towers=set(dict(mm.wm_towers)) & corridor
    if len(towers)!=1:
        return []
    tower=next(iter(towers))
    bosses=set(mm.badge_bosses)
    normal=set(mm.badges)-bosses
    blocked=set(mm.bosses)|set(mm.trainings)|set(dict(mm.supply_towers))|(set(dict(mm.wm_towers))-towers)
    allowed=corridor-blocked
    if flavor%4:
        fringe={v for u in allowed for v in mm.G[u]}-blocked
        allowed.update(u for u in fringe if len(corridor.intersection(mm.G[u]))>=2 or
                       (flavor%4>=2 and u in mm.camps))
    g=mm.G.subgraph(allowed).copy()
    g.add_edges_from((u,v) for u,v in mm.portal_pairs if u in allowed and v in allowed)
    nodes=sorted(g)
    ix={u:i for i,u in enumerate(nodes)}
    n=len(nodes)
    arcs=sorted(g.to_directed().edges())
    m=len(arcs)
    inp=[[] for _ in nodes]
    out=[[] for _ in nodes]
    for j,(u,v) in enumerate(arcs):
        inp[ix[v]].append(j)
        out[ix[u]].append(j)
    visit=m+np.arange(n)
    end=m+n+np.arange(n)
    lo=np.zeros(m+2*n)
    hi=np.r_[np.full(m,3.),np.ones(n),np.full(n,3.)]
    objective=np.zeros(m+2*n)
    rng=Random(flavor)
    walk=sim.eng._move_occupied
    rho=mm.marginal_ev_cutoff
    for j,(u,v) in enumerate(arcs):
        objective[j]=(.05 if mm.portals.get(u)==v else walk)+.002*rng.random()
        if u==tower:
            hi[j]=0
    endpoints=(set(mm.camps)|normal|{v for b in bosses for v in mm.G[b]}|set(initial)|towers)
    for i,u in enumerate(nodes):
        if u in old:
            lo[visit[i]]=1
        else:
            price=mm.pre_tax[u]+max(0.,mm.post_cost[u]-mm.base_exp[u]/rho)
            if u in mm.portals:
                price*=.45
            if u in mm.camps:
                price=3.
            objective[visit[i]]=max(-walk+1.,price-walk)
        if u in normal or u==tower:
            lo[visit[i]]=1
        if u not in endpoints:
            hi[end[i]]=0
        if u==tower:
            hi[end[i]]=lo[end[i]]=1
    groups=[{u} for u in normal|{tower} if u not in old]
    groups += [set(g) & set(mm.G[b]) for b in bosses if not old.intersection(mm.G[b])]
    if any(not group for group in groups):
        return []
    rr,cc,vs,lb,ub=[],[],[],[],[]
    def row(entries,l,h):
        r=len(lb)
        for i,v in entries:
            rr.append(r); cc.append(i); vs.append(v)
        lb.append(l); ub.append(h)
    for i,u in enumerate(nodes):
        row([(e,1.) for e in out[i]]+[(e,-1.) for e in inp[i]]+[(end[i],1.)],starts[u],starts[u])
        if u not in old:
            row([(e,1.) for e in inp[i]]+[(visit[i],-1.)],0.,np.inf)
            row([(e,1.) for e in inp[i]]+[(visit[i],-max(3,3*len(inp[i])))],-np.inf,0.)
    for group in groups:
        row([(visit[ix[v]],1.) for v in group],1.,np.inf)
    cuts=set()
    def perimeter(group,force=True,representative=None):
        region=frozenset(group)
        if not region or region & starts.keys() or (region,representative) in cuts:
            return False
        cuts.add((region,representative))
        crossing=[(i,1.) for i,(a,b) in enumerate(arcs) if a not in region and b in region]
        if not force:
            crossing.append((visit[ix[representative]],-1.))
        row(crossing,1. if force else 0.,np.inf)
        return True
    for group in groups:
        ring=set(group)
        for _ in range(5):
            perimeter(ring)
            ring |= {v for u in list(ring) for v in g[u]}
    for u,v in list(nx.bridges(g)):
        g.remove_edge(u,v)
        for s in (u,v):
            part=nx.node_connected_component(g,s)
            if any(z<=part for z in groups):
                perimeter(part)
        g.add_edge(u,v)
    deadline=monotonic()+seconds
    networks=[]
    for turn in range(10):
        remaining=deadline-monotonic()
        if remaining<.1:
            break
        A=coo_matrix((vs,(rr,cc)),shape=(len(lb),len(lo))).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
            fit=milp(objective,bounds=Bounds(lo,hi),integrality=np.ones(len(lo),np.uint8),
                     constraints=LinearConstraint(A,lb,ub),options={"threads":1,"time_limit":remaining,
                     "mip_rel_gap":.002,"random_seed":flavor})
        if fit.x is None:
            break
        x=np.rint(fit.x).astype(int)
        net=nx.MultiDiGraph()
        hub="crews"
        for j in np.flatnonzero(x[:m]):
            for _ in range(x[j]):
                net.add_edge(*arcs[j])
        for u in initial:
            net.add_edge(hub,u)
        for i,u in enumerate(nodes):
            for _ in range(x[end[i]]):
                net.add_edge(u,hub)
        root=nx.node_connected_component(net.to_undirected(),hub)
        parts=[part for part in nx.weakly_connected_components(net) if hub not in part]
        for part in parts:
            forced=any(group<=part for group in groups)
            representative=next(u for u in part if x[visit[ix[u]]])
            perimeter(part,forced,representative if not forced else None)
        # A detached Euler circuit can be spliced into the rooted walks via
        # paired physical paths. The verifier subsequently prices every step.
        legal=g.copy()
        legal.remove_node(tower)
        for part in parts:
            if not any(group & part and not group & root for group in groups):
                net.remove_nodes_from(part)
                continue
            available={u for u in root if u in legal}
            paths=nx.multi_source_dijkstra_path(legal,available,weight=None)
            walkin=min((paths[v] for v in part if v in paths),key=len,default=None)
            if not walkin:
                break
            for u,v in zip(walkin,walkin[1:]):
                net.add_edge(u,v); net.add_edge(v,u)
            root.update(part); root.update(walkin)
        else:
            if nx.is_eulerian(net):
                networks.append(net)
        if not parts:
            break
    if not networks:
        return []
    base_ap={t.team_id:sim.team_ap_avail(t.team_id) for t in sim.s.teams}
    best={}
    for net in networks[-2:]:
        edges=list(net.edges())
        for attempt in range(30):
            rng.shuffle(edges)
            net=nx.MultiDiGraph(edges)
            trails=[]
            for u,v in nx.eulerian_circuit(net,source=hub):
                if u==hub:
                    trails.append([v])
                elif v!=hub:
                    trails[-1].append(v)
            free=list(sim.s.teams)
            assigned={}
            for p in trails:
                team=next(t for t in free if t.tile_id==p[0])
                free.remove(team)
                assigned[team.team_id]=p
            lengths=[sum(mm.d.occupy_action_cost(mm.d.tiles[v]).get("value") or 0
                         for v in set(p)-old)-base_ap[t] for t,p in assigned.items()]
            rank=max(lengths)+.12*sum(len(p) for p in assigned.values())
            key=tuple((t,p[-1]) for t,p in sorted(assigned.items()))
            if key not in best or rank<best[key][0]:
                best[key]=(rank,assigned)
    solutions={}
    for _,trails in sorted(best.values(),key=lambda z:z[0])[:5]:
        s=sim.clone()
        cursors={t:1 for t in trails}
        while s.s.day<=mm.s1_end+2 and any(cursors[t]<len(p) for t,p in trails.items()):
            changed=False
            for t,p in trails.items():
                while cursors[t]<len(p):
                    i=cursors[t]
                    u,v=p[i-1:i+1]
                    if mm.portals.get(u)==v:
                        if not s.fixed_teleport(t,u,wait_days_if_needed=False):
                            break
                    elif v not in s.s.occupied_tiles:
                        if not s.move_and_resolve(t,v,wait_days_if_needed=False):
                            break
                    cursors[t]+=1
                    changed=True
                # A team at its last previously owned point can simply stay
                # where it resolved its last new tile.
            if not changed:
                s.end_day()
        if not normal<=s.s.occupied_tiles or tower not in s.s.occupied_tiles:
            continue
        t=next((t.team_id for t in s.s.teams if s.team_has_wm(t.team_id)),None)
        if t is None:
            continue
        for order in permutations(sorted(bosses-s.s.occupied_tiles)):
            for flight in [-1]+(list(range(len(order))) if s.s.teleport_scrolls else []):
                candidate=s.clone()
                for j,b in enumerate(order):
                    ok=(candidate.scroll_and_resolve(t,b) if j==flight else
                        candidate.execute_occ_portal_capture(t,b,wait_days_if_needed=True))
                    if not ok:
                        break
                else:
                    if not candidate.eng.has_bagua(candidate.s):
                        continue
                    key=(tuple(x.tile_id for x in candidate.s.teams),candidate.s.teleport_scrolls)
                    rank=candidate.total_otm+15*candidate.s.day-candidate.camp_food_gained*.25
                    if key not in solutions or rank<solutions[key][0]:
                        solutions[key]=(rank,candidate)
    result=[]
    for j,(_,s) in enumerate(sorted(solutions.values(),key=lambda z:z[0])[:10]):
        info=dict(meta,variant=f"{meta['variant']}_walk{flavor}_{j}",bagua_day=s.bagua_day,
                  pre_tax_exact=_compute_exact_prebagua_tax(mm,s.lines),camp_at_bagua=s.camp_food_gained,
                  wm_at_bagua=s.wm_gained,otm_at_bagua=s.total_otm,occ_at_bagua=len(s.s.occupied_tiles),
                  food_at_bagua=s.s.food,scrolls_left=s.s.teleport_scrolls,team_positions=[t.tile_id for t in s.s.teams])
        result.append((s,info))
    return result
