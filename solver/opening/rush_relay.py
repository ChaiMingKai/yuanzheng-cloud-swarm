"""Route the shared approach by pricing both future departures from it.

The first gate is determined by a portal-contracted tree. We replan the
whole common stretch before it, including alternative rest points and a
speed tower. Off the trunk, the scout can claim the last badge in person
instead of leaving a distant dead end for the merit crew.
"""
from __future__ import annotations

from itertools import pairwise
import networkx as nx

from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.macro.spatial_plan import BranchGraph, branch_orders
from solver.opening.junction import _trails, _execute
from solver.opening.planner import _execute_phase_b_exact, _run_day1_relay
from solver.opening.steiner_milp import _rank_wm_towers
from solver.sweep.global_milp import legalize_opening


def approaches(m, gate, *, slack=2):
    """Candidate common approaches via a reachable early speed boost."""
    root = m.start_tile
    d0, dg = m.bfs_dist(root), m.bfs_dist(gate)
    if gate not in d0:
        return
    hubs = [u for u, _ in m.swift_towers
            if u in d0 and d0[u]+dg[u] <= d0[gate]+slack]
    forbidden = (set(m.wm_super_targets) | set(dict(m.supply_towers+m.wm_towers))
                 | (set(m.portals)-{gate}) | (set(m.badges)-{gate}))
    forbidden.update(u for u in m.merchants if d0.get(u,99)<=5)
    graph = m.G.subgraph(set(d0)-forbidden)
    if gate not in graph or root not in graph:
        return
    costs = {u:m.pre_tax[u]+max(0.,m.post_cost[u]-m.base_exp[u]/m.marginal_ev_cutoff)
             for u in graph}
    seen = set()
    for via in [*sorted(hubs),root]:
        if via not in graph:
            continue
        for bias in (0.,.25,.75,1.):
            def weight(u,v,attrs):
                # Charge re-use only on the far side of the first unlock.
                repeat = m.eng._move_occupied if d0[v] > d0[via] else 0.
                return costs[v]+repeat if v not in m.merchants else 1.+bias*repeat
            try:
                trunk = nx.shortest_path(graph,root,via,weight)[:-1]
                trunk += nx.shortest_path(graph,via,gate,weight)
            except nx.NetworkXNoPath:
                continue
            if tuple(trunk) in seen or len(set(trunk))!=len(trunk):
                continue
            seen.add(tuple(trunk))
            yield trunk


def delayed_approaches(m,gate):
    """Bypass a trade that stalls both unlocks and price a later return.

    An earlier courier can often collect the bypassed merchant on the
    return trip through the same corridor. Keep the choice with no bypass.
    """
    tried = set()
    for path in approaches(m,gate):
        early = [u for u in path[1:-1] if u in m.merchants][:2]
        yield path,None
        for u in early:
            i = path.index(u)
            a,b = path[i-1],path[i+1]
            alternatives = set(m.G[a]) & set(m.G[b]) - set(path)
            for v in sorted(alternatives):
                if m.d.tiles[v].type not in (201,203,303):
                    continue
                new = path[:i]+[v]+path[i+1:]
                if tuple(new) not in tried:
                    tried.add(tuple(new))
                    yield new,u


def relays(m, *, release=False, tower_rank=0, defer=False):
    """Play fresh relay branches from the scenario, never from a stored prefix."""
    if not m.badge_bosses or not 0 <= tower_rank < len(m.wm_towers) or len(m.badges)>8:
        return
    tower = _rank_wm_towers(m)[tower_rank][0]
    near = ()
    if len(m.inter_portals)>1:
        start = m.bfs_dist(m.start_tile)
        near = min(m.inter_portals,key=lambda pair:min(start.get(u,9999) for u in pair))
    tip = max(m.badge_bosses,key=lambda u:m.bfs_dist(tower,True)[u])
    held = set(m.badge_bosses)-({tip} if release else set())
    base = BranchGraph(m,tower,avoid=near,held=held)
    options = []
    for links in branch_orders(m,tower,base.held):
        if not any(tower in pair for pair in links):
            p = base.propose(tip,links,wall=.36)
            if p:
                options.append((p[2],links,p[0]))
    if not options:
        return
    _,links,tree = min(options,key=lambda x:x[:2])
    camps = sorted((min(m.bfs_dist(c).get(v,9999) for v in tree),c)
                   for c in set(m.camps)-set(tree))
    extra = (camps[0][1],) if camps and camps[0][0]<=2 else ()
    g = BranchGraph(m,tower,avoid=near,held=held,extra=extra)
    plan = g.propose(tip,links,wall=.36)
    if not plan:
        return
    blank = use_named_moves(SimSession(m))
    seen = set()
    for walks in _trails(plan[0],m.start_tile,plan[1]):
        gate = next((u for u,v in pairwise(walks[0]) if m.portals.get(u)==v),None)
        if gate is None or gate not in walks[1]:
            continue
        if any(set(p[:p.index(gate)]) & (m.badge_set|set(extra)) for p in walks):
            continue
        paths = delayed_approaches(m,gate) if defer else ((p,None) for p in approaches(m,gate))
        for path,deferred in paths:
            tasks = {i+1:path+p[p.index(gate)+1:] for i,p in enumerate(walks)}
            for lead in (1,2):
                road = tasks[lead]
                if defer:
                    from solver.opening.frontier_relay import frontier_relay
                    state = frontier_relay(m,path[1:],defer_trade=True)
                    if state is None:
                        continue
                    s = use_named_moves(state[0])
                else:
                    s = blank.clone()
                    jumps = set(pairwise(road)) & set(m.portals.items())
                    _run_day1_relay(m,s,road,jumps)
                if len(s.s.teams)!=3 or s.purchased!=m.purchase_exp:
                    continue
                births = [t.tile_id for t in s.s.teams]
                if not _execute(s,tasks,m.s2_end,lead):
                    continue
                if not _execute_phase_b_exact(m,s,[(1,tower)],held,allow_scroll=True):
                    continue
                if not m.eng.has_bagua(s.s):
                    continue
                key = (s.s.day,s.s.food,tuple((t.tile_id,t.action_times) for t in s.s.teams),
                       frozenset(s.s.occupied_tiles))
                if key in seen:
                    continue
                seen.add(key)
                legalize_opening(s)
                yield s,dict(tower=tower,extra=extra,release=release,gate=gate,lead=lead,deferred=deferred,
                             speed=sorted(set(path)&dict(m.swift_towers).keys()),day_one=births)
