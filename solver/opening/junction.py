"""Search split walks on a low-cost tree with optional portal crossings.

Each branch is visited once, returns along the tree are cheap on owned land.
Backtracking is compressed by the session. The split node may be on either
side of any number of portals. No stored coordinates or walks are required.
"""
import networkx as nx
from solver.core.model import SimSession
from solver.opening.planner import _execute_phase_b_exact, _run_day1_relay
from solver.opening.steiner_milp import solve_exact_steiner_tree


def _trails(tree, root, tips):
    """Partition a tree at a fork into two depth-first trails ending at tips.

    Both crews can share the stem without additional first-clear charges.
    Assign side branches at the common stem to either runner.
    """
    arms = [nx.shortest_path(tree,root,v) for v in tips]
    stem = set(arms[0]) & set(arms[1])
    children = dict(nx.bfs_successors(tree,root))
    trunk = set(arms[0]) | set(arms[1])
    shared = {(v,w):i for i,(v,w) in enumerate(
        (v,w) for v in sorted(stem) for w in children.get(v,[]) if w not in trunk)}
    def branch(u,parent):
        yield u
        for v in children.get(u,[]):
            yield from branch(v,u)
        yield parent
    def walk(i,mask):
        for u in arms[i]:
            yield u
            for v in children.get(u,[]):
                if v in trunk:
                    continue
                if u in stem and ((mask >> shared[u,v]) & 1) != i:
                    continue
                yield from branch(v,u)
    for mask in range(1<<len(shared)):
        yield tuple(list(walk(i,mask)) for i in (0,1))


def _execute(sim, paths, deadline, first):
    m=sim.mm
    cursor={t:0 for t in paths}
    for day in range(sim.s.day,deadline+1):
        order=sorted(paths,key=lambda t:(t!=first,-len(paths[t])+cursor[t]))
        for t in order:
            p=paths[t]
            while cursor[t]<len(p):
                i=cursor[t]
                v=p[i]
                if i and m.portals.get(p[i-1])==v:
                    # Do not jump until this crew needs to reach that component.
                    if not sim.fixed_teleport(t,p[i-1],wait_days_if_needed=False):
                        break
                elif i + 1 < len(p) and m.portals.get(v) == p[i+1]:
                    # The next edge executes entry and hop together. Resolving
                    # the entrance here would already teleport the crew.
                    pass
                elif v not in sim.s.occupied_tiles:
                    if not sim.move_and_resolve(t,v,wait_days_if_needed=False):
                        break
                cursor[t]+=1
        if all(cursor[t]==len(p) for t,p in paths.items()):
            return True
        if day<deadline:
            sim.end_day()
    return False


def junction_openings(m, *, exclude=(), reserve=(), keep=12, assignments=((1,2),(2,1)),
                      tower_filter=None, extra=()):
    """Yield simulated openings from fresh day-one purchases and map landmarks.

    The first crew in each assignment takes the merit tower and all badge
    bosses. The second crew ends near a selected leaf for the next stage.
    """
    if keep < 1 or not m.wm_towers or not m.badge_bosses or m.playable_days < 2:
        return
    blocked=set(m.wm_super_targets)|set(dict(m.wm_towers+m.supply_towers))
    blocked.update(exclude)
    blocked.update(m.portals[u] for u in exclude)
    blocked.update(reserve)
    required=(m.badge_set-set(m.badge_bosses))|set(extra)
    if len(required)+len(m.badge_bosses)>10 or required & blocked:
        return
    assignments=tuple(assignments)
    for tower,_ in m.wm_towers:
        if tower_filter is not None and tower not in tower_filter:
            continue
        st=solve_exact_steiner_tree(m,sorted(required),sorted([*m.badge_bosses,tower]),avoid=blocked)
        if not st:
            continue
        tree=nx.Graph()
        tree.add_edges_from((u,v) for u,children in st['children'].items() for v in children)
        if m.start_tile not in tree or not nx.is_tree(tree):
            continue
        tip=st['leaf_anchors'][tower]
        options=[]
        for v in sorted(tree):
            if v in (m.start_tile,tip) or tree.degree(v)!=1:
                continue
            for paths in _trails(tree,m.start_tile,(tip,v)):
                a,b=paths
                # Count paid revisits, then penalize the longer work queue.
                penalty=len(a)+len(b)-len(tree)
                load=max(len(set(a)),len(set(b)))
                options.append((penalty+.22*load,v,a,b))
        seen=set()
        for _,v,a,b in sorted(options)[:keep]:
            for t1,t2 in assignments:
                for first in (t1,t2):
                    sim=SimSession(m)
                    road=a if first==t1 else b
                    _run_day1_relay(m,sim,road,set(zip(road,road[1:])) & set(m.portals.items()))
                    if len(sim.s.teams)!=3 or sim.purchased!=m.purchase_exp:
                        continue
                    if not _execute(sim,{t1:a,t2:b},min(m.playable_days,m.s2_end),first):
                        continue
                    if not _execute_phase_b_exact(m,sim,[(t1,tower)],set(m.badge_bosses),allow_scroll=True):
                        continue
                    if not sim.eng.has_bagua(sim.s):
                        continue
                    sig=(sim.s.day,sim.s.food,sim.wm_gained,tuple(t.tile_id for t in sim.s.teams),
                         tuple(t.action_times for t in sim.s.teams),tuple(sorted(sim.s.occupied_tiles)))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    yield sim,dict(tower=tower,terminal=v,crews=[t1,t2],first=first,
                                   portals=sorted(st['portal_edges']),trunk=len(set(a)&set(b)))
