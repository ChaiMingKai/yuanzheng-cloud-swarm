"""Rewire open trails with reversible fragments outside the edited regions."""
from collections import Counter, defaultdict
from itertools import pairwise
from random import Random

import networkx as nx
import numpy as np
from scipy.optimize._highspy import _core
from scipy.sparse import coo_matrix

from solver.alternative.paid import apply_changes, choose, generate, optimize as paid_optimize
from solver.alternative.reassign import neighborhood
from solver.alternative.recombine import hot_spots, materialize, value
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def unroll(base, arcs, rng, original):
    """Find a partition into three trails, preferring a balanced AP load."""
    best = None
    for _ in range(32):
        branches = {u: order.copy() for u,order in arcs.items()}
        for choices in branches.values():
            rng.shuffle(choices)
        stack = [(None,None,None)]
        rev = []
        while stack:
            u = stack[-1][0]
            if branches.get(u):
                stack.append(branches[u].pop())
            else:
                rev.append(stack.pop())
        if any(branches.values()):
            return None
        trails = {}
        for v, trace, owner in reversed(rev[:-1]):
            if owner is not None:
                team = owner
                trails[team] = list(trace)
            elif v is not None:
                trails[team].extend(trace[1:])
        if trails.keys()!=original.keys():
            continue
        slack = sweep_ap_room(base, trails)
        shortage = sum(max(0,-v) for v in slack.values())
        if best is None or shortage < best[0]:
            best = shortage, trails
        if not shortage:
            break
    return best[1] if best is not None and best[0]<=6 else None


def exchange(base, trails, region, rng, seconds):
    """Optimize flow orientation, occupied tiles and free ends in one MIP.

    Every immutable subwalk between edited vertices is an indivisible arc,
    but either direction is available unless it contains a portal. Single
    commodity flow from the start tiles excludes disconnected cycles.
    """
    m = base.mm
    region = region | {p[i] for p in trails.values() for i in (0,-1)}
    nodes = sorted(region)
    n = len(nodes)
    starts = Counter(p[0] for p in trails.values())
    step = base.eng._bagua_move_occ
    warm = Counter()
    fragments = []
    for path in trails.values():
        inside = [i for i,u in enumerate(path) if u in region]
        for i,j in pairwise(inside):
            if j==i+1 and path[i+1] in m.G[path[i]]:
                warm[path[i],path[j]] += 1
            else:
                fragments.append(path[i:j+1])

    obj, upper, initial = [], [], []
    rows, cols, values, lo, hi = [], [], [], [], []
    def var(cost, cap, init):
        obj.append(cost)
        upper.append(cap)
        initial.append(init)
        return len(obj)-1
    def row(terms, low, high):
        for j,coeff in terms:
            rows.append(len(lo))
            cols.append(j)
            values.append(coeff)
        lo.append(low)
        hi.append(high)

    ins = defaultdict(list)
    outs = defaultdict(list)
    traces = {}
    def arc(p, active, capacity, cost):
        j = var(cost, capacity, active)
        traces[j] = p
        outs[p[0]].append(j)
        ins[p[-1]].append(j)
        return j

    for u in nodes:
        for v in m.G[u]:
            if v in region:
                arc([u,v], warm[u,v], max(2,warm[u,v]), step+(.001 if not warm[u,v] else 0.))
    for p in fragments:
        forward = arc(p,1,1,step)
        links = [(forward,1.)]
        if not set(m.portals).intersection(p) and p[0]!=p[-1]:
            links.append((arc(p[::-1],0,1,step+.01),1.))
        row(links,1.,1.)
    used = region.intersection(u for path in trails.values() for u in path)
    ends = Counter(path[-1] for path in trails.values())
    end, visit = {}, {}
    for u in nodes:
        price = 0 if u in base.s.occupied_tiles else m.post_cost[u]-step-m.base_exp[u]/m.marginal_ev_cutoff
        visit[u] = var(price,1,int(u in used))
        end[u] = var(0,len(trails),ends[u])
        if starts[u] or (u in m.portals and u in used):
            row([(visit[u],1.)],1.,1.)
        # A starting crew contributes an arrival from the external source.
        inbound = [(j,1.) for j in ins[u]]
        row(inbound+[(j,-1.) for j in outs[u]]+[(end[u],-1.)],-starts[u],-starts[u])
        row(inbound+[(visit[u],-1.)],-starts[u],np.inf)
        row(inbound+[(visit[u],-sum(upper[j] for j in ins[u])-starts[u])],-np.inf,-starts[u])
    integer = len(obj)
    flow = {}
    for j in traces:
        flow[j] = var(0.,n,0.)
        row([(j,n),(flow[j],-1.)],0.,np.inf)
    for u in nodes:
        if starts[u]:
            continue
        row([(flow[j],1.) for j in ins[u]]+[(flow[j],-1.) for j in outs[u]]+
            [(visit[u],-1.)],0.,0.)
    # Build an initial feasible flow following the input trails.
    frontier = sorted(starts)
    parent = {u:None for u in frontier}
    for u in frontier:
        for j in outs[u]:
            v = traces[j][-1]
            if initial[j] and v not in parent:
                frontier.append(v)
                parent[v] = (u,j)
    load = Counter()
    for v in reversed(frontier):
        if parent[v] is not None:
            u,j = parent[v]
            initial[flow[j]] = load[v]+1
            load[u] += load[v]+1

    size = len(obj)
    A = coo_matrix((values,(rows,cols)),shape=(len(lo),size)).tocsr()
    solver = _core._Highs()
    for key, val in (("output_flag",False),("threads",1),("time_limit",seconds),
                     ("mip_rel_gap",.000001)):
        solver.setOptionValue(key,val)
    empty = np.array([],dtype=np.int32)
    solver.addCols(size,np.array(obj),np.zeros(size),np.array(upper),0,empty,empty,np.array([],float))
    solver.addRows(len(lo),np.array(lo),np.array(hi),A.nnz,A.indptr,A.indices,A.data)
    solver.changeColsIntegrality(integer,np.arange(integer,dtype=np.int32),np.ones(integer,np.uint8))
    solver.setSolution(size,np.arange(size,dtype=np.int32),np.array(initial,dtype=float))
    solver.run()
    sol = solver.getSolution()
    if not sol.value_valid or np.dot(obj,sol.col_value)>=np.dot(obj,initial)-.1:
        return None
    arcs = defaultdict(list)
    for team,p in trails.items():
        arcs[None].append((p[0],[p[0]],team))
    for j,p in traces.items():
        arcs[p[0]].extend([(p[-1],p,None)]*round(sol.col_value[j]))
    for u in nodes:
        arcs[u].extend([(None,[],None)]*round(sol.col_value[end[u]]))
    return unroll(base,arcs,rng,trails)


def optimize(base, initial, seed, log, *, flip=False):
    best, records = paid_optimize(base, initial, seed, log, flip=flip)
    attempts = []
    rng = Random(seed)
    for cycle in range(2):
        current = realized_trails(base, best)
        if current is None:
            break
        start_value = quality = value(base, current)
        initial_ends = {t:p[-1] for t,p in current.items()}
        events = []
        seen = set()
        for k in range(50):
            spots = hot_spots(base, current)
            options = [u for u in sorted(spots) if u not in seen]
            if not options:
                break
            options.sort(key=lambda u: spots[u]+rng.uniform(0,10), reverse=True)
            seen.add(options[0])
            ends = [p[-1] for p in current.values()]
            region = neighborhood(base.mm.G,options,ends,k)
            if k % 3 == 2:
                region.update(nx.single_source_shortest_path_length(base.mm.G,options[-1],cutoff=2))
            candidate = exchange(base,current,region,rng,.7)
            if candidate is None:
                continue
            price = value(base,candidate)
            if price <= quality+.1:
                continue
            event = dict(step=k, improvement=round(price-quality,3),
                         moved_ends=sum(p[-1]!=initial_ends[t] for t,p in candidate.items()))
            events.append(event)
            log("redirect",event)
            current,quality = candidate,price
        report = dict(events=events,food_value=round(quality-start_value,3))
        attempts.append(report)
        if not events:
            log("no reversible improvement",cycle)
            break
        available = remaining_food(base)-projected_cost(base,current)
        room = sweep_ap_room(base,current)
        patches = generate(base,current,radius=25,depth=8,flip=flip)
        selected = choose(patches, available, room, 6.)
        trial,status = materialize(base,apply_changes(current,selected),seed+cycle)
        gain = trial.pure_exp()-best.pure_exp()
        log("replayed",cycle,gain,trial.s.food,trial.total_otm,status["remaining_steps"])
        report.update(patches=len(selected),slack=available,room=room,gain=gain,status=status)
        if (gain,best.total_otm-trial.total_otm)>(0,0):
            best = trial
    return best, dict(substitutions=records, regions=attempts)
