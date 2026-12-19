"""Choose high-yield cover, repeated walks and open ends jointly.

Undirected edge multiplicities describe walks with a fixed start for each
crew and a free end. We cut off stranded components in several rounds.
Euler pieces are proposals only. The metric dispatcher chooses orientations,
resolves any remaining disconnected pieces and balances AP for live replay.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import inf
from random import Random
from time import monotonic
import warnings

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from solver.macro.wings import net_positive_high_tiles
from solver.sweep.factor import _patch
from solver.sweep.global_milp import remaining_food


def _pieces(graph, starts, ends, owned):
    """Split each walk at a dummy edge, emit each fresh tile exactly once."""
    fresh = set(graph)-owned
    trails = []
    for region in nx.connected_components(graph):
        g = graph.subgraph(region).copy()
        dummy = object()
        for v in sorted(region):
            for _ in range(starts[v]+ends[v]):
                g.add_edge(dummy,v)
        origin = dummy if dummy in g else min(region)
        current = []
        for _,u in nx.eulerian_circuit(g,source=origin):
            if u is dummy:
                if current:
                    trails.append(current)
                current = []
            elif u in fresh:
                current.append(u)
                fresh.remove(u)
        if current:
            trails.append(current)
    if fresh:
        raise ValueError("Unexpanded vertices in cover")
    return trails


def _join_loops(graph, paths, seconds):
    """Patch cycles after removing repeat visits from Euler walks."""
    nodes = sorted(v for path in paths for v in path)
    index = {v:i for i,v in enumerate(nodes)}
    adj = [{index[w] for w in graph[v] if w in index} for v in nodes]
    factor = [set() for _ in nodes]
    for path in paths:
        for v,w in zip(path,path[1:]):
            if w in graph[v]:
                factor[index[v]].add(index[w])
                factor[index[w]].add(index[v])
        if len(path)>2 and path[-1] in graph[path[0]]:
            factor[index[path[-1]]].add(index[path[0]])
            factor[index[path[0]]].add(index[path[-1]])
    merged,_ = _patch(adj, factor, [True]*len(nodes), [0.]*len(nodes),
                      monotonic()+seconds, Counter())
    return [[nodes[i] for i in path] for path in merged]


def cover(base, *, seed=0, seconds=5., rounds=3, rent=.45, reserve=800,
          log=None, require_high=True):
    """Choose a cover on the whole map using food as the unit of loss.

    The model is a relaxation of dispatch. Unsourced components and
    optimistic assignments of repeated visits can still require repairs.
    """
    m = base.mm
    owned = set(base.s.occupied_tiles)
    starts = Counter(t.tile_id for t in base.s.teams if t.unlocked)
    walk = base.eng._bagua_move_occ
    price = m.marginal_ev_cutoff
    if price <= 0 or not base.eng.has_bagua(base.s) or not set(starts)<=owned:
        raise ValueError("Expected post-discount crews on owned land")
    if set(m.camps)-owned or set(m.wm_super_targets)-owned:
        raise ValueError("Finish camps and major rewards before planning the sweep")
    if rounds<1 or seconds<=0 or rent<0:
        raise ValueError("Expected positive solve budget and nonnegative rent")
    graph = nx.Graph(m.G)
    graph.add_edges_from(m.portal_pairs)
    nodes = sorted(graph)
    required = net_positive_high_tiles(m)-owned
    if not require_high:
        required = {v for v in required if m.d.tiles[v].type==201 and m.d.tiles[v].level>=5}
    rng = Random(seed)
    costs, lo, hi, food = [], [], [], []
    def var(c, lower, upper, f=0):
        costs.append(c)
        lo.append(lower)
        hi.append(upper)
        food.append(f)
        return len(costs)-1

    edge, choose, repeat, end = {}, {}, {}, {}
    stars = defaultdict(list)
    for a,b in sorted(graph.edges):
        hop = m.portals.get(a)==b
        saving = walk if hop else 0.
        # Within dense territory disallow a two-vertex closed walk.
        # Spurs on thin bridges still need both traversals of one edge.
        dense = a in required and b in required and (
            min(sum(v in required for v in graph[u]) for u in (a,b))>=2)
        j = var(.02*rng.random()-saving,0,1 if dense else 2,-saving)
        edge[a,b]=edge[b,a]=j
        stars[a].append((j,1))
        stars[b].append((j,1))
    for u in nodes:
        if u not in owned:
            cost = m.post_cost[u]
            # Entering either unclaimed pad pays for the pair on its
            # first hop. The edge variable already removed one walk.
            if u in m.portals and m.portals[u] not in owned:
                cost = (cost+walk)/2.
            choose[u] = var(cost-m.base_exp[u]/price+rent,int(u in required),1,cost)
        repeat[u] = var(walk,0,4,walk)
        end[u] = var(0.,0,1)
    rows, cols, data, low, high = [], [], [], [], []
    def add(terms, lower, upper):
        r = len(low)
        for k,v in terms:
            if v:
                rows.append(r)
                cols.append(k)
                data.append(v)
        low.append(lower)
        high.append(upper)

    add(enumerate(food),-inf,remaining_food(base)-reserve)
    add(((z,1) for z in end.values()),sum(starts.values()),sum(starts.values()))
    for u in nodes:
        entries = stars[u]+[(end[u],1),(repeat[u],-2)]
        if u in choose:
            entries.append((choose[u],-2))
            add([(repeat[u],1),(choose[u],-4)],-inf,0)
        add(entries,starts[u],starts[u])
    for a,b in m.portal_pairs:
        if a in choose and b in choose:
            add([(choose[a],1),(choose[b],-1)],0,0)
            add([(edge[a,b],1),(choose[b],-1)],0,inf)

    cuts = set()
    def anchored(group):
        group = frozenset(group)
        if not group or group in cuts or not group.isdisjoint(starts):
            return
        boundary = [(edge[v,w],1) for v in group for w in graph[v] if w not in group]
        endings = [(end[v],-1) for v in group]
        # Any chosen territory without a start needs an entrance, and
        # another crossing unless some path ends there.
        necessary = bool(group & required)
        if necessary:
            add(boundary+[(end[v],1) for v in group],2,inf)
        else:
            candidates = group & choose.keys()
            if not candidates:
                return
            u = min(candidates,key=lambda v:costs[choose[v]])
            add(boundary+[(end[v],1) for v in group]+[(choose[u],-2)],0,inf)
        add(boundary+endings,0,inf)
        cuts.add(group)
    rich = {u for u in choose if m.ev_ratio[u]>=price-1.e-7}
    for pool in (required,rich,rich|set(starts)):
        for part in nx.connected_components(graph.subgraph(pool)):
            if len(part)>1:
                anchored(part)
    result = None
    for epoch in range(rounds):
        A = coo_matrix((data,(rows,cols)),shape=(len(low),len(costs))).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
            fit = milp(np.asarray(costs),bounds=Bounds(lo,hi),
                       integrality=np.ones(len(lo),dtype=np.uint8),
                       constraints=LinearConstraint(A,low,high),
                       options={"threads":1,"time_limit":seconds,"mip_rel_gap":.0001})
        if fit.x is None:
            if log:
                log("no cover",epoch,fit.message)
            break
        solution = np.rint(fit.x).astype(int)
        used = nx.MultiGraph()
        ends = Counter({u:int(solution[z]) for u,z in end.items() if solution[z]})
        for u,v in graph.edges:
            for _ in range(solution[edge[u,v]]):
                used.add_edge(u,v)
        components = list(nx.connected_components(used))
        before = len(cuts)
        for region in components:
            anchored(region)
        pieces = _join_loops(graph, _pieces(used,starts,ends,owned), .8)
        diag = dict(epoch=epoch, status=int(fit.status), cuts=len(cuts), ends=dict(ends),
                    components=len(components),pieces=len(pieces),length=sum(map(len,pieces)),
                    cost=int(np.dot(solution,food)),repeat=sum(int(solution[j]) for j in repeat.values()))
        if log:
            log("cover",diag)
        if result is None or len(pieces)+diag['repeat'] < len(result[0])+result[1]['repeat']:
            result = pieces,diag
        if len(cuts)==before:
            break
    return result
