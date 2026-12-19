"""Plan two branches from day zero, pricing the paths crews walk twice.

On a rooted paving tree the mask downstream of an edge says whether both
crews need the edge, just one does, or a side excursion must return along it.
The same mask determines which pairs of merit stops lie on opposite sides.
These extra edge prices let us optimize the tree and return walks together.
Estimates only determine the proposals. Every move uses a live SimSession.
"""
from __future__ import annotations

from heapq import heapify, heappop, heappush
from itertools import permutations
from math import inf

import networkx as nx
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(fn):
        return fn

from solver.core.model import SimSession
from solver.opening.junction import _execute, _trails
from solver.opening.planner import _execute_phase_b_exact, _run_day1_relay


@njit
def _connect(weights, neighbors, anchors, repeated):
    """Subset DP for a static proposal on the contracted portal graph."""
    n = len(weights)
    size = len(repeated)
    dp = np.full((size,n), 1e20)
    trace = np.zeros((size,n), dtype=np.int32)
    for i in range(len(anchors)):
        for u in anchors[i]:
            if u >= 0:
                dp[1 << i,u] = weights[u]
    for mask in range(1,size):
        row = dp[mask]
        split = (mask-1) & mask
        while split:
            if split & (mask & -mask):
                left = dp[split]
                right = dp[mask ^ split]
                for u in range(n):
                    value = left[u] + right[u] - weights[u]
                    if value < row[u]:
                        row[u] = value
                        trace[mask,u] = split
            split = (split-1) & mask
        pq = [(row[u],u) for u in range(n) if row[u] < 1e19]
        heapify(pq)
        while pq:
            distance,u = heappop(pq)
            if distance != row[u]:
                continue
            for j in range(neighbors.shape[1]):
                v = int(neighbors[u,j])
                if v < 0:
                    break
                price = distance + weights[v] + repeated[mask]
                if price < row[v] - 1e-8:
                    row[v] = price
                    trace[mask,v] = -(u+1)
                    heappush(pq, (price,v))
    return dp[-1], trace


def _edge_price(n, tips, pairs, step, share, merit):
    """Crossing a subtree cut costs one extra walk per uncancelled pair."""
    prices = np.zeros(1 << n)
    for mask in range(1, 1 << n):
        count = sum((mask >> key) & 1 for key in tips)
        extra = 1 if count == 0 else (count-1)*share
        extra += merit * sum(((mask >> a) ^ (mask >> b)) & 1 for a,b in pairs)
        prices[mask] = extra * step
    return prices


class BranchGraph:
    """Contract portal pairs and reserve optional extra landmarks on the trunk."""
    def __init__(self, m, tower, *, avoid=(), held=None, extra=()):
        self.m = m
        self.tower = tower
        self.held = set(m.badge_bosses if held is None else held)
        if tower not in dict(m.wm_towers) or not self.held <= m.badge_set:
            raise ValueError("Expected an available merit tower and badge targets")
        self.targets = sorted(m.badge_set | set(extra)) + [tower]
        if len(self.targets) > 10:
            raise ValueError("Requires at most ten terminals")
        blocked = (set(m.wm_super_targets) | set(dict(m.wm_towers+m.supply_towers))
                   | set(avoid) | {m.portals[u] for u in avoid if u in m.portals})
        blocked -= set(m.badge_bosses) - self.held
        first = m.bfs_dist(m.start_tile)
        blocked.update(u for u in m.merchants if first.get(u,999) <= 5)
        allowed = set(m.G) - blocked
        if m.start_tile not in allowed or not (set(self.targets) - self.held - {tower}) <= allowed:
            raise ValueError("The start and required direct stops must be traversable")
        rep = {u:min(u,m.portals.get(u,u)) for u in allowed}
        nodes = sorted(set(rep.values()))
        idx = {u:i for i,u in enumerate(nodes)}
        index = {u:idx[v] for u,v in rep.items()}
        self.root = index[m.start_tile]
        edges = self.edges = {}
        groups = self.groups = [[] for _ in nodes]
        adj = [set() for _ in nodes]
        for u in sorted(allowed):
            i = index[u]
            groups[i].append(u)
            for v in m.G[u]:
                if v in allowed and i != index[v]:
                    adj[i].add(index[v])
                    edges[i,index[v]] = u,v
        anchors = []
        for t in self.targets:
            if t in self.held or t == tower:
                anchors.append(sorted({index[u] for u in m.G[t] if u in allowed}))
            else:
                anchors.append([index[t]])

        def pack(rows):
            result = np.full((len(rows),max(map(len,rows))),-1,dtype=np.int64)
            for i,items in enumerate(rows):
                result[i,:len(items)] = sorted(items)
            return result
        self.anchors = pack(anchors)
        self.adj = pack(adj)
        self.nodes = nodes

    def propose(self, tip, pairs, *, share=1., merit=1., scale=1., price=1., wall=0.,
                credit=None):
        m = self.m
        if min(share,merit,scale,price)<0:
            raise ValueError("Expected nonnegative crossing and travel prices")
        key = self.targets.index
        tolls = _edge_price(len(self.targets), [key(tip),key(self.tower)],
                            [(key(a),key(b)) for a,b in pairs],
                            m.eng._move_occupied*scale,share,merit)
        weights = []
        for u in self.nodes:
            loss = max(0.,m.post_cost[u]-m.base_exp[u]/m.marginal_ev_cutoff)
            cost = m.pre_tax[u] + price*loss - wall*(6-m.G.degree(u))
            if u in m.camps:
                cost = 1.
            if u in m.portals:
                cost = m.pre_tax[u] + m.post_cost[u]
            if credit:
                cost -= credit.get(u,0.)
            weights.append(max(.5,cost))
        weights[self.root] = 0.
        values, trace = _connect(np.array(weights), self.adj, self.anchors, tolls)
        if values[self.root] >= 1e19:
            return
        tree = nx.Graph()
        tree.add_node(m.start_tile)
        anchors = {}
        stack = [(len(tolls)-1,self.root)]
        while stack:
            mask,u = stack.pop()
            if len(self.groups[u]) == 2:
                tree.add_edge(*self.groups[u])
            op = int(trace[mask,u])
            if op == 0:
                t = self.targets[mask.bit_length()-1]
                anchors[t] = next(v for v in self.groups[u] if v == t or v in m.G[t])
            elif op < 0:
                v = -op-1
                tree.add_edge(*self.edges[u,v])
                stack.append((mask,v))
            else:
                stack.extend([(op,u),(mask ^ op,u)])
        if not nx.is_tree(tree):
            tree = nx.bfs_tree(tree,m.start_tile).to_undirected()
        ends = anchors[self.tower], anchors[tip]
        return tree, ends, float(values[self.root])


def branch_orders(m, tower, held):
    """Undirected merit transitions with one jump removing any one edge."""
    seen = set()
    for order in permutations(sorted(held)):
        links = [(a,b) for a,b in zip((tower,*order),order)]
        for k in range(len(links)):
            pairs = links[:k]+links[k+1:]
            key = tuple(sorted(tuple(sorted(p)) for p in pairs))
            if key not in seen:
                seen.add(key)
                yield pairs


def launch_branches(graph, proposal, *, keep=3):
    """Dispatch one relay to the merit tower, keeping a second front open."""
    if not proposal or keep <= 0:
        return
    m = graph.m
    tree, ends, estimate = proposal
    ranked = []
    for a,b in _trails(tree,m.start_tile,ends):
        shared = len(set(a)&set(b))
        load = max(len(set(a))-shared,len(set(b))-shared)
        rank = len(a)+len(b)+.2*load
        ranked.append((rank,a,b))
    seen = set()
    for _,a,b in sorted(ranked)[:keep]:
        for main in (1,2):
            s = SimSession(m)
            road = a if main==1 else b
            jumps = set(zip(road,road[1:])) & set(m.portals.items())
            _run_day1_relay(m,s,road,jumps)
            if s.purchased != m.purchase_exp or not all(t.unlocked for t in s.s.teams):
                continue
            if not _execute(s,{1:a,2:b},m.s2_end,main):
                continue
            if not _execute_phase_b_exact(m,s,[(1,graph.tower)],graph.held,allow_scroll=True):
                continue
            if not s.eng.has_bagua(s.s):
                continue
            sig = s.s.day,s.s.food,tuple(t.tile_id for t in s.s.teams)
            if sig in seen:
                continue
            seen.add(sig)
            yield s,dict(tower=graph.tower,ends=ends,main=main,estimate=estimate,
                         portals=sorted(set(m.portals)&set(tree)))


def spatial_openings(m, *, tower_rank=0, reserve_nearest=True, extra_camps=1,
                     include_plain=True, keep=1):
    """Generate open relay branches and optionally weave in a nearby camp.

    For maps with many badge bosses the number of distinct connecting
    orders grows factorially. The specialized two-runner builder yields no
    proposals there, leaving callers free to use their ordinary fallback.
    """
    from solver.opening.steiner_milp import _rank_wm_towers

    if (not 0 <= tower_rank < len(m.wm_towers) or not 1 <= len(m.badge_bosses) <= 4
            or len(m.badge_set) > 9 or keep <= 0 or m.playable_days < 2):
        return
    tower = _rank_wm_towers(m)[tower_rank][0]
    avoid = ()
    if reserve_nearest and len(m.inter_portals) > 1:
        distance = m.bfs_dist(m.start_tile)
        avoid = min(m.inter_portals, key=lambda p:min(distance.get(v,inf) for v in p))
    base = BranchGraph(m,tower,avoid=avoid)
    tip = max(m.badge_bosses,key=lambda u:m.bfs_dist(tower,True).get(u,inf))
    options = []
    for links in branch_orders(m,tower,base.held):
        if any(tower in pair for pair in links):
            continue
        proposal = base.propose(tip,links,wall=.36)
        if proposal is not None:
            options.append((proposal[2],links,proposal))
    if not options:
        return
    _,links,proposal = min(options,key=lambda row:row[:2])
    tree = proposal[0]
    if extra_camps > 0 and len(base.targets)<10:
        nearby = []
        for camp in set(m.camps)-set(tree):
            distance = m.bfs_dist(camp)
            near = min(distance.get(u,inf) for u in tree)
            if near < inf:
                nearby.append((near,camp))
        for _,camp in sorted(nearby)[:extra_camps]:
            graph = BranchGraph(m,tower,avoid=avoid,extra=(camp,))
            alternate = graph.propose(tip,links,wall=.36)
            for sim,meta in launch_branches(graph,alternate,keep=keep):
                yield sim,meta | dict(extra=(camp,))
    if include_plain:
        for sim,meta in launch_branches(base,proposal,keep=keep):
            yield sim,meta | dict(extra=())

