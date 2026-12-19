"""Join several local trails, using first-capture ownership and paid crossings.

An edge can cross one tile already occupied by an earlier walk. Degree
constraints give an integer path cover. Disconnected circuits are removed
by lazy edge cuts before paths are returned to the caller.
"""
from collections import defaultdict
from itertools import combinations
from time import perf_counter


def patch_paths(graph, fresh, ends, *, occupied=(), max_crossings=4, seconds=4., require=None):
    """Cover fresh nodes and connect prescribed endpoints, in order.

    Endpoints must be distinct. All non-endpoints are mandatory here.
    require[t] optionally describes a set which path t needs to visit.
    Every returned path contains its physical crossing steps.
    """
    import networkx as nx
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    pins = {v:i for i,p in enumerate(ends) for v in p}
    if len(pins) != 2*len(ends):
        raise ValueError("Each local path needs two distinct endpoints")
    owned = set(occupied)
    nodes = sorted(set(fresh) | pins.keys())
    neighbors = {v:set(graph[v]) for v in nodes}
    obj, rows, lb, ub = [], [], [], []
    def var(cost=0):
        obj.append(cost)
        return len(obj)-1

    def rule(terms, low, high):
        rows.append(terms)
        lb.append(low)
        ub.append(high)

    at = {}
    for v in nodes:
        for t in range(len(ends)):
            if pins.get(v,t) == t:
                at[t,v] = var()
        rule({at[t,v]:1 for t in range(len(ends)) if (t,v) in at},1,1)

    edges = []
    inc = defaultdict(list)
    for u,v in combinations(nodes,2):
        mid = [None] if u in neighbors[v] else sorted(neighbors[u] & neighbors[v] & (set(nodes)|owned))
        for x in mid:
            for t in range(len(ends)):
                if (t,u) not in at or (t,v) not in at:
                    continue
                prev = []
                if x is not None and x not in owned:
                    prev = [at[i,x] for i in range(t) if (i,x) in at]
                    if not prev:
                        continue
                e = var(int(x is not None))
                edges.append((t,u,v,x,e))
                inc[t,u].append(e)
                inc[t,v].append(e)
                if prev:
                    rule({e:1,**{j:-1 for j in prev}},-np.inf,0)
    for (t,v),col in at.items():
        rule({col:-1 if v in pins else -2,**{e:1 for e in inc[t,v]}},0,0)
    for t,group in (require or {}).items():
        rule({at[t,v]:1 for v in group if (t,v) in at},1,np.inf)
    paid = {e:1 for t,u,v,x,e in edges if x is not None}
    rule(paid,0,max_crossings)
    until = perf_counter()+seconds
    while perf_counter() < until:
        idx = [(i,j,v) for i,row in enumerate(rows) for j,v in row.items()]
        r,c,val = zip(*idx)
        A = coo_matrix((val,(r,c)),shape=(len(rows),len(obj))).tocsr()
        result = milp(np.array(obj,float),integrality=1,bounds=Bounds(0,1),
                      constraints=LinearConstraint(A,lb,ub),
                      options={'time_limit':max(.001,until-perf_counter()),'mip_rel_gap':0.})
        if result.x is None:
            return None
        selected = [e for e in edges if result.x[e[-1]]>.5]
        routes = []
        for t,(a,b) in enumerate(ends):
            g = nx.Graph()
            for i,u,v,x,e in selected:
                if i == t:
                    g.add_edge(u,v,via=x)
            for comp in nx.connected_components(g):
                if a not in comp:
                    rule({e:1 for i,u,v,x,e in edges if i==t and u in comp and v in comp},
                         0,len(comp)-1)
            if nx.node_connected_component(g,a) != set(g):
                continue
            path = [a]
            for u,v in nx.utils.pairwise(nx.shortest_path(g,a,b)):
                x = g[u][v]['via']
                if x is not None:
                    path.append(x)
                path.append(v)
            routes.append(path)
        if len(routes) == len(ends):
            return int(round(result.fun)),routes
