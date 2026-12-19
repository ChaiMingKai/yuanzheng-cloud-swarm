"""Food-price lower bounds for reaching optional rewards on a map.

The caller prices cells in integer units. Any first-clear plan, after
identifying fixed portal pairs, must be connected to the initial territory.
Contract every connected group of zero-cost cells and grant all its prizes
upon entry. Relax the resulting directed tree problem to a linear program.
Each cut added below is necessary for a rooted tree. Terminating early only
weakens the bound. The LP dual is checked with integer arithmetic.
"""
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class AccessEstimate:
    lower: int
    selected: dict
    rounds: int
    cuts: int
    complete: bool


def _compress(adj, owned, tolls, prizes):
    """Map cells to components, with all occupied cells in component 0."""
    which = {}
    values = []

    def visit(starts):
        i = len(values)
        stack = list(starts)
        reward = 0
        while stack:
            u = stack.pop()
            if u in which:
                continue
            which[u] = i
            if u not in owned:
                reward += prizes.get(u, 0) - tolls[u]
            if u in owned or tolls[u] == 0:
                stack.extend(v for v in adj[u] if v not in which and tolls[v] == 0)
        values.append(reward)

    visit(owned)
    for u in sorted(adj):
        if u not in which:
            visit([u])
    edges = sorted({(which[u], which[v]) for u in adj for v in adj[u]
                    if which[u] != which[v] and which[v] != 0})
    return which, values, edges


def _checked_dual(A, rhs, cost, dual):
    """Certify a lower bound for min c*x, A*x <= b, 0 <= x <= 1."""
    # A valid dual needs nonpositive multipliers. Any negative reduced
    # costs can be charged in full since each variable is bounded by 1.
    scale = 100000
    y = [min(0, round(float(p)*scale)) for p in dual]
    reduced = [int(c)*scale for c in cost]
    lower = 0
    for i, weight in enumerate(y):
        if weight:
            lower += weight * rhs[i]
            for j in range(A.indptr[i], A.indptr[i+1]):
                reduced[A.indices[j]] -= weight * int(A.data[j])
    lower += sum(min(0, x) for x in reduced)
    return -((-lower)//scale)


def access_lower_bound(adj, owned, tolls, prizes, *, rounds=35, jumps=0):
    """Bound paid tolls plus missed prizes for a connected expansion.

    The diagnostic selection is a fractional LP solution. Only the checked
    lower bound is suitable for pruning. Inputs use an undirected graph,
    nonnegative integer tolls/prizes, and at least one occupied vertex.
    Each optional jump may connect one arbitrary additional component to
    the root for free. Its landing still pays the vertex activation toll.
    """
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order

    if jumps < 0 or int(jumps) != jumps:
        raise ValueError("Expected a nonnegative number of jumps")
    if not owned or rounds < 1 or not set(owned).issubset(adj):
        raise ValueError("Expected occupied vertices and a positive iteration limit")
    if any(v < 0 or int(v) != v for row in (tolls, prizes) for v in row.values()):
        raise ValueError("Prices must be nonnegative integers")
    which, values, edges = _compress(adj, owned, tolls, prizes)
    n = len(values)
    offset = sum(int(p) for u,p in prizes.items() if u not in owned)-int(values[0])
    if n == 1:
        return AccessEstimate(offset, dict.fromkeys(adj, 1.), 0, 0, True)
    extra = set()
    if jumps:
        extra = {(0,i) for i in range(1,n)}-set(edges)
        edges = sorted(set(edges) | extra)
    # Each vertex has an activation variable. The incoming arcs sum to it.
    # Suppress both 2-cycles and dead ends that carry no reward.
    incoming, outgoing = defaultdict(list), defaultdict(list)
    col = {e: n+i for i,e in enumerate(edges)}
    rows, cols, data, rhs = [], [], [], []

    def add(pos, neg, bound=0):
        for group, sign in ((pos,1), (neg,-1)):
            for j in group:
                rows.append(len(rhs))
                cols.append(j)
                data.append(sign)
        rhs.append(bound)

    for (u,v), j in col.items():
        incoming[v].append(j)
        outgoing[u].append(j)
        if u:
            add([j, col[v,u]], [u])
    add([], [0], -1)
    if extra:
        add([col[e] for e in sorted(extra)], [], int(jumps))
    for i in range(1,n):
        add([i], incoming[i])
        add(incoming[i], [i])
        if values[i] <= 0:
            add([i], outgoing[i])

    cost = [0] + [-int(v) for v in values[1:]] + [0]*len(edges)
    sources = np.array([e[0] for e in edges], dtype=np.int32)
    sinks = np.array([e[1] for e in edges], dtype=np.int32)
    certified = 0
    active = set()
    complete = False
    for iteration in range(1,rounds+1):
        A = coo_matrix((data,(rows,cols)),shape=(len(rhs),len(cost))).tocsr()
        fit = linprog(cost, A_ub=A, b_ub=rhs, bounds=(0,1), method="highs-ds")
        if not fit.success:
            raise RuntimeError(fit.message)
        certified = max(certified, offset+_checked_dual(A,rhs,cost,fit.ineqlin.marginals))
        # Separate all active terminals. The flow calculation is a cut
        # finder only. Check each violation against the original LP values.
        cap = np.rint(fit.x[n:]*1000000).astype(np.int32)
        network = csr_matrix((cap,(sources,sinks)),shape=(n,n))
        added = False
        for t in range(1,n):
            if values[t] <= 0 or fit.x[t] <= 1.e-7:
                continue
            flow = maximum_flow(network, 0, t)
            if flow.flow_value >= round(1000000*fit.x[t]):
                continue
            residual = network-flow.flow
            residual.eliminate_zeros()
            # Take both sides of the residual graph to expose narrow
            # bottlenecks close to the root and close to the prize.
            for net, source in ((residual,0), (residual.T.tocsr(),t)):
                reachable = breadth_first_order(net,source,return_predecessors=False)
                part = np.full(n,source == 0)
                part[reachable] = source != 0
                if part[0] or not part[t]:
                    continue
                crossing = tuple(np.flatnonzero(~part[sources] & part[sinks])+n)
                if (t,crossing) in active or sum(fit.x[j] for j in crossing) >= fit.x[t]-1.e-7:
                    continue
                add([t], crossing)
                active.add((t,crossing))
                added = True
        if not added:
            complete = True
            break
    return AccessEstimate(certified, {u:float(fit.x[i]) for u,i in which.items()},
                          iteration,len(active),complete)
