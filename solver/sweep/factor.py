"""Prize-aware, vertex-disjoint path covers of an undirected tile graph."""

from __future__ import annotations

from collections import Counter
from heapq import heappop, heappush
from math import ceil, fsum, inf, isfinite
from random import Random
from time import monotonic
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def _problem(graph, prizes, required):
    # The keys are the induced vertex set. This also accepts a NetworkX Graph.
    adjacency = {v: set() for v in graph}
    for v in adjacency:
        for w in graph[v]:
            if w in adjacency and w != v:
                adjacency[v].add(w)
                adjacency[w].add(v)
    missing = required - adjacency.keys()
    if missing:
        raise ValueError(f"required tiles outside the induced graph: {sorted(missing)}")
    rewards = {v: float(prizes.get(v, 0)) for v in adjacency}
    if any(not isfinite(p) for p in rewards.values()):
        raise ValueError("tile prizes must be finite")
    targets = required or {v for v, p in rewards.items() if p > 0}

    # An optional-only component would cost an extra path. Removing it always
    # improves the primary objective. Keep all possible connectors elsewhere.
    components = []
    seen = set()
    for root in sorted(targets):
        if root in seen:
            continue
        component = [root]
        seen.add(root)
        for v in component:
            for w in adjacency[v] - seen:
                seen.add(w)
                component.append(w)
        components.append(component)
    nodes = sorted(seen)
    index = {v: i for i, v in enumerate(nodes)}
    adj = [{index[w] for w in adjacency[v]} for v in nodes]
    return (nodes, adj, [rewards[v] for v in nodes], {index[v] for v in targets},
            [[index[v] for v in component] for component in components])


def _component_bounds(adj, components, targets):
    """Degree deficits and the number of required branches at any articulation."""
    bounds = []
    discovery = [-1] * len(adj)
    low = discovery.copy()
    parent = discovery.copy()
    subtree = [int(v in targets) for v in range(len(adj))]
    branches = [0] * len(adj)
    separated = [0] * len(adj)
    stamp = 0
    for group in components:
        leaves = Counter(next(iter(adj[v])) for v in group if v in targets and len(adj[v]) == 1)
        deficit = sum(leaves.values()) + sum(max(0, count - 2) for count in leaves.values())
        lower = max(1, (deficit + 1) // 2)

        root = group[0]
        discovery[root] = low[root] = stamp
        stamp += 1
        stack = [(root, iter(adj[root]))]
        while stack:
            v, neighbors = stack[-1]
            w = next(neighbors, None)
            if w is None:
                stack.pop()
                p = parent[v]
                if p != -1:
                    subtree[p] += subtree[v]
                    low[p] = min(low[p], low[v])
                    if low[v] >= discovery[p] and subtree[v]:
                        separated[p] += subtree[v]
                        branches[p] += 1
            elif discovery[w] == -1:
                parent[w] = v
                discovery[w] = low[w] = stamp
                stamp += 1
                stack.append((w, iter(adj[w])))
            elif w != parent[v]:
                low[v] = min(low[v], discovery[w])
        for v in group:
            other = subtree[root] - separated[v] - int(v in targets) > 0
            # Deleting one vertex can split at most one of the paths in two.
            lower = max(lower, branches[v] + int(other) - 1)
        bounds.append(lower)
    return bounds


def _pieces(factor, active):
    """Enumerate paths from their endpoints, then enumerate the remaining cycles."""
    size = len(factor)
    owner = [-1] * size
    position = [-1] * size
    orders, cycles = [], []
    starts = [v for v in range(size) if active[v] and len(factor[v]) < 2]
    for root in starts + list(range(size)):
        if not active[root] or owner[root] >= 0:
            continue
        number = len(orders)
        order = []
        v = root
        while v != -1:
            owner[v] = number
            position[v] = len(order)
            order.append(v)
            v = next((w for w in factor[v] if owner[w] == -1), -1)
        orders.append(order)
        cycles.append(len(factor[root]) == 2)
    return orders, cycles, owner, position


def _apply(factor, remove, add):
    for u, v in remove:
        factor[u].remove(v)
        factor[v].remove(u)
    for u, v in add:
        factor[u].add(v)
        factor[v].add(u)


def _four_swaps(adj, factor, cycles, owner):
    """Replace opposite occupied edges of a four-cycle by its other two edges."""
    used = set()
    for a, neighbors in enumerate(adj):
        left = owner[a]
        if left < 0 or left in used or not factor[a]:
            continue
        for c in neighbors:
            right = owner[c]
            if c <= a or right < 0 or right == left or right in used:
                continue
            if not (cycles[left] or cycles[right]):
                continue
            exchange = next(((b, d) for b in factor[a] for d in factor[c] if d in adj[b]), None)
            if exchange is not None:
                b, d = exchange
                _apply(factor, [(a, b), (c, d)], [(a, c), (b, d)])
                used.update((left, right))
                break
    return len(used) // 2


def _merges_after_exchange(old, new, groups, cycles, owner, position):
    """Count connected segments after three cuts without walking the whole cover."""
    if len(groups) == 3:
        # One edge per component. Every included cycle opens into one segment.
        return any(cycles[g] for g in groups)
    cuts = {g: [] for g in groups}
    for u, v in old:
        start, stop = sorted((position[u], position[v]))
        cuts[owner[u]].append(stop if stop == start + 1 else 0)
    labels = {}
    for u, v in old:
        for vertex in (u, v):
            g = owner[vertex]
            segment = sum(cut <= position[vertex] for cut in cuts[g])
            if cycles[g]:
                segment %= len(cuts[g])
            labels[vertex] = (g, segment)
    for u, v in new:
        a, b = labels[u], labels[v]
        if a != b:
            labels = {i: a if label == b else label for i, label in labels.items()}
    return len(set(labels.values())) < len(groups)


def _three_swaps(adj, factor, cycles, owner, position, deadline):
    """Search alternating six-cycles for a degree-preserving three-edge splice."""
    used = set()
    swaps = 0
    for a, neighbors in enumerate(adj):
        left = owner[a]
        if a % 32 == 0 and monotonic() >= deadline:
            break
        if left < 0 or left in used or not factor[a]:
            continue
        for f in neighbors:
            right = owner[f]
            if f <= a or right < 0 or right == left or right in used:
                continue
            found = False
            for b in factor[a]:
                for e in factor[f]:
                    for c in adj[b] - factor[b]:
                        mid = owner[c]
                        if (mid < 0 or mid in used or c in (a, e, f)
                                or not (cycles[left] or cycles[right] or cycles[mid])):
                            continue
                        for d in factor[c]:
                            if d in (a, b, e, f) or d not in adj[e] or d in factor[e]:
                                continue
                            old = ((a, b), (c, d), (e, f))
                            new = ((a, f), (b, c), (d, e))
                            groups = {left, mid, right}
                            if _merges_after_exchange(old, new, groups, cycles, owner, position):
                                _apply(factor, old, new)
                                used.update(groups)
                                swaps += 1
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
    return swaps


def _exposed_ends(adj, orders, cycles, owner, position):
    # Each option records the edges to remove and add to expose this vertex.
    options = {}
    for g, path in enumerate(orders):
        if cycles[g]:
            for i, v in enumerate(path):
                options[v] = ([(v, path[i - 1])], [])
            continue
        options[path[0]] = ([], [])
        options[path[-1]] = ([], [])
        for end, step in ((path[0], -1), (path[-1], 1)):
            for pivot in adj[end]:
                if owner[pivot] != g:
                    continue
                i = position[pivot] + step
                if 0 <= i < len(path) and path[i] != end:
                    options.setdefault(path[i], ([(pivot, path[i])], [(pivot, end)]))
    return options


def _join_ends(adj, factor, options, owner):
    candidates = []
    for u, (remove_u, add_u) in options.items():
        for v in adj[u]:
            if v > u and v in options and owner[v] != owner[u]:
                remove_v, add_v = options[v]
                edits = len(remove_u) + len(add_u) + len(remove_v) + len(add_v)
                candidates.append((edits, u, v))
    used = set()
    for _, u, v in sorted(candidates):
        if owner[u] in used or owner[v] in used:
            continue
        _apply(factor, *options[u])
        _apply(factor, *options[v])
        _apply(factor, [], [(u, v)])
        used.update((owner[u], owner[v]))
    return len(used) // 2


def _insert_paths(adj, factor, orders, cycles, owner):
    """Insert a path, including a singleton, into an occupied neighboring edge."""
    used = set()
    for g, path in enumerate(orders):
        if cycles[g] or g in used:
            continue
        u, v = path[0], path[-1]
        for a in adj[u]:
            other = owner[a]
            if other < 0 or other == g or other in used:
                continue
            b = next((w for w in factor[a] if w in adj[v]), None)
            if b is not None:
                _apply(factor, [(a, b)], [(a, u), (v, b)])
                used.update((g, other))
                break
    return len(used) // 2


def _bridge(adj, factor, active, options, owner, prizes):
    """Join exposed ends through unused tiles, preferring little lost prize."""
    root = [-1] * len(adj)
    parent = root.copy()
    distance = [inf] * len(adj)
    heap = []
    for v in options:
        root[v], distance[v] = v, 0.0
        heappush(heap, (0.0, v))
    weight = [0 if occupied else 1 + max(0, -prizes[v]) for v, occupied in enumerate(active)]
    best, link = inf, None
    while heap:
        cost, u = heappop(heap)
        if cost >= best:
            break
        if cost != distance[u]:
            continue
        for v in adj[u]:
            if active[v] and v not in options:
                continue
            step = weight[u] + weight[v]
            if root[v] >= 0 and owner[root[u]] != owner[root[v]]:
                total = cost + step + distance[v]
                if total < best:
                    best, link = total, (u, v)
            if cost + step < distance[v]:
                distance[v], root[v], parent[v] = cost + step, root[u], u
                heappush(heap, (distance[v], v))
    if link is None:
        return False
    sides = []
    for v in link:
        side = []
        while v != -1:
            side.append(v)
            v = parent[v]
        sides.append(side)
    path = sides[0][::-1] + sides[1]
    if owner[path[0]] == owner[path[-1]]:
        return False
    _apply(factor, *options[path[0]])
    _apply(factor, *options[path[-1]])
    _apply(factor, [], zip(path, path[1:]))
    for v in path:
        active[v] = True
    return True


def _patch(adj, factor, active, prizes, deadline, stats):
    while monotonic() < deadline:
        orders, cycles, owner, position = _pieces(factor, active)
        if len(orders) <= 1:
            break
        if any(cycles):
            swaps = _four_swaps(adj, factor, cycles, owner)
            if swaps:
                stats["four_edge_cycles"] += swaps
                continue
            swaps = _three_swaps(adj, factor, cycles, owner, position, deadline)
            if swaps:
                stats["three_edge_splices"] += swaps
                continue
        options = _exposed_ends(adj, orders, cycles, owner, position)
        joins = _join_ends(adj, factor, options, owner) or _insert_paths(adj, factor, orders, cycles, owner)
        if joins:
            stats["path_joins"] += joins
            continue
        if any(not v for v in active) and _bridge(adj, factor, active, options, owner, prizes):
            stats["filler_bridges"] += 1
            continue
        break
    return _pieces(factor, active)[:2]


def _greedy_factor(adj, required, prizes, tie, include_fillers):
    active = [include_fillers or v in required or prize > 0 for v, prize in enumerate(prizes)]
    unused = active.copy()
    free = [sum(unused[w] for w in neighbors) for neighbors in adj]
    factor = [set() for _ in adj]
    for root in sorted(range(len(adj)), key=lambda v: (free[v], tie[v])):
        if not unused[root]:
            continue
        unused[root] = False
        for w in adj[root]:
            free[w] -= 1
        for _ in range(2):
            v = root
            while True:
                w = min((i for i in adj[v] if unused[i]),
                        key=lambda i: (free[i], -prizes[i], tie[i]), default=None)
                if w is None:
                    break
                factor[v].add(w)
                factor[w].add(v)
                unused[w] = False
                for i in adj[w]:
                    free[i] -= 1
                v = w
    return factor, active


def _clean_order(order, cyclic, adj, targets, prizes):
    """Best ordered subsequence including all mandatory tiles and using walk edges."""
    anchor = next((i for i, v in enumerate(order) if v in targets), None)
    if anchor is None:
        return []
    if cyclic:
        # Open at the end of the least profitable optional arc around the ring.
        order = order[anchor:] + order[:anchor]
        best, run, end = 0, 0, 0
        for i, v in enumerate(order):
            run = 0 if v in targets else min(0, run) + prizes[v]
            if run < best:
                best, end = run, i
        if best < 0:
            order = order[end + 1:] + order[:end + 1]
    if all(v in targets for v in order):
        return order
    position = {v: i for i, v in enumerate(order)}
    scores, previous = [], []
    last_target = -1
    for i, v in enumerate(order):
        # Scores compare net prize first and number of visited tiles second.
        candidates = [(scores[j], j) for w in adj[v]
                      if last_target <= (j := position.get(w, -1)) < i and j >= 0]
        if last_target < 0:
            candidates.append(((0, 0), -1))
        (reward, length), prev = max(candidates)
        scores.append((reward + prizes[v], length - 1))
        previous.append(prev)
        if v in targets:
            last_target = i
    end = max(range(last_target, len(order)), key=scores.__getitem__)
    path = []
    while end != -1:
        path.append(order[end])
        end = previous[end]
    return path[::-1]


class _FactorMilp:
    """Select binary edges and optional vertices; vertices minus edges counts paths."""

    def __init__(self, adj, prizes, targets, components, bounds):
        self.adj = adj
        self.targets = targets
        self.edges = [(u, v) for u, neighbors in enumerate(adj) for v in sorted(neighbors) if u < v]
        self.edge_index = {e: i for i, e in enumerate(self.edges)}
        offset = len(self.edges)
        self.optional = {v: offset + i for i, v in enumerate(v for v in range(len(adj)) if v not in targets)}
        span = fsum(abs(prizes[v]) for v in self.optional)
        self.scale = 2 * max(1.0, span)
        self.min_reward = fsum(min(0, prizes[v]) for v in self.optional)
        # The normalized optional reward spans at most half a path. Fixed
        # mandatory vertices add the same constant to every objective value.
        self.cost = np.full(offset + len(self.optional), -1.0)
        for v, column in self.optional.items():
            self.cost[column] = 1 - prizes[v] / self.scale
        self.rows, self.columns, self.values, self.upper = [], [], [], []
        self.cut_sets = set()
        incident = [[] for _ in adj]
        for i, (u, v) in enumerate(self.edges):
            incident[u].append(i)
            incident[v].append(i)
        for v, neighbors in enumerate(incident):
            row = [(e, 1) for e in neighbors]
            if v in targets:
                self._row(row, 2)
            else:
                z = self.optional[v]
                self._row(row + [(z, -2)], 0)
                for e in neighbors:
                    self._row([(e, 1), (z, -1)], 0)
        for group, lower in zip(components, bounds):
            group_edges = {e for v in group for e in incident[v]}
            row = [(e, 1) for e in sorted(group_edges)]
            row.extend((self.optional[v], -1) for v in group if v not in targets)
            self._row(row, sum(v in targets for v in group) - lower)

    def _row(self, coefficients, upper):
        row = len(self.upper)
        self.upper.append(upper)
        for column, value in coefficients:
            self.rows.append(row)
            self.columns.append(column)
            self.values.append(value)

    def cut(self, cycle):
        nodes = frozenset(cycle)
        if nodes in self.cut_sets:
            return
        self.cut_sets.add(nodes)
        # In every forest, edges internal to S are at most the selected
        # vertices of S minus one selected representative (zero if omitted).
        root = next((v for v in cycle if v in self.targets), cycle[0])
        row = [(self.edge_index[u, v], 1) for u in cycle for v in self.adj[u] if u < v and v in nodes]
        row.extend((self.optional[v], -1) for v in cycle if v != root and v in self.optional)
        self._row(row, sum(v in self.targets and v != root for v in cycle))

    def solve(self, seconds, seed):
        matrix = coo_matrix((self.values, (self.rows, self.columns)),
                            shape=(len(self.upper), len(self.cost))).tocsc()
        with warnings.catch_warnings():
            # SciPy forwards these documented HiGHS options to its backend.
            warnings.filterwarnings("ignore", message="Unrecognized options detected:.*", category=RuntimeWarning)
            return milp(self.cost, integrality=np.ones(len(self.cost), dtype=np.uint8),
                        bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(matrix, -np.inf, self.upper),
                        options={"time_limit": seconds, "mip_rel_gap": 0.0,
                                 "threads": 1, "random_seed": seed % 2_147_483_647})

    def unpack(self, x):
        if x is None or not np.all(np.isfinite(x)) or np.max(np.abs(x - np.rint(x))) > 1e-5:
            return None
        active = [v in self.targets or x[self.optional[v]] > 0.5 for v in range(len(self.adj))]
        factor = [set() for _ in self.adj]
        for i in np.flatnonzero(x[:len(self.edges)] > 0.5):
            u, v = self.edges[i]
            if not active[u] or not active[v]:
                return None
            factor[u].add(v)
            factor[v].add(u)
        if any(len(neighbors) > 2 for neighbors in factor):
            return None
        return factor, active


def factor_paths(graph, prizes, required=(), *, time_limit=10.0, seed=0):
    """Return disjoint tile-ID paths and optimization diagnostics.

    Minimize the number of paths covering every required tile, then maximize
    the sum of visited prizes. If no required tiles are supplied, the strictly
    positive-prize tiles are the targets. Missing prizes default to zero.
    The keys of the adjacency mapping (or NetworkX graph) define the walkable
    vertices. Unlisted required tile IDs raise ValueError.

    A chronological HiGHS status of 0 refers to that round's relaxation.
    Only diagnostics['optimal'] certifies both objectives for the returned
    forest, either by structural bounds or within the MILP solver tolerances.
    diagnostics['path_count_proven'] concerns only the first objective.
    """
    start = monotonic()
    time_limit = float(time_limit)
    if not isfinite(time_limit) or time_limit < 0:
        raise ValueError("time_limit must be finite and nonnegative")
    deadline = start + time_limit
    required = set(required)
    nodes, adj, reward, targets, components = _problem(graph, prizes, required)
    bounds = _component_bounds(adj, components, targets)
    lower_paths = sum(bounds)
    best = [[v] for v in sorted(targets)]
    best_prize = fsum(reward[v] for v in targets)
    positive_optional = {v for v, p in enumerate(reward) if p > 0 and v not in targets}
    negative_optional = {v for v, p in enumerate(reward) if p < 0 and v not in targets}
    best_optional_prize = 0.0
    best_size = len(best)
    possible_prize_attained = not positive_optional
    stats = {"four_edge_cycles": 0, "three_edge_splices": 0, "path_joins": 0, "filler_bridges": 0}
    history = []
    source = None
    model = None
    dual = None

    def consider(orders, cycles):
        nonlocal best, best_prize, best_optional_prize, best_size, possible_prize_attained
        paths = [_clean_order(path, cyclic, adj, targets, reward) for path, cyclic in zip(orders, cycles)]
        paths = [path for path in paths if path]
        selected = {v for path in paths for v in path}
        optional_prize = fsum(reward[v] for v in selected if v not in targets)
        score = (len(paths), -optional_prize, len(selected))
        if score < (len(best), -best_optional_prize, best_size):
            best, best_size, best_optional_prize = paths, len(selected), optional_prize
            best_prize = fsum(reward[v] for v in selected)
            possible_prize_attained = positive_optional <= selected and negative_optional.isdisjoint(selected)

    if nodes:
        rng = Random(int(seed))
        heuristic_end = start + min(0.3, time_limit * 0.15)
        modes = [True, False] if len(targets) != len(nodes) else [True, True]
        for attempt, fillers in enumerate(modes):
            if attempt and (monotonic() >= heuristic_end or (len(best) == lower_paths and possible_prize_attained)):
                break
            tie = list(range(len(nodes)))
            if seed or attempt:
                rng.shuffle(tie)
            factor, active = _greedy_factor(adj, targets, reward, tie, fillers)
            consider(*_pieces(factor, active)[:2])
            if len(best) != lower_paths or not possible_prize_attained:
                consider(*_patch(adj, factor, active, reward, heuristic_end, stats))
    if len(best) == lower_paths and possible_prize_attained:
        source = "component and prize bounds"

    if source is None and monotonic() < deadline:
        model = _FactorMilp(adj, reward, targets, components, bounds)
    last_without_incumbent = False
    while model is not None and len(model.cost) and monotonic() + 0.01 < deadline:
        remaining = deadline - monotonic()
        # A quick relaxation can leave many short cycles. Reserve time to
        # patch the incumbent and re-solve with its violated forest cuts.
        fraction = 0.97 if last_without_incumbent else (0.70 if history else 0.55)
        result = model.solve(max(0.001, remaining * fraction), int(seed) + len(history))
        bound = getattr(result, "mip_dual_bound", None)
        if bound is not None and isfinite(bound):
            # HiGHS omits the constant contribution of mandatory vertices.
            bound = float(bound) + len(targets)
            dual = bound if dual is None else max(dual, bound)
            lower_paths = max(lower_paths, ceil(dual + model.min_reward / model.scale - 1e-6))
        entry = {"status": int(result.status), "cycles": None, "cuts_before": len(model.cut_sets)}
        history.append(entry)
        solution = model.unpack(result.x)
        if solution is None:
            if result.status != 1 or last_without_incumbent:
                break
            last_without_incumbent = True
            continue
        last_without_incumbent = False
        factor, active = solution
        orders, cycles, _, _ = _pieces(factor, active)
        raw_count = len(orders) - sum(cycles)
        raw_prize = fsum(reward[v] for v in model.optional if active[v])
        entry.update(cycles=sum(cycles), relaxation_paths=raw_count)
        consider(orders, cycles)
        for order, cyclic in zip(orders, cycles):
            if cyclic:
                model.cut(order)
        if sum(cycles) or len(orders) > 1:
            patch_end = min(deadline, monotonic() + min(0.8, 0.30 * max(0, deadline - monotonic())))
            patched, closed = _patch(adj, factor, active, reward, patch_end, stats)
            consider(patched, closed)
            for order, cyclic in zip(patched, closed):
                if cyclic:
                    model.cut(order)
        if len(best) == lower_paths and possible_prize_attained:
            source = "path lower bound and prize bound"
            break
        if result.status == 0 and raw_count == len(best) and raw_prize == best_optional_prize:
            source = "feasible cover matches optimal factor relaxation"
            lower_paths = len(best)
            break
        if len(model.cut_sets) == entry["cuts_before"] and result.status != 1:
            break

    # Canonical orientation and ordering make a fixed seed easy to replay.
    paths = [min([nodes[v] for v in path], [nodes[v] for v in reversed(path)]) for path in best]
    paths.sort(key=lambda p: (-len(p), p))
    return paths, {
        "status": "optimal" if source else "incumbent", "optimal": source is not None,
        "optimality_source": source, "path_count_proven": len(paths) == lower_paths,
        "lower_bound_paths": lower_paths, "paths": len(paths), "total_prize": best_prize,
        "required_count": len(required), "covered_required": len(required), "target_count": len(targets),
        "selected_nodes": best_size, "milp_rounds": len(history), "rounds": history,
        "subtour_cuts": len(model.cut_sets) if model else 0, "normalized_objective_lower_bound": dual,
        "patches": stats, "elapsed_s": monotonic() - start,
    }
