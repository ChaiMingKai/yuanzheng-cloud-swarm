"""Cross previously occupied land between first captures with a supply charge.

Keep one physical walk label per cell and number of charges used. Each
layer opens a multi-source shortest-path search over the owned network.
A fresh destination consumes exactly one charge; walking on an existing
road consumes grain only. Reject repeated claims on each proposed trail.
"""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np

from solver.macro import mesh_kernel as kernel
from solver.macro.after_flight import SupplyFront
from solver.macro.spatial_plan import njit


@njit
def reach(nb, land, old, root, k, penalty, step, leave, budget):
    n = len(old)
    a = np.full(n, 1e12)
    a[root] = 0.0
    seen = np.full((n, k + 1), -1, np.int32)
    seen[root, 0] = root
    before = np.full((k, n), -1, np.int32)
    take = np.full((k, n), -1, np.int32)
    calls = 0
    for level in range(k):
        tariff = np.full(n, 1e12)
        parent = before[level]
        path_owner = np.full(n, -1, np.int32)
        entered = take[level]
        heap = [(0.0, np.int64(root))]
        heap.pop()
        for u in range(n):
            if a[u] < 1e10:
                tariff[u] = a[u]
                path_owner[u] = u
                heappush(heap, (a[u], np.int64(u)))
        target = np.full(n, 1e12)
        new = np.full((n, k + 1), -1, np.int32)
        while heap:
            c, u = heappop(heap)
            if c > tariff[u] + 1e-8:
                continue
            origin = path_owner[u]
            for v in nb[u]:
                if v < 0:
                    break
                if old[v]:
                    # A previously paid snapshot is the only shared graph.
                    if land[v, 0] == 6:
                        continue
                    if c + step < tariff[v] - 1e-8:
                        tariff[v] = c + step
                        parent[v] = u
                        path_owner[v] = origin
                        heappush(heap, (c + step, np.int64(v)))
                    continue
                if land[v, 0] != 0:
                    continue
                cost = c + penalty[v] - land[v, 3]
                if cost >= target[v] - 1e-8:
                    continue
                available = True
                for j in range(level + 1):
                    if seen[origin, j] == v:
                        available = False
                        break
                if not available:
                    continue
                calls += 1
                target[v] = cost
                entered[v] = u
                for j in range(level + 1):
                    new[v, j] = seen[origin, j]
                new[v, level + 1] = v
        a = target
        seen = new
    best = 1e12
    goal = -1
    for u in range(n):
        if a[u] + leave[u] < best and a[u] < 1e10:
            goal = u
            best = a[u] + leave[u]
    route = np.empty(budget, np.int32)
    length = 0
    if goal < 0:
        return route[:0], best, calls
    cursor = goal
    for level in range(k - 1, -1, -1):
        if cursor < 0 or length >= budget:
            return route[:0], best, calls
        route[length] = cursor
        length += 1
        cursor = take[level, cursor]
        while cursor >= 0 and before[level, cursor] >= 0:
            if length >= budget:
                return route[:0], best, calls
            route[length] = cursor
            length += 1
            cursor = before[level, cursor]
    if cursor != root:
        return route[:0], best, calls
    return route[:length][::-1].copy(), best, calls


class ReachableSupply(SupplyFront):
    def __init__(self, prior, live, actors, rng):
        super().__init__(prior, live, actors)
        self.rng = rng
        self.crossed = 0
        self.offers = 0
        self.peak = 0
        self.best_on_roads = 0

    def construct(self, orders, rates, offset):
        n = len(self.ids)
        prep = self.rng
        if prep.random() < 0.1:
            return super().construct(orders, rates, offset)
        old = self.old.copy()
        routes = np.full((2, 2 * n), -1, np.int32)
        steps = np.zeros(2, np.int32)
        rates = np.asarray(rates, dtype=np.float64)
        noise = np.roll(self.noise, offset)
        reserve = self.prices.copy()
        earned = 0
        paid = 0
        for t in (0, 1) if prep.randrange(2) else (1, 0):
            v = self.pos[t]
            stops = [self.ix[u] for u in orders[t]]
            path = []
            for j, w in enumerate(stops):
                if old[w]:
                    continue
                way = kernel._road(
                    self.nb,
                    self.port,
                    self.land,
                    old,
                    v,
                    w,
                    False,
                    reserve,
                    self.noise,
                    rates,
                    offset,
                )
                if not len(way) or way[-1] != w:
                    return False, None, None, None
                path.extend(way.tolist())
                old[way] = 1
                v = w
                terms = int(self.land[w, 4])
                if not terms:
                    continue
                price = self.prices[:, 0].copy() + noise * prep.uniform(0.0, 3.1)
                price += np.maximum(0.0, 3 - self.prices[:, 1]) * prep.uniform(
                    -0.72, 0.61
                )
                leave = -self.prices[:, 1] * prep.uniform(0.0, 1.86)
                if j + 1 < len(stops):
                    leave += self.dist[:, stops[j + 1]] * prep.uniform(0, 3.5)
                step = prep.choice((4.15, 5.25, 6.6, 7.75, 8.1, 8.8, 10.5))
                path2, _, _ = reach(
                    self.nb, self.land, old, w, terms, price, step, leave, terms + 50
                )
                if not len(path2):
                    return False, None, None, None
                path.extend(path2.tolist())
                fresh = path2[old[path2] == 0]
                if len(fresh) != terms or len(set(fresh)) != terms:
                    raise ArithmeticError("Charged route must consume each charge once")
                earned += int(np.sum(self.land[fresh, 3]))
                paid += len(path2) - terms
                old[path2] = 1
                v = path[-1]
            steps[t] = len(path)
            routes[t, : len(path)] = path
        self.crossed += int(paid > 0)
        self.offers += 1
        self.peak = max(self.peak, earned)
        self.best_on_roads = max(self.best_on_roads, earned - paid * self.walk)
        return True, routes, steps, old
