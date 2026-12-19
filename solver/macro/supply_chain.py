"""Find long saving walks ending at the exit most useful to the next crew.

Use the actual post-airlift territory and enumerate simple charge sequences
up to the last activation of each tower. Keep one optimal chain for each
terminal hex, then vary the exit and price other roads against these choices.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from solver.macro import mesh_kernel as kernel
from solver.macro.after_flight import SupplyFront


@njit
def paths_to_exits(nb, land, old, start, terms, noise, scale):
    n = len(land)
    scores = np.full(n, -1e9)
    labels = np.full((n, terms), -1, np.int32)
    savings = np.zeros(n, np.int32)
    stack = np.full(terms + 1, -1, np.int32)
    heads = np.zeros(terms + 1, np.int32)
    y = np.zeros(terms + 1)
    paid = np.zeros(terms + 1, np.int32)
    active = old.copy()
    active[start] = 1
    stack[0] = start
    i = 0
    scans = 0
    while i >= 0:
        u = stack[i]
        if heads[i] >= nb.shape[1] or nb[u, heads[i]] < 0:
            active[u] = 0
            heads[i] = 0
            i -= 1
            continue
        v = nb[u, heads[i]]
        heads[i] += 1
        if active[v] or land[v, 0] != 0:
            continue
        stack[i + 1] = v
        paid[i + 1] = paid[i] + land[v, 3]
        y[i + 1] = y[i] + land[v, 3] + scale * noise[v]
        if i + 1 == terms:
            scans += 1
            if y[i + 1] > scores[v]:
                scores[v] = y[i + 1]
                for k in range(terms):
                    labels[v, k] = stack[k + 1]
                savings[v] = paid[i + 1]
        else:
            i += 1
            active[v] = 1
    return labels, savings, scores, scans


class Outlets(SupplyFront):
    def catalog(self, rng, log):
        self.rng = rng
        self.decks = {}
        for v in sorted(self.left):
            u = self.ix[v]
            k = int(self.land[u, 4])
            if not 1 <= k <= 11:
                continue
            deck = self.decks[v] = []
            serial = set()
            for shift, scale in enumerate([0.0, 0.8, 1.15]):
                labels, rebate, _, scans = paths_to_exits(
                    self.nb,
                    self.land,
                    self.old,
                    u,
                    k,
                    np.roll(self.noise, 101 * shift),
                    scale,
                )
                for end in np.flatnonzero(rebate):
                    p = tuple(int(x) for x in labels[end, :])
                    if p in serial:
                        continue
                    serial.add(p)
                    # A dead end that has already consumed all adjacent
                    # ground needs paid steps to leave its new territory.
                    closed = set(p) | {u}
                    fresh = [
                        j
                        for j in self.nb[end]
                        if j >= 0 and not self.old[j] and j not in closed
                    ]
                    fee = sum(self.prices[j, 0] for j in p)
                    access = min((self.prices[j, 0] for j in fresh), default=8.0)
                    quality = rebate[end] - fee - access - 0.16 * max(0, 3 - len(fresh))
                    deck.append((float(quality), int(rebate[end]), int(end), p))
            deck.sort(reverse=True)
            if deck:
                log("tower roads", v, k, scans, len(deck), deck[0][:2])
        self.by_order = {}

    def construct(self, orders, rates, offset):
        rng = self.rng
        n = max(map(len, orders))
        jobs = np.full((2, n + 1), -1, np.int64)
        prefer = np.full(len(self.ids), -1, np.int32)
        prices = self.prices.copy()
        for t, order in enumerate(orders):
            jobs[t, : len(order)] = [self.ix[v] for v in order]
            for j, v in enumerate(order):
                if not self.decks.get(v):
                    continue
                next_target = self.ix[order[j + 1]] if j + 1 < len(order) else None
                mode = 0 if next_target is None else rng.choice((0, 1, 2, 4))
                key = v, next_target, mode
                if key not in self.by_order:
                    values = []
                    for val, rebate, end, p in self.decks[v]:
                        distance = int(self.dist[end, next_target]) if mode else 0
                        values.append((val - mode * distance, rebate, end, p))
                    self.by_order[key] = sorted(values, reverse=True)[:60]
                rows = self.by_order[key]
                k = int((rng.random() ** 3) * len(rows)) if rng.random() < 0.79 else 0
                _, _, _, moves = rows[k]
                tip = self.ix[v]
                for vertex in moves:
                    prefer[tip] = vertex
                    prices[vertex, 3] += 85.0
                    tip = vertex
        return kernel.build(
            self.nb,
            self.port,
            self.land,
            self.old,
            self.pos,
            jobs,
            prices,
            self.noise,
            np.asarray(rates, dtype=np.float64),
            self.dist,
            self.ap,
            offset,
            prefer,
        )
