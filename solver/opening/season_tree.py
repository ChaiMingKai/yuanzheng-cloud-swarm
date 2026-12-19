"""A multi-period Steiner recurrence with movable crew terminals.

An edge separates a subset of the service requests from the root. The
cost of attaching the child depends on which walks must cross this cut,
and on the earliest of those walks. A late-only branch may therefore be
cheap even when an adjacent branch is too costly before the badges.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from heapq import heappop, heappush

import networkx as nx
import numpy as np

from solver.macro.spatial_plan import njit


@njit
def combine(nb, options, kind, price, toll, ratio, old):
    """The attachment vertex is paid once, at the parent side of a merge."""
    n = len(nb)
    maximum = 1 << len(options)
    cost = np.full((maximum, n), 1e24)
    prev = np.zeros((maximum, n), np.int32)
    for i, opt in enumerate(options):
        for pos in opt:
            if pos < 0:
                break
            cost[1 << i, pos] = 0.0
    for mask in range(1, maximum):
        target = cost[mask]
        link = prev[mask]
        sub = (mask - 1) & mask
        while sub:
            alt = mask ^ sub
            if alt < sub:
                for j in range(n):
                    v = cost[sub, j] + cost[alt, j]
                    if target[j] > v:
                        target[j] = v
                        link[j] = -sub
            sub = (sub - 1) & mask
        # A dynamic seed set at every usable junction.
        q = [(0.0, 0)]
        q.pop()
        for u in range(n):
            val = target[u]
            if val < 1e22:
                heappush(q, (val, u))
        group = kind[mask]
        while q:
            d, u = heappop(q)
            if d > target[u] + 1e-7:
                continue
            fee = price[group, u] + (toll[mask] if not old[u] else ratio[mask])
            updated = d + fee
            for v in nb[u]:
                if v < 0:
                    break
                if target[v] > updated + 1e-7:
                    target[v] = updated
                    link[v] = u + 1
                    heappush(q, (updated, int(v)))
    return cost[-1].copy(), prev


def table(items):
    rows = [tuple(x) for x in items]
    data = np.full((len(rows), max(map(len, rows))), -1, np.int64)
    for j, row in enumerate(rows):
        data[j, : len(row)] = row
    return data


def uncover(prev, ids, root):
    """Recover the actual edges and each movable terminal's assignment."""
    stack = [(len(prev) - 1, root)]
    edges = []
    positions = {}
    while stack:
        mask, j = stack.pop()
        val = int(prev[mask, j])
        if val == 0:
            if mask & (mask - 1):
                raise ValueError("Unreachable terminal set")
            positions[mask.bit_length() - 1] = ids[j]
        elif val > 0:
            edges.append((ids[j], ids[val - 1]))
            stack.append((mask, val - 1))
        else:
            stack.extend(((-val, j), (mask ^ (-val), j)))
    g = nx.Graph()
    g.add_node(ids[root])
    g.add_edges_from(edges)
    return g, positions


@dataclass(frozen=True)
class Demand:
    """Token names for service, with the unlabelled common root denoted by None."""

    before: tuple
    charge: tuple
    camp: tuple
    return_trip: tuple
    obligations: tuple

    def amounts(self, number, *, old_price=10, late_price=8, war_scale=1.0, empty=0.0):
        def crossings(mask, links):
            def hit(col):
                return col is not None and bool(mask & (1 << col))

            return sum(hit(a) != hit(b) for a, b in links)

        phases = np.zeros(1 << number, np.int64)
        toll = np.zeros(len(phases), np.float64)
        ratio = np.zeros_like(toll)
        need = sum(1 << i for i in set(self.obligations))
        for mask in range(1, len(phases)):
            pre = crossings(mask, self.before)
            charged = crossings(mask, self.charge)
            quick = crossings(mask, self.camp)
            right = crossings(mask, self.return_trip)
            if not pre and mask & need:
                pre = 2
            if not pre and charged:
                pre = 2
            if not (pre or quick or right):
                right = 2
            phases[mask] = 0 if pre else (1 if quick else 2)
            walking = old_price * (pre + charged * war_scale) + late_price * (
                quick + right
            )
            toll[mask] = max(0.0, walking - (old_price if pre else late_price))
            ratio[mask] = (
                walking if mask & need or quick or charged or right != 2 else empty
            )
        return phases, toll, ratio


class Forest:
    def __init__(self, g, root, options):
        if not nx.is_connected(g):
            g = g.subgraph(nx.node_connected_component(g, root))
        self.g = g
        self.ids = ids = sorted(g)
        ix = self.ix = {u: j for j, u in enumerate(ids)}
        self.origin = ix[root]
        self.nb = table(sorted(ix[v] for v in g[u]) for u in ids)
        self.options = table(sorted(ix[v] for v in opt if v in ix) for opt in options)
        if (
            len(options) > 13
            or self.options.size == 0
            or (self.options[:, 0] < 0).any()
        ):
            raise ValueError("No physical or affordable terminal choices")

    def solve(self, requests, price, old, **kwargs):
        phase, tolls, ratio = requests.amounts(len(self.options), **kwargs)
        rows = np.array([[rates[u] for u in self.ids] for rates in price], np.float64)
        occupied = np.array([u in old for u in self.ids], np.bool_)
        if rows.min() < 0:
            raise ValueError("Negative extension fee")
        value, derived = combine(
            self.nb, self.options, phase, rows, tolls, ratio, occupied
        )
        r = self.origin
        if value[r] > 1e22:
            return None
        g, pos = uncover(derived, self.ids, r)
        return float(value[r]), g, pos


def lay_out(g, pairs, targets, *, bias=0, initial=None):
    """Choose paths and attach remaining branches to any crew that passes them."""
    stems = {t: nx.shortest_path(g, u, v) for t, (u, v) in pairs.items()}
    claims = set().union(*stems.values())
    queue = deque(sorted(claims))
    parent = {}
    while queue:
        u = queue.popleft()
        for v in sorted(g[u]):
            if v in parent or v in claims:
                continue
            parent[v] = u
            queue.append(v)
    children = defaultdict(set)
    for u in set(targets) - claims:
        if u not in parent:
            raise ValueError("Uncovered target")
        while u in parent:
            v = parent[u]
            children[v].add(u)
            u = v

    def side(u):
        return [v for q in sorted(children[u]) for v in (q, *side(q), u)]

    cost = {t: len(s) + (initial or {}).get(t, 0) for t, s in stems.items()}
    deposits = {}
    for u in sorted(claims):
        loop = side(u)
        if not loop:
            continue
        selected = min(
            (t for t, s in stems.items() if u in s),
            key=lambda t: (cost[t], t != bias, t),
        )
        cost[selected] += len(loop)
        deposits[selected, u] = loop
    lines = {
        t: [v for u in road for v in (u, *deposits.get((t, u), ()))]
        for t, road in stems.items()
    }
    if not set(targets) <= set().union(*lines.values()):
        raise ValueError("Missing pre-discount duties")
    return lines
