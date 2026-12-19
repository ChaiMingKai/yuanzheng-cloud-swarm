"""Joint merit corridors with one carrier awaiting a pair of flights.

Prices are in food equivalents. The graph represents ordinary steps only.
The other crew can wait at a remote boss until the first refund is available.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise, permutations
from math import inf

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from solver.macro.sector import _best_local_drain_chain


class Corridors:
    """All simple orders with one reserved refund and a second airborne goal.

    Enumerate orders from the unactivated station. Between each pair of
    consecutive rewards there can be both paid walking and fresh challenges.
    Keep one shortest path per number of challenges on each leg. The budget
    is shared across legs. It is legal to approach a reward by challenging
    its last neighbour directly, even when it initially has no paved gate.
    """

    def __init__(self, s, *, margin=10):
        m = self.m = s.mm
        old = s.s.occupied_tiles
        self.roles = [
            t.team_id for t in s.s.teams if t.unlocked and s.team_has_wm(t.team_id)
        ]
        towers = dict(m.wm_towers).keys() - old
        rewards = set(m.wm_super_targets) - old
        refunds = set(m.scroll_bosses) & rewards
        if (
            len(self.roles) != 1
            or len(towers) != 1
            or not 4 <= len(rewards) <= 8
            or len(refunds) != 2
        ):
            raise ValueError(
                "The passage needs one active carrier and two refund bosses"
            )
        (self.root,) = towers
        (self.active,) = self.roles
        self.charges = dict(m.wm_towers)[self.root]
        self.cap = self.charges - len(rewards) + 2
        if not 0 <= self.cap <= 10 or s.team_wm_remaining(self.active) < 2:
            raise ValueError("Insufficient charges or too many bridge slots")
        self.keys = sorted(rewards | towers)
        d = {u: m.bfs_dist(u) for u in self.keys}
        plans = []
        for refund in sorted(refunds):
            for far in sorted(rewards - refunds):
                for order in permutations(sorted(rewards - {refund, far})):
                    chain = (self.root, *order)
                    length = sum(d[u].get(v, inf) - 1 for u, v in pairwise(chain))
                    if length < inf:
                        plans.append((length, chain, refund, far))
        if not plans:
            raise ValueError("No connected walking chain")
        best = min(plans)[0]
        self.tours = [p for p in sorted(plans) if p[0] <= best + margin]
        self.sources = sorted({v for _, chain, _, _ in self.tours for v in chain[:-1]})
        self.destinations = defaultdict(set)
        for _, chain, _, _ in self.tours:
            for a, b in pairwise(chain):
                self.destinations[a].add(b)
        self.rate = m.marginal_ev_cutoff
        self.ban = set(m.wm_super_targets) | set(dict(m.wm_towers + m.supply_towers))
        self.ban |= set(m.camps)
        self.land = sorted(m.comp_nodes[m.mg.component_of[self.root]])
        self.n = n = len(self.land)
        self.ix = {v: i for i, v in enumerate(self.land)}
        self.source_id = {v: i for i, v in enumerate(self.sources)}
        self.walk = m.eng._bagua_move_occ
        self.drain = {
            v
            for v in self.land
            if m.d.tiles[v].type in (201, 203)
            and m.wm_bonus[v] > 0
            and m.ev_ratio[v] >= self.rate - 1e-8
        }
        self.fee = np.array(
            [
                (max(0, m.max_normal_wm - m.wm_bonus[v]) / self.rate + 0.02)
                if v in self.drain
                else inf
                for v in self.land
            ]
        )
        self.placeable = np.array([m.d.tiles[v].type in (201, 203) for v in self.land])
        self.exit_id = {v: n * (self.cap + 1) + i for i, v in enumerate(self.keys)}
        # Sources are one-way entry nodes and destinations are one-way sinks.
        # This prevents crossing another uncollected prize en route.
        step = []
        end = []
        for v in self.land:
            for u in m.G[v]:
                if v not in self.keys:
                    step.append((self.ix[u], self.ix[v]))
                if u in self.keys:
                    end.append((self.ix[v], self.exit_id[u]))
        self.row, self.col = map(np.asarray, zip(*step))
        self.exit_row, self.exit_col = map(np.asarray, zip(*end))

    def _metric(self, old, penalty):
        n = self.n
        owned = np.fromiter((u in old for u in self.land), bool, count=n)
        free = np.where(owned, inf, self.fee)
        walk = np.where(
            owned, self.walk, np.where(self.placeable, self.walk + penalty, inf)
        )
        r, c, w = [], [], []

        def add(row, col, price):
            usable = np.isfinite(price)
            r.append(row[usable])
            c.append(col[usable])
            w.append(price[usable])

        for i in range(self.cap + 1):
            add(self.row + n * i, self.col + n * i, walk[self.col])
            # A separate sink for each count, sharing no outgoing transitions.
            offset = i * len(self.keys)
            add(
                self.exit_row + n * i,
                self.exit_col + offset,
                np.full(len(self.exit_row), 0.001),
            )
            if i < self.cap:
                add(self.row + n * i, self.col + n * (i + 1), free[self.col])
        size = (self.cap + 1) * (n + len(self.keys))
        graph = coo_matrix(
            (np.concatenate(w), (np.concatenate(r), np.concatenate(c))),
            shape=(size, size),
        ).tocsr()
        return dijkstra(
            graph, indices=[self.ix[u] for u in self.sources], return_predecessors=True
        )

    def _paths(self, old, penalty):
        dist, prev = self._metric(old, penalty)
        segments = {}
        for v, dest in self.destinations.items():
            i = self.source_id[v]
            for u in dest:
                options = segments[v, u] = []
                for used in range(self.cap + 1):
                    col = self.exit_id[u] + used * len(self.keys)
                    value = float(dist[i, col])
                    if not np.isfinite(value):
                        continue
                    p = []
                    j = int(prev[i, col])
                    while j >= 0 and j != self.ix[v]:
                        parent = int(prev[i, j])
                        node = self.land[j % self.n]
                        p.append((node, j // self.n > parent // self.n))
                        j = parent
                    if j != self.ix[v] or len({a for a, _ in p}) < len(p):
                        continue
                    fresh = tuple(a for a, take in reversed(p) if take)
                    missing = tuple(
                        a for a, take in reversed(p) if not take and a not in old
                    )
                    full = tuple(a for a, _ in reversed(p))
                    options.append((used, value, fresh, missing, full))
        return segments

    def offers(self, s, *, penalty=inf, keep=5, split=False):
        m = s.mm
        old = s.s.occupied_tiles
        segments = self._paths(old, penalty)
        pool = []
        for _, chain, refund, far in self.tours:
            if any(old.isdisjoint(m.G[v]) for v in (refund, far)):
                continue
            states = {0: (0.0, (), (), ())}
            for a, b in pairwise(chain):
                next_states = {}
                for count, (price, acts, needs, walks) in states.items():
                    for k, c, fresh, missing, path in segments[a, b]:
                        n = count + k
                        if n > self.cap or price + c >= next_states.get(n, (inf,))[0]:
                            continue
                        if set(acts).intersection(fresh + missing) or set(
                            needs
                        ).intersection(fresh):
                            continue
                        next_states[n] = (
                            price + c,
                            acts + fresh + (b,),
                            needs + missing,
                            walks + (path,),
                        )
                states = next_states
                if not states:
                    break
            for used, (price, acts, missing, walks) in states.items():
                if used != self.cap - int(split):
                    continue
                pool.append((price, chain, refund, far, acts, missing, walks))
        yield from sorted(pool)[:keep]

    def execute(self, source, offer):
        """Check the geometric proposal using only legal session actions."""
        price, chain, refund, far, acts, missing, walks = offer
        if missing:
            return
        s = source.clone()
        m = s.mm
        free = [t for t in s.s.teams if t.unlocked and not s.team_has_wm(t.team_id)]
        ready = [t for t in free if t.tile_id in m.G[self.root]]
        if not ready:
            return
        t = ready[0].team_id
        bank = self.active
        if not s.move_and_resolve(t, self.root):
            return
        for v in acts:
            if v in s.s.occupied_tiles or not s.move_and_resolve(t, v):
                return
        # One leftover charge lets the walking carrier spend the second
        # scroll. The other crew then starts sweeping near the refund boss.
        left = s.team_wm_remaining(t)
        if left not in (0, 1) or not s.scroll_and_resolve(bank, refund):
            return
        end = t if left else bank
        spare = s.team_wm_remaining(bank) - int(end == bank)
        middle = []
        if spare:
            for level in (6, 5, 4):
                middle = _best_local_drain_chain(
                    m,
                    s.s.occupied_tiles,
                    refund,
                    spare,
                    min_level=level,
                    avoid=self.ban,
                )
                if middle:
                    break
            if not middle:
                return
            for v in middle:
                if not s.move_and_resolve(bank, v):
                    return
        if (
            not s.scroll_and_resolve(end, far)
            or s.team_wm_remaining(bank)
            or s.team_wm_remaining(t)
        ):
            return
        return s, {
            "sequence": chain,
            "walks": walks,
            "claims": acts,
            "flights": [refund, far],
            "middle": middle,
            "carrier": t,
            "airborne": bank,
            "second_flight": end,
            "price": round(price, 3),
            "otm": s.total_otm - source.total_otm,
        }
