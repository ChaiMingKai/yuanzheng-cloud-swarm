"""Allow both merit crews to walk between several distinct major prizes.

There are three excursions. One starts at the unused tower. The other two
consume the refunds. The island crew needs a scroll before it can join, but
can then collect an entire cluster. Either crew can use the last refund.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise, permutations
from math import inf
from typing import NamedTuple

from solver.macro.atlas4_paths import Corridors


class Duties(NamedTuple):
    moves: int
    first: tuple
    second: tuple
    final: int
    bridge_a: int
    bridge_b: int
    transfer: bool


def enumerate_duties(root, points, refunds, caps, dist, *, transfer=False, margin=5):
    """Keep flight orders that actually refill both scrolls before using them."""
    if len(points) > 8 or len(refunds) != 2:
        return
    refund = set(refunds)
    ranked = []
    for p in permutations(sorted(points)):
        if p[-1] in refund:
            continue
        # At least two locations on the second trip distinguish these
        # structures from a single walking chain and two isolated flights.
        for cut in range(1, len(p) - 2):
            a = (root, *p[:cut])
            if not refund.intersection(a):
                continue
            b = p[cut:-1]
            x = caps[0] - cut - int(transfer)
            y = caps[1] - len(b) - int(not transfer)
            if x < 0 or y < 0:
                continue
            legs = sum(dist[u][v] - 1 for u, v in pairwise(a))
            more = sum(dist[u][v] - 1 for u, v in pairwise(b))
            moves = max(0, legs - x) + max(0, more - y)
            ranked.append(Duties(moves, a, b, p[-1], x, y, transfer))
    if not ranked:
        return
    floor = min(ranked).moves
    for item in sorted(ranked):
        if item.moves > floor + margin:
            break
        yield item


class TwoCarriers(Corridors):
    """Layered shortest paths with independent charge accounts and a common map."""

    def __init__(self, s, *, transfer=False):
        super().__init__(s)
        m = s.mm
        awards = set(self.keys) - {self.root}
        refunds = awards & set(m.scroll_bosses)
        dist = {v: m.bfs_dist(v) for v in self.keys}
        self.duties = list(
            enumerate_duties(
                self.root,
                awards,
                refunds,
                (self.charges, s.team_wm_remaining(self.active)),
                dist,
                transfer=transfer,
                margin=9,
            )
        )
        if not self.duties:
            raise ValueError("Not enough available charges for multiple reward chains")
        old_cap = self.cap
        self.cap = max(max(r.bridge_a, r.bridge_b) for r in self.duties)
        # The exit arcs are compiled by the base class after its last
        # challenge layer. Both their indices and the lookup must move.
        self.exit_col += self.n * (self.cap - old_cap)
        self.exit_id = {v: self.n * (self.cap + 1) + i for i, v in enumerate(self.keys)}
        self.destinations = defaultdict(set)
        for r in self.duties:
            for p in (r.first, r.second):
                for a, b in pairwise(p):
                    self.destinations[a].add(b)
        self.sources = sorted(self.destinations)
        self.source_id = {v: i for i, v in enumerate(self.sources)}

    def offers(self, s, *, penalty=inf, keep=5, split=False):
        old = s.s.occupied_tiles
        segments = self._paths(old, penalty)
        m = s.mm
        possible = []
        cache = {}

        def paths(p, cap):
            key = (p, cap)
            if key in cache:
                return cache[key]
            states = {0: (0.0, (), (), ())}
            for a, b in pairwise(p):
                nxt = {}
                for count, (price, seq, missing, walks) in states.items():
                    for used, d, fresh, need, road in segments[a, b]:
                        k = used + count
                        if k > cap or price + d >= nxt.get(k, (inf,))[0]:
                            continue
                        if set(seq).intersection(fresh + need) or set(
                            missing
                        ).intersection(fresh):
                            continue
                        nxt[k] = (
                            price + d,
                            seq + fresh + (b,),
                            missing + need,
                            walks + (road,),
                        )
                states = nxt
                if not states:
                    break
            cache[key] = states.get(cap)
            return states.get(cap)

        for d in self.duties:
            if old.isdisjoint(m.G[d.second[0]]) or old.isdisjoint(m.G[d.final]):
                continue
            left = paths(d.first, d.bridge_a)
            if not left:
                continue
            right = paths(d.second, d.bridge_b)
            if not right:
                continue
            if set(left[1]).intersection(right[1] + right[2]) or set(
                left[2]
            ).intersection(right[1]):
                continue
            possible.append((left[0] + right[0], d, left, right))
        yield from sorted(possible)[:keep]

    def execute(self, source, offer):
        price, d, left, right = offer
        if left[2] or right[2]:
            return
        z = source.clone()
        m = z.mm
        ready = [
            t.team_id
            for t in z.s.teams
            if t.tile_id in m.G[self.root] and not z.team_has_wm(t.team_id)
        ]
        if not ready:
            return
        a = ready[0]
        b = self.active

        def take(t, v):
            return (
                v not in z.s.occupied_tiles
                and z.team_has_wm(t)
                and z.move_and_resolve(t, v)
            )

        if not z.move_and_resolve(a, self.root):
            return
        if not all(take(a, v) for v in left[1]):
            return
        if not z.scroll_and_resolve(b, d.second[0]):
            return
        if not all(take(b, v) for v in right[1]):
            return
        actor = a if d.transfer else b
        if not z.team_has_wm(actor) or not z.scroll_and_resolve(actor, d.final):
            return
        if z.team_has_wm(a) or z.team_has_wm(b):
            return
        return z, {
            "station": a,
            "airborne": b,
            "last": actor,
            "first": d.first,
            "second": d.second,
            "final": d.final,
            "charges": [d.bridge_a, d.bridge_b],
            "claims": [left[1], right[1]],
            "walks": [left[3], right[3]],
            "price": round(price, 3),
            "otm": z.total_otm - source.total_otm,
        }
