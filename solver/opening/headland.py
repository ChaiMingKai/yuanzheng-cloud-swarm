"""Approach the fringe from its far end by reversing the last island trip.

Choose the gate near the most remote peninsula shops, independently of the
gate closest to the next reward. The island expedition can visit a camp
before handing over the badge bosses, giving the return a different root.
"""

from __future__ import annotations

from itertools import pairwise
from math import inf

from solver.opening.handoff import joint
from solver.opening.steiner_milp import _rank_wm_towers
from solver.opening.timetable import insertions
from solver.opening.traffic import configurations


def distance(m, row):
    return sum(m.bfs_dist(v).get(u, inf) for v, u in pairwise(row))


def outer_config(m, scout):
    home = set(m.bfs_dist(m.start_tile))
    configs = list(configurations(m, scout=scout, exits=8))
    if not configs:
        return

    def price(cfg):
        _, entry, cross, road, _, back, _ = cfg
        d = m.bfs_dist(m.portals[cross])
        return (
            distance(m, road)
            + m.bfs_dist(entry)[cross]
            + min(d[u] for u in home & m.badge_set),
            m.bfs_dist(road[-1]).get(back[-1], inf),
        )

    return min(configs, key=price)


def expeditions(m, parts, seed, log):
    scout = "scout" in parts
    cfg = outer_config(m, scout)
    if cfg is None:
        return
    gate, origin, cross, road, carrier, back, tip = cfg
    if road[-1] in m.G[carrier[-1]]:
        carrier = carrier[::-1]
    tower = _rank_wm_towers(m)[0][0]
    end = back[-1]
    radius = m.bfs_dist(end)
    camps = tuple(sorted(back[1:-1], key=lambda v: -radius[v]))
    shops = set(m.merchants) & set(radius)
    charge = max(0, dict(m.wm_towers)[tower] - len(carrier) - 2)
    log("outer gate", gate, origin, cross, road, carrier, back, camps)
    seen = set()
    for k in (1, 2, 0):
        if k > len(camps):
            continue
        for rank, (span, route) in enumerate(
            sorted(insertions(m, road, camps[:k]))[:2]
        ):
            if rank and k == 0:
                continue
            later = (*camps[k:], end)
            for index, (rush, after, access, allow) in enumerate(
                [
                    (0.075, 1.1, True, charge),
                    (0.18, 2.6, False, 0),
                    (0.012, 0.7, False, charge),
                ]
            ):
                if rank and index:
                    break
                res = joint(
                    m,
                    origin,
                    cross,
                    route,
                    carrier,
                    later,
                    scout=tip,
                    allowance=allow,
                    seed=seed + rank * 61 + index * 91 + 37 * k,
                    slack=5 + index,
                    seconds=5.1,
                    hurry=rush,
                    after=after,
                    late_access=shops if access else (),
                )
                if not res:
                    continue
                walks, desc = res
                if not walks.get("camp"):
                    walks["camp"] = [walks["isle"][-1]]
                key = tuple(tuple(row) for row in walks.values())
                if key in seen:
                    continue
                seen.add(key)
                desc.update(gate=gate, cross=cross, early=camps[:k], span=span)
                log("reverse transfer", len(seen), desc)
                yield gate, cross, tower, walks, desc
