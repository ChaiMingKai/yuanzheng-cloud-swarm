"""Choose island camps on the outward or return trip before fixing the schedule.

All networks are generated from the current topology and badge locations.
Crossing to the mainland, a handover before the last boss, both camp visits
and sailing back share one food account. Camp and merchant access can change
which side of the deadline is worth the longer trip.
"""

from __future__ import annotations

from itertools import combinations, pairwise, permutations
from math import inf

from solver.opening.handoff import joint
from solver.opening.steiner_milp import _rank_wm_towers
from solver.opening.traffic import configurations


def insertions(m, road, camps):
    """Interleave camp goals with a discovery path, preserving its endpoints."""
    middle = len(road) + len(camps) - 2
    for positions in combinations(range(middle), len(camps)):
        for order in permutations(sorted(camps)):
            added = dict(zip(positions, order))
            other = iter(road[1:-1])
            spliced = (
                road[0],
                *(added[i] if i in added else next(other) for i in range(middle)),
                road[-1],
            )
            cost = sum(m.bfs_dist(u).get(v, inf) for u, v in pairwise(spliced))
            if cost < inf:
                yield cost, spliced


def schedules(m, parts, seed, log):
    scout = "scout" in parts
    mainland = set(m.bfs_dist(m.start_tile))

    def separation(cfg):
        _, start, crossing, road = cfg[:4]
        d = m.bfs_dist(m.portals[crossing])
        return (
            sum(m.bfs_dist(u)[v] for u, v in pairwise(road))
            + m.bfs_dist(start)[crossing]
            + min(d.get(u, inf) for u in mainland & m.badge_set)
        )

    cfg = min(configurations(m, scout=scout, exits=1), key=separation, default=None)
    if not cfg:
        return
    gate, start, crossing, road, carrier, back, ordinary = cfg
    tower = _rank_wm_towers(m)[0][0]
    camps = tuple(back[1:-1])
    if not 1 <= len(camps) <= 3:
        return
    if road[-1] in m.G[carrier[-1]]:
        carrier = carrier[::-1]
    charge = max(0, dict(m.wm_towers)[tower] - len(carrier) - 2)
    ground = set(m.bfs_dist(start))
    traders = ground & set(m.merchants)
    plans = []
    for n in range(len(camps) + 1):
        for before in combinations(camps, n):
            if not before and "front" in parts:
                continue
            if before and "stream" in parts:
                continue
            after = tuple(u for u in camps if u not in before) + (back[-1],)
            options = sorted(insertions(m, road, before))
            if not options:
                continue
            for span, network in options[:2]:
                if span > options[0][0] + 4:
                    break
                plans.append((span, network, before, after))
    seen = set()
    for k, (span, network, before, after) in enumerate(sorted(plans)):
        log("island schedule", span, network, before, after)
        for j, (hurry, later, slack, allow) in enumerate(
            [
                (0.012, 0.25, 5, charge),
                (0.08, 1.7, 5, 0),
                (0.16, 4.1, 4, charge),
                (0.02, 0.0, 6, 0),
            ]
        ):
            sol = joint(
                m,
                start,
                crossing,
                network,
                carrier,
                after,
                scout=ordinary,
                allowance=allow,
                hurry=hurry,
                after=later,
                seed=seed + 19 * k + 47 * j,
                seconds=3.0,
                slack=slack,
                late_access=traders if j % 2 else (),
            )
            if sol is None:
                continue
            path, info = sol
            if not path.get("camp"):
                path["camp"] = [path["isle"][-1]]
            signature = tuple(tuple(row) for row in path.values())
            if signature in seen:
                continue
            seen.add(signature)
            info.update(
                early_camps=before,
                gate=gate,
                cross=crossing,
                camp_span=span,
                post=later,
                rush=hurry,
            )
            log("schedule solved", len(seen), before, info)
            yield gate, crossing, tower, path, info
