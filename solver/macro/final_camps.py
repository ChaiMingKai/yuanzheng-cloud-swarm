"""Two free camp endpoints followed by two independent reward tours.

Neither crew has to commit to the second merit tower when it starts taking
camps. Rank joint partitions at the next deadline and match the two open
ends to the reward tours only after the last camps have been assigned.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from solver.macro.logistics import _Macro
from solver.macro.spatial_plan_districts import _camp_labels, _metrics, _unpack


def _suffixes(stops, start, tower, cost, other=None):
    """Cheapest path by task subset, with an optional terminal at the tower."""
    best = {}
    states = {0: {start: (0.0, ())}}
    for mask in range(1 << len(stops)):
        for last, (value, path) in states.get(mask, {}).items():
            for finish in (False, True):
                end = tower if finish else other
                price = value + (cost[last][end] if end is not None else 0)
                seq = path + ((end,) if end is not None else ())
                k = (mask, finish)
                if k not in best or (price, seq) < best[k]:
                    best[k] = price, seq
            for i, v in enumerate(stops):
                bit = 1 << i
                if mask & bit:
                    continue
                opt = (value + cost[last][v], path + (v,))
                row = states.setdefault(mask | bit, {})
                if v not in row or opt < row[v]:
                    row[v] = opt
    return best


def _join(stops, a, b, *, stations=None, assigned=(0, 0)):
    """Return the best two-team partition for each possible tower owner."""
    full = (1 << len(stops)) - 1
    options = range(full + 1)
    if stations is not None:
        special = sum(1 << i for i, v in enumerate(stops) if v in stations)
        options = [
            mask
            for mask in options
            if (mask & special).bit_count() + assigned[0] == 1
            and ((full ^ mask) & special).bit_count() + assigned[1] == 1
        ]
        if not options:
            return
    for owner in (0, 1):
        best = min(
            (a[mask, owner == 0][0] + b[full ^ mask, owner == 1][0], mask)
            for mask in options
        )
        dist, mask = best
        yield dist, owner, a[mask, owner == 0][1], b[full ^ mask, owner == 1][1]


def camp_first(s, *, keep=36, on_way=True, split_supply=False, home_pair=None):
    """Generate a deadline tour and a new task split from its live endpoints."""
    m = s.mm
    old = s.s.occupied_tiles
    crews = [
        t.team_id for t in s.s.teams if t.unlocked and not s.team_has_wm(t.team_id)
    ]
    towers = sorted(dict(m.wm_towers).keys() - old)
    other = None
    if home_pair is not None:
        if (
            len(towers) != 2
            or len(set(home_pair)) != 2
            or not set(home_pair) <= set(crews)
        ):
            return
        crews = list(home_pair)
        other = towers.pop()
    camps = sorted(set(m.camps) - old)
    if len(crews) != 2 or len(towers) != 1 or not 1 <= len(camps) <= 13 or keep <= 0:
        return
    plan = _Macro(s, 20)
    starts = [plan.pos(t) for t in crews]
    todo = sorted(
        (plan.supply.keys() - old) | {v for v in plan.high if not plan.open(v)}
    )
    if len(todo) > 10:
        return
    tower = towers[0]
    n = len(camps)
    full = (1 << n) - 1
    calendar = [x for _, _, x, _ in m.camp_stages if s.s.day <= x < m.playable_days]
    gain = np.array(
        [m.eng.camp_food(x) - m.eng.camp_food(x + 1) for x in calendar], dtype=float
    )
    rate = m.d.season["daily_action_recovery"]
    caps = [
        np.array([s.team_ap_avail(t) + (d - s.s.day) * rate for d in calendar])
        for t in crews
    ]
    all_nodes = camps + [tower, *starts, *todo] + ([other] if other is not None else [])
    prices, _ = _metrics(plan, all_nodes, 1.5, 8.0, 0.32)
    # A high daily-action price favors a shortcut even if it costs walking food.
    pool = {}
    cache = {}
    for pace, toll in [(7.5, 7.0), (18.0, 5.5), (3.5, 8.0)]:
        cost, duration = _metrics(plan, all_nodes, pace, toll, 0.1)
        load = np.array([[cost[u][v] for v in all_nodes] for u in all_nodes])
        time = np.array([[duration[u][v] for v in all_nodes] for u in all_nodes])
        labels = [
            _camp_labels(load, time, n, n + 1 + i, caps[i], gain * 3.5, 0.07)
            for i in range(2)
        ]
        combined = labels[0][0][:, 0] + labels[1][0][::-1, 0]
        for mask in np.argsort(combined)[:32]:
            if combined[mask] >= 1e19:
                continue
            roads = [
                [starts[i], *_unpack(int(mask) ^ (i * full), 0, camps, labels[i])]
                for i in range(2)
            ]
            if min(map(len, roads)) < 2:
                continue
            for permit in (True, False) if on_way else (False,):
                trails = [p.copy() for p in roads]
                rest = list(todo)
                if permit:
                    # A gateway that is already next to a camp corridor needs
                    # no second visit in the return tour. Test both proposals.
                    for v in todo:
                        extra, i, j = min(
                            (cost[u][v] + cost[v][w] - cost[u][w], i, j)
                            for i, p in enumerate(trails)
                            for j, (u, w) in enumerate(pairwise(p), 1)
                        )
                        if extra <= 1.3 * pace:
                            trails[i].insert(j, v)
                            rest.remove(v)
                heads = []
                for path in trails:
                    key = (tuple(rest), path[-1])
                    if key not in cache:
                        cache[key] = _suffixes(rest, path[-1], tower, prices, other)
                    heads.append(cache[key])
                prefix_price = 0
                for i, trail in enumerate(trails):
                    t = 0
                    for u, v in pairwise(trail):
                        t += duration[u][v] + plan.supply.get(v, 0)
                        prefix_price += prices[u][v] + 0.6 * duration[u][v]
                        if v in camps:
                            prefix_price += sum(gain[t > caps[i]])
                stations = set(plan.supply) - old if split_supply else None
                assigned = [
                    len((set(path[1:]) & plan.supply.keys()) - old) for path in trails
                ]
                for suffix, sink, p, q in _join(
                    rest, *heads, stations=stations, assigned=assigned
                ):
                    score = prefix_price + 0.65 * suffix
                    jobs = {
                        t: a[1:] + list(b) for t, a, b in zip(crews, trails, (p, q))
                    }
                    k = tuple(tuple(jobs[t]) for t in crews)
                    if k in pool and score >= pool[k][0]:
                        continue
                    meta = {
                        "method": "two_open_tours",
                        "split_supply": split_supply,
                        "sink": crews[sink],
                        "last_camps": [a[-1] for a in trails],
                        "later": rest,
                        "price": round(float(score), 3),
                        "on_way": permit,
                    }
                    pool[k] = (score, jobs, meta)
    seen = set()
    deferred = []
    for price, jobs, meta in sorted(pool.values(), key=lambda row: row[0]):
        if not np.isfinite(price):
            continue
        key = meta["sink"], tuple(meta["last_camps"]), tuple(meta["later"])
        if key in seen:
            deferred.append((jobs, meta))
            continue
        yield jobs, meta
        seen.add(key)
        if len(seen) >= keep:
            return
    yield from deferred[: keep - len(seen)]
