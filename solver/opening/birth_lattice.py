"""Day-one branching and optional island paving at the two purchase thresholds.

Enumerate shared approach prefixes by distance to a portal, progress, shops
and speed tower. Play each retained candidate before admitting it to the
paired route model. A carrier can finish paid portions of the island arms
without sending the pioneer all the way to each of their dead ends.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from heapq import nsmallest
from itertools import product
from time import perf_counter

from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.opening.steiner_milp import _day1_unlock_amounts
from solver.opening.time_network import Atlas, JointClock, frames, replay
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def trunks(m, gate, *, width=2, radius=2, stop_at=None):
    """DAG with a bounded number of sideways steps. Cap equivalent labels."""
    d = m.bfs_dist(gate)
    root = m.start_tile
    speed = set(dict(m.swift_towers))
    shops = set(m.merchants)
    banned = (
        set(m.portals)
        | set(m.wm_super_targets)
        | set(m.camps)
        | set(dict(m.supply_towers + m.wm_towers))
    ) - {gate}
    edge = d[root] if stop_at is None else min(d[root], stop_at)
    states = [(0.0, (root,), (), ())]
    for step in range(1, edge + 1):
        choices = defaultdict(list)
        for price, row, trades, boost in states:
            for u in sorted(m.G[row[-1]]):
                if u in row or u in banned or d[u] + step > d[root] + radius:
                    continue
                if u in speed:
                    boosted = (*boost, (step, u))
                else:
                    boosted = boost
                if u in shops:
                    found = (*trades, (step, u))
                else:
                    found = trades
                score = (
                    price
                    + m.pre_tax[u]
                    + max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
                )
                key = (u, found, boosted)
                choices[key].append((score, (*row, u), found, boosted))
        states = [
            item for group in choices.values() for item in nsmallest(width, group)
        ]
    for _, row, found, boost in states:
        yield row, found, boost


def unlock(m, trail, first_cap, second_cap):
    """Allow buying levels before the current team runs out of actions."""
    lo, hi = _day1_unlock_amounts(m)
    s = SimSession(m)
    i = 1
    positions = []
    for t, limit in enumerate((first_cap, second_cap)):
        while i < len(trail) and i <= limit:
            u = trail[i]
            if not s.move_and_resolve(t, u, wait_days_if_needed=False):
                break
            i += 1
        if i == len(trail):
            return
        target = trail[i]
        if not s.step_onto_frontier(t, target):
            return
        amount = (
            ((lo - s.s.exp + 99) // 100) * 100
            if t == 0
            else m.purchase_exp - s.purchased
        )
        if amount <= 0 or (t == 0 and not lo <= amount + s.s.exp < hi):
            return
        s.buy_level(t, amount)
        if not s.s.team(t + 1).unlocked:
            return
        positions.append(target)
    done = s.move_and_resolve(2, target, wait_days_if_needed=False)
    if not done and target not in m.merchants:
        return
    s.end_day()
    if not done and not s.move_and_resolve(2, target, wait_days_if_needed=False):
        return
    return use_named_moves(s), i, tuple(positions)


def stations(m, gate, *, radius=2, width=2):
    """Remove equivalent purchases, preserving different trade schedules."""
    retained = {}
    cap = m.d.season["daily_action_recovery"]
    far = 2 * cap + max(n for _, n in m.swift_towers) + 1
    for row, found, boost in trunks(
        m, gate, width=width, radius=radius, stop_at=far + 1
    ):
        if not boost or boost[0][0] > cap + 1:
            continue
        for first in (cap + max(n for _, n in m.swift_towers), cap + 3, cap - 1):
            timing = (found, boost, first)
            key = (row[first + 1], row[-2], timing)
            retained.setdefault(key, (row, first))
    table = {}
    d = m.bfs_dist(gate)
    for row, first in retained.values():
        result = unlock(m, row, first, len(row))
        if not result:
            continue
        s, i, pos = result
        old = s.s.occupied_tiles
        trades = tuple(sorted(set(m.merchants) & old))
        key = (
            pos,
            trades,
            tuple((s.team_ap_avail(n), s.team_wm_remaining(n)) for n in range(3)),
        )
        expense = sum(
            m.pre_tax[u] + max(0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
            for u in row[1 : i + 1]
        )
        charge = expense + d[pos[1]] * 51.0 + d[pos[0]] * 8
        if key not in table or table[key][0] > charge:
            table[key] = (
                charge,
                s,
                {
                    "birth": pos,
                    "initial": trades,
                    "first_limit": first,
                    "advance": i,
                    "gap": d[pos[1]],
                    "initial_ap": [s.team_ap_avail(j) for j in range(3)],
                },
            )
    yield from sorted(table.values(), key=lambda k: k[0])


def shorten(m, stop, depth):
    """Back up from a leaf along its only approach."""
    prior = set()
    for _ in range(depth):
        options = set(m.G[stop]) - prior - set(m.badge_bosses)
        if len(options) != 1:
            break
        prior.add(stop)
        stop = next(iter(options))
    return stop


def staged(m, fr, split):
    stops = list(fr.island)
    for boss, amount in zip(fr.paid[1:], split):
        point = next(iter(m.G[boss]))
        if amount and point in stops:
            stops[stops.index(point)] = shorten(m, point, amount)
    return replace(fr, island=tuple(stops))


def experiments(m, parts, seed, log):
    local = set(m.bfs_dist(m.start_tile))
    gates = [u for u, v in m.portals.items() if u in local and v not in local]
    closest = m.bfs_dist(m.start_tile)
    short = [g for g in gates if closest[g] <= min(closest[u] for u in gates) + 2]
    gate = min(short, key=lambda u: min(m.bfs_dist(u)[v] for v in local & m.badge_set))
    if "outer" in parts:
        gate = max(
            short, key=lambda u: min(m.bfs_dist(u)[v] for v in local & m.badge_set)
        )
    tic = perf_counter()
    opts = list(stations(m, gate, width=1, radius=1))
    pool = {}
    for price, b, info in opts:
        profile = (info["initial"], info["first_limit"])
        pool.setdefault(profile, (b, info))
    log(
        "birth lattice",
        gate,
        len(opts),
        len(pool),
        round(perf_counter() - tic, 2),
        [v[1] for v in pool.values()],
    )
    if not opts:
        return
    atlas = Atlas(m)
    markets = set(m.merchants) - local
    charged = "carrier" in parts
    cuts = sorted(
        ((a, b) for a, b in product(range(4), range(3)) if 0 < a + b <= 3),
        key=lambda k: (sum(k), k),
    )
    order = list(pool.values())
    for i in range(len(cuts) if charged else min(10, len(order) + 2)):
        if charged:
            s, conf = order[0]
            split = cuts[i]
        else:
            s, conf = order[(i + 1) % len(order)]
            split = (0, 0)
        idx = seed + i * 73
        f = next(frames(s, atlas, home_rank=1, simple=True))
        fr = staged(m, f, split)
        model = JointClock(s, atlas, fr)
        if not model.build(
            idx,
            mode="shared" if i % 3 else "open",
            width=2 + i % 2,
            axis=1 if i % 2 else -1,
            market=True,
        ):
            log("no lanes", i)
            continue
        model.add_shops(distance=1 + (i % 4 == 3), local=i % 3 != 1)
        model.price(
            idx + 7,
            rush=(0.02, 0.035, 0.006)[i % 3],
            bulk=0.12,
            room=120,
            merchant=0.8,
            bonus=sum(split),
        )
        paths, desc = model.fit(9, idx, linear=True)
        if not paths:
            log("no clock", i, split, conf["birth"], desc)
            continue
        for lead, early, late in ((1, 2, 2), (2, 0, 0), (1, 0, 0), (2, 2, 2)):
            played, why = replay(s, paths, lead=lead, early=early, late=late)
            if not played:
                if lead == 1 and early == 2:
                    log("rejected", i, why)
                continue
            source, z, end = played
            remaining = end.s.occupied_tiles
            dropped = markets - remaining
            reserve = z.team_wm_remaining(1)
            if charged and reserve >= len(fr.paid) + 2:
                continue
            data = dict(
                conf,
                gate=gate,
                split=split,
                phase=i,
                old=z.total_otm,
                active=reserve,
                day=source.s.day,
                claim=z.s.day,
                balances=[z.team_ap_avail(t) for t in (0, 2)],
                money=z.s.food,
                milestone=end.s.day,
                final=end.total_otm,
                miss=sorted(dropped),
                bonus=source.wm_gained,
                taxes=sum(
                    m.pre_tax[u]
                    for u in source.s.occupied_tiles - set(m.s0.occupied_tiles)
                    if u not in m.portals
                ),
            )
            yield z, end, data
            if z.s.day <= m.s1_end:
                break


def departures(m, parts, seed, log):
    from solver.macro.road_network import merchant_debt

    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    options = []
    for z, end, desc in experiments(m, parts, seed, log):
        price = (
            merchant_debt(end)
            + 51 * len(desc["miss"])
            + 10 * max(0, 11 - z.team_ap_avail(0))
        )
        price += 50 * max(0, z.s.day - m.s1_end)
        value = portfolio_estimate(end, ledger) - price * m.marginal_ev_cutoff
        info = desc | {"estimate": round(value, 2)}
        log("paired price", info)
        options.append((value, z, info))
    for value, z, info in sorted(options, key=lambda row: -row[0]):
        legalize_opening(z)
        log("landing", info)
        yield value, z, info
