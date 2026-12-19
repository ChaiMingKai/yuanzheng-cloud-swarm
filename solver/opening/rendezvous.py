"""Play transfer models from an unoccupied board, then keep live deadlines."""

from __future__ import annotations

from itertools import pairwise
from math import inf

from solver.core.named_moves import use_named_moves
from solver.macro.camp_windows import _camp_paths
from solver.macro.road_network import merchant_debt
from solver.opening.estuary import _home
from solver.opening.frontier_relay import frontier_relay
from solver.opening.handoff import joint
from solver.opening.junction import _execute
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _rank_wm_towers
from solver.opening.traffic import configurations
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def systems(m, parts, seed, log):
    if "cape" in parts:
        from solver.opening.headland import expeditions

        yield from expeditions(m, parts, seed, log)
        return
    if "schedule" in parts:
        from solver.opening.timetable import schedules

        yield from schedules(m, parts, seed, log)
        return
    home = set(m.bfs_dist(m.start_tile))
    setups = []
    for cfg in configurations(m, scout="scout" in parts, exits=1):
        gate, src, dst, road, carrier, back, scout = cfg
        land = m.portals[dst]
        d = m.bfs_dist(land)
        length = sum(m.bfs_dist(u)[v] for u, v in pairwise(road))
        score = (
            length
            + m.bfs_dist(src)[dst]
            + min(d.get(u, inf) for u in home & m.badge_set)
        )
        setups.append((score, cfg))
    if not setups:
        return
    tower = _rank_wm_towers(m)[0][0]
    for _, cfg in sorted(setups)[:1]:
        gate, src, dst, road, carrier, back, scout = cfg
        if road[-1] in m.G[carrier[-1]]:
            carrier = carrier[::-1]
        if "backward" in parts:
            carrier = carrier[::-1]
        if "shore" in parts:
            dst = None
        available = max(0, dict(m.wm_towers)[tower] - len(carrier) - 2)
        if "straight" in parts:
            available = 0
        seen = set()
        costs = [
            (0.0, 0.38),
            (0.06, 1.1),
            (0.10, 1.1),
            (0.13, 3.8),
            (0.04, 2.5),
            (0.09, 3.4),
            (0.02, 0.05),
            (0.07, 0.27),
        ]
        for i, (rush, late) in enumerate(costs):
            sol = joint(
                m,
                src,
                dst,
                road,
                carrier,
                back[1:],
                scout=scout,
                force_relay="relay" in parts,
                allowance=available,
                seed=seed + 17 * i,
                seconds=4.6,
                hurry=rush,
                after=late,
                slack=4 + (i % 3),
            )
            if not sol:
                continue
            path, info = sol
            key = tuple(tuple(p) for p in path.values())
            if key in seen:
                continue
            seen.add(key)
            info.update(gate=gate, cross=dst, rush=rush, post=late)
            log("island network", len(seen), info)
            yield gate, dst, tower, path, info


def bases(m, parts, seed, log):
    home = set(m.bfs_dist(m.start_tile))
    local = {}
    seen = set()
    for gate, cross, tower, paths, info in systems(m, parts, seed, log):
        if (gate, cross) not in local:
            options = local[gate, cross] = []
            cache = {}
            for path, delay in delayed_approaches(m, gate):
                if not set(path) & dict(m.swift_towers).keys():
                    continue
                start = frontier_relay(m, path[1:], defer_trade=True)
                if not start:
                    continue
                s, done = start
                s = use_named_moves(s)
                root = m.portals[cross] if cross else path[done]
                if root not in cache:
                    plans = list(
                        _home(m, home, root, tower, gate=None if cross else gate)
                    )
                    cache[root] = sorted(
                        plans, key=lambda r: (-len(set(r[0]) & set(m.camps)), len(r[0]))
                    )[:3]
                for main, side in cache[root]:
                    localpath = path if cross else path[: done + 1]
                    options.append((delay, s, localpath, main, side))
        for delay, blank, trunk, left, right in local[gate, cross]:
            wing = trunk + paths.get("main", []) + left
            launch = trunk + right + paths["isle"]
            for lead in (1, 2):
                key = (
                    tuple(wing),
                    tuple(launch),
                    tuple(paths["award"]),
                    tuple(paths["camp"]),
                    lead,
                )
                if key in seen:
                    continue
                seen.add(key)
                z = blank.clone()
                if not _execute(z, {1: wing, 2: launch}, m.s1_end + 1, lead):
                    continue
                if not z.execute_occ_portal_capture(1, tower, wait_days_if_needed=True):
                    continue
                first, *rest = paths["award"]
                if not z.scroll_and_resolve(1, first):
                    continue
                if not all(
                    u in z.s.occupied_tiles or z.move_and_resolve(1, u) for u in rest
                ):
                    continue
                if not z.eng.has_bagua(z.s) or z.s.day > m.s1_end + 1:
                    continue
                if z.team_wm_remaining(1) < 2:
                    continue
                plan = info | {
                    "first": lead,
                    "delay": delay,
                    "badge": z.s.day,
                    "prior": z.total_otm,
                    "wm": z.wm_gained,
                    "balance": z.s.food,
                    "opens": len(z.s.occupied_tiles),
                }
                yield z, paths, plan


def departures(m, parts, seed, log):
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    crew0 = {}
    seen = {}
    played = {}
    winners = {}
    best = -inf
    for z, paths, info in bases(m, parts, seed, log):
        # First compare passages that form the same frontier but end with
        # distinct food or action balances. Keep the stronger duplicate.
        ck = (
            frozenset(z.s.occupied_tiles),
            z.s.day,
            tuple(t.tile_id for t in z.s.teams),
            tuple(paths["camp"]),
            tuple(paths["exit"]),
            z.wm_gained,
        )
        price = z.s.food + sum(min(10, z.team_ap_avail(t)) for t in (0, 2)) * 4
        if seen.get(ck, -inf) >= price:
            continue
        seen[ck] = price
        origin = z.s.team(0).tile_id
        d = m.bfs_dist(origin)
        target = min(
            (v for v in m.camps if v in d and v not in z.s.occupied_tiles),
            key=d.get,
            default=None,
        )
        if target is None:
            continue
        key = origin, target, frozenset(v for v in z.s.occupied_tiles if v in d)
        if key not in crew0:
            crew0[key] = list(_camp_paths(z, 0, [target]))
        # In an inland start the camp at the fork may already be collected.
        local = crew0[key][:4]
        if "shore" in parts:
            local = [(), *local]
        orders = [v for v in paths["camp"] if v in m.camps]
        across = [tuple(paths["camp"])]
        if orders:
            across += list(_camp_paths(z, 2, orders, island=True))[:3]
        for left in local:
            for right in dict.fromkeys(across):
                for who in (0, 2):
                    b = z.clone()
                    if not _execute(b, {0: left, 2: right}, m.s1_end + 3, who):
                        continue
                    sig = (
                        frozenset(b.s.occupied_tiles),
                        b.s.day,
                        b.wm_gained,
                        tuple(t.tile_id for t in b.s.teams),
                        tuple(paths["exit"]),
                    )
                    if played.get(sig, -inf) >= b.s.food:
                        continue
                    played[sig] = b.s.food
                    trial = b.clone()
                    if not _execute(trial, {2: paths["exit"]}, m.s2_end, 2):
                        continue
                    if not trial.fixed_teleport(2, info["exit"]):
                        continue
                    stranded = set(m.merchants) - trial.s.occupied_tiles - set(d)
                    next_slots = set(m.camps) - trial.s.occupied_tiles
                    discount = len(next_slots) * (
                        m.eng.camp_food(trial.s.day) - m.eng.camp_food(m.s2_end)
                    )
                    batch = (trial.s.day - m.s1_end) * m.d.level_row(trial.s.level)[
                        "daily_food"
                    ] - trial.s.food
                    value = portfolio_estimate(trial, ledger) - m.marginal_ev_cutoff * (
                        discount
                        + merchant_debt(trial)
                        + 25 * len(stranded)
                        + 0.029 * max(0, batch)
                    )
                    desc = info | {
                        "owner": who,
                        "handover_day": b.s.day,
                        "before": b.total_otm,
                        "income": b.camp_food_gained,
                        "landing": trial.s.day,
                        "otm": trial.total_otm,
                        "cash_left": trial.s.food,
                        "estimate": round(value, 2),
                        "around": sorted(stranded),
                    }
                    k = (
                        tuple(sorted(next_slots)),
                        tuple(sorted(set(m.merchants) & b.s.occupied_tiles)),
                        b.s.team(2).tile_id,
                    )
                    if k not in winners or value > winners[k][0]:
                        b._badge_frontier = z
                        winners[k] = value, b, desc
                    if value > best:
                        best = value
                        log("landed", len(played), desc)
                    if b.s.day <= m.s1_end:
                        break
    log("transfers", len(seen), len(played), len(winners))
    for item in sorted(winners.values(), key=lambda row: -row[0]):
        legalize_opening(item[1])
        yield item


def solve(m, parts, seed, iterations, log):
    from solver.macro.mesh import search

    for i, (_, s, info) in enumerate(departures(m, parts, seed, log)):
        if i >= 3:
            break
        log("chosen transfer", i, info)
        for z, meta in search(
            s,
            seed + 71 * i,
            log,
            iterations=iterations,
            regions=True,
            dual="both" in parts,
            split="paired" in parts,
        ):
            yield z, meta | {"launch": info}
            return
