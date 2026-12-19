"""Clear the badge bosses on approach. Reserve both merit towers until later.

Three crews are immediately available to collect camps. The island crew
can trade and stop there. Both mainland crews may approach their own tower
after the last camp, leaving the starting scroll for their joint harvest.
"""

from __future__ import annotations

from itertools import permutations

from solver.macro.backbone import Lanes, access, link_price
from solver.macro.final_camps import camp_first
from solver.macro.road_network import merchant_debt
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.macro.spatial_islands import disconnected_food
from solver.macro.spatial_plan_districts import pave_districts
from solver.opening.estuary import _plans
from solver.opening.junction import _execute
from solver.sweep.global_milp import (
    legalize_opening,
    macro_inventory,
    portfolio_estimate,
)


def early_bosses(m, paths):
    """Fold leaf fights into the first visit of each adjacent road."""
    route = {}
    claimed = set()
    for team, path in paths.items():
        # The land team stops as soon as its badges are collected.
        last = max((j for j, u in enumerate(path) if u in m.badge_set), default=-1)
        road = (
            path
            if any(m.mg.component_of[u] != m.start_comp for u in path[-1:])
            else path[: last + 1]
        )
        seq = []
        for j, v in enumerate(road):
            seq.append(v)
            if v in m.portals:
                continue
            for boss in sorted(m.badge_bosses):
                if boss not in claimed and v in m.G[boss]:
                    if j + 1 < len(road) and road[j + 1] in m.G[boss]:
                        continue
                    seq.append(boss)
                    claimed.add(boss)
        route[team] = seq
    if claimed == set(m.badge_bosses):
        return route


def openings(m, style, log):
    plans = sorted(_plans(m, style), key=lambda x: x[0])
    seen = set()
    for _, blank, paths, config in plans:
        jobs = early_bosses(m, paths)
        if not jobs:
            continue
        key = tuple(tuple(p) for p in jobs.values())
        if key in seen:
            continue
        seen.add(key)
        s = blank.clone()
        if _execute(s, jobs, m.s1_end + 1, 1) and s.eng.has_bagua(s.s):
            legalize_opening(s)
            log("reserve", len(seen), config["gate"], s.s.day, s.s.food, s.total_otm)
            yield s, config
        if len(seen) >= 28:
            return


def handoff(b):
    """Try both island directions and reserve an early mainland camp per crew."""
    m = b.mm
    leftover = set(m.camps) - b.s.occupied_tiles
    crews = [
        t.team_id for t in b.s.teams if m.mg.component_of[t.tile_id] == m.start_comp
    ]
    away = [t.team_id for t in b.s.teams if t.team_id not in crews]
    if len(crews) != 2 or len(away) != 1:
        return
    island = away[0]
    z = m.mg.component_of[b.s.team(island).tile_id]
    local = sorted(u for u in leftover if m.mg.component_of[u] == z)
    camps = sorted(u for u in leftover if m.mg.component_of[u] == m.start_comp)
    if len(local) > 3 or len(camps) < 2:
        return
    pair = min(
        permutations(camps, 2),
        key=lambda p: sum(m.bfs_dist(b.s.team(t).tile_id)[v] for t, v in zip(crews, p)),
    )
    for order in permutations(local):
        jobs = {t: [v] for t, v in zip(crews, pair)}
        jobs[island] = list(order)
        for rush in (7.0, 16.0):
            s = pave_districts(
                b,
                jobs,
                pace=1.2,
                priority=0.0,
                interior=0.1,
                toll=8.0,
                rush=rush,
                merchants=0.18,
                foreign=(1.0, 6.0, 0.7),
            )
            if s and s.s.day <= m.s1_end + 4:
                yield s, crews, island, {"first": jobs, "rush": rush}


def reserve(m, style, log):
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }

    def value(b):
        return portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * merchant_debt(b)

    starts = sorted(openings(m, style, log), key=lambda row: -value(row[0]))
    stages = []
    for b, cfg in starts[:6]:
        for s, crews, island, info in handoff(b):
            stages.append((value(s), s, crews, island, cfg | info))
    if not stages:
        return
    _, early, crews, island, config = max(stages, key=lambda row: row[0])
    log("handoff", early.s.day, early.camp_food_gained, early.total_otm, config)
    origin = early.s.team(island).tile_id
    zone = m.mg.component_of[origin]
    shops = sorted(
        v
        for v in set(m.merchants) - early.s.occupied_tiles
        if m.mg.component_of[v] == zone
    )

    def length(path):
        return sum(m.bfs_dist(a)[b] for a, b in zip((origin, *path), path))

    end = min(permutations(shops), key=length) if len(shops) <= 5 else ()
    pool = []
    footprints = set()
    for j, (jobs, meta) in enumerate(camp_first(early, keep=31, home_pair=crews)):
        jobs[island] = list(end)
        s = pave_districts(
            early,
            jobs,
            pace=1.0,
            toll=8.0,
            interior=0.12,
            priority=0.0,
            rush=7.0,
            mid_rush=(0.0, 4.0, 7.0)[j % 3],
            merchants=0.23,
            foreign=(0.6, 9.0, 1.0),
            reprice=Lanes(early, {}, 0.29 if j % 2 else 0.9, 0.0),
        )
        if not s or frozenset(s.s.occupied_tiles) in footprints:
            continue
        footprints.add(frozenset(s.s.occupied_tiles))
        pool.append(
            (value(s), s, {"approach": config, "district": meta, "orders": jobs})
        )
    ranked = []
    for _, s, details in sorted(pool, key=lambda row: -row[0])[:9]:
        if (
            not execute_live_coupled_wm_harvest(s, allow_l5_bridge=True)
            or not macro_inventory(s)["sweep_eligible"]
        ):
            continue
        fee = 0.6 * access(s) + 0.39 * disconnected_food(s) + 0.7 * link_price(s)
        price = portfolio_estimate(s, ledger) - m.marginal_ev_cutoff * fee
        ranked.append((price, s, details))
        log(
            "united",
            round(price, 2),
            s.s.day,
            s.total_otm,
            s.wm_gained,
            s.camp_food_gained,
        )
    for _, s, data in sorted(ranked, key=lambda row: -row[0]):
        yield s, data
