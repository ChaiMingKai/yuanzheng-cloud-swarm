"""Assign the near and far shores after choosing the first day frontiers.

The waiting crew may start on another side of the map, so its closest camp
is not compulsory. The island runner can leave via any gate. Shortlisting
includes the cost of all camps after both crews have reached their new areas.
"""

from __future__ import annotations

from itertools import permutations, product

from solver.macro.camp_windows import _camp_paths
from solver.macro.road_network import merchant_debt
from solver.opening.estuary import _plans
from solver.opening.junction import _execute
from solver.opening.planner import _execute_phase_b_exact
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def first_branches(m, *, inland, scout, log, gap=False):
    """Play independent mainland approaches or a shared portal crossing.

    When a flight can expose the final island cul-de-sac, shorten the other
    crew's itinerary. The carrier must spend actual charges paving the gap.
    """
    style = ("inland" if inland else "cross") + ("-scout" if scout else "")
    choices = sorted(_plans(m, style), key=lambda row: row[0])
    log("coast branches", len(choices), style)
    seen = set()
    leaders = {}
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(day) for day in range(1, m.playable_days + 1)})
    }
    for _, blank, jobs, data in choices:
        route = jobs[2]
        if (tuple(jobs[1]), tuple(route)) in seen:
            continue
        seen.add((tuple(jobs[1]), tuple(route)))
        if len(seen) > (18 if gap else 50):
            break
        tower = data["tower"]
        bosses = set(m.badge_bosses)
        last = next((u for u in sorted(bosses) if route[-1] in m.G[u]), None)
        moves = (
            range(1, min(5, dict(m.wm_towers)[tower] - len(bosses) - 1) + 1)
            if gap
            else (0,)
        )
        for skip in moves:
            if skip and not last:
                continue
            removed = route[-skip:] if skip else []
            cropped = route[:-skip] if skip else route
            if any(
                v in m.badge_set or v in m.portals or v in m.merchants for v in removed
            ):
                continue
            if set(removed) & (set(cropped) | set(jobs[1])):
                continue
            for first in (1, 2):
                s = blank.clone()
                if not _execute(s, {1: jobs[1], 2: cropped}, m.s1_end + 1, first):
                    continue
                if removed:
                    if not s.execute_occ_portal_capture(
                        1, tower, wait_days_if_needed=True
                    ):
                        continue
                    if not s.scroll_and_resolve(1, removed[0]):
                        continue
                    if not all(s.move_and_resolve(1, v) for v in [*removed[1:], last]):
                        continue
                if not _execute_phase_b_exact(
                    m, s, [(1, tower)], bosses, allow_scroll=True
                ):
                    continue
                if not s.eng.has_bagua(s.s) or s.s.day > m.s1_end + 1:
                    continue
                sig = (
                    s.s.team(0).tile_id,
                    s.s.team(2).tile_id,
                    tuple(sorted(set(m.camps) & s.s.occupied_tiles)),
                    tuple(sorted(set(m.merchants) - s.s.occupied_tiles)),
                    skip,
                )
                value = portfolio_estimate(s, ledger)
                clock = 0.8 * (s.team_ap_avail(2) + s.team_ap_avail(0))
                price = value + clock
                if sig not in leaders or price > leaders[sig][0]:
                    leaders[sig] = (
                        price,
                        s,
                        data
                        | {
                            "first": first,
                            "gap": skip,
                            "badge": s.s.day,
                            "approach": s.total_otm,
                        },
                    )
    top = sorted(leaders.values(), key=lambda row: -row[0])
    log("reached", len(seen), len(top), [round(z[0], 1) for z in top[:6]])
    for _, s, info in top:
        legalize_opening(s)
        yield s, info


def itinerary(s, team, *, home=False, far=False):
    """Try a nearby mainland camp or an alternative reached from a different gate."""
    m = s.mm
    origin = s.s.team(team).tile_id
    dist = m.bfs_dist(origin)
    targets = sorted(
        (dist[v], v) for v in set(m.camps) - s.s.occupied_tiles if v in dist
    )
    if not targets:
        return
    if home:
        options = [(v,) for d, v in targets]
        if far:
            options = options[1:2]
        else:
            options = options[:1]
    else:
        options = list(permutations([v for d, v in targets[:2]]))
    for order in options:
        choices = sorted(
            _camp_paths(s, team, order, island=not home), key=lambda p: (len(p), p)
        )
        seen = set()
        for lane in choices:
            k = (len(lane), tuple(v for v in lane if v in m.merchants))
            if k in seen:
                continue
            seen.add(k)
            yield lane, order
            if len(seen) >= 7:
                break


def first_camps(m, branches, *, far, log):
    """Avoid overvaluing residual camps when two outcomes straddle a deadline."""
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(day) for day in range(1, m.playable_days + 1)})
    }
    pool = {}
    done = set()
    best = -1e9
    for j, (s, info) in enumerate(branches):
        if j >= 8:
            break
        a = list(itinerary(s, 0, home=True, far=far))
        b = list(itinerary(s, 2))
        if not a or not b:
            continue
        for (p, u), (q, v) in product(a, b):
            code = (frozenset(s.s.occupied_tiles), s.s.food, s.s.day, s.total_otm, p, q)
            if code in done:
                continue
            done.add(code)
            for t in (0, 2):
                z = s.clone()
                if not _execute(z, {0: p, 2: q}, m.s1_end + (7 if far else 4), t):
                    continue
                pending = set(m.camps) - z.s.occupied_tiles
                if len(pending) > 13:
                    continue
                # Estimate remaining camps at the next rather than the
                # current tier. Compare difference in cash and earned EXP.
                price = portfolio_estimate(z, ledger)
                price -= (
                    m.marginal_ev_cutoff
                    * len(pending)
                    * (z.eng.camp_food(z.s.day) - z.eng.camp_food(m.s2_end))
                )
                late = max(0, z.s.day - m.s1_end)
                price -= m.marginal_ev_cutoff * (max(0, late * 1600 - z.s.food) * 0.047)
                price -= m.marginal_ev_cutoff * merchant_debt(z)
                key = (u, v, tuple(sorted(pending)), z.camp_food_gained, z.s.day)
                about = info | {
                    "shore": u,
                    "foreign": v,
                    "lead": t,
                    "day": z.s.day,
                    "food": z.s.food,
                    "camp": z.camp_food_gained,
                    "otm": z.total_otm,
                    "price": round(price, 3),
                }
                if key not in pool or price > pool[key][0]:
                    pool[key] = price, z, about
                    if price > best:
                        log("shore improvement", j, len(done), round(price, 2), about)
                        best = price
                if z.s.day <= m.s1_end:
                    break
    log("coast reached", len(done), len(pool))
    yield from sorted(pool.values(), key=lambda row: -row[0])


def coast(m, parts, log, seed, iterations):
    """Recompute both the island gate and the task allocation on live terrain."""
    from solver.macro.mesh import search

    branches = first_branches(
        m, inland="land" in parts, scout="scout" in parts, gap="gap" in parts, log=log
    )
    options = first_camps(m, branches, far="other" in parts, log=log)
    leader = next(options, None)
    if leader is None:
        return
    _, s, info = leader
    log("coast base", info)
    for r, meta in search(
        s, seed, log, iterations=iterations, split="paired" in parts, regions=True
    ):
        yield r, meta | {"approach": info}
