"""Match fresh island circuits and mainland schedules at the two common gates."""

from __future__ import annotations

from time import perf_counter

from solver.macro.road_network import merchant_debt
from solver.opening.island_circuits import Island
from solver.opening.island_columns import reduce
from solver.opening.time_network import Atlas, JointClock, births, frames, replay
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def splice(paths, limbs):
    """Connect path sections only at the same paid portal endpoints."""
    a = paths["land"]
    b = paths["ocean"]
    first, last = limbs["land"][0], limbs["land"][-1]
    if first not in a or last not in a or first not in b:
        return None
    i, j, k = a.index(first), a.index(last), b.index(first)
    if i >= j:
        return None
    if limbs["ocean"][0] != first or limbs["ocean"][-1] != limbs["camp"][0]:
        return None
    if (
        limbs["camp"][-1] != limbs["ferry"][0]
        or limbs["ferry"][-1] != paths["ferry"][-1]
    ):
        return None
    return (
        paths
        | limbs
        | {"land": a[:i] + limbs["land"] + a[j + 1 :], "ocean": b[:k] + limbs["ocean"]}
    )


def departures(m, parts, seed, log):
    home = set(m.bfs_dist(m.start_tile))
    away = set(m.G) - home
    pilots = []
    for (p, g, d), s in births(m):
        if d is None:
            continue
        through = min(m.bfs_dist(g)[u] for u in home & m.badge_set)
        pilots.append(((through, m.bfs_dist(p[0])[d]), s, g, d))
    if not pilots:
        return
    _, b, via, skipped = min(pilots, key=lambda v: v[0])
    atlas = Atlas(m)
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    t = perf_counter()
    fr = next(frames(b, atlas, home_rank=1, simple=True))
    entry = m.portals[via]
    far = fr.back[-1]
    base = min(set(m.portals) & home, key=m.bfs_dist(fr.main[1]).get)
    back = m.portals[base]
    surface = []
    for i in range(3):
        idx = seed + 523 * i
        main = JointClock(b, atlas, fr)
        if not main.build(
            idx, mode="shared", width=2 + i % 2, axis=1 if not i else -1, market=True
        ):
            continue
        main.add_shops(distance=1 + i % 2, local=False)
        main.price(
            idx + 57,
            rush=(0.013, 0.03, 0.007)[i],
            merchant=(0.55, 0.86, 0.96)[i],
            room=180,
            bulk=0.14,
        )
        paths, terms = main.fit(11, idx, linear=True)
        if paths and entry in paths["land"] and back in paths["land"]:
            surface.append(paths)
        log("mainland", i, len(surface), terms)
    if not surface:
        return
    seen = set()
    options = []
    for i in range(6):
        reverse = "inverse" in parts or ("switch" in parts and i % 2)
        spare = 3 if "free" in parts or "switch" in parts else 0
        bosses = fr.paid[::-1] if reverse else fr.paid
        key = seed + 37 * i
        plan = Island(
            m,
            entry,
            back,
            far,
            bosses,
            fr.back[1:-1],
            slack=1 + i % 4,
            radius=2 + i % 5,
            extra_charges=spare,
            markets=True,
            flip=reverse,
        )
        table = reduce(
            plan, key, count=106 + 34 * (i % 3), randomness=(0.95, 0.55, 1.05)[i % 3]
        )
        if not all(table.values()):
            log("no island columns", i, [k for k, n in table.items() if not n])
            continue
        plan.price(
            key + 137,
            speed=(0.004, 0.0, 0.01, 0.015, 0.002, 0.008)[i],
            rush=(0.015, 0.005, 0.022, 0.049, 0.011, 0.04)[i],
            market=(1.0, 0.7, 0.92, 0.83, 0.47, 0.97)[i],
            perturb=(0.02, 0.2, 0.13, 0.04, 0.21, 0.015)[i],
        )
        for attempt in range(3 if "budget" in parts else 1):
            balances = []
            sol = plan.solve(15, key + attempt * 19, log=log)
            if not sol:
                break
            limbs, stats = sol
            log("deck", i, table, stats)
            fails = {}
            for j, prefix in enumerate(surface):
                paths = splice(prefix, limbs)
                if not paths:
                    continue
                for lead, early, late in ((1, 2, 2), (2, 0, 0), (2, 2, 2), (1, 0, 0)):
                    trial, why = replay(b, paths, lead=lead, early=early, late=late)
                    if not trial:
                        fails[why] = fails.get(why, 0) + 1
                        continue
                    initial, z, returned = trial
                    daily = m.d.level_row(z.s.level)["daily_food"]
                    desired = m.eng.camp_food(m.s1_end)
                    balance = z.s.food + (m.s1_end - z.s.day) * daily - desired
                    pending = desired * len(fr.camp_order) - z.camp_food_gained
                    balances.append(balance + pending)
                    mark = (
                        frozenset(z.s.occupied_tiles),
                        z.s.food,
                        z.s.day,
                        tuple((a.action_times, a.tile_id) for a in z.s.teams),
                        frozenset(returned.s.occupied_tiles),
                        returned.total_otm,
                    )
                    if mark in seen:
                        continue
                    seen.add(mark)
                    day = returned.s.day
                    cap = [
                        z.team_ap_avail(q)
                        + (m.s2_end - z.s.day) * m.d.season["daily_action_recovery"]
                        for q in (0, 2)
                    ]
                    remote = sorted(
                        (set(m.merchants) & away) - returned.s.occupied_tiles
                    )
                    tax = sum(
                        m.pre_tax[u]
                        for u in initial.s.occupied_tiles - set(m.s0.occupied_tiles)
                        if u not in m.portals
                    )
                    overhead = (
                        merchant_debt(returned)
                        + 50.7 * len(remote)
                        + 50 * max(0, z.s.day - m.s1_end)
                    )
                    overhead += sum(
                        max(0, need - room) * 7.5 for need, room in zip((71, 62), cap)
                    )
                    score = (
                        portfolio_estimate(returned, ledger)
                        - overhead * m.marginal_ev_cutoff
                    )
                    desc = {
                        "batch": i,
                        "attempt": attempt,
                        "prefix": j,
                        "birth": skipped,
                        "shape": stats["lengths"],
                        "transfer": limbs["camp"][0],
                        "claim": initial.s.day,
                        "old": initial.total_otm,
                        "charges": z.team_wm_remaining(1),
                        "tax": tax,
                        "home": z.s.day,
                        "payout": z.camp_food_gained,
                        "cash": z.s.food,
                        "otm": z.total_otm,
                        "caps": cap,
                        "arrive": day,
                        "remote": remote,
                        "value": round(score, 3),
                        "last": returned.total_otm,
                    }
                    options.append((score, z, desc))
                    if z.s.day <= m.s1_end:
                        break
            log("paired", i, len(options), fails, round(perf_counter() - t, 2))
            if (
                "budget" not in parts
                or not balances
                or max(balances) >= 0
                or attempt >= 2
            ):
                break
            target = stats["cash"] + max(balances) + (0 if not attempt else -90)
            plan.retime(target, (0.18, 0.87)[attempt])
            log("retime", i, attempt, stats["cash"], max(balances), target)
    for score, z, desc in sorted(options, key=lambda r: -r[0]):
        legalize_opening(z)
        log("handover", desc)
        yield score, z, desc
