"""Spend the first scroll on a mainland merit trip, then fly for the badges."""

from __future__ import annotations

from solver.opening.confederate import _merit_order
from solver.opening.confederate_supply import _leg, _plans, early_supply
from solver.opening.junction import _execute


def _detour(m, arm, boss):
    """Find a spur ending at a scroll drop. A flight can replace its last leg."""
    dist = m.bfs_dist(boss)
    d, k = min((dist.get(v, len(m.G)), i) for i, v in enumerate(arm))
    if d > 9:
        return
    protect = (
        set(m.wm_super_targets)
        | set(m.portals)
        | set(arm)
        | dict(m.wm_towers + m.supply_towers).keys()
    )
    hard = {
        v: m.pre_tax[v] + max(0.0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff)
        for v in m.G
    }
    for award in (0.0, 1.3):
        costs = {v: hard[v] + award * (m.max_normal_wm - m.wm_bonus[v]) for v in m.G}
        road = _leg(m, arm[k], boss, protect, set(), costs)
        if road:
            yield k, road[1:]


def _collect(stage, tower, excursion, order):
    """Collect a drop with merit and spend its refund on a different island."""
    s = stage.clone()
    if not s.execute_occ_portal_capture(1, tower, wait_days_if_needed=True):
        return
    if not s.scroll_and_resolve(1, excursion[0]):
        return
    for v in excursion[1:]:
        if not s.move_and_resolve(1, v):
            return
    if not s.scroll_and_resolve(1, order[0]):
        return
    for v in order[1:]:
        if not s.execute_occ_portal_capture(1, v, wait_days_if_needed=True):
            return
    if s.eng.has_bagua(s.s) and s.team_has_wm(1):
        return s


def refund_openings(m, *, direct, supply, log):
    if not m.scroll_bosses or not m.badge_bosses or not m.s0.teleport_scrolls:
        return
    order = _merit_order(m, m.badge_bosses)
    tries = set()
    for blank, trunk, local, remote, launch in _plans(m, direct):
        tower = launch["tower"]
        room = dict(m.wm_towers)[tower] - len(order) - 1
        if room < 1:
            continue
        variants = sorted(early_supply(m, local))[:2] if supply else [(0, local, None)]
        for _, arm, station in variants:
            for boss in m.scroll_bosses:
                for k, steps in _detour(m, arm, boss):
                    for size in range(1, min(len(steps), room) + 1):
                        # Take the first part of the spur with the paving crew.
                        # Every subsequent fresh cell is a merit charge.
                        early = steps[:-size]
                        late = steps[-size:]
                        main = arm[:k + 1] + early + arm[k + 1:]
                        key = tuple(main), tuple(remote), tuple(late)
                        if key in tries:
                            continue
                        tries.add(key)
                        stage = blank.clone()
                        tasks = {1: trunk + main, 2: trunk + remote}
                        if not _execute(stage, tasks, m.s1_end + 1, 1):
                            continue
                        for chain in (order, order[::-1]):
                            s = _collect(stage, tower, late, chain)
                            if s is None or s.s.day > m.s1_end + 2:
                                continue
                            yield s, launch | dict(
                                bagua=s.s.day,
                                supply=station,
                                saved=s.supply_saved,
                                refund=boss,
                                flight=late,
                                exit=chain[0],
                                bonus=s.wm_gained,
                                charges=s.team_wm_remaining(1),
                            )
    log("refund tasks", len(tries))
