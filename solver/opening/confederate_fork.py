"""Split before the first portal. One runner takes both mainland supply towers."""

from __future__ import annotations

from solver.opening.confederate import _merit_order
from solver.opening.confederate_supply import _leg, _plans, early_supply
from solver.opening.junction import _execute
from solver.opening.planner import _execute_phase_b_exact


def _stations(m, src, station, dst, fixed):
    """Short approaches to a supply tower with a charged exit corridor.

    Travel across existing roads is allowed at the front of an approach.
    Once the tower is captured, expansion through high-level cells both
    draws the buff and opens access to later harvests.
    """
    dist = m.bfs_dist(station)
    if src not in dist or dst not in dist:
        return
    if dist[src] + dist[dst] > m.bfs_dist(src)[dst] + 18:
        return
    protected = (
        set(m.portals) | set(m.wm_super_targets)
        | dict(m.wm_towers + m.supply_towers).keys()
    )
    costs = {
        v: m.pre_tax[v] + max(0.0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff)
        for v in m.G
    }
    entered = _leg(m, src, station, protected, fixed, costs)
    if not entered:
        return
    charges = dict(m.supply_towers)[station]
    top = max(m.supply_save.values())
    old = fixed.union(entered)
    seen = set()
    for strength in (0.0, 0.7, 1.8):
        adjusted = {
            v: cost + strength * (top - m.supply_save[v])
            if dist.get(v, 99) <= charges else cost
            for v, cost in costs.items()
        }
        left = _leg(m, station, dst, protected, old, adjusted)
        if not left or tuple(left) in seen:
            continue
        seen.add(tuple(left))
        yield entered + left[1:]


def _forks(m, blank, trunk, arm, station, marker, *, camps):
    """Try each branch point after the second unlock and before crossing."""
    start = trunk.index(blank.s.team(2).tile_id)
    j = arm.index(marker)
    blocked = set(m.badges) & set(arm[:j])
    if blocked:
        return
    nearby = sorted(
        (m.bfs_dist(c).get(marker, len(m.G)), c)
        for c in m.camps if c != marker
    )
    target = [marker]
    if camps and nearby and nearby[0][0] <= 5:
        target.append(nearby[0][1])
    seen = set()
    for split in range(start, len(trunk) - 1):
        for dst in target:
            for approach in _stations(m, trunk[split], station, dst, set(trunk[:split + 1])):
                road = trunk[:split] + approach
                if marker != dst:
                    banned = set(m.wm_super_targets) | dict(m.wm_towers + m.supply_towers).keys()
                    section = _leg(m, dst, marker, banned, set(road), m.pre_tax)
                    if not section:
                        continue
                    road += section[1:]
                road += arm[j + 1:]
                if tuple(road) in seen:
                    continue
                seen.add(tuple(road))
                yield road, trunk[split], dst


def fork_openings(m, *, direct, double, log):
    """Dispatch the gate crew independently from the supply approach."""
    local_badges = m.badge_set & m.bfs_dist(m.start_tile).keys()
    held = set(m.badge_bosses)
    order = _merit_order(m, held)
    tried = set()
    for blank, trunk, local, remote, launch in _plans(m, direct):
        if not local_badges.issubset(local):
            continue
        marker = next(v for v in local if v in local_badges)
        tower = launch["tower"]
        options = sorted(early_supply(m, local))[:2] if double else [(0, local, None)]
        for _, arm, second in options:
            for first, _ in m.supply_towers:
                if first == second:
                    continue
                labels = []
                for road, split, waypoint in _forks(
                    m, blank, trunk, arm, first, marker, camps=bool(launch["extra"])
                ):
                    tasks = {1: road, 2: trunk + remote}
                    key = tuple(road), tuple(remote)
                    if key in tried:
                        continue
                    tried.add(key)
                    length = len(set(road))
                    if length > m.s1_end * m.d.season["daily_action_recovery"] + 18:
                        continue
                    # Estimate the extra cost paid before the discount on
                    # mainland expansion, and the cost of reusing old cells.
                    fresh = set(road) - set(trunk)
                    price = sum(
                        m.pre_tax[v] + max(0.0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff)
                        for v in fresh
                    )
                    price += (len(road) - len(fresh)) * m.eng._move_occupied
                    price -= 42 * len(fresh & set(m.camps))
                    labels.append((price, split, waypoint, tasks))
                for _, split, waypoint, tasks in sorted(labels, key=lambda r: r[0])[:9]:
                    stage = blank.clone()
                    if not _execute(stage, tasks, m.s1_end + 2, 2):
                        continue
                    if stage.team_has_supply(1):
                        continue
                    for end in (order[0], order[-1]):
                        s = stage.clone()
                        if not _execute_phase_b_exact(
                            m, s, [(1, tower)], held, allow_scroll=True, end_boss=end
                        ):
                            continue
                        if not s.eng.has_bagua(s.s) or s.s.day > m.s1_end + 2:
                            continue
                        active = sorted(s.s.occupied_tiles & dict(m.supply_towers).keys())
                        if len(active) < int(double) + 1:
                            continue
                        yield s, launch | dict(
                            split=split, waypoint=waypoint, stations=active,
                            saved=s.supply_saved, end=end, bagua=s.s.day,
                            extra=sorted(s.s.occupied_tiles & set(m.camps)),
                        )
    log("distinct forks", len(tried))
