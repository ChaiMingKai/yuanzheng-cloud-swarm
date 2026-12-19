"""Claim island bosses without spending a mainland flight on them.

After the discount, let all three teams compete for camps. Give one of the
two mainland runners the first merit tower once its first trip is done.
"""

from __future__ import annotations

from solver.macro.spatial_plan_districts import pave_districts
from solver.opening.confederate_supply import _plans
from solver.opening.junction import _execute


def _claim_on_entry(m, remote):
    """Insert each held boss at its first reachable anchor on the path."""
    goals = set(m.badge_bosses)
    route = []
    for v in remote:
        route.append(v)
        for boss in sorted(set(m.G[v]) & goals):
            route.extend((boss, v))
            goals.remove(boss)
    if not goals:
        return route


def _flights(stage, camps):
    """Fly the resting team to a camp approach on the occupied frontier."""
    m = stage.mm
    covered = stage.s.occupied_tiles
    front = set().union(*(set(m.G[v]) for v in covered)) - covered
    front -= set(m.wm_super_targets) | set(m.portals) | dict(m.wm_towers + m.supply_towers).keys()
    for camp in camps:
        distance = m.bfs_dist(camp)
        cost, target = min(
            (
                distance[u] * m.eng._bagua_move_occ
                + max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff),
                u,
            )
            for u in front if u in distance
        )
        if cost > 14 * m.eng._bagua_move_occ:
            continue
        s = stage.clone()
        if s.scroll_and_resolve(0, target):
            yield s, target, camp


def _first(stage, *, fly, tower):
    m = stage.mm
    home = m.mg.component_of
    camps = set(m.camps) - stage.s.occupied_tiles
    remote = [v for v in camps if home[v] == home[stage.s.team(2).tile_id]]
    remote.sort(key=m.bfs_dist(stage.s.team(2).tile_id).get)
    local = camps - set(remote)
    contact = stage.s.team(1).tile_id
    near = sorted(local, key=m.bfs_dist(contact, True).get)
    seats = [v for v in local if v != near[0]]
    if fly:
        exits = _flights(stage, seats)
    else:
        first = min(seats, key=m.bfs_dist(stage.s.team(0).tile_id, True).get)
        exits = [(stage, None, first)]
    for start, landing, first in exits:
        if start.s.day > m.s1_end:
            continue
        for jobs in (
            {0: [first], 1: [tower], 2: remote},
            {0: [first], 1: [near[0], tower], 2: remote},
        ):
            b = pave_districts(
                start, jobs, pace=1.0, toll=8.0, interior=0.0, priority=0.0,
                rush=7.0, mid_rush=5.0, merchants=0.14, foreign=(1.0, 7.0, 0.84),
            )
            if not b or b.s.day > m.s1_end + 2:
                continue
            if not b.execute_occ_portal_capture(1, tower, wait_days_if_needed=True):
                continue
            yield b, dict(landing=landing, orders=jobs)


def release_openings(m, *, direct, fly, log):
    seen = set()
    for blank, trunk, local, remote, launch in _plans(m, direct):
        tower = launch["tower"]
        # Travel only to the last local badge. The tower approach and its
        # nearby camps can be reached at the reduced food price afterwards.
        last = max((i for i, v in enumerate(local) if v in m.badge_set), default=-1)
        if last < 0:
            continue
        target = local[last]
        if m.bfs_dist(target).get(tower, 99) > 8:
            continue
        away = _claim_on_entry(m, remote)
        if not away:
            continue
        roads = {1: trunk + local[: last + 1], 2: trunk + away}
        for first in (1, 2):
            stage = blank.clone()
            if not _execute(stage, roads, m.s1_end, first):
                continue
            if not stage.eng.has_bagua(stage.s):
                continue
            key = (
                frozenset(stage.s.occupied_tiles), stage.s.food,
                tuple(t.action_times for t in stage.s.teams),
            )
            if key in seen:
                continue
            seen.add(key)
            log("independent", stage.s.day, stage.total_otm, stage.s.food, launch)
            choices = list(_first(stage, fly=fly, tower=tower))
            log("flight options", len(choices))
            for s, meta in choices:
                yield s, launch | dict(
                    extra=sorted(set(m.camps) & s.s.occupied_tiles),
                    bagua=stage.s.day,
                    flight=meta,
                    departure=first,
                )
