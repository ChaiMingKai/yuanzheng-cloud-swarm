"""Move a supply stop into a live badge walk and price the remaining camps."""

from __future__ import annotations

from heapq import heappop, heappush

from solver.macro.spatial_plan import BranchGraph
from solver.opening.confederate import _launches, _merit_order, _propose, split_tree
from solver.opening.junction import _execute
from solver.opening.planner import _execute_phase_b_exact
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def _plans(m, direct):
    """Enumerate from the entry portal, retaining trips with a mainland leg."""
    bosses = set(m.badge_bosses)
    if not 2 <= len(bosses) <= 4 or len(m.badge_set) > 8:
        return
    order = _merit_order(m, bosses)
    for gate, (path, blank, launch) in _launches(m, direct=direct):
        origin = m.portals[gate]
        distance = m.bfs_dist(origin, True)
        if not bosses <= distance.keys():
            continue
        tip = max(bosses, key=distance.get)
        for tower, _ in m.wm_towers:
            if distance.get(tower, len(m.G)) > distance[tip] + 20:
                continue
            ends = [tower, tip]
            plan = _propose(BranchGraph(m, tower), gate, ends, order, 0.02)
            if not plan:
                continue
            tree, anchors, _ = plan
            free = set(tree) - set(path)
            if len(free) > (m.s1_end + 1) * 2 * m.d.season["daily_action_recovery"]:
                continue
            camps = sorted(
                (min(m.bfs_dist(c).get(v, len(m.G)) for v in tree), c)
                for c in m.camps if c not in tree
            )
            plans = [((), tree, anchors)]
            if camps and camps[0][0] <= 2:
                extra = (camps[0][1],)
                offer = _propose(BranchGraph(m, tower, extra=extra), gate, ends, order, 0.025)
                if offer:
                    plans.insert(0, (extra, *offer[:2]))
            for extra, graph, heads in plans:
                for local, remote in split_tree(graph, origin, heads):
                    limit = m.s1_end * m.d.season["daily_action_recovery"] + 2
                    if max(len(set(local)), len(set(remote))) > limit:
                        continue
                    yield blank, path, local, remote, launch | dict(
                        gate=gate, extra=extra, tower=tower, tip=tip,
                    )


def _leg(m, src, dst, forbidden, old, weight):
    """Bridge two anchors while permitting use of already conquered cells."""
    q = [(0.0, src)]
    seen = {src: 0.0}
    parent = {}
    while q:
        cost, u = heappop(q)
        if cost != seen[u]:
            continue
        if u == dst:
            path = [u]
            while u != src:
                u = parent[u]
                path.append(u)
            return path[::-1]
        for v in m.G[u]:
            if v in forbidden and v != dst:
                continue
            trial = cost + (m.eng._move_occupied if v in old else weight[v])
            if trial < seen.get(v, float("inf")):
                seen[v] = trial
                parent[v] = u
                heappush(q, (trial, v))


def early_supply(m, local):
    """Replace a local stretch with an excursion through the supply tower.

    The approach and exit are priced separately. The exit may go back along
    the approach or enter fresh terrain, preserving all earlier landmarks.
    """
    seen = set()
    banned = set(m.portals) | set(m.wm_super_targets) | dict(m.wm_towers + m.supply_towers).keys()
    mandatory = m.badge_set | set(m.camps) | set(m.merchants)
    base = {
        v: m.pre_tax[v] + max(0.0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff)
        for v in m.G
    }
    for station, charges in m.supply_towers:
        dist = m.bfs_dist(station)
        near = [(i, u) for i, u in enumerate(local) if dist.get(u, 99) <= 5]
        for i, a in near:
            old = set(local[: i + 1])
            left = _leg(m, a, station, banned, old, base)
            if not left:
                continue
            used = old.union(left)
            for j, b in near:
                if not i <= j <= i + 9:
                    continue
                if set(local[i:j]) & set(m.portals):
                    continue
                right = _leg(m, station, b, banned, used, base)
                if not right:
                    continue
                path = local[:i] + left + right[1:] + local[j + 1:]
                if tuple(path) in seen or (set(local) & mandatory) - set(path):
                    continue
                seen.add(tuple(path))
                fresh = [v for v in dict.fromkeys(path[i + len(left):]) if v not in used]
                saved = sum(m.supply_save[v] for v in fresh[:charges])
                penalty = sum(base[v] for v in set(path)) + (
                    len(path) - len(set(path))
                ) * m.eng._move_occupied
                yield penalty - saved, path, station


def supply_openings(m, *, direct, log):
    attempts = set()
    for blank, trunk, local, remote, launch in _plans(m, direct):
        plans = sorted(early_supply(m, local))
        log("supply proposals", launch, len(plans))
        for _, arm, station in plans[:6]:
            key = (tuple(arm), tuple(remote))
            if key in attempts:
                continue
            attempts.add(key)
            stage = blank.clone()
            tasks = {1: trunk + arm, 2: trunk + remote}
            if not _execute(stage, tasks, m.s1_end + 1, 1):
                continue
            tower = launch["tower"]
            if not _execute_phase_b_exact(
                m, stage, [(1, tower)], set(m.badge_bosses), allow_scroll=True
            ):
                continue
            if not m.eng.has_bagua(stage.s) or stage.team_has_supply(1):
                continue
            if stage.s.day > m.s1_end + 1 or not stage.team_has_wm(1):
                continue
            yield stage, launch | dict(
                bagua=stage.s.day, supply=station, saved=stage.supply_saved
            )


def complete(m, candidates, log, *, width=2):
    """Rebuild camp tours after the opening, including the first food deadline."""
    from solver.macro.backbone import Lanes, access, link_price
    from solver.macro.deferred_rewards import retime
    from solver.macro.final_camps import camp_first
    from solver.macro.road_network import merchant_debt, merit_roads
    from solver.macro.sector import execute_live_coupled_wm_harvest
    from solver.macro.spatial_islands import (
        disconnected_food, island_allocations, meet_first_deadline,
    )
    from solver.macro.spatial_plan_districts import districts, pave_districts

    cycles = {m.eng.calendar.cycle_of(i) for i in range(1, m.playable_days + 1)}
    ledger = dict(weekly_exp=m.eng.weekly_plan.total * len(cycles))
    def score(s):
        return portfolio_estimate(s, ledger) - m.marginal_ev_cutoff * merchant_debt(s)

    best = {}
    for s, info in candidates:
        value = score(s)
        key = (
            info["tower"],
            tuple(info["extra"]),
            tuple(t.tile_id for t in s.s.teams),
            s.team_wm_remaining(1),
        )
        if key not in best or value > best[key][0]:
            log("opening", round(value, 2), s.s.food, s.total_otm, info)
            best[key] = value, s, info
    staged = []
    for _, s, info in sorted(best.values(), key=lambda r: -r[0])[:6]:
        entry = next(retime(s), None)
        early = entry and meet_first_deadline(s, entry[0])
        if early:
            s, first = early
            info = info | {"first": first}
        # Normalize the pending camps to second-tier income to avoid rating
        # a proposal higher solely because it has not yet taken any camps.
        drop = s.eng.camp_food(s.s.day) - s.eng.camp_food(m.s1_end + 1)
        pending = len(set(m.camps) - s.s.occupied_tiles)
        rank = score(s) - drop * pending * m.marginal_ev_cutoff
        staged.append((rank, s, info))
        log("stage", round(rank, 2), s.s.day, s.camp_food_gained, info)
    pool = []
    seen = set()
    for _, s, info in sorted(staged, key=lambda r: -r[0])[:width]:
        options = list(camp_first(s, keep=18)) + list(districts(s, keep=7))
        roads = merit_roads(s)
        for i, (jobs, detail) in enumerate(options):
            if i % 2:
                extra = next(island_allocations(s, jobs), None)
                if extra:
                    jobs, _ = extra
            b = pave_districts(
                s, jobs, pace=1.0, toll=8.0, interior=0.08, priority=0.0, rush=8.0,
                mid_rush=6.0 if i % 3 else 0.0, merchants=0.14, foreign=(1.0, 7.0, 0.84),
                reprice=Lanes(s, roads, 0.3, 0.55),
            )
            if not b:
                continue
            key = frozenset(b.s.occupied_tiles), b.total_otm, b.camp_food_gained
            if key in seen:
                continue
            seen.add(key)
            value = score(b) - 0.6 * m.marginal_ev_cutoff * disconnected_food(b)
            pool.append((value, b, dict(approach=info, orders=jobs, district=detail)))
        log("districts", len(pool))
    finals = []
    for _, b, info in sorted(pool, key=lambda r: -r[0])[:10]:
        if not execute_live_coupled_wm_harvest(b, allow_l5_bridge=True):
            continue
        if not macro_inventory(b)["sweep_eligible"]:
            continue
        fee = 0.58 * access(b) + 0.39 * disconnected_food(b) + 0.68 * link_price(b)
        value = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * fee
        log("final", round(value, 2), b.s.day, b.wm_gained, b.total_otm, b.camp_food_gained)
        finals.append((value, b, info))
    for _, b, info in sorted(finals, key=lambda r: -r[0]):
        yield b, info


def macros(m, style, log):
    if style.startswith("release"):
        from solver.opening.confederate_release import release_openings

        candidates = release_openings(
            m, direct=style.endswith("direct"), fly="fly" in style, log=log
        )
    elif style.startswith("fork"):
        from solver.opening.confederate_fork import fork_openings

        candidates = fork_openings(
            m, direct=style.endswith("direct"), double="both" in style, log=log
        )
    elif style.startswith("refund"):
        from solver.opening.confederate_refund import refund_openings

        candidates = refund_openings(
            m, direct=style.endswith("direct"), supply="supply" in style, log=log
        )
    else:
        candidates = supply_openings(m, direct=style.endswith("direct"), log=log)
    yield from complete(m, candidates, log)
