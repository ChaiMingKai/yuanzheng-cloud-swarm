"""Choose between an inland fork and a second crossing on a common trunk.

Price the actual schedule after both crews have moved, including the first
camp deadline. A label contains only map-generated branches. All retained
states are constructed by playing the day-one unlocks in the current process.
"""

from __future__ import annotations

from itertools import pairwise, permutations
from math import inf

from solver.core.named_moves import use_named_moves
from solver.macro.deferred_rewards import retime
from solver.macro.road_network import merchant_debt
from solver.macro.spatial_islands import meet_first_deadline
from solver.macro.spatial_plan_districts import pave_districts
from solver.opening.frontier_relay import frontier_relay
from solver.opening.joint_next import walk_labels
from solver.opening.junction import _execute
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _rank_wm_towers
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def _home(m, home, start, tower, gate=None):
    """Solve the landward tour with and without a nearby camp, for each fork."""
    targets = (m.badge_set & home) | {tower}
    if gate:
        targets.add(gate)
    blocked = (m.portals.keys() & home) - {start, gate}
    scans = set()
    for delay, retrace in [(0.04, 1.0), (0.65, 0.85), (0.0, 2.6)]:
        goals = targets.copy()
        for stage in range(2):
            labels = walk_labels(
                m,
                home,
                goals,
                tower,
                block=blocked,
                split=gate,
                credit=0.33,
                budget=delay,
                backtrack=retrace,
            )
            solved = labels(start) if labels else None
            if not solved:
                break
            _, group = solved
            if gate is None:
                group = [(group, [])]
            for main, trunk in group:
                key = tuple(main), tuple(trunk)
                if key not in scans:
                    scans.add(key)
                    yield main, trunk
            if stage:
                break
            distance, extra = min(
                (
                    (min(m.bfs_dist(v)[u] for u in group[0][0]), v)
                    for v in set(m.camps) & home
                ),
                default=(inf, None),
            )
            if distance > 3 or extra in goals:
                break
            goals.add(extra)


def _away(m, remote, start, cross, scout):
    """Build trees with a variable toll for the common corridor and badge hops."""
    bosses = sorted(m.badge_bosses)
    if not 1 <= len(bosses) <= 4 or not set(bosses) <= remote:
        return
    needed = m.badge_set & remote
    if cross is not None:
        needed.add(cross)
    excluded = (m.portals.keys() & remote) - {start, cross}
    seen = set()
    for scale in (1.0, 3.75, 0.3):
        opts = []
        for seq in permutations(bosses):
            tip = seq[-1]
            links = list(pairwise(seq[:-1] if scout else seq))
            scan = walk_labels(
                m,
                remote,
                needed,
                tip,
                links,
                block=excluded,
                split=cross,
                backtrack=scale,
            )
            result = scan(start) if scan else None
            if result:
                opts.append((result[0], tip, links, result[1]))
        if not opts:
            continue
        for _, tip, links, base in sorted(opts)[:2]:
            pairs = base if cross else [(base, [])]
            occupied = set(pairs[0][0]) | set(pairs[0][1])
            optional = sorted(
                (set(m.merchants) & remote) - occupied,
                key=lambda v: (min(m.bfs_dist(v)[u] for u in occupied), v),
            )
            for extra in [(), *[(v,) for v in optional[:2]], tuple(optional[:2])]:
                scan = walk_labels(
                    m,
                    remote,
                    needed | set(extra),
                    tip,
                    links,
                    block=excluded,
                    split=cross,
                    credit=0.25,
                    backtrack=scale,
                )
                result = scan(start) if scan else None
                if not result:
                    continue
                for arm, onward in result[1] if cross else [(result[1], [])]:
                    if scout:
                        arm = arm + [tip]
                    key = tuple(arm), tuple(onward)
                    if key in seen:
                        continue
                    seen.add(key)
                    yield arm, onward


def _plans(m, style):
    """Rank all feasible branches by their joint cost on the occupied network."""
    home = set(m.comp_nodes[m.start_comp])
    near = sorted(
        (d, u)
        for u, d in m.bfs_dist(m.start_tile).items()
        if u in m.portals and m.portals[u] not in home
    )
    if not near or not m.wm_towers:
        return
    tower = _rank_wm_towers(m)[0][0]
    active = set(m.camps)
    rate = m.marginal_ev_cutoff
    fees = {
        v: m.pre_tax[v] + max(0, m.post_cost[v] - m.base_exp[v] / rate) for v in m.G
    }
    # Once the island is vacated, a separate trader detour can cost the
    # entire value of the stop. A mainland trader may be picked up later.
    for v in m.merchants:
        fees[v] -= 14 if v in home else 39
    for distance, gate in near:
        if distance > near[0][0] + 3:
            break
        origin = m.portals[gate]
        remote = set(m.comp_nodes[m.mg.component_of[origin]])
        if not m.badge_set <= home | remote:
            continue
        launches = []
        for road, delay in delayed_approaches(m, gate):
            if not set(road) & dict(m.swift_towers).keys():
                continue
            if style.startswith("full") and delay:
                continue
            state = frontier_relay(m, road[1:], defer_trade=True)
            if state:
                launches.append((state[1], road, delay, use_named_moves(state[0])))
        if not launches:
            continue
        other = sorted(
            (set(m.portals) & remote) - {origin}, key=lambda u: m.bfs_dist(origin)[u]
        )
        for cross in [None] if style.startswith("inland") else other[:2]:
            branches = list(_away(m, remote, origin, cross, style.endswith("scout")))
            if not branches:
                continue
            cache = {}
            for idx, road, delay, session in launches:
                entry = m.portals[cross] if cross else road[idx]
                if entry not in home:
                    continue
                if entry not in cache:
                    cache[entry] = list(
                        _home(m, home, entry, tower, None if cross else gate)
                    )
                for path, stem in cache[entry]:
                    for away, onward in branches:
                        if cross:
                            a, b = road + onward + path, road + away
                        else:
                            a, b = road[:idx] + path, road[:idx] + stem + away
                        union = set(a) | set(b)
                        past = session.s.occupied_tiles
                        overlap = len(a) + len(b) - len(union) - idx - 1
                        volume = sum(fees[u] for u in union)
                        d0 = max(len(set(a) - past), len(set(b) - past))
                        cost = (
                            volume + 10 * overlap + 5 * d0 - 150 * len(active & union)
                        )
                        data = {
                            "gate": gate,
                            "cross": cross,
                            "tower": tower,
                            "deferred": delay,
                            "common": len((set(a) & set(b)) - past),
                            "scout": style.endswith("scout"),
                        }
                        yield cost, session, {1: a, 2: b}, data


def choose_estuary(m, style, log):
    """Use actual food, action counts, camp drops and positions to break ties."""
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    pool = sorted(_plans(m, style), key=lambda r: r[0])
    log("branches", len(pool))
    records = []
    seen = set()
    for cost, blank, paths, info in pool:
        # Holding a spare merit charge beats a long walk only if the carrier
        # has an exposed boss within reach. Play the boss order before ranking.
        for first in (1, 2):
            s = blank.clone()
            if not _execute(s, paths, m.s1_end, first):
                continue
            if not _execute_phase_b_exact(
                m, s, [(1, info["tower"])], set(m.badge_bosses), allow_scroll=True
            ):
                continue
            if not s.eng.has_bagua(s.s) or s.s.day > m.s1_end:
                continue
            key = (
                frozenset(s.s.occupied_tiles),
                s.s.food,
                s.s.day,
                tuple((t.tile_id, t.action_times) for t in s.s.teams),
            )
            if key in seen:
                continue
            seen.add(key)
            legalize_opening(s)
            v = portfolio_estimate(s, ledger) - m.marginal_ev_cutoff * merchant_debt(s)
            records.append((v, s, info | {"first": first, "cost": round(cost, 3)}))
        if len(seen) >= 40:
            break
    results = []
    for v, s, info in sorted(records, key=lambda r: -r[0])[:10]:
        plans = list(retime(s, keep=21))
        if not plans:
            continue
        pair = meet_first_deadline(s, plans[0][0])
        if not pair and style.startswith("inland"):
            from solver.macro.spatial_islands import _first_camps

            jobs = _first_camps(s, plans[0][0])
            stage = pave_districts(
                s, jobs, pace=1.0, priority=0.0, rush=6.0, foreign=(1.0, 6.0, 0.8)
            )
            if stage:
                pair = (
                    stage,
                    {
                        "first": jobs,
                        "day": stage.s.day,
                        "camps": stage.camp_food_gained,
                    },
                )
        if not pair:
            continue
        early = pair[0]
        price = portfolio_estimate(
            early, ledger
        ) - m.marginal_ev_cutoff * merchant_debt(early)
        log(
            "fork",
            info,
            s.s.day,
            s.total_otm,
            early.s.day,
            early.total_otm,
            early.s.food,
            round(price, 2),
        )
        results.append((price, s, info, plans, pair))
    if results:
        return max(results, key=lambda r: r[0])[1:]
