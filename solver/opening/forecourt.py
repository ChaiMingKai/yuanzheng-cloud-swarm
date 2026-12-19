"""Coordinate both walks through the starting district with the island path.

Start at movable unlock positions. A crew heads for the award tower while
another waits for the discount and runs to the next camp. Build the two
paths simultaneously. An inland fork and a crossing through the other
component compete with different first-capture costs and common streets.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise, permutations
from random import Random

from solver.core.named_moves import use_named_moves
from solver.macro.co_design import directions, linked
from solver.opening.frontier_relay import frontier_relay
from solver.opening.handoff import read_path
from solver.opening.junction import _execute
from solver.opening.rendezvous import systems
from solver.opening.rush_relay import delayed_approaches
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


def shape(m, entrance, second, tower, *, two=True, away=False):
    """Order of the badge walk, including a camp that was on neither list."""
    home = set(m.bfs_dist(entrance))
    first = home & m.badge_set
    camps = set(m.camps) & home
    if len(first) > 6 or not camps:
        return
    parked = min(camps, key=m.bfs_dist(second).get)
    best = []
    for subset in sorted(camps - {parked}) if two else (None,):
        targets = sorted(first | ({subset} if subset else set()))
        if len(targets) > 7:
            continue
        for p in permutations(targets):
            span = sum(m.bfs_dist(a)[b] for a, b in pairwise((entrance, *p, tower)))
            best.append((span, p))
    if not best:
        return
    _, p = min(best)
    if away:
        left = camps - set(p) - {parked}
        return (*p, tower), (parked, min(left, key=m.bfs_dist(parked).get))
    return (*p, tower), (parked,)


def pavement(
    m,
    s,
    entrance,
    first,
    second,
    trunk,
    *,
    slack,
    secondary,
    pressure,
    shop_charge,
    axis,
    seed,
):
    from ortools.sat.python import cp_model as cp

    root = s.s.team(0).tile_id
    old = (set(trunk) | set(s.s.occupied_tiles)) - {root}
    starts = (entrance, root)
    home = set(m.bfs_dist(entrance))
    anchors = set(first) | set(second)
    unavailable = (
        set(m.portals)
        | set(m.wm_super_targets)
        | set(m.camps)
        | dict(m.supply_towers + m.wm_towers).keys()
    ) - old
    region = (home - unavailable) | anchors | set(starts)
    rng = Random(seed)
    cpmodel = cp.CpModel()
    walks = []
    uses = defaultdict(lambda: [[], []])
    for team, order in enumerate([first, second]):
        labels = []
        for j, (a, b) in enumerate(pairwise((starts[team], *order))):
            graph = m.G.subgraph(region - anchors | {a, b})
            result = directions(
                cpmodel,
                graph,
                {a: 1},
                {b: 1},
                extra=secondary if team else slack,
                axis=axis * ((-1) ** j),
            )
            if not result:
                return
            edges, visits = result
            labels.append((a, b, edges))
            for u, v in visits.items():
                uses[u][team].append(v)
        walks.append(labels)
    old.add(root)
    charge = []
    gross = []
    after = []
    for u in sorted(uses):
        early, post = uses[u]
        before = linked(cpmodel, early) if u not in old else 0
        both = linked(cpmodel, early + post) if u not in old else 0
        after.append(both - before)
        walk = m.eng._move_occupied * (sum(early) - before) + m.eng._bagua_move_occ * (
            sum(post) - both + before
        )
        loss = m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff
        if u in m.camps:
            loss = 0
        elif u in m.merchants:
            loss *= shop_charge
        else:
            loss = max(0, loss)
        gross.append(m.post_cost[u] * both + m.pre_tax[u] * before + walk)
        charge.append(
            100 * m.pre_tax[u] * before
            + 100 * walk
            + round(100 * (loss + rng.uniform(-0.07, 0.07))) * both
        )
    cpmodel.minimize(sum(charge) + round(pressure * 100) * sum(gross))
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = 2.5
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.linearization_level = 2
    answer = solver.solve(cpmodel)
    if answer not in (cp.FEASIBLE, cp.OPTIMAL):
        return
    paths = []
    for i, route in enumerate(walks):
        paths.append([starts[i]])
        for a, b, edges in route:
            paths[-1] += read_path(solver, edges, a, b)[1:]
    return paths, {
        "spend": solver.value(sum(gross)),
        "toll": round(solver.value(sum(charge)) / 100, 2),
        "after": solver.value(sum(after)),
        "main": first,
        "early": second,
        "status": solver.status_name(answer),
    }


def templates(m, gate, cross, tower, parts, seed, log):
    seen = set()
    waiting = []
    for road, delay in delayed_approaches(m, gate):
        if "plain" not in parts and not (set(road) & dict(m.swift_towers).keys()):
            continue
        hand = frontier_relay(m, road[1:], defer_trade=True)
        if hand is None:
            continue
        blank, done = hand
        blank = use_named_moves(blank)
        pos = tuple(t.tile_id for t in blank.s.teams)
        group = pos, frozenset(road), delay
        if group in seen:
            continue
        seen.add(group)
        entry = m.portals[cross] if cross else gate
        waiting.append((road, delay, blank, pos, entry, done))
    options = {}
    for road, delay, blank, pos, entry, done in waiting:
        key = pos, delay
        current = options.get(key)
        volume = sum(
            m.pre_tax[u]
            + max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
            for u in road
        )
        if current is None or current[0] > volume:
            options[key] = volume, road, blank, entry, done
    log("arms", len(waiting), sorted(options, key=str))
    seen = set()
    for (pos, delay), (_, road, blank, entry, done) in options.items():
        order = shape(m, entry, pos[0], tower, two="postpone" not in parts)
        if not order:
            continue
        if "exchange" in parts:
            # Compare giving the nearer camp to the award crew. The
            # waiting crew then heads towards the far inland frontier.
            main, local = order
            (gateward,) = local
            isolated = next(v for v in main if v in m.camps)
            required = tuple(v for v in main[:-1] if v != isolated) + (gateward,)

            def mileage(p, entry=entry):
                return sum(m.bfs_dist(a)[b] for a, b in pairwise((entry, *p, tower)))

            order = (*min(permutations(required), key=mileage), tower), (isolated,)
        for k, (slack, reach, rush, chance) in enumerate(
            [
                (2, 2, 0.06, 0.68),
                (4, 4, 0.016, 0.91),
                (4, 3, 0.0, 0.36),
                (3, 5, 0.16, 1.0),
                (5, 7, 0.04, 0.25),
            ]
        ):
            result = pavement(
                m,
                blank,
                entry,
                *order,
                road,
                slack=slack,
                secondary=reach,
                pressure=rush,
                shop_charge=chance,
                axis=1 - 2 * (k % 2),
                seed=seed + 71 * k,
            )
            if not result:
                continue
            (first, late), desc = result
            signature = pos, tuple(road), tuple(first), tuple(late)
            if signature in seen:
                continue
            seen.add(signature)
            desc.update(birth=pos, delay=delay, raised=done)
            log("arms cost", len(seen), desc)
            yield blank, road, first, late, desc


def departures(m, parts, seed, log):
    from solver.macro.road_network import merchant_debt

    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    templates_by_gate = {}
    seen = set()
    cache = {}
    best = {}
    scored = 0
    home = set(m.bfs_dist(m.start_tile))
    for gate, cross, tower, paths, data in systems(m, parts, seed, log):
        key = gate, cross, tower
        if key not in templates_by_gate:
            templates_by_gate[key] = list(
                templates(m, gate, cross, tower, parts, seed, log)
            )
        for blank, road, banner, rest, desc in templates_by_gate[key]:
            first = road + paths.get("main", []) + banner
            second = road + paths["isle"]
            for lead in (1, 2):
                k = tuple(first), tuple(second), tuple(paths["award"]), lead
                if k not in cache:
                    s = blank.clone()
                    done = _execute(s, {1: first, 2: second}, m.s1_end + 1, lead)
                    if done:
                        launch, *paid = paths["award"]
                        done = s.scroll_and_resolve(1, launch) and all(
                            u in s.s.occupied_tiles or s.move_and_resolve(1, u)
                            for u in paid
                        )
                    if (
                        not done
                        or not s.eng.has_bagua(s.s)
                        or s.s.day > m.s1_end + 1
                        or s.team_wm_remaining(1) < 2
                    ):
                        cache[k] = None
                    else:
                        cache[k] = s
                source = cache[k]
                if source is None:
                    continue
                roads = {0: rest, 2: paths["camp"]}
                for priority in (0, 2):
                    state = source.clone()
                    if not _execute(state, roads, m.s1_end + 3, priority):
                        continue
                    occupied = frozenset(state.s.occupied_tiles)
                    signature = (
                        state.s.day,
                        occupied,
                        tuple((t.tile_id, t.action_times) for t in state.s.teams),
                        state.s.food,
                        state.team_wm_remaining(1),
                        state.wm_gained,
                        tuple(paths["exit"]),
                    )
                    if signature in seen:
                        continue
                    seen.add(signature)
                    end = state.clone()
                    if not _execute(end, {2: paths["exit"]}, m.s2_end, 2):
                        continue
                    if not end.fixed_teleport(2, data["exit"]):
                        continue
                    if end.s.day > m.s2_end:
                        continue
                    scored += 1
                    lost = (set(m.merchants) - end.s.occupied_tiles) - home
                    camps = set(m.camps) - end.s.occupied_tiles
                    resources = (m.s2_end - end.s.day) * int(
                        m.d.level_row(end.s.level)["daily_food"]
                    ) + end.s.food
                    ap = m.d.season["daily_action_recovery"]
                    slots = [
                        state.team_ap_avail(0) + ap * (m.s2_end - state.s.day),
                        end.team_ap_avail(2) + ap * (m.s2_end - end.s.day),
                    ]
                    # Price action and food headroom separately to distinguish
                    # short arm schedules with equal first-visit scores.
                    floor_gain = portfolio_estimate(end, ledger)
                    discount = len(camps) * (
                        m.eng.camp_food(end.s.day) - m.eng.camp_food(m.s2_end)
                    )
                    hurry = 2.5 * max(0, slots[1] - slots[0]) + 1.2 * max(
                        0, slots[0] - slots[1] - 36
                    )
                    cost = discount + merchant_debt(end) + 24 * len(lost) + hurry
                    price = floor_gain - m.marginal_ev_cutoff * (
                        cost - 0.022 * resources
                    )
                    order = (
                        desc
                        | data
                        | {
                            "first": lead,
                            "priority": priority,
                            "day": source.s.day,
                            "initial_otm": source.total_otm,
                            "early": state.s.day,
                            "exposure": state.wm_gained,
                            "otm": state.total_otm,
                            "income": state.camp_food_gained,
                            "landing": end.s.day,
                            "landing_otm": end.total_otm,
                            "resources": resources,
                            "actions": slots,
                            "abandoned": sorted(lost),
                            "value": round(price, 3),
                            "base": round(floor_gain, 3),
                        }
                    )
                    sign = (
                        tuple(sorted(occupied & set(m.merchants))),
                        tuple(sorted(camps)),
                        slots[0] // 3,
                        slots[1] // 3,
                        desc["delay"],
                    )
                    if not best or price > max(row[0] for row in best.values()):
                        log("districts", scored, order)
                    if sign not in best or price > best[sign][0]:
                        state._badge_frontier = source
                        best[sign] = price, state, order
    log("runs", len(cache), len(seen), len(best))
    for item in sorted(best.values(), key=lambda row: -row[0]):
        legalize_opening(item[1])
        yield item
