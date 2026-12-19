"""Lay the camps, the roads into both flight zones and the charged trips together.

The same cell can be a road, a fresh charge, or neither. Picking a charged
path can change *where the earlier crew should go*. Variables live on
individual hexes, not a precomputed list of prize paths. Only a completely
new departure and a legal replay can realize one of these proposals.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise
from math import inf
from random import Random
from time import perf_counter

import networkx as nx

from solver.opening.handoff import read_path


def linked(model, hits):
    if not hits:
        return 0
    if len(hits) == 1:
        return hits[0]
    b = model.new_bool_var("")
    model.add(b <= sum(hits))
    for bit in hits:
        model.add(b >= bit)
    return b


def directions(model, graph, start, end, *, extra=2, axis=1, nonmonotone=False):
    """Unit flow on a short corridor with selectable starting and ending hex."""
    left = nx.multi_source_dijkstra_path_length(graph, start, weight=None)
    right = nx.multi_source_dijkstra_path_length(graph, end, weight=None)
    shortest = min((left.get(u, inf) for u in end), default=inf)
    if shortest == inf:
        return
    width = shortest + extra + int(len(start) > 1) + int(len(end) > 1)
    valid = {u for u in left if u in right and left[u] + right[u] <= width}
    rank = {u: (left[u] - right[u], axis * u) for u in valid}
    depth = {u: model.new_int_var(0, width, "") for u in valid} if nonmonotone else {}
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    arcs = {}
    for u in sorted(valid):
        if len(end) == 1 and u in end:
            continue
        for v in graph[u]:
            if v not in valid or (len(start) == 1 and v in start):
                continue
            if left[u] + right[v] + 1 > width or (not nonmonotone and rank[v] <= rank[u]):
                continue
            x = arcs[u, v] = model.new_bool_var("")
            if nonmonotone:
                model.add(depth[v] >= depth[u] + 1 - (width + 1) * (1 - x))
            outgoing[u].append(x)
            incoming[v].append(x)
    for u in (set(start) | set(end)) - valid:
        if u in start:
            model.add(start[u] == 0)
        if u in end:
            model.add(end[u] == 0)
    hits = {}
    for u in sorted(valid):
        taken = hits[u] = model.new_bool_var("")
        model.add(sum(incoming[u]) == taken)
        model.add(taken + start.get(u, 0) == sum(outgoing[u]) + end.get(u, 0))
        if u in start:
            model.add(taken + start[u] <= 1)
    model.add(sum(hits.values()) <= width)
    return arcs, hits


def split_cost(board, old, coast):
    """Budget through the last early camp of the other worker."""
    m = board.m
    remaining = set(m.camps) - old
    terminal = max((i for i, v in enumerate(coast) if v in remaining), default=-1)
    if terminal < 0:
        return 0, 0
    paid = set(old)
    pos = board.s.s.team(board.actor[board.wing]).tile_id
    cash = actions = 0
    for v in coast[: terminal + 1]:
        if m.portals.get(pos) != v:
            if v in paid:
                cash += board.walk
            else:
                cash += m.post_cost[v]
                actions += board.land[board.ix[v], 2]
                if v in m.camps:
                    cash -= board.food[m.s2_end]
                    actions -= 1
        paid.add(v)
        pos = v
    return int(cash), int(actions)


def best_legs(m, start, destinations, limit=12):
    """Subset DP keeping distinct approaches even when they are slightly longer."""
    options = sorted(destinations)
    if not 1 <= len(options) <= 12:
        return []
    cost = {u: m.bfs_dist(u) for u in [*options, start]}
    table = {(0, start): [(0, ())]}
    for size in range(len(options)):
        following = defaultdict(list)
        for (mask, src), patterns in table.items():
            for j, u in enumerate(options):
                bit = 1 << j
                if mask & bit or u not in cost[src]:
                    continue
                following[mask | bit, u].extend(
                    (leg + cost[src][u], (*order, u)) for leg, order in patterns
                )
        table = {k: sorted(v)[:limit] for k, v in following.items()}
    return sorted(row for rows in table.values() for row in rows)[:limit]


def reuse_landings(graph, fixed, flights, order, shared):
    """A scroll only needs one neighbor owned before the flight.

    Drop redundant approach waypoints and bill alternative low-grade
    connectors at their full cost when a landing is already exposed.
    """
    ready = {u for u in flights if not fixed.isdisjoint(graph[u])}
    approaches = {v for u in ready for v in graph[u]}
    return tuple(u for u in order if u not in ready), shared - approaches


def arrange(
    board,
    coast,
    order,
    *,
    seed,
    seconds=5.0,
    slack=2,
    axis=1,
    weight=1.0,
    clip=0,
    penalty=0.35,
    mode=0,
    strength=1,
    accept_later=0,
    reserve=0,
    charge_extra=None,
    post_extra=None,
    continuation=0.0,
    depth=1,
    duty=None,
    shared=frozenset(),
    nonmonotone=False,
    reuse=False,
    full_cost=False,
):
    """Simultaneous camp access, construction and the true reward walk.

    A chosen charge cell cannot already be paved, even if the pioneer
    passes it on another trip. A paid step along a charged trip is legal
    only if the board contains that cell before it is used.
    """
    from ortools.sat.python import cp_model as cp

    timer = perf_counter()
    random = Random(seed)
    m = board.m
    start = board.s.s.team(board.actor[board.other]).tile_id
    home = set(m.bfs_dist(start))
    old = set(board.s.s.occupied_tiles)
    fixed = set(coast) | old
    camps = (set(m.camps) & home) - fixed
    if not camps <= set(order) or order[-1] != board.merit.root:
        return
    cost, used = split_cost(board, old, coast)
    elapsed = m.s2_end - board.s.s.day
    total_ap = board.ap + board.world[2] * elapsed
    if used > total_ap[board.wing] + 6 * accept_later:
        return
    local_ap = int(total_ap[board.other]) - clip
    money = int(board.world[1] + board.world[8] * elapsed - cost)
    trips = board.merit
    _, chain, refund, far = trips.tours[0]
    chains = (chain,)
    if duty is not None:
        if duty.final != far or duty.first[0] != trips.root:
            raise ValueError("Flight assignments disagree with the two ground crews")
        chains = (duty.first, duty.second)
        refund = duty.second[0]
    if not set(m.G[far]) & fixed:
        return
    if reuse:
        order, shared = reuse_landings(m.G, fixed, (refund, far), order, shared)
    ban = set(m.portals) | set(dict(m.supply_towers)) | set(trips.keys) | board.held
    valid = home - ban
    valid -= set(coast) - old
    model = cp.CpModel()
    paths = []
    visits = defaultdict(lambda: defaultdict(list))

    def add(stage, valid, src, dst, extra, axis):
        if not src or not dst or not (set(src) | set(dst)) <= valid:
            return False
        g = m.G.subgraph(valid)
        row = directions(model, g, src, dst, extra=extra, axis=axis,
                         nonmonotone=nonmonotone and stage == 1)
        if not row:
            return False
        edges, hits = row
        paths.append((stage, src, dst, edges))
        for v, b in hits.items():
            visits[v][stage].append(b)
        return True

    def stop(u):
        if u in valid:
            return {u: 1}
        group = {
            v: model.new_bool_var("")
            for v in sorted(m.G[u])
            if v in valid and v not in camps
        }
        if group:
            model.add(sum(group.values()) == 1)
        return group

    last = max((j for j, u in enumerate(order) if u in camps), default=-1)
    prior = {start: 1}
    for j, u in enumerate(order):
        destination = stop(u)
        before = j <= last
        scope = (valid - camps) | set(prior) | set(destination)
        if not add(
            0 if before else 1,
            scope,
            prior,
            destination,
            slack if before else (slack + 2 if post_extra is None else post_extra),
            axis if j % 2 == 0 else -axis,
        ):
            return
        prior = destination
    for stage, sequence in enumerate(chains, 2):
        for a, b in pairwise(sequence):
            extra = (1 if mode % 3 else 2) if charge_extra is None else charge_extra
            if not add(stage, valid | {a, b}, {a: 1}, {b: 1}, extra, axis):
                return

    spend = []
    ap = []
    account = []
    act = []
    second_charges = []
    cover = {}
    need = (
        trips.cap - int(board.split) if duty is None else duty.bridge_a + duty.bridge_b
    )
    gains = m.marginal_ev_cutoff
    for u in sorted(visits):
        if u in trips.keys:
            continue
        group = visits[u]
        fast = group[0]
        path = fast + group[1]
        paid = group[2] if duty is None else group[2] + group[3]
        any_hit = path + paid
        if not any_hit:
            continue
        if u in fixed:
            spend.append(board.walk * sum(fast))
            account.append(board.walk * sum(any_hit))
            cover[u] = 1
            continue
        open_now = linked(model, fast)
        paved = linked(model, path) if group[1] else open_now
        all_visits = linked(model, any_hit) if paid else paved
        cover[u] = all_visits
        if paid:
            charge = model.new_bool_var("")
            model.add(charge == all_visits - paved)
            if u not in trips.drain:
                model.add(all_visits == paved)
            else:
                act.append(charge)
                if duty is not None and group[3]:
                    acquired = linked(model, path + group[2]) if group[2] else paved
                    second_charges.append(all_visits - acquired)
                account.append(((m.max_normal_wm - m.wm_bonus[u]) / gains) * charge)
        if u in camps:
            model.add(open_now == 1)
            amount = m.post_cost[u] - int(board.food[m.s2_end])
            ap.append(-open_now)
            loss = 0.0
        else:
            amount = m.post_cost[u]
            ap.append(int(board.land[board.ix[u], 2]) * open_now)
            raw = m.post_cost[u] - m.base_exp[u] / gains
            loss = max(0.0, raw)
            if u in m.merchants:
                loss = -min(50.0, weight * board.shopdebt[board.ix[u]])
            elif full_cost:
                # A planned connector is still a paid first claim. Credit
                # small surpluses in full, without buying a detour for a
                # high-level reward the sweep would collect anyway.
                loss = max(-1.0, raw)
            elif u in shared:
                loss *= 0.22
            elif m.ev_ratio[u] > gains + 0.001:
                loss -= 0.2 if m.G.degree(u) <= 4 else 0.04
        spend.append(board.walk * sum(fast) + (amount - board.walk) * open_now)
        if len(any_hit) > 1:
            reentry = model.new_int_var(0, len(any_hit) - 1, "")
            model.add(reentry + all_visits == sum(any_hit))
            account.append(board.walk * reentry)
        shadow = 0 if full_cost else board.prices[board.ix[u], 3]
        account.append(
            (loss + random.uniform(-0.32, 0.32) + penalty + 0.59 * shadow) * all_visits
        )
    model.add(sum(act) == need)
    if duty is not None:
        model.add(sum(second_charges) == duty.bridge_b)
    model.add(
        sum(
            visits[u][j][i]
            for u in m.G[refund]
            for j in (0, 1)
            for i in range(len(visits[u][j]))
        )
        + int(bool(set(m.G[refund]) & fixed))
        >= 1
    )
    deficit = model.new_int_var(0, 6 * accept_later, "extra")
    model.add(sum(spend) <= money - reserve + int(board.world[8]) * accept_later)
    model.add(sum(ap) <= local_ap + deficit)
    account.append(deficit * 14.0)
    # Price future holes. A profitable cell cut off by both walks needs
    # either an endpoint, a duplicate or a low-quality diversion.
    avoid = ban | fixed
    for v in sorted({v for u in cover for v in m.G[u]} - avoid):
        if strength <= 0:
            break
        margin = m.base_exp[v] / gains - m.post_cost[v]
        if margin < 0.1:
            continue
        adjacent = [
            u for u in m.G[v] if u not in avoid and m.ev_ratio[u] + 1.0e-6 >= gains
        ]
        if len(adjacent) > 4 and mode % 2 == 0:
            continue
        if len(set(adjacent) - cover.keys()) >= 2:
            continue
        lost = sum(cover.get(u, 0) for u in adjacent)
        exits = model.new_int_var(0, 2, "")
        model.add(exits >= 2 - len(adjacent) + lost - 2 * cover.get(v, 0))
        account.append(min(4.0, margin * 0.5) * strength * exits)

    auxiliary = set()
    if continuation > 0:
        from solver.macro.recovery import recourse

        if mode < 0:
            raise ValueError("Continuous sweep variables require a mixed model")
        later = board.merit.tours[0]
        active = {later[1][-1] if not board.split else later[2], later[-1], coast[-1]}
        if duty is not None:
            active = {
                duty.second[-1] if duty.transfer else duty.first[-1],
                duty.final,
                coast[-1],
            }
        bound = fixed | set(trips.keys) | board.held
        costs, auxiliary = recourse(
            model, m, bound, cover, active, weight=continuation, depth=depth
        )
        account.extend(costs)
    model.minimize(sum(account))
    solver = cp.CpSolver()
    solver.parameters.random_seed = seed
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 1
    solver.parameters.linearization_level = 2
    solver.parameters.max_presolve_iterations = 2
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.symmetry_level = 0
    solver.parameters.relative_gap_limit = 0.0001
    if mode >= 0:
        from solver.macro.commodity import LinearSolution

        solver = LinearSolution(seconds, seed, auxiliary=auxiliary)
    answer = solver.solve(model)
    if answer == cp.MODEL_INVALID:
        raise ValueError(model.validate())
    if answer not in (cp.FEASIBLE, cp.OPTIMAL):
        return solver.status_name(answer)
    paved = []
    harvest = []
    for section, src, dst, edges in paths:
        begin = next(v for v, literal in src.items() if solver.value(literal))
        end = next(v for v, literal in dst.items() if solver.value(literal))
        seq = read_path(solver, edges, begin, end)
        if section < 2:
            if (paved[-1] if paved else start) != begin:
                raise ValueError("Disconnected approach")
            paved.extend(seq[1:])
        else:
            harvest.append(seq[1:-1])
    taken = fixed.union(paved)
    claims = []
    first_claims = [u for series in chains for u in series[1:]]
    for row, b in zip(harvest, first_claims):
        for u in row:
            if u not in taken:
                claims.append(u)
                taken.add(u)
        claims.append(b)
    if len(claims) != need + len(first_claims):
        raise ValueError("Incorrect charged path length")
    paths = board.pair(tuple(paved), coast)
    merit = (
        solver.objective_value,
        chain,
        refund,
        far,
        tuple(claims),
        (),
        tuple(harvest),
    )
    if duty is not None:
        from solver.macro.cross_awards import resolve

        merit = resolve(duty, harvest, fixed.union(paved), solver.objective_value)
    meta = {
        "status": solver.status_name(answer),
        "ap": solver.value(sum(ap)),
        "cap": local_ap,
        "sea": cost,
        "cash": money,
        "spent": solver.value(sum(spend)),
        "grade": round(solver.objective_value, 3),
        "length": len(paved),
        "arcs": sum(map(len, harvest)),
        "rows": len(claims),
        "residual": len(auxiliary),
        "mode": mode,
        "reuse": reuse,
        "full_cost": full_cost,
        "seconds": round(perf_counter() - timer, 3),
    }
    return paths, merit, meta


def assignments(board, limit=12):
    """Try paving in reverse order from the last reward back to the station.

    The appointment at the second tower is after the initial camp deadlines.
    The walking crew can build the return route either on the first ascent
    or by coming back along a second side of the high-value district.
    """
    m = board.m
    who = board.actor[board.other]
    origin = board.s.s.team(who).tile_id
    camps = set(m.camps) - board.claimed - board.s.s.occupied_tiles
    proposed = best_legs(m, origin, camps)
    if not proposed:
        return
    _, chain, refund, _ = board.merit.tours[0]
    line = tuple(reversed(chain))
    seen = set()
    for cost, order in proposed:
        if cost > proposed[0][0] + 5:
            break
        # Choose how many landmark approaches are built on the return leg.
        # Earlier approaches are interleaved into the best camp itinerary.
        choices = []
        for mask in range(1 << (len(line) - 1)):
            pre = list(order)
            after = [refund]
            for i, v in enumerate(line[:-1]):
                if (mask >> i) & 1:
                    after.append(v)
                    continue
                d = m.bfs_dist(v)
                _, slot = min(
                    (d[a] + d[b] - m.bfs_dist(a)[b], j)
                    for j, (a, b) in enumerate(pairwise((origin, *pre)))
                )
                pre.insert(slot, v)
            full = (*pre, *after, chain[0])
            gap = sum(m.bfs_dist(a)[b] for a, b in pairwise((origin, *pre)))
            length = sum(m.bfs_dist(a)[b] for a, b in pairwise((origin, *full)))
            choices.append((length + 1.5 * max(0, gap - cost - 4), -mask, full))
        masks = set()
        for _, mask, row in sorted(choices):
            family = (-mask).bit_count()
            if family not in masks or len(seen) < 4:
                seen.add(row)
                masks.add(family)
                yield row
    for tasks in board.sources():
        row = tasks[board.other]
        if row not in seen and set(row) <= set(chain) | {refund} | camps:
            seen.add(row)
            yield row
        if len(seen) >= limit:
            return


def _play_merit(board, base, choices, duty, deadline):
    """Try the proposed orders before recomputing transit on the live board.

    A refund can only be reached by a flight if the actor can reach its
    destination in the occupied physical component. A bad forecast can still
    leave a useful network. The existing carrier DP can choose other actors,
    portal hops, paid walks, fresh bridges and refund timings.
    """
    played = False
    for offer in choices:
        if duty is None:
            ans = board.merit.execute(base, offer)
        else:
            from solver.macro.cross_awards import execute

            ans = execute(board, base, offer)
        if ans and board.reached_boundary(ans[0]):
            played = True
            yield offer, *ans
    if played or perf_counter() >= deadline:
        return
    from solver.macro.sector import execute_live_coupled_wm_harvest

    trial = base.clone()
    if (execute_live_coupled_wm_harvest(trial, prefer_max=True)
            and board.reached_boundary(trial)):
        yield None, trial, {
            "method": "live_carrier_dp",
            "otm": trial.total_otm - base.total_otm,
            "actions": trial.lines[len(base.lines):],
        }


def expeditions(board, seed, iterations, log, parts, *, deadline=inf, pricing=None, brief=False):
    """Optimize the live campaign, then execute both sides of every transfer."""
    from solver.macro.road_network import merchant_debt
    from solver.macro.spatial_islands import disconnected_food
    from solver.sweep.global_milp import portfolio_estimate

    m = board.m
    s = board.s
    origin = s.s.team(board.actor[board.other]).tile_id
    camps = set(m.camps) - board.claimed - s.s.occupied_tiles
    _, chain, refund, _ = board.merit.tours[0]
    rewards = set(chain[1:]) | {refund}

    def quality(order):
        pre = order[: max((i for i, v in enumerate(order, 1) if v in camps), default=0)]

        def length(seq):
            return sum(m.bfs_dist(u)[v] for u, v in pairwise((origin, *seq)))

        return (
            max(length(pre) - 2 * len(set(pre) & rewards), 0) * 1.35 + length(order),
            order,
        )

    jobs = set(assignments(board, 24))
    jobs.update(p[board.other] for p in board.sources())
    jobs = sorted(
        (row for row in jobs if camps <= set(row) and row[-1] == board.merit.root),
        key=quality,
    )
    if not jobs:
        return
    # Keep both a route that feeds the carrier on the outward trip
    # and routes where all approaches wait until the camp deadline.
    groups = defaultdict(list)
    for job in jobs:
        n = max((i for i, v in enumerate(job, 1) if v in camps), default=0)
        groups[len(set(job[:n]) & rewards)].append(job)
    fan = []
    for i in range(max(map(len, groups.values()))):
        for key in sorted(groups):
            if i < len(groups[key]):
                fan.append(groups[key][i])
    wings = sorted(board.wings, key=lambda p: split_cost(board, s.s.occupied_tiles, p))
    if wings[0] != board.wings[0]:
        wings.insert(2, wings.pop(wings.index(board.wings[0])))
    rng = Random(seed)
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    budget = max(5, min(72, iterations // 200))
    variants = [None]
    if "crossed" in parts:
        from solver.macro.cross_awards import ranked_pairs

        variants = ranked_pairs(board, parts)
        if not variants:
            log("insufficient independent tower charges")
            return
        board.held = set()
        log("assignments", len(variants), variants[:4])
    log("construction", len(fan), sorted(groups), len(wings), budget)
    costliest = int(board.food[m.s2_end])
    found = []
    seen = set()
    used = set()
    shared = pricing.evaluate(s, deadline=deadline).corridors if pricing else frozenset()
    for i in range(budget):
        left = deadline - perf_counter()
        if left <= 0.25 or (brief and found and i >= 2):
            break
        if i < max(4, budget // 2):
            order = fan[i % min(9, len(fan))]
        elif found and i % 4 != 3:
            best = sorted(found, key=lambda p: -p[0])[:4]
            order = rng.choice(best)[2]["orders"][board.other]
        else:
            order = rng.choice(fan[:18])
        coast = wings[(i // 3 + i % 3) % min(len(wings), 4)]
        if i > 2 and i % 3 == 0:
            coast = rng.choice(wings[:6])
        post = int(i >= 6 and i % 3 == 0)
        early = int(i >= 7 and i % 5 == 2)
        full_cost = bool(pricing) and i % 3 == 1
        if full_cost:
            # Widen both sides of the deadline. Cheap first claims and
            # fewer revisits may require a longer road.
            post, early = 2, 1
            coast = board.wings[(i // 3) % min(len(board.wings), 4)]
        kg = (order, coast, post, early)
        if kg in used and found:
            order = rng.choice(fan[:10])
        used.add((order, coast, post, early))
        later = "future" in parts and i % 7 != 6
        duty = variants[(i + i // len(variants)) % len(variants)]
        take = arrange(
            board,
            coast,
            order,
            seed=seed + 19 * i,
            seconds=min(left, 11.5 if later else 6.3 if i < 10 else 8.0),
            shared=shared,
            reuse=bool(pricing) and i % 2 == 1,
            nonmonotone=bool(pricing) and i % 5 == 4,
            slack=early,
            post_extra=2 if pricing and i % 5 == 4 else post,
            charge_extra=0 if brief or i % 9 != 8 else 1,
            axis=1 if rng.randrange(2) else -1,
            weight=rng.uniform(0.35, 1.17),
            penalty=0.08 if full_cost else rng.uniform(-0.2, 1.45),
            full_cost=full_cost,
            mode=i * 2,
            strength=0 if i < 3 else rng.choice((0.55, 1, 1.65)),
            reserve=costliest if i % 8 != 7 else 0,
            continuation=(0.62, 0.92, 1.18)[i % 3] if later else 0.0,
            depth=(i // 2) % 2,
            duty=duty,
            accept_later=(
                (1 + i % 3) + int("reuse" in parts and s.s.day > m.s1_end + 1)
                if "divide" in parts
                or ("postpone" in parts and i % 5 != 0)
                or ("reuse" in parts and s.s.day > m.s1_end + 1 and i > 0)
                or (not found and i >= budget // 2)
                else 0
            ),
        )
        if not take or isinstance(take, str):
            log("unrealized", i, fan.index(order), wings.index(coast), take)
            continue
        paths, joint, plan = take
        log("geometry", i, fan.index(order), wings.index(coast), plan)
        for first in (board.wing, board.other):
            b = board.materialize(paths, {"first": first})
            if not b:
                continue
            choices = [joint]
            if duty is None:
                choices.extend(board.merit.offers(b, keep=3, split=board.split))
            for offer, z, merit in _play_merit(board, b, choices, duty, deadline):
                # Equal positions and EXP need not imply equal AP, trials,
                # consumables, dates, or patrol/weekly balances.
                import json

                state = z.s.to_dict()
                state.pop("log", None)
                key = (json.dumps(state, sort_keys=True), z.wm_gained, z.total_otm,
                       z.supply_saved, z.camp_food_gained)
                if key in seen:
                    continue
                seen.add(key)
                z._live_stages = (board, b, first)
                base = portfolio_estimate(z, ledger)
                debt = (pricing.evaluate(z, deadline=deadline).remaining if pricing
                        else 0.91 * merchant_debt(z))
                rank = base - m.marginal_ev_cutoff * (debt + 0.76 * disconnected_food(z))
                desc = {
                    "orders": board.pair(order, coast),
                    "plan": plan | {"first": first, "joint": offer is joint},
                    "merit": merit,
                    "actual": {
                        "day": z.s.day,
                        "otm": z.total_otm,
                        "camp": z.camp_food_gained,
                        "saved": z.supply_saved,
                        "merit": z.wm_gained,
                    },
                }
                if not found or rank > max(p[0] for p in found):
                    log("actual", i, round(rank, 3), round(base, 3), desc["actual"])
                found.append((rank, z, desc))
            if b.camp_food_gained - s.camp_food_gained >= costliest * (
                len(set(m.camps) - s.s.occupied_tiles)
            ):
                break
    log("played construction", len(used), len(found))
    if not found:
        if deadline < inf:
            return
        if "crossed" in parts:
            log("no complete two-carrier mission")
            return
        from solver.macro.mesh import search

        log("no joint layout, testing flexible camp dates from current launch")
        yield from search(
            board.s,
            seed,
            log,
            iterations=iterations,
            regions=board.regions,
            split=board.split,
            model=board,
        )
        return
    for _, z, info in sorted(found, key=lambda p: -p[0])[:9]:
        yield z, info
