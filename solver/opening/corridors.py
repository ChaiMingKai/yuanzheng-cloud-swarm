"""Competing physical approaches to a badge region, with live account births."""
from __future__ import annotations

from itertools import permutations
from math import inf

import networkx as nx

from solver.core.economics import connector_regret, purchase_to_threshold
from solver.core.model import SimSession
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _day1_unlock_amounts


def _push(s, actor, road):
    for v in road:
        if v not in s.s.occupied_tiles and not s.move_and_resolve(
            actor, v, wait_days_if_needed=False
        ):
            return v
    return None


def launch(m, road, branch=(), *, relay_swift=False):
    """Unlock at two frontiers. A second branch can also wait for the discount."""
    s = SimSession(m)
    first, second = _day1_unlock_amounts(m)
    if m.purchase_exp < second or m.playable_days < 2:
        return
    for t, threshold in enumerate((first, second)):
        if t == 0 and relay_swift:
            # Spawn on the frontier so the next team receives the charges.
            at = next((i for i, v in enumerate(road) if v in dict(m.swift_towers)), None)
            if at is None or _push(s, t, road[:at]) is not None:
                return
            target = road[at]
        else:
            target = _push(s, t, road)
        parent = t
        if t and branch:
            parent = 0
            target = next((u for u in branch if u not in s.s.occupied_tiles), None)
        amount = purchase_to_threshold(s, threshold)
        if not target or not amount or not s.step_onto_frontier(parent, target):
            return
        s.buy_level(parent, amount)
        if t + 1 not in s.s.unlocked_team_ids:
            return
    if s.purchased < m.purchase_exp:
        s.buy_level(2, m.purchase_exp - s.purchased)
    _push(s, 2, branch or road)
    s.end_day()
    if target not in s.s.occupied_tiles and not s.move_and_resolve(2, target, wait_days_if_needed=False):
        return
    return s


def _work(m, root, tasks):
    """Prim length as a work estimate, with credit for expiring camp rewards."""
    seen = {root}
    total = 0
    while tasks - seen:
        distance, v = min((m.bfs_dist(u).get(v, inf), v) for u in seen for v in tasks - seen)
        seen.add(v)
        total += distance
    return total + len(tasks)


def components(m, gate, count):
    home = set(m.bfs_dist(m.start_tile))
    away = set(m.bfs_dist(m.portals[gate]))
    jobs = set(m.camps) | m.badge_set
    loads = [_work(m, u, region & jobs) for u, region in ((gate, home), (m.portals[gate], away))]
    allocation = [1, 1]
    for _ in range(count - 2):
        k = max(range(2), key=lambda j: loads[j] / allocation[j])
        allocation[k] += 1
    return home, away, allocation


def order(m, origin, jobs, end=None):
    """Short open tour of a small badge set in a single physical component."""
    def key(row):
        stops = (origin, *row) + (() if end is None else (end,))
        return sum(m.bfs_dist(a)[b] for a, b in zip(stops, stops[1:]))

    return min(permutations(sorted(jobs)), key=key)


def trail(m, start, stops, old, *, blocked=(), premium=1., urgency=0., trade=0., beta=1.):
    """Price only the first claim of each step and discount an owned return."""
    claimed = set(old)
    path = [start]
    forbidden = (set(blocked) | set(m.portals) | set(dict(m.wm_towers + m.supply_towers))
                 | set(m.trainings) | set(m.bosses)) - claimed
    rate = m.marginal_ev_cutoff
    camps = set(m.camps)
    markets = set(m.merchants)
    walk = m.eng._move_occupied if premium else m.eng._bagua_move_occ

    def weight(u, v, _):
        if v in claimed:
            return walk
        if v in forbidden and v != goal:
            return None
        price = m.post_cost[v] - m.base_exp[v] / rate
        if v in camps:
            return 1
        if v in markets:
            return max(0.1, premium * m.pre_tax[v] + urgency + trade * price)
        return max(0.1, premium * m.pre_tax[v] + urgency + beta * max(price, 0))

    for goal in stops:
        if goal in claimed and goal not in m.portals:
            continue
        if m.portals.get(path[-1]) == goal:
            path.append(goal)
        else:
            leg = nx.dijkstra_path(m.G, path[-1], goal, weight=weight)
            path.extend(leg[1:])
        claimed.update(path)
    return path


def play(s, roads, *, deadline, stop_at_badge=True):
    """Bank unused actions. Dispatch the remaining badge before optional jobs."""
    m = s.mm
    cursors = dict.fromkeys(roads, 1)
    while s.s.day <= deadline:
        pending = [t for t, p in roads.items() if cursors[t] < len(p)]
        if not pending or stop_at_badge and s.eng.has_bagua(s.s):
            return True
        missing = m.badge_set - s.s.occupied_tiles
        pending.sort(key=lambda t: (
            not missing.intersection(roads[t][cursors[t]:]),
            cursors[t] - len(roads[t]) - s.team_ap_avail(t),
        ))
        progressed = False
        for t in pending:
            p = roads[t]
            while cursors[t] < len(p):
                i = cursors[t]
                u, v = p[i - 1], p[i]
                if m.portals.get(u) == v:
                    if not s.fixed_teleport(t, u, wait_days_if_needed=False):
                        break
                elif v in m.portals:
                    # Only a paired instruction authorizes a hop. A second
                    # crew may be following a trunk still being built.
                    if v not in s.s.occupied_tiles and (i + 1 == len(p) or m.portals[v] != p[i + 1]):
                        break
                elif v not in s.s.occupied_tiles:
                    if not s.move_and_resolve(t, v, wait_days_if_needed=False):
                        break
                cursors[t] += 1
                progressed = True
                if stop_at_badge and s.eng.has_bagua(s.s):
                    return True
        if not progressed:
            if s.s.day >= deadline:
                return False
            s.end_day()
    return False


def junction_trail(m, root, stops, blocked=(), *, beta=1., allow_supply=False,
                   return_price=None):
    """Choose a branch point using the next two stops and the return fare.

    Charge the branch once for first claims and once for the occupied
    walk back. The next stop guides the junction but is not yet committed.
    """
    forbidden = (set(m.portals) | set(dict(m.supply_towers + m.wm_towers))
                 | set(m.trainings) | set(m.bosses) | set(blocked))
    if allow_supply:
        forbidden -= set(dict(m.supply_towers)) - set(blocked)
    allowed = set(m.bfs_dist(root)) - forbidden | {root} | set(stops)
    graph = m.G.subgraph(allowed)
    if not stops:
        return [root]
    costs = {v: m.pre_tax[v] + beta * connector_regret(m, v) for v in graph}
    if return_price is None:
        return_price = m.eng._move_occupied

    def paths(u, back=0):
        return nx.single_source_dijkstra(graph, u, weight=lambda a, b, _: costs[b] + back)

    road = [root]
    for stop, following in zip(stops, stops[1:]):
        source, prefix = paths(road[-1])
        detour, arm = paths(stop, return_price)
        ahead, _ = paths(following)
        if stop not in source or following not in source:
            raise nx.NetworkXNoPath
        point = min(source, key=lambda v: (source[v] + detour[v] + ahead[v] - 2 * costs[v], v))
        road.extend(prefix[point][1:])
        road.extend(arm[point][-2::-1])
        road.extend(arm[point][1:])
    _, end = paths(stops[-1])
    if road[-1] not in end:
        raise nx.NetworkXNoPath
    road.extend(end[road[-1]][-2::-1])
    return road


def _local_merit(s, t, tower, held):
    """Spend spare charges before the portal, reserving each kill and the hop."""
    from solver.macro.wm_planner import _get_geo

    m = s.mm
    if not s.execute_occ_portal_capture(t, tower, wait_days_if_needed=True):
        return False
    keep = len(held) + _get_geo(m).hop_debit
    avoid = set(m.camps) | set(m.portals) | set(dict(m.wm_towers + m.supply_towers))
    while s.team_wm_remaining(t) > keep:
        src = s.s.team(t).tile_id
        frontier = {v for u in s.s.occupied_tiles if u in m.bfs_dist(src) for v in m.G[u]}
        choices = []
        for v in frontier - avoid - s.s.occupied_tiles:
            if m.wm_bonus[v] < m.max_normal_wm:
                continue
            cost, path = s.occ_path_cost(src, v)
            if path:
                choices.append((m.wm_bonus[v] - m.marginal_ev_cutoff * (m.pre_tax[v] + cost), v))
        if not choices or not s.move_and_resolve(t, max(choices)[1]):
            break
    return s.team_wm_remaining(t) >= keep


def market_stops(m, road, taken):
    """Insert a profitable trade on a triangle without incurring a return walk."""
    available = set(m.merchants) - set(taken) - set(road)
    path = road[:1]
    for a, b in zip(road, road[1:]):
        choices = available.intersection(m.G[a], m.G[b])
        if choices:
            def surplus(v):
                return m.base_exp[v] - m.marginal_ev_cutoff * (m.post_cost[v] + m.pre_tax[v])

            best = max(sorted(choices), key=surplus)
            if surplus(best) > 0:
                path.append(best)
                available.remove(best)
        path.append(b)
    return path


def departures(m, gate, *, variant=0, split=False, extra=(), hold=(), tower=None,
               flank_camps=False, spend_local=False, markets=False,
               junctions=False, relay_swift=False, share_badges=False, beta=1.,
               early_supply=False):
    """Compare a shared relay against an independent merchant/Swift front."""
    home, away, quotas = components(m, gate, 3)
    if quotas != [2, 1] or not m.badge_set <= home | away or len(m.badges) > 10:
        return
    if hold and (not set(hold) <= away.intersection(m.badge_bosses) or tower not in home):
        return
    options = list(delayed_approaches(m, gate))
    if not options:
        return
    road, _ = options[variant % len(options)]
    branch = []
    if split:
        choices = [p for g in m.portals if g in home and m.portals[g] in away
                   for p, d in delayed_approaches(m, g) if d is None
                   and set(p[1:]).isdisjoint(road)]
        if not choices:
            return
        branch = min(choices, key=len)[1:-1]
    s = launch(m, road[1:-1], branch, relay_swift=relay_swift)
    if not s:
        return
    old = s.s.occupied_tiles
    dst = m.portals[gate]
    sea = 1 if split else 2
    land = 2 if split else 1
    anchors = {min(m.G[b], key=m.bfs_dist(dst).get) for b in hold}
    remote = ((m.badge_set | set(extra)) & away) - set(hold) | anchors
    local = (m.badge_set | set(extra)) & home
    if tower:
        local |= {min(m.G[tower], key=m.bfs_dist(gate).get)}
    start = s.s.team(land).tile_id
    if max(len(local), len(remote)) > 8:
        return
    main_order = order(m, start if split else gate, local, tower)
    sea_order = order(m, dst, remote)
    relief = ()
    if share_badges:
        if tower or len(main_order) < 2:
            return
        cut = (len(main_order) + 1) // 2
        main_order, relief = main_order[:cut], main_order[cut:]
    if flank_camps:
        near, far = home.intersection(m.camps), away.intersection(m.camps)
        if near and not split:
            main_order = (min(near, key=m.bfs_dist(gate).get), *main_order)
        if far:
            sea_order = (*sea_order[:1], min(far, key=m.bfs_dist(dst).get), *sea_order[1:])
    head = s.s.team(sea).tile_id
    trunk = [head] + [v for v in road if v not in old]
    try:
        if junctions:
            physical = junction_trail(m, dst, sea_order, hold, beta=beta, allow_supply=early_supply)
            mainland = junction_trail(m, start if split else gate, main_order,
                                      beta=beta, allow_supply=early_supply)
            mainland[0] = start
        else:
            physical = trail(m, dst, sea_order, old, blocked=hold, beta=beta)
            mainland = trail(m, start, main_order, old | set(trunk), beta=beta)
    except nx.NetworkXNoPath:
        return
    if markets:
        mainland = market_stops(m, mainland, old | set(trunk))
        physical = market_stops(m, physical, old)
    roads = {sea: trunk + physical, land: mainland}
    if relief:
        try:
            # The last crew can wait on a shared approach, then take the
            # second half of the mainland tour as soon as it is connected.
            roads[0] = trail(m, s.s.team(0).tile_id, relief, old | set(trunk) | set(mainland))
        except nx.NetworkXNoPath:
            return
    if not play(s, roads, deadline=min(m.s2_end, m.playable_days)):
        return
    if hold and tower:
        from solver.opening.planner import _execute_phase_b_exact
        if spend_local and not _local_merit(s, land, tower, hold):
            return
        if not _execute_phase_b_exact(m, s, [(land, tower)], set(hold), allow_scroll=True):
            return
    if s.eng.has_bagua(s.s):
        return s
