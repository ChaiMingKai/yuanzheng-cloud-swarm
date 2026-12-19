"""Post-discount crew tours. Keep camps, supply and merit claims separate."""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import networkx as nx

from solver.core.economics import connector_regret
from solver.opening.corridors import play


def _tour(m, start, stops):
    """Minimum open path over a small set of camps in one component."""
    @lru_cache(None)
    def visit(v, left):
        if not left:
            return 0, ()
        return min((m.bfs_dist(v)[u] + length, (u,) + tail)
                   for u in left for length, tail in [visit(u, left - {u})])

    return visit(start, frozenset(stops))[1]


def assignments(session, *, return_markets=False):
    """Compare a third crew on a fresh market road with reusing the trunk.

    This operator needs a deep camp district, two merit carriers and a
    returning scout. Unsupported partitions yield no proposal.
    """
    m = session.mm
    home = set(m.bfs_dist(m.start_tile))
    teams = {t.team_id: t.tile_id for t in session.s.teams if t.unlocked}
    land = [t for t in teams if teams[t] in home]
    if len(teams) != 3 or not land:
        return
    if len(land) == 2:
        far, idle = sorted(land, key=lambda t: -m.bfs_dist(m.start_tile)[teams[t]])
        scout, = teams.keys() - set(land)
    elif len(land) == 1:
        # After a held-boss crossing, one returning team can use the
        # gate closest to the first deep camp and the other the coast.
        idle, = land
        returning = sorted(teams.keys() - set(land))
    else:
        return
    camps = home.intersection(m.camps)
    trainings = home.intersection(m.trainings)
    supply = sorted(home.intersection(dict(m.supply_towers)), key=m.bfs_dist(m.start_tile).get)
    towers = home.intersection(dict(m.wm_towers))
    if not trainings or not supply or len(towers) != 2 or len(camps) < 3:
        return
    train = min(trainings, key=m.bfs_dist(m.start_tile).get)
    first, second = sorted(towers, key=m.bfs_dist(train).get)
    prizes = home.intersection(m.wm_super_targets) - {train}
    deep = {v for v in camps if m.d.tiles[v].level >= 4}
    if not 3 <= len(deep) <= 12 or not prizes:
        return
    near = min(camps, key=m.bfs_dist(supply[0]).get)
    barn = min(camps, key=m.bfs_dist(train).get)
    front = min(deep, key=m.bfs_dist(m.start_tile).get)
    if len(land) == 1:
        far, scout = sorted(returning, key=lambda t: m.bfs_dist(front, True).get(teams[t], float("inf")))
    chain = list(_tour(m, front, deep - {front}))
    end = min(prizes, key=m.bfs_dist(chain[-1]).get)
    solo = min(prizes, key=m.bfs_dist(second).get)
    for u in sorted(prizes - {end, solo}):
        def insertion(i):
            a, b = chain[i:i + 2]
            return m.bfs_dist(u)[a] + m.bfs_dist(u)[b] - m.bfs_dist(a)[b]

        chain.insert(min(range(len(chain) - 1), key=insertion) + 1, u)
    old = session.s.occupied_tiles
    remote = set(m.camps) - home - old
    if not remote <= m.bfs_dist(teams[scout]).keys():
        return
    approach = min(camps - {near}, key=m.bfs_dist(m.start_tile).get)
    return_leg = sorted(remote, key=m.bfs_dist(teams[scout]).get)
    return_leg += sorted(camps - deep - {near, barn} - old, key=m.bfs_dist(barn).get)
    market = sorted((v for v in m.merchants if v in home and v not in old
                     and m.d.tiles[v].level == 1
                     and (return_markets or m.bfs_dist(near)[v] < m.bfs_dist(approach)[v])),
                    key=m.bfs_dist(m.start_tile).get)
    for side in (market, [], market[1:]):
        for a, b, c in ((second, first, solo), (solo, first, second), (first, second, solo)):
            yield {idle: [*side, near, *supply, a],
                   scout: [*return_leg, barn, train, b],
                   far: [front, *chain, end, c]}


def _road(m, origin, goals, old, protected, urgency, drain, repeat):
    """Claim a virtual network. Reprice after every supply expiration."""
    towers = dict(m.supply_towers)
    camps = set(m.camps)
    markets = set(m.merchants)
    peak = max(m.supply_save.values())
    active = 0
    path = [origin]

    def edge(u, v, _):
        if v in old:
            return repeat * m.eng._bagua_move_occ
        if v in protected or (v in towers or v in m.portals) and v != goal:
            return None
        if active and v != goal and (not m.supply_save[v] or v in towers):
            return None
        if v in camps or v in markets:
            return .1
        loss = connector_regret(m, v)
        return urgency + loss + ((peak - m.supply_save[v]) * drain if active else 0)

    for goal in goals:
        if goal in old:
            continue
        if goal not in m.bfs_dist(path[-1]):
            if active:
                return
            gates = [v for v, w in m.portals.items() if v in m.bfs_dist(path[-1])
                     and goal in m.bfs_dist(w)]
            if not gates:
                return
            target = goal
            goal = min(gates, key=lambda v: m.bfs_dist(path[-1])[v] + m.bfs_dist(m.portals[v])[target])
            path.extend(nx.dijkstra_path(m.G, path[-1], goal, weight=edge)[1:])
            path.append(m.portals[goal])
            old.update(path)
            goal = target
        dest = set(m.G[goal]) if goal in protected else {goal}
        while old.isdisjoint(dest):
            _, leg = nx.multi_source_dijkstra(m.G, dest, target=path[-1],
                                              weight=lambda u, v, attrs: edge(v, u, attrs))
            if len(leg) < 2:
                return
            for v in reversed(leg[:-1]):
                path.append(v)
                if v not in old:
                    old.add(v)
                    if active and (v in towers or not m.supply_save[v]):
                        return
                    if v in towers:
                        active = towers[v]
                    elif active:
                        active -= 1
                        if not active:
                            break
    if not active:
        return path


def _dispatch(s, roads, *, hurry):
    """Fund the most urgent camp segments first. Camps work even at zero AP."""
    m = s.mm
    recovery = m.d.season["daily_action_recovery"]
    while s.s.day <= m.playable_days:
        day = s.s.day
        old = s.s.occupied_tiles
        bids = []
        for t, row in roads.items():
            pending = [u for u in row if u in m.camps and u not in old]
            if not pending:
                continue
            i = row.index(pending[0])
            fresh = [v for v in row[:i] if v not in old]
            cost = sum(m.post_cost[v] for v in fresh)
            deadline = next(end for _, _, end, _ in m.camp_stages if end >= day)
            eligible = len(fresh) <= s.team_ap_avail(t) + recovery * (deadline - day)
            if hurry:
                delta = s.eng.camp_food(day) - s.eng.camp_food(min(deadline + 1, m.playable_days))
                value = delta + recovery - sum(max(0., m.post_cost[v] -
                                                   m.base_exp[v] / m.marginal_ev_cutoff) for v in fresh)
                priority = (not eligible or value <= 0, -value / max(1, cost), -len(pending))
            else:
                priority = (not eligible and day <= m.s1_end, -len(pending), cost)
            bids.append((priority, t, i))
        if not bids:
            return play(s, roads, deadline=m.playable_days, stop_at_badge=False)
        camps_before = len(old.intersection(m.camps))
        for _, t, i in sorted(bids):
            row = roads[t]
            play(s, {t: row[:i + 1]}, deadline=day, stop_at_badge=False)
            done = 0
            for j, v in enumerate(row):
                if v not in s.s.occupied_tiles:
                    break
                if (j + 1 < len(row) and m.portals.get(v) == row[j + 1]
                        and s.s.team(t).tile_id in m.bfs_dist(v)):
                    break
                done = j
            roads[t] = row[done:]
        if (hurry and day == deadline and
                len(s.s.occupied_tiles.intersection(m.camps)) > camps_before):
            # The camp itself can fund another same-day leg at the cliff.
            continue
        if day >= m.playable_days:
            return False
        s.end_day()
    return False


def _market_return(m, src, stops, old, protected, outbound, inbound):
    """Hurry to the final remote camp, then lower the time price until landfall."""
    region = m.bfs_dist(src)
    crossing = next((i for i, v in enumerate(stops) if v not in region), None)
    if not crossing or stops[crossing] not in m.camps or stops[crossing - 1] not in m.camps:
        return
    road = _road(m, src, stops[:crossing], old, protected, *outbound)
    if not road:
        return
    distance = m.bfs_dist(road[-1])
    markets = set(m.merchants).intersection(distance) - old
    if not markets:
        return
    trade = min(markets, key=lambda u: (distance[u], u))
    leg = _road(m, road[-1], [trade, stops[crossing]], old, protected, *inbound)
    if not leg:
        return
    final = _road(m, leg[-1], stops[crossing + 1:], old, protected, *outbound)
    if final:
        return road + leg[1:] + final[1:]


def preclear_bridges(m, jobs, harvest_lines):
    """Offer the first low-merit step out of a training site to its paver.

    Only use a step that actually led into a peak battle in the live plan.
    A second replay prices the detour, including any missed camp deadline.
    """
    result = {t: list(row) for t, row in jobs.items()}
    recent = {}
    for line in harvest_lines:
        fields = line.split()
        if len(fields) < 3 or fields[0] not in ("TRAIN", "OCCUPY", "TRADE", "TELEPORT", "SCROLL_TELEPORT"):
            continue
        kind, team, tile = fields[:3]
        v = int(tile)
        if kind != "OCCUPY":
            recent[team] = [v] if kind == "TRAIN" else []
            continue
        history = recent.get(team, [])
        if len(history) == 2:
            site, bridge = history
            if (m.d.tiles[bridge].type == 201 and m.wm_bonus[bridge] < m.max_normal_wm
                    and m.wm_bonus[v] == m.max_normal_wm and bridge in m.G[v]):
                for stops in result.values():
                    if site in stops and bridge not in stops:
                        stops.insert(stops.index(site) + 1, bridge)
            history.clear()
        elif history:
            history.append(v)
    return result


def pave(session, jobs, *, urgency=1., drain=.25, hurry=False, reserve=(), repeat=1.,
         return_weights=None, return_trade=False, supply_weights=None):
    """Pave up to each reserved target, then run the live camp calendar."""
    m = session.mm
    protected = set(m.wm_super_targets) | set(dict(m.wm_towers)) | set(reserve)
    old = set(session.s.occupied_tiles)
    roads = {}
    try:
        for t in sorted(jobs, key=lambda t: -len(jobs[t])):
            src = session.s.team(t).tile_id
            weights = urgency, drain, repeat
            if supply_weights and set(jobs[t]).intersection(dict(m.supply_towers)):
                weights = supply_weights
            remote = src not in m.bfs_dist(m.start_tile)
            if return_trade and remote:
                road = _market_return(m, src, jobs[t], old, protected, return_weights or weights, weights)
            else:
                if return_weights and remote:
                    weights = return_weights
                road = _road(m, src, jobs[t], old, protected, *weights)
            if not road:
                return
            roads[t] = road
    except nx.NetworkXNoPath:
        return
    s = session.clone()
    if not _dispatch(s, roads, hurry=hurry):
        return
    owned = s.s.occupied_tiles
    if set(m.camps) - owned or set(dict(m.supply_towers)) - owned - set(reserve):
        return
    if any(owned.isdisjoint(m.G[u]) for u in protected - owned):
        return
    if any(s.team_has_supply(t) for t in jobs):
        return
    return s


def harvest_reserve(session, tower, *, peaks_only=True, width=16):
    """Activate a deferred ration tower and choose an uninterrupted chain.

    A remaining boss may be taken only by a merit carrier. Price travel and
    charges together so the mixed-tier alternative can beat a long walk.
    No silent fallback to a zero-challenge interaction is permitted.
    """
    m = session.mm
    charges = dict(m.supply_towers).get(tower)
    if not charges or tower in session.s.occupied_tiles:
        return
    peak = max(m.supply_save[v] for v in m.G if v not in m.bosses)
    forbidden = set(dict(m.wm_towers + m.supply_towers)) | set(m.portals) | set(m.trainings)
    options = []
    for actor in session.s.teams:
        t = actor.team_id
        if not actor.unlocked or session.team_has_supply(t) or session.team_has_wm(t):
            continue
        s = session.clone()
        if not s.move_and_resolve(t, tower):
            continue
        owned = set(s.s.occupied_tiles)
        allowed = {v for v in m.G if v not in owned and v not in forbidden and v not in m.bosses
                   and m.supply_save[v] >= (peak if peaks_only else 1)}
        d = nx.single_source_shortest_path_length(m.G.subgraph(owned), tower)
        step = m.eng._bagua_move_occ
        starts = {v for u in d for v in m.G[u] if v in allowed}
        beam = sorted((step * min(d[u] for u in m.G[v] if u in d) - m.supply_save[v], (v,))
                      for v in starts)[:width]
        for _ in range(charges - 1):
            layer = {}
            for cost, row in beam:
                for v in m.G[row[-1]]:
                    if v in allowed and v not in row:
                        candidate = cost - m.supply_save[v], (*row, v)
                        if v not in layer or candidate < layer[v]:
                            layer[v] = candidate
            beam = sorted(layer.values())[:width]
        for _, row in beam:
            child = s.clone()
            if all(child.move_and_resolve(t, v) for v in row) and not child.team_has_supply(t):
                options.append((child.supply_saved - child.total_otm, child))
                break
    if options:
        return max(options, key=lambda pair: pair[0])[1]


def paired_harvest(session, *, separate=False):
    """Stack reserved supply with merit after training, then take peak battles.

    Compare both assignments of supply towers. Consider each flight to a
    scroll-granting boss before using a scroll on a one-way destination.
    Only physical walks and same-component flights are allowed while charged.
    """
    m = session.mm
    owned = session.s.occupied_tiles
    merit = sorted(set(dict(m.wm_towers)) - owned)
    supply = sorted(set(dict(m.supply_towers)) - owned)
    bosses = set(m.bosses) - owned
    training = set(m.trainings) - owned
    teams = sorted(session.s.unlocked_team_ids)
    if not 1 <= len(merit) <= len(supply) <= min(2, len(teams)) or not bosses:
        return
    if any(session.team_has_supply(t) or session.team_has_wm(t) for t in teams):
        return
    peak = max(m.supply_save[u] for u in m.G if u not in m.bosses)
    combat = {u for u in m.G if m.supply_save[u] == peak and m.wm_bonus[u] == m.max_normal_wm}

    def fare(s, t, v):
        return s.occ_path_cost(s.s.team(t).tile_id, v)[0]

    def attempt(pairing):
        s = session.clone()
        available = set(teams)
        carriers = {}
        for tower, ration in zip(merit, pairing):
            t = min(sorted(available), key=lambda i: fare(s, i, tower))
            if not s.move_and_resolve(t, tower):
                return
            available.remove(t)
            carriers[t] = ration

        left = set(training)
        while left:
            _, t, v = min((fare(s, t, v), t, v) for t in carriers for v in left)
            if s.team_wm_remaining(t) < 3 or not s.move_and_resolve(t, v):
                return
            left.remove(v)
        if not separate:
            for t, v in carriers.items():
                if not s.move_and_resolve(t, v):
                    return

        left = set(bosses)
        while left:
            choices = []
            for t in carriers:
                if not s.team_has_wm(t) or (not separate and not s.team_has_supply(t)):
                    continue
                reachable = s.eng.flying_targets(s.s, t) if s.s.teleport_scrolls else set()
                for v in left:
                    flight = v in reachable
                    priority = (not flight, v not in m.scroll_bosses, -fare(s, t, v) if flight else fare(s, t, v))
                    choices.append((priority, t, v, flight))
            if not choices:
                return
            _, t, v, flight = min(choices)
            take = s.scroll_and_resolve if flight else s.move_and_resolve
            if not take(t, v):
                return
            left.remove(v)
        for t in carriers:
            while s.team_has_supply(t) or s.team_has_wm(t):
                src = s.s.team(t).tile_id
                walk = nx.single_source_shortest_path_length(m.G.subgraph(s.s.occupied_tiles), src)
                best = min(((d, v) for u, d in walk.items() for v in m.G[u]
                            if v in combat and v not in s.s.occupied_tiles), default=None)
                if not best or not s.move_and_resolve(t, best[1]):
                    return
        for tower in pairing[0 if separate else len(merit):]:
            s = harvest_reserve(s, tower)
            if not s:
                return
        return s

    return min((s for row in permutations(supply) if (s := attempt(row))),
               key=lambda s: s.total_otm - s.supply_saved - s.wm_gained / m.marginal_ev_cutoff,
               default=None)
