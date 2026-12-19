"""Two walk construction with independent choice of outward and return portals.

The long opening walks may divide in either component. The tower crew may
turn back via a different portal without revisiting the first entrance.
Waypoints are generated directly from the account and map.
"""

from __future__ import annotations

from itertools import permutations, product
from math import inf
from random import Random

from solver.opening.joint_plan import dispatch, merit_exits
from solver.opening.split_fronts import _road


def _prices(m, scale, seed):
    rng = Random(seed)
    price = {
        u: m.pre_tax[u]
        + max(0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        + scale * rng.uniform(-1, 1)
        for u in m.G
    }
    for v in m.camps:
        price[v] = 0.5
    for v in (
        set(m.wm_super_targets)
        | dict(m.wm_towers).keys()
        | dict(m.supply_towers).keys()
        | m.portals.keys()
    ):
        price[v] = inf
    for v in m.merchants:
        if m.bfs_dist(m.start_tile).get(v, 999) < 6:
            price[v] = inf
    return price


def _walks(m, adj, prices, prior, origin, targets, sink, *, count=3, lookahead=1.5):
    """Alternating forward and reverse leg replacement on an open walk."""
    if len(targets) > 6:
        return []
    routes = {}
    step = m.eng._move_occupied
    for order in permutations(sorted(targets)):
        stops = order + ((sink,) if sink else ())
        p = [origin]
        old = set(prior)
        fixed = []
        for stop in stops:
            gates = set(adj[stop]) if stop in m.badge_bosses or stop in dict(m.wm_towers) else {stop}
            if stop != sink and gates & old:
                continue
            segment = _road(adj, prices, old, p[-1], gates, step * lookahead)
            if segment is None:
                break
            p.extend(segment)
            old.update(segment)
            fixed.append(p[-1])
        else:
            for reverse in (False, True):
                if reverse:
                    # Subsequent legs offer more opportunities than the
                    # initial forward pass to share the return corridor.
                    ends = [origin, *fixed]
                    legs = [p[:]]
                    for j in range(len(ends) - 1, 0, -1):
                        target = ends[j - 1]
                        future = set().union(*legs)
                        w = prices.copy()
                        for v in future:
                            w[v] *= 0.85
                        road = _road(
                            adj, w, set(prior) | set().union(*legs[1:]), ends[j], {target}, step
                        )
                        if road is None:
                            break
                        legs.append([ends[j], *road])
                    if len(legs) != len(ends):
                        continue
                    p = [origin] + [v for leg in reversed(legs[1:]) for v in reversed(leg[:-1])]
                fresh = set(p) - set(prior)
                if any(v not in m.badge_bosses and v not in fresh and v not in prior for v in targets):
                    continue
                if any(
                    v in m.badge_bosses and not set(adj[v]).intersection(set(p) | set(prior))
                    for v in targets
                ):
                    continue
                cost = sum(prices[v] for v in fresh) + (len(p) - 1 - len(fresh)) * step
                cost -= 42 * len(set(m.camps) & fresh)
                sig = (p[-1], frozenset(fresh))
                if sig not in routes or routes[sig][0] > cost:
                    routes[sig] = (cost, p)
    return sorted(routes.values())[:count]


def crossings(m, seed, *, rounds=1, keep=3, early_supply=False, swift_relay=False):
    """Enumerate direct and relay crossings with open tours on both sides."""
    adj = {u: tuple(sorted(m.G[u])) for u in m.G}
    root = m.start_tile
    d = m.bfs_dist(root)
    near = sorted((d[u], u) for u in m.portals if u in d)
    if not near or not 1 <= len(m.badge_bosses) <= 5 or keep <= 0:
        return
    for turn in range(rounds):
        prices = _prices(m, turn % (3 if early_supply else 4), seed + turn)
        for distance, gate in near:
            if distance > near[0][0] + 12:
                continue
            out = m.portals[gate]
            dd = m.bfs_dist(out)
            if not set(m.badge_bosses) <= dd.keys():
                continue
            remote = m.badge_set & dd.keys()
            local = m.badge_set - remote
            direct = prices.copy()
            direct[gate] = m.pre_tax[gate] + m.post_cost[gate]
            swift = None
            if swift_relay:
                # A relay through a reachable swiftness tower moves both
                # unlocks down the road for a fixed amount of daily AP.
                access = m.bfs_dist(gate)
                candidates = [(d[v] + access[v], v) for v, _ in m.swift_towers if v in d and v in access]
                if not candidates:
                    continue
                swift = min(candidates)[1]
                first = _road(adj, direct, {root}, root, {swift}, m.eng._move_occupied)
                if not first:
                    continue
                onward = _road(adj, direct, set(first) | {root}, swift, {gate}, m.eng._move_occupied)
                path = first + onward if onward else None
            else:
                path = _road(adj, direct, {root}, root, {gate}, m.eng._move_occupied)
            if not path:
                continue
            trunk = [root, *path]
            exits = sorted((dd[u], u) for u in m.portals if u in dd and u != out)
            for _, other in [(0, None), *exits[: 1 if early_supply else 2]]:
                # Price any alternate portal exactly once. The second team
                # can travel along any part of the first crew's road.
                shared = trunk.copy()
                home = gate
                if other:
                    onward = prices.copy()
                    onward[other] = m.pre_tax[other] + m.post_cost[other]
                    road = _road(adj, onward, {out}, out, {other}, m.eng._move_occupied)
                    if not road:
                        continue
                    home = m.portals[other]
                    shared.extend([out, *road, home])
                before = set(shared) | {out}
                far = _walks(
                    m,
                    adj,
                    prices,
                    before,
                    out,
                    remote,
                    None,
                    count=1 if early_supply else keep,
                    lookahead=1.4 if early_supply else (1.0, 1.7)[turn % 2],
                )
                supply_options = m.supply_towers if early_supply else [(None, 0)]
                for (tower, _), (supply, _) in product(m.wm_towers, supply_options):
                    if tower not in d:
                        continue
                    entry = prices.copy()
                    required = local.copy()
                    if supply is not None:
                        entry[supply] = m.pre_tax[supply]
                        required.add(supply)
                    active = _walks(
                        m,
                        adj,
                        entry,
                        before,
                        home,
                        required,
                        tower,
                        count=keep,
                        lookahead=((1.0, 1.7) if early_supply else (1.5, 2.0))[turn % 2],
                    )
                    options = []
                    for (va, a), (vb, b) in product(active, far):
                        x = shared + a[1:]
                        y = trunk + b
                        if other and not early_supply:
                            # Attach remote arm at its last common anchor in
                            # the road to the new gate. Replace an expensive
                            # first leg with the cheaper shared stretch.
                            shared_remote = set(shared) & dd.keys()
                            if len(b) > 1 and shared_remote:
                                target = b[1]
                                if target in shared_remote:
                                    k = shared.index(target)
                                    y = shared[:k] + b[1:]
                        value = va + vb + sum(prices[u] for u in set(shared) - m.portals.keys())
                        value += len(set(x) & set(y)) * m.eng._move_occupied
                        options.append((value, x, y))
                    for value, x, y in sorted(options)[:keep]:
                        meta = {
                            "gate": gate,
                            "via": other,
                            "tower": tower,
                            "price": round(value),
                            "turn": turn,
                        }
                        if supply is not None:
                            meta["supply"] = supply
                        if swift is not None:
                            meta["swift"] = swift
                        yield tower, (x, y), meta


def crossing_openings(blank, seed, *, rounds=1, keep=3, early_supply=False, swift_relay=False):
    seen = set()
    for tower, walks, meta in crossings(
        blank.mm, seed, rounds=rounds, keep=keep, early_supply=early_supply, swift_relay=swift_relay
    ):
        for front in (0, 1):
            result = dispatch(
                blank, walks, front=front, hold=0, jump=False, spawn_early=bool(meta["turn"] % 2)
            )
            if result is None:
                continue
            s, tid = result
            key = (
                s.s.day,
                s.s.food,
                tid,
                tuple((t.tile_id, t.action_times) for t in s.s.teams),
                tower,
                frozenset(s.s.occupied_tiles),
            )
            if key in seen:
                continue
            seen.add(key)
            for b, info in merit_exits(s, tid, tower, keep=2):
                if early_supply and b.team_has_supply(tid):
                    continue
                yield b, {**meta, **info, "front": front, "crew": tid, "saved": b.supply_saved}
