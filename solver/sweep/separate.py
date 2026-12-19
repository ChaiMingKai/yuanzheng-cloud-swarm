"""Split a complete mainland cycle at two independently oriented open ends.

A third crew works only on its own side of the water. It supplies ordinary
cells if and when the two long tours have resources left over. There is no
need to come back from an island merely to help collect another ordinary tile.
"""

from itertools import permutations
from math import inf

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from solver.macro.wings import net_positive_high_tiles
from solver.sweep.factor import factor_paths
from solver.sweep.global_milp import remaining_food
from solver.sweep.mainland import dispatch_trails
from solver.sweep.metric import _improve, _merge
from solver.sweep.stitch import projected_cost, sweep_ap_room


def land_distances(m, cells, owned, required, toll):
    nodes = sorted(cells)
    ix = {v: i for i, v in enumerate(nodes)}
    fees = np.array(
        [
            m.eng._bagua_move_occ
            if u in owned or u in required
            else toll + max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
            for u in nodes
        ]
    )
    rows, cols = zip(*((ix[u], ix[v]) for u in nodes for v in m.G[u] if v in ix))
    edges = coo_matrix(
        (fees[list(cols)], (rows, cols)), shape=(len(nodes), len(nodes))
    ).tocsr()
    d, prev = dijkstra(edges, directed=True, return_predecessors=True)
    charge = np.maximum(0.0, d - fees[None, :])
    cost = np.ascontiguousarray(0.5 * (charge + charge.T))

    def expand(origin, path):
        road = [origin]
        for v in path:
            src = ix[road[-1]]
            piece = []
            while src != v:
                if v < 0:
                    raise ValueError("Disconnected physical walk")
                piece.append(nodes[v])
                v = int(prev[src, v])
            road.extend(piece[::-1])
        return road

    return ix, cost, expand


def open_pair(order, cost, roots, limit, ap):
    """Enumerate every pair of cuts and both directions independently."""
    order = np.asarray(order, dtype=int)
    n = len(order)
    if n < 2:
        raise ValueError("Need two or more stops")
    reward = cost[np.roll(order, 1), order]
    # Crews occupy [i,j) and its complement in cyclic order.
    before = np.r_[0, np.cumsum(ap[order])]
    load = before[None, :n] - before[:n, None]
    load[np.tril_indices(n)] += before[n]
    first = np.minimum(
        cost[roots[0], order][:, None], cost[roots[0], np.roll(order, 1)][None, :]
    )
    second = np.minimum(
        cost[roots[1], order][None, :], cost[roots[1], np.roll(order, 1)][:, None]
    )
    extra = np.maximum(0, load - limit[0]) + np.maximum(0, before[n] - load - limit[1])
    values = first + second - reward[:, None] - reward[None, :] + 50.0 * extra
    np.fill_diagonal(values, inf)
    i, j = map(int, np.unravel_index(values.argmin(), values.shape))
    seq = np.roll(order, -i)
    k = (j - i) % n
    arcs = [seq[:k], seq[k:]]
    for idx, (u, p) in enumerate(zip(roots, arcs)):
        if cost[u, p[0]] > cost[u, p[-1]]:
            arcs[idx] = p[::-1]
    return arcs


def island_orders(base, party):
    m = base.mm
    zone = m.comp_nodes[m.mg.component_of[party.tile_id]]
    fresh = set(m.merchants) & zone - base.s.occupied_tiles
    if len(fresh) > 5:
        raise ValueError("Only small remote merchant sets are supported")
    ix, _, walk = land_distances(m, zone, base.s.occupied_tiles, fresh, 0.4)
    variants = []
    for size in range(len(fresh) + 1):
        for p in permutations(sorted(fresh), size):
            road = walk(party.tile_id, [ix[v] for v in p])
            cost = projected_cost(base, {party.team_id: road})
            gain = sum(m.base_exp[v] for v in set(road) - base.s.occupied_tiles)
            variants.append((cost - gain / m.marginal_ev_cutoff, len(road), road))
    return min(variants)[2]


def separate(base, seed, toll, log, *, rounds=3):
    m = base.mm
    owned = base.s.occupied_tiles
    main = m.comp_nodes[m.start_comp]
    home = [t for t in base.s.teams if t.tile_id in main]
    away = [t for t in base.s.teams if t.tile_id not in main]
    if len(home) != 2 or len(away) != 1:
        raise ValueError("Separate dispatch needs a two-to-one split across the map")
    remote = island_orders(base, away[0])
    required = (net_positive_high_tiles(m, occupied=owned) & main) - owned
    price = {
        u: -m.eng._bagua_move_occ
        if u in owned
        else -max(0.25, 1.0 + m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        for u in main
    }
    pieces, _ = factor_paths(
        m.G.subgraph(main), price, required, time_limit=8.0, seed=seed
    )
    ix, cost, expand = land_distances(m, main, owned, required, toll)
    roots = [ix[t.tile_id] for t in home]
    parts = [
        np.array([ix[v] for v in path if v in required], dtype=np.int32)
        for path in pieces
    ]
    start = _merge([p for p in parts if len(p)], cost)
    cap = np.array(
        [
            base.team_ap_avail(t.team_id)
            + (m.playable_days - base.s.day) * m.d.season["daily_action_recovery"]
            for t in home
        ],
        dtype=int,
    )
    ap = np.array(
        [int(m.d.occupy_action_cost(m.d.tiles[v]).get("value") or 0) for v in ix]
    )
    proposals = []
    for k in range(rounds):
        z = seed + 13 * k
        order, _ = _improve(start.copy(), cost, 110, z)
        for factor in (0.74, 0.82, 0.9, 0.98):
            pair = open_pair(order, cost, roots, cap * factor, ap)
            routes = {t.team_id: expand(t.tile_id, p) for t, p in zip(home, pair)}
            routes[away[0].team_id] = remote.copy()
            visited = {u for p in routes.values() for u in p} - owned
            if required - visited:
                raise RuntimeError("Mainland coverage lost a target")
            spent = projected_cost(base, routes)
            excess = max(0, spent - remaining_food(base))
            reason = spent - sum(m.base_exp[u] for u in visited) / m.marginal_ev_cutoff
            room = sweep_ap_room(base, routes)
            quality = (
                reason + 80 * sum(max(0, -r) for r in room.values()) + 0.02 * excess
            )
            proposals.append(
                (
                    quality,
                    routes,
                    {
                        "loads": [len(p) for p in routes.values()],
                        "price": round(reason, 3),
                        "cost": spent,
                        "room": room,
                        "island_length": len(remote),
                    },
                )
            )
    _, trails, info = min(proposals, key=lambda row: row[0])
    log("separate", info)
    r = dispatch_trails(base, trails, seed=seed, log=log, exchanges=2, refit=False)
    return r, info
