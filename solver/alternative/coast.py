"""Select macro corridors by remaining access to valuable unoccupied cells."""
from random import Random
import networkx as nx

from solver.alternative.relay import relays
from solver.alternative.colony import evolve
from solver.alternative.run import log, run, finish_sweep, emit
from solver.macro.wings import net_positive_high_tiles


def access_cost(sim):
    """Rank seams between unresolved rich regions, cheap bridges and merchant spurs."""
    m = sim.mm
    occ = sim.s.occupied_tiles
    fresh = set(m.G)-occ
    rich = net_positive_high_tiles(m)-occ
    neutral = {u for u in fresh if m.ev_ratio[u] >= m.marginal_ev_cutoff - 1e-6}
    graph = m.G.subgraph(rich|neutral)
    isolated = set(m.merchants)-occ-rich
    score = 0
    for nodes in nx.connected_components(graph):
        demand = len(nodes & rich)
        if not demand:
            continue
        inside = sum(any(v in nodes for v in m.G[t.tile_id]) for t in sim.s.teams)
        # Two edges per unentered region, with a smaller price for tiny
        # pockets. An adjacent crew can start its free sweep directly.
        score += (0 if inside else 11) + 4*min(3, demand)
        terminals = sum(graph.degree(u) <= 1 for u in nodes if u in rich)
        score += max(0, terminals-inside)*6
    for u in isolated:
        score += min(50, min(((m.bfs_dist(u).get(v, 500)-1)*12 for v in rich), default=50))
    # Avoid large dead-end deficits in rich cells separated from a neutral
    # bridge. They force repeated movement, even on a connected board.
    score += sum(max(0, 2-len(set(m.G[u])&neutral))*5 for u in rich)
    return score*m.marginal_ev_cutoff


def solve(out, m, seed):
    pool = []
    for j, (_, s, info) in enumerate(relays(m, seed)):
        seen = set()
        for value, b, tour in evolve(s, Random(seed+j), 165):
            key = frozenset(b.s.occupied_tiles)
            if key in seen:
                continue
            seen.add(key)
            cost = access_cost(b)
            log("residual", j, round(value, 1), round(cost, 1), round(value-cost, 1))
            pool.append((value-cost, b, dict(opening=info, tour=tour, cost=cost)))
    value, b, meta = max(pool, key=lambda z: z[0])
    log("sweep", round(value), meta)
    for j, (toll, mode) in enumerate(((.85, "full"), (3.4, "pruned"))):
        _, r, _ = finish_sweep(b.clone(), seed=seed+j, seconds=5, details={}, price_rounds=1, exchanges=1,
                               suffix=(), mode=mode, toll=toll, region_attempts=14, splice_attempts=14)
        emit(out, mode, r, dict(meta, toll=toll))


if __name__ == "__main__":
    run(solve)
