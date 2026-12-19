"""Jointly reorder the last charged fights and the first sweep visits."""

from __future__ import annotations

import networkx as nx

from solver.core.named_moves import use_named_moves
from solver.macro.dispatch import replay_prefix
from solver.sweep.sweep_pricing import realized_trails


def _last_chain(start):
    """Find one actor's final uninterrupted block of ordinary captures."""
    actor, chain, cut = None, [], None
    for i in range(len(start.lines) - 1, -1, -1):
        fields = start.lines[i].split()
        if not fields or fields[0].startswith("Day") or fields[0] in ("END_DAY", "CLAIM_WEEKLY", "PATROL"):
            continue
        if fields[0] not in ("MOVE", "OCCUPY"):
            break
        team = int(fields[1][1:])
        v = int(fields[2])
        if actor is not None and actor != team:
            break
        if start.mm.d.tiles[v].type != 201:
            break
        actor = team
        if fields[0] == "OCCUPY":
            chain.append(v)
        elif chain and v == chain[-1]:
            cut = i
        else:
            break
    if cut is not None and len(chain) < 16:
        return actor, list(reversed(chain)), cut


def _orders(m, origin, targets, exit_tile, owned, charges, limit):
    """Price each contiguous traversal, including the return to the suffix."""
    allowed = owned | targets | {exit_tile}
    graph = m.G.subgraph(allowed)
    back = nx.single_source_shortest_path(graph, exit_tile)
    stack = [(origin, (), targets, 0)]
    while stack and limit > 0:
        limit -= 1
        u, path, left, bonus = stack.pop()
        if not left:
            if u in back:
                steps = back[u][-2::-1]
                fare = (len(steps) - 1) * m.eng._bagua_move_occ
                yield fare - bonus / m.marginal_ev_cutoff, path, steps
            continue
        for v in sorted(left.intersection(m.G[u])):
            credit = m.wm_bonus[v] if len(path) < charges else 0
            stack.append((v, path + (v,), left - {v}, bonus + credit))


def harvest_windows(start, final, *, width=16, limit=80_000):
    """Generate replayable alternatives without moving a special interaction."""
    info = _last_chain(start)
    if not info:
        return
    t, chain, cut = info
    trails = realized_trails(start, final)
    if not trails or not trails[t] or trails[t][0] != chain[-1]:
        return
    base = use_named_moves(replay_prefix(start, start.lines[:cut]))
    if base.team_wm_remaining(t) != len(chain) or base.team_has_supply(t):
        return
    m = base.mm
    origin = base.s.team(t).tile_id
    owned = set(base.s.occupied_tiles)
    if origin not in owned or set(chain) & owned:
        return
    row = trails[t]
    targets = set(chain)
    for i, v in enumerate(row[1:], 1):
        if v in start.s.occupied_tiles or len(targets) >= width:
            break
        if m.d.tiles[v].type != 201 or v in targets:
            return
        targets.add(v)
    else:
        return
    while i < len(row) and row[i] in owned:
        if row[i] in m.portals:
            return
        i += 1
    if i == len(row) or row[i] in targets or row[i] in m.portals:
        return
    orders = _orders(m, origin, targets, row[i], owned, len(chain), limit)
    best = min(orders, default=None)
    if best is None:
        return
    _, path, back = best
    if all(base.move_and_resolve(t, v) for v in path[:len(chain)]):
        trails[t] = list(path[len(chain) - 1:]) + back + row[i + 1:]
        yield base, trails
