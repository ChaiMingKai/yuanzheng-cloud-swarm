"""Small ordered path covers with paid crossings and fixed endpoints."""
from functools import lru_cache


def ordered_cover(graph, fresh, ends, *, occupied=(), max_crossings=2,
                  limit_states=200000, stats=None):
    """Connect disjoint endpoint pairs, first-clearing all fresh cells.

    Each path can walk through previously occupied cells at unit cost.
    Its endpoints must be fresh and cannot be claimed by another path.
    The returned walks include physical steps. A budgeted search may return
    None without proving impossibility. See stats['truncated'] in that case.
    """
    ends = list(ends)
    pins = [v for pair in ends for v in pair]
    nodes = set(fresh)
    owned = set(occupied)
    if not ends or len(pins) != len(set(pins)) or not nodes.issuperset(pins):
        raise ValueError("Expected distinct endpoints in fresh")
    if nodes & owned or max_crossings < 0 or limit_states <= 0:
        raise ValueError("Check occupancy and search budgets")
    order = sorted(nodes) + sorted(owned & {u for v in nodes for u in graph[v]})
    # Add enough layers of owned cells to include any affordable crossing.
    reached = set(order)
    layer = reached - nodes
    for _ in range(1, max_crossings):
        layer = (owned - reached) & {u for v in layer for u in graph[v]}
        order.extend(sorted(layer))
        reached.update(layer)
    bit = {v: 1 << i for i, v in enumerate(order)}
    neighbor = {bit[v]: sum(bit[u] for u in set(graph[v]) & reached) for v in order}
    start, finish = zip(*[(bit[a], bit[b]) for a, b in ends])
    full = (1 << len(nodes)) - 1
    fixed = sum(start) | sum(finish)
    visits = 0

    class LimitReached(Exception):
        pass

    def members(mask):
        while mask:
            v = mask & -mask
            yield v
            mask ^= v

    @lru_cache(None)
    def walk(i, u, left, credit):
        nonlocal visits
        visits += 1
        if visits > limit_states:
            raise LimitReached
        if u == finish[i]:
            if i + 1 == len(ends):
                return (u,) if not left else None
            tail = walk(i + 1, start[i+1], left ^ start[i+1], credit)
            return (u, None) + tail if tail else None
        # A paid entry can repair at most two missing fresh adjacencies.
        deficit = 0
        for v in members(left):
            deficit += max(0, (1 if v & fixed else 2)
                           - (neighbor[v] & (left | u)).bit_count())
            if deficit > 2 * credit:
                return None
        valid = left & (~fixed | finish[i])
        if i + 1 == len(ends) and left != finish[i]:
            valid &= ~finish[i]
        # Move from fresh landing to fresh landing. Given the clear set,
        # only the shortest paid approach to each landing matters.
        frontier = [(u, ())]
        seen = u
        for spent in range(credit + 1):
            later = []
            for x, path in frontier:
                near = neighbor[x] & ~seen
                seen |= near
                for v in sorted(members(near & valid),
                                key=lambda z: (neighbor[z] & left).bit_count()):
                    tail = walk(i, v, left ^ v, credit - spent)
                    if tail:
                        return (u,) + path + tail
                if spent < credit:
                    later.extend((v, path + (v,)) for v in members(near & ~left))
            frontier = later
        return None

    truncated = False
    try:
        for k in range(max_crossings + 1):
            answer = walk(0, start[0], full ^ start[0], k)
            if answer:
                paths = [[]]
                for v in answer:
                    if v is None:
                        paths.append([])
                    else:
                        paths[-1].append(order[v.bit_length()-1])
                return k, paths
    except LimitReached:
        truncated = True
    finally:
        walk.cache_clear()
        if stats is not None:
            stats.update(states=visits, truncated=truncated)
    return None
