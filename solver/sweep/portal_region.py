"""Reorder a short list of remaining prizes inside a portal-bounded region."""
from itertools import permutations
from random import Random

from solver.opening.split_fronts import _road


def reorder_region(mm, owned, start, end, jobs, *, seed=0, trials=12):
    """Yield physical walks, ranked by lost food at the marginal EXP price.

    Use end=None for a crew that can stop at the last prize. Jobs are
    visited in a permutation, using
    live territory prices after each leg. A small random toll diversifies
    zero-regret links. Captures are unique, repeated visits cost owned moves.
    """
    owned = set(owned)
    if start not in owned:
        raise ValueError("The landing tile must already be occupied")
    jobs = sorted(set(jobs) - owned)
    if len(jobs) > 6:
        raise ValueError("Use at most six waypoints per window")
    rng = Random(seed)
    group = mm.comp_nodes[mm.mg.component_of[start]]
    if not set(jobs) <= group or (end is not None and end not in group):
        return
    adj = {u: tuple(sorted(mm.G[u])) for u in group}
    lam = mm.marginal_ev_cutoff
    walk = mm.eng._bagua_move_occ
    loss = {u: mm.post_cost[u] - mm.base_exp[u] / lam for u in group}
    options = {}
    for trial in range(trials):
        toll = (.02, .3, .8, 1.6, 3.2, 6.)[trial % 6]
        prices = {u: max(0., loss[u]) + toll * (.1 + rng.random()) for u in sorted(group)}
        for seq in permutations(sorted(jobs)):
            path = [start]
            taken = set(owned)
            for u in seq if end is None else (*seq, end):
                if u in taken and u != end:
                    continue
                part = _road(adj, prices, taken, path[-1], {u}, walk)
                if part is None:
                    break
                path.extend(part)
                taken.update(part)
            else:
                new = taken - owned
                if not set(jobs) <= taken:
                    continue
                cost = sum(loss[u] for u in new) + walk * (len(path)-1-len(new))
                key = path[-1], frozenset(new)
                if key not in options or options[key][0] > cost:
                    options[key] = (cost, path)
    yield from sorted(options.values(), key=lambda p: (p[0], len(p[1]), p[1]))
