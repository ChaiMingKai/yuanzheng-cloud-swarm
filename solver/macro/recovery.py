"""Couple the current integer expansion to a continuous later trail cover.

The two costs share the same first visit. A compulsory cell taken by a
camp worker cannot be taken again by a later sweep. On the later side an
already paid cell can be crossed, but incurs the owned-step fee on every
entry. A compact corridor can exchange flow across its geographic boundary.
"""

from __future__ import annotations

from collections import Counter, defaultdict


def recourse(model, m, prior, covered, anchors, *, depth=1, weight=0.8, free_stops=1):
    """Price of preserving paths to profitable regions after the current trips."""
    rate = m.marginal_ev_cutoff
    walk = m.eng._bagua_move_occ
    g = m.G
    fixed = set(prior)
    field = set(covered) - fixed
    for _ in range(depth):
        field.update({v for u in field for v in g[u]})
    if not field:
        return [], set()
    aux = set()
    live = Counter(anchors)
    cost = []

    def scalar(n=1):
        x = model.new_int_var(0, n, "")
        aux.add(x.index)
        return x

    incident = defaultdict(list)
    decision = {}
    paid = {}
    stops = {}
    for u in sorted(field):
        for v in g[u]:
            if v in field and v < u:
                continue
            if u in fixed and v in fixed and not live[u] and not live[v]:
                continue
            h = scalar()
            incident[u].append(h)
            if v in field:
                incident[v].append(h)
            elif v in fixed:
                cost.append(weight * walk * 0.5 * h)
            cost.append(0.001 * h)
        margin = m.base_exp[u] / rate - m.post_cost[u]
        x = 1 if u in fixed else covered.get(u, 0)
        if u in fixed:
            y = 0
        else:
            y = scalar()
            model.add(x + y <= 1)
            cost.append(weight * (margin * (1 - x - y) if margin > 0 else -margin * y))
        decision[u] = y
        r = paid[u] = scalar(2)
        model.add(r <= 2 * (x + y))
        cost.append(weight * walk * r)
        f = stops[u] = scalar()
        model.add(f <= y + r + live[u])
        model.add(sum(incident[u]) + f == 2 * (y + r) + live[u])
    model.add(sum(stops.values()) <= max(0, free_stops))
    return cost, aux
