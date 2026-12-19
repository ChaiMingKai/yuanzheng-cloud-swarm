"""Price scarce throughways with a fractional path cover of the actual map.

Use the marginal value of first visits to guide the camp and supply crews.
The relaxed graph may contain cycles. A separate access tree and full replay
handle reachability. Only executed actions can contribute to an export.
"""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix


def cover_prices(m, owned, starts):
    """Value the option of keeping each tile unoccupied for future traversal.

    Each fresh visit supplies two half-edges. Extra passes cost walking food.
    Leaving the final cell unused as a departure refunds one half-edge per
    crew. Nonpositive visits compete with revisits and skipping entire areas.
    """

    # Once both ends are active, landing at the partner consumes no walking
    # food. Contract the pair before assigning visit costs to the graph.
    def representative(v):
        if v in owned and m.portals.get(v) in owned:
            return min(v, m.portals[v])
        return v

    nodelist = sorted({representative(v) for v in m.G})
    if not nodelist:
        return 0.0, {}
    index = {v: i for i, v in enumerate(nodelist)}
    steps = float(m.eng._bagua_move_occ)
    rate = m.marginal_ev_cutoff
    endpoints = Counter(map(representative, starts))
    pairs = [
        (index[representative(u)], index[representative(v)])
        for u, v in m.G.edges
        if representative(u) != representative(v)
    ]
    n, k = len(nodelist), len(pairs)
    # x_e in [0,1] discourages a spurious two-edge cycle on every rich pair.
    # A second copy is possible for a small price to allow out-and-back spurs.
    r = []
    c = []
    data = []
    for j, (u, v) in enumerate(pairs):
        r.extend([u, v, u, v])
        c.extend([j, j, j + k, j + k])
        data.extend([1.0, 1.0, 1.0, 1.0])
    blocked = (
        set(m.wm_super_targets)
        | set(dict(m.wm_towers + m.supply_towers))
        | set(m.camps)
    )
    loss = np.zeros(n)
    cap = np.ones(n)
    rhs = np.zeros(n + 1)
    for i, u in enumerate(nodelist):
        r.extend([i, i, i, n])
        c.extend([2 * k + i, 2 * k + n + i, 2 * k + 2 * n + i, 2 * k + 2 * n + i])
        data.extend([-2.0, -2.0, 1.0, 1.0])
        rhs[i] = endpoints.get(u, 0)
        if u in owned or u in blocked:
            cap[i] = 0.0
        else:
            loss[i] = m.post_cost[u] - m.base_exp[u] / rate
    rhs[n] = sum(endpoints.values())
    fee = np.r_[
        np.full(k, 0.001),
        np.full(k, steps * 0.55),
        loss,
        np.full(n, steps),
        np.zeros(n),
    ]
    hi = np.r_[np.ones(2 * k), cap, np.full(n, 3.0), np.maximum(1, rhs[:n])]
    incidence = coo_matrix((data, (r, c)), shape=(n + 1, len(fee))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Unrecognized options detected.*",
            category=OptimizeWarning,
        )
        result = linprog(
            fee,
            A_eq=incidence,
            b_eq=rhs,
            bounds=np.c_[np.zeros_like(hi), hi],
            method="highs-ds",
            options={"threads": 1},
        )
    if not result.success:
        raise RuntimeError(result.message)
    paid = result.fun - np.minimum(loss, 0.0).sum()
    prices = {}
    for i, u in enumerate(nodelist):
        if not cap[i]:
            continue
        marginal = -result.upper.marginals[2 * k + i]
        intrinsic = max(0.0, -loss[i])
        prices[u] = float(np.clip(marginal - intrinsic, -steps, steps))
    return float(paid), prices


class Throughways:
    """Combine future path costs and the current need to connect high rewards."""

    def __init__(self, s, credit, strength, roads, prices):
        from solver.macro.backbone import Lanes

        self.base = Lanes(s, credit, 0.26 * strength, roads)
        self.prices = prices
        self.strength = strength

    def __call__(self, plan, t, target, entry):
        self.base(plan, t, target, entry)
        if plan.mm.mg.component_of[plan.pos(t)] != plan.mm.start_comp:
            return
        for v, amount in self.prices.items():
            if v not in plan.occ and v in entry:
                entry[v] = max(0.055, entry[v] + self.strength * amount)
