"""Optimize a set of open trails on the physical map with shared crossings.

The off-map depot has exactly one departure per live crew. Every return is a
free end, not a movement. A chain already found within this search can be
represented by its two linked ends. Constraint propagation then chooses which
end is entered and which end is used to reach the next area. Released cells
have shared first-visit and repeat costs across all trails.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from random import Random
from time import perf_counter

from solver.alternative.fourth import cp
from solver.alternative.fourth_circuit import capacity, dispatch, report
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost
from solver.sweep.sweep_pricing import realized_trails


def fringe(base, paths, rng, step):
    """Unfreeze returns, candidate entries, markets and scarce passes together."""
    m = base.mm
    old = base.s.occupied_tiles
    counts = Counter(v for p in paths.values() for v in p[1:])
    value = {v: m.base_exp[v] / m.marginal_ev_cutoff - m.post_cost[v] for v in m.G}
    hidden = set(m.G) - old - counts.keys()
    miss = {u for u in hidden if value[u] > 4}
    anchors = {q for p in paths.values() for q in (p[0], p[-1])}
    returns = {v for v, n in counts.items() if n > 1 or v in old or value[v] < -0.01}
    thin = {
        v
        for v in counts
        if v not in old and sum(u not in old and value[u] >= -0.01 for u in m.G[v]) <= 2
    }
    style = step % 6
    if style == 0:
        seats = returns | anchors | miss | thin
        depth = 2
    elif style == 1:
        seats = anchors | {u for u in m.merchants if u not in old}
        depth = 4
    elif style == 2:
        seats = returns | anchors | miss
        depth = 3
    elif style == 3:
        seats = set(counts) | miss | anchors
        depth = 1
    elif style == 4:
        seats = returns | thin | miss | anchors | {v for v in hidden if value[v] > 0}
        depth = 2
    else:
        seats = set(m.G)
        depth = 0
    if step >= 6 and style < 4:
        primary = sorted(seats)
        rng.shuffle(primary)
        seats = set(primary[: max(7, len(primary) // 3)]) | anchors | miss
    for _ in range(depth):
        seats.update({v for u in seats for v in m.G[u]})
    # Keep the whole physical portal instruction, including the squares on
    # which it depends. The two pad endpoints are never optional services.
    return seats - set(m.portals)


def trail_model(
    base, paths, region, *, seed, seconds, exact=False, caps=True, workers=1
):
    """Solve a multiple-circuit problem with one scarce slot per fresh cell."""
    m = base.mm
    mdl = cp.CpModel()
    walk = base.eng._bagua_move_occ
    rho = Fraction(m.marginal_ev_cutoff).limit_denominator(100000)
    budget = remaining_food(base)
    old = base.s.occupied_tiles
    caps0 = capacity(base, paths)
    region = set(region) - set(m.portals)
    original = {}
    starts = {}
    at = defaultdict(list)
    cell = [None]
    qty = [0]
    swaps = {}
    edges = {}
    copies = defaultdict(list)
    optional = {}
    fixed = set(old)
    rng = Random(seed)

    def node(v, units=0, *, source=False):
        i = len(cell)
        cell.append(v)
        qty.append(units)
        if not source:
            at[v].append(i)
        return i

    def cost(v):
        return int(m.d.occupy_action_cost(m.d.tiles[v]).get("value") or 0)

    def arc(i, j):
        if (i, j) not in edges:
            edges[i, j] = mdl.new_bool_var("")
        return edges[i, j]

    def single(v):
        i = node(v, cost(v) if v not in old and not copies[v] else 0)
        copies[v].append(i)
        optional[i] = arc(i, i)
        return i

    def own(t, path):
        # Represent a long chain by a mandatory edge between two physical
        # ports. Both endpoints are present. No copy of its interior is made.
        load = sum(cost(v) for v in set(path) - fixed)
        fixed.update(path)
        i = node(path[0], load)
        original[t].append(i)
        if len(path) > 1:
            j = node(path[-1])
            original[t].append(j)
            if set(path).intersection(m.portals):
                mdl.add(arc(i, j) == 1)
                mdl.add(arc(j, i) == 0)
            else:
                mdl.add_exactly_one(arc(i, j), arc(j, i))
            swaps[i, j] = tuple(path[1:-1])
            swaps[j, i] = tuple(reversed(path[1:-1]))

    prefix = {}
    for t, path in paths.items():
        k = 1
        while k < len(path) and path[k] in m.portals:
            k += 1
        prefix[t] = tuple(path[:k])
        fixed.update(prefix[t])
        i = starts[t] = node(path[k - 1], source=True)
        mdl.add(arc(0, i) == 1)
        original[t] = [i]
        while k < len(path):
            v = path[k]
            if v in region:
                original[t].append(single(v))
                k += 1
                continue
            j = k + 1
            while j < len(path) and path[j] not in region:
                j += 1
            own(t, path[k:j])
            k = j

    hot = {v for v in region if len(copies.get(v, ())) >= 2}
    warm = set()
    for p in original.values():
        warm.update(pairwise([0, *p, 0]))

    used = set(copies)
    cost_terms = []
    margins = []
    gains = []
    units = 0
    for v in sorted(region):
        # A paid visit to old land is needed at a crossing. Most interior
        # cells have many substitutes so one visit there suffices.
        while len(copies[v]) < 1:
            single(v)
        if len(copies[v]) == 1 and v not in old:
            free = sum(u not in old and u not in m.portals for u in m.G[v])
            if (
                free <= 2
                or hot.intersection(m.G[v])
                or (v in used and rng.random() < 0.07)
            ):
                single(v)
        ids = copies[v]
        for a, b in pairwise(ids):
            mdl.add_implication(optional[a], optional[b])
        for k, i in enumerate(ids):
            first = not k and v not in old
            cash = int(m.post_cost[v]) if first else walk
            exp = int(m.base_exp[v]) if first else 0

            units += 1
            cost_terms.append((i, cash, exp))
            if first and v in used and m.ev_ratio[v] > m.marginal_ev_cutoff + 0.044:
                mdl.add(optional[i] == 0)

    picked = {i for i, j in warm if i}
    cash_change = []
    for i, cash, exp in cost_terms:
        change = (0 if i in picked else 1) - optional[i]
        cash_change.append(cash * change)
        gains.append(exp * change)
        margins.append((exp * rho.denominator - cash * rho.numerator) * change)
    slack = budget - projected_cost(base, paths)
    mdl.add(sum(cash_change) <= max(0, slack))
    if exact:
        # Search exact integer gains only when the input already spends the
        # budget. Otherwise the marginal objective preserves fill options.
        mdl.maximize(sum(gains) * 100000 - sum(cash_change))
    else:
        mdl.maximize(sum(margins))

    for i, u in enumerate(cell[1:], 1):
        arc(i, 0)
        for v in m.G[u]:
            for j in at.get(v, ()):
                arc(i, j)
    if any(e not in edges for e in warm):
        return None, {"reason": "unrepresented physical edge"}
    mdl.add_multiple_circuit([(i, j, x) for (i, j), x in edges.items()])
    for (i, j), x in edges.items():
        mdl.add_hint(x, int((i, j) in warm or (i == j and i not in picked)))
    if caps:
        level = {}
        limits = {t: max(caps0[t], sum(qty[i] for i in original[t])) for t in original}
        value = {}
        for t, p in original.items():
            left = limits[t]
            level[starts[t]] = left
            for i in p:
                left -= qty[i]
                value[i] = left
        for i in range(1, len(cell)):
            if i not in level:
                level[i] = mdl.new_int_var(0, max(limits.values()), "")
                mdl.add_hint(level[i], value.get(i, 0))
        for (i, j), x in edges.items():
            if i and j and i != j:
                mdl.add(level[j] + qty[j] <= level[i]).only_enforce_if(x)
    engine = cp.CpSolver()
    param = engine.parameters
    param.num_workers = workers
    param.max_time_in_seconds = seconds
    param.random_seed = seed % 2000000000
    param.linearization_level = 2
    param.cp_model_presolve = False
    param.symmetry_level = 0
    status = engine.solve(mdl)
    info = {
        "nodes": len(cell) - 1,
        "arcs": len(edges),
        "decisions": units,
        "caps": caps,
        "exact": exact,
        "status": engine.status_name(status),
        "sec": round(engine.wall_time, 3),
    }
    if status == cp.MODEL_INVALID:
        raise ValueError("Invalid open circuit: " + mdl.validate())
    if status not in (cp.FEASIBLE, cp.OPTIMAL):
        return None, info
    nxt = {i: j for (i, j), x in edges.items() if i and engine.value(x) and i != j}
    tours = {}
    for t, i in starts.items():
        p = tours[t] = list(prefix[t])
        while i:
            j = nxt.pop(i)
            if j:
                p.extend(swaps.get((i, j), ()))
                p.append(cell[j])
            i = j
    if nxt:
        raise RuntimeError("Disconnected route emitted by multiple circuit constraint")
    for t, p in tours.items():
        if p[0] != paths[t][0] or any(
            v not in m.G[u] and m.portals.get(u) != v for u, v in pairwise(p)
        ):
            raise RuntimeError("Nonphysical segment")
    info["objective"] = round(engine.objective_value, 3)
    change = projected_cost(base, tours) - projected_cost(base, paths)
    if change != engine.value(sum(cash_change)):
        raise RuntimeError("Inconsistent billing after chain expansion")
    return tours, info


def sweep(base, *, seed, toll, seconds, log):
    """Make a new sweep and redesign the approaches and paid crossings."""
    from solver.alternative.fourth import sweep as route

    start = perf_counter()
    target = start + seconds
    first_seconds = max(30, min(seconds * 0.32, 169))
    r, data = route(base, seed=seed, toll=toll, seconds=first_seconds, log=log)
    paths = realized_trails(base, r)
    if not paths:
        return r, data
    rng = Random(seed + 911)
    best = report(base, paths)
    log("open initial", best)
    records = []
    step = 0
    while perf_counter() < target - 10 or not records:
        region = fringe(base, paths, rng, step)
        cap = step % 3 != 2
        limit = max(
            3, min(target - perf_counter() - 5, 22 if len(region) < 500 else 38)
        )
        exact = step % 4 == 1 and best["food"] <= 180
        result, note = trail_model(
            base,
            paths,
            region,
            seed=rng.randrange(10000000),
            seconds=limit,
            exact=exact,
            caps=cap,
        )
        note.update(step=step, active=len(region))
        records.append(note)
        step += 1
        if result is not None:
            rank = report(base, result)
            note["geometry"] = rank
            if (
                rank["value"] >= best["value"] - 0.01
                and min(rank["room"].values()) >= -2
            ) and result != paths:
                r, observed = dispatch(base, r, result, seed + step, log, hard=True)
                note["live"] = observed
                if observed.get("promoted"):
                    paths = realized_trails(base, r) or result
                    best = report(base, paths)
                elif rank["value"] >= best["value"]:
                    paths, best = result, rank
        log("open circuit", note)
        if len(records) > 35:
            break
    data.update(
        arches=records, seconds=round(perf_counter() - start, 3), score=r.pure_exp()
    )
    return r, data
