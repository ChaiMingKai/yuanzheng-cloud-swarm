"""Long neighborhood search with variable prices on physical visits.

Use a changing reserve to sell marginal cells in one region and buy them
elsewhere. Occasional paid revisits are explicit extra visits. An excursion
may replace many different walks before the combined result is evaluated.
"""

from __future__ import annotations

from collections import Counter
from random import Random
from time import perf_counter

import networkx as nx

from solver.alternative.full_walk import Campaign
from solver.alternative.recombine import value


def perturbations(grid, paths, rng, step):
    """Change just the exploration objective. Every realized gain is unweighted."""
    m = grid.base.mm
    old = grid.base.s.occupied_tiles
    count = Counter(u for p in paths.values() for u in p[1:])
    rho = m.marginal_ev_cutoff
    reward = {u: m.base_exp[u] / rho - m.post_cost[u] for u in m.G if u not in old}
    trouble = {
        v for v, n in count.items() if n > 1 or v in old or reward.get(v, 0.0) < -0.01
    }
    trouble.update(
        v
        for v, r in reward.items()
        if r > 0.01 and v not in count and any(u in count for u in m.G[v])
    )
    trouble -= set(m.portals)
    target = {}
    if step % 4 == 0:
        # Charge a different price for duplicate claims in sparse corridors.
        for u in trouble:
            if u in count and (count[u] > 1 or u in old):
                target[u, True] = -rng.uniform(5.0, 31.0)
            elif u not in count:
                target[u, False] = rng.uniform(3.0, 12.0)
        return target
    if not trouble:
        return target
    cells = sorted(trouble)
    centers = rng.sample(cells, min(len(cells), rng.randint(2, 8)))
    dist = {
        v: min(int(grid.dist[grid.ix[v], grid.ix[c]]) for c in centers)
        for v in grid.nodes
    }
    for u in grid.nodes:
        if u in m.portals:
            continue
        paid = u in old or count[u] >= 2
        if dist[u] > 6:
            if (
                not paid
                and reward.get(u, 0.0) < 0.001
                and count[u]
                and rng.random() < 0.12
            ):
                target[u, False] = rng.uniform(-5.5, -0.45)
            continue
        if u in centers:
            if paid:
                target[u, True] = -rng.uniform(13.0, 37.0)
            elif u in count:
                target[u, False] = -rng.uniform(10.0, 30.0)
            else:
                target[u, False] = rng.uniform(12.0, 28.0)
        elif step % 4 == 1:
            # Encourage moving two paths between distant parts of the same region.
            if paid:
                target[u, True] = -rng.uniform(1.0, 12.0)
            elif reward.get(u, 0.0) < 8.0:
                target[u, False] = rng.uniform(-5.0, 6.0)
        elif step % 4 == 2:
            if not paid:
                target[u, False] = (
                    rng.uniform(-6.0, 6.0) if count[u] else rng.uniform(0.0, 9.0)
                )
            target[u, True] = rng.uniform(0.0, 5.0)
        elif not paid and reward.get(u, 0.0) < 14.5:
            target[u, False] = (
                rng.uniform(-7.0, 2.0) if count[u] else rng.uniform(2.0, 9.0)
            )
    return target


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.fourth import sweep as route
    from solver.alternative.fourth_circuit import dispatch
    from solver.sweep.global_milp import remaining_food
    from solver.sweep.stitch import projected_cost

    start = perf_counter()
    deadline = start + seconds
    rng = Random(seed + 4567)
    r, summary = route(
        base, seed=seed, toll=toll, seconds=max(90, min(163, 0.34 * seconds)), log=log
    )
    try:
        state = Campaign(base, r)
    except (ValueError, nx.NetworkXNoPath) as exc:
        log("no joint solution", str(exc))
        return r, summary
    model = state.grid
    pool = []
    best = state.initial
    reference = value(model.base, best)
    record = reference
    metrics = []
    attempts = 0
    known = set()
    offer = None
    hidden = 0
    for j in range(210):
        if j and perf_counter() > deadline - 4:
            break
        begin = perf_counter()
        current = (
            best if not pool or j % 5 == 0 else rng.choice(pool[: min(6, len(pool))])[1]
        )
        hot = (j - 1) % 6
        steps = []
        initial = value(model.base, current)
        state.window = (0, 1, 0, 0, 1, 2)[hot]
        state.reserve = (0, 2, 4, 0, 5, 3)[hot]
        if j:
            bias = perturbations(model, current, rng, j)
            leftover = (1040, 440, 2080, 198, 0, 870)[hot]
            if hot == 3:
                bias = None
            proposal, stats = model.optimize(
                current,
                rng.randrange(1000000000),
                iterations=24000 if hot != 3 else 49000,
                heat=(4.0, 5.0, 2.2, 7.0, 2.7, 6.8)[hot],
                policy=state.policy,
                reserve=leftover,
                adjust=bias,
                reuse=(0.045, 0.2, 0.12, 0.18, 0.0, 0.24)[hot],
            )
            steps.append(stats["gain"])
            if stats["gain"] > -150:
                current = proposal
        for k in range(1 if not j or hot == 3 else 2):
            trial, stats = model.optimize(
                current,
                rng.randrange(1000000000),
                iterations=30000 if not j else 59000 if k or hot == 3 else 32000,
                heat=0.15
                if not j
                else (rng.uniform(0.0, 1.75) if k else rng.uniform(2.2, 4.8)),
                reuse=0.0 if k or not j else rng.uniform(0.005, 0.085),
                policy=state.policy,
            )
            current = trial
            steps.append(stats["gain"])
        rank = value(model.base, current)
        meta = {
            "step": j,
            "round": steps,
            "gain": round(rank - initial, 3),
            "delta": round(rank - reference, 3),
            "food": stats["slack"],
            "last": stats["last"],
            "depth": stats["depth"],
        }
        if rank > record - 55:
            sig = (
                tuple(len(p) for p in current.values()),
                round(rank, 3),
                stats["slack"],
            )
            if sig not in known:
                known.add(sig)
                pool.append((rank, current))
                pool = sorted(pool, key=lambda p: -p[0])[:16]
            if rank > record + 0.01:
                record, best = rank, current
            if rank >= record - 13.0 and (not offer or rank > offer[0] or j % 4 == 3):
                offer = rank, current
        if offer and (
            hidden >= 3
            or j < 2
            or record > reference + 8
            or perf_counter() > deadline - 13
        ):
            _, candidate = offer
            offer = None
            hidden = 0
            attempts += 1
            try:
                zpair, why = state.release(candidate, alternate=attempts % 7 == 6)
                if zpair:
                    z, trails = zpair
                    reserve = remaining_food(z) - projected_cost(z, trails)
                    meta.update(
                        day=z.s.day,
                        camp=z.camp_food_gained,
                        paid=z.total_otm,
                        supply=z.supply_saved,
                        room=reserve,
                    )
                    if reserve >= -750:
                        r, detail = dispatch(
                            z, r, trails, seed + 43 * j, log, hard=True
                        )
                        meta["live"] = detail
                        if detail.get("promoted"):
                            reference = value(model.base, candidate)
                            best = candidate
                            record = reference
                else:
                    meta["ignored"] = why
            except ValueError as error:
                meta["ignored"] = str(error)
        hidden += 1
        meta["time"] = round(perf_counter() - begin, 3)
        metrics.append(meta)
        if j % 4 == 0 or "live" in meta or "ignored" in meta:
            log("adaptive", meta)
    summary.update(
        steps=metrics,
        attempts=attempts,
        score=r.pure_exp(),
        seconds=round(perf_counter() - start, 3),
    )
    return r, summary
