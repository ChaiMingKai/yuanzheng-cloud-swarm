"""Reconsider every paid crossing and every endpoint on the physical map.

First build a live deployment, then optimize undirected walks. A disconnected
edge solution has no game value. Only rooted, unpacked and executed paths
can replace a complete incumbent. No file or old path is an input.
"""

from __future__ import annotations

from time import perf_counter


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.alternating import sweep as weave
    from solver.sweep.sweep_pricing import realized_trails

    started = perf_counter()
    trial, info = weave(
        base, seed=seed, toll=toll, seconds=max(132, min(305, seconds * 0.47)), log=log
    )
    paths = realized_trails(base, trial)
    if not paths:
        return trial, info
    from solver.alternative.undirected import optimize

    best, records = optimize(base, trial, paths, seed, started + seconds, log)
    info.update(
        lattice=records,
        score=best.pure_exp(),
        seconds=round(perf_counter() - started, 3),
    )
    return best, info


def portfolio(base, *, seed, toll, seconds, log):
    """Combine disjoint changes which have different signed resource impacts."""
    from solver.alternative.alternating import sweep as weave
    from solver.sweep.sweep_pricing import realized_trails

    started = perf_counter()
    trial, info = weave(
        base, seed=seed, toll=toll, seconds=max(170, min(353, seconds * 0.51)), log=log
    )
    paths = realized_trails(base, trial)
    if not paths:
        return trial, info
    from solver.alternative.patch_bank import pool

    best, records = pool(base, trial, paths, seed, started + seconds, log)
    info.update(
        portfolio=records,
        score=best.pure_exp(),
        seconds=round(perf_counter() - started, 3),
    )
    return best, info
