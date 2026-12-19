"""Change the early camp branches, supply corridors and final roads in one pass."""

from __future__ import annotations

from time import perf_counter


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.alternating import sweep as weave
    from solver.sweep.sweep_pricing import realized_trails

    if not hasattr(base, "_live_stages") or not hasattr(base, "_post_airlift"):
        raise ValueError("A full campaign needs a current camp and airlift solution")
    start = perf_counter()
    result, desc = weave(
        base, seed=seed, toll=toll, seconds=max(176, min(306, seconds * 0.39)), log=log
    )
    if not realized_trails(base, result):
        return result, desc
    from solver.alternative.road_union import improve

    winner, records = improve(base, result, seed, start + seconds, log)
    desc.update(
        allroads=records,
        score=winner.pure_exp(),
        seconds=round(perf_counter() - start, 3),
    )
    return winner, desc
