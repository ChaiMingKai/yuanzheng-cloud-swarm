"""Test quitting a depleted island altogether, and reserving a spare crew.

A late return to two isolated merchants can cost more than their combined
surplus. Build a complete walk on one component, then permit extra visits
by any party with room in its schedule. The unmodified engine decides the
final result. The geometric proxies have no role in score acceptance.
"""

from __future__ import annotations

from solver.macro.wings import net_positive_high_tiles
from solver.sweep.budget import trade_ears
from solver.sweep.corridors import smooth_trails
from solver.sweep.factor import factor_paths
from solver.sweep.global_milp import remaining_food
from solver.sweep.metric import metric_trails
from solver.sweep.polish import _v11_surplus_ear_exchange
from solver.sweep.region import improve_regions
from solver.sweep.replay import polish
from solver.sweep.splice import splice_regions
from solver.sweep.stitch import balance_budget, replay_ordered, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails, refit_sweep


def mainland_cover(base, *, seed, seconds, pruned=True):
    m = base.mm
    roots = {m.mg.component_of[t.tile_id] for t in base.s.teams if t.unlocked}
    if len(roots) != 1:
        raise ValueError("All active crews must be in one component")
    area = m.comp_nodes[next(iter(roots))]
    owned = base.s.occupied_tiles
    high = net_positive_high_tiles(m, occupied=owned) - owned
    targets = high & area
    if not targets:
        raise ValueError("No productive mainland targets")
    graph = m.G.subgraph(area)
    weight = {
        u: -base.eng._bagua_move_occ
        if u in owned
        else -max(0.25, 1.3 + m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        for u in area
    }
    pieces, info = factor_paths(graph, weight, targets, time_limit=seconds, seed=seed)
    if pruned:
        pieces = [[v for v in path if v in targets] for path in pieces]
        pieces = [p for p in pieces if p]
    return pieces, {
        "omitted": sorted(high - area),
        "required": len(targets),
        "pieces": len(pieces),
        "factor_seconds": round(info["elapsed_s"], 3),
    }


def dispatch_cover(base, pieces, *, seed, toll=2.0, exchanges=1, log=None):
    """Turn disconnected proposals into legal schedules using the shared food pool."""
    trails, metric = metric_trails(
        base, pieces, seed=seed, toll=toll, open_routes=True, three_opt=28
    )
    if log:
        log("loads", metric["sweep_loads"])
    return dispatch_trails(base, trails, seed=seed, exchanges=exchanges, log=log)


def dispatch_trails(base, trails, *, seed, exchanges=1, log=None, refit=True):
    """Polish physical walks while keeping an optional split across islands."""
    m = base.mm
    smooth_trails(base, trails, seed=seed, reserve=500, passes=5)
    improve_regions(base, trails, attempts=16, seed=seed, reserve=500)
    splice_regions(base, trails, attempts=16, seed=seed, reserve=500)
    smooth_trails(base, trails, seed=seed + 17, reserve=500, passes=3)
    if refit:
        trails = refit_sweep(base, trails, seed, 2)
    splice_regions(base, trails, attempts=12, seed=seed + 31, reserve=500)
    improve_regions(base, trails, attempts=12, seed=seed + 41, reserve=500)
    info = balance_budget(base, trails, reserve=480, respect_ap=True)
    if log:
        log("budget", info)

    def play(paths):
        live = base.clone()
        replay_ordered(live, paths)
        return live

    def finish(live):
        if not live.eng.season_over(live.s):
            polish(live, variant=seed)
        live.close_remaining_days()
        return live

    def rank(live):
        return live.pure_exp(), -live.total_otm, -live.s.food

    def offers(paths, slack, room, deep):
        fresh = set(m.merchants) - base.s.occupied_tiles
        fresh.difference_update(u for p in paths.values() for u in p)
        for offset in (0, 16):
            choice, _ = trade_ears(
                base,
                paths,
                slack - offset,
                seconds=4.0,
                extra_ap=room,
                depth=6 if not offset else 0,
                windows=110 if deep else 0,
            )
            if choice:
                yield choice
        choice, _ = _v11_surplus_ear_exchange(
            base, paths, slack, seconds=5.0, extra_ap=room, bonus_merchants=fresh
        )
        if choice:
            yield choice

    live = play(trails)
    slack = min(remaining_food(live), remaining_food(base) - info["scheduled_cost"])
    best = finish(live)
    room = sweep_ap_room(base, trails)
    for trial in offers(trails, slack, room, False):
        candidate = finish(play(trial))
        if rank(candidate) > rank(best):
            best = candidate
    for _ in range(exchanges):
        actual = realized_trails(base, best)
        if actual is None:
            break
        incumbent = rank(best)
        room = {t.team_id: best.team_ap_avail(t.team_id) for t in best.s.teams}
        for trial in offers(actual, best.s.food, room, True):
            candidate = finish(play(trial))
            if rank(candidate) > rank(best):
                best = candidate
        if rank(best) == incumbent:
            break
    return best
