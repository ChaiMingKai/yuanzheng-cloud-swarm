"""Reopen terminal commitments to fixed portals and balance the food again.

A two-cell crossing may have been planned for an expansion that was later
moved elsewhere. A terminal hop without any remaining job can use up the
price of an ordinary upgrade. Re-evaluate the entire set of substitutions
with the saved food and the actual AP of all crews.
"""

from __future__ import annotations

from itertools import combinations

from solver.alternative.paid import apply_changes, choose, generate
from solver.sweep.global_milp import remaining_food
from solver.sweep.replay import polish
from solver.sweep.stitch import projected_cost, replay_ordered, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def departures(m, paths, limit=12):
    """Return each open path and its longest unproductive final crossing."""
    for t, p in paths.items():
        for i in range(len(p) - 1, max(0, len(p) - limit - 1), -1):
            if m.portals.get(p[i - 1]) == p[i]:
                yield t, max(1, i - 1)
                break


def recover(base, incumbent, seed, log):
    paths = realized_trails(base, incumbent)
    if not paths:
        return incumbent, []
    exits = list(departures(base.mm, paths))
    records = []
    winner = incumbent
    for n in range(1, len(exits) + 1):
        for choice in combinations(exits, n):
            trial = {t: p.copy() for t, p in paths.items()}
            for t, k in choice:
                trial[t] = trial[t][:k]
            available = remaining_food(base) - projected_cost(base, trial)
            actions = sweep_ap_room(base, trial)
            if available < 0:
                continue
            move = generate(base, trial, radius=26, depth=8, flip=True)
            selected = choose(move, available, actions, 6.0)
            replacement = apply_changes(trial, selected)
            live = base.clone()
            stats = replay_ordered(live, replacement)
            if not live.eng.season_over(live.s):
                polish(live, variant=seed)
            live.close_remaining_days()
            gain = live.pure_exp() - incumbent.pure_exp()
            line = {
                "crew": [t for t, _ in choice],
                "available": available,
                "reassigned": len(selected),
                "gain": gain,
                "unfinished": stats["remaining_steps"],
            }
            records.append(line)
            log("terminal", line)
            if (live.pure_exp(), -live.total_otm) > (
                winner.pure_exp(),
                -winner.total_otm,
            ):
                winner = live
    return winner, records
