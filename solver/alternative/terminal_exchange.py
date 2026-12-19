"""Discrete end-of-season packing on the physical walks of a live candidate."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter

from solver.alternative.floating_supply import (
    mobile_towers,
    ration,
    replay_supply,
    shared_claims,
    tariff,
)
from solver.alternative.paid import apply_changes, generate
from solver.core.economic_ledger import rate
from solver.sweep.stitch import replay_ordered, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def substitutions(base, paths, *, claims=None):
    """Price splices by first claim, including the toll on a return branch."""
    m = base.mm
    count = Counter(u for p in paths.values() for u in p[1:])
    old = base.s.occupied_tiles
    num, den = rate(m)
    removable = {
        u
        for u in count
        if u not in old
        and m.d.tiles[u].type in (201, 203, 303)
        and u not in m.badge_set
        and u not in m.wm_super_targets
        and den * m.base_exp[u] <= num * m.post_cost[u] + den * 2
    }
    protected = (
        set(dict(m.supply_towers + m.wm_towers + m.swift_towers))
        | set(m.camps)
        | set(m.badge_set)
        | set(m.wm_super_targets)
    )
    choices = generate(base, paths, radius=22, depth=7, flip=True, terminal=True)
    if mobile_towers(base, paths):
        choices = tariff(base, paths, choices, claims=claims)
    for p in choices:
        if not protected.isdisjoint(p.changed):
            continue
        lost = Counter(paths[p.team][p.start + 1 : p.stop])
        lost.subtract(p.inner)
        removed = {
            u for u, n in lost.items() if u not in old and n > 0 and n == count[u]
        }
        if len(removed) > 18:
            continue
        # A stranded shop can cost more in low-grade approaches and
        # repeats than its surplus. Sell it only with a net-saving detour.
        exceptions = removed - removable
        if exceptions and (
            not exceptions <= set(m.merchants) or p.exp * den <= p.food * num
        ):
            continue
        yield p, len(removed)


def pack(options, food, room, *, deadline, forbidden=()):
    """Maximize integral EXP then minimize spend, with one owner per edit."""
    from solver.alternative.fourth import cp

    if not options or perf_counter() >= deadline:
        return ()
    model = cp.CpModel()
    x = [model.new_bool_var("") for _ in options]
    slots = defaultdict(list)
    cost, value, actions, removed = [], [], defaultdict(list), []
    for i, (p, n) in enumerate(options):
        for u in p.changed:
            slots[("tile", u)].append(x[i])
        for j in range(p.start, p.stop):
            slots[(p.team, j)].append(x[i])
        cost.append(p.food * x[i])
        value.append(p.exp * x[i])
        actions[p.team].append(p.ap * x[i])
        removed.append(n * x[i])
    for group in slots.values():
        if len(group) > 1:
            model.add_at_most_one(group)
    for t, use in actions.items():
        model.add(sum(use) <= max(0, room[t]))
    model.add(sum(removed) <= 18)
    model.add(sum(cost) <= food)
    model.add(sum(value) >= 0)
    for ids in forbidden:
        # Exclude just the rejected pack. An added detour can make an
        # otherwise invalid combination legal under the live calendar.
        chosen = set(ids)
        model.add_bool_or(
            [bit.Not() if i in chosen else bit for i, bit in enumerate(x)]
        )
    scale = 1 + food + sum(max(0, -p.food) for p, _ in options)
    model.maximize(scale * sum(value) - sum(cost))
    solver = cp.CpSolver()
    solver.parameters.num_workers = int(__import__("os").environ.get("SOLVER_CP_WORKERS", "1"))
    # Thousands of overlapping edge cliques can consume the entire short
    # solve in probing. Give the food and action rows an LP relaxation early.
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.max_presolve_iterations = 1
    solver.parameters.symmetry_level = 0
    solver.parameters.linearization_level = 2
    solver.parameters.max_time_in_seconds = min(2.0, deadline - perf_counter())
    if solver.parameters.max_time_in_seconds <= 0:
        return ()
    if (
        solver.solve(model) not in (cp.OPTIMAL, cp.FEASIBLE)
        or solver.objective_value <= 0
    ):
        return ()
    return tuple(i for i, v in enumerate(x) if solver.value(v))


def rank(s):
    return s.pure_exp(), s.s.food, -s.total_otm


def exchange(base, champion, *, deadline, log):
    """Replay a replacement against the identical generated campaign prefix."""
    base = getattr(champion, "_repair_base", base)
    history = []
    if champion.lines[: len(base.lines)] != base.lines:
        return champion, [{"skip": "changed prefix"}]
    while perf_counter() + 0.5 < deadline:
        paths = realized_trails(base, champion)
        if not paths:
            break
        mobile = mobile_towers(base, paths)
        claims = shared_claims(base, paths, champion) if mobile else None
        if mobile:
            credit, _ = ration(base.mm, base.s.occupied_tiles, paths, claims=claims)
        options = list(substitutions(base, paths, claims=claims))
        room = sweep_ap_room(base, paths)
        rejected = []
        while len(rejected) < 5 and perf_counter() + 0.4 < deadline:
            ids = pack(
                options, champion.s.food, room, deadline=deadline, forbidden=rejected
            )
            if not ids or perf_counter() + 0.25 >= deadline:
                return champion, history
            chosen = [options[i][0] for i in ids]
            planned = apply_changes(paths, chosen)
            if mobile:
                savings, spans = ration(
                    base.mm, base.s.occupied_tiles, planned, claims=claims
                )
                trial, stats = replay_supply(
                    base, planned, len(history), savings, spans, claims=claims
                )
            else:
                trial = base.clone()
                stats = replay_ordered(trial, planned)
                trial.close_remaining_days()
            accepted = not any(stats["remaining_steps"]) and rank(trial) > rank(
                champion
            )
            added = trial.s.occupied_tiles - champion.s.occupied_tiles
            types = Counter(
                (base.mm.d.tiles[u].type, base.mm.d.tiles[u].level) for u in added
            )
            step = {
                "choices": len(options),
                "selected": len(ids),
                "accepted": accepted,
                "removed": sum(options[i][1] for i in ids),
                "planned_food": sum(p.food for p in chosen),
                "planned_exp": sum(p.exp for p in chosen),
                "pending": stats["remaining_steps"],
                "new_by_type_level": [
                    [kind, level, n] for (kind, level), n in sorted(types.items())
                ],
                "gain": trial.pure_exp() - champion.pure_exp(),
                "food": trial.s.food,
                "paid": trial.total_otm - champion.total_otm,
            }
            if mobile:
                step.update(
                    before=credit,
                    credits=savings,
                    actual=trial.supply_saved - base.supply_saved,
                )
            history.append(step)
            log("terminal exchange", step)
            if accepted:
                trial._repair_base = base
                champion = trial
                break
            rejected.append(ids)
        else:
            break
    return champion, history
