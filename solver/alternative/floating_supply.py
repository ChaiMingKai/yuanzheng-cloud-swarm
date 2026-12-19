"""Optimise the full area after the airlift, including mobile supply charges.

The tower approach, ownership and all individual charge targets can change.
A second optimisation prices simultaneously chosen substitutions. It uses
the actual remainder of grain *after* the bonuses, not an estimate at launch.
"""

from __future__ import annotations

from random import Random
from time import perf_counter

from solver.alternative.alternating import Grid
from solver.alternative.paid import apply_changes, choose, generate
from solver.alternative.recombine import materialize, value
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def team_supply(source, team_id):
    getter = getattr(getattr(source, "s", None), "team", None)
    if getter is None:
        return 0
    team = getter(team_id)
    return sum(
        b.remaining
        for b in getattr(team, "strategic_buffs", ())
        if b.kind == "兵粮"
    )


def initial_supply(source, paths):
    return {t: team_supply(source, t) for t in paths}


def mobile_towers(source, paths):
    """Only first claims in the editable walks can create new credits."""
    pending = dict(getattr(source.mm, "supply_towers", ())).keys() - source.s.occupied_tiles
    if not pending:
        return set()
    return pending.intersection(u for path in paths.values() for u in path[1:])


def has_active_supply(source, paths):
    return bool(mobile_towers(source, paths)) or any(
        team_supply(source, t) for t in paths
    )


def reopen_supply(base, result):
    """Expose this launch's original airlift when no changed prefix won."""
    if getattr(result, "_repair_base", base) is not base:
        return
    plane = getattr(base, "_post_airlift", None)
    if (
        plane is None
        or plane.s.teleport_scrolls
        or result.lines[: len(plane.lines)] != plane.lines
    ):
        return
    paths = realized_trails(plane, result)
    if paths and mobile_towers(plane, paths):
        result._repair_base = plane


def shared_claims(source, paths, incumbent=None):
    """Keep the actual claimant on crossings in this generated calendar."""
    first, shared = {}, {}
    for t, path in paths.items():
        for u in set(path[1:]) - source.s.occupied_tiles:
            if u in first:
                shared[u] = first[u]
            else:
                first[u] = t
    if incumbent is not None and shared:
        for line in incumbent.lines[len(source.lines) :]:
            fields = line.split()
            if fields and fields[0] in ("OCCUPY", "TRADE", "TRAIN"):
                u = int(fields[2])
                if u in shared:
                    shared[u] = int(fields[1][1:])
    return shared


def ration(m, owned, paths, *, claims=None, initial=None):
    """Use first visits and record intervals where changing a leg affects supply."""
    paid = set(owned)
    towers = dict(m.supply_towers)
    portals = getattr(m, "portals", {})
    savings = 0
    spans = {}
    for t, path in paths.items():
        n = int(initial.get(t, 0)) if initial else 0
        head = 0
        marks = []
        for i, u in enumerate(path[1:], 1):
            if portals.get(path[i-1]) == u:
                paid.add(u)
                if n:
                    n -= 1
                    if not n:
                        marks.append((head, i))
                continue
            if u in paid:
                continue
            if claims and u in claims and claims[u] != t:
                # A splice can drop the previous owner's only arrival.
                if u in paths[claims[u]][1:]:
                    continue
            paid.add(u)
            if n:
                n -= 1
                savings += m.supply_save[u]
                if not n:
                    marks.append((head, i))
            if u in towers:
                if not n:
                    head = i
                n += towers[u]
        if n:
            marks.append((head, len(path)))
        spans[t] = marks
    return savings, spans


def tariff(source, paths, choices, *, claims=None):
    """Reprice an edited charge interval and avoid double selling that saving."""
    m = source.mm
    old = source.s.occupied_tiles
    init = initial_supply(source, paths)
    if not any(init.values()):
        init = None
    baseline, blocks = ration(m, old, paths, claims=claims, initial=init)
    towers = dict(m.supply_towers)
    # Deleting a first visit elsewhere can turn a revisit inside a window
    # into a paid claim. Those edits compete for the same charge as well.
    windows = {}
    for t, spans in blocks.items():
        for i, (a, b) in enumerate(spans):
            for u in paths[t][a : b + 1]:
                if u not in old:
                    windows.setdefault(u, set()).add(("tower", t, i))
    for p in choices:
        if any(u in towers for u in p.changed):
            continue
        events = {
            ("tower", p.team, i)
            for i, (a, b) in enumerate(blocks[p.team])
            if p.start < b and p.stop > a
        }
        for u in p.changed:
            if u in windows:
                events.update(windows[u])
        if events:
            new = apply_changes(paths, [p])
            saving, _ = ration(m, old, new, claims=claims, initial=init)
            p = p._replace(
                food=p.food + baseline - saving, changed=(*p.changed, *sorted(events))
            )
        yield p


def replay_supply(source, paths, seed, credit, spans, *, claims=None):
    """Retry disputed charged crossings only when normal dispatch lost credit."""
    final, stats = materialize(source, paths, seed)
    if final.supply_saved - source.supply_saved >= credit:
        return final, stats
    active = {
        u for t, marks in spans.items() for a, b in marks for u in paths[t][a : b + 1]
    }
    reserved = {}
    for u, t in shared_claims(source, paths).items():
        if u not in active:
            continue
        owner = claims.get(u, t) if claims else t
        reserved[u] = owner if u in paths[owner][1:] else t
    if reserved:
        other, report = materialize(source, paths, seed, first_claims=reserved)
        if not any(report["remaining_steps"]) and (
            other.pure_exp(), other.s.food, -other.total_otm
        ) > (final.pure_exp(), final.s.food, -final.total_otm):
            return other, report
    return final, stats


def repair(source, paths, seed, *, seconds=3.8, claims=None):
    bonus, _ = ration(source.mm, source.s.occupied_tiles, paths, claims=claims)
    money = remaining_food(source) - projected_cost(source, paths) + bonus
    room = sweep_ap_room(source, paths)
    pool = generate(source, paths, radius=30, depth=8, flip=True)
    options = list(tariff(source, paths, pool, claims=claims))
    chosen = choose(options, money, room, seconds=seconds)
    trial = apply_changes(paths, chosen)
    current, spans = ration(source.mm, source.s.occupied_tiles, trial, claims=claims)
    balance = remaining_food(source) - projected_cost(source, trial) + current
    result = {
        "credits": current,
        "slack": balance,
        "patches": len(chosen),
        "edits": len(options),
        "exp": sum(p.exp for p in chosen),
    }
    if balance < -56:
        return None, result
    try:
        final, stats = replay_supply(source, trial, seed, current, spans, claims=claims)
    except ValueError as e:
        result["error"] = str(e)
        return None, result
    result.update(
        actual=final.supply_saved - source.supply_saved,
        pure=final.pure_exp(),
        food=final.s.food,
        otm=final.total_otm,
        pending=stats["remaining_steps"],
    )
    return final, result


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.alternating import sweep as weave

    start = perf_counter()
    incumbent, report = weave(
        base, seed=seed, toll=toll, seconds=max(168, min(388, seconds * 0.44)), log=log
    )
    if not hasattr(base, "_post_airlift"):
        return incumbent, report
    source = base._post_airlift
    if not incumbent.lines[: len(source.lines)] == source.lines:
        raise ValueError("Airlift was not produced by this search")
    initial = realized_trails(source, incumbent)
    if (
        not initial
        or source.s.teleport_scrolls
        or any(u in source.mm.portals for p in initial.values() for u in p[1:])
    ):
        return incumbent, report
    grid = Grid(source)
    rng = Random(9421 + seed)

    def score(walk):
        return value(source, walk) + ration(source.mm, source.s.occupied_tiles, walk)[0]

    records = []
    peak = initial
    working = initial
    top = score(peak)
    best = top
    last = 0
    seen = set()
    log(
        "after airlift",
        source.s.day,
        base.s.day,
        round(top, 4),
        ration(source.mm, source.s.occupied_tiles, initial),
        sweep_ap_room(source, initial),
    )
    for k in range(245):
        if perf_counter() > start + seconds - 6:
            break
        if k % 8 == 0:
            working = peak
        temp = (0.5, 2.7, 5.6, 3.4, 1.55, 6.3, 4.5, 1.2)[k % 8]
        pool = (0.0, 0.05, 0.0, 0.10, 0.04, 0.17, 0.01, 0.08)[k % 8]
        offset = {}
        if k % 8 in (1, 2, 4, 5, 6):
            for u, c in source.mm.supply_towers:
                for v, d in source.mm.bfs_dist(u).items():
                    if d > c + 4:
                        continue
                    offset[v, False] = rng.uniform(-3.0, 3.0)
        try:
            trial, stats = grid.optimize(
                working,
                rng.randrange(1 << 29),
                iterations=26000 if k == 0 else 89500,
                heat=temp,
                reuse=pool,
                reserve=-[90, 300, 180, 42, 240, 310, 0, 180][k % 8],
                vouchers=True,
                adjust=offset,
            )
        except ValueError as e:
            log("walk invalid", k, str(e))
            if working is peak:
                break
            working = peak
            continue
        current = score(trial)
        stats.update(k=k, margin=round(current - top, 3), heat=temp)
        if current > top + 0.005 or (
            current >= top - 0.01 and stats["slack"] > 0 and rng.randrange(4) == 1
        ):
            top = current
            peak = trial
        working = trial if current >= top - 23 else peak
        due = top > best + 1 or (k - last >= 23 and top > best - 0.001) or k == 0
        if due:
            work = peak
            key = tuple(tuple(p) for p in work.values())
            if key not in seen:
                seen.add(key)
                last = k
                res, check = repair(source, work, seed + 311 * k)
                stats["calendar"] = check
                if res and (res.pure_exp(), -res.total_otm) > (
                    incumbent.pure_exp(),
                    -incumbent.total_otm,
                ):
                    incumbent = res
                    if hasattr(log, "offer"):
                        log.offer(res, "floating charges")
                    stats["improved"] = True
                    aligned = realized_trails(source, res)
                    if aligned and score(aligned) >= top - 0.01:
                        peak = working = aligned
                        top = score(peak)
                best = max(top, best)
        records.append(stats)
        if k % 10 == 0 or "calendar" in stats or stats["margin"] > 1:
            log("mobile", k, stats)
    report.update(
        floating=records,
        score=incumbent.pure_exp(),
        seconds=round(perf_counter() - start, 3),
    )
    return incumbent, report
