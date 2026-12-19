"""Clock-bounded tournament of independent, generated campaign prefixes."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from solver.alternative.floating_supply import reopen_supply
from solver.alternative.terminal_exchange import exchange, rank
from solver.core.economic_ledger import snapshot
from solver.macro.access_pricing import AccessPricing
from solver.macro.after_flight import continue_from
from solver.macro.entry_cost import Continuation
from solver.opening import joint_fronts, time_network
from solver.opening.branch_births import label

STYLES = ("control", "portfolio", "fork", "straits", "access", "joint")


@dataclass
class Entry:
    base: object
    info: dict
    forecast: float
    family: tuple
    result: object = None


def diverse(rows, limit):
    """Round-robin by launch and actual crossing, then by continuation score."""
    buckets = {}
    for row in sorted(rows, key=lambda v: -v.forecast):
        buckets.setdefault(row.family, []).append(row)
    return [
        group[i]
        for i in range(max(map(len, buckets.values()), default=0))
        for group in buckets.values()
        if i < len(group)
    ][:limit]


def clock_priority(rows):
    """Keep the forecast leader and a distinct inexpensive live handover."""
    if len(rows) < 3:
        return rows
    first = rows[0][1]

    def cost(i):
        detail = rows[i][1]
        row = detail["handover"]
        return (
            detail.get("geometry", detail["variant"]) == first.get("geometry", first["variant"]),
            detail.get("handover_cost", row["tax"] + row["otm"] + row["access"] - row["camp"]),
            row["tax"] + detail["badge"]["otm"],
            i,
        )

    second = min(range(1, len(rows)), key=cost)
    return [rows[0], rows[second], *rows[1:second], *rows[second + 1:]]


def finalists(scored, limit):
    """Preserve the live winner and give a different opening a full trial.

    A close screen can turn on one tablet swap. Within that band, prefer
    lower sunk expense at the macro boundary, including the supply rebate.
    """
    if limit < 2 or len(scored) < 2:
        return scored[:limit]
    leader = scored[0]
    others = [r for r in scored[1:] if r.family != leader.family] or scored[1:]
    cutoff = others[0].result.pure_exp() - 10

    def cost(entry):
        row = entry.info["macro"]
        return row["tax"] + row["otm"] + row["access"] - row["camp"] - row["supply"]

    second = min((r for r in others if r.result.pure_exp() >= cutoff), key=cost)
    return [leader, second, *(r for r in scored[1:] if r is not second)][:limit]


def campaign_budgets(remaining, count):
    """Reserve the closing exchange and enough time for both strip passes."""
    available = remaining - 12
    if count > 1 and remaining >= 760:
        return 0.58 * available, 0.42 * available
    return (available,)


def openings(m, style, seed, log, deadline, pricing):
    start = perf_counter()
    span = deadline - start
    classic = style in ("control", "portfolio", "access")
    include_clock = classic or (style == "joint" and span > 65)
    groups = []
    if include_clock:
        stop = deadline if classic else start + span * 0.33
        parts = ["clock", "narrow", "all", "flex"] if style == "portfolio" else ["clock", "narrow", "flex"]
        rows = []
        for _, s, desc in time_network.departures(m, parts, seed, log, deadline=stop):
            rows.append((s, dict(desc, birth="clock")))
        groups.append(rows[:1] if style == "control" else clock_priority(rows))
    if not classic or not any(groups):
        branches = list(
            joint_fronts.departures(
                m, style, seed, log, deadline=deadline, pricing=pricing, keep=24
            )
        )
        # Prefer a three-worker crossing when it is available. Give the
        # cheapest distinct tax topology a separate trial in a long bracket.
        if style == "straits":
            branches.sort(key=lambda v: (v[2]["badge"]["tax"], -v[0]))
        else:
            recovery = m.d.season["daily_action_recovery"]
            branches.sort(
                key=lambda v: (
                    min(v[2]["fresh_by_team"]) < recovery,
                    v[2]["birth"] == "relay",
                    -v[0],
                )
            )
        if len(branches) > 2:
            # Offer one slot per crossing before another camp schedule on it.
            if style == "joint":
                j = min(
                    range(1, len(branches)),
                    key=lambda i: branches[i][2]["badge"]["tax"],
                )
                branches.insert(1, branches.pop(j))
            seen_pairs = set()
            priority, later = [], []
            for row in branches:
                gates = tuple(row[2]["gates"])
                (later if gates in seen_pairs else priority).append(row)
                seen_pairs.add(gates)
            branches = priority + later
        groups.append([(s, desc) for _, s, desc in branches])
    seen = set()
    for i in range(max(map(len, groups), default=0)):
        for group in groups:
            if i >= len(group):
                continue
            s, detail = group[i]
            key = label(s), s.s.food
            if key not in seen:
                seen.add(key)
                yield s, detail


def proposals(m, style, seed, iterations, log, deadline):
    """Share neither a saved state nor a preselected route between runs."""
    start = perf_counter()
    span = deadline - start
    short = span < 100
    pricing = (
        AccessPricing(m, seed) if style in ("joint", "straits", "access") else None
    )
    fraction = 0.34 if short else 0.25
    launches = list(openings(m, style, seed, log, start + span * fraction, pricing))
    log("distinct handovers", len(launches))
    capacity = 1 if style == "control" else max(2, min(8, int(span / 65)))
    pool = []
    for i, (s, detail) in enumerate(launches):
        left = deadline - perf_counter()
        if left <= 10 or (pool and (i >= capacity or left < 15)):
            break
        slots = min(len(launches), capacity) - i
        duration = left if short or slots < 2 else left / slots
        parts = ["joint", "layout", "flex", "short", "both", "reuse"]
        if i % 3 == 2 and style in ("joint", "portfolio"):
            parts.append("crossed")
        family = (
            detail["birth"],
            tuple(detail.get("gates", ())),
            tuple(detail.get("roles", ())),
            detail.get("variant"),
            "crossed" in parts,
        )
        log("macro launch", i, family, round(duration, 1))
        for z, meta in continue_from(
            m,
            s,
            detail,
            parts,
            seed + 61 * i,
            iterations,
            log,
            deadline=min(deadline, perf_counter() + duration),
            pricing=pricing,
        ):
            row = snapshot(z)
            if row["food_error"] or row["exp_error"]:
                raise ValueError("Macro ledger failed to reconcile")
            plan = meta["delayed"]
            log(
                "macro ledger",
                i,
                row["day"],
                row["camp"],
                row["supply"],
                row["tax"],
                row["otm"],
                round(row["access"], 2),
                plan["access_due"],
            )
            pool.append(Entry(z, dict(meta, macro=row), plan["rank"], family))
    return pool


def screen(base, seed, toll, deadline, log):
    """One bounded cover and a real calendar replay. Avoid the long weave on short legs."""
    from solver.sweep.free_ends import cover
    from solver.sweep.replay import polish
    from solver.sweep.stitch import balance_budget, replay_ordered, stitch_paths

    live = base.clone()
    left = deadline - perf_counter()
    report = {}
    if left >= 12:
        plan = cover(
            base,
            seed=seed,
            seconds=min(6.0, left * 0.35),
            rounds=1,
            reserve=1200,
            log=log,
        )
        if plan and perf_counter() + 1.5 < deadline:
            pieces, cover_stats = plan
            trails, _ = stitch_paths(base, pieces, seed=seed, fresh_toll=4 * toll)
            balance_budget(base, trails, reserve=200, respect_ap=True)
            stats = replay_ordered(live, trails)
            report.update(cover=cover_stats, replay=stats)
    if perf_counter() + 0.3 < deadline:
        polish(live, variant=seed, deadline=deadline - 0.15)
    live.close_remaining_days()
    report.update(score=live.pure_exp(), food=live.s.food)
    return live, report


def race(entries, evaluate, *, deadline, limit):
    """Promotion is determined by a full-season replay at each fidelity."""
    batch = diverse(entries, limit)
    done = []
    for i, row in enumerate(batch):
        now = perf_counter()
        if now + 0.5 >= deadline:
            break
        result, report = evaluate(row, i, now + (deadline - now) / (len(batch) - i))
        if row.result is None or rank(result) > rank(row.result):
            row.result = result
        row.info.setdefault("stages", []).append(report)
        done.append(row)
    return sorted(done, key=lambda r: rank(r.result), reverse=True)


def sweep(m, *, style, seed, toll, iterations, deadline, log):
    from solver.alternative.free_campaign import sweep as campaign

    start = perf_counter()
    span = deadline - start
    if style not in STYLES or span <= 0:
        raise ValueError("Invalid campaign bracket or exhausted search clock")
    fast = span < 160
    macro_end = start + span * (0.64 if fast else 0.32)
    pool = proposals(m, style, seed, iterations, log, macro_end)
    if not pool:
        raise RuntimeError("No replayable campaign within the opening budget")
    limit = 1 if style == "control" else min(len(pool), 3 if fast else 8)
    if not fast:
        # The connected LP already includes missed surplus and grade costs.
        # Replace the access proxy, never subtract both penalties.
        until = min(start + span * 0.37, perf_counter() + span * 0.05)
        for row in diverse(pool, 3 * limit):
            if perf_counter() >= until:
                break
            try:
                price, stats, _ = Continuation(row.base).solve(
                    passes=3, depth=3, deadline=until
                )
            except TimeoutError:
                break
            row.info["continuation"] = stats
            row.forecast = price

    def test(row, i, end):
        z, stats = screen(row.base, seed, toll, end, log)
        log("screen", i, row.family, z.pure_exp(), z.s.food)
        return z, stats

    remain = deadline - perf_counter()
    quick = min(remain * 0.73, 13 * limit) if fast else min(remain * 0.20, 19 * limit)
    # A cover needs at least 12 seconds at entry. Leave a little room for
    # dispatch so that a short bracket does not skip every physical cover.
    limit = min(limit, max(1, int(quick / 13)))
    scored = race(pool, test, deadline=perf_counter() + quick, limit=limit)
    if not scored:
        raise TimeoutError("No time to replay a campaign")
    stages = [
        {
            "family": r.family,
            "forecast": round(r.forecast, 2),
            "screen": r.result.pure_exp(),
            "macro": r.info["macro"],
        }
        for r in scored
    ]
    if not fast and deadline - perf_counter() > 240:
        # A second bracket uses the same objective on a tighter physical
        # sweep. Keep the first replay if an optimization regresses.
        from solver.alternative.fourth import metric

        bracket = finalists(scored, min(3, max(1, int((deadline - perf_counter()) / 300))))

        def medium(row, i, end):
            # Continue from this bracket's own live sweep. Rebuilding the
            # initial weave here wastes the shorter evaluation window.
            z = row.result
            passes = []
            if end - perf_counter() > 15:
                z, passes = metric(row.base, z, seed, end - 6, log)
            z, edits = exchange(row.base, z, deadline=end, log=log)
            return z, {"passes": len(passes), "terminal": edits, "score": z.pure_exp()}

        # Preserve time for edits that can move both the roads and supplies.
        end = perf_counter() + min(
            75 * len(bracket), (deadline - perf_counter()) * 0.32
        )
        evaluated = race(bracket, medium, deadline=end, limit=len(bracket))
        for stage, row in zip(stages, scored, strict=True):
            if any(row is entry for entry in evaluated):
                stage["medium"] = row.result.pure_exp()
        scored.sort(key=lambda r: rank(r.result), reverse=True)
    budgets = campaign_budgets(deadline - perf_counter(), len(scored))
    contenders = finalists(scored, len(budgets))
    runs = []
    for idx, entry in enumerate(contenders):
        left = deadline - perf_counter()
        if fast or left <= 35:
            break
        share = budgets[0] if idx == 0 and len(contenders) > 1 else left - 12
        if share <= 35:
            continue
        before = entry.result.pure_exp()
        log("campaign finalist", idx, entry.family, before, round(share, 2))
        z, stats = campaign(
            entry.base,
            seed=seed + 17 * idx,
            toll=toll,
            seconds=share,
            log=log,
            flexible=True,
            initial=entry.result,
        )
        entry.info["rerouted"] = stats
        entry.result = max(entry.result, z, key=rank)
        runs.append({
            "family": entry.family, "seconds": round(share, 2), "initial": before,
            "score": entry.result.pure_exp(), "strips": stats.get("strips", 0),
            "promotions": stats.get("strip_promotions", 0),
        })
    best = max(scored, key=lambda r: rank(r.result))
    reopen_supply(best.base, best.result)
    z, edits = exchange(best.base, best.result, deadline=deadline, log=log)
    ledger = snapshot(z)
    if ledger["food_error"] or ledger["exp_error"]:
        raise ValueError("Terminal ledger failed to reconcile")
    log("terminal ledger", ledger)
    return z, dict(
        best.info, generated=len(pool), screened=stages, campaigns=runs, terminal=edits, ledger=ledger
    )
