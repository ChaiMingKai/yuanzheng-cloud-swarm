"""Build paired island passages and reserve a chain of free merit challenges.

Run from the repository root with python -m solver.macro.atlas4 --out NEW_DIR.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from itertools import pairwise
from math import inf
from pathlib import Path

if __name__ == "__main__":
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[name] = "1"

from solver.macro.atlas4_paths import Corridors
from solver.macro.backbone import Lanes, access, link_price
from solver.macro.deferred_rewards import retime
from solver.macro.final_camps import camp_first
from solver.macro.ring_crossing import circuits
from solver.macro.road_network import merchant_debt
from solver.macro.sector import _best_local_drain_chain
from solver.macro.spatial_islands import (
    branch_shops,
    disconnected_food,
    island_allocations,
    meet_first_deadline,
)
from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def patch_leg(m, jobs, starts, holes):
    """Insert missing bridges as ordered visits at minimum extra distance."""
    supply = dict(m.supply_towers)
    result = {t: [starts[t], *p] for t, p in jobs.items()}
    todo = set(holes).difference(*result.values())
    while todo:
        moves = []
        for v in sorted(todo):
            d = m.bfs_dist(v)
            for t, p in result.items():
                for j, (a, b) in enumerate(pairwise(p), 1):
                    if a in supply or a not in d or b not in d:
                        continue
                    extra = d[a] + d[b] - m.bfs_dist(a)[b]
                    pending = sum(u in m.camps for u in p[j:])
                    cost = (
                        extra * (1 + 0.5 * min(pending, 3))
                        + 0.05 * (d[a] + d[b])
                        + 0.15 * pending
                    )
                    moves.append((cost, v, t, j))
        if not moves:
            break
        _, v, t, j = min(moves)
        result[t].insert(j, v)
        todo.remove(v)
    return {t: p[1:] for t, p in result.items()}


def reserve_landing(s, graph, *, split=False):
    """Keep a high-level exit adjacent to the first airborne target."""
    m = s.mm
    free = s.team_wm_remaining(graph.active) - 2 + int(split)
    if not free:
        return set()
    _, _, v, _ = graph.tours[0]
    for level in (6, 5, 4):
        cells = _best_local_drain_chain(
            m, s.s.occupied_tiles, v, free, min_level=level, avoid=graph.ban
        )
        if cells:
            return set(cells)
    return set()


class RoadPrices:
    """The first plan protects the landing, later ones also require specific bridges."""

    def __init__(self, s, graph, guide=None, *, pressure=1.0, split=False):
        self.forbidden = reserve_landing(s, graph, split=split)
        self.paid = set()
        self.pressure = pressure
        if guide:
            _, chain, _, _, claims, _, walks = guide
            self.forbidden.update(set(claims) - set(chain))
            self.paid = set().union(*walks) - self.forbidden
        self.prices = Lanes(s, {}, 0.3, 0)

    def __call__(self, plan, t, target, entry):
        self.prices(plan, t, target, entry)
        for v in self.forbidden - plan.occ:
            entry[v] += 32
        for v in self.paid - plan.occ:
            if entry[v] < inf:
                entry[v] = max(0.12, entry[v] * 0.45)
        # Keep occupied moves expensive on the island even when mainland
        # camps are close to expiring. Landing through fresh land saves food.
        if self.pressure > 1:
            for v in plan.occ:
                if v not in plan.port:
                    entry[v] *= self.pressure


def routes(s, mode, ledger, log):
    """Plan the local camps on either side of a single mainland excursion."""
    initial = next(retime(s), None)
    if not initial:
        return
    first = meet_first_deadline(s, initial[0], log=log)
    if not first:
        return
    early, _ = first
    done = early.s.occupied_tiles
    market = []
    if mode == "market":
        from solver.macro.atlas4_market import departures

        market = list(departures(s, initial[0], ledger, log=log))
    for jobs, meta in camp_first(early, keep=22):
        if mode in ("strait", "market", "split"):
            full = {
                t: [v for v in initial[0][t] if v in done] + p for t, p in jobs.items()
            }
            proposals = [(p, q) for p, q in circuits(s, full) if q["tail"]]
            if not proposals:
                continue
            p, q = min(proposals, key=lambda x: x[1]["leg"])
            away = q["actor"]
            v = p[away]
            j = v.index(q["exit"]) + 1
            tail = list(q["tail"])
            order = v[:j] + tail + v[j : -len(tail)]
            if mode == "market":
                for start, purchase in market:
                    work = {
                        t: [u for u in path if u not in start.s.occupied_tiles]
                        for t, path in (p | {away: order}).items()
                    }
                    yield (
                        start,
                        work,
                        meta
                        | {
                            "sea": q,
                            "order": "market",
                            "trades": purchase,
                        },
                    )
                continue
            yield s, p, meta | {"sea": q, "order": "camp"}
            yield s, p | {away: order}, meta | {"sea": q, "order": "trade"}
        else:
            p, q = next(island_allocations(early, jobs), (jobs, {}))
            yield early, p, meta | {"sea": q, "order": "direct"}


def candidates(s, mode, log, *, count=30):
    """Estimate joint walking/flight tours before committing the sweep."""
    m = s.mm
    ledger = {
        "weekly_exp": len(
            {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
        )
        * m.eng.weekly_plan.total
    }
    graph = Corridors(s)
    split = mode in ("split", "paired")
    log(
        "tours",
        len(graph.tours),
        graph.tours[0],
        "bridge slots",
        graph.cap,
        "landing",
        sorted(reserve_landing(s, graph, split=split)),
    )
    pool = []
    options = []
    footprints = set()
    tried = set()

    def test(start, jobs, source, hurry, pressure, guide=None):
        marks = () if guide is None else guide[5]
        if marks:
            starts = {t.team_id: t.tile_id for t in start.s.teams}
            jobs = patch_leg(m, jobs, starts, marks)
        config = (
            frozenset(start.s.occupied_tiles),
            tuple((t, tuple(p)) for t, p in sorted(jobs.items())),
            hurry,
            pressure,
            None if guide is None else guide[4],
        )
        if config in tried:
            return
        tried.add(config)
        fees = RoadPrices(start, graph, guide, pressure=pressure, split=split)
        b = pave_districts(
            start,
            jobs,
            pace=0.87,
            toll=8.0,
            interior=0.05,
            priority=0.0,
            rush=7.0,
            mid_rush=hurry,
            merchants=0.22,
            foreign=(0.6, 8.0, 0.5),
            reprice=fees,
        )
        if b is None:
            return
        key = (
            frozenset(b.s.occupied_tiles),
            b.camp_food_gained,
            b.total_otm,
            tuple(t.tile_id for t in b.s.teams),
        )
        if key in footprints:
            return
        footprints.add(key)
        # Solve the geometry twice. Unpaved steps in the second graph
        # identify useful jobs to send to the ordinary crews next time.
        trial = next(graph.offers(b, penalty=1.3, split=split), None)
        if not trial:
            return
        if guide is None:
            value = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * (
                merchant_debt(b) + trial[0] + 0.45 * disconnected_food(b)
            )
            options.append((value, start, jobs, source, hurry, pressure, trial))
        for offer in graph.offers(b, keep=3, split=split):
            result = graph.execute(b, offer)
            if not result:
                continue
            z, detail = result
            if not macro_inventory(z)["sweep_eligible"]:
                continue
            base = portfolio_estimate(z, ledger)
            net = base - m.marginal_ev_cutoff * (
                merchant_debt(z) + 0.7 * disconnected_food(z)
            )
            data = {
                "source": source,
                "orders": jobs,
                "mid_rush": hurry,
                "pressure": pressure,
                "guided": guide is not None,
                "markers": marks,
                "reserved": sorted(fees.forbidden),
                "merit": detail,
                "after_merit": {
                    "otm": z.total_otm,
                    "merit": z.wm_gained,
                    "camp_food": z.camp_food_gained,
                    "supply_saved": z.supply_saved,
                    "day": z.s.day,
                },
            }
            if (
                not pool
                or net > max(r[0] for r in pool)
                or z.total_otm < min(r[1].total_otm for r in pool)
            ):
                log(
                    "candidate",
                    len(tried),
                    round(base, 2),
                    round(net, 2),
                    data["after_merit"],
                    "merit walking",
                    detail["otm"],
                    "markers",
                    marks,
                )
            pool.append((net, z, data))
            break

    for i, (start, jobs, source) in enumerate(routes(s, mode, ledger, log)):
        if i >= count:
            break
        for hurry, pressure in [(4.0, 1.7), (6.5, 1.0)]:
            test(start, jobs, source, hurry, pressure)
    log("staged", len(options), "eligible", len(pool))
    patterns = set()
    for _, start, jobs, source, hurry, pressure, guide in sorted(
        options, key=lambda x: -x[0]
    ):
        key = (
            guide[5],
            source["order"],
            tuple(source["last_camps"]),
            pressure,
            tuple(source.get("trades", {}).get("shops", [])),
        )
        if key in patterns:
            continue
        patterns.add(key)
        test(start, jobs, source, hurry, pressure, guide)
        if len(patterns) >= 14:
            break
    ranked = []
    for _, b, meta in sorted(pool, key=lambda r: -r[0])[:15]:
        tree = access(b)
        links = link_price(b)
        fee = 0.5 * tree + 0.42 * disconnected_food(b) + 0.82 * links
        value = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * fee
        if mode == "strait":
            value -= 0.085 * b.total_otm
        if mode == "market":
            value -= 0.19 * b.total_otm
        if split:
            value -= 0.12 * b.total_otm + 0.33 * meta["merit"]["otm"]
        ranked.append((value, b, meta | {"tree": tree, "links": links}))
    for _, b, meta in sorted(ranked, key=lambda r: -r[0]):
        yield b, meta


def solve(args):
    from scripts.audit_s25 import audit, check_profile
    from scripts.spatial_s25 import BlindSearch
    from solver.alternative.bidirectional import optimize
    from scripts.s25_account import account_model
    from solver.core.model import scenario_snapshot
    from solver.sweep.polish import finish_sweep
    from solver.sweep.withdraw import recover

    if args.sweep == "metric":
        from solver.alternative.fourth import sweep

    started = time.perf_counter()

    def log(*items):
        print(round(time.perf_counter() - started, 3), *items, flush=True)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with BlindSearch(out):
        m = account_model()
        check_profile(scenario_snapshot(m.eng, m.purchase_exp))
        ledger = {
            "weekly_exp": len(
                {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
            )
            * m.eng.weekly_plan.total
        }
        s, op = max(
            branch_shops(m), key=lambda pair: portfolio_estimate(pair[0], ledger)
        )
        log("opening", s.s.day, s.total_otm, op)
        proposal = next(candidates(s, args.mode, log, count=args.count), None)
        if proposal is None:
            raise RuntimeError("No feasible merchant and merit crossing")
        b, info = proposal
        info["opening"] = op
        info["count"] = args.count
        log("selected", info)
        if args.sweep == "metric":
            r, info["cover"] = sweep(
                b,
                seed=args.seed,
                toll=args.toll,
                seconds=args.seconds,
                log=log,
                mode="metric",
            )
        else:
            _, r, _ = finish_sweep(
                b.clone(),
                seed=args.seed,
                mode="pruned",
                toll=args.toll,
                seconds=7.0,
                details={},
                price_rounds=2,
                exchanges=1,
                suffix=(),
                region_attempts=16,
                splice_attempts=16,
            )
            log("covered", r.pure_exp(), r.total_otm)
            r, info["terminals"] = recover(b, r, args.seed, log)
            r, info["reassignment"] = optimize(b, r, args.seed, log, flip=True)
            r, info["removed"] = recover(b, r, args.seed, log)
        r.close_remaining_days()
        path = out / "route.txt"
        path.write_text("\n".join(r.lines) + "\n", encoding="utf8")
    elapsed = time.perf_counter() - started
    doc = audit(path, out / "audit", m)
    if (doc["pure_exp"], doc["occupied_count"], doc["food_left"]) != (
        r.pure_exp(),
        len(r.s.occupied_tiles),
        r.s.food,
    ):
        raise ValueError("Full replay disagrees with candidate state")
    report = {
        "strategy": "atlas4-" + args.mode,
        "sweep": "fourth-metric" if args.sweep == "metric" else "reclaim",
        "seed": args.seed,
        "toll": args.toll,
        "config": info,
        "score": doc["pure_exp"],
        "sha256": doc["sha256"],
        "search_s": round(elapsed, 3),
        "audit_s": doc["seconds"],
        "total_s": round(time.perf_counter() - started, 3),
    }
    (out / "run.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    log("verified", report["score"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=281)
    p.add_argument(
        "--mode",
        choices=["strait", "direct", "market", "split", "paired"],
        default="strait",
    )
    p.add_argument("--sweep", choices=["reclaim", "metric"], default="reclaim")
    p.add_argument("--seconds", type=int, default=150)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--toll", type=float, default=2.75)
    solve(p.parse_args())
