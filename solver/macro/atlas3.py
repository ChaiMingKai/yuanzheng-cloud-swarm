"""Route pavers across the shortest merit chain and leave bridges for the carriers.

Run with python -m solver.macro.atlas3 --out NEW_DIRECTORY.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from itertools import pairwise, permutations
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

from solver.macro.backbone import Lanes, access, link_price
from solver.macro.deferred_rewards import retime
from solver.macro.final_camps import camp_first
from solver.macro.road_network import merchant_debt
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.macro.spatial_islands import (
    branch_shops,
    disconnected_food,
    island_allocations,
    meet_first_deadline,
)
from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def merit_chain(m, old):
    """Leave one refund and a final flight for the carrier on the far shore."""
    left = set(m.wm_super_targets) - old
    towers = dict(m.wm_towers).keys() - old
    refunds = left.intersection(m.scroll_bosses)
    if len(towers) != 1 or len(refunds) != 2 or not 3 <= len(left) <= 8:
        return ()
    (root,) = towers
    d = {v: m.bfs_dist(v) for v in left | towers}
    options = []
    for reserve in sorted(refunds):
        for last in sorted(left - refunds):
            for order in permutations(sorted(left - {reserve, last})):
                seq = (root, *order)
                cost = sum(d[a].get(b, inf) - 1 for a, b in pairwise(seq))
                if cost < inf:
                    options.append((cost, seq))
    return min(options)[1] if options else ()


def section_prices(m, chain):
    """Price gates by cross-sectional width. A unique midpoint is hard to bypass."""
    d = {v: m.bfs_dist(v) for v in chain}
    sections = []
    for a, b in pairwise(chain):
        layers = [{} for _ in range(d[a][b] - 1)]
        for v, j in d[a].items():
            if not 1 <= j <= len(layers) or v in chain:
                continue
            slack = j + d[b].get(v, inf) - d[a][b]
            if slack <= 1:
                layers[j - 1][v] = 1.0 if not slack else 0.25
        sections += layers
    return sections


def gaps(old, sections):
    """One occupied vertex per section is a cheap proxy for a continuous road."""
    return [row for row in sections if old.isdisjoint(row)]


def discounts(old, sections):
    credit = {}
    for row in gaps(old, sections):
        width = max(1, sum(x == 1 for x in row.values()))
        for v, weight in row.items():
            credit[v] = max(credit.get(v, 0), weight / width**0.5)
    return credit


def lay_markers(m, jobs, starts, sections, old, limit):
    """Thread waypoints along the approaches shared by the two pavers.

    A marker is a physical intermediate visit. Filling one short detour
    removes all sections covered by it before the next insertion.
    """
    paths = {t: [starts[t], *r] for t, r in jobs.items()}
    claimed = set(old)
    supply = set(dict(m.supply_towers))
    reserve = set(m.wm_super_targets) | set(dict(m.wm_towers)) | supply
    for p in paths.values():
        claimed.update(set(p) - reserve)
    picks = []
    for _ in range(limit):
        credit = discounts(claimed, sections)
        best = (inf,)
        for v in sorted(credit.keys() - reserve):
            d = m.bfs_dist(v)
            for t, path in paths.items():
                for i, (a, b) in enumerate(pairwise(path), 1):
                    if a not in d or b not in d or a in supply:
                        continue
                    extra = d[a] + d[b] - m.bfs_dist(a)[b]
                    late = any(u in m.camps for u in path[i:])
                    price = extra * (2.5 if late else 1) - 5 * credit[v]
                    price += 0.025 * abs(d[a] - d[b])
                    best = min(best, (price, v, t, i))
        if best[0] >= 0:
            break
        _, v, t, i = best
        paths[t].insert(i, v)
        picks.append(v)
        claimed.add(v)
    return {t: p[1:] for t, p in paths.items()}, picks


def shared_borders(m, starts, jobs):
    """Reserve inexpensive approaches for the other party's scheduled jobs.

    The excess distance to a leg is zero everywhere along its shortest
    paths. A cell shared by many equivalent paths has a low reservation
    price. A cell with no substitute in the same layer is expensive.
    """
    zones = {}
    for t, trail in jobs.items():
        zone = zones[t] = {}
        for a, b in pairwise([starts[t], *trail]):
            da = m.bfs_dist(a, True)
            db = m.bfs_dist(b, True)
            if b not in da:
                continue
            layers = {}
            for v, j in da.items():
                if j + db.get(v, inf) == da[b]:
                    layers.setdefault(j, []).append(v)
            for layer in layers.values():
                for v in layer:
                    zone[v] = max(zone.get(v, 0), 1 / len(layer))
    return {
        t: {
            v: w
            for u in zones
            if t != u
            for v, w in zones[u].items()
            if w > zones[t].get(v, 0)
        }
        for t in zones
    }


class DistrictPrices:
    """Keep separate corridors where they can coexist outside portal gates."""

    def __init__(self, lanes, borders, weight):
        self.lanes = lanes
        self.borders = borders
        self.weight = weight

    def __call__(self, plan, t, target, entry):
        self.lanes(plan, t, target, entry)
        for v, w in self.borders[t].items():
            if v != target and v not in plan.occ and v not in plan.port:
                entry[v] += self.weight * w


def candidates(m, style, log):
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    separate = style in ("scout", "districts")
    start_pair = max(
        branch_shops(m, scout=style == "scout"),
        key=lambda p: portfolio_estimate(p[0], ledger),
        default=None,
    )
    if start_pair is None:
        return
    start, op = start_pair
    initial = list(retime(start, keep=18))
    if not initial:
        return
    first = meet_first_deadline(start, initial[0][0], log=log)
    if first is None:
        return
    early, deadline = first
    old = early.s.occupied_tiles
    chain = merit_chain(m, old)
    sections = section_prices(m, chain)
    credit = discounts(old, sections)
    log("merit sections", chain, len(sections), "open", len(gaps(old, sections)))
    starts = {t.team_id: t.tile_id for t in early.s.teams}
    pool = []
    seen = set()
    options = list(camp_first(early, keep=20)) + initial[:8]
    for j, (jobs, meta) in enumerate(options):
        jobs = {t: [v for v in p if v not in old] for t, p in jobs.items()}
        jobs, trade = next(island_allocations(early, jobs), (jobs, {}))
        for n, speed, strength in [(3, 5.5, 0.38), (8, 0.0, 0.2)]:
            roads, marks = lay_markers(m, jobs, starts, sections, old, n)
            key = tuple((t, tuple(p)) for t, p in sorted(roads.items())), speed
            if key in seen:
                continue
            seen.add(key)
            prices = Lanes(early, credit, strength, 3.2 if speed else 1.3)
            if separate:
                borders = shared_borders(m, starts, roads)
                prices = DistrictPrices(prices, borders, 9.5 if speed else 6.0)
            b = pave_districts(
                early,
                roads,
                pace=1.0,
                toll=8.0,
                interior=0.06,
                priority=0.0,
                rush=7.0,
                mid_rush=speed,
                merchants=0.14,
                foreign=(1.0, 7.0, 0.84),
                reprice=prices,
            )
            if b is None:
                continue
            missing = len(gaps(b.s.occupied_tiles, sections))
            v = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * (
                merchant_debt(b) + 0.55 * disconnected_food(b) + 9 * max(0, missing - 4)
            )
            config = {
                "approach": op,
                "early": deadline,
                "source": meta,
                "trade": trade,
                "orders": roads,
                "chain": chain,
                "markers": marks,
                "uncovered": missing,
                "mid_rush": speed,
                "strength": strength,
            }
            if not pool or v > max(r[0] for r in pool):
                log(
                    "paving",
                    j,
                    round(v, 2),
                    b.s.day,
                    b.camp_food_gained,
                    b.total_otm,
                    marks,
                    missing,
                )
            pool.append((v, b, config))
    finalists = []
    for _, b, meta in sorted(pool, key=lambda x: -x[0])[:14]:
        if not execute_live_coupled_wm_harvest(b, min_bridge_level=5):
            continue
        if not macro_inventory(b)["sweep_eligible"]:
            continue
        tree, links = access(b), link_price(b)
        penalty = 0.55 * tree + 0.4 * disconnected_food(b) + 0.74 * links
        rank = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * penalty
        log(
            "joint",
            round(rank, 2),
            b.s.day,
            b.wm_gained,
            b.total_otm,
            b.camp_food_gained,
        )
        finalists.append((rank, b, meta | {"tree": tree, "links": links}))
    for _, b, meta in sorted(finalists, key=lambda x: -x[0]):
        yield b, meta


def solve(args):
    from scripts.audit_s25 import audit, check_profile
    from scripts.spatial_s25 import BlindSearch
    from solver.alternative.bidirectional import optimize
    from scripts.s25_account import account_model
    from solver.core.model import scenario_snapshot
    from solver.sweep.polish import finish_sweep
    from solver.sweep.withdraw import recover

    started = time.perf_counter()

    def log(*items):
        print(round(time.perf_counter() - started, 3), *items, flush=True)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with BlindSearch(out):
        m = account_model()
        check_profile(scenario_snapshot(m.eng, m.purchase_exp))
        proposal = next(candidates(m, args.style, log), None)
        if proposal is None:
            raise RuntimeError(f"No legal spatial candidate for {args.style}")
        b, info = proposal
        log("chosen", info)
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
        r, info["terminals"] = recover(b, r, args.seed, log)
        r, info["reassignment"] = optimize(b, r, args.seed, log, flip=True)
        r, info["remaining_terminals"] = recover(b, r, args.seed, log)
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
        "strategy": "atlas-" + args.style,
        "sweep": "reclaim",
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--style", choices=["held", "scout", "districts"], default="held"
    )
    parser.add_argument("--seed", type=int, default=219)
    parser.add_argument("--toll", type=float, default=2.75)
    solve(parser.parse_args())
