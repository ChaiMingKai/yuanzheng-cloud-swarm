"""Generate independent full-season plans and recombine paid walks in memory."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

from scripts.audit_s25 import audit, check_profile
from scripts.spatial_s25 import BlindSearch
from scripts.relay_s25 import candidates
from scripts.s25_account import account_model
from solver.core.model import scenario_snapshot
from solver.sweep.polish import finish_sweep
from solver.sweep.withdraw import recover
from solver.alternative.paid import optimize as pack


def solve(args):
    if args.count < 2 or args.rounds < 0:
        raise ValueError("Fusion requires at least two sweeps and a nonnegative round count")
    start = time.perf_counter()

    def log(*items):
        print(round(time.perf_counter() - start, 3), *items, flush=True)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with BlindSearch(out):
        m = account_model()
        check_profile(scenario_snapshot(m.eng, m.purchase_exp))
        proposal = next(candidates(m, args.opening, log), None)
        if proposal is None:
            raise ValueError("No feasible opening under this strategy")
        base, info = proposal
        log("base", base.s.day, base.s.food, base.total_otm, base.camp_food_gained,
            base.wm_gained, base.s.teleport_scrolls)
        pool = []
        history = []
        for i in range(args.count):
            seed = args.seed + 47*i
            toll = args.toll + (0, 1.5, -0.6)[i % 3]
            _, r, _ = finish_sweep(
                base.clone(), seed=seed, mode="pruned", toll=toll, seconds=6,
                details={}, price_rounds=1, exchanges=1, suffix=(),
                region_attempts=10, splice_attempts=12,
            )
            r.close_remaining_days()
            initial = r.pure_exp()
            r, _ = recover(base, r, seed, log)
            if args.pack:
                r, _ = pack(base, r, seed, log, flip=True)
            log("pool", i, initial, r.pure_exp(), r.total_otm)
            history.append(dict(seed=seed, toll=toll, initial=initial,
                                packed=r.pure_exp(), otm=r.total_otm))
            pool.append(r)
        from solver.alternative.third_fusion import search

        r, detail = search(base, pool, args.seed, log, args.rounds)
        info.update(generated=history, fusion=detail, rounds=args.rounds,
                    pack=args.pack, temporal_enabled=args.temporal)
        if args.temporal:
            from solver.alternative.third_temporal import rebudget
            r, info["temporal"] = rebudget(base, r, args.seed, log)
        r.close_remaining_days()
        path = out / "route.txt"
        path.write_text("\n".join(r.lines) + "\n", encoding="utf8")
    elapsed = time.perf_counter() - start
    doc = audit(path, out / "audit", m)
    if (doc["pure_exp"], doc["occupied_count"], doc["food_left"]) != (
        r.pure_exp(), len(r.s.occupied_tiles), r.s.food,
    ):
        raise ValueError("Full replay disagrees with candidate state")
    report = dict(strategy=args.opening, sweep="third-fusion", seed=args.seed,
                  toll=args.toll, config=info, score=doc["pure_exp"],
                  sha256=doc["sha256"], search_s=round(elapsed, 3),
                  audit_s=doc["seconds"], total_s=round(time.perf_counter()-start, 3))
    (out / "run.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    log("verified", doc["pure_exp"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opening", default="lanes-links")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--toll", type=float, default=2.2)
    solve(parser.parse_args())


