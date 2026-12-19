"""Run fresh S25 planning and local paid-trail exchanges under a blind guard."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

START = perf_counter()
for key in ("MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from scripts.audit_s25 import audit, check_profile
from scripts.relay_s25 import candidates
from scripts.spatial_s25 import BlindSearch
from scripts.s25_account import account_model
from solver.core.model import scenario_snapshot
from solver.sweep.polish import finish_sweep

BASE = Path(__file__).resolve().parents[2] / "results" / "s25_next_alternative"


def log(*args):
    print(round(perf_counter()-START, 3), *args, flush=True)


def solve(args):
    out = (BASE / args.run).resolve()
    if out.parent != BASE or not __debug__:
        raise ValueError("Use a new output directory and leave assertions enabled")
    out.mkdir(exist_ok=False, parents=True)
    with BlindSearch(out):
        m = account_model()
        scenario = scenario_snapshot(m.eng, m.purchase_exp)
        check_profile(scenario)
        log("profile", scenario, sys.orig_argv)
        candidate = next(candidates(m, args.opening, log), None)
        if candidate is None:
            raise RuntimeError(f"No eligible opening generated for {args.opening!r}")
        b, info = candidate
        log("macro", b.s.day, b.total_otm, b.camp_food_gained, b.supply_saved, b.wm_gained)
        _, initial, _ = finish_sweep(b.clone(), seed=args.seed, mode=args.mode, toll=args.toll,
                                     seconds=6, details={}, price_rounds=2, exchanges=args.ears, suffix=(),
                                     region_attempts=16, splice_attempts=16)
        log("initial paid moves", initial.total_otm-b.total_otm, initial.s.food)
        if args.bidirectional:
            from solver.alternative.bidirectional import optimize
        elif args.reassign:
            from solver.alternative.reassign import optimize
        elif args.neighborhood:
            from solver.alternative.recombine import optimize
        else:
            from solver.alternative.paid import optimize
        r, detail = optimize(b, initial, args.seed, log, flip=args.flip)
        r.close_remaining_days()
        path = out / "route.txt"
        header = "# " + json.dumps(scenario, ensure_ascii=False)
        path.write_text("\n".join([header, *r.lines, ""]), encoding="utf8")
    elapsed = perf_counter()-START
    doc = audit(path, out / "audit", m)
    assert (doc["pure_exp"], doc["food_left"], doc["occupied_count"]) == (
        r.pure_exp(), r.s.food, len(r.s.occupied_tiles))
    report = dict(search_s=round(elapsed, 3), total_s=round(perf_counter()-START, 3),
                  audit_s=doc["seconds"], score=doc["pure_exp"], sha256=doc["sha256"],
                  actions=doc["actions"], command=sys.orig_argv, args=vars(args),
                  proposal=info, sweep=detail, scenario=scenario)
    (out/"run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    log("verified", report["score"], doc["food_left"], doc["total_otm_food"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--opening", default="timed")
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--toll", type=float, default=3.4)
    parser.add_argument("--mode", choices=("full", "pruned"), default="pruned")
    parser.add_argument("--flip", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--neighborhood", action="store_true")
    mode.add_argument("--reassign", action="store_true")
    mode.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--ears", type=int, default=0)
    solve(parser.parse_args())
