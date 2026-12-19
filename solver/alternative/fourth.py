"""Reusable live-state sweep and the S25 cold-start command line."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"


def _preload():
    """Import dependencies before opening the blind search. No experiment inputs."""
    optional = os.environ.get("YUANZHENG_ORTOOLS_DIR")
    if optional:
        sys.path.insert(0, str(Path(optional).expanduser().resolve()))
    try:
        if find_spec("ortools") is None:
            raise ImportError("Install ortools or set YUANZHENG_ORTOOLS_DIR before import")
        from ortools.sat.python import cp_model
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
        pywrapcp.DefaultRoutingSearchParameters()
        return cp_model
    finally:
        if optional:
            sys.path.pop(0)


cp = _preload()

from solver.sweep.polish import finish_sweep
from solver.sweep.withdraw import recover
from solver.sweep.sweep_pricing import realized_trails
from solver.alternative.paid import optimize
from solver.alternative.fourth_circuit import improve, report, dispatch
from solver.alternative.fourth_exchange import reassignment


def metric(base, result, seed, deadline, log):
    """Rotate compact and expanded metric closures on the same live base."""
    rng = Random(seed+441)
    paths = realized_trails(base,result)
    source = paths
    history = []
    k = 0
    while paths and (k==0 or perf_counter()<deadline-6):
        step = 3+k
        seconds = max(2.,min(13.,deadline-perf_counter()-4.))
        proposal, info = reassignment(base,source,rng,seconds,step)
        info.update(step=step)
        history.append(info)
        if proposal:
            measurements = report(base,proposal)
            info["physical"] = measurements
            if min(measurements["room"].values())>=-25:
                result, status = dispatch(base,result,proposal,seed+step,log)
                info["live"] = status
                if status.get("promoted"):
                    paths = realized_trails(base,result) or paths
            source = paths if k%3==2 or min(measurements["room"].values())<-20 else proposal
        else:
            source = paths
        log("metric",info)
        k += 1
        if not proposal and k>=3:
            break
    return result,history


def sweep(base, *, seed=63, toll=2.2, seconds=240, log=print, mode="metric"):
    """Return (closed SimSession, jsonable detail) without editing the supplied base.

    Import this module before BlindSearch. The initial paid sweep always runs,
    followed by at least one compact routing pass when all moves are physical.
    The time budget is a soft target including initial sweep construction.
    """
    if mode not in ("metric", "circuit") or seconds<=0:
        raise ValueError("Expected metric or circuit mode and a positive time budget")
    started = perf_counter()
    long = mode=="circuit"
    _, r, _ = finish_sweep(
        base.clone(),seed=seed,mode="pruned",toll=toll,seconds=8 if long else 5,
        details={},price_rounds=2 if long else 1,exchanges=1 if long else 0,suffix=(),
        region_attempts=18 if long else 10,splice_attempts=18 if long else 10,
    )
    r.close_remaining_days()
    if hasattr(log, "offer"):
        log.offer(r, "first sweep")
    info = dict(first=r.pure_exp(),mode=mode,budget_s=seconds)
    log("first",r.pure_exp(),len(r.s.occupied_tiles),r.s.food,r.total_otm)
    r, _ = recover(base,r,seed,log)
    if long:
        r, _ = optimize(base,r,seed,log,flip=True)
    if hasattr(log, "offer"):
        log.offer(r, "postprocess")
    info["raw"] = dict(exp=r.pure_exp(),otm=r.total_otm,left=r.s.food)
    initial = realized_trails(base,r)
    if not initial:
        info["fallback"] = "The live sweep used a nonlocal scroll"
    else:
        info["initial"] = report(base,initial)
        log("physical",info["initial"])
        routine = improve if long else metric
        r, info[mode] = routine(base,r,seed,started+seconds,log)
    r.close_remaining_days()
    info.update(seconds=round(perf_counter()-started,3),score=r.pure_exp())
    return r,info


def solve(args):
    from scripts.relay_s25 import candidates
    from scripts.spatial_s25 import BlindSearch
    from scripts.audit_s25 import audit, check_profile
    from scripts.s25_account import account_model
    from solver.core.model import scenario_snapshot
    start = perf_counter()

    def log(*items):
        print(round(perf_counter()-start, 3), *items, flush=True)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with BlindSearch(out):
        m = account_model()
        check_profile(scenario_snapshot(m.eng,m.purchase_exp))
        base, info = next(candidates(m,args.opening,log))
        log("base",base.s.day,base.s.food,base.total_otm,base.wm_gained,
            base.camp_food_gained,base.s.teleport_scrolls,m.marginal_ev_cutoff)
        r, extra = sweep(base,seed=args.seed,toll=args.toll,mode=args.mode,
                         seconds=max(1.,start+args.seconds-perf_counter()),log=log)
        info.update(extra)
        path = out / "route.txt"
        path.write_text("\n".join(r.lines)+"\n",encoding="utf8")
    elapsed = perf_counter()-start
    doc = audit(path,out / "audit",m)
    if (doc["pure_exp"],doc["occupied_count"],doc["food_left"]) != (
        r.pure_exp(),len(r.s.occupied_tiles),r.s.food,
    ):
        raise ValueError("Full replay disagrees with candidate state")
    record = dict(strategy=args.opening,sweep="fourth-"+args.mode,seed=args.seed,
                  toll=args.toll,config=info,score=doc["pure_exp"],
                  sha256=doc["sha256"],search_s=round(elapsed,3),
                  audit_s=doc["seconds"],total_s=round(perf_counter()-start,3))
    (out / "run.json").write_text(
        json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf8"
    )
    log("verified",doc["pure_exp"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--opening",default="lanes-passage-camps-trade")
    parser.add_argument("--seconds",type=int,default=1200)
    parser.add_argument("--seed",type=int,default=63)
    parser.add_argument("--toll",type=float,default=2.2)
    parser.add_argument("--mode",choices=("metric","circuit"),default="circuit")
    solve(parser.parse_args())
