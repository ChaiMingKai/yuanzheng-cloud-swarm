"""Compare early jobs using priced and physically replayed shared sweep orders.

Every branch derives its own territory and crew departure points from the
current in-memory generation. The only transfer is an ordered list of jobs.
No paid path, opening, serialized state or score is accepted by this API.
"""
from __future__ import annotations

import argparse
from itertools import permutations
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"

from solver.alternative.fourth import sweep
from solver.alternative.fourth_circuit import capacity, dispatch, report
from solver.alternative.fourth_exchange import reassignment
from solver.sweep.sweep_pricing import realized_trails


def import_jobs(base, jobs):
    """Place the unserved jobs after new crew starts, charging every transfer.

    The returned lists are orders only. They must pass through reassignment
    before they can be dispatched, since the new opening has different roads.
    """
    m = base.mm
    starts = {t.team_id:t.tile_id for t in base.s.teams if t.unlocked}
    crews = sorted(starts)
    if len(crews)!=len(jobs):
        raise ValueError("Different unlocked team counts")
    owned = base.s.occupied_tiles
    free = capacity(base,starts)
    distances = {t:m.bfs_dist(starts[t],use_tp=True) for t in crews}
    plans = []
    for order in permutations(sorted(jobs)):
        assigned = {}
        estimate = 0.
        for t,h in zip(crews,order):
            sequence = [u for u in jobs[h][1:] if u not in owned and u not in m.portals]
            length = len(set(sequence))
            distance = distances[t]
            if sequence:
                if distance.get(sequence[-1],999)<distance.get(sequence[0],999):
                    sequence.reverse()
                estimate += distance.get(sequence[0],999)
            estimate += 5*max(0,length-free[t])
            assigned[t] = [starts[t],*sequence]
        plans.append((estimate,assigned))
    return min(plans,key=lambda z:z[0])[1]


def rank(result):
    return result.pure_exp(), -result.total_otm, result.s.food


def joint(bases, *, seed=107, toll=2.35, seconds=260, log=print):
    """Try a macro portfolio with one shared sweep construction and branch VRPs."""
    start = perf_counter()
    first,meta = bases[0]
    initial, info = sweep(first,seed=seed,toll=toll,seconds=min(seconds*.40,120),
                          log=log,mode="metric")
    history = [dict(index=0,init=info,score=initial.pure_exp())]
    root = realized_trails(first,initial)
    if not root:
        return initial,dict(winner=0,opening=meta,history=history)
    rng = Random(seed)
    winner = 0
    best = initial
    champion = root
    seen = set()
    for j,(base,branch) in enumerate(bases):
        signature = (frozenset(base.s.occupied_tiles),tuple(t.tile_id for t in base.s.teams),
                     base.s.day,base.s.food)
        if j==0:
            seen.add(signature)
            continue
        if signature in seen:
            continue
        seen.add(signature)
        if j>1 and perf_counter()>start+seconds-12:
            break
        imported = import_jobs(base,champion)
        current = imported
        row = dict(index=j,day=base.s.day,otm=base.total_otm,wm=base.wm_gained,
                   camp=base.camp_food_gained,phases=[])
        history.append(row)
        log("joint start", j, row["day"],row["otm"],row["wm"],row["camp"])
        for k in range(3):
            if k>0 and perf_counter()>start+seconds-8:
                break
            proposal,detail = reassignment(base,current,rng,8.,3+k)
            row["phases"].append(detail)
            if not proposal:
                break
            costs = report(base,proposal)
            detail["physical"] = costs
            current = proposal
            if min(costs["room"].values()) < -26 or costs["food"] < -6000:
                continue
            challenger, status = dispatch(base,best,proposal,seed+17*j+k,log)
            detail["replay"] = status
            if rank(challenger)>rank(best):
                best,winner = challenger,j
                paid = realized_trails(base,best)
                if paid:
                    current = champion = paid
            log("joint priced", j, k, costs, status)
    return best,dict(winner=winner,opening=bases[winner][1],history=history)


def solve(args):
    from scripts.audit_s25 import audit,check_profile
    from scripts.relay_s25 import candidates
    from scripts.spatial_s25 import BlindSearch
    from scripts.s25_account import account_model
    from solver.core.model import scenario_snapshot
    start = perf_counter()

    def log(*items):
        print(round(perf_counter()-start,3),*items,flush=True)

    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    with BlindSearch(out):
        m = account_model()
        check_profile(scenario_snapshot(m.eng,m.purchase_exp))
        bases = list(candidates(m,args.opening,log))
        if not bases:
            raise ValueError("No legal openings")
        log("openings",len(bases))
        result,detail = joint(bases,seed=args.seed,toll=args.toll,
                              seconds=max(40,start+args.seconds-perf_counter()),log=log)
        result.close_remaining_days()
        path = out/"route.txt"
        path.write_text("\n".join(result.lines)+"\n",encoding="utf8")
    elapsed = perf_counter()-start
    doc = audit(path,out/"audit",m)
    if (doc["pure_exp"],doc["food_left"],doc["occupied_count"]) != (
             result.pure_exp(),result.s.food,len(result.s.occupied_tiles)):
        raise ValueError("Final state disagreement")
    record = dict(strategy=args.opening,sweep="joint-vrp",seed=args.seed,
                  toll=args.toll,config=detail,score=doc["pure_exp"],
                  sha256=doc["sha256"],search_s=round(elapsed,3),
                  audit_s=doc["seconds"],total_s=round(perf_counter()-start,3))
    (out/"run.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",
                                encoding="utf8")
    log("verified",record["score"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--opening",default="lanes-shops")
    parser.add_argument("--seed",type=int,default=107)
    parser.add_argument("--toll",type=float,default=2.35)
    parser.add_argument("--seconds",type=float,default=300)
    solve(parser.parse_args())
