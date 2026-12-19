"""Iterative route compression retaining physical Pareto alternatives."""
from random import Random
from time import perf_counter

from solver.alternative.fourth_circuit import dispatch, report
from solver.alternative.fourth_exchange import reassignment
from solver.sweep.sweep_pricing import realized_trails


def relief(base, incumbent, best, seed, deadline, log):
    rng = Random(seed+709)
    bank = [best]
    primary = realized_trails(base,incumbent)
    if primary:
        bank.append(primary)
    data = []
    for k in range(9):
        if perf_counter()>deadline-150:
            break
        source = bank[-1] if k%3 else best
        proposal, info = reassignment(base,source,rng,14.,k+3)
        data.append(info)
        if not proposal:
            continue
        quality = report(base,proposal)
        info.update(quality=quality, step=k)
        if min(quality["room"].values())>=-28:
            bank.append(proposal)
            incumbent, status = dispatch(base,incumbent,proposal,seed+19*k,log)
            info["dispatch"] = status
            clean_replay = (
                not status.get("skip")
                and not status.get("rejected")
                and "pending" in status
                and not any(status["pending"])
            )
            if status.get("promoted"):
                candidate = realized_trails(base,incumbent)
                if candidate:
                    best = candidate
                    bank.append(candidate)
            elif (clean_replay and min(quality["room"].values())>=0 and
                  quality["value"]>report(base,best)["value"] and abs(quality["food"])<1650):
                best = proposal
        log("relief",info)
    if perf_counter() < deadline-165:
        from solver.alternative.fourth_connect import connect
        incumbent,best,history = connect(base,incumbent,best,bank,seed,deadline,log)
        data.append(dict(connect=history))
    return incumbent,best,data
