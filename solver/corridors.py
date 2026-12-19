"""Reproducible arm of the search, from a fresh scenario to strict export."""
from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from solver.core.model import MapModel, StrictZeroSeedGuard, verify_solver_route
from solver.core.named_moves import use_named_moves
from solver.core.scenario import add_options, options
from solver.macro.camp_tours import assignments, harvest_reserve, paired_harvest, pave
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.opening.branch_births import gateways
from solver.opening.corridors import departures
from solver.sweep.otm_tail import optimize_tail
from solver.sweep.polish import finish_sweep


def candidate(m, *, gate, approach, partition, split=False, urgency=1., drain=.25,
              repeat=1., hurry=False, reserve=False, min_bridge=6, markets=False,
              relay=False, hold_leaves=False, flank_camps=True, pair_supply=False,
              return_trade=False, share_badges=False):
    entries = gateways(m)
    if not 0 <= gate < len(entries):
        return
    entry = entries[gate]
    leaves = []
    tower = None
    if hold_leaves:
        region = m.bfs_dist(m.portals[entry])
        leaves = [v for v in m.badge_bosses if v in region and m.G.degree(v) == 1]
        towers = [v for v, n in m.wm_towers if v in m.bfs_dist(entry) and n > len(leaves)]
        if not leaves or not towers:
            return
        home = m.bfs_dist(entry)
        local = [v for v in m.badges if v in home]
        tower = min(towers, key=lambda v: (dict(m.wm_towers)[v],
                                          min((m.bfs_dist(v)[u] for u in local), default=0)))
    s = departures(m, entry, variant=approach, split=split, flank_camps=flank_camps,
                   markets=markets, junctions=relay, relay_swift=relay,
                   hold=leaves, tower=tower, spend_local=hold_leaves, share_badges=share_badges)
    if not s:
        return
    jobs = next(islice(assignments(s, return_markets=relay), partition, partition + 1), None)
    if not jobs:
        return
    held = sorted(dict(m.supply_towers)) if reserve or pair_supply else []
    s = pave(use_named_moves(s), jobs, urgency=urgency, drain=drain, hurry=hurry,
             reserve=held, repeat=repeat, return_weights=(6., .3, 1.) if relay else None,
             return_trade=return_trade)
    if pair_supply or (reserve and hold_leaves):
        return paired_harvest(s, separate=not pair_supply) if s else None
    if not s or not execute_live_coupled_wm_harvest(s, prefer_max=True, min_bridge_level=min_bridge):
        return
    for tower in held:
        s = harvest_reserve(s, tower)
        if not s:
            return
    return s


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m solver corridors")
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--purchase-exp", type=int, required=True)
    add_options(p)
    p.add_argument("--gate", type=int, default=1)
    p.add_argument("--approach", type=int, default=1)
    p.add_argument("--partition", type=int, default=1)
    p.add_argument("--split", action="store_true")
    p.add_argument("--share-badges", action="store_true", help="Split mainland badges between two crews")
    p.add_argument("--hurry", action="store_true")
    p.add_argument("--markets", action="store_true")
    p.add_argument("--return-trade", action="store_true", help="Visit a remote market after the last camp")
    p.add_argument("--relay", action="store_true", help="Relay Swift and price returning badge branches")
    p.add_argument("--hold-leaves", action="store_true", help="Reserve remote leaf bosses for a merit carrier")
    p.add_argument("--badges-only", action="store_true", help="Omit optional camps from the badge tour")
    p.add_argument("--reserve", action="store_true", help="Delay supply for maximum-tier chains")
    p.add_argument("--pair-supply", action="store_true", help="Activate delayed supply between training and bosses")
    p.add_argument("--urgency", type=float, default=1.)
    p.add_argument("--drain", type=float, default=.25)
    p.add_argument("--repeat", type=float, default=1.)
    p.add_argument("--min-bridge", type=int, default=6)
    p.add_argument("--seconds", type=float, default=22.)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mode", choices=("full", "pruned"), default="pruned")
    p.add_argument("-o", "--output", type=Path, required=True)
    ns = p.parse_args(argv)
    if min(ns.partition, ns.approach, ns.drain) < 0 or min(ns.urgency, ns.repeat, ns.seconds) <= 0:
        p.error("Invalid search weights, ranks or time budget")
    path = ns.output.resolve()
    path.parent.mkdir(exist_ok=True, parents=True)
    best = -1
    with StrictZeroSeedGuard(path.parent):
        m = MapModel(ns.season, ns.purchase_exp, **options(ns))
        s = candidate(m, gate=ns.gate, approach=ns.approach, partition=ns.partition,
                      split=ns.split, hurry=ns.hurry, reserve=ns.reserve, urgency=ns.urgency,
                      drain=ns.drain, repeat=ns.repeat, min_bridge=ns.min_bridge, markets=ns.markets,
                      relay=ns.relay, hold_leaves=ns.hold_leaves, flank_camps=not ns.badges_only,
                      pair_supply=ns.pair_supply, return_trade=ns.return_trade,
                      share_badges=ns.share_badges)
        if not s:
            p.error("No feasible plan for this partition and scenario")

        def publish(sim):
            nonlocal best
            if sim.pure_exp() <= best:
                return
            with NamedTemporaryFile(dir=path.parent, mode="w", suffix=".txt", delete=False,
                                    encoding="utf-8", newline="\n") as stream:
                tmp = Path(stream.name)
                stream.write("\n".join(sim.lines) + "\n")
            try:
                report = verify_solver_route(tmp, season_id=m.season_id, purchase_exp=m.purchase_exp,
                                             verbose=False, **m.scenario.options())
                if (report["pure_exp"] != sim.pure_exp() or report["closed_days"] != m.playable_days
                        or not report["trial_loadout_verified"]):
                    raise ValueError("Strict export mismatch")
                tmp.replace(path)
                best = sim.pure_exp()
                print("Verified", best, "food remaining", sim.s.food, flush=True)
            finally:
                tmp.unlink(missing_ok=True)

        _, result, _ = finish_sweep(s, ns.seed, ns.seconds, {}, mode=ns.mode,
                                    price_merchants=ns.relay, on_candidate=publish)
        result, _ = optimize_tail(result)
        publish(result)
    return 0
