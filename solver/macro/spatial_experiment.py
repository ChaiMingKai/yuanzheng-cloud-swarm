"""Independent S25 map-only experiment using the public audit gate.

python -X utf8 -m solver.macro.spatial_experiment --out results/s25_next_spatial/new
"""
import argparse
import json
import time
from pathlib import Path

from scripts.spatial_s25 import BlindSearch
from scripts.audit_s25 import audit, check_profile
from scripts.s25_account import account_model
from solver.core.model import scenario_snapshot
from solver.macro.spatial_islands import branch_shops, island_macros, preserve_core
from solver.opening.rush_relay import relays
from solver.sweep.global_milp import portfolio_estimate
from solver.sweep.polish import finish_sweep


def run(args):
    t0 = time.perf_counter()

    def log(*items):
        print(round(time.perf_counter() - t0, 2), *items, flush=True)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with BlindSearch(out):
        m = account_model()
        check_profile(scenario_snapshot(m.eng, m.purchase_exp))
        if args.strategy in ('branch', 'transfer', 'core'):
            choices = list(branch_shops(m, log=log))
            ledger = dict(weekly_exp=m.eng.weekly_plan.total*len({
                m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days+1)}))
            s, op = max(choices, key=lambda x: portfolio_estimate(x[0], ledger))
        else:
            choices = [(s, meta) for s, meta in relays(m, defer=True)
                       if meta["speed"] and s.s.day <= m.s1_end]
            s, op = min(choices, key=lambda pair: (
                pair[0].s.day, pair[0].total_otm,
                m.bfs_dist(pair[0].s.team(0).tile_id).get(pair[1]['deferred'], len(m.G))))
        log('opening', s.s.day, s.s.food, op)
        extended = args.strategy == 'endpoint'
        candidates = island_macros(s, trials=args.trials, keep=6, log=log, extend=extended,
                                   transfer=args.strategy in ('transfer', 'core'))
        if args.strategy == 'core':
            from itertools import islice
            b, plan = preserve_core(s, islice(candidates, 3), log=log)
        else:
            b, plan = next(candidates)
        log('selected', plan)
        _, r, _ = finish_sweep(
            b, seed=args.seed, seconds=5, details={}, mode='pruned',
            toll=2.75 if extended else 3.4, price_rounds=1, exchanges=1,
            suffix=(), use_splice=True, region_attempts=10, splice_attempts=10)
        r.close_remaining_days()
        path = out / 'route.txt'
        path.write_text('\n'.join(r.lines)+'\n', encoding='utf8')
    duration = time.perf_counter()-t0
    doc = audit(path, out / 'audit', m)
    assert (doc['pure_exp'], doc['food_left'], doc['occupied_count']) == (
        r.pure_exp(), r.s.food, len(r.s.occupied_tiles))
    metrics = dict(score=doc['pure_exp'], sha256=doc['sha256'], search_s=round(duration, 3),
                   audit_s=doc['seconds'], total_s=round(time.perf_counter()-t0, 3),
                   opening=op, plan=plan, seed=args.seed, trials=args.trials, strategy=args.strategy)
    (out / 'run.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    log("verified", metrics['score'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--trials', type=int, default=9)
    parser.add_argument('--strategy', choices=('shops', 'branch', 'endpoint', 'transfer', 'core'),
                        default='shops')
    run(parser.parse_args())
