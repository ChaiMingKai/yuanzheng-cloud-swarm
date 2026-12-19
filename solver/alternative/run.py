"""Run an isolated S25 search and validate the candidates from day one."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

T0 = time.perf_counter()
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"

from scripts.s25_account import START_TILE, account_model
from solver.core.model import scenario_snapshot, verify_solver_route
from solver.sweep.global_milp import StrictZeroSeedGuard, legalize_opening, portfolio_estimate
from solver.sweep.polish import finish_sweep
from solver.opening.junction import junction_openings
from solver.macro.access_tours import tour_portfolio
from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import apply_buy_level, make_season_engine, parse_txt_route_actions

BASE = Path(__file__).resolve().parents[2] / "results" / "s25_alternative"


class Isolated(StrictZeroSeedGuard):
    def _is_blocked(self, target):
        if super()._is_blocked(target):
            return True
        try:
            path = Path(target).resolve()
        except (TypeError, ValueError, OSError):
            return False
        return ("human" in path.name.lower() or
                "results" in {part.casefold() for part in path.parts}
                and self.allowed_output_dir not in path.parents)


def log(*args):
    print(round(time.perf_counter()-T0, 2), *args, flush=True)


def audit(path):
    if not __debug__:
        raise RuntimeError("Full validation requires assertions enabled")
    eng = make_season_engine(25, start_grid_override=START_TILE)
    state = eng.initial_state()
    days, week = [], Counter()
    paid = 0
    raw = path.read_text(encoding="utf8").splitlines()
    assert raw and raw[0].startswith("# ")
    assert json.loads(raw[0][2:]) == scenario_snapshot(eng, 19000)
    parsed = parse_txt_route_actions(raw)
    for i, a in enumerate(parsed, 1):
        kind, t = a["kind"], a.get("team_id")
        if kind == "BUY_LEVEL":
            state = apply_buy_level(eng, state, t, a["amount"])
            paid += a["amount"]
            continue
        if kind == "CLAIM_WEEKLY":
            week[eng.calendar.cycle_of(state.day)] += a["amount"]
        if kind == "END_DAY":
            days.append([state.day, i, state.food, state.exp-paid, len(state.occupied_tiles),
                         state.teleport_scrolls, *[v.tile_id for v in state.teams]])
        if a.get("target_tile_id") is not None and state.current_team_id != t:
            state = eng.apply(state, Action(ActionKind.SELECT_TEAM, team_id=t), allow_gaps=False).state
        act = Action(ActionKind[kind], team_id=t, target_tile_id=a.get("target_tile_id"),
                     amount=a.get("amount"), family=MovementFamily[a["family"]] if a.get("family") else None)
        result = eng.apply(state, act, allow_gaps=False)
        if kind == "TELEPORT":
            assert not result.gaps, (i, a, result.gaps)
        state = result.state
    assert eng.season_over(state) and [d[0] for d in days] == list(range(1, 98))
    assert paid == 19000 and len(week) == 15 and set(week.values()) == {500}
    report = verify_solver_route(path, season_id=25, purchase_exp=paid, start_grid_override=START_TILE,
                                 verbose=False)
    assert (report["pure_exp"], report["food_left"], report["occupied_count"]) == (
        state.exp-paid, state.food, len(state.occupied_tiles))
    return dict(solver=report, actions=len(parsed), daily=days, weekly=dict(week),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), allow_gaps=False)


def emit(out, tag, sim, meta):
    sim.close_remaining_days()
    path = out / (tag+".txt")
    scenario = scenario_snapshot(sim.eng, sim.mm.purchase_exp)
    header = "# " + json.dumps(scenario, ensure_ascii=False)
    path.write_text("\n".join([header, *sim.lines, ""]), encoding="utf8")
    elapsed = time.perf_counter()-T0
    doc = audit(path)
    assert doc["solver"]["scenario"] == scenario
    assert (doc["solver"]["pure_exp"], doc["solver"]["food_left"],
            doc["solver"]["occupied_count"], doc["solver"]["war_merit_bonus"]) == (
        sim.pure_exp(), sim.s.food, len(sim.s.occupied_tiles), sim.wm_gained)
    doc.update(meta=meta, wm_gained=sim.wm_gained, supply_saved=sim.supply_saved,
               search_s=elapsed, elapsed_s=time.perf_counter()-T0, command=sys.orig_argv)
    path.with_suffix(".json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    log("verified", path, doc["solver"]["pure_exp"], doc["actions"], doc["solver"]["food_left"])


def estimate(s):
    cycles = {s.eng.calendar.cycle_of(d) for d in range(1, s.mm.playable_days+1)}
    return portfolio_estimate(s, {"weekly_exp": len(cycles)*s.eng.weekly_plan.total})


def distinct(items, width, signature):
    best = {}
    for value, s, meta in items:
        k = signature(s, meta)
        if k not in best or value > best[k][0]:
            best[k] = (value, s, meta)
    return sorted(best.values(), key=lambda x: -x[0])[:width]


def search(out, m, seed):
    order = sorted(m.inter_portals, key=lambda p: min(m.bfs_dist(m.start_tile).get(u, 999) for u in p))
    for n, exclude in enumerate(((), order[0][:1])):
        first = []
        for s, info in junction_openings(m, keep=5, exclude=exclude):
            legalize_opening(s)
            first.append((estimate(s), s, info))
        fronts = distinct(first, 4, lambda s, meta: (meta["tower"], meta["terminal"], meta["portals"][0]))
        log("junctions", n, len(first), [(round(v), info) for v, s, info in fronts])
        pool = []
        for j, (value, s, info) in enumerate(fronts):
            for b, meta in tour_portfolio(s, seed=seed+j, tries=10, keep=2, supply_exits=True):
                pool.append((estimate(b), b, dict(opening=info, tour=meta)))
                log("front", j, round(pool[-1][0]), b.s.day, b.total_otm, b.wm_gained)
        for v, b, meta in distinct(pool, 1, lambda s, meta: meta["opening"]["tower"]):
            log("sweep", round(v))
            _, r, _ = finish_sweep(b, seed=seed, seconds=5, details={}, price_rounds=1, exchanges=1,
                                   suffix=(), region_attempts=8, splice_attempts=8)
            emit(out, "junction"+str(n), r, meta)


def run(searcher):
    if len(sys.argv) < 3:
        raise SystemExit("Expected a new run name and an integer random seed")
    out = BASE / sys.argv[1]
    if out.parent != BASE or not __debug__:
        raise ValueError("Use a new direct child of the output folder and enable Python assertions")
    out.mkdir(parents=True, exist_ok=False)
    with Isolated(out):
        m = account_model()
        log("profile", scenario_snapshot(m.eng, m.purchase_exp), sys.orig_argv)
        assert (m.start_tile, m.playable_days, m.s0.food, m.eng.weekly_plan.total) == (START_TILE, 97, 6800, 500)
        searcher(out, m, int(sys.argv[2]))


if __name__ == "__main__":
    run(search)
