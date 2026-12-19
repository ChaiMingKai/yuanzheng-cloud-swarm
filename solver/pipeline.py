"""Map-Agnostic Low-OTM End-to-End Pipeline.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Strictly enforces `StrictZeroSeedGuard` on every solver run and sealed verification.

Architecture:
  Stage 1 (`opening`): Joint Steiner-Chord multi-team openings (`planner.generate_openings`)
      plus low-cost map-agnostic 1-WM 3-team exact Steiner openings (`steiner_milp`).
  Stage 2 (`macro`): Low-OTM macro skeletons (`run_macro` variants 312/314/32 with en-route
      inner-302 capture) refined via `rethread_and_harvest(flavor=21, wing=None,
      defer_wm_to_exact_dp=True, enroute_302=True)` combining clean free-paver rethreading
      with exact live coupled 2-carrier WM + Mid-Tour L6 Drain + L5 Bridge DP.
  Stage 3 (`sweep_polish`): Parallel Stage-3 sweep via `finish_sweep` (cross-crew MILP
      `splice_regions`, `refit_sweep` protecting open-end net-positive bonus 302 merchants,
      unclamped surplus ear MILP, and multi-checkpoint suffix rebuilds).
  Stage 4 (Verification & Diagnostics): Dual sealed verification (`verify_universal_route` +
      `verify_solver_route`), `solver.verify.profile`, and `solver.diagnostics`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import concurrent.futures
import json
from pathlib import Path
import time
from typing import Any

from solver.core.ledger import compute_dual_ledger
from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard, verify_solver_route
from solver.macro.dispatch import replay_prefix
from solver.sweep.global_milp import legalize_opening, macro_inventory, mandatory_missing
from solver.diagnostics import run_leak_diagnostics
from solver.macro.logistics import run_macro
from solver.macro.scorer import score_macro_state, select_diverse_macros
from solver.verify import profile
from solver.macro.sector import (
    execute_live_coupled_wm_harvest,
    rethread_and_harvest,
)
from solver.opening.planner import generate_openings
from solver.opening.steiner_milp import build_steiner_prebagua, default_steiner_configs
from solver.sweep.polish import finish_sweep
from rules_engine.season_adapter import verify_universal_route


def generate_macro_portfolio(
    mm: MapModel,
    ledger: dict[str, Any],
    *,
    max_openings: int = 6,
    keep_diverse: int = 6,
    macro_variants: tuple[int, ...] = (312, 314, 32),
    rethread_flavor: int = 21,
    use_residual_footprint: bool = False,
    submarg_scale: float = 1.0,
    enroute_302: bool = True,
    sector_portfolio: bool = False, opening_configs=None,
) -> list[tuple[float, SimSession, dict[str, Any]]]:
    """Generate, refine, score, and diversely select top low-OTM macro states (100% map-agnostic)."""
    t_s1 = time.time()
    from solver.opening.progression import needs_progression, progression_openings
    low_level = needs_progression(mm)
    if low_level:
        openings = progression_openings(mm, max_openings)
    else:
        configs = opening_configs
        if sector_portfolio:
            from solver.opening.planner import OpeningConfig
            crews = mm.d.level_row(mm.eng.level_for_exp(mm.purchase_exp))["team_count"]
            ids = tuple(range(crews))
            configs = [OpeningConfig("fast", (), False, ids)]
            for i in range(len(mm.wm_towers)):
                for teams in (ids, ids[1:] or ids):
                    configs.append(OpeningConfig(f"tower{i}_teams{len(teams)}", (i,), True, teams,
                                                 otm_weight=1.1, steiner_discount=.35, day_weight=110.))
        openings = generate_openings(mm, max_return=max_openings, configs=configs)
    st_cache: dict[tuple, dict[str, Any] | None] = {}
    for scfg in default_steiner_configs() if opening_configs is None and not sector_portfolio and not low_level else ():
        if (
            len(scfg.wm_indices) == 1
            and scfg.held_boss_mode == "all"
            and scfg.use_scroll_phase_b
            and scfg.swift_idx is None
            and scfg.active_teams == (0, 1, 2)
        ):
            try:
                s_st, m_st = build_steiner_prebagua(mm, scfg, steiner_cache=st_cache)
                if s_st is not None:
                    openings.append((s_st, m_st))
            except Exception as exc:
                print(f"[warn] steiner opening failed on {scfg.name}: {exc}", flush=True)
    print(f"[v11] Stage 1 openings: {len(openings)} kept ({time.time() - t_s1:.1f}s)", flush=True)
    states: list[tuple[float, SimSession, dict[str, Any]]] = []
    seen_lines: set[tuple[str, ...]] = set()

    def _register(sim: SimSession | None, tag: str, opening_name: str) -> None:
        if sim is None:
            return
        inv = macro_inventory(sim)
        if not inv["strategic_complete"]:
            if inv["camp_remaining"] == 0 and inv["unclaimed_supply"] == 0:
                execute_live_coupled_wm_harvest(sim, allow_l5_bridge=True)
                inv = macro_inventory(sim)
        if not inv["sweep_eligible"]:
            return
        sig = tuple(sim.lines)
        if sig in seen_lines:
            return
        seen_lines.add(sig)
        sc = score_macro_state(sim, ledger)
        row = {
            "tag": tag,
            "inventory": inv,
            "opening": opening_name,
            "day": sim.s.day,
            "macro_score": round(sc["score"], 2),
            "estimate": round(sc["portfolio_estimate"], 2),
            "otm": sim.total_otm,
            "camp": sim.camp_food_gained,
            "s1_camps": sc["s1_camps"],
            "s2_camps": sc["s2_camps"],
            "s3_camps": sc["s3_camps"],
            "wm": sim.wm_gained,
            "supply": sim.supply_saved,
            "pure_hv_components": sc["pure_hv_components"],
            "scorer": sc,
        }
        states.append((float(sc["score"]), sim, row))

    seen_openings: set[tuple] = set()
    for op, meta in openings:
        legalize_opening(op)
        osig = (
            op.s.day,
            op.total_otm,
            op.wm_gained,
            op.s.teleport_scrolls,
            frozenset(op.s.occupied_tiles),
        )
        if osig in seen_openings:
            continue
        seen_openings.add(osig)
        oname = str(meta["variant"])
        if sector_portfolio:
            from solver.macro.sector import SectorMacroConfig, SectorMacroPlanner
            sector = op.clone()
            SectorMacroPlanner(sector, SectorMacroConfig(name="sector", s2_cliff_w=240., wm_l5_bridge=True)).run()
            _register(sector, f"{oname}_sector", oname)
            print(f"Sector {oname} day={sector.s.day} merit={sector.wm_gained} camp={sector.camp_food_gained}", flush=True)
            continue
        for mv in macro_variants:
            s_m = op.clone()
            try:
                run_macro(s_m, variant=mv)
                _register(s_m, f"{oname}_m{mv}", oname)
            except Exception as exc:
                print(f"[warn] run_macro failed on {oname}_m{mv}: {exc}", flush=True)
                continue
            try:
                rths = rethread_and_harvest(
                    s_m,
                    flavor=rethread_flavor,
                    wing=None,
                    defer_wm_to_exact_dp=True,
                    allow_l5_bridge=True,
                    use_residual_footprint=use_residual_footprint,
                    submarg_scale=submarg_scale,
                    enroute_302=enroute_302,
                )
                for rtag, s_rth in rths:
                    _register(s_rth, f"{oname}_m{mv}_{rtag}", oname)
            except Exception as exc:
                print(f"[warn] rethread_and_harvest failed on {oname}_m{mv}: {exc}", flush=True)

    if not states:
        return []
    chosen = select_diverse_macros(states, keep=min(keep_diverse, len(states)))
    print(
        f"[v11] Stage 2 macros: {len(states)} candidates -> {len(chosen)} selected "
        f"(top={chosen[0][2]['tag']} score={chosen[0][2]['macro_score']:.2f} "
        f"otm={chosen[0][2]['otm']} camp={chosen[0][2]['camp']}) ({time.time() - t_s1:.1f}s)",
        flush=True,
    )
    return chosen


def _sweep_worker(job) -> dict[str, Any]:
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "1"
    scenario, tag, seed, mode, seconds, prefix_lines, out_dir_s, open_m = job
    season_id = scenario.season_id
    out_dir = Path(out_dir_s)
    t0 = time.time()
    with StrictZeroSeedGuard(out_dir):
        mm = scenario.model()
        start = replay_prefix(SimSession(mm), prefix_lines)
        _, sim, sweep = finish_sweep(
            start,
            seed=seed,
            seconds=seconds,
            details={"macro": tag, "mode": mode, "open_m": open_m},
            mode=mode,
            toll=2.5,
            price_rounds=2,
            exchanges=3,
            capacity=False,
            suffix=(25, 15),
            use_splice=True,
            region_attempts=20,
            splice_attempts=20,
            surplus_boost=True,
            include_open_end_merchants=open_m,
            verbose=False,
        )
        from solver.sweep.otm_tail import optimize_tail
        sim, tail = optimize_tail(sim)
        elig = sim.eng.season_over(sim.s) and sim.s.purchased_exp == mm.purchase_exp
        if not elig:
            raise ValueError("Sweep did not close the configured scenario")
        exp = int(sim.pure_exp())
        food = int(sim.s.food)
        otm = int(sim.total_otm)
        rtag = f"{tag}_{mode}_om{int(open_m)}_s{seed}"
        rpath = out_dir / f"S{season_id}_{exp}_{food}f_{rtag}.txt"
        rpath.write_text("\n".join(sim.lines) + "\n", encoding="utf-8")
        pf = profile(mm, sim.lines)
        return {
            "tag": rtag,
            "macro": tag,
            "eligible": elig,
            "pure_exp": exp,
            "factor": sweep["factor"],
            "replay": sweep["replay"],
            "splice": sweep["splice_stats"],
            "tail": tail,
            "food": food,
            "otm": otm,
            "wm": int(sim.wm_gained),
            "camp": int(sim.camp_food_gained),
            "supply": int(sim.supply_saved),
            "merchants": sum(1 for u in sim.s.occupied_tiles if mm.d.tiles[u].type == 302),
            "missing": mandatory_missing(sim),
            "by_phase": pf["by_phase"],
            "elapsed_s": round(time.time() - t0, 1),
            "file": str(rpath),
        }


def run_pipeline(
    season_id: int,
    purchase_exp: int,
    out_dir: Path,
    *,
    max_openings: int = 8,
    keep_diverse: int = 4,
    seeds: tuple[int, ...] = (0, 2),
    modes: tuple[str, ...] = ("full", "pruned"),
    seconds: float = 12.0,
    workers: int = 3,
    open_end_merchants: bool = True,
    start_grid_override=None, starting_food=None, playable_days=None, tower_buff_override=None,
    smoke_limit: int | None = None, sector_portfolio: bool = False, opening_configs=None,
) -> dict[str, Any]:
    """Run full map-agnostic v11 pipeline under StrictZeroSeedGuard and double-verify champion."""
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(4, int(workers)))
    with StrictZeroSeedGuard(out_dir):
        mm = MapModel(season_id, purchase_exp, start_grid_override=start_grid_override, starting_food=starting_food,
                      playable_days=playable_days, tower_buff_override=tower_buff_override)
        selected = []
        if smoke_limit is None:
            ledger = compute_dual_ledger(season_id, purchase_exp, **mm.scenario.options())
            selected = generate_macro_portfolio(
                mm, ledger, max_openings=max_openings, keep_diverse=keep_diverse, sector_portfolio=sector_portfolio, opening_configs=opening_configs
            )
        jobs = []
        for _, sim_m, row in selected:
            lines = list(sim_m.lines)
            for mode in modes:
                for seed in seeds:
                    jobs.append(
                        (mm.scenario, row["tag"], seed, mode, seconds, lines, str(out_dir), open_end_merchants)
                    )

    results: list[dict[str, Any]] = []
    if not jobs and smoke_limit is None:
        raise ValueError("Full solve produced no sweep jobs")
    if not jobs:
        from solver.opening.progression import progress
        with StrictZeroSeedGuard(out_dir):
            sim = progress(mm, limit=smoke_limit)
            path = out_dir / f"progress_{season_id}_{purchase_exp}.txt"
            path.write_text("\n".join(sim.lines) + "\n", encoding="utf-8")
            results.append(dict(tag="progress", file=str(path), eligible=sim.eng.season_over(sim.s),
                                pure_exp=sim.pure_exp(), merchants=len(sim.s.traded_merchants),
                                food=sim.s.food, otm=sim.total_otm))
    if jobs:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_sweep_worker, jobs):
                results.append(res)
                print(
                    f"[v11] {res['tag']} | exp={res['pure_exp']} f={res['food']} otm={res['otm']} "
                    f"m302={res['merchants']} elig={res['eligible']} ({res['elapsed_s']}s)",
                    flush=True,
                )

    results.sort(key=lambda r: (r["eligible"], r["pure_exp"], r["merchants"], -r["food"], -r["otm"]), reverse=True)
    summary: dict[str, Any] = {
        "season_id": season_id,
        "purchase_exp": purchase_exp,
        "macros": [r for _, _, r in selected],
        "sweeps": results,
    }
    if results:
        best = results[0]
        with StrictZeroSeedGuard(out_dir):
            from rules_engine.season_adapter import make_season_engine
            v_solv = verify_solver_route(best["file"], season_id=season_id, purchase_exp=purchase_exp,
                                         **mm.scenario.options())
            standard = make_season_engine(season_id, start_grid_override=mm.start_tile,
                                          tower_buff_override=mm.tower_buff_override)
            v_univ = None
            if standard.season_days == mm.playable_days and standard.initial_state().food == mm.s0.food:
                v_univ = verify_universal_route(best["file"], season_id=season_id, purchase_exp=purchase_exp,
                                                start_grid_override=mm.start_tile, tower_buff_override=mm.tower_buff_override,
                                                verify_trial_loadout=True, allow_legacy_split_otm=False)
                for key in ("pure_exp", "food_left", "closed_days", "occupied_count", "total_otm_food"):
                    if v_solv[key] != v_univ[key]:
                        raise ValueError(f"Verifier disagreement on {key}")
            if v_solv["closed_days"] != mm.playable_days or v_solv["pure_exp"] != best["pure_exp"]:
                raise ValueError("Sweep result differs from strict replay")
            diag = profile(mm, Path(best["file"]).read_text(encoding="utf-8").splitlines())
            summary["champion"] = {
                **best,
                "scenario": v_solv["scenario"],
                "verify_universal": None if v_univ is None else {k: v_univ[k] for k in ("pure_exp", "food_left", "total_otm_food", "war_merit_bonus", "camp_food", "closed_days")},
                "verify_solver": {k: v_solv[k] for k in ("purchase_exp", "weekly_claimed_total", "pure_exp", "food_left", "total_otm_food", "war_merit_bonus", "camp_food", "closed_days")},
                "diagnostics": diag,
            }
    (out_dir / "v11_pipeline_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Map-Agnostic Low-OTM Solver Pipeline")
    ap.add_argument("--season", type=int, default=23)
    ap.add_argument("--purchase-exp", type=int, default=190 * 100)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-openings", type=int, default=6)
    ap.add_argument("--keep-diverse", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=3)
    from solver.core.scenario import add_options, options
    add_options(ap)
    ap.add_argument("--smoke-limit", type=int)
    ap.add_argument("--sector-portfolio", action="store_true")
    args = ap.parse_args()
    run_pipeline(
        args.season,
        args.purchase_exp,
        Path(args.out_dir),
        max_openings=args.max_openings,
        keep_diverse=args.keep_diverse,
        seconds=args.seconds,
        workers=args.workers, smoke_limit=args.smoke_limit, sector_portfolio=args.sector_portfolio,
        **options(args),
    )


if __name__ == "__main__":
    main()
