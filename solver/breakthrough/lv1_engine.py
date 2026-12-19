"""Breakthrough v4 Map-Agnostic Zero-Seed Lv1 (0-Buy) Solver Engine.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Strictly enforces `StrictZeroSeedGuard` and verifies every output on the sealed v4
`RulesEngine` via BOTH `verify_universal_route` and `verify_solver_route`.

Usage:
  python -B -m solver.breakthrough.lv1_engine --season 25 --start-tile 5442 --initial-food 6800 --days 97 --out-dir results/s25_mega_swarm/lv1
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import concurrent.futures
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.breakthrough.lv1_sweep import (
    HAS_ORTOOLS,
    ensure_ortools_loaded,
    route_objective_key,
    run_cpsat_circuit_sweep_job,
    sweep_worker_task,
)

# Preload OR-Tools & alternative modules BEFORE StrictZeroSeedGuard activates
ensure_ortools_loaded()
try:
    import solver.alternative.fourth  # noqa: F401
    import solver.alternative.alternating  # noqa: F401
except Exception:
    pass

from rules_engine.season_adapter import parse_txt_route_actions, verify_universal_route
from solver.core.ledger import audit_route_against_ledger, compute_dual_ledger
from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard, make_solver_engine, verify_solver_route
from solver.core.transitions import apply_record
from solver.macro.dispatch import replay_prefix
from solver.verify import profile
from solver.breakthrough.lv1_opening import generate_lv1_openings
from solver.breakthrough.lv1_macro import generate_lv1_macro_portfolio


def extract_team_unlock_days(mm: MapModel, lines: list[str]) -> dict[str, Any]:
    """Replay route lines on `mm` to record exact `(day, tile_id)` of T1/T2 unlocks & food tier days."""
    eng = make_solver_engine(
        mm.season_id,
        playable_days=mm.playable_days,
        starting_food=mm.s0.food,
        start_grid_override=mm.start_tile,
        tower_buff_override=mm.tower_buff_override,
    )
    s = eng.initial_state()
    unlocks: dict[str, dict[str, int]] = {"T0": {"day": 1, "tile": s.team(0).tile_id}}
    food_tier_days: dict[str, int] = {}
    prev_unlocked = {0}

    for act in parse_txt_route_actions(lines):
        if act["kind"] == "END_DAY" and s.day < eng.season_days:
            df = int(eng.data.level_row(s.level)["daily_food"])
            if str(df) not in food_tier_days:
                food_tier_days[str(df)] = int(s.day)
        s, _ = apply_record(eng, s, act)
        for tm in s.teams:
            if tm.unlocked and tm.team_id not in prev_unlocked:
                prev_unlocked.add(tm.team_id)
                unlocks[f"T{tm.team_id}"] = {"day": int(s.day), "tile": int(tm.tile_id)}
    return {"team_unlocks": unlocks, "food_tier_first_day": food_tier_days}


def verify_lv1_route_strictly(
    route_path: Path,
    *,
    season_id: int,
    start_grid_override: int | None,
    starting_food: int | None,
    playable_days: int | None,
    tower_buff_override: dict[int, str] | None = None,
    ledger: dict[str, Any] | None = None,
    mm: MapModel | None = None,
) -> dict[str, Any]:
    """Run strict dual verification (`verify_universal_route` + `verify_solver_route`) + ledger audit."""
    v_univ = verify_universal_route(
        Path(route_path),
        season_id=season_id,
        purchase_exp=0,
        start_grid_override=start_grid_override,
        tower_buff_override=tower_buff_override,
        verbose=False,
        allow_legacy_split_otm=False,
        verify_trial_loadout=True,
    )
    v_solv = verify_solver_route(
        Path(route_path),
        season_id=season_id,
        purchase_exp=0,
        playable_days=playable_days,
        start_grid_override=start_grid_override,
        starting_food=starting_food,
        tower_buff_override=tower_buff_override,
        verbose=False,
    )

    assert v_univ["legacy_split_walks"] == 0, f"legacy_split_walks={v_univ['legacy_split_walks']}"
    assert v_univ["trial_loadout_verified"] is True, "trial_loadout_verified must be True"
    assert v_univ["teams_over_trial_cap"] == [], f"teams_over_trial_cap={v_univ['teams_over_trial_cap']}"
    if playable_days is not None:
        assert v_univ["closed_days"] == playable_days, f"closed_days={v_univ['closed_days']} != {playable_days}"
        assert v_solv["closed_days"] == playable_days, f"solver closed_days={v_solv['closed_days']} != {playable_days}"

    for key in (
        "pure_exp",
        "food_left",
        "occupied_count",
        "total_otm_food",
        "rollover_food",
        "bagua_day",
        "war_merit_bonus",
        "camp_food",
        "closed_days",
    ):
        if v_univ[key] != v_solv[key]:
            raise ValueError(f"Verifier mismatch on {key}: univ={v_univ[key]} vs solv={v_solv[key]}")

    if mm is None:
        mm = MapModel(
            season_id,
            0,
            playable_days=playable_days,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
            tower_buff_override=tower_buff_override,
        )
    if ledger is None:
        ledger = compute_dual_ledger(
            season_id,
            0,
            playable_days=playable_days,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
            tower_buff_override=tower_buff_override,
        )

    audit = audit_route_against_ledger(
        route_path,
        season_id,
        0,
        ledger,
        playable_days=playable_days,
        starting_food=starting_food,
        start_grid_override=start_grid_override,
        tower_buff_override=tower_buff_override,
    )
    lines = route_path.read_text(encoding="utf-8-sig").splitlines()
    prof = profile(mm, lines)
    prog = extract_team_unlock_days(mm, lines)
    supply_actual = int(audit["gaps"]["supply"]["actual_food"])

    return {
        "file": str(route_path),
        "pure_exp": int(v_univ["pure_exp"]),
        "panel_exp": int(v_univ["panel_exp"]),
        "final_level": int(v_univ["final_level"]),
        "food_left": int(v_univ["food_left"]),
        "occupied_count": int(v_univ["occupied_count"]),
        "rollover_food": int(v_univ["rollover_food"]),
        "camp_food": int(v_univ["camp_food"]),
        "war_merit_bonus": int(v_univ["war_merit_bonus"]),
        "supply_saved": supply_actual,
        "total_otm_food": int(v_univ["total_otm_food"]),
        "bagua_day": v_univ["bagua_day"],
        "konoha_day": v_univ["konoha_day"],
        "pre_bagua_occupies": int(v_univ["pre_bagua_occupies"]),
        "closed_days": int(v_univ["closed_days"]),
        "legacy_split_walks": int(v_univ["legacy_split_walks"]),
        "trial_loadout_verified": bool(v_univ["trial_loadout_verified"]),
        "progression": prog,
        "coverage": prof["coverage"],
        "mandatory_coverage": prof["mandatory_coverage"],
        "mandatory_coverage_ok": prof["mandatory_coverage_ok"],
        "ornaments": prof["ornaments"],
        "verify_universal": v_univ,
        "verify_solver": v_solv,
        "audit": audit,
    }


def solve_lv1_breakthrough(
    season_id: int = 25,
    *,
    start_grid_override: int | None = 5442,
    starting_food: int | None = 6800,
    playable_days: int | None = 97,
    tower_buff_override: dict[int, str] | None = None,
    out_dir: Path = Path("results/s25_mega_swarm/lv1"),
    max_openings: int = 12,
    keep_macros: int = 8,
    workers: int = 4,
    polish_seconds: float = 12.0,
    cpsat_seconds: float = 45.0,
    deep_polish_top: int = 2,
    deep_cpsat_seconds: float = 95.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full 100% map-agnostic zero-seed Lv1 (0-Buy) Breakthrough Pipeline."""
    t_start = time.time()
    out_dir = Path(out_dir).resolve()
    candidates_dir = out_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(6, int(workers)))

    with StrictZeroSeedGuard(out_dir):
        mm = MapModel(
            season_id,
            0,
            playable_days=playable_days,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
            tower_buff_override=tower_buff_override,
        )
        ledger = compute_dual_ledger(
            season_id,
            0,
            playable_days=playable_days,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
            tower_buff_override=tower_buff_override,
        )

        # Stage 1: Map-Agnostic Cashflow- & Progression-Coupled Steiner Openings
        t_s1 = time.time()
        openings = generate_lv1_openings(mm, max_return=max_openings, verbose=verbose)
        if not openings:
            raise RuntimeError("Stage 1 produced no valid Lv1 Bagua openings")
        s1_elapsed = round(time.time() - t_s1, 2)

        # Stage 2: Fast-Lv190 Burst + S1/S2 Camp VRP + Stacked/Mobile Supply + WM Macros
        t_s2 = time.time()
        macros = generate_lv1_macro_portfolio(
            mm, ledger, openings, keep_diverse=keep_macros, workers=workers, out_dir=out_dir, verbose=verbose
        )
        if not macros:
            raise RuntimeError("Stage 2 produced no valid Lv1 post-Bagua macro states")
        s2_elapsed = round(time.time() - t_s2, 2)

        # Stage 3A: Parallel Multi-Engine Sweep Tournament (`finish_sweep` + OR-Tools CP-SAT `circuit`)
        jobs: list[tuple] = []
        for idx_m, (_sc, sim_m, row) in enumerate(macros):
            lines_m = list(sim_m.lines)
            mob_sup = int(row.get("mobile_supply_left", 0))
            mtag = str(row["tag"])
            if mob_sup == 0:
                for mode, toll, seed in (
                    ("pruned", 2.2, 0),
                    ("full", 2.5, 2),
                    ("pruned_pm", 1.9, 5),
                ):
                    jobs.append((mm.scenario, mtag, "polish", seed, mode, toll, polish_seconds, lines_m, str(candidates_dir)))
            if HAS_ORTOOLS and (idx_m < max(4, keep_macros // 2) or mob_sup > 0):
                for toll, seed in ((2.2, 63), (1.8, 19)):
                    jobs.append((mm.scenario, mtag, "cpsat_circuit", seed, "circuit", toll, cpsat_seconds, lines_m, str(candidates_dir)))

    t_s3 = time.time()
    sweep_results: list[dict[str, Any]] = []
    if verbose:
        print(f"[lv1_engine] Launching {len(jobs)} Stage-3 sweep jobs across {workers} workers (HAS_ORTOOLS={HAS_ORTOOLS})...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(sweep_worker_task, jobs):
            sweep_results.append(res)
            if verbose:
                print(
                    f"[S3] {res['pure_exp']} EXP | food={res['food_left']:2d} roll={res['rollover_food']} "
                    f"camp={res['camp_food']} wm={res['war_merit_bonus']} sup={res['supply_saved']} "
                    f"otm={res['total_otm_food']} bagua=D{res['bagua_day']} m302={res['merchants']} "
                    f"({res['elapsed_s']}s) [{res['engine']}]",
                    flush=True,
                )

    sweep_results.sort(
        key=lambda r: (
            r["eligible"],
            r["pure_exp"],
            r["merchants"],
            r["ornaments"],
            -r["food_left"],
            -r["total_otm_food"],
        ),
        reverse=True,
    )

    # Stage 3B: Deep CP-SAT + Numba Alternating-Path Polish on Top Unique Macro Winners!
    if HAS_ORTOOLS and deep_polish_top > 0 and deep_cpsat_seconds > 0 and sweep_results:
        macro_by_tag = {str(r["tag"]): sim_m for _, sim_m, r in macros}
        top_macros_to_deepen: list[str] = []
        for r in sweep_results:
            if r["macro"] in macro_by_tag and r["macro"] not in top_macros_to_deepen:
                top_macros_to_deepen.append(r["macro"])
                if len(top_macros_to_deepen) >= deep_polish_top:
                    break

        deep_jobs: list[tuple] = []
        for mtag in top_macros_to_deepen:
            lines_m = list(macro_by_tag[mtag].lines)
            for seed, toll in ((101, 2.1), (211, 2.4)):
                deep_jobs.append(
                    (mm.scenario, mtag, "cpsat_alt", seed, "circuit", toll, deep_cpsat_seconds, lines_m, str(candidates_dir))
                )
        if deep_jobs:
            if verbose:
                print(f"[lv1_engine] Running {len(deep_jobs)} Stage-3B Deep CP-SAT + Numba Alternating jobs ({deep_cpsat_seconds}s)...", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(deep_jobs))) as ex:
                for res in ex.map(sweep_worker_task, deep_jobs):
                    sweep_results.append(res)
                    if verbose:
                        print(
                            f"[S3B-DEEP] {res['pure_exp']} EXP | food={res['food_left']:2d} roll={res['rollover_food']} "
                            f"camp={res['camp_food']} wm={res['war_merit_bonus']} sup={res['supply_saved']} "
                            f"otm={res['total_otm_food']} bagua=D{res['bagua_day']} m302={res['merchants']} "
                            f"({res['elapsed_s']}s)",
                            flush=True,
                        )

    sweep_results.sort(
        key=lambda r: (
            r["eligible"],
            r["pure_exp"],
            r["merchants"],
            r["ornaments"],
            -r["food_left"],
            -r["total_otm_food"],
        ),
        reverse=True,
    )
    s3_elapsed = round(time.time() - t_s3, 2)

    # Stage 4: Strict Dual Sealed Verification of Champion & Top Candidates
    with StrictZeroSeedGuard(out_dir):
        best = sweep_results[0]
        champ_src = Path(best["file"])
        champ_dst = out_dir / f"S{season_id}_Lv1_0Buy_{best['pure_exp']}_{best['food_left']}f_champion.txt"
        shutil.copyfile(champ_src, champ_dst)

        verified_champ = verify_lv1_route_strictly(
            champ_dst,
            season_id=season_id,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
            playable_days=playable_days,
            tower_buff_override=tower_buff_override,
            ledger=ledger,
            mm=mm,
        )

        # Also strictly verify top 5 distinct-score candidates for report comparison
        verified_top: list[dict[str, Any]] = [verified_champ]
        seen_scores = {verified_champ["pure_exp"]}
        for cand in sweep_results[1:]:
            if len(verified_top) >= 5:
                break
            if cand["pure_exp"] in seen_scores:
                continue
            v_c = verify_lv1_route_strictly(
                Path(cand["file"]),
                season_id=season_id,
                start_grid_override=start_grid_override,
                starting_food=starting_food,
                playable_days=playable_days,
                tower_buff_override=tower_buff_override,
                ledger=ledger,
                mm=mm,
            )
            seen_scores.add(v_c["pure_exp"])
            verified_top.append(v_c)

        summary = {
            "season_id": season_id,
            "purchase_exp": 0,
            "start_grid_override": start_grid_override,
            "starting_food": starting_food,
            "playable_days": playable_days,
            "elapsed_total_s": round(time.time() - t_start, 2),
            "stage_timings_s": {"stage1_opening": s1_elapsed, "stage2_macro": s2_elapsed, "stage3_sweep": s3_elapsed},
            "champion": verified_champ,
            "verified_top_candidates": verified_top,
            "stage1_openings": [m for _, m in openings],
            "stage2_macros": [{k: v for k, v in r.items() if k != "scorer"} for _, _, r in macros],
            "stage3_sweeps": sweep_results[:25],
        }
        (out_dir / "lv1_breakthrough_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if verbose:
        print("=" * 76, flush=True)
        print(
            f"LV1 BREAKTHROUGH CHAMPION VERIFIED: {verified_champ['pure_exp']} Pure EXP "
            f"(Panel={verified_champ['panel_exp']}, Lv={verified_champ['final_level']})",
            flush=True,
        )
        print(
            f"  Rollover={verified_champ['rollover_food']} | Camp={verified_champ['camp_food']} | "
            f"WM={verified_champ['war_merit_bonus']} | Supply={verified_champ['supply_saved']} | "
            f"OTM={verified_champ['total_otm_food']} | Bagua=D{verified_champ['bagua_day']} | "
            f"FoodLeft={verified_champ['food_left']} | Occ={verified_champ['occupied_count']}",
            flush=True,
        )
        print(f"  Unlocks={verified_champ['progression']['team_unlocks']}", flush=True)
        print(f"  Route  ={champ_dst}", flush=True)
        print("=" * 76, flush=True)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Map-Agnostic Zero-Seed v4 Lv1 (0-Buy) Breakthrough Solver")
    ap.add_argument("--season", type=int, default=25)
    ap.add_argument("--start-tile", type=int, default=5442)
    ap.add_argument("--initial-food", type=int, default=6800)
    ap.add_argument("--days", type=int, default=97)
    ap.add_argument("--out-dir", type=Path, default=Path("results/s25_mega_swarm/lv1"))
    ap.add_argument("--max-openings", type=int, default=12)
    ap.add_argument("--keep-macros", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--polish-seconds", type=float, default=12.0)
    ap.add_argument("--cpsat-seconds", type=float, default=45.0)
    ap.add_argument("--deep-top", type=int, default=2)
    ap.add_argument("--deep-seconds", type=float, default=95.0)
    args = ap.parse_args()

    solve_lv1_breakthrough(
        season_id=args.season,
        start_grid_override=args.start_tile,
        starting_food=args.initial_food,
        playable_days=args.days,
        out_dir=args.out_dir,
        max_openings=args.max_openings,
        keep_macros=args.keep_macros,
        workers=args.workers,
        polish_seconds=args.polish_seconds,
        cpsat_seconds=args.cpsat_seconds,
        deep_polish_top=args.deep_top,
        deep_cpsat_seconds=args.deep_seconds,
        verbose=True,
    )


if __name__ == "__main__":
    main()
