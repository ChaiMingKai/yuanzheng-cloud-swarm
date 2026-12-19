"""Portable S25 (Lv1 & Lv190) cloud sweep runner for GitHub Actions `ubuntu-latest`."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from rules_engine.season_adapter import verify_universal_route
from solver.verify import verify_solver_route
from solver.breakthrough.lv1_sweep import (
    route_objective_key,
    run_cpsat_circuit_sweep_job,
    run_polish_sweep_job,
)
from solver.core.model import MapModel, SimSession
from solver.macro.dispatch import replay_prefix
from solver.sweep.otm_tail import optimize_tail


def dual_verify(
    rpath: Path,
    *,
    season_id: int,
    purchase_exp: int,
    starting_food: int,
    playable_days: int,
    start_grid: int,
) -> tuple[bool, dict, str | None]:
    try:
        uv = verify_universal_route(
            rpath,
            season_id=season_id,
            purchase_exp=purchase_exp,
            start_grid_override=start_grid,
            verify_trial_loadout=True,
            verbose=False,
        )
        sv = verify_solver_route(
            rpath,
            season_id=season_id,
            purchase_exp=purchase_exp,
            starting_food=starting_food,
            playable_days=playable_days,
            start_grid_override=start_grid,
            verbose=False,
        )
        if uv["pure_exp"] != sv["pure_exp"] or uv["food_left"] != sv["food_left"]:
            return False, uv, f"mismatch uv=({uv['pure_exp']},{uv['food_left']}) sv=({sv['pure_exp']},{sv['food_left']})"
        return True, uv, None
    except Exception as exc:
        return False, {}, f"{type(exc).__name__}: {exc}"


def verify_and_save(
    sim: SimSession,
    *,
    out_dir: Path,
    season_id: int,
    purchase_exp: int,
    starting_food: int,
    playable_days: int,
    start_grid: int,
    tag: str,
) -> dict:
    sim.close_remaining_days()
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = int(sim.pure_exp())
    food = int(sim.s.food)
    lvl_tag = "Lv190" if purchase_exp >= 19000 else "Lv1"
    rpath = out_dir / f"S{season_id}_{lvl_tag}_{exp}_{food}f_{tag}.txt"
    rpath.write_text("\n".join(sim.lines) + "\n", encoding="utf-8")

    ok, uv, err = dual_verify(
        rpath,
        season_id=season_id,
        purchase_exp=purchase_exp,
        starting_food=starting_food,
        playable_days=playable_days,
        start_grid=start_grid,
    )
    return {
        "tag": tag,
        "season_id": season_id,
        "purchase_exp": purchase_exp,
        "verified": ok,
        "pure_exp": int(uv["pure_exp"]) if ok else exp,
        "food_left": int(uv["food_left"]) if ok else food,
        "occupied": int(uv["occupied_count"]) if ok else len(sim.s.occupied_tiles),
        "otm_food": int(uv["total_otm_food"]) if ok else int(sim.total_otm),
        "camp_food": int(uv["camp_food"]) if ok else int(sim.camp_food_gained),
        "wm_gained": int(uv["war_merit_bonus"]) if ok else int(sim.wm_gained),
        "file": str(rpath),
        "error": err,
    }


def run_prefix_sweep(args: argparse.Namespace) -> list[dict]:
    mm = MapModel(
        args.season,
        args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    prefix_lines = [
        ln.strip()
        for ln in Path(args.input).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    base = replay_prefix(SimSession(mm), prefix_lines)
    results = []
    best_sim = None

    engines = (
        ["polish", "cpsat_circuit", "cpsat_alt"]
        if args.engine == "combo"
        else [args.engine]
    )
    for eng in engines:
        t0 = time.perf_counter()
        if eng == "polish":
            sim, _ = run_polish_sweep_job(
                base,
                seed=args.seed,
                mode="pruned",
                toll=args.toll,
                seconds=args.polish_s,
                open_end_merchants=True,
                price_merchants=(args.purchase_exp >= 19000),
            )
        elif eng == "cpsat_circuit":
            sim, _ = run_cpsat_circuit_sweep_job(
                base,
                seed=args.seed,
                toll=args.toll,
                seconds=args.circuit_s,
                mode="circuit",
                use_alternating=False,
                verbose=args.verbose,
            )
        elif eng == "cpsat_alt":
            sim, _ = run_cpsat_circuit_sweep_job(
                base,
                seed=args.seed + 17,
                toll=args.toll,
                seconds=max(60.0, args.circuit_s),
                mode="circuit",
                use_alternating=True,
                verbose=args.verbose,
            )
        elif eng == "cpsat_metric":
            sim, _ = run_cpsat_circuit_sweep_job(
                base,
                seed=args.seed + 31,
                toll=args.toll,
                seconds=args.circuit_s,
                mode="metric",
                use_alternating=False,
                verbose=args.verbose,
            )
        else:
            raise ValueError(f"Unknown engine: {eng}")

        sim_opt, _ = optimize_tail(sim)
        if route_objective_key(sim_opt) >= route_objective_key(sim):
            sim = sim_opt

        rec = verify_and_save(
            sim,
            out_dir=args.out_dir,
            season_id=args.season,
            purchase_exp=args.purchase_exp,
            starting_food=args.starting_food,
            playable_days=args.playable_days,
            start_grid=args.start_grid,
            tag=f"{args.tag}_{eng}_s{args.seed}",
        )
        rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
        results.append(rec)
        print(
            f"[s25_sweep] {rec['tag']} -> verified={rec['verified']} EXP={rec['pure_exp']} "
            f"food={rec['food_left']} otm={rec['otm_food']} ({rec['elapsed_s']}s)",
            flush=True,
        )
        if best_sim is None or route_objective_key(sim) > route_objective_key(best_sim):
            best_sim = sim

    return results


def run_global_lns(args: argparse.Namespace) -> list[dict]:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lvl_tag = "Lv190" if args.purchase_exp >= 19000 else "Lv1"
    out_txt = args.out_dir / f"S{args.season}_{lvl_tag}_lns_{args.tag}_s{args.seed}.txt"
    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "solver.breakthrough.global_sweep_lns",
        "--season",
        str(args.season),
        "--purchase-exp",
        str(args.purchase_exp),
        "--start-grid",
        str(args.start_grid),
        "--starting-food",
        str(args.starting_food),
        "--playable-days",
        str(args.playable_days),
        "--time-budget",
        str(args.time_budget),
        "--seed",
        str(args.seed),
        "--out",
        str(out_txt),
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    elapsed = round(time.perf_counter() - t0, 1)
    if not out_txt.exists():
        return [{"tag": args.tag, "verified": False, "error": "global_sweep_lns wrote no output", "elapsed_s": elapsed}]
    ok, uv, err = dual_verify(
        out_txt,
        season_id=args.season,
        purchase_exp=args.purchase_exp,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
        start_grid=args.start_grid,
    )
    final_path = out_txt
    if ok:
        final_path = args.out_dir / f"S{args.season}_{lvl_tag}_{uv['pure_exp']}_{uv['food_left']}f_{args.tag}_s{args.seed}.txt"
        out_txt.replace(final_path)
    rec = {
        "tag": f"{args.tag}_global_lns_s{args.seed}",
        "season_id": args.season,
        "purchase_exp": args.purchase_exp,
        "verified": ok,
        "pure_exp": int(uv["pure_exp"]) if ok else 0,
        "food_left": int(uv["food_left"]) if ok else 0,
        "file": str(final_path),
        "elapsed_s": elapsed,
        "error": err,
    }
    print(f"[s25_sweep] {rec['tag']} -> verified={rec['verified']} EXP={rec['pure_exp']} food={rec['food_left']} ({elapsed}s)", flush=True)
    return [rec]


def run_opening_frontier(args: argparse.Namespace) -> list[dict]:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    open_dir = args.out_dir / "openings"
    open_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "solver.breakthrough.opening_frontier",
        "--season",
        str(args.season),
        "--start-grid",
        str(args.start_grid),
        "--starting-food",
        str(args.starting_food),
        "--out-dir",
        str(open_dir),
        "--max-return",
        "6",
        "--budget",
        str(args.time_budget),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    prefix_filter = "lv190_" if args.purchase_exp >= 19000 else "lv1_"
    cands = sorted(open_dir.glob(f"{prefix_filter}*.txt"))[:2]
    results = []
    for idx, cand in enumerate(cands):
        sub_ns = argparse.Namespace(**vars(args))
        sub_ns.input = str(cand)
        sub_ns.tag = f"{args.tag}_of{idx}"
        sub_ns.engine = "cpsat_circuit" if args.circuit_s >= 30 else "polish"
        results.extend(run_prefix_sweep(sub_ns))
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Portable S25 Lv1 & Lv190 cloud sweep runner")
    p.add_argument("--mode", choices=["prefix_sweep", "global_lns", "opening_frontier"], default="prefix_sweep")
    p.add_argument("--season", type=int, default=25)
    p.add_argument("--purchase-exp", type=int, default=0)
    p.add_argument("--start-grid", type=int, default=5442)
    p.add_argument("--starting-food", type=int, default=6800)
    p.add_argument("--playable-days", type=int, default=97)
    p.add_argument("--input", type=str, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--engine", choices=["polish", "cpsat_circuit", "cpsat_alt", "cpsat_metric", "combo"], default="combo")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--toll", type=float, default=2.2)
    p.add_argument("--polish-s", type=float, default=20.0)
    p.add_argument("--circuit-s", type=float, default=120.0)
    p.add_argument("--time-budget", type=float, default=180.0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.mode == "prefix_sweep":
        if not args.input:
            raise SystemExit("--input is required for --mode prefix_sweep")
        results = run_prefix_sweep(args)
    elif args.mode == "global_lns":
        results = run_global_lns(args)
    else:
        results = run_opening_frontier(args)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.tag}_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
