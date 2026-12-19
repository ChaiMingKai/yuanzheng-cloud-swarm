"""Map-agnostic Lv1 (0-Buy) Stage-3 Multi-Engine Sweep & Endgame Polisher.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Combines three complementary map-agnostic Stage-3 optimization engines on top Stage-2
post-Bagua 3-team `SimSession` states:
  1. `finish_sweep` (`solver.sweep.polish`): Factor paths + metric trails + cross-crew MILP
     `splice_regions` + `refit_sweep` + unclamped `_v11_surplus_ear_exchange` + `trade_ears`
     + multi-checkpoint suffix rebuilds + `optimize_tail`.
  2. OR-Tools 9.15 CP-SAT `fourth.sweep` (`mode="circuit"` & `mode="metric"`): Global 3-crew
     circuit CP-SAT LNS with exact mobile Supply flow (`_add_supply_flow`), `recover`,
     `paid.optimize(flip=True)`, and `fourth_exchange.reassignment`.
  3. Numba `@njit` `alternating.sweep`: 78,000-iter/pass half-edge alternating-path simulated
     annealing k-opt across all 3 interchangeable crew endpoints + `optimize_tail` cashout!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

from importlib.util import find_spec
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_DEPS_DIR = ROOT / "results" / "s25_fourth_alternative" / "_deps"


def ensure_ortools_loaded() -> bool:
    """Ensure OR-Tools 9.15 is importable (adding local `_deps` wheel dir if needed) BEFORE guard."""
    if find_spec("ortools") is None and _DEPS_DIR.is_dir():
        deps_s = str(_DEPS_DIR.resolve())
        if deps_s not in sys.path:
            sys.path.insert(0, deps_s)
    try:
        from ortools.sat.python import cp_model  # noqa: F401
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2  # noqa: F401
        pywrapcp.DefaultRoutingSearchParameters()
        return True
    except Exception:
        return False


HAS_ORTOOLS = ensure_ortools_loaded()

from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard
from solver.macro.dispatch import replay_prefix
from solver.sweep.global_milp import coverage, mandatory_missing, ornament_coverage
from solver.sweep.otm_tail import optimize_tail
from solver.sweep.polish import finish_sweep


def _NullLog(*_args, **_kwargs) -> None:
    pass


def route_objective_key(sim: SimSession) -> tuple:
    eligible = sim.eng.season_over(sim.s) and sim.s.purchased_exp == sim.mm.purchase_exp
    return (
        eligible,
        int(sim.pure_exp()),
        int(coverage(sim)["merchants"]["taken"]),
        int(ornament_coverage(sim)["taken"]),
        -int(sim.s.food),
        -int(sim.total_otm),
        int(sim.camp_food_gained),
        int(sim.wm_gained),
    )


def run_polish_sweep_job(
    base: SimSession,
    *,
    seed: int = 0,
    mode: str = "pruned",
    toll: float = 2.2,
    seconds: float = 12.0,
    open_end_merchants: bool = True,
    price_merchants: bool = False,
    suffix: tuple[int, ...] = (25, 15),
) -> tuple[SimSession, dict[str, Any]]:
    """Run `finish_sweep` + `optimize_tail` on `base`."""
    _, sim, sweep_diag = finish_sweep(
        base.clone(),
        seed=seed,
        seconds=seconds,
        details={"engine": "finish_sweep", "mode": mode, "toll": toll, "seed": seed},
        mode=mode,
        toll=toll,
        price_rounds=2,
        exchanges=3,
        capacity=False,
        suffix=suffix,
        use_splice=True,
        region_attempts=20,
        splice_attempts=20,
        surplus_boost=True,
        include_open_end_merchants=open_end_merchants,
        price_merchants=price_merchants,
        verbose=False,
    )
    sim_opt, tail_diag = optimize_tail(sim)
    if route_objective_key(sim_opt) >= route_objective_key(sim):
        sim = sim_opt
    sim.close_remaining_days()
    return sim, {"engine": "finish_sweep", "sweep": sweep_diag, "tail": tail_diag}


def run_cpsat_circuit_sweep_job(
    base: SimSession,
    *,
    seed: int = 63,
    toll: float = 2.2,
    seconds: float = 45.0,
    mode: str = "circuit",
    use_alternating: bool = True,
    verbose: bool = False,
) -> tuple[SimSession, dict[str, Any]]:
    """Run OR-Tools CP-SAT `fourth.sweep` or `alternating.sweep` + `optimize_tail` on `base`."""
    if not ensure_ortools_loaded():
        return run_polish_sweep_job(base, seed=seed, mode="pruned", toll=toll, seconds=min(15.0, seconds))

    log_fn = print if verbose else _NullLog
    if use_alternating and seconds >= 55.0:
        from solver.alternative.alternating import sweep as alt_sweep
        sim, info = alt_sweep(base.clone(), seed=seed, toll=toll, seconds=seconds, log=log_fn)
    else:
        from solver.alternative.fourth import sweep as fourth_sweep
        sim, info = fourth_sweep(base.clone(), seed=seed, toll=toll, seconds=seconds, log=log_fn, mode=mode)

    sim.close_remaining_days()
    sim_opt, tail_diag = optimize_tail(sim)
    if route_objective_key(sim_opt) >= route_objective_key(sim):
        sim = sim_opt
    sim.close_remaining_days()
    return sim, {"engine": f"cpsat_{mode}{'_alt' if (use_alternating and seconds >= 55.0) else ''}", "info": info, "tail": tail_diag}


def sweep_worker_task(job: tuple) -> dict[str, Any]:
    """Multiprocessing-safe worker task under `StrictZeroSeedGuard`."""
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "1"
    ensure_ortools_loaded()
    # Preload alternative modules before StrictZeroSeedGuard activates
    try:
        import solver.alternative.fourth  # noqa: F401
        import solver.alternative.alternating  # noqa: F401
    except Exception:
        pass

    scenario, macro_tag, engine_kind, seed, mode, toll, seconds, prefix_lines, out_dir_s = job
    out_dir = Path(out_dir_s)
    t0 = time.time()
    with StrictZeroSeedGuard(out_dir):
        mm = scenario.model()
        base = replay_prefix(SimSession(mm), prefix_lines)
        if engine_kind == "polish":
            sim, diag = run_polish_sweep_job(
                base,
                seed=seed,
                mode=mode,
                toll=toll,
                seconds=seconds,
                open_end_merchants=True,
                price_merchants=(mode == "pruned_pm"),
            )
        elif engine_kind == "cpsat_circuit":
            sim, diag = run_cpsat_circuit_sweep_job(
                base, seed=seed, toll=toll, seconds=seconds, mode="circuit", use_alternating=False
            )
        elif engine_kind == "cpsat_alt":
            sim, diag = run_cpsat_circuit_sweep_job(
                base, seed=seed, toll=toll, seconds=seconds, mode="circuit", use_alternating=True
            )
        else:
            sim, diag = run_cpsat_circuit_sweep_job(
                base, seed=seed, toll=toll, seconds=seconds, mode="metric", use_alternating=False
            )

        elig = sim.eng.season_over(sim.s) and sim.s.purchased_exp == mm.purchase_exp
        exp = int(sim.pure_exp())
        food = int(sim.s.food)
        otm = int(sim.total_otm)
        rtag = f"{macro_tag}_{engine_kind}_{mode}_t{int(toll*10)}_s{seed}"
        # Keep filename concise on Windows MAX_PATH!
        short_tag = rtag[-72:] if len(rtag) > 72 else rtag
        rpath = out_dir / f"S{mm.season_id}_Lv1_{exp}_{food}f_{short_tag}.txt"
        rpath.write_text("\n".join(sim.lines) + "\n", encoding="utf-8")

        return {
            "tag": rtag,
            "macro": macro_tag,
            "engine": engine_kind,
            "eligible": elig,
            "pure_exp": exp,
            "food_left": food,
            "total_otm_food": otm,
            "rollover_food": int(sim.rollover_food),
            "camp_food": int(sim.camp_food_gained),
            "war_merit_bonus": int(sim.wm_gained),
            "supply_saved": int(sim.supply_saved),
            "bagua_day": sim.bagua_day,
            "merchants": int(coverage(sim)["merchants"]["taken"]),
            "ornaments": int(ornament_coverage(sim)["taken"]),
            "occupied_count": len(sim.s.occupied_tiles),
            "missing": mandatory_missing(sim),
            "elapsed_s": round(time.time() - t0, 1),
            "file": str(rpath),
        }
