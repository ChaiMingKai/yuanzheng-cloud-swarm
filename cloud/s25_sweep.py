"""Portable S25 (Lv1 & Lv190) cloud sweep runner for GitHub Actions `ubuntu-latest`.

Supports:
  - `prefix_sweep`: run `polish` / `cpsat_circuit` / `cpsat_alt` / `combo` from a prefix
  - `stacked_combo`: run `StackedBuffChainPlanner` (simultaneous Supply+WM stacking &
    scroll chains) on ANY opening prefix (optional `--truncate-day` for Lv1 Bagua-day
    rollover rocket!), then sweep from the exact post-buff checkpoint with BOTH
    `GlobalSweepLNS` AND `combo` (`polish` + `cpsat_circuit` + `cpsat_alt` + `optimize_tail`)
  - `global_lns`: run `GlobalSweepLNS` from Day 1 or from `--input` prefix
  - `opening_frontier`: discover Pareto openings + sweep
  - `lv1_engine_cloud`: run the full 5-module zero-seed `solver.breakthrough.lv1_engine`
    on 4 cloud vCPUs
  - `lv190_zero_seed_cloud`: discover zero-seed Lv190 openings (Steiner + opening_frontier)
    then run `stacked_combo` on top Pareto prefixes
"""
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

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import parse_txt_route_actions, verify_universal_route
from solver.verify import verify_solver_route
from solver.breakthrough.lv1_sweep import (
    route_objective_key,
    run_cpsat_circuit_sweep_job,
    run_polish_sweep_job,
)
from solver.core.model import MapModel, SimSession
from solver.sweep.otm_tail import optimize_tail


def truncate_lines_to_day(lines: list[str], truncate_day: int | None) -> list[str]:
    """Keep all actions strictly before header `Day{truncate_day}` (landing at start of Day `truncate_day`)."""
    if truncate_day is None:
        return list(lines)
    marker = f"Day{truncate_day}"
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s == marker or s.startswith(f"{marker}:") or s.startswith(f"{marker} "):
            break
        out.append(ln)
    return out


def replay_lines_to_sim(mm: MapModel, lines: list[str]) -> SimSession:
    """Strictly replay any v4 route/prefix lines into a live `SimSession` (supports BUY_LEVEL + Lv1/Lv190)."""
    sim = SimSession(mm)
    for act in parse_txt_route_actions(lines):
        k = act["kind"]
        t = act.get("team_id")
        u = act.get("target_tile_id")
        if k == "BUY_LEVEL":
            sim.buy_level(t, act["amount"])
        elif k == "SELECT_TEAM":
            sim._select(t)
        elif k == "CLAIM_WEEKLY":
            sim.s = sim.eng.apply(sim.s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
            sim.lines.append(f"CLAIM_WEEKLY {act['amount']}")
        elif k == "PATROL":
            sim.patrol_if_needed()
        elif k == "END_DAY":
            before = sim.s.food
            sim.s = sim.eng.apply(sim.s, Action(ActionKind.END_DAY), allow_gaps=False).state
            sim.rollover_food += max(0, sim.s.food - before)
            sim.lines.append("END_DAY")
            if not sim.eng.season_over(sim.s):
                sim.lines.append(f"Day{sim.s.day}")
        else:
            fam = MovementFamily[act["family"]] if act.get("family") else None
            prior = sim.s
            had_sup = prior.team(t).buff_remaining("兵粮") > 0
            res = sim.eng.apply(prior, Action(ActionKind[k], team_id=t, target_tile_id=u, family=fam), allow_gaps=False)
            if k == "MOVE":
                entry = 0 if u in prior.occupied_tiles else sim.eng.move_food_cost(prior, u)
                sim.total_otm += max(0, res.food_spent - entry)
                sim.lines.append(f"MOVE T{t} {u} {fam.name}")
            elif k == "SCROLL_TELEPORT":
                sim.lines.append(f"SCROLL_TELEPORT T{t} {u} FLYING_RAIJIN")
            elif k == "TELEPORT":
                sim.lines.append(f"TELEPORT T{t} {u}")
            else:
                if had_sup:
                    sim.supply_saved += mm.supply_save.get(u, 0)
                if res.breakdown and res.breakdown.war_merit_bonus_exp:
                    sim.wm_gained += res.breakdown.war_merit_bonus_exp
                if k == "OCCUPY" and mm.d.tiles[u].type == 306:
                    sim.camp_food_gained += res.state.food - prior.food + res.food_spent
                sim.lines.append(f"{k} T{t} {u}")
            sim.s = res.state
            if not sim.eng.has_bagua(prior) and sim.eng.has_bagua(sim.s):
                sim.bagua_day = sim.s.day
    return sim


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


def verify_and_save_lines(
    lines: list[str],
    *,
    out_dir: Path,
    season_id: int,
    purchase_exp: int,
    starting_food: int,
    playable_days: int,
    start_grid: int,
    tag: str,
    fallback_exp: int = 0,
    fallback_food: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lvl_tag = "Lv190" if purchase_exp >= 19000 else "Lv1"
    tmp_path = out_dir / f"S{season_id}_{lvl_tag}_tmp_{tag}.txt"
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok, uv, err = dual_verify(
        tmp_path,
        season_id=season_id,
        purchase_exp=purchase_exp,
        starting_food=starting_food,
        playable_days=playable_days,
        start_grid=start_grid,
    )
    exp = int(uv["pure_exp"]) if ok else fallback_exp
    food = int(uv["food_left"]) if ok else fallback_food
    final_path = out_dir / f"S{season_id}_{lvl_tag}_{exp}_{food}f_{tag}.txt"
    tmp_path.replace(final_path)
    return {
        "tag": tag,
        "season_id": season_id,
        "purchase_exp": purchase_exp,
        "verified": ok,
        "pure_exp": exp,
        "food_left": food,
        "occupied": int(uv["occupied_count"]) if ok else 0,
        "otm_food": int(uv["total_otm_food"]) if ok else 0,
        "camp_food": int(uv["camp_food"]) if ok else 0,
        "wm_gained": int(uv["war_merit_bonus"]) if ok else 0,
        "rollover_food": int(uv["rollover_food"]) if ok else 0,
        "bagua_day": uv.get("bagua_day") if ok else None,
        "file": str(final_path),
        "error": err,
    }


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
    return verify_and_save_lines(
        sim.lines,
        out_dir=out_dir,
        season_id=season_id,
        purchase_exp=purchase_exp,
        starting_food=starting_food,
        playable_days=playable_days,
        start_grid=start_grid,
        tag=tag,
        fallback_exp=int(sim.pure_exp()),
        fallback_food=int(sim.s.food),
    )


def _sweep_engines_on_sim(base: SimSession, args: argparse.Namespace, tag_prefix: str) -> list[dict]:
    results = []
    engines = (
        ["polish", "cpsat_circuit", "cpsat_alt"]
        if args.engine == "combo"
        else [args.engine]
    )
    for eng in engines:
        t0 = time.perf_counter()
        try:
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
                tag=f"{tag_prefix}_{eng}_s{args.seed}",
            )
            rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
            results.append(rec)
            print(
                f"[s25_sweep] {rec['tag']} -> verified={rec['verified']} EXP={rec['pure_exp']} "
                f"food={rec['food_left']} otm={rec['otm_food']} wm={rec['wm_gained']} "
                f"camp={rec['camp_food']} roll={rec['rollover_food']} ({rec['elapsed_s']}s)",
                flush=True,
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 1)
            print(f"[s25_sweep] WARN {tag_prefix}_{eng} failed ({elapsed}s): {type(exc).__name__}: {exc}", flush=True)
            results.append({
                "tag": f"{tag_prefix}_{eng}_s{args.seed}",
                "verified": False,
                "pure_exp": 0,
                "elapsed_s": elapsed,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return results


def run_prefix_sweep(args: argparse.Namespace) -> list[dict]:
    mm = MapModel(
        args.season,
        args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    raw_lines = [ln.strip() for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
    prefix_lines = truncate_lines_to_day(raw_lines, args.truncate_day)
    base = replay_lines_to_sim(mm, prefix_lines)
    return _sweep_engines_on_sim(base, args, args.tag)


def run_stacked_combo_on_sim(mm: MapModel, base: SimSession, args: argparse.Namespace, tag_prefix: str) -> list[dict]:
    """Run StackedBuffChainPlanner on `base`, then sweep with BOTH GlobalSweepLNS and combo (polish+cpsat_circuit+cpsat_alt)."""
    from solver.breakthrough.global_sweep_lns import (
        FastState,
        GlobalSweepLNS,
        _reserved_l6_drain_tiles,
        collect_timed_camps,
        complete_prebagua_opening,
    )

    results: list[dict] = []
    fm, st0 = FastState.from_sim_session(base)
    lns = GlobalSweepLNS(fm)

    cur = st0.clone()
    if not cur.has_bagua:
        cur = complete_prebagua_opening(cur, protect_towers=True)

    rem_sup = [i for i, _ in fm.supply_tower_idxs if not cur.occupied[i]]
    rem_wm = [i for i, _ in fm.wm_tower_idxs if not cur.occupied[i]]
    rem_boss = [i for i in fm.boss_idxs if not cur.occupied[i]]
    rem_train = [i for i in fm.training_idxs if not cur.occupied[i]]
    res_l6 = _reserved_l6_drain_tiles(fm, cur, reserve_count=34)
    protected = set(rem_sup) | set(rem_wm) | set(rem_boss) | set(rem_train) | res_l6

    post_buff_paths: list[tuple[str, FastState]] = []

    # Path A: Secure timed camps first, then Stacked Supply+WM Buff Chain
    t_b0 = time.perf_counter()
    st_camps = collect_timed_camps(cur, protected=protected)
    st_a, _ = lns.buff_planner.plan_and_execute(st_camps, pave_frontiers=True)
    st_a = collect_timed_camps(st_a, protected=set(), max_stage_day=fm.season_days)
    post_buff_paths.append(("pA", st_a))
    print(
        f"[stacked_combo] {tag_prefix} PathA: D{st_a.day} Lv{st_a.level} WM=+{st_a.wm_bonus_total} "
        f"Sup={st_a.supply_saved_total}f Camp={st_a.camp_food_total}f OTM={st_a.total_otm}f "
        f"knap={st_a.exact_remaining_knapsack_score():.1f} ({time.perf_counter()-t_b0:.1f}s)",
        flush=True,
    )

    # Path B (for Lv1 below max daily food tier): Immediate Stacked Buff Chain -> Camps to rocket to Lv190!
    if cur.level < fm.max_daily_food_level and (rem_wm or rem_sup):
        t_b1 = time.perf_counter()
        st_b0, _ = lns.buff_planner.plan_and_execute(cur, pave_frontiers=True)
        st_b = collect_timed_camps(st_b0, protected=set(), max_stage_day=fm.season_days)
        post_buff_paths.append(("pB", st_b))
        print(
            f"[stacked_combo] {tag_prefix} PathB(early_rocket): D{st_b.day} Lv{st_b.level} WM=+{st_b.wm_bonus_total} "
            f"Sup={st_b.supply_saved_total}f Camp={st_b.camp_food_total}f OTM={st_b.total_otm}f "
            f"knap={st_b.exact_remaining_knapsack_score():.1f} ({time.perf_counter()-t_b1:.1f}s)",
            flush=True,
        )

    # Rank candidate post-buff checkpoints by exact unbiased remaining-knapsack score
    post_buff_paths.sort(key=lambda it: it[1].exact_remaining_knapsack_score() - 0.001 * float(it[1].total_otm), reverse=True)

    # Run GlobalSweepLNS on EVERY distinct path (fast ~90-180s), and full combo (polish+cpsat_circuit+cpsat_alt) on the top path!
    for rank_idx, (pname, pb_state) in enumerate(post_buff_paths):
        # 1) GlobalSweepLNS finish
        t_lns = time.perf_counter()
        try:
            lns_budget = max(45.0, float(args.time_budget) * (0.65 if rank_idx == 0 else 0.35))
            final_st, _ = lns._run_sweep_and_lns_from_post_buff(
                pb_state,
                time_budget_sec=lns_budget,
                enable_cpsat=True,
                enable_tail_packing=True,
                seed=args.seed + rank_idx * 13,
            )
            rec = verify_and_save_lines(
                final_st.to_route_lines(),
                out_dir=args.out_dir,
                season_id=args.season,
                purchase_exp=args.purchase_exp,
                starting_food=args.starting_food,
                playable_days=args.playable_days,
                start_grid=args.start_grid,
                tag=f"{tag_prefix}_{pname}_lns_s{args.seed}",
                fallback_exp=int(final_st.pure_exp),
                fallback_food=int(final_st.food),
            )
            rec["elapsed_s"] = round(time.perf_counter() - t_lns, 1)
            results.append(rec)
            print(
                f"[s25_sweep] {rec['tag']} -> verified={rec['verified']} EXP={rec['pure_exp']} "
                f"food={rec['food_left']} otm={rec['otm_food']} wm={rec['wm_gained']} "
                f"camp={rec['camp_food']} roll={rec['rollover_food']} ({rec['elapsed_s']}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[s25_sweep] WARN {tag_prefix}_{pname}_lns failed: {type(exc).__name__}: {exc}", flush=True)

        # 2) Combo (polish + cpsat_circuit + cpsat_alt) from the exact post-buff SimSession!
        # Run on top path (and also on second path if Lv1 and its knapsack is within 120 EXP!)
        run_combo_here = (rank_idx == 0) or (
            args.purchase_exp == 0
            and pb_state.exact_remaining_knapsack_score() >= post_buff_paths[0][1].exact_remaining_knapsack_score() - 120.0
        )
        if run_combo_here:
            try:
                pb_sim = replay_lines_to_sim(mm, pb_state.to_route_lines())
                results.extend(_sweep_engines_on_sim(pb_sim, args, f"{tag_prefix}_{pname}"))
            except Exception as exc:
                print(f"[s25_sweep] WARN {tag_prefix}_{pname} combo replay failed: {type(exc).__name__}: {exc}", flush=True)

    return results


def run_stacked_combo(args: argparse.Namespace) -> list[dict]:
    mm = MapModel(
        args.season,
        args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    raw_lines = [ln.strip() for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
    prefix_lines = truncate_lines_to_day(raw_lines, args.truncate_day)
    base = replay_lines_to_sim(mm, prefix_lines)
    return run_stacked_combo_on_sim(mm, base, args, args.tag)


def run_global_lns(args: argparse.Namespace) -> list[dict]:
    from solver.breakthrough.global_sweep_lns import GlobalSweepLNS

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mm = MapModel(
        args.season,
        args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    if args.input:
        raw_lines = [ln.strip() for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
        prefix_lines = truncate_lines_to_day(raw_lines, args.truncate_day)
        base = replay_lines_to_sim(mm, prefix_lines)
    else:
        base = SimSession(mm)

    t0 = time.perf_counter()
    res = GlobalSweepLNS.optimize_from_session(
        base,
        time_budget_sec=float(args.time_budget),
        enable_buff_planner=True,
        enable_cpsat=True,
        enable_tail_packing=True,
        seed=int(args.seed),
        verbose=True,
    )
    rec = verify_and_save_lines(
        res.lines,
        out_dir=args.out_dir,
        season_id=args.season,
        purchase_exp=args.purchase_exp,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
        start_grid=args.start_grid,
        tag=f"{args.tag}_global_lns_s{args.seed}",
        fallback_exp=int(res.pure_exp),
        fallback_food=int(res.food_left),
    )
    rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(
        f"[s25_sweep] {rec['tag']} -> verified={rec['verified']} EXP={rec['pure_exp']} "
        f"food={rec['food_left']} otm={rec['otm_food']} wm={rec['wm_gained']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return [rec]


def run_lv1_engine_cloud(args: argparse.Namespace) -> list[dict]:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-B", "-u", "-m", "solver.breakthrough.lv1_engine",
        "--season", str(args.season),
        "--start-tile", str(args.start_grid),
        "--initial-food", str(args.starting_food),
        "--days", str(args.playable_days),
        "--out-dir", str(args.out_dir),
        "--max-openings", "10",
        "--keep-macros", "8",
        "--workers", "4",
        "--polish-seconds", str(int(max(12, args.polish_s))),
        "--cpsat-seconds", str(int(max(60, args.circuit_s))),
        "--deep-top", "2",
        "--deep-seconds", str(int(max(90, args.time_budget))),
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    elapsed = round(time.perf_counter() - t0, 1)

    results = []
    for txt in sorted(args.out_dir.rglob("*.txt")):
        ok, uv, err = dual_verify(
            txt,
            season_id=args.season,
            purchase_exp=0,
            starting_food=args.starting_food,
            playable_days=args.playable_days,
            start_grid=args.start_grid,
        )
        if ok:
            results.append({
                "tag": f"{args.tag}_{txt.stem}",
                "season_id": args.season,
                "purchase_exp": 0,
                "verified": True,
                "pure_exp": int(uv["pure_exp"]),
                "food_left": int(uv["food_left"]),
                "otm_food": int(uv["total_otm_food"]),
                "camp_food": int(uv["camp_food"]),
                "wm_gained": int(uv["war_merit_bonus"]),
                "rollover_food": int(uv["rollover_food"]),
                "file": str(txt),
                "elapsed_s": elapsed,
            })
    results.sort(key=lambda r: (r["pure_exp"], -r["food_left"]), reverse=True)
    return results[:5]


def run_lv190_zero_seed_cloud(args: argparse.Namespace) -> list[dict]:
    """Generate fresh zero-seed Lv190 openings on cloud (Steiner + opening_frontier) and run stacked_combo."""
    from solver.opening.planner import generate_openings
    from solver.opening.steiner_milp import build_steiner_prebagua, default_steiner_configs

    mm = MapModel(
        args.season,
        args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    openings: list[tuple[str, SimSession]] = []

    # 1) Steiner zero-seed openings (no WM consumed -> preserves all 4 towers for StackedBuffChainPlanner!)
    st_cache = {}
    for scfg in default_steiner_configs():
        if len(scfg.wm_indices) == 0 and scfg.active_teams == (0, 1, 2):
            try:
                sim_st, meta_st = build_steiner_prebagua(mm, scfg, steiner_cache=st_cache)
                if sim_st is not None:
                    openings.append((f"st0_{scfg.name}", sim_st))
            except Exception as exc:
                print(f"[lv190_zero_seed] skip steiner {scfg.name}: {exc}", flush=True)

    # 2) Planner openings (fast no-WM + 1-WM variants)
    try:
        for sim_op, meta_op in generate_openings(mm, max_return=4):
            openings.append((f"op_{meta_op.get('variant', 'v')}", sim_op))
    except Exception as exc:
        print(f"[lv190_zero_seed] planner warn: {exc}", flush=True)

    # Sort by lowest pre-Bagua tax + OTM and run stacked_combo on top 2 diverse openings
    openings.sort(key=lambda it: (it[1].s.day, it[1].total_otm, len(it[1].s.occupied_tiles)))
    results: list[dict] = []
    for idx, (oname, sim_op) in enumerate(openings[:2]):
        safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in oname)[:32]
        results.extend(run_stacked_combo_on_sim(mm, sim_op, args, f"{args.tag}_{idx}_{safe_name}"))
    return results


def run_opening_frontier(args: argparse.Namespace) -> list[dict]:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    open_dir = args.out_dir / "openings"
    open_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-B", "-u", "-m", "solver.breakthrough.opening_frontier",
        "--season", str(args.season),
        "--start-grid", str(args.start_grid),
        "--starting-food", str(args.starting_food),
        "--out-dir", str(open_dir),
        "--max-return", "6",
        "--budget", str(args.time_budget),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    prefix_filter = "lv190_" if args.purchase_exp >= 19000 else "lv1_"
    cands = sorted(open_dir.glob(f"{prefix_filter}*.txt"))[:2]
    results = []
    for idx, cand in enumerate(cands):
        sub_ns = argparse.Namespace(**vars(args))
        sub_ns.input = str(cand)
        sub_ns.tag = f"{args.tag}_of{idx}"
        results.extend(run_stacked_combo(sub_ns))
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Portable S25 Lv1 & Lv190 cloud sweep runner")
    p.add_argument(
        "--mode",
        choices=[
            "prefix_sweep",
            "stacked_combo",
            "global_lns",
            "opening_frontier",
            "lv1_engine_cloud",
            "lv190_zero_seed_cloud",
        ],
        default="stacked_combo",
    )
    p.add_argument("--season", type=int, default=25)
    p.add_argument("--purchase-exp", type=int, default=0)
    p.add_argument("--start-grid", type=int, default=5442)
    p.add_argument("--starting-food", type=int, default=6800)
    p.add_argument("--playable-days", type=int, default=97)
    p.add_argument("--input", type=str, default=None)
    p.add_argument("--truncate-day", type=int, default=None)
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
    elif args.mode == "stacked_combo":
        if not args.input:
            raise SystemExit("--input is required for --mode stacked_combo")
        results = run_stacked_combo(args)
    elif args.mode == "global_lns":
        results = run_global_lns(args)
    elif args.mode == "lv1_engine_cloud":
        results = run_lv1_engine_cloud(args)
    elif args.mode == "lv190_zero_seed_cloud":
        results = run_lv190_zero_seed_cloud(args)
    else:
        results = run_opening_frontier(args)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.tag}_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
