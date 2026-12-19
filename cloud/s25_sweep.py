"""Portable S25 (Lv1 & Lv190) cloud breakthrough runner for GitHub Actions `ubuntu-latest`.

Supports:
  - `prefix_sweep`: run `polish` / `cpsat_circuit` / `cpsat_alt` / `combo` + full artillery from a prefix
  - `stacked_combo` / `artillery_combo`: run fixed `StackedBuffChainPlanner` (simultaneous Supply+WM
    stacking, floating 2nd Supply tower, and Lv1 early-WM rollover rocket) -> full artillery
    (`fourth.sweep` + `alternating.sweep` + `floating_supply.repair` + `Grid(vouchers=True)`
    + `paid.optimize(flip=True)` + `roundtrip(mosaic+bank)` + `terminal_exchange` + `optimize_tail`)
  - `campaign_tournament_cloud`: run the full zero-seed map-agnostic `campaign_tournament.sweep`
    (`joint_fronts` + `time_network` + `after_flight` + `free_campaign` + `strips` + `terminal_exchange`)
  - `lv1_wing_artillery`: run Worker 3's 8-config `lv1_macro` Rocket-Lv190 + Stacked/Mobile Supply
    macro portfolio on any Lv1 opening prefix -> full artillery on the top diverse checkpoints
  - `artillery_polish_route`: locate earliest clean post-WM/camp `(mobile_base, pure_base)` on ANY
    verified S25 full route -> multi-pass full artillery (`fourth_exchange` + `fourth_circuit` +
    `alternating` + `floating_supply` + `paid.optimize` + `roundtrip` + `terminal_exchange` + `optimize_tail`)
  - `global_lns` / `opening_frontier` / `lv1_engine_cloud` / `lv190_zero_seed_cloud`
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import parse_txt_route_actions, verify_universal_route
from solver.verify import verify_solver_route
from solver.breakthrough.lv1_sweep import (
    ensure_ortools_loaded,
    route_objective_key,
    run_cpsat_circuit_sweep_job,
    run_polish_sweep_job,
)
from solver.core.model import MapModel, SimSession
from solver.core.named_moves import use_named_moves
from solver.sweep.otm_tail import optimize_tail
from solver.sweep.sweep_pricing import realized_trails

ensure_ortools_loaded()


class _QuietLogger:
    def __init__(self, tag: str, verbose: bool = False) -> None:
        self.tag = tag
        self.verbose = verbose
        self.best_sim: SimSession | None = None

    def __call__(self, *items: Any) -> None:
        if self.verbose:
            print(f"[{self.tag}]", *items, flush=True)

    def offer(self, sim: SimSession, label: str = "") -> None:
        if sim is None:
            return
        cand = sim.clone()
        cand.close_remaining_days()
        if self.best_sim is None or _rank_sim(cand) > _rank_sim(self.best_sim):
            self.best_sim = cand
            print(
                f"  [{self.tag} NEW BEST via {label}] EXP={cand.pure_exp()} "
                f"food={cand.s.food} otm={cand.total_otm} sup={cand.supply_saved} "
                f"wm={cand.wm_gained} camp={cand.camp_food_gained}",
                flush=True,
            )


def _rank_sim(sim: SimSession) -> tuple[int, int, int, int]:
    return (int(sim.pure_exp()), -int(sim.s.food), -int(sim.total_otm), int(sim.supply_saved))


def _safe_tail(sim: SimSession) -> SimSession:
    cur = sim.clone()
    cur.close_remaining_days()
    try:
        opt, _ = optimize_tail(cur)
        opt.close_remaining_days()
        if _rank_sim(opt) > _rank_sim(cur):
            return opt
    except Exception:
        pass
    return cur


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
    sim = use_named_moves(SimSession(mm))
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


def _find_clean_sweep_bases(mm: MapModel, route_lines: list[str]) -> tuple[SimSession | None, SimSession | None]:
    """Map-agnostically locate earliest clean `(mobile_base, pure_base)` checkpoints on any S25 route.

    - `mobile_base`: Bagua unlocked, all camps taken, all WM towers taken with 0 active WM charges,
      0 scrolls remaining, Lv >= max_daily_food_level (190), and NO remaining SCROLL_TELEPORT actions
      after this line! Supply towers MAY still be unclaimed (enabling `floating_supply`!).
    - `pure_base`: earliest checkpoint satisfying `mobile_base` PLUS all Supply towers taken with
      0 active Supply charges (enabling `roundtrip` Mosaic+Bank and pure `fourth_circuit`!).
    """
    sim = use_named_moves(SimSession(mm))
    acts = parse_txt_route_actions(route_lines)
    # Find index of last SCROLL_TELEPORT action so we never cut before a scroll flight
    last_scroll_idx = -1
    for idx, act in enumerate(acts):
        if act["kind"] == "SCROLL_TELEPORT":
            last_scroll_idx = idx

    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}
    camp_set = set(mm.camps)
    max_df_lv = max(
        (lv for lv in range(1, 250) if mm.d.level_row(lv)["daily_food"] == mm.d.level_row(249)["daily_food"]),
        default=190,
    )
    # Actually find minimum level reaching max daily food!
    max_df = max(mm.d.level_row(lv)["daily_food"] for lv in range(1, 260))
    max_df_lv = min(lv for lv in range(1, 260) if mm.d.level_row(lv)["daily_food"] == max_df)

    mobile_base: SimSession | None = None
    pure_base: SimSession | None = None

    for idx, act in enumerate(acts):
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

        # Check clean day-boundary or post-action checkpoints strictly AFTER last scroll!
        if idx < last_scroll_idx or k != "END_DAY" or sim.eng.season_over(sim.s):
            continue
        if not sim.eng.has_bagua(sim.s) or sim.s.level < max_df_lv or len(sim.s.unlocked_team_ids) < 3:
            continue
        occ = sim.s.occupied_tiles
        if not (camp_set <= occ and wm_set <= occ):
            continue
        if any(sim.s.team(tid).buff_remaining("战勋") > 0 for tid in sim.s.unlocked_team_ids):
            continue
        if mobile_base is None:
            mobile_base = sim.clone()
        if sup_set <= occ and all(sim.s.team(tid).buff_remaining("兵粮") == 0 for tid in sim.s.unlocked_team_ids):
            if pure_base is None:
                pure_base = sim.clone()
                break

    return mobile_base, pure_base


def _run_artillery_on_base(
    base: SimSession,
    champ: SimSession,
    *,
    seed: int,
    budget_s: float,
    tag: str,
    verbose: bool = False,
) -> SimSession:
    """Unleash full post-sweep artillery on `(base, champ)`:
      1. `floating_supply.repair` + `Grid(vouchers=True)` SA (if supply towers remain unclaimed in `base`)
      2. `paid.optimize(..., flip=True)` (exact HiGHS MILP simultaneous multi-team path edits & merchant finishes!)
      3. `roundtrip.search` (undirected Mosaic + Patch Bank portal excursion optimization, when pure!)
      4. `terminal_exchange.exchange` (exact CP-SAT discrete end-of-season packing with merchant finishes!)
      5. `optimize_tail`
    """
    from solver.adaptive_d0.roundtrip import search as roundtrip_search
    from solver.alternative.alternating import Grid
    from solver.alternative.floating_supply import (
        mobile_towers,
        ration,
        repair as floating_repair,
        shared_claims,
    )
    from solver.alternative.paid import optimize as paid_optimize
    from solver.alternative.recombine import value as trail_value
    from solver.alternative.terminal_exchange import exchange as terminal_exchange

    t0 = perf_counter()
    deadline = t0 + max(30.0, float(budget_s))
    log = _QuietLogger(tag, verbose=verbose)
    best = _safe_tail(champ)
    log.offer(best, "artillery_start")

    if best.lines[: len(base.lines)] != base.lines:
        return best

    paths = realized_trails(base, best)
    if not paths:
        return best

    # 1) Floating Supply Artillery (if any Supply tower is still unclaimed in `base`!)
    mob = mobile_towers(base, paths)
    if mob and perf_counter() + 12.0 < deadline:
        f_budget = min(budget_s * 0.35, max(20.0, (deadline - perf_counter()) * 0.40))
        f_end = perf_counter() + f_budget
        print(f"  [{tag} float_supply] active mobile_towers={sorted(mob)} ({f_budget:.0f}s)", flush=True)
        try:
            claims = shared_claims(base, paths, best)
            res, _ = floating_repair(base, paths, seed + 17, seconds=min(5.0, f_budget * 0.2), claims=claims)
            if res is not None:
                res = _safe_tail(res)
                if _rank_sim(res) > _rank_sim(best):
                    best = res
                    log.offer(best, "float_repair")
                    paths = realized_trails(base, best) or paths
        except Exception as exc:
            print(f"  [{tag} warn] float_repair: {exc}", flush=True)

        if perf_counter() + 6.0 < f_end:
            try:
                grid = Grid(base)
                rng = Random(9421 + seed)

                def _sc(walk: dict) -> float:
                    return trail_value(base, walk) + ration(base.mm, base.s.occupied_tiles, walk)[0]

                peak = paths
                working = paths
                top = _sc(peak)
                best_seen = top
                seen_k: set[tuple] = set()
                for k in range(24):
                    if perf_counter() + 4.0 > f_end:
                        break
                    if k % 6 == 0:
                        working = peak
                    temp = (0.5, 2.5, 5.0, 3.0, 1.5, 4.0)[k % 6]
                    pool = (0.0, 0.05, 0.0, 0.08, 0.04, 0.12)[k % 6]
                    offset: dict[tuple[int, bool], float] = {}
                    if k % 6 in (1, 2, 4, 5):
                        for u, c in base.mm.supply_towers:
                            if u in mob:
                                for v, d in base.mm.bfs_dist(u).items():
                                    if d <= c + 4:
                                        offset[v, False] = rng.uniform(-3.0, 3.0)
                    try:
                        trial, _ = grid.optimize(
                            working,
                            rng.randrange(1 << 29),
                            iterations=22000 if k == 0 else 55000,
                            heat=temp,
                            reuse=pool,
                            reserve=-[60, 220, 140, 30, 180, 0][k % 6],
                            vouchers=True,
                            adjust=offset,
                        )
                    except (ValueError, RuntimeError):
                        break
                    cur_v = _sc(trial)
                    if cur_v > top + 0.005:
                        top = cur_v
                        peak = trial
                    working = trial if cur_v >= top - 20.0 else peak
                    if top > best_seen + 0.5 or k == 0:
                        key = tuple(tuple(p) for p in peak.values())
                        if key not in seen_k:
                            seen_k.add(key)
                            c_now = shared_claims(base, peak, best)
                            res, _ = floating_repair(base, peak, seed + 311 * k, seconds=3.5, claims=c_now)
                            if res is not None:
                                res = _safe_tail(res)
                                if _rank_sim(res) > _rank_sim(best):
                                    best = res
                                    log.offer(best, f"float_sa{k}")
                                    aligned = realized_trails(base, best)
                                    if aligned and _sc(aligned) >= top - 0.01:
                                        peak = working = aligned
                                        top = _sc(peak)
                        best_seen = max(best_seen, top)
            except Exception as exc:
                print(f"  [{tag} warn] float_sa: {exc}", flush=True)

    # 2) Paid MILP Simultaneous Multi-Team Substitution + Merchant Finishes + Section Flips!
    if perf_counter() + 10.0 < deadline:
        try:
            cand, _ = paid_optimize(base, best, seed + 71, log, flip=True)
            cand = _safe_tail(cand)
            if _rank_sim(cand) > _rank_sim(best):
                best = cand
                log.offer(best, "paid_flip")
        except Exception as exc:
            print(f"  [{tag} warn] paid_optimize: {exc}", flush=True)

    # 3) Roundtrip Mosaic + Bank (requires pure post-supply base; automatically find if base had mobile supply!)
    pure_for_rt = base
    if mob:
        _, found_pure = _find_clean_sweep_bases(base.mm, best.lines)
        pure_for_rt = found_pure
    if pure_for_rt is not None and best.lines[: len(pure_for_rt.lines)] == pure_for_rt.lines and perf_counter() + 16.0 < deadline:
        rt_budget = min(budget_s * 0.35, max(16.0, (deadline - perf_counter()) * 0.45))
        for kind, frac in (("mosaic", 0.55), ("bank", 0.45)):
            try:
                p_rt = realized_trails(pure_for_rt, best)
                if not p_rt:
                    break
                cand, _ = roundtrip_search(
                    pure_for_rt,
                    best,
                    p_rt,
                    {"seed": seed + (1 if kind == "bank" else 0), "kind": kind},
                    perf_counter() + rt_budget * frac,
                    log,
                )
                cand = _safe_tail(cand)
                if _rank_sim(cand) > _rank_sim(best):
                    best = cand
                    log.offer(best, f"roundtrip_{kind}")
            except Exception as exc:
                print(f"  [{tag} warn] roundtrip_{kind}: {exc}", flush=True)

    # 4) Exact CP-SAT Discrete End-of-Season Terminal Exchange (Merchant Harvester + 0-4f Packing!)
    for label_te, te_base in (("te_pure", pure_for_rt), ("te_base", base)):
        if te_base is None or best.lines[: len(te_base.lines)] != te_base.lines:
            continue
        rem_te = deadline - perf_counter()
        if rem_te < 6.0:
            break
        try:
            te_end = min(deadline, perf_counter() + max(15.0, rem_te * 0.6))
            cand, _ = terminal_exchange(te_base, best, deadline=te_end, log=log)
            cand = _safe_tail(cand)
            if _rank_sim(cand) > _rank_sim(best):
                best = cand
                log.offer(best, label_te)
        except Exception as exc:
            print(f"  [{tag} warn] {label_te}: {exc}", flush=True)
        if te_base is base:
            break

    return log.best_sim.clone() if log.best_sim is not None else _safe_tail(best)


def _sweep_engines_on_sim(base: SimSession, args: argparse.Namespace, tag_prefix: str) -> list[dict]:
    results: list[dict] = []
    engines = (
        ["polish", "cpsat_circuit", "cpsat_alt"]
        if args.engine == "combo"
        else [args.engine]
    )
    best_sim_for_artillery: SimSession | None = None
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

            sim = _safe_tail(sim)
            if best_sim_for_artillery is None or _rank_sim(sim) > _rank_sim(best_sim_for_artillery):
                best_sim_for_artillery = sim.clone()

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

    # Unleash FULL Post-Sweep Artillery on the winning sweep from this `base`!
    if best_sim_for_artillery is not None and float(getattr(args, "artillery_s", 180.0)) > 10.0:
        t_art = time.perf_counter()
        try:
            art_sim = _run_artillery_on_base(
                base,
                best_sim_for_artillery,
                seed=args.seed + 101,
                budget_s=float(getattr(args, "artillery_s", 180.0)),
                tag=f"{tag_prefix}_art",
                verbose=args.verbose,
            )
            rec_a = verify_and_save(
                art_sim,
                out_dir=args.out_dir,
                season_id=args.season,
                purchase_exp=args.purchase_exp,
                starting_food=args.starting_food,
                playable_days=args.playable_days,
                start_grid=args.start_grid,
                tag=f"{tag_prefix}_artillery_s{args.seed}",
            )
            rec_a["elapsed_s"] = round(time.perf_counter() - t_art, 1)
            results.append(rec_a)
            print(
                f"[s25_sweep] {rec_a['tag']} -> verified={rec_a['verified']} EXP={rec_a['pure_exp']} "
                f"food={rec_a['food_left']} otm={rec_a['otm_food']} wm={rec_a['wm_gained']} "
                f"camp={rec_a['camp_food']} roll={rec_a['rollover_food']} ({rec_a['elapsed_s']}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[s25_sweep] WARN {tag_prefix}_artillery failed: {type(exc).__name__}: {exc}", flush=True)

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
    """Run fixed StackedBuffChainPlanner (full stacked, floating 2nd Supply, and Lv1 early-WM rocket) -> Full Artillery."""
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
    res_l6 = _reserved_l6_drain_tiles(fm, cur, reserve_count=32)
    protected = set(rem_sup) | set(rem_wm) | set(rem_boss) | set(rem_train) | res_l6

    candidates: list[tuple[str, FastState, float]] = []

    def _add_cand(name: str, st_x: FastState, extra_sup_credit: bool = False) -> None:
        sc = st_x.exact_remaining_knapsack_score() - 0.001 * float(st_x.total_otm)
        if extra_sup_credit:
            unclaimed_sup = sum(cnt for u, cnt in fm.supply_tower_idxs if not st_x.occupied[u])
            sc += float(unclaimed_sup * 54) * fm.lam
        candidates.append((name, st_x, sc))
        print(
            f"[artillery_combo] {tag_prefix} {name}: D{st_x.day} Lv{st_x.level} occ={st_x.occ_count} "
            f"WM=+{st_x.wm_bonus_total} Sup={st_x.supply_saved_total}f Camp={st_x.camp_food_total}f "
            f"OTM={st_x.total_otm}f score={sc:.1f}",
            flush=True,
        )

    # Path A: Timed Camps -> Full Stacked Buff Chain
    st_camps = collect_timed_camps(cur, protected=protected)
    st_a, _ = lns.buff_planner.plan_and_execute(st_camps, pave_frontiers=True, float_extra_supply=False)
    st_a = collect_timed_camps(st_a, protected=set(), max_stage_day=fm.season_days)
    _add_cand("pA", st_a)

    # Path F: Timed Camps -> Stacked Buff Chain leaving extra Supply tower FLOATING for alternating/floating_supply!
    if len(rem_sup) >= 1 and len(rem_wm) >= 1:
        st_f, _ = lns.buff_planner.plan_and_execute(st_camps, pave_frontiers=True, float_extra_supply=True)
        unclaimed_f = {i for i, _ in fm.supply_tower_idxs if not st_f.occupied[i]}
        st_f = collect_timed_camps(st_f, protected=unclaimed_f, max_stage_day=fm.season_days)
        if unclaimed_f:
            _add_cand("pF_flt", st_f, extra_sup_credit=True)

    # Path R (Lv1 below max daily food tier): Immediate 1-WM/Stacked Rocket -> Stage-2 Camps -> 2nd Buff Detonation!
    if cur.level < fm.max_daily_food_level and rem_wm:
        st_r0, _ = lns.buff_planner.plan_and_execute(cur, pave_frontiers=True, early_single_wm_rocket=True)
        rem_sup2 = [i for i, _ in fm.supply_tower_idxs if not st_r0.occupied[i]]
        rem_wm2 = [i for i, _ in fm.wm_tower_idxs if not st_r0.occupied[i]]
        rem_boss2 = [i for i in fm.boss_idxs if not st_r0.occupied[i]]
        rem_train2 = [i for i in fm.training_idxs if not st_r0.occupied[i]]
        res_l6_2 = _reserved_l6_drain_tiles(fm, st_r0, reserve_count=24)
        prot2 = set(rem_sup2) | set(rem_wm2) | set(rem_boss2) | set(rem_train2) | res_l6_2
        st_r1 = collect_timed_camps(st_r0, protected=prot2)
        st_r2, _ = lns.buff_planner.plan_and_execute(st_r1, pave_frontiers=True, float_extra_supply=False)
        st_r2 = collect_timed_camps(st_r2, protected=set(), max_stage_day=fm.season_days)
        _add_cand("pR_rk", st_r2)

        # Also test leaving remaining Supply tower floating after Rocket!
        if rem_sup2:
            st_rf, _ = lns.buff_planner.plan_and_execute(st_r1, pave_frontiers=True, float_extra_supply=True)
            unc_rf = {i for i, _ in fm.supply_tower_idxs if not st_rf.occupied[i]}
            st_rf = collect_timed_camps(st_rf, protected=unc_rf, max_stage_day=fm.season_days)
            if unc_rf:
                _add_cand("pRF_rkflt", st_rf, extra_sup_credit=True)

    # Sort candidates by unbiased score and run full combo + artillery on the top 2 distinct checkpoints!
    candidates.sort(key=lambda it: it[2], reverse=True)
    selected: list[tuple[str, FastState]] = []
    seen_sig: set[tuple[int, int, int]] = set()
    for pname, pb_st, _ in candidates:
        sig = (pb_st.wm_bonus_total, pb_st.supply_saved_total, pb_st.camp_food_total)
        if sig in seen_sig and len(selected) >= 1:
            continue
        seen_sig.add(sig)
        selected.append((pname, pb_st))
        if len(selected) >= 2:
            break

    for pname, pb_state in selected:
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


def run_campaign_tournament_cloud(args: argparse.Namespace) -> list[dict]:
    """Run the repo's full zero-seed map-agnostic `campaign_tournament.sweep` on cloud."""
    from solver.alternative.campaign_tournament import sweep as run_bracket

    mm = MapModel(
        args.season,
        args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    t0 = perf_counter()
    budget = max(120.0, float(args.time_budget))
    deadline = t0 + budget
    log = _QuietLogger(args.tag, verbose=args.verbose)
    print(
        f"[campaign_tournament] START style={args.style} seed={args.seed} toll={args.toll} "
        f"iters={args.iterations} budget={budget:.0f}s",
        flush=True,
    )
    best_sim, info = run_bracket(
        mm,
        style=str(args.style),
        seed=int(args.seed),
        toll=float(args.toll),
        iterations=int(args.iterations),
        deadline=deadline,
        log=log,
    )
    best_sim = _safe_tail(best_sim)
    rec = verify_and_save(
        best_sim,
        out_dir=args.out_dir,
        season_id=args.season,
        purchase_exp=args.purchase_exp,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
        start_grid=args.start_grid,
        tag=f"{args.tag}_ct_{args.style}_s{args.seed}",
    )
    rec["elapsed_s"] = round(perf_counter() - t0, 1)
    print(
        f"[campaign_tournament] DONE {rec['tag']} -> verified={rec['verified']} EXP={rec['pure_exp']} "
        f"food={rec['food_left']} otm={rec['otm_food']} wm={rec['wm_gained']} "
        f"camp={rec['camp_food']} roll={rec['rollover_food']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return [rec]


def run_lv1_wing_artillery(args: argparse.Namespace) -> list[dict]:
    """Run Worker 3's 8-config Rocket-Lv190 + Stacked/Mobile Supply macro portfolio -> Full Artillery."""
    from solver.breakthrough.lv1_macro import (
        default_lv1_macro_configs,
        run_lv1_custom_macro,
        score_lv1_macro_state,
    )
    from solver.core.ledger import compute_dual_ledger

    mm = MapModel(
        args.season,
        0,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    ledger = compute_dual_ledger(
        args.season,
        0,
        playable_days=args.playable_days,
        starting_food=args.starting_food,
        start_grid_override=args.start_grid,
    )
    raw_lines = [ln.strip() for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
    prefix_lines = truncate_lines_to_day(raw_lines, args.truncate_day)
    op_sim = replay_lines_to_sim(mm, prefix_lines)

    scored: list[tuple[float, str, bool, SimSession]] = []
    for mcfg in default_lv1_macro_configs():
        try:
            out_s = run_lv1_custom_macro(op_sim, mcfg)
            if out_s is None:
                continue
            sc = score_lv1_macro_state(out_s, ledger)
            is_mob = (mcfg.supply_mode == "leave_mobile")
            scored.append((float(sc["score"]), mcfg.name, is_mob, out_s))
            print(
                f"[lv1_wing] {mcfg.name}: D{out_s.s.day} Lv{out_s.s.level} WM=+{out_s.wm_gained} "
                f"Sup={out_s.supply_saved}f Camp={out_s.camp_food_gained}f OTM={out_s.total_otm}f "
                f"est_roll={sc['est_full_rollover']} score={sc['score']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[lv1_wing] skip {mcfg.name}: {type(exc).__name__}: {exc}", flush=True)

    scored.sort(key=lambda x: x[0], reverse=True)
    picked: list[tuple[str, SimSession]] = []
    if scored:
        picked.append((scored[0][1], scored[0][3]))
        # Also pick top opposite supply mode (e.g. mobile if top was stacked, or vice-versa)
        for _, nm, is_mob, sim_m in scored[1:]:
            if is_mob != scored[0][2]:
                picked.append((nm, sim_m))
                break
        if len(picked) < 2 and len(scored) >= 2:
            picked.append((scored[1][1], scored[1][3]))

    results: list[dict] = []
    for nm, pb_sim in picked:
        results.extend(_sweep_engines_on_sim(pb_sim, args, f"{args.tag}_{nm}"))
    return results


def run_artillery_polish_route(args: argparse.Namespace) -> list[dict]:
    """Locate earliest clean `(mobile_base, pure_base)` on ANY verified S25 full route -> multi-pass Full Artillery."""
    from solver.alternative.fourth_circuit import improve as circuit_improve
    from solver.alternative.fourth_exchange import reassignment as exchange_reassignment
    from solver.alternative.fourth_circuit import dispatch as circuit_dispatch, report as circuit_report

    mm = MapModel(
        args.season,
        args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
    )
    raw_lines = [ln.strip() for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
    champ = _safe_tail(replay_lines_to_sim(mm, raw_lines))
    mobile_base, pure_base = _find_clean_sweep_bases(mm, champ.lines)
    primary = mobile_base or pure_base
    if primary is None:
        print(f"[artillery_polish] WARN: no clean post-WM/camp base found on {args.input}; running tail only.", flush=True)
        return [verify_and_save(
            champ, out_dir=args.out_dir, season_id=args.season, purchase_exp=args.purchase_exp,
            starting_food=args.starting_food, playable_days=args.playable_days, start_grid=args.start_grid,
            tag=f"{args.tag}_tail_s{args.seed}",
        )]

    t0 = perf_counter()
    log = _QuietLogger(args.tag, verbose=args.verbose)
    log.offer(champ, "init")
    print(
        f"[artillery_polish] init EXP={champ.pure_exp()} food={champ.s.food} otm={champ.total_otm} | "
        f"mobile_base=D{mobile_base.s.day if mobile_base else None} pure_base=D{pure_base.s.day if pure_base else None}",
        flush=True,
    )

    # Pass 1: fourth_exchange + fourth_circuit on primary base
    paths = realized_trails(primary, champ)
    if paths:
        rng = Random(args.seed + 441)
        ex_end = perf_counter() + min(90.0, float(args.circuit_s) * 0.35)
        k = 0
        while perf_counter() + 8.0 < ex_end and k < 8:
            try:
                prop, _ = exchange_reassignment(primary, paths, rng, min(12.0, ex_end - perf_counter() - 2.0), 3 + k)
                if prop:
                    meas = circuit_report(primary, prop)
                    if min(meas["room"].values()) >= -20:
                        cand, st = circuit_dispatch(primary, champ, prop, args.seed + k, log)
                        cand = _safe_tail(cand)
                        if _rank_sim(cand) > _rank_sim(champ):
                            champ = cand
                            log.offer(champ, f"ex_{k}")
                            paths = realized_trails(primary, champ) or paths
            except Exception as exc:
                print(f"  [artillery_polish] ex_{k} warn: {exc}", flush=True)
            k += 1

        try:
            cand, _ = circuit_improve(primary, champ, args.seed, perf_counter() + float(args.circuit_s), log)
            cand = _safe_tail(cand)
            if _rank_sim(cand) > _rank_sim(champ):
                champ = cand
                log.offer(champ, "circuit")
        except Exception as exc:
            print(f"  [artillery_polish] circuit warn: {exc}", flush=True)

    # Pass 2: Full Artillery (`floating_supply` + `paid.optimize(flip=True)` + `roundtrip` + `terminal_exchange` + `optimize_tail`)
    champ = _run_artillery_on_base(
        primary,
        champ,
        seed=args.seed + 77,
        budget_s=float(getattr(args, "artillery_s", 240.0)),
        tag=args.tag,
        verbose=args.verbose,
    )
    rec = verify_and_save(
        champ,
        out_dir=args.out_dir,
        season_id=args.season,
        purchase_exp=args.purchase_exp,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
        start_grid=args.start_grid,
        tag=f"{args.tag}_polished_s{args.seed}",
    )
    rec["elapsed_s"] = round(perf_counter() - t0, 1)
    print(
        f"[artillery_polish] DONE {rec['tag']} -> verified={rec['verified']} EXP={rec['pure_exp']} "
        f"food={rec['food_left']} otm={rec['otm_food']} wm={rec['wm_gained']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return [rec]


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
        ok, uv, _ = dual_verify(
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
    st_cache = {}
    for scfg in default_steiner_configs():
        if len(scfg.wm_indices) == 0 and scfg.active_teams == (0, 1, 2):
            try:
                sim_st, _ = build_steiner_prebagua(mm, scfg, steiner_cache=st_cache)
                if sim_st is not None:
                    openings.append((f"st0_{scfg.name}", sim_st))
            except Exception:
                pass
    try:
        for sim_op, meta_op in generate_openings(mm, max_return=4):
            openings.append((f"op_{meta_op.get('variant', 'v')}", sim_op))
    except Exception:
        pass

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
    p = argparse.ArgumentParser(description="Portable S25 Lv1 & Lv190 cloud breakthrough runner")
    p.add_argument(
        "--mode",
        choices=[
            "prefix_sweep",
            "stacked_combo",
            "artillery_combo",
            "campaign_tournament_cloud",
            "lv1_wing_artillery",
            "artillery_polish_route",
            "global_lns",
            "opening_frontier",
            "lv1_engine_cloud",
            "lv190_zero_seed_cloud",
        ],
        default="artillery_combo",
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
    p.add_argument("--style", choices=["control", "portfolio", "fork", "straits", "access", "joint"], default="joint")
    p.add_argument("--iterations", type=int, default=2400)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--toll", type=float, default=2.2)
    p.add_argument("--polish-s", type=float, default=20.0)
    p.add_argument("--circuit-s", type=float, default=180.0)
    p.add_argument("--artillery-s", type=float, default=240.0)
    p.add_argument("--time-budget", type=float, default=1200.0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.mode == "prefix_sweep":
        if not args.input:
            raise SystemExit("--input is required for --mode prefix_sweep")
        results = run_prefix_sweep(args)
    elif args.mode in ("stacked_combo", "artillery_combo"):
        if not args.input:
            raise SystemExit("--input is required for --mode stacked_combo/artillery_combo")
        results = run_stacked_combo(args)
    elif args.mode == "campaign_tournament_cloud":
        results = run_campaign_tournament_cloud(args)
    elif args.mode == "lv1_wing_artillery":
        if not args.input:
            raise SystemExit("--input is required for --mode lv1_wing_artillery")
        results = run_lv1_wing_artillery(args)
    elif args.mode == "artillery_polish_route":
        if not args.input:
            raise SystemExit("--input is required for --mode artillery_polish_route")
        results = run_artillery_polish_route(args)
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
