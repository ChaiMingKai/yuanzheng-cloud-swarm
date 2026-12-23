"""Unified CLI entry point for Expedition route search, cloud sharding, aggregation, and verification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

from rules_engine import WEEKLY_POLICIES, detect_route_weekly_plan, verify_universal_route
from solver.budget import SearchBudget, resolve_cp_workers
from solver.model import RouteCandidate, ScenarioSpec, SeasonModel
from solver.priors.registry import default_registry
from solver.search_core.aggregate import aggregate_shard_routes
from solver.search_core.lns_engine import run_anytime_search
from solver.search_core.telemetry import build_route_telemetry
from solver.verify import double_verify_route_file, verify_solver_route


def _parse_shard(raw: str) -> tuple[int, int]:
    parts = raw.strip().split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid --shard {raw!r}; expected i/N")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise argparse.ArgumentTypeError(f"Shard {idx} out of 0..{total - 1}")
    return idx, total


def _resolve_shard(ns: argparse.Namespace) -> tuple[int, int]:
    s_idx, s_cnt = ns.shard
    if ns.shard_count is not None:
        s_cnt = int(ns.shard_count)
    if ns.shard_index is not None:
        s_idx = int(ns.shard_index)
    if s_cnt < 1 or s_idx < 0 or s_idx >= s_cnt:
        raise ValueError(f"Invalid shard configuration: shard_index={s_idx}, shard_count={s_cnt}")
    return s_idx, s_cnt


def _parse_priors_arg(raw: str | None) -> list[str] | None:
    if not raw or raw.strip().lower() == "auto":
        return None
    names = [p.strip() for p in raw.split(",") if p.strip() and p.strip().lower() != "auto"]
    return names or None


def _add_scenario_args(
    p: argparse.ArgumentParser,
    *,
    weekly_default: str | None = "OPTIMISTIC_100",
) -> None:
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--purchase-exp", type=int, default=0)
    p.add_argument("--playable-days", type=int, default=None)
    p.add_argument("--starting-food", type=int, default=None)
    p.add_argument("--start-grid", "--start-grid-override", dest="start_grid_override", type=int, default=None)
    p.add_argument(
        "--tower-buff-override",
        type=lambda s: {int(k): str(v) for k, v in json.loads(s).items()},
        default=None,
    )
    p.add_argument("--weekly-policy", choices=sorted(WEEKLY_POLICIES), default=weekly_default)


def _scenario_from_ns(ns: argparse.Namespace, *, weekly_override=None) -> ScenarioSpec:
    return ScenarioSpec(
        ns.season,
        ns.purchase_exp,
        ns.playable_days,
        ns.start_grid_override,
        ns.starting_food,
        ns.tower_buff_override,
        weekly_override or WEEKLY_POLICIES[ns.weekly_policy or "OPTIMISTIC_100"],
    )


def _write_champion(
    out_dir: Path,
    name: str,
    text: str,
    rep: dict[str, Any],
    extra: dict[str, Any],
) -> Path:
    rpath = out_dir / name
    rpath.write_text(text + "\n", encoding="utf-8")
    entry = {
        "file": name,
        "action_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        **extra,
        **rep,
    }
    (out_dir / "champion.json").write_text(
        json.dumps({"route": entry, **entry}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return rpath


def _extract_lines_from_path(src: Path) -> list[tuple[str, list[str]]]:
    """Resolve `.txt` route, `champion.json`, or directory of `.txt` routes into `(tag, lines)` pairs."""
    res = src.resolve()
    if res.is_dir():
        out: list[tuple[str, list[str]]] = []
        for fp in sorted(res.rglob("*.txt")):
            out.append((fp.stem, fp.read_text(encoding="utf-8-sig").splitlines()))
        return out
    if not res.is_file():
        raise FileNotFoundError(f"Seed/checkpoint path not found: {src}")
    if res.suffix.lower() == ".json":
        doc = json.loads(res.read_text(encoding="utf-8"))
        if isinstance(doc.get("lines"), list):
            return [(res.stem, [str(x) for x in doc["lines"]])]
        rel_file = doc.get("file") or (doc.get("route") or {}).get("file")
        if rel_file:
            rfile = (res.parent / str(rel_file)).resolve()
            return [(rfile.stem, rfile.read_text(encoding="utf-8-sig").splitlines())]
        raise ValueError(f"Unrecognized JSON seed/checkpoint format: {res}")
    return [(res.stem, res.read_text(encoding="utf-8-sig").splitlines())]


def _load_seed_pool(
    model: SeasonModel,
    seed_specs: list[str] | None,
    resume_ckpt: Path | None,
) -> list[RouteCandidate]:
    from solver.fast_sim import replay_route_lines

    raw_paths: list[Path] = []
    for spec in seed_specs or ():
        for part in str(spec).split(","):
            cleaned = part.strip()
            if cleaned:
                raw_paths.append(Path(cleaned))
    if resume_ckpt is not None:
        raw_paths.append(resume_ckpt)

    seen_hashes: set[str] = set()
    pool: list[RouteCandidate] = []
    for src in raw_paths:
        for tag, lines in _extract_lines_from_path(src):
            try:
                sim = replay_route_lines(model, lines)
            except ValueError:
                continue
            if not sim.season_over:
                if sim.day == 1 and sim.purchased_exp < model.purchase_exp:
                    if not sim.buy_level(0, model.purchase_exp - sim.purchased_exp):
                        continue
                while not sim.season_over:
                    if (sim.day >= model.season_days) or ((sim.day + 1) in model.weekly_refresh_days):
                        for amt in list(sim.weekly_pool):
                            sim.claim_weekly(amt)
                    if sim.daily_patrol_flags > 0:
                        sim.patrol()
                    sim.end_day()
            if sim.purchased_exp != model.purchase_exp:
                continue
            cand = sim.to_candidate(tag=f"seed:{tag}")
            digest = hashlib.sha256("\n".join(cand.lines).encode("utf-8")).hexdigest()
            if digest not in seen_hashes:
                seen_hashes.add(digest)
                pool.append(cand)
    pool.sort(key=lambda c: c.rank_key, reverse=True)
    return pool


def _cmd_solve(ns: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    scen = _scenario_from_ns(ns)
    s_idx, s_cnt = _resolve_shard(ns)
    prior_names = _parse_priors_arg(ns.priors)

    budget = SearchBudget.preset(ns.budget, cp_workers=resolve_cp_workers())
    if ns.scale is not None:
        budget = budget.scaled(ns.scale)
    if ns.seconds is not None:
        budget = budget.with_overrides(total_seconds=ns.seconds)
    out_dir = ns.out_dir or (Path("solver_outputs") / f"s{scen.season_id}_buy{scen.purchase_exp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = SeasonModel.from_scenario(scen)
    seed_mode = ns.seed_mode
    if seed_mode is None:
        seed_mode = "warm_start" if (ns.seed_route or ns.resume_checkpoint is not None) else "zero_seed"
    if seed_mode == "zero_seed":
        init_pool: list[RouteCandidate] = []
    else:
        init_pool = _load_seed_pool(model, ns.seed_route, ns.resume_checkpoint)
        if not init_pool and (ns.seed_route or ns.resume_checkpoint is not None):
            raise ValueError("seed-mode=warm_start requested, but zero valid seed routes loaded")

    live_txt = out_dir / f"live_best_s{s_idx}.txt"
    live_json = out_dir / "live_best.json"

    def _on_new_best(cand: RouteCandidate) -> None:
        try:
            body = "\n".join(cand.lines) + "\n"
            tmp_txt = out_dir / f".live_best_s{s_idx}.tmp"
            tmp_txt.write_text(body, encoding="utf-8")
            tmp_txt.replace(live_txt)
            tmp_json = out_dir / ".live_best.json.tmp"
            tmp_json.write_text(
                json.dumps(
                    {
                        "file": live_txt.name,
                        "pure_exp": cand.pure_exp,
                        "food_left": cand.food_left,
                        "total_otm": cand.total_otm,
                        "tag": cand.tag,
                        "shard": f"{s_idx}/{s_cnt}",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp_json.replace(live_json)
        except OSError:
            pass

    run_trace: dict[str, Any] = {}
    cands = run_anytime_search(
        model,
        budget,
        initial_routes=init_pool or None,
        shard_index=s_idx,
        shard_count=s_cnt,
        seed=ns.seed,
        prior_names=prior_names,
        stall_switch_seconds=ns.stall_switch_seconds,
        stall_exit_seconds=ns.stall_exit_seconds,
        telemetry_out=run_trace,
        on_new_best=_on_new_best,
    )
    if not cands:
        raise RuntimeError("run_anytime_search returned zero valid routes")

    best = max(cands, key=lambda c: c.rank_key)
    rname = f"S{scen.season_id}_buy{scen.purchase_exp}_{best.pure_exp}_s{s_idx}.txt"
    rtext = "\n".join(best.lines)
    rpath = out_dir / rname
    rpath.write_text(rtext + "\n", encoding="utf-8")
    rep = double_verify_route_file(rpath, scen, verbose=False)

    from solver.fast_sim import replay_route_lines

    elite_dir = out_dir / "candidates"
    saved_elites: list[str] = []
    seen_txt = {rtext}
    top_k = max(1, int(ns.top_k))
    for e_idx, ec in enumerate(sorted(cands, key=lambda c: c.rank_key, reverse=True)):
        if len(saved_elites) >= top_k:
            break
        etext = "\n".join(ec.lines)
        if etext in seen_txt:
            continue
        try:
            esim = replay_route_lines(model, ec.lines)
            if not esim.season_over or esim.purchased_exp != model.purchase_exp:
                continue
        except ValueError:
            continue
        elite_dir.mkdir(parents=True, exist_ok=True)
        epath = elite_dir / f"S{scen.season_id}_buy{scen.purchase_exp}_{ec.pure_exp}_s{s_idx}_e{e_idx}.txt"
        epath.write_text(etext + "\n", encoding="utf-8")
        seen_txt.add(etext)
        saved_elites.append(str(epath.relative_to(out_dir).as_posix()))

    elapsed_s = round(time.perf_counter() - t0, 2)
    extra = {
        "shard": f"{s_idx}/{s_cnt}",
        "seed": ns.seed,
        "seed_mode": seed_mode,
        "seed_pool_size": len(init_pool),
        "priors_requested": prior_names or "auto",
        "saved_elites": saved_elites,
        "elapsed_seconds": elapsed_s,
        "stall_switches": run_trace.get("stall_switches", 0),
        "stop_reason": run_trace.get("stop_reason", "completed"),
    }
    _write_champion(out_dir, rname, rtext, rep, extra)
    for tmp_f in (live_txt, live_json):
        try:
            if tmp_f.exists():
                tmp_f.unlink()
        except OSError:
            pass

    telemetry_doc = build_route_telemetry(
        model,
        best,
        admissible_ub=run_trace.get("admissible_ub"),
        budget=budget,
        milestones=run_trace.get("milestones", []),
        extra={
            "file": rname,
            "action_sha256": hashlib.sha256(rtext.encode("utf-8")).hexdigest(),
            "shard": f"{s_idx}/{s_cnt}",
            "seed": ns.seed,
            "seed_mode": seed_mode,
            "used_priors": run_trace.get("used_priors", []),
            "stall_switches": run_trace.get("stall_switches", 0),
            "stop_reason": run_trace.get("stop_reason", "completed"),
            "full_routes_evaluated": int(run_trace.get("full_routes_evaluated", len(cands))),
            "kernel_batch_evals": int(run_trace.get("kernel_batch_evals", 0)),
            "portfolio_unique_count": int(run_trace.get("portfolio_unique_count", len(cands))),
            "elapsed_seconds": elapsed_s,
            "verified": True,
        },
    )
    (out_dir / "telemetry.json").write_text(
        json.dumps(telemetry_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if ns.telemetry_json is not None:
        ns.telemetry_json.parent.mkdir(parents=True, exist_ok=True)
        ns.telemetry_json.write_text(
            json.dumps(telemetry_doc, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "file": rname,
                **extra,
                **rep,
                "admissible_ub": telemetry_doc["admissible_ub"],
                "gap_to_ub": telemetry_doc["gap_to_ub"],
                "avg_exp_per_food": telemetry_doc["avg_exp_per_food"],
                "candidate_count": len(cands),
                "candidates": [
                    {
                        "tag": c.tag,
                        "pure_exp": c.pure_exp,
                        "food_left": c.food_left,
                        "total_otm": c.total_otm,
                        "bagua_day": c.bagua_day,
                        "war_merit_bonus": c.war_merit_bonus,
                    }
                    for c in cands
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"SOLVED S{scen.season_id} shard={s_idx}/{s_cnt} mode={seed_mode} "
        f"PureEXP={rep['pure_exp']} (UB={telemetry_doc['admissible_ub']}, Gap={telemetry_doc['gap_to_ub']}) "
        f"Food={rep['food_left']} OTM={rep['total_otm_food']} WM={rep['war_merit_bonus']} "
        f"Bagua=D{rep['bagua_day']} Stop={extra['stop_reason']} -> {rpath}"
    )
    return 0


def _cmd_aggregate(ns: argparse.Namespace) -> int:
    scen = _scenario_from_ns(ns)
    budget = SearchBudget.preset(ns.budget, cp_workers=resolve_cp_workers())
    if ns.scale is not None:
        budget = budget.scaled(ns.scale)
    out_dir = ns.out_dir or (Path("solver_outputs") / f"s{scen.season_id}_buy{scen.purchase_exp}_aggregate")
    res = aggregate_shard_routes(
        scen,
        [Path(x) for x in ns.inputs],
        out_dir,
        budget,
        seconds=ns.seconds,
        seed=ns.seed,
        top_peaks=ns.top_peaks,
        min_jaccard=ns.min_jaccard,
        summary_md_path=ns.summary_md,
        telemetry_json_path=ns.telemetry_json,
    )
    print(
        f"AGGREGATED S{scen.season_id} ({res['harvested_unique_routes']} unique routes) -> "
        f"PureEXP={res['pure_exp']} (UB={res['admissible_ub']}, Gap={res['gap_to_ub']}, "
        f"+{res['gain_over_harvest']} vs raw harvest) Food={res['food_left']} "
        f"OTM={res['total_otm']} Bagua=D{res['bagua_day']} -> {out_dir / res['file']}"
    )
    return 0


def _cmd_priors(ns: argparse.Namespace) -> int:
    reg = default_registry()
    rows = [
        {
            "name": p.spec.name,
            "scope": p.spec.scope,
            "is_control": p.spec.is_control,
            "description": p.spec.description,
            "genes": [g.to_dict() for g in p.spec.default_genes],
        }
        for p in reg.list_priors()
    ]
    if ns.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            ctrl = " [CONTROL]" if row["is_control"] else ""
            print(f"- {row['name']} ({row['scope']}){ctrl}: {row['description']}")
            for g in row["genes"]:
                print(
                    f"    gene={g['name']} bagua_first={g['bagua_first']} bg_agg={g['bagua_aggression']} "
                    f"otm_pen={g['otm_cleanliness']} wm_thr={g['preserve_high_wm_threshold']} "
                    f"camp_w={g['camp_priority_weight']} spread={g['team_spread_mode']}"
                )
    return 0


def _cmd_merge(ns: argparse.Namespace) -> int:
    scen = _scenario_from_ns(ns)
    out_dir = ns.out_dir or (Path("solver_outputs") / f"s{ns.season}_buy{ns.purchase_exp}_merged")
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[Path] = set()
    files = [
        rp
        for raw in ns.inputs
        for p in [Path(raw)]
        for fp in ([p] if p.is_file() else (sorted(p.rglob("*.txt")) if p.is_dir() else []))
        for rp in [fp.resolve()]
        if rp.suffix.lower() == ".txt" and rp not in seen and not seen.add(rp)
    ]
    if not files:
        raise ValueError(f"No .txt routes found under inputs: {ns.inputs}")
    verified_pairs: list[tuple[dict[str, Any], Path]] = []
    for fp in files:
        verified_pairs.append((double_verify_route_file(fp, scen, verbose=False), fp))
    best_rep, best_path = max(
        verified_pairs,
        key=lambda pair: (pair[0]["pure_exp"], pair[0]["food_left"], -pair[0]["total_otm_food"]),
    )
    rtext = "\n".join(best_path.read_text(encoding="utf-8-sig").splitlines())
    cname = f"S{scen.season_id}_buy{scen.purchase_exp}_{best_rep['pure_exp']}_champion.txt"
    cpath = _write_champion(
        out_dir,
        cname,
        rtext,
        best_rep,
        {"source_file": str(best_path), "verified_count": len(files)},
    )
    print(
        f"MERGED {len(files)} routes -> PureEXP={best_rep['pure_exp']} "
        f"Food={best_rep['food_left']} OTM={best_rep['total_otm_food']} -> {cpath}"
    )
    return 0


def _cmd_verify(ns: argparse.Namespace) -> int:
    wplan = WEEKLY_POLICIES[ns.weekly_policy] if ns.weekly_policy else None
    if ns.playable_days is not None or ns.starting_food is not None:
        verify_solver_route(
            ns.route,
            season_id=ns.season,
            purchase_exp=ns.purchase_exp,
            playable_days=ns.playable_days,
            start_grid_override=ns.start_grid_override,
            starting_food=ns.starting_food,
            tower_buff_override=ns.tower_buff_override,
            weekly_plan=wplan,
            verbose=True,
        )
    elif ns.verify_trial_loadout:
        auto_wp = wplan or detect_route_weekly_plan(
            Path(ns.route).read_text(encoding="utf-8-sig").splitlines()
        )
        double_verify_route_file(ns.route, _scenario_from_ns(ns, weekly_override=auto_wp), verbose=True)
    else:
        verify_universal_route(
            ns.route,
            season_id=ns.season,
            purchase_exp=ns.purchase_exp,
            start_grid_override=ns.start_grid_override,
            tower_buff_override=ns.tower_buff_override,
            verify_trial_loadout=False,
            verbose=True,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m solver",
        description="Expedition Unified Solver CLI (3-Layer Zero-Seed Search, Cloud Sharding & Aggregation)",
    )
    sub = parser.add_subparsers(dest="command")

    p_solve = sub.add_parser("solve", help="Run zero-seed or warm-start anytime search on one shard")
    _add_scenario_args(p_solve)
    p_solve.add_argument("--budget", choices=("smoke", "ci", "standard", "cloud"), default="standard")
    p_solve.add_argument("--scale", type=float, default=None)
    p_solve.add_argument("--seconds", type=float, default=None)
    p_solve.add_argument("--shard", type=_parse_shard, default=(0, 1), help="Shard spec i/N (legacy form)")
    p_solve.add_argument("--shard-index", type=int, default=None, help="0-based shard index")
    p_solve.add_argument("--shard-count", type=int, default=None, help="Total number of parallel shards")
    p_solve.add_argument(
        "--priors",
        type=str,
        default="auto",
        help="Comma-separated Layer 3 prior plugin names, or 'auto' for shard-orthogonal dispatch",
    )
    p_solve.add_argument(
        "--seed-mode",
        choices=("zero_seed", "warm_start"),
        default=None,
        help="Force pure zero_seed (ignores --seed-route) or warm_start",
    )
    p_solve.add_argument("--seed", type=int, default=0)
    p_solve.add_argument(
        "--stall-switch-seconds",
        type=float,
        default=None,
        help="Switch to unexplored prior / macro destroy restart after N seconds without improvement",
    )
    p_solve.add_argument(
        "--stall-exit-seconds",
        type=float,
        default=None,
        help="Safely save outputs and exit early after N seconds without improvement post-restart",
    )
    p_solve.add_argument("--telemetry-json", type=Path, default=None, help="Additional path to emit structured telemetry JSON")
    p_solve.add_argument("--top-k", type=int, default=5, help="Max diverse verified elite candidates exported per shard")
    p_solve.add_argument(
        "--seed-route",
        action="append",
        default=[],
        help="Warm-start .txt route, champion.json, directory, or comma-separated list (repeatable)",
    )
    p_solve.add_argument("--resume-checkpoint", type=Path, default=None)
    p_solve.add_argument("--out-dir", type=Path, default=None)

    p_agg = sub.add_parser(
        "aggregate",
        help="Harvest multi-shard routes, select distinct topological peaks, run crossover + LNS, and double-verify",
    )
    p_agg.add_argument("--inputs", nargs="+", required=True, help="Shard directories, .txt files, or champion/telemetry JSONs")
    _add_scenario_args(p_agg)
    p_agg.add_argument("--budget", choices=("smoke", "ci", "standard", "cloud"), default="standard")
    p_agg.add_argument("--scale", type=float, default=None)
    p_agg.add_argument("--seconds", type=float, default=60.0)
    p_agg.add_argument("--seed", type=int, default=0)
    p_agg.add_argument("--top-peaks", type=int, default=8)
    p_agg.add_argument("--min-jaccard", type=float, default=0.02)
    p_agg.add_argument("--out-dir", type=Path, default=None)
    p_agg.add_argument("--summary-md", type=Path, default=None)
    p_agg.add_argument("--telemetry-json", type=Path, default=None)

    p_priors = sub.add_parser("priors", help="List dynamically discovered Layer 3 prior plugins and their genes")
    p_priors.add_argument("--json", action="store_true")

    p_merge = sub.add_parser("merge", help="Double-verify and merge cloud shard .txt routes (no refinement)")
    p_merge.add_argument("--inputs", nargs="+", required=True)
    _add_scenario_args(p_merge)
    p_merge.add_argument("--out-dir", type=Path, default=None)

    p_verify = sub.add_parser("verify", help="Strictly replay and verify a route .txt file")
    p_verify.add_argument("route")
    _add_scenario_args(p_verify, weekly_default=None)
    p_verify.add_argument("--verify-trial-loadout", action="store_true")

    ns = parser.parse_args(argv)
    handlers = {
        "solve": _cmd_solve,
        "aggregate": _cmd_aggregate,
        "priors": _cmd_priors,
        "merge": _cmd_merge,
        "verify": _cmd_verify,
    }
    if ns.command in handlers:
        return handlers[ns.command](ns)
    parser.print_help()
    return 0 if argv == [] or not sys.argv[1:] else 2


if __name__ == "__main__":
    raise SystemExit(main())
