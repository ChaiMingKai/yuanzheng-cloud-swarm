"""Unified CLI entry point for Expedition route search, warm-start LNS, shard merge, and verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from rules_engine import WEEKLY_POLICIES, detect_route_weekly_plan, verify_universal_route
from solver.budget import SearchBudget, resolve_cp_workers
from solver.model import RouteCandidate, ScenarioSpec, SeasonModel
from solver.verify import double_verify_route_file, verify_solver_route


def _parse_shard(raw: str) -> tuple[int, int]:
    parts = raw.strip().split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid --shard {raw!r}; expected i/N")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise argparse.ArgumentTypeError(f"Shard {idx} out of 0..{total - 1}")
    return idx, total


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
    from solver.lns import run_anytime_search

    t0, scen, (s_idx, s_cnt) = time.perf_counter(), _scenario_from_ns(ns), ns.shard
    budget = SearchBudget.preset(ns.budget, cp_workers=resolve_cp_workers())
    if ns.scale is not None:
        budget = budget.scaled(ns.scale)
    if ns.seconds is not None:
        budget = budget.with_overrides(total_seconds=ns.seconds)
    out_dir = ns.out_dir or (Path("solver_outputs") / f"s{scen.season_id}_buy{scen.purchase_exp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = SeasonModel.from_scenario(scen)
    init_pool = _load_seed_pool(model, ns.seed_route, ns.resume_checkpoint)
    cands = run_anytime_search(
        model,
        budget,
        initial_routes=init_pool or None,
        shard_index=s_idx,
        shard_count=s_cnt,
        seed=ns.seed,
    )
    if not cands:
        raise RuntimeError("run_anytime_search returned zero valid routes")

    best = max(cands, key=lambda c: c.rank_key)
    rname = f"S{scen.season_id}_buy{scen.purchase_exp}_{best.pure_exp}_s{s_idx}.txt"
    rtext = "\n".join(best.lines)
    rpath = out_dir / rname
    rpath.write_text(rtext + "\n", encoding="utf-8")
    rep = double_verify_route_file(rpath, scen, verbose=False)

    # Export up to 3 distinct verified elite candidates into `<out_dir>/candidates/` for cloud harvest
    elite_dir = out_dir / "candidates"
    saved_elites: list[str] = []
    seen_txt = {rtext}
    for e_idx, ec in enumerate(sorted(cands, key=lambda c: c.rank_key, reverse=True)):
        if len(saved_elites) >= 3:
            break
        etext = "\n".join(ec.lines)
        if etext in seen_txt:
            continue
        elite_dir.mkdir(parents=True, exist_ok=True)
        epath = elite_dir / f"S{scen.season_id}_buy{scen.purchase_exp}_{ec.pure_exp}_s{s_idx}_e{e_idx}.txt"
        epath.write_text(etext + "\n", encoding="utf-8")
        try:
            double_verify_route_file(epath, scen, verbose=False)
            seen_txt.add(etext)
            saved_elites.append(str(epath.relative_to(out_dir).as_posix()))
        except ValueError:
            epath.unlink(missing_ok=True)

    extra = {
        "shard": f"{s_idx}/{s_cnt}",
        "seed": ns.seed,
        "seed_pool_size": len(init_pool),
        "saved_elites": saved_elites,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    _write_champion(out_dir, rname, rtext, rep, extra)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "file": rname,
                **extra,
                **rep,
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
        f"SOLVED S{scen.season_id} shard={s_idx}/{s_cnt} "
        f"PureEXP={rep['pure_exp']} Food={rep['food_left']} OTM={rep['total_otm_food']} "
        f"WM={rep['war_merit_bonus']} Bagua=D{rep['bagua_day']} -> {rpath}"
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
        description="Expedition Unified Solver CLI (Cold-Start & Warm-Start LNS + Crossover)",
    )
    sub = parser.add_subparsers(dest="command")
    p_solve = sub.add_parser("solve", help="Run cold-start or warm-start anytime LNS route optimization")
    _add_scenario_args(p_solve)
    p_solve.add_argument("--budget", choices=("smoke", "ci", "standard", "cloud"), default="standard")
    p_solve.add_argument("--scale", type=float, default=None)
    p_solve.add_argument("--seconds", type=float, default=None)
    p_solve.add_argument("--shard", type=_parse_shard, default=(0, 1))
    p_solve.add_argument("--seed", type=int, default=0)
    p_solve.add_argument(
        "--seed-route",
        action="append",
        default=[],
        help="Warm-start .txt route, champion.json, directory, or comma-separated list of elite routes (repeatable)",
    )
    p_solve.add_argument("--resume-checkpoint", type=Path, default=None)
    p_solve.add_argument("--out-dir", type=Path, default=None)

    p_merge = sub.add_parser("merge", help="Double-verify and merge cloud shard .txt routes")
    p_merge.add_argument("--inputs", nargs="+", required=True)
    _add_scenario_args(p_merge)
    p_merge.add_argument("--out-dir", type=Path, default=None)

    p_verify = sub.add_parser("verify", help="Strictly replay and verify a route .txt file")
    p_verify.add_argument("route")
    _add_scenario_args(p_verify, weekly_default=None)
    p_verify.add_argument("--verify-trial-loadout", action="store_true")

    ns = parser.parse_args(argv)
    handlers = {"solve": _cmd_solve, "merge": _cmd_merge, "verify": _cmd_verify}
    if ns.command in handlers:
        return handlers[ns.command](ns)
    parser.print_help()
    return 0 if argv == [] or not sys.argv[1:] else 2


if __name__ == "__main__":
    raise SystemExit(main())
