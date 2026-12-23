"""Multi-shard aggregation, structural peak selection, cross-topology crossover, and verification (Layer 2)."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

from solver._fast_kernel import get_kernel_batch_eval_count
from solver.budget import SearchBudget
from solver.fast_sim import replay_route_lines
from solver.model import RouteCandidate, ScenarioSpec, SeasonModel
from solver.search_core.lns_engine import run_anytime_search
from solver.search_core.operators import (
    corridor_block_destroy_repair,
    cross_topology_crossover,
    jaccard_distance,
    post_bagua_macro_resweep,
    route_topology_fingerprint,
    territory_boundary_repartition,
)
from solver.search_core.telemetry import (
    build_route_telemetry,
    compute_global_admissible_ub,
    render_leaderboard_markdown,
)
from solver.verify import double_verify_route_file


def _collect_route_files_and_meta(
    inputs: Sequence[Path],
) -> tuple[list[Path], dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    seen: set[Path] = set()
    route_files: list[Path] = []
    meta_by_sha: dict[str, dict[str, Any]] = {}
    shard_milestones: list[dict[str, Any]] = []
    seen_telem_keys: set[tuple[str, str]] = set()
    stage1_evals: dict[str, int] = {
        "stage1_full_routes_evaluated": 0,
        "stage1_kernel_batch_evals": 0,
        "stage1_portfolio_unique_count": 0,
        "stage1_shards_reported": 0,
    }

    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() == ".txt":
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    route_files.append(rp)
            elif p.suffix.lower() == ".json":
                _ingest_json_meta(p, seen, route_files, meta_by_sha, shard_milestones, seen_telem_keys, stage1_evals)
        elif p.is_dir():
            for jp in sorted(p.rglob("*.json")):
                _ingest_json_meta(jp, seen, route_files, meta_by_sha, shard_milestones, seen_telem_keys, stage1_evals)
            for fp in sorted(p.rglob("*.txt")):
                rp = fp.resolve()
                if rp not in seen:
                    seen.add(rp)
                    route_files.append(rp)
    return route_files, meta_by_sha, shard_milestones, stage1_evals


def _ingest_json_meta(
    jp: Path,
    seen: set[Path],
    route_files: list[Path],
    meta_by_sha: dict[str, dict[str, Any]],
    shard_milestones: list[dict[str, Any]],
    seen_telem_keys: set[tuple[str, str]],
    stage1_evals: dict[str, int],
) -> None:
    try:
        doc = json.loads(jp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(doc, dict):
        return
    sha = doc.get("action_sha256") or (doc.get("topology_fingerprint") or {}).get("action_sha256")
    if isinstance(sha, str) and sha:
        meta_by_sha[sha] = {
            "source_prior": doc.get("source_prior"),
            "source_operator": doc.get("source_operator") or doc.get("tag"),
            "shard": doc.get("shard"),
        }
    if any(k in doc for k in ("full_routes_evaluated", "kernel_batch_evals", "portfolio_unique_count")):
        t_key = (str(doc.get("shard") or jp.parent.name), str(sha or jp.resolve()))
        if t_key not in seen_telem_keys:
            seen_telem_keys.add(t_key)
            stage1_evals["stage1_shards_reported"] += 1
            stage1_evals["stage1_full_routes_evaluated"] += int(doc.get("full_routes_evaluated") or 0)
            stage1_evals["stage1_kernel_batch_evals"] += int(doc.get("kernel_batch_evals") or 0)
            stage1_evals["stage1_portfolio_unique_count"] += int(doc.get("portfolio_unique_count") or 0)
    ms_list = doc.get("milestones")
    if isinstance(ms_list, list):
        shard_tag = str(doc.get("shard") or jp.parent.name)
        for ms in ms_list:
            if isinstance(ms, dict) and "pure_exp" in ms:
                shard_milestones.append({**ms, "tag": f"{shard_tag}:{ms.get('tag', '-')}"})
    rel_file = doc.get("file") or (doc.get("route") or {}).get("file")
    if isinstance(rel_file, str) and rel_file:
        cand_p = (jp.parent / rel_file).resolve()
        if cand_p.is_file() and cand_p.suffix.lower() == ".txt" and cand_p not in seen:
            seen.add(cand_p)
            route_files.append(cand_p)


def select_diverse_peaks(
    model: SeasonModel,
    candidates: Sequence[RouteCandidate],
    *,
    max_peaks: int = 8,
    min_jaccard: float = 0.02,
) -> list[RouteCandidate]:
    """Select highest-scoring structurally distinct topological peaks."""
    ranked = sorted(candidates, key=lambda c: c.rank_key, reverse=True)
    peaks: list[RouteCandidate] = []
    peak_fps: list[tuple[int, int | None, int]] = []
    seen_sha: set[str] = set()

    for c in ranked:
        fp = route_topology_fingerprint(model, c)
        if fp.action_sha256 in seen_sha:
            continue
        seen_sha.add(fp.action_sha256)
        is_distinct = True
        for om, bg, ap in peak_fps:
            dist = jaccard_distance(fp.occupied_mask, om)
            if dist < min_jaccard and fp.bagua_day == bg and fp.activated_portal_mask == ap:
                is_distinct = False
                break
        if is_distinct or not peaks:
            peaks.append(c)
            peak_fps.append((fp.occupied_mask, fp.bagua_day, fp.activated_portal_mask))
            if len(peaks) >= max_peaks:
                break

    # Fill up to max_peaks with next highest unique routes if fewer distinct basins exist
    if len(peaks) < max_peaks:
        picked_lines = {tuple(p.lines) for p in peaks}
        for c in ranked:
            if len(peaks) >= max_peaks:
                break
            t_l = tuple(c.lines)
            if t_l not in picked_lines:
                picked_lines.add(t_l)
                peaks.append(c)
    return peaks


def aggregate_shard_routes(
    scenario: ScenarioSpec,
    inputs: Sequence[Path],
    out_dir: Path,
    budget: SearchBudget,
    *,
    seconds: float = 60.0,
    seed: int = 0,
    top_peaks: int = 8,
    min_jaccard: float = 0.02,
    summary_md_path: Path | None = None,
    telemetry_json_path: Path | None = None,
) -> dict[str, Any]:
    """Harvest multi-shard routes, select distinct peaks, run crossover + LNS, and strictly double-verify."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = SeasonModel.from_scenario(scenario)
    global_ub = compute_global_admissible_ub(model, budget)
    k_eval_start = get_kernel_batch_eval_count()
    stage2_full_routes_evaluated = 0
    lns_trace: dict[str, Any] = {}

    route_files, meta_by_sha, shard_milestones, stage1_evals = _collect_route_files_and_meta(inputs)
    if not route_files:
        raise ValueError(f"No .txt routes found under inputs: {[str(x) for x in inputs]}")

    dedup_pool: dict[str, RouteCandidate] = {}
    for fp in route_files:
        raw_lines = fp.read_text(encoding="utf-8-sig").splitlines()
        try:
            sim = replay_route_lines(model, raw_lines)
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
        text = "\n".join(sim.lines)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = meta_by_sha.get(sha, {})
        src_tag = str(meta.get("source_operator") or meta.get("source_prior") or f"shard:{fp.stem}")
        cand = sim.to_candidate(tag=src_tag)
        if sha not in dedup_pool or cand.rank_key > dedup_pool[sha].rank_key:
            dedup_pool[sha] = cand

    if not dedup_pool:
        raise RuntimeError("Zero valid routes survived FastSim replay across all aggregate inputs")

    harvested_count = len(dedup_pool)
    peaks = select_diverse_peaks(model, list(dedup_pool.values()), max_peaks=max(2, top_peaks), min_jaccard=min_jaccard)
    initial_best = peaks[0]
    rng = random.Random(seed)
    agg_milestones: list[dict[str, Any]] = [
        {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "pure_exp": initial_best.pure_exp,
            "food_left": initial_best.food_left,
            "total_otm": initial_best.total_otm,
            "tag": f"harvest_best:{initial_best.tag}",
        }
    ]
    all_candidates: dict[str, RouteCandidate] = dict(dedup_pool)

    def _register_cand(c: RouteCandidate | None, *, count_eval: bool = True) -> RouteCandidate | None:
        nonlocal stage2_full_routes_evaluated
        if c is None:
            return None
        if count_eval:
            stage2_full_routes_evaluated += 1
        sha_c = hashlib.sha256("\n".join(c.lines).encode("utf-8")).hexdigest()
        prev_best_rk = max(x.rank_key for x in all_candidates.values())
        if sha_c not in all_candidates or c.rank_key > all_candidates[sha_c].rank_key:
            all_candidates[sha_c] = c
        if c.rank_key > prev_best_rk:
            agg_milestones.append(
                {
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "pure_exp": c.pure_exp,
                    "food_left": c.food_left,
                    "total_otm": c.total_otm,
                    "tag": c.tag,
                }
            )
        return c

    # Stage 2A: Cross-Topology Peak Crossover + Macro Graph Operators (fair per-call deadline slicing!)
    eff_seconds = max(0.0, float(seconds))
    deadline = time.perf_counter() + eff_seconds
    if eff_seconds >= 0.5:
        xover_dl = time.perf_counter() + eff_seconds * 0.45
        if len(peaks) >= 2 and model.season_days >= 8:
            pair_list = [
                (peaks[i], peaks[j])
                for i in range(min(len(peaks), 4))
                for j in range(i + 1, min(len(peaks), 5))
            ]
            # Reserve 25% of Stage 2A for repartition / corridor-block operators on top peaks
            pair_dl_end = time.perf_counter() + (xover_dl - time.perf_counter()) * 0.75
            total_x_calls = max(1, len(pair_list) * 2)
            done_calls = 0
            for pair_idx, (pa, pb) in enumerate(pair_list):
                now_p = time.perf_counter()
                if now_p >= pair_dl_end:
                    break
                rem_calls = max(1, total_x_calls - done_calls)
                call_slice = max(1.0, (pair_dl_end - now_p) / float(rem_calls))
                # Alternate Bagua-boundary splice and mid-season splice across diverse peak pairs
                cut_d = (
                    max(2, min(model.season_days - 2, (pa.bagua_day or (model.season_days // 3)) + 1))
                    if pair_idx % 2 == 0
                    else max(2, min(model.season_days - 2, model.season_days // 2))
                )
                _register_cand(
                    cross_topology_crossover(
                        model, pa, pb, budget, cut_day=cut_d, rng=rng, deadline=min(pair_dl_end, time.perf_counter() + call_slice)
                    )
                )
                done_calls += 1
                now_p2 = time.perf_counter()
                if now_p2 < pair_dl_end:
                    rem_calls2 = max(1, total_x_calls - done_calls)
                    call_slice2 = max(1.0, (pair_dl_end - now_p2) / float(rem_calls2))
                    _register_cand(
                        cross_topology_crossover(
                            model, pb, pa, budget, cut_day=cut_d, rng=rng, deadline=min(pair_dl_end, time.perf_counter() + call_slice2)
                        )
                    )
                done_calls += 1

        top_op_peaks = peaks[:3]
        total_op_calls = max(1, len(top_op_peaks) * 3)
        done_ops = 0
        for pk in top_op_peaks:
            now_o = time.perf_counter()
            if now_o >= xover_dl:
                break
            op_slice0 = max(1.0, (xover_dl - now_o) / float(max(1, total_op_calls - done_ops)))
            _register_cand(
                post_bagua_macro_resweep(
                    model, pk, budget, rng=rng, deadline=min(xover_dl, time.perf_counter() + op_slice0)
                )
            )
            done_ops += 1
            now_o1 = time.perf_counter()
            if now_o1 < xover_dl:
                op_slice1 = max(1.0, (xover_dl - now_o1) / float(max(1, total_op_calls - done_ops)))
                _register_cand(
                    territory_boundary_repartition(
                        model, pk, budget, rng=rng, deadline=min(xover_dl, time.perf_counter() + op_slice1)
                    )
                )
            done_ops += 1
            now_o2 = time.perf_counter()
            if now_o2 < xover_dl:
                op_slice2 = max(1.0, (xover_dl - now_o2) / float(max(1, total_op_calls - done_ops)))
                _register_cand(
                    corridor_block_destroy_repair(
                        model, pk, budget, rng=rng, deadline=min(xover_dl, time.perf_counter() + op_slice2)
                    )
                )
            done_ops += 1

        # Stage 2B: Unbiased Deep LNS Refinement seeded with top diverse peaks
        rem_lns = deadline - time.perf_counter()
        if rem_lns >= 0.4:
            seed_elites = select_diverse_peaks(model, list(all_candidates.values()), max_peaks=max(4, top_peaks), min_jaccard=min_jaccard)
            lns_budget = budget.with_overrides(total_seconds=rem_lns)
            refined = run_anytime_search(
                model,
                lns_budget,
                initial_routes=seed_elites,
                seed=seed + 7919,
                telemetry_out=lns_trace,
            )
            stage2_full_routes_evaluated += int(lns_trace.get("full_routes_evaluated", 0))
            for rc in refined:
                _register_cand(rc, count_eval=False)

    final_peaks = select_diverse_peaks(
        model, list(all_candidates.values()), max_peaks=max(1, top_peaks), min_jaccard=min_jaccard
    )
    champion = final_peaks[0]
    champ_name = f"S{scenario.season_id}_buy{scenario.purchase_exp}_{champion.pure_exp}_champion.txt"
    champ_text = "\n".join(champion.lines)
    champ_path = out_dir / champ_name
    champ_path.write_text(champ_text + "\n", encoding="utf-8")

    # Strict sealed RulesEngine double verification on champion
    champ_rep = double_verify_route_file(champ_path, scenario, verbose=False)

    # Export diverse peak routes & build 5-item loss audit table
    peaks_dir = out_dir / "peaks"
    peaks_dir.mkdir(parents=True, exist_ok=True)
    leaderboard_entries: list[dict[str, Any]] = []
    for p_idx, pk in enumerate(final_peaks):
        pk_text = "\n".join(pk.lines)
        pk_sha = hashlib.sha256(pk_text.encode("utf-8")).hexdigest()
        pk_meta = meta_by_sha.get(pk_sha, {})
        pk_file = peaks_dir / f"peak_{p_idx + 1}_S{scenario.season_id}_buy{scenario.purchase_exp}_{pk.pure_exp}.txt"
        pk_file.write_text(pk_text + "\n", encoding="utf-8")
        if p_idx > 0 and p_idx < 3:
            double_verify_route_file(pk_file, scenario, verbose=False)
        telem = build_route_telemetry(
            model,
            pk,
            admissible_ub=global_ub,
            budget=budget,
            milestones=agg_milestones if p_idx == 0 else None,
            source_prior=pk_meta.get("source_prior"),
            source_operator=pk_meta.get("source_operator") or pk.tag,
            extra={"file": pk_file.name},
        )
        leaderboard_entries.append(telem)

    elapsed_total = round(time.perf_counter() - t0, 2)
    stage2_kernel_evals = max(0, get_kernel_batch_eval_count() - k_eval_start)
    stage2_portfolio_unique = len(all_candidates)
    total_full_routes_eval = stage1_evals["stage1_full_routes_evaluated"] + stage2_full_routes_evaluated
    total_kernel_batch_evals = stage1_evals["stage1_kernel_batch_evals"] + stage2_kernel_evals
    total_portfolio_unique = max(stage2_portfolio_unique, stage1_evals["stage1_portfolio_unique_count"])

    champ_entry = {
        "file": champ_name,
        "action_sha256": hashlib.sha256(champ_text.encode("utf-8")).hexdigest(),
        "harvested_unique_routes": harvested_count,
        "peak_count": len(final_peaks),
        "gain_over_harvest": champion.pure_exp - initial_best.pure_exp,
        "elapsed_seconds": elapsed_total,
        "full_routes_evaluated": int(total_full_routes_eval),
        "kernel_batch_evals": int(total_kernel_batch_evals),
        "portfolio_unique_count": int(total_portfolio_unique),
        **champ_rep,
    }
    (out_dir / "champion.json").write_text(
        json.dumps({"route": champ_entry, **champ_entry}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    champ_telemetry = {
        **leaderboard_entries[0],
        "file": champ_name,
        "harvested_unique_routes": harvested_count,
        "input_files_scanned": len(route_files),
        "gain_over_harvest": champion.pure_exp - initial_best.pure_exp,
        "elapsed_seconds": elapsed_total,
        "verified": True,
        "full_routes_evaluated": int(total_full_routes_eval),
        "kernel_batch_evals": int(total_kernel_batch_evals),
        "portfolio_unique_count": int(total_portfolio_unique),
        "stage1_shards_reported": int(stage1_evals["stage1_shards_reported"]),
        "stage1_full_routes_evaluated": int(stage1_evals["stage1_full_routes_evaluated"]),
        "stage1_kernel_batch_evals": int(stage1_evals["stage1_kernel_batch_evals"]),
        "stage1_portfolio_unique_count": int(stage1_evals["stage1_portfolio_unique_count"]),
        "stage2_full_routes_evaluated": int(stage2_full_routes_evaluated),
        "stage2_kernel_batch_evals": int(stage2_kernel_evals),
        "stage2_portfolio_unique_count": int(stage2_portfolio_unique),
        "peaks": leaderboard_entries,
        "shard_milestones": shard_milestones[:50],
    }
    telem_path = telemetry_json_path or (out_dir / "telemetry.json")
    telem_path.parent.mkdir(parents=True, exist_ok=True)
    telem_path.write_text(json.dumps(champ_telemetry, ensure_ascii=False, indent=2), encoding="utf-8")

    md_text = render_leaderboard_markdown(
        f"S{scenario.season_id} (buy={scenario.purchase_exp}, start={model.start_tile}) Cloud Aggregate Report",
        leaderboard_entries,
        milestones=agg_milestones,
        notes=[
            f"Scanned **{len(route_files)}** route files -> **{harvested_count}** unique valid routes -> **{len(final_peaks)}** distinct topological peaks.",
            f"Exact evaluation telemetry: **full_routes_evaluated={total_full_routes_eval:,}** (Stage 1: {stage1_evals['stage1_full_routes_evaluated']:,} across {stage1_evals['stage1_shards_reported']} shards + Stage 2: {stage2_full_routes_evaluated:,}), **kernel_batch_evals={total_kernel_batch_evals:,}** (Stage 1: {stage1_evals['stage1_kernel_batch_evals']:,} + Stage 2: {stage2_kernel_evals:,}), **portfolio_unique_count={total_portfolio_unique:,}**.",
            f"Champion strictly verified via sealed `RulesEngine` (`allow_gaps=False`, `track_trial_buffs=True`): **PureEXP={champ_rep['pure_exp']:,}**, Food={champ_rep['food_left']}, OTM={champ_rep['total_otm_food']:,}, Gain vs best raw shard: **+{champion.pure_exp - initial_best.pure_exp}**.",
            f"Aggregate wall time: **{elapsed_total}s** | Champion file: `{champ_name}`.",
        ],
    )
    (out_dir / "leaderboard.md").write_text(md_text + "\n", encoding="utf-8")
    if summary_md_path is not None:
        summary_md_path.parent.mkdir(parents=True, exist_ok=True)
        summary_md_path.write_text(md_text + "\n", encoding="utf-8")

    return champ_telemetry


__all__ = ["aggregate_shard_routes", "select_diverse_peaks"]
