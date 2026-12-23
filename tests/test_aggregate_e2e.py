"""End-to-end tests for enhanced CLI, telemetry, stall control, `aggregate`, and workflows."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import yaml

from rules_engine import verify_universal_route
from solver.__main__ import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_priors_and_zero_seed_solve_with_telemetry_and_stall_exit(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "solver", "priors", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    prior_rows = json.loads(proc.stdout)
    assert len(prior_rows) >= 5
    assert any(row["is_control"] for row in prior_rows)

    out_dir = tmp_path / "shard0"
    telem_extra = tmp_path / "custom_telemetry.json"
    rc = cli_main([
        "solve",
        "--season", "26",
        "--purchase-exp", "0",
        "--budget", "smoke",
        "--seconds", "2.0",
        "--shard-index", "0",
        "--shard-count", "4",
        "--priors", "auto",
        "--seed-mode", "zero_seed",
        "--stall-switch-seconds", "0.6",
        "--stall-exit-seconds", "1.4",
        "--telemetry-json", str(telem_extra),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "champion.json").is_file()
    assert (out_dir / "telemetry.json").is_file()
    assert telem_extra.is_file()

    telem = json.loads(telem_extra.read_text(encoding="utf-8"))
    for key in (
        "pure_exp",
        "admissible_ub",
        "gap_to_ub",
        "food_left",
        "total_otm",
        "occupied_count",
        "bagua_day",
        "camp_food",
        "war_merit_bonus",
        "avg_exp_per_food",
        "milestones",
        "source_prior",
        "source_operator",
        "stop_reason",
        "full_routes_evaluated",
        "kernel_batch_evals",
        "portfolio_unique_count",
    ):
        assert key in telem, f"Missing telemetry key: {key}"
    assert telem["full_routes_evaluated"] >= 1
    assert telem["kernel_batch_evals"] >= 0
    assert telem["portfolio_unique_count"] >= 1
    assert telem["admissible_ub"] >= telem["pure_exp"] > 50000
    assert telem["gap_to_ub"] == telem["admissible_ub"] - telem["pure_exp"]
    assert telem["avg_exp_per_food"] > 0.0
    assert telem["milestones"]

    rpath = out_dir / telem["file"]
    rep = verify_universal_route(
        rpath,
        season_id=26,
        purchase_exp=0,
        verify_trial_loadout=True,
        allow_legacy_split_otm=False,
        verbose=False,
    )
    assert rep["pure_exp"] == telem["pure_exp"]
    assert rep["trial_loadout_verified"] is True


def test_multi_shard_solve_and_aggregate_pipeline_e2e(tmp_path):
    shards_root = tmp_path / "shards"
    for s_idx in range(2):
        rc = cli_main([
            "solve",
            "--season", "26",
            "--purchase-exp", "0",
            "--budget", "smoke",
            "--seconds", "1.8",
            "--shard-index", str(s_idx),
            "--shard-count", "2",
            "--seed", str(s_idx),
            "--seed-mode", "zero_seed",
            "--out-dir", str(shards_root / f"shard_{s_idx}"),
        ])
        assert rc == 0

    agg_out = tmp_path / "agg_final"
    summary_md = tmp_path / "step_summary.md"
    rc_agg = cli_main([
        "aggregate",
        "--inputs", str(shards_root),
        "--season", "26",
        "--purchase-exp", "0",
        "--budget", "smoke",
        "--seconds", "2.5",
        "--top-peaks", "4",
        "--out-dir", str(agg_out),
        "--summary-md", str(summary_md),
    ])
    assert rc_agg == 0
    assert (agg_out / "champion.json").is_file()
    assert (agg_out / "telemetry.json").is_file()
    assert (agg_out / "leaderboard.md").is_file()
    assert summary_md.is_file()

    telem = json.loads((agg_out / "telemetry.json").read_text(encoding="utf-8"))
    assert telem["verified"] is True
    assert telem["harvested_unique_routes"] >= 2
    assert telem["pure_exp"] >= 55000
    assert telem["gain_over_harvest"] >= 0
    assert telem["full_routes_evaluated"] >= 2
    assert telem["kernel_batch_evals"] >= 0
    assert telem["portfolio_unique_count"] >= 2
    assert telem["peaks"]

    md_text = summary_md.read_text(encoding="utf-8")
    assert "5-Item Loss Audit" in md_text
    assert "PureEXP" in md_text and "Admissible UB" in md_text and "EXP/Food" in md_text
    assert "full_routes_evaluated=" in md_text and "kernel_batch_evals=" in md_text

    champ_path = agg_out / telem["file"]
    rep = verify_universal_route(
        champ_path,
        season_id=26,
        purchase_exp=0,
        verify_trial_loadout=True,
        allow_legacy_split_otm=False,
        verbose=False,
    )
    assert rep["pure_exp"] == telem["pure_exp"]
    assert rep["food_left"] == telem["food_left"]
    assert rep["total_otm_food"] == telem["total_otm"]
    assert rep["trial_loadout_verified"] is True


def test_github_workflows_yaml_syntax_and_contract():
    wf_dir = ROOT / ".github" / "workflows"
    ci_doc = yaml.safe_load((wf_dir / "ci.yml").read_text(encoding="utf-8"))
    cloud_doc = yaml.safe_load((wf_dir / "cloud_search.yml").read_text(encoding="utf-8"))

    # CI workflow contract
    assert ci_doc["jobs"]["verify"]["runs-on"] == "ubuntu-latest"
    assert "NUMBA_CACHE_DIR" in ci_doc["env"]
    ci_steps = ci_doc["jobs"]["verify"]["steps"]
    assert any(str(s.get("uses", "")).startswith("actions/cache") for s in ci_steps)

    # Cloud search two-stage funnel contract
    on_block = cloud_doc.get("on") or cloud_doc.get(True)
    inputs = on_block["workflow_dispatch"]["inputs"]
    for req_in in ("season_id", "purchase_exp", "start_grid", "stage1_minutes", "stage2_minutes", "num_shards", "warm_start_route"):
        assert req_in in inputs, f"cloud_search.yml missing input `{req_in}`"
    assert inputs["warm_start_route"]["default"] == ""

    jobs = cloud_doc["jobs"]
    assert {"preflight", "explore", "aggregate"} <= set(jobs)
    assert jobs["explore"]["strategy"]["fail-fast"] is False
    assert jobs["explore"]["strategy"]["max-parallel"] == 20
    assert "always()" in str(jobs["aggregate"]["if"])
    agg_raw = (wf_dir / "cloud_search.yml").read_text(encoding="utf-8")
    assert "$GITHUB_STEP_SUMMARY" in agg_raw
    assert "python -B -m solver" in agg_raw
