#!/usr/bin/env python3
"""Zero-dependency multi-core Colab / local cloud-search launcher with Google Drive sync.

Reuses the exact same `python -B -m solver` CLI used locally and in GitHub Actions:
1. Launches `--shards` orthogonal Stage-1 workers in parallel (defaulting to CPU cores).
2. Periodically syncs newly improved verified routes + telemetry JSON to `--drive-sync-dir`
   so Colab session disconnects never lose best-so-far progress.
3. Runs `python -B -m solver aggregate` across all shards and syncs the final verified
   champion package + Markdown leaderboard to Drive.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _best_in_dir(root: Path) -> tuple[int, Path | None, Path | None]:
    best_exp = -1
    best_json: Path | None = None
    best_txt: Path | None = None
    for pat in ("champion.json", "live_best.json"):
        for jp in root.rglob(pat):
            try:
                doc = json.loads(jp.read_text(encoding="utf-8"))
                exp = int(doc.get("pure_exp", -1))
                rfile = jp.parent / str(doc.get("file", ""))
                if exp > best_exp and rfile.is_file():
                    best_exp = exp
                    best_json = jp
                    best_txt = rfile
            except (OSError, ValueError):
                continue
    return best_exp, best_txt, best_json


def _sync_snapshot(work_dir: Path, sync_dir: Path, last_exp: int) -> int:
    best_exp, best_txt, best_json = _best_in_dir(work_dir)
    if best_exp > last_exp and best_txt is not None and best_json is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_txt, sync_dir / best_txt.name)
        shutil.copy2(best_json, sync_dir / "best_so_far_champion.json")
        telem = best_json.parent / "telemetry.json"
        if telem.is_file():
            shutil.copy2(telem, sync_dir / "best_so_far_telemetry.json")
        print(f"[SYNC] Saved new best PureEXP={best_exp} -> {sync_dir / best_txt.name}", flush=True)
        return best_exp
    return last_exp


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-core Colab / Local Parallel Solver Runner")
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--purchase-exp", type=int, default=0)
    p.add_argument("--start-grid", type=int, default=None)
    p.add_argument("--starting-food", type=int, default=None)
    p.add_argument("--playable-days", type=int, default=None)
    p.add_argument("--shards", type=int, default=max(2, min(8, (os.cpu_count() or 2) // 2 or 2)))
    p.add_argument("--stage1-minutes", type=float, default=15.0)
    p.add_argument("--stage2-minutes", type=float, default=10.0)
    p.add_argument("--stall-switch-seconds", type=float, default=120.0)
    p.add_argument("--stall-exit-seconds", type=float, default=300.0)
    p.add_argument("--budget", choices=("smoke", "ci", "standard", "cloud"), default="standard")
    p.add_argument("--seed-route", type=str, default=None, help="Optional warm-start route; omit for pure D0 zero-seed")
    p.add_argument("--work-dir", type=Path, default=Path("solver_outputs/colab_run"))
    p.add_argument("--drive-sync-dir", type=Path, default=None, help="Optional Google Drive sync target directory")
    p.add_argument("--sync-interval-seconds", type=float, default=60.0)
    ns = p.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    work_dir = ns.work_dir.resolve()
    shards_dir = work_dir / "shards"
    final_dir = work_dir / "final_champion"
    shards_dir.mkdir(parents=True, exist_ok=True)

    scen_args = ["--season", str(ns.season), "--purchase-exp", str(ns.purchase_exp)]
    if ns.start_grid is not None:
        scen_args += ["--start-grid", str(ns.start_grid)]
    if ns.starting_food is not None:
        scen_args += ["--starting-food", str(ns.starting_food)]
    if ns.playable_days is not None:
        scen_args += ["--playable-days", str(ns.playable_days)]

    s1_sec = max(5.0, ns.stage1_minutes * 60.0)
    s2_sec = max(5.0, ns.stage2_minutes * 60.0)
    per_proc_threads = max(1, (os.cpu_count() or 2) // max(1, ns.shards))

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SOLVER_KERNEL_THREADS"] = str(per_proc_threads)
    env["SOLVER_CP_WORKERS"] = "1"
    env.setdefault("NUMBA_CACHE_DIR", str(repo_root / ".numba_cache"))

    procs: list[tuple[int, subprocess.Popen]] = []
    print(f"[STAGE 1] Launching {ns.shards} orthogonal shards ({s1_sec:.0f}s each)...", flush=True)
    for idx in range(ns.shards):
        out_i = shards_dir / f"shard_{idx}"
        cmd = [
            sys.executable, "-B", "-m", "solver", "solve",
            *scen_args,
            "--budget", ns.budget,
            "--shard-index", str(idx),
            "--shard-count", str(ns.shards),
            "--priors", "auto",
            "--seed", str(idx),
            "--seconds", f"{s1_sec:.1f}",
            "--stall-switch-seconds", f"{ns.stall_switch_seconds:.1f}",
            "--stall-exit-seconds", f"{ns.stall_exit_seconds:.1f}",
            "--out-dir", str(out_i),
        ]
        if ns.seed_route:
            cmd += ["--seed-mode", "warm_start", "--seed-route", ns.seed_route]
        else:
            cmd += ["--seed-mode", "zero_seed"]
        procs.append((idx, subprocess.Popen(cmd, cwd=repo_root, env=env)))

    last_synced_exp = -1
    last_sync_ts = time.monotonic()
    while any(proc.poll() is None for _, proc in procs):
        time.sleep(2.0)
        if ns.drive_sync_dir is not None and (time.monotonic() - last_sync_ts) >= ns.sync_interval_seconds:
            last_synced_exp = _sync_snapshot(shards_dir, ns.drive_sync_dir, last_synced_exp)
            last_sync_ts = time.monotonic()

    failed = [(idx, proc.returncode) for idx, proc in procs if proc.returncode != 0]
    if failed:
        print(f"[WARN] Some shards exited non-zero: {failed} (continuing to Stage 2 aggregate)", flush=True)
    if ns.drive_sync_dir is not None:
        last_synced_exp = _sync_snapshot(shards_dir, ns.drive_sync_dir, last_synced_exp)

    print(f"[STAGE 2] Aggregating shards ({s2_sec:.0f}s crossover + unbiased LNS + strict verify)...", flush=True)
    agg_env = env.copy()
    agg_env["SOLVER_KERNEL_THREADS"] = str(max(1, os.cpu_count() or 2))
    agg_cmd = [
        sys.executable, "-B", "-m", "solver", "aggregate",
        "--inputs", str(shards_dir),
        *scen_args,
        "--budget", ns.budget,
        "--seconds", f"{s2_sec:.1f}",
        "--out-dir", str(final_dir),
        "--summary-md", str(final_dir / "leaderboard.md"),
    ]
    rc = subprocess.call(agg_cmd, cwd=repo_root, env=agg_env)
    if rc != 0:
        return rc

    if ns.drive_sync_dir is not None:
        dst_final = ns.drive_sync_dir / "final_champion"
        shutil.copytree(final_dir, dst_final, dirs_exist_ok=True)
        print(f"[SYNC] Synced final verified champion bundle -> {dst_final}", flush=True)

    lb = final_dir / "leaderboard.md"
    if lb.is_file():
        print("\n" + lb.read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
