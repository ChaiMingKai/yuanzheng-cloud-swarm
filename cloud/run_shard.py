"""Execute one GitHub Actions matrix shard (1..4 parallel sub-tasks) and strictly verify all routes."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine.season_adapter import verify_universal_route
from solver.verify import verify_solver_route


def build_cmd(task: dict[str, Any], out_dir: Path) -> list[str]:
    kind = task["kind"]
    if kind == "s26_zerg":
        cmd = [
            sys.executable, "-B", "-u", str(ROOT / "cloud" / "zerg_sweep.py"),
            "--input", str(ROOT / task["input"]),
            "--out-dir", str(out_dir),
            "--tag", str(task["tag"]),
            "--seed", str(task.get("seed", 101)),
            "--preset", str(task.get("preset", "deep")),
        ]
        for key, flag in [
            ("rounds", "--rounds"),
            ("finish_s", "--finish-s"),
            ("finish_attempts", "--finish-attempts"),
            ("exchange_s", "--exchange-s"),
            ("circuit_s", "--circuit-s"),
            ("floating_s", "--floating-s"),
            ("roundtrip_s", "--roundtrip-s"),
            ("terminal_s", "--terminal-s"),
            ("calendar_s", "--calendar-s"),
            ("calendar_trials", "--calendar-trials"),
            ("residue_s", "--residue-s"),
        ]:
            if task.get(key) is not None:
                cmd.extend([flag, str(task[key])])
        return cmd

    if kind == "s26_polish":
        cmd = [
            sys.executable, "-B", "-u", str(ROOT / "cloud" / "unshackled_polish.py"),
            "--route", str(ROOT / task["input"]),
            "--out-dir", str(out_dir),
            "--tag", str(task["tag"]),
            "--seed", str(task.get("seed", 202)),
            "--rounds", str(task.get("rounds", 2)),
        ]
        for key, flag in [
            ("circuit_s", "--circuit-s"),
            ("exchange_vrp_s", "--exchange-vrp-s"),
            ("floating_s", "--floating-s"),
            ("roundtrip_s", "--roundtrip-s"),
            ("terminal_s", "--terminal-s"),
            ("cleaner_s", "--cleaner-s"),
            ("calendar_s", "--calendar-s"),
            ("calendar_trials", "--calendar-trials"),
            ("residue_s", "--residue-s"),
        ]:
            if task.get(key) is not None:
                cmd.extend([flag, str(task[key])])
        return cmd

    if kind == "s25_sweep":
        cmd = [
            sys.executable, "-B", "-u", str(ROOT / "cloud" / "s25_sweep.py"),
            "--mode", str(task.get("mode", "prefix_sweep")),
            "--season", str(task.get("season", 25)),
            "--purchase-exp", str(task.get("purchase_exp", 0)),
            "--start-grid", str(task.get("start_grid", 5442)),
            "--starting-food", str(task.get("starting_food", 6800)),
            "--playable-days", str(task.get("playable_days", 97)),
            "--out-dir", str(out_dir),
            "--tag", str(task["tag"]),
            "--seed", str(task.get("seed", 101)),
        ]
        if task.get("input"):
            cmd.extend(["--input", str(ROOT / task["input"])])
        for key, flag in [
            ("engine", "--engine"),
            ("style", "--style"),
            ("iterations", "--iterations"),
            ("polish_s", "--polish-s"),
            ("circuit_s", "--circuit-s"),
            ("artillery_s", "--artillery-s"),
            ("time_budget", "--time-budget"),
            ("toll", "--toll"),
            ("truncate_day", "--truncate-day"),
        ]:
            if task.get(key) is not None:
                cmd.extend([flag, str(task[key])])
        return cmd

    raise ValueError(f"Unsupported task kind: {kind}")


def run_single_task(task: dict[str, Any], shard_out: Path, cp_workers: int) -> dict[str, Any]:
    tag = str(task["tag"])
    task_out = shard_out / tag
    task_out.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(task, task_out)
    env = os.environ.copy()
    env["SOLVER_CP_WORKERS"] = str(cp_workers)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"

    log_path = task_out / f"{tag}.log"
    t0 = time.perf_counter()
    print(f"[shard] START {tag} (cp_workers={cp_workers}): {' '.join(cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[shard] DONE  {tag} rc={proc.returncode} ({elapsed}s)", flush=True)

    # Strictly verify all generated full route .txt files inside task_out
    season_id = 26 if task["kind"].startswith("s26") else int(task.get("season", 25))
    purchase_exp = 0 if season_id == 26 else int(task.get("purchase_exp", 0))
    starting_food = int(task.get("starting_food", 6800))
    playable_days = 90 if season_id == 26 else int(task.get("playable_days", 97))
    start_grid = 4730 if season_id == 26 else int(task.get("start_grid", 5442))

    verified_routes = []
    for txt in sorted(task_out.rglob("*.txt")):
        if "openings" in txt.parts:
            continue
        try:
            uv = verify_universal_route(
                txt,
                season_id=season_id,
                purchase_exp=purchase_exp,
                start_grid_override=start_grid,
                verify_trial_loadout=True,
                verbose=False,
            )
            sv = verify_solver_route(
                txt,
                season_id=season_id,
                purchase_exp=purchase_exp,
                starting_food=starting_food,
                playable_days=playable_days,
                start_grid_override=start_grid,
                verbose=False,
            )
            if uv["pure_exp"] == sv["pure_exp"] and uv["food_left"] == sv["food_left"]:
                verified_routes.append({
                    "season": season_id,
                    "purchase_exp": purchase_exp,
                    "pure_exp": int(uv["pure_exp"]),
                    "food_left": int(uv["food_left"]),
                    "otm_food": int(uv.get("total_otm_food", 0)),
                    "file": str(txt.relative_to(shard_out)).replace("\\", "/"),
                    "tag": tag,
                })
            else:
                print(f"[shard] WARN verify mismatch on {txt.name}: uv={uv['pure_exp']} sv={sv['pure_exp']}", flush=True)
        except Exception as exc:
            print(f"[shard] SKIP unverified {txt.name}: {type(exc).__name__}: {exc}", flush=True)

    verified_routes.sort(key=lambda r: (r["pure_exp"], -r["food_left"]), reverse=True)
    # Keep only the top 3 verified routes per sub-task to keep artifacts tiny & clean
    keep_rel = {r["file"] for r in verified_routes[:3]}
    for txt in list(task_out.rglob("*.txt")):
        rel = str(txt.relative_to(shard_out)).replace("\\", "/")
        if rel not in keep_rel and "openings" not in txt.parts:
            try:
                txt.unlink()
            except OSError:
                pass

    return {
        "tag": tag,
        "kind": task["kind"],
        "season": season_id,
        "purchase_exp": purchase_exp,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "best": verified_routes[0] if verified_routes else None,
        "top_routes": verified_routes[:3],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--job-json", type=str, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    job = json.loads(args.job_json)
    name = str(job["name"])
    cp_workers = int(job.get("cp_workers", 1))
    sub_parallel = max(1, int(job.get("sub_parallel", 1)))
    tasks = list(job["tasks"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = []
    if sub_parallel == 1 or len(tasks) == 1:
        for t in tasks:
            results.append(run_single_task(t, args.out_dir, cp_workers))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=sub_parallel) as ex:
            futs = [ex.submit(run_single_task, t, args.out_dir, cp_workers) for t in tasks]
            for f in concurrent.futures.as_completed(futs):
                results.append(f.result())

    summary = {
        "shard": name,
        "season": job.get("season"),
        "cp_workers": cp_workers,
        "sub_parallel": sub_parallel,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "tasks": results,
    }
    (args.out_dir / "shard_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Emit GitHub Actions step summary if available
    lines = [f"### Shard `{name}` ({summary['elapsed_s']}s, `cp_workers={cp_workers}`, `sub_parallel={sub_parallel}`)\n"]
    lines.append("| Task | Season | Mode | Verified Best EXP | Food Left | Time | RC |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for r in sorted(results, key=lambda x: (x["best"]["pure_exp"] if x["best"] else -1), reverse=True):
        b = r["best"]
        mode = "Lv190" if r["purchase_exp"] >= 19000 else "Lv1"
        exp_s = f"**{b['pure_exp']:,}**" if b else "—"
        food_s = str(b["food_left"]) if b else "—"
        lines.append(f"| `{r['tag']}` | S{r['season']} | {mode} | {exp_s} | {food_s} | {r['elapsed_s']}s | {r['returncode']} |")
    md = "\n".join(lines) + "\n"
    print(md, flush=True)
    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as f:
            f.write(md)

    failed = [r for r in results if r["returncode"] != 0]
    return 1 if len(failed) == len(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
