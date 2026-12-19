"""Aggregate 20-shard cloud outputs via `python -m solver merge` + `double_verify_route_file`."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.model import ScenarioSpec
from solver.verify import double_verify_route_file


def _supported_merge_flags() -> set[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "solver", "merge", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    flags = set()
    for flag in ("--start-grid", "--starting-food", "--playable-days"):
        if flag in help_text:
            flags.add(flag)
    return flags


def _norm_sha256(path: Path) -> str:
    text = "\n".join(path.read_text(encoding="utf-8-sig").splitlines())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--wave-id", default="wave")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    supported_flags = _supported_merge_flags()
    grouped: dict[tuple[str, int, int], dict] = {}

    for meta_path in sorted(args.shards_dir.rglob("shard_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (str(meta["group"]), int(meta["season"]), int(meta["purchase_exp"]))
        slot = grouped.setdefault(key, {
            "total_shards": 0,
            "shard_entries": [],
            "verified_dirs": [],
            "failed_shards": [],
            "start_grid": meta.get("start_grid"),
            "starting_food": meta.get("starting_food"),
            "playable_days": meta.get("playable_days"),
        })
        slot["total_shards"] += 1
        sdir = meta_path.parent
        txts = sorted(p for p in sdir.rglob("*.txt") if p.name != "requirements.txt")
        slot["shard_entries"].append((meta, sdir, txts))
        if txts:
            slot["verified_dirs"].append(sdir)
        else:
            slot["failed_shards"].append(str(meta.get("name", sdir.name)))

    total_shards = sum(v["total_shards"] for v in grouped.values())
    md_lines = [f"# Cloud Swarm Scoreboard ({args.wave_id} — {total_shards} shards)\n"]
    leaderboard: dict[str, dict] = {}
    scoreboard: dict[str, list[dict]] = {}

    for (group, season, purchase_exp), slot in sorted(grouped.items(), reverse=True):
        dirs = sorted(slot["verified_dirs"])
        grp_out = args.out_dir / group
        elites_out = grp_out / "elites"
        grp_out.mkdir(parents=True, exist_ok=True)
        elites_out.mkdir(parents=True, exist_ok=True)

        scen = ScenarioSpec(
            season_id=season,
            purchase_exp=purchase_exp,
            playable_days=slot.get("playable_days"),
            start_grid_override=slot.get("start_grid"),
            starting_food=slot.get("starting_food"),
        )

        shard_rows: list[dict] = []
        all_verified_txts: list[tuple[tuple[int, int, int], str, Path, dict, dict]] = []

        for meta, sdir, txts in slot["shard_entries"]:
            best_for_shard = None
            for tp in txts:
                try:
                    dv = double_verify_route_file(tp, scen, verbose=False)
                except Exception as exc:
                    print(f"[aggregate] WARNING: {tp} failed verification: {exc}", flush=True)
                    continue
                rk = (int(dv["pure_exp"]), int(dv["food_left"]), -int(dv["total_otm_food"]))
                sha = _norm_sha256(tp)
                all_verified_txts.append((rk, sha, tp, dv, meta))
                if best_for_shard is None or rk > best_for_shard[0]:
                    best_for_shard = (rk, sha, tp, dv)

            if best_for_shard is not None:
                rk, sha, tp, dv = best_for_shard
                shard_rows.append({
                    "shard_name": meta.get("name", sdir.name),
                    "shard": meta.get("shard", ""),
                    "profile": meta.get("profile", ""),
                    "seed": meta.get("seed", 0),
                    "scale": meta.get("scale"),
                    "status": "ok",
                    "pure_exp": dv["pure_exp"],
                    "food_left": dv["food_left"],
                    "total_otm_food": dv["total_otm_food"],
                    "occupied_count": dv["occupied_count"],
                    "bagua_day": dv["bagua_day"],
                    "war_merit_bonus": dv["war_merit_bonus"],
                    "camp_food": dv["camp_food"],
                    "action_sha256": sha[:12],
                    "file": tp.name,
                })
            else:
                shard_rows.append({
                    "shard_name": meta.get("name", sdir.name),
                    "shard": meta.get("shard", ""),
                    "profile": meta.get("profile", ""),
                    "seed": meta.get("seed", 0),
                    "scale": meta.get("scale"),
                    "status": "failed",
                    "pure_exp": 0,
                    "food_left": 0,
                    "total_otm_food": 0,
                })

        shard_rows.sort(key=lambda r: (r["pure_exp"], r["food_left"], -r["total_otm_food"]), reverse=True)
        scoreboard[group] = shard_rows

        # Save up to 10 deduplicated verified elite routes per group
        all_verified_txts.sort(key=lambda x: x[0], reverse=True)
        seen_sha: set[str] = set()
        elite_saved = 0
        for rk, sha, tp, dv, meta in all_verified_txts:
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            elite_saved += 1
            ename = (
                f"{group}_rank{elite_saved:02d}_{dv['pure_exp']}_f{dv['food_left']}"
                f"_otm{dv['total_otm_food']}_{meta.get('name', 'shard')}.txt"
            )
            shutil.copyfile(tp, elites_out / ename)
            if elite_saved >= 10:
                break

        if not dirs:
            md_lines.append(
                f"## {group} (S{season}, purchase_exp={purchase_exp}, 0/{slot['total_shards']} completed)\n"
                f"- _No verified shard routes produced (failed: {slot['failed_shards']})._\n"
            )
            continue

        cmd = [
            sys.executable, "-B", "-u", "-m", "solver", "merge",
            "--inputs", *[str(d) for d in dirs],
            "--season", str(season),
            "--purchase-exp", str(purchase_exp),
            "--out-dir", str(grp_out),
        ]
        if "--start-grid" in supported_flags and slot.get("start_grid") is not None:
            cmd.extend(["--start-grid", str(int(slot["start_grid"]))])
        if "--starting-food" in supported_flags and slot.get("starting_food") is not None:
            cmd.extend(["--starting-food", str(int(slot["starting_food"]))])
        if "--playable-days" in supported_flags and slot.get("playable-days") is not None:
            cmd.extend(["--playable-days", str(int(slot["playable_days"]))])

        print(f"[aggregate] Running: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, check=False)
        champ_path = grp_out / "champion.json"
        if proc.returncode == 0 and champ_path.is_file():
            champ = json.loads(champ_path.read_text(encoding="utf-8"))
            champ_file = champ.get("file", "")
            champ_txt = grp_out / champ_file
            dv = double_verify_route_file(champ_txt, scen, verbose=False)
            assert dv["pure_exp"] == champ["pure_exp"]
            assert dv["food_left"] == champ["food_left"]
            assert dv["trial_loadout_verified"] is True

            leaderboard[group] = {
                "group": group,
                "wave_id": args.wave_id,
                "completed_shards": len(dirs),
                "total_shards": slot["total_shards"],
                "distinct_elites_saved": elite_saved,
                "champion_path": f"{group}/{champ_file}" if champ_file else group,
                "double_verified": True,
                **champ,
            }
            md_lines.append(
                f"## {group} (S{season}, purchase_exp={purchase_exp}, {len(dirs)}/{slot['total_shards']} shards, {elite_saved} distinct elites)\n"
                f"- **Verified Pure EXP**: `{dv['pure_exp']}`\n"
                f"- **Food Left**: `{dv['food_left']}` | **OTM Food**: `{dv['total_otm_food']}`\n"
                f"- **Occupied**: `{dv['occupied_count']}` | **Bagua Day**: `{dv['bagua_day']}` | **WM Bonus**: `{dv['war_merit_bonus']}` | **Camp Food**: `{dv['camp_food']}`\n"
                f"- **Champion Route**: `{group}/{champ_file}`\n\n"
                f"| Shard | Profile | Pure EXP | Food | OTM | Occ | Bagua | WM | SHA |\n"
                f"|---|---|---:|---:|---:|---:|---:|---:|---|\n"
            )
            for r in shard_rows:
                if r["status"] == "ok":
                    md_lines.append(
                        f"| `{r['shard']}` | `{r['profile']}` | **{r['pure_exp']}** | {r['food_left']} | "
                        f"{r['total_otm_food']} | {r['occupied_count']} | D{r['bagua_day']} | {r['war_merit_bonus']} | `{r['action_sha256']}` |"
                    )
                else:
                    md_lines.append(f"| `{r['shard']}` | `{r['profile']}` | FAILED | - | - | - | - | - | - |")
            md_lines.append("")
        else:
            md_lines.append(f"## {group}\n- _Merge failed (rc={proc.returncode})._\n")

    md = "\n".join(md_lines)
    (args.out_dir / "LEADERBOARD.md").write_text(md, encoding="utf-8")
    (args.out_dir / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    (args.out_dir / "scoreboard.json").write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
    print(md, flush=True)

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as f:
            f.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
