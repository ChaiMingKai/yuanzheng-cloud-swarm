"""Aggregate v5 cloud shard outputs via `python -m solver merge` + `double_verify_route_file`."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    supported_flags = _supported_merge_flags()
    grouped: dict[tuple[str, int, int], dict] = {}

    for meta_path in sorted(args.shards_dir.rglob("shard_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (str(meta["group"]), int(meta["season"]), int(meta["purchase_exp"]))
        slot = grouped.setdefault(key, {
            "total_shards": 0,
            "verified_dirs": [],
            "failed_shards": [],
            "start_grid": meta.get("start_grid"),
            "starting_food": meta.get("starting_food"),
            "playable_days": meta.get("playable_days"),
        })
        slot["total_shards"] += 1
        sdir = meta_path.parent
        if (sdir / "champion.json").is_file() and any(sdir.glob("*.txt")):
            slot["verified_dirs"].append(sdir)
        else:
            slot["failed_shards"].append(str(meta.get("name", sdir.name)))

    total_shards = sum(v["total_shards"] for v in grouped.values())
    md_lines = [f"# v5 Zero-Seed Cloud Leaderboard ({total_shards} shards)\n"]
    leaderboard: dict[str, dict] = {}

    for (group, season, purchase_exp), slot in sorted(grouped.items(), reverse=True):
        dirs = sorted(slot["verified_dirs"])
        grp_out = args.out_dir / group
        grp_out.mkdir(parents=True, exist_ok=True)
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
        if "--playable-days" in supported_flags and slot.get("playable_days") is not None:
            cmd.extend(["--playable-days", str(int(slot["playable_days"]))])

        print(f"[aggregate] Running: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, check=False)
        champ_path = grp_out / "champion.json"
        if proc.returncode == 0 and champ_path.is_file():
            champ = json.loads(champ_path.read_text(encoding="utf-8"))
            champ_file = champ.get("file", "")
            champ_txt = grp_out / champ_file
            scen = ScenarioSpec(
                season_id=season,
                purchase_exp=purchase_exp,
                playable_days=slot.get("playable_days"),
                start_grid_override=slot.get("start_grid"),
                starting_food=slot.get("starting_food"),
            )
            dv = double_verify_route_file(champ_txt, scen, verbose=False)
            assert dv["pure_exp"] == champ["pure_exp"]
            assert dv["food_left"] == champ["food_left"]
            assert dv["trial_loadout_verified"] is True

            leaderboard[group] = {
                "group": group,
                "completed_shards": len(dirs),
                "total_shards": slot["total_shards"],
                "champion_path": f"{group}/{champ_file}" if champ_file else group,
                "double_verified": True,
                **champ,
            }
            md_lines.append(
                f"## {group} (S{season}, purchase_exp={purchase_exp}, {len(dirs)}/{slot['total_shards']} shards)\n"
                f"- **Verified Pure EXP**: `{dv['pure_exp']}`\n"
                f"- **Food Left**: `{dv['food_left']}` | **OTM Food**: `{dv['total_otm_food']}`\n"
                f"- **Occupied**: `{dv['occupied_count']}` | **Bagua Day**: `{dv['bagua_day']}` | **Trial Loadout Verified**: `{dv['trial_loadout_verified']}`\n"
                f"- **Champion Route**: `{group}/{champ_file}`\n"
            )
        else:
            md_lines.append(f"## {group}\n- _Merge failed (rc={proc.returncode})._\n")

    md = "\n".join(md_lines)
    (args.out_dir / "LEADERBOARD.md").write_text(md, encoding="utf-8")
    (args.out_dir / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    print(md, flush=True)

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as f:
            f.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
