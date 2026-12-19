"""Aggregate all shard summaries and collect top verified routes into a unified leaderboard."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    top_dir = args.out_dir / "top_routes"
    top_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[dict]] = defaultdict(list)
    shard_count = 0
    for sj in sorted(args.shards_dir.rglob("shard_summary.json")):
        shard_count += 1
        data = json.loads(sj.read_text(encoding="utf-8"))
        shard_root = sj.parent
        for t in data.get("tasks", []):
            for r in t.get("top_routes", []):
                key = f"S{r['season']}_{'Lv190' if r['purchase_exp'] >= 19000 else 'Lv1'}"
                entry = dict(r)
                entry["shard"] = data.get("shard")
                entry["abs_src"] = str(shard_root / r["file"])
                buckets[key].append(entry)

    md_lines = [f"# Mega Swarm Cloud Leaderboard ({shard_count} shards)\n"]
    leaderboard: dict[str, list[dict]] = {}

    for key in sorted(buckets.keys(), reverse=True):
        rows = sorted(buckets[key], key=lambda r: (r["pure_exp"], -r["food_left"]), reverse=True)
        # Deduplicate by (pure_exp, food_left, tag)
        seen = set()
        uniq = []
        for r in rows:
            sig = (r["pure_exp"], r["food_left"], r["tag"])
            if sig in seen:
                continue
            seen.add(sig)
            uniq.append(r)

        leaderboard[key] = [{k: v for k, v in r.items() if k != "abs_src"} for r in uniq[:15]]
        md_lines.append(f"## {key}\n")
        md_lines.append("| Rank | Verified EXP | Food Left | Shard | Tag | File |")
        md_lines.append("|---:|---:|---:|---|---|---|")
        for idx, r in enumerate(uniq[:10], 1):
            src = Path(r["abs_src"])
            out_name = f"{key}_rank{idx}_{r['pure_exp']}_{r['food_left']}f_{r['tag']}.txt"
            if idx <= 5 and src.exists():
                shutil.copy2(src, top_dir / out_name)
            md_lines.append(
                f"| #{idx} | **{r['pure_exp']:,}** | {r['food_left']} | `{r['shard']}` | `{r['tag']}` | `{out_name if idx <= 5 else r['file']}` |"
            )
        md_lines.append("")

    if not buckets:
        md_lines.append("_No verified routes produced in this run._\n")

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
