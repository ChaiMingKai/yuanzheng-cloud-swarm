"""Generate GitHub Actions strategy.matrix JSON for v5 zero-seed cloud sweeps."""
from __future__ import annotations

import argparse
import json
from typing import Any


SCENARIOS: dict[str, dict[str, Any]] = {
    "S23_Lv1": {"season": 23, "purchase_exp": 0},
    "S23_Lv190": {"season": 23, "purchase_exp": 19000},
    "S24_Lv1": {"season": 24, "purchase_exp": 0},
    "S24_Lv190": {"season": 24, "purchase_exp": 19000},
    "S25_Lv1": {
        "season": 25,
        "purchase_exp": 0,
        "start_grid": 5442,
        "starting_food": 6800,
        "playable_days": 97,
    },
    "S25_Lv190": {
        "season": 25,
        "purchase_exp": 19000,
        "start_grid": 5442,
        "starting_food": 6800,
        "playable_days": 97,
    },
    "S26_Lv1": {
        "season": 26,
        "purchase_exp": 0,
        "start_grid": 4730,
        "starting_food": 6800,
        "playable_days": 90,
    },
    "S26_Lv190": {
        "season": 26,
        "purchase_exp": 19000,
        "start_grid": 4730,
        "starting_food": 6800,
        "playable_days": 90,
    },
}


def _build_cli_args(
    spec: dict[str, Any],
    *,
    budget: str,
    shard: str,
    seed: int,
    scale: float | None,
    seconds: float | None,
) -> str:
    parts = [
        "--season", str(int(spec["season"])),
        "--purchase-exp", str(int(spec.get("purchase_exp", 0))),
        "--budget", budget,
        "--shard", shard,
        "--seed", str(int(seed)),
    ]
    if scale is not None:
        parts.extend(["--scale", str(scale)])
    if seconds is not None:
        parts.extend(["--seconds", str(int(seconds) if float(seconds).is_integer() else seconds)])
    if spec.get("playable_days") is not None:
        parts.extend(["--playable-days", str(int(spec["playable_days"]))])
    if spec.get("start_grid") is not None:
        parts.extend(["--start-grid", str(int(spec["start_grid"]))])
    if spec.get("starting_food") is not None:
        parts.extend(["--starting-food", str(int(spec["starting_food"]))])
    return " ".join(parts)


def _expand_group(
    group: str,
    count: int,
    *,
    budget: str,
    cp_workers: int,
    scale: float | None,
    seconds: float | None,
    seed_offset: int,
) -> list[dict[str, Any]]:
    spec = SCENARIOS[group]
    items: list[dict[str, Any]] = []
    for idx in range(count):
        shard = f"{idx}/{count}"
        seed = seed_offset + idx * 101
        items.append({
            "name": f"{group.lower()}_s{idx:02d}_of_{count:02d}",
            "group": group,
            "season": int(spec["season"]),
            "purchase_exp": int(spec.get("purchase_exp", 0)),
            "start_grid": spec.get("start_grid"),
            "starting_food": spec.get("starting_food"),
            "playable_days": spec.get("playable_days"),
            "shard": shard,
            "seed": seed,
            "budget": budget,
            "cp_workers": cp_workers,
            "cli_args": _build_cli_args(
                spec,
                budget=budget,
                shard=shard,
                seed=seed,
                scale=scale,
                seconds=seconds,
            ),
        })
    return items


def build_preset(
    preset: str,
    *,
    budget: str,
    cp_workers: int,
    scale: float | None,
    seconds: float | None,
    seed_base: int,
    custom_matrix: str,
) -> list[dict[str, Any]]:
    if preset == "smoke_test":
        eff_budget = "smoke" if budget == "cloud" else budget
        return (
            _expand_group("S26_Lv1", 1, budget=eff_budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base)
            + _expand_group("S25_Lv190", 1, budget=eff_budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base + 1000)
        )
    if preset == "wave1_blitz_20":
        eff_seconds = 420.0 if seconds is None else seconds
        plan = [
            ("S26_Lv1", 7),
            ("S25_Lv1", 7),
            ("S25_Lv190", 6),
        ]
        items: list[dict[str, Any]] = []
        for g_idx, (grp, cnt) in enumerate(plan):
            items.extend(
                _expand_group(
                    grp,
                    cnt,
                    budget=budget,
                    cp_workers=cp_workers,
                    scale=scale,
                    seconds=eff_seconds,
                    seed_offset=seed_base + g_idx * 1000,
                )
            )
        return items
    if preset == "s26_lv1_20":
        return _expand_group("S26_Lv1", 20, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base)
    if preset == "s25_lv1_20":
        return _expand_group("S25_Lv1", 20, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base)
    if preset == "s25_lv190_20":
        return _expand_group("S25_Lv190", 20, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base)
    if preset == "s24_20":
        return (
            _expand_group("S24_Lv1", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base)
            + _expand_group("S24_Lv190", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base + 1000)
        )
    if preset == "s23_20":
        return (
            _expand_group("S23_Lv1", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base)
            + _expand_group("S23_Lv190", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base + 1000)
        )
    if preset == "all_seasons_20":
        plan = [
            ("S26_Lv1", 4),
            ("S25_Lv1", 4),
            ("S25_Lv190", 4),
            ("S24_Lv1", 2),
            ("S24_Lv190", 2),
            ("S23_Lv1", 2),
            ("S23_Lv190", 2),
        ]
        items = []
        for g_idx, (grp, cnt) in enumerate(plan):
            items.extend(
                _expand_group(
                    grp,
                    cnt,
                    budget=budget,
                    cp_workers=cp_workers,
                    scale=scale,
                    seconds=seconds,
                    seed_offset=seed_base + g_idx * 1000,
                )
            )
        return items
    if preset == "custom_json":
        if not custom_matrix.strip():
            raise ValueError("--custom-matrix is required when --preset custom_json")
        raw = json.loads(custom_matrix)
        if not isinstance(raw, list) or not raw:
            raise ValueError("custom_matrix must be a non-empty JSON array")
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw):
            grp = str(item.get("group") or f"S{item['season']}_{'Lv190' if int(item.get('purchase_exp', 0)) >= 19000 else 'Lv1'}")
            spec = dict(SCENARIOS.get(grp, {}))
            spec.update({k: v for k, v in item.items() if k in ("season", "purchase_exp", "start_grid", "starting_food", "playable_days")})
            item_budget = str(item.get("budget", budget))
            item_shard = str(item.get("shard", f"{idx}/{len(raw)}"))
            item_seed = int(item.get("seed", seed_base + idx * 101))
            item_workers = int(item.get("cp_workers", cp_workers))
            out.append({
                "name": str(item.get("name", f"{grp.lower()}_{idx:02d}")),
                "group": grp,
                "season": int(spec["season"]),
                "purchase_exp": int(spec.get("purchase_exp", 0)),
                "start_grid": spec.get("start_grid"),
                "starting_food": spec.get("starting_food"),
                "playable_days": spec.get("playable_days"),
                "shard": item_shard,
                "seed": item_seed,
                "budget": item_budget,
                "cp_workers": item_workers,
                "cli_args": _build_cli_args(
                    spec,
                    budget=item_budget,
                    shard=item_shard,
                    seed=item_seed,
                    scale=item.get("scale", scale),
                    seconds=item.get("seconds", seconds),
                ),
            })
        return out
    raise ValueError(f"Unsupported preset: {preset}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", required=True)
    p.add_argument("--budget", default="cloud")
    p.add_argument("--cp-workers", type=int, default=4)
    p.add_argument("--scale", default="")
    p.add_argument("--seconds", default="")
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--custom-matrix", default="")
    args = p.parse_args()

    scale = float(args.scale) if str(args.scale).strip() else None
    seconds = float(args.seconds) if str(args.seconds).strip() else None
    matrix = build_preset(
        args.preset,
        budget=args.budget,
        cp_workers=args.cp_workers,
        scale=scale,
        seconds=seconds,
        seed_base=args.seed_base,
        custom_matrix=args.custom_matrix,
    )
    print(json.dumps({"include": matrix}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
