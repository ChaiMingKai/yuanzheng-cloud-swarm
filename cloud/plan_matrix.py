"""Generate GitHub Actions strategy.matrix JSON for 80-vCPU S25 mega-waves and cloud sweeps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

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

DEFAULT_S25_PROFILES: list[dict[str, Any]] = [
    {"profile": "p00_champ_fast_surgery", "scale": 0.55, "mode": "warm_champ"},
    {"profile": "p01_crossover_top2", "scale": 0.85, "mode": "crossover_top2"},
    {"profile": "p02_crossover_top4", "scale": 1.0, "mode": "crossover_top4"},
    {"profile": "p03_deep_window_a", "scale": 1.0, "mode": "warm_pair_a"},
    {"profile": "p04_deep_window_b", "scale": 1.15, "mode": "warm_pair_b"},
    {"profile": "p05_wide_steiner", "scale": 1.35, "mode": "crossover_wide"},
    {"profile": "p06_rapid_relink", "scale": 0.65, "mode": "crossover_relink"},
    {"profile": "p07_alt_corridor_basin", "scale": 0.9, "mode": "alt_basin"},
    {"profile": "p08_hybrid_full_pool", "scale": 1.0, "mode": "hybrid_pool"},
    {"profile": "p09_explorer_hybrid", "scale": 1.0, "mode": "explorer"},
]


def _detect_solver_cli_capabilities() -> dict[str, Any]:
    """Inspect `solver/__main__.py` and `--help` to format warm-start flags safely."""
    caps: dict[str, Any] = {
        "has_seed_route": False,
        "seed_route_mode": "none",  # append | nargs | single
        "has_resume_checkpoint": False,
        "extra_flags": set(),
    }
    main_py = ROOT / "solver" / "__main__.py"
    src = main_py.read_text(encoding="utf-8", errors="replace") if main_py.is_file() else ""

    proc = subprocess.run(
        [sys.executable, "-B", "-m", "solver", "solve", "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    help_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for flag in ("--seed-route", "--seed-routes", "--resume-checkpoint", "--profile", "--mode", "--operator-profile"):
        if flag in help_txt or flag in src:
            caps["extra_flags"].add(flag)

    if "--seed-route" in caps["extra_flags"]:
        caps["has_seed_route"] = True
        m = re.search(r'add_argument\([^)]*"--seed-route"[^)]*\)', src, flags=re.DOTALL)
        decl = m.group(0) if m else ""
        if "append" in decl or "extend" in decl:
            caps["seed_route_mode"] = "append"
        elif "nargs" in decl:
            caps["seed_route_mode"] = "nargs"
        elif "," in src and "seed_route" in src:
            caps["seed_route_mode"] = "comma"
        else:
            caps["seed_route_mode"] = "append"
    if "--resume-checkpoint" in caps["extra_flags"]:
        caps["has_resume_checkpoint"] = True
    return caps


def _format_seed_cli(seed_routes: list[str], caps: dict[str, Any]) -> list[str]:
    valid = [s for s in seed_routes if s and (ROOT / s).is_file()]
    if not valid:
        return []
    if caps["has_seed_route"]:
        mode = caps["seed_route_mode"]
        if mode == "append":
            out: list[str] = []
            for p in valid:
                out.extend(["--seed-route", p])
            return out
        if mode == "nargs":
            return ["--seed-route", *valid]
        if mode == "comma":
            return ["--seed-route", ",".join(valid)]
        return ["--seed-route", valid[0]]
    if caps["has_resume_checkpoint"]:
        return ["--resume-checkpoint", valid[0]]
    return []


def _discover_repo_seeds(group: str) -> tuple[str | None, list[str]]:
    """Find champion in `routes/` and elite pool in `seeds/` inside `cloud_repo`."""
    is_lv190 = group == "S25_Lv190"
    routes_dir = ROOT / "routes"
    champ: str | None = None
    if routes_dir.is_dir():
        cands = []
        for p in sorted(routes_dir.glob("S25*.txt")):
            name_low = p.name.lower()
            if is_lv190 and ("lv190" in name_low or "19000" in name_low):
                m = re.findall(r"(\d{5})", p.stem)
                score = int(m[-1]) if m else 0
                cands.append((score, p.relative_to(ROOT).as_posix()))
            elif (not is_lv190) and ("lv1_" in name_low or "0buy" in name_low or "buy0" in name_low):
                m = re.findall(r"(\d{5})", p.stem)
                score = int(m[-1]) if m else 0
                cands.append((score, p.relative_to(ROOT).as_posix()))
        if cands:
            cands.sort(reverse=True)
            champ = cands[0][1]

    sub = "lv190" if is_lv190 else "lv1"
    seeds_dir = ROOT / "seeds" / sub
    elites: list[str] = []
    if seeds_dir.is_dir():
        for p in sorted(seeds_dir.glob("*.txt")):
            rel = p.relative_to(ROOT).as_posix()
            if rel != champ:
                elites.append(rel)
    return champ, elites


def _select_seeds_for_mode(mode: str, champ: str | None, elites: list[str], *, group: str, idx: int) -> list[str]:
    base = [champ] if champ else []
    if mode == "fresh_zero_seed":
        return []
    if mode == "explorer":
        if group == "S25_Lv1":
            # Pure fresh multi-profile exploration shard on Lv1 s09
            return []
        # Hybrid explorer on Lv190 s09: secondary basin elites + champion
        return [*elites[-2:], *base][:4] if elites else base
    if mode == "warm_champ" or not elites:
        return base
    if mode == "crossover_top2":
        return [*base, *elites[:1]]
    if mode == "crossover_top4":
        return [*base, *elites[:3]]
    if mode == "warm_pair_a":
        pick = elites[min(1, len(elites) - 1)]
        return [*base, pick]
    if mode == "warm_pair_b":
        picks = elites[2:4] or elites[:2]
        return [*base, *picks]
    if mode == "crossover_wide":
        picks = [elites[0], *(elites[3:4] or elites[-1:])]
        return list(dict.fromkeys([*base, *picks]))
    if mode == "crossover_relink":
        picks = elites[1:3] or elites[:1]
        return list(dict.fromkeys([*base, *picks]))
    if mode == "alt_basin":
        # Put strongest alternative corridor first, then champion + cold/diverse elite
        return list(dict.fromkeys([*elites[:2], *base, *elites[-1:]]))
    if mode == "hybrid_pool":
        return list(dict.fromkeys([*base, *elites[:5]]))
    rot = idx % len(elites)
    return list(dict.fromkeys([*base, elites[rot]]))


def _build_cli_args(
    spec: dict[str, Any],
    *,
    budget: str,
    shard: str,
    seed: int,
    scale: float | None,
    seconds: float | None,
    seed_cli: list[str] | None = None,
    extra_args: list[str] | None = None,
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
    if seed_cli:
        parts.extend(seed_cli)
    if extra_args:
        parts.extend(str(x) for x in extra_args)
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
    caps: dict[str, Any] | None = None,
    use_s25_profiles: bool = False,
) -> list[dict[str, Any]]:
    spec = SCENARIOS[group]
    eff_caps = caps or _detect_solver_cli_capabilities()
    champ, elites = _discover_repo_seeds(group) if use_s25_profiles else (None, [])
    items: list[dict[str, Any]] = []
    for idx in range(count):
        shard = f"{idx}/{count}"
        seed = seed_offset + idx * 137
        prof_info = DEFAULT_S25_PROFILES[idx % len(DEFAULT_S25_PROFILES)] if use_s25_profiles else None
        eff_scale = scale if scale is not None else (prof_info["scale"] if prof_info else None)
        prof_name = prof_info["profile"] if prof_info else "default"
        seed_routes = (
            _select_seeds_for_mode(prof_info["mode"], champ, elites, group=group, idx=idx)
            if prof_info is not None
            else []
        )
        seed_cli = _format_seed_cli(seed_routes, eff_caps)
        items.append({
            "name": f"{group.lower()}_s{idx:02d}_of_{count:02d}",
            "group": group,
            "profile": prof_name,
            "season": int(spec["season"]),
            "purchase_exp": int(spec.get("purchase_exp", 0)),
            "start_grid": spec.get("start_grid"),
            "starting_food": spec.get("starting_food"),
            "playable_days": spec.get("playable_days"),
            "shard": shard,
            "seed": seed,
            "scale": eff_scale,
            "budget": budget,
            "cp_workers": cp_workers,
            "seed_routes": seed_routes,
            "cli_args": _build_cli_args(
                spec,
                budget=budget,
                shard=shard,
                seed=seed,
                scale=eff_scale,
                seconds=seconds,
                seed_cli=seed_cli,
            ),
        })
    return items


def _build_from_manifest_or_items(
    raw_items: list[dict[str, Any]],
    *,
    budget: str,
    cp_workers: int,
    scale_override: float | None,
    seconds_override: float | None,
    seed_base: int,
    caps: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        grp = str(
            item.get("group")
            or f"S{item['season']}_{'Lv190' if int(item.get('purchase_exp', 0)) >= 19000 else 'Lv1'}"
        )
        spec = dict(SCENARIOS.get(grp, {}))
        spec.update(
            {k: v for k, v in item.items() if k in ("season", "purchase_exp", "start_grid", "starting_food", "playable_days")}
        )
        item_budget = str(item.get("budget", budget))
        item_shard = str(item.get("shard", f"{idx}/{len(raw_items)}"))
        item_seed = int(item.get("seed", 0)) + int(seed_base) if "seed" in item else (seed_base + idx * 137)
        item_workers = int(item.get("cp_workers", cp_workers))
        eff_scale = scale_override if scale_override is not None else item.get("scale")
        eff_seconds = seconds_override if seconds_override is not None else item.get("seconds")
        seed_routes = [str(x) for x in item.get("seed_routes", [])]
        seed_cli = _format_seed_cli(seed_routes, caps)
        extra_args = [str(x) for x in item.get("extra_args", [])]
        out.append({
            "name": str(item.get("name", f"{grp.lower()}_{idx:02d}")),
            "group": grp,
            "profile": str(item.get("profile", "custom")),
            "season": int(spec["season"]),
            "purchase_exp": int(spec.get("purchase_exp", 0)),
            "start_grid": spec.get("start_grid"),
            "starting_food": spec.get("starting_food"),
            "playable_days": spec.get("playable_days"),
            "shard": item_shard,
            "seed": item_seed,
            "scale": eff_scale,
            "budget": item_budget,
            "cp_workers": item_workers,
            "seed_routes": seed_routes,
            "cli_args": _build_cli_args(
                spec,
                budget=item_budget,
                shard=item_shard,
                seed=item_seed,
                scale=eff_scale,
                seconds=eff_seconds,
                seed_cli=seed_cli,
                extra_args=extra_args,
            ),
        })
    return out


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
    caps = _detect_solver_cli_capabilities()

    if preset == "s25_mega_20":
        eff_seconds = 1350.0 if seconds is None else seconds
        manifest_path = ROOT / "cloud" / "wave_manifest.json"
        if manifest_path.is_file():
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            shards = doc["shards"] if isinstance(doc, dict) and "shards" in doc else doc
            if isinstance(shards, list) and len(shards) > 0:
                return _build_from_manifest_or_items(
                    shards,
                    budget=budget,
                    cp_workers=cp_workers,
                    scale_override=scale,
                    seconds_override=eff_seconds,
                    seed_base=seed_base,
                    caps=caps,
                )
        return (
            _expand_group(
                "S25_Lv1",
                10,
                budget=budget,
                cp_workers=cp_workers,
                scale=scale,
                seconds=eff_seconds,
                seed_offset=seed_base + 1000,
                caps=caps,
                use_s25_profiles=True,
            )
            + _expand_group(
                "S25_Lv190",
                10,
                budget=budget,
                cp_workers=cp_workers,
                scale=scale,
                seconds=eff_seconds,
                seed_offset=seed_base + 5000,
                caps=caps,
                use_s25_profiles=True,
            )
        )

    if preset == "smoke_test":
        eff_budget = "smoke" if budget == "cloud" else budget
        return (
            _expand_group("S25_Lv1", 1, budget=eff_budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base, caps=caps, use_s25_profiles=True)
            + _expand_group("S25_Lv190", 1, budget=eff_budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base + 1000, caps=caps, use_s25_profiles=True)
        )
    if preset == "wave1_blitz_20":
        eff_seconds = 420.0 if seconds is None else seconds
        plan = [("S26_Lv1", 7), ("S25_Lv1", 7), ("S25_Lv190", 6)]
        items: list[dict[str, Any]] = []
        for g_idx, (grp, cnt) in enumerate(plan):
            items.extend(
                _expand_group(grp, cnt, budget=budget, cp_workers=cp_workers, scale=scale, seconds=eff_seconds, seed_offset=seed_base + g_idx * 1000, caps=caps)
            )
        return items
    if preset == "s26_lv1_20":
        return _expand_group("S26_Lv1", 20, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base, caps=caps)
    if preset == "s25_lv1_20":
        return _expand_group("S25_Lv1", 20, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base, caps=caps, use_s25_profiles=True)
    if preset == "s25_lv190_20":
        return _expand_group("S25_Lv190", 20, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base, caps=caps, use_s25_profiles=True)
    if preset == "s24_20":
        return (
            _expand_group("S24_Lv1", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base, caps=caps)
            + _expand_group("S24_Lv190", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base + 1000, caps=caps)
        )
    if preset == "s23_20":
        return (
            _expand_group("S23_Lv1", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base, caps=caps)
            + _expand_group("S23_Lv190", 10, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base + 1000, caps=caps)
        )
    if preset == "all_seasons_20":
        plan = [
            ("S26_Lv1", 4), ("S25_Lv1", 4), ("S25_Lv190", 4),
            ("S24_Lv1", 2), ("S24_Lv190", 2), ("S23_Lv1", 2), ("S23_Lv190", 2),
        ]
        items = []
        for g_idx, (grp, cnt) in enumerate(plan):
            items.extend(
                _expand_group(grp, cnt, budget=budget, cp_workers=cp_workers, scale=scale, seconds=seconds, seed_offset=seed_base + g_idx * 1000, caps=caps)
            )
        return items
    if preset == "custom_json":
        if not custom_matrix.strip():
            raise ValueError("--custom-matrix is required when --preset custom_json")
        raw = json.loads(custom_matrix)
        if not isinstance(raw, list) or not raw:
            raise ValueError("custom_matrix must be a non-empty JSON array")
        return _build_from_manifest_or_items(
            raw,
            budget=budget,
            cp_workers=cp_workers,
            scale_override=scale,
            seconds_override=seconds,
            seed_base=seed_base,
            caps=caps,
        )
    raise ValueError(f"Unsupported preset: {preset}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", required=True)
    p.add_argument("--budget", default="cloud")
    p.add_argument("--cp-workers", type=int, default=4)
    p.add_argument("--scale", default="")
    p.add_argument("--seconds", default="")
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--wave-id", default="wave_1")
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
