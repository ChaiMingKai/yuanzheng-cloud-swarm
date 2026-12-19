"""Unified Strict v4 Independent Route & Zero-Seed Auditor (Lv1 & Lv190).

100% map-agnostic independent verification suite for sealed RulesEngine v4
(`2026-12-15-v4-live-verified`). Supports ANY season (S23-S26) and ANY valid
`purchase_exp` (e.g., Lv1 `purchase_exp=0`, Lv190 `purchase_exp=19000`).

Checks performed:
  1. `rules_engine/SEAL_MANIFEST.json` SHA-256 integrity across all 46 sealed files.
  2. Strict `rules_engine.season_adapter.verify_universal_route` check
     (`allow_legacy_split_otm=False`, `verify_trial_loadout=True`).
  3. Strict `solver.core.model.verify_solver_route` check and cross-parity assertion.
  4. Independent step-by-step v4 replay with `allow_gaps=False, track_trial_buffs=True`
     producing full telemetry: `pure_exp`, `rollover_food`, `camp_food`,
     `war_merit_bonus`, `supply_saved` (including stacked Supply+WM breakdown),
     `swift_waived_ap`, `scrolls_used`, `total_otm_food` (phase/day/top-legs),
     `bagua_day`, `konoha_day`, `pre_bagua_tax_food`, `food_left`, trial cap per
     team (`<= 6`), weekly claims, patrol/conquest ledger, daily trace, and full
     tile coverage breakdown.
  5. Static AST & literal Zero-Seed / Map-Agnostic code scanner.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import (
    Action,
    ActionKind,
    MovementFamily,
    RULES_ENGINE_SEAL_VERSION,
    RulesEngine,
)
from rules_engine.season_adapter import (
    apply_buy_level,
    detect_route_weekly_plan,
    detect_s25_route_start_grid,
    load_season_expedition_data,
    parse_txt_route_actions,
    verify_universal_route,
)
from solver.core.ledger import _tile_post_bagua_cost_and_exp
from solver.core.model import make_solver_engine, verify_solver_route


EXPECTED_SEAL_VERSION = "2026-12-15-v4-live-verified"

# Known non-tile domain/rule numeric constants exempt from landmark-ID flagging.
_EXEMPT_INT_LITERALS: frozenset[int] = frozenset({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 23, 24, 25, 26,
    30, 35, 40, 44, 45, 48, 50, 52, 55, 56, 60, 64, 80, 90, 97, 100, 101,
    110, 120, 128, 130, 136, 140, 144, 150, 152, 160, 180, 190, 200, 201,
    202, 203, 250, 300, 302, 303, 304, 305, 306, 400, 500, 520, 600, 728,
    780, 800, 900, 901, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1900,
    2000, 2900, 3000, 4000, 4400, 5000, 5900, 6000, 6800, 6900, 8000, 9900,
    9999, 10000, 13900, 18900, 19000,
})

# Patterns that must never appear in executable code strings of a zero-seed solver.
_FORBIDDEN_SEED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[/\\])routes(?:[/\\]|$)", re.IGNORECASE),
    re.compile(r"_human_(?:calibration|timeline|route)", re.IGNORECASE),
    re.compile(r"\bS2[3456]_Lv(?:1|190)_", re.IGNORECASE),
    re.compile(r"benchmark_route|seed_route|saved_route", re.IGNORECASE),
)


def _sha256_file(path: Path) -> str:
    """Compute LF-normalized SHA-256 matching `tests/test_rules_engine.py`."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


# Core sealed files whose mechanics directly govern S23-S25 transitions (excluding S26 loader extensions).
_NON_CORE_LOADER_FILES: frozenset[str] = frozenset({
    "rules_engine/season_adapter.py",
    "rules_engine/season_archive.py",
})


def verify_seal_manifest(root: Path | None = None) -> dict[str, Any]:
    """Verify `rules_engine/SEAL_MANIFEST.json` against every sealed file on disk."""
    repo_root = Path(root).resolve() if root is not None else ROOT
    manifest_path = repo_root / "rules_engine" / "SEAL_MANIFEST.json"
    if not manifest_path.is_file():
        return {
            "ok": False,
            "strict_manifest_ok": False,
            "core_engine_seal_ok": False,
            "error": f"Missing SEAL_MANIFEST.json at {manifest_path}",
            "checked_files": 0,
            "matched_files": 0,
            "mismatches": [],
            "missing": [str(manifest_path)],
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seal_version = manifest.get("seal_version")
    seal_status = manifest.get("seal_status")
    sha_map: dict[str, str] = manifest.get("sha256_manifest", {})
    expected_count = int(manifest.get("sealed_file_count", len(sha_map)))

    missing: list[str] = []
    mismatches: list[dict[str, str]] = []
    matched = 0
    for rel_path, expected_sha in sorted(sha_map.items()):
        fp = repo_root / rel_path
        if not fp.is_file():
            missing.append(rel_path)
            continue
        actual_sha = _sha256_file(fp)
        if actual_sha != expected_sha:
            mismatches.append({
                "file": rel_path,
                "expected": expected_sha,
                "actual": actual_sha,
                "core_file": rel_path not in _NON_CORE_LOADER_FILES,
            })
        else:
            matched += 1

    header_ok = (
        seal_version == EXPECTED_SEAL_VERSION
        and RULES_ENGINE_SEAL_VERSION == EXPECTED_SEAL_VERSION
        and seal_status == "SEALED"
        and len(sha_map) == expected_count
    )
    core_mismatches = [m for m in mismatches if m["core_file"]]
    core_missing = [m for m in missing if m not in _NON_CORE_LOADER_FILES]
    strict_ok = header_ok and not missing and not mismatches
    core_ok = header_ok and not core_missing and not core_mismatches
    return {
        "ok": core_ok,
        "strict_manifest_ok": strict_ok,
        "core_engine_seal_ok": core_ok,
        "seal_version": seal_version,
        "engine_seal_version": RULES_ENGINE_SEAL_VERSION,
        "seal_status": seal_status,
        "expected_file_count": expected_count,
        "checked_files": len(sha_map),
        "matched_files": matched,
        "missing": missing,
        "mismatches": mismatches,
    }


def _collect_season_tile_sets(season_ids: tuple[int, ...]) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Load walkable and landmark tile IDs per season dynamically from sealed RulesEngine."""
    walkable_by_season: dict[int, set[int]] = {}
    landmark_by_season: dict[int, set[int]] = {}
    for sid in season_ids:
        try:
            data = load_season_expedition_data(sid)
        except Exception:
            continue
        walk = {tid for tid, t in data.tiles.items() if t.walkable}
        landmarks: set[int] = set()
        start_tid = data.levels["initial_state_day1"].get("team1_start_tile")
        if isinstance(start_tid, int):
            landmarks.add(start_tid)
        landmarks.update(data.watchtower_by_tile.keys())
        landmarks.update(data.boss_by_tile.keys())
        landmarks.update(data.camp_by_tile.keys())
        landmarks.update(data.teleport_map.keys())
        landmarks.update(data.medal_by_tile.keys())
        for tid, t in data.tiles.items():
            if t.type == 901:
                landmarks.add(tid)
        walkable_by_season[sid] = walk
        landmark_by_season[sid] = landmarks
    return walkable_by_season, landmark_by_season


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Collect AST node ids of module/class/function docstrings so prose doesn't false-positive."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def check_zero_seed_and_map_agnostic(
    paths: Iterable[str | Path],
    *,
    season_ids: tuple[int, ...] = (23, 24, 25, 26),
) -> dict[str, Any]:
    """Static AST & literal scanner verifying zero-seed purity and zero hardcoded tile IDs."""
    walkable_by_season, landmark_by_season = _collect_season_tile_sets(season_ids)
    all_landmarks: dict[int, list[int]] = defaultdict(list)
    for sid, lset in landmark_by_season.items():
        for tid in lset:
            if tid not in _EXEMPT_INT_LITERALS and tid >= 400:
                all_landmarks[tid].append(sid)

    all_walkable: dict[int, list[int]] = defaultdict(list)
    for sid, wset in walkable_by_season.items():
        for tid in wset:
            if tid not in _EXEMPT_INT_LITERALS and tid >= 400:
                all_walkable[tid].append(sid)

    violations: list[dict[str, Any]] = []
    scanned_files: list[str] = []

    for raw_p in paths:
        p = Path(raw_p)
        if not p.is_file():
            violations.append({"file": str(p), "line": 0, "kind": "MISSING_FILE", "detail": "File does not exist"})
            continue
        scanned_files.append(str(p))
        src = p.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(p))
        except SyntaxError as exc:
            violations.append({"file": str(p), "line": exc.lineno or 0, "kind": "SYNTAX_ERROR", "detail": str(exc)})
            continue

        doc_ids = _docstring_node_ids(tree)

        # Check imports from routes / seed / human replay modules
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(tok in alias.name.lower() for tok in ("routes", "human_")):
                        violations.append({
                            "file": str(p), "line": node.lineno,
                            "kind": "FORBIDDEN_IMPORT", "detail": alias.name,
                        })
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(tok in mod.lower() for tok in ("routes", "human_")):
                    violations.append({
                        "file": str(p), "line": node.lineno,
                        "kind": "FORBIDDEN_IMPORT", "detail": mod,
                    })
            elif isinstance(node, ast.Constant):
                if id(node) in doc_ids:
                    continue
                val = node.value
                if isinstance(val, str):
                    for pat in _FORBIDDEN_SEED_PATTERNS:
                        if pat.search(val):
                            violations.append({
                                "file": str(p), "line": node.lineno,
                                "kind": "FORBIDDEN_SEED_STRING",
                                "detail": f"Matched {pat.pattern!r} in {val[:120]!r}",
                            })
                            break
                elif isinstance(val, int) and not isinstance(val, bool):
                    if val in all_landmarks:
                        violations.append({
                            "file": str(p), "line": node.lineno,
                            "kind": "HARDCODED_LANDMARK_TILE_ID",
                            "detail": f"Literal {val} matches landmark tile on seasons {all_landmarks[val]}",
                        })
            elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                int_elts = [
                    e.value for e in node.elts
                    if isinstance(e, ast.Constant)
                    and isinstance(e.value, int)
                    and not isinstance(e.value, bool)
                    and e.value in all_walkable
                    and (e.value in all_landmarks or e.value % 50 != 0)
                ]
                if len(int_elts) >= 2:
                    violations.append({
                        "file": str(p), "line": node.lineno,
                        "kind": "HARDCODED_TILE_COLLECTION",
                        "detail": f"Container holds >=2 walkable tile-ID literals: {int_elts[:8]}",
                    })
            elif isinstance(node, ast.Dict):
                int_keys = [
                    k.value for k in node.keys
                    if isinstance(k, ast.Constant)
                    and isinstance(k.value, int)
                    and not isinstance(k.value, bool)
                    and k.value in all_walkable
                    and (k.value in all_landmarks or k.value % 50 != 0)
                ]
                if len(int_keys) >= 2:
                    violations.append({
                        "file": str(p), "line": node.lineno,
                        "kind": "HARDCODED_TILE_DICT",
                        "detail": f"Dict holds >=2 walkable tile-ID keys: {int_keys[:8]}",
                    })

    return {
        "ok": len(violations) == 0,
        "scanned_files": scanned_files,
        "violation_count": len(violations),
        "violations": violations,
    }


def _route_line_day_positions(raw_lines: list[str]) -> dict[int, list[tuple[int, int]]]:
    day_by_idx: dict[int, list[tuple[int, int]]] = {}
    action_idx = 0
    for line_no, raw in enumerate(raw_lines, 1):
        stripped = raw.lstrip("\ufeff").strip()
        if not stripped:
            continue
        if stripped.startswith("Day"):
            day_num = int(stripped[3:].split()[0].rstrip(":"))
            day_by_idx.setdefault(action_idx, []).append((line_no, day_num))
        elif stripped.startswith("#"):
            if "[BUY_LEVEL" in stripped or "[Warrant Purchase]" in stripped:
                action_idx += 1
        else:
            action_idx += 1
    return day_by_idx


def _independent_replay(
    route_path: Path,
    *,
    season_id: int,
    purchase_exp: int,
    start_grid_override: int | None = None,
    starting_food: int | None = None,
    playable_days: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Full step-by-step strict v4 replay collecting complete resource/buff/OTM/tile breakdown."""
    raw_text = route_path.read_text(encoding="utf-8-sig")
    raw_lines = raw_text.splitlines()
    route_sha256 = hashlib.sha256("\n".join(raw_lines).encode("utf-8")).hexdigest()
    weekly_plan = detect_route_weekly_plan(raw_lines)

    resolved_start = start_grid_override
    if resolved_start is None and int(season_id) == 25:
        resolved_start = detect_s25_route_start_grid(raw_lines)

    eng = make_solver_engine(
        season_id,
        playable_days=playable_days,
        starting_food=starting_food,
        start_grid_override=resolved_start,
        tower_buff_override=tower_buff_override,
        weekly_plan=weekly_plan,
    )
    # Enforce strict trial buff tracking (6 per team cap!)
    assert eng.track_trial_buffs is True
    data = eng.data
    s = eng.initial_state()
    initial_food = s.food
    start_tile = s.teams[0].tile_id

    # Precompute tile post-Bagua costs, pre-tax, supply_save
    post_cost: dict[int, int] = {}
    pre_tax: dict[int, int] = {}
    base_exp_map: dict[int, int] = {}
    supply_save_map: dict[int, int] = {}
    for tid, tile in data.tiles.items():
        if tile.walkable:
            pc, pt, ex, ss = _tile_post_bagua_cost_and_exp(eng, tile)
            post_cost[tid] = pc
            pre_tax[tid] = pt
            base_exp_map[tid] = ex
            supply_save_map[tid] = ss

    parsed_actions = parse_txt_route_actions(raw_lines)
    day_by_idx = _route_line_day_positions(raw_lines)

    # Telemetry accumulators
    total_otm_food = 0
    otm_by_day: Counter[int] = Counter()
    otm_by_phase: Counter[str] = Counter()
    otm_legs: list[dict[str, Any]] = []

    rollover_food = 0
    rollover_by_day: dict[int, int] = {}
    camp_food = 0
    camps_detail: list[dict[str, Any]] = []

    war_merit_bonus = 0
    wm_charges_by_cat: Counter[str] = Counter()
    wm_exp_by_cat: Counter[str] = Counter()

    supply_saved = 0
    supply_charges_by_cat: Counter[str] = Counter()
    supply_food_by_cat: Counter[str] = Counter()

    stacked_actions = 0
    stacked_wm_bonus = 0
    stacked_supply_saved = 0
    stacked_details: list[dict[str, Any]] = []

    swift_waived_ap = 0
    scrolls_used = 0
    scrolls_gained = 0
    scroll_flights: list[dict[str, Any]] = []

    bagua_day: int | None = None
    konoha_day: int | None = None
    pre_bagua_occupies = 0
    pre_bagua_tax_food = 0

    patrol_count = 0
    conquest_earned = 0
    conquest_spent = 0

    weekly_by_cycle: Counter[int] = Counter()
    weekly_exp_by_cycle: Counter[int] = Counter()
    trial_counts_by_team: Counter[int] = Counter()

    # Daily trace
    daily_trace: list[dict[str, Any]] = []
    cur_day_stats = {
        "day": s.day,
        "level_start": s.level,
        "food_start": s.food,
        "otm": 0,
        "camps": 0,
        "camp_food": 0,
        "wm": 0,
        "supply": 0,
        "captures": 0,
    }

    for act_idx, act in enumerate(parsed_actions):
        for line_no, day_num in day_by_idx.get(act_idx, ()):
            if s.day != day_num:
                raise AssertionError(f"Line {line_no}: expected Day {s.day}, got Day{day_num}")

        cmd = act["kind"]
        tid = act["team_id"]

        if cmd == "BUY_LEVEL":
            s = apply_buy_level(eng, s, tid, act["amount"])
        elif cmd == "SELECT_TEAM":
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
        elif cmd == "CLAIM_WEEKLY":
            amt = int(act["amount"])
            cyc = eng.calendar.cycle_of(s.day)
            res = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=amt), allow_gaps=False)
            assert not res.gaps
            weekly_by_cycle[cyc] += 1
            weekly_exp_by_cycle[cyc] += amt
            s = res.state
        elif cmd == "PATROL":
            pts_before = s.conquest_points
            res = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False)
            assert not res.gaps
            patrol_count += 1
            conquest_earned += res.state.conquest_points - pts_before
            s = res.state
        elif cmd == "END_DAY":
            food_before = s.food
            day_closing = s.day
            res = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False)
            assert not res.gaps
            gain = max(0, res.state.food - food_before)
            rollover_food += gain
            if gain > 0:
                rollover_by_day[res.state.day] = gain
            daily_trace.append({
                "day": day_closing,
                "level_start": cur_day_stats["level_start"],
                "level_end": s.level,
                "food_start": cur_day_stats["food_start"],
                "food_end_before_rollover": food_before,
                "rollover_gain": gain,
                "pure_exp_end": s.pure_exp,
                "occupied_end": len(s.occupied_tiles),
                "captures": cur_day_stats["captures"],
                "otm": cur_day_stats["otm"],
                "camp_food": cur_day_stats["camp_food"],
                "wm": cur_day_stats["wm"],
                "supply": cur_day_stats["supply"],
            })
            s = res.state
            if not eng.season_over(s):
                cur_day_stats = {
                    "day": s.day,
                    "level_start": s.level,
                    "food_start": s.food,
                    "otm": 0,
                    "camps": 0,
                    "camp_food": 0,
                    "wm": 0,
                    "supply": 0,
                    "captures": 0,
                }
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            target = act["target_tile_id"]
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            team_before = s.team(tid)
            src_tile = team_before.tile_id
            had_bagua = eng.has_bagua(s)
            had_konoha = eng.has_konoha_badge_set(s)
            has_wm = team_before.buff_remaining("战勋") > 0
            has_sup = team_before.buff_remaining("兵粮") > 0

            if cmd == "MOVE":
                fam = MovementFamily[act["family"]] if act.get("family") else None
                res = eng.apply(
                    s,
                    Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                assert not res.gaps
                base_mv = eng.move_food_cost(s, target)
                if target in s.occupied_tiles:
                    otm_this = res.food_spent
                else:
                    otm_this = max(0, res.food_spent - base_mv)
                    if not had_bagua:
                        pre_bagua_tax_food += (eng._move_unoccupied - eng._bagua_move_unocc)
                if otm_this > 0:
                    total_otm_food += otm_this
                    otm_by_day[s.day] += otm_this
                    cur_day_stats["otm"] += otm_this
                    phase_bagua = "post_bagua" if had_bagua else "pre_bagua"
                    buff_tag = (
                        "stacked" if (has_wm and has_sup)
                        else "wm" if has_wm
                        else "supply" if has_sup
                        else "ordinary"
                    )
                    otm_by_phase[f"{phase_bagua}/{buff_tag}"] += otm_this
                    otm_legs.append({
                        "day": s.day,
                        "team": tid,
                        "src": src_tile,
                        "dst": target,
                        "food": otm_this,
                        "dst_type": data.tiles[target].type,
                        "dst_level": data.tiles[target].level,
                        "phase": f"{phase_bagua}/{buff_tag}",
                    })
                s = res.state

            elif cmd == "SCROLL_TELEPORT":
                fam = MovementFamily[act["family"] or "FLYING_RAIJIN"]
                # Compute owned-path distance saved for diagnostic reporting
                reach = eng.movement_context(s, team_before).owned_reachable()
                step_occ = eng._bagua_move_occ if had_bagua else eng._move_occupied
                step_unocc = eng._bagua_move_unocc if had_bagua else eng._move_unoccupied
                if target in reach:
                    saved_food = (len(reach[target]) - 1) * step_occ
                else:
                    best_steps = min(
                        (len(reach[nb]) - 1 for nb in data.neighbors_of(target) if nb in reach and nb in s.occupied_tiles),
                        default=0,
                    )
                    saved_food = best_steps * step_occ + step_unocc
                res = eng.apply(
                    s,
                    Action(ActionKind.SCROLL_TELEPORT, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                assert not res.gaps
                scrolls_used += 1
                scroll_flights.append({
                    "day": s.day,
                    "team": tid,
                    "src": src_tile,
                    "dst": target,
                    "dst_type": data.tiles[target].type,
                    "dst_level": data.tiles[target].level,
                    "saved_food": saved_food,
                    "had_wm": has_wm,
                    "had_supply": has_sup,
                })
                s = res.state

            elif cmd == "TELEPORT":
                fam = MovementFamily[act["family"] or "FIXED_TELEPORT"]
                res = eng.apply(
                    s,
                    Action(ActionKind.TELEPORT, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                assert not res.gaps
                if eng.policy.fixed_teleport.strategic_buff_counts_consumed:
                    if has_wm:
                        wm_charges_by_cat["fixed_portal"] += 1
                    if has_sup:
                        supply_charges_by_cat["fixed_portal"] += 1
                s = res.state

            else:  # OCCUPY, TRADE, TRAIN
                tile = data.tiles[target]
                cat = f"L{tile.level}" if tile.type == 201 else f"type_{tile.type}_L{tile.level}"
                scrolls_before = s.teleport_scrolls
                pts_before = s.conquest_points
                res = eng.apply(s, Action(ActionKind[cmd], team_id=tid, target_tile_id=target), allow_gaps=False)
                assert not res.gaps
                cur_day_stats["captures"] += 1

                if res.breakdown and res.breakdown.action_waived_by_swift:
                    swift_waived_ap += 1

                if cmd == "TRADE":
                    conquest_spent += max(0, pts_before - res.state.conquest_points)

                if cmd == "OCCUPY":
                    if not had_bagua:
                        pre_bagua_occupies += 1
                        # Challenge portion of pre-Bagua tax
                        ch_tax = pre_tax.get(target, 0) - (eng._move_unoccupied - eng._bagua_move_unocc)
                        if ch_tax > 0:
                            pre_bagua_tax_food += ch_tax
                    if tile.type == 306:
                        cf = res.state.food - s.food + res.food_spent
                        camp_food += cf
                        cur_day_stats["camps"] += 1
                        cur_day_stats["camp_food"] += cf
                        camps_detail.append({"tile_id": target, "day": s.day, "food": cf})
                    if tile.type == 203 and tile.buff_id:
                        trial_counts_by_team[tid] += 1
                    if res.state.teleport_scrolls > scrolls_before:
                        scrolls_gained += res.state.teleport_scrolls - scrolls_before

                # Buff accounting (remember: on 304 tower, pre-action buffs were consumed BEFORE grant)
                wm_this = res.breakdown.war_merit_bonus_exp if res.breakdown else 0
                sup_this = supply_save_map.get(target, 0) if has_sup else 0
                if has_wm:
                    wm_charges_by_cat[cat] += 1
                    wm_exp_by_cat[cat] += wm_this
                    war_merit_bonus += wm_this
                    cur_day_stats["wm"] += wm_this
                if has_sup:
                    supply_charges_by_cat[cat] += 1
                    supply_food_by_cat[cat] += sup_this
                    supply_saved += sup_this
                    cur_day_stats["supply"] += sup_this
                if has_wm and has_sup:
                    stacked_actions += 1
                    stacked_wm_bonus += wm_this
                    stacked_supply_saved += sup_this
                    stacked_details.append({
                        "day": s.day,
                        "team": tid,
                        "tile_id": target,
                        "type": tile.type,
                        "level": tile.level,
                        "wm_bonus": wm_this,
                        "supply_saved": sup_this,
                    })

                s = res.state
                if not had_bagua and eng.has_bagua(s):
                    bagua_day = s.day
                if not had_konoha and eng.has_konoha_badge_set(s):
                    konoha_day = s.day
        else:
            raise ValueError(f"Unknown command at action {act_idx}: {cmd}")

    for line_no, day_num in day_by_idx.get(len(parsed_actions), ()):
        if s.day != day_num:
            raise AssertionError(f"Line {line_no}: expected Day {s.day}, got Day{day_num}")

    if not eng.season_over(s) or s.day != eng.season_days + 1:
        raise AssertionError(f"Expected {eng.season_days} closed days, got {s.day - 1}")
    if s.purchased_exp != purchase_exp:
        raise AssertionError(f"Expected purchased_exp={purchase_exp}, got {s.purchased_exp}")

    max_trials = int(data.buffs["max_buffs_per_team"])
    over_trial_teams = sorted(t for t, c in trial_counts_by_team.items() if c > max_trials)
    if over_trial_teams:
        raise AssertionError(f"Teams exceeded trial cap {max_trials}: {dict(trial_counts_by_team)}")

    # Tile breakdown (occupied vs total walkable)
    total_by_type_lvl: Counter[tuple[int, int]] = Counter()
    occ_by_type_lvl: Counter[tuple[int, int]] = Counter()
    for tid, tile in data.tiles.items():
        if not tile.walkable:
            continue
        key = (tile.type, tile.level or 0)
        total_by_type_lvl[key] += 1
        if tid in s.occupied_tiles:
            occ_by_type_lvl[key] += 1

    tile_breakdown = {
        f"type_{tp}_L{lv}": {"occupied": occ_by_type_lvl[(tp, lv)], "total": tot}
        for (tp, lv), tot in sorted(total_by_type_lvl.items())
    }

    acc_ids = data.accessory_tiles.get("tile_ids", ())
    ornaments_taken = sum(1 for u in acc_ids if u in s.occupied_tiles)
    otm_d1_24 = sum(v for d, v in otm_by_day.items() if d <= 24)
    otm_d25_end = sum(v for d, v in otm_by_day.items() if d >= 25)

    return {
        "season_id": season_id,
        "map_id": data.map["map_id"],
        "start_tile": start_tile,
        "initial_food": initial_food,
        "playable_days": eng.playable_days,
        "closed_days": s.day - 1,
        "purchase_exp": s.purchased_exp,
        "pure_exp": s.pure_exp,
        "panel_exp": s.exp + 100,
        "final_level": s.level,
        "food_left": s.food,
        "occupied_count": len(s.occupied_tiles),
        "rollover_food": rollover_food,
        "camp_food": camp_food,
        "camps_taken": len(camps_detail),
        "camps_total": len(data.camp_by_tile),
        "camps_detail": camps_detail,
        "war_merit_bonus": war_merit_bonus,
        "wm_charges_used": sum(wm_charges_by_cat.values()),
        "wm_charges_by_category": dict(sorted(wm_charges_by_cat.items())),
        "wm_exp_by_category": dict(sorted(wm_exp_by_cat.items())),
        "supply_saved": supply_saved,
        "supply_charges_used": sum(supply_charges_by_cat.values()),
        "supply_charges_by_category": dict(sorted(supply_charges_by_cat.items())),
        "supply_food_by_category": dict(sorted(supply_food_by_cat.items())),
        "stacked_buffs": {
            "actions": stacked_actions,
            "wm_bonus": stacked_wm_bonus,
            "supply_saved": stacked_supply_saved,
            "details": stacked_details,
        },
        "swift_waived_ap": swift_waived_ap,
        "scrolls": {
            "used": scrolls_used,
            "gained": scrolls_gained,
            "left": s.teleport_scrolls,
            "flights": scroll_flights,
        },
        "total_otm_food": total_otm_food,
        "otm_days_1_24": otm_d1_24,
        "otm_days_25_end": otm_d25_end,
        "otm_by_phase": dict(sorted(otm_by_phase.items())),
        "top_otm_legs": sorted(otm_legs, key=lambda x: (-x["food"], x["day"]))[:15],
        "bagua_day": bagua_day,
        "konoha_day": konoha_day,
        "pre_bagua_occupies": pre_bagua_occupies,
        "pre_bagua_tax_food": pre_bagua_tax_food,
        "weekly_policy": weekly_plan.policy,
        "weekly_claimed_total": s.weekly_claimed_total,
        "weekly_cycles_claimed": len(weekly_by_cycle),
        "patrol": {
            "count": patrol_count,
            "conquest_earned": conquest_earned,
            "conquest_spent": conquest_spent,
            "conquest_left": s.conquest_points,
        },
        "trial_counts_by_team": {f"T{t}": int(trial_counts_by_team.get(t, 0)) for t in range(3)},
        "trial_cap": max_trials,
        "trial_loadout_verified": True,
        "ornaments": {"taken": ornaments_taken, "total": len(acc_ids)},
        "tile_breakdown": tile_breakdown,
        "daily_trace": daily_trace,
        "route_sha256": route_sha256,
        "action_count": len(parsed_actions),
    }


def audit_route(
    route_path: str | Path,
    *,
    season_id: int = 25,
    purchase_exp: int = 0,
    start_grid_override: int | None = None,
    starting_food: int | None = None,
    playable_days: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
    check_seal: bool = True,
    strict_seal: bool = False,
    check_code_paths: Iterable[str | Path] = (),
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full independent v4 audit on a route for Lv1 (`purchase_exp=0`) or Lv190 (`purchase_exp=19000`)."""
    path = Path(route_path)
    if not path.is_file():
        raise FileNotFoundError(f"Route file not found: {path}")

    # 1. Seal manifest check
    seal = verify_seal_manifest() if check_seal else {"ok": True, "strict_manifest_ok": True, "core_engine_seal_ok": True, "skipped": True}
    if check_seal:
        if strict_seal and not seal.get("strict_manifest_ok"):
            raise RuntimeError(f"Strict SEAL_MANIFEST.json verification FAILED: {seal}")
        if not seal.get("core_engine_seal_ok"):
            raise RuntimeError(f"Core SEAL_MANIFEST.json verification FAILED: {seal}")

    # 2. Zero-seed & map-agnostic static code check
    code_paths = list(check_code_paths)
    zero_seed = (
        check_zero_seed_and_map_agnostic(code_paths)
        if code_paths
        else {"ok": True, "scanned_files": [], "violation_count": 0, "violations": []}
    )
    if not zero_seed["ok"]:
        raise RuntimeError(f"Zero-seed/map-agnostic static check FAILED: {zero_seed['violations']}")

    # 3. Solver verifier check (`verify_solver_route`)
    solver_rep = verify_solver_route(
        path,
        season_id=season_id,
        purchase_exp=purchase_exp,
        playable_days=playable_days,
        start_grid_override=start_grid_override,
        starting_food=starting_food,
        tower_buff_override=tower_buff_override,
        verbose=False,
    )

    # 4. Official `rules_engine.season_adapter.verify_universal_route` check
    #    Note: `verify_universal_route` uses archive default starting_food & playable_days.
    #    Run it unconditionally whenever scenario uses standard archive starting_food/playable_days.
    eng_std = make_solver_engine(
        season_id,
        start_grid_override=start_grid_override,
        tower_buff_override=tower_buff_override,
    )
    std_food = eng_std.initial_state().food
    std_days = eng_std.season_days
    can_run_universal = (
        (starting_food is None or starting_food == std_food)
        and (playable_days is None or playable_days == std_days)
    )
    universal_rep: dict[str, Any] | None = None
    if can_run_universal:
        universal_rep = verify_universal_route(
            path,
            season_id=season_id,
            purchase_exp=purchase_exp,
            start_grid_override=start_grid_override,
            tower_buff_override=tower_buff_override,
            verbose=False,
            allow_legacy_split_otm=False,
            verify_trial_loadout=True,
        )

    # 5. Independent detailed replay
    detail = _independent_replay(
        path,
        season_id=season_id,
        purchase_exp=purchase_exp,
        start_grid_override=start_grid_override,
        starting_food=starting_food,
        playable_days=playable_days,
        tower_buff_override=tower_buff_override,
    )

    # 6. Cross-parity assertions across all three verifiers
    parity_keys = (
        "pure_exp",
        "panel_exp",
        "final_level",
        "food_left",
        "occupied_count",
        "total_otm_food",
        "rollover_food",
        "bagua_day",
        "war_merit_bonus",
        "camp_food",
        "closed_days",
        "purchase_exp",
    )
    for k in parity_keys:
        if detail[k] != solver_rep[k]:
            raise AssertionError(f"Parity mismatch vs verify_solver_route on {k}: {detail[k]} != {solver_rep[k]}")
        if universal_rep is not None and detail[k] != universal_rep[k]:
            raise AssertionError(f"Parity mismatch vs verify_universal_route on {k}: {detail[k]} != {universal_rep[k]}")

    if universal_rep is not None:
        if not universal_rep["trial_loadout_verified"] or universal_rep["teams_over_trial_cap"]:
            raise AssertionError(f"Universal verifier trial cap failure: {universal_rep}")
        if universal_rep["legacy_split_walks"] != 0:
            raise AssertionError(f"Route used legacy split walks: {universal_rep['legacy_split_walks']}")

    report = {
        "ok": True,
        "route_file": str(path),
        "seal": seal,
        "zero_seed_check": zero_seed,
        "universal_verifier_passed": universal_rep is not None,
        "solver_verifier_passed": True,
        "metrics": detail,
    }
    if verbose:
        print(format_audit_report(report), flush=True)
    return report


def format_audit_report(report: dict[str, Any]) -> str:
    """Format a concise, human-readable audit summary."""
    m = report["metrics"]
    seal = report["seal"]
    zs = report["zero_seed_check"]
    stk = m["stacked_buffs"]
    sc = m["scrolls"]
    lines = [
        "=" * 72,
        f"STRICT v4 AUDIT PASSED | S{m['season_id']} (Map {m['map_id']}) | purchase_exp={m['purchase_exp']} "
        f"| start={m['start_tile']} | days={m['closed_days']}/{m['playable_days']}",
        "=" * 72,
        f"Seal Manifest   : {'STRICT_OK' if seal.get('strict_manifest_ok') else ('CORE_OK' if seal.get('core_engine_seal_ok') else 'FAIL')} "
        f"({seal.get('seal_version', 'skipped')}, {seal.get('matched_files', 0)}/{seal.get('checked_files', 0)} files"
        + (f", loader_drift={[x['file'] for x in seal.get('mismatches', [])]}" if seal.get("mismatches") else "")
        + ")",
        f"Verifiers       : verify_universal_route={'PASS' if report['universal_verifier_passed'] else 'N/A(custom)'} "
        f"| verify_solver_route=PASS | independent_replay=PASS",
        f"Zero-Seed Check : {'PASS' if zs['ok'] else 'FAIL'} ({len(zs['scanned_files'])} files, {zs['violation_count']} violations)",
        "-" * 72,
        f"Pure EXP        : {m['pure_exp']:,} (Panel: {m['panel_exp']:,}, Final Lv{m['final_level']})",
        f"Food Left       : {m['food_left']} | Occupied: {m['occupied_count']} | Bagua Day: {m['bagua_day']} "
        f"(Pre-Bagua occ: {m['pre_bagua_occupies']}, tax: {m['pre_bagua_tax_food']}f)",
        f"Rollover Food   : {m['rollover_food']:,} | Camp Food: {m['camp_food']:,} ({m['camps_taken']}/{m['camps_total']})",
        f"War Merit Bonus : +{m['war_merit_bonus']:,} EXP ({m['wm_charges_used']} charges: {m['wm_charges_by_category']})",
        f"Supply Saved    : {m['supply_saved']:,} food ({m['supply_charges_used']} charges: {m['supply_charges_by_category']})",
        f"Stacked Sup+WM  : {stk['actions']} actions -> +{stk['wm_bonus']} WM EXP & {stk['supply_saved']}f Supply saved",
        f"Total OTM Food  : {m['total_otm_food']:,} (D1-24: {m['otm_days_1_24']}, D25+: {m['otm_days_25_end']}) | Phases: {m['otm_by_phase']}",
        f"Scrolls / Swift : scrolls used={sc['used']} (gained={sc['gained']}, left={sc['left']}) | swift_waived_ap={m['swift_waived_ap']}",
        f"Weekly / Patrol : weekly={m['weekly_claimed_total']} ({m['weekly_cycles_claimed']} cycles, {m['weekly_policy']}) "
        f"| patrols={m['patrol']['count']} | trials={m['trial_counts_by_team']} (cap {m['trial_cap']})",
        f"Ornaments       : {m['ornaments']['taken']}/{m['ornaments']['total']} | SHA256: {m['route_sha256'][:16]}",
        "-" * 72,
        "Tile Breakdown:",
    ]
    for k, v in m["tile_breakdown"].items():
        if v["occupied"] > 0 or k.startswith(("type_201_", "type_202_", "type_203_", "type_302_", "type_303_", "type_304_", "type_306_", "type_901_")):
            lines.append(f"  {k:14s}: {v['occupied']:4d} / {v['total']:4d}")
    lines.append("=" * 72)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified Strict v4 Route & Zero-Seed Auditor")
    parser.add_argument("route", nargs="?", help="Path to route .txt file to audit")
    parser.add_argument("--season", type=int, default=25, choices=[23, 24, 25, 26])
    parser.add_argument("--purchase-exp", type=int, default=19000)
    parser.add_argument("--start-grid", type=int, default=None)
    parser.add_argument("--starting-food", type=int, default=None)
    parser.add_argument("--playable-days", type=int, default=None)
    parser.add_argument("--tower-buff-override", type=lambda s: {int(k): v for k, v in json.loads(s).items()}, default=None)
    parser.add_argument("--check-code", nargs="*", default=[], help="Python files to scan for zero-seed/map-agnostic compliance")
    parser.add_argument("--seal-only", action="store_true", help="Only verify SEAL_MANIFEST.json (and --check-code if given)")
    parser.add_argument("--strict-seal", action="store_true", help="Require 100%% SHA-256 match including non-core S26 loader files")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if args.seal_only or args.route is None:
        seal = verify_seal_manifest()
        zs = check_zero_seed_and_map_agnostic(args.check_code) if args.check_code else {"ok": True, "scanned_files": [], "violation_count": 0, "violations": []}
        seal_pass = seal["strict_manifest_ok"] if args.strict_seal else seal["core_engine_seal_ok"]
        out = {"seal": seal, "zero_seed_check": zs, "ok": seal_pass and zs["ok"]}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0 if out["ok"] else 1

    rep = audit_route(
        args.route,
        season_id=args.season,
        purchase_exp=args.purchase_exp,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        playable_days=args.playable_days,
        tower_buff_override=args.tower_buff_override,
        check_seal=True,
        strict_seal=args.strict_seal,
        check_code_paths=args.check_code,
        verbose=True,
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
