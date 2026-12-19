"""Unified structured multi-season configuration loader (`canonical/season_profiles.json`).

Allows S23 (Map 27), S24 (Map 28), S25 (Map 29), and future seasons to share a single,
identical parameter schema:
  - season_info (season_id, map_id, theme, exclusive_ninja, ornament_sets, begin_time, end_time, playable_days)
  - opening_state (start_grid, starting_actions, daily_action_recovery, max_action_storage, starting_scrolls, starting_food_scenarios)
  - movement_and_battle_costs (unoccupied_move_food, owned_path_food_per_step, bagua_food_reduction_percent, ordinary_battle_food_by_level, special_tile_food_costs)
  - exp_and_progression (exp_per_level, team_unlock_levels, weekly_exp_cap, ordinary_base_exp_by_level, merchant_trade_exp, ornament_tile_base_exp, training_first_clear_exp, boss_base_exp_by_tier)
  - bosses (7 boss records: grid_id, level, tier, base_exp, food_cost, drops_teleport_scroll, badge_id, reward_pool_id)
  - watchtowers (6 watchtower records: grid_id, tower_id, level, strategic_buff, steps, effect_value, combat_debuff_id, illuminated_grids)
  - badges (bagua_8, akatsuki_4, konoha_3)
  - camps (coordinates, stages)
  - teleports (pairs)
  - ornaments (12 ornament records: grid_id, item_id, name, reward_pool_id, base_exp)
  - trials (18 trial records: grid_id, level, buff_id, buff_name, buff_desc, buff_rounds, base_exp)
  - training_grounds (3 records)
  - merchants (40 coordinates + trade_exp)
  - stone_tablets (60 coordinates + occupy_food_cost)
  - map_registration (reference_image, width, height, x0, y0, dx, dy, stagger, tile_count, type_counts)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
UNIFIED_PROFILES_PATH = ROOT_DIR / "canonical" / "season_profiles.json"
SEASON_DATA_DIR = ROOT_DIR / "season_data"


@dataclass(frozen=True)
class SeasonProfile:
    season_id: int
    map_id: int
    raw: dict[str, Any]

    @property
    def season_info(self) -> dict[str, Any]:
        return dict(self.raw.get("season_info", {}))

    @property
    def opening_state(self) -> dict[str, Any]:
        return dict(self.raw.get("opening_state", {}))

    @property
    def start_grid(self) -> int | None:
        val = self.opening_state.get("start_grid")
        return int(val) if val is not None else None

    @property
    def movement_and_battle_costs(self) -> dict[str, Any]:
        return dict(self.raw.get("movement_and_battle_costs", {}))

    @property
    def exp_and_progression(self) -> dict[str, Any]:
        return dict(self.raw.get("exp_and_progression", {}))

    @property
    def bosses(self) -> list[dict[str, Any]]:
        return list(self.raw.get("bosses", []))

    @property
    def bosses_by_grid(self) -> dict[int, dict[str, Any]]:
        return {int(b["grid_id"]): dict(b) for b in self.bosses if "grid_id" in b}

    @property
    def watchtowers(self) -> list[dict[str, Any]]:
        return list(self.raw.get("watchtowers", []))

    @property
    def watchtowers_by_grid(self) -> dict[int, dict[str, Any]]:
        return {int(w["grid_id"]): dict(w) for w in self.watchtowers if "grid_id" in w}

    @property
    def badges(self) -> dict[str, Any]:
        return dict(self.raw.get("badges", {}))

    @property
    def camps(self) -> dict[str, Any]:
        return dict(self.raw.get("camps", {}))

    @property
    def teleports(self) -> dict[str, Any]:
        return dict(self.raw.get("teleports", {}))

    @property
    def ornaments(self) -> list[dict[str, Any]]:
        return list(self.raw.get("ornaments", []))

    @property
    def ornaments_by_grid(self) -> dict[int, dict[str, Any]]:
        return {int(o["grid_id"]): dict(o) for o in self.ornaments if "grid_id" in o}

    @property
    def trials(self) -> list[dict[str, Any]]:
        return list(self.raw.get("trials", []))

    @property
    def trials_by_grid(self) -> dict[int, dict[str, Any]]:
        return {int(t["grid_id"]): dict(t) for t in self.trials if "grid_id" in t}

    @property
    def training_grounds(self) -> list[dict[str, Any]]:
        return list(self.raw.get("training_grounds", []))

    @property
    def merchants(self) -> dict[str, Any]:
        return dict(self.raw.get("merchants", {}))

    @property
    def stone_tablets(self) -> dict[str, Any]:
        return dict(self.raw.get("stone_tablets", {}))

    @property
    def map_registration(self) -> dict[str, Any]:
        return dict(self.raw.get("map_registration", {}))


def load_all_season_profiles(
    unified_path: Path | None = None,
) -> dict[int, SeasonProfile]:
    path = UNIFIED_PROFILES_PATH if unified_path is None else Path(unified_path)
    profiles: dict[int, SeasonProfile] = {}
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            for key, prof_dict in (doc.get("seasons") or {}).items():
                if isinstance(prof_dict, dict):
                    sid = int((prof_dict.get("season_info") or {}).get("season_id") or str(key).lstrip("Ss"))
                    mid = int((prof_dict.get("season_info") or {}).get("map_id") or (sid + 4))
                    profiles[sid] = SeasonProfile(season_id=sid, map_id=mid, raw=prof_dict)
        except (OSError, ValueError):
            pass
    return profiles


def load_season_profile(
    season_id: int,
    *,
    unified_path: Path | None = None,
    season_data_root: Path | None = None,
) -> SeasonProfile | None:
    sid = int(season_id)
    per_season_path = (season_data_root or SEASON_DATA_DIR) / f"s{sid}" / "season_profile.json"
    u_path = UNIFIED_PROFILES_PATH if unified_path is None else Path(unified_path)

    # If the per-season file exists and was modified more recently than the unified file, prefer it
    if per_season_path.is_file():
        if not u_path.is_file() or per_season_path.stat().st_mtime > u_path.stat().st_mtime + 0.5:
            try:
                prof_dict = json.loads(per_season_path.read_text(encoding="utf-8"))
                mid = int((prof_dict.get("season_info") or {}).get("map_id") or (sid + 4))
                return SeasonProfile(season_id=sid, map_id=mid, raw=prof_dict)
            except (OSError, ValueError):
                pass

    all_profs = load_all_season_profiles(u_path)
    if sid in all_profs:
        return all_profs[sid]

    if per_season_path.is_file():
        try:
            prof_dict = json.loads(per_season_path.read_text(encoding="utf-8"))
            mid = int((prof_dict.get("season_info") or {}).get("map_id") or (sid + 4))
            return SeasonProfile(season_id=sid, map_id=mid, raw=prof_dict)
        except (OSError, ValueError):
            pass
    return None
