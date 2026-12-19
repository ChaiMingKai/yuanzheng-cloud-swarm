"""Source-backed, strictly isolated archived expedition maps and rule archives.

This module does NOT convert archived maps into S24 ExpeditionData without the
season adapter. Missing season-specific mechanics remain UNKNOWN until they
are explicitly sourced.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from rules_engine.season_profile import SeasonProfile, load_season_profile

ROOT_DIR = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = ROOT_DIR / "canonical" / "season_archive"
SEASON_DATA_DIR = ROOT_DIR / "season_data"
EVIDENCE_DIR = ROOT_DIR / "evidence"
SUPPORTED_ARCHIVES = (23, 25, 26)

# Hex neighbor offsets are the client-derived S24 topology convention.
# Geometry is checked against the game-coordinate grid and the source map rows.
_ODD = (-101, -100, -99, -1, 100, 1)
_EVEN = (-1, -100, 1, 99, 100, 101)


class ArchiveIntegrityError(ValueError):
    """An imported map or season rule violates its sourced contract."""


class UnresolvedSeasonRule(RuntimeError):
    """A transition requires season-specific evidence not yet collected."""


@dataclass(frozen=True)
class ArchiveTile:
    tile_id: int
    level: int | None
    type: int
    args: tuple[int, ...]
    reward_pool_id: int | None
    badge_id: int | None
    buff_id: int | None
    ornament: bool

    @property
    def row(self) -> int:
        return self.tile_id // 100

    @property
    def col(self) -> int:
        return self.tile_id % 100

    @property
    def walkable(self) -> bool:
        return self.type != 101

    @property
    def teleport_destination(self) -> int | None:
        return self.args[0] if self.type == 305 and self.args else None


@dataclass(frozen=True)
class KnownRule:
    value: int | None
    status: str

    @property
    def resolved(self) -> bool:
        return self.value is not None


def _read_optional_json(path: Path) -> Any:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class ArchiveSeason:
    """Read-only archived terrain plus only the rules proven for this season."""

    def __init__(
        self,
        document: dict,
        *,
        season_data_root: Path | None = None,
        evidence_root: Path | None = None,
        unified_profiles_path: Path | None = None,
    ):
        if document.get("schema") != "yz-season-archive-v1":
            raise ArchiveIntegrityError("Unexpected archive schema")
        self.season_id = int(document["season_id"])
        self.map_id = int(document["map_id"])
        if self.season_id not in SUPPORTED_ARCHIVES or self.map_id != self.season_id + 4:
            raise ArchiveIntegrityError("Season/map identity mismatch")
        map_info = dict(document["map"])
        # Normalize S23/S25 6820x5407 reconstructed HD canvas registration to the measured top-face
        # lattice (x0=29, y0=18, dx=113, dy=88, stagger=43; 55 - (172/2 - 48) = 18) if legacy (30, 55) or S24 (76, 48) is present.
        if (map_info.get("width"), map_info.get("height")) == (6820, 5407):
            if (map_info.get("x0"), map_info.get("y0")) in ((30, 55), (76, 48)):
                map_info["x0"] = 29
                map_info["y0"] = 18
        self.map = map_info
        self.season_window = document["season_window"]
        self.playable_days = document["playable_days"]
        self.provenance = document["provenance"]
        self.numeric_rules = document["numeric_rules"]
        expected_days = 97 if self.season_id == 25 else 90
        if self.playable_days.get("value") != expected_days:
            raise ArchiveIntegrityError(f"User-confirmed {expected_days}-day playable boundary changed")
        if self.playable_days.get("status", "").startswith("UNKNOWN"):
            raise ArchiveIntegrityError("Playable boundary must declare provenance")
        if document.get("row_fields") != [
            "grid_id", "level_or_null", "type", "args", "reward_pool_or_null",
            "badge_id_or_null", "buff_id_or_null", "show_ornament"
        ]:
            raise ArchiveIntegrityError("Unexpected row field order")
        tiles = {}
        for r in document["rows"]:
            if len(r) != 8:
                raise ArchiveIntegrityError("Incorrect tile row length")
            tile = ArchiveTile(
                tile_id=int(r[0]), level=None if r[1] is None else int(r[1]),
                type=int(r[2]), args=tuple(int(x) for x in r[3]),
                reward_pool_id=None if r[4] is None else int(r[4]),
                badge_id=None if not r[5] else int(r[5]),
                buff_id=None if not r[6] else int(r[6]),
                ornament=bool(r[7]),
            )
            if not 1 <= tile.row <= 60 or not 1 <= tile.col <= 60:
                raise ArchiveIntegrityError(f"Invalid tile coordinates: {tile.tile_id}")
            if tile.tile_id in tiles:
                raise ArchiveIntegrityError(f"Duplicate tile: {tile.tile_id}")
            tiles[tile.tile_id] = tile
        if len(tiles) != int(self.map["tile_count"]):
            raise ArchiveIntegrityError("Map tile count does not match source")
        for t in tiles.values():
            if t.type == 305 and t.teleport_destination not in tiles:
                raise ArchiveIntegrityError(f"Broken teleport at {t.tile_id}")
        self.tiles: Mapping[int, ArchiveTile] = MappingProxyType(tiles)

        # Load unified structured SeasonProfile (`canonical/season_profiles.json` or `season_data/s{id}/season_profile.json`)
        self.profile: SeasonProfile | None = load_season_profile(
            self.season_id,
            unified_path=unified_profiles_path,
            season_data_root=season_data_root,
        )

        # Explicitly connect the supplemental pure-data layer (`season_data/s23`, `season_data/s25`, `evidence/`)
        # without mutating canonical `numeric_rules` UNKNOWN boundaries.
        sdata_dir = (season_data_root or SEASON_DATA_DIR) / f"s{self.season_id}"
        ev_dir = evidence_root or EVIDENCE_DIR
        raw_td = _read_optional_json(sdata_dir / "tile_details.json")
        if not isinstance(raw_td, dict):
            raw_td = {}
        self.tile_details_meta: dict[str, Any] = dict(raw_td.get("metadata", {}))
        td_map: dict[int, dict[str, Any]] = {}
        for row_dict in raw_td.get("tiles", []):
            if isinstance(row_dict, dict) and "grid_id" in row_dict:
                td_map[int(row_dict["grid_id"])] = row_dict
        self.tile_details: Mapping[int, dict[str, Any]] = MappingProxyType(td_map)

        sp = _read_optional_json(sdata_dir / "special_tiles.json")
        self.special_tiles: dict[str, Any] = sp if isinstance(sp, dict) else {}
        on = _read_optional_json(sdata_dir / "official_notice.json")
        self.official_notice: dict[str, Any] = on if isinstance(on, dict) else {}
        ro = _read_optional_json(sdata_dir / "rule_evidence_overlay.json")
        self.rule_overlay: dict[str, Any] = ro if isinstance(ro, dict) else {}
        wm = _read_optional_json(sdata_dir / "watchtower_mechanics.json")
        self.watchtower_mechanics: dict[str, Any] = wm if isinstance(wm, dict) else {}
        rpe = _read_optional_json(sdata_dir / "reward_pool_exp_evidence.json")
        self.reward_pool_evidence: dict[str, Any] = rpe if isinstance(rpe, dict) else {}
        bcj = _read_optional_json(sdata_dir / "buff_catalog_join.json")
        self.buff_catalog_join: dict[str, Any] = bcj if isinstance(bcj, dict) else {}
        se = _read_optional_json(ev_dir / f"s{self.season_id}_source_evidence.json")
        self.source_evidence: dict[str, Any] = se if isinstance(se, dict) else {}

        # Load verified season static files when present. S23 also has historical
        # video evidence, while S26 uses the live client snapshot and account
        # parameters captured for the current season.
        ver_towers_raw = _read_optional_json(sdata_dir / f"S{self.season_id}_TOWER_GRIDIDS_VERIFIED.json")
        ver_towers_by_center: dict[int, dict[str, Any]] = {}
        if isinstance(ver_towers_raw, list):
            for entry in ver_towers_raw:
                if isinstance(entry, dict) and "center_grid_id" in entry:
                    ver_towers_by_center[int(entry["center_grid_id"])] = entry

        ver_pools_raw = _read_optional_json(sdata_dir / f"S{self.season_id}_REWARD_POOLS_CONFIG_VERIFIED.json")
        self.reward_pools_verified: dict[str, Any] = ver_pools_raw if isinstance(ver_pools_raw, dict) else {}
        pools_by_id: dict[int, dict[str, Any]] = {}
        for p_entry in self.reward_pools_verified.get("pools", []):
            if isinstance(p_entry, dict) and "pool_id" in p_entry:
                pools_by_id[int(p_entry["pool_id"])] = p_entry
        self.reward_pools_by_id: Mapping[int, dict[str, Any]] = MappingProxyType(pools_by_id)

        svr_raw = _read_optional_json(sdata_dir / f"S{self.season_id}_START_AND_VIDEO_RULES.json")
        self.start_and_video_rules: dict[str, Any] = svr_raw if isinstance(svr_raw, dict) else {}

        ver_rewards_raw = _read_optional_json(sdata_dir / f"S{self.season_id}_SPECIAL_REWARDS_REFERENCES.json")
        sr_by_tid: dict[int, dict[str, Any]] = {}
        if isinstance(ver_rewards_raw, list):
            for entry in ver_rewards_raw:
                if isinstance(entry, dict) and "grid_id" in entry:
                    sr_by_tid[int(entry["grid_id"])] = entry
        # Also overlay any boss/ornament records from unified `self.profile`
        if self.profile is not None:
            for b_entry in self.profile.bosses:
                gid = int(b_entry["grid_id"])
                cur = dict(sr_by_tid.get(gid, {"grid_id": gid}))
                if b_entry.get("tier"):
                    cur.setdefault("name", b_entry["tier"])
                if b_entry.get("base_exp") is not None:
                    cur["pool_pass_exp"] = b_entry["base_exp"]
                sr_by_tid[gid] = cur
            for o_entry in self.profile.ornaments:
                gid = int(o_entry["grid_id"])
                cur = dict(sr_by_tid.get(gid, {"grid_id": gid}))
                if o_entry.get("name"):
                    cur["name"] = o_entry["name"]
                if o_entry.get("base_exp") is not None:
                    cur["pool_pass_exp"] = o_entry["base_exp"]
                sr_by_tid[gid] = cur
        self.special_rewards_by_tile: Mapping[int, dict[str, Any]] = MappingProxyType(sr_by_tid)

        wt_by_tid: dict[int, dict[str, Any]] = {}
        for wt in self.watchtower_mechanics.get("towers", []) or self.special_tiles.get("watchtowers", []):
            if isinstance(wt, dict) and "grid_id" in wt:
                gid = int(wt["grid_id"])
                merged = dict(wt)
                if gid in ver_towers_by_center:
                    vt = ver_towers_by_center[gid]
                    merged["watchtower_affected_grid_ids"] = list(vt.get("grid_ids", []))
                    merged["affected_count"] = vt.get("affected_count", len(merged["watchtower_affected_grid_ids"]))
                    merged["excluded_special_or_missing"] = vt.get("excluded_special_or_missing", {})
                    merged["precise_target_gridids_status"] = vt.get("status", "VERIFIED_HISTORICAL_CONFIG")
                wt_by_tid[gid] = merged
        # Overlay any user edits from `self.profile.watchtowers`
        if self.profile is not None:
            for pw in self.profile.watchtowers:
                gid = int(pw["grid_id"])
                merged = dict(wt_by_tid.get(gid, {"grid_id": gid, "row": pw.get("row"), "col": pw.get("col"), "level": pw.get("level")}))
                if pw.get("tower_id") is not None:
                    merged["tower_config_id"] = pw["tower_id"]
                if pw.get("strategic_buff") is not None:
                    merged["watchtower_strategic_gain_name"] = pw["strategic_buff"]
                    if pw.get("strategic_gain_status"):
                        merged["strategic_gain_status"] = pw["strategic_gain_status"]
                if pw.get("steps") is not None:
                    merged["watchtower_gain_step_count"] = pw["steps"]
                if pw.get("illuminated_grids"):
                    merged["watchtower_affected_grid_ids"] = list(pw["illuminated_grids"])
                wt_by_tid[gid] = merged
        self.watchtowers_by_tile: Mapping[int, dict[str, Any]] = MappingProxyType(wt_by_tid)

        wt_targets: dict[int, list[int]] = {}
        for gid, winfo in wt_by_tid.items():
            for tgt in winfo.get("watchtower_affected_grid_ids") or []:
                wt_targets.setdefault(int(tgt), []).append(gid)
        self.watchtower_effect_targets: Mapping[int, tuple[int, ...]] = MappingProxyType(
            {k: tuple(v) for k, v in wt_targets.items()}
        )

    def tile_detail(self, tile_id: int) -> dict[str, Any]:
        tid = int(tile_id)
        d = dict(self.tile_details.get(tid, {}))
        if tid in self.special_rewards_by_tile:
            sr = self.special_rewards_by_tile[tid]
            if sr.get("name"):
                d["special_reward_name"] = sr.get("name")
            if d.get("base_reward_pool_exp") is None and sr.get("pool_pass_exp") is not None:
                d["base_reward_pool_exp"] = sr.get("pool_pass_exp")
                d["base_reward_pool_exp_status"] = sr.get("reward_exp_evidence", "SEASON_PROFILE_VERIFIED")
        rpid = d.get("reward_pool_id")
        if rpid is not None and int(rpid) in self.reward_pools_by_id:
            pinfo = self.reward_pools_by_id[int(rpid)]
            if d.get("base_reward_pool_exp") is None:
                d["base_reward_pool_exp"] = pinfo.get("pass_exp")
            if not d.get("guaranteed_drops"):
                d["guaranteed_drops"] = pinfo.get("guaranteed_drops")
        if tid in self.watchtower_effect_targets and not d.get("affected_by_watchtowers"):
            d["affected_by_watchtowers"] = list(self.watchtower_effect_targets[tid])
        start_grid_info = self.start_and_video_rules.get("first_team_start_grid", {})
        prof_start = self.profile.start_grid if self.profile is not None else None
        if (isinstance(start_grid_info, dict) and start_grid_info.get("value") == tid) or (prof_start == tid):
            d["is_team0_start_grid_inferred"] = True
            d["team0_start_grid_status"] = (
                start_grid_info.get("status")
                if isinstance(start_grid_info, dict) and start_grid_info.get("value") == tid
                else (self.profile.opening_state.get("start_grid_status") if self.profile else "SEASON_PROFILE")
            )
            d["first_day_route"] = (
                start_grid_info.get("first_day_route")
                if isinstance(start_grid_info, dict) and start_grid_info.get("value") == tid
                else (self.profile.opening_state.get("day1_sample_route") if self.profile else [tid])
            )
        return d

    def camp_food_stages(self) -> list[dict[str, Any]]:
        if self.profile is not None and self.profile.camps.get("stages"):
            return list(self.profile.camps["stages"])
        stages = self.official_notice.get("camp_food_stages")
        if isinstance(stages, list) and stages:
            return list(stages)
        v_cfg = self.rule_overlay.get("verified_static_config", {})
        if isinstance(v_cfg, dict) and isinstance(v_cfg.get("camp_food_stages"), list):
            return list(v_cfg["camp_food_stages"])
        return []

    def watchtower_info(self, tile_id: int) -> dict[str, Any] | None:
        info = self.watchtowers_by_tile.get(int(tile_id))
        if info is not None:
            return dict(info)
        td = self.tile_details.get(int(tile_id))
        if td and td.get("type") == 304:
            return dict(td)
        return None

    def rule(self, name: str) -> KnownRule:
        item = self.numeric_rules[name]
        return KnownRule(value=item["value"], status=item["status"])

    @property
    def teleport_map(self) -> dict[int, int]:
        return {t.tile_id: t.teleport_destination
                for t in self.tiles.values() if t.teleport_destination is not None}

    def normal_neighbors(self, tile_id: int, *, walkable_only: bool = False) -> tuple[int, ...]:
        tile = self.tiles[tile_id]
        offsets = _EVEN if tile.col % 2 == 0 else _ODD
        neighbors = []
        for d in offsets:
            dst = tile_id + d
            other = self.tiles.get(dst)
            if other is not None and abs(other.row - tile.row) <= 1 and abs(other.col - tile.col) <= 1:
                if not walkable_only or other.walkable:
                    neighbors.append(dst)
        return tuple(neighbors)

    def next_day_action_bank(self, day: int, known_action_bank: int | None) -> tuple[int, int]:
        """A limited transition: only the independently confirmed action grant.

        No Food, tile capture, badges, events or EXP are changed here.
        Missing starting Action remains unresolved instead of becoming zero.
        """
        if not 1 <= day <= self.playable_days["value"]:
            raise ValueError("Invalid expedition day")
        if day >= self.playable_days["value"]:
            raise UnresolvedSeasonRule(
                f"Day {self.playable_days['value']} closes expedition; no Day {self.playable_days['value'] + 1} action grant"
            )
        if known_action_bank is None:
            raise UnresolvedSeasonRule("Starting Action bank is UNKNOWN; enter an observed value")
        capacity = self.rule("max_action_storage")
        recovery = self.rule("daily_action_recovery")
        if not capacity.resolved or not recovery.resolved:
            raise UnresolvedSeasonRule("Daily Action rules are unresolved")
        if not 0 <= known_action_bank <= capacity.value:
            raise ValueError("Action bank outside the configured bounds")
        return day + 1, min(capacity.value, known_action_bank + recovery.value)

    def settle_occupation(self, tile_id: int) -> None:
        """Fail closed: challenge costs and EXP are not season-verified."""
        if tile_id not in self.tiles:
            raise KeyError(tile_id)
        raise UnresolvedSeasonRule(
            f"S{self.season_id} occupation cost/EXP is UNKNOWN; "
            "do not replay an S24 transition on this map"
        )


def load_archive(season_id: int, directory: Path | str | None = None) -> ArchiveSeason:
    if season_id not in SUPPORTED_ARCHIVES:
        raise ValueError(f"Only seasons {SUPPORTED_ARCHIVES} use the isolated archive loader")
    base_dir = Path(directory) if directory is not None else ARCHIVE_DIR
    path = base_dir / f"season{season_id}.json"
    return ArchiveSeason(json.loads(path.read_text(encoding="utf-8")))
