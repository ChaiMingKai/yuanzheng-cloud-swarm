"""Read-only accessor over the canonical JSON layer."""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CANONICAL_DIR = Path(__file__).resolve().parent.parent / "canonical"


def _load(name: str, base_dir: Path | None = None) -> dict:
    return json.loads(((base_dir or CANONICAL_DIR) / name).read_text(encoding="utf-8"))


class _TileKeyedDict(dict):
    def __init__(self, data: dict, list_key: str):
        super().__init__(data)
        self._tile_map = {
            int(row["tile_id"]): row
            for row in data.get(list_key, ())
            if isinstance(row, dict) and "tile_id" in row
        }

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or key in self._tile_map

    def __getitem__(self, key: object) -> Any:
        if key in self._tile_map and not super().__contains__(key):
            return self._tile_map[key]
        return super().__getitem__(key)

    def get(self, key: object, default: Any = None) -> Any:
        if key in self._tile_map and not super().__contains__(key):
            return self._tile_map[key]
        return super().get(key, default)


@dataclass(frozen=True)
class Tile:
    tile_id: int
    row: int
    col: int
    type: int
    type_name_cn: str
    type_name_en: str
    level: int | None
    walkable: bool
    is_barrier: bool
    args: tuple[int, ...]
    reward_pool_id: int | None
    badge_id: int | None
    buff_id: int | None
    normal_neighbors: tuple[int, ...]
    normal_neighbors_walkable: tuple[int, ...]
    raw: dict = field(repr=False, default_factory=dict)

    @property
    def teleport_destination(self) -> int | None:
        return self.args[0] if self.type == 305 and self.args else None

    @property
    def is_merchant(self) -> bool:
        return self.type == 302

    @property
    def is_training_ground(self) -> bool:
        return self.type == 901

    @property
    def is_watchtower(self) -> bool:
        return self.type == 304

    @property
    def is_boss(self) -> bool:
        return self.type == 202

    @property
    def grade(self) -> int:
        return int(self.level or 0)


@dataclass
class ExpeditionData:
    season: dict
    map: dict
    tile_types: dict
    tiles: dict[int, Tile]
    normal_edges: dict
    teleport_edges: dict
    entities: dict
    bosses: dict
    watchtowers: dict
    food_tents: dict
    medals: dict
    buffs: dict
    levels: dict
    teams: dict
    patrol: dict
    movement_rules: dict
    daily_rules: dict
    weekly_rules: dict
    season_schedule: dict
    economy: dict
    protocol_notes: dict
    unknowns: dict
    user_facts: dict
    knowledge_base: dict
    v10: dict
    strategic_buffs: dict
    solver_policies: dict
    accessory_tiles: dict
    season_objective: dict

    @property
    def season_days(self) -> int:
        return int(self.season.get("duration_days", 90))

    @functools.cached_property
    def neighbors(self) -> dict[int, tuple[int, ...]]:
        return {tid: t.normal_neighbors_walkable for tid, t in self.tiles.items()}

    def neighbors_of(self, tile_id: int) -> tuple[int, ...]:
        tile = self.tiles.get(int(tile_id))
        return tile.normal_neighbors_walkable if tile is not None else ()

    @functools.cached_property
    def teleport_map(self) -> dict[int, int]:
        return {e["source_tile_id"]: e["destination_tile_id"] for e in self.teleport_edges["endpoints"]}

    @functools.cached_property
    def accessory_tile_ids(self) -> frozenset[int]:
        return frozenset(self.accessory_tiles["tile_ids"])

    @functools.cached_property
    def accessory_tile_by_id(self) -> dict[int, dict]:
        return {t["tile_id"]: t for t in self.accessory_tiles["tiles"]}

    @functools.cached_property
    def merchant_tile_ids(self) -> frozenset[int]:
        return frozenset(t.tile_id for t in self.tiles.values() if t.type == 302)

    @functools.cached_property
    def watchtower_by_tile(self) -> dict[int, dict]:
        return {w["tile_id"]: w for w in self.watchtowers["watchtowers"]}

    @functools.cached_property
    def watchtower_effect_targets(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for w in self.watchtowers["watchtowers"]:
            for t in w["affected_tile_ids"]:
                out.setdefault(t, []).append(w["tile_id"])
        return out

    @functools.cached_property
    def boss_by_tile(self) -> dict[int, dict]:
        return {b["tile_id"]: b for b in self.bosses["bosses"]}

    @functools.cached_property
    def camp_by_tile(self) -> dict[int, dict]:
        return {c["tile_id"]: c for c in self.food_tents["camps"]}

    @functools.cached_property
    def medal_by_tile(self) -> dict[int, dict]:
        return {m["tile_id"]: m for m in self.medals["badges"]}

    @functools.cached_property
    def trial_by_tile(self) -> dict[int, dict]:
        return {t["tile_id"]: t for t in self.buffs["trial_tiles"]}

    @functools.cached_property
    def teleport_by_tile(self) -> dict[int, dict]:
        return {e["source_tile_id"]: e for e in self.teleport_edges["endpoints"]}

    @functools.cached_property
    def levels_by_level(self) -> dict[int, dict]:
        return {l["level"]: l for l in self.levels["levels"]}

    @functools.cached_property
    def unknown_ids(self) -> set[str]:
        return {u["id"] for u in self.unknowns["unknowns"]}

    @functools.cached_property
    def closed_unknown_ids(self) -> set[str]:
        return {u["id"] for u in self.unknowns.get("closed_by_v10", [])}

    @functools.cached_property
    def strategic_buff_by_tile(self) -> dict[int, dict]:
        return {m["tile_id"]: {**m, "resolved_tile_id": m["tile_id"]}
                for m in self.strategic_buffs["v12_tower_buff_map"]["mapping"]}

    def strategic_buff_for_tile(self, tile_id: int) -> dict | None:
        return self.strategic_buff_by_tile.get(tile_id)

    def occupy_food_cost(self, tile: Tile) -> dict:
        return self.tile_types["types"][str(tile.type)]["occupy_food_cost"] or {
            "value": None, "status": "UNKNOWN"
        }

    def occupy_action_cost(self, tile: Tile) -> dict:
        return self.tile_types["types"][str(tile.type)]["occupy_action_cost"] or {
            "value": None, "status": "UNKNOWN"
        }

    def level_row(self, level: int) -> dict:
        rows = self.levels_by_level
        if level in rows:
            return rows[level]
        return rows[max(rows)]

    def tile_exp_reward(self, tile: Tile) -> int | None:
        pools = self.economy["tile_reward_pool_contents"]
        entries = pools.get(str(tile.reward_pool_id))
        if not entries:
            return None
        for e in entries:
            if e.get("ItemID") == 20600000:
                return e.get("ItemCount")
        return None


def load_data(directory: Path | str | None = None) -> ExpeditionData:
    base_dir = Path(directory) if directory is not None else CANONICAL_DIR
    tiles_raw = _load("tiles.json", base_dir)
    tiles = {}
    for t in tiles_raw["tiles"]:
        tiles[t["tile_id"]] = Tile(
            tile_id=t["tile_id"],
            row=t["game_coordinate"]["row"],
            col=t["game_coordinate"]["col"],
            type=t["type"],
            type_name_cn=t["type_name_cn"],
            type_name_en=t["type_name_en"],
            level=t.get("level"),
            walkable=t["walkable"],
            is_barrier=t["is_barrier"],
            args=tuple(t.get("args") or ()),
            reward_pool_id=t.get("reward_pool_id"),
            badge_id=t.get("badge_id"),
            buff_id=t.get("buff_id"),
            normal_neighbors=tuple(t["normal_neighbors"]),
            normal_neighbors_walkable=tuple(t["normal_neighbors_walkable"]),
            raw=t,
        )
    return ExpeditionData(
        season=_load("season.json", base_dir),
        map=_load("map.json", base_dir),
        tile_types=_load("tile_types.json", base_dir),
        tiles=tiles,
        normal_edges=_load("normal_edges.json", base_dir),
        teleport_edges=_load("teleport_edges.json", base_dir),
        entities=_load("entities.json", base_dir),
        bosses=_TileKeyedDict(_load("bosses.json", base_dir), "bosses"),
        watchtowers=_TileKeyedDict(_load("watchtowers.json", base_dir), "watchtowers"),
        food_tents=_load("food_tents.json", base_dir),
        medals=_load("medals.json", base_dir),
        buffs=_load("buffs.json", base_dir),
        levels=_load("levels.json", base_dir),
        teams=_load("teams.json", base_dir),
        patrol=_load("patrol.json", base_dir),
        movement_rules=_load("movement_rules.json", base_dir),
        daily_rules=_load("daily_rules.json", base_dir),
        weekly_rules=_load("weekly_rules.json", base_dir),
        season_schedule=_load("season_schedule.json", base_dir),
        economy=_load("economy.json", base_dir),
        protocol_notes=_load("protocol_notes.json", base_dir),
        unknowns=_load("unknowns.json", base_dir),
        user_facts=_load("user_confirmed_facts.json", base_dir),
        knowledge_base=_load("EXPEDITION_KNOWLEDGE_BASE.json", base_dir),
        v10=_load("v10_rule_state.json", base_dir),
        strategic_buffs=_load("strategic_buffs.json", base_dir),
        solver_policies=_load("solver_policies.json", base_dir),
        accessory_tiles=_load("accessory_tiles.json", base_dir),
        season_objective=_load("season_objective.json", base_dir),
    )
