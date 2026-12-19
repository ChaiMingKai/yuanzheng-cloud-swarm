"""Explicit, serializable Expedition state with declared ownership."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any

from .events import DayPhase
from .movement import MovementFamily


class StateOwnership(str, Enum):
    GLOBAL = "GLOBAL"
    TEAM = "TEAM"
    TILE = "TILE"
    SEASON = "SEASON"
    SERVER_DYNAMIC = "SERVER_DYNAMIC"


class ActionKind(str, Enum):
    MOVE = "MOVE"
    OCCUPY = "OCCUPY"
    TRADE = "TRADE"
    TRAIN = "TRAIN"
    TELEPORT = "TELEPORT"
    SCROLL_TELEPORT = "SCROLL_TELEPORT"
    CLAIM_WEEKLY = "CLAIM_WEEKLY"
    PATROL = "PATROL"
    END_DAY = "END_DAY"
    SELECT_TEAM = "SELECT_TEAM"


@dataclass
class StrategicBuff:
    kind: str
    remaining: int
    tower_level: int
    source_tile_id: int | None = None


@dataclass
class TeamState:
    team_id: int
    tile_id: int
    action_times: int
    camp_times: int = 0
    dispose_times: int = 0
    buff_ids: list[int] = field(default_factory=list)
    strategic_buffs: list[StrategicBuff] = field(default_factory=list)
    unlocked: bool = True

    def buff(self, kind: str) -> "StrategicBuff | None":
        for b in self.strategic_buffs:
            if b.kind == kind and b.remaining > 0:
                return b
        return None

    def buff_remaining(self, kind: str) -> int:
        return sum(b.remaining for b in self.strategic_buffs
                   if b.kind == kind and b.remaining > 0)

    @property
    def war_merit(self) -> int:
        return self.buff_remaining("战勋")


@dataclass
class GameState:
    season_id: int = 24
    map_id: int = 28
    day: int = 1
    day_phase: DayPhase = DayPhase.AFTER_DAILY_GRANT
    level: int = 1
    exp: int = 0
    food: int = 0
    conquest_points: int = 0
    badge_essence: int = 0
    supply_coupons: int = 0
    teleport_scrolls: int = 0
    weekly_pool: tuple[int, ...] = ()
    weekly_cycle: int = 0
    weekly_claimed_total: int = 0
    occupied_tiles: set[int] = field(default_factory=set)
    activated_teleport_groups: set[int] = field(default_factory=set)
    collected_badges: set[int] = field(default_factory=set)
    defeated_bosses: set[int] = field(default_factory=set)
    traded_merchants: set[int] = field(default_factory=set)
    training_first_cleared: set[int] = field(default_factory=set)
    training_best_score: dict[int, int] = field(default_factory=dict)
    daily_patrol_flags: int = 0
    patrol_flags: int = 0
    teams: list[TeamState] = field(default_factory=list)
    current_team_id: int = 0
    purchased_exp: int = 0
    log: list[str] = field(default_factory=list)

    @property
    def pure_exp(self) -> int:
        return self.exp - self.purchased_exp

    def team(self, team_id: int) -> TeamState:
        for t in self.teams:
            if t.team_id == team_id:
                return t
        raise KeyError(f"no team {team_id}")

    @property
    def unlocked_team_ids(self) -> tuple[int, ...]:
        return tuple(sorted(t.team_id for t in self.teams if t.unlocked))

    def weekly_exp_remaining(self) -> int:
        return sum(self.weekly_pool)

    @property
    def weekly_items_remaining(self) -> int:
        return len(self.weekly_pool)

    def clone(self) -> "GameState":
        return GameState(
            season_id=self.season_id,
            map_id=self.map_id,
            day=self.day,
            day_phase=self.day_phase,
            level=self.level,
            exp=self.exp,
            food=self.food,
            conquest_points=self.conquest_points,
            badge_essence=self.badge_essence,
            supply_coupons=self.supply_coupons,
            teleport_scrolls=self.teleport_scrolls,
            weekly_pool=tuple(self.weekly_pool),
            weekly_cycle=self.weekly_cycle,
            weekly_claimed_total=self.weekly_claimed_total,
            occupied_tiles=set(self.occupied_tiles),
            activated_teleport_groups=set(self.activated_teleport_groups),
            collected_badges=set(self.collected_badges),
            defeated_bosses=set(self.defeated_bosses),
            traded_merchants=set(self.traded_merchants),
            training_first_cleared=set(self.training_first_cleared),
            training_best_score=dict(self.training_best_score),
            daily_patrol_flags=self.daily_patrol_flags,
            patrol_flags=self.patrol_flags,
            teams=[TeamState(**{**vars(t), "buff_ids": list(t.buff_ids),
                                "strategic_buffs": [StrategicBuff(**vars(b))
                                                    for b in t.strategic_buffs]})
                   for t in self.teams],
            current_team_id=self.current_team_id,
            purchased_exp=self.purchased_exp,
            log=list(self.log),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.purchased_exp == 0:
            d.pop("purchased_exp", None)
        d["day_phase"] = self.day_phase.value
        d["weekly_pool"] = list(self.weekly_pool)
        d["occupied_tiles"] = sorted(self.occupied_tiles)
        d["activated_teleport_groups"] = sorted(self.activated_teleport_groups)
        d["collected_badges"] = sorted(self.collected_badges)
        d["defeated_bosses"] = sorted(self.defeated_bosses)
        d["traded_merchants"] = sorted(self.traded_merchants)
        d["training_first_cleared"] = sorted(self.training_first_cleared)
        return d

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GameState":
        teams = []
        for t in d.get("teams", []):
            t = dict(t)
            t["strategic_buffs"] = [StrategicBuff(**b) for b in t.get("strategic_buffs", [])]
            teams.append(TeamState(**t))
        return cls(
            season_id=d["season_id"], map_id=d["map_id"], day=d["day"],
            day_phase=DayPhase(d.get("day_phase", DayPhase.AFTER_DAILY_GRANT.value)),
            level=d["level"],
            exp=d["exp"], food=d["food"], conquest_points=d.get("conquest_points", 0),
            badge_essence=d.get("badge_essence", 0), supply_coupons=d.get("supply_coupons", 0),
            teleport_scrolls=d.get("teleport_scrolls", 0),
            weekly_pool=tuple(d.get("weekly_pool", ())),
            weekly_cycle=d.get("weekly_cycle", 0),
            weekly_claimed_total=d.get("weekly_claimed_total", 0),
            occupied_tiles=set(d.get("occupied_tiles", [])),
            activated_teleport_groups=set(d.get("activated_teleport_groups", [])),
            collected_badges=set(d.get("collected_badges", [])),
            defeated_bosses=set(d.get("defeated_bosses", [])),
            traded_merchants=set(d.get("traded_merchants", [])),
            training_first_cleared=set(d.get("training_first_cleared", [])),
            training_best_score={int(k): v for k, v in (d.get("training_best_score") or {}).items()},
            daily_patrol_flags=d.get("daily_patrol_flags", 0),
            patrol_flags=d.get("patrol_flags", 0),
            teams=teams, current_team_id=d.get("current_team_id", 0),
            purchased_exp=int(d.get("purchased_exp", 0)),
            log=list(d.get("log", [])),
        )


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    team_id: int = 0
    target_tile_id: int | None = None
    family: MovementFamily | None = None
    amount: int | None = None

    def __str__(self) -> str:
        bits = [f"team={self.team_id}"]
        if self.target_tile_id is not None:
            bits.append(f"tile={self.target_tile_id}")
        if self.family is not None:
            bits.append(self.family.value)
        if self.amount is not None:
            bits.append(f"amount={self.amount}")
        return f"{self.kind.value}({', '.join(bits)})"


OWNERSHIP: dict[str, StateOwnership] = {
    "season_id": StateOwnership.SEASON,
    "map_id": StateOwnership.SEASON,
    "day": StateOwnership.GLOBAL,
    "day_phase": StateOwnership.GLOBAL,
    "level": StateOwnership.GLOBAL,
    "exp": StateOwnership.GLOBAL,
    "food": StateOwnership.GLOBAL,
    "conquest_points": StateOwnership.GLOBAL,
    "badge_essence": StateOwnership.GLOBAL,
    "supply_coupons": StateOwnership.GLOBAL,
    "teleport_scrolls": StateOwnership.GLOBAL,
    "occupied_tiles": StateOwnership.TILE,
    "activated_teleport_groups": StateOwnership.TILE,
    "collected_badges": StateOwnership.GLOBAL,
    "defeated_bosses": StateOwnership.TILE,
    "traded_merchants": StateOwnership.TILE,
    "training_first_cleared": StateOwnership.TILE,
    "training_best_score": StateOwnership.TILE,
    "weekly_pool": StateOwnership.GLOBAL,
    "weekly_cycle": StateOwnership.GLOBAL,
    "weekly_claimed_total": StateOwnership.GLOBAL,
    "daily_patrol_flags": StateOwnership.GLOBAL,
    "patrol_flags": StateOwnership.GLOBAL,
    "teams": StateOwnership.TEAM,
    "current_team_id": StateOwnership.GLOBAL,
    "purchased_exp": StateOwnership.GLOBAL,
}
