"""The six named Expedition mechanics, and which of them are movement.

    SKIP_BATTLE           combat resolution  -> modelled on OCCUPY
    AUTO_MARCH            batched expansion  -> repeated CONTINUOUS_EXPANSION
    CONTINUOUS_EXPANSION  movement family
    OWN_TERRITORY_MOVE    movement family
    FLYING_RAIJIN         movement family
    FIXED_TELEPORT        movement family

Note (2026-11-27): cross-unoccupied `GRID_JUMP` (跳格子) was 100% disproved via
12 zero-cost live server queries on S25 (Map 29) and permanently removed. The
live server strictly uses pure owned-territory `OWN_TERRITORY_MOVE` (`NinkaiEnseiMapPath`
A* over `grid_bitset`).

`is_movement_family` is the single predicate everything else reads.  It is
`False` for SKIP_BATTLE and AUTO_MARCH by construction, and
`rules_engine.movement.MovementFamily` contains exactly the mechanics for which
it is `True`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Mechanic(str, Enum):
    SKIP_BATTLE = "SKIP_BATTLE"
    AUTO_MARCH = "AUTO_MARCH"
    CONTINUOUS_EXPANSION = "CONTINUOUS_EXPANSION"
    OWN_TERRITORY_MOVE = "OWN_TERRITORY_MOVE"
    FLYING_RAIJIN = "FLYING_RAIJIN"
    FIXED_TELEPORT = "FIXED_TELEPORT"


class MechanicKind(str, Enum):
    """What KIND of decision a mechanic is.  Only `MOVEMENT` reaches the graph."""
    COMBAT_RESOLUTION = "COMBAT_RESOLUTION"
    BATCHED_EXPANSION = "BATCHED_EXPANSION"
    MOVEMENT = "MOVEMENT"


@dataclass(frozen=True)
class MechanicSpec:
    mechanic: Mechanic
    cn: str
    kind: MechanicKind
    what: str
    modelled_as: str
    status: str
    #: the mechanics this one has historically been confused with
    not_to_be_confused_with: tuple[Mechanic, ...] = ()
    #: names this mechanic must never be given (a v14 lesson)
    forbidden_names: tuple[str, ...] = ()
    crosses_movement_components: bool | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_movement_family(self) -> bool:
        return self.kind is MechanicKind.MOVEMENT


MECHANICS: dict[Mechanic, MechanicSpec] = {
    Mechanic.SKIP_BATTLE: MechanicSpec(
        mechanic=Mechanic.SKIP_BATTLE, cn="跳过战斗",
        kind=MechanicKind.COMBAT_RESOLUTION,
        what="resolve the battle of the ONE grid being challenged without entering the "
             "battle scene, when the team's combat power clears the tile's threshold",
        modelled_as="a flag on OCCUPY (RulesEngine.skip_battle_available). No transition "
                    "branches on it: this project ignores combat power and assumes every "
                    "legal battle is winnable, so it is objective-neutral",
        status="CLOSED_CLIENT",
        not_to_be_confused_with=(Mechanic.AUTO_MARCH,),
        forbidden_names=("JUMP", "GRID_JUMP", "SKIP_BATTLE_MOVE", "FRONTIER_JUMP"),
        crosses_movement_components=False,
        notes=("it skips no map grids, alters no path and changes no resource delta under "
               "the winnable-battle assumption",
               "a client PlayerPref (\"NinkaiEnseiSkipBattleKey\") read at battle start")),
    Mechanic.AUTO_MARCH: MechanicSpec(
        mechanic=Mechanic.AUTO_MARCH, cn="自动行军",
        kind=MechanicKind.BATCHED_EXPANSION,
        what="advance N grids along a preset target route, CHALLENGING AND OCCUPYING each "
             "one, bounded by the team's remaining Action",
        modelled_as="repeated CONTINUOUS_EXPANSION + OCCUPY. It is a UI convenience over "
                    "transitions the model already has, so it is not a family of its own",
        status="STRONG_CLIENT_EVIDENCE",
        not_to_be_confused_with=(Mechanic.SKIP_BATTLE,),
        crosses_movement_components=False,
        notes=("it pays every intermediate Challenge cost and earns every intermediate "
               "Rank EXP",)),
    Mechanic.CONTINUOUS_EXPANSION: MechanicSpec(
        mechanic=Mechanic.CONTINUOUS_EXPANSION, cn="逐格扩张",
        kind=MechanicKind.MOVEMENT,
        what="one step from owned ground onto an ADJACENT unoccupied tile",
        modelled_as="MovementFamily.CONTINUOUS_EXPANSION; 50 Food (40 under 八卦)",
        status="CONFIRMED_TEXT",
        crosses_movement_components=False),
    Mechanic.OWN_TERRITORY_MOVE: MechanicSpec(
        mechanic=Mechanic.OWN_TERRITORY_MOVE, cn="己方领地移动",
        kind=MechanicKind.MOVEMENT,
        what="walk from either origin through owned tiles to a frontier tile or owned 305/901",
        modelled_as="MovementFamily.OWN_TERRITORY_MOVE; 10 Food per owned step (8 under "
                    "八卦), plus 50/40 if it ends on unowned ground",
        status="CONFIRMED_TEXT + VIDEO_CONFIRMED + LIVE_SERVER_VERIFIED_2026_11_27",
        crosses_movement_components=False,
        notes=("routes strictly over occupied tiles (NinkaiEnseiMapPath A* over grid_bitset); "
               "never crosses unoccupied ground (confirmed by 12 live server queries, 2026-11-27)",)),
    Mechanic.FLYING_RAIJIN: MechanicSpec(
        mechanic=Mechanic.FLYING_RAIJIN, cn="时空间传送 / 飞雷神",
        kind=MechanicKind.MOVEMENT,
        what="0 Food / 0 Action reposition within the team's physically hex-connected owned "
             "component onto an adjacent frontier tile or a re-enterable owned tile (305/901), "
             "at most 3 per season",
        modelled_as="MovementFamily.FLYING_RAIJIN; consumes one season scroll",
        status="USER_CONFIRMED + VIDEO_CONFIRMED",
        not_to_be_confused_with=(Mechanic.FIXED_TELEPORT,),
        crosses_movement_components=False,
        notes=("it spends a scarce season resource, so it can never be deduplicated against "
               "an ordinary walk that reaches the same tile",
               "cannot cross fixed-teleport portals or unowned gaps",)),
    Mechanic.FIXED_TELEPORT: MechanicSpec(
        mechanic=Mechanic.FIXED_TELEPORT, cn="固定传送",
        kind=MechanicKind.MOVEMENT,
        what="move between the two endpoints of one of the configured teleport pairs",
        modelled_as="MovementFamily.FIXED_TELEPORT; 0 Food / 0 Action, 1 strategic buff count per hop",
        status="VIDEO_CONFIRMED + USER_CONFIRMED",
        not_to_be_confused_with=(Mechanic.FLYING_RAIJIN,),
        crosses_movement_components=True,
        notes=("this is the ONLY mechanic that may cross an ordinary-movement component "
               "boundary via a configured pair",)),
}


def is_movement_family(m: Mechanic) -> bool:
    return MECHANICS[m].is_movement_family


def movement_mechanics() -> tuple[Mechanic, ...]:
    return tuple(m for m, spec in MECHANICS.items() if spec.is_movement_family)


def non_movement_mechanics() -> tuple[Mechanic, ...]:
    return tuple(m for m, spec in MECHANICS.items() if not spec.is_movement_family)


def as_records() -> list[dict]:
    """Serialisable form, for the canonical layer and the reports."""
    out = []
    for m, spec in MECHANICS.items():
        out.append({
            "mechanic": m.value,
            "cn": spec.cn,
            "kind": spec.kind.value,
            "is_movement_family": spec.is_movement_family,
            "what": spec.what,
            "modelled_as": spec.modelled_as,
            "status": spec.status,
            "not_to_be_confused_with": [x.value for x in spec.not_to_be_confused_with],
            "forbidden_names": list(spec.forbidden_names),
            "crosses_movement_components": spec.crosses_movement_components,
            "notes": list(spec.notes),
        })
    return out
