"""Pluggable movement and repositioning transitions."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Protocol

from .policy import FixedTeleportPolicy, STRONG_CLIENT_EVIDENCE

CONFIRMED_TEXT = "CONFIRMED_TEXT"
CONFIRMED_CLIENT_CODE = "CONFIRMED_CLIENT_CODE"
USER_CONFIRMED = "USER_CONFIRMED"
STRONG_CLIENT_STRUCTURE = "STRONG_CLIENT_STRUCTURE"
SERVER_AUTHORITATIVE = "SERVER_AUTHORITATIVE"
SERVER_ONLY = "SERVER_ONLY"

_REACHABLE_CACHE: dict[tuple, dict[int, list[int]]] = {}


def clear_reachable_cache() -> None:
    """Clear the cached owned-territory reachability map."""
    _REACHABLE_CACHE.clear()


class MovementFamily(str, Enum):
    CONTINUOUS_EXPANSION = "CONTINUOUS_EXPANSION"
    OWN_TERRITORY_MOVE = "OWN_TERRITORY_MOVE"
    FLYING_RAIJIN = "FLYING_RAIJIN"
    FIXED_TELEPORT = "FIXED_TELEPORT"


class Legality(str, Enum):
    LEGAL = "LEGAL"
    ILLEGAL = "ILLEGAL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class MovementOffer:
    family: MovementFamily
    team_id: int
    source_tile_id: int
    dest_tile_id: int
    legality: Legality
    food_delta: int | None
    action_delta: int | None
    occupied_delta: frozenset[int]
    rank_exp_delta: int | None
    strategic_buff_delta: dict[str, int]
    confidence: str
    provenance: tuple[str, ...] = ()
    path: tuple[int, ...] = ()
    unknown_ids: tuple[str, ...] = ()
    note: str = ""

    @property
    def steps(self) -> int:
        return max(len(self.path) - 1, 0)

    @property
    def fully_priced(self) -> bool:
        return (self.legality is Legality.LEGAL
                and self.food_delta is not None
                and self.action_delta is not None)

    @property
    def spends_scarce_resource(self) -> bool:
        return self.family in (MovementFamily.FLYING_RAIJIN, MovementFamily.FIXED_TELEPORT)

    @property
    def pure_reposition(self) -> bool:
        return (self.legality is Legality.LEGAL
                and not self.spends_scarce_resource
                and self.food_delta is not None
                and not self.action_delta
                and not self.strategic_buff_delta
                and not self.occupied_delta
                and not self.rank_exp_delta)


@dataclass(frozen=True)
class MovementContext:
    team_id: int
    position: int
    occupied: frozenset[int]
    food: int
    action_times: int
    teleport_scrolls: int
    activated_teleport_groups: frozenset[int]
    neighbours: Callable[[int], Iterable[int]]
    walkable: Callable[[int], bool]
    teleport_pairs: dict[int, int]
    distance: Callable[[int, int], int]
    move_food_unoccupied: int
    move_food_occupied: int
    bagua: bool
    component_of: Callable[[int], int | None]
    path_steps: Callable[[int, int], int | None]
    tile_type: Callable[[int], int | None]
    cache_scope: object = None

    def same_component(self, a: int, b: int) -> bool:
        ca, cb = self.component_of(a), self.component_of(b)
        return ca is not None and ca == cb

    def frontier(self) -> set[int]:
        out: set[int] = set()
        for tid in self.occupied:
            for n in self.neighbours(tid):
                if n not in self.occupied:
                    out.add(n)
        return out

    def flying_destinations(self) -> set[int]:
        if self.position not in self.occupied:
            return set()
        return legal_flying_destinations(
            occupied=self.occupied, neighbours=self.neighbours,
            walkable=self.walkable, teleport_pairs=self.teleport_pairs,
            tile_type=self.tile_type, source=self.position, reachable_occupied=self.owned_reachable())

    def owned_reachable(self) -> dict[int, list[int]]:
        scope = self.cache_scope if self.cache_scope is not None else (
            id(self.neighbours), tuple(self.neighbours(self.position))
        )
        key = (scope, self.position, self.occupied)
        cached = _REACHABLE_CACHE.get(key)
        if cached is not None:
            return cached
        if len(_REACHABLE_CACHE) > 50000:
            _REACHABLE_CACHE.clear()
        # A frontier origin can enter the owned component. Only subsequent
        # steps must be occupied, until the provider adds a final frontier step.
        start = self.position
        seen: dict[int, list[int]] = {start: [start]}
        queue = deque([start])
        while queue:
            tid = queue.popleft()
            for n in self.neighbours(tid):
                if n in seen or n not in self.occupied:
                    continue
                seen[n] = seen[tid] + [n]
                queue.append(n)
        _REACHABLE_CACHE[key] = seen
        return seen


class MovementTransitionProvider(Protocol):
    family: MovementFamily
    confidence: str

    def offers(self, ctx: MovementContext) -> Iterable[MovementOffer]:
        ...


@dataclass(frozen=True)
class ContinuousExpansionProvider:
    family: MovementFamily = MovementFamily.CONTINUOUS_EXPANSION
    confidence: str = f"{CONFIRMED_TEXT} + {USER_CONFIRMED} / {SERVER_AUTHORITATIVE}"
    bagua: bool = False

    def offers(self, ctx: MovementContext) -> Iterable[MovementOffer]:
        if ctx.position not in ctx.occupied:
            return
        for n in ctx.neighbours(ctx.position):
            if n in ctx.occupied or not ctx.walkable(n):
                continue
            yield MovementOffer(
                family=self.family, team_id=ctx.team_id,
                source_tile_id=ctx.position, dest_tile_id=n,
                legality=Legality.LEGAL,
                food_delta=ctx.move_food_unoccupied,
                action_delta=0,
                occupied_delta=frozenset(),
                rank_exp_delta=0,
                strategic_buff_delta={},
                confidence=self.confidence,
                provenance=("RuleConfig 270 移动至未占领的地块需要消耗50粮草",
                            "v13 36.D user live reading"),
                path=(ctx.position, n),
                note="逐格扩张：踏入前线格（占领另计）",
            )


@dataclass(frozen=True)
class OwnTerritoryMoveProvider:
    family: MovementFamily = MovementFamily.OWN_TERRITORY_MOVE
    confidence: str = f"{CONFIRMED_TEXT} + {USER_CONFIRMED} / {SERVER_AUTHORITATIVE} (v14 CLOSED)"
    bagua: bool = False
    allow_final_frontier_step: bool = True

    def offers(self, ctx: MovementContext) -> Iterable[MovementOffer]:
        reach = ctx.owned_reachable()
        prov = ("RuleConfig 270 在已占领的地块上每移动一格需要消耗10粮草 (v14 37.B, CLOSED)",
                "NinkaiEnseiGridInfoDialog.onConfirmClick 移动路线上有已占领的地块，是否确认移动？",
                "NinkaiEnseiMapPath A* over NinkaiEnsei.grid_bitset",
                "live Move Cost samples 40/56/64/88/96 fitting 40 + 8n under 八卦")
        for dest, path in reach.items():
            if dest == ctx.position:
                continue
            if not reusable_when_occupied(
                dest, teleport_pairs=ctx.teleport_pairs, tile_type=ctx.tile_type
            ):
                continue
            steps = len(path) - 1
            yield MovementOffer(
                family=self.family, team_id=ctx.team_id,
                source_tile_id=ctx.position, dest_tile_id=dest,
                legality=Legality.LEGAL,
                food_delta=ctx.move_food_occupied * steps,
                action_delta=0,
                occupied_delta=frozenset(),
                rank_exp_delta=0,
                strategic_buff_delta={},
                confidence=self.confidence,
                provenance=prov,
                path=tuple(path),
                note=f"己方领地内移动 {steps} 步至可重入地块（不产生经验、不消耗行动）",
            )
        if not self.allow_final_frontier_step:
            return
        best_frontier: dict[int, tuple[int, list[int]]] = {}
        for tid, path in reach.items():
            if tid not in ctx.occupied:
                continue
            for n in ctx.neighbours(tid):
                if n == ctx.position or n in ctx.occupied or not ctx.walkable(n):
                    continue
                steps = len(path) - 1
                if steps < 1:
                    continue
                if n not in best_frontier or steps < best_frontier[n][0]:
                    best_frontier[n] = (steps, path)
        for n, (steps, path) in best_frontier.items():
            yield MovementOffer(
                family=self.family, team_id=ctx.team_id,
                source_tile_id=ctx.position, dest_tile_id=n,
                legality=Legality.LEGAL,
                food_delta=ctx.move_food_occupied * steps + ctx.move_food_unoccupied,
                action_delta=0,
                occupied_delta=frozenset(),
                rank_exp_delta=0,
                strategic_buff_delta={},
                confidence=self.confidence,
                provenance=prov,
                path=tuple(path) + (n,),
                note=f"己方领地内移动 {steps} 步后踏入前线格",
            )


TELEPORT_TILE_TYPE = 305
TRAINING_TILE_TYPE = 901
REUSABLE_OCCUPIED_TILE_TYPES = frozenset({TELEPORT_TILE_TYPE, TRAINING_TILE_TYPE})


def reusable_when_occupied(tile_id: int, *, teleport_pairs: dict[int, int],
                           tile_type: Callable[[int], int | None]) -> bool:
    return tile_type(tile_id) in REUSABLE_OCCUPIED_TILE_TYPES


ORDINARY_TILE_TYPE = 201


def is_reentry_destination(tile_id: int, *, occupied: frozenset[int] | set[int],
                           tile_type: Callable[[int], int | None]) -> bool:
    if tile_id not in occupied:
        return True
    return tile_type(tile_id) in REUSABLE_OCCUPIED_TILE_TYPES


def derive_activated_teleport_groups(occupied: frozenset[int] | set[int],
                                     teleport_pairs: dict[int, int]) -> set[int]:
    return {min(t, other) for t, other in teleport_pairs.items()
            if t in occupied and other in occupied}


def legal_flying_destinations(*, occupied: frozenset[int] | set[int],
                              neighbours: Callable[[int], Iterable[int]],
                              walkable: Callable[[int], bool],
                              teleport_pairs: dict[int, int],
                              tile_type: Callable[[int], int | None],
                              source: int | None = None,
                              reachable_occupied: Iterable[int] | None = None) -> set[int]:
    """Legal Flying Raijin destinations over physically hex-connected owned tiles.

    Live S24 Day 10/15/20 footage and S25 live probes confirm Flying Raijin
    (`operate=3` with `use_free_move=true`) cannot cross fixed-teleport portals
    or unowned gaps: the acting team must stand on an occupied tile and the
    destination must connect strictly via hex-adjacent occupied tiles
    (`reachable_occupied` or BFS from `source`), landing either on an adjacent
    unoccupied walkable frontier tile or on a re-enterable owned tile (305/901)
    inside that same connected owned component.
    """
    if source not in occupied:
        return set()
    if reachable_occupied is not None:
        owned_scope: Iterable[int] = (tid for tid in reachable_occupied if tid in occupied)
    else:
        seen: set[int] = {source}
        queue = deque([source])
        while queue:
            tid = queue.popleft()
            for n in neighbours(tid):
                if n in seen or n not in occupied:
                    continue
                seen.add(n)
                queue.append(n)
        owned_scope = seen
    out: set[int] = set()
    for tid in owned_scope:
        for n in neighbours(tid):
            if n not in occupied and walkable(n):
                out.add(n)
        if walkable(tid) and reusable_when_occupied(
                tid, teleport_pairs=teleport_pairs, tile_type=tile_type):
            out.add(tid)
    out.discard(source)
    return out


@dataclass(frozen=True)
class FlyingRaijinProvider:
    family: MovementFamily = MovementFamily.FLYING_RAIJIN
    confidence: str = f"{USER_CONFIRMED} + VIDEO_CONFIRMED (S24 D10/D15/D20, S25)"

    def offers(self, ctx: MovementContext) -> Iterable[MovementOffer]:
        if ctx.teleport_scrolls <= 0 or ctx.position not in ctx.occupied:
            return
        for dest in sorted(ctx.flying_destinations()):
            if not ctx.walkable(dest) or dest == ctx.position:
                continue
            yield MovementOffer(
                family=self.family, team_id=ctx.team_id,
                source_tile_id=ctx.position, dest_tile_id=dest,
                legality=Legality.LEGAL,
                food_delta=0,
                action_delta=0,
                occupied_delta=frozenset(),
                rank_exp_delta=0,
                strategic_buff_delta={},
                confidence=self.confidence,
                provenance=("v13 36.B Flying Raijin closed",
                            "NinkaiEnseiController.timeSpaceDeliveryReq use_free_move",
                            "S24 D10/D15/D20 live video: strictly owned-connected path, no cross-portal flight"),
                path=(ctx.position, dest),
                note="飞雷神：0 粮草 / 0 行动 / 0 增益次数；仅沿真实联通已占领区移动（不可跨传送点），不占领、不给该格经验"
                     + ("（该格已占领，可再次进入）" if dest in ctx.occupied else ""),
            )


@dataclass(frozen=True)
class FixedTeleportProvider:
    family: MovementFamily = MovementFamily.FIXED_TELEPORT
    confidence: str = USER_CONFIRMED
    policy: FixedTeleportPolicy = field(default_factory=FixedTeleportPolicy)

    def offers(self, ctx: MovementContext) -> Iterable[MovementOffer]:
        dest = ctx.teleport_pairs.get(ctx.position)
        if dest is None:
            return
        group = min(ctx.position, dest)
        activated = group in ctx.activated_teleport_groups
        p = self.policy
        if activated:
            resolved = p.action_cost_after_activation is not None and p.strategic_buff_counts_consumed is not None
            yield MovementOffer(
                family=self.family, team_id=ctx.team_id,
                source_tile_id=ctx.position, dest_tile_id=dest,
                legality=Legality.LEGAL if resolved else Legality.UNKNOWN,
                food_delta=0,
                action_delta=p.action_cost_after_activation,
                occupied_delta=frozenset(),
                rank_exp_delta=0,
                strategic_buff_delta=({} if not p.strategic_buff_counts_consumed
                                      else {"*": p.strategic_buff_counts_consumed}),
                confidence=f"{STRONG_CLIENT_EVIDENCE} / {SERVER_AUTHORITATIVE}",
                provenance=("v13 36.A: an already-activated pair costs 0 Action",
                            "client replaces state wholesale from the operate=4 response",
                            "every actual hop consumes 1 active strategic buff count"),
                path=(ctx.position, dest),
                unknown_ids=() if resolved else ("UNK-TELEPORT-STATE-TRANSITION",),
                note="固定传送（已激活）",
            )
            return
        if p.first_use_resolved:
            yield MovementOffer(
                family=self.family, team_id=ctx.team_id,
                source_tile_id=ctx.position, dest_tile_id=dest,
                legality=Legality.LEGAL,
                food_delta=0,
                action_delta=p.action_cost_after_activation,
                occupied_delta=frozenset(
                    x for x, on in ((ctx.position, p.activates_near_endpoint_as_occupied),
                                    (dest, p.activates_remote_endpoint_as_occupied)) if on and x not in ctx.occupied),
                rank_exp_delta=p.remote_endpoint_rank_exp,
                strategic_buff_delta=({} if not p.strategic_buff_counts_consumed
                                      else {"*": p.strategic_buff_counts_consumed}),
                confidence=p.confidence,
                provenance=("First hop activates the pair and consumes one strategic charge per kind.",),
                path=(ctx.position, dest),
                note="Fixed teleport activation",
            )
            return
        yield MovementOffer(
            family=self.family, team_id=ctx.team_id,
            source_tile_id=ctx.position, dest_tile_id=dest,
            legality=Legality.UNKNOWN,
            food_delta=None, action_delta=None,
            occupied_delta=frozenset(
                {dest} if p.activates_remote_endpoint_as_occupied else ()),
            rank_exp_delta=None,
            strategic_buff_delta={},
            confidence=SERVER_ONLY,
            provenance=("v13 36.A / 36.E P0-3: SERVER_ONLY, further Lua grep has no value",
                        "USER-CONFIRMED: activating a pair opens it and occupies B"),
            path=(ctx.position, dest),
            unknown_ids=("UNK-TELEPORT-STATE-TRANSITION",),
            note="固定传送首次激活（对端自动占领）：" + "；".join(p.open_questions()),
        )


@dataclass(frozen=True)
class MovementModel:
    providers: tuple[MovementTransitionProvider, ...]
    label: str = "OWN_TERRITORY_STANDARD"

    def families(self) -> tuple[MovementFamily, ...]:
        return tuple(p.family for p in self.providers)

    def has(self, family: MovementFamily) -> bool:
        return family in self.families()

    def offers(self, ctx: MovementContext) -> list[MovementOffer]:
        out: list[MovementOffer] = []
        for p in self.providers:
            out.extend(p.offers(ctx))
        return out

    def legal_offers(self, ctx: MovementContext) -> list[MovementOffer]:
        return [o for o in self.offers(ctx) if o.legality is Legality.LEGAL]

    def unresolved_offers(self, ctx: MovementContext) -> list[MovementOffer]:
        return [o for o in self.offers(ctx) if o.legality is Legality.UNKNOWN]

    def confidence_notes(self) -> dict[str, str]:
        return {p.family.value: p.confidence for p in self.providers}


def default_movement_model(*, bagua: bool = False,
                           fixed_teleport: FixedTeleportPolicy | None = None,
                           own_territory_move: bool = True) -> MovementModel:
    providers: list[MovementTransitionProvider] = [ContinuousExpansionProvider(bagua=bagua)]
    if own_territory_move:
        providers.append(OwnTerritoryMoveProvider(bagua=bagua))
    providers.append(FlyingRaijinProvider())
    providers.append(FixedTeleportProvider(policy=fixed_teleport or FixedTeleportPolicy()))
    label = ("OWN_TERRITORY_STANDARD" if own_territory_move
             else "NO_OWN_TERRITORY_MOVE_RETIRED_V13_READING")
    return MovementModel(tuple(providers), label=label)
