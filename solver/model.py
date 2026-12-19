"""Immutable map, economy, progression, and rule tables derived from `RulesEngine`.

Zero hardcoded map coordinates, camp stage counts, portal limits, or season
branches. Supports both official seasons (S23-S26+) and arbitrary synthetic
`ExpeditionData` / `RulesEngine` instances for exact oracle torture testing.
"""
from __future__ import annotations

import builtins
from copy import deepcopy
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from rules_engine import (
    POLICY_OPTIMISTIC_100,
    RULES_ENGINE_SEAL_VERSION,
    ExpeditionData,
    RulesEngine,
    WeeklyRewardPlan,
)
from rules_engine.engine import SUPPLY, SWIFT, WAR_MERIT
from rules_engine.movement import (
    ORDINARY_TILE_TYPE,
    REUSABLE_OCCUPIED_TILE_TYPES,
    TELEPORT_TILE_TYPE,
    TRAINING_TILE_TYPE,
)
from rules_engine.policy import (
    BuffAcquisitionOrder,
    SwiftZeroPolicy,
    TradeReleveling,
)
from rules_engine.season_adapter import (
    load_season_expedition_data,
    season_rule_policy,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

# Canonical tile type protocol codes aligned with `rules_engine`
TILE_BARRIER: int = 101
TILE_BATTLE: int = ORDINARY_TILE_TYPE
TILE_BOSS: int = 202
TILE_TRIAL: int = 203
TILE_MERCHANT: int = 302
TILE_TABLET: int = 303
TILE_WATCHTOWER: int = 304
TILE_PORTAL: int = TELEPORT_TILE_TYPE
TILE_CAMP: int = 306
TILE_TRAINING: int = TRAINING_TILE_TYPE
REUSABLE_TILE_TYPES: frozenset[int] = REUSABLE_OCCUPIED_TILE_TYPES

# Canonical strategic buff codes aligned with `rules_engine.engine`
BUFF_SWIFT_CN: str = SWIFT
BUFF_SUPPLY_CN: str = SUPPLY
BUFF_WAR_MERIT_CN: str = WAR_MERIT
BUFF_IDX_TO_CN: tuple[str, ...] = (BUFF_SWIFT_CN, BUFF_SUPPLY_CN, BUFF_WAR_MERIT_CN)
BUFF_CN_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(BUFF_IDX_TO_CN)}
BUFF_KIND_SWIFT: int = BUFF_CN_TO_IDX[BUFF_SWIFT_CN]
BUFF_KIND_SUPPLY: int = BUFF_CN_TO_IDX[BUFF_SUPPLY_CN]
BUFF_KIND_WAR_MERIT: int = BUFF_CN_TO_IDX[BUFF_WAR_MERIT_CN]
NUM_STRATEGIC_BUFF_KINDS: int = len(BUFF_IDX_TO_CN)

PERCENT_BASE: int = 100
PATROL_UNLOCK_MIN_OCCUPIED: int = 5

_CONFIRMED_PLAYABLE_RE = re.compile(r"USER_CONFIRMED_(\d+)_PLAYABLE_DAYS")
_BLOCKED_DIR_PARTS = frozenset({"routes", "results", "solver_outputs", "simulator_runs"})


class StrictZeroSeedGuard:
    """Runtime file-open guard blocking reads of any saved or output `.txt` routes."""

    def __init__(
        self,
        out_dir: Path | str | None = None,
        *,
        allow_read_paths: Iterable[Path | str] = (),
    ) -> None:
        self.out_dir = Path(out_dir).resolve() if out_dir is not None else None
        self.allowed_reads = frozenset(Path(p).resolve() for p in allow_read_paths)
        self._orig_builtins_open = builtins.open
        self._orig_io_open = io.open

    def _check(self, file: Any, mode: str) -> None:
        is_write = any(ch in mode for ch in ("w", "a", "x", "+"))
        if is_write and "r" not in mode:
            return
        if isinstance(file, int):
            return
        try:
            resolved = Path(file).resolve()
        except (OSError, TypeError, ValueError):
            return
        if resolved in self.allowed_reads:
            return
        if resolved.suffix.lower() == ".txt":
            raise PermissionError(
                f"StrictZeroSeedGuard blocked reading route text file: {resolved}"
            )
        if any(part in _BLOCKED_DIR_PARTS for part in resolved.parts):
            if self.out_dir is not None and resolved == self.out_dir:
                return
            raise PermissionError(
                f"StrictZeroSeedGuard blocked reading protected artifact path: {resolved}"
            )

    def __enter__(self) -> StrictZeroSeedGuard:
        orig_b = self._orig_builtins_open
        orig_i = self._orig_io_open
        check = self._check

        def guarded_builtins_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            check(file, mode)
            return orig_b(file, mode, *args, **kwargs)

        def guarded_io_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            check(file, mode)
            return orig_i(file, mode, *args, **kwargs)

        builtins.open = guarded_builtins_open  # type: ignore[assignment]
        io.open = guarded_io_open  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        builtins.open = self._orig_builtins_open  # type: ignore[assignment]
        io.open = self._orig_io_open  # type: ignore[assignment]


def resolve_playable_days(
    season_id: int,
    data: ExpeditionData | None = None,
    playable_days: int | None = None,
) -> tuple[int, int]:
    """Return `(playable_days, calendar_window_days)` dynamically from season metadata."""
    if data is None:
        data = load_season_expedition_data(season_id)
    season_meta = data.season
    calendar_days = int(season_meta.get("calendar_window_days") or season_meta["duration_days"])
    if playable_days is not None:
        resolved = int(playable_days)
        if resolved < 1:
            raise ValueError(f"playable_days must be >= 1, got {resolved}")
        return resolved, calendar_days

    status_path = ROOT_DIR / "season_data" / f"s{int(season_id)}" / f"S{int(season_id)}_STATUS.json"
    if status_path.is_file():
        try:
            status_doc = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status_doc = {}
        if isinstance(status_doc, dict):
            if isinstance(status_doc.get("playable_days"), int):
                return int(status_doc["playable_days"]), calendar_days
            sdf = status_doc.get("server_dynamic_fields", {})
            if isinstance(sdf, dict):
                if isinstance(sdf.get("playable_days"), int):
                    return int(sdf["playable_days"]), calendar_days
                for val in sdf.values():
                    match = _CONFIRMED_PLAYABLE_RE.search(str(val))
                    if match:
                        return int(match.group(1)), calendar_days
    return calendar_days, calendar_days


def make_solver_engine(
    season_id: int,
    *,
    playable_days: int | None = None,
    start_grid_override: int | None = None,
    starting_food: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
    weekly_plan: WeeklyRewardPlan = POLICY_OPTIMISTIC_100,
) -> RulesEngine:
    """Build a sealed `RulesEngine` respecting explicit scenario overrides."""
    RulesEngine.clear_movement_caches()
    data = load_season_expedition_data(
        season_id,
        start_grid_override=start_grid_override,
        tower_buff_override=tower_buff_override,
    )
    p_days, cal_days = resolve_playable_days(season_id, data, playable_days=playable_days)
    if starting_food is not None:
        if starting_food < 0:
            raise ValueError(f"starting_food must be >= 0, got {starting_food}")
        data.levels = deepcopy(data.levels)
        data.levels["initial_state_day1"]["starting_food"]["value"] = int(starting_food)
    data.season["calendar_window_days"] = cal_days
    data.season["playable_days"] = p_days
    data.season["duration_days"] = p_days
    pol, _ = season_rule_policy(season_id)
    eng = RulesEngine(data, policy=pol, weekly_plan=weekly_plan)
    return eng


def scenario_snapshot(eng: RulesEngine, purchase_exp: int) -> dict[str, Any]:
    """JSON-serializable fingerprint of opening parameters and strategic rules."""
    start = eng.initial_state()
    pol = eng.policy.fixed_teleport
    towers: dict[str, list[Any]] = {}
    for tile_id in sorted(eng.data.watchtower_by_tile):
        grant = eng.data.strategic_buff_for_tile(tile_id)
        if grant is not None:
            towers[str(tile_id)] = [grant["buff"], int(grant["count"])]
    return {
        "engine_seal": RULES_ENGINE_SEAL_VERSION,
        "season_id": int(eng.data.season["season_id"]),
        "map_id": int(eng.data.map["map_id"]),
        "start_tile": int(start.team(0).tile_id),
        "initial_food": int(start.food),
        "purchase_exp": int(purchase_exp),
        "days": int(eng.season_days),
        "weekly_exp": int(eng.weekly_plan.total),
        "weekly_policy": str(eng.weekly_plan.policy),
        "towers": towers,
        "merit_percent": int(eng._war_merit_percent),
        "supply_modifier": float(eng._supply_challenge),
        "portal": {
            "near": pol.activates_near_endpoint_as_occupied,
            "remote": pol.activates_remote_endpoint_as_occupied,
            "charges": pol.strategic_buff_counts_consumed,
        },
    }


@dataclass
class RouteCandidate:
    """Canonical in-memory route representation exchanged across solver modules."""

    lines: list[str]
    pure_exp: int
    food_left: int
    total_otm: int
    occupied_count: int
    closed_days: int
    bagua_day: int | None = None
    camp_food: int = 0
    war_merit_bonus: int = 0
    tag: str = "init"

    @property
    def rank_key(self) -> tuple[int, int, int]:
        """Primary objective `pure_exp`, tie-broken by `food_left` then `-total_otm`."""
        return (self.pure_exp, self.food_left, -self.total_otm)


@dataclass(frozen=True)
class CampStageWindow:
    """Contiguous day interval `[day_start, day_end]` sharing identical camp food."""

    stage_index: int
    day_start: int
    day_end: int
    food: int


@dataclass(frozen=True)
class WatchtowerSpec:
    """Static strategic buff grant specification for a single watchtower tile."""

    tile_idx: int
    tile_id: int
    tower_level: int
    buff_kind: int
    buff_name: str
    charges: int


@dataclass(frozen=True)
class ScenarioSpec:
    """Complete scenario specification for either official seasons or synthetic maps."""

    season_id: int
    purchase_exp: int = 0
    playable_days: int | None = None
    start_grid_override: int | None = None
    starting_food: int | None = None
    tower_buff_override: dict[int, str] | None = None
    weekly_plan: WeeklyRewardPlan = POLICY_OPTIMISTIC_100
    engine_override: RulesEngine | None = field(default=None, repr=False, compare=False)

    def build_engine(self) -> RulesEngine:
        if self.engine_override is not None:
            return self.engine_override
        return make_solver_engine(
            self.season_id,
            playable_days=self.playable_days,
            start_grid_override=self.start_grid_override,
            starting_food=self.starting_food,
            tower_buff_override=self.tower_buff_override,
            weekly_plan=self.weekly_plan,
        )

    def options_dict(self) -> dict[str, Any]:
        return {
            "playable_days": self.playable_days,
            "start_grid_override": self.start_grid_override,
            "starting_food": self.starting_food,
            "tower_buff_override": dict(self.tower_buff_override) if self.tower_buff_override else None,
        }


@dataclass(frozen=True)
class SeasonModel:
    """Immutable dense-indexed static tables derived strictly from `RulesEngine`."""

    eng: RulesEngine = field(repr=False)
    scenario: ScenarioSpec
    season_id: int
    map_id: int
    season_days: int
    purchase_exp: int

    # Dense walkable tile indexing (`0 .. num_tiles - 1`)
    num_tiles: int
    unreachable_hops: int
    idx_to_tile: tuple[int, ...]
    tile_to_idx: dict[int, int] = field(repr=False)
    start_idx: int
    start_tile: int

    # Per-walkable-tile static attributes
    tile_type: tuple[int, ...] = field(repr=False)
    tile_level: tuple[int, ...] = field(repr=False)
    adj_indices: tuple[tuple[int, ...], ...] = field(repr=False)
    component_id: tuple[int, ...] = field(repr=False)
    num_components: int
    ap_cost: tuple[int, ...] = field(repr=False)
    base_challenge_food: tuple[int, ...] = field(repr=False)
    post_bagua_challenge_food: tuple[int, ...] = field(repr=False)
    supply_challenge_food: tuple[int, ...] = field(repr=False)
    both_discount_challenge_food: tuple[int, ...] = field(repr=False)
    occupy_base_exp: tuple[int, ...] = field(repr=False)
    resolve_base_exp: tuple[int, ...] = field(repr=False)
    resolve_wm_bonus_exp: tuple[int, ...] = field(repr=False)
    patrol_points: tuple[int, ...] = field(repr=False)
    badge_id: tuple[int | None, ...] = field(repr=False)
    bagua_bit: tuple[int, ...] = field(repr=False)
    bagua_badge_bits_by_id: dict[int, int] = field(repr=False)
    bagua_required_count: int
    bagua_indices: tuple[int, ...]
    konoha_bit: tuple[int, ...] = field(repr=False)
    konoha_badge_bits_by_id: dict[int, int] = field(repr=False)
    konoha_required_count: int
    konoha_indices: tuple[int, ...]
    trial_buff_id: tuple[int | None, ...] = field(repr=False)
    grants_scroll: tuple[bool, ...] = field(repr=False)
    is_reenterable_occupied: tuple[bool, ...] = field(repr=False)

    # Special tile collections & schedules
    portal_partner_idx: tuple[int, ...] = field(repr=False)
    portal_group_idx: tuple[int, ...] = field(repr=False)
    portal_pairs: tuple[tuple[int, int], ...]
    watchtower_indices: tuple[int, ...]
    watchtower_by_idx: dict[int, WatchtowerSpec] = field(repr=False)
    camp_indices: tuple[int, ...]
    camp_food_by_day: tuple[int, ...] = field(repr=False)
    camp_stages: tuple[CampStageWindow, ...]
    merchant_indices: tuple[int, ...]
    merchant_price: int
    training_indices: tuple[int, ...]
    training_full_score: int
    training_full_exp: int
    boss_indices: tuple[int, ...]
    trial_indices: tuple[int, ...]
    tablet_indices: tuple[int, ...]
    ornament_indices: tuple[int, ...]

    # Opening resources, progression, movement, and policy rules
    starting_food: int
    starting_level: int
    starting_exp: int
    starting_scrolls: int
    max_scrolls: int
    team0_start_actions: int
    daily_action_recovery: int
    max_action_storage: int
    new_team_spawn_actions: int
    max_trial_buffs_per_team: int
    track_trial_buffs: bool
    exp_per_level: int
    max_level: int
    team_unlock_levels: tuple[tuple[int, int], ...]
    max_teams: int
    daily_food_by_level: tuple[int, ...] = field(repr=False)
    patrol_count_by_level: tuple[int, ...] = field(repr=False)
    move_unoccupied_food: int
    move_occupied_food: int
    bagua_move_unoccupied_food: int
    bagua_move_occupied_food: int
    bagua_challenge_mod: float
    supply_challenge_mod: float
    war_merit_percent: int
    konoha_patrol_bonus_percent: int
    patrol_unlock_min_occupied: int
    portal_activates_near: bool
    portal_activates_remote: bool
    portal_remote_exp: int
    portal_consumes_buff: int
    portal_action_cost: int
    swift_allows_zero_raw_ap: bool
    grant_buff_after_consume: bool
    trade_relevels: bool
    weekly_fresh_pool: tuple[int, ...]
    weekly_policy_name: str
    cycle_of_day: tuple[int, ...] = field(repr=False)
    weekly_refresh_days: frozenset[int]

    # Precomputed static all-pairs hop distances (`int32`, shape `(num_tiles, num_tiles)`)
    hex_dist: np.ndarray = field(repr=False)
    portal_dist: np.ndarray = field(repr=False)

    @property
    def data(self) -> ExpeditionData:
        return self.eng.data

    @property
    def fingerprint_dict(self) -> dict[str, Any]:
        return scenario_snapshot(self.eng, self.purchase_exp)

    def level_for_exp(self, exp: int) -> int:
        return min(exp // self.exp_per_level + 1, self.max_level)

    def exp_for_level(self, level: int) -> int:
        return (level - 1) * self.exp_per_level

    def daily_food_for_level(self, level: int) -> int:
        clamped = max(1, min(level, len(self.daily_food_by_level) - 1))
        return self.daily_food_by_level[clamped]

    def patrol_count_for_level(self, level: int) -> int:
        clamped = max(1, min(level, len(self.patrol_count_by_level) - 1))
        return self.patrol_count_by_level[clamped]

    def challenge_food(self, idx: int, *, has_bagua: bool, has_supply: bool) -> int:
        if has_bagua and has_supply:
            return self.both_discount_challenge_food[idx]
        if has_bagua:
            return self.post_bagua_challenge_food[idx]
        if has_supply:
            return self.supply_challenge_food[idx]
        return self.base_challenge_food[idx]

    def move_step_food(self, *, dest_occupied: bool, has_bagua: bool) -> int:
        if dest_occupied:
            return self.bagua_move_occupied_food if has_bagua else self.move_occupied_food
        return self.bagua_move_unoccupied_food if has_bagua else self.move_unoccupied_food

    def resolve_exp(self, idx: int, *, has_war_merit: bool) -> int:
        base = self.resolve_base_exp[idx]
        if has_war_merit and base > 0:
            return base + self.resolve_wm_bonus_exp[idx]
        return base

    @classmethod
    def from_season(
        cls,
        season_id: int,
        purchase_exp: int = 0,
        *,
        playable_days: int | None = None,
        start_grid_override: int | None = None,
        starting_food: int | None = None,
        tower_buff_override: dict[int, str] | None = None,
        weekly_plan: WeeklyRewardPlan = POLICY_OPTIMISTIC_100,
    ) -> SeasonModel:
        spec = ScenarioSpec(
            season_id=int(season_id),
            purchase_exp=int(purchase_exp),
            playable_days=playable_days,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
            tower_buff_override=tower_buff_override,
            weekly_plan=weekly_plan,
        )
        return cls.from_scenario(spec)

    @classmethod
    def from_scenario(cls, spec: ScenarioSpec) -> SeasonModel:
        eng = spec.build_engine()
        return cls.from_engine(eng, purchase_exp=spec.purchase_exp, scenario=spec)

    @classmethod
    def from_engine(
        cls,
        eng: RulesEngine,
        purchase_exp: int = 0,
        *,
        scenario: ScenarioSpec | None = None,
    ) -> SeasonModel:
        if purchase_exp < 0 or purchase_exp % PERCENT_BASE != 0:
            raise ValueError(
                f"purchase_exp must be a non-negative multiple of {PERCENT_BASE}, got {purchase_exp}"
            )
        d = eng.data
        s0 = eng.initial_state()
        start_tile = int(s0.team(0).tile_id)
        if scenario is None:
            scenario = ScenarioSpec(
                season_id=int(d.season["season_id"]),
                purchase_exp=int(purchase_exp),
                playable_days=int(eng.season_days),
                start_grid_override=start_tile,
                starting_food=int(s0.food),
                weekly_plan=eng.weekly_plan,
                engine_override=eng,
            )

        walkable_tids = tuple(sorted(tid for tid, t in d.tiles.items() if t.walkable))
        num_tiles = len(walkable_tids)
        if num_tiles < 1:
            raise ValueError("ExpeditionData contains zero walkable tiles")
        unreachable_hops = num_tiles + 1
        tile_to_idx = {tid: i for i, tid in enumerate(walkable_tids)}
        if start_tile not in tile_to_idx:
            raise ValueError(f"Start tile {start_tile} is not walkable")
        start_idx = tile_to_idx[start_tile]

        # Badge theme bitmaps
        themes = d.medals.get("themes", {})
        theme1 = themes.get("1") or {}
        bagua_ids_ordered = sorted(set(int(x) for x in theme1.get("badge_ids", ())))
        bagua_bits_by_id = {bid: (1 << i) for i, bid in enumerate(bagua_ids_ordered)}
        bagua_req = int(theme1.get("badge_count", len(bagua_ids_ordered)))

        theme3 = themes.get("3") or {}
        konoha_ids_ordered = sorted(set(int(x) for x in theme3.get("badge_ids", ())))
        konoha_bits_by_id = {bid: (1 << i) for i, bid in enumerate(konoha_ids_ordered)}
        konoha_req = int(theme3.get("badge_count", len(konoha_ids_ordered)))
        konoha_pct = int(theme3.get("param", 0)) if konoha_req > 0 else 0

        bagua_ch_mod = float(eng._bagua_challenge)
        supply_ch_mod = float(eng._supply_challenge)
        wm_pct = int(eng._war_merit_percent)

        tr_block = d.v10["blocks"]["training"]
        tr_full_score = int(tr_block["first_clear_full_score"]["value"])
        tr_full_exp = int(eng.training_rank_exp(tr_full_score))
        merchant_price = int(d.v10["blocks"]["merchant"]["exchange_price"]["value"])

        # Portals
        portal_partner = [-1] * num_tiles
        portal_group = [-1] * num_tiles
        raw_pairs: set[tuple[int, int]] = set()
        for src_tid, dst_tid in d.teleport_map.items():
            if src_tid in tile_to_idx and dst_tid in tile_to_idx:
                u, v = tile_to_idx[src_tid], tile_to_idx[dst_tid]
                portal_partner[u] = v
                lo, hi = (u, v) if u < v else (v, u)
                raw_pairs.add((lo, hi))
        sorted_pairs = tuple(sorted(raw_pairs))
        for grp_i, (u, v) in enumerate(sorted_pairs):
            portal_group[u] = grp_i
            portal_group[v] = grp_i

        # Per-tile arrays
        t_type: list[int] = []
        t_level: list[int] = []
        adj_list: list[tuple[int, ...]] = []
        comp_id: list[int] = []
        ap_cost_l: list[int] = []
        base_ch_l: list[int] = []
        bagua_ch_l: list[int] = []
        supply_ch_l: list[int] = []
        both_ch_l: list[int] = []
        occ_exp_l: list[int] = []
        res_exp_l: list[int] = []
        wm_bonus_l: list[int] = []
        patrol_pts_l: list[int] = []
        badge_id_l: list[int | None] = []
        bagua_bit_l: list[int] = []
        konoha_bit_l: list[int] = []
        trial_buff_l: list[int | None] = []
        scroll_boss_l: list[bool] = []
        reenter_l: list[bool] = []

        bagua_idxs: list[int] = []
        konoha_idxs: list[int] = []
        wt_idxs: list[int] = []
        wt_map: dict[int, WatchtowerSpec] = {}
        camp_idxs: list[int] = []
        merch_idxs: list[int] = []
        train_idxs: list[int] = []
        boss_idxs: list[int] = []
        trial_idxs: list[int] = []
        tablet_idxs: list[int] = []
        orn_set = d.accessory_tile_ids
        orn_idxs: list[int] = []

        for idx, tid in enumerate(walkable_tids):
            tile = d.tiles[tid]
            tt = int(tile.type)
            lv = int(tile.level or 0)
            t_type.append(tt)
            t_level.append(lv)
            nbs = tuple(tile_to_idx[n] for n in tile.normal_neighbors_walkable if n in tile_to_idx)
            adj_list.append(nbs)
            comp_id.append(int(eng.movement_graph.component_of[tid]))

            ap_val = d.occupy_action_cost(tile).get("value")
            ap_cost_l.append(int(ap_val or 0))

            ch_val = int(eng.base_challenge_cost(tile).get("value") or 0)
            base_ch_l.append(ch_val)
            if ch_val > 0:
                bagua_ch_l.append(int(round(ch_val * (1.0 + bagua_ch_mod))))
                supply_ch_l.append(int(round(ch_val * (1.0 + supply_ch_mod))))
                both_ch_l.append(int(round(ch_val * (1.0 + bagua_ch_mod + supply_ch_mod))))
            else:
                bagua_ch_l.append(0)
                supply_ch_l.append(0)
                both_ch_l.append(0)

            occ_base = int(eng.base_tile_exp(tile) or 0)
            occ_exp_l.append(occ_base)
            res_base = tr_full_exp if tt == TILE_TRAINING else occ_base
            res_exp_l.append(res_base)
            wm_bonus_l.append((res_base * wm_pct) // PERCENT_BASE if res_base > 0 else 0)

            if tt == TILE_PORTAL:
                patrol_pts_l.append(0)
            else:
                p_pts = eng.patrol_points_for_tile_level(tile.level)
                patrol_pts_l.append(int(p_pts or 0))

            bid = int(tile.badge_id) if tile.badge_id else None
            badge_id_l.append(bid)
            b_bit = bagua_bits_by_id.get(bid, 0) if bid is not None else 0
            k_bit = konoha_bits_by_id.get(bid, 0) if bid is not None else 0
            bagua_bit_l.append(b_bit)
            konoha_bit_l.append(k_bit)
            if b_bit:
                bagua_idxs.append(idx)
            if k_bit:
                konoha_idxs.append(idx)

            t_buff = int(tile.buff_id) if (tt == TILE_TRIAL and tile.buff_id) else None
            trial_buff_l.append(t_buff)

            is_scroll_boss = False
            if tt == TILE_BOSS:
                boss_idxs.append(idx)
                b_rec = d.boss_by_tile.get(tid)
                if b_rec and b_rec.get("grants_teleport_scroll"):
                    is_scroll_boss = True
            scroll_boss_l.append(is_scroll_boss)
            reenter_l.append(tt in REUSABLE_TILE_TYPES)

            if tt == TILE_WATCHTOWER:
                wt_idxs.append(idx)
                sb_entry = d.strategic_buff_for_tile(tid)
                if sb_entry is None:
                    raise ValueError(f"Unresolved strategic buff for watchtower tile {tid}")
                b_name = str(sb_entry["buff"])
                wt_map[idx] = WatchtowerSpec(
                    tile_idx=idx,
                    tile_id=tid,
                    tower_level=int(sb_entry["tower_level"]),
                    buff_kind=BUFF_CN_TO_IDX[b_name],
                    buff_name=b_name,
                    charges=int(sb_entry["count"]),
                )
            elif tt == TILE_CAMP:
                camp_idxs.append(idx)
            elif tt == TILE_MERCHANT:
                merch_idxs.append(idx)
            elif tt == TILE_TRAINING:
                train_idxs.append(idx)
            elif tt == TILE_TRIAL:
                trial_idxs.append(idx)
            elif tt == TILE_TABLET:
                tablet_idxs.append(idx)
            if tid in orn_set:
                orn_idxs.append(idx)

        # Camp stage schedule (`1 .. season_days`)
        s_days = int(eng.season_days)
        camp_food_day = [0] * (s_days + 1)
        stages: list[CampStageWindow] = []
        if d.food_tents.get("camps"):
            cur_food: int | None = None
            seg_start = 1
            for dy in range(1, s_days + 1):
                cf = int(eng.camp_food(dy) or 0)
                camp_food_day[dy] = cf
                if cf != cur_food:
                    if cur_food is not None:
                        stages.append(CampStageWindow(len(stages) + 1, seg_start, dy - 1, cur_food))
                    cur_food = cf
                    seg_start = dy
            if cur_food is not None:
                stages.append(CampStageWindow(len(stages) + 1, seg_start, s_days, cur_food))

        # Level progression tables
        max_cfg_lv = max(d.levels_by_level)
        daily_food_tbl = [0] * (max_cfg_lv + 1)
        patrol_cnt_tbl = [0] * (max_cfg_lv + 1)
        for lv in range(1, max_cfg_lv + 1):
            row = d.level_row(lv)
            daily_food_tbl[lv] = int(row["daily_food"])
            patrol_cnt_tbl[lv] = int(row["patrol_grid_count"])

        max_lv = int(
            d.season.get("raw_config_row", {}).get("advancedEndLevel")
            or d.levels.get("levels_beyond_config", {}).get("advanced_end_level")
            or max_cfg_lv
        )
        unlocks = tuple(
            sorted(
                (int(e["team_index"]), int(e["unlock_level"]))
                for e in d.teams.get("unlock_levels", ())
            )
        )
        max_teams = max([0, *(tid_u for tid_u, _ in unlocks)]) + 1

        # Weekly refresh schedule (`1 .. season_days`)
        cycles = [0] * (s_days + 1)
        refresh_days: set[int] = set()
        for dy in range(1, s_days + 1):
            cycles[dy] = int(eng.calendar.cycle_of(dy))
            if eng.calendar.is_refresh_day(dy):
                refresh_days.add(dy)

        # Static all-pairs shortest path matrices (hex-only & portal-augmented)
        rows_h: list[int] = []
        cols_h: list[int] = []
        vals_h: list[float] = []
        for u, nbs in enumerate(adj_list):
            for v in nbs:
                rows_h.append(u)
                cols_h.append(v)
                vals_h.append(1.0)
        hex_csr = csr_matrix((vals_h, (rows_h, cols_h)), shape=(num_tiles, num_tiles))
        dist_h_raw = shortest_path(hex_csr, directed=False, unweighted=True)
        dist_h_safe = np.where(np.isfinite(dist_h_raw), dist_h_raw, float(unreachable_hops))
        hex_dist = np.rint(dist_h_safe).astype(np.int32)

        # Zero-cost portal hop relaxation via Johnson / 0-1 BFS per source or portal bridge
        if sorted_pairs:
            portal_dist = hex_dist.copy()
            # Floyd-Warshall exclusively over the `2 * P` portal endpoints (`2P <= ~60` in practice, O(P^2 * N))
            endpoints = [ep for pair in sorted_pairs for ep in pair]
            ep_idx = np.array(endpoints, dtype=np.int32)
            m_ep = len(endpoints)
            ep_mat = portal_dist[np.ix_(ep_idx, ep_idx)].copy()
            for u, v in sorted_pairs:
                iu = endpoints.index(u)
                iv = endpoints.index(v)
                ep_mat[iu, iv] = 0
                ep_mat[iv, iu] = 0
            for k in range(m_ep):
                cand = ep_mat[:, k : k + 1] + ep_mat[k : k + 1, :]
                ep_mat = np.minimum(ep_mat, cand)
            np.clip(ep_mat, 0, unreachable_hops, out=ep_mat)
            to_ep = portal_dist[:, ep_idx]
            from_ep = portal_dist[ep_idx, :]
            # Vectorized tropical product `min_b (min_a (to_ep[:, a] + ep_mat[a, b]) + from_ep[b, :])`
            mid = np.minimum.reduce(to_ep[:, :, None] + ep_mat[None, :, :], axis=1)
            for b_i in range(m_ep):
                cand_row = mid[:, b_i : b_i + 1] + from_ep[b_i : b_i + 1, :]
                np.minimum(portal_dist, cand_row, out=portal_dist)
            np.clip(portal_dist, 0, unreachable_hops, out=portal_dist)
        else:
            portal_dist = hex_dist

        ft_pol = eng.policy.fixed_teleport
        mv_rules = d.movement_rules

        return cls(
            eng=eng,
            scenario=scenario,
            season_id=int(d.season["season_id"]),
            map_id=int(d.map["map_id"]),
            season_days=s_days,
            purchase_exp=int(purchase_exp),
            num_tiles=num_tiles,
            unreachable_hops=unreachable_hops,
            idx_to_tile=walkable_tids,
            tile_to_idx=tile_to_idx,
            start_idx=start_idx,
            start_tile=start_tile,
            tile_type=tuple(t_type),
            tile_level=tuple(t_level),
            adj_indices=tuple(adj_list),
            component_id=tuple(comp_id),
            num_components=len(eng.movement_graph.components),
            ap_cost=tuple(ap_cost_l),
            base_challenge_food=tuple(base_ch_l),
            post_bagua_challenge_food=tuple(bagua_ch_l),
            supply_challenge_food=tuple(supply_ch_l),
            both_discount_challenge_food=tuple(both_ch_l),
            occupy_base_exp=tuple(occ_exp_l),
            resolve_base_exp=tuple(res_exp_l),
            resolve_wm_bonus_exp=tuple(wm_bonus_l),
            patrol_points=tuple(patrol_pts_l),
            badge_id=tuple(badge_id_l),
            bagua_bit=tuple(bagua_bit_l),
            bagua_badge_bits_by_id=bagua_bits_by_id,
            bagua_required_count=bagua_req,
            bagua_indices=tuple(bagua_idxs),
            konoha_bit=tuple(konoha_bit_l),
            konoha_badge_bits_by_id=konoha_bits_by_id,
            konoha_required_count=konoha_req,
            konoha_indices=tuple(konoha_idxs),
            trial_buff_id=tuple(trial_buff_l),
            grants_scroll=tuple(scroll_boss_l),
            is_reenterable_occupied=tuple(reenter_l),
            portal_partner_idx=tuple(portal_partner),
            portal_group_idx=tuple(portal_group),
            portal_pairs=sorted_pairs,
            watchtower_indices=tuple(wt_idxs),
            watchtower_by_idx=wt_map,
            camp_indices=tuple(camp_idxs),
            camp_food_by_day=tuple(camp_food_day),
            camp_stages=tuple(stages),
            merchant_indices=tuple(merch_idxs),
            merchant_price=merchant_price,
            training_indices=tuple(train_idxs),
            training_full_score=tr_full_score,
            training_full_exp=tr_full_exp,
            boss_indices=tuple(boss_idxs),
            trial_indices=tuple(trial_idxs),
            tablet_indices=tuple(tablet_idxs),
            ornament_indices=tuple(orn_idxs),
            starting_food=int(s0.food),
            starting_level=int(s0.level),
            starting_exp=int(s0.exp),
            starting_scrolls=int(s0.teleport_scrolls),
            max_scrolls=int(mv_rules["teleport_scroll"]["max_per_season"]),
            team0_start_actions=int(s0.team(0).action_times),
            daily_action_recovery=int(d.season["daily_action_recovery"]),
            max_action_storage=int(d.season["max_action_storage"]),
            new_team_spawn_actions=int(d.teams["new_team_spawn_actions"]),
            max_trial_buffs_per_team=int(d.buffs["max_buffs_per_team"]),
            track_trial_buffs=bool(eng.track_trial_buffs),
            exp_per_level=int(d.levels["exp_per_level"]),
            max_level=max_lv,
            team_unlock_levels=unlocks,
            max_teams=max_teams,
            daily_food_by_level=tuple(daily_food_tbl),
            patrol_count_by_level=tuple(patrol_cnt_tbl),
            move_unoccupied_food=int(eng._move_unoccupied),
            move_occupied_food=int(eng._move_occupied),
            bagua_move_unoccupied_food=int(eng._bagua_move_unocc),
            bagua_move_occupied_food=int(eng._bagua_move_occ),
            bagua_challenge_mod=bagua_ch_mod,
            supply_challenge_mod=supply_ch_mod,
            war_merit_percent=wm_pct,
            konoha_patrol_bonus_percent=konoha_pct,
            patrol_unlock_min_occupied=PATROL_UNLOCK_MIN_OCCUPIED,
            portal_activates_near=bool(ft_pol.activates_near_endpoint_as_occupied),
            portal_activates_remote=bool(ft_pol.activates_remote_endpoint_as_occupied),
            portal_remote_exp=int(ft_pol.remote_endpoint_rank_exp or 0),
            portal_consumes_buff=int(ft_pol.strategic_buff_counts_consumed or 0),
            portal_action_cost=int(ft_pol.action_cost_after_activation or 0),
            swift_allows_zero_raw_ap=(
                eng.policy.swift_zero is SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO
            ),
            grant_buff_after_consume=(
                eng.policy.buff_acquisition is BuffAcquisitionOrder.GRANT_AFTER_CONSUME
            ),
            trade_relevels=(
                eng.policy.trade_relevel is TradeReleveling.RELEVEL_LIKE_EVERY_OTHER_TILE
            ),
            weekly_fresh_pool=tuple(eng.weekly_plan.fresh_pool()),
            weekly_policy_name=str(eng.weekly_plan.policy),
            cycle_of_day=tuple(cycles),
            weekly_refresh_days=frozenset(refresh_days),
            hex_dist=hex_dist,
            portal_dist=portal_dist,
        )
