"""Red-Team Adversarial Torture Maps B (`T4`, `T5`, `T6`).

Each synthetic map has 25..40 walkable tiles over 25..35 playable days and is
built strictly via `tests.exact_oracle.build_synthetic_engine` with zero
`RuleGap`s under `allow_gaps=False` and `track_trial_buffs=True`:

- `T4_zero_food_camp_rescue_and_triple_buff_stack`:
  Day-1 low-food (`starting_food=150`, `AP=1`) mid-day `306` Camp rescue
  (`+300` Stage-1 food & `+1` AP before Day-1 05:00 expiry + Day-1 Patrol),
  stacking all 3 strategic buff kinds (4 FIFO counters: Swift, War Merit x2,
  Supply) simultaneously on Team 0, hopping a `305` portal (`-1` charge per
  held kind), and draining Supply on `200`-food Bosses BEFORE `901` Training
  (`0` challenge food).

- `T5_lv1_atomic_weekly_spawn_and_konoha_merchants`:
  Pure Lv1 0-Buy (`purchase_exp=0`) under atomic `POLICY_GUARANTEED`
  `(100, 100, 100, 200)` weekly rewards: must time atomic `CLAIM_WEEKLY` and
  `901` Training (`+520` EXP, 0 AP) to spawn `T1` (Lv20) on Island 1 (`P1b`)
  and `T2` (Lv60, via `SELECT_TEAM`) on Island 2 (`P2b`) while crossing 05:00
  daily-food level thresholds, AND collect all 3 Konoha (Theme-3) badges early
  enough so daily `PATROL` (excluding Lv6 `305` portals from reward pool)
  accumulates `>= 5000` conquest points to buy all 5 `302` merchants.

- `T6_mobile_supply_relay_scroll_refill_and_trial_cap`:
  Three coupled traps in one sharp map: (1) deferring/relaying a mid-map `304`
  Supply watchtower past a 4-tile Lv1 bridge onto a cluster of `200`-food
  Bosses & `150`-food Lv6 tiles; (2) spending Flying Raijin (`SCROLL_TELEPORT`)
  strictly within the physically hex-connected owned component (never across
  `305`) BEFORE killing a scroll-dropping Lv6 Boss (`max_scrolls=1`) so the
  `+1` refill is not wasted; and (3) splitting `8` high-value `203` Trial tiles
  across two unlocked teams (`<= 6` each under `track_trial_buffs=True`).
"""
from __future__ import annotations

from typing import Any

from rules_engine import (
    POLICY_GUARANTEED,
    POLICY_OPTIMISTIC_100,
    RulesEngine,
    WeeklyRewardPlan,
)
from tests.exact_oracle import build_synthetic_engine


def rc_id(row: int, col: int) -> int:
    """Canonical `row * 100 + col` tile id helper."""
    return row * 100 + col


# ============================================================================
# T4: Zero-Food Camp Rescue & Triple Strategic Buff Stack (25 tiles, 25 days)
# ============================================================================
T4_TILES: tuple[dict[str, Any], ...] = (
    # Island 0 (10 tiles)
    {"tile_id": rc_id(4, 4), "row": 4, "col": 4, "type": 201, "level": 1, "label": "S"},
    {"tile_id": rc_id(4, 5), "row": 4, "col": 5, "type": 306, "level": 2, "label": "C1"},
    {"tile_id": rc_id(4, 6), "row": 4, "col": 6, "type": 201, "level": 1, "label": "G1"},
    {"tile_id": rc_id(4, 7), "row": 4, "col": 7, "type": 201, "level": 1, "label": "G2"},
    {"tile_id": rc_id(4, 8), "row": 4, "col": 8, "type": 306, "level": 2, "label": "C2"},
    {"tile_id": rc_id(4, 9), "row": 4, "col": 9, "type": 304, "level": 2, "label": "W_SWIFT"},
    {"tile_id": rc_id(4, 10), "row": 4, "col": 10, "type": 304, "level": 2, "label": "W_SUPPLY"},
    {"tile_id": rc_id(4, 11), "row": 4, "col": 11, "type": 304, "level": 1, "label": "W_WM1"},
    {"tile_id": rc_id(4, 12), "row": 4, "col": 12, "type": 304, "level": 1, "label": "W_WM2"},
    {"tile_id": rc_id(4, 13), "row": 4, "col": 13, "type": 305, "level": 2, "label": "P1a"},
    # Island 1 (15 tiles): exact 6-cycle P1b-B1-B2-B3-B4-TR1-P1b + tail
    {"tile_id": rc_id(17, 6), "row": 17, "col": 6, "type": 305, "level": 2, "label": "P1b"},
    {"tile_id": rc_id(18, 7), "row": 18, "col": 7, "type": 202, "level": 6, "label": "B1"},
    {"tile_id": rc_id(19, 7), "row": 19, "col": 7, "type": 202, "level": 5, "label": "B2"},
    {"tile_id": rc_id(19, 6), "row": 19, "col": 6, "type": 202, "level": 5, "label": "B3"},
    {"tile_id": rc_id(19, 5), "row": 19, "col": 5, "type": 202, "level": 3, "label": "B4"},
    {"tile_id": rc_id(18, 5), "row": 18, "col": 5, "type": 901, "level": 2, "label": "TR1"},
    {"tile_id": rc_id(17, 8), "row": 17, "col": 8, "type": 302, "level": 1, "label": "M1"},
    {"tile_id": rc_id(17, 4), "row": 17, "col": 4, "type": 901, "level": 2, "label": "TR2"},
    {"tile_id": rc_id(17, 3), "row": 17, "col": 3, "type": 202, "level": 3, "label": "B5"},
    {"tile_id": rc_id(17, 2), "row": 17, "col": 2, "type": 201, "level": 6, "label": "E1"},
    {"tile_id": rc_id(18, 2), "row": 18, "col": 2, "type": 201, "level": 6, "label": "E2"},
    {"tile_id": rc_id(19, 2), "row": 19, "col": 2, "type": 201, "level": 5, "label": "E3"},
    {"tile_id": rc_id(20, 2), "row": 20, "col": 2, "type": 201, "level": 5, "label": "E4"},
    {"tile_id": rc_id(21, 2), "row": 21, "col": 2, "type": 201, "level": 4, "label": "E5"},
    {"tile_id": rc_id(22, 2), "row": 22, "col": 2, "type": 201, "level": 6, "label": "E6"},
)

T4_EDGES: tuple[tuple[int, int], ...] = (
    (404, 405), (405, 406), (406, 407), (407, 408),
    (408, 409), (409, 410), (410, 411), (411, 412), (412, 413),
    (1706, 1807), (1807, 1907), (1907, 1906), (1906, 1905), (1905, 1805), (1805, 1706),
    (1807, 1708),
    (1805, 1704), (1704, 1703),
    (1703, 1702), (1702, 1802), (1802, 1902), (1902, 2002), (2002, 2102), (2102, 2202),
)

T4_SPEC: dict[str, Any] = {
    "name": "T4_zero_food_camp_rescue_and_triple_buff_stack",
    "season_id": 904,
    "map_id": 904,
    "duration_days": 25,
    "begin_time_local": "2026/6/12 5:00",
    "start_tile": rc_id(4, 4),
    "starting_food": 150,
    "purchase_exp": 0,
    "team1_start_actions": 1,
    "daily_action_recovery": 1,
    "new_team_spawn_actions": 1,
    "max_action_storage": 18,
    "starting_scrolls": 0,
    "max_scrolls": 1,
    "daily_food": {1: 70, 5: 80, 15: 90, 30: 100, 45: 110, 70: 120},
    "camp_stages": [(1, 1, 300), (2, 10, 100), (11, 25, 50)],
    "weekly_plan": POLICY_OPTIMISTIC_100,
    "tiles": list(T4_TILES),
    "edges": list(T4_EDGES),
    "teleport_pairs": [(rc_id(4, 13), rc_id(17, 6))],
    "watchtowers": [
        {"tile_id": rc_id(4, 9), "tower_level": 2, "buff": "迅疾", "count": 8},
        {"tile_id": rc_id(4, 10), "tower_level": 2, "buff": "兵粮", "count": 7},
        {"tile_id": rc_id(4, 11), "tower_level": 1, "buff": "战勋", "count": 5},
        {"tile_id": rc_id(4, 12), "tower_level": 1, "buff": "战勋", "count": 5},
    ],
    "bosses": [
        {"tile_id": rc_id(18, 7), "level": 6, "rank_exp": 1000, "grants_teleport_scroll": False},
        {"tile_id": rc_id(19, 7), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
        {"tile_id": rc_id(19, 6), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
        {"tile_id": rc_id(19, 5), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(17, 3), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
    ],
}


# ============================================================================
# T5: Lv1 Atomic Weekly Spawn & Konoha Patrol Merchants (31 tiles, 26 days)
# ============================================================================
T5_TILES: tuple[dict[str, Any], ...] = (
    # Island 0 (9 tiles): Konoha 3-badge detour + main highway to P1a + decoys
    {"tile_id": rc_id(5, 5), "row": 5, "col": 5, "type": 201, "level": 1, "label": "S"},
    {"tile_id": rc_id(5, 4), "row": 5, "col": 4, "type": 201, "level": 1, "badge_id": 20610101, "label": "K1"},
    {"tile_id": rc_id(5, 3), "row": 5, "col": 3, "type": 201, "level": 2, "badge_id": 20610102, "label": "K2"},
    {"tile_id": rc_id(5, 2), "row": 5, "col": 2, "type": 201, "level": 3, "badge_id": 20610103, "label": "K3"},
    {"tile_id": rc_id(5, 6), "row": 5, "col": 6, "type": 901, "level": 2, "label": "TR0"},
    {"tile_id": rc_id(5, 7), "row": 5, "col": 7, "type": 202, "level": 5, "label": "B0"},
    {"tile_id": rc_id(5, 8), "row": 5, "col": 8, "type": 305, "level": 6, "label": "P1a"},
    {"tile_id": rc_id(4, 5), "row": 4, "col": 5, "type": 201, "level": 1, "label": "D0a"},
    {"tile_id": rc_id(3, 5), "row": 3, "col": 5, "type": 201, "level": 1, "label": "D0b"},
    # Island 1 (11 tiles): Forward Lv20 Hub P1b splitting into Branch 1A & 1B
    {"tile_id": rc_id(18, 5), "row": 18, "col": 5, "type": 305, "level": 6, "label": "P1b"},
    {"tile_id": rc_id(18, 4), "row": 18, "col": 4, "type": 202, "level": 6, "label": "B1a"},
    {"tile_id": rc_id(18, 3), "row": 18, "col": 3, "type": 202, "level": 5, "label": "B1b"},
    {"tile_id": rc_id(18, 2), "row": 18, "col": 2, "type": 302, "level": 1, "label": "M1"},
    {"tile_id": rc_id(18, 1), "row": 18, "col": 1, "type": 302, "level": 1, "label": "M2"},
    {"tile_id": rc_id(17, 1), "row": 17, "col": 1, "type": 201, "level": 5, "label": "E1a"},
    {"tile_id": rc_id(18, 6), "row": 18, "col": 6, "type": 202, "level": 6, "label": "B1c"},
    {"tile_id": rc_id(18, 7), "row": 18, "col": 7, "type": 901, "level": 2, "label": "TR1"},
    {"tile_id": rc_id(18, 8), "row": 18, "col": 8, "type": 305, "level": 6, "label": "P2a"},
    {"tile_id": rc_id(17, 5), "row": 17, "col": 5, "type": 201, "level": 4, "label": "E1b"},
    {"tile_id": rc_id(16, 5), "row": 16, "col": 5, "type": 201, "level": 4, "label": "E1c"},
    # Island 2 (11 tiles): Forward Lv60 Hub P2b splitting into Prong 2A & 2B
    {"tile_id": rc_id(32, 5), "row": 32, "col": 5, "type": 305, "level": 6, "label": "P2b"},
    {"tile_id": rc_id(32, 4), "row": 32, "col": 4, "type": 202, "level": 5, "label": "B2a"},
    {"tile_id": rc_id(32, 3), "row": 32, "col": 3, "type": 302, "level": 1, "label": "M3"},
    {"tile_id": rc_id(32, 2), "row": 32, "col": 2, "type": 201, "level": 6, "label": "E2a"},
    {"tile_id": rc_id(32, 1), "row": 32, "col": 1, "type": 201, "level": 6, "label": "E2c"},
    {"tile_id": rc_id(32, 6), "row": 32, "col": 6, "type": 901, "level": 2, "label": "TR2"},
    {"tile_id": rc_id(32, 7), "row": 32, "col": 7, "type": 202, "level": 5, "label": "B2b"},
    {"tile_id": rc_id(32, 8), "row": 32, "col": 8, "type": 302, "level": 1, "label": "M4"},
    {"tile_id": rc_id(32, 9), "row": 32, "col": 9, "type": 302, "level": 1, "label": "M5"},
    {"tile_id": rc_id(32, 10), "row": 32, "col": 10, "type": 202, "level": 5, "label": "B2c"},
    {"tile_id": rc_id(31, 5), "row": 31, "col": 5, "type": 201, "level": 5, "label": "E2b"},
)

T5_EDGES: tuple[tuple[int, int], ...] = (
    (505, 504), (504, 503), (503, 502),
    (505, 506), (506, 507), (507, 508),
    (505, 405), (405, 305),
    (1805, 1804), (1804, 1803), (1803, 1802), (1802, 1801), (1801, 1701),
    (1805, 1806), (1806, 1807), (1807, 1808),
    (1805, 1705), (1705, 1605),
    (3205, 3204), (3204, 3203), (3203, 3202), (3202, 3201),
    (3205, 3206), (3206, 3207), (3207, 3208), (3208, 3209), (3209, 3210),
    (3205, 3105),
)

T5_SPEC: dict[str, Any] = {
    "name": "T5_lv1_atomic_weekly_spawn_and_konoha_merchants",
    "season_id": 905,
    "map_id": 905,
    "duration_days": 26,
    "begin_time_local": "2026/6/12 5:00",
    "start_tile": rc_id(5, 5),
    "starting_food": 1240,
    "purchase_exp": 0,
    "team1_start_actions": 4,
    "daily_action_recovery": 2,
    "new_team_spawn_actions": 3,
    "max_action_storage": 18,
    "starting_scrolls": 0,
    "max_scrolls": 1,
    "daily_food": {1: 60, 5: 75, 15: 90, 30: 105, 45: 120, 70: 135},
    "patrol_grid_count": {1: 3, 20: 4, 60: 5},
    "patrol_points_by_level": {1: 30, 2: 32, 3: 34, 4: 36, 5: 38, 6: 40},
    "merchant_price": 1000,
    "weekly_plan": POLICY_GUARANTEED,
    "tiles": list(T5_TILES),
    "edges": list(T5_EDGES),
    "teleport_pairs": [
        (rc_id(5, 8), rc_id(18, 5)),
        (rc_id(18, 8), rc_id(32, 5)),
    ],
    "watchtowers": [],
    "bosses": [
        {"tile_id": rc_id(5, 7), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
        {"tile_id": rc_id(18, 4), "level": 6, "rank_exp": 1000, "grants_teleport_scroll": False},
        {"tile_id": rc_id(18, 3), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
        {"tile_id": rc_id(18, 6), "level": 6, "rank_exp": 1000, "grants_teleport_scroll": False},
        {"tile_id": rc_id(32, 4), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
        {"tile_id": rc_id(32, 7), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
        {"tile_id": rc_id(32, 10), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
    ],
}


# ============================================================================
# T6: Mobile Supply Relay, Scroll Cap Refill & Trial 6-Cap Split (28 tiles, 25 days)
# ============================================================================
T6_TILES: tuple[dict[str, Any], ...] = (
    # Component 0 (16 tiles)
    {"tile_id": rc_id(5, 5), "row": 5, "col": 5, "type": 201, "level": 1, "label": "S"},
    {"tile_id": rc_id(4, 5), "row": 4, "col": 5, "type": 304, "level": 1, "label": "W_SUP"},
    {"tile_id": rc_id(6, 5), "row": 6, "col": 5, "type": 901, "level": 2, "label": "TR0"},
    {"tile_id": rc_id(7, 5), "row": 7, "col": 5, "type": 202, "level": 3, "label": "B0"},
    {"tile_id": rc_id(5, 6), "row": 5, "col": 6, "type": 201, "level": 1, "label": "Br1"},
    {"tile_id": rc_id(5, 7), "row": 5, "col": 7, "type": 201, "level": 1, "label": "Br2"},
    {"tile_id": rc_id(5, 8), "row": 5, "col": 8, "type": 201, "level": 1, "label": "Br3"},
    {"tile_id": rc_id(5, 9), "row": 5, "col": 9, "type": 201, "level": 1, "label": "Br4"},
    {"tile_id": rc_id(5, 10), "row": 5, "col": 10, "type": 202, "level": 6, "label": "V_BOSS6"},
    {"tile_id": rc_id(5, 11), "row": 5, "col": 11, "type": 202, "level": 3, "label": "V_BOSS3a"},
    {"tile_id": rc_id(5, 12), "row": 5, "col": 12, "type": 202, "level": 3, "label": "V_BOSS3b"},
    {"tile_id": rc_id(5, 13), "row": 5, "col": 13, "type": 201, "level": 6, "label": "V_LV6a"},
    {"tile_id": rc_id(5, 14), "row": 5, "col": 14, "type": 201, "level": 6, "label": "V_LV6b"},
    {"tile_id": rc_id(5, 4), "row": 5, "col": 4, "type": 201, "level": 1, "label": "Pr1"},
    {"tile_id": rc_id(5, 3), "row": 5, "col": 3, "type": 201, "level": 2, "label": "Pr2"},
    {"tile_id": rc_id(5, 2), "row": 5, "col": 2, "type": 305, "level": 2, "label": "P1a"},
    # Component 1 (12 tiles): P1b + 8-Trial single corridor to V_END + tight food prong
    {"tile_id": rc_id(24, 5), "row": 24, "col": 5, "type": 305, "level": 2, "label": "P1b"},
    {"tile_id": rc_id(24, 6), "row": 24, "col": 6, "type": 203, "level": 6, "buff_id": 25, "label": "TRL1"},
    {"tile_id": rc_id(24, 7), "row": 24, "col": 7, "type": 203, "level": 6, "buff_id": 26, "label": "TRL2"},
    {"tile_id": rc_id(24, 8), "row": 24, "col": 8, "type": 203, "level": 6, "buff_id": 27, "label": "TRL3"},
    {"tile_id": rc_id(24, 9), "row": 24, "col": 9, "type": 203, "level": 6, "buff_id": 28, "label": "TRL4"},
    {"tile_id": rc_id(24, 10), "row": 24, "col": 10, "type": 203, "level": 6, "buff_id": 29, "label": "TRL5"},
    {"tile_id": rc_id(24, 11), "row": 24, "col": 11, "type": 203, "level": 6, "buff_id": 30, "label": "TRL6"},
    {"tile_id": rc_id(24, 12), "row": 24, "col": 12, "type": 203, "level": 6, "buff_id": 31, "label": "TRL7"},
    {"tile_id": rc_id(24, 13), "row": 24, "col": 13, "type": 203, "level": 6, "buff_id": 32, "label": "TRL8"},
    {"tile_id": rc_id(24, 14), "row": 24, "col": 14, "type": 202, "level": 3, "label": "V_END"},
    {"tile_id": rc_id(24, 4), "row": 24, "col": 4, "type": 201, "level": 5, "label": "F1"},
    {"tile_id": rc_id(24, 3), "row": 24, "col": 3, "type": 201, "level": 5, "label": "F2"},
)

T6_EDGES: tuple[tuple[int, int], ...] = (
    (505, 405),
    (505, 605), (605, 705),
    (505, 506), (506, 507), (507, 508), (508, 509),
    (509, 510), (510, 511), (511, 512), (512, 513), (513, 514),
    (505, 504), (504, 503), (503, 502),
    (2405, 2406), (2406, 2407), (2407, 2408), (2408, 2409),
    (2409, 2410), (2410, 2411), (2411, 2412), (2412, 2413), (2413, 2414),
    (2405, 2404), (2404, 2403),
)

T6_SPEC: dict[str, Any] = {
    "name": "T6_mobile_supply_relay_scroll_refill_and_trial_cap",
    "season_id": 906,
    "map_id": 906,
    "duration_days": 25,
    "begin_time_local": "2026/6/15 5:00",  # Monday -> 4 weekly cycles = 2000 EXP
    "start_tile": rc_id(5, 5),
    "starting_food": 490,
    "purchase_exp": 0,
    "team1_start_actions": 4,
    "daily_action_recovery": 2,
    "new_team_spawn_actions": 4,
    "max_action_storage": 18,
    "starting_scrolls": 1,
    "max_scrolls": 1,
    "max_buffs_per_team": 6,
    "track_trial_buffs": True,
    "daily_food": {1: 115, 5: 125, 15: 140, 30: 155, 45: 170},
    "weekly_plan": POLICY_OPTIMISTIC_100,
    "tiles": list(T6_TILES),
    "edges": list(T6_EDGES),
    "teleport_pairs": [(rc_id(5, 2), rc_id(24, 5))],
    "watchtowers": [
        {"tile_id": rc_id(4, 5), "tower_level": 1, "buff": "兵粮", "count": 5},
    ],
    "bosses": [
        {"tile_id": rc_id(7, 5), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(5, 10), "level": 6, "rank_exp": 1000, "grants_teleport_scroll": True},
        {"tile_id": rc_id(5, 11), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(5, 12), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(24, 14), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
    ],
}


def build_engine_from_spec(
    spec: dict[str, Any],
    *,
    weekly_plan: WeeklyRewardPlan | None = None,
) -> RulesEngine:
    """Build a zero-gap synthetic `RulesEngine` via `tests.exact_oracle.build_synthetic_engine`."""
    plan = weekly_plan or spec.get("weekly_plan") or POLICY_OPTIMISTIC_100
    return build_synthetic_engine(
        spec,
        weekly_plan=plan,
        track_trial_buffs=bool(spec.get("track_trial_buffs", True)),
    )


def build_t4_engine() -> RulesEngine:
    return build_engine_from_spec(T4_SPEC)


def build_t5_engine() -> RulesEngine:
    return build_engine_from_spec(T5_SPEC)


def build_t6_engine() -> RulesEngine:
    return build_engine_from_spec(T6_SPEC)


TORTURE_MAPS_B: dict[str, tuple[dict[str, Any], int]] = {
    T4_SPEC["name"]: (T4_SPEC, int(T4_SPEC["purchase_exp"])),
    T5_SPEC["name"]: (T5_SPEC, int(T5_SPEC["purchase_exp"])),
    T6_SPEC["name"]: (T6_SPEC, int(T6_SPEC["purchase_exp"])),
}

__all__ = [
    "T4_SPEC",
    "T5_SPEC",
    "T6_SPEC",
    "TORTURE_MAPS_B",
    "build_engine_from_spec",
    "build_t4_engine",
    "build_t5_engine",
    "build_t6_engine",
    "rc_id",
]
