"""Red-Team Adversarial Torture Maps A (`T1a`, `T1b`, `T2`, `T3`).

Four synthetic scenarios (`25..40` walkable tiles, `25..35` playable days)
engineered so traditional human heuristics and artificial solver limits fail,
while exact mathematical optimization reaches ground-truth `Z*`:

1. `T1a_late_bagua` (`27` tiles, `30` days, `purchase_exp=0`):
   - Seven Bagua badges (`M1..M7`) sit along the opening spine; the 8th Bagua
     badge (`B8`) sits off `M1`.
   - `T_WM` (`304` Lv3 War Merit, `10` charges) is the sole exit from start.
     `M1..M10` is a 10-tile high-EXP spine where `M9` requires `2,050` food
     (unreachable until Day 28, since `BaseFood(27) = 2,048 < 2,050`) and
     crosses `Lv20`, spawning `T1` (`0` War Merit charges) adjacent to six
     `306` camps (`+1,800` food).
   - Rushing `B8` on `Day <= 24` is feasible (by Day 21) but forces `T0` to
     burn a War Merit charge on `B8` (`+14`) instead of `M10` (`+200`), losing
     `186` pure EXP (`<= 3,137` vs `Z* = 3,323`). Skipping Bagua forever loses
     `90` pure EXP (`<= 3,233`). Optimal `Z* = 3,323` requires `bagua_day >= 28`.

2. `T1b_skip_bagua_forever` (`27` tiles, `26` days, `purchase_exp=0`):
   - Seven Bagua badges sit on high-EV `Lv5` battle tiles along the North
     harvest chain (`16` `Lv5` battles + `1` `Lv3` Boss = `3,290` food, `1,580`
     pure EXP with weekly rewards).
   - The 8th Bagua badge sits behind `8` `Lv1` blocker tiles (`1,350` food +
     `72` OTM return = `1,422` food), far exceeding the maximum `392`-food
     `-20%` Bagua discount over the remaining map.
   - Proven optimal `Z* = 1,580` has `has_bagua == False` at season end,
     beating every 8-badge route (`<= 1,265`) by `>= 315` pure EXP.

3. `T2_portal_labyrinth_11pairs` (`34` tiles, `26` days, `purchase_exp=0`):
   - Twelve disconnected hex islands joined by a spanning tree of `11` pairs of
     `305` fixed portals (`22` portal endpoints + `1` hub start + `11`
     Training/Boss/Lv6 island prizes), arranged as `5` disjoint multi-hop
     spokes radiating from `Island 0`.
   - Any solver capping portals at `<= 8` or freezing already-activated portals
     gets stranded at spoke tips. Unique optimal `Z* = 1,760` activates all
     `11` (`>= 10`) portal pairs and executes `>= 8` reverse portal hops across
     already-activated portals.

4. `T3_cross_island_relay_and_peninsula_doubleback` (`27` tiles, `25` days, `purchase_exp=2000`):
   - Two unlocked teams (`T0`, `T1`; `total_exp = 5,231 < 5,900` so `T2` stays
     locked) with tight season food (`food_left = 5`).
   - Combines (a) cross-island bridge relay: `Team A` (`0` War Merit) paves a
     10-tile `Lv1` bridge, activates portal `910 -> 2030`, and steps aside onto
     four `0`-EXP `306` camps (`+1,200` food), while `Team B` captures `T_WM`
     (`10` War Merit charges), traverses `Team A`'s occupied bridge via
     `OWN_TERRITORY_MOVE`, and hops `910 -> 2030` (`-1` WM -> `9` left); AND
     (b) a Y-shaped `9`-tile Boss/Lv6 peninsula on `Island 2` where `Team B`
     alone must empty-walk back (`OWN_TERRITORY_MOVE` revisit `>= 2` across
     prong + fork) to boost both prongs (`Z* = 3,231`).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import datetime
from typing import Any, Iterable

from rules_engine import (
    Action,
    ActionKind,
    ExpeditionData,
    MovementFamily,
    POLICY_OPTIMISTIC_100,
    RulesEngine,
    WeeklyRewardPlan,
    apply_buy_level,
    load_data,
    parse_txt_route_actions,
)
from rules_engine.data import Tile, _TileKeyedDict
from rules_engine.engine import _hex_dist_rowcol
from solver.fast_sim import FastSim
from solver.model import SeasonModel, TILE_CAMP, TILE_PORTAL

WEEKLY_PLAN_100_SINGLE = WeeklyRewardPlan((100,), policy="SCENARIO")


def rc_id(row: int, col: int) -> int:
    """Encode `(row, col)` into canonical `row * 100 + col` grid id."""
    return row * 100 + col


def _default_pool_id(tile_type: int, level: int) -> int | None:
    if tile_type in (201, 203):
        return 79992173 + max(1, min(6, level))
    if tile_type == 304:
        return 79992173 + max(1, min(3, level))
    if tile_type == 202:
        return 71000349 if level >= 6 else (71000348 if level >= 5 else 71000347)
    if tile_type == 302:
        return 79992190
    if tile_type == 303:
        return 71000234
    if tile_type == 306:
        return 70111131
    return None


def _build_local_synthetic_engine(
    spec: dict[str, Any],
    *,
    weekly_plan: WeeklyRewardPlan | None = None,
) -> RulesEngine:
    """Build a sealed, zero-gap `RulesEngine` directly from a synthetic map `spec`."""
    base = load_data()
    plan = weekly_plan or spec.get("weekly_plan") or POLICY_OPTIMISTIC_100

    duration_days = int(spec["duration_days"])
    begin_time_local = str(spec.get("begin_time_local", "2026/6/15 5:00"))
    start_tile = int(spec["start_tile"])

    season = deepcopy(base.season)
    season["season_id"] = int(spec.get("season_id", 800))
    season["map_id"] = int(spec.get("map_id", 800))
    season["duration_days"] = duration_days
    season["playable_days"] = duration_days
    season["calendar_window_days"] = duration_days
    season["begin_time_local"] = begin_time_local
    if "daily_action_recovery" in spec:
        season["daily_action_recovery"] = int(spec["daily_action_recovery"])
    if "max_action_storage" in spec:
        season["max_action_storage"] = int(spec["max_action_storage"])

    levels = deepcopy(base.levels)
    init = levels["initial_state_day1"]
    init["team1_start_tile"] = start_tile
    init["initial_occupied"] = [start_tile]
    init["starting_food"]["value"] = int(spec["starting_food"])
    if "team1_start_actions" in spec:
        init["team1_start_actions"] = int(spec["team1_start_actions"])

    daily_food_cfg = spec.get("daily_food")
    for row in levels["levels"]:
        lv = int(row["level"])
        if isinstance(daily_food_cfg, int):
            row["daily_food"] = daily_food_cfg
        elif isinstance(daily_food_cfg, dict):
            th = max(k for k in daily_food_cfg if int(k) <= lv)
            row["daily_food"] = int(daily_food_cfg[th])

    teams = deepcopy(base.teams)
    if "new_team_spawn_actions" in spec:
        teams["new_team_spawn_actions"] = int(spec["new_team_spawn_actions"])

    mv_rules = deepcopy(base.movement_rules)
    mv_rules["teleport_scroll"]["season_start_count"] = int(spec.get("starting_scrolls", 0))
    if "max_scrolls" in spec:
        mv_rules["teleport_scroll"]["max_per_season"] = int(spec["max_scrolls"])

    teleport_pairs = [(int(a), int(b)) for a, b in spec.get("teleport_pairs", ())]
    tp_partner: dict[int, int] = {}
    for a, b in teleport_pairs:
        tp_partner[a] = b
        tp_partner[b] = a

    tile_specs: list[dict[str, Any]] = list(spec["tiles"])
    coords = {int(t["tile_id"]): (int(t["row"]), int(t["col"])) for t in tile_specs}
    nbs_map: dict[int, list[int]] = {tid: [] for tid in coords}
    if spec.get("edges") is not None:
        for a, b in spec["edges"]:
            ia, ib = int(a), int(b)
            nbs_map[ia].append(ib)
            nbs_map[ib].append(ia)
    else:
        tids = sorted(coords)
        for i, a in enumerate(tids):
            ra, ca = coords[a]
            for b in tids[i + 1 :]:
                rb, cb = coords[b]
                if _hex_dist_rowcol(ra, ca, rb, cb) == 1:
                    nbs_map[a].append(b)
                    nbs_map[b].append(a)

    economy = deepcopy(base.economy)
    tiles: dict[int, Tile] = {}
    bagua_ids: list[int] = []
    konoha_ids: list[int] = []
    for t in tile_specs:
        tid = int(t["tile_id"])
        tt = int(t["type"])
        lv = int(t.get("level") or 1)
        rpool = t.get("reward_pool_id", _default_pool_id(tt, lv))
        args = (tp_partner[tid], 0) if tt == 305 and tid in tp_partner else ()
        nbs = tuple(sorted(set(nbs_map[tid])))
        bid = int(t["badge_id"]) if t.get("badge_id") else None
        buff_id = int(t["buff_id"]) if t.get("buff_id") else None
        if bid is not None:
            if 20610001 <= bid <= 20610008:
                bagua_ids.append(bid)
            elif 20610101 <= bid <= 20610103:
                konoha_ids.append(bid)
        type_meta = base.tile_types["types"][str(tt)]
        raw = {
            "tile_id": tid,
            "game_coordinate": {"row": int(t["row"]), "col": int(t["col"])},
            "type": tt,
            "type_name_cn": type_meta["name_cn"],
            "type_name_en": type_meta["name_en"],
            "level": lv,
            "walkable": True,
            "is_barrier": False,
            "args": list(args),
            "reward_pool_id": rpool,
            "badge_id": bid,
            "buff_id": buff_id,
            "normal_neighbors": list(nbs),
            "normal_neighbors_walkable": list(nbs),
        }
        tiles[tid] = Tile(
            tile_id=tid,
            row=int(t["row"]),
            col=int(t["col"]),
            type=tt,
            type_name_cn=type_meta["name_cn"],
            type_name_en=type_meta["name_en"],
            level=lv,
            walkable=True,
            is_barrier=False,
            args=args,
            reward_pool_id=rpool,
            badge_id=bid,
            buff_id=buff_id,
            normal_neighbors=nbs,
            normal_neighbors_walkable=nbs,
            raw=raw,
        )

    tp_endpoints = []
    for a, b in teleport_pairs:
        tp_endpoints.append({"source_tile_id": a, "destination_tile_id": b, "group_id": min(a, b)})
        tp_endpoints.append({"source_tile_id": b, "destination_tile_id": a, "group_id": min(a, b)})

    start_parts = [int(x) for x in begin_time_local.replace("/", "-").split()[0].split("-")]
    start_dt = datetime.date(*start_parts)
    if spec.get("camp_stages"):
        stage_rows = []
        for idx, (d1, d2, food_val) in enumerate(spec["camp_stages"], 1):
            dt1 = start_dt + datetime.timedelta(days=int(d1) - 1)
            dt2 = start_dt + datetime.timedelta(days=int(d2))
            stage_rows.append(
                {
                    "stage": idx,
                    "from": f"{dt1.isoformat()} 05:00",
                    "to": f"{dt2.isoformat()} 05:00",
                    "food": int(food_val),
                    "pool": 70111600 + idx,
                }
            )
    else:
        dt_end = start_dt + datetime.timedelta(days=duration_days + 5)
        stage_rows = [
            {
                "stage": 1,
                "from": f"{start_dt.isoformat()} 05:00",
                "to": f"{dt_end.isoformat()} 05:00",
                "food": 300,
                "pool": 70111601,
            }
        ]

    camp_rows = [
        {"tile_id": int(t["tile_id"]), "level": int(t.get("level") or 1), "food_by_season_stage": stage_rows}
        for t in tile_specs
        if int(t["type"]) == 306
    ]

    wt_rows = []
    sb_map = []
    for w in spec.get("watchtowers", ()):
        wt_tid = int(w["tile_id"])
        aff = list(w.get("affected_tile_ids") or nbs_map.get(wt_tid, ())[:1])
        wt_rows.append({"tile_id": wt_tid, "watchtower_id": wt_tid, "level": int(w["tower_level"]), "affected_tile_ids": aff})
        sb_map.append(
            {
                "tile_id": wt_tid,
                "tower_level": int(w["tower_level"]),
                "buff": str(w["buff"]),
                "count": int(w["count"]),
                "tile_exists": True,
                "tile_type": 304,
            }
        )
    strategic_buffs = deepcopy(base.strategic_buffs)
    strategic_buffs["v12_tower_buff_map"]["mapping"] = sb_map

    boss_rows = [
        {
            "tile_id": int(b["tile_id"]),
            "level": int(b["level"]),
            "name": f"BOSS_{int(b['tile_id'])}",
            "reward_pool_id": _default_pool_id(202, int(b["level"])),
            "rank_exp": int(b["rank_exp"]),
            "grants_teleport_scroll": bool(b.get("grants_teleport_scroll", False)),
            "badge_id": tiles[int(b["tile_id"])].badge_id,
        }
        for b in spec.get("bosses", ())
    ]

    medals = deepcopy(base.medals)
    medals["badges"] = [
        {"tile_id": int(t["tile_id"]), "badge_id": int(t["badge_id"]), "level": int(t.get("level") or 1)}
        for t in tile_specs
        if t.get("badge_id")
    ]
    medals["themes"]["1"]["badge_ids"] = sorted(set(bagua_ids))
    medals["themes"]["1"]["badge_count"] = int(spec.get("bagua_required_count", 8))
    medals["themes"]["3"]["badge_ids"] = sorted(set(konoha_ids))
    medals["themes"]["3"]["badge_count"] = len(set(konoha_ids))

    buffs = deepcopy(base.buffs)
    buffs["trial_tiles"] = [
        {"tile_id": int(t["tile_id"]), "buff_id": int(t["buff_id"])}
        for t in tile_specs
        if int(t["type"]) == 203 and t.get("buff_id")
    ]

    v10 = deepcopy(base.v10)
    v10["blocks"]["training"]["tiles"] = [int(t["tile_id"]) for t in tile_specs if int(t["type"]) == 901]

    syn = ExpeditionData(
        season=season,
        map={"map_id": season["map_id"], "tile_count": len(tiles), "walkable_tiles": len(tiles)},
        tile_types=base.tile_types,
        tiles=tiles,
        normal_edges={},
        teleport_edges={"endpoints": tp_endpoints},
        entities={},
        bosses=_TileKeyedDict({"bosses": boss_rows}, "bosses"),
        watchtowers=_TileKeyedDict({"watchtowers": wt_rows}, "watchtowers"),
        food_tents={"count": len(camp_rows), "camps": camp_rows},
        medals=medals,
        buffs=buffs,
        levels=levels,
        teams=teams,
        patrol=deepcopy(base.patrol),
        movement_rules=mv_rules,
        daily_rules=base.daily_rules,
        weekly_rules=base.weekly_rules,
        season_schedule=base.season_schedule,
        economy=economy,
        protocol_notes=base.protocol_notes,
        unknowns=base.unknowns,
        user_facts=base.user_facts,
        knowledge_base=base.knowledge_base,
        v10=v10,
        strategic_buffs=strategic_buffs,
        solver_policies=base.solver_policies,
        accessory_tiles={"tile_ids": [], "tiles": []},
        season_objective=base.season_objective,
    )
    return RulesEngine(syn, weekly_plan=plan, track_trial_buffs=True)


def build_engine_from_spec(
    spec: dict[str, Any],
    *,
    weekly_plan: WeeklyRewardPlan | None = None,
) -> RulesEngine:
    """Build synthetic `RulesEngine` via `tests.exact_oracle.build_synthetic_engine`."""
    plan = weekly_plan or spec.get("weekly_plan") or POLICY_OPTIMISTIC_100
    try:
        from tests.exact_oracle import build_synthetic_engine
    except ImportError:
        return _build_local_synthetic_engine(spec, weekly_plan=plan)
    return build_synthetic_engine(spec, weekly_plan=plan)


@dataclass(frozen=True)
class TortureMapSpecA:
    """Complete specification, witness builder, and ground-truth expectation for a Torture Map."""

    name: str
    spec: dict[str, Any]
    purchase_exp: int
    weekly_plan: WeeklyRewardPlan
    expected_optimal_pure_exp: int

    def build_engine(self) -> RulesEngine:
        return build_engine_from_spec(self.spec, weekly_plan=self.weekly_plan)

    def build_witness_route(self, eng: RulesEngine | None = None) -> list[str]:
        active_eng = eng if eng is not None else self.build_engine()
        model = SeasonModel.from_engine(active_eng, self.purchase_exp)
        return _WITNESS_BUILDERS[self.name](model)


# ============================================================================
# Map 1: `T1a_late_bagua` (27 walkable tiles, 30 days, Lv1 0-Buy)
# ============================================================================
_T1A_TILES: tuple[dict[str, Any], ...] = (
    {"tile_id": rc_id(21, 21), "row": 21, "col": 21, "type": 201, "level": 1},
    {"tile_id": rc_id(20, 20), "row": 20, "col": 20, "type": 304, "level": 3},
    *(
        {"tile_id": rc_id(20 + i, 19), "row": 20 + i, "col": 19, "type": 201, "level": 6, "badge_id": 20610000 + i}
        for i in range(1, 8)
    ),
    {"tile_id": rc_id(28, 19), "row": 28, "col": 19, "type": 202, "level": 3},
    {"tile_id": rc_id(29, 19), "row": 29, "col": 19, "type": 202, "level": 5},
    {"tile_id": rc_id(29, 20), "row": 29, "col": 20, "type": 202, "level": 5},
    *(
        {"tile_id": rc_id(29, col), "row": 29, "col": col, "type": 306, "level": 1}
        for col in range(18, 12, -1)
    ),
    {"tile_id": rc_id(20, 18), "row": 20, "col": 18, "type": 201, "level": 1, "badge_id": 20610008},
    *(
        {"tile_id": rc_id(row, 20), "row": row, "col": 20, "type": 201, "level": 2}
        for row in range(19, 12, -1)
    ),
    {"tile_id": rc_id(12, 20), "row": 12, "col": 20, "type": 201, "level": 5},
)

T1A_SPEC: dict[str, Any] = {
    "season_id": 801,
    "map_id": 801,
    "duration_days": 30,
    "begin_time_local": "2026/6/15 5:00",
    "start_tile": rc_id(21, 21),
    "starting_food": 696,
    "daily_food": 52,
    "starting_scrolls": 0,
    "max_scrolls": 3,
    "purchase_exp": 0,
    "auto_hex_neighbors": True,
    "team_unlock_levels": ((0, 1), (1, 20)),
    "weekly_plan": WEEKLY_PLAN_100_SINGLE,
    "tiles": _T1A_TILES,
    "watchtowers": (
        {"tile_id": rc_id(20, 20), "tower_level": 3, "buff": "战勋", "count": 10, "affected_tile_ids": [rc_id(21, 19)]},
    ),
    "bosses": (
        {"tile_id": rc_id(28, 19), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(29, 19), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
        {"tile_id": rc_id(29, 20), "level": 5, "rank_exp": 500, "grants_teleport_scroll": False},
    ),
    "camp_stages": ((1, 30, 300),),
}


def _witness_t1a(m: SeasonModel) -> list[str]:
    sim = FastSim(m)
    m_chain = [2020, 2119, 2219, 2319, 2419, 2519, 2619, 2719, 2819, 2919]
    ptr = 0
    while sim.day <= m.season_days:
        while sim.weekly_pool:
            sim.claim_weekly(sim.weekly_pool[0])
        while ptr < len(m_chain):
            idx = m.tile_to_idx[m_chain[ptr]]
            moves = sim.reachable_walk_moves(0)
            if idx in moves and sim.food >= moves[idx][0] + m.challenge_food(idx, has_bagua=sim.has_bagua, has_supply=False):
                assert sim.step_walk(0, idx) and sim.resolve_current_tile(0)
                ptr += 1
            else:
                break
        if sim.teams[1].unlocked and not (sim.occupied_mask & (1 << m.tile_to_idx[2913])):
            for c_tid in (2918, 2917, 2916, 2915, 2914, 2913):
                c_idx = m.tile_to_idx[c_tid]
                assert sim.step_walk(1, c_idx) and sim.resolve_current_tile(1)
            b8_idx = m.tile_to_idx[2018]
            assert sim.step_walk(1, b8_idx) and sim.resolve_current_tile(1)
            m10_idx = m.tile_to_idx[2920]
            assert sim.step_walk(0, m10_idx) and sim.resolve_current_tile(0)
        if sim.has_bagua:
            for v_tid in (1920, 1820, 1720, 1620, 1520, 1420, 1320, 1220):
                v_idx = m.tile_to_idx[v_tid]
                if not (sim.occupied_mask & (1 << v_idx)):
                    moves = sim.reachable_walk_moves(1)
                    if v_idx in moves and sim.food >= moves[v_idx][0] + m.challenge_food(v_idx, has_bagua=True, has_supply=False) and sim.teams[1].ap >= 1:
                        assert sim.step_walk(1, v_idx) and sim.resolve_current_tile(1)
                    else:
                        break
        sim.end_day()
    return list(sim.lines)


# ============================================================================
# Map 2: `T1b_skip_bagua_forever` (27 walkable tiles, 26 days, Lv1 0-Buy)
# ============================================================================
_T1B_TILES: tuple[dict[str, Any], ...] = (
    {"tile_id": rc_id(30, 20), "row": 30, "col": 20, "type": 201, "level": 1},
    *(
        {
            "tile_id": rc_id(30 - i, 20),
            "row": 30 - i,
            "col": 20,
            "type": 202 if i == 17 else 201,
            "level": 3 if i == 17 else 5,
            "badge_id": (20610000 + i) if i <= 7 else None,
        }
        for i in range(1, 18)
    ),
    *(
        {
            "tile_id": rc_id(30 + i, 20),
            "row": 30 + i,
            "col": 20,
            "type": 201,
            "level": 1,
            "badge_id": 20610008 if i == 9 else None,
        }
        for i in range(1, 10)
    ),
)

T1B_SPEC: dict[str, Any] = {
    "season_id": 802,
    "map_id": 802,
    "duration_days": 26,
    "begin_time_local": "2026/6/15 5:00",
    "start_tile": rc_id(30, 20),
    "starting_food": 295,
    "daily_food": 120,
    "starting_scrolls": 0,
    "max_scrolls": 3,
    "purchase_exp": 0,
    "auto_hex_neighbors": True,
    "team_unlock_levels": ((0, 1),),
    "weekly_plan": WEEKLY_PLAN_100_SINGLE,
    "tiles": _T1B_TILES,
    "bosses": (
        {"tile_id": rc_id(13, 20), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
    ),
}


def _witness_t1b(m: SeasonModel) -> list[str]:
    sim = FastSim(m)
    ptr = 1
    while sim.day <= m.season_days:
        while sim.weekly_pool:
            sim.claim_weekly(sim.weekly_pool[0])
        while ptr <= 17:
            idx = m.tile_to_idx[rc_id(30 - ptr, 20)]
            need = 250 if ptr == 17 else 190
            if sim.food >= need and sim.teams[0].ap >= 1:
                assert sim.step_walk(0, idx) and sim.resolve_current_tile(0)
                ptr += 1
            else:
                break
        sim.end_day()
    return list(sim.lines)


# ============================================================================
# Map 3: `T2_portal_labyrinth_11pairs` (34 walkable tiles, 26 days, 11 portal pairs)
# ============================================================================
def _build_t2_layout() -> tuple[tuple[dict[str, Any], ...], tuple[tuple[int, int], ...], tuple[tuple[int, ...], ...]]:
    hub_portals = (1904, 2003, 2103, 2005, 2105)
    tiles: list[dict[str, Any]] = [
        {"tile_id": 2004, "row": 20, "col": 4, "type": 201, "level": 1},
        *({"tile_id": pid, "row": pid // 100, "col": pid % 100, "type": 305, "level": 1} for pid in hub_portals),
    ]
    pairs: list[tuple[int, int]] = []
    spokes: list[tuple[int, ...]] = []
    col_cur = 8
    for s_i in range(4):
        cm, cl = col_cur, col_cur + 4
        col_cur += 8
        tiles.extend(
            [
                {"tile_id": rc_id(10, cm), "row": 10, "col": cm, "type": 305, "level": 1},
                {"tile_id": rc_id(11, cm), "row": 11, "col": cm, "type": 901 if s_i == 0 else 201, "level": 5 if s_i == 0 else 6},
                {"tile_id": rc_id(12, cm), "row": 12, "col": cm, "type": 305, "level": 1},
                {"tile_id": rc_id(10, cl), "row": 10, "col": cl, "type": 305, "level": 1},
                {"tile_id": rc_id(11, cl), "row": 11, "col": cl, "type": 202 if s_i == 0 else 201, "level": 3 if s_i == 0 else 6},
            ]
        )
        pairs.extend([(hub_portals[s_i], rc_id(10, cm)), (rc_id(12, cm), rc_id(10, cl))])
        spokes.append((hub_portals[s_i], rc_id(10, cm), rc_id(11, cm), rc_id(12, cm), rc_id(10, cl), rc_id(11, cl)))

    cm1, cm2, clf = col_cur, col_cur + 4, col_cur + 8
    tiles.extend(
        [
            {"tile_id": rc_id(10, cm1), "row": 10, "col": cm1, "type": 305, "level": 1},
            {"tile_id": rc_id(11, cm1), "row": 11, "col": cm1, "type": 201, "level": 6},
            {"tile_id": rc_id(12, cm1), "row": 12, "col": cm1, "type": 305, "level": 1},
            {"tile_id": rc_id(10, cm2), "row": 10, "col": cm2, "type": 305, "level": 1},
            {"tile_id": rc_id(11, cm2), "row": 11, "col": cm2, "type": 201, "level": 6},
            {"tile_id": rc_id(12, cm2), "row": 12, "col": cm2, "type": 305, "level": 1},
            {"tile_id": rc_id(10, clf), "row": 10, "col": clf, "type": 305, "level": 1},
            {"tile_id": rc_id(11, clf), "row": 11, "col": clf, "type": 201, "level": 6},
        ]
    )
    pairs.extend([(hub_portals[4], rc_id(10, cm1)), (rc_id(12, cm1), rc_id(10, cm2)), (rc_id(12, cm2), rc_id(10, clf))])
    spokes.append(
        (hub_portals[4], rc_id(10, cm1), rc_id(11, cm1), rc_id(12, cm1), rc_id(10, cm2), rc_id(11, cm2), rc_id(12, cm2), rc_id(10, clf), rc_id(11, clf))
    )
    return tuple(tiles), tuple(pairs), tuple(spokes)


_T2_TILES, _T2_PAIRS, _T2_SPOKES = _build_t2_layout()

T2_SPEC: dict[str, Any] = {
    "season_id": 803,
    "map_id": 803,
    "duration_days": 26,
    "begin_time_local": "2026/6/15 5:00",
    "start_tile": 2004,
    "starting_food": 400,
    "daily_food": 110,
    "starting_scrolls": 0,
    "max_scrolls": 3,
    "purchase_exp": 0,
    "auto_hex_neighbors": True,
    "team_unlock_levels": ((0, 1),),
    "weekly_plan": WEEKLY_PLAN_100_SINGLE,
    "tiles": _T2_TILES,
    "teleport_pairs": _T2_PAIRS,
    "bosses": (
        {"tile_id": rc_id(11, 12), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
    ),
}


def _witness_t2(m: SeasonModel) -> list[str]:
    sim = FastSim(m)
    for _ in range(m.season_days - 1):
        while sim.weekly_pool:
            sim.claim_weekly(sim.weekly_pool[0])
        sim.end_day()
    while sim.weekly_pool:
        sim.claim_weekly(sim.weekly_pool[0])
    for sp_i, seq in enumerate(_T2_SPOKES):
        assert sim.step_walk(0, m.tile_to_idx[seq[0]]) and sim.step_portal(0)
        k = 2
        while k < len(seq):
            idx = m.tile_to_idx[seq[k]]
            assert sim.step_walk(0, idx)
            if m.tile_type[idx] == TILE_PORTAL:
                assert sim.step_portal(0)
                k += 2
            else:
                assert sim.resolve_current_tile(0)
                k += 1
        if sp_i < len(_T2_SPOKES) - 1:
            ports = [x for x in seq if m.tile_type[m.tile_to_idx[x]] == TILE_PORTAL]
            for j in range(len(ports) - 1, 0, -2):
                assert sim.step_walk(0, m.tile_to_idx[ports[j]]) and sim.step_portal(0)
    sim.end_day()
    return list(sim.lines)


# ============================================================================
# Map 4: `T3_cross_island_relay_and_peninsula_doubleback` (27 tiles, 25 days, 2 teams)
# ============================================================================
_T3_TILES: tuple[dict[str, Any], ...] = (
    {"tile_id": rc_id(20, 10), "row": 20, "col": 10, "type": 201, "level": 1},
    {"tile_id": rc_id(21, 9), "row": 21, "col": 9, "type": 304, "level": 3},
    *(
        {"tile_id": rc_id(row, 10), "row": row, "col": 10, "type": 201, "level": 1}
        for row in range(19, 9, -1)
    ),
    {"tile_id": rc_id(9, 10), "row": 9, "col": 10, "type": 305, "level": 1},
    {"tile_id": rc_id(20, 30), "row": 20, "col": 30, "type": 305, "level": 1},
    {"tile_id": rc_id(21, 31), "row": 21, "col": 31, "type": 306, "level": 1},
    {"tile_id": rc_id(21, 32), "row": 21, "col": 32, "type": 306, "level": 1},
    {"tile_id": rc_id(22, 33), "row": 22, "col": 33, "type": 306, "level": 1},
    {"tile_id": rc_id(22, 34), "row": 22, "col": 34, "type": 306, "level": 1},
    {"tile_id": rc_id(19, 30), "row": 19, "col": 30, "type": 202, "level": 3},
    {"tile_id": rc_id(18, 30), "row": 18, "col": 30, "type": 202, "level": 3},
    {"tile_id": rc_id(17, 30), "row": 17, "col": 30, "type": 202, "level": 3},
    {"tile_id": rc_id(17, 29), "row": 17, "col": 29, "type": 201, "level": 6},
    {"tile_id": rc_id(16, 28), "row": 16, "col": 28, "type": 201, "level": 6},
    {"tile_id": rc_id(16, 27), "row": 16, "col": 27, "type": 202, "level": 3},
    {"tile_id": rc_id(17, 31), "row": 17, "col": 31, "type": 201, "level": 6},
    {"tile_id": rc_id(16, 32), "row": 16, "col": 32, "type": 201, "level": 6},
    {"tile_id": rc_id(16, 33), "row": 16, "col": 33, "type": 202, "level": 3},
)

T3_SPEC: dict[str, Any] = {
    "season_id": 804,
    "map_id": 804,
    "duration_days": 25,
    "begin_time_local": "2026/6/15 5:00",
    "start_tile": rc_id(20, 10),
    "starting_food": 985,
    "daily_food": 80,
    "starting_scrolls": 0,
    "max_scrolls": 3,
    "purchase_exp": 2000,
    "auto_hex_neighbors": True,
    "team_unlock_levels": ((0, 1), (1, 20)),
    "weekly_plan": WEEKLY_PLAN_100_SINGLE,
    "tiles": _T3_TILES,
    "teleport_pairs": ((rc_id(9, 10), rc_id(20, 30)),),
    "watchtowers": (
        {"tile_id": rc_id(21, 9), "tower_level": 3, "buff": "战勋", "count": 10, "affected_tile_ids": [rc_id(20, 10)]},
    ),
    "bosses": (
        {"tile_id": rc_id(19, 30), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(18, 30), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(17, 30), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(16, 27), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
        {"tile_id": rc_id(16, 33), "level": 3, "rank_exp": 300, "grants_teleport_scroll": False},
    ),
    "camp_stages": ((1, 25, 300),),
}


def _witness_t3(m: SeasonModel) -> list[str]:
    sim = FastSim(m)
    assert sim.buy_level(0, m.purchase_exp)
    for _ in range(m.season_days - 1):
        while sim.weekly_pool:
            sim.claim_weekly(sim.weekly_pool[0])
        sim.end_day()
    while sim.weekly_pool:
        sim.claim_weekly(sim.weekly_pool[0])
    for row in range(19, 9, -1):
        assert sim.step_walk(0, m.tile_to_idx[rc_id(row, 10)]) and sim.resolve_current_tile(0)
    assert sim.step_walk(0, m.tile_to_idx[rc_id(9, 10)]) and sim.step_portal(0)
    for cid in (2131, 2132, 2233, 2234):
        assert sim.step_walk(0, m.tile_to_idx[cid]) and sim.resolve_current_tile(0)
    assert sim.step_walk(1, m.tile_to_idx[rc_id(21, 9)]) and sim.resolve_current_tile(1)
    assert sim.step_walk(1, m.tile_to_idx[rc_id(9, 10)]) and sim.step_portal(1)
    for yid in (1930, 1830, 1730, 1729, 1628, 1627, 1731, 1632, 1633):
        assert sim.step_walk(1, m.tile_to_idx[yid]) and sim.resolve_current_tile(1)
    sim.end_day()
    return list(sim.lines)


_WITNESS_BUILDERS = {
    "T1a_late_bagua": _witness_t1a,
    "T1b_skip_bagua_forever": _witness_t1b,
    "T2_portal_labyrinth_11pairs": _witness_t2,
    "T3_cross_island_relay_and_peninsula_doubleback": _witness_t3,
}

T1A_LATE_BAGUA = TortureMapSpecA(
    name="T1a_late_bagua",
    spec=T1A_SPEC,
    purchase_exp=0,
    weekly_plan=WEEKLY_PLAN_100_SINGLE,
    expected_optimal_pure_exp=3323,
)
T1B_SKIP_BAGUA_FOREVER = TortureMapSpecA(
    name="T1b_skip_bagua_forever",
    spec=T1B_SPEC,
    purchase_exp=0,
    weekly_plan=WEEKLY_PLAN_100_SINGLE,
    expected_optimal_pure_exp=1580,
)
T2_PORTAL_LABYRINTH_11PAIRS = TortureMapSpecA(
    name="T2_portal_labyrinth_11pairs",
    spec=T2_SPEC,
    purchase_exp=0,
    weekly_plan=WEEKLY_PLAN_100_SINGLE,
    expected_optimal_pure_exp=1760,
)
T3_CROSS_ISLAND_RELAY_AND_PENINSULA_DOUBLEBACK = TortureMapSpecA(
    name="T3_cross_island_relay_and_peninsula_doubleback",
    spec=T3_SPEC,
    purchase_exp=2000,
    weekly_plan=WEEKLY_PLAN_100_SINGLE,
    expected_optimal_pure_exp=3231,
)

TORTURE_MAPS_A: tuple[TortureMapSpecA, ...] = (
    T1A_LATE_BAGUA,
    T1B_SKIP_BAGUA_FOREVER,
    T2_PORTAL_LABYRINTH_11PAIRS,
    T3_CROSS_ISLAND_RELAY_AND_PENINSULA_DOUBLEBACK,
)
TORTURE_MAPS_A_BY_NAME: dict[str, TortureMapSpecA] = {m.name: m for m in TORTURE_MAPS_A}


def inspect_route_mechanics(
    eng: RulesEngine,
    lines: Iterable[str],
    *,
    purchase_exp: int = 0,
) -> dict[str, Any]:
    """Strictly replay `lines` on `eng` (`allow_gaps=False`) and audit torture mechanics."""
    RulesEngine.clear_movement_caches()
    s = eng.initial_state()
    tp_map = eng.data.teleport_map

    occupied_by_team: dict[int, int] = {}
    team_tile_visits: dict[int, dict[int, int]] = {0: {s.team(0).tile_id: 1}}
    portal_dirs: dict[int, set[tuple[int, int]]] = {}
    reused_portal_hops = 0
    cross_team_shared_tiles: set[int] = set()
    single_team_revisit_otm_moves = 0
    total_otm_food = 0
    camp_food = 0
    war_merit_bonus = 0
    bagua_day: int | None = None

    chunks: list[tuple[int | None, list[str]]] = []
    cur_day: int | None = None
    cur_buf: list[str] = []
    for raw in lines:
        txt = raw.lstrip("\ufeff").strip()
        if not txt:
            continue
        if txt.startswith("Day"):
            if cur_day is not None or cur_buf:
                chunks.append((cur_day, cur_buf))
            cur_day = int(txt.removeprefix("Day").split()[0].rstrip(":"))
            cur_buf = []
        else:
            cur_buf.append(raw)
    if cur_day is not None or cur_buf:
        chunks.append((cur_day, cur_buf))

    def _select(st, tid: int):
        if st.current_team_id == tid:
            return st
        return eng.apply(st, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state

    for header_day, raw_buf in chunks:
        if header_day is not None and s.day != header_day:
            raise ValueError(f"Day header mismatch: expected Day {s.day}, got Day {header_day}")
        prev_act: dict[str, Any] | None = None
        for act in parse_txt_route_actions(raw_buf):
            cmd = act["kind"]
            tid = act["team_id"]
            target = act["target_tile_id"]
            if cmd == "BUY_LEVEL":
                before_ids = {t.team_id for t in s.teams if t.unlocked}
                s = apply_buy_level(eng, s, tid, act["amount"])
                for t in s.teams:
                    if t.unlocked and t.team_id not in before_ids:
                        team_tile_visits.setdefault(t.team_id, {})[t.tile_id] = 1
            elif cmd == "SELECT_TEAM":
                s = _select(s, tid)
            elif cmd == "CLAIM_WEEKLY":
                before_ids = {t.team_id for t in s.teams if t.unlocked}
                s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
                for t in s.teams:
                    if t.unlocked and t.team_id not in before_ids:
                        team_tile_visits.setdefault(t.team_id, {})[t.tile_id] = 1
            elif cmd in ("PATROL", "END_DAY"):
                s = eng.apply(s, Action(ActionKind[cmd]), allow_gaps=False).state
            elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT"):
                s = _select(s, tid)
                src = s.team(tid).tile_id
                fam = MovementFamily[act["family"]] if act["family"] else None
                was_group_active = cmd == "TELEPORT" and min(src, target) in s.activated_teleport_groups
                res = eng.apply(
                    s,
                    Action(ActionKind[cmd], team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                if cmd == "MOVE":
                    otm_part = (
                        res.food_spent
                        if target in s.occupied_tiles
                        else max(0, res.food_spent - eng.move_food_cost(s, target))
                    )
                    total_otm_food += otm_part
                    path = res.breakdown.move_path if res.breakdown else [src, target]
                    vmap = team_tile_visits.setdefault(tid, {})
                    revisited_own = False
                    for step_tile in path[1:]:
                        owner = occupied_by_team.get(step_tile)
                        if owner is not None and owner != tid:
                            cross_team_shared_tiles.add(step_tile)
                        if step_tile in s.occupied_tiles and vmap.get(step_tile, 0) >= 1:
                            revisited_own = True
                        vmap[step_tile] = vmap.get(step_tile, 0) + 1
                    if fam is MovementFamily.OWN_TERRITORY_MOVE and len(path) >= 4 and revisited_own:
                        single_team_revisit_otm_moves += 1
                elif cmd == "TELEPORT":
                    grp = min(src, target)
                    portal_dirs.setdefault(grp, set()).add((src, target))
                    if was_group_active:
                        reused_portal_hops += 1
                    else:
                        if src not in occupied_by_team:
                            occupied_by_team[src] = tid
                        if target not in occupied_by_team:
                            occupied_by_team[target] = tid
                    vmap = team_tile_visits.setdefault(tid, {})
                    vmap[target] = vmap.get(target, 0) + 1
                else:
                    vmap = team_tile_visits.setdefault(tid, {})
                    vmap[target] = vmap.get(target, 0) + 1
                s = res.state
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if (
                    cmd == "OCCUPY"
                    and prev_act is not None
                    and prev_act["kind"] == "TELEPORT"
                    and prev_act["team_id"] == tid
                    and prev_act["target_tile_id"] == target
                    and target in tp_map
                ):
                    prev_act = act
                    continue
                s = _select(s, tid)
                had_bagua = eng.has_bagua(s)
                before_ids = {t.team_id for t in s.teams if t.unlocked}
                res = eng.apply(s, Action(ActionKind[cmd], team_id=tid, target_tile_id=target), allow_gaps=False)
                if cmd == "OCCUPY" and eng.data.tiles[target].type == TILE_CAMP:
                    camp_food += res.state.food - s.food + res.food_spent
                if res.breakdown and res.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += res.breakdown.war_merit_bonus_exp
                occupied_by_team.setdefault(target, tid)
                s = res.state
                for t in s.teams:
                    if t.unlocked and t.team_id not in before_ids:
                        team_tile_visits.setdefault(t.team_id, {})[t.tile_id] = 1
                if not had_bagua and eng.has_bagua(s):
                    bagua_day = s.day
            else:
                raise ValueError(f"Unsupported route command: {cmd}")
            prev_act = act

    if not eng.season_over(s) or s.day - 1 != eng.season_days:
        raise ValueError(f"Route did not close full season ({s.day - 1}/{eng.season_days})")
    if s.purchased_exp != purchase_exp:
        raise ValueError(f"Expected purchased_exp={purchase_exp}, got {s.purchased_exp}")

    max_visits = max((cnt for vmap in team_tile_visits.values() for cnt in vmap.values()), default=1)
    bidir_pairs = sum(1 for dirs in portal_dirs.values() if len(dirs) >= 2)

    return {
        "pure_exp": s.pure_exp,
        "exp": s.exp,
        "purchased_exp": s.purchased_exp,
        "food_left": s.food,
        "occupied_count": len(s.occupied_tiles),
        "closed_days": s.day - 1,
        "season_over": eng.season_over(s),
        "has_bagua": eng.has_bagua(s),
        "bagua_day": bagua_day,
        "war_merit_bonus": war_merit_bonus,
        "camp_food": camp_food,
        "total_otm_food": total_otm_food,
        "activated_portals": len(s.activated_teleport_groups),
        "bidirectional_portal_pairs": bidir_pairs,
        "reused_portal_hops": reused_portal_hops,
        "cross_team_shared_tiles_count": len(cross_team_shared_tiles),
        "single_team_revisit_otm_moves": single_team_revisit_otm_moves,
        "max_single_team_tile_visits": max_visits,
    }
