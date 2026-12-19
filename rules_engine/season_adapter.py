"""Universal Cross-Season Adapter & Strict Verifier for S23-S26 (Maps 27-30).

Supports both:
  - Lv1 (0-Buy, purchase_exp = 0)
  - Lv190 (Max-Buy, purchase_exp = 19,000, or any intermediate warrant threshold)
across S23, S24, S25, and S26 under the official RulesEngine.
"""
from __future__ import annotations

import copy
from collections import Counter
import json
from pathlib import Path
import re

from .data import ExpeditionData, Tile, _TileKeyedDict, load_data
from .engine import RulesEngine
from .movement import MovementFamily, clear_reachable_cache
from .policy import FixedTeleportPolicy, RulePolicy
from .season_archive import load_archive
from .state import Action, ActionKind, GameState
from .topology import MovementGraph
from .weekly import CANONICAL_PLAN, POLICY_OPTIMISTIC_100, WeeklyRewardPlan

SCENARIO_CONDITIONAL_POSITION_ONLY = "conditional_fixed_teleport_position_only_v48"


TYPE_NAMES_CN = {
    101: "屏障",
    201: "普通战斗",
    202: "首领战斗",
    203: "试炼场",
    302: "远征商人",
    303: "遗迹石板",
    304: "瞭望塔",
    305: "传送点",
    306: "远征营地",
    901: "历练之地",
}

TYPE_NAMES_EN = {
    101: "Barrier",
    201: "Normal battle",
    202: "Boss battle",
    203: "Trial ground",
    302: "Expedition merchant",
    303: "Ruin tablet (quiz)",
    304: "Watchtower",
    305: "Teleport point",
    306: "Expedition camp",
    901: "Trial-of-experience ground",
}

DEFAULT_S25_START_GRID = 5733  # SERVER_DYNAMIC_DEFAULT_CANDIDATE
S25_HUMAN_START_GRID = 5442  # VERIFIED_FROM_S25_HUMAN_SCREENSHOT
S25_HUMAN_START_NEIGHBORS = frozenset({5342, 5441, 5443, 5541})
DEFAULT_S25_TOWER_BUFFS = {
    5045: "迅疾",  # tower_id 133, Lv1 (SERVER_DYNAMIC_DEFAULT_CANDIDATE)
    5536: "迅疾",  # tower_id 134, Lv1 (SERVER_DYNAMIC_DEFAULT_CANDIDATE)
    4537: "战勋",  # tower_id 135, Lv2 (VIDEO_CONFIRMED_S25_DAY22)
    4822: "兵粮",  # tower_id 136, Lv2 (SERVER_DYNAMIC_DEFAULT_CANDIDATE)
    3317: "战勋",  # tower_id 137, Lv3 (SERVER_DYNAMIC_DEFAULT_CANDIDATE)
    3830: "兵粮",  # tower_id 138, Lv3 (VIDEO_CONFIRMED_S25_DAY11_12)
}
# S26 values read from the live account map tile detail through ADB.
DEFAULT_S26_START_GRID = 4730  # LIVE_UI_INFERRED_FROM_ADB_GRID_SELECTION
DEFAULT_S26_TOWER_BUFFS = {
    2543: "兵粮",  # Lv3, live tile detail
    2815: "兵粮",  # Lv3, live tile detail
    3722: "战勋",  # Lv2, live tile detail
    3638: "战勋",  # Lv2, live tile detail
    5325: "迅疾",  # Lv1, live tile detail
    5334: "迅疾",  # Lv1, live tile detail
}
STEPS_BY_TOWER_LEVEL = {1: 5, 2: 8, 3: 10}


def load_archive_expedition_data(
    season_id: int,
    *,
    start_grid_override: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
) -> ExpeditionData:
    """Convert an archived season profile and map into full ExpeditionData."""
    s24 = load_data()
    arch = load_archive(season_id)
    prof = arch.profile

    tiles: dict[int, Tile] = {}
    for tid, at in sorted(arch.tiles.items()):
        det = arch.tile_detail(tid)
        cn = TYPE_NAMES_CN.get(at.type, "未知")
        en = TYPE_NAMES_EN.get(at.type, "Unknown")
        walkable = at.walkable
        nbs = arch.normal_neighbors(tid, walkable_only=False)
        nbs_walk = arch.normal_neighbors(tid, walkable_only=True)
        raw = {
            "tile_id": tid,
            "game_coordinate": {"row": at.row, "col": at.col},
            "type": at.type,
            "type_name_cn": cn,
            "type_name_en": en,
            "level": at.level,
            "walkable": walkable,
            "is_barrier": not walkable,
            "args": list(at.args),
            "reward_pool_id": at.reward_pool_id,
            "badge_id": at.badge_id,
            "buff_id": at.buff_id,
            "show_ornament": at.ornament,
            "normal_neighbors": list(nbs),
            "normal_neighbors_walkable": list(nbs_walk),
            "detail": det,
        }
        tiles[tid] = Tile(
            tile_id=tid,
            row=at.row,
            col=at.col,
            type=at.type,
            type_name_cn=cn,
            type_name_en=en,
            level=at.level,
            walkable=walkable,
            is_barrier=not walkable,
            args=at.args,
            reward_pool_id=at.reward_pool_id,
            badge_id=at.badge_id,
            buff_id=at.buff_id,
            normal_neighbors=nbs,
            normal_neighbors_walkable=nbs_walk,
            raw=raw,
        )

    season_data_root = Path(__file__).resolve().parent.parent / "season_data" / f"s{season_id}"
    static_cfg_path = season_data_root / f"S{season_id}_SEASON_STATIC.json"
    static_cfg = (
        json.loads(static_cfg_path.read_text(encoding="utf-8"))
        if static_cfg_path.exists()
        else {}
    )
    s_info = prof.season_info if prof is not None else {}

    season = copy.deepcopy(s24.season)
    season["season_id"] = season_id
    season["map_id"] = arch.map_id
    season["begin_time_local"] = arch.season_window["begin_time_local"]
    season["end_time_local"] = arch.season_window["end_time_local"]
    season["duration_days"] = int(arch.playable_days["value"])
    season["exp_per_level"] = int(static_cfg.get("upgradeNeed", 100))
    season["daily_action_recovery"] = int(static_cfg.get("actionTimes", 6))
    season["max_action_storage"] = int(static_cfg.get("maxActionTimes", 18))
    season["daily_team_reconfigure_times"] = int(static_cfg.get("disposeTimes", 1))
    season["camp_times"] = int(static_cfg.get("campTimes", 1))
    season["assist_times"] = int(static_cfg.get("assistTimes", 3))
    season["max_team_buffs"] = int(static_cfg.get("buffNum", 6))
    season["rank_id"] = int(s_info.get("rank_id") or static_cfg.get("rankId") or 110)

    odd_linked_defaults = {
        "draw": int(static_cfg.get("drawActivityId", 210011)),
        "shop": int(static_cfg.get("shopActivityId", 210012)),
        "rank": int(static_cfg.get("enseiRankActivityId", 210013)),
        "exchange": int(static_cfg.get("exchangeActivityId", 210015)),
        "task": int(static_cfg.get("enseiTaskActivityId", 210016)),
    }
    season["linked_activities"] = dict(s_info.get("linked_activities") or odd_linked_defaults)
    season["raw_config_row"] = dict(static_cfg)

    map_meta = copy.deepcopy(s24.map)
    map_meta["map_id"] = arch.map_id
    map_meta["tile_count"] = len(tiles)
    if season_id == 26:
        season["duration_days_status"] = arch.playable_days["status"]
        season["_meta"] = {"season_id": season_id, "source": static_cfg_path.name}
        map_meta["_meta"] = {"season_id": season_id, "source": "season26.json"}
        map_meta["image_registration"] = {
            "map_id": arch.map_id, "image": None,
            "image_width": arch.map["width"], "image_height": arch.map["height"],
            "evidence": arch.map["registration_status"],
            **{key: arch.map[key] for key in ("x0", "y0", "dx", "dy", "stagger")},
        }
    walkable_count = sum(1 for t in tiles.values() if t.walkable)
    map_meta["walkable_tiles"] = map_meta["walkable_count"] = walkable_count
    map_meta["barrier_tiles"] = map_meta["barrier_count"] = len(tiles) - walkable_count
    type_counts = Counter(str(t.type) for t in tiles.values())
    map_meta["type_counts"] = map_meta["counts_by_type"] = dict(sorted(type_counts.items()))
    map_meta["level_counts"] = dict(Counter(str(t.level) for t in tiles.values()))
    map_meta["teleport_endpoint_count"] = len(arch.teleport_map)

    endpoints = []
    for src, dst in sorted(arch.teleport_map.items()):
        endpoints.append({
            "source_tile_id": src,
            "destination_tile_id": dst,
            "group_id": min(src, dst),
        })
    teleport_edges = {"endpoints": endpoints}

    boss_by_grid = prof.bosses_by_grid if prof is not None else {}
    boss_list = []
    for tid, t in sorted(tiles.items()):
        if t.type == 202:
            det = arch.tile_detail(tid)
            pinfo = arch.reward_pools_by_id.get(t.reward_pool_id or 0, {})
            exp = det.get("base_reward_pool_exp")
            if exp is None:
                exp = pinfo.get("pass_exp")
            if exp is None:
                exp = {3: 300, 5: 500, 6: 1000}[t.level]
            drops = pinfo.get("guaranteed_drops") or det.get("guaranteed_drops") or []
            grants_scroll = (
                any(int(d.get("item_id", 0)) == 20600008 for d in drops)
                if drops
                else (t.level == 6)
            )
            boss_meta = boss_by_grid.get(tid, {})
            boss_list.append({
                "tile_id": tid,
                "level": t.level,
                "name": (
                    det.get("special_reward_name")
                    or boss_meta.get("tier")
                    or f"BOSS_Lv{t.level}"
                ),
                "reward_pool_id": t.reward_pool_id,
                "rank_exp": int(exp),
                "grants_teleport_scroll": grants_scroll,
                "badge_id": t.badge_id,
            })
    bosses = _TileKeyedDict({"bosses": boss_list}, "bosses")

    wt_list = []
    sb_mapping = []
    default_buffs = (
        DEFAULT_S25_TOWER_BUFFS if season_id == 25
        else DEFAULT_S26_TOWER_BUFFS if season_id == 26
        else {}
    )
    overrides = tower_buff_override or {}
    if overrides:
        default_buffs = {**default_buffs, **overrides}

    wt_items = sorted(arch.watchtowers_by_tile.items())
    if not wt_items:
        wt_items = [
            (tid, {"grid_id": tid, "level": t.level, "tower_config_id": t.args[0] if t.args else tid})
            for tid, t in sorted(tiles.items()) if t.type == 304
        ]

    for gid, w in wt_items:
        lvl = int(w.get("level") or tiles[gid].level)
        aff = [int(x) for x in (w.get("watchtower_affected_grid_ids") or [])]
        if not aff:
            raise ValueError(
                f"Missing verified watchtower_affected_grid_ids for S{season_id} watchtower {gid}"
            )
        has_override = gid in overrides
        gain_from_archive = w.get("watchtower_strategic_gain_name")
        if has_override:
            gain_cn = overrides[gid]
            gain_status = "SERVER_DYNAMIC_OVERRIDE"
        elif gain_from_archive:
            gain_cn = gain_from_archive
            gain_status = str(
                w.get("strategic_gain_status")
                or ("GUIDE_AND_VIDEO_SUPPORTED" if season_id == 23 else "VERIFIED")
            )
        elif gid in default_buffs:
            gain_cn = default_buffs[gid]
            gain_status = "SERVER_DYNAMIC_DEFAULT_CANDIDATE"
        else:
            gain_cn = {1: "迅疾", 2: "兵粮", 3: "战勋"}[lvl]
            gain_status = "FALLBACK_BY_TOWER_LEVEL"
        gain_en = {"迅疾": "swift", "兵粮": "supply", "战勋": "war_merit"}[gain_cn]
        steps = int(w.get("watchtower_gain_step_count") or STEPS_BY_TOWER_LEVEL[lvl])
        wt_list.append({
            "tile_id": gid,
            "watchtower_id": int(w.get("tower_config_id", gid)),
            "level": lvl,
            "affected_tile_ids": aff,
            "strategic_gain_name": gain_cn,
            "strategic_gain_steps": steps,
            "strategic_gain_status": gain_status,
        })
        sb_mapping.append({
            "tile_id": gid,
            "tower_level": lvl,
            "buff": gain_cn,
            "buff_en": gain_en,
            "count": steps,
            "tile_exists": True,
            "tile_type": 304,
            "tile_level_in_client_config": lvl,
            "tower_level_agrees_with_client_config": True,
            "source_status": gain_status,
        })
    watchtowers = _TileKeyedDict({"watchtowers": wt_list}, "watchtowers")

    war_merit_pct = 50 if season_id == 23 else 40
    if prof is not None and prof.exp_and_progression.get("war_merit_exp_bonus_percent") is not None:
        war_merit_pct = int(prof.exp_and_progression["war_merit_exp_bonus_percent"])

    strategic_buffs = copy.deepcopy(s24.strategic_buffs)
    strategic_buffs["v12_tower_buff_map"]["mapping"] = sb_mapping
    strategic_buffs["v12_tower_buff_map"]["status"] = (
        ("SERVER_DYNAMIC_OVERRIDE" if overrides else "SERVER_DYNAMIC_WATCHTOWER_RESULT")
        if season_id in (25, 26)
        else "ARCHIVE_VERIFIED"
    )
    strategic_buffs["v12_war_merit_scope"]["value_percent"] = war_merit_pct
    strategic_buffs["types"]["战勋"]["effect"] = f"Rank EXP +{war_merit_pct}%"

    raw_stages = arch.camp_food_stages()
    if not raw_stages:
        raise ValueError(f"Missing verified camp_food_stages for S{season_id}")
    camp_stages = []
    for st in raw_stages:
        stage_num = int(st["stage"])
        camp_stages.append({
            "stage": stage_num,
            "from": st["from"],
            "to": st.get("to") or st["to_exclusive"],
            "food": int(st["food"] if st.get("food") is not None else st["camp_food"]),
            "pool": int(st.get("pool") or (70111600 + stage_num)),
        })

    camp_list = []
    for tid, t in sorted(tiles.items()):
        if t.type == 306:
            camp_list.append({
                "tile_id": tid,
                "level": t.level,
                "food_by_season_stage": camp_stages,
            })
    food_tents = {"camps": camp_list}

    medals = copy.deepcopy(s24.medals)
    badge_list = []
    theme_ids_map: dict[str, list[int]] = {"1": [], "2": [], "3": []}
    for tid, t in sorted(tiles.items()):
        if t.badge_id:
            det = arch.tile_detail(tid)
            cat = det.get("badge_category", "")
            badge_entry = {
                "tile_id": tid,
                "badge_id": t.badge_id,
                "level": t.level,
                "theme_name": cat,
            }
            if det.get("badge_name"):
                badge_entry["name"] = det["badge_name"]
            badge_list.append(badge_entry)
            if cat == "八卦" or (20610001 <= t.badge_id <= 20610008):
                theme_ids_map["1"].append(t.badge_id)
            elif cat == "晓" or (20610201 <= t.badge_id <= 20610204):
                theme_ids_map["2"].append(t.badge_id)
            elif cat == "木叶" or (20610101 <= t.badge_id <= 20610103):
                theme_ids_map["3"].append(t.badge_id)
    medals["badges"] = badge_list
    for t_key, b_ids in theme_ids_map.items():
        if b_ids and t_key in medals.get("themes", {}):
            medals["themes"][t_key]["badge_ids"] = sorted(b_ids)
            medals["themes"][t_key]["badge_count"] = len(b_ids)

    buffs = copy.deepcopy(s24.buffs)
    buffs["max_buffs_per_team"] = season["max_team_buffs"]
    trials_by_grid = (
        {int(tr["grid_id"]): tr for tr in prof.trials if "grid_id" in tr}
        if prof is not None
        else {}
    )
    trial_list = []
    for tid, t in sorted(tiles.items()):
        if t.type == 203:
            det = arch.tile_detail(tid)
            tr_meta = trials_by_grid.get(tid, {})
            trial_entry = {
                "tile_id": tid,
                "level": t.level,
                "buff_id": t.buff_id,
                "reward_pool_id": t.reward_pool_id,
            }
            title = det.get("trial_buff_name") or tr_meta.get("buff_name")
            desc = det.get("trial_buff_desc") or tr_meta.get("buff_desc")
            rounds = det.get("trial_buff_rounds", tr_meta.get("buff_rounds"))
            if title:
                trial_entry["buff_title"] = title
            if desc:
                trial_entry["buff_desc"] = desc
            if rounds is not None:
                trial_entry["buff_round_limit"] = rounds
            trial_list.append(trial_entry)
    buffs["trial_tiles"] = trial_list

    economy = copy.deepcopy(s24.economy)
    pools = economy["tile_reward_pool_contents"]
    descs = economy["tile_reward_pool_descs"]
    exp_items = economy.setdefault("expedition_items", {})
    for p_id, p_info in arch.reward_pools_by_id.items():
        pid_str = str(p_id)
        drops = p_info.get("guaranteed_drops", [])
        pools[pid_str] = [
            {"ItemID": int(d["item_id"]), "ItemCount": int(d["quantity"])}
            for d in drops
        ]
        descs[pid_str] = p_info.get("name", f"S{season_id}_Pool_{p_id}")
        for d in drops:
            item_str = str(int(d["item_id"]))
            if item_str not in exp_items and d.get("item_name"):
                exp_items[item_str] = {"id": int(d["item_id"]), "name": d["item_name"]}

    start_tid = start_grid_override
    if start_tid is None and prof is not None and prof.start_grid is not None:
        start_tid = int(prof.start_grid)
    if start_tid is None:
        start_tid = (
            1039 if season_id == 23
            else DEFAULT_S25_START_GRID if season_id == 25
            else DEFAULT_S26_START_GRID
        )

    levels = copy.deepcopy(s24.levels)
    levels["exp_per_level"] = season["exp_per_level"]
    if season_id == 26:
        table = json.loads((season_data_root / "S26_LEVELS.json").read_text(encoding="utf-8"))
        rows = table["levels"]
        if table["season_id"] != season_id or not rows or any(
            row["seasonId"] != season_id or row["level"] != n
            for n, row in enumerate(rows, 1)
        ):
            raise ValueError("Invalid S26 level table")
        levels["_meta"] = {"season_id": season_id, "source": table["source"]}
        levels["max_configured_level"] = len(rows)
        levels["levels"] = [
            {
                "level": row["level"],
                "cumulative_exp_required": (row["level"] - 1) * season["exp_per_level"],
                "daily_food": row["foodDaily"], "patrol_grid_count": row["patrolGridCount"],
                "team_count": row["teamCount"],
                "silver_reward_ids": row["silverRewardId"], "silver_reward_nums": row["silverRewardNum"],
                "gold_reward_ids": row["goldRewardId"], "gold_reward_nums": row["goldRewardNum"],
            }
            for row in rows
        ]
        opening = prof.opening_state
        levels["initial_state_day1"] = {
            "level": 1, "exp": 0, "display": f"0/{season['exp_per_level']}",
            "source": "season_data/s26/S26_LIVE_MAP_STATE.json",
            "team1_start_tile_evidence": ("SCENARIO_OVERRIDE" if start_grid_override is not None
                                          else opening["start_grid_status"]),
            "team1_start_actions": season["daily_action_recovery"],
            "starting_food": {"value": int(opening["starting_food"]),
                              "status": opening["starting_food_status"]},
        }
    else:
        levels["initial_state_day1"]["starting_food"]["value"] = 6800
    levels["initial_state_day1"]["team1_start_tile"] = start_tid
    levels["initial_state_day1"]["initial_occupied"] = [start_tid]

    orn_by_grid = prof.ornaments_by_grid if prof is not None else {}
    acc_ids = [tid for tid, at in sorted(arch.tiles.items()) if at.ornament]
    acc_tiles_list = []
    for tid in acc_ids:
        det = arch.tile_detail(tid)
        ometa = orn_by_grid.get(tid, {})
        entry = {
            "tile_id": tid,
            "level": tiles[tid].level,
            "reward_pool_id": tiles[tid].reward_pool_id,
        }
        oname = det.get("special_reward_name") or ometa.get("name")
        oitem = det.get("client_ornament_item_id") or ometa.get("item_id")
        if oname:
            entry["name"] = oname
        if oitem is not None:
            entry["client_ornament_item_id"] = int(oitem)
            oitem_str = str(int(oitem))
            if oitem_str not in exp_items and oname:
                exp_items[oitem_str] = {"id": int(oitem), "name": oname}
        acc_tiles_list.append(entry)
    acc_tiles = {"tile_ids": acc_ids, "tiles": acc_tiles_list}

    def _fmt_win(raw_dt: str) -> str:
        date_p, time_p = raw_dt.strip().split()
        yy, mm, dd = (int(part) for part in date_p.replace("-", "/").split("/"))
        hh, mi = (int(part) for part in time_p.split(":")[:2])
        return f"{yy:04d}-{mm:02d}-{dd:02d} {hh:02d}:{mi:02d}:00"

    win_begin = _fmt_win(season["begin_time_local"])
    win_end = _fmt_win(season["end_time_local"])
    season_schedule = copy.deepcopy(s24.season_schedule)
    season_schedule["season_begin"] = season["begin_time_local"]
    season_schedule["season_end"] = season["end_time_local"]
    season_schedule["camp_food_stages"] = copy.deepcopy(camp_stages)
    season_schedule["linked_activity_windows"] = {
        f"{act_kind}_{act_id}": {"begin": win_begin, "end": win_end}
        for act_kind, act_id in season["linked_activities"].items()
    }
    if isinstance(season_schedule.get("leaderboard"), dict):
        season_schedule["leaderboard"]["reward_mail_time"] = None
        season_schedule["leaderboard"]["reward_mail_time_evidence"] = "UNKNOWN"
        season_schedule["leaderboard"]["event_close_time"] = win_end[:-3]
        season_schedule["leaderboard"]["scoring_cutoff"] = None
        season_schedule["leaderboard"]["scoring_cutoff_status"] = "UNKNOWN"

    v10 = copy.deepcopy(s24.v10)
    blocks = v10.get("blocks", {})
    if isinstance(blocks.get("camp"), dict):
        blocks["camp"].setdefault("food_by_season_stage", {})["stages"] = copy.deepcopy(camp_stages)
    if isinstance(blocks.get("training"), dict):
        blocks["training"]["tiles"] = [tid for tid, t in sorted(tiles.items()) if t.type == 901]
    if isinstance(blocks.get("bosses"), dict):
        blocks["bosses"]["rank_exp"] = {str(b["tile_id"]): int(b["rank_exp"]) for b in boss_list}
        blocks["bosses"]["scroll_bonus_tiles"] = [
            int(b["tile_id"]) for b in boss_list if b.get("grants_teleport_scroll")
        ]

    data = ExpeditionData(
        season=season,
        map=map_meta,
        tile_types=copy.deepcopy(s24.tile_types),
        tiles=tiles,
        normal_edges={},
        teleport_edges=teleport_edges,
        entities=copy.deepcopy(s24.entities),
        bosses=bosses,
        watchtowers=watchtowers,
        food_tents=food_tents,
        medals=medals,
        buffs=buffs,
        levels=levels,
        teams=copy.deepcopy(s24.teams),
        patrol=copy.deepcopy(s24.patrol),
        movement_rules=copy.deepcopy(s24.movement_rules),
        daily_rules=copy.deepcopy(s24.daily_rules),
        weekly_rules=copy.deepcopy(s24.weekly_rules),
        season_schedule=season_schedule,
        economy=economy,
        protocol_notes=copy.deepcopy(s24.protocol_notes),
        unknowns=copy.deepcopy(s24.unknowns),
        user_facts=copy.deepcopy(s24.user_facts),
        knowledge_base=copy.deepcopy(s24.knowledge_base),
        v10=v10,
        strategic_buffs=strategic_buffs,
        solver_policies=copy.deepcopy(s24.solver_policies),
        accessory_tiles=acc_tiles,
        season_objective=copy.deepcopy(s24.season_objective),
    )

    graph = MovementGraph.from_data(data)
    map_meta["regions_normal_adjacency_only"] = [
        dict(row, region_id=row["index"]) for row in graph.component_summary()
    ]
    # Merge only for the portal-inclusive summary. Walking uses the original graph.
    groups = [{i} for i in range(len(graph.components))]
    for _, _, left, right in graph.cross_component_teleports():
        a = next(group for group in groups if left in group)
        b = next(group for group in groups if right in group)
        if a is not b:
            groups.remove(b)
            a.update(b)
    map_meta["regions_with_teleports"] = [
        {"index": i, "size": sum(len(graph.components[j]) for j in group)}
        for i, group in enumerate(groups)
    ]
    map_meta["region_finding"] = (
        f"{len(graph.components)} walking regions, {len(groups)} with "
        f"{len(graph.teleport_pairs())} teleport pairs."
    )
    return data


def load_season_expedition_data(
    season_id: int = 24,
    *,
    start_grid_override: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
) -> ExpeditionData:
    """Load ExpeditionData for S23 (23), S24 (24), S25 (25), or S26 (26)."""
    if season_id == 24:
        data = load_data()
        data.map.update(walkable_count=data.map["walkable_tiles"],
                        barrier_count=data.map["barrier_tiles"],
                        counts_by_type=data.map["type_counts"],
                        teleport_endpoint_count=len(data.teleport_map))
        if start_grid_override is not None:
            data.levels["initial_state_day1"]["team1_start_tile"] = start_grid_override
            data.levels["initial_state_day1"]["initial_occupied"] = [start_grid_override]
        return data
    if season_id in (23, 25, 26):
        return load_archive_expedition_data(
            season_id,
            start_grid_override=start_grid_override,
            tower_buff_override=tower_buff_override,
        )
    raise ValueError(f"Unsupported season_id={season_id}; expected 23, 24, 25, or 26")


_NON_100_WEEKLY_RE = re.compile(r"^\s*CLAIM_WEEKLY\s+(?!100\b)\d+\b")


def detect_route_weekly_plan(lines: list[str] | tuple[str, ...]) -> WeeklyRewardPlan:
    """Select CANONICAL_PLAN if a route claims non-100 weekly tasks (e.g. 200 EXP), else POLICY_OPTIMISTIC_100."""
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if _NON_100_WEEKLY_RE.match(line):
            return CANONICAL_PLAN
    return POLICY_OPTIMISTIC_100


def detect_s25_route_start_grid(lines: list[str] | tuple[str, ...] | str) -> int:
    """Auto-detect S25 start grid (`5442` human start vs `5733` legacy default) from the first MOVE target."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "MOVE" and len(parts) >= 3:
            target = int(parts[2])
            if target in S25_HUMAN_START_NEIGHBORS:
                return S25_HUMAN_START_GRID
            return DEFAULT_S25_START_GRID
    return DEFAULT_S25_START_GRID


def season_rule_policy(season_id: int) -> tuple[RulePolicy, str]:
    """Return the canonical (RulePolicy, policy_tag) for a given season."""
    if int(season_id) == 23:
        conf = "S23_VIDEO_REAL_VERIFIED"
        return RulePolicy(fixed_teleport=FixedTeleportPolicy(confidence=conf)), conf
    return RulePolicy(), SCENARIO_CONDITIONAL_POSITION_ONLY


def make_season_engine(
    season_id: int = 24,
    *,
    start_grid_override: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
    weekly_plan: WeeklyRewardPlan = POLICY_OPTIMISTIC_100,
) -> RulesEngine:
    """Create a RulesEngine for S23, S24, S25, or S26 with standard policies."""
    clear_reachable_cache()
    data = load_season_expedition_data(
        season_id,
        start_grid_override=start_grid_override,
        tower_buff_override=tower_buff_override,
    )
    pol, _ = season_rule_policy(season_id)
    return RulesEngine(
        data,
        policy=pol,
        weekly_plan=weekly_plan,
    )


def apply_buy_level(eng: RulesEngine, state: GameState, team_id: int, amount: int) -> GameState:
    """Apply a Day-1 warrant level purchase (`BUY_LEVEL T<team_id> <amount>`) on RulesEngine."""
    if state.day != 1:
        raise ValueError("Warrant level purchases are only allowed on Day 1")
    if amount <= 0 or amount % 100 != 0:
        raise ValueError(f"Purchase EXP amount must be a positive multiple of 100, got {amount}")
    team = state.team(team_id)
    if not team.unlocked:
        raise ValueError(f"Anchor team T{team_id} is not unlocked")
    legal_anchor = (
        team.tile_id in state.occupied_tiles
        or any(n in state.occupied_tiles for n in eng.data.neighbors_of(team.tile_id))
    )
    if not legal_anchor:
        raise ValueError(f"Team T{team_id} on {team.tile_id} is not on owned territory or frontier")
    after, _ = eng.apply_purchased_exp(state, amount, select_team=team_id)
    return after


def parse_txt_route_actions(
    lines,
    *,
    on_day=None,
) -> list[dict]:
    """Parse a .txt route into canonical action dicts matching expedition_search.action_record."""
    actions, _ = _parse_route(lines, on_day=on_day)
    return actions


def _parse_route(lines, *, on_day=None, teleport_map=None):
    """Index day headers by normalized action position, including split activations."""
    day_by_idx: dict[int, list[tuple[int, int]]] = {}
    actions: list[dict] = []
    current = 0
    travel_and_capture = ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN")
    default_family = {
        "TELEPORT": "FIXED_TELEPORT",
        "SCROLL_TELEPORT": "FLYING_RAIJIN",
    }
    allowed_txt_families = {
        "MOVE": {"CONTINUOUS_EXPANSION", "OWN_TERRITORY_MOVE"},
        "TELEPORT": {"FIXED_TELEPORT"},
        "SCROLL_TELEPORT": {"FLYING_RAIJIN"},
    }
    for idx, raw in enumerate(lines, 1):
        line = raw.lstrip("\ufeff").strip()
        if not line:
            continue
        if line.startswith("Day"):
            day_num = int(line[3:].split()[0].rstrip(":"))
            day_by_idx.setdefault(len(actions), []).append((idx, day_num))
            if on_day is not None:
                on_day(idx, day_num)
            continue
        if line.startswith("#"):
            if "[BUY_LEVEL" not in line and "[Warrant Purchase]" not in line:
                continue
            amount = re.search(r"\(\+(\d+)\s*EXP\)", line)
            if amount is None:
                raise ValueError(f"Purchase annotation has no EXP amount on line {idx}: {line}")
            team = re.search(r"\bT(\d+)\b", line)
            line = f"BUY_LEVEL T{team.group(1) if team else current} {int(amount.group(1))}"
        parts = line.split()
        kind = parts[0]
        if kind in travel_and_capture and len(parts) < 3:
            raise ValueError(f"{kind} requires a team and target on line {idx}")
        if kind not in travel_and_capture and parts[-1] in MovementFamily.__members__:
            raise ValueError(f"Incompatible movement family for {kind} on line {idx}")
        if kind in ("PATROL", "END_DAY"):
            actions.append({
                "kind": kind, "team_id": 0, "target_tile_id": None,
                "family": None, "amount": None,
            })
        elif kind == "CLAIM_WEEKLY":
            actions.append({
                "kind": kind, "team_id": 0, "target_tile_id": None,
                "family": None, "amount": int(parts[1]),
            })
        else:
            current = int(parts[1].removeprefix("T"))
            if kind == "BUY_LEVEL":
                actions.append({
                    "kind": kind, "team_id": current, "target_tile_id": None,
                    "family": None, "amount": int(parts[2]),
                })
            elif kind == "SELECT_TEAM":
                actions.append({
                    "kind": kind, "team_id": current, "target_tile_id": None,
                    "family": None, "amount": None,
                })
            elif kind in travel_and_capture:
                target = int(parts[2])
                fam = parts[3] if len(parts) > 3 else default_family.get(kind)
                if fam is not None:
                    if fam not in MovementFamily.__members__:
                        raise ValueError(f"Unknown movement family {fam!r} on line {idx}: {line}")
                    allowed_fams = allowed_txt_families.get(kind, set())
                    if fam not in allowed_fams:
                        raise ValueError(
                            f"Incompatible movement family {fam} for {kind} on line {idx}: {line}"
                        )
                # Older serializers emitted the portal entrance as a separate capture.
                # Replay also validates the named entrance, even if the team happens
                # to stand on a different, valid portal.
                if kind == "TELEPORT" and actions and len(actions) not in day_by_idx:
                    prev = actions[-1]
                    src = prev["target_tile_id"]
                    if prev["kind"] == "OCCUPY" and prev["team_id"] == current and src != target:
                        if teleport_map is not None and teleport_map.get(src) != target:
                            raise ValueError(f"Invalid portal pair {src} -> {target} on line {idx}")
                        actions.pop()
                actions.append({
                    "kind": kind, "team_id": current, "target_tile_id": target,
                    "family": fam, "amount": None,
                })
            else:
                raise ValueError(f"Unknown command on line {idx}: {line}")
    return actions, day_by_idx


def _split_walk_target(eng, state, first, second):
    """Recognize only a reachable plain waypoint and its adjacent frontier."""
    if (first["family"] != "OWN_TERRITORY_MOVE"
            or second["family"] != "CONTINUOUS_EXPANSION"
            or first["team_id"] != second["team_id"]):
        return None
    waypoint, target = first["target_tile_id"], second["target_tile_id"]
    team = state.team(first["team_id"])
    if (waypoint == team.tile_id or waypoint not in state.occupied_tiles
            or eng.get_tile(waypoint).type in (305, 901)
            or target in state.occupied_tiles or target not in eng.data.neighbors_of(waypoint)):
        return None
    reach = eng.movement_context(state, team).owned_reachable()
    if waypoint not in reach:
        return None
    # Reject a named detour that would be silently repriced by the shortest
    # legal single walk (equal-length alternatives are interchangeable).
    if any(n in reach and n != team.tile_id and len(reach[n]) < len(reach[waypoint])
           for n in eng.data.neighbors_of(target)):
        return None
    return target


def verify_universal_route(
    route_path: str | Path,
    *,
    season_id: int = 23,
    purchase_exp: int = 0,
    start_grid_override: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
    verbose: bool = True,
    allow_legacy_split_otm: bool = False,
    verify_trial_loadout: bool = False,
) -> dict:
    """Verify a route's resource ledger under strict movement and cost rules.

    Trial combat loadouts are independent of every ledger field. If a team
    exceeds the cap, report the unverified loadout separately. Requesting
    verify_trial_loadout also requires a known combat replacement rule.
    """
    path = Path(route_path)
    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    weekly_plan = detect_route_weekly_plan(raw_lines)
    resolved_start_grid = start_grid_override
    if resolved_start_grid is None and int(season_id) == 25:
        resolved_start_grid = detect_s25_route_start_grid(raw_lines)
    eng = make_season_engine(
        season_id,
        start_grid_override=resolved_start_grid,
        tower_buff_override=tower_buff_override,
        weekly_plan=weekly_plan,
    )
    data = eng.data
    total_otm_food = 0
    otm_by_day: Counter[int] = Counter()
    rollover_food = 0
    bagua_day = None
    konoha_day = None
    pre_bagua_occupies = 0
    war_merit_bonus = 0
    camp_food = 0

    parsed_actions, day_by_idx = _parse_route(raw_lines, teleport_map=data.teleport_map)
    trial_counts = Counter(
        a["team_id"] for a in parsed_actions
        if a["kind"] == "OCCUPY" and data.tiles[a["target_tile_id"]].type == 203
    )
    over_cap = sorted(t for t, count in trial_counts.items()
                      if count > data.buffs["max_buffs_per_team"])
    if over_cap and not verify_trial_loadout:
        eng = RulesEngine(data, policy=eng.policy, weekly_plan=weekly_plan, track_trial_buffs=False)
    s = eng.initial_state()
    split_walks = 0
    actions = enumerate(parsed_actions)
    for act_idx, act in actions:
        for line_no, day_num in day_by_idx.get(act_idx, ()):
            if s.day != day_num:
                raise AssertionError(f"Line {line_no}: expected Day {s.day}, got Day{day_num}")
        cmd = act["kind"]
        tid = act["team_id"]
        if cmd == "BUY_LEVEL":
            amt = act["amount"]
            s = apply_buy_level(eng, s, tid, amt)
        elif cmd == "SELECT_TEAM":
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
        elif cmd == "CLAIM_WEEKLY":
            s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
        elif cmd == "PATROL":
            s = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
        elif cmd == "END_DAY":
            food_before = s.food
            r = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False)
            rollover_food += max(0, r.state.food - food_before)
            s = r.state
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            target = act["target_tile_id"]
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            if cmd == "MOVE":
                if (allow_legacy_split_otm and act_idx + 1 < len(parsed_actions)
                        and act_idx + 1 not in day_by_idx):
                    merged = _split_walk_target(eng, s, act, parsed_actions[act_idx + 1])
                    if merged is not None:
                        next(actions)
                        target = merged
                        split_walks += 1
                fam = MovementFamily[act["family"]] if act["family"] else None
                r = eng.apply(
                    s,
                    Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                base_mv = eng.move_food_cost(s, target)
                otm_this = 0
                if target in s.occupied_tiles:
                    otm_this = r.food_spent
                elif r.food_spent > base_mv:
                    otm_this = r.food_spent - base_mv
                total_otm_food += otm_this
                if otm_this > 0:
                    otm_by_day[s.day] += otm_this
                s = r.state
            elif cmd == "TELEPORT":
                fam = MovementFamily[act["family"] or "FIXED_TELEPORT"]
                s = eng.apply(
                    s,
                    Action(ActionKind.TELEPORT, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                ).state
            elif cmd == "SCROLL_TELEPORT":
                fam = MovementFamily[act["family"] or "FLYING_RAIJIN"]
                s = eng.apply(
                    s,
                    Action(ActionKind.SCROLL_TELEPORT, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                ).state
            elif cmd == "OCCUPY":
                # Historical exports may echo the automatically acquired exit.
                # Only the exact same-team exit immediately after a hop is redundant.
                if act_idx and act_idx not in day_by_idx and target in data.teleport_map:
                    prev = parsed_actions[act_idx - 1]
                    if (prev["kind"] == "TELEPORT" and prev["team_id"] == tid
                            and prev["target_tile_id"] == target):
                        continue
                had_bagua = eng.has_bagua(s)
                had_konoha = eng.has_konoha_badge_set(s)
                r = eng.apply(s, Action(ActionKind.OCCUPY, team_id=tid, target_tile_id=target), allow_gaps=False)
                if data.tiles[target].type == 306:
                    camp_food += r.state.food - s.food + r.food_spent
                if not had_bagua:
                    pre_bagua_occupies += 1
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                s = r.state
                if not had_bagua and eng.has_bagua(s):
                    bagua_day = s.day
                if not had_konoha and eng.has_konoha_badge_set(s):
                    konoha_day = s.day
            elif cmd == "TRADE":
                r = eng.apply(s, Action(ActionKind.TRADE, team_id=tid, target_tile_id=target), allow_gaps=False)
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                s = r.state
            elif cmd == "TRAIN":
                r = eng.apply(s, Action(ActionKind.TRAIN, team_id=tid, target_tile_id=target), allow_gaps=False)
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                s = r.state
        else:
            raise ValueError(f"Unknown command at action {act_idx}: {cmd}")

    for line_no, day_num in day_by_idx.get(len(parsed_actions), ()):
        if s.day != day_num:
            raise AssertionError(f"Line {line_no}: expected Day {s.day}, got Day{day_num}")
    expected_days = eng.season_days
    if s.day not in (expected_days, expected_days + 1):
        raise AssertionError(f"Expected final day {expected_days} or {expected_days + 1}, got {s.day}")
    purchased_so_far = s.purchased_exp
    if purchased_so_far != purchase_exp:
        raise AssertionError(f"Expected purchased_exp={purchase_exp}, got {purchased_so_far}")

    pure_exp = s.pure_exp
    occ_by_type = Counter((data.tiles[u].type, data.tiles[u].level) for u in s.occupied_tiles)
    otm_d1_24 = sum(v for d, v in otm_by_day.items() if d <= 24)
    otm_d25_90 = sum(v for d, v in otm_by_day.items() if d >= 25)

    summary = {
        "season_id": season_id,
        "map_id": data.map["map_id"],
        "purchase_exp": purchased_so_far,
        "pure_exp": pure_exp,
        "panel_exp": s.exp + 100,
        "final_level": s.level,
        "food_left": s.food,
        "occupied_count": len(s.occupied_tiles),
        "legacy_split_walks": split_walks,
        "trial_loadout_verified": eng.track_trial_buffs,
        "teams_over_trial_cap": over_cap,
        "total_otm_food": total_otm_food,
        "otm_days_1_24": otm_d1_24,
        "otm_days_25_90": otm_d25_90,
        "rollover_food": rollover_food,
        "bagua_day": bagua_day,
        "konoha_day": konoha_day,
        "pre_bagua_occupies": pre_bagua_occupies,
        "war_merit_bonus": war_merit_bonus,
        "camp_food": camp_food,
        "closed_days": s.day - 1,
        "weekly_policy": weekly_plan.policy,
    }

    if verbose:
        print("=" * 64)
        print(f"S{season_id} (Map {data.map['map_id']}) purchase_exp={purchased_so_far} Verification PASSED!")
        print("=" * 64)
        if not eng.track_trial_buffs:
            print(f"Combat loadout excluded: teams {over_cap} exceeded the trial buff cap")
        print(f"Pure EXP        : {pure_exp} (Panel EXP: {s.exp + 100}, Level: {s.level})")
        print(f"Final Food Left : {s.food}")
        print(f"Occupied Tiles  : {len(s.occupied_tiles)}")
        print(f"Total OTM Food  : {total_otm_food} (Days 1-24: {otm_d1_24}, Days 25-90: {otm_d25_90})")
        print(f"Rollover Food   : {rollover_food}")
        print(f"Bagua Completed : Day {bagua_day} ({pre_bagua_occupies} pre-Bagua occupies)")
        print(f"War Merit Bonus : +{war_merit_bonus} EXP")
        print(f"Camp Food       : {camp_food}")
        print("Occupied Breakdown (type, level):")
        for k, v in sorted(occ_by_type.items(), key=lambda x: (x[0][0], x[0][1] or 0)):
            print(f"  type={k[0]} L{k[1]}: {v} tiles")

    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Universal S23/S24/S25 Route Verifier")
    parser.add_argument("route", help="Path to route .txt file")
    parser.add_argument("--season", type=int, default=23, choices=[23, 24, 25, 26])
    parser.add_argument("--purchase-exp", type=int, default=0)
    args = parser.parse_args()
    verify_universal_route(args.route, season_id=args.season, purchase_exp=args.purchase_exp)
