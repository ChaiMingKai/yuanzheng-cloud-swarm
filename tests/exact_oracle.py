"""Physically isolated exact mathematical ground-truth oracle (`tests/exact_oracle.py`).

Independently encodes 100% of `RulesEngine` (`rules_engine/engine.py`, `movement.py`,
`weekly.py`) into an exact 0-gap OR-Tools CP-SAT (`ortools.sat.python.cp_model`)
optimization model (with an exact 0-gap `scipy.optimize.milp` HiGHS fallback if
`ortools` is unavailable), proves `OPTIMAL` status, and verifies the decoded
action sequence step-by-step on a fresh `RulesEngine` instance with
`allow_gaps=False`.

Physical isolation invariant:
- `tests/exact_oracle.py` NEVER imports `solver/`.
- `solver/` is strictly forbidden from importing `tests/exact_oracle.py`.
"""
from __future__ import annotations

from collections import Counter, deque
import copy
from dataclasses import dataclass, replace
import datetime
from functools import lru_cache
import os
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

try:
    from ortools.sat.python import cp_model as _cp_model

    _HAS_CPSAT = True
except ImportError:  # pragma: no cover
    _cp_model = None
    _HAS_CPSAT = False

from rules_engine import (
    Action,
    ActionKind,
    ExpeditionData,
    GameState,
    MovementFamily,
    POLICY_OPTIMISTIC_100,
    RulePolicy,
    RulesEngine,
    WeeklyRewardPlan,
    apply_buy_level,
    clear_reachable_cache,
    load_data,
    parse_txt_route_actions,
)
from rules_engine.data import Tile, _TileKeyedDict
from rules_engine.engine import SUPPLY, SWIFT, WAR_MERIT, _hex_dist_rowcol
from rules_engine.policy import BuffAcquisitionOrder, SwiftZeroPolicy
from rules_engine.topology import MovementGraph

TELEPORT_TILE_TYPE = 305
TRAINING_TILE_TYPE = 901
REUSABLE_OCCUPIED_TILE_TYPES: frozenset[int] = frozenset((TELEPORT_TILE_TYPE, TRAINING_TILE_TYPE))

BUFF_NAMES: tuple[str, str, str] = (SWIFT, SUPPLY, WAR_MERIT)
BUFF_EN_MAP: dict[str, str] = {
    SWIFT: "Swift",
    SUPPLY: "Supply",
    WAR_MERIT: "War Merit",
}
STEPS_BY_TOWER_LEVEL: dict[int, int] = {1: 5, 2: 7, 3: 10}

TYPE_NAMES_CN: dict[int, str] = {
    101: "障碍",
    201: "普通战斗",
    202: "首领战斗",
    203: "试炼战斗",
    204: "挑战战斗",
    301: "宝箱",
    302: "远征商人",
    303: "装饰奖励",
    304: "瞭望塔",
    305: "固定传送门",
    306: "粮草帐篷",
    901: "历练之地",
}
TYPE_NAMES_EN: dict[int, str] = {
    101: "Barrier",
    201: "Normal battle",
    202: "Boss battle",
    203: "Trial battle",
    204: "Challenge battle",
    301: "Chest",
    302: "Merchant",
    303: "Ornament reward",
    304: "Watchtower",
    305: "Fixed teleport portal",
    306: "Food camp",
    901: "Training ground",
}

DEFAULT_POOL_BY_LEVEL: dict[int, int] = {
    1: 79992174,
    2: 79992175,
    3: 79992176,
    4: 79992177,
    5: 79992178,
    6: 79992179,
}
DEFAULT_BOSS_POOL_BY_LEVEL: dict[int, int] = {
    3: 71000347,
    5: 71000348,
    6: 71000349,
}
DEFAULT_BOSS_EXP_BY_LEVEL: dict[int, int] = {
    3: 300,
    5: 500,
    6: 1000,
}


@dataclass(frozen=True)
class OracleResult:
    """Proven 0-gap exact ground-truth certificate for a `RulesEngine` scenario."""

    optimal_pure_exp: int
    optimal_food_left: int
    actions: tuple[Action, ...]
    route_lines: tuple[str, ...]
    solve_seconds: float
    replay_summary: dict[str, Any]


def _resolve_workers(cp_workers: int | None) -> int:
    if cp_workers is not None:
        return max(1, int(cp_workers))
    env_val = os.environ.get("SOLVER_CP_WORKERS", "").strip()
    if env_val:
        try:
            return max(1, int(env_val))
        except ValueError:
            return 1
    return 1


def _parse_date_str(s: str) -> datetime.date:
    date_part = s.strip().split()[0].replace("/", "-")
    y, m, d = (int(x) for x in date_part.split("-"))
    return datetime.date(y, m, d)


def _fmt_slash_dt(dt: datetime.date) -> str:
    return f"{dt.year}/{dt.month}/{dt.day} 5:00"


def _fmt_iso_dt(dt: datetime.date) -> str:
    return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d} 05:00"


def _apply_level_step_override(
    level_rows: list[dict[str, Any]],
    field_name: str,
    override: Any,
) -> None:
    if override is None:
        return
    if isinstance(override, (int, float)):
        const_val = int(override)
        for row in level_rows:
            row[field_name] = const_val
        return
    if isinstance(override, Mapping):
        steps = sorted((int(k), int(v)) for k, v in override.items())
    else:
        steps = sorted((int(a), int(b)) for a, b in override)
    if not steps:
        return
    for row in level_rows:
        lv = int(row["level"])
        chosen = steps[0][1]
        for min_lv, val in steps:
            if lv >= min_lv:
                chosen = val
            else:
                break
        row[field_name] = chosen


def build_synthetic_engine(
    spec: Mapping[str, Any],
    *,
    weekly_plan: WeeklyRewardPlan | None = None,
    policy: RulePolicy | None = None,
    track_trial_buffs: bool | None = None,
) -> RulesEngine:
    """Build a zero-gap `RulesEngine` from a compact synthetic map specification."""
    clear_reachable_cache()
    base = load_data()
    resolved_plan = weekly_plan or spec.get("weekly_plan") or POLICY_OPTIMISTIC_100

    season_id = int(spec.get("season_id", 99))
    map_id = int(spec.get("map_id", 9901))
    duration_days = int(spec.get("duration_days") or spec.get("playable_days") or 25)
    if duration_days < 1:
        raise ValueError(f"duration_days must be >= 1, got {duration_days}")

    begin_str = str(spec.get("begin_time_local", "2026/6/12 5:00"))
    begin_date = _parse_date_str(begin_str)
    end_date = begin_date + datetime.timedelta(days=duration_days)
    end_str = str(spec.get("end_time_local") or _fmt_slash_dt(end_date))

    exp_per_level = int(spec.get("exp_per_level", base.season["exp_per_level"]))
    daily_recovery = int(spec.get("daily_action_recovery", base.season["daily_action_recovery"]))
    max_ap_storage = int(spec.get("max_action_storage", base.season["max_action_storage"]))
    max_team_buffs = int(spec.get("max_buffs_per_team", base.buffs["max_buffs_per_team"]))

    raw_tiles_in = spec.get("tiles")
    if not raw_tiles_in:
        raise ValueError("Synthetic map spec requires non-empty `tiles`")
    if isinstance(raw_tiles_in, Mapping):
        tile_specs: list[dict[str, Any]] = [
            {"tile_id": int(tid), **dict(val)} for tid, val in raw_tiles_in.items()
        ]
    else:
        tile_specs = [dict(item) for item in raw_tiles_in]

    by_tid: dict[int, dict[str, Any]] = {}
    for item in tile_specs:
        tid = int(item["tile_id"])
        if tid in by_tid:
            raise ValueError(f"Duplicate tile_id {tid} in synthetic spec")
        by_tid[tid] = item

    portal_partner: dict[int, int] = {}
    for u, v in spec.get("teleport_pairs") or spec.get("teleport_edges") or ():
        iu, iv = int(u), int(v)
        if iu == iv:
            raise ValueError(f"Self-loop portal ({iu}, {iv}) is invalid")
        portal_partner[iu] = iv
        portal_partner[iv] = iu
    for tid, item in by_tid.items():
        pdest = item.get("portal_dest")
        if pdest is not None:
            ipd = int(pdest)
            portal_partner[tid] = ipd
            portal_partner.setdefault(ipd, tid)
    for u, v in portal_partner.items():
        if u not in by_tid or v not in by_tid:
            raise ValueError(f"Portal pair ({u}, {v}) references missing tile")
        if portal_partner.get(v) != u:
            raise ValueError(f"Portal mapping is not bidirectional for ({u}, {v})")
        by_tid[u].setdefault("type", TELEPORT_TILE_TYPE)

    adj_sets: dict[int, set[int]] = {tid: set() for tid in by_tid}
    has_explicit_edges = bool(spec.get("edges")) or any(item.get("neighbors") for item in by_tid.values())
    for u, v in spec.get("edges") or ():
        iu, iv = int(u), int(v)
        if iu not in by_tid or iv not in by_tid:
            raise ValueError(f"Edge ({iu}, {iv}) references unknown tile_id")
        if iu != iv:
            adj_sets[iu].add(iv)
            adj_sets[iv].add(iu)
    for tid, item in by_tid.items():
        for nb in item.get("neighbors") or ():
            inb = int(nb)
            if inb not in by_tid:
                raise ValueError(f"Neighbor {inb} of tile {tid} is not in `tiles`")
            if inb != tid:
                adj_sets[tid].add(inb)
                adj_sets[inb].add(tid)

    if (spec.get("auto_hex_neighbors", False) and not spec.get("edges")) or (
        not has_explicit_edges and all("row" in item and "col" in item for item in by_tid.values())
    ):
        tids_sorted = sorted(by_tid)
        coords = {
            tid: (int(by_tid[tid].get("row", tid // 100)), int(by_tid[tid].get("col", tid % 100)))
            for tid in tids_sorted
        }
        for i_a, tid_a in enumerate(tids_sorted):
            ra, ca = coords[tid_a]
            for tid_b in tids_sorted[i_a + 1 :]:
                rb, cb = coords[tid_b]
                if _hex_dist_rowcol(ra, ca, rb, cb) == 1:
                    adj_sets[tid_a].add(tid_b)
                    adj_sets[tid_b].add(tid_a)

    economy = copy.deepcopy(base.economy)
    pools = economy["tile_reward_pool_contents"]
    pool_descs = economy["tile_reward_pool_descs"]
    next_syn_pool = 9500000
    next_trial_buff_idx = 0
    valid_trial_buff_ids = [
        int(b["id"]) for b in base.buffs["all_buffs"] if int(b["id"]) >= 22
    ] or list(range(22, 45))
    valid_tile_types = {int(k) for k in base.tile_types["types"]}

    tiles: dict[int, Tile] = {}
    ornament_ids: list[int] = []
    ornament_entries: list[dict[str, Any]] = []

    for tid in sorted(by_tid):
        item = by_tid[tid]
        raw_tt = int(item.get("type", item.get("tile_type", 201)))
        ttype = raw_tt if raw_tt in valid_tile_types else 201
        walkable = bool(item.get("walkable", ttype != 101))
        if not walkable:
            lvl: int | None = None
        else:
            raw_lv = item.get("level", 1)
            lvl = int(raw_lv) if raw_lv is not None else 1

        row = int(item.get("row", tid // 100))
        col = int(item.get("col", tid % 100))
        cn = TYPE_NAMES_CN.get(ttype, "普通战斗")
        en = TYPE_NAMES_EN.get(ttype, "Normal battle")

        badge_id = item.get("badge_id")
        badge_id_int = int(badge_id) if badge_id is not None else None

        buff_id = item.get("buff_id")
        if ttype == 203 and buff_id is None:
            buff_id_int: int | None = valid_trial_buff_ids[next_trial_buff_idx % len(valid_trial_buff_ids)]
            next_trial_buff_idx += 1
        else:
            buff_id_int = int(buff_id) if buff_id is not None else None

        custom_exp = item.get("reward_exp")
        if custom_exp is None:
            custom_exp = item.get("exp")
        if custom_exp is None and ttype == 202:
            custom_exp = item.get("rank_exp")

        reward_pool_id = item.get("reward_pool_id")
        if reward_pool_id is not None:
            reward_pool_id = int(reward_pool_id)
        elif ttype in (101, TELEPORT_TILE_TYPE, TRAINING_TILE_TYPE):
            reward_pool_id = None
        elif ttype == 306:
            reward_pool_id = 70111131
        elif custom_exp is not None and ttype != 202:
            next_syn_pool += 1
            reward_pool_id = next_syn_pool
            pools[str(reward_pool_id)] = [
                {
                    "PoolID": reward_pool_id,
                    "ItemID": 20600000,
                    "ItemCount": int(custom_exp),
                    "dropWeight": 1,
                    "dropAlways": 1,
                }
            ]
            pool_descs[str(reward_pool_id)] = f"Synthetic pool tile {tid}"
        elif ttype == 302:
            reward_pool_id = 79992190
        elif ttype == 303:
            reward_pool_id = 71000234
        elif ttype == 202:
            reward_pool_id = DEFAULT_BOSS_POOL_BY_LEVEL.get(lvl or 5, 71000348)
        else:
            reward_pool_id = DEFAULT_POOL_BY_LEVEL.get(lvl or 1, 79992174)

        if "args" in item and item["args"] is not None:
            args = tuple(int(x) for x in item["args"])
        elif ttype == TELEPORT_TILE_TYPE:
            if tid not in portal_partner:
                raise ValueError(f"Portal tile {tid} (type 305) has no paired destination")
            args = (portal_partner[tid], 0)
        else:
            args = (0, 0)

        nbs_all = tuple(sorted(adj_sets[tid]))
        nbs_walk = tuple(
            nb
            for nb in nbs_all
            if bool(
                by_tid[nb].get(
                    "walkable",
                    int(by_tid[nb].get("type", by_tid[nb].get("tile_type", 201))) != 101,
                )
            )
        )
        raw_dict = {
            "tile_id": tid,
            "game_coordinate": {"row": row, "col": col},
            "type": ttype,
            "type_name_cn": cn,
            "type_name_en": en,
            "level": lvl,
            "walkable": walkable,
            "is_barrier": not walkable,
            "args": list(args),
            "reward_pool_id": reward_pool_id,
            "badge_id": badge_id_int,
            "buff_id": buff_id_int,
            "normal_neighbors": list(nbs_all),
            "normal_neighbors_walkable": list(nbs_walk),
        }
        tiles[tid] = Tile(
            tile_id=tid,
            row=row,
            col=col,
            type=ttype,
            type_name_cn=cn,
            type_name_en=en,
            level=lvl,
            walkable=walkable,
            is_barrier=not walkable,
            args=args,
            reward_pool_id=reward_pool_id,
            badge_id=badge_id_int,
            buff_id=buff_id_int,
            normal_neighbors=nbs_all,
            normal_neighbors_walkable=nbs_walk,
            raw=raw_dict,
        )
        if item.get("ornament"):
            ornament_ids.append(tid)
            ornament_entries.append(
                {"tile_id": tid, "level": lvl, "reward_pool_id": reward_pool_id}
            )

    walkable_tids = [tid for tid, t in tiles.items() if t.walkable]
    if not walkable_tids:
        raise ValueError("Synthetic map must contain at least one walkable tile")

    start_tile = int(spec.get("start_tile", walkable_tids[0]))
    if start_tile not in tiles or not tiles[start_tile].walkable:
        raise ValueError(f"start_tile {start_tile} must be a walkable tile on the synthetic map")

    tp_groups = sorted({(min(u, v), max(u, v)) for u, v in portal_partner.items()})
    tp_endpoints = [
        {
            "teleport_id": f"TP-{src}",
            "source_tile_id": src,
            "destination_tile_id": dst,
            "group_id": min(src, dst),
        }
        for src, dst in sorted(portal_partner.items())
    ]
    teleport_edges = {
        "endpoint_count": len(tp_endpoints),
        "group_count": len(tp_groups),
        "groups": [[u, v] for u, v in tp_groups],
        "all_destinations_resolved": True,
        "all_pairs_bidirectional": True,
        "endpoints": tp_endpoints,
    }

    raw_bosses = spec.get("bosses") or {}
    boss_overrides: dict[int, dict[str, Any]] = {}
    if isinstance(raw_bosses, Mapping):
        for k, v in raw_bosses.items():
            boss_overrides[int(k)] = dict(v) if isinstance(v, Mapping) else {"rank_exp": int(v)}
    else:
        for b_item in raw_bosses:
            boss_overrides[int(b_item["tile_id"])] = dict(b_item)

    boss_list: list[dict[str, Any]] = []
    for tid, t in tiles.items():
        if t.type != 202:
            continue
        t_spec = by_tid[tid]
        b_ovr = boss_overrides.get(tid, {})
        b_exp = b_ovr.get("rank_exp")
        if b_exp is None:
            b_exp = b_ovr.get("exp")
        if b_exp is None:
            b_exp = t_spec.get("rank_exp")
        if b_exp is None:
            b_exp = t_spec.get("reward_exp", t_spec.get("exp"))
        if b_exp is None:
            b_exp = DEFAULT_BOSS_EXP_BY_LEVEL.get(t.level or 5, 500)

        grants_sc = b_ovr.get("grants_teleport_scroll")
        if grants_sc is None:
            grants_sc = b_ovr.get("grants_scroll")
        if grants_sc is None and "reward_scroll" in b_ovr:
            grants_sc = bool(b_ovr["reward_scroll"])
        if grants_sc is None:
            grants_sc = t_spec.get("grants_teleport_scroll", t_spec.get("grants_scroll"))
        if grants_sc is None and "reward_scroll" in t_spec:
            grants_sc = bool(t_spec["reward_scroll"])
        if grants_sc is None:
            grants_sc = t.level == 6

        boss_list.append(
            {
                "tile_id": tid,
                "level": t.level,
                "name": str(b_ovr.get("name", f"BOSS_{tid}")),
                "reward_pool_id": t.reward_pool_id,
                "rank_exp": int(b_exp),
                "grants_teleport_scroll": bool(grants_sc),
                "badge_id": t.badge_id,
            }
        )
    bosses = _TileKeyedDict({"count": len(boss_list), "bosses": boss_list}, "bosses")

    raw_wts = spec.get("watchtowers") or {}
    wt_overrides: dict[int, dict[str, Any]] = {}
    if isinstance(raw_wts, Mapping):
        for k, v in raw_wts.items():
            if isinstance(v, Mapping):
                wt_overrides[int(k)] = dict(v)
            elif isinstance(v, (tuple, list)) and len(v) >= 2:
                wt_overrides[int(k)] = {"buff": str(v[0]), "count": int(v[1])}
            else:
                wt_overrides[int(k)] = {"buff": str(v)}
    else:
        for w_item in raw_wts:
            wt_overrides[int(w_item["tile_id"])] = dict(w_item)

    wt_list: list[dict[str, Any]] = []
    sb_mapping: list[dict[str, Any]] = []
    default_buff_by_lv = {1: SWIFT, 2: SUPPLY, 3: WAR_MERIT}
    for tid, t in tiles.items():
        if t.type != 304:
            continue
        t_spec = by_tid[tid]
        w_ovr = wt_overrides.get(tid, {})
        w_lv = int(w_ovr.get("level") or w_ovr.get("tower_level") or t.level or 1)
        b_cn = str(
            w_ovr.get("buff")
            or w_ovr.get("kind")
            or t_spec.get("buff")
            or t_spec.get("kind")
            or default_buff_by_lv.get(w_lv, SWIFT)
        )
        if b_cn not in BUFF_EN_MAP:
            raise ValueError(f"Unknown watchtower strategic buff {b_cn!r} on tile {tid}")
        cnt = w_ovr.get("count")
        if cnt is None:
            cnt = w_ovr.get("charges")
        if cnt is None:
            cnt = t_spec.get("count", t_spec.get("charges"))
        if cnt is None:
            cnt = STEPS_BY_TOWER_LEVEL.get(w_lv, 5)
        aff = [
            int(x)
            for x in (
                w_ovr.get("affected_tile_ids")
                or t_spec.get("affected_tile_ids")
                or t.normal_neighbors_walkable
                or (start_tile,)
            )
        ]
        wt_list.append(
            {
                "tile_id": tid,
                "watchtower_id": int(w_ovr.get("watchtower_id", tid)),
                "level": w_lv,
                "affected_tile_ids": aff,
                "strategic_gain_name": b_cn,
                "strategic_gain_steps": int(cnt),
                "strategic_gain_status": "SYNTHETIC_EXACT",
            }
        )
        sb_mapping.append(
            {
                "tile_id": tid,
                "tower_level": w_lv,
                "buff": b_cn,
                "buff_en": BUFF_EN_MAP[b_cn],
                "count": int(cnt),
                "tile_exists": True,
                "tile_type": 304,
                "tile_level_in_client_config": w_lv,
                "tower_level_agrees_with_client_config": True,
                "source_status": "SYNTHETIC_EXACT",
            }
        )
    watchtowers = _TileKeyedDict({"count": len(wt_list), "watchtowers": wt_list}, "watchtowers")

    strategic_buffs = copy.deepcopy(base.strategic_buffs)
    strategic_buffs["v12_tower_buff_map"]["mapping"] = sb_mapping
    strategic_buffs["v12_tower_buff_map"]["status"] = "SYNTHETIC_EXACT"
    if spec.get("war_merit_percent") is not None:
        wm_pct = int(spec["war_merit_percent"])
        strategic_buffs["v12_war_merit_scope"]["value_percent"] = wm_pct
        strategic_buffs["types"][WAR_MERIT]["effect"] = f"Rank EXP +{wm_pct}%"

    raw_stages = spec.get("camp_stages")
    camp_stages: list[dict[str, Any]] = []
    if raw_stages:
        for idx_s, st_item in enumerate(raw_stages, 1):
            if isinstance(st_item, (tuple, list)):
                d_from, d_to_inc, food_val = int(st_item[0]), int(st_item[1]), int(st_item[2])
                dt_from = begin_date + datetime.timedelta(days=d_from - 1)
                dt_to_excl = begin_date + datetime.timedelta(days=d_to_inc)
                camp_stages.append(
                    {
                        "stage": idx_s,
                        "from": _fmt_iso_dt(dt_from),
                        "to": _fmt_iso_dt(dt_to_excl),
                        "food": food_val,
                        "pool": 70111600 + idx_s,
                    }
                )
            elif "start_day" in st_item or "from_day" in st_item:
                d_from = int(st_item.get("start_day", st_item.get("from_day")))
                d_to_inc = int(st_item.get("end_day", st_item.get("to_day")))
                dt_from = begin_date + datetime.timedelta(days=d_from - 1)
                dt_to_excl = begin_date + datetime.timedelta(days=d_to_inc)
                camp_stages.append(
                    {
                        "stage": int(st_item.get("stage", idx_s)),
                        "from": _fmt_iso_dt(dt_from),
                        "to": _fmt_iso_dt(dt_to_excl),
                        "food": int(st_item["food"]),
                        "pool": int(st_item.get("pool", 70111600 + idx_s)),
                    }
                )
            else:
                camp_stages.append(
                    {
                        "stage": int(st_item.get("stage", idx_s)),
                        "from": str(st_item["from"]),
                        "to": str(st_item["to"]),
                        "food": int(st_item["food"]),
                        "pool": int(st_item.get("pool", 70111600 + idx_s)),
                    }
                )
    else:
        default_windows = [(1, 10, 300), (11, 20, 250), (21, max(21, duration_days + 5), 200)]
        for idx_s, (d_from, d_to_inc, food_val) in enumerate(default_windows, 1):
            dt_from = begin_date + datetime.timedelta(days=d_from - 1)
            dt_to_excl = begin_date + datetime.timedelta(days=d_to_inc)
            camp_stages.append(
                {
                    "stage": idx_s,
                    "from": _fmt_iso_dt(dt_from),
                    "to": _fmt_iso_dt(dt_to_excl),
                    "food": food_val,
                    "pool": 70111600 + idx_s,
                }
            )

    camp_tiles_list = [
        {"tile_id": tid, "level": t.level, "food_by_season_stage": copy.deepcopy(camp_stages)}
        for tid, t in tiles.items()
        if t.type == 306
    ]
    food_tents = {"count": len(camp_tiles_list), "camps": camp_tiles_list}

    medals = copy.deepcopy(base.medals)
    medals_spec = spec.get("medals") or {}
    if "bagua_badge_ids" in medals_spec:
        b_ids = [int(x) for x in medals_spec["bagua_badge_ids"]]
        medals["themes"]["1"]["badge_ids"] = b_ids
        medals["themes"]["1"]["badge_count"] = int(medals_spec.get("bagua_badge_count", len(b_ids)))
    elif "bagua_required_count" in spec:
        medals["themes"]["1"]["badge_count"] = int(spec["bagua_required_count"])
    if "konoha_badge_ids" in medals_spec:
        k_ids = [int(x) for x in medals_spec["konoha_badge_ids"]]
        medals["themes"]["3"]["badge_ids"] = k_ids
        medals["themes"]["3"]["badge_count"] = int(medals_spec.get("konoha_badge_count", len(k_ids)))
    if "konoha_bonus_percent" in medals_spec:
        medals["themes"]["3"]["param"] = int(medals_spec["konoha_bonus_percent"])
    medals["badges"] = [
        {"tile_id": tid, "badge_id": t.badge_id, "level": t.level}
        for tid, t in tiles.items()
        if t.badge_id is not None
    ]

    buffs = copy.deepcopy(base.buffs)
    buffs["max_buffs_per_team"] = max_team_buffs
    buffs["trial_tiles"] = [
        {
            "tile_id": tid,
            "level": t.level,
            "buff_id": t.buff_id,
            "reward_pool_id": t.reward_pool_id,
        }
        for tid, t in tiles.items()
        if t.type == 203
    ]

    levels = copy.deepcopy(base.levels)
    levels["exp_per_level"] = exp_per_level
    _apply_level_step_override(levels["levels"], "daily_food", spec.get("daily_food"))
    _apply_level_step_override(levels["levels"], "patrol_grid_count", spec.get("patrol_grid_count"))

    starting_food = int(spec.get("starting_food", 6800))
    starting_exp = int(spec.get("starting_exp", 0))
    starting_level = int(spec.get("starting_level", starting_exp // exp_per_level + 1))
    t1_start_ap = int(spec.get("team1_start_actions", daily_recovery))
    init_day1 = levels["initial_state_day1"]
    init_day1["level"] = starting_level
    init_day1["exp"] = starting_exp
    init_day1["team1_start_tile"] = start_tile
    init_day1["initial_occupied"] = [start_tile]
    init_day1["team1_start_actions"] = t1_start_ap
    init_day1["starting_food"]["value"] = starting_food

    teams = copy.deepcopy(base.teams)
    if spec.get("new_team_spawn_actions") is not None:
        teams["new_team_spawn_actions"] = int(spec["new_team_spawn_actions"])
    if spec.get("team_unlock_levels") is not None:
        raw_ul = spec["team_unlock_levels"]
        if isinstance(raw_ul, Mapping):
            ul_pairs = sorted((int(k), int(v)) for k, v in raw_ul.items())
        else:
            ul_pairs = sorted((int(a), int(b)) for a, b in raw_ul)
        teams["unlock_levels"] = [
            {"team_index": t_idx, "unlock_level": u_lv, "evidence": "SYNTHETIC"}
            for t_idx, u_lv in ul_pairs
        ]
        teams["max_teams"] = len(ul_pairs)

    patrol = copy.deepcopy(base.patrol)
    if spec.get("patrol_points_by_level") is not None:
        patrol["points_per_tile_level"] = {
            str(int(k)): int(v) for k, v in spec["patrol_points_by_level"].items()
        }

    movement_rules = copy.deepcopy(base.movement_rules)
    if spec.get("starting_scrolls") is not None:
        movement_rules["teleport_scroll"]["season_start_count"] = int(spec["starting_scrolls"])
    if spec.get("max_scrolls") is not None:
        movement_rules["teleport_scroll"]["max_per_season"] = int(spec["max_scrolls"])

    v10 = copy.deepcopy(base.v10)
    if spec.get("merchant_price") is not None:
        v10["blocks"]["merchant"]["exchange_price"]["value"] = int(spec["merchant_price"])
    v10["blocks"]["training"]["tiles"] = [tid for tid, t in tiles.items() if t.type == TRAINING_TILE_TYPE]
    v10["blocks"]["bosses"]["rank_exp"] = {str(b["tile_id"]): int(b["rank_exp"]) for b in boss_list}
    v10["blocks"]["bosses"]["scroll_bonus_tiles"] = [
        int(b["tile_id"]) for b in boss_list if b["grants_teleport_scroll"]
    ]

    season = copy.deepcopy(base.season)
    season["season_id"] = season_id
    season["map_id"] = map_id
    season["begin_time_local"] = begin_str
    season["end_time_local"] = end_str
    season["duration_days"] = duration_days
    season["playable_days"] = duration_days
    season["calendar_window_days"] = duration_days
    season["exp_per_level"] = exp_per_level
    season["daily_action_recovery"] = daily_recovery
    season["max_action_storage"] = max_ap_storage
    season["max_team_buffs"] = max_team_buffs
    raw_cfg = dict(season.get("raw_config_row") or {})
    raw_cfg.update(
        {
            "seasonId": season_id,
            "mapId": map_id,
            "actionTimes": daily_recovery,
            "maxActionTimes": max_ap_storage,
            "upgradeNeed": exp_per_level,
            "buffNum": max_team_buffs,
            "beginTime": begin_str,
            "endTime": end_str,
        }
    )
    season["raw_config_row"] = raw_cfg

    map_meta = copy.deepcopy(base.map)
    map_meta["map_id"] = map_id
    map_meta["tile_count"] = len(tiles)
    walk_cnt = len(walkable_tids)
    map_meta["walkable_tiles"] = walk_cnt
    map_meta["walkable_count"] = walk_cnt
    map_meta["barrier_tiles"] = len(tiles) - walk_cnt
    map_meta["barrier_count"] = len(tiles) - walk_cnt
    t_counts = dict(sorted(Counter(str(t.type) for t in tiles.values()).items()))
    map_meta["type_counts"] = t_counts
    map_meta["counts_by_type"] = t_counts
    map_meta["teleport_endpoint_count"] = len(tp_endpoints)

    accessory_tiles = {"tile_ids": ornament_ids, "tiles": ornament_entries}
    season_schedule = copy.deepcopy(base.season_schedule)
    season_schedule["season_begin"] = begin_str
    season_schedule["season_end"] = end_str
    season_schedule["camp_food_stages"] = copy.deepcopy(camp_stages)

    syn_data = ExpeditionData(
        season=season,
        map=map_meta,
        tile_types=copy.deepcopy(base.tile_types),
        tiles=tiles,
        normal_edges={},
        teleport_edges=teleport_edges,
        entities=copy.deepcopy(base.entities),
        bosses=bosses,
        watchtowers=watchtowers,
        food_tents=food_tents,
        medals=medals,
        buffs=buffs,
        levels=levels,
        teams=teams,
        patrol=patrol,
        movement_rules=movement_rules,
        daily_rules=copy.deepcopy(base.daily_rules),
        weekly_rules=copy.deepcopy(base.weekly_rules),
        season_schedule=season_schedule,
        economy=economy,
        protocol_notes=copy.deepcopy(base.protocol_notes),
        unknowns=copy.deepcopy(base.unknowns),
        user_facts=copy.deepcopy(base.user_facts),
        knowledge_base=copy.deepcopy(base.knowledge_base),
        v10=v10,
        strategic_buffs=strategic_buffs,
        solver_policies=copy.deepcopy(base.solver_policies),
        accessory_tiles=accessory_tiles,
        season_objective=copy.deepcopy(base.season_objective),
    )

    graph = MovementGraph.from_data(syn_data)
    map_meta["regions_normal_adjacency_only"] = [
        dict(r, region_id=r["index"]) for r in graph.component_summary()
    ]

    track_tb = (
        bool(spec.get("track_trial_buffs", True))
        if track_trial_buffs is None
        else bool(track_trial_buffs)
    )
    return RulesEngine(
        syn_data,
        policy=policy or RulePolicy(),
        weekly_plan=resolved_plan,
        track_trial_buffs=track_tb,
    )


# ---------------------------------------------------------------------------
# Topology & fresh-engine step-by-step replay verifier
# ---------------------------------------------------------------------------


def _compute_all_pairs_bfs(adj: Sequence[Sequence[int]], unreachable: int) -> list[list[int]]:
    n = len(adj)
    dist = [[unreachable] * n for _ in range(n)]
    for src in range(n):
        d_row = dist[src]
        d_row[src] = 0
        dq = deque([src])
        while dq:
            cur = dq.popleft()
            nxt_d = d_row[cur] + 1
            for nb in adj[cur]:
                if d_row[nb] == unreachable:
                    d_row[nb] = nxt_d
                    dq.append(nb)
    return dist


def _compute_dominators_and_reachable(
    start_idx: int,
    adj: Sequence[Sequence[int]],
    raw_pairs: Sequence[tuple[int, int]],
    can_dominate: Sequence[bool],
) -> tuple[set[int], dict[int, int], dict[int, set[int]]]:
    n = len(adj)
    aug_adj: list[list[int]] = [list(adj[u]) for u in range(n)]
    for u_p, v_p in raw_pairs:
        aug_adj[u_p].append(v_p)
        aug_adj[v_p].append(u_p)

    reach_all: set[int] = {start_idx}
    dq = deque([start_idx])
    while dq:
        cur = dq.popleft()
        for nb in aug_adj[cur]:
            if nb not in reach_all:
                reach_all.add(nb)
                dq.append(nb)

    doms: dict[int, set[int]] = {v: set() for v in reach_all}
    if can_dominate[start_idx]:
        for v in reach_all:
            if v != start_idx:
                doms[v].add(start_idx)

    for cand in sorted(reach_all):
        if cand == start_idx or not can_dominate[cand]:
            continue
        reach_wo: set[int] = {start_idx}
        dq_wo = deque([start_idx])
        while dq_wo:
            cur = dq_wo.popleft()
            for nb in aug_adj[cur]:
                if nb != cand and nb not in reach_wo:
                    reach_wo.add(nb)
                    dq_wo.append(nb)
        for v in reach_all:
            if v != cand and v not in reach_wo:
                doms[v].add(cand)

    idom: dict[int, int] = {}
    for v in sorted(reach_all):
        if v != start_idx and doms[v]:
            idom[v] = max(doms[v], key=lambda d_node: len(doms[d_node]))
    return reach_all, idom, doms


def _find_rooted_portal_free_trees(
    adj: Sequence[Sequence[int]],
    reach_all: set[int],
    start_idx: int,
    is_portal: Sequence[bool],
) -> list[tuple[tuple[int, ...], int]]:
    """Find all disjoint leaf-peeled subtrees `(members, max_depth)` outside core/anchors."""
    anchors = {start_idx} | {v for v in reach_all if is_portal[v]}
    deg: dict[int, int] = {u: sum(1 for nb in adj[u] if nb in reach_all) for u in reach_all}
    peeled: set[int] = set()
    dq_peel = deque(u for u in sorted(reach_all - anchors) if deg[u] <= 1)
    while dq_peel:
        u = dq_peel.popleft()
        if u in peeled or u in anchors:
            continue
        peeled.add(u)
        for nb in adj[u]:
            if nb in reach_all and nb not in peeled:
                deg[nb] -= 1
                if nb not in anchors and deg[nb] <= 1:
                    dq_peel.append(nb)

    core = reach_all - peeled
    seen: set[int] = set()
    trees: list[tuple[tuple[int, ...], int]] = []
    for seed in sorted(peeled):
        if seed in seen:
            continue
        comp = {seed}
        dq = deque([seed])
        while dq:
            u = dq.popleft()
            for nb in adj[u]:
                if nb in peeled and nb not in comp:
                    comp.add(nb)
                    dq.append(nb)
        seen |= comp
        entry_pairs = [(anc, u) for u in comp for anc in adj[u] if anc in core]
        if len(entry_pairs) != 1:
            continue
        _, root_u = entry_pairs[0]
        depth: dict[int, int] = {root_u: 1}
        dq_d = deque([root_u])
        while dq_d:
            u = dq_d.popleft()
            for nb in adj[u]:
                if nb in comp and nb not in depth:
                    depth[nb] = depth[u] + 1
                    dq_d.append(nb)
        trees.append((tuple(sorted(comp)), max(depth.values(), default=1)))
    return trees


def _owned_bfs_steps(
    src_idx: int,
    occ_mask: int,
    adj: Sequence[Sequence[int]],
) -> dict[int, int]:
    seen: dict[int, int] = {src_idx: 0}
    dq = deque([src_idx])
    while dq:
        u = dq.popleft()
        nxt_steps = seen[u] + 1
        for w in adj[u]:
            if w in seen or not ((occ_mask >> w) & 1):
                continue
            seen[w] = nxt_steps
            dq.append(w)
    return seen


def _vertex_separator_cut(
    u: int,
    v: int,
    occ_mask: int,
    adj: Sequence[Sequence[int]],
    dest_is_occ: bool,
) -> tuple[int, ...]:
    reach = _owned_bfs_steps(u, occ_mask, adj)
    boundary: set[int] = set()
    for r in reach:
        if r != u and not ((occ_mask >> r) & 1):
            continue
        for z in adj[r]:
            if z == v:
                continue
            if not ((occ_mask >> z) & 1):
                boundary.add(z)
    if not dest_is_occ and not ((occ_mask >> u) & 1):
        for z in adj[u]:
            if z != v and not ((occ_mask >> z) & 1):
                boundary.add(z)
    return tuple(sorted(boundary))


def _compress_exp_step_table(
    eng: RulesEngine,
    field_name: str,
    max_exp: int,
) -> list[tuple[int, int, int]]:
    max_lv = eng.level_for_exp(max_exp)
    intervals: list[tuple[int, int, int]] = []
    for lv in range(1, max_lv + 1):
        e_lo = max(0, eng.exp_for_level(lv))
        e_hi = max_exp if lv == max_lv else min(max_exp, eng.exp_for_level(lv + 1) - 1)
        if e_lo > max_exp:
            break
        val = int(eng.data.level_row(lv)[field_name])
        if intervals and intervals[-1][2] == val:
            prev_lo, _, prev_val = intervals[-1]
            intervals[-1] = (prev_lo, e_hi, prev_val)
        else:
            intervals.append((e_lo, e_hi, val))
    return intervals


def replay_oracle_route(
    eng: RulesEngine,
    route_lines: Sequence[str],
    *,
    purchase_exp: int = 0,
) -> tuple[GameState, tuple[Action, ...], dict[str, Any]]:
    """Replay `route_lines` step-by-step on `eng` with `allow_gaps=False`."""
    clear_reachable_cache()
    s = eng.initial_state()
    data = eng.data
    actions_executed: list[Action] = []

    total_otm_food = 0
    rollover_food = 0
    camp_food = 0
    war_merit_bonus = 0
    bagua_day: int | None = 1 if eng.has_bagua(s) else None
    konoha_day: int | None = 1 if eng.has_konoha_badge_set(s) else None
    portal_hops = 0
    reused_portal_hops = 0
    scroll_teleports = 0
    scroll_refills = 0
    patrol_count = 0
    max_simultaneous_buff_kinds = 0
    max_simultaneous_buff_stacks = 0
    tile_otm_visits: Counter[int] = Counter()
    tile_captured_by_team: dict[int, int] = {int(s.team(0).tile_id): 0}
    cross_team_otm_steps = 0
    team_spawn_tiles: dict[int, int] = {0: int(s.team(0).tile_id)}
    team_spawn_days: dict[int, int] = {0: 1}
    watchtower_capture_days: dict[int, int] = {}
    camp_capture_days: dict[int, int] = {}

    def _record_unlocks(prev_state: GameState, next_state: GameState) -> None:
        prev_ids = set(prev_state.unlocked_team_ids)
        for t_obj in next_state.teams:
            if t_obj.unlocked and t_obj.team_id not in prev_ids:
                team_spawn_tiles[t_obj.team_id] = int(t_obj.tile_id)
                team_spawn_days[t_obj.team_id] = int(next_state.day)
        for t_obj in next_state.teams:
            if t_obj.unlocked:
                kinds_now = len({b.kind for b in t_obj.strategic_buffs if b.remaining > 0})
                stacks_now = len([b for b in t_obj.strategic_buffs if b.remaining > 0])
                nonlocal max_simultaneous_buff_kinds, max_simultaneous_buff_stacks
                if kinds_now > max_simultaneous_buff_kinds:
                    max_simultaneous_buff_kinds = kinds_now
                if stacks_now > max_simultaneous_buff_stacks:
                    max_simultaneous_buff_stacks = stacks_now

    parsed = parse_txt_route_actions(route_lines)
    for act_rec in parsed:
        cmd = act_rec["kind"]
        tid = int(act_rec["team_id"])
        if cmd == "BUY_LEVEL":
            prev_s = s
            s = apply_buy_level(eng, s, tid, int(act_rec["amount"]))
            _record_unlocks(prev_s, s)
            continue

        if cmd == "SELECT_TEAM":
            act = Action(ActionKind.SELECT_TEAM, team_id=tid)
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            actions_executed.append(act)
            s = res.state
            continue

        if cmd == "CLAIM_WEEKLY":
            act = Action(ActionKind.CLAIM_WEEKLY, amount=int(act_rec["amount"]))
            prev_s = s
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            actions_executed.append(act)
            s = res.state
            _record_unlocks(prev_s, s)
            continue

        if cmd == "PATROL":
            act = Action(ActionKind.PATROL)
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            patrol_count += 1
            actions_executed.append(act)
            s = res.state
            continue

        if cmd == "END_DAY":
            act = Action(ActionKind.END_DAY)
            food_before = s.food
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            rollover_food += res.state.food - food_before
            actions_executed.append(act)
            s = res.state
            continue

        target = int(act_rec["target_tile_id"])
        if cmd == "MOVE":
            fam_raw = str(act_rec["family"])
            fam = (
                MovementFamily.CONTINUOUS_EXPANSION
                if fam_raw == MovementFamily.CONTINUOUS_EXPANSION.value
                else MovementFamily.OWN_TERRITORY_MOVE
            )
            act = Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam)
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            if fam is MovementFamily.OWN_TERRITORY_MOVE:
                total_otm_food += res.food_spent
                m_path = res.breakdown.move_path if res.breakdown else ()
                stepped_owned = m_path[1:] if target in s.occupied_tiles else m_path[1:-1]
                for step_tid in stepped_owned:
                    tile_otm_visits[step_tid] += 1
                    owner = tile_captured_by_team.get(step_tid)
                    if owner is not None and owner != tid:
                        cross_team_otm_steps += 1
            actions_executed.append(act)
            s = res.state

        elif cmd == "TELEPORT":
            src_tid = s.team(tid).tile_id
            grp = min(src_tid, target)
            was_active = grp in s.activated_teleport_groups
            act = Action(
                ActionKind.TELEPORT,
                team_id=tid,
                target_tile_id=target,
                family=MovementFamily.FIXED_TELEPORT,
            )
            prev_s = s
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            portal_hops += 1
            if was_active:
                reused_portal_hops += 1
            else:
                tile_captured_by_team.setdefault(src_tid, tid)
                tile_captured_by_team.setdefault(target, tid)
            actions_executed.append(act)
            s = res.state
            _record_unlocks(prev_s, s)

        elif cmd == "SCROLL_TELEPORT":
            act = Action(
                ActionKind.SCROLL_TELEPORT,
                team_id=tid,
                target_tile_id=target,
                family=MovementFamily.FLYING_RAIJIN,
            )
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            scroll_teleports += 1
            actions_executed.append(act)
            s = res.state

        elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
            kind_enum = (
                ActionKind.TRADE
                if cmd == "TRADE"
                else ActionKind.TRAIN
                if cmd == "TRAIN"
                else ActionKind.OCCUPY
            )
            had_bagua = eng.has_bagua(s)
            had_konoha = eng.has_konoha_badge_set(s)
            scrolls_before = s.teleport_scrolls
            prev_s = s
            act = Action(kind_enum, team_id=tid, target_tile_id=target)
            res = eng.apply(s, act, allow_gaps=False)
            if res.gaps:
                raise RuntimeError(f"Unexpected RuleGap: {res.gaps}")
            tile_obj = data.tiles[target]
            tile_captured_by_team.setdefault(target, tid)
            if tile_obj.type == 304:
                watchtower_capture_days[target] = int(s.day)
            elif tile_obj.type == 306:
                camp_capture_days[target] = int(s.day)
                camp_food += res.state.food - s.food + res.food_spent
            if res.breakdown and res.breakdown.war_merit_bonus_exp:
                war_merit_bonus += res.breakdown.war_merit_bonus_exp
            if res.state.teleport_scrolls > scrolls_before:
                scroll_refills += res.state.teleport_scrolls - scrolls_before
            actions_executed.append(act)
            s = res.state
            if not had_bagua and eng.has_bagua(s):
                bagua_day = int(s.day)
            if not had_konoha and eng.has_konoha_badge_set(s):
                konoha_day = int(s.day)
            _record_unlocks(prev_s, s)
        else:
            raise ValueError(f"Unsupported route command {cmd!r}")

    if not eng.season_over(s):
        raise AssertionError(f"Route did not close season: day={s.day}, season_days={eng.season_days}")
    if s.purchased_exp != purchase_exp:
        raise AssertionError(f"Expected purchased_exp={purchase_exp}, got {s.purchased_exp}")

    trial_counts = {int(t.team_id): len(t.buff_ids) for t in s.teams if t.unlocked}
    summary: dict[str, Any] = {
        "season_id": int(data.season["season_id"]),
        "map_id": int(data.map["map_id"]),
        "pure_exp": int(s.pure_exp),
        "purchase_exp": int(s.purchased_exp),
        "panel_exp": int(s.exp + data.levels["exp_per_level"]),
        "final_level": int(s.level),
        "food_left": int(s.food),
        "conquest_points_left": int(s.conquest_points),
        "scrolls_left": int(s.teleport_scrolls),
        "occupied_count": len(s.occupied_tiles),
        "occupied_tiles": tuple(sorted(s.occupied_tiles)),
        "closed_days": int(s.day - 1),
        "has_bagua": eng.has_bagua(s),
        "bagua_day": bagua_day,
        "has_konoha": eng.has_konoha_badge_set(s),
        "konoha_day": konoha_day,
        "activated_portal_count": len(s.activated_teleport_groups),
        "activated_portal_groups": tuple(sorted(s.activated_teleport_groups)),
        "portal_hops": portal_hops,
        "reused_portal_hops": reused_portal_hops,
        "scroll_teleports": scroll_teleports,
        "scroll_refills": scroll_refills,
        "patrol_count": patrol_count,
        "traded_merchants_count": len(s.traded_merchants),
        "traded_merchants": tuple(sorted(s.traded_merchants)),
        "total_otm_food": total_otm_food,
        "max_tile_otm_visits": max(tile_otm_visits.values(), default=0),
        "cross_team_otm_steps": cross_team_otm_steps,
        "rollover_food": rollover_food,
        "camp_food": camp_food,
        "war_merit_bonus": war_merit_bonus,
        "weekly_claimed_total": int(s.weekly_claimed_total),
        "weekly_policy": str(eng.weekly_plan.policy),
        "max_simultaneous_buff_kinds": max_simultaneous_buff_kinds,
        "max_simultaneous_buff_stacks": max_simultaneous_buff_stacks,
        "team_spawn_tiles": team_spawn_tiles,
        "team_spawn_days": team_spawn_days,
        "trial_counts_by_team": trial_counts,
        "trial_loadout_verified": bool(eng.track_trial_buffs),
        "watchtower_capture_days": watchtower_capture_days,
        "camp_capture_days": camp_capture_days,
    }
    return s, tuple(actions_executed), summary


# ---------------------------------------------------------------------------
# Dual-Backend Exact Solver Wrapper (CP-SAT + HiGHS MILP Fallback)
# ---------------------------------------------------------------------------


def _solve_linear_highs_fallback(
    lbs: Sequence[int],
    ubs: Sequence[int],
    rows: Sequence[tuple[dict[int, int], str, int]],
    obj_terms: Sequence[tuple[int, int]],
    *,
    max_seconds: float,
    require_optimal: bool,
) -> list[int] | None:
    n = len(lbs)
    m = len(rows)
    c_vec = np.zeros(n, dtype=np.float64)
    for v, coef in obj_terms:
        c_vec[v] -= float(coef)
    r_idx: list[int] = []
    c_idx: list[int] = []
    vals: list[float] = []
    lb_c = np.empty(m, dtype=np.float64)
    ub_c = np.empty(m, dtype=np.float64)
    for i_r, (acc, op, rhs) in enumerate(rows):
        for v, coef in acc.items():
            r_idx.append(i_r)
            c_idx.append(v)
            vals.append(float(coef))
        if op == "<=":
            lb_c[i_r], ub_c[i_r] = -np.inf, float(rhs)
        elif op == ">=":
            lb_c[i_r], ub_c[i_r] = float(rhs), np.inf
        else:
            lb_c[i_r] = ub_c[i_r] = float(rhs)
    mat = csc_matrix((vals, (r_idx, c_idx)), shape=(m, n))
    res = milp(
        c=c_vec,
        integrality=np.ones(n, dtype=np.int8),
        bounds=Bounds(np.array(lbs, dtype=np.float64), np.array(ubs, dtype=np.float64)),
        constraints=LinearConstraint(mat, lb_c, ub_c),
        options={"time_limit": float(max_seconds), "mip_rel_gap": 0.0, "presolve": True},
    )
    if res.status == 0 and res.x is not None:
        return [int(round(float(val))) for val in res.x]
    if res.status == 2:
        if require_optimal:
            raise ValueError("Oracle MILP is mathematically INFEASIBLE under given constraints")
        return None
    if not require_optimal:
        if res.x is not None:
            return [int(round(float(val))) for val in res.x]
        return None
    raise RuntimeError(f"HiGHS MILP failed to prove OPTIMAL within {max_seconds:.2f}s (status={res.status})")


class _DualBackendModel:
    """Fast constant-folding CP-SAT builder with exact HiGHS MILP fallback."""

    def __init__(self, use_cpsat: bool) -> None:
        self.use_cpsat = use_cpsat and _HAS_CPSAT
        self.cp = _cp_model.CpModel() if self.use_cpsat else None
        self.cp_vars: list[Any] = []
        self.lbs: list[int] = []
        self.ubs: list[int] = []
        self.rows: list[tuple[dict[int, int], str, int]] = []
        self._const_cache: dict[int, int] = {}

    def new_int(self, lb: int, ub: int, name: str = "") -> int:
        ilb, iub = int(lb), int(ub)
        if ilb == iub and not name:
            cached = self._const_cache.get(ilb)
            if cached is not None:
                return cached
        idx = len(self.lbs)
        self.lbs.append(ilb)
        self.ubs.append(iub)
        if self.use_cpsat:
            assert self.cp is not None
            if ilb == iub:
                self.cp_vars.append(self.cp.new_constant(ilb))
            elif ilb == 0 and iub == 1:
                self.cp_vars.append(self.cp.new_bool_var(name))
            else:
                self.cp_vars.append(self.cp.new_int_var(ilb, iub, name))
        if ilb == iub and not name:
            self._const_cache[ilb] = idx
        return idx

    def new_bool(self, name: str = "") -> int:
        return self.new_int(0, 1, name)

    def const(self, val: int) -> int:
        ival = int(val)
        cached = self._const_cache.get(ival)
        if cached is not None:
            return cached
        return self.new_int(ival, ival)

    def add_row(
        self,
        terms: Sequence[tuple[int, int]],
        op: str,
        rhs: int,
        *,
        enf_true: Sequence[int] = (),
        enf_false: Sequence[int] = (),
    ) -> None:
        active_true: list[int] = []
        for b in enf_true:
            if self.lbs[b] == self.ubs[b]:
                if self.lbs[b] == 0:
                    return
            else:
                active_true.append(b)

        active_false: list[int] = []
        for b in enf_false:
            if self.lbs[b] == self.ubs[b]:
                if self.lbs[b] == 1:
                    return
            else:
                active_false.append(b)

        acc: dict[int, int] = {}
        irhs = int(rhs)
        for var, coef in terms:
            ic = int(coef)
            if ic == 0:
                continue
            if self.lbs[var] == self.ubs[var]:
                irhs -= ic * self.lbs[var]
            else:
                nv = acc.get(var, 0) + ic
                if nv == 0:
                    acc.pop(var, None)
                else:
                    acc[var] = nv

        if not acc:
            ok = (0 <= irhs) if op == "<=" else (0 >= irhs) if op == ">=" else (0 == irhs)
            if ok:
                return
            if self.use_cpsat:
                assert self.cp is not None
                if not active_true and not active_false:
                    self.cp.add_bool_or([])
                else:
                    self.cp.add_bool_or(
                        [self.cp_vars[b].Not() for b in active_true]
                        + [self.cp_vars[b] for b in active_false]
                    )
                return
            if not active_true and not active_false:
                z = self.new_bool()
                self.rows.append(({z: 1}, "==", 2))
            else:
                cl: dict[int, int] = {}
                for b in active_true:
                    cl[b] = cl.get(b, 0) + 1
                for b in active_false:
                    cl[b] = cl.get(b, 0) - 1
                self.rows.append((cl, "<=", len(active_true) - 1))
            return

        if self.use_cpsat:
            assert self.cp is not None
            if len(acc) == 1:
                (v0, c0), = acc.items()
                expr = self.cp_vars[v0] if c0 == 1 else (c0 * self.cp_vars[v0])
            else:
                expr = _cp_model.LinearExpr.weighted_sum(
                    [self.cp_vars[v] for v in acc],
                    list(acc.values()),
                )
            if op == "<=":
                ct = self.cp.add(expr <= irhs)
            elif op == ">=":
                ct = self.cp.add(expr >= irhs)
            else:
                ct = self.cp.add(expr == irhs)
            if active_true or active_false:
                lits = [self.cp_vars[b] for b in active_true] + [
                    self.cp_vars[b].Not() for b in active_false
                ]
                ct.only_enforce_if(lits)
            return

        if not active_true and not active_false:
            self.rows.append((acc, op, irhs))
            return

        if op == "==":
            self.add_row(terms, "<=", rhs, enf_true=active_true, enf_false=active_false)
            self.add_row(terms, ">=", rhs, enf_true=active_true, enf_false=active_false)
            return

        max_lhs = sum((c * self.ubs[v] if c > 0 else c * self.lbs[v]) for v, c in acc.items())
        min_lhs = sum((c * self.lbs[v] if c > 0 else c * self.ubs[v]) for v, c in acc.items())
        if op == "<=":
            big_m = max(0, max_lhs - irhs)
            if big_m == 0:
                return
            aug = dict(acc)
            rhs_adj = irhs
            for b in active_true:
                aug[b] = aug.get(b, 0) + big_m
                rhs_adj += big_m
            for b in active_false:
                aug[b] = aug.get(b, 0) - big_m
            self.rows.append((aug, "<=", rhs_adj))
        else:
            big_m = max(0, irhs - min_lhs)
            if big_m == 0:
                return
            aug = dict(acc)
            rhs_adj = irhs
            for b in active_true:
                aug[b] = aug.get(b, 0) - big_m
                rhs_adj -= big_m
            for b in active_false:
                aug[b] = aug.get(b, 0) + big_m
            self.rows.append((aug, ">=", rhs_adj))

    def add_le(
        self,
        terms: Sequence[tuple[int, int]],
        rhs: int,
        *,
        enf_true: Sequence[int] = (),
        enf_false: Sequence[int] = (),
    ) -> None:
        self.add_row(terms, "<=", rhs, enf_true=enf_true, enf_false=enf_false)

    def add_ge(
        self,
        terms: Sequence[tuple[int, int]],
        rhs: int,
        *,
        enf_true: Sequence[int] = (),
        enf_false: Sequence[int] = (),
    ) -> None:
        self.add_row(terms, ">=", rhs, enf_true=enf_true, enf_false=enf_false)

    def add_eq(
        self,
        terms: Sequence[tuple[int, int]],
        rhs: int,
        *,
        enf_true: Sequence[int] = (),
        enf_false: Sequence[int] = (),
    ) -> None:
        self.add_row(terms, "==", rhs, enf_true=enf_true, enf_false=enf_false)

    def add_exactly_one(self, bool_vars: Sequence[int]) -> None:
        if self.use_cpsat:
            assert self.cp is not None
            live: list[Any] = []
            ones = 0
            for v in bool_vars:
                if self.lbs[v] == self.ubs[v]:
                    if self.lbs[v] == 1:
                        ones += 1
                else:
                    live.append(self.cp_vars[v])
            if ones == 1:
                for lv in live:
                    self.cp.add(lv == 0)
            elif ones > 1:
                self.cp.add_bool_or([])
            else:
                self.cp.add_exactly_one(live)
        else:
            self.add_eq([(v, 1) for v in bool_vars], 1)

    def add_min_const(
        self,
        target: int,
        expr_terms: Sequence[tuple[int, int]],
        const_offset: int,
        cap: int,
        *,
        enf_true: Sequence[int] = (),
        enf_false: Sequence[int] = (),
    ) -> None:
        if self.use_cpsat and not enf_true and not enf_false:
            assert self.cp is not None
            lin_expr = _cp_model.LinearExpr.weighted_sum(
                [self.cp_vars[v] for v, _ in expr_terms],
                [int(c) for _, c in expr_terms],
            ) + int(const_offset)
            self.cp.add_min_equality(self.cp_vars[target], [lin_expr, int(cap)])
            return

        b_cap = self.new_bool()
        neg_x = [(v, -c) for v, c in expr_terms]
        self.add_le([(target, 1), *neg_x], const_offset, enf_true=enf_true, enf_false=enf_false)
        self.add_le([(target, 1)], cap, enf_true=enf_true, enf_false=enf_false)
        self.add_ge(
            [(target, 1), *neg_x],
            const_offset,
            enf_true=[*enf_true],
            enf_false=[*enf_false, b_cap],
        )
        self.add_eq([(target, 1)], cap, enf_true=[*enf_true, b_cap], enf_false=enf_false)
        self.add_ge([*expr_terms], cap - const_offset, enf_true=[*enf_true, b_cap], enf_false=enf_false)

    def add_step_function(
        self,
        x_var: int,
        x_min: int,
        x_max: int,
        intervals: Sequence[tuple[int, int, int]],
    ) -> tuple[int, tuple[int, ...]]:
        """Encode exact step function over `intervals` using convex-hull telescoping facets."""
        ix_min, ix_max = int(x_min), int(x_max)
        base_val = int(intervals[0][2])
        active: list[tuple[int, int]] = []
        for j in range(1, len(intervals)):
            lo_j = int(intervals[j][0])
            dv = int(intervals[j][2]) - int(intervals[j - 1][2])
            if lo_j <= ix_min:
                base_val += dv
            elif lo_j <= ix_max:
                active.append((lo_j, dv))
        if not active:
            return self.const(base_val), ()

        k = len(active)
        g_s = [self.new_bool() for _ in range(k)]
        for i in range(k - 1):
            self.add_ge([(g_s[i], 1), (g_s[i + 1], -1)], 0)

        t_lo: list[tuple[int, int]] = [(x_var, 1)]
        prev_lo = ix_min
        for g_i, (lo_i, _) in zip(g_s, active):
            t_lo.append((g_i, -(lo_i - prev_lo)))
            prev_lo = lo_i
        self.add_ge(t_lo, ix_min)

        t_hi: list[tuple[int, int]] = [(x_var, 1)]
        for i, g_i in enumerate(g_s):
            u_cur = active[i][0] - 1
            u_nxt = (active[i + 1][0] - 1) if (i + 1 < k) else ix_max
            t_hi.append((g_i, -(u_nxt - u_cur)))
        self.add_le(t_hi, active[0][0] - 1)

        for g_i, (lo_i, _) in zip(g_s, active):
            self.add_ge([(x_var, 1), (g_i, -(lo_i - ix_min))], ix_min)
            self.add_le([(x_var, 1), (g_i, -(ix_max - (lo_i - 1)))], lo_i - 1)

        cand_vals = [base_val]
        cur_v = base_val
        for _, dv in active:
            cur_v += dv
            cand_vals.append(cur_v)
        y_var = self.new_int(min(cand_vals), max(cand_vals))
        self.add_eq([(y_var, 1), *((g_i, -dv) for g_i, (_, dv) in zip(g_s, active))], base_val)
        return y_var, tuple(g_s)

    def solve(
        self,
        obj_terms: Sequence[tuple[int, int]],
        *,
        max_seconds: float,
        cp_workers: int,
        require_optimal: bool = True,
        hint: Mapping[int, int] | None = None,
    ) -> list[int] | None:
        if max_seconds <= 0.0:
            if require_optimal:
                raise RuntimeError("Oracle time budget exhausted before proving OPTIMAL")
            return None
        if self.use_cpsat:
            assert self.cp is not None
            live_obj = [(self.cp_vars[v], int(c)) for v, c in obj_terms if int(c) != 0]
            if live_obj:
                self.cp.maximize(
                    _cp_model.LinearExpr.weighted_sum(
                        [var for var, _ in live_obj],
                        [coef for _, coef in live_obj],
                    )
                )
            else:
                self.cp.maximize(0)
            if hint:
                self.cp.clear_hints()
                for v_i, val in hint.items():
                    if 0 <= v_i < len(self.cp_vars) and self.lbs[v_i] < self.ubs[v_i]:
                        self.cp.add_hint(self.cp_vars[v_i], int(val))
            solver = _cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = float(max_seconds)
            solver.parameters.num_workers = int(cp_workers)
            solver.parameters.relative_gap_limit = 0.0
            solver.parameters.absolute_gap_limit = 0.0
            status = solver.solve(self.cp)
            if status == _cp_model.OPTIMAL:
                return [int(solver.value(v)) for v in self.cp_vars]
            if status == _cp_model.FEASIBLE and not require_optimal:
                return [int(solver.value(v)) for v in self.cp_vars]
            if status == _cp_model.INFEASIBLE:
                if require_optimal:
                    raise ValueError("Oracle CP-SAT model is mathematically INFEASIBLE under given constraints")
                return None
            if not require_optimal:
                return None
            raise RuntimeError(
                f"CP-SAT failed to prove OPTIMAL within {max_seconds:.2f}s "
                f"(status={solver.status_name(status)})"
            )
        return _solve_linear_highs_fallback(
            self.lbs,
            self.ubs,
            self.rows,
            obj_terms,
            max_seconds=max_seconds,
            require_optimal=require_optimal,
        )


# ---------------------------------------------------------------------------
# Internal Exact Bitmask State-Space Simulator + Master CP-SAT + Benders Oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _OracleEnv:
    eng: RulesEngine
    purchase_exp: int
    num_tiles: int
    walkable_tids: tuple[int, ...]
    tile_to_idx: dict[int, int]
    start_idx: int
    adj: tuple[tuple[int, ...], ...]
    adj_mask: tuple[int, ...]
    comp_id: tuple[int, ...]
    num_comps: int
    comp_members: tuple[tuple[int, ...], ...]
    hex_dist: tuple[tuple[int, ...], ...]
    unreachable_d: int
    t_type: tuple[int, ...]
    is_reusable: tuple[bool, ...]
    reusable_mask: int
    is_portal: tuple[bool, ...]
    portal_mask: int
    is_camp: tuple[bool, ...]
    is_merchant: tuple[bool, ...]
    is_trial: tuple[bool, ...]
    ap_cost: tuple[int, ...]
    ch_00: tuple[int, ...]
    ch_10: tuple[int, ...]
    ch_01: tuple[int, ...]
    ch_11: tuple[int, ...]
    res_base_exp: tuple[int, ...]
    res_wm_bonus: tuple[int, ...]
    grants_scroll: tuple[bool, ...]
    patrol_pts: tuple[int, ...]
    wt_grant_kind: tuple[int, ...]
    wt_grant_cnt: tuple[int, ...]
    raw_pairs: tuple[tuple[int, int], ...]
    num_portals: int
    portal_partner_idx: tuple[int, ...]
    portal_grp_idx: tuple[int, ...]
    portal_act_near: bool
    portal_act_remote: bool
    portal_burns_buff: bool
    swift_zero_ok: bool
    grant_after_consume: bool
    reach_all: frozenset[int]
    idom: dict[int, int]
    doms: dict[int, frozenset[int]]
    rooted_trees: tuple[tuple[tuple[int, ...], int], ...]
    bagua_req_ids: tuple[int, ...]
    bagua_req_cnt: int
    bagua_badge_masks: tuple[int, ...]
    bagua_possible: bool
    konoha_req_ids: tuple[int, ...]
    konoha_req_cnt: int
    konoha_pct: int
    konoha_badge_masks: tuple[int, ...]
    konoha_possible: bool
    tiles_by_badge: dict[int, tuple[int, ...]]
    season_days: int
    daily_recovery: int
    max_ap: int
    spawn_ap: int
    max_trials: int
    max_scrolls: int
    start_scrolls: int
    merchant_price: int
    patrol_min_occ: int
    c100: int
    c200: int
    fresh_weekly_pool: tuple[int, ...]
    cycle_of_day: tuple[int, ...]
    cycle_windows: tuple[tuple[int, int], ...]
    num_cycles: int
    max_weekly_exp: int
    max_exp: int
    num_teams: int
    team_req_exp: tuple[int, ...]
    df_intervals: tuple[tuple[int, int, int], ...]
    pg_intervals: tuple[tuple[int, int, int], ...]
    camp_food_by_day: tuple[int, ...]
    max_food: int
    max_buff_cap: tuple[int, int, int]
    max_patrol_single: int
    max_k_pat: int
    max_cpts: int
    has_merchants: bool
    max_affordable_merchants: int
    mv_unocc: int
    mv_occ: int
    mv_b_unocc: int
    mv_b_occ: int


def _build_oracle_env(eng: RulesEngine, purchase_exp: int) -> _OracleEnv:
    d = eng.data
    s0 = eng.initial_state()
    season_days = int(eng.season_days)
    exp_per_lv = int(d.levels["exp_per_level"])

    walkable_tids = tuple(sorted(tid for tid, t in d.tiles.items() if t.walkable))
    num_tiles = len(walkable_tids)
    tile_to_idx = {tid: idx for idx, tid in enumerate(walkable_tids)}
    start_tid = int(s0.team(0).tile_id)
    start_idx = tile_to_idx[start_tid]

    adj = tuple(
        tuple(tile_to_idx[nb] for nb in d.tiles[tid].normal_neighbors_walkable if nb in tile_to_idx)
        for tid in walkable_tids
    )
    adj_mask = tuple(sum((1 << nb) for nb in nbs) for nbs in adj)
    comp_id = tuple(int(eng.movement_graph.component_of[tid]) for tid in walkable_tids)
    num_comps = len(eng.movement_graph.components)
    comp_mems: list[list[int]] = [[] for _ in range(num_comps)]
    for v_i, c_i in enumerate(comp_id):
        comp_mems[c_i].append(v_i)
    comp_members = tuple(tuple(m) for m in comp_mems)

    unreachable_d = num_tiles + 1
    hex_dist = tuple(tuple(r) for r in _compute_all_pairs_bfs(adj, unreachable_d))

    t_type = tuple(int(d.tiles[tid].type) for tid in walkable_tids)
    is_reusable = tuple(tt in REUSABLE_OCCUPIED_TILE_TYPES for tt in t_type)
    reusable_mask = sum((1 << v) for v, r in enumerate(is_reusable) if r)
    is_portal = tuple(tt == TELEPORT_TILE_TYPE for tt in t_type)
    portal_mask = sum((1 << v) for v, p in enumerate(is_portal) if p)
    is_camp = tuple(tt == 306 for tt in t_type)
    is_merchant = tuple(tt == 302 for tt in t_type)
    is_trial = tuple(
        tt == 203 and d.tiles[tid].buff_id is not None and bool(eng.track_trial_buffs)
        for tt, tid in zip(t_type, walkable_tids)
    )
    ap_cost = tuple(int(d.occupy_action_cost(d.tiles[tid]).get("value") or 0) for tid in walkable_tids)

    raw_pairs = tuple(
        sorted(
            {
                (min(tile_to_idx[u], tile_to_idx[v]), max(tile_to_idx[u], tile_to_idx[v]))
                for u, v in d.teleport_map.items()
                if u in tile_to_idx and v in tile_to_idx
            }
        )
    )
    num_portals = len(raw_pairs)
    p_part = [-1] * num_tiles
    p_grp = [-1] * num_tiles
    for p_i, (u_p, v_p) in enumerate(raw_pairs):
        p_part[u_p] = v_p
        p_part[v_p] = u_p
        p_grp[u_p] = p_i
        p_grp[v_p] = p_i

    ft_pol = eng.policy.fixed_teleport
    portal_act_near = bool(ft_pol.activates_near_endpoint_as_occupied)
    portal_act_remote = bool(ft_pol.activates_remote_endpoint_as_occupied)
    portal_burns_buff = bool(ft_pol.strategic_buff_counts_consumed)
    swift_zero_ok = eng.policy.swift_zero is SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO
    grant_after_consume = eng.policy.buff_acquisition is BuffAcquisitionOrder.GRANT_AFTER_CONSUME

    can_dom = [(not is_portal[v]) or (portal_act_near and portal_act_remote) for v in range(num_tiles)]
    reach_set, idom, doms_raw = _compute_dominators_and_reachable(start_idx, adj, raw_pairs, can_dom)
    rooted_trees = tuple(_find_rooted_portal_free_trees(adj, reach_set, start_idx, is_portal))

    bagua_ch_mod = float(eng._bagua_challenge)
    supply_ch_mod = float(eng._supply_challenge)
    c00, c10, c01, c11 = [], [], [], []
    for tid in walkable_tids:
        bc = int(eng.base_challenge_cost(d.tiles[tid]).get("value") or 0)
        c00.append(bc)
        c10.append(int(round(bc * (1.0 + bagua_ch_mod))) if bc > 0 else 0)
        c01.append(int(round(bc * (1.0 + supply_ch_mod))) if bc > 0 else 0)
        c11.append(int(round(bc * (1.0 + bagua_ch_mod + supply_ch_mod))) if bc > 0 else 0)

    tr_score = int(d.v10["blocks"]["training"]["first_clear_full_score"]["value"])
    tr_exp = int(eng.training_rank_exp(tr_score))
    wm_pct = int(eng._war_merit_percent)
    r_bexp, r_wm, g_sc, p_pts = [], [], [], []
    wt_k = [-1] * num_tiles
    wt_c = [0] * num_tiles
    for v_i, tid in enumerate(walkable_tids):
        tile = d.tiles[tid]
        tt = t_type[v_i]
        be = tr_exp if tt == TRAINING_TILE_TYPE else int(eng.base_tile_exp(tile) or 0)
        r_bexp.append(be)
        r_wm.append((be * wm_pct) // 100 if be > 0 else 0)
        g_sc.append(bool(tt == 202 and (d.boss_by_tile.get(tid) or {}).get("grants_teleport_scroll")))
        p_pts.append(0 if tt == TELEPORT_TILE_TYPE else int(eng.patrol_points_for_tile_level(tile.level) or 0))
        if tt == 304:
            sb = d.strategic_buff_for_tile(tid)
            if sb is None:
                raise ValueError(f"Watchtower {tid} has no strategic buff mapping")
            wt_k[v_i] = BUFF_NAMES.index(str(sb["buff"]))
            wt_c[v_i] = int(sb["count"])

    themes = d.medals.get("themes", {})
    theme1 = themes.get("1") or {}
    bagua_req_ids = tuple(sorted(set(int(x) for x in theme1.get("badge_ids", ()))))
    bagua_req_cnt = int(theme1.get("badge_count", len(bagua_req_ids)))
    t_by_badge_raw: dict[int, list[int]] = {}
    for v_i, tid in enumerate(walkable_tids):
        if v_i in reach_set and d.tiles[tid].badge_id is not None:
            t_by_badge_raw.setdefault(int(d.tiles[tid].badge_id), []).append(v_i)
    tiles_by_badge = {k: tuple(vs) for k, vs in t_by_badge_raw.items()}
    bagua_badge_masks = tuple(
        sum((1 << v) for v in tiles_by_badge.get(bid, ()))
        for bid in bagua_req_ids
        if bid in tiles_by_badge
    )
    bagua_possible = bagua_req_cnt > 0 and len(bagua_badge_masks) >= bagua_req_cnt

    theme3 = themes.get("3") or {}
    konoha_req_ids = tuple(sorted(set(int(x) for x in theme3.get("badge_ids", ()))))
    konoha_req_cnt = int(theme3.get("badge_count", len(konoha_req_ids)))
    konoha_pct = int(theme3.get("param", 0)) if konoha_req_cnt > 0 else 0
    konoha_badge_masks = tuple(
        sum((1 << v) for v in tiles_by_badge.get(bid, ()))
        for bid in konoha_req_ids
        if bid in tiles_by_badge
    )
    konoha_possible = konoha_req_cnt > 0 and konoha_pct > 0 and len(konoha_badge_masks) >= konoha_req_cnt

    unlock_specs = sorted((int(e["team_index"]), int(e["unlock_level"])) for e in d.teams["unlock_levels"])
    daily_recovery = int(d.season["daily_action_recovery"])
    max_ap = int(d.season["max_action_storage"])
    spawn_ap = int(d.teams["new_team_spawn_actions"])
    max_trials = int(d.buffs["max_buffs_per_team"])
    max_scrolls = int(d.movement_rules["teleport_scroll"]["max_per_season"])
    start_scrolls = int(s0.teleport_scrolls)
    merchant_price = int(d.v10["blocks"]["merchant"]["exchange_price"]["value"])
    raw_min_pat = d.patrol.get("min_occupied_tiles", 5)
    patrol_min_occ = int(raw_min_pat["value"] if isinstance(raw_min_pat, Mapping) else raw_min_pat)

    c100 = int(eng.weekly_plan.items.count(100))
    c200 = int(eng.weekly_plan.items.count(200))
    fresh_pool = tuple(sorted(int(x) for x in eng.weekly_plan.fresh_pool()))
    cyc_of_d = [0]
    cyc_wins: list[tuple[int, int]] = []
    for dy in range(1, season_days + 1):
        cyc = int(eng.calendar.cycle_of(dy))
        cyc_of_d.append(cyc)
        if not cyc_wins or len(cyc_wins) - 1 < cyc:
            cyc_wins.append((dy, dy))
        else:
            cyc_wins[-1] = (cyc_wins[-1][0], dy)
    num_cycles = len(cyc_wins)
    max_weekly_exp = num_cycles * int(eng.weekly_plan.total)
    max_map_exp = sum(r_bexp[v] + r_wm[v] for v in reach_set if v != start_idx and not is_portal[v])
    max_exp = int(s0.exp) + purchase_exp + max_weekly_exp + max_map_exp

    unlock_specs = [(ti, ul) for ti, ul in unlock_specs if max(0, (ul - 1) * exp_per_lv) <= max_exp]
    num_teams = len(unlock_specs)
    team_req_exp = tuple(max(0, (ul - 1) * exp_per_lv) for _, ul in unlock_specs)

    df_intervals = tuple(_compress_exp_step_table(eng, "daily_food", max_exp))
    pg_intervals = tuple(_compress_exp_step_table(eng, "patrol_grid_count", max_exp))

    if any(is_camp[v] and v in reach_set for v in range(num_tiles)) and d.food_tents.get("camps"):
        camp_food_by_day = tuple([0] + [int(eng.camp_food(dy) or 0) for dy in range(1, season_days + 1)])
    else:
        camp_food_by_day = tuple([0] * (season_days + 1))

    max_daily_food = max(val for _, _, val in df_intervals)
    max_food = (
        int(s0.food)
        + max(0, season_days - 1) * max_daily_food
        + sum(1 for v in reach_set if is_camp[v]) * max(camp_food_by_day, default=0)
    )
    max_buff_cap = (
        sum(wt_c[v] for v in reach_set if wt_k[v] == 0),
        sum(wt_c[v] for v in reach_set if wt_k[v] == 1),
        sum(wt_c[v] for v in reach_set if wt_k[v] == 2),
    )

    reach_p_pts = sorted((p_pts[v] for v in reach_set if p_pts[v] > 0), reverse=True)
    max_k_pat = max(val for _, _, val in pg_intervals)
    max_patrol_single = sum(reach_p_pts[:max_k_pat]) if len(reach_set) >= patrol_min_occ else 0
    if konoha_possible and max_patrol_single > 0:
        max_patrol_single += (max_patrol_single * konoha_pct) // 100
    max_cpts = int(s0.conquest_points) + season_days * max_patrol_single

    n_merch = sum(1 for v in reach_set if is_merchant[v])
    max_aff_merch = min(n_merch, max_cpts // merchant_price if merchant_price > 0 else n_merch) if n_merch else 0

    return _OracleEnv(
        eng=eng,
        purchase_exp=purchase_exp,
        num_tiles=num_tiles,
        walkable_tids=walkable_tids,
        tile_to_idx=tile_to_idx,
        start_idx=start_idx,
        adj=adj,
        adj_mask=adj_mask,
        comp_id=comp_id,
        num_comps=num_comps,
        comp_members=comp_members,
        hex_dist=hex_dist,
        unreachable_d=unreachable_d,
        t_type=t_type,
        is_reusable=is_reusable,
        reusable_mask=reusable_mask,
        is_portal=is_portal,
        portal_mask=portal_mask,
        is_camp=is_camp,
        is_merchant=is_merchant,
        is_trial=is_trial,
        ap_cost=ap_cost,
        ch_00=tuple(c00),
        ch_10=tuple(c10),
        ch_01=tuple(c01),
        ch_11=tuple(c11),
        res_base_exp=tuple(r_bexp),
        res_wm_bonus=tuple(r_wm),
        grants_scroll=tuple(g_sc),
        patrol_pts=tuple(p_pts),
        wt_grant_kind=tuple(wt_k),
        wt_grant_cnt=tuple(wt_c),
        raw_pairs=raw_pairs,
        num_portals=num_portals,
        portal_partner_idx=tuple(p_part),
        portal_grp_idx=tuple(p_grp),
        portal_act_near=portal_act_near,
        portal_act_remote=portal_act_remote,
        portal_burns_buff=portal_burns_buff,
        swift_zero_ok=swift_zero_ok,
        grant_after_consume=grant_after_consume,
        reach_all=frozenset(reach_set),
        idom=idom,
        doms={k: frozenset(vs) for k, vs in doms_raw.items()},
        rooted_trees=rooted_trees,
        bagua_req_ids=bagua_req_ids,
        bagua_req_cnt=bagua_req_cnt,
        bagua_badge_masks=bagua_badge_masks,
        bagua_possible=bagua_possible,
        konoha_req_ids=konoha_req_ids,
        konoha_req_cnt=konoha_req_cnt,
        konoha_pct=konoha_pct,
        konoha_badge_masks=konoha_badge_masks,
        konoha_possible=konoha_possible,
        tiles_by_badge=tiles_by_badge,
        season_days=season_days,
        daily_recovery=daily_recovery,
        max_ap=max_ap,
        spawn_ap=spawn_ap,
        max_trials=max_trials,
        max_scrolls=max_scrolls,
        start_scrolls=start_scrolls,
        merchant_price=merchant_price,
        patrol_min_occ=patrol_min_occ,
        c100=c100,
        c200=c200,
        fresh_weekly_pool=fresh_pool,
        cycle_of_day=tuple(cyc_of_d),
        cycle_windows=tuple(cyc_wins),
        num_cycles=num_cycles,
        max_weekly_exp=max_weekly_exp,
        max_exp=max_exp,
        num_teams=num_teams,
        team_req_exp=team_req_exp,
        df_intervals=df_intervals,
        pg_intervals=pg_intervals,
        camp_food_by_day=camp_food_by_day,
        max_food=max_food,
        max_buff_cap=max_buff_cap,
        max_patrol_single=max_patrol_single,
        max_k_pat=max_k_pat,
        max_cpts=max_cpts,
        has_merchants=max_aff_merch > 0,
        max_affordable_merchants=max_aff_merch,
        mv_unocc=int(eng._move_unoccupied),
        mv_occ=int(eng._move_occupied),
        mv_b_unocc=int(eng._bagua_move_unocc),
        mv_b_occ=int(eng._bagua_move_occ),
    )


def _monotone_ub_intervals(
    intervals: Sequence[tuple[int, int, int]],
) -> tuple[tuple[int, int, int], ...]:
    out: list[tuple[int, int, int]] = []
    cur_m = int(intervals[0][2])
    for lo, hi, val in intervals:
        if int(val) > cur_m:
            cur_m = int(val)
        if out and out[-1][2] == cur_m:
            out[-1] = (out[-1][0], int(hi), cur_m)
        else:
            out.append((int(lo), int(hi), cur_m))
    return tuple(out)


def _solve_master_cpsat(
    env: _OracleEnv,
    *,
    require_bagua: bool | None,
    max_bagua_day: int | None,
    min_bagua_day: int | None,
    benders_cuts: Sequence[tuple[int, int]],
    global_ub_cap: int | None,
    max_seconds: float,
    cp_workers: int,
    prefer_cpsat: bool,
) -> tuple[int, int, int, int]:
    """Solve exact Milestone-Bucket + Tile Master CP-SAT relaxation (`status == OPTIMAL`).

    Returns `(ub_pure_exp, opt_occ_mask, opt_wm_mask, opt_sup_mask)`.
    """
    mdl = _DualBackendModel(use_cpsat=prefer_cpsat)
    c_zero = mdl.const(0)
    c_one = mdl.const(1)
    D = env.season_days
    N = env.num_tiles
    s0 = env.eng.initial_state()

    if len(env.df_intervals) == 1 and not env.has_merchants:
        ms_days = list(range(1, D + 1))
    else:
        ms_set: set[int] = {1, max(1, D - 1), D}
        for d_lo, d_hi in env.cycle_windows:
            ms_set.add(d_lo)
            ms_set.add(d_hi)
        for dy in range(1, D):
            if env.camp_food_by_day[dy] != env.camp_food_by_day[dy + 1]:
                ms_set.add(dy)
        if max_bagua_day is not None:
            mbd_c = int(max_bagua_day)
            if mbd_c < 1:
                raise ValueError(f"max_bagua_day must be >= 1, got {mbd_c}")
            ms_set.add(min(mbd_c, D))
        if min_bagua_day is not None and int(min_bagua_day) > 1:
            ms_set.add(min(int(min_bagua_day) - 1, D))
        ms_days = sorted(d for d in ms_set if 1 <= d <= D)

    B = len(ms_days)
    b_of_day: dict[int, int] = {d_val: idx_b + 1 for idx_b, d_val in enumerate(ms_days)}
    d_start_b = [0]
    d_end_b = [0]
    len_b = [0]
    for idx_b, d_val in enumerate(ms_days):
        ds = 1 if idx_b == 0 else (ms_days[idx_b - 1] + 1)
        d_start_b.append(ds)
        d_end_b.append(d_val)
        len_b.append(d_val - ds + 1)

    ub_df_ints = _monotone_ub_intervals(env.df_intervals)
    ub_pg_ints = _monotone_ub_intervals(env.pg_intervals)

    occ_d: list[list[int]] = []
    pact_d: list[list[int]] = []
    for b in range(B + 1):
        p_row = [
            c_zero if (b == 0 or env.raw_pairs[p_i][0] not in env.reach_all) else mdl.new_bool()
            for p_i in range(env.num_portals)
        ]
        pact_d.append(p_row)
        o_row: list[int] = []
        for v in range(N):
            if v == env.start_idx:
                o_row.append(c_one)
            elif v not in env.reach_all or (env.is_merchant[v] and not env.has_merchants):
                o_row.append(c_zero)
            elif b == 0:
                o_row.append(c_zero)
            elif env.is_portal[v] and env.portal_act_near and env.portal_act_remote:
                o_row.append(p_row[env.portal_grp_idx[v]])
            else:
                o_row.append(mdl.new_bool())
        occ_d.append(o_row)

    for b in range(1, B + 1):
        for v in env.reach_all:
            if v != env.start_idx:
                mdl.add_ge([(occ_d[b][v], 1), (occ_d[b - 1][v], -1)], 0)
        for p_i in range(env.num_portals):
            mdl.add_ge([(pact_d[b][p_i], 1), (pact_d[b - 1][p_i], -1)], 0)
        for v_dom, d_dom in env.idom.items():
            if env.is_portal[d_dom] and env.portal_partner_idx[d_dom] == v_dom:
                continue
            mdl.add_le([(occ_d[b][v_dom], 1), (occ_d[b][d_dom], -1)], 0)
        for v in env.reach_all:
            if v != env.start_idx and not env.is_portal[v]:
                mdl.add_le([(occ_d[b][v], 1), *((occ_d[b][nb], -1) for nb in env.adj[v])], 0)

    has_bagua_d: list[int] = [c_one if env.eng.has_bagua(s0) else c_zero]
    has_konoha_d: list[int] = [c_one if env.eng.has_konoha_badge_set(s0) else c_zero]
    for b in range(1, B + 1):
        if not env.bagua_possible:
            has_bagua_d.append(c_zero)
        else:
            hb = mdl.new_bool()
            b_vs: list[int] = []
            for bid in env.bagua_req_ids:
                hs = env.tiles_by_badge.get(bid, ())
                if not hs:
                    continue
                if len(hs) == 1:
                    b_vs.append(occ_d[b][hs[0]])
                else:
                    bv = mdl.new_bool()
                    for hv in hs:
                        mdl.add_ge([(bv, 1), (occ_d[b][hv], -1)], 0)
                    mdl.add_le([(bv, 1), *((occ_d[b][hv], -1) for hv in hs)], 0)
                    b_vs.append(bv)
            if len(b_vs) == env.bagua_req_cnt:
                for bv in b_vs:
                    mdl.add_le([(hb, 1), (bv, -1)], 0)
                mdl.add_ge([(hb, 1), *((bv, -1) for bv in b_vs)], 1 - env.bagua_req_cnt)
            else:
                mdl.add_ge([*((bv, 1) for bv in b_vs), (hb, -env.bagua_req_cnt)], 0)
                mdl.add_le(
                    [*((bv, 1) for bv in b_vs), (hb, -(len(b_vs) - env.bagua_req_cnt + 1))],
                    env.bagua_req_cnt - 1,
                )
            has_bagua_d.append(hb)

        if not (env.has_merchants and env.konoha_possible):
            has_konoha_d.append(c_zero)
        else:
            hk = mdl.new_bool()
            k_vs: list[int] = []
            for bid in env.konoha_req_ids:
                hs = env.tiles_by_badge.get(bid, ())
                if not hs:
                    continue
                if len(hs) == 1:
                    k_vs.append(occ_d[b][hs[0]])
                else:
                    kv = mdl.new_bool()
                    for hv in hs:
                        mdl.add_ge([(kv, 1), (occ_d[b][hv], -1)], 0)
                    mdl.add_le([(kv, 1), *((occ_d[b][hv], -1) for hv in hs)], 0)
                    k_vs.append(kv)
            for kv in k_vs:
                mdl.add_le([(hk, 1), (kv, -1)], 0)
            mdl.add_ge([(hk, 1), *((kv, -1) for kv in k_vs)], 1 - len(k_vs))
            has_konoha_d.append(hk)

    if require_bagua is True:
        mdl.add_eq([(has_bagua_d[B], 1)], 1)
    elif require_bagua is False:
        mdl.add_eq([(has_bagua_d[B], 1)], 0)
    if max_bagua_day is not None:
        mbd = int(max_bagua_day)
        if mbd < 1:
            raise ValueError(f"max_bagua_day must be >= 1, got {mbd}")
        mdl.add_eq([(has_bagua_d[b_of_day[min(mbd, D)]], 1)], 1)
    if min_bagua_day is not None:
        mnd = int(min_bagua_day)
        mdl.add_eq([(has_bagua_d[B], 1)], 1)
        if mnd > 1:
            mdl.add_eq([(has_bagua_d[b_of_day[min(mnd - 1, D)]], 1)], 0)

    # Per-tile buff usage at resolution (`use_swift`, `use_supply`, `use_wm`, `use_bagua_ch`)
    non_start_non_portals = [v for v in sorted(env.reach_all) if v != env.start_idx and not env.is_portal[v]]
    non_start_portals = (
        [
            p_i
            for p_i, (u_p, v_p) in enumerate(env.raw_pairs)
            if u_p in env.reach_all and env.start_idx not in (u_p, v_p)
        ]
        if (env.portal_act_near and env.portal_act_remote)
        else []
    )
    use_b: list[list[int]] = [[c_zero] * N for _ in range(3)]
    for b_k in range(3):
        if env.max_buff_cap[b_k] == 0:
            continue
        wts_b = [v for v in non_start_non_portals if env.wt_grant_kind[v] == b_k]
        common_pre_wt: set[int] = (
            set.intersection(*(set(env.doms[wt]) | {wt} for wt in wts_b))
            if (wts_b and env.grant_after_consume)
            else set()
        )
        for v in non_start_non_portals:
            if b_k == 0 and env.ap_cost[v] == 0:
                continue
            if b_k == 1 and env.ch_00[v] == 0:
                continue
            if b_k == 2 and env.res_wm_bonus[v] == 0:
                continue
            if v in common_pre_wt:
                continue
            ub_v = mdl.new_bool()
            mdl.add_le([(ub_v, 1), (occ_d[B][v], -1)], 0)
            for b in range(1, B):
                mdl.add_le(
                    [(ub_v, 1), (occ_d[b][v], 1), *((occ_d[b][wt], -1) for wt in wts_b)],
                    1,
                )
            use_b[b_k][v] = ub_v

        wt_comps = {env.comp_id[wt] for wt in wts_b}
        if len(wt_comps) == 1 and env.portal_burns_buff:
            (c_wt,) = wt_comps
            outside_vs = [v for v in non_start_non_portals if env.comp_id[v] != c_wt and use_b[b_k][v] != c_zero]
            if outside_vs:
                any_out = mdl.new_bool()
                for ov in outside_vs:
                    mdl.add_le([(use_b[b_k][ov], 1), (any_out, -1)], 0)
                mdl.add_le(
                    [
                        *((use_b[b_k][v], 1) for v in non_start_non_portals),
                        (any_out, 1),
                        *((occ_d[B][wt], -env.wt_grant_cnt[wt]) for wt in wts_b),
                    ],
                    0,
                )
            else:
                mdl.add_le(
                    [
                        *((use_b[b_k][v], 1) for v in non_start_non_portals),
                        *((occ_d[B][wt], -env.wt_grant_cnt[wt]) for wt in wts_b),
                    ],
                    0,
                )
        else:
            mdl.add_le(
                [
                    *((use_b[b_k][v], 1) for v in non_start_non_portals),
                    *((occ_d[B][wt], -env.wt_grant_cnt[wt]) for wt in wts_b),
                ],
                0,
            )

        if env.grant_after_consume and env.portal_burns_buff and env.num_comps > 1:
            for c_i in wt_comps:
                out_c_vs = [v for v in non_start_non_portals if env.comp_id[v] != c_i and use_b[b_k][v] != c_zero]
                if not out_c_vs:
                    continue
                mdl.add_le(
                    [
                        *((use_b[b_k][v], 1) for v in out_c_vs),
                        *(
                            (
                                occ_d[B][wt],
                                -(max(0, env.wt_grant_cnt[wt] - 1) if env.comp_id[wt] == c_i else env.wt_grant_cnt[wt]),
                            )
                            for wt in wts_b
                        ),
                    ],
                    0,
                )

    use_bagua_ch = [c_zero] * N
    pre_bagua_hull: set[int] = set()
    if env.bagua_possible:
        if len(env.bagua_req_ids) == env.bagua_req_cnt:
            for bid in env.bagua_req_ids:
                hs = env.tiles_by_badge.get(bid, ())
                if not hs:
                    continue
                common_d = set.intersection(*(set(env.doms[h]) for h in hs))
                pre_bagua_hull |= common_d
                if len(hs) == 1:
                    pre_bagua_hull.add(hs[0])
            pre_bagua_hull.discard(env.start_idx)
        for v in non_start_non_portals:
            if env.ch_00[v] == 0 or v in pre_bagua_hull:
                continue
            ubc = mdl.new_bool()
            mdl.add_le([(ubc, 1), (occ_d[B][v], -1)], 0)
            mdl.add_le([(ubc, 1), (has_bagua_d[B], -1)], 0)
            for b in range(1, B):
                mdl.add_le([(ubc, 1), (occ_d[b][v], 1), (has_bagua_d[b], -1)], 1)
            use_bagua_ch[v] = ubc
        all_bg_holders = sorted({v for bid in env.bagua_req_ids for v in env.tiles_by_badge.get(bid, ())})
        mdl.add_ge(
            [
                *((occ_d[B][v], 1) for v in all_bg_holders),
                *((use_bagua_ch[v], -1) for v in all_bg_holders),
                (has_bagua_d[B], -env.bagua_req_cnt),
            ],
            0,
        )

    # Weekly claims placed on earliest bucket of each cycle (dominating in order-free relaxation)
    wc100 = [c_zero] * (B + 1)
    wc200 = [c_zero] * (B + 1)
    for d_lo, d_hi in env.cycle_windows:
        b_first = next(b for b in range(1, B + 1) if d_end_b[b] >= d_lo and d_start_b[b] <= d_hi)
        wc100[b_first] = mdl.const(env.c100)
        wc200[b_first] = mdl.const(env.c200)

    min_e_day = int(s0.exp) + env.purchase_exp
    exp_d = [mdl.const(int(s0.exp))]
    unlocked_d: list[list[int]] = [
        [mdl.const(1 if int(s0.exp) >= env.team_req_exp[t] else 0) for t in range(env.num_teams)]
    ]
    cum_wm_d = [c_zero]
    for b in range(1, B + 1):
        wm_b = mdl.new_int(0, sum(env.res_wm_bonus))
        mdl.add_ge([(wm_b, 1), (cum_wm_d[b - 1], -1)], 0)
        mdl.add_le(
            [(wm_b, 1), *((occ_d[b][v], -env.res_wm_bonus[v]) for v in non_start_non_portals)],
            0,
        )
        if b == B:
            mdl.add_eq(
                [(wm_b, 1), *((use_b[2][v], -env.res_wm_bonus[v]) for v in non_start_non_portals)],
                0,
            )
        cum_wm_d.append(wm_b)

        e_b = mdl.new_int(min_e_day, env.max_exp)
        mdl.add_eq(
            [
                (e_b, 1),
                *((wc100[a], -100) for a in range(1, b + 1)),
                *((wc200[a], -200) for a in range(1, b + 1)),
                *((occ_d[b][v], -env.res_base_exp[v]) for v in non_start_non_portals),
                (wm_b, -1),
            ],
            min_e_day,
        )
        if b > 1:
            mdl.add_ge([(e_b, 1), (exp_d[b - 1], -1)], 0)
        exp_d.append(e_b)

        u_row = [c_one]
        for t in range(1, env.num_teams):
            req_e = env.team_req_exp[t]
            if min_e_day >= req_e:
                u_row.append(c_one)
            elif env.max_exp < req_e:
                u_row.append(c_zero)
            else:
                ut, _ = mdl.add_step_function(
                    e_b,
                    min_e_day,
                    env.max_exp,
                    ((min_e_day, req_e - 1, 0), (req_e, env.max_exp, 1)),
                )
                mdl.add_ge([(ut, 1), (unlocked_d[b - 1][t], -1)], 0)
                u_row.append(ut)
        unlocked_d.append(u_row)

    # Single-Team Prefix & Dominator-Gate FIFO Burn Cuts
    if env.grant_after_consume:
        for b_k in range(3):
            if env.max_buff_cap[b_k] == 0:
                continue
            wts_b = [v for v in non_start_non_portals if env.wt_grant_kind[v] == b_k]
            if len(wts_b) != 1:
                continue
            wt = wts_b[0]
            cap_c = env.wt_grant_cnt[wt]
            s_after_wt = [v for v in non_start_non_portals if wt in env.doms[v]]
            if not s_after_wt:
                continue

            # Precompute `z_by_b[b][u] >= use_b[b_k][u] - occ_d[b][u]`
            z_by_b: dict[int, dict[int, int]] = {}
            for b in range(1, B):
                zb: dict[int, int] = {}
                for u in non_start_non_portals:
                    if use_b[b_k][u] != c_zero:
                        z_u = mdl.new_bool()
                        mdl.add_ge([(z_u, 1), (use_b[b_k][u], -1), (occ_d[b][u], 1)], 0)
                        zb[u] = z_u
                z_by_b[b] = zb
                if env.num_teams > 1 and mdl.lbs[unlocked_d[b][1]] == 1:
                    continue
                if zb:
                    burned_b = mdl.new_int(0, cap_c)
                    mdl.add_min_const(
                        burned_b,
                        [(occ_d[b][v], 1) for v in s_after_wt],
                        0,
                        cap_c,
                    )
                    terms_burn = [(burned_b, 1), *((z_u, 1) for z_u in zb.values()), (occ_d[B][wt], -cap_c)]
                    if env.num_teams > 1:
                        terms_burn.append((unlocked_d[b][1], -cap_c))
                    mdl.add_le(terms_burn, 0)

            # Dominator-Gate FIFO Burn Cut when Team 1 cannot unlock before `v_gate`
            if env.num_teams >= 2:
                req_t1 = env.team_req_exp[1]
                max_df_pre_t1 = max(
                    (val for lo, _, val in env.df_intervals if lo < req_t1),
                    default=env.df_intervals[0][2],
                )
                for v_gate in s_after_wt:
                    d_gate = [w for w in s_after_wt if w == v_gate or w in env.doms[v_gate]]
                    if len(d_gate) <= 1:
                        continue
                    sub_gate = {w for w in non_start_non_portals if w == v_gate or v_gate in env.doms[w]}
                    cf_out = sum(
                        max(env.camp_food_by_day, default=0)
                        for cv in non_start_non_portals
                        if env.is_camp[cv] and cv not in sub_gate
                    )
                    sc_pre = min(env.max_scrolls, env.start_scrolls) + sum(
                        1 for sv in non_start_non_portals if env.grants_scroll[sv] and sv not in sub_gate
                    )
                    food_cap = int(s0.food) + max(0, D - 1) * max_df_pre_t1 + cf_out + sc_pre * env.mv_unocc
                    sup_out = any(
                        env.wt_grant_kind[w] == 1 and w not in sub_gate for w in non_start_non_portals
                    )
                    wm_out = any(
                        env.wt_grant_kind[w] == 2 and w not in sub_gate for w in non_start_non_portals
                    )
                    bg_out = env.bagua_possible and (
                        sum(
                            1
                            for bid in env.bagua_req_ids
                            if any(h not in sub_gate for h in env.tiles_by_badge.get(bid, ()))
                        )
                        >= env.bagua_req_cnt
                    )

                    def _knap_max(items_ce: Sequence[tuple[int, int]], cap_f: int) -> int:
                        if cap_f < 0:
                            return -10**9
                        dp = [0] * (cap_f + 1)
                        for c_i, e_i in items_ce:
                            if e_i <= 0:
                                continue
                            if c_i <= 0:
                                for f_i in range(cap_f + 1):
                                    dp[f_i] += e_i
                            elif c_i <= cap_f:
                                for f_i in range(cap_f, c_i - 1, -1):
                                    nv = dp[f_i - c_i] + e_i
                                    if nv > dp[f_i]:
                                        dp[f_i] = nv
                        return dp[cap_f]

                    it_no_bg = [
                        (
                            (env.ch_01[w] if sup_out else env.ch_00[w]) + env.mv_unocc,
                            env.res_base_exp[w] + (env.res_wm_bonus[w] if wm_out else 0),
                        )
                        for w in non_start_non_portals
                        if w not in sub_gate
                    ]
                    best_map_pre = _knap_max(it_no_bg, food_cap)
                    if bg_out and not (pre_bagua_hull & sub_gate):
                        fixed_c = sum(
                            (env.ch_01[w] if sup_out else env.ch_00[w]) + env.mv_unocc
                            for w in pre_bagua_hull
                            if not env.is_portal[w]
                        ) + sum(
                            env.mv_unocc
                            for p_i in non_start_portals
                            if any(ep in pre_bagua_hull for ep in env.raw_pairs[p_i])
                        )
                        fixed_e = sum(
                            env.res_base_exp[w] + (env.res_wm_bonus[w] if wm_out else 0)
                            for w in pre_bagua_hull
                            if not env.is_portal[w]
                        )
                        it_bg = [
                            (
                                (env.ch_11[w] if sup_out else env.ch_10[w]) + env.mv_b_unocc,
                                env.res_base_exp[w] + (env.res_wm_bonus[w] if wm_out else 0),
                            )
                            for w in non_start_non_portals
                            if w not in sub_gate and w not in pre_bagua_hull
                        ]
                        best_map_pre = max(best_map_pre, fixed_e + _knap_max(it_bg, food_cap - fixed_c))

                    if min_e_day + env.max_weekly_exp + best_map_pre < req_t1:
                        d_gate_set = set(d_gate)
                        r_gate = [x for x in s_after_wt if x not in d_gate_set]
                        for b in range(1, B):
                            zb = z_by_b[b]
                            late_zg = [zb[u] for u in zb if u not in d_gate_set]
                            if not late_zg:
                                continue
                            burned_g = mdl.new_int(0, cap_c)
                            mdl.add_min_const(
                                burned_g,
                                [(occ_d[B][v_gate], len(d_gate)), *((occ_d[b][x], 1) for x in r_gate)],
                                0,
                                cap_c,
                            )
                            mdl.add_le(
                                [
                                    (burned_g, 1),
                                    *((zu, 1) for zu in late_zg),
                                    (occ_d[B][v_gate], cap_c),
                                    (occ_d[b][v_gate], -cap_c),
                                ],
                                2 * cap_c,
                            )

    # Trial cap (`203` tiles)
    trial_vs = [v for v in non_start_non_portals if env.is_trial[v]]
    if trial_vs:
        mdl.add_le(
            [
                *((occ_d[B][v], 1) for v in trial_vs),
                *((unlocked_d[B][t], -env.max_trials) for t in range(env.num_teams)),
            ],
            0,
        )

    # AP balance on each bucket `b = 1 .. B`
    camp_vs = [v for v in non_start_non_portals if env.is_camp[v]]
    for b in range(1, B + 1):
        mdl.add_le(
            [
                *((occ_d[b][v], env.ap_cost[v]) for v in non_start_non_portals if env.ap_cost[v] > 0),
                *((use_b[0][v], -1) for v in non_start_non_portals if use_b[0][v] != c_zero),
                *((unlocked_d[b][t], -env.spawn_ap) for t in range(1, env.num_teams)),
                *(
                    (unlocked_d[a][t], -len_b[a] * env.daily_recovery)
                    for a in range(1, b)
                    for t in range(env.num_teams)
                ),
                *(
                    (unlocked_d[b][t], -(len_b[b] - 1) * env.daily_recovery)
                    for t in range(env.num_teams)
                    if len_b[b] > 1
                ),
                *((occ_d[b][cv], -1) for cv in camp_vs),
            ],
            int(s0.team(0).action_times),
        )

    # Rollover food per bucket `b = 1 .. B`
    rf_vars = [c_zero]
    prev_df_gs: tuple[int, ...] = ()
    for b in range(1, B + 1):
        ints_df = env.df_intervals if len_b[b] == 1 else ub_df_ints
        rf_b, df_gs = mdl.add_step_function(exp_d[b], min_e_day, env.max_exp, ints_df)
        if prev_df_gs and len(prev_df_gs) == len(df_gs):
            for g_prev, g_cur in zip(prev_df_gs, df_gs):
                mdl.add_ge([(g_cur, 1), (g_prev, -1)], 0)
        prev_df_gs = df_gs
        rf_vars.append(rf_b)

    # Challenge food terms at season end `B` (zero auxiliary ints unless both Bagua & Supply exist)
    ch_end_terms: list[tuple[int, int]] = []
    for v in non_start_non_portals:
        if env.ch_00[v] == 0:
            continue
        oc_v = occ_d[B][v]
        ub_v = use_bagua_ch[v]
        us_v = use_b[1][v]
        if ub_v == c_zero and us_v == c_zero:
            ch_end_terms.append((oc_v, -env.ch_00[v]))
        elif ub_v == c_zero:
            ch_end_terms.append((oc_v, -env.ch_00[v]))
            ch_end_terms.append((us_v, env.ch_00[v] - env.ch_01[v]))
        elif us_v == c_zero:
            ch_end_terms.append((oc_v, -env.ch_00[v]))
            ch_end_terms.append((ub_v, env.ch_00[v] - env.ch_10[v]))
        else:
            ct_v = mdl.new_int(0, env.ch_00[v])
            mdl.add_ge(
                [(ct_v, 1), (oc_v, -env.ch_00[v]), (ub_v, env.ch_00[v] - env.ch_10[v]), (us_v, env.ch_00[v] - env.ch_01[v])],
                0,
            )
            mdl.add_ge(
                [
                    (ct_v, 1),
                    (oc_v, -env.ch_11[v]),
                    (ub_v, -(env.ch_01[v] - env.ch_11[v])),
                    (us_v, -(env.ch_10[v] - env.ch_11[v])),
                ],
                -(env.ch_01[v] + env.ch_10[v] - 2 * env.ch_11[v]),
            )
            ch_end_terms.append((ct_v, -1))

    # Disjoint rooted tree OTM return lower bound at season end `B`
    sc_boss_vs = [v for v in non_start_non_portals if env.grants_scroll[v]]
    max_fly_total = min(env.max_scrolls, env.start_scrolls) + len(sc_boss_vs)
    otm_end_terms: list[tuple[int, int]] = []
    if env.rooted_trees:
        ex_vars: list[int] = []
        otm_terms: list[tuple[int, int]] = []
        for t_mems, max_d in env.rooted_trees:
            ex_i = mdl.new_int(0, env.num_teams + max_fly_total)
            ex_vars.append(ex_i)
            otm_i = mdl.new_int(0, len(t_mems))
            mdl.add_ge(
                [(otm_i, 1), *((occ_d[B][v], -1) for v in t_mems), (ex_i, max_d)],
                0,
            )
            otm_terms.append((otm_i, 1))
        mdl.add_le(
            [
                *((ex_i, 1) for ex_i in ex_vars),
                *((unlocked_d[B][t], -1) for t in range(env.num_teams)),
                *((occ_d[B][sv], -1) for sv in sc_boss_vs),
            ],
            env.start_scrolls,
        )
        tot_otm = mdl.new_int(0, N)
        mdl.add_eq([(tot_otm, 1), *((v_o, -c_o) for v_o, c_o in otm_terms)], 0)
        if not env.bagua_possible or env.mv_occ == env.mv_b_occ:
            otm_end_terms.append((tot_otm, -env.mv_occ))
        else:
            otm_food_end = mdl.new_int(0, N * env.mv_occ)
            mdl.add_ge([(otm_food_end, 1), (tot_otm, -env.mv_b_occ)], 0)
            mdl.add_ge(
                [
                    (otm_food_end, 1),
                    (tot_otm, -env.mv_occ),
                    (has_bagua_d[B], N * (env.mv_occ - env.mv_b_occ)),
                ],
                0,
            )
            otm_end_terms.append((otm_food_end, -1))

    du_save = env.mv_unocc - env.mv_b_unocc

    def _entry_cnt(tile_set: set[int]) -> int:
        np_cnt = sum(1 for u in tile_set if not env.is_portal[u])
        p_grps = (
            {
                env.portal_grp_idx[u]
                for u in tile_set
                if env.is_portal[u] and env.start_idx not in env.raw_pairs[env.portal_grp_idx[u]]
            }
            if (env.portal_act_near and env.portal_act_remote)
            else set()
        )
        return np_cnt + len(p_grps)

    n_pre_bg_entries = max(env.bagua_req_cnt, _entry_cnt(pre_bagua_hull)) if env.bagua_possible else 0
    min_pre_bg_moves = max(0, n_pre_bg_entries - max_fly_total)

    req_camp_any = 0
    req_camp_no_bg = 0
    if camp_vs:
        common_camp_doms = set.intersection(*(set(env.doms[cv]) for cv in camp_vs)) - {env.start_idx}
        sup_ok = env.max_buff_cap[1] > 0
        ch_no_bg = sum((env.ch_01[u] if sup_ok else env.ch_00[u]) for u in common_camp_doms if not env.is_portal[u])
        min_cv_no_bg = min((env.ch_01[cv] if sup_ok else env.ch_00[cv]) for cv in camp_vs)
        n_cd_moves = max(0, _entry_cnt(common_camp_doms) + 1 - max_fly_total)
        req_camp_no_bg = ch_no_bg + min_cv_no_bg + n_cd_moves * env.mv_unocc
        req_camp_any = req_camp_no_bg
        if env.bagua_possible:
            union_doms = pre_bagua_hull | common_camp_doms
            ch_bg_case = sum(
                (env.ch_01[u] if sup_ok else env.ch_00[u])
                if u in pre_bagua_hull
                else (env.ch_11[u] if sup_ok else env.ch_10[u])
                for u in union_doms
                if not env.is_portal[u]
            )
            min_cv_bg = min((env.ch_11[cv] if sup_ok else env.ch_10[cv]) for cv in camp_vs)
            extra_cv = 0 if any(cv in union_doms for cv in camp_vs) else 1
            tot_u_moves = max(0, _entry_cnt(union_doms) + extra_cv - max_fly_total)
            post_bg_moves = max(0, tot_u_moves - min_pre_bg_moves)
            req_camp_with_bg = (
                ch_bg_case + min_cv_bg + min_pre_bg_moves * env.mv_unocc + post_bg_moves * env.mv_b_unocc
            )
            req_camp_any = min(req_camp_no_bg, req_camp_with_bg)

    max_bg_ch_save = sum(
        env.ch_00[v] - env.ch_10[v] for v in non_start_non_portals if v not in pre_bagua_hull
    )

    for b in range(1, B + 1):
        rf_prefix_terms: list[tuple[int, int]] = [(rf_vars[a], len_b[a]) for a in range(1, b)]
        n_self_rf = max(0, min(d_end_b[b], D - 1) - d_start_b[b] + 1)
        if n_self_rf > 0 and b < B:
            # Note: at end of bucket `b`, days `d_start_b[b] .. d_end_b[b] - 1` have rolled over
            self_nights = d_end_b[b] - d_start_b[b]
            if self_nights > 0:
                rf_prefix_terms.append((rf_vars[b], self_nights))
        elif b == B and d_end_b[B] > d_start_b[B]:
            self_nights = (D - 1) - d_start_b[B] + 1
            if self_nights > 0:
                rf_prefix_terms.append((rf_vars[B], self_nights))

        if camp_vs and req_camp_any > 0:
            for cv in camp_vs:
                mdl.add_ge([*rf_prefix_terms, (occ_d[b][cv], -req_camp_any)], -int(s0.food))
                if req_camp_no_bg > req_camp_any:
                    mdl.add_ge(
                        [
                            *rf_prefix_terms,
                            (occ_d[b][cv], -req_camp_no_bg),
                            (has_bagua_d[b], req_camp_no_bg - req_camp_any),
                        ],
                        -int(s0.food),
                    )

        unocc_b = mdl.new_int(0, N)
        mdl.add_ge(
            [
                (unocc_b, 1),
                *((occ_d[b][v], -1) for v in non_start_non_portals),
                *((pact_d[b][p_i], -1) for p_i in non_start_portals),
                *((occ_d[b][sv], 1) for sv in sc_boss_vs),
            ],
            -env.start_scrolls,
        )
        if env.bagua_possible and du_save > 0:
            disc_u_b = mdl.new_int(0, N)
            mdl.add_le([(disc_u_b, 1), (unocc_b, -1)], 0)
            mdl.add_le([(disc_u_b, 1), (has_bagua_d[b], -N)], 0)
            mdl.add_ge(
                [(unocc_b, 1), (disc_u_b, -1), (has_bagua_d[b], -min_pre_bg_moves)],
                0,
            )
        else:
            disc_u_b = c_zero

        camp_terms_b: list[tuple[int, int]] = []
        for cv in camp_vs:
            for a in range(1, b + 1):
                cf_a = max(env.camp_food_by_day[tau] for tau in range(d_start_b[a], d_end_b[a] + 1))
                if cf_a != 0:
                    camp_terms_b.append((occ_d[a][cv], cf_a))
                    camp_terms_b.append((occ_d[a - 1][cv], -cf_a))

        if b < B:
            mdl.add_ge(
                [
                    *rf_prefix_terms,
                    *camp_terms_b,
                    *(
                        (occ_d[b][v], -(env.ch_01[v] if v in pre_bagua_hull else env.ch_11[v]))
                        for v in non_start_non_portals
                        if env.ch_00[v] > 0
                    ),
                    (unocc_b, -env.mv_unocc),
                    (disc_u_b, du_save),
                ],
                -int(s0.food),
            )
            if not env.bagua_possible and env.max_buff_cap[1] == 0:
                mdl.add_ge(
                    [
                        *rf_prefix_terms,
                        *camp_terms_b,
                        *((occ_d[b][v], -env.ch_00[v]) for v in non_start_non_portals if env.ch_00[v] > 0),
                        (unocc_b, -env.mv_unocc),
                    ],
                    -int(s0.food),
                )
            elif env.max_buff_cap[1] == 0:
                mdl.add_ge(
                    [
                        *rf_prefix_terms,
                        *camp_terms_b,
                        *(
                            (occ_d[b][v], -(env.ch_00[v] if v in pre_bagua_hull else env.ch_10[v]))
                            for v in non_start_non_portals
                            if env.ch_00[v] > 0
                        ),
                        (unocc_b, -env.mv_unocc),
                        (disc_u_b, du_save),
                    ],
                    -int(s0.food),
                )
                if max_bg_ch_save > 0:
                    mdl.add_ge(
                        [
                            *rf_prefix_terms,
                            *camp_terms_b,
                            *((occ_d[b][v], -env.ch_00[v]) for v in non_start_non_portals if env.ch_00[v] > 0),
                            (has_bagua_d[b], max_bg_ch_save),
                            (unocc_b, -env.mv_unocc),
                            (disc_u_b, du_save),
                        ],
                        -int(s0.food),
                    )
        else:
            mdl.add_ge(
                [
                    *rf_prefix_terms,
                    *camp_terms_b,
                    *ch_end_terms,
                    (unocc_b, -env.mv_unocc),
                    (disc_u_b, du_save),
                    *otm_end_terms,
                ],
                -int(s0.food),
            )

    # Patrol & Merchant Conquest Points (`has_merchants`)
    if env.has_merchants:
        by_pts: dict[int, list[int]] = {}
        for v in sorted(env.reach_all):
            if env.patrol_pts[v] > 0:
                by_pts.setdefault(env.patrol_pts[v], []).append(v)
        p_tiers = [(pts, tuple(vs)) for pts, vs in sorted(by_pts.items(), reverse=True)]
        merch_vs = [v for v in non_start_non_portals if env.is_merchant[v]]

        pat_gains: list[int] = [c_zero]
        prev_pg_gs: tuple[int, ...] = ()
        for b in range(1, B + 1):
            p_b = mdl.new_bool()
            mdl.add_ge([*((occ_d[b][v], 1) for v in env.reach_all), (p_b, -env.patrol_min_occ)], 0)
            ints_pg = env.pg_intervals if len_b[b] == 1 else ub_pg_ints
            k_pat, pg_gs = mdl.add_step_function(exp_d[b], min_e_day, env.max_exp, ints_pg)
            if prev_pg_gs and len(prev_pg_gs) == len(pg_gs):
                for g_prev, g_cur in zip(prev_pg_gs, pg_gs):
                    mdl.add_ge([(g_cur, 1), (g_prev, -1)], 0)
            prev_pg_gs = pg_gs
            t_takes: list[tuple[int, int]] = []
            for pts_val, vs_tier in p_tiers:
                tk_v = mdl.new_int(0, len(vs_tier))
                mdl.add_le([(tk_v, 1), *((occ_d[b][v], -1) for v in vs_tier)], 0)
                t_takes.append((tk_v, pts_val))
            mdl.add_le([*((tk_v, 1) for tk_v, _ in t_takes), (k_pat, -1)], 0)
            mdl.add_le([*((tk_v, 1) for tk_v, _ in t_takes), (p_b, -env.max_k_pat)], 0)
            base_p = mdl.new_int(0, env.max_patrol_single)
            mdl.add_eq([(base_p, 1), *((tk_v, -pts_val) for tk_v, pts_val in t_takes)], 0)
            if not env.konoha_possible:
                pat_gains.append(base_p)
            else:
                max_b = (env.max_patrol_single * env.konoha_pct) // 100 + 1
                raw_b = mdl.new_int(0, max_b)
                mdl.add_le([(raw_b, 100), (base_p, -env.konoha_pct)], 0)
                mdl.add_ge([(raw_b, 100), (base_p, -env.konoha_pct)], -99)
                eff_b = mdl.new_int(0, max_b)
                mdl.add_le([(eff_b, 1), (raw_b, -1)], 0)
                mdl.add_le([(eff_b, 1), (has_konoha_d[b], -max_b)], 0)
                mdl.add_ge([(eff_b, 1), (raw_b, -1), (has_konoha_d[b], -max_b)], -max_b)
                tot_p = mdl.new_int(0, env.max_patrol_single)
                mdl.add_eq([(tot_p, 1), (base_p, -1), (eff_b, -1)], 0)
                pat_gains.append(tot_p)

            mdl.add_ge(
                [
                    *((pat_gains[a], len_b[a]) for a in range(1, b + 1)),
                    *((occ_d[b][mv], -env.merchant_price) for mv in merch_vs),
                ],
                -int(s0.conquest_points),
            )

    pure_exp_var = mdl.new_int(0, env.max_exp)
    mdl.add_eq([(pure_exp_var, 1), (exp_d[B], -1)], -env.purchase_exp)

    if global_ub_cap is not None:
        mdl.add_le([(pure_exp_var, 1)], int(global_ub_cap))

    big_m_exp = env.max_exp
    for cut_occ_mask, z_cap in benders_cuts:
        hamming_terms: list[tuple[int, int]] = []
        ones_cnt = 0
        for v in env.reach_all:
            if v == env.start_idx:
                continue
            if (cut_occ_mask >> v) & 1:
                hamming_terms.append((occ_d[B][v], -big_m_exp))
                ones_cnt += 1
            else:
                hamming_terms.append((occ_d[B][v], big_m_exp))
        mdl.add_le(
            [(pure_exp_var, 1), *((var, -coef) for var, coef in hamming_terms)],
            int(z_cap) + ones_cnt * big_m_exp,
        )

    sol = mdl.solve(
        [(pure_exp_var, 1)],
        max_seconds=max_seconds,
        cp_workers=cp_workers,
        require_optimal=True,
    )
    assert sol is not None
    ub_val = int(sol[pure_exp_var])
    opt_occ = sum((1 << v) for v in range(N) if sol[occ_d[B][v]] == 1)
    opt_wm = sum((1 << v) for v in range(N) if sol[use_b[2][v]] == 1)
    opt_sup = sum((1 << v) for v in range(N) if sol[use_b[1][v]] == 1)
    return ub_val, opt_occ, opt_wm, opt_sup


@dataclass(frozen=True)
class _SimState:
    day: int
    occ_mask: int
    pact_mask: int
    traded_mask: int
    trained_mask: int
    food: int
    exp: int
    purchased_exp: int
    cpts: int
    scrolls: int
    patrol_avail: bool
    weekly_pool: tuple[int, ...]
    sel_team: int
    # Each team: `(pos_idx, ap, trial_cnt, buffs_tuple_of_(kind_idx, rem))`
    teams: tuple[tuple[int, int, int, tuple[tuple[int, int], ...]], ...]
    bagua_day: int  # 0 if never completed
    lines: tuple[str, ...]
    plan_pen: int = 0
    spawn_comps_mask: int = 0

    @property
    def pure_exp(self) -> int:
        return self.exp - self.purchased_exp


def _consume_fifo(buffs: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    if not buffs:
        return ()
    seen_k = 0
    out: list[tuple[int, int]] = []
    for bk, rem in buffs:
        bit = 1 << bk
        if rem > 0 and not (seen_k & bit):
            seen_k |= bit
            if rem > 1:
                out.append((bk, rem - 1))
        elif rem > 0:
            out.append((bk, rem))
    return tuple(out)


def _held_kinds_mask(buffs: tuple[tuple[int, int], ...]) -> int:
    m = 0
    for bk, rem in buffs:
        if rem > 0:
            m |= 1 << bk
    return m


def _make_sim_helpers(env: _OracleEnv):
    adj_mask = env.adj_mask
    num_tiles = env.num_tiles
    reus_mask = env.reusable_mask
    bagua_masks = env.bagua_badge_masks
    bagua_req = env.bagua_req_cnt
    konoha_masks = env.konoha_badge_masks
    konoha_req = env.konoha_req_cnt

    def _has_bagua(occ_m: int) -> bool:
        if not env.bagua_possible:
            return False
        cnt = 0
        for bm in bagua_masks:
            if occ_m & bm:
                cnt += 1
        return cnt >= bagua_req

    def _has_konoha(occ_m: int) -> bool:
        if not env.konoha_possible:
            return False
        cnt = 0
        for km in konoha_masks:
            if occ_m & km:
                cnt += 1
        return cnt >= konoha_req

    def _df_for_exp(e_val: int) -> int:
        for lo, hi, val in env.df_intervals:
            if lo <= e_val <= hi:
                return val
        return env.df_intervals[-1][2]

    def _pg_for_exp(e_val: int) -> int:
        for lo, hi, val in env.pg_intervals:
            if lo <= e_val <= hi:
                return val
        return env.pg_intervals[-1][2]

    pts_desc_tiles = tuple(
        sorted((v for v in env.reach_all if env.patrol_pts[v] > 0), key=lambda v: -env.patrol_pts[v])
    )

    def _patrol_gain(occ_m: int, e_val: int) -> int:
        if occ_m.bit_count() < env.patrol_min_occ:
            return -1
        kp = _pg_for_exp(e_val)
        base_p = 0
        taken = 0
        for v in pts_desc_tiles:
            if (occ_m >> v) & 1:
                base_p += env.patrol_pts[v]
                taken += 1
                if taken >= kp:
                    break
        if _has_konoha(occ_m):
            base_p += (base_p * env.konoha_pct) // 100
        return base_p

    @lru_cache(maxsize=32768)
    def _walk_offers(src: int, occ_m: int, hb: bool) -> tuple[tuple[int, int, bool], ...]:
        """Return `(dest_idx, food_cost, is_ce)` for all legal `MOVE` destinations."""
        mv_u = env.mv_b_unocc if hb else env.mv_unocc
        mv_o = env.mv_b_occ if hb else env.mv_occ
        src_in_occ = bool((occ_m >> src) & 1)
        offers: dict[int, tuple[int, bool]] = {}

        if src_in_occ:
            # 1-step Continuous Expansion to adjacent unoccupied
            nb_unocc = adj_mask[src] & ~occ_m
            tmp = nb_unocc
            while tmp:
                lsb = tmp & -tmp
                v = lsb.bit_length() - 1
                offers[v] = (mv_u, True)
                tmp ^= lsb

            visited = 1 << src
            frontier = 1 << src
            dist_step = 0
            while frontier:
                dist_step += 1
                nxt_f = 0
                cur = frontier
                while cur:
                    lsb = cur & -cur
                    u = lsb.bit_length() - 1
                    nxt_f |= adj_mask[u]
                    cur ^= lsb
                # Frontier unoccupied from `dist_step - 1`? Wait: `u` at `dist_step - 1`
                nxt_owned = nxt_f & occ_m & ~visited
                visited |= nxt_owned
                # Any reusable in `nxt_owned` is at `dist_step` owned steps
                reus_hit = nxt_owned & reus_mask
                while reus_hit:
                    lsb = reus_hit & -reus_hit
                    w = lsb.bit_length() - 1
                    offers[w] = (dist_step * mv_o, False)
                    reus_hit ^= lsb
                # Unoccupied neighbors of `nxt_owned` take `dist_step` owned steps + 1 unocc step
                cur_o = nxt_owned
                unocc_adj = 0
                while cur_o:
                    lsb = cur_o & -cur_o
                    w = lsb.bit_length() - 1
                    unocc_adj |= adj_mask[w] & ~occ_m
                    cur_o ^= lsb
                while unocc_adj:
                    lsb = unocc_adj & -unocc_adj
                    v = lsb.bit_length() - 1
                    if v not in offers:
                        offers[v] = (mv_u + dist_step * mv_o, False)
                    unocc_adj ^= lsb
                frontier = nxt_owned
        else:
            first_owned = adj_mask[src] & occ_m
            if not first_owned:
                return ()
            visited = first_owned
            frontier = first_owned
            dist_step = 1
            while frontier:
                reus_hit = frontier & reus_mask
                while reus_hit:
                    lsb = reus_hit & -reus_hit
                    w = lsb.bit_length() - 1
                    if w not in offers:
                        offers[w] = (dist_step * mv_o, False)
                    reus_hit ^= lsb
                cur_o = frontier
                unocc_adj = 0
                while cur_o:
                    lsb = cur_o & -cur_o
                    w = lsb.bit_length() - 1
                    unocc_adj |= adj_mask[w] & ~occ_m
                    cur_o ^= lsb
                while unocc_adj:
                    lsb = unocc_adj & -unocc_adj
                    v = lsb.bit_length() - 1
                    if v != src and v not in offers:
                        offers[v] = (mv_u + dist_step * mv_o, False)
                    unocc_adj ^= lsb
                nxt_f = 0
                cur = frontier
                while cur:
                    lsb = cur & -cur
                    u = lsb.bit_length() - 1
                    nxt_f |= adj_mask[u]
                    cur ^= lsb
                nxt_owned = nxt_f & occ_m & ~visited
                visited |= nxt_owned
                frontier = nxt_owned
                dist_step += 1

        return tuple((v, fc, ce) for v, (fc, ce) in sorted(offers.items()) if v < num_tiles)

    @lru_cache(maxsize=16384)
    def _fly_targets(src: int, occ_m: int) -> tuple[int, ...]:
        if not ((occ_m >> src) & 1):
            return ()
        visited = 1 << src
        frontier = 1 << src
        while frontier:
            nxt_f = 0
            cur = frontier
            while cur:
                lsb = cur & -cur
                u = lsb.bit_length() - 1
                nxt_f |= adj_mask[u]
                cur ^= lsb
            nxt_owned = nxt_f & occ_m & ~visited
            visited |= nxt_owned
            frontier = nxt_owned

        adj_all = 0
        cur_v = visited
        while cur_v:
            lsb = cur_v & -cur_v
            u = lsb.bit_length() - 1
            adj_all |= adj_mask[u]
            cur_v ^= lsb
        targets_m = ((adj_all & ~occ_m) | (visited & reus_mask)) & ~(1 << src)
        out: list[int] = []
        while targets_m:
            lsb = targets_m & -targets_m
            v = lsb.bit_length() - 1
            if v < num_tiles:
                out.append(v)
            targets_m ^= lsb
        return tuple(out)

    def _unlock_teams(
        teams: tuple[tuple[int, int, int, tuple[tuple[int, int], ...]], ...],
        exp_val: int,
        anchor_pos: int,
    ) -> tuple[tuple[int, int, int, tuple[tuple[int, int], ...]], ...]:
        if len(teams) >= env.num_teams:
            return teams
        t_list = list(teams)
        while len(t_list) < env.num_teams and exp_val >= env.team_req_exp[len(t_list)]:
            t_list.append((anchor_pos, env.spawn_ap, 0, ()))
        return tuple(t_list)

    def _initial_sim_state() -> _SimState:
        s0 = env.eng.initial_state()
        occ0 = 1 << env.start_idx
        b_day = 1 if _has_bagua(occ0) else 0
        t0 = ((env.start_idx, int(s0.team(0).action_times), 0, ()),)
        t0 = _unlock_teams(t0, int(s0.exp), env.start_idx)
        scm0 = 1 << env.comp_id[env.start_idx]
        return _SimState(
            day=1,
            occ_mask=occ0,
            pact_mask=0,
            traded_mask=0,
            trained_mask=0,
            food=int(s0.food),
            exp=int(s0.exp),
            purchased_exp=0,
            cpts=int(s0.conquest_points),
            scrolls=int(s0.teleport_scrolls),
            patrol_avail=bool(s0.daily_patrol_flags > 0),
            weekly_pool=env.fresh_weekly_pool,
            sel_team=0,
            teams=t0,
            bagua_day=b_day,
            lines=("Day1",),
            plan_pen=0,
            spawn_comps_mask=scm0,
        )

    def _apply_buy(st: _SimState, team_id: int, amount: int) -> _SimState:
        if amount <= 0:
            return st
        lns = list(st.lines)
        if st.sel_team != team_id:
            lns.append(f"SELECT_TEAM T{team_id}")
        lns.append(f"BUY_LEVEL T{team_id} {amount}")
        ne = st.exp + amount
        anc = st.teams[team_id][0]
        nt = _unlock_teams(st.teams, ne, anc)
        scm = st.spawn_comps_mask | ((1 << env.comp_id[anc]) if len(nt) > len(st.teams) else 0)
        return _SimState(
            day=st.day,
            occ_mask=st.occ_mask,
            pact_mask=st.pact_mask,
            traded_mask=st.traded_mask,
            trained_mask=st.trained_mask,
            food=st.food,
            exp=ne,
            purchased_exp=st.purchased_exp + amount,
            cpts=st.cpts,
            scrolls=st.scrolls,
            patrol_avail=st.patrol_avail,
            weekly_pool=st.weekly_pool,
            sel_team=team_id,
            teams=nt,
            bagua_day=st.bagua_day,
            lines=tuple(lns),
            plan_pen=st.plan_pen,
            spawn_comps_mask=scm,
        )

    def _apply_claim(st: _SimState, team_id: int, amount: int) -> _SimState | None:
        if amount not in st.weekly_pool:
            return None
        idx_p = st.weekly_pool.index(amount)
        rem_p = st.weekly_pool[:idx_p] + st.weekly_pool[idx_p + 1 :]
        lns = list(st.lines)
        if st.sel_team != team_id:
            lns.append(f"SELECT_TEAM T{team_id}")
        lns.append(f"CLAIM_WEEKLY {amount}")
        ne = st.exp + amount
        anc = st.teams[team_id][0]
        nt = _unlock_teams(st.teams, ne, anc)
        scm = st.spawn_comps_mask | ((1 << env.comp_id[anc]) if len(nt) > len(st.teams) else 0)
        return _SimState(
            day=st.day,
            occ_mask=st.occ_mask,
            pact_mask=st.pact_mask,
            traded_mask=st.traded_mask,
            trained_mask=st.trained_mask,
            food=st.food,
            exp=ne,
            purchased_exp=st.purchased_exp,
            cpts=st.cpts,
            scrolls=st.scrolls,
            patrol_avail=st.patrol_avail,
            weekly_pool=rem_p,
            sel_team=team_id,
            teams=nt,
            bagua_day=st.bagua_day,
            lines=tuple(lns),
            plan_pen=st.plan_pen,
            spawn_comps_mask=scm,
        )

    def _apply_patrol(st: _SimState) -> _SimState:
        if not st.patrol_avail:
            return st
        pg = _patrol_gain(st.occ_mask, st.exp)
        if pg < 0:
            return st
        return _SimState(
            day=st.day,
            occ_mask=st.occ_mask,
            pact_mask=st.pact_mask,
            traded_mask=st.traded_mask,
            trained_mask=st.trained_mask,
            food=st.food,
            exp=st.exp,
            purchased_exp=st.purchased_exp,
            cpts=st.cpts + pg,
            scrolls=st.scrolls,
            patrol_avail=False,
            weekly_pool=st.weekly_pool,
            sel_team=st.sel_team,
            teams=st.teams,
            bagua_day=st.bagua_day,
            lines=(*st.lines, "PATROL"),
            plan_pen=st.plan_pen,
            spawn_comps_mask=st.spawn_comps_mask,
        )

    def _apply_end_day(st: _SimState) -> _SimState:
        cur = _apply_patrol(st) if st.patrol_avail else st
        if cur.day < env.season_days:
            rf = _df_for_exp(cur.exp)
            nt = tuple(
                (p_i, min(ap_i + env.daily_recovery, env.max_ap), tr_i, bf_i)
                for p_i, ap_i, tr_i, bf_i in cur.teams
            )
            nxt_d = cur.day + 1
            wp = (
                env.fresh_weekly_pool
                if env.cycle_of_day[nxt_d] != env.cycle_of_day[cur.day]
                else cur.weekly_pool
            )
            return _SimState(
                day=nxt_d,
                occ_mask=cur.occ_mask,
                pact_mask=cur.pact_mask,
                traded_mask=cur.traded_mask,
                trained_mask=cur.trained_mask,
                food=cur.food + rf,
                exp=cur.exp,
                purchased_exp=cur.purchased_exp,
                cpts=cur.cpts,
                scrolls=cur.scrolls,
                patrol_avail=True,
                weekly_pool=wp,
                sel_team=cur.sel_team,
                teams=nt,
                bagua_day=cur.bagua_day,
                lines=(*cur.lines, "END_DAY", f"Day{nxt_d}"),
                plan_pen=cur.plan_pen,
                spawn_comps_mask=cur.spawn_comps_mask,
            )
        return _SimState(
            day=env.season_days + 1,
            occ_mask=cur.occ_mask,
            pact_mask=cur.pact_mask,
            traded_mask=cur.traded_mask,
            trained_mask=cur.trained_mask,
            food=cur.food,
            exp=cur.exp,
            purchased_exp=cur.purchased_exp,
            cpts=cur.cpts,
            scrolls=cur.scrolls,
            patrol_avail=cur.patrol_avail,
            weekly_pool=cur.weekly_pool,
            sel_team=cur.sel_team,
            teams=cur.teams,
            bagua_day=cur.bagua_day,
            lines=(*cur.lines, "END_DAY"),
            plan_pen=cur.plan_pen,
            spawn_comps_mask=cur.spawn_comps_mask,
        )

    def _apply_move_and_eff(
        st: _SimState,
        t_idx: int,
        move_mode: int,  # 0=stay, 1=walk, 2=fly
        dest_idx: int,
        move_cost: int,
        is_ce: bool,
        eff_mode: int,  # 0=none, 1=resolve, 2=hop
    ) -> _SimState | None:
        pos_u, ap_t, tr_t, bf_t = st.teams[t_idx]
        cur_st = st
        if eff_mode == 1 and env.is_merchant[dest_idx] and cur_st.cpts < env.merchant_price and cur_st.patrol_avail:
            while len(cur_st.teams) >= env.num_teams and cur_st.weekly_pool:
                cl_m = _apply_claim(cur_st, t_idx, cur_st.weekly_pool[-1])
                if cl_m is None:
                    break
                cur_st = cl_m
            cur_st = _apply_patrol(cur_st)

        if cur_st.food < move_cost:
            return None
        if move_mode == 2 and cur_st.scrolls < 1:
            return None

        lns = list(cur_st.lines)
        if cur_st.sel_team != t_idx:
            lns.append(f"SELECT_TEAM T{t_idx}")

        if move_mode == 1:
            fam_s = (
                MovementFamily.CONTINUOUS_EXPANSION.value
                if is_ce
                else MovementFamily.OWN_TERRITORY_MOVE.value
            )
            lns.append(f"MOVE T{t_idx} {env.walkable_tids[dest_idx]} {fam_s}")
        elif move_mode == 2:
            lns.append(
                f"SCROLL_TELEPORT T{t_idx} {env.walkable_tids[dest_idx]} {MovementFamily.FLYING_RAIJIN.value}"
            )

        food_now = cur_st.food - move_cost
        sc_now = cur_st.scrolls - (1 if move_mode == 2 else 0)
        occ_now = cur_st.occ_mask
        pact_now = cur_st.pact_mask
        trad_now = cur_st.traded_mask
        trn_now = cur_st.trained_mask
        exp_now = cur_st.exp
        cpts_now = cur_st.cpts
        b_day = cur_st.bagua_day
        final_pos = dest_idx

        if eff_mode == 2:
            if not env.is_portal[dest_idx]:
                return None
            p_i = env.portal_grp_idx[dest_idx]
            w_p = env.portal_partner_idx[dest_idx]
            lns.append(
                f"TELEPORT T{t_idx} {env.walkable_tids[w_p]} {MovementFamily.FIXED_TELEPORT.value}"
            )
            pact_now |= 1 << p_i
            if env.portal_act_near:
                occ_now |= 1 << dest_idx
            if env.portal_act_remote:
                occ_now |= 1 << w_p
            if env.portal_burns_buff:
                bf_t = _consume_fifo(bf_t)
            final_pos = w_p
        elif eff_mode == 1:
            tt = env.t_type[dest_idx]
            held_m = _held_kinds_mask(bf_t)
            has_sw = bool(held_m & 1)
            has_su = bool(held_m & 2)
            has_wm = bool(held_m & 4)
            hb_before = _has_bagua(occ_now)

            if tt == TRAINING_TILE_TYPE:
                if (trn_now >> dest_idx) & 1:
                    return None
                lns.append(f"TRAIN T{t_idx} {env.walkable_tids[dest_idx]}")
                gain_e = env.res_base_exp[dest_idx] + (env.res_wm_bonus[dest_idx] if has_wm else 0)
                exp_now += gain_e
                bf_t = _consume_fifo(bf_t)
                trn_now |= 1 << dest_idx
                occ_now |= 1 << dest_idx
            elif tt == 302:
                if ((occ_now >> dest_idx) & 1) or cpts_now < env.merchant_price:
                    return None
                req_a = env.ap_cost[dest_idx]
                if req_a > 0:
                    if env.swift_zero_ok:
                        if ap_t == 0 and not has_sw:
                            return None
                    elif ap_t < req_a:
                        return None
                ap_t -= 0 if has_sw else req_a
                cpts_now -= env.merchant_price
                lns.append(f"TRADE T{t_idx} {env.walkable_tids[dest_idx]}")
                exp_now += env.res_base_exp[dest_idx] + (env.res_wm_bonus[dest_idx] if has_wm else 0)
                bf_t = _consume_fifo(bf_t)
                trad_now |= 1 << dest_idx
                occ_now |= 1 << dest_idx
            else:
                if ((occ_now >> dest_idx) & 1) or env.is_portal[dest_idx]:
                    return None
                if env.is_trial[dest_idx] and tr_t >= env.max_trials:
                    return None
                req_a = env.ap_cost[dest_idx]
                if req_a > 0:
                    if env.swift_zero_ok:
                        if ap_t == 0 and not has_sw:
                            return None
                    elif ap_t < req_a:
                        return None
                ch_f = (
                    env.ch_11[dest_idx]
                    if (hb_before and has_su)
                    else env.ch_10[dest_idx]
                    if hb_before
                    else env.ch_01[dest_idx]
                    if has_su
                    else env.ch_00[dest_idx]
                )
                if food_now < ch_f:
                    return None
                food_now -= ch_f
                ap_t -= 0 if has_sw else req_a
                if env.is_camp[dest_idx]:
                    food_now += env.camp_food_by_day[cur_st.day]
                    ap_t = min(ap_t + 1, env.max_ap)
                if env.grants_scroll[dest_idx]:
                    sc_now = min(sc_now + 1, env.max_scrolls)
                if env.is_trial[dest_idx]:
                    tr_t += 1
                lns.append(f"OCCUPY T{t_idx} {env.walkable_tids[dest_idx]}")
                exp_now += env.res_base_exp[dest_idx] + (env.res_wm_bonus[dest_idx] if has_wm else 0)
                wt_k = env.wt_grant_kind[dest_idx]
                if env.grant_after_consume:
                    bf_t = _consume_fifo(bf_t)
                    if wt_k >= 0:
                        bf_t = (*bf_t, (wt_k, env.wt_grant_cnt[dest_idx]))
                else:
                    if wt_k >= 0:
                        bf_t = (*bf_t, (wt_k, env.wt_grant_cnt[dest_idx]))
                    bf_t = _consume_fifo(bf_t)
                occ_now |= 1 << dest_idx
                if b_day == 0 and _has_bagua(occ_now):
                    b_day = cur_st.day

        t_mut = list(cur_st.teams)
        t_mut[t_idx] = (final_pos, ap_t, tr_t, bf_t)
        nt = _unlock_teams(tuple(t_mut), exp_now, final_pos)
        scm = cur_st.spawn_comps_mask | ((1 << env.comp_id[final_pos]) if len(nt) > len(cur_st.teams) else 0)
        return _SimState(
            day=cur_st.day,
            occ_mask=occ_now,
            pact_mask=pact_now,
            traded_mask=trad_now,
            trained_mask=trn_now,
            food=food_now,
            exp=exp_now,
            purchased_exp=cur_st.purchased_exp,
            cpts=cpts_now,
            scrolls=sc_now,
            patrol_avail=cur_st.patrol_avail,
            weekly_pool=cur_st.weekly_pool,
            sel_team=t_idx,
            teams=nt,
            bagua_day=b_day,
            lines=tuple(lns),
            plan_pen=cur_st.plan_pen,
            spawn_comps_mask=scm,
        )

    return (
        _initial_sim_state,
        _apply_buy,
        _apply_claim,
        _apply_patrol,
        _apply_end_day,
        _apply_move_and_eff,
        _walk_offers,
        _fly_targets,
        _has_bagua,
        _has_konoha,
        _df_for_exp,
    )


def _run_guided_beam_search(
    env: _OracleEnv,
    helpers: tuple,
    *,
    opt_occ: int,
    opt_wm: int,
    opt_sup: int,
    target_ub: int,
    require_bagua: bool | None,
    max_bagua_day: int | None,
    min_bagua_day: int | None,
    beam_width: int,
    deadline: float,
    prioritize_food: bool = False,
    mode: int = 0,
) -> _SimState | None:
    (
        init_fn,
        buy_fn,
        claim_fn,
        _,
        end_day_fn,
        move_eff_fn,
        walk_fn,
        fly_fn,
        has_bagua_fn,
        has_konoha_fn,
        df_for_exp_fn,
    ) = helpers

    cycle_end_days = {d_hi for _, d_hi in env.cycle_windows}
    konoha_union = 0
    for km in env.konoha_badge_masks:
        konoha_union |= km
    bagua_union = 0
    for bm in env.bagua_badge_masks:
        bagua_union |= bm
    wt_wm = tuple((v, env.wt_grant_cnt[v]) for v in env.reach_all if env.wt_grant_kind[v] == 2)
    wt_sup = tuple((v, env.wt_grant_cnt[v]) for v in env.reach_all if env.wt_grant_kind[v] == 1)
    wt_sw = tuple((v, env.wt_grant_cnt[v]) for v in env.reach_all if env.wt_grant_kind[v] == 0)
    wt_sup_mask = sum(1 << v for v, _ in wt_sup)
    sc_boss_list = tuple(v for v in env.reach_all if env.grants_scroll[v])
    sc_boss_mask = sum(1 << v for v in sc_boss_list)
    free_exp_tiles = tuple(
        (v, env.res_base_exp[v])
        for v in env.reach_all
        if v != env.start_idx and not env.is_portal[v] and env.ch_00[v] == 0 and not env.is_merchant[v] and env.res_base_exp[v] > 0
    )
    opt_camps = tuple(v for v in env.reach_all if env.is_camp[v] and ((opt_occ >> v) & 1))
    # Pre-sort target tiles by unweighted hop distance (hex + portals) from every tile `u`
    n_all = env.num_tiles
    p_dist: list[list[int]] = [[n_all + 10] * n_all for _ in range(n_all)]
    for src_u in range(n_all):
        d_row = p_dist[src_u]
        d_row[src_u] = 0
        bfs_q = [src_u]
        q_head = 0
        while q_head < len(bfs_q):
            cur_u = bfs_q[q_head]
            q_head += 1
            nxt_d = d_row[cur_u] + 1
            for w_nb in env.adj[cur_u]:
                if d_row[w_nb] > nxt_d:
                    d_row[w_nb] = nxt_d
                    bfs_q.append(w_nb)
            p_nb = env.portal_partner_idx[cur_u]
            if p_nb >= 0 and d_row[p_nb] > nxt_d:
                d_row[p_nb] = nxt_d
                bfs_q.append(p_nb)
    sorted_targets_from: tuple[tuple[tuple[int, int], ...], ...] = tuple(
        tuple(
            sorted(
                (p_dist[u_src][v_t], v_t)
                for v_t in range(n_all)
                if ((opt_occ >> v_t) & 1) and p_dist[u_src][v_t] <= n_all
            )
        )
        for u_src in range(n_all)
    )
    comp_opt_mask = tuple(
        sum((1 << v) for v in env.comp_members[c] if (opt_occ >> v) & 1)
        for c in range(env.num_comps)
    )
    non_portal_opt_occ = opt_occ & ~env.portal_mask
    comp_non_portal_opt = tuple(
        sum((1 << v) for v in env.comp_members[c] if (non_portal_opt_occ >> v) & 1)
        for c in range(env.num_comps)
    )
    opt_has_bagua = False
    if env.bagua_possible and require_bagua is not False:
        b_hit = sum(1 for bm in env.bagua_badge_masks if opt_occ & bm)
        opt_has_bagua = b_hit >= env.bagua_req_cnt
    mv_min_step = env.mv_b_unocc if opt_has_bagua else env.mv_unocc
    opt_non_portal_base = tuple(
        (
            v,
            env.res_base_exp[v],
            (env.ch_10[v] if opt_has_bagua else env.ch_00[v]) + mv_min_step,
        )
        for v in env.reach_all
        if v != env.start_idx and not env.is_portal[v] and ((opt_occ >> v) & 1)
    )
    sup_by_comp_desc = tuple(
        tuple(
            sorted(
                (
                    (env.ch_00[v] - env.ch_01[v], v)
                    for v in env.comp_members[c]
                    if v != env.start_idx
                    and not env.is_portal[v]
                    and ((opt_occ >> v) & 1)
                    and env.ch_00[v] > env.ch_01[v]
                ),
                reverse=True,
            )
        )
        for c in range(env.num_comps)
    )
    wm_by_comp_desc = tuple(
        tuple(
            sorted(
                (
                    (env.res_wm_bonus[v], v)
                    for v in env.comp_members[c]
                    if v != env.start_idx
                    and not env.is_portal[v]
                    and ((opt_occ >> v) & 1)
                    and env.res_wm_bonus[v] > 0
                ),
                reverse=True,
            )
        )
        for c in range(env.num_comps)
    )

    def _eff_sup_pot(st: _SimState) -> int:
        # Component-aware upper bound on remaining Supply savings (accounting for portal burn)
        by_c = [0] * env.num_comps
        for p_t, _, _, bf_t in st.teams:
            c_t = env.comp_id[p_t]
            for bk, rem in bf_t:
                if bk == 1:
                    by_c[c_t] += rem
        for v_w, cnt in wt_sup:
            if not ((st.occ_mask >> v_w) & 1):
                by_c[env.comp_id[v_w]] += cnt
        if not any(by_c):
            return 0
        used_v = 0
        tot_sv = 0
        spill = 0
        for c_i in range(env.num_comps):
            rem_c = by_c[c_i]
            if rem_c == 0:
                continue
            for sv, v_u in sup_by_comp_desc[c_i]:
                if not ((st.occ_mask >> v_u) & 1) and not ((used_v >> v_u) & 1):
                    tot_sv += sv
                    used_v |= 1 << v_u
                    rem_c -= 1
                    if rem_c == 0:
                        break
            if rem_c > 0:
                spill += max(0, rem_c - (1 if env.portal_burns_buff else 0))
        if spill > 0:
            for sv, v_u in sup_tiles_desc:
                if ((opt_occ >> v_u) & 1) and not ((st.occ_mask >> v_u) & 1) and not ((used_v >> v_u) & 1):
                    tot_sv += sv
                    used_v |= 1 << v_u
                    spill -= 1
                    if spill == 0:
                        break
        return tot_sv

    def _eff_wm_pot(st: _SimState) -> int:
        by_c = [0] * env.num_comps
        for p_t, _, _, bf_t in st.teams:
            c_t = env.comp_id[p_t]
            for bk, rem in bf_t:
                if bk == 2:
                    by_c[c_t] += rem
        for v_w, cnt in wt_wm:
            if not ((st.occ_mask >> v_w) & 1):
                by_c[env.comp_id[v_w]] += cnt
        if not any(by_c):
            return 0
        used_v = 0
        tot_w = 0
        spill = 0
        for c_i in range(env.num_comps):
            rem_c = by_c[c_i]
            if rem_c == 0:
                continue
            for wb, v_u in wm_by_comp_desc[c_i]:
                if not ((st.occ_mask >> v_u) & 1) and not ((used_v >> v_u) & 1):
                    tot_w += wb
                    used_v |= 1 << v_u
                    rem_c -= 1
                    if rem_c == 0:
                        break
            if rem_c > 0:
                spill += max(0, rem_c - (1 if env.portal_burns_buff else 0))
        if spill > 0:
            for wb, v_u in wm_tiles_desc:
                if ((opt_occ >> v_u) & 1) and not ((st.occ_mask >> v_u) & 1) and not ((used_v >> v_u) & 1):
                    tot_w += wb
                    used_v |= 1 << v_u
                    spill -= 1
                    if spill == 0:
                        break
        return tot_w

    def _u_exp(st: _SimState) -> int:
        rem_b = sum(be for v_b, be, _ in opt_non_portal_base if not ((st.occ_mask >> v_b) & 1))
        return st.pure_exp + rem_b + _eff_wm_pot(st)

    wm_tiles_desc = tuple(
        sorted(
            (
                (env.res_wm_bonus[v], v)
                for v in env.reach_all
                if v != env.start_idx and not env.is_portal[v] and env.res_wm_bonus[v] > 0
            ),
            reverse=True,
        )
    )
    sup_tiles_desc = tuple(
        sorted(
            (
                (env.ch_00[v] - env.ch_01[v], v)
                for v in env.reach_all
                if v != env.start_idx and not env.is_portal[v] and env.ch_00[v] > env.ch_01[v]
            ),
            reverse=True,
        )
    )

    def _bagua_ok_mid(st: _SimState) -> bool:
        if require_bagua is False and st.bagua_day > 0:
            return False
        if min_bagua_day is not None and 0 < st.bagua_day < min_bagua_day:
            return False
        if max_bagua_day is not None and st.day > max_bagua_day and st.bagua_day == 0:
            return False
        return True

    def _bagua_ok_end(st: _SimState) -> bool:
        if not _bagua_ok_mid(st):
            return False
        if require_bagua is True and st.bagua_day == 0:
            return False
        if max_bagua_day is not None and (st.bagua_day == 0 or st.bagua_day > max_bagua_day):
            return False
        if min_bagua_day is not None and (st.bagua_day == 0 or st.bagua_day < min_bagua_day):
            return False
        return True

    def _expand_intra_claims(st: _SimState) -> list[_SimState]:
        """Mid-day weekly claim options: ONLY branch when crossing a team-spawn threshold."""
        if not st.weekly_pool or len(st.teams) >= env.num_teams:
            return [st]
        nxt_team_idx = len(st.teams)
        nxt_req = env.team_req_exp[nxt_team_idx]
        if st.exp + sum(st.weekly_pool) < nxt_req:
            return [st]
        out_c: list[_SimState] = [st]
        cur = st
        while cur.weekly_pool:
            smallest = cur.weekly_pool[0]
            if cur.exp + smallest < nxt_req:
                c_res = claim_fn(cur, cur.sel_team, smallest)
                if c_res is None:
                    break
                cur = c_res
            else:
                break
        seen_pos: set[int] = set()
        for t_i, (p_i, _, _, _) in enumerate(cur.teams):
            if p_i in seen_pos:
                continue
            seen_pos.add(p_i)
            c2 = cur
            while c2.weekly_pool and len(c2.teams) == nxt_team_idx:
                picked = c2.weekly_pool[-1]
                for amt in c2.weekly_pool:
                    if c2.exp + amt >= nxt_req:
                        picked = amt
                        break
                c_res = claim_fn(c2, t_i, picked)
                if c_res is None:
                    break
                c2 = c_res
            out_c.append(c2)
        return out_c

    def _expand_claims(st: _SimState) -> list[_SimState]:
        """End-of-day weekly claim options (hold for forward spawn vs claim for rollover food)."""
        if not st.weekly_pool:
            return [st]
        nxt_team_idx = len(st.teams)
        nxt_req = env.team_req_exp[nxt_team_idx] if nxt_team_idx < env.num_teams else (env.max_exp + 1)
        out_c: list[_SimState] = []

        # Option 0: Defer claiming while teams remain locked (hold atomic weekly EXP for forward spawn!)
        if len(st.teams) < env.num_teams and st.day not in cycle_end_days:
            out_c.append(st)

        # Option 1: Claim as much as possible WITHOUT crossing `nxt_req`
        cur = st
        while cur.weekly_pool:
            smallest = cur.weekly_pool[0]
            if cur.exp + smallest < nxt_req:
                c_res = claim_fn(cur, cur.sel_team, smallest)
                if c_res is None:
                    break
                cur = c_res
            else:
                break
        if cur is not st or not out_c:
            out_c.append(cur)

        # Option 2: Cross `nxt_req` on each unlocked team at a distinct tile!
        if cur.weekly_pool and cur.exp + sum(cur.weekly_pool) >= nxt_req:
            seen_pos: set[int] = set()
            for t_i, (p_i, _, _, _) in enumerate(cur.teams):
                if p_i in seen_pos:
                    continue
                seen_pos.add(p_i)
                c2 = cur
                while c2.weekly_pool and len(c2.teams) == nxt_team_idx:
                    # Pick smallest atomic denomination that crosses, or largest to advance
                    picked = c2.weekly_pool[-1]
                    for amt in c2.weekly_pool:
                        if c2.exp + amt >= nxt_req:
                            picked = amt
                            break
                    c_res = claim_fn(c2, t_i, picked)
                    if c_res is None:
                        break
                    c2 = c_res
                while c2.weekly_pool:
                    nxt_t2 = len(c2.teams)
                    req2 = env.team_req_exp[nxt_t2] if nxt_t2 < env.num_teams else (env.max_exp + 1)
                    if c2.exp + c2.weekly_pool[0] < req2:
                        c2 = claim_fn(c2, c2.sel_team, c2.weekly_pool[0]) or c2
                    else:
                        break
                out_c.append(c2)

        # On cycle deadline day, also force claiming everything before Monday 05:00 reset
        if st.day in cycle_end_days:
            seen_pos2: set[int] = set()
            forced: list[_SimState] = []
            for t_i, (p_i, _, _, _) in enumerate(st.teams):
                if p_i in seen_pos2:
                    continue
                seen_pos2.add(p_i)
                cf = st
                while cf.weekly_pool:
                    cf = claim_fn(cf, t_i, cf.weekly_pool[-1]) or cf
                forced.append(cf)
            out_c.extend(forced)
        return out_c

    def _heuristic_score(st: _SimState) -> tuple[float, int, int]:
        in_target_occ = (st.occ_mask & non_portal_opt_occ).bit_count()
        off_target_occ = (st.occ_mask & ~opt_occ).bit_count()
        kon_cnt = (st.occ_mask & konoha_union).bit_count() if env.has_merchants else 0
        bg_cnt = (st.occ_mask & bagua_union).bit_count() if (opt_occ & bagua_union) else 0
        t_comp_set = {env.comp_id[p_t] for p_t, _, _, _ in st.teams}
        covered_or_done_comps = sum(
            1
            for c_i in range(env.num_comps)
            if comp_opt_mask[c_i] and (not (comp_opt_mask[c_i] & ~st.occ_mask) or c_i in t_comp_set)
        )
        orphan_comps = sum(
            1
            for c_i in range(env.num_comps)
            if (st.occ_mask & comp_non_portal_opt[c_i])
            and (~st.occ_mask & comp_non_portal_opt[c_i])
            and (c_i not in t_comp_set)
        )
        rem_base_e = 0
        rem_min_f = 0
        for v_b, b_e, f_m in opt_non_portal_base:
            if not ((st.occ_mask >> v_b) & 1):
                rem_base_e += b_e
                rem_min_f += f_m

        held_sw = 0
        tot_ap = 0
        max_tr = 0
        for _, ap_t, tr_t, bf_t in st.teams:
            tot_ap += ap_t
            if tr_t > max_tr:
                max_tr = tr_t
            for bk, rem in bf_t:
                if bk == 0:
                    held_sw += rem

        map_sw = sum(cnt for v, cnt in wt_sw if not ((st.occ_mask >> v) & 1))
        wm_pot = _eff_wm_pot(st)
        sup_pot_food = _eff_sup_pot(st)

        avail_sw = held_sw + map_sw
        avail_sc = st.scrolls + sum(1 for v in sc_boss_list if not ((st.occ_mask >> v) & 1))
        cur_d_clamped = min(st.day, env.season_days)
        rem_camp_pot = sum(
            env.camp_food_by_day[cur_d_clamped] for cv in opt_camps if not ((st.occ_mask >> cv) & 1)
        )

        bg_urg = (
            180.0 * bg_cnt + (220.0 if st.bagua_day > 0 else 0.0)
            if max_bagua_day is not None
            else (35.0 * bg_cnt if require_bagua is True else 8.0 * bg_cnt)
        )

        rem_opt = opt_occ & ~st.occ_mask
        min_hop_rem = 0
        if rem_opt:
            best_h = n_all + 10
            for p_t, _, _, _ in st.teams:
                for d_v, v_rem in sorted_targets_from[p_t]:
                    if d_v >= best_h:
                        break
                    if (rem_opt >> v_rem) & 1:
                        best_h = d_v
                        break
            if best_h <= n_all:
                min_hop_rem = best_h

        if mode in (1, 2):
            banked_free = (
                sum(b_e for v_f, b_e in free_exp_tiles if not ((st.occ_mask >> v_f) & 1))
                if mode == 1
                else 0
            )
            proj_food = float(st.food + max(0, env.season_days - st.day) * df_for_exp_fn(st.exp))
            sc_m = (
                float(st.pure_exp)
                + 0.96 * float(banked_free)
                + 0.42 * proj_food
                + 0.46 * float(sup_pot_food)
                + 0.40 * float(rem_camp_pot)
                + 1.05 * float(wm_pot)
                + 85.0 * in_target_occ
                - 220.0 * off_target_occ
                + 120.0 * kon_cnt
                + (120.0 if (env.has_merchants and has_konoha_fn(st.occ_mask)) else 0.0)
                + bg_urg
                + 90.0 * len(st.teams)
                + (55.0 * covered_or_done_comps if mode == 1 else 0.0)
                + 30.0 * avail_sc
                + 12.0 * avail_sw
                + 8.0 * tot_ap
                - 8.0 * max_tr
                + 0.04 * st.cpts
                - (3.0 * float(min_hop_rem) if mode == 1 else 0.0)
                - (1.0 * float(st.plan_pen) if mode == 2 else 0.0)
            )
            return (sc_m, st.pure_exp, st.food)

        if mode == 3:
            f_wt = 2.15
            occ_wt = 32.0
            exp_rem_wt = 0.88
            sup_wt = 2.35
            camp_wt = 1.95
            hop_wt = 14.0
            orph_wt = 210.0
        else:
            f_wt = 2.5 if prioritize_food else 0.85
            occ_wt = 75.0
            exp_rem_wt = 0.82
            sup_wt = 1.55
            camp_wt = 0.75
            hop_wt = 25.0
            orph_wt = 135.0

        sc = (
            (float(st.pure_exp) + exp_rem_wt * float(rem_base_e)) * (1.0 if not prioritize_food else 0.5)
            + float(st.food - rem_min_f) * f_wt
            + sup_wt * float(sup_pot_food)
            + camp_wt * float(rem_camp_pot)
            + 1.15 * float(wm_pot)
            - 1.0 * float(st.plan_pen)
            + occ_wt * in_target_occ
            - 220.0 * off_target_occ
            - hop_wt * float(min_hop_rem)
            - orph_wt * float(orphan_comps)
            + 75.0 * kon_cnt
            + bg_urg
            + 95.0 * len(st.teams)
            + 150.0 * covered_or_done_comps
            + 70.0 * st.spawn_comps_mask.bit_count()
            + 8.0 * avail_sc
            + 12.0 * avail_sw
            + 8.0 * tot_ap
            - 6.0 * max_tr
            + 0.09 * st.cpts
        )
        return (sc, st.pure_exp, st.food)

    def _select_stratified(sorted_cands: Sequence[_SimState], limit: int) -> list[_SimState]:
        if len(sorted_cands) <= limit:
            return list(sorted_cands)
        if mode in (1, 2):
            by_s12: dict[tuple, list[int]] = {}
            for idx_c, c_st in enumerate(sorted_cands):
                sup_cnt = sum(rem for _, _, _, bf_t in c_st.teams for bk, rem in bf_t if bk == 1)
                wm_any = any(bk == 2 and rem > 0 for _, _, _, bf_t in c_st.teams for bk, rem in bf_t)
                k_c = (c_st.occ_mask & konoha_union).bit_count() if env.has_merchants else 0
                sk12 = (
                    len(c_st.teams),
                    tuple(env.comp_id[t[0]] for t in c_st.teams),
                    c_st.scrolls,
                    c_st.occ_mask & sc_boss_mask,
                    sup_cnt,
                    bool(c_st.occ_mask & wt_sup_mask),
                    wm_any,
                    c_st.trained_mask,
                    k_c,
                )
                by_s12.setdefault(sk12, []).append(idx_c)
            out12: list[_SimState] = []
            s_lists12 = list(by_s12.values())
            r12 = 0
            while len(out12) < limit:
                added12 = False
                for idxs in s_lists12:
                    if r12 < len(idxs):
                        out12.append(sorted_cands[idxs[r12]])
                        added12 = True
                        if len(out12) >= limit:
                            return out12
                if not added12:
                    break
                r12 += 1
            return out12
        top_keep = limit // 2
        chosen_set: set[int] = set(range(top_keep))
        out_sel: list[_SimState] = list(sorted_cands[:top_keep])

        by_stratum: dict[tuple, list[int]] = {}
        for idx_c in range(top_keep, len(sorted_cands)):
            c_st = sorted_cands[idx_c]
            sup_cnt = sum(rem for _, _, _, bf_t in c_st.teams for bk, rem in bf_t if bk == 1)
            rem_cnt = (opt_occ & ~c_st.occ_mask).bit_count()
            hold_wk = bool(c_st.weekly_pool) and len(c_st.teams) < env.num_teams
            wm_flags = tuple(any(bk == 2 and r > 0 for bk, r in t[3]) for t in c_st.teams)
            s_key = (
                c_st.plan_pen == 0,
                c_st.spawn_comps_mask,
                len(c_st.teams),
                tuple(env.comp_id[t[0]] for t in c_st.teams),
                wm_flags,
                hold_wk,
                c_st.scrolls,
                min(sup_cnt, 5),
                min(rem_cnt, 6),
            )
            by_stratum.setdefault(s_key, []).append(idx_c)

        strata_lists = list(by_stratum.values())
        round_idx = 0
        while len(out_sel) < limit:
            added_any = False
            for idxs in strata_lists:
                if round_idx < len(idxs):
                    idx_c = idxs[round_idx]
                    if idx_c not in chosen_set:
                        chosen_set.add(idx_c)
                        out_sel.append(sorted_cands[idx_c])
                        added_any = True
                        if len(out_sel) >= limit:
                            return out_sel
            if not added_any:
                break
            round_idx += 1
        return out_sel

    def _sig(st: _SimState) -> tuple:
        t_sig = tuple((p_i, ap_i, tr_i, bf_i) for p_i, ap_i, tr_i, bf_i in st.teams)
        return (
            st.occ_mask,
            st.pact_mask,
            st.scrolls,
            st.bagua_day > 0,
            st.purchased_exp,
            st.weekly_pool,
            st.spawn_comps_mask,
            st.plan_pen == 0,
            t_sig,
        )

    def _with_resolve_pen(
        parent_st: _SimState,
        ns: _SimState,
        v_dst: int,
        has_wm: bool,
        has_su: bool,
    ) -> _SimState:
        if mode == 1:
            return ns
        if mode == 2:
            d_p2 = 0
            if has_su and opt_sup:
                hb_p2 = has_bagua_fn(parent_st.occ_mask)
                r_sv2 = (
                    (env.ch_10[v_dst] - env.ch_11[v_dst])
                    if hb_p2
                    else (env.ch_00[v_dst] - env.ch_01[v_dst])
                )
                s_loss2 = max(0, _eff_sup_pot(parent_st) - (r_sv2 + _eff_sup_pot(ns)))
                if s_loss2 > 0:
                    d_p2 += 12 * s_loss2
                elif env.ch_00[v_dst] < 150:
                    c_d2 = env.comp_id[v_dst]
                    h_su2 = sum(
                        r for p_t, _, _, bf_t in parent_st.teams if env.comp_id[p_t] == c_d2 for bk, r in bf_t if bk == 1
                    )
                    hi_r2 = sum(
                        1
                        for _, u_h in sup_by_comp_desc[c_d2]
                        if env.ch_00[u_h] >= 150 and not ((parent_st.occ_mask >> u_h) & 1)
                    )
                    if hi_r2 >= h_su2 > 0:
                        d_p2 += 240
            if env.grants_scroll[v_dst] and parent_st.scrolls >= env.max_scrolls:
                d_p2 += 360
            return ns if d_p2 == 0 else replace(ns, plan_pen=ns.plan_pen + d_p2)
        d_pen = 0
        if opt_wm and not (env.wt_grant_kind[v_dst] == 2 and not has_wm):
            if (not has_wm and ((opt_wm >> v_dst) & 1)) or (has_wm and not ((opt_wm >> v_dst) & 1)):
                wm_loss = max(0, _u_exp(parent_st) - _u_exp(ns))
                if wm_loss > 0:
                    d_pen += 5 * wm_loss
        if opt_sup and not (env.wt_grant_kind[v_dst] == 1 and not has_su):
            hb_p = has_bagua_fn(parent_st.occ_mask)
            realized_sv = (
                (env.ch_10[v_dst] - env.ch_11[v_dst])
                if hb_p
                else (env.ch_00[v_dst] - env.ch_01[v_dst])
            ) if has_su else 0
            sup_loss = max(0, _eff_sup_pot(parent_st) - (realized_sv + _eff_sup_pot(ns)))
            if sup_loss > 0:
                d_pen += 8 * sup_loss
            elif has_su and env.ch_00[v_dst] < 150:
                c_d = env.comp_id[v_dst]
                held_su_c = sum(
                    r for p_t, _, _, bf_t in parent_st.teams if env.comp_id[p_t] == c_d for bk, r in bf_t if bk == 1
                )
                hi_rem = sum(
                    1
                    for _, u_h in sup_by_comp_desc[c_d]
                    if env.ch_00[u_h] >= 150 and not ((parent_st.occ_mask >> u_h) & 1)
                )
                if hi_rem >= held_su_c > 0:
                    d_pen += 45
        if env.grants_scroll[v_dst] and parent_st.scrolls >= env.max_scrolls:
            d_pen += 460
        if d_pen == 0:
            return ns
        return replace(ns, plan_pen=ns.plan_pen + d_pen)

    s_init = init_fn()
    day1_starts: list[_SimState] = []
    if env.purchase_exp > 0:
        day1_starts.append(buy_fn(s_init, 0, env.purchase_exp))
        if env.num_teams > 1:
            day1_starts.append(s_init)
    else:
        day1_starts.append(s_init)

    beam = day1_starts
    best_done: _SimState | None = None

    for dy in range(1, env.season_days + 1):
        if time.perf_counter() >= deadline:
            for st_rem in beam[:8]:
                cur_f = (
                    buy_fn(st_rem, st_rem.sel_team, env.purchase_exp - st_rem.purchased_exp)
                    if (st_rem.day == 1 and st_rem.purchased_exp < env.purchase_exp)
                    else st_rem
                )
                while cur_f.day <= env.season_days:
                    while cur_f.weekly_pool:
                        cur_f = claim_fn(cur_f, cur_f.sel_team, cur_f.weekly_pool[-1]) or cur_f
                    cur_f = end_day_fn(cur_f)
                if _bagua_ok_end(cur_f):
                    if best_done is None or (cur_f.pure_exp, cur_f.food) > (best_done.pure_exp, best_done.food):
                        best_done = cur_f
            break
        # Intra-day micro-step closure on day `dy`
        ready_for_eod: dict[tuple, _SimState] = {_sig(st_b): st_b for st_b in beam if _bagua_ok_mid(st_b)}
        frontier = list(beam)
        seen_intra: dict[tuple, tuple[int, int]] = {}

        for _ in range(env.num_tiles + 2 * env.num_portals + 6):
            if not frontier or time.perf_counter() >= deadline:
                break
            nxt_Pool: dict[tuple, _SimState] = {}

            for st_raw in frontier:
                for st in _expand_intra_claims(st_raw):
                    if not _bagua_ok_mid(st):
                        continue
                    ks = _sig(st)
                    prev_best = ready_for_eod.get(ks)
                    if prev_best is None or (-st.plan_pen, st.pure_exp, st.food, st.cpts) > (
                        -prev_best.plan_pen,
                        prev_best.pure_exp,
                        prev_best.food,
                        prev_best.cpts,
                    ):
                        ready_for_eod[ks] = st

                    hb_now = has_bagua_fn(st.occ_mask)

                    for t_i, (u_pos, ap_t, _, bf_t) in enumerate(st.teams):
                        held_m = _held_kinds_mask(bf_t)
                        has_wm = bool(held_m & 4)
                        has_su = bool(held_m & 2)

                        # 1. Stay + Resolve or Hop at `u_pos`
                        if env.is_portal[u_pos]:
                            ns = move_eff_fn(st, t_i, 0, u_pos, 0, False, 2)
                            if ns is not None and _bagua_ok_mid(ns):
                                k2 = _sig(ns)
                                old = nxt_Pool.get(k2)
                                if old is None or (-ns.plan_pen, ns.pure_exp, ns.food) > (
                                    -old.plan_pen,
                                    old.pure_exp,
                                    old.food,
                                ):
                                    nxt_Pool[k2] = ns
                        elif not ((st.occ_mask >> u_pos) & 1):
                            ns = move_eff_fn(st, t_i, 0, u_pos, 0, False, 1)
                            if ns is not None and _bagua_ok_mid(ns):
                                ns = _with_resolve_pen(st, ns, u_pos, has_wm, has_su)
                                k2 = _sig(ns)
                                old = nxt_Pool.get(k2)
                                if old is None or (-ns.plan_pen, ns.pure_exp, ns.food) > (
                                    -old.plan_pen,
                                    old.pure_exp,
                                    old.food,
                                ):
                                    nxt_Pool[k2] = ns

                        # 2. Walk + Resolve / Hop
                        for v_dst, f_cost, is_ce in walk_fn(u_pos, st.occ_mask, hb_now):
                            if f_cost > st.food:
                                continue
                            if env.is_portal[v_dst]:
                                ns = move_eff_fn(st, t_i, 1, v_dst, f_cost, is_ce, 2)
                                if ns is not None and _bagua_ok_mid(ns):
                                    k2 = _sig(ns)
                                    old = nxt_Pool.get(k2)
                                    if old is None or (-ns.plan_pen, ns.pure_exp, ns.food) > (
                                        -old.plan_pen,
                                        old.pure_exp,
                                        old.food,
                                    ):
                                        nxt_Pool[k2] = ns
                            elif not ((st.occ_mask >> v_dst) & 1):
                                ns = move_eff_fn(st, t_i, 1, v_dst, f_cost, is_ce, 1)
                                if ns is not None and _bagua_ok_mid(ns):
                                    ns = _with_resolve_pen(st, ns, v_dst, has_wm, has_su)
                                    k2 = _sig(ns)
                                    old = nxt_Pool.get(k2)
                                    if old is None or (-ns.plan_pen, ns.pure_exp, ns.food) > (
                                        -old.plan_pen,
                                        old.pure_exp,
                                        old.food,
                                    ):
                                        nxt_Pool[k2] = ns

                        # 3. Scroll Teleport (`FLYING_RAIJIN`) + Resolve / Hop
                        if st.scrolls > 0:
                            for v_dst in fly_fn(u_pos, st.occ_mask):
                                if env.is_portal[v_dst]:
                                    ns = move_eff_fn(st, t_i, 2, v_dst, 0, False, 2)
                                    if ns is not None and _bagua_ok_mid(ns):
                                        k2 = _sig(ns)
                                        old = nxt_Pool.get(k2)
                                        if old is None or (-ns.plan_pen, ns.pure_exp, ns.food) > (
                                            -old.plan_pen,
                                            old.pure_exp,
                                            old.food,
                                        ):
                                            nxt_Pool[k2] = ns
                                elif not ((st.occ_mask >> v_dst) & 1):
                                    ns = move_eff_fn(st, t_i, 2, v_dst, 0, False, 1)
                                    if ns is not None and _bagua_ok_mid(ns):
                                        ns = _with_resolve_pen(st, ns, v_dst, has_wm, has_su)
                                        k2 = _sig(ns)
                                        old = nxt_Pool.get(k2)
                                        if old is None or (-ns.plan_pen, ns.pure_exp, ns.food) > (
                                            -old.plan_pen,
                                            old.pure_exp,
                                            old.food,
                                        ):
                                            nxt_Pool[k2] = ns

                        # 4. Day-1 staged `BUY_LEVEL` at current forward tile
                        if dy == 1 and st.purchased_exp < env.purchase_exp:
                            rem_b = env.purchase_exp - st.purchased_exp
                            nxt_t_idx = len(st.teams)
                            if nxt_t_idx < env.num_teams:
                                need_b = max(100, ((env.team_req_exp[nxt_t_idx] - st.exp + 99) // 100) * 100)
                                if need_b < rem_b:
                                    nsb = buy_fn(st, t_i, need_b)
                                    kb = _sig(nsb)
                                    oldb = nxt_Pool.get(kb)
                                    if oldb is None or (-nsb.plan_pen, nsb.pure_exp, nsb.food) > (
                                        -oldb.plan_pen,
                                        oldb.pure_exp,
                                        oldb.food,
                                    ):
                                        nxt_Pool[kb] = nsb
                            nsb_full = buy_fn(st, t_i, rem_b)
                            kbf = _sig(nsb_full)
                            oldbf = nxt_Pool.get(kbf)
                            if oldbf is None or (-nsb_full.plan_pen, nsb_full.pure_exp, nsb_full.food) > (
                                -oldbf.plan_pen,
                                oldbf.pure_exp,
                                oldbf.food,
                            ):
                                nxt_Pool[kbf] = nsb_full

                        _ = ap_t

            if not nxt_Pool:
                break
            fresh_list: list[_SimState] = []
            for k2, cand in nxt_Pool.items():
                prev_pf = seen_intra.get(k2)
                if (
                    prev_pf is not None
                    and prev_pf[0] <= cand.plan_pen
                    and prev_pf[1] >= cand.pure_exp
                    and prev_pf[2] >= cand.food
                ):
                    continue
                seen_intra[k2] = (cand.plan_pen, cand.pure_exp, cand.food)
                fresh_list.append(cand)
            if not fresh_list:
                break
            fresh_list.sort(key=_heuristic_score, reverse=True)
            frontier = _select_stratified(fresh_list, beam_width)

        if not ready_for_eod:
            break
        all_ready_sorted = sorted(ready_for_eod.values(), key=_heuristic_score, reverse=True)
        top_ready = _select_stratified(all_ready_sorted, 2 * beam_width)
        # Advance top states through EOD weekly claims + `END_DAY`
        eod_cands: list[_SimState] = []
        for st_r in top_ready:
            base_r = (
                buy_fn(st_r, st_r.sel_team, env.purchase_exp - st_r.purchased_exp)
                if (dy == 1 and st_r.purchased_exp < env.purchase_exp)
                else st_r
            )
            for st_cl in _expand_claims(base_r):
                if dy in cycle_end_days and st_cl.weekly_pool:
                    continue
                st_e = end_day_fn(st_cl)
                if _bagua_ok_mid(st_e):
                    eod_cands.append(st_e)

        if dy == env.season_days:
            for st_f in eod_cands:
                if not _bagua_ok_end(st_f):
                    continue
                if best_done is None:
                    best_done = st_f
                elif prioritize_food:
                    if st_f.pure_exp == target_ub and (
                        best_done.pure_exp < target_ub or st_f.food > best_done.food
                    ):
                        best_done = st_f
                elif (st_f.pure_exp, st_f.food) > (best_done.pure_exp, best_done.food):
                    best_done = st_f
            break

        # Deduplicate across day rollover
        dedup_day: dict[tuple, _SimState] = {}
        for st_e in eod_cands:
            kd = _sig(st_e)
            old = dedup_day.get(kd)
            if old is None or (-st_e.plan_pen, st_e.pure_exp, st_e.food, st_e.cpts) > (
                -old.plan_pen,
                old.pure_exp,
                old.food,
                old.cpts,
            ):
                dedup_day[kd] = st_e
        sorted_day = sorted(dedup_day.values(), key=_heuristic_score, reverse=True)
        beam = _select_stratified(sorted_day, beam_width)

    return best_done


def _solve_fixed_subset_cpsat(
    env: _OracleEnv,
    fixed_occ_mask: int,
    *,
    min_pure_exp: int,
    require_bagua: bool | None,
    max_bagua_day: int | None,
    min_bagua_day: int | None,
    max_seconds: float,
    cp_workers: int,
    prefer_cpsat: bool,
) -> tuple[str, int, tuple[str, ...] | None]:
    """Exact `K`-Step CP-SAT verifier for a fixed final `occupied_tiles == fixed_occ_mask`.

    Zero `add_element` calls — pure binary/linear constraints restricted to `fixed_occ_mask`!
    Returns `("OPTIMAL", z_opt, lines)` or `("INFEASIBLE", -1, None)` or `("TIMEOUT", -1, None)`.
    """
    t0 = time.perf_counter()
    D = env.season_days
    N = env.num_tiles
    s0 = env.eng.initial_state()
    buy_units_total = env.purchase_exp // 100

    res_targets = [
        v for v in range(N) if v != env.start_idx and not env.is_portal[v] and ((fixed_occ_mask >> v) & 1)
    ]
    active_portals = [
        p_i
        for p_i, (u_p, v_p) in enumerate(env.raw_pairs)
        if ((fixed_occ_mask >> u_p) & 1) or ((fixed_occ_mask >> v_p) & 1)
    ]
    # Allowed step positions: `start_idx`, `res_targets`, endpoints of `active_portals`, plus
    # unoccupied neighbors of `fixed_occ_mask` ONLY when `max_e_none > 0`
    n_sc_in_sub = sum(1 for v in res_targets if env.grants_scroll[v])
    max_e_none = max(0, env.num_teams - 1) + (n_sc_in_sub if env.num_teams > 1 else 0)
    hop_budget = (2 * len(active_portals) + 2 * max(0, env.num_teams - 1)) if active_portals else 0
    K = max(1, len(res_targets) + max_e_none + hop_budget)

    allowed_pos_set = {env.start_idx, *res_targets}
    for p_i in active_portals:
        u_p, v_p = env.raw_pairs[p_i]
        allowed_pos_set.add(u_p)
        allowed_pos_set.add(v_p)
    if max_e_none > 0:
        for u in list(allowed_pos_set):
            for nb in env.adj[u]:
                if nb in env.reach_all:
                    allowed_pos_set.add(nb)
    allowed_pos = sorted(allowed_pos_set)

    # Landmarks (<= 2 per component)
    comp_lms: list[tuple[int, tuple[int, ...]]] = []
    for c_mems in env.comp_members:
        sub_m = [v for v in c_mems if v in allowed_pos_set]
        if len(sub_m) <= 2:
            continue
        r0 = env.start_idx if env.start_idx in sub_m else sub_m[0]
        lm1 = max(sub_m, key=lambda v: env.hex_dist[r0][v])
        lm2 = max(sub_m, key=lambda v: env.hex_dist[lm1][v])
        for lm in sorted({lm1, lm2}):
            comp_lms.append((lm, tuple(sub_m)))

    sep_cuts: set[tuple[int, int, tuple[int, ...]]] = set()
    detour_cuts: set[tuple[int, int, int, tuple[int, ...]]] = set()

    while True:
        rem_t = max_seconds - (time.perf_counter() - t0)
        if rem_t <= 0.05:
            return ("TIMEOUT", -1, None)

        mdl = _DualBackendModel(use_cpsat=prefer_cpsat)
        c_zero = mdl.const(0)
        c_one = mdl.const(1)

        day0_k = [c_zero if D == 1 else mdl.new_int(0, D - 1) for _ in range(K)]
        for k in range(K - 1):
            mdl.add_le([(day0_k[k], 1), (day0_k[k + 1], -1)], 0)

        # Pure boolean `on_day[k][dy]` (`dy = 1 .. D`) — NO `add_element`!
        in_le: list[list[int]] = []
        on_day: list[list[int]] = []
        for k in range(K):
            r_le = [c_zero] + [mdl.new_bool() for _ in range(1, D)] + [c_one]
            in_le.append(r_le)
            for dy in range(1, D):
                mdl.add_le([(r_le[dy], 1), (r_le[dy + 1], -1)], 0)
            if D > 1:
                mdl.add_eq([(day0_k[k], 1), *((r_le[dy], 1) for dy in range(1, D))], D - 1)
            r_on = [c_zero]
            for dy in range(1, D + 1):
                od_b = mdl.new_bool()
                mdl.add_eq([(od_b, 1), (r_le[dy], -1), (r_le[dy - 1], 1)], 0)
                r_on.append(od_b)
            on_day.append(r_on)
        for k in range(K - 1):
            for dy in range(1, D):
                mdl.add_ge([(in_le[k][dy], 1), (in_le[k + 1][dy], -1)], 0)

        # End-of-day step selector `eod_at[dy][k]` (`dy = 1 .. D`, `k = 0 .. K`)
        eod_at: list[list[int]] = [[]]
        for dy in range(1, D + 1):
            if dy == D:
                eod_at.append([c_zero] * K + [c_one])
            else:
                er = [mdl.new_bool() for _ in range(K + 1)]
                mdl.add_exactly_one(er)
                mdl.add_eq([(er[0], 1), (in_le[0][dy], 1)], 1)
                for k in range(1, K):
                    mdl.add_eq([(er[k], 1), (in_le[k - 1][dy], -1), (in_le[k][dy], 1)], 0)
                mdl.add_eq([(er[K], 1), (in_le[K - 1][dy], -1)], 0)
                eod_at.append(er)

        eod_buy1 = mdl.new_int(0, buy_units_total) if buy_units_total > 0 else c_zero
        eod_c100 = [c_zero] + [mdl.new_int(0, env.c100) if env.c100 > 0 else c_zero for _ in range(1, D + 1)]
        eod_c200 = [c_zero] + [mdl.new_int(0, env.c200) if env.c200 > 0 else c_zero for _ in range(1, D + 1)]
        cum_eod_exp = [c_zero]
        for dy in range(1, D + 1):
            ce = mdl.new_int(0, env.purchase_exp + env.max_weekly_exp)
            t_ce = [(ce, 1), (cum_eod_exp[dy - 1], -1), (eod_c100[dy], -100), (eod_c200[dy], -200)]
            if dy == 1 and buy_units_total > 0:
                t_ce.append((eod_buy1, -100))
            mdl.add_eq(t_ce, 0)
            cum_eod_exp.append(ce)

        occ = [
            [
                c_one
                if v == env.start_idx
                else c_zero
                if (k == 0 or not ((fixed_occ_mask >> v) & 1))
                else c_one
                if k == K
                else mdl.new_bool()
                for v in range(N)
            ]
            for k in range(K + 1)
        ]
        pact = [
            [
                c_zero
                if (k == 0 or p_i not in active_portals)
                else c_one
                if k == K
                else mdl.new_bool()
                for p_i in range(env.num_portals)
            ]
            for k in range(K + 1)
        ]

        unlocked = [
            [
                mdl.const(1 if int(s0.exp) >= env.team_req_exp[t] else 0)
                if (k == 0 or t == 0)
                else mdl.new_bool()
                for t in range(env.num_teams)
            ]
            for k in range(K + 1)
        ]
        at = [
            [
                [
                    mdl.const(
                        1
                        if (v == env.start_idx and (t == 0 or int(s0.exp) >= env.team_req_exp[t]))
                        else 0
                    )
                    if k == 0
                    else c_zero
                    if v not in allowed_pos_set
                    else mdl.new_bool()
                    for v in range(N)
                ]
                for t in range(env.num_teams)
            ]
            for k in range(K + 1)
        ]
        ap_before = [
            [
                mdl.const(int(s0.team(0).action_times))
                if (k == 0 and t == 0)
                else c_zero
                if k == 0
                else mdl.new_int(0, env.max_ap)
                for t in range(env.num_teams)
            ]
            for k in range(K)
        ]
        trials = [
            [
                c_zero
                if (k == 0 or not any(env.is_trial[v] for v in res_targets))
                else mdl.new_int(0, env.max_trials)
                for _ in range(env.num_teams)
            ]
            for k in range(K + 1)
        ]
        buff = [
            [
                [
                    c_zero if (k == 0 or env.max_buff_cap[b_k] == 0) else mdl.new_int(0, env.max_buff_cap[b_k])
                    for b_k in range(3)
                ]
                for _ in range(env.num_teams)
            ]
            for k in range(K + 1)
        ]
        max_fly_sub = min(env.max_scrolls, env.start_scrolls) + n_sc_in_sub
        scrolls = [
            mdl.const(env.start_scrolls) if (k == 0 or max_fly_sub == 0) else mdl.new_int(0, env.max_scrolls)
            for k in range(K + 1)
        ]
        cum_step_exp = [mdl.const(int(s0.exp)) if k == 0 else mdl.new_int(int(s0.exp), env.max_exp) for k in range(K + 1)]
        cum_net_food = [c_zero if k == 0 else mdl.new_int(-env.max_food, env.max_food) for k in range(K + 1)]

        has_bagua: list[int] = []
        has_konoha: list[int] = []
        for k in range(K + 1):
            if not env.bagua_possible or k == 0:
                has_bagua.append(c_one if env.eng.has_bagua(s0) else c_zero)
            else:
                hb = mdl.new_bool()
                b_vs = []
                for bid in env.bagua_req_ids:
                    hs = [v for v in env.tiles_by_badge.get(bid, ()) if (fixed_occ_mask >> v) & 1]
                    if not hs:
                        continue
                    if len(hs) == 1:
                        b_vs.append(occ[k][hs[0]])
                    else:
                        bv = mdl.new_bool()
                        for hv in hs:
                            mdl.add_ge([(bv, 1), (occ[k][hv], -1)], 0)
                        mdl.add_le([(bv, 1), *((occ[k][hv], -1) for hv in hs)], 0)
                        b_vs.append(bv)
                if len(b_vs) < env.bagua_req_cnt:
                    has_bagua.append(c_zero)
                elif len(b_vs) == env.bagua_req_cnt:
                    for bv in b_vs:
                        mdl.add_le([(hb, 1), (bv, -1)], 0)
                    mdl.add_ge([(hb, 1), *((bv, -1) for bv in b_vs)], 1 - env.bagua_req_cnt)
                    has_bagua.append(hb)
                else:
                    mdl.add_ge([*((bv, 1) for bv in b_vs), (hb, -env.bagua_req_cnt)], 0)
                    mdl.add_le([*((bv, 1) for bv in b_vs), (hb, -(len(b_vs) - env.bagua_req_cnt + 1))], env.bagua_req_cnt - 1)
                    has_bagua.append(hb)

            if not (env.has_merchants and env.konoha_possible) or k == 0:
                has_konoha.append(c_one if env.eng.has_konoha_badge_set(s0) else c_zero)
            else:
                hk = mdl.new_bool()
                k_vs = []
                for bid in env.konoha_req_ids:
                    hs = [v for v in env.tiles_by_badge.get(bid, ()) if (fixed_occ_mask >> v) & 1]
                    if not hs:
                        continue
                    if len(hs) == 1:
                        k_vs.append(occ[k][hs[0]])
                    else:
                        kv = mdl.new_bool()
                        for hv in hs:
                            mdl.add_ge([(kv, 1), (occ[k][hv], -1)], 0)
                        mdl.add_le([(kv, 1), *((occ[k][hv], -1) for hv in hs)], 0)
                        k_vs.append(kv)
                if len(k_vs) < env.konoha_req_cnt:
                    has_konoha.append(c_zero)
                else:
                    for kv in k_vs:
                        mdl.add_le([(hk, 1), (kv, -1)], 0)
                    mdl.add_ge([(hk, 1), *((kv, -1) for kv in k_vs)], 1 - len(k_vs))
                    has_konoha.append(hk)

        exp_eod = [mdl.const(int(s0.exp))]
        for dy in range(1, D + 1):
            e_dy = mdl.new_int(int(s0.exp), env.max_exp)
            for k in range(K + 1):
                mdl.add_eq([(e_dy, 1), (cum_step_exp[k], -1), (cum_eod_exp[dy], -1)], 0, enf_true=[eod_at[dy][k]])
            for t in range(1, env.num_teams):
                req_e = env.team_req_exp[t]
                if req_e <= int(s0.exp):
                    continue
                u_d = mdl.new_bool()
                for k in range(K + 1):
                    mdl.add_eq([(u_d, 1), (unlocked[k][t], -1)], 0, enf_true=[eod_at[dy][k]])
                mdl.add_le([(e_dy, 1)], req_e - 1, enf_false=[u_d])
            exp_eod.append(e_dy)

        cum_rf = [c_zero]
        prev_sub_df_gs: tuple[int, ...] = ()
        for dy in range(1, D):
            rf_dy, df_gs = mdl.add_step_function(exp_eod[dy], int(s0.exp), env.max_exp, env.df_intervals)
            if prev_sub_df_gs:
                for g_prev, g_cur in zip(prev_sub_df_gs, df_gs):
                    mdl.add_ge([(g_cur, 1), (g_prev, -1)], 0)
            prev_sub_df_gs = df_gs
            crf = mdl.new_int(0, dy * max(v for _, _, v in env.df_intervals))
            mdl.add_eq([(crf, 1), (cum_rf[dy - 1], -1), (rf_dy, -1)], 0)
            cum_rf.append(crf)

        step_c100_w: list[list[int]] = []
        step_c200_w: list[list[int]] = []
        step_c100_v: list[int] = []
        step_c200_v: list[int] = []
        step_buy_v: list[int] = []
        anchor_A_v: list[list[int]] = []
        is_idle_v: list[int] = []
        act_team_v: list[list[int]] = []
        rep_walk_v: list[int] = []
        rep_fly_v: list[int] = []
        eff_res_v: list[int] = []
        eff_hop_v: list[int] = []
        src_v: list[list[int]] = []
        dest_v: list[list[int]] = []
        res_at_grid: list[list[int]] = []
        k_owned_v: list[int] = []
        exp_mid_v: list[int] = []
        res_is_merch_v: list[int] = []

        for k in range(K):
            for t in range(env.num_teams):
                mdl.add_eq([*((at[k][t][v], 1) for v in allowed_pos), (unlocked[k][t], -1)], 0)

            idle_k = mdl.new_bool()
            is_idle_v.append(idle_k)
            mdl.add_eq([(day0_k[k], 1)], D - 1, enf_true=[idle_k])

            c100_wk, c200_wk = [], []
            for d_lo, d_hi in env.cycle_windows:
                if env.c100 > 0:
                    v100 = mdl.new_int(0, env.c100)
                    mdl.add_le([(v100, 1), (in_le[k][d_hi], -env.c100), (in_le[k][d_lo - 1], env.c100)], 0)
                    mdl.add_eq([(v100, 1)], 0, enf_true=[idle_k])
                    c100_wk.append(v100)
                else:
                    c100_wk.append(c_zero)
                if env.c200 > 0:
                    v200 = mdl.new_int(0, env.c200)
                    mdl.add_le([(v200, 1), (in_le[k][d_hi], -env.c200), (in_le[k][d_lo - 1], env.c200)], 0)
                    mdl.add_eq([(v200, 1)], 0, enf_true=[idle_k])
                    c200_wk.append(v200)
                else:
                    c200_wk.append(c_zero)
            step_c100_w.append(c100_wk)
            step_c200_w.append(c200_wk)
            sc100 = mdl.new_int(0, env.c100) if env.c100 > 0 else c_zero
            sc200 = mdl.new_int(0, env.c200) if env.c200 > 0 else c_zero
            if env.c100 > 0:
                mdl.add_eq([(sc100, 1), *((vw, -1) for vw in c100_wk)], 0)
            if env.c200 > 0:
                mdl.add_eq([(sc200, 1), *((vw, -1) for vw in c200_wk)], 0)
            step_c100_v.append(sc100)
            step_c200_v.append(sc200)

            sbuy = mdl.new_int(0, buy_units_total) if buy_units_total > 0 else c_zero
            if buy_units_total > 0:
                mdl.add_eq([(sbuy, 1)], 0, enf_true=[idle_k])
                if D > 1:
                    mdl.add_eq([(sbuy, 1)], 0, enf_false=[in_le[k][1]])
            step_buy_v.append(sbuy)

            eod_prev = mdl.new_int(0, env.purchase_exp + env.max_weekly_exp)
            for dy in range(1, D + 1):
                mdl.add_eq([(eod_prev, 1), (cum_eod_exp[dy - 1], -1)], 0, enf_true=[on_day[k][dy]])
            exp_mid = mdl.new_int(int(s0.exp), env.max_exp)
            mdl.add_eq([(exp_mid, 1), (cum_step_exp[k], -1), (eod_prev, -1), (sc100, -100), (sc200, -200), (sbuy, -100)], 0)
            exp_mid_v.append(exp_mid)

            anc_k = [c_one if (env.num_teams == 1 and t == 0) else mdl.new_bool() for t in range(env.num_teams)]
            anchor_A_v.append(anc_k)
            if env.num_teams > 1:
                mdl.add_exactly_one(anc_k)
                for t in range(env.num_teams):
                    mdl.add_le([(anc_k[t], 1), (unlocked[k][t], -1)], 0)
                mdl.add_eq([(anc_k[0], 1)], 1, enf_true=[idle_k])

            unlocked_mid = [unlocked[k][0]]
            at_mid = [at[k][0]]
            ap_mid = [ap_before[k][0]]
            sp_a_list: list[int] = []
            for t in range(1, env.num_teams):
                req_e = env.team_req_exp[t]
                if req_e <= int(s0.exp):
                    unlocked_mid.append(unlocked[k][t])
                    at_mid.append(at[k][t])
                    ap_mid.append(ap_before[k][t])
                    continue
                u_m = mdl.new_bool()
                mdl.add_ge([(u_m, 1), (unlocked[k][t], -1)], 0)
                mdl.add_ge([(exp_mid, 1)], req_e, enf_true=[u_m])
                mdl.add_le([(exp_mid, 1)], req_e - 1, enf_false=[u_m])
                unlocked_mid.append(u_m)
                sp_a = mdl.new_bool()
                mdl.add_eq([(sp_a, 1), (u_m, -1), (unlocked[k][t], 1)], 0)
                sp_a_list.append(sp_a)
                ap_m = mdl.new_int(0, env.max_ap)
                mdl.add_eq([(ap_m, 1)], env.spawn_ap, enf_true=[sp_a])
                mdl.add_eq([(ap_m, 1), (ap_before[k][t], -1)], 0, enf_false=[sp_a])
                ap_mid.append(ap_m)
                at_m = [c_zero if v not in allowed_pos_set else mdl.new_bool() for v in range(N)]
                mdl.add_eq([*((at_m[v], 1) for v in allowed_pos), (u_m, -1)], 0)
                for v in allowed_pos:
                    mdl.add_eq([(at_m[v], 1), (at[k][t][v], -1)], 0, enf_false=[sp_a])
                    for a in range(t):
                        mdl.add_eq([(at_m[v], 1), (at[k][a][v], -1)], 0, enf_true=[sp_a, anc_k[a]])
                at_mid.append(at_m)

            act_t = [mdl.new_bool() for _ in range(env.num_teams)]
            act_team_v.append(act_t)
            mdl.add_exactly_one([*act_t, idle_k])
            for t in range(env.num_teams):
                mdl.add_le([(act_t[t], 1), (unlocked_mid[t], -1)], 0)

            r_stay = mdl.new_bool()
            r_walk = mdl.new_bool()
            r_fly = c_zero if max_fly_sub == 0 else mdl.new_bool()
            e_none = c_zero if max_e_none == 0 else mdl.new_bool()
            e_res = mdl.new_bool()
            e_hop = c_zero if not active_portals else mdl.new_bool()
            rep_walk_v.append(r_walk)
            rep_fly_v.append(r_fly)
            eff_res_v.append(e_res)
            eff_hop_v.append(e_hop)
            mdl.add_exactly_one([r_stay, r_walk, r_fly, idle_k])
            mdl.add_exactly_one([e_none, e_res, e_hop, idle_k])
            mdl.add_le([(r_stay, 1), (e_none, 1), *((sp, -1) for sp in sp_a_list)], 1)

            src_k = [c_zero if v not in allowed_pos_set else mdl.new_bool() for v in range(N)]
            dst_k = [c_zero if v not in allowed_pos_set else mdl.new_bool() for v in range(N)]
            src_v.append(src_k)
            dest_v.append(dst_k)
            mdl.add_exactly_one([*(src_k[v] for v in allowed_pos), idle_k])
            mdl.add_exactly_one([*(dst_k[v] for v in allowed_pos), idle_k])
            for t in range(env.num_teams):
                for v in allowed_pos:
                    mdl.add_eq([(src_k[v], 1), (at_mid[t][v], -1)], 0, enf_true=[act_t[t]])
            for v in allowed_pos:
                mdl.add_eq([(dst_k[v], 1), (src_k[v], -1)], 0, enf_true=[r_stay])
                mdl.add_le([(src_k[v], 1), (dst_k[v], 1), (r_walk, 1), (r_fly, 1)], 2)
                if not env.is_reusable[v]:
                    mdl.add_le([(dst_k[v], 1), (occ[k][v], 1), (r_walk, 1), (r_fly, 1)], 2)
                mdl.add_ge(
                    [*((occ[k][nb], 1) for nb in env.adj[v]), (dst_k[v], -1), (occ[k][v], 1), (r_walk, -1), (r_fly, -1)],
                    -1,
                )
                if max_fly_sub > 0:
                    mdl.add_ge([(occ[k][v], 1), (src_k[v], -1), (r_fly, -1)], -1)

            if env.num_comps > 1:
                for members in env.comp_members:
                    sm = [v for v in members if v in allowed_pos_set]
                    if not sm:
                        continue
                    mdl.add_eq([*((src_k[v], 1) for v in sm), *((dst_k[v], -1) for v in sm)], 0, enf_true=[r_walk])
                    if max_fly_sub > 0:
                        mdl.add_eq([*((src_k[v], 1) for v in sm), *((dst_k[v], -1) for v in sm)], 0, enf_true=[r_fly])

            reus_sub = [v for v in allowed_pos if env.is_reusable[v]]
            if not reus_sub:
                walk_unocc = r_walk
            else:
                d_w_occ = mdl.new_bool()
                mdl.add_le([(d_w_occ, 1), (r_walk, -1)], 0)
                for v in allowed_pos:
                    if not env.is_reusable[v]:
                        mdl.add_le([(d_w_occ, 1), (dst_k[v], 1)], 1)
                    else:
                        mdl.add_eq([(d_w_occ, 1), (occ[k][v], -1)], 0, enf_true=[r_walk, dst_k[v]])
                walk_unocc = mdl.new_bool()
                mdl.add_eq([(walk_unocc, 1), (r_walk, -1), (d_w_occ, 1)], 0)

            k_own = mdl.new_int(0, N)
            k_owned_v.append(k_own)
            mdl.add_le([(k_own, 1), (r_walk, -N)], 0)
            mdl.add_ge([(k_own, 1), (walk_unocc, 1), (r_walk, -1)], 0)
            if max_e_none > 0:
                for u in allowed_pos:
                    mdl.add_ge([(k_own, 1)], 1, enf_true=[r_walk, src_k[u]], enf_false=[occ[k][u]])
                    mdl.add_ge([*((occ[k][nb], 1) for nb in env.adj[u])], 1, enf_true=[r_walk, src_k[u]], enf_false=[occ[k][u]])
            for r_lm, sm in comp_lms:
                mdl.add_ge(
                    [(k_own, 1), (walk_unocc, 1), *((dst_k[v], -env.hex_dist[r_lm][v]) for v in sm), *((src_k[u], env.hex_dist[r_lm][u]) for u in sm)],
                    0,
                    enf_true=[r_walk],
                )

            max_mv_f = env.mv_unocc + N * env.mv_occ
            move_food = mdl.new_int(0, max_mv_f)
            mdl.add_eq([(move_food, 1)], 0, enf_false=[r_walk])
            mdl.add_ge([(move_food, 1), (walk_unocc, -env.mv_b_unocc), (k_own, -env.mv_b_occ)], 0)
            mdl.add_ge(
                [(move_food, 1), (walk_unocc, -env.mv_unocc), (k_own, -env.mv_occ), (has_bagua[k], max_mv_f)],
                0,
            )
            mdl.add_eq([(move_food, 1), (walk_unocc, -env.mv_unocc), (k_own, -env.mv_occ)], 0, enf_true=[r_walk], enf_false=[has_bagua[k]])
            mdl.add_eq([(move_food, 1), (walk_unocc, -env.mv_b_unocc), (k_own, -env.mv_b_occ)], 0, enf_true=[r_walk, has_bagua[k]])

            res_at = [mdl.new_bool() if v in res_targets else c_zero for v in range(N)]
            res_at_grid.append(res_at)
            mdl.add_eq([*((res_at[v], 1) for v in res_targets), (e_res, -1)], 0)
            for v in res_targets:
                mdl.add_le([(res_at[v], 1), (dst_k[v], -1)], 0)
                mdl.add_le([(res_at[v], 1), (occ[k][v], 1)], 1)
                mdl.add_eq([(occ[k + 1][v], 1), (occ[k][v], -1), (res_at[v], -1)], 0)

            hop_at: dict[int, int] = {}
            if active_portals:
                for p_i in active_portals:
                    for ep in env.raw_pairs[p_i]:
                        hv = mdl.new_bool()
                        mdl.add_le([(hv, 1), (dst_k[ep], -1)], 0)
                        hop_at[ep] = hv
                for v in allowed_pos:
                    if v not in hop_at:
                        mdl.add_le([(dst_k[v], 1), (e_hop, 1)], 1)
                mdl.add_eq([*((hv, 1) for hv in hop_at.values()), (e_hop, -1)], 0)
                for p_i in active_portals:
                    u_p, v_p = env.raw_pairs[p_i]
                    hp = mdl.new_bool()
                    mdl.add_eq([(hp, 1), (hop_at[u_p], -1), (hop_at[v_p], -1)], 0)
                    mdl.add_ge([(pact[k + 1][p_i], 1), (pact[k][p_i], -1)], 0)
                    mdl.add_ge([(pact[k + 1][p_i], 1), (hp, -1)], 0)
                    mdl.add_le([(pact[k + 1][p_i], 1), (pact[k][p_i], -1), (hp, -1)], 0)
                    mdl.add_eq([(occ[k + 1][u_p], 1), (pact[k + 1][p_i], -1)], 0)
                    mdl.add_eq([(occ[k + 1][v_p], 1), (pact[k + 1][p_i], -1)], 0)

            has_b_team: list[list[int]] = []
            for t in range(env.num_teams):
                hbr = []
                for b_k in range(3):
                    cb = env.max_buff_cap[b_k]
                    if cb == 0 or k == 0:
                        hbr.append(c_zero)
                    else:
                        hb = mdl.new_bool()
                        mdl.add_ge([(buff[k][t][b_k], 1), (hb, -1)], 0)
                        mdl.add_le([(buff[k][t][b_k], 1), (hb, -cb)], 0)
                        hbr.append(hb)
                has_b_team.append(hbr)
            act_has_b = []
            for b_k in range(3):
                if env.max_buff_cap[b_k] == 0 or k == 0:
                    act_has_b.append(c_zero)
                else:
                    ahb = mdl.new_bool()
                    mdl.add_eq([(ahb, 1)], 0, enf_true=[idle_k])
                    for t in range(env.num_teams):
                        mdl.add_eq([(ahb, 1), (has_b_team[t][b_k], -1)], 0, enf_true=[act_t[t]])
                    act_has_b.append(ahb)

            max_ch_f = max((env.ch_00[v] for v in res_targets), default=0)
            ch_food = mdl.new_int(0, max_ch_f)
            mdl.add_ge([(ch_food, 1), *((res_at[v], -env.ch_11[v]) for v in res_targets)], 0)
            mdl.add_ge(
                [(ch_food, 1), *((res_at[v], -env.ch_00[v]) for v in res_targets), (has_bagua[k], max_ch_f), (act_has_b[1], max_ch_f)],
                0,
            )
            mdl.add_ge(
                [(ch_food, 1), *((res_at[v], -env.ch_10[v]) for v in res_targets), (act_has_b[1], max_ch_f)],
                0,
            )
            mdl.add_ge(
                [(ch_food, 1), *((res_at[v], -env.ch_01[v]) for v in res_targets), (has_bagua[k], max_ch_f)],
                0,
            )
            mdl.add_eq([(ch_food, 1), *((res_at[v], -env.ch_00[v]) for v in res_targets)], 0, enf_false=[has_bagua[k], act_has_b[1]])
            mdl.add_eq([(ch_food, 1), *((res_at[v], -env.ch_10[v]) for v in res_targets)], 0, enf_true=[has_bagua[k]], enf_false=[act_has_b[1]])
            mdl.add_eq([(ch_food, 1), *((res_at[v], -env.ch_01[v]) for v in res_targets)], 0, enf_false=[has_bagua[k]], enf_true=[act_has_b[1]])
            mdl.add_eq([(ch_food, 1), *((res_at[v], -env.ch_11[v]) for v in res_targets)], 0, enf_true=[has_bagua[k], act_has_b[1]])

            rf_bef = mdl.new_int(0, max(0, D - 1) * max(v for _, _, v in env.df_intervals))
            for dy in range(1, D + 1):
                mdl.add_eq([(rf_bef, 1), (cum_rf[dy - 1], -1)], 0, enf_true=[on_day[k][dy]])
            mdl.add_ge([(rf_bef, 1), (cum_net_food[k], 1), (move_food, -1), (ch_food, -1)], -int(s0.food))

            sub_camps = [v for v in res_targets if env.is_camp[v]]
            res_is_camp = c_zero
            camp_gain = c_zero
            if sub_camps:
                res_is_camp = mdl.new_bool()
                mdl.add_eq([(res_is_camp, 1), *((res_at[v], -1) for v in sub_camps)], 0)
                camp_gain = mdl.new_int(0, max(env.camp_food_by_day, default=0))
                mdl.add_eq([(camp_gain, 1)], 0, enf_false=[res_is_camp])
                for dy in range(1, D + 1):
                    mdl.add_eq([(camp_gain, 1)], env.camp_food_by_day[dy], enf_true=[res_is_camp, on_day[k][dy]])
            mdl.add_eq([(cum_net_food[k + 1], 1), (cum_net_food[k], -1), (camp_gain, -1), (move_food, 1), (ch_food, 1)], 0)

            sub_merch = [v for v in res_targets if env.is_merchant[v]]
            if sub_merch:
                rim = mdl.new_bool()
                mdl.add_eq([(rim, 1), *((res_at[v], -1) for v in sub_merch)], 0)
                res_is_merch_v.append(rim)
            else:
                res_is_merch_v.append(c_zero)

            if max_fly_sub > 0:
                mdl.add_ge([(scrolls[k], 1), (r_fly, -1)], 0)
                sc_vs = [v for v in res_targets if env.grants_scroll[v]]
                if not sc_vs:
                    mdl.add_eq([(scrolls[k + 1], 1), (scrolls[k], -1), (r_fly, 1)], 0)
                else:
                    rsc = mdl.new_bool()
                    mdl.add_eq([(rsc, 1), *((res_at[v], -1) for v in sc_vs)], 0)
                    mdl.add_min_const(scrolls[k + 1], [(scrolls[k], 1), (r_fly, -1), (rsc, 1)], 0, env.max_scrolls)

            max_se = max((env.res_base_exp[v] + env.res_wm_bonus[v] for v in res_targets), default=0)
            max_wmb = max((env.res_wm_bonus[v] for v in res_targets), default=0)
            step_map_e = mdl.new_int(0, max_se)
            mdl.add_le([(step_map_e, 1), *((res_at[v], -(env.res_base_exp[v] + env.res_wm_bonus[v])) for v in res_targets)], 0)
            mdl.add_le([(step_map_e, 1), *((res_at[v], -env.res_base_exp[v]) for v in res_targets), (act_has_b[2], -max_wmb)], 0)
            mdl.add_eq([(step_map_e, 1), *((res_at[v], -env.res_base_exp[v]) for v in res_targets)], 0, enf_false=[act_has_b[2]])
            mdl.add_eq([(step_map_e, 1), *((res_at[v], -(env.res_base_exp[v] + env.res_wm_bonus[v])) for v in res_targets)], 0, enf_true=[act_has_b[2]])
            mdl.add_eq([(cum_step_exp[k + 1], 1), (cum_step_exp[k], -1), (sc100, -100), (sc200, -200), (sbuy, -100), (step_map_e, -1)], 0)

            exp_aft = mdl.new_int(int(s0.exp), env.max_exp)
            mdl.add_eq([(exp_aft, 1), (exp_mid, -1), (step_map_e, -1)], 0)
            spawn_C = [c_zero]
            for t in range(1, env.num_teams):
                req_e = env.team_req_exp[t]
                if req_e <= int(s0.exp):
                    mdl.add_eq([(unlocked[k + 1][t], 1), (unlocked_mid[t], -1)], 0)
                    spawn_C.append(c_zero)
                    continue
                mdl.add_ge([(unlocked[k + 1][t], 1), (unlocked_mid[t], -1)], 0)
                mdl.add_ge([(exp_aft, 1)], req_e, enf_true=[unlocked[k + 1][t]])
                mdl.add_le([(exp_aft, 1)], req_e - 1, enf_false=[unlocked[k + 1][t]])
                spc = mdl.new_bool()
                mdl.add_eq([(spc, 1), (unlocked[k + 1][t], -1), (unlocked_mid[t], 1)], 0)
                spawn_C.append(spc)

            ap_req = mdl.new_bool()
            mdl.add_eq([(ap_req, 1), *((res_at[v], -env.ap_cost[v]) for v in res_targets)], 0)
            ap_sp = mdl.new_bool()
            mdl.add_le([(ap_sp, 1), (ap_req, -1)], 0)
            mdl.add_le([(ap_sp, 1), (act_has_b[0], 1)], 1)
            mdl.add_ge([(ap_sp, 1), (ap_req, -1), (act_has_b[0], 1)], 0)

            for t in range(env.num_teams):
                mdl.add_ge([(ap_mid[t], 1), ((ap_sp if env.swift_zero_ok else ap_req), -1)], 0, enf_true=[act_t[t]])
                ap_aft = mdl.new_int(0, env.max_ap)
                spc = spawn_C[t]
                mdl.add_eq([(ap_aft, 1)], 0, enf_false=[unlocked[k + 1][t]])
                mdl.add_eq([(ap_aft, 1)], env.spawn_ap, enf_true=[spc])
                mdl.add_min_const(ap_aft, [(ap_mid[t], 1), (ap_sp, -1), (res_is_camp, 1)], 0, env.max_ap, enf_true=[act_t[t]])
                mdl.add_eq([(ap_aft, 1), (ap_mid[t], -1)], 0, enf_true=[unlocked_mid[t]], enf_false=[act_t[t]])
                if k + 1 < K:
                    mdl.add_eq([(ap_before[k + 1][t], 1)], 0, enf_false=[unlocked[k + 1][t]])
                    mdl.add_min_const(ap_before[k + 1][t], [(ap_aft, 1), (day0_k[k + 1], env.daily_recovery), (day0_k[k], -env.daily_recovery)], 0, env.max_ap, enf_true=[unlocked[k + 1][t]])
                mdl.add_eq([*((at[k + 1][t][v], 1) for v in allowed_pos), (unlocked[k + 1][t], -1)], 0)
                for v in allowed_pos:
                    mdl.add_eq([(at[k + 1][t][v], 1), (at_mid[t][v], -1)], 0, enf_false=[act_t[t], spc])
                    mdl.add_eq([(at[k + 1][t][v], 1), (dst_k[v], -1)], 0, enf_true=[spc])
                    mdl.add_eq([(at[k + 1][t][v], 1), (dst_k[v], -1)], 0, enf_true=[act_t[t]], enf_false=[e_hop])
                    if v in hop_at:
                        mdl.add_eq([(at[k + 1][t][v], 1), (hop_at[env.portal_partner_idx[v]], -1)], 0, enf_true=[act_t[t], e_hop])
                    elif active_portals:
                        mdl.add_eq([(at[k + 1][t][v], 1)], 0, enf_true=[act_t[t], e_hop])

                sub_trials = [v for v in res_targets if env.is_trial[v]]
                if sub_trials:
                    mdl.add_eq([(trials[k + 1][t], 1), (trials[k][t], -1)], 0, enf_false=[act_t[t]])
                    mdl.add_eq([(trials[k + 1][t], 1), (trials[k][t], -1), *((res_at[v], -1) for v in sub_trials)], 0, enf_true=[act_t[t]])

                for b_k in range(3):
                    cb = env.max_buff_cap[b_k]
                    if cb == 0:
                        continue
                    wt_vs = [v for v in res_targets if env.wt_grant_kind[v] == b_k]
                    gk = mdl.new_int(0, cb)
                    mdl.add_eq([(gk, 1), *((res_at[v], -env.wt_grant_cnt[v]) for v in wt_vs)], 0)
                    mdl.add_eq([(buff[k + 1][t][b_k], 1), (buff[k][t][b_k], -1)], 0, enf_false=[act_t[t]])
                    mdl.add_eq([(buff[k + 1][t][b_k], 1), (buff[k][t][b_k], -1)], 0, enf_true=[act_t[t], e_none])
                    if env.grant_after_consume:
                        mdl.add_eq([(buff[k + 1][t][b_k], 1), (buff[k][t][b_k], -1), (has_b_team[t][b_k], 1), (gk, -1)], 0, enf_true=[act_t[t], e_res])
                    else:
                        ha = mdl.new_bool()
                        mdl.add_ge([(buff[k][t][b_k], 1), (gk, 1), (ha, -1)], 0)
                        mdl.add_le([(buff[k][t][b_k], 1), (gk, 1), (ha, -cb)], 0)
                        mdl.add_eq([(buff[k + 1][t][b_k], 1), (buff[k][t][b_k], -1), (gk, -1), (ha, 1)], 0, enf_true=[act_t[t], e_res])
                    if active_portals:
                        if env.portal_burns_buff:
                            mdl.add_eq([(buff[k + 1][t][b_k], 1), (buff[k][t][b_k], -1), (has_b_team[t][b_k], 1)], 0, enf_true=[act_t[t], e_hop])
                        else:
                            mdl.add_eq([(buff[k + 1][t][b_k], 1), (buff[k][t][b_k], -1)], 0, enf_true=[act_t[t], e_hop])

        for v in res_targets:
            mdl.add_exactly_one([res_at_grid[k][v] for k in range(K)])
        for k in range(K - 1):
            mdl.add_le([(is_idle_v[k], 1), (is_idle_v[k + 1], -1)], 0)

        for w_i, (d_lo, d_hi) in enumerate(env.cycle_windows):
            if env.c100 > 0:
                mdl.add_le([*((step_c100_w[k][w_i], 1) for k in range(K)), *((eod_c100[dy], 1) for dy in range(d_lo, d_hi + 1))], env.c100)
            if env.c200 > 0:
                mdl.add_le([*((step_c200_w[k][w_i], 1) for k in range(K)), *((eod_c200[dy], 1) for dy in range(d_lo, d_hi + 1))], env.c200)
        mdl.add_eq([*((bv, 1) for bv in step_buy_v), (eod_buy1, 1)], buy_units_total)

        pat_eod_v = [c_zero] * (D + 1)
        pat_pre_v = [c_zero] * K
        if any(env.is_merchant[v] for v in res_targets):
            by_pts: dict[int, list[int]] = {}
            for v in sorted(env.reach_all):
                if ((fixed_occ_mask >> v) & 1) and env.patrol_pts[v] > 0:
                    by_pts.setdefault(env.patrol_pts[v], []).append(v)
            p_tiers = [(pts, tuple(vs)) for pts, vs in sorted(by_pts.items(), reverse=True)]
            occ_sub_all = [v for v in range(N) if (fixed_occ_mask >> v) & 1]

            def _p_gain(pf: int, o_vec: Sequence[int], ev: int, kf: int) -> int:
                mdl.add_ge([*((o_vec[v], 1) for v in occ_sub_all), (pf, -env.patrol_min_occ)], 0)
                kp, _ = mdl.add_step_function(ev, int(s0.exp), env.max_exp, env.pg_intervals)
                tts = []
                for pv, vs_t in p_tiers:
                    tk = mdl.new_int(0, len(vs_t))
                    mdl.add_le([(tk, 1), *((o_vec[v], -1) for v in vs_t)], 0)
                    tts.append((tk, pv))
                mdl.add_le([*((tk, 1) for tk, _ in tts), (kp, -1)], 0)
                mdl.add_le([*((tk, 1) for tk, _ in tts), (pf, -env.max_k_pat)], 0)
                bp = mdl.new_int(0, env.max_patrol_single)
                mdl.add_eq([(bp, 1), *((tk, -pv) for tk, pv in tts)], 0)
                if not env.konoha_possible:
                    return bp
                max_pb = (env.max_patrol_single * env.konoha_pct) // 100 + 1
                rb = mdl.new_int(0, max_pb)
                mdl.add_le([(rb, 100), (bp, -env.konoha_pct)], 0)
                mdl.add_ge([(rb, 100), (bp, -env.konoha_pct)], -99)
                eb = mdl.new_int(0, max_pb)
                mdl.add_le([(eb, 1), (rb, -1)], 0)
                mdl.add_le([(eb, 1), (kf, -max_pb)], 0)
                mdl.add_ge([(eb, 1), (rb, -1), (kf, -max_pb)], -max_pb)
                tp = mdl.new_int(0, env.max_patrol_single)
                mdl.add_eq([(tp, 1), (bp, -1), (eb, -1)], 0)
                return tp

            pre_gains = []
            for k in range(K):
                pp = mdl.new_bool()
                mdl.add_le([(pp, 1), (res_is_merch_v[k], -1)], 0)
                pat_pre_v[k] = pp
                pre_gains.append(_p_gain(pp, occ[k], exp_mid_v[k], has_konoha[k]))

            cum_eod_p = [c_zero]
            for dy in range(1, D + 1):
                pe = mdl.new_bool()
                pat_eod_v[dy] = pe
                p_kds = []
                for k in range(K):
                    pkd = mdl.new_bool()
                    mdl.add_le([(pkd, 1), (pat_pre_v[k], -1)], 0)
                    mdl.add_le([(pkd, 1), (on_day[k][dy], -1)], 0)
                    mdl.add_ge([(pkd, 1), (pat_pre_v[k], -1), (on_day[k][dy], -1)], -1)
                    p_kds.append(pkd)
                mdl.add_le([(pe, 1), *((pkd, 1) for pkd in p_kds)], 1)
                o_dy = [c_zero] * N
                for v in occ_sub_all:
                    if v == env.start_idx:
                        o_dy[v] = c_one
                    else:
                        odv = mdl.new_bool()
                        for k in range(K + 1):
                            mdl.add_eq([(odv, 1), (occ[k][v], -1)], 0, enf_true=[eod_at[dy][k]])
                        o_dy[v] = odv
                k_dy = c_zero
                if env.konoha_possible:
                    k_dy = mdl.new_bool()
                    for k in range(K + 1):
                        mdl.add_eq([(k_dy, 1), (has_konoha[k], -1)], 0, enf_true=[eod_at[dy][k]])
                eg = _p_gain(pe, o_dy, exp_eod[dy], k_dy)
                cep = mdl.new_int(0, env.max_cpts)
                mdl.add_eq([(cep, 1), (cum_eod_p[dy - 1], -1), (eg, -1)], 0)
                cum_eod_p.append(cep)

            cum_pre_net = [c_zero]
            for k in range(K):
                ep_bef = mdl.new_int(0, env.max_cpts)
                for dy in range(1, D + 1):
                    mdl.add_eq([(ep_bef, 1), (cum_eod_p[dy - 1], -1)], 0, enf_true=[on_day[k][dy]])
                mdl.add_ge([(ep_bef, 1), (cum_pre_net[k], 1), (pre_gains[k], 1), (res_is_merch_v[k], -env.merchant_price)], -int(s0.conquest_points))
                npn = mdl.new_int(-env.max_cpts, env.max_cpts)
                mdl.add_eq([(npn, 1), (cum_pre_net[k], -1), (pre_gains[k], -1), (res_is_merch_v[k], env.merchant_price)], 0)
                cum_pre_net.append(npn)

        if require_bagua is True:
            mdl.add_eq([(has_bagua[K], 1)], 1)
        elif require_bagua is False:
            mdl.add_eq([(has_bagua[K], 1)], 0)
        if max_bagua_day is not None:
            mbd = int(max_bagua_day)
            if mbd >= D:
                mdl.add_eq([(has_bagua[K], 1)], 1)
            else:
                for k in range(K + 1):
                    mdl.add_eq([(has_bagua[k], 1)], 1, enf_true=[eod_at[mbd][k]])
        if min_bagua_day is not None:
            mnd = int(min_bagua_day)
            mdl.add_eq([(has_bagua[K], 1)], 1)
            if mnd > 1:
                pd = min(mnd - 1, D)
                for k in range(K + 1):
                    mdl.add_eq([(has_bagua[k], 1)], 0, enf_true=[eod_at[pd][k]])

        for u_c, v_c, bnd in sep_cuts:
            for k in range(K):
                mdl.add_ge([*((occ[k][z], 1) for z in bnd), (src_v[k][u_c], -1), (dest_v[k][v_c], -1), (rep_walk_v[k], -1), (rep_fly_v[k], -1)], -2)
        for u_c, v_c, k_req, blks in detour_cuts:
            for k in range(K):
                mdl.add_ge([(k_owned_v[k], 1), *((occ[k][z], k_req) for z in blks)], k_req, enf_true=[rep_walk_v[k], src_v[k][u_c], dest_v[k][v_c]])

        pure_exp_var = mdl.new_int(max(0, int(min_pure_exp)), env.max_exp)
        mdl.add_eq([(pure_exp_var, 1), (exp_eod[D], -1)], -env.purchase_exp)

        try:
            sol = mdl.solve([(pure_exp_var, 1)], max_seconds=rem_t, cp_workers=cp_workers, require_optimal=True)
        except ValueError:
            return ("INFEASIBLE", -1, None)
        except RuntimeError:
            return ("TIMEOUT", -1, None)
        assert sol is not None

        new_cut = False
        for k in range(K):
            rw, rf = sol[rep_walk_v[k]], sol[rep_fly_v[k]]
            if rw == 0 and rf == 0:
                continue
            u_i = next(v for v in allowed_pos if sol[src_v[k][v]] == 1)
            v_i = next(v for v in allowed_pos if sol[dest_v[k][v]] == 1)
            om = sum((1 << v) for v in range(N) if sol[occ[k][v]] == 1)
            reach = _owned_bfs_steps(u_i, om, env.adj)
            d_occ = bool((om >> v_i) & 1)
            if rf == 1:
                ok_c = (v_i in reach) if d_occ else any(nb in reach and ((om >> nb) & 1) for nb in env.adj[v_i])
                if not ok_c:
                    sep_cuts.add((u_i, v_i, _vertex_separator_cut(u_i, v_i, om, env.adj, d_occ)))
                    new_cut = True
            else:
                if d_occ:
                    kt = reach.get(v_i)
                elif ((om >> u_i) & 1) and (v_i in env.adj[u_i]):
                    kt = 0
                else:
                    cs = [reach[nb] for nb in env.adj[v_i] if nb in reach and ((om >> nb) & 1) and reach[nb] >= 1]
                    kt = min(cs) if cs else None
                if kt is None:
                    sep_cuts.add((u_i, v_i, _vertex_separator_cut(u_i, v_i, om, env.adj, d_occ)))
                    new_cut = True
                elif sol[k_owned_v[k]] < kt:
                    blks = tuple(
                        sorted(
                            z
                            for z in env.comp_members[env.comp_id[u_i]]
                            if not ((om >> z) & 1)
                            and (z != v_i or env.is_reusable[v_i])
                            and env.hex_dist[u_i][z] + env.hex_dist[z][v_i] <= kt
                        )
                    )
                    detour_cuts.add((u_i, v_i, kt, blks))
                    new_cut = True
        if new_cut:
            continue

        if sum(sol[is_idle_v[k]] for k in range(K)) == 0 and active_portals:
            K += 4
            continue

        steps_by_d: dict[int, list[int]] = {dy: [] for dy in range(1, D + 1)}
        for k in range(K):
            if sol[is_idle_v[k]] == 0:
                steps_by_d[int(sol[day0_k[k]]) + 1].append(k)

        lines: list[str] = []
        cur_sel = 0
        occ_tr = {env.walkable_tids[env.start_idx]}
        for dy in range(1, D + 1):
            lines.append(f"Day{dy}")
            for k in steps_by_d[dy]:
                c100_c, c200_c, buy_c = sol[step_c100_v[k]], sol[step_c200_v[k]], sol[step_buy_v[k]]
                if buy_c > 0 or c100_c > 0 or c200_c > 0:
                    anc_t = next(t for t in range(env.num_teams) if sol[anchor_A_v[k][t]] == 1)
                    if cur_sel != anc_t:
                        lines.append(f"SELECT_TEAM T{anc_t}")
                        cur_sel = anc_t
                    if buy_c > 0:
                        lines.append(f"BUY_LEVEL T{anc_t} {buy_c * 100}")
                    for _ in range(c200_c):
                        lines.append("CLAIM_WEEKLY 200")
                    for _ in range(c100_c):
                        lines.append("CLAIM_WEEKLY 100")
                if sol[pat_pre_v[k]] == 1:
                    lines.append("PATROL")
                t_act = next(t for t in range(env.num_teams) if sol[act_team_v[k][t]] == 1)
                u_i = next(v for v in allowed_pos if sol[src_v[k][v]] == 1)
                v_i = next(v for v in allowed_pos if sol[dest_v[k][v]] == 1)
                u_tid, v_tid = env.walkable_tids[u_i], env.walkable_tids[v_i]
                hm = sol[rep_walk_v[k]] == 1 or sol[rep_fly_v[k]] == 1
                he = sol[eff_hop_v[k]] == 1 or sol[eff_res_v[k]] == 1
                if (hm or he) and cur_sel != t_act:
                    lines.append(f"SELECT_TEAM T{t_act}")
                    cur_sel = t_act
                if sol[rep_walk_v[k]] == 1:
                    is_ce = (u_tid in occ_tr) and (v_tid not in occ_tr) and (v_i in env.adj[u_i])
                    fam_s = MovementFamily.CONTINUOUS_EXPANSION.value if is_ce else MovementFamily.OWN_TERRITORY_MOVE.value
                    lines.append(f"MOVE T{t_act} {v_tid} {fam_s}")
                elif sol[rep_fly_v[k]] == 1:
                    lines.append(f"SCROLL_TELEPORT T{t_act} {v_tid} {MovementFamily.FLYING_RAIJIN.value}")
                if sol[eff_hop_v[k]] == 1:
                    w_tid = env.walkable_tids[env.portal_partner_idx[v_i]]
                    lines.append(f"TELEPORT T{t_act} {w_tid} {MovementFamily.FIXED_TELEPORT.value}")
                    if env.portal_act_near:
                        occ_tr.add(v_tid)
                    if env.portal_act_remote:
                        occ_tr.add(w_tid)
                elif sol[eff_res_v[k]] == 1:
                    tt = env.t_type[v_i]
                    cs = "TRADE" if tt == 302 else "TRAIN" if tt == TRAINING_TILE_TYPE else "OCCUPY"
                    lines.append(f"{cs} T{t_act} {v_tid}")
                    occ_tr.add(v_tid)
            if dy == 1 and sol[eod_buy1] > 0:
                lines.append(f"BUY_LEVEL T{cur_sel} {sol[eod_buy1] * 100}")
            for _ in range(sol[eod_c200[dy]]):
                lines.append("CLAIM_WEEKLY 200")
            for _ in range(sol[eod_c100[dy]]):
                lines.append("CLAIM_WEEKLY 100")
            if sol[pat_eod_v[dy]] == 1:
                lines.append("PATROL")
            lines.append("END_DAY")
        return ("OPTIMAL", int(sol[pure_exp_var]), tuple(lines))


def solve_exact_oracle(
    eng: RulesEngine,
    *,
    purchase_exp: int = 0,
    max_seconds: float = 12.0,
    cp_workers: int | None = None,
    require_bagua: bool | None = None,
    max_bagua_day: int | None = None,
    min_bagua_day: int | None = None,
    polish_food: bool = True,
    prefer_cpsat: bool = True,
) -> OracleResult:
    """Prove 0-gap mathematically `OPTIMAL` `pure_exp` and verify via `RulesEngine`."""
    t_start = time.perf_counter()
    workers = _resolve_workers(cp_workers)
    if purchase_exp < 0 or purchase_exp % 100 != 0:
        raise ValueError(f"purchase_exp must be a non-negative multiple of 100, got {purchase_exp}")

    env = _build_oracle_env(eng, purchase_exp)
    if require_bagua is True and not env.bagua_possible:
        raise ValueError("require_bagua=True is infeasible: map lacks sufficient Bagua badges")
    if max_bagua_day is not None and not env.bagua_possible:
        raise ValueError("max_bagua_day is infeasible: map lacks sufficient Bagua badges")
    if min_bagua_day is not None and not env.bagua_possible:
        raise ValueError("min_bagua_day is infeasible: map lacks sufficient Bagua badges")

    helpers = _make_sim_helpers(env)
    benders_cuts: list[tuple[int, int]] = []
    best_lines: tuple[str, ...] | None = None
    best_pure_exp = -1
    best_food = -1
    global_ub_cap: int | None = None

    while True:
        rem = max_seconds - (time.perf_counter() - t_start)
        if rem <= 0.0:
            raise RuntimeError(
                f"Oracle failed to prove OPTIMAL within {max_seconds:.2f}s "
                f"(best_lb={best_pure_exp}, ub={global_ub_cap})"
            )

        ub_master, opt_occ, opt_wm, opt_sup = _solve_master_cpsat(
            env,
            require_bagua=require_bagua,
            max_bagua_day=max_bagua_day,
            min_bagua_day=min_bagua_day,
            benders_cuts=benders_cuts,
            global_ub_cap=global_ub_cap,
            max_seconds=min(rem, max(1.0, 0.4 * rem)),
            cp_workers=workers,
            prefer_cpsat=prefer_cpsat,
        )
        global_ub_cap = ub_master if global_ub_cap is None else min(global_ub_cap, ub_master)

        if best_lines is not None and best_pure_exp == global_ub_cap:
            break

        # Master-guided multi-width beam search toward `(opt_occ, opt_wm, opt_sup)`
        for bw, frac, md in ((56, 0.28, 0), (48, 0.24, 1), (48, 0.24, 2)):
            rem_now = max_seconds - (time.perf_counter() - t_start)
            if rem_now <= 0.05:
                break
            cand_st = _run_guided_beam_search(
                env,
                helpers,
                opt_occ=opt_occ,
                opt_wm=opt_wm,
                opt_sup=opt_sup,
                target_ub=global_ub_cap,
                require_bagua=require_bagua,
                max_bagua_day=max_bagua_day,
                min_bagua_day=min_bagua_day,
                beam_width=bw,
                deadline=time.perf_counter() + min(2.8, frac * rem_now),
                mode=md,
            )
            if cand_st is not None and (cand_st.pure_exp, cand_st.food) > (best_pure_exp, best_food):
                best_pure_exp = cand_st.pure_exp
                best_food = cand_st.food
                best_lines = cand_st.lines
                if best_pure_exp == global_ub_cap:
                    break

        if best_lines is not None and best_pure_exp == global_ub_cap:
            break

        # Exact Fixed-Subset CP-SAT evaluation of `opt_occ` (`status == OPTIMAL / INFEASIBLE`)
        rem_sub = max_seconds - (time.perf_counter() - t_start)
        if rem_sub <= 0.05:
            raise RuntimeError(
                f"CP-SAT failed to prove OPTIMAL within {max_seconds:.2f}s "
                f"(best_lb={best_pure_exp} < ub={global_ub_cap})"
            )
        st_code, z_sub, sub_lines = _solve_fixed_subset_cpsat(
            env,
            opt_occ,
            min_pure_exp=max(0, best_pure_exp + 1) if best_lines is not None else 0,
            require_bagua=require_bagua,
            max_bagua_day=max_bagua_day,
            min_bagua_day=min_bagua_day,
            max_seconds=min(rem_sub, max(1.2, 0.55 * rem_sub)),
            cp_workers=workers,
            prefer_cpsat=prefer_cpsat,
        )
        if st_code == "TIMEOUT":
            raise RuntimeError(
                f"CP-SAT failed to prove OPTIMAL within {max_seconds:.2f}s "
                f"(subset verification timed out at lb={best_pure_exp}, ub={global_ub_cap})"
            )
        if st_code == "OPTIMAL" and sub_lines is not None:
            st_rep, _, _ = replay_oracle_route(eng, sub_lines, purchase_exp=purchase_exp)
            if (st_rep.pure_exp, st_rep.food) > (best_pure_exp, best_food):
                best_pure_exp = int(st_rep.pure_exp)
                best_food = int(st_rep.food)
                best_lines = sub_lines
            if z_sub >= global_ub_cap:
                break
            benders_cuts.append((opt_occ, z_sub))
        else:
            # Proven `INFEASIBLE` at `>= best_pure_exp + 1` (or `>= 0` if no incumbent yet)
            cap_proven = best_pure_exp if best_lines is not None else -1
            if cap_proven < 0:
                benders_cuts.append((opt_occ, -1))
            else:
                benders_cuts.append((opt_occ, cap_proven))

    if best_lines is None:
        raise ValueError("Scenario has no feasible route under given constraints")

    # Optional secondary food polish at fixed `pure_exp == best_pure_exp`
    if polish_food:
        rem_pol = min(0.6, 0.25 * max(0.0, max_seconds - (time.perf_counter() - t_start)))
        if rem_pol >= 0.12:
            pol_st = _run_guided_beam_search(
                env,
                helpers,
                opt_occ=opt_occ,
                opt_wm=opt_wm,
                opt_sup=opt_sup,
                target_ub=best_pure_exp,
                require_bagua=require_bagua,
                max_bagua_day=max_bagua_day,
                min_bagua_day=min_bagua_day,
                beam_width=80,
                deadline=time.perf_counter() + rem_pol,
                prioritize_food=True,
            )
            if pol_st is not None and pol_st.pure_exp == best_pure_exp and pol_st.food > best_food:
                best_lines = pol_st.lines
                best_food = pol_st.food

    final_state, actions_tuple, summary = replay_oracle_route(
        eng,
        best_lines,
        purchase_exp=purchase_exp,
    )
    if final_state.pure_exp != global_ub_cap:
        raise AssertionError(
            f"Oracle internal mismatch: proven_optimal={global_ub_cap} vs "
            f"replayed pure_exp={final_state.pure_exp}"
        )

    elapsed = time.perf_counter() - t_start
    return OracleResult(
        optimal_pure_exp=int(final_state.pure_exp),
        optimal_food_left=int(final_state.food),
        actions=actions_tuple,
        route_lines=best_lines,
        solve_seconds=elapsed,
        replay_summary=summary,
    )


__all__ = [
    "OracleResult",
    "build_synthetic_engine",
    "replay_oracle_route",
    "solve_exact_oracle",
]
