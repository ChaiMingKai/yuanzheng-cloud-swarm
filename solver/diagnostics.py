"""Two-Stage Live-Server Protocol & <5s 5-Light Component Leak Dashboard (P3).

100% map-agnostic and zero-seed. Never modifies sealed engine or season_data files.

Provides:
  1. Two-Stage Live-Server Protocol:
     - `LiveSeasonConfig`, `load_live_season_overrides`, `build_tower_agnostic_prefix_filter`
     - Stage-A (`pre_watchtower_mode`): validates SERVER_DYNAMIC fields, emits explicit
       `SERVER_DYNAMIC_UNVERIFIED` warnings, filters tower-agnostic openings up to watchtower revelation.
     - Stage-B (`post_watchtower_resolve`): cleanly applies live `WatchtowerResult` & Day-1
       parameters to fresh `ExpeditionData`, `RulesEngine`, and `MapModel`.
  2. `<5s` 5-Light Component Leak Dashboard + Certified Sanity UB (`run_leak_diagnostics`):
     - Certified Sanity Ceiling via Wong Dual Ascent (strictly `sanity_ub_only: True`,
       NO Big-M LP bug, explicit irreducible coupling gap warning).
     - 5 actionable component red lights: `s3_camps`, `negative_ev_excursions`,
       `wm_vs_drain_aware_dp`, `pre_bagua_tax`, `horizon_and_budget`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from collections import Counter, defaultdict, deque
import copy
from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import (
    Action,
    ActionKind,
    FixedTeleportPolicy,
    MovementFamily,
    POLICY_OPTIMISTIC_100,
    RulePolicy,
    RulesEngine,
)
from rules_engine import movement as _mv_mod
from solver.core.ledger import _season_stage_cutoffs, _tile_post_bagua_cost_and_exp
from solver.core.model import MapModel
from rules_engine.season_adapter import (
    apply_buy_level,
    detect_route_weekly_plan,
    load_season_expedition_data,
    parse_txt_route_actions,
    season_rule_policy,
)

VALID_BUFF_TYPES = ("战勋", "兵粮", "迅疾")
BUFF_EN_MAP = {"战勋": "war_merit", "兵粮": "supply", "迅疾": "swift"}
_USER_PLAYABLE_RE = re.compile(r"USER_CONFIRMED_(\d+)_PLAYABLE_DAYS")


@dataclass
class LiveSeasonConfig:
    """Validated live-server Day-1 & Watchtower parameter bundle."""

    season_id: int
    start_grid: int | None = None
    playable_days: int | None = None
    calendar_window_days: int | None = None
    fixed_teleport_activates_near: bool | None = None
    fixed_teleport_activates_remote: bool | None = None
    camp_stages: list[dict[str, Any]] | None = None
    watchtower_overrides: dict[int, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    server_dynamic_verified: bool = False
    source_path: str | None = None
    starting_food: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "season_id": self.season_id,
            "start_grid": self.start_grid,
            "starting_food": self.starting_food,
            "playable_days": self.playable_days,
            "calendar_window_days": self.calendar_window_days,
            "fixed_teleport_activates_near": self.fixed_teleport_activates_near,
            "fixed_teleport_activates_remote": self.fixed_teleport_activates_remote,
            "camp_stages": self.camp_stages,
            "watchtower_overrides": {str(k): v for k, v in sorted(self.watchtower_overrides.items())},
            "warnings": list(self.warnings),
            "server_dynamic_verified": self.server_dynamic_verified,
            "source_path": self.source_path,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LiveSeasonConfig":
        raw_wt = payload.get("watchtower_overrides") or {}
        wt_norm: dict[int, dict[str, Any]] = {}
        for k, v in raw_wt.items():
            tid = int(k)
            if isinstance(v, str):
                wt_norm[tid] = {"buff_type": v}
            else:
                wt_norm[tid] = dict(v)
        return cls(
            season_id=int(payload["season_id"]),
            starting_food=payload.get("starting_food"),
            start_grid=int(payload["start_grid"]) if payload.get("start_grid") is not None else None,
            playable_days=int(payload["playable_days"]) if payload.get("playable_days") is not None else None,
            calendar_window_days=(
                int(payload["calendar_window_days"]) if payload.get("calendar_window_days") is not None else None
            ),
            fixed_teleport_activates_near=payload.get("fixed_teleport_activates_near"),
            fixed_teleport_activates_remote=payload.get("fixed_teleport_activates_remote"),
            camp_stages=payload.get("camp_stages"),
            watchtower_overrides=wt_norm,
            warnings=list(payload.get("warnings") or []),
            server_dynamic_verified=bool(payload.get("server_dynamic_verified", False)),
            source_path=payload.get("source_path"),
        )


def _load_status_json(season_id: int, status_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(status_path) if status_path is not None else (
        ROOT / "season_data" / f"s{season_id}" / f"S{season_id}_STATUS.json"
    )
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def load_live_season_overrides(
    season_id: int,
    config_path: str | Path | None = None,
    *,
    status_path: str | Path | None = None,
) -> LiveSeasonConfig:
    """Load Day-1 live parameters and validate all SERVER_DYNAMIC fields."""
    data = load_season_expedition_data(season_id)
    calendar_days = int(data.season["duration_days"])
    status_doc = _load_status_json(season_id, status_path=status_path)
    sd_fields = status_doc.get("server_dynamic_fields") or {}

    raw_cfg: dict[str, Any] = {}
    src_str = None
    if config_path is not None:
        cp = Path(config_path)
        src_str = str(cp)
        raw_cfg = json.loads(cp.read_text(encoding="utf-8"))

    cfg = LiveSeasonConfig.from_dict({
        "season_id": season_id,
        **raw_cfg,
        "calendar_window_days": raw_cfg.get("calendar_window_days", calendar_days),
        "source_path": src_str,
    })

    # Resolve confirmed playable_days from config or S{id}_STATUS.json
    playable_confirmed = raw_cfg.get("playable_days") is not None
    if cfg.playable_days is None:
        raw_sd_pd = sd_fields.get("playable_days")
        if isinstance(raw_sd_pd, int) and raw_sd_pd > 0:
            cfg.playable_days = int(raw_sd_pd)
            playable_confirmed = True
        else:
            for val in sd_fields.values():
                m = _USER_PLAYABLE_RE.search(str(val))
                if m:
                    cfg.playable_days = int(m.group(1))
                    playable_confirmed = True
                    break
    if cfg.playable_days is None:
        cfg.playable_days = calendar_days

    # Validate watchtower overrides schema
    all_wts = sorted(data.watchtower_by_tile.keys())
    for tid, spec in cfg.watchtower_overrides.items():
        if tid not in data.watchtower_by_tile:
            raise ValueError(f"Watchtower override tile_id={tid} is not a watchtower on S{season_id}")
        bt = spec.get("buff_type")
        if bt not in VALID_BUFF_TYPES:
            raise ValueError(f"Invalid buff_type={bt!r} for watchtower {tid}; expected one of {VALID_BUFF_TYPES}")
        if spec.get("charges") is not None and int(spec["charges"]) <= 0:
            raise ValueError(f"Watchtower {tid} charges must be positive, got {spec['charges']}")

    # Check SERVER_DYNAMIC status across static tables & S{id}_STATUS.json
    warnings: list[str] = []
    wt_status_str = str(data.strategic_buffs.get("v12_tower_buff_map", {}).get("status", ""))
    wt_has_unverified_static = ("SERVER_DYNAMIC" in wt_status_str or "FALLBACK" in wt_status_str) or any(
        "SERVER_DYNAMIC" in str(m.get("source_status", "")) or "FALLBACK" in str(m.get("source_status", ""))
        for m in data.strategic_buffs.get("v12_tower_buff_map", {}).get("mapping", [])
    )

    if cfg.start_grid is None and (
        "start_grid" in sd_fields or (config_path is not None and "start_grid" not in raw_cfg)
    ):
        warnings.append(
            f"SERVER_DYNAMIC_UNVERIFIED: start_grid not supplied for S{season_id} "
            f"(static default={data.levels['initial_state_day1']['team1_start_tile']} may differ on live server)"
        )

    missing_wts = [w for w in all_wts if w not in cfg.watchtower_overrides]
    if missing_wts and (
        "watchtower_strategic_gain" in sd_fields
        or wt_has_unverified_static
        or (config_path is not None and len(cfg.watchtower_overrides) < len(all_wts))
    ):
        warnings.append(
            f"SERVER_DYNAMIC_UNVERIFIED: watchtower_overrides missing {len(missing_wts)}/{len(all_wts)} "
            f"towers on S{season_id} (tiles={missing_wts})"
        )

    if not playable_confirmed and (
        any("playable_days" in k for k in sd_fields)
        or (config_path is not None and "playable_days" not in raw_cfg)
    ):
        warnings.append(
            f"SERVER_DYNAMIC_UNVERIFIED: playable_days not explicitly verified for S{season_id} "
            f"(defaulting to calendar_window_days={calendar_days})"
        )

    if cfg.playable_days != cfg.calendar_window_days:
        warnings.append(
            f"HORIZON_MISMATCH: S{season_id} playable_days={cfg.playable_days} "
            f"differs from calendar_window_days={cfg.calendar_window_days} (do NOT optimize phantom settlement days)"
        )

    if cfg.camp_stages is None and "camp_food_stage_selection" in sd_fields:
        warnings.append(
            f"SERVER_DYNAMIC_UNVERIFIED: camp_stages not overridden for S{season_id} "
            f"(using archive schedule)"
        )

    cfg.warnings = warnings
    cfg.server_dynamic_verified = not any(w.startswith("SERVER_DYNAMIC_UNVERIFIED") for w in warnings)
    return cfg


def _build_live_engine(
    season_id: int,
    cfg: LiveSeasonConfig | None = None,
    *,
    playable_days_override: int | None = None,
    start_grid_override: int | None = None,
    weekly_plan=POLICY_OPTIMISTIC_100,
) -> RulesEngine:
    """Build a fresh RulesEngine with live overrides cleanly applied (never mutates sealed files)."""
    if hasattr(_mv_mod, "_REACHABLE_CACHE"):
        _mv_mod._REACHABLE_CACHE.clear()

    sg = start_grid_override if start_grid_override is not None else (cfg.start_grid if cfg else None)
    tower_map = (
        {tid: spec["buff_type"] for tid, spec in cfg.watchtower_overrides.items()}
        if (cfg and cfg.watchtower_overrides) else None
    )
    data = load_season_expedition_data(season_id, start_grid_override=sg, tower_buff_override=tower_map)
    data = copy.deepcopy(data)
    if cfg and cfg.starting_food is not None:
        data.levels["initial_state_day1"]["starting_food"]["value"] = cfg.starting_food
    calendar_days = int(data.season["duration_days"])

    pdays = playable_days_override if playable_days_override is not None else (cfg.playable_days if cfg else None)
    if pdays is not None:
        data.season["duration_days"] = int(pdays)

    if cfg and cfg.watchtower_overrides:
        wm_pct = None
        for w in data.watchtowers["watchtowers"]:
            tid = int(w["tile_id"])
            if tid in cfg.watchtower_overrides:
                spec = cfg.watchtower_overrides[tid]
                w["strategic_gain_name"] = spec["buff_type"]
                if spec.get("charges") is not None:
                    w["strategic_gain_steps"] = int(spec["charges"])
                w["strategic_gain_status"] = "LIVE_WATCHTOWER_OVERRIDE"
                if spec["buff_type"] == "战勋" and spec.get("pct") is not None:
                    wm_pct = int(spec["pct"])
        for m in data.strategic_buffs["v12_tower_buff_map"]["mapping"]:
            tid = int(m["tile_id"])
            if tid in cfg.watchtower_overrides:
                spec = cfg.watchtower_overrides[tid]
                bt = spec["buff_type"]
                m["buff"] = bt
                m["buff_en"] = BUFF_EN_MAP[bt]
                if spec.get("charges") is not None:
                    m["count"] = int(spec["charges"])
                m["source_status"] = "LIVE_WATCHTOWER_OVERRIDE"
        data.strategic_buffs["v12_tower_buff_map"]["status"] = "LIVE_WATCHTOWER_OVERRIDE"
        if wm_pct is not None:
            data.strategic_buffs["v12_war_merit_scope"]["value_percent"] = wm_pct
            data.strategic_buffs["types"]["战勋"]["effect"] = f"Rank EXP +{wm_pct}%"
        for attr in ("strategic_buff_by_tile", "watchtower_by_tile"):
            data.__dict__.pop(attr, None)

    if cfg and cfg.camp_stages:
        stages = copy.deepcopy(cfg.camp_stages)
        for c in data.food_tents["camps"]:
            c["food_by_season_stage"] = copy.deepcopy(stages)
        data.season_schedule["camp_food_stages"] = copy.deepcopy(stages)
        if isinstance(data.v10.get("blocks", {}).get("camp"), dict):
            data.v10["blocks"]["camp"].setdefault("food_by_season_stage", {})["stages"] = copy.deepcopy(stages)
        data.__dict__.pop("camp_by_tile", None)

    pol, _ = season_rule_policy(season_id)
    if cfg and (
        cfg.fixed_teleport_activates_near is not None
        or cfg.fixed_teleport_activates_remote is not None
    ):
        fp = pol.fixed_teleport
        pol = RulePolicy(
            fixed_teleport=FixedTeleportPolicy(
                first_use=fp.first_use,
                activates_near_endpoint_as_occupied=(
                    cfg.fixed_teleport_activates_near
                    if cfg.fixed_teleport_activates_near is not None
                    else fp.activates_near_endpoint_as_occupied
                ),
                activates_remote_endpoint_as_occupied=(
                    cfg.fixed_teleport_activates_remote
                    if cfg.fixed_teleport_activates_remote is not None
                    else fp.activates_remote_endpoint_as_occupied
                ),
                remote_endpoint_rank_exp=fp.remote_endpoint_rank_exp,
                strategic_buff_counts_consumed=fp.strategic_buff_counts_consumed,
                action_cost_after_activation=fp.action_cost_after_activation,
                confidence="LIVE_OVERRIDE",
            ),
            swift_zero=pol.swift_zero,
            buff_acquisition_order=pol.buff_acquisition_order,
            trade_releveling=pol.trade_releveling,
        )
    eng = RulesEngine(data, policy=pol, weekly_plan=weekly_plan)
    eng.playable_days = int(eng.season_days)  # type: ignore[attr-defined]
    eng.calendar_window_days = int(
        cfg.calendar_window_days if (cfg and cfg.calendar_window_days is not None) else calendar_days
    )  # type: ignore[attr-defined]
    return eng


def _build_map_model_from_engine(
    eng: RulesEngine,
    season_id: int,
    purchase_exp: int = 19000,
    calendar_window_days: int | None = None,
    *,
    start_grid_override: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
    compute_supply_chains: bool = True,
) -> MapModel:
    """Construct a complete `MapModel` backed by a live overridden `RulesEngine`."""
    mm = MapModel.__new__(MapModel)
    mm.season_id = season_id
    mm.purchase_exp = purchase_exp
    mm.start_grid_override = start_grid_override
    mm.tower_buff_override = dict(tower_buff_override) if tower_buff_override else None
    mm.eng = eng
    mm.d = eng.data
    mm.mg = eng.movement_graph
    mm.s0 = eng.initial_state()
    mm.start_tile = mm.s0.teams[0].tile_id
    mm.start_comp = mm.mg.component_of[mm.start_tile]
    mm.playable_days = int(getattr(eng, "playable_days", eng.season_days))
    mm.calendar_window_days = int(
        calendar_window_days if calendar_window_days is not None else getattr(eng, "calendar_window_days", eng.season_days)
    )
    mm.season_days = mm.playable_days
    mm.wm_pct = int(eng._war_merit_percent)

    mm.G = nx.Graph()
    mm.post_cost, mm.pre_tax, mm.base_exp, mm.supply_save, mm.wm_bonus, mm.ev_ratio = {}, {}, {}, {}, {}, {}
    pct = eng._war_merit_percent
    for tid, t in mm.d.tiles.items():
        if not t.walkable:
            continue
        pc, pt, ex, ss = _tile_post_bagua_cost_and_exp(eng, t)
        mm.post_cost[tid], mm.pre_tax[tid], mm.base_exp[tid], mm.supply_save[tid] = pc, pt, ex, ss
        mm.wm_bonus[tid] = (ex * pct) // 100
        mm.ev_ratio[tid] = (ex / pc) if pc > 0 else 0.0
        mm.G.add_node(tid, type=t.type, level=t.level, comp=mm.mg.component_of[tid])
        for nb in t.normal_neighbors_walkable:
            if nb in mm.d.tiles and mm.d.tiles[nb].walkable:
                mm.G.add_edge(tid, nb)

    mm.comp_nodes = defaultdict(set)
    for u in mm.G.nodes:
        mm.comp_nodes[mm.mg.component_of[u]].add(u)
    mm.remote_comps = sorted(c for c in mm.comp_nodes if c != mm.start_comp)

    theme1 = set(mm.d.medals["themes"]["1"]["badge_ids"])
    mm.badges = sorted(tid for tid, m in mm.d.medal_by_tile.items() if m.get("badge_id") in theme1)
    mm.badge_set = set(mm.badges)
    mm.bosses = sorted(mm.d.boss_by_tile.keys())
    mm.badge_bosses = sorted(u for u in mm.bosses if u in mm.badge_set)
    mm.scroll_bosses = sorted(u for u, b in mm.d.boss_by_tile.items() if b.get("grants_teleport_scroll"))
    mm.trainings = sorted(u for u in mm.G.nodes if mm.d.tiles[u].type == 901)
    mm.camps = sorted(mm.d.camp_by_tile.keys())
    mm.camp_stages = _season_stage_cutoffs(eng)
    mm.s1_end = mm.camp_stages[0][2]
    mm.s2_end = mm.camp_stages[1][2] if len(mm.camp_stages) > 1 else mm.s1_end
    mm.s3_end = mm.camp_stages[2][2] if len(mm.camp_stages) > 2 else mm.season_days

    mm.swift_towers, mm.supply_towers, mm.wm_towers = [], [], []
    for tid in sorted(mm.d.watchtower_by_tile):
        sb = mm.d.strategic_buff_for_tile(tid)
        if sb["buff"] == "迅疾":
            mm.swift_towers.append((tid, int(sb["count"])))
        elif sb["buff"] == "兵粮":
            mm.supply_towers.append((tid, int(sb["count"])))
        elif sb["buff"] == "战勋":
            mm.wm_towers.append((tid, int(sb["count"])))

    mm.portals = dict(mm.d.teleport_map)
    mm.portal_pairs = sorted({(min(a, b), max(a, b)) for a, b in mm.portals.items()})
    mm.intra_portals = [(a, b) for a, b in mm.portal_pairs if mm.mg.component_of[a] == mm.mg.component_of[b]]
    mm.inter_portals = [(a, b) for a, b in mm.portal_pairs if mm.mg.component_of[a] != mm.mg.component_of[b]]
    mm.merchants = sorted(u for u in mm.G.nodes if mm.d.tiles[u].type == 302)
    mm.deg1_leaves = sorted(u for u in mm.G.nodes if mm.G.degree(u) == 1)
    mm.wm_super_targets = sorted(set(mm.trainings) | set(mm.bosses), key=lambda u: (-mm.wm_bonus[u], u))
    mm.supply_best_chains = {}
    mm.supply_reserved_tiles = set()
    if compute_supply_chains:
        for wt, k in mm.supply_towers:
            ch = mm._precompute_best_supply_path(wt, k)
            mm.supply_best_chains[wt] = ch
            mm.supply_reserved_tiles.update(ch)
    mm.max_normal_wm = max((mm.wm_bonus[u] for u in mm.G.nodes if mm.d.tiles[u].type == 201), default=0)
    mm.marginal_ev_cutoff = mm._estimate_marginal_ev_cutoff()
    mm._bfs_cache = {}
    return mm


def build_tower_agnostic_prefix_filter(
    mm_or_data: Any,
    live_cfg: LiveSeasonConfig | None = None,
) -> dict[str, Any]:
    """Filter openings/prefixes so Stage-A never commits to unverified watchtower buffs."""
    data = mm_or_data.d if hasattr(mm_or_data, "d") else mm_or_data
    all_wts = set(data.watchtower_by_tile.keys())
    verified_wts = set(live_cfg.watchtower_overrides.keys()) if live_cfg else set()
    if live_cfg is not None and live_cfg.server_dynamic_verified:
        unverified = set()
    else:
        unverified = all_wts - verified_wts

    def accepts_opening(candidate: Any) -> bool:
        if not unverified:
            return True
        if hasattr(candidate, "wm_indices"):
            return len(candidate.wm_indices) == 0
        if isinstance(candidate, tuple) and len(candidate) >= 2:
            sim, meta = candidate[0], candidate[1]
            if isinstance(meta, dict) and any(tag in str(meta.get("variant", "")) for tag in ("wm1", "wm2")):
                return False
            if hasattr(sim, "s"):
                return not bool(set(sim.s.occupied_tiles) & unverified)
        if isinstance(candidate, dict):
            if any(tag in str(candidate.get("variant", candidate.get("opening", ""))) for tag in ("wm1", "wm2")):
                return False
            return True
        if hasattr(candidate, "s"):
            return not bool(set(candidate.s.occupied_tiles) & unverified)
        return True

    def truncate_to_pre_watchtower_prefix(lines: list[str]) -> list[str]:
        if not unverified:
            return list(lines)
        out: list[str] = []
        for raw in lines:
            parts = raw.strip().split()
            if len(parts) >= 3 and parts[0] == "OCCUPY" and int(parts[2]) in unverified:
                break
            out.append(raw)
        return out

    return {
        "all_watchtowers": sorted(all_wts),
        "verified_watchtowers": sorted(verified_wts),
        "unverified_watchtowers": sorted(unverified),
        "is_tower_agnostic_required": bool(unverified),
        "accepts_opening": accepts_opening,
        "truncate_to_pre_watchtower_prefix": truncate_to_pre_watchtower_prefix,
    }


def pre_watchtower_mode(
    season_id: int,
    live_cfg: LiveSeasonConfig | None = None,
    *,
    config_path: str | Path | None = None,
    openings: list[Any] | None = None,
) -> dict[str, Any]:
    """Stage-A live protocol: validate Day-1 overrides & select tower-agnostic prefix/scouts."""
    cfg = live_cfg or load_live_season_overrides(season_id, config_path=config_path)
    eng = _build_live_engine(season_id, cfg)
    start = eng.initial_state().teams[0].tile_id
    G_por = _build_walk_graph(eng, include_portals=True)
    d_start = nx.single_source_shortest_path_length(G_por, start)
    pf = build_tower_agnostic_prefix_filter(eng.data, cfg)
    scout_order = sorted(
        (
            {
                "tile_id": w,
                "level": eng.data.tiles[w].level,
                "dist_from_start": int(d_start.get(w, 999)),
                "verified": w not in pf["unverified_watchtowers"],
            }
            for w in pf["all_watchtowers"]
        ),
        key=lambda r: (r["verified"], r["dist_from_start"], r["tile_id"]),
    )
    selected = [o for o in openings if pf["accepts_opening"](o)] if openings is not None else None
    return {
        "stage": "STAGE_A_PRE_WATCHTOWER",
        "season_id": season_id,
        "config": cfg.to_dict(),
        "warnings": list(cfg.warnings),
        "server_dynamic_verified": cfg.server_dynamic_verified,
        "ready_for_stage_b": not pf["unverified_watchtowers"] and cfg.server_dynamic_verified,
        "unverified_watchtowers": pf["unverified_watchtowers"],
        "watchtower_scout_order": scout_order,
        "prefix_filter": pf,
        "selected_openings": selected,
    }


def post_watchtower_resolve(
    season_id: int,
    overrides: LiveSeasonConfig | dict[int, dict[str, Any]],
    *,
    purchase_exp: int = 19000,
    start_grid: int | None = None,
    playable_days: int | None = None,
    weekly_plan=POLICY_OPTIMISTIC_100,
) -> dict[str, Any]:
    """Stage-B live protocol: apply live WatchtowerResult overrides cleanly to engine & MapModel."""
    if isinstance(overrides, LiveSeasonConfig):
        cfg = copy.deepcopy(overrides)
        if start_grid is not None:
            cfg.start_grid = int(start_grid)
        if playable_days is not None:
            cfg.playable_days = int(playable_days)
    else:
        base_cfg = load_live_season_overrides(season_id)
        cfg = LiveSeasonConfig(
            season_id=season_id,
            start_grid=int(start_grid) if start_grid is not None else base_cfg.start_grid,
            playable_days=int(playable_days) if playable_days is not None else base_cfg.playable_days,
            calendar_window_days=base_cfg.calendar_window_days,
            watchtower_overrides={int(k): dict(v) for k, v in overrides.items()},
        )
    # Re-validate warnings against updated overrides
    base_data = load_season_expedition_data(season_id)
    all_wts = sorted(base_data.watchtower_by_tile.keys())
    for tid, spec in cfg.watchtower_overrides.items():
        if tid not in base_data.watchtower_by_tile:
            raise ValueError(f"Watchtower override tile_id={tid} is not a watchtower on S{season_id}")
        if spec.get("buff_type") not in VALID_BUFF_TYPES:
            raise ValueError(f"Invalid buff_type for watchtower {tid}: {spec}")
    warnings = []
    status_doc = _load_status_json(season_id)
    sd_fields = status_doc.get("server_dynamic_fields") or {}
    if cfg.start_grid is None and "start_grid" in sd_fields:
        warnings.append(f"SERVER_DYNAMIC_UNVERIFIED: start_grid not supplied for S{season_id}")
    missing_wts = [w for w in all_wts if w not in cfg.watchtower_overrides]
    if missing_wts:
        warnings.append(f"SERVER_DYNAMIC_UNVERIFIED: watchtower_overrides missing {missing_wts}")
    if cfg.calendar_window_days and cfg.playable_days and cfg.playable_days != cfg.calendar_window_days:
        warnings.append(
            f"HORIZON_MISMATCH: S{season_id} playable_days={cfg.playable_days} "
            f"!= calendar_window_days={cfg.calendar_window_days}"
        )
    cfg.warnings = warnings
    cfg.server_dynamic_verified = not any(w.startswith("SERVER_DYNAMIC_UNVERIFIED") for w in warnings)

    eng = _build_live_engine(season_id, cfg, weekly_plan=weekly_plan)
    tower_map = {tid: spec["buff_type"] for tid, spec in cfg.watchtower_overrides.items()} or None
    mm = _build_map_model_from_engine(
        eng,
        season_id,
        purchase_exp,
        cfg.calendar_window_days,
        start_grid_override=cfg.start_grid,
        tower_buff_override=tower_map,
    )
    return {
        "stage": "STAGE_B_POST_WATCHTOWER",
        "season_id": season_id,
        "config": cfg,
        "engine": eng,
        "map_model": mm,
        "warnings": list(cfg.warnings),
        "server_dynamic_verified": cfg.server_dynamic_verified,
    }


# ---------------------------------------------------------------------------
# Fast Wong Dual Ascent & Steiner Primitives (No Big-M LP Bug)
# ---------------------------------------------------------------------------

def _build_walk_graph(eng: RulesEngine, include_portals: bool = True) -> nx.Graph:
    d = eng.data
    G = nx.Graph()
    for tid, t in d.tiles.items():
        if t.walkable:
            G.add_node(tid)
    for tid in list(G.nodes):
        for nb in d.tiles[tid].normal_neighbors_walkable:
            if nb in G:
                G.add_edge(tid, nb, portal=False)
    if include_portals:
        for a, b in d.teleport_map.items():
            if a in G and b in G:
                G.add_edge(a, b, portal=True)
    return G


def _build_directed_steiner_graph(G: nx.Graph, node_weight: dict, portal_remote_free: bool = True) -> nx.DiGraph:
    DG = nx.DiGraph()
    for u in G.nodes:
        DG.add_node(u)
    for u, v, ed in G.edges(data=True):
        is_p = bool(ed.get("portal", False))
        DG.add_edge(u, v, w=0.0 if (is_p and portal_remote_free) else float(node_weight[v]), portal=is_p)
        DG.add_edge(v, u, w=0.0 if (is_p and portal_remote_free) else float(node_weight[u]), portal=is_p)
    return DG


def _wong_dual_ascent_lb(DG: nx.DiGraph, root: Any, terminals: list[Any], order: list[Any] | None = None) -> float:
    """Provable valid LP dual lower bound on Directed Steiner Arborescence via incremental Wong Dual Ascent."""
    nodes = list(DG.nodes)
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    root_i = idx[root]
    in_u: list[list[int]] = [[] for _ in range(n)]
    in_rc: list[list[float]] = [[] for _ in range(n)]
    for u, v, ed in DG.edges(data=True):
        vi = idx[v]
        in_u[vi].append(idx[u])
        in_rc[vi].append(float(ed["w"]))

    terms = [idx[t] for t in (order if order is not None else terminals) if t != root and t in idx]
    pq: list[tuple[int, int, int]] = [(1, pos, ti) for pos, ti in enumerate(terms)]
    heapq.heapify(pq)
    vis = [0] * n
    enter_shift = [0.0] * n
    stamp = 0
    dual_sum = 0.0

    while pq:
        _, pos, ti = heapq.heappop(pq)
        stamp += 1
        vis[ti] = stamp
        enter_shift[ti] = 0.0
        comp = [ti]
        head = 0
        hit_root = False
        while head < len(comp):
            cur = comp[head]
            head += 1
            us = in_u[cur]
            rcs = in_rc[cur]
            for k in range(len(us)):
                if rcs[k] <= 1e-9:
                    u = us[k]
                    if vis[u] != stamp:
                        if u == root_i:
                            hit_root = True
                            break
                        vis[u] = stamp
                        enter_shift[u] = 0.0
                        comp.append(u)
            if hit_root:
                break
        if hit_root:
            continue

        min_other = pq[0][0] if pq else n + 1
        if len(comp) > min_other:
            heapq.heappush(pq, (len(comp), pos, ti))
            continue
        limit_sz = max(min_other + 12, int(min_other * 1.25)) if pq else n + 1

        # Incremental burst growth while `comp` remains <= smallest other active component
        b_pq: list[tuple[float, int]] = []
        for v in comp:
            us = in_u[v]
            rcs = in_rc[v]
            for k in range(len(us)):
                u = us[k]
                if vis[u] != stamp:
                    b_pq.append((rcs[k], u))
        heapq.heapify(b_pq)

        shift = 0.0
        while b_pq and not hit_root and len(comp) <= limit_sz:
            key, u = heapq.heappop(b_pq)
            if vis[u] == stamp:
                continue
            delta = key - shift
            if delta > 1e-9:
                dual_sum += delta
                shift += delta
            if u == root_i:
                hit_root = True
                break
            # Absorb `u` and its 0-reduced-cost reverse-reachable tree at current `shift`
            vis[u] = stamp
            enter_shift[u] = shift
            start_idx = len(comp)
            comp.append(u)
            q_head = start_idx
            while q_head < len(comp):
                cur = comp[q_head]
                q_head += 1
                us = in_u[cur]
                rcs = in_rc[cur]
                for k in range(len(us)):
                    p = us[k]
                    if vis[p] == stamp:
                        continue
                    rc_p = rcs[k]
                    if rc_p <= 1e-9:
                        if p == root_i:
                            hit_root = True
                            break
                        vis[p] = stamp
                        enter_shift[p] = shift
                        comp.append(p)
                    else:
                        heapq.heappush(b_pq, (rc_p + shift, p))
                if hit_root:
                    break

        # Exact O(|comp| * deg) flush of all dual reductions accumulated during this burst
        if shift > 1e-9:
            for v in comp:
                ev = enter_shift[v]
                us = in_u[v]
                rcs = in_rc[v]
                for k in range(len(us)):
                    u = us[k]
                    eu = enter_shift[u] if vis[u] == stamp else shift
                    if eu > ev:
                        rcs[k] -= (eu - ev)
        if not hit_root and b_pq:
            heapq.heappush(pq, (len(comp), pos, ti))
    return dual_sum


def _wong_multi_lb(DG: nx.DiGraph, root: Any, terminals: list[Any], trials: int = 2, seed: int = 7) -> float:
    if not terminals:
        return 0.0
    rng = np.random.default_rng(seed)
    orders = [list(terminals), list(reversed(terminals))]
    for _ in range(max(0, trials - 2)):
        orders.append([terminals[i] for i in rng.permutation(len(terminals))])
    return max(_wong_dual_ascent_lb(DG, root, terminals, ord_t) for ord_t in orders)


def _multi_source_bfs(G: nx.Graph, sources: set[int]) -> dict[int, int]:
    dist = {u: 0 for u in sources}
    dq = deque(sources)
    while dq:
        u = dq.popleft()
        du = dist[u] + 1
        for v in G.neighbors(u):
            if v not in dist:
                dist[v] = du
                dq.append(v)
    return dist


def _supply_0otm_layer_ub(G_nop: nx.Graph, eng: RulesEngine, supply_save: dict[int, int]) -> int:
    total = 0
    for tid in sorted(eng.data.watchtower_by_tile):
        sb = eng.data.strategic_buff_for_tile(tid)
        if sb["buff"] != "兵粮":
            continue
        k = int(sb["count"])
        dist = {tid: 0}
        q = deque([tid])
        while q:
            u = q.popleft()
            if dist[u] == k:
                continue
            for v in G_nop.neighbors(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        cands = sorted(((supply_save[u], u, dist[u]) for u in dist if u != tid), reverse=True)
        used = [False] * (k + 1)
        for w, _, dd in cands:
            for st in range(dd, k + 1):
                if not used[st]:
                    used[st] = True
                    total += w
                    break
    return total


def _fallback_wm_scroll_dp(
    mm: MapModel,
    pre_wt: int | None = None,
    init_scrolls: int = 1,
    init_rem_charges: int | None = None,
    pre_tax_by_wt: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Fast (<0.15s) drain-aware post-Bagua WM+Scroll DP fallback matching `solve_wm_scroll_dp` contract."""
    eng = mm.eng
    d = mm.d
    lam = mm.marginal_ev_cutoff
    step = float(eng._bagua_move_occ)
    wm_pct = eng._war_merit_percent
    burn_on_portal = bool(eng.policy.fixed_teleport.strategic_buff_counts_consumed)
    wm_l6 = (60 * wm_pct) // 100
    wm_l5 = (55 * wm_pct) // 100
    l5_pen = float(wm_l6 - wm_l5)

    G_nop = _build_walk_graph(eng, include_portals=False)
    G_por = _build_walk_graph(eng, include_portals=True)
    l6_nodes = {u for u in G_nop if d.tiles[u].type == 201 and d.tiles[u].level == 6}
    l5_nodes = {u for u in G_nop if d.tiles[u].type == 201 and d.tiles[u].level == 5}
    # Shortest OTM steps to reach an L6 cluster of size >= 4 (or single L6/L5)
    l6_big = {u for c in nx.connected_components(G_nop.subgraph(l6_nodes)) if len(c) >= 4 for u in c} or l6_nodes
    d_to_l6 = _multi_source_bfs(G_nop, l6_big) if l6_big else {}
    d_to_l5 = _multi_source_bfs(G_nop, l5_nodes) if l5_nodes else {}

    badge_bosses = list(mm.badge_bosses)
    post_supers = sorted((set(mm.bosses) | set(mm.trainings)) - set(badge_bosses))
    scroll_bosses = set(mm.scroll_bosses)
    wm_list = list(mm.wm_towers)
    if len(wm_list) < 2 or not post_supers:
        return {
            "min_loss_exp": 0.0,
            "best_pre_wt": wm_list[0][0] if wm_list else -1,
            "portal_burns": 0,
            "l5_drains": 0,
            "otm_food": 0,
            "carrier1_plan": [],
            "carrier2_plan": [],
            "by_pre_wt": {},
        }

    pts = [w for w, _ in wm_list] + badge_bosses + post_supers
    d_nop = {u: nx.single_source_shortest_path_length(G_nop, u) for u in pts}
    d_por = {u: nx.single_source_shortest_path_length(G_por, u) for u in pts}

    def drain_tail(pos: int, rem_ch: int) -> tuple[float, int, int]:
        """Min (loss_exp, otm_food, l5_used) to drain `rem_ch` surplus charges with 0 stranded charges."""
        if rem_ch <= 0:
            return 0.0, 0, 0
        best_cost = (math.inf, 0, 0)
        # Option A: walk to nearest L6 cluster in same component
        if pos in d_to_l6:
            st = max(0, d_to_l6[pos] - 1)
            best_cost = min(best_cost, (st * step * lam, int(st * step), 0))
        # Option B: drain on nearby L5 if cheaper than walking to L6
        if pos in d_to_l5:
            st5 = max(0, d_to_l5[pos] - 1)
            c5 = st5 * step * lam + rem_ch * l5_pen
            best_cost = min(best_cost, (c5, int(st5 * step), rem_ch))
        # Option C: portal hop out of a 0-L6 component (burns 1 charge if policy consumes)
        if not math.isfinite(best_cost[0]):
            burn_exp = float(wm_l6) if burn_on_portal else 0.0
            best_cost = (burn_exp + 4 * step * lam, int(4 * step), 0)
        return best_cost

    nS = len(post_supers)
    full = (1 << nS) - 1
    by_pre: dict[int, dict[str, Any]] = {}
    cand_wts = [w for w, _ in wm_list if pre_wt is None or w == pre_wt]
    min_pt = min((pre_tax_by_wt[w] for w in cand_wts if pre_tax_by_wt and w in pre_tax_by_wt), default=0.0)

    best_overall: dict[str, Any] | None = None
    for wt_pre in cand_wts:
        wt_pre_cap = dict(wm_list)[wt_pre]
        wt_post, wt_post_cap = next((w, c) for w, c in wm_list if w != wt_pre)
        rem1 = init_rem_charges if init_rem_charges is not None else max(0, wt_pre_cap - len(badge_bosses))
        extra_pt_exp = ((pre_tax_by_wt.get(wt_pre, min_pt) - min_pt) * lam) if pre_tax_by_wt else 0.0
        best_wt: dict[str, Any] | None = None
        for b_end in (badge_bosses or [wt_pre]):
            start_st = (0, b_end, wt_post, int(init_scrolls), 0, 0)
            dist_d: dict[tuple, tuple[float, int, int]] = {start_st: (0.0, 0, 0)}
            pq: list[tuple[float, int, int, tuple]] = [(0.0, 0, 0, start_st)]
            while pq:
                cost, otm_f, burns, st = heapq.heappop(pq)
                if best_wt is not None and cost + extra_pt_exp >= best_wt["min_loss_exp"] - 1e-9:
                    break
                if cost > dist_d[st][0] + 1e-9:
                    continue
                mask, pA, pB, sc, uA, uB = st
                if mask == full:
                    l1, o1, l5_1 = drain_tail(pA, rem1 - uA)
                    l2, o2, l5_2 = drain_tail(pB, wt_post_cap - uB)
                    tot_loss = cost + l1 + l2 + extra_pt_exp
                    res_cand = {
                        "min_loss_exp": round(tot_loss, 2),
                        "best_pre_wt": wt_pre,
                        "portal_burns": burns,
                        "l5_drains": l5_1 + l5_2,
                        "otm_food": int(otm_f + o1 + o2),
                        "carrier1_plan": [b_end, pA],
                        "carrier2_plan": [wt_post, pB],
                    }
                    if best_wt is None or res_cand["min_loss_exp"] < best_wt["min_loss_exp"]:
                        best_wt = res_cand
                    continue
                for i, nxt in enumerate(post_supers):
                    if mask & (1 << i):
                        continue
                    nmask = mask | (1 << i)
                    gsc = 1 if nxt in scroll_bosses else 0
                    for actor in (0, 1):
                        cur = pA if actor == 0 else pB
                        used = uA if actor == 0 else uB
                        cap = rem1 if actor == 0 else wt_post_cap
                        if used + 1 > cap:
                            continue
                        nA = nxt if actor == 0 else pA
                        nB = nxt if actor == 1 else pB
                        nuA = uA + (1 if actor == 0 else 0)
                        nuB = uB + (1 if actor == 1 else 0)
                        if nxt in d_nop[cur]:
                            steps = max(0, d_nop[cur][nxt] - 1)
                            df = int(steps * step)
                            nc = cost + df * lam
                            nst = (nmask, nA, nB, min(3, sc + gsc), nuA, nuB)
                            if nc + 1e-9 < dist_d.get(nst, (math.inf, 0, 0))[0]:
                                dist_d[nst] = (nc, otm_f + df, burns)
                                heapq.heappush(pq, (nc, otm_f + df, burns, nst))
                        if sc > 0:
                            nc = cost
                            nst = (nmask, nA, nB, min(3, sc - 1 + gsc), nuA, nuB)
                            if nc + 1e-9 < dist_d.get(nst, (math.inf, 0, 0))[0]:
                                dist_d[nst] = (nc, otm_f, burns)
                                heapq.heappush(pq, (nc, otm_f, burns, nst))
                        burn_ch = 1 if burn_on_portal else 0
                        if nxt not in d_nop[cur] and nxt in d_por[cur] and used + 1 + burn_ch <= cap:
                            steps = max(0, d_por[cur][nxt] - 2)
                            df = int(steps * step)
                            nc = cost + df * lam + burn_ch * wm_l6
                            nst = (
                                nmask, nA, nB, min(3, sc + gsc),
                                nuA + (burn_ch if actor == 0 else 0),
                                nuB + (burn_ch if actor == 1 else 0),
                            )
                            if nc + 1e-9 < dist_d.get(nst, (math.inf, 0, 0))[0]:
                                dist_d[nst] = (nc, otm_f + df, burns + burn_ch)
                                heapq.heappush(pq, (nc, otm_f + df, burns + burn_ch, nst))
        if best_wt is not None:
            by_pre[wt_pre] = best_wt
            if best_overall is None or best_wt["min_loss_exp"] < best_overall["min_loss_exp"]:
                best_overall = best_wt

    if best_overall is None:
        return {
            "min_loss_exp": 0.0,
            "best_pre_wt": cand_wts[0],
            "portal_burns": 0,
            "l5_drains": 0,
            "otm_food": 0,
            "carrier1_plan": [],
            "carrier2_plan": [],
            "by_pre_wt": by_pre,
        }
    return {**best_overall, "by_pre_wt": by_pre}


def _compute_certified_sanity_ub(
    mm: MapModel,
    eng: RulesEngine,
    G_por: nx.Graph,
    G_nop: nx.Graph,
    playable_days: int,
) -> dict[str, Any]:
    """Compute strictly valid Certified Sanity Ceiling via Wong Dual Ascent (NO Big-M LP bug)."""
    d = eng.data
    start = mm.start_tile
    lam = mm.marginal_ev_cutoff
    post_c = dict(mm.post_cost)
    pre_tx = dict(mm.pre_tax)
    post_c[start] = 0
    pre_tx[start] = 0
    pre_c = {u: (0.0 if u == start else float(post_c[u] + pre_tx[u])) for u in G_por.nodes}

    # 1. Exact Pre-Bagua Steiner Tax LB (Wong Dual Ascent, portal remote-free)
    DG_pre_tax = _build_directed_steiner_graph(G_por, pre_tx, portal_remote_free=True)
    pre_tax_lb = _wong_multi_lb(DG_pre_tax, start, mm.badges, trials=2, seed=7)

    # 2. Unconditional S1 Camp Ceiling via Wong Dual Ascent (tests BOTH with & without Bagua!)
    s1_end = mm.s1_end
    f_s1 = int(eng.camp_food(1) or 300)
    f_s2 = int(eng.camp_food(min(playable_days, s1_end + 1)) or 250)
    init_food = int(d.levels["initial_state_day1"]["starting_food"]["value"])
    daily_lv190 = int(d.level_row(190)["daily_food"])
    base_s1 = init_food + (s1_end - 1) * daily_lv190
    tot_sup_ch = sum(k for _, k in mm.supply_towers)
    sup_glob = sum(sorted((mm.supply_save[u] for u in G_por.nodes if u != start), reverse=True)[:tot_sup_ch])
    sup_0otm = _supply_0otm_layer_ub(G_nop, eng, mm.supply_save)
    max_scrolls = int(d.movement_rules["teleport_scroll"]["season_start_count"]) + len(mm.scroll_bosses)

    DG_post = _build_directed_steiner_graph(G_por, post_c, portal_remote_free=True)
    DG_pre_full = _build_directed_steiner_graph(G_por, pre_c, portal_remote_free=True)
    lb15_wb = _wong_dual_ascent_lb(DG_post, start, sorted(set(mm.badges) | set(mm.camps)))
    lb15_nb = _wong_dual_ascent_lb(DG_pre_full, start, mm.camps)
    avail15_wb_glob = base_s1 + len(mm.camps) * f_s1 + sup_glob + max_scrolls * eng._bagua_move_unocc
    avail15_nb_glob = base_s1 + len(mm.camps) * f_s1 + sup_glob + max_scrolls * eng._move_unoccupied
    all15_impossible = (lb15_wb + pre_tax_lb > avail15_wb_glob + 1e-6) and (lb15_nb > avail15_nb_glob + 1e-6)
    max_s1_uncond = (len(mm.camps) - 1) if all15_impossible else len(mm.camps)
    camp_ub_food = max_s1_uncond * f_s1 + (len(mm.camps) - max_s1_uncond) * f_s2

    # 3. Strictly Valid Mandatory-Landmark-Only Bridge Floor (NO L4/302/203 forced!)
    sub_drag: dict[int, float] = {}
    for u in G_por.nodes:
        t = d.tiles[u]
        if u == start or t.type == 306:
            sub_drag[u] = 0.0
        elif t.type == 305:
            sub_drag[u] = float(eng._bagua_move_unocc) * lam
        else:
            sub_drag[u] = max(0.0, -(mm.base_exp[u] - lam * post_c[u]))

    wm_sup = {w for w, _ in mm.wm_towers} | {w for w, _ in mm.supply_towers}
    m_strict = {start} | set(mm.badges) | set(mm.bosses) | set(mm.trainings) | set(mm.camps) | wm_sup
    G_zero = G_nop.subgraph([u for u in G_por.nodes if sub_drag[u] == 0.0])
    zcs = list(nx.connected_components(G_zero))
    n2z = {u: i for i, c in enumerate(zcs) for u in c}
    CG = nx.Graph()
    cw: dict[Any, float] = {}
    for i in range(len(zcs)):
        CG.add_node(f"Z{i}")
        cw[f"Z{i}"] = 0.0
    for u in G_por.nodes:
        if sub_drag[u] > 0.0:
            CG.add_node(u)
            cw[u] = sub_drag[u]

    def _rep(u: int) -> Any:
        return f"Z{n2z[u]}" if u in n2z else u

    for u, v, ed in G_por.edges(data=True):
        ru, rv = _rep(u), _rep(v)
        if ru != rv:
            isp = bool(ed.get("portal", False))
            if CG.has_edge(ru, rv):
                if isp:
                    CG[ru][rv]["portal"] = True
            else:
                CG.add_edge(ru, rv, portal=isp)
    c_root = _rep(start)
    c_terms = sorted({_rep(u) for u in m_strict if _rep(u) != c_root}, key=str)
    DG_br = _build_directed_steiner_graph(CG, cw, portal_remote_free=True)
    strict_bridge_lb = _wong_multi_lb(DG_br, c_root, c_terms, trials=2, seed=42)

    # 4. Assemble Certified Sanity Ceiling
    base_food = init_food + (playable_days - 1) * daily_lv190
    weekly_cycles = len({eng.calendar.cycle_of(dy) for dy in range(1, playable_days + 1)})
    weekly_exp = weekly_cycles * 500
    tot_wm_ch = sum(k for _, k in mm.wm_towers)
    wm_ub = sum(sorted((mm.wm_bonus[u] for u in G_por.nodes if u != start), reverse=True)[:tot_wm_ch])
    net_food_ub = (
        base_food + camp_ub_food + sup_0otm + max_scrolls * eng._bagua_move_unocc
        - pre_tax_lb - len(mm.camps) * eng._bagua_move_unocc
    )
    rem = float(net_food_ub)
    tile_exp_ub = 0.0
    for u in sorted((u for u in G_por.nodes if u != start and mm.base_exp[u] > 0), key=lambda x: (-mm.ev_ratio[x], x)):
        if rem <= 0:
            break
        take = min(rem, float(post_c[u]))
        tile_exp_ub += take * mm.ev_ratio[u]
        rem -= take
    sanity_ub = int(tile_exp_ub - strict_bridge_lb + weekly_exp + wm_ub)

    return {
        "certified_sanity_ub_exp": sanity_ub,
        "sanity_ub_only": True,
        "irreducible_coupling_gap_warning": (
            "Certified Sanity Ceiling ONLY (~1,100+ EXP irreducible OTM/WM/camp coupling gap); "
            "do NOT use as an optimality stopping proof — act strictly on the 5 component red lights."
        ),
        "components": {
            "base_food": base_food,
            "weekly_exp": weekly_exp,
            "wm_ub": wm_ub,
            "supply_0otm_ub_food": sup_0otm,
            "max_s1_camps_unconditional": max_s1_uncond,
            "camp_ub_food": camp_ub_food,
            "exact_steiner_pre_tax_lb_food": round(pre_tax_lb, 1),
            "strict_mandatory_bridge_lb_exp": round(strict_bridge_lb, 2),
            "scroll_move_save_food": max_scrolls * eng._bagua_move_unocc,
        },
    }


def _detect_overbridged_excursions(
    mm: MapModel,
    occ_macro: set[int],
    occ_all: set[int],
    cuts_full: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify captured non-cut negative-EV 203_L1 and net-negative over-bridged Stage-3 302/L4 excursions."""
    lam = mm.marginal_ev_cutoff
    step = float(mm.eng._bagua_move_occ)
    d = mm.d

    neg_203 = []
    for u in sorted(occ_all):
        t = d.tiles[u]
        if t.type == 203 and mm.ev_ratio[u] < lam - 1e-6 and u not in cuts_full:
            leak = max(0.0, lam * mm.post_cost[u] - mm.base_exp[u])
            neg_203.append({"tile_id": u, "level": t.level, "leak_exp": round(leak, 2)})

    # Zero-drag core relative to post-macro occupied territory -> exact min L1/L2 bridge + return-OTM cost
    fresh_m = set(mm.G) - occ_macro
    occ_sweep = occ_all - occ_macro
    core = {
        u for u in fresh_m
        if (d.tiles[u].type == 201 and d.tiles[u].level >= 3)
        or (d.tiles[u].type in (203, 303) and mm.ev_ratio[u] >= lam - 1e-6)
        or d.tiles[u].type in (202, 901)
    }
    reach_zone = set(occ_macro)
    isolated_l4_comps: list[set[int]] = []
    for comp in nx.connected_components(mm.G.subgraph(core)):
        if len(comp) >= 6 or any(nb in occ_macro for u in comp for nb in mm.G.neighbors(u)):
            reach_zone.update(comp)
        else:
            isolated_l4_comps.append(comp)

    # Boundary-seeded (entry_drag_f, entry_steps) Dijkstra aligned with wings.net_positive_high_tiles:
    # 2-path fresh loops pay `ed + min(es * step, ed)` (never false-flagging 0-OTM open-belt L2 loops!).
    drag_f = {
        u: 0.0 if u in reach_zone else (
            float(mm.post_cost[u]) if d.tiles[u].type == 305
            else max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
        )
        for u in mm.G
    }
    dist_d: dict[int, float] = {u: 0.0 for u in reach_zone}
    dist_s: dict[int, int] = {u: 0 for u in reach_zone}
    pq: list[tuple[float, int, int]] = [
        (0.0, 0, u) for u in reach_zone if any(nb not in reach_zone for nb in mm.G.neighbors(u))
    ]
    heapq.heapify(pq)
    while pq:
        du, su, u = heapq.heappop(pq)
        if du > dist_d.get(u, math.inf) + 1e-9 or du > 140.0:
            continue
        add_d = drag_f[u]
        for v in mm.G.neighbors(u):
            if v in reach_zone:
                continue
            nd = du + add_d
            ns = su + 1
            old = dist_d.get(v, math.inf)
            if nd < old - 1e-9 or (abs(nd - old) <= 1e-9 and ns < dist_s.get(v, 10**9)):
                dist_d[v] = nd
                dist_s[v] = ns
                heapq.heappush(pq, (nd, ns, v))

    overbridged: list[dict[str, Any]] = []
    for m in mm.merchants:
        if m not in occ_sweep or m in cuts_full:
            continue
        surplus_f = mm.base_exp[m] / lam - mm.post_cost[m]
        ed, es = dist_d.get(m, math.inf), dist_s.get(m, 10**9)
        if ed <= 1e-9:
            continue
        cost_f = ed + min(es * step, ed)
        if cost_f > surplus_f + 1e-6:
            leak_f = min(cost_f - surplus_f, 40.0)
            overbridged.append({
                "tile_id": m, "type": 302, "level": d.tiles[m].level,
                "surplus_f": round(surplus_f, 1), "min_bridge_f": round(cost_f, 1),
                "leak_exp": round(leak_f * lam, 2),
            })

    for comp in isolated_l4_comps:
        l4_taken = [u for u in comp if u in occ_sweep and d.tiles[u].type == 201 and d.tiles[u].level == 4]
        if not l4_taken:
            continue
        surplus_f = sum(max(0.0, mm.base_exp[u] / lam - mm.post_cost[u]) for u in comp)
        ed = min((dist_d.get(u, math.inf) for u in comp), default=math.inf)
        es = min((dist_s.get(u, 10**9) for u in comp if abs(dist_d.get(u, math.inf) - ed) < 1e-6), default=10**9)
        if ed <= 1e-9:
            continue
        cost_f = ed + min(es * step, ed)
        if cost_f > surplus_f + 1e-6:
            leak_f = min(cost_f - surplus_f, 40.0)
            overbridged.append({
                "tile_id": sorted(l4_taken)[0], "type": 201, "level": 4,
                "surplus_f": round(surplus_f, 1), "min_bridge_f": round(cost_f, 1),
                "leak_exp": round(leak_f * lam, 2),
            })

    return neg_203, overbridged


def run_leak_diagnostics(
    route_path: str | Path,
    season_id: int,
    purchase_exp: int = 19000,
    playable_days: int | None = None,
    wm_dp_fn: Callable[..., dict[str, Any]] | None = None,
    *,
    live_config: LiveSeasonConfig | None = None,
) -> dict[str, Any]:
    """Run `<5s` 5-Light Component Leak Dashboard + Certified Sanity Ceiling on a route file."""
    t0 = time.perf_counter()
    path = Path(route_path)
    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()

    cfg = live_config or load_live_season_overrides(season_id)
    target_playable = int(
        playable_days if playable_days is not None
        else (cfg.playable_days if cfg.playable_days is not None else cfg.calendar_window_days)
    )
    weekly_plan = detect_route_weekly_plan(raw_lines)
    sg = cfg.start_grid

    # Count END_DAY lines so routes exceeding playable_days still replay cleanly and trigger RED horizon light
    route_days = sum(1 for ln in raw_lines if ln.strip() == "END_DAY")
    replay_horizon = max(target_playable, route_days)

    eng_replay = _build_live_engine(
        season_id, cfg, playable_days_override=replay_horizon, start_grid_override=sg, weekly_plan=weekly_plan
    )
    eng_target = (
        eng_replay if replay_horizon == target_playable
        else _build_live_engine(
            season_id, cfg, playable_days_override=target_playable, start_grid_override=sg, weekly_plan=weekly_plan
        )
    )
    tower_map = {tid: spec["buff_type"] for tid, spec in cfg.watchtower_overrides.items()} or None
    mm = _build_map_model_from_engine(
        eng_target,
        season_id,
        purchase_exp,
        cfg.calendar_window_days,
        start_grid_override=sg,
        tower_buff_override=tower_map,
        compute_supply_chains=False,
    )
    lam = mm.marginal_ev_cutoff
    d = eng_replay.data

    # Exact replay on sealed RulesEngine
    s = eng_replay.initial_state()
    actions = parse_txt_route_actions(raw_lines)
    purchased = 0
    total_otm = 0
    post_wm_otm = 0
    pre_bagua_tax = 0
    wm_bonus = 0
    camp_food = 0
    camp_stages_cnt = Counter()
    occ_macro: set[int] = set(s.occupied_tiles)
    pre_wt_used: int | None = None
    wm_tower_set = {w for w, _ in mm.wm_towers}
    scrolls_at_bagua = 0
    wm_rem_at_bagua = 0

    for act in actions:
        k, t, u = act["kind"], act.get("team_id"), act.get("target_tile_id")
        if k == "BUY_LEVEL":
            s = apply_buy_level(eng_replay, s, t, act["amount"])
            purchased += act["amount"]
            continue
        if t is not None and t != s.current_team_id and k not in ("SELECT_TEAM", "PATROL", "END_DAY", "CLAIM_WEEKLY"):
            s = eng_replay.apply(s, Action(ActionKind.SELECT_TEAM, team_id=t), allow_gaps=False).state
        a = Action(
            ActionKind[k],
            team_id=t,
            target_tile_id=u,
            amount=act.get("amount"),
            family=MovementFamily[act["family"]] if act.get("family") else None,
        )
        had_bagua = eng_replay.has_bagua(s)
        res = eng_replay.apply(s, a, allow_gaps=False)
        if k == "MOVE":
            otm = res.food_spent if u in s.occupied_tiles else max(0, res.food_spent - eng_replay.move_food_cost(s, u))
            total_otm += otm
            if had_bagua and otm > 0 and s.team(t).buff("战勋"):
                post_wm_otm += otm
            if not had_bagua and u not in s.occupied_tiles:
                pre_bagua_tax += eng_replay._move_unoccupied - eng_replay._bagua_move_unocc
        elif k in ("OCCUPY", "TRADE", "TRAIN"):
            tile = d.tiles[u]
            _, pt, _, _ = _tile_post_bagua_cost_and_exp(eng_replay, tile)
            if not had_bagua:
                pre_bagua_tax += pt - (eng_replay._move_unoccupied - eng_replay._bagua_move_unocc)
                if u in wm_tower_set and pre_wt_used is None:
                    pre_wt_used = u
            if tile.type in (202, 304, 306, 901):
                occ_macro = set(res.state.occupied_tiles)
            if res.breakdown and res.breakdown.war_merit_bonus_exp:
                wm_bonus += res.breakdown.war_merit_bonus_exp
            if tile.type == 306:
                cf = res.state.food - s.food + res.food_spent
                camp_food += cf
                if s.day <= mm.s1_end:
                    camp_stages_cnt["S1"] += 1
                elif s.day <= mm.s2_end:
                    camp_stages_cnt["S2"] += 1
                else:
                    camp_stages_cnt["S3"] += 1
            if not had_bagua and eng_replay.has_bagua(res.state):
                scrolls_at_bagua = res.state.teleport_scrolls
                wm_rem_at_bagua = sum(
                    b.remaining for tm in res.state.teams for b in tm.strategic_buffs if b.kind == "战勋"
                )
        s = res.state

    pure_exp = s.exp - purchased
    closed_days = s.day - 1
    food_left = s.food

    G_por = _build_walk_graph(eng_target, include_portals=True)
    G_nop = _build_walk_graph(eng_target, include_portals=False)
    sanity = _compute_certified_sanity_ub(mm, eng_target, G_por, G_nop, target_playable)
    pre_tax_lb = float(sanity["components"]["exact_steiner_pre_tax_lb_food"])
    wm_ub = int(sanity["components"]["wm_ub"])

    # Light 1: s3_camps
    s3_n = int(camp_stages_cnt["S3"])
    f_s2 = int(eng_target.camp_food(min(target_playable, mm.s1_end + 1)) or 250)
    f_s3 = int(eng_target.camp_food(min(target_playable, mm.s2_end + 1)) or 200)
    s3_leak_exp = round(s3_n * (f_s2 - f_s3) * lam, 1)

    # Light 2: negative_ev_excursions
    cuts_full = set(nx.articulation_points(G_por))
    neg_203, overbridged = _detect_overbridged_excursions(mm, occ_macro, set(s.occupied_tiles), cuts_full)
    neg_ev_leak_exp = round(sum(x["leak_exp"] for x in neg_203) + sum(x["leak_exp"] for x in overbridged), 1)

    # Light 3: wm_vs_drain_aware_dp
    dp_fn = wm_dp_fn
    if dp_fn is None:
        try:
            from solver.macro.wm_planner import solve_wm_scroll_dp as dp_fn
        except Exception:
            dp_fn = _fallback_wm_scroll_dp
    dp_res = dp_fn(mm, pre_wt=None, init_scrolls=scrolls_at_bagua, init_rem_charges=wm_rem_at_bagua or None)
    dp_min_loss = float(dp_res["min_loss_exp"])
    wm_direct_loss = max(0, wm_ub - wm_bonus)
    wm_coupled_loss = float(wm_direct_loss) + float(post_wm_otm) * lam
    wm_excess_exp = round(wm_coupled_loss - dp_min_loss, 1)

    # Light 4: pre_bagua_tax
    pre_tax_excess_f = round(pre_bagua_tax - pre_tax_lb, 1)
    pre_tax_leak_exp = round(max(0.0, pre_tax_excess_f) * lam, 1)

    # Light 5: horizon_and_budget
    horizon_ok = (food_left <= 16) and (closed_days == target_playable)
    horizon_leak_exp = round(max(0, food_left - 16) * lam, 1)

    lights = {
        "s3_camps": {
            "status": "GREEN" if s3_n == 0 else "RED",
            "s1_camps": int(camp_stages_cnt["S1"]),
            "s2_camps": int(camp_stages_cnt["S2"]),
            "s3_camps": s3_n,
            "camp_food": camp_food,
            "leak_exp_est": s3_leak_exp,
            "detail": f"S1={camp_stages_cnt['S1']}, S2={camp_stages_cnt['S2']}, S3={s3_n}",
        },
        "negative_ev_excursions": {
            "status": "GREEN" if (not neg_203 and not overbridged) else "RED",
            "non_cut_203_l1": neg_203,
            "overbridged_302_l4": overbridged,
            "leak_exp_est": neg_ev_leak_exp,
            "detail": f"non_cut_203_L1={len(neg_203)}, overbridged_302_L4={len(overbridged)}",
        },
        "wm_vs_drain_aware_dp": {
            "status": "GREEN" if wm_excess_exp <= 35.0 else "RED",
            "wm_bonus": wm_bonus,
            "wm_ub": wm_ub,
            "post_wm_otm_food": post_wm_otm,
            "wm_coupled_loss_exp": round(wm_coupled_loss, 1),
            "dp_min_loss_exp": round(dp_min_loss, 1),
            "excess_loss_exp": wm_excess_exp,
            "best_pre_wt_dp": dp_res.get("best_pre_wt"),
            "actual_pre_wt": pre_wt_used,
            "leak_exp_est": max(0.0, wm_excess_exp),
            "detail": f"coupled={wm_coupled_loss:.1f} vs DP={dp_min_loss:.1f} (+{wm_excess_exp:.1f} EXP, thresh<=35)",
        },
        "pre_bagua_tax": {
            "status": "GREEN" if pre_tax_excess_f <= 120.0 else "RED",
            "actual_pre_tax_food": pre_bagua_tax,
            "exact_steiner_pre_tax_lb_food": round(pre_tax_lb, 1),
            "excess_food": pre_tax_excess_f,
            "leak_exp_est": pre_tax_leak_exp,
            "detail": f"actual={pre_bagua_tax}f vs LB={pre_tax_lb:.0f}f (+{pre_tax_excess_f:.0f}f, thresh<=120f)",
        },
        "horizon_and_budget": {
            "status": "GREEN" if horizon_ok else "RED",
            "food_left": food_left,
            "closed_days": closed_days,
            "playable_days": target_playable,
            "calendar_window_days": cfg.calendar_window_days,
            "leak_exp_est": horizon_leak_exp,
            "detail": f"food_left={food_left}f (<=16f), closed_days={closed_days}/{target_playable}",
        },
    }

    return {
        "season_id": season_id,
        "route": path.name,
        "pure_exp": pure_exp,
        "food_left": food_left,
        "closed_days": closed_days,
        "playable_days": target_playable,
        "total_otm_food": total_otm,
        "certified_sanity_ub": sanity,
        "lights": lights,
        "all_green": all(v["status"] == "GREEN" for v in lights.values()),
        "total_actionable_leak_exp_est": round(sum(v["leak_exp_est"] for v in lights.values()), 1),
        "live_warnings": list(cfg.warnings),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def format_diagnostics_table(report: dict[str, Any]) -> str:
    ub = report["certified_sanity_ub"]
    lines = [
        f"=== 5-LIGHT LEAK DASHBOARD: S{report['season_id']} | {report['route']} ({report['elapsed_s']:.2f}s) ===",
        f"Pure EXP: {report['pure_exp']} | Food Left: {report['food_left']}f | "
        f"Days: {report['closed_days']}/{report['playable_days']} | Total OTM: {report['total_otm_food']}f",
        f"Certified Sanity UB [sanity_ub_only=True]: {ub['certified_sanity_ub_exp']} EXP "
        f"(raw gap={ub['certified_sanity_ub_exp'] - report['pure_exp']} EXP; NOT an optimality stopping proof)",
    ]
    for w in report.get("live_warnings", []):
        lines.append(f"  [WARN] {w}")
    lines.append("-" * 92)
    lines.append(f"{'Light':<24} {'Status':<8} {'Leak EXP':>10}  Details")
    lines.append("-" * 92)
    for name, info in report["lights"].items():
        lines.append(f"{name:<24} {info['status']:<8} {info['leak_exp_est']:>9.1f}  {info['detail']}")
    lines.append("-" * 92)
    lines.append(
        f"Summary: {'ALL GREEN' if report['all_green'] else 'RED LIGHT(S) TRIPPED'} | "
        f"Sum of component leak estimates: {report['total_actionable_leak_exp_est']:.1f} EXP"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Two-Stage Live-Server Protocol & 5-Light Component Leak Dashboard")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--route", type=Path, default=None, help="Path to route .txt file to diagnose")
    parser.add_argument("--purchase-exp", type=int, default=19000)
    parser.add_argument("--playable-days", type=int, default=None)
    parser.add_argument("--live-config", type=Path, default=None, help="Optional Day-1 live override JSON")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    cfg = load_live_season_overrides(args.season, config_path=args.live_config)
    if args.route is None:
        stage_a = pre_watchtower_mode(args.season, live_cfg=cfg)
        stage_a.pop("prefix_filter", None)
        print(json.dumps(stage_a, indent=2, ensure_ascii=False))
        return
    report = run_leak_diagnostics(
        args.route,
        args.season,
        purchase_exp=args.purchase_exp,
        playable_days=args.playable_days,
        live_config=cfg,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_diagnostics_table(report))


if __name__ == "__main__":
    main()
