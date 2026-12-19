"""Universal Map-Agnostic Zero-Seed v4 Global Sweep, Stacked Buff-Chain & LNS/CP-SAT Engine.

100% map-agnostic (ZERO hardcoded tile IDs!) and strictly zero-seed (NEVER reads
any saved route or external benchmark file). Works from ANY valid sealed v4
`SimSession` or `FastState` prefix (Day 1, Day 14, Day 24, etc.) for BOTH
Lv1 (`purchase_exp=0`) and Lv190 (`purchase_exp=19000`) across S23-S26.

Core Modules:
  1. `FastMap` / `FastState` / `FastV4Sim`:
     Integer-indexed exact v4 micro-simulator with 100% bit-for-bit parity against
     sealed `rules_engine` (`2026-12-15-v4-live-verified`): physical hex-connected
     BFS for `MOVE` & `SCROLL_TELEPORT` (`FLYING_RAIJIN`, strictly no portal crossing),
     `TELEPORT` (first hop occupies both endpoints & consumes 1 charge/kind),
     simultaneous stacking of distinct strategic buffs (`Swift`, `Supply`, `War Merit`),
     additive Bagua (-20%) + Supply (-40%) discounts, O(1) exact patrol (excluding 305),
     strict 6/team trial cap, exact daily rollover & weekly claims, and exact `.txt`
     route serializer.
  2. `StackedBuffChainPlanner`:
     Exact multi-team stacked strategic buff-chain optimizer explicitly modeling
     deferral + mainland frontier paving + simultaneous Supply+WM stacking on
     Bosses/Lv6 tiles (never wasting Supply on 0-food Training 901!) + Flying Raijin
     scrolls across physically connected owned components.
  3. `GlobalSweepLNS`:
     Regularized s-t min-cut polygon selection + articulation-aware Warnsdorff
     3-team low-OTM sweep + multi-operator LNS:
       - Operator A: Corridor & shortcut re-routing (2-opt, Or-opt, fresh bridges,
         L1/L2 pruning, scroll injection)
       - Operator B: Cross-team region & border transfer
       - Operator C: OR-Tools CP-SAT `AddCircuit` local open-path prize-collecting
         tour optimization (60-140 tile windows) + SciPy HiGHS MILP budget polish
       - Operator D: Exact end-of-season tail packing (beam search + residue DFS)
         packing leftover food down to 0-6 with maximal Pure EXP.
"""
from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import heapq
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow, shortest_path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_DEPS_DIR = ROOT / "results" / "s25_fourth_alternative" / "_deps"
if _DEPS_DIR.is_dir() and str(_DEPS_DIR) not in sys.path:
    sys.path.append(str(_DEPS_DIR))

try:
    from ortools.sat.python import cp_model

    HAS_ORTOOLS = True
except Exception:
    cp_model = None  # type: ignore[assignment]
    HAS_ORTOOLS = False

from rules_engine import Action, ActionKind, MovementFamily, POLICY_OPTIMISTIC_100
from rules_engine.season_adapter import apply_buy_level, parse_txt_route_actions
from solver.core.ledger import _tile_post_bagua_cost_and_exp
from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard, make_solver_engine

# Strategic buff integer kinds
BUFF_NONE = -1
BUFF_SWIFT = 0
BUFF_SUPPLY = 1
BUFF_WM = 2
_BUFF_NAME_TO_KIND = {"迅疾": BUFF_SWIFT, "兵粮": BUFF_SUPPLY, "战勋": BUFF_WM}

INF_INT = 10**9
INF_DIST = 30000


# =============================================================================
# 1. ULTRA-FAST EXACT v4 MICRO-SIMULATOR (`FastMap`, `FastState`, `FastV4Sim`)
# =============================================================================


class FastMap:
    """Integer-indexed static map & rule tables derived strictly from `MapModel`."""

    def __init__(self, mm: MapModel) -> None:
        self.mm = mm
        eng = mm.eng
        d = mm.d

        self.season_id: int = mm.season_id
        self.map_id: int = int(d.map["map_id"])
        self.purchase_exp: int = int(mm.purchase_exp)
        self.season_days: int = int(eng.season_days)
        self.exp_per_level: int = int(d.levels["exp_per_level"])
        self.max_level: int = int(
            d.season.get("raw_config_row", {}).get("advancedEndLevel")
            or d.levels.get("levels_beyond_config", {}).get("advanced_end_level")
            or 9999
        )
        self.max_cfg_level: int = int(d.levels["max_configured_level"])
        self.daily_ap_recovery: int = int(d.season["daily_action_recovery"])
        self.max_ap: int = int(d.season["max_action_storage"])
        self.new_team_spawn_ap: int = int(d.teams["new_team_spawn_actions"])
        self.max_trial_buffs: int = int(d.buffs["max_buffs_per_team"])
        self.scroll_cap: int = int(d.movement_rules["teleport_scroll"]["max_per_season"])
        self.merchant_price: int = int(eng._v10["blocks"]["merchant"]["exchange_price"]["value"])
        self.wm_pct: int = int(eng._war_merit_percent)
        self.move_unocc_pre: int = int(eng._move_unoccupied)
        self.move_occ_pre: int = int(eng._move_occupied)
        self.move_unocc_post: int = int(eng._bagua_move_unocc)
        self.move_occ_post: int = int(eng._bagua_move_occ)
        self.bagua_disc: float = float(eng._bagua_challenge)
        self.supply_disc: float = float(eng._supply_challenge)
        self.training_full_score: int = int(eng._v10["blocks"]["training"]["first_clear_full_score"]["value"])
        self.training_full_exp: int = int(eng.training_rank_exp(self.training_full_score))
        self.teleport_consumes_buff: bool = bool(eng.policy.fixed_teleport.strategic_buff_counts_consumed)
        self.weekly_items: tuple[int, ...] = tuple(eng.weekly_plan.fresh_pool())
        self.weekly_total: int = int(eng.weekly_plan.total)
        self.lam: float = max(0.05, float(mm.marginal_ev_cutoff))

        # Level tables (1-indexed up to max_cfg_level)
        df_tbl = [0] * (self.max_cfg_level + 1)
        pc_tbl = [0] * (self.max_cfg_level + 1)
        tc_tbl = [1] * (self.max_cfg_level + 1)
        for lv in range(1, self.max_cfg_level + 1):
            row = d.level_row(lv)
            df_tbl[lv] = int(row["daily_food"])
            pc_tbl[lv] = int(row["patrol_grid_count"])
            tc_tbl[lv] = int(row["team_count"])
        self.daily_food_by_level: tuple[int, ...] = tuple(df_tbl)
        self.patrol_cap_by_level: tuple[int, ...] = tuple(pc_tbl)
        self.team_count_by_level: tuple[int, ...] = tuple(tc_tbl)
        self.max_daily_food: int = df_tbl[self.max_cfg_level]
        self.max_daily_food_level: int = next(
            (lv for lv in range(1, self.max_cfg_level + 1) if df_tbl[lv] == self.max_daily_food),
            self.max_cfg_level,
        )

        # Team unlock thresholds
        self.unlock_levels: tuple[tuple[int, int], ...] = tuple(
            (int(e["team_index"]), int(e["unlock_level"]))
            for e in d.teams["unlock_levels"]
        )

        # Day tables (1-indexed up to season_days + 2)
        self.camp_food_by_day: tuple[int, ...] = tuple(
            int(eng.camp_food(day) or 0) if 1 <= day <= self.season_days else 0
            for day in range(self.season_days + 3)
        )
        self.cycle_by_day: tuple[int, ...] = tuple(
            int(eng.calendar.cycle_of(day)) if day >= 1 else 0
            for day in range(self.season_days + 3)
        )
        self.camp_stages: tuple[tuple[int, int, int, int], ...] = tuple(mm.camp_stages)

        # Dense walkable tile indexing
        tids = sorted(mm.G.nodes)
        self.n: int = len(tids)
        self.idx_to_tid: tuple[int, ...] = tuple(tids)
        self.tid_to_idx: dict[int, int] = {tid: i for i, tid in enumerate(tids)}
        self.start_idx: int = self.tid_to_idx[mm.start_tile]
        self.start_comp: int = int(mm.start_comp)

        adj: list[tuple[int, ...]] = []
        tile_type = [0] * self.n
        tile_level = [0] * self.n
        base_challenge = [0] * self.n
        base_exp = [0] * self.n
        post_cost = [0] * self.n
        pre_tax = [0] * self.n
        supply_save = [0] * self.n
        wm_bonus = [0] * self.n
        ev_ratio = [0.0] * self.n
        occupy_ap = [0] * self.n
        reusable = [False] * self.n
        comp_of = [0] * self.n
        trial_buff_id = [0] * self.n
        scroll_boss = [False] * self.n
        tower_kind = [BUFF_NONE] * self.n
        tower_count = [0] * self.n
        patrol_eligible = [False] * self.n

        # Patrol points by level (0..6)
        ppts = [0] * 7
        for lv in range(1, 7):
            val = eng.patrol_points_for_tile_level(lv)
            ppts[lv] = int(val) if val is not None else 0
        self.patrol_pts_by_level: tuple[int, ...] = tuple(ppts)

        # Badge bitmask indexing
        badge_ids_sorted = sorted(
            {int(t.badge_id) for t in d.tiles.values() if t.walkable and t.badge_id}
        )
        self.badge_id_to_bit: dict[int, int] = {bid: (1 << i) for i, bid in enumerate(badge_ids_sorted)}
        theme1_ids = set(d.medals["themes"]["1"]["badge_ids"])
        self.bagua_mask: int = 0
        for bid in theme1_ids:
            self.bagua_mask |= self.badge_id_to_bit.get(int(bid), 0)
        theme3 = d.medals.get("themes", {}).get("3") or {}
        theme3_ids = set(theme3.get("badge_ids") or ())
        self.konoha_mask: int = 0
        for bid in theme3_ids:
            self.konoha_mask |= self.badge_id_to_bit.get(int(bid), 0)
        badge_bit = [0] * self.n

        # Portals
        portal_partner = [-1] * self.n
        portal_pair_bit = [0] * self.n
        portal_pairs_idx: list[tuple[int, int]] = []
        for p_i, (pa, pb) in enumerate(mm.portal_pairs):
            ia, ib = self.tid_to_idx[pa], self.tid_to_idx[pb]
            portal_partner[ia] = ib
            portal_partner[ib] = ia
            bit = 1 << p_i
            portal_pair_bit[ia] = bit
            portal_pair_bit[ib] = bit
            portal_pairs_idx.append((ia, ib))
        self.portal_partner: tuple[int, ...] = tuple(portal_partner)
        self.portal_pair_bit: tuple[int, ...] = tuple(portal_pair_bit)
        self.portal_pairs_idx: tuple[tuple[int, int], ...] = tuple(portal_pairs_idx)

        for i, tid in enumerate(tids):
            t = d.tiles[tid]
            adj.append(tuple(self.tid_to_idx[nb] for nb in sorted(mm.G.neighbors(tid))))
            tile_type[i] = int(t.type)
            lv = int(t.level or 0)
            tile_level[i] = lv
            ch_val = eng.base_challenge_cost(t).get("value")
            base_challenge[i] = int(ch_val) if ch_val is not None else 0
            pc, pt, ex, ss = _tile_post_bagua_cost_and_exp(eng, t)
            post_cost[i] = int(pc)
            pre_tax[i] = int(pt)
            base_exp[i] = int(ex)
            supply_save[i] = int(ss)
            wm_bonus[i] = (int(ex) * self.wm_pct) // 100
            ev_ratio[i] = (ex / pc) if pc > 0 else 0.0
            ap_val = d.occupy_action_cost(t).get("value")
            occupy_ap[i] = int(ap_val) if ap_val is not None else 0
            reusable[i] = t.type in (305, 901)
            comp_of[i] = int(mm.mg.component_of[tid])
            if t.badge_id:
                badge_bit[i] = self.badge_id_to_bit.get(int(t.badge_id), 0)
            if t.type == 203 and t.buff_id:
                trial_buff_id[i] = int(t.buff_id)
            if t.type == 202 and d.boss_by_tile.get(tid, {}).get("grants_teleport_scroll"):
                scroll_boss[i] = True
            if t.type == 304:
                sb = d.strategic_buff_for_tile(tid)
                if sb is not None:
                    tower_kind[i] = _BUFF_NAME_TO_KIND.get(sb["buff"], BUFF_NONE)
                    tower_count[i] = int(sb["count"])
            if t.type != 305 and 1 <= lv <= 6 and ppts[lv] > 0:
                patrol_eligible[i] = True

        self.adj: tuple[tuple[int, ...], ...] = tuple(adj)
        self.tile_type: tuple[int, ...] = tuple(tile_type)
        self.tile_level: tuple[int, ...] = tuple(tile_level)
        self.base_challenge: tuple[int, ...] = tuple(base_challenge)
        self.base_exp: tuple[int, ...] = tuple(base_exp)
        self.post_cost: tuple[int, ...] = tuple(post_cost)
        self.pre_tax: tuple[int, ...] = tuple(pre_tax)
        self.supply_save: tuple[int, ...] = tuple(supply_save)
        self.wm_bonus: tuple[int, ...] = tuple(wm_bonus)
        self.ev_ratio: tuple[float, ...] = tuple(ev_ratio)
        self.occupy_ap: tuple[int, ...] = tuple(occupy_ap)
        self.reusable: tuple[bool, ...] = tuple(reusable)
        self.comp_of: tuple[int, ...] = tuple(comp_of)
        self.badge_bit: tuple[int, ...] = tuple(badge_bit)
        self.trial_buff_id: tuple[int, ...] = tuple(trial_buff_id)
        self.scroll_boss: tuple[bool, ...] = tuple(scroll_boss)
        self.tower_kind: tuple[int, ...] = tuple(tower_kind)
        self.tower_count: tuple[int, ...] = tuple(tower_count)
        self.patrol_eligible: tuple[bool, ...] = tuple(patrol_eligible)

        # Landmark index lists (100% map-agnostic)
        self.bagua_badge_idxs: tuple[int, ...] = tuple(
            i for i in range(self.n) if (self.badge_bit[i] & self.bagua_mask) != 0
        )
        self.boss_idxs: tuple[int, ...] = tuple(i for i in range(self.n) if self.tile_type[i] == 202)
        self.training_idxs: tuple[int, ...] = tuple(i for i in range(self.n) if self.tile_type[i] == 901)
        self.camp_idxs: tuple[int, ...] = tuple(i for i in range(self.n) if self.tile_type[i] == 306)
        self.merchant_idxs: tuple[int, ...] = tuple(i for i in range(self.n) if self.tile_type[i] == 302)
        self.trial_idxs: tuple[int, ...] = tuple(i for i in range(self.n) if self.tile_type[i] == 203)
        self.tablet_idxs: tuple[int, ...] = tuple(i for i in range(self.n) if self.tile_type[i] == 303)
        self.swift_tower_idxs: tuple[tuple[int, int], ...] = tuple(
            (i, self.tower_count[i]) for i in range(self.n) if self.tower_kind[i] == BUFF_SWIFT
        )
        self.supply_tower_idxs: tuple[tuple[int, int], ...] = tuple(
            (i, self.tower_count[i]) for i in range(self.n) if self.tower_kind[i] == BUFF_SUPPLY
        )
        self.wm_tower_idxs: tuple[tuple[int, int], ...] = tuple(
            (i, self.tower_count[i]) for i in range(self.n) if self.tower_kind[i] == BUFF_WM
        )
        self.l6_idxs: tuple[int, ...] = tuple(
            i for i in range(self.n) if self.tile_type[i] == 201 and self.tile_level[i] == 6
        )
        self.l5_idxs: tuple[int, ...] = tuple(
            i for i in range(self.n) if self.tile_type[i] == 201 and self.tile_level[i] == 5
        )
        self.max_normal_wm: int = max(
            (self.wm_bonus[i] for i in range(self.n) if self.tile_type[i] == 201),
            default=0,
        )
        self.max_normal_supply: int = max(
            (self.supply_save[i] for i in range(self.n) if self.tile_type[i] == 201),
            default=0,
        )

        # Pre-sorted tile indices by ev_ratio descending for exact O(N) remaining-knapsack scoring (~0.1ms)
        self.exp_tiles_sorted: tuple[int, ...] = tuple(
            sorted(
                (i for i in range(self.n) if self.base_exp[i] > 0 and self.tile_type[i] != 305),
                key=lambda i: (-self.ev_ratio[i], -self.base_exp[i], self.post_cost[i]),
            )
        )

        # Precompute all-pairs physical hex distance & portal-assisted hex distance (~0.04s in C)
        rows: list[int] = []
        cols: list[int] = []
        for u in range(self.n):
            for v in self.adj[u]:
                rows.append(u)
                cols.append(v)
        g_phys = coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(self.n, self.n)).tocsr()
        d_phys = shortest_path(g_phys, directed=False, unweighted=True)
        d_phys = np.where(np.isfinite(d_phys), d_phys, INF_DIST).astype(np.int16)
        self.dist_phys: np.ndarray = d_phys

        rows_tp = list(rows)
        cols_tp = list(cols)
        vals_tp = [1.0] * len(rows)
        for ia, ib in self.portal_pairs_idx:
            rows_tp.extend((ia, ib))
            cols_tp.extend((ib, ia))
            vals_tp.extend((1e-4, 1e-4))
        g_tp = coo_matrix((np.asarray(vals_tp, dtype=np.float64), (rows_tp, cols_tp)), shape=(self.n, self.n)).tocsr()
        d_tp = shortest_path(g_tp, directed=False)
        d_tp = np.where(np.isfinite(d_tp), np.floor(d_tp + 1e-3), INF_DIST).astype(np.int16)
        self.dist_tp: np.ndarray = d_tp

        # Precompute edge arrays for fast s-t min-cut
        u_arr: list[int] = []
        v_arr: list[int] = []
        for u in range(self.n):
            for v in self.adj[u]:
                if u < v:
                    u_arr.append(u)
                    v_arr.append(v)
        self.edge_u: np.ndarray = np.asarray(u_arr, dtype=np.int32)
        self.edge_v: np.ndarray = np.asarray(v_arr, dtype=np.int32)

    @classmethod
    def from_map_model(cls, mm: MapModel) -> "FastMap":
        cached = getattr(mm, "_breakthrough_fast_map", None)
        if cached is not None:
            return cached
        fm = cls(mm)
        setattr(mm, "_breakthrough_fast_map", fm)
        return fm


class FastState:
    """Exact bit-for-bit v4 game state operating on `FastMap` integer indices."""

    __slots__ = (
        "fm",
        "day",
        "season_over",
        "level",
        "exp",
        "purchased_exp",
        "food",
        "conquest_points",
        "scrolls",
        "weekly_cycle",
        "weekly_pool",
        "weekly_claimed_total",
        "daily_patrol_flags",
        "patrol_flags",
        "occupied",
        "occ_count",
        "patrol_level_counts",
        "badge_mask",
        "activated_portals",
        "traded_merchants",
        "trained",
        "current_team",
        "unlocked",
        "pos",
        "ap",
        "trial_cnt",
        "swift",
        "sup",
        "wm",
        "total_otm",
        "wm_bonus_total",
        "supply_saved_total",
        "camp_food_total",
        "rollover_food_total",
        "bagua_day",
        "prefix_lines",
        "actions",
    )

    def __init__(self, fm: FastMap) -> None:
        self.fm = fm
        s0 = fm.mm.s0
        self.day: int = int(s0.day)
        self.season_over: bool = False
        self.level: int = int(s0.level)
        self.exp: int = int(s0.exp)
        self.purchased_exp: int = int(s0.purchased_exp)
        self.food: int = int(s0.food)
        self.conquest_points: int = int(s0.conquest_points)
        self.scrolls: int = int(s0.teleport_scrolls)
        self.weekly_cycle: int = int(s0.weekly_cycle)
        self.weekly_pool: tuple[int, ...] = tuple(s0.weekly_pool)
        self.weekly_claimed_total: int = int(s0.weekly_claimed_total)
        self.daily_patrol_flags: int = int(s0.daily_patrol_flags)
        self.patrol_flags: int = int(s0.patrol_flags)

        self.occupied = bytearray(fm.n)
        self.occ_count: int = 0
        self.patrol_level_counts: list[int] = [0] * 7
        self.badge_mask: int = 0
        self.activated_portals: int = 0
        self.traded_merchants: set[int] = set()
        self.trained: set[int] = set()
        self.current_team: int = int(s0.current_team_id)

        self.unlocked: list[bool] = [False, False, False]
        self.pos: list[int] = [fm.start_idx, fm.start_idx, fm.start_idx]
        self.ap: list[int] = [0, 0, 0]
        self.trial_cnt: list[int] = [0, 0, 0]
        self.swift: list[int] = [0, 0, 0]
        self.sup: list[int] = [0, 0, 0]
        self.wm: list[int] = [0, 0, 0]

        for tm in s0.teams:
            tid = int(tm.team_id)
            self.unlocked[tid] = bool(tm.unlocked)
            self.pos[tid] = fm.tid_to_idx[tm.tile_id]
            self.ap[tid] = int(tm.action_times)
            self.trial_cnt[tid] = len(tm.buff_ids)
            self.swift[tid] = int(tm.buff_remaining("迅疾"))
            self.sup[tid] = int(tm.buff_remaining("兵粮"))
            self.wm[tid] = int(tm.buff_remaining("战勋"))

        for tile_id in s0.occupied_tiles:
            if tile_id in fm.tid_to_idx:
                self._mark_occupied(fm.tid_to_idx[tile_id])

        self.total_otm: int = 0
        self.wm_bonus_total: int = 0
        self.supply_saved_total: int = 0
        self.camp_food_total: int = 0
        self.rollover_food_total: int = 0
        self.bagua_day: int | None = None
        self.prefix_lines: list[str] = ["Day1"]
        self.actions: list[tuple[Any, ...]] = []

    def clone(self) -> "FastState":
        c = FastState.__new__(FastState)
        c.fm = self.fm
        c.day = self.day
        c.season_over = self.season_over
        c.level = self.level
        c.exp = self.exp
        c.purchased_exp = self.purchased_exp
        c.food = self.food
        c.conquest_points = self.conquest_points
        c.scrolls = self.scrolls
        c.weekly_cycle = self.weekly_cycle
        c.weekly_pool = self.weekly_pool
        c.weekly_claimed_total = self.weekly_claimed_total
        c.daily_patrol_flags = self.daily_patrol_flags
        c.patrol_flags = self.patrol_flags
        c.occupied = bytearray(self.occupied)
        c.occ_count = self.occ_count
        c.patrol_level_counts = list(self.patrol_level_counts)
        c.badge_mask = self.badge_mask
        c.activated_portals = self.activated_portals
        c.traded_merchants = set(self.traded_merchants)
        c.trained = set(self.trained)
        c.current_team = self.current_team
        c.unlocked = list(self.unlocked)
        c.pos = list(self.pos)
        c.ap = list(self.ap)
        c.trial_cnt = list(self.trial_cnt)
        c.swift = list(self.swift)
        c.sup = list(self.sup)
        c.wm = list(self.wm)
        c.total_otm = self.total_otm
        c.wm_bonus_total = self.wm_bonus_total
        c.supply_saved_total = self.supply_saved_total
        c.camp_food_total = self.camp_food_total
        c.rollover_food_total = self.rollover_food_total
        c.bagua_day = self.bagua_day
        c.prefix_lines = self.prefix_lines  # immutable reference to prefix
        c.actions = list(self.actions)
        return c

    @classmethod
    def from_sim_session(cls, sim: SimSession) -> tuple[FastMap, "FastState"]:
        """Convert ANY live `SimSession` (Day 1, Day 14, Day 24, Lv1 or Lv190) into `(FastMap, FastState)`."""
        fm = FastMap.from_map_model(sim.mm)
        st = cls(fm)
        gs = sim.s
        st.day = int(gs.day)
        st.season_over = bool(sim.eng.season_over(gs))
        st.level = int(gs.level)
        st.exp = int(gs.exp)
        st.purchased_exp = int(gs.purchased_exp)
        st.food = int(gs.food)
        st.conquest_points = int(gs.conquest_points)
        st.scrolls = int(gs.teleport_scrolls)
        st.weekly_cycle = int(gs.weekly_cycle)
        st.weekly_pool = tuple(gs.weekly_pool)
        st.weekly_claimed_total = int(gs.weekly_claimed_total)
        st.daily_patrol_flags = int(gs.daily_patrol_flags)
        st.patrol_flags = int(gs.patrol_flags)

        st.occupied = bytearray(fm.n)
        st.occ_count = 0
        st.patrol_level_counts = [0] * 7
        for tid in gs.occupied_tiles:
            idx = fm.tid_to_idx.get(tid)
            if idx is not None:
                st._mark_occupied(idx)

        st.badge_mask = 0
        for bid in gs.collected_badges:
            st.badge_mask |= fm.badge_id_to_bit.get(int(bid), 0)

        st.activated_portals = 0
        for p_i, (pa, pb) in enumerate(fm.mm.portal_pairs):
            if min(pa, pb) in gs.activated_teleport_groups:
                st.activated_portals |= (1 << p_i)

        st.traded_merchants = {fm.tid_to_idx[tid] for tid in gs.traded_merchants if tid in fm.tid_to_idx}
        st.trained = {fm.tid_to_idx[tid] for tid in gs.training_first_cleared if tid in fm.tid_to_idx}
        st.current_team = int(gs.current_team_id)

        st.unlocked = [False, False, False]
        st.pos = [fm.start_idx, fm.start_idx, fm.start_idx]
        st.ap = [0, 0, 0]
        st.trial_cnt = [0, 0, 0]
        st.swift = [0, 0, 0]
        st.sup = [0, 0, 0]
        st.wm = [0, 0, 0]
        for tm in gs.teams:
            tid = int(tm.team_id)
            st.unlocked[tid] = bool(tm.unlocked)
            st.pos[tid] = fm.tid_to_idx[tm.tile_id]
            st.ap[tid] = int(tm.action_times)
            st.trial_cnt[tid] = len(tm.buff_ids)
            st.swift[tid] = int(tm.buff_remaining("迅疾"))
            st.sup[tid] = int(tm.buff_remaining("兵粮"))
            st.wm[tid] = int(tm.buff_remaining("战勋"))

        st.total_otm = int(sim.total_otm)
        st.wm_bonus_total = int(sim.wm_gained)
        st.supply_saved_total = int(sim.supply_saved)
        st.camp_food_total = int(sim.camp_food_gained)
        st.rollover_food_total = int(sim.rollover_food)
        st.bagua_day = sim.bagua_day
        st.prefix_lines = list(sim.lines)
        st.actions = []
        return fm, st

    # ---- Fast queries ----
    @property
    def pure_exp(self) -> int:
        return self.exp - self.purchased_exp

    @property
    def has_bagua(self) -> bool:
        return (self.badge_mask & self.fm.bagua_mask) == self.fm.bagua_mask

    @property
    def has_konoha(self) -> bool:
        km = self.fm.konoha_mask
        return km != 0 and (self.badge_mask & km) == km

    @property
    def move_occ_cost(self) -> int:
        return self.fm.move_occ_post if self.has_bagua else self.fm.move_occ_pre

    @property
    def move_unocc_cost(self) -> int:
        return self.fm.move_unocc_post if self.has_bagua else self.fm.move_unocc_pre

    def unlocked_teams(self) -> list[int]:
        return [t for t in range(3) if self.unlocked[t]]

    def team_ap_avail(self, t: int) -> int:
        return self.ap[t] + self.swift[t]

    def _mark_occupied(self, idx: int) -> None:
        if not self.occupied[idx]:
            self.occupied[idx] = 1
            self.occ_count += 1
            if self.fm.patrol_eligible[idx]:
                self.patrol_level_counts[self.fm.tile_level[idx]] += 1

    def challenge_food(self, t: int, idx: int) -> int:
        base = self.fm.base_challenge[idx]
        if base == 0:
            return 0
        disc = (self.fm.bagua_disc if self.has_bagua else 0.0) + (self.fm.supply_disc if self.sup[t] > 0 else 0.0)
        return int(round(base * (1.0 + disc)))

    def can_initiate_occupy(self, t: int, idx: int) -> bool:
        need = self.fm.occupy_ap[idx]
        if need == 0:
            return True
        if self.swift[t] > 0:
            return (self.ap[t] + self.swift[t]) > 0
        return self.ap[t] >= need

    def can_take_trial(self, t: int, idx: int) -> bool:
        if self.fm.trial_buff_id[idx] != 0:
            return self.trial_cnt[t] < self.fm.max_trial_buffs
        return True

    def patrol_reward_now(self) -> int:
        if self.season_over or self.occ_count < 5:
            return 0
        if self.daily_patrol_flags <= 0 and self.patrol_flags <= 0:
            return 0
        cap = self.fm.patrol_cap_by_level[min(self.level, self.fm.max_cfg_level)]
        rem = cap
        base = 0
        counts = self.patrol_level_counts
        pts = self.fm.patrol_pts_by_level
        for lv in range(6, 0, -1):
            c = counts[lv]
            if c > 0:
                take = c if c <= rem else rem
                base += take * pts[lv]
                rem -= take
                if rem == 0:
                    break
        if base == 0:
            return 0
        if self.has_konoha:
            return base + (base * 10) // 100
        return base

    def can_trade_now(self) -> bool:
        if self.conquest_points >= self.fm.merchant_price:
            return True
        return (self.conquest_points + self.patrol_reward_now()) >= self.fm.merchant_price

    def exact_remaining_knapsack_score(self) -> float:
        """Exact unbiased total EXP estimate: `pure_exp + fractional knapsack over CURRENTLY UNOCCUPIED tiles`.

        Unlike `pure_exp + rem_food * lam`, this is 100% invariant to whether high-EV
        tiles (L6/L5/302) were captured early by idle teams or left for the sweep!
        """
        fm = self.fm
        occ = self.occupied
        rem_f = float(self.projected_remaining_food())
        # Include remaining unclaimed camps at current stage food and unused scrolls (~65f value each)
        cf_now = fm.camp_food_by_day[min(fm.season_days, self.day)]
        for c in fm.camp_idxs:
            if not occ[c]:
                rem_f += float(cf_now - fm.post_cost[c])
        rem_f += float(self.scrolls) * 65.0
        # Cap by remaining total 3-team AP capacity so AP-starved late states are penalized accurately!
        rem_days = max(0, fm.season_days - self.day)
        rem_ap = sum(self.team_ap_avail(t) + fm.daily_ap_recovery * rem_days for t in self.unlocked_teams())
        rem_f = min(rem_f, float(rem_ap * 150))
        # Include exact remaining unclaimed weekly EXP (current pool + future cycles) so states on different days compare 100% fairly!
        rem_weekly = sum(self.weekly_pool)
        cur_cyc = self.weekly_cycle
        for d in range(self.day + 1, fm.season_days + 1):
            c_d = fm.cycle_by_day[d]
            if c_d != cur_cyc:
                cur_cyc = c_d
                rem_weekly += fm.weekly_total

        if rem_f <= 0.0:
            return float(self.pure_exp + rem_weekly)
        tot = float(self.pure_exp + rem_weekly)
        post_c = fm.post_cost
        base_e = fm.base_exp
        for u in fm.exp_tiles_sorted:
            if occ[u]:
                continue
            c = post_c[u]
            if rem_f >= c:
                rem_f -= c
                tot += base_e[u]
            else:
                if c > 0 and rem_f > 0.0:
                    tot += base_e[u] * (rem_f / c)
                break
        return tot
    def projected_remaining_food(self) -> int:
        """Capture-aware projected remaining food (current food + future daily rollovers with weekly + capture EXP)."""
        fm = self.fm
        exp = self.exp + sum(self.weekly_pool)
        total = self.food
        max_df_lv = fm.max_daily_food_level
        lam = fm.lam
        for d in range(self.day, fm.season_days):
            lv = min(exp // fm.exp_per_level + 1, fm.max_cfg_level)
            df = fm.daily_food_by_level[lv]
            total += df
            if lv < max_df_lv:
                # Account for steady capture EXP (~df * lam per day) so Lv1 tier-crossing days are accurate!
                exp += int(df * lam)
            if fm.cycle_by_day[d + 1] != fm.cycle_by_day[d]:
                exp += fm.weekly_total
        return total

    # ---- Exact v4 Movement BFS ----
    def occ_bfs_cost(self, src: int, dst: int) -> tuple[int, int, str]:
        """Exact walking cost `(total_food, otm_food, family)` from `src` to `dst`."""
        if src == dst:
            return 0, 0, ""
        fm = self.fm
        occ = self.occupied
        adj = fm.adj
        mv_occ = self.move_occ_cost
        mv_unocc = self.move_unocc_cost

        # O(1) continuous expansion fast path
        if occ[src] and not occ[dst] and dst in adj[src]:
            return mv_unocc, 0, "CONTINUOUS_EXPANSION"

        if occ[dst]:
            if not fm.reusable[dst]:
                return INF_INT, INF_INT, ""
            # BFS over occupied nodes to reusable occupied dst
            dist = {src: 0}
            q = deque([src])
            while q:
                u = q.popleft()
                du = dist[u] + 1
                for v in adj[u]:
                    if occ[v] and v not in dist:
                        if v == dst:
                            c = du * mv_occ
                            return c, c, "OWN_TERRITORY_MOVE"
                        dist[v] = du
                        q.append(v)
            return INF_INT, INF_INT, ""

        # dst is unoccupied: must reach an occupied neighbor of dst in steps >= 1
        targets = [nb for nb in adj[dst] if occ[nb]]
        if not targets:
            return INF_INT, INF_INT, ""
        target_set = set(targets)
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            du = dist[u] + 1
            for v in adj[u]:
                if occ[v] and v not in dist:
                    if v in target_set:
                        otm = du * mv_occ
                        return otm + mv_unocc, otm, "OWN_TERRITORY_MOVE"
                    dist[v] = du
                    q.append(v)
        return INF_INT, INF_INT, ""

    def owned_bfs_all(self, src: int) -> dict[int, int]:
        """BFS distances from `src` over all reachable `occupied` tiles (strictly physical hex edges)."""
        occ = self.occupied
        adj = self.fm.adj
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            du = dist[u] + 1
            for v in adj[u]:
                if occ[v] and v not in dist:
                    dist[v] = du
                    q.append(v)
        return dist

    def flying_reachable_set(self, t: int) -> set[int]:
        """Exact v4 Flying Raijin targets (strictly physical hex-connected owned component, NO portals)."""
        if self.scrolls <= 0 or not self.unlocked[t]:
            return set()
        src = self.pos[t]
        occ = self.occupied
        if not occ[src]:
            return set()
        adj = self.fm.adj
        reusable = self.fm.reusable
        seen = {src}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if occ[v] and v not in seen:
                    seen.add(v)
                    q.append(v)
        out: set[int] = set()
        for u in seen:
            for nb in adj[u]:
                if not occ[nb]:
                    out.add(nb)
            if reusable[u] and u != src:
                out.add(u)
        out.discard(src)
        return out

    def can_fly_to(self, t: int, dst: int) -> bool:
        if self.scrolls <= 0 or not self.unlocked[t]:
            return False
        src = self.pos[t]
        occ = self.occupied
        if src == dst or not occ[src]:
            return False
        fm = self.fm
        if fm.comp_of[src] != fm.comp_of[dst]:
            return False
        if occ[dst] and not fm.reusable[dst]:
            return False
        if not occ[dst]:
            targets = {nb for nb in fm.adj[dst] if occ[nb]}
            if not targets:
                return False
            if src in targets:
                return True
        else:
            targets = {dst}
        seen = {src}
        q = deque([src])
        adj = fm.adj
        while q:
            u = q.popleft()
            for v in adj[u]:
                if occ[v] and v not in seen:
                    if v in targets:
                        return True
                    seen.add(v)
                    q.append(v)
        return False

    def occ_portal_plan(self, src: int, dst: int) -> tuple[int, list[tuple[str, int]] | None]:
        """Min-food plan from `src` to `dst` using occupied tiles + occupied fixed portals."""
        if src == dst:
            return 0, []
        fm = self.fm
        occ = self.occupied
        adj = fm.adj
        mv_occ = self.move_occ_cost
        mv_unocc = self.move_unocc_cost

        if dst in adj[src] and (occ[src] or occ[dst]):
            if occ[dst] and not fm.reusable[dst]:
                return INF_INT, None
            c = mv_occ if occ[dst] else mv_unocc
            return c, [("MOV" if occ[dst] else "CAP", dst)]

        # Fast same-component check without portals first
        if fm.comp_of[src] == fm.comp_of[dst]:
            c0, _, _ = self.occ_bfs_cost(src, dst)
            if c0 < INF_INT and c0 <= mv_unocc + 3 * mv_occ:
                return c0, [("MOV" if occ[dst] else "CAP", dst)]

        dist: dict[int, int] = {src: 0}
        par: dict[int, tuple[int, str] | None] = {src: None}
        pq: list[tuple[int, int]] = [(0, src)]
        partner = fm.portal_partner
        while pq:
            cost, u = heapq.heappop(pq)
            if u == dst:
                tps: list[int] = []
                cur = dst
                while par[cur] is not None:
                    prev, kind = par[cur]  # type: ignore[misc]
                    if kind == "TP":
                        tps.append(prev)
                    cur = prev
                tps.reverse()
                ops: list[tuple[str, int]] = [("TP", pa) for pa in tps]
                ops.append(("MOV" if occ[dst] else "CAP", dst))
                return cost, ops
            if cost > dist.get(u, INF_INT):
                continue
            for v in adj[u]:
                if v == dst and (occ[u] or occ[dst]):
                    if occ[dst] and not fm.reusable[dst]:
                        continue
                    nc = cost + (mv_occ if occ[dst] else mv_unocc)
                    if nc < dist.get(v, INF_INT):
                        dist[v] = nc
                        par[v] = (u, "STEP")
                        heapq.heappush(pq, (nc, v))
                elif occ[v]:
                    nc = cost + mv_occ
                    if nc < dist.get(v, INF_INT):
                        dist[v] = nc
                        par[v] = (u, "STEP")
                        heapq.heappush(pq, (nc, v))
            pb = partner[u]
            if pb >= 0 and occ[u] and (occ[pb] or pb == dst):
                if cost < dist.get(pb, INF_INT):
                    dist[pb] = cost
                    par[pb] = (u, "TP")
                    heapq.heappush(pq, (cost, pb))
        return INF_INT, None

    # ---- Exact v4 State Transitions ----
    def _relevel(self) -> None:
        fm = self.fm
        new_lv = min(self.exp // fm.exp_per_level + 1, fm.max_level)
        if new_lv != self.level:
            self.level = new_lv
            for tid_u, req_lv in fm.unlock_levels:
                if self.level >= req_lv and not self.unlocked[tid_u]:
                    self.unlocked[tid_u] = True
                    self.pos[tid_u] = self.pos[self.current_team]
                    self.ap[tid_u] = fm.new_team_spawn_ap

    def select_team(self, t: int) -> None:
        if self.season_over or not self.unlocked[t]:
            raise ValueError(f"Cannot select team {t}")
        if self.current_team != t:
            self.current_team = t
            self.actions.append(("SELECT_TEAM", t, None, None))

    def buy_level(self, t: int, amount: int) -> None:
        if self.season_over or self.day != 1:
            raise ValueError("BUY_LEVEL only legal on Day 1")
        if amount <= 0 or amount % self.fm.exp_per_level != 0:
            raise ValueError(f"Invalid BUY_LEVEL amount {amount}")
        if not self.unlocked[t]:
            raise ValueError(f"Team {t} not unlocked")
        p = self.pos[t]
        if not self.occupied[p] and not any(self.occupied[nb] for nb in self.fm.adj[p]):
            raise ValueError("BUY_LEVEL anchor not on owned/frontier")
        self.current_team = t
        self.exp += amount
        self.purchased_exp += amount
        self._relevel()
        self.actions.append(("BUY_LEVEL", t, None, amount))

    def claim_weekly(self, amount: int) -> None:
        if self.season_over or amount not in self.weekly_pool:
            raise ValueError(f"Weekly amount {amount} unavailable in {self.weekly_pool}")
        lst = list(self.weekly_pool)
        lst.remove(amount)
        self.weekly_pool = tuple(lst)
        self.weekly_claimed_total += amount
        self.exp += amount
        self._relevel()
        self.actions.append(("CLAIM_WEEKLY", 0, None, amount))

    def claim_all_weekly(self) -> None:
        while self.weekly_pool:
            self.claim_weekly(max(self.weekly_pool))

    def patrol(self) -> bool:
        pts = self.patrol_reward_now()
        if pts <= 0:
            return False
        if self.daily_patrol_flags > 0:
            self.daily_patrol_flags -= 1
        else:
            self.patrol_flags -= 1
        self.conquest_points += pts
        self.actions.append(("PATROL", 0, None, None))
        return True

    def end_day(self, *, auto_weekly: bool = True, auto_patrol: bool = True) -> None:
        if self.season_over:
            raise ValueError("Season already over")
        if auto_weekly:
            self.claim_all_weekly()
        if auto_patrol and self.daily_patrol_flags > 0:
            self.patrol()
        fm = self.fm
        if self.day >= fm.season_days:
            self.day += 1
            self.season_over = True
            self.actions.append(("END_DAY", 0, None, None))
            return
        self.day += 1
        cyc = fm.cycle_by_day[self.day]
        if cyc != self.weekly_cycle:
            self.weekly_cycle = cyc
            self.weekly_pool = fm.weekly_items
        grant = fm.daily_food_by_level[min(self.level, fm.max_cfg_level)]
        self.food += grant
        self.rollover_food_total += grant
        for t in range(3):
            if self.unlocked[t]:
                self.ap[t] = min(self.ap[t] + fm.daily_ap_recovery, fm.max_ap)
        self.daily_patrol_flags = 1
        self.actions.append(("END_DAY", 0, None, None))

    def close_remaining_days(self) -> None:
        while not self.season_over:
            self.end_day()

    def move_only(self, t: int, dst: int, *, fly: bool = False) -> bool:
        if self.season_over or not self.unlocked[t]:
            return False
        src = self.pos[t]
        if src == dst:
            return not fly
        if fly:
            if not self.can_fly_to(t, dst):
                return False
            self.current_team = t
            self.scrolls -= 1
            self.pos[t] = dst
            self.actions.append(("SCROLL_TELEPORT", t, dst, "FLYING_RAIJIN"))
            return True
        cost, otm, fam = self.occ_bfs_cost(src, dst)
        if cost >= INF_INT or cost > self.food:
            return False
        self.current_team = t
        self.food -= cost
        self.total_otm += otm
        self.pos[t] = dst
        self.actions.append(("MOVE", t, dst, fam))
        return True

    def fixed_teleport(self, t: int, portal_a: int, *, wait: bool = True, fly: bool = False) -> bool:
        fm = self.fm
        pb = fm.portal_partner[portal_a]
        if pb < 0 or self.season_over or not self.unlocked[t]:
            return False
        if self.pos[t] != portal_a:
            if fly:
                if not self.move_only(t, portal_a, fly=True):
                    return False
            else:
                while not self.move_only(t, portal_a):
                    if not wait or self.day >= fm.season_days:
                        return False
                    if self.occ_bfs_cost(self.pos[t], portal_a)[0] >= INF_INT:
                        return False
                    self.end_day()
        self.current_team = t
        self._mark_occupied(portal_a)
        self._mark_occupied(pb)
        self.activated_portals |= fm.portal_pair_bit[portal_a]
        if fm.teleport_consumes_buff:
            if self.swift[t] > 0:
                self.swift[t] -= 1
            if self.sup[t] > 0:
                self.sup[t] -= 1
            if self.wm[t] > 0:
                self.wm[t] -= 1
        self.pos[t] = pb
        self.actions.append(("TELEPORT", t, pb, "FIXED_TELEPORT"))
        return True

    def capture_here(self, t: int) -> bool:
        if self.season_over or not self.unlocked[t]:
            return False
        idx = self.pos[t]
        fm = self.fm
        tp = fm.tile_type[idx]
        if tp == 305:
            return False
        if tp == 901:
            if idx in self.trained:
                return False
            self.current_team = t
            had_sw = self.swift[t] > 0
            had_sup = self.sup[t] > 0
            had_wm = self.wm[t] > 0
            base = fm.training_full_exp
            bonus = (base * fm.wm_pct) // 100 if had_wm else 0
            self.wm_bonus_total += bonus
            self.exp += base + bonus
            self.trained.add(idx)
            self._mark_occupied(idx)
            if had_sw:
                self.swift[t] -= 1
            if had_sup:
                self.sup[t] -= 1
            if had_wm:
                self.wm[t] -= 1
            self._relevel()
            self.actions.append(("TRAIN", t, idx, None))
            return True

        if self.occupied[idx]:
            return False
        if not self.can_take_trial(t, idx) or not self.can_initiate_occupy(t, idx):
            return False

        if tp == 302:
            if idx in self.traded_merchants:
                return False
            if self.conquest_points < fm.merchant_price:
                if not self.patrol() or self.conquest_points < fm.merchant_price:
                    return False
            self.current_team = t
            had_sw = self.swift[t] > 0
            had_sup = self.sup[t] > 0
            had_wm = self.wm[t] > 0
            need_ap = fm.occupy_ap[idx]
            if need_ap > 0 and not had_sw:
                self.ap[t] -= need_ap
            self.conquest_points -= fm.merchant_price
            self.traded_merchants.add(idx)
            self._mark_occupied(idx)
            base = fm.base_exp[idx]
            bonus = (base * fm.wm_pct) // 100 if had_wm else 0
            self.wm_bonus_total += bonus
            self.exp += base + bonus
            if had_sw:
                self.swift[t] -= 1
            if had_sup:
                self.sup[t] -= 1
            if had_wm:
                self.wm[t] -= 1
            self._relevel()
            self.actions.append(("TRADE", t, idx, None))
            return True

        # Standard OCCUPY (201, 202, 203, 303, 304, 306)
        ch_food = self.challenge_food(t, idx)
        if self.food < ch_food:
            return False
        self.current_team = t
        had_bagua = self.has_bagua
        had_sw = self.swift[t] > 0
        had_sup = self.sup[t] > 0
        had_wm = self.wm[t] > 0

        self.food -= ch_food
        if had_sup:
            self.supply_saved_total += fm.supply_save[idx]
        need_ap = fm.occupy_ap[idx]
        if need_ap > 0 and not had_sw:
            self.ap[t] -= need_ap

        self._mark_occupied(idx)
        base = fm.base_exp[idx]
        bonus = (base * fm.wm_pct) // 100 if had_wm else 0
        self.wm_bonus_total += bonus
        self.exp += base + bonus

        bbit = fm.badge_bit[idx]
        if bbit:
            self.badge_mask |= bbit
            if not had_bagua and self.has_bagua:
                self.bagua_day = self.day

        if fm.scroll_boss[idx] and self.scrolls < fm.scroll_cap:
            self.scrolls += 1

        if tp == 306:
            self.ap[t] = min(self.ap[t] + 1, fm.max_ap)
            cf = fm.camp_food_by_day[self.day]
            self.food += cf
            self.camp_food_total += cf

        if fm.trial_buff_id[idx] != 0:
            self.trial_cnt[t] += 1

        # GRANT_AFTER_CONSUME: decrement pre-action active kinds FIRST, then grant tower buff
        if had_sw:
            self.swift[t] -= 1
        if had_sup:
            self.sup[t] -= 1
        if had_wm:
            self.wm[t] -= 1

        tk = fm.tower_kind[idx]
        if tk == BUFF_SWIFT:
            self.swift[t] += fm.tower_count[idx]
        elif tk == BUFF_SUPPLY:
            self.sup[t] += fm.tower_count[idx]
        elif tk == BUFF_WM:
            self.wm[t] += fm.tower_count[idx]

        self._relevel()
        self.actions.append(("OCCUPY", t, idx, None))
        return True

    def move_and_capture(
        self,
        t: int,
        target: int,
        *,
        wait: bool = True,
        fly: bool = False,
        allow_portal: bool = False,
    ) -> bool:
        """Atomically move (or fly / portal) team `t` to `target` and capture/trade/train/teleport."""
        if self.season_over or not self.unlocked[t]:
            return False
        if self.occupied[target]:
            return True
        fm = self.fm
        if not self.can_take_trial(t, target):
            return False

        # Handle portal target directly
        if fm.tile_type[target] == 305:
            return self.fixed_teleport(t, target, wait=wait, fly=fly)

        # If cross-component or portal allowed, plan portal hops first
        if allow_portal and not fly:
            mv_c, ops = self.occ_portal_plan(self.pos[t], target)
            if ops is None or mv_c >= INF_INT:
                return False
            if len(ops) > 1:
                snap = self.clone()
                for kind, node in ops:
                    if kind == "TP":
                        if not snap.fixed_teleport(t, node, wait=wait):
                            return False
                if not snap.move_and_capture(t, target, wait=wait, fly=False, allow_portal=False):
                    return False
                self._copy_from(snap)
                return True

        snap = self.clone()
        if fly:
            if not snap.move_only(t, target, fly=True):
                return False
        while True:
            # Check move + challenge affordability now
            if snap.pos[t] == target:
                mv_c = 0
            else:
                mv_c, _, _ = snap.occ_bfs_cost(snap.pos[t], target)
                if mv_c >= INF_INT:
                    return False
            ch_c = snap.challenge_food(t, target)
            need_trade = fm.tile_type[target] == 302
            ok_trade = (not need_trade) or snap.can_trade_now()
            if (
                snap.food >= mv_c + ch_c
                and snap.can_initiate_occupy(t, target)
                and ok_trade
            ):
                break
            if not wait or snap.day >= fm.season_days:
                return False
            if need_trade and not ok_trade and snap.occ_count < 5:
                return False
            snap.end_day()

        if snap.pos[t] != target:
            if not snap.move_only(t, target, fly=False):
                return False
        if not snap.capture_here(t):
            return False
        self._copy_from(snap)
        return True

    def _copy_from(self, other: "FastState") -> None:
        self.day = other.day
        self.season_over = other.season_over
        self.level = other.level
        self.exp = other.exp
        self.purchased_exp = other.purchased_exp
        self.food = other.food
        self.conquest_points = other.conquest_points
        self.scrolls = other.scrolls
        self.weekly_cycle = other.weekly_cycle
        self.weekly_pool = other.weekly_pool
        self.weekly_claimed_total = other.weekly_claimed_total
        self.daily_patrol_flags = other.daily_patrol_flags
        self.patrol_flags = other.patrol_flags
        self.occupied = other.occupied
        self.occ_count = other.occ_count
        self.patrol_level_counts = other.patrol_level_counts
        self.badge_mask = other.badge_mask
        self.activated_portals = other.activated_portals
        self.traded_merchants = other.traded_merchants
        self.trained = other.trained
        self.current_team = other.current_team
        self.unlocked = other.unlocked
        self.pos = other.pos
        self.ap = other.ap
        self.trial_cnt = other.trial_cnt
        self.swift = other.swift
        self.sup = other.sup
        self.wm = other.wm
        self.total_otm = other.total_otm
        self.wm_bonus_total = other.wm_bonus_total
        self.supply_saved_total = other.supply_saved_total
        self.camp_food_total = other.camp_food_total
        self.rollover_food_total = other.rollover_food_total
        self.bagua_day = other.bagua_day
        self.actions = other.actions

    def to_route_lines(self) -> list[str]:
        """Serialize prefix + suffix actions into exact sealed v4 `.txt` lines."""
        fm = self.fm
        idx_to_tid = fm.idx_to_tid
        lines = list(self.prefix_lines)
        # Determine current day tracked by prefix lines
        cur_day = 1
        for ln in lines:
            s = ln.strip()
            if s.startswith("Day"):
                cur_day = int(s[3:].split()[0].rstrip(":"))
        for kind, t, idx, extra in self.actions:
            if kind == "END_DAY":
                lines.append("END_DAY")
                cur_day += 1
                if cur_day <= fm.season_days:
                    lines.append(f"Day{cur_day}")
            elif kind == "PATROL":
                lines.append("PATROL")
            elif kind == "CLAIM_WEEKLY":
                lines.append(f"CLAIM_WEEKLY {extra}")
            elif kind == "BUY_LEVEL":
                lines.append(f"BUY_LEVEL T{t} {extra}")
            elif kind == "SELECT_TEAM":
                lines.append(f"SELECT_TEAM T{t}")
            elif kind in ("MOVE", "SCROLL_TELEPORT"):
                lines.append(f"{kind} T{t} {idx_to_tid[idx]} {extra}")
            elif kind == "TELEPORT":
                lines.append(f"TELEPORT T{t} {idx_to_tid[idx]}")
            elif kind in ("OCCUPY", "TRADE", "TRAIN"):
                lines.append(f"{kind} T{t} {idx_to_tid[idx]}")
            else:
                raise ValueError(f"Unknown FastState action kind {kind}")
        return lines


class FastV4Sim:
    """High-level helper utilities & exact parity self-tester for `FastState`."""

    @staticmethod
    def verify_parity_against_rules_engine(
        mm: MapModel,
        state: FastState,
    ) -> dict[str, Any]:
        """Replay `state.to_route_lines()` through sealed `RulesEngine` and assert 100% exact parity."""
        lines = state.to_route_lines()
        eng = make_solver_engine(
            mm.season_id,
            playable_days=mm.playable_days,
            starting_food=mm.s0.food,
            start_grid_override=mm.start_tile,
            tower_buff_override=mm.tower_buff_override,
            weekly_plan=POLICY_OPTIMISTIC_100,
        )
        s = eng.initial_state()
        total_otm = 0
        wm_bonus = 0
        supply_saved = 0
        camp_food = 0
        rollover_food = 0
        for act in parse_txt_route_actions(lines):
            k = act["kind"]
            t = act.get("team_id")
            u = act.get("target_tile_id")
            if k == "BUY_LEVEL":
                s = apply_buy_level(eng, s, t, act["amount"])
            elif k == "SELECT_TEAM":
                if s.current_team_id != t:
                    s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=t), allow_gaps=False).state
            elif k == "CLAIM_WEEKLY":
                s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
            elif k == "PATROL":
                s = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
            elif k == "END_DAY":
                fb = s.food
                r = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False)
                rollover_food += max(0, r.state.food - fb)
                s = r.state
            else:
                if s.current_team_id != t:
                    s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=t), allow_gaps=False).state
                fam = MovementFamily[act["family"]] if act.get("family") else None
                had_sup = s.team(t).buff_remaining("兵粮") > 0
                r = eng.apply(s, Action(ActionKind[k], team_id=t, target_tile_id=u, family=fam), allow_gaps=False)
                if k == "MOVE":
                    base_mv = eng.move_food_cost(s, u)
                    otm_this = r.food_spent if u in s.occupied_tiles else max(0, r.food_spent - base_mv)
                    total_otm += otm_this
                if k in ("OCCUPY", "TRADE", "TRAIN"):
                    if r.breakdown and r.breakdown.war_merit_bonus_exp:
                        wm_bonus += r.breakdown.war_merit_bonus_exp
                    if had_sup:
                        supply_saved += mm.supply_save.get(u, 0)
                    if k == "OCCUPY" and mm.d.tiles[u].type == 306:
                        camp_food += r.state.food - s.food + r.food_spent
                s = r.state

        checks = {
            "day": (state.day, s.day),
            "level": (state.level, s.level),
            "exp": (state.exp, s.exp),
            "purchased_exp": (state.purchased_exp, s.purchased_exp),
            "pure_exp": (state.pure_exp, s.pure_exp),
            "food": (state.food, s.food),
            "conquest_points": (state.conquest_points, s.conquest_points),
            "scrolls": (state.scrolls, s.teleport_scrolls),
            "occ_count": (state.occ_count, len(s.occupied_tiles)),
            "total_otm": (state.total_otm, total_otm),
            "wm_bonus": (state.wm_bonus_total, wm_bonus),
            "supply_saved": (state.supply_saved_total, supply_saved),
            "camp_food": (state.camp_food_total, camp_food),
            "rollover_food": (state.rollover_food_total, rollover_food),
            "weekly_claimed": (state.weekly_claimed_total, s.weekly_claimed_total),
        }
        mismatches = {k: v for k, v in checks.items() if v[0] != v[1]}
        if mismatches:
            raise AssertionError(f"FastState vs RulesEngine parity mismatch: {mismatches}")
        return {"ok": True, "checked_fields": len(checks), "pure_exp": s.pure_exp, "food_left": s.food}


# =============================================================================
# 2. CLEAN MAP-AGNOSTIC PRE-BAGUA OPENING & CAMP-STAGE FRONTIER PAVER
# =============================================================================


def _shortest_corridor_nodes(
    fm: FastMap,
    state: FastState,
    src: int,
    dst: int,
    *,
    avoid: set[int] = frozenset(),
    allow_portal: bool = True,
    pre_bagua: bool = False,
) -> list[int] | None:
    """Weighted shortest path from `src` to `dst` minimizing food-equivalent regret."""
    if src == dst:
        return [src]
    occ = state.occupied
    adj = fm.adj
    partner = fm.portal_partner
    lam = fm.lam
    mv_occ = state.move_occ_cost

    dist: dict[int, float] = {src: 0.0}
    par: dict[int, int | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if u == dst:
            path = []
            cur: int | None = dst
            while cur is not None:
                path.append(cur)
                cur = par[cur]
            path.reverse()
            return path
        if d_u > dist.get(u, 1e18):
            continue
        for v in adj[u]:
            if v != dst and v in avoid:
                continue
            if not occ[v] and fm.tile_type[v] == 302 and state.occ_count < 5 and state.conquest_points < fm.merchant_price:
                continue
            if occ[v]:
                w = float(mv_occ) * (2.5 if pre_bagua else 3.2)
            else:
                if pre_bagua:
                    w = float(fm.pre_tax[v]) + max(0.0, fm.post_cost[v] - fm.base_exp[v] / lam) + 1.0
                else:
                    if fm.tile_type[v] == 306:
                        w = 0.5
                    elif fm.tile_type[v] == 302:
                        w = 0.8
                    else:
                        w = max(0.0, fm.post_cost[v] - fm.base_exp[v] / lam) + 1.5
            nd = d_u + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                par[v] = u
                heapq.heappush(pq, (nd, v))
        if allow_portal:
            pb = partner[u]
            if pb >= 0 and (pb == dst or pb not in avoid):
                nd = d_u + (0.05 if occ[u] else 42.0)
                if nd < dist.get(pb, 1e18):
                    dist[pb] = nd
                    par[pb] = u
                    heapq.heappush(pq, (nd, pb))
    return None


def _execute_path(
    state: FastState,
    t: int,
    path: list[int],
    *,
    stop_before_last: bool = False,
    skip_avoid: set[int] = frozenset(),
) -> bool:
    """Walk team `t` along a node path, capturing fresh tiles and crossing portals cleanly."""
    fm = state.fm
    end_k = len(path) - 1 if stop_before_last else len(path)
    i = 1
    while i < end_k:
        u = path[i]
        prev = path[i - 1]
        if fm.portal_partner[prev] == u:
            if not state.fixed_teleport(t, prev, wait=True):
                return False
            i += 1
            continue
        if state.occupied[u]:
            i += 1
            continue
        if u in skip_avoid:
            return False
        if fm.tile_type[u] == 305:
            # Only step onto 305 if next step crosses it
            if i + 1 < len(path) and fm.portal_partner[u] == path[i + 1]:
                if not state.fixed_teleport(t, u, wait=True):
                    return False
                i += 2
                continue
            return False
        if not state.move_and_capture(t, u, wait=True, allow_portal=True):
            return False
        i += 1
    return True


def _execute_parallel_paths(
    state: FastState,
    team_paths: dict[int, list[int]],
    *,
    stop_before_last: set[int] | None = None,
    skip_avoid: set[int] = frozenset(),
    max_days: int = 40,
) -> dict[int, bool]:
    """Execute per-team node paths IN PARALLEL across all unlocked teams so ZERO AP is wasted."""
    fm = state.fm
    stop_set = stop_before_last or set()
    ptrs: dict[int, int] = {t: 1 for t in team_paths}
    ends: dict[int, int] = {
        t: (len(p) - 1 if t in stop_set else len(p))
        for t, p in team_paths.items()
    }
    done: dict[int, bool] = {t: (ptrs[t] >= ends[t]) for t in team_paths}
    start_day = state.day

    while not state.season_over and not all(done.values()):
        if state.day - start_day > max_days:
            break
        progressed_today = False
        while True:
            stepped = False
            for t in sorted(team_paths.keys()):
                if done[t] or not state.unlocked[t]:
                    continue
                path = team_paths[t]
                end_k = ends[t]
                while ptrs[t] < end_k and state.occupied[path[ptrs[t]]]:
                    # Check if this occupied node is portal entrance whose next node is its partner
                    i_cur = ptrs[t]
                    if i_cur + 1 < end_k and fm.portal_partner[path[i_cur]] == path[i_cur + 1]:
                        break
                    ptrs[t] += 1
                if ptrs[t] >= end_k:
                    done[t] = True
                    continue
                i = ptrs[t]
                u = path[i]
                prev = path[i - 1]
                # Portal crossing
                if fm.portal_partner[prev] == u:
                    if state.fixed_teleport(t, prev, wait=False):
                        ptrs[t] += 1
                        stepped = True
                        progressed_today = True
                    continue
                if fm.tile_type[u] == 305:
                    if i + 1 < len(path) and fm.portal_partner[u] == path[i + 1]:
                        if state.fixed_teleport(t, u, wait=False):
                            ptrs[t] += 2
                            stepped = True
                            progressed_today = True
                    else:
                        done[t] = True
                    continue
                if u in skip_avoid:
                    done[t] = True
                    continue
                # Opportunistically grab any adjacent 306 camp (0 AP!) if not in avoid
                for nb in fm.adj[state.pos[t]]:
                    if not state.occupied[nb] and fm.tile_type[nb] == 306 and nb not in skip_avoid:
                        state.move_and_capture(t, nb, wait=False)
                if state.move_and_capture(t, u, wait=False, allow_portal=True):
                    ptrs[t] += 1
                    stepped = True
                    progressed_today = True
            if not stepped:
                break
        if all(done.values()):
            break
        if not progressed_today:
            if state.day >= fm.season_days:
                break
            state.end_day()
        else:
            if state.day >= fm.season_days:
                break
            state.end_day()
    return done


def complete_prebagua_opening(state: FastState, *, protect_towers: bool = True) -> FastState:
    """Complete any remaining Day-1 purchases and Theme-1 Bagua badges IN PARALLEL (Lv1 or Lv190)."""
    st = state.clone()
    fm = st.fm

    avoid: set[int] = set()
    if protect_towers:
        avoid.update(i for i, _ in fm.supply_tower_idxs)
        avoid.update(i for i, _ in fm.wm_tower_idxs)
    for b in fm.boss_idxs:
        if (fm.badge_bit[b] & fm.bagua_mask) == 0:
            avoid.add(b)
    avoid.update(fm.training_idxs)

    # 1. Handle Lv190 Day-1 frontier relay BUY_LEVEL if still pending
    if st.day == 1 and st.purchased_exp < fm.purchase_exp:
        swift_cands = [i for i, _ in fm.swift_tower_idxs if not st.occupied[i] and fm.comp_of[i] == fm.comp_of[st.pos[0]]]
        inter_entrances = [
            ia for ia, ib in fm.portal_pairs_idx
            if fm.comp_of[ia] == fm.comp_of[st.pos[0]] and fm.comp_of[ib] != fm.comp_of[ia]
        ]
        # Walk T0 toward nearest Swift tower (extra 5 AP on Day 1!)
        if swift_cands:
            sw0 = min(swift_cands, key=lambda u: int(fm.dist_phys[st.pos[0], u]))
            p0 = _shortest_corridor_nodes(fm, st, st.pos[0], sw0, avoid=avoid - {sw0}, allow_portal=False, pre_bagua=True)
            if p0:
                for step_node in p0[1:]:
                    if fm.tile_type[step_node] == 305:
                        break
                    if not st.move_and_capture(0, step_node, wait=False):
                        break
        # Unlock T1 on T0's forward anchor
        if not st.unlocked[1]:
            need_t1 = max(0, (20 - 1) * fm.exp_per_level - st.exp)
            buy1 = min(fm.purchase_exp - st.purchased_exp, ((need_t1 + fm.exp_per_level - 1) // fm.exp_per_level) * fm.exp_per_level)
            if buy1 > 0:
                st.buy_level(0, buy1)
        # Walk T1 toward nearest inter-component portal so T2 spawns forward / on island!
        if st.unlocked[1] and not st.unlocked[2] and inter_entrances:
            p_near = min(inter_entrances, key=lambda u: int(fm.dist_phys[st.pos[1], u]))
            p1 = _shortest_corridor_nodes(fm, st, st.pos[1], p_near, avoid=avoid, allow_portal=False, pre_bagua=True)
            if p1:
                for step_node in p1[1:]:
                    if fm.tile_type[step_node] == 305:
                        st.fixed_teleport(1, step_node, wait=False)
                        break
                    if not st.move_and_capture(1, step_node, wait=False):
                        break
            need_t2 = max(0, (60 - 1) * fm.exp_per_level - st.exp)
            buy2 = min(fm.purchase_exp - st.purchased_exp, ((need_t2 + fm.exp_per_level - 1) // fm.exp_per_level) * fm.exp_per_level)
            if buy2 > 0:
                st.buy_level(1, buy2)
        rem_buy = fm.purchase_exp - st.purchased_exp
        if rem_buy > 0:
            st.buy_level(st.current_team, rem_buy)

    # 2. If Lv1 (0-buy), grab nearest mainland Swift tower early for rapid AP & Lv20 unlock
    if st.purchased_exp == 0 and not st.has_bagua:
        swift_near = [
            i for i, _ in fm.swift_tower_idxs
            if not st.occupied[i] and fm.comp_of[i] == fm.comp_of[st.pos[0]]
            and int(fm.dist_phys[st.pos[0], i]) <= 12
        ]
        if swift_near:
            sw_t = min(swift_near, key=lambda u: int(fm.dist_phys[st.pos[0], u]))
            path = _shortest_corridor_nodes(fm, st, st.pos[0], sw_t, avoid=avoid - {sw_t}, allow_portal=False, pre_bagua=True)
            if path:
                _execute_parallel_paths(st, {0: path}, skip_avoid=avoid - {sw_t})

    # 3. Collect ALL remaining Theme-1 Bagua badges IN PARALLEL across unlocked teams!
    #    Keep each team strictly on its own component unless no team is on a remote badge's component,
    #    and never send idle teams on huge OTM walks!
    guard = 0
    while not st.has_bagua and not st.season_over and guard < 40:
        guard += 1
        rem_badges = [b for b in fm.bagua_badge_idxs if not st.occupied[b]]
        if not rem_badges:
            break
        teams = st.unlocked_teams()
        team_targets: dict[int, int] = {}
        assigned_b: set[int] = set()

        remote_b = [b for b in rem_badges if fm.comp_of[b] != fm.start_comp]
        main_b = [b for b in rem_badges if fm.comp_of[b] == fm.start_comp]

        # Assign remote badges to teams already on remote component(s) first
        island_teams = [t for t in teams if fm.comp_of[st.pos[t]] != fm.start_comp]
        if remote_b:
            if not island_teams:
                t_send = min(teams, key=lambda t: min(int(fm.dist_tp[st.pos[t], b]) for b in remote_b))
                b_pick = min(remote_b, key=lambda b: int(fm.dist_tp[st.pos[t_send], b]))
                team_targets[t_send] = b_pick
                assigned_b.add(b_pick)
            else:
                for t_isl in island_teams:
                    left_r = [b for b in remote_b if b not in assigned_b]
                    if not left_r:
                        break
                    b_pick = min(left_r, key=lambda b: int(fm.dist_phys[st.pos[t_isl], b]))
                    team_targets[t_isl] = b_pick
                    assigned_b.add(b_pick)

        # Assign mainland badges to mainland teams (strictly same component!)
        for t in teams:
            if t in team_targets:
                continue
            if fm.comp_of[st.pos[t]] == fm.start_comp:
                left_m = [b for b in main_b if b not in assigned_b]
                if left_m:
                    b_pick = min(left_m, key=lambda b: int(fm.dist_phys[st.pos[t], b]))
                    team_targets[t] = b_pick
                    assigned_b.add(b_pick)
                else:
                    # Only take a very close Stage-1 camp (dist <= 6) with near-0 OTM; otherwise conserve food for post-Bagua!
                    camps_close = [
                        c for c in fm.camp_idxs
                        if not st.occupied[c] and fm.comp_of[c] == fm.start_comp and int(fm.dist_phys[st.pos[t], c]) <= 6
                    ]
                    if camps_close:
                        team_targets[t] = min(camps_close, key=lambda c: int(fm.dist_phys[st.pos[t], c]))

        # If any remote badge still unassigned and no island team has a target, assign nearest team
        if not team_targets and rem_badges:
            b0 = rem_badges[0]
            t0 = min(teams, key=lambda t: int(fm.dist_tp[st.pos[t], b0]))
            team_targets[t0] = b0

        team_paths: dict[int, list[int]] = {}
        for t, tgt in team_targets.items():
            same_c = fm.comp_of[st.pos[t]] == fm.comp_of[tgt]
            p = _shortest_corridor_nodes(
                fm, st, st.pos[t], tgt,
                avoid=avoid - {tgt},
                allow_portal=not same_c,
                pre_bagua=True,
            )
            if p and len(p) >= 2:
                team_paths[t] = p
        if not team_paths:
            if st.day >= fm.season_days:
                break
            st.end_day()
            continue

        # Run day-by-day until ANY assigned target is captured (walking step-by-step without giant OTM skips!)
        ptrs = {t: 1 for t in team_paths}
        hit_any = False
        day_lim = st.day + 10
        while not hit_any and not st.season_over and st.day <= day_lim:
            while True:
                stepped = False
                for t in sorted(team_paths.keys()):
                    path = team_paths[t]
                    while ptrs[t] < len(path) and st.occupied[path[ptrs[t]]]:
                        if ptrs[t] + 1 < len(path) and fm.portal_partner[path[ptrs[t]]] == path[ptrs[t] + 1]:
                            break
                        ptrs[t] += 1
                    if ptrs[t] >= len(path):
                        hit_any = True
                        continue
                    i = ptrs[t]
                    u = path[i]
                    prev = path[i - 1]
                    if fm.portal_partner[prev] == u:
                        if st.fixed_teleport(t, prev, wait=False):
                            ptrs[t] += 1
                            stepped = True
                        continue
                    if fm.tile_type[u] == 305:
                        if i + 1 < len(path) and fm.portal_partner[u] == path[i + 1]:
                            if st.fixed_teleport(t, u, wait=False):
                                ptrs[t] += 2
                                stepped = True
                        else:
                            hit_any = True
                        continue
                    for nb in fm.adj[st.pos[t]]:
                        if not st.occupied[nb] and fm.tile_type[nb] == 306 and nb not in avoid:
                            st.move_and_capture(t, nb, wait=False)
                    if st.move_and_capture(t, u, wait=False, allow_portal=(fm.comp_of[st.pos[t]] != fm.comp_of[u])):
                        ptrs[t] += 1
                        stepped = True
                        if ptrs[t] >= len(path):
                            hit_any = True
                            if st.has_bagua:
                                break
                if not stepped or st.has_bagua or hit_any:
                    break
            if st.has_bagua or hit_any or st.day >= fm.season_days:
                break
            st.end_day()

    return st


def _reserved_l6_drain_tiles(fm: FastMap, state: FastState, reserve_count: int = 32) -> set[int]:
    """Identify fresh contiguous L6 tiles adjacent to mainland bosses / largest L6 cluster to protect for buffs."""
    fresh_l6 = {i for i in fm.l6_idxs if not state.occupied[i] and fm.comp_of[i] == fm.start_comp}
    if len(fresh_l6) <= reserve_count:
        return fresh_l6
    # Seed BFS from mainland bosses (and largest L6 component) to reserve contiguous L6 chains
    seeds = [
        nb for b in fm.boss_idxs
        if not state.occupied[b] and fm.comp_of[b] == fm.start_comp
        for nb in fm.adj[b] if nb in fresh_l6
    ]
    if not seeds:
        # Pick largest connected component of fresh_l6
        best_comp: list[int] = []
        vis: set[int] = set()
        for u in sorted(fresh_l6):
            if u in vis:
                continue
            comp = []
            q = deque([u])
            vis.add(u)
            while q:
                x = q.popleft()
                comp.append(x)
                for nb in fm.adj[x]:
                    if nb in fresh_l6 and nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            if len(comp) > len(best_comp):
                best_comp = comp
        seeds = best_comp[:1]

    reserved: set[int] = set()
    q = deque(seeds)
    for s in seeds:
        reserved.add(s)
    while q and len(reserved) < reserve_count:
        u = q.popleft()
        for nb in fm.adj[u]:
            if nb in fresh_l6 and nb not in reserved:
                reserved.add(nb)
                q.append(nb)
                if len(reserved) >= reserve_count:
                    break
    return reserved


def collect_timed_camps(
    state: FastState,
    *,
    protected: set[int],
    max_stage_day: int | None = None,
) -> FastState:
    """Collect unclaimed 306 camps IN PARALLEL across unlocked teams before stage cutoffs."""
    st = state.clone()
    fm = st.fm
    if max_stage_day is None:
        max_stage_day = fm.camp_stages[1][2] if len(fm.camp_stages) > 1 else fm.season_days

    guard = 0
    while not st.season_over and guard < 25:
        guard += 1
        rem_camps = [c for c in fm.camp_idxs if not st.occupied[c]]
        if not rem_camps:
            break
        teams = [t for t in st.unlocked_teams() if st.wm[t] == 0 and st.sup[t] == 0]
        if not teams:
            break
        if st.day > max_stage_day:
            # Stop early if remaining camps are far and past Stage-2 cutoff
            if min(int(fm.dist_tp[st.pos[tm], x]) for tm in teams for x in rem_camps) > 10:
                break

        # Assign distinct nearest camps to ALL idle teams IN PARALLEL!
        assigned_c: set[int] = set()
        team_paths: dict[int, list[int]] = {}
        # Prefer same-component matches first
        pairs = []
        for t in teams:
            for c in rem_camps:
                d_tc = int(fm.dist_tp[st.pos[t], c])
                comp_p = 0 if fm.comp_of[st.pos[t]] == fm.comp_of[c] else 20
                pairs.append((d_tc + comp_p, t, c))
        pairs.sort()
        for _, t, c in pairs:
            if t in team_paths or c in assigned_c:
                continue
            p = _shortest_corridor_nodes(
                fm, st, st.pos[t], c,
                avoid=protected - {c},
                allow_portal=True,
                pre_bagua=not st.has_bagua,
            )
            if p and len(p) >= 2:
                team_paths[t] = p
                assigned_c.add(c)
        if not team_paths:
            break

        # Step all teams day-by-day until ANY camp is captured, then reassign immediately!
        ptrs = {t: 1 for t in team_paths}
        hit_any = False
        day_lim = st.day + 10
        while not hit_any and not st.season_over and st.day <= day_lim:
            while True:
                stepped = False
                for t in sorted(team_paths.keys()):
                    path = team_paths[t]
                    while ptrs[t] < len(path) and st.occupied[path[ptrs[t]]]:
                        if ptrs[t] + 1 < len(path) and fm.portal_partner[path[ptrs[t]]] == path[ptrs[t] + 1]:
                            break
                        ptrs[t] += 1
                    if ptrs[t] >= len(path):
                        hit_any = True
                        continue
                    i = ptrs[t]
                    u = path[i]
                    prev = path[i - 1]
                    if fm.portal_partner[prev] == u:
                        if st.fixed_teleport(t, prev, wait=False):
                            ptrs[t] += 1
                            stepped = True
                        continue
                    if fm.tile_type[u] == 305:
                        if i + 1 < len(path) and fm.portal_partner[u] == path[i + 1]:
                            if st.fixed_teleport(t, u, wait=False):
                                ptrs[t] += 2
                                stepped = True
                        else:
                            hit_any = True
                        continue
                    if st.move_and_capture(t, u, wait=False, allow_portal=True):
                        ptrs[t] += 1
                        stepped = True
                        if ptrs[t] >= len(path):
                            hit_any = True
                if not stepped or hit_any:
                    break
            if hit_any or st.day >= fm.season_days:
                break
            # Let idle teams approaching the 18-AP cap spend excess AP on 0-OTM high-EV non-protected tiles!
            for t_idle in st.unlocked_teams():
                if t_idle not in team_paths and st.wm[t_idle] == 0 and st.sup[t_idle] == 0:
                    while st.ap[t_idle] >= 12 and st.food >= 240:
                        cands_i = [
                            nb for nb in fm.adj[st.pos[t_idle]]
                            if not st.occupied[nb] and nb not in protected and fm.tile_type[nb] != 305
                            and st.can_take_trial(t_idle, nb)
                            and (fm.tile_type[nb] != 302 or st.can_trade_now())
                            and fm.ev_ratio[nb] >= fm.lam - 0.005
                        ]
                        if not cands_i:
                            break
                        nxt_i = max(cands_i, key=lambda x: (fm.ev_ratio[x], fm.base_exp[x]))
                        if not st.move_and_capture(t_idle, nxt_i, wait=False):
                            break
            st.end_day()
    return st


def sweep_protected_midgame(
    state: FastState,
    *,
    protected: set[int],
    target_day: int = 58,
    max_new_tiles: int = 520,
    landmark_targets: list[int] | None = None,
) -> FastState:
    """Contiguous near-zero-OTM 3-team midgame sweep BEFORE Late Stacked Buff Detonation.

    Expands all unlocked unbuffed teams contiguously across high-EV mainland tiles
    (L6 outside reserved drain core, L5, L4, 302 Merchants, 306 Camps, 303 Tablets,
    valid 203 Trials, and selective L3 bridges) while strictly protecting `protected`
    (all unclaimed WM/Supply towers, Bosses, Trainings, and reserved contiguous L6 drain core).

    Because all teams peel contiguous layers with Warnsdorff boundary-hugging priority,
    every protected landmark naturally becomes a 1-step frontier neighbor of ONE solid
    owned mainland component with near-zero OTM and zero corridor fragmentation!
    """
    st = state.clone()
    fm = st.fm
    lam = fm.lam
    start_occ = st.occ_count
    lm_set = set(landmark_targets or ())

    # Precompute BFS distance to any landmark so teams gently bias toward surrounding landmarks
    lm_dist: list[int] = [999] * fm.n
    if lm_set:
        q_lm = deque(sorted(lm_set))
        for u in q_lm:
            lm_dist[u] = 0
        while q_lm:
            u = q_lm.popleft()
            du = lm_dist[u] + 1
            for nb in fm.adj[u]:
                if fm.comp_of[nb] == fm.start_comp and du < lm_dist[nb]:
                    lm_dist[nb] = du
                    q_lm.append(nb)

    def _fresh_deg(u: int) -> int:
        return sum(
            1 for w in fm.adj[u]
            if not st.occupied[w] and w not in protected and fm.tile_type[w] != 305
        )

    def _is_legal_mid_tile(t: int, u: int, *, min_ev: float) -> bool:
        if st.occupied[u] or u in protected:
            return False
        tp = fm.tile_type[u]
        if tp == 305:
            return False
        if tp == 203 and not st.can_take_trial(t, u):
            return False
        if tp == 302 and not st.can_trade_now():
            return False
        if tp in (306, 302):
            return True
        if tp == 303:
            return True
        if tp == 203:
            return fm.ev_ratio[u] >= lam - 1e-6
        return fm.ev_ratio[u] >= min_ev

    def _tile_score(u: int) -> tuple[int, float, int, int]:
        tp = fm.tile_type[u]
        # Priority bucket: Camps (stage-sensitive!) > Merchants > High-tier L5/L6 > L4/Tablet/Trial > L3
        if tp == 306:
            prio = 5
        elif tp == 302:
            prio = 4
        elif tp == 201 and fm.tile_level[u] >= 5:
            prio = 3
        elif (tp == 201 and fm.tile_level[u] == 4) or tp in (203, 303):
            prio = 2
        else:
            prio = 1
        # Warnsdorff: lower remaining fresh degree peels edges/corners cleanly without pockets!
        fdeg = _fresh_deg(u)
        # Gentle bias toward tiles adjacent to / near protected landmarks
        near_lm = 1 if any(nb in lm_set and not st.occupied[nb] for nb in fm.adj[u]) else 0
        return (prio, fm.ev_ratio[u] + 0.015 * near_lm, -fdeg, -lm_dist[u])

    while not st.season_over and st.day < target_day and (st.occ_count - start_occ) < max_new_tiles:
        # Check if all mainland landmarks are already adjacent to ONE unified owned mainland AND we swept enough
        if lm_set and (st.occ_count - start_occ) >= max(220, max_new_tiles // 2):
            unbuf = [t for t in st.unlocked_teams() if st.wm[t] == 0 and st.sup[t] == 0 and fm.comp_of[st.pos[t]] == fm.start_comp]
            if unbuf:
                main_occ = set(st.owned_bfs_all(st.pos[unbuf[0]]).keys())
                all_teams_in = all(st.pos[t] in main_occ for t in unbuf)
                all_lm_touch = all(
                    st.occupied[u] or any(nb in main_occ for nb in fm.adj[u])
                    for u in lm_set
                    if fm.comp_of[u] == fm.start_comp
                )
                if all_teams_in and all_lm_touch and st.day >= max(42, target_day - 6):
                    break

        teams = [
            t for t in st.unlocked_teams()
            if st.wm[t] == 0 and st.sup[t] == 0
        ]
        if not teams:
            break

        # Spend today's AP across all teams with strict 0-OTM preference first!
        any_today = True
        while any_today and not st.season_over and (st.occ_count - start_occ) < max_new_tiles:
            any_today = False
            for t in teams:
                if st.team_ap_avail(t) < 2 or st.food < 160:
                    continue
                pos = st.pos[t]
                # 1) Direct 0-OTM adjacent high-EV capture (L4+/302/303/306/valid 203)
                cands = [nb for nb in fm.adj[pos] if _is_legal_mid_tile(t, nb, min_ev=lam + 0.001)]
                if not cands:
                    # 2) Direct 0-OTM adjacent L3 capture (0.3309 marginal!)
                    cands = [nb for nb in fm.adj[pos] if _is_legal_mid_tile(t, nb, min_ev=lam - 0.002)]
                if cands:
                    nxt = max(cands, key=_tile_score)
                    if st.move_and_capture(t, nxt, wait=False):
                        any_today = True
                        continue
                # 3) 1-step 0-OTM fresh bridge (L2) ONLY if it unlocks an adjacent L4+/302/306/landmark!
                bridge_cands = []
                for nb in fm.adj[pos]:
                    if st.occupied[nb] or nb in protected or fm.tile_type[nb] != 201 or fm.tile_level[nb] < 2:
                        continue
                    if any(
                        _is_legal_mid_tile(t, nb2, min_ev=lam + 0.001) or (nb2 in lm_set and not st.occupied[nb2])
                        for nb2 in fm.adj[nb]
                    ):
                        bridge_cands.append(nb)
                if bridge_cands:
                    nxt_b = max(bridge_cands, key=lambda x: (fm.ev_ratio[x], -lm_dist[x]))
                    if st.move_and_capture(t, nxt_b, wait=False):
                        any_today = True
                        continue
                # 4) Strictly low-OTM owned-BFS hop (<= 3 steps!) to nearest high-EV frontier
                od = st.owned_bfs_all(pos)
                best_hop: tuple[float, int] | None = None
                for u_o, d_o in od.items():
                    if d_o > 3 or not st.occupied[u_o]:
                        continue
                    for nb in fm.adj[u_o]:
                        if not _is_legal_mid_tile(t, nb, min_ev=lam + 0.001):
                            continue
                        near_b = 1.5 if lm_dist[nb] <= 3 else 0.0
                        sc_h = (fm.ev_ratio[nb] * 100.0 + (20.0 if fm.tile_type[nb] in (302, 306) else 0.0) + near_b) - d_o * 12.0
                        if best_hop is None or sc_h > best_hop[0]:
                            best_hop = (sc_h, nb)
                if best_hop is not None:
                    if st.move_and_capture(t, best_hop[1], wait=False):
                        any_today = True
                        continue
                # 5) If team is stranded on island C1 with no high-EV tiles left, portal back to mainland C0!
                if fm.comp_of[pos] != fm.start_comp:
                    best_p: tuple[int, int] | None = None
                    for u_o, d_o in od.items():
                        pb = fm.portal_partner[u_o]
                        if pb >= 0 and fm.comp_of[pb] == fm.start_comp:
                            if best_p is None or d_o < best_p[0]:
                                best_p = (d_o, u_o)
                    if best_p is not None and st.fixed_teleport(t, best_p[1], wait=False):
                        any_today = True
                        continue
                # 6) Only allow a medium hop (<= 7 steps) if team is hitting the 18-AP ceiling!
                if st.ap[t] >= 16:
                    best_far: tuple[float, int] | None = None
                    for u_o, d_o in od.items():
                        if d_o > 7 or not st.occupied[u_o]:
                            continue
                        for nb in fm.adj[u_o]:
                            if not _is_legal_mid_tile(t, nb, min_ev=lam + 0.001):
                                continue
                            sc_f = (fm.ev_ratio[nb] * 100.0 + (25.0 if fm.tile_type[nb] in (302, 306) else 0.0)) - d_o * 9.0
                            if best_far is None or sc_f > best_far[0]:
                                best_far = (sc_f, nb)
                    if best_far is not None and st.move_and_capture(t, best_far[1], wait=False):
                        any_today = True

        if st.day >= fm.season_days:
            break
        st.end_day()

    return st


# =============================================================================
# 3. EXACT STACKED STRATEGIC BUFF-CHAIN PLANNER (`StackedBuffChainPlanner`)
# =============================================================================


class StackedBuffChainPlanner:
    """Exact multi-team stacked Supply + WM + Scroll buff-chain planner & executor.

    Explicitly models:
      - Deferring Watchtowers until mainland occupied territory connects to Bosses,
        Trainings, Watchtowers, and fresh contiguous L6 drain clusters.
      - Simultaneous Supply (-40%) + Bagua (-20%) + War Merit (+40%) stacking on
        the SAME team: e.g. Supply tower -> WM tower (pays 1 Supply charge saving
        40f on 304) -> Bosses (+80f Supply & +400/+200/+120 WM on EVERY Boss!)
        -> L6 drain (+60f Supply & +24 WM) -> Trainings ONLY when sup == 0!
      - Flying Raijin (`SCROLL_TELEPORT`) strictly within physically hex-connected
        owned components (zero OTM, zero move food, zero buff charges!).
    """

    def __init__(self, fm: FastMap) -> None:
        self.fm = fm

    def _unify_mainland_components(
        self,
        st: FastState,
        protected: set[int],
    ) -> FastState:
        """Bridge disconnected owned sub-islands on mainland C0 into ONE hex-connected component.

        Crucial whenever portal returns or multi-team openings leave mainland teams on
        two separate owned islands within `start_comp` (which otherwise breaks single-anchor
        owned-BFS and Flying Raijin connectivity).
        """
        fm = st.fm
        for _bridge_round in range(6):
            unbuffed = [
                t for t in st.unlocked_teams()
                if st.wm[t] == 0 and st.sup[t] == 0 and fm.comp_of[st.pos[t]] == fm.start_comp
            ]
            if len(unbuffed) < 2:
                # Also check if single mainland team is disconnected from start_idx
                if len(unbuffed) == 1 and st.occupied[fm.start_idx]:
                    t0 = unbuffed[0]
                    occ0 = set(st.owned_bfs_all(st.pos[t0]).keys())
                    if fm.start_idx in occ0:
                        break
                    comp_a = occ0
                    comp_b = set(st.owned_bfs_all(fm.start_idx).keys())
                    t_mover = t0
                else:
                    break
            else:
                # Group mainland teams by their hex-connected owned component
                comp_by_t: dict[int, set[int]] = {}
                for t in unbuffed:
                    comp_by_t[t] = set(st.owned_bfs_all(st.pos[t]).keys())
                # Pick the team in the largest component as anchor; find any team NOT in it
                anchor_t = max(unbuffed, key=lambda t: len(comp_by_t[t]))
                comp_b = comp_by_t[anchor_t]
                others = [t for t in unbuffed if st.pos[t] not in comp_b]
                if not others:
                    break
                t_mover = others[0]
                comp_a = comp_by_t[t_mover]

            # Find closest pair `(u_a in comp_a, u_b in comp_b)` in physical mainland distance
            best_pair: tuple[int, int, int] | None = None
            # Sample boundary nodes of comp_a and comp_b for speed
            front_a = [u for u in comp_a if any(not st.occupied[nb] and fm.comp_of[nb] == fm.start_comp for nb in fm.adj[u])] or list(comp_a)
            front_b = [u for u in comp_b if any(not st.occupied[nb] and fm.comp_of[nb] == fm.start_comp for nb in fm.adj[u])] or list(comp_b)
            for ua in front_a[:60]:
                for ub in front_b[:60]:
                    d = int(fm.dist_phys[ua, ub])
                    if best_pair is None or d < best_pair[0]:
                        best_pair = (d, ua, ub)
            if best_pair is None or best_pair[0] >= INF_DIST:
                break
            _, ua_best, ub_best = best_pair
            # Route from t_mover's position (or ua_best) to ub_best strictly on mainland (no portal!)
            path = _shortest_corridor_nodes(
                fm, st, st.pos[t_mover], ub_best,
                avoid=protected - {ub_best},
                allow_portal=False,
                pre_bagua=not st.has_bagua,
            )
            if not path or len(path) < 2:
                # Retry allowing crossing non-tower protected L6 tiles if completely blocked
                soft_avoid = {
                    u for u in protected
                    if fm.tile_type[u] in (202, 304, 305, 901)
                }
                path = _shortest_corridor_nodes(
                    fm, st, st.pos[t_mover], ub_best,
                    avoid=soft_avoid - {ub_best},
                    allow_portal=False,
                    pre_bagua=not st.has_bagua,
                )
            if not path or len(path) < 2:
                break
            day_lim = st.day + 20
            progressed = False
            for u in path[1:]:
                if st.occupied[u]:
                    if u in comp_b:
                        break
                    continue
                if st.day > day_lim or st.season_over:
                    break
                if self._move_and_capture_with_idle_work(
                    st, t_mover, u, allow_portal=False, protected=protected
                ):
                    progressed = True
                    # Check if we just touched comp_b!
                    if any(nb in comp_b for nb in fm.adj[u]):
                        break
                else:
                    break
            if not progressed:
                break
        return st

    def _pave_mainland_frontiers(
        self,
        state: FastState,
        targets: list[int],
        protected: set[int],
    ) -> FastState:
        """Use ALL unbuffed mainland teams IN PARALLEL to pave high-EV corridors touching every target."""
        st = self._unify_mainland_components(state.clone(), protected)
        fm = st.fm
        for _wave in range(len(targets) + 8):
            unbuffed = [
                t for t in st.unlocked_teams()
                if st.wm[t] == 0 and st.sup[t] == 0 and fm.comp_of[st.pos[t]] == fm.start_comp
            ]
            if not unbuffed:
                unbuffed = [t for t in st.unlocked_teams() if st.wm[t] == 0 and st.sup[t] == 0]
            if not unbuffed:
                break

            # Always anchor on the LARGEST mainland owned component containing an unbuffed mainland team
            main_teams = [t for t in unbuffed if fm.comp_of[st.pos[t]] == fm.start_comp and st.occupied[st.pos[t]]]
            if main_teams:
                comp_sizes = {t: set(st.owned_bfs_all(st.pos[t]).keys()) for t in main_teams}
                anchor_t = max(main_teams, key=lambda t: len(comp_sizes[t]))
                main_occ = comp_sizes[anchor_t]
                # Only assign mainland teams that belong to `main_occ` (or non-mainland teams via portal)
                active_pavers = [t for t in unbuffed if st.pos[t] in main_occ or fm.comp_of[st.pos[t]] != fm.start_comp]
                if not active_pavers:
                    active_pavers = [anchor_t]
            else:
                main_occ = set(st.owned_bfs_all(fm.start_idx).keys()) if st.occupied[fm.start_idx] else set()
                active_pavers = unbuffed

            uncovered = [
                u for u in targets
                if not st.occupied[u]
                and fm.comp_of[u] == fm.start_comp
                and not any(nb in main_occ for nb in fm.adj[u])
            ]
            if not uncovered:
                break

            # Assign distinct nearest uncovered targets to ALL active_pavers in parallel
            assigned_u: set[int] = set()
            team_paths: dict[int, list[int]] = {}
            pairs = []
            for t in active_pavers:
                for u in uncovered:
                    d_tu = int(fm.dist_tp[st.pos[t], u])
                    pairs.append((d_tu, t, u))
            pairs.sort()
            for _, t, u in pairs:
                if t in team_paths or u in assigned_u:
                    continue
                p = _shortest_corridor_nodes(
                    fm, st, st.pos[t], u,
                    avoid=protected - {u},
                    allow_portal=(fm.comp_of[st.pos[t]] != fm.start_comp),
                    pre_bagua=not st.has_bagua,
                )
                if p and len(p) >= 3:
                    # Must have at least 1 unoccupied intermediate tile to actually pave!
                    if any(not st.occupied[x] for x in p[1:-1]):
                        team_paths[t] = p
                        assigned_u.add(u)
            if not team_paths:
                # Fallback: relax reserved-L6 avoidance if a target was walled in by protected L6s
                hard_avoid = {
                    x for x in protected
                    if fm.tile_type[x] in (202, 304, 305, 901)
                }
                for _, t, u in pairs:
                    if t in team_paths or u in assigned_u:
                        continue
                    p = _shortest_corridor_nodes(
                        fm, st, st.pos[t], u,
                        avoid=hard_avoid - {u},
                        allow_portal=(fm.comp_of[st.pos[t]] != fm.start_comp),
                        pre_bagua=not st.has_bagua,
                    )
                    if p and len(p) >= 3 and any(not st.occupied[x] for x in p[1:-1]):
                        team_paths[t] = p
                        assigned_u.add(u)
            if not team_paths:
                break

            # Run in parallel until ANY team finishes paving to its target's adjacent tile!
            ptrs = {t: 1 for t in team_paths}
            ends = {t: len(p) - 1 for t, p in team_paths.items()}
            hit_any = False
            any_progress_wave = False
            day_lim = st.day + 22
            while not hit_any and not st.season_over and st.day <= day_lim:
                while True:
                    stepped = False
                    for t in sorted(team_paths.keys()):
                        path = team_paths[t]
                        end_k = ends[t]
                        while ptrs[t] < end_k and st.occupied[path[ptrs[t]]]:
                            if ptrs[t] + 1 < end_k and fm.portal_partner[path[ptrs[t]]] == path[ptrs[t] + 1]:
                                break
                            ptrs[t] += 1
                        if ptrs[t] >= end_k:
                            if any_progress_wave:
                                hit_any = True
                            continue
                        i = ptrs[t]
                        u = path[i]
                        prev = path[i - 1]
                        if fm.portal_partner[prev] == u:
                            if st.fixed_teleport(t, prev, wait=False):
                                ptrs[t] += 1
                                stepped = True
                                any_progress_wave = True
                            continue
                        if fm.tile_type[u] == 305:
                            if i + 1 < len(path) and fm.portal_partner[u] == path[i + 1]:
                                if st.fixed_teleport(t, u, wait=False):
                                    ptrs[t] += 2
                                    stepped = True
                                    any_progress_wave = True
                            else:
                                hit_any = True
                            continue
                        if st.move_and_capture(t, u, wait=False, allow_portal=True):
                            ptrs[t] += 1
                            stepped = True
                            any_progress_wave = True
                            if ptrs[t] >= end_k:
                                hit_any = True
                    if not stepped or hit_any:
                        break
                if hit_any or st.day >= fm.season_days:
                    break
                for t_idle in st.unlocked_teams():
                    if t_idle not in team_paths and st.wm[t_idle] == 0 and st.sup[t_idle] == 0:
                        while st.ap[t_idle] >= 12 and st.food >= 240:
                            cands_i = [
                                nb for nb in fm.adj[st.pos[t_idle]]
                                if not st.occupied[nb] and nb not in protected and fm.tile_type[nb] != 305
                                and st.can_take_trial(t_idle, nb)
                                and (fm.tile_type[nb] != 302 or st.can_trade_now())
                                and fm.ev_ratio[nb] >= fm.lam - 0.005
                            ]
                            if not cands_i:
                                break
                            nxt_i = max(cands_i, key=lambda x: (fm.ev_ratio[x], fm.base_exp[x]))
                            if not st.move_and_capture(t_idle, nxt_i, wait=False):
                                break
                st.end_day()
            if not any_progress_wave:
                break
        return st

    def _find_contiguous_drain(
        self,
        state: FastState,
        start_idx: int,
        wm_rem: int,
        sup_rem: int,
        *,
        avoid: set[int],
        allow_scroll: bool,
    ) -> tuple[float, bool, list[int]]:
        """Find exact max-value drain walk of length `K = max(wm_rem, sup_rem)` from `start_idx`.

        Returns `(net_exp_value, uses_scroll_for_first, tile_sequence)`.
        """
        fm = self.fm
        k = max(wm_rem, sup_rem)
        if k <= 0:
            return 0.0, False, []
        occ = state.occupied
        adj = fm.adj
        lam = fm.lam
        mv_occ = state.move_occ_cost
        mv_unocc = state.move_unocc_cost

        def step_val(idx: int, step_no: int) -> float:
            # step_no is 1-based (1..k)
            w_v = float(fm.wm_bonus[idx]) if step_no <= wm_rem else 0.0
            s_v = float(fm.supply_save[idx]) * lam if step_no <= sup_rem else 0.0
            # Penalize taking submarginal tiles
            reg = max(0.0, fm.post_cost[idx] - fm.base_exp[idx] / lam) * lam
            return w_v + s_v - reg

        def best_dfs_from_entry(entry: int, max_nodes: int = 8000) -> tuple[float, list[int]]:
            best_v = [-1e18]
            best_p: list[int] = []
            nodes = [0]
            max_step_v = (float(fm.max_normal_wm) if wm_rem > 0 else 0.0) + (float(fm.max_normal_supply) * lam if sup_rem > 0 else 0.0) + 1.0

            vis = {entry}
            path = [entry]
            v1 = step_val(entry, 1)

            def dfs(u: int, depth: int, cur_v: float) -> None:
                if depth == k:
                    if cur_v > best_v[0]:
                        best_v[0] = cur_v
                        best_p[:] = list(path)
                    return
                if cur_v + (k - depth) * max_step_v <= best_v[0] + 1e-9:
                    return
                nodes[0] += 1
                if nodes[0] > max_nodes:
                    return
                cands = [
                    nb for nb in adj[u]
                    if not occ[nb] and nb not in vis and nb not in avoid and fm.tile_type[nb] != 305
                ]
                cands.sort(key=lambda x: step_val(x, depth + 1), reverse=True)
                for nb in cands[:4]:
                    vis.add(nb)
                    path.append(nb)
                    dfs(nb, depth + 1, cur_v + step_val(nb, depth + 1))
                    path.pop()
                    vis.remove(nb)

            dfs(entry, 1, v1)
            return best_v[0], best_p

        # Build candidate entry points:
        #   (a) directly adjacent unoccupied tiles (0 OTM!)
        #   (b) frontier fresh L6 (and L5 if needed) tiles reachable via owned BFS
        owned_dist = state.owned_bfs_all(start_idx)
        comp_start = fm.comp_of[start_idx]

        entries: list[tuple[int, int, bool]] = []  # (otm_steps, entry_idx, can_fly_here)
        seen_e: set[int] = set()
        for nb in adj[start_idx]:
            if not occ[nb] and nb not in avoid and fm.tile_type[nb] != 305:
                entries.append((0, nb, True))
                seen_e.add(nb)

        # Find connected components of fresh L6 (and L5 fallback) in same physical component
        # and ALWAYS include the closest frontier entry of every large L6 component!
        fresh_l6_comp = {
            u for u in fm.l6_idxs
            if not occ[u] and u not in avoid and fm.comp_of[u] == comp_start
        }
        l6_comps: list[set[int]] = []
        vis_l6: set[int] = set()
        for u in sorted(fresh_l6_comp):
            if u in vis_l6:
                continue
            comp_s: set[int] = set()
            q = deque([u])
            vis_l6.add(u)
            while q:
                x = q.popleft()
                comp_s.add(x)
                for nb in adj[x]:
                    if nb in fresh_l6_comp and nb not in vis_l6:
                        vis_l6.add(nb)
                        q.append(nb)
            l6_comps.append(comp_s)
        l6_comps.sort(key=len, reverse=True)

        # For each L6 component of size >= k (and largest overall), find closest frontier entries via owned_dist
        for comp_s in l6_comps[:6]:
            if len(comp_s) < min(k, 4) and len(entries) >= 8:
                continue
            comp_front: list[tuple[int, int, int]] = []
            for u in comp_s:
                best_du = INF_DIST
                for nb in adj[u]:
                    if occ[nb] and nb in owned_dist:
                        du = owned_dist[nb]
                        if du < best_du:
                            best_du = du
                if best_du < INF_DIST:
                    l6_deg = sum(1 for w in adj[u] if w in comp_s)
                    comp_front.append((best_du, -l6_deg, u))
            comp_front.sort()
            for du, _, u in comp_front[:4]:
                if u not in seen_e:
                    entries.append((du, u, True))
                    seen_e.add(u)

        # Also add nearest L5/L6 frontier fallback if few L6 entries exist
        if len(entries) < 8:
            frontier_fb: list[tuple[int, int, int]] = []
            for u_o, d_o in owned_dist.items():
                if not occ[u_o]:
                    continue
                for nb in adj[u_o]:
                    if occ[nb] or nb in seen_e or nb in avoid:
                        continue
                    if fm.tile_type[nb] == 201 and fm.tile_level[nb] in (6, 5):
                        frontier_fb.append((d_o, -fm.tile_level[nb], nb))
            frontier_fb.sort()
            for d_o, _, nb in frontier_fb[:8]:
                if nb not in seen_e:
                    entries.append((d_o, nb, True))
                    seen_e.add(nb)

        # Pure-L6 Warnsdorff fast path inside fresh_l6_comp (100% hit rate for k<=10 in <0.1ms!)
        def fast_pure_l6_path(entry: int) -> list[int]:
            if entry not in fresh_l6_comp:
                return []
            vis_p = {entry}
            path_p = [entry]
            nodes_p = [0]

            def _dfs_l6(u: int) -> bool:
                if len(path_p) == k:
                    return True
                nodes_p[0] += 1
                if nodes_p[0] > 4000:
                    return False
                cands = [nb for nb in adj[u] if nb in fresh_l6_comp and nb not in vis_p]
                # Warnsdorff: lowest remaining degree inside fresh_l6_comp (avoiding 0 unless final step)
                cands.sort(
                    key=lambda v: (
                        sum(1 for w in adj[v] if w in fresh_l6_comp and w not in vis_p and w != v)
                    )
                )
                for nb in cands:
                    vis_p.add(nb)
                    path_p.append(nb)
                    if _dfs_l6(nb):
                        return True
                    path_p.pop()
                    vis_p.remove(nb)
                return False

            return path_p if _dfs_l6(entry) else []

        best_total = -1e18
        best_scroll = False
        best_seq: list[int] = []

        for otm_steps, entry, can_fly in entries:
            seq = fast_pure_l6_path(entry)
            if len(seq) == k:
                val = sum(step_val(u, s_i + 1) for s_i, u in enumerate(seq))
            else:
                val, seq = best_dfs_from_entry(entry)
                if len(seq) < k:
                    continue
            walk_net = val - float(otm_steps * mv_occ) * lam
            if walk_net > best_total:
                best_total = walk_net
                best_scroll = False
                best_seq = seq
            if allow_scroll and can_fly and occ[start_idx] and fm.comp_of[entry] == comp_start:
                fly_net = val + float(mv_unocc) * lam
                if fly_net > best_total:
                    best_total = fly_net
                    best_scroll = True
                    best_seq = seq

        return best_total, best_scroll, best_seq

    def _spend_idle_team_ap_today(self, st: FastState, active_team: int, protected: set[int]) -> None:
        """Before calling `end_day()`, let idle unbuffed teams take 0-OTM high-EV adjacent tiles so ZERO AP is wasted."""
        fm = self.fm
        for t in st.unlocked_teams():
            if t == active_team or st.wm[t] > 0 or st.sup[t] > 0:
                continue
            guard = 0
            while st.team_ap_avail(t) > 0 and st.food >= 200 and guard < 18:
                guard += 1
                p = st.pos[t]
                cands = [
                    nb for nb in fm.adj[p]
                    if not st.occupied[nb] and nb not in protected and fm.tile_type[nb] != 305
                    and st.can_take_trial(t, nb)
                    and (fm.tile_type[nb] != 302 or st.can_trade_now())
                    and fm.ev_ratio[nb] >= fm.lam - 0.005
                ]
                if not cands:
                    break
                nxt = max(cands, key=lambda x: (fm.ev_ratio[x], fm.base_exp[x]))
                if not st.move_and_capture(t, nxt, wait=False):
                    break

    def _move_and_capture_with_idle_work(
        self,
        st: FastState,
        team_id: int,
        target: int,
        *,
        fly: bool = False,
        allow_portal: bool = False,
        protected: set[int] = frozenset(),
    ) -> bool:
        """Capture `target` with `team_id`, letting other idle teams spend their daily AP before each `end_day()`."""
        fm = self.fm
        if st.occupied[target]:
            return True
        if fly:
            if not st.move_only(team_id, target, fly=True):
                return False
            while not st.capture_here(team_id):
                if st.day >= fm.season_days:
                    return False
                self._spend_idle_team_ap_today(st, team_id, protected)
                st.end_day()
            return True
        while not st.move_and_capture(team_id, target, wait=False, fly=False, allow_portal=allow_portal):
            if st.day >= fm.season_days:
                return False
            # Verify topological reachability before waiting
            if allow_portal:
                c_p, ops = st.occ_portal_plan(st.pos[team_id], target)
                if ops is None or c_p >= INF_INT:
                    return False
            else:
                if st.occ_bfs_cost(st.pos[team_id], target)[0] >= INF_INT:
                    return False
            self._spend_idle_team_ap_today(st, team_id, protected)
            st.end_day()
        return True

    def _execute_single_carrier_chain(
        self,
        state: FastState,
        team_id: int,
        towers_to_take: list[int],
        super_targets: list[int],
        scroll_mask_steps: set[int],
        *,
        avoid_others: set[int],
        use_scroll_for_drain: bool = False,
    ) -> FastState | None:
        """Execute a concrete carrier chain on a cloned `FastState`, letting idle teams work daily."""
        st = state.clone()
        fm = st.fm
        step_idx = 0
        all_prot = avoid_others | set(towers_to_take) | set(super_targets)
        # Protect reserved L6 tiles from idle-team cannibalization during buff chain!
        idle_prot = all_prot | _reserved_l6_drain_tiles(fm, st, reserve_count=44)

        # 1. Capture assigned tower(s) in exact order (e.g., [supply_tower, wm_tower] for stacking!)
        for tw_i, tw in enumerate(towers_to_take):
            if st.occupied[tw]:
                step_idx += 1
                continue
            fly = (step_idx in scroll_mask_steps) and st.can_fly_to(team_id, tw)
            # Before acquiring ANY buff (tw_i == 0 and no active buffs), pave fresh high-EV tiles
            # instead of paying huge OTM if tower is far away!
            if not fly and tw_i == 0 and st.wm[team_id] == 0 and st.sup[team_id] == 0:
                mv_c, otm_c, _ = st.occ_bfs_cost(st.pos[team_id], tw)
                if otm_c >= 32:
                    p_fresh = _shortest_corridor_nodes(
                        fm, st, st.pos[team_id], tw,
                        avoid=all_prot - {tw},
                        allow_portal=(fm.comp_of[st.pos[team_id]] != fm.comp_of[tw]),
                        pre_bagua=not st.has_bagua,
                    )
                    if p_fresh and len(p_fresh) >= 3:
                        fresh_reg = sum(
                            max(0.0, fm.post_cost[x] - fm.base_exp[x] / fm.lam)
                            for x in p_fresh[1:-1] if not st.occupied[x]
                        )
                        otm_p = sum(st.move_occ_cost for x in p_fresh[1:-1] if st.occupied[x])
                        if fresh_reg + otm_p < float(otm_c) - 8.0:
                            for step_u in p_fresh[1:-1]:
                                if not st.occupied[step_u]:
                                    self._move_and_capture_with_idle_work(
                                        st, team_id, step_u, allow_portal=True, protected=idle_prot
                                    )
            if not self._move_and_capture_with_idle_work(
                st, team_id, tw, fly=fly, allow_portal=(fm.comp_of[st.pos[team_id]] != fm.comp_of[tw]), protected=idle_prot
            ):
                return None
            step_idx += 1

        # 2. Capture assigned Bosses & Trainings in exact order
        for tgt in super_targets:
            if st.occupied[tgt]:
                step_idx += 1
                continue
            fly = (step_idx in scroll_mask_steps) and st.can_fly_to(team_id, tgt)
            allow_p = fm.comp_of[st.pos[team_id]] != fm.comp_of[tgt]
            if not self._move_and_capture_with_idle_work(
                st, team_id, tgt, fly=fly, allow_portal=allow_p, protected=idle_prot
            ):
                return None
            step_idx += 1

        # 3. Drain ALL remaining WM & Supply charges on optimal contiguous L6/L5 tiles
        wm_rem = st.wm[team_id]
        sup_rem = st.sup[team_id]
        if wm_rem > 0 or sup_rem > 0:
            _, sc_drain, seq = self._find_contiguous_drain(
                st,
                st.pos[team_id],
                wm_rem,
                sup_rem,
                avoid=avoid_others,
                allow_scroll=use_scroll_for_drain and st.scrolls > 0,
            )
            if seq:
                for k_i, u in enumerate(seq):
                    fly_u = (k_i == 0 and sc_drain and st.can_fly_to(team_id, u))
                    if not self._move_and_capture_with_idle_work(st, team_id, u, fly=fly_u, protected=idle_prot):
                        break
            guard = 0
            while (st.wm[team_id] > 0 or st.sup[team_id] > 0) and not st.season_over and guard < 24:
                guard += 1
                u_cur = st.pos[team_id]
                cands = [
                    nb for nb in fm.adj[u_cur]
                    if not st.occupied[nb] and nb not in avoid_others and fm.tile_type[nb] != 305
                    and st.can_take_trial(team_id, nb)
                ]
                if cands:
                    nxt = max(
                        cands,
                        key=lambda x: (
                            (fm.wm_bonus[x] if st.wm[team_id] > 0 else 0)
                            + (fm.supply_save[x] * fm.lam if st.sup[team_id] > 0 else 0)
                            - max(0.0, fm.post_cost[x] - fm.base_exp[x] / fm.lam) * fm.lam
                        ),
                    )
                    if not self._move_and_capture_with_idle_work(st, team_id, nxt, protected=idle_prot):
                        break
                else:
                    od = st.owned_bfs_all(u_cur)
                    best_f: tuple[float, int] | None = None
                    for u_o, d_o in od.items():
                        if not st.occupied[u_o]:
                            continue
                        for nb in fm.adj[u_o]:
                            if st.occupied[nb] or nb in avoid_others or fm.tile_type[nb] == 305:
                                continue
                            if not st.can_take_trial(team_id, nb):
                                continue
                            val = (
                                (fm.wm_bonus[nb] if st.wm[team_id] > 0 else 0.0)
                                + (fm.supply_save[nb] * fm.lam if st.sup[team_id] > 0 else 0.0)
                                - float(d_o * st.move_occ_cost) * fm.lam
                            )
                            if best_f is None or val > best_f[0]:
                                best_f = (val, nb)
                    if best_f is None:
                        break
                    if not self._move_and_capture_with_idle_work(st, team_id, best_f[1], protected=idle_prot):
                        break
        return st

    def _plan_carrier_sequence_exact(
        self,
        state: FastState,
        start_pos: int,
        towers: list[int],
        supers: list[int],
        scrolls_budget: int,
        *,
        avoid_others: set[int],
        min_scrolls_end: int = 0,
    ) -> tuple[float, list[int], set[int], bool, int]:
        """Exact branch-and-bound over visit order & scroll allocation for a single carrier.

        Enforces Supply-on-Training avoidance: if the carrier holds Supply (`sup > 0`),
        Training (`901`, 0f Supply) is deferred until `sup == 0` whenever possible!
        Returns `(net_exp_score, ordered_supers, scroll_steps, scroll_drain, scrolls_used)`.
        """
        fm = self.fm
        lam = fm.lam
        mv_occ = state.move_occ_cost
        mv_unocc = state.move_unocc_cost

        # Compute initial (sup, wm) after capturing `towers`
        sup0 = 0
        wm0 = 0
        tower_sup_gain = 0.0
        for tw in towers:
            # Occupying tw consumes 1 charge of any ALREADY-held kind (GRANT_AFTER_CONSUME)
            if sup0 > 0:
                tower_sup_gain += float(fm.supply_save[tw]) * lam
                sup0 -= 1
            if wm0 > 0:
                wm0 -= 1
            tk = fm.tower_kind[tw]
            if tk == BUFF_SUPPLY:
                sup0 += fm.tower_count[tw]
            elif tk == BUFF_WM:
                wm0 += fm.tower_count[tw]

        # Precompute pairwise owned-territory distances among {start_pos} U towers U supers
        key_nodes = list(dict.fromkeys([start_pos, *towers, *supers]))
        occ_d: dict[int, dict[int, int]] = {}
        for u in key_nodes:
            # Note: u might be unoccupied right now; find distance via its occupied neighbors!
            if state.occupied[u]:
                occ_d[u] = state.owned_bfs_all(u)
            else:
                nbs = [nb for nb in fm.adj[u] if state.occupied[nb]]
                if nbs:
                    # Multi-source BFS from occupied neighbors of u (since once u is occupied, dist(u, nb) = 1!)
                    dist = {nb: 1 for nb in nbs}
                    q = deque(nbs)
                    while q:
                        x = q.popleft()
                        dx = dist[x] + 1
                        for v in fm.adj[x]:
                            if state.occupied[v] and v not in dist:
                                dist[v] = dx
                                q.append(v)
                    dist[u] = 0
                    occ_d[u] = dist
                else:
                    occ_d[u] = {u: 0}

        def leg_otm_steps(u: int, v: int) -> int:
            if u == v:
                return 0
            if v in fm.adj[u]:
                return 0
            dm = occ_d.get(u, {})
            best_d = INF_DIST
            for nb in fm.adj[v]:
                d_nb = dm.get(nb, INF_DIST)
                if d_nb < best_d:
                    best_d = d_nb
            if best_d < INF_DIST:
                return best_d
            # Fallback to static physical distance if still connecting
            dp = int(fm.dist_phys[u, v])
            return max(0, dp - 1) if dp < INF_DIST else INF_DIST

        # Evaluate tower leg costs + optional scroll on tower legs
        n_tw = len(towers)
        n_s = len(supers)

        # Estimate drain value from each possible ending position `(end_node, wm_r, sup_r)`
        drain_cache: dict[tuple[int, int, int, bool], tuple[float, bool]] = {}

        def get_drain(pos_end: int, wr: int, sr: int, can_sc: bool) -> tuple[float, bool]:
            key = (pos_end, wr, sr, can_sc)
            if key not in drain_cache:
                # Approximate drain quickly: L6 cluster value minus OTM to nearest L6
                k = max(wr, sr)
                if k == 0:
                    drain_cache[key] = (0.0, False)
                else:
                    # Distance to nearest fresh L6 tile in same component
                    dm = occ_d.get(pos_end, {})
                    best_d_l6 = INF_DIST
                    for l6 in fm.l6_idxs:
                        if state.occupied[l6] or l6 in avoid_others or fm.comp_of[l6] != fm.comp_of[pos_end]:
                            continue
                        if l6 in fm.adj[pos_end]:
                            best_d_l6 = 0
                            break
                        for nb in fm.adj[l6]:
                            d_nb = dm.get(nb, INF_DIST)
                            if d_nb < best_d_l6:
                                best_d_l6 = d_nb
                    base_val = float(wr * fm.max_normal_wm) + float(sr * fm.max_normal_supply) * lam
                    walk_val = base_val - float(min(best_d_l6, 30) * mv_occ) * lam
                    if can_sc and best_d_l6 >= 2:
                        fly_val = base_val + float(mv_unocc) * lam
                        drain_cache[key] = (fly_val, True)
                    else:
                        drain_cache[key] = (walk_val, False)
            return drain_cache[key]

        # Enumerate all permutations of `supers` (typically n_s <= 6, <= 720 perms!)
        best_res: tuple[float, list[int], set[int], bool, int] = (-1e18, list(supers), set(), False, 0)

        # Build valid tower-step scroll choices:
        # NEVER waste a scarce Flying Raijin scroll on step 0 (approaching the FIRST tower while holding 0 buffs,
        # where fresh paving or walking is cheap!) — reserve scrolls for ti >= 1, supers, and far drain!
        tw_scroll_opts: list[tuple[set[int], float, int]] = []
        for mask_tw in range(1 << n_tw):
            if mask_tw & 1:
                continue  # Never burn a scroll on step 0 (pre-buff tower approach)
            sc_tw = mask_tw.bit_count()
            if sc_tw > scrolls_budget:
                continue
            cost_tw = 0.0
            cur = start_pos
            ok = True
            sc_set: set[int] = set()
            for ti, tw in enumerate(towers):
                if (mask_tw >> ti) & 1:
                    if fm.comp_of[cur] != fm.comp_of[tw]:
                        ok = False
                        break
                    cost_tw -= float(mv_unocc) * lam  # Scroll saves 40f move!
                    sc_set.add(ti)
                else:
                    otm_st = leg_otm_steps(cur, tw)
                    if otm_st >= INF_DIST:
                        ok = False
                        break
                    # Step 0 can be paved via fresh high-EV tiles, so discount step-0 approach OTM!
                    w_otm = float(otm_st * mv_occ) * lam * (0.25 if ti == 0 else 1.0)
                    cost_tw += w_otm
                cur = tw
            if ok:
                tw_scroll_opts.append((sc_set, cost_tw, sc_tw))

        if not tw_scroll_opts:
            return best_res

        # Partition supers: bosses vs trainings for smart pruning
        # If sup0 > 0, never visit a Training (0f Supply) while sup > 0 unless fewer than sup0 bosses exist
        n_boss_in_s = sum(1 for u in supers if fm.tile_type[u] == 202)
        for perm in itertools.permutations(supers):
            # Quick check: avoid wasting Supply on Training if we could put Bosses first
            if sup0 > 0 and n_boss_in_s > 0:
                s_tmp = sup0
                bad = False
                bosses_left = n_boss_in_s
                for u in perm:
                    if fm.tile_type[u] == 901 and s_tmp > 0 and bosses_left > 0:
                        bad = True
                        break
                    if fm.tile_type[u] == 202:
                        bosses_left -= 1
                    if s_tmp > 0:
                        s_tmp -= 1
                if bad:
                    continue

            # Simulate buff charges along `perm`
            wr = wm0
            sr = sup0
            gain = tower_sup_gain
            for u in perm:
                if wr > 0:
                    gain += float(fm.wm_bonus[u])
                    wr -= 1
                if sr > 0:
                    gain += float(fm.supply_save[u]) * lam
                    sr -= 1
            pos_after_tw = towers[-1] if towers else start_pos
            # Leg OTM steps for perm
            leg_steps = []
            cur = pos_after_tw
            feasible = True
            for u in perm:
                st_u = leg_otm_steps(cur, u)
                if st_u >= INF_DIST:
                    feasible = False
                    break
                leg_steps.append((st_u, fm.comp_of[cur] == fm.comp_of[u], fm.scroll_boss[u]))
                cur = u
            if not feasible:
                continue

            # Optimize scroll placement along `towers + perm + drain` via small DP over available scrolls
            for tw_sc_set, tw_cost, sc_used_tw in tw_scroll_opts:
                # Greedy-exact scroll choice across legs (n_s <= 6 -> enumerate subsets up to cap!)
                # Track live scroll count (gaining +1 on scroll_boss up to scroll_cap!)
                sc_start = scrolls_budget - sc_used_tw
                # Small recursion over perm steps
                def rec(idx: int, sc_now: int, used_tot: int, leg_cost: float, chosen_sc: tuple[int, ...]) -> None:
                    nonlocal best_res
                    if idx == n_s:
                        # Enforce strict end-of-job scroll reservation for downstream jobs!
                        if sc_now < min_scrolls_end:
                            return
                        end_node = perm[-1] if perm else pos_after_tw
                        d_val_no, _ = get_drain(end_node, wr, sr, False)
                        tot_no = gain + d_val_no - tw_cost - leg_cost
                        if tot_no > best_res[0]:
                            best_res = (tot_no, list(perm), tw_sc_set | set(chosen_sc), False, used_tot)
                        if sc_now - 1 >= min_scrolls_end and (wr > 0 or sr > 0):
                            d_val_sc, used_d = get_drain(end_node, wr, sr, True)
                            if used_d:
                                tot_sc = gain + d_val_sc - tw_cost - leg_cost
                                if tot_sc > best_res[0]:
                                    best_res = (tot_sc, list(perm), tw_sc_set | set(chosen_sc), True, used_tot + 1)
                        return
                    otm_st, same_comp, is_sc_boss = leg_steps[idx]
                    # Branch 1: walk
                    nsc_walk = min(fm.scroll_cap, sc_now + (1 if is_sc_boss else 0))
                    rec(idx + 1, nsc_walk, used_tot, leg_cost + float(otm_st * mv_occ) * lam, chosen_sc)
                    # Branch 2: scroll (only if same physical component & sc_now > 0 & otm_st > 0)
                    if sc_now > 0 and same_comp and otm_st >= 1:
                        nsc_fly = min(fm.scroll_cap, sc_now - 1 + (1 if is_sc_boss else 0))
                        rec(idx + 1, nsc_fly, used_tot + 1, leg_cost - float(mv_unocc) * lam, chosen_sc + (n_tw + idx,))

                rec(0, sc_start, sc_used_tw, 0.0, ())

        return best_res

    def plan_and_execute(
        self,
        state: FastState,
        *,
        pave_frontiers: bool = True,
        float_extra_supply: bool = False,
        early_single_wm_rocket: bool = False,
    ) -> tuple[FastState, dict[str, Any]]:
        """Solve & execute the optimal multi-team Stacked Strategic Buff Chain on `state`.

        Options:
          - `float_extra_supply`: Keep pure-L6 extra Supply towers unclaimed so downstream
            `alternating.sweep` / `floating_supply.repair` + `terminal_exchange` can weave
            them into the sweep with zero extra OTM!
          - `early_single_wm_rocket`: For Lv1 0-Buy right after Bagua, fire ONLY 1 carrier
            (either 1 WM tower or 1 stacked Supply+WM pair) on high-EXP Bosses/Trainings
            to rocket past Lv190 early while preserving the remaining towers for late harvest!
        """
        fm = self.fm
        t0 = time.perf_counter()

        # Check remaining unclaimed strategic nodes on mainland (and globally)
        rem_sup = [i for i, _ in fm.supply_tower_idxs if not state.occupied[i]]
        rem_wm = [i for i, _ in fm.wm_tower_idxs if not state.occupied[i]]
        rem_boss = [i for i in fm.boss_idxs if not state.occupied[i]]
        rem_train = [i for i in fm.training_idxs if not state.occupied[i]]
        active_buffs = any(state.wm[t] > 0 or state.sup[t] > 0 for t in state.unlocked_teams())

        if not (rem_sup or rem_wm or active_buffs):
            return state.clone(), {"skipped": True, "reason": "no_unclaimed_buff_towers"}

        # Protected set during frontier paving (reserve 32 contiguous L6 tiles so all Supply & WM drains hit L6!)
        res_l6 = _reserved_l6_drain_tiles(fm, state, reserve_count=32)
        protected = set(rem_sup) | set(rem_wm) | set(rem_boss) | set(rem_train) | res_l6

        # 1. Pave mainland connected frontier touching all mainland towers, bosses, trainings, and L6 core
        base = state.clone()
        if pave_frontiers:
            if early_single_wm_rocket:
                # For Lv1 Rollover Rocket: ONLY pave to the CLOSEST 1 WM tower + its nearest 3 high-EXP bosses/trainings!
                # Do NOT waste 14 days paving to all 11 mainland landmarks before smashing Lv190!
                unbuf_m = [t for t in base.unlocked_teams() if fm.comp_of[base.pos[t]] == fm.start_comp]
                main_wm_c = [u for u in rem_wm if fm.comp_of[u] == fm.start_comp]
                main_bt_c = [u for u in (rem_boss + rem_train) if fm.comp_of[u] == fm.start_comp]
                if main_wm_c and unbuf_m:
                    best_w = min(main_wm_c, key=lambda w: min(int(fm.dist_phys[base.pos[t], w]) for t in unbuf_m))
                    near_bt = sorted(main_bt_c, key=lambda u: (int(fm.dist_phys[best_w, u]), -fm.base_exp[u]))[:4]
                    mainland_targets = [best_w] + near_bt
                else:
                    mainland_targets = [u for u in (rem_wm + rem_boss + rem_train) if fm.comp_of[u] == fm.start_comp][:4]
            else:
                mainland_targets = [
                    u for u in (rem_sup + rem_wm + rem_boss + rem_train)
                    if fm.comp_of[u] == fm.start_comp
                ]
                if res_l6:
                    mainland_targets.append(next(iter(sorted(res_l6))))
            base = self._pave_mainland_frontiers(base, mainland_targets, protected)
        else:
            # Even if pave_frontiers=False (e.g. after sweep_protected_midgame), ensure mainland is unified!
            base = self._unify_mainland_components(base, protected)

        # Refresh remaining items after paving
        rem_sup = [i for i, _ in fm.supply_tower_idxs if not base.occupied[i]]
        rem_wm = [i for i, _ in fm.wm_tower_idxs if not base.occupied[i]]
        rem_boss = [i for i in fm.boss_idxs if not base.occupied[i]]
        rem_train = [i for i in fm.training_idxs if not base.occupied[i]]
        main_boss = [b for b in rem_boss if fm.comp_of[b] == fm.start_comp]
        main_train = [tr for tr in rem_train if fm.comp_of[tr] == fm.start_comp]
        main_sup = [w for w in rem_sup if fm.comp_of[w] == fm.start_comp]
        main_wm = [w for w in rem_wm if fm.comp_of[w] == fm.start_comp]

        # 2. First drain any ALREADY active buffs on teams (if prefix passed mid-buff)
        for t in base.unlocked_teams():
            if base.wm[t] > 0 or base.sup[t] > 0:
                # Assign nearby unclaimed bosses/trainings matching active buffs
                assign_s: list[int] = []
                if base.wm[t] > 0:
                    cands_s = [
                        u for u in (main_boss + ([] if base.sup[t] > 0 else main_train))
                        if not base.occupied[u] and fm.comp_of[u] == fm.comp_of[base.pos[t]]
                    ]
                    cands_s.sort(key=lambda u: (-fm.wm_bonus[u], int(fm.dist_phys[base.pos[t], u])))
                    assign_s = cands_s[: base.wm[t]]
                nxt = self._execute_single_carrier_chain(
                    base, t, [], assign_s, set(),
                    avoid_others=set(rem_sup) | set(rem_wm),
                    use_scroll_for_drain=False,
                )
                if nxt is not None:
                    base = nxt

        # Refresh remaining mainland items
        main_sup = [w for w in rem_sup if not base.occupied[w] and fm.comp_of[w] == fm.start_comp]
        main_wm = [w for w in rem_wm if not base.occupied[w] and fm.comp_of[w] == fm.start_comp]
        main_boss = [b for b in rem_boss if not base.occupied[b] and fm.comp_of[b] == fm.start_comp]
        main_train = [tr for tr in rem_train if not base.occupied[tr] and fm.comp_of[tr] == fm.start_comp]

        teams = [t for t in base.unlocked_teams() if fm.comp_of[base.pos[t]] == fm.start_comp]
        if not teams:
            teams = base.unlocked_teams()

        # 3. Generate ALL candidate Stacked & Unstacked Multi-Carrier Templates
        #    Each template is a list of carrier jobs: (tower_list, super_targets_list)
        templates: list[tuple[str, list[tuple[list[int], list[int]]]]] = []

        if early_single_wm_rocket and main_wm:
            # Lv1 Post-Bagua Rollover Rocket: fire ONLY 1 carrier to smash straight past Lv190
            # while leaving the remaining WM + Supply tower(s) untouched for Late Stacked Harvest!
            all_supers = sorted(main_boss + main_train, key=lambda u: (-fm.base_exp[u] - fm.wm_bonus[u], int(fm.dist_phys[main_wm[0], u])))
            for w1 in main_wm:
                # Option R1: 1 unstacked WM tower hitting top 4-6 bosses+trainings (preserves BOTH Supply towers!)
                cap_w = fm.tower_count[w1]
                supers_w = sorted(
                    main_boss + main_train,
                    key=lambda u: (-fm.base_exp[u] - fm.wm_bonus[u], int(fm.dist_phys[w1, u])),
                )[: min(cap_w, 5)]
                if supers_w:
                    templates.append((f"rocket_1wm({w1})", [([w1], supers_w)]))
                # Option R2: 1 stacked (s1 -> w1) carrier hitting all mainland bosses (rockets Lv190 + saves 360f+ Supply!)
                for s1 in main_sup:
                    boss_cap = min(fm.tower_count[s1] - 1, cap_w)
                    bosses_s = sorted(main_boss, key=lambda b: (-fm.wm_bonus[b], int(fm.dist_phys[w1, b])))[:boss_cap]
                    if bosses_s:
                        templates.append((f"rocket_stk({s1}->{w1})", [([s1, w1], bosses_s)]))
        elif len(main_sup) >= 1 and len(main_wm) >= 1:
            # Template Family A: Single Stacked Carrier (s1 -> w1) takes ALL mainland Bosses (gets +80f Supply & +WM on EVERY Boss!)
            #   while second WM tower w2 (sup == 0!) takes ALL mainland Trainings (+208 WM, 0 Supply wasted!)
            #   and second Supply tower s2 either drains purely on contiguous L6s OR floats for alternating/floating_supply!
            for s1 in main_sup:
                other_sups = [s for s in main_sup if s != s1]
                for w1 in main_wm:
                    other_wms = [w for w in main_wm if w != w1]
                    sup_after = fm.tower_count[s1] - 1
                    wm_after = fm.tower_count[w1]
                    boss_cap = min(sup_after, wm_after)
                    bosses_for_stk = sorted(main_boss, key=lambda b: (-fm.wm_bonus[b], int(fm.dist_phys[w1, b])))[:boss_cap]
                    rem_b = [b for b in main_boss if b not in bosses_for_stk]
                    jobs: list[tuple[list[int], list[int]]] = [([s1, w1], bosses_for_stk)]
                    if other_wms:
                        jobs.append(([other_wms[0]], rem_b + main_train))
                        for w_ex in other_wms[1:]:
                            jobs.append(([w_ex], []))
                    else:
                        extra_tr = main_train[: max(0, wm_after - len(bosses_for_stk))]
                        jobs[0] = ([s1, w1], bosses_for_stk + extra_tr)
                    if not float_extra_supply:
                        for s_ex in other_sups:
                            jobs.append(([s_ex], []))
                    templates.append((f"stacked_1({s1}->{w1}){'_flt' if float_extra_supply else ''}", jobs))

                    if other_wms and len(main_train) >= 2:
                        if len(main_boss) >= 3:
                            for split_k in range(2, len(main_boss)):
                                b_a = bosses_for_stk[:split_k]
                                b_b = [b for b in main_boss if b not in b_a]
                                jobs2 = [([s1, w1], b_a), ([other_wms[0]], b_b + main_train)]
                                if not float_extra_supply:
                                    jobs2.extend([([sx], []) for sx in other_sups])
                                templates.append((f"stacked_split{split_k}({s1}->{w1})", jobs2))

            # Template Family B: Double Stacked Carriers (s1->w1 AND s2->w2) if >=2 of each
            if len(main_sup) >= 2 and len(main_wm) >= 2 and not float_extra_supply:
                s_a, s_b = main_sup[0], main_sup[1]
                for w_a, w_b in ((main_wm[0], main_wm[1]), (main_wm[1], main_wm[0])):
                    b_a = [b for b in main_boss if int(fm.dist_phys[w_a, b]) <= int(fm.dist_phys[w_b, b])]
                    b_b = [b for b in main_boss if b not in b_a]
                    if b_a and b_b:
                        templates.append((
                            f"double_stacked({s_a}->{w_a},{s_b}->{w_b})",
                            [([s_a, w_a], b_a), ([s_b, w_b], b_b)],
                        ))

        # Template Family C: Unstacked Baseline (WM towers take Bosses+Trainings, Supply towers drain L6s or float)
        if not early_single_wm_rocket and (main_wm or main_sup):
            sup_jobs = [] if float_extra_supply else [([sx], []) for sx in main_sup]
            jobs_u: list[tuple[list[int], list[int]]] = []
            if len(main_wm) == 2:
                w0, w1 = main_wm[0], main_wm[1]
                all_sup_t = main_boss + main_train
                for mask in range(1 << len(all_sup_t)):
                    g0 = [all_sup_t[i] for i in range(len(all_sup_t)) if (mask >> i) & 1]
                    g1 = [all_sup_t[i] for i in range(len(all_sup_t)) if not ((mask >> i) & 1)]
                    if len(g0) <= fm.tower_count[w0] and len(g1) <= fm.tower_count[w1]:
                        d_sum = sum(int(fm.dist_phys[w0, u]) for u in g0) + sum(int(fm.dist_phys[w1, u]) for u in g1)
                        jobs_u.append((d_sum, [([w0], g0), ([w1], g1)] + sup_jobs))  # type: ignore[arg-type]
                jobs_u.sort(key=lambda x: x[0])  # type: ignore[index]
                for idx_u, (_, jb) in enumerate(jobs_u[:4]):  # type: ignore[misc]
                    templates.append((f"unstacked_{idx_u}{'_flt' if float_extra_supply else ''}", jb))
            elif len(main_wm) == 1:
                w0 = main_wm[0]
                all_sup_t = sorted(main_boss + main_train, key=lambda u: -fm.wm_bonus[u])[: fm.tower_count[w0]]
                templates.append(("unstacked_1wm", [([w0], all_sup_t)] + sup_jobs))
            elif sup_jobs:
                templates.append(("supply_only", sup_jobs))

        # 4. Evaluate EVERY template via exact per-carrier sequencing + live FastState execution!
        #    Order jobs so any job containing scroll-granting Lv6 bosses runs FIRST (replenishing scrolls for later jobs!)
        best_state: FastState | None = None
        best_obj: float = -1e18
        best_meta: dict[str, Any] = {}

        def _state_score(s_cand: FastState) -> float:
            # Exact unbiased remaining-tile fractional knapsack score (day-, cycle-, & tile-order-invariant!)
            return s_cand.exact_remaining_knapsack_score() - 0.001 * float(s_cand.total_otm)

        # Evaluate exact end-of-job scroll reservations across jobs (`reserve_modes = (2, 1, 0)`)
        # so downstream far towers (e.g., Supply far from L6 or WM far from L6) ALWAYS receive scrolls!
        for t_name, jobs in templates:
            ordered_jobs = sorted(
                jobs,
                key=lambda jb: (
                    -sum(1 for u in jb[1] if fm.scroll_boss[u]),
                    -len(jb[1]),
                    -len(jb[0]),
                ),
            )
            n_jobs = len(ordered_jobs)
            reserve_modes = (2, 1, 0) if n_jobs >= 3 else ((1, 0) if n_jobs == 2 else (0,))
            for sc_reserve_tot in reserve_modes:
                cur_st = base.clone()
                ok_all = True
                job_logs = []
                used_teams: set[int] = set()

                for j_idx, (tw_list, sup_list) in enumerate(ordered_jobs):
                    later_avoid: set[int] = set()
                    for l_tw, l_sup in ordered_jobs[j_idx + 1 :]:
                        later_avoid.update(l_tw)
                        later_avoid.update(l_sup)

                    cand_teams = [
                        t for t in cur_st.unlocked_teams()
                        if cur_st.wm[t] == 0 and cur_st.sup[t] == 0
                        and fm.comp_of[cur_st.pos[t]] == fm.comp_of[tw_list[0]]
                    ]
                    fresh_teams = [t for t in cand_teams if t not in used_teams]
                    if fresh_teams:
                        cand_teams = fresh_teams
                    if not cand_teams:
                        cand_teams = [t for t in cur_st.unlocked_teams() if cur_st.wm[t] == 0 and cur_st.sup[t] == 0]
                    if not cand_teams:
                        ok_all = False
                        break

                    chosen_t = min(cand_teams, key=lambda t: int(fm.dist_tp[cur_st.pos[t], tw_list[0]]))
                    used_teams.add(chosen_t)

                    # Reserve scrolls strictly for remaining downstream jobs!
                    rem_jobs_after = n_jobs - 1 - j_idx
                    min_sc_end = min(sc_reserve_tot, rem_jobs_after)
                    # Cap min_sc_end by maximum achievable scrolls after this job
                    max_achievable = min(
                        fm.scroll_cap,
                        cur_st.scrolls + sum(1 for u in sup_list if fm.scroll_boss[u] and not cur_st.occupied[u]),
                    )
                    min_sc_end = min(min_sc_end, max_achievable)

                    is_far_sup_now = (
                        not sup_list and tw_list and fm.tower_kind[tw_list[0]] == BUFF_SUPPLY
                        and min((int(fm.dist_phys[tw_list[0], l6]) for l6 in fm.l6_idxs if not cur_st.occupied[l6]), default=99) >= 10
                    )
                    _, ord_supers, sc_steps, sc_drain, sc_used = self._plan_carrier_sequence_exact(
                        cur_st,
                        cur_st.pos[chosen_t],
                        tw_list,
                        sup_list,
                        cur_st.scrolls,
                        avoid_others=later_avoid,
                        min_scrolls_end=min_sc_end,
                    )
                    if is_far_sup_now and cur_st.scrolls > min_sc_end:
                        sc_drain = True
                    nxt_st = self._execute_single_carrier_chain(
                        cur_st,
                        chosen_t,
                        tw_list,
                        ord_supers,
                        sc_steps,
                        avoid_others=later_avoid,
                        use_scroll_for_drain=sc_drain,
                    )
                    if nxt_st is None:
                        ok_all = False
                        break
                    job_logs.append({
                        "team": chosen_t,
                        "towers": [fm.idx_to_tid[x] for x in tw_list],
                        "supers": [fm.idx_to_tid[x] for x in ord_supers],
                        "scroll_steps": sorted(sc_steps),
                        "scroll_drain": sc_drain,
                        "wm_now": nxt_st.wm_bonus_total,
                        "sup_now": nxt_st.supply_saved_total,
                        "otm_now": nxt_st.total_otm,
                    })
                    cur_st = nxt_st

                if not ok_all:
                    continue

                rem_tr_left = [u for u in main_train if not cur_st.occupied[u]]
                rem_b_left = [u for u in main_boss if not cur_st.occupied[u]]
                miss_pen = 0 if early_single_wm_rocket else sum(fm.wm_bonus[u] for u in rem_tr_left + rem_b_left)
                sc_val = _state_score(cur_st) - float(miss_pen)
                if sc_val > best_obj:
                    best_obj = sc_val
                    best_state = cur_st
                    best_meta = {
                        "template": f"{t_name}[sc_res={sc_reserve_tot}]",
                        "jobs": job_logs,
                        "wm_bonus": cur_st.wm_bonus_total,
                        "supply_saved": cur_st.supply_saved_total,
                        "otm_total": cur_st.total_otm,
                        "day_done": cur_st.day,
                        "scrolls_left": cur_st.scrolls,
                        "elapsed_sec": round(time.perf_counter() - t0, 3),
                    }

        if best_state is None:
            return base, {"skipped": True, "reason": "no_feasible_template"}
        return best_state, best_meta


# =============================================================================
# 4. GLOBAL 3-TEAM LOW-OTM SWEEP + MULTI-OPERATOR LNS + CP-SAT + TAIL PACKING
# =============================================================================


def _select_sweep_polygon(
    fm: FastMap,
    state: FastState,
    *,
    budget: int,
    smooth: float = 1.0,
) -> set[int]:
    """Exact binary Potts s-t min-cut polygon selection with trial-cap & connector protection."""
    occ = state.occupied
    fresh = [i for i in range(fm.n) if not occ[i] and fm.tile_type[i] != 305]
    if not fresh or budget <= 0:
        return set()

    # Remaining global trial cap across unlocked teams
    trial_slots = sum(max(0, fm.max_trial_buffs - state.trial_cnt[t]) for t in state.unlocked_teams())

    # Identify mandatory net-positive anchors (Bosses, Trainings, Camps, L5/L6, Merchants, top Trials)
    lam = fm.lam
    forced_set: set[int] = set()
    trial_cands = []
    for u in fresh:
        tp = fm.tile_type[u]
        lv = fm.tile_level[u]
        if tp in (202, 901, 306):
            forced_set.add(u)
        elif tp == 302:
            forced_set.add(u)
        elif tp == 201 and lv in (5, 6):
            forced_set.add(u)
        elif tp == 201 and lv == 4 and fm.ev_ratio[u] > lam + 1e-6:
            forced_set.add(u)
        elif tp == 203 and fm.ev_ratio[u] > lam + 1e-6:
            trial_cands.append((fm.ev_ratio[u], fm.base_exp[u], u))
    trial_cands.sort(reverse=True)
    allowed_trials = {u for _, _, u in trial_cands[:trial_slots]}
    forced_set |= allowed_trials

    # Filter out disallowed trials (either low-EV L1 or exceeding cap)
    disallowed_trials = {u for u in fresh if fm.tile_type[u] == 203 and u not in allowed_trials}
    nodes = [u for u in fresh if u not in disallowed_trials]
    if not nodes:
        return set()

    # Connect every forced net-positive anchor (302 merchants, 203 trials, L4-L6, bosses, camps)
    # to the existing `occupied` set via minimum-regret corridors so NO isolated merchant/trial is ever skipped!
    # Filter out any 302/203 whose minimum bridge regret exceeds its food-equivalent surplus!
    reg_node = [
        0.0 if (occ[u] or fm.tile_type[u] == 306)
        else max(0.0, fm.post_cost[u] - fm.base_exp[u] / lam) + 0.5
        for u in range(fm.n)
    ]
    # Multi-source Dijkstra from `occupied` over walkable non-305 tiles (excluding disallowed_trials)
    dist_occ = [1e18] * fm.n
    par_occ = [-1] * fm.n
    pq_o: list[tuple[float, int]] = []
    for u in range(fm.n):
        if occ[u]:
            dist_occ[u] = 0.0
            pq_o.append((0.0, u))
    heapq.heapify(pq_o)
    while pq_o:
        du, u = heapq.heappop(pq_o)
        if du > dist_occ[u] + 1e-9:
            continue
        add_u = 0.0 if occ[u] else reg_node[u]
        for v in fm.adj[u]:
            if fm.tile_type[v] == 305 or v in disallowed_trials:
                continue
            nd = du + add_u
            if nd < dist_occ[v] - 1e-9:
                dist_occ[v] = nd
                par_occ[v] = u
                heapq.heappush(pq_o, (nd, v))

    # Keep 302/203 only if net surplus exceeds bridge regret, and add bridge corridor nodes to forced_set!
    refined_forced: set[int] = set()
    corridor_nodes: set[int] = set()
    for u in sorted(forced_set, key=lambda x: dist_occ[x]):
        if dist_occ[u] >= 1e17:
            continue
        tp = fm.tile_type[u]
        if tp in (302, 203):
            surp = fm.base_exp[u] / lam - fm.post_cost[u]
            # Need bridge regret + tiny return OTM < surplus
            if dist_occ[u] + 6.0 >= surp:
                continue
        refined_forced.add(u)
        # Trace corridor back to occupied (or already-added forced/corridor node)
        cur = par_occ[u]
        while cur >= 0 and not occ[cur] and cur not in corridor_nodes and cur not in refined_forced:
            corridor_nodes.add(cur)
            cur = par_occ[cur]

    forced_set = refined_forced | corridor_nodes

    if sum(fm.post_cost[u] for u in forced_set) > budget:
        # Late-game / low-budget fallback: do not force anchors exceeding budget
        forced_set = set()

    idx_map = {u: k for k, u in enumerate(nodes)}
    n_v = len(nodes)
    arcs_u: list[int] = []
    arcs_v: list[int] = []
    for k, u in enumerate(nodes):
        for nb in fm.adj[u]:
            if nb > u and nb in idx_map:
                arcs_u.append(k)
                arcs_v.append(idx_map[nb])
    eu = np.asarray(arcs_u, dtype=np.int32)
    ev = np.asarray(arcs_v, dtype=np.int32)
    costs = np.asarray([fm.post_cost[u] for u in nodes], dtype=np.float64)
    prizes = np.asarray(
        [
            (fm.base_exp[u] + (fm.camp_food_by_day[state.day] * lam if fm.tile_type[u] == 306 else 0.0))
            for u in nodes
        ],
        dtype=np.float64,
    )
    forced_arr = np.asarray([idx_map[u] for u in forced_set if u in idx_map], dtype=np.int32)

    def _cut(price: float) -> set[int]:
        source, sink = n_v, n_v + 1
        prec = 1000.0
        unary = np.rint(prec * (prizes - price * costs)).astype(np.int64)
        bnd = round(prec * smooth)
        if len(forced_arr) > 0:
            big = 1 + int(np.abs(unary).sum()) + 2 * bnd * max(1, len(eu))
            unary[forced_arr] = big
        idx_a = np.arange(n_v, dtype=np.int32)
        rows = np.concatenate((eu, ev, np.full(n_v, source, dtype=np.int32), idx_a))
        cols = np.concatenate((ev, eu, idx_a, np.full(n_v, sink, dtype=np.int32)))
        cap = np.concatenate((
            np.full(2 * len(eu), bnd, dtype=np.int64),
            np.maximum(0, unary),
            np.maximum(0, -unary),
        ))
        net = coo_matrix((cap, (rows, cols)), shape=(n_v + 2, n_v + 2)).tocsr()
        net.eliminate_zeros()
        fl = maximum_flow(net, source, sink)
        res = net - fl.flow
        res.eliminate_zeros()
        reach = breadth_first_order(res, source, directed=True, return_predecessors=False)
        return {nodes[i] for i in reach if i < n_v}

    lo, hi = 0.0, max((fm.ev_ratio[u] for u in nodes), default=1.0) + 1.0
    selected = set(forced_set)
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        ch = _cut(mid)
        if sum(fm.post_cost[u] for u in ch) <= budget:
            selected = ch
            hi = mid
        else:
            lo = mid

    # Prune sub-marginal pendant leaves (degree <= 1 in selected U occupied)
    while True:
        leaves = {
            u for u in selected - forced_set
            if fm.ev_ratio[u] < lam
            and sum(1 for nb in fm.adj[u] if nb in selected or occ[nb]) <= 1
        }
        if not leaves:
            break
        selected -= leaves

    # Greedy notch-closing fill up to budget using remaining high-EV / L3 / 303 / adjacent L2 tiles
    spent = sum(fm.post_cost[u] for u in selected)
    left = budget - spent
    deg = {u: sum(1 for nb in fm.adj[u] if nb in selected or occ[nb]) for u in nodes}
    rem_pool = [u for u in nodes if u not in selected]
    min_c = min((fm.post_cost[u] for u in rem_pool), default=120)
    while left >= min_c:
        best_u = -1
        best_sc = -1e18
        for u in rem_pool:
            if u in selected:
                continue
            c = fm.post_cost[u]
            if c > left or deg[u] == 0:
                continue
            if fm.ev_ratio[u] < lam - 0.025 and deg[u] < 2:
                continue
            sc = (fm.base_exp[u] - lam * c + smooth * (2.0 * deg[u] - len(fm.adj[u]))) / max(1, c)
            if sc > best_sc:
                best_sc = sc
                best_u = u
        if best_u < 0:
            break
        selected.add(best_u)
        left -= fm.post_cost[best_u]
        for nb in fm.adj[best_u]:
            if nb in deg:
                deg[nb] += 1

    return selected


def _partition_targets_3team(
    fm: FastMap,
    state: FastState,
    targets: set[int],
) -> dict[int, set[int]]:
    """Balanced geodesic Voronoi territory partition across unlocked teams respecting 6/team trial cap."""
    teams = state.unlocked_teams()
    assign: dict[int, set[int]] = {t: set() for t in teams}
    if not targets or not teams:
        return assign

    rem_ap = {
        t: state.team_ap_avail(t) + fm.daily_ap_recovery * max(0, fm.season_days - state.day)
        for t in teams
    }
    rem_trials = {t: max(0, fm.max_trial_buffs - state.trial_cnt[t]) for t in teams}

    # Group targets by physical component
    by_comp: dict[int, list[int]] = defaultdict(list)
    for u in targets:
        by_comp[fm.comp_of[u]].append(u)

    # 1. Assign non-start remote components wholly to the team already there (or closest via portal)
    for comp, nodes in sorted(by_comp.items()):
        if comp == fm.start_comp:
            continue
        t_in = [t for t in teams if fm.comp_of[state.pos[t]] == comp]
        tr_need = sum(1 for u in nodes if fm.trial_buff_id[u] != 0)
        cand_ts = [t for t in (t_in or teams) if rem_trials[t] >= tr_need and rem_ap[t] >= len(nodes)]
        if not cand_ts:
            cand_ts = t_in or teams
        chosen = min(cand_ts, key=lambda t: (min(int(fm.dist_tp[state.pos[t], u]) for u in nodes), len(assign[t])))
        for u in nodes:
            if fm.trial_buff_id[u] != 0:
                if rem_trials[chosen] > 0:
                    assign[chosen].add(u)
                    rem_trials[chosen] -= 1
            else:
                assign[chosen].add(u)
        rem_ap[chosen] -= len(nodes)

    # 2. Partition start_comp targets via balanced multi-source geodesic Voronoi + k-medoids spread
    main_nodes = by_comp.get(fm.start_comp, [])
    if not main_nodes:
        return assign

    main_teams = [t for t in teams if fm.comp_of[state.pos[t]] == fm.start_comp]
    if not main_teams:
        main_teams = list(teams)

    # Initial seeds = team current positions (or farthest-point spread if two teams sit on same tile!)
    seeds: dict[int, int] = {}
    used_pos: set[int] = set()
    for t in main_teams:
        p = state.pos[t]
        if p in used_pos or fm.comp_of[p] != fm.start_comp:
            # Pick target tile farthest from existing seeds
            if used_pos:
                p = max(main_nodes, key=lambda u: min(int(fm.dist_phys[u, s]) for s in used_pos))
            else:
                p = main_nodes[0]
        seeds[t] = p
        used_pos.add(p)

    # Assign trials first (strictly respecting rem_trials[t] <= 6!)
    main_trials = [u for u in main_nodes if fm.trial_buff_id[u] != 0]
    main_regular = [u for u in main_nodes if fm.trial_buff_id[u] == 0]
    for u in sorted(main_trials, key=lambda x: min(int(fm.dist_phys[x, seeds[t]]) for t in main_teams)):
        avail_t = [t for t in main_teams if rem_trials[t] > 0]
        if not avail_t:
            continue
        best_t = min(avail_t, key=lambda t: (int(fm.dist_phys[u, seeds[t]]), len(assign[t])))
        assign[best_t].add(u)
        rem_trials[best_t] -= 1
        rem_ap[best_t] -= 1

    # Balanced Voronoi with hard AP cap & smooth load penalty so all 3 teams finish together!
    target_load = max(1, len(main_regular) // max(1, len(main_teams)))
    hard_cap = {t: max(20, min(rem_ap[t] - 8, target_load + 35)) for t in main_teams}
    # Ensure sum of hard_cap >= len(main_regular)
    if sum(hard_cap.values()) < len(main_regular):
        for t in main_teams:
            hard_cap[t] = max(hard_cap[t], rem_ap[t] - 2)

    def _margin(u: int) -> tuple[int, int]:
        ds = sorted(int(fm.dist_phys[u, seeds[t]]) for t in main_teams)
        return (-(ds[1] - ds[0]) if len(ds) >= 2 else 0, ds[0])

    for u in sorted(main_regular, key=_margin):
        best_t = min(
            main_teams,
            key=lambda t: (
                int(fm.dist_phys[u, seeds[t]])
                + 0.25 * max(0, len(assign[t]) - target_load)
                + (5000.0 if len(assign[t]) >= hard_cap[t] else 0.0)
            ),
        )
        assign[best_t].add(u)
        rem_ap[best_t] -= 1

    # 3. 3 passes of majority-neighbor spatial smoothing (eliminates jagged borders & specks!)
    owner = {u: t for t, s in assign.items() for u in s if fm.comp_of[u] == fm.start_comp}
    for _ in range(3):
        changed = False
        for u in main_regular:
            cur_t = owner[u]
            nb_counts = Counter(owner[nb] for nb in fm.adj[u] if nb in owner)
            if not nb_counts:
                continue
            top_t, top_c = nb_counts.most_common(1)[0]
            if top_t != cur_t and top_c > nb_counts.get(cur_t, 0) + 1 and rem_ap[top_t] > 5:
                assign[cur_t].remove(u)
                assign[top_t].add(u)
                owner[u] = top_t
                rem_ap[cur_t] += 1
                rem_ap[top_t] -= 1
                changed = True
        if not changed:
            break

    return assign


def _warnsdorff_walk(
    fm: FastMap,
    start_idx: int,
    territory: set[int],
    occupied_init: bytearray,
    *,
    rng: random.Random | None = None,
) -> list[int]:
    """Articulation-aware Warnsdorff continuous walk over `territory` minimizing OTM jumps."""
    if not territory:
        return []
    rem = set(territory)
    occ = bytearray(occupied_init)
    adj = fm.adj
    route: list[int] = []
    cur = start_idx

    # Precompute dynamic remaining degree inside `rem`
    deg: dict[int, int] = {u: sum(1 for nb in adj[u] if nb in rem) for u in rem}

    def _is_local_cut(v: int) -> bool:
        """Fast 3-hop local connectivity check: does removing `v` disconnect `v`'s neighbors in `rem`?"""
        nbs = [nb for nb in adj[v] if nb in rem]
        if len(nbs) <= 1:
            return False
        # BFS up to depth 3 inside `rem \ {v}` from nbs[0]
        target_nbs = set(nbs[1:])
        seen = {v, nbs[0]}
        q = deque([(nbs[0], 0)])
        while q:
            x, d = q.popleft()
            if d >= 4:
                continue
            for w in adj[x]:
                if w in rem and w not in seen:
                    if w in target_nbs:
                        target_nbs.remove(w)
                        if not target_nbs:
                            return False
                    seen.add(w)
                    q.append((w, d + 1))
        return True

    # Sort by physical component: finish current component first, then remote component(s)!
    while rem:
        # 1. Check 0-OTM adjacent neighbors in `rem`
        adj_cands = [nb for nb in adj[cur] if nb in rem]
        if adj_cands:
            if len(adj_cands) == 1:
                nxt = adj_cands[0]
            else:
                # Warnsdorff + local articulation avoidance + slight boundary hugging
                def _score(v: int) -> tuple[int, int, int, float]:
                    d_v = deg[v]
                    # Degree-0 (isolated tip) is only last; degree-1 is immediate leaf!
                    cut = 1 if (d_v >= 2 and _is_local_cut(v)) else 0
                    # Prefer staying hugged against occupied boundary
                    occ_nbs = sum(1 for w in adj[v] if occ[w])
                    jitter = rng.random() * 0.15 if rng is not None else 0.0
                    return (cut, d_v, -occ_nbs, jitter)

                nxt = min(adj_cands, key=_score)
        else:
            # 2. Must jump: prefer same physical component as `cur`, minimizing static distance & degree
            same_c = [u for u in rem if fm.comp_of[u] == fm.comp_of[cur]]
            pool = same_c if same_c else list(rem)
            # Prefer frontier tiles already adjacent to `occ` (so OTM stays tiny!)
            nxt = min(
                pool,
                key=lambda u: (
                    int(fm.dist_tp[cur, u]),
                    0 if any(occ[nb] for nb in adj[u]) else 1,
                    deg[u],
                ),
            )

        route.append(nxt)
        rem.remove(nxt)
        occ[nxt] = 1
        for nb in adj[nxt]:
            if nb in deg:
                deg[nb] -= 1
        cur = nxt

    return route


@dataclass
class ReplayStats:
    state: FastState
    otm_events: list[tuple[int, int, int, int, int]]  # (team, route_idx, src, dst, otm_food)
    executed_counts: list[int]
    unexecuted_remaining: int


def replay_team_routes(
    base_state: FastState,
    routes: dict[int, list[int]],
    *,
    scroll_legs: set[tuple[int, int]] | None = None,
    stop_food_reserve: int = 0,
    close_season: bool = False,
) -> ReplayStats:
    """Fast exact v4 multi-team interleaved replay of ordered capture lists `routes[t]`."""
    st = base_state.clone()
    fm = st.fm
    teams = sorted(routes.keys())
    ptrs = {t: 0 for t in teams}
    lens = {t: len(routes[t]) for t in teams}
    otm_events: list[tuple[int, int, int, int, int]] = []
    sc_set = scroll_legs or set()

    # Reserve food threshold (if stop_food_reserve > 0, stop when projected remaining food <= reserve)
    while not st.season_over:
        progressed = False
        # First advance pointers past already-occupied tiles
        for t in teams:
            r = routes[t]
            while ptrs[t] < lens[t] and st.occupied[r[ptrs[t]]]:
                ptrs[t] += 1

        if all(ptrs[t] >= lens[t] for t in teams):
            break

        if stop_food_reserve > 0 and st.projected_remaining_food() <= stop_food_reserve:
            break

        # Score ready teams for next immediate step (zero-OTM & high-AP & early-EXP priority for Lv1!)
        made_move_today = False
        while True:
            # Pick best team that can act RIGHT NOW without ending the day
            best_act: tuple[float, int, int, bool, bool] | None = None
            for t in teams:
                r = routes[t]
                while ptrs[t] < lens[t] and st.occupied[r[ptrs[t]]]:
                    ptrs[t] += 1
                if ptrs[t] >= lens[t] or not st.unlocked[t]:
                    continue
                idx = r[ptrs[t]]
                if not st.can_take_trial(t, idx):
                    ptrs[t] += 1
                    continue
                use_fly = (t, ptrs[t]) in sc_set and st.can_fly_to(t, idx)
                need_portal = (fm.comp_of[st.pos[t]] != fm.comp_of[idx])
                if use_fly:
                    mv_c, otm_c = 0, 0
                elif need_portal:
                    mv_c, ops = st.occ_portal_plan(st.pos[t], idx)
                    if ops is None or mv_c >= INF_INT:
                        continue
                    otm_c = max(0, mv_c - st.move_unocc_cost)
                else:
                    mv_c, otm_c, _ = st.occ_bfs_cost(st.pos[t], idx)
                    if mv_c >= INF_INT:
                        continue
                ch_c = st.challenge_food(t, idx)
                if st.food < mv_c + ch_c:
                    continue
                if not st.can_initiate_occupy(t, idx):
                    continue
                if fm.tile_type[idx] == 302 and not st.can_trade_now():
                    continue
                # Priority: 0-OTM first, high AP first, high EXP/food first (great for Lv1 leveling!)
                prio = (
                    otm_c * 10.0
                    - st.team_ap_avail(t) * 2.0
                    - (fm.base_exp[idx] * 0.5 if st.level < fm.max_daily_food_level else 0.0)
                    - (200.0 if fm.tile_type[idx] == 306 else 0.0)
                )
                if best_act is None or prio < best_act[0]:
                    best_act = (prio, t, idx, use_fly, need_portal)

            if best_act is None:
                break

            _, t, idx, use_fly, need_portal = best_act
            src_before = st.pos[t]
            otm_before = st.total_otm
            ok = st.move_and_capture(t, idx, wait=False, fly=use_fly, allow_portal=need_portal)
            if not ok:
                break
            otm_delta = st.total_otm - otm_before
            if otm_delta > 0:
                otm_events.append((t, ptrs[t], src_before, idx, otm_delta))
            ptrs[t] += 1
            progressed = True
            made_move_today = True
            if stop_food_reserve > 0 and st.projected_remaining_food() <= stop_food_reserve:
                break

        if stop_food_reserve > 0 and st.projected_remaining_food() <= stop_food_reserve:
            break

        if not made_move_today:
            # Check if ANY remaining target is even topologically reachable from any team
            any_reach = False
            for t in teams:
                r = routes[t]
                while ptrs[t] < lens[t] and st.occupied[r[ptrs[t]]]:
                    ptrs[t] += 1
                if ptrs[t] < lens[t] and st.unlocked[t]:
                    idx = r[ptrs[t]]
                    if fm.comp_of[st.pos[t]] != fm.comp_of[idx]:
                        c_p, ops = st.occ_portal_plan(st.pos[t], idx)
                        if ops is not None and c_p < INF_INT:
                            any_reach = True
                    else:
                        if st.occ_bfs_cost(st.pos[t], idx)[0] < INF_INT:
                            any_reach = True
            if not any_reach:
                # Try advancing unreachable head items to the back (frontier may open later!)
                skipped_any = False
                for t in teams:
                    if ptrs[t] < lens[t]:
                        ptrs[t] += 1
                        skipped_any = True
                if not skipped_any:
                    break
                continue
            if st.day >= fm.season_days:
                break
            st.end_day()
        elif not progressed:
            break

    if close_season:
        st.close_remaining_days()

    rem_cnt = sum(max(0, lens[t] - ptrs[t]) for t in teams)
    return ReplayStats(
        state=st,
        otm_events=otm_events,
        executed_counts=[ptrs.get(t, 0) for t in range(3)],
        unexecuted_remaining=rem_cnt,
    )


def _continue_sweep_to_reserve(state: FastState, *, stop_food_reserve: int = 1600) -> FastState:
    """If planned routes finish with leftover food > `stop_food_reserve`, continue zero/low-OTM high-EV sweep."""
    st = state.clone()
    fm = st.fm
    while not st.season_over and st.projected_remaining_food() > stop_food_reserve:
        made_today = False
        while st.projected_remaining_food() > stop_food_reserve:
            # Pick best immediate 0-OTM (or low-OTM if stuck) capture across all unlocked teams
            best: tuple[float, int, int, bool] | None = None
            for t in st.unlocked_teams():
                if st.team_ap_avail(t) <= 0:
                    # Only check 0-AP tiles (306/901)
                    adj_c = [nb for nb in fm.adj[st.pos[t]] if not st.occupied[nb] and fm.occupy_ap[nb] == 0 and fm.tile_type[nb] != 305]
                else:
                    adj_c = [nb for nb in fm.adj[st.pos[t]] if not st.occupied[nb] and fm.tile_type[nb] != 305]
                for nb in adj_c:
                    if not st.can_take_trial(t, nb):
                        continue
                    if fm.tile_type[nb] == 302 and not st.can_trade_now():
                        continue
                    tot_c = st.move_unocc_cost + st.challenge_food(t, nb)
                    if st.food < tot_c:
                        continue
                    ex = float(fm.base_exp[nb]) + (fm.camp_food_by_day[st.day] * fm.lam if fm.tile_type[nb] == 306 else 0.0)
                    deg_f = sum(1 for w in fm.adj[nb] if not st.occupied[w] and fm.tile_type[w] != 305)
                    # Boundary-hugging high-EV score
                    sc = (ex / max(1, tot_c)) * 100.0 - 0.5 * deg_f + 0.05 * st.team_ap_avail(t)
                    if best is None or sc > best[0]:
                        best = (sc, t, nb, False)

            if best is None:
                # Try lowest-OTM high-EV frontier tile across all teams (unbounded owned BFS if needed!)
                for t in st.unlocked_teams():
                    if st.team_ap_avail(t) <= 0:
                        continue
                    od = st.owned_bfs_all(st.pos[t])
                    for u_o, d_o in od.items():
                        if not st.occupied[u_o]:
                            continue
                        for nb in fm.adj[u_o]:
                            if st.occupied[nb] or fm.tile_type[nb] == 305 or not st.can_take_trial(t, nb):
                                continue
                            if fm.tile_type[nb] == 302 and not st.can_trade_now():
                                continue
                            tot_c = d_o * st.move_occ_cost + st.move_unocc_cost + st.challenge_food(t, nb)
                            if st.food < tot_c:
                                continue
                            ex = float(fm.base_exp[nb]) + (fm.camp_food_by_day[st.day] * fm.lam if fm.tile_type[nb] == 306 else 0.0)
                            sc = ex - float(tot_c) * fm.lam - float(d_o * st.move_occ_cost) * fm.lam
                            if best is None or sc > best[0]:
                                best = (sc, t, nb, False)

            if best is None:
                break
            _, t, nb, use_fly = best
            if not st.move_and_capture(t, nb, wait=False, fly=use_fly):
                break
            made_today = True

        if st.projected_remaining_food() <= stop_food_reserve:
            break
        if st.day >= fm.season_days:
            # Only exit on the final day AFTER attempting all moves on that day!
            break
        if not made_today and st.occ_count >= fm.n - 2:
            break
        st.end_day()
    return st


def _eval_routes_score(fm: FastMap, rep: ReplayStats) -> float:
    """Exact unbiased score combining live Pure EXP + fractional knapsack over remaining tiles - OTM tie-break."""
    st = rep.state
    return st.exact_remaining_knapsack_score() - 0.002 * float(st.total_otm)


# -----------------------------------------------------------------------------
# LNS Operator A: Corridor & Shortcut Re-routing (2-opt, bridges, L1/L2 prune, scroll)
# -----------------------------------------------------------------------------


def op_corridor_reroute(
    base_state: FastState,
    routes: dict[int, list[int]],
    *,
    max_iters: int = 3,
    time_limit: float = 4.0,
) -> tuple[dict[int, list[int]], ReplayStats, dict[str, int]]:
    """Operator A: Eliminate OTM via 2-opt/Or-opt reversal, fresh L3/303 bridges, L1/L2 pruning, & scrolls."""
    fm = base_state.fm
    t0 = time.perf_counter()
    cur_routes = {t: list(r) for t, r in routes.items()}
    best_rep = replay_team_routes(base_state, cur_routes)
    best_sc = _eval_routes_score(fm, best_rep)
    stats = {"reversals": 0, "bridges": 0, "prunes": 0, "scrolls": 0}

    for _it in range(max_iters):
        if time.perf_counter() - t0 > time_limit:
            break
        improved = False

        # Sort OTM jumps descending by food cost
        otm_sorted = sorted(best_rep.otm_events, key=lambda x: -x[4])
        in_any = {u for r in cur_routes.values() for u in r}

        # A1. 2-opt segment reversal around top OTM jumps
        for t, r_idx, src, dst, otm_f in otm_sorted[:18]:
            if time.perf_counter() - t0 > time_limit:
                break
            r = cur_routes[t]
            if r_idx >= len(r) or r[r_idx] != dst:
                continue
            n_r = len(r)
            # Try reversing suffix window [r_idx : j] or prefix window [i : r_idx]
            cand_windows: list[tuple[int, int]] = []
            # Find positions j > r_idx where r[j-1] is adjacent to src (0-OTM reversal!)
            for j in range(r_idx + 2, min(n_r + 1, r_idx + 55)):
                if r[j - 1] in fm.adj[src]:
                    cand_windows.append((r_idx, j))
            # Find positions i < r_idx where r[i] is adjacent to dst
            for i in range(max(0, r_idx - 55), max(0, r_idx - 1)):
                if r[i] in fm.adj[dst]:
                    cand_windows.append((i, r_idx))
            # Also try short blind reversals around the jump
            for span in (4, 8, 16):
                if r_idx + span <= n_r:
                    cand_windows.append((r_idx, r_idx + span))

            for a, b in cand_windows[:10]:
                trial_r = {k: list(v) for k, v in cur_routes.items()}
                trial_r[t] = r[:a] + r[a:b][::-1] + r[b:]
                rep = replay_team_routes(base_state, trial_r)
                sc = _eval_routes_score(fm, rep)
                if sc > best_sc + 0.05 or (abs(sc - best_sc) <= 0.05 and rep.state.total_otm < best_rep.state.total_otm):
                    cur_routes = trial_r
                    best_rep = rep
                    best_sc = sc
                    stats["reversals"] += 1
                    improved = True
                    break

        # A2. Fresh low-regret bridge insertion replacing expensive OTM jumps
        otm_sorted = sorted(best_rep.otm_events, key=lambda x: -x[4])
        in_any = {u for r in cur_routes.values() for u in r}
        for t, r_idx, src, dst, otm_f in otm_sorted[:14]:
            if time.perf_counter() - t0 > time_limit:
                break
            if otm_f < 16 or fm.comp_of[src] != fm.comp_of[dst]:
                continue
            r = cur_routes[t]
            if r_idx >= len(r) or r[r_idx] != dst:
                continue
            # Shortest fresh-only bridge (1..4 tiles) from src to dst
            pq: list[tuple[float, int, list[int]]] = [(0.0, src, [])]
            best_b_cost: dict[int, float] = {src: 0.0}
            found_bridge: list[int] | None = None
            while pq:
                c_u, u, path_u = heapq.heappop(pq)
                if c_u > best_b_cost.get(u, 1e18):
                    continue
                if len(path_u) >= 4:
                    continue
                for v in fm.adj[u]:
                    if v == dst and path_u:
                        if c_u < float(otm_f) - 1.0:
                            found_bridge = path_u
                        pq.clear()
                        break
                    if base_state.occupied[v] or v in in_any or fm.tile_type[v] in (305, 203):
                        continue
                    reg = max(0.0, fm.post_cost[v] - fm.base_exp[v] / fm.lam) + 1.0
                    nc = c_u + reg
                    if nc < float(otm_f) - 1.0 and nc < best_b_cost.get(v, 1e18):
                        best_b_cost[v] = nc
                        heapq.heappush(pq, (nc, v, path_u + [v]))
            if found_bridge:
                trial_r = {k: list(v) for k, v in cur_routes.items()}
                trial_r[t] = r[:r_idx] + found_bridge + r[r_idx:]
                rep = replay_team_routes(base_state, trial_r)
                sc = _eval_routes_score(fm, rep)
                if sc > best_sc + 0.05:
                    cur_routes = trial_r
                    best_rep = rep
                    best_sc = sc
                    in_any.update(found_bridge)
                    stats["bridges"] += 1
                    improved = True

        # A3. Prune sub-marginal L1/L2 tiles whose removal improves score
        for t in sorted(cur_routes.keys()):
            if time.perf_counter() - t0 > time_limit:
                break
            r = cur_routes[t]
            low_idxs = [
                i for i, u in enumerate(r)
                if fm.tile_type[u] == 201 and fm.tile_level[u] in (1, 2)
                and (i == 0 or i == len(r) - 1 or r[i + 1] in fm.adj[r[i - 1]])
            ]
            if low_idxs:
                drop_set = set(low_idxs)
                trial_r = {k: list(v) for k, v in cur_routes.items()}
                trial_r[t] = [u for i, u in enumerate(r) if i not in drop_set]
                rep = replay_team_routes(base_state, trial_r)
                sc = _eval_routes_score(fm, rep)
                if sc > best_sc + 0.05:
                    cur_routes = trial_r
                    best_rep = rep
                    best_sc = sc
                    stats["prunes"] += len(drop_set)
                    improved = True

        if not improved:
            break

    return cur_routes, best_rep, stats


# -----------------------------------------------------------------------------
# LNS Operator B: Cross-Team Region & Border Transfer
# -----------------------------------------------------------------------------


def op_cross_team_transfer(
    base_state: FastState,
    routes: dict[int, list[int]],
    *,
    max_iters: int = 3,
    time_limit: float = 4.0,
) -> tuple[dict[int, list[int]], ReplayStats, dict[str, int]]:
    """Operator B: Move deadhead pockets & boundary clusters between T0, T1, T2 to kill OTM."""
    fm = base_state.fm
    t0 = time.perf_counter()
    cur_routes = {t: list(r) for t, r in routes.items()}
    best_rep = replay_team_routes(base_state, cur_routes)
    best_sc = _eval_routes_score(fm, best_rep)
    stats = {"transfers": 0, "single_moves": 0}
    teams = sorted(cur_routes.keys())
    if len(teams) < 2:
        return cur_routes, best_rep, stats

    for _it in range(max_iters):
        if time.perf_counter() - t0 > time_limit:
            break
        improved = False

        # Segment transfer triggered by OTM jumps: move pocket bounded by OTM jumps to adjacent team!
        otm_by_team: dict[int, list[int]] = defaultdict(list)
        for t, r_idx, _, _, otm_f in best_rep.otm_events:
            if otm_f >= 8:
                otm_by_team[t].append(r_idx)

        for t1 in teams:
            if time.perf_counter() - t0 > time_limit:
                break
            r1 = cur_routes[t1]
            if not r1:
                continue
            cuts = sorted(set([0] + [i for i in otm_by_team.get(t1, []) if 0 < i < len(r1)] + [len(r1)]))
            # Candidate pockets between consecutive OTM jumps (length 1..35)
            pockets = [
                (cuts[k], cuts[k + 1])
                for k in range(len(cuts) - 1)
                if 1 <= cuts[k + 1] - cuts[k] <= 35
            ]
            # Prioritize smaller deadhead pockets first
            pockets.sort(key=lambda ab: ab[1] - ab[0])

            for a, b in pockets[:18]:
                if time.perf_counter() - t0 > time_limit:
                    break
                seg = r1[a:b]
                if not seg:
                    continue
                seg_trials = sum(1 for u in seg if fm.trial_buff_id[u] != 0)
                seg_comp = fm.comp_of[seg[0]]
                moved = False
                for t2 in teams:
                    if t2 == t1:
                        continue
                    r2 = cur_routes[t2]
                    # Check trial cap on t2
                    t2_trials = base_state.trial_cnt[t2] + sum(1 for u in r2 if fm.trial_buff_id[u] != 0)
                    if t2_trials + seg_trials > fm.max_trial_buffs:
                        continue
                    # Find 0-OTM insertion sites in r2 adjacent to seg[0] or seg[-1]
                    ins_cands: list[tuple[int, bool]] = []
                    for pos2, u2 in enumerate(r2):
                        if fm.comp_of[u2] != seg_comp:
                            continue
                        if seg[0] in fm.adj[u2]:
                            ins_cands.append((pos2 + 1, False))
                        if len(seg) > 1 and seg[-1] in fm.adj[u2]:
                            ins_cands.append((pos2 + 1, True))
                    if not ins_cands:
                        continue
                    for pos2, rev in ins_cands[:4]:
                        seg_use = seg[::-1] if rev else seg
                        trial_r = {k: list(v) for k, v in cur_routes.items()}
                        trial_r[t1] = r1[:a] + r1[b:]
                        trial_r[t2] = r2[:pos2] + seg_use + r2[pos2:]
                        rep = replay_team_routes(base_state, trial_r)
                        sc = _eval_routes_score(fm, rep)
                        if sc > best_sc + 0.05 or (abs(sc - best_sc) <= 0.05 and rep.state.total_otm < best_rep.state.total_otm):
                            cur_routes = trial_r
                            best_rep = rep
                            best_sc = sc
                            stats["transfers"] += 1
                            improved = True
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    break  # Re-index after mutation

        if not improved:
            break

    return cur_routes, best_rep, stats


# -----------------------------------------------------------------------------
# LNS Operator C: OR-Tools CP-SAT `AddCircuit` Local Tour + SciPy HiGHS MILP Polish
# -----------------------------------------------------------------------------


def _solve_cpsat_open_path_window(
    fm: FastMap,
    window_req: list[int],
    window_opt: list[int],
    prev_tile: int,
    next_tile: int | None,
    *,
    mv_occ: int,
    time_limit_sec: float = 1.5,
) -> list[int] | None:
    """Exact OR-Tools CP-SAT `AddCircuit` open-path prize-collecting local tour (60-140 tiles)."""
    if not HAS_ORTOOLS or len(window_req) < 4:
        return None

    nodes = list(window_req) + list(window_opt)
    n_req = len(window_req)
    n_all = len(nodes)
    node_to_k = {u: k + 1 for k, u in enumerate(nodes)}  # 1..n_all; 0 = dummy depot
    depot = 0

    model = cp_model.CpModel()
    arcs: list[tuple[int, int, Any]] = []
    obj_terms: list[Any] = []
    arc_vars: dict[tuple[int, int], Any] = {}

    lam = fm.lam
    # Scale food cost by 10 to keep exact integer weights
    SCALE = 10

    def add_arc(i: int, j: int, cost_int: int, hint: int = 0) -> None:
        v = model.NewBoolVar(f"x_{i}_{j}")
        arcs.append((i, j, v))
        arc_vars[(i, j)] = v
        if cost_int != 0:
            obj_terms.append(cost_int * v)
        if hint:
            model.AddHint(v, hint)

    # Hint sets for incumbent sequence: 0 -> 1 -> 2 -> ... -> n_req -> 0
    inc_edges = {(depot, 1), (n_req, depot)}
    for k in range(1, n_req):
        inc_edges.add((k, k + 1))

    # 1. Depot -> entry arcs (entry cost from prev_tile)
    for idx_u, u in enumerate(nodes, 1):
        d_p = int(fm.dist_phys[prev_tile, u])
        if d_p >= INF_DIST:
            continue
        otm_c = max(0, d_p - 1) * mv_occ
        # Only allow reasonable entry points (plus incumbent start 1)
        if idx_u == 1 or otm_c <= 8 * mv_occ:
            add_arc(depot, idx_u, otm_c * SCALE, hint=1 if (depot, idx_u) in inc_edges else 0)

    # 2. Exit -> depot arcs (exit cost to next_tile, or 0 if end of route)
    for idx_u, u in enumerate(nodes, 1):
        if next_tile is None:
            otm_c = 0
        else:
            d_n = int(fm.dist_phys[u, next_tile])
            if d_n >= INF_DIST:
                continue
            otm_c = max(0, d_n - 1) * mv_occ
        if idx_u == n_req or next_tile is None or otm_c <= 8 * mv_occ:
            add_arc(idx_u, depot, otm_c * SCALE, hint=1 if (idx_u, depot) in inc_edges else 0)

    # 3. Internal arcs: ALL 0-OTM hex edges + sparse K=8 nearest OTM chords + incumbent edges
    for idx_u, u in enumerate(nodes, 1):
        added_j: set[int] = set()
        # 0-OTM hex neighbors
        for nb in fm.adj[u]:
            j = node_to_k.get(nb)
            if j is not None and j != idx_u:
                add_arc(idx_u, j, 0, hint=1 if (idx_u, j) in inc_edges else 0)
                added_j.add(j)
        # Incumbent next edge guaranteed present
        if idx_u < n_req and (idx_u + 1) not in added_j:
            v = nodes[idx_u]
            d_uv = int(fm.dist_phys[u, v])
            otm_c = max(0, d_uv - 1) * mv_occ if d_uv < INF_DIST else 200
            add_arc(idx_u, idx_u + 1, otm_c * SCALE, hint=1)
            added_j.add(idx_u + 1)
        # Sparse nearest OTM chords (K=8)
        dists = []
        for idx_v, v in enumerate(nodes, 1):
            if idx_v == idx_u or idx_v in added_j:
                continue
            d_uv = int(fm.dist_phys[u, v])
            if d_uv < 18:
                dists.append((d_uv, idx_v))
        dists.sort()
        for d_uv, idx_v in dists[:8]:
            otm_c = max(0, d_uv - 1) * mv_occ
            add_arc(idx_u, idx_v, otm_c * SCALE, hint=0)

    # 4. Self-loops for optional prize-collecting bridge tiles (`window_opt`)
    for idx_u in range(n_req + 1, n_all + 1):
        u = nodes[idx_u - 1]
        # Regret if visited = max(0, post_cost - base_exp/lam) + tiny tie-break
        reg_food = max(0.0, fm.post_cost[u] - fm.base_exp[u] / lam) + 0.5
        # Skipping saves `reg_food`; equivalently, self-loop has cost -reg_food * SCALE
        skip_v = model.NewBoolVar(f"skip_{idx_u}")
        arcs.append((idx_u, idx_u, skip_v))
        arc_vars[(idx_u, idx_u)] = skip_v
        obj_terms.append(-int(round(reg_food * SCALE)) * skip_v)
        model.AddHint(skip_v, 1)

    model.AddCircuit(arcs)
    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    # Extract ordered open path from depot -> ... -> depot
    nxt_of: dict[int, int] = {}
    for (i, j), v in arc_vars.items():
        if i != j and solver.Value(v) == 1:
            nxt_of[i] = j
    if depot not in nxt_of:
        return None

    order: list[int] = []
    cur = nxt_of[depot]
    seen_k: set[int] = set()
    while cur != depot:
        if cur in seen_k or cur not in nxt_of:
            return None
        seen_k.add(cur)
        order.append(nodes[cur - 1])
        cur = nxt_of[cur]
    return order


def _scipy_milp_frontier_polish(
    base_state: FastState,
    routes: dict[int, list[int]],
    best_rep: ReplayStats,
    *,
    time_limit: float = 2.0,
) -> tuple[dict[int, list[int]], ReplayStats, int]:
    """SciPy HiGHS MILP budget-constrained zero-OTM frontier ear-insertion & low-EV swap."""
    fm = base_state.fm
    st_end = best_rep.state
    rem_food = st_end.projected_remaining_food()
    if rem_food < 40:
        return routes, best_rep, 0

    in_routes = {u for r in routes.values() for u in r}
    # Find all unoccupied fresh tiles NOT in routes that are directly adjacent to at least one route tile
    cand_attach: dict[int, tuple[int, int]] = {}  # fresh_tile -> (team, insert_pos)
    for t, r in routes.items():
        t_trials = base_state.trial_cnt[t] + sum(1 for u in r if fm.trial_buff_id[u] != 0)
        for pos, u in enumerate(r):
            for nb in fm.adj[u]:
                if base_state.occupied[nb] or nb in in_routes or nb in cand_attach:
                    continue
                if fm.tile_type[nb] == 305:
                    continue
                if fm.trial_buff_id[nb] != 0 and t_trials >= fm.max_trial_buffs:
                    continue
                # Check if inserting nb right after pos stays adjacent to r[pos+1] (zero extra OTM!)
                if pos + 1 == len(r) or r[pos + 1] in fm.adj[nb]:
                    cand_attach[nb] = (t, pos + 1)

    if not cand_attach:
        return routes, best_rep, 0

    cands = sorted(cand_attach.keys())
    m = len(cands)
    c_obj = np.asarray([-float(fm.base_exp[u]) for u in cands], dtype=np.float64)
    costs = np.asarray([float(fm.post_cost[u]) for u in cands], dtype=np.float64)

    # Constraints: total cost <= rem_food - 8 (leave tiny margin) AND per-team trial cap
    rows_A = [costs]
    ub_A = [float(max(0, rem_food - 8))]
    for t in sorted(routes.keys()):
        t_trials = base_state.trial_cnt[t] + sum(1 for u in routes[t] if fm.trial_buff_id[u] != 0)
        slack_tr = max(0, fm.max_trial_buffs - t_trials)
        row_t = np.asarray(
            [1.0 if (cand_attach[u][0] == t and fm.trial_buff_id[u] != 0) else 0.0 for u in cands],
            dtype=np.float64,
        )
        if row_t.sum() > slack_tr:
            rows_A.append(row_t)
            ub_A.append(float(slack_tr))

    A = np.vstack(rows_A)
    res = milp(
        c=c_obj,
        integrality=np.ones(m, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, -np.inf, np.asarray(ub_A, dtype=np.float64)),
        options={"time_limit": float(time_limit)},
    )
    if not res.success or res.x is None:
        return routes, best_rep, 0

    picks = [cands[i] for i in range(m) if res.x[i] > 0.5]
    if not picks:
        return routes, best_rep, 0

    # Insert picks into routes (grouped by team, sorted descending by insert position to preserve indices)
    trial_r = {k: list(v) for k, v in routes.items()}
    by_t: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for u in picks:
        t, pos = cand_attach[u]
        by_t[t].append((pos, u))
    for t, items in by_t.items():
        items.sort(key=lambda x: -x[0])
        for pos, u in items:
            trial_r[t].insert(pos, u)

    rep = replay_team_routes(base_state, trial_r)
    if _eval_routes_score(fm, rep) > _eval_routes_score(fm, best_rep) + 0.05:
        return trial_r, rep, len(picks)
    return routes, best_rep, 0


def op_cpsat_milp_local_tour(
    base_state: FastState,
    routes: dict[int, list[int]],
    *,
    window_size: int = 85,
    max_windows: int = 5,
    time_limit: float = 10.0,
) -> tuple[dict[int, list[int]], ReplayStats, dict[str, int]]:
    """Operator C: OR-Tools CP-SAT `AddCircuit` local tour optimization + SciPy HiGHS MILP polish."""
    fm = base_state.fm
    t0 = time.perf_counter()
    cur_routes = {t: list(r) for t, r in routes.items()}
    best_rep = replay_team_routes(base_state, cur_routes)
    best_sc = _eval_routes_score(fm, best_rep)
    stats = {"cpsat_windows_tried": 0, "cpsat_improvements": 0, "milp_insertions": 0}

    if HAS_ORTOOLS:
        # Pick highest-OTM windows across teams (60..130 tiles each!)
        win_cands: list[tuple[int, int, int, int]] = []  # (-otm_in_win, team, a, b)
        otm_by_t: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for t, r_idx, _, _, otm_f in best_rep.otm_events:
            otm_by_t[t].append((r_idx, otm_f))

        half = max(30, window_size // 2)
        for t, evs in otm_by_t.items():
            r = cur_routes[t]
            n_r = len(r)
            if n_r < 8:
                continue
            used_centers: list[int] = []
            for r_idx, _ in sorted(evs, key=lambda x: -x[1]):
                if any(abs(r_idx - c) < half // 2 for c in used_centers):
                    continue
                a = max(0, r_idx - half)
                b = min(n_r, a + window_size)
                a = max(0, b - window_size)
                # Ensure single physical component inside window
                comp0 = fm.comp_of[r[r_idx]]
                while a < r_idx and fm.comp_of[r[a]] != comp0:
                    a += 1
                while b > r_idx + 1 and fm.comp_of[r[b - 1]] != comp0:
                    b -= 1
                if b - a < 6:
                    continue
                w_otm = sum(f for idx_e, f in evs if a <= idx_e < b)
                win_cands.append((-w_otm, t, a, b))
                used_centers.append(r_idx)

        win_cands.sort()
        in_all = {u for r in cur_routes.values() for u in r}
        for _, t, a, b in win_cands[:max_windows]:
            rem_time = time_limit - (time.perf_counter() - t0)
            if rem_time < 0.8:
                break
            r = cur_routes[t]
            if b > len(r):
                continue
            w_req = r[a:b]
            comp0 = fm.comp_of[w_req[0]]
            if any(fm.comp_of[u] != comp0 for u in w_req):
                continue
            prev_t = r[a - 1] if a > 0 else base_state.pos[t]
            next_t = r[b] if b < len(r) else None
            if fm.comp_of[prev_t] != comp0:
                continue
            if next_t is not None and fm.comp_of[next_t] != comp0:
                next_t = None

            # Collect up to 12 adjacent fresh L3/303 optional bridge tiles
            w_set = set(w_req)
            opt_cands = []
            for u in w_req:
                for nb in fm.adj[u]:
                    if (
                        not base_state.occupied[nb]
                        and nb not in in_all
                        and nb not in w_set
                        and fm.tile_type[nb] in (201, 303)
                        and (fm.tile_type[nb] == 303 or fm.tile_level[nb] >= 3)
                    ):
                        deg_in = sum(1 for x in fm.adj[nb] if x in w_set)
                        if deg_in >= 2:
                            opt_cands.append((-deg_in, -fm.ev_ratio[nb], nb))
            opt_cands.sort()
            w_opt = list(dict.fromkeys(nb for _, _, nb in opt_cands))[:12]

            stats["cpsat_windows_tried"] += 1
            per_win_t = min(2.0, max(0.6, rem_time / max(1, max_windows - stats["cpsat_windows_tried"] + 1)))
            new_seg = _solve_cpsat_open_path_window(
                fm,
                w_req,
                w_opt,
                prev_t,
                next_t,
                mv_occ=base_state.move_occ_cost,
                time_limit_sec=per_win_t,
            )
            if new_seg is None:
                continue
            trial_r = {k: list(v) for k, v in cur_routes.items()}
            trial_r[t] = r[:a] + new_seg + r[b:]
            rep = replay_team_routes(base_state, trial_r)
            sc = _eval_routes_score(fm, rep)
            if sc > best_sc + 0.05 or (abs(sc - best_sc) <= 0.05 and rep.state.total_otm < best_rep.state.total_otm):
                cur_routes = trial_r
                best_rep = rep
                best_sc = sc
                in_all.update(new_seg)
                stats["cpsat_improvements"] += 1

    # SciPy HiGHS MILP budget-constrained zero-OTM frontier polish
    if time.perf_counter() - t0 < time_limit:
        cur_routes, best_rep, n_ins = _scipy_milp_frontier_polish(
            base_state, cur_routes, best_rep, time_limit=min(2.0, max(0.5, time_limit - (time.perf_counter() - t0)))
        )
        stats["milp_insertions"] = n_ins

    return cur_routes, best_rep, stats


# -----------------------------------------------------------------------------
# LNS Operator D: Exact End-of-Season Tail Packing (0-6 leftover food!)
# -----------------------------------------------------------------------------


def _tail_fractional_ub(rem_food: int, max_ev: float) -> float:
    if rem_food < 40:
        return 0.0
    return float(rem_food) * max_ev


def _exact_residue_dfs(
    state: FastState,
    *,
    max_depth: int = 6,
    max_nodes: int = 6000,
) -> FastState:
    """Exact short-horizon DFS packing the final ~120-900 food down to 0-6 leftover food."""
    fm = state.fm
    best_st = state.clone()
    best_st.close_remaining_days()
    best_key = (best_st.pure_exp, -best_st.food)
    nodes = [0]

    def dfs(st: FastState, depth: int) -> None:
        nonlocal best_st, best_key
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return
        rem_f = st.projected_remaining_food()
        # Tight upper bound check
        if st.pure_exp + int(rem_f * 0.76) + 1 < best_key[0]:
            return

        # Terminal evaluation
        if depth == max_depth or rem_f < 40 or st.season_over:
            term = st.clone()
            term.close_remaining_days()
            k = (term.pure_exp, -term.food)
            if k > best_key:
                best_key = k
                best_st = term
            return

        # Enumerate diverse immediate 0-OTM (and <= 16f OTM) captures across teams
        # Group by (cost_class) so we always explore 40f, 120f, 128f, 136f, 144f, 152f, 160f!
        by_cost: dict[int, tuple[float, int, int]] = {}  # total_cost -> (exp, team, tile_idx)
        for t in st.unlocked_teams():
            p = st.pos[t]
            # 0-OTM adjacent candidates
            for nb in fm.adj[p]:
                if st.occupied[nb] or fm.tile_type[nb] == 305:
                    continue
                if not st.can_take_trial(t, nb):
                    continue
                if fm.tile_type[nb] == 302 and not st.can_trade_now():
                    continue
                tot_c = st.move_unocc_cost + st.challenge_food(t, nb)
                if tot_c > rem_f:
                    continue
                ex = fm.base_exp[nb] + (fm.wm_bonus[nb] if st.wm[t] > 0 else 0)
                if fm.tile_type[nb] == 306:
                    tot_c = max(1, tot_c - fm.camp_food_by_day[st.day])
                prev = by_cost.get(tot_c)
                if prev is None or ex > prev[0]:
                    by_cost[tot_c] = (float(ex), t, nb)

        # Also check OTM frontier merchants / tiles whenever remaining food is tight OR no 0-OTM adjacent tile exists!
        if rem_f <= 320 or not by_cost:
            max_d_o = 5 if by_cost else 24
            for t in st.unlocked_teams():
                od = st.owned_bfs_all(st.pos[t])
                for u_o, d_o in od.items():
                    if not st.occupied[u_o] or d_o > max_d_o:
                        continue
                    for nb in fm.adj[u_o]:
                        if st.occupied[nb] or fm.tile_type[nb] == 305:
                            continue
                        if not st.can_take_trial(t, nb):
                            continue
                        if fm.tile_type[nb] == 302 and not st.can_trade_now():
                            continue
                        tot_c = d_o * st.move_occ_cost + st.move_unocc_cost + st.challenge_food(t, nb)
                        if tot_c > rem_f:
                            continue
                        ex = fm.base_exp[nb]
                        prev = by_cost.get(tot_c)
                        if prev is None or ex > prev[0]:
                            by_cost[tot_c] = (float(ex), t, nb)

        if not by_cost:
            term = st.clone()
            term.close_remaining_days()
            k = (term.pure_exp, -term.food)
            if k > best_key:
                best_key = k
                best_st = term
            return

        # Order candidates: exact residue match (rem_f - tot_c < 8) FIRST, then highest EXP/cost
        cands = sorted(
            by_cost.items(),
            key=lambda kv: (
                0 if (rem_f - kv[0]) <= 6 else 1,
                -(kv[1][0] / max(1, kv[0])),
                -kv[1][0],
            ),
        )
        for _, (_, t, nb) in cands[:8]:
            nxt = st.clone()
            if nxt.move_and_capture(t, nb, wait=True):
                dfs(nxt, depth + 1)

    dfs(state, 0)
    return best_st


def op_exact_tail_packing(
    base_state: FastState,
    routes: dict[int, list[int]],
    *,
    tail_food_windows: tuple[int, ...] = (1600, 2400),
    beam_width: int = 44,
    time_limit: float = 5.0,
) -> tuple[FastState, dict[str, Any]]:
    """Operator D: Exact end-of-season beam search + residue DFS packing leftover food to 0-6."""
    fm = base_state.fm
    t0 = time.perf_counter()

    # Baseline: run routes to completion, sweep any excess food down to ~900, then exact residue DFS!
    full_rep = replay_team_routes(base_state, routes, close_season=False)
    st_after_routes = _continue_sweep_to_reserve(full_rep.state, stop_food_reserve=900)
    best_final = _exact_residue_dfs(st_after_routes, max_depth=9, max_nodes=12000)
    best_key = (best_final.pure_exp, -best_final.food)
    best_win = 0

    for win_food in tail_food_windows:
        if time.perf_counter() - t0 > time_limit:
            break
        rep_cut = replay_team_routes(base_state, routes, stop_food_reserve=win_food, close_season=False)
        st_start = _continue_sweep_to_reserve(rep_cut.state, stop_food_reserve=win_food)

        # Multi-team exact beam search with food-residue diversity bucketing
        beam: list[FastState] = [st_start]
        max_steps = max(12, win_food // 110 + 4)

        for _step in range(max_steps):
            if time.perf_counter() - t0 > time_limit or not beam:
                break
            next_pool: list[tuple[float, FastState]] = []
            # Bucket by (food_left // 8) to preserve ALL achievable food residues!
            buckets: dict[int, list[tuple[float, FastState]]] = defaultdict(list)

            for st in beam:
                rem_f = st.projected_remaining_food()
                if rem_f <= 620:
                    # Hand off to exact residue DFS!
                    fin = _exact_residue_dfs(st, max_depth=6, max_nodes=2500)
                    k = (fin.pure_exp, -fin.food)
                    if k > best_key:
                        best_key = k
                        best_final = fin
                        best_win = win_food
                    continue

                # Expand best actions across cost classes (40, 120, 128, 136, 144, 152, 160)
                cands_by_cost: dict[int, tuple[float, int, int, bool]] = {}
                for t in st.unlocked_teams():
                    p = st.pos[t]
                    # 0-OTM adjacent tiles
                    for nb in fm.adj[p]:
                        if st.occupied[nb] or fm.tile_type[nb] == 305:
                            continue
                        if not st.can_take_trial(t, nb):
                            continue
                        if fm.tile_type[nb] == 302 and not st.can_trade_now():
                            continue
                        tot_c = st.move_unocc_cost + st.challenge_food(t, nb)
                        if tot_c > rem_f:
                            continue
                        ex = float(fm.base_exp[nb]) + (float(fm.wm_bonus[nb]) if st.wm[t] > 0 else 0.0)
                        if fm.tile_type[nb] == 306:
                            ex += fm.camp_food_by_day[st.day] * fm.lam
                        # Prefer tiles with remaining adjacent fresh neighbors (avoid dead-ends!)
                        deg_f = sum(1 for w in fm.adj[nb] if not st.occupied[w] and fm.tile_type[w] != 305)
                        sc_c = ex + 0.3 * deg_f
                        prev = cands_by_cost.get(tot_c)
                        if prev is None or sc_c > prev[0]:
                            cands_by_cost[tot_c] = (sc_c, t, nb, False)

                    # If no adjacent tiles, check nearest low-OTM frontier tile for this team
                    if not any(not st.occupied[nb] and fm.tile_type[nb] != 305 for nb in fm.adj[p]):
                        od = st.owned_bfs_all(p)
                        best_jump: tuple[float, int, int] | None = None
                        for u_o, d_o in od.items():
                            if not st.occupied[u_o] or d_o > 8:
                                continue
                            for nb in fm.adj[u_o]:
                                if st.occupied[nb] or fm.tile_type[nb] == 305:
                                    continue
                                if not st.can_take_trial(t, nb):
                                    continue
                                if fm.tile_type[nb] == 302 and not st.can_trade_now():
                                    continue
                                tot_c = d_o * st.move_occ_cost + st.move_unocc_cost + st.challenge_food(t, nb)
                                if tot_c > rem_f:
                                    continue
                                ratio = fm.base_exp[nb] / max(1, tot_c)
                                if best_jump is None or ratio > best_jump[0]:
                                    best_jump = (ratio, tot_c, nb)
                        if best_jump is not None:
                            _, tot_c, nb = best_jump
                            if tot_c not in cands_by_cost:
                                cands_by_cost[tot_c] = (float(fm.base_exp[nb]), t, nb, False)

                    # Also check scroll jump if scrolls > 0 and high-value tile exists
                    if st.scrolls > 0 and st.occupied[p]:
                        fly_ts = st.flying_reachable_set(t)
                        best_fl = None
                        for nb in fly_ts:
                            if st.occupied[nb] or fm.tile_type[nb] == 305 or not st.can_take_trial(t, nb):
                                continue
                            if fm.tile_type[nb] == 302 and not st.can_trade_now():
                                continue
                            tot_c = st.challenge_food(t, nb)
                            if tot_c > rem_f:
                                continue
                            ex = float(fm.base_exp[nb])
                            if best_fl is None or (ex / max(1, tot_c + 1)) > best_fl[0]:
                                best_fl = (ex / max(1, tot_c + 1), tot_c, nb)
                        if best_fl is not None:
                            cands_by_cost[-1 - best_fl[1]] = (float(fm.base_exp[best_fl[2]]) + 20.0, t, best_fl[2], True)

                if not cands_by_cost:
                    term = st.clone()
                    term.close_remaining_days()
                    k = (term.pure_exp, -term.food)
                    if k > best_key:
                        best_key = k
                        best_final = term
                        best_win = win_food
                    continue

                # Expand top 4 cost-diverse actions from this state
                top_c = sorted(
                    cands_by_cost.items(),
                    key=lambda kv: (kv[1][0] / max(1, abs(kv[0]))),
                    reverse=True,
                )[:4]
                for _, (_, t, nb, use_fly) in top_c:
                    nxt = st.clone()
                    if not nxt.move_and_capture(t, nb, wait=True, fly=use_fly):
                        continue
                    rem_n = nxt.projected_remaining_food()
                    est = float(nxt.pure_exp) + _tail_fractional_ub(rem_n, fm.lam + 0.015)
                    b_key = rem_n // 8
                    buckets[b_key].append((est, nxt))

            # Select diverse top `beam_width` states across residue buckets
            # First take top-1 from each residue bucket, then fill remaining slots by score
            chosen: list[tuple[float, FastState]] = []
            leftovers: list[tuple[float, FastState]] = []
            for b_list in buckets.values():
                b_list.sort(key=lambda x: -x[0])
                chosen.append(b_list[0])
                leftovers.extend(b_list[1:3])
            chosen.sort(key=lambda x: -x[0])
            if len(chosen) > beam_width:
                beam = [s for _, s in chosen[:beam_width]]
            else:
                leftovers.sort(key=lambda x: -x[0])
                need = beam_width - len(chosen)
                beam = [s for _, s in chosen] + [s for _, s in leftovers[:need]]

        # Finish any surviving beam states
        for st in beam[:10]:
            fin = _exact_residue_dfs(st, max_depth=9, max_nodes=6000)
            k = (fin.pure_exp, -fin.food)
            if k > best_key:
                best_key = k
                best_final = fin
                best_win = win_food

    # Final residue tightening pass: if food_left >= 8, try packing directly from dynamic tail reserves
    if best_final.food >= 8 and time.perf_counter() - t0 < time_limit:
        unit_tile_cost = fm.move_unocc_post + int(round(120 * (1.0 + fm.bagua_disc)))  # ~136f post-Bagua L3 cost
        for mult in (5, 7, 9, 11):
            res_f = mult * unit_tile_cost
            if time.perf_counter() - t0 > time_limit or best_final.food <= 6:
                break
            rep_r = replay_team_routes(base_state, routes, stop_food_reserve=res_f, close_season=False)
            st_r = _continue_sweep_to_reserve(rep_r.state, stop_food_reserve=res_f)
            fin = _exact_residue_dfs(st_r, max_depth=10, max_nodes=18000)
            k = (fin.pure_exp, -fin.food)
            if k > best_key:
                best_key = k
                best_final = fin
                best_win = res_f

    return best_final, {
        "best_window_food": best_win,
        "pure_exp": best_final.pure_exp,
        "food_left": best_final.food,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# 5. UNIFIED `GlobalSweepLNS` ORCHESTRATOR & WAVE-2 PUBLIC API
# =============================================================================


@dataclass
class OptimizeResult:
    state: FastState
    lines: list[str]
    pure_exp: int
    food_left: int
    total_otm_food: int
    war_merit_bonus: int
    supply_saved: int
    camp_food: int
    rollover_food: int
    bagua_day: int | None
    elapsed_sec: float
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_sim_session(self) -> SimSession:
        """Rebuild a strictly replayed live `SimSession` matching `self.lines`."""
        mm = self.state.fm.mm
        sim = SimSession(mm)
        for act in parse_txt_route_actions(self.lines):
            k = act["kind"]
            t = act.get("team_id")
            u = act.get("target_tile_id")
            if k == "BUY_LEVEL":
                sim.buy_level(t, act["amount"])
            elif k == "SELECT_TEAM":
                sim._select(t)
            elif k == "CLAIM_WEEKLY":
                sim.s = sim.eng.apply(sim.s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
                sim.lines.append(f"CLAIM_WEEKLY {act['amount']}")
            elif k == "PATROL":
                sim.patrol_if_needed()
            elif k == "END_DAY":
                before = sim.s.food
                sim.s = sim.eng.apply(sim.s, Action(ActionKind.END_DAY), allow_gaps=False).state
                sim.rollover_food += max(0, sim.s.food - before)
                sim.lines.append("END_DAY")
                if not sim.eng.season_over(sim.s):
                    sim.lines.append(f"Day{sim.s.day}")
            else:
                fam = MovementFamily[act["family"]] if act.get("family") else None
                prior = sim.s
                had_sup = prior.team(t).buff_remaining("兵粮") > 0
                res = sim.eng.apply(prior, Action(ActionKind[k], team_id=t, target_tile_id=u, family=fam), allow_gaps=False)
                if k == "MOVE":
                    entry = 0 if u in prior.occupied_tiles else sim.eng.move_food_cost(prior, u)
                    sim.total_otm += max(0, res.food_spent - entry)
                    sim.lines.append(f"MOVE T{t} {u} {fam.name}")
                elif k == "SCROLL_TELEPORT":
                    sim.lines.append(f"SCROLL_TELEPORT T{t} {u} FLYING_RAIJIN")
                elif k == "TELEPORT":
                    sim.lines.append(f"TELEPORT T{t} {u}")
                else:
                    if had_sup:
                        sim.supply_saved += mm.supply_save.get(u, 0)
                    if res.breakdown and res.breakdown.war_merit_bonus_exp:
                        sim.wm_gained += res.breakdown.war_merit_bonus_exp
                    if k == "OCCUPY" and mm.d.tiles[u].type == 306:
                        sim.camp_food_gained += res.state.food - prior.food + res.food_spent
                    sim.lines.append(f"{k} T{t} {u}")
                sim.s = res.state
                if not sim.eng.has_bagua(prior) and sim.eng.has_bagua(sim.s):
                    sim.bagua_day = sim.s.day
        return sim


class GlobalSweepLNS:
    """Universal Map-Agnostic Post-Prefix / Full-Season v4 Optimizer (Lv1 & Lv190)."""

    def __init__(self, fm: FastMap) -> None:
        self.fm = fm
        self.buff_planner = StackedBuffChainPlanner(fm)

    def _run_sweep_and_lns_from_post_buff(
        self,
        post_buff: FastState,
        *,
        time_budget_sec: float = 20.0,
        enable_cpsat: bool = True,
        enable_tail_packing: bool = True,
        seed: int = 0,
    ) -> tuple[FastState, dict[str, Any]]:
        fm = self.fm
        t0 = time.perf_counter()
        rng = random.Random(seed)
        telem: dict[str, Any] = {}

        # Remaining food budget
        rem_budget = post_buff.projected_remaining_food()
        # Add future camp food estimate if any camps remain
        rem_camps_est = sum(fm.camp_food_by_day[min(fm.season_days, post_buff.day + 5)] for c in fm.camp_idxs if not post_buff.occupied[c])
        total_budget = rem_budget + rem_camps_est

        # 1. Multi-variant regularized polygon + Warnsdorff 3-team initial sweep construction
        best_routes: dict[int, list[int]] | None = None
        best_rep: ReplayStats | None = None
        best_sc = -1e18

        variants = [(0.8, 120), (1.35, 160), (0.45, 80)]
        for v_i, (smooth, reserve) in enumerate(variants):
            if time.perf_counter() - t0 > time_budget_sec * 0.35 and best_routes is not None:
                break
            poly = _select_sweep_polygon(fm, post_buff, budget=max(0, total_budget - reserve), smooth=smooth)
            part = _partition_targets_3team(fm, post_buff, poly)
            routes = {
                t: _warnsdorff_walk(fm, post_buff.pos[t], part.get(t, set()), post_buff.occupied, rng=rng if v_i > 0 else None)
                for t in post_buff.unlocked_teams()
            }
            rep = replay_team_routes(post_buff, routes)
            sc = _eval_routes_score(fm, rep)
            if sc > best_sc:
                best_sc = sc
                best_routes = routes
                best_rep = rep

        assert best_routes is not None and best_rep is not None
        telem["initial_sweep"] = {
            "otm": best_rep.state.total_otm - post_buff.total_otm,
            "total_otm": best_rep.state.total_otm,
            "score": round(best_sc, 2),
            "pure_exp": best_rep.state.pure_exp,
            "food_left": best_rep.state.food,
        }

        # 2. Multi-Operator LNS Loop (Operators A, B, C)
        lns_budget = max(2.0, time_budget_sec - (time.perf_counter() - t0) - (4.5 if enable_tail_packing else 0.5))
        lns_end = time.perf_counter() + lns_budget

        # Operator A: Corridor & Shortcut Re-routing
        best_routes, best_rep, st_a = op_corridor_reroute(
            post_buff, best_routes, max_iters=3, time_limit=min(4.0, max(0.5, lns_end - time.perf_counter()))
        )
        telem["op_a_corridor"] = {**st_a, "total_otm": best_rep.state.total_otm, "score": round(_eval_routes_score(fm, best_rep), 2)}

        # Operator B: Cross-Team Region & Border Transfer
        if time.perf_counter() < lns_end:
            best_routes, best_rep, st_b = op_cross_team_transfer(
                post_buff, best_routes, max_iters=3, time_limit=min(4.0, max(0.5, lns_end - time.perf_counter()))
            )
            telem["op_b_transfer"] = {**st_b, "total_otm": best_rep.state.total_otm, "score": round(_eval_routes_score(fm, best_rep), 2)}

        # Operator C: OR-Tools CP-SAT Local Tour + SciPy HiGHS MILP Polish (up to 2 rounds!)
        if enable_cpsat and time.perf_counter() < lns_end:
            rem_c = max(1.0, lns_end - time.perf_counter() - 1.5)
            best_routes, best_rep, st_c = op_cpsat_milp_local_tour(
                post_buff,
                best_routes,
                window_size=90,
                max_windows=8,
                time_limit=min(11.0, rem_c),
            )
            telem["op_c_cpsat_milp"] = {**st_c, "total_otm": best_rep.state.total_otm, "score": round(_eval_routes_score(fm, best_rep), 2)}

        # Second pass of Operator A + B after CP-SAT / MILP mutations
        if time.perf_counter() < lns_end:
            best_routes, best_rep, st_a2 = op_corridor_reroute(
                post_buff, best_routes, max_iters=3, time_limit=min(2.5, max(0.3, lns_end - time.perf_counter()))
            )
            best_routes, best_rep, st_b2 = op_cross_team_transfer(
                post_buff, best_routes, max_iters=2, time_limit=min(2.0, max(0.3, lns_end - time.perf_counter()))
            )
            telem["op_ab_polish"] = {**st_a2, **st_b2, "total_otm": best_rep.state.total_otm}

        # Unused-scroll OTM killer before tail packing
        if best_rep.state.scrolls > 0 and best_rep.otm_events:
            sc_legs: set[tuple[int, int]] = set()
            for t, r_idx, src, dst, otm_f in sorted(best_rep.otm_events, key=lambda x: -x[4]):
                if len(sc_legs) >= best_rep.state.scrolls:
                    break
                if fm.comp_of[src] == fm.comp_of[dst] and otm_f >= 16:
                    sc_legs.add((t, r_idx))
            if sc_legs:
                rep_sc = replay_team_routes(post_buff, best_routes, scroll_legs=sc_legs)
                if _eval_routes_score(fm, rep_sc) > _eval_routes_score(fm, best_rep) + 0.05:
                    best_rep = rep_sc
                    telem["scroll_otm_kill"] = len(sc_legs)

        # Operator D: Exact End-of-Season Tail Packing to 0-6 food!
        if enable_tail_packing:
            tail_t = max(2.5, time_budget_sec - (time.perf_counter() - t0))
            final_state, st_d = op_exact_tail_packing(
                post_buff,
                best_routes,
                tail_food_windows=(1500, 2300),
                beam_width=40,
                time_limit=min(6.0, tail_t),
            )
            telem["op_d_tail_packing"] = st_d
        else:
            final_state = best_rep.state.clone()
            final_state.close_remaining_days()

        return final_state, telem

    def optimize_from_state(
        self,
        state: FastState,
        *,
        time_budget_sec: float = 25.0,
        enable_buff_planner: bool = True,
        enable_cpsat: bool = True,
        enable_tail_packing: bool = True,
        seed: int = 0,
        verbose: bool = False,
    ) -> OptimizeResult:
        """Optimize ANY valid v4 `FastState` prefix all the way to season close."""
        fm = self.fm
        t0 = time.perf_counter()
        telem: dict[str, Any] = {
            "start_day": state.day,
            "start_level": state.level,
            "start_pure_exp": state.pure_exp,
            "has_ortools": HAS_ORTOOLS,
        }

        cur = state.clone()

        # Phase 1: Complete Pre-Bagua opening if prefix is still pre-Bagua
        if not cur.has_bagua:
            cur = complete_prebagua_opening(cur, protect_towers=True)
            telem["post_bagua"] = {
                "day": cur.day,
                "bagua_day": cur.bagua_day,
                "otm": cur.total_otm,
                "food": cur.food,
                "level": cur.level,
            }

        # Phase 2: Timed Camp Rush + Exact Stacked Strategic Buff-Chain Planner
        #   Evaluate BOTH:
        #     (a) Camps first (protecting buff towers/bosses/trainings/L6) -> Stacked Buff Chain
        #     (b) For Lv1 below max daily food: also evaluate immediate Buff Chain -> Camps (faster Lv100/140/190!)
        rem_sup = [i for i, _ in fm.supply_tower_idxs if not cur.occupied[i]]
        rem_wm = [i for i, _ in fm.wm_tower_idxs if not cur.occupied[i]]
        rem_boss = [i for i in fm.boss_idxs if not cur.occupied[i]]
        rem_train = [i for i in fm.training_idxs if not cur.occupied[i]]
        res_l6 = _reserved_l6_drain_tiles(fm, cur, reserve_count=34)
        protected = set(rem_sup) | set(rem_wm) | set(rem_boss) | set(rem_train) | res_l6

        candidates_post_buff: list[tuple[str, FastState, dict[str, Any]]] = []

        # Path A: Secure Stage-1/2 camps first, then Stacked Buff Chain
        st_camps = collect_timed_camps(cur, protected=protected)
        if enable_buff_planner:
            st_a, meta_a = self.buff_planner.plan_and_execute(st_camps, pave_frontiers=True)
        else:
            st_a, meta_a = st_camps, {"skipped": True}
        # Pick up any remaining camps after buff chain
        st_a = collect_timed_camps(st_a, protected=set(), max_stage_day=fm.season_days)
        candidates_post_buff.append(("camps_then_stacked_buff", st_a, meta_a))

        # Path B (for Lv1 or when < max_daily_food_level): Stacked Buff Chain early to accelerate Lv100/140/190 rollover!
        if enable_buff_planner and cur.level < fm.max_daily_food_level and (rem_wm or rem_sup):
            st_b0, meta_b = self.buff_planner.plan_and_execute(cur, pave_frontiers=True)
            st_b = collect_timed_camps(st_b0, protected=set(), max_stage_day=fm.season_days)
            candidates_post_buff.append(("early_stacked_buff_then_camps", st_b, meta_b))

        # Pick best post-buff state by exact unbiased remaining-knapsack total EXP!
        def _pb_rank(item: tuple[str, FastState, dict[str, Any]]) -> float:
            st_x = item[1]
            return st_x.exact_remaining_knapsack_score() - 0.001 * float(st_x.total_otm)

        best_path_name, post_buff, buff_meta = max(candidates_post_buff, key=_pb_rank)
        telem["buff_strategy"] = best_path_name
        telem["buff_chain"] = buff_meta
        telem["post_buff"] = {
            "day": post_buff.day,
            "level": post_buff.level,
            "pure_exp": post_buff.pure_exp,
            "wm_bonus": post_buff.wm_bonus_total,
            "supply_saved": post_buff.supply_saved_total,
            "camp_food": post_buff.camp_food_total,
            "otm": post_buff.total_otm,
            "scrolls_left": post_buff.scrolls,
        }

        if verbose:
            print(
                f"[BuffChain:{best_path_name}] Day {post_buff.day} Lv{post_buff.level} | "
                f"WM=+{post_buff.wm_bonus_total} Sup={post_buff.supply_saved_total}f "
                f"Camp={post_buff.camp_food_total}f OTM={post_buff.total_otm}f Scrolls={post_buff.scrolls}",
                flush=True,
            )

        # Phase 3: Global 3-Team Low-OTM Sweep + Multi-Operator LNS + CP-SAT + Exact Tail Packing
        rem_t = max(4.0, time_budget_sec - (time.perf_counter() - t0))
        final_state, sweep_telem = self._run_sweep_and_lns_from_post_buff(
            post_buff,
            time_budget_sec=rem_t,
            enable_cpsat=enable_cpsat,
            enable_tail_packing=enable_tail_packing,
            seed=seed,
        )
        telem["sweep_lns"] = sweep_telem

        elapsed = time.perf_counter() - t0
        lines = final_state.to_route_lines()

        if verbose:
            print(
                f"[GlobalSweepLNS Done] PureEXP={final_state.pure_exp:,} FoodLeft={final_state.food} "
                f"OTM={final_state.total_otm}f WM=+{final_state.wm_bonus_total} "
                f"Sup={final_state.supply_saved_total}f Camp={final_state.camp_food_total}f "
                f"Rollover={final_state.rollover_food_total:,}f ({elapsed:.2f}s)",
                flush=True,
            )

        return OptimizeResult(
            state=final_state,
            lines=lines,
            pure_exp=final_state.pure_exp,
            food_left=final_state.food,
            total_otm_food=final_state.total_otm,
            war_merit_bonus=final_state.wm_bonus_total,
            supply_saved=final_state.supply_saved_total,
            camp_food=final_state.camp_food_total,
            rollover_food=final_state.rollover_food_total,
            bagua_day=final_state.bagua_day,
            elapsed_sec=round(elapsed, 3),
            telemetry=telem,
        )

    @classmethod
    def optimize_from_session(
        cls,
        sim: SimSession,
        *,
        time_budget_sec: float = 25.0,
        enable_buff_planner: bool = True,
        enable_cpsat: bool = True,
        enable_tail_packing: bool = True,
        seed: int = 0,
        verbose: bool = False,
    ) -> OptimizeResult:
        """Wave-2 primary integration hook: takes ANY live v4 `SimSession` prefix and optimizes to Day 97."""
        fm, st = FastState.from_sim_session(sim)
        engine = cls(fm)
        return engine.optimize_from_state(
            st,
            time_budget_sec=time_budget_sec,
            enable_buff_planner=enable_buff_planner,
            enable_cpsat=enable_cpsat,
            enable_tail_packing=enable_tail_packing,
            seed=seed,
            verbose=verbose,
        )

    @classmethod
    def optimize_full_season(
        cls,
        season_id: int = 25,
        purchase_exp: int = 19000,
        *,
        start_grid_override: int | None = None,
        starting_food: int | None = None,
        playable_days: int | None = None,
        tower_buff_override: dict[int, str] | None = None,
        time_budget_sec: float = 30.0,
        enable_cpsat: bool = True,
        enable_tail_packing: bool = True,
        seed: int = 0,
        verbose: bool = True,
    ) -> OptimizeResult:
        """Zero-seed Day-1 to Season-Close full optimization for any season & purchase_exp."""
        mm = MapModel(
            season_id,
            purchase_exp,
            playable_days=playable_days,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
            tower_buff_override=tower_buff_override,
        )
        fm = FastMap.from_map_model(mm)
        st0 = FastState(fm)
        engine = cls(fm)
        return engine.optimize_from_state(
            st0,
            time_budget_sec=time_budget_sec,
            enable_buff_planner=True,
            enable_cpsat=enable_cpsat,
            enable_tail_packing=enable_tail_packing,
            seed=seed,
            verbose=verbose,
        )


def run_self_test(season_id: int = 25, time_budget_sec: float = 18.0) -> dict[str, Any]:
    """Unit self-test verifying 100% bit-for-bit parity against sealed RulesEngine on Lv1 & Lv190."""
    out: dict[str, Any] = {}
    for label, px in (("lv190", 19000), ("lv1", 0)):
        res = GlobalSweepLNS.optimize_full_season(
            season_id=season_id,
            purchase_exp=px,
            time_budget_sec=time_budget_sec,
            verbose=True,
        )
        parity = FastV4Sim.verify_parity_against_rules_engine(res.state.fm.mm, res.state)
        out[label] = {
            "pure_exp": res.pure_exp,
            "food_left": res.food_left,
            "total_otm_food": res.total_otm_food,
            "war_merit_bonus": res.war_merit_bonus,
            "supply_saved": res.supply_saved,
            "camp_food": res.camp_food,
            "rollover_food": res.rollover_food,
            "bagua_day": res.bagua_day,
            "elapsed_sec": res.elapsed_sec,
            "parity": parity,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Universal Map-Agnostic v4 Global Sweep + Stacked Buff-Chain + LNS/CP-SAT")
    parser.add_argument("--season", type=int, default=25, choices=[23, 24, 25, 26])
    parser.add_argument("--purchase-exp", type=int, default=19000)
    parser.add_argument("--start-grid", type=int, default=None)
    parser.add_argument("--starting-food", type=int, default=None)
    parser.add_argument("--playable-days", type=int, default=None)
    parser.add_argument("--time-budget", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="Output route .txt path")
    parser.add_argument("--self-test", action="store_true", help="Run Lv1 + Lv190 exact parity self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        rep = run_self_test(season_id=args.season, time_budget_sec=args.time_budget)
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
        return 0

    out_dir = args.out.parent if args.out is not None else (ROOT / "results" / "s25_mega_swarm")
    out_dir.mkdir(parents=True, exist_ok=True)
    with StrictZeroSeedGuard(out_dir):
        res = GlobalSweepLNS.optimize_full_season(
            season_id=args.season,
            purchase_exp=args.purchase_exp,
            start_grid_override=args.start_grid,
            starting_food=args.starting_food,
            playable_days=args.playable_days,
            time_budget_sec=args.time_budget,
            seed=args.seed,
            verbose=True,
        )
        FastV4Sim.verify_parity_against_rules_engine(res.state.fm.mm, res.state)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text("\n".join(res.lines) + "\n", encoding="utf-8")
            print(f"Saved route to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
