"""Map-Agnostic, Strictly Zero-Seed v4 Pareto Opening & Midgame Frontier Engine.

100% map-agnostic: zero hardcoded tile IDs or season-specific coordinate branches.
Every landmark, distance, portal topology, watchtower, camp deadline, level tier,
and unlock threshold is derived dynamically from `MapModel` (`make_solver_engine`).

Architecture:
  1. `FastMap` & `FastOpeningSim`: ultra-fast exact v4 micro-simulator (~3ms per
     25-day rollout, 3,000x faster than cloning full `RulesEngine` per step!) with
     exact parity on movement, fixed portals, Flying Raijin, Swift-at-0-AP, additive
     Bagua+Supply, War Merit, patrol (excluding 305), trial 6-cap, and weekly/team spawns.
  2. `verify_prefix_route` & `replay_to_sim_session`: independent strict v4 replay
     verifier on a fresh `make_season_engine` (`allow_gaps=False`) guaranteeing 100%
     bit-for-bit legality for every exported `OpeningCandidate`.
  3. `generate_lv190_openings(mm, ...)`: explores ALL Day-1 Swift + team-spawn-split
     topologies, portal-crossing assignments (return-portal, single-portal, dual-portal),
     pre-Bagua near-trunk camp injection, AP-banking Bagua rush, live-simulated 3-team
     Stage-1/Stage-2 Camp ILS (targeting 5-8 Stage-1 camps + all 15 by D24 = 4,000-4,150
     camp food, Bagua <= D13, PreOcc <= 140, OTM <= 450), AND secondary early 1-WM
     island boss harvest family.
  4. `generate_lv1_openings(mm, ...)`: explores joint Lv1 0-Buy progression + Bagua +
     Camps across single/dual-Swift Day-1/D2 bursts, exact atomic `CLAIM_WEEKLY` &
     T1@Lv20 / T2@Lv60 spawn-tile control, Boss-first EXP turbo, early `901` Training
     (+520 EXP, 0 AP!) rush vs pure deferred-buff vs early WM+Training combo, and
     post-Bagua high-EXP/food Lv190 sprint.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import heapq
import itertools
import json
from math import inf
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import Action, ActionKind, MovementFamily, POLICY_OPTIMISTIC_100
from rules_engine.season_adapter import (
    apply_buy_level,
    detect_route_weekly_plan,
    make_season_engine,
    parse_txt_route_actions,
)
from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard


@dataclass
class OpeningCandidate:
    """Strictly v4-verified opening/midgame prefix ready for Wave-2 continuation."""

    name: str
    family: str
    mode: str  # "lv190" or "lv1"
    cutoff_day: int
    sim: SimSession
    metrics: dict[str, Any]
    lines: list[str]


# =============================================================================
# 1. FAST MAP TABLES & EXACT v4 MICRO-SIMULATOR (~3ms PER 25-DAY ROLLOUT!)
# =============================================================================

class FastMap:
    """Precomputed flat lookup tables derived 100% dynamically from `MapModel`."""

    def __init__(self, mm: MapModel) -> None:
        self.mm = mm
        eng = mm.eng
        d = mm.d
        self.start_tile: int = mm.start_tile
        self.start_comp: int = mm.start_comp
        self.season_days: int = mm.season_days
        self.purchase_exp: int = mm.purchase_exp
        self.starting_food: int = mm.starting_food
        self.s1_end: int = mm.s1_end
        self.s2_end: int = mm.s2_end
        self.marginal_ev: float = mm.marginal_ev_cutoff

        self.adj: dict[int, tuple[int, ...]] = {
            u: tuple(mm.G.neighbors(u)) for u in mm.G.nodes
        }
        self.comp_of: dict[int, int] = dict(mm.mg.component_of)
        self.portals: dict[int, int] = dict(mm.portals)
        self.camp_set: frozenset[int] = frozenset(mm.camps)
        self.badge_set: frozenset[int] = frozenset(mm.badges)
        self.merchant_set: frozenset[int] = frozenset(mm.merchants)

        self.tile_type: dict[int, int] = {}
        self.tile_level: dict[int, int] = {}
        self.tile_ap: dict[int, int] = {}
        self.tile_base_ch: dict[int, int] = {}
        self.tile_exp: dict[int, int] = {}
        self.tile_badge: dict[int, int] = {}
        self.tile_buff: dict[int, int] = {}
        self.tile_scroll_boss: set[int] = set()
        self.tile_wt_grant: dict[int, tuple[str, int]] = {}
        self.post_cost: dict[int, int] = dict(mm.post_cost)
        self.pre_tax: dict[int, int] = dict(mm.pre_tax)
        self.supply_save: dict[int, int] = dict(mm.supply_save)
        self.wm_bonus: dict[int, int] = dict(mm.wm_bonus)

        for u in mm.G.nodes:
            t = d.tiles[u]
            self.tile_type[u] = t.type
            self.tile_level[u] = int(t.level or 0)
            self.tile_ap[u] = int(d.occupy_action_cost(t).get("value") or 0)
            self.tile_base_ch[u] = int(eng.base_challenge_cost(t).get("value") or 0)
            self.tile_exp[u] = int(mm.base_exp[u])
            self.tile_badge[u] = int(t.badge_id or 0)
            self.tile_buff[u] = int(t.buff_id or 0)
            if t.type == 202 and d.boss_by_tile.get(u, {}).get("grants_teleport_scroll"):
                self.tile_scroll_boss.add(u)
            if t.type == 304:
                sb = d.strategic_buff_for_tile(u)
                if sb is not None:
                    self.tile_wt_grant[u] = (str(sb["buff"]), int(sb["count"]))

        # Economy & rules constants
        self.mv_unocc_pre: int = int(eng._move_unoccupied)
        self.mv_unocc_post: int = int(eng._bagua_move_unocc)
        self.mv_occ_pre: int = int(eng._move_occupied)
        self.mv_occ_post: int = int(eng._bagua_move_occ)
        self.bagua_ch_disc: float = float(eng._bagua_challenge)
        self.supply_ch_disc: float = float(eng._supply_challenge)
        self.wm_pct: int = int(eng._war_merit_percent)
        self.merchant_price: int = int(mm.merchant_price)
        self.max_trial_buffs: int = int(d.buffs["max_buffs_per_team"])
        self.max_ap: int = int(d.season["max_action_storage"])
        self.daily_ap_rec: int = int(d.season["daily_action_recovery"])
        self.spawn_ap: int = int(d.teams["new_team_spawn_actions"])
        self.init_ap: int = int(d.levels["initial_state_day1"]["team1_start_actions"])
        self.init_scrolls: int = int(d.movement_rules["teleport_scroll"]["season_start_count"])
        self.max_scrolls: int = int(d.movement_rules["teleport_scroll"]["max_per_season"])
        self.exp_per_level: int = int(d.levels["exp_per_level"])
        self.max_level: int = int(
            d.season.get("raw_config_row", {}).get("advancedEndLevel")
            or d.levels.get("levels_beyond_config", {}).get("advanced_end_level")
            or 9999
        )
        self.tp_consumes_buff: bool = bool(eng.policy.fixed_teleport.strategic_buff_counts_consumed)

        # Badges
        t1 = d.medals["themes"]["1"]
        self.bagua_badge_ids: frozenset[int] = frozenset(t1["badge_ids"])
        self.bagua_need: int = int(t1["badge_count"])
        t3 = d.medals.get("themes", {}).get("3") or {}
        self.konoha_badge_ids: frozenset[int] = frozenset(t3.get("badge_ids", ()))
        self.konoha_need: int = int(t3.get("badge_count", 999)) if self.konoha_badge_ids else 999

        # Levels & team unlocks
        max_cfg_lv = len(d.levels["levels"])
        self.lv_daily_food: list[int] = [0] * (max_cfg_lv + 2)
        self.lv_patrol_cnt: list[int] = [0] * (max_cfg_lv + 2)
        for row in d.levels["levels"]:
            lv = int(row["level"])
            self.lv_daily_food[lv] = int(row["daily_food"])
            self.lv_patrol_cnt[lv] = int(row["patrol_grid_count"])
        self.max_cfg_lv = max_cfg_lv

        self.team_unlocks: list[tuple[int, int]] = sorted(
            (int(r["unlock_level"]), int(r["team_index"]))
            for r in d.teams["unlock_levels"]
        )
        self.patrol_pts: dict[int, int] = {
            int(k): int(v) for k, v in d.patrol["points_per_tile_level"].items()
        }
        self.camp_food_by_day: dict[int, int] = {
            day: int(eng.camp_food(day) or 0) for day in range(1, self.season_days + 2)
        }
        self.weekly_cycle_by_day: dict[int, int] = {
            day: int(eng.calendar.cycle_of(day)) for day in range(1, self.season_days + 2)
        }
        self.fresh_weekly_pool: tuple[int, ...] = tuple(eng.weekly_plan.fresh_pool())
        self.weekly_total: int = int(eng.weekly_plan.total)

        # Daily food tier jumps [(level, exp_req, daily_food), ...]
        self.food_tiers: list[tuple[int, int, int]] = _daily_food_tiers(mm)
        self.max_daily_food_level: int = self.food_tiers[-1][0]
        self.max_daily_food_exp: int = self.food_tiers[-1][1]

        # Precompute BFS distances from all key landmarks (cached inside mm)
        self.d_start: dict[int, int] = mm.bfs_dist(mm.start_tile, use_tp=False)
        self.d_start_tp: dict[int, int] = mm.bfs_dist(mm.start_tile, use_tp=True)

    def daily_food_for_lv(self, lv: int) -> int:
        return self.lv_daily_food[min(lv, self.max_cfg_lv)]

    def patrol_cnt_for_lv(self, lv: int) -> int:
        return self.lv_patrol_cnt[min(lv, self.max_cfg_lv)]

    def level_for_exp(self, exp: int) -> int:
        return min(exp // self.exp_per_level + 1, self.max_level)


class FastOpeningSim:
    """Blazingly fast exact v4 micro-simulator emitting canonical `.txt` lines."""

    __slots__ = (
        "fm", "day", "level", "exp", "purchased_exp", "food", "conquest_points",
        "scrolls", "daily_patrol_flags", "weekly_pool", "weekly_cycle",
        "occ", "badges", "has_bagua", "has_konoha", "act_tp",
        "teams", "current_team_id", "lines",
        "total_otm", "otm_pre", "otm_post", "pre_occ", "pre_tax",
        "camp_food", "s1_camps", "s2_camps", "wm_bonus", "supply_saved",
        "bagua_day", "rollover_food",
    )

    def __init__(self, fm: FastMap) -> None:
        self.fm = fm
        self.day = 1
        self.level = 1
        self.exp = 0
        self.purchased_exp = 0
        self.food = fm.starting_food
        self.conquest_points = 0
        self.scrolls = fm.init_scrolls
        self.daily_patrol_flags = 1
        self.weekly_pool: list[int] = list(fm.fresh_weekly_pool)
        self.weekly_cycle = fm.weekly_cycle_by_day[1]
        self.occ: set[int] = {fm.start_tile}
        self.badges: set[int] = set()
        self.has_bagua = False
        self.has_konoha = False
        self.act_tp: set[int] = set()
        # Each team: [tile_id, ap, unlocked, trial_cnt, list_of_[kind, rem]]
        self.teams: list[list[Any]] = [[fm.start_tile, fm.init_ap, True, 0, []]]
        self.current_team_id = 0
        self.lines: list[str] = ["Day1"]

        self.total_otm = 0
        self.otm_pre = 0
        self.otm_post = 0
        self.pre_occ = 0
        self.pre_tax = 0
        self.camp_food = 0
        self.s1_camps = 0
        self.s2_camps = 0
        self.wm_bonus = 0
        self.supply_saved = 0
        self.bagua_day: int | None = None
        self.rollover_food = 0

    def clone(self) -> "FastOpeningSim":
        c = FastOpeningSim.__new__(FastOpeningSim)
        c.fm = self.fm
        c.day = self.day
        c.level = self.level
        c.exp = self.exp
        c.purchased_exp = self.purchased_exp
        c.food = self.food
        c.conquest_points = self.conquest_points
        c.scrolls = self.scrolls
        c.daily_patrol_flags = self.daily_patrol_flags
        c.weekly_pool = list(self.weekly_pool)
        c.weekly_cycle = self.weekly_cycle
        c.occ = set(self.occ)
        c.badges = set(self.badges)
        c.has_bagua = self.has_bagua
        c.has_konoha = self.has_konoha
        c.act_tp = set(self.act_tp)
        c.teams = [
            [t[0], t[1], t[2], t[3], [[b[0], b[1]] for b in t[4]]]
            for t in self.teams
        ]
        c.current_team_id = self.current_team_id
        c.lines = list(self.lines)
        c.total_otm = self.total_otm
        c.otm_pre = self.otm_pre
        c.otm_post = self.otm_post
        c.pre_occ = self.pre_occ
        c.pre_tax = self.pre_tax
        c.camp_food = self.camp_food
        c.s1_camps = self.s1_camps
        c.s2_camps = self.s2_camps
        c.wm_bonus = self.wm_bonus
        c.supply_saved = self.supply_saved
        c.bagua_day = self.bagua_day
        c.rollover_food = self.rollover_food
        return c

    def unlocked_ids(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.teams) if t[2])

    def team_pos(self, tid: int) -> int:
        return self.teams[tid][0]

    def team_buff_rem(self, tid: int, kind: str) -> int:
        return sum(b[1] for b in self.teams[tid][4] if b[0] == kind and b[1] > 0)

    def team_ap_avail(self, tid: int) -> int:
        t = self.teams[tid]
        return t[1] + sum(b[1] for b in t[4] if b[0] == "迅疾" and b[1] > 0)

    def select_team(self, tid: int) -> None:
        if self.current_team_id != tid:
            self.current_team_id = tid
            self.lines.append(f"SELECT_TEAM T{tid}")

    def _relevel(self) -> None:
        fm = self.fm
        nl = fm.level_for_exp(self.exp)
        if nl == self.level:
            return
        self.level = nl
        for ulv, idx in fm.team_unlocks:
            if self.level < ulv:
                continue
            while len(self.teams) <= idx:
                self.teams.append([fm.start_tile, 0, False, 0, []])
            if not self.teams[idx][2]:
                anchor_tile = self.teams[self.current_team_id][0]
                self.teams[idx] = [anchor_tile, fm.spawn_ap, True, 0, []]

    def buy_level(self, tid: int, amount: int) -> None:
        self.current_team_id = tid
        self.exp += amount
        self.purchased_exp += amount
        self.lines.append(f"BUY_LEVEL T{tid} {amount}")
        self._relevel()

    def claim_weekly_item(self, amount: int) -> None:
        self.weekly_pool.remove(amount)
        self.exp += amount
        self.lines.append(f"CLAIM_WEEKLY {amount}")
        self._relevel()

    def claim_all_weekly(self) -> None:
        while self.weekly_pool:
            amt = max(self.weekly_pool)
            self.claim_weekly_item(amt)

    def patrol_reward_now(self) -> int:
        fm = self.fm
        if self.daily_patrol_flags <= 0 or len(self.occ) < 5:
            return 0
        tt = fm.tile_type
        tl = fm.tile_level
        pp = fm.patrol_pts
        lvs = [tl[u] for u in self.occ if tt[u] != 305 and tl[u] in pp]
        if not lvs:
            return 0
        lvs.sort(reverse=True)
        k = fm.patrol_cnt_for_lv(self.level)
        base = sum(pp[lv] for lv in lvs[:k])
        if self.has_konoha:
            return base + (base * 10) // 100
        return base

    def patrol_if_needed(self) -> bool:
        rew = self.patrol_reward_now()
        if rew <= 0:
            return False
        self.daily_patrol_flags -= 1
        self.conquest_points += rew
        self.lines.append("PATROL")
        return True

    def can_trade(self) -> bool:
        return self.conquest_points + self.patrol_reward_now() >= self.fm.merchant_price

    def _consume_buffs(self, tid: int, *, eligible_ids: set[int] | None = None) -> None:
        buffs = self.teams[tid][4]
        if not buffs:
            return
        used_kinds: set[str] = set()
        for b in buffs:
            if eligible_ids is not None and id(b) not in eligible_ids:
                continue
            if b[1] > 0 and b[0] not in used_kinds:
                used_kinds.add(b[0])
                b[1] -= 1
        self.teams[tid][4] = [b for b in buffs if b[1] > 0]

    def occ_move_cost(self, src: int, dst: int) -> tuple[int, str | None]:
        """Exact v4 MOVE cost from `src` to `dst` -> (food_cost, MovementFamily_name | None)."""
        if src == dst:
            return 0, None
        fm = self.fm
        occ = self.occ
        adj = fm.adj
        mv_occ = fm.mv_occ_post if self.has_bagua else fm.mv_occ_pre
        mv_un = fm.mv_unocc_post if self.has_bagua else fm.mv_unocc_pre
        dst_in_occ = dst in occ
        if dst_in_occ and fm.tile_type[dst] not in (305, 901):
            return 10**9, None
        if not dst_in_occ and src in occ and dst in adj[src]:
            return mv_un, "CONTINUOUS_EXPANSION"
        if dst_in_occ and dst in adj[src]:
            return mv_occ, "OWN_TERRITORY_MOVE"
        # BFS strictly through occupied tiles (src may be frontier)
        dist = {src: 0}
        q = deque([src])
        best_occ_steps = 10**9
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= best_occ_steps:
                continue
            for v in adj[u]:
                if v == dst:
                    if dst_in_occ:
                        if du + 1 < best_occ_steps:
                            best_occ_steps = du + 1
                    elif u in occ and du >= 1:
                        if du < best_occ_steps:
                            best_occ_steps = du
                    continue
                if v in occ and v not in dist:
                    dist[v] = du + 1
                    q.append(v)
        if best_occ_steps >= 10**8:
            return 10**9, None
        if dst_in_occ:
            return best_occ_steps * mv_occ, "OWN_TERRITORY_MOVE"
        return best_occ_steps * mv_occ + mv_un, "OWN_TERRITORY_MOVE"

    def occ_portal_plan(self, src: int, dst: int) -> tuple[int, list[tuple[str, int]] | None]:
        """Min-food move plan from `src` to `dst` using occupied tiles + occupied fixed portals."""
        if src == dst:
            return 0, []
        fm = self.fm
        occ = self.occ
        adj = fm.adj
        portals = fm.portals
        mv_occ = fm.mv_occ_post if self.has_bagua else fm.mv_occ_pre
        mv_un = fm.mv_unocc_post if self.has_bagua else fm.mv_unocc_pre
        if dst in adj[src] and (src in occ or dst in occ):
            c = mv_occ if dst in occ else mv_un
            return c, [("MOV" if dst in occ else "CAP", dst)]

        dist: dict[int, int] = {src: 0}
        par: dict[int, tuple[int, str] | None] = {src: None}
        pq: list[tuple[int, int]] = [(0, src)]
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
                ops.append(("MOV" if dst in occ else "CAP", dst))
                return cost, ops
            if cost > dist.get(u, 10**9):
                continue
            for v in adj[u]:
                if v == dst and (u in occ or dst in occ):
                    nc = cost + (mv_occ if dst in occ else mv_un)
                    if nc < dist.get(v, 10**9):
                        dist[v] = nc
                        par[v] = (u, "S")
                        heapq.heappush(pq, (nc, v))
                elif v in occ:
                    nc = cost + mv_occ
                    if nc < dist.get(v, 10**9):
                        dist[v] = nc
                        par[v] = (u, "S")
                        heapq.heappush(pq, (nc, v))
            if u in portals and u in occ:
                pb = portals[u]
                if pb in occ or pb == dst:
                    if cost < dist.get(pb, 10**9):
                        dist[pb] = cost
                        par[pb] = (u, "TP")
                        heapq.heappush(pq, (cost, pb))
        return 10**9, None

    def flying_targets(self, tid: int) -> set[int]:
        if self.scrolls <= 0:
            return set()
        src = self.teams[tid][0]
        occ = self.occ
        if src not in occ:
            return set()
        fm = self.fm
        adj = fm.adj
        tt = fm.tile_type
        seen = {src}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v in occ and v not in seen:
                    seen.add(v)
                    q.append(v)
        out: set[int] = set()
        for u in seen:
            for v in adj[u]:
                if v not in occ:
                    out.add(v)
            if tt[u] in (305, 901):
                out.add(u)
        out.discard(src)
        return out

    def move_only(self, tid: int, dst: int, *, fly: bool = False) -> bool:
        tm = self.teams[tid]
        src = tm[0]
        if src == dst:
            return not fly
        fm = self.fm
        if fly:
            if dst not in self.flying_targets(tid):
                return False
            self.current_team_id = tid
            self.scrolls -= 1
            tm[0] = dst
            self.lines.append(f"SCROLL_TELEPORT T{tid} {dst} FLYING_RAIJIN")
            return True
        cost, fam = self.occ_move_cost(src, dst)
        if fam is None or cost > self.food:
            return False
        self.current_team_id = tid
        self.food -= cost
        tm[0] = dst
        dst_in_occ = dst in self.occ
        base_mv = 0 if dst_in_occ else (fm.mv_unocc_post if self.has_bagua else fm.mv_unocc_pre)
        otm_this = cost - base_mv
        if otm_this > 0:
            self.total_otm += otm_this
            if self.has_bagua:
                self.otm_post += otm_this
            else:
                self.otm_pre += otm_this
        if not self.has_bagua and not dst_in_occ:
            self.pre_tax += fm.mv_unocc_pre - fm.mv_unocc_post
        self.lines.append(f"MOVE T{tid} {dst} {fam}")
        return True

    def fixed_teleport(self, tid: int, portal_a: int, *, wait: bool = False) -> bool:
        fm = self.fm
        if portal_a not in fm.portals:
            return False
        while not self.move_only(tid, portal_a):
            if not wait or self.day >= fm.season_days:
                return False
            cost, fam = self.occ_move_cost(self.teams[tid][0], portal_a)
            if fam is None:
                return False
            self.end_day()
        dst = fm.portals[portal_a]
        self.current_team_id = tid
        self.teams[tid][0] = dst
        self.occ.add(portal_a)
        self.occ.add(dst)
        self.act_tp.add(min(portal_a, dst))
        if fm.tp_consumes_buff:
            self._consume_buffs(tid)
        self.lines.append(f"TELEPORT T{tid} {dst}")
        return True

    def challenge_cost_of(self, tid: int, u: int) -> int:
        fm = self.fm
        base = fm.tile_base_ch[u]
        if base <= 0:
            return 0
        disc = (fm.bagua_ch_disc if self.has_bagua else 0.0) + (
            fm.supply_ch_disc if self.team_buff_rem(tid, "兵粮") > 0 else 0.0
        )
        return int(round(base * (1.0 + disc)))

    def can_afford_now(self, tid: int, u: int) -> bool:
        fm = self.fm
        if u in self.occ or tid >= len(self.teams) or not self.teams[tid][2]:
            return False
        tt = fm.tile_type[u]
        if tt == 203 and fm.tile_buff[u] and self.teams[tid][3] >= fm.max_trial_buffs:
            return False
        ap_need = fm.tile_ap[u]
        if ap_need > 0 and self.team_ap_avail(tid) <= 0:
            return False
        if tt == 302 and not self.can_trade():
            return False
        mv, fam = self.occ_move_cost(self.teams[tid][0], u)
        if fam is None and self.teams[tid][0] != u:
            return False
        ch = 0 if tt in (302, 305, 306, 901) else self.challenge_cost_of(tid, u)
        return (0 if self.teams[tid][0] == u else mv) + ch <= self.food

    def move_and_resolve(self, tid: int, u: int, *, wait: bool = False, fly: bool = False) -> bool:
        fm = self.fm
        if u in self.occ:
            return True
        if tid >= len(self.teams) or not self.teams[tid][2]:
            return False
        tt = fm.tile_type[u]
        if tt == 305:
            return self.fixed_teleport(tid, u, wait=wait)
        if tt == 203 and fm.tile_buff[u] and self.teams[tid][3] >= fm.max_trial_buffs:
            return False
        if fly:
            if not self.move_only(tid, u, fly=True):
                return False
        while not self.can_afford_now(tid, u):
            if not wait or self.day >= fm.season_days:
                return False
            _, fam = self.occ_move_cost(self.teams[tid][0], u)
            if fam is None and self.teams[tid][0] != u:
                return False
            if tt == 302 and not self.can_trade() and len(self.occ) < 5:
                return False
            self.end_day()

        if tt == 302 and self.conquest_points < fm.merchant_price:
            if not self.patrol_if_needed():
                return False
        if self.teams[tid][0] != u:
            if not self.move_only(tid, u):
                return False

        tm = self.teams[tid]
        self.current_team_id = tid
        had_wm = self.team_buff_rem(tid, "战勋") > 0
        had_sup = self.team_buff_rem(tid, "兵粮") > 0
        had_swift = self.team_buff_rem(tid, "迅疾") > 0

        if tt == 302:
            if not had_swift:
                tm[1] -= 1
            self.conquest_points -= fm.merchant_price
            self.occ.add(u)
            base_e = fm.tile_exp[u]
            wm_b = (base_e * fm.wm_pct) // 100 if had_wm else 0
            self.exp += base_e + wm_b
            self.wm_bonus += wm_b
            self._consume_buffs(tid)
            self.lines.append(f"TRADE T{tid} {u}")
            self._relevel()
            return True

        if tt == 901:
            self.occ.add(u)
            base_e = fm.tile_exp[u]
            wm_b = (base_e * fm.wm_pct) // 100 if had_wm else 0
            self.exp += base_e + wm_b
            self.wm_bonus += wm_b
            self._consume_buffs(tid)
            self.lines.append(f"TRAIN T{tid} {u}")
            self._relevel()
            return True

        # OCCUPY
        ch = self.challenge_cost_of(tid, u)
        ap_need = fm.tile_ap[u]
        if ap_need > 0 and not had_swift:
            tm[1] -= ap_need
        self.food -= ch
        if not self.has_bagua:
            self.pre_occ += 1
            bch = fm.tile_base_ch[u]
            if bch > 0:
                self.pre_tax += int(round(bch * (-fm.bagua_ch_disc)))
        if had_sup:
            self.supply_saved += fm.supply_save[u]
        self.occ.add(u)
        base_e = fm.tile_exp[u]
        wm_b = (base_e * fm.wm_pct) // 100 if had_wm else 0
        self.exp += base_e + wm_b
        self.wm_bonus += wm_b

        bid = fm.tile_badge[u]
        if bid:
            self.badges.add(bid)
            if not self.has_bagua and len(self.badges & fm.bagua_badge_ids) >= fm.bagua_need:
                self.has_bagua = True
                self.bagua_day = self.day
            if not self.has_konoha and len(self.badges & fm.konoha_badge_ids) >= fm.konoha_need:
                self.has_konoha = True

        if u in fm.tile_scroll_boss and self.scrolls < fm.max_scrolls:
            self.scrolls += 1
        if tt == 306:
            tm[1] = min(tm[1] + 1, fm.max_ap)
            cf = fm.camp_food_by_day[self.day]
            self.food += cf
            self.camp_food += cf
            if self.day <= fm.s1_end:
                self.s1_camps += 1
            elif self.day <= fm.s2_end:
                self.s2_camps += 1
        if tt == 203 and fm.tile_buff[u]:
            tm[3] += 1

        held_ids = {id(b) for b in tm[4]}
        if tt == 304:
            gr = fm.tile_wt_grant.get(u)
            if gr is not None:
                tm[4].append([gr[0], gr[1]])
        self._consume_buffs(tid, eligible_ids=held_ids)
        self.lines.append(f"OCCUPY T{tid} {u}")
        self._relevel()
        return True

    def execute_occ_portal_capture(self, tid: int, target: int, *, wait: bool = False) -> bool:
        if target in self.occ:
            return True
        _, ops = self.occ_portal_plan(self.teams[tid][0], target)
        if ops is None:
            return False
        child = self.clone()
        for kind, node in ops:
            if kind == "TP":
                if not child.fixed_teleport(tid, node, wait=wait):
                    return False
        if not child.move_and_resolve(tid, target, wait=wait):
            return False
        # Commit child into self
        for sl in FastOpeningSim.__slots__:
            setattr(self, sl, getattr(child, sl))
        return True

    def end_day(self) -> None:
        self.claim_all_weekly()
        if self.daily_patrol_flags > 0:
            self.patrol_if_needed()
        self.lines.append("END_DAY")
        self.day += 1
        fm = self.fm
        if self.day > fm.season_days:
            return
        nc = fm.weekly_cycle_by_day[self.day]
        if nc != self.weekly_cycle:
            self.weekly_cycle = nc
            self.weekly_pool = list(fm.fresh_weekly_pool)
        grant = fm.daily_food_for_lv(self.level)
        self.food += grant
        self.rollover_food += grant
        for tm in self.teams:
            if tm[2]:
                tm[1] = min(tm[1] + fm.daily_ap_rec, fm.max_ap)
        self.daily_patrol_flags = 1
        self.lines.append(f"Day{self.day}")


# =============================================================================
# 2. STRICT INDEPENDENT v4 REPLAY VERIFIER & SIMSESSION RECONSTRUCTOR
# =============================================================================

def _daily_food_tiers(mm: MapModel) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    prev = -1
    for row in mm.d.levels["levels"]:
        df = int(row["daily_food"])
        if df != prev:
            out.append((int(row["level"]), int(row["cumulative_exp_required"]), df))
            prev = df
    return out


def _team_unlock_exp(mm: MapModel) -> list[tuple[int, int, int]]:
    per = int(mm.d.levels["exp_per_level"])
    rows = sorted(mm.d.teams["unlock_levels"], key=lambda r: int(r["unlock_level"]))
    return [
        (int(r["team_index"]), int(r["unlock_level"]), (int(r["unlock_level"]) - 1) * per)
        for r in rows
    ]


def _project_rollover_food(
    mm: MapModel,
    *,
    day_now: int,
    exp_now: int,
    actual_rollover_so_far: int,
    weekly_pool_now: tuple[int, ...],
    food_now: int = 0,
    exp_per_food_post: float = 0.37,
) -> tuple[int, dict[int, int]]:
    eng = mm.eng
    tiers = _daily_food_tiers(mm)
    max_req = tiers[-1][1]
    total = actual_rollover_so_far
    est_exp = exp_now + sum(weekly_pool_now)
    est_food_bank = food_now
    projected_cross: dict[int, int] = {}

    for d in range(day_now, mm.season_days):
        if est_exp < max_req:
            spend = min(est_food_bank, 2400)
            est_food_bank -= spend
            est_exp += int(spend * exp_per_food_post)
            for lv, req, _ in tiers:
                if est_exp >= req and lv not in projected_cross:
                    projected_cross[lv] = d
        row = mm.d.level_row(eng.level_for_exp(est_exp))
        grant = int(row["daily_food"])
        total += grant
        est_food_bank += grant
        if eng.calendar.cycle_of(d + 1) != eng.calendar.cycle_of(d):
            est_exp += eng.weekly_plan.total
    return total, projected_cross


def verify_prefix_route(
    mm: MapModel,
    lines: list[str],
    *,
    expected_cutoff_day: int | None = None,
    expected_purchase_exp: int | None = None,
    build_sim: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], SimSession]:
    """Independently replay and strictly verify a prefix route on a fresh v4 RulesEngine.

    Checks `allow_gaps=False`, trial buff cap (6/team), exact day headers, zero legacy
    split walks, and optionally returns a live `SimSession` at the verified cutoff state.
    """
    weekly_plan = detect_route_weekly_plan(lines)
    eng = make_season_engine(
        mm.season_id,
        start_grid_override=mm.start_grid_override,
        tower_buff_override=mm.tower_buff_override,
        weekly_plan=weekly_plan,
    )
    eng.data.season["duration_days"] = mm.playable_days
    eng.season_days = mm.playable_days
    if mm.starting_food != eng.data.levels["initial_state_day1"]["starting_food"]["value"]:
        from copy import deepcopy
        eng.data.levels = deepcopy(eng.data.levels)
        eng.data.levels["initial_state_day1"]["starting_food"]["value"] = mm.starting_food

    data = eng.data
    s = eng.initial_state()

    day_positions: list[tuple[int, int, int]] = []
    action_idx = 0
    for line_no, raw in enumerate(lines, 1):
        stripped = raw.lstrip("\ufeff").strip()
        if not stripped:
            continue
        if stripped.startswith("Day"):
            day_positions.append((action_idx, line_no, int(stripped[3:].split()[0].rstrip(":"))))
        elif stripped.startswith("#"):
            if "[BUY_LEVEL" in stripped or "[Warrant Purchase]" in stripped:
                action_idx += 1
        else:
            action_idx += 1

    parsed = parse_txt_route_actions(lines)
    day_by_idx: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pos, line_no, day_num in day_positions:
        day_by_idx[pos].append((line_no, day_num))

    total_otm = 0
    otm_pre_bagua = 0
    otm_post_bagua = 0
    rollover_food = 0
    bagua_day: int | None = None
    konoha_day: int | None = None
    pre_bagua_occupies = 0
    pre_bagua_tax_paid = 0
    war_merit_bonus = 0
    supply_saved = 0
    camp_food = 0
    stage1_camps = 0
    stage2_camps = 0
    camp_days: list[tuple[int, int, int]] = []
    scrolls_used = 0
    tiers = _daily_food_tiers(mm)
    tier_days: dict[int, int] = {1: 1}
    team_unlock_days: dict[int, int] = {0: 1}
    unbuffed_supers: list[int] = []
    super_set = set(mm.trainings) | (set(mm.bosses) - set(mm.badge_bosses))

    def _rec(st) -> None:
        for lv, req, _ in tiers:
            if st.exp >= req and lv not in tier_days:
                tier_days[lv] = st.day
        for tid in st.unlocked_team_ids:
            if tid not in team_unlock_days:
                team_unlock_days[tid] = st.day

    _rec(s)

    for act_idx, act in enumerate(parsed):
        for line_no, day_num in day_by_idx.get(act_idx, ()):
            if s.day != day_num:
                raise AssertionError(f"Line {line_no}: expected Day {s.day}, got Day{day_num}")
        cmd = act["kind"]
        tid = act["team_id"]
        if cmd == "BUY_LEVEL":
            s = apply_buy_level(eng, s, tid, act["amount"])
            _rec(s)
        elif cmd == "SELECT_TEAM":
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
        elif cmd == "CLAIM_WEEKLY":
            s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
            _rec(s)
        elif cmd == "PATROL":
            s = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
        elif cmd == "END_DAY":
            fb = s.food
            r = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False)
            rollover_food += max(0, r.state.food - fb)
            s = r.state
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            target = act["target_tile_id"]
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            if cmd == "MOVE":
                fam = MovementFamily[act["family"]] if act["family"] else None
                had_bagua = eng.has_bagua(s)
                r = eng.apply(
                    s,
                    Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                base_mv = eng.move_food_cost(s, target)
                otm_this = r.food_spent if target in s.occupied_tiles else max(0, r.food_spent - base_mv)
                total_otm += otm_this
                if otm_this > 0:
                    if had_bagua:
                        otm_post_bagua += otm_this
                    else:
                        otm_pre_bagua += otm_this
                if not had_bagua and target not in s.occupied_tiles:
                    pre_bagua_tax_paid += eng._move_unoccupied - eng._bagua_move_unocc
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
                scrolls_used += 1
            elif cmd == "OCCUPY":
                had_bagua = eng.has_bagua(s)
                had_konoha = eng.has_konoha_badge_set(s)
                had_sup = bool(s.team(tid).buff("兵粮"))
                had_wm = bool(s.team(tid).buff("战勋"))
                r = eng.apply(
                    s,
                    Action(ActionKind.OCCUPY, team_id=tid, target_tile_id=target),
                    allow_gaps=False,
                )
                if not had_bagua:
                    pre_bagua_occupies += 1
                    base_ch = eng.base_challenge_cost(data.tiles[target]).get("value") or 0
                    if base_ch > 0:
                        pre_bagua_tax_paid += int(round(base_ch * (-eng._bagua_challenge)))
                if had_sup:
                    supply_saved += mm.supply_save[target]
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                if target in super_set and not had_wm:
                    unbuffed_supers.append(target)
                if data.tiles[target].type == 306:
                    cf = r.state.food - s.food + r.food_spent
                    camp_food += cf
                    camp_days.append((s.day, target, cf))
                    if s.day <= mm.s1_end:
                        stage1_camps += 1
                    elif s.day <= mm.s2_end:
                        stage2_camps += 1
                s = r.state
                _rec(s)
                if not had_bagua and eng.has_bagua(s):
                    bagua_day = s.day
                if not had_konoha and eng.has_konoha_badge_set(s):
                    konoha_day = s.day
            elif cmd == "TRADE":
                r = eng.apply(s, Action(ActionKind.TRADE, team_id=tid, target_tile_id=target), allow_gaps=False)
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                s = r.state
                _rec(s)
            elif cmd == "TRAIN":
                had_wm = bool(s.team(tid).buff("战勋"))
                r = eng.apply(s, Action(ActionKind.TRAIN, team_id=tid, target_tile_id=target), allow_gaps=False)
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                if target in super_set and not had_wm:
                    unbuffed_supers.append(target)
                s = r.state
                _rec(s)
        else:
            raise ValueError(f"Unknown command: {cmd}")

    for line_no, day_num in day_by_idx.get(len(parsed), ()):
        if s.day != day_num:
            raise AssertionError(f"Line {line_no}: expected Day {s.day}, got Day{day_num}")

    closed_days = s.day - 1
    if expected_cutoff_day is not None and closed_days != expected_cutoff_day:
        raise AssertionError(f"Expected closed_days={expected_cutoff_day}, got {closed_days}")
    if expected_purchase_exp is not None and s.purchased_exp != expected_purchase_exp:
        raise AssertionError(f"Expected purchased_exp={expected_purchase_exp}, got {s.purchased_exp}")

    rho = mm.marginal_ev_cutoff
    ev_loss = 0.0
    occ_l1 = 0
    occ_l2 = 0
    occ_merchants = 0
    for u in s.occupied_tiles:
        if u == mm.start_tile:
            continue
        t = data.tiles[u]
        if t.type == 305:
            ev_loss += mm.post_cost[u] * 0.5
        elif t.type == 302:
            occ_merchants += 1
        elif t.type not in (306, 202, 901):
            ev_loss += max(0.0, mm.post_cost[u] - mm.base_exp[u] / rho)
        if t.type == 201 and t.level == 1:
            occ_l1 += 1
        elif t.type == 201 and t.level == 2:
            occ_l2 += 1

    occ = s.occupied_tiles
    supply_wt_ids = [w for w, _ in mm.supply_towers]
    wm_wt_ids = [w for w, _ in mm.wm_towers]
    non_badge_bosses = [b for b in mm.bosses if b not in mm.badge_set]
    sup_res_set = set(mm.supply_reserved_tiles) - set(mm.badges) - set(mm.camps)
    preserved_supply_towers = sum(1 for w in supply_wt_ids if w not in occ)
    preserved_wm_towers = sum(1 for w in wm_wt_ids if w not in occ)
    preserved_non_badge_bosses = sum(1 for b in non_badge_bosses if b not in occ)
    preserved_trainings = sum(1 for t in mm.trainings if t not in occ)
    touched_supply_chain_tiles = len(sup_res_set & occ)
    held_wm_charges = sum(tm.buff_remaining("战勋") for tm in s.teams if tm.unlocked)
    held_supply_charges = sum(tm.buff_remaining("兵粮") for tm in s.teams if tm.unlocked)

    rollover_proj, proj_cross = _project_rollover_food(
        mm,
        day_now=s.day,
        exp_now=s.exp,
        actual_rollover_so_far=rollover_food,
        weekly_pool_now=s.weekly_pool,
        food_now=s.food,
    )
    all_tier_days = dict(proj_cross)
    all_tier_days.update(tier_days)

    forgone_wm_exp = sum(mm.wm_bonus[u] for u in unbuffed_supers)
    effective_wm_exp = war_merit_bonus + held_wm_charges * mm.max_normal_wm - forgone_wm_exp
    food_equiv = (
        rollover_proj
        + camp_food
        + supply_saved
        + effective_wm_exp / rho
        - pre_bagua_tax_paid
        - total_otm
        - ev_loss
        - 35.0 * touched_supply_chain_tiles
    )

    metrics = {
        "closed_days": closed_days,
        "purchase_exp": s.purchased_exp,
        "pure_exp": s.pure_exp,
        "exp": s.exp,
        "level": s.level,
        "food_left": s.food,
        "occupied_count": len(occ),
        "bagua_day": bagua_day,
        "konoha_day": konoha_day,
        "pre_bagua_occupies": pre_bagua_occupies,
        "pre_bagua_tax_paid": pre_bagua_tax_paid,
        "stage1_camps": stage1_camps,
        "stage2_camps": stage2_camps,
        "camps_captured": stage1_camps + stage2_camps,
        "camps_total": len(mm.camps),
        "camp_food": camp_food,
        "camp_days": camp_days,
        "otm_total": total_otm,
        "otm_pre_bagua": otm_pre_bagua,
        "otm_post_bagua": otm_post_bagua,
        "ev_loss": round(ev_loss, 2),
        "occ_l1": occ_l1,
        "occ_l2": occ_l2,
        "occ_merchants": occ_merchants,
        "war_merit_bonus": war_merit_bonus,
        "held_wm_charges": held_wm_charges,
        "supply_saved": supply_saved,
        "held_supply_charges": held_supply_charges,
        "scrolls_used": scrolls_used,
        "scrolls_left": s.teleport_scrolls,
        "rollover_food_actual": rollover_food,
        "rollover_food_projected": rollover_proj,
        "tier_days": {str(k): v for k, v in sorted(all_tier_days.items())},
        "team_unlock_days": {str(k): v for k, v in sorted(team_unlock_days.items())},
        "preserved_supply_towers": preserved_supply_towers,
        "total_supply_towers": len(supply_wt_ids),
        "preserved_wm_towers": preserved_wm_towers,
        "total_wm_towers": len(wm_wt_ids),
        "preserved_non_badge_bosses": preserved_non_badge_bosses,
        "total_non_badge_bosses": len(non_badge_bosses),
        "preserved_trainings": preserved_trainings,
        "total_trainings": len(mm.trainings),
        "touched_supply_chain_tiles": touched_supply_chain_tiles,
        "unbuffed_supers": unbuffed_supers,
        "forgone_wm_exp": forgone_wm_exp,
        "all_strategic_preserved": (
            preserved_supply_towers == len(supply_wt_ids)
            and preserved_wm_towers == len(wm_wt_ids)
            and preserved_non_badge_bosses == len(non_badge_bosses)
            and preserved_trainings == len(mm.trainings)
        ),
        "team_positions": {str(tm.team_id): tm.tile_id for tm in s.teams if tm.unlocked},
        "team_actions": {str(tm.team_id): tm.action_times for tm in s.teams if tm.unlocked},
        "food_equiv_score": round(food_equiv, 2),
        "raw_lv1_score": round(rollover_proj + camp_food - pre_bagua_tax_paid - total_otm, 2),
        "v4_verified": True,
    }
    if not build_sim:
        return metrics

    sim_out = SimSession(mm, weekly_plan=weekly_plan)
    sim_out.eng = eng
    sim_out.d = eng.data
    sim_out.s = s
    sim_out.lines = list(lines)
    sim_out.purchased = s.purchased_exp
    sim_out.total_otm = total_otm
    sim_out.wm_gained = war_merit_bonus
    sim_out.camp_food_gained = camp_food
    sim_out.supply_saved = supply_saved
    sim_out.rollover_food = rollover_food
    sim_out.bagua_day = bagua_day
    return metrics, sim_out


def _fast_score_estimate(fm: FastMap, sim: FastOpeningSim, *, is_lv1: bool) -> float:
    """Instant approximate food-equivalent score on `FastOpeningSim` for ranking/ILS."""
    mm = fm.mm
    rho = fm.marginal_ev
    ev_loss = 0.0
    tt = fm.tile_type
    pc = fm.post_cost
    te = fm.tile_exp
    st = fm.start_tile
    for u in sim.occ:
        if u == st:
            continue
        t = tt[u]
        if t == 305:
            ev_loss += pc[u] * 0.5
        elif t not in (306, 302, 202, 901):
            ev_loss += max(0.0, pc[u] - te[u] / rho)
    roll_p = 0
    if is_lv1:
        roll_p, _ = _project_rollover_food(
            mm,
            day_now=sim.day,
            exp_now=sim.exp,
            actual_rollover_so_far=sim.rollover_food,
            weekly_pool_now=tuple(sim.weekly_pool),
            food_now=sim.food,
        )
    held_wm = sum(sim.team_buff_rem(t, "战勋") for t in sim.unlocked_ids())
    wm_val = (sim.wm_bonus + held_wm * mm.max_normal_wm) / rho
    return roll_p + sim.camp_food + sim.supply_saved + wm_val - sim.pre_tax - sim.total_otm - ev_loss


# =============================================================================
# 3. FAST PORTAL-CONTRACTED DREYFUS-WAGNER STEINER ENGINE
# =============================================================================

_FAST_STEINER_CACHE: dict[tuple, dict[str, Any] | None] = {}


def solve_fast_steiner(
    mm: MapModel,
    reg_terminals: list[int],
    leaf_terminals: list[int],
    *,
    avoid: set[int] | frozenset[int],
    weight_tag: str,
    node_weight_fn: Callable[[int], float],
    allow_portals: bool = True,
    corridor_slack: int = 3,
) -> dict[str, Any] | None:
    """Fast integer-indexed Portal-Contracted Dreyfus-Wagner Steiner Tree."""
    cache_key = (
        mm.fingerprint,
        tuple(sorted(reg_terminals)),
        tuple(sorted(leaf_terminals)),
        frozenset(avoid),
        weight_tag,
        bool(allow_portals),
        int(corridor_slack),
    )
    if cache_key in _FAST_STEINER_CACHE:
        res = _FAST_STEINER_CACHE[cache_key]
        if res is None:
            return None
        return {
            "tree_nodes": set(res["tree_nodes"]),
            "portal_edges": set(res["portal_edges"]),
            "leaf_anchors": dict(res["leaf_anchors"]),
            "obj": res["obj"],
        }

    reg_set = set(reg_terminals) | {mm.start_tile}
    leaf_set = set(leaf_terminals)
    hard_avoid = (set(avoid) | leaf_set) - reg_set

    all_special = reg_set | leaf_set
    portal_rep: dict[int, int] = {}
    rep_pair: dict[int, tuple[int, int]] = {}
    if allow_portals:
        for pa, pb in mm.portal_pairs:
            if pa not in all_special and pb not in all_special and pa not in hard_avoid and pb not in hard_avoid:
                r = min(pa, pb)
                portal_rep[pa] = r
                portal_rep[pb] = r
                rep_pair[r] = (pa, pb)

    def cid(u: int) -> int:
        return portal_rep.get(u, u)

    all_t = sorted(reg_set | leaf_set)
    d_tp = {t: mm.bfs_dist(t, use_tp=allow_portals) for t in all_t}
    keep: set[int] = set(reg_set)
    for lt in leaf_set:
        for nb in mm.G.neighbors(lt):
            if nb not in hard_avoid:
                keep.add(nb)

    for u in mm.G.nodes:
        if u in hard_avoid:
            continue
        ok = False
        for i in range(len(all_t)):
            ti = all_t[i]
            d1 = d_tp[ti].get(u, 9999)
            if d1 > 90:
                continue
            for j in range(i + 1, len(all_t)):
                tj = all_t[j]
                dt = d_tp[ti].get(tj, 9999)
                if d1 + d_tp[tj].get(u, 9999) <= dt + corridor_slack:
                    ok = True
                    break
            if ok:
                break
        if ok:
            keep.add(u)
            if u in portal_rep:
                pa, pb = rep_pair[portal_rep[u]]
                keep.add(pa)
                keep.add(pb)

    c_nodes = sorted({cid(u) for u in keep})
    c_idx = {u: i for i, u in enumerate(c_nodes)}
    n_real = len(c_nodes)
    adj_sets: list[set[int]] = [set() for _ in range(n_real)]
    w_arr = [0.0] * n_real
    for cn, i in c_idx.items():
        if cn in rep_pair:
            pa, pb = rep_pair[cn]
            w_arr[i] = min(node_weight_fn(pa), node_weight_fn(pb))
            members = (pa, pb)
        else:
            w_arr[i] = node_weight_fn(cn)
            members = (cn,)
        for m in members:
            for nb in mm.G.neighbors(m):
                if nb in keep:
                    j = c_idx[cid(nb)]
                    if j != i:
                        adj_sets[i].add(j)

    adj_real = [tuple(s) for s in adj_sets]
    root_i = c_idx[cid(mm.start_tile)]

    term_items: list[tuple[str, int, tuple[int, ...]]] = []
    for r in sorted(reg_set - {mm.start_tile}):
        term_items.append(("REG", r, (c_idx[cid(r)],)))
    for lt in sorted(leaf_set):
        nbs = tuple(sorted({c_idx[cid(nb)] for nb in mm.G.neighbors(lt) if nb in keep and nb not in hard_avoid}))
        if not nbs:
            _FAST_STEINER_CACHE[cache_key] = None
            return None
        term_items.append(("LEAF", lt, nbs))

    K = len(term_items)
    if K == 0:
        res = {"tree_nodes": {mm.start_tile}, "portal_edges": set(), "leaf_anchors": {}, "obj": 0.0}
        _FAST_STEINER_CACHE[cache_key] = res
        return res
    if K > 11:
        _FAST_STEINER_CACHE[cache_key] = None
        return None

    full_mask = (1 << K) - 1
    INF = 1e15
    dp = [[INF] * n_real for _ in range(1 << K)]
    trace: list[list[tuple[int, int, int] | None]] = [[None] * n_real for _ in range(1 << K)]

    for bit, (kind, tid, idxs) in enumerate(term_items):
        m = 1 << bit
        for idx in idxs:
            dp[m][idx] = w_arr[idx]
            trace[m][idx] = (0, idx, tid if kind == "LEAF" else 0)

    for mask in range(1, full_mask + 1):
        row = dp[mask]
        tr = trace[mask]
        sub = (mask - 1) & mask
        while sub > 0:
            other = mask ^ sub
            if sub >= other:
                r1 = dp[sub]
                r2 = dp[other]
                for v in range(n_real):
                    val = r1[v] + r2[v] - w_arr[v]
                    if val < row[v]:
                        row[v] = val
                        tr[v] = (2, sub, other)
            sub = (sub - 1) & mask

        pq = [(row[v], v) for v in range(n_real) if row[v] < INF * 0.5]
        heapq.heapify(pq)
        while pq:
            d, u = heapq.heappop(pq)
            if d > row[u] + 1e-9:
                continue
            for v in adj_real[u]:
                nd = d + w_arr[v]
                if nd + 1e-9 < row[v]:
                    row[v] = nd
                    tr[v] = (1, u, 0)
                    heapq.heappush(pq, (nd, v))

    if dp[full_mask][root_i] >= INF * 0.5:
        _FAST_STEINER_CACHE[cache_key] = None
        return None

    chosen_c: set[int] = set()
    leaf_anchors_c: dict[int, int] = {}
    stack = [(full_mask, root_i)]
    seen_st: set[tuple[int, int]] = set()
    while stack:
        m, v = stack.pop()
        if (m, v) in seen_st:
            continue
        seen_st.add((m, v))
        chosen_c.add(v)
        info = trace[m][v]
        if info is None:
            continue
        if info[0] == 0:
            if info[2] != 0:
                leaf_anchors_c[info[2]] = v
        elif info[0] == 1:
            stack.append((m, info[1]))
        else:
            stack.append((info[1], v))
            stack.append((info[2], v))

    tree_nodes: set[int] = set()
    for vi in chosen_c:
        cn = c_nodes[vi]
        if cn in rep_pair:
            pa, pb = rep_pair[cn]
            tree_nodes.add(pa)
            tree_nodes.add(pb)
        else:
            tree_nodes.add(cn)

    portal_edges: set[tuple[int, int]] = set()
    q = deque([mm.start_tile])
    vis = {mm.start_tile}
    while q:
        u = q.popleft()
        for nb in mm.G.neighbors(u):
            if nb in tree_nodes and nb not in vis:
                vis.add(nb)
                q.append(nb)
        if allow_portals and u in mm.portals:
            pb = mm.portals[u]
            if pb in tree_nodes and pb not in vis:
                vis.add(pb)
                portal_edges.add((u, pb))
                q.append(pb)

    leaf_anchors: dict[int, int] = {}
    for lt in leaf_set:
        vi = leaf_anchors_c.get(lt)
        if vi is not None:
            cn = c_nodes[vi]
            if cn in rep_pair:
                pa, pb = rep_pair[cn]
                leaf_anchors[lt] = pa if pa in mm.G[lt] else pb
            else:
                leaf_anchors[lt] = cn
        else:
            nbs = [nb for nb in mm.G.neighbors(lt) if nb in tree_nodes]
            if nbs:
                leaf_anchors[lt] = nbs[0]

    res = {
        "tree_nodes": tree_nodes,
        "portal_edges": portal_edges,
        "leaf_anchors": leaf_anchors,
        "obj": dp[full_mask][root_i],
    }
    _FAST_STEINER_CACHE[cache_key] = {
        "tree_nodes": set(tree_nodes),
        "portal_edges": set(portal_edges),
        "leaf_anchors": dict(leaf_anchors),
        "obj": dp[full_mask][root_i],
    }
    return res


def _build_node_weights(mm: MapModel, *, mode: str, sup_res: set[int]) -> Callable[[int], float]:
    lam = mm.marginal_ev_cutoff
    if mode == "min_occupy":
        def wfn(u: int) -> float:
            if u == mm.start_tile:
                return 0.0
            t = mm.d.tiles[u]
            if t.type == 305:
                return 0.15
            if t.type == 302:
                return 0.20
            if t.type == 306:
                return 0.35
            return 1.0 + (0.35 if u in sup_res else 0.0)
        return wfn
    if mode == "camp_pull":
        def wfn(u: int) -> float:
            if u == mm.start_tile:
                return 0.0
            t = mm.d.tiles[u]
            base = float(mm.pre_tax[u])
            if t.type == 306:
                return 0.15
            if t.type in (302, 305):
                return base * 0.8
            evl = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
            return base + 0.6 * evl + (22.0 if u in sup_res else 0.0)
        return wfn
    def wfn(u: int) -> float:
        if u == mm.start_tile:
            return 0.0
        t = mm.d.tiles[u]
        base = float(mm.pre_tax[u])
        if t.type == 306:
            return max(0.5, base - 20.0)
        if t.type in (302, 305):
            return base
        evl = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
        return base + evl + (26.0 if u in sup_res else 0.0)
    return wfn


# =============================================================================
# 4. FAST LIVE DIJKSTRA & PATH EXECUTION ON FastOpeningSim
# =============================================================================

def _fast_dijkstra_goals(
    fm: FastMap,
    occ: set[int],
    src: int,
    goals: set[int],
    *,
    avoid: set[int],
    fresh_weight: Callable[[int], float],
    occ_step_cost: float,
    allow_portals: bool = True,
) -> tuple[float, list[tuple[int, int, bool]]]:
    if src in goals:
        return 0.0, []
    dist: dict[int, float] = {src: 0.0}
    par: dict[int, tuple[int, bool] | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]
    adj = fm.adj
    portals = fm.portals

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-9:
            continue
        if u in goals:
            steps: list[tuple[int, int, bool]] = []
            cur = u
            while par[cur] is not None:
                p, is_tp = par[cur]  # type: ignore[misc]
                steps.append((p, cur, is_tp))
                cur = p
            steps.reverse()
            return d, steps
        for v in adj[u]:
            if v not in goals and v in avoid and v not in occ:
                continue
            w = occ_step_cost if v in occ else fresh_weight(v)
            nd = d + w
            if nd + 1e-9 < dist.get(v, inf):
                dist[v] = nd
                par[v] = (u, False)
                heapq.heappush(pq, (nd, v))
        if allow_portals and u in portals:
            pb = portals[u]
            if pb in occ or pb in goals or pb not in avoid:
                nd = d + 0.05
                if nd + 1e-9 < dist.get(pb, inf):
                    dist[pb] = nd
                    par[pb] = (u, True)
                    heapq.heappush(pq, (nd, pb))
    return inf, []


def _fast_pairwise(
    fm: FastMap,
    occ: set[int],
    points: list[int],
    *,
    avoid: set[int],
    fresh_weight: Callable[[int], float],
    occ_step_cost: float,
    allow_portals: bool = True,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
    cost_m: dict[tuple[int, int], float] = {}
    ap_m: dict[tuple[int, int], int] = {}
    pts_set = set(points)
    adj = fm.adj
    portals = fm.portals
    tt = fm.tile_type

    for s in points:
        dist: dict[int, float] = {s: 0.0}
        aps: dict[int, int] = {s: 0}
        pq: list[tuple[float, int, int]] = [(0.0, 0, s)]
        while pq:
            d, ap, u = heapq.heappop(pq)
            if d > dist[u] + 1e-9:
                continue
            for v in adj[u]:
                if v not in pts_set and v in avoid and v not in occ:
                    continue
                if v in occ:
                    w = occ_step_cost
                    nap = ap
                else:
                    w = fresh_weight(v)
                    t = tt[v]
                    if t == 306:
                        nap = max(0, ap - 1)
                    elif t in (305, 901):
                        nap = ap
                    else:
                        nap = ap + 1
                nd = d + w
                if nd + 1e-9 < dist.get(v, inf):
                    dist[v] = nd
                    aps[v] = nap
                    heapq.heappush(pq, (nd, nap, v))
            if allow_portals and u in portals:
                pb = portals[u]
                if pb in occ or pb in pts_set or pb not in avoid:
                    nd = d + 0.05
                    if nd + 1e-9 < dist.get(pb, inf):
                        dist[pb] = nd
                        aps[pb] = ap
                        heapq.heappush(pq, (nd, ap, pb))
        for t in points:
            cost_m[(s, t)] = dist.get(t, inf)
            ap_m[(s, t)] = aps.get(t, 10**6)
    return cost_m, ap_m


def _fast_step_along(
    sim: FastOpeningSim,
    tid: int,
    steps: list[tuple[int, int, bool]],
    *,
    allow_mid_camp: bool = True,
    camp_deadline: int | None = None,
) -> tuple[bool, bool]:
    """Execute next atomic progress step along `steps` on `FastOpeningSim`."""
    fm = sim.fm
    occ = sim.occ
    cur_pos = sim.team_pos(tid)
    if not steps:
        return False, True

    idx = 0
    for i, (a, _, _) in enumerate(steps):
        if a == cur_pos:
            idx = i
            break

    if allow_mid_camp and (camp_deadline is None or sim.day <= camp_deadline):
        next_u = steps[idx][1] if idx < len(steps) else None
        for nb in fm.adj[cur_pos]:
            if nb in fm.camp_set and nb not in occ and nb != next_u:
                if sim.can_afford_now(tid, nb) and sim.move_and_resolve(tid, nb):
                    return True, False

    while idx < len(steps):
        a, b, is_tp = steps[idx]
        if is_tp:
            if sim.fixed_teleport(tid, a):
                return True, (idx + 1 >= len(steps))
            return False, False
        if b in occ:
            idx += 1
            continue
        if idx + 1 < len(steps) and steps[idx + 1][2] and steps[idx + 1][0] == b:
            if sim.fixed_teleport(tid, b):
                return True, (idx + 2 >= len(steps))
            return False, False
        if not sim.can_afford_now(tid, b):
            return False, False
        if sim.move_and_resolve(tid, b):
            return True, (idx + 1 >= len(steps))
        return False, False

    return False, True


# =============================================================================
# 5. LV190 DAY-1 MULTI-TOPOLOGY + PRE-BAGUA VRP + LIVE-SIMULATED CAMP ILS
# =============================================================================

def _walk_corridor_fast_d1(
    sim: FastOpeningSim,
    tid: int,
    corridor: list[int],
    portal_edges: set[tuple[int, int]],
    *,
    max_steps: int | None = None,
) -> int:
    fm = sim.fm
    taken = 0
    idx = 0
    cur_pos = sim.team_pos(tid)
    for i, u in enumerate(corridor):
        if u == cur_pos:
            idx = (i + 1) if (cur_pos in sim.occ) else i
            break
    while idx < len(corridor):
        if max_steps is not None and taken >= max_steps:
            break
        u = corridor[idx]
        prev = sim.team_pos(tid)
        if (prev, u) in portal_edges or fm.portals.get(prev) == u:
            if not sim.fixed_teleport(tid, prev):
                break
            idx += 1
            continue
        if u in sim.occ:
            if not sim.move_only(tid, u):
                break
            idx += 1
            continue
        if fm.tile_type[u] == 305:
            if idx + 1 < len(corridor) and fm.portals.get(u) == corridor[idx + 1]:
                if not sim.fixed_teleport(tid, u):
                    break
                idx += 2
                continue
            break
        ap_need = fm.tile_ap[u]
        if ap_need > 0 and sim.team_ap_avail(tid) <= 0:
            break
        if fm.tile_type[u] == 302 and not sim.can_trade():
            break
        if not sim.move_and_resolve(tid, u):
            break
        taken += 1
        idx += 1
    return idx


def _frontier_step_and_buy_fast(
    sim: FastOpeningSim,
    anchor_tid: int,
    next_tile: int | None,
    buy_amt: int,
) -> None:
    if buy_amt <= 0:
        return
    fm = sim.fm
    if next_tile is not None and next_tile not in sim.occ:
        cur = sim.team_pos(anchor_tid)
        if (
            next_tile in fm.adj[cur]
            and fm.tile_type[next_tile] != 305
            and (fm.tile_type[next_tile] != 302 or sim.can_trade())
            and sim.food >= (fm.mv_unocc_post if sim.has_bagua else fm.mv_unocc_pre)
        ):
            cur_t = len(sim.unlocked_ids())
            after_lv = fm.level_for_exp(sim.exp + buy_amt)
            after_t = sum(1 for ulv, _ in fm.team_unlocks if after_lv >= ulv)
            if after_t > cur_t:
                sim.move_only(anchor_tid, next_tile)
    sim.buy_level(anchor_tid, buy_amt)


def _buy_to_threshold_amt(fm: FastMap, sim: FastOpeningSim, threshold: int) -> int:
    gap = max(0, threshold - sim.exp)
    unit = fm.exp_per_level
    return min(fm.purchase_exp - sim.purchased_exp, ((gap + unit - 1) // unit) * unit)


def _generate_lv190_day1_fast(
    fm: FastMap,
    st: dict[str, Any],
    avoid: set[int],
) -> list[tuple[str, FastOpeningSim]]:
    """Generate ALL map-agnostic Day-1 Swift + team-spawn-split states for Lv190."""
    mm = fm.mm
    tree_nodes: set[int] = st["tree_nodes"]
    portal_edges: set[tuple[int, int]] = st["portal_edges"]
    unlocks = _team_unlock_exp(mm)
    t1_req = unlocks[1][2] if len(unlocks) > 1 else 1900

    near_swifts = sorted(
        [(fm.d_start.get(w, 999), w, cnt) for w, cnt in mm.swift_towers
         if fm.comp_of[w] == fm.start_comp and fm.d_start.get(w, 999) <= 10]
    )
    tree_portals_start = [a for a, _ in portal_edges if fm.comp_of[a] == fm.start_comp]
    all_portals_start = sorted(
        [a if fm.comp_of[a] == fm.start_comp else b for a, b in mm.inter_portals],
        key=lambda u: fm.d_start.get(u, 999),
    )
    primary_targets: list[int] = []
    for p in tree_portals_start + all_portals_start[:2]:
        if p not in primary_targets:
            primary_targets.append(p)
    if not primary_targets:
        start_b = [b for b in mm.badges if fm.comp_of[b] == fm.start_comp]
        if start_b:
            primary_targets.append(start_b[0])

    def _corridor_via(sw_tile: int | None, target: int, *, avoid_extra: set[int] | None = None) -> list[int]:
        av = avoid if not avoid_extra else (avoid | avoid_extra)
        def wfn(v: int) -> float:
            if v == fm.start_tile:
                return 0.0
            base = float(fm.pre_tax[v])
            return base * 0.65 if v in tree_nodes else base + 4.0

        def _sp(a: int, b: int) -> list[int]:
            if a == b:
                return [a]
            _, steps = _fast_dijkstra_goals(
                fm, {a}, a, {b}, avoid=av, fresh_weight=wfn,
                occ_step_cost=10.0, allow_portals=True,
            )
            return [a] + [v for _, v, _ in steps]

        if sw_tile is None:
            return _sp(fm.start_tile, target)
        p1 = _sp(fm.start_tile, sw_tile)
        p2 = _sp(sw_tile, target)
        return p1 + p2[1:]

    def _walk_d1_smart(sim: FastOpeningSim, tid: int, corr: list[int], tgt_end: int, *, max_steps: int | None = None) -> tuple[int, list[int]]:
        """Walk Day-1 corridor, routing around any un-tradeable 302 merchant instead of stalling!"""
        idx = _walk_corridor_fast_d1(sim, tid, corr, portal_edges, max_steps=max_steps)
        if max_steps is None and sim.team_ap_avail(tid) > 0 and idx < len(corr):
            blk = corr[idx]
            if fm.tile_type[blk] == 302 and not sim.can_trade():
                # Route around blocked merchant `blk` to `tgt_end`!
                cur = sim.team_pos(tid)
                _, steps = _fast_dijkstra_goals(
                    fm, sim.occ, cur, {tgt_end},
                    avoid=avoid | {u for u in fm.merchant_set if u not in sim.occ},
                    fresh_weight=lambda v: float(fm.pre_tax[v]) * (0.65 if v in tree_nodes else 1.0),
                    occ_step_cost=10.0, allow_portals=True,
                )
                if steps:
                    new_corr = [cur] + [v for _, v, _ in steps]
                    new_idx = _walk_corridor_fast_d1(sim, tid, new_corr, portal_edges)
                    return new_idx, new_corr
        return idx, corr

    plans: list[tuple[str, FastOpeningSim]] = []
    seen_sigs: set[tuple] = set()

    def _reg(tag: str, sim: FastOpeningSim) -> None:
        rem = fm.purchase_exp - sim.purchased_exp
        if rem > 0:
            sim.buy_level(sim.current_team_id, rem)
        if len(sim.unlocked_ids()) < 3:
            return
        sim.end_day()
        sig = (
            len(sim.occ),
            tuple((i, sim.teams[i][0], sim.teams[i][1]) for i in sim.unlocked_ids()),
        )
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            plans.append((tag, sim))

    # Strategy A: Single-Swift Triple Relay + Fork Splits (for EACH nearby Swift tower)
    for si, (_, sw, _) in enumerate(near_swifts):
        d_sw = mm.bfs_dist(sw, use_tp=False)
        tgt = min(primary_targets, key=lambda u: d_sw.get(u, 999))
        corr = _corridor_via(sw, tgt)
        # Extend past portal into remote comp
        if tgt in fm.portals:
            pb = fm.portals[tgt]
            dpb = mm.bfs_dist(pb, use_tp=False)
            rem_goals = [u for u in (mm.badges + mm.camps) if fm.comp_of[u] == fm.comp_of[pb]]
            if rem_goals:
                rg = min(rem_goals, key=lambda u: dpb.get(u, 999))
                _, st_rem = _fast_dijkstra_goals(
                    fm, {pb}, pb, {rg}, avoid=avoid,
                    fresh_weight=lambda v: float(fm.pre_tax[v]) * (0.65 if v in tree_nodes else 1.0),
                    occ_step_cost=10.0, allow_portals=False,
                )
                corr = corr + [pb] + [v for _, v, _ in st_rem]

        # A1: Full triple relay along corridor (reaches step 23-24 on Day 1!)
        # Also test skipping early merchants (< 10 tiles) so Day-1 patrol earns 2,600+ CP (trading 2 merchants!)
        end_node = corr[-1]
        for merch_tag, skip_m in [("", False), ("_nom", True)]:
            c_use = _corridor_via(sw, tgt, avoid_extra={u for u in fm.merchant_set if fm.d_start.get(u, 999) <= 10}) if skip_m else list(corr)
            if skip_m and tgt in fm.portals and len(corr) > len(c_use):
                c_use = c_use + corr[corr.index(tgt) + 1 :] if tgt in corr else c_use
            sim = FastOpeningSim(fm)
            idx, c_use = _walk_d1_smart(sim, 0, c_use, c_use[-1])
            n1 = _buy_to_threshold_amt(fm, sim, t1_req)
            _frontier_step_and_buy_fast(sim, 0, c_use[idx] if idx < len(c_use) else None, n1)
            idx, c_use = _walk_d1_smart(sim, 1, c_use, c_use[-1])
            rem = fm.purchase_exp - sim.purchased_exp
            _frontier_step_and_buy_fast(sim, 1, c_use[idx] if idx < len(c_use) else None, rem)
            _walk_d1_smart(sim, 2, c_use, c_use[-1])
            _reg(f"triple_sw{si}{merch_tag}", sim)

        # A2: Spawn T1 at start (or Swift tower), T2 at T0's frontier
        for s_tag, t1_st in [("start", 0), ("sw", fm.d_start[sw])]:
            sim2 = FastOpeningSim(fm)
            c_use = list(corr)
            if t1_st > 0:
                _walk_d1_smart(sim2, 0, c_use, c_use[-1], max_steps=t1_st)
            n1 = _buy_to_threshold_amt(fm, sim2, t1_req)
            sim2.buy_level(0, n1)
            idx0, c_use = _walk_d1_smart(sim2, 0, c_use, c_use[-1])
            rem = fm.purchase_exp - sim2.purchased_exp
            _frontier_step_and_buy_fast(sim2, 0, c_use[idx0] if idx0 < len(c_use) else None, rem)
            _walk_d1_smart(sim2, 2, c_use, c_use[-1])
            if s_tag == "start" and len(primary_targets) >= 2:
                other_tgt = max(primary_targets[:2], key=lambda u: d_sw.get(u, 0))
                other_sw = next((w for _, w, _ in near_swifts if w != sw), None)
                c1 = _corridor_via(other_sw, other_tgt)
                _walk_d1_smart(sim2, 1, c1, c1[-1])
            _reg(f"split_{s_tag}_sw{si}", sim2)

    # Strategy B: Dual-Swift Bilateral Pincer (captures BOTH Swift towers on Day 1!)
    if len(near_swifts) >= 2:
        sw0, sw1 = near_swifts[0][1], near_swifts[1][1]
        d_sw0 = mm.bfs_dist(sw0, use_tp=False)
        d_sw1 = mm.bfs_dist(sw1, use_tp=False)
        tgt0 = min(primary_targets, key=lambda u: d_sw0.get(u, 999))
        tgt1 = min([u for u in primary_targets if u != tgt0] or primary_targets, key=lambda u: d_sw1.get(u, 999))
        corr0 = _corridor_via(sw0, tgt0)
        corr1 = _corridor_via(sw1, tgt1)
        lca_st = 0
        while lca_st + 1 < min(len(corr0), len(corr1)) and corr0[lca_st + 1] == corr1[lca_st + 1]:
            lca_st += 1

        for anchor_t2 in (0, 1):
            sim = FastOpeningSim(fm)
            c0, c1 = list(corr0), list(corr1)
            if lca_st > 0:
                _walk_d1_smart(sim, 0, c0, c0[-1], max_steps=lca_st)
            n1 = _buy_to_threshold_amt(fm, sim, t1_req)
            sim.buy_level(0, n1)
            idx0, c0 = _walk_d1_smart(sim, 0, c0, c0[-1])
            idx1, c1 = _walk_d1_smart(sim, 1, c1, c1[-1])
            rem = fm.purchase_exp - sim.purchased_exp
            if anchor_t2 == 0:
                _frontier_step_and_buy_fast(sim, 0, c0[idx0] if idx0 < len(c0) else None, rem)
                _walk_d1_smart(sim, 2, c0, c0[-1])
            else:
                _frontier_step_and_buy_fast(sim, 1, c1[idx1] if idx1 < len(c1) else None, rem)
                _walk_d1_smart(sim, 2, c1, c1[-1])
            _reg(f"dual_sw_t2on{anchor_t2}", sim)

        # Also test Dual-Swift where T2 spawns at Swift tower 0 or 1 (after T0/T1 hits Swift, step 6!)
        for anchor_t2 in (0, 1):
            sim = FastOpeningSim(fm)
            c0, c1 = list(corr0), list(corr1)
            if lca_st > 0:
                _walk_d1_smart(sim, 0, c0, c0[-1], max_steps=lca_st)
            n1 = _buy_to_threshold_amt(fm, sim, t1_req)
            sim.buy_level(0, n1)
            if anchor_t2 == 0:
                _walk_d1_smart(sim, 0, c0, c0[-1], max_steps=fm.d_start[sw0] - lca_st)
                sim.buy_level(0, fm.purchase_exp - sim.purchased_exp)
                _walk_d1_smart(sim, 0, c0, c0[-1])
                _walk_d1_smart(sim, 1, c1, c1[-1])
            else:
                _walk_d1_smart(sim, 0, c0, c0[-1])
                _walk_d1_smart(sim, 1, c1, c1[-1], max_steps=fm.d_start[sw1] - lca_st)
                sim.buy_level(1, fm.purchase_exp - sim.purchased_exp)
                _walk_d1_smart(sim, 1, c1, c1[-1])
            _reg(f"dual_sw_t2at_sw{anchor_t2}", sim)

    return plans


def _optimize_vrp_fast(
    fm: FastMap,
    sim: FastOpeningSim,
    team_ids: tuple[int, ...],
    waypoints: list[int],
    *,
    avoid: set[int],
    fresh_weight: Callable[[int], float],
    occ_step_cost: float,
    day_weight: float,
    camp_lookahead_w: float = 0.0,
    pinned_tails: dict[int, int] | None = None,
    tree_nodes: set[int] | None = None,
    force_all_active: bool = True,
) -> dict[int, list[int]]:
    occ = sim.occ
    pinned_tails = pinned_tails or {}
    pinned_set = set(pinned_tails.values())
    free_wps = [w for w in waypoints if w not in occ and w not in pinned_set]
    t_starts = {tid: sim.team_pos(tid) for tid in team_ids}
    pts = sorted(set(t_starts.values()) | set(free_wps) | pinned_set)

    # On a Steiner tree, nodes in `tree_nodes` are ALREADY paid once by the tree —
    # pricing them at OTM cost (~10f) during VRP partitioning prevents starving T1/T2
    # behind a shared trunk!
    if tree_nodes:
        def vrp_fw(v: int) -> float:
            return occ_step_cost if v in tree_nodes else fresh_weight(v)
    else:
        vrp_fw = fresh_weight

    cost_m, ap_m = _fast_pairwise(
        fm, occ, pts, avoid=avoid, fresh_weight=vrp_fw,
        occ_step_cost=occ_step_cost, allow_portals=True,
    )

    unclaimed_camps = [c for c in fm.mm.camps if c not in occ]
    camp_dist: dict[int, int] = {}
    if camp_lookahead_w > 0 and unclaimed_camps:
        for u in pts:
            du = fm.mm.bfs_dist(u, use_tp=True)
            camp_dist[u] = min((du.get(c, 50) for c in unclaimed_camps), default=0)

    K = len(team_ids)
    routes: list[list[int]] = [
        ([pinned_tails[tid]] if tid in pinned_tails else []) for tid in team_ids
    ]
    tail_locked = [tid in pinned_tails for tid in team_ids]

    def eval_r(rs: list[list[int]]) -> float:
        tot = 0.0
        max_ap = 0
        look = 0.0
        empty_pen = 0.0
        for i, r in enumerate(rs):
            if not r:
                if force_all_active:
                    empty_pen += 500.0
                continue
            tid = team_ids[i]
            cur = t_starts[tid]
            ap = -sim.team_ap_avail(tid)
            for u in r:
                tot += cost_m[(cur, u)]
                ap += ap_m[(cur, u)]
                cur = u
            ap = max(0, ap)
            if ap > max_ap:
                max_ap = ap
            if camp_lookahead_w > 0 and r:
                look += camp_dist.get(r[-1], 0)
        est_days = (max_ap + 5) // 6
        return tot + day_weight * est_days + 4.0 * max_ap + camp_lookahead_w * look + empty_pen

    # Exact eval_r-driven greedy insertion (respects makespan & active teams from step 1!)
    rem = list(free_wps)
    # Sort farthest from start first so teams spread out to distinct wings cleanly
    rem.sort(key=lambda w: -fm.d_start_tp.get(w, 0))
    while rem:
        best_pick = None
        for w in rem:
            cands = []
            for i in range(K):
                r = routes[i]
                lim = len(r) - (1 if tail_locked[i] else 0)
                for pos in range(lim + 1):
                    cand = [list(x) for x in routes]
                    cand[i].insert(pos, w)
                    sc = eval_r(cand)
                    cands.append((sc, i, pos))
            cands.sort()
            regret = (cands[1][0] - cands[0][0]) if len(cands) > 1 else 0.0
            key = (regret, -cands[0][0], -w)
            if best_pick is None or key > best_pick[0]:
                best_pick = (key, w, cands[0][1], cands[0][2])
        assert best_pick is not None
        _, w, bi, bpos = best_pick
        routes[bi].insert(bpos, w)
        rem.remove(w)

    cur_sc = eval_r(routes)
    for _ in range(30):
        improved = False
        for i in range(K):
            lim_i = len(routes[i]) - (1 if tail_locked[i] else 0)
            for idx in range(lim_i):
                w = routes[i][idx]
                src_r = routes[i][:idx] + routes[i][idx + 1 :]
                for j in range(K):
                    base_j = src_r if j == i else routes[j]
                    lim_j = len(base_j) - (1 if tail_locked[j] else 0)
                    for pos in range(lim_j + 1):
                        if j == i and pos == idx:
                            continue
                        cand = list(routes)
                        cand[i] = src_r
                        cand[j] = base_j[:pos] + [w] + base_j[pos:]
                        sc = eval_r(cand)
                        if sc + 1e-6 < cur_sc:
                            routes, cur_sc, improved = cand, sc, True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        for i in range(K):
            lim_i = len(routes[i]) - (1 if tail_locked[i] else 0)
            for j in range(i + 1, K):
                lim_j = len(routes[j]) - (1 if tail_locked[j] else 0)
                for a in range(lim_i):
                    for b in range(lim_j):
                        cand = list(routes)
                        ra, rb = list(routes[i]), list(routes[j])
                        ra[a], rb[b] = rb[b], ra[a]
                        cand[i], cand[j] = ra, rb
                        sc = eval_r(cand)
                        if sc + 1e-6 < cur_sc:
                            routes, cur_sc, improved = cand, sc, True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        for i in range(K):
            lim_i = len(routes[i]) - (1 if tail_locked[i] else 0)
            for a in range(lim_i):
                for b in range(a + 2, lim_i + 1):
                    cand = list(routes)
                    cand[i] = routes[i][:a] + routes[i][a:b][::-1] + routes[i][b:]
                    sc = eval_r(cand)
                    if sc + 1e-6 < cur_sc:
                        routes, cur_sc, improved = cand, sc, True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    return {team_ids[i]: routes[i] for i in range(K)}


def _exec_prebagua_fast(
    fm: FastMap,
    sim: FastOpeningSim,
    trails: dict[int, list[int]],
    *,
    tree_nodes: set[int],
    avoid: set[int],
    fresh_weight_base: Callable[[int], float],
    steiner_discount: float = 0.70,
    otm_weight: float = 1.10,
    max_day: int = 15,
    grab_adj_camps: bool = True,
    stop_when_goals_done: bool = False,
) -> bool:
    queues = {tid: deque(seq) for tid, seq in trails.items()}
    team_ids = tuple(sorted(trails.keys(), reverse=True))
    occ_cost = 10.0 * otm_weight

    def fw(v: int) -> float:
        return fresh_weight_base(v) * (steiner_discount if v in tree_nodes else 1.0)

    def all_done() -> bool:
        occ = sim.occ
        return all(all(u in occ for u in q) for q in queues.values())

    cached_paths: dict[int, tuple[int, list[tuple[int, int, bool]]]] = {}

    while sim.day <= max_day:
        if sim.has_bagua or (stop_when_goals_done and all_done()):
            break
        # Non-interleaved burst-per-team execution within each day:
        # Ordering furthest-ahead / bottleneck teams first and letting each team spend
        # its daily AP contiguously eliminates cross-team leapfrogging OTM!
        for _round in range(4):
            if sim.has_bagua or (stop_when_goals_done and all_done()):
                break
            occ = sim.occ
            for tid in team_ids:
                while queues[tid] and queues[tid][0] in occ:
                    queues[tid].popleft()
                    cached_paths.pop(tid, None)
            active = [tid for tid in team_ids if queues[tid] and sim.team_ap_avail(tid) > 0]
            if not active:
                break
            # Pioneer team with most remaining goals / furthest along goes FIRST and bursts its AP!
            active.sort(key=lambda t: (-len(queues[t]), -sim.team_ap_avail(t), -t))
            any_round_prog = False
            for tid in active:
                for _burst in range(25):
                    if sim.has_bagua or (stop_when_goals_done and all_done()):
                        break
                    while queues[tid] and queues[tid][0] in sim.occ:
                        queues[tid].popleft()
                        cached_paths.pop(tid, None)
                    if not queues[tid]:
                        break
                    goal = queues[tid][0]
                    cur = sim.team_pos(tid)
                    cp = cached_paths.get(tid)
                    if cp is not None and cp[0] == goal and cp[1] and any(a == cur for a, _, _ in cp[1]):
                        steps = cp[1]
                    else:
                        _, steps = _fast_dijkstra_goals(
                            fm, sim.occ, cur, {goal},
                            avoid=avoid, fresh_weight=fw, occ_step_cost=occ_cost, allow_portals=True,
                        )
                        cached_paths[tid] = (goal, steps)
                    if not steps:
                        break
                    ok, exhausted = _fast_step_along(
                        sim, tid, steps,
                        allow_mid_camp=grab_adj_camps,
                        camp_deadline=fm.s1_end,
                    )
                    if not ok and sim.food >= 200 and sim.team_ap_avail(tid) > 0:
                        _, steps = _fast_dijkstra_goals(
                            fm, sim.occ, sim.team_pos(tid), {goal},
                            avoid=avoid, fresh_weight=fw, occ_step_cost=occ_cost, allow_portals=True,
                        )
                        cached_paths[tid] = (goal, steps)
                        if steps:
                            ok, exhausted = _fast_step_along(
                                sim, tid, steps,
                                allow_mid_camp=grab_adj_camps,
                                camp_deadline=fm.s1_end,
                            )
                    if not ok:
                        break
                    any_round_prog = True
                    if exhausted or goal in sim.occ:
                        cached_paths.pop(tid, None)
                    if goal in sim.occ:
                        queues[tid].popleft()
            if not any_round_prog:
                break
        if sim.has_bagua or (stop_when_goals_done and all_done()):
            break
        if sim.day >= max_day:
            break
        sim.end_day()

    return sim.has_bagua or (stop_when_goals_done and all_done())


def _polish_prebagua_trails_live(
    fm: FastMap,
    d1_sim: FastOpeningSim,
    init_trails: dict[int, list[int]],
    *,
    tree_nodes: set[int],
    avoid: set[int],
    fresh_weight_base: Callable[[int], float],
    otm_weight: float = 1.25,
    max_day: int = 14,
    iters: int = 24,
) -> FastOpeningSim | None:
    """Live-simulated local search (relocate/swap/2-opt) directly on Pre-Bagua badge trails.

    Eliminates dead-end leaf backtracks (e.g. 150f out of a leaf boss) and cross-team
    corridor overlap by scoring every neighbor directly on `FastOpeningSim`!
    """
    tids = tuple(sorted(init_trails.keys()))
    K = len(tids)

    def _eval(tr_map: dict[int, list[int]]) -> tuple[float, FastOpeningSim | None]:
        s = d1_sim.clone()
        ok = _exec_prebagua_fast(
            fm, s, tr_map,
            tree_nodes=tree_nodes, avoid=avoid,
            fresh_weight_base=fresh_weight_base,
            otm_weight=otm_weight, max_day=max_day,
            grab_adj_camps=True, stop_when_goals_done=False,
        )
        if not ok or not s.has_bagua:
            return -1e12, None
        # Joint pre-Bagua food-equivalent quality: minimize tax + OTM + bagua_day + PreOcc excess, maximize S1 camps!
        b_day = s.bagua_day or s.day
        day_pen = 220.0 * max(0, b_day - 13) + 55.0 * b_day
        occ_pen = 60.0 * max(0, s.pre_occ - 139)
        otm_pen = 1.65 * float(s.total_otm) + 1.2 * max(0.0, float(s.total_otm) - 280.0)
        sc = float(s.camp_food) - float(s.pre_tax) - otm_pen - day_pen - occ_pen
        return sc, s

    best_tr = {t: list(init_trails[t]) for t in tids}
    best_sc, best_sim = _eval(best_tr)
    if iters <= 0:
        return best_sim

    rng = random.Random(42 + len(d1_sim.occ) * 13)
    for _ in range(iters):
        cand = {t: list(best_tr[t]) for t in tids}
        op = rng.randrange(3)
        if op == 0:
            # Relocate one badge between teams/positions
            ne = [t for t in tids if cand[t]]
            if not ne:
                continue
            src_t = rng.choice(ne)
            idx = rng.randrange(len(cand[src_t]))
            w = cand[src_t].pop(idx)
            dst_t = rng.choice(tids)
            pos = rng.randrange(len(cand[dst_t]) + 1)
            cand[dst_t].insert(pos, w)
        elif op == 1:
            # Swap two badges
            ne = [t for t in tids if cand[t]]
            if len(ne) < 2:
                continue
            t1, t2 = rng.sample(ne, 2)
            a = rng.randrange(len(cand[t1]))
            b = rng.randrange(len(cand[t2]))
            cand[t1][a], cand[t2][b] = cand[t2][b], cand[t1][a]
        else:
            # Reverse a team's trail or move a badge to the END (kills leaf backtracks!)
            ne = [t for t in tids if len(cand[t]) >= 2]
            if not ne:
                continue
            t1 = rng.choice(ne)
            if rng.randrange(2) == 0:
                cand[t1].reverse()
            else:
                idx = rng.randrange(len(cand[t1]) - 1)
                w = cand[t1].pop(idx)
                cand[t1].append(w)

        sc, s_out = _eval(cand)
        if s_out is not None and sc > best_sc + 1e-6:
            best_sc, best_sim, best_tr = sc, s_out, cand

    return best_sim


def _build_rooted_steiner(
    fm: FastMap,
    tree_nodes: set[int],
    portal_edges: set[tuple[int, int]],
    terminals: set[int],
) -> tuple[dict[int, int | None], dict[int, list[int]], set[tuple[int, int]]]:
    """Root `tree_nodes` at `fm.start_tile`, orienting edges and pruning non-terminal twigs."""
    tp_map: dict[int, list[int]] = defaultdict(list)
    for a, b in portal_edges:
        tp_map[a].append(b)
        tp_map[b].append(a)

    parent: dict[int, int | None] = {fm.start_tile: None}
    children: dict[int, list[int]] = defaultdict(list)
    oriented_tp: set[tuple[int, int]] = set()
    q = deque([fm.start_tile])
    while q:
        u = q.popleft()
        for nb in fm.adj[u]:
            if nb in tree_nodes and nb not in parent:
                parent[nb] = u
                children[u].append(nb)
                q.append(nb)
        for pb in tp_map.get(u, ()):
            if pb in tree_nodes and pb not in parent:
                parent[pb] = u
                children[u].append(pb)
                oriented_tp.add((u, pb))
                q.append(pb)

    # Prune non-terminal dead-end leaves
    changed = True
    keep = set(parent.keys())
    while changed:
        changed = False
        for u in list(keep):
            if u == fm.start_tile or u in terminals:
                continue
            chs = [c for c in children[u] if c in keep]
            if not chs:
                keep.remove(u)
                changed = True
    parent = {u: parent[u] for u in keep}
    children = {u: [c for c in children[u] if c in keep] for u in keep}
    oriented_tp = {(a, b) for a, b in oriented_tp if a in keep and b in keep}
    return parent, children, oriented_tp


def _partition_and_exec_steiner_tree_fast(
    fm: FastMap,
    d1_sim: FastOpeningSim,
    st: dict[str, Any],
    *,
    terminals: set[int],
    active_teams: tuple[int, ...],
    day_weight: float = 110.0,
    grab_adj_camps: bool = True,
    pinned_end_node: dict[int, int] | None = None,
    max_day: int = 14,
) -> FastOpeningSim | None:
    """Zero-leapfrog exclusive Steiner-tree partition & execution on `FastOpeningSim`.

    Every node in `tree_nodes \\ d1_sim.occ` is owned EXCLUSIVELY by ONE team.
    Highest-frontier team pioneers shared trunks ONCE (0 redundant parallel lanes!),
    each team traverses its exclusive subtree in min-OTM post-order DFS (short twigs
    first, deep spine last), and stops immediately upon finishing to bank AP for
    post-Bagua Stage-1 camps!
    """
    sim = d1_sim.clone()
    occ0 = sim.occ
    # Include occ0 in rooted tree so bypassed parallel Day-1 twigs are pruned cleanly!
    unocc_terms = terminals - occ0
    parent, children, portal_edges = _build_rooted_steiner(
        fm, st["tree_nodes"] | occ0, st["portal_edges"], unocc_terms,
    )
    tree_set = set(parent.keys())

    # Compute depth from occ0 inside the rooted tree
    depth_occ: dict[int, int] = {}
    def _calc_depth(u: int, d: int) -> None:
        nd = 0 if u in occ0 else d
        depth_occ[u] = nd
        for c in children.get(u, ()):
            step = 0 if (u, c) in portal_edges else (0 if c in occ0 else 1)
            _calc_depth(c, nd + step)
    _calc_depth(fm.start_tile, 0)

    # Extract unoccupied tree leaves (each leaf's ancestor chain back to occ0)
    leaves = [u for u in tree_set if u not in occ0 and not any(c not in occ0 for c in children.get(u, ()))]
    if not leaves:
        return sim if sim.has_bagua else None

    # Precompute ancestor sets (unoccupied nodes only) and entry OTM from each active team
    leaf_anc: list[set[int]] = []
    leaf_root: list[int] = []
    for lf in leaves:
        anc: set[int] = set()
        cur: int | None = lf
        last_unocc = lf
        while cur is not None and cur not in occ0:
            anc.add(cur)
            last_unocc = cur
            cur = parent.get(cur)
        leaf_anc.append(anc)
        leaf_root.append(parent.get(last_unocc) or fm.start_tile)

    K = len(active_teams)
    # Priority order: team furthest down the tree pioneers shared trunks first!
    # Compute tree-distance from start_tile for each team's position
    start_d_tree: dict[int, int] = {fm.start_tile: 0}
    q = deque([fm.start_tile])
    while q:
        u = q.popleft()
        for c in children.get(u, ()):
            start_d_tree[c] = start_d_tree[u] + (0 if (u, c) in portal_edges else 1)
            q.append(c)

    prio_teams = tuple(sorted(active_teams, key=lambda t: (-start_d_tree.get(sim.team_pos(t), -1), -t)))

    # Precompute entry cost from each team position to each leaf_root (via occ_portal_plan!)
    entry_c: dict[tuple[int, int], int] = {}
    for tid in prio_teams:
        pos = sim.team_pos(tid)
        for lr in set(leaf_root):
            c, ops = sim.occ_portal_plan(pos, lr)
            # If lr not yet in occ0 (should always be in occ0), fallback to BFS dist * 10
            if ops is None:
                c = fm.mm.bfs_dist(pos, use_tp=True).get(lr, 60) * 10
            entry_c[(tid, lr)] = c

    # Branch-and-bound / enumeration over leaf-to-team assignments (L <= 9, K <= 3 -> tiny & fast!)
    L = len(leaves)
    pinned_end_node = pinned_end_node or {}
    # If L > 8, cluster nearby leaves by lowest branching ancestor
    if L > 8:
        # Sort leaves by depth and keep exact search up to 8 via greedy fallback if > 8
        pass

    best_assign: tuple[int, ...] | None = None
    best_obj = 1e18

    def _eval_assign(assign: tuple[int, ...]) -> float:
        claimed: set[int] = set()
        raw_by_t: list[set[int]] = [set() for _ in range(K)]
        roots_by_t: list[list[int]] = [[] for _ in range(K)]
        for li, ti in enumerate(assign):
            raw_by_t[ti] |= leaf_anc[li]
            roots_by_t[ti].append(leaf_root[li])

        tot_otm = 0.0
        max_days = 0.0
        for ti in range(K):
            tid = prio_teams[ti]
            priv = raw_by_t[ti] - claimed
            claimed |= priv
            if not priv:
                continue
            # Entry OTM: minimum entry cost to any root of priv (if parent of root is in claimed, add path to that parent!)
            priv_roots = [u for u in priv if parent.get(u) not in priv]
            min_ent = min(
                (entry_c.get((tid, parent.get(r) or fm.start_tile),
                             fm.mm.bfs_dist(sim.team_pos(tid), use_tp=True).get(parent.get(r) or fm.start_tile, 40) * 10)
                 for r in priv_roots),
                default=0,
            )
            # Backtrack OTM inside priv: 2*(|priv| - deepest_branch) * 10 - portal edges
            # Deepest chain inside priv:
            max_chain = max((depth_occ[u] for u in priv), default=0) - min((depth_occ[u] for u in priv), default=0) + 1
            bt_steps = max(0, len(priv) - max_chain)
            tot_otm += min_ent + 20.0 * bt_steps
            # Estimate finish day for team tid: max(depth_occ of priv + overlap wait, len(priv) / 6)
            ap0 = sim.team_ap_avail(tid)
            # Pioneer team steps: len(priv); non-pioneer team must wait for parent_depth if starting deeper
            min_wait_d = min((depth_occ[parent[r]] for r in priv_roots if parent.get(r) in depth_occ), default=0)
            steps_req = len(priv) + (min_wait_d // 2 if ti > 0 else 0)
            est_d = max(0.0, (steps_req - ap0 + 5) / 6.0)
            if est_d > max_days:
                max_days = est_d
        return tot_otm + day_weight * max_days

    if K ** L <= 2500:
        for assign in itertools.product(range(K), repeat=L):
            # Respect pinned_end_node if any
            ok_pin = True
            for ti_pin, node_pin in pinned_end_node.items():
                if ti_pin in prio_teams:
                    ti_idx = prio_teams.index(ti_pin)
                    # node_pin must be in one of the leaves assigned to ti_idx
                    if not any(assign[li] == ti_idx and node_pin in leaf_anc[li] for li in range(L)):
                        ok_pin = False
                        break
            if not ok_pin:
                continue
            sc = _eval_assign(assign)
            if sc < best_obj:
                best_obj = sc
                best_assign = assign
    else:
        # Greedy + 1-opt over leaves
        assign_l = [0] * L
        for li in range(L):
            best_ti = min(range(K), key=lambda ti: entry_c.get((prio_teams[ti], leaf_root[li]), 999))
            assign_l[li] = best_ti
        best_assign = tuple(assign_l)
        best_obj = _eval_assign(best_assign)
        for _ in range(15):
            imp = False
            for li in range(L):
                for ti in range(K):
                    if ti == best_assign[li]:
                        continue
                    cand = list(best_assign)
                    cand[li] = ti
                    sc = _eval_assign(tuple(cand))
                    if sc + 1e-6 < best_obj:
                        best_obj = sc
                        best_assign = tuple(cand)
                        imp = True
            if not imp:
                break

    if best_assign is None:
        return None

    # Build EXCLUSIVE node sets & min-OTM post-order DFS per team!
    claimed_all: set[int] = set()
    team_seq: dict[int, list[int]] = {}
    for ti in range(K):
        tid = prio_teams[ti]
        raw = set()
        for li, a_ti in enumerate(best_assign):
            if a_ti == ti:
                raw |= leaf_anc[li]
        my_set = raw - claimed_all
        claimed_all |= my_set
        if not my_set:
            team_seq[tid] = []
            continue

        roots = [u for u in my_set if parent.get(u) not in my_set]
        pin_u = pinned_end_node.get(tid)
        end_node = pin_u if (pin_u is not None and pin_u in my_set) else max(
            my_set, key=lambda u: (depth_occ[u], -u)
        )
        end_anc: set[int] = set()
        cur: int | None = end_node
        while cur is not None and cur in my_set:
            end_anc.add(cur)
            cur = parent.get(cur)

        sub_max: dict[int, int] = {}
        def _sm(u: int) -> int:
            md = depth_occ[u]
            for c in children.get(u, ()):
                if c in my_set:
                    md = max(md, _sm(c))
            sub_max[u] = md
            return md
        for r in roots:
            _sm(r)

        roots.sort(key=lambda r: (1 if r in end_anc else 0, depth_occ[r], r))
        seq: list[int] = []
        def _dfs(u: int) -> None:
            seq.append(u)
            chs = [c for c in children.get(u, ()) if c in my_set]
            chs.sort(key=lambda c: (1 if c in end_anc else 0, sub_max[c], c))
            for c in chs:
                _dfs(c)
        for r in roots:
            _dfs(r)
        team_seq[tid] = seq

    # Execute exclusive sequences day-by-day on `FastOpeningSim`!
    q_pos = {tid: 0 for tid in prio_teams}

    def _done() -> bool:
        return all(u in sim.occ for u in terminals)

    while sim.day <= max_day and not sim.has_bagua and not _done():
        for _tick in range(160):
            if sim.has_bagua or _done():
                break
            prog = False
            for tid in prio_teams:
                if sim.has_bagua or _done():
                    break
                seq = team_seq[tid]
                occ = sim.occ
                while q_pos[tid] < len(seq) and seq[q_pos[tid]] in occ:
                    q_pos[tid] += 1
                if q_pos[tid] >= len(seq):
                    continue
                nxt = seq[q_pos[tid]]
                par_n = parent.get(nxt)

                # Portal hop: (par_n -> nxt) in portal_edges
                if par_n is not None and (par_n, nxt) in portal_edges:
                    if par_n in occ:
                        # Walk to par_n via occ_portal_plan and teleport!
                        if sim.team_pos(tid) != par_n:
                            _, ops = sim.occ_portal_plan(sim.team_pos(tid), par_n)
                            if ops is None:
                                continue
                            child = sim.clone()
                            ok_tp = True
                            for k_op, node_op in ops:
                                if k_op == "TP":
                                    if not child.fixed_teleport(tid, node_op):
                                        ok_tp = False
                                        break
                            if ok_tp and child.fixed_teleport(tid, par_n):
                                for sl in FastOpeningSim.__slots__:
                                    setattr(sim, sl, getattr(child, sl))
                                q_pos[tid] += 1
                                prog = True
                                continue
                        elif sim.fixed_teleport(tid, par_n):
                            q_pos[tid] += 1
                            prog = True
                            continue
                    continue

                # Opportunistic adjacent Stage-1 camp (0 AP, +1 AP, +300f)
                if grab_adj_camps and sim.day <= fm.s1_end:
                    cur_p = sim.team_pos(tid)
                    adj_c = [
                        v for v in fm.adj[cur_p]
                        if v in fm.camp_set and v not in occ and v != nxt and v not in tree_set
                    ]
                    if adj_c and sim.can_afford_now(tid, adj_c[0]) and sim.move_and_resolve(tid, adj_c[0]):
                        prog = True
                        continue

                if par_n is not None and par_n not in occ:
                    continue

                # If nxt is a portal entrance and the VERY NEXT node in seq is its partner, activate via fixed_teleport!
                if q_pos[tid] + 1 < len(seq) and (nxt, seq[q_pos[tid] + 1]) in portal_edges:
                    _, ops = sim.occ_portal_plan(sim.team_pos(tid), nxt)
                    if ops is not None:
                        child = sim.clone()
                        ok_tp = True
                        for k_op, node_op in ops:
                            if k_op == "TP":
                                if not child.fixed_teleport(tid, node_op):
                                    ok_tp = False
                                    break
                        if ok_tp and child.fixed_teleport(tid, nxt):
                            for sl in FastOpeningSim.__slots__:
                                setattr(sim, sl, getattr(child, sl))
                            q_pos[tid] += 2
                            prog = True
                            continue
                    continue

                if sim.execute_occ_portal_capture(tid, nxt, wait=False):
                    q_pos[tid] += 1
                    prog = True
                    # Immediately cross portal if next node is portal partner!
                    if q_pos[tid] < len(seq) and (nxt, seq[q_pos[tid]]) in portal_edges:
                        if sim.fixed_teleport(tid, nxt):
                            q_pos[tid] += 1
            if not prog:
                break
        if sim.has_bagua or _done():
            break
        if sim.day >= max_day:
            break
        sim.end_day()

    return sim if (sim.has_bagua or _done()) else None


def _post_bagua_fw_fast(
    fm: FastMap,
    *,
    sup_res: set[int],
    sup_pen: float = 240.0,
    prefer_high_exp: bool = False,
    fresh_base: float = 14.0,
) -> Callable[[int], float]:
    """Post-Bagua fresh tile weight with realistic cash-flow price (`fresh_base=14.0` > 8.0 OTM).

    Pricing fresh tiles above 8.0 OTM prevents Dijkstra from paving wasteful 30-tile fresh
    detours around already-occupied Bagua territory during the tight D12-D24 camp sprint,
    allowing all 15 camps to finish by D20-D23 with minimal OTM and zero food starvation!
    """
    lam = fm.marginal_ev
    tt = fm.tile_type
    pc = fm.post_cost
    te = fm.tile_exp

    def w(u: int) -> float:
        t = tt[u]
        if t == 306:
            return 1.0
        if t == 302:
            return 4.0 if prefer_high_exp else 6.0
        if t == 305:
            return 18.0
        evl = max(0.0, pc[u] - te[u] / lam)
        sp = sup_pen if u in sup_res else 0.0
        ec = -0.05 * te[u] if prefer_high_exp else 0.0
        return max(2.0, fresh_base + evl + sp + ec)

    return w


def _exec_camp_routes_fast(
    fm: FastMap,
    sim_in: FastOpeningSim,
    routes_dict: dict[int, list[int]],
    *,
    cutoff_day: int,
    avoid_cur: set[int],
    sup_res: set[int],
    fw: Callable[[int], float],
    occ_step: float,
    fill_to_lv190: bool = False,
) -> FastOpeningSim:
    """Execute given camp queues `(tid -> [camp, ...])` live on `FastOpeningSim` up to `cutoff_day`."""
    sim = sim_in.clone()
    camp_queues = {tid: deque(seq) for tid, seq in routes_dict.items()}
    tt = fm.tile_type
    cached_paths: dict[int, tuple[int, float, list[tuple[int, int, bool]]]] = {}

    while sim.day <= cutoff_day:
        for tid in sim.unlocked_ids():
            if tid not in camp_queues:
                camp_queues[tid] = deque()
        all_tids = sim.unlocked_ids()

        for _tick in range(140):
            occ = sim.occ
            for tid in all_tids:
                while camp_queues[tid] and camp_queues[tid][0] in occ:
                    camp_queues[tid].popleft()
                    cached_paths.pop(tid, None)

            # Work-stealing: if a team finishes its camps while another team still has >= 2 camps,
            # steal the camp closest to the idle team so ALL 15 camps finish before cutoff_day!
            for tid in all_tids:
                if not camp_queues[tid]:
                    donors = [t for t in all_tids if len(camp_queues[t]) >= 2]
                    if donors:
                        pos_t = sim.team_pos(tid)
                        dt = fm.mm.bfs_dist(pos_t, use_tp=True)
                        # Pick closest camp among donors' non-first entries (or any entry if >=2)
                        best_steal = None
                        for dn in donors:
                            for idx_c in range(1, len(camp_queues[dn])):
                                c_id = camp_queues[dn][idx_c]
                                sc_s = (dt.get(c_id, 999), -len(camp_queues[dn]), c_id)
                                if best_steal is None or sc_s < best_steal[0]:
                                    best_steal = (sc_s, dn, c_id)
                        if best_steal is not None:
                            _, dn, c_id = best_steal
                            camp_queues[dn].remove(c_id)
                            camp_queues[tid].append(c_id)
                            cached_paths.pop(tid, None)

            plans_now: list[tuple[tuple[int, float, float], int, int, list[tuple[int, int, bool]]]] = []
            for tid in all_tids:
                if not camp_queues[tid]:
                    continue
                goal = camp_queues[tid][0]
                cur = sim.team_pos(tid)
                cp = cached_paths.get(tid)
                if cp is not None and cp[0] == goal and cp[2] and any(a == cur for a, _, _ in cp[2]):
                    d_val, steps = cp[1], cp[2]
                else:
                    d_val, steps = _fast_dijkstra_goals(
                        fm, occ, cur, {goal},
                        avoid=avoid_cur, fresh_weight=fw, occ_step_cost=occ_step, allow_portals=True,
                    )
                    cached_paths[tid] = (goal, d_val, steps)
                if not steps:
                    continue
                # Trim already-passed prefix
                start_i = 0
                for si, (a, _, _) in enumerate(steps):
                    if a == cur:
                        start_i = si
                        break
                rem_steps = steps[start_i:]
                fresh_st = sum(1 for _, v, tp in rem_steps if not tp and v not in occ and tt[v] not in (305, 306))
                if sim.team_ap_avail(tid) <= 0 and fresh_st > 0:
                    continue
                if sim.day <= fm.s1_end:
                    s1_ap = sim.team_ap_avail(tid) + 6 * (fm.s1_end - sim.day)
                    can_s1 = 0 if fresh_st <= s1_ap else 1
                    prio = (can_s1, float(fresh_st), d_val)
                else:
                    prio = (0, d_val, float(fresh_st))
                plans_now.append((prio, tid, goal, rem_steps))

            if not plans_now:
                break
            plans_now.sort(key=lambda x: x[0])
            progressed = False
            for _, tid, goal, steps in plans_now:
                ok, exhausted = _fast_step_along(
                    sim, tid, steps,
                    allow_mid_camp=True,
                    camp_deadline=fm.s2_end,
                )
                if not ok:
                    # Only recompute path if the team actually has enough food/AP for a typical move
                    # (avoid redundant full-map Dijkstras at end-of-day food starvation!)
                    if sim.food >= 200 and sim.team_ap_avail(tid) > 0:
                        d_val, new_st = _fast_dijkstra_goals(
                            fm, sim.occ, sim.team_pos(tid), {goal},
                            avoid=avoid_cur, fresh_weight=fw, occ_step_cost=occ_step, allow_portals=True,
                        )
                        cached_paths[tid] = (goal, d_val, new_st)
                        if new_st:
                            ok, exhausted = _fast_step_along(
                                sim, tid, new_st,
                                allow_mid_camp=True,
                                camp_deadline=fm.s2_end,
                            )
                if ok:
                    progressed = True
                    if exhausted or goal in sim.occ:
                        cached_paths.pop(tid, None)
                    if goal in sim.occ:
                        camp_queues[tid].popleft()
                    break
            if not progressed:
                break

        # For Lv1: spend remaining daily food/AP on high-EXP/food local tiles until hitting Lv190!
        if fill_to_lv190 and sim.level < fm.max_daily_food_level:
            _lv1_high_exp_fill_fast(fm, sim, avoid_cur=avoid_cur, sup_res=sup_res)

        sim.end_day()

    return sim


def _lv1_high_exp_fill_fast(
    fm: FastMap,
    sim: FastOpeningSim,
    *,
    avoid_cur: set[int],
    sup_res: set[int],
    max_otm_steps: int = 2,
) -> None:
    """Spend spare Lv1 food/AP on zero/low-OTM high-EXP/food tiles until hitting Lv190!"""
    adj = fm.adj
    tt = fm.tile_type
    pc = fm.post_cost
    te = fm.tile_exp
    tb = fm.tile_buff
    mv_occ = fm.mv_occ_post if sim.has_bagua else fm.mv_occ_pre
    min_ratio = fm.marginal_ev - 1e-4

    for _ in range(70):
        if sim.level >= fm.max_daily_food_level:
            break
        occ = sim.occ
        best = None
        for tid in sim.unlocked_ids():
            if sim.team_ap_avail(tid) <= 0:
                continue
            src = sim.team_pos(tid)
            # Shallow BFS up to `max_otm_steps` over occupied tiles to find best frontier!
            q = deque([(src, 0)])
            seen = {src}
            while q:
                u, d_occ = q.popleft()
                for nb in adj[u]:
                    if nb in seen:
                        continue
                    if nb in occ:
                        if d_occ < max_otm_steps:
                            seen.add(nb)
                            q.append((nb, d_occ + 1))
                        continue
                    seen.add(nb)
                    if nb in avoid_cur or nb in sup_res:
                        continue
                    t = tt[nb]
                    if t == 305:
                        continue
                    if t == 302 and not sim.can_trade():
                        continue
                    if t == 203 and tb[nb] and sim.teams[tid][3] >= fm.max_trial_buffs:
                        continue
                    exp = te[nb]
                    if exp <= 0:
                        continue
                    otm = d_occ * mv_occ
                    base_c = pc[nb] + (0 if sim.has_bagua else fm.pre_tax[nb])
                    tot_c = base_c + otm
                    if tot_c > sim.food:
                        continue
                    eff_ratio = exp / max(1, tot_c)
                    if base_c > 0 and (exp / base_c) < min_ratio:
                        continue
                    # Strongly prefer 0-OTM Merchants (0.75!), Trials (0.42-0.50!), L6/L5/L4!
                    deg_f = sum(1 for x in adj[nb] if x not in occ and x not in avoid_cur)
                    sc = (eff_ratio - 0.015 * d_occ, exp, deg_f, -nb)
                    if best is None or sc > best[0]:
                        best = (sc, tid, nb)
        if best is None:
            break
        _, tid, nb = best
        if not sim.move_and_resolve(tid, nb):
            break


def _optimize_post_bagua_camps_ils(
    fm: FastMap,
    sim_in: FastOpeningSim,
    *,
    cutoff_day: int,
    avoid_hard: set[int],
    sup_res: set[int],
    s1_priority_w: float = 3.5,
    otm_mult: float = 1.0,
    fresh_base: float = 7.0,
    prefer_high_exp: bool = False,
    fill_to_lv190: bool = False,
    ils_iters: int = 35,
) -> FastOpeningSim:
    """Solve Post-Bagua Camp Sprint via VRP + Live-Simulated Local Search (relocate/swap/2-opt)."""
    team_ids = sim_in.unlocked_ids()
    rem_camps = sorted(c for c in fm.mm.camps if c not in sim_in.occ)
    fw = _post_bagua_fw_fast(
        fm, sup_res=sup_res, sup_pen=240.0,
        prefer_high_exp=prefer_high_exp, fresh_base=fresh_base,
    )
    occ_step = 8.0 * otm_mult

    avoid_cur = set(avoid_hard) | (sup_res - set(rem_camps))
    if not rem_camps:
        return _exec_camp_routes_fast(
            fm, sim_in, {t: [] for t in team_ids},
            cutoff_day=cutoff_day, avoid_cur=avoid_cur, sup_res=sup_res,
            fw=fw, occ_step=occ_step, fill_to_lv190=fill_to_lv190,
        )

    pts = sorted({sim_in.team_pos(t) for t in team_ids} | set(rem_camps))
    cost_m, ap_m = _fast_pairwise(
        fm, sim_in.occ, pts, avoid=avoid_cur, fresh_weight=fw, occ_step_cost=occ_step, allow_portals=True,
    )
    if any(min(cost_m[(sim_in.team_pos(t), c)] for t in team_ids) >= 1e12 for c in rem_camps):
        avoid_cur = set(avoid_hard)
        cost_m, ap_m = _fast_pairwise(
            fm, sim_in.occ, pts, avoid=avoid_cur, fresh_weight=fw, occ_step_cost=occ_step, allow_portals=True,
        )

    K = len(team_ids)
    t_pos = [sim_in.team_pos(t) for t in team_ids]
    t_ap0 = [sim_in.team_ap_avail(t) for t in team_ids]
    s1_rem_d = max(0, fm.s1_end - sim_in.day)
    s2_rem_d = max(0, fm.s2_end - sim_in.day)

    def eval_static(rs: list[list[int]]) -> float:
        tot_c = 0.0
        s1_est = 0
        s2_miss = 0
        s1_steps = 0
        for i, r in enumerate(rs):
            cur = t_pos[i]
            ap_u = 0
            s1_cap = t_ap0[i] + 6 * s1_rem_d
            s2_cap = t_ap0[i] + 6 * s2_rem_d
            for c in r:
                tot_c += cost_m[(cur, c)]
                st = ap_m[(cur, c)]
                ap_u += st
                if sim_in.day <= fm.s1_end and ap_u <= s1_cap:
                    s1_est += 1
                    s1_steps += st
                elif ap_u > s2_cap:
                    s2_miss += 1
                cur = c
        est_f = sim_in.food + 1600 * s1_rem_d + 300 * s1_est
        f_s1 = float(s1_est)
        if s1_steps * 136 > est_f + 350:
            f_s1 = max(0.0, s1_est - (s1_steps * 136 - est_f) / 900.0)
        return tot_c - (50.0 * s1_priority_w) * f_s1 + 260.0 * s2_miss

    routes: list[list[int]] = [[] for _ in range(K)]
    unassigned = sorted(rem_camps, key=lambda c: min(ap_m[(t_pos[i], c)] for i in range(K)))
    for c in unassigned:
        best_ins = None
        for i in range(K):
            for pos in range(len(routes[i]) + 1):
                cand = [list(r) for r in routes]
                cand[i].insert(pos, c)
                sc = eval_static(cand)
                if best_ins is None or sc < best_ins[0]:
                    best_ins = (sc, i, pos)
        assert best_ins is not None
        routes[best_ins[1]].insert(best_ins[2], c)

    # Static fast polish
    cur_st = eval_static(routes)
    for _ in range(25):
        imp = False
        for i in range(K):
            for idx in range(len(routes[i])):
                c = routes[i][idx]
                rs_i = routes[i][:idx] + routes[i][idx + 1 :]
                for j in range(K):
                    bj = rs_i if j == i else routes[j]
                    for pos in range(len(bj) + 1):
                        if j == i and pos == idx:
                            continue
                        cand = list(routes)
                        cand[i] = rs_i
                        cand[j] = bj[:pos] + [c] + bj[pos:]
                        sc = eval_static(cand)
                        if sc + 1e-6 < cur_st:
                            routes, cur_st, imp = cand, sc, True
                            break
                    if imp:
                        break
                if imp:
                    break
            if imp:
                break
        if not imp:
            break

    # Live-Simulated ILS directly maximizing TRUE simulated objective on FastOpeningSim!
    def eval_live(rs: list[list[int]]) -> tuple[float, FastOpeningSim]:
        rd = {team_ids[i]: rs[i] for i in range(K)}
        s_out = _exec_camp_routes_fast(
            fm, sim_in, rd,
            cutoff_day=cutoff_day, avoid_cur=avoid_cur, sup_res=sup_res,
            fw=fw, occ_step=occ_step, fill_to_lv190=fill_to_lv190,
        )
        sc = _fast_score_estimate(fm, s_out, is_lv1=fill_to_lv190)
        # Bonus for capturing all camps!
        rem_left = len(fm.camp_set - s_out.occ)
        sc -= 350.0 * rem_left
        return sc, s_out

    best_sc, best_sim = eval_live(routes)
    if ils_iters > 0 and K >= 2:
        rng = random.Random(17 + len(rem_camps) * 31 + sim_in.day * 7)
        cur_routes = [list(r) for r in routes]
        for _ in range(ils_iters):
            cand = [list(r) for r in cur_routes]
            op = rng.randrange(3)
            if op == 0:
                # Relocate one camp to another team/position
                non_empty = [i for i in range(K) if cand[i]]
                if not non_empty:
                    continue
                i = rng.choice(non_empty)
                idx = rng.randrange(len(cand[i]))
                c = cand[i].pop(idx)
                j = rng.randrange(K)
                pos = rng.randrange(len(cand[j]) + 1)
                cand[j].insert(pos, c)
            elif op == 1:
                # Swap two camps across teams or within a team
                non_empty = [i for i in range(K) if cand[i]]
                if len(non_empty) < 2:
                    continue
                i, j = rng.sample(non_empty, 2)
                a = rng.randrange(len(cand[i]))
                b = rng.randrange(len(cand[j]))
                cand[i][a], cand[j][b] = cand[j][b], cand[i][a]
            else:
                # Promote a Stage-2 camp to front of nearest team to test grabbing it in Stage-1!
                non_empty = [i for i in range(K) if len(cand[i]) >= 2]
                if not non_empty:
                    continue
                i = rng.choice(non_empty)
                idx = rng.randrange(1, len(cand[i]))
                c = cand[i].pop(idx)
                cand[i].insert(0, c)

            sc, s_out = eval_live(cand)
            if sc > best_sc + 1e-6:
                best_sc = sc
                best_sim = s_out
                cur_routes = cand

    return best_sim


# =============================================================================
# 6. SECONDARY LV190 FAMILY: EARLY 1-WM ISLAND BOSS HARVEST (ON FastOpeningSim)
# =============================================================================

def _build_early_1wm_lv190_fast(
    fm: FastMap,
    *,
    cutoff_day: int,
    sup_res: set[int],
) -> list[tuple[str, str, FastOpeningSim]]:
    mm = fm.mm
    out: list[tuple[str, str, FastOpeningSim]] = []
    if not mm.wm_towers or not mm.badge_bosses:
        return out

    ranked_wms = sorted(
        mm.wm_towers,
        key=lambda wc: (
            sum(mm.bfs_dist(wc[0], use_tp=True).get(b, 999) for b in mm.badge_bosses),
            wc[0],
        ),
    )
    early_m = {u for u in mm.merchants if fm.d_start.get(u, 999) <= 4}
    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    supply_wt_set = {w for w, _ in mm.supply_towers}

    for wi, (wt, _) in enumerate(ranked_wms):
        other_wms = {w for w, _ in mm.wm_towers if w != wt}
        avoid_base = non_badge_bosses | set(mm.trainings) | supply_wt_set | other_wms | early_m
        held_bosses = sorted(b for b in mm.badge_bosses if fm.comp_of[b] != fm.start_comp) or list(mm.badge_bosses)
        reg_terms = sorted(set(mm.badges) - set(held_bosses))
        leaf_terms = sorted(set(held_bosses) | {wt})

        wfn = _build_node_weights(mm, mode="tax_ev_sup", sup_res=sup_res)
        st = solve_fast_steiner(
            mm, reg_terms, leaf_terms,
            avoid=avoid_base, weight_tag=f"early_wm{wi}_tax_ev",
            node_weight_fn=wfn, allow_portals=True, corridor_slack=3,
        )
        if st is None:
            continue
        wt_anchor = st["leaf_anchors"].get(wt)
        if wt_anchor is None:
            continue
        boss_anchors = [st["leaf_anchors"][b] for b in held_bosses if b in st["leaf_anchors"]]
        phase_a_avoid = avoid_base | set(held_bosses) | {wt}

        d1_plans = _generate_lv190_day1_fast(fm, st, phase_a_avoid)
        for d1_name, d1_sim in d1_plans[:2]:
            tids = d1_sim.unlocked_ids()
            d_wt = mm.bfs_dist(wt_anchor, use_tp=True)
            wm_tid = min(tids, key=lambda t: (d_wt.get(d1_sim.team_pos(t), 999), t))
            wps = sorted(set(reg_terms) | set(boss_anchors))
            sim = d1_sim.clone()
            trails = _optimize_vrp_fast(
                fm, sim, tids, wps,
                avoid=phase_a_avoid, fresh_weight=wfn,
                occ_step_cost=11.0, day_weight=115.0,
                pinned_tails={wm_tid: wt_anchor},
                tree_nodes=st["tree_nodes"],
            )
            ok_a = _exec_prebagua_fast(
                fm, sim, trails,
                tree_nodes=st["tree_nodes"], avoid=phase_a_avoid,
                fresh_weight_base=wfn, max_day=15,
                grab_adj_camps=True, stop_when_goals_done=True,
            )
            if not ok_a:
                continue

            for allow_sc in (False, True):
                sim_b = sim.clone()
                if not sim_b.execute_occ_portal_capture(wm_tid, wt, wait=True):
                    continue
                rem_b = [b for b in held_bosses if b not in sim_b.occ]
                best_b_sim = None
                best_b_sc = -1e18
                for perm in itertools.permutations(rem_b):
                    for sc_idx in ([-1, *range(len(perm))] if allow_sc and sim_b.scrolls > 0 else [-1]):
                        tr = sim_b.clone()
                        ok_all = True
                        for pi, b in enumerate(perm):
                            if pi == sc_idx and tr.scrolls > 0:
                                ft = tr.flying_targets(wm_tid)
                                if b in ft:
                                    ok = tr.move_and_resolve(wm_tid, b, wait=True, fly=True)
                                else:
                                    gates = sorted(ft & tr.occ & fm.portals.keys())
                                    ok = False
                                    for g in gates:
                                        if fm.comp_of[fm.portals[g]] == fm.comp_of[b]:
                                            if tr.move_only(wm_tid, g, fly=True) and tr.fixed_teleport(wm_tid, g, wait=True) and tr.move_and_resolve(wm_tid, b, wait=True):
                                                ok = True
                                                break
                                    if not ok:
                                        ok = tr.execute_occ_portal_capture(wm_tid, b, wait=True)
                            else:
                                ok = tr.execute_occ_portal_capture(wm_tid, b, wait=True)
                            if not ok:
                                ok_all = False
                                break
                        if ok_all and tr.has_bagua:
                            sc_val = (
                                tr.wm_bonus / fm.marginal_ev
                                - tr.total_otm
                                - 45.0 * tr.day
                                - (130.0 if sc_idx >= 0 else 0.0)
                            )
                            if sc_val > best_b_sc:
                                best_b_sc = sc_val
                                best_b_sim = tr
                if best_b_sim is None:
                    continue

                post_avoid = non_badge_bosses | set(mm.trainings) | supply_wt_set | other_wms
                fin = _optimize_post_bagua_camps_ils(
                    fm, best_b_sim, cutoff_day=cutoff_day,
                    avoid_hard=post_avoid, sup_res=sup_res,
                    s1_priority_w=4.0, otm_mult=1.35, fresh_base=6.5, ils_iters=18,
                )
                name = f"lv190_early_wm{wi}_{d1_name}_{'sc1' if allow_sc else 'sc0'}"
                out.append((name, "early_1wm_island", fin))

    return out


# =============================================================================
# 7. PUBLIC LV190 PARETO FRONTIER ENGINE
# =============================================================================

def _select_pareto_diverse(
    cands: list[OpeningCandidate],
    *,
    max_return: int,
    key_dims_fn: Callable[[OpeningCandidate], tuple],
) -> list[OpeningCandidate]:
    if not cands:
        return []
    by_sig: dict[tuple, OpeningCandidate] = {}
    for c in cands:
        m = c.metrics
        sig = (
            c.family,
            m["bagua_day"],
            m["pre_bagua_occupies"],
            m["camp_food"],
            m["otm_total"],
            m["rollover_food_projected"],
            m["war_merit_bonus"],
            m["pure_exp"],
        )
        if sig not in by_sig or c.metrics["food_equiv_score"] > by_sig[sig].metrics["food_equiv_score"]:
            by_sig[sig] = c
    uniq = list(by_sig.values())

    dims = {id(c): key_dims_fn(c) for c in uniq}
    pareto: list[OpeningCandidate] = []
    for c in uniq:
        dc = dims[id(c)]
        dominated = False
        for o in uniq:
            if o is c or o.family != c.family:
                continue
            do = dims[id(o)]
            if all(a <= b for a, b in zip(do, dc)) and any(a < b for a, b in zip(do, dc)):
                dominated = True
                break
        if not dominated:
            pareto.append(c)

    pareto.sort(key=lambda c: -c.metrics["food_equiv_score"])
    selected: list[OpeningCandidate] = []
    used_ids: set[int] = set()
    families = sorted({c.family for c in uniq})
    for fam in families:
        fam_best = sorted([c for c in uniq if c.family == fam], key=lambda c: -c.metrics["food_equiv_score"])
        for c in fam_best[: max(2, max_return // max(1, len(families)))]:
            if id(c) not in used_ids and len(selected) < max_return:
                selected.append(c)
                used_ids.add(id(c))
    for c in pareto:
        if id(c) not in used_ids and len(selected) < max_return:
            selected.append(c)
            used_ids.add(id(c))
    for c in sorted(uniq, key=lambda x: -x.metrics["food_equiv_score"]):
        if id(c) not in used_ids and len(selected) < max_return:
            selected.append(c)
            used_ids.add(id(c))

    selected.sort(key=lambda c: -c.metrics["food_equiv_score"])
    return selected[:max_return]


def generate_lv190_openings(
    mm: MapModel,
    *,
    cutoff_day: int | None = None,
    max_return: int = 12,
    include_early_wm: bool = True,
    time_budget_s: float = 45.0,
) -> list[OpeningCandidate]:
    """Blazingly fast, 100% map-agnostic, strictly v4-verified Lv190 Day 1..24 frontier."""
    t0 = time.perf_counter()
    cut = int(cutoff_day if cutoff_day is not None else mm.s2_end)
    fm = FastMap(mm)

    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    protected_hard = (
        non_badge_bosses
        | set(mm.trainings)
        | {w for w, _ in mm.wm_towers}
        | {w for w, _ in mm.supply_towers}
    )
    sup_res = set(mm.supply_reserved_tiles) - set(mm.badges) - set(mm.camps)
    early_m = {u for u in mm.merchants if fm.d_start.get(u, 999) <= 4}
    pre_avoid = protected_hard | early_m

    inter_sorted = sorted(
        mm.inter_portals,
        key=lambda ab: min(fm.d_start.get(ab[0], 999), fm.d_start.get(ab[1], 999)),
    )
    all_inter_nodes = {u for pair in mm.inter_portals for u in pair}

    topo_specs: list[tuple[str, set[int], str]] = [
        ("allp_taxev", set(), "tax_ev_sup"),
        ("allp_minocc", set(), "min_occupy"),
        ("allp_camppull", set(), "camp_pull"),
    ]
    base_st = solve_fast_steiner(
        mm, mm.badges, [],
        avoid=pre_avoid, weight_tag="tax_ev_sup",
        node_weight_fn=_build_node_weights(mm, mode="tax_ev_sup", sup_res=sup_res),
        allow_portals=True, corridor_slack=3,
    )
    if base_st is not None:
        used_pairs = [
            (a, b) for a, b in mm.inter_portals
            if a in base_st["tree_nodes"] and b in base_st["tree_nodes"]
        ]
        for idx, (a, b) in enumerate(used_pairs):
            topo_specs.append((f"exclp{idx}_taxev", {a, b}, "tax_ev_sup"))
    for idx, (a, b) in enumerate(inter_sorted[:2]):
        excl = all_inter_nodes - {a, b}
        topo_specs.append((f"singlep{idx}_taxev", excl, "tax_ev_sup"))
    if len(inter_sorted) >= 2:
        keep2 = {inter_sorted[0][0], inter_sorted[0][1], inter_sorted[1][0], inter_sorted[1][1]}
        topo_specs.append(("dualnear_taxev", all_inter_nodes - keep2, "tax_ev_sup"))

    # Stage 1: Fast balanced scan across ALL topologies (cap per-topology time so EVERY topology runs!)
    bagua_pool: list[tuple[float, str, FastOpeningSim, FastOpeningSim]] = []
    fast_pool: list[tuple[float, str, str, FastOpeningSim]] = []
    seen_bagua: set[tuple] = set()
    per_topo_cap = max(5.5, (time_budget_s * 0.55) / max(1, len(topo_specs)))

    for topo_idx, (topo_name, excl_portals, w_mode) in enumerate(topo_specs):
        t_topo = time.perf_counter()
        if topo_idx >= 1 and (t_topo - t0 > time_budget_s * 0.58):
            break
        wfn = _build_node_weights(mm, mode=w_mode, sup_res=sup_res)
        st = solve_fast_steiner(
            mm, mm.badges, [],
            avoid=pre_avoid | excl_portals,
            weight_tag=f"{w_mode}_ex{len(excl_portals)}",
            node_weight_fn=wfn,
            allow_portals=True, corridor_slack=3,
        )
        if st is None:
            continue

        tn = st["tree_nodes"]
        dist_tn = {u: 0 for u in tn}
        q = deque(tn)
        while q:
            u = q.popleft()
            du = dist_tn[u]
            if du >= 4:
                continue
            for v in fm.adj[u]:
                if v not in dist_tn and v not in pre_avoid:
                    dist_tn[v] = du + 1
                    q.append(v)
        near_camps = sorted(
            [c for c in mm.camps if dist_tn.get(c, 99) <= 3],
            key=lambda c: (dist_tn[c], c),
        )
        camp_subsets: list[tuple[str, list[int]]] = [("c0", [])]
        if near_camps:
            camp_subsets.append(("c1", near_camps[:1]))

        d1_plans = _generate_lv190_day1_fast(fm, st, pre_avoid | excl_portals)

        def _eval_bagua_state(sim_b: FastOpeningSim, tag_name: str) -> None:
            bsig = (
                sim_b.day,
                sim_b.pre_occ,
                sim_b.total_otm,
                sim_b.s1_camps,
                tuple(sim_b.team_pos(t) for t in sim_b.unlocked_ids()),
            )
            if bsig in seen_bagua:
                return
            seen_bagua.add(bsig)
            q_fin = _optimize_post_bagua_camps_ils(
                fm, sim_b,
                cutoff_day=cut,
                avoid_hard=protected_hard,
                sup_res=sup_res,
                s1_priority_w=4.5,
                otm_mult=1.35,
                fresh_base=6.5,
                ils_iters=0,
            )
            q_sc = _fast_score_estimate(fm, q_fin, is_lv1=False)
            bagua_pool.append((q_sc, tag_name, sim_b, q_fin))
            fast_pool.append((q_sc, tag_name, "deferred_harvest", q_fin))

        for d1_idx, (d1_name, d1_sim) in enumerate(d1_plans):
            if d1_idx >= 1 and (time.perf_counter() - t_topo > per_topo_cap):
                break
            tids = d1_sim.unlocked_ids()

            for c_tag, extra_camps in camp_subsets:
                for vrp_tag, dw, ow, use_tn in [
                    ("fast", 145.0, 1.25, True),
                    ("lowotm", 85.0, 1.85, True),
                    ("open", 115.0, 1.70, False),
                ]:
                    if not use_tn and c_tag != "c0":
                        continue
                    wps = sorted(set(mm.badges) | set(extra_camps))
                    trails = _optimize_vrp_fast(
                        fm, d1_sim, tids, wps,
                        avoid=pre_avoid | excl_portals,
                        fresh_weight=wfn,
                        occ_step_cost=10.0 * ow,
                        day_weight=dw,
                        camp_lookahead_w=12.0,
                        tree_nodes=tn if use_tn else None,
                    )
                    sim_p = _polish_prebagua_trails_live(
                        fm, d1_sim, trails,
                        tree_nodes=tn if use_tn else set(),
                        avoid=pre_avoid | excl_portals,
                        fresh_weight_base=wfn,
                        otm_weight=ow,
                        max_day=14,
                        iters=18 if c_tag == "c0" else 8,
                    )
                    if sim_p is not None and sim_p.has_bagua and sim_p.day <= 14:
                        _eval_bagua_state(sim_p, f"lv190_{topo_name}_{d1_name}_{c_tag}_{vrp_tag}")

    # Stage 2: Deep Goldilocks Camp ILS sweeping `fresh_base` in (4.5, 6.8, 10.5) on TOP 12 diverse Bagua states!
    elite_bagua: dict[str, tuple[str, FastOpeningSim]] = {}
    for key_fn, take in [
        (lambda x: -x[0], 6),
        (lambda x: (x[3].total_otm, -x[3].camp_food, -x[0]), 6),
        (lambda x: (-x[3].camp_food, x[3].total_otm, -x[0]), 6),
        (lambda x: (x[2].bagua_day or 99, x[2].pre_occ, x[2].total_otm), 5),
    ]:
        for item in sorted(bagua_pool, key=key_fn)[:take]:
            elite_bagua[item[1]] = (item[1], item[2])

    for bname, bsim in list(elite_bagua.values())[:12]:
        if time.perf_counter() - t0 > time_budget_s * 0.78:
            break
        for s1_tag, s1_pw, om, fb in [
            ("fb5", 5.5, 1.45, 4.8),
            ("fb7", 5.0, 1.35, 7.0),
            ("fb10", 5.5, 1.25, 10.0),
        ]:
            fin = _optimize_post_bagua_camps_ils(
                fm, bsim,
                cutoff_day=cut,
                avoid_hard=protected_hard,
                sup_res=sup_res,
                s1_priority_w=s1_pw,
                otm_mult=om,
                fresh_base=fb,
                ils_iters=28,
            )
            sc = _fast_score_estimate(fm, fin, is_lv1=False)
            fast_pool.append((sc, f"{bname}_{s1_tag}", "deferred_harvest", fin))

    if include_early_wm and (time.perf_counter() - t0 < time_budget_s * 0.92):
        for cname, fam, fin in _build_early_1wm_lv190_fast(fm, cutoff_day=cut, sup_res=sup_res):
            sc = _fast_score_estimate(fm, fin, is_lv1=False)
            fast_pool.append((sc, cname, fam, fin))

    # Select top diverse fast candidates (up to ~18 total) to strictly replay-verify on RulesEngine!
    to_verify: dict[str, tuple[str, str, FastOpeningSim]] = {}
    for fam, caps in [("deferred_harvest", (8, 5, 5, 5)), ("early_1wm_island", (4, 2, 2, 2))]:
        sub = [x for x in fast_pool if x[2] == fam]
        if not sub:
            continue
        for key_fn, take in [
            (lambda x: -x[0], caps[0]),
            (lambda x: (-x[3].camp_food, x[3].total_otm), caps[1]),
            (lambda x: (x[3].total_otm, -x[0]), caps[2]),
            (lambda x: (x[3].bagua_day or 99, x[3].pre_occ, -x[0]), caps[3]),
        ]:
            for item in sorted(sub, key=key_fn)[:take]:
                to_verify[item[1]] = (item[1], item[2], item[3])

    verified: list[OpeningCandidate] = []
    for cname, fam, fsim in to_verify.values():
        try:
            metrics, live_sim = verify_prefix_route(
                mm, fsim.lines,
                expected_cutoff_day=cut,
                expected_purchase_exp=mm.purchase_exp,
                build_sim=True,
            )
        except Exception:
            continue
        verified.append(OpeningCandidate(
            name=cname,
            family=fam,
            mode="lv190",
            cutoff_day=cut,
            sim=live_sim,
            metrics=metrics,
            lines=list(fsim.lines),
        ))

    def lv190_pareto_key(c: OpeningCandidate) -> tuple:
        m = c.metrics
        return (
            -m["food_equiv_score"],
            -m["camp_food"],
            m["otm_total"],
            m["bagua_day"] or 99,
            m["pre_bagua_occupies"],
        )

    return _select_pareto_diverse(verified, max_return=max_return, key_dims_fn=lv190_pareto_key)


# =============================================================================
# 8. MAP-AGNOSTIC LV1 0-BUY JOINT PROGRESSION + BAGUA + CAMPS ENGINE (D1..D25)
# =============================================================================

def _claim_weekly_to_thresh_fast(
    sim: FastOpeningSim,
    *,
    target_exp: int,
    anchor_tid: int | None = None,
) -> bool:
    if sim.exp >= target_exp or not sim.weekly_pool:
        return sim.exp >= target_exp
    if anchor_tid is not None and anchor_tid in sim.unlocked_ids():
        sim.select_team(anchor_tid)
    while sim.exp < target_exp and sim.weekly_pool:
        need = target_exp - sim.exp
        ge = [x for x in sim.weekly_pool if x >= need]
        amt = min(ge) if ge else max(sim.weekly_pool)
        sim.claim_weekly_item(amt)
    return sim.exp >= target_exp


def _pick_t2_anchor_fast(fm: FastMap, sim: FastOpeningSim, *, mode: str, fallback: int) -> int:
    tids = sim.unlocked_ids()
    if mode == "mainland":
        cands = [t for t in tids if fm.comp_of[sim.team_pos(t)] == fm.start_comp]
        if cands:
            return max(cands, key=lambda t: fm.d_start.get(sim.team_pos(t), 0))
    elif mode == "remote":
        cands = [t for t in tids if fm.comp_of[sim.team_pos(t)] != fm.start_comp]
        if cands:
            return cands[0]
    return fallback


def _run_lv1_pave_and_detonate_turbo(
    fm: FastMap,
    sim_in: FastOpeningSim,
    *,
    cutoff_day: int,
    stack_supply: bool,
    sup_res: set[int],
    avoid_base: set[int],
    pre_bagua_ready: bool = False,
) -> tuple[FastOpeningSim, set[int]]:
    """Map-agnostic Zero-Waste 'Pave-Then-Detonate' Buffed Super-Target Turbo for Lv1 0-Buy.

    CRITICAL MECHANIC:
      - `OWN_TERRITORY_MOVE` over already-occupied tiles and `FLYING_RAIJIN` scrolls consume
        ZERO strategic buff charges!
      - Therefore, instead of grabbing a War Merit tower first and wasting all 10 charges
        walking through fresh road tiles, the Turbo team FIRST paves a connected path touching
        one adjacent neighbor (`anchor`) of each mainland Super-Target (Lv6/Lv5 Bosses + 901
        Trainings) while leaving the Super-Targets and WM tower untouched as leaves!
      - The instant the anchors are occupied, the carrier captures the WM tower (optionally
        stacking the nearest Supply tower first for additive -60% Boss cost!) and DETONATES
        all exposed Super-Targets via 0-charge OTM / Flying Raijin Scrolls -> +5,600+ EXP
        in 1-2 days, ZERO wasted WM charges, catapulting Lv1 to Lv190 by Day 18-22 ->
        `rollover_food_projected >= 146,500-147,400+`!
    """
    mm = fm.mm
    sim = sim_in.clone()
    tids = sim.unlocked_ids()
    if not mm.wm_towers or len(tids) < 2:
        return sim, avoid_base

    main_supers = [
        u for u in (set(mm.trainings) | (set(mm.bosses) - set(mm.badge_bosses)))
        if fm.comp_of[u] == fm.start_comp and u not in sim.occ
    ]
    main_wms = [
        (w, cnt) for w, cnt in mm.wm_towers
        if fm.comp_of[w] == fm.start_comp and w not in sim.occ
    ]
    if not main_supers or not main_wms:
        return sim, avoid_base

    # Pick highest-charge WM tower closest to the dense mainland super-cluster
    def _wt_rank(wc: tuple[int, int]) -> tuple[int, int]:
        w, cnt = wc
        dw = mm.bfs_dist(w, use_tp=False)
        near_sum = sum(sorted(dw.get(u, 99) for u in main_supers)[:5])
        return (-cnt, near_sum)

    wm_wt, wm_cnt = min(main_wms, key=_wt_rank)

    # Select the dense cluster of super-targets near `wm_wt` (up to `min(len, wm_cnt - 1)` targets)
    dwm = mm.bfs_dist(wm_wt, use_tp=False)
    # Cluster super-targets within reasonable walking span of wm_wt (<= 38 steps from wm_wt)
    # and sort by greedy nearest-neighbor starting from the farthest one -> ending at `wm_wt`!
    cluster_supers = [u for u in main_supers if dwm.get(u, 999) <= 40]
    if not cluster_supers:
        cluster_supers = sorted(main_supers, key=lambda u: dwm.get(u, 999))[:4]
    # Prioritize Lv6 Bosses (1000 EXP + Scroll!), Trainings (520 EXP, 0 AP!), Lv5 Bosses (500 EXP!)
    cluster_supers.sort(key=lambda u: (-fm.tile_exp[u], dwm.get(u, 999), u))
    cluster_supers = cluster_supers[: max(1, min(len(cluster_supers), wm_cnt - 1))]

    # Optional Supply tower stacking if close to wm_wt (within <= 18 steps)
    sup_wt: int | None = None
    if stack_supply:
        main_sups = [
            (w, cnt) for w, cnt in mm.supply_towers
            if fm.comp_of[w] == fm.start_comp and w not in sim.occ
        ]
        if main_sups:
            cand_sup = min(main_sups, key=lambda wc: (dwm.get(wc[0], 999), -wc[1]))
            if dwm.get(cand_sup[0], 999) <= 18:
                sup_wt = cand_sup[0]

    # Pick mainland team closest to the super-cluster as the Turbo Carrier
    center_ref = cluster_supers[0]
    d_ref = mm.bfs_dist(center_ref, use_tp=True)
    carrier = min(
        tids,
        key=lambda t: (
            0 if fm.comp_of[sim.team_pos(t)] == fm.start_comp else 1,
            d_ref.get(sim.team_pos(t), 999),
            t,
        ),
    )
    camp_teams = [t for t in tids if t != carrier]

    turbo_set = set(cluster_supers) | {wm_wt} | ({sup_wt} if sup_wt is not None else set())
    other_avoid = avoid_base - turbo_set
    # During Pave phase, keep ALL `turbo_set` strictly avoided (leaf-only!) so we NEVER step on them prematurely!
    pave_avoid = avoid_base | turbo_set

    # Pick one clean neighbor `anchor(u)` for each `u in cluster_supers` (closest to carrier / wm_wt, not in pave_avoid)
    anchors: dict[int, int] = {}
    d_car = mm.bfs_dist(sim.team_pos(carrier), use_tp=False)
    for u in list(cluster_supers) + [wm_wt] + ([sup_wt] if sup_wt is not None else []):
        nbs = [nb for nb in fm.adj[u] if nb not in pave_avoid]
        if not nbs:
            nbs = [nb for nb in fm.adj[u] if nb not in other_avoid]
        if nbs:
            anchors[u] = min(nbs, key=lambda nb: (dwm.get(nb, 999) + d_car.get(nb, 999), fm.post_cost[nb], nb))

    # Order the pave-anchors so the carrier sweeps the super-anchors FIRST (collecting nearby northern camps en route!)
    # and FINISHES directly at `anchors[sup_wt]` (if stacking) -> `anchors[wm_wt]`!
    pave_seq: list[int] = []
    rem_sup_pave = [u for u in cluster_supers if u in anchors]
    cur_p = sim.team_pos(carrier)
    while rem_sup_pave:
        dc = mm.bfs_dist(cur_p, use_tp=False)
        # Prefer visiting farthest-from-wm_wt supers FIRST so we finish right next to wm_wt!
        nxt = min(rem_sup_pave, key=lambda u: (dc.get(anchors[u], 999) - 0.35 * dwm.get(anchors[u], 0), u))
        pave_seq.append(anchors[nxt])
        cur_p = anchors[nxt]
        rem_sup_pave.remove(nxt)
    if sup_wt is not None and sup_wt in anchors:
        pave_seq.append(anchors[sup_wt])
    if wm_wt in anchors:
        pave_seq.append(anchors[wm_wt])

    # Partition remaining camps across `camp_teams` (and grab any adjacent camps en route!)
    rem_camps = sorted(c for c in mm.camps if c not in sim.occ)
    c_queues: dict[int, deque[int]] = {t: deque() for t in tids}
    c_pos = {t: sim.team_pos(t) for t in camp_teams}
    uncl = list(rem_camps)
    while uncl:
        best_c = None
        for c in uncl:
            for t in camp_teams:
                d = mm.bfs_dist(c_pos[t], use_tp=True).get(c, 999)
                key = (d + 4 * len(c_queues[t]), d, t, c)
                if best_c is None or key < best_c[0]:
                    best_c = (key, t, c)
        assert best_c is not None
        _, bt, bc = best_c
        c_queues[bt].append(bc)
        c_pos[bt] = bc
        uncl.remove(bc)

    fw_pave = _post_bagua_fw_fast(fm, sup_res=set(), prefer_high_exp=True, fresh_base=7.5)
    fw_camp = _post_bagua_fw_fast(fm, sup_res=sup_res, prefer_high_exp=True, fresh_base=7.5)

    pave_q: deque[int] = deque(pave_seq)
    detonated = False
    detonate_q: deque[int] = deque()
    cached: dict[int, tuple[int, list[tuple[int, int, bool]]]] = {}

    def _build_detonate_order() -> list[int]:
        """Order super-targets for zero-waste WM detonation (Scroll Bosses FIRST so Scrolls replenish!)."""
        order: list[int] = []
        if sup_wt is not None and sup_wt not in sim.occ:
            order.append(sup_wt)
        if wm_wt not in sim.occ:
            order.append(wm_wt)
        # Put Lv6 Scroll Bosses FIRST (each gives +1,400 EXP AND +1 Flying Raijin Scroll!),
        # then 0-AP Trainings (+728 EXP!), then Lv5 Bosses (+700 EXP!)
        supers_rem = [u for u in cluster_supers if u not in sim.occ]
        supers_rem.sort(key=lambda u: (
            0 if u in fm.tile_scroll_boss else (1 if fm.tile_type[u] == 901 else 2),
            -fm.tile_exp[u],
            mm.bfs_dist(wm_wt, use_tp=False).get(u, 999),
        ))
        order.extend(supers_rem)
        return order

    while sim.day <= cutoff_day:
        for _round in range(5):
            prog = False

            # --- Phase 1: Carrier Paves Anchors ---
            if not detonated:
                while pave_q and pave_q[0] in sim.occ:
                    pave_q.popleft()
                    cached.pop(carrier, None)
                if not pave_q:
                    detonated = True
                    detonate_q = deque(_build_detonate_order())
                    cached.pop(carrier, None)
                else:
                    for _b in range(20):
                        while pave_q and pave_q[0] in sim.occ:
                            pave_q.popleft()
                            cached.pop(carrier, None)
                        if not pave_q:
                            detonated = True
                            detonate_q = deque(_build_detonate_order())
                            cached.pop(carrier, None)
                            prog = True
                            break
                        goal = pave_q[0]
                        cur = sim.team_pos(carrier)
                        cp = cached.get(carrier)
                        if cp is not None and cp[0] == goal and cp[1] and any(a == cur for a, _, _ in cp[1]):
                            steps = cp[1]
                        else:
                            _, steps = _fast_dijkstra_goals(
                                fm, sim.occ, cur, {goal},
                                avoid=pave_avoid, fresh_weight=fw_pave, occ_step_cost=9.5, allow_portals=True,
                            )
                            cached[carrier] = (goal, steps)
                        if not steps:
                            pave_q.popleft()
                            continue
                        ok, ex = _fast_step_along(sim, carrier, steps, allow_mid_camp=True, camp_deadline=fm.s2_end)
                        if not ok:
                            break
                        prog = True
                        if ex or goal in sim.occ:
                            cached.pop(carrier, None)
                        if goal in sim.occ:
                            pave_q.popleft()

            # --- Phase 2: ZERO-WASTE DETONATION (Pure OTM / Flying Raijin onto exposed supers!) ---
            if detonated and detonate_q:
                for _b in range(20):
                    while detonate_q and detonate_q[0] in sim.occ:
                        detonate_q.popleft()
                    if not detonate_q:
                        break
                    goal = detonate_q[0]
                    # Check if goal is directly adjacent to `sim.occ` (it WILL be after Phase 1!)
                    # Use Flying Raijin scroll if legal and OTM >= 48f (saves food & OTM, and Lv6 Bosses refund +1 Scroll!)
                    mv_c, _ = sim.occ_move_cost(sim.team_pos(carrier), goal)
                    used_fly = False
                    if sim.scrolls > 0 and goal in sim.flying_targets(carrier):
                        # Spend scroll if OTM saved >= 40f (or >= 24f on a Scroll Boss that refunds +1 scroll!)
                        base_mv = fm.mv_unocc_post if sim.has_bagua else fm.mv_unocc_pre
                        otm_saved = mv_c - base_mv if mv_c < 10**8 else 999
                        if otm_saved >= (24 if goal in fm.tile_scroll_boss else 48):
                            if sim.move_and_resolve(carrier, goal, fly=True):
                                detonate_q.popleft()
                                prog = True
                                used_fly = True
                                continue
                    if used_fly:
                        continue
                    # Otherwise pure occupied-territory walk straight onto `goal` (0 WM charges wasted!)
                    if mv_c < 10**8 and sim.can_afford_now(carrier, goal):
                        if sim.move_and_resolve(carrier, goal):
                            detonate_q.popleft()
                            prog = True
                            continue
                        break
                    elif mv_c >= 10**8:
                        # Fallback: if a neighbor wasn't connected on the same component, bridge cleanly
                        av_d = other_avoid | (turbo_set - {goal} - sim.occ)
                        _, steps = _fast_dijkstra_goals(
                            fm, sim.occ, sim.team_pos(carrier), {goal},
                            avoid=av_d, fresh_weight=fw_pave, occ_step_cost=8.0, allow_portals=True,
                        )
                        if not steps:
                            detonate_q.popleft()
                            continue
                        ok, _ = _fast_step_along(sim, carrier, steps, allow_mid_camp=False)
                        if not ok:
                            break
                        prog = True
                        if goal in sim.occ:
                            detonate_q.popleft()
                    else:
                        # Wait for food/AP rollover!
                        break

            # --- Camp Teams (plus Carrier after Detonation finishes!) sweep all remaining Camps! ---
            camp_runners = list(camp_teams) + ([carrier] if (detonated and not detonate_q) else [])
            for tid in camp_runners:
                while c_queues[tid] and c_queues[tid][0] in sim.occ:
                    c_queues[tid].popleft()
                    cached.pop(tid, None)
                if not c_queues[tid]:
                    donors = [t for t in tids if len(c_queues[t]) >= 2]
                    if donors:
                        dt = mm.bfs_dist(sim.team_pos(tid), use_tp=True)
                        best_s = min(
                            ((dt.get(c_queues[dn][i], 999), dn, c_queues[dn][i])
                             for dn in donors for i in range(1, len(c_queues[dn]))),
                            default=None,
                        )
                        if best_s is not None:
                            _, dn, cid_s = best_s
                            c_queues[dn].remove(cid_s)
                            c_queues[tid].append(cid_s)
                            cached.pop(tid, None)
                for _b in range(16):
                    while c_queues[tid] and c_queues[tid][0] in sim.occ:
                        c_queues[tid].popleft()
                        cached.pop(tid, None)
                    if not c_queues[tid]:
                        break
                    goal = c_queues[tid][0]
                    cur = sim.team_pos(tid)
                    cp = cached.get(tid)
                    if cp is not None and cp[0] == goal and cp[1] and any(a == cur for a, _, _ in cp[1]):
                        steps = cp[1]
                    else:
                        av_c = other_avoid | (turbo_set - sim.occ)
                        _, steps = _fast_dijkstra_goals(
                            fm, sim.occ, cur, {goal},
                            avoid=av_c, fresh_weight=fw_camp, occ_step_cost=9.5, allow_portals=True,
                        )
                        cached[tid] = (goal, steps)
                    if not steps:
                        break
                    ok, ex = _fast_step_along(sim, tid, steps, allow_mid_camp=True, camp_deadline=fm.s2_end)
                    if not ok:
                        break
                    prog = True
                    if ex or goal in sim.occ:
                        cached.pop(tid, None)
                    if goal in sim.occ:
                        c_queues[tid].popleft()
            if not prog:
                break

        # Spend remaining daily food on high-EXP tiles until Lv190 (ONLY once carrier isn't saving food for a 200f Boss!)
        if sim.level < fm.max_daily_food_level and (detonated and not detonate_q):
            _lv1_high_exp_fill_fast(fm, sim, avoid_cur=other_avoid | (turbo_set - sim.occ), sup_res=sup_res)

        sim.end_day()

    return sim, other_avoid


def _run_lv1_early_super_rush_fast(
    fm: FastMap,
    *,
    name: str,
    family: str,
    cutoff_day: int,
    swift_plan: str,
    stack_supply: bool,
    take_tr0_early: bool,
) -> tuple[str, str, FastOpeningSim] | None:
    """LV1 BREAKTHROUGH ENGINE: Concurrent Early Bagua + Pave-Then-Detonate Super-Cluster Turbo!

    100% map-agnostic:
      1. Day 1-4: T0 takes Swift tower -> nearest portal -> spawns T1 on Day 4!
      2. Day 4-10: Island team grabs nearest Camp + Lv3 Badge Bosses (+900 EXP -> Lv45/Lv60!);
         Mainland team grabs nearest Camp + (optional nearest 901 Training +520 EXP!) + mainland badges!
      3. As soon as T2 unlocks at Lv60 (~Day 8-10!), T2 immediately becomes the dedicated
         Pave-Then-Detonate Super-Cluster Carrier (exposing all northern Lv6/Lv5 Bosses + Trainings
         and detonating them with FULL War Merit + optional Supply on Days 12-16 -> Lv100 by D12-13,
         Lv140 by D14-16, Lv190 by D17-20 -> `rollover_food >= 146,500-147,500+`!!),
         WHILE T0 & T1 finish Bagua (~D14-16) and sweep ALL 14-15 Camps by Day 24!
    """
    mm = fm.mm
    unlocks = _team_unlock_exp(mm)
    t1_req = unlocks[1][2] if len(unlocks) > 1 else 1900
    t2_req = unlocks[2][2] if len(unlocks) > 2 else 5900

    near_swifts = sorted(
        [(fm.d_start.get(w, 999), w, cnt) for w, cnt in mm.swift_towers
         if fm.comp_of[w] == fm.start_comp and fm.d_start.get(w, 999) <= 10]
    )
    if not near_swifts or not mm.wm_towers:
        return None
    if swift_plan == "sw0":
        sw_seq = [near_swifts[0][1]]
    elif swift_plan == "sw1" and len(near_swifts) >= 2:
        sw_seq = [near_swifts[1][1]]
    elif swift_plan == "both_sw10" and len(near_swifts) >= 2:
        sw_seq = [near_swifts[1][1], near_swifts[0][1]]
    else:
        return None

    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    supply_wt_set = {w for w, _ in mm.supply_towers}
    wm_wt_set = {w for w, _ in mm.wm_towers}
    sup_res = set(mm.supply_reserved_tiles) - set(mm.badges) - set(mm.camps)

    # Identify mainland super-cluster & best WM tower
    main_supers = [
        u for u in (set(mm.trainings) | non_badge_bosses)
        if fm.comp_of[u] == fm.start_comp
    ]
    main_wms = [(w, cnt) for w, cnt in mm.wm_towers if fm.comp_of[w] == fm.start_comp]
    if not main_supers or not main_wms:
        return None

    wm_wt, wm_cnt = min(
        main_wms,
        key=lambda wc: (-wc[1], sum(sorted(mm.bfs_dist(wc[0], use_tp=False).get(u, 99) for u in main_supers)[:5])),
    )
    # Focus on the top 4 highest-EXP super-targets (e.g. 2 Lv6 Scroll Bosses + 2 Trainings = +4,256 EXP with WM!)
    # so pre-Bagua food isn't starved before Bagua completes on Day 14-17!
    dwm = mm.bfs_dist(wm_wt, use_tp=False)
    cluster_supers = sorted(
        [u for u in main_supers if dwm.get(u, 999) <= 38],
        key=lambda u: (-fm.tile_exp[u], dwm.get(u, 999), u),
    )[: max(1, min(4, wm_cnt - 1))]

    # Nearest Training to start (for optional early +520 EXP burst on Day 7!)
    start_trs = sorted([t for t in mm.trainings if fm.comp_of[t] == fm.start_comp], key=lambda u: fm.d_start.get(u, 999))
    early_tr0 = start_trs[0] if (take_tr0_early and start_trs) else None
    if early_tr0 is not None and early_tr0 in cluster_supers:
        cluster_supers.remove(early_tr0)

    sup_wt: int | None = None
    if stack_supply and mm.supply_towers:
        main_sups = [(w, cnt) for w, cnt in mm.supply_towers if fm.comp_of[w] == fm.start_comp]
        if main_sups:
            cand_s = min(main_sups, key=lambda wc: (dwm.get(wc[0], 999), -wc[1]))
            if dwm.get(cand_s[0], 999) <= 18:
                sup_wt = cand_s[0]

    turbo_set = set(cluster_supers) | {wm_wt} | ({sup_wt} if sup_wt is not None else set())
    early_m = {u for u in mm.merchants if fm.d_start.get(u, 999) <= 4}
    base_avoid = (
        (non_badge_bosses | set(mm.trainings) | wm_wt_set | supply_wt_set)
        - ({early_tr0} if early_tr0 is not None else set())
    )
    pave_avoid = base_avoid | turbo_set | early_m

    # Primary portal closest to last Swift tower
    last_sw = sw_seq[-1]
    d_lsw = mm.bfs_dist(last_sw, use_tp=False)
    inter_start = [(a, b) if fm.comp_of[a] == fm.start_comp else (b, a) for a, b in mm.inter_portals]
    primary_pa, primary_pb = min(inter_start, key=lambda ab: d_lsw.get(ab[0], 999))
    rem_comp = fm.comp_of[primary_pb]

    # Pre-Bagua fresh weight
    lam = fm.marginal_ev
    tt = fm.tile_type
    pc = fm.post_cost
    te = fm.tile_exp
    pt = fm.pre_tax

    def lv1_fw(v: int) -> float:
        if v == fm.start_tile:
            return 0.0
        t = tt[v]
        if t == 306:
            return 0.25
        if t == 302:
            return 6.0
        if t == 303:
            return 20.0
        if t == 305:
            return 10.0
        evl = max(0.0, pc[v] - te[v] / lam)
        sp = 20.0 if v in sup_res else 0.0
        return max(1.0, float(pt[v]) + 0.85 * evl + sp - 0.14 * te[v])

    st = solve_fast_steiner(
        mm, mm.badges, [],
        avoid=pave_avoid, weight_tag=f"lv1_esr_{int(take_tr0_early)}",
        node_weight_fn=lv1_fw, allow_portals=True, corridor_slack=3,
    )
    tree_nodes = st["tree_nodes"] if st is not None else set()

    def guided_fw(v: int) -> float:
        return lv1_fw(v) * (0.58 if v in tree_nodes else 1.0)

    # Island sequence: near camp + Lv3 bosses FIRST!
    d_pb = mm.bfs_dist(primary_pb, use_tp=False)
    rem_badges_island = [b for b in mm.badges if fm.comp_of[b] == rem_comp]
    rem_badges_main = [b for b in mm.badges if fm.comp_of[b] == fm.start_comp]
    isl_camps = sorted([c for c in mm.camps if fm.comp_of[c] == rem_comp], key=lambda c: d_pb.get(c, 999))
    island_seq: list[int] = []
    if isl_camps and d_pb.get(isl_camps[0], 999) <= 12:
        island_seq.append(isl_camps[0])
    cur_i = island_seq[-1] if island_seq else primary_pb
    left_ib = list(rem_badges_island)
    while left_ib:
        d_ci = mm.bfs_dist(cur_i, use_tp=False)
        nxt = min(left_ib, key=lambda b: (0 if b in mm.badge_bosses else 1, d_ci.get(b, 999), b))
        island_seq.append(nxt)
        cur_i = nxt
        left_ib.remove(nxt)

    sim = FastOpeningSim(fm)
    t_queues: dict[int, deque[int]] = {0: deque(sw_seq + [primary_pa] + island_seq)}
    t1_assigned = False
    t2_assigned = False
    t2_detonating = False
    t2_detonate_q: deque[int] = deque()
    t2_done_turbo = False
    p_cache: dict[int, tuple[int, list[tuple[int, int, bool]]]] = {}

    # Anchors for cluster_supers + sup_wt + wm_wt
    anchors: dict[int, int] = {}
    for u in list(cluster_supers) + [wm_wt] + ([sup_wt] if sup_wt is not None else []):
        nbs = [nb for nb in fm.adj[u] if nb not in pave_avoid]
        if nbs:
            anchors[u] = min(nbs, key=lambda nb: (dwm.get(nb, 999), fm.post_cost[nb], nb))

    def _assign_team(new_tid: int) -> None:
        nonlocal t2_detonating, t2_detonate_q
        occ = sim.occ
        pos = sim.team_pos(new_tid)
        if new_tid == 1:
            # T1 spawns on mainland before portal -> grabs near camp + (optional early_tr0) + mainland badges!
            dpos = mm.bfs_dist(pos, use_tp=False)
            seq: list[int] = []
            near_mc = sorted([c for c in mm.camps if fm.comp_of[c] == fm.start_comp and c not in occ], key=lambda c: dpos.get(c, 999))
            if near_mc and dpos.get(near_mc[0], 999) <= 18:
                seq.append(near_mc[0])
            if early_tr0 is not None and early_tr0 not in occ:
                seq.append(early_tr0)
            cur = seq[-1] if seq else pos
            left_mb = [b for b in rem_badges_main if b not in occ]
            while left_mb:
                dc = mm.bfs_dist(cur, use_tp=False)
                nxt = min(left_mb, key=lambda b: (dc.get(b, 999), b))
                seq.append(nxt)
                cur = nxt
                left_mb.remove(nxt)
            t_queues[1] = deque(seq)
        elif new_tid == 2:
            # T2 spawns on mainland at Lv60 (~Day 8-9!) -> IMMEDIATELY becomes the Super-Cluster Pave-Then-Detonate Carrier!
            # Order: pave anchors of all `cluster_supers` (farthest from wm_wt first!) -> anchor(sup_wt) -> anchor(wm_wt)!
            pave_seq: list[int] = []
            rem_sp = [u for u in cluster_supers if u in anchors and u not in occ]
            cur_p = pos
            while rem_sp:
                dc = mm.bfs_dist(cur_p, use_tp=False)
                nxt = min(rem_sp, key=lambda u: (dc.get(anchors[u], 999) - 0.35 * dwm.get(anchors[u], 0), u))
                pave_seq.append(anchors[nxt])
                cur_p = anchors[nxt]
                rem_sp.remove(nxt)
            if sup_wt is not None and sup_wt in anchors and sup_wt not in occ:
                pave_seq.append(anchors[sup_wt])
            if wm_wt in anchors and wm_wt not in occ:
                pave_seq.append(anchors[wm_wt])
            t_queues[2] = deque(pave_seq)

    def _step_sp(tid: int, target: int, *, is_tp: bool = False, portal_a: int | None = None) -> bool:
        n_t = len(sim.unlocked_ids())
        if is_tp and portal_a is not None:
            if n_t == 1 and sim.exp < t1_req <= sim.exp + sum(sim.weekly_pool):
                _claim_weekly_to_thresh_fast(sim, target_exp=t1_req, anchor_tid=tid)
            return sim.fixed_teleport(tid, portal_a)
        if n_t == 2 and sim.exp < t2_req and sim.exp + sum(sim.weekly_pool) >= t2_req:
            anchor = _pick_t2_anchor_fast(fm, sim, mode="mainland", fallback=tid)
            _claim_weekly_to_thresh_fast(sim, target_exp=t2_req, anchor_tid=anchor)
        if not sim.can_afford_now(tid, target):
            return False
        return sim.move_and_resolve(tid, target)

    # Run Days 1..cutoff_day! (Seamless transition through Bagua + Super-Cluster Detonation + All 15 Camps!)
    camp_assigned_post = False
    while sim.day <= cutoff_day:
        if sim.weekly_pool:
            n_t = len(sim.unlocked_ids())
            next_thr = t1_req if n_t == 1 else (t2_req if n_t == 2 else 10**9)
            while sim.weekly_pool:
                sm = min(sim.weekly_pool)
                if sim.exp + sm < next_thr:
                    sim.claim_weekly_item(sm)
                else:
                    break

        for _round in range(5):
            if 1 in sim.unlocked_ids() and not t1_assigned:
                t1_assigned = True
                _assign_team(1)
                p_cache.clear()
            if 2 in sim.unlocked_ids() and not t2_assigned:
                t2_assigned = True
                _assign_team(2)
                p_cache.clear()

            # Once Bagua completes, assign all remaining camps to T0, T1 (and T2 once turbo finishes!)
            if sim.has_bagua and not camp_assigned_post:
                camp_assigned_post = True
                rem_c = sorted(c for c in mm.camps if c not in sim.occ)
                workers = [t for t in sim.unlocked_ids() if t != 2 or t2_done_turbo]
                c_pos = {t: sim.team_pos(t) for t in workers}
                for t in workers:
                    t_queues[t] = deque()
                while rem_c:
                    best_c = min(
                        ((mm.bfs_dist(c_pos[t], use_tp=True).get(c, 999) + 4 * len(t_queues[t]), t, c)
                         for c in rem_c for t in workers),
                        key=lambda x: x[0],
                    )
                    _, bt, bc = best_c
                    t_queues[bt].append(bc)
                    c_pos[bt] = bc
                    rem_c.remove(bc)
                p_cache.clear()

            any_prog = False

            # PRIORITY 1: T2 Detonation (once T2 finishes paving super anchors!)
            if t2_assigned and not t2_done_turbo:
                while t_queues[2] and t_queues[2][0] in sim.occ:
                    t_queues[2].popleft()
                    p_cache.pop(2, None)
                if not t_queues[2] and not t2_detonating:
                    t2_detonating = True
                    order: list[int] = []
                    if sup_wt is not None and sup_wt not in sim.occ:
                        order.append(sup_wt)
                    if wm_wt not in sim.occ:
                        order.append(wm_wt)
                    s_rem = sorted(
                        [u for u in cluster_supers if u not in sim.occ],
                        key=lambda u: (0 if u in fm.tile_scroll_boss else (1 if fm.tile_type[u] == 901 else 2), -fm.tile_exp[u], dwm.get(u, 999)),
                    )
                    order.extend(s_rem)
                    t2_detonate_q = deque(order)

                if t2_detonating:
                    for _b in range(20):
                        while t2_detonate_q and t2_detonate_q[0] in sim.occ:
                            t2_detonate_q.popleft()
                        if not t2_detonate_q:
                            t2_done_turbo = True
                            any_prog = True
                            break
                        goal = t2_detonate_q[0]
                        mv_c, _ = sim.occ_move_cost(sim.team_pos(2), goal)
                        if sim.scrolls > 0 and goal in sim.flying_targets(2):
                            base_mv = fm.mv_unocc_post if sim.has_bagua else fm.mv_unocc_pre
                            otm_sv = mv_c - base_mv if mv_c < 10**8 else 999
                            if otm_sv >= (24 if goal in fm.tile_scroll_boss else 48):
                                if sim.move_and_resolve(2, goal, fly=True):
                                    t2_detonate_q.popleft()
                                    any_prog = True
                                    continue
                        if mv_c < 10**8 and sim.can_afford_now(2, goal):
                            if sim.move_and_resolve(2, goal):
                                t2_detonate_q.popleft()
                                any_prog = True
                                continue
                            break
                        elif mv_c >= 10**8:
                            av_d = (base_avoid - turbo_set) | (turbo_set - {goal} - sim.occ)
                            _, stp = _fast_dijkstra_goals(
                                fm, sim.occ, sim.team_pos(2), {goal},
                                avoid=av_d, fresh_weight=guided_fw, occ_step_cost=8.0, allow_portals=True,
                            )
                            if not stp:
                                t2_detonate_q.popleft()
                                continue
                            ok, _ = _fast_step_along(sim, 2, stp, allow_mid_camp=False)
                            if not ok:
                                break
                            any_prog = True
                            if goal in sim.occ:
                                t2_detonate_q.popleft()
                        else:
                            break

            # PRIORITY 2: Active teams advance their queues.
            # Before Bagua, let T0 & T1 (Bagua teams!) eat daily food FIRST so Bagua completes by D14-D17,
            # while T2 uses surplus food (and bursts immediately once Bagua activates or while detonating!)
            tids_now = list(sim.unlocked_ids())
            if sim.has_bagua:
                run_order = ([2] if (2 in tids_now and not t2_detonating) else []) + [t for t in tids_now if t != 2] + ([2] if (2 in tids_now and t2_done_turbo) else [])
            else:
                run_order = [t for t in tids_now if t != 2] + ([2] if (2 in tids_now and not t2_detonating) else [])
            fw_now = _post_bagua_fw_fast(fm, sup_res=sup_res, prefer_high_exp=True, fresh_base=7.5) if sim.has_bagua else guided_fw
            av_now = (base_avoid | (turbo_set - sim.occ)) if sim.has_bagua else pave_avoid

            for tid in run_order:
                # Work-stealing post-Bagua!
                if sim.has_bagua and not t_queues.get(tid):
                    donors = [t for t in tids_now if len(t_queues.get(t, ())) >= 2 and (t != 2 or t2_done_turbo)]
                    if donors:
                        dt = mm.bfs_dist(sim.team_pos(tid), use_tp=True)
                        bs = min(
                            ((dt.get(t_queues[dn][i], 999), dn, t_queues[dn][i])
                             for dn in donors for i in range(1, len(t_queues[dn]))),
                            default=None,
                        )
                        if bs is not None:
                            _, dn, cid_s = bs
                            t_queues[dn].remove(cid_s)
                            t_queues.setdefault(tid, deque()).append(cid_s)
                            p_cache.pop(tid, None)

                for _b in range(20):
                    if (1 in sim.unlocked_ids() and not t1_assigned) or (2 in sim.unlocked_ids() and not t2_assigned):
                        any_prog = True
                        break
                    q_t = t_queues.get(tid)
                    if not q_t:
                        break
                    while q_t and q_t[0] in sim.occ:
                        q_t.popleft()
                        p_cache.pop(tid, None)
                    if not q_t:
                        break
                    goal = q_t[0]
                    cur = sim.team_pos(tid)
                    if goal == primary_pa and cur == primary_pa:
                        if _step_sp(tid, primary_pb, is_tp=True, portal_a=primary_pa):
                            q_t.popleft()
                            p_cache.pop(tid, None)
                            any_prog = True
                            continue
                        break
                    cp = p_cache.get(tid)
                    if cp is not None and cp[0] == goal and cp[1] and any(a == cur for a, _, _ in cp[1]):
                        steps = cp[1]
                    else:
                        _, steps = _fast_dijkstra_goals(
                            fm, sim.occ, cur, {goal},
                            avoid=av_now, fresh_weight=fw_now, occ_step_cost=9.5,
                            allow_portals=(goal != primary_pa),
                        )
                        p_cache[tid] = (goal, steps)
                    if not steps:
                        q_t.popleft()
                        continue
                    idx_s = 0
                    for si, (a_s, _, _) in enumerate(steps):
                        if a_s == cur:
                            idx_s = si
                            break
                    while idx_s < len(steps) and not steps[idx_s][2] and steps[idx_s][1] in sim.occ:
                        idx_s += 1
                    if idx_s >= len(steps):
                        q_t.popleft()
                        p_cache.pop(tid, None)
                        any_prog = True
                        continue
                    a, b, is_tp = steps[idx_s]
                    if is_tp:
                        ok = _step_sp(tid, b, is_tp=True, portal_a=a)
                    elif b == primary_pa and tt[b] == 305:
                        ok = _step_sp(tid, primary_pb, is_tp=True, portal_a=primary_pa)
                        if ok:
                            q_t.popleft()
                            p_cache.pop(tid, None)
                    elif idx_s + 1 < len(steps) and steps[idx_s + 1][2] and steps[idx_s + 1][0] == b:
                        ok = _step_sp(tid, steps[idx_s + 1][1], is_tp=True, portal_a=b)
                    else:
                        grabbed_c = False
                        for nb in fm.adj[cur]:
                            if nb in sim.occ or nb == b or nb in av_now:
                                continue
                            if nb in fm.camp_set and sim.day <= fm.s2_end and sim.can_afford_now(tid, nb):
                                if _step_sp(tid, nb):
                                    grabbed_c = True
                                    p_cache.pop(tid, None)
                                    break
                        ok = True if grabbed_c else _step_sp(tid, b)
                    if not ok:
                        break
                    any_prog = True
                    if goal in sim.occ and q_t and q_t[0] == goal:
                        q_t.popleft()
                        p_cache.pop(tid, None)
            if not any_prog:
                break

        # Spend spare food on high-EXP tiles once Bagua & Turbo Detonation are done and level < 190
        if sim.has_bagua and t2_done_turbo and sim.level < fm.max_daily_food_level:
            _lv1_high_exp_fill_fast(fm, sim, avoid_cur=(base_avoid | (turbo_set - sim.occ)), sup_res=sup_res)

        if sim.weekly_pool and len(sim.unlocked_ids()) == 2:
            if sim.exp < t2_req <= sim.exp + sum(sim.weekly_pool):
                anchor = _pick_t2_anchor_fast(fm, sim, mode="mainland", fallback=sim.current_team_id)
                sim.select_team(anchor)
        sim.end_day()

    if not sim.has_bagua:
        return None
    return name, family, sim


def _run_lv1_single_fast(
    fm: FastMap,
    *,
    name: str,
    family: str,
    cutoff_day: int,
    swift_plan: str,         # "sw0" | "sw1" | "both_sw01" | "both_sw10"
    t1_spawn_mode: str,      # "pre_portal" | "post_portal" | "immediate"
    t2_anchor_mode: str,     # "mainland" | "remote" | "active"
    early_tr_count: int,     # 0, 1, or 2
    early_wm_tr: bool,
    boss_first_island: bool,
    second_wing_t1: bool = False,
    post_bagua_turbo: str = "none",  # "none" | "wm_only" | "wm_plus_sup"
    s1_priority_w: float = 3.5,
) -> tuple[str, str, FastOpeningSim, FastOpeningSim, set[int], set[int]] | None:
    mm = fm.mm
    unlocks = _team_unlock_exp(mm)
    t1_req = unlocks[1][2] if len(unlocks) > 1 else 1900
    t2_req = unlocks[2][2] if len(unlocks) > 2 else 5900

    near_swifts = sorted(
        [(fm.d_start.get(w, 999), w, cnt) for w, cnt in mm.swift_towers
         if fm.comp_of[w] == fm.start_comp and fm.d_start.get(w, 999) <= 10]
    )
    if not near_swifts:
        return None

    if swift_plan == "sw0":
        sw_seq = [near_swifts[0][1]]
    elif swift_plan == "sw1" and len(near_swifts) >= 2:
        sw_seq = [near_swifts[1][1]]
    elif swift_plan == "both_sw01" and len(near_swifts) >= 2:
        sw_seq = [near_swifts[0][1], near_swifts[1][1]]
    elif swift_plan == "both_sw10" and len(near_swifts) >= 2:
        sw_seq = [near_swifts[1][1], near_swifts[0][1]]
    else:
        return None

    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    supply_wt_set = {w for w, _ in mm.supply_towers}
    wm_wt_set = {w for w, _ in mm.wm_towers}
    sup_res = set(mm.supply_reserved_tiles) - set(mm.badges) - set(mm.camps)

    # Sort trainings in start_comp by distance from start
    start_trs = sorted(
        [t for t in mm.trainings if fm.comp_of[t] == fm.start_comp],
        key=lambda u: (fm.d_start.get(u, 999), u),
    )
    chosen_trs: list[int] = start_trs[:early_tr_count] if early_tr_count > 0 else []
    nearest_wm_for_tr: int | None = None
    if early_wm_tr and start_trs and mm.wm_towers:
        tr0 = start_trs[0]
        if tr0 not in chosen_trs:
            chosen_trs = [tr0]
        dtr = mm.bfs_dist(tr0, use_tp=False)
        nearest_wm_for_tr = min(
            (w for w, _ in mm.wm_towers if fm.comp_of[w] == fm.start_comp),
            key=lambda w: (dtr.get(w, 999), w),
            default=None,
        )

    allowed_trs = set(chosen_trs)
    allowed_wms = {nearest_wm_for_tr} if (early_wm_tr and nearest_wm_for_tr is not None) else set()
    protected_hard = (
        non_badge_bosses
        | (set(mm.trainings) - allowed_trs)
        | (wm_wt_set - allowed_wms)
        | supply_wt_set
    )
    early_m = {u for u in mm.merchants if fm.d_start.get(u, 999) <= 4}
    pre_avoid = protected_hard | early_m

    # Primary portal closest to the LAST Swift tower in `sw_seq`
    last_sw = sw_seq[-1]
    d_lsw = mm.bfs_dist(last_sw, use_tp=False)
    inter_start = [
        (a, b) if fm.comp_of[a] == fm.start_comp else (b, a)
        for a, b in mm.inter_portals
    ]
    primary_pa, primary_pb = min(inter_start, key=lambda ab: d_lsw.get(ab[0], 999))
    rem_comp = fm.comp_of[primary_pb]

    # Secondary Swift tower (if single-Swift plan & second_wing_t1=True, T1 can grab 2nd Swift or West wing!)
    other_sw = next((w for _, w, _ in near_swifts if w not in sw_seq), None)

    lam = fm.marginal_ev
    tt = fm.tile_type
    pc = fm.post_cost
    te = fm.tile_exp
    pt = fm.pre_tax

    def lv1_fw(v: int) -> float:
        if v == fm.start_tile:
            return 0.0
        t = tt[v]
        if t == 306:
            return 0.25
        if t == 302:
            return 6.0   # 50f for +30 EXP = best Lv1 progression step!
        if t == 303:
            return 20.0  # +40 EXP vs +35 on L1!
        if t == 305:
            return 10.0
        evl = max(0.0, pc[v] - te[v] / lam)
        sp = 24.0 if v in sup_res else 0.0
        return max(1.0, float(pt[v]) + 0.85 * evl + sp - 0.14 * te[v])

    st = solve_fast_steiner(
        mm, mm.badges, [],
        avoid=pre_avoid,
        weight_tag=f"lv1_fw_{len(allowed_trs)}_{len(allowed_wms)}",
        node_weight_fn=lv1_fw,
        allow_portals=True, corridor_slack=3,
    )
    tree_nodes = st["tree_nodes"] if st is not None else set()

    def guided_fw(v: int) -> float:
        return lv1_fw(v) * (0.55 if v in tree_nodes else 1.0)

    rem_badges_island = [b for b in mm.badges if fm.comp_of[b] == rem_comp]
    rem_badges_main = [b for b in mm.badges if fm.comp_of[b] == fm.start_comp]

    # Build island sequence from primary_pb (optionally grabbing near island camp & Lv3 Bosses FIRST!)
    d_pb = mm.bfs_dist(primary_pb, use_tp=False)
    island_camps = sorted([c for c in mm.camps if fm.comp_of[c] == rem_comp], key=lambda c: d_pb.get(c, 999))
    island_seq: list[int] = []
    if island_camps and d_pb.get(island_camps[0], 999) <= 12:
        island_seq.append(island_camps[0])
    cur_i = island_seq[-1] if island_seq else primary_pb
    left_ib = list(rem_badges_island)
    while left_ib:
        d_ci = mm.bfs_dist(cur_i, use_tp=False)
        if boss_first_island:
            nxt = min(left_ib, key=lambda b: (0 if b in mm.badge_bosses else 1, d_ci.get(b, 999), b))
        else:
            nxt = min(left_ib, key=lambda b: (d_ci.get(b, 999), b))
        island_seq.append(nxt)
        cur_i = nxt
        left_ib.remove(nxt)

    sim = FastOpeningSim(fm)
    t_queues: dict[int, deque[int]] = {0: deque(sw_seq + [primary_pa] + island_seq)}
    t1_assigned = False
    t2_assigned = False

    def _assign_new_team(new_tid: int) -> None:
        occ = sim.occ
        pos = sim.team_pos(new_tid)
        comp = fm.comp_of[pos]
        uncl_main = [b for b in rem_badges_main if b not in occ]

        if new_tid == 1:
            if comp == fm.start_comp:
                seq: list[int] = []
                dpos = mm.bfs_dist(pos, use_tp=False)
                # Option: if second_wing_t1 and other_sw is close enough (<= 14 steps), grab 2nd Swift tower!
                if second_wing_t1 and other_sw is not None and other_sw not in occ and dpos.get(other_sw, 999) <= 14:
                    seq.append(other_sw)
                    dpos = mm.bfs_dist(other_sw, use_tp=False)
                near_mc = sorted(
                    [c for c in mm.camps if fm.comp_of[c] == fm.start_comp and c not in occ],
                    key=lambda c: dpos.get(c, 999),
                )
                if early_wm_tr and nearest_wm_for_tr is not None and chosen_trs:
                    if near_mc and dpos.get(near_mc[0], 999) <= 18:
                        seq.append(near_mc[0])
                    seq.append(nearest_wm_for_tr)
                    seq.append(chosen_trs[0])
                elif chosen_trs:
                    if near_mc and dpos.get(near_mc[0], 999) <= 18:
                        seq.append(near_mc[0])
                    # Insert nearest Training first!
                    tr0 = min(chosen_trs, key=lambda u: dpos.get(u, 999))
                    seq.append(tr0)
                elif near_mc and dpos.get(near_mc[0], 999) <= 18:
                    seq.append(near_mc[0])

                cur = seq[-1] if seq else pos
                left_mb = [b for b in uncl_main if b not in seq]
                while left_mb:
                    dc = mm.bfs_dist(cur, use_tp=False)
                    nxt = min(left_mb, key=lambda b: (dc.get(b, 999), b))
                    seq.append(nxt)
                    cur = nxt
                    left_mb.remove(nxt)
                t_queues[1] = deque(seq)
            else:
                # T1 spawned on island! Split island cleanly without backtracking!
                t0_rem = [u for u in t_queues[0] if u not in occ]
                if len(t0_rem) >= 2:
                    # Send T0 to closest half, T1 to farthest half + return portal -> mainland badges!
                    mid = max(1, len(t0_rem) // 2)
                    t_queues[0] = deque(t0_rem[:mid])
                    seq = list(t0_rem[mid:])
                else:
                    seq = []
                cur = seq[-1] if seq else pos
                left_mb = list(uncl_main)
                while left_mb:
                    dc = mm.bfs_dist(cur, use_tp=True)
                    nxt = min(left_mb, key=lambda b: (dc.get(b, 999), b))
                    seq.append(nxt)
                    cur = nxt
                    left_mb.remove(nxt)
                t_queues[1] = deque(seq)

        elif new_tid == 2:
            # CRITICAL LOW-OTM DESIGN: DO NOT scramble T0 & T1's active forward corridors!
            # Instead, keep each existing team's CURRENT next goal (zero backtrack!), and assign T2
            # the farthest remaining badges/trainings that are closest to T2's spawn tile!
            rem_b = [b for b in mm.badges if b not in occ]
            if not rem_b:
                t_queues[2] = deque()
                return
            # Find which team T2 spawned on (`anchor_pos == pos`) and steal its remaining tail goals!
            seq2: list[int] = []
            # If 2nd Training requested and still untouched, assign to T2!
            for tr in chosen_trs:
                if tr not in occ and all(tr not in q for q in t_queues.values()):
                    seq2.append(tr)
            # Split remaining badges cleanly: keep T0's & T1's immediate next 1-2 goals, give T2 the rest!
            kept: set[int] = set()
            for ot in (0, 1):
                q_ot = [u for u in t_queues.get(ot, ()) if u not in occ]
                if not q_ot:
                    t_queues[ot] = deque()
                    continue
                # If this team is on the SAME tile as T2, split its remaining queue in half!
                if sim.team_pos(ot) == pos and len(q_ot) >= 2:
                    # Keep the closest goal for `ot`, give the rest (or alternate branch) to T2!
                    t_queues[ot] = deque(q_ot[:1])
                    kept.add(q_ot[0])
                else:
                    # Keep at most 2 closest goals for `ot`
                    t_queues[ot] = deque(q_ot[:2])
                    kept.update(q_ot[:2])
            unassigned_b = [b for b in rem_b if b not in kept and b not in seq2]
            cur = seq2[-1] if seq2 else pos
            while unassigned_b:
                dc = mm.bfs_dist(cur, use_tp=True)
                nxt = min(unassigned_b, key=lambda b: (dc.get(b, 999), b))
                seq2.append(nxt)
                cur = nxt
                unassigned_b.remove(nxt)
            # If seq2 is still empty, steal the LAST goal from whichever team has >= 2 goals
            if not seq2:
                for ot in (1, 0):
                    if len(t_queues.get(ot, ())) >= 2:
                        seq2.append(t_queues[ot].pop())
                        break
            t_queues[2] = deque(seq2)

    def _step_spawn(
        tid: int,
        target: int,
        *,
        is_tp: bool = False,
        portal_a: int | None = None,
    ) -> bool:
        n_t = len(sim.unlocked_ids())
        if is_tp and portal_a is not None:
            if n_t == 1 and t1_spawn_mode == "pre_portal":
                if sim.exp < t1_req <= sim.exp + sum(sim.weekly_pool):
                    _claim_weekly_to_thresh_fast(sim, target_exp=t1_req, anchor_tid=tid)
            ok = sim.fixed_teleport(tid, portal_a)
            if ok and len(sim.unlocked_ids()) == 1 and t1_spawn_mode == "post_portal":
                if sim.exp < t1_req <= sim.exp + sum(sim.weekly_pool):
                    _claim_weekly_to_thresh_fast(sim, target_exp=t1_req, anchor_tid=tid)
            return ok

        if n_t == 2 and sim.exp < t2_req and sim.exp + sum(sim.weekly_pool) >= t2_req:
            anchor = _pick_t2_anchor_fast(fm, sim, mode=t2_anchor_mode, fallback=tid)
            _claim_weekly_to_thresh_fast(sim, target_exp=t2_req, anchor_tid=anchor)

        if not sim.can_afford_now(tid, target):
            return False
        ok = sim.move_and_resolve(tid, target)
        if ok and len(sim.unlocked_ids()) == 1 and t1_spawn_mode == "immediate":
            if sim.exp < t1_req <= sim.exp + sum(sim.weekly_pool):
                _claim_weekly_to_thresh_fast(sim, target_exp=t1_req, anchor_tid=tid)
        return ok

    # Pre-Bagua Loop (Days 1..18) with path caching & burst-per-team execution (eliminates leapfrogging!)
    max_pre_d = min(cutoff_day - 2, 18)
    lv1_path_cache: dict[int, tuple[int, list[tuple[int, int, bool]]]] = {}

    while sim.day <= max_pre_d and not sim.has_bagua:
        if sim.weekly_pool:
            n_t = len(sim.unlocked_ids())
            next_thr = t1_req if n_t == 1 else (t2_req if n_t == 2 else 10**9)
            while sim.weekly_pool:
                sm = min(sim.weekly_pool)
                if sim.exp + sm < next_thr:
                    sim.claim_weekly_item(sm)
                else:
                    break

        for _round in range(4):
            if sim.has_bagua:
                break
            if 1 in sim.unlocked_ids() and not t1_assigned:
                t1_assigned = True
                _assign_new_team(1)
                lv1_path_cache.clear()
            if 2 in sim.unlocked_ids() and not t2_assigned:
                t2_assigned = True
                _assign_new_team(2)
                lv1_path_cache.clear()

            occ = sim.occ
            tids = sim.unlocked_ids()
            for tid in tids:
                if tid not in t_queues:
                    t_queues[tid] = deque()
                while t_queues[tid] and t_queues[tid][0] in occ:
                    t_queues[tid].popleft()
                    lv1_path_cache.pop(tid, None)

            uncl_b = [b for b in mm.badges if b not in occ]
            if not uncl_b:
                break
            for tid in tids:
                if not t_queues[tid]:
                    busy = max(tids, key=lambda t: len(t_queues[t]))
                    if len(t_queues[busy]) >= 2:
                        t_queues[tid].append(t_queues[busy].pop())
                        lv1_path_cache.pop(tid, None)

            active = [
                t for t in tids
                if t_queues[t] and (sim.team_ap_avail(t) > 0 or tt[t_queues[t][0]] in (305, 306, 901))
            ]
            if not active:
                break

            def _pk(t: int) -> tuple:
                g = t_queues[t][0]
                turbo = 0 if (g in allowed_trs or g in allowed_wms or g in mm.badge_bosses) else 1
                return (turbo, -len(t_queues[t]), -sim.team_ap_avail(t), t)

            active.sort(key=_pk)
            any_prog = False
            for tid in active:
                for _burst in range(25):
                    if sim.has_bagua:
                        break
                    # Break immediately if a brand-new team just unlocked so it can join THIS day!
                    if (1 in sim.unlocked_ids() and not t1_assigned) or (2 in sim.unlocked_ids() and not t2_assigned):
                        any_prog = True
                        break
                    while t_queues[tid] and t_queues[tid][0] in sim.occ:
                        t_queues[tid].popleft()
                        lv1_path_cache.pop(tid, None)
                    if not t_queues[tid]:
                        break
                    goal = t_queues[tid][0]
                    cur = sim.team_pos(tid)
                    if goal == primary_pa and cur == primary_pa:
                        if _step_spawn(tid, primary_pb, is_tp=True, portal_a=primary_pa):
                            t_queues[tid].popleft()
                            lv1_path_cache.pop(tid, None)
                            any_prog = True
                            continue
                        break

                    cp = lv1_path_cache.get(tid)
                    if cp is not None and cp[0] == goal and cp[1] and any(a == cur for a, _, _ in cp[1]):
                        steps = cp[1]
                    else:
                        _, steps = _fast_dijkstra_goals(
                            fm, sim.occ, cur, {goal},
                            avoid=pre_avoid, fresh_weight=guided_fw, occ_step_cost=10.5,
                            allow_portals=(goal != primary_pa),
                        )
                        lv1_path_cache[tid] = (goal, steps)
                    if not steps:
                        break

                    # Find starting index in cached path
                    idx_s = 0
                    for si, (a_s, _, _) in enumerate(steps):
                        if a_s == cur:
                            idx_s = si
                            break
                    while idx_s < len(steps) and not steps[idx_s][2] and steps[idx_s][1] in sim.occ:
                        idx_s += 1
                    if idx_s >= len(steps):
                        t_queues[tid].popleft()
                        lv1_path_cache.pop(tid, None)
                        any_prog = True
                        continue

                    a, b, is_tp = steps[idx_s]
                    if is_tp:
                        ok = _step_spawn(tid, b, is_tp=True, portal_a=a)
                    elif b == primary_pa and tt[b] == 305:
                        ok = _step_spawn(tid, primary_pb, is_tp=True, portal_a=primary_pa)
                        if ok:
                            t_queues[tid].popleft()
                            lv1_path_cache.pop(tid, None)
                    elif idx_s + 1 < len(steps) and steps[idx_s + 1][2] and steps[idx_s + 1][0] == b:
                        ok = _step_spawn(tid, steps[idx_s + 1][1], is_tp=True, portal_a=b)
                    else:
                        grabbed_side = False
                        for nb in fm.adj[cur]:
                            if nb in sim.occ or nb == b or nb in pre_avoid:
                                continue
                            if nb in fm.camp_set and sim.day <= fm.s1_end and sim.can_afford_now(tid, nb):
                                if _step_spawn(tid, nb):
                                    grabbed_side = True
                                    lv1_path_cache.pop(tid, None)
                                    break
                        ok = True if grabbed_side else _step_spawn(tid, b)

                    if not ok:
                        break
                    any_prog = True
                    if goal in sim.occ and t_queues[tid] and t_queues[tid][0] == goal:
                        t_queues[tid].popleft()
                        lv1_path_cache.pop(tid, None)
            if not any_prog:
                break

        if sim.has_bagua:
            break

        if sim.weekly_pool and len(sim.unlocked_ids()) == 2:
            if sim.exp < t2_req <= sim.exp + sum(sim.weekly_pool):
                anchor = _pick_t2_anchor_fast(fm, sim, mode=t2_anchor_mode, fallback=sim.current_team_id)
                sim.select_team(anchor)
        sim.end_day()

    if not sim.has_bagua:
        return None

    post_avoid = (
        non_badge_bosses
        | (set(mm.trainings) - (sim.occ & set(mm.trainings)))
        | (wm_wt_set - (sim.occ & wm_wt_set))
        | supply_wt_set
    )
    for tr in chosen_trs:
        if tr not in sim.occ and sim.level < fm.max_daily_food_level - 10:
            dtr = mm.bfs_dist(tr, use_tp=True)
            bt = min(sim.unlocked_ids(), key=lambda t: dtr.get(sim.team_pos(t), 999))
            if dtr.get(sim.team_pos(bt), 999) <= 14:
                fw_tr = _post_bagua_fw_fast(fm, sup_res=sup_res, prefer_high_exp=True)
                for _ in range(18):
                    if tr in sim.occ or sim.day >= cutoff_day:
                        break
                    _, steps = _fast_dijkstra_goals(
                        fm, sim.occ, sim.team_pos(bt), {tr},
                        avoid=post_avoid - {tr}, fresh_weight=fw_tr, occ_step_cost=8.0,
                    )
                    if not steps:
                        break
                    ok, _ = _fast_step_along(sim, bt, steps, allow_mid_camp=True, camp_deadline=fm.s2_end)
                    if not ok:
                        if sim.day < cutoff_day:
                            sim.end_day()
                        else:
                            break
    post_avoid = (
        non_badge_bosses
        | (set(mm.trainings) - (sim.occ & set(mm.trainings)))
        | (wm_wt_set - (sim.occ & wm_wt_set))
        | supply_wt_set
    )

    if post_bagua_turbo != "none":
        fin, pav = _run_lv1_pave_and_detonate_turbo(
            fm, sim,
            cutoff_day=cutoff_day,
            stack_supply=(post_bagua_turbo == "wm_plus_sup"),
            sup_res=sup_res,
            avoid_base=post_avoid,
        )
        return name, family, fin, sim, pav, sup_res

    # Return `(name, family, quick_fin, post_bagua_sim, post_avoid, sup_res)` so Stage-1 uses fast 0-ILS and Stage-2 runs deep ILS!
    fin = _optimize_post_bagua_camps_ils(
        fm, sim,
        cutoff_day=cutoff_day,
        avoid_hard=post_avoid,
        sup_res=sup_res,
        s1_priority_w=s1_priority_w,
        otm_mult=1.15,
        prefer_high_exp=True,
        fill_to_lv190=True,
        ils_iters=0,
    )
    return name, family, fin, sim, post_avoid, sup_res


def generate_lv1_openings(
    mm: MapModel,
    *,
    cutoff_day: int | None = None,
    max_return: int = 12,
    include_early_tr: bool = True,
    include_early_wm: bool = True,
    time_budget_s: float = 45.0,
) -> list[OpeningCandidate]:
    """Blazingly fast, 100% map-agnostic, strictly v4-verified Lv1 0-Buy Day 1..25 frontier."""
    t0 = time.perf_counter()
    cut = int(cutoff_day if cutoff_day is not None else (mm.s2_end + 1))
    fm = FastMap(mm)

    configs: list[dict[str, Any]] = []
    # Family 1: Pure Deferred-Buff (ALL 4 WM/Supply towers, Lv5/Lv6 Bosses, and Trainings 100% preserved!)
    for sw_p in ("sw0", "sw1", "both_sw01", "both_sw10"):
        for t1_m in ("pre_portal", "post_portal", "immediate"):
            for t2_m in ("mainland", "active", "remote"):
                for bf in (True, False):
                    if sw_p.startswith("both_") and t1_m != "immediate":
                        continue
                    configs.append(dict(
                        name=f"lv1_pure_{sw_p}_{t1_m}_{t2_m}_{'bf' if bf else 'std'}",
                        family="lv1_pure_deferred",
                        swift_plan=sw_p, t1_spawn_mode=t1_m, t2_anchor_mode=t2_m,
                        early_tr_count=0, early_wm_tr=False, boss_first_island=bf,
                    ))
                    if not sw_p.startswith("both_") and t1_m == "pre_portal" and t2_m == "mainland":
                        configs.append(dict(
                            name=f"lv1_pure_{sw_p}_sw2t1_{'bf' if bf else 'std'}",
                            family="lv1_pure_deferred",
                            swift_plan=sw_p, t1_spawn_mode=t1_m, t2_anchor_mode=t2_m,
                            early_tr_count=0, early_wm_tr=False, boss_first_island=bf,
                            second_wing_t1=True,
                        ))

    # Family 2: Early 1-Training Rush (`901`: +520 EXP, 0 AP!)
    if include_early_tr:
        for tr_c, fam_tag in [(1, "lv1_early_1tr"), (2, "lv1_early_2tr")]:
            for sw_p in ("sw0", "sw1", "both_sw01", "both_sw10"):
                for t1_m in ("pre_portal", "post_portal", "immediate"):
                    for t2_m in ("mainland", "active"):
                        for bf in (True, False):
                            if sw_p.startswith("both_") and t1_m != "immediate":
                                continue
                            if tr_c == 2 and t1_m == "post_portal":
                                continue
                            configs.append(dict(
                                name=f"lv1_{tr_c}tr_{sw_p}_{t1_m}_{t2_m}_{'bf' if bf else 'std'}",
                                family=fam_tag,
                                swift_plan=sw_p, t1_spawn_mode=t1_m, t2_anchor_mode=t2_m,
                                early_tr_count=tr_c, early_wm_tr=False, boss_first_island=bf,
                            ))

    # Family 3: Early 1-WM + Training Combo (+728 EXP with ZERO WM loss on Training!)
    if include_early_wm:
        for sw_p in ("sw0", "sw1", "both_sw01", "both_sw10"):
            for t1_m in ("pre_portal", "immediate"):
                for t2_m in ("mainland", "active"):
                    for bf in (True, False):
                        if sw_p.startswith("both_") and t1_m != "immediate":
                            continue
                        configs.append(dict(
                            name=f"lv1_wmtr_{sw_p}_{t1_m}_{t2_m}_{'bf' if bf else 'std'}",
                            family="lv1_early_1wm_tr",
                            swift_plan=sw_p, t1_spawn_mode=t1_m, t2_anchor_mode=t2_m,
                            early_tr_count=1, early_wm_tr=True, boss_first_island=bf,
                        ))

    # Family 4: Post-Bagua Buffed Boss + Training Turbo (Lv1 Rollover Food Breakthrough!)
    # Keeps pre-Bagua tight (<=145 occ, Bagua D14-D16) then stacks WM (+Supply) on mainland
    # Lv6/Lv5 Bosses + 901 Trainings on Days 15-22 -> ZERO forgone WM, Lv190 by D20-D23 -> RollProj 146,300-147,300+!
    if include_early_wm:
        for turbo_m in ("wm_plus_sup", "wm_only"):
            for sw_p in ("sw0", "sw1", "both_sw01", "both_sw10"):
                for t1_m in ("post_portal", "pre_portal", "immediate"):
                    if sw_p.startswith("both_") and t1_m != "immediate":
                        continue
                    for bf in (True, False):
                        configs.append(dict(
                            name=f"lv1_turbo_{turbo_m}_{sw_p}_{t1_m}_{'bf' if bf else 'std'}",
                            family="lv1_buffed_boss_tr_turbo",
                            swift_plan=sw_p, t1_spawn_mode=t1_m, t2_anchor_mode="mainland",
                            early_tr_count=0, early_wm_tr=False, boss_first_island=bf,
                            post_bagua_turbo=turbo_m,
                        ))
                        # Also test 1 early Training + post-Bagua buffed boss turbo!
                        if include_early_tr and bf and t1_m in ("pre_portal", "immediate"):
                            configs.append(dict(
                                name=f"lv1_turbo1tr_{turbo_m}_{sw_p}_{t1_m}",
                                family="lv1_buffed_boss_tr_turbo",
                                swift_plan=sw_p, t1_spawn_mode=t1_m, t2_anchor_mode="mainland",
                                early_tr_count=1, early_wm_tr=False, boss_first_island=True,
                                post_bagua_turbo=turbo_m,
                            ))

    # Interleave configs across families so EVERY family gets evaluated fairly within time_budget_s!
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cfg in configs:
        by_fam[cfg["family"]].append(cfg)
    interleaved: list[dict[str, Any]] = []
    fam_lists = list(by_fam.values())
    max_len = max((len(x) for x in fam_lists), default=0)
    for i in range(max_len):
        for fl in fam_lists:
            if i < len(fl):
                interleaved.append(fl[i])

    fast_pool: list[tuple[float, str, str, FastOpeningSim]] = []
    elite_raw: list[tuple[float, str, str, FastOpeningSim, set[int], set[int]]] = []

    # Priority 0: Concurrent Early Pave-Then-Detonate Super-Cluster Turbo (Lv1 Rollover Food Breakthrough!)
    if include_early_wm:
        for sw_p in ("sw0", "sw1", "both_sw10"):
            for st_sup in (True, False):
                for tr0 in (True, False):
                    if time.perf_counter() - t0 > time_budget_s * 0.30:
                        break
                    cname = f"lv1_esr_{sw_p}_{'supwm' if st_sup else 'wm'}_{'tr0' if tr0 else 'notr0'}"
                    res_esr = _run_lv1_early_super_rush_fast(
                        fm, name=cname, family="lv1_concurrent_super_turbo",
                        cutoff_day=cut, swift_plan=sw_p, stack_supply=st_sup, take_tr0_early=tr0,
                    )
                    if res_esr is not None:
                        _, fam_e, fsim_e = res_esr
                        sc_e = _fast_score_estimate(fm, fsim_e, is_lv1=True)
                        fast_pool.append((sc_e, cname, fam_e, fsim_e))

    for cfg in interleaved:
        if time.perf_counter() - t0 > time_budget_s * 0.68:
            break
        res = _run_lv1_single_fast(fm, cutoff_day=cut, **cfg)
        if res is None:
            continue
        cname, fam, fsim, bsim, pav, sres = res
        sc = _fast_score_estimate(fm, fsim, is_lv1=True)
        fast_pool.append((sc, cname, fam, fsim))
        if cfg.get("post_bagua_turbo", "none") == "none":
            elite_raw.append((sc, cname, fam, bsim, pav, sres))

    # Stage 2: Deep Camp + Lv190 ILS on top 2 per non-turbo family!
    to_polish: list[tuple[float, str, str, FastOpeningSim, set[int], set[int]]] = []
    for fam in ("lv1_pure_deferred", "lv1_early_1tr", "lv1_early_1wm_tr", "lv1_early_2tr"):
        sub = sorted([x for x in elite_raw if x[2] == fam], key=lambda x: -x[0])
        to_polish.extend(sub[:2])
    for _, cname, fam, bsim, pav, sres in to_polish:
        if time.perf_counter() - t0 > time_budget_s * 0.85:
            break
        fin2 = _optimize_post_bagua_camps_ils(
            fm, bsim,
            cutoff_day=cut,
            avoid_hard=pav,
            sup_res=sres,
            s1_priority_w=3.5,
            otm_mult=1.25,
            fresh_base=7.0,
            prefer_high_exp=True,
            fill_to_lv190=True,
            ils_iters=25,
        )
        sc2 = _fast_score_estimate(fm, fin2, is_lv1=True)
        fast_pool.append((sc2, f"{cname}_ils", fam, fin2))

    # Select top diverse candidates from each family for strict RulesEngine verification!
    to_verify: dict[str, tuple[str, str, FastOpeningSim]] = {}
    for fam in ("lv1_concurrent_super_turbo", "lv1_buffed_boss_tr_turbo", "lv1_pure_deferred", "lv1_early_1tr", "lv1_early_1wm_tr", "lv1_early_2tr"):
        sub = [x for x in fast_pool if x[2] == fam]
        if not sub:
            continue
        for key_fn, take in [
            (lambda x: -x[0], 3),
            (lambda x: (-x[3].exp, x[3].total_otm), 2),
            (lambda x: (-x[3].camp_food, x[3].total_otm), 2),
            (lambda x: (x[3].total_otm, -x[0]), 1),
        ]:
            for item in sorted(sub, key=key_fn)[:take]:
                to_verify[item[1]] = (item[1], item[2], item[3])

    verified: list[OpeningCandidate] = []
    for cname, fam, fsim in to_verify.values():
        try:
            metrics, live_sim = verify_prefix_route(
                mm, fsim.lines,
                expected_cutoff_day=cut,
                expected_purchase_exp=0,
                build_sim=True,
            )
        except Exception:
            continue
        verified.append(OpeningCandidate(
            name=cname,
            family=fam,
            mode="lv1",
            cutoff_day=cut,
            sim=live_sim,
            metrics=metrics,
            lines=list(fsim.lines),
        ))

    def lv1_pareto_key(c: OpeningCandidate) -> tuple:
        m = c.metrics
        return (
            -m["food_equiv_score"],
            -m["rollover_food_projected"],
            -m["camp_food"],
            m["otm_total"],
            m["bagua_day"] or 99,
        )

    return _select_pareto_diverse(verified, max_return=max_return, key_dims_fn=lv1_pareto_key)


# =============================================================================
# 9. EXPORT & CLI RUNNER
# =============================================================================

def export_openings(
    candidates: list[OpeningCandidate],
    out_dir: Path,
    *,
    tag: str,
) -> Path:
    """Save verified opening prefixes as clean `.txt` files + summary `.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale files with this tag prefix so directory stays crisp and current
    for old in out_dir.glob(f"{tag}_*.txt"):
        old.unlink()
    summary_rows: list[dict[str, Any]] = []
    for rank, cand in enumerate(candidates, 1):
        fname = f"{tag}_{rank:02d}_{cand.name}.txt"
        fpath = out_dir / fname
        fpath.write_text("\n".join(cand.lines) + "\n", encoding="utf-8")
        summary_rows.append({
            "rank": rank,
            "file": fname,
            "name": cand.name,
            "family": cand.family,
            "mode": cand.mode,
            "cutoff_day": cand.cutoff_day,
            "metrics": cand.metrics,
        })
    summary_path = out_dir / f"{tag}_summary.json"
    summary_path.write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_path


def run_frontier_suite(
    *,
    season_id: int = 25,
    start_grid_override: int | None = None,
    starting_food: int | None = None,
    out_dir: Path | None = None,
    max_return: int = 12,
    time_budget_per_mode: float = 45.0,
) -> dict[str, Any]:
    """Run BOTH Lv190 and Lv1 0-Buy Pareto frontier searches under StrictZeroSeedGuard."""
    target_dir = (out_dir or (ROOT / "results" / "s25_mega_swarm" / "openings")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    with StrictZeroSeedGuard(target_dir):
        t0 = time.perf_counter()
        mm190 = MapModel(
            season_id, 19000,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
        )
        lv190_cands = generate_lv190_openings(
            mm190, max_return=max_return, time_budget_s=time_budget_per_mode,
        )
        t_190 = time.perf_counter() - t0
        p190 = export_openings(lv190_cands, target_dir, tag="lv190")

        t1 = time.perf_counter()
        mm1 = MapModel(
            season_id, 0,
            start_grid_override=start_grid_override,
            starting_food=starting_food,
        )
        lv1_cands = generate_lv1_openings(
            mm1, max_return=max_return, time_budget_s=time_budget_per_mode,
        )
        t_1 = time.perf_counter() - t1
        p1 = export_openings(lv1_cands, target_dir, tag="lv1")

    return {
        "lv190_count": len(lv190_cands),
        "lv190_elapsed_s": round(t_190, 2),
        "lv190_summary": str(p190),
        "lv190": lv190_cands,
        "lv1_count": len(lv1_cands),
        "lv1_elapsed_s": round(t_1, 2),
        "lv1_summary": str(p1),
        "lv1": lv1_cands,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Map-Agnostic Zero-Seed v4 Pareto Opening Frontier")
    parser.add_argument("--season", type=int, default=25)
    parser.add_argument("--start-grid", type=int, default=None)
    parser.add_argument("--starting-food", type=int, default=6800)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "s25_mega_swarm" / "openings")
    parser.add_argument("--max-return", type=int, default=12)
    parser.add_argument("--budget", type=float, default=45.0)
    args = parser.parse_args()

    res = run_frontier_suite(
        season_id=args.season,
        start_grid_override=args.start_grid,
        starting_food=args.starting_food,
        out_dir=args.out_dir,
        max_return=args.max_return,
        time_budget_per_mode=args.budget,
    )
    print(f"\n=== Lv190 Frontier ({res['lv190_count']} candidates, {res['lv190_elapsed_s']}s) ===")
    for i, c in enumerate(res["lv190"], 1):
        m = c.metrics
        print(
            f"  #{i:2d} [{c.family:16s}] {c.name:44s} | "
            f"Bagua=D{m['bagua_day']} PreOcc={m['pre_bagua_occupies']:3d} Tax={m['pre_bagua_tax_paid']:4d} | "
            f"Camps={m['stage1_camps']}S1+{m['stage2_camps']}S2={m['camp_food']:4d} | "
            f"OTM={m['otm_total']:4d} EVL={m['ev_loss']:6.1f} WM={m['war_merit_bonus']:3d} | "
            f"Pres={int(m['all_strategic_preserved'])} SupTch={m['touched_supply_chain_tiles']} | "
            f"Score={m['food_equiv_score']:.1f}"
        )
    print(f"\n=== Lv1 0-Buy Frontier ({res['lv1_count']} candidates, {res['lv1_elapsed_s']}s) ===")
    for i, c in enumerate(res["lv1"], 1):
        m = c.metrics
        print(
            f"  #{i:2d} [{c.family:17s}] {c.name:42s} | "
            f"Lv={m['level']:3d} RollProj={m['rollover_food_projected']:6d} | "
            f"Bagua=D{m['bagua_day']} PreOcc={m['pre_bagua_occupies']:3d} | "
            f"Camps={m['stage1_camps']}S1+{m['stage2_camps']}S2={m['camp_food']:4d} | "
            f"OTM={m['otm_total']:4d} WM={m['war_merit_bonus']:3d} ForgWM={m['forgone_wm_exp']:3d} | "
            f"Raw={m['raw_lv1_score']:.0f} Score={m['food_equiv_score']:.1f}"
        )
