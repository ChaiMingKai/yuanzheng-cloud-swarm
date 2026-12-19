"""Exact v4 Map-Agnostic Lv1 (0-Buy) Days 1-25 Progression, Rollover & Camp Beam/DP Search.

100% map-agnostic and strict zero-seed:
  - Zero hardcoded season/map tile IDs anywhere in this module.
  - Never reads, copies, or seeds from any saved or human route.
  - Every action is strictly executed and verified against `make_season_engine`
    (`2026-12-15-v4-live-verified`, `allow_gaps=False`).

Core Multi-Stage Architecture:
  1. `ProgressionOracle`: Dynamically extracts daily-food thresholds, patrol-grid
     thresholds, team-unlock thresholds, weekly refresh days, and camp stage cliffs
     from `MapModel`, and computes exact/capture-aware `projected_rollover_97`,
     `cumulative_score`, and `coupled_97d_score`.
  2. Phase 1 (`_search_phase1_to_t1_unlock`): Exact micro-beam over Days 1..T1-unlock
     exploiting nearby Swift Watchtowers (`304`, 1-Swift & 2-Swift chains at raw 0 AP),
     exact `PATROL` vs `302` Merchant timing, `Lv5`/`Lv10`/`Lv15` tier crossings, and
     strategic `Lv20 -> T1` birth placement (pre-portal C0 hub, post-portal remote hub,
     corridor fork, and full-AP leapfrog relay).
  3. Phase 2 (`_search_phase2_to_bagua`): Portal-contracted Steiner-backbone + live-chord
     multi-team day beam from T1-unlock to Bagua completion (`D13-D16`), jointly
     optimizing Stage-1 (`300f`) Camp capture, `Lv30`/`Lv45`/`Lv70`/`Lv100` rollover
     tier sniping, and explicit `SELECT_TEAM` + tile control at `Lv60 -> T2` birth.
  4. Phase 3 (`_search_phase3_to_horizon`): Multi-regime post-Bagua sector & super-target
     beam through Day `target_day` (default D25, `closed_days=25`), quantitatively
     comparing:
       - `deferred_strict`: Keep ALL WM + Supply towers AND L5/L6 Bosses + 901 Trainings
         untouched for post-D25 stacked harvest while sweeping Stage-1/2 Camps, Konoha,
         Merchants, and L6/L5/L4 corridors.
       - `deferred_train_turbo`: Keep ALL WM + Supply towers untouched while taking early
         `901` Training Grounds (`+520 EXP / 40f, 0 AP`) to accelerate rollover tiers.
       - `early_wm_c0_super`: Trigger 1 WM tower post-Bagua (`D14-D22`) to harvest C0
         `901` Trainings (`+728 EXP`) and L5/L6 Bosses (`+700/+1400 EXP + Scroll`) with
         zero WM ceiling waste (`wm_remaining == 0` at D25), exploding past `Lv140`/`Lv190`.
       - `early_wm_c1_prebagua`: Trigger 1 WM tower pre-Bagua across portal to harvest
         remote Badge Bosses (`+420 EXP` each) + super-targets (`wm_remaining == 0` at D25).
  5. Wave 2 Fusion API: `generate_lv1_pareto_prefixes(mm, ...)` returning Pareto-diverse
     verified `(SimSession, metadata_dict)` pairs ready for `finish_from_prefix` or
     custom Stage-2/3 macro-sweep solvers.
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
    os.environ.setdefault(_env_k, "1")

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable, Sequence

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import (
    Action,
    ActionKind,
    MovementFamily,
    POLICY_OPTIMISTIC_100,
    RULES_ENGINE_SEAL_VERSION,
    RulesEngine,
)
from rules_engine.season_adapter import (
    detect_route_weekly_plan,
    make_season_engine,
    parse_txt_route_actions,
)
from solver.breakthrough.existing_bridge import v4_state_key, v4_state_sha256
from solver.core.economics import daily, liquid_points
from solver.core.ledger import _exact_supply_connected_ub, _tile_post_bagua_cost_and_exp
from solver.core.model import (
    MapModel,
    SimSession,
    StrictZeroSeedGuard,
    make_solver_engine,
)
from solver.core.named_moves import use_named_moves
from solver.core.transitions import can_take_trial
from solver.opening.branch_births import gateways
from solver.opening.steiner_milp import _rank_wm_towers, solve_exact_steiner_tree

_INF = 10**9


# ============================================================================
# 1. Map-Agnostic Progression & Economic Oracle
# ============================================================================


@dataclass(frozen=True)
class ProgressionOracle:
    """All progression thresholds and economic bounds derived dynamically from `MapModel`."""

    season_id: int
    playable_days: int
    total_rollovers: int
    exp_per_level: int
    daily_ap_recovery: int
    max_ap_storage: int
    food_tiers: tuple[tuple[int, int, int], ...]          # (level, min_exp, daily_food)
    patrol_tiers: tuple[tuple[int, int, int], ...]        # (level, min_exp, patrol_grids)
    unlock_tiers: tuple[tuple[int, int, int], ...]        # (team_id, level, min_exp)
    max_daily_food: int
    max_food_exp: int
    refresh_days: frozenset[int]
    s1_end: int
    s2_end: int
    konoha_tiles: frozenset[int]
    marginal_lam: float
    post_capture_ev_rate: float
    avg_post_tile_cost: float
    supply_0otm_by_tower: dict[int, int]
    adj_map: dict[int, tuple[int, ...]]
    tile_type: dict[int, int]
    tile_level: dict[int, int]

    @classmethod
    def from_map_model(cls, mm: MapModel) -> "ProgressionOracle":
        d = mm.d
        eng = mm.eng
        unit = int(d.levels["exp_per_level"])
        rows = d.levels["levels"]

        food_tiers: list[tuple[int, int, int]] = []
        prev_f = None
        for r in rows:
            f = int(r["daily_food"])
            if f != prev_f:
                lv = int(r["level"])
                food_tiers.append((lv, (lv - 1) * unit, f))
                prev_f = f

        patrol_tiers: list[tuple[int, int, int]] = []
        prev_p = None
        for r in rows:
            p = int(r["patrol_grid_count"])
            if p != prev_p:
                lv = int(r["level"])
                patrol_tiers.append((lv, (lv - 1) * unit, p))
                prev_p = p

        unlocks_sorted = sorted(d.teams["unlock_levels"], key=lambda x: int(x["unlock_level"]))
        unlock_tiers = tuple(
            (int(u["team_index"]), int(u["unlock_level"]), (int(u["unlock_level"]) - 1) * unit)
            for u in unlocks_sorted
            if int(u["team_index"]) > 0
        )

        max_lv, max_exp, max_food = food_tiers[-1]
        H = int(mm.playable_days)
        ref = {1} | {
            dy for dy in range(2, H + 1)
            if eng.calendar.cycle_of(dy) != eng.calendar.cycle_of(dy - 1)
        }

        theme3 = set((d.medals.get("themes", {}).get("3") or {}).get("badge_ids") or ())
        konoha_tiles = frozenset(
            tid for tid, m in d.medal_by_tile.items() if m.get("badge_id") in theme3
        )

        # Derive realistic post-Bagua ordinary/special capture EV rate for pre-Lv190 projection
        normal_hi = [
            u for u in mm.G.nodes
            if d.tiles[u].type == 201 and (d.tiles[u].level or 0) >= 4
        ]
        if normal_hi:
            avg_cost = sum(mm.post_cost[u] for u in normal_hi) / len(normal_hi)
            ev_rate = sum(mm.base_exp[u] for u in normal_hi) / max(1.0, sum(mm.post_cost[u] for u in normal_hi))
        else:
            avg_cost = 144.0
            ev_rate = max(0.34, mm.marginal_ev_cutoff * 1.04)

        sup_by_tower: dict[int, int] = {}
        for wt, cnt in mm.supply_towers:
            info = _exact_supply_connected_ub(mm.G, wt, cnt, mm.supply_save)
            sup_by_tower[wt] = int(info["best_0otm_simple_path_val"])

        adj_map = {u: tuple(d.tiles[u].normal_neighbors_walkable) for u in mm.G.nodes}
        tile_type = {u: int(d.tiles[u].type) for u in mm.G.nodes}
        tile_level = {u: int(d.tiles[u].level or 0) for u in mm.G.nodes}

        return cls(
            season_id=mm.season_id,
            playable_days=H,
            total_rollovers=max(0, H - 1),
            exp_per_level=unit,
            daily_ap_recovery=int(d.season["daily_action_recovery"]),
            max_ap_storage=int(d.season["max_action_storage"]),
            food_tiers=tuple(food_tiers),
            patrol_tiers=tuple(patrol_tiers),
            unlock_tiers=unlock_tiers,
            max_daily_food=max_food,
            max_food_exp=max_exp,
            refresh_days=frozenset(ref),
            s1_end=int(mm.s1_end),
            s2_end=int(mm.s2_end),
            konoha_tiles=konoha_tiles,
            marginal_lam=float(mm.marginal_ev_cutoff),
            post_capture_ev_rate=float(ev_rate),
            avg_post_tile_cost=float(avg_cost),
            supply_0otm_by_tower=sup_by_tower,
            adj_map=adj_map,
            tile_type=tile_type,
            tile_level=tile_level,
        )

    def next_food_tier_exp(self, exp: int) -> tuple[int, int] | None:
        """Return `(target_exp, food_delta)` of the next daily-food tier above `exp`, or None."""
        cur_food = self.food_tiers[0][2]
        for _, req, fd in self.food_tiers:
            if exp >= req:
                cur_food = fd
            else:
                return req, fd - cur_food
        return None

    def next_patrol_tier_exp(self, exp: int) -> int | None:
        for _, req, _ in self.patrol_tiers:
            if exp < req:
                return req
        return None

    def next_unlock_info(self, state) -> tuple[int, int] | None:
        """Return `(team_id, min_exp)` for the next locked team, or None."""
        unlocked = set(state.unlocked_team_ids)
        for tid, _, req in self.unlock_tiers:
            if tid not in unlocked:
                return tid, req
        return None

    def projected_rollover_97(self, mm: MapModel, sim: SimSession) -> tuple[int, int, bool]:
        """Return `(projected_rollover_97, conservative_weekly_only_rollover, locked_at_max)`.

        When `sim.s.exp >= max_food_exp` (e.g., Lv190+ reached on or before D25),
        every remaining rollover is provably `max_daily_food`, so
        `projected == conservative` is 100% exact (`locked_at_max=True`).
        """
        s = sim.s
        eng = sim.eng
        done = max(0, int(s.day) - 1)
        rem_rollovers = max(0, self.total_rollovers - done)
        so_far = int(sim.rollover_food)
        if rem_rollovers == 0:
            return so_far, so_far, True

        base_exp = int(s.exp) + int(s.weekly_exp_remaining())
        if base_exp >= self.max_food_exp:
            exact = so_far + rem_rollovers * self.max_daily_food
            return exact, exact, int(s.exp) >= self.max_food_exp

        # Conservative (weekly claims only, zero future captures)
        exp_c = base_exp
        cons = so_far
        for dy in range(int(s.day), self.playable_days):
            if exp_c >= self.max_food_exp:
                cons += (self.playable_days - dy) * self.max_daily_food
                break
            cons += int(daily(eng, exp_c))
            if eng.calendar.cycle_of(dy + 1) != eng.calendar.cycle_of(dy):
                exp_c += int(eng.weekly_plan.total)

        # Capture-aware forward rollout for remaining pre-Lv190 days
        exp_p = base_exp
        bank = float(s.food)
        proj = so_far
        has_bg = eng.has_bagua(s)
        tile_cost = self.avg_post_tile_cost if has_bg else self.avg_post_tile_cost * 1.24
        ev_rate = self.post_capture_ev_rate if has_bg else self.post_capture_ev_rate * 0.81

        for dy in range(int(s.day), self.playable_days):
            if exp_p >= self.max_food_exp:
                proj += (self.playable_days - dy) * self.max_daily_food
                break
            lv = eng.level_for_exp(exp_p)
            n_teams = int(mm.d.level_row(lv).get("team_count", 1))
            spend = min(bank, n_teams * self.daily_ap_recovery * tile_cost)
            bank -= spend
            exp_p += int(spend * ev_rate)
            grant = int(daily(eng, exp_p))
            proj += grant
            bank += grant
            if eng.calendar.cycle_of(dy + 1) != eng.calendar.cycle_of(dy):
                exp_p += int(eng.weekly_plan.total)

        return int(proj), int(cons), False

    def post_horizon_strategic_bounds(self, mm: MapModel, state) -> dict[str, Any]:
        """Compute untouched towers, super-targets, and exact post-prefix WM + Supply ceilings."""
        occ = state.occupied_tiles
        rem_towers = []
        rem_wm_charges = 0
        rem_sup_ub = 0
        for tid in sorted(mm.d.watchtower_by_tile):
            if tid in occ:
                continue
            sb = mm.d.strategic_buff_for_tile(tid)
            kind = sb["buff"]
            cnt = int(sb["count"])
            lvl = int(sb["tower_level"])
            rem_towers.append({
                "tile_id": int(tid),
                "buff": kind,
                "charges": cnt,
                "level": lvl,
            })
            if kind == "战勋":
                rem_wm_charges += cnt
            elif kind == "兵粮":
                rem_sup_ub += self.supply_0otm_by_tower.get(tid, 0)

        active_wm = sum(t.buff_remaining("战勋") for t in state.teams if t.unlocked)
        active_sup = sum(t.buff_remaining("兵粮") for t in state.teams if t.unlocked)
        total_wm_avail = rem_wm_charges + active_wm

        # Remaining high-WM targets on fresh tiles
        rem_bonuses = sorted(
            (mm.wm_bonus[u] for u in mm.G.nodes if u not in occ and mm.base_exp[u] > 0),
            reverse=True,
        )
        post_wm_ub = int(sum(rem_bonuses[:total_wm_avail]))
        rem_supers = sorted(
            u for u in mm.wm_super_targets if u not in occ
        )
        return {
            "remaining_towers": rem_towers,
            "remaining_wm_charges": rem_wm_charges,
            "active_wm_charges": active_wm,
            "active_supply_charges": active_sup,
            "post_wm_ub": post_wm_ub,
            "post_supply_0otm_ub": int(rem_sup_ub + active_sup * 48),
            "remaining_super_targets": rem_supers,
        }


# ============================================================================
# 2. Strict Replay & Exact Prefix Metrics Audit on `make_season_engine`
# ============================================================================


def compute_exact_prefix_metrics(
    mm: MapModel,
    oracle: ProgressionOracle,
    lines: Sequence[str],
    *,
    strategy_tag: str = "lv1_dp",
    strict_season_engine: bool = True,
) -> dict[str, Any]:
    """Strictly replay `lines` with `allow_gaps=False` and compute exact D1..D_k ledger."""
    weekly_plan = detect_route_weekly_plan(list(lines))
    if strict_season_engine:
        eng = make_season_engine(
            mm.season_id,
            start_grid_override=mm.start_tile,
            tower_buff_override=mm.tower_buff_override,
            weekly_plan=weekly_plan,
        )
    else:
        eng = make_solver_engine(
            mm.season_id,
            playable_days=mm.playable_days,
            starting_food=mm.s0.food,
            start_grid_override=mm.start_tile,
            tower_buff_override=mm.tower_buff_override,
            weekly_plan=weekly_plan,
        )

    s = eng.initial_state(starting_food=mm.s0.food)
    d = eng.data

    # Validate DayN headers alongside parsed actions
    day_headers: dict[int, list[tuple[int, int]]] = {}
    act_pos = 0
    for line_no, raw in enumerate(lines, 1):
        stripped = raw.lstrip("\ufeff").strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("Day"):
            day_num = int(stripped[3:].split()[0].rstrip(":"))
            day_headers.setdefault(act_pos, []).append((line_no, day_num))
        else:
            act_pos += 1

    actions = parse_txt_route_actions(list(lines))

    rollover_so_far = 0
    camp_food = 0
    s1_camps = 0
    s2_camps = 0
    s3_camps = 0
    otm = 0
    otm_by_day: Counter[int] = Counter()
    pre_bagua_tax = 0
    post_bagua_tile_food = 0
    wm_bonus = 0
    supply_saved = 0
    bagua_day: int | None = None
    konoha_day: int | None = None
    t1_unlock_day: int | None = None
    t1_birth_tile: int | None = None
    t2_unlock_day: int | None = None
    t2_birth_tile: int | None = None
    tier_days: dict[str, int | None] = {f"Lv{lv}": None for lv, _, _ in oracle.food_tiers if lv > 1}

    def _record_thresholds(st) -> None:
        nonlocal t1_unlock_day, t1_birth_tile, t2_unlock_day, t2_birth_tile
        unlocked = st.unlocked_team_ids
        if t1_unlock_day is None and 1 in unlocked:
            t1_unlock_day = int(st.day)
            t1_birth_tile = int(st.team(1).tile_id)
        if t2_unlock_day is None and 2 in unlocked:
            t2_unlock_day = int(st.day)
            t2_birth_tile = int(st.team(2).tile_id)
        for lv, req, _ in oracle.food_tiers:
            if lv > 1 and tier_days[f"Lv{lv}"] is None and st.exp >= req:
                tier_days[f"Lv{lv}"] = int(st.day)

    for idx, act in enumerate(actions):
        for ln, d_num in day_headers.get(idx, ()):
            if s.day != d_num:
                raise ValueError(f"Line {ln}: expected Day{s.day}, found Day{d_num}")

        cmd = act["kind"]
        tid = act["team_id"]
        target = act["target_tile_id"]

        if cmd == "BUY_LEVEL":
            raise ValueError("Lv1 0-Buy route must never contain BUY_LEVEL")
        elif cmd == "SELECT_TEAM":
            if s.current_team_id != tid:
                res = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False)
                if res.gaps:
                    raise ValueError(f"Rule gaps in SELECT_TEAM: {res.gaps}")
                s = res.state
        elif cmd == "CLAIM_WEEKLY":
            res = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False)
            if res.gaps:
                raise ValueError(f"Rule gaps in CLAIM_WEEKLY: {res.gaps}")
            s = res.state
            _record_thresholds(s)
        elif cmd == "PATROL":
            res = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False)
            if res.gaps:
                raise ValueError(f"Rule gaps in PATROL: {res.gaps}")
            s = res.state
        elif cmd == "END_DAY":
            food_before = s.food
            res = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False)
            if res.gaps:
                raise ValueError(f"Rule gaps in END_DAY: {res.gaps}")
            rollover_so_far += max(0, res.state.food - food_before)
            s = res.state
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            had_bagua = eng.has_bagua(s)
            had_konoha = eng.has_konoha_badge_set(s)

            if cmd == "MOVE":
                fam = MovementFamily[act["family"]]
                res = eng.apply(
                    s,
                    Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                if res.gaps:
                    raise ValueError(f"Rule gaps in MOVE: {res.gaps}")
                base_mv = eng.move_food_cost(s, target)
                otm_step = res.food_spent if target in s.occupied_tiles else max(0, res.food_spent - base_mv)
                otm += otm_step
                if otm_step > 0:
                    otm_by_day[s.day] += otm_step
                if target not in s.occupied_tiles:
                    post_bagua_tile_food += int(eng._bagua_move_unocc)
                    if not had_bagua:
                        pre_bagua_tax += int(eng._move_unoccupied - eng._bagua_move_unocc)
                s = res.state
            elif cmd == "TELEPORT":
                fam = MovementFamily[act["family"] or "FIXED_TELEPORT"]
                res = eng.apply(
                    s,
                    Action(ActionKind.TELEPORT, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                if res.gaps:
                    raise ValueError(f"Rule gaps in TELEPORT: {res.gaps}")
                s = res.state
            elif cmd == "SCROLL_TELEPORT":
                fam = MovementFamily[act["family"] or "FLYING_RAIJIN"]
                res = eng.apply(
                    s,
                    Action(ActionKind.SCROLL_TELEPORT, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                if res.gaps:
                    raise ValueError(f"Rule gaps in SCROLL_TELEPORT: {res.gaps}")
                s = res.state
            else:
                kind = ActionKind[cmd]
                tm_before = s.team(tid)
                had_sup = bool(tm_before.buff("兵粮"))
                tile_obj = d.tiles[target]
                pc, pt, _, ss = _tile_post_bagua_cost_and_exp(eng, tile_obj)
                post_ch = pc - int(eng._bagua_move_unocc)
                ch_tax = pt - int(eng._move_unoccupied - eng._bagua_move_unocc)
                if had_sup and ss > 0:
                    supply_saved += ss
                if not had_bagua:
                    pre_bagua_tax += ch_tax
                post_bagua_tile_food += max(0, post_ch - (ss if had_sup else 0))

                res = eng.apply(s, Action(kind, team_id=tid, target_tile_id=target), allow_gaps=False)
                if res.gaps:
                    raise ValueError(f"Rule gaps in {cmd}: {res.gaps}")
                if res.breakdown and res.breakdown.war_merit_bonus_exp:
                    wm_bonus += int(res.breakdown.war_merit_bonus_exp)
                if tile_obj.type == 306:
                    cf = res.state.food - s.food + res.food_spent
                    camp_food += cf
                    if s.day <= oracle.s1_end:
                        s1_camps += 1
                    elif s.day <= oracle.s2_end:
                        s2_camps += 1
                    else:
                        s3_camps += 1
                s = res.state
                _record_thresholds(s)
                if not had_bagua and eng.has_bagua(s):
                    bagua_day = int(s.day)
                if not had_konoha and eng.has_konoha_badge_set(s):
                    konoha_day = int(s.day)
        else:
            raise ValueError(f"Unsupported command {cmd!r}")

    for ln, d_num in day_headers.get(len(actions), ()):
        if s.day != d_num:
            raise ValueError(f"Trailing Line {ln}: expected Day{s.day}, found Day{d_num}")

    if s.purchased_exp != 0:
        raise ValueError(f"Expected purchased_exp=0, got {s.purchased_exp}")

    # Build temporary SimSession wrapper for exact rollover projection
    probe = SimSession(mm)
    probe.s = s
    probe.rollover_food = rollover_so_far
    proj_roll_97, cons_roll_97, locked_190 = oracle.projected_rollover_97(mm, probe)
    strat = oracle.post_horizon_strategic_bounds(mm, s)

    closed_days = int(s.day) - 1
    camps_taken = sum(1 for u in mm.camps if u in s.occupied_tiles)
    camps_left = len(mm.camps) - camps_taken
    merchants_taken = sum(1 for u in mm.merchants if u in s.occupied_tiles)

    # Exact baseline EXP on the post-Bagua tile food already spent + weekly EXP claimed
    baseline_exp = float(s.weekly_claimed_total) + oracle.marginal_lam * float(post_bagua_tile_food)
    pure_exp_excess = float(s.pure_exp) - baseline_exp

    # Prompt cumulative score:
    # projected_rollover_97 + camp_food_earned - pre_bagua_tax - otm + 3.0 * pure_exp_excess_over_baseline
    cumulative_score = (
        float(proj_roll_97)
        + float(camp_food)
        - float(pre_bagua_tax)
        - float(otm)
        + 3.0 * pure_exp_excess
    )

    # Full-season coupled 97-day score accounting for remaining post-D25 WM, Supply, Camps & Scrolls:
    # Note: trainings/bosses taken WITHOUT WM reduce `post_wm_ub` automatically in `strat["post_wm_ub"]`!
    # So `wm_bonus + strat["post_wm_ub"]` measures exact TOTAL season WM potential (penalizing any
    # wasted WM charges OR super-targets burned without WM!).
    next_camp_payout = int(eng.camp_food(min(oracle.playable_days, s.day)) or 200)
    future_camp_net = camps_left * max(0, next_camp_payout - int(eng._bagua_move_unocc))
    coupled_97d_score = (
        float(proj_roll_97)
        + float(camp_food + future_camp_net)
        + float(supply_saved + strat["post_supply_0otm_ub"])
        - float(pre_bagua_tax)
        - float(otm)
        + 3.0 * float(wm_bonus + strat["post_wm_ub"])
        + 65.0 * float(s.teleport_scrolls)
    )

    return {
        "strategy": strategy_tag,
        "day": closed_days,
        "closed_days": closed_days,
        "state_day": int(s.day),
        "pure_exp": int(s.pure_exp),
        "level": int(s.level),
        "food_left": int(s.food),
        "conquest_points": int(s.conquest_points),
        "rollover_so_far": int(rollover_so_far),
        "projected_rollover_97": int(proj_roll_97),
        "conservative_rollover_97": int(cons_roll_97),
        "rollover_locked_at_max": bool(locked_190),
        "bagua_day": bagua_day,
        "konoha_day": konoha_day,
        "camp_food": int(camp_food),
        "camps_taken": int(camps_taken),
        "camps_left": int(camps_left),
        "camp_stage_counts": {"s1": s1_camps, "s2": s2_camps, "s3": s3_camps},
        "otm": int(otm),
        "pre_bagua_tax": int(pre_bagua_tax),
        "war_merit_bonus": int(wm_bonus),
        "supply_saved": int(supply_saved),
        "remaining_towers": strat["remaining_towers"],
        "remaining_wm_charges": strat["remaining_wm_charges"],
        "active_wm_charges": strat["active_wm_charges"],
        "active_supply_charges": strat["active_supply_charges"],
        "remaining_super_targets": strat["remaining_super_targets"],
        "post_d25_wm_ub": strat["post_wm_ub"],
        "post_d25_supply_ub": strat["post_supply_0otm_ub"],
        "t1_unlock_day": t1_unlock_day,
        "t1_birth_tile": t1_birth_tile,
        "t2_unlock_day": t2_unlock_day,
        "t2_birth_tile": t2_birth_tile,
        "tier_crossing_days": tier_days,
        "occupied_count": len(s.occupied_tiles),
        "merchants_taken": merchants_taken,
        "scrolls_left": int(s.teleport_scrolls),
        "team_positions": {f"T{t.team_id}": int(t.tile_id) for t in s.teams if t.unlocked},
        "team_ap": {f"T{t.team_id}": int(t.action_times) for t in s.teams if t.unlocked},
        "pure_exp_excess_over_baseline": round(pure_exp_excess, 2),
        "cumulative_score": round(cumulative_score, 2),
        "coupled_97d_score": round(coupled_97d_score, 2),
        "state_sha256": v4_state_sha256(s),
        "engine_seal": RULES_ENGINE_SEAL_VERSION,
        "allow_gaps": False,
    }


def verify_d25_prefix_strict(
    route_path: str | Path,
    *,
    season_id: int = 25,
    start_grid_override: int | None = None,
    target_day: int = 25,
    tower_buff_override: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Verify an exported D25 prefix `.txt` file strictly on `make_season_engine(..., allow_gaps=False)`."""
    from rules_engine.season_adapter import detect_s25_route_start_grid

    path = Path(route_path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    resolved_start = start_grid_override
    if resolved_start is None and int(season_id) == 25:
        resolved_start = detect_s25_route_start_grid(lines)
    mm = MapModel(
        season_id,
        0,
        start_grid_override=resolved_start,
        tower_buff_override=tower_buff_override,
    )
    oracle = ProgressionOracle.from_map_model(mm)
    metrics = compute_exact_prefix_metrics(
        mm,
        oracle,
        lines,
        strict_season_engine=True,
    )
    if metrics["closed_days"] != target_day:
        raise ValueError(f"Expected closed_days={target_day}, got {metrics['closed_days']}")
    if metrics["bagua_day"] is None:
        raise ValueError("Expected Bagua to be completed in verified D25 prefix")
    return metrics


# ============================================================================
# 3. Fast Live-Graph Navigation & Step Primitives
# ============================================================================


def _step_capture_single(sim: SimSession, team_id: int, target: int) -> bool:
    """Execute one immediate (non-waiting) capture or portal activation for `team_id`."""
    if target in sim.s.occupied_tiles:
        return True
    tile = sim.d.tiles[target]
    if tile.type == 305:
        return sim.fixed_teleport(team_id, target, wait_days_if_needed=False)
    if tile.type == 302 and sim.s.conquest_points < sim.mm.merchant_price:
        if not sim.can_trade():
            return False
        if not sim.patrol_if_needed():
            return False
    return sim.move_and_resolve(team_id, target, wait_days_if_needed=False)


def _close_day_clean(sim: SimSession, oracle: ProgressionOracle, *, hold_weekly_for_unlock: bool = False) -> None:
    """Optimal end-of-day closure: claim safe weekly EXP, patrol at peak level, then `END_DAY`."""
    if not hold_weekly_for_unlock:
        nxt_u = oracle.next_unlock_info(sim.s)
        # Safe to claim all weekly if either no unlock remains, OR claiming cannot cross next unlock,
        # OR tomorrow refreshes the weekly cycle (so unclaimed items would expire anyway!).
        tomorrow_refreshes = (sim.s.day + 1 <= oracle.playable_days) and (
            sim.eng.calendar.cycle_of(sim.s.day + 1) != sim.eng.calendar.cycle_of(sim.s.day)
        )
        if nxt_u is None or tomorrow_refreshes or (sim.s.exp + sim.s.weekly_exp_remaining() < nxt_u[1]):
            sim.claim_all_weekly()
    else:
        tomorrow_refreshes = (sim.s.day + 1 <= oracle.playable_days) and (
            sim.eng.calendar.cycle_of(sim.s.day + 1) != sim.eng.calendar.cycle_of(sim.s.day)
        )
        if tomorrow_refreshes:
            sim.claim_all_weekly()

    if sim.s.daily_patrol_flags > 0:
        sim.patrol_if_needed()
    before = sim.s.food
    sim.s = sim.eng.apply(sim.s, Action(ActionKind.END_DAY), allow_gaps=False).state
    sim.rollover_food += max(0, sim.s.food - before)
    sim.lines.append("END_DAY")
    sim.patrolled_today = False
    if not sim.eng.season_over(sim.s):
        sim.lines.append(f"Day{sim.s.day}")


def _live_shortest_step_toward_goals(
    sim: SimSession,
    oracle: ProgressionOracle,
    team_id: int,
    goals: set[int],
    *,
    preferred_nodes: set[int] = frozenset(),
    avoid_nodes: set[int] = frozenset(),
    allow_portals: bool = True,
    snipe_exp_weight: float = 0.0,
    camp_bonus: float = 180.0,
) -> list[tuple[str, int]] | None:
    """Find minimum-cost live path from `team_id`'s current tile to the nearest goal in `goals`.

    Returns a list of atomic transition ops `[('TP', portal_a), ..., ('CAP', next_fresh_or_goal)]`
    whose FIRST fresh capture can be executed next by `team_id`.
    """
    mm = sim.mm
    s = sim.s
    occ = s.occupied_tiles
    src = s.team(team_id).tile_id
    goals_rem = goals - occ
    if not goals_rem:
        return None

    has_bg = sim.eng.has_bagua(s)
    step_occ = float(sim.eng._bagua_move_occ if has_bg else sim.eng._move_occupied)
    lam = oracle.marginal_lam
    team_obj = s.team(team_id)
    team_has_buffs = bool(team_obj.strategic_buffs)
    tp_buff_pen = 160.0 if team_has_buffs else 0.05
    adj_map = oracle.adj_map
    ttype = oracle.tile_type
    post_cost = mm.post_cost
    pre_tax = mm.pre_tax
    base_exp = mm.base_exp
    portals = mm.portals
    can_tr = sim.can_trade() or len(occ) >= 5
    trial_ok_cap = len(team_obj.buff_ids) < mm.d.buffs["max_buffs_per_team"]
    camp_fd = float(sim.eng.camp_food(s.day) or 200)

    # Fast check: if an adjacent unoccupied tile IS already in goals_rem, return immediately!
    adj_goals = [nb for nb in adj_map[src] if nb in goals_rem]
    if adj_goals and src in occ:
        best_g = max(adj_goals, key=lambda v: (v in mm.camps, base_exp[v], -post_cost[v]))
        return [("CAP", best_g)]

    dist: dict[int, float] = {src: 0.0}
    par: dict[int, tuple[int, str] | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]

    best_goal: int | None = None
    best_goal_cost = 1e18

    while pq:
        c, u = heapq.heappop(pq)
        if c >= best_goal_cost or c > dist.get(u, 1e18) + 1e-9:
            continue
        if u in goals_rem:
            best_goal = u
            best_goal_cost = c
            break

        for v in adj_map[u]:
            if v in occ:
                w = step_occ * 1.15
            else:
                if v not in goals_rem and v in avoid_nodes:
                    continue
                tv = ttype[v]
                if tv == 302 and not can_tr:
                    continue
                if tv == 203 and not trial_ok_cap and mm.d.tiles[v].buff_id:
                    continue
                tax = 0.0 if has_bg else float(pre_tax[v])
                pc_v = float(post_cost[v])
                ex_v = float(base_exp[v])
                ev_loss = max(0.0, pc_v - ex_v / lam)
                if tv == 306:
                    w = max(1.0, pc_v + tax - min(camp_bonus, camp_fd * 0.72))
                elif tv == 302:
                    w = max(2.0, pc_v + tax - 45.0)
                elif tv == 901:
                    w = max(1.0, pc_v + tax - 260.0)
                elif tv == 305:
                    w = pc_v + tax + 12.0
                else:
                    w = max(3.0, tax + ev_loss + 28.0)
                if v in preferred_nodes:
                    w *= 0.62
                if snipe_exp_weight > 0.0 and ex_v > 0.0:
                    w = max(1.0, w - snipe_exp_weight * ex_v)
            nc = c + w
            if nc < dist.get(v, 1e18) - 1e-9:
                dist[v] = nc
                par[v] = (u, "STEP")
                heapq.heappush(pq, (nc, v))

        if allow_portals and u in portals:
            pb = portals[u]
            if pb in goals_rem or pb not in avoid_nodes:
                nc = c + tp_buff_pen
                if nc < dist.get(pb, 1e18) - 1e-9:
                    dist[pb] = nc
                    par[pb] = (u, "TP")
                    heapq.heappush(pq, (nc, pb))

    if best_goal is None:
        return None

    # Reconstruct full node sequence from src to best_goal
    rev: list[tuple[int, str]] = []
    cur = best_goal
    while par[cur] is not None:
        p_node, kind = par[cur]  # type: ignore[misc]
        rev.append((cur, kind))
        cur = p_node
    rev.reverse()

    # Extract prefix up to and including the FIRST unoccupied node (or portal activation)
    ops: list[tuple[str, int]] = []
    for idx, (node, kind) in enumerate(rev):
        if kind == "TP":
            entrance = mm.portals[node]
            # If entrance was unoccupied, activating `entrance` via fixed_teleport occupies BOTH entrance and node!
            if entrance not in occ:
                # Remove trailing ('CAP', entrance) if just added, replace with ('CAP', entrance) which triggers fixed_teleport!
                if ops and ops[-1] == ("CAP", entrance):
                    return ops
                ops.append(("CAP", entrance))
                return ops
            else:
                ops.append(("TP", entrance))
                if node not in occ:
                    return ops
        else:
            if node not in occ:
                ops.append(("CAP", node))
                return ops
    return ops if ops else None


def _execute_step_ops(sim: SimSession, team_id: int, ops: list[tuple[str, int]]) -> bool:
    """Execute `[('TP', portal_a), ..., ('CAP', target)]` atomically on `sim` without waiting days."""
    if len(ops) == 1:
        kind, node = ops[0]
        if kind == "CAP":
            return _step_capture_single(sim, team_id, node)
        if kind == "TP":
            return sim.fixed_teleport(team_id, node, wait_days_if_needed=False)
    snap = sim.clone()
    for kind, node in ops:
        if kind == "TP":
            if not snap.fixed_teleport(team_id, node, wait_days_if_needed=False):
                return False
        elif kind == "CAP":
            if not _step_capture_single(snap, team_id, node):
                return False
    sim.__dict__.update(snap.__dict__)
    return True


# ============================================================================
# 4. Phase 1 (D1 -> T1 Unlock @ Lv20): Swift Rush & Optimal T1 Birth Beam/DP
# ============================================================================


def _enumerate_high_exp_shortest_paths(
    mm: MapModel,
    src: int,
    dst: int,
    *,
    avoid: set[int],
    max_paths: int = 4,
) -> list[list[int]]:
    """Find up to `max_paths` shortest (or +1 slack) paths from `src` to `dst` maximizing tile EXP & low pre_tax."""
    d_dst = mm.bfs_dist(dst, use_tp=False)
    if src not in d_dst:
        return []
    base_len = d_dst[src]
    # Beam DAG search over distance layers to maximize (exp, -pre_tax)
    beam: list[tuple[int, int, list[int]]] = [(0, 0, [src])]
    for _ in range(base_len):
        nxt_beam: dict[int, list[tuple[int, int, list[int]]]] = defaultdict(list)
        for exp_sum, neg_tax, path in beam:
            u = path[-1]
            rem = d_dst[u]
            for v in mm.G.neighbors(u):
                if v in path or (v != dst and v in avoid):
                    continue
                if d_dst.get(v, _INF) == rem - 1:
                    t = mm.d.tiles[v]
                    # Skip merchants within <5 occupied tiles on Day 1
                    if t.type == 302 and len(path) < 6:
                        continue
                    nxt_beam[v].append((exp_sum + mm.base_exp[v], neg_tax - mm.pre_tax[v], path + [v]))
        merged: list[tuple[int, int, list[int]]] = []
        for v, items in nxt_beam.items():
            items.sort(key=lambda x: (x[0], x[1]), reverse=True)
            merged.extend(items[:max_paths])
        merged.sort(key=lambda x: (x[0], x[1]), reverse=True)
        beam = merged[: max_paths * 3]
    return [p[2][1:] for p in beam[:max_paths]]


def _search_phase1_to_t1_unlock(
    mm: MapModel,
    oracle: ProgressionOracle,
    *,
    avoid_towers: set[int],
    keep: int = 36,
) -> list[SimSession]:
    """Exact multi-corridor micro-beam from Day 1 until `T1` (`team_id=1`) is unlocked and that day closes."""
    d_start = mm.bfs_dist(mm.start_tile, use_tp=False)
    near_swifts = sorted(
        [(d_start[u], u, cnt) for u, cnt in mm.swift_towers if u in d_start and d_start[u] <= 18]
    )
    gates = gateways(mm)
    home_camps = sorted(
        [c for c in mm.camps if c in d_start],
        key=lambda c: d_start[c],
    )
    home_badges = sorted(
        [b for b in mm.badges if b in d_start],
        key=lambda b: d_start[b],
    )
    primary_goals = list(dict.fromkeys(gates[:4] + home_camps[:3] + home_badges[:2]))
    if not primary_goals:
        primary_goals = list(mm.badges[:3])

    hard_avoid = avoid_towers | (set(mm.bosses) - set(mm.badge_bosses))

    # Build corridor templates:
    #   (a) 1-Swift -> each primary goal (with optional Day-1 Merchant grab vs pure EXP Lv10 patrol)
    #   (b) 2-Swift -> Swift_A then Swift_B then primary goal
    #   (c) 0-Swift -> direct to primary goal (for maps without close Swift towers)
    day3_candidates: list[SimSession] = []

    def _advance_t0_along_waypoints(
        base_sim: SimSession,
        waypoints: list[int],
        *,
        grab_near_merchant: bool,
        stop_before_t1: bool = True,
    ) -> SimSession | None:
        sim = base_sim.clone()
        t1_req = oracle.unlock_tiers[0][2] if oracle.unlock_tiers else _INF
        wp_idx = 0

        while len(sim.s.unlocked_team_ids) < 2 and sim.s.day <= 6:
            # Claim weekly at start of day ONLY if it will not trigger T1 unlock yet!
            if sim.s.weekly_pool and (sim.s.exp + sim.s.weekly_exp_remaining() < t1_req):
                sim.claim_all_weekly()
            elif sim.s.weekly_pool and stop_before_t1 and sim.s.day > 1:
                # We have reached the T1-unlock day! Return live state AT START OF UNLOCK DAY
                # so the T1-birth placer can branch on exact k=0..AP birth positions!
                return sim

            while sim.team_ap_avail(0) > 0:
                while wp_idx < len(waypoints) and waypoints[wp_idx] in sim.s.occupied_tiles:
                    wp_idx += 1
                if wp_idx >= len(waypoints):
                    break
                cur_u = sim.s.team(0).tile_id

                # Optional 1-step adjacent merchant detour once patrol >= 1000 CP is ready
                if grab_near_merchant:
                    adj_m = [
                        nb for nb in mm.G.neighbors(cur_u)
                        if nb not in sim.s.occupied_tiles
                        and mm.d.tiles[nb].type == 302
                        and sim.can_trade()
                    ]
                    if adj_m:
                        if _step_capture_single(sim, 0, adj_m[0]):
                            if len(sim.s.unlocked_team_ids) >= 2:
                                return sim
                            continue

                goal = waypoints[wp_idx]
                ops = _live_shortest_step_toward_goals(
                    sim,
                    oracle,
                    0,
                    {goal},
                    avoid_nodes=hard_avoid - {goal},
                    allow_portals=True,
                    snipe_exp_weight=0.18,
                )
                if not ops or not _execute_step_ops(sim, 0, ops):
                    break
                if len(sim.s.unlocked_team_ids) >= 2:
                    return sim

            _close_day_clean(sim, oracle, hold_weekly_for_unlock=True)
        return sim

    # 1-Swift templates
    base_blank = use_named_moves(SimSession(mm))
    for _, sw_u, _ in near_swifts:
        sw_paths = _enumerate_high_exp_shortest_paths(mm, mm.start_tile, sw_u, avoid=hard_avoid - {sw_u}, max_paths=3)
        for p_sw in sw_paths[:2]:
            for g in primary_goals[:5]:
                for merch_flag in (False, True):
                    cand = _advance_t0_along_waypoints(
                        base_blank,
                        list(p_sw) + [g],
                        grab_near_merchant=merch_flag,
                        stop_before_t1=True,
                    )
                    if cand is not None:
                        day3_candidates.append(cand)

    # 2-Swift templates (if >=2 nearby swift towers exist)
    if len(near_swifts) >= 2:
        for i in range(len(near_swifts)):
            for j in range(len(near_swifts)):
                if i == j:
                    continue
                sw_a = near_swifts[i][1]
                sw_b = near_swifts[j][1]
                if mm.bfs_dist(sw_a, use_tp=False).get(sw_b, _INF) > 15:
                    continue
                sw_paths = _enumerate_high_exp_shortest_paths(mm, mm.start_tile, sw_a, avoid=hard_avoid - {sw_a}, max_paths=2)
                for p_sw in sw_paths[:1]:
                    for g in primary_goals[:4]:
                        for merch_flag in (False, True):
                            cand = _advance_t0_along_waypoints(
                                base_blank,
                                list(p_sw) + [sw_b, g],
                                grab_near_merchant=merch_flag,
                                stop_before_t1=True,
                            )
                            if cand is not None:
                                day3_candidates.append(cand)

    # 0-Swift fallback
    if not day3_candidates:
        for g in primary_goals[:3]:
            cand = _advance_t0_along_waypoints(base_blank, [g], grab_near_merchant=True, stop_before_t1=True)
            if cand is not None:
                day3_candidates.append(cand)

    # Deduplicate pre-unlock states
    uniq_pre: dict[tuple[Any, ...], SimSession] = {}
    for c in day3_candidates:
        k = v4_state_key(c)
        if k not in uniq_pre:
            uniq_pre[k] = c

    # Now expand exact T1 birth placements on the unlock day!
    unlocked_finished: list[SimSession] = []
    all_branch_targets = list(dict.fromkeys(
        gates
        + [mm.portals[g] for g in gates if g in mm.portals]
        + home_camps[:5]
        + [b for b in mm.badges]
    ))

    for pre_sim in uniq_pre.values():
        if len(pre_sim.s.unlocked_team_ids) >= 2:
            # Already unlocked via pure tile EXP (e.g. Day 3)! Finish that day if mid-day.
            fin = pre_sim.clone()
            if any(fin.team_ap_avail(t) > 0 for t in fin.s.unlocked_team_ids):
                for t in fin.s.unlocked_team_ids:
                    while fin.team_ap_avail(t) > 0:
                        ops = _live_shortest_step_toward_goals(
                            fin, oracle, t, set(all_branch_targets), avoid_nodes=hard_avoid, allow_portals=True
                        )
                        if not ops or not _execute_step_ops(fin, t, ops):
                            break
                _close_day_clean(fin, oracle)
            unlocked_finished.append(fin)
            continue

        # Branch over primary continuation goals for T0 AND birth step k in {0, 1, 2, ..., 6}
        # (including right BEFORE and right AFTER crossing any gateway portal!)
        cur_u = pre_sim.s.team(0).tile_id
        d_cur = mm.bfs_dist(cur_u, use_tp=True)
        near_goals = sorted(all_branch_targets, key=lambda x: d_cur.get(x, _INF))[:4]

        for g0 in near_goals[:3]:
            # Generate trace of k = 0..6 T0 steps toward g0, spawning T1 at each interesting k
            trace_sim = pre_sim.clone()
            for step_k in range(0, 8):
                # Check if claiming weekly right now unlocks T1!
                if trace_sim.s.weekly_pool and (
                    trace_sim.s.exp + trace_sim.s.weekly_exp_remaining() >= oracle.unlock_tiers[0][2]
                ):
                    pos_0 = trace_sim.s.team(0).tile_id
                    is_portal_adj = any(nb in mm.portals for nb in mm.G.neighbors(pos_0))
                    is_on_portal = pos_0 in mm.portals
                    # Always test k=0, exhausted-AP leapfrog, portal entrance/exit, and midpoint fork!
                    if step_k in (0, 2, 6) or trace_sim.team_ap_avail(0) == 0 or is_portal_adj or is_on_portal:
                        born = trace_sim.clone()
                        born._select(0)
                        born.claim_all_weekly()
                        if len(born.s.unlocked_team_ids) >= 2:
                            # Assign T0 and T1 to either:
                            #   (i) SPLIT onto two distinct targets (e.g. one crosses portal to C1, one takes C0 camp/badge!)
                            #   (ii) RELAY together along the same urgent C1 camp+boss or gateway spearhead!
                            t0_pos = born.s.team(0).tile_id
                            d_b = mm.bfs_dist(t0_pos, use_tp=True)
                            cand_targets = sorted(
                                [x for x in all_branch_targets if x not in born.s.occupied_tiles],
                                key=lambda x: d_b.get(x, _INF),
                            )[:4]
                            pairs: list[tuple[int, int]] = []
                            if cand_targets:
                                # Relay pair (both push #1 target, e.g., C1 Camp + Badge Boss!)
                                pairs.append((cand_targets[0], cand_targets[0]))
                            if len(cand_targets) >= 2:
                                pairs.append((cand_targets[0], cand_targets[1]))
                                pairs.append((cand_targets[1], cand_targets[0]))
                            if len(cand_targets) >= 3:
                                pairs.append((cand_targets[0], cand_targets[2]))

                            for tgt0, tgt1 in pairs:
                                run = born.clone()
                                for tid, tgt in ((0, tgt0), (1, tgt1)):
                                    while run.team_ap_avail(tid) > 0:
                                        goals_set = {tgt} if tgt not in run.s.occupied_tiles else set(mm.badges) | set(mm.camps)
                                        ops = _live_shortest_step_toward_goals(
                                            run,
                                            oracle,
                                            tid,
                                            goals_set,
                                            avoid_nodes=hard_avoid,
                                            allow_portals=True,
                                            snipe_exp_weight=0.20,
                                        )
                                        if not ops or not _execute_step_ops(run, tid, ops):
                                            break
                                _close_day_clean(run, oracle)
                                unlocked_finished.append(run)

                # Advance T0 by 1 step along g0 for next step_k
                if trace_sim.team_ap_avail(0) <= 0:
                    break
                ops = _live_shortest_step_toward_goals(
                    trace_sim,
                    oracle,
                    0,
                    {g0} if g0 not in trace_sim.s.occupied_tiles else set(mm.badges) | set(mm.camps),
                    avoid_nodes=hard_avoid,
                    allow_portals=True,
                    snipe_exp_weight=0.18,
                )
                if not ops or not _execute_step_ops(trace_sim, 0, ops):
                    break
                if len(trace_sim.s.unlocked_team_ids) >= 2:
                    # T1 unlocked directly from capture! Finish T1's 6 AP and close day!
                    for tgt1 in near_goals[:2]:
                        run = trace_sim.clone()
                        for tid in (0, 1):
                            while run.team_ap_avail(tid) > 0:
                                ops2 = _live_shortest_step_toward_goals(
                                    run,
                                    oracle,
                                    tid,
                                    {tgt1} if tid == 1 and tgt1 not in run.s.occupied_tiles else set(mm.badges) | set(mm.camps),
                                    avoid_nodes=hard_avoid,
                                    allow_portals=True,
                                )
                                if not ops2 or not _execute_step_ops(run, tid, ops2):
                                    break
                        _close_day_clean(run, oracle)
                        unlocked_finished.append(run)
                    break

    # Score & select diverse Phase-1 winners
    def _p1_score(sim: SimSession) -> float:
        proj, _, _ = oracle.projected_rollover_97(mm, sim)
        camps_val = float(sim.camp_food_gained)
        portals_open = len(sim.s.activated_teleport_groups) * 65.0
        badges_got = len(sim.s.collected_badges) * 90.0
        return float(proj) + camps_val + 2.8 * float(sim.s.pure_exp) - 1.3 * float(sim.total_otm) + portals_open + badges_got

    by_key: dict[tuple[Any, ...], tuple[float, SimSession]] = {}
    for s_cand in unlocked_finished:
        if len(s_cand.s.unlocked_team_ids) < 2:
            continue
        k = v4_state_key(s_cand)
        sc = _p1_score(s_cand)
        if k not in by_key or sc > by_key[k][0]:
            by_key[k] = (sc, s_cand)

    ranked = sorted(by_key.values(), key=lambda x: x[0], reverse=True)
    # Stratify by (team_components, swift_mask, activated_portals) so diverse spatial splits survive!
    selected: list[SimSession] = []
    bucket_counts: Counter[tuple[Any, ...]] = Counter()
    swift_ids = [u for u, _ in mm.swift_towers]
    for sc, sim in ranked:
        if len(selected) >= keep:
            break
        comps = tuple(sorted(mm.mg.component_of[t.tile_id] for t in sim.s.teams if t.unlocked))
        sw_mask = tuple(u in sim.s.occupied_tiles for u in swift_ids)
        pt_mask = tuple(sorted(sim.s.activated_teleport_groups))
        niche = (comps, sw_mask, pt_mask)
        if bucket_counts[niche] >= max(3, keep // 5):
            continue
        bucket_counts[niche] += 1
        selected.append(sim)

    if len(selected) < min(keep, len(ranked)):
        seen_ids = {id(x) for x in selected}
        for _, sim in ranked:
            if len(selected) >= keep:
                break
            if id(sim) not in seen_ids:
                selected.append(sim)
    return selected


# ============================================================================
# 5. Phase 2 (T1 Unlock -> Bagua Completion): Steiner-Chord + Optimal T2 Birth
# ============================================================================


@dataclass(frozen=True)
class BaguaPlanSpec:
    name: str
    family: str                       # "deferred_strict" | "deferred_train_turbo" | "early_wm_c1_prebagua"
    steiner_nodes: frozenset[int]
    waypoints: frozenset[int]
    avoid_nodes: frozenset[int]
    wm_tower: int | None = None
    held_bosses: frozenset[int] = frozenset()


def _build_bagua_plan_specs(mm: MapModel, oracle: ProgressionOracle) -> list[BaguaPlanSpec]:
    """Build map-agnostic Steiner/Corridor target plans for both Deferred-WM and Pre-Bagua Early-WM."""
    specs: list[BaguaPlanSpec] = []
    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}
    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    train_set = set(mm.trainings)

    d_start = mm.bfs_dist(mm.start_tile, use_tp=True)
    near_s1_camps = sorted(mm.camps, key=lambda c: d_start.get(c, _INF))

    # 1. Deferred-Strict plans (keep Dreyfus-Wagner K <= 9 for sub-0.2s exact solve, weave Stage-1 camps as waypoints!)
    base_avoid = wm_set | sup_set | non_badge_bosses | train_set
    base_tree = solve_exact_steiner_tree(
        mm, sorted(mm.badges), [], avoid=base_avoid, allow_portals=True, camp_bonus=18.0
    )
    if base_tree is not None:
        tnodes = frozenset(base_tree["tree_nodes"])
        g_aug = mm.G.copy()
        g_aug.add_edges_from(mm.portal_pairs)
        d_tree = nx.multi_source_dijkstra_path_length(g_aug, tnodes, weight=None)
        for max_c_rad in (3, 8):
            near_tree_camps = {c for c in mm.camps if d_tree.get(c, 99) <= max_c_rad}
            specs.append(
                BaguaPlanSpec(
                    name=f"def_strict_r{max_c_rad}",
                    family="deferred_strict",
                    steiner_nodes=tnodes,
                    waypoints=frozenset(set(mm.badges) | near_tree_camps),
                    avoid_nodes=frozenset(base_avoid),
                )
            )
    if near_s1_camps:
        c0 = near_s1_camps[0]
        tree_c1 = solve_exact_steiner_tree(
            mm, sorted(set(mm.badges) | {c0}), [], avoid=base_avoid, allow_portals=True, camp_bonus=24.0
        )
        if tree_c1 is not None:
            tnodes_c1 = frozenset(tree_c1["tree_nodes"])
            specs.append(
                BaguaPlanSpec(
                    name="def_strict_c1_exact",
                    family="deferred_strict",
                    steiner_nodes=tnodes_c1,
                    waypoints=frozenset(set(mm.badges) | set(near_s1_camps[:4])),
                    avoid_nodes=frozenset(base_avoid),
                )
            )

    # 2. Deferred-Train-Turbo plans (K = 9: 8 badges + closest 901 Training Ground!)
    if mm.trainings:
        closest_trains = sorted(mm.trainings, key=lambda u: d_start.get(u, _INF))
        t_first = closest_trains[0]
        avoid_t1 = wm_set | sup_set | non_badge_bosses | (train_set - {t_first})
        terms_t1 = sorted(set(mm.badges) | {t_first})
        tree_t1 = solve_exact_steiner_tree(
            mm, terms_t1, [], avoid=avoid_t1, allow_portals=True, camp_bonus=22.0
        )
        if tree_t1 is not None:
            tnodes = frozenset(tree_t1["tree_nodes"])
            specs.append(
                BaguaPlanSpec(
                    name="def_train1_turbo",
                    family="deferred_train_turbo",
                    steiner_nodes=tnodes,
                    waypoints=frozenset(set(mm.badges) | {t_first} | set(near_s1_camps[:3])),
                    avoid_nodes=frozenset(avoid_t1),
                )
            )

    # 3. Pre-Bagua Early-WM C1-Boss Turbo plans (K = 9: 8 badges + 1 ranked WM tower!)
    ranked_wms = _rank_wm_towers(mm)
    for w_idx, (wt, _, _, _) in enumerate(ranked_wms[:2]):
        held = frozenset(mm.badge_bosses)
        reg_terms = sorted(set(mm.badges) - set(held))
        leaf_terms = sorted(set(held) | {wt})
        avoid_wm = (wm_set - {wt}) | sup_set | non_badge_bosses | train_set
        tree_wm = solve_exact_steiner_tree(
            mm, reg_terms, leaf_terms, avoid=avoid_wm, allow_portals=True, camp_bonus=18.0
        )
        if tree_wm is not None:
            tnodes = frozenset(tree_wm["tree_nodes"])
            specs.append(
                BaguaPlanSpec(
                    name=f"early_wm{w_idx}_prebagua",
                    family="early_wm_c1_prebagua",
                    steiner_nodes=tnodes,
                    waypoints=frozenset(set(reg_terms) | set(near_s1_camps[:2])),
                    avoid_nodes=frozenset(avoid_wm | set(leaf_terms)),
                    wm_tower=wt,
                    held_bosses=held,
                )
            )

    return specs


def _assign_team_goals(
    sim: SimSession,
    goals: set[int],
) -> dict[int, set[int]]:
    """Partition `goals` across unlocked teams by live component & graph proximity so teams never collide."""
    mm = sim.mm
    occ = sim.s.occupied_tiles
    rem = goals - occ
    teams = list(sim.s.unlocked_team_ids)
    if not teams or not rem:
        return {t: set() for t in teams}
    if len(teams) == 1:
        return {teams[0]: set(rem)}

    dists: dict[int, dict[int, int]] = {}
    for t in teams:
        pos = sim.s.team(t).tile_id
        dists[t] = mm.bfs_dist(pos, use_tp=True)

    assigned: dict[int, set[int]] = {t: set() for t in teams}
    load: Counter[int] = Counter()
    # Sort goals from farthest/most isolated first so every team gets a coherent sector
    ordered_goals = sorted(
        rem,
        key=lambda g: -min((dists[t].get(g, 99) for t in teams), default=99),
    )
    for g in ordered_goals:
        g_comp = mm.mg.component_of[g]
        best_t = min(
            teams,
            key=lambda t: (
                dists[t].get(g, 99)
                + (0 if mm.mg.component_of[sim.s.team(t).tile_id] == g_comp else 4)
                + load[t] * 2,
                t,
            ),
        )
        assigned[best_t].add(g)
        load[best_t] += 1

    # Ensure no team is left empty if there are enough goals
    for t in teams:
        if not assigned[t]:
            assigned[t] = set(rem)
    return assigned


def _advance_day_on_plan(
    base_sim: SimSession,
    oracle: ProgressionOracle,
    spec: BaguaPlanSpec,
    *,
    team_order: tuple[int, ...],
    t2_anchor_pref: int | None = None,
) -> SimSession:
    """Simulate one full day of multi-team progression on `spec`, controlling T2 birth & tier sniping."""
    sim = base_sim.clone()
    mm = sim.mm
    t2_req = oracle.unlock_tiers[1][2] if len(oracle.unlock_tiers) >= 2 else _INF
    t2_already = 2 in sim.s.unlocked_team_ids

    # Claim weekly immediately at start of day if T2 is already unlocked or cannot be triggered today
    if sim.s.weekly_pool:
        if t2_already or (sim.s.exp + sim.s.weekly_exp_remaining() < t2_req):
            sim.claim_all_weekly()
        elif t2_anchor_pref is not None and t2_anchor_pref in sim.s.unlocked_team_ids:
            # Explicit birth placement on preferred anchor team right at start of refresh day!
            sim._select(t2_anchor_pref)
            sim.claim_all_weekly()
            t2_already = 2 in sim.s.unlocked_team_ids

    # Determine if a daily-food tier is within snipe range today!
    nxt_tier = oracle.next_food_tier_exp(sim.s.exp)
    snipe_w = 0.0
    if nxt_tier is not None:
        gap = nxt_tier[0] - sim.s.exp
        est_ap = sum(sim.team_ap_avail(t) for t in sim.s.unlocked_team_ids)
        if 0 < gap <= est_ap * 52 + 550:
            snipe_w = 0.28

    # Dynamic active goal set
    def _current_goals() -> tuple[set[int], set[int]]:
        occ = sim.s.occupied_tiles
        rem_wp = set(spec.waypoints) - occ
        avoid = set(spec.avoid_nodes)
        if spec.family == "early_wm_c1_prebagua" and spec.wm_tower is not None:
            # Once all regular waypoints are paved (or WM tower is adjacent to occ and <=3 regular left),
            # release WM tower and then held badge bosses!
            rem_reg_badges = (set(mm.badges) - set(spec.held_bosses)) - occ
            if spec.wm_tower not in occ:
                if len(rem_reg_badges) <= 1:
                    rem_wp.add(spec.wm_tower)
                    avoid.discard(spec.wm_tower)
            else:
                rem_wp |= (set(spec.held_bosses) - occ)
                avoid -= set(spec.held_bosses)
        # Also include Stage-1 camps if still in Stage 1 and close!
        if sim.s.day <= oracle.s1_end:
            for c in mm.camps:
                if c not in occ and any(
                    mm.bfs_dist(sim.s.team(t).tile_id, use_tp=True).get(c, 99) <= 10
                    for t in sim.s.unlocked_team_ids
                ):
                    rem_wp.add(c)
        return rem_wp, avoid

    # Round-robin / ordered team execution so T2 birth or Bagua completion updates assignments live!
    for _round in range(22):
        progressed = False
        cur_teams = [t for t in team_order if t in sim.s.unlocked_team_ids] + [
            t for t in sim.s.unlocked_team_ids if t not in team_order
        ]
        # If close to T2 unlock via tile EXP and `t2_anchor_pref` is specified, let non-anchor stop right before 5900
        # so `t2_anchor_pref` is the team that crosses 5900 and spawns T2 on its tile!
        rem_goals, cur_avoid = _current_goals()
        if not rem_goals and sim.eng.has_bagua(sim.s):
            break
        team_goals = _assign_team_goals(sim, rem_goals if rem_goals else (set(mm.badges) - sim.s.occupied_tiles))

        for tid in cur_teams:
            if sim.eng.has_bagua(sim.s) and spec.family != "early_wm_c1_prebagua":
                # Stop pre-Bagua loop immediately once Bagua completes so Phase 3 takes over cleanly SAME DAY!
                return sim
            if sim.team_ap_avail(tid) <= 0 and mm.d.tiles[sim.s.team(tid).tile_id].type != 901:
                # Check if adjacent 0-AP 901 training is in goals!
                adj_901 = [
                    nb for nb in mm.G.neighbors(sim.s.team(tid).tile_id)
                    if nb not in sim.s.occupied_tiles and mm.d.tiles[nb].type == 901 and nb not in cur_avoid
                ]
                if not adj_901:
                    continue

            # If another team is preferred for T2 birth and EXP is within 60 of 5900, let preferred team cross!
            if (
                not (2 in sim.s.unlocked_team_ids)
                and t2_anchor_pref is not None
                and tid != t2_anchor_pref
                and t2_anchor_pref in sim.s.unlocked_team_ids
                and sim.team_ap_avail(t2_anchor_pref) > 0
                and t2_req - 70 <= sim.s.exp < t2_req
            ):
                continue

            pos = sim.s.team(tid).tile_id
            # Opportunistic 1-step adjacent Stage-1/2 Camp (+300/+250 food, +1 net AP!) or allowed 901 Training (+520 EXP, 0 AP!)
            grabbed_imm = False
            for nb in mm.G.neighbors(pos):
                if nb in sim.s.occupied_tiles or nb in cur_avoid:
                    continue
                nt = mm.d.tiles[nb]
                if nt.type == 306 and _step_capture_single(sim, tid, nb):
                    grabbed_imm = True
                    progressed = True
                    break
                if nt.type == 901 and _step_capture_single(sim, tid, nb):
                    grabbed_imm = True
                    progressed = True
                    break
                if nt.type == 302 and sim.can_trade() and sim.team_ap_avail(tid) > 0 and _step_capture_single(sim, tid, nb):
                    grabbed_imm = True
                    progressed = True
                    break
            if grabbed_imm:
                # Check if weekly pool can now cross T2 on preferred anchor!
                if (
                    not (2 in sim.s.unlocked_team_ids)
                    and sim.s.weekly_pool
                    and sim.s.exp + sim.s.weekly_exp_remaining() >= t2_req
                ):
                    anch = t2_anchor_pref if (t2_anchor_pref in sim.s.unlocked_team_ids) else tid
                    sim._select(anch)
                    sim.claim_all_weekly()
                continue

            # If this team holds active WM in early_wm_c1_prebagua, prioritize held_bosses directly!
            if sim.team_has_wm(tid) and (set(spec.held_bosses) - sim.s.occupied_tiles):
                g_set = set(spec.held_bosses) - sim.s.occupied_tiles
                # Allow Flying Raijin scroll onto a held boss if it avoids portal buff burn or >120 OTM!
                if sim.s.teleport_scrolls > 0:
                    ft = sim.eng.flying_targets(sim.s, tid) & g_set
                    if ft:
                        target_b = sorted(ft)[0]
                        if sim.scroll_and_resolve(tid, target_b, wait_days_if_needed=False):
                            progressed = True
                            continue
            else:
                g_set = team_goals.get(tid) or rem_goals or (set(mm.badges) - sim.s.occupied_tiles)

            if not g_set:
                continue

            ops = _live_shortest_step_toward_goals(
                sim,
                oracle,
                tid,
                g_set,
                preferred_nodes=set(spec.steiner_nodes),
                avoid_nodes=cur_avoid,
                allow_portals=True,
                snipe_exp_weight=snipe_w,
            )
            if ops and _execute_step_ops(sim, tid, ops):
                progressed = True
                if (
                    not (2 in sim.s.unlocked_team_ids)
                    and sim.s.weekly_pool
                    and sim.s.exp + sim.s.weekly_exp_remaining() >= t2_req
                ):
                    anch = t2_anchor_pref if (t2_anchor_pref in sim.s.unlocked_team_ids) else tid
                    sim._select(anch)
                    sim.claim_all_weekly()

        if not progressed:
            break

    if not sim.eng.has_bagua(sim.s):
        _close_day_clean(sim, oracle)
    return sim


def _search_phase2_to_bagua(
    mm: MapModel,
    oracle: ProgressionOracle,
    p1_states: Sequence[SimSession],
    specs: Sequence[BaguaPlanSpec],
    *,
    beam_per_family: int = 16,
    max_bagua_day: int = 18,
) -> dict[str, list[SimSession]]:
    """Run Steiner-Chord + Optimal T2-Birth Day Beam from Phase-1 states to Bagua completion."""
    completed_by_family: dict[str, list[SimSession]] = defaultdict(list)

    for spec in specs:
        # Filter Phase-1 states compatible with spec.avoid_nodes (haven't touched forbidden towers/supers)
        frontier = [
            s.clone()
            for s in p1_states
            if not (s.s.occupied_tiles & (set(spec.avoid_nodes) - set(spec.held_bosses) - ({spec.wm_tower} if spec.wm_tower else set())))
        ][:14]

        for _day_step in range(max_bagua_day):
            if not frontier:
                break
            nxt_pool: list[SimSession] = []
            for st in frontier:
                if st.eng.has_bagua(st.s):
                    completed_by_family[spec.family].append(st)
                    continue
                if st.s.day > max_bagua_day:
                    continue

                t2_req = oracle.unlock_tiers[1][2] if len(oracle.unlock_tiers) >= 2 else _INF
                near_t2 = (2 not in st.s.unlocked_team_ids) and (
                    st.s.exp + st.s.weekly_exp_remaining() + 750 >= t2_req
                )
                if near_t2:
                    # Explicitly branch on WHICH team spawns T2 (`T0` vs `T1`) and team execution order!
                    branch_opts = [((0, 1), 0), ((1, 0), 1), ((0, 1), None)]
                else:
                    branch_opts = [((0, 1, 2), None), ((1, 0, 2), None)]

                for order, anch in branch_opts:
                    child = _advance_day_on_plan(st, oracle, spec, team_order=order, t2_anchor_pref=anch)
                    if child.eng.has_bagua(child.s):
                        completed_by_family[spec.family].append(child)
                    elif child.s.day <= max_bagua_day:
                        nxt_pool.append(child)

            # Beam prune `nxt_pool` for this spec
            def _p2_rank(sim: SimSession) -> float:
                proj, _, _ = oracle.projected_rollover_97(mm, sim)
                rem_b = len(set(mm.badges) - sim.s.occupied_tiles)
                # Minimum distance sum from unlocked teams to remaining badges
                d_rem = 0
                for b in set(mm.badges) - sim.s.occupied_tiles:
                    d_rem += min(
                        (mm.bfs_dist(sim.s.team(t).tile_id, use_tp=True).get(b, 40) for t in sim.s.unlocked_team_ids),
                        default=40,
                    )
                return (
                    float(proj)
                    + float(sim.camp_food_gained) * 1.05
                    + 2.8 * float(sim.s.pure_exp)
                    - 1.35 * float(sim.total_otm)
                    - 155.0 * float(rem_b)
                    - 24.0 * float(d_rem)
                    + 220.0 * float(len(sim.s.unlocked_team_ids))
                )

            dedup: dict[tuple[Any, ...], tuple[float, SimSession]] = {}
            for cand in nxt_pool:
                k = v4_state_key(cand)
                sc = _p2_rank(cand)
                if k not in dedup or sc > dedup[k][0]:
                    dedup[k] = (sc, cand)
            frontier = [x[1] for x in sorted(dedup.values(), key=lambda x: x[0], reverse=True)[:beam_per_family]]

    # Deduplicate & rank completed Bagua states per family
    out: dict[str, list[SimSession]] = {}
    for fam, items in completed_by_family.items():
        dedup_done: dict[tuple[Any, ...], tuple[float, SimSession]] = {}
        for sim in items:
            k = v4_state_key(sim)
            proj, _, _ = oracle.projected_rollover_97(mm, sim)
            sc = (
                float(proj)
                + float(sim.camp_food_gained)
                + 3.0 * float(sim.s.pure_exp)
                - 1.3 * float(sim.total_otm)
                - 190.0 * float(sim.bagua_day or sim.s.day)
            )
            if k not in dedup_done or sc > dedup_done[k][0]:
                dedup_done[k] = (sc, sim)
        out[fam] = [x[1] for x in sorted(dedup_done.values(), key=lambda x: x[0], reverse=True)[: beam_per_family * 2]]
    return out


# ============================================================================
# 6. Phase 3 (Post-Bagua -> Day 25): Camp/Merchant/Rollover & Early-WM Super Beam
# ============================================================================


def _choose_post_bagua_step_for_team(
    sim: SimSession,
    oracle: ProgressionOracle,
    team_id: int,
    *,
    assigned_targets: set[int],
    avoid_nodes: set[int],
    wm_carrier_team: int | None = None,
    wm_target_tower: int | None = None,
    snipe_exp_weight: float = 0.0,
) -> bool:
    """Execute the single highest-value next action for `team_id` in post-Bagua D13..D25."""
    mm = sim.mm
    s = sim.s
    occ = s.occupied_tiles
    pos = s.team(team_id).tile_id
    lam = oracle.marginal_lam
    has_wm = sim.team_has_wm(team_id)
    wm_rem = sim.team_wm_remaining(team_id)

    # 1. Active WM Carrier Mode: spend EVERY charge cleanly on 901 Trainings, Bosses, or L6 tiles!
    if has_wm:
        super_rem = (set(mm.trainings) | set(mm.bosses)) - occ - avoid_nodes
        l6_rem = {
            u for u in mm.G.nodes
            if u not in occ and u not in avoid_nodes and mm.d.tiles[u].type == 201 and (mm.d.tiles[u].level or 0) >= 6
        }
        # Immediate adjacent super-target or L6 tile (0 OTM!)
        adj_best = []
        for nb in mm.G.neighbors(pos):
            if nb in occ or nb in avoid_nodes:
                continue
            nt = mm.d.tiles[nb]
            if nt.type in (305, 306, 304):
                continue
            if nb in super_rem or (nt.type == 201 and (nt.level or 0) >= 6):
                adj_best.append((mm.wm_bonus[nb], mm.ev_ratio[nb], nb))
        if adj_best:
            adj_best.sort(reverse=True)
            for _, _, best_nb in adj_best:
                if _step_capture_single(sim, team_id, best_nb):
                    return True

        # Consider Flying Raijin scroll directly onto an L6 Scroll Boss or 901 Training or L5 Boss!
        if s.teleport_scrolls > 0 and super_rem:
            ft = sim.eng.flying_targets(s, team_id) & super_rem
            if ft:
                # Prefer L6 Scroll Boss (which refunds +1 scroll immediately!) then highest wm_bonus!
                ft_ranked = sorted(
                    ft,
                    key=lambda u: (u in mm.scroll_bosses, mm.wm_bonus[u], -mm.post_cost[u]),
                    reverse=True,
                )
                for u_fly in ft_ranked:
                    if sim.scroll_and_resolve(team_id, u_fly, wait_days_if_needed=False):
                        return True

        # Otherwise path via occupied / high-level bridge WITHOUT burning WM on portals!
        goals_wm = super_rem if super_rem else l6_rem
        if goals_wm:
            ops = _live_shortest_step_toward_goals(
                sim,
                oracle,
                team_id,
                goals_wm,
                avoid_nodes=avoid_nodes | {u for u, _ in mm.wm_towers} | {u for u, _ in mm.supply_towers} | set(mm.camps),
                allow_portals=False,  # Never burn active WM charge on a portal hop!
                snipe_exp_weight=0.35,
            )
            if ops and _execute_step_ops(sim, team_id, ops):
                return True

        # Fallback drain on highest-EXP adjacent fresh tile so `wm_remaining` reaches 0 cleanly before D25!
        adj_any = sorted(
            [
                (mm.wm_bonus[nb], mm.ev_ratio[nb], nb)
                for nb in mm.G.neighbors(pos)
                if nb not in occ and nb not in avoid_nodes and mm.d.tiles[nb].type not in (305, 306, 304)
            ],
            reverse=True,
        )
        for _, _, nb in adj_any:
            if _step_capture_single(sim, team_id, nb):
                return True

    # 2. Designated WM Carrier heading to its assigned `wm_target_tower` (only trigger when <= D22 so all charges drain by D25!)
    if wm_carrier_team == team_id and wm_target_tower is not None and wm_target_tower not in occ and s.day <= 22:
        # Wait until enough food/super-targets or walk straight toward `wm_target_tower`
        ops = _live_shortest_step_toward_goals(
            sim,
            oracle,
            team_id,
            {wm_target_tower},
            avoid_nodes=(avoid_nodes - {wm_target_tower}),
            allow_portals=True,
            snipe_exp_weight=snipe_exp_weight,
        )
        if ops and _execute_step_ops(sim, team_id, ops):
            return True

    # 3. Immediate 0-OTM Adjacent High-Surplus Captures (Camps, allowed 901 Trainings, affordable 302 Merchants!)
    for nb in mm.G.neighbors(pos):
        if nb in occ or nb in avoid_nodes:
            continue
        nt = mm.d.tiles[nb]
        if nt.type == 306 and _step_capture_single(sim, team_id, nb):
            return True
        if nt.type == 901 and _step_capture_single(sim, team_id, nb):
            return True
        if nt.type == 302 and sim.can_trade() and sim.team_ap_avail(team_id) > 0 and _step_capture_single(sim, team_id, nb):
            return True

    if sim.team_ap_avail(team_id) <= 0:
        return False

    # 4. Sector-Assigned Strategic Waypoints (Stage-1/2 Camps, allowed Trainings, Konoha badges, close Merchants)
    rem_assigned = assigned_targets - occ - avoid_nodes
    if rem_assigned:
        ops = _live_shortest_step_toward_goals(
            sim,
            oracle,
            team_id,
            rem_assigned,
            avoid_nodes=avoid_nodes,
            allow_portals=True,
            snipe_exp_weight=snipe_exp_weight,
            camp_bonus=220.0 if s.day <= oracle.s1_end else (185.0 if s.day <= oracle.s2_end else 130.0),
        )
        if ops and _execute_step_ops(sim, team_id, ops):
            return True

    # 5. Pure 0-OTM High-EV Frontier Sweep (L6 -> L5 -> L4 -> positive-EV 203/303 -> 302 Merchant corridors!)
    best_adj: list[tuple[float, int]] = []
    for nb in mm.G.neighbors(pos):
        if nb in occ or nb in avoid_nodes:
            continue
        nt = mm.d.tiles[nb]
        if nt.type == 305:
            continue
        if nt.type == 302 and not sim.can_trade():
            continue
        if not can_take_trial(sim.eng, s, team_id, nt):
            continue
        surplus = float(mm.base_exp[nb]) / lam - float(mm.post_cost[nb])
        # Lookahead bonus for neighbors of L5/L6/302/306 clusters so the team stays inside dense high-EV pockets!
        cluster_bonus = sum(
            6.0
            for nb2 in mm.G.neighbors(nb)
            if nb2 not in occ and nb2 not in avoid_nodes and mm.ev_ratio[nb2] >= 0.345
        )
        snipe_bonus = snipe_exp_weight * float(mm.base_exp[nb])
        best_adj.append((surplus + cluster_bonus + snipe_bonus, nb))

    best_adj.sort(reverse=True)
    for sc_nb, nb in best_adj:
        if sc_nb >= -12.0 and _step_capture_single(sim, team_id, nb):
            return True

    # 6. Low-OTM hop to nearest high-EV cluster (L5/L6/Camp/Merchant) if current pocket is exhausted
    hv_goals = {
        u for u in mm.G.nodes
        if u not in occ
        and u not in avoid_nodes
        and (
            u in mm.camps
            or (u in mm.merchants and sim.can_trade())
            or (mm.d.tiles[u].type == 201 and (mm.d.tiles[u].level or 0) >= 5)
            or (mm.d.tiles[u].type == 203 and mm.ev_ratio[u] > lam + 0.02 and can_take_trial(sim.eng, s, team_id, mm.d.tiles[u]))
        )
    }
    if hv_goals:
        ops = _live_shortest_step_toward_goals(
            sim,
            oracle,
            team_id,
            hv_goals,
            avoid_nodes=avoid_nodes,
            allow_portals=True,
            snipe_exp_weight=snipe_exp_weight,
        )
        if ops and _execute_step_ops(sim, team_id, ops):
            return True

    return False


def _run_phase3_mode_beam(
    mm: MapModel,
    oracle: ProgressionOracle,
    seed_states: Sequence[SimSession],
    *,
    mode: str,
    target_day: int = 25,
    beam_width: int = 18,
    wm_tower_choice: int | None = None,
    allow_supply_tower: int | None = None,
) -> list[SimSession]:
    """Advance post-Bagua states day-by-day through `target_day` (`closed_days == target_day`) under `mode`."""
    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}
    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    train_set = set(mm.trainings)

    if mode == "deferred_strict":
        base_avoid = wm_set | sup_set | non_badge_bosses | train_set
    elif mode == "deferred_train_turbo":
        base_avoid = wm_set | sup_set | non_badge_bosses
    elif mode == "early_wm_c0_super":
        chosen_wm = {wm_tower_choice} if wm_tower_choice is not None else set()
        chosen_sup = {allow_supply_tower} if allow_supply_tower is not None else set()
        base_avoid = (wm_set - chosen_wm) | (sup_set - chosen_sup)
    elif mode == "early_wm_c1_prebagua":
        # Keep remaining untouched WM/Supply towers protected; allow draining active WM on supers!
        base_avoid = wm_set | sup_set
    else:
        raise ValueError(f"Unknown Phase-3 mode: {mode}")

    frontier = [s.clone() for s in seed_states if s.s.day <= target_day + 1][:beam_width]

    while frontier and any(s.s.day <= target_day for s in frontier):
        nxt_gen: list[SimSession] = []
        for st in frontier:
            if st.s.day > target_day:
                nxt_gen.append(st)
                continue

            # Test 2 team-priority orders + camp-focus vs high-EV-rollover focus!
            variants: list[tuple[tuple[int, ...], bool]] = [
                ((0, 1, 2), True),
                ((2, 1, 0), False),
            ]
            if st.s.day <= oracle.s1_end + 1 or st.s.exp < oracle.max_food_exp:
                variants.append(((1, 2, 0), True))

            for t_order, aggressive_camps in variants:
                sim = st.clone()
                if sim.s.weekly_pool:
                    sim.claim_all_weekly()

                # Check tier-snipe proximity at start of day
                nxt_tier = oracle.next_food_tier_exp(sim.s.exp)
                snipe_w = 0.0
                if nxt_tier is not None:
                    gap = nxt_tier[0] - sim.s.exp
                    if 0 < gap <= 2200:
                        snipe_w = 0.30 if gap <= 900 else 0.14

                # Pick WM carrier if in `early_wm_c0_super` and `wm_tower_choice` not yet taken
                wm_carrier: int | None = None
                if mode == "early_wm_c0_super" and wm_tower_choice is not None and wm_tower_choice not in sim.s.occupied_tiles:
                    d_wt = mm.bfs_dist(wm_tower_choice, use_tp=True)
                    wm_carrier = min(
                        sim.s.unlocked_team_ids,
                        key=lambda t: d_wt.get(sim.s.team(t).tile_id, 99),
                    )

                # Build strategic waypoint pool for non-WM teams
                strategic_goals: set[int] = set()
                if aggressive_camps or sim.s.day <= oracle.s2_end:
                    # Include all Camps reachable within reasonable steps during Stage 1/2 (300f / 250f!)
                    max_camp_dist = 26 if sim.s.day <= oracle.s2_end else 8
                    for c in mm.camps:
                        if c not in sim.s.occupied_tiles and any(
                            mm.bfs_dist(sim.s.team(t).tile_id, use_tp=True).get(c, 99) <= max_camp_dist
                            for t in sim.s.unlocked_team_ids
                        ):
                            strategic_goals.add(c)

                # Include Konoha badges (+10% patrol CP!) if close
                if not sim.eng.has_konoha_badge_set(sim.s):
                    for kt in oracle.konoha_tiles:
                        if kt not in sim.s.occupied_tiles and any(
                            mm.bfs_dist(sim.s.team(t).tile_id, use_tp=True).get(kt, 99) <= 10
                            for t in sim.s.unlocked_team_ids
                        ):
                            strategic_goals.add(kt)

                if mode == "deferred_train_turbo":
                    strategic_goals |= (train_set - sim.s.occupied_tiles)
                if allow_supply_tower is not None and allow_supply_tower not in sim.s.occupied_tiles and sim.s.day <= 21:
                    strategic_goals.add(allow_supply_tower)

                # Close affordable merchants within <=4 steps
                if sim.can_trade():
                    for m_tid in mm.merchants:
                        if m_tid not in sim.s.occupied_tiles and any(
                            mm.bfs_dist(sim.s.team(t).tile_id, use_tp=False).get(m_tid, 99) <= 4
                            for t in sim.s.unlocked_team_ids
                        ):
                            strategic_goals.add(m_tid)

                # Dynamic avoid set: in `early_wm_c0_super`, protect supers from NON-WM teams until WM is active!
                for _step_round in range(24):
                    moved = False
                    assigned = _assign_team_goals(sim, strategic_goals)
                    for tid in t_order:
                        if tid not in sim.s.unlocked_team_ids:
                            continue
                        cur_avoid = set(base_avoid)
                        if mode in ("early_wm_c0_super", "early_wm_c1_prebagua") and not sim.team_has_wm(tid):
                            # Non-WM teams must NOT steal super-targets from the WM carrier!
                            cur_avoid |= non_badge_bosses | train_set
                        if _choose_post_bagua_step_for_team(
                            sim,
                            oracle,
                            tid,
                            assigned_targets=assigned.get(tid, set()),
                            avoid_nodes=cur_avoid,
                            wm_carrier_team=wm_carrier,
                            wm_target_tower=wm_tower_choice,
                            snipe_exp_weight=snipe_w,
                        ):
                            moved = True
                    if not moved:
                        break

                _close_day_clean(sim, oracle)
                nxt_gen.append(sim)

        # Rank & prune `nxt_gen`
        def _p3_score(sim: SimSession) -> float:
            proj, _, _ = oracle.projected_rollover_97(mm, sim)
            strat = oracle.post_horizon_strategic_bounds(mm, sim.s)
            camps_left = len(mm.camps) - sum(1 for c in mm.camps if c in sim.s.occupied_tiles)
            # Penalize leftover active WM charges as we approach `target_day` so all charges spend cleanly!
            dangling_pen = 0.0
            if sim.s.day >= target_day:
                dangling_pen = 180.0 * float(strat["active_wm_charges"])
            return (
                float(proj)
                + float(sim.camp_food_gained)
                + float(camps_left * 155)
                + float(sim.supply_saved + strat["post_supply_0otm_ub"])
                - 1.30 * float(sim.total_otm)
                + 3.0 * float(sim.s.pure_exp + strat["post_wm_ub"])
                + 3.0 * float(sim.s.food) * oracle.marginal_lam
                + 55.0 * float(sim.s.teleport_scrolls)
                - dangling_pen
            )

        dedup: dict[tuple[Any, ...], tuple[float, SimSession]] = {}
        for cand in nxt_gen:
            k = v4_state_key(cand)
            sc = _p3_score(cand)
            if k not in dedup or sc > dedup[k][0]:
                dedup[k] = (sc, cand)
        frontier = [x[1] for x in sorted(dedup.values(), key=lambda x: x[0], reverse=True)[:beam_width]]

    return [s for s in frontier if s.s.day == target_day + 1]


# ============================================================================
# 7. Top-K Pareto Selection, Wave-2 Public API & Exporter
# ============================================================================


def _select_pareto_top_k(
    verified_pool: list[tuple[SimSession, dict[str, Any]]],
    top_k: int = 10,
) -> list[tuple[SimSession, dict[str, Any]]]:
    """Select `top_k` Pareto-diverse verified D25 prefixes spanning strategies and all 4 axes."""
    if len(verified_pool) <= top_k:
        return sorted(verified_pool, key=lambda x: x[1]["coupled_97d_score"], reverse=True)

    chosen: list[tuple[SimSession, dict[str, Any]]] = []
    used_sha: set[str] = set()

    def _add_best(pred: Callable[[dict[str, Any]], bool], key_fn: Callable[[dict[str, Any]], Any]) -> None:
        if len(chosen) >= top_k:
            return
        cands = [item for item in verified_pool if item[1]["state_sha256"] not in used_sha and pred(item[1])]
        if not cands:
            return
        winner = max(cands, key=lambda item: key_fn(item[1]))
        used_sha.add(winner[1]["state_sha256"])
        chosen.append(winner)

    # 1. Anchor champions for each major strategy regime (with low OTM <= 500 preferred!)
    for strat_prefix in ("deferred_strict", "deferred_train_turbo", "early_wm_c0_super", "early_wm_c1_prebagua"):
        _add_best(
            lambda m, sp=strat_prefix: m["strategy"].startswith(sp) and m["otm"] <= 500 and m["active_wm_charges"] == 0,
            lambda m: (m["coupled_97d_score"], m["cumulative_score"]),
        )
        if not any(x[1]["strategy"].startswith(strat_prefix) for x in chosen):
            _add_best(
                lambda m, sp=strat_prefix: m["strategy"].startswith(sp),
                lambda m: (m["coupled_97d_score"], m["cumulative_score"]),
            )

    # 2. Extreme champions on each individual breakthrough axis:
    #    (i) Highest Prompt Cumulative Score
    _add_best(lambda m: m["otm"] <= 500, lambda m: (m["cumulative_score"], m["coupled_97d_score"]))
    #    (ii) Highest Projected 97-Day Rollover Food
    _add_best(lambda m: m["otm"] <= 500, lambda m: (m["projected_rollover_97"], m["coupled_97d_score"]))
    #    (iii) Highest D1-D25 Camp Food
    _add_best(lambda m: m["otm"] <= 500, lambda m: (m["camp_food"], m["coupled_97d_score"]))
    #    (iv) Lowest D1-D25 OTM (among strong trajectories)
    _add_best(
        lambda m: m["projected_rollover_97"] >= 146000 and m["camp_food"] >= 3550,
        lambda m: (-m["otm"], m["coupled_97d_score"]),
    )
    #    (v) Earliest Bagua Day
    _add_best(lambda m: m["otm"] <= 500, lambda m: (-(m["bagua_day"] or 99), m["coupled_97d_score"]))

    # 3. Fill remaining slots by alternating `coupled_97d_score` and `cumulative_score` with topological diversity
    strat_counts = Counter(x[1]["strategy"] for x in chosen)
    rem_sorted = sorted(
        [x for x in verified_pool if x[1]["state_sha256"] not in used_sha],
        key=lambda x: (
            x[1]["otm"] <= 500,
            x[1]["active_wm_charges"] == 0,
            0.55 * x[1]["coupled_97d_score"] + 0.45 * x[1]["cumulative_score"],
        ),
        reverse=True,
    )
    for cap_per_strat in (3, 5, 99):
        for item in rem_sorted:
            if len(chosen) >= top_k:
                break
            sha = item[1]["state_sha256"]
            st_name = item[1]["strategy"]
            if sha in used_sha or strat_counts[st_name] >= cap_per_strat:
                continue
            used_sha.add(sha)
            strat_counts[st_name] += 1
            chosen.append(item)

    chosen.sort(key=lambda x: (x[1]["coupled_97d_score"], x[1]["cumulative_score"]), reverse=True)
    return chosen[:top_k]


def generate_lv1_pareto_prefixes(
    mm: MapModel,
    *,
    target_day: int = 25,
    top_k: int = 10,
    strategies: Sequence[str] = (
        "deferred_strict",
        "deferred_train_turbo",
        "early_wm_c0_super",
        "early_wm_c1_prebagua",
    ),
    beam_width: int = 20,
    verbose: bool = False,
) -> list[tuple[SimSession, dict[str, Any]]]:
    """Public Wave-2 API: discover & strictly verify top Pareto-diverse Lv1 D1..`target_day` prefixes.

    Every returned `(sim, meta)` pair has:
      - `sim.s.day == target_day + 1` (`closed_days == target_day`),
      - `sim.eng.has_bagua(sim.s) == True`,
      - 100% verified on `make_season_engine` (`allow_gaps=False`),
      - ready for `existing_bridge.finish_from_prefix(sim)` or Wave-2 macro/sweep fusion.
    """
    if mm.purchase_exp != 0:
        raise ValueError(f"generate_lv1_pareto_prefixes expects Lv1 (purchase_exp=0), got {mm.purchase_exp}")

    t0 = time.perf_counter()
    oracle = ProgressionOracle.from_map_model(mm)
    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}

    # Phase 1: D1 -> T1 unlock
    p1_states = _search_phase1_to_t1_unlock(
        mm,
        oracle,
        avoid_towers=wm_set | sup_set,
        keep=max(28, beam_width * 2),
    )
    if verbose:
        print(f"[Phase 1] {len(p1_states)} diverse T1-unlocked states in {time.perf_counter() - t0:.2f}s", flush=True)

    # Phase 2: T1 unlock -> Bagua completion
    all_specs = _build_bagua_plan_specs(mm, oracle)
    needed_fams = set()
    if "deferred_strict" in strategies or "early_wm_c0_super" in strategies:
        needed_fams.add("deferred_strict")
    if "deferred_train_turbo" in strategies:
        needed_fams.add("deferred_train_turbo")
    if "early_wm_c1_prebagua" in strategies:
        needed_fams.add("early_wm_c1_prebagua")

    active_specs = [sp for sp in all_specs if sp.family in needed_fams]
    bagua_by_fam = _search_phase2_to_bagua(
        mm,
        oracle,
        p1_states,
        active_specs,
        beam_per_family=max(12, beam_width),
    )
    if verbose:
        counts_str = {k: len(v) for k, v in bagua_by_fam.items()}
        print(f"[Phase 2] Bagua-complete states by family: {counts_str} ({time.perf_counter() - t0:.2f}s)", flush=True)

    # Phase 3: Post-Bagua -> target_day across requested strategies
    raw_candidates: list[tuple[str, SimSession]] = []

    if "deferred_strict" in strategies and bagua_by_fam.get("deferred_strict"):
        res_ds = _run_phase3_mode_beam(
            mm,
            oracle,
            bagua_by_fam["deferred_strict"],
            mode="deferred_strict",
            target_day=target_day,
            beam_width=beam_width,
        )
        raw_candidates.extend(("deferred_strict", s) for s in res_ds)

    if "deferred_train_turbo" in strategies:
        seeds_dt = list(bagua_by_fam.get("deferred_train_turbo", ())) + list(bagua_by_fam.get("deferred_strict", ())[:8])
        if seeds_dt:
            res_dt = _run_phase3_mode_beam(
                mm,
                oracle,
                seeds_dt,
                mode="deferred_train_turbo",
                target_day=target_day,
                beam_width=beam_width,
            )
            raw_candidates.extend(("deferred_train_turbo", s) for s in res_dt)

    if "early_wm_c0_super" in strategies and bagua_by_fam.get("deferred_strict"):
        ranked_wms = _rank_wm_towers(mm)
        for w_idx, (wt, _, _, _) in enumerate(ranked_wms):
            res_wm = _run_phase3_mode_beam(
                mm,
                oracle,
                bagua_by_fam["deferred_strict"][:12],
                mode="early_wm_c0_super",
                target_day=target_day,
                beam_width=max(12, beam_width - 4),
                wm_tower_choice=wt,
                allow_supply_tower=None,
            )
            raw_candidates.extend((f"early_wm_c0_super_w{w_idx}", s) for s in res_wm)

    if "early_wm_c1_prebagua" in strategies and bagua_by_fam.get("early_wm_c1_prebagua"):
        res_c1 = _run_phase3_mode_beam(
            mm,
            oracle,
            bagua_by_fam["early_wm_c1_prebagua"],
            mode="early_wm_c1_prebagua",
            target_day=target_day,
            beam_width=beam_width,
        )
        raw_candidates.extend(("early_wm_c1_prebagua", s) for s in res_c1)

    if verbose:
        print(f"[Phase 3] {len(raw_candidates)} raw D{target_day} candidates ({time.perf_counter() - t0:.2f}s)", flush=True)

    # Strictly verify EVERY candidate on `make_season_engine` (`allow_gaps=False`)
    verified_pool: list[tuple[SimSession, dict[str, Any]]] = []
    seen_sha: set[str] = set()
    use_strict_se = (
        make_season_engine(mm.season_id, start_grid_override=mm.start_tile).season_days == mm.playable_days
    )
    for strat_tag, sim in raw_candidates:
        sha = v4_state_sha256(sim)
        if sha in seen_sha:
            continue
        meta = compute_exact_prefix_metrics(
            mm,
            oracle,
            sim.lines,
            strategy_tag=strat_tag,
            strict_season_engine=use_strict_se,
        )
        if meta["closed_days"] != target_day or meta["bagua_day"] is None:
            continue
        seen_sha.add(sha)
        verified_pool.append((sim, meta))

    selected = _select_pareto_top_k(verified_pool, top_k=top_k)
    if verbose:
        print(
            f"[Done] Verified {len(verified_pool)} unique D{target_day} prefixes, "
            f"selected top {len(selected)} in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    return selected


def export_pareto_prefixes(
    mm: MapModel,
    pareto_items: Sequence[tuple[SimSession, dict[str, Any]]],
    out_dir: str | Path,
    *,
    target_day: int = 25,
) -> dict[str, Any]:
    """Export top Pareto D25 prefixes (`.txt` + `.json`) and re-verify every `.txt` from disk."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    for rank, (sim, meta) in enumerate(pareto_items, 1):
        stem = f"lv1_d{target_day}_rank{rank:02d}_{meta['strategy']}"
        txt_file = out_path / f"{stem}.txt"
        json_file = out_path / f"{stem}.json"

        txt_content = "\n".join(sim.lines) + "\n"
        txt_file.write_text(txt_content, encoding="utf-8")

        # Re-verify strictly from disk via `make_season_engine(..., allow_gaps=False)`!
        disk_check = verify_d25_prefix_strict(
            txt_file,
            season_id=mm.season_id,
            start_grid_override=mm.start_tile,
            target_day=target_day,
            tower_buff_override=mm.tower_buff_override,
        )
        for key in (
            "day",
            "pure_exp",
            "level",
            "rollover_so_far",
            "projected_rollover_97",
            "bagua_day",
            "camp_food",
            "camps_left",
            "otm",
            "t1_unlock_day",
            "t2_unlock_day",
        ):
            if disk_check[key] != meta[key]:
                raise AssertionError(f"Disk verification mismatch on {key}: {disk_check[key]} != {meta[key]}")

        payload = dict(meta)
        payload["rank"] = rank
        payload["route_file"] = txt_file.name
        payload["action_sha256"] = hashlib.sha256(txt_content.encode("utf-8")).hexdigest()
        payload["verified_on_make_season_engine"] = True
        json_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest_entries.append(payload)

    summary_doc = {
        "season_id": mm.season_id,
        "map_id": mm.d.map["map_id"],
        "start_tile": mm.start_tile,
        "starting_food": mm.s0.food,
        "purchase_exp": mm.purchase_exp,
        "playable_days": mm.playable_days,
        "target_day": target_day,
        "engine_seal": RULES_ENGINE_SEAL_VERSION,
        "count": len(manifest_entries),
        "prefixes": manifest_entries,
    }
    (out_path / "pareto_summary.json").write_text(
        json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_doc


# ============================================================================
# 8. CLI Entry Point (Zero-Seed Guarded)
# ============================================================================


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=25)
    parser.add_argument("--start-grid", type=int, default=None)
    parser.add_argument("--starting-food", type=int, default=None)
    parser.add_argument("--target-day", type=int, default=25)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--beam-width", type=int, default=22)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "s25_mega_swarm" / "lv1_openings",
    )
    args = parser.parse_args(argv)

    from rules_engine.season_adapter import S25_HUMAN_START_GRID

    resolved_start = args.start_grid
    if resolved_start is None and int(args.season) == 25:
        resolved_start = S25_HUMAN_START_GRID

    with StrictZeroSeedGuard(args.out_dir):
        mm = MapModel(
            args.season,
            0,
            start_grid_override=resolved_start,
            starting_food=args.starting_food,
        )
        pareto = generate_lv1_pareto_prefixes(
            mm,
            target_day=args.target_day,
            top_k=args.top_k,
            beam_width=args.beam_width,
            verbose=True,
        )
        summary = export_pareto_prefixes(mm, pareto, args.out_dir, target_day=args.target_day)
        print("=" * 96)
        print(
            f"Exported & Strictly Verified {summary['count']} Lv1 D{args.target_day} Prefixes -> {args.out_dir}"
        )
        print("=" * 96)
        for row in summary["prefixes"]:
            rem_tw = [(t["buff"], t["charges"]) for t in row["remaining_towers"]]
            print(
                f"#{row['rank']:02d} [{row['strategy']:24s}] "
                f"Lv{row['level']:3d} EXP={row['pure_exp']:5d} "
                f"Roll97={row['projected_rollover_97']:6d} (so_far={row['rollover_so_far']:5d}, lock={row['rollover_locked_at_max']}) "
                f"Bagua=D{row['bagua_day']} Camp={row['camp_food']:4d} (left={row['camps_left']:2d}) "
                f"OTM={row['otm']:3d} Tax={row['pre_bagua_tax']:4d} WM={row['war_merit_bonus']:4d} "
                f"T1=D{row['t1_unlock_day']}@{row['t1_birth_tile']} T2=D{row['t2_unlock_day']}@{row['t2_birth_tile']} "
                f"Score={row['cumulative_score']:.0f} Coupled97={row['coupled_97d_score']:.0f} RemTw={rem_tw}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
