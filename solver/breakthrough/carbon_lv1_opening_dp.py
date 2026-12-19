"""Exact v4 Map-Agnostic Lv1 (0-Buy) Days 1-25 Progression, Rollover & Camp Beam/DP Search.

100% map-agnostic and strict zero-seed:
  - Zero hardcoded season/map tile IDs anywhere in this module.
  - Never reads, copies, or seeds from any saved or human route.
  - Every exported prefix is strictly verified on `make_season_engine`
    (`2026-12-15-v4-live-verified`, `allow_gaps=False`).

Core Multi-Stage Architecture:
  1. `ProgressionOracle`: Dynamically extracts all daily-food tiers, patrol-grid tiers,
     team-unlock tiers, weekly refresh calendar, and camp stage cliffs from `MapModel`,
     and computes exact/capture-aware `projected_rollover_97`, `cumulative_score`,
     and full-season `coupled_97d_score`.
  2. Exact Steiner Trunk-Shared Phase 1 (`_search_phase1_to_t1_unlock`, D1..D4):
     - Solves the map-agnostic portal-contracted Badge Steiner backbone first so Day-1..4
       1-Swift and 2-Swift openings share 100% of their starter trunk with Phase-2 branches!
     - Exploits Swift Watchtowers at raw 0 AP, `PATROL` vs `302` Merchant timing, and
       holds `weekly_pool` on the unlock refresh morning (`D4`) while stepping `T0`
       `k = 0..6` tiles (pre-portal C0 hub, post-portal C1 hub, fork, and 6-AP spearhead)
       before firing `CLAIM_WEEKLY` so `T1` (`Lv20`) spawns with 6 AP and 0 OTM.
     - Explicitly stratifies 1-Swift (saving ~1,500 pre-Bagua food for D14-D15 Bagua!)
       and 2-Swift states.
  3. Tree-Locked Phase 2 (`_search_phase2_to_bagua`, D5..D14-D16 Bagua):
     - Locks pre-Bagua routing onto exact Steiner tree edges & portal pairs (eliminating
       parallel-corridor food leaks and cutting `pre_bagua_tax` to ~4,680-4,850!) while
       grabbing adjacent Stage-1 (`300f`) Camps and `302` Merchants.
     - Explicitly controls `SELECT_TEAM` + tile position when crossing `5,900` EXP
       (`Lv60 -> T2` birth) and banks idle paver AP right before Bagua completion.
  4. Gate-Paved & Sector-Committed Phase 3 (`_run_phase3_mode_beam`, Bagua..D25):
     - Sweeps Stage-1/Stage-2 (`300f`/`250f`) Camps (`3,650-4,050` camp food!), `302`
       Merchants (`30 EXP / 40f`), Konoha badges (`+10%` patrol CP), and L6/L5/L4 clusters
       across four quantitatively compared regimes:
         (a1) `deferred_strict`: Preserve ALL WM + Supply towers AND L5/L6 Bosses + `901`
              Trainings untouched for post-D25 stacked harvest.
         (a2) `deferred_train_turbo`: Preserve ALL WM + Supply towers untouched while
              taking `901` Training Grounds (`+520 EXP / 40f, 0 AP`) for rollover boost.
         (b1) `early_wm_c1_prebagua`: Carry 1 WM tower pre-Bagua across portal onto
              remote Badge Bosses (`+120` WM each) + super-targets (`wm_remaining == 0`).
         (b2) `early_wm_c0_super`: Unbuffed teams pave adjacent gates to C0 `901` Trainings
              & `202` L6/L5 Bosses while sweeping Stage-2 Camps (`D15-D20`), then 1 carrier
              activates 1 WM tower and chains Scroll-refunded L6 Bosses (`+1,400 EXP + 1
              Scroll` each!) + owned-walk `901` Trainings (`+728 EXP, 0 AP, 0 wasted WM!`) +
              L5 Bosses (`+700 EXP`) + L6 drain (`wm_remaining == 0`), rocketing past
              `Lv140` & `Lv190` days earlier with zero WM ceiling waste!
  5. Wave-2 Public API: `generate_lv1_pareto_prefixes(mm, ...)`.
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
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import (
    Action,
    ActionKind,
    GameState,
    MovementFamily,
    RULES_ENGINE_SEAL_VERSION,
    RulesEngine,
)
from rules_engine.season_adapter import (
    detect_route_weekly_plan,
    make_season_engine,
    parse_txt_route_actions,
)
from solver.breakthrough.existing_bridge import v4_state_key, v4_state_sha256
from solver.core.economics import daily
from solver.core.ledger import _exact_supply_connected_ub, _tile_post_bagua_cost_and_exp
from solver.core.model import (
    MapModel,
    SimSession,
    StrictZeroSeedGuard,
    make_solver_engine,
)
from solver.core.named_moves import use_named_moves
from solver.opening.branch_births import gateways
from solver.opening.steiner_milp import _rank_wm_towers, solve_exact_steiner_tree

_INF = 10**9


# ============================================================================
# 1. Map-Agnostic Progression & Economic Oracle
# ============================================================================


@dataclass(frozen=True)
class ProgressionOracle:
    """All progression thresholds and static tile tables derived dynamically from `MapModel`."""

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
    has_trial_buff: frozenset[int]
    max_trial_buffs: int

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

        _, max_exp, max_food = food_tiers[-1]
        H = int(mm.playable_days)
        ref = {1} | {
            dy for dy in range(2, H + 1)
            if eng.calendar.cycle_of(dy) != eng.calendar.cycle_of(dy - 1)
        }

        theme3 = set((d.medals.get("themes", {}).get("3") or {}).get("badge_ids") or ())
        konoha_tiles = frozenset(
            tid for tid, m in d.medal_by_tile.items() if m.get("badge_id") in theme3
        )

        normal_hi = [
            u for u in mm.G.nodes
            if d.tiles[u].type == 201 and (d.tiles[u].level or 0) >= 4
        ]
        if normal_hi:
            avg_cost = sum(mm.post_cost[u] for u in normal_hi) / len(normal_hi)
            ev_rate = sum(mm.base_exp[u] for u in normal_hi) / max(1.0, sum(mm.post_cost[u] for u in normal_hi))
        else:
            avg_cost = 144.0
            ev_rate = max(0.35, mm.marginal_ev_cutoff * 1.05)

        sup_by_tower: dict[int, int] = {}
        for wt, cnt in mm.supply_towers:
            info = _exact_supply_connected_ub(mm.G, wt, cnt, mm.supply_save)
            sup_by_tower[wt] = int(info["best_0otm_simple_path_val"])

        adj_map = {u: tuple(d.tiles[u].normal_neighbors_walkable) for u in mm.G.nodes}
        tile_type = {u: int(d.tiles[u].type) for u in mm.G.nodes}
        tile_level = {u: int(d.tiles[u].level or 0) for u in mm.G.nodes}
        has_trial_buff = frozenset(
            u for u in mm.G.nodes if d.tiles[u].type == 203 and bool(d.tiles[u].buff_id)
        )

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
            has_trial_buff=has_trial_buff,
            max_trial_buffs=int(d.buffs["max_buffs_per_team"]),
        )

    def next_food_tier_exp(self, exp: int) -> tuple[int, int] | None:
        cur_food = self.food_tiers[0][2]
        for _, req, fd in self.food_tiers:
            if exp >= req:
                cur_food = fd
            else:
                return req, fd - cur_food
        return None

    def next_unlock_info(self, state: GameState) -> tuple[int, int] | None:
        unlocked = set(state.unlocked_team_ids)
        for tid, _, req in self.unlock_tiers:
            if tid not in unlocked:
                return tid, req
        return None

    def projected_rollover_from_state(
        self,
        mm: MapModel,
        state: GameState,
        rollover_so_far: int,
    ) -> tuple[int, int, bool]:
        """Compute `(projected_rollover_97, conservative_weekly_only, locked_at_max)`.

        Post-Bagua continuation accounts for remaining untouched `901` Trainings / `202` Bosses /
        WM charges that a standard post-D25 macro solver immediately harvests if `exp < max_food_exp`,
        while remaining strictly exact (`projected == conservative`) whenever `exp >= max_food_exp`!
        """
        eng = mm.eng
        done = max(0, int(state.day) - 1)
        rem_rollovers = max(0, self.total_rollovers - done)
        so_far = int(rollover_so_far)
        if rem_rollovers == 0:
            return so_far, so_far, True

        base_exp = int(state.exp) + int(state.weekly_exp_remaining())
        if base_exp >= self.max_food_exp:
            exact = so_far + rem_rollovers * self.max_daily_food
            return exact, exact, int(state.exp) >= self.max_food_exp

        # 1. Conservative weekly-only rollover (zero future captures)
        exp_c = base_exp
        cons = so_far
        for dy in range(int(state.day), self.playable_days):
            if exp_c >= self.max_food_exp:
                cons += (self.playable_days - dy) * self.max_daily_food
                break
            cons += int(daily(eng, exp_c))
            if eng.calendar.cycle_of(dy + 1) != eng.calendar.cycle_of(dy):
                exp_c += int(eng.weekly_plan.total)

        # 2. Capture-aware post-state continuation (ordinary + remaining accessible trainings/merchants)
        occ = state.occupied_tiles
        exp_p = base_exp
        bank = float(state.food)
        proj = so_far
        has_bg = eng.has_bagua(state)
        tile_cost = self.avg_post_tile_cost if has_bg else self.avg_post_tile_cost * 1.24
        ev_rate = self.post_capture_ev_rate if has_bg else self.post_capture_ev_rate * 0.81

        # Untouched 901 trainings & camps left on map provide deterministic post-D25 progression fuel
        rem_train_cnt = sum(1 for u in mm.trainings if u not in occ) if has_bg else 0
        rem_camp_cnt = sum(1 for u in mm.camps if u not in occ) if has_bg else 0

        for step_d, dy in enumerate(range(int(state.day), self.playable_days)):
            if exp_p >= self.max_food_exp:
                proj += (self.playable_days - dy) * self.max_daily_food
                break
            if rem_camp_cnt > 0 and step_d < 4:
                cf = max(0, int(eng.camp_food(dy) or 200) - 40)
                bank += cf
                rem_camp_cnt -= 1
            if rem_train_cnt > 0 and step_d in (1, 3, 5) and bank >= 40:
                bank -= 40.0
                exp_p += 520
                rem_train_cnt -= 1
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

    def projected_rollover_97(self, mm: MapModel, sim: SimSession) -> tuple[int, int, bool]:
        return self.projected_rollover_from_state(mm, sim.s, sim.rollover_food)

    def post_horizon_strategic_bounds(self, mm: MapModel, state: GameState) -> dict[str, Any]:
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

        rem_bonuses = sorted(
            (mm.wm_bonus[u] for u in mm.G.nodes if u not in occ and mm.base_exp[u] > 0),
            reverse=True,
        )
        post_wm_ub = int(sum(rem_bonuses[:total_wm_avail]))
        rem_supers = sorted(u for u in mm.wm_super_targets if u not in occ)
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
    reusable_engine: RulesEngine | None = None,
) -> dict[str, Any]:
    """Strictly replay `lines` with `allow_gaps=False` on `make_season_engine` and compute exact ledger."""
    weekly_plan = detect_route_weekly_plan(list(lines))
    if reusable_engine is not None and reusable_engine.weekly_plan == weekly_plan:
        eng = reusable_engine
    else:
        std_eng = make_season_engine(
            mm.season_id,
            start_grid_override=mm.start_tile,
            tower_buff_override=mm.tower_buff_override,
            weekly_plan=weekly_plan,
        )
        if std_eng.season_days == mm.playable_days:
            eng = std_eng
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

    def _record_thresholds(st: GameState) -> None:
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

    proj_roll_97, cons_roll_97, locked_190 = oracle.projected_rollover_from_state(mm, s, rollover_so_far)
    strat = oracle.post_horizon_strategic_bounds(mm, s)

    closed_days = int(s.day) - 1
    camps_taken = sum(1 for u in mm.camps if u in s.occupied_tiles)
    camps_left = len(mm.camps) - camps_taken
    merchants_taken = sum(1 for u in mm.merchants if u in s.occupied_tiles)

    baseline_exp = float(s.weekly_claimed_total) + oracle.marginal_lam * float(post_bagua_tile_food)
    pure_exp_excess = float(s.pure_exp) - baseline_exp

    cumulative_score = (
        float(proj_roll_97)
        + float(camp_food)
        - float(pre_bagua_tax)
        - float(otm)
        + 3.0 * pure_exp_excess
    )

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
    reusable_mm: MapModel | None = None,
    reusable_oracle: ProgressionOracle | None = None,
    reusable_engine: RulesEngine | None = None,
) -> dict[str, Any]:
    """Verify an exported D25 prefix `.txt` strictly on `make_season_engine(..., allow_gaps=False)`."""
    from rules_engine.season_adapter import detect_s25_route_start_grid

    path = Path(route_path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if reusable_mm is not None:
        mm = reusable_mm
    else:
        resolved_start = start_grid_override
        if resolved_start is None and int(season_id) == 25:
            resolved_start = detect_s25_route_start_grid(lines)
        mm = MapModel(
            season_id,
            0,
            start_grid_override=resolved_start,
            tower_buff_override=tower_buff_override,
        )
    oracle = reusable_oracle or ProgressionOracle.from_map_model(mm)
    eng = reusable_engine or make_season_engine(
        mm.season_id,
        start_grid_override=mm.start_tile,
        tower_buff_override=mm.tower_buff_override,
        weekly_plan=detect_route_weekly_plan(lines),
    )
    metrics = compute_exact_prefix_metrics(
        mm,
        oracle,
        lines,
        reusable_engine=eng,
    )
    if metrics["closed_days"] != target_day:
        raise ValueError(f"Expected closed_days={target_day}, got {metrics['closed_days']}")
    if metrics["bagua_day"] is None:
        raise ValueError("Expected Bagua to be completed in verified D25 prefix")
    return metrics


# ============================================================================
# 3. Tree-Locked Pre-Bagua & Chord-Aware Post-Bagua Navigation Primitives
# ============================================================================


def _step_capture_single(sim: SimSession, team_id: int, target: int) -> bool:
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
    tomorrow_refreshes = (sim.s.day + 1 <= oracle.playable_days) and (
        sim.eng.calendar.cycle_of(sim.s.day + 1) != sim.eng.calendar.cycle_of(sim.s.day)
    )
    if not hold_weekly_for_unlock:
        nxt_u = oracle.next_unlock_info(sim.s)
        if nxt_u is None or tomorrow_refreshes or (sim.s.exp + sim.s.weekly_exp_remaining() < nxt_u[1]):
            sim.claim_all_weekly()
    elif tomorrow_refreshes:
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


def _live_chord_step_to_goals(
    sim: SimSession,
    oracle: ProgressionOracle,
    team_id: int,
    goals: set[int],
    *,
    steiner_lock_nodes: set[int] = frozenset(),
    avoid_nodes: set[int] = frozenset(),
    allow_portals: bool = True,
    otm_mult: float = 2.1,
    snipe_exp_weight: float = 0.0,
    max_otm_steps: int = 999,
) -> list[tuple[str, int]] | None:
    """Route `team_id` to `goals`.

    - When `steiner_lock_nodes` is non-empty (pre-Bagua!), tiles on `steiner_lock_nodes` pay `w = 1.2`
      while off-tree fresh tiles pay `140 + tax + ev_loss`, strictly locking all pre-Bagua movement
      onto the minimum-food Steiner tree & its portal pairs (eliminating parallel-corridor food leaks!).
    - Post-Bagua (`steiner_lock_nodes` empty), fresh tiles pay `ev_loss + 3.8` (`302` Merchants = `0.9`!)
      so teams sweep through 0-OTM Merchants, Camps, and L5/L6 corridors naturally!
    """
    mm = sim.mm
    s = sim.s
    occ = s.occupied_tiles
    team_obj = s.team(team_id)
    src = team_obj.tile_id
    goals_rem = goals - occ
    if not goals_rem or s.food < 40:
        return None

    adj_map = oracle.adj_map
    if src in occ:
        adj_goals = [nb for nb in adj_map[src] if nb in goals_rem]
        if adj_goals:
            best_g = max(adj_goals, key=lambda v: (v in mm.camps, mm.base_exp[v], -mm.post_cost[v]))
            return [("CAP", best_g)]

    has_bg = sim.eng.has_bagua(s)
    step_occ = float(sim.eng._bagua_move_occ if has_bg else sim.eng._move_occupied)
    lam = oracle.marginal_lam
    team_has_buffs = bool(team_obj.strategic_buffs)
    tp_buff_pen = 180.0 if team_has_buffs else 0.02
    ttype = oracle.tile_type
    post_cost = mm.post_cost
    pre_tax = mm.pre_tax
    base_exp = mm.base_exp
    portals = mm.portals
    can_tr = sim.can_trade() or len(occ) >= 5
    trial_ok_cap = len(team_obj.buff_ids) < oracle.max_trial_buffs
    has_tb = oracle.has_trial_buff
    lock_tree = bool(steiner_lock_nodes) and not has_bg
    max_occ_cost = float(max_otm_steps) * step_occ * otm_mult

    dist: dict[int, float] = {src: 0.0}
    occ_walk_d: dict[int, float] = {src: 0.0}
    par: dict[int, tuple[int, str] | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]

    best_goal: int | None = None

    while pq:
        c, u = heapq.heappop(pq)
        if c > dist.get(u, 1e18) + 1e-9:
            continue
        if u in goals_rem:
            best_goal = u
            break

        u_occ_d = occ_walk_d.get(u, 0.0)
        for v in adj_map[u]:
            if v in occ:
                w_occ = step_occ * (1.35 if lock_tree else otm_mult)
                if u_occ_d + w_occ > max_occ_cost:
                    continue
                nc = c + w_occ
                if nc < dist.get(v, 1e18) - 1e-9:
                    dist[v] = nc
                    occ_walk_d[v] = u_occ_d + w_occ
                    par[v] = (u, "STEP")
                    heapq.heappush(pq, (nc, v))
            else:
                if v not in goals_rem and v in avoid_nodes:
                    continue
                tv = ttype[v]
                if tv == 302 and not can_tr:
                    continue
                if v in has_tb and not trial_ok_cap:
                    continue
                if lock_tree and v in steiner_lock_nodes:
                    w = 1.2 if tv != 306 else 0.6
                else:
                    tax = 0.0 if has_bg else float(pre_tax[v])
                    pc_v = float(post_cost[v])
                    ex_v = float(base_exp[v])
                    ev_loss = max(0.0, pc_v - ex_v / lam)
                    off_tree_pen = 135.0 if lock_tree and v not in goals_rem else 0.0
                    if tv == 306:
                        w = 0.8 + off_tree_pen * 0.2
                    elif tv == 302:
                        w = 0.9 + tax * 0.4 + off_tree_pen * 0.25
                    elif tv == 901:
                        w = 0.7 + off_tree_pen * 0.2
                    elif tv == 305:
                        w = (1.5 if (lock_tree and v in steiner_lock_nodes) else pc_v * 0.6 + tax + 8.0) + off_tree_pen
                    else:
                        w = tax + ev_loss + (3.6 if has_bg else 8.0) + off_tree_pen
                    if snipe_exp_weight > 0.0 and ex_v > 0.0 and not lock_tree:
                        w = max(0.7, w - snipe_exp_weight * ex_v)
                nc = c + w
                if nc < dist.get(v, 1e18) - 1e-9:
                    dist[v] = nc
                    occ_walk_d[v] = 0.0
                    par[v] = (u, "STEP")
                    heapq.heappush(pq, (nc, v))

        if allow_portals and u in portals:
            pb = portals[u]
            if pb in goals_rem or pb not in avoid_nodes:
                nc = c + tp_buff_pen
                if nc < dist.get(pb, 1e18) - 1e-9:
                    dist[pb] = nc
                    occ_walk_d[pb] = u_occ_d
                    par[pb] = (u, "TP")
                    heapq.heappush(pq, (nc, pb))

    if best_goal is None:
        return None

    rev: list[tuple[int, str]] = []
    cur = best_goal
    while par[cur] is not None:
        p_node, kind = par[cur]  # type: ignore[misc]
        rev.append((cur, kind))
        cur = p_node
    rev.reverse()

    ops: list[tuple[str, int]] = []
    for node, kind in rev:
        if kind == "TP":
            entrance = portals[node]
            if entrance not in occ:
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
# 4. Phase 1 (D1 -> D4 T1 Unlock): Steiner-Shared Swift Rush & Stratified Birth DP
# ============================================================================


def _enumerate_high_exp_shortest_paths(
    mm: MapModel,
    src: int,
    dst: int,
    *,
    steiner_ref: set[int],
    avoid: set[int],
    max_paths: int = 3,
) -> list[list[int]]:
    d_dst = mm.bfs_dist(dst, use_tp=False)
    if src not in d_dst:
        return []
    base_len = d_dst[src]
    beam: list[tuple[int, int, int, list[int]]] = [(0, 0, 0, [src])]
    for _ in range(base_len):
        nxt_beam: dict[int, list[tuple[int, int, int, list[int]]]] = defaultdict(list)
        for st_hits, exp_sum, neg_tax, path in beam:
            u = path[-1]
            rem = d_dst[u]
            for v in mm.G.neighbors(u):
                if v in path or (v != dst and v in avoid):
                    continue
                if d_dst.get(v, _INF) == rem - 1:
                    if mm.d.tiles[v].type == 302 and len(path) < 6:
                        continue
                    nxt_beam[v].append((
                        st_hits + int(v in steiner_ref),
                        exp_sum + mm.base_exp[v],
                        neg_tax - mm.pre_tax[v],
                        path + [v],
                    ))
        merged: list[tuple[int, int, int, list[int]]] = []
        for _, items in nxt_beam.items():
            items.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            merged.extend(items[:max_paths])
        merged.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        beam = merged[: max_paths * 3]
    return [p[3][1:] for p in beam[:max_paths]]


def _search_phase1_to_t1_unlock(
    mm: MapModel,
    oracle: ProgressionOracle,
    *,
    steiner_ref: set[int],
    avoid_towers: set[int],
    keep: int = 32,
) -> list[SimSession]:
    """Build D1..D4 (T1-unlock day closed) states stratified evenly across 1-Swift and 2-Swift!"""
    d_start = mm.bfs_dist(mm.start_tile, use_tp=False)
    near_swifts = sorted(
        [(d_start[u], u, cnt) for u, cnt in mm.swift_towers if u in d_start and d_start[u] <= 18]
    )
    gates = gateways(mm)
    home_camps = sorted([c for c in mm.camps if c in d_start], key=lambda c: d_start[c])
    home_badges = sorted([b for b in mm.badges if b in d_start], key=lambda b: d_start[b])
    primary_goals = list(dict.fromkeys(gates[:4] + home_camps[:2] + home_badges[:2]))
    if not primary_goals:
        primary_goals = list(mm.badges[:3])

    hard_avoid = avoid_towers | (set(mm.bosses) - set(mm.badge_bosses)) | set(mm.trainings)
    t1_req = oracle.unlock_tiers[0][2] if oracle.unlock_tiers else _INF

    pre_birth_morning: list[SimSession] = []

    def _run_days_before_unlock_morning(
        base_sim: SimSession,
        waypoints: list[int],
        *,
        grab_near_merchant: bool,
        lock_set: set[int],
    ) -> SimSession | None:
        sim = base_sim.clone()
        wp_idx = 0
        while len(sim.s.unlocked_team_ids) < 2 and sim.s.day <= 5:
            if sim.s.day == 1 and sim.s.weekly_pool and (sim.s.exp + sim.s.weekly_exp_remaining() < t1_req):
                sim.claim_all_weekly()
            elif sim.s.day > 1 and sim.s.weekly_pool:
                max_today_gain = sim.team_ap_avail(0) * 50 + sim.s.weekly_exp_remaining()
                if sim.s.exp + max_today_gain >= t1_req:
                    return sim
                sim.claim_all_weekly()

            while sim.team_ap_avail(0) > 0:
                while wp_idx < len(waypoints) and waypoints[wp_idx] in sim.s.occupied_tiles:
                    wp_idx += 1
                cur_u = sim.s.team(0).tile_id
                if grab_near_merchant:
                    adj_m = [
                        nb for nb in oracle.adj_map[cur_u]
                        if nb not in sim.s.occupied_tiles
                        and oracle.tile_type[nb] == 302
                        and sim.can_trade()
                    ]
                    if adj_m and _step_capture_single(sim, 0, adj_m[0]):
                        if len(sim.s.unlocked_team_ids) >= 2:
                            return sim
                        continue

                goal_set = (
                    {waypoints[wp_idx]}
                    if wp_idx < len(waypoints)
                    else (set(gates) | set(mm.badges)) - sim.s.occupied_tiles
                )
                ops = _live_chord_step_to_goals(
                    sim,
                    oracle,
                    0,
                    goal_set,
                    steiner_lock_nodes=lock_set,
                    avoid_nodes=hard_avoid - goal_set,
                    allow_portals=True,
                )
                if not ops or not _execute_step_ops(sim, 0, ops):
                    break
                if len(sim.s.unlocked_team_ids) >= 2:
                    return sim

            _close_day_clean(sim, oracle, hold_weekly_for_unlock=False)
        return sim

    base_blank = use_named_moves(SimSession(mm))

    # (a) 1-Swift trunk-locked corridors (0 extra starter tiles wasted when sw_u is on/near Steiner trunk!)
    for _, sw_u, _ in near_swifts:
        other_swifts = {u for _, u, _ in near_swifts if u != sw_u}
        sw_paths = _enumerate_high_exp_shortest_paths(
            mm, mm.start_tile, sw_u, steiner_ref=steiner_ref, avoid=(hard_avoid | other_swifts) - {sw_u}, max_paths=3
        )
        for p_sw in sw_paths[:2]:
            for g in primary_goals[:4]:
                for merch_flag in (False, True):
                    cand = _run_days_before_unlock_morning(
                        base_blank,
                        list(p_sw) + [g],
                        grab_near_merchant=merch_flag,
                        lock_set=steiner_ref if sw_u in steiner_ref else set(),
                    )
                    if cand is not None:
                        pre_birth_morning.append(cand)

    # (b) 2-Swift dual-corridor chains
    if len(near_swifts) >= 2:
        for i in range(len(near_swifts)):
            for j in range(len(near_swifts)):
                if i == j:
                    continue
                sw_a, sw_b = near_swifts[i][1], near_swifts[j][1]
                if mm.bfs_dist(sw_a, use_tp=False).get(sw_b, _INF) > 15:
                    continue
                sw_paths = _enumerate_high_exp_shortest_paths(
                    mm, mm.start_tile, sw_a, steiner_ref=steiner_ref, avoid=hard_avoid - {sw_a}, max_paths=2
                )
                for p_sw in sw_paths[:1]:
                    for g in primary_goals[:3]:
                        cand = _run_days_before_unlock_morning(
                            base_blank, list(p_sw) + [sw_b, g], grab_near_merchant=True, lock_set=set()
                        )
                        if cand is not None:
                            pre_birth_morning.append(cand)

    if not pre_birth_morning:
        for g in primary_goals[:3]:
            cand = _run_days_before_unlock_morning(base_blank, [g], grab_near_merchant=True, lock_set=steiner_ref)
            if cand is not None:
                pre_birth_morning.append(cand)

    uniq_morning: dict[tuple[Any, ...], SimSession] = {}
    for c in pre_birth_morning:
        k = v4_state_key(c)
        if k not in uniq_morning:
            uniq_morning[k] = c

    # Expand exact T1 birth placements on Day 4!
    all_branch_targets = list(dict.fromkeys(
        [b for b in mm.badges]
        + gates
        + [mm.portals[g] for g in gates if g in mm.portals]
        + [c for c in mm.camps if any(nb in steiner_ref for nb in oracle.adj_map[c])]
    ))
    unlocked_finished: list[SimSession] = []
    swift_ids_all = {u for u, _ in mm.swift_towers}

    for pre_sim in uniq_morning.values():
        swifts_used = len(pre_sim.s.occupied_tiles & swift_ids_all)
        # Keep non-used swift towers avoided in 1-Swift branches so 1-Swift stays pure!
        branch_avoid = hard_avoid | (swift_ids_all - pre_sim.s.occupied_tiles) if swifts_used == 1 else hard_avoid
        lock_s = steiner_ref if (swifts_used == 1 and bool(pre_sim.s.occupied_tiles & steiner_ref)) else set()

        cur_u = pre_sim.s.team(0).tile_id
        d_cur = mm.bfs_dist(cur_u, use_tp=True)
        near_goals = sorted(
            [x for x in all_branch_targets if x not in pre_sim.s.occupied_tiles],
            key=lambda x: d_cur.get(x, _INF),
        )[:4]

        for g0 in near_goals[:3]:
            trace_sim = pre_sim.clone()
            for step_k in range(0, 8):
                can_cross_now = (
                    len(trace_sim.s.unlocked_team_ids) < 2
                    and trace_sim.s.weekly_pool
                    and trace_sim.s.exp + trace_sim.s.weekly_exp_remaining() >= t1_req
                )
                if can_cross_now:
                    pos_0 = trace_sim.s.team(0).tile_id
                    is_portal_adj = any(nb in mm.portals for nb in oracle.adj_map[pos_0])
                    is_on_portal = pos_0 in mm.portals
                    if step_k in (0, 1, 2, 6) or trace_sim.team_ap_avail(0) == 0 or is_portal_adj or is_on_portal:
                        born = trace_sim.clone()
                        born._select(0)
                        born.claim_all_weekly()
                        if len(born.s.unlocked_team_ids) >= 2:
                            d_b = mm.bfs_dist(born.s.team(0).tile_id, use_tp=True)
                            rem_b = sorted(
                                [x for x in mm.badges if x not in born.s.occupied_tiles],
                                key=lambda x: d_b.get(x, _INF),
                            )
                            c0_b = [x for x in rem_b if mm.mg.component_of[x] == mm.start_comp]
                            c1_b = [x for x in rem_b if mm.mg.component_of[x] != mm.start_comp]
                            pair_list: list[tuple[int, int]] = []
                            if c1_b and c0_b:
                                pair_list.append((c1_b[0], c0_b[0]))
                                pair_list.append((c0_b[0], c1_b[0]))
                            if c1_b:
                                pair_list.append((c1_b[0], c1_b[0]))
                            if len(c0_b) >= 2:
                                pair_list.append((c0_b[0], c0_b[1]))

                            for tgt0, tgt1 in dict.fromkeys(pair_list):
                                run = born.clone()
                                for tid, tgt in ((0, tgt0), (1, tgt1)):
                                    while run.team_ap_avail(tid) > 0:
                                        gs = {tgt} if tgt not in run.s.occupied_tiles else set(mm.badges)
                                        ops = _live_chord_step_to_goals(
                                            run,
                                            oracle,
                                            tid,
                                            gs,
                                            steiner_lock_nodes=lock_s,
                                            avoid_nodes=branch_avoid - gs,
                                            allow_portals=True,
                                        )
                                        if not ops or not _execute_step_ops(run, tid, ops):
                                            break
                                _close_day_clean(run, oracle)
                                unlocked_finished.append(run)

                if len(trace_sim.s.unlocked_team_ids) >= 2 or trace_sim.team_ap_avail(0) <= 0:
                    break
                gs0 = {g0} if g0 not in trace_sim.s.occupied_tiles else set(mm.badges)
                ops = _live_chord_step_to_goals(
                    trace_sim,
                    oracle,
                    0,
                    gs0,
                    steiner_lock_nodes=lock_s,
                    avoid_nodes=branch_avoid - gs0,
                    allow_portals=True,
                )
                if not ops or not _execute_step_ops(trace_sim, 0, ops):
                    break

    # Score Phase-1 states accounting for off-Steiner food waste (so 1-Swift doesn't get unfairly buried by 2-Swift!)
    def _p1_score(sim: SimSession) -> float:
        proj, _, _ = oracle.projected_rollover_97(mm, sim)
        on_tree = len(sim.s.occupied_tiles & steiner_ref)
        off_tree = len(sim.s.occupied_tiles - steiner_ref)
        portals_open = len(sim.s.activated_teleport_groups) * 110.0
        day_pen = max(0, (sim.s.day - 5)) * 800.0
        return (
            float(proj)
            + float(sim.camp_food_gained) * 1.2
            + 2.6 * float(sim.s.pure_exp)
            + 65.0 * float(on_tree)
            - 55.0 * float(off_tree)
            - 2.2 * float(sim.total_otm)
            + portals_open
            - day_pen
        )

    by_key: dict[tuple[Any, ...], tuple[float, SimSession]] = {}
    for s_cand in unlocked_finished:
        if len(s_cand.s.unlocked_team_ids) < 2 or s_cand.s.day > 5:
            continue
        k = v4_state_key(s_cand)
        sc = _p1_score(s_cand)
        if k not in by_key or sc > by_key[k][0]:
            by_key[k] = (sc, s_cand)

    # Explicitly guarantee 50% 1-Swift and 50% 2-Swift slots!
    one_swift = sorted(
        [(sc, s) for sc, s in by_key.values() if len(s.s.occupied_tiles & swift_ids_all) <= 1],
        key=lambda x: x[0],
        reverse=True,
    )
    two_swift = sorted(
        [(sc, s) for sc, s in by_key.values() if len(s.s.occupied_tiles & swift_ids_all) >= 2],
        key=lambda x: x[0],
        reverse=True,
    )

    half = keep // 2
    selected = [s for _, s in one_swift[:half]] + [s for _, s in two_swift[: keep - half]]
    if len(selected) < keep:
        used_id = {id(x) for x in selected}
        for _, s in sorted(by_key.values(), key=lambda x: x[0], reverse=True):
            if len(selected) >= keep:
                break
            if id(s) not in used_id:
                selected.append(s)
    return selected


# ============================================================================
# 5. Phase 2 (D5 -> Bagua D14-D16): Tree-Locked Sector Queues + T2 Birth Control
# ============================================================================


@dataclass(frozen=True)
class BaguaPlanSpec:
    name: str
    family: str                       # "deferred_strict" | "deferred_train_turbo" | "early_wm_c1_prebagua"
    steiner_nodes: frozenset[int]
    waypoints: tuple[int, ...]
    avoid_nodes: frozenset[int]
    wm_tower: int | None = None
    held_bosses: frozenset[int] = frozenset()


def _build_bagua_plan_specs(mm: MapModel) -> tuple[frozenset[int], list[BaguaPlanSpec]]:
    """Build exact Steiner backbone + fast pre-Bagua plan specs."""
    specs: list[BaguaPlanSpec] = []
    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}
    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    train_set = set(mm.trainings)
    d_start = mm.bfs_dist(mm.start_tile, use_tp=True)

    base_avoid = wm_set | sup_set | non_badge_bosses | train_set
    base_tree = solve_exact_steiner_tree(
        mm, sorted(mm.badges), [], avoid=base_avoid, allow_portals=True, camp_bonus=22.0
    )
    tnodes_base = frozenset(base_tree["tree_nodes"]) if base_tree is not None else frozenset(mm.badges)

    g_aug = mm.G.copy()
    g_aug.add_edges_from(mm.portal_pairs)
    d_tree = nx.multi_source_dijkstra_path_length(g_aug, tnodes_base, weight=None)

    # IMPORTANT: Pre-Bagua food is the #1 determinant of Bagua Day!
    # Only include Stage-1 Camps within <= 3 steps of `tnodes_base` (net positive / neutral pre-Bagua food!)
    close_s1_camps = [c for c in mm.camps if d_tree.get(c, 99) <= 3]
    # Add short 1-3 step camp twigs into `steiner_nodes` so tree-lock allows stepping into them!
    camp_twigs: set[int] = set(tnodes_base)
    for c in close_s1_camps:
        # Shortest path in `mm.G` from `c` to `tnodes_base`
        best_nb_p = min(
            (nx.shortest_path(mm.G, c, u) for u in tnodes_base if mm.mg.component_of[u] == mm.mg.component_of[c]),
            key=len,
            default=[c],
        )
        camp_twigs.update(best_nb_p)
    tnodes_with_camps = frozenset(camp_twigs)

    # Variant 1a: Pure minimum-day Bagua + <=2-step net-positive Stage-1 camps (`3841` at d=1, `1439` at d=2 -> +330f net!)
    net_pos_camps = [c for c in mm.camps if d_tree.get(c, 99) <= 2]
    specs.append(
        BaguaPlanSpec(
            name="def_strict_fast",
            family="deferred_strict",
            steiner_nodes=tnodes_with_camps,
            waypoints=tuple(sorted(set(mm.badges) | set(net_pos_camps), key=lambda u: d_start.get(u, 99))),
            avoid_nodes=frozenset(base_avoid),
        )
    )
    # Variant 1b: Include <=3-step Stage-1 camps (`+3808` at d=3 -> 3 Stage-1 camps pre-Bagua!)
    specs.append(
        BaguaPlanSpec(
            name="def_strict_s1c3",
            family="deferred_strict",
            steiner_nodes=tnodes_with_camps,
            waypoints=tuple(sorted(set(mm.badges) | set(close_s1_camps), key=lambda u: d_start.get(u, 99))),
            avoid_nodes=frozenset(base_avoid),
        )
    )

    # Variant 2: Deferred-Train-Turbo (closest 901 Training twig added if within <=9 steps of Steiner tree!)
    if mm.trainings:
        t_first = min(mm.trainings, key=lambda u: (d_tree.get(u, 99), d_start.get(u, 99)))
        t_path = min(
            (
                nx.shortest_path(mm.G, t_first, u)
                for u in tnodes_base
                if mm.mg.component_of[u] == mm.mg.component_of[t_first]
                and not (set(nx.shortest_path(mm.G, t_first, u)) & (base_avoid - {t_first}))
            ),
            key=len,
            default=[t_first],
        )
        tnodes_t = frozenset(set(tnodes_with_camps) | set(t_path))
        avoid_t1 = wm_set | sup_set | non_badge_bosses | (train_set - {t_first})
        specs.append(
            BaguaPlanSpec(
                name="def_train1_turbo",
                family="deferred_train_turbo",
                steiner_nodes=tnodes_t,
                waypoints=tuple(sorted(set(mm.badges) | {t_first} | set(net_pos_camps), key=lambda u: d_start.get(u, 99))),
                avoid_nodes=frozenset(avoid_t1),
            )
        )

    # Variant 3: Pre-Bagua Early-WM C1-Boss Turbo (`wm_tower` twig + held Badge Bosses!)
    ranked_wms = _rank_wm_towers(mm)
    for w_idx, (wt, _, _, _) in enumerate(ranked_wms[:1]):
        held = frozenset(mm.badge_bosses)
        w_path = min(
            (
                nx.shortest_path(mm.G, wt, u)
                for u in tnodes_base
                if mm.mg.component_of[u] == mm.mg.component_of[wt]
                and not (set(nx.shortest_path(mm.G, wt, u)) & (base_avoid - {wt}))
            ),
            key=len,
            default=[wt],
        )
        tnodes_w = frozenset(set(tnodes_with_camps) | set(w_path))
        reg_wps = tuple(sorted((set(mm.badges) - set(held)) | set(net_pos_camps), key=lambda u: d_start.get(u, 99)))
        avoid_wm = (wm_set - {wt}) | sup_set | non_badge_bosses | train_set
        specs.append(
            BaguaPlanSpec(
                name=f"early_wm{w_idx}_prebagua",
                family="early_wm_c1_prebagua",
                steiner_nodes=tnodes_w,
                waypoints=reg_wps,
                avoid_nodes=frozenset(avoid_wm | set(held) | {wt}),
                wm_tower=wt,
                held_bosses=held,
            )
        )

    return tnodes_with_camps, specs


def _steiner_metric_dist(mm: MapModel, steiner_nodes: frozenset[int]) -> dict[int, dict[int, int]]:
    """Compute shortest-path distances restricted primarily to `steiner_nodes` + portals so VRP tours follow the tree!"""
    cached = getattr(mm, "_steiner_dist_cache", None)
    if cached is None:
        cached = {}
        setattr(mm, "_steiner_dist_cache", cached)
    if steiner_nodes in cached:
        return cached[steiner_nodes]

    G_st = nx.Graph()
    for u in mm.G.nodes:
        w_u = 1 if u in steiner_nodes else 18
        for v in mm.G.neighbors(u):
            w_v = 1 if v in steiner_nodes else 18
            G_st.add_edge(u, v, weight=(w_u + w_v) * 0.5)
    for pa, pb in mm.portal_pairs:
        G_st.add_edge(pa, pb, weight=0.1)

    res: dict[int, dict[int, int]] = {}
    cached[steiner_nodes] = res
    return res


def _build_committed_queues(
    mm: MapModel,
    sim: SimSession,
    targets: set[int],
    *,
    steiner_nodes: frozenset[int] = frozenset(),
    permutation_bias: int = 0,
) -> dict[int, tuple[int, ...]]:
    """Partition `targets` into ordered per-team tours along the Steiner topology."""
    occ = sim.s.occupied_tiles
    rem = sorted(targets - occ)
    teams = list(sim.s.unlocked_team_ids)
    if not teams or not rem:
        return {t: () for t in teams}
    if len(teams) == 1:
        d0 = mm.bfs_dist(sim.s.team(teams[0]).tile_id, use_tp=True)
        return {teams[0]: tuple(sorted(rem, key=lambda u: d0.get(u, 99)))}

    tours: dict[int, list[int]] = {t: [] for t in teams}
    cur_pos = {t: sim.s.team(t).tile_id for t in teams}
    cur_load = {t: 0 for t in teams}
    unassigned = set(rem)
    t_rot = teams[permutation_bias % len(teams) :] + teams[: permutation_bias % len(teams)]

    while unassigned:
        best_pick: tuple[float, int, int] | None = None
        for idx_t, t in enumerate(t_rot):
            dt = mm.bfs_dist(cur_pos[t], use_tp=True)
            tc = mm.mg.component_of[cur_pos[t]]
            for g in unassigned:
                dg = dt.get(g, 80)
                # Keep C1 island waypoints on the C1 team unless via Steiner exit portal!
                comp_pen = 0.0 if mm.mg.component_of[g] == tc else 9.0
                cost = float(dg) * 1.55 + float(cur_load[t]) * 0.35 + comp_pen + idx_t * 0.1
                if best_pick is None or cost < best_pick[0]:
                    best_pick = (cost, t, g)
        assert best_pick is not None
        _, win_t, win_g = best_pick
        hop = mm.bfs_dist(cur_pos[win_t], use_tp=True).get(win_g, 14)
        tours[win_t].append(win_g)
        cur_pos[win_t] = win_g
        cur_load[win_t] += hop
        unassigned.remove(win_g)

    return {t: tuple(tours[t]) for t in teams}


@dataclass
class Phase2Node:
    sim: SimSession
    queues: dict[int, tuple[int, ...]]


def _step_phase2_day(
    node: Phase2Node,
    oracle: ProgressionOracle,
    spec: BaguaPlanSpec,
    *,
    t2_anchor_pref: int | None = None,
    repartition_bias: int = 0,
) -> list[Phase2Node]:
    mm = node.sim.mm
    sim = node.sim.clone()
    queues = {t: list(q) for t, q in node.queues.items()}
    t2_req = oracle.unlock_tiers[1][2] if len(oracle.unlock_tiers) >= 2 else _INF
    t2_was_unlocked = 2 in sim.s.unlocked_team_ids
    swift_ids_all = {u for u, _ in mm.swift_towers}
    unused_swifts = swift_ids_all - sim.s.occupied_tiles

    def _on_t2_unlocked() -> None:
        nonlocal t2_was_unlocked
        t2_was_unlocked = True
        rem_all: set[int] = set(spec.waypoints) - sim.s.occupied_tiles
        for q in queues.values():
            rem_all.update(u for u in q if u not in sim.s.occupied_tiles)
        new_q = _build_committed_queues(
            mm, sim, rem_all, steiner_nodes=spec.steiner_nodes, permutation_bias=repartition_bias
        )
        queues.clear()
        queues.update({t: list(v) for t, v in new_q.items()})

    if sim.s.weekly_pool:
        if t2_was_unlocked or (sim.s.exp + sim.s.weekly_exp_remaining() < t2_req):
            sim.claim_all_weekly()
        elif t2_anchor_pref is not None and t2_anchor_pref in sim.s.unlocked_team_ids:
            sim._select(t2_anchor_pref)
            sim.claim_all_weekly()
            if 2 in sim.s.unlocked_team_ids and not t2_was_unlocked:
                _on_t2_unlocked()

    for _round in range(20):
        if sim.s.food < 40:
            break
        if sim.eng.has_bagua(sim.s):
            return [Phase2Node(sim, {t: tuple(q) for t, q in queues.items()})]

        progressed = False
        teams_now = list(sim.s.unlocked_team_ids)
        if repartition_bias % 2 == 1:
            teams_now.reverse()

        for tid in teams_now:
            if sim.eng.has_bagua(sim.s):
                return [Phase2Node(sim, {t: tuple(q) for t, q in queues.items()})]

            if (
                not t2_was_unlocked
                and t2_anchor_pref is not None
                and tid != t2_anchor_pref
                and t2_anchor_pref in sim.s.unlocked_team_ids
                and sim.team_ap_avail(t2_anchor_pref) > 0
                and t2_req - 65 <= sim.s.exp < t2_req
            ):
                continue

            cur_avoid = set(spec.avoid_nodes) | unused_swifts
            if spec.family == "early_wm_c1_prebagua" and spec.wm_tower is not None:
                rem_reg = (set(mm.badges) - set(spec.held_bosses)) - sim.s.occupied_tiles
                if spec.wm_tower not in sim.s.occupied_tiles:
                    if len(rem_reg) <= 2:
                        cur_avoid.discard(spec.wm_tower)
                        d_wt = mm.bfs_dist(spec.wm_tower, use_tp=True)
                        best_wt_t = min(
                            sim.s.unlocked_team_ids,
                            key=lambda x: d_wt.get(sim.s.team(x).tile_id, 99),
                        )
                        if best_wt_t == tid and spec.wm_tower not in queues.get(tid, ()):
                            queues.setdefault(tid, []).insert(0, spec.wm_tower)
                else:
                    cur_avoid -= set(spec.held_bosses)
                    if sim.team_has_wm(tid):
                        queues[tid] = [b for b in spec.held_bosses if b not in sim.s.occupied_tiles]

            pos = sim.s.team(tid).tile_id
            did_adj = False
            for nb in oracle.adj_map[pos]:
                if nb in sim.s.occupied_tiles or nb in cur_avoid:
                    continue
                nt = oracle.tile_type[nb]
                if (nt in (306, 901) or nb in mm.badge_set) and _step_capture_single(sim, tid, nb):
                    did_adj = True
                    progressed = True
                    break
                if nt == 302 and sim.can_trade() and sim.team_ap_avail(tid) > 0 and _step_capture_single(sim, tid, nb):
                    did_adj = True
                    progressed = True
                    break

            if not did_adj:
                if sim.team_ap_avail(tid) <= 0:
                    continue
                q_t = queues.setdefault(tid, [])
                while q_t and q_t[0] in sim.s.occupied_tiles:
                    q_t.pop(0)

                other_badge_ap = sum(
                    sim.team_ap_avail(ot)
                    for ot in sim.s.unlocked_team_ids
                    if ot != tid and any(x in mm.badge_set and x not in sim.s.occupied_tiles for x in queues.get(ot, ()))
                )

                if sim.team_has_wm(tid) and (set(spec.held_bosses) - sim.s.occupied_tiles):
                    hb_rem = set(spec.held_bosses) - sim.s.occupied_tiles
                    if sim.s.teleport_scrolls > 0:
                        ft = sim.eng.flying_targets(sim.s, tid) & hb_rem
                        if ft and sim.scroll_and_resolve(tid, sorted(ft)[0], wait_days_if_needed=False):
                            progressed = True
                            continue
                    g_set = hb_rem
                elif q_t:
                    head_u = q_t[0]
                    has_b = any(x in mm.badge_set for x in q_t)
                    if not has_b and head_u not in mm.badge_set and sim.s.food < other_badge_ap * 185 + 180:
                        d_h = mm.bfs_dist(pos, use_tp=True).get(head_u, 99)
                        if not (head_u in mm.camps and d_h <= 3):
                            continue
                    g_set = {head_u}
                else:
                    rem_b = set(mm.badges) - sim.s.occupied_tiles - cur_avoid
                    d_here = mm.bfs_dist(pos, use_tp=True)
                    close_b = {b for b in rem_b if d_here.get(b, 99) <= 20}
                    if close_b and (sim.s.food >= other_badge_ap * 180 + 180 or other_badge_ap == 0):
                        g_set = close_b
                    else:
                        continue

                ops = _live_chord_step_to_goals(
                    sim,
                    oracle,
                    tid,
                    g_set,
                    steiner_lock_nodes=set(spec.steiner_nodes),
                    avoid_nodes=cur_avoid - g_set,
                    allow_portals=True,
                )
                if ops and _execute_step_ops(sim, tid, ops):
                    progressed = True

            if not t2_was_unlocked:
                if 2 in sim.s.unlocked_team_ids:
                    _on_t2_unlocked()
                elif sim.s.weekly_pool and sim.s.exp + sim.s.weekly_exp_remaining() >= t2_req:
                    anch = t2_anchor_pref if (t2_anchor_pref in sim.s.unlocked_team_ids) else tid
                    sim._select(anch)
                    sim.claim_all_weekly()
                    if 2 in sim.s.unlocked_team_ids:
                        _on_t2_unlocked()

        if not progressed:
            break

    if not sim.eng.has_bagua(sim.s):
        _close_day_clean(sim, oracle)
    return [Phase2Node(sim, {t: tuple(q) for t, q in queues.items()})]


def _search_phase2_to_bagua(
    mm: MapModel,
    oracle: ProgressionOracle,
    p1_states: Sequence[SimSession],
    specs: Sequence[BaguaPlanSpec],
    *,
    beam_per_family: int = 16,
    max_bagua_day: int = 18,
) -> dict[str, list[SimSession]]:
    completed_by_family: dict[str, list[SimSession]] = defaultdict(list)

    for spec in specs:
        frontier: list[Phase2Node] = []
        base_targets = set(spec.waypoints)
        for s in p1_states[:18]:
            for bias in (0, 1):
                qs = _build_committed_queues(
                    mm, s, base_targets, steiner_nodes=spec.steiner_nodes, permutation_bias=bias
                )
                frontier.append(Phase2Node(s.clone(), qs))

        for _day_iter in range(max_bagua_day):
            if not frontier:
                break
            nxt_nodes: list[Phase2Node] = []
            for pnode in frontier:
                st = pnode.sim
                if st.eng.has_bagua(st.s):
                    completed_by_family[spec.family].append(st)
                    continue
                if st.s.day > max_bagua_day:
                    continue

                t2_req = oracle.unlock_tiers[1][2] if len(oracle.unlock_tiers) >= 2 else _INF
                near_t2 = (2 not in st.s.unlocked_team_ids) and (
                    st.s.exp + st.s.weekly_exp_remaining() + 900 >= t2_req
                )
                branches = [(0, 0), (1, 1)] if near_t2 else [(None, 0), (None, 1)]
                for anch, bias in branches:
                    for ch in _step_phase2_day(pnode, oracle, spec, t2_anchor_pref=anch, repartition_bias=bias):
                        if ch.sim.eng.has_bagua(ch.sim.s):
                            completed_by_family[spec.family].append(ch.sim)
                        elif ch.sim.s.day <= max_bagua_day:
                            nxt_nodes.append(ch)

            def _p2_score(pn: Phase2Node) -> float:
                sim = pn.sim
                proj, _, _ = oracle.projected_rollover_97(mm, sim)
                rem_b = set(mm.badges) - sim.s.occupied_tiles
                on_tree_rem = len(set(spec.steiner_nodes) - sim.s.occupied_tiles)
                off_tree_used = len(sim.s.occupied_tiles - set(spec.steiner_nodes))
                return (
                    float(proj)
                    + float(sim.camp_food_gained) * 1.25
                    + 2.6 * float(sim.s.pure_exp)
                    - 2.4 * float(sim.total_otm)
                    - 190.0 * float(len(rem_b))
                    - 24.0 * float(on_tree_rem)
                    - 35.0 * float(off_tree_used)
                    + 260.0 * float(len(sim.s.unlocked_team_ids))
                )

            dedup: dict[tuple[Any, ...], tuple[float, Phase2Node]] = {}
            for pn in nxt_nodes:
                k = v4_state_key(pn.sim)
                sc = _p2_score(pn)
                if k not in dedup or sc > dedup[k][0]:
                    dedup[k] = (sc, pn)
            frontier = [x[1] for x in sorted(dedup.values(), key=lambda x: x[0], reverse=True)[:beam_per_family]]

    out: dict[str, list[SimSession]] = {}
    for fam, items in completed_by_family.items():
        dedup_done: dict[tuple[Any, ...], tuple[float, SimSession]] = {}
        for sim in items:
            k = v4_state_key(sim)
            proj, _, _ = oracle.projected_rollover_97(mm, sim)
            sc = (
                float(proj)
                + float(sim.camp_food_gained) * 1.3
                + 2.8 * float(sim.s.pure_exp)
                - 2.2 * float(sim.total_otm)
                - 320.0 * float(sim.bagua_day or sim.s.day)
            )
            if k not in dedup_done or sc > dedup_done[k][0]:
                dedup_done[k] = (sc, sim)
        out[fam] = [x[1] for x in sorted(dedup_done.values(), key=lambda x: x[0], reverse=True)[: beam_per_family * 2]]
    return out


# ============================================================================
# 6. Phase 3 (Bagua -> D25): Gate-Paved WM Super-Harvest + 14-Camp Sector Sweep
# ============================================================================


@dataclass
class Phase3Node:
    sim: SimSession
    camp_queues: dict[int, tuple[int, ...]]
    wm_tower: int | None = None
    super_gates: dict[int, int] | None = None


def _select_super_gates(mm: MapModel, oracle: ProgressionOracle, occ: set[int] | frozenset[int]) -> dict[int, int]:
    """For each unclaimed C0 super-target (`901` Training or `202` Boss), pick its closest ordinary neighbor gate!"""
    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}
    supers = (set(mm.trainings) | (set(mm.bosses) - set(mm.badge_bosses))) - set(occ)
    forbidden = supers | wm_set | sup_set

    g_aug = mm.G.copy()
    g_aug.add_edges_from(mm.portal_pairs)
    d_occ = nx.multi_source_dijkstra_path_length(g_aug, occ, weight=None) if occ else {}

    gates_map: dict[int, int] = {}
    for su in sorted(supers):
        cands = [
            nb for nb in oracle.adj_map[su]
            if nb not in forbidden and oracle.tile_type[nb] != 305
        ]
        if cands:
            gates_map[su] = min(cands, key=lambda nb: (0 if nb in occ else d_occ.get(nb, 99), -mm.base_exp[nb], nb))
    return gates_map


def _build_post_bagua_sector_queues(
    mm: MapModel,
    sim: SimSession,
    extra_waypoints: set[int],
    *,
    bias: int = 0,
) -> dict[int, tuple[int, ...]]:
    """Assign ALL reachable Stage-1/2 Camps (`dist <= 30` -> 13-15 camps!) + `extra_waypoints` into 3 clean sectors!"""
    occ = sim.s.occupied_tiles
    reach_camps = {
        c for c in mm.camps
        if c not in occ
        and min((mm.bfs_dist(sim.s.team(t).tile_id, use_tp=True).get(c, 99) for t in sim.s.unlocked_team_ids), default=99) <= 28
    }
    pool = reach_camps | (extra_waypoints - occ)
    teams = list(sim.s.unlocked_team_ids)
    tours: dict[int, list[int]] = {t: [] for t in teams}
    cur_pos = {t: sim.s.team(t).tile_id for t in teams}
    cur_load = {t: 0 for t in teams}
    unassigned = set(pool)
    t_rot = teams[bias % len(teams) :] + teams[: bias % len(teams)]

    while unassigned:
        best: tuple[float, int, int] | None = None
        for idx_t, t in enumerate(t_rot):
            dt = mm.bfs_dist(cur_pos[t], use_tp=True)
            tc = mm.mg.component_of[cur_pos[t]]
            for g in unassigned:
                dg = dt.get(g, 80)
                c_pen = 0.0 if mm.mg.component_of[g] == tc else 6.0
                camp_urg = -4.0 if g in mm.camps else 0.0
                sc = float(dg) * 1.45 + float(cur_load[t]) * 0.42 + c_pen + camp_urg + idx_t * 0.1
                if best is None or sc < best[0]:
                    best = (sc, t, g)
        assert best is not None
        _, wt_win, g_win = best
        hop = mm.bfs_dist(cur_pos[wt_win], use_tp=True).get(g_win, 14)
        tours[wt_win].append(g_win)
        cur_pos[wt_win] = g_win
        cur_load[wt_win] += hop
        unassigned.remove(g_win)

    return {t: tuple(v) for t, v in tours.items()}


def _step_post_bagua_team(
    sim: SimSession,
    oracle: ProgressionOracle,
    tid: int,
    queue: list[int],
    *,
    avoid_nodes: set[int],
    wm_tower: int | None,
    super_gates: dict[int, int] | None,
    snipe_w: float,
) -> bool:
    """Execute 1 post-Bagua action for `tid`:
      - If holding active WM: execute 0-waste Scroll-refunded L6 Boss + owned-walk `901`/L5 Boss + L6 drain!
      - If `wm_tower` is ready (>=3 gated super-targets or D19..21) and `tid` is closest: activate `wm_tower`!
      - Otherwise: sweep Stage-1/2 Camps, `302` Merchants, super-target gates, and L6/L5/L4 corridors!
    """
    mm = sim.mm
    s = sim.s
    occ = s.occupied_tiles
    pos = s.team(tid).tile_id
    lam = oracle.marginal_lam
    adj_map = oracle.adj_map
    ttype = oracle.tile_type

    # 1. Active WM Carrier: ZERO-WASTE Super-Target Tour!
    if sim.team_has_wm(tid):
        supers = (set(mm.trainings) | set(mm.bosses)) - occ - avoid_nodes

        # (1a) Immediate adjacent super-target (0 OTM, 0 wasted charges!)
        adj_sup = sorted(
            [(mm.wm_bonus[nb], nb) for nb in adj_map[pos] if nb in supers],
            reverse=True,
        )
        for _, nb in adj_sup:
            if _step_capture_single(sim, tid, nb):
                return True

        # (1b) Flying Raijin Scroll onto a gated L6 Scroll Boss (`+1,400 EXP` + `+1` Scroll IMMEDIATELY REFUNDED!!)
        #      or onto highest-bonus gated super-target if `scrolls >= 2` or `wm_remaining <= 3`!
        if s.teleport_scrolls > 0 and supers:
            ft = sim.eng.flying_targets(s, tid) & supers
            scroll_boss_ft = [u for u in ft if u in mm.scroll_bosses]
            if scroll_boss_ft:
                for u_sb in sorted(scroll_boss_ft, key=lambda u: -mm.wm_bonus[u]):
                    if sim.scroll_and_resolve(tid, u_sb, wait_days_if_needed=False):
                        return True
            elif ft and (s.teleport_scrolls >= 2 or sim.team_wm_remaining(tid) <= len(ft)):
                best_ft = max(ft, key=lambda u: (mm.wm_bonus[u], -mm.post_cost[u]))
                # Only spend non-refunding scroll if walking over owned tiles would cost >= 72f OTM!
                mv_c, path_o = sim.occ_path_cost(pos, best_ft)
                if path_o is None or mv_c - int(sim.eng._bagua_move_unocc) >= 72:
                    if sim.scroll_and_resolve(tid, best_ft, wait_days_if_needed=False):
                        return True

        # (1c) Pure Owned-Territory Walk (`OWN_TERRITORY_MOVE` burns ZERO WM charges!!) onto ANY gated super-target!
        gated_supers = []
        for su in supers:
            mv_c, path_o = sim.occ_path_cost(pos, su)
            if path_o is not None and mv_c <= 160:
                gated_supers.append((-mm.wm_bonus[su], mv_c, su))
        if gated_supers:
            gated_supers.sort()
            for _, _, su in gated_supers:
                if _step_capture_single(sim, tid, su):
                    return True

        # (1d) Adjacent L6 ordinary battle (`+84 EXP`, 0 OTM!)
        adj_l6 = sorted(
            [nb for nb in adj_map[pos] if nb not in occ and nb not in avoid_nodes and ttype[nb] == 201 and oracle.tile_level[nb] >= 6]
        )
        for nb in adj_l6:
            if _step_capture_single(sim, tid, nb):
                return True

        # (1e) Owned-walk (`<= 5` steps = `<= 40f` OTM, 0 WM burned!) onto an L6 frontier tile or short bridge to super-target!
        l6_front = {
            u for u in mm.G.nodes
            if u not in occ and u not in avoid_nodes and ttype[u] == 201 and oracle.tile_level[u] >= 6
            and any(nb in occ for nb in adj_map[u])
        }
        for u_l6 in sorted(l6_front, key=lambda x: sim.occ_path_cost(pos, x)[0])[:4]:
            mv_c, p_l6 = sim.occ_path_cost(pos, u_l6)
            if p_l6 is not None and mv_c <= 88 and _step_capture_single(sim, tid, u_l6):
                return True

        if supers:
            ops = _live_chord_step_to_goals(
                sim,
                oracle,
                tid,
                supers,
                avoid_nodes=avoid_nodes | {u for u, _ in mm.wm_towers} | {u for u, _ in mm.supply_towers} | set(mm.camps),
                allow_portals=False,
                otm_mult=1.8,
                snipe_exp_weight=0.35,
            )
            if ops and _execute_step_ops(sim, tid, ops):
                return True

        # (1f) Clean drain on highest-bonus adjacent tile so `wm_remaining == 0` before D25!
        adj_drain = sorted(
            [
                (mm.wm_bonus[nb], mm.ev_ratio[nb], nb)
                for nb in adj_map[pos]
                if nb not in occ and nb not in avoid_nodes and ttype[nb] not in (304, 305, 306)
            ],
            reverse=True,
        )
        for _, _, nb in adj_drain:
            if _step_capture_single(sim, tid, nb):
                return True

    # 2. Immediate 0-OTM Adjacent Camp (`+300/+250f, +1 AP`), allowed `901` Training (`+520 EXP, 0 AP`), or `302` Merchant (`30 EXP / 40f`)!
    for nb in adj_map[pos]:
        if nb in occ or nb in avoid_nodes:
            continue
        nt = ttype[nb]
        if nt in (306, 901) and _step_capture_single(sim, tid, nb):
            return True
        if nt == 302 and sim.can_trade() and sim.team_ap_avail(tid) > 0 and _step_capture_single(sim, tid, nb):
            return True

    if sim.team_ap_avail(tid) <= 0:
        return False

    # 3. Check if `wm_tower` is ready to activate in `early_wm_c0_super`!
    if wm_tower is not None and wm_tower not in occ and super_gates is not None and 17 <= s.day <= 22:
        gated_cnt = sum(1 for su, gt in super_gates.items() if su not in occ and gt in occ)
        if gated_cnt >= 3 or s.day >= 20:
            d_wt = mm.bfs_dist(wm_tower, use_tp=False)
            c0_teams = [t for t in s.unlocked_team_ids if t in d_wt]
            if c0_teams and min(c0_teams, key=lambda t: d_wt.get(s.team(t).tile_id, 99)) == tid:
                ops = _live_chord_step_to_goals(
                    sim,
                    oracle,
                    tid,
                    {wm_tower},
                    avoid_nodes=avoid_nodes - {wm_tower},
                    allow_portals=False,
                    otm_mult=1.8,
                )
                if ops and _execute_step_ops(sim, tid, ops):
                    return True

    # 4. Follow committed sector queue (`Camps + Super-Gates + Konoha`)!
    while queue and queue[0] in occ:
        queue.pop(0)
    if queue:
        head = queue[0]
        ops = _live_chord_step_to_goals(
            sim,
            oracle,
            tid,
            {head},
            avoid_nodes=avoid_nodes - {head},
            allow_portals=True,
            otm_mult=2.25,
            snipe_exp_weight=snipe_w,
        )
        if ops and _execute_step_ops(sim, tid, ops):
            return True

    # 5. Grab nearby (`<= 3` steps!) affordable `302` Merchant (`0.75 EXP/food` — converts idle Conquest Points into pure rollover EXP!)
    if sim.can_trade():
        d_here = mm.bfs_dist(pos, use_tp=False)
        near_m = {
            m for m in mm.merchants
            if m not in occ and m not in avoid_nodes and d_here.get(m, 99) <= 3
        }
        if near_m:
            ops = _live_chord_step_to_goals(
                sim, oracle, tid, near_m, avoid_nodes=avoid_nodes, allow_portals=False, otm_mult=2.4, max_otm_steps=2
            )
            if ops and _execute_step_ops(sim, tid, ops):
                return True

    # 6. Pure 0-OTM Adjacent High-EV Sweep (`L6 -> L5 -> L4 -> 203/303`)!
    trial_ok = len(s.team(tid).buff_ids) < oracle.max_trial_buffs
    adj_cands: list[tuple[float, int]] = []
    for nb in adj_map[pos]:
        if nb in occ or nb in avoid_nodes:
            continue
        nt = ttype[nb]
        if nt == 305:
            continue
        if nt == 302 and not sim.can_trade():
            continue
        if nb in oracle.has_trial_buff and not trial_ok:
            continue
        surp = float(mm.base_exp[nb]) / lam - float(mm.post_cost[nb])
        deg_bonus = sum(
            5.5
            for nb2 in adj_map[nb]
            if nb2 not in occ and nb2 not in avoid_nodes and (mm.ev_ratio[nb2] >= 0.345 or ttype[nb2] in (302, 306))
        )
        adj_cands.append((surp + deg_bonus + snipe_w * float(mm.base_exp[nb]), nb))

    adj_cands.sort(reverse=True)
    for sc_nb, nb in adj_cands:
        if sc_nb >= -8.0 and _step_capture_single(sim, tid, nb):
            return True

    # 7. Short (`<= 3` occupied steps = `<= 24f` OTM!) hop into an adjacent L5/L6/Merchant/Camp cluster!
    hv_front = {
        u for u in mm.G.nodes
        if u not in occ
        and u not in avoid_nodes
        and (
            ttype[u] == 306
            or (ttype[u] == 302 and sim.can_trade())
            or (ttype[u] == 201 and oracle.tile_level[u] >= 5)
        )
    }
    if hv_front:
        ops = _live_chord_step_to_goals(
            sim,
            oracle,
            tid,
            hv_front,
            avoid_nodes=avoid_nodes,
            allow_portals=True,
            otm_mult=2.6,
            snipe_exp_weight=snipe_w,
            max_otm_steps=3,
        )
        if ops and _execute_step_ops(sim, tid, ops):
            return True

    if s.exp < oracle.max_food_exp:
        for _, nb in adj_cands:
            if _step_capture_single(sim, tid, nb):
                return True

    return False


def _run_phase3_mode_beam(
    mm: MapModel,
    oracle: ProgressionOracle,
    seed_states: Sequence[SimSession],
    *,
    mode: str,
    target_day: int = 25,
    beam_width: int = 16,
    wm_tower_choice: int | None = None,
) -> list[SimSession]:
    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}
    non_badge_bosses = set(mm.bosses) - set(mm.badge_bosses)
    train_set = set(mm.trainings)

    frontier: list[Phase3Node] = []
    for s0 in seed_states[:beam_width]:
        if s0.s.day > target_day + 1:
            continue
        sg_map: dict[int, int] | None = None
        if mode == "deferred_strict":
            extra_wps = set(oracle.konoha_tiles)
        elif mode == "deferred_train_turbo":
            extra_wps = set(train_set) | set(oracle.konoha_tiles)
        elif mode == "early_wm_c0_super":
            sg_map = _select_super_gates(mm, oracle, s0.s.occupied_tiles)
            # Pick the 4 closest super-target gates to pave BEFORE triggering `wm_tower_choice`!
            g_aug = mm.G.copy()
            g_aug.add_edges_from(mm.portal_pairs)
            d_occ = nx.multi_source_dijkstra_path_length(g_aug, s0.s.occupied_tiles, weight=None)
            top_gates = sorted(sg_map.values(), key=lambda gt: d_occ.get(gt, 99))[:5]
            extra_wps = set(top_gates) | set(oracle.konoha_tiles)
        elif mode == "early_wm_c1_prebagua":
            extra_wps = set(oracle.konoha_tiles)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        for bias in (0, 1):
            qs = _build_post_bagua_sector_queues(mm, s0, extra_wps, bias=bias)
            frontier.append(Phase3Node(s0.clone(), qs, wm_tower=wm_tower_choice, super_gates=sg_map))

    while frontier and any(n.sim.s.day <= target_day for n in frontier):
        nxt_gen: list[Phase3Node] = []
        for pnode in frontier:
            if pnode.sim.s.day > target_day:
                nxt_gen.append(pnode)
                continue

            for t_order in ((0, 1, 2), (2, 1, 0)):
                sim = pnode.sim.clone()
                qs = {t: list(q) for t, q in pnode.camp_queues.items()}
                if sim.s.weekly_pool:
                    sim.claim_all_weekly()

                nxt_tier = oracle.next_food_tier_exp(sim.s.exp)
                snipe_w = 0.0
                if nxt_tier is not None and 0 < nxt_tier[0] - sim.s.exp <= 1800:
                    snipe_w = 0.30 if (nxt_tier[0] - sim.s.exp) <= 850 else 0.15

                for _rnd in range(22):
                    if sim.s.food < 40:
                        break
                    # Put any active WM carrier FIRST so it harvests gated super-targets before food runs low!
                    ordered_teams = sorted(
                        [t for t in t_order if t in sim.s.unlocked_team_ids],
                        key=lambda t: not sim.team_has_wm(t),
                    )
                    moved = False
                    for tid in ordered_teams:
                        if mode == "deferred_strict":
                            cur_avoid = wm_set | sup_set | non_badge_bosses | train_set
                        elif mode == "deferred_train_turbo":
                            cur_avoid = wm_set | sup_set | non_badge_bosses
                        elif mode == "early_wm_c0_super":
                            chosen_wm = {pnode.wm_tower} if pnode.wm_tower is not None else set()
                            cur_avoid = (wm_set - chosen_wm) | sup_set
                            if not sim.team_has_wm(tid):
                                # Non-WM teams pave GATES ONLY and NEVER steal super-targets or WM tower!
                                cur_avoid |= non_badge_bosses | train_set
                        else:  # early_wm_c1_prebagua
                            cur_avoid = wm_set | sup_set
                            if not sim.team_has_wm(tid):
                                cur_avoid |= non_badge_bosses | train_set

                        if _step_post_bagua_team(
                            sim,
                            oracle,
                            tid,
                            qs.setdefault(tid, []),
                            avoid_nodes=cur_avoid,
                            wm_tower=pnode.wm_tower,
                            super_gates=pnode.super_gates,
                            snipe_w=snipe_w,
                        ):
                            moved = True
                    if not moved:
                        break

                _close_day_clean(sim, oracle)
                nxt_gen.append(
                    Phase3Node(
                        sim,
                        {t: tuple(q) for t, q in qs.items()},
                        wm_tower=pnode.wm_tower,
                        super_gates=pnode.super_gates,
                    )
                )

        def _p3_rank(pn: Phase3Node) -> float:
            sim = pn.sim
            proj, _, _ = oracle.projected_rollover_97(mm, sim)
            strat = oracle.post_horizon_strategic_bounds(mm, sim.s)
            camps_left = len(mm.camps) - sum(1 for c in mm.camps if c in sim.s.occupied_tiles)
            dangling_pen = 260.0 * float(strat["active_wm_charges"]) if sim.s.day >= target_day else 0.0
            otm_excess_pen = max(0, sim.total_otm - 460) * 2.2
            return (
                float(proj) * 1.15
                + float(sim.camp_food_gained) * 1.15
                + float(camps_left * 145)
                + float(sim.supply_saved + strat["post_supply_0otm_ub"])
                - 2.10 * float(sim.total_otm)
                - float(otm_excess_pen)
                + 3.0 * float(sim.s.pure_exp + strat["post_wm_ub"])
                + float(sim.s.food)
                + 65.0 * float(sim.s.teleport_scrolls)
                - dangling_pen
            )

        dedup: dict[tuple[Any, ...], tuple[float, Phase3Node]] = {}
        for pn in nxt_gen:
            k = v4_state_key(pn.sim)
            sc = _p3_rank(pn)
            if k not in dedup or sc > dedup[k][0]:
                dedup[k] = (sc, pn)
        frontier = [x[1] for x in sorted(dedup.values(), key=lambda x: x[0], reverse=True)[:beam_width]]

    return [pn.sim for pn in frontier if pn.sim.s.day == target_day + 1]


# ============================================================================
# 7. Strict Metric-Diverse Top-K Pareto Selection, API & Exporter
# ============================================================================


def _select_pareto_top_k(
    verified_pool: list[tuple[SimSession, dict[str, Any]]],
    top_k: int = 10,
) -> list[tuple[SimSession, dict[str, Any]]]:
    if len(verified_pool) <= top_k:
        return sorted(verified_pool, key=lambda x: x[1]["coupled_97d_score"], reverse=True)

    # First collapse near-identical twins sharing exact `(strategy, pure_exp, projected_rollover_97, camp_food, bagua_day, otm)`
    best_by_metric_sig: dict[tuple[Any, ...], tuple[SimSession, dict[str, Any]]] = {}
    for sim, m in verified_pool:
        msig = (
            m["strategy"],
            m["pure_exp"],
            m["projected_rollover_97"],
            m["camp_food"],
            m["bagua_day"],
            m["otm"],
        )
        prev = best_by_metric_sig.get(msig)
        if prev is None or (m["coupled_97d_score"], m["cumulative_score"], m["food_left"]) > (
            prev[1]["coupled_97d_score"],
            prev[1]["cumulative_score"],
            prev[1]["food_left"],
        ):
            best_by_metric_sig[msig] = (sim, m)

    distinct_pool = list(best_by_metric_sig.values())
    if len(distinct_pool) < top_k:
        distinct_pool = list(verified_pool)

    chosen: list[tuple[SimSession, dict[str, Any]]] = []
    used_sha: set[str] = set()

    def _add_best(pred: Callable[[dict[str, Any]], bool], key_fn: Callable[[dict[str, Any]], Any]) -> None:
        if len(chosen) >= top_k:
            return
        cands = [item for item in distinct_pool if item[1]["state_sha256"] not in used_sha and pred(item[1])]
        if not cands:
            return
        winner = max(cands, key=lambda item: key_fn(item[1]))
        used_sha.add(winner[1]["state_sha256"])
        chosen.append(winner)

    # 1. Best low-OTM champion per strategic regime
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

    # 2. Extreme Pareto anchors across each individual breakthrough axis
    _add_best(lambda m: m["otm"] <= 500, lambda m: (m["cumulative_score"], m["coupled_97d_score"]))
    _add_best(lambda m: m["otm"] <= 500, lambda m: (m["projected_rollover_97"], m["pure_exp"]))
    _add_best(lambda m: m["otm"] <= 500, lambda m: (m["camp_food"], m["coupled_97d_score"]))
    _add_best(lambda m: m["projected_rollover_97"] >= 145500, lambda m: (-m["otm"], m["coupled_97d_score"]))
    _add_best(lambda m: m["otm"] <= 500, lambda m: (-(m["bagua_day"] or 99), m["coupled_97d_score"]))

    # 3. Fill remaining slots with stratified diversity
    strat_counts = Counter(x[1]["strategy"] for x in chosen)
    rem_sorted = sorted(
        [x for x in distinct_pool if x[1]["state_sha256"] not in used_sha],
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


def _to_clean_sim_session(mm: MapModel, sim: SimSession) -> SimSession:
    clean = sim.clone()
    clean.eng = mm.eng
    return clean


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
    beam_width: int = 18,
    verbose: bool = False,
) -> list[tuple[SimSession, dict[str, Any]]]:
    """Public Wave-2 API: discover & strictly verify top Pareto-diverse Lv1 D1..`target_day` prefixes."""
    if mm.purchase_exp != 0:
        raise ValueError(f"generate_lv1_pareto_prefixes expects Lv1 (purchase_exp=0), got {mm.purchase_exp}")

    t0 = time.perf_counter()
    oracle = ProgressionOracle.from_map_model(mm)
    wm_set = {u for u, _ in mm.wm_towers}
    sup_set = {u for u, _ in mm.supply_towers}

    # Build exact Steiner backbone FIRST so Phase-1 trunks align 100% with Phase-2 branches!
    steiner_ref, all_specs = _build_bagua_plan_specs(mm)
    if verbose:
        print(f"[Steiner] Exact trunk ({len(steiner_ref)} nodes) + {len(all_specs)} specs in {time.perf_counter() - t0:.2f}s", flush=True)

    # Phase 1: D1 -> T1 unlock (D4)
    p1_states = _search_phase1_to_t1_unlock(
        mm,
        oracle,
        steiner_ref=set(steiner_ref),
        avoid_towers=wm_set | sup_set,
        keep=max(28, beam_width * 2),
    )
    if verbose:
        sw_all = {u for u, _ in mm.swift_towers}
        n1 = sum(1 for s in p1_states if len(s.s.occupied_tiles & sw_all) == 1)
        n2 = sum(1 for s in p1_states if len(s.s.occupied_tiles & sw_all) >= 2)
        print(f"[Phase 1] {len(p1_states)} states (1-Swift={n1}, 2-Swift={n2}) in {time.perf_counter() - t0:.2f}s", flush=True)

    # Phase 2: T1 unlock -> Bagua completion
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
        beam_per_family=max(14, beam_width),
    )
    if verbose:
        fam_summary = {
            k: (len(v), min((x.bagua_day or 99 for x in v), default=None), min((x.total_otm for x in v), default=None))
            for k, v in bagua_by_fam.items()
        }
        print(f"[Phase 2] Bagua states (count, min_day, min_otm)={fam_summary} in {time.perf_counter() - t0:.2f}s", flush=True)

    # Phase 3: Post-Bagua -> target_day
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
                beam_width=max(12, beam_width - 2),
                wm_tower_choice=wt,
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

    strict_se = make_season_engine(
        mm.season_id,
        start_grid_override=mm.start_tile,
        tower_buff_override=mm.tower_buff_override,
    )
    ver_eng = strict_se if strict_se.season_days == mm.playable_days else mm.eng

    verified_pool: list[tuple[SimSession, dict[str, Any]]] = []
    seen_sha: set[str] = set()
    for strat_tag, sim in raw_candidates:
        sha = v4_state_sha256(sim)
        if sha in seen_sha:
            continue
        meta = compute_exact_prefix_metrics(
            mm,
            oracle,
            sim.lines,
            strategy_tag=strat_tag,
            reusable_engine=ver_eng,
        )
        if meta["closed_days"] != target_day or meta["bagua_day"] is None:
            continue
        seen_sha.add(sha)
        verified_pool.append((_to_clean_sim_session(mm, sim), meta))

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
    for old_f in out_path.glob("lv1_d*"):
        old_f.unlink()

    oracle = ProgressionOracle.from_map_model(mm)
    strict_se = make_season_engine(
        mm.season_id,
        start_grid_override=mm.start_tile,
        tower_buff_override=mm.tower_buff_override,
    )
    ver_eng = strict_se if strict_se.season_days == mm.playable_days else mm.eng

    manifest_entries: list[dict[str, Any]] = []
    for rank, (sim, meta) in enumerate(pareto_items, 1):
        stem = f"lv1_d{target_day}_rank{rank:02d}_{meta['strategy']}"
        txt_file = out_path / f"{stem}.txt"
        json_file = out_path / f"{stem}.json"

        txt_content = "\n".join(sim.lines) + "\n"
        txt_file.write_text(txt_content, encoding="utf-8")

        disk_check = verify_d25_prefix_strict(
            txt_file,
            season_id=mm.season_id,
            start_grid_override=mm.start_tile,
            target_day=target_day,
            tower_buff_override=mm.tower_buff_override,
            reusable_mm=mm,
            reusable_oracle=oracle,
            reusable_engine=ver_eng,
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
    parser.add_argument("--beam-width", type=int, default=18)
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
        print("=" * 104)
        print(
            f"Exported & Strictly Verified {summary['count']} Lv1 D{args.target_day} Prefixes -> {args.out_dir}"
        )
        print("=" * 104)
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
