"""Coupled spatio-temporal window solver, team-aware suffix rebasing, and surgical LNS operators."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import heapq
from itertools import permutations
import math
import random
import time
from typing import Any, Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

try:
    from ortools.sat.python import cp_model as _cp_model
except ImportError:
    _cp_model = None

from rules_engine import parse_txt_route_actions
from solver.bounds import DominanceTable, admissible_upper_bound, canonicalize_leaf_order
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, FastTeam, _split_day_chunks, replay_route_lines
from solver.master_plan import (
    _bagua_net_food_savings,
    _konoha_marginal_value,
    compute_fractional_food_shadow,
)
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    PERCENT_BASE,
    RouteCandidate,
    SeasonModel,
    TILE_BARRIER,
    TILE_BOSS,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    TILE_WATCHTOWER,
)


@dataclass(frozen=True)
class MacroDirective:
    forbid_bagua: bool = False
    min_bagua_day: int = 1
    blocked_portal_groups: frozenset[int] = frozenset()
    priority_portal_groups: frozenset[int] = frozenset()
    tower_min_day: tuple[tuple[int, int], ...] = ()
    tower_team_hint: tuple[tuple[int, int], ...] = ()
    camp_max_day: tuple[tuple[int, int], ...] = ()
    defer_weekly_for_spawn: bool = False
    prioritize_konoha: bool = False
    force_scroll_before_boss: bool = True
    balance_trials_across_teams: bool = False
    protect_wm_strict: bool = False
    protect_supply_strict: bool = False
    prize_jitter: float = 0.0


@dataclass(frozen=True)
class _WindowBlueprint:
    selected_mask: int
    target_day_by_idx: dict[int, int]
    use_bagua: bool
    bagua_target_day: int | None
    active_portal_mask: int
    wm_target_mask: int
    supply_target_mask: int
    food_shadow: float
    ap_shadow: float


class _LinearMIP:
    def __init__(self) -> None:
        self._lbs: list[float] = []
        self._ubs: list[float] = []
        self._is_int: list[bool] = []
        self._obj: list[float] = []
        self._rows: list[tuple[list[int], list[float], float, float]] = []

    def add_var(self, lb: float = 0.0, ub: float = 1.0, *, is_int: bool = True, obj: float = 0.0) -> int:
        self._lbs.append(float(lb))
        self._ubs.append(float(ub))
        self._is_int.append(is_int)
        self._obj.append(float(obj))
        return len(self._lbs) - 1

    def add_row(self, cols: list[int], vals: list[float], lb: float = -math.inf, ub: float = math.inf) -> None:
        if cols:
            self._rows.append((cols, vals, float(lb), float(ub)))

    def solve_max(self, time_limit: float, cp_workers: int) -> list[float] | None:
        if not self._lbs:
            return []
        eff = max(1.0 / PERCENT_BASE, float(time_limit))
        if _cp_model is not None and all(self._is_int):
            return self._solve_cpsat(eff, cp_workers)
        res = self._solve_highs(eff)
        if res is not None or _cp_model is None:
            return res
        return self._solve_cpsat(eff, cp_workers)

    def _solve_cpsat(self, eff_time: float, cp_workers: int) -> list[float] | None:
        mdl = _cp_model.CpModel()
        sc, sr = PERCENT_BASE, PERCENT_BASE * PERCENT_BASE
        cp_vars, var_div = [], []
        for i, (lb, ub, is_i) in enumerate(zip(self._lbs, self._ubs, self._is_int)):
            if is_i:
                ilb, iub = int(math.ceil(lb)), int(math.floor(ub))
                cp_vars.append(
                    mdl.new_bool_var(f"b{i}") if (ilb == 0 and iub == 1) else mdl.new_int_var(ilb, max(ilb, iub), f"i{i}")
                )
                var_div.append(1)
            else:
                cp_vars.append(mdl.new_int_var(int(math.floor(lb * sc)), int(math.ceil(ub * sc)), f"c{i}"))
                var_div.append(sc)
        for cols, vals, lb, ub in self._rows:
            terms = [
                ic * cp_vars[c_i]
                for c_i, v in zip(cols, vals)
                if (ic := int(round(v * (sr // var_div[c_i])))) != 0
            ]
            if terms:
                lin = sum(terms)
                if math.isfinite(lb) and math.isfinite(ub):
                    mdl.add_linear_constraint(lin, int(math.floor(lb * sr)), int(math.ceil(ub * sr)))
                elif math.isfinite(lb):
                    mdl.add(lin >= int(math.floor(lb * sr)))
                elif math.isfinite(ub):
                    mdl.add(lin <= int(math.ceil(ub * sr)))
        obj_t = [
            ic * cp_vars[i]
            for i, cf in enumerate(self._obj)
            if cf != 0.0 and (ic := int(round(cf * (sr // var_div[i])))) != 0
        ]
        if obj_t:
            mdl.maximize(sum(obj_t))
        solver = _cp_model.CpSolver()
        solver.parameters.num_workers = max(1, int(cp_workers))
        solver.parameters.max_time_in_seconds = eff_time
        status = solver.solve(mdl)
        if status in (_cp_model.OPTIMAL, _cp_model.FEASIBLE):
            return [solver.value(v) / float(d) for v, d in zip(cp_vars, var_div)]
        return None

    def _solve_highs(self, eff_time: float) -> list[float] | None:
        nv, nr = len(self._lbs), len(self._rows)
        cons: Any = ()
        if nr > 0:
            ri_l, ci_l, va_l = [], [], []
            rlb = np.empty(nr, dtype=np.float64)
            rub = np.empty(nr, dtype=np.float64)
            for ri, (cols, vals, lb, ub) in enumerate(self._rows):
                rlb[ri], rub[ri] = lb, ub
                ri_l.extend([ri] * len(cols))
                ci_l.extend(cols)
                va_l.extend(vals)
            cons = LinearConstraint(csc_matrix((va_l, (ri_l, ci_l)), shape=(nr, nv)), rlb, rub)
        res = milp(
            c=-np.asarray(self._obj, dtype=np.float64),
            integrality=np.asarray([1 if f else 0 for f in self._is_int], dtype=np.int8),
            bounds=Bounds(np.asarray(self._lbs, dtype=np.float64), np.asarray(self._ubs, dtype=np.float64)),
            constraints=cons,
            options={"time_limit": eff_time},
        )
        return None if res.x is None else [float(v) for v in res.x]


def _team_can_admit(m: SeasonModel, team: FastTeam, idx: int) -> bool:
    ap_c = m.ap_cost[idx]
    if ap_c == 0:
        return True
    if m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT):
        return (team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0
    return team.ap >= ap_c


def _tile_is_actionable(sim: FastSim, idx: int) -> bool:
    tt, bit = sim.model.tile_type[idx], 1 << idx
    if tt == TILE_BARRIER:
        return False
    if tt == TILE_PORTAL:
        return True
    if tt == TILE_TRAINING:
        return not bool(sim.trained_mask & bit)
    if tt == TILE_MERCHANT:
        return not bool((sim.occupied_mask | sim.traded_mask) & bit)
    return not bool(sim.occupied_mask & bit)


def extract_route_resolutions(model: SeasonModel, lines: Iterable[str]) -> list[tuple[int, int, int, str]]:
    """Extract `(day, team_id, tile_idx, kind)` resolution events from canonical route lines."""
    cur_day = 1
    out: list[tuple[int, int, int, str]] = []
    t_map = model.tile_to_idx
    for raw in lines:
        s = raw.lstrip("\ufeff").strip()
        if not s:
            continue
        if s.startswith("Day"):
            cur_day = int(s.removeprefix("Day").split()[0].rstrip(":"))
            continue
        for act in parse_txt_route_actions((s,)):
            if act["kind"] == "END_DAY":
                cur_day += 1
            elif act["kind"] in ("OCCUPY", "TRADE", "TRAIN"):
                idx = t_map.get(act["target_tile_id"])
                if idx is not None and not (act["kind"] == "OCCUPY" and model.tile_type[idx] == TILE_PORTAL):
                    out.append((cur_day, act["team_id"], idx, act["kind"]))
    return out


def _select_active_neighborhood(
    sim_prefix: FastSim,
    incumbent_win: set[int],
    budget: SearchBudget,
    focus_indices: set[int] | None,
    directive: MacroDirective | None = None,
    extra_seeds: set[int] | None = None,
) -> tuple[list[int], int]:
    m, occ, cap = sim_prefix.model, sim_prefix.occupied_mask, budget.subproblem_max_tiles
    focus = set(focus_indices or ()) | incumbent_win
    best_dist = [m.unreachable_hops] * m.num_tiles
    parent = [-1] * m.num_tiles
    if directive is not None:
        if not sim_prefix.has_bagua and not directive.forbid_bagua and (
            sim_prefix.day >= directive.min_bagua_day or sim_prefix.bagua_mask.bit_count() + 1 < m.bagua_required_count
        ):
            focus.update(u for u in m.bagua_indices if m.bagua_bit[u] and not (sim_prefix.bagua_mask & m.bagua_bit[u]))
        if not sim_prefix.has_konoha and _konoha_marginal_value(sim_prefix) > 0.0:
            focus.update(u for u in m.konoha_indices if m.konoha_bit[u] and not (sim_prefix.konoha_mask & m.konoha_bit[u]))
    # Release v2: When WM or Supply watchtowers/buffs are active on large maps, pull cross-portal Bosses/Trainings/Lv6s into `focus`!
    done_pre = occ | sim_prefix.traded_mask | sim_prefix.trained_mask
    has_wm_focus = m.num_tiles > 200 and (
        any(t.has_buff(BUFF_KIND_WAR_MERIT) for t in sim_prefix.teams if t.unlocked)
        or any(
            not ((occ >> w) & 1) and m.watchtower_by_idx[w].buff_kind == BUFF_KIND_WAR_MERIT
            for w in m.watchtower_indices
            if w in focus
        )
    )
    if has_wm_focus:
        focus.update(u for u in (*m.boss_indices, *m.training_indices) if not ((done_pre >> u) & 1))
        for p_a, p_b in m.portal_pairs:
            if m.component_id[p_a] != m.component_id[p_b]:
                focus.add(p_a)
                focus.add(p_b)
    has_sup_focus = m.num_tiles > 200 and (
        any(t.has_buff(BUFF_KIND_SUPPLY) for t in sim_prefix.teams if t.unlocked)
        or any(
            not ((occ >> w) & 1) and m.watchtower_by_idx[w].buff_kind == BUFF_KIND_SUPPLY
            for w in m.watchtower_indices
            if w in focus
        )
    )
    if has_sup_focus:
        sup_front = [
            u
            for u in range(m.num_tiles)
            if not ((done_pre >> u) & 1)
            and (m.post_bagua_challenge_food[u] - m.both_discount_challenge_food[u]) >= 56
            and any((occ >> nb) & 1 for nb in m.adj_indices[u])
        ]
        focus.update(sup_front[:12])
    hq = [(0, i) for i in range(m.num_tiles) if (occ >> i) & 1]
    for _, i in hq:
        best_dist[i] = 0
    for seed_i in (*(t.tile_idx for t in sim_prefix.teams if t.unlocked), *(extra_seeds or ())):
        if 0 <= seed_i < m.num_tiles and best_dist[seed_i] > 0:
            best_dist[seed_i] = 0
            heapq.heappush(hq, (0, seed_i))
    while hq:
        d_u, u = heapq.heappop(hq)
        if d_u > best_dist[u]:
            continue
        if (p_v := m.portal_partner_idx[u]) >= 0 and d_u < best_dist[p_v]:
            best_dist[p_v], parent[p_v] = d_u, u
            heapq.heappush(hq, (d_u, p_v))
        for nb in m.adj_indices[u]:
            if m.tile_type[nb] != TILE_BARRIER:
                sd = d_u if ((occ >> nb) & 1) else (d_u + 1)
                if sd < best_dist[nb]:
                    best_dist[nb], parent[nb] = sd, u
                    heapq.heappush(hq, (sd, nb))
    selected: set[int] = set()
    ordered_focus = sorted(
        (i for i in focus if 0 <= i < m.num_tiles and best_dist[i] < m.unreachable_hops),
        key=lambda i: (best_dist[i], -m.resolve_base_exp[i], i),
    )
    for f_idx in ordered_focus:
        if len(selected) >= cap:
            break
        chain, cur = [], f_idx
        while cur >= 0 and not ((occ >> cur) & 1) and cur not in selected:
            if _tile_is_actionable(sim_prefix, cur):
                chain.append(cur)
            cur = parent[cur]
        if len(selected) + len(chain) <= cap:
            selected.update(chain)
            for c_i in chain:
                if (pt := m.portal_partner_idx[c_i]) >= 0 and len(selected) < cap and _tile_is_actionable(sim_prefix, pt):
                    selected.add(pt)
    cand_hq = []
    for idx in range(m.num_tiles):
        if best_dist[idx] < m.unreachable_hops and _tile_is_actionable(sim_prefix, idx):
            spec_b = (
                m.exp_per_level * 2
                if (
                    m.bagua_bit[idx]
                    or m.tile_type[idx] in (TILE_WATCHTOWER, TILE_CAMP, TILE_PORTAL, TILE_TRAINING, TILE_MERCHANT)
                )
                else 0
            )
            eff = float(m.resolve_base_exp[idx] + m.resolve_wm_bonus_exp[idx] + spec_b) / float(
                max(1, m.base_challenge_food[idx] + m.move_unoccupied_food)
            )
            cand_hq.append(((0 if idx in focus else 1) * m.unreachable_hops + best_dist[idx], -eff, idx))
    heapq.heapify(cand_hq)
    while cand_hq and len(selected) < cap:
        _, _, idx = heapq.heappop(cand_hq)
        if idx not in selected:
            selected.add(idx)
            if (pt := m.portal_partner_idx[idx]) >= 0 and pt not in selected and len(selected) < cap and _tile_is_actionable(sim_prefix, pt):
                selected.add(pt)
    active_list = sorted(selected)
    return active_list, sum((1 << i) for i in active_list)


def _build_epochs(model: SeasonModel, day_start: int, eff_day_end: int, max_buckets: int) -> list[tuple[int, int]]:
    target_b = max(1, min(eff_day_end - day_start + 1, max_buckets))
    cuts = {
        day_start,
        *(st.day_start for st in model.camp_stages if day_start < st.day_start <= eff_day_end),
        *(r for r in model.weekly_refresh_days if day_start < r <= eff_day_end),
    }
    while len(cuts) < target_b:
        sc = sorted(cuts) + [eff_day_end + 1]
        gaps = [(b - a, a + (b - a) // 2) for a, b in zip(sc, sc[1:]) if b - a >= 2]
        if not gaps:
            break
        cuts.add(max(gaps)[1])
    ordered = sorted(cuts)
    if len(ordered) > target_b:
        step = max(1, len(ordered) // target_b)
        ordered = sorted({ordered[0], *(ordered[p] for p in range(step, len(ordered), step))})[:target_b]
    return [
        (s_d, e_d)
        for i, s_d in enumerate(ordered)
        if s_d <= (e_d := (ordered[i + 1] - 1) if (i + 1 < len(ordered)) else eff_day_end)
    ]


def _calibrate_window_food_shadow(sim: FastSim, use_bagua: bool) -> float:
    m = sim.model
    rem_days = max(0, m.season_days - sim.day)
    top_lv = max(1, len(m.daily_food_by_level) - 1)
    proj_lv = min(top_lv, max(sim.level, m.level_for_exp(sim.exp + rem_days * 350)))
    rem_food = float(
        sim.food
        + rem_days * m.daily_food_for_level(proj_lv)
        + sum(
            m.camp_food_by_day[min(m.season_days, sim.day)]
            for c_i in m.camp_indices
            if not ((sim.occupied_mask >> c_i) & 1)
        )
    )
    done = sim.occupied_mask | sim.traded_mask | sim.trained_mask
    return compute_fractional_food_shadow(m, use_bagua=use_bagua, budget_food=rem_food, done_mask=done)


def _compounding_exp_mult(sim: FastSim, base_food_sh: float) -> float:
    """Smooth rollover compounding multiplier `M(d) >= 1.0` when `level < top_food_level`."""
    m = sim.model
    top_lv = max(1, len(m.daily_food_by_level) - 1)
    cur_df = m.daily_food_for_level(sim.level)
    max_df = m.daily_food_for_level(top_lv)
    if sim.season_over or sim.day >= m.season_days or cur_df >= max_df:
        return 1.0
    rem_rolls = float(max(0, m.season_days - sim.day))
    exp_gap = max(float(m.exp_per_level), float(m.exp_for_level(top_lv) - sim.exp))
    df_slope = float(max_df - cur_df) / exp_gap
    # Each EXP today generates `df_slope * rem_rolls` future food worth `base_food_sh` EXP/food
    return min(2.15, 1.0 + min(1.15, rem_rolls * df_slope * base_food_sh))


def _solve_window_blueprint(
    sim_prefix: FastSim,
    active_list: list[int],
    active_mask: int,
    budget: SearchBudget,
    day_start: int,
    eff_day_end: int,
    directive: MacroDirective,
    rng: random.Random,
    time_limit: float,
) -> _WindowBlueprint:
    m, occ0 = sim_prefix.model, sim_prefix.occupied_mask
    epochs = _build_epochs(m, day_start, eff_day_end, budget.master_time_buckets)
    n_ep = len(epochs)
    resolvable = [u for u in active_list if m.tile_type[u] != TILE_PORTAL and _tile_is_actionable(sim_prefix, u)]
    u_pos = {u: i for i, u in enumerate(resolvable)}
    pos_exps = sorted((m.resolve_base_exp[u] for u in resolvable if m.resolve_base_exp[u] > 0), reverse=True)
    base_f_sh = _calibrate_window_food_shadow(
        sim_prefix, sim_prefix.has_bagua or (not directive.forbid_bagua and m.bagua_required_count > 0)
    )
    mid_e = float(pos_exps[len(pos_exps) // 2]) if pos_exps else float(m.exp_per_level)
    if not resolvable:
        return _WindowBlueprint(
            0, {}, sim_prefix.has_bagua, sim_prefix.bagua_day, sim_prefix.activated_portal_mask, 0, 0, base_f_sh, mid_e
        )

    mip = _LinearMIP()
    inv_pct = 1.0 / float(PERCENT_BASE)
    tower_min, camp_max = dict(directive.tower_min_day), dict(directive.camp_max_day)
    lv0 = sim_prefix.level
    top_lv = max(1, len(m.daily_food_by_level) - 1)
    df_slope = (
        float(max(0, m.daily_food_for_level(top_lv) - m.daily_food_for_level(lv0)))
        / float(max(m.exp_per_level, m.exp_for_level(top_lv) - sim_prefix.exp))
        if m.daily_food_for_level(lv0) < m.daily_food_for_level(top_lv)
        else 0.0
    )
    kn_total_val = _konoha_marginal_value(sim_prefix)
    kn_per_badge = (
        (kn_total_val * (1.5 if directive.prioritize_konoha else 1.0))
        / float(max(1, m.konoha_required_count - sim_prefix.konoha_mask.bit_count()))
        if kn_total_val > 0.0
        else 0.0
    )

    # Price food in MIP objective using `f_obj_w` when window doesn't spend entire season food
    f_obj_w = base_f_sh * (0.25 if eff_day_end >= m.season_days else 0.85)
    food_meta, x_vars, x_tot_vars = [], [], []
    for u in resolvable:
        tt = m.tile_type[u]
        mv_b = 0 if (tt == TILE_TRAINING and ((occ0 >> u) & 1)) else m.move_unoccupied_food
        ch_b = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.base_challenge_food[u]
        b_save = (
            ((m.move_unoccupied_food - m.bagua_move_unoccupied_food) if mv_b > 0 else 0)
            + ((m.base_challenge_food[u] - m.post_bagua_challenge_food[u]) if ch_b > 0 else 0)
        )
        food_meta.append((mv_b, ch_b, b_save))
        min_d = tower_min.get(u, 1) if tt == TILE_WATCHTOWER else 1
        max_d = camp_max.get(u, m.season_days) if tt == TILE_CAMP else m.season_days
        jit = (rng.random() - 0.5) * directive.prize_jitter if directive.prize_jitter > 0.0 else 0.0
        k_bon = kn_per_badge if (m.konoha_bit[u] and not (sim_prefix.konoha_mask & m.konoha_bit[u])) else 0.0
        wt_bon = (
            float(m.watchtower_by_idx[u].charges) * 6.0
            if (tt == TILE_WATCHTOWER and u in m.watchtower_by_idx)
            else 0.0
        )
        row_v = []
        for s_d, e_d in epochs:
            mult_ep = 1.0 + min(1.0, df_slope * float(max(0, m.season_days - e_d)) * base_f_sh)
            cf_gain = m.camp_food_by_day[s_d] if tt == TILE_CAMP else 0
            pen_win = float(m.exp_per_level) if (e_d < min_d or s_d > max_d) else 0.0
            obj_v = (
                (float(m.resolve_base_exp[u]) + k_bon + wt_bon) * mult_ep
                + float(cf_gain) * base_f_sh
                - float(mv_b + ch_b) * f_obj_w
                - pen_win
                + jit
            )
            row_v.append(mip.add_var(0.0, 1.0, is_int=True, obj=obj_v))
        xt = mip.add_var(0.0, 1.0, is_int=True)
        x_vars.append(row_v)
        x_tot_vars.append(xt)
        mip.add_row([*row_v, xt], [*([1.0] * n_ep), -1.0], lb=0.0, ub=0.0)

    portal_groups, y_port = [], {}
    for grp_i, (pa, pb) in enumerate(m.portal_pairs):
        if (((active_mask | occ0) >> pa) & 1) or (((active_mask | occ0) >> pb) & 1):
            alr = bool((sim_prefix.activated_portal_mask >> grp_i) & 1)
            prio = (
                float(m.portal_remote_exp)
                + (2.0 if grp_i in directive.priority_portal_groups else 0.0)
                - (float(m.exp_per_level) if grp_i in directive.blocked_portal_groups else 0.0)
                - float(m.move_unoccupied_food) * f_obj_w * 0.5
            )
            y_port[grp_i] = mip.add_var(1.0 if alr else 0.0, 1.0, is_int=True, obj=0.0 if alr else prio)
            portal_groups.append((grp_i, pa, pb))

    missing_bagua = [b_bit for b_bit in m.bagua_badge_bits_by_id.values() if not (sim_prefix.bagua_mask & b_bit)]
    b_ep = []
    post_win_days = max(0, m.season_days - eff_day_end)
    post_win_bg_val = (
        float(post_win_days * 11 * 32) * base_f_sh * 0.5
        if (not sim_prefix.has_bagua and not directive.forbid_bagua and m.bagua_required_count > 0)
        else 0.0
    )
    for e_i, (s_d, e_d) in enumerate(epochs):
        b_pen = (
            -float(m.exp_per_level * 4)
            if directive.forbid_bagua
            else (-float((directive.min_bagua_day - e_d) * m.exp_per_level) if e_d < directive.min_bagua_day else 0.0)
        )
        ep_bg_bonus = (float(e_d - s_d + 1) * 10.0 * 32.0 * base_f_sh * 0.4) if not directive.forbid_bagua else 0.0
        if e_i == n_ep - 1 and not sim_prefix.has_bagua:
            ep_bg_bonus += post_win_bg_val
        bv = mip.add_var(
            1.0 if sim_prefix.has_bagua else 0.0,
            1.0,
            is_int=True,
            obj=0.0 if sim_prefix.has_bagua else (b_pen + ep_bg_bonus),
        )
        b_ep.append(bv)
        if e_i > 0:
            mip.add_row([b_ep[e_i - 1], bv], [1.0, -1.0], ub=0.0)
        if not sim_prefix.has_bagua:
            for req_bit in missing_bagua:
                carriers = [x_vars[u_pos[u]][ep_p] for u in resolvable if m.bagua_bit[u] == req_bit for ep_p in range(e_i + 1)]
                if carriers:
                    mip.add_row([*carriers, bv], [*([1.0] * len(carriers)), -1.0], lb=0.0)
                else:
                    mip.add_row([bv], [1.0], ub=0.0)

    if directive.forbid_bagua and not sim_prefix.has_bagua and len(missing_bagua) == 1:
        for u in resolvable:
            if m.bagua_bit[u] == missing_bagua[0]:
                mip._obj[x_tot_vars[u_pos[u]]] -= float(m.exp_per_level * 4)

    w_bag: list[list[int]] = []
    for i, (_, _, b_save) in enumerate(food_meta):
        w_row = [mip.add_var(0.0, 1.0, is_int=False, obj=float(b_save) * f_obj_w) for _ in range(n_ep)]
        for e_i, wv in enumerate(w_row):
            mip.add_row([wv, x_vars[i][e_i]], [1.0, -1.0], ub=0.0)
            mip.add_row([wv, b_ep[e_i]], [1.0, -1.0], ub=0.0)
        w_bag.append(w_row)

    z_sup, z_wm = {}, {}
    for i, u in enumerate(resolvable):
        if (sup_s := m.base_challenge_food[u] - m.supply_challenge_food[u]) > 0:
            z_sup[i] = mip.add_var(0.0, 1.0, is_int=False, obj=float(sup_s) * base_f_sh)
            mip.add_row([z_sup[i], x_tot_vars[i]], [1.0, -1.0], ub=0.0)
        if m.resolve_wm_bonus_exp[u] > 0:
            z_wm[i] = mip.add_var(0.0, 1.0, is_int=False, obj=float(m.resolve_wm_bonus_exp[u]))
            mip.add_row([z_wm[i], x_tot_vars[i]], [1.0, -1.0], ub=0.0)

    unlocked_teams = [t for t in sim_prefix.teams if t.unlocked]
    held_sup = sum(t.buff_remaining(BUFF_KIND_SUPPLY) for t in unlocked_teams)
    held_wm = sum(t.buff_remaining(BUFF_KIND_WAR_MERIT) for t in unlocked_teams)
    held_swift = sum(t.buff_remaining(BUFF_KIND_SWIFT) for t in unlocked_teams)
    sup_tw = [
        (u_pos[u], m.watchtower_by_idx[u].charges)
        for u in resolvable
        if m.tile_type[u] == TILE_WATCHTOWER and m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SUPPLY
    ]
    wm_tw = [
        (u_pos[u], m.watchtower_by_idx[u].charges)
        for u in resolvable
        if m.tile_type[u] == TILE_WATCHTOWER and m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT
    ]
    sw_tw = [
        (u_pos[u], m.watchtower_by_idx[u].charges)
        for u in resolvable
        if m.tile_type[u] == TILE_WATCHTOWER and m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SWIFT
    ]
    if z_sup:
        mip.add_row(
            [*z_sup.values(), *(x_tot_vars[ti] for ti, _ in sup_tw)],
            [*([1.0] * len(z_sup)), *(-float(ch) for _, ch in sup_tw)],
            ub=float(held_sup),
        )
    if z_wm:
        mip.add_row(
            [*z_wm.values(), *(x_tot_vars[ti] for ti, _ in wm_tw)],
            [*([1.0] * len(z_wm)), *(-float(ch) for _, ch in wm_tw)],
            ub=float(held_wm),
        )

    flow_nodes = sorted(set(active_list))
    flow_set, big_m = set(flow_nodes), float(len(flow_nodes) + 1)
    in_arcs = {v: [] for v in flow_nodes}
    out_arcs = {v: [] for v in flow_nodes}
    for v in flow_nodes:
        if ((occ0 >> v) & 1) or any((occ0 >> nb) & 1 for nb in m.adj_indices[v]):
            in_arcs[v].append(mip.add_var(0.0, big_m, is_int=False))
        for nb in m.adj_indices[v]:
            if nb in flow_set:
                f_uv = mip.add_var(0.0, big_m, is_int=False)
                out_arcs[v].append(f_uv)
                in_arcs[nb].append(f_uv)
    for grp_i, pa, pb in portal_groups:
        if pa in flow_set and pb in flow_set:
            vp = y_port[grp_i]
            f_ab = mip.add_var(0.0, big_m, is_int=False)
            f_ba = mip.add_var(0.0, big_m, is_int=False)
            mip.add_row([f_ab, vp], [1.0, -big_m], ub=0.0)
            mip.add_row([f_ba, vp], [1.0, -big_m], ub=0.0)
            out_arcs[pa].append(f_ab)
            in_arcs[pb].append(f_ab)
            out_arcs[pb].append(f_ba)
            in_arcs[pa].append(f_ba)

    revisit_vars, max_rev = [], float(budget.max_revisit_copies_per_tile)
    for v in flow_nodes:
        v_occ = bool((occ0 >> v) & 1)
        if v in u_pos:
            xv = x_tot_vars[u_pos[v]]
            if not v_occ:
                for fa in out_arcs[v]:
                    mip.add_row([fa, xv], [1.0, -big_m], ub=0.0)
            mip.add_row(
                [*in_arcs[v], *out_arcs[v], xv],
                [*([1.0] * len(in_arcs[v])), *([-1.0] * len(out_arcs[v])), -1.0],
                lb=0.0,
                ub=0.0,
            )
            unocc_nbs = [u_pos[nb] for nb in m.adj_indices[v] if nb in u_pos and not ((occ0 >> nb) & 1)]
            if len(unocc_nbs) >= 2:
                rv = mip.add_var(0.0, max_rev, is_int=True, obj=-float(m.move_occupied_food) * base_f_sh)
                revisit_vars.append(rv)
                mip.add_row([*unocc_nbs, rv], [*([1.0] * len(unocc_nbs)), -1.0], ub=2.0)
        elif m.tile_type[v] == TILE_PORTAL and m.portal_group_idx[v] in y_port:
            vp = y_port[m.portal_group_idx[v]]
            if not v_occ:
                for fa in out_arcs[v]:
                    mip.add_row([fa, vp], [1.0, -big_m], ub=0.0)
            mip.add_row(
                [*in_arcs[v], *out_arcs[v]],
                [*([1.0] * len(in_arcs[v])), *([-1.0] * len(out_arcs[v]))],
                lb=0.0,
                ub=0.0,
            )

    sb_vars = [x_tot_vars[u_pos[u]] for u in resolvable if m.grants_scroll[u]]
    w_scroll = mip.add_var(0.0, float(m.max_scrolls + len(sb_vars)), is_int=False, obj=float(m.move_unoccupied_food) * f_obj_w)
    mip.add_row([w_scroll, *sb_vars], [1.0, *([-1.0] * len(sb_vars))], ub=float(sim_prefix.scrolls))
    mip.add_row([w_scroll, *x_tot_vars], [1.0, *([-1.0] * len(x_tot_vars))], ub=0.0)

    unlocked_now = len(unlocked_teams)
    ap_init = sum(t.ap for t in unlocked_teams)
    cum_rfood, cum_rap = 0, 0
    est_exp = sim_prefix.exp + sum(sim_prefix.weekly_pool)
    ep_exp_gain = sum(m.resolve_base_exp[u] for u in resolvable) // max(1, n_ep)
    for e_i, (s_d, e_d) in enumerate(epochs):
        est_exp += ep_exp_gain
        for dy in range(s_d, e_d + 1):
            if dy in m.weekly_refresh_days and dy > day_start:
                est_exp += sum(m.weekly_fresh_pool)
            if (dy < eff_day_end or eff_day_end < m.season_days) and dy < m.season_days:
                est_lv = m.level_for_exp(est_exp)
                cum_rfood += m.daily_food_for_level(est_lv)
                cum_rap += max(
                    unlocked_now,
                    1 + sum(1 for tid_u, ulv in m.team_unlock_levels if tid_u > 0 and est_lv >= ulv),
                ) * m.daily_action_recovery
        f_cols, f_vals = [], []
        for i, u in enumerate(resolvable):
            mv_b, ch_b, b_save = food_meta[i]
            tt = m.tile_type[u]
            for ep_k in range(e_i + 1):
                f_cols.append(x_vars[i][ep_k])
                f_vals.append(float(mv_b + ch_b - (m.camp_food_by_day[epochs[ep_k][0]] if tt == TILE_CAMP else 0)))
                if b_save > 0:
                    f_cols.append(w_bag[i][ep_k])
                    f_vals.append(-float(b_save))
        for i, sv in z_sup.items():
            f_cols.append(sv)
            f_vals.append(-float(m.base_challenge_food[resolvable[i]] - m.supply_challenge_food[resolvable[i]]))
        for grp_i, _, _ in portal_groups:
            if not ((sim_prefix.activated_portal_mask >> grp_i) & 1):
                f_cols.append(y_port[grp_i])
                f_vals.append(float(m.move_unoccupied_food))
        f_cols.extend([*revisit_vars, w_scroll])
        f_vals.extend([*([float(m.move_occupied_food)] * len(revisit_vars)), -float(m.move_unoccupied_food)])
        avail_f = float(sim_prefix.food + cum_rfood)
        if day_start == 1 and sim_prefix.purchased_exp < m.purchase_exp:
            lv_buy = m.level_for_exp(sim_prefix.exp + (m.purchase_exp - sim_prefix.purchased_exp))
            avail_f += float(
                max(0, m.daily_food_for_level(lv_buy) - m.daily_food_for_level(lv0))
                * max(0, min(e_d, m.season_days - 1) - day_start + 1)
            )
        mip.add_row(f_cols, f_vals, ub=avail_f)

        a_cols, a_vals = [], []
        for i, u in enumerate(resolvable):
            tt, ap_c = m.tile_type[u], m.ap_cost[u]
            net_a = -1.0 if (tt == TILE_CAMP and ap_c == 0) else float(ap_c - (1 if tt == TILE_CAMP else 0))
            if net_a != 0.0:
                for ep_k in range(e_i + 1):
                    a_cols.append(x_vars[i][ep_k])
                    a_vals.append(net_a)
        for ti, ch in sw_tw:
            for ep_k in range(e_i + 1):
                a_cols.append(x_vars[ti][ep_k])
                a_vals.append(-float(ch))
        mip.add_row(
            a_cols,
            a_vals,
            ub=float(ap_init + cum_rap + held_swift + max(0, m.max_teams - unlocked_now) * m.new_team_spawn_actions),
        )

    if m.track_trial_buffs:
        tr_vars = [x_tot_vars[u_pos[u]] for u in resolvable if m.tile_type[u] == TILE_TRIAL and m.trial_buff_id[u] is not None]
        if tr_vars:
            mip.add_row(
                tr_vars,
                [1.0] * len(tr_vars),
                ub=float(max(0, m.max_teams * m.max_trial_buffs_per_team - sum(t.trial_count for t in unlocked_teams))),
            )

    if m.merchant_price > 0:
        merch_vars = [x_tot_vars[u_pos[u]] for u in resolvable if m.tile_type[u] == TILE_MERCHANT]
        if merch_vars:
            per_p = (max(m.patrol_points) if m.patrol_points else 0) * m.patrol_count_for_level(m.max_level)
            per_p += (per_p * m.konoha_patrol_bonus_percent) // PERCENT_BASE
            mip.add_row(
                merch_vars,
                [float(m.merchant_price)] * len(merch_vars),
                ub=float(sim_prefix.conquest_points + max(0, (eff_day_end - day_start) + sim_prefix.daily_patrol_flags + sim_prefix.patrol_flags) * per_p),
            )

    sol = mip.solve_max(time_limit, budget.cp_workers)
    if sol is None:
        return _WindowBlueprint(
            active_mask, {}, sim_prefix.has_bagua, sim_prefix.bagua_day, sim_prefix.activated_portal_mask, 0, 0, base_f_sh, mid_e
        )
    sel_mask = 0
    t_day: dict[int, int] = {}
    for i, u in enumerate(resolvable):
        if sol[x_tot_vars[i]] >= 0.5:
            sel_mask |= 1 << u
            best_ek = max(range(n_ep), key=lambda ek: sol[x_vars[i][ek]])
            t_day[u] = epochs[best_ek][0]
    port_mask = sim_prefix.activated_portal_mask | sum((1 << g) for g, vp in y_port.items() if sol[vp] >= 0.5)
    wm_mask = sum((1 << resolvable[i]) for i, wv in z_wm.items() if sol[wv] >= 0.5)
    sup_mask = sum((1 << resolvable[i]) for i, sv in z_sup.items() if sol[sv] >= 0.5)
    use_bagua = any(sol[bv] >= 0.5 for bv in b_ep)
    bagua_d = sim_prefix.bagua_day or (
        next((epochs[ei][0] for ei, bv in enumerate(b_ep) if sol[bv] >= 0.5), None) if use_bagua else None
    )
    eff_f_sh = _calibrate_window_food_shadow(sim_prefix, use_bagua)
    return _WindowBlueprint(sel_mask, t_day, use_bagua, bagua_d, port_mask, wm_mask, sup_mask, eff_f_sh, mid_e)


def _precompute_window_potentials(
    model: SeasonModel, active_list: list[int]
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]], list[int], list[int], tuple[int, ...], tuple[int, ...], int]:
    wm_list, sup_list, sb_list, res_list = [], [], [], []
    spec_mask = 0
    by_c: dict[int, list[int]] = {}
    # Include all global Bosses & Trainings in wm_list so WM reachability sees full-map targets!
    wm_seen: set[int] = set()
    for idx in (*active_list, *model.boss_indices, *model.training_indices):
        if idx not in wm_seen and model.resolve_wm_bonus_exp[idx] > 0:
            wm_seen.add(idx)
            wm_list.append((model.resolve_wm_bonus_exp[idx], idx))
    for idx in active_list:
        tt = model.tile_type[idx]
        s_pre = model.base_challenge_food[idx] - model.supply_challenge_food[idx]
        s_bag = model.post_bagua_challenge_food[idx] - model.both_discount_challenge_food[idx]
        if tt != TILE_PORTAL:
            by_c.setdefault(model.component_id[idx], []).append(idx)
        if s_pre > 0 or s_bag > 0:
            sup_list.append((s_pre, s_bag, idx))
        if model.grants_scroll[idx]:
            sb_list.append(idx)
        # Bug (4) Fix: INCLUDE `TILE_MERCHANT` (`302`) directly in `res_list`!
        if tt != TILE_PORTAL and model.resolve_base_exp[idx] > 0:
            res_list.append(idx)
        if (
            tt in (TILE_WATCHTOWER, TILE_CAMP, TILE_PORTAL, TILE_MERCHANT, TILE_TRAINING, TILE_BOSS)
            or model.bagua_bit[idx]
            or model.konoha_bit[idx]
        ):
            spec_mask |= 1 << idx
    c_masks, c_hops = [0] * model.num_components, [2] * model.num_components
    for c_i, cu in by_c.items():
        c_masks[c_i] = sum(1 << u for u in cu)
        if len(cu) >= 2:
            u1 = max(
                cu,
                key=lambda v: int(model.hex_dist[cu[0], v]) if int(model.hex_dist[cu[0], v]) < model.unreachable_hops else 0,
            )
            c_hops[c_i] = max(
                2, max(int(model.hex_dist[u1, v]) for v in cu if int(model.hex_dist[u1, v]) < model.unreachable_hops) - 2
            )
    wm_list.sort(reverse=True)
    sup_list.sort(reverse=True)
    return wm_list, sup_list, sb_list, res_list, tuple(c_masks), tuple(c_hops), spec_mask


def _connected_supply_food(
    m: SeasonModel, v_occ: int, start_tile: int, allow_portal: bool, cut_s: int, need: int, bag: bool
) -> int:
    eff_need = max(1, need - m.portal_consumes_buff) if (allow_portal and m.portal_consumes_buff > 0) else need
    gains, seen_high, vis_pass, q = [], set(), {start_tile}, deque((start_tile,))
    while q and len(seen_high) < eff_need * 2:
        cur = q.popleft()
        if allow_portal and m.tile_type[cur] == TILE_PORTAL and (pt := m.portal_partner_idx[cur]) >= 0 and pt not in vis_pass:
            vis_pass.add(pt)
            q.append(pt)
        for nb in m.adj_indices[cur]:
            if (
                ((v_occ >> nb) & 1)
                or (allow_portal and m.tile_type[nb] == TILE_PORTAL)
                or (m.tile_type[nb] == TILE_WATCHTOWER and m.watchtower_by_idx[nb].buff_kind == BUFF_KIND_SUPPLY)
            ):
                if nb not in vis_pass:
                    vis_pass.add(nb)
                    q.append(nb)
            elif (s_p := m.base_challenge_food[nb] - m.supply_challenge_food[nb]) >= cut_s and nb not in seen_high:
                seen_high.add(nb)
                gains.append((m.post_bagua_challenge_food[nb] - m.both_discount_challenge_food[nb]) if bag else s_p)
                q.append(nb)
    gains.sort(reverse=True)
    return sum(gains[:eff_need])


def _connected_wm_bonus(
    sim: FastSim, start_tile: int, charges: int, open_wm: list[tuple[int, int]]
) -> tuple[int, int]:
    """Return `(reachable_wm_exp, ideal_wm_exp)` for `charges` starting at `start_tile` (portal-burn aware)."""
    if charges <= 0 or not open_wm:
        return 0, 0
    m = sim.model
    done = sim.occupied_mask | sim.trained_mask | sim.traded_mask
    s_comp = m.component_id[start_tile]
    same_c = [bon for bon, u in open_wm if u != start_tile and m.component_id[u] == s_comp]
    other_c = [bon for bon, u in open_wm if u != start_tile and m.component_id[u] != s_comp]
    same_sum = sum(same_c[:charges])
    # Optimal split if crossing 1 portal (`portal_consumes_buff` burned): spend `k` in `s_comp` + `1` portal + `charges - 1 - k` in `other_c`
    best_split = same_sum
    burn = m.portal_consumes_buff if m.num_components > 1 else 0
    if other_c and charges > burn:
        for k_other in range(1, min(len(other_c), charges - burn) + 1):
            k_same = max(0, charges - burn - k_other)
            cand_sum = sum(same_c[:k_same]) + sum(other_c[:k_other])
            if cand_sum > best_split:
                best_split = cand_sum
    ideal = best_split

    # Check local BFS reachability over owned territory + high-WM frontier so WM isn't trapped in a Lv1/Lv2 pocket!
    occ = sim.occupied_mask
    cut_b = same_c[min(len(same_c) - 1, charges - 1)] if same_c else 14
    gains: list[int] = []
    seen_t: set[int] = set()
    vis_p: set[int] = {start_tile}
    q: deque[tuple[int, int]] = deque(((start_tile, 0),))
    used_portal = False
    while q and len(seen_t) < charges * 3:
        cur, d_unocc = q.popleft()
        if (
            other_c
            and charges > burn
            and m.tile_type[cur] == TILE_PORTAL
            and (pt := m.portal_partner_idx[cur]) >= 0
            and pt not in vis_p
        ):
            vis_p.add(pt)
            used_portal = True
            q.append((pt, d_unocc))
        for nb in m.adj_indices[cur]:
            if ((occ >> nb) & 1) and m.tile_type[nb] != TILE_TRAINING:
                if nb not in vis_p:
                    vis_p.add(nb)
                    q.append((nb, d_unocc))
            elif not ((done >> nb) & 1):
                wb = m.resolve_wm_bonus_exp[nb]
                if wb >= cut_b and nb not in seen_t:
                    seen_t.add(nb)
                    gains.append(wb)
                    q.append((nb, d_unocc + 1))
                elif d_unocc < 2 and nb not in vis_p and m.tile_type[nb] == TILE_PORTAL:
                    vis_p.add(nb)
                    q.append((nb, d_unocc + 1))
    gains.sort(reverse=True)
    eff_q = max(0, charges - (burn if (used_portal and len(same_c) < charges) else 0))
    reach_val = sum(gains[:eff_q]) if gains else 0
    if best_split > same_sum and other_c and any(m.tile_type[nb] == TILE_PORTAL or ((occ >> nb) & 1) for nb in m.adj_indices[start_tile]):
        reach_val = max(reach_val, best_split)
    return min(ideal, reach_val), ideal


def _state_potential_score(
    sim: FastSim,
    bp: _WindowBlueprint,
    directive: MacroDirective,
    budget: SearchBudget,
    wm_table: list[tuple[int, int]],
    sup_table: list[tuple[int, int, int]],
    sb_list: list[int],
    res_list: list[int],
    c_masks: tuple[int, ...],
    c_hops: tuple[int, ...],
) -> float:
    inv_pct, m, occ = 1.0 / float(PERCENT_BASE), sim.model, sim.occupied_mask
    bag_pen = (
        (
            float(m.exp_per_level * 4)
            if directive.forbid_bagua
            else (
                float((directive.min_bagua_day - sim.bagua_day) * m.exp_per_level)
                if (sim.bagua_day is not None and sim.bagua_day < directive.min_bagua_day)
                else 0.0
            )
        )
        if sim.has_bagua
        else 0.0
    )
    if sim.season_over:
        return (
            float(sim.pure_exp)
            - bag_pen
            + float(sim.food) * inv_pct * inv_pct
            - float(sim.total_otm) * inv_pct * inv_pct * inv_pct
        )

    done = occ | sim.trained_mask | sim.traded_mask
    f_clear = bp.food_shadow if sim.has_bagua else (bp.food_shadow * 0.68 if m.bagua_required_count > 0 else bp.food_shadow)
    ap_val = bp.ap_shadow
    exp_mult = _compounding_exp_mult(sim, f_clear)
    f_val = f_clear * exp_mult
    rem_days = max(0, m.season_days - sim.day)
    unlocked = [t for t in sim.teams if t.unlocked]

    open_tr_exp = sum(
        m.resolve_base_exp[t_i]
        for t_i in m.training_indices
        if not ((done >> t_i) & 1) and ((bp.selected_mask >> t_i) & 1)
    )
    # Smooth fractional rollover food projection so every EXP step below Lv190 gets smooth rollover credit!
    raw_proj_exp = sim.exp + sum(sim.weekly_pool) + open_tr_exp
    proj_lv = m.level_for_exp(raw_proj_exp)
    nxt_lv = min(len(m.daily_food_by_level) - 1, proj_lv + 10)
    frac_df = float(m.daily_food_for_level(proj_lv))
    if nxt_lv > proj_lv and m.daily_food_for_level(nxt_lv) > m.daily_food_for_level(proj_lv):
        span_e = max(1, m.exp_for_level(nxt_lv) - m.exp_for_level(proj_lv))
        frac_df += (
            float(raw_proj_exp - m.exp_for_level(proj_lv))
            / float(span_e)
            * float(m.daily_food_for_level(nxt_lv) - m.daily_food_for_level(proj_lv))
        )
    base_food_pool = float(sim.food) + float(rem_days) * frac_df
    score = (
        float(sim.pure_exp + sum(sim.weekly_pool)) * exp_mult
        - bag_pen
        + float(len(sim.weekly_pool)) * inv_pct * inv_pct
        + base_food_pool * f_clear
    )

    # Bug (3) Fix: War Merit reachability + `disc_wm < 1.0` (NO `1.5x` realization inversion!)
    open_wm = [(bon, idx) for bon, idx in wm_table if not ((done >> idx) & 1)]
    open_sup = [(s_pre, s_bag, idx) for s_pre, s_bag, idx in sup_table if not ((done >> idx) & 1)]
    wm_strict_pen = 1.5 if directive.protect_wm_strict else 0.75
    if open_wm:
        for w in m.watchtower_indices:
            if not ((occ >> w) & 1) and (wt_w := m.watchtower_by_idx[w]).buff_kind == BUFF_KIND_WAR_MERIT:
                rc_w, id_w = _connected_wm_bonus(sim, w, wt_w.charges, open_wm)
                score += (0.78 * exp_mult if m.num_tiles > 200 else 0.72) * float(max(rc_w, int(id_w * 0.85)))
        for t in unlocked:
            if (q_w := t.buff_remaining(BUFF_KIND_WAR_MERIT)) > 0:
                rc_w, id_w = _connected_wm_bonus(sim, t.tile_idx, q_w, open_wm)
                # Unrealized WM strictly discounted at 0.88 < 1.0, while wasting/stranding WM pays `wm_strict_pen`!
                score += 0.88 * float(rc_w) * exp_mult - float(max(0, id_w - rc_w)) * wm_strict_pen

    sup_pot_f = 0.0
    if open_sup:
        bag = sim.has_bagua
        sup_mult = 2.0 if directive.protect_supply_strict else 1.0
        for w in m.watchtower_indices:
            if not ((occ >> w) & 1) and (wt_s := m.watchtower_by_idx[w]).buff_kind == BUFF_KIND_SUPPLY:
                cw_s = [(s_bag if bag else s_pre) for s_pre, s_bag, idx in open_sup if idx != w and m.component_id[idx] == m.component_id[w]]
                use_s = (
                    cw_s[: wt_s.charges]
                    if len(cw_s) >= wt_s.charges
                    else [(s_bag if bag else s_pre) for s_pre, s_bag, _ in open_sup[: max(0, wt_s.charges - m.portal_consumes_buff)]]
                )
                sup_pot_f += 0.65 * float(sum(use_s))
                score += 0.65 * float(sum(use_s)) * f_clear
        for t in unlocked:
            if (q_s := t.buff_remaining(BUFF_KIND_SUPPLY)) > 0:
                tc_id = m.component_id[t.tile_idx]
                c_sup = [(s_bag if bag else s_pre) for s_pre, s_bag, idx in open_sup if m.tile_type[idx] != TILE_WATCHTOWER and m.component_id[idx] == tc_id]
                c_pre = [s_pre for s_pre, _, idx in open_sup if m.tile_type[idx] != TILE_WATCHTOWER and m.component_id[idx] == tc_id]
                ref_s = c_pre if len(c_pre) >= q_s else [s_pre for s_pre, _, _ in open_sup]
                reach_f = _connected_supply_food(
                    m, occ, t.tile_idx, len(c_pre) < q_s, ref_s[min(len(ref_s) - 1, q_s - 1)] if ref_s else 1, min(len(open_sup), q_s), bag
                )
                cross_q = max(0, q_s - (m.portal_consumes_buff if m.num_components > 1 else 0))
                ideal_f = max(sum(c_sup[:q_s]), sum((s_bag if bag else s_pre) for s_pre, s_bag, _ in open_sup[: min(len(open_sup), cross_q)]))
                sup_pot_f += 0.88 * float(reach_f)
                score += 0.88 * float(reach_f) * f_val - float(max(0, ideal_f - reach_f)) * f_val * sup_mult

    rem_sw = sum(t.buff_remaining(BUFF_KIND_SWIFT) for t in unlocked) + sum(
        m.watchtower_by_idx[w].charges
        for w in m.watchtower_indices
        if not ((occ >> w) & 1) and m.watchtower_by_idx[w].buff_kind == BUFF_KIND_SWIFT
    )
    open_ap_need = sum(m.ap_cost[u_a] for u_a in res_list if not ((done >> u_a) & 1))
    avail_ap = sum(t.ap for t in unlocked) + len(unlocked) * rem_days * m.daily_action_recovery + rem_sw
    score -= float(max(0, open_ap_need - avail_ap)) * ap_val * inv_pct

    for wt_i, min_d in directive.tower_min_day:
        if ((occ >> wt_i) & 1) and sim.day < min_d:
            score -= float((min_d - sim.day) * m.exp_per_level)
    if directive.tower_team_hint and len(unlocked) >= 2:
        pref_set = {tid for _, tid in directive.tower_team_hint}
        for t in unlocked:
            if t.team_id in pref_set and any(t.has_buff(k) for k in (BUFF_KIND_SWIFT, BUFF_KIND_SUPPLY, BUFF_KIND_WAR_MERIT)):
                score += float(m.move_occupied_food) * f_val

    eff_scrolls = min(rem_days + 1, min(m.max_scrolls, sim.scrolls) + sum(1 for idx in sb_list if not ((occ >> idx) & 1)))
    mv_unocc, mv_occ = (
        (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
        if sim.has_bagua
        else (m.move_unoccupied_food, m.move_occupied_food)
    )
    best_h = max((c_hops[c_i] for c_i in range(m.num_components) if (c_masks[c_i] & ~occ).bit_count() >= 2), default=2)
    last_f, early_f = float(mv_unocc + best_h * mv_occ), float(mv_unocc) + 0.5 * float(best_h * mv_occ)
    scr_pot_f = (last_f if eff_scrolls >= 1 else 0.0) + float(max(0, eff_scrolls - 1)) * early_f
    score += scr_pot_f * f_clear * 0.88

    rem_sel = bp.selected_mask & ~done
    act_open: list[int] = []
    while rem_sel:
        lsb = rem_sel & -rem_sel
        act_open.append(lsb.bit_length() - 1)
        rem_sel ^= lsb

    if m.num_components > 1:
        open_comps = {m.component_id[u] for u in act_open}
        t_comps = {c_t for t in unlocked if (c_t := m.component_id[t.tile_idx]) in open_comps}
        if len(t_comps) > 1:
            score += float(len(t_comps) - 1) * float(mv_unocc * (2 if directive.defer_weekly_for_spawn else 1)) * f_val
        if m.track_trial_buffs and len(unlocked) >= 2 and not any(t.has_buff(BUFF_KIND_SUPPLY) or t.has_buff(BUFF_KIND_WAR_MERIT) for t in unlocked):
            for tr_i in m.trial_indices:
                if m.trial_buff_id[tr_i] is not None and not ((done >> tr_i) & 1):
                    c_tr = m.component_id[tr_i]
                    rem_tr_c = sum(1 for u_t in m.trial_indices if m.trial_buff_id[u_t] is not None and not ((done >> u_t) & 1) and m.component_id[u_t] == c_tr)
                    cap_tr_c = sum(max(0, m.max_trial_buffs_per_team - t.trial_count) for t in unlocked if m.component_id[t.tile_idx] == c_tr)
                    if rem_tr_c > cap_tr_c:
                        score -= float(m.exp_per_level) - sum(
                            float(mv_unocc) * f_val / float(int(m.portal_dist[t.tile_idx, tr_i]) + 1)
                            for t in unlocked
                            if m.component_id[t.tile_idx] != c_tr
                        )
                        break

    cur_cf = m.camp_food_by_day[min(m.season_days, sim.day)] if sim.day >= 1 else 0
    camp_pot_f = 0.72 * float(sum(max(0, cur_cf - mv_unocc - m.base_challenge_food[c_i]) for c_i in m.camp_indices if not ((occ >> c_i) & 1)))
    score += camp_pot_f * f_val

    # Estimate max affordable merchants for knapsack so `302` gets exact `(30 - 40*f_clear)*disc_k` surplus!
    est_p_base = (max(m.patrol_points) if m.patrol_points else 0) * m.patrol_count_for_level(max(sim.level, proj_lv))
    est_tot_cp = sim.conquest_points + (rem_days + sim.daily_patrol_flags + sim.patrol_flags) * est_p_base
    if sim.has_konoha:
        est_tot_cp += ((est_p_base * m.konoha_patrol_bonus_percent) // PERCENT_BASE) * (rem_days + sim.daily_patrol_flags)
    merch_left_budget = (est_tot_cp // m.merchant_price) if m.merchant_price > 0 else m.num_tiles

    rem_f = base_food_pool + sup_pot_f + camp_pot_f + scr_pot_f
    disc_k = 0.86
    knap = []
    merch_added = 0
    for u_r in res_list:
        if not ((done >> u_r) & 1):
            tt_r = m.tile_type[u_r]
            if tt_r == TILE_MERCHANT:
                if merch_added >= merch_left_budget:
                    continue
                merch_added += 1
            c_r = float(
                (0 if (tt_r == TILE_TRAINING and ((occ >> u_r) & 1)) else mv_unocc)
                + (0 if tt_r in (TILE_TRAINING, TILE_MERCHANT) else (m.post_bagua_challenge_food[u_r] if sim.has_bagua else m.base_challenge_food[u_r]))
            )
            surp_r = (float(m.resolve_base_exp[u_r]) - c_r * f_clear) * disc_k * exp_mult
            if surp_r > 0.0:
                if c_r <= 0.0:
                    score += surp_r
                else:
                    knap.append((surp_r / c_r, c_r, surp_r))
    knap.sort(reverse=True)
    for _, c_r, surp_r in knap:
        if rem_f <= 0.0:
            break
        score += min(1.0, rem_f / c_r) * surp_r
        rem_f -= c_r

    # Bug (5) Fix: Full-season Bagua challenge + move food savings!
    if not directive.forbid_bagua and bp.use_bagua and m.bagua_required_count > 0:
        avg_ch = max(100, sum(m.base_challenge_food) // max(1, sum(1 for c in m.base_challenge_food if c > 0)))
        if sim.has_bagua:
            post_caps = min(float(avail_ap), base_food_pool / float(m.bagua_move_unoccupied_food + 96))
            per_s = float(max(1, m.move_unoccupied_food - m.bagua_move_unoccupied_food) + int(round(avg_ch * (-m.bagua_challenge_mod))))
            score += post_caps * per_s * f_clear * 0.55
        else:
            bg_net_f = _bagua_net_food_savings(sim, avg_ch)
            b_unit = (bg_net_f * f_clear * 0.55) / float(m.bagua_required_count)
            cap_b = max(0, m.bagua_required_count - (1 if sim.day < directive.min_bagua_day else 0))
            have_b = min(sim.bagua_mask.bit_count(), cap_b)
            score += float(have_b) * b_unit
            if have_b < cap_b and unlocked:
                miss_u = [u for u in m.bagua_indices if m.bagua_bit[u] and not (sim.bagua_mask & m.bagua_bit[u])]
                if miss_u and 0 <= (d_bg := min(int(m.portal_dist[t.tile_idx, u]) for t in unlocked for u in miss_u)) < m.unreachable_hops:
                    score += b_unit / float(d_bg + 1)

    # Bug (4) Part B Fix: Konoha valued strictly by marginal CP deficit!
    if m.konoha_required_count > 0 and not sim.has_konoha:
        kn_def_v = _konoha_marginal_value(sim) * (1.5 if directive.prioritize_konoha else 1.0)
        if kn_def_v > 0.0:
            k_frac = float(sim.konoha_mask.bit_count()) / float(m.konoha_required_count)
            score += k_frac * kn_def_v

    if m.track_trial_buffs:
        rem_tr = sum(1 for u in m.trial_indices if m.trial_buff_id[u] is not None and not ((occ >> u) & 1))
        tr_w = (
            0.5
            if (directive.balance_trials_across_teams or rem_tr + sum(t.trial_count for t in unlocked) > m.max_trial_buffs_per_team)
            else (inv_pct * inv_pct)
        )
        score -= float(sum(t.trial_count * t.trial_count for t in unlocked)) * tr_w

    for grp in directive.blocked_portal_groups:
        if (sim.activated_portal_mask >> grp) & 1:
            score -= float(m.exp_per_level)

    # Bug (2) Fix: Wire `_WindowBlueprint` fields (`selected_mask`, `target_day_by_idx`, `wm_target_mask`, `supply_target_mask`)
    score += float((done & bp.selected_mask).bit_count()) * 2.5
    score += float((sim.activated_portal_mask & bp.active_portal_mask).bit_count()) * 1.5
    if bp.target_day_by_idx and unlocked:
        urgent_targets = [u for u in act_open if bp.target_day_by_idx.get(u, m.season_days) <= sim.day + 2]
        pull_pool = urgent_targets if urgent_targets else act_open
        for t in unlocked:
            if pull_pool and 0 <= (df_t := min(int(m.portal_dist[t.tile_idx, u]) for u in pull_pool)) < m.unreachable_hops:
                score += float(mv_unocc) * f_val / float(df_t + 1)
            if t.has_buff(BUFF_KIND_WAR_MERIT) and bp.wm_target_mask:
                wm_open = [u for u in act_open if (bp.wm_target_mask >> u) & 1]
                if wm_open and 0 <= (dw := min(int(m.portal_dist[t.tile_idx, u]) for u in wm_open)) < m.unreachable_hops:
                    score += 12.0 / float(dw + 1)
            if t.has_buff(BUFF_KIND_SUPPLY) and bp.supply_target_mask:
                sup_open = [u for u in act_open if (bp.supply_target_mask >> u) & 1]
                if sup_open and 0 <= (ds := min(int(m.portal_dist[t.tile_idx, u]) for u in sup_open)) < m.unreachable_hops:
                    score += 8.0 / float(ds + 1)
    elif act_open and unlocked:
        for t in unlocked:
            if 0 <= (df_t := min(int(m.portal_dist[t.tile_idx, u]) for u in act_open)) < m.unreachable_hops:
                score += float(mv_unocc) * f_val / float(df_t + 1)

    if (bp.use_bagua and sim.has_bagua and (bp.bagua_target_day is None or sim.day >= bp.bagua_target_day)) or (
        (not bp.use_bagua or directive.forbid_bagua) and not sim.has_bagua
    ):
        score += 2.0
    return score - float(sim.total_otm) * inv_pct * inv_pct


def _select_diverse_beam(scored: list[tuple[float, FastSim]], beam_width: int, special_mask: int) -> list[FastSim]:
    if len(scored) <= beam_width:
        return [s for _, s in scored]
    ord_i = sorted(
        range(len(scored)),
        key=lambda i: (scored[i][0], scored[i][1].pure_exp, scored[i][1].food, -scored[i][1].total_otm, -i),
        reverse=True,
    )
    elite_cnt = max(1, beam_width // 2)
    chosen = [scored[i][1] for i in ord_i[:elite_cnt]]
    chosen_ids = {id(s) for s in chosen}
    buckets: dict[tuple, deque[FastSim]] = {}
    order: list[tuple] = []
    for idx_s in ord_i[elite_cnt:]:
        s = scored[idx_s][1]
        m_s = s.model
        buff_q = 0
        pos_sig = []
        for t in s.teams:
            if t.unlocked:
                pos_sig.append(-t.tile_idx - 1 if m_s.tile_type[t.tile_idx] == TILE_PORTAL else m_s.component_id[t.tile_idx])
                buff_q += t.buff_remaining(BUFF_KIND_SUPPLY) + t.buff_remaining(BUFF_KIND_WAR_MERIT)
        key = (
            tuple(pos_sig),
            s.scrolls,
            s.has_bagua,
            s.konoha_mask,
            s.activated_portal_mask,
            s.occupied_mask & special_mask,
            buff_q,
        )
        if key not in buckets:
            buckets[key] = deque()
            order.append(key)
        buckets[key].append(s)
    while len(chosen) < beam_width and order:
        nxt_order = []
        for key in order:
            q = buckets[key]
            while q and id(q[0]) in chosen_ids:
                q.popleft()
            if q and len(chosen) < beam_width:
                cand = q.popleft()
                chosen.append(cand)
                chosen_ids.add(id(cand))
            if q:
                nxt_order.append(key)
        order = nxt_order
    return chosen


def _crosses_team_unlock(m: SeasonModel, old_lv: int, new_lv: int) -> bool:
    return new_lv > old_lv and any(tid_u > 0 and old_lv < ulv <= new_lv for tid_u, ulv in m.team_unlock_levels)


def _distinct_team_anchors(sim: FastSim) -> list[int]:
    m, seen, out = sim.model, set(), []
    for t in sorted((t for t in sim.teams if t.unlocked), key=lambda t: (-int(m.hex_dist[m.start_idx, t.tile_idx]), t.team_id)):
        if t.tile_idx not in seen:
            seen.add(t.tile_idx)
            out.append(t.team_id)
    return out


def _expand_portal_chains(
    sim: FastSim, tid: int, walks: dict[int, tuple[int, str]], flies: set[int], max_hops: int
) -> list[FastSim]:
    m, team = sim.model, sim.teams[tid]
    if not m.portal_pairs or team.ap < m.portal_action_cost or max_hops < 1:
        return []
    out, seen_exit, pq, seq = [], {}, [], 0
    if m.tile_type[team.tile_idx] == TILE_PORTAL and (c0 := sim.clone()).step_portal(tid):
        ex = c0.teams[tid].tile_idx
        seen_exit[ex] = 0
        out.append(c0)
        heapq.heappush(pq, (0, 1, seq, c0))
        seq += 1
    for dest, (w_cost, w_fam) in walks.items():
        if m.tile_type[dest] == TILE_PORTAL and (cw := sim.clone()).step_walk(tid, dest, family=w_fam) and cw.step_portal(tid):
            ex = cw.teams[tid].tile_idx
            out.append(cw)
            if ex not in seen_exit or w_cost < seen_exit[ex]:
                seen_exit[ex] = w_cost
                heapq.heappush(pq, (w_cost, 1, seq, cw))
                seq += 1
    for dest in flies:
        if m.tile_type[dest] == TILE_PORTAL and (cs := sim.clone()).step_scroll(tid, dest) and cs.step_portal(tid):
            ex = cs.teams[tid].tile_idx
            out.append(cs)
            if ex not in seen_exit:
                seen_exit[ex] = 0
                heapq.heappush(pq, (0, 1, seq, cs))
                seq += 1
    while pq and len(m.portal_pairs) > 1:
        f_spent, hops, _, st = heapq.heappop(pq)
        cur = st.teams[tid].tile_idx
        if hops >= max_hops or f_spent > seen_exit.get(cur, f_spent) or st.teams[tid].ap < m.portal_action_cost:
            continue
        st_occ, reach = st.occupied_mask, st.owned_bfs(cur)
        c_unocc, c_occ = (
            (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
            if st.has_bagua
            else (m.move_unoccupied_food, m.move_occupied_food)
        )
        for p_ent in (ep for pair in m.portal_pairs for ep in pair if ep != cur):
            if (st_occ >> p_ent) & 1:
                if (steps := reach.get(p_ent, 0)) < 1:
                    continue
                step_f, fam = c_occ * steps, "OWN_TERRITORY_MOVE"
            elif ((st_occ >> cur) & 1) and p_ent in m.adj_indices[cur]:
                step_f, fam = c_unocc, "CONTINUOUS_EXPANSION"
            else:
                best_s = min((reach[nb] for nb in m.adj_indices[p_ent] if reach.get(nb, 0) >= 1), default=0)
                if best_s < 1:
                    continue
                step_f, fam = c_occ * best_s + c_unocc, "OWN_TERRITORY_MOVE"
            ex_cand, nxt_f = m.portal_partner_idx[p_ent], f_spent + step_f
            if (
                st.food >= step_f
                and (ex_cand not in seen_exit or nxt_f < seen_exit[ex_cand])
                and (cn := st.clone()).step_walk(tid, p_ent, family=fam)
                and cn.step_portal(tid)
            ):
                seen_exit[ex_cand] = nxt_f
                out.append(cn)
                heapq.heappush(pq, (nxt_f, hops + 1, seq, cn))
                seq += 1
    return out


def _expand_intraday_step(
    sim: FastSim, active_list: list[int], active_mask: int, max_hops: int, deadline: float
) -> list[FastSim]:
    m, occ, children = sim.model, sim.occupied_mask, []
    unlocked, anchors = [t for t in sim.teams if t.unlocked], _distinct_team_anchors(sim)
    if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        rem_buy = m.purchase_exp - sim.purchased_exp
        for tid in anchors:
            if (cf := sim.clone()).buy_level(tid, rem_buy):
                children.append(cf)
            for tid_u, ulv in m.team_unlock_levels:
                if tid_u > 0 and sim.level < ulv:
                    chunk = ((max(PERCENT_BASE, m.exp_for_level(ulv) - sim.exp) + PERCENT_BASE - 1) // PERCENT_BASE) * PERCENT_BASE
                    if 0 < chunk < rem_buy and (cp_s := sim.clone()).buy_level(tid, chunk):
                        children.append(cp_s)
    if sim.weekly_pool:
        for amt in sorted(set(sim.weekly_pool)):
            for tid in (anchors if _crosses_team_unlock(m, sim.level, m.level_for_exp(sim.exp + amt)) else [sim.current_team_id]):
                cw = sim.clone()
                cw.select_team(tid)
                if cw.claim_weekly(amt):
                    children.append(cw)
        if _crosses_team_unlock(m, sim.level, m.level_for_exp(sim.exp + sum(sim.weekly_pool))):
            nxt_ulv = next(ulv for tid_u, ulv in m.team_unlock_levels if tid_u > 0 and ulv > sim.level)
            for rev in (True, False):
                for tid in anchors:
                    cw = sim.clone()
                    cw.select_team(tid)
                    for amt in sorted(cw.weekly_pool, reverse=rev):
                        cw.claim_weekly(amt)
                        if cw.level >= nxt_ulv:
                            break
                    if cw.level >= nxt_ulv:
                        children.append(cw)
    if sim.daily_patrol_flags > 0 or sim.patrol_flags > 0:
        if (cp_one := sim.clone()).patrol():
            children.append(cp_one)
        if sim.conquest_points < m.merchant_price:
            cp_all = sim.clone()
            while cp_all.conquest_points < m.merchant_price and cp_all.patrol():
                pass
            if cp_all.conquest_points >= m.merchant_price:
                children.append(cp_all)
    has_zero_ap_open = any(m.ap_cost[u] == 0 and _tile_is_actionable(sim, u) for u in active_list)
    c_unocc, c_occ = (
        (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
        if sim.has_bagua
        else (m.move_unoccupied_food, m.move_occupied_food)
    )
    for team in unlocked:
        has_ap = (
            ((team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0)
            if (m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT))
            else (team.ap > 0)
        )
        can_hop = bool(m.portal_pairs) and (has_ap if m.portal_action_cost > 0 else (team.ap >= m.portal_action_cost))
        tid, cur_i = team.team_id, team.tile_idx
        if sim.can_resolve_current_tile(tid) and (cr := sim.clone()).resolve_current_tile(tid):
            children.append(cr)
        if not (has_ap or has_zero_ap_open or can_hop) or (
            sim.food < c_unocc
            and sim.scrolls == 0
            and not (can_hop and (sim.food >= c_occ or m.tile_type[cur_i] == TILE_PORTAL))
        ):
            continue
        walks = sim.reachable_walk_moves(tid)
        flies = set(sim.legal_flying_targets(tid)) if sim.scrolls > 0 else set()
        if can_hop:
            children.extend(_expand_portal_chains(sim, tid, walks, flies, max_hops))
        cands = canonicalize_leaf_order(
            m, occ, [i for i in (set(walks) | flies) if ((active_mask >> i) & 1) and m.tile_type[i] != TILE_PORTAL]
        )
        has_wm_b = team.has_buff(BUFF_KIND_WAR_MERIT)
        has_sup_b = team.has_buff(BUFF_KIND_SUPPLY)
        if m.num_tiles > 200 and (has_wm_b or has_sup_b):
            def _buff_cand_key(d: int) -> tuple[int, int, int]:
                tt_d = m.tile_type[d]
                w_g = m.resolve_wm_bonus_exp[d] if has_wm_b else 0
                s_g = (
                    0
                    if tt_d in (TILE_MERCHANT, TILE_TRAINING, TILE_CAMP)
                    else (
                        (m.post_bagua_challenge_food[d] - m.both_discount_challenge_food[d])
                        if sim.has_bagua
                        else (m.base_challenge_food[d] - m.supply_challenge_food[d])
                    )
                ) if has_sup_b else 0
                is_spec = tt_d in (TILE_CAMP, TILE_WATCHTOWER) or bool(m.bagua_bit[d])
                is_burn = not is_spec and ((has_sup_b and not has_wm_b and s_g == 0) or (has_wm_b and not has_sup_b and w_g == 0))
                fam_k = 0 if (d in walks and walks[d][1] == "CONTINUOUS_EXPANSION") else (1 if d in flies else 2)
                return (1 if is_burn else 0, -(w_g * 2 + s_g), fam_k)
            cands.sort(key=_buff_cand_key)
        else:
            cands.sort(
                key=lambda d: 0
                if (d in walks and walks[d][1] == "CONTINUOUS_EXPANSION")
                else (1 if d in flies else 2)
            )
        t_added = False
        for dest in cands:
            if t_added and time.perf_counter() >= deadline:
                break
            if not _team_can_admit(m, team, dest) or not _tile_is_actionable(sim, dest):
                continue
            tt = m.tile_type[dest]
            ch_c = (
                0
                if tt in (TILE_MERCHANT, TILE_TRAINING)
                else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=team.has_buff(BUFF_KIND_SUPPLY))
            )
            if (
                dest in walks
                and sim.food >= walks[dest][0] + ch_c
                and (cw := sim.clone()).step_walk(tid, dest, family=walks[dest][1])
                and cw.resolve_current_tile(tid)
            ):
                children.append(cw)
                t_added = True
            if (
                dest in flies
                and sim.food >= ch_c
                and (cs := sim.clone()).step_scroll(tid, dest)
                and cs.resolve_current_tile(tid)
            ):
                children.append(cs)
                t_added = True
    return children


def _close_day_variants(sim: FastSim) -> list[FastSim]:
    m, base = sim.model, sim.clone()
    if base.day == 1 and base.purchased_exp < m.purchase_exp:
        rem_b = m.purchase_exp - base.purchased_exp
        cand_tids = (*_distinct_team_anchors(base), *(t.team_id for t in base.teams if t.unlocked))
        if not any(base.buy_level(tid_b, rem_b) for tid_b in cand_tids):
            return []
    pre: list[FastSim] = []
    if not base.weekly_pool:
        pre.append(base)
    elif (base.day >= m.season_days) or ((base.day + 1) in m.weekly_refresh_days):
        if _crosses_team_unlock(m, base.level, m.level_for_exp(base.exp + sum(base.weekly_pool))):
            for tid in _distinct_team_anchors(base):
                ca = base.clone()
                ca.select_team(tid)
                for amt in list(ca.weekly_pool):
                    ca.claim_weekly(amt)
                pre.append(ca)
        else:
            for amt in list(base.weekly_pool):
                base.claim_weekly(amt)
            pre.append(base)
    else:
        nall = m.level_for_exp(base.exp + sum(base.weekly_pool))
        crosses_ul = _crosses_team_unlock(m, base.level, nall)
        gains_tier = (m.daily_food_for_level(nall) > m.daily_food_for_level(base.level)) or (
            m.patrol_count_for_level(nall) > m.patrol_count_for_level(base.level)
        )
        pre.append(base.clone())
        if not crosses_ul and gains_tier:
            cs = base.clone()
            target_df, target_pc = m.daily_food_for_level(nall), m.patrol_count_for_level(nall)
            for amt in sorted(cs.weekly_pool):
                cs.claim_weekly(amt)
                if m.daily_food_for_level(cs.level) >= target_df and m.patrol_count_for_level(cs.level) >= target_pc:
                    break
            pre.append(cs)
        elif crosses_ul:
            cs = base.clone()
            for amt in sorted(cs.weekly_pool):
                if not _crosses_team_unlock(m, cs.level, m.level_for_exp(cs.exp + amt)):
                    cs.claim_weekly(amt)
            if cs.weekly_pool != base.weekly_pool and (
                m.daily_food_for_level(cs.level) > m.daily_food_for_level(base.level)
                or m.patrol_count_for_level(cs.level) > m.patrol_count_for_level(base.level)
            ):
                pre.append(cs)
            for tid in _distinct_team_anchors(base):
                cu = base.clone()
                cu.select_team(tid)
                for amt in sorted(cu.weekly_pool, reverse=True):
                    cu.claim_weekly(amt)
                    if m.daily_food_for_level(cu.level) == m.daily_food_for_level(nall) and not _crosses_team_unlock(m, cu.level, nall):
                        break
                pre.append(cu)
    out: list[FastSim] = []
    for st in pre:
        if st.daily_patrol_flags > 0:
            st.patrol()
        if st.end_day():
            out.append(st)
    return out


def expand_window_actions(sim: FastSim, budget: SearchBudget) -> list[FastSim]:
    """Public soft-priced action expander executing the identical window beam expansion path."""
    if sim.season_over:
        return []
    m, directive = sim.model, MacroDirective()
    active_list, active_mask = _select_active_neighborhood(sim, set(), budget, None, directive)
    wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops, spec_mask = _precompute_window_potentials(m, active_list)
    f_sh = _calibrate_window_food_shadow(sim, sim.has_bagua or m.bagua_required_count > 0)
    bp = _WindowBlueprint(active_mask, {}, sim.has_bagua, sim.bagua_day, sim.activated_portal_mask, 0, 0, f_sh, float(m.exp_per_level))
    max_hops = max(2, min(len(m.portal_pairs), budget.max_revisit_copies_per_tile)) if m.portal_pairs else 1
    raw = _expand_intraday_step(sim, active_list, active_mask, max_hops, time.perf_counter() + budget.subproblem_seconds) + _close_day_variants(sim)
    scored = [(_state_potential_score(c, bp, directive, budget, wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops), c) for c in raw]
    return _select_diverse_beam(scored, max(2, budget.tail_beam_width * budget.max_revisit_copies_per_tile), spec_mask)


# ---------------------------------------------------------------------------
# Bug (1) Fix: Team-Bijection-Matched, Shortest-Bridge Re-Threaded, OTM-Guarded Suffix Rebasing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SuffixStep:
    orig_day: int
    orig_tid: int
    kind: str  # "RESOLVE" | "PORTAL"
    target_idx: int
    entry_idx: int  # portal entry idx for PORTAL, else -1
    used_scroll: bool
    orig_otm_steps: int


def _extract_team_suffix_plan(
    model: SeasonModel,
    incumbent_lines: Iterable[str] | None,
    start_day: int,
    fallback_events: list[tuple[int, int, int, str]],
) -> tuple[list[_SuffixStep], dict[int, int]]:
    """Extract per-team ordered suffix steps and reference team positions at `start_day`."""
    if incumbent_lines is None:
        steps = [
            _SuffixStep(dy, tid, "RESOLVE", idx, -1, False, 2)
            for dy, tid, idx, _ in fallback_events
            if dy >= start_day
        ]
        return steps, {}

    raw_list = list(incumbent_lines)
    ref_pos: dict[int, int] = {}
    try:
        ref_sim = replay_route_lines(model, raw_list, stop_before_day=start_day)
        for t in ref_sim.teams:
            if t.unlocked:
                ref_pos[t.team_id] = t.tile_idx
    except ValueError:
        ref_sim = None

    t_map = model.tile_to_idx
    steps: list[_SuffixStep] = []
    last_move_by_team: dict[int, tuple[str, int]] = {}
    for header_day, actions in _split_day_chunks(raw_list):
        cur_d = header_day or 1
        if cur_d < start_day:
            continue
        for act in actions:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "END_DAY":
                cur_d += 1
                last_move_by_team.clear()
                continue
            if cmd == "MOVE":
                idx = t_map.get(target)
                if idx is not None:
                    last_move_by_team[tid] = (act["family"] or "", idx)
            elif cmd == "SCROLL_TELEPORT":
                idx = t_map.get(target)
                if idx is not None:
                    last_move_by_team[tid] = ("FLYING_RAIJIN", idx)
            elif cmd == "TELEPORT":
                dst_idx = t_map.get(target)
                if dst_idx is not None:
                    ent_idx = model.portal_partner_idx[dst_idx]
                    steps.append(_SuffixStep(cur_d, tid, "PORTAL", dst_idx, ent_idx, False, 3))
                    last_move_by_team.pop(tid, None)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                idx = t_map.get(target)
                if idx is None or (cmd == "OCCUPY" and model.tile_type[idx] == TILE_PORTAL):
                    continue
                mv_fam, _ = last_move_by_team.pop(tid, ("", idx))
                used_scr = mv_fam == "FLYING_RAIJIN"
                allow_otm = 8 if mv_fam == "OWN_TERRITORY_MOVE" else 2
                steps.append(_SuffixStep(cur_d, tid, "RESOLVE", idx, -1, used_scr, allow_otm))
    return steps, ref_pos


def _match_teams_bijection(sim: FastSim, ref_pos: dict[int, int]) -> dict[int, int]:
    """Match original team IDs `orig_tid -> cur_tid` minimizing portal/hex distance."""
    m = sim.model
    cur_unlocked = [t.team_id for t in sim.teams if t.unlocked]
    if not ref_pos or not cur_unlocked:
        return {i: i for i in range(m.max_teams)}
    orig_ids = sorted(ref_pos.keys())
    if len(orig_ids) <= len(cur_unlocked):
        best_cost = None
        best_map: dict[int, int] = {}
        for perm in permutations(cur_unlocked, len(orig_ids)):
            cost = 0
            for o_id, c_id in zip(orig_ids, perm):
                d = int(m.portal_dist[sim.teams[c_id].tile_idx, ref_pos[o_id]])
                cost += d if d < m.unreachable_hops else 500
                if o_id != c_id:
                    cost += 1
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_map = dict(zip(orig_ids, perm))
        for i in range(m.max_teams):
            if i not in best_map:
                rem = [c for c in range(m.max_teams) if c not in best_map.values()]
                best_map[i] = rem[0] if rem else (i % max(1, len(cur_unlocked)))
        return best_map
    return {i: (i if i in cur_unlocked else cur_unlocked[0]) for i in range(m.max_teams)}


def _build_portal_aware_bridge_steps(
    sim: FastSim, team_id: int, goal_idx: int, max_unowned: int = 20
) -> list[_SuffixStep]:
    """0-1 Dijkstra bridge from `team_id`'s owned component to `goal_idx` (supporting `305` portals)."""
    m, occ = sim.model, sim.occupied_mask
    tm = sim._unlocked_team(team_id)
    if tm is None or goal_idx < 0 or goal_idx >= m.num_tiles:
        return []
    reach0 = sim.owned_bfs(tm.tile_idx)
    if goal_idx in reach0 or any(nb in reach0 for nb in m.adj_indices[goal_idx]):
        return []
    has_precious_buff = tm.has_buff(BUFF_KIND_WAR_MERIT) or tm.has_buff(BUFF_KIND_SUPPLY)
    allow_portal = not has_precious_buff or m.component_id[tm.tile_idx] != m.component_id[goal_idx]

    # `(unowned_steps, -density_tie, u)`
    best_c: dict[int, tuple[int, float]] = {}
    parent: dict[int, tuple[int, str, int]] = {}  # `v -> (prev_u, kind, aux_portal_entry)`
    hq: list[tuple[int, float, int]] = []
    for u0, d_otm in reach0.items():
        if d_otm <= 16:
            c0 = (0, float(d_otm) * 0.01)
            best_c[u0] = c0
            parent[u0] = (-1, "START", -1)
            heapq.heappush(hq, (c0[0], c0[1], u0))

    found_end = -1
    while hq:
        un_c, tie_c, u = heapq.heappop(hq)
        if (un_c, tie_c) > best_c.get(u, (999, 999.0)):
            continue
        if u == goal_idx or (goal_idx in m.adj_indices[u] and m.tile_type[u] != TILE_PORTAL):
            found_end = u
            break
        if un_c >= max_unowned:
            continue
        for nb in m.adj_indices[u]:
            tt = m.tile_type[nb]
            if tt == TILE_BARRIER:
                continue
            if tt == TILE_PORTAL:
                if not allow_portal:
                    continue
                p_out = m.portal_partner_idx[nb]
                if p_out < 0:
                    continue
                nc = (un_c, tie_c + 0.05)
                if nc < best_c.get(p_out, (999, 999.0)):
                    best_c[p_out] = nc
                    parent[p_out] = (u, "PORTAL", nb)
                    heapq.heappush(hq, (nc[0], nc[1], p_out))
            elif (occ >> nb) & 1:
                nc = (un_c, tie_c + 0.01)
                if nc < best_c.get(nb, (999, 999.0)):
                    best_c[nb] = nc
                    parent[nb] = (u, "OWNED", -1)
                    heapq.heappush(hq, (nc[0], nc[1], nb))
            elif _tile_is_actionable(sim, nb):
                ch_est = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.post_bagua_challenge_food[nb]
                dens = float(m.resolve_base_exp[nb]) / float(max(1, 40 + ch_est))
                nc = (un_c + 1, tie_c - dens * 0.1)
                if nc < best_c.get(nb, (999, 999.0)):
                    best_c[nb] = nc
                    parent[nb] = (u, "RESOLVE", -1)
                    heapq.heappush(hq, (nc[0], nc[1], nb))

    if found_end < 0:
        return []
    out_steps: list[_SuffixStep] = []
    cur = found_end
    while cur >= 0 and parent.get(cur, (-1, "START", -1))[1] != "START":
        pu, pk, p_ent = parent[cur]
        if pk == "RESOLVE":
            out_steps.append(_SuffixStep(sim.day, team_id, "RESOLVE", cur, -1, False, 8))
        elif pk == "PORTAL":
            out_steps.append(_SuffixStep(sim.day, team_id, "PORTAL", cur, p_ent, False, 8))
        cur = pu
    out_steps.reverse()
    return out_steps


def _find_shortest_unoccupied_bridge(
    sim: FastSim, team_id: int, target_idx: int, max_bridge_len: int = 8, max_otm_steps: int = 6
) -> int | None:
    """If `target_idx` is separated from `team_id`'s local owned frontier by <= `max_bridge_len` unoccupied tiles, return first step."""
    m, occ = sim.model, sim.occupied_mask
    reach = sim.owned_bfs(sim.teams[team_id].tile_idx)
    seeds = [u for u, st in reach.items() if st <= max_otm_steps]
    if not seeds:
        return None
    vis: set[int] = set(seeds)
    first_step: dict[int, int] = {}
    q: deque[tuple[int, int]] = deque()
    for s_u in seeds:
        for nb in m.adj_indices[s_u]:
            if nb not in vis and not ((occ >> nb) & 1) and m.tile_type[nb] not in (TILE_BARRIER, TILE_PORTAL):
                if nb == target_idx:
                    return nb
                if _tile_is_actionable(sim, nb):
                    vis.add(nb)
                    first_step[nb] = nb
                    q.append((nb, 1))
    while q:
        cur, dist = q.popleft()
        if dist >= max_bridge_len:
            continue
        for nb in m.adj_indices[cur]:
            if nb == target_idx:
                return first_step[cur]
            if nb not in vis and not ((occ >> nb) & 1) and m.tile_type[nb] not in (TILE_BARRIER, TILE_PORTAL) and _tile_is_actionable(sim, nb):
                vis.add(nb)
                first_step[nb] = first_step[cur]
                q.append((nb, dist + 1))
    return None


def _rebase_suffix_onto_sim(
    sim_mid: FastSim,
    suffix_events: list[tuple[int, int, int, str]],
    directive: MacroDirective | None = None,
    lookahead: int = 0,
    deadline: float | None = None,
    *,
    incumbent_lines: Iterable[str] | None = None,
) -> FastSim:
    """Team-aware, shortest-bridge re-threaded, OTM-guarded suffix rebaser."""
    if sim_mid.season_over:
        return sim_mid.clone()

    # Exact fast-path: if `incumbent_lines` can replay verbatim from `sim_mid.day` onto `sim_mid`, check first!
    m = sim_mid.model
    raw_lines = list(incumbent_lines) if incumbent_lines is not None else None
    if raw_lines is not None:
        exact_probe = sim_mid.clone()
        ok_exact = True
        t_map, tp_map = m.tile_to_idx, m.data.teleport_map
        for header_day, actions in _split_day_chunks(raw_lines):
            if header_day is not None and header_day < sim_mid.day:
                continue
            if header_day is not None and exact_probe.day != header_day:
                ok_exact = False
                break
            prev: dict[str, Any] | None = None
            for act in actions:
                cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
                if cmd == "END_DAY":
                    if not exact_probe.end_day():
                        ok_exact = False
                        break
                    prev = act
                    continue
                if cmd == "BUY_LEVEL":
                    ok_a = exact_probe.buy_level(tid, act["amount"])
                elif cmd == "SELECT_TEAM":
                    ok_a = exact_probe.select_team(tid)
                elif cmd == "CLAIM_WEEKLY":
                    ok_a = exact_probe.claim_weekly(act["amount"])
                elif cmd == "PATROL":
                    ok_a = exact_probe.patrol()
                elif cmd == "MOVE":
                    di = t_map.get(target)
                    ok_a = di is not None and exact_probe.step_walk(tid, di, family=None)
                elif cmd == "TELEPORT":
                    di, tm = t_map.get(target), exact_probe._unlocked_team(tid)
                    ok_a = tm is not None and di is not None and m.portal_partner_idx[tm.tile_idx] == di and exact_probe.step_portal(tid)
                elif cmd == "SCROLL_TELEPORT":
                    di = t_map.get(target)
                    ok_a = di is not None and exact_probe.step_scroll(tid, di)
                elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                    if cmd == "OCCUPY" and prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map:
                        prev = act
                        continue
                    di = t_map.get(target)
                    ok_a = di is not None and exact_probe._unlocked_team(tid) is not None and exact_probe.teams[tid].tile_idx == di and exact_probe.resolve_current_tile(tid)
                else:
                    ok_a = False
                if not ok_a:
                    ok_exact = False
                    break
                prev = act
            if not ok_exact:
                break
        if ok_exact and exact_probe.season_over:
            # If window saved extra food, spend any surplus food cleanly at endgame!
            if exact_probe.food >= m.bagua_move_unoccupied_food:
                return _harvest_endgame_frontier(exact_probe, act_d=directive)
            return exact_probe

    sim = sim_mid.clone()
    act_d = directive or MacroDirective()
    steps, ref_pos = _extract_team_suffix_plan(m, raw_lines, sim.day, suffix_events)
    perm = _match_teams_bijection(sim, ref_pos)
    team_queues: dict[int, deque[_SuffixStep]] = {t_i: deque() for t_i in range(m.max_teams)}
    for st_item in steps:
        mapped_tid = perm.get(st_item.orig_tid, st_item.orig_tid % m.max_teams)
        team_queues[mapped_tid].append(st_item)

    # Strip already-resolved suffix heads FIRST, then prepend portal-aware Steiner bridges!
    if m.num_tiles > 200:
        for mapped_tid, q_init in team_queues.items():
            while q_init and q_init[0].kind == "RESOLVE" and not _tile_is_actionable(sim, q_init[0].target_idx):
                q_init.popleft()
            if q_init and sim._unlocked_team(mapped_tid) is not None:
                head_goal = q_init[0].entry_idx if q_init[0].kind == "PORTAL" else q_init[0].target_idx
                br_init = _build_portal_aware_bridge_steps(sim, mapped_tid, head_goal, max_unowned=20)
                if br_init:
                    for b_st in reversed(br_init):
                        q_init.appendleft(b_st)

    f_clear = _calibrate_window_food_shadow(sim, True)
    tower_min, camp_max = dict(act_d.tower_min_day), dict(act_d.camp_max_day)
    bag_by_bit = {b_bit: [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit] for b_bit in m.bagua_badge_bits_by_id.values()}
    key_targets = (*m.camp_indices, *m.watchtower_indices, *m.training_indices, *m.boss_indices, *m.merchant_indices)

    def _can_resolve_dest(team: FastTeam, dest: int, w_cost: int) -> bool:
        tt = m.tile_type[dest]
        if tt in (TILE_PORTAL, TILE_BARRIER) or not _tile_is_actionable(sim, dest) or not _team_can_admit(m, team, dest):
            return False
        if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
            return False
        if tt == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[dest] is not None and team.trial_count >= m.max_trial_buffs_per_team:
            return False
        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=team.has_buff(BUFF_KIND_SUPPLY))
        return sim.food >= w_cost + ch

    def _eval_local_cand(team: FastTeam, dest: int, w_cost: int, *, used_scroll: bool = False) -> float | None:
        if not _can_resolve_dest(team, dest, w_cost):
            return None
        tt = m.tile_type[dest]
        unocc_f = m.bagua_move_unoccupied_food if sim.has_bagua else m.move_unoccupied_food
        otm_part = 0 if used_scroll else max(0, w_cost - unocc_f)
        # Strict OTM guard: never spend > 3 OTM steps on ordinary tiles, or > 8 OTM steps on special tiles!
        c_occ = m.bagua_move_occupied_food if sim.has_bagua else m.move_occupied_food
        is_high = tt in (TILE_BOSS, TILE_TRAINING, TILE_CAMP, TILE_WATCHTOWER, TILE_MERCHANT) or bool(m.bagua_bit[dest])
        max_allowed_otm = (8 if sim.day < m.season_days - 2 else 14) * c_occ if is_high else (3 if sim.day < m.season_days - 2 else 6) * c_occ
        if otm_part > max_allowed_otm:
            return None
        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=team.has_buff(BUFF_KIND_SUPPLY))
        val = float(
            m.resolve_exp(dest, has_war_merit=team.has_buff(BUFF_KIND_WAR_MERIT))
            + (m.camp_food_by_day[sim.day] * f_clear * 2.0 if tt == TILE_CAMP else 0.0)
        )
        if tt == TILE_WATCHTOWER and sim.day < tower_min.get(dest, 1):
            val -= float(m.exp_per_level)
        if tt == TILE_CAMP and sim.day > camp_max.get(dest, m.season_days):
            val -= float(m.exp_per_level)
        if team.has_buff(BUFF_KIND_WAR_MERIT) and m.resolve_wm_bonus_exp[dest] < 24 and sim.day < m.season_days - 3:
            val -= 18.0
        if team.has_buff(BUFF_KIND_SUPPLY) and ch < 80 and sim.day < m.season_days - 3:
            val -= 16.0
        if not sim.has_bagua and m.bagua_required_count > 0 and not act_d.forbid_bagua and sim.day >= act_d.min_bagua_day:
            for b_bit, c_list in bag_by_bit.items():
                if not (sim.bagua_mask & b_bit) and c_list:
                    d_b = min(int(m.portal_dist[dest, c_u]) for c_u in c_list)
                    if 0 <= d_b < m.unreachable_hops:
                        val += 65.0 / float(d_b + 1)
        for kv in open_kv:
            d_k = int(m.portal_dist[dest, kv])
            if 0 <= d_k <= 6:
                val += 18.0 / float(d_k + 1)
        scr_cost = float(unocc_f + 4 * c_occ) if (used_scroll and sim.day < m.season_days - 2) else 0.0
        tot_f = float(w_cost + ch) + scr_cost
        # Net surplus over `f_clear` with extra penalty on OTM food!
        return val - tot_f * f_clear - float(otm_part) * f_clear * 0.65

    open_kv = [kv for kv in key_targets if _tile_is_actionable(sim, kv)]
    win_k = max(4, min(10, lookahead if lookahead > 0 else 6)) if m.num_tiles > 200 else max(3, min(8, lookahead if lookahead > 0 else 5))
    rebase_dl = max(deadline or 0.0, time.perf_counter() + 0.85) if m.num_tiles > 200 else deadline

    while not sim.season_over:
        over_dl = rebase_dl is not None and time.perf_counter() >= rebase_dl
        open_kv = [kv for kv in open_kv if _tile_is_actionable(sim, kv)]
        if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
            rem_b = m.purchase_exp - sim.purchased_exp
            any(sim.buy_level(t.team_id, rem_b) for t in sim.teams if t.unlocked)

        progressed = True
        guard_steps = 0
        while progressed and guard_steps < m.num_tiles * 2:
            guard_steps += 1
            progressed = False
            if (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0) and sim.conquest_points < m.merchant_price and sim.occupied_count >= m.patrol_unlock_min_occupied:
                sim.patrol()
            unocc_f, c_occ = (
                (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
                if sim.has_bagua
                else (m.move_unoccupied_food, m.move_occupied_food)
            )
            for team in sim.teams:
                if not team.unlocked:
                    continue
                tid, cur_i = team.team_id, team.tile_idx
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    continue
                q_t = team_queues.get(tid)
                while q_t and (
                    (q_t[0].kind == "RESOLVE" and not _tile_is_actionable(sim, q_t[0].target_idx))
                    or (q_t[0].kind == "PORTAL" and cur_i == q_t[0].target_idx)
                ):
                    q_t.popleft()

                has_ap = (
                    ((team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0)
                    if (m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT))
                    else (team.ap > 0)
                )
                if not has_ap and all((sim.trained_mask >> u) & 1 for u in m.training_indices) and not any(
                    m.ap_cost[c_i] == 0 and _tile_is_actionable(sim, c_i) for c_i in m.camp_indices
                ):
                    if not (q_t and q_t[0].kind == "PORTAL" and m.portal_action_cost == 0):
                        continue

                if sim.food < unocc_f and sim.scrolls == 0:
                    if not (q_t and q_t[0].kind == "PORTAL" and cur_i == q_t[0].entry_idx):
                        continue

                walks = sim.reachable_walk_moves(tid)
                flies = set(sim.legal_flying_targets(tid)) if (sim.scrolls > 0 and not over_dl) else set()

                # 1. Try team's own planned suffix queue with bounded OTM & 8-step shortest-bridge re-threading!
                acted_from_q = False
                if q_t:
                    scan_lim = min(len(q_t), 3 if over_dl else win_k)
                    for q_pos in range(scan_lim):
                        item = q_t[q_pos]
                        if item.kind == "PORTAL":
                            if q_pos > 0 or team.ap < m.portal_action_cost:
                                continue
                            if cur_i == item.entry_idx and sim.step_portal(tid):
                                q_t.popleft()
                                progressed = acted_from_q = True
                                break
                            if item.entry_idx in walks and walks[item.entry_idx][0] <= unocc_f + 6 * c_occ:
                                if sim.step_walk(tid, item.entry_idx) and sim.step_portal(tid):
                                    q_t.popleft()
                                    progressed = acted_from_q = True
                                    break
                            continue

                        dest = item.target_idx
                        if not _tile_is_actionable(sim, dest):
                            continue
                        if item.used_scroll and dest in flies and _can_resolve_dest(team, dest, 0):
                            if sim.step_scroll(tid, dest) and sim.resolve_current_tile(tid):
                                del q_t[q_pos]
                                progressed = acted_from_q = True
                                break
                        if dest in walks:
                            w_c, w_fam = walks[dest]
                            otm_c = 0 if w_fam == "CONTINUOUS_EXPANSION" else max(0, w_c - unocc_f)
                            if otm_c <= max(4, item.orig_otm_steps + 3) * c_occ and _can_resolve_dest(team, dest, w_c):
                                if sim.step_walk(tid, dest, family=w_fam) and sim.resolve_current_tile(tid):
                                    del q_t[q_pos]
                                    progressed = acted_from_q = True
                                    break
                            if otm_c >= 6 * c_occ and dest in flies and _can_resolve_dest(team, dest, 0):
                                if sim.step_scroll(tid, dest) and sim.resolve_current_tile(tid):
                                    del q_t[q_pos]
                                    progressed = acted_from_q = True
                                    break
                        elif q_pos == 0 and not over_dl and sim.food >= unocc_f + m.post_bagua_challenge_food[dest]:
                            br_step = _find_shortest_unoccupied_bridge(
                                sim, tid, dest, max_bridge_len=(8 if m.num_tiles > 200 else 4), max_otm_steps=(6 if m.num_tiles > 200 else 3)
                            )
                            if br_step is not None and br_step in walks and _can_resolve_dest(team, br_step, walks[br_step][0]):
                                if sim.step_walk(tid, br_step, family=walks[br_step][1]) and sim.resolve_current_tile(tid):
                                    progressed = acted_from_q = True
                                    break
                            # Only compute a multi-step portal bridge if `dest` is genuinely disconnected from `occupied_mask`!
                            if m.num_tiles > 200 and not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[dest]):
                                br_long = _build_portal_aware_bridge_steps(sim, tid, dest, max_unowned=16)
                                if br_long:
                                    for b_st in reversed(br_long):
                                        q_t.appendleft(b_st)
                                    # Immediately try stepping the first bridge item if affordable; else drop if impossible today
                                    first_b = q_t[0]
                                    if first_b.kind == "PORTAL" and first_b.entry_idx in walks and sim.step_walk(tid, first_b.entry_idx) and sim.step_portal(tid):
                                        q_t.popleft()
                                        progressed = acted_from_q = True
                                    elif first_b.kind == "RESOLVE" and first_b.target_idx in walks and _can_resolve_dest(team, first_b.target_idx, walks[first_b.target_idx][0]):
                                        if sim.step_walk(tid, first_b.target_idx, family=walks[first_b.target_idx][1]) and sim.resolve_current_tile(tid):
                                            q_t.popleft()
                                            progressed = acted_from_q = True
                                    break
                    # Mandatory Fix 2: Pop stale unreachable ordinary filler items after +4 days (NEVER pop watchtowers/bosses/trainings/camps/bagua!)
                    if m.num_tiles > 200 and not acted_from_q and q_t and sim.day > q_t[0].orig_day + 4:
                        hd = q_t[0]
                        is_precious = hd.kind == "PORTAL" or (
                            m.tile_type[hd.target_idx] in (TILE_WATCHTOWER, TILE_BOSS, TILE_TRAINING, TILE_CAMP, TILE_MERCHANT)
                            or bool(m.bagua_bit[hd.target_idx])
                        )
                        if not is_precious or sim.day > hd.orig_day + 14:
                            q_t.popleft()
                            progressed = True
                            continue
                if acted_from_q:
                    continue

                # 2. If team still has future queued items for later days, do NOT wander off unless near season end or AP would cap!
                ap_would_cap = (team.ap + m.daily_action_recovery) > m.max_action_storage
                if q_t and sim.day < m.season_days - 3 and not ap_would_cap and sim.food < 3500 and q_t[0].orig_day > sim.day + 1:
                    continue

                # 3. Local OTM-guarded frontier expansion
                best_cand: tuple[float, int, bool] | None = None
                cand_pool = walks.keys() if over_dl else canonicalize_leaf_order(m, sim.occupied_mask, set(walks) | flies)
                for dest in cand_pool:
                    if dest in walks:
                        sc_w = _eval_local_cand(team, dest, walks[dest][0], used_scroll=False)
                        if sc_w is not None and sc_w > -4.0 and (best_cand is None or sc_w > best_cand[0]):
                            best_cand = (sc_w, dest, False)
                    if dest in flies:
                        sc_f = _eval_local_cand(team, dest, 0, used_scroll=True)
                        if sc_f is not None and sc_f > 2.0 and (best_cand is None or sc_f > best_cand[0]):
                            best_cand = (sc_f, dest, True)
                if best_cand is not None:
                    _, chosen_d, use_fly = best_cand
                    if (sim.step_scroll(tid, chosen_d) if use_fly else sim.step_walk(tid, chosen_d)) and sim.resolve_current_tile(tid):
                        progressed = True

        if sim.weekly_pool:
            nall = m.level_for_exp(sim.exp + sum(sim.weekly_pool))
            if (
                (sim.day >= m.season_days)
                or ((sim.day + 1) in m.weekly_refresh_days)
                or _crosses_team_unlock(m, sim.level, nall)
                or (m.daily_food_for_level(nall) > m.daily_food_for_level(sim.level))
            ):
                if anchors := _distinct_team_anchors(sim):
                    sim.select_team(anchors[0])
                for amt in sorted(sim.weekly_pool):
                    sim.claim_weekly(amt)
        if sim.daily_patrol_flags > 0:
            sim.patrol()
        if m.num_tiles > 200 and sim.day >= m.season_days and sim.food >= m.bagua_move_unoccupied_food:
            return _harvest_endgame_frontier(sim, act_d=act_d)
        sim.end_day()
    return sim


def _harvest_endgame_frontier(sim_in: FastSim, *, act_d: MacroDirective | None = None, donor_mask: int = 0) -> FastSim:
    """Spend remaining food on the final days via 1-step & 2..6-step high-yield Steiner pockets."""
    m = sim_in.model
    # Replay up to last 3 days if `sim_in` is already `season_over`, or run directly if before `end_day`
    if sim_in.season_over:
        cut_d = max(1, m.season_days - 2)
        sim = replay_route_lines(m, sim_in.lines, stop_before_day=cut_d)
        suf_ev = [e for e in extract_route_resolutions(m, sim_in.lines) if e[0] >= cut_d]
        # Replay existing final days EXCEPT the very last `END_DAY` on `season_days`
        for header_day, actions in _split_day_chunks(sim_in.lines):
            if header_day is not None and header_day < cut_d:
                continue
            for act in actions:
                cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
                if cmd == "END_DAY":
                    if sim.day >= m.season_days:
                        break
                    sim.end_day()
                elif cmd == "CLAIM_WEEKLY":
                    sim.claim_weekly(act["amount"])
                elif cmd == "PATROL":
                    sim.patrol()
                elif cmd == "SELECT_TEAM":
                    sim.select_team(tid)
                elif cmd == "MOVE":
                    di = m.tile_to_idx.get(target)
                    if di is not None:
                        sim.step_walk(tid, di, family=None)
                elif cmd == "TELEPORT":
                    sim.step_portal(tid)
                elif cmd == "SCROLL_TELEPORT":
                    di = m.tile_to_idx.get(target)
                    if di is not None:
                        sim.step_scroll(tid, di)
                elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                    di = m.tile_to_idx.get(target)
                    if di is not None and m.tile_type[di] != TILE_PORTAL:
                        sim.resolve_current_tile(tid)
    else:
        sim = sim_in.clone()

    if sim.season_over:
        return sim

    # Greedily harvest highest EXP/food 1-step leaves AND 2..4-step merchant/Swift/Lv6 corridors on `season_days`!
    while not sim.season_over:
        if (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0) and sim.conquest_points < m.merchant_price:
            sim.patrol()
        best_seq: tuple[float, int, list[tuple[bool, int]]] | None = None
        unocc_f, c_occ = (
            (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
            if sim.has_bagua
            else (m.move_unoccupied_food, m.move_occupied_food)
        )
        for team in sim.teams:
            if not team.unlocked:
                continue
            tid = team.team_id
            ap_avail = team.ap + team.buff_remaining(BUFF_KIND_SWIFT)
            if ap_avail <= 0:
                continue
            walks = sim.reachable_walk_moves(tid)
            flies = set(sim.legal_flying_targets(tid)) if sim.scrolls > 0 else set()

            # 1-step candidates
            for dest in set(walks) | flies:
                tt = m.tile_type[dest]
                if tt in (TILE_PORTAL, TILE_BARRIER) or not _tile_is_actionable(sim, dest) or not _team_can_admit(m, team, dest):
                    continue
                if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                    continue
                if tt == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[dest] is not None and team.trial_count >= m.max_trial_buffs_per_team:
                    continue
                ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=team.has_buff(BUFF_KIND_SUPPLY))
                use_fly = False
                if dest in walks:
                    m_cost = walks[dest][0]
                    if dest in flies and m_cost >= unocc_f + 4 * c_occ:
                        use_fly, m_cost = True, 0
                else:
                    use_fly, m_cost = True, 0
                tot_c = m_cost + ch
                if sim.food < tot_c:
                    continue
                exp_g = m.resolve_exp(dest, has_war_merit=team.has_buff(BUFF_KIND_WAR_MERIT))
                cf_g = m.camp_food_by_day[sim.day] if tt == TILE_CAMP else 0
                donor_b = 0.008 if ((donor_mask >> dest) & 1) else 0.0
                net_c = max(1, tot_c - cf_g)
                ratio = float(exp_g) / float(net_c) + donor_b
                if tt == TILE_WATCHTOWER and m.watchtower_by_idx[dest].buff_kind == BUFF_KIND_SWIFT:
                    ratio += 0.08
                if best_seq is None or ratio > best_seq[0]:
                    best_seq = (ratio, tid, [(use_fly, dest)])

            # 2..8 step Steiner chains to `302` merchants, `5045` Swift, Bosses, Trainings, or Lv4+ pockets (lifted endgame OTM cap!)
            max_end_otm_steps = 22 if sim.day >= m.season_days - 2 else 5
            if ap_avail >= 2 and sim.food >= unocc_f * 2:
                frontier_1 = [
                    d
                    for d in walks
                    if m.tile_type[d] not in (TILE_PORTAL, TILE_BARRIER)
                    and _tile_is_actionable(sim, d)
                    and walks[d][0] <= unocc_f + max_end_otm_steps * c_occ
                ]
                for b1 in frontier_1:
                    ch1 = 0 if m.tile_type[b1] in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(b1, has_bagua=sim.has_bagua, has_supply=False)
                    c1 = walks[b1][0] + ch1
                    e1 = m.resolve_base_exp[b1]
                    if sim.food < c1 + unocc_f:
                        continue
                    for b2 in m.adj_indices[b1]:
                        if b2 == b1 or ((sim.occupied_mask >> b2) & 1) or not _tile_is_actionable(sim, b2) or m.tile_type[b2] in (TILE_PORTAL, TILE_BARRIER):
                            continue
                        tt2 = m.tile_type[b2]
                        if tt2 == TILE_MERCHANT and sim.conquest_points < m.merchant_price * (2 if m.tile_type[b1] == TILE_MERCHANT else 1):
                            continue
                        ch2 = 0 if tt2 in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(b2, has_bagua=sim.has_bagua, has_supply=False)
                        c12 = c1 + unocc_f + ch2
                        e12 = e1 + m.resolve_base_exp[b2]
                        if sim.food >= c12 and (tt2 in (TILE_MERCHANT, TILE_BOSS, TILE_TRAINING, TILE_WATCHTOWER) or m.tile_level[b2] >= 4):
                            r12 = float(e12) / float(max(1, c12)) + (0.01 if ((donor_mask >> b2) & 1) else 0.0)
                            if best_seq is None or r12 > best_seq[0]:
                                best_seq = (r12, tid, [(False, b1), (False, b2)])
                        if ap_avail >= 3 and sim.food >= c12 + unocc_f:
                            for b3 in m.adj_indices[b2]:
                                if b3 in (b1, b2) or ((sim.occupied_mask >> b3) & 1) or not _tile_is_actionable(sim, b3):
                                    continue
                                if m.tile_type[b3] == TILE_MERCHANT and sim.conquest_points >= m.merchant_price:
                                    c123 = c12 + unocc_f
                                    e123 = e12 + m.resolve_base_exp[b3]
                                    if sim.food >= c123:
                                        r123 = float(e123) / float(max(1, c123))
                                        if best_seq is None or r123 > best_seq[0]:
                                            best_seq = (r123, tid, [(False, b1), (False, b2), (False, b3)])

            # Also check 4..8-step merchant/watchtower corridors (e.g. `[3551..3155]` = 7 steps -> +270 EXP) when `sim.food >= 450`!
            if ap_avail >= 4 and sim.food >= 450 and sim.day >= m.season_days - 2:
                for cor_seq in _find_shortest_unowned_corridors(m, sim, max_len=min(8, ap_avail)):
                    if len(cor_seq) < 4 or cor_seq[0] not in walks:
                        continue
                    intr_c = _corridor_intrinsic_cost_and_exp(m, sim, cor_seq)
                    if intr_c is None:
                        continue
                    f_in, ap_in, e_in, cp_in = intr_c
                    if ap_in > ap_avail or sim.conquest_points < cp_in:
                        continue
                    entry_otm = max(0, walks[cor_seq[0]][0] - unocc_f)
                    tot_cor_f = f_in + entry_otm
                    if sim.food >= tot_cor_f:
                        r_cor = float(e_in) / float(max(1, tot_cor_f))
                        if best_seq is None or r_cor > best_seq[0]:
                            best_seq = (r_cor, tid, [(False, x_c) for x_c in cor_seq])

        if best_seq is not None:
            _, b_tid, seq_moves = best_seq
            ok_chain = True
            probe = sim.clone()
            for use_fly, d_idx in seq_moves:
                if not ((probe.step_scroll(b_tid, d_idx) if use_fly else probe.step_walk(b_tid, d_idx)) and probe.resolve_current_tile(b_tid)):
                    ok_chain = False
                    break
            if ok_chain:
                sim = probe
                continue
        # Close current day
        for amt in list(sim.weekly_pool):
            sim.claim_weekly(amt)
        if sim.daily_patrol_flags > 0:
            sim.patrol()
        sim.end_day()
    return sim if sim.pure_exp >= sim_in.pure_exp else sim_in


# ---------------------------------------------------------------------------
# Surgical Warm-Start LNS Operators: Tarjan Leaf/Spur Swap + Scroll/Portal OTM Fix
# ---------------------------------------------------------------------------


def _find_shortest_unowned_corridors(model: SeasonModel, base_sim: FastSim, max_len: int = 8) -> list[tuple[int, ...]]:
    """Find shortest unowned paths `(v_1, ..., v_L)` from `occupied_mask` to high-value uncaptured targets."""
    occ = base_sim.occupied_mask
    done = base_sim.occupied_mask | base_sim.traded_mask | base_sim.trained_mask
    dist: dict[int, int] = {}
    parent: dict[int, int] = {}
    q: deque[int] = deque()
    for u in range(model.num_tiles):
        if ((done >> u) & 1) or model.tile_type[u] in (TILE_PORTAL, TILE_BARRIER):
            continue
        if any((occ >> nb) & 1 for nb in model.adj_indices[u]):
            dist[u] = 1
            parent[u] = -1
            q.append(u)

    def _step_density(x: int) -> float:
        ch = 0 if model.tile_type[x] in (TILE_MERCHANT, TILE_TRAINING) else model.post_bagua_challenge_food[x]
        return float(model.resolve_base_exp[x]) / float(max(1, model.bagua_move_unoccupied_food + ch))

    while q:
        u = q.popleft()
        du = dist[u]
        if du >= max_len:
            continue
        for v in sorted(model.adj_indices[u], key=_step_density, reverse=True):
            if ((done >> v) & 1) or model.tile_type[v] in (TILE_PORTAL, TILE_BARRIER):
                continue
            if v not in dist:
                dist[v] = du + 1
                parent[v] = u
                q.append(v)

    corridors: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for target, d_t in dist.items():
        tt = model.tile_type[target]
        is_tab = model.base_challenge_food[target] == 100 and model.resolve_base_exp[target] >= 40
        if d_t == 1:
            if _tile_is_actionable(base_sim, target):
                seq = (target,)
                if seq not in seen:
                    seen.add(seq)
                    corridors.append(seq)
        else:
            is_prize = (
                tt in (TILE_MERCHANT, TILE_BOSS, TILE_TRAINING, TILE_WATCHTOWER, TILE_CAMP)
                or model.tile_level[target] >= 4
                or (d_t <= 3 and (is_tab or model.tile_level[target] >= 3))
            )
            if not is_prize:
                continue
            path: list[int] = []
            cur = target
            while cur != -1:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            seq = tuple(path)
            if seq not in seen:
                seen.add(seq)
                corridors.append(seq)

    multi_corridors = [c for c in corridors if len(c) >= 2]
    for i in range(len(multi_corridors)):
        c1 = multi_corridors[i]
        s1 = set(c1)
        for j in range(i + 1, len(multi_corridors)):
            c2 = multi_corridors[j]
            if s1 & set(c2):
                merged = list(c1) + [x for x in c2 if x not in s1]
                if len(merged) <= max_len + 2:
                    t_m = tuple(merged)
                    if t_m not in seen:
                        seen.add(t_m)
                        corridors.append(t_m)
    return corridors


def _corridor_intrinsic_cost_and_exp(
    model: SeasonModel, base_sim: FastSim, seq: tuple[int, ...]
) -> tuple[int, int, int, int] | None:
    """Return `(base_food, req_raw_ap, exp_gain, cp_needed)` assuming 0 entry OTM and post-Bagua."""
    mv_bg, occ_bg = model.bagua_move_unoccupied_food, model.bagua_move_occupied_food
    f_cost = 0
    max_raw_ap = 0
    cur_ap_used = 0
    swift_rem = 0
    supply_rem = 0
    wm_rem = 0
    exp_gain = 0
    cp_need = 0
    virt_occ = base_sim.occupied_mask
    cur_pos = -1
    for idx_s, u in enumerate(seq):
        tt = model.tile_type[u]
        if tt in (TILE_PORTAL, TILE_BARRIER):
            return None
        if idx_s == 0 or u in model.adj_indices[cur_pos]:
            f_cost += mv_bg
        else:
            q_b: deque[tuple[int, int]] = deque([(cur_pos, 0)])
            vis_b = {cur_pos}
            d_otm = -1
            while q_b:
                x, dx = q_b.popleft()
                if u in model.adj_indices[x]:
                    d_otm = dx
                    break
                for nb in model.adj_indices[x]:
                    if ((virt_occ >> nb) & 1) and nb not in vis_b:
                        vis_b.add(nb)
                        q_b.append((nb, dx + 1))
            if d_otm < 0:
                return None
            f_cost += d_otm * occ_bg + mv_bg
        base_ap = model.ap_cost[u]
        if base_ap > 0:
            if swift_rem > 0:
                if not model.swift_allows_zero_raw_ap:
                    max_raw_ap = max(max_raw_ap, cur_ap_used + base_ap)
            else:
                cur_ap_used += base_ap
                max_raw_ap = max(max_raw_ap, cur_ap_used)
        if tt == TILE_MERCHANT:
            cp_need += model.merchant_price
            exp_gain += model.resolve_base_exp[u]
        elif tt == TILE_TRAINING:
            exp_gain += model.resolve_base_exp[u] + (model.resolve_wm_bonus_exp[u] if wm_rem > 0 else 0)
        else:
            ch = model.challenge_food(u, has_bagua=True, has_supply=(supply_rem > 0))
            f_cost += ch
            exp_gain += model.occupy_base_exp[u] + (model.resolve_wm_bonus_exp[u] if wm_rem > 0 else 0)
            if tt == TILE_CAMP:
                f_cost -= model.camp_food_by_day[model.season_days]
                cur_ap_used = max(0, cur_ap_used - 1)
        if swift_rem > 0:
            swift_rem -= 1
        if supply_rem > 0:
            supply_rem -= 1
        if wm_rem > 0:
            wm_rem -= 1
        if tt == TILE_WATCHTOWER:
            wt = model.watchtower_by_idx[u]
            if wt.buff_kind == BUFF_KIND_SWIFT:
                swift_rem += wt.charges
            elif wt.buff_kind == BUFF_KIND_SUPPLY:
                supply_rem += wt.charges
            elif wt.buff_kind == BUFF_KIND_WAR_MERIT:
                wm_rem += wt.charges
        virt_occ |= 1 << u
        cur_pos = u
    return f_cost, max(cur_ap_used, max_raw_ap), exp_gain, cp_need


def _tarjan_articulation_points(model: SeasonModel, occ_mask: int) -> set[int]:
    """Compute exact articulation vertices of the induced subgraph on `occ_mask`."""
    nodes = [u for u in range(model.num_tiles) if (occ_mask >> u) & 1]
    if len(nodes) <= 2:
        return set()
    disc: dict[int, int] = {}
    low: dict[int, int] = {}
    cuts: set[int] = set()
    timer = 0

    for root in nodes:
        if root in disc:
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        # Iterative DFS stack: `(u, parent, iter_index, neighbors)`
        nbs0 = [v for v in model.adj_indices[root] if (occ_mask >> v) & 1]
        if (pt0 := model.portal_partner_idx[root]) >= 0 and ((occ_mask >> pt0) & 1):
            nbs0.append(pt0)
        stack: list[tuple[int, int, int, list[int]]] = [(root, -1, 0, nbs0)]
        while stack:
            u, par, idx_nb, nbs = stack[-1]
            if idx_nb < len(nbs):
                v = nbs[idx_nb]
                stack[-1] = (u, par, idx_nb + 1, nbs)
                if v == par:
                    continue
                if v in disc:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    if u == root:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    v_nbs = [w for w in model.adj_indices[v] if (occ_mask >> w) & 1]
                    if (pt_v := model.portal_partner_idx[v]) >= 0 and ((occ_mask >> pt_v) & 1):
                        v_nbs.append(pt_v)
                    stack.append((v, u, 0, v_nbs))
            else:
                stack.pop()
                if stack:
                    pu = stack[-1][0]
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                    if pu != root and low[u] >= disc[pu]:
                        cuts.add(pu)
        if root_children >= 2:
            cuts.add(root)
    return cuts


def _replay_skipping_tiles_with_inline_grafts(
    model: SeasonModel,
    raw_lines: list[str],
    skip_set: set[int],
    inline_targets: set[int] | None = None,
    donor_mask: int = 0,
    *,
    last_nb_day: dict[int, int] | None = None,
    two_step_grafts: dict[int, tuple[int, int]] | None = None,
) -> FastSim | None:
    """Replay `raw_lines` skipping `skip_set` and inserting inline 0-OTM neighbor grafts."""
    for res_f in ((0, 180, 650) if (inline_targets or two_step_grafts) else (0,)):
        out = _replay_core_with_grafts(
            model, raw_lines, skip_set, inline_targets, donor_mask, last_nb_day, two_step_grafts, reserve_food=res_f
        )
        if out is not None:
            return out
    if inline_targets or two_step_grafts:
        return _replay_core_with_grafts(
            model, raw_lines, skip_set, None, donor_mask, None, None, reserve_food=0
        )
    return None


def _replay_core_with_grafts(
    model: SeasonModel,
    raw_lines: list[str],
    skip_set: set[int],
    inline_targets: set[int] | None,
    donor_mask: int,
    last_nb_day: dict[int, int] | None,
    two_step_grafts: dict[int, tuple[int, int]] | None,
    *,
    reserve_food: int,
) -> FastSim | None:
    sim = FastSim(model)
    t_map, tp_map = model.tile_to_idx, model.data.teleport_map
    graft_todo = set(inline_targets or ())
    two_todo = dict(two_step_grafts or {})
    nb_day_map = last_nb_day or {}
    day_chunks = _split_day_chunks(raw_lines)

    def _try_inline_from_anchor(tid: int, anchor_u: int) -> None:
        if not graft_todo and not two_todo:
            return
        team = sim.teams[tid]
        if (
            not team.unlocked
            or (sim.day < 22 and sim.level < 180)
            or team.has_buff(BUFF_KIND_WAR_MERIT)
            or team.has_buff(BUFF_KIND_SUPPLY)
            or team.ap < 2
            or not ((sim.occupied_mask >> anchor_u) & 1)
        ):
            return
        mv_g = model.bagua_move_unoccupied_food if sim.has_bagua else model.move_unoccupied_food
        c_occ = model.bagua_move_occupied_food if sim.has_bagua else model.move_occupied_food
        # Sort adjacent graft candidates by EXP/food ratio descending!
        adj_cands = []
        for nb in model.adj_indices[anchor_u]:
            if nb in graft_todo and _tile_is_actionable(sim, nb) and _team_can_admit(model, team, nb):
                if sim.day < nb_day_map.get(nb, 1):
                    continue
                tt_g = model.tile_type[nb]
                if tt_g == TILE_MERCHANT and sim.conquest_points < model.merchant_price:
                    continue
                if tt_g == TILE_TRIAL and model.track_trial_buffs and model.trial_buff_id[nb] is not None and team.trial_count >= model.max_trial_buffs_per_team:
                    continue
                ch_g = 0 if tt_g in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
                cost_g = mv_g + ch_g
                if sim.food >= cost_g + c_occ + reserve_food:
                    adj_cands.append((float(model.resolve_base_exp[nb]) / float(max(1, cost_g)), nb))
        adj_cands.sort(reverse=True)
        for _, nb in adj_cands:
            team = sim.teams[tid]
            if team.ap < 2:
                break
            tt_g = model.tile_type[nb]
            ch_g = 0 if tt_g in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
            if sim.food >= mv_g + ch_g + c_occ + reserve_food and sim.step_walk(tid, nb) and sim.resolve_current_tile(tid):
                graft_todo.discard(nb)

        if anchor_u in two_todo and sim.teams[tid].ap >= 3:
            b1, b2 = two_todo[anchor_u]
            if _tile_is_actionable(sim, b1) and _tile_is_actionable(sim, b2) and sim.conquest_points >= model.merchant_price:
                ch1 = 0 if model.tile_type[b1] in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(b1, has_bagua=sim.has_bagua, has_supply=False)
                ch2 = 0 if model.tile_type[b2] in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(b2, has_bagua=sim.has_bagua, has_supply=False)
                need_2 = mv_g * 2 + ch1 + ch2 + 2 * c_occ + reserve_food
                if sim.food >= need_2:
                    p2 = sim.clone()
                    if p2.step_walk(tid, b1) and p2.resolve_current_tile(tid) and p2.step_walk(tid, b2) and p2.resolve_current_tile(tid):
                        sim.step_walk(tid, b1)
                        sim.resolve_current_tile(tid)
                        sim.step_walk(tid, b2)
                        sim.resolve_current_tile(tid)
                        two_todo.pop(anchor_u, None)

    for header_day, actions in day_chunks:
        if header_day is not None and sim.day != header_day:
            return None
        n_act = len(actions)
        i = 0
        prev: dict[str, Any] | None = None
        while i < n_act:
            act = actions[i]
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd in ("MOVE", "SCROLL_TELEPORT") and i + 1 < n_act:
                nxt = actions[i + 1]
                if nxt["kind"] in ("OCCUPY", "TRADE", "TRAIN") and nxt["team_id"] == tid and nxt["target_tile_id"] == target:
                    d_idx = t_map.get(target)
                    if d_idx is not None and d_idx in skip_set:
                        i += 2
                        continue
            if cmd in ("OCCUPY", "TRADE", "TRAIN"):
                d_idx = t_map.get(target)
                if d_idx is not None and d_idx in skip_set:
                    i += 1
                    continue

            if cmd == "END_DAY":
                if sim.day >= model.season_days:
                    for amt in list(sim.weekly_pool):
                        sim.claim_weekly(amt)
                    if sim.daily_patrol_flags > 0:
                        sim.patrol()
                    return _harvest_endgame_frontier(sim, donor_mask=donor_mask)
                if not sim.end_day():
                    return None
                prev = act
                i += 1
                continue

            if cmd == "BUY_LEVEL":
                ok = sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                ok = sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                ok = sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                ok = sim.patrol()
            elif cmd == "MOVE":
                di = t_map.get(target)
                if di is None:
                    ok = False
                elif sim._unlocked_team(tid) is not None and sim.teams[tid].tile_idx == di:
                    ok = True
                else:
                    ok = sim.step_walk(tid, di, family=None)
            elif cmd == "TELEPORT":
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                if tm is None or di is None:
                    ok = False
                else:
                    ent = model.portal_partner_idx[di]
                    if tm.tile_idx != ent and ent >= 0:
                        sim.step_walk(tid, ent, family=None)
                    ok = tm.tile_idx == ent and sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target)
                ok = di is not None and (sim.step_scroll(tid, di) or sim.step_walk(tid, di, family=None))
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map:
                    prev = act
                    i += 1
                    continue
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                if tm is None or di is None:
                    ok = False
                else:
                    if tm.tile_idx != di:
                        if not sim.step_walk(tid, di, family=None):
                            return None
                    if cmd == "TRAIN" and (sim.trained_mask & (1 << di)):
                        sim.current_team_id = tid
                        sim.lines.append(f"TRAIN T{tid} {target}")
                        ok = True
                    else:
                        ok = sim.resolve_current_tile(tid)
                        if ok:
                            _try_inline_from_anchor(tid, di)
            else:
                return None
            if not ok:
                return None
            prev = act
            i += 1
    if not sim.season_over:
        sim = _harvest_endgame_frontier(sim, donor_mask=donor_mask)
    return sim if sim.purchased_exp == model.purchase_exp else None


def surgical_leaf_swap_and_graft(
    model: SeasonModel,
    candidate: RouteCandidate,
    *,
    donor_mask: int = 0,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> RouteCandidate:
    """Prune low-efficiency Tarjan non-cut leaves/spurs and graft higher-yield frontier pockets & `302`s."""
    base_sim = replay_route_lines(model, candidate.lines)
    if not base_sim.season_over:
        base_sim.close_season()
    best = base_sim.to_candidate(tag=candidate.tag)

    # First check pure zero-prune endgame harvest in case `food_left >= 40`!
    if best.food_left >= model.bagua_move_unoccupied_food:
        harv0 = _harvest_endgame_frontier(base_sim, donor_mask=donor_mask)
        if harv0.purchased_exp == model.purchase_exp:
            c0 = harv0.to_candidate(tag="endgame_graft")
            if c0.rank_key > best.rank_key:
                best = c0
                base_sim = harv0

    res_events = extract_route_resolutions(model, best.lines)
    resolve_day_of: dict[int, int] = {idx: dy for dy, _, idx, _ in res_events}

    # Collect high-yield inline 1-step & 2-step frontier targets (`302`s, `303` Tablets, `Lv4..Lv6`, `203` Trials)
    done = base_sim.occupied_mask | base_sim.traded_mask | base_sim.trained_mask
    inline_high: set[int] = set()
    last_nb_day: dict[int, int] = {}
    two_step_grafts: dict[int, tuple[int, int]] = {}
    for u in range(model.num_tiles):
        if ((done >> u) & 1) or model.tile_type[u] in (TILE_PORTAL, TILE_BARRIER):
            continue
        occ_nbs = [nb for nb in model.adj_indices[u] if (base_sim.occupied_mask >> nb) & 1]
        tt = model.tile_type[u]
        if occ_nbs:
            # Include `302` merchants, Bosses, Trainings, Watchtowers, `Lv4+` battles, `Lv2+` Trials, and `303` Tablets (`40/120=0.3333`)!
            is_tablet = model.base_challenge_food[u] == 100 and model.resolve_base_exp[u] >= 40
            if (
                tt in (TILE_MERCHANT, TILE_BOSS, TILE_TRAINING, TILE_WATCHTOWER)
                or model.tile_level[u] >= 4
                or is_tablet
                or (tt == TILE_TRIAL and model.tile_level[u] >= 2)
                or ((donor_mask >> u) & 1)
            ):
                inline_high.add(u)
                last_nb_day[u] = max(resolve_day_of.get(nb, 1) for nb in occ_nbs)
        elif tt == TILE_MERCHANT:
            # Check 2-step `anchor -> bridge -> 302 merchant` (`70+ EXP` for `168f = 0.417 EXP/f`)!
            for b1 in model.adj_indices[u]:
                if ((done >> b1) & 1) or model.tile_type[b1] in (TILE_PORTAL, TILE_BARRIER):
                    continue
                anchors_b1 = [a for a in model.adj_indices[b1] if (base_sim.occupied_mask >> a) & 1]
                if anchors_b1:
                    best_a = max(anchors_b1, key=lambda a: resolve_day_of.get(a, 1))
                    two_step_grafts[best_a] = (b1, u)
                    break

    # Even with zero prunes, if `food_left >= 48` try inline grafting `302` merchants!
    if best.food_left >= 48 and inline_high:
        sim_z = _replay_skipping_tiles_with_inline_grafts(
            model, list(best.lines), set(), inline_high, donor_mask, last_nb_day=last_nb_day, two_step_grafts=two_step_grafts
        )
        if sim_z is not None and (cz := sim_z.to_candidate(tag="inline_zero_prune")).rank_key > best.rank_key:
            best = cz
            base_sim = sim_z

    # Identify TRUE temporal non-cut leaves & 2..4-tile dead-end spurs!
    cuts = _tarjan_articulation_points(model, base_sim.occupied_mask)
    protected: set[int] = {
        model.start_idx,
        *cuts,
        *model.camp_indices,
        *model.watchtower_indices,
        *model.boss_indices,
        *model.training_indices,
        *model.merchant_indices,
        *(ep for pair in model.portal_pairs for ep in pair),
    }
    for u in model.bagua_indices:
        protected.add(u)
    if _konoha_marginal_value(base_sim) > 0.0:
        for u in model.konoha_indices:
            protected.add(u)

    # Forward temporal dependency pass: find `sole_children_of[u]` at exact moment of each capture!
    sole_children_of: dict[int, set[int]] = {}
    t_sim = FastSim(model)
    t_map, tp_map = model.tile_to_idx, model.data.teleport_map
    for _, actions in _split_day_chunks(best.lines):
        prev_t: dict[str, Any] | None = None
        for act in actions:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "END_DAY":
                t_sim.end_day()
            elif cmd == "BUY_LEVEL":
                tm = t_sim._unlocked_team(tid)
                if tm is not None:
                    protected.add(tm.tile_idx)
                t_sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                t_sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                old_u = sum(1 for tm in t_sim.teams if tm.unlocked)
                t_sim.claim_weekly(act["amount"])
                if sum(1 for tm in t_sim.teams if tm.unlocked) > old_u:
                    protected.add(t_sim.teams[t_sim.current_team_id].tile_idx)
            elif cmd == "PATROL":
                t_sim.patrol()
            elif cmd == "MOVE":
                di = t_map.get(target)
                if di is not None:
                    t_sim.step_walk(tid, di, family=act["family"])
            elif cmd == "TELEPORT":
                t_sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target)
                if di is not None:
                    t_sim.step_scroll(tid, di)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and prev_t is not None and prev_t["kind"] == "TELEPORT" and prev_t["team_id"] == tid and prev_t["target_tile_id"] == target and target in tp_map:
                    prev_t = act
                    continue
                di = t_map.get(target)
                if di is not None:
                    occ_nbs_t = [nb for nb in model.adj_indices[di] if (t_sim.occupied_mask >> nb) & 1]
                    if len(occ_nbs_t) == 1:
                        sole_children_of.setdefault(occ_nbs_t[0], set()).add(di)
                    old_u = sum(1 for tm in t_sim.teams if tm.unlocked)
                    t_sim.resolve_current_tile(tid)
                    if sum(1 for tm in t_sim.teams if tm.unlocked) > old_u:
                        protected.add(di)
            prev_t = act

    min_safe_day = 1 if model.purchase_exp >= 19000 else 22
    elig_eff: dict[int, tuple[float, int]] = {}
    for dy, _, idx, kind in res_events:
        if kind != "OCCUPY" or idx in protected or dy < min_safe_day:
            continue
        if model.grants_scroll[idx] or model.tile_type[idx] == TILE_TRIAL:
            continue
        lv = model.tile_level[idx]
        if lv <= 3 and model.resolve_base_exp[idx] <= 45:
            mv_f = model.bagua_move_unoccupied_food if (best.bagua_day is not None and dy >= best.bagua_day) else model.move_unoccupied_food
            ch_f = model.post_bagua_challenge_food[idx] if (best.bagua_day is not None and dy >= best.bagua_day) else model.base_challenge_food[idx]
            eff_i = float(model.resolve_base_exp[idx]) / float(max(1, mv_f + ch_f))
            if eff_i < 0.332:
                elig_eff[idx] = (eff_i, dy)

    # Build atomic prune units: 1-tile temporal leaves (`not sole_children_of.get(idx)`) AND 2..4-tile dead-end spurs!
    prune_units: list[tuple[float, int, tuple[int, ...]]] = []
    for idx, (eff_i, dy) in elig_eff.items():
        if not sole_children_of.get(idx):
            prune_units.append((eff_i, -dy, (idx,)))
            # Walk up sole-parent chain to form 2..4-tile atomic spur if parent is also low-efficiency!
            spur = [idx]
            cur_c = idx
            for _ in range(3):
                parents = [p for p, chs in sole_children_of.items() if cur_c in chs and len(chs) == 1 and p in elig_eff]
                if len(parents) != 1:
                    break
                p_u = parents[0]
                spur.append(p_u)
                avg_eff = sum(elig_eff[x][0] for x in spur) / float(len(spur))
                prune_units.append((avg_eff, -dy, tuple(spur)))
                cur_c = p_u

    prune_units.sort()
    if not prune_units:
        return best

    valid_units: list[tuple[int, ...]] = []
    cur_lines = list(best.lines)
    for _, _, unit in prune_units[:48]:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        sim_single = _replay_skipping_tiles_with_inline_grafts(
            model, cur_lines, set(unit), inline_high, donor_mask, last_nb_day=last_nb_day, two_step_grafts=two_step_grafts
        )
        if sim_single is not None:
            if len(unit) == 1:
                valid_units.append(unit)
            cand_s = sim_single.to_candidate(tag="leaf_swap")
            if cand_s.rank_key > best.rank_key:
                best = cand_s
                return surgical_leaf_swap_and_graft(model, best, donor_mask=donor_mask, rng=rng, deadline=deadline)

    flat_leaves = [u[0] for u in valid_units]
    for batch_k in (2, 3, 4, 6, 8, 10, 12):
        if len(flat_leaves) < batch_k or (deadline is not None and time.perf_counter() >= deadline):
            break
        subset = set(flat_leaves[:batch_k])
        sim_b = _replay_skipping_tiles_with_inline_grafts(
            model, cur_lines, subset, inline_high, donor_mask, last_nb_day=last_nb_day, two_step_grafts=two_step_grafts
        )
        if sim_b is not None:
            cand_b = sim_b.to_candidate(tag=f"batch_swap_{batch_k}")
            if cand_b.rank_key > best.rank_key:
                best = cand_b
                cur_lines = list(best.lines)

    if rng is not None and len(flat_leaves) >= 4:
        for _ in range(6):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            k_r = rng.choice((2, 3, 4, min(6, len(flat_leaves))))
            sub_r = set(rng.sample(flat_leaves[: min(len(flat_leaves), 22)], k_r))
            sim_r = _replay_skipping_tiles_with_inline_grafts(
                model, cur_lines, sub_r, inline_high, donor_mask, last_nb_day=last_nb_day, two_step_grafts=two_step_grafts
            )
            if sim_r is not None:
                cand_r = sim_r.to_candidate(tag="rand_leaf_swap")
                if cand_r.rank_key > best.rank_key:
                    best = cand_r
                    cur_lines = list(best.lines)

    # Mandatory Fix 3: Exact Multi-Corridor CP-SAT Periphery Swapper (1..8-step corridors + exact spur OTM)!
    if _cp_model is not None and model.num_tiles >= 60 and (deadline is None or time.perf_counter() + 0.15 < deadline):
        cp_cand = exact_cpsat_periphery_swap(model, best, deadline=deadline)
        if cp_cand.rank_key > best.rank_key:
            best = cp_cand
    return best


def exact_cpsat_periphery_swap(
    model: SeasonModel,
    candidate: RouteCandidate,
    *,
    deadline: float | None = None,
) -> RouteCandidate:
    """Exact CP-SAT multi-corridor periphery swapper with causal prefix-food & free/pruned-AP coupling."""
    if _cp_model is None:
        return candidate
    base_sim = replay_route_lines(model, candidate.lines)
    if not base_sim.season_over:
        base_sim.close_season()
    best = base_sim.to_candidate(tag=candidate.tag)
    cuts = _tarjan_articulation_points(model, base_sim.occupied_mask)
    protected: set[int] = {
        model.start_idx,
        *cuts,
        *model.camp_indices,
        *model.watchtower_indices,
        *model.boss_indices,
        *model.training_indices,
        *model.merchant_indices,
        *(ep for pair in model.portal_pairs for ep in pair),
        *model.bagua_indices,
    }
    if _konoha_marginal_value(base_sim) > 0.0:
        protected.update(model.konoha_indices)

    flat_acts: list[dict[str, Any]] = []
    for _, actions in _split_day_chunks(best.lines):
        for act in actions:
            flat_acts.append(dict(act))
    n_acts = len(flat_acts)
    if n_acts < 4:
        return best

    sim = FastSim(model)
    t_map, tp_map = model.tile_to_idx, model.data.teleport_map
    food_after = [0] * n_acts
    day_at = [1] * n_acts
    ap_after = [[0] * model.max_teams for _ in range(n_acts)]
    rollover_overflow = [[0] * model.max_teams for _ in range(n_acts)]
    no_buff_at = [[False] * model.max_teams for _ in range(n_acts)]
    pos_after = [[-1] * model.max_teams for _ in range(n_acts)]
    occ_after = [0] * n_acts
    cp_after = [0] * n_acts
    bagua_after = [False] * n_acts
    sole_children_of: dict[int, set[int]] = {}
    entry_occ_nbs_of: dict[int, list[int]] = {}
    resolve_step_of: dict[int, tuple[int, int, int, int, int, int, int]] = {}

    prev: dict[str, Any] | None = None
    last_mv_info: dict[int, tuple[int, int]] = {}
    top_df = model.daily_food_by_level[-1] if model.daily_food_by_level else 0
    safe_roll_day = 1

    for k, act in enumerate(flat_acts):
        cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
        day_at[k] = sim.day
        if cmd == "END_DAY":
            if sim.day < model.season_days:
                if model.purchase_exp < 19000 and top_df > 0 and model.daily_food_for_level(sim.level) < top_df:
                    safe_roll_day = sim.day + 2
                for t in sim.teams:
                    if t.unlocked:
                        rollover_overflow[k][t.team_id] = max(0, t.ap + model.daily_action_recovery - model.max_action_storage)
            sim.end_day()
            last_mv_info.clear()
        elif cmd == "BUY_LEVEL":
            tm = sim._unlocked_team(tid)
            if tm is not None:
                protected.add(tm.tile_idx)
            sim.buy_level(tid, act["amount"])
        elif cmd == "SELECT_TEAM":
            sim.select_team(tid)
        elif cmd == "CLAIM_WEEKLY":
            old_u = sum(1 for t in sim.teams if t.unlocked)
            sim.claim_weekly(act["amount"])
            if sum(1 for t in sim.teams if t.unlocked) > old_u:
                protected.add(sim.teams[sim.current_team_id].tile_idx)
        elif cmd == "PATROL":
            sim.patrol()
        elif cmd == "MOVE":
            fb = sim.food
            di = t_map[target]
            if model.tile_type[di] == TILE_PORTAL:
                for nb_p in model.adj_indices[di]:
                    if (sim.occupied_mask >> nb_p) & 1:
                        protected.add(nb_p)
            sim.step_walk(tid, di, family=act["family"])
            last_mv_info[tid] = (k, fb - sim.food)
        elif cmd == "TELEPORT":
            sim.step_portal(tid)
            last_mv_info.pop(tid, None)
        elif cmd == "SCROLL_TELEPORT":
            di = t_map[target]
            sim.step_scroll(tid, di)
            last_mv_info[tid] = (k, 0)
            protected.add(di)
        elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
            if not (cmd == "OCCUPY" and prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map):
                di = t_map[target]
                occ_nbs = [nb for nb in model.adj_indices[di] if (sim.occupied_mask >> nb) & 1]
                entry_occ_nbs_of[di] = occ_nbs
                if len(occ_nbs) == 1:
                    sole_children_of.setdefault(occ_nbs[0], set()).add(di)
                fb, eb = sim.food, sim.pure_exp
                tm = sim.teams[tid]
                ap_b = tm.ap
                old_u = sum(1 for t in sim.teams if t.unlocked)
                had_b = tm.has_buff(BUFF_KIND_WAR_MERIT) or tm.has_buff(BUFF_KIND_SUPPLY) or tm.has_buff(BUFF_KIND_SWIFT)
                sim.resolve_current_tile(tid)
                if sum(1 for t in sim.teams if t.unlocked) > old_u or had_b:
                    protected.add(di)
                mv_k, mv_f = last_mv_info.pop(tid, (-1, 0))
                if cmd == "OCCUPY":
                    resolve_step_of[di] = (mv_k, k, tid, sim.day, mv_f + (fb - sim.food), sim.pure_exp - eb, max(0, ap_b - tm.ap))
        prev = act
        food_after[k] = sim.food
        occ_after[k] = sim.occupied_mask
        cp_after[k] = sim.conquest_points
        bagua_after[k] = sim.has_bagua
        for t in sim.teams:
            if t.unlocked:
                ap_after[k][t.team_id] = t.ap
                pos_after[k][t.team_id] = t.tile_idx
                no_buff_at[k][t.team_id] = not (
                    t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY) or t.has_buff(BUFF_KIND_SWIFT)
                )

    has_walk_after = [[False] * model.max_teams for _ in range(n_acts)]
    next_move_step = [[-1] * model.max_teams for _ in range(n_acts)]
    free_ap = [[0] * model.max_teams for _ in range(n_acts)]
    for tid in range(model.max_teams):
        nxt_w, nxt_mk = False, -1
        cur_f = ap_after[n_acts - 1][tid]
        for k in range(n_acts - 1, -1, -1):
            has_walk_after[k][tid] = nxt_w
            next_move_step[k][tid] = nxt_mk
            if flat_acts[k]["team_id"] == tid:
                if flat_acts[k]["kind"] in ("MOVE", "TELEPORT"):
                    nxt_w, nxt_mk = True, k
                elif flat_acts[k]["kind"] == "SCROLL_TELEPORT":
                    nxt_w, nxt_mk = False, k
            cur_f = min(ap_after[k][tid], cur_f + rollover_overflow[k + 1][tid]) if k + 1 < n_acts else ap_after[k][tid]
            free_ap[k][tid] = cur_f

    min_safe_d = 1 if model.purchase_exp >= 19000 else max(20, safe_roll_day)
    elig = {
        u: info
        for u, info in resolve_step_of.items()
        if u not in protected and info[3] >= min_safe_d and not model.grants_scroll[u] and model.tile_type[u] != TILE_TRIAL
        and model.tile_level[u] <= 3 and info[5] <= 45 and info[4] >= 112
    }

    def _spur_net_food(spur_tiles: tuple[int, ...]) -> int | None:
        tids_in = {elig[x][2] for x in spur_tiles}
        if len(tids_in) != 1:
            return None
        tid_s = next(iter(tids_in))
        first_u = min(spur_tiles, key=lambda x: elig[x][1])
        last_u = max(spur_tiles, key=lambda x: elig[x][1])
        mv_first, res_last = elig[first_u][0], elig[last_u][1]
        if mv_first <= 0:
            return None
        p_before = pos_after[mv_first - 1][tid_s]
        if p_before < 0 or p_before in set(spur_tiles):
            return None
        gross_f = sum(elig[x][4] for x in spur_tiles)
        nxt_k = next_move_step[res_last][tid_s]
        if nxt_k < 0 or flat_acts[nxt_k]["kind"] == "SCROLL_TELEPORT":
            return gross_f
        if flat_acts[nxt_k]["kind"] == "TELEPORT":
            return None
        dest_nxt = t_map[flat_acts[nxt_k]["target_tile_id"]]
        occ_without = occ_after[nxt_k - 1]
        for x in spur_tiles:
            occ_without &= ~(1 << x)
        c_occ = model.bagua_move_occupied_food if bagua_after[nxt_k - 1] else model.move_occupied_food
        if dest_nxt in model.adj_indices[p_before] and not ((occ_without >> dest_nxt) & 1):
            new_otm_steps = 0
        else:
            q_n: deque[tuple[int, int]] = deque([(p_before, 0)])
            vis_n = {p_before}
            new_otm_steps = -1
            while q_n:
                cx, d_cx = q_n.popleft()
                if dest_nxt in model.adj_indices[cx] and cx != dest_nxt:
                    new_otm_steps = max(1, d_cx)
                    break
                for nb_c in model.adj_indices[cx]:
                    if ((occ_without >> nb_c) & 1) and nb_c not in vis_n:
                        vis_n.add(nb_c)
                        q_n.append((nb_c, d_cx + 1))
            if new_otm_steps < 0:
                return None
        orig_mv_f = food_after[nxt_k - 1] - food_after[nxt_k]
        c_unocc = model.bagua_move_unoccupied_food if bagua_after[nxt_k - 1] else model.move_unoccupied_food
        orig_otm_f = max(0, orig_mv_f - (0 if ((occ_after[nxt_k - 1] >> dest_nxt) & 1) else c_unocc))
        return gross_f - (new_otm_steps * c_occ - orig_otm_f)

    prune_units: list[tuple[tuple[int, ...], int, int, int, int, int, int]] = []
    for u, (_, res_k, tid_u, _, _, e_l, ap_s) in elig.items():
        if not sole_children_of.get(u):
            nf1 = _spur_net_food((u,))
            if nf1 is not None and nf1 >= 80:
                prune_units.append(((u,), res_k, res_k, tid_u, ap_s, nf1, e_l))
            spur = [u]
            cur = u
            for _ in range(12):
                pars = [p for p, chs in sole_children_of.items() if cur in chs and len(chs) == 1 and p in elig]
                if len(pars) != 1 or pars[0] in spur:
                    break
                spur.append(pars[0])
                nf_s = _spur_net_food(tuple(spur))
                if nf_s is not None and nf_s >= 80 * len(spur):
                    prune_units.append(
                        (
                            tuple(spur),
                            max(elig[x][1] for x in spur),
                            min(elig[x][1] for x in spur),
                            tid_u,
                            sum(elig[x][6] for x in spur),
                            nf_s,
                            sum(elig[x][5] for x in spur),
                        )
                    )
                cur = pars[0]

    if not prune_units:
        return best

    corridors = _find_shortest_unowned_corridors(model, base_sim, max_len=8)
    k_final_eod = next((k for k in range(n_acts - 1, -1, -1) if flat_acts[k]["kind"] == "END_DAY"), n_acts - 1)
    k_pre_eod = max(0, k_final_eod - 1)
    end_bfs_by_tid = {
        tid: base_sim.owned_bfs(pos_after[k_pre_eod][tid])
        for tid in range(model.max_teams)
        if pos_after[k_pre_eod][tid] >= 0 and no_buff_at[k_pre_eod][tid]
    }
    visits_at_anc: dict[int, list[tuple[int, int]]] = {}
    for k in range(n_acts):
        if day_at[k] < min_safe_d or not bagua_after[k] or flat_acts[k]["kind"] in ("MOVE", "SCROLL_TELEPORT", "TELEPORT"):
            continue
        for tid in range(model.max_teams):
            anc = pos_after[k][tid]
            if anc >= 0 and no_buff_at[k][tid] and ((occ_after[k] >> anc) & 1):
                visits_at_anc.setdefault(anc, []).append((k, tid))

    occ_bg = model.bagua_move_occupied_food
    graft_opts: list[tuple[int, int, tuple[int, ...], int, int, int]] = []
    for seq in corridors:
        intr = _corridor_intrinsic_cost_and_exp(model, base_sim, seq)
        if intr is None or intr[2] <= 0:
            continue
        f_intr, req_ap, exp_g, cp_need = intr
        occ_nbs = [nb for nb in model.adj_indices[seq[0]] if (base_sim.occupied_mask >> nb) & 1]
        if not occ_nbs:
            continue
        best_end: tuple[int, int] | None = None
        for tid, bfs_d in end_bfs_by_tid.items():
            if cp_after[k_pre_eod] < cp_need or free_ap[k_pre_eod][tid] + 6 < req_ap:
                continue
            d_min = min((bfs_d[nb] for nb in occ_nbs if nb in bfs_d), default=9999)
            if d_min <= 26 and (best_end is None or d_min < best_end[0]):
                best_end = (d_min, tid)
        if best_end is not None:
            graft_opts.append((k_final_eod, best_end[1], seq, req_ap, f_intr + best_end[0] * occ_bg, exp_g))
        raw_z = [
            (
                k,
                tid,
                0
                if (
                    not has_walk_after[k][tid]
                    or (
                        next_move_step[k][tid] >= 0
                        and flat_acts[next_move_step[k][tid]]["kind"] == "MOVE"
                        and t_map[flat_acts[next_move_step[k][tid]]["target_tile_id"]] in model.adj_indices[seq[-1]]
                    )
                )
                else (len(seq) * occ_bg),
            )
            for nb in occ_nbs
            for k, tid in visits_at_anc.get(nb, ())
            if cp_after[k] >= cp_need and free_ap[k][tid] + 2 >= req_ap
        ]
        if raw_z:
            k_b, tid_b, ret_b = min(raw_z, key=lambda x: (x[2], -(1 if free_ap[x[0]][x[1]] >= req_ap else 0), -x[0]))
            if best_end is None or (f_intr + ret_b < f_intr + best_end[0] * occ_bg) or k_b != k_final_eod:
                graft_opts.append((k_b, tid_b, seq, req_ap, f_intr + ret_b, exp_g))

    if not graft_opts:
        return best

    chk_ks = sorted({*(g[0] for g in graft_opts), *(k for k, a in enumerate(flat_acts) if a["kind"] == "END_DAY"), n_acts - 1})
    seg_min_food = [
        (k_c, min(food_after[p] for p in range(k_c, chk_ks[idx_c + 1] if idx_c + 1 < len(chk_ks) else n_acts)))
        for idx_c, k_c in enumerate(chk_ks)
    ]
    pref_ovf = [[0] * (n_acts + 1) for _ in range(model.max_teams)]
    for tid in range(model.max_teams):
        acc = 0
        for k in range(n_acts):
            acc += rollover_overflow[k][tid]
            pref_ovf[tid][k + 1] = acc

    mdl = _cp_model.CpModel()
    yv = [mdl.new_bool_var(f"y{i}") for i in range(len(prune_units))]
    zv = [mdl.new_bool_var(f"z{j}") for j in range(len(graft_opts))]
    by_tp: dict[int, list[int]] = {}
    for i, (pt, *_) in enumerate(prune_units):
        for t in pt:
            by_tp.setdefault(t, []).append(i)
    for idxs in by_tp.values():
        if len(idxs) > 1:
            mdl.add(sum(yv[i] for i in idxs) <= 1)
    for v_child, nbs_entry in entry_occ_nbs_of.items():
        if nbs_entry and all(nb in by_tp for nb in nbs_entry):
            mdl.add(sum(1 - sum(yv[i] for i in by_tp[nb]) for nb in nbs_entry) >= 1 - sum(yv[i] for i in by_tp.get(v_child, ())))
    by_tg: dict[int, list[int]] = {}
    by_ktid: dict[tuple[int, int], list[int]] = {}
    for j, (gk, gtid, gt, _, _, _) in enumerate(graft_opts):
        by_ktid.setdefault((gk, gtid), []).append(j)
        for t in gt:
            by_tg.setdefault(t, []).append(j)
        for nb in model.adj_indices[gt[0]]:
            for i in by_tp.get(nb, ()):
                mdl.add(yv[i] + zv[j] <= 1)
    for idxs in (*by_tg.values(), *by_ktid.values()):
        if len(idxs) > 1:
            mdl.add(sum(zv[j] for j in idxs) <= 1)

    for tid in range(model.max_teams):
        t_grafts = [(j, graft_opts[j][0], graft_opts[j][3]) for j in range(len(graft_opts)) if graft_opts[j][1] == tid]
        seen_k0: set[int] = set()
        for _, k0, _ in t_grafts:
            if k0 in seen_k0:
                continue
            seen_k0.add(k0)
            k0_ref = k_pre_eod if k0 == k_final_eod else k0
            terms_ap = []
            for j2, k2, ap2 in sorted(t_grafts, key=lambda x: x[1]):
                if k2 < k0:
                    continue
                k2_ref = k_pre_eod if k2 == k_final_eod else k2
                if pref_ovf[tid][k2_ref + 1] - pref_ovf[tid][k0_ref + 1] >= free_ap[k0_ref][tid] + 6:
                    break
                terms_ap.append(ap2 * zv[j2])
            ap_credits = [
                ap_s * yv[i]
                for i, (_, pk_max, pk_min, tid_p, ap_s, _, _) in enumerate(prune_units)
                if tid_p == tid and ap_s > 0 and pk_max <= k0_ref and (pref_ovf[tid][k0_ref + 1] - pref_ovf[tid][pk_min + 1] == 0)
            ]
            if terms_ap:
                mdl.add(sum(terms_ap) <= free_ap[k0_ref][tid] + sum(ap_credits))

    mdl.add(
        sum(model.merchant_price * sum(1 for u in gt if model.tile_type[u] == TILE_MERCHANT) * zv[j] for j, (_, _, gt, _, _, _) in enumerate(graft_opts))
        <= base_sim.conquest_points
    )
    for k_c, m_f in seg_min_food:
        g_terms = [cg * zv[j] for j, (gk, _, _, _, cg, _) in enumerate(graft_opts) if gk <= k_c]
        if g_terms:
            s_terms = [fs * yv[i] for i, (_, pk_max, _, _, _, fs, _) in enumerate(prune_units) if pk_max <= k_c]
            mdl.add(m_f + sum(s_terms) - sum(g_terms) >= 0)

    exp_gain = sum(eg * zv[j] for j, (*_, eg) in enumerate(graft_opts)) - sum(el * yv[i] for i, (*_, el) in enumerate(prune_units))
    food_end = base_sim.food + sum(fs * yv[i] for i, (*_, fs, _) in enumerate(prune_units)) - sum(cg * zv[j] for j, (*_, cg, _) in enumerate(graft_opts))
    mdl.maximize(exp_gain * 1000 + food_end)
    solver = _cp_model.CpSolver()
    rem_cp = 0.6 if deadline is None else max(0.08, min(0.6, deadline - time.perf_counter()))
    solver.parameters.max_time_in_seconds = rem_cp
    if solver.solve(mdl) not in (_cp_model.OPTIMAL, _cp_model.FEASIBLE):
        return best

    pred = sum(eg for j, (*_, eg) in enumerate(graft_opts) if solver.value(zv[j])) - sum(
        el for i, (*_, el) in enumerate(prune_units) if solver.value(yv[i])
    )
    if pred <= 0:
        return best

    skip_set = {t for i, (pt, *_) in enumerate(prune_units) if solver.value(yv[i]) for t in pt}
    inserts_at_k: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for j, (gk, tid, gt, _, _, _) in enumerate(graft_opts):
        if solver.value(zv[j]):
            inserts_at_k.setdefault(gk, []).append((tid, gt))

    r_sim = FastSim(model)
    ok_all = True
    prev_r = None
    k = 0
    while k < n_acts:
        act = flat_acts[k]
        cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
        skip_this = False
        if cmd in ("MOVE", "SCROLL_TELEPORT") and k + 1 < n_acts:
            nxt = flat_acts[k + 1]
            if nxt["kind"] in ("OCCUPY", "TRADE", "TRAIN") and nxt["team_id"] == tid and nxt["target_tile_id"] == target:
                di = t_map.get(target)
                if di is not None and di in skip_set:
                    skip_this = True
        elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
            di = t_map.get(target)
            if di is not None and di in skip_set:
                skip_this = True

        if not skip_this:
            if cmd == "END_DAY":
                if r_sim.day >= model.season_days:
                    for g_tid, g_seq in inserts_at_k.get(k, ()):
                        for gu in g_seq:
                            if _tile_is_actionable(r_sim, gu) and r_sim.step_walk(g_tid, gu, family=None):
                                r_sim.resolve_current_tile(g_tid)
                    r_sim = _harvest_endgame_frontier(r_sim)
                    if not r_sim.season_over:
                        r_sim.end_day()
                    break
                ok_a = r_sim.end_day()
            elif cmd == "BUY_LEVEL":
                ok_a = r_sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                ok_a = r_sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                ok_a = r_sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                ok_a = r_sim.patrol()
            elif cmd == "MOVE":
                di = t_map[target]
                ok_a = r_sim.teams[tid].tile_idx == di or r_sim.step_walk(tid, di, family=None)
            elif cmd == "TELEPORT":
                di = t_map[target]
                ent = model.portal_partner_idx[di]
                if r_sim.teams[tid].tile_idx != ent and ent >= 0:
                    r_sim.step_walk(tid, ent, family=None)
                ok_a = r_sim.teams[tid].tile_idx == ent and r_sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map[target]
                ok_a = r_sim.step_scroll(tid, di) or r_sim.step_walk(tid, di, family=None)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and prev_r is not None and prev_r["kind"] == "TELEPORT" and prev_r["team_id"] == tid and prev_r["target_tile_id"] == target and target in tp_map:
                    ok_a = True
                else:
                    di = t_map[target]
                    if r_sim.teams[tid].tile_idx != di and not r_sim.step_walk(tid, di, family=None):
                        ok_all = False
                        break
                    ok_a = r_sim.resolve_current_tile(tid)
            else:
                ok_a = False
            if not ok_a:
                ok_all = False
                break
            prev_r = act

        if k in inserts_at_k and not r_sim.season_over:
            for g_tid, g_seq in inserts_at_k[k]:
                for gu in g_seq:
                    if _tile_is_actionable(r_sim, gu):
                        if not (r_sim.step_walk(g_tid, gu, family=None) and r_sim.resolve_current_tile(g_tid)):
                            ok_all = False
                            break
                if not ok_all:
                    break
            if not ok_all:
                break
        k += 1

    if ok_all and r_sim.season_over and r_sim.purchased_exp == model.purchase_exp:
        c_out = r_sim.to_candidate(tag="cpsat_periph_swap")
        if c_out.rank_key > best.rank_key:
            return exact_cpsat_periphery_swap(model, c_out, deadline=deadline)
    return best


def pre_create_food_slack(
    model: SeasonModel,
    candidate: RouteCandidate,
    *,
    target_slack_food: int = 520,
    rng: random.Random | None = None,
) -> RouteCandidate:
    """Prune `2..7` lowest-density non-cut temporal leaves without harvesting endgame so LNS windows have food slack."""
    base_sim = replay_route_lines(model, candidate.lines)
    if base_sim.food >= target_slack_food:
        return candidate
    cuts = _tarjan_articulation_points(model, base_sim.occupied_mask)
    protected: set[int] = {
        model.start_idx,
        *cuts,
        *model.camp_indices,
        *model.watchtower_indices,
        *model.boss_indices,
        *model.training_indices,
        *model.merchant_indices,
        *(ep for pair in model.portal_pairs for ep in pair),
        *model.bagua_indices,
    }
    sole_children_of: dict[int, set[int]] = {}
    t_sim = FastSim(model)
    t_map, tp_map = model.tile_to_idx, model.data.teleport_map
    top_df = model.daily_food_by_level[-1] if model.daily_food_by_level else 0
    safe_d = 1
    res_day: dict[int, int] = {}
    for _, actions in _split_day_chunks(candidate.lines):
        pv = None
        for act in actions:
            ck, tk, tg = act["kind"], act["team_id"], act["target_tile_id"]
            if ck == "END_DAY":
                if model.purchase_exp < 19000 and top_df > 0 and model.daily_food_for_level(t_sim.level) < top_df:
                    safe_d = t_sim.day + 2
                t_sim.end_day()
            elif ck == "BUY_LEVEL":
                tm = t_sim._unlocked_team(tk)
                if tm:
                    protected.add(tm.tile_idx)
                t_sim.buy_level(tk, act["amount"])
            elif ck == "SELECT_TEAM":
                t_sim.select_team(tk)
            elif ck == "CLAIM_WEEKLY":
                old_u = sum(1 for x in t_sim.teams if x.unlocked)
                t_sim.claim_weekly(act["amount"])
                if sum(1 for x in t_sim.teams if x.unlocked) > old_u:
                    protected.add(t_sim.teams[t_sim.current_team_id].tile_idx)
            elif ck == "PATROL":
                t_sim.patrol()
            elif ck == "MOVE":
                di = t_map.get(tg)
                if di is not None:
                    if model.tile_type[di] == TILE_PORTAL:
                        for nb_p in model.adj_indices[di]:
                            if (t_sim.occupied_mask >> nb_p) & 1:
                                protected.add(nb_p)
                    t_sim.step_walk(tk, di, family=act["family"])
            elif ck == "TELEPORT":
                t_sim.step_portal(tk)
            elif ck == "SCROLL_TELEPORT":
                di = t_map.get(tg)
                if di is not None:
                    t_sim.step_scroll(tk, di)
                    protected.add(di)
            elif ck in ("OCCUPY", "TRADE", "TRAIN"):
                if not (ck == "OCCUPY" and pv and pv["kind"] == "TELEPORT" and tg in tp_map):
                    di = t_map.get(tg)
                    if di is not None:
                        occ_nbs = [nb for nb in model.adj_indices[di] if (t_sim.occupied_mask >> nb) & 1]
                        if len(occ_nbs) == 1:
                            sole_children_of.setdefault(occ_nbs[0], set()).add(di)
                        tm = t_sim.teams[tk]
                        had_b = tm.has_buff(BUFF_KIND_WAR_MERIT) or tm.has_buff(BUFF_KIND_SUPPLY) or tm.has_buff(BUFF_KIND_SWIFT)
                        old_u = sum(1 for x in t_sim.teams if x.unlocked)
                        t_sim.resolve_current_tile(tk)
                        if had_b or sum(1 for x in t_sim.teams if x.unlocked) > old_u:
                            protected.add(di)
                        elif ck == "OCCUPY":
                            res_day[di] = t_sim.day
            pv = act

    min_d = 1 if model.purchase_exp >= 19000 else max(22, safe_d)
    leaves = [
        (float(model.resolve_base_exp[u]) / float(max(1, 40 + model.post_bagua_challenge_food[u])), -dy, u)
        for u, dy in res_day.items()
        if u not in protected and dy >= min_d and not sole_children_of.get(u) and not model.grants_scroll[u] and model.tile_type[u] != TILE_TRIAL and model.tile_level[u] <= 3
    ]
    leaves.sort()
    if not leaves:
        return candidate
    if rng is not None and len(leaves) > 6:
        pool = leaves[: min(len(leaves), 18)]
        rng.shuffle(pool)
        leaves = pool
    need_k = max(2, min(len(leaves), (target_slack_food - base_sim.food + 125) // 128))
    chosen_skip: set[int] = set()
    for _, _, u_leaf in leaves:
        if len(chosen_skip) >= need_k:
            break
        # Do not pick two mutually adjacent leaves simultaneously
        if any(nb in chosen_skip for nb in model.adj_indices[u_leaf]):
            continue
        chosen_skip.add(u_leaf)

    # Replay without `_harvest_endgame_frontier` so `sim.food` remains free slack!
    out_sim = FastSim(model)
    for _, actions in _split_day_chunks(candidate.lines):
        pv = None
        i = 0
        while i < len(actions):
            act = actions[i]
            ck, tk, tg = act["kind"], act["team_id"], act["target_tile_id"]
            if ck in ("MOVE", "SCROLL_TELEPORT") and i + 1 < len(actions):
                nxt = actions[i + 1]
                if nxt["kind"] == "OCCUPY" and nxt["team_id"] == tk and nxt["target_tile_id"] == tg and t_map.get(tg) in chosen_skip:
                    i += 2
                    continue
            if ck == "END_DAY":
                if not out_sim.end_day():
                    return candidate
            elif ck == "BUY_LEVEL":
                if not out_sim.buy_level(tk, act["amount"]):
                    return candidate
            elif ck == "SELECT_TEAM":
                out_sim.select_team(tk)
            elif ck == "CLAIM_WEEKLY":
                out_sim.claim_weekly(act["amount"])
            elif ck == "PATROL":
                out_sim.patrol()
            elif ck == "MOVE":
                di = t_map.get(tg)
                if di is None or (out_sim.teams[tk].tile_idx != di and not out_sim.step_walk(tk, di, family=None)):
                    return candidate
            elif ck == "TELEPORT":
                di = t_map.get(tg)
                ent = -1 if di is None else model.portal_partner_idx[di]
                if ent >= 0 and out_sim.teams[tk].tile_idx != ent:
                    out_sim.step_walk(tk, ent, family=None)
                if ent < 0 or out_sim.teams[tk].tile_idx != ent or not out_sim.step_portal(tk):
                    return candidate
            elif ck == "SCROLL_TELEPORT":
                di = t_map.get(tg)
                if di is None or not (out_sim.step_scroll(tk, di) or out_sim.step_walk(tk, di, family=None)):
                    return candidate
            elif ck in ("OCCUPY", "TRADE", "TRAIN"):
                if not (ck == "OCCUPY" and pv and pv["kind"] == "TELEPORT" and tg in tp_map):
                    di = t_map.get(tg)
                    if di is not None and di not in chosen_skip:
                        if out_sim.teams[tk].tile_idx != di and not out_sim.step_walk(tk, di, family=None):
                            return candidate
                        if not out_sim.resolve_current_tile(tk):
                            return candidate
            pv = act
            i += 1
    if out_sim.season_over and out_sim.purchased_exp == model.purchase_exp and out_sim.food > base_sim.food + 80:
        return out_sim.to_candidate(tag="food_slack")
    return candidate


def optimize_route_otm_and_scrolls(
    model: SeasonModel,
    candidate: RouteCandidate,
    *,
    deadline: float | None = None,
) -> RouteCandidate:
    """Eliminate massive OTM hops via portal-pair substitution and scroll reallocation."""
    base_sim = replay_route_lines(model, candidate.lines)
    if not base_sim.season_over:
        base_sim.close_season()
    best = base_sim.to_candidate(tag=candidate.tag)

    # Flatten `(day, act_dict)` stream and measure exact OTM spent on every MOVE action!
    flat_acts: list[dict[str, Any]] = []
    otm_hotspots: list[tuple[int, int]] = []  # `(otm_food, flat_idx)`
    scroll_uses: list[tuple[int, int]] = []   # `(saved_otm_est, flat_idx)`
    probe = FastSim(model)
    t_map = model.tile_to_idx

    for header_day, actions in _split_day_chunks(best.lines):
        for act in actions:
            f_idx = len(flat_acts)
            flat_acts.append(dict(act))
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "END_DAY":
                probe.end_day()
            elif cmd == "BUY_LEVEL":
                probe.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                probe.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                probe.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                probe.patrol()
            elif cmd == "MOVE":
                before_otm = probe.total_otm
                di = t_map.get(target)
                if di is not None:
                    probe.step_walk(tid, di, family=act["family"])
                spent = probe.total_otm - before_otm
                if spent >= 60:
                    otm_hotspots.append((spent, f_idx))
            elif cmd == "TELEPORT":
                probe.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target)
                if di is not None:
                    tm = probe._unlocked_team(tid)
                    est_s = 0
                    if tm is not None:
                        walks_now = probe.reachable_walk_moves(tid)
                        est_s = walks_now[di][0] if di in walks_now else 120
                    scroll_uses.append((est_s, f_idx))
                    probe.step_scroll(tid, di)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                di = t_map.get(target)
                if di is not None and not (cmd == "OCCUPY" and model.tile_type[di] == TILE_PORTAL):
                    probe.resolve_current_tile(tid)

    if not otm_hotspots:
        return best
    otm_hotspots.sort(reverse=True)
    scroll_uses.sort()

    def _replay_flat(mut_acts: list[dict[str, Any]], tag: str) -> RouteCandidate | None:
        sim = FastSim(model)
        prev: dict[str, Any] | None = None
        tp_map = model.data.teleport_map
        for act in mut_acts:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "END_DAY":
                if sim.day >= model.season_days:
                    for amt in list(sim.weekly_pool):
                        sim.claim_weekly(amt)
                    if sim.daily_patrol_flags > 0:
                        sim.patrol()
                    sim = _harvest_endgame_frontier(sim)
                    return sim.to_candidate(tag=tag) if sim.purchased_exp == model.purchase_exp else None
                if not sim.end_day():
                    return None
                prev = act
                continue
            if cmd == "BUY_LEVEL":
                ok = sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                ok = sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                ok = sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                ok = sim.patrol()
            elif cmd == "MOVE":
                di = t_map.get(target)
                ok = di is not None and (sim.teams[tid].tile_idx == di or sim.step_walk(tid, di, family=None))
            elif cmd == "TELEPORT":
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                ok = tm is not None and di is not None and model.portal_partner_idx[tm.tile_idx] == di and sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target)
                ok = di is not None and sim.step_scroll(tid, di)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map:
                    prev = act
                    continue
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                ok = tm is not None and di is not None and tm.tile_idx == di and sim.resolve_current_tile(tid)
            else:
                return None
            if not ok:
                return None
            prev = act
        if not sim.season_over:
            sim = _harvest_endgame_frontier(sim)
        return sim.to_candidate(tag=tag) if sim.purchased_exp == model.purchase_exp else None

    # 1. Portal-entry substitution before big OTM hops (`MOVE/SCROLL_TELEPORT p_in -> TELEPORT p_out -> MOVE target`)
    for spent, h_idx in otm_hotspots[:8]:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if h_idx >= 2 and flat_acts[h_idx - 1]["kind"] == "TELEPORT" and flat_acts[h_idx - 2]["kind"] in ("MOVE", "SCROLL_TELEPORT"):
            tid = flat_acts[h_idx]["team_id"]
            if flat_acts[h_idx - 1]["team_id"] == tid and flat_acts[h_idx - 2]["team_id"] == tid:
                for p_a, p_b in model.portal_pairs:
                    for ent_i, ex_i in ((p_a, p_b), (p_b, p_a)):
                        trial = [dict(a) for a in flat_acts]
                        trial[h_idx - 2]["target_tile_id"] = model.idx_to_tile[ent_i]
                        trial[h_idx - 1]["target_tile_id"] = model.idx_to_tile[ex_i]
                        cand_p = _replay_flat(trial, "portal_reroute")
                        if cand_p is not None and cand_p.rank_key > best.rank_key:
                            best = cand_p
                            return optimize_route_otm_and_scrolls(model, best, deadline=deadline)

    # 2. Direct scroll injection (or swapping a weak scroll flight to a massive OTM move)
    for spent, h_idx in otm_hotspots[:10]:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        trial_direct = [dict(a) for a in flat_acts]
        trial_direct[h_idx]["kind"] = "SCROLL_TELEPORT"
        trial_direct[h_idx]["family"] = "FLYING_RAIJIN"
        cand_d = _replay_flat(trial_direct, "scroll_inject")
        if cand_d is not None and cand_d.rank_key > best.rank_key:
            best = cand_d
            return optimize_route_otm_and_scrolls(model, best, deadline=deadline)

        for saved_s, s_idx in scroll_uses[:6]:
            if saved_s + 40 >= spent:
                break
            trial_sw = [dict(a) for a in flat_acts]
            trial_sw[h_idx]["kind"] = "SCROLL_TELEPORT"
            trial_sw[h_idx]["family"] = "FLYING_RAIJIN"
            trial_sw[s_idx]["kind"] = "MOVE"
            trial_sw[s_idx]["family"] = None
            cand_sw = _replay_flat(trial_sw, "scroll_swap")
            if cand_sw is not None and cand_sw.rank_key > best.rank_key:
                best = cand_sw
                return optimize_route_otm_and_scrolls(model, best, deadline=deadline)

    return best


def recombine_routes(
    model: SeasonModel,
    parent_a: RouteCandidate,
    parent_b: RouteCandidate,
    cut_day: int,
    budget: SearchBudget,
    *,
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Genetic splice & donor-pocket crossover recombining `parent_a` and `parent_b`."""
    d_cut = max(2, min(model.season_days - 2, int(cut_day)))
    try:
        sim_a = replay_route_lines(model, parent_a.lines, stop_before_day=d_cut)
        sim_b_full = replay_route_lines(model, parent_b.lines)
    except ValueError:
        return None
    suf_b = [e for e in extract_route_resolutions(model, parent_b.lines) if e[0] >= d_cut]
    spliced = _rebase_suffix_onto_sim(
        sim_a,
        suf_b,
        None,
        budget.tail_beam_width,
        deadline,
        incumbent_lines=parent_b.lines,
    )
    if not spliced.season_over:
        spliced.close_season()
    best_x: RouteCandidate | None = None
    if spliced.purchased_exp == model.purchase_exp:
        best_x = surgical_leaf_swap_and_graft(
            model,
            spliced.to_candidate(tag=f"xover_d{d_cut}"),
            donor_mask=sim_b_full.occupied_mask,
            deadline=deadline,
        )
    # Also run donor-pocket crossover directly onto `parent_a` using `parent_b`'s unique tiles!
    donor_only = sim_b_full.occupied_mask & ~replay_route_lines(model, parent_a.lines).occupied_mask
    if donor_only:
        grafted_a = surgical_leaf_swap_and_graft(
            model, parent_a, donor_mask=donor_only, deadline=deadline
        )
        if best_x is None or grafted_a.rank_key > best_x.rank_key:
            best_x = replace(grafted_a, tag="xover_donor")
    return best_x


# ---------------------------------------------------------------------------
# Coupled Window Beam Solver & Endgame Polish
# ---------------------------------------------------------------------------


def _beam_decode_window(
    sim_prefix: FastSim,
    active_list: list[int],
    active_mask: int,
    bp: _WindowBlueprint,
    directive: MacroDirective,
    budget: SearchBudget,
    eff_day_end: int,
    known_best_exp: int,
    deadline: float,
    win_ev: set[int] | None = None,
    focus_indices: set[int] | None = None,
    incumbent_lines: Iterable[str] | None = None,
) -> list[FastSim]:
    m, dom = sim_prefix.model, DominanceTable(budget)
    rolling_map = m.num_tiles > budget.subproblem_max_tiles or m.num_tiles > 200
    beam_w = max(2, min(budget.tail_beam_width, 16) if rolling_map else budget.tail_beam_width)
    inner_w = max(2, beam_w // 2)
    max_hops = max(2, min(len(m.portal_pairs), budget.max_revisit_copies_per_tile)) if m.portal_pairs else 1
    wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops, spec_mask = _precompute_window_potentials(m, active_list)
    is_full_tail = eff_day_end >= m.season_days and not rolling_map
    mid_day = (sim_prefix.day + eff_day_end) // 2
    day_beam = [sim_prefix.clone()]

    # Pre-extract incumbent day-end anchor states so long windows can also branch from intermediate incumbent days!
    inc_by_next_day: dict[int, FastSim] = {}
    if incumbent_lines is not None and rolling_map:
        raw_inc = list(incumbent_lines)
        try:
            inc_probe = sim_prefix.clone()
            t_map, tp_map = m.tile_to_idx, m.data.teleport_map
            ok_inc = True
            for h_day, acts_i in _split_day_chunks(raw_inc):
                if h_day is not None and h_day < sim_prefix.day:
                    continue
                if h_day is not None and (h_day > eff_day_end or inc_probe.day != h_day):
                    break
                pv_i = None
                for ai in acts_i:
                    ck, tk, tg = ai["kind"], ai["team_id"], ai["target_tile_id"]
                    if ck == "END_DAY":
                        if not inc_probe.end_day():
                            ok_inc = False
                            break
                        inc_by_next_day[inc_probe.day] = inc_probe.clone()
                    elif ck == "BUY_LEVEL":
                        ok_inc = inc_probe.buy_level(tk, ai["amount"])
                    elif ck == "SELECT_TEAM":
                        ok_inc = inc_probe.select_team(tk)
                    elif ck == "CLAIM_WEEKLY":
                        ok_inc = inc_probe.claim_weekly(ai["amount"])
                    elif ck == "PATROL":
                        ok_inc = inc_probe.patrol()
                    elif ck == "MOVE":
                        di = t_map.get(tg)
                        ok_inc = di is not None and inc_probe.step_walk(tk, di, family=ai["family"])
                    elif ck == "TELEPORT":
                        ok_inc = inc_probe.step_portal(tk)
                    elif ck == "SCROLL_TELEPORT":
                        di = t_map.get(tg)
                        ok_inc = di is not None and inc_probe.step_scroll(tk, di)
                    elif ck in ("OCCUPY", "TRADE", "TRAIN"):
                        if not (ck == "OCCUPY" and pv_i and pv_i["kind"] == "TELEPORT" and tg in tp_map):
                            ok_inc = inc_probe.resolve_current_tile(tk)
                    if not ok_inc:
                        break
                    pv_i = ai
                if not ok_inc:
                    break
        except Exception:
            inc_by_next_day.clear()

    camp_caps = dict(directive.camp_max_day)
    for cur_day in range(sim_prefix.day, eff_day_end + 1):
        if cur_day > sim_prefix.day and time.perf_counter() >= deadline:
            break
        if rolling_map and cur_day > sim_prefix.day and day_beam:
            seeds = {t.tile_idx for s in day_beam for t in s.teams if t.unlocked}
            active_list, active_mask = _select_active_neighborhood(
                day_beam[0], win_ev or set(), budget, focus_indices, directive, seeds
            )
            wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops, spec_mask = _precompute_window_potentials(m, active_list)
        rem_days_w = max(
            1,
            (eff_day_end - cur_day + 1)
            if rolling_map
            else ((eff_day_end - cur_day + 1) // max(2, budget.bound_relaxation_passes)),
        )
        day_dl = time.perf_counter() + max(0.02 if rolling_map else 0.0, deadline - time.perf_counter()) / float(rem_days_w)
        next_day_scored = []
        if (inc_st := inc_by_next_day.get(cur_day + 1)) is not None:
            violates_camp = any(not ((inc_st.occupied_mask >> c_i) & 1) and cur_day >= mx_d for c_i, mx_d in camp_caps.items())
            if not violates_camp and not (directive.forbid_bagua and inc_st.has_bagua):
                next_day_scored.append(
                    (_state_potential_score(inc_st, bp, directive, budget, wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops), inc_st)
                )
        cur_layer = [s for s in day_beam if s.day == cur_day]
        expanded = False
        while cur_layer:
            for p_idx, st in enumerate(cur_layer):
                if p_idx >= 2 and time.perf_counter() >= deadline:
                    break
                for closed in _close_day_variants(st):
                    if not dom.is_dominated_or_insert(closed):
                        next_day_scored.append(
                            (_state_potential_score(closed, bp, directive, budget, wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops), closed)
                        )
            if next_day_scored and (time.perf_counter() >= deadline or (rolling_map and expanded and time.perf_counter() >= day_dl)):
                break
            nxt_layer_scored: list[tuple[float, FastSim]] = []
            step_dl = min(deadline, day_dl) if (rolling_map and expanded) else deadline
            for p_idx, st in enumerate(cur_layer):
                if (p_idx >= 1 and time.perf_counter() >= deadline) or (p_idx >= (1 if (rolling_map and expanded) else 2) and time.perf_counter() >= day_dl):
                    break
                for child in _expand_intraday_step(st, active_list, active_mask, max_hops, step_dl):
                    if not dom.is_dominated_or_insert(child):
                        nxt_layer_scored.append(
                            (_state_potential_score(child, bp, directive, budget, wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops), child)
                        )
            if not nxt_layer_scored:
                break
            cur_w = 2 if time.perf_counter() >= deadline else (inner_w if (expanded or time.perf_counter() >= day_dl) else beam_w)
            cur_layer = _select_diverse_beam(nxt_layer_scored, cur_w, spec_mask)
            expanded = True
        if not next_day_scored:
            break
        chosen_day = _select_diverse_beam(next_day_scored, 2 if time.perf_counter() >= deadline else beam_w, spec_mask)
        if is_full_tail and known_best_exp > 0 and cur_day > mid_day:
            chosen_day = [s for s in chosen_day if admissible_upper_bound(s, budget) >= known_best_exp]
            if not chosen_day:
                return []
        day_beam = chosen_day
    return day_beam


def solve_coupled_window(
    sim_prefix: FastSim,
    incumbent: RouteCandidate,
    budget: SearchBudget,
    *,
    day_start: int,
    day_end: int,
    focus_indices: set[int] | None = None,
    seed: int = 0,
    directive: MacroDirective | None = None,
) -> RouteCandidate | None:
    """Jointly optimize `[day_start, eff_day_end]` over a connected active neighborhood."""
    m, win_deadline = sim_prefix.model, time.perf_counter() + budget.subproblem_seconds
    d_start = max(1, min(int(day_start), m.season_days))
    eff_day_end = min(m.season_days, min(int(day_end), d_start + budget.subproblem_max_days - 1))
    if d_start > eff_day_end:
        return None
    act_dir = directive or MacroDirective()
    prefix = sim_prefix.clone() if sim_prefix.day == d_start else replay_route_lines(m, incumbent.lines, stop_before_day=d_start)
    all_ev = extract_route_resolutions(m, incumbent.lines)
    win_ev = {idx for dy, _, idx, _ in all_ev if d_start <= dy <= eff_day_end}
    active_list, active_mask = _select_active_neighborhood(prefix, win_ev, budget, focus_indices, act_dir)
    if not active_list:
        return None
    suf_ev = [(dy, tid, idx, k) for dy, tid, idx, k in all_ev if dy > eff_day_end]
    rem_half = max(1.0 / PERCENT_BASE, (win_deadline - time.perf_counter()) * 0.5)
    bp = _solve_window_blueprint(
        prefix,
        active_list,
        active_mask,
        budget,
        d_start,
        eff_day_end,
        act_dir,
        random.Random(seed),
        max(1.0 / PERCENT_BASE, rem_half * 0.45),
    )
    rem_after_bp = max(1.0 / PERCENT_BASE, win_deadline - time.perf_counter())
    if m.num_tiles > 200:
        rebase_reserve = min(rem_after_bp * 0.4, max(0.85, rem_after_bp * 0.30)) if eff_day_end < m.season_days else 0.05
        beam_deadline = time.perf_counter() + max(0.03, rem_after_bp - rebase_reserve)
    else:
        beam_deadline = time.perf_counter() + (
            rem_after_bp * 0.65
            if (eff_day_end < m.season_days or m.num_tiles > budget.subproblem_max_tiles)
            else max(1.0 / PERCENT_BASE, rem_after_bp - 2.0 / PERCENT_BASE)
        )
    known_exp = incumbent.pure_exp if (eff_day_end >= m.season_days and m.num_tiles <= budget.subproblem_max_tiles) else 0
    end_states = _beam_decode_window(
        prefix,
        active_list,
        active_mask,
        bp,
        act_dir,
        budget,
        eff_day_end,
        known_exp,
        beam_deadline,
        win_ev,
        focus_indices,
        incumbent_lines=incumbent.lines,
    )
    if not end_states:
        return None
    best_cand: RouteCandidate | None = None
    for i_st, st in enumerate(end_states):
        if i_st >= 1 and best_cand is not None and time.perf_counter() >= win_deadline:
            break
        rebase_dl = max(win_deadline, time.perf_counter() + 0.85) if m.num_tiles > 200 else win_deadline
        full_sim = (
            st
            if st.season_over
            else _rebase_suffix_onto_sim(
                st, suf_ev, act_dir, budget.tail_beam_width, rebase_dl, incumbent_lines=incumbent.lines
            )
        )
        if not full_sim.season_over:
            if m.num_tiles > 200 and full_sim.food >= m.bagua_move_unoccupied_food:
                full_sim = _harvest_endgame_frontier(full_sim, act_d=act_dir)
            full_sim.close_season()
        elif m.num_tiles > 200 and full_sim.food >= m.bagua_move_unoccupied_food:
            full_sim = _harvest_endgame_frontier(full_sim, act_d=act_dir)
            if not full_sim.season_over:
                full_sim.close_season()
        if full_sim.purchased_exp == m.purchase_exp:
            cand = full_sim.to_candidate(tag=f"win_{d_start}_{eff_day_end}")
            if best_cand is None or cand.rank_key > best_cand.rank_key:
                best_cand = cand
    return best_cand


def polish_endgame_residue(
    model: SeasonModel,
    candidate: RouteCandidate,
    budget: SearchBudget,
    *,
    seed: int = 0,
) -> RouteCandidate:
    """Exact end-of-season residue & leaf-swap optimizer maximizing `(pure_exp, food_left, -total_otm)`."""
    pol_end = time.perf_counter() + budget.total_seconds
    base_sim = replay_route_lines(model, candidate.lines)
    if not base_sim.season_over:
        base_sim.close_season()
    best = base_sim.to_candidate(tag=candidate.tag)

    # 1. Fast OTM/scroll redirect + Tarjan leaf/pocket graft pass!
    if time.perf_counter() < pol_end:
        best = optimize_route_otm_and_scrolls(model, best, deadline=min(pol_end, time.perf_counter() + budget.total_seconds * 0.35))
    if time.perf_counter() < pol_end:
        best = surgical_leaf_swap_and_graft(
            model, best, rng=random.Random(seed), deadline=min(pol_end, time.perf_counter() + budget.total_seconds * 0.45)
        )

    short_w = max(2, min(budget.subproblem_max_days // 2, budget.bound_relaxation_passes * 2))
    if best.food_left >= model.bagua_move_unoccupied_food:
        harv = _harvest_endgame_frontier(replay_route_lines(model, best.lines))
        if harv.purchased_exp == model.purchase_exp and (hc := harv.to_candidate(tag="polish")).rank_key > best.rank_key:
            best = hc

    for i_s, d_start in enumerate(
        sorted(
            {
                max(1, model.season_days - short_w + 1),
                max(1, model.season_days - max(2, budget.subproblem_max_days // 2) + 1),
            },
            reverse=True,
        )
    ):
        rem_p = pol_end - time.perf_counter()
        if rem_p <= 1.0 / float(PERCENT_BASE):
            break
        prefix = replay_route_lines(model, best.lines, stop_before_day=d_start)
        focus = {
            t_i
            for t_i in (*model.training_indices, *model.merchant_indices, *model.watchtower_indices, *model.boss_indices, *model.camp_indices)
            if _tile_is_actionable(prefix, t_i)
        }
        sub_b = replace(
            budget,
            total_seconds=rem_p,
            subproblem_seconds=min(budget.subproblem_seconds, rem_p * 0.5 if i_s == 0 else rem_p),
        )
        imp = solve_coupled_window(
            prefix, best, sub_b, day_start=d_start, day_end=model.season_days, focus_indices=focus, seed=seed + i_s
        )
        if imp is not None and imp.rank_key > best.rank_key:
            best = replace(imp, tag="polish")
    return best


__all__ = [
    "MacroDirective",
    "exact_cpsat_periphery_swap",
    "expand_window_actions",
    "extract_route_resolutions",
    "polish_endgame_residue",
    "pre_create_food_slack",
    "recombine_routes",
    "solve_coupled_window",
    "surgical_leaf_swap_and_graft",
    "optimize_route_otm_and_scrolls",
]
