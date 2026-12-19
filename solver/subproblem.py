"""Coupled spatio-temporal window solver and endgame residue optimizer."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, replace
import heapq, math, random, time
from typing import Iterable
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
try: from ortools.sat.python import cp_model as _cp_model
except ImportError: _cp_model = None
from rules_engine import parse_txt_route_actions
from solver.bounds import DominanceTable, admissible_upper_bound, canonicalize_leaf_order
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, FastTeam, replay_route_lines
from solver.model import BUFF_KIND_SUPPLY, BUFF_KIND_SWIFT, BUFF_KIND_WAR_MERIT, PERCENT_BASE, RouteCandidate, SeasonModel, TILE_BARRIER, TILE_CAMP, TILE_MERCHANT, TILE_PORTAL, TILE_TRAINING, TILE_TRIAL, TILE_WATCHTOWER

@dataclass(frozen=True)
class MacroDirective:
    forbid_bagua: bool = False; min_bagua_day: int = 1
    blocked_portal_groups: frozenset[int] = frozenset(); priority_portal_groups: frozenset[int] = frozenset()
    tower_min_day: tuple[tuple[int, int], ...] = (); tower_team_hint: tuple[tuple[int, int], ...] = ()
    camp_max_day: tuple[tuple[int, int], ...] = (); defer_weekly_for_spawn: bool = False
    prioritize_konoha: bool = False; force_scroll_before_boss: bool = True
    balance_trials_across_teams: bool = False; protect_wm_strict: bool = False; protect_supply_strict: bool = False; prize_jitter: float = 0.0

@dataclass(frozen=True)
class _WindowBlueprint:
    selected_mask: int; target_day_by_idx: dict[int, int]; use_bagua: bool; bagua_target_day: int | None
    active_portal_mask: int; wm_target_mask: int; supply_target_mask: int; food_shadow: float; ap_shadow: float

class _LinearMIP:
    def __init__(self) -> None: self._lbs, self._ubs, self._is_int, self._obj, self._rows = [], [], [], [], []
    def add_var(self, lb: float = 0.0, ub: float = 1.0, *, is_int: bool = True, obj: float = 0.0) -> int:
        self._lbs.append(float(lb)); self._ubs.append(float(ub)); self._is_int.append(is_int); self._obj.append(float(obj)); return len(self._lbs) - 1
    def add_row(self, cols: list[int], vals: list[float], lb: float = -math.inf, ub: float = math.inf) -> None:
        if cols: self._rows.append((cols, vals, float(lb), float(ub)))
    def solve_max(self, time_limit: float, cp_workers: int) -> list[float] | None:
        if not self._lbs: return []
        eff = max(1.0 / PERCENT_BASE, float(time_limit))
        if _cp_model is not None and all(self._is_int): return self._solve_cpsat(eff, cp_workers)
        return res if ((res := self._solve_highs(eff)) is not None or _cp_model is None) else self._solve_cpsat(eff, cp_workers)
    def _solve_cpsat(self, eff_time: float, cp_workers: int) -> list[float] | None:
        mdl, sc, sr, cp_vars, var_div = _cp_model.CpModel(), PERCENT_BASE, PERCENT_BASE * PERCENT_BASE, [], []
        for i, (lb, ub, is_i) in enumerate(zip(self._lbs, self._ubs, self._is_int)):
            if is_i: ilb, iub = int(math.ceil(lb)), int(math.floor(ub)); cp_vars.append(mdl.new_bool_var(f"b{i}") if (ilb == 0 and iub == 1) else mdl.new_int_var(ilb, max(ilb, iub), f"i{i}")); var_div.append(1)
            else: cp_vars.append(mdl.new_int_var(int(math.floor(lb * sc)), int(math.ceil(ub * sc)), f"c{i}")); var_div.append(sc)
        for cols, vals, lb, ub in self._rows:
            if terms := [ic * cp_vars[c_i] for c_i, v in zip(cols, vals) if (ic := int(round(v * (sr // var_div[c_i])))) != 0]:
                lin = sum(terms)
                if math.isfinite(lb) and math.isfinite(ub): mdl.add_linear_constraint(lin, int(math.floor(lb * sr)), int(math.ceil(ub * sr)))
                elif math.isfinite(lb): mdl.add(lin >= int(math.floor(lb * sr)))
                elif math.isfinite(ub): mdl.add(lin <= int(math.ceil(ub * sr)))
        if obj_t := [ic * cp_vars[i] for i, cf in enumerate(self._obj) if cf != 0.0 and (ic := int(round(cf * (sr // var_div[i])))) != 0]: mdl.maximize(sum(obj_t))
        solver = _cp_model.CpSolver(); solver.parameters.num_workers, solver.parameters.max_time_in_seconds = max(1, int(cp_workers)), eff_time
        return [solver.value(v) / float(d) for v, d in zip(cp_vars, var_div)] if solver.solve(mdl) in (_cp_model.OPTIMAL, _cp_model.FEASIBLE) else None
    def _solve_highs(self, eff_time: float) -> list[float] | None:
        nv, nr, cons = len(self._lbs), len(self._rows), ()
        if nr > 0:
            ri_l, ci_l, va_l, rlb, rub = [], [], [], np.empty(nr, dtype=np.float64), np.empty(nr, dtype=np.float64)
            for ri, (cols, vals, lb, ub) in enumerate(self._rows): rlb[ri], rub[ri] = lb, ub; ri_l.extend([ri] * len(cols)); ci_l.extend(cols); va_l.extend(vals)
            cons = LinearConstraint(csc_matrix((va_l, (ri_l, ci_l)), shape=(nr, nv)), rlb, rub)
        res = milp(c=-np.asarray(self._obj, dtype=np.float64), integrality=np.asarray([1 if f else 0 for f in self._is_int], dtype=np.int8), bounds=Bounds(np.asarray(self._lbs, dtype=np.float64), np.asarray(self._ubs, dtype=np.float64)), constraints=cons, options={"time_limit": eff_time})
        return None if res.x is None else [float(v) for v in res.x]

def _team_can_admit(m: SeasonModel, team: FastTeam, idx: int) -> bool: return True if (ap_c := m.ap_cost[idx]) == 0 else (((team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0) if (m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT)) else (team.ap >= ap_c))
def _tile_is_actionable(sim: FastSim, idx: int) -> bool:
    tt, bit = sim.model.tile_type[idx], 1 << idx
    return (tt == TILE_PORTAL) if tt in (TILE_BARRIER, TILE_PORTAL) else ((not bool(sim.trained_mask & bit)) if tt == TILE_TRAINING else (not bool(((sim.occupied_mask | sim.traded_mask) if tt == TILE_MERCHANT else sim.occupied_mask) & bit)))

def extract_route_resolutions(model: SeasonModel, lines: Iterable[str]) -> list[tuple[int, int, int, str]]:
    """Extract `(day, team_id, tile_idx, kind)` resolution events from canonical route lines."""
    cur_day, out, t_map = 1, [], model.tile_to_idx
    for raw in lines:
        if not (s := raw.lstrip("\ufeff").strip()): continue
        if s.startswith("Day"): cur_day = int(s.removeprefix("Day").split()[0].rstrip(":")); continue
        for act in parse_txt_route_actions((s,)):
            if act["kind"] == "END_DAY": cur_day += 1
            elif act["kind"] in ("OCCUPY", "TRADE", "TRAIN") and (idx := t_map.get(act["target_tile_id"])) is not None: out.append((cur_day, act["team_id"], idx, act["kind"]))
    return out

def _select_active_neighborhood(sim_prefix: FastSim, incumbent_win: set[int], budget: SearchBudget, focus_indices: set[int] | None, directive: MacroDirective | None = None, extra_seeds: set[int] | None = None) -> tuple[list[int], int]:
    m, occ, cap = sim_prefix.model, sim_prefix.occupied_mask, budget.subproblem_max_tiles
    focus, best_dist, parent = set(focus_indices or ()) | incumbent_win, [m.unreachable_hops] * m.num_tiles, [-1] * m.num_tiles
    if directive is not None:
        if not sim_prefix.has_bagua and not directive.forbid_bagua and (sim_prefix.day >= directive.min_bagua_day or sim_prefix.bagua_mask.bit_count() + 1 < m.bagua_required_count): focus.update(u for u in m.bagua_indices if m.bagua_bit[u] and not (sim_prefix.bagua_mask & m.bagua_bit[u]))
        if not sim_prefix.has_konoha: focus.update(u for u in m.konoha_indices if m.konoha_bit[u] and not (sim_prefix.konoha_mask & m.konoha_bit[u]))
    hq = [(0, i) for i in range(m.num_tiles) if (occ >> i) & 1]
    for _, i in hq: best_dist[i] = 0
    for seed_i in (*(t.tile_idx for t in sim_prefix.teams if t.unlocked), *(extra_seeds or ())):
        if 0 <= seed_i < m.num_tiles and best_dist[seed_i] > 0: best_dist[seed_i] = 0; heapq.heappush(hq, (0, seed_i))
    while hq:
        d_u, u = heapq.heappop(hq)
        if d_u > best_dist[u]: continue
        if (p_v := m.portal_partner_idx[u]) >= 0 and d_u < best_dist[p_v]: best_dist[p_v], parent[p_v] = d_u, u; heapq.heappush(hq, (d_u, p_v))
        for nb in m.adj_indices[u]:
            if m.tile_type[nb] != TILE_BARRIER and (sd := d_u if ((occ >> nb) & 1) else (d_u + 1)) < best_dist[nb]: best_dist[nb], parent[nb] = sd, u; heapq.heappush(hq, (sd, nb))
    selected: set[int] = set()
    for f_idx in sorted((i for i in focus if 0 <= i < m.num_tiles and best_dist[i] < m.unreachable_hops), key=lambda i: (best_dist[i], -m.resolve_base_exp[i], i)):
        if len(selected) >= cap: break
        chain, cur = [], f_idx
        while cur >= 0 and not ((occ >> cur) & 1) and cur not in selected:
            if _tile_is_actionable(sim_prefix, cur): chain.append(cur)
            cur = parent[cur]
        if len(selected) + len(chain) <= cap:
            selected.update(chain)
            for c_i in chain:
                if (pt := m.portal_partner_idx[c_i]) >= 0 and len(selected) < cap and _tile_is_actionable(sim_prefix, pt): selected.add(pt)
    cand_hq = [((0 if idx in focus else 1) * m.unreachable_hops + best_dist[idx], -float(m.resolve_base_exp[idx] + m.resolve_wm_bonus_exp[idx] + (m.exp_per_level * 2 if (m.bagua_bit[idx] or m.konoha_bit[idx] or m.tile_type[idx] in (TILE_WATCHTOWER, TILE_CAMP, TILE_PORTAL, TILE_TRAINING, TILE_MERCHANT)) else 0)) / float(max(1, m.base_challenge_food[idx] + m.move_unoccupied_food)), idx) for idx in range(m.num_tiles) if best_dist[idx] < m.unreachable_hops and _tile_is_actionable(sim_prefix, idx)]
    heapq.heapify(cand_hq)
    while cand_hq and len(selected) < cap:
        _, _, idx = heapq.heappop(cand_hq)
        if idx not in selected:
            selected.add(idx)
            if (pt := m.portal_partner_idx[idx]) >= 0 and pt not in selected and len(selected) < cap and _tile_is_actionable(sim_prefix, pt): selected.add(pt)
    active_list = sorted(selected); return active_list, sum((1 << i) for i in active_list)

def _build_epochs(model: SeasonModel, day_start: int, eff_day_end: int, max_buckets: int) -> list[tuple[int, int]]:
    target_b, cuts = max(1, min(eff_day_end - day_start + 1, max_buckets)), {day_start, *(st.day_start for st in model.camp_stages if day_start < st.day_start <= eff_day_end), *(r for r in model.weekly_refresh_days if day_start < r <= eff_day_end)}
    while len(cuts) < target_b:
        sc = sorted(cuts) + [eff_day_end + 1]
        if not (gaps := [(b - a, a + (b - a) // 2) for a, b in zip(sc, sc[1:]) if b - a >= 2]): break
        cuts.add(max(gaps)[1])
    ordered = sorted(cuts)
    if len(ordered) > target_b: step = max(1, len(ordered) // target_b); ordered = sorted({ordered[0], *(ordered[p] for p in range(step, len(ordered), step))})[:target_b]
    return [(s_d, e_d) for i, s_d in enumerate(ordered) if s_d <= (e_d := (ordered[i + 1] - 1) if (i + 1 < len(ordered)) else eff_day_end)]

def _solve_window_blueprint(sim_prefix: FastSim, active_list: list[int], active_mask: int, budget: SearchBudget, day_start: int, eff_day_end: int, directive: MacroDirective, rng: random.Random, time_limit: float) -> _WindowBlueprint:
    m, occ0, epochs = sim_prefix.model, sim_prefix.occupied_mask, _build_epochs(sim_prefix.model, day_start, eff_day_end, budget.master_time_buckets)
    n_ep, resolvable = len(epochs), [u for u in active_list if m.tile_type[u] != TILE_PORTAL and _tile_is_actionable(sim_prefix, u)]
    u_pos, pos_exps = {u: i for i, u in enumerate(resolvable)}, sorted((m.resolve_base_exp[u] for u in resolvable if m.resolve_base_exp[u] > 0), reverse=True)
    ratios = sorted((m.resolve_base_exp[u] / float(max(1, m.base_challenge_food[u] + m.move_unoccupied_food)) for u in resolvable if m.resolve_base_exp[u] > 0), reverse=True)
    mid_r, mid_e = (ratios[len(ratios) // 2] if ratios else 1.0), (float(pos_exps[len(pos_exps) // 2]) if pos_exps else float(m.exp_per_level))
    if not resolvable: return _WindowBlueprint(0, {}, sim_prefix.has_bagua, sim_prefix.bagua_day, sim_prefix.activated_portal_mask, 0, 0, mid_r, mid_e)
    mip, inv_pct = _LinearMIP(), 1.0 / float(PERCENT_BASE)
    eps_f, tower_min, camp_max = inv_pct * inv_pct * inv_pct, dict(directive.tower_min_day), dict(directive.camp_max_day)
    lv0, nxt_lv = sim_prefix.level, min(m.max_level, sim_prefix.level + 2)
    df_slope, food_meta, x_vars, x_tot_vars = float(max(0, m.daily_food_for_level(nxt_lv) - m.daily_food_for_level(lv0))) / float(max(1, (nxt_lv - lv0) * m.exp_per_level)), [], [], []
    for u in resolvable:
        tt = m.tile_type[u]
        mv_b, ch_b = (0 if (tt == TILE_TRAINING and ((occ0 >> u) & 1)) else m.move_unoccupied_food), (0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.base_challenge_food[u])
        b_save = ((m.move_unoccupied_food - m.bagua_move_unoccupied_food) if mv_b > 0 else 0) + ((m.base_challenge_food[u] - m.post_bagua_challenge_food[u]) if ch_b > 0 else 0)
        food_meta.append((mv_b, ch_b, b_save))
        min_d, max_d = (tower_min.get(u, 1) if tt == TILE_WATCHTOWER else 1), (camp_max.get(u, m.season_days) if tt == TILE_CAMP else m.season_days)
        jit, k_bon = ((rng.random() - 0.5) * directive.prize_jitter if directive.prize_jitter > 0.0 else 0.0), (float(m.exp_per_level) if (directive.prioritize_konoha and m.konoha_bit[u] and not (sim_prefix.konoha_mask & m.konoha_bit[u])) else 0.0)
        row_v = [mip.add_var(0.0, 1.0, is_int=True, obj=(float(m.resolve_base_exp[u]) + k_bon) * (1.0 + df_slope * float(max(0, m.season_days - e_d)) * mid_r * inv_pct) + float((m.camp_food_by_day[s_d] if tt == TILE_CAMP else 0) - mv_b - ch_b) * eps_f - (float(m.exp_per_level) * inv_pct if (e_d < min_d or s_d > max_d) else 0.0) + jit) for s_d, e_d in epochs]
        xt = mip.add_var(0.0, 1.0, is_int=True); x_vars.append(row_v); x_tot_vars.append(xt); mip.add_row([*row_v, xt], [*([1.0] * n_ep), -1.0], lb=0.0, ub=0.0)
    portal_groups, y_port = [], {}
    for grp_i, (pa, pb) in enumerate(m.portal_pairs):
        if (((active_mask | occ0) >> pa) & 1) or (((active_mask | occ0) >> pb) & 1):
            alr = bool((sim_prefix.activated_portal_mask >> grp_i) & 1)
            prio = float(m.portal_remote_exp) + (inv_pct if grp_i in directive.priority_portal_groups else 0.0) - (float(m.exp_per_level) if grp_i in directive.blocked_portal_groups else 0.0) - float(m.move_unoccupied_food) * eps_f
            y_port[grp_i] = mip.add_var(1.0 if alr else 0.0, 1.0, is_int=True, obj=0.0 if alr else prio); portal_groups.append((grp_i, pa, pb))
    missing_bagua, b_ep = [b_bit for b_bit in m.bagua_badge_bits_by_id.values() if not (sim_prefix.bagua_mask & b_bit)], []
    for e_i, (_, e_d) in enumerate(epochs):
        b_pen = -float(m.exp_per_level * 2) if directive.forbid_bagua else (-float((directive.min_bagua_day - e_d) * m.exp_per_level) if e_d < directive.min_bagua_day else 0.0)
        bv = mip.add_var(1.0 if sim_prefix.has_bagua else 0.0, 1.0, is_int=True, obj=0.0 if (sim_prefix.has_bagua or e_i > 0) else b_pen); b_ep.append(bv)
        if e_i > 0:
            mip.add_row([b_ep[e_i - 1], bv], [1.0, -1.0], ub=0.0)
            if not sim_prefix.has_bagua and b_pen < 0.0: mip._obj[bv] += b_pen
        if not sim_prefix.has_bagua:
            for req_bit in missing_bagua:
                carriers = [x_vars[u_pos[u]][ep_p] for u in resolvable if m.bagua_bit[u] == req_bit for ep_p in range(e_i + 1)]
                mip.add_row([*carriers, bv], [*([1.0] * len(carriers)), -1.0], lb=0.0) if carriers else mip.add_row([bv], [1.0], ub=0.0)
    if directive.forbid_bagua and not sim_prefix.has_bagua and len(missing_bagua) == 1:
        for u in resolvable:
            if m.bagua_bit[u] == missing_bagua[0]: mip._obj[x_tot_vars[u_pos[u]]] -= float(m.exp_per_level * 2)
    w_bag: list[list[int]] = []
    for i, (_, _, b_save) in enumerate(food_meta):
        w_row = [mip.add_var(0.0, 1.0, is_int=False, obj=float(b_save) * eps_f) for _ in range(n_ep)]
        for e_i, wv in enumerate(w_row): mip.add_row([wv, x_vars[i][e_i]], [1.0, -1.0], ub=0.0); mip.add_row([wv, b_ep[e_i]], [1.0, -1.0], ub=0.0)
        w_bag.append(w_row)
    z_sup, z_wm = {}, {}
    for i, u in enumerate(resolvable):
        if (sup_s := m.base_challenge_food[u] - m.supply_challenge_food[u]) > 0: z_sup[i] = mip.add_var(0.0, 1.0, is_int=False, obj=float(sup_s) * eps_f); mip.add_row([z_sup[i], x_tot_vars[i]], [1.0, -1.0], ub=0.0)
        if m.resolve_wm_bonus_exp[u] > 0: z_wm[i] = mip.add_var(0.0, 1.0, is_int=False, obj=float(m.resolve_wm_bonus_exp[u])); mip.add_row([z_wm[i], x_tot_vars[i]], [1.0, -1.0], ub=0.0)
    unlocked_teams = [t for t in sim_prefix.teams if t.unlocked]
    held_sup, held_wm, held_swift = (sum(t.buff_remaining(k) for t in unlocked_teams) for k in (BUFF_KIND_SUPPLY, BUFF_KIND_WAR_MERIT, BUFF_KIND_SWIFT))
    sup_tw, wm_tw, sw_tw = ([(u_pos[u], m.watchtower_by_idx[u].charges) for u in resolvable if m.tile_type[u] == TILE_WATCHTOWER and m.watchtower_by_idx[u].buff_kind == k] for k in (BUFF_KIND_SUPPLY, BUFF_KIND_WAR_MERIT, BUFF_KIND_SWIFT))
    if z_sup: mip.add_row([*z_sup.values(), *(x_tot_vars[ti] for ti, _ in sup_tw)], [*([1.0] * len(z_sup)), *(-float(ch) for _, ch in sup_tw)], ub=float(held_sup))
    if z_wm: mip.add_row([*z_wm.values(), *(x_tot_vars[ti] for ti, _ in wm_tw)], [*([1.0] * len(z_wm)), *(-float(ch) for _, ch in wm_tw)], ub=float(held_wm))
    flow_nodes = sorted(set(active_list))
    flow_set, big_m = set(flow_nodes), float(len(flow_nodes) + 1)
    in_arcs, out_arcs = {v: [] for v in flow_nodes}, {v: [] for v in flow_nodes}
    for v in flow_nodes:
        if ((occ0 >> v) & 1) or any((occ0 >> nb) & 1 for nb in m.adj_indices[v]): in_arcs[v].append(mip.add_var(0.0, big_m, is_int=False))
        for nb in m.adj_indices[v]:
            if nb in flow_set: f_uv = mip.add_var(0.0, big_m, is_int=False); out_arcs[v].append(f_uv); in_arcs[nb].append(f_uv)
    for grp_i, pa, pb in portal_groups:
        if pa in flow_set and pb in flow_set:
            vp, f_ab, f_ba = y_port[grp_i], mip.add_var(0.0, big_m, is_int=False), mip.add_var(0.0, big_m, is_int=False)
            mip.add_row([f_ab, vp], [1.0, -big_m], ub=0.0); mip.add_row([f_ba, vp], [1.0, -big_m], ub=0.0)
            out_arcs[pa].append(f_ab); in_arcs[pb].append(f_ab); out_arcs[pb].append(f_ba); in_arcs[pa].append(f_ba)
    revisit_vars, max_rev = [], float(budget.max_revisit_copies_per_tile)
    for v in flow_nodes:
        v_occ = bool((occ0 >> v) & 1)
        if v in u_pos:
            xv = x_tot_vars[u_pos[v]]
            if not v_occ:
                for fa in out_arcs[v]: mip.add_row([fa, xv], [1.0, -big_m], ub=0.0)
            mip.add_row([*in_arcs[v], *out_arcs[v], xv], [*([1.0] * len(in_arcs[v])), *([-1.0] * len(out_arcs[v])), -1.0], lb=0.0, ub=0.0)
            if len(unocc_nbs := [u_pos[nb] for nb in m.adj_indices[v] if nb in u_pos and not ((occ0 >> nb) & 1)]) >= 2:
                rv = mip.add_var(0.0, max_rev, is_int=True, obj=-float(m.move_occupied_food) * eps_f)
                revisit_vars.append(rv); mip.add_row([*unocc_nbs, rv], [*([1.0] * len(unocc_nbs)), -1.0], ub=2.0)
        elif m.tile_type[v] == TILE_PORTAL and m.portal_group_idx[v] in y_port:
            vp = y_port[m.portal_group_idx[v]]
            if not v_occ:
                for fa in out_arcs[v]: mip.add_row([fa, vp], [1.0, -big_m], ub=0.0)
            mip.add_row([*in_arcs[v], *out_arcs[v]], [*([1.0] * len(in_arcs[v])), *([-1.0] * len(out_arcs[v]))], lb=0.0, ub=0.0)
    sb_vars = [x_tot_vars[u_pos[u]] for u in resolvable if m.grants_scroll[u]]
    w_scroll = mip.add_var(0.0, float(m.max_scrolls + len(sb_vars)), is_int=False, obj=float(m.move_unoccupied_food) * eps_f)
    mip.add_row([w_scroll, *sb_vars], [1.0, *([-1.0] * len(sb_vars))], ub=float(sim_prefix.scrolls)); mip.add_row([w_scroll, *x_tot_vars], [1.0, *([-1.0] * len(x_tot_vars))], ub=0.0)
    unlocked_now, ap_init, cum_rfood, cum_rap, est_exp = len(unlocked_teams), sum(t.ap for t in unlocked_teams), 0, 0, sim_prefix.exp + sum(sim_prefix.weekly_pool)
    ep_exp_gain = sum(m.resolve_base_exp[u] for u in resolvable) // max(1, n_ep)
    for e_i, (s_d, e_d) in enumerate(epochs):
        est_exp += ep_exp_gain
        for dy in range(s_d, e_d + 1):
            if dy in m.weekly_refresh_days and dy > day_start: est_exp += sum(m.weekly_fresh_pool)
            if (dy < eff_day_end or eff_day_end < m.season_days) and dy < m.season_days:
                est_lv = m.level_for_exp(est_exp); cum_rfood += m.daily_food_for_level(est_lv)
                cum_rap += max(unlocked_now, 1 + sum(1 for _, ulv in m.team_unlock_levels if est_lv >= ulv)) * m.daily_action_recovery
        f_cols, f_vals = [], []
        for i, u in enumerate(resolvable):
            mv_b, ch_b, b_save = food_meta[i]; tt = m.tile_type[u]
            for ep_k in range(e_i + 1):
                f_cols.append(x_vars[i][ep_k]); f_vals.append(float(mv_b + ch_b - (m.camp_food_by_day[epochs[ep_k][0]] if tt == TILE_CAMP else 0)))
                if b_save > 0: f_cols.append(w_bag[i][ep_k]); f_vals.append(-float(b_save))
        for i, sv in z_sup.items(): f_cols.append(sv); f_vals.append(-float(m.base_challenge_food[resolvable[i]] - m.supply_challenge_food[resolvable[i]]))
        for grp_i, _, _ in portal_groups:
            if not ((sim_prefix.activated_portal_mask >> grp_i) & 1): f_cols.append(y_port[grp_i]); f_vals.append(float(m.move_unoccupied_food))
        f_cols.extend([*revisit_vars, w_scroll]); f_vals.extend([*([float(m.move_occupied_food)] * len(revisit_vars)), -float(m.move_unoccupied_food)])
        avail_f = float(sim_prefix.food + cum_rfood)
        if day_start == 1 and sim_prefix.purchased_exp < m.purchase_exp:
            lv_buy = m.level_for_exp(sim_prefix.exp + (m.purchase_exp - sim_prefix.purchased_exp))
            avail_f += float(max(0, m.daily_food_for_level(lv_buy) - m.daily_food_for_level(lv0)) * max(0, min(e_d, m.season_days - 1) - day_start + 1))
        mip.add_row(f_cols, f_vals, ub=avail_f)
        a_cols, a_vals = [], []
        for i, u in enumerate(resolvable):
            tt, ap_c = m.tile_type[u], m.ap_cost[u]
            if (net_a := -1.0 if (tt == TILE_CAMP and ap_c == 0) else float(ap_c - (1 if tt == TILE_CAMP else 0))) != 0.0:
                for ep_k in range(e_i + 1): a_cols.append(x_vars[i][ep_k]); a_vals.append(net_a)
        for ti, ch in sw_tw:
            for ep_k in range(e_i + 1): a_cols.append(x_vars[ti][ep_k]); a_vals.append(-float(ch))
        mip.add_row(a_cols, a_vals, ub=float(ap_init + cum_rap + held_swift + max(0, m.max_teams - unlocked_now) * m.new_team_spawn_actions))
    if m.track_trial_buffs and (tr_vars := [x_tot_vars[u_pos[u]] for u in resolvable if m.tile_type[u] == TILE_TRIAL and m.trial_buff_id[u] is not None]):
        mip.add_row(tr_vars, [1.0] * len(tr_vars), ub=float(max(0, m.max_teams * m.max_trial_buffs_per_team - sum(t.trial_count for t in unlocked_teams))))
    if m.merchant_price > 0 and (merch_vars := [x_tot_vars[u_pos[u]] for u in resolvable if m.tile_type[u] == TILE_MERCHANT]):
        per_p = (max(m.patrol_points) if m.patrol_points else 0) * m.patrol_count_for_level(m.max_level)
        per_p += (per_p * m.konoha_patrol_bonus_percent) // PERCENT_BASE
        mip.add_row(merch_vars, [float(m.merchant_price)] * len(merch_vars), ub=float(sim_prefix.conquest_points + max(0, (eff_day_end - day_start) + sim_prefix.daily_patrol_flags + sim_prefix.patrol_flags) * per_p))
    if (sol := mip.solve_max(time_limit, budget.cp_workers)) is None:
        return _WindowBlueprint(active_mask, {}, sim_prefix.has_bagua, sim_prefix.bagua_day, sim_prefix.activated_portal_mask, 0, 0, mid_r, mid_e)
    sel_mask, t_day = 0, {}
    for i, u in enumerate(resolvable):
        if sol[x_tot_vars[i]] >= 0.5: sel_mask |= 1 << u; t_day[u] = epochs[max(range(n_ep), key=lambda ek: sol[x_vars[i][ek]])][0]
    sel_r = [m.resolve_base_exp[u] / float(max(1, food_meta[i][0] + food_meta[i][1])) for i, u in enumerate(resolvable) if ((sel_mask >> u) & 1) and m.resolve_base_exp[u] > 0 and (food_meta[i][0] + food_meta[i][1]) > 0]
    unsel_r = [m.resolve_base_exp[u] / float(max(1, food_meta[i][0] + food_meta[i][1])) for i, u in enumerate(resolvable) if not ((sel_mask >> u) & 1) and m.resolve_base_exp[u] > 0 and (food_meta[i][0] + food_meta[i][1]) > 0]
    eff_r = ((max(unsel_r) + min(above)) * 0.5 if (above := [r for r in sel_r if r >= max(unsel_r)]) else max(unsel_r)) if unsel_r else (min(sel_r) * 0.5 if sel_r else mid_r)
    port_mask = sim_prefix.activated_portal_mask | sum((1 << g) for g, vp in y_port.items() if sol[vp] >= 0.5)
    wm_mask, sup_mask = sum((1 << resolvable[i]) for i, wv in z_wm.items() if sol[wv] >= 0.5), sum((1 << resolvable[i]) for i, sv in z_sup.items() if sol[sv] >= 0.5)
    use_bagua = any(sol[bv] >= 0.5 for bv in b_ep)
    bagua_d = sim_prefix.bagua_day or (next((epochs[ei][0] for ei, bv in enumerate(b_ep) if sol[bv] >= 0.5), None) if use_bagua else None)
    return _WindowBlueprint(sel_mask, t_day, use_bagua, bagua_d, port_mask, wm_mask, sup_mask, eff_r, mid_e)

def _precompute_window_potentials(model: SeasonModel, active_list: list[int]) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]], list[int], list[int], tuple[int, ...], tuple[int, ...], int]:
    wm_list, sup_list, sb_list, res_list, spec_mask = [], [], [], [], 0
    by_c: dict[int, list[int]] = {}
    for idx in active_list:
        tt, s_pre, s_bag = model.tile_type[idx], model.base_challenge_food[idx] - model.supply_challenge_food[idx], model.post_bagua_challenge_food[idx] - model.both_discount_challenge_food[idx]
        if tt != TILE_PORTAL: by_c.setdefault(model.component_id[idx], []).append(idx)
        if model.resolve_wm_bonus_exp[idx] > 0: wm_list.append((model.resolve_wm_bonus_exp[idx], idx))
        if s_pre > 0 or s_bag > 0: sup_list.append((s_pre, s_bag, idx))
        if model.grants_scroll[idx]: sb_list.append(idx)
        if tt not in (TILE_PORTAL, TILE_MERCHANT) and model.resolve_base_exp[idx] > 0: res_list.append(idx)
        if tt in (TILE_WATCHTOWER, TILE_CAMP, TILE_PORTAL, TILE_MERCHANT, TILE_TRAINING) or model.bagua_bit[idx] or model.konoha_bit[idx]: spec_mask |= 1 << idx
    c_masks, c_hops = [0] * model.num_components, [2] * model.num_components
    for c_i, cu in by_c.items():
        c_masks[c_i] = sum(1 << u for u in cu)
        if len(cu) >= 2:
            u1 = max(cu, key=lambda v: int(model.hex_dist[cu[0], v]) if int(model.hex_dist[cu[0], v]) < model.unreachable_hops else 0)
            c_hops[c_i] = max(2, max(int(model.hex_dist[u1, v]) for v in cu if int(model.hex_dist[u1, v]) < model.unreachable_hops) - 2)
    wm_list.sort(reverse=True); sup_list.sort(reverse=True); return wm_list, sup_list, sb_list, res_list, tuple(c_masks), tuple(c_hops), spec_mask

def _effective_buff_charges(sim: FastSim, kind: int, top_indices: list[int]) -> int:
    m, occ, target_comps = sim.model, sim.occupied_mask, {sim.model.component_id[i] for i in top_indices}
    burn = m.portal_consumes_buff if (m.portal_consumes_buff > 0 and m.num_components > 1 and top_indices) else 0
    tot = sum((q if (not burn or m.component_id[t.tile_idx] in target_comps) else max(0, q - burn)) for t in sim.teams if t.unlocked and (q := t.buff_remaining(kind)) > 0)
    return tot + sum((wt.charges if (not burn or m.component_id[wt_i] in target_comps) else max(0, wt.charges - burn)) for wt_i in m.watchtower_indices if not ((occ >> wt_i) & 1) and (wt := m.watchtower_by_idx[wt_i]).buff_kind == kind)

def _connected_supply_food(m: SeasonModel, v_occ: int, start_tile: int, allow_portal: bool, cut_s: int, need: int, bag: bool) -> int:
    eff_need = max(1, need - m.portal_consumes_buff) if (allow_portal and m.portal_consumes_buff > 0) else need
    gains, seen_high, vis_pass, q = [], set(), {start_tile}, deque((start_tile,))
    while q and len(seen_high) < eff_need * 2:
        cur = q.popleft()
        if allow_portal and m.tile_type[cur] == TILE_PORTAL and (pt := m.portal_partner_idx[cur]) >= 0 and pt not in vis_pass: vis_pass.add(pt); q.append(pt)
        for nb in m.adj_indices[cur]:
            if (v_occ >> nb) & 1 or (allow_portal and m.tile_type[nb] == TILE_PORTAL) or (m.tile_type[nb] == TILE_WATCHTOWER and m.watchtower_by_idx[nb].buff_kind == BUFF_KIND_SUPPLY):
                if nb not in vis_pass: vis_pass.add(nb); q.append(nb)
            elif (s_p := m.base_challenge_food[nb] - m.supply_challenge_food[nb]) >= cut_s and nb not in seen_high:
                seen_high.add(nb); gains.append((m.post_bagua_challenge_food[nb] - m.both_discount_challenge_food[nb]) if bag else s_p); q.append(nb)
    gains.sort(reverse=True); return sum(gains[:eff_need])

def _state_potential_score(sim: FastSim, bp: _WindowBlueprint, directive: MacroDirective, budget: SearchBudget, wm_table: list[tuple[int, int]], sup_table: list[tuple[int, int, int]], sb_list: list[int], res_list: list[int], c_masks: tuple[int, ...], c_hops: tuple[int, ...]) -> float:
    inv_pct, m, occ = 1.0 / float(PERCENT_BASE), sim.model, sim.occupied_mask
    bag_pen = (float(m.exp_per_level * 2) if directive.forbid_bagua else (float((directive.min_bagua_day - sim.bagua_day) * m.exp_per_level) if (sim.bagua_day is not None and sim.bagua_day < directive.min_bagua_day) else 0.0)) if sim.has_bagua else 0.0
    if sim.season_over: return float(sim.pure_exp) - bag_pen + float(sim.food) * inv_pct * inv_pct - float(sim.total_otm) * inv_pct * inv_pct * inv_pct
    done, f_val, ap_val = occ | sim.trained_mask | sim.traded_mask, bp.food_shadow, bp.ap_shadow
    rem_days, unlocked = max(0, m.season_days - sim.day), [t for t in sim.teams if t.unlocked]
    open_tr_exp = sum(m.resolve_base_exp[t_i] for t_i in m.training_indices if not ((done >> t_i) & 1) and ((bp.selected_mask >> t_i) & 1))
    proj_lv = m.level_for_exp(sim.exp + sum(sim.weekly_pool) + open_tr_exp)
    base_food_pool = float(sim.food + rem_days * m.daily_food_for_level(proj_lv))
    score = float(sim.pure_exp + sum(sim.weekly_pool)) - bag_pen + float(len(sim.weekly_pool)) * inv_pct * inv_pct + base_food_pool * f_val
    open_wm, open_sup, sup_pot_f = [(bon, idx) for bon, idx in wm_table if not ((done >> idx) & 1)], [(s_pre, s_bag, idx) for s_pre, s_bag, idx in sup_table if not ((done >> idx) & 1)], 0.0
    raw_wm_cap = sum(t.buff_remaining(BUFF_KIND_WAR_MERIT) for t in unlocked) + sum(m.watchtower_by_idx[w].charges for w in m.watchtower_indices if not ((occ >> w) & 1) and m.watchtower_by_idx[w].buff_kind == BUFF_KIND_WAR_MERIT)
    rem_wm = _effective_buff_charges(sim, BUFF_KIND_WAR_MERIT, [i for _, i in open_wm[:max(1, raw_wm_cap)]])
    rem_sw = sum(t.buff_remaining(BUFF_KIND_SWIFT) for t in unlocked) + sum(m.watchtower_by_idx[w].charges for w in m.watchtower_indices if not ((occ >> w) & 1) and m.watchtower_by_idx[w].buff_kind == BUFF_KIND_SWIFT)
    open_ap_need = sum(m.ap_cost[u_a] for u_a in res_list if not ((done >> u_a) & 1)) + sum(m.ap_cost[m_i] for m_i in m.merchant_indices if not ((done >> m_i) & 1))
    avail_ap = sum(t.ap for t in unlocked) + len(unlocked) * rem_days * m.daily_action_recovery + rem_sw
    score -= float(max(0, open_ap_need - avail_ap)) * ap_val * inv_pct
    if rem_wm > 0 and open_wm: score += float(sum(bon for bon, _ in open_wm[:rem_wm])) * (1.0 + (0.5 if directive.protect_wm_strict else 0.0))
    if open_sup:
        bag, sup_mult = sim.has_bagua, float(budget.bound_relaxation_passes) if directive.protect_supply_strict else 1.0
        for w in m.watchtower_indices:
            if not ((occ >> w) & 1) and (wt_s := m.watchtower_by_idx[w]).buff_kind == BUFF_KIND_SUPPLY:
                cw_s = [(s_bag if bag else s_pre) for s_pre, s_bag, idx in open_sup if idx != w and m.component_id[idx] == m.component_id[w]]
                use_s = cw_s[:wt_s.charges] if len(cw_s) >= wt_s.charges else [(s_bag if bag else s_pre) for s_pre, s_bag, _ in open_sup[:max(0, wt_s.charges - m.portal_consumes_buff)]]
                sup_pot_f += 0.5 * float(sum(use_s)); score += 0.5 * float(sum(use_s)) * f_val
        for t in unlocked:
            if (q_s := t.buff_remaining(BUFF_KIND_SUPPLY)) > 0:
                tc_id = m.component_id[t.tile_idx]
                c_sup = [(s_bag if bag else s_pre) for s_pre, s_bag, idx in open_sup if m.tile_type[idx] != TILE_WATCHTOWER and m.component_id[idx] == tc_id]
                c_pre = [s_pre for s_pre, _, idx in open_sup if m.tile_type[idx] != TILE_WATCHTOWER and m.component_id[idx] == tc_id]
                ref_s = c_pre if len(c_pre) >= q_s else [s_pre for s_pre, _, _ in open_sup]
                reach_f = _connected_supply_food(m, occ, t.tile_idx, len(c_pre) < q_s, ref_s[min(len(ref_s) - 1, q_s - 1)] if ref_s else 1, min(len(open_sup), q_s), bag)
                cross_q = max(0, q_s - (m.portal_consumes_buff if m.num_components > 1 else 0))
                ideal_f = max(sum(c_sup[:q_s]), sum((s_bag if bag else s_pre) for s_pre, s_bag, _ in open_sup[:min(len(open_sup), cross_q)]))
                sup_pot_f += float(reach_f); score += float(reach_f) * f_val - float(max(0, ideal_f - reach_f)) * f_val * sup_mult
    for wt_i, min_d in directive.tower_min_day:
        if ((occ >> wt_i) & 1) and sim.day < min_d: score -= float((min_d - sim.day) * m.exp_per_level)
    if directive.tower_team_hint and len(unlocked) >= 2:
        pref_set = {tid for _, tid in directive.tower_team_hint}
        for t in unlocked:
            if t.team_id in pref_set and any(t.has_buff(k) for k in (BUFF_KIND_SWIFT, BUFF_KIND_SUPPLY, BUFF_KIND_WAR_MERIT)): score += float(m.move_occupied_food) * f_val
    eff_scrolls = min(rem_days + 1, min(m.max_scrolls, sim.scrolls) + sum(1 for idx in sb_list if not ((occ >> idx) & 1)))
    mv_unocc, mv_occ = (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food) if sim.has_bagua else (m.move_unoccupied_food, m.move_occupied_food)
    best_h = max((c_hops[c_i] for c_i in range(m.num_components) if (c_masks[c_i] & ~occ).bit_count() >= 2), default=2)
    last_f, early_f = float(mv_unocc + best_h * mv_occ), float(mv_unocc) + 0.5 * float(best_h * mv_occ)
    scr_pot_f = (last_f if eff_scrolls >= 1 else 0.0) + float(max(0, eff_scrolls - 1)) * early_f; score += scr_pot_f * f_val
    rem_sel, act_open = bp.selected_mask & ~done, []
    while rem_sel: lsb = rem_sel & -rem_sel; act_open.append(lsb.bit_length() - 1); rem_sel ^= lsb
    if m.num_components > 1:
        open_comps = {m.component_id[u] for u in act_open}
        t_comps = {c_t for t in unlocked if (c_t := m.component_id[t.tile_idx]) in open_comps}
        if len(t_comps) > 1: score += float(len(t_comps) - 1) * float(mv_unocc * (2 if directive.defer_weekly_for_spawn else 1)) * f_val
        if m.track_trial_buffs and len(unlocked) >= 2 and not any(t.has_buff(BUFF_KIND_SUPPLY) or t.has_buff(BUFF_KIND_WAR_MERIT) for t in unlocked):
            for tr_i in m.trial_indices:
                if m.trial_buff_id[tr_i] is not None and not ((done >> tr_i) & 1):
                    c_tr = m.component_id[tr_i]
                    if sum(1 for u_t in m.trial_indices if m.trial_buff_id[u_t] is not None and not ((done >> u_t) & 1) and m.component_id[u_t] == c_tr) > sum(max(0, m.max_trial_buffs_per_team - t.trial_count) for t in unlocked if m.component_id[t.tile_idx] == c_tr):
                        score -= float(m.exp_per_level) - sum(float(mv_unocc) * f_val / float(int(m.portal_dist[t.tile_idx, tr_i]) + 1) for t in unlocked if m.component_id[t.tile_idx] != c_tr); break
    cur_cf = m.camp_food_by_day[min(m.season_days, sim.day)] if sim.day >= 1 else 0
    camp_pot_f = 0.5 * float(sum(max(0, cur_cf - mv_unocc - m.base_challenge_food[c_i]) for c_i in m.camp_indices if not ((occ >> c_i) & 1)))
    score += camp_pot_f * f_val
    rem_f, disc_k, knap = base_food_pool + sup_pot_f + camp_pot_f + scr_pot_f, 1.0 - inv_pct, []
    for u_r in res_list:
        if not ((done >> u_r) & 1):
            tt_r = m.tile_type[u_r]
            c_r = float((0 if (tt_r == TILE_TRAINING and ((occ >> u_r) & 1)) else mv_unocc) + (0 if tt_r == TILE_TRAINING else (m.post_bagua_challenge_food[u_r] if sim.has_bagua else m.base_challenge_food[u_r])))
            if (surp_r := (float(m.resolve_base_exp[u_r]) - c_r * f_val) * disc_k) > 0.0:
                if c_r <= 0.0: score += surp_r
                else: knap.append((surp_r / c_r, c_r, surp_r))
    knap.sort(reverse=True)
    for _, c_r, surp_r in knap:
        if rem_f <= 0.0: break
        score += min(1.0, rem_f / c_r) * surp_r; rem_f -= c_r
    if not directive.forbid_bagua and bp.use_bagua and m.bagua_required_count > 0:
        b_unit = float(rem_days * max(1, m.move_unoccupied_food - m.bagua_move_unoccupied_food)) * f_val / float(m.bagua_required_count)
        if sim.has_bagua: score += b_unit * float(m.bagua_required_count)
        else:
            cap_b = max(0, m.bagua_required_count - (1 if sim.day < directive.min_bagua_day else 0))
            have_b = min(sim.bagua_mask.bit_count(), cap_b); score += float(have_b) * b_unit
            if have_b < cap_b and unlocked and (miss_u := [u for u in m.bagua_indices if m.bagua_bit[u] and not (sim.bagua_mask & m.bagua_bit[u])]) and 0 <= (d_bg := min(int(m.portal_dist[t.tile_idx, u]) for t in unlocked for u in miss_u)) < m.unreachable_hops:
                score += b_unit / float(d_bg + 1)
    k_frac = (1.0 if sim.has_konoha else (float(sim.konoha_mask.bit_count()) / float(max(1, m.konoha_required_count)))) if m.konoha_required_count > 0 else 0.0
    if directive.prioritize_konoha and m.konoha_required_count > 0:
        m_pool = float(max(1, sum(1 for idx in m.merchant_indices if not ((done >> idx) & 1))) * m.exp_per_level * 2)
        score += k_frac * (float(rem_days + 1) / float(max(1, m.season_days)) if not sim.has_konoha else 1.0) * m_pool
    if (uncap_m := sum(1 for idx in m.merchant_indices if not ((done >> idx) & 1))) > 0 and m.merchant_price > 0:
        avg_me = float(sum(m.resolve_base_exp[idx] for idx in m.merchant_indices)) / float(max(1, len(m.merchant_indices)))
        est_p_base = (max(m.patrol_points) if m.patrol_points else 0) * m.patrol_count_for_level(sim.level)
        konoha_bonus_tot = ((est_p_base * m.konoha_patrol_bonus_percent) // PERCENT_BASE) * (rem_days + sim.daily_patrol_flags)
        score += (min(float(uncap_m * m.merchant_price), float(sim.conquest_points) + float(konoha_bonus_tot) * k_frac) / float(m.merchant_price)) * avg_me
    if m.track_trial_buffs:
        rem_tr = sum(1 for u in m.trial_indices if m.trial_buff_id[u] is not None and not ((occ >> u) & 1))
        tr_w = 0.5 if (directive.balance_trials_across_teams or rem_tr + sum(t.trial_count for t in unlocked) > m.max_trial_buffs_per_team) else (inv_pct * inv_pct)
        score -= float(sum(t.trial_count * t.trial_count for t in unlocked)) * tr_w
    for grp in directive.blocked_portal_groups:
        if (sim.activated_portal_mask >> grp) & 1: score -= float(m.exp_per_level)
    score += float((done & bp.selected_mask).bit_count()) * 0.5 + float((sim.activated_portal_mask & bp.active_portal_mask).bit_count()) * inv_pct * 2.0
    if act_open and unlocked:
        for t in unlocked:
            if 0 <= (df_t := min(int(m.portal_dist[t.tile_idx, u]) for u in act_open)) < m.unreachable_hops: score += float(mv_unocc) * f_val / float(df_t + 1)
    if (bp.use_bagua and sim.has_bagua and (bp.bagua_target_day is None or sim.day >= bp.bagua_target_day)) or ((not bp.use_bagua or directive.forbid_bagua) and not sim.has_bagua): score += 1.0
    return score - float(sim.total_otm) * inv_pct * inv_pct

def _select_diverse_beam(scored: list[tuple[float, FastSim]], beam_width: int, special_mask: int) -> list[FastSim]:
    if len(scored) <= beam_width: return [s for _, s in scored]
    ord_i = sorted(range(len(scored)), key=lambda i: (scored[i][0], scored[i][1].pure_exp, scored[i][1].food, -scored[i][1].total_otm, -i), reverse=True)
    elite_cnt = max(1, beam_width // 2); chosen = [scored[i][1] for i in ord_i[:elite_cnt]]
    chosen_ids, buckets, order = {id(s) for s in chosen}, {}, []
    for idx_s in ord_i[elite_cnt:]:
        s, m_s, buff_q, pos_sig = scored[idx_s][1], scored[idx_s][1].model, 0, []
        for t in s.teams:
            if t.unlocked: pos_sig.append(-t.tile_idx - 1 if m_s.tile_type[t.tile_idx] == TILE_PORTAL else m_s.component_id[t.tile_idx]); buff_q += t.buff_remaining(BUFF_KIND_SUPPLY) + t.buff_remaining(BUFF_KIND_WAR_MERIT)
        key = (tuple(pos_sig), s.scrolls, s.has_bagua, s.konoha_mask, s.activated_portal_mask, s.occupied_mask & special_mask, buff_q)
        if key not in buckets: buckets[key] = deque(); order.append(key)
        buckets[key].append(s)
    while len(chosen) < beam_width and order:
        nxt_order = []
        for key in order:
            q = buckets[key]
            while q and id(q[0]) in chosen_ids: q.popleft()
            if q and len(chosen) < beam_width: cand = q.popleft(); chosen.append(cand); chosen_ids.add(id(cand))
            if q: nxt_order.append(key)
        order = nxt_order
    return chosen

def _crosses_team_unlock(m: SeasonModel, old_lv: int, new_lv: int) -> bool: return new_lv > old_lv and any(old_lv < ulv <= new_lv for _, ulv in m.team_unlock_levels)
def _distinct_team_anchors(sim: FastSim) -> list[int]:
    m, seen, out = sim.model, set(), []
    for t in sorted((t for t in sim.teams if t.unlocked), key=lambda t: (-int(m.hex_dist[m.start_idx, t.tile_idx]), t.team_id)):
        if t.tile_idx not in seen: seen.add(t.tile_idx); out.append(t.team_id)
    return out

def _expand_portal_chains(sim: FastSim, tid: int, walks: dict[int, tuple[int, str]], flies: set[int], max_hops: int) -> list[FastSim]:
    m, team = sim.model, sim.teams[tid]
    if not m.portal_pairs or team.ap < m.portal_action_cost or max_hops < 1: return []
    out, seen_exit, pq, seq = [], {}, [], 0
    if m.tile_type[team.tile_idx] == TILE_PORTAL and (c0 := sim.clone()).step_portal(tid):
        ex = c0.teams[tid].tile_idx; seen_exit[ex] = 0; out.append(c0); heapq.heappush(pq, (0, 1, seq, c0)); seq += 1
    for dest, (w_cost, w_fam) in walks.items():
        if m.tile_type[dest] == TILE_PORTAL and (cw := sim.clone()).step_walk(tid, dest, family=w_fam) and cw.step_portal(tid):
            ex = cw.teams[tid].tile_idx; out.append(cw)
            if ex not in seen_exit or w_cost < seen_exit[ex]: seen_exit[ex] = w_cost; heapq.heappush(pq, (w_cost, 1, seq, cw)); seq += 1
    for dest in flies:
        if m.tile_type[dest] == TILE_PORTAL and (cs := sim.clone()).step_scroll(tid, dest) and cs.step_portal(tid):
            ex = cs.teams[tid].tile_idx; out.append(cs)
            if ex not in seen_exit: seen_exit[ex] = 0; heapq.heappush(pq, (0, 1, seq, cs)); seq += 1
    while pq and len(m.portal_pairs) > 1:
        f_spent, hops, _, st = heapq.heappop(pq); cur = st.teams[tid].tile_idx
        if hops >= max_hops or f_spent > seen_exit.get(cur, f_spent) or st.teams[tid].ap < m.portal_action_cost: continue
        st_occ, reach = st.occupied_mask, st.owned_bfs(cur)
        c_unocc, c_occ = (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food) if st.has_bagua else (m.move_unoccupied_food, m.move_occupied_food)
        for p_ent in (ep for pair in m.portal_pairs for ep in pair if ep != cur):
            if (st_occ >> p_ent) & 1:
                if (steps := reach.get(p_ent, 0)) < 1: continue
                step_f, fam = c_occ * steps, "OWN_TERRITORY_MOVE"
            elif ((st_occ >> cur) & 1) and p_ent in m.adj_indices[cur]: step_f, fam = c_unocc, "CONTINUOUS_EXPANSION"
            else:
                if (best_s := min((reach[nb] for nb in m.adj_indices[p_ent] if reach.get(nb, 0) >= 1), default=0)) < 1: continue
                step_f, fam = c_occ * best_s + c_unocc, "OWN_TERRITORY_MOVE"
            ex_cand, nxt_f = m.portal_partner_idx[p_ent], f_spent + step_f
            if st.food >= step_f and (ex_cand not in seen_exit or nxt_f < seen_exit[ex_cand]) and (cn := st.clone()).step_walk(tid, p_ent, family=fam) and cn.step_portal(tid):
                seen_exit[ex_cand] = nxt_f; out.append(cn); heapq.heappush(pq, (nxt_f, hops + 1, seq, cn)); seq += 1
    return out

def _expand_intraday_step(sim: FastSim, active_list: list[int], active_mask: int, max_hops: int, deadline: float) -> list[FastSim]:
    m, occ, children = sim.model, sim.occupied_mask, []
    unlocked, anchors = [t for t in sim.teams if t.unlocked], _distinct_team_anchors(sim)
    if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        rem_buy = m.purchase_exp - sim.purchased_exp
        for tid in anchors:
            if (cf := sim.clone()).buy_level(tid, rem_buy): children.append(cf)
            for _, ulv in m.team_unlock_levels:
                if sim.level < ulv and 0 < (chunk := ((max(PERCENT_BASE, m.exp_for_level(ulv) - sim.exp) + PERCENT_BASE - 1) // PERCENT_BASE) * PERCENT_BASE) < rem_buy and (cp_s := sim.clone()).buy_level(tid, chunk): children.append(cp_s)
    if sim.weekly_pool:
        for amt in sorted(set(sim.weekly_pool)):
            for tid in (anchors if _crosses_team_unlock(m, sim.level, m.level_for_exp(sim.exp + amt)) else [sim.current_team_id]):
                cw = sim.clone(); cw.select_team(tid)
                if cw.claim_weekly(amt): children.append(cw)
        if _crosses_team_unlock(m, sim.level, m.level_for_exp(sim.exp + sum(sim.weekly_pool))):
            nxt_ulv = next(ulv for _, ulv in m.team_unlock_levels if ulv > sim.level)
            for rev in (True, False):
                for tid in anchors:
                    cw = sim.clone(); cw.select_team(tid)
                    for amt in sorted(cw.weekly_pool, reverse=rev):
                        cw.claim_weekly(amt)
                        if cw.level >= nxt_ulv: break
                    if cw.level >= nxt_ulv: children.append(cw)
    if sim.daily_patrol_flags > 0 or sim.patrol_flags > 0:
        if (cp_one := sim.clone()).patrol(): children.append(cp_one)
        if sim.conquest_points < m.merchant_price:
            cp_all = sim.clone()
            while cp_all.conquest_points < m.merchant_price and cp_all.patrol(): pass
            if cp_all.conquest_points >= m.merchant_price: children.append(cp_all)
    has_zero_ap_open = any(m.ap_cost[u] == 0 and _tile_is_actionable(sim, u) for u in active_list)
    c_unocc, c_occ = (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food) if sim.has_bagua else (m.move_unoccupied_food, m.move_occupied_food)
    for team in unlocked:
        has_ap = ((team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0) if (m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT)) else (team.ap > 0)
        can_hop = bool(m.portal_pairs) and (has_ap if m.portal_action_cost > 0 else (team.ap >= m.portal_action_cost))
        tid, cur_i = team.team_id, team.tile_idx
        if sim.can_resolve_current_tile(tid) and (cr := sim.clone()).resolve_current_tile(tid): children.append(cr)
        if not (has_ap or has_zero_ap_open or can_hop) or (sim.food < c_unocc and sim.scrolls == 0 and not (can_hop and (sim.food >= c_occ or m.tile_type[cur_i] == TILE_PORTAL))): continue
        walks, flies = sim.reachable_walk_moves(tid), (set(sim.legal_flying_targets(tid)) if sim.scrolls > 0 else set())
        if can_hop: children.extend(_expand_portal_chains(sim, tid, walks, flies, max_hops))
        cands = canonicalize_leaf_order(m, occ, [i for i in (set(walks) | flies) if ((active_mask >> i) & 1) and m.tile_type[i] != TILE_PORTAL])
        cands.sort(key=lambda d: 0 if (d in walks and walks[d][1] == "CONTINUOUS_EXPANSION") else (1 if d in flies else 2))
        t_added = False
        for dest in cands:
            if t_added and time.perf_counter() >= deadline: break
            if not _team_can_admit(m, team, dest) or not _tile_is_actionable(sim, dest): continue
            tt = m.tile_type[dest]
            ch_c = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=team.has_buff(BUFF_KIND_SUPPLY))
            if dest in walks and sim.food >= walks[dest][0] + ch_c and (cw := sim.clone()).step_walk(tid, dest, family=walks[dest][1]) and cw.resolve_current_tile(tid): children.append(cw); t_added = True
            if dest in flies and sim.food >= ch_c and (cs := sim.clone()).step_scroll(tid, dest) and cs.resolve_current_tile(tid): children.append(cs); t_added = True
    return children

def _close_day_variants(sim: FastSim) -> list[FastSim]:
    m, base = sim.model, sim.clone()
    if base.day == 1 and base.purchased_exp < m.purchase_exp:
        rem_b = m.purchase_exp - base.purchased_exp
        cand_tids = (*_distinct_team_anchors(base), *(t.team_id for t in base.teams if t.unlocked))
        if not any(base.buy_level(tid_b, rem_b) for tid_b in cand_tids): return []
    pre: list[FastSim] = []
    if not base.weekly_pool: pre.append(base)
    elif (base.day >= m.season_days) or ((base.day + 1) in m.weekly_refresh_days):
        if _crosses_team_unlock(m, base.level, m.level_for_exp(base.exp + sum(base.weekly_pool))):
            for tid in _distinct_team_anchors(base):
                ca = base.clone(); ca.select_team(tid)
                for amt in list(ca.weekly_pool): ca.claim_weekly(amt)
                pre.append(ca)
        else:
            for amt in list(base.weekly_pool): base.claim_weekly(amt)
            pre.append(base)
    else:
        nall = m.level_for_exp(base.exp + sum(base.weekly_pool))
        crosses_ul = _crosses_team_unlock(m, base.level, nall)
        gains_tier = (m.daily_food_for_level(nall) > m.daily_food_for_level(base.level)) or (m.patrol_count_for_level(nall) > m.patrol_count_for_level(base.level))
        pre.append(base.clone())
        if not crosses_ul and gains_tier:
            cs, target_df, target_pc = base.clone(), m.daily_food_for_level(nall), m.patrol_count_for_level(nall)
            for amt in sorted(cs.weekly_pool):
                cs.claim_weekly(amt)
                if m.daily_food_for_level(cs.level) >= target_df and m.patrol_count_for_level(cs.level) >= target_pc: break
            pre.append(cs)
        elif crosses_ul:
            cs = base.clone()
            for amt in sorted(cs.weekly_pool):
                if not _crosses_team_unlock(m, cs.level, m.level_for_exp(cs.exp + amt)): cs.claim_weekly(amt)
            if cs.weekly_pool != base.weekly_pool and (m.daily_food_for_level(cs.level) > m.daily_food_for_level(base.level) or m.patrol_count_for_level(cs.level) > m.patrol_count_for_level(base.level)): pre.append(cs)
            for tid in _distinct_team_anchors(base):
                cu = base.clone(); cu.select_team(tid)
                for amt in sorted(cu.weekly_pool, reverse=True):
                    cu.claim_weekly(amt)
                    if m.daily_food_for_level(cu.level) == m.daily_food_for_level(nall) and not _crosses_team_unlock(m, cu.level, nall): break
                pre.append(cu)
    out: list[FastSim] = []
    for st in pre:
        if st.daily_patrol_flags > 0: st.patrol()
        if st.end_day(): out.append(st)
    return out

def expand_window_actions(sim: FastSim, budget: SearchBudget) -> list[FastSim]:
    """Public soft-priced action expander executing the identical window beam expansion path."""
    if sim.season_over: return []
    m, directive = sim.model, MacroDirective()
    active_list, active_mask = _select_active_neighborhood(sim, set(), budget, None, directive)
    wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops, spec_mask = _precompute_window_potentials(m, active_list)
    bp = _WindowBlueprint(active_mask, {}, sim.has_bagua, sim.bagua_day, sim.activated_portal_mask, 0, 0, 1.0, float(m.exp_per_level))
    max_hops = max(2, min(len(m.portal_pairs), budget.max_revisit_copies_per_tile)) if m.portal_pairs else 1
    raw = _expand_intraday_step(sim, active_list, active_mask, max_hops, time.perf_counter() + budget.subproblem_seconds) + _close_day_variants(sim)
    scored = [(_state_potential_score(c, bp, directive, budget, wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops), c) for c in raw]
    return _select_diverse_beam(scored, max(2, budget.tail_beam_width * budget.max_revisit_copies_per_tile), spec_mask)

def _rebase_suffix_onto_sim(sim_mid: FastSim, suffix_events: list[tuple[int, int, int, str]], directive: MacroDirective | None = None, lookahead: int = 0, deadline: float | None = None) -> FastSim:
    sim, m, pdist, act_d = sim_mid.clone(), sim_mid.model, sim_mid.model.portal_dist, directive or MacroDirective()
    pending = deque(idx for _, _, idx, _ in suffix_events if _tile_is_actionable(sim, idx))
    bag_by_bit = {b_bit: [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit] for b_bit in m.bagua_badge_bits_by_id.values()}
    kon_by_bit = {k_bit: [u for u in m.konoha_indices if m.konoha_bit[u] == k_bit] for k_bit in m.konoha_badge_bits_by_id.values()}
    key_targets, tower_min, camp_max, fast_tail = (*m.camp_indices, *m.watchtower_indices, *m.training_indices, *m.boss_indices), dict(act_d.tower_min_day), dict(act_d.camp_max_day), False
    def _eval_cand(team: FastTeam, dest: int, w_cost: int, *, used_scroll: bool = False) -> float | None:
        tt = m.tile_type[dest]
        if tt == TILE_PORTAL or not _tile_is_actionable(sim, dest) or not _team_can_admit(m, team, dest): return None
        if (tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price) or (tt == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[dest] is not None and team.trial_count >= m.max_trial_buffs_per_team): return None
        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=team.has_buff(BUFF_KIND_SUPPLY))
        if sim.food < w_cost + ch: return None
        val = float(m.resolve_exp(dest, has_war_merit=team.has_buff(BUFF_KIND_WAR_MERIT)) + (m.camp_food_by_day[sim.day] * 2 if tt == TILE_CAMP else 0))
        if tt == TILE_WATCHTOWER and sim.day < tower_min.get(dest, 1): val -= float(m.exp_per_level)
        if tt == TILE_CAMP and sim.day > camp_max.get(dest, m.season_days): val -= float(m.exp_per_level)
        if act_d.protect_wm_strict and team.has_buff(BUFF_KIND_WAR_MERIT) and m.resolve_wm_bonus_exp[dest] == 0: val -= float(m.exp_per_level) * 0.5
        if act_d.protect_supply_strict and team.has_buff(BUFF_KIND_SUPPLY) and ch == 0: val -= float(m.exp_per_level) * 0.5
        if act_d.balance_trials_across_teams and tt == TILE_TRIAL and m.trial_buff_id[dest] is not None: val -= float(team.trial_count * m.move_occupied_food)
        if not sim.has_bagua and m.bagua_required_count > 0:
            completes_b = bool(m.bagua_bit[dest] and not (sim.bagua_mask & m.bagua_bit[dest]) and (sim.bagua_mask | m.bagua_bit[dest]).bit_count() >= m.bagua_required_count)
            if completes_b and (act_d.forbid_bagua or sim.day < act_d.min_bagua_day): val -= float(m.exp_per_level * 2)
            elif not act_d.forbid_bagua and (sim.day >= act_d.min_bagua_day or sim.bagua_mask.bit_count() + 1 < m.bagua_required_count):
                for b_bit, c_list in bag_by_bit.items():
                    if not (sim.bagua_mask & b_bit) and c_list and 0 <= (d_b := min(int(pdist[dest, c_u]) for c_u in c_list)) < m.unreachable_hops: val += float(m.exp_per_level * PERCENT_BASE) / float((d_b + 1) * (d_b + 1))
        if not sim.has_konoha:
            k_mult = 2.0 if act_d.prioritize_konoha else 1.0
            for k_bit, c_list in kon_by_bit.items():
                if not (sim.konoha_mask & k_bit) and c_list and 0 <= (d_k := min(int(pdist[dest, c_u]) for c_u in c_list)) < m.unreachable_hops: val += float(m.exp_per_level) * k_mult / float(d_k + 1)
        best_k = 0.0
        for kv in open_kv:
            if 0 <= (d_k := int(pdist[dest, kv])) < m.unreachable_hops:
                w_kv = float(m.camp_food_by_day[sim.day] * 2 if m.tile_type[kv] == TILE_CAMP else (m.exp_per_level * 2 if m.tile_type[kv] in (TILE_WATCHTOWER, TILE_TRAINING) else m.resolve_base_exp[kv]))
                if (gk := w_kv / float(d_k + 1)) > best_k: best_k = gk
        opp_f = float((m.bagua_move_unoccupied_food + m.bagua_move_occupied_food) if sim.has_bagua else (m.move_unoccupied_food + m.move_occupied_food)) if used_scroll else 0.0
        return (val + best_k) / max(1.0, float(w_cost + ch) + opp_f)
    open_kv = [kv for kv in key_targets if _tile_is_actionable(sim, kv)]
    while not sim.season_over:
        if not fast_tail and deadline is not None and time.perf_counter() >= deadline: fast_tail = True
        open_kv = [kv for kv in open_kv if _tile_is_actionable(sim, kv)]
        if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
            rem_b = m.purchase_exp - sim.purchased_exp; any(sim.buy_level(t.team_id, rem_b) for t in sim.teams if t.unlocked)
        progressed = True
        while progressed:
            if not fast_tail and deadline is not None and time.perf_counter() >= deadline: fast_tail = True
            progressed = False
            while pending and not _tile_is_actionable(sim, pending[0]): pending.popleft()
            if (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0) and sim.conquest_points < m.merchant_price: sim.patrol()
            unocc_f, c_occ = (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food) if sim.has_bagua else (m.move_unoccupied_food, m.move_occupied_food)
            for team in sim.teams:
                if not team.unlocked: continue
                tid, cur_i = team.team_id, team.tile_idx
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid): progressed = True; continue
                has_ap = ((team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0) if (m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT)) else (team.ap > 0)
                if (not has_ap and sim.conquest_points < m.merchant_price and all((sim.trained_mask >> u) & 1 for u in m.training_indices)) or (sim.food < unocc_f and sim.scrolls == 0 and not (m.portal_pairs and (sim.food >= c_occ or m.tile_type[cur_i] == TILE_PORTAL))): continue
                if (fast_tail or (sim.scrolls == 0 and not pending)) and (sim.occupied_mask >> cur_i) & 1:
                    p_adj = sorted(((m.exp_per_level if m.portal_group_idx[nb] in act_d.blocked_portal_groups else 0, nb) for nb in m.adj_indices[cur_i] if m.tile_type[nb] == TILE_PORTAL and not ((sim.activated_portal_mask >> m.portal_group_idx[nb]) & 1)))
                    if p_adj and team.ap >= m.portal_action_cost and sim.food >= unocc_f and sim.step_walk(tid, p_adj[0][1]) and sim.step_portal(tid): progressed = True; continue
                    best_adj: tuple[float, int] | None = None
                    for nb in m.adj_indices[cur_i]:
                        if not ((sim.occupied_mask >> nb) & 1) and (sc_a := _eval_cand(team, nb, unocc_f)) is not None and (best_adj is None or sc_a > best_adj[0]): best_adj = (sc_a, nb)
                    if best_adj is not None and sim.step_walk(tid, best_adj[1]) and sim.resolve_current_tile(tid): progressed = True; continue
                walks, flies = sim.reachable_walk_moves(tid), (set(sim.legal_flying_targets(tid)) if (sim.scrolls > 0 and not fast_tail) else set())
                chosen, use_fly = None, False
                if not fast_tail:
                    for _, p_i in zip(range(lookahead if lookahead > 0 else len(pending)), pending):
                        sc_pw, sc_pf = (_eval_cand(team, p_i, walks[p_i][0]) if p_i in walks else None), (_eval_cand(team, p_i, 0, used_scroll=True) if p_i in flies else None)
                        if sc_pw is not None or sc_pf is not None: use_fly = sc_pf is not None and (sc_pw is None or sc_pf > sc_pw); chosen = p_i; break
                if chosen is None:
                    unact_p = sorted(((walks[d][0] + (m.exp_per_level if m.portal_group_idx[d] in act_d.blocked_portal_groups else 0), d) for d in walks if m.tile_type[d] == TILE_PORTAL and not ((sim.activated_portal_mask >> m.portal_group_idx[d]) & 1) and sim.food >= walks[d][0]))
                    if unact_p and team.ap >= m.portal_action_cost and sim.step_walk(tid, unact_p[0][1]) and sim.step_portal(tid): progressed = True; continue
                    best_p: tuple[float, int, bool] | None = None
                    for dest in (walks.keys() if fast_tail else canonicalize_leaf_order(m, sim.occupied_mask, set(walks) | flies)):
                        sc_w, sc_f = (_eval_cand(team, dest, walks[dest][0]) if dest in walks else None), (_eval_cand(team, dest, 0, used_scroll=True) if dest in flies else None)
                        if sc_w is not None and (best_p is None or sc_w > best_p[0]): best_p = (sc_w, dest, False)
                        if sc_f is not None and (best_p is None or sc_f > best_p[0]): best_p = (sc_f, dest, True)
                    if best_p is not None: chosen, use_fly = best_p[1], best_p[2]
                if chosen is not None and (sim.step_scroll(tid, chosen) if use_fly else sim.step_walk(tid, chosen)) and sim.resolve_current_tile(tid): progressed = True
                elif m.portal_pairs and team.ap >= m.portal_action_cost:
                    open_by_c: dict[int, list[int]] = {}
                    for u_i in range(m.num_tiles):
                        if _tile_is_actionable(sim, u_i) and m.tile_type[u_i] != TILE_PORTAL: open_by_c.setdefault(m.component_id[u_i], []).append(u_i)
                    need_c = {c_k: gs for c_k, gs in open_by_c.items() if len(gs) > 2 or (m.track_trial_buffs and sum(1 for g_u in gs if m.tile_type[g_u] == TILE_TRIAL and m.trial_buff_id[g_u] is not None) > sum(max(0, m.max_trial_buffs_per_team - ot.trial_count) for ot in sim.teams if ot.unlocked and ot.team_id != tid and m.component_id[ot.tile_idx] == c_k)) or not any(ot.unlocked and ot.team_id != tid and m.component_id[ot.tile_idx] == c_k and (not team.has_buff(BUFF_KIND_WAR_MERIT) or ot.has_buff(BUFF_KIND_WAR_MERIT)) for ot in sim.teams)}
                    if need_c and m.component_id[cur_i] not in open_by_c:
                        hops = _expand_portal_chains(sim, tid, walks, set(), 2 if fast_tail else max(2, len(m.portal_pairs)))
                        ranked_h = sorted(((min(int(m.hex_dist[cs.teams[tid].tile_idx, g_u]) for g_u in c_goals), -cs.food, idx_h, cs) for idx_h, cs in enumerate(hops) if (c_goals := need_c.get(m.component_id[cs.teams[tid].tile_idx]))))
                        if ranked_h: _, _, _, sim = ranked_h[0]; progressed = True
        if sim.weekly_pool:
            nall = m.level_for_exp(sim.exp + sum(sim.weekly_pool))
            if (sim.day >= m.season_days) or ((sim.day + 1) in m.weekly_refresh_days) or _crosses_team_unlock(m, sim.level, nall) or (m.daily_food_for_level(nall) > m.daily_food_for_level(sim.level)):
                if anchors := _distinct_team_anchors(sim): sim.select_team(anchors[0])
                for amt in sorted(sim.weekly_pool): sim.claim_weekly(amt)
        if sim.daily_patrol_flags > 0: sim.patrol()
        sim.end_day()
    return sim

def _beam_decode_window(sim_prefix: FastSim, active_list: list[int], active_mask: int, bp: _WindowBlueprint, directive: MacroDirective, budget: SearchBudget, eff_day_end: int, known_best_exp: int, deadline: float, win_ev: set[int] | None = None, focus_indices: set[int] | None = None) -> list[FastSim]:
    m, beam_w, dom = sim_prefix.model, max(2, budget.tail_beam_width), DominanceTable(budget)
    inner_w, rolling_map = max(2, beam_w // 2), m.num_tiles > budget.subproblem_max_tiles
    max_hops = max(2, min(len(m.portal_pairs), budget.max_revisit_copies_per_tile)) if m.portal_pairs else 1
    wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops, spec_mask = _precompute_window_potentials(m, active_list)
    is_full_tail, mid_day, day_beam = (eff_day_end >= m.season_days and not rolling_map), (sim_prefix.day + eff_day_end) // 2, [sim_prefix.clone()]
    for cur_day in range(sim_prefix.day, eff_day_end + 1):
        if cur_day > sim_prefix.day and time.perf_counter() >= deadline: break
        if rolling_map and cur_day > sim_prefix.day and day_beam:
            seeds = {t.tile_idx for s in day_beam for t in s.teams if t.unlocked}
            active_list, active_mask = _select_active_neighborhood(day_beam[0], win_ev or set(), budget, focus_indices, directive, seeds)
            wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops, spec_mask = _precompute_window_potentials(m, active_list)
        rem_days_w = max(1, (eff_day_end - cur_day + 1) if rolling_map else ((eff_day_end - cur_day + 1) // max(2, budget.bound_relaxation_passes)))
        day_dl = time.perf_counter() + max(0.0, deadline - time.perf_counter()) / float(rem_days_w)
        next_day_scored, cur_layer, expanded = [], [s for s in day_beam if s.day == cur_day], False
        while cur_layer:
            for p_idx, st in enumerate(cur_layer):
                if p_idx >= 2 and time.perf_counter() >= deadline: break
                for closed in _close_day_variants(st):
                    if not dom.is_dominated_or_insert(closed): next_day_scored.append((_state_potential_score(closed, bp, directive, budget, wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops), closed))
            if next_day_scored and time.perf_counter() >= deadline: break
            nxt_layer_scored: list[tuple[float, FastSim]] = []
            for p_idx, st in enumerate(cur_layer):
                if (p_idx >= 1 and time.perf_counter() >= deadline) or (p_idx >= 2 and time.perf_counter() >= day_dl): break
                for child in _expand_intraday_step(st, active_list, active_mask, max_hops, deadline):
                    if not dom.is_dominated_or_insert(child): nxt_layer_scored.append((_state_potential_score(child, bp, directive, budget, wm_tbl, sup_tbl, sb_list, res_list, c_masks, c_hops), child))
            if not nxt_layer_scored: break
            cur_w = 2 if time.perf_counter() >= deadline else (inner_w if (expanded or time.perf_counter() >= day_dl) else beam_w)
            cur_layer = _select_diverse_beam(nxt_layer_scored, cur_w, spec_mask); expanded = True
        if not next_day_scored: break
        chosen_day = _select_diverse_beam(next_day_scored, 2 if time.perf_counter() >= deadline else beam_w, spec_mask)
        if is_full_tail and known_best_exp > 0 and cur_day > mid_day:
            if not (chosen_day := [s for s in chosen_day if admissible_upper_bound(s, budget) >= known_best_exp]): return []
        day_beam = chosen_day
    return day_beam

def solve_coupled_window(sim_prefix: FastSim, incumbent: RouteCandidate, budget: SearchBudget, *, day_start: int, day_end: int, focus_indices: set[int] | None = None, seed: int = 0, directive: MacroDirective | None = None) -> RouteCandidate | None:
    """Jointly optimize `[day_start, eff_day_end]` over a connected active neighborhood."""
    m, win_deadline = sim_prefix.model, time.perf_counter() + budget.subproblem_seconds
    d_start = max(1, min(int(day_start), m.season_days))
    eff_day_end = min(m.season_days, min(int(day_end), d_start + budget.subproblem_max_days - 1))
    if d_start > eff_day_end: return None
    act_dir = directive or MacroDirective()
    prefix = sim_prefix.clone() if sim_prefix.day == d_start else replay_route_lines(m, incumbent.lines, stop_before_day=d_start)
    all_ev = extract_route_resolutions(m, incumbent.lines)
    win_ev = {idx for dy, _, idx, _ in all_ev if d_start <= dy <= eff_day_end}
    active_list, active_mask = _select_active_neighborhood(prefix, win_ev, budget, focus_indices, act_dir)
    if not active_list: return None
    suf_ev, rem_half = [(dy, tid, idx, k) for dy, tid, idx, k in all_ev if dy > eff_day_end], max(1.0 / PERCENT_BASE, (win_deadline - time.perf_counter()) * 0.5)
    bp = _solve_window_blueprint(prefix, active_list, active_mask, budget, d_start, eff_day_end, act_dir, random.Random(seed), max(1.0 / PERCENT_BASE, rem_half * 0.5))
    rem_after_bp = max(1.0 / PERCENT_BASE, win_deadline - time.perf_counter())
    beam_deadline = time.perf_counter() + (rem_after_bp * 0.5 if (eff_day_end < m.season_days or m.num_tiles > budget.subproblem_max_tiles) else max(1.0 / PERCENT_BASE, rem_after_bp - 2.0 / PERCENT_BASE))
    known_exp = incumbent.pure_exp if (eff_day_end >= m.season_days and m.num_tiles <= budget.subproblem_max_tiles) else 0
    if not (end_states := _beam_decode_window(prefix, active_list, active_mask, bp, act_dir, budget, eff_day_end, known_exp, beam_deadline, win_ev, focus_indices)): return None
    best_cand: RouteCandidate | None = None
    for i_st, st in enumerate(end_states):
        if i_st >= 1 and best_cand is not None and time.perf_counter() >= win_deadline: break
        full_sim = st if st.season_over else _rebase_suffix_onto_sim(st, suf_ev, act_dir, budget.tail_beam_width, win_deadline)
        if not full_sim.season_over: full_sim.close_season()
        if full_sim.purchased_exp == m.purchase_exp and ((cand := full_sim.to_candidate(tag=f"win_{d_start}_{eff_day_end}")) is not None) and (best_cand is None or cand.rank_key > best_cand.rank_key): best_cand = cand
    return best_cand

def polish_endgame_residue(model: SeasonModel, candidate: RouteCandidate, budget: SearchBudget, *, seed: int = 0) -> RouteCandidate:
    """Exact end-of-season residue optimizer maximizing `(pure_exp, food_left, -total_otm)`."""
    pol_end, base_sim = time.perf_counter() + budget.total_seconds, replay_route_lines(model, candidate.lines)
    if not base_sim.season_over: base_sim.close_season()
    best, short_w = base_sim.to_candidate(tag=candidate.tag), max(2, min(budget.subproblem_max_days // 2, budget.bound_relaxation_passes * 2))
    if best.food_left >= model.move_unoccupied_food * 2:
        stall_d = max(1, min(model.season_days - 1, max((dy for dy, _, _, _ in extract_route_resolutions(model, best.lines)), default=1)))
        reb = _rebase_suffix_onto_sim(replay_route_lines(model, best.lines, stop_before_day=stall_d), [], None, budget.tail_beam_width, pol_end)
        if reb.purchased_exp == model.purchase_exp and (rc := reb.to_candidate(tag="polish")).rank_key > best.rank_key: best = rc
    for i_s, d_start in enumerate(sorted({max(1, model.season_days - short_w + 1), max(1, model.season_days - max(2, budget.subproblem_max_days // 2) + 1)}, reverse=True)):
        if (rem_p := pol_end - time.perf_counter()) <= 1.0 / float(PERCENT_BASE): break
        prefix = replay_route_lines(model, best.lines, stop_before_day=d_start)
        focus = {t_i for t_i in (*model.training_indices, *model.merchant_indices, *model.watchtower_indices, *model.boss_indices, *model.camp_indices) if _tile_is_actionable(prefix, t_i)}
        sub_b = replace(budget, total_seconds=rem_p, subproblem_seconds=min(budget.subproblem_seconds, rem_p * 0.5 if i_s == 0 else rem_p))
        if (imp := solve_coupled_window(prefix, best, sub_b, day_start=d_start, day_end=model.season_days, focus_indices=focus, seed=seed + i_s)) is not None and imp.rank_key > best.rank_key: best = replace(imp, tag="polish")
    return best

__all__ = ["MacroDirective", "expand_window_actions", "extract_route_resolutions", "solve_coupled_window", "polish_endgame_residue"]
