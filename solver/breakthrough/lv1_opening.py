"""Map-agnostic Lv1 (0-Buy) Cashflow- & Progression-Coupled Steiner Birth & Pre-Bagua Engine.

100% map-agnostic: zero hardcoded tile IDs or season-specific coordinate branches.
Key Lv1 discoveries built into this engine:
  1. Pre-Bagua Cashflow Physics:
     Unlike Lv190 (which generates 1,600f/day from Day 1), an Lv1 account only generates
     900..1,200f/day during Days 1..10 and hits `food = 0` around Day 8..9 (`~7` tiles/day cap)
     while AP banks to 15..18!
     Therefore:
       - Single-Swift right along the Steiner trunk strictly dominates off-trunk Dual-Swift (+1,650f saved!).
       - Stage-1 Camps (`306`: cost 50f, grant +300f = +250f net immediate cashflow + 1 AP!) and
         on-route `302` Merchants (cost 50f vs 170f battle tiles!) directly accelerate Bagua by 2-4 days!
       - `solve_lv1_steiner_tree` prices nodes by weighted `(pre_tax + ev_loss + cashflow_pressure * pre_food)`,
         finding corridors that hit Bagua on **Day 14..16** with ultra-low pre-tax & OTM!
  2. Multi-Portal Cross-Component Pincer:
     When multiple badges sit across portals on a remote island (e.g. 4 badges spanning 75 steps),
     assigning 2 teams via 2 portals (or exiting back via return portal) cuts remote makespan in half!
  3. Strategic Mid-Day Team Births (`T1@Lv20`, `T2@Lv60`):
     Prevents accidental `T2` births on remote islands during Boss captures by prioritizing mainland
     captures / weekly claims right around `5,900 EXP` so `T2` spawns on an open mainland frontier!
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
from math import inf
from typing import Any

import numpy as np

from solver.core.model import MapModel
from solver.macro.wm_planner import solve_coupled_2carrier_wm_dp, solve_wm_scroll_dp
from solver.opening.planner import (
    _execute_phase_b_exact,
    _live_dijkstra_to_goals,
    _partition_steiner_trails,
)
from solver.opening.steiner_milp import (
    _compute_exact_prebagua_tax,
    _rank_wm_towers,
    solve_exact_steiner_tree,
)
from solver.breakthrough.lv1_progression import (
    Lv1Session,
    get_lv1_breakpoints,
    project_lv1_remaining_food,
)


@dataclass(frozen=True)
class Lv1OpeningConfig:
    name: str
    launch_mode: str                  # "single_0" | "single_1" | "dual_10" | "dual_01"
    wm_indices: tuple[int, ...]       # () | (0,) | (1,)
    hold_boss_mode: str               # "none" | "far_only" | "all"
    early_901_mode: str               # "none" | "raw" | "with_wm"
    s1_camp_radius: int               # 0 | 5 | 9
    cashflow_alpha: float             # 0.0 (pure tax+ev) | 0.22 (cashflow-accelerated Bagua!) | 0.40
    use_scroll_phase_b: bool = True
    otm_weight: float = 1.15
    steiner_discount: float = 0.72
    day_weight: float = 155.0


def _lv1_fresh_tile_weight(
    mm: MapModel,
    u: int,
    lam: float,
    cashflow_alpha: float,
    *,
    camp_bonus: float = 38.0,
) -> float:
    """Lv1 cashflow-aware pre-Bagua fresh tile weight."""
    if u == mm.start_tile:
        return 0.0
    t = mm.d.tiles[u]
    pt = float(mm.pre_tax[u])
    pre_food = float(mm.post_cost[u] + mm.pre_tax[u])
    if t.type == 306:
        # Stage-1 camp costs 50f, pays +300f immediately (+250f net cashflow!) + 1 AP!
        return max(0.3, pt - camp_bonus - cashflow_alpha * 250.0)
    if t.type == 302:
        # Merchant costs only 50f cashflow (paid by free patrol CP) and 10f pre-tax!
        return max(0.8, pt + cashflow_alpha * pre_food)
    if t.type == 305:
        return pt + float(mm.post_cost[u]) * 0.65 + cashflow_alpha * pre_food
    ev_loss = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
    sup_pen = 14.0 if u in mm.supply_reserved_tiles else 0.0
    wall_touch = max(0, 6 - mm.G.degree(u))
    return max(1.0, pt + ev_loss + sup_pen + cashflow_alpha * pre_food - 0.45 * wall_touch)


def _early_path_to_target(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    src: int,
    dst: int,
    *,
    avoid: set[int],
    prefer_nodes: set[int] | None = None,
) -> list[int] | None:
    """Shortest fresh path from `src` to `dst` preferring Steiner backbone, 303 tablets, and post-D1 302s."""
    if src == dst:
        return [src]
    prefer = prefer_nodes or set()
    lam = mm.marginal_ev_cutoff
    dist: dict[int, tuple[int, float]] = {src: (0, 0.0)}
    par: dict[int, int | None] = {src: None}
    pq: list[tuple[int, float, int]] = [(0, 0.0, src)]
    while pq:
        steps, tie, u = heapq.heappop(pq)
        if (steps, tie) > dist.get(u, (10**9, 1e18)):
            continue
        if u == dst:
            out: list[int] = []
            cur: int | None = dst
            while cur is not None:
                out.append(cur)
                cur = par[cur]
            out.reverse()
            return out
        for v in mm.G.neighbors(u):
            if v != dst and v in avoid and v not in occ:
                continue
            ns = steps + (0 if v in occ else 1)
            if v in occ:
                w = float(mm.eng._move_occupied) * 1.4
            else:
                t = mm.d.tiles[v]
                if t.type == 306:
                    w = -35.0
                elif t.type == 302:
                    w = -4.0  # 50f merchant saves 100f Day 1-3 cashflow!
                else:
                    ev_loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / lam)
                    w = float(mm.pre_tax[v]) + 0.5 * ev_loss - 0.35 * float(mm.base_exp[v])
                if v in prefer:
                    w -= 6.0
            cand = (ns, tie + w)
            if cand < dist.get(v, (10**9, 1e18)):
                dist[v] = cand
                par[v] = u
                heapq.heappush(pq, (ns, tie + w, v))
    return None


def _select_lv1_held_bosses(mm: MapModel, chosen_wms: list[int], mode: str) -> set[int]:
    if not chosen_wms or mode == "none":
        return set()
    all_bb = sorted(mm.badge_bosses)
    if mode == "all" or len(all_bb) <= 1:
        return set(all_bb)
    d_start = mm.bfs_dist(mm.start_tile, use_tp=True)
    ranked = sorted(all_bb, key=lambda b: (d_start.get(b, 999), b))
    return set(ranked[1:])


def _choose_early_901_targets(
    mm: MapModel,
    steiner_base: set[int],
    chosen_wms: list[int],
    mode: str,
) -> tuple[set[int], set[int]]:
    if mode == "none" or not mm.trainings:
        return set(), set()
    d_start = mm.bfs_dist(mm.start_tile, use_tp=True)
    reg_add: set[int] = set()
    leaf_add: set[int] = set()
    for tr in mm.trainings:
        if mm.mg.component_of[tr] != mm.start_comp and d_start.get(tr, 999) > 55:
            continue
        d_tr = mm.bfs_dist(tr, use_tp=True)
        dist_tree = min((d_tr.get(u, 999) for u in steiner_base), default=999)
        if dist_tree > 10:
            continue
        if mode == "raw":
            reg_add.add(tr)
        elif mode == "with_wm":
            if chosen_wms and min(d_tr.get(w, 999) for w in chosen_wms) <= 10:
                leaf_add.add(tr)
            elif dist_tree <= 7:
                reg_add.add(tr)
    return reg_add, leaf_add


def _walk_fresh_sequence(
    sim: Lv1Session,
    tid: int,
    seq: list[int],
    *,
    stop_before_t1_unlock: bool = True,
) -> bool:
    mm = sim.mm
    bp = get_lv1_breakpoints(mm)
    t1_exp = bp["unlock_tiers"][0][0] if bp["unlock_tiers"] else 1900

    idx = 0
    while idx < len(seq):
        u = seq[idx]
        if u in sim.s.occupied_tiles:
            idx += 1
            continue
        if stop_before_t1_unlock and len(sim.s.unlocked_team_ids) == 1:
            can_ul, _ = sim.can_unlock_next_team_with_weekly()
            if can_ul and sim.s.exp >= t1_exp - 500:
                break
        tile = mm.d.tiles[u]
        if tile.type == 302 and not sim.can_trade():
            sim.patrol_if_needed()
            if not sim.can_trade():
                if sim.s.day >= mm.playable_days:
                    return False
                sim.end_day()
                continue
        if tile.type == 305:
            if not sim.fixed_teleport(tid, u, wait_days_if_needed=True):
                return False
            idx += 1
            if idx < len(seq) and seq[idx] == mm.portals.get(u):
                idx += 1
            continue
        while not sim.can_afford_occ_portal_now(tid, u)[0]:
            if sim.s.day >= mm.playable_days:
                return False
            sim.end_day()
            if stop_before_t1_unlock and len(sim.s.unlocked_team_ids) == 1:
                if sim.can_unlock_next_team_with_weekly()[0]:
                    return True
        if not sim.execute_occ_portal_capture(tid, u, wait_days_if_needed=False):
            return False
        idx += 1
    return True


def _execute_launch_until_t1(
    mm: MapModel,
    launch_mode: str,
    steiner_nodes: set[int],
    avoid_launch: set[int],
) -> Lv1Session | None:
    """Execute Day 1..4 T0 launch up to T1 (Lv20) unlock at the primary Steiner fork/portal."""
    sim = Lv1Session(mm, hold_weekly_for_birth=True)
    d0 = mm.bfs_dist(mm.start_tile, use_tp=False)
    near_swifts = sorted(
        [(d0.get(u, 999), u, cnt) for u, cnt in mm.swift_towers if d0.get(u, 999) <= 10],
        key=lambda x: (x[0], x[1]),
    )
    early_302 = {u for u in mm.merchants if d0.get(u, 999) <= 4}
    av = set(avoid_launch) | early_302

    home_portals = sorted(
        [u for u, v in mm.portals.items() if mm.mg.component_of[u] == mm.start_comp and mm.mg.component_of[v] != mm.start_comp],
        key=lambda u: (u not in steiner_nodes, d0.get(u, 999), u),
    )
    primary_gate = home_portals[0] if home_portals else None

    if launch_mode in ("dual_01", "dual_10") and len(near_swifts) >= 2:
        idx_first, idx_second = (0, 1) if launch_mode == "dual_01" else (1, 0)
        sw_first = near_swifts[idx_first][1]
        sw_second = near_swifts[idx_second][1]
        p1 = _early_path_to_target(mm, sim.s.occupied_tiles, mm.start_tile, sw_first, avoid=av, prefer_nodes=steiner_nodes)
        if not p1 or not _walk_fresh_sequence(sim, 0, p1[1:], stop_before_t1_unlock=False):
            return None
        p2 = _early_path_to_target(mm, sim.s.occupied_tiles, sw_first, sw_second, avoid=av, prefer_nodes=steiner_nodes)
        if not p2 or not _walk_fresh_sequence(sim, 0, p2[1:], stop_before_t1_unlock=False):
            return None
        d_sw2 = mm.bfs_dist(sw_second, use_tp=False)
        cand_gates = sorted(home_portals, key=lambda g: (d_sw2.get(g, 999) + (0 if g in steiner_nodes else 8), g))
        gate = cand_gates[0] if cand_gates else primary_gate
        if gate is not None:
            gate_anchor = min(
                (nb for nb in mm.G.neighbors(gate) if nb not in av),
                key=lambda nb: (nb not in steiner_nodes, d_sw2.get(nb, 999), nb),
                default=gate,
            )
            p3 = _early_path_to_target(mm, sim.s.occupied_tiles, sw_second, gate_anchor, avoid=av | {gate}, prefer_nodes=steiner_nodes)
            if p3:
                _walk_fresh_sequence(sim, 0, p3[1:], stop_before_t1_unlock=True)
    elif launch_mode in ("single_0", "single_1") and near_swifts:
        s_idx = 0 if launch_mode == "single_0" or len(near_swifts) < 2 else 1
        sw = near_swifts[s_idx][1]
        p1 = _early_path_to_target(mm, sim.s.occupied_tiles, mm.start_tile, sw, avoid=av, prefer_nodes=steiner_nodes)
        if not p1 or not _walk_fresh_sequence(sim, 0, p1[1:], stop_before_t1_unlock=False):
            return None
        d_sw = mm.bfs_dist(sw, use_tp=False)
        cand_gates = sorted(home_portals, key=lambda g: (d_sw.get(g, 999) + (0 if g in steiner_nodes else 8), g))
        gate = cand_gates[0] if cand_gates else primary_gate
        if gate is not None:
            gate_anchor = min(
                (nb for nb in mm.G.neighbors(gate) if nb not in av),
                key=lambda nb: (nb not in steiner_nodes, d_sw.get(nb, 999), nb),
                default=gate,
            )
            p2 = _early_path_to_target(mm, sim.s.occupied_tiles, sw, gate_anchor, avoid=av | {gate}, prefer_nodes=steiner_nodes)
            if p2:
                _walk_fresh_sequence(sim, 0, p2[1:], stop_before_t1_unlock=True)
    else:
        if primary_gate is not None:
            gate_anchor = min(
                (nb for nb in mm.G.neighbors(primary_gate) if nb not in av),
                key=lambda nb: (nb not in steiner_nodes, d0.get(nb, 999), nb),
                default=primary_gate,
            )
            p1 = _early_path_to_target(mm, sim.s.occupied_tiles, mm.start_tile, gate_anchor, avoid=av | {primary_gate}, prefer_nodes=steiner_nodes)
            if p1:
                _walk_fresh_sequence(sim, 0, p1[1:], stop_before_t1_unlock=True)

    bp = get_lv1_breakpoints(mm)
    t1_exp = bp["unlock_tiers"][0][0] if bp["unlock_tiers"] else 1900
    guard = 0
    while 1 not in sim.s.unlocked_team_ids and sim.s.day <= 12 and guard < 40:
        guard += 1
        can_ul, cnt = sim.can_unlock_next_team_with_weekly()
        if can_ul:
            # Advance T0 up to portal neighbor if within today's remaining AP!
            cur = sim.s.team(0).tile_id
            near_p = sorted(
                [p for p in home_portals if 1 <= mm.bfs_dist(cur, use_tp=False).get(p, 999) <= sim.team_ap_avail(0) + 1],
                key=lambda p: mm.bfs_dist(cur, use_tp=False)[p],
            )
            if near_p and sim.team_ap_avail(0) >= 1:
                g = near_p[0]
                anc = min(
                    (nb for nb in mm.G.neighbors(g) if nb not in av),
                    key=lambda nb: (mm.bfs_dist(cur, use_tp=False).get(nb, 999), nb),
                    default=None,
                )
                if anc is not None and anc not in sim.s.occupied_tiles:
                    p_short = _early_path_to_target(mm, sim.s.occupied_tiles, cur, anc, avoid=av | {g}, prefer_nodes=steiner_nodes)
                    if p_short and len(p_short) - 1 <= sim.team_ap_avail(0):
                        for step_u in p_short[1:]:
                            if sim.s.exp >= t1_exp:
                                break
                            if not sim.execute_occ_portal_capture(0, step_u, wait_days_if_needed=False):
                                break
            if 1 not in sim.s.unlocked_team_ids:
                can_ul2, cnt2 = sim.can_unlock_next_team_with_weekly()
                if can_ul2:
                    sim.claim_weekly_items(cnt2, select_team=0)
            break

        cur = sim.s.team(0).tile_id
        occ = sim.s.occupied_tiles
        frontier = {
            v for u in occ if mm.mg.component_of[u] == mm.mg.component_of[cur]
            for v in mm.G.neighbors(u)
            if v not in occ and v not in av and mm.d.tiles[v].type != 305
        }
        if not frontier:
            break
        pick = min(frontier, key=lambda v: (v not in steiner_nodes, sim.occ_path_cost(cur, v)[0], -mm.base_exp[v], v))
        while not sim.can_afford_occ_portal_now(0, pick)[0]:
            if sim.s.day >= 12:
                return None
            sim.end_day()
            if 1 in sim.s.unlocked_team_ids or sim.can_unlock_next_team_with_weekly()[0]:
                break
        if 1 in sim.s.unlocked_team_ids or sim.can_unlock_next_team_with_weekly()[0]:
            continue
        if not sim.execute_occ_portal_capture(0, pick, wait_days_if_needed=False):
            break

    if 1 not in sim.s.unlocked_team_ids:
        return None
    # Claim remaining weekly items of current cycle ONLY if they don't expire? Wait: Cycle 1 lasts D4..D10!
    # Holding 1-2 items of Cycle 1 until Lv59 (5,800 EXP on D8-D9) lets us trigger T2 birth on MAINLAND T1!
    # Wait: check if claiming remaining items right now bumps daily_food or patrol!
    # At Lv20 (1,900 EXP), next daily_food tier is Lv30 (2,900 EXP) — claiming 100-200 extra at 1,950 gives 0 extra food today!
    # So `Lv1Session`'s `maybe_claim_safe_for_patrol` & `end_day` will automatically claim them the moment they raise
    # daily_food (e.g. at 2,700 -> 2,900 Lv30!) OR at D10 refresh, OR use them to spawn T2 on Mainland!
    return sim


def score_lv1_opening(mm: MapModel, sim: Lv1Session, cfg_name: str) -> dict[str, Any]:
    lam = mm.marginal_ev_cutoff
    exact_pre_tax = _compute_exact_prebagua_tax(mm, sim.lines)
    ev_loss_occ = 0.0
    for u in sim.s.occupied_tiles:
        if u == mm.start_tile:
            continue
        t = mm.d.tiles[u]
        if t.type == 305:
            ev_loss_occ += mm.post_cost[u] * 0.5
        elif t.type not in (306, 302, 202, 901):
            ev_loss_occ += max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)

    carriers = [t.team_id for t in sim.s.teams if t.unlocked and sim.team_has_wm(t.team_id)]
    taken_wts = [w for w, _ in mm.wm_towers if w in sim.s.occupied_tiles]
    post_wm_dp_loss = 0.0
    if len(carriers) == 1 and len(taken_wts) == 1:
        c1 = carriers[0]
        dp_res = solve_wm_scroll_dp(
            mm,
            pre_wt=taken_wts[0],
            init_scrolls=sim.s.teleport_scrolls,
            init_rem_charges=sim.team_wm_remaining(c1),
            start_pos_c1=sim.s.team(c1).tile_id,
        )
        if taken_wts[0] in dp_res.get("by_pre_wt", {}):
            post_wm_dp_loss = float(dp_res["by_pre_wt"][taken_wts[0]]["min_loss_exp"])
    elif len(carriers) == 2:
        c1, c2 = carriers[0], carriers[1]
        rem_sup = set(mm.wm_super_targets) - sim.s.occupied_tiles
        dp2 = solve_coupled_2carrier_wm_dp(
            mm,
            sim.s.team(c1).tile_id,
            sim.team_wm_remaining(c1),
            sim.s.team(c2).tile_id,
            sim.team_wm_remaining(c2),
            init_scrolls=sim.s.teleport_scrolls,
            remaining_supers=rem_sup,
        )
        post_wm_dp_loss = float(dp2["min_loss_exp"])

    proj_rem = project_lv1_remaining_food(mm, sim.s)
    est_total_rollover = proj_rem - sim.s.food + sim.rollover_food
    bagua_day = sim.bagua_day or sim.s.day
    s2_slack_pen = max(0, bagua_day - mm.s1_end) * 20.0
    coupled_exp = (
        sim.wm_gained
        + lam * (est_total_rollover - 145500 + sim.camp_food_gained - exact_pre_tax - sim.total_otm - ev_loss_occ)
        - post_wm_dp_loss
        - s2_slack_pen
    )
    return {
        "variant": cfg_name,
        "bagua_day": bagua_day,
        "level_at_bagua": sim.s.level,
        "exp_at_bagua": sim.s.exp,
        "occ_at_bagua": len(sim.s.occupied_tiles),
        "food_at_bagua": sim.s.food,
        "rollover_so_far": sim.rollover_food,
        "est_total_rollover": est_total_rollover,
        "pre_tax_exact": exact_pre_tax,
        "otm_at_bagua": sim.total_otm,
        "ev_loss_est": round(ev_loss_occ, 1),
        "wm_at_bagua": sim.wm_gained,
        "wm_rem_at_bagua": sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams if t.unlocked),
        "camp_at_bagua": sim.camp_food_gained,
        "scrolls_left": sim.s.teleport_scrolls,
        "unlock_days": dict(sim.unlock_days),
        "team_positions": [t.tile_id for t in sim.s.teams if t.unlocked],
        "post_wm_dp_loss": round(post_wm_dp_loss, 2),
        "coupled_exp": round(coupled_exp, 2),
    }


def build_lv1_opening(
    mm: MapModel,
    cfg: Lv1OpeningConfig,
    *,
    steiner_cache: dict[tuple, dict[str, Any] | None] | None = None,
    launch_cache: dict[tuple, Lv1Session | None] | None = None,
) -> tuple[Lv1Session | None, dict[str, Any]]:
    """Build a single 100% map-agnostic Cashflow- & Progression-Coupled Lv1 opening."""
    ranked_wms = _rank_wm_towers(mm)
    if any(i >= len(ranked_wms) for i in cfg.wm_indices):
        return None, {"variant": cfg.name, "error": "wm_idx_oob"}
    chosen_wms = [ranked_wms[i][0] for i in cfg.wm_indices]
    held_bosses = _select_lv1_held_bosses(mm, chosen_wms, cfg.hold_boss_mode)

    base_regs = sorted(set(mm.badges) - held_bosses)
    base_leaves = sorted(held_bosses | set(chosen_wms))
    avoid_base = (
        (set(mm.bosses) - set(mm.badge_bosses))
        | set(mm.trainings)
        | set(dict(mm.supply_towers))
        | ({w for w, _ in mm.wm_towers} - set(chosen_wms))
    )

    ckey = ("lv1_st", mm.fingerprint, tuple(base_regs), tuple(base_leaves), tuple(sorted(avoid_base)))
    if steiner_cache is not None and ckey in steiner_cache:
        st = steiner_cache[ckey]
    else:
        st = solve_exact_steiner_tree(mm, base_regs, base_leaves, avoid=avoid_base, allow_portals=True, camp_bonus=28.0)
        if steiner_cache is not None:
            steiner_cache[ckey] = st
    if st is None:
        return None, {"variant": cfg.name, "error": "steiner_infeasible"}

    steiner_nodes: set[int] = set(st["tree_nodes"])
    leaf_anchors: dict[int, int] = dict(st["leaf_anchors"])

    reg_901, leaf_901 = _choose_early_901_targets(mm, steiner_nodes, chosen_wms, cfg.early_901_mode)
    extra_camps: set[int] = set()
    if cfg.s1_camp_radius > 0:
        for c in mm.camps:
            if c in steiner_nodes or c in avoid_base:
                continue
            dc = mm.bfs_dist(c, use_tp=True)
            if min((dc.get(u, 999) for u in steiner_nodes), default=999) <= cfg.s1_camp_radius:
                extra_camps.add(c)

    reg_terms = sorted(set(base_regs) | reg_901 | extra_camps)
    leaf_terms = sorted(set(base_leaves) | leaf_901)
    avoid_updated = avoid_base - reg_901 - leaf_901
    for lt in leaf_901:
        if lt not in leaf_anchors:
            best_nb = min(
                (nb for nb in mm.G.neighbors(lt) if nb not in avoid_updated and nb not in leaf_terms),
                key=lambda nb: (min((mm.bfs_dist(nb, use_tp=True).get(u, 999) for u in steiner_nodes), default=999), nb),
                default=lt,
            )
            leaf_anchors[lt] = best_nb

    tree_camps = sorted(u for u in steiner_nodes if u in mm.camps)
    reg_terms_exec = sorted(set(reg_terms) | set(tree_camps))
    phase_a_avoid = avoid_updated | set(leaf_terms)

    lkey = (cfg.launch_mode, frozenset(steiner_nodes), frozenset(phase_a_avoid))
    if launch_cache is not None and lkey in launch_cache:
        base_launch = launch_cache[lkey]
        sim = base_launch.clone() if base_launch is not None else None
    else:
        sim = _execute_launch_until_t1(mm, cfg.launch_mode, steiner_nodes, phase_a_avoid)
        if launch_cache is not None:
            launch_cache[lkey] = sim.clone() if sim is not None else None
    if sim is None:
        return None, {"variant": cfg.name, "error": "launch_failed"}

    lam = mm.marginal_ev_cutoff
    fresh_w = {u: _lv1_fresh_tile_weight(mm, u, lam, cfg.cashflow_alpha) for u in mm.G.nodes}
    occ_step_cost = float(mm.eng._move_occupied) * cfg.otm_weight
    bp = get_lv1_breakpoints(mm)
    t2_exp = bp["unlock_tiers"][1][0] if len(bp["unlock_tiers"]) >= 2 else 5900

    def compute_trails(active_ids: tuple[int, ...]):
        return _partition_steiner_trails(
            mm,
            sim,
            active_ids,
            reg_terms_exec,
            leaf_terms,
            chosen_wms,
            leaf_anchors,
            avoid=phase_a_avoid,
            fresh_w=fresh_w,
            steiner_nodes=steiner_nodes,
            steiner_discount=cfg.steiner_discount,
            occ_step_cost=occ_step_cost,
            day_weight=cfg.day_weight,
            force_all_active=True,
        )

    active_ids = tuple(sorted(sim.s.unlocked_team_ids))
    trails, team_wm_end = compute_trails(active_ids)
    cur_path: dict[int, list[tuple[int, int, bool]]] = {tid: [] for tid in active_ids}
    camp_set = set(mm.camps)

    def target_done(kind: str, u: int) -> bool:
        occ = sim.s.occupied_tiles
        if kind == "REG":
            return u in occ
        return u in occ or any(nb in occ for nb in mm.G.neighbors(u))

    def badges_ready() -> bool:
        occ = sim.s.occupied_tiles
        for r in base_regs:
            if r not in occ:
                return False
        for lt in base_leaves:
            if lt not in occ and not any(nb in occ for nb in mm.G.neighbors(lt)):
                return False
        return True

    max_days = min(mm.s2_end + 3, mm.playable_days)
    repartitioned_for_t2 = (2 in active_ids)

    while not sim.eng.has_bagua(sim.s) and not badges_ready() and sim.s.day <= max_days:
        for _ in range(95):
            # Trigger T2 birth on a MAINLAND team as soon as weekly pool can reach 5,900 EXP!
            if not repartitioned_for_t2 and 2 not in sim.s.unlocked_team_ids:
                can_ul, cnt = sim.can_unlock_next_team_with_weekly()
                if can_ul:
                    mainland_tids = [
                        t for t in sim.s.unlocked_team_ids
                        if mm.mg.component_of[sim.s.team(t).tile_id] == mm.start_comp
                    ]
                    parent_t = mainland_tids[0] if mainland_tids else max(sim.s.unlocked_team_ids)
                    sim.claim_weekly_items(cnt, select_team=parent_t)
                    sim.claim_weekly_items(len(sim.s.weekly_pool), select_team=parent_t)

            if not repartitioned_for_t2 and 2 in sim.s.unlocked_team_ids:
                repartitioned_for_t2 = True
                active_ids = tuple(sorted(sim.s.unlocked_team_ids))
                trails, team_wm_end = compute_trails(active_ids)
                cur_path = {tid: [] for tid in active_ids}

            prog = False
            # Order teams:
            #  1) If 2 not yet unlocked and s.exp is within 350 of t2_exp, ALWAYS run mainland teams FIRST
            #     so T2 spawns on mainland instead of accidentally spawning on remote island C0!
            near_t2 = (2 not in sim.s.unlocked_team_ids) and (sim.s.exp >= t2_exp - 520)

            def _step_prio(t: int) -> tuple:
                is_remote = int(mm.mg.component_of[sim.s.team(t).tile_id] != mm.start_comp)
                # Also prioritize teams whose next waypoint is a Stage-1 camp (+250f net cashflow!)
                nxt_camp = int(bool(trails.get(t) and trails[t][0][1] in camp_set and sim.s.day <= mm.s1_end))
                return (
                    is_remote if near_t2 else 0,
                    -nxt_camp,
                    -len(trails.get(t, ())),
                    -sim.team_ap_avail(t),
                    -t,
                )

            for tid in sorted(active_ids, key=_step_prio):
                if sim.eng.has_bagua(sim.s) or badges_ready():
                    break
                if sim.team_ap_avail(tid) <= 0:
                    continue

                # Grab adjacent Stage-1 camp immediately (+300f cashflow + 1 AP!)
                if sim.s.day <= mm.s1_end and not sim.team_has_wm(tid):
                    pos_now = sim.s.team(tid).tile_id
                    adj_c = [
                        nb for nb in mm.G.neighbors(pos_now)
                        if nb in camp_set and nb not in sim.s.occupied_tiles and nb not in phase_a_avoid
                    ]
                    if adj_c and sim.can_afford_now(tid, adj_c[0]):
                        if sim.move_and_resolve(tid, adj_c[0], wait_days_if_needed=False):
                            cur_path[tid] = []
                            prog = True
                            break

                while trails.get(tid) and target_done(*trails[tid][0]):
                    trails[tid].pop(0)
                    cur_path[tid] = []
                if not trails.get(tid):
                    continue

                if not cur_path[tid]:
                    kind, goal_u = trails[tid][0]
                    goals = (
                        {goal_u}
                        if kind == "REG"
                        else {nb for nb in mm.G.neighbors(goal_u) if nb not in phase_a_avoid}
                    )
                    _, path = _live_dijkstra_to_goals(
                        mm,
                        sim.s.occupied_tiles,
                        sim.s.team(tid).tile_id,
                        goals,
                        avoid=phase_a_avoid,
                        fresh_w=fresh_w,
                        steiner_nodes=steiner_nodes,
                        steiner_discount=cfg.steiner_discount,
                        occ_step_cost=occ_step_cost,
                        allow_portals=True,
                    )
                    if not path:
                        trails[tid].pop(0)
                        continue
                    cur_path[tid] = path

                p_list = cur_path[tid]
                idx = 0
                while idx < len(p_list):
                    u_src, v_dst, is_tp = p_list[idx]
                    if is_tp:
                        if sim.s.team(tid).tile_id == v_dst:
                            idx += 1
                            continue
                        break
                    if v_dst in sim.s.occupied_tiles:
                        idx += 1
                        continue
                    break
                if idx >= len(p_list):
                    cur_path[tid] = []
                    continue

                u_src, v_dst, is_tp = p_list[idx]
                if is_tp:
                    if sim.s.team(tid).tile_id == v_dst or sim.fixed_teleport(tid, u_src, wait_days_if_needed=False):
                        cur_path[tid] = p_list[idx + 1 :]
                        prog = True
                        break
                else:
                    tile = mm.d.tiles[v_dst]
                    if tile.type == 302 and not sim.can_trade():
                        sim.patrol_if_needed()
                        if not sim.can_trade():
                            # Recompute path avoiding un-tradable 302 today so team isn't stalled!
                            _, alt_path = _live_dijkstra_to_goals(
                                mm,
                                sim.s.occupied_tiles,
                                sim.s.team(tid).tile_id,
                                {trails[tid][0][1]} if trails[tid][0][0] == "REG" else {nb for nb in mm.G.neighbors(trails[tid][0][1]) if nb not in phase_a_avoid},
                                avoid=phase_a_avoid | {v_dst},
                                fresh_w=fresh_w,
                                steiner_nodes=steiner_nodes,
                                steiner_discount=cfg.steiner_discount,
                                occ_step_cost=occ_step_cost,
                                allow_portals=True,
                            )
                            if alt_path:
                                cur_path[tid] = alt_path
                            continue
                    # Prevent remote C0 team from triggering T2 birth on C0 if mainland team has AP/food!
                    if (
                        2 not in sim.s.unlocked_team_ids
                        and mm.mg.component_of[sim.s.team(tid).tile_id] != mm.start_comp
                        and sim.s.exp + mm.base_exp[v_dst] >= t2_exp
                        and any(mm.mg.component_of[sim.s.team(h).tile_id] == mm.start_comp and sim.team_ap_avail(h) > 0 for h in active_ids)
                    ):
                        continue

                    if sim.can_afford_occ_portal_now(tid, v_dst)[0]:
                        if sim.execute_occ_portal_capture(tid, v_dst, wait_days_if_needed=False):
                            # Note: if `v_dst` was a 305 portal entrance, `execute_occ_portal_capture`
                            # ALREADY teleported across to `mm.portals[v_dst]`!
                            nxt_i = idx + 1
                            if nxt_i < len(p_list) and p_list[nxt_i][2] and sim.s.team(tid).tile_id == p_list[nxt_i][1]:
                                nxt_i += 1
                            cur_path[tid] = p_list[nxt_i:]
                            prog = True
                            break
            if not prog:
                break

        if sim.eng.has_bagua(sim.s) or badges_ready():
            break
        if sim.s.day >= max_days:
            return None, {"variant": cfg.name, "error": "phase_a_timeout"}
        sim.end_day()

    # Phase B: Harvest chosen WM towers -> nearby 901 Trainings (+728 EXP, 0 AP!) -> held Badge Bosses!
    if chosen_wms:
        wm_owners: list[tuple[int, int]] = []
        used_t: set[int] = set()
        for wt in chosen_wms:
            cands = sorted(
                (t for t in sim.s.unlocked_team_ids if t not in used_t),
                key=lambda t: (
                    0 if team_wm_end.get(t) == wt else 1,
                    sim.occ_portal_plan(sim.s.team(t).tile_id, wt)[0],
                    t,
                ),
            )
            if not cands:
                return None, {"variant": cfg.name, "error": "no_wm_carrier"}
            wm_owners.append((cands[0], wt))
            used_t.add(cands[0])

        for tid, wt in wm_owners:
            if wt not in sim.s.occupied_tiles:
                if not sim.execute_occ_portal_capture(tid, wt, wait_days_if_needed=True):
                    return None, {"variant": cfg.name, "error": "wm_tower_failed"}
            for tr in sorted(leaf_901):
                if tr not in sim.s.occupied_tiles and sim.team_has_wm(tid):
                    cost_tr, ops_tr = sim.occ_portal_plan(sim.s.team(tid).tile_id, tr)
                    if ops_tr is not None and cost_tr <= 96:
                        sim.execute_occ_portal_capture(tid, tr, wait_days_if_needed=True)

        if held_bosses:
            if not _execute_phase_b_exact(
                mm, sim, wm_owners, held_bosses, allow_scroll=cfg.use_scroll_phase_b
            ):
                return None, {"variant": cfg.name, "error": "phase_b_failed"}

    if not sim.eng.has_bagua(sim.s):
        return None, {"variant": cfg.name, "error": "bagua_incomplete"}
    if len(sim.s.unlocked_team_ids) < len(mm.d.teams["unlock_levels"]):
        return None, {"variant": cfg.name, "error": "not_all_teams_unlocked"}

    sim.claim_weekly_items(len(sim.s.weekly_pool))
    meta = score_lv1_opening(mm, sim, cfg.name)
    return sim, meta


def default_lv1_opening_configs(mm: MapModel) -> list[Lv1OpeningConfig]:
    """Compact, high-diversity map-agnostic Lv1 opening configurations (< 20s total runtime!)."""
    n_wm = len(mm.wm_towers)
    wm_sets: list[tuple[int, ...]] = [()]
    if n_wm >= 1:
        wm_sets.append((0,))
    if n_wm >= 2:
        wm_sets.append((1,))

    cfgs: list[Lv1OpeningConfig] = []
    for launch in ("single_0", "single_1", "dual_10"):
        for wms in wm_sets:
            wm_tag = "none" if not wms else ("wm" + "".join(map(str, wms)))
            hold_modes = ("none",) if not wms else ("far_only", "all")
            for hmode in hold_modes:
                e901 = "raw" if not wms else "with_wm"
                for e901_choice in ("none", e901):
                    for c_rad, alpha in ((0, 0.22), (6, 0.25), (9, 0.35)):
                        if launch == "dual_10" and c_rad == 9:
                            continue
                        tag = f"lv1_{launch}_{wm_tag}_{hmode}_{e901_choice}_c{c_rad}_a{int(alpha*100)}"
                        cfgs.append(
                            Lv1OpeningConfig(
                                name=tag,
                                launch_mode=launch,
                                wm_indices=wms,
                                hold_boss_mode=hmode,
                                early_901_mode=e901_choice,
                                s1_camp_radius=c_rad,
                                cashflow_alpha=alpha,
                                use_scroll_phase_b=True,
                            )
                        )
    return cfgs


def generate_lv1_openings(
    mm: MapModel,
    *,
    max_return: int = 12,
    configs: list[Lv1OpeningConfig] | None = None,
    verbose: bool = True,
) -> list[tuple[Lv1Session, dict[str, Any]]]:
    """Build, deduplicate, and select top diverse Lv1 Pre-Bagua openings."""
    cfgs = configs if configs is not None else default_lv1_opening_configs(mm)
    st_cache: dict[tuple, dict[str, Any] | None] = {}
    launch_cache: dict[tuple, Lv1Session | None] = {}
    raw: list[tuple[Lv1Session, dict[str, Any]]] = []
    for cfg in cfgs:
        try:
            sim, meta = build_lv1_opening(mm, cfg, steiner_cache=st_cache, launch_cache=launch_cache)
            if sim is not None:
                raw.append((sim, meta))
        except Exception as exc:
            if verbose:
                print(f"[lv1_opening warn] {cfg.name}: {exc}", flush=True)

    raw.sort(key=lambda x: x[1]["coupled_exp"], reverse=True)
    dedup: list[tuple[Lv1Session, dict[str, Any]]] = []
    seen_phys: set[tuple] = set()
    for sim, meta in raw:
        psig = (
            sim.s.day,
            sim.s.food,
            sim.s.exp,
            sim.total_otm,
            sim.wm_gained,
            frozenset(sim.s.occupied_tiles),
            tuple(t.tile_id for t in sim.s.teams),
        )
        if psig not in seen_phys:
            seen_phys.add(psig)
            dedup.append((sim, meta))

    selected: list[tuple[Lv1Session, dict[str, Any]]] = []
    used_idx: set[int] = set()
    seen_niche: set[tuple] = set()
    for i, (sim, meta) in enumerate(dedup):
        if len(selected) >= max_return:
            break
        vparts = meta["variant"].split("_")
        niche = (vparts[1] + "_" + vparts[2], vparts[3], meta["bagua_day"], meta["camp_at_bagua"] // 300)
        if niche not in seen_niche:
            seen_niche.add(niche)
            selected.append((sim, meta))
            used_idx.add(i)
    for i, item in enumerate(dedup):
        if len(selected) >= max_return:
            break
        if i not in used_idx:
            selected.append(item)

    if verbose:
        print(f"[lv1_opening] {len(raw)}/{len(cfgs)} built -> {len(dedup)} unique -> {len(selected)} selected", flush=True)
        for _, m in selected[:12]:
            print(
                f"  {m['variant']:52s} | Bagua=D{m['bagua_day']} Lv={m['level_at_bagua']:3d} "
                f"estRoll={m['est_total_rollover']} camp={m['camp_at_bagua']} wm={m['wm_at_bagua']}(+{m['wm_rem_at_bagua']}) "
                f"tax={m['pre_tax_exact']} otm={m['otm_at_bagua']} unlock={m['unlock_days']} cEXP={m['coupled_exp']:.1f}",
                flush=True,
            )
    return selected
