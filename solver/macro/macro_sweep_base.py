"""Universal v6 Map-Agnostic Fast-Closure Macro Engine (Zero Food-Stealing Camp Blitz + D22-28 Macro Closure).

100% map-agnostic — zero hardcoded tile coordinates.
Fixes the root cause of v5's `mDone=D62` / `camp=3350f`:
  1. IRON LAW 1 (Zero Food-Stealing During Camp Blitz):
     - Shared daily food (~1600f/day) is 100% dedicated to Camps + Early Supply + Super Pave-Adj
       until ALL Camps are captured (no team sweeps 196 remote normal tiles on D15 stealing food
       from Stage-1/2 Camp teams!).
     - A remote-component paver grabs remote camps & paves remote supers, hops across remote ring
       for remaining remote camps, then either exits to help finish start_comp camps OR pauses
       spending 0 food until all 15 camps close (~D18-D20) before sweeping the remote comp in 1 pass!
  2. IRON LAW 2 (True Step-Efficient Camp Blitz Routing):
     - Direct ratio weights (`HV=4.0, L3=4.5, L1/L2=7.0, occ=7.5`) eliminate 50-tile scenic detours
       around L2 rings, pulling 10-13 camps into Stage 1 (<=D14) & all remaining into Stage 2 (<=D21)!
  3. IRON LAW 3 (Fast Macro Closure by D22-D28):
     - Immediately finishes unpaved Supers, Supply towers, and WM#2 right after Camps, exporting a
       clean `macro_ckpt` at D22-D28 so Stage B's 24-geometry Smooth-Polygon 0-OTM Sweep Optimizer
       optimizes ALL ~700 remaining sweep tiles!
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

from solver.core.model import MapModel, SimSession
from solver.sweep.sweep_base import SweepStrategy, build_smooth_target_set, pick_articulation_free_step


@dataclass(frozen=True)
class MacroConfig:
    name: str
    remote_mode: str = "blitz_pause"          # "blitz_pause" | "blitz_exit" | "g4_defer"
    supply_early: bool = True                 # capture Supply towers early for Stage-1/2 food rebate
    supply_remote_arb: bool = False           # allow occupied/portal hop to L5/L6 for Supply if net positive
    scroll_min_otm_food: int = 150            # min occ+portal move food for non-refill Scroll jump
    wm2_timing: str = "after_camps"           # "after_camps" | "early_split"
    merchant_bridge_max: int = 5              # max bridge length to include L1/L2 merchants (302) in hv_set


def _build_hv_and_l3_sets(mm: MapModel, cfg: MacroConfig) -> tuple[set[int], set[int]]:
    """Build strictly 1-connected (per map component) positive-net-EV HV set + marginal L3 set.
    Eliminates floating L1/L2 Quiz/Trial islands that caused 250+ OTM hops in sweepers!"""
    import networkx as nx

    core_hv: set[int] = set()
    l3: set[int] = set()
    for u in mm.G.nodes:
        t = mm.d.tiles[u]
        if t.type in (202, 901, 306):
            core_hv.add(u)
        elif t.type == 304:
            sb = mm.d.strategic_buff_for_tile(u)
            if sb["buff"] in ("战勋", "兵粮"):
                core_hv.add(u)
        elif t.type == 201:
            if t.level >= 4:
                core_hv.add(u)
            elif t.level == 3:
                l3.add(u)
        elif t.type == 203 and t.level >= 3:
            core_hv.add(u)
        elif t.type == 303 and t.level >= 3:
            core_hv.add(u)
        elif t.type == 302 and t.level >= 3:
            core_hv.add(u)

    # Identify the main connected backbone (L3+ core) inside each map component
    main_backbone: set[int] = set()
    for c, nodes in mm.comp_nodes.items():
        sub = mm.G.subgraph((core_hv | l3) & nodes)
        if sub.number_of_nodes() > 0:
            largest = max(nx.connected_components(sub), key=len)
            main_backbone.update(largest)

    hv: set[int] = set(core_hv & main_backbone)
    l3_clean: set[int] = set(l3 & main_backbone)

    # Also include any L2 Trial (203) or L1/L2 Quiz (303) ONLY if DIRECTLY adjacent to main_backbone (0 bridge loss!)
    for u in mm.G.nodes:
        if u in main_backbone:
            continue
        t = mm.d.tiles[u]
        if t.type in (203, 303) and any(nb in main_backbone for nb in mm.G.neighbors(u)):
            hv.add(u)
            main_backbone.add(u)

    # Connect profitable L1/L2 Merchants (302, +46.8 EXP surplus!) directly to main_backbone if <= merchant_bridge_max steps!
    dist_b = {u: 0 for u in main_backbone}
    q = deque(main_backbone)
    par: dict[int, int | None] = {u: None for u in main_backbone}
    while q:
        u = q.popleft()
        if dist_b[u] >= cfg.merchant_bridge_max:
            continue
        for v in mm.G.neighbors(u):
            if v not in dist_b:
                dist_b[v] = dist_b[u] + 1
                par[v] = u
                q.append(v)

    for m in mm.merchants:
        if m in main_backbone:
            hv.add(m)
            continue
        d_m = dist_b.get(m, 99)
        if 1 <= d_m <= cfg.merchant_bridge_max:
            cur: int | None = m
            while cur is not None and cur not in main_backbone:
                hv.add(cur)
                main_backbone.add(cur)
                cur = par.get(cur)

    # Keep all mandatory landmarks (Bosses/Trainings/Camps/WM/Supply) in hv even if outside L3+ ring
    for u in mm.bosses + mm.trainings + mm.camps + [w for w, _ in mm.wm_towers] + [w for w, _ in mm.supply_towers]:
        hv.add(u)
    return hv, l3_clean


def _paver_weight_fn(
    mm: MapModel,
    hv_set: set[int],
    l3_set: set[int],
    *,
    avoid: set[int] = frozenset(),
    camp_blitz: bool = False,
    protect_sup: set[int] = frozenset(),
):
    """Step-efficient camp-blitz routing vs true marginal-cost routing post-camps."""
    if camp_blitz:
        def w_blitz(v: int, is_occ: bool) -> float:
            if is_occ:
                return 7.5
            if v in avoid:
                return 1e6
            t = mm.d.tiles[v]
            sp = 10.0 if v in protect_sup else 0.0
            if t.type == 306:
                return 1.0
            if t.type == 302:
                return 2.0 + sp
            if t.type == 305:
                return 6.0
            if v in hv_set:
                return 4.0 + sp
            if v in l3_set:
                return 4.6 + sp
            return 7.2 + sp  # Never detour 40 tiles around a 4-tile L2 ring during Stage-1/2 Camp Blitz!
        return w_blitz

    def w_post(v: int, is_occ: bool) -> float:
        if is_occ:
            return 12.5
        if v in avoid:
            return 1e6
        t = mm.d.tiles[v]
        sp = 16.0 if v in protect_sup else 0.0
        if t.type == 306:
            return 1.0
        if t.type == 302:
            return 1.5 + sp
        if t.type == 305:
            return 10.0
        if v in hv_set:
            return 2.0 + sp
        if v in l3_set:
            return 3.2 + sp
        ev_loss_f = max(0.0, (mm.marginal_ev_cutoff - mm.ev_ratio[v]) * mm.post_cost[v] / max(mm.marginal_ev_cutoff, 1e-6))
        return 11.0 + ev_loss_f + sp
    return w_post


def _best_supply_chain(mm: MapModel, start_tile: int, charges: int, occ: frozenset[int] | set[int], avoid: set[int]) -> list[int]:
    best_val = [-1]
    best_path: list[int] = []
    max_step = max(mm.supply_save.values()) if mm.supply_save else 0
    nodes = [0]

    def dfs(u: int, depth: int, val: int, vis: set[int], path: list[int]) -> None:
        if depth > 0 and val > best_val[0]:
            best_val[0] = val
            best_path[:] = list(path)
        if depth == charges or val + (charges - depth) * max_step <= best_val[0]:
            return
        nodes[0] += 1
        if nodes[0] > 16000:
            return
        nbs = [v for v in mm.G.neighbors(u) if v not in vis and v not in occ and v not in avoid]
        nbs.sort(key=lambda v: (mm.supply_save[v], mm.ev_ratio[v]), reverse=True)
        for v in nbs[:4]:
            vis.add(v)
            path.append(v)
            dfs(v, depth + 1, val + mm.supply_save[v], vis, path)
            path.pop()
            vis.remove(v)

    dfs(start_tile, 0, 0, {start_tile}, [])
    return best_path


def _run_endgame_frontier_polish(sim: SimSession, mm: MapModel) -> None:
    while sim.s.day <= mm.season_days:
        occ = sim.s.occupied_tiles
        made = False
        best_choice = None
        step_occ = sim.eng._bagua_move_occ if sim.eng.has_bagua(sim.s) else sim.eng._move_occupied
        step_unocc = sim.eng._bagua_move_unocc if sim.eng.has_bagua(sim.s) else sim.eng._move_unoccupied
        if sim.s.food >= step_unocc:
            for tid in sim.s.unlocked_team_ids:
                tm = sim.s.team(tid)
                pos = tm.tile_id
                q = deque([(pos, 0)])
                vis = {pos}
                seen_u = set()
                while q:
                    u, dd = q.popleft()
                    if dd > 10:
                        break
                    for v in mm.G.neighbors(u):
                        if v in occ:
                            if v not in vis:
                                vis.add(v)
                                q.append((v, dd + 1))
                        elif v not in seen_u:
                            seen_u.add(v)
                            t = mm.d.tiles[v]
                            if not sim.can_afford_now(tid, v):
                                continue
                            mv_c = dd * step_occ + step_unocc
                            if t.type == 302:
                                ch_c = 0
                                if not sim.can_trade():
                                    continue
                            elif t.type in (305, 306):
                                ch_c = 0
                            else:
                                ch, _ = sim.eng.challenge_cost(sim.s, tm, t)
                                ch_c = ch or 0
                            tot_c = mv_c + ch_c
                            if tot_c <= 0 or sim.s.food < tot_c:
                                continue
                            ex = mm.base_exp[v]
                            if sim.team_has_wm(tid):
                                ex += mm.wm_bonus[v]
                            if t.type == 306:
                                cf = sim.eng.camp_food(sim.s.day) or 0
                                if cf > tot_c:
                                    key = (999.0, cf - tot_c, -tot_c, tid, v)
                                else:
                                    continue
                            elif ex <= 0:
                                continue
                            else:
                                key = (ex / tot_c, ex, -tot_c, tid, v)
                            if best_choice is None or key > best_choice:
                                best_choice = key
        if best_choice is not None:
            _, _, _, tid, v = best_choice
            if sim.move_and_resolve(tid, v, wait_days_if_needed=False):
                made = True
        if not made:
            if sim.s.day < mm.season_days:
                sim.end_day()
            else:
                break


def _compute_voronoi_sectors(mm: MapModel, sim: SimSession) -> dict[int, set[int]]:
    nodes = list(mm.comp_nodes[mm.start_comp])
    avg_r = sum(mm.d.tiles[u].row for u in nodes) / len(nodes)
    avg_c = sum(mm.d.tiles[u].col for u in nodes) / len(nodes)
    pts = {t.team_id: (mm.d.tiles[t.tile_id].row, mm.d.tiles[t.tile_id].col) for t in sim.s.teams}
    spread = sum(abs(pts[i][0] - pts[j][0]) + abs(pts[i][1] - pts[j][1]) for i in range(3) for j in range(i + 1, 3))
    sectors: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
    if spread >= 28:
        for u in nodes:
            ur, uc = mm.d.tiles[u].row, mm.d.tiles[u].col
            best_t = min((0, 1, 2), key=lambda tid: (ur - pts[tid][0]) ** 2 + (uc - pts[tid][1]) ** 2)
            sectors[best_t].add(u)
    else:
        for u in nodes:
            a = math.atan2(mm.d.tiles[u].row - avg_r, mm.d.tiles[u].col - avg_c)
            idx = int(((a + math.pi) / (2 * math.pi)) * 3) % 3
            sectors[idx].add(u)
    return sectors


def simulate_full_season(
    mm: MapModel,
    prebagua_sim: SimSession,
    cfg: MacroConfig,
    *,
    return_macro_checkpoint: bool = False,
) -> tuple[SimSession, dict[str, Any]]:
    """Run complete Bagua -> Day 90 with Zero-Food-Stealing Camp Blitz + Fast Macro Closure (D22-D28)."""
    sim = prebagua_sim.clone()
    hv_set, l3_set = _build_hv_and_l3_sets(mm, cfg)
    target_set = hv_set | l3_set
    reserved_leaves = {u for u in mm.deg1_leaves if u in target_set}
    remote_comp_set = set(mm.remote_comps)
    sup_tower_ids = {w for w, _ in mm.supply_towers}
    max_norm_wm = mm.max_normal_wm
    l6_norm_set = {u for u in mm.G.nodes if mm.wm_bonus[u] == max_norm_wm and mm.d.tiles[u].type in (201, 203)}
    scroll_boss_set = set(mm.scroll_bosses)
    default_strat = SweepStrategy("vor_warn_smooth", "voronoi", "warnsdorff", "smooth_unified")

    comp_centers: dict[int, tuple[float, float]] = {
        c: (
            sum(mm.d.tiles[u].row for u in nodes) / len(nodes),
            sum(mm.d.tiles[u].col for u in nodes) / len(nodes),
        )
        for c, nodes in mm.comp_nodes.items()
    }

    wm_nodes = [w for w, _ in mm.wm_towers]
    super_iso: dict[int, int] = {}
    for u in mm.wm_super_targets:
        du = mm.bfs_dist(u, use_tp=True)
        others = [x for x in mm.wm_super_targets + wm_nodes if x != u]
        super_iso[u] = min((du.get(x, 999) for x in others), default=999)

    sectors = _compute_voronoi_sectors(mm, sim)
    cur_goal: dict[int, tuple[str, int] | None] = {0: None, 1: None, 2: None}
    cur_path: dict[int, list[int]] = {0: [], 1: [], 2: []}
    supply_chains: dict[int, list[int]] = {0: [], 1: [], 2: []}

    comp_exits: dict[int, list[tuple[int, int, int]]] = {c: [] for c in mm.comp_nodes}
    for a, b in mm.inter_portals:
        ca, cb = mm.mg.component_of[a], mm.mg.component_of[b]
        comp_exits[ca].append((a, b, cb))
        comp_exits[cb].append((b, a, ca))

    macro_ckpt: SimSession | None = None
    smooth_l3_cache: set[int] | None = None

    def total_wm_charges_available(occ: frozenset[int] | set[int]) -> int:
        return sum(sim.team_wm_remaining(t) for t in (0, 1, 2)) + sum(cnt for w, cnt in mm.wm_towers if w not in occ)

    def is_macro_complete(occ: frozenset[int] | set[int]) -> bool:
        if any(c not in occ for c in mm.camps):
            return False
        if any(u not in occ for u in mm.wm_super_targets):
            return False
        if total_wm_charges_available(occ) > 0:
            return False
        if any(w not in occ for w in sup_tower_ids):
            return False
        if any(sim.team_has_supply(t) for t in (0, 1, 2)):
            return False
        return True

    def choose_paver_goal(tid: int, occ: frozenset[int] | set[int], other_paver_goals: set[int]) -> tuple[str, int] | None:
        pos = sim.s.team(tid).tile_id
        pos_comp = mm.mg.component_of[pos]
        d_pos = mm.bfs_dist(pos, use_tp=True)
        other_pavers = [t for t in (0, 1, 2) if t != tid and not sim.team_has_wm(t)]
        d_others = [mm.bfs_dist(sim.s.team(t).tile_id, use_tp=True) for t in other_pavers]

        rem_camps = [c for c in mm.camps if c not in occ]
        rem_supers = [u for u in mm.wm_super_targets if u not in occ]
        unpaved_supers = [u for u in rem_supers if not any(nb in occ for nb in mm.G.neighbors(u))]
        rem_sups = [w for w in sup_tower_ids if w not in occ]
        rem_wms = [w for w, _ in mm.wm_towers if w not in occ]
        active_wm_tids = [t for t in (0, 1, 2) if sim.team_has_wm(t)]
        camps_active = len(rem_camps) > 0

        cands: list[tuple[float, str, int]] = []

        # (A) URGENT STAGE-1 / STAGE-2 CAMPS ALWAYS COME FIRST!
        for c in rem_camps:
            if c in other_paver_goals:
                continue
            cc = mm.mg.component_of[c]
            if cc in remote_comp_set and cfg.remote_mode == "g4_defer" and sim.s.day <= mm.s2_end:
                continue
            dc = d_pos.get(c, 999)
            min_od = min((do.get(c, 999) for do in d_others), default=999)
            vor_pen = 22.0 if (min_od + 4 < dc) else 0.0
            same_comp_bonus = -10.0 if cc == pos_comp else 0.0
            # Strongest pull during Stage 1/2!
            pull = -60.0 if sim.s.day <= mm.s1_end else (-50.0 if sim.s.day <= mm.s2_end else -36.0)
            cands.append((pull + dc + vor_pen + same_comp_bonus, "CAP_CAMP", c))

        # (B) Early Supply Towers (huge instant food rebate that funds MORE Stage-1/2 camps!)
        for st in rem_sups:
            if st in other_paver_goals:
                continue
            ds = d_pos.get(st, 999)
            min_od = min((do.get(st, 999) for do in d_others), default=999)
            vor_pen = 22.0 if (min_od + 4 < ds) else 0.0
            if cfg.supply_early and ds <= 14:
                cands.append((-54.0 + ds + vor_pen, "CAP_SUP", st))
            elif not camps_active:
                cands.append((-24.0 + ds + vor_pen, "CAP_SUP", st))

        # (C) PAVE ADJACENT to ALL unpaved Super Targets (immediate priority once camps finish, OR Scroll bosses when nearby!)
        for u in unpaved_supers:
            if u in other_paver_goals:
                continue
            uc = mm.mg.component_of[u]
            if uc in remote_comp_set and cfg.remote_mode == "g4_defer" and sim.s.day <= mm.s2_end:
                continue
            du = d_pos.get(u, 999)
            min_od = min((do.get(u, 999) for do in d_others), default=999)
            vor_pen = 22.0 if (min_od + 5 < du) else 0.0
            same_comp_bonus = -10.0 if uc == pos_comp else 0.0
            if camps_active:
                # Only pave a super during camp blitz if it's a Scroll Boss or super close (<=8 steps)!
                if u in scroll_boss_set and du <= 14:
                    cands.append((-42.0 + du + vor_pen + same_comp_bonus, "PAVE_ADJ", u))
                elif du <= 6:
                    cands.append((-36.0 + du + vor_pen + same_comp_bonus, "PAVE_ADJ", u))
                else:
                    cands.append((-10.0 + du + vor_pen + same_comp_bonus, "PAVE_ADJ", u))
            else:
                prio = -38.0 if u in scroll_boss_set else -30.0
                cands.append((prio + du + vor_pen + same_comp_bonus, "PAVE_ADJ", u))

        # (D) First WM tower (when wm0 pre-Bagua): grab once camps finish or >=3 supers paved!
        paved_supers_cnt = len(rem_supers) - len(unpaved_supers)
        if not active_wm_tids and rem_wms and ((not camps_active) or (paved_supers_cnt >= 3 and sim.s.day >= mm.s1_end)):
            for wt in rem_wms:
                if wt not in other_paver_goals:
                    d_w = d_pos.get(wt, 999)
                    min_od = min((do.get(wt, 999) for do in d_others), default=999)
                    if not other_pavers or d_w <= min_od + 5:
                        cands.append((-32.0 + d_w, "CAP_WM", wt))

        # (E) Second WM tower: grab cleanly AFTER all camps are done (or early_split after S1 when <=3 camps left)!
        if active_wm_tids and rem_wms:
            ready_for_wm2 = (
                (not camps_active and (len(other_pavers) >= 1 or len(unpaved_supers) == 0))
                or (cfg.wm2_timing == "early_split" and sim.s.day >= mm.s1_end and len(rem_camps) <= 3 and len(other_pavers) >= 1)
            )
            if ready_for_wm2:
                for wt in rem_wms:
                    if wt not in other_paver_goals:
                        d_w = d_pos.get(wt, 999)
                        min_od = min((do.get(wt, 999) for do in d_others), default=999)
                        if not other_pavers or d_w <= min_od + 5 or len(unpaved_supers) == 0:
                            cands.append((-20.0 + d_w * 1.2, "CAP_WM", wt))

        # (F) Enter uncleared remote components ONLY AFTER all macros (or camps) are done!
        if not camps_active:
            for rc in mm.remote_comps:
                rem_rc = (hv_set & mm.comp_nodes[rc]) - occ - set(rem_supers)
                if rem_rc and pos_comp != rc:
                    best_ep = min((d_pos.get(a, 999) for a, _, cb in comp_exits.get(pos_comp, []) if cb == rc), default=999)
                    if best_ep < 999:
                        cands.append((10.0 + best_ep, "ENTER_REMOTE", rc))

        if not cands:
            return None
        cands.sort()
        return cands[0][1], cands[0][2]

    done_season = False
    while sim.s.day <= mm.season_days and not done_season:
        tp_today: set[tuple[int, int]] = set()
        for _step in range(55):
            if sim.s.food < 40:
                if sim.s.day >= mm.season_days:
                    done_season = True
                else:
                    sim.end_day()
                break

            acted = False
            occ = sim.s.occupied_tiles
            macro_done = is_macro_complete(occ)
            if macro_done and macro_ckpt is None:
                if return_macro_checkpoint:
                    macro_ckpt = sim.clone()
                _, smooth_l3_cache = build_smooth_target_set(mm, sim, hv_set, l3_set, l3_buffer_tiles=16)

            rem_camps_all = [c for c in mm.camps if c not in occ]
            rem_supers = [u for u in mm.wm_super_targets if u not in occ]
            wm_avail_tot = total_wm_charges_available(occ)
            protected_supers = set(rem_supers) if wm_avail_tot > 0 else set()
            rem_sup_towers = {w for w in sup_tower_ids if w not in occ}
            rem_wm_towers = {w for w, _ in mm.wm_towers if w not in occ}

            # =====================================================================
            # PHASE 1: WM HARVESTER TEAMS
            #   During Camp Blitz (rem_camps_all non-empty & day <= s2_end):
            #     ONLY spend food on Scroll-granting Lv6 bosses (refills scroll!) or cheap paved supers (<=100f OTM)!
            #     NEVER steal shared food on random L6 tiles while Stage-1/2 camps still need food!
            # =====================================================================
            wm_tids = [t for t in (0, 1, 2) if sim.team_has_wm(t)]
            if wm_tids:
                paved_supers = [u for u in rem_supers if any(nb in occ for nb in mm.G.neighbors(u))]
                if paved_supers:
                    non_iso_rem = [u for u in rem_supers if (u in scroll_boss_set) or super_iso.get(u, 0) < 24]
                    best_harv = None
                    for u in paved_supers:
                        is_sc_boss = u in scroll_boss_set
                        is_iso_corner = (not is_sc_boss) and super_iso.get(u, 0) >= 24
                        if is_iso_corner and non_iso_rem and sim.s.teleport_scrolls < 2 and len(wm_tids) < 2 and sim.s.day < 34:
                            continue
                        for tid in wm_tids:
                            pos = sim.s.team(tid).tile_id
                            mv_c, ops = sim.occ_portal_plan(pos, u)
                            if is_sc_boss:
                                use_sc = sim.s.teleport_scrolls > 0 and (mv_c >= 48 or ops is None)
                            else:
                                thresh = 110 if is_iso_corner else cfg.scroll_min_otm_food
                                use_sc = sim.s.teleport_scrolls > 0 and (mv_c >= thresh or ops is None)
                            eff_c = 0 if use_sc else mv_c
                            # During Stage-1/2 Camp Blitz, don't burn food on expensive non-scroll supers unless camps done!
                            if rem_camps_all and sim.s.day <= mm.s2_end and (not is_sc_boss) and (not use_sc) and eff_c > 120:
                                continue
                            tier = 0 if is_sc_boss else (2 if (is_iso_corner and len(rem_supers) > 1) else 1)
                            key = (tier, eff_c, -mm.wm_bonus[u], tid, u, use_sc)
                            if best_harv is None or key < best_harv:
                                best_harv = key
                    if best_harv is not None:
                        _, eff_c, _, tid, u, use_sc = best_harv
                        if use_sc:
                            if sim.scroll_and_resolve(tid, u, wait_days_if_needed=False):
                                acted = True
                        elif eff_c < 10**8:
                            has_unclaimed_scroll_boss = any(sb not in occ for sb in scroll_boss_set)
                            if eff_c <= 240 or (not has_unclaimed_scroll_boss) or sim.s.day >= 34:
                                ok_now, _, _ = sim.can_afford_occ_portal_now(tid, u)
                                if ok_now and sim.execute_occ_portal_capture(tid, u, wait_days_if_needed=False):
                                    acted = True
                if acted:
                    continue

                # 1b. Spend SURPLUS WM charges on L6 tiles ONLY AFTER all Camps are captured (zero food stealing!)
                surplus_wm = wm_avail_tot - len(rem_supers)
                if surplus_wm > 0 and (not rem_camps_all or sim.s.day > mm.s2_end):
                    for tid in wm_tids:
                        if not sim.team_has_wm(tid) or sim.team_ap_avail(tid) <= 0:
                            continue
                        pos = sim.s.team(tid).tile_id
                        adj_l6 = [v for v in mm.G.neighbors(pos) if v in l6_norm_set and v not in occ]
                        if adj_l6:
                            adj_l6.sort(key=lambda v: (
                                sum(1 for w in mm.G.neighbors(v) if w in l6_norm_set and w not in occ and w != pos) == 0,
                                sum(1 for w in mm.G.neighbors(v) if w in l6_norm_set and w not in occ and w != pos),
                                -mm.ev_ratio[v],
                            ))
                            if sim.can_afford_now(tid, adj_l6[0]) and sim.move_and_resolve(tid, adj_l6[0], wait_days_if_needed=False):
                                acted = True
                                break
                        elif len(rem_supers) == 0:
                            paved_l6 = [u for u in l6_norm_set if u not in occ and any(nb in occ for nb in mm.G.neighbors(u))]
                            if paved_l6:
                                best_l6 = None
                                for u in paved_l6:
                                    cl_deg = sum(1 for w in mm.G.neighbors(u) if w in l6_norm_set and w not in occ)
                                    mv_c, ops = sim.occ_portal_plan(pos, u)
                                    if ops is not None or sim.s.teleport_scrolls > 0:
                                        key = (0 if cl_deg >= 2 else 1, mv_c, -cl_deg, u)
                                        if best_l6 is None or key < best_l6:
                                            best_l6 = key
                                if best_l6 is not None:
                                    _, mv_c, _, u = best_l6
                                    if sim.s.teleport_scrolls > 0 and mv_c >= 100:
                                        if sim.scroll_and_resolve(tid, u, wait_days_if_needed=False):
                                            acted = True
                                            break
                                    elif mv_c < 10**8:
                                        ok_now, _, _ = sim.can_afford_occ_portal_now(tid, u)
                                        if ok_now and sim.execute_occ_portal_capture(tid, u, wait_days_if_needed=False):
                                            acted = True
                                            break
                    if acted:
                        continue

            # =====================================================================
            # PHASE 2: NON-WM PAVER / SUPPLY / SWEEPER TEAMS
            # =====================================================================
            paver_tids = [t for t in (0, 1, 2) if not sim.team_has_wm(t)]
            occ = sim.s.occupied_tiles
            rem_camps_all = [c for c in mm.camps if c not in occ]
            rem_supers = [u for u in mm.wm_super_targets if u not in occ]
            wm_avail_tot = total_wm_charges_available(occ)
            protected_supers = set(rem_supers) if wm_avail_tot > 0 else set()
            rem_sup_towers = {w for w in sup_tower_ids if w not in occ}
            rem_wm_towers = {w for w, _ in mm.wm_towers if w not in occ}
            base_avoid_paver = protected_supers | rem_wm_towers | rem_sup_towers

            for tid in paver_tids:
                pos = sim.s.team(tid).tile_id
                pos_comp = mm.mg.component_of[pos]

                # 2a. ACTIVE SUPPLY TEAM
                if sim.team_has_supply(tid):
                    sup_rem = sim.s.team(tid).buff("兵粮").remaining
                    supply_chains[tid] = [u for u in supply_chains[tid] if u not in occ and u not in base_avoid_paver]
                    if not supply_chains[tid]:
                        local_ch = _best_supply_chain(mm, pos, sup_rem, occ, base_avoid_paver)
                        best_ch = local_ch
                        if cfg.supply_remote_arb:
                            lval = sum(mm.supply_save[u] for u in local_ch)
                            q = deque([(pos, 0)])
                            vis = {pos}
                            chk = 0
                            while q and chk < 14:
                                u, dd = q.popleft()
                                if dd > 14:
                                    break
                                for v in mm.G.neighbors(u):
                                    if v in occ:
                                        if v not in vis:
                                            vis.add(v)
                                            q.append((v, dd + 1))
                                    elif dd >= 1 and mm.supply_save[v] >= 56 and v not in base_avoid_paver:
                                        chk += 1
                                        ch = [v] + _best_supply_chain(mm, v, sup_rem - 1, occ | {v}, base_avoid_paver)
                                        if sum(mm.supply_save[x] for x in ch) - dd * 8 > lval + 16:
                                            lval = sum(mm.supply_save[x] for x in ch) - dd * 8
                                            best_ch = ch
                                if u in mm.portals and u in occ:
                                    pb = mm.portals[u]
                                    if pb in occ and pb not in vis:
                                        vis.add(pb)
                                        q.append((pb, dd))
                        if not best_ch:
                            q = deque([(pos, 0)])
                            vis = {pos}
                            while q and not best_ch:
                                u, dd = q.popleft()
                                if dd > 16:
                                    break
                                for v in mm.G.neighbors(u):
                                    if v in occ:
                                        if v not in vis:
                                            vis.add(v)
                                            q.append((v, dd + 1))
                                    elif v not in base_avoid_paver and mm.supply_save[v] > 0:
                                        best_ch = [v]
                                        break
                        supply_chains[tid] = best_ch
                    if supply_chains[tid]:
                        nxt = supply_chains[tid][0]
                        ok_now, _, _ = sim.can_afford_occ_portal_now(tid, nxt)
                        if ok_now and sim.execute_occ_portal_capture(tid, nxt, wait_days_if_needed=False):
                            supply_chains[tid].pop(0)
                            acted = True
                            continue
                        continue

                # 2b. INSIDE A REMOTE COMPONENT (IRON LAW 1: NO SWEEPING WHILE CAMPS/MACROS REMAIN!)
                if pos_comp in remote_comp_set:
                    rc_nodes = mm.comp_nodes[pos_comp]
                    rc_camps = [c for c in mm.camps if c in rc_nodes and c not in occ]
                    rc_unpaved_supers = [u for u in rem_supers if u in rc_nodes and not any(nb in occ for nb in mm.G.neighbors(u))]
                    urgent_rc = [("CAP", c) for c in rc_camps] + [("PAVE_ADJ", u) for u in rc_unpaved_supers]
                    if urgent_rc:
                        urgent_rc.sort(key=lambda x: (0 if x[0] == "CAP" else 1, mm.bfs_dist(pos, False).get(x[1], 999)))
                        ukind, utgt = urgent_rc[0]
                        if not cur_path[tid] or cur_goal[tid] != (ukind, utgt):
                            cur_goal[tid] = (ukind, utgt)
                            av = set(base_avoid_paver) - ({utgt} if ukind == "CAP" else set())
                            w = _paver_weight_fn(mm, hv_set, l3_set, avoid=av, camp_blitz=(ukind == "CAP" and sim.s.day <= mm.s2_end))
                            p = mm.shortest_path_weighted(pos, utgt, weight_fn=w, occupied=occ, avoid=av, allow_tp=False)
                            if p and ukind == "PAVE_ADJ":
                                p = p[:-1]
                            cur_path[tid] = p[1:] if (p and len(p) >= 2) else []
                        while cur_path[tid] and cur_path[tid][0] in occ:
                            cur_path[tid].pop(0)
                        if cur_path[tid]:
                            nxt = cur_path[tid][0]
                            if sim.can_afford_now(tid, nxt) and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                                cur_path[tid].pop(0)
                                acted = True
                                continue
                        continue

                    # All camps & super-paves in THIS remote comp are DONE!
                    # Check if an adjacent remote comp STILL has uncaptured camps or unpaved supers!
                    ring_hops = []
                    for pa, pb, bc in comp_exits.get(pos_comp, []):
                        if bc in remote_comp_set and (tid, pa) not in tp_today:
                            has_need = any(c in mm.comp_nodes[bc] and c not in occ for c in mm.camps) or any(
                                u in mm.comp_nodes[bc] and not any(nb in occ for nb in mm.G.neighbors(u)) for u in rem_supers
                            )
                            if has_need:
                                ring_hops.append((mm.bfs_dist(pos, False).get(pa, 999), pa, pb))
                    if ring_hops:
                        ring_hops.sort()
                        _, pa, pb = ring_hops[0]
                        if pa in occ:
                            if sim.fixed_teleport(tid, pa, wait_days_if_needed=False):
                                tp_today.add((tid, pa))
                                tp_today.add((tid, pb))
                                cur_path[tid] = []
                                cur_goal[tid] = None
                                acted = True
                                continue
                        else:
                            w = _paver_weight_fn(mm, hv_set, l3_set, avoid=base_avoid_paver, camp_blitz=True)
                            p = mm.shortest_path_weighted(pos, pa, weight_fn=w, occupied=occ, avoid=base_avoid_paver, allow_tp=False)
                            if p and len(p) >= 2:
                                nxt = next((x for x in p[1:] if x not in occ), None)
                                if nxt and sim.can_afford_now(tid, nxt) and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                                    acted = True
                                    continue
                            continue

                    # IRON LAW 1: If start_comp STILL has uncaptured camps or unpaved supers / supply / WM towers:
                    start_pavers = [t for t in paver_tids if t != tid and mm.mg.component_of[sim.s.team(t).tile_id] == mm.start_comp]
                    start_camps = [c for c in rem_camps_all if mm.mg.component_of[c] == mm.start_comp]
                    start_unpaved = [u for u in rem_supers if mm.mg.component_of[u] == mm.start_comp and not any(nb in occ for nb in mm.G.neighbors(u))]
                    start_needs_work = bool(start_camps or start_unpaved or rem_sup_towers or rem_wm_towers)
                    if start_needs_work:
                        # If NO paver is in start_comp OR (blitz_exit mode & start_camps >= 2): exit to start_comp immediately!
                        if (not start_pavers) or (cfg.remote_mode == "blitz_exit" and len(start_camps) >= 2):
                            exits_to_start = [
                                (mm.bfs_dist(pos, False).get(pa, 999), pa, pb)
                                for pa, pb, bc in comp_exits.get(pos_comp, [])
                                if bc == mm.start_comp and (tid, pa) not in tp_today
                            ]
                            if exits_to_start:
                                exits_to_start.sort()
                                _, pa, pb = exits_to_start[0]
                                if pa in occ:
                                    if sim.fixed_teleport(tid, pa, wait_days_if_needed=False):
                                        tp_today.add((tid, pa))
                                        tp_today.add((tid, pb))
                                        cur_path[tid] = []
                                        cur_goal[tid] = None
                                        acted = True
                                        continue
                                else:
                                    w = _paver_weight_fn(mm, hv_set, l3_set, avoid=base_avoid_paver, camp_blitz=True)
                                    p = mm.shortest_path_weighted(pos, pa, weight_fn=w, occupied=occ, avoid=base_avoid_paver, allow_tp=False)
                                    if p and len(p) >= 2:
                                        nxt = next((x for x in p[1:] if x not in occ), None)
                                        if nxt and sim.can_afford_now(tid, nxt) and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                                            acted = True
                                            continue
                                continue
                        # Otherwise (another paver IS finishing start_comp's camps/macros!), PAUSE inside remote comp
                        # (spend 0 food!) so 100% of daily food goes to finishing ALL macros fast!
                        if not macro_done and sim.s.day < 38:
                            continue

                    # Macro complete! Sweep ALL remaining HV/L3 tiles inside remote comp in 1 clean 0-OTM pass!
                    rc_hv = (hv_set & rc_nodes) - base_avoid_paver
                    rc_l3 = ((smooth_l3_cache if smooth_l3_cache is not None else l3_set) & rc_nodes) - base_avoid_paver
                    if (rc_hv | rc_l3) - occ:
                        nxt = pick_articulation_free_step(
                            sim, mm, tid, rc_hv, rc_l3,
                            avoid=base_avoid_paver, reserved_leaves=reserved_leaves,
                            sector_pref=None, strat=default_strat, center_rc=comp_centers[pos_comp],
                        )
                        if nxt is not None and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                            acted = True
                            continue
                        continue

                    best_exit = None
                    for pa, pb, bc in comp_exits.get(pos_comp, []):
                        if (tid, pa) in tp_today:
                            continue
                        rem_b = len((hv_set & mm.comp_nodes[bc]) - occ - base_avoid_paver)
                        if bc in remote_comp_set and rem_b == 0:
                            continue
                        key = (0 if (bc in remote_comp_set and rem_b > 0) else 1, mm.bfs_dist(pos, False).get(pa, 999), pa, pb)
                        if best_exit is None or key < best_exit:
                            best_exit = key
                    if best_exit is not None:
                        _, _, pa, pb = best_exit
                        if pa in occ:
                            if sim.fixed_teleport(tid, pa, wait_days_if_needed=False):
                                tp_today.add((tid, pa))
                                tp_today.add((tid, pb))
                                cur_path[tid] = []
                                cur_goal[tid] = None
                                acted = True
                                continue
                        else:
                            w = _paver_weight_fn(mm, hv_set, l3_set, avoid=base_avoid_paver, camp_blitz=False)
                            p = mm.shortest_path_weighted(pos, pa, weight_fn=w, occupied=occ, avoid=base_avoid_paver, allow_tp=False)
                            if p and len(p) >= 2:
                                nxt = next((x for x in p[1:] if x not in occ), None)
                                if nxt and sim.can_afford_now(tid, nxt) and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                                    acted = True
                                    continue
                    continue

                # 2c. IN START COMPONENT: Dynamic Macro Goal Execution
                g = cur_goal[tid]
                if g is not None:
                    gkind, gtgt = g
                    if gkind in ("CAP_CAMP", "CAP_SUP", "CAP_WM") and gtgt in occ:
                        cur_goal[tid] = None
                        cur_path[tid] = []
                    elif gkind == "PAVE_ADJ" and (gtgt in occ or any(nb in occ for nb in mm.G.neighbors(gtgt))):
                        cur_goal[tid] = None
                        cur_path[tid] = []
                    elif gkind == "ENTER_REMOTE" and not ((hv_set & mm.comp_nodes[gtgt]) - occ - base_avoid_paver):
                        cur_goal[tid] = None
                        cur_path[tid] = []

                if cur_goal[tid] is None:
                    other_goals = {cur_goal[t][1] for t in paver_tids if t != tid and cur_goal[t] is not None}
                    cur_goal[tid] = choose_paver_goal(tid, occ, other_goals)
                    cur_path[tid] = []

                if cur_goal[tid] is not None:
                    gkind, gtgt = cur_goal[tid]
                    if gkind == "ENTER_REMOTE":
                        entries = sorted(
                            (mm.bfs_dist(pos, False).get(pa, 999), pa, pb)
                            for pa, pb, cb in comp_exits.get(pos_comp, [])
                            if cb == gtgt
                        )
                        if entries:
                            _, pa, pb = entries[0]
                            if pa in occ and (tid, pa) not in tp_today:
                                if sim.fixed_teleport(tid, pa, wait_days_if_needed=False):
                                    tp_today.add((tid, pa))
                                    tp_today.add((tid, pb))
                                    cur_goal[tid] = None
                                    cur_path[tid] = []
                                    acted = True
                                    continue
                            elif pa not in occ:
                                if not cur_path[tid] or cur_path[tid][-1] != pa:
                                    w = _paver_weight_fn(mm, hv_set, l3_set, avoid=base_avoid_paver, camp_blitz=sim.s.day <= mm.s2_end)
                                    p = mm.shortest_path_weighted(pos, pa, weight_fn=w, occupied=occ, avoid=base_avoid_paver, allow_tp=False)
                                    cur_path[tid] = p[1:] if (p and len(p) >= 2) else []
                                while cur_path[tid] and cur_path[tid][0] in occ:
                                    cur_path[tid].pop(0)
                                if cur_path[tid]:
                                    nxt = cur_path[tid][0]
                                    if sim.can_afford_now(tid, nxt) and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                                        cur_path[tid].pop(0)
                                        acted = True
                                        continue
                        continue

                    if not cur_path[tid]:
                        av = set(base_avoid_paver) - ({gtgt} if gkind in ("CAP_CAMP", "CAP_SUP", "CAP_WM") else set())
                        prot_sup = mm.supply_reserved_tiles if (rem_sup_towers and gkind != "CAP_SUP") else frozenset()
                        use_blitz = (gkind == "CAP_CAMP") or (bool(rem_camps_all) and sim.s.day <= mm.s2_end)
                        w = _paver_weight_fn(mm, hv_set, l3_set, avoid=av, camp_blitz=use_blitz, protect_sup=prot_sup)
                        p = mm.shortest_path_weighted(pos, gtgt, weight_fn=w, occupied=occ, avoid=av, allow_tp=True)
                        if p and gkind == "PAVE_ADJ":
                            p = p[:-1]
                        if not p or len(p) < 2:
                            cur_goal[tid] = None
                            continue
                        cur_path[tid] = p[1:]

                    while cur_path[tid]:
                        nxt = cur_path[tid][0]
                        pos = sim.s.team(tid).tile_id
                        if nxt == pos:
                            cur_path[tid].pop(0)
                            continue
                        if pos in mm.portals and mm.portals[pos] == nxt:
                            if (tid, pos) in tp_today:
                                break
                            if sim.fixed_teleport(tid, pos, wait_days_if_needed=False):
                                tp_today.add((tid, pos))
                                tp_today.add((tid, nxt))
                                cur_path[tid].pop(0)
                                acted = True
                            break
                        if nxt in occ:
                            if len(cur_path[tid]) >= 2 and nxt in mm.portals and mm.portals[nxt] == cur_path[tid][1]:
                                if (tid, nxt) in tp_today:
                                    break
                                if sim.fixed_teleport(tid, nxt, wait_days_if_needed=False):
                                    tp_today.add((tid, nxt))
                                    tp_today.add((tid, cur_path[tid][1]))
                                    cur_path[tid].pop(0)
                                    cur_path[tid].pop(0)
                                    acted = True
                                break
                            cur_path[tid].pop(0)
                            continue
                        if nxt != gtgt:
                            adj_bonus = [v for v in mm.G.neighbors(pos) if v not in occ and v not in base_avoid_paver and mm.d.tiles[v].type in (306, 302)]
                            if adj_bonus and sim.can_afford_now(tid, adj_bonus[0]):
                                if sim.move_and_resolve(tid, adj_bonus[0], wait_days_if_needed=False):
                                    acted = True
                                    break
                        if sim.can_afford_now(tid, nxt):
                            if sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                                cur_path[tid].pop(0)
                                acted = True
                            break
                        break
                    if acted or cur_path[tid]:
                        continue

                # 2d. ALL MACRO MISSIONS DONE -> SMOOTH-POLYGON ARTICULATION-FREE 0-OTM SWEEP!
                #     IRON LAW 1: Do not steal food sweeping while camps are still active!
                if rem_camps_all and sim.s.day <= mm.s2_end:
                    continue
                comp_hv = (hv_set & mm.comp_nodes[pos_comp]) - base_avoid_paver
                comp_l3 = ((smooth_l3_cache if smooth_l3_cache is not None else l3_set) & mm.comp_nodes[pos_comp]) - base_avoid_paver
                if rem_wm_towers and len(l6_norm_set - occ) <= 14:
                    comp_hv = comp_hv - l6_norm_set
                nxt = pick_articulation_free_step(
                    sim, mm, tid, comp_hv, comp_l3,
                    avoid=base_avoid_paver, reserved_leaves=reserved_leaves,
                    sector_pref=sectors[tid], strat=default_strat, center_rc=comp_centers[pos_comp],
                )
                if nxt is not None and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                    acted = True
                    continue

            if not acted:
                if sim.s.day >= mm.season_days:
                    _run_endgame_frontier_polish(sim, mm)
                    done_season = True
                    break
                sim.end_day()
                break
        else:
            if sim.s.day >= mm.season_days:
                _run_endgame_frontier_polish(sim, mm)
                done_season = True
            else:
                sim.end_day()

    sim.close_remaining_days()
    meta: dict[str, Any] = {
        "cfg": cfg.name,
        "pure_exp": sim.pure_exp(),
        "food_left": sim.s.food,
        "wm": sim.wm_gained,
        "camp": sim.camp_food_gained,
        "supply_saved": sim.supply_saved,
        "otm": sim.total_otm,
        "occ": len(sim.s.occupied_tiles),
        "bagua_day": sim.bagua_day,
        "scrolls_left": sim.s.teleport_scrolls,
        "macro_done_day": macro_ckpt.s.day if macro_ckpt is not None else None,
        "macro_done_otm": macro_ckpt.total_otm if macro_ckpt is not None else None,
    }
    if return_macro_checkpoint:
        meta["_macro_ckpt"] = macro_ckpt
        meta["_hv_set"] = hv_set
        meta["_l3_set"] = l3_set
    return sim, meta


def default_macro_configs() -> list[MacroConfig]:
    return [
        MacroConfig("blitzPause_supEarly_wm2After", remote_mode="blitz_pause", supply_early=True, wm2_timing="after_camps", scroll_min_otm_food=150),
        MacroConfig("blitzExit_supEarly_wm2After", remote_mode="blitz_exit", supply_early=True, wm2_timing="after_camps", scroll_min_otm_food=150),
        MacroConfig("blitzPause_supEarly_wm2Split", remote_mode="blitz_pause", supply_early=True, wm2_timing="early_split", scroll_min_otm_food=150),
        MacroConfig("blitzPause_supLateArb_wm2After", remote_mode="blitz_pause", supply_early=False, supply_remote_arb=True, wm2_timing="after_camps", scroll_min_otm_food=150),
        MacroConfig("g4def_supEarly_wm2After", remote_mode="g4_defer", supply_early=True, wm2_timing="after_camps", scroll_min_otm_food=150),
    ]
