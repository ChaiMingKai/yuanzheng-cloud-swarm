"""Map-agnostic Lv1 (0-Buy) Stage-2 Macro Engine: Fast-Lv190 Burst, S1/S2 Camps & Stacked Supply+WM.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Addresses the two biggest Stage-2 leaks specific to Lv1 (`purchase_exp = 0`):
  1. Early Lv140/Lv190 Rollover Acceleration:
     Standard Lv190 macros (`defer_wm_to_exact_dp=True`) defer +7,000+ EXP of Bosses & 901 Trainings
     until Day 33..40 (neutral at Lv190, but costs 1,000-2,000 rollover food at Lv1!).
     Here we evaluate BOTH early/mid-S2 opportunistic WM+Training/Boss bursts (hitting Lv190 around
     Day 18..22!) AND clean single-pass sector/hybrid/logistics macros, scored by TRUE realized +
     projected rollover food (`project_lv1_remaining_food`).
  2. Stacked Supply (-40%) + Bagua (-20%) + War Merit (+40%) & Mobile-Supply Modes:
     - `stack_boss_l6`: Clears 0-challenge 901 Trainings BEFORE picking up Supply, then stacks
       Supply + War Merit onto Bosses (80f saved + 40% WM!) and L6 clusters (60f saved + 24 WM!).
     - `leave_mobile`: Leaves unclaimed Supply tower(s) for Stage-3 CP-SAT `fourth_circuit`
       (`_add_supply_flow`) to capture at 0 detour OTM!
     - `sector` / `hybrid` / `logistics_rethread`: Proven low-OTM regional pavers adapted to Lv1.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from solver.core.model import MapModel, SimSession
from solver.macro.logistics import run_macro
from solver.macro.scorer import _count_camp_stages, compute_net_positive_targets, score_macro_state, select_diverse_macros
from solver.macro.sector import (
    HybridMacroConfig,
    HybridMacroPlanner,
    SectorMacroConfig,
    SectorMacroPlanner,
    WingMacroConfig,
    _best_local_drain_chain,
    _is_open,
    _live_occ_portal_path_with_hop_cap,
    _neg_ev_avoid_set,
    _open_remaining_gates_with_wing,
    execute_live_coupled_wm_harvest,
    refine_postbagua_macro,
    rethread_and_harvest,
    run_wing_macro,
)
from solver.breakthrough.lv1_progression import Lv1Session, get_lv1_breakpoints, project_lv1_remaining_food


def _as_lv1_session(sim: SimSession) -> Lv1Session:
    if isinstance(sim, Lv1Session):
        return sim.clone()
    c = Lv1Session.__new__(Lv1Session)
    c.__dict__.update(sim.clone().__dict__)
    c.hold_weekly_for_birth = False
    c.unlock_days = getattr(sim, "unlock_days", {})
    c.tier_days = getattr(sim, "tier_days", {})
    return c


def _drain_supply_on_best_local(sim: SimSession, tid: int, max_otm: int = 72) -> None:
    """Drain any remaining Supply (`兵粮`) charges on `tid` onto highest `supply_save` L6/L5/Boss/L4 chain."""
    mm = sim.mm
    lam = mm.marginal_ev_cutoff
    neg = _neg_ev_avoid_set(mm)
    wm_keys = set(dict(mm.wm_towers))
    sup_keys = set(dict(mm.supply_towers))
    camps = set(mm.camps)
    trainings = set(mm.trainings)

    for _ in range(16):
        rem = sim.s.team(tid).buff_remaining("兵粮")
        if rem <= 0 or sim.eng.season_over(sim.s):
            break
        occ = sim.s.occupied_tiles
        pos = sim.s.team(tid).tile_id
        # Never waste Supply on 901 (0 save), 302 (0 save), 305 (0 save + hop burn), 306 (0 save), or unclaimed towers!
        forbid = wm_keys | sup_keys | camps | trainings | neg
        if not sim.team_has_wm(tid):
            # Don't burn unbuffed Bosses if WM towers/charges still exist for them
            rem_wm_total = sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams) + sum(
                k for w, k in mm.wm_towers if w not in occ
            )
            if rem_wm_total > 0:
                forbid = forbid | set(mm.bosses)

        # Find reachable frontier tiles within `max_otm` occupied walk (0 portal hops so we never burn a charge!)
        cands: list[tuple[float, int, int]] = []
        frontier = {
            v for u in occ if mm.mg.component_of[u] == mm.mg.component_of[pos]
            for v in mm.G.neighbors(u)
            if v not in occ and v not in forbid and mm.supply_save[v] > 0
        }
        for v in frontier:
            res_p = _live_occ_portal_path_with_hop_cap(sim, pos, v, max_hops=0)
            if res_p is None:
                continue
            otm_f, _, _ = res_p
            if otm_f > max_otm:
                continue
            # Lookahead 2 steps for contiguous L6/L5 save!
            nb_save = max(
                (mm.supply_save[w] for w in mm.G.neighbors(v) if w not in occ and w not in forbid),
                default=40,
            )
            ev_loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / lam)
            val = float(mm.supply_save[v]) + (0.45 * nb_save if rem >= 2 else 0.0) - 0.65 * ev_loss - float(otm_f)
            cands.append((val, otm_f, v))

        if not cands:
            break
        cands.sort(key=lambda x: (-x[0], x[1], x[2]))
        _, _, pick = cands[0]
        # Walk occupied tiles (0 portal hops!) and capture `pick`
        occ_nbs = [nb for nb in mm.G.neighbors(pick) if nb in occ and mm.mg.component_of[nb] == mm.mg.component_of[pos]]
        if not occ_nbs:
            break
        best_nb = min(
            occ_nbs,
            key=lambda nb: (_live_occ_portal_path_with_hop_cap(sim, pos, nb, max_hops=0) or (10**8, 0, []))[0],
        )
        while sim.s.day < mm.playable_days:
            if best_nb != sim.s.team(tid).tile_id:
                if not sim.move_to_occupied(tid, best_nb, wait_days_if_needed=False):
                    sim.end_day()
                    continue
            if sim.can_afford_now(tid, pick) and sim.move_and_resolve(tid, pick, wait_days_if_needed=False):
                break
            if sim.s.day >= mm.playable_days - 2:
                return
            sim.end_day()


def execute_stacked_supply_wm_harvest(
    sim: SimSession,
    *,
    allow_l5_bridge: bool = True,
    stack_supply: bool = True,
    claim_remaining_supply: bool = True,
) -> bool:
    """Execute Coupled WM Harvest while stacking Supply (`兵粮`) onto Bosses (80f!) & L6s (60f!).

    Critical ordering rule derived from canonical costs:
      - `901` Training Grounds have `0` challenge cost (`supply_save = 0`) and `0 AP`, YET first-clear
        consumes 1 strategic buff charge (`_consume_strategic`)!
      - Therefore, any active WM carrier clears open `901` Trainings FIRST (earning +728 EXP in 0 AP!),
        and THEN picks up an open Supply tower (`兵粮`) right before hitting `202` Bosses (`+80f` Supply
        save + `+400/+200` WM EXP!) and `L6` clusters (`+60f` Supply save + `+24` WM EXP!)!
    """
    mm = sim.mm
    if stack_supply:
        # Step 1: If any carrier already holds WM (or can claim a WM tower with <= 16f OTM) and an open
        # 901 Training is reachable with 0 portal hops, clear 901s FIRST before touching Supply!
        for tid in sorted(sim.s.unlocked_team_ids):
            if sim.team_has_wm(tid) and not sim.team_has_supply(tid):
                for tr in sorted(mm.trainings):
                    if tr not in sim.s.occupied_tiles and _is_open(mm, sim.s.occupied_tiles, tr):
                        rp = _live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, tr, max_hops=0)
                        if rp is not None and rp[0] <= 56 and sim.team_wm_remaining(tid) >= 2:
                            occ_nb = min(
                                (nb for nb in mm.G.neighbors(tr) if nb in sim.s.occupied_tiles),
                                key=lambda nb: (_live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, nb, max_hops=0) or (10**8, 0, []))[0],
                            )
                            if sim.move_to_occupied(tid, occ_nb, wait_days_if_needed=True):
                                sim.move_and_resolve(tid, tr, wait_days_if_needed=True)

        # Step 2: Check if an unclaimed open Supply tower can be picked up by a carrier that is about
        # to run WM Bosses + L6s (only when remaining 901s won't eat Supply charges, or <= 1 901 left)!
        rem_bosses = [b for b in mm.bosses if b not in sim.s.occupied_tiles and _is_open(mm, sim.s.occupied_tiles, b)]
        rem_901s = [tr for tr in mm.trainings if tr not in sim.s.occupied_tiles]
        unclaimed_sups = [s for s, _ in mm.supply_towers if s not in sim.s.occupied_tiles and _is_open(mm, sim.s.occupied_tiles, s)]
        if unclaimed_sups and len(rem_bosses) >= 2 and len(rem_901s) <= 1:
            # Pick best (team, supply_tower) with low OTM entry on same component as unclaimed WM or carrier!
            best_pair = None
            for sup_u in unclaimed_sups:
                for tid in sorted(sim.s.unlocked_team_ids):
                    if sim.team_has_supply(tid):
                        continue
                    # Don't burn a WM charge on picking up Supply unless plenty of spare WM charges exist
                    rp = _live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, sup_u, max_hops=0)
                    if rp is None or rp[0] > 64:
                        continue
                    wm_pen = 18 if sim.team_has_wm(tid) else 0
                    key = (rp[0] + wm_pen, tid, sup_u)
                    if best_pair is None or key < best_pair[0]:
                        best_pair = (key, tid, sup_u)
            if best_pair is not None:
                _, tid_s, sup_pick = best_pair
                occ_nb = min(
                    (nb for nb in mm.G.neighbors(sup_pick) if nb in sim.s.occupied_tiles),
                    key=lambda nb: (_live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid_s).tile_id, nb, max_hops=0) or (10**8, 0, []))[0],
                )
                if sim.move_to_occupied(tid_s, occ_nb, wait_days_if_needed=True):
                    sim.move_and_resolve(tid_s, sup_pick, wait_days_if_needed=True)

    ok = execute_live_coupled_wm_harvest(sim, allow_l5_bridge=allow_l5_bridge)

    # Step 3: Drain any remaining active Supply charges (and optionally claim remaining Supply towers)
    for tid in sorted(sim.s.unlocked_team_ids):
        if sim.team_has_supply(tid):
            _drain_supply_on_best_local(sim, tid, max_otm=72)

    if claim_remaining_supply:
        for sup_u, _ in mm.supply_towers:
            if sup_u not in sim.s.occupied_tiles and _is_open(mm, sim.s.occupied_tiles, sup_u):
                best_t = min(
                    sim.s.unlocked_team_ids,
                    key=lambda t: (_live_occ_portal_path_with_hop_cap(sim, sim.s.team(t).tile_id, sup_u, max_hops=1) or (10**8, 0, []))[0],
                )
                if sim.execute_occ_portal_capture(best_t, sup_u, wait_days_if_needed=True):
                    _drain_supply_on_best_local(sim, best_t, max_otm=72)
    return ok


@dataclass(frozen=True)
class Lv1FastMacroConfig:
    name: str
    base_kind: str                    # "sector" | "hybrid" | "wing" | "logistics"
    supply_policy: str                # "stack_boss_l6" | "leave_mobile" | "on_route"
    early_lv190_burst: bool           # trigger mid-paving WM burst on open 901/ScrollBoss while level < 190
    s1_focus_pad: int = 3
    urgency: float = 9.5
    interior_w: float = 1.45
    occ_mult: float = 1.75
    s2_cliff_w: float = 240.0
    wm_l5_bridge: bool = True
    wing_design: int = 15
    logistics_variant: int = 312


def _try_mid_s2_lv190_burst(sim: SimSession) -> bool:
    """While `s.exp < max_food_exp` (Lv190), opportunistically fire zero/low-OTM WM bursts!

    1. If a carrier ALREADY holds WM and an open `901` Training (`+728 EXP`, `0 AP`!) is reachable
       with 0 portal hops and `<= 32f` OTM, grab it IMMEDIATELY (+7 levels today!).
    2. If a carrier ALREADY holds WM, `teleport_scrolls >= 1`, and an open Lv6 Scroll Boss (`+1,400 EXP`,
       refunds `+1` scroll -> net `0` scroll cost, `0` OTM!) has an adjacent L6 drain cluster for any
       leftover charges, scroll onto the Lv6 Boss immediately (+14 levels today AND unfreezes carrier!).
    """
    mm = sim.mm
    bp = get_lv1_breakpoints(mm)
    if sim.s.exp >= bp["max_food_exp"]:
        return False

    occ = sim.s.occupied_tiles
    acted = False
    for tid in sorted(sim.s.unlocked_team_ids):
        rem_wm = sim.team_wm_remaining(tid)
        if rem_wm <= 0:
            continue
        # 1. Instant 0-AP 901 Training burst (+728 EXP!)
        if not sim.team_has_supply(tid):
            for tr in sorted(mm.trainings):
                if tr not in occ and _is_open(mm, occ, tr):
                    rp = _live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, tr, max_hops=0)
                    if rp is not None and rp[0] <= 40 and sim.s.food >= rp[0] + mm.post_cost[tr]:
                        occ_nb = min(
                            (nb for nb in mm.G.neighbors(tr) if nb in occ),
                            key=lambda nb: (_live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, nb, max_hops=0) or (10**8, 0, []))[0],
                        )
                        if occ_nb == sim.s.team(tid).tile_id or sim.move_to_occupied(tid, occ_nb, wait_days_if_needed=False):
                            if sim.move_and_resolve(tid, tr, wait_days_if_needed=False):
                                return True

        # 2. Net-0-scroll 0-OTM Lv6 Scroll Boss burst (+1,400 EXP + unfreeze!)
        if sim.s.teleport_scrolls >= 1 and sim.team_ap_avail(tid) >= 1:
            unclaimed_wt = sum(k for w, k in mm.wm_towers if w not in occ)
            unclaimed_sup = set(mm.wm_super_targets) - occ
            if unclaimed_wt >= len(unclaimed_sup):
                avoid_d = set(mm.wm_super_targets) | set(dict(mm.wm_towers)) | set(dict(mm.supply_towers)) | set(mm.camps)
                for sb in sorted(mm.scroll_bosses):
                    if sb in occ or not _is_open(mm, occ, sb):
                        continue
                    if sb not in sim.eng.flying_targets(sim.s, tid):
                        continue
                    if rem_wm == 1 or _best_local_drain_chain(mm, occ, sb, rem_wm - 1, min_level=6, avoid=avoid_d):
                        if sim.scroll_and_resolve(tid, sb, wait_days_if_needed=False):
                            return True
    return acted


def run_lv1_custom_sector_macro(base_sim: SimSession, cfg: Lv1FastMacroConfig) -> SimSession | None:
    """Run a custom Lv1-aware Sector/Hybrid/Wing macro with optional Early-Lv190 Burst & Stacked Supply."""
    sim = _as_lv1_session(base_sim)
    mm = sim.mm
    leave_sup_mobile = (cfg.supply_policy == "leave_mobile")
    stack_sup = (cfg.supply_policy == "stack_boss_l6")

    if cfg.base_kind == "wing":
        wcfg = WingMacroConfig(
            name=cfg.name,
            wing_design=cfg.wing_design,
            defer_wm=True,
            s2_camp_boost=65.0,
            delay_supply_to_s2=True,
            early_unfreeze=True,
            prioritize_scroll_gate=cfg.early_lv190_burst,
            wm_l5_bridge=cfg.wm_l5_bridge,
        )
        run_wing_macro(sim, wcfg)
        return sim.to_sim_session()

    if cfg.base_kind == "logistics":
        s_log = sim.to_sim_session()
        run_macro(s_log, variant=cfg.logistics_variant)
        return s_log

    # Custom step-by-step SectorMacroPlanner / HybridMacroPlanner loop with Lv1 burst & Supply control!
    if cfg.base_kind == "hybrid":
        hcfg = HybridMacroConfig(
            name=cfg.name,
            urgency=cfg.urgency,
            interior_w=cfg.interior_w,
            occ_mult=cfg.occ_mult,
            s1_focus_pad=cfg.s1_focus_pad,
            camp_lateness_w=0.35,
            s2_cliff_w=cfg.s2_cliff_w,
            makespan_w=0.40,
            supply_after_s1=True,
            early_unfreeze=True,
            prioritize_scroll_gate=cfg.early_lv190_burst,
            wm_l5_bridge=cfg.wm_l5_bridge,
        )
        runner = HybridMacroPlanner(sim, hcfg)
        if leave_sup_mobile or stack_sup:
            # Do NOT force pavers onto Supply towers during paving; only open their gates if stacking!
            orig_sup = dict(runner.supply)
            runner.supply = {}
            if stack_sup:
                runner.high = runner.high | set(orig_sup.keys())
        max_day = min(mm.season_days - 8, mm.s2_end + 30)
        while sim.s.day <= max_day and not sim.eng.season_over(sim.s):
            if cfg.early_lv190_burst and _try_mid_s2_lv190_burst(sim):
                runner.jobs_key = None
                continue
            rem_camps = runner.camps - runner.occ
            rem_gates = {u for u in (runner.high | runner.wm.keys()) if not runner.is_open(u)}
            rem_sup = runner.supply.keys() - runner.occ
            has_sup_buff = any(sim.team_has_supply(t) for t in runner.teams)
            if not rem_camps and not rem_gates and not rem_sup and not has_sup_buff and not runner._unfreezing_teams:
                break
            if runner._try_early_unfreeze():
                continue
            unfrz_prog = False
            for ut in sorted(list(runner._unfreezing_teams)):
                if runner._step_unfreezing(ut):
                    unfrz_prog = True
                    break
            if unfrz_prog:
                continue
            pavers = [t for t in runner.teams if not sim.team_has_wm(t)]
            if not pavers:
                break
            runner._plan_jobs(pavers)
            pavers.sort(key=lambda t: (-sim.team_ap_avail(t), t))
            acted = False
            for t in pavers:
                if runner._pave(t):
                    acted = True
                    break
            if acted:
                continue
            if any(not runner.jobs[t] and sim.team_ap_avail(t) > 0 for t in pavers) and any(len(runner.jobs[t]) >= 2 for t in pavers):
                runner.jobs_key = None
                runner._plan_jobs(pavers)
                for t in sorted(pavers, key=lambda x: (-sim.team_ap_avail(x), x)):
                    if runner._pave(t):
                        acted = True
                        break
                if acted:
                    continue
            if sim.s.day >= max_day:
                break
            sim.end_day()

        execute_stacked_supply_wm_harvest(
            sim,
            allow_l5_bridge=cfg.wm_l5_bridge,
            stack_supply=stack_sup,
            claim_remaining_supply=not leave_sup_mobile,
        )
        return sim.to_sim_session()

    # SectorMacroPlanner with Lv1 hooks
    scfg = SectorMacroConfig(
        name=cfg.name,
        urgency=cfg.urgency,
        interior_w=cfg.interior_w,
        cut_strength=0.5,
        occ_mult=cfg.occ_mult,
        s1_focus_pad=cfg.s1_focus_pad,
        camp_lateness_w=0.28,
        s1_cliff_w=75.0,
        s2_cliff_w=cfg.s2_cliff_w,
        makespan_w=0.38,
        supply_mode="post_s2" if (leave_sup_mobile or stack_sup) else "post_s1",
        supply_max_otm=84,
        early_unfreeze=True,
        prioritize_scroll_gate=cfg.early_lv190_burst,
        wm_l5_bridge=cfg.wm_l5_bridge,
    )
    srunner = SectorMacroPlanner(sim, scfg)
    if leave_sup_mobile or stack_sup:
        orig_sup_s = dict(srunner.supplies)
        srunner.supplies = {}
        if stack_sup:
            srunner.supers = srunner.supers | set(orig_sup_s.keys())

    ap_cap = int(mm.d.season["max_action_storage"])
    ap_rec = int(mm.d.season["daily_action_recovery"])
    max_macro_day = min(mm.season_days - 10, mm.s2_end + 32)
    while sim.s.day <= max_macro_day and not sim.eng.season_over(sim.s):
        if cfg.early_lv190_burst and _try_mid_s2_lv190_burst(sim):
            srunner._plan_sig = None
            continue
        rem_camps = srunner.camps - srunner.occ
        rem_gates = {u for u in (srunner.supers | srunner.wms.keys()) if not _is_open(mm, srunner.occ, u)}
        rem_sup = srunner.supplies.keys() - srunner.occ
        cold = [t for t in srunner.teams if not sim.team_has_wm(t)]
        if not cold and not srunner._unfreezing_teams:
            break
        if srunner._try_early_scroll_unfreeze():
            continue
        unfrz_prog = False
        for ut in sorted(list(srunner._unfreezing_teams)):
            if srunner._step_unfreezing_carrier(ut):
                unfrz_prog = True
                break
        if unfrz_prog:
            continue
        unparked_wm = {
            w for w in srunner.wms
            if w not in srunner.occ
            and not any(w in mm.G.neighbors(srunner.pos(t)) for t in srunner.teams if not sim.team_has_wm(t))
            and not _is_open(mm, srunner.occ, w)
        }
        if not rem_camps and not rem_gates and not rem_sup and not unparked_wm:
            break
        srunner._plan_sectors(cold)
        urgent = bool(rem_camps) and sim.s.day <= mm.s2_end

        def team_prio(t: int) -> tuple:
            ap = sim.team_ap_avail(t)
            if ap <= 0 or not srunner.sector_q[t]:
                return (3, 0, 0, t)
            ovf = 0 if ap > ap_cap - ap_rec else 1
            next_u = srunner.sector_q[t][0][1]
            return (ovf, -len(srunner.sector_q[t]), srunner.dist(srunner.pos(t)).get(next_u, 999), t)

        prog = False
        for t in sorted(cold, key=team_prio):
            if srunner.sector_q[t] and srunner._step_paver(t, urgent=urgent):
                prog = True
                break
        if prog:
            continue
        idle = [t for t in cold if not srunner.sector_q[t] and sim.team_ap_avail(t) > 0]
        if idle and any(len(srunner.sector_q[h]) >= 2 for h in cold):
            srunner._plan_sig = None
            srunner._plan_sectors(cold)
            for t in sorted(cold, key=team_prio):
                if srunner.sector_q[t] and srunner._step_paver(t, urgent=urgent):
                    prog = True
                    break
            if prog:
                continue
        if sim.s.day >= max_macro_day:
            break
        sim.end_day()

    if not leave_sup_mobile:
        _open_remaining_gates_with_wing(sim)
    execute_stacked_supply_wm_harvest(
        sim,
        allow_l5_bridge=cfg.wm_l5_bridge,
        stack_supply=stack_sup,
        claim_remaining_supply=not leave_sup_mobile,
    )
    return sim.to_sim_session()


def default_lv1_macro_configs() -> list[Lv1FastMacroConfig]:
    """Diverse portfolio of Lv1 Stage-2 macro designs (Stacked Supply, Mobile Supply, Early-Lv190, Rethread)."""
    return [
        Lv1FastMacroConfig("lv1m_sec_stack_b1", "sector", "stack_boss_l6", True, s1_focus_pad=2, urgency=10.0, interior_w=1.4, occ_mult=1.85, s2_cliff_w=260.0),
        Lv1FastMacroConfig("lv1m_sec_stack_pad4", "sector", "stack_boss_l6", True, s1_focus_pad=4, urgency=9.5, interior_w=1.5, occ_mult=1.65, s2_cliff_w=280.0),
        Lv1FastMacroConfig("lv1m_sec_mob_b1", "sector", "leave_mobile", True, s1_focus_pad=2, urgency=10.0, interior_w=1.4, occ_mult=1.85, s2_cliff_w=260.0),
        Lv1FastMacroConfig("lv1m_sec_onrte_b1", "sector", "on_route", True, s1_focus_pad=3, urgency=10.0, interior_w=1.4, occ_mult=1.80, s2_cliff_w=240.0),
        Lv1FastMacroConfig("lv1m_hyb_stack_b1", "hybrid", "stack_boss_l6", True, s1_focus_pad=4, urgency=10.0, interior_w=1.3, occ_mult=1.40, s2_cliff_w=160.0),
        Lv1FastMacroConfig("lv1m_hyb_mob_b1", "hybrid", "leave_mobile", True, s1_focus_pad=4, urgency=10.0, interior_w=1.3, occ_mult=1.40, s2_cliff_w=160.0),
        Lv1FastMacroConfig("lv1m_hyb_onrte_b0", "hybrid", "on_route", False, s1_focus_pad=4, urgency=10.0, interior_w=1.3, occ_mult=1.40, s2_cliff_w=140.0),
        Lv1FastMacroConfig("lv1m_wing15_b1", "wing", "on_route", True, wing_design=15),
        Lv1FastMacroConfig("lv1m_log312", "logistics", "on_route", True, logistics_variant=312),
        Lv1FastMacroConfig("lv1m_log314", "logistics", "on_route", True, logistics_variant=314),
    ]


def score_lv1_macro_state(sim: SimSession, ledger: dict[str, Any]) -> dict[str, Any]:
    """Score a Stage-2 Lv1 macro state accurately (handling both `level >= 190` and `< 190` & mobile supply)."""
    mm = sim.mm
    # Ensure `remaining_food` uses realistic Lv1 rollover if somehow `level < 190`
    base_sc = score_macro_state(sim, ledger)
    bp = get_lv1_breakpoints(mm)
    extra_roll_exp = 0.0
    if sim.s.exp < bp["max_food_exp"]:
        from solver.core.economics import projected_food
        conservative = projected_food(mm, sim.s)
        realistic = project_lv1_remaining_food(mm, sim.s)
        extra_roll_exp = (realistic - conservative) * mm.marginal_ev_cutoff

    est_full_rollover = project_lv1_remaining_food(mm, sim.s) - sim.s.food + sim.rollover_food
    adj_score = float(base_sc["score"]) + extra_roll_exp
    return {
        **base_sc,
        "score": round(adj_score, 3),
        "est_full_rollover": int(est_full_rollover),
    }


def generate_lv1_macro_portfolio(
    mm: MapModel,
    ledger: dict[str, Any],
    openings: list[tuple[Lv1Session, dict[str, Any]]],
    *,
    keep_diverse: int = 10,
    configs: list[Lv1FastMacroConfig] | None = None,
    enable_rethread: bool = True,
    verbose: bool = True,
) -> list[tuple[float, SimSession, dict[str, Any]]]:
    """Run Stage-2 Lv1 macros across `openings` and return top diverse `SimSession` candidates."""
    cfgs = configs if configs is not None else default_lv1_macro_configs()
    candidates: list[tuple[float, SimSession, dict[str, Any]]] = []
    seen_lines: set[tuple[str, ...]] = set()

    def register(s_cand: SimSession | None, tag: str, op_name: str, allow_mobile_supply: bool = False) -> None:
        if s_cand is None:
            return
        if not s_cand.eng.has_bagua(s_cand.s) or s_cand.eng.season_over(s_cand.s):
            return
        rem_camps = len(set(mm.camps) - s_cand.s.occupied_tiles)
        rem_supers = len(set(mm.wm_super_targets) - s_cand.s.occupied_tiles)
        rem_wm_t = len(set(dict(mm.wm_towers)) - s_cand.s.occupied_tiles)
        rem_wm_c = sum(s_cand.team_wm_remaining(t.team_id) for t in s_cand.s.teams)
        rem_sup_t = len(set(dict(mm.supply_towers)) - s_cand.s.occupied_tiles)
        if rem_camps > 0 or rem_supers > 0 or rem_wm_t > 0 or rem_wm_c > 2:
            return
        if not allow_mobile_supply and rem_sup_t > 0:
            return
        sig = tuple(s_cand.lines)
        if sig in seen_lines:
            return
        seen_lines.add(sig)
        sc = score_lv1_macro_state(s_cand, ledger)
        s1, s2, s3 = _count_camp_stages(s_cand)
        row = {
            "tag": tag,
            "opening": op_name,
            "day": s_cand.s.day,
            "level": s_cand.s.level,
            "exp": s_cand.s.exp,
            "macro_score": sc["score"],
            "estimate": sc["portfolio_estimate"],
            "est_full_rollover": sc["est_full_rollover"],
            "otm": s_cand.total_otm,
            "camp": s_cand.camp_food_gained,
            "s1_camps": s1,
            "s2_camps": s2,
            "s3_camps": s3,
            "wm": s_cand.wm_gained,
            "supply": s_cand.supply_saved,
            "mobile_supply_left": rem_sup_t,
            "scrolls_left": s_cand.s.teleport_scrolls,
            "pure_hv_components": sc["pure_hv_components"],
            "scorer": sc,
        }
        candidates.append((float(sc["score"]), s_cand, row))

    for op_sim, op_meta in openings:
        oname = str(op_meta["variant"])
        for mcfg in cfgs:
            try:
                out_s = run_lv1_custom_sector_macro(op_sim, mcfg)
                if out_s is None:
                    continue
                is_mob = (mcfg.supply_policy == "leave_mobile")
                register(out_s, f"{oname}_{mcfg.name}", oname, allow_mobile_supply=is_mob)

                if enable_rethread and mcfg.base_kind == "logistics":
                    for rtag, s_rth in rethread_and_harvest(
                        out_s, flavor=21, wing=None, defer_wm_to_exact_dp=True, allow_l5_bridge=True, enroute_302=True
                    ):
                        register(s_rth, f"{oname}_{mcfg.name}_{rtag}", oname)
                elif enable_rethread and mcfg.supply_policy != "leave_mobile" and mcfg.base_kind in ("sector", "hybrid"):
                    ref_s = refine_postbagua_macro(out_s, enable_occ_merch=True, leaf_trim_idx=0, allow_l5_bridge=True)
                    if ref_s is not None:
                        register(ref_s, f"{oname}_{mcfg.name}_ref302", oname)
            except Exception as exc:
                if verbose:
                    print(f"[lv1_macro warn] {oname}_{mcfg.name}: {exc}", flush=True)

    if not candidates:
        return []
    chosen = select_diverse_macros(candidates, keep=min(keep_diverse, len(candidates)))
    if verbose:
        print(f"[lv1_macro] {len(candidates)} valid -> {len(chosen)} selected", flush=True)
        for _, _, r in chosen[:10]:
            print(
                f"  {r['tag'][:54]:54s} | D{r['day']:2d} Lv{r['level']:3d} "
                f"Roll={r['est_full_rollover']} Camp={r['camp']}({r['s1_camps']}/{r['s2_camps']}/{r['s3_camps']}) "
                f"WM={r['wm']} Sup={r['supply']}(mob={r['mobile_supply_left']}) OTM={r['otm']} hvC={r['pure_hv_components']} "
                f"sc={r['macro_score']:.1f}",
                flush=True,
            )
    return chosen
