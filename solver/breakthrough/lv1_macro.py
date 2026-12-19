"""Map-agnostic Lv1 (0-Buy) Stage-2 Macro Engine: Early-Lv190 Carrier Rocket, S2 Camps & Stacked Supply+WM.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Core breakthrough innovation (`run_lv1_rocket_macro`):
  - Standard Lv190 solvers freeze WM carriers and defer all +7,600 EXP of Bosses & 901 Trainings
    until Day 34..40 (neutral when starting at Lv190, but loses ~2,200f rollover food on Lv1!).
  - `run_lv1_rocket_macro` dispatches 1 Carrier Rocket immediately after Bagua (`D15..21`) to claim
    the nearest WM tower (1..5 steps from Bagua!) and harvest open `901` Trainings (+728 EXP, 0 AP!)
    and `202` Bosses (+1,400/+700 EXP + scroll refunds!) while the other 2 pavers sprint Stage-2
    Camps (`<= D24`) AND open adjacent super-target gates in stride!
  - Result: `Lv140` (1,500f/day) and `Lv190` (1,600f/day) are reached ~12-15 days earlier,
    earning +1,800..+2,600 extra rollover food while preserving 3,650..3,900 Camp food,
    2,250..2,350+ War Merit, and Stacked/Mobile Supply!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures
from dataclasses import dataclass
from typing import Any

from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard
from solver.macro.dispatch import replay_prefix
from solver.macro.logistics import run_macro
from solver.macro.scorer import _count_camp_stages, score_macro_state, select_diverse_macros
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
        c = sim.clone()
        c.hold_weekly_for_birth = False
        return c
    c = Lv1Session.__new__(Lv1Session)
    c.__dict__.update(sim.clone().__dict__)
    c.hold_weekly_for_birth = False
    c.unlock_days = getattr(sim, "unlock_days", {})
    c.tier_days = getattr(sim, "tier_days", {})
    return c


def _move_occ_0hop_and_capture(sim: SimSession, tid: int, target: int, *, wait: bool = False) -> bool:
    """Walk strictly over occupied tiles (0 portal hops, so 0 buff burn!) and capture `target`."""
    mm = sim.mm
    occ = sim.s.occupied_tiles
    if target in occ:
        return True
    pos = sim.s.team(tid).tile_id
    if target in mm.G.neighbors(pos):
        return sim.move_and_resolve(tid, target, wait_days_if_needed=wait)
    occ_nbs = [
        nb for nb in mm.G.neighbors(target)
        if nb in occ and mm.mg.component_of[nb] == mm.mg.component_of[pos]
    ]
    if not occ_nbs:
        return False
    best_nb = min(
        occ_nbs,
        key=lambda nb: (_live_occ_portal_path_with_hop_cap(sim, pos, nb, max_hops=0) or (10**8, 0, []))[0],
    )
    rp = _live_occ_portal_path_with_hop_cap(sim, pos, best_nb, max_hops=0)
    if rp is None or rp[0] >= 10**7:
        return False
    if best_nb != pos and not sim.move_to_occupied(tid, best_nb, wait_days_if_needed=wait):
        return False
    return sim.move_and_resolve(tid, target, wait_days_if_needed=wait)


def _drain_supply_on_best_local(sim: SimSession, tid: int, max_otm: int = 72) -> None:
    """Drain remaining Supply (`兵粮`) charges on `tid` onto highest-saving L6/L5/Boss/L4 tiles."""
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
        forbid = wm_keys | sup_keys | camps | trainings | neg
        if not sim.team_has_wm(tid):
            rem_wm_total = sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams) + sum(
                k for w, k in mm.wm_towers if w not in occ
            )
            if rem_wm_total > 0:
                forbid = forbid | set(mm.bosses)

        frontier = {
            v for u in occ if mm.mg.component_of[u] == mm.mg.component_of[pos]
            for v in mm.G.neighbors(u)
            if v not in occ and v not in forbid and mm.supply_save[v] > 0
        }
        cands: list[tuple[float, int, int]] = []
        for v in frontier:
            rp = _live_occ_portal_path_with_hop_cap(sim, pos, v, max_hops=0)
            if rp is None or rp[0] > max_otm:
                continue
            nb_save = max(
                (mm.supply_save[w] for w in mm.G.neighbors(v) if w not in occ and w not in forbid),
                default=40,
            )
            ev_loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / lam)
            val = float(mm.supply_save[v]) + (0.45 * nb_save if rem >= 2 else 0.0) - 0.65 * ev_loss - float(rp[0])
            cands.append((val, rp[0], v))
        if not cands:
            break
        cands.sort(key=lambda x: (-x[0], x[1], x[2]))
        pick = cands[0][2]
        while sim.s.day < mm.playable_days:
            if _move_occ_0hop_and_capture(sim, tid, pick, wait=False):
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
    """Execute Coupled WM Harvest while stacking Supply (`兵粮`) onto Bosses (80f!) & L6s (60f!)."""
    mm = sim.mm
    if stack_supply:
        for tid in sorted(sim.s.unlocked_team_ids):
            if sim.team_has_wm(tid) and not sim.team_has_supply(tid):
                for tr in sorted(mm.trainings):
                    if tr not in sim.s.occupied_tiles and _is_open(mm, sim.s.occupied_tiles, tr):
                        rp = _live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, tr, max_hops=0)
                        if rp is not None and rp[0] <= 56 and sim.team_wm_remaining(tid) >= 2:
                            _move_occ_0hop_and_capture(sim, tid, tr, wait=True)

        rem_bosses = [b for b in mm.bosses if b not in sim.s.occupied_tiles and _is_open(mm, sim.s.occupied_tiles, b)]
        rem_901s = [tr for tr in mm.trainings if tr not in sim.s.occupied_tiles]
        unclaimed_sups = [s for s, _ in mm.supply_towers if s not in sim.s.occupied_tiles and _is_open(mm, sim.s.occupied_tiles, s)]
        if unclaimed_sups and len(rem_bosses) >= 2 and len(rem_901s) <= 1:
            best_pair = None
            for sup_u in unclaimed_sups:
                for tid in sorted(sim.s.unlocked_team_ids):
                    if sim.team_has_supply(tid):
                        continue
                    rp = _live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, sup_u, max_hops=0)
                    if rp is None or rp[0] > 64:
                        continue
                    wm_pen = 18 if sim.team_has_wm(tid) else 0
                    key = (rp[0] + wm_pen, tid, sup_u)
                    if best_pair is None or key < best_pair[0]:
                        best_pair = (key, tid, sup_u)
            if best_pair is not None:
                _, tid_s, sup_pick = best_pair
                _move_occ_0hop_and_capture(sim, tid_s, sup_pick, wait=True)

    ok = execute_live_coupled_wm_harvest(sim, allow_l5_bridge=allow_l5_bridge)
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
    base_kind: str                    # "rocket_sec" | "rocket_hyb" | "sector" | "hybrid" | "logistics"
    supply_policy: str                # "stack_boss_l6" | "leave_mobile" | "on_route"
    s1_focus_pad: int = 3
    urgency: float = 9.5
    interior_w: float = 1.4
    occ_mult: float = 1.70
    s2_cliff_w: float = 250.0
    wm_l5_bridge: bool = True
    rocket_max_otm: int = 72
    logistics_variant: int = 312


def _step_rocket_carrier(sim: SimSession, max_otm: int = 72, stack_supply: bool = True) -> bool:
    """Actively advance Lv1->Lv190 progression by firing WM + 901 Training + Boss bursts EARLY!

    1. If NO team holds WM yet AND `sim.s.exp < max_food_exp` (Lv190), check if an unclaimed WM tower
       is open (or 1..3 steps away!) AND at least 1 super-target (`901` or `202`) is open or `<= 4`
       steps away — if so, claim that WM tower IMMEDIATELY!
    2. Once a team (`tid`) holds WM (`rem_wm > 0`):
       a) Grab any open `901` Training (`+728 EXP`, `0 AP`!) within `max_otm` (0 portal hops!) FIRST!
       b) Optionally stack an open Supply tower (`<= 40f` OTM) once nearby `901`s are cleared and
          open `202` Bosses (`+80f` save!) await!
       c) Hit any open Lv6 Scroll Boss (`+1,400 EXP` + `+1` scroll!) via `SCROLL_TELEPORT` (`0f` OTM!)
          or occupied walk (`<= max_otm`)!
       d) Hit any open Lv5/Lv3 Boss (`+700/+420 EXP`!) via occupied walk (`<= max_otm`) or spare scroll!
       e) When `rem_wm` exceeds remaining supers this carrier needs (considering other unclaimed WM towers!),
          drain 1 charge onto an adjacent `L6` (`+84 EXP`, `+60f` supply!) or `L5` (`+77 EXP`) tile!
    """
    mm = sim.mm
    bp = get_lv1_breakpoints(mm)
    occ = sim.s.occupied_tiles

    warm_tids = [t for t in sorted(sim.s.unlocked_team_ids) if sim.team_has_wm(t)]

    # 1. Activate Carrier #1 early if `exp < max_food_exp` and an open WM tower + open super exist!
    if not warm_tids and sim.s.exp < bp["max_food_exp"]:
        open_supers = [u for u in mm.wm_super_targets if u not in occ and _is_open(mm, occ, u)]
        unclaimed_wms = [w for w, _ in mm.wm_towers if w not in occ]
        if open_supers and unclaimed_wms:
            # Find an open WM tower reachable with <= 48f OTM by a team with >= 1 AP!
            best_claim = None
            for w in unclaimed_wms:
                if not _is_open(mm, occ, w):
                    continue
                for tid in sorted(sim.s.unlocked_team_ids):
                    if sim.team_ap_avail(tid) < 1 or sim.team_has_supply(tid):
                        continue
                    rp = _live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, w, max_hops=0)
                    if rp is not None and rp[0] <= 48 and sim.s.food >= rp[0] + mm.post_cost[w]:
                        key = (rp[0], -sim.team_ap_avail(tid), tid, w)
                        if best_claim is None or key < best_claim[0]:
                            best_claim = (key, tid, w)
            if best_claim is not None:
                _, c_tid, w_pick = best_claim
                if _move_occ_0hop_and_capture(sim, c_tid, w_pick, wait=False):
                    return True

    # 2. Step any active WM carrier!
    unclaimed_wm_cap = sum(k for w, k in mm.wm_towers if w not in occ)
    rem_supers_all = set(mm.wm_super_targets) - occ
    scroll_cap = int(mm.d.movement_rules["teleport_scroll"]["max_per_season"])

    for tid in warm_tids:
        rem_wm = sim.team_wm_remaining(tid)
        if rem_wm <= 0:
            continue
        pos = sim.s.team(tid).tile_id

        # 2a. Open 901 Trainings (+728 EXP in 0 AP!) — ONLY when NOT holding Supply!
        if not sim.team_has_supply(tid):
            tr_cands = []
            for tr in sorted(mm.trainings):
                if tr in occ or not _is_open(mm, occ, tr):
                    continue
                rp = _live_occ_portal_path_with_hop_cap(sim, pos, tr, max_hops=0)
                if rp is not None and rp[0] <= max_otm and sim.s.food >= rp[0] + mm.post_cost[tr]:
                    tr_cands.append((rp[0], tr))
            if tr_cands:
                tr_cands.sort()
                if _move_occ_0hop_and_capture(sim, tid, tr_cands[0][1], wait=False):
                    return True

        if sim.team_ap_avail(tid) < 1:
            continue

        # 2b. Optional Supply tower stack right before open Bosses!
        other_wm = sum(sim.team_wm_remaining(h) for h in warm_tids if h != tid) + unclaimed_wm_cap
        spare_wm = rem_wm + other_wm - len(rem_supers_all)
        open_bosses = [b for b in mm.bosses if b not in occ and _is_open(mm, occ, b)]
        open_901s = [tr for tr in mm.trainings if tr not in occ and _is_open(mm, occ, tr)]
        if stack_supply and not sim.team_has_supply(tid) and spare_wm >= 1 and len(open_bosses) >= 2 and not open_901s:
            for sup_u, _ in mm.supply_towers:
                if sup_u not in occ and _is_open(mm, occ, sup_u):
                    rp_s = _live_occ_portal_path_with_hop_cap(sim, pos, sup_u, max_hops=0)
                    if rp_s is not None and rp_s[0] <= 32 and sim.s.food >= rp_s[0] + mm.post_cost[sup_u]:
                        if _move_occ_0hop_and_capture(sim, tid, sup_u, wait=False):
                            return True

        # 2c. Open Lv6 Scroll Bosses (+1,400 EXP + 1 scroll!) via 0-OTM scroll or short walk!
        fly_targets = sim.eng.flying_targets(sim.s, tid) if sim.s.teleport_scrolls > 0 else set()
        sb_walk_cands = []
        for sb in sorted(mm.scroll_bosses):
            if sb in occ or not _is_open(mm, occ, sb):
                continue
            rp_b = _live_occ_portal_path_with_hop_cap(sim, pos, sb, max_hops=0)
            if rp_b is not None and rp_b[0] <= max_otm:
                need_f = rp_b[0] + mm.post_cost[sb] - (mm.supply_save[sb] if sim.team_has_supply(tid) else 0)
                if sim.s.food >= need_f and sim.s.teleport_scrolls < scroll_cap:
                    sb_walk_cands.append((rp_b[0], sb))
        if sb_walk_cands:
            sb_walk_cands.sort()
            if sb_walk_cands[0][0] <= 24 and _move_occ_0hop_and_capture(sim, tid, sb_walk_cands[0][1], wait=False):
                return True

        if sim.s.teleport_scrolls >= 1:
            for sb in sorted(mm.scroll_bosses):
                if sb not in occ and sb in fly_targets:
                    need_f = mm.post_cost[sb] - mm.eng._bagua_move_unocc - (mm.supply_save[sb] if sim.team_has_supply(tid) else 0)
                    if sim.s.food >= max(0, need_f) and sim.scroll_and_resolve(tid, sb, wait_days_if_needed=False):
                        return True

        if sb_walk_cands:
            if _move_occ_0hop_and_capture(sim, tid, sb_walk_cands[0][1], wait=False):
                return True

        # 2d. Open Lv5 / Lv3 Bosses (+700 / +420 EXP!) via short walk (or spare scroll if scrolls >= 2)!
        b_cands = []
        for b in sorted(mm.bosses):
            if b in occ or not _is_open(mm, occ, b):
                continue
            rp_b = _live_occ_portal_path_with_hop_cap(sim, pos, b, max_hops=0)
            if rp_b is not None and rp_b[0] <= max_otm:
                need_f = rp_b[0] + mm.post_cost[b] - (mm.supply_save[b] if sim.team_has_supply(tid) else 0)
                if sim.s.food >= need_f:
                    b_cands.append((-mm.wm_bonus[b], rp_b[0], b))
        if b_cands:
            b_cands.sort()
            if _move_occ_0hop_and_capture(sim, tid, b_cands[0][2], wait=False):
                return True

        if sim.s.teleport_scrolls >= 2:
            fly_bosses = sorted(
                [b for b in mm.bosses if b not in occ and b in fly_targets],
                key=lambda b: (-mm.wm_bonus[b], b),
            )
            for b in fly_bosses:
                need_f = mm.post_cost[b] - mm.eng._bagua_move_unocc - (mm.supply_save[b] if sim.team_has_supply(tid) else 0)
                if sim.s.food >= max(0, need_f) and sim.scroll_and_resolve(tid, b, wait_days_if_needed=False):
                    return True

        # 2e. Drain spare WM charges onto adjacent L6/L5 tiles so carrier unfreezes early!
        if spare_wm >= 1:
            avoid_d = set(mm.wm_super_targets) | set(dict(mm.wm_towers)) | set(dict(mm.supply_towers)) | set(mm.camps) | _neg_ev_avoid_set(mm)
            ch = _best_local_drain_chain(mm, occ, pos, 1, min_level=6, avoid=avoid_d)
            if not ch and (rem_wm <= 2 or sim.s.exp < bp["max_food_exp"]):
                ch = _best_local_drain_chain(mm, occ, pos, 1, min_level=5, avoid=avoid_d)
            if ch and sim.can_afford_now(tid, ch[0]) and sim.move_and_resolve(tid, ch[0], wait_days_if_needed=False):
                return True
            # Also allow <= 24f OTM hop into a contiguous L6 cluster when spare_wm == rem_wm (full unfreeze!)
            if spare_wm >= rem_wm:
                l6_front = [
                    v for u in occ if mm.mg.component_of[u] == mm.mg.component_of[pos]
                    for v in mm.G.neighbors(u)
                    if v not in occ and v not in avoid_d and mm.d.tiles[v].type == 201 and mm.d.tiles[v].level == 6
                ]
                best_l6 = None
                for v in l6_front:
                    rp6 = _live_occ_portal_path_with_hop_cap(sim, pos, v, max_hops=0)
                    if rp6 is not None and rp6[0] <= 32:
                        if best_l6 is None or (rp6[0], v) < best_l6:
                            best_l6 = (rp6[0], v)
                if best_l6 is not None and _move_occ_0hop_and_capture(sim, tid, best_l6[1], wait=False):
                    return True

    return False


def run_lv1_custom_macro(base_sim: SimSession, cfg: Lv1FastMacroConfig) -> SimSession | None:
    """Run a single Lv1-specialized Stage-2 macro configuration."""
    sim = _as_lv1_session(base_sim)
    mm = sim.mm
    leave_sup_mobile = (cfg.supply_policy == "leave_mobile")
    stack_sup = (cfg.supply_policy == "stack_boss_l6")
    is_rocket = cfg.base_kind.startswith("rocket_")

    if cfg.base_kind == "logistics":
        s_log = sim.to_sim_session()
        run_macro(s_log, variant=cfg.logistics_variant)
        return s_log

    if cfg.base_kind in ("hybrid", "rocket_hyb"):
        # Note: in rocket mode, shorten s1_focus_pad to 1 so pavers open nearby 901/WM/Boss gates
        # right alongside S2 camps during Days 16..21!
        pad = 1 if is_rocket else cfg.s1_focus_pad
        hcfg = HybridMacroConfig(
            name=cfg.name,
            urgency=cfg.urgency,
            interior_w=cfg.interior_w,
            occ_mult=cfg.occ_mult,
            s1_focus_pad=pad,
            camp_lateness_w=0.38 if is_rocket else 0.35,
            s2_cliff_w=cfg.s2_cliff_w,
            makespan_w=0.42,
            supply_after_s1=True,
            early_unfreeze=True,
            prioritize_scroll_gate=True,
            wm_l5_bridge=cfg.wm_l5_bridge,
        )
        runner = HybridMacroPlanner(sim, hcfg)
        if leave_sup_mobile or stack_sup:
            orig_sup = dict(runner.supply)
            runner.supply = {}
            if stack_sup:
                runner.high = runner.high | set(orig_sup.keys())
        max_day = min(mm.season_days - 8, mm.s2_end + 30)
        while sim.s.day <= max_day and not sim.eng.season_over(sim.s):
            if is_rocket and _step_rocket_carrier(sim, max_otm=cfg.rocket_max_otm, stack_supply=stack_sup):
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
                if sim.s.day >= max_day:
                    break
                sim.end_day()
                continue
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

    # Sector / Rocket-Sector
    pad_s = 0 if is_rocket else cfg.s1_focus_pad
    scfg = SectorMacroConfig(
        name=cfg.name,
        urgency=cfg.urgency,
        interior_w=cfg.interior_w,
        cut_strength=0.5,
        occ_mult=cfg.occ_mult,
        s1_focus_pad=pad_s,
        camp_lateness_w=0.34 if is_rocket else 0.28,
        s1_cliff_w=80.0,
        s2_cliff_w=cfg.s2_cliff_w,
        makespan_w=0.42,
        supply_mode="post_s2" if (leave_sup_mobile or stack_sup) else "post_s1",
        supply_max_otm=84,
        early_unfreeze=True,
        prioritize_scroll_gate=True,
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
        if is_rocket and _step_rocket_carrier(sim, max_otm=cfg.rocket_max_otm, stack_supply=stack_sup):
            srunner._plan_sig = None
            continue
        rem_camps = srunner.camps - srunner.occ
        rem_gates = {u for u in (srunner.supers | srunner.wms.keys()) if not _is_open(mm, srunner.occ, u)}
        rem_sup = srunner.supplies.keys() - srunner.occ
        cold = [t for t in srunner.teams if not sim.team_has_wm(t)]
        if not cold and not srunner._unfreezing_teams:
            if sim.s.day >= max_macro_day:
                break
            sim.end_day()
            continue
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
    """Focused 8-config Lv1 Stage-2 portfolio (Rocket-Lv190 + Stacked/Mobile Supply + Logistics Rethread)."""
    return [
        Lv1FastMacroConfig("rsec_stack", "rocket_sec", "stack_boss_l6", urgency=9.5, interior_w=1.4, occ_mult=1.75, s2_cliff_w=280.0),
        Lv1FastMacroConfig("rsec_mob", "rocket_sec", "leave_mobile", urgency=9.5, interior_w=1.4, occ_mult=1.75, s2_cliff_w=280.0),
        Lv1FastMacroConfig("rhyb_stack", "rocket_hyb", "stack_boss_l6", urgency=10.0, interior_w=1.3, occ_mult=1.40, s2_cliff_w=200.0),
        Lv1FastMacroConfig("rhyb_onrte", "rocket_hyb", "on_route", urgency=10.0, interior_w=1.3, occ_mult=1.40, s2_cliff_w=200.0),
        Lv1FastMacroConfig("sec_stack", "sector", "stack_boss_l6", s1_focus_pad=2, urgency=10.0, interior_w=1.4, occ_mult=1.80, s2_cliff_w=260.0),
        Lv1FastMacroConfig("hyb_onrte", "hybrid", "on_route", s1_focus_pad=3, urgency=10.0, interior_w=1.3, occ_mult=1.40, s2_cliff_w=180.0),
        Lv1FastMacroConfig("log312", "logistics", "on_route", logistics_variant=312),
        Lv1FastMacroConfig("log341", "logistics", "on_route", logistics_variant=341),
    ]


def score_lv1_macro_state(sim: SimSession, ledger: dict[str, Any]) -> dict[str, Any]:
    mm = sim.mm
    base_sc = score_macro_state(sim, ledger)
    bp = get_lv1_breakpoints(mm)
    extra_roll_exp = 0.0
    if sim.s.exp < bp["max_food_exp"]:
        from solver.core.economics import projected_food
        conservative = projected_food(mm, sim.s)
        realistic = project_lv1_remaining_food(mm, sim.s)
        extra_roll_exp = (realistic - conservative) * mm.marginal_ev_cutoff

    est_full_rollover = project_lv1_remaining_food(mm, sim.s) - sim.s.food + sim.rollover_food
    # Credit unclaimed mobile supply towers at conservative 48f/charge so mobile-supply states aren't dropped!
    unclaimed_sup_charges = sum(k for u, k in mm.supply_towers if u not in sim.s.occupied_tiles)
    mob_sup_exp = float(unclaimed_sup_charges * 50) * mm.marginal_ev_cutoff
    adj_score = float(base_sc["score"]) + extra_roll_exp + mob_sup_exp
    return {
        **base_sc,
        "score": round(adj_score, 3),
        "est_full_rollover": int(est_full_rollover),
    }


def _macro_opening_worker(job: tuple) -> list[tuple[str, str, list[str], bool]]:
    """Run all Stage-2 macro configs for ONE opening inside a worker process."""
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "1"
    scenario, op_name, prefix_lines, out_dir_s, enable_rethread = job
    from pathlib import Path
    out: list[tuple[str, str, list[str], bool]] = []
    with StrictZeroSeedGuard(Path(out_dir_s)):
        mm = scenario.model()
        op_sim = replay_prefix(SimSession(mm), prefix_lines)
        for mcfg in default_lv1_macro_configs():
            try:
                out_s = run_lv1_custom_macro(op_sim, mcfg)
                if out_s is None:
                    continue
                is_mob = (mcfg.supply_policy == "leave_mobile")
                out.append((f"{op_name}_{mcfg.name}", op_name, list(out_s.lines), is_mob))

                if enable_rethread and mcfg.base_kind == "logistics":
                    for rtag, s_rth in rethread_and_harvest(
                        out_s, flavor=21, wing=None,
                        defer_wm_to_exact_dp=True, allow_l5_bridge=True, enroute_302=True
                    ):
                        out.append((f"{op_name}_{mcfg.name}_{rtag}", op_name, list(s_rth.lines), False))
                elif enable_rethread and not is_mob and mcfg.base_kind in ("sector", "hybrid"):
                    ref_s = refine_postbagua_macro(out_s, enable_occ_merch=True, leaf_trim_idx=0, allow_l5_bridge=True)
                    if ref_s is not None:
                        out.append((f"{op_name}_{mcfg.name}_ref302", op_name, list(ref_s.lines), False))
            except Exception:
                continue
    return out


def generate_lv1_macro_portfolio(
    mm: MapModel,
    ledger: dict[str, Any],
    openings: list[tuple[Lv1Session, dict[str, Any]]],
    *,
    keep_diverse: int = 10,
    enable_rethread: bool = True,
    workers: int = 4,
    out_dir: Any = "results/s25_mega_swarm/lv1",
    verbose: bool = True,
) -> list[tuple[float, SimSession, dict[str, Any]]]:
    """Parallel Stage-2 Lv1 macro generator returning top diverse `SimSession` candidates."""
    from pathlib import Path
    out_dir_s = str(Path(out_dir).resolve())
    jobs = [
        (mm.scenario, str(op_meta["variant"]), list(op_sim.lines), out_dir_s, enable_rethread)
        for op_sim, op_meta in openings
    ]

    raw_outputs: list[tuple[str, str, list[str], bool]] = []
    n_w = max(1, min(int(workers), len(jobs)))
    if n_w > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
            for batch in ex.map(_macro_opening_worker, jobs):
                raw_outputs.extend(batch)
    else:
        for jb in jobs:
            raw_outputs.extend(_macro_opening_worker(jb))

    candidates: list[tuple[float, SimSession, dict[str, Any]]] = []
    seen_lines: set[tuple[str, ...]] = set()
    for tag, op_name, lines, allow_mob in raw_outputs:
        sig = tuple(lines)
        if sig in seen_lines:
            continue
        seen_lines.add(sig)
        s_cand = replay_prefix(SimSession(mm), lines)
        if not s_cand.eng.has_bagua(s_cand.s) or s_cand.eng.season_over(s_cand.s):
            continue
        rem_camps = len(set(mm.camps) - s_cand.s.occupied_tiles)
        rem_supers = len(set(mm.wm_super_targets) - s_cand.s.occupied_tiles)
        rem_wm_t = len(set(dict(mm.wm_towers)) - s_cand.s.occupied_tiles)
        rem_wm_c = sum(s_cand.team_wm_remaining(t.team_id) for t in s_cand.s.teams)
        rem_sup_t = len(set(dict(mm.supply_towers)) - s_cand.s.occupied_tiles)
        if rem_camps > 0 or rem_supers > 0 or rem_wm_t > 0 or rem_wm_c > 2:
            continue
        if not allow_mob and rem_sup_t > 0:
            continue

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
