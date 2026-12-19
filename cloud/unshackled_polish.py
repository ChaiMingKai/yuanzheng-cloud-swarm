"""Unshackled Full-Route Polisher & Batch-B Sweep Artillery for S26 Lv1 (Map 30, 0-buy, 6800f, 90d).

Breaks the artificial adaptive_d0 / sweep limits identified in the swarm audit (#19/#22):
  1. Unlocks D14-D34 edits (removes residue.py:46 day > s2_end+4 cutoff & rebuild.py:71 day < s2_end block).
  2. Nonlinear Lv190-stair + camp-cliff calendar beam (actively rewards hitting Lv140@D15 / Lv190@D20
     and pulling camps across D14/D21/D35 stage cliffs, plus stair-push / camp-pull residue leads).
  3. Dynamic post-polish re-sweep from earliest D24-D30 floating-supply & pure-sweep bases
     (fourth_exchange + fourth_circuit + floating_supply + roundtrip + terminal_exchange + optimize_tail).
  4. Targeted endgame cleaner:
     - Supply tower (2543/2815) Lv6-chain polisher
     - Missed merchant harvester (including 3336 + all missed type==302)
     - Missed +EV pocket harvester (including c4-1808, Slabs, Lv4+, 6-buff-safe Trials)
     - Lv1/Lv2 bridge eliminator
     - Local 2-opt + windowed exact Hamiltonian OTM crusher + unshackled WM spur cleaner
  5. Strict dual sealed verification (verify_universal_route + verify_solver_route), 100% headless.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

import argparse
from collections import Counter, defaultdict, deque
import heapq
from itertools import pairwise, permutations
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from typing import Any

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / "_deps_optional"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if DEPS.is_dir() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import verify_universal_route
from solver.adaptive_d0.calendar import remaining as calendar_remaining, take as calendar_take
from solver.adaptive_d0.rebuild import (
    Edit,
    Visit,
    apply as apply_edits,
    dependencies,
    extract,
)
from solver.adaptive_d0.residue import footprint, option_key, table as residue_table
from solver.adaptive_d0.roundtrip import search as roundtrip_search
from solver.alternative.floating_supply import (
    mobile_towers,
    ration,
    repair as floating_repair,
    replay_supply,
    shared_claims,
    tariff,
)
from solver.alternative.fourth_circuit import improve as circuit_improve, report as circuit_report
from solver.alternative.fourth_exchange import districts as exchange_districts
from solver.alternative.paid import (
    Patch,
    apply_changes,
    choose as paid_choose,
    generate as paid_generate,
    optimize as paid_optimize,
)
from solver.alternative.terminal_exchange import exchange as terminal_exchange
from solver.core.model import MapModel, SimSession, verify_solver_route
from solver.core.named_moves import use_named_moves
from solver.macro.dispatch import replay_prefix
from solver.sweep.global_milp import macro_inventory, remaining_food
from solver.sweep.otm_tail import find_ham_path_fast, optimize_tail
from solver.sweep.polish import finish_sweep
from solver.sweep.replay import polish as replay_polish
from solver.sweep.stitch import projected_cost, replay_ordered, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails
from solver.sweep.withdraw import recover as withdraw_recover

TRUE_RHO = 45.0 / 136.0


# ---------------------------------------------------------------------------
# Logging & Metric Helpers
# ---------------------------------------------------------------------------

def make_model() -> MapModel:
    mm = MapModel(26, 0, starting_food=6800, playable_days=90)
    if abs(mm.marginal_ev_cutoff - TRUE_RHO) > 1e-6:
        mm.marginal_ev_cutoff = TRUE_RHO
    return mm


def get_daily_food_stairs(mm: MapModel) -> list[tuple[int, int, int]]:
    """Return sorted [(level, cumulative_exp_required, daily_food)] whenever daily_food increases."""
    stairs: list[tuple[int, int, int]] = []
    prev = -1
    for lv in range(1, 300):
        row = mm.d.level_row(lv)
        df = int(row["daily_food"])
        if df != prev:
            stairs.append((lv, int(row["cumulative_exp_required"]), df))
            prev = df
    return stairs


def route_milestones(mm: MapModel, lines: list[str]) -> dict[str, Any]:
    """Fast single-pass milestone & leak inspection via sealed RulesEngine."""
    eng = mm.eng
    s = eng.initial_state()
    t1_day = t2_day = lv140_day = lv190_day = bagua_day = None
    otm = 0
    camp_food = 0
    wm_exp = 0
    sup_saved = 0
    for ln in lines:
        f = ln.strip().split()
        if not f or f[0].startswith("Day") or f[0].startswith("#"):
            continue
        cmd = f[0]
        prev_u = len(s.unlocked_team_ids)
        prev_lv = s.level
        prev_b = eng.has_bagua(s)
        if cmd == "END_DAY":
            s = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False).state
        elif cmd == "PATROL":
            s = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
        elif cmd == "SELECT_TEAM":
            s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=int(f[1][1:])), allow_gaps=False).state
        elif cmd == "CLAIM_WEEKLY":
            s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=int(f[1])), allow_gaps=False).state
        elif cmd == "BUY_LEVEL":
            s = eng.apply(s, Action(ActionKind.BUY_LEVEL, amount=int(f[1])), allow_gaps=False).state
        elif cmd == "MOVE":
            tid, target = int(f[1][1:]), int(f[2])
            fam = MovementFamily[f[3]] if len(f) > 3 else MovementFamily.CONTINUOUS_EXPANSION
            entry = 0 if target in s.occupied_tiles else eng.move_food_cost(s, target)
            r = eng.apply(s, Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam), allow_gaps=False)
            otm += max(0, r.food_spent - entry)
            s = r.state
        elif cmd == "TELEPORT":
            s = eng.apply(s, Action(ActionKind.TELEPORT, team_id=int(f[1][1:]), target_tile_id=int(f[2])), allow_gaps=False).state
        elif cmd == "SCROLL_TELEPORT":
            fam = MovementFamily[f[3]] if len(f) > 3 else MovementFamily.FLYING_RAIJIN
            s = eng.apply(s, Action(ActionKind.SCROLL_TELEPORT, team_id=int(f[1][1:]), target_tile_id=int(f[2]), family=fam), allow_gaps=False).state
        elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
            tid, target = int(f[1][1:]), int(f[2])
            kind = {"OCCUPY": ActionKind.OCCUPY, "TRADE": ActionKind.TRADE, "TRAIN": ActionKind.TRAIN}[cmd]
            pre_sup = s.team(tid).buff_remaining("兵粮")
            r = eng.apply(s, Action(kind, team_id=tid, target_tile_id=target), allow_gaps=False)
            if pre_sup > 0:
                sup_saved += mm.supply_save[target]
            if cmd == "OCCUPY" and mm.d.tiles[target].type == 306:
                camp_food += r.state.food - s.food + r.food_spent
            if r.breakdown and r.breakdown.war_merit_bonus_exp:
                wm_exp += r.breakdown.war_merit_bonus_exp
            s = r.state
        if len(s.unlocked_team_ids) > prev_u:
            if len(s.unlocked_team_ids) == 2:
                t1_day = s.day
            elif len(s.unlocked_team_ids) == 3:
                t2_day = s.day
        if prev_lv < 140 <= s.level:
            lv140_day = s.day
        if prev_lv < 190 <= s.level:
            lv190_day = s.day
        if not prev_b and eng.has_bagua(s):
            bagua_day = s.day
    occ = set(s.occupied_tiles)
    lv2_cnt = sum(1 for u in occ if mm.d.tiles[u].type == 201 and mm.d.tiles[u].level == 2)
    lv1_cnt = sum(1 for u in occ if mm.d.tiles[u].type == 201 and mm.d.tiles[u].level == 1)
    missed_merch = sorted(u for u in mm.merchants if u not in occ)
    missed_pos = sorted(
        u for u in mm.G
        if u not in occ and mm.ev_ratio[u] > TRUE_RHO + 1e-7 and mm.d.tiles[u].type in (201, 203, 302, 303)
    )
    return {
        "pure_exp": s.exp - s.purchased_exp,
        "level": s.level,
        "food": s.food,
        "otm": otm,
        "camp_food": camp_food,
        "wm_exp": wm_exp,
        "supply_saved": sup_saved,
        "t1_day": t1_day,
        "t2_day": t2_day,
        "bagua_day": bagua_day,
        "lv140_day": lv140_day,
        "lv190_day": lv190_day,
        "occ_count": len(occ),
        "lv2_count": lv2_cnt,
        "lv1_count": lv1_cnt,
        "has_3336": 3336 in occ,
        "has_1808": 1808 in occ,
        "missed_merchants": missed_merch,
        "missed_pos_count": len(missed_pos),
    }


def route_rank(sim: SimSession) -> tuple[int, int, int]:
    return (int(sim.pure_exp()), int(sim.s.food), -int(sim.total_otm))


def prefix_quality(sim: SimSession, mm: MapModel, probe_day: int = 29) -> tuple[float, int, int]:
    """Evaluate a route's D1..probe_day strategic prefix (for triggering dynamic re-sweeps)."""
    idx = None
    target = f"Day{probe_day + 1}"
    for i, ln in enumerate(sim.lines):
        if ln.strip() == target:
            idx = i + 1
            break
    if idx is None:
        return (sim.pure_exp() + TRUE_RHO * sim.s.food, int(sim.camp_food_gained), int(sim.rollover_food))
    probe = replay_prefix(use_named_moves(SimSession(mm)), sim.lines[:idx], named_moves=True)
    # Score = realized pure_exp + rho * (food + future rollover bonus from current daily_food)
    df = int(mm.d.level_row(probe.s.level)["daily_food"])
    rem_days = max(0, mm.playable_days - probe.s.day)
    eq_exp = probe.pure_exp() + TRUE_RHO * (probe.s.food + rem_days * (df - 1600))
    return (round(eq_exp, 3), int(probe.camp_food_gained), int(probe.rollover_food))


class LiveLogger:
    def __init__(self, out_dir: Path, tag: str, verbose: bool = True):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.verbose = verbose
        self.best_key = (-1, -1, -(10**9))
        self.best_sim: SimSession | None = None
        self.best_path: Path | None = None
        self.history: list[dict[str, Any]] = []

    def __call__(self, *args) -> None:
        if self.verbose:
            print(f"  [{self.tag}]", *args, flush=True)

    def offer(self, sim: SimSession, source: str = "opt") -> bool:
        if sim is None or not sim.eng.season_over(sim.s) or sim.s.purchased_exp != sim.mm.purchase_exp:
            return False
        key = route_rank(sim)
        if key <= self.best_key:
            return False
        self.best_key = key
        self.best_sim = sim.clone()
        out_path = self.out_dir / f"S26_{key[0]}_{key[1]}f_{self.tag}_{source}.txt"
        out_path.write_text("\n".join(sim.lines) + "\n", encoding="utf-8", newline="\n")
        self.best_path = out_path
        rec = {
            "source": source,
            "exp": key[0],
            "food": key[1],
            "otm": -key[2],
            "wm": int(sim.wm_gained),
            "camp": int(sim.camp_food_gained),
            "sup": int(sim.supply_saved),
            "roll": int(sim.rollover_food),
            "bagua_day": sim.bagua_day,
            "file": out_path.name,
        }
        self.history.append(rec)
        print(
            f"  >>> NEW BEST [{self.tag}/{source}]: exp={rec['exp']} food={rec['food']} "
            f"otm={rec['otm']} wm={rec['wm']} camp={rec['camp']} sup={rec['sup']} "
            f"roll={rec['roll']} B=D{rec['bagua_day']} -> {out_path.name}",
            flush=True,
        )
        return True


# ---------------------------------------------------------------------------
# Dynamic Sweep Base Finders (Unlocks D24-D30 Floating Supply!)
# ---------------------------------------------------------------------------

def find_t2_lock(mm: MapModel, lines: list[str]) -> int:
    """Earliest Day header after all 3 teams are unlocked (keeps D1-D7 opening intact for calendar/residue)."""
    for idx, ln in enumerate(lines):
        if ln.startswith("Day") and idx > 0:
            probe = replay_prefix(use_named_moves(SimSession(mm)), lines[: idx + 1], named_moves=True)
            if len(probe.s.unlocked_team_ids) == 3:
                return idx + 1
    return 1


def find_bagua_lock(mm: MapModel, lines: list[str]) -> int:
    """Earliest Day header after Bagua is completed (D13/D14/D15) for fast D14-D34 focused edits."""
    for idx, ln in enumerate(lines):
        if ln.startswith("Day") and idx > 0:
            probe = replay_prefix(use_named_moves(SimSession(mm)), lines[: idx + 1], named_moves=True)
            if probe.eng.has_bagua(probe.s) and len(probe.s.unlocked_team_ids) == 3:
                return idx + 1
    return find_t2_lock(mm, lines)


def find_dynamic_sweep_base(
    mm: MapModel,
    champ: SimSession,
    *,
    allow_floating_supply: bool = True,
) -> tuple[SimSession, int] | None:
    """Find earliest Day boundary eligible for sweep optimization.

    When allow_floating_supply=True, allows unclaimed supply towers (2543/2815) so
    floating_supply & terminal_exchange unlock at D24-D30 instead of waiting until D35!
    """
    lines = champ.lines
    day_indices = [idx for idx, ln in enumerate(lines) if ln.startswith("Day") and idx > 0]
    for idx in day_indices:
        probe = replay_prefix(use_named_moves(SimSession(mm)), lines[: idx + 1], named_moves=True)
        if probe.eng.season_over(probe.s):
            continue
        if not probe.eng.has_bagua(probe.s) or probe.s.level < 190 or probe.s.teleport_scrolls > 0:
            continue
        inv = macro_inventory(probe)
        if inv["camp_remaining"] > 0 or inv["rem_wm"] > 0 or inv["unclaimed_wm"] > 0 or inv["high_remaining"] > 0:
            continue
        # Must have zero active buffs mid-flight at cut boundary
        active_wm_swift = sum(
            b.remaining for t in probe.s.teams for b in t.strategic_buffs if b.kind != "兵粮"
        )
        active_sup = sum(
            b.remaining for t in probe.s.teams for b in t.strategic_buffs if b.kind == "兵粮"
        )
        if active_wm_swift > 0 or active_sup > 0:
            continue
        if not allow_floating_supply and inv["unclaimed_supply"] > 0:
            continue
        # Must have realized_trails compatible (no nonlocal SCROLL_TELEPORT after base)
        if realized_trails(probe, champ) is None:
            continue
        return probe, idx + 1
    return None


# ---------------------------------------------------------------------------
# Engine 0: Complete a D24-D30 Macro Prefix into a Full Day-90 Seed
# ---------------------------------------------------------------------------

def _best_supply_chain(mm: MapModel, tower: int, occ: set[int], charges: int = 10) -> tuple[int, list[int]]:
    """Find highest-saving <=1-OTM fresh chain of length `charges` starting from `tower`.

    Evaluates:
      (a) Direct 0-OTM fresh DFS from `tower` (e.g. 2543 -> 10xLv6 = 600f; 2815 -> 1xLv5 + 9xLv6 = 596f).
      (b) 1-step OTM through an already-occupied neighbor (e.g. 2815 -> occ 2814 [-8f] -> 10xLv6 = 592f net).
    Returns (net_food_value, walk_after_tower).
    """
    avoid = (
        {w for w, _ in mm.wm_towers}
        | {w for w, _ in mm.supply_towers}
        | set(mm.portals)
        | set(mm.camps)
    )
    max_step = max(mm.supply_save.values())

    def search_from(root: int, otm_prefix: list[int], otm_penalty: int) -> tuple[int, list[int]]:
        best_val = [-1]
        best_walk: list[int] = []
        nodes = [0]

        def dfs(u: int, depth: int, val: int, vis: set[int], path: list[int]) -> None:
            if depth == charges:
                net = val - otm_penalty
                if net > best_val[0]:
                    best_val[0] = net
                    best_walk[:] = otm_prefix + list(path)
                return
            if val + (charges - depth) * max_step - otm_penalty <= best_val[0]:
                return
            nodes[0] += 1
            if nodes[0] > 25000:
                return
            nbs = [
                v for v in mm.G[u]
                if v not in vis and v not in occ and v not in avoid and mm.d.tiles[v].type in (201, 303)
            ]
            nbs.sort(key=lambda v: (mm.supply_save[v], mm.ev_ratio[v], -v), reverse=True)
            for v in nbs[:5]:
                vis.add(v)
                path.append(v)
                dfs(v, depth + 1, val + mm.supply_save[v], vis, path)
                path.pop()
                vis.remove(v)

        dfs(root, 0, 0, {tower, root}, [])
        return best_val[0], best_walk

    best_net, best_seq = search_from(tower, [], 0)
    # Also check 1-step or 2-step OTM entry via already-occupied neighbors (for 2815 -> 2814/2714 -> Lv6 cluster!)
    walk_cost = int(mm.eng._bagua_move_occ)
    for nb in mm.G[tower]:
        if nb in occ and nb not in mm.portals:
            net, seq = search_from(nb, [nb], walk_cost)
            if net > best_net:
                best_net, best_seq = net, seq
            for nb2 in mm.G[nb]:
                if nb2 != tower and nb2 in occ and nb2 not in mm.portals:
                    net2, seq2 = search_from(nb2, [nb, nb2], 2 * walk_cost)
                    if net2 > best_net:
                        best_net, best_seq = net2, seq2
    return best_net, best_seq


def _weighted_approach(z: SimSession, tid: int, dst: int) -> tuple[float, list[int]] | None:
    """Find lowest-regret physical path from team `tid` to `dst` (preferring fresh Lv3+ corridors over 8f OTM!)."""
    mm = z.mm
    tm = z.s.team(tid)
    src = tm.tile_id
    if src == dst:
        return 0.0, [src]
    occ = z.s.occupied_tiles
    walk_c = float(mm.eng._bagua_move_occ)
    at_trial_cap = len(tm.buff_ids) >= mm.d.buffs["max_buffs_per_team"]
    avoid = (
        {w for w, _ in mm.wm_towers}
        | {w for w, _ in mm.supply_towers}
        | {w for w, _ in mm.swift_towers}
    ) - {dst}

    dist: dict[int, float] = {src: 0.0}
    par: dict[int, int | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d_c, u = heapq.heappop(pq)
        if u == dst:
            path = []
            cur: int | None = dst
            while cur is not None:
                path.append(cur)
                cur = par[cur]
            path.reverse()
            return d_c, path
        if d_c > dist[u] + 1e-9:
            continue
        for v in mm.G[u]:
            if v in avoid:
                continue
            if v == dst:
                w_v = 0.0
            elif v in occ:
                w_v = walk_c
            else:
                tl = mm.d.tiles[v]
                if tl.type == 203 and at_trial_cap:
                    continue
                if tl.type == 302 and not z.can_trade():
                    continue
                w_v = max(0.5, mm.post_cost[v] - mm.base_exp[v] / TRUE_RHO + 1.5)
            nd = d_c + w_v
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                par[v] = u
                heapq.heappush(pq, (nd, v))
        p_dst = mm.portals.get(u)
        if p_dst is not None and u in occ and p_dst in occ and p_dst not in avoid:
            nd = d_c + 0.1
            if nd < dist.get(p_dst, 1e18):
                dist[p_dst] = nd
                par[p_dst] = u
                heapq.heappush(pq, (nd, p_dst))
    return None


def _execute_physical_walk(z: SimSession, tid: int, path: list[int]) -> bool:
    """Execute a physical walk coalescing occupied OTM hops cleanly."""
    mm = z.mm
    for a, b in pairwise(path):
        if z.eng.season_over(z.s):
            return False
        if mm.portals.get(a) == b:
            if z.s.team(tid).tile_id != a:
                # Move onto occupied portal entrance a via OTM
                if not z.move_and_resolve(tid, a, wait_days_if_needed=True):
                    return False
            if not z.fixed_teleport(tid, a, wait_days_if_needed=True):
                return False
        elif b in z.s.occupied_tiles:
            continue
        else:
            if not z.move_and_resolve(tid, b, wait_days_if_needed=True):
                return False
    return True


def _harvest_unclaimed_supply_towers(sim: SimSession) -> SimSession:
    """Cleanly harvest any unclaimed supply towers (2543/2815) onto optimal Lv6 chains before initial finish_sweep."""
    mm = sim.mm
    z = sim.clone()
    for _ in range(len(mm.supply_towers) + 1):
        pending = [(w, c) for w, c in mm.supply_towers if w not in z.s.occupied_tiles]
        if not pending:
            break
        best_choice = None
        for w, charges in pending:
            for tm in z.s.teams:
                if not tm.unlocked or tm.buff_remaining("兵粮") > 0:
                    continue
                res = _weighted_approach(z, tm.team_id, w)
                if res is not None:
                    d_c, path = res
                    if best_choice is None or d_c < best_choice[0]:
                        best_choice = (d_c, tm.team_id, w, charges, path)
        if best_choice is None:
            break
        _, tid, w, charges, path = best_choice
        if not _execute_physical_walk(z, tid, path):
            break
        if w not in z.s.occupied_tiles:
            break
        # Follow optimal fresh chain for all `charges` steps
        _, seq = _best_supply_chain(mm, w, set(z.s.occupied_tiles), charges=charges)
        for u in seq:
            if z.eng.season_over(z.s):
                break
            if u in z.s.occupied_tiles:
                continue
            if not z.move_and_resolve(tid, u, wait_days_if_needed=True):
                break
        # Drain any leftover supply charges on highest-save fresh adjacent tiles
        while z.s.team(tid).buff_remaining("兵粮") > 0 and not z.eng.season_over(z.s):
            cur_u = z.s.team(tid).tile_id
            nbs = [
                v for v in mm.G[cur_u]
                if v not in z.s.occupied_tiles and v not in mm.portals and mm.d.tiles[v].type in (201, 303)
            ]
            if not nbs:
                break
            nxt = max(nbs, key=lambda v: (mm.supply_save[v], mm.ev_ratio[v]))
            if not z.move_and_resolve(tid, nxt, wait_days_if_needed=True):
                break
    return z


def complete_macro_prefix(mm: MapModel, prefix_sim: SimSession, seed: int, log: LiveLogger) -> SimSession:
    """Turn an open D24-D30 macro prefix into a strong closed Day-90 seed route."""
    if prefix_sim.eng.season_over(prefix_sim.s):
        return prefix_sim
    log(
        f"completing open macro prefix @ Day {prefix_sim.s.day} "
        f"(lv={prefix_sim.s.level}, food={prefix_sim.s.food}, "
        f"rem_sup={sum(1 for w, _ in mm.supply_towers if w not in prefix_sim.s.occupied_tiles)})"
    )
    # Fast initial Day-90 seed (suffix=(), exchanges=0 — fourth_circuit immediately optimizes D24-D90!)
    # IMPORTANT: always run replay_polish if food > 60 or day < playable_days so we NEVER close with unspent food!
    work_base = _harvest_unclaimed_supply_towers(prefix_sim)
    best: SimSession | None = None
    for idx, (mode, toll, s_off) in enumerate([
        ("pruned", 2.2, 0),
        ("full", 2.5, 17),
    ]):
        if best is not None and best.s.food <= 60 and best.pure_exp() >= 64200:
            break
        try:
            _, cand, _ = finish_sweep(
                work_base.clone(),
                seed=seed + s_off,
                mode=mode,
                toll=toll,
                seconds=5.0,
                details={},
                price_rounds=1,
                exchanges=0,
                suffix=(),
                region_attempts=10,
                splice_attempts=10,
            )
            if cand.s.food > 60 or cand.s.day < mm.playable_days:
                replay_polish(cand, variant=seed + s_off)
            cand.close_remaining_days()
            try:
                cand, _ = withdraw_recover(work_base, cand, seed + s_off, lambda *a: None)
            except Exception:
                pass
            if cand.s.food > 60 or cand.s.day < mm.playable_days:
                # Re-open right after last physical action (in case finish_sweep already closed remaining days!)
                act_cmds = ("OCCUPY", "TRADE", "TRAIN", "TELEPORT", "MOVE", "SCROLL_TELEPORT")
                last_act = max(
                    (i for i, ln in enumerate(cand.lines) if ln.split() and ln.split()[0] in act_cmds),
                    default=len(cand.lines) - 1,
                )
                reopen = replay_prefix(use_named_moves(SimSession(mm)), cand.lines[: last_act + 1], named_moves=True)
                if not reopen.eng.season_over(reopen.s):
                    replay_polish(reopen, variant=seed + s_off + 1)
                    reopen.close_remaining_days()
                    if route_rank(reopen) > route_rank(cand):
                        cand = reopen
            cand, _ = optimize_tail(cand)
            if best is None or route_rank(cand) > route_rank(best):
                best = cand
            log.offer(cand, f"init_seed_{idx}")
        except Exception as exc:
            log(f"init_seed_{idx} warn: {exc}")
    # Last-resort greedy polish from work_base if finish_sweep left >500 food unspent
    if best is None or best.s.food > 500:
        fallback = work_base.clone()
        replay_polish(fallback, variant=seed + 99)
        fallback.close_remaining_days()
        fallback, _ = optimize_tail(fallback)
        if best is None or route_rank(fallback) > route_rank(best):
            best = fallback
            log.offer(best, "init_polish_fallback")
    if best is None:
        fallback = work_base.clone()
        replay_polish(fallback, variant=seed)
        fallback.close_remaining_days()
        best, _ = optimize_tail(fallback)
        log.offer(best, "init_fallback")
    return best


# ---------------------------------------------------------------------------
# Engine 1: Unshackled Play (Removes rebuild.py:71 day < s2_end block!)
# ---------------------------------------------------------------------------

def unshackled_play(
    base: SimSession,
    paths: dict[int, list[Visit]],
    order: str = "free_post_bagua",
    stop: int | None = None,
    *,
    stairs: list[tuple[int, int, int]] | None = None,
) -> tuple[SimSession, dict[str, Any]]:
    """Asynchronous crew replay WITHOUT rebuild.py:71's `day < s2_end` elastic block!

    Modes:
      - 'free_post_bagua': Protects pre-Bagua order until Bagua completes, then immediately unlocks D13/D14-D34!
      - 'stair_rush': Prioritizes highest-EXP/food legs while level < 190 to cross Lv140/Lv190 stairs early!
      - 'camp_rush': Prioritizes imminent camp legs ahead of D14/D21/D35 stage cliffs!
      - 'stair_and_camp': Hybrid nonlinear stair + camp cliff priority!
      - 'original' / 'dated' / 'work': Standard baselines.
    """
    z = base.clone()
    mm = z.mm
    cur = dict.fromkeys(paths, 1)
    stats: Counter[str] = Counter()
    if stairs is None:
        stairs = get_daily_food_stairs(mm)
    camps = set(mm.camps)
    wm_supers = set(mm.wm_super_targets)

    def next_stair_gap() -> int:
        for lv, exp_req, _ in stairs:
            if z.s.exp < exp_req:
                return exp_req - z.s.exp
        return 10**9

    def priority(t: int) -> tuple[float, int]:
        p = paths[t]
        j = cur[t]
        v = p[j]
        line_key = v.line
        if order in ("original", "dated", "free_post_bagua"):
            return (float(line_key), t)
        if order == "work":
            rem_ap = 1 + z.team_ap_avail(t) + (mm.playable_days - z.s.day) * z.d.season["daily_action_recovery"]
            return (-(len(p) - j) / rem_ap, t)
        # Lookahead for upcoming camp & upcoming EXP density
        camp_dist = next((k - j for k in range(j, min(len(p), j + 26)) if p[k].u in camps), None)
        next_end = next((b for _, _, b, _ in mm.camp_stages if b >= z.s.day), mm.playable_days)
        cliff_urgency = 1.0 if (next_end - z.s.day) <= 2 else (0.5 if (next_end - z.s.day) <= 5 else 0.15)
        score = float(line_key)
        if order in ("camp_rush", "stair_and_camp") and camp_dist is not None:
            score -= (500.0 * cliff_urgency + 160.0) / ((camp_dist + 1) ** 0.55)
        if order in ("stair_rush", "stair_and_camp") and z.s.level < 190:
            gap = next_stair_gap()
            # Estimate EXP/food over next 1..4 steps of team t
            has_wm = z.team_has_wm(t)
            win_exp = 0
            win_food = 1
            for k in range(j, min(len(p), j + 4)):
                u_k = p[k].u
                win_exp += mm.base_exp[u_k] + (mm.wm_bonus[u_k] if has_wm else 0)
                win_food += max(8, mm.post_cost[u_k])
            rate_bonus = (win_exp / win_food) * 400.0
            if v.u in wm_supers or has_wm:
                rate_bonus += 350.0
            # Strongly boost when within striking distance of crossing today's stair!
            if gap <= 1200:
                score -= rate_bonus * (2.2 if gap <= 450 else 1.2)
            else:
                score -= rate_bonus * 0.5
        return (score, t)

    max_post = max(mm.post_cost.values())
    while not z.eng.season_over(z.s):
        active = [t for t, p in paths.items() if cur[t] < len(p)]
        if not active:
            break
        if stop is not None and z.s.day > stop:
            break
        has_bagua = z.eng.has_bagua(z.s)
        for t in sorted(active, key=priority):
            p = paths[t]
            v = p[cur[t]]
            u = v.u
            if order == "dated" and v.day > z.s.day:
                continue
            # UNSHACKLED: only protect pre-Bagua tax; once Bagua is done, D13/D14-D34 are 100% unlocked!
            if order == "free_post_bagua" and not has_bagua and v.day > z.s.day:
                continue
            if v.portal:
                if v.fly:
                    ok = z.scroll_and_resolve(t, mm.portals[u], wait_days_if_needed=False)
                else:
                    ok = z.fixed_teleport(t, mm.portals[u], wait_days_if_needed=False)
            elif u in z.s.occupied_tiles:
                ok = True
            elif not z.eng.can_initiate_occupation(z.s.team(t), z.d.tiles[u])[0]:
                continue
            elif z.s.food < mm.post_cost[u] and not v.fly and not z.team_has_supply(t) and z.s.team(t).tile_id != u:
                continue
            elif v.fly:
                ok = z.scroll_and_resolve(t, u, wait_days_if_needed=False)
            else:
                ok = z.move_and_resolve(t, u, wait_days_if_needed=False)
            if ok:
                cur[t] += 1
                stats["visits"] += 1
                break
        else:
            if z.s.day >= mm.playable_days:
                break
            if (
                stats["visits"] == stats["last"]
                and z.s.food >= max_post * 7
                and min(paths[t][cur[t]].day for t in active) <= z.s.day
            ):
                stats["stalled"] += 1
                if stats["stalled"] > 2:
                    break
            else:
                stats["stalled"] = 0
            stats["last"] = stats["visits"]
            z.end_day()
    stats["left"] = sum(len(p) - cur[t] for t, p in paths.items())
    if stats["left"]:
        stats["blocked"] = [(t, paths[t][cur[t]].u) for t in paths if cur[t] < len(paths[t])]
    return z, dict(stats)


def unshackled_finish(
    z: SimSession,
    paths: dict[int, list[Visit]],
    policy: str,
    deadline: float,
    seed: int,
    stairs: list[tuple[int, int, int]],
) -> tuple[SimSession | None, dict[str, Any]]:
    result, stats = unshackled_play(z, paths, policy, stairs=stairs)
    if stats["left"] > 60:
        return None, stats
    if result.s.food > 40 or result.s.day < result.mm.playable_days:
        replay_polish(result, variant=seed, deadline=min(deadline, perf_counter() + 3.5))
    result.close_remaining_days()
    try:
        result, _ = optimize_tail(result)
    except Exception:
        pass
    return result, stats


# ---------------------------------------------------------------------------
# Engine 2: Nonlinear Lv190-Stair + Camp-Cliff Calendar Beam
# ---------------------------------------------------------------------------

def _nonlinear_calendar_value(
    z: SimSession,
    paths: dict[int, list[Visit]],
    cur: dict[int, int],
    cpos: dict[int, list[int]],
    unlock: dict[int, int],
    stairs: list[tuple[int, int, int]],
    d_just_ended: int,
) -> float:
    """True nonlinear food-equivalent value after end_day() on day d_just_ended.

    Exact terms:
      1. Realized value: pure_exp / TRUE_RHO + z.s.food
      2. Exact future rollover loss below remaining daily_food stairs (Lv100/Lv140/Lv190!):
         hitting Lv190 at D20 instead of D21/D22 saves +100/+200f immediately!
      3. Exact projected camp stage payouts (300/250/200/150/100) for all remaining camps,
         so pulling a camp across D14 or D21 immediately scores +50f!
      4. Pre-Bagua badge lag & AP overflow penalty.
    """
    mm = z.mm
    daily_ap = mm.d.season["daily_action_recovery"]
    ap_cap = mm.d.season["max_action_storage"]
    next_day = z.s.day  # already incremented by z.end_day()
    cur_df = int(mm.d.level_row(z.s.level)["daily_food"])

    # 1. Realized food-equivalent value
    val = z.pure_exp() / TRUE_RHO + z.s.food

    # 2. Exact nonlinear daily_food stair lookahead (every day below a stair costs 100f!)
    # Estimate available EXP rate per day from upcoming path visits (typically ~800-1400 EXP/day in D14-D21)
    upcoming_exp_per_day = max(550.0, cur_df * 0.65)
    # Check if any team has active WM or upcoming WM tower/super within 8 steps -> much higher burst EXP!
    for t, p in paths.items():
        if z.team_has_wm(t):
            upcoming_exp_per_day = max(upcoming_exp_per_day, 1600.0)
        else:
            for k in range(cur[t], min(len(p), cur[t] + 8)):
                if p[k].u in mm.wm_super_targets:
                    upcoming_exp_per_day = max(upcoming_exp_per_day, 1250.0)
                    break
    stair_pen = 0.0
    for lv, exp_req, _ in stairs:
        if z.s.exp < exp_req:
            gap = exp_req - z.s.exp
            # Exact discrete days remaining below this +100f stair + smooth proximity tiebreak
            est_days_below = min(15.0, max(1.0, (gap + upcoming_exp_per_day - 1) // upcoming_exp_per_day))
            stair_pen += 100.0 * est_days_below + 0.06 * min(gap, 1200)
    val -= stair_pen

    # 3. Exact camp-cliff projected value for all remaining camps in paths
    camp_proj = 0.0
    total_food_needed_by_stage = Counter()
    for t, p in paths.items():
        j0 = cur[t]
        ap_now = z.team_ap_avail(t)
        for c_idx in cpos[t]:
            if c_idx < j0:
                continue
            steps = c_idx - j0 + 1
            # Rough food along this team's steps to camp
            leg_food = sum(mm.post_cost[p[k].u] for k in range(j0, c_idx + 1))
            # Find earliest stage where team has enough AP (and shared food roughly suffices)
            chosen_payout = 100
            for _, _, st_end, payout in mm.camp_stages:
                if st_end < next_day:
                    continue
                days_avail = st_end - next_day  # inclusive days: next_day..st_end -> days_avail + 1 days of play
                ap_avail = ap_now + daily_ap * days_avail
                food_avail = z.s.food + cur_df * days_avail - total_food_needed_by_stage[st_end] * 0.5
                if ap_avail >= steps and food_avail + 350 >= leg_food:
                    chosen_payout = payout
                    total_food_needed_by_stage[st_end] += leg_food
                    break
            camp_proj += chosen_payout
            # Small smooth bonus for being closer to the next cliff
            next_end = next((b for _, _, b, _ in mm.camp_stages if b >= next_day), mm.playable_days)
            ap_short = max(0, steps - (ap_now + daily_ap * max(0, next_end - next_day)))
            if ap_short == 0:
                camp_proj += 8.0 / (1.0 + steps * 0.15)
    val += camp_proj

    # 4. Pre-Bagua badge lag & AP overflow penalty
    if not z.eng.has_bagua(z.s):
        lag = sum(max(0, unlock[t] - cur[t] + 1) for t in paths)
        waste = sum(
            max(0, z.team_ap_avail(t) + daily_ap - ap_cap)
            for t in paths
            if cur[t] <= unlock[t]
        )
        val -= lag * 44.0 + waste * 5.0

    return val


def nonlinear_day_beam(
    base: SimSession,
    paths: dict[int, list[Visit]],
    stop: int,
    deadline: float,
    rng: Random,
    stairs: list[tuple[int, int, int]],
    *,
    width: int = 6,
    tilt: int = 0,
) -> tuple[list[tuple[float, SimSession, dict[int, int]]], Counter]:
    """Unshackled nonlinear calendar beam with stair-trigger & camp-cliff rationing policies."""
    mm = base.mm
    teams = sorted(paths)
    orders = list(permutations(teams)) if len(teams) <= 4 else [tuple(teams)]
    camps = set(mm.camps)
    cpos = {t: [i for i, v in enumerate(p) if v.u in camps] for t, p in paths.items()}
    unlock = {t: max((i for i, v in enumerate(p) if v.u in mm.badge_set), default=0) for t, p in paths.items()}
    cliff_days = {b for _, _, b, _ in mm.camp_stages if b <= stop + 1} | {b - 1 for _, _, b, _ in mm.camp_stages if b <= stop + 1}
    stats: Counter[str] = Counter()
    frontier: list[tuple[float, SimSession, dict[int, int]]] = [(0.0, base, dict.fromkeys(teams, 1))]

    for d in range(base.s.day, min(mm.playable_days, stop + 1)):
        children: list[tuple[float, SimSession, dict[int, int]]] = []
        next_cliff = next((b for _, _, b, _ in mm.camp_stages if b >= d), mm.playable_days)

        for _, prior, begin in frontier:
            # Curated high-leverage policies (fast: 8-9 branches/state instead of 20!)
            policies: list[tuple[str, tuple[int, ...], int]] = []
            for order in orders:
                policies.append(("greedy", order, 0))
            base_order = orders[(d + tilt) % len(orders)]
            if prior.s.level < 190 and d <= 22:
                policies.append(("stair_first", base_order, 0))
            if d in cliff_days:
                policies.append(("camp_reserve", base_order, 0))
            if d in (13, 19, 20):
                policies.append(("greedy", base_order, 320))

            for p_idx, (pmode, order, hold_food) in enumerate(policies):
                if perf_counter() > deadline:
                    return frontier, stats
                z = prior.clone()
                cur = begin.copy()

                # Compute which teams have an imminent camp before next_cliff
                imminent_camp_teams = set()
                if pmode == "camp_reserve":
                    for t in teams:
                        w = next((c for c in cpos[t] if c >= cur[t]), None)
                        if w is not None and (w - cur[t]) <= 12:
                            imminent_camp_teams.add(t)

                # If stair_first, move the highest-EXP-density team to front
                eff_order = list(order)
                if pmode == "stair_first":
                    def _exp_density(t: int) -> float:
                        j = cur[t]
                        p = paths[t]
                        if j >= len(p):
                            return -1.0
                        has_wm = z.team_has_wm(t)
                        e_sum = sum(
                            mm.base_exp[p[k].u] + (mm.wm_bonus[p[k].u] if has_wm else 0)
                            for k in range(j, min(len(p), j + 4))
                        )
                        f_sum = sum(max(8, mm.post_cost[p[k].u]) for k in range(j, min(len(p), j + 4)))
                        return e_sum / max(1, f_sum) + (1.0 if has_wm else 0.0)
                    eff_order.sort(key=_exp_density, reverse=True)
                elif pmode == "camp_reserve" and imminent_camp_teams:
                    eff_order.sort(key=lambda t: (0 if t in imminent_camp_teams else 1, order.index(t)))

                # Identify next daily_food stair threshold
                next_stair_exp = next((er for _, er, _ in stairs if z.s.exp < er), None)

                for _turn in range(5):
                    prev_sum = sum(cur.values())
                    for t in eff_order:
                        p = paths[t]
                        while cur[t] < len(p):
                            j = cur[t]
                            v = p[j]
                            # Protect pre-Bagua tax unless Bagua already completed
                            if not z.eng.has_bagua(z.s) and j > unlock[t] and (p_idx + tilt) % 6 != 5:
                                break
                            # If holding food for next day's cliff, stop non-urgent moves once food drops near hold_food
                            if hold_food > 0 and z.s.food - mm.post_cost[v.u] < hold_food:
                                is_urgent = (v.u in camps) or (v.u in mm.badge_set)
                                if not is_urgent:
                                    break
                            # If camp_reserve, stop non-camp teams once food is low & an imminent camp hasn't fired
                            if (
                                pmode == "camp_reserve"
                                and imminent_camp_teams
                                and t not in imminent_camp_teams
                                and z.s.food < 420
                            ):
                                still_waiting = any(
                                    any(c >= cur[ct] for c in cpos[ct]) for ct in imminent_camp_teams
                                )
                                if still_waiting:
                                    break
                            # UNSHACKLED: no `v.day > stop` or `v.day > d + 2` block!
                            if not calendar_take(z, t, v):
                                break
                            cur[t] += 1
                            stats["visits"] += 1
                            # If stair_first just crossed the daily_food stair, let other teams take a turn!
                            if pmode == "stair_first" and next_stair_exp is not None and z.s.exp >= next_stair_exp:
                                next_stair_exp = next((er for _, er, _ in stairs if z.s.exp < er), None)
                                break
                            # Optional yield right after claiming a camp so sibling teams share leftover food
                            if v.u in camps and (p_idx + tilt) % 2 == 1:
                                break
                    if sum(cur.values()) <= prev_sum:
                        break

                z.end_day()
                val = _nonlinear_calendar_value(z, paths, cur, cpos, unlock, stairs, d)
                children.append((val, z, cur))
                stats["calendar_branches"] += 1

        children.sort(key=lambda a: -a[0])
        frontier = []
        seen = set()
        # Also guarantee top Lv/camp-diverse survivor stays in the beam!
        for val, z, cursor in children:
            sig = (
                tuple(cursor.items()),
                z.s.food,
                z.s.exp,
                z.s.teleport_scrolls,
                tuple(
                    (
                        a.tile_id,
                        a.action_times,
                        tuple(a.buff_ids),
                        tuple((b.kind, b.remaining) for b in a.strategic_buffs),
                    )
                    for a in z.s.teams
                ),
                frozenset(z.s.occupied_tiles),
            )
            if sig in seen:
                continue
            seen.add(sig)
            frontier.append((val, z, cursor))
            if len(frontier) >= width:
                break
        if not frontier:
            break
    return frontier, stats


def nonlinear_calendar_search(
    mm: MapModel,
    champ: SimSession,
    seed: int,
    deadline: float,
    log: LiveLogger,
    *,
    trials: int = 12,
    lock_mode: str = "t2",
) -> tuple[SimSession, SimSession | None]:
    """Run unshackled nonlinear calendar beam across D14-D34.

    Returns (best_full_sim, best_improved_prefix_sim_or_None).
    """
    rng = Random(seed)
    stairs = get_daily_food_stairs(mm)
    lock_idx = find_bagua_lock(mm, champ.lines) if lock_mode == "bagua" else find_t2_lock(mm, champ.lines)
    base, paths = extract(mm, champ.lines, lock_idx)
    log(f"nonlinear_calendar start from Day {base.s.day} (lock={lock_mode}, trials={trials})")

    best = champ
    best_pref_q = prefix_quality(champ, mm)
    best_pref_sim: SimSession | None = None
    seen_prefixes: set[tuple[str, ...]] = set()

    stop_choices = [22, 24, 26, 29, 32, 34]
    replay_policies = ("free_post_bagua", "stair_and_camp", "camp_rush", "original")

    for i in range(trials):
        if perf_counter() + 4.0 > deadline:
            break
        stop = min(stop_choices[i % len(stop_choices)] + rng.randint(0, 1), mm.playable_days - 1)
        width = rng.randint(3, 5)
        beam_dl = min(deadline - 2.5, perf_counter() + max(4.0, (deadline - perf_counter()) / max(1, trials - i)))
        beam, details = nonlinear_day_beam(base, paths, stop, beam_dl, rng, stairs, width=width, tilt=i)
        log(f"cal trial={i} stop=D{stop} w={width} branches={details['calendar_branches']}")
        for val, z, cursor in beam:
            if perf_counter() + 1.0 > deadline:
                break
            h = tuple(z.lines)
            if h in seen_prefixes:
                continue
            seen_prefixes.add(h)
            rem_paths = calendar_remaining(z, paths, cursor)
            pol = replay_policies[i % len(replay_policies)]
            res, r_stats = unshackled_finish(z, rem_paths, pol, deadline, seed + i, stairs)
            if not res:
                continue
            pq = prefix_quality(res, mm)
            if route_rank(res) > route_rank(best):
                best = res
                log.offer(best, "unshackled_cal")
            if pq > best_pref_q:
                best_pref_q = pq
                best_pref_sim = res.clone()
                log(
                    f"cal prefix upgrade! D29_eq={pq[0]} camp={pq[1]} roll={pq[2]} "
                    f"(full={res.pure_exp()} food={res.s.food})"
                )
    return best, best_pref_sim


# ---------------------------------------------------------------------------
# Engine 3: Unshackled D14-D34 Joint Residue + Stair-Push / Camp-Pull
# ---------------------------------------------------------------------------

def unshackled_offers(
    m: MapModel,
    paths: dict[int, list[Visit]],
    owned: set[int] | frozenset[int],
    rng: Random,
    depth: int,
    scale: int,
    wide: bool = True,
) -> list[Edit]:
    """Expanded local path substitution generator with stair-push & camp-pull edits unlocked."""
    rho = TRUE_RHO
    old = set(owned)
    all_visits = sorted((v.line, t, v) for t, p in paths.items() for v in p[1:])
    for _, _, v in all_visits:
        old.add(v.u)
        if v.portal:
            old.add(m.portals[v.u])
    forbidden = (
        set(m.portals)
        | set(dict(m.swift_towers + m.wm_towers + m.supply_towers))
        | set(m.camps)
        | set(m.wm_super_targets)
        | m.badge_set
    )
    new = set(m.G) - old - forbidden
    before = set(m.badges) - set(owned)
    end = 0 if not before else max((i for i, t, v in all_visits if v.u in before), default=10**9)
    if before - {v.u for _, _, v in all_visits}:
        end = 10**9
    possible = defaultdict(list)
    for u in new:
        for k in m.G[u]:
            possible[k].append(u)
    for k in possible:
        possible[k].sort()
    outputs: dict[tuple, Edit] = {}
    for t, p in paths.items():
        guard: set[int] = set()
        hold = 0
        for j, v in enumerate(p):
            if hold or v.u in forbidden or v.fly or v.portal:
                guard.add(j)
            hold = max(0, hold - 1)
            hold = max(hold, dict(m.swift_towers + m.supply_towers + m.wm_towers).get(v.u, 0))

        def add(i: int, j: int, inner: tuple[int, ...], toll: int = 0) -> None:
            if i in guard and p[i].u not in forbidden:
                return
            if j < len(p) and (p[j].portal or p[j].fly):
                return
            gone = tuple(v.u for v in p[i + 1 : j])
            addset = set(inner) - set(gone)
            remove = set(gone) - set(inner)
            diff = tuple(sorted(addset | remove))
            if not diff:
                return
            early = p[i].line < end
            day_i = p[i].day
            def fee(u: int) -> int:
                return m.post_cost[u] + (m.pre_tax[u] if early else 0)
            delta = sum(fee(u) for u in addset) - sum(fee(u) for u in remove) + toll
            exp = sum(m.base_exp[u] for u in addset) - sum(m.base_exp[u] for u in remove)
            # Relax pruning for D14-D21 stair-push (exp > 0) & camp-pull (delta < 0) edits!
            is_cliff_window = (not early) and (day_i <= 22)
            min_ev = -38.0 if (wide or is_cliff_window) else -16.0
            if exp <= 0 and delta >= 0:
                return
            if exp - rho * delta < min_ev:
                return
            tr = sum(m.d.tiles[u].type == 203 for u in addset) - sum(m.d.tiles[u].type == 203 for u in remove)
            key = (t, i, j, diff)
            e = Edit(t, i, j, tuple(inner), diff, delta, exp, tr, early)
            if key not in outputs or outputs[key].cost > delta:
                outputs[key] = e

        for i, v in enumerate(p):
            if (i in guard and v.u not in forbidden) or v.u in m.portals or v.fly:
                continue
            ends = defaultdict(list)
            for j in range(i + 1, min(i + scale + 2, len(p) + 1)):
                if j > i + 1 and (j - 1) in guard:
                    break
                if j == len(p):
                    add(i, j, ())
                    ends[None].append(j)
                elif p[j].line <= end or v.line >= end:
                    u = p[j].u
                    if u in m.G[v.u]:
                        add(i, j, ())
                    for a in m.G[u]:
                        ends[a].append(j)
            if not ends:
                continue
            frontier = [(0.0, (), v.u)]
            early = v.line < end
            for level in range(depth):
                nxt = []
                for score, walk, a in frontier:
                    for w in possible[a]:
                        if w in walk:
                            continue
                        seq = walk + (w,)
                        cost = score + max(-65.0, m.post_cost[w] - m.base_exp[w] / rho) + (m.pre_tax[w] if early else 0)
                        for j in ends.get(w, ()):
                            add(i, j, seq)
                        for j in ends.get(None, ()):
                            add(i, j, seq)
                        if level == 0 and m.d.tiles[w].type == 302 and i + 1 < len(p):
                            add(i, i + 1, seq, m.eng._move_occupied if early else m.eng._bagua_move_occ)
                        if level + 1 < depth:
                            nxt.append((cost + rng.uniform(-1.5, 1.5), seq, w))
                frontier = heapq.nsmallest(8 if wide else 5, nxt)
                if not frontier:
                    break
    return list(outputs.values())


def unshackled_residue_search(
    mm: MapModel,
    champ: SimSession,
    seed: int,
    deadline: float,
    log: LiveLogger,
    *,
    max_stages: int = 14,
) -> tuple[SimSession, SimSession | None]:
    """Unshackled residue optimizer unlocking D14-D34 + nonlinear stair-push & camp-pull edits!"""
    rng = Random(seed)
    stairs = get_daily_food_stairs(mm)
    lock_idx = find_t2_lock(mm, champ.lines)
    base, paths = extract(mm, champ.lines, lock_idx)
    active = champ
    best = champ
    best_pref_q = prefix_quality(champ, mm)
    best_pref_sim: SimSession | None = None
    seen: set[tuple] = set()
    counters: Counter[str] = Counter()

    # Check if Lv190 or camps still have room for cliff pushes!
    ms = route_milestones(mm, champ.lines)
    need_lv190_push = (ms["lv190_day"] is None) or (ms["lv190_day"] > 20)
    camp_set = set(mm.camps)
    log(
        f"unshackled_residue start @ Day {base.s.day} (bagua=D{ms['bagua_day']}, "
        f"lv190=D{ms['lv190_day']}, camp={ms['camp_food']}, push_190={need_lv190_push})"
    )

    for stage in range(max_stages):
        if perf_counter() + 2.5 >= deadline:
            break
        t_stage = perf_counter()
        options = unshackled_offers(
            mm, paths, base.s.occupied_tiles, rng,
            depth=rng.randint(3, 5), scale=rng.randint(6, 12), wide=(stage % 3 == 0),
        )
        keep = dependencies(mm, paths, base.s.occupied_tiles)
        timely = {t.team_id: mm.d.buffs["max_buffs_per_team"] - len(t.buff_ids) for t in active.s.teams}

        # Map each team position to whether a camp lies ahead on D13-D22
        camp_ahead: dict[tuple[int, int], bool] = {}
        for t, p in paths.items():
            has_c = False
            for idx_v in range(len(p) - 1, -1, -1):
                if p[idx_v].u in camp_set and p[idx_v].day <= 24:
                    has_c = True
                camp_ahead[t, idx_v] = has_c

        groups: dict[tuple, list[Edit]] = defaultdict(list)
        entry: dict[tuple, list[Edit]] = defaultdict(list)
        cliff_leads: list[tuple[str, Edit]] = []

        for e in options:
            if stage % 4 != 3 and not keep.isdisjoint(e.changes):
                continue
            reward = e.exp - e.cost * TRUE_RHO
            day_e = paths[e.team][e.a].day

            # UNSHACKLED residue.py:46: allow ALL post-Bagua days (not `day > s2_end + 4`!)
            if (not e.early) and reward >= -5.5 and abs(e.cost) < 900 and len(e.changes) < 22 and e.trials <= timely[e.team]:
                groups[option_key(e)].append(e)

            # Standard positive-EV leads (D14-D90 & occasional pre-Bagua)
            if reward >= 0.05 or (stage % 3 == 2 and reward >= -2.5 and e.early):
                entry[(e.early, e.exp, e.cost, e.trials)].append(e)

            # NONLINEAR STAIR-PUSH leads (D14-D21: positive EXP even with neutral/slightly negative linear EV!)
            if (not e.early) and 13 <= day_e <= 21 and e.exp >= 35 and reward >= -12.0 and e.trials <= timely[e.team]:
                cliff_leads.append(("stair_push", e))

            # NONLINEAR CAMP-PULL leads (D13-D22 ahead of a camp: saves food or shortens path!)
            if (not e.early) and 13 <= day_e <= 22 and camp_ahead.get((e.team, e.a), False):
                if (e.cost < 0 or len(e.inside) < (e.b - e.a - 1)) and reward >= -12.0 and e.trials <= timely[e.team]:
                    cliff_leads.append(("camp_pull", e))

        # Keep top 22 highest-EV distinct group keys so residue_table(depth=4) runs in <0.5s (testing 50+ real candidates!)
        if len(groups) > 22:
            top_keys = sorted(
                groups,
                key=lambda k: (k[0] - k[1] * TRUE_RHO, -abs(k[1]), len(groups[k])),
                reverse=True,
            )[:22]
            groups = {k: groups[k] for k in top_keys}
        summary = residue_table(mm, groups, depth=4, budget=420)
        counters["options"] = len(options)
        counters["groups"] = len(groups)
        counters["states"] = len(summary)

        # Assemble candidate edit bundles: standard linear + nonlinear stair-push + camp-pull
        plans: list[tuple[float, int, tuple, list[Edit], str]] = []
        for typ, leads in entry.items():
            early, exp_e, fee_e, _ = typ
            compat = [
                (gain + exp_e, cost + fee_e, ch)
                for gain, cost, ch in summary
                if cost + fee_e <= active.s.food + 80 and gain + exp_e > 0
            ]
            compat.sort(key=lambda v: (-v[0], len(v[2]), v[1]))
            for gain, cost, ch in compat[:10]:
                plans.append((float(gain), cost, ch, leads, "linear"))

        # Add nonlinear cliff-push bundles (allow up to +200f projected deficit if crossing Lv190 / +50f camp!)
        rng.shuffle(cliff_leads)
        for kind_c, lead_e in cliff_leads[:40]:
            food_slack = active.s.food + (200 if (kind_c == "stair_push" and need_lv190_push) else 60)
            compat = [
                (gain + lead_e.exp, cost + lead_e.cost, ch)
                for gain, cost, ch in summary
                if cost + lead_e.cost <= food_slack and gain + lead_e.exp >= -15
            ]
            compat.sort(key=lambda v: (-v[0] - (0.3 * lead_e.exp if kind_c == "stair_push" else -0.2 * lead_e.cost), len(v[2]), v[1]))
            for gain, cost, ch in compat[:3]:
                # Boost ranking so cliff bundles actually get tested!
                boost = 25.0 if (kind_c == "stair_push" and need_lv190_push) else 15.0
                plans.append((float(gain) + boost, cost, ch, [lead_e], kind_c))

        plans.sort(key=lambda x: (-x[0], len(x[2]), x[1]))

        tested = 0
        improved = False
        for j in range(min(120, max(30, len(plans)))):
            if not plans or perf_counter() + 1.0 >= deadline or tested >= 26:
                break
            score_p, cost_p, ch, leads, kind_p = plans[j % len(plans)] if j < len(plans) else rng.choice(plans[:20])
            lead = rng.choice(leads)
            chosen = [lead]
            claimed = footprint(lead)
            free = timely.copy()
            free[lead.team] -= lead.trials
            if free[lead.team] < 0:
                continue
            ok_pack = True
            for key_g in sorted(ch, key=lambda k: len(groups[k])):
                items = groups[key_g]
                st_idx = rng.randrange(len(items))
                placed = False
                for cand_e in items[st_idx:] + items[:st_idx]:
                    if cand_e.trials > free[cand_e.team] or not claimed.isdisjoint(footprint(cand_e)):
                        continue
                    # For cliff leads, avoid picking a balancing edit in D14-D21 that undoes the early push
                    if kind_p in ("stair_push", "camp_pull") and paths[cand_e.team][cand_e.a].day <= 22:
                        continue
                    chosen.append(cand_e)
                    claimed.update(footprint(cand_e))
                    free[cand_e.team] -= cand_e.trials
                    placed = True
                    break
                if not placed:
                    ok_pack = False
                    break
            if not ok_pack:
                continue

            sig = tuple(sorted((e.team, e.a, e.b, e.inside) for e in chosen))
            if sig in seen:
                continue
            seen.add(sig)
            tested += 1

            cand_paths = apply_edits(paths, chosen)
            replay_orders = ["free_post_bagua"]
            if kind_p == "stair_push":
                replay_orders = ["stair_and_camp", "free_post_bagua"]
            elif kind_p == "camp_pull":
                replay_orders = ["camp_rush", "free_post_bagua"]

            for ord_name in replay_orders:
                if perf_counter() + 0.8 >= deadline:
                    break
                y, r_stats = unshackled_finish(base, cand_paths, ord_name, deadline, seed + stage + tested, stairs)
                if not y:
                    counters["blocked"] += 1
                    continue
                pq = prefix_quality(y, mm)
                if pq > best_pref_q:
                    best_pref_q = pq
                    best_pref_sim = y.clone()
                    log(
                        f"residue({kind_p}) prefix upgrade! D29_eq={pq[0]} camp={pq[1]} roll={pq[2]} "
                        f"full={y.pure_exp()} food={y.s.food}"
                    )
                if route_rank(y) > route_rank(best):
                    best = y
                    active = y
                    log.offer(best, f"unshackled_res_{kind_p}")
                    base, paths = extract(mm, best.lines, lock_idx)
                    ms = route_milestones(mm, best.lines)
                    need_lv190_push = (ms["lv190_day"] is None) or (ms["lv190_day"] > 20)
                    improved = True
                    break
            if improved:
                break
        log(
            f"res stage={stage} tested={tested} opts={len(options)} cliff_leads={len(cliff_leads)} "
            f"best={best.pure_exp()} ({perf_counter() - t_stage:.1f}s)"
        )
        if stage >= 3 and tested == 0 and not improved:
            break
    return best, best_pref_sim


# ---------------------------------------------------------------------------
# Engine 5: Targeted Endgame Cleaner
#   (5a) Supply tower Lv6-chain polisher
#   (5b) Missed merchant harvester (3336 + all missed type==302)
#   (5c) Missed +EV pocket harvester (c4-1808, Slabs, Lv4+, 6-buff-safe Trials)
#   (5d) Lv1/Lv2 bridge eliminator
#   (5e) Local 2-opt & windowed exact Hamiltonian OTM crusher
# ---------------------------------------------------------------------------

def _materialize_trails(
    base: SimSession,
    trails: dict[int, list[int]],
    seed: int,
    claims: dict[int, int] | None = None,
) -> tuple[SimSession | None, dict[str, Any]]:
    """Strictly replay edited trails (supporting both floating supply & pure sweep) + optimize_tail."""
    try:
        if mobile_towers(base, trails):
            credit, spans = ration(base.mm, base.s.occupied_tiles, trails, claims=claims)
            trial, stats = replay_supply(base, trails, seed, credit, spans, claims=claims)
        else:
            trial = base.clone()
            stats = replay_ordered(trial, trails)
            trial.close_remaining_days()
        if any(stats["remaining_steps"]):
            return None, stats
        trial, _ = optimize_tail(trial)
        return trial, stats
    except Exception as exc:
        return None, {"error": str(exc)}


def _fast_trim_trails(
    base: SimSession,
    trails: dict[int, list[int]],
    deficit: int,
    *,
    protect: set[int] = frozenset(),
) -> dict[int, list[int]]:
    """O(N) 2ms marginal-tile trimmer freeing >= `deficit` food without invoking heavy paid_generate."""
    mm = base.mm
    old = set(base.s.occupied_tiles)
    protected = (
        set(protect)
        | set(mm.portals)
        | set(dict(mm.supply_towers + mm.wm_towers + mm.swift_towers))
        | set(mm.camps)
        | set(mm.badge_set)
        | set(mm.wm_super_targets)
    )
    out = {t: list(p) for t, p in trails.items()}
    counts = Counter(u for p in out.values() for u in p[1:])
    freed = 0
    while freed < deficit:
        best_drop = None
        for t, p in out.items():
            n = len(p)
            for i in range(n - 1, 0, -1):
                u = p[i]
                if u in old or u in protected or counts[u] != 1:
                    continue
                if i + 1 < n and p[i + 1] not in mm.G[p[i - 1]]:
                    continue
                if i + 1 < n and mm.portals.get(p[i - 1]) == p[i + 1]:
                    continue
                # Prefer dropping lowest ev_ratio (Lv2 -> Lv3 -> Slab -> Lv4), tiebreak near trail tail
                rank_drop = (mm.ev_ratio[u], -i)
                if best_drop is None or rank_drop < best_drop[0]:
                    best_drop = (rank_drop, t, i, u)
        if best_drop is None:
            break
        _, t, i, u = best_drop
        out[t].pop(i)
        counts[u] -= 1
        freed += mm.post_cost[u]
    return out


def _cashout_with_terminal_trim(
    base: SimSession,
    champ: SimSession,
    trails: dict[int, list[int]],
    seed: int,
    claims: dict[int, int] | None = None,
    protect: set[int] = frozenset(),
) -> SimSession | None:
    """Fast O(N) budget trim + strict RulesEngine replay + optimize_tail (50x faster than per-candidate paid_generate!)."""
    mm = base.mm
    bonus = ration(mm, base.s.occupied_tiles, trails, claims=claims)[0] if mobile_towers(base, trails) else 0
    slack = remaining_food(base) - projected_cost(base, trails) + bonus
    if slack < 0:
        trails = _fast_trim_trails(base, trails, -slack, protect=protect)
    cand, _ = _materialize_trails(base, trails, seed, claims=claims)
    if cand is not None and route_rank(cand) > route_rank(champ):
        return cand
    return None


def polish_supply_chains(mm: MapModel, champ: SimSession, seed: int, log: LiveLogger) -> SimSession:
    """(5a) If supply_saved < 1196 and floating supply towers exist, re-thread their 10-step windows onto Lv6 chains."""
    if champ.supply_saved >= 1196:
        return champ
    sb = find_dynamic_sweep_base(mm, champ, allow_floating_supply=True)
    if sb is None:
        return champ
    base, _ = sb
    paths = realized_trails(base, champ)
    if not paths:
        return champ
    mob = mobile_towers(base, paths)
    if not mob:
        return champ
    claims = shared_claims(base, paths, champ)
    best = champ
    log(f"supply_chain polish: current supply_saved={champ.supply_saved}, mobile={sorted(mob)}")

    for tower in sorted(mob):
        # Find which team visits `tower` first
        owner_t = idx_t = None
        for t, p in paths.items():
            for i, u in enumerate(p[1:], 1):
                if u == tower:
                    owner_t, idx_t = t, i
                    break
            if owner_t is not None:
                break
        if owner_t is None or idx_t is None:
            continue
        charges = dict(mm.supply_towers)[tower]
        # Occupied tiles BEFORE tower capture (approximate using base + prefix before idx_t)
        occ_approx = set(base.s.occupied_tiles) | set(paths[owner_t][:idx_t])
        # Check current 10-step saving
        p = paths[owner_t]
        cur_seen = set(occ_approx)
        cur_saved = 0
        cur_hits = 0
        end_idx = idx_t
        for j in range(idx_t + 1, len(p)):
            u = p[j]
            if mm.portals.get(p[j - 1]) == u:
                cur_seen.add(u)
                cur_hits += 1
            elif u not in cur_seen:
                cur_seen.add(u)
                cur_saved += mm.supply_save[u]
                cur_hits += 1
            end_idx = j
            if cur_hits >= charges:
                break
        if cur_saved >= 596:
            continue
        # Search better chain from `tower`
        net_val, best_seq = _best_supply_chain(mm, tower, occ_approx, charges=charges)
        if not best_seq or net_val <= cur_saved:
            continue
        # Splice `best_seq` right after `tower` and reconnect end of `best_seq` to a downstream point p[k]
        last_u = best_seq[-1]
        for k in range(end_idx, min(len(p), end_idx + 25)):
            if p[k] in mm.portals:
                break
            try:
                bridge = nx.shortest_path(mm.G, last_u, p[k])[1:-1]
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            if len(bridge) > 6 or any(b in mm.portals for b in bridge):
                continue
            cand_paths = {t_: list(q) for t_, q in paths.items()}
            cand_paths[owner_t][idx_t + 1 : k] = list(best_seq) + list(bridge)
            cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + tower + k, claims=claims, protect=set(best_seq) | {tower})
            if cand is not None:
                best = cand
                log.offer(best, f"supply_{tower}")
                paths = realized_trails(base, best) or paths
                claims = shared_claims(base, paths, best)
                break
    return best


def harvest_missed_merchants(
    mm: MapModel,
    champ: SimSession,
    seed: int,
    deadline: float,
    log: LiveLogger,
) -> SimSession:
    """(5b) Targeted harvester for merchant 3336 and ANY other missed merchant (type == 302)."""
    best = champ
    occ = set(best.s.occupied_tiles)
    missed = [u for u in mm.merchants if u not in occ]
    if not missed:
        return best
    sb = find_dynamic_sweep_base(mm, best, allow_floating_supply=True)
    if sb is None:
        return best
    base, _ = sb
    paths = realized_trails(base, best)
    if not paths:
        return best
    claims = shared_claims(base, paths, best) if mobile_towers(base, paths) else None
    log(f"merchant harvester: missed={missed} (3336_missed={3336 in missed})")

    # Prioritize 3336 first, then highest surplus merchants
    missed.sort(key=lambda u: (0 if u == 3336 else 1, -(mm.base_exp[u] / TRUE_RHO - mm.post_cost[u])))
    walk_cost = float(mm.eng._bagua_move_occ)
    old = set(base.s.occupied_tiles)

    for m_tile in missed:
        if perf_counter() + 1.5 > deadline:
            break
        if m_tile in best.s.occupied_tiles:
            continue
        paths = realized_trails(base, best)
        if not paths:
            break
        taken_all = old | {u for p in paths.values() for u in p[1:]}
        # Dijkstra backwards from m_tile (up to 6 steps) over G (no portals) to find cheapest approach from any trail node!
        dist: dict[int, float] = {m_tile: 0.0}
        nxt_hop: dict[int, int | None] = {m_tile: None}
        pq: list[tuple[float, int, int]] = [(0.0, 0, m_tile)]
        while pq:
            d_c, st, u = heapq.heappop(pq)
            if d_c > dist[u] + 1e-9 or st >= 6:
                continue
            for v in mm.G[u]:
                if v in mm.portals:
                    continue
                # Step cost to walk THROUGH u toward m_tile (if u == m_tile, m_tile's own cost is counted later)
                if u == m_tile:
                    step_c = 0.0
                elif u in taken_all:
                    step_c = walk_cost
                else:
                    step_c = max(1.0, mm.post_cost[u] - mm.base_exp[u] / TRUE_RHO)
                nd = d_c + step_c
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    nxt_hop[v] = u
                    heapq.heappush(pq, (nd, st + 1, v))

        def trace_to_m(anchor: int) -> list[int]:
            seq = []
            cur_v = nxt_hop.get(anchor)
            while cur_v is not None:
                seq.append(cur_v)
                cur_v = nxt_hop.get(cur_v)
            return seq

        # Rank best attachment points (t, i, approach_cost, mode)
        candidates: list[tuple[float, int, int, list[int], str]] = []
        for t, p in paths.items():
            for i, u in enumerate(p):
                if u not in dist or u in mm.portals:
                    continue
                app = trace_to_m(u)
                if not app or app[-1] != m_tile:
                    continue
                # Mode 1: Tail extension or tail replacement (near end of trail, no return trip!)
                if len(p) - 1 - i <= 18 and all(x not in mm.portals for x in p[i:]):
                    candidates.append((dist[u], t, i, app, "tail"))
                # Mode 2: Out-and-back spur (or exit to p[i+1] if adjacent to app!)
                if i + 1 < len(p) and p[i + 1] not in mm.portals:
                    ret_pen = 0.0 if p[i + 1] in mm.G[m_tile] else walk_cost * len(app)
                    candidates.append((dist[u] + ret_pen, t, i, app, "spur"))
        candidates.sort(key=lambda x: x[0])

        for est_c, t, i, app, mode in candidates[:12]:
            if perf_counter() + 0.8 > deadline:
                break
            p = paths[t]
            if mode == "tail":
                # Also try rotating tail p[i+1:][::-1] + app when p[-1] is adjacent to p[i]
                variants = [p[: i + 1] + app]
                if i + 2 < len(p) and p[-1] in mm.G[p[i]] and p[i + 1] in dist:
                    app2 = trace_to_m(p[i + 1])
                    if app2:
                        variants.append(p[: i + 1] + p[:i:-1] + app2)
                for new_p in variants:
                    cand_paths = {t_: list(q) for t_, q in paths.items()}
                    cand_paths[t] = new_p
                    cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + m_tile + i, claims=claims, protect=set(app))
                    if cand is not None:
                        best = cand
                        log.offer(best, f"merch_{m_tile}")
                        break
                if m_tile in best.s.occupied_tiles:
                    break
            else:
                # Spur: go from p[i] -> app (ending at m_tile) -> return to p[j] (j in i+1..min(len,i+5))
                inserted = None
                for j in range(i + 1, min(len(p), i + 6)):
                    if p[j] in mm.portals:
                        break
                    if p[j] in mm.G[m_tile]:
                        inserted = (j, list(app))
                        break
                    # Try 1-step neighbor between m_tile and p[j]
                    common = [w for w in mm.G[m_tile] if w in mm.G[p[j]] and w not in mm.portals]
                    if common:
                        w_best = min(
                            common,
                            key=lambda w: walk_cost if w in taken_all else max(0.0, mm.post_cost[w] - mm.base_exp[w] / TRUE_RHO),
                        )
                        inserted = (j, list(app) + [w_best])
                        break
                if inserted is None:
                    # Exact out-and-back return along app[-2::-1] + [p[i]]
                    inserted = (i + 1, list(app) + list(app[-2::-1]) + [p[i]])
                j_end, seq_ins = inserted
                cand_paths = {t_: list(q) for t_, q in paths.items()}
                cand_paths[t][i + 1 : j_end] = seq_ins
                cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + m_tile + i, claims=claims, protect=set(seq_ins))
                if cand is not None:
                    best = cand
                    log.offer(best, f"merch_{m_tile}")
                    break
    return best


def harvest_missed_high_ev(
    mm: MapModel,
    champ: SimSession,
    seed: int,
    deadline: float,
    log: LiveLogger,
) -> SimSession:
    """(5c) Targeted harvester for c4-1808 and ALL missed +EV tiles (Lv4+, Slabs, 6-buff-safe Trials)."""
    best = champ
    sb = find_dynamic_sweep_base(mm, best, allow_floating_supply=True)
    if sb is None:
        return best
    base, _ = sb
    paths = realized_trails(base, best)
    if not paths:
        return best
    claims = shared_claims(base, paths, best) if mobile_towers(base, paths) else None

    occ = set(best.s.occupied_tiles)
    missed = [
        u for u in mm.G
        if u not in occ
        and u not in mm.portals
        and mm.d.tiles[u].type in (201, 203, 303)
        and mm.ev_ratio[u] > TRUE_RHO + 1e-7
    ]
    if not missed:
        return best
    # Prioritize 1808, then highest food surplus!
    missed.sort(key=lambda u: (0 if u == 1808 else 1, -(mm.base_exp[u] / TRUE_RHO - mm.post_cost[u])))
    log(f"high-EV pocket harvester: {len(missed)} missed +EV tiles (1808_missed={1808 in missed})")

    for u in missed[:25]:
        if perf_counter() + 1.2 > deadline:
            break
        if u in best.s.occupied_tiles:
            continue
        paths = realized_trails(base, best)
        if not paths:
            break
        is_trial = mm.d.tiles[u].type == 203
        free_trials = {
            tm.team_id: mm.d.buffs["max_buffs_per_team"] - len(tm.buff_ids)
            for tm in best.s.teams
        }
        nbs_u = set(mm.G[u])
        done_u = False

        # Strategy 1: Direct 0-OTM triangle insertion (p[i] in nbs_u and p[i+1] in nbs_u) or tail append
        for t, p in paths.items():
            if is_trial and free_trials.get(t, 0) <= 0:
                continue
            for i in range(len(p)):
                if p[i] not in nbs_u:
                    continue
                if i + 1 == len(p):
                    cand_paths = {t_: list(q) for t_, q in paths.items()}
                    cand_paths[t].append(u)
                    cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + u, claims=claims, protect={u})
                    if cand is not None:
                        best = cand
                        log.offer(best, f"highEV_tail_{u}")
                        done_u = True
                        break
                elif p[i + 1] in nbs_u and mm.portals.get(p[i]) != p[i + 1]:
                    cand_paths = {t_: list(q) for t_, q in paths.items()}
                    cand_paths[t].insert(i + 1, u)
                    cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + u, claims=claims, protect={u})
                    if cand is not None:
                        best = cand
                        log.offer(best, f"highEV_tri_{u}")
                        done_u = True
                        break
            if done_u:
                break
        if done_u:
            continue

        # Strategy 2: Local exact 0-OTM Hamiltonian window re-ordering containing u (scoops c4-1808 cleanly!)
        for t, p in paths.items():
            if is_trial and free_trials.get(t, 0) <= 0:
                continue
            hit_positions = [i for i, x in enumerate(p) if x in nbs_u]
            if not hit_positions:
                continue
            pos = hit_positions[len(hit_positions) // 2]
            for half_w in (5, 8, 11):
                a = max(0, pos - half_w)
                b = min(len(p) - 1, pos + half_w)
                seg = p[a : b + 1]
                if len(seg) < 3 or any(x in mm.portals for x in seg):
                    continue
                # Unique interior nodes + u
                uniq_inner = list(dict.fromkeys(seg[1:-1] + [u]))
                if len(uniq_inner) > 22 or seg[0] in uniq_inner or seg[-1] in uniq_inner:
                    continue
                G_sub = mm.G.subgraph(uniq_inner)
                starts = [x for x in uniq_inner if mm.G.has_edge(seg[0], x)]
                ends = {x for x in uniq_inner if mm.G.has_edge(x, seg[-1])}
                if not starts or not ends:
                    continue
                hp = None
                for st_n in starts[:4]:
                    hp = find_ham_path_fast(G_sub, st_n, ends, max_nodes=35000)
                    if hp is not None:
                        break
                if hp is not None:
                    cand_paths = {t_: list(q) for t_, q in paths.items()}
                    cand_paths[t][a + 1 : b] = hp
                    cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + u + half_w, claims=claims, protect={u})
                    if cand is not None:
                        best = cand
                        log.offer(best, f"highEV_ham_{u}")
                        done_u = True
                        break
            if done_u:
                break
        if done_u:
            continue

        # Strategy 3: 1-step OTM spur (p[i] -> u -> p[i]) when surplus > 8 or leftover food exists
        surplus_u = mm.base_exp[u] / TRUE_RHO - mm.post_cost[u]
        if surplus_u >= 5.0 or best.s.food >= 20:
            for t, p in paths.items():
                if is_trial and free_trials.get(t, 0) <= 0:
                    continue
                for i in range(len(p) - 1):
                    if p[i] in nbs_u and p[i] not in mm.portals and mm.portals.get(p[i]) != p[i + 1]:
                        cand_paths = {t_: list(q) for t_, q in paths.items()}
                        cand_paths[t][i + 1 : i + 1] = [u, p[i]]
                        cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + u + 1000, claims=claims, protect={u})
                        if cand is not None:
                            best = cand
                            log.offer(best, f"highEV_spur_{u}")
                            done_u = True
                            break
                if done_u:
                    break
    return best


def eliminate_lv2_bridges(
    mm: MapModel,
    champ: SimSession,
    seed: int,
    deadline: float,
    log: LiveLogger,
) -> SimSession:
    """(5d) Eliminate avoidable Lv1/Lv2 normal bridge tiles (each Lv2 loses -7.11f, Lv1 loses -14.22f @ 45/136)."""
    best = champ
    sb = find_dynamic_sweep_base(mm, best, allow_floating_supply=True)
    if sb is None:
        return best
    base, _ = sb
    old = set(base.s.occupied_tiles)
    walk_cost = float(mm.eng._bagua_move_occ)

    for rnd in range(3):
        if perf_counter() + 1.5 > deadline:
            break
        paths = realized_trails(base, best)
        if not paths:
            break
        claims = shared_claims(base, paths, best) if mobile_towers(base, paths) else None
        count = Counter(u for p in paths.values() for u in p[1:])
        taken = old | set(count)
        improved_rnd = False

        # Find contiguous runs of fresh Lv1/Lv2 tiles in each team's trail
        runs: list[tuple[int, int, int, int]] = []  # (deficit_rank, t, i_before, j_after)
        for t, p in paths.items():
            i = 1
            while i < len(p):
                u = p[i]
                if u not in old and mm.d.tiles[u].type == 201 and mm.d.tiles[u].level <= 2:
                    j = i + 1
                    while (
                        j < len(p)
                        and p[j] not in old
                        and mm.d.tiles[p[j]].type == 201
                        and mm.d.tiles[p[j]].level <= 2
                    ):
                        j += 1
                    # Expand window by 1-2 tiles on each side (not crossing portals)
                    a = max(0, i - 1)
                    b = min(len(p) - 1, j)
                    if not any(x in mm.portals for x in p[a : b + 1]):
                        deficit = sum(
                            14 if mm.d.tiles[p[k]].level == 1 else 7
                            for k in range(i, j)
                        )
                        runs.append((deficit, t, a, b))
                    i = j
                else:
                    i += 1
        runs.sort(key=lambda x: -x[0])
        if rnd == 0:
            log(f"lv2_bridge_elim: found {len(runs)} Lv1/Lv2 runs in sweep")

        for _, t, a, b in runs[:24]:
            if perf_counter() + 1.0 > deadline:
                break
            p = paths[t]
            if b >= len(p):
                continue
            src, dst = p[a], p[b]
            bad_tiles = {
                x for x in p[a + 1 : b]
                if x not in old and mm.d.tiles[x].type == 201 and mm.d.tiles[x].level <= 2
            }
            if not bad_tiles:
                continue
            # Also try dropping dead-end Lv1/Lv2 tail if b == len(p) - 1
            if b == len(p) - 1 and mm.d.tiles[p[b]].type == 201 and mm.d.tiles[p[b]].level <= 2:
                cand_paths = {t_: list(q) for t_, q in paths.items()}
                cand_paths[t] = p[: a + 1]
                cand, _ = _materialize_trails(base, cand_paths, seed + rnd * 100 + a, claims=claims)
                if cand is not None and route_rank(cand) > route_rank(best):
                    best = cand
                    log.offer(best, "lv2_tail_drop")
                    improved_rnd = True
                    break

            # Dijkstra from src to dst avoiding bad_tiles & portals, preferring Lv3+/Slab/Merchant over OTM over Lv2
            dist = {src: 0.0}
            par: dict[int, int | None] = {src: None}
            pq: list[tuple[float, int, int]] = [(0.0, 0, src)]
            found_alt = None
            while pq:
                d_c, st, u = heapq.heappop(pq)
                if u == dst:
                    found_alt = []
                    cur_n = par[dst]
                    while cur_n is not None and cur_n != src:
                        found_alt.append(cur_n)
                        cur_n = par[cur_n]
                    found_alt.reverse()
                    break
                if d_c > dist[u] + 1e-9 or st >= 12:
                    continue
                for v in mm.G[u]:
                    if v in mm.portals or v in bad_tiles:
                        continue
                    if v == dst:
                        w_v = 0.0
                    elif v in taken:
                        w_v = walk_cost + 0.5
                    else:
                        tl = mm.d.tiles[v]
                        if tl.type == 203:
                            w_v = 999.0  # don't blindly add a trial without checking buff cap
                        elif tl.type == 201 and tl.level <= 2:
                            w_v = 25.0
                        else:
                            w_v = max(0.5, mm.post_cost[v] - mm.base_exp[v] / TRUE_RHO + 1.0)
                    nd = d_c + w_v
                    if nd < dist.get(v, 1e18):
                        dist[v] = nd
                        par[v] = u
                        heapq.heappush(pq, (nd, st + 1, v))
            if found_alt is None:
                continue
            # Also check if any non-Lv2 tile in p[a+1:b] was lost (don't drop high-EV tiles accidentally)
            lost_good = [
                x for x in p[a + 1 : b]
                if x not in bad_tiles and x not in old and count[x] == 1 and x not in found_alt
                and mm.ev_ratio[x] > TRUE_RHO + 1e-7
            ]
            if lost_good:
                continue
            cand_paths = {t_: list(q) for t_, q in paths.items()}
            cand_paths[t][a + 1 : b] = found_alt
            cand = _cashout_with_terminal_trim(base, best, cand_paths, seed + rnd * 100 + a, claims=claims)
            if cand is not None:
                best = cand
                log.offer(best, "lv2_bridge_elim")
                improved_rnd = True
                break
        if not improved_rnd:
            break
    return best


def crush_local_otm_and_2opt(
    mm: MapModel,
    champ: SimSession,
    seed: int,
    deadline: float,
    log: LiveLogger,
) -> SimSession:
    """(5e) Local 2-opt segment reversal + exact windowed Hamiltonian OTM crusher on sweep trails."""
    best = champ
    sb = find_dynamic_sweep_base(mm, best, allow_floating_supply=True)
    if sb is None:
        return best
    base, _ = sb
    old = set(base.s.occupied_tiles)

    for rnd in range(4):
        if perf_counter() + 1.5 > deadline:
            break
        paths = realized_trails(base, best)
        if not paths:
            break
        claims = shared_claims(base, paths, best) if mobile_towers(base, paths) else None
        improved = False

        # Pass A: Exact 2-opt segment reversal eliminating OTM revisits (window up to 80 steps, no portals!)
        for t, p in paths.items():
            if perf_counter() + 1.0 > deadline:
                break
            n = len(p)
            # Mark indices where p[i] is an OTM revisit (already occupied before step i)
            seen_t = set(old)
            otm_idx = []
            for i in range(1, n):
                if mm.portals.get(p[i - 1]) == p[i]:
                    seen_t.add(p[i])
                    continue
                if p[i] in seen_t:
                    otm_idx.append(i)
                else:
                    seen_t.add(p[i])
            if not otm_idx:
                continue

            # Try 2-opt: p[i] -> p[b] ..rev.. p[a] -> p[j] where p[i+1..a-1] or p[b+1..j-1] are OTM revisits!
            for idx_m in otm_idx:
                if perf_counter() + 0.8 > deadline:
                    break
                # Window around idx_m
                for a_pos in range(max(0, idx_m - 2), min(n - 3, idx_m + 1)):
                    if p[a_pos] in mm.portals:
                        continue
                    for b_pos in range(a_pos + 3, min(n, a_pos + 70)):
                        if p[b_pos - 1] in mm.portals or p[b_pos] in mm.portals:
                            break
                        # Check if reversing [a_pos+1 .. b_pos-1] skips at least one OTM node cleanly
                        # Case 1: skip p[a_pos+1] (an OTM step) if p[a_pos] connects to p[b_pos-1] and p[a_pos+2] connects to p[b_pos]
                        if (
                            a_pos + 2 < b_pos
                            and p[a_pos + 1] in old
                            and p[b_pos - 1] in mm.G[p[a_pos]]
                            and p[b_pos] in mm.G[p[a_pos + 2]]
                        ):
                            cand_paths = {t_: list(q) for t_, q in paths.items()}
                            cand_paths[t][a_pos + 1 : b_pos] = p[b_pos - 1 : a_pos + 1 : -1]
                            cand, _ = _materialize_trails(base, cand_paths, seed + rnd * 1000 + a_pos, claims=claims)
                            if cand is not None and route_rank(cand) > route_rank(best):
                                best = cand
                                log.offer(best, "2opt_otm")
                                improved = True
                                break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break

        if improved:
            continue

        # Pass B: Exact windowed 0-OTM Hamiltonian re-sequencing around every OTM step!
        for t, p in paths.items():
            if perf_counter() + 1.0 > deadline:
                break
            seen_t = set(old)
            otm_idx = []
            for i in range(1, len(p)):
                if mm.portals.get(p[i - 1]) == p[i]:
                    seen_t.add(p[i])
                    continue
                if p[i] in seen_t:
                    otm_idx.append(i)
                else:
                    seen_t.add(p[i])
            for idx_m in otm_idx[:18]:
                if perf_counter() + 0.8 > deadline:
                    break
                for half_w in (5, 8, 11):
                    a = max(0, idx_m - half_w)
                    b = min(len(p) - 1, idx_m + half_w)
                    seg = p[a : b + 1]
                    if len(seg) < 4 or any(x in mm.portals for x in seg):
                        continue
                    # Keep ONLY unique tiles that are fresh or needed — drop duplicate revisits!
                    occ_before = set(old) | set(p[: a + 1])
                    for other_t, other_p in paths.items():
                        if other_t != t:
                            # conservative: don't assume other team visited first
                            pass
                    fresh_inner = []
                    seen_in = set()
                    for x in seg[1:-1]:
                        if x not in occ_before and x not in seen_in and x != seg[0] and x != seg[-1]:
                            fresh_inner.append(x)
                            seen_in.add(x)
                    if not fresh_inner or len(fresh_inner) >= len(seg) - 2 or len(fresh_inner) > 22:
                        continue
                    G_sub = mm.G.subgraph(fresh_inner)
                    starts = [x for x in fresh_inner if mm.G.has_edge(seg[0], x)]
                    ends = {x for x in fresh_inner if mm.G.has_edge(x, seg[-1])}
                    if not starts or not ends:
                        continue
                    hp = None
                    for st_n in starts[:4]:
                        hp = find_ham_path_fast(G_sub, st_n, ends, max_nodes=35000)
                        if hp is not None:
                            break
                    if hp is not None:
                        cand_paths = {t_: list(q) for t_, q in paths.items()}
                        cand_paths[t][a + 1 : b] = hp
                        cand, _ = _materialize_trails(base, cand_paths, seed + rnd * 1000 + idx_m, claims=claims)
                        if cand is not None and route_rank(cand) > route_rank(best):
                            best = cand
                            log.offer(best, "ham_otm_crush")
                            improved = True
                            break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return best


def targeted_endgame_cleaner(
    mm: MapModel,
    champ: SimSession,
    seed: int,
    deadline: float,
    log: LiveLogger,
) -> SimSession:
    """Run all targeted endgame cleaners in sequence for the final +10-30 EXP squeeze."""
    best = champ
    best = polish_supply_chains(mm, best, seed + 1, log)
    if perf_counter() + 2.0 < deadline:
        best = harvest_missed_merchants(mm, best, seed + 2, min(deadline, perf_counter() + 18.0), log)
    if perf_counter() + 2.0 < deadline:
        best = harvest_missed_high_ev(mm, best, seed + 3, min(deadline, perf_counter() + 18.0), log)
    if perf_counter() + 2.0 < deadline:
        best = eliminate_lv2_bridges(mm, best, seed + 4, min(deadline, perf_counter() + 18.0), log)
    if perf_counter() + 2.0 < deadline:
        best = crush_local_otm_and_2opt(mm, best, seed + 5, min(deadline, perf_counter() + 18.0), log)
    if perf_counter() + 3.0 < deadline:
        try:
            _spur_dir = str(Path(__file__).resolve().parent)
            if _spur_dir not in sys.path:
                sys.path.insert(0, _spur_dir)
            from unshackled_spur import unshackled_spur_search
            best = unshackled_spur_search(mm, best, seed + 6, deadline, log)
        except Exception as exc:
            log(f"unshackled_spur warn: {exc}")
    best, _ = optimize_tail(best)
    log.offer(best, "endgame_clean")
    return log.best_sim.clone() if log.best_sim is not None and route_rank(log.best_sim) >= route_rank(best) else best


# ---------------------------------------------------------------------------
# Engine 4: Post-Polish Dynamic Re-Sweep Artillery
# ---------------------------------------------------------------------------

def dynamic_resweep(
    mm: MapModel,
    champ: SimSession,
    log: LiveLogger,
    *,
    phase: str,
    seed: int,
    exchange_vrp_s: float = 45.0,
    circuit_s: float = 160.0,
    floating_s: float = 45.0,
    roundtrip_s: float = 60.0,
    terminal_s: float = 45.0,
    cleaner_s: float = 40.0,
) -> SimSession:
    """Full dynamic re-sweep from earliest D24-D30 mobile-supply base (leveraging [mobile-supply-ready]!)."""
    best = champ

    # Primary base: earliest D24-D30 base (allowing unclaimed 2543/2815 — natively supported by fourth_circuit & fourth_exchange!)
    sb_float = find_dynamic_sweep_base(mm, best, allow_floating_supply=True)
    sb_pure = find_dynamic_sweep_base(mm, best, allow_floating_supply=False)
    sb_primary = sb_float or sb_pure

    if sb_primary is not None:
        base_f, b_idx_f = sb_primary
        paths_f = realized_trails(base_f, best)
        mob = mobile_towers(base_f, paths_f) if paths_f else set()
        log(
            f"[{phase}] dynamic D24-D30 base @ Day {base_f.s.day} (line {b_idx_f}, "
            f"food={base_f.s.food}, camp={base_f.camp_food_gained}, sup={base_f.supply_saved}, mobile={sorted(mob)})"
        )

        # 1a. Dedicated Supply-Tower CP-SAT Balls FIRST (2815->2914/3014/3114 South Lv6 cluster!) to push Supply -> 1188-1196!
        if best.supply_saved < 1192 and best.lines[:b_idx_f] == base_f.lines:
            try:
                from solver.alternative.fourth_circuit import circuit as fc_circuit, dispatch as fc_dispatch
                paths_sup = realized_trails(base_f, best)
                mob_sup = mobile_towers(base_f, paths_sup) if paths_sup else set()
                sup_regions: list[tuple[str, set[int], float]] = []
                if 2815 in mob_sup:
                    # South Col-13 Lv6 cluster (2814->2914->3014->3015->3115->3114->3215->3313) is 5-6 steps south of 2815!
                    for lbl, centers, rad, sec in [
                        ("2815_south_r3", (2815, 2914, 3014, 3114), 3, 14.0),
                        ("2815_south_r4", (2815, 2914, 3014), 4, 16.0),
                        ("2815_r5", (2815,), 5, 14.0),
                    ]:
                        reg = set()
                        for c_u in centers:
                            if c_u in mm.G:
                                reg.update(nx.single_source_shortest_path_length(mm.G, c_u, cutoff=rad))
                        sup_regions.append((lbl, reg, sec))
                if 2543 in mob_sup:
                    for lbl, centers, rad, sec in [
                        ("2543_lv6_r3", (2543, 2442, 2342), 3, 10.0),
                        ("2543_r4", (2543,), 4, 10.0),
                    ]:
                        reg = set()
                        for c_u in centers:
                            if c_u in mm.G:
                                reg.update(nx.single_source_shortest_path_length(mm.G, c_u, cutoff=rad))
                        sup_regions.append((lbl, reg, sec))
                for idx_r, (lbl, area, sec) in enumerate(sup_regions):
                    paths_sup = realized_trails(base_f, best)
                    if not paths_sup or best.supply_saved >= 1196:
                        break
                    cand_p, info_s = fc_circuit(
                        base_f, paths_sup, area, seed + 900 + idx_r, sec,
                        budget=False, reverse=True, duplicates=True, free_ends=True, use_caps=True,
                    )
                    if cand_p:
                        cand_s, st_s = fc_dispatch(base_f, best, cand_p, seed + 900 + idx_r, log, hard=True)
                        cand_s, _ = optimize_tail(cand_s)
                        log.offer(cand_s, f"{phase}_sup_{lbl}")
                        if log.best_sim is not None and route_rank(log.best_sim) > route_rank(best):
                            best = log.best_sim.clone()
            except Exception as exc:
                log(f"[{phase}] supply_balls warn: {exc}")

        # 1b. Unified VRP + Unfrozen-Portal + Supply-Flow CP-SAT right from D24-D30 base!
        total_cp_s = circuit_s + exchange_vrp_s
        if total_cp_s > 0 and best.lines[:b_idx_f] == base_f.lines:
            try:
                ex_step = 0 if exchange_vrp_s > 0 else 16
                cand, _ = circuit_improve(
                    base_f, best, seed + 23, perf_counter() + total_cp_s, log, exchange_step=ex_step
                )
                cand, _ = optimize_tail(cand)
                log.offer(cand, f"{phase}_circuit")
                if log.best_sim is not None and route_rank(log.best_sim) > route_rank(best):
                    best = log.best_sim.clone()
            except Exception as exc:
                log(f"[{phase}] fourth_circuit(mobile) warn: {exc}")

        # 2. Floating-supply tariff repair + terminal_exchange on D24-D30 base!
        if floating_s > 0 and best.lines[:b_idx_f] == base_f.lines:
            paths_f = realized_trails(base_f, best)
            mob = mobile_towers(base_f, paths_f) if paths_f else set()
            if mob and paths_f:
                try:
                    claims = shared_claims(base_f, paths_f, best)
                    cand, rep = floating_repair(
                        base_f, paths_f, seed + 5, seconds=min(10.0, floating_s * 0.4), claims=claims
                    )
                    if cand is not None:
                        cand, _ = optimize_tail(cand)
                        log.offer(cand, f"{phase}_float_rep")
                        if log.best_sim is not None and route_rank(log.best_sim) > route_rank(best):
                            best = log.best_sim.clone()
                    log(f"[{phase}] floating_repair: {rep}")
                except Exception as exc:
                    log(f"[{phase}] floating_repair warn: {exc}")

        if terminal_s > 0 and best.lines[:b_idx_f] == base_f.lines:
            try:
                cand, _ = terminal_exchange(base_f, best, deadline=perf_counter() + terminal_s, log=log)
                cand, _ = optimize_tail(cand)
                log.offer(cand, f"{phase}_term")
                if log.best_sim is not None and route_rank(log.best_sim) > route_rank(best):
                    best = log.best_sim.clone()
            except Exception as exc:
                log(f"[{phase}] terminal_exchange warn: {exc}")

    # 3. Roundtrip mosaic + bank on pure-sweep base (when supply towers are done)
    sb_pure_now = find_dynamic_sweep_base(mm, best, allow_floating_supply=False)
    if sb_pure_now is not None and roundtrip_s > 0:
        base_p, b_idx_p = sb_pure_now
        if best.lines[:b_idx_p] == base_p.lines:
            for kind, frac in (("mosaic", 0.55), ("bank", 0.45)):
                try:
                    paths_p = realized_trails(base_p, best)
                    if paths_p:
                        cand, _ = roundtrip_search(
                            base_p, best, paths_p,
                            {"seed": seed + (31 if kind == "mosaic" else 37), "kind": kind},
                            perf_counter() + roundtrip_s * frac, log,
                        )
                        cand, _ = optimize_tail(cand)
                        log.offer(cand, f"{phase}_rt_{kind}")
                        if log.best_sim is not None and route_rank(log.best_sim) > route_rank(best):
                            best = log.best_sim.clone()
                except Exception as exc:
                    log(f"[{phase}] roundtrip_{kind} warn: {exc}")

    # 4. Targeted endgame cleaner (supply chains, 3336 merchant, c4-1808/+EV, Lv2 bridges, 2-opt/Ham OTM, spur)!
    if cleaner_s > 0:
        best = targeted_endgame_cleaner(mm, best, seed + 53, perf_counter() + cleaner_s, log)

    return best


# ---------------------------------------------------------------------------
# Full Orchestrator & Dual Sealed Verification
# ---------------------------------------------------------------------------

def dual_verify_route(route_path: Path, mm: MapModel) -> dict[str, Any]:
    uv = verify_universal_route(
        route_path, season_id=26, purchase_exp=0, verify_trial_loadout=True, verbose=False
    )
    sv = verify_solver_route(
        route_path, season_id=26, purchase_exp=0, starting_food=6800, playable_days=90, verbose=False
    )
    for k in ("pure_exp", "food_left", "total_otm_food", "camp_food", "war_merit_bonus"):
        if uv[k] != sv[k]:
            raise AssertionError(f"Dual-verify mismatch on {k}: universal={uv[k]} vs solver={sv[k]}")
    ms = route_milestones(mm, route_path.read_text(encoding="utf-8").splitlines())
    if ms["pure_exp"] != uv["pure_exp"]:
        raise AssertionError(f"Milestone replay mismatch: {ms['pure_exp']} vs {uv['pure_exp']}")
    return {"universal": uv, "solver": sv, "milestones": ms}


def run_unshackled_polish(
    route_path: Path,
    out_dir: Path,
    *,
    tag: str,
    seed: int = 202,
    rounds: int = 2,
    calendar_s: float = 70.0,
    calendar_trials: int = 12,
    residue_s: float = 90.0,
    exchange_vrp_s: float = 45.0,
    circuit_s: float = 160.0,
    floating_s: float = 45.0,
    roundtrip_s: float = 55.0,
    terminal_s: float = 45.0,
    cleaner_s: float = 40.0,
    skip_initial_resweep: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = perf_counter()
    mm = make_model()
    raw_lines = route_path.read_text(encoding="utf-8-sig").splitlines()
    loaded = replay_prefix(use_named_moves(SimSession(mm)), raw_lines, named_moves=True)
    log = LiveLogger(out_dir, tag, verbose=verbose)

    if not loaded.eng.season_over(loaded.s):
        champ = complete_macro_prefix(mm, loaded, seed, log)
    else:
        champ = loaded
        log.offer(champ, "init")

    init_ms = route_milestones(mm, champ.lines)
    print(
        f"\n================ [{tag}] UNSHACKLED POLISH START ================\n"
        f"  Input: {route_path.name} | EXP={init_ms['pure_exp']} Lv={init_ms['level']} food={init_ms['food']} "
        f"OTM={init_ms['otm']} Camp={init_ms['camp_food']} WM={init_ms['wm_exp']} Sup={init_ms['supply_saved']} "
        f"B=D{init_ms['bagua_day']} Lv140=D{init_ms['lv140_day']} Lv190=D{init_ms['lv190_day']} "
        f"3336={init_ms['has_3336']} 1808={init_ms['has_1808']} Lv2={init_ms['lv2_count']}",
        flush=True,
    )

    # Step 0: Initial dynamic re-sweep + targeted cleaner!
    if not skip_initial_resweep:
        champ = dynamic_resweep(
            mm, champ, log, phase="s0", seed=seed,
            exchange_vrp_s=exchange_vrp_s,
            circuit_s=circuit_s,
            floating_s=floating_s,
            roundtrip_s=roundtrip_s,
            terminal_s=terminal_s,
            cleaner_s=cleaner_s,
        )

    # Iterative Unshackled Calendar + Residue + Post-Polish Dynamic Re-Sweep!
    for r in range(1, rounds + 1):
        r_seed = seed + r * 73
        print(
            f"\n================ [{tag}] ROUND {r}/{rounds} (cur={champ.pure_exp()} food={champ.s.food}) ================",
            flush=True,
        )
        before_prefix = prefix_quality(champ, mm)
        before_rank = route_rank(champ)
        alt_prefix_candidates: list[tuple[str, SimSession]] = []

        # Step A: Nonlinear Lv190-stair + camp-cliff calendar beam
        if calendar_s > 0:
            try:
                lock_m = "bagua" if r % 2 == 1 else "t2"
                champ, pref_c = nonlinear_calendar_search(
                    mm, champ, r_seed, perf_counter() + calendar_s, log,
                    trials=calendar_trials, lock_mode=lock_m,
                )
                if log.best_sim is not None and route_rank(log.best_sim) > route_rank(champ):
                    champ = log.best_sim.clone()
                if pref_c is not None and prefix_quality(pref_c, mm) > before_prefix:
                    alt_prefix_candidates.append(("cal_prefix", pref_c))
            except Exception as exc:
                log(f"R{r} calendar warn: {exc}")

        # Step B: Unshackled D14-D34 joint residue + stair-push/camp-pull
        if residue_s > 0:
            try:
                champ, pref_r = unshackled_residue_search(
                    mm, champ, r_seed + 19, perf_counter() + residue_s, log,
                )
                if log.best_sim is not None and route_rank(log.best_sim) > route_rank(champ):
                    champ = log.best_sim.clone()
                if pref_r is not None and prefix_quality(pref_r, mm) > before_prefix:
                    alt_prefix_candidates.append(("res_prefix", pref_r))
            except Exception as exc:
                log(f"R{r} residue warn: {exc}")

        # Step C: Post-polish dynamic re-sweep!
        # If calendar/residue found a strictly superior D14-D29 prefix (e.g. Lv190@D20 or +50f camp)
        # that didn't beat the full score yet only because its D30-D90 tail wasn't re-swept, re-sweep it NOW!
        if alt_prefix_candidates:
            alt_prefix_candidates.sort(key=lambda x: prefix_quality(x[1], mm), reverse=True)
            pname, psim = alt_prefix_candidates[0]
            if tuple(psim.lines) != tuple(champ.lines):
                log(f"R{r} launching dynamic re-sweep on upgraded D14-D29 prefix ({pname})!")
                psim_swept = dynamic_resweep(
                    mm, psim, log, phase=f"r{r}_{pname}", seed=r_seed + 41,
                    exchange_vrp_s=exchange_vrp_s,
                    circuit_s=circuit_s * 0.85,
                    floating_s=floating_s,
                    roundtrip_s=roundtrip_s * 0.6,
                    terminal_s=terminal_s,
                    cleaner_s=cleaner_s,
                )
                if log.best_sim is not None and route_rank(log.best_sim) > route_rank(champ):
                    champ = log.best_sim.clone()
                elif route_rank(psim_swept) > route_rank(champ):
                    champ = psim_swept

        # Always run full dynamic re-sweep on current champion with fresh seed
        champ = dynamic_resweep(
            mm, champ, log, phase=f"r{r}", seed=r_seed,
            exchange_vrp_s=exchange_vrp_s if (route_rank(champ) > before_rank or r == 1) else exchange_vrp_s * 0.5,
            circuit_s=circuit_s,
            floating_s=floating_s,
            roundtrip_s=roundtrip_s,
            terminal_s=terminal_s,
            cleaner_s=cleaner_s,
        )

    best = log.best_sim.clone() if log.best_sim is not None else champ
    best, _ = optimize_tail(best)
    log.offer(best, "final")
    best = log.best_sim or best

    final_path = out_dir / f"S26_{best.pure_exp()}_{best.s.food}f_{tag}_FINAL.txt"
    final_path.write_text("\n".join(best.lines) + "\n", encoding="utf-8", newline="\n")
    ver = dual_verify_route(final_path, mm)
    uv = ver["universal"]
    ms = ver["milestones"]
    elapsed = round(perf_counter() - t0, 1)

    print(
        f"\n=== [{tag}] DUAL-VERIFIED FINAL ({elapsed}s) ===\n"
        f"  File: {final_path}\n"
        f"  PureEXP={uv['pure_exp']} (delta={uv['pure_exp'] - init_ms['pure_exp']:+d}) "
        f"Lv={uv['final_level']} Food={uv['food_left']} OTM={uv['total_otm_food']} "
        f"WM={uv['war_merit_bonus']} Camp={uv['camp_food']} Sup={ms['supply_saved']} "
        f"Roll={uv['rollover_food']} Occ={uv['occupied_count']}\n"
        f"  Milestones: T1=D{ms['t1_day']} T2=D{ms['t2_day']} B=D{ms['bagua_day']} "
        f"Lv140=D{ms['lv140_day']} Lv190=D{ms['lv190_day']} | "
        f"3336={ms['has_3336']} 1808={ms['has_1808']} Lv2={ms['lv2_count']} missed+EV={ms['missed_pos_count']}",
        flush=True,
    )
    summary = {
        "tag": tag,
        "input": str(route_path),
        "file": str(final_path),
        "elapsed_s": elapsed,
        "initial_exp": init_ms["pure_exp"],
        "exp": uv["pure_exp"],
        "delta_exp": uv["pure_exp"] - init_ms["pure_exp"],
        "level": uv["final_level"],
        "food": uv["food_left"],
        "otm": uv["total_otm_food"],
        "wm": uv["war_merit_bonus"],
        "camp": uv["camp_food"],
        "supply": ms["supply_saved"],
        "rollover": uv["rollover_food"],
        "bagua_day": ms["bagua_day"],
        "lv140_day": ms["lv140_day"],
        "lv190_day": ms["lv190_day"],
        "occupied": uv["occupied_count"],
        "has_3336": ms["has_3336"],
        "has_1808": ms["has_1808"],
        "lv2_count": ms["lv2_count"],
        "missed_merchants": ms["missed_merchants"],
        "missed_pos_count": ms["missed_pos_count"],
        "history": log.history,
    }
    (out_dir / f"result_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Unshackled Full-Route Polisher & Batch-B Sweep Artillery")
    p.add_argument("--route", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=202)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--calendar-s", type=float, default=70.0)
    p.add_argument("--calendar-trials", type=int, default=12)
    p.add_argument("--residue-s", type=float, default=90.0)
    p.add_argument("--exchange-vrp-s", type=float, default=45.0)
    p.add_argument("--circuit-s", type=float, default=160.0)
    p.add_argument("--floating-s", type=float, default=45.0)
    p.add_argument("--roundtrip-s", type=float, default=55.0)
    p.add_argument("--terminal-s", type=float, default=45.0)
    p.add_argument("--cleaner-s", type=float, default=40.0)
    p.add_argument("--skip-initial-resweep", action="store_true")
    p.add_argument("--quiet", action="store_true")
    ns = p.parse_args()
    run_unshackled_polish(
        ns.route,
        ns.out_dir,
        tag=ns.tag,
        seed=ns.seed,
        rounds=ns.rounds,
        calendar_s=ns.calendar_s,
        calendar_trials=ns.calendar_trials,
        residue_s=ns.residue_s,
        exchange_vrp_s=ns.exchange_vrp_s,
        circuit_s=ns.circuit_s,
        floating_s=ns.floating_s,
        roundtrip_s=ns.roundtrip_s,
        terminal_s=ns.terminal_s,
        cleaner_s=ns.cleaner_s,
        skip_initial_resweep=ns.skip_initial_resweep,
        verbose=not ns.quiet,
    )


if __name__ == "__main__":
    main()
