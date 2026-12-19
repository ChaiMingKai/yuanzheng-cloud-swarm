"""S26 Lv1 Zerg Swarm Heavy CP-SAT / floating_supply / VRP Sweep Artillery Runner.

Unlocks full post-D24/D30 sweep power for BOTH partial D24-D30 macro prefixes AND full Day-90 routes:
  - Dynamic two-tier sweep base discovery:
      * mobile_base (D24-D30): Bagua + 15/15 camps + WM#1/WM#2 (0 active) + 3/3 scrolls + Lv190,
        ALLOWING supply towers (2543 / 2815) to still be unclaimed (`floating_supply` mode!).
      * pure_base (D28-D35): earliest boundary where supply towers + their buffs are also complete.
  - Stage 1 (Prefix completion, if input is not yet Day 90):
      * Smart anti-cannibalization beam harvester for any unclaimed supply towers (2543 / 2815)
        followed by multi-mode `finish_sweep` + `optimize_tail` -> legal Day-90 seed preserving
        exact `mobile_base` prefix!
  - Stage 2 (Multi-round Zerg CP-SAT Artillery):
      * Round A: `fourth_exchange` (6-buff safe cross-island VRP) -> `fourth_circuit` (unfrozen
        occupied portals, rho=45/136, whole + local balls) -> `floating_supply` + `terminal_exchange`
        on `mobile_base` (re-optimizing 2543/2815 on Lv6 chains!) -> `roundtrip` (mosaic + bank)
        -> `terminal_exchange` -> `optimize_tail`.
      * Round B (repeated `--rounds` times): `calendar_harvest` (with `optimize_tail`) + `residue`
        -> re-lock dynamic `(mobile_base, pure_base)` -> second `fourth_exchange` + `fourth_circuit`
        + `floating_supply` + `roundtrip` + `terminal_exchange` + `optimize_tail`.
  - Dual sealed verification (`verify_universal_route(..., verify_trial_loadout=True)` +
    `verify_solver_route(...)`), strictly headless (zero Tk!).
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
import heapq
import inspect
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / "_deps_optional"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if DEPS.is_dir() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))

from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from rules_engine.season_adapter import verify_universal_route
from solver.adaptive_d0.calendar import (
    day_beam,
    finish as calendar_finish,
    remaining as calendar_remaining,
)
from solver.adaptive_d0.rebuild import extract
from solver.adaptive_d0.residue import optimize as residue_optimize
from solver.adaptive_d0.roundtrip import search as roundtrip_search
from solver.alternative.alternating import Grid
from solver.alternative.floating_supply import (
    mobile_towers,
    ration,
    repair as floating_repair,
    shared_claims,
)
from solver.alternative.fourth_circuit import (
    capacity as circuit_capacity,
    circuit as circuit_solve,
    dispatch as circuit_dispatch,
    improve as circuit_improve,
    neighborhood as circuit_neighborhood,
    report as circuit_report,
)
from solver.alternative.fourth_exchange import (
    districts as exchange_districts,
    reassignment as exchange_reassignment,
)
from solver.alternative.recombine import hot_spots as trail_hot_spots, value as trail_value
from solver.alternative.terminal_exchange import exchange as terminal_exchange
from solver.core.model import MapModel, SimSession, verify_solver_route
from solver.core.named_moves import use_named_moves
from solver.macro.dispatch import replay_prefix
from solver.sweep.global_milp import macro_inventory, mandatory_missing
from solver.sweep.otm_tail import optimize_tail
from solver.sweep.polish import finish_sweep
from solver.sweep.stitch import balance_budget
from solver.sweep.sweep_pricing import realized_trails


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": dict(
        rounds=0,
        finish_s=10.0,
        finish_attempts=8,
        exchange_s=35.0,
        circuit_s=130.0,
        floating_s=30.0,
        roundtrip_s=45.0,
        terminal_s=30.0,
        calendar_s=0.0,
        calendar_trials=0,
        residue_s=0.0,
    ),
    "fast": dict(
        rounds=1,
        finish_s=7.0,
        finish_attempts=4,
        exchange_s=40.0,
        circuit_s=175.0,
        floating_s=35.0,
        roundtrip_s=50.0,
        terminal_s=35.0,
        calendar_s=40.0,
        calendar_trials=6,
        residue_s=55.0,
    ),
    "deep": dict(
        rounds=2,
        finish_s=8.0,
        finish_attempts=6,
        exchange_s=55.0,
        circuit_s=240.0,
        floating_s=50.0,
        roundtrip_s=70.0,
        terminal_s=45.0,
        calendar_s=60.0,
        calendar_trials=8,
        residue_s=90.0,
    ),
    "ultra": dict(
        rounds=3,
        finish_s=18.0,
        finish_attempts=16,
        exchange_s=70.0,
        circuit_s=360.0,
        floating_s=70.0,
        roundtrip_s=100.0,
        terminal_s=65.0,
        calendar_s=90.0,
        calendar_trials=12,
        residue_s=140.0,
    ),
}


class LiveLogger:
    def __init__(self, out_dir: Path, tag: str, *, quiet: bool = False):
        self.out_dir = out_dir
        self.tag = tag
        self.quiet = quiet
        self.best_exp = -1
        self.best_food = -1
        self.best_otm = 10**9
        self.best_sim: SimSession | None = None
        self.best_path: Path | None = None

    def __call__(self, *args):
        if self.quiet:
            if args and str(args[0]) in (
                "circuit entry",
                "promoted",
                "final",
                "after airlift",
                "terminal exchange",
                "metric",
            ):
                print(f"  [{self.tag}]", *args, flush=True)
        else:
            print(f"  [{self.tag}]", *args, flush=True)

    def offer(self, sim: SimSession, source: str = "opt") -> bool:
        if sim is None or not sim.eng.season_over(sim.s) or sim.s.purchased_exp != sim.mm.purchase_exp:
            return False
        key = (int(sim.pure_exp()), int(sim.s.food), -int(sim.total_otm))
        best_key = (self.best_exp, self.best_food, -self.best_otm)
        if key <= best_key:
            return False
        self.best_exp = int(sim.pure_exp())
        self.best_food = int(sim.s.food)
        self.best_otm = int(sim.total_otm)
        self.best_sim = sim.clone()
        out_path = self.out_dir / f"S26_{self.best_exp}_{self.best_food}f_{self.tag}_{source}.txt"
        out_path.write_text("\n".join(sim.lines) + "\n", encoding="utf-8", newline="\n")
        self.best_path = out_path
        print(
            f"  >>> NEW BEST [{self.tag}/{source}]: exp={self.best_exp} food={self.best_food} "
            f"otm={self.best_otm} wm={sim.wm_gained} camp={sim.camp_food_gained} "
            f"sup={sim.supply_saved} roll={sim.rollover_food} B=D{sim.bagua_day} -> {out_path.name}",
            flush=True,
        )
        return True


def _rank(sim: SimSession) -> tuple[int, int, int]:
    return (int(sim.pure_exp()), int(sim.s.food), -int(sim.total_otm))


def _safe_optimize_tail(sim: SimSession) -> SimSession:
    try:
        cand, _ = optimize_tail(sim)
        if cand is not None and _rank(cand) >= _rank(sim):
            return cand
    except Exception as exc:
        print(f"  [warn] optimize_tail: {exc}", flush=True)
    return sim


def _find_t2_lock(mm: MapModel, lines: list[str]) -> int:
    for idx, line in enumerate(lines):
        if line.startswith("Day") and idx > 0:
            probe = replay_prefix(use_named_moves(SimSession(mm)), lines[: idx + 1], named_moves=True)
            if len(probe.s.unlocked_team_ids) == 3:
                return idx + 1
    return 1


def _is_mobile_base_ok(probe: SimSession, champ: SimSession | None = None) -> bool:
    inv = macro_inventory(probe)
    rem_buffs = sum(b.remaining for t in probe.s.teams for b in t.strategic_buffs)
    ok = (
        inv["high_remaining"] == 0
        and inv["camp_remaining"] == 0
        and inv["unclaimed_wm"] == 0
        and inv["rem_wm"] == 0
        and rem_buffs == 0
        and probe.eng.has_bagua(probe.s)
        and probe.s.level >= 190
        and probe.s.teleport_scrolls == 0
        and not probe.eng.season_over(probe.s)
    )
    if not ok:
        return False
    if champ is not None:
        if champ.lines[: len(probe.lines)] != probe.lines:
            return False
        if realized_trails(probe, champ) is None:
            return False
    return True


def _is_pure_base_ok(probe: SimSession, champ: SimSession | None = None) -> bool:
    if not _is_mobile_base_ok(probe, champ):
        return False
    inv = macro_inventory(probe)
    return inv["unclaimed_supply"] == 0


def _find_sweep_bases(
    mm: MapModel,
    champ: SimSession,
    hint_prefix_lines: list[str] | None = None,
) -> tuple[tuple[SimSession, int] | None, tuple[SimSession, int] | None]:
    """Dynamically find earliest `(mobile_base, pure_base)` on the live champion.

    IMPORTANT: `_is_mobile_base_ok` is NON-MONOTONIC (e.g., True on D30-D32 before supply towers
    are claimed, False on D33-D34 while supply charges are mid-flight, True again on D35+).
    Therefore we use a single-pass incremental forward scan over Day boundaries instead of binary
    search — both 100% exact AND faster!
    """
    lines = champ.lines
    day_indices = [idx for idx, line in enumerate(lines) if line.startswith("Day") and idx > 0]

    mobile: tuple[SimSession, int] | None = None
    pure: tuple[SimSession, int] | None = None

    # First check exact hint_prefix_lines (if input macro stopped mid-day right after last camp/scroll!)
    if hint_prefix_lines and lines[: len(hint_prefix_lines)] == hint_prefix_lines:
        h_len = len(hint_prefix_lines)
        probe = replay_prefix(use_named_moves(SimSession(mm)), hint_prefix_lines, named_moves=True)
        if _is_mobile_base_ok(probe, champ):
            mobile = (probe, h_len)
            if _is_pure_base_ok(probe, champ):
                pure = (probe, h_len)

    if mobile is not None and pure is not None:
        return mobile, pure

    # Forward scan from Day 18 onward (exact even when mobile_base is non-monotonic on mid-supply days!)
    for idx in day_indices:
        end = idx + 1
        day_str = lines[idx].strip()
        try:
            day_num = int(day_str[3:])
        except ValueError:
            day_num = 99
        if day_num < 18:
            continue
        if mobile is not None and pure is not None and end >= mobile[1] and end >= pure[1]:
            break
        probe = replay_prefix(use_named_moves(SimSession(mm)), lines[:end], named_moves=True)
        if (mobile is None or end < mobile[1]) and _is_mobile_base_ok(probe, champ):
            mobile = (probe, end)
        if (pure is None or end < pure[1]) and _is_pure_base_ok(probe, champ):
            pure = (probe, end)
            if mobile is not None:
                break

    return mobile, pure


def _find_lv190_day(mm: MapModel, lines: list[str]) -> int | None:
    day_indices = [idx for idx, line in enumerate(lines) if line.startswith("Day") and idx > 0]
    lo, hi = 0, len(day_indices) - 1
    ans = None
    while lo <= hi:
        mid = (lo + hi) // 2
        idx = day_indices[mid]
        probe = replay_prefix(use_named_moves(SimSession(mm)), lines[: idx + 1], named_moves=True)
        if probe.s.level >= 190:
            ans = probe.s.day
            hi = mid - 1
        else:
            lo = mid + 1
    # DayX marker is at start of Day X (meaning Lv190 reached on Day X-1 or start of X); check exact day of Lv190
    if ans is None:
        return None
    # Scan exact actions between Day(ans-1) and Day(ans)
    prev_day = max(1, ans - 1)
    start_idx = next((i for i, l in enumerate(lines) if l.strip() == f"Day{prev_day}"), 0)
    sim = replay_prefix(use_named_moves(SimSession(mm)), lines[: start_idx + 1], named_moves=True)
    if sim.s.level >= 190:
        return sim.s.day
    end_idx = next((i for i, l in enumerate(lines) if l.strip() == f"Day{ans}"), len(lines))
    for i in range(start_idx + 1, end_idx + 1):
        sim = replay_prefix(use_named_moves(SimSession(mm)), lines[: i + 1], named_moves=True)
        if sim.s.level >= 190:
            return sim.s.day
    return ans


# ---------------------------------------------------------------------------
# Stage 1: Smart Supply Harvester & Prefix Completion (D24-D30 -> Day 90)
# ---------------------------------------------------------------------------


def _approach_path_to_tower(sim: SimSession, team_id: int, tower_u: int) -> list[tuple[int, bool]] | None:
    """Find min-loss path from `team_id`'s current tile to `tower_u`, avoiding cannibalizing
    the Lv6 supply cluster immediately around `tower_u`!
    Returns list of `(tile_id, is_portal_hop)`.
    """
    mm = sim.mm
    occ = sim.s.occupied_tiles
    rho = mm.marginal_ev_cutoff
    walk = float(sim.eng._bagua_move_occ)
    src = sim.s.team(team_id).tile_id
    if src == tower_u:
        return []

    # Identify Lv6 tiles near `tower_u` (and any other unclaimed supply towers) to preserve for charges!
    unclaimed_sups = {u for u, _ in mm.supply_towers if u not in occ}
    protected_l6: set[int] = set()
    for su in unclaimed_sups:
        for v, d in nx.single_source_shortest_path_length(mm.G, su, cutoff=6).items():
            if v not in occ and mm.d.tiles[v].type == 201 and mm.d.tiles[v].level >= 5:
                protected_l6.add(v)

    max_b = mm.d.buffs["max_buffs_per_team"]
    cur_b = len(sim.s.team(team_id).buff_ids)

    dist: dict[int, float] = {src: 0.0}
    prev: dict[int, tuple[int, bool] | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-9:
            continue
        if u == tower_u:
            break
        for v in mm.G[u]:
            if v == tower_u:
                w = 0.5
            elif v in occ:
                w = walk
            else:
                if v in unclaimed_sups:
                    continue  # don't accidentally trigger another supply tower en route
                t = mm.d.tiles[v]
                if t.type == 203 and cur_b >= max_b:
                    continue
                drag = max(0.0, mm.post_cost[v] - mm.base_exp[v] / rho)
                # Prefer high-EV fresh tiles over OTM, but strongly protect Lv5/6 cluster around tower!
                w = 1.2 + drag + (45.0 if v in protected_l6 else 0.0)
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = (u, False)
                heapq.heappush(pq, (nd, v))
        # Free occupied portal hop
        pb = mm.portals.get(u)
        if pb is not None and u in occ and pb in occ:
            nd = d + 0.05
            if nd < dist.get(pb, 1e18):
                dist[pb] = nd
                prev[pb] = (u, True)
                heapq.heappush(pq, (nd, pb))

    if tower_u not in prev:
        return None
    out: list[tuple[int, bool]] = []
    cur = tower_u
    while prev[cur] is not None:
        p, is_hop = prev[cur]  # type: ignore[misc]
        out.append((cur, is_hop))
        cur = p
    out.reverse()
    return out


def _best_supply_charge_chain(sim: SimSession, team_id: int, beam_width: int = 220) -> list[int]:
    """Beam search for the highest net-value sequence of `charges` fresh tiles to spend active
    supply charges (`兵粮`), allowing 0/1/2-step OTM bridges to catch split Lv6 clusters!
    """
    mm = sim.mm
    charges = sim.s.team(team_id).buff_remaining("兵粮")
    if charges <= 0:
        return []
    occ = set(sim.s.occupied_tiles)
    rho = mm.marginal_ev_cutoff
    walk = float(sim.eng._bagua_move_occ)
    unclaimed_sups = {u for u, _ in mm.supply_towers if u not in occ}
    max_b = mm.d.buffs["max_buffs_per_team"]
    cur_b = len(sim.s.team(team_id).buff_ids)
    src = sim.s.team(team_id).tile_id

    def tile_val(v: int) -> float:
        return float(mm.supply_save[v]) - max(0.0, mm.post_cost[v] - mm.base_exp[v] / rho)

    def can_take(v: int, used_trials: int) -> bool:
        if v in unclaimed_sups or v in mm.portals:
            return False
        t = mm.d.tiles[v]
        if t.type == 203 and cur_b + used_trials >= max_b:
            return False
        return True

    # State: (score, cur_tile, taken_tuple, used_trials)
    beam: list[tuple[float, int, tuple[int, ...], int]] = [(0.0, src, (), 0)]
    for _step in range(charges):
        nxt: list[tuple[float, int, tuple[int, ...], int]] = []
        for sc, cur, taken, ut in beam:
            taken_set = set(taken)
            direct_high = False
            # 1. Direct fresh neighbors (0 OTM)
            for v in mm.G[cur]:
                if v not in occ and v not in taken_set and can_take(v, ut):
                    val = tile_val(v)
                    if mm.supply_save[v] >= 56:
                        direct_high = True
                    nt = ut + (1 if mm.d.tiles[v].type == 203 else 0)
                    # Slight tie-break favoring lower remaining fresh Lv6 degree to keep clusters clean
                    nxt.append((sc + val, v, taken + (v,), nt))
            # 2. Short OTM bridge (1-2 steps via occ|taken_set) to reach a high-save fresh tile
            if not direct_high:
                # 1-hop and 2-hop through occupied/visited tiles
                layer1 = {w for w in mm.G[cur] if (w in occ or w in taken_set) and w not in mm.portals}
                seen_cand: set[int] = set()
                for w in layer1:
                    for v in mm.G[w]:
                        if v not in occ and v not in taken_set and v not in seen_cand and can_take(v, ut):
                            seen_cand.add(v)
                            val = tile_val(v) - walk
                            nt = ut + (1 if mm.d.tiles[v].type == 203 else 0)
                            nxt.append((sc + val, v, taken + (v,), nt))
                layer2 = {
                    w2
                    for w1 in layer1
                    for w2 in mm.G[w1]
                    if w2 != cur and w2 not in layer1 and (w2 in occ or w2 in taken_set) and w2 not in mm.portals
                }
                for w2 in layer2:
                    for v in mm.G[w2]:
                        if v not in occ and v not in taken_set and v not in seen_cand and can_take(v, ut):
                            if mm.supply_save[v] < 48:
                                continue
                            seen_cand.add(v)
                            val = tile_val(v) - 2.0 * walk
                            nt = ut + (1 if mm.d.tiles[v].type == 203 else 0)
                            nxt.append((sc + val, v, taken + (v,), nt))
        if not nxt:
            break
        nxt.sort(key=lambda x: -x[0])
        per_end: dict[int, int] = {}
        pruned = []
        for item in nxt:
            end = item[1]
            if per_end.get(end, 0) < 3:
                pruned.append(item)
                per_end[end] = per_end.get(end, 0) + 1
                if len(pruned) >= beam_width:
                    break
        beam = pruned

    if not beam:
        return []
    return list(beam[0][2])


def _execute_step_list(sim: SimSession, team_id: int, steps: list[tuple[int, bool]]) -> bool:
    for v, is_hop in steps:
        if sim.eng.season_over(sim.s):
            return False
        if is_hop:
            cur = sim.s.team(team_id).tile_id
            if cur != v and not sim.fixed_teleport(team_id, cur, wait_days_if_needed=True):
                return False
        else:
            if v in sim.s.occupied_tiles:
                # Only skip intermediate occupied steps if we will move past them; move_and_resolve handles OTM!
                continue
            if not sim.move_and_resolve(team_id, v, wait_days_if_needed=True):
                return False
    return True


def _drain_active_supply(sim: SimSession) -> SimSession:
    for tm in list(sim.s.teams):
        if not tm.unlocked:
            continue
        while sim.s.team(tm.team_id).buff_remaining("兵粮") > 0 and not sim.eng.season_over(sim.s):
            chain = _best_supply_charge_chain(sim, tm.team_id)
            if not chain:
                break
            progressed = False
            for v in chain:
                if sim.s.team(tm.team_id).buff_remaining("兵粮") <= 0:
                    break
                if v in sim.s.occupied_tiles:
                    continue
                if sim.move_and_resolve(tm.team_id, v, wait_days_if_needed=True):
                    progressed = True
                else:
                    break
            if not progressed:
                break
    return sim


def _harvest_unclaimed_supply_variants(start: SimSession, *, max_variants: int = 1) -> list[SimSession]:
    """Generate top post-supply states from a D24-D34 macro prefix with unclaimed supply towers.

    CRITICAL: Assigns DISTINCT teams to multiple supply towers and interleaves their movement
    and 10-charge Lv6 chains in parallel (only calling `end_day()` when NO assigned team can
    move), finishing both towers in ~4-6 days with ZERO wasted AP instead of 13 sequential days!
    """
    mm = start.mm
    base = _drain_active_supply(start.clone())
    unclaimed = sorted(u for u, _ in mm.supply_towers if u not in base.s.occupied_tiles)
    if not unclaimed:
        return [base]

    teams = list(base.s.unlocked_team_ids)
    # Prefer distinct-team parallel assignments (avoid idling 2 teams for 13 days!)
    plans: list[list[tuple[int, int]]] = []
    if len(unclaimed) == 2 and len(teams) >= 2:
        t0, t1 = unclaimed[0], unclaimed[1]
        d0, d1 = mm.bfs_dist(t0), mm.bfs_dist(t1)
        pairs = []
        for a in teams:
            for b in teams:
                if a == b:
                    continue
                cost = d0.get(base.s.team(a).tile_id, 999) + d1.get(base.s.team(b).tile_id, 999)
                pairs.append((cost, [(t0, a), (t1, b)]))
        pairs.sort(key=lambda x: x[0])
        plans = [p for _, p in pairs[:3]]
    else:
        for order in itertools.permutations(unclaimed):
            team_choices = []
            for tu in order:
                dmap = mm.bfs_dist(tu)
                ranked_t = sorted(teams, key=lambda t: dmap.get(base.s.team(t).tile_id, 999))
                team_choices.append(ranked_t[: min(2, len(ranked_t))])
            for assign in itertools.product(*team_choices):
                plans.append(list(zip(order, assign)))

    results: list[tuple[float, SimSession]] = []
    seen_sigs: set[tuple] = set()
    rho = mm.marginal_ev_cutoff

    for plan in plans:
        sim = base.clone()
        # Parallel interleaved state machine per assigned (tower, team)
        # phase[tid]: ("approach", tower_u, step_queue) | ("drain", chain_queue) | ("done",)
        tasks: dict[int, tuple[str, Any]] = {}
        for tu, tid in plan:
            path = _approach_path_to_tower(sim, tid, tu)
            if path is None:
                tasks.clear()
                break
            tasks[tid] = ("approach", (tu, list(path)))
        if not tasks:
            continue

        ok = True
        guard = 0
        while not sim.eng.season_over(sim.s) and guard < 600:
            guard += 1
            if all(st[0] == "done" for st in tasks.values()):
                break
            progressed = False
            # Try one non-waiting step for each active team in round-robin order
            for tid in sorted(tasks):
                mode, payload = tasks[tid]
                if mode == "done":
                    continue
                if mode == "approach":
                    tu, queue = payload
                    if tu in sim.s.occupied_tiles:
                        chain = _best_supply_charge_chain(sim, tid)
                        tasks[tid] = ("drain", chain) if chain else ("done", None)
                        progressed = True
                        continue
                    # Advance past already-occupied non-portal intermediate steps
                    while queue and (not queue[0][1]) and queue[0][0] in sim.s.occupied_tiles:
                        queue.pop(0)
                    if not queue:
                        # Recompute approach if interrupted
                        repath = _approach_path_to_tower(sim, tid, tu)
                        if repath is None:
                            ok = False
                            break
                        queue = list(repath)
                        tasks[tid] = ("approach", (tu, queue))
                        if not queue:
                            tasks[tid] = ("done", None)
                            continue
                    v, is_hop = queue[0]
                    if is_hop:
                        cur = sim.s.team(tid).tile_id
                        if cur == v or sim.fixed_teleport(tid, cur, wait_days_if_needed=False):
                            queue.pop(0)
                            progressed = True
                    else:
                        if sim.move_and_resolve(tid, v, wait_days_if_needed=False):
                            queue.pop(0)
                            progressed = True
                            if v == tu or sim.s.team(tid).buff_remaining("兵粮") > 0:
                                chain = _best_supply_charge_chain(sim, tid)
                                tasks[tid] = ("drain", chain) if chain else ("done", None)
                elif mode == "drain":
                    chain = payload
                    if sim.s.team(tid).buff_remaining("兵粮") <= 0:
                        tasks[tid] = ("done", None)
                        progressed = True
                        continue
                    while chain and chain[0] in sim.s.occupied_tiles:
                        chain.pop(0)
                    if not chain:
                        chain = _best_supply_charge_chain(sim, tid)
                        tasks[tid] = ("drain", chain)
                        if not chain:
                            tasks[tid] = ("done", None)
                            continue
                    if sim.move_and_resolve(tid, chain[0], wait_days_if_needed=False):
                        chain.pop(0)
                        progressed = True
                        if sim.s.team(tid).buff_remaining("兵粮") <= 0:
                            tasks[tid] = ("done", None)
            if not ok:
                break
            if not progressed:
                if sim.s.day >= mm.season_days:
                    ok = False
                    break
                sim.end_day()

        if not ok or sim.eng.season_over(sim.s):
            continue
        if any(u not in sim.s.occupied_tiles for u in unclaimed):
            continue
        _drain_active_supply(sim)
        sig = (sim.supply_saved, sim.total_otm, len(sim.s.occupied_tiles), sim.s.day)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        d_exp = sim.pure_exp() - start.pure_exp()
        d_food = (sim.s.food + (mm.season_days - sim.s.day) * 1600) - (
            start.s.food + (mm.season_days - start.s.day) * 1600
        )
        # Prefer early finish day (saves AP!) as well as high supply_saved & low OTM
        score = d_exp / rho + d_food - 6.0 * (sim.s.day - start.s.day)
        results.append((score, sim))

    if not results:
        return [base]
    results.sort(key=lambda x: -x[0])
    kept = [s for _, s in results[:max_variants]]
    for idx, s in enumerate(kept):
        print(
            f"  [stage1-supply #{idx}] day={s.s.day} (Δ{s.s.day-start.s.day}d) sup_saved={s.supply_saved} "
            f"(+{s.supply_saved - start.supply_saved}f) otm=+{s.total_otm - start.total_otm}f "
            f"occ=+{len(s.s.occupied_tiles) - len(start.s.occupied_tiles)}",
            flush=True,
        )
    return kept


def _complete_prefix_to_seed(
    start: SimSession,
    log: LiveLogger,
    *,
    seed: int,
    finish_s: float,
    finish_attempts: int,
) -> SimSession:
    """Stage 1: Complete a D24-D30 macro prefix into a high-scoring legal Day-90 seed."""
    print(
        f"\n================ [{log.tag}] STAGE 1: COMPLETING D{start.s.day} PREFIX -> DAY 90 ================",
        flush=True,
    )
    inv = macro_inventory(start)
    print(f"  [{log.tag} stage1] prefix inventory: {inv}, lv={start.s.level}, scrolls={start.s.teleport_scrolls}", flush=True)

    # Stage 1 tries DIRECT mobile_base finish_sweep first (zero pre-burned +152..184f supply OTM!),
    # then falls back to parallel 2-team supply pre-harvest if direct misses mandatory targets or low sup!
    configs = [
        ("pruned", 2.0, seed),
        ("full", 2.5, seed + 1),
        ("connected", 2.5, seed + 2),
    ]
    best: SimSession | None = None
    candidates_list = [("direct", start)]
    # Only compute supply pre-harvest lazily if direct fails to hit a strong clean seed!
    for s_idx in range(2):
        if s_idx == 0:
            stage_label, pstate = "direct", start
        else:
            if best is not None and not mandatory_missing(best) and best.supply_saved >= 1000 and best.pure_exp() >= 64600:
                break
            pre_states = _harvest_unclaimed_supply_variants(start, max_variants=1)
            if not pre_states or pre_states[0] is start:
                break
            stage_label, pstate = "presup", pre_states[0]
        local_clean = False
        for c_idx, (mode, toll, cseed) in enumerate(configs):
            if local_clean:
                break
            t0 = perf_counter()
            try:
                _, cand, _ = finish_sweep(
                    pstate,
                    seed=cseed + s_idx * 11,
                    seconds=finish_s,
                    details={"stage1": True, "supply_variant": stage_label, "mode": mode},
                    mode=mode,
                    toll=toll,
                    price_rounds=2,
                    exchanges=2,
                    capacity=False,
                    suffix=(),
                    use_splice=True,
                    region_attempts=max(6, finish_attempts),
                    splice_attempts=max(6, finish_attempts),
                    surplus_boost=True,
                    include_open_end_merchants=True,
                    verbose=False,
                )
                cand = _safe_optimize_tail(cand)
                miss = mandatory_missing(cand)
                print(
                    f"  [stage1 {stage_label}/{mode}] exp={cand.pure_exp()} f={cand.s.food} otm={cand.total_otm} "
                    f"sup={cand.supply_saved} miss={miss} ({perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                log.offer(cand, f"s1_{stage_label}_{mode}")
                if best is None or _rank(cand) > _rank(best):
                    best = cand
                if not miss:
                    local_clean = True
            except Exception as exc:
                print(f"  [warn] stage1 {stage_label}/{mode}: {exc}", flush=True)

    if best is None:
        raise RuntimeError("Stage 1 failed to produce any legal Day-90 completion!")
    return log.best_sim.clone() if log.best_sim is not None else best


# ---------------------------------------------------------------------------
# Stage 2 Operators: fourth_exchange, fourth_circuit, floating_supply,
# roundtrip, terminal_exchange, calendar_harvest, residue
# ---------------------------------------------------------------------------


def _cold_reassignment(base: SimSession, paths: dict[int, list[int]], rng: Random, seconds: float, step: int):
    """Cold-start PARALLEL_CHEAPEST_INSERTION + GLS 6-buff-safe cross-island VRP.

    Breaks warm-start local minima where one team is parked idle and two teams ping-pong across islands!
    """
    m = base.mm
    old = base.s.occupied_tiles
    paid = Counter(v for p in paths.values() for v in p[1:])
    rho = m.marginal_ev_cutoff
    walk = base.eng._bagua_move_occ
    positions = {t: p[0] for t, p in paths.items()}
    fresh = set(m.G) - old - set(m.portals)
    gain = {u: m.base_exp[u] / rho - m.post_cost[u] for u in fresh}
    special = (
        set(dict(m.supply_towers + m.wm_towers + m.swift_towers))
        | set(m.camps)
        | set(m.badge_set)
        | set(m.wm_super_targets)
    )
    required = {
        u for u in fresh
        if u in paid and ((gain[u] > 8 and m.d.tiles[u].type != 302) or u in special)
    }
    candidates = {u for u, g in gain.items() if g > 0.1} | required
    targets = sorted(candidates)
    ids = sorted(m.G)
    where = {u: i for i, u in enumerate(ids)}
    # Redundant-portal guard (#80): forbid opening any portal (u, v) whose land
    # components are already connected via existing free portals in `old`
    # (prevents ALPHA from opening a redundant 10th portal like 3649<->3849!).
    G_land = nx.Graph((a, b) for a, b in m.G.edges() if m.portals.get(a) != b)
    comp_of = {}
    for cid, comp in enumerate(nx.connected_components(G_land)):
        for node in comp:
            comp_of[node] = cid
    uf_parent = list(range(len(set(comp_of.values()))))

    def _uf_find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    for pu, pv in m.portals.items():
        if pu in old and pv in old and pu in comp_of and pv in comp_of:
            ra, rb = _uf_find(comp_of[pu]), _uf_find(comp_of[pv])
            if ra != rb:
                uf_parent[ra] = rb

    redundant_portals = {
        pu for pu, pv in m.portals.items()
        if (pu not in old or pv not in old)
        and pu in comp_of and pv in comp_of
        and _uf_find(comp_of[pu]) == _uf_find(comp_of[pv])
    }

    fee = {}
    levy = (1.12, 2.25, 0.85, 3.0, 1.6)[step % 5]
    for u in ids:
        if u in old or u in required:
            fee[u] = walk
        elif u in redundant_portals:
            fee[u] = 2000.0
        elif u in m.portals:
            fee[u] = m.post_cost[u]
        else:
            opening = levy + max(0.0, -gain[u])
            if u in candidates and u in paid:
                opening = max(opening, walk * 0.8)
            count = max(1, paid[u])
            fee[u] = (opening + (count - 1) * walk) / count + rng.random() * 0.04
    triples = [(where[u], where[v], fee[v]) for u in ids for v in m.G[u]]
    triples.extend((where[u], where[v], 0.01) for u, v in m.portals.items())
    rows, cols, weights = zip(*triples)
    adjacency = coo_matrix((weights, (rows, cols)), shape=(len(ids), len(ids))).tocsr()
    teams = sorted(paths)
    sites = targets + [positions[t] for t in teams]
    origins = list(range(len(targets), len(sites)))
    sink = len(sites)
    selected = [where[u] for u in sites]
    distance, parent = dijkstra(adjacency, indices=selected, directed=True, return_predecessors=True)
    price = np.maximum(0.0, distance[:, selected] - np.array([fee[v] for v in sites]))
    table = np.zeros((sink + 1, sink + 1), dtype=np.int64)
    table[:-1, :-1] = np.minimum(np.rint(price * 100), 1000000).astype(np.int64)
    for i, v in enumerate(targets):
        if gain[v] < 0 and v not in required:
            table[:, i] += round(-gain[v] * 100)
    manager = pywrapcp.RoutingIndexManager(sink + 1, len(teams), origins, [sink] * len(teams))
    router = pywrapcp.RoutingModel(manager)
    router.SetArcCostEvaluatorOfAllVehicles(router.RegisterTransitMatrix(table.tolist()))
    for i, u in enumerate(targets):
        if u not in required:
            router.AddDisjunction([manager.NodeToIndex(i)], int(round(max(0.01, gain[u]) * 100)))
    demand = [int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0) for u in targets] + [0] * (len(teams) + 1)
    limit = circuit_capacity(base, paths)
    cap_frac = (0.85, 0.78, 0.90)[step % 3]
    caps = [max(10, int(limit[t] * cap_frac)) for t in teams]
    router.AddDimensionWithVehicleCapacity(router.RegisterUnaryTransitVector(demand), 0, caps, True, "AP")
    max_buffs = int(m.d.buffs["max_buffs_per_team"])
    trial_demand = [1 if m.d.tiles[u].type == 203 else 0 for u in targets] + [0] * (len(teams) + 1)
    if any(trial_demand):
        trial_caps = [max(0, max_buffs - len(base.s.team(t).buff_ids)) for t in teams]
        router.AddDimensionWithVehicleCapacity(
            router.RegisterUnaryTransitVector(trial_demand), 0, trial_caps, True, "TRIAL"
        )
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.guided_local_search_lambda_coefficient = (0.12, 0.22, 0.08)[step % 3]
    params.time_limit.FromMilliseconds(round(1000 * seconds))
    params.log_search = False
    params.sat_parameters.num_search_workers = int(os.environ.get("SOLVER_CP_WORKERS", "1"))
    sol = router.SolveWithParameters(params)
    if sol is None:
        return None, dict(reason="no cold sol")
    ans = {}
    for team, t in enumerate(teams):
        cur = router.Start(team)
        p = [positions[t]]
        while True:
            nxt = sol.Value(router.NextVar(cur))
            if router.IsEnd(nxt):
                break
            a = manager.IndexToNode(cur)
            dest = manager.IndexToNode(nxt)
            j = selected[dest]
            trace = []
            while j != selected[a]:
                trace.append(ids[j])
                j = int(parent[a, j])
                if j < 0:
                    return None, dict(reason="unreachable")
            p.extend(reversed(trace))
            cur = nxt
        ans[t] = p
    return ans, dict(size=len(targets), value=sol.ObjectiveValue(), caps=caps)


def _run_fourth_exchange_pass(
    base: SimSession,
    champ: SimSession,
    log: LiveLogger,
    *,
    seed: int,
    budget_s: float,
    phase: str,
) -> SimSession:
    """Run 6-buff-safe cross-island VRP (cold-start PARALLEL_CHEAPEST_INSERTION + warm-start GLS),
    waking idle teams & collapsing portal ping-pong while strictly respecting `budget_s` wall time!
    """
    if budget_s <= 6.0:
        return champ
    paths = realized_trails(base, champ)
    if not paths:
        return champ
    t0 = perf_counter()
    deadline = t0 + budget_s
    rng = Random(seed + 441)
    best_paths = paths
    working = paths
    init_rep = circuit_report(base, best_paths)
    best_val = init_rep["value"]
    incumbent = champ

    def _eval_vrp(res, label: str, *, hard: bool = False):
        nonlocal incumbent, best_paths, best_val
        phys = circuit_report(base, res)
        if phys["food"] < -1500 or phys["food"] > 1500 or min(phys["room"].values()) < -5:
            balance_budget(base, res, reserve=0, respect_ap=True)
        bal = circuit_report(base, res)
        if min(bal["room"].values()) >= -2 and bal["value"] >= best_val - 180.0:
            cand, st = circuit_dispatch(base, incumbent, res, seed + 103 + hash(label) % 997, log, hard=hard)
            cand = _safe_optimize_tail(cand)
            if _rank(cand) > _rank(incumbent):
                incumbent = cand
                log.offer(incumbent, f"{phase}_{label}")
                real = realized_trails(base, incumbent)
                if real:
                    best_paths = real
                    best_val = circuit_report(base, best_paths)["value"]
            elif bal["value"] > best_val and not any(st.get("pending", (1,))):
                best_paths = res
                best_val = bal["value"]
            lens = {t: len(p) for t, p in res.items()}
            print(
                f"  [{log.tag} {phase}_{label}] lens={lens} phys={phys['value']:.1f} pay={phys['pay']} -> "
                f"bal={bal['value']:.1f} f={bal['food']} live={st.get('score')} pend={st.get('pending')}",
                flush=True,
            )

    # Phase 1: Cold-start 6-buff VRP (wakes idle teams & collapses cross-island portal ping-pong!)
    cold_steps = 3 if budget_s >= 40.0 else 2 if budget_s >= 25.0 else 1
    for ck in range(cold_steps):
        rem = deadline - perf_counter()
        if rem < 9.0:
            break
        try:
            res, _ = _cold_reassignment(base, best_paths, rng, min(10.0, rem * 0.45), ck)
            if res:
                _eval_vrp(res, f"cold{ck}", hard=True)
                working = best_paths
        except Exception as exc:
            print(f"  [warn] {phase}_cold{ck}: {exc}", flush=True)

    # Phase 2: Warm-start fourth_exchange.reassignment (refines Lv3+Lv4 corridors around the new skeleton!)
    step_s = max(8.0, min(13.0, max(8.0, (deadline - perf_counter() - 4.0) / 3.0)))
    for k in range(4):
        rem = deadline - perf_counter()
        if rem < 7.0:
            break
        try:
            res, _ = exchange_reassignment(base, working, rng, min(step_s, rem - 3.5), k)
        except Exception as exc:
            print(f"  [warn] {phase}_vrp k={k}: {exc}", flush=True)
            break
        if not res:
            working = best_paths
            continue
        _eval_vrp(res, f"vrp{k}", hard=(k == 3))
        working = best_paths if k % 2 else res

    # Phase 3: fourth_bundle if >= 18s remain
    if perf_counter() + 18.0 < deadline:
        try:
            from solver.alternative.fourth_bundle import bundles

            cand, best_paths, _ = bundles(base, incumbent, best_paths, seed, deadline + 130.0, log)
            cand = _safe_optimize_tail(cand)
            if _rank(cand) > _rank(incumbent):
                incumbent = cand
                log.offer(incumbent, f"{phase}_bundles")
        except Exception as exc:
            print(f"  [warn] {phase}_bundles: {exc}", flush=True)

    return log.best_sim.clone() if log.best_sim is not None else incumbent


def _run_fourth_circuit_pass(
    base: SimSession,
    champ: SimSession,
    log: LiveLogger,
    *,
    seed: int,
    budget_s: float,
    phase: str,
) -> SimSession:
    """High-RPM CP-SAT unfrozen-portal ball engine (zero wasted 36s whole-map timeout!):
      1. Compact Island+Portal-Hub balls (<= 210 nodes each) to collapse island portal loops.
      2. High-RPM local CP-SAT balls (k=1..50, radius 3..6, 2.2-4.5s each) around live hot-spots.
      3. Final hard dispatch + optimize_tail.
    """
    if budget_s <= 10.0 or champ.lines[: len(base.lines)] != base.lines:
        return champ
    paths = realized_trails(base, champ)
    if not paths:
        return champ

    t0 = perf_counter()
    deadline = t0 + budget_s
    rng = Random(seed + 13)
    mm = base.mm
    incumbent = champ
    best = paths
    stats = circuit_report(base, best)
    print(f"  [{log.tag} {phase}_circuit] entry: exp={incumbent.pure_exp()} {stats}", flush=True)

    # Phase 0: Dedicated Supply-Tower + High-Value Missed-Target CP-SAT sniper balls!
    # Covers BOTH tower hubs AND full Lv6 supply corridors (e.g. 2815 -> 2814..3313 south Lv6 cluster
    # at dist 5-6 from 2815!) plus any missed high-surplus merchants/Lv4s (like 3336, 3807).
    mob_now = sorted(mobile_towers(base, best))
    sniper_regions: list[tuple[str, set[int], float]] = []
    if mob_now:
        for tu in mob_now:
            # Build corridor ball covering tower `tu` + ALL unclaimed Lv6 tiles within BFS dist 7 of `tu`!
            dmap = nx.single_source_shortest_path_length(mm.G, tu, cutoff=7)
            l6_near = [
                v for v, d in dmap.items()
                if v not in base.s.occupied_tiles and mm.d.tiles[v].type == 201 and mm.d.tiles[v].level == 6
            ]
            # 1. Tight tower + rad=4 ball
            sniper_regions.append((f"sup{tu}_r4", set(nx.single_source_shortest_path_length(mm.G, tu, cutoff=4)), 6.0))
            # 2. Full tower-to-Lv6-cluster corridor ball (<180 nodes to unlock #83 old-trunk double-copies!)
            if l6_near:
                corridor = set(nx.single_source_shortest_path_length(mm.G, tu, cutoff=3))
                for v in l6_near:
                    corridor |= set(nx.single_source_shortest_path_length(mm.G, v, cutoff=2))
                if len(corridor) < 180:
                    sniper_regions.append((f"sup{tu}_l6corr", corridor, 10.0))
                else:
                    # Trim to rad=1 around Lv6s + rad=3 around tu
                    corridor = set(nx.single_source_shortest_path_length(mm.G, tu, cutoff=3))
                    for v in l6_near:
                        corridor.add(v)
                        corridor.update(mm.G[v])
                    if len(corridor) < 180:
                        sniper_regions.append((f"sup{tu}_l6tight", corridor, 10.0))
            # 3. Medium rad=5 ball centered at tower (<180 nodes for #83 double-copies!)
            r5 = set(nx.single_source_shortest_path_length(mm.G, tu, cutoff=5))
            if len(r5) < 180:
                sniper_regions.append((f"sup{tu}_r5", r5, 7.0))

    # Precompute land components once (used to exclude Comp 7 start island from missed_gems AND for Phase 1).
    G_land = nx.Graph((u, v) for u, v in mm.G.edges() if mm.portals.get(u) != v)
    comps = sorted(nx.connected_components(G_land), key=lambda c: -len(c))
    _sg = getattr(mm, "start_grid", None) or getattr(mm.d, "start_grid", 4730)
    start_comp = nx.node_connected_component(G_land, _sg) if _sg in G_land else set()

    # Also snipe missed positive-surplus merchants (302) & Lv4/5/6 tiles outside start island (Comp 7)!
    used_set = {u for p in best.values() for u in p} | base.s.occupied_tiles
    rho_now = mm.marginal_ev_cutoff
    missed_gems = [
        (mm.base_exp[u] / rho_now - mm.post_cost[u], u)
        for u in mm.G
        if u not in used_set
        and u not in start_comp
        and (mm.base_exp[u] / rho_now - mm.post_cost[u]) > 5.0
        and (mm.d.tiles[u].type == 302 or (mm.d.tiles[u].type == 201 and mm.d.tiles[u].level >= 4))
    ]
    missed_gems.sort(reverse=True)
    for _, gu in missed_gems[:5]:
        greg = set(nx.single_source_shortest_path_length(mm.G, gu, cutoff=4))
        if len(greg) <= 180 and (greg & used_set):
            sniper_regions.append((f"gem{gu}", greg, 4.5))

    if sniper_regions:
        sniper_impr = 0
        for sname, sreg, stime in sniper_regions:
            if perf_counter() + 14.0 >= deadline:
                break
            try:
                cand, _ = circuit_solve(
                    base, best, sreg, rng.randrange(10**7), min(stime, deadline - perf_counter() - 10.0),
                    budget=False, reverse=True, duplicates=True, free_ends=True, use_caps=True, explore=0,
                )
            except Exception as exc:
                print(f"  [warn] {phase}_{sname}: {exc}", flush=True)
                continue
            if cand:
                after = circuit_report(base, cand)
                delta = round(after["value"] - stats["value"], 3)
                if min(after["room"].values()) >= -2 and (after["value"], -after["pay"]) > (stats["value"], -stats["pay"]):
                    best, paths, stats = cand, cand, after
                    sniper_impr += 1
                    print(
                        f"  [{log.tag} {phase}_{sname} n={len(sreg)}] +{delta:.2f}f -> val={after['value']:.1f} pay={after['pay']} f={after['food']}",
                        flush=True,
                    )
        if sniper_impr:
            cand_s, st = circuit_dispatch(base, incumbent, best, seed + 77, log, hard=True)
            cand_s = _safe_optimize_tail(cand_s)
            if _rank(cand_s) > _rank(incumbent):
                incumbent = cand_s
                log.offer(incumbent, f"{phase}_sniper")
                real = realized_trails(base, incumbent)
                if real:
                    best = paths = real
                    stats = circuit_report(base, best)
            elif st.get("skip") or st.get("rejected") or any(st.get("pending", ())):
                real = realized_trails(base, incumbent)
                if real:
                    best = paths = real
                    stats = circuit_report(base, best)

    # Phase 1: Compact per-island + mainland-portal-hub balls (unfrozen occupied portals!)
    used_nodes = {u for p in best.values() for u in p}
    island_ball_end = t0 + min(budget_s * 0.28, 38.0)
    for ci, comp in enumerate(comps[1:], 1):
        if perf_counter() + 6.0 > min(island_ball_end, deadline - 12.0):
            break
        if len(comp) > 160 or not (comp & used_nodes):
            continue
        reg = set(comp)
        for u in list(comp):
            pb = mm.portals.get(u)
            if pb is not None:
                rad = 2 if len(comp) > 90 else 3
                reg |= set(nx.single_source_shortest_path_length(mm.G, pb, cutoff=rad))
        if len(reg) > 230:
            continue
        try:
            cand, det = circuit_solve(
                base, best, reg, rng.randrange(10**7), min(5.0, deadline - perf_counter() - 10.0),
                budget=False, reverse=True, duplicates=True, free_ends=True, use_caps=True, explore=0,
            )
        except Exception as exc:
            print(f"  [warn] {phase}_isl{ci}: {exc}", flush=True)
            continue
        if cand:
            after = circuit_report(base, cand)
            delta = round(after["value"] - stats["value"], 3)
            if min(after["room"].values()) >= -2 and (after["value"], -after["pay"]) > (stats["value"], -stats["pay"]):
                best, paths, stats = cand, cand, after
                print(
                    f"  [{log.tag} {phase}_isl{ci} n={len(reg)}] +{delta:.2f}f -> val={after['value']:.1f} pay={after['pay']} low={after['low']}",
                    flush=True,
                )

    # Phase 2: High-RPM local CP-SAT balls (k=1.., skipping oversized k%24==0 whole/active balls!)
    heat = Counter()
    improvements = 0
    last_disp = 0
    k = 1
    while perf_counter() + 10.0 < deadline:
        spots = trail_hot_spots(base, paths)
        area, mode = circuit_neighborhood(base, paths, spots, heat, rng, k)
        if len(area) > 240:
            # Skip oversized >240-node balls that burn 12-36s without improving; pick a crisp local ball!
            k += 1
            continue
        for u in area:
            heat[u] += 0.6
        rem = deadline - perf_counter() - 9.0
        if rem < 1.5:
            break
        timeout = min(rem, 4.5 if len(area) > 130 else 3.0 if len(area) > 70 else 2.0)
        alternate = (k % 7 == 6)
        try:
            cand, det = circuit_solve(
                base,
                paths,
                area,
                rng.randrange(10**7),
                timeout,
                budget=(k % 5 == 0),
                reverse=(k % 6 != 2),
                duplicates=(k % 4 != 1),
                free_ends=(k % 4 != 2),
                use_caps=True,
                explore=(2 if alternate else 0),
            )
        except Exception as exc:
            print(f"  [warn] {phase}_ball k={k}: {exc}", flush=True)
            k += 1
            continue
        if cand:
            prior = circuit_report(base, paths)
            after = circuit_report(base, cand)
            delta = round(after["value"] - prior["value"], 3)
            if min(after["room"].values()) >= -2 and (
                delta > 0 or (alternate and delta >= -12.0) or (delta == 0 and after["pay"] <= prior["pay"])
            ):
                paths = cand
                if (after["value"], -after["pay"]) > (stats["value"], -stats["pay"]):
                    gain_f = round(after["value"] - stats["value"], 2)
                    best, stats = paths, after
                    improvements += 1
                    print(
                        f"  [{log.tag} {phase}_ball k={k:2d} {mode:8s} n={len(area):3d}] +{gain_f:.2f}f -> "
                        f"val={after['value']:.1f} pay={after['pay']} low={after['low']} f={after['food']}",
                        flush=True,
                    )
        if improvements > last_disp and (improvements - last_disp >= 3 or k % 8 == 0):
            cand_s, st = circuit_dispatch(base, incumbent, best, seed + k, log, hard=False)
            cand_s = _safe_optimize_tail(cand_s)
            last_disp = improvements
            if _rank(cand_s) > _rank(incumbent):
                incumbent = cand_s
                log.offer(incumbent, f"{phase}_c{k}")
                real = realized_trails(base, incumbent)
                if real:
                    best = paths = real
                    stats = circuit_report(base, best)
            elif st.get("skip") or st.get("rejected") or any(st.get("pending", ())):
                # Roll back poisoned trails to live incumbent (#46 fix)
                real = realized_trails(base, incumbent)
                if real:
                    best = paths = real
                    stats = circuit_report(base, best)
        k += 1

    # Final hard dispatch!
    cand_s, st = circuit_dispatch(base, incumbent, best, seed + 999, log, hard=True)
    cand_s = _safe_optimize_tail(cand_s)
    if _rank(cand_s) > _rank(incumbent):
        incumbent = cand_s
        log.offer(incumbent, f"{phase}_circuit")
    print(
        f"  [{log.tag} {phase}_circuit] done ({perf_counter()-t0:.1f}s, balls={k-1}, impr={improvements}): "
        f"exp={incumbent.pure_exp()} f={incumbent.s.food} otm={incumbent.total_otm} val={stats['value']}",
        flush=True,
    )
    return log.best_sim.clone() if log.best_sim is not None else incumbent


def _run_floating_supply_pass(
    mobile_base: SimSession,
    champ: SimSession,
    log: LiveLogger,
    *,
    seed: int,
    budget_s: float,
    phase: str,
) -> SimSession:
    """Re-optimize unclaimed supply towers (2543 / 2815) on `mobile_base` (D24-D30) via:
      1. `alternating.Grid(..., vouchers=True)` + `floating_supply.repair`
      2. `terminal_exchange(mobile_base, ...)` (natively supply-tariff & replay_supply aware!)
    """
    if budget_s <= 5.0 or champ.lines[: len(mobile_base.lines)] != mobile_base.lines:
        return champ
    paths = realized_trails(mobile_base, champ)
    if not paths:
        return champ
    mob = mobile_towers(mobile_base, paths)
    if not mob:
        return champ

    t0 = perf_counter()
    deadline = t0 + budget_s
    incumbent = champ
    claims = shared_claims(mobile_base, paths, incumbent)
    init_credit, _ = ration(mobile_base.mm, mobile_base.s.occupied_tiles, paths, claims=claims)
    print(
        f"  [{log.tag} {phase}_float] UNLOCKED mobile_base Day {mobile_base.s.day} "
        f"mobile_towers={sorted(mob)} init_credit={init_credit}f (budget={budget_s:.0f}s)",
        flush=True,
    )

    # Step 1: Direct floating_supply.repair on current paths (fast baseline!)
    try:
        res, chk = floating_repair(
            mobile_base, paths, seed + 17, seconds=min(4.0, budget_s * 0.15), claims=claims
        )
        print(f"  [{log.tag} {phase}_float] direct repair: {chk}", flush=True)
        if res is not None:
            res = _safe_optimize_tail(res)
            if _rank(res) > _rank(incumbent):
                incumbent = res
                log.offer(incumbent, f"{phase}_float_rep")
                paths = realized_trails(mobile_base, incumbent) or paths
    except Exception as exc:
        print(f"  [warn] {phase}_float_rep: {exc}", flush=True)

    # Step 2: Grid(..., vouchers=True) mobile-supply SA (if Grid accepts these paths cleanly!)
    sa_deadline = t0 + budget_s * 0.50
    if perf_counter() + 4.0 < sa_deadline:
        try:
            grid = Grid(mobile_base)
            rng = Random(9421 + seed)

            def score(walk):
                return trail_value(mobile_base, walk) + ration(
                    mobile_base.mm, mobile_base.s.occupied_tiles, walk
                )[0]

            peak = paths
            working = paths
            top = score(peak)
            best_seen = top
            seen_keys = set()
            for k in range(28):
                if perf_counter() + 3.0 > sa_deadline:
                    break
                if k % 6 == 0:
                    working = peak
                temp = (0.5, 2.5, 5.2, 3.2, 1.5, 4.2)[k % 6]
                pool = (0.0, 0.05, 0.0, 0.08, 0.04, 0.12)[k % 6]
                offset = {}
                if k % 6 in (1, 2, 4, 5):
                    for u, c in mobile_base.mm.supply_towers:
                        if u not in mob:
                            continue
                        for v, d in mobile_base.mm.bfs_dist(u).items():
                            if d <= c + 4:
                                offset[v, False] = rng.uniform(-3.0, 3.0)
                try:
                    trial, st = grid.optimize(
                        working,
                        rng.randrange(1 << 29),
                        iterations=22000 if k == 0 else 55000,
                        heat=temp,
                        reuse=pool,
                        reserve=-[60, 220, 140, 30, 180, 0][k % 6],
                        vouchers=True,
                        adjust=offset,
                    )
                except (ValueError, RuntimeError) as exc:
                    if k == 0:
                        print(f"  [{log.tag} {phase}_float] Grid vouchers skipped: {exc}", flush=True)
                    break
                cur = score(trial)
                if cur > top + 0.005:
                    top = cur
                    peak = trial
                working = trial if cur >= top - 20.0 else peak
                if top > best_seen + 0.5 or k == 0:
                    key = tuple(tuple(p) for p in peak.values())
                    if key not in seen_keys:
                        seen_keys.add(key)
                        c_now = shared_claims(mobile_base, peak, incumbent)
                        res, chk = floating_repair(
                            mobile_base, peak, seed + 311 * k, seconds=3.0, claims=c_now
                        )
                        if res is not None:
                            res = _safe_optimize_tail(res)
                            if _rank(res) > _rank(incumbent):
                                incumbent = res
                                log.offer(incumbent, f"{phase}_float_sa{k}")
                                aligned = realized_trails(mobile_base, incumbent)
                                if aligned and score(aligned) >= top - 0.01:
                                    peak = working = aligned
                                    top = score(peak)
                    best_seen = max(best_seen, top)
        except Exception as exc:
            print(f"  [warn] {phase}_float_sa: {exc}", flush=True)

    # Step 3: Supply-aware terminal_exchange on `mobile_base` (proved +15 EXP in 15s on 64,235 @ D30!)
    rem_te = deadline - perf_counter()
    if rem_te >= 4.0 and incumbent.lines[: len(mobile_base.lines)] == mobile_base.lines:
        try:
            cand, _ = terminal_exchange(mobile_base, incumbent, deadline=deadline, log=log)
            cand = _safe_optimize_tail(cand)
            if _rank(cand) > _rank(incumbent):
                incumbent = cand
                log.offer(incumbent, f"{phase}_float_te")
        except Exception as exc:
            print(f"  [warn] {phase}_float_te: {exc}", flush=True)

    return log.best_sim.clone() if log.best_sim is not None else incumbent


def _run_roundtrip_pass(
    base: SimSession,
    champ: SimSession,
    log: LiveLogger,
    *,
    seed: int,
    budget_s: float,
    phase: str,
) -> SimSession:
    if budget_s <= 6.0 or champ.lines[: len(base.lines)] != base.lines:
        return champ
    t_rt = perf_counter()
    print(f"  [{log.tag} {phase}_rt] starting roundtrip mosaic+bank ({budget_s:.0f}s) from Day {base.s.day}", flush=True)
    incumbent = champ
    for kind, frac in (("mosaic", 0.55), ("bank", 0.45)):
        try:
            paths = realized_trails(base, incumbent)
            if not paths:
                break
            cand, _ = roundtrip_search(
                base,
                incumbent,
                paths,
                {"seed": seed + (1 if kind == "bank" else 0), "kind": kind},
                perf_counter() + budget_s * frac,
                log,
            )
            cand = _safe_optimize_tail(cand)
            log.offer(cand, f"{phase}_rt_{kind}")
            if log.best_sim is not None:
                incumbent = log.best_sim.clone()
        except Exception as exc:
            print(f"  [warn] {phase}_rt_{kind}: {exc}", flush=True)
    print(
        f"  [{log.tag} {phase}_rt] done ({perf_counter()-t_rt:.1f}s): exp={incumbent.pure_exp()} f={incumbent.s.food} otm={incumbent.total_otm}",
        flush=True,
    )
    return incumbent


def _run_terminal_exchange_pass(
    base: SimSession,
    champ: SimSession,
    log: LiveLogger,
    *,
    budget_s: float,
    phase: str,
) -> SimSession:
    if budget_s <= 4.0 or champ.lines[: len(base.lines)] != base.lines:
        return champ
    try:
        cand, _ = terminal_exchange(base, champ, deadline=perf_counter() + budget_s, log=log)
        cand = _safe_optimize_tail(cand)
        log.offer(cand, f"{phase}_te")
        if log.best_sim is not None:
            return log.best_sim.clone()
        return cand
    except Exception as exc:
        print(f"  [warn] {phase}_te: {exc}", flush=True)
        return champ


def _calendar_harvest(
    base: SimSession,
    paths,
    active: SimSession,
    seed: int,
    log: LiveLogger,
    deadline: float,
    trials: int = 10,
) -> SimSession:
    """Enhanced calendar beam wrapper running optimize_tail on EVERY replay."""
    rng = Random(seed)
    seen = set()
    best = active
    best_key = _rank(best)
    for i in range(trials):
        if perf_counter() + 5.0 > deadline:
            break
        stop = min(base.mm.s2_end + rng.randint(1, 6), base.mm.playable_days - 1)
        beam, details = day_beam(base, paths, stop, deadline - 3.0, rng, width=rng.randint(5, 9), tilt=i)
        log("calendar", i, dict(details))
        for val, z, cursor in beam:
            if perf_counter() + 1.0 > deadline:
                break
            h = tuple(z.lines)
            if h in seen:
                continue
            seen.add(h)
            p = calendar_remaining(z, paths, cursor)
            result, r = calendar_finish(z, p, "original" if i % 3 else "elastic", deadline, i)
            if not result:
                continue
            result = _safe_optimize_tail(result)
            key = _rank(result)
            if key > best_key:
                best = result
                best_key = key
                log.offer(best, "calendar")
    return best


def _run_sweep_artillery_cycle(
    mm: MapModel,
    champ: SimSession,
    log: LiveLogger,
    *,
    phase: str,
    seed: int,
    exchange_s: float,
    circuit_s: float,
    floating_s: float,
    roundtrip_s: float,
    terminal_s: float,
    hint_prefix_lines: list[str] | None = None,
    prefer_pure: bool = False,
) -> SimSession:
    mobile_pair, pure_pair = _find_sweep_bases(mm, champ, hint_prefix_lines=hint_prefix_lines)
    if pure_pair is None and mobile_pair is None:
        print(f"  [{log.tag} {phase}] no sweep base found!", flush=True)
        return champ

    # Primary base = pure_base when `--prefer-pure` (locks near-perfect 1196/1200 supply while VRP
    # annihilates post-supply OTM!), else mobile_base (D24-D34 joint supply-flow optimization).
    primary_pair = (pure_pair or mobile_pair) if prefer_pure else (mobile_pair or pure_pair)
    primary_base, primary_idx = primary_pair
    is_mobile = mobile_pair is not None and (pure_pair is None or mobile_pair[1] < pure_pair[1])
    print(
        f"  [{log.tag} {phase}] bases: mobile=D{mobile_pair[0].s.day if mobile_pair else None} "
        f"| pure=D{pure_pair[0].s.day if pure_pair else None} | primary=D{primary_base.s.day} (line {primary_idx}, "
        f"lv={primary_base.s.level}, food={primary_base.s.food}, camp={primary_base.camp_food_gained}, "
        f"wm={primary_base.wm_gained}, sup={primary_base.supply_saved}, mobile={is_mobile})",
        flush=True,
    )

    # 1. Cross-island 6-buff safe VRP (cold-start + warm-start) directly from primary_base!
    champ = _run_fourth_exchange_pass(primary_base, champ, log, seed=seed, budget_s=exchange_s, phase=phase)

    # 2. High-RPM unfrozen-portal + exact CP-SAT supply-flow balls directly from primary_base!
    champ = _run_fourth_circuit_pass(primary_base, champ, log, seed=seed, budget_s=circuit_s, phase=phase)

    # 3. Mobile-supply floating_supply repair + Grid(vouchers=True) SA + supply-aware terminal_exchange!
    if is_mobile and mobile_pair is not None:
        mbase, _ = mobile_pair
        champ = _run_floating_supply_pass(mbase, champ, log, seed=seed, budget_s=floating_s, phase=phase)
        # Re-locate pure_base in case supply timing changed!
        mobile_pair, pure_pair = _find_sweep_bases(mm, champ, hint_prefix_lines=hint_prefix_lines)

    # 4. Roundtrip (mosaic + bank) & terminal_exchange on pure_base (Mosaic/Bank require post-supply base)
    if pure_pair is not None:
        pbase, _ = pure_pair
        champ = _run_roundtrip_pass(pbase, champ, log, seed=seed, budget_s=roundtrip_s, phase=phase)
        champ = _run_terminal_exchange_pass(pbase, champ, log, budget_s=terminal_s, phase=phase)

    # 5. Final supply-aware terminal_exchange on mobile_base if still mobile!
    if mobile_pair is not None and (pure_pair is None or mobile_pair[1] < pure_pair[1]):
        mbase, _ = mobile_pair
        champ = _run_terminal_exchange_pass(mbase, champ, log, budget_s=min(25.0, terminal_s * 0.6), phase=f"{phase}_mob")

    champ = _safe_optimize_tail(champ)
    log.offer(champ, f"{phase}_tail")
    return log.best_sim.clone() if log.best_sim is not None else champ


def run_zerg_sweep(
    input_path: Path,
    out_dir: Path,
    *,
    tag: str,
    seed: int = 101,
    rounds: int = 2,
    finish_s: float = 14.0,
    finish_attempts: int = 12,
    exchange_s: float = 55.0,
    circuit_s: float = 240.0,
    floating_s: float = 50.0,
    roundtrip_s: float = 75.0,
    terminal_s: float = 45.0,
    calendar_s: float = 65.0,
    calendar_trials: int = 10,
    residue_s: float = 100.0,
    prefer_pure: bool = False,
    quiet: bool = True,
) -> dict[str, Any]:
    t_start = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    mm = MapModel(26, 0, starting_food=6800, playable_days=90)
    print(
        f"=== [{tag}] ZERG SWEEP INIT: input={input_path.name} rho={mm.marginal_ev_cutoff:.6f} "
        f"(45/136={45/136:.6f}) seed={seed} rounds={rounds} ===",
        flush=True,
    )

    raw_lines = input_path.read_text(encoding="utf-8-sig").splitlines()
    init_sim = replay_prefix(use_named_moves(SimSession(mm)), raw_lines, named_moves=True)
    log = LiveLogger(out_dir, tag, quiet=quiet)

    hint_prefix_lines: list[str] | None = None
    if not init_sim.eng.season_over(init_sim.s):
        hint_prefix_lines = list(init_sim.lines)
        champ = _complete_prefix_to_seed(
            init_sim,
            log,
            seed=seed,
            finish_s=finish_s,
            finish_attempts=finish_attempts,
        )
    else:
        champ = _safe_optimize_tail(init_sim)
        log.offer(champ, "init")
        if log.best_sim is not None:
            champ = log.best_sim.clone()

    # Stage 2, Round A: Heavy CP-SAT / floating_supply / VRP Artillery
    print(
        f"\n================ [{tag}] STAGE 2 ROUND A (cur={champ.pure_exp()}, f={champ.s.food}, otm={champ.total_otm}) ================",
        flush=True,
    )
    champ = _run_sweep_artillery_cycle(
        mm,
        champ,
        log,
        phase="ra",
        seed=seed,
        exchange_s=exchange_s,
        circuit_s=circuit_s,
        floating_s=floating_s,
        roundtrip_s=roundtrip_s,
        terminal_s=terminal_s,
        hint_prefix_lines=hint_prefix_lines,
        prefer_pure=prefer_pure,
    )

    # Stage 2, Round B: Calendar + Residue + Dynamic Re-lock + Second Sweep Cycle
    for r in range(1, rounds + 1):
        r_seed = seed + r * 37
        print(
            f"\n================ [{tag}] STAGE 2 ROUND B-{r}/{rounds} (cur={champ.pure_exp()}, f={champ.s.food}, otm={champ.total_otm}) ================",
            flush=True,
        )
        if calendar_s > 0 and calendar_trials > 0:
            try:
                lock_idx = _find_t2_lock(mm, champ.lines)
                c_base, c_paths = extract(mm, champ.lines, lock_idx)
                print(f"  [{tag} B{r}] calendar_harvest ({calendar_s:.0f}s) from Day {c_base.s.day}", flush=True)
                _calendar_harvest(
                    c_base, c_paths, champ, r_seed, log, perf_counter() + calendar_s, trials=calendar_trials
                )
                if log.best_sim is not None:
                    champ = log.best_sim.clone()
            except Exception as exc:
                print(f"  [warn] B{r}_calendar: {exc}", flush=True)

        if residue_s > 0:
            try:
                lock_idx = _find_t2_lock(mm, champ.lines)
                r_base, r_paths = extract(mm, champ.lines, lock_idx)
                print(f"  [{tag} B{r}] residue_optimize ({residue_s:.0f}s) from Day {r_base.s.day}", flush=True)
                residue_optimize(r_base, r_paths, champ, {"seed": r_seed + 7}, log, perf_counter() + residue_s)
                if log.best_sim is not None:
                    champ = log.best_sim.clone()
            except Exception as exc:
                print(f"  [warn] B{r}_residue: {exc}", flush=True)

        champ = _run_sweep_artillery_cycle(
            mm,
            champ,
            log,
            phase=f"rb{r}",
            seed=r_seed,
            exchange_s=exchange_s * 0.75,
            circuit_s=circuit_s,
            floating_s=floating_s * 0.8,
            roundtrip_s=roundtrip_s * 0.8,
            terminal_s=terminal_s,
            hint_prefix_lines=hint_prefix_lines,
            prefer_pure=prefer_pure,
        )

    champ = _safe_optimize_tail(champ)
    log.offer(champ, "final")
    best = log.best_sim or champ
    final_path = out_dir / f"S26_{best.pure_exp()}_{best.s.food}f_{tag}_FINAL.txt"
    final_path.write_text("\n".join(best.lines) + "\n", encoding="utf-8", newline="\n")

    # Dual Sealed Verification (zero Tk!)
    uv = verify_universal_route(final_path, season_id=26, purchase_exp=0, verify_trial_loadout=True, verbose=False)
    sv = verify_solver_route(
        final_path, season_id=26, purchase_exp=0, starting_food=6800, playable_days=90, verbose=False
    )
    assert uv["pure_exp"] == sv["pure_exp"] == best.pure_exp(), (
        f"Verify mismatch: uv={uv['pure_exp']} sv={sv['pure_exp']} live={best.pure_exp()}"
    )
    assert uv["food_left"] == sv["food_left"] == best.s.food, (
        f"Food mismatch: uv={uv['food_left']} sv={sv['food_left']} live={best.s.food}"
    )

    mob_b, pure_b = _find_sweep_bases(mm, best, hint_prefix_lines=hint_prefix_lines)
    lv190_day = _find_lv190_day(mm, best.lines)
    elapsed = round(perf_counter() - t_start, 1)
    print(
        f"\n=== [{tag}] DUAL-VERIFIED FINAL ({elapsed}s): exp={uv['pure_exp']} lv={uv['final_level']} "
        f"food={uv['food_left']} otm={uv['total_otm_food']} wm={uv['war_merit_bonus']} "
        f"camp={uv['camp_food']} sup={best.supply_saved} roll={uv['rollover_food']} "
        f"B=D{uv['bagua_day']} Lv190=D{lv190_day} occ={uv['occupied_count']} "
        f"mob=D{mob_b[0].s.day if mob_b else None} pure=D{pure_b[0].s.day if pure_b else None} ===",
        flush=True,
    )
    res = {
        "tag": tag,
        "input": str(input_path),
        "file": str(final_path),
        "exp": int(uv["pure_exp"]),
        "level": int(uv["final_level"]),
        "food": int(uv["food_left"]),
        "otm": int(uv["total_otm_food"]),
        "wm": int(uv["war_merit_bonus"]),
        "camp": int(uv["camp_food"]),
        "supply_saved": int(best.supply_saved),
        "rollover": int(uv["rollover_food"]),
        "bagua_day": uv["bagua_day"],
        "lv190_day": lv190_day,
        "occupied": int(uv["occupied_count"]),
        "mobile_base_day": mob_b[0].s.day if mob_b else None,
        "pure_base_day": pure_b[0].s.day if pure_b else None,
        "rho": round(float(mm.marginal_ev_cutoff), 6),
        "elapsed_s": elapsed,
    }
    (out_dir / f"result_{tag}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="S26 Lv1 Zerg Swarm Heavy CP-SAT / floating_supply / VRP Sweep Runner")
    p.add_argument("--input", "--route", dest="input_path", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--preset", choices=tuple(PRESETS), default="deep")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--finish-s", type=float, default=None)
    p.add_argument("--finish-attempts", type=int, default=None)
    p.add_argument("--exchange-s", type=float, default=None)
    p.add_argument("--circuit-s", type=float, default=None)
    p.add_argument("--floating-s", type=float, default=None)
    p.add_argument("--roundtrip-s", type=float, default=None)
    p.add_argument("--terminal-s", type=float, default=None)
    p.add_argument("--calendar-s", type=float, default=None)
    p.add_argument("--calendar-trials", type=int, default=None)
    p.add_argument("--residue-s", type=float, default=None)
    p.add_argument("--prefer-pure", action="store_true")
    p.add_argument("--verbose", action="store_true")
    ns = p.parse_args()

    cfg = dict(PRESETS[ns.preset])
    for key in (
        "rounds",
        "finish_s",
        "finish_attempts",
        "exchange_s",
        "circuit_s",
        "floating_s",
        "roundtrip_s",
        "terminal_s",
        "calendar_s",
        "calendar_trials",
        "residue_s",
    ):
        val = getattr(ns, key)
        if val is not None:
            cfg[key] = val

    run_zerg_sweep(
        ns.input_path,
        ns.out_dir,
        tag=ns.tag,
        seed=ns.seed,
        prefer_pure=ns.prefer_pure,
        quiet=not ns.verbose,
        **cfg,
    )


if __name__ == "__main__":
    main()
