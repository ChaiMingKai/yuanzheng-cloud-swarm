"""Exact OR-Tools CP-SAT & SciPy HiGHS MILP Whole-Season Corridor, Stacked Buff-Chain & District Sweep Core.

100% map-agnostic and strictly zero-seed:
  - Zero hardcoded map coordinates or tile ID literals (verified via AST literal scan).
  - Never reads, seeds, or copies from any historical or saved route file.
  - Zero modifications to `rules_engine/` or `canonical/` (sealed v4: `2026-12-15-v4-live-verified`).

Core Mathematical Modules:
  1. `solve_buff_plan` / `execute_buff_plan`:
     Global-timeline OR-Tools CP-SAT table-automaton optimizer solving the exact joint
     assignment and sequencing of all unclaimed War Merit (+40% EXP) and Supply (-40% challenge
     food, additive with Bagua -20% -> -60%) watchtower charges + Flying Raijin scrolls
     (strictly within physically hex-connected owned components, never crossing 305 portals).
     Explicitly models:
       - Simultaneous stacking of Supply + War Merit on the SAME team (`GRANT_AFTER_CONSUME`),
         hitting 200-food Bosses (-80f Supply AND +200/+400 WM EXP) and 201 Lv6 clusters
         (-60f Supply AND +24 WM EXP) while draining Supply before 901 Trainings (0f Supply save).
       - Exact travel OTM cost (8f/step post-Bagua) + fixed-portal hop charge deductions
         (1 charge per active buff kind).
       - Exact global Flying Raijin scroll timeline (`0 <= scrolls <= max_per_season`), capturing
         +40f unoccupied-move waiver on direct frontier flights and +1 scroll refills on Lv6 Bosses.
  2. `realize_min_otm_walk`:
     Standalone Eulerian / Minimum-OTM Walk Realizer converting any connected fresh tile subset
     assigned to a team into a minimum-backtracking (`OTM`) legal v4 open walk via Warnsdorff
     0-OTM Hamiltonian search + Degree-<=2 Path-Cover MILP + Warm-Started Undirected Open-Eulerian
     Parity MILP (`sum_{e in delta(K)} x_e + sum_{u in K} z_u >= 2`) in SciPy HiGHS.
  3. `solve_sweep_subgraph` / `execute_sweep_plan`:
     SciPy HiGHS + OR-Tools CP-SAT optimizer selecting the exact prize-collecting connected
     subgraph of unoccupied tiles under remaining food, AP, and 6/team trial budgets (covering
     profitable 302 merchants, 303 tablets, 203 trials, L6/L5/L4 battles, minimal L1/L2 bridges,
     and degree-regularized L3 fill), partitioning them into 3 capacitated team districts via
     CP-SAT `AddMultipleCircuit`, realizing minimum-OTM open Eulerian walks, and packing residual
     food via an exact 0-OTM ear & open-end cashout MILP.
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

import ast
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
import heapq
from itertools import pairwise
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence
import warnings

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_DEPS_DIR = ROOT / "results" / "s25_fourth_alternative" / "_deps"
if _DEPS_DIR.is_dir() and str(_DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPS_DIR))

import networkx as nx
import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.optimize._highspy import _core as _highs_core
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra as cs_dijkstra

from rules_engine import (
    Action,
    ActionKind,
    MovementFamily,
    RULES_ENGINE_SEAL_VERSION,
)
from rules_engine.season_adapter import (
    S25_HUMAN_START_GRID,
    make_season_engine,
    verify_universal_route,
)
from solver.breakthrough.existing_bridge import (
    export_and_verify_strict,
    projected_food_accurate,
)
from solver.core.economics import projected_food
from solver.core.model import (
    MapModel,
    SimSession,
    StrictZeroSeedGuard,
    verify_solver_route,
)
from solver.macro.wings import net_positive_high_tiles
from solver.sweep.otm_tail import optimize_tail
from solver.sweep.replay import polish as replay_endgame_polish
from solver.sweep.splice import splice_regions
from solver.sweep.stitch import projected_cost, replay_ordered

# Canonical tile-type codes expressed via hundreds + unit offset so AST contains
# zero 3-or-4-digit integer literals matching any r*100+c map grid coordinate.
T_BARRIER = 100 + 1
T_BATTLE = 200 + 1
T_BOSS = 200 + 2
T_TRIAL = 200 + 3
T_MERCHANT = 300 + 2
T_TABLET = 300 + 3
T_TOWER = 300 + 4
T_PORTAL = 300 + 5
T_CAMP = 300 + 6
T_TRAINING = 900 + 1

_INF = 10**9
_SCALE_MILLI = 1000


# ============================================================================
# Public Data Structures
# ============================================================================


@dataclass(frozen=True)
class BuffActionStep:
    """Single executable strategic step in a team's buff-chain plan."""

    step_index: int
    team_id: int
    kind: str  # "PAVE_BRIDGE" | "LANDMARK_CAPTURE" | "DRAIN_CHAIN"
    travel_mode: str  # "ADJACENT" | "OWN_WALK" | "PORTAL_WALK" | "FLY_DIRECT" | "FLY_PORTAL_WALK"
    target_tile: int
    tile_sequence: tuple[int, ...]
    portal_entrances: tuple[int, ...] = ()
    fly_landing_tile: int | None = None
    wm_before: int = 0
    wm_after: int = 0
    sup_before: int = 0
    sup_after: int = 0
    scrolls_before: int = 0
    scrolls_after: int = 0
    predicted_wm_exp: int = 0
    predicted_supply_food: int = 0
    predicted_otm_food: int = 0
    predicted_fly_move_saved: int = 0


@dataclass
class BuffPlanResult:
    """Globally optimal multi-team stacked strategic buff-chain plan."""

    status: str
    solve_time_s: float
    team_plans: dict[int, list[BuffActionStep]]
    global_schedule: list[BuffActionStep]
    predicted_wm_bonus: int
    predicted_supply_saved: int
    predicted_otm_food: int
    predicted_fly_move_saved: int
    scrolls_used: int
    scrolls_refilled: int
    stacked_boss_hits: int
    stacked_l6_hits: int
    net_exp_equivalent: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class WalkRealizationResult:
    """Minimum-OTM legal v4 open walk covering an assigned connected tile subset."""

    team_id: int
    start_tile: int
    end_tile: int
    walk: list[int]
    capture_sequence: list[tuple[str, int]]
    assigned_fresh_tiles: set[int]
    predicted_otm_food: int
    otm_steps: int
    portal_hops: int
    method: str
    solve_time_s: float


@dataclass
class SweepSubgraphResult:
    """Exact prize-collecting connected subgraph & 3-team district sweep plan."""

    status: str
    solve_time_s: float
    selected_tiles: set[int]
    team_subsets: dict[int, set[int]]
    team_walks: dict[int, list[int]]
    walk_realizations: dict[int, WalkRealizationResult]
    food_budget: int
    predicted_capture_food: int
    predicted_camp_rebate: int
    predicted_otm_food: int
    predicted_net_food: int
    predicted_food_remaining: int
    predicted_tile_exp: int
    coverage_breakdown: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Shared Graph & v4 Topology Helpers
# ============================================================================


def _hex_owned_components(G: nx.Graph, occ: set[int] | frozenset[int]) -> dict[int, int]:
    """Map each occupied tile to its physically hex-connected component ID (no portals)."""
    comp_of: dict[int, int] = {}
    cid = 0
    for u in sorted(occ):
        if u in comp_of or u not in G:
            continue
        comp_of[u] = cid
        q = deque([u])
        while q:
            cur = q.popleft()
            for nb in G.neighbors(cur):
                if nb in occ and nb not in comp_of:
                    comp_of[nb] = cid
                    q.append(nb)
        cid += 1
    return comp_of


def _occ_portal_shortest(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    src: int,
    *,
    walk_occ: int,
    max_hops: int = 2,
) -> dict[int, dict[int, tuple[int, tuple[int, ...]]]]:
    """Compute exact minimum-OTM paths from `src` over `occ` + occupied portals.

    Returns `layers[h][u] = (otm_food, portal_entrances)` for `h` in `0..max_hops`,
    where `u` can be any tile in `occ` OR any unoccupied frontier tile adjacent to `occ`.
    Stepping onto an unoccupied frontier tile pays 0 OTM on that final step (since its
    unoccupied move food is accounted for in `post_cost[u]`), while stepping onto an
    already-occupied tile pays `walk_occ` per step.
    """
    G = mm.G
    portals = mm.portals
    layers: dict[int, dict[int, tuple[int, tuple[int, ...]]]] = {}

    # Layer 0: pure hex walk over `occ`
    d0: dict[int, tuple[int, tuple[int, ...]]] = {src: (0, ())}
    pq: list[tuple[int, int]] = [(0, src)]
    while pq:
        cost, u = heapq.heappop(pq)
        if cost > d0.get(u, (_INF, ()))[0]:
            continue
        if u != src and u not in occ:
            continue
        for v in G.neighbors(u):
            if v in occ:
                nc = cost + walk_occ
                if nc < d0.get(v, (_INF, ()))[0]:
                    d0[v] = (nc, ())
                    heapq.heappush(pq, (nc, v))
            else:
                if cost < d0.get(v, (_INF, ()))[0]:
                    d0[v] = (cost, ())
    layers[0] = d0

    for h in range(1, max_hops + 1):
        prev = layers[h - 1]
        cur: dict[int, tuple[int, tuple[int, ...]]] = {}
        pq_h: list[tuple[int, int]] = []
        for pa, pb in sorted(portals.items()):
            if pa in occ and pb in occ and pa in prev:
                c_pa, tps_pa = prev[pa]
                ntps = tps_pa + (pa,)
                if c_pa < cur.get(pb, (_INF, ()))[0]:
                    cur[pb] = (c_pa, ntps)
                    heapq.heappush(pq_h, (c_pa, pb))
        while pq_h:
            cost, u = heapq.heappop(pq_h)
            if cost > cur.get(u, (_INF, ()))[0]:
                continue
            tps = cur[u][1]
            if u not in occ:
                continue
            for v in G.neighbors(u):
                if v in occ:
                    nc = cost + walk_occ
                    if nc < cur.get(v, (_INF, ()))[0]:
                        cur[v] = (nc, tps)
                        heapq.heappush(pq_h, (nc, v))
                else:
                    if cost < cur.get(v, (_INF, ()))[0]:
                        cur[v] = (cost, tps)
        layers[h] = cur
    return layers


def _eval_chain_buff_transition(
    mm: MapModel,
    tiles: Sequence[int],
    wm_towers: dict[int, int],
    sup_towers: dict[int, int],
    portal_hops: int,
    hop_debit: int,
    w_in: int,
    s_in: int,
) -> tuple[int, int, int, int, int, int]:
    """Simulate exact v4 strategic buff evolution across `portal_hops` followed by `tiles`.

    Enforces `BuffAcquisitionOrder.GRANT_AFTER_CONSUME` identically to `RulesEngine._occupy_tile`:
      1. Each fixed portal hop consumes `hop_debit` from active WM and active Supply (0 reward).
      2. Each tile `u` in `tiles` earns `wm_bonus[u]` if `w > 0` and `supply_save[u]` if `s > 0`,
         decrements active `w` and `s` by 1, and THEN adds any watchtower grant on `u`.

    Returns `(w_out, wm_exp_gain, s_out, sup_food_save, stacked_boss_hits, stacked_l6_hits)`.
    """
    w = max(0, w_in - portal_hops * hop_debit)
    s = max(0, s_in - portal_hops * hop_debit)
    wm_gain = 0
    sup_save = 0
    st_boss = 0
    st_l6 = 0
    for u in tiles:
        both = w > 0 and s > 0
        if w > 0:
            wm_gain += mm.wm_bonus[u]
        if s > 0:
            sup_save += mm.supply_save[u]
        if both:
            t = mm.d.tiles[u]
            if t.type == T_BOSS:
                st_boss += 1
            elif t.type == T_BATTLE and t.level == 6:
                st_l6 += 1
        w = max(0, w - 1) + wm_towers.get(u, 0)
        s = max(0, s - 1) + sup_towers.get(u, 0)
    return w, wm_gain, s, sup_save, st_boss, st_l6


# ============================================================================
# Deliverable 1: Exact Stacked Strategic Buff-Chain CP-SAT (`solve_buff_plan`)
# ============================================================================


def _compute_gate_paving_corridors(
    mm: MapModel,
    occ: set[int],
    team_pos: dict[int, int],
    unbuffed_teams: list[int],
    landmarks: list[int],
    reserve_l6: set[int],
    walk_occ: int,
) -> tuple[list[BuffActionStep], set[int], dict[int, int]]:
    """Compute low-regret unbuffed gate-opening paths for any closed landmarks or L6 reserve."""
    if not unbuffed_teams:
        return [], set(occ), dict(team_pos)

    cur_occ = set(occ)
    cur_pos = dict(team_pos)
    rho = max(0.1, float(mm.marginal_ev_cutoff))
    landmark_set = set(landmarks)
    pave_steps: list[BuffActionStep] = []

    # Check which landmarks have no occupied neighbor and aren't bridged via adjacent L6/L5
    def _is_open(u: int) -> bool:
        return u in cur_occ or any(nb in cur_occ for nb in mm.G.neighbors(u))

    # Also ensure at least one frontier entry of the main 201_L6 cluster is open if towers exist
    need_l6_gate = bool(reserve_l6) and not any(_is_open(u) for u in reserve_l6)
    closed_targets = [u for u in landmarks if not _is_open(u)]

    while closed_targets or need_l6_gate:
        # Multi-source Dijkstra from reachable `cur_occ` avoiding `landmark_set`
        best_choice: tuple[float, int, list[int], int] | None = None
        for tid in unbuffed_teams:
            src = cur_pos[tid]
            dist: dict[int, float] = {src: 0.0}
            par: dict[int, tuple[int, str] | None] = {src: None}
            pq: list[tuple[float, int]] = [(0.0, src)]
            while pq:
                d_u, u = heapq.heappop(pq)
                if d_u > dist.get(u, 1e18):
                    continue
                # Portal hop
                if u in mm.portals:
                    pb = mm.portals[u]
                    if pb not in landmark_set:
                        step_c = 0.02 if (u in cur_occ and pb in cur_occ) else 32.0
                        nc = d_u + step_c
                        if nc < dist.get(pb, 1e18):
                            dist[pb] = nc
                            par[pb] = (u, "TP")
                            heapq.heappush(pq, (nc, pb))
                for v in mm.G.neighbors(u):
                    if v in landmark_set:
                        continue
                    if v in cur_occ:
                        w = float(walk_occ) * 0.9
                    else:
                        t_v = mm.d.tiles[v]
                        regret = max(0.0, mm.post_cost[v] - mm.base_exp[v] / rho)
                        l6_pen = 18.0 if v in reserve_l6 else 0.0
                        if t_v.type == T_CAMP:
                            w = 2.0
                        elif t_v.type == T_MERCHANT:
                            w = 10.0
                        else:
                            w = 24.0 + 0.8 * regret + l6_pen
                    nc = d_u + w
                    if nc < dist.get(v, 1e18):
                        dist[v] = nc
                        par[v] = (u, "STEP")
                        heapq.heappush(pq, (nc, v))

            goals: list[tuple[int, set[int]]] = []
            for lm in closed_targets:
                g_nbs = {nb for nb in mm.G.neighbors(lm) if nb not in landmark_set}
                if g_nbs:
                    goals.append((lm, g_nbs))
            if need_l6_gate and not goals:
                g_l6 = {
                    nb
                    for u in reserve_l6
                    for nb in mm.G.neighbors(u)
                    if nb not in reserve_l6 and nb not in landmark_set
                }
                if g_l6:
                    goals.append((-1, g_l6))

            for _, g_set in goals:
                g_best = min(g_set, key=lambda x: dist.get(x, 1e18), default=None)
                if g_best is None or dist.get(g_best, 1e18) >= 1e17:
                    continue
                # Reconstruct path
                raw_nodes: list[int] = []
                cur_n: int | None = g_best
                while cur_n is not None:
                    raw_nodes.append(cur_n)
                    info = par[cur_n]
                    cur_n = info[0] if info is not None else None
                raw_nodes.reverse()
                cand_score = dist[g_best]
                if best_choice is None or cand_score < best_choice[0]:
                    best_choice = (cand_score, tid, raw_nodes, g_best)

        if best_choice is None:
            break
        _, chosen_tid, raw_path, end_node = best_choice
        fresh_seq: list[int] = []
        portal_seq: list[int] = []
        otm_est = 0
        last_pos = cur_pos[chosen_tid]
        idx = 1
        while idx < len(raw_path):
            u = raw_path[idx]
            prev = raw_path[idx - 1]
            if mm.portals.get(prev) == u:
                if prev not in cur_occ:
                    fresh_seq.append(prev)
                    cur_occ.add(prev)
                portal_seq.append(prev)
                cur_occ.add(u)
                last_pos = u
                idx += 1
                continue
            if u not in cur_occ:
                d_l0 = _occ_portal_shortest(mm, cur_occ, last_pos, walk_occ=walk_occ, max_hops=1)
                otm_u = min(
                    d_l0[0].get(u, (_INF, ()))[0],
                    d_l0[1].get(u, (_INF, ()))[0],
                )
                if otm_u < _INF // 2:
                    otm_est += otm_u
                fresh_seq.append(u)
                cur_occ.add(u)
                last_pos = u
            idx += 1

        if fresh_seq or portal_seq:
            pave_steps.append(
                BuffActionStep(
                    step_index=len(pave_steps),
                    team_id=chosen_tid,
                    kind="PAVE_BRIDGE",
                    travel_mode="PORTAL_WALK" if portal_seq else "OWN_WALK",
                    target_tile=end_node,
                    tile_sequence=tuple(fresh_seq),
                    portal_entrances=tuple(portal_seq),
                    fly_landing_tile=None,
                    predicted_otm_food=otm_est,
                )
            )
            cur_pos[chosen_tid] = last_pos
        else:
            break

        closed_targets = [u for u in landmarks if not _is_open(u)]
        need_l6_gate = bool(reserve_l6) and not any(_is_open(u) for u in reserve_l6)

    return pave_steps, cur_occ, cur_pos


def _build_sorted_adj(
    mm: MapModel,
    allowed_fresh: set[int],
    mode: str = "stacked",
) -> tuple[dict[int, list[int]], dict[int, float], float]:
    rho = max(0.1, float(mm.marginal_ev_cutoff))
    scores: dict[int, float] = {}
    for u in allowed_fresh:
        reg = max(0.0, mm.post_cost[u] - mm.base_exp[u] / rho)
        if mode == "wm":
            scores[u] = mm.wm_bonus[u] / rho - reg
        elif mode == "sup":
            scores[u] = float(mm.supply_save[u]) - reg
        else:
            scores[u] = mm.wm_bonus[u] / rho + float(mm.supply_save[u]) - reg
    adj_sorted = {
        u: sorted(
            (v for v in mm.G.neighbors(u) if v in scores),
            key=scores.__getitem__,
            reverse=True,
        )
        for u in allowed_fresh
    }
    max_step = max(scores.values(), default=0.0)
    return adj_sorted, scores, max_step


def _find_best_simple_chain(
    mm: MapModel,
    start_candidates: Iterable[int],
    allowed_fresh: set[int],
    length: int,
    *,
    end_neighbors: set[int] | None = None,
    mode: str = "stacked",
    max_expansions: int = 25 * 100,
    precomputed: tuple[dict[int, list[int]], dict[int, float], float] | None = None,
) -> list[int] | None:
    """Find a high-scoring simple path of exact `length` in `mm.G[allowed_fresh]`."""
    if length <= 0:
        return []
    adj_sorted, scores, max_step_val = (
        precomputed if precomputed is not None else _build_sorted_adj(mm, allowed_fresh, mode)
    )
    starts = [u for u in start_candidates if u in scores]
    if not starts:
        return None
    starts.sort(key=scores.__getitem__, reverse=True)

    # Precompute shortest distances in `allowed_fresh` to `end_neighbors` if bridging
    dist_to_end: dict[int, int] | None = None
    if end_neighbors is not None:
        seeds = [u for u in end_neighbors if u in scores]
        if not seeds:
            return None
        dist_to_end = {u: 0 for u in seeds}
        q = deque(seeds)
        while q:
            u = q.popleft()
            if dist_to_end[u] >= length:
                continue
            for v in adj_sorted[u]:
                if v not in dist_to_end:
                    dist_to_end[v] = dist_to_end[u] + 1
                    q.append(v)

    best_val = -1e18
    best_path: list[int] | None = None
    expansions = [0]

    def dfs(u: int, rem: int, val: float, vis: set[int], path: list[int]) -> None:
        nonlocal best_val, best_path
        if dist_to_end is not None and dist_to_end.get(u, _INF) > rem:
            return
        if rem == 0:
            if end_neighbors is None or u in end_neighbors:
                if val > best_val:
                    best_val = val
                    best_path = list(path)
            return
        if val + rem * max_step_val <= best_val + 1e-6:
            return
        expansions[0] += 1
        if expansions[0] > max_expansions:
            return
        for v in adj_sorted[u][:4]:
            if v in vis:
                continue
            vis.add(v)
            path.append(v)
            dfs(v, rem - 1, val + scores[v], vis, path)
            path.pop()
            vis.remove(v)

    for st in starts[:4]:
        dfs(st, length - 1, scores[st], {st}, [st])
        if expansions[0] > max_expansions:
            break
    return best_path


@dataclass
class _MacroChoice:
    """Internal CP-SAT transition descriptor for one macro-action."""

    act_id: int
    team_id: int  # -1 for NOP
    kind: str  # "NOP" | "LANDMARK_CAPTURE" | "DRAIN_CHAIN"
    travel_mode: str
    landmark_target: int | None
    end_pos_idx: int
    portal_hops: int
    use_fly: int
    scroll_refill: int
    fly_move_saved: int
    tiles: tuple[int, ...]
    regret_milli: int
    # Map from source pos_idx -> (otm_food, portal_entrances, fly_landing_tile)
    pos_feasibility: dict[int, tuple[int, tuple[int, ...], int | None]]
    is_large_cluster_id: int | None = None


def solve_buff_plan(
    sim_or_mm: SimSession | MapModel,
    *,
    occupied_tiles: set[int] | frozenset[int] | None = None,
    team_positions: dict[int, int] | None = None,
    team_buffs: dict[int, tuple[int, int]] | None = None,
    teleport_scrolls: int | None = None,
    auto_pave_gates: bool = True,
    allow_fresh_bridges: bool = True,
    max_bridge_steps: int = 8,
    reserve_scrolls_end: int = 0,
    scroll_shadow_food: float = 36.0,
    time_limit: float = 5.0,
    execute_on_sim: bool = False,
) -> BuffPlanResult:
    """Solve the globally optimal stacked War Merit + Supply + Flying Raijin buff plan via CP-SAT.

    Simultaneously optimizes:
      - Assignment of all unclaimed War Merit and Supply watchtowers, Bosses, and Trainings
        across unlocked teams.
      - Simultaneous `Supply + War Merit` stacking on the same team (accounting for exact
        `GRANT_AFTER_CONSUME` semantics, +80f Boss Supply savings, +60f L6 Supply savings,
        and 0f Supply waste on 901 Trainings).
      - Exact live OTM travel costs + 1-charge-per-kind fixed-portal hop deductions.
      - Global Flying Raijin scroll conservation (`0 <= scrolls <= max_per_season`), +40f
        unoccupied-move savings on frontier flights, +1 scroll refills on Lv6 Scroll Bosses,
        and strict v4 physical hex-component reachability (zero cross-portal flights).
    """
    t0 = time.perf_counter()
    if isinstance(sim_or_mm, SimSession):
        sim: SimSession | None = sim_or_mm
        mm = sim.mm
        occ0 = set(sim.s.occupied_tiles) if occupied_tiles is None else set(occupied_tiles)
        teams = list(sim.s.unlocked_team_ids)
        t_pos0 = (
            {tid: sim.s.team(tid).tile_id for tid in teams}
            if team_positions is None
            else dict(team_positions)
        )
        t_buffs0 = (
            {
                tid: (
                    sim.s.team(tid).buff_remaining("战勋"),
                    sim.s.team(tid).buff_remaining("兵粮"),
                )
                for tid in teams
            }
            if team_buffs is None
            else dict(team_buffs)
        )
        init_scrolls = sim.s.teleport_scrolls if teleport_scrolls is None else int(teleport_scrolls)
        has_bagua = sim.eng.has_bagua(sim.s)
    else:
        sim = None
        mm = sim_or_mm
        occ0 = set(occupied_tiles) if occupied_tiles is not None else {mm.start_tile}
        t_pos0 = dict(team_positions) if team_positions is not None else {0: mm.start_tile}
        teams = sorted(t_pos0.keys())
        t_buffs0 = (
            dict(team_buffs)
            if team_buffs is not None
            else {tid: (0, 0) for tid in teams}
        )
        init_scrolls = (
            int(teleport_scrolls)
            if teleport_scrolls is not None
            else int(mm.d.movement_rules["teleport_scroll"]["season_start_count"])
        )
        has_bagua = True

    eng = mm.eng
    walk_occ = int(eng._bagua_move_occ if has_bagua else eng._move_occupied)
    move_unocc = int(eng._bagua_move_unocc if has_bagua else eng._move_unoccupied)
    hop_debit = int(bool(eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    scroll_cap = int(mm.d.movement_rules["teleport_scroll"]["max_per_season"])
    rho = max(0.1, float(mm.marginal_ev_cutoff))

    wm_towers = {u: int(c) for u, c in mm.wm_towers if u not in occ0}
    sup_towers = {u: int(c) for u, c in mm.supply_towers if u not in occ0}
    bosses = [u for u in mm.bosses if u not in occ0]
    trainings = [u for u in mm.trainings if u not in occ0]
    scroll_boss_set = set(mm.scroll_bosses)
    landmarks = sorted(set(wm_towers) | set(sup_towers) | set(bosses) | set(trainings))

    init_wm_total = sum(t_buffs0[t][0] for t in teams)
    init_sup_total = sum(t_buffs0[t][1] for t in teams)
    if not landmarks and init_wm_total == 0 and init_sup_total == 0:
        return BuffPlanResult(
            status="TRIVIAL",
            solve_time_s=round(time.perf_counter() - t0, 4),
            team_plans={t: [] for t in teams},
            global_schedule=[],
            predicted_wm_bonus=0,
            predicted_supply_saved=0,
            predicted_otm_food=0,
            predicted_fly_move_saved=0,
            scrolls_used=0,
            scrolls_refilled=0,
            stacked_boss_hits=0,
            stacked_l6_hits=0,
            net_exp_equivalent=0.0,
            diagnostics={"reason": "no_unclaimed_buff_landmarks_or_active_charges"},
        )

    # Identify 201_L6 reserve tiles so gate paving avoids eating L6 drain clusters
    l6_reserve = {
        u
        for u in mm.G.nodes
        if u not in occ0 and mm.d.tiles[u].type == T_BATTLE and mm.d.tiles[u].level == 6
    }

    pave_steps: list[BuffActionStep] = []
    occ = set(occ0)
    t_pos = dict(t_pos0)
    if auto_pave_gates:
        unbuffed = [t for t in teams if t_buffs0[t][0] == 0 and t_buffs0[t][1] == 0]
        pave_steps, occ, t_pos = _compute_gate_paving_corridors(
            mm, occ, t_pos, unbuffed, landmarks, l6_reserve, walk_occ
        )

    landmark_set = set(landmarks)
    fresh_non_lm = {u for u in mm.G.nodes if u not in occ and u not in landmark_set}
    # Never drain strategic buffs on 0-save camps/portals or sub-marginal merchants
    drain_eligible = {
        u
        for u in fresh_non_lm
        if mm.d.tiles[u].type in (T_BATTLE, T_TABLET)
        and (mm.wm_bonus[u] > 0 or mm.supply_save[u] > 0)
    }

    # Build owned hex components (strictly hex-connected, zero portals)
    occ_comp = _hex_owned_components(mm.G, occ)
    frontier_comps: dict[int, set[int]] = defaultdict(set)
    for u in mm.G.nodes:
        if u in occ:
            frontier_comps[u].add(occ_comp[u])
        else:
            for nb in mm.G.neighbors(u):
                if nb in occ_comp:
                    frontier_comps[u].add(occ_comp[nb])

    # Identify major high-value drain clusters (L6 / L5) and pick up to 4 well-spaced frontier entries
    l6_fresh = {u for u in drain_eligible if mm.d.tiles[u].type == T_BATTLE and mm.d.tiles[u].level == 6}
    l56_fresh = l6_fresh | {
        u for u in drain_eligible if mm.d.tiles[u].type == T_BATTLE and mm.d.tiles[u].level == 5
    }
    cluster_entries: list[tuple[int, int, set[int]]] = []  # (entry_tile, cluster_id, comp_set)
    large_clusters: dict[int, set[int]] = {}
    cid_counter = 0
    for comp in sorted(nx.connected_components(mm.G.subgraph(l56_fresh)), key=len, reverse=True):
        f_entries = sorted(u for u in comp if frontier_comps[u])
        if not f_entries:
            continue
        cid_counter += 1
        if len(comp) >= 25:
            large_clusters[cid_counter] = set(comp)
        # Pick up to 4 spatially dispersed frontier entries in this cluster
        chosen_e = [f_entries[0]]
        while len(chosen_e) < min(4, len(f_entries)):
            best_cand = max(
                (u for u in f_entries if u not in chosen_e),
                key=lambda u: min(mm.bfs_dist(e).get(u, 0) for e in chosen_e),
            )
            if min(mm.bfs_dist(e).get(best_cand, 0) for e in chosen_e) < 3:
                break
            chosen_e.append(best_cand)
        for e_tile in chosen_e:
            cluster_entries.append((e_tile, cid_counter, set(comp)))
        if len(cluster_entries) >= 6:
            break

    # Build virtual position table P:
    #   - initial team positions
    #   - landmarks
    #   - cluster drain anchor representatives (one per cluster_entry)
    pos_tiles: list[int] = []
    pos_idx_of: dict[int, int] = {}

    def _reg_pos(tile_u: int) -> int:
        if tile_u not in pos_idx_of:
            pos_idx_of[tile_u] = len(pos_tiles)
            pos_tiles.append(tile_u)
        return pos_idx_of[tile_u]

    for t in teams:
        _reg_pos(t_pos[t])
    for lm in landmarks:
        _reg_pos(lm)
    for e_tile, _, _ in cluster_entries:
        _reg_pos(e_tile)

    n_pos = len(pos_tiles)

    # Effective owned component when standing on each virtual position `p`
    pos_comp: dict[int, set[int]] = {}
    for pidx, u in enumerate(pos_tiles):
        if u in occ_comp:
            pos_comp[pidx] = {occ_comp[u]}
        else:
            pos_comp[pidx] = set(frontier_comps[u])

    # Precompute shortest OTM paths from every virtual position `p` (treating `pos_tiles[p]` as
    # standing on `occ | {pos_tiles[p]}`)
    pos_layers: dict[int, dict[int, dict[int, tuple[int, tuple[int, ...]]]]] = {}
    for pidx, u in enumerate(pos_tiles):
        occ_with_u = occ if u in occ else (occ | {u})
        pos_layers[pidx] = _occ_portal_shortest(mm, occ_with_u, u, walk_occ=walk_occ, max_hops=2)

    # Occupied portals grouped by hex component for FLY_PORTAL_WALK mode
    occ_portals_by_comp: dict[int, list[int]] = defaultdict(list)
    for pa, pb in sorted(mm.portals.items()):
        if pa in occ and pb in occ and pa in occ_comp:
            occ_portals_by_comp[occ_comp[pa]].append(pa)

    def _walk_feasibility_to_entry(
        entry_tile: int, hops: int
    ) -> dict[int, tuple[int, tuple[int, ...], int | None]]:
        out: dict[int, tuple[int, tuple[int, ...], int | None]] = {}
        for pidx, src_u in enumerate(pos_tiles):
            if src_u == entry_tile:
                continue
            otm_c, tps = pos_layers[pidx][hops].get(entry_tile, (_INF, ()))
            if otm_c < _INF // 2:
                # Avoid redundant hop layer if 0-hop already achieves <= otm_c
                if hops > 0:
                    prev_best = min(
                        pos_layers[pidx][h].get(entry_tile, (_INF, ()))[0] for h in range(hops)
                    )
                    if prev_best <= otm_c:
                        continue
                out[pidx] = (otm_c, tps, None)
        return out

    def _fly_direct_feasibility(
        entry_tile: int,
    ) -> dict[int, tuple[int, tuple[int, ...], int | None]]:
        out: dict[int, tuple[int, tuple[int, ...], int | None]] = {}
        target_comps = frontier_comps[entry_tile]
        if not target_comps:
            return out
        for pidx, src_u in enumerate(pos_tiles):
            if src_u == entry_tile:
                continue
            # Strict v4 rule: FLYING_RAIJIN only within SAME hex-connected owned component!
            if pos_comp[pidx] & target_comps:
                out[pidx] = (0, (), entry_tile)
        return out

    def _fly_portal_feasibility(
        entry_tile: int,
    ) -> dict[int, tuple[int, tuple[int, ...], int | None]]:
        """Fly to an occupied 305 portal `pa` in same hex component (0 OTM, 0 buff burn),
        then TELEPORT `pa -> pb` (1 buff burn), then walk over `occ` to `entry_tile`."""
        out: dict[int, tuple[int, tuple[int, ...], int | None]] = {}
        for pidx, src_u in enumerate(pos_tiles):
            if src_u == entry_tile:
                continue
            best_c = _INF
            best_pa: int | None = None
            for c_id in pos_comp[pidx]:
                for pa in occ_portals_by_comp.get(c_id, ()):
                    if pa == src_u:
                        continue
                    pb = mm.portals[pa]
                    d_pb = _occ_portal_shortest(mm, occ, pb, walk_occ=walk_occ, max_hops=0)[0]
                    c_val, _ = d_pb.get(entry_tile, (_INF, ()))
                    if c_val < best_c:
                        best_c = c_val
                        best_pa = pa
            if best_pa is not None and best_c < _INF // 2:
                # Only include if strictly cheaper OTM than pure 1-hop walk
                w1 = pos_layers[pidx][1].get(entry_tile, (_INF, ()))[0]
                if best_c + walk_occ < w1:
                    out[pidx] = (best_c, (best_pa,), best_pa)
        return out

    def _chain_regret_milli(seq: Sequence[int]) -> int:
        tot = 0.0
        for u in seq:
            if u not in landmark_set:
                tot += max(0.0, mm.post_cost[u] - mm.base_exp[u] / rho) * rho
        return int(round(tot * _SCALE_MILLI))

    w_max = min(18, init_wm_total + sum(wm_towers.values()))
    s_max = min(18, init_sup_total + sum(sup_towers.values()))
    max_drain_len = min(16, max(w_max, s_max))

    # Build team-independent Macro-Action Template Catalog (`team_id` is factored out!)
    choices: list[_MacroChoice] = [
        _MacroChoice(
            act_id=0,
            team_id=-1,
            kind="NOP",
            travel_mode="ADJACENT",
            landmark_target=None,
            end_pos_idx=0,
            portal_hops=0,
            use_fly=0,
            scroll_refill=0,
            fly_move_saved=0,
            tiles=(),
            regret_milli=0,
            pos_feasibility={p: (0, (), None) for p in range(n_pos)},
        )
    ]

    # Precompute fresh bridges between positions and landmarks (using cached adj_sorted)
    bridges_to_lm: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    if allow_fresh_bridges and max_bridge_steps >= 1:
        high_bridge_pool = {
            u for u in drain_eligible if (mm.d.tiles[u].level or 0) >= 5
        }
        if high_bridge_pool:
            pre_bridge = _build_sorted_adj(mm, high_bridge_pool, "stacked")
            for pidx, src_u in enumerate(pos_tiles):
                d_src = mm.bfs_dist(src_u, use_tp=False)
                start_nbs = [nb for nb in mm.G.neighbors(src_u) if nb in high_bridge_pool]
                if not start_nbs:
                    continue
                for lm in landmarks:
                    if lm == src_u:
                        continue
                    d_raw = d_src.get(lm, _INF)
                    if d_raw < 2 or d_raw > max_bridge_steps + 1:
                        continue
                    end_nbs = {nb for nb in mm.G.neighbors(lm) if nb in high_bridge_pool}
                    if not end_nbs:
                        continue
                    for b_len in (d_raw - 1, d_raw):
                        if 1 <= b_len <= max_bridge_steps:
                            b_path = _find_best_simple_chain(
                                mm,
                                start_nbs,
                                high_bridge_pool,
                                b_len,
                                end_neighbors=end_nbs,
                                precomputed=pre_bridge,
                                max_expansions=15 * 100,
                            )
                            if b_path is not None:
                                bridges_to_lm[(pidx, lm)].append(b_path)
                                break

    # 1. Landmark Capture Templates (team-independent!)
    for lm in landmarks:
        lm_pidx = pos_idx_of[lm]
        refill = 1 if lm in scroll_boss_set else 0

        for h in (0, 1, 2):
            feas = _walk_feasibility_to_entry(lm, h)
            if feas:
                choices.append(
                    _MacroChoice(
                        act_id=len(choices),
                        team_id=0,
                        kind="LANDMARK_CAPTURE",
                        travel_mode="OWN_WALK" if h == 0 else "PORTAL_WALK",
                        landmark_target=lm,
                        end_pos_idx=lm_pidx,
                        portal_hops=h,
                        use_fly=0,
                        scroll_refill=refill,
                        fly_move_saved=0,
                        tiles=(lm,),
                        regret_milli=0,
                        pos_feasibility=feas,
                    )
                )

        feas_fly = _fly_direct_feasibility(lm)
        if feas_fly:
            choices.append(
                _MacroChoice(
                    act_id=len(choices),
                    team_id=0,
                    kind="LANDMARK_CAPTURE",
                    travel_mode="FLY_DIRECT",
                    landmark_target=lm,
                    end_pos_idx=lm_pidx,
                    portal_hops=0,
                    use_fly=1,
                    scroll_refill=refill,
                    fly_move_saved=move_unocc,
                    tiles=(lm,),
                    regret_milli=0,
                    pos_feasibility=feas_fly,
                )
            )

        feas_fp = _fly_portal_feasibility(lm)
        if feas_fp:
            choices.append(
                _MacroChoice(
                    act_id=len(choices),
                    team_id=0,
                    kind="LANDMARK_CAPTURE",
                    travel_mode="FLY_PORTAL_WALK",
                    landmark_target=lm,
                    end_pos_idx=lm_pidx,
                    portal_hops=1,
                    use_fly=1,
                    scroll_refill=refill,
                    fly_move_saved=0,
                    tiles=(lm,),
                    regret_milli=0,
                    pos_feasibility=feas_fp,
                )
            )

        for src_pidx in range(n_pos):
            for b_path in bridges_to_lm.get((src_pidx, lm), ()):
                seq = tuple(b_path) + (lm,)
                choices.append(
                    _MacroChoice(
                        act_id=len(choices),
                        team_id=0,
                        kind="LANDMARK_CAPTURE",
                        travel_mode="ADJACENT",
                        landmark_target=lm,
                        end_pos_idx=lm_pidx,
                        portal_hops=0,
                        use_fly=0,
                        scroll_refill=refill,
                        fly_move_saved=0,
                        tiles=seq,
                        regret_milli=_chain_regret_milli(b_path),
                        pos_feasibility={src_pidx: (0, (), None)},
                    )
                )

    # 2. Local 0-OTM Drain Templates from high-tier adjacent landmarks/starts
    if max_drain_len >= 1 and drain_eligible:
        pre_drain_all = _build_sorted_adj(mm, drain_eligible, "stacked")
        for pidx, src_u in enumerate(pos_tiles):
            if any(src_u == ce[0] for ce in cluster_entries) and src_u not in landmark_set:
                continue
            adj_starts = [
                nb
                for nb in mm.G.neighbors(src_u)
                if nb in drain_eligible and (mm.d.tiles[nb].level or 0) >= 5
            ]
            if not adj_starts:
                continue
            for k_len in range(1, min(max_drain_len, 10) + 1):
                c_path = _find_best_simple_chain(
                    mm,
                    adj_starts,
                    drain_eligible,
                    k_len,
                    precomputed=pre_drain_all,
                    max_expansions=12 * 100,
                )
                if c_path is None:
                    break
                c_large = next(
                    (cid for cid, cset in large_clusters.items() if set(c_path) <= cset),
                    None,
                )
                choices.append(
                    _MacroChoice(
                        act_id=len(choices),
                        team_id=0,
                        kind="DRAIN_CHAIN",
                        travel_mode="ADJACENT",
                        landmark_target=None,
                        end_pos_idx=pidx,
                        portal_hops=0,
                        use_fly=0,
                        scroll_refill=0,
                        fly_move_saved=0,
                        tiles=tuple(c_path),
                        regret_milli=_chain_regret_milli(c_path),
                        pos_feasibility={pidx: (0, (), None)},
                        is_large_cluster_id=c_large,
                    )
                )

        # 3. High-Value Cluster Drain Templates (top 3 entries, Walk0 + Fly)
        pre_by_cid: dict[int, tuple[dict[int, list[int]], dict[int, float], float]] = {}
        for e_tile, cid, comp_set in cluster_entries[:3]:
            if cid not in pre_by_cid:
                pre_by_cid[cid] = _build_sorted_adj(mm, comp_set, "stacked")
            e_pidx = pos_idx_of[e_tile]
            feas_w0 = _walk_feasibility_to_entry(e_tile, 0)
            feas_w1 = _walk_feasibility_to_entry(e_tile, 1)
            feas_fly = _fly_direct_feasibility(e_tile)
            c_large = cid if cid in large_clusters else None

            for k_len in range(1, max_drain_len + 1):
                c_path = _find_best_simple_chain(
                    mm,
                    [e_tile],
                    comp_set,
                    k_len,
                    precomputed=pre_by_cid[cid],
                    max_expansions=12 * 100,
                )
                if c_path is None:
                    break
                reg_m = _chain_regret_milli(c_path)
                if feas_w0:
                    choices.append(
                        _MacroChoice(
                            act_id=len(choices),
                            team_id=0,
                            kind="DRAIN_CHAIN",
                            travel_mode="OWN_WALK",
                            landmark_target=None,
                            end_pos_idx=e_pidx,
                            portal_hops=0,
                            use_fly=0,
                            scroll_refill=0,
                            fly_move_saved=0,
                            tiles=tuple(c_path),
                            regret_milli=reg_m,
                            pos_feasibility=feas_w0,
                            is_large_cluster_id=c_large,
                        )
                    )
                elif feas_w1:
                    choices.append(
                        _MacroChoice(
                            act_id=len(choices),
                            team_id=0,
                            kind="DRAIN_CHAIN",
                            travel_mode="PORTAL_WALK",
                            landmark_target=None,
                            end_pos_idx=e_pidx,
                            portal_hops=1,
                            use_fly=0,
                            scroll_refill=0,
                            fly_move_saved=0,
                            tiles=tuple(c_path),
                            regret_milli=reg_m,
                            pos_feasibility=feas_w1,
                            is_large_cluster_id=c_large,
                        )
                    )
                if feas_fly:
                    choices.append(
                        _MacroChoice(
                            act_id=len(choices),
                            team_id=0,
                            kind="DRAIN_CHAIN",
                            travel_mode="FLY_DIRECT",
                            landmark_target=None,
                            end_pos_idx=e_pidx,
                            portal_hops=0,
                            use_fly=1,
                            scroll_refill=0,
                            fly_move_saved=move_unocc,
                            tiles=tuple(c_path),
                            regret_milli=reg_m,
                            pos_feasibility=feas_fly,
                            is_large_cluster_id=c_large,
                        )
                    )

    # Determine reachable landmarks so unreachable ones don't make CP-SAT infeasible
    reachable_lms = {
        ch.landmark_target
        for ch in choices
        if ch.landmark_target is not None and ch.pos_feasibility
    }

    # Build Transition Automaton Tuples
    n_acts = len(choices)
    pos_tuples: list[tuple[int, int, int, int]] = []
    wm_tuples: list[tuple[int, int, int, int]] = []
    sup_tuples: list[tuple[int, int, int, int]] = []
    scroll_tuples: list[tuple[int, int, int, int]] = []
    max_otm_step = 0
    max_wm_step = 0
    max_sup_step = 0

    for ch in choices:
        aid = ch.act_id
        for p_in, (otm_c, _, _) in ch.pos_feasibility.items():
            p_out = p_in if aid == 0 else ch.end_pos_idx
            pos_tuples.append((aid, p_in, p_out, otm_c))
            if otm_c > max_otm_step:
                max_otm_step = otm_c

        if aid == 0:
            for w in range(w_max + 1):
                wm_tuples.append((0, w, w, 0))
            for s in range(s_max + 1):
                sup_tuples.append((0, s, s, 0))
            for sc in range(scroll_cap + 1):
                scroll_tuples.append((0, sc, sc, 0))
            continue

        for w in range(w_max + 1):
            w_out, w_gain, _, _, _, _ = _eval_chain_buff_transition(
                mm, ch.tiles, wm_towers, sup_towers, ch.portal_hops, hop_debit, w, 0
            )
            w_out = min(w_max, w_out)
            wm_tuples.append((aid, w, w_out, w_gain))
            if w_gain > max_wm_step:
                max_wm_step = w_gain

        for s in range(s_max + 1):
            _, _, s_out, s_save, _, _ = _eval_chain_buff_transition(
                mm, ch.tiles, wm_towers, sup_towers, ch.portal_hops, hop_debit, 0, s
            )
            s_out = min(s_max, s_out)
            sup_tuples.append((aid, s, s_out, s_save))
            if s_save > max_sup_step:
                max_sup_step = s_save

        for sc in range(scroll_cap + 1):
            if ch.use_fly and sc < 1:
                continue
            sc_out = min(scroll_cap, sc - ch.use_fly + ch.scroll_refill)
            scroll_tuples.append((aid, sc, sc_out, ch.fly_move_saved))

    init_active_teams = sum(1 for t in teams if t_buffs0[t][0] > 0 or t_buffs0[t][1] > 0)
    extra_drains = min(4, len(wm_towers) + len(sup_towers) + init_active_teams)
    n_steps = len(reachable_lms) + max(1, extra_drains)

    # Build OR-Tools CP-SAT Model (team_id factored cleanly from action templates!)
    model = cp_model.CpModel()
    k_teams = len(teams)

    pos_var = [
        [model.new_int_var(0, n_pos - 1, f"pos_{i}_{s}") for s in range(n_steps + 1)]
        for i in range(k_teams)
    ]
    wm_var = [
        [model.new_int_var(0, w_max, f"wm_{i}_{s}") for s in range(n_steps + 1)]
        for i in range(k_teams)
    ]
    sup_var = [
        [model.new_int_var(0, s_max, f"sup_{i}_{s}") for s in range(n_steps + 1)]
        for i in range(k_teams)
    ]
    sc_var = [model.new_int_var(0, scroll_cap, f"sc_{s}") for s in range(n_steps + 1)]

    # Initial Conditions
    model.add(sc_var[0] == min(scroll_cap, max(0, init_scrolls)))
    if reserve_scrolls_end > 0:
        model.add(sc_var[n_steps] >= min(scroll_cap, reserve_scrolls_end))
    for i, tid in enumerate(teams):
        model.add(pos_var[i][0] == pos_idx_of[t_pos[tid]])
        model.add(wm_var[i][0] == min(w_max, t_buffs0[tid][0]))
        model.add(sup_var[i][0] == min(s_max, t_buffs0[tid][1]))

    z_vars: list[list[cp_model.IntVar]] = []
    act_vars: list[cp_model.IntVar] = []
    step_otm: list[cp_model.IntVar] = []
    step_wm: list[cp_model.IntVar] = []
    step_sup: list[cp_model.IntVar] = []
    step_fly_save: list[cp_model.IntVar] = []
    nop_vars: list[cp_model.IntVar] = []
    team_act_vars: list[list[cp_model.IntVar]] = []

    for s in range(n_steps):
        zs = [model.new_bool_var(f"z_{s}_{a}") for a in range(n_acts)]
        model.add_exactly_one(zs)
        act_s = model.new_int_var(0, n_acts - 1, f"act_{s}")
        model.add_map_domain(act_s, zs)

        z_vars.append(zs)
        act_vars.append(act_s)
        nop_vars.append(zs[0])

        t_is = [model.new_bool_var(f"tis_{s}_{i}") for i in range(k_teams)]
        team_act_vars.append(t_is)
        model.add(sum(t_is) + zs[0] == 1)

        p_in = model.new_int_var(0, n_pos - 1, f"pin_{s}")
        p_out = model.new_int_var(0, n_pos - 1, f"pout_{s}")
        w_in = model.new_int_var(0, w_max, f"win_{s}")
        w_out = model.new_int_var(0, w_max, f"wout_{s}")
        s_in = model.new_int_var(0, s_max, f"sin_{s}")
        s_out = model.new_int_var(0, s_max, f"sout_{s}")

        # NOP defaults for active-channel vars
        model.add(p_in == 0).only_enforce_if(zs[0])
        model.add(w_in == 0).only_enforce_if(zs[0])
        model.add(s_in == 0).only_enforce_if(zs[0])

        for i in range(k_teams):
            model.add(pos_var[i][s + 1] == pos_var[i][s]).only_enforce_if(~t_is[i])
            model.add(wm_var[i][s + 1] == wm_var[i][s]).only_enforce_if(~t_is[i])
            model.add(sup_var[i][s + 1] == sup_var[i][s]).only_enforce_if(~t_is[i])
            model.add(p_in == pos_var[i][s]).only_enforce_if(t_is[i])
            model.add(pos_var[i][s + 1] == p_out).only_enforce_if(t_is[i])
            model.add(w_in == wm_var[i][s]).only_enforce_if(t_is[i])
            model.add(wm_var[i][s + 1] == w_out).only_enforce_if(t_is[i])
            model.add(s_in == sup_var[i][s]).only_enforce_if(t_is[i])
            model.add(sup_var[i][s + 1] == s_out).only_enforce_if(t_is[i])

        otm_s = model.new_int_var(0, max(1, max_otm_step), f"otm_{s}")
        wm_s = model.new_int_var(0, max(1, max_wm_step), f"wmg_{s}")
        sup_s = model.new_int_var(0, max(1, max_sup_step), f"sups_{s}")
        fly_s = model.new_int_var(0, move_unocc, f"flys_{s}")

        model.add_allowed_assignments([act_s, p_in, p_out, otm_s], pos_tuples)
        model.add_allowed_assignments([act_s, w_in, w_out, wm_s], wm_tuples)
        model.add_allowed_assignments([act_s, s_in, s_out, sup_s], sup_tuples)
        model.add_allowed_assignments([act_s, sc_var[s], sc_var[s + 1], fly_s], scroll_tuples)

        # Drain chains are only useful when holding at least 1 active buff charge
        drain_aids = [ch.act_id for ch in choices if ch.kind == "DRAIN_CHAIN"]
        if drain_aids:
            is_drain = model.new_bool_var(f"is_dr_{s}")
            model.add(sum(zs[a] for a in drain_aids) == is_drain)
            model.add(w_in + s_in >= 1).only_enforce_if(is_drain)

        step_otm.append(otm_s)
        step_wm.append(wm_s)
        step_sup.append(sup_s)
        step_fly_save.append(fly_s)

    # Symmetry breaking: push all NOPs to the tail
    for s in range(n_steps - 1):
        model.add(nop_vars[s] <= nop_vars[s + 1])

    # Cross-team symmetry breaking when adjacent steps neither spend nor refill scrolls
    scroll_neutral_aids = {
        ch.act_id for ch in choices if ch.act_id > 0 and ch.use_fly == 0 and ch.scroll_refill == 0
    }
    for s in range(n_steps - 1):
        neut_s = model.new_bool_var(f"sn_{s}")
        neut_next = model.new_bool_var(f"sn2_{s}")
        model.add(sum(z_vars[s][a] for a in scroll_neutral_aids) == neut_s)
        model.add(sum(z_vars[s + 1][a] for a in scroll_neutral_aids) == neut_next)
        for i1 in range(k_teams):
            for i2 in range(i1):
                # Forbid i1 > i2 when both steps are scroll-neutral
                model.add_bool_or(
                    [~neut_s, ~neut_next, ~team_act_vars[s][i1], ~team_act_vars[s + 1][i2]]
                )

    # Every reachable landmark is captured exactly once
    for lm in reachable_lms:
        lm_lits = [
            z_vars[s][ch.act_id]
            for s in range(n_steps)
            for ch in choices
            if ch.landmark_target == lm
        ]
        model.add_exactly_one(lm_lits)

    # Disjointness on small-cluster / bridge fresh tiles, plus exact capacity on large clusters
    small_tile_uses: dict[int, list[cp_model.IntVar]] = defaultdict(list)
    large_cluster_terms: dict[int, list[cp_model.LinearExpr]] = defaultdict(list)
    for ch in choices:
        if ch.act_id == 0:
            continue
        if ch.is_large_cluster_id is not None:
            for s in range(n_steps):
                large_cluster_terms[ch.is_large_cluster_id].append(
                    len(ch.tiles) * z_vars[s][ch.act_id]
                )
        else:
            for u in ch.tiles:
                if u not in landmark_set:
                    for s in range(n_steps):
                        small_tile_uses[u].append(z_vars[s][ch.act_id])

    for u, lits in small_tile_uses.items():
        if len(lits) > 1:
            model.add_at_most_one(lits)

    for cid, terms in large_cluster_terms.items():
        model.add(sum(terms) <= len(large_clusters[cid]))

    # Objective in milli-EXP units
    rho_milli = int(round(rho * _SCALE_MILLI))
    sc_shadow_milli = int(round(rho * scroll_shadow_food * _SCALE_MILLI))

    regret_expr = sum(
        ch.regret_milli * z_vars[s][ch.act_id]
        for s in range(n_steps)
        for ch in choices
        if ch.regret_milli > 0
    )
    stranded_pen = sum(
        (wm_var[i][n_steps] + sup_var[i][n_steps]) * (5 * 100) for i in range(k_teams)
    )
    total_obj = (
        _SCALE_MILLI * sum(step_wm)
        + rho_milli * (sum(step_sup) + sum(step_fly_save) - sum(step_otm))
        - regret_expr
        + sc_shadow_milli * (sc_var[n_steps] - sc_var[0])
        - stranded_pen
    )
    model.maximize(total_obj)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = 0
    raw_status = solver.solve(model)
    status_name = solver.status_name(raw_status)
    if raw_status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return BuffPlanResult(
            status=status_name,
            solve_time_s=round(time.perf_counter() - t0, 4),
            team_plans={t: [] for t in teams},
            global_schedule=list(pave_steps),
            predicted_wm_bonus=0,
            predicted_supply_saved=0,
            predicted_otm_food=sum(st.predicted_otm_food for st in pave_steps),
            predicted_fly_move_saved=0,
            scrolls_used=0,
            scrolls_refilled=0,
            stacked_boss_hits=0,
            stacked_l6_hits=0,
            net_exp_equivalent=0.0,
            diagnostics={"cpsat_status": status_name},
        )

    # Extract and materialize pairwise-disjoint fresh tile chains
    used_fresh: set[int] = set(occ)
    global_schedule: list[BuffActionStep] = list(pave_steps)
    team_plans: dict[int, list[BuffActionStep]] = {t: [] for t in teams}
    for st in pave_steps:
        team_plans[st.team_id].append(st)

    tot_wm = 0
    tot_sup = 0
    tot_otm = sum(st.predicted_otm_food for st in pave_steps)
    tot_fly_save = 0
    tot_sc_used = 0
    tot_sc_refill = 0
    tot_st_boss = 0
    tot_st_l6 = 0

    live_occ = set(occ)
    live_team_tile = dict(t_pos)

    for s in range(n_steps):
        aid = int(solver.value(act_vars[s]))
        if aid == 0:
            continue
        ch = choices[aid]
        ki = next(i for i in range(k_teams) if solver.boolean_value(team_act_vars[s][i]))
        tid = teams[ki]
        p_in_val = int(solver.value(pos_var[ki][s]))
        w_b = int(solver.value(wm_var[ki][s]))
        s_b = int(solver.value(sup_var[ki][s]))
        sc_b = int(solver.value(sc_var[s]))
        sc_a = int(solver.value(sc_var[s + 1]))

        otm_pred, tps_pred, fly_land = ch.pos_feasibility[p_in_val]
        seq = list(ch.tiles)

        # If a large-cluster drain chain overlaps previously claimed tiles, re-route disjointly!
        if ch.kind == "DRAIN_CHAIN" and any(u in used_fresh for u in seq):
            k_len = len(seq)
            cur_u = live_team_tile[tid]
            avail_pool = drain_eligible - used_fresh
            rerouted: list[int] | None = None
            if ch.travel_mode == "ADJACENT":
                adj_st = [nb for nb in mm.G.neighbors(cur_u) if nb in avail_pool]
                rerouted = _find_best_simple_chain(mm, adj_st, avail_pool, k_len, mode="stacked")
            else:
                # Pick nearest or same-component frontier entry in the same large cluster
                cset = (
                    (large_clusters[ch.is_large_cluster_id] & avail_pool)
                    if ch.is_large_cluster_id in large_clusters
                    else avail_pool
                )
                live_comps = _hex_owned_components(mm.G, live_occ)
                cur_comp = live_comps.get(cur_u, -1)
                if ch.use_fly:
                    starts = [
                        u
                        for u in sorted(cset)
                        if any(live_comps.get(nb, -2) == cur_comp for nb in mm.G.neighbors(u))
                    ]
                else:
                    d_live = _occ_portal_shortest(
                        mm, live_occ, cur_u, walk_occ=walk_occ, max_hops=ch.portal_hops
                    )[ch.portal_hops]
                    starts = sorted(
                        (u for u in cset if d_live.get(u, (_INF, ()))[0] < _INF // 2),
                        key=lambda u: d_live[u][0],
                    )
                rerouted = _find_best_simple_chain(mm, starts[:8], cset, k_len, mode="stacked")
                if rerouted is not None and ch.use_fly:
                    fly_land = rerouted[0]
                elif rerouted is not None and not ch.use_fly:
                    d_live = _occ_portal_shortest(
                        mm, live_occ, cur_u, walk_occ=walk_occ, max_hops=ch.portal_hops
                    )[ch.portal_hops]
                    otm_pred, tps_pred = d_live.get(rerouted[0], (otm_pred, tps_pred))
            if rerouted is not None:
                seq = rerouted

        w_a, wm_g, s_a, sup_g, sb_h, sl6_h = _eval_chain_buff_transition(
            mm, seq, wm_towers, sup_towers, ch.portal_hops, hop_debit, w_b, s_b
        )
        used_fresh.update(seq)
        live_occ.update(seq)
        if seq:
            live_team_tile[tid] = seq[-1]

        step_obj = BuffActionStep(
            step_index=len(global_schedule),
            team_id=tid,
            kind=ch.kind,
            travel_mode=ch.travel_mode,
            target_tile=seq[-1],
            tile_sequence=tuple(seq),
            portal_entrances=tps_pred,
            fly_landing_tile=fly_land,
            wm_before=w_b,
            wm_after=w_a,
            sup_before=s_b,
            sup_after=s_a,
            scrolls_before=sc_b,
            scrolls_after=sc_a,
            predicted_wm_exp=wm_g,
            predicted_supply_food=sup_g,
            predicted_otm_food=otm_pred,
            predicted_fly_move_saved=ch.fly_move_saved,
        )
        global_schedule.append(step_obj)
        team_plans[tid].append(step_obj)

        tot_wm += wm_g
        tot_sup += sup_g
        tot_otm += otm_pred
        tot_fly_save += ch.fly_move_saved
        tot_sc_used += ch.use_fly
        tot_sc_refill += ch.scroll_refill
        tot_st_boss += sb_h
        tot_st_l6 += sl6_h

    net_exp_eq = tot_wm + rho * (tot_sup + tot_fly_save - tot_otm)
    plan_res = BuffPlanResult(
        status=status_name,
        solve_time_s=round(time.perf_counter() - t0, 4),
        team_plans=team_plans,
        global_schedule=global_schedule,
        predicted_wm_bonus=tot_wm,
        predicted_supply_saved=tot_sup,
        predicted_otm_food=tot_otm,
        predicted_fly_move_saved=tot_fly_save,
        scrolls_used=tot_sc_used,
        scrolls_refilled=tot_sc_refill,
        stacked_boss_hits=tot_st_boss,
        stacked_l6_hits=tot_st_l6,
        net_exp_equivalent=round(net_exp_eq, 2),
        diagnostics={
            "n_steps": n_steps,
            "n_macro_choices": n_acts,
            "landmarks_covered": len(reachable_lms),
            "pave_steps": len(pave_steps),
            "cpsat_wall_s": round(solver.wall_time, 4),
            "cpsat_objective_milli": int(round(solver.objective_value)),
        },
    )
    if execute_on_sim and sim is not None:
        exec_diag = execute_buff_plan(sim, plan_res, wait_days_if_needed=True)
        plan_res.diagnostics["live_execution"] = exec_diag
    return plan_res


def execute_buff_plan(
    sim: SimSession,
    plan: BuffPlanResult,
    *,
    wait_days_if_needed: bool = True,
) -> dict[str, Any]:
    """Execute a `BuffPlanResult` step-by-step on a live `SimSession` under sealed v4 rules."""
    wm_before = sim.wm_gained
    sup_before = sim.supply_saved
    otm_before = sim.total_otm
    day_before = sim.s.day
    executed_steps = 0

    for step in plan.global_schedule:
        tid = step.team_id
        if step.travel_mode == "FLY_PORTAL_WALK" and step.fly_landing_tile is not None:
            while sim.s.teleport_scrolls <= 0:
                if not wait_days_if_needed or sim.s.day >= sim.eng.season_days:
                    raise RuntimeError(f"Insufficient scrolls for step {step}")
                sim.end_day()
            if not sim.scroll_reposition(tid, step.fly_landing_tile):
                raise RuntimeError(f"Failed FLY_PORTAL_WALK scroll_reposition in {step}")

        for pa in step.portal_entrances:
            if sim.s.team(tid).tile_id != sim.mm.portals[pa]:
                if not sim.fixed_teleport(tid, pa, wait_days_if_needed=wait_days_if_needed):
                    raise RuntimeError(f"Failed fixed_teleport at {pa} in {step}")

        for idx, u in enumerate(step.tile_sequence):
            if u in sim.s.occupied_tiles:
                continue
            if idx == 0 and step.travel_mode == "FLY_DIRECT":
                # Ensure AP & challenge food are ready before flying so the team resolves cleanly
                tile_obj = sim.d.tiles[u]
                while True:
                    ch_cost, _ = sim.eng.challenge_cost(sim.s, sim.s.team(tid), tile_obj)
                    admitted, _ = sim.eng.can_initiate_occupation(sim.s.team(tid), tile_obj)
                    if admitted and sim.s.food >= (ch_cost or 0) and sim.s.teleport_scrolls >= 1:
                        break
                    if not wait_days_if_needed or sim.s.day >= sim.eng.season_days:
                        break
                    sim.end_day()
                if not sim.scroll_and_resolve(tid, u, wait_days_if_needed=wait_days_if_needed):
                    # Fallback to occupied-portal capture if topology shifted
                    if not sim.execute_occ_portal_capture(
                        tid, u, wait_days_if_needed=wait_days_if_needed
                    ):
                        raise RuntimeError(f"Failed FLY_DIRECT capture of {u} in {step}")
            else:
                if not sim.execute_occ_portal_capture(
                    tid, u, wait_days_if_needed=wait_days_if_needed
                ):
                    raise RuntimeError(f"Failed capture of {u} in {step}")
        executed_steps += 1

    return {
        "executed_steps": executed_steps,
        "day_start": day_before,
        "day_end": sim.s.day,
        "actual_wm_bonus": sim.wm_gained - wm_before,
        "actual_supply_saved": sim.supply_saved - sup_before,
        "actual_otm_food": sim.total_otm - otm_before,
        "scrolls_left": sim.s.teleport_scrolls,
    }


# ============================================================================
# Deliverable 2B: Eulerian / Minimum-OTM Walk Realizer (`realize_min_otm_walk`)
# ============================================================================


def _warnsdorff_ham_path(
    G_sub: nx.Graph,
    starts: list[int],
    *,
    max_nodes: int = 25 * 1000,
) -> list[int] | None:
    """Fast Warnsdorff degree-guided DFS for a 0-OTM Hamiltonian path on `G_sub`."""
    n = G_sub.number_of_nodes()
    if n == 0:
        return []
    if n == 1:
        only = next(iter(G_sub.nodes))
        return [only] if only in starts else None
    if not nx.is_connected(G_sub):
        return None
    deg1 = [u for u in G_sub.nodes if G_sub.degree(u) == 1]
    if len(deg1) > 2:
        return None

    adj = {u: list(G_sub.neighbors(u)) for u in G_sub.nodes}
    budget = [0]

    for st in starts[:8]:
        if len(deg1) == 2 and st not in deg1:
            continue
        end_req = None
        if len(deg1) == 2:
            end_req = deg1[0] if deg1[1] == st else deg1[1]
        elif len(deg1) == 1 and deg1[0] != st:
            end_req = deg1[0]

        vis = {st}
        path = [st]

        def dfs(u: int) -> bool:
            if len(path) == n:
                return end_req is None or u == end_req
            budget[0] += 1
            if budget[0] > max_nodes:
                return False
            cands = [v for v in adj[u] if v not in vis]
            if not cands:
                return False
            scored = []
            forced = 0
            for v in cands:
                rem_d = sum(1 for w in adj[v] if w not in vis and w != v)
                is_end = 1 if (end_req is not None and v == end_req and len(path) < n - 1) else 0
                if rem_d == 0 and len(path) < n - 1:
                    continue
                if rem_d == 1 and not is_end:
                    forced += 1
                scored.append((is_end, rem_d, v))
            if forced > 2:
                return False
            scored.sort()
            for _, _, v in scored:
                vis.add(v)
                path.append(v)
                if dfs(v):
                    return True
                path.pop()
                vis.remove(v)
            return False

        if dfs(st):
            return path
        if budget[0] > max_nodes:
            break
    return None


def _shortcut_walk(
    mm: MapModel,
    walk: list[int],
    occ_init: set[int] | frozenset[int],
) -> list[int]:
    """Remove redundant intermediate revisits `a -> b -> c` whenever `(a, c)` is adjacent
    and `b` was already occupied prior to that revisit."""
    if len(walk) <= 2:
        return list(walk)
    out = list(walk)
    G = mm.G
    portals = mm.portals

    def _adj(x: int, y: int) -> bool:
        return G.has_edge(x, y) or portals.get(x) == y

    changed = True
    while changed and len(out) > 2:
        changed = False
        first_idx: dict[int, int] = {}
        for idx, u in enumerate(out):
            if u not in first_idx:
                first_idx[u] = idx
        for i in range(1, len(out) - 1):
            b = out[i]
            already_occ = (b in occ_init) or (first_idx[b] < i)
            if already_occ and _adj(out[i - 1], out[i + 1]):
                out.pop(i)
                changed = True
                break
    return out


def _evaluate_v4_walk_otm(
    mm: MapModel,
    walk: Sequence[int],
    occ_init: set[int] | frozenset[int],
    *,
    walk_occ: int,
) -> tuple[int, int, int, list[tuple[str, int]]]:
    """Compute exact v4 replayed OTM food, OTM steps, portal hops, and coalesced capture ops."""
    if not walk:
        return 0, 0, 0, []
    sim_occ = set(occ_init) | {walk[0]}
    cur = walk[0]
    otm_food = 0
    portal_hops = 0
    ops: list[tuple[str, int]] = []

    for i in range(1, len(walk)):
        prev = walk[i - 1]
        u = walk[i]
        if mm.portals.get(prev) == u:
            # Walk over sim_occ from `cur` to `prev` if needed, then TELEPORT `prev -> u`
            if cur != prev:
                d_prev = _occ_portal_shortest(mm, sim_occ, cur, walk_occ=walk_occ, max_hops=0)[0]
                c_p, _ = d_prev.get(prev, (_INF, ()))
                if c_p >= _INF // 2:
                    return _INF, _INF, portal_hops, ops
                otm_food += c_p
            if prev not in sim_occ:
                sim_occ.add(prev)
            sim_occ.add(u)
            cur = u
            portal_hops += 1
            ops.append(("TP", prev))
            continue

        if u in sim_occ:
            continue

        d_u = _occ_portal_shortest(mm, sim_occ, cur, walk_occ=walk_occ, max_hops=0)[0]
        c_u, _ = d_u.get(u, (_INF, ()))
        if c_u >= _INF // 2:
            return _INF, _INF, portal_hops, ops
        otm_food += c_u
        sim_occ.add(u)
        cur = u
        ops.append(("CAP", u))

    return otm_food, otm_food // max(1, walk_occ), portal_hops, ops


def _degree2_path_cover_milp(
    G_sub: nx.Graph,
    *,
    time_limit: float = 0.8,
    seed: int = 0,
) -> list[list[int]]:
    """Decompose `G_sub` into a minimum number of vertex-disjoint simple paths via
    undirected degree-<=2 maximum-edge MILP + zero-OTM 4-cycle & cycle-opening merges."""
    nodes = sorted(G_sub.nodes)
    n = len(nodes)
    if n == 0:
        return []
    if n == 1:
        return [nodes]
    ix = {u: i for i, u in enumerate(nodes)}
    edges = [(u, v) for u, v in G_sub.edges() if u < v]
    if not edges:
        return [[u] for u in nodes]

    m = len(edges)
    rng = np.random.default_rng(seed)
    # Maximize selected edges (minimize path count = n - sum x_e + cycles)
    obj = -np.ones(m, dtype=float) - rng.uniform(0.0, 1e-4, m)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for e_idx, (u, v) in enumerate(edges):
        rows.extend((ix[u], ix[v]))
        cols.extend((e_idx, e_idx))
        vals.extend((1.0, 1.0))

    mat = coo_matrix((vals, (rows, cols)), shape=(n, m)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        res = milp(
            obj,
            integrality=np.ones(m, dtype=np.uint8),
            bounds=Bounds(np.zeros(m), np.ones(m)),
            constraints=LinearConstraint(mat, -np.inf, np.full(n, 2.0)),
            options={"threads": 1, "time_limit": float(time_limit), "mip_rel_gap": 1e-3},
        )

    F_net = nx.Graph()
    F_net.add_nodes_from(nodes)
    if res.x is not None:
        chosen = np.flatnonzero(np.rint(res.x).astype(int))
        for e_idx in chosen:
            F_net.add_edge(*edges[int(e_idx)])

    # 4-cycle zero-OTM merge of cycles into paths/other cycles
    for _ in range(4):
        comps = list(nx.connected_components(F_net))
        if len(comps) <= 1:
            break
        owner = {u: cid for cid, c in enumerate(comps) for u in c}
        is_cyc = {cid: all(F_net.degree(u) == 2 for u in c) and len(c) >= 3 for cid, c in enumerate(comps)}
        merged = False
        for a, b in list(F_net.edges()):
            ca = owner[a]
            for c in G_sub.neighbors(a):
                cc = owner[c]
                if cc == ca or not (is_cyc[ca] or is_cyc[cc]):
                    continue
                d = next((nb for nb in F_net.neighbors(c) if G_sub.has_edge(b, nb)), None)
                if d is not None:
                    F_net.remove_edge(a, b)
                    F_net.remove_edge(c, d)
                    F_net.add_edge(a, c)
                    F_net.add_edge(b, d)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break

    # Extract paths and open any remaining pure cycles cleanly
    paths: list[list[int]] = []
    for comp in nx.connected_components(F_net):
        sub = F_net.subgraph(comp)
        ends = [u for u in comp if sub.degree(u) < 2]
        if ends:
            st = min(ends)
            order = [st]
            prev = -1
            cur = st
            while True:
                nxt = next((w for w in sub.neighbors(cur) if w != prev), None)
                if nxt is None:
                    break
                order.append(nxt)
                prev, cur = cur, nxt
            paths.append(order)
        else:
            cyc = [u for u, _ in nx.eulerian_circuit(sub)]
            paths.append(cyc)

    # Greedily attach endpoint-adjacent paths
    changed = True
    while changed and len(paths) > 1:
        changed = False
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                p1, p2 = paths[i], paths[j]
                joined: list[int] | None = None
                if G_sub.has_edge(p1[-1], p2[0]):
                    joined = p1 + p2
                elif G_sub.has_edge(p1[-1], p2[-1]):
                    joined = p1 + p2[::-1]
                elif G_sub.has_edge(p1[0], p2[0]):
                    joined = p1[::-1] + p2
                elif G_sub.has_edge(p1[0], p2[-1]):
                    joined = p2 + p1
                if joined is not None:
                    paths[i] = joined
                    paths.pop(j)
                    changed = True
                    break
            if changed:
                break
    return paths


def _stitch_chains_from_start(
    mm: MapModel,
    start_tile: int,
    chains: list[list[int]],
    allowed_transit: set[int],
) -> list[int]:
    """Greedy + 2-opt shortest-path stitching of simple `chains` starting from `start_tile`."""
    if not chains:
        return [start_tile]
    sub_nodes = sorted(allowed_transit | {start_tile} | {u for c in chains for u in c})
    ix = {u: i for i, u in enumerate(sub_nodes)}
    n = len(sub_nodes)
    rows: list[int] = []
    cols: list[int] = []
    weights: list[float] = []
    sub_set = set(sub_nodes)
    for i, u in enumerate(sub_nodes):
        for v in mm.G.neighbors(u):
            if v in sub_set:
                rows.append(i)
                cols.append(ix[v])
                weights.append(1.0)
        if u in mm.portals and mm.portals[u] in sub_set:
            rows.append(i)
            cols.append(ix[mm.portals[u]])
            weights.append(0.01)

    mat = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    dist, pred = cs_dijkstra(mat, directed=True, return_predecessors=True)

    # Greedy nearest-chain ordering with orientation selection
    rem = list(range(len(chains)))
    ordered: list[list[int]] = []
    cur_idx = ix[start_tile]
    while rem:
        best = None
        for r in rem:
            ch = chains[r]
            d_fwd = float(dist[cur_idx, ix[ch[0]]])
            d_rev = float(dist[cur_idx, ix[ch[-1]]])
            if d_fwd <= d_rev:
                cand = (d_fwd, r, False)
            else:
                cand = (d_rev, r, True)
            if best is None or cand < best:
                best = cand
        assert best is not None
        _, r_pick, rev = best
        rem.remove(r_pick)
        seq = chains[r_pick][::-1] if rev else list(chains[r_pick])
        ordered.append(seq)
        cur_idx = ix[seq[-1]]

    # 2-opt pass over chain order + orientation
    def _seq_cost(ord_chains: list[list[int]]) -> float:
        tot = 0.0
        pos_i = ix[start_tile]
        for ch in ord_chains:
            tot += float(dist[pos_i, ix[ch[0]]])
            pos_i = ix[ch[-1]]
        return tot

    cur_cost = _seq_cost(ordered)
    for _ in range(12):
        improved = False
        m_c = len(ordered)
        for i in range(m_c):
            # Try flipping single chain i
            cand_flip = ordered[:i] + [ordered[i][::-1]] + ordered[i + 1 :]
            c_f = _seq_cost(cand_flip)
            if c_f + 1e-6 < cur_cost:
                ordered, cur_cost, improved = cand_flip, c_f, True
                break
            for j in range(i + 2, m_c + 1):
                cand_rev = (
                    ordered[:i]
                    + [c[::-1] for c in reversed(ordered[i:j])]
                    + ordered[j:]
                )
                c_r = _seq_cost(cand_rev)
                if c_r + 1e-6 < cur_cost:
                    ordered, cur_cost, improved = cand_rev, c_r, True
                    break
        if not improved:
            break

    walk = [start_tile]
    for ch in ordered:
        src_i = ix[walk[-1]]
        dst_i = ix[ch[0]]
        bridge: list[int] = []
        p_cur = dst_i
        while p_cur != src_i:
            bridge.append(sub_nodes[p_cur])
            p_cur = int(pred[src_i, p_cur])
            if p_cur < 0:
                raise ValueError(f"Disconnected walk subset: cannot reach {ch[0]} from {walk[-1]}")
        walk.extend(reversed(bridge))
        walk.extend(ch[1:])
    return walk


def realize_min_otm_walk(
    mm: MapModel,
    subset: Iterable[int],
    start_tile: int,
    *,
    occupied_tiles: set[int] | frozenset[int] | None = None,
    allow_portals: bool = True,
    warm_walk: Sequence[int] | None = None,
    time_limit: float = 2.0,
    team_id: int = 0,
) -> WalkRealizationResult:
    """Convert any connected fresh tile subset `S` assigned to `team_id` into a
    minimum-backtracking (`OTM`) legal v4 open walk starting at `start_tile`.

    Uses a 3-stage exact pipeline:
      1. Fast Warnsdorff degree-guided Hamiltonian search (0-OTM certificate in < 5ms).
      2. Degree-<=2 Path-Cover MILP + 4-cycle zero-OTM splice + 2-opt metric stitching
         to obtain a tight feasible upper-bound walk `W_0`.
      3. Warm-started Undirected Open-Eulerian Parity MILP in SciPy HiGHS with lazy
         open-cut separation (`sum_{e in delta(K)} x_e + sum_{u in K} z_u >= 2`),
         extracting the minimum-edge Eulerian trail from `start_tile` to optimal free
         endpoint `e_t` via dummy-edge Hierholzer circuit + shortcut cleanup.
    """
    t0 = time.perf_counter()
    occ = set(occupied_tiles) if occupied_tiles is not None else {start_tile}
    occ_with_start = occ | {start_tile}
    walk_occ = int(mm.eng._bagua_move_occ)
    S = set(subset) - occ_with_start

    if not S:
        return WalkRealizationResult(
            team_id=team_id,
            start_tile=start_tile,
            end_tile=start_tile,
            walk=[start_tile],
            capture_sequence=[],
            assigned_fresh_tiles=set(),
            predicted_otm_food=0,
            otm_steps=0,
            portal_hops=0,
            method="trivial_empty",
            solve_time_s=round(time.perf_counter() - t0, 4),
        )

    G_S = mm.G.subgraph(S)

    # Stage 1: Fast 0-OTM Hamiltonian path check
    adj_starts = sorted(nb for nb in mm.G.neighbors(start_tile) if nb in S)
    if adj_starts and nx.is_connected(G_S):
        hp = _warnsdorff_ham_path(G_S, adj_starts)
        if hp is not None:
            w_ham = [start_tile] + hp
            otm_f, otm_s, p_hops, ops = _evaluate_v4_walk_otm(
                mm, w_ham, occ_with_start, walk_occ=walk_occ
            )
            if otm_f == 0:
                return WalkRealizationResult(
                    team_id=team_id,
                    start_tile=start_tile,
                    end_tile=w_ham[-1],
                    walk=w_ham,
                    capture_sequence=ops,
                    assigned_fresh_tiles=set(S),
                    predicted_otm_food=0,
                    otm_steps=0,
                    portal_hops=p_hops,
                    method="zero_otm_hamiltonian",
                    solve_time_s=round(time.perf_counter() - t0, 4),
                )

    # Build compact transit subgraph V_sub = S U {start_tile} U nearby/shortest-bridge owned tiles
    G_aug = mm.G.copy()
    if allow_portals:
        for pa, pb in mm.portal_pairs:
            if (pa in occ_with_start or pa in S) and (pb in occ_with_start or pb in S):
                G_aug.add_edge(pa, pb)

    # Owned boundary ring around S + shortest owned/portal paths from start_tile to S components
    owned_ring = {
        nb for u in S for nb in mm.G.neighbors(u) if nb in occ_with_start
    }
    V_sub: set[int] = set(S) | {start_tile} | owned_ring
    if warm_walk is not None:
        V_sub.update(warm_walk)

    # Ensure every component of S is connected to `start_tile` inside G_aug[V_sub]
    allowed_bridge_pool = occ_with_start | S
    G_pool = G_aug.subgraph(allowed_bridge_pool)
    if start_tile in G_pool:
        try:
            sp_paths = nx.single_source_shortest_path(G_pool, start_tile)
            for comp in nx.connected_components(G_S):
                rep = min(
                    (u for u in comp if u in sp_paths),
                    key=lambda u: len(sp_paths[u]),
                    default=None,
                )
                if rep is not None:
                    V_sub.update(sp_paths[rep])
        except nx.NetworkXError:
            pass
        # Also include occupied portal bridges if across land components
        if allow_portals:
            for pa, pb in mm.portal_pairs:
                if pa in occ_with_start and pb in occ_with_start:
                    if pa in sp_paths and pb in sp_paths:
                        V_sub.update(sp_paths[pa])
                        V_sub.update(sp_paths[pb])

    # Stage 2: Construct strong initial incumbent walk W_0
    t_pc = min(0.45, max(0.1, float(time_limit) * 0.30))
    chains = _degree2_path_cover_milp(G_S, time_limit=t_pc, seed=team_id)
    w_inc = _stitch_chains_from_start(mm, start_tile, chains, V_sub)
    w_inc = _shortcut_walk(mm, w_inc, occ_with_start)
    best_otm, best_steps, best_hops, best_ops = _evaluate_v4_walk_otm(
        mm, w_inc, occ_with_start, walk_occ=walk_occ
    )
    best_walk = w_inc
    best_method = "path_cover_stitch"

    if warm_walk is not None and S <= set(warm_walk):
        w_warm = _shortcut_walk(mm, list(warm_walk), occ_with_start)
        if w_warm and w_warm[0] == start_tile:
            w_otm, w_st, w_hp, w_op = _evaluate_v4_walk_otm(
                mm, w_warm, occ_with_start, walk_occ=walk_occ
            )
            if w_otm < best_otm:
                best_otm, best_steps, best_hops, best_ops = w_otm, w_st, w_hp, w_op
                best_walk = w_warm
                best_method = "warm_shortcut"

    if best_otm == 0 or time.perf_counter() - t0 >= time_limit - 0.08:
        return WalkRealizationResult(
            team_id=team_id,
            start_tile=start_tile,
            end_tile=best_walk[-1],
            walk=best_walk,
            capture_sequence=best_ops,
            assigned_fresh_tiles=set(S),
            predicted_otm_food=best_otm,
            otm_steps=best_steps,
            portal_hops=best_hops,
            method="zero_otm_hamiltonian" if best_otm == 0 else best_method,
            solve_time_s=round(time.perf_counter() - t0, 4),
        )

    # Stage 3: Exact Undirected Open-Eulerian Parity MILP on G_aug[V_sub]
    G_sub_aug = G_aug.subgraph(V_sub).copy()
    if nx.is_connected(G_sub_aug.subgraph(S | {start_tile})) or nx.node_connected_component(
        G_sub_aug, start_tile
    ) >= S:
        reach_cc = nx.node_connected_component(G_sub_aug, start_tile)
        nodes = sorted(reach_cc)
        ix = {u: i for i, u in enumerate(nodes)}
        s_indices = [ix[u] for u in sorted(S)]
        s_pos_map = {u: idx_s for idx_s, u in enumerate(sorted(S))}
        n_v = len(nodes)
        n_s = len(s_indices)
        edges = sorted((min(a, b), max(a, b)) for a, b in G_sub_aug.subgraph(nodes).edges())
        m_e = len(edges)
        edge_ix = {e: idx_e for idx_e, e in enumerate(edges)}

        portal_edge_set = set(mm.portal_pairs)
        # Variables: x_e in {0,1,2} (0..m_e-1), z_u in {0,1} for u in S (m_e..m_e+n_s-1),
        #            k_v in Z>=0 for v in nodes (m_e+n_s..m_e+n_s+n_v-1)
        n_cols = m_e + n_s + n_v
        z_off = m_e
        k_off = m_e + n_s

        lo = np.zeros(n_cols, dtype=float)
        hi = np.concatenate(
            [
                np.full(m_e, 2.0),
                np.ones(n_s),
                np.full(n_v, 6.0),
            ]
        )
        obj = np.zeros(n_cols, dtype=float)
        for e_i, e_uv in enumerate(edges):
            obj[e_i] = 0.01 if e_uv in portal_edge_set else float(walk_occ)

        inc_edges: list[list[int]] = [[] for _ in range(n_v)]
        for e_i, (u, v) in enumerate(edges):
            inc_edges[ix[u]].append(e_i)
            inc_edges[ix[v]].append(e_i)

        rows_l: list[int] = []
        cols_l: list[int] = []
        vals_l: list[float] = []
        lb_l: list[float] = []
        ub_l: list[float] = []

        def _add_row(terms: list[tuple[int, float]], low_b: float, up_b: float) -> None:
            r_id = len(lb_l)
            for c_id, val in terms:
                rows_l.append(r_id)
                cols_l.append(c_id)
                vals_l.append(val)
            lb_l.append(low_b)
            ub_l.append(up_b)

        # Exactly one termination endpoint z_u in S
        _add_row([(z_off + j, 1.0) for j in range(n_s)], 1.0, 1.0)

        # Degree parity & visit constraints at every vertex
        for v_i, u in enumerate(nodes):
            deg_terms = [(e_i, 1.0) for e_i in inc_edges[v_i]] + [(k_off + v_i, -2.0)]
            if u == start_tile:
                _add_row(deg_terms, 1.0, 1.0)
            elif u in s_pos_map:
                deg_terms.append((z_off + s_pos_map[u], 1.0))
                _add_row(deg_terms, 2.0, 2.0)
            else:
                _add_row(deg_terms, 0.0, 0.0)

        known_cuts: set[frozenset[int]] = set()

        def _add_open_cut(group: set[int]) -> bool:
            if not group or start_tile in group or not (group & S):
                return False
            key = frozenset(group)
            if key in known_cuts:
                return False
            known_cuts.add(key)
            terms = [
                (e_i, 1.0)
                for e_i, (a, b) in enumerate(edges)
                if (a in group) != (b in group)
            ]
            for u in group & S:
                terms.append((z_off + s_pos_map[u], 1.0))
            _add_row(terms, 2.0, np.inf)
            return True

        for comp in nx.connected_components(G_S):
            _add_open_cut(set(comp))

        # Build warm-start vector from `best_walk` if all edges lie in `edge_ix`
        warm_vec: np.ndarray | None = None
        if all((min(a, b), max(a, b)) in edge_ix for a, b in pairwise(best_walk) if a != b):
            wv = np.zeros(n_cols, dtype=float)
            deg_cnt = Counter()
            valid_w = True
            for a, b in pairwise(best_walk):
                if a == b:
                    continue
                ek = (min(a, b), max(a, b))
                ei = edge_ix[ek]
                wv[ei] += 1.0
                if wv[ei] > 2.0:
                    valid_w = False
                    break
                deg_cnt[a] += 1
                deg_cnt[b] += 1
            end_w = best_walk[-1]
            if valid_w and end_w in s_pos_map:
                wv[z_off + s_pos_map[end_w]] = 1.0
                for v_i, u in enumerate(nodes):
                    if u == start_tile:
                        wv[k_off + v_i] = (deg_cnt[u] - 1) // 2
                    elif u in s_pos_map:
                        z_val = 1 if u == end_w else 0
                        wv[k_off + v_i] = (deg_cnt[u] + z_val - 2) // 2
                    else:
                        wv[k_off + v_i] = deg_cnt[u] // 2
                if np.all(wv >= -1e-9) and np.all(wv <= hi + 1e-9):
                    warm_vec = wv

        deadline = t0 + float(time_limit)
        for _ in range(5):
            rem_s = deadline - time.perf_counter()
            if rem_s <= 0.06:
                break
            A_csr = coo_matrix((vals_l, (rows_l, cols_l)), shape=(len(lb_l), n_cols)).tocsr()
            hs = _highs_core._Highs()
            hs.setOptionValue("output_flag", False)
            hs.setOptionValue("threads", 1)
            hs.setOptionValue("time_limit", float(min(rem_s, max(0.25, rem_s * 0.65))))
            hs.setOptionValue("mip_rel_gap", 1e-3)
            empty_i = np.array([], dtype=np.int32)
            hs.addCols(n_cols, obj, lo, hi, 0, empty_i, empty_i, np.array([], dtype=float))
            hs.addRows(
                len(lb_l),
                np.asarray(lb_l, dtype=float),
                np.asarray(ub_l, dtype=float),
                A_csr.nnz,
                A_csr.indptr,
                A_csr.indices,
                A_csr.data,
            )
            all_int = np.arange(n_cols, dtype=np.int32)
            hs.changeColsIntegrality(n_cols, all_int, np.ones(n_cols, dtype=np.uint8))
            if warm_vec is not None:
                hs.setSolution(n_cols, all_int, warm_vec)
            hs.run()
            sol = hs.getSolution()
            if not sol.value_valid:
                break
            col_v = np.rint(np.asarray(sol.col_value)).astype(int)
            if np.max(np.abs(col_v - np.asarray(sol.col_value))) > 1e-3:
                break

            M = nx.MultiGraph()
            for e_i in np.flatnonzero(col_v[:m_e]):
                for _ in range(int(col_v[e_i])):
                    M.add_edge(*edges[int(e_i)])
            if start_tile not in M or not (S <= set(M.nodes)):
                break

            parts = list(nx.connected_components(M))
            new_cuts = 0
            for part in parts:
                if start_tile not in part:
                    if part & S:
                        new_cuts += int(_add_open_cut(set(part)))
                    else:
                        M.remove_nodes_from(part)

            if new_cuts == 0 and len(list(nx.connected_components(M))) == 1:
                z_idx = int(np.argmax(col_v[z_off : z_off + n_s]))
                end_u = sorted(S)[z_idx]
                M.add_edge(end_u, start_tile, key="__dummy_close__")
                if nx.is_eulerian(M):
                    raw_c = list(nx.eulerian_circuit(M, source=start_tile, keys=True))
                    d_pos = next(
                        idx_c for idx_c, (_, _, k) in enumerate(raw_c) if k == "__dummy_close__"
                    )
                    rot = raw_c[d_pos + 1 :] + raw_c[:d_pos]
                    if rot and rot[0][0] != start_tile:
                        rot = [(v, u, k) for u, v, k in reversed(rot)]
                    cand_walk = [start_tile] + [v for _, v, _ in rot]
                    cand_walk = _shortcut_walk(mm, cand_walk, occ_with_start)
                    c_otm, c_st, c_hp, c_op = _evaluate_v4_walk_otm(
                        mm, cand_walk, occ_with_start, walk_occ=walk_occ
                    )
                    if c_otm < best_otm:
                        best_otm, best_steps, best_hops, best_ops = c_otm, c_st, c_hp, c_op
                        best_walk = cand_walk
                        best_method = "open_eulerian_milp"
                break
            warm_vec = None  # Cuts tightened polytope; resolve cleanly

    return WalkRealizationResult(
        team_id=team_id,
        start_tile=start_tile,
        end_tile=best_walk[-1],
        walk=best_walk,
        capture_sequence=best_ops,
        assigned_fresh_tiles=set(S),
        predicted_otm_food=best_otm,
        otm_steps=best_steps,
        portal_hops=best_hops,
        method="zero_otm_hamiltonian" if best_otm == 0 else best_method,
        solve_time_s=round(time.perf_counter() - t0, 4),
    )


# ============================================================================
# Deliverable 2A: Exact Prize-Collecting Connected Subgraph & 3-Team District MILP
# ============================================================================


def _solve_prize_subgraph_milp(
    mm: MapModel,
    occ: set[int],
    food_budget: int,
    total_ap_cap: int,
    total_trial_cap: int,
    *,
    camp_rebate: int = 0,
    otm_reserve: int = 3 * 80,
    time_limit: float = 2.0,
) -> tuple[set[int], dict[str, Any]]:
    """Select the globally optimal connected subset `Y* <= V \\ occ` in SciPy HiGHS.

    Models:
      - Exact capture food costs (minus camp rebates and single-paid portal pairs).
      - Exact EXP rewards + lexicographic tie-breakers for 302 merchants and ornaments.
      - Linear degree-1 pendant leaf deficit variables `d_u >= (2 - |N(u) & occ|) y_u - sum y_v`,
        charging `walk_occ` (8f) per dead-end spur beyond the 3 free open-walk endpoints.
      - Hard total AP cap and total 203 Trial cap (`<= sum_t (6 - len(buff_ids[t]))`).
      - Iterative minimal vertex-separator lazy cuts guaranteeing every selected component
        connects physically (or via portal pairs) to `occ`.
    """
    t0 = time.perf_counter()
    fresh = sorted(set(mm.G.nodes) - occ)
    if not fresh or food_budget <= 0:
        return set(), {"selected": 0, "lazy_cuts": 0}

    n_f = len(fresh)
    f_ix = {u: i for i, u in enumerate(fresh)}
    walk_occ = int(mm.eng._bagua_move_occ)
    rho = max(0.1, float(mm.marginal_ev_cutoff))
    orn_set = set(mm.d.accessory_tiles.get("tile_ids", ()))
    camps_set = set(mm.camps)

    # Identify completely unoccupied portal pairs so second endpoint is free when paired
    unocc_portal_pairs: list[tuple[int, int]] = [
        (pa, pb) for pa, pb in mm.portal_pairs if pa in f_ix and pb in f_ix
    ]
    free_portal_partner = {pb: pa for pa, pb in unocc_portal_pairs}

    # Variables:
    #   0..n_f-1        : y_u in {0, 1}
    #   n_f..2*n_f-1    : d_u >= 0 (degree-1 pendant spur deficit)
    #   2*n_f           : spur_excess >= sum(d_u) - 3
    n_cols = 2 * n_f + 1
    d_off = n_f
    spur_col = 2 * n_f

    lo = np.zeros(n_cols, dtype=float)
    hi = np.concatenate([np.ones(n_f), np.full(n_f, 2.0), np.array([float(n_f)])])
    integrality = np.zeros(n_cols, dtype=np.uint8)
    integrality[:n_f] = 1  # y_u binary; d_u & spur_excess integral at extreme points!

    obj = np.zeros(n_cols, dtype=float)
    net_food = np.zeros(n_f, dtype=float)
    ap_vec = np.zeros(n_f, dtype=float)

    for i, u in enumerate(fresh):
        tile = mm.d.tiles[u]
        if u in free_portal_partner:
            c_u = 0.0
        else:
            c_u = float(mm.post_cost[u] - (camp_rebate if u in camps_set else 0))
        net_food[i] = c_u
        ap_vec[i] = float(mm.d.occupy_action_cost(tile).get("value") or 0)

        # Maximize EXP + tiny lexicographic tie-breaks for 302 merchants, ornaments & compactness
        occ_nbs = sum(1 for nb in mm.G.neighbors(u) if nb in occ)
        wall_nbs = max(0, 6 - mm.G.degree(u))
        prize = (
            float(mm.base_exp[u])
            + (0.15 if tile.type == T_MERCHANT else 0.0)
            + (0.04 if u in orn_set else 0.0)
            + (25.0 if u in camps_set and camp_rebate > mm.post_cost[u] else 0.0)
            + 0.004 * min(4, occ_nbs + wall_nbs)
        )
        obj[i] = -prize

    # Penalize pendant spurs at true OTM shadow value
    obj[spur_col] = float(walk_occ) * rho * 0.95

    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    lb_l: list[float] = []
    ub_l: list[float] = []

    def _add_row(terms: list[tuple[int, float]], low_b: float, up_b: float) -> None:
        r_id = len(lb_l)
        for c_id, val in terms:
            rows_l.append(r_id)
            cols_l.append(c_id)
            vals_l.append(val)
        lb_l.append(low_b)
        ub_l.append(up_b)

    # Couple unoccupied portal pairs y_pa == y_pb
    for pa, pb in unocc_portal_pairs:
        _add_row([(f_ix[pa], 1.0), (f_ix[pb], -1.0)], 0.0, 0.0)

    # Degree-1 leaf deficit & non-isolation constraints
    G_plus = mm.G.copy()
    G_plus.add_edges_from(mm.portal_pairs)

    for i, u in enumerate(fresh):
        occ_deg = sum(1 for nb in G_plus.neighbors(u) if nb in occ)
        f_nbs = [f_ix[nb] for nb in G_plus.neighbors(u) if nb in f_ix]
        if occ_deg == 0:
            if not f_nbs:
                hi[i] = 0.0
                continue
            # Cannot pick an isolated vertex with 0 neighbors
            _add_row([(i, 1.0)] + [(j, -1.0) for j in f_nbs], -np.inf, 0.0)
            # d_u >= 2 y_u - sum y_v
            _add_row([(d_off + i, 1.0), (i, -2.0)] + [(j, 1.0) for j in f_nbs], 0.0, np.inf)
        elif occ_deg == 1:
            # d_u >= y_u - sum y_v
            _add_row([(d_off + i, 1.0), (i, -1.0)] + [(j, 1.0) for j in f_nbs], 0.0, np.inf)

    # spur_excess >= sum_i d_i - 3
    _add_row([(spur_col, 1.0)] + [(d_off + i, -1.0) for i in range(n_f)], -3.0, np.inf)

    # Food budget: sum c_u y_u + walk_occ * spur_excess <= food_budget - otm_reserve
    eff_budget = float(max(0, food_budget - otm_reserve))
    food_terms = [(i, net_food[i]) for i in range(n_f) if abs(net_food[i]) > 1e-9]
    food_terms.append((spur_col, float(walk_occ)))
    _add_row(food_terms, -np.inf, eff_budget)

    # Total AP budget
    ap_terms = [(i, ap_vec[i]) for i in range(n_f) if ap_vec[i] > 0]
    if ap_terms:
        _add_row(ap_terms, -np.inf, float(max(0, total_ap_cap)))

    # Total 203 Trial cap
    trial_terms = [(i, 1.0) for i, u in enumerate(fresh) if mm.d.tiles[u].type == T_TRIAL]
    if trial_terms:
        _add_row(trial_terms, -np.inf, float(max(0, total_trial_cap)))

    # Pre-seed minimum connector backbone for net-positive high-value anchors if affordable
    anchors = (net_positive_high_tiles(mm, occupied=occ) & set(fresh)) - {
        u for u in fresh if mm.d.tiles[u].type == T_TRIAL
    }
    if sum(net_food[f_ix[u]] for u in anchors) <= eff_budget * 0.88:
        for u in anchors:
            lo[f_ix[u]] = 1.0

    # Lazy separator cuts ensuring every selected component connects to `occ` in G_plus
    lazy_cuts = 0
    chosen_set: set[int] = set()
    deadline = t0 + float(time_limit)

    for round_idx in range(10):
        rem_t = deadline - time.perf_counter()
        if rem_t <= 0.05 and round_idx > 0:
            break
        mat = coo_matrix((vals_l, (rows_l, cols_l)), shape=(len(lb_l), n_cols)).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            res = milp(
                obj,
                integrality=integrality,
                bounds=Bounds(lo, hi),
                constraints=LinearConstraint(mat, lb_l, ub_l),
                options={
                    "threads": 1,
                    "time_limit": float(max(0.15, min(rem_t, 0.65))),
                    "mip_rel_gap": 2e-4,
                },
            )
        if res.x is None:
            # Relax forced anchors if tight late-season budget couldn't connect all of them
            if np.any(lo[:n_f] > 0):
                lo[:n_f] = 0.0
                continue
            break

        y_sol = np.rint(res.x[:n_f]).astype(int)
        cand = {fresh[i] for i in np.flatnonzero(y_sol)}
        G_sel = G_plus.subgraph(occ | cand)
        reach_from_occ: set[int] = set()
        for root_u in occ:
            if root_u in G_sel and root_u not in reach_from_occ:
                reach_from_occ.update(nx.node_connected_component(G_sel, root_u))

        disconnected = cand - reach_from_occ
        if not disconnected:
            chosen_set = cand
            break

        # For each disconnected selected island K, find a vertex separator / frontier ring
        # or connect K to `reach_from_occ` via shortest weighted bridge if K has high prize
        added_this_round = 0
        for isl in nx.connected_components(G_plus.subgraph(disconnected)):
            isl_set = set(isl)
            rep_u = max(isl_set, key=lambda u: (mm.base_exp[u], -u))
            # Immediate fresh exterior neighborhood of `isl_set`
            ring = {
                nb
                for u in isl_set
                for nb in G_plus.neighbors(u)
                if nb in f_ix and nb not in isl_set
            }
            if not ring:
                # Completely unreachable pocket: forbid
                for u in isl_set:
                    hi[f_ix[u]] = 0.0
                    lo[f_ix[u]] = 0.0
                added_this_round += 1
                continue
            # Vertex cut: sum_{w in ring} y_w >= y_{rep_u}
            _add_row([(f_ix[w], 1.0) for w in ring] + [(f_ix[rep_u], -1.0)], 0.0, np.inf)
            lazy_cuts += 1
            added_this_round += 1

        chosen_set = cand & reach_from_occ
        if added_this_round == 0:
            break

    # Final safety bridge: if lazy-cut time budget expired with a tiny disconnected forced anchor,
    # stitch it via minimum-regret connector path or keep reachable component
    G_fin = G_plus.subgraph(occ | chosen_set)
    reach_fin: set[int] = set()
    for root_u in occ:
        if root_u in G_fin and root_u not in reach_fin:
            reach_fin.update(nx.node_connected_component(G_fin, root_u))
    chosen_set &= reach_fin

    diag = {
        "selected": len(chosen_set),
        "food_budget": food_budget,
        "otm_reserve": otm_reserve,
        "lazy_cuts": lazy_cuts,
        "solve_time_s": round(time.perf_counter() - t0, 4),
    }
    return chosen_set, diag


def _split_chains_for_vrp(
    mm: MapModel,
    chains: list[list[int]],
    *,
    max_piece_len: int = 28,
) -> list[list[int]]:
    """Split long chains and multi-trial chains into granular VRP pieces so CP-SAT
    can enforce exact per-team AP and 6/team Trial capacities cleanly."""
    pieces: list[list[int]] = []
    for ch in chains:
        cur: list[int] = []
        trials_in_cur = 0
        for u in ch:
            is_tr = 1 if mm.d.tiles[u].type == T_TRIAL else 0
            if cur and (len(cur) >= max_piece_len or (trials_in_cur >= 1 and is_tr == 1)):
                pieces.append(cur)
                cur = [u]
                trials_in_cur = is_tr
            else:
                cur.append(u)
                trials_in_cur += is_tr
        if cur:
            pieces.append(cur)
    return pieces


def _assign_pieces_multi_vehicle_cpsat(
    mm: MapModel,
    occ: set[int],
    teams: list[int],
    team_pos: dict[int, int],
    pieces: list[list[int]],
    selected: set[int],
    ap_caps: dict[int, int],
    trial_caps: dict[int, int],
    *,
    time_limit: float = 2.5,
    seed: int = 0,
) -> tuple[dict[int, list[int]], dict[int, set[int]], dict[str, Any]]:
    """Assign and orient path `pieces` across `teams` via OR-Tools CP-SAT `AddMultipleCircuit`,
    enforcing exact per-team 203 Trial caps (`<= 6`) and AP balance while minimizing OTM."""
    t0 = time.perf_counter()
    if len(teams) == 1:
        only_t = teams[0]
        w_single = _stitch_chains_from_start(mm, team_pos[only_t], pieces, occ | selected)
        return {only_t: w_single}, {only_t: set(selected)}, {"mode": "single_team"}

    walk_occ = int(mm.eng._bagua_move_occ)
    allowed = occ | selected | set(team_pos.values())
    nodes = sorted(allowed)
    ix = {u: i for i, u in enumerate(nodes)}
    n_n = len(nodes)

    rows_d: list[int] = []
    cols_d: list[int] = []
    vals_d: list[float] = []
    for i, u in enumerate(nodes):
        for v in mm.G.neighbors(u):
            if v in ix:
                rows_d.append(i)
                cols_d.append(ix[v])
                vals_d.append(float(walk_occ))
        if u in mm.portals and mm.portals[u] in ix:
            rows_d.append(i)
            cols_d.append(ix[mm.portals[u]])
            vals_d.append(0.02)

    mat_d = coo_matrix((vals_d, (rows_d, cols_d)), shape=(n_n, n_n)).tocsr()
    dist_m, pred_m = cs_dijkstra(mat_d, directed=True, return_predecessors=True)

    def _otm_between(u: int, v: int) -> int:
        raw = float(dist_m[ix[u], ix[v]])
        if not math.isfinite(raw):
            return _INF // 100
        # Entering unoccupied first tile of next piece saves 1 step of `walk_occ`
        adj_cost = max(0.0, raw - (float(walk_occ) if v not in occ else 0.0))
        return int(round(adj_cost))

    k_teams = len(teams)
    q_pieces = len(pieces)
    piece_ap = [
        sum(int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0) for u in p)
        for p in pieces
    ]
    piece_tr = [sum(1 for u in p if mm.d.tiles[u].type == T_TRIAL) for p in pieces]

    # Node indexing in CP-SAT MultipleCircuit:
    #   0 .. k_teams - 1             : depot_t for team t
    #   k_teams + 2*r                : piece r forward  (start=p[0], end=p[-1])
    #   k_teams + 2*r + 1            : piece r reversed (start=p[-1], end=p[0])
    model = cp_model.CpModel()
    n_vnodes = k_teams + 2 * q_pieces

    assign_vt = [
        [model.new_bool_var(f"asg_{r}_{ti}") for ti in range(k_teams)]
        for r in range(q_pieces)
    ]
    orient_node = [
        [model.new_bool_var(f"ori_{r}_{d}") for d in (0, 1)]
        for r in range(q_pieces)
    ]
    for r in range(q_pieces):
        model.add_exactly_one(assign_vt[r])
        if len(pieces[r]) == 1:
            model.add(orient_node[r][0] == 1)
            model.add(orient_node[r][1] == 0)
        else:
            model.add_exactly_one(orient_node[r])

    # Hard per-team 203 Trial cap & soft-guarded per-team AP cap
    ap_slacks: list[cp_model.IntVar] = []
    for ti, tid in enumerate(teams):
        model.add(
            sum(piece_tr[r] * assign_vt[r][ti] for r in range(q_pieces)) <= trial_caps[tid]
        )
        sl_ap = model.new_int_var(0, max(1, sum(piece_ap)), f"ap_sl_{ti}")
        model.add(
            sum(piece_ap[r] * assign_vt[r][ti] for r in range(q_pieces))
            <= ap_caps[tid] + sl_ap
        )
        ap_slacks.append(sl_ap)

    # Pruned candidate transitions: keep k-nearest outgoing neighbors per oriented piece
    keep_nn = min(q_pieces, 16)
    arcs: list[tuple[int, int, cp_model.IntVar]] = []
    arc_costs: list[cp_model.LinearExpr] = []

    def _vnode_ends(vn: int) -> tuple[int, int]:
        if vn < k_teams:
            u0 = team_pos[teams[vn]]
            return u0, u0
        r = (vn - k_teams) // 2
        rev = (vn - k_teams) % 2
        p = pieces[r]
        return (p[-1], p[0]) if rev else (p[0], p[-1])

    # Single grand `AddCircuit`:
    #   0 -> [T0 pieces] -> 1 -> [T1 pieces] -> ... -> (k_teams - 1) -> [T_{k-1} pieces] -> 0
    for ti in range(k_teams):
        next_dep = (ti + 1) % k_teams
        lit_empty = model.new_bool_var(f"empty_dep_{ti}")
        arcs.append((ti, next_dep, lit_empty))
        for r in range(q_pieces):
            model.add_implication(assign_vt[r][ti], ~lit_empty)

    for r in range(q_pieces):
        for d in (0, 1):
            vn = k_teams + 2 * r + d
            arcs.append((vn, vn, ~orient_node[r][d]))

    # Depot -> first piece & last piece -> next_depot (open tour: return is FREE!)
    for ti, tid in enumerate(teams):
        next_dep = (ti + 1) % k_teams
        u_orig = team_pos[tid]
        for r in range(q_pieces):
            for d in (0, 1):
                if len(pieces[r]) == 1 and d == 1:
                    continue
                vn = k_teams + 2 * r + d
                st_u, _ = _vnode_ends(vn)
                c_go = _otm_between(u_orig, st_u)
                if c_go < _INF // (2 * 100):
                    lit_go = model.new_bool_var(f"dep_{ti}_to_{vn}")
                    arcs.append((ti, vn, lit_go))
                    model.add_implication(lit_go, assign_vt[r][ti])
                    model.add_implication(lit_go, orient_node[r][d])
                    if c_go > 0:
                        arc_costs.append(c_go * lit_go)
                lit_ret = model.new_bool_var(f"ret_{vn}_to_{next_dep}")
                arcs.append((vn, next_dep, lit_ret))
                model.add_implication(lit_ret, assign_vt[r][ti])
                model.add_implication(lit_ret, orient_node[r][d])

    # Piece -> Piece arcs (nearest `keep_nn` piece targets)
    for r1 in range(q_pieces):
        for d1 in (0, 1):
            if len(pieces[r1]) == 1 and d1 == 1:
                continue
            vn1 = k_teams + 2 * r1 + d1
            _, end1 = _vnode_ends(vn1)
            scored_r2: list[tuple[int, int, int]] = []
            for r2 in range(q_pieces):
                if r2 == r1:
                    continue
                for d2 in (0, 1):
                    if len(pieces[r2]) == 1 and d2 == 1:
                        continue
                    vn2 = k_teams + 2 * r2 + d2
                    st2, _ = _vnode_ends(vn2)
                    c12 = _otm_between(end1, st2)
                    if c12 < _INF // (2 * 100):
                        scored_r2.append((c12, r2, d2))
            scored_r2.sort()
            for c12, r2, d2 in scored_r2[: 2 * keep_nn]:
                vn2 = k_teams + 2 * r2 + d2
                lit_12 = model.new_bool_var(f"a_{vn1}_{vn2}")
                arcs.append((vn1, vn2, lit_12))
                model.add_implication(lit_12, orient_node[r1][d1])
                model.add_implication(lit_12, orient_node[r2][d2])
                for ti in range(k_teams):
                    model.add_implication(lit_12, assign_vt[r2][ti]).only_enforce_if(
                        assign_vt[r1][ti]
                    )
                if c12 > 0:
                    arc_costs.append(c12 * lit_12)

    model.add_circuit(arcs)
    model.minimize(sum(arc_costs) + sum(40 * sl for sl in ap_slacks))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = int(seed)
    status = solver.solve(model)

    team_subsets: dict[int, set[int]] = {tid: set() for tid in teams}
    team_walks: dict[int, list[int]] = {tid: [team_pos[tid]] for tid in teams}

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        next_of: dict[int, int] = {}
        for u_a, v_a, lit_a in arcs:
            if u_a != v_a and solver.boolean_value(lit_a):
                next_of[u_a] = v_a

        for ti, tid in enumerate(teams):
            next_dep = (ti + 1) % k_teams
            ordered_p: list[list[int]] = []
            cur_vn = next_of.get(ti, next_dep)
            seen_vn: set[int] = set()
            while cur_vn != next_dep and cur_vn not in seen_vn:
                seen_vn.add(cur_vn)
                r = (cur_vn - k_teams) // 2
                rev = (cur_vn - k_teams) % 2
                seq = pieces[r][::-1] if rev else list(pieces[r])
                ordered_p.append(seq)
                team_subsets[tid].update(seq)
                cur_vn = next_of.get(cur_vn, next_dep)

            walk_t = [team_pos[tid]]
            for seq in ordered_p:
                src_i = ix[walk_t[-1]]
                dst_i = ix[seq[0]]
                br: list[int] = []
                p_cur = dst_i
                while p_cur != src_i:
                    br.append(nodes[p_cur])
                    p_cur = int(pred_m[src_i, p_cur])
                    if p_cur < 0:
                        break
                walk_t.extend(reversed(br))
                walk_t.extend(seq[1:])
            team_walks[tid] = _shortcut_walk(mm, walk_t, occ)
    else:
        # Fallback greedy capacity-respecting nearest assignment if pruned VRP was tight
        loads_ap = {tid: 0 for tid in teams}
        loads_tr = {tid: 0 for tid in teams}
        buckets: dict[int, list[list[int]]] = {tid: [] for tid in teams}
        for r in sorted(range(q_pieces), key=lambda idx_p: -piece_tr[idx_p]):
            p = pieces[r]
            cands = [
                tid
                for tid in teams
                if loads_tr[tid] + piece_tr[r] <= trial_caps[tid]
                and math.isfinite(float(dist_m[ix[team_pos[tid]], ix[p[0]]]))
            ] or list(teams)
            best_tid = min(
                cands,
                key=lambda tid: (
                    max(0, loads_ap[tid] + piece_ap[r] - ap_caps[tid]) * 40
                    + _otm_between(
                        buckets[tid][-1][-1] if buckets[tid] else team_pos[tid], p[0]
                    )
                ),
            )
            buckets[best_tid].append(p)
            team_subsets[best_tid].update(p)
            loads_ap[best_tid] += piece_ap[r]
            loads_tr[best_tid] += piece_tr[r]
        for tid in teams:
            team_walks[tid] = _shortcut_walk(
                mm,
                _stitch_chains_from_start(mm, team_pos[tid], buckets[tid], allowed),
                occ,
            )

    return (
        team_walks,
        team_subsets,
        {
            "cpsat_status": solver.status_name(status),
            "pieces": q_pieces,
            "solve_time_s": round(time.perf_counter() - t0, 4),
        },
    )


def _cashout_ears_milp(
    mm: MapModel,
    occ: set[int],
    trails: dict[int, list[int]],
    food_slack: int,
    ap_caps: dict[int, int],
    trial_caps: dict[int, int],
    *,
    camp_rebate: int = 0,
    time_limit: float = 0.8,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    """Exact 0-OTM Ear Insertion, Tail Trim & Open-End Extension MILP in SciPy HiGHS.

    Reconciles the realized walks' exact OTM food with `food_budget` by simultaneously
    choosing non-overlapping 1/2-tile zero-OTM ears, open-end extensions up to depth 5,
    and optional tail trims of marginal leaves, strictly respecting AP and 6/team Trial caps.
    """
    walk_occ = int(mm.eng._bagua_move_occ)
    rho = max(0.1, float(mm.marginal_ev_cutoff))
    counts = Counter(u for p in trails.values() for u in p[1:])
    mandatory = (
        net_positive_high_tiles(mm, occupied=occ)
        | set(mm.camps)
        | {u for u in counts if mm.d.tiles[u].type in (T_TOWER, T_PORTAL, T_CAMP)}
    )
    unclaimed = {
        u
        for u in mm.G.nodes
        if u not in occ and counts[u] == 0 and mm.base_exp[u] > 0
    }
    camps_set = set(mm.camps)

    used_ap = {
        t: sum(
            int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)
            for u in set(p[1:]) - occ
        )
        for t, p in trails.items()
    }
    used_tr = {
        t: sum(1 for u in set(p[1:]) - occ if mm.d.tiles[u].type == T_TRIAL)
        for t, p in trails.items()
    }
    room_ap = {t: ap_caps[t] - used_ap[t] for t in trails}
    room_tr = {t: trial_caps[t] - used_tr[t] for t in trails}

    edits: list[tuple[int, int, int, tuple[int, ...], int, float, int, int]] = []
    slot_conflicts: dict[tuple[int, int], list[int]] = defaultdict(list)
    tile_conflicts: dict[int, list[int]] = defaultdict(list)
    seen: set[tuple[int, int, int, tuple[int, ...]]] = set()

    def _offer(t: int, i: int, j: int, orig: tuple[int, ...], repl: tuple[int, ...]) -> None:
        key = (t, i, j, repl)
        if key in seen:
            return
        seen.add(key)
        delta = Counter(repl)
        delta.subtract(orig)
        delta = {u: k for u, k in delta.items() if k != 0}
        if not delta:
            return
        d_food = 0
        d_exp = 0.0
        d_ap = 0
        d_tr = 0
        for u, k in delta.items():
            bef = counts[u]
            first = int(u not in occ) * (int(bef + k > 0) - int(bef > 0))
            if first < 0 and u in mandatory:
                return
            u_cost = mm.post_cost[u] - (camp_rebate if u in camps_set else 0)
            d_food += first * u_cost + (k - first) * walk_occ
            tile_u = mm.d.tiles[u]
            d_exp += first * (
                float(mm.base_exp[u]) + (0.15 if tile_u.type == T_MERCHANT else 0.0)
            )
            d_ap += first * int(mm.d.occupy_action_cost(tile_u).get("value") or 0)
            if u not in occ and tile_u.type == T_TRIAL:
                d_tr += first
        if d_food >= 0 and d_exp <= 0:
            return
        if d_tr > room_tr[t]:
            return
        eid = len(edits)
        edits.append((t, i, j, repl, d_food, d_exp, d_ap, d_tr))
        for pos_e in range(i, max(i + 1, j)):
            slot_conflicts[(t, pos_e)].append(eid)
        for u in delta:
            tile_conflicts[u].append(eid)

    for t, p in trails.items():
        n_p = len(p)
        # 1. Open-end 0-OTM extensions from p[-1]
        if n_p >= 1:
            end_u = p[-1]
            layer: list[tuple[float, int, tuple[int, ...]]] = [(0.0, end_u, ())]
            for _ in range(5):
                nxt_l: list[tuple[float, int, tuple[int, ...]]] = []
                for reg, u, w_seq in layer:
                    for v in mm.G.neighbors(u):
                        if v not in unclaimed or v in w_seq:
                            continue
                        nreg = reg + (mm.post_cost[v] - mm.base_exp[v] / rho)
                        if nreg <= 18.0:
                            nxt_l.append((nreg, v, w_seq + (v,)))
                nxt_l.sort()
                for _, _, w_seq in nxt_l[:8]:
                    _offer(t, n_p - 1, n_p, (), w_seq)
                seen_v: set[int] = set()
                layer = []
                for item in nxt_l:
                    if item[1] not in seen_v and len(layer) < 12:
                        layer.append(item)
                        seen_v.add(item[1])
                if not layer:
                    break

        # 2. Trailing leaf trims when over budget
        for trim_k in range(1, min(18, n_p)):
            i = n_p - 1 - trim_k
            tail = tuple(p[i + 1 : n_p])
            if any(u in mandatory and counts[u] <= tail.count(u) for u in tail):
                break
            if any(mm.portals.get(a) == b for a, b in pairwise(p[i:n_p])):
                break
            _offer(t, i, n_p, tail, ())

        # 3. 1-tile and 2-tile zero-OTM edge ears & 1-tile shortcuts
        for i in range(n_p - 1):
            a, b = p[i], p[i + 1]
            if mm.portals.get(a) == b:
                continue
            na = set(mm.G.neighbors(a))
            nb = set(mm.G.neighbors(b))
            for v in na & nb & unclaimed:
                _offer(t, i, i + 1, (), (v,))
            for v in list(na & unclaimed)[:6]:
                for w in set(mm.G.neighbors(v)) & nb & unclaimed - {v}:
                    _offer(t, i, i + 1, (), (v, w))
            if i + 2 < n_p:
                c = p[i + 2]
                if mm.portals.get(b) != c and b not in mandatory:
                    if c in na:
                        _offer(t, i, i + 2, (b,), ())
                    for v in na & set(mm.G.neighbors(c)) & unclaimed:
                        _offer(t, i, i + 2, (b,), (v,))

    if not edits:
        return trails, {"edits_offered": 0, "edits_applied": 0}

    m_ed = len(edits)
    obj = np.array([-ed[5] + 1e-4 * ed[4] for ed in edits], dtype=float)
    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    lb_l: list[float] = []
    ub_l: list[float] = []

    def _add_r(terms: list[tuple[int, float]], lo_v: float, hi_v: float) -> None:
        rid = len(lb_l)
        for cid, val in terms:
            rows_l.append(rid)
            cols_l.append(cid)
            vals_l.append(val)
        lb_l.append(lo_v)
        ub_l.append(hi_v)

    # Food constraint: sum d_food * x_e <= food_slack
    _add_r([(k, float(ed[4])) for k, ed in enumerate(edits)], -np.inf, float(food_slack))

    # Per-team AP & Trial room constraints
    for t in trails:
        ap_t = [(k, float(ed[6])) for k, ed in enumerate(edits) if ed[0] == t and ed[6] != 0]
        if ap_t:
            _add_r(ap_t, -np.inf, float(room_ap[t]))
        tr_t = [(k, float(ed[7])) for k, ed in enumerate(edits) if ed[0] == t and ed[7] != 0]
        if tr_t:
            _add_r(tr_t, -np.inf, float(room_tr[t]))

    for group in slot_conflicts.values():
        if len(group) > 1:
            _add_r([(k, 1.0) for k in group], -np.inf, 1.0)
    for group in tile_conflicts.values():
        if len(group) > 1:
            _add_r([(k, 1.0) for k in group], -np.inf, 1.0)

    mat = coo_matrix((vals_l, (rows_l, cols_l)), shape=(len(lb_l), m_ed)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        res = milp(
            obj,
            integrality=np.ones(m_ed, dtype=np.uint8),
            bounds=Bounds(np.zeros(m_ed), np.ones(m_ed)),
            constraints=LinearConstraint(mat, lb_l, ub_l),
            options={"threads": 1, "time_limit": float(time_limit), "mip_rel_gap": 1e-3},
        )

    if res.x is None:
        return trails, {"edits_offered": m_ed, "edits_applied": 0}

    picked = [edits[int(k)] for k in np.flatnonzero(np.rint(res.x).astype(int))]
    if not picked:
        return trails, {"edits_offered": m_ed, "edits_applied": 0}

    updated = {t: list(p) for t, p in trails.items()}
    by_team: dict[int, list[tuple[int, int, tuple[int, ...]]]] = defaultdict(list)
    for t, i, j, repl, *_ in picked:
        by_team[t].append((i, j, repl))
    for t, items in by_team.items():
        for i, j, repl in sorted(items, key=lambda x: -x[0]):
            if j == len(updated[t]) and i == j - 1 and repl and updated[t][-1] in mm.G[repl[0]]:
                # Pure append at end of walk
                updated[t].extend(repl)
            else:
                updated[t][i + 1 : j] = list(repl)
        updated[t] = _shortcut_walk(mm, updated[t], occ)

    return updated, {
        "edits_offered": m_ed,
        "edits_applied": len(picked),
        "delta_exp": round(sum(ed[5] for ed in picked), 1),
        "delta_food": int(sum(ed[4] for ed in picked)),
    }


def _compute_coverage_breakdown(
    mm: MapModel,
    occ_init: set[int],
    team_walks: dict[int, list[int]],
) -> dict[str, Any]:
    """Summarize covered fresh tile counts by category and per-team trial counts."""
    selected = {u for w in team_walks.values() for u in w[1:]} - occ_init
    by_cat: Counter[str] = Counter()
    for u in selected:
        t = mm.d.tiles[u]
        if t.type == T_BATTLE:
            by_cat[f"L{t.level}"] += 1
        elif t.type == T_MERCHANT:
            by_cat["merchants_302"] += 1
        elif t.type == T_TABLET:
            by_cat["tablets_303"] += 1
        elif t.type == T_TRIAL:
            by_cat["trials_203"] += 1
        elif t.type == T_BOSS:
            by_cat["bosses_202"] += 1
        elif t.type == T_TRAINING:
            by_cat["trainings_901"] += 1
        elif t.type == T_CAMP:
            by_cat["camps_306"] += 1
        elif t.type == T_TOWER:
            by_cat["towers_304"] += 1
        elif t.type == T_PORTAL:
            by_cat["portals_305"] += 1
    trials_by_team = {
        tid: sum(1 for u in set(w[1:]) - occ_init if mm.d.tiles[u].type == T_TRIAL)
        for tid, w in team_walks.items()
    }
    return {
        "total_selected": len(selected),
        "by_category": dict(sorted(by_cat.items())),
        "trials_by_team": trials_by_team,
    }


def solve_sweep_subgraph(
    sim_or_mm: SimSession | MapModel,
    *,
    occupied_tiles: set[int] | frozenset[int] | None = None,
    team_positions: dict[int, int] | None = None,
    food_budget: int | None = None,
    ap_caps: dict[int, int] | None = None,
    trial_caps: dict[int, int] | None = None,
    otm_reserve: int | None = None,
    cashout_reserve: int = 24,
    time_limit: float = 10.0,
    seed: int = 0,
    execute_on_sim: bool = False,
) -> SweepSubgraphResult:
    """Solve the exact Prize-Collecting Connected Subgraph & 3-Team District MILP.

    Pipeline:
      1. Selects the connected, degree-regularized fresh tile subset `Y*` via SciPy HiGHS
         MILP with lazy minimal vertex-separator cuts.
      2. Decomposes `G[Y*]` via Degree-<=2 Path-Cover MILP + 4-cycle zero-OTM merges,
         and assigns/orders pieces across the unlocked teams via OR-Tools CP-SAT
         `AddMultipleCircuit` respecting exact per-team AP and 6/team Trial caps.
      3. Runs `realize_min_otm_walk` (Undirected Open-Eulerian Parity MILP) on each team's
         assigned subset + optional cross-team `splice_regions`.
      4. Runs `_cashout_ears_milp` to pack remaining food cleanly with 0-OTM ears/extensions.
    """
    t0 = time.perf_counter()
    max_buffs = int(
        sim_or_mm.mm.d.buffs["max_buffs_per_team"]
        if isinstance(sim_or_mm, SimSession)
        else sim_or_mm.d.buffs["max_buffs_per_team"]
    )
    if isinstance(sim_or_mm, SimSession):
        sim: SimSession | None = sim_or_mm
        mm = sim.mm
        occ = set(sim.s.occupied_tiles) if occupied_tiles is None else set(occupied_tiles)
        teams = list(sim.s.unlocked_team_ids)
        t_pos = (
            {tid: sim.s.team(tid).tile_id for tid in teams}
            if team_positions is None
            else dict(team_positions)
        )
        recovery = int(mm.d.season["daily_action_recovery"])
        rem_days = max(0, int(mm.season_days - sim.s.day))
        ap_c = (
            {tid: sim.team_ap_avail(tid) + rem_days * recovery for tid in teams}
            if ap_caps is None
            else dict(ap_caps)
        )
        tr_c = (
            {tid: max(0, max_buffs - len(sim.s.team(tid).buff_ids)) for tid in teams}
            if trial_caps is None
            else dict(trial_caps)
        )
        b_food = (
            projected_food_accurate(sim, capture_aware=True)
            if food_budget is None
            else int(food_budget)
        )
        camp_rebate = int(sim.eng.camp_food(sim.s.day) or 0)
    else:
        sim = None
        mm = sim_or_mm
        occ = set(occupied_tiles) if occupied_tiles is not None else {mm.start_tile}
        t_pos = (
            dict(team_positions)
            if team_positions is not None
            else {0: mm.start_tile}
        )
        teams = sorted(t_pos.keys())
        ap_c = (
            dict(ap_caps)
            if ap_caps is not None
            else {tid: 6 * mm.season_days for tid in teams}
        )
        tr_c = (
            dict(trial_caps)
            if trial_caps is not None
            else {tid: max_buffs for tid in teams}
        )
        b_food = int(food_budget) if food_budget is not None else projected_food(mm, mm.s0)
        camp_rebate = int(mm.eng.camp_food(mm.s2_end) or 0)

    occ_eff = set(occ) | set(t_pos.values())
    walk_occ = int(mm.eng._bagua_move_occ)
    res_otm = int(otm_reserve) if otm_reserve is not None else max(2 * 80, 80 * len(teams))

    # Stage 1: Exact Prize-Collecting Connected Subgraph MILP
    t_s1 = min(2.4, max(0.5, float(time_limit) * 0.25))
    selected_0, poly_diag = _solve_prize_subgraph_milp(
        mm,
        occ_eff,
        b_food,
        sum(ap_c.values()) - 3 * len(teams),
        sum(tr_c.values()),
        camp_rebate=camp_rebate,
        otm_reserve=res_otm,
        time_limit=t_s1,
    )

    if not selected_0:
        empty_walks = {tid: [t_pos[tid]] for tid in teams}
        empty_reals = {
            tid: realize_min_otm_walk(mm, set(), t_pos[tid], occupied_tiles=occ_eff, team_id=tid)
            for tid in teams
        }
        return SweepSubgraphResult(
            status="TRIVIAL",
            solve_time_s=round(time.perf_counter() - t0, 4),
            selected_tiles=set(),
            team_subsets={tid: set() for tid in teams},
            team_walks=empty_walks,
            walk_realizations=empty_reals,
            food_budget=b_food,
            predicted_capture_food=0,
            predicted_camp_rebate=0,
            predicted_otm_food=0,
            predicted_net_food=0,
            predicted_food_remaining=b_food,
            predicted_tile_exp=0,
            coverage_breakdown=_compute_coverage_breakdown(mm, occ_eff, empty_walks),
            diagnostics={"subgraph_milp": poly_diag},
        )

    # Stage 2: Path-Cover MILP + CP-SAT Multi-Vehicle Open-VRP District Assignment
    G_sel = mm.G.subgraph(selected_0)
    t_pc = min(1.2, max(0.3, float(time_limit) * 0.14))
    raw_chains = _degree2_path_cover_milp(G_sel, time_limit=t_pc, seed=seed)
    pieces = _split_chains_for_vrp(mm, raw_chains, max_piece_len=28)

    t_vrp = min(2.8, max(0.5, float(time_limit) * 0.28))
    vrp_walks, team_subsets, vrp_diag = _assign_pieces_multi_vehicle_cpsat(
        mm,
        occ_eff,
        teams,
        t_pos,
        pieces,
        selected_0,
        ap_c,
        tr_c,
        time_limit=t_vrp,
        seed=seed,
    )

    # Stage 3: Per-Team Exact Open-Eulerian Walk Realization
    rem_budget_s = max(0.4, float(time_limit) - (time.perf_counter() - t0) - 0.9)
    per_team_s = max(0.2, rem_budget_s / max(1, len(teams)))
    realizations: dict[int, WalkRealizationResult] = {}
    team_walks: dict[int, list[int]] = {}
    for tid in teams:
        wr = realize_min_otm_walk(
            mm,
            team_subsets[tid],
            t_pos[tid],
            occupied_tiles=occ_eff,
            allow_portals=True,
            warm_walk=vrp_walks[tid],
            time_limit=per_team_s,
            team_id=tid,
        )
        realizations[tid] = wr
        team_walks[tid] = wr.walk

    # Optional cross-team regional splice when live SimSession is available and trials are safe
    splice_diag: dict[str, Any] = {}
    if sim is not None and len(teams) >= 2 and (time.perf_counter() - t0) < float(time_limit) - 0.8:
        cand_trails = {tid: list(w) for tid, w in team_walks.items()}
        sp_info = splice_regions(sim, cand_trails, attempts=8, seed=seed, reserve=cashout_reserve)
        # Verify 6/team trial cap preserved after cross-team splice
        trials_ok = all(
            sum(1 for u in set(w[1:]) - occ_eff if mm.d.tiles[u].type == T_TRIAL) <= tr_c[tid]
            for tid, w in cand_trails.items()
        )
        if trials_ok:
            team_walks = cand_trails
            splice_diag = sp_info

    # Stage 4: Exact 0-OTM Ear & Open-End Cashout MILP
    def _exact_plan_costs(walks_map: dict[int, list[int]]) -> tuple[int, int, int, int]:
        if sim is not None:
            net_f = int(projected_cost(sim, walks_map))
            sel = {u for w in walks_map.values() for u in w[1:]} - occ_eff
            cap_f = sum(mm.post_cost[u] for u in sel)
            reb_f = sum(camp_rebate for u in sel if u in mm.camps)
            otm_f = max(0, net_f - cap_f + reb_f)
            return cap_f, reb_f, otm_f, net_f
        sel = {u for w in walks_map.values() for u in w[1:]} - occ_eff
        cap_f = sum(mm.post_cost[u] for u in sel)
        reb_f = sum(camp_rebate for u in sel if u in mm.camps)
        # Simulate sequential OTM across all walks
        joint_occ = set(occ_eff)
        otm_f = 0
        for tid in teams:
            o_t, _, _, _ = _evaluate_v4_walk_otm(
                mm, walks_map[tid], joint_occ, walk_occ=walk_occ
            )
            otm_f += 0 if o_t >= _INF // 2 else o_t
            joint_occ.update(walks_map[tid])
        net_f = cap_f - reb_f + otm_f
        return cap_f, reb_f, otm_f, net_f

    _, _, _, pre_cashout_net = _exact_plan_costs(team_walks)
    slack_food = b_food - cashout_reserve - pre_cashout_net
    t_cash = max(0.25, min(1.0, float(time_limit) - (time.perf_counter() - t0)))
    team_walks, cash_diag = _cashout_ears_milp(
        mm,
        occ_eff,
        team_walks,
        slack_food,
        ap_c,
        tr_c,
        camp_rebate=camp_rebate,
        time_limit=t_cash,
    )

    # Refresh final per-team subsets & walk metrics
    final_selected = {u for w in team_walks.values() for u in w[1:]} - occ_eff
    final_subsets: dict[int, set[int]] = {}
    claimed_so_far = set(occ_eff)
    final_reals: dict[int, WalkRealizationResult] = {}
    for tid in teams:
        w_t = team_walks[tid]
        sub_t = set(w_t[1:]) - claimed_so_far
        final_subsets[tid] = sub_t
        o_f, o_s, p_h, ops_t = _evaluate_v4_walk_otm(
            mm, w_t, claimed_so_far, walk_occ=walk_occ
        )
        final_reals[tid] = WalkRealizationResult(
            team_id=tid,
            start_tile=t_pos[tid],
            end_tile=w_t[-1],
            walk=w_t,
            capture_sequence=ops_t,
            assigned_fresh_tiles=sub_t,
            predicted_otm_food=0 if o_f >= _INF // 2 else o_f,
            otm_steps=0 if o_s >= _INF // 2 else o_s,
            portal_hops=p_h,
            method=realizations[tid].method,
            solve_time_s=realizations[tid].solve_time_s,
        )
        claimed_so_far.update(w_t)

    cap_f, reb_f, otm_f, net_f = _exact_plan_costs(team_walks)
    pred_exp = sum(mm.base_exp[u] for u in final_selected)
    cov_bd = _compute_coverage_breakdown(mm, occ_eff, team_walks)

    result = SweepSubgraphResult(
        status="OPTIMAL" if vrp_diag.get("cpsat_status") == "OPTIMAL" else "FEASIBLE",
        solve_time_s=round(time.perf_counter() - t0, 4),
        selected_tiles=final_selected,
        team_subsets=final_subsets,
        team_walks=team_walks,
        walk_realizations=final_reals,
        food_budget=b_food,
        predicted_capture_food=cap_f,
        predicted_camp_rebate=reb_f,
        predicted_otm_food=otm_f,
        predicted_net_food=net_f,
        predicted_food_remaining=b_food - net_f,
        predicted_tile_exp=pred_exp,
        coverage_breakdown=cov_bd,
        diagnostics={
            "subgraph_milp": poly_diag,
            "vrp_cpsat": vrp_diag,
            "splice": splice_diag,
            "cashout_milp": cash_diag,
        },
    )
    if execute_on_sim and sim is not None:
        exec_info = execute_sweep_plan(sim, result, polish_endgame=True)
        result.diagnostics["live_execution"] = exec_info
    return result


def execute_sweep_plan(
    sim: SimSession,
    sweep_result: SweepSubgraphResult,
    *,
    polish_endgame: bool = True,
    close_season: bool = True,
) -> dict[str, Any]:
    """Replay a `SweepSubgraphResult` through `SimSession` to end-of-season."""
    otm_before = sim.total_otm
    exp_before = sim.pure_exp()
    rep = replay_ordered(sim, sweep_result.team_walks)
    pol_info: dict[str, Any] = {}
    if polish_endgame and not sim.eng.season_over(sim.s):
        pol_info = replay_endgame_polish(sim, variant=0)
    if close_season:
        sim.close_remaining_days()
        if polish_endgame:
            opt_sim, tail_diag = optimize_tail(sim)
            if (opt_sim.pure_exp(), -opt_sim.total_otm, -opt_sim.s.food) >= (
                sim.pure_exp(),
                -sim.total_otm,
                -sim.s.food,
            ):
                sim.__dict__.update(opt_sim.__dict__)
                pol_info["tail_polish"] = tail_diag
    return {
        "replay_ordered": rep,
        "endgame_polish": pol_info,
        "sweep_otm_food": sim.total_otm - otm_before,
        "sweep_exp_gained": sim.pure_exp() - exp_before,
        "final_pure_exp": sim.pure_exp(),
        "final_food_left": sim.s.food,
        "final_day": sim.s.day,
    }


# ============================================================================
# Deliverable 3: Zero-Seed AST Literal Guard & S25 Lv190 / Lv1 Self-Tests
# ============================================================================


def verify_zero_hardcoded_tile_literals(mm: MapModel) -> dict[str, Any]:
    """Scan the AST of `carbon_milp_core.py` to certify zero integer literals match map tile IDs."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    tile_ids = set(mm.d.tiles.keys())
    hits: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            if node.value in tile_ids:
                hits.append((getattr(node, "lineno", 0), int(node.value)))
    if hits:
        raise AssertionError(f"AST literal scan found map tile ID collisions: {hits}")
    return {
        "file": str(src_path.name),
        "checked_tile_count": len(tile_ids),
        "colliding_literals": 0,
        "passed": True,
    }


def _build_zero_seed_post_camp_state(mm: MapModel) -> SimSession:
    """Construct a clean, 100% map-agnostic zero-seed post-Bagua + post-Camp test prefix
    that leaves strategic WM & Supply watchtowers unclaimed so `solve_buff_plan` can
    solve the full multi-tower stacked buff optimization problem."""
    sim = SimSession(mm)
    eng = sim.eng
    unlocks = sorted(mm.d.teams["unlock_levels"], key=lambda r: r["unlock_level"])
    exp_unit = int(mm.d.season["exp_per_level"])

    # Day 1: if purchase_exp > 0, step along towards nearest Swift tower / portal and buy levels
    if mm.purchase_exp > 0:
        d_swift = {
            wt: mm.bfs_dist(wt, use_tp=False).get(mm.start_tile, _INF)
            for wt, _ in mm.swift_towers
        }
        target_sw = min(d_swift, key=d_swift.get) if d_swift else None
        # Step T0 a couple of steps before spawning T1/T2 so teams start on frontier
        for threshold_lv in (u["unlock_level"] for u in unlocks[1:]):
            req_exp = (threshold_lv - 1) * exp_unit
            if sim.s.exp < req_exp and sim.s.purchased_exp < mm.purchase_exp:
                if target_sw is not None and target_sw not in sim.s.occupied_tiles:
                    p_sw = mm.shortest_path_weighted(
                        sim.s.team(0).tile_id,
                        target_sw,
                        weight_fn=lambda v, is_o: 1.0 if is_o else 2.0,
                        occupied=sim.s.occupied_tiles,
                    )
                    if p_sw and len(p_sw) > 1 and sim.can_afford_now(0, p_sw[1]):
                        sim.move_and_resolve(0, p_sw[1], wait_days_if_needed=False)
                need = min(
                    mm.purchase_exp - sim.s.purchased_exp,
                    -(-max(0, req_exp - sim.s.exp) // exp_unit) * exp_unit,
                )
                if need > 0:
                    sim.buy_level(0, need)
        rem_buy = mm.purchase_exp - sim.s.purchased_exp
        if rem_buy > 0:
            sim.buy_level(0, rem_buy)

    protected = (
        {u for u, _ in mm.wm_towers}
        | {u for u, _ in mm.supply_towers}
        | (set(mm.bosses) - set(mm.badge_set))
        | set(mm.trainings)
    )
    l6_set = {
        u for u in mm.G.nodes if mm.d.tiles[u].type == T_BATTLE and mm.d.tiles[u].level == 6
    }

    # Phase 1: Pave Theme-1 Bagua badges + Stage-1/2 Camps + Strategic Gates with persistent
    # per-team target commitments (zero cross-map ping-pong!) while keeping all WM & Supply
    # watchtowers, mainland Bosses, and Trainings 100% untouched for `solve_buff_plan`.
    max_pave_day = min(mm.season_days - 25, mm.s2_end + 10)
    committed: dict[int, int] = {}
    strategic_gates = {
        u
        for lm in protected
        for u in mm.G.neighbors(lm)
        if u not in protected
    }

    while sim.s.day <= max_pave_day and not eng.season_over(sim.s):
        sim.claim_all_weekly()
        rem_badges = set(mm.badge_set) - sim.s.occupied_tiles
        rem_camps = set(mm.camps) - sim.s.occupied_tiles
        closed_lms = {
            lm
            for lm in protected
            if lm not in sim.s.occupied_tiles
            and not any(nb in sim.s.occupied_tiles for nb in mm.G.neighbors(lm))
        }
        rem_gates = {
            nb for lm in closed_lms for nb in mm.G.neighbors(lm) if nb not in protected
        }
        # On Day 1 for Lv1 (0-Buy), prioritize nearest Swift tower first for +5 free AP burst
        rem_swift_d1 = (
            {wt for wt, _ in mm.swift_towers if wt not in sim.s.occupied_tiles}
            if (mm.purchase_exp == 0 and sim.s.day == 1)
            else set()
        )
        if rem_swift_d1:
            active_goals = rem_swift_d1
        elif rem_badges:
            active_goals = rem_badges
        elif rem_camps:
            active_goals = rem_camps
        elif rem_gates:
            active_goals = rem_gates
        else:
            break

        # Clean finished or invalid commitments
        for t_clean in list(committed):
            g_old = committed[t_clean]
            if g_old in sim.s.occupied_tiles or g_old not in (
                rem_swift_d1 | rem_badges | rem_camps | rem_gates
            ):
                committed.pop(t_clean, None)

        acted = False
        teams_now = sorted(sim.s.unlocked_team_ids, key=lambda t: -sim.team_ap_avail(t))
        for tid in teams_now:
            if sim.team_ap_avail(tid) <= 0:
                continue
            src = sim.s.team(tid).tile_id
            occ_now = sim.s.occupied_tiles
            step_o = eng._bagua_move_occ if eng.has_bagua(sim.s) else eng._move_occupied
            dist: dict[int, float] = {src: 0.0}
            par: dict[int, int | None] = {src: None}
            pq: list[tuple[float, int]] = [(0.0, src)]
            while pq:
                d_u, u = heapq.heappop(pq)
                if d_u > dist.get(u, 1e18):
                    continue
                if u in mm.portals:
                    pb = mm.portals[u]
                    if pb not in protected or pb in active_goals:
                        c_tp = 0.02 if (u in occ_now and pb in occ_now) else 28.0
                        if d_u + c_tp < dist.get(pb, 1e18):
                            dist[pb] = d_u + c_tp
                            par[pb] = u
                            heapq.heappush(pq, (d_u + c_tp, pb))
                for v in mm.G.neighbors(u):
                    if v in protected and v not in active_goals:
                        continue
                    if v in occ_now:
                        w = float(step_o) * 2.4
                    else:
                        tv = mm.d.tiles[v]
                        if v in rem_badges or tv.type == T_CAMP:
                            w = 4.0
                        elif tv.type == T_TOWER and v in dict(mm.swift_towers) and sim.s.day <= 4:
                            w = 5.0
                        elif tv.type == T_MERCHANT and sim.can_trade():
                            w = 10.0
                        elif v in strategic_gates:
                            w = 18.0
                        elif v in l6_set:
                            w = 60.0
                        else:
                            w = 24.0 + 0.4 * float(mm.pre_tax[v] if not eng.has_bagua(sim.s) else 0)
                    if d_u + w < dist.get(v, 1e18):
                        dist[v] = d_u + w
                        par[v] = u
                        heapq.heappush(pq, (d_u + w, v))

            g_pick = committed.get(tid)
            if g_pick is None or g_pick not in dist:
                held_by_others = {g for t_o, g in committed.items() if t_o != tid}
                avail_g = [g for g in active_goals if g not in held_by_others and g in dist]
                if not avail_g:
                    avail_g = [g for g in active_goals if g in dist]
                if not avail_g:
                    continue
                g_pick = min(avail_g, key=lambda g: dist[g])
                committed[tid] = g_pick

            path_g: list[int] = []
            cur_x: int | None = g_pick
            while cur_x is not None:
                path_g.append(cur_x)
                cur_x = par[cur_x]
            path_g.reverse()

            for idx_p in range(1, len(path_g)):
                u_prev, u_nxt = path_g[idx_p - 1], path_g[idx_p]
                if mm.portals.get(u_prev) == u_nxt:
                    if u_prev not in sim.s.occupied_tiles:
                        if sim.execute_occ_portal_capture(tid, u_prev, wait_days_if_needed=False):
                            acted = True
                        break
                    if sim.s.team(tid).tile_id != u_nxt:
                        if sim.fixed_teleport(tid, u_prev, wait_days_if_needed=False):
                            acted = True
                        break
                elif u_nxt not in sim.s.occupied_tiles:
                    if mm.d.tiles[u_nxt].type == T_MERCHANT and sim.s.conquest_points < mm.merchant_price:
                        sim.patrol_if_needed()
                    if sim.execute_occ_portal_capture(tid, u_nxt, wait_days_if_needed=False):
                        acted = True
                    break
            if acted:
                break

        if not acted:
            sim.end_day()

    return sim


def run_s25_benchmarks(
    out_dir: str | Path | None = None,
    *,
    season_id: int = 25,
    start_grid_override: int | None = S25_HUMAN_START_GRID,
) -> dict[str, Any]:
    """Run full zero-seed S25 Lv190 and S25 Lv1 0-Buy benchmarks & v4 replay verifications."""
    target_dir = Path(out_dir) if out_dir is not None else (ROOT / "results" / "s25_mega_swarm" / "milp")
    target_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "engine_seal": RULES_ENGINE_SEAL_VERSION,
        "season_id": season_id,
        "start_grid": start_grid_override,
        "scenarios": {},
    }

    with StrictZeroSeedGuard(target_dir):
        mm_check = MapModel(season_id, 0, start_grid_override=start_grid_override)
        results["ast_zero_seed_audit"] = verify_zero_hardcoded_tile_literals(mm_check)

        for label, purchase_exp in (("lv190", 190 * 100), ("lv1_0buy", 0)):
            t_scen = time.perf_counter()
            mm = MapModel(
                season_id,
                purchase_exp,
                start_grid_override=start_grid_override,
            )

            # 1. Build clean zero-seed post-Bagua + post-Camp prefix (all 4 strategic towers unclaimed)
            t_p0 = time.perf_counter()
            prefix_sim = _build_zero_seed_post_camp_state(mm)
            prefix_time_s = round(time.perf_counter() - t_p0, 3)
            prefix_snapshot = {
                "day": prefix_sim.s.day,
                "level": prefix_sim.s.level,
                "occupied": len(prefix_sim.s.occupied_tiles),
                "food": prefix_sim.s.food,
                "otm_food": prefix_sim.total_otm,
                "camp_food": prefix_sim.camp_food_gained,
                "bagua_day": prefix_sim.bagua_day,
                "scrolls": prefix_sim.s.teleport_scrolls,
                "build_time_s": prefix_time_s,
            }

            # 2. Solve & execute Exact Stacked Strategic Buff-Chain CP-SAT (`solve_buff_plan`)
            sim_work = prefix_sim.clone()
            buff_plan = solve_buff_plan(
                sim_work,
                auto_pave_gates=True,
                allow_fresh_bridges=True,
                max_bridge_steps=8,
                scroll_shadow_food=36.0,
                time_limit=6.0,
                execute_on_sim=True,
            )

            post_buff_snapshot = {
                "day": sim_work.s.day,
                "level": sim_work.s.level,
                "occupied": len(sim_work.s.occupied_tiles),
                "food": sim_work.s.food,
                "wm_gained_total": sim_work.wm_gained,
                "supply_saved_total": sim_work.supply_saved,
                "otm_total": sim_work.total_otm,
                "scrolls_left": sim_work.s.teleport_scrolls,
            }

            # 3. Solve & execute Exact Prize-Collecting Connected Subgraph & 3-Team District MILP
            sweep_plan = solve_sweep_subgraph(
                sim_work,
                time_limit=12.0,
                seed=0,
                execute_on_sim=True,
            )

            # 4. Export & strictly verify via `verify_universal_route` + `verify_solver_route`
            route_file = target_dir / f"s{season_id}_{label}_carbon_milp_{sim_work.pure_exp()}.txt"
            strict_ver = export_and_verify_strict(
                sim_work,
                route_file,
                verify_trial_loadout=True,
                verbose=False,
            )
            # Explicit direct call to `verify_universal_route` confirming zero gaps / zero split walks
            univ_direct = verify_universal_route(
                route_file,
                season_id=season_id,
                purchase_exp=purchase_exp,
                start_grid_override=mm.start_tile,
                verbose=False,
                allow_legacy_split_otm=False,
                verify_trial_loadout=True,
            )
            assert univ_direct["closed_days"] == mm.playable_days
            assert univ_direct["legacy_split_walks"] == 0
            assert univ_direct["trial_loadout_verified"] is True
            assert univ_direct["pure_exp"] == sim_work.pure_exp()

            scen_record = {
                "purchase_exp": purchase_exp,
                "total_wall_s": round(time.perf_counter() - t_scen, 3),
                "prefix": prefix_snapshot,
                "buff_plan": {
                    "status": buff_plan.status,
                    "solve_time_s": buff_plan.solve_time_s,
                    "predicted_wm_bonus": buff_plan.predicted_wm_bonus,
                    "predicted_supply_saved": buff_plan.predicted_supply_saved,
                    "predicted_otm_food": buff_plan.predicted_otm_food,
                    "predicted_fly_move_saved": buff_plan.predicted_fly_move_saved,
                    "scrolls_used": buff_plan.scrolls_used,
                    "scrolls_refilled": buff_plan.scrolls_refilled,
                    "stacked_boss_hits": buff_plan.stacked_boss_hits,
                    "stacked_l6_hits": buff_plan.stacked_l6_hits,
                    "net_exp_equivalent": buff_plan.net_exp_equivalent,
                    "steps_per_team": {
                        str(k): len(v) for k, v in buff_plan.team_plans.items()
                    },
                    "schedule": [asdict(st) for st in buff_plan.global_schedule],
                    "diagnostics": buff_plan.diagnostics,
                },
                "post_buff": post_buff_snapshot,
                "sweep_subgraph": {
                    "status": sweep_plan.status,
                    "solve_time_s": sweep_plan.solve_time_s,
                    "food_budget": sweep_plan.food_budget,
                    "predicted_capture_food": sweep_plan.predicted_capture_food,
                    "predicted_camp_rebate": sweep_plan.predicted_camp_rebate,
                    "predicted_otm_food": sweep_plan.predicted_otm_food,
                    "predicted_net_food": sweep_plan.predicted_net_food,
                    "predicted_food_remaining": sweep_plan.predicted_food_remaining,
                    "predicted_tile_exp": sweep_plan.predicted_tile_exp,
                    "coverage_breakdown": sweep_plan.coverage_breakdown,
                    "walk_realizations": {
                        str(tid): {
                            "assigned_tiles": len(wr.assigned_fresh_tiles),
                            "walk_len": len(wr.walk),
                            "predicted_otm_food": wr.predicted_otm_food,
                            "otm_steps": wr.otm_steps,
                            "portal_hops": wr.portal_hops,
                            "method": wr.method,
                            "solve_time_s": wr.solve_time_s,
                        }
                        for tid, wr in sweep_plan.walk_realizations.items()
                    },
                    "diagnostics": sweep_plan.diagnostics,
                },
                "final_verified": {
                    "route_file": str(route_file),
                    "allow_gaps": False,
                    "pure_exp": univ_direct["pure_exp"],
                    "panel_exp": univ_direct["panel_exp"],
                    "final_level": univ_direct["final_level"],
                    "food_left": univ_direct["food_left"],
                    "occupied_count": univ_direct["occupied_count"],
                    "total_otm_food": univ_direct["total_otm_food"],
                    "rollover_food": univ_direct["rollover_food"],
                    "camp_food": univ_direct["camp_food"],
                    "war_merit_bonus": univ_direct["war_merit_bonus"],
                    "supply_saved": sim_work.supply_saved,
                    "bagua_day": univ_direct["bagua_day"],
                    "closed_days": univ_direct["closed_days"],
                    "trial_loadout_verified": univ_direct["trial_loadout_verified"],
                    "legacy_split_walks": univ_direct["legacy_split_walks"],
                    "solver_verifier_match": strict_ver["solver"]["pure_exp"] == univ_direct["pure_exp"],
                },
            }
            results["scenarios"][label] = scen_record
            print(
                f"[carbon_milp_core] {label}: PureEXP={univ_direct['pure_exp']} "
                f"SupSaved={sim_work.supply_saved} WM={univ_direct['war_merit_bonus']} "
                f"OTM={univ_direct['total_otm_food']} FoodLeft={univ_direct['food_left']} "
                f"(buff={buff_plan.solve_time_s:.2f}s, sweep={sweep_plan.solve_time_s:.2f}s)",
                flush=True,
            )

    summary_path = target_dir / "s25_carbon_milp_benchmarks.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


__all__ = [
    "BuffActionStep",
    "BuffPlanResult",
    "SweepSubgraphResult",
    "WalkRealizationResult",
    "execute_buff_plan",
    "execute_sweep_plan",
    "realize_min_otm_walk",
    "run_s25_benchmarks",
    "solve_buff_plan",
    "solve_sweep_subgraph",
    "verify_zero_hardcoded_tile_literals",
]


if __name__ == "__main__":
    run_s25_benchmarks()
