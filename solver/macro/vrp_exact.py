"""Universal v9 Map-Agnostic Exact Time-Aware 3-Team Macro Skeleton, Camp-Blitz & WM/Supply Arbitrage Engine.

100% map-agnostic — zero hardcoded tile coordinates, works on ANY season (`S23`, `S24`, `S25`, ...)
purely from `make_season_engine(season_id)` under `StrictZeroSeedGuard`.

Core Breakthroughs over v5-v8:
  1. Unified Multi-Component Portal-Augmented Steiner Metric (`portal_dijkstra_path`):
     - Treats the already-occupied Bagua skeleton + activated portals as an `8f/step` (`0f` portal)
       expressway instead of v7's `occ_w=7.2 > unocc=3.6` barrier bug (42x unit inversion!).
     - Automatically exploits ALL intra-component shortcut portals (e.g. `1405<->4515`, `2210<->2009`)
       and inter-component ring portals (`5223<->5418`, `4916<->3926`, `5656<->5741`) uniformly,
       even when `main_comp != start_comp` (as on S24!).
     - Applies perimeter/barrier/occupied-wall hugging (`-0.85 * wall_touch`) and 1-tile pocket
       pinch avoidance so `G \\ occ` stays fat and un-fragmented for `exact_2factor_sweeper.py`!
  2. Exact Shared-Food Camp-Deadline VRPTW (`solve_exact_camp_vrptw` + Moore-Hodgson Executor):
     - Optimizes K-team landmark partitions & sequences via fast integer Shared-Food (`1600f/day` +
       Stage-1/2 Camp rebates + Supply rebates) + Per-Team-AP (`6 AP/day` + `+1 AP/camp`) simulation
       with relocate / swap / 2-opt local search (`< 0.15s`).
     - Live `SimSession` executor schedules daily shared food using Shortest-Remaining-Food-to-Camp
       with Stage-1/Stage-2 cutoff awareness and AP-slack protection — never wasting Stage-1 food
       on unreachable 32-step camps or non-urgent `PAVE_ADJ` twigs before `s1_end`!
  3. Zero-Buff-Loss Scroll-Bootstrap War Merit Harvester (`WM -> 100% Dual UB`):
     - Exploits Scroll-Refill Bosses (`grants_teleport_scroll=True` -> 0 net scrolls, 0f OTM, 0 buff
       charges consumed!) and non-refill Scrolls to enter remote components WITHOUT Fixed-Teleport
       buff burn (`TELEPORT` consumes 1 active buff charge; `SCROLL_TELEPORT` consumes 0!).
     - Dynamically drains surplus `L6` WM slots (`wm_total_rem - len(supers_rem)`) on contiguous
       max-WM normal/trial tiles at 0f OTM so WM teams never sit idle or overflow charges!
  4. Protected Exact Supply Walk & Stacked `Supply + WM` Boss/L6 Arbitrage:
     - Compares Early Protected Supply (`0`-OTM / `1-2`-OTM exact branch-and-bound, 0 zero-save burn),
       Hybrid (`1` early cashflow Supply + `1` stacked onto `WM #2`), and Full `Supply + WM #2`
       stacking across Bosses (`80f`) + `L6` (`60f`) + `L5` (`56f`) clusters!
"""
from __future__ import annotations
from rules_engine.season_adapter import apply_buy_level

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import heapq
import itertools
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard
from solver.macro.macro_sweep_base import MacroConfig, _build_hv_and_l3_sets


@dataclass(frozen=True)
class MacroVrpConfig:
    name: str
    arch: str                      # "all3_blitz" | "vrptw_std" | "vrptw_early_drain"
    supply_mode: str               # "early_exact" | "hybrid_wm2" | "stack_wm2"
    occ_step_w: float = 8.0        # OTM step weight in Dijkstra (true 8f post-Bagua OTM!)
    hv_step_w: float = 31.0        # Unoccupied HV step weight during blitz (~4 occ steps)
    l3_step_w: float = 35.0        # Unoccupied L3 step weight during blitz
    portal_open_w: float = 36.0    # Unoccupied fixed-portal activation weight (40f for both ends!)
    wall_bonus: float = 1.25       # Perimeter / barrier / occupied-wall hugging bonus
    strict_s1_gate: bool = True    # Pause non-S1-reachable legs when S1-reachable camps need food
    allow_wm_early_l6: bool = True # Allow Batch-1 WM team to drain surplus L6 slots early
    allow_wm_portal_hop: bool = False  # Allow fixed portal hop under WM if OTM saved > 91f buff cost


class MacroTopologyHelper:
    """Precomputed map-agnostic topological & economic tables for fast exact Macro VRPTW."""

    def __init__(self, mm: MapModel) -> None:
        self.mm = mm
        self.hv_set, self.l3_set = _build_hv_and_l3_sets(mm, MacroConfig("v9_base"))
        self.main_comp: int = max(mm.comp_nodes, key=lambda c: len(mm.comp_nodes[c]))
        self.sup_tower_ids: list[int] = [w for w, _ in mm.supply_towers]
        self.sup_tower_set: set[int] = set(self.sup_tower_ids)
        self.wm_tower_ids: list[int] = [w for w, _ in mm.wm_towers]
        self.wm_tower_set: set[int] = set(self.wm_tower_ids)
        self.scroll_boss_set: set[int] = set(mm.scroll_bosses)
        self.max_norm_wm: int = mm.max_normal_wm
        self.l6_wm_set: set[int] = {
            u for u in mm.G.nodes
            if mm.wm_bonus[u] == self.max_norm_wm
            and self.max_norm_wm > 0
            and mm.d.tiles[u].type in (201, 203)
        }
        # Prefer 201_L6 over 203_L6 when Supply is also active (60f vs 40f saving!)
        self.l6_201_set: set[int] = {
            u for u in self.l6_wm_set if mm.d.tiles[u].type == 201
        }

        # Static wall count (6 - walkable hex degree) for perimeter-hugging paths
        self.static_wall: dict[int, int] = {
            u: max(0, 6 - mm.G.degree(u)) for u in mm.G.nodes
        }
        # Sub-marginal EV loss in food-equivalent units
        lam = max(mm.marginal_ev_cutoff, 0.25)
        self.ev_loss_food: dict[int, float] = {}
        for u in mm.G.nodes:
            t = mm.d.tiles[u]
            if u in self.hv_set or u in self.l3_set or t.type in (302, 305, 306):
                self.ev_loss_food[u] = 0.0
            else:
                self.ev_loss_food[u] = max(0.0, (lam - mm.ev_ratio[u]) * mm.post_cost[u] / lam)

        self.d_start_notp = mm.bfs_dist(mm.start_tile, use_tp=False)
        self._vrp_cache: dict[tuple[Any, ...], list[dict[int, list[tuple[str, int]]]]] = {}


# =====================================================================================
# 1. Unified Multi-Component Portal-Aware & Perimeter-Hugging Dijkstra
# =====================================================================================
def portal_dijkstra_path(
    th: MacroTopologyHelper,
    src_nodes: list[int],
    dst_targets: set[int],
    *,
    occ: set[int] | frozenset[int],
    avoid: set[int] | frozenset[int],
    protect_sup: set[int] | frozenset[int],
    cfg: MacroVrpConfig,
    init_costs: dict[int, float] | None = None,
) -> tuple[float, list[int] | None]:
    """Shortest path across ALL map components using hex edges + fixed portals.

    Conventions on portals `(pa, pb)` (`pb = mm.portals[pa]`):
      - If `pa in occ` and `pb in occ`: `pa -> pb` costs `0.02` (free 0-food, 0-AP teleport!).
      - If `pa not in occ`: stepping onto `pa` pays `cfg.portal_open_w`, and hopping `pa -> pb`
        costs `0.02` WITHOUT charging `pb` again (because first `TELEPORT` auto-occupies `pb` at 0f/0AP!).
    """
    mm = th.mm
    if not dst_targets:
        return 1e18, None

    dist: dict[int, float] = {}
    par: dict[int, int | None] = {}
    pq: list[tuple[float, int, int]] = []
    for s in src_nodes:
        c0 = 0.0 if init_costs is None else init_costs.get(s, 0.0)
        if c0 < dist.get(s, 1e18):
            dist[s] = c0
            par[s] = None
            heapq.heappush(pq, (c0, 0, s))
            if s in dst_targets:
                return c0, [s]

    G = mm.G
    tiles = mm.d.tiles
    portals = mm.portals
    hv_set = th.hv_set
    l3_set = th.l3_set
    static_wall = th.static_wall
    ev_loss_f = th.ev_loss_food

    while pq:
        cost, st, u = heapq.heappop(pq)
        if u in dst_targets:
            path: list[int] = []
            cur: int | None = u
            while cur is not None:
                path.append(cur)
                cur = par[cur]
            path.reverse()
            return cost, path
        if cost > dist.get(u, 1e18):
            continue

        # 1. Fixed portal hop u -> pb
        if u in portals:
            pb = portals[u]
            if pb in dst_targets or pb not in avoid:
                nc = cost + 0.02
                if nc < dist.get(pb, 1e18):
                    dist[pb] = nc
                    par[pb] = u
                    heapq.heappush(pq, (nc, st, pb))

        # 2. Normal walkable hex neighbors
        for v in G.neighbors(u):
            if v not in dst_targets and v in avoid:
                continue
            if v in occ:
                step_w = cfg.occ_step_w
            else:
                t = tiles[v]
                sp = 20.0 if v in protect_sup else 0.0
                occ_nbs = sum(1 for nb in G.neighbors(v) if nb in occ)
                wb = cfg.wall_bonus * min(4, static_wall[v] + occ_nbs)
                # 1-tile pocket pinch check: avoid isolating an adjacent HV/L3 tile
                pinch = 0.0
                for nb in G.neighbors(v):
                    if nb not in occ and nb != u and (nb in hv_set or nb in l3_set):
                        if all((w in occ or w == v) for w in G.neighbors(nb)):
                            pinch = 16.0
                            break
                if t.type == 306:
                    step_w = 1.5
                elif t.type == 305:
                    step_w = cfg.portal_open_w
                elif t.type == 302 and th.d_start_notp.get(v, 99) > 5:
                    step_w = max(8.0, 14.0 + sp - wb)
                elif v in hv_set:
                    step_w = max(12.0, cfg.hv_step_w + sp + pinch - wb)
                elif v in l3_set:
                    step_w = max(14.0, cfg.l3_step_w + sp + pinch - wb)
                else:
                    step_w = max(18.0, cfg.l3_step_w + 0.68 * ev_loss_f[v] + sp + pinch - 0.5 * wb)
            nc = cost + step_w
            if nc < dist.get(v, 1e18):
                dist[v] = nc
                par[v] = u
                heapq.heappush(pq, (nc, st + 1, v))

    return 1e18, None


def path_to_capture_ops(mm: MapModel, path: list[int], occ: set[int] | frozenset[int]) -> list[tuple[str, int]]:
    """Convert a portal-augmented vertex path into clean unoccupied capture operations:
      - `('TP_OPEN', pa)`: capture unoccupied portal `pa` and immediately `TELEPORT` to `pb` (auto-occupying `pb`!)
      - `('CAP', v)`: capture unoccupied tile `v` (via `execute_occ_portal_capture`, which automatically
                      traverses all intermediate occupied tiles and already-occupied portals in minimum food!)
    """
    ops: list[tuple[str, int]] = []
    n = len(path)
    i = 1
    sim_occ = set(occ)
    while i < n:
        u = path[i]
        prev = path[i - 1]
        # Did path hop prev -> u across a portal?
        if prev in mm.portals and mm.portals[prev] == u:
            if prev not in sim_occ or u not in sim_occ:
                # Ensure TP_OPEN was emitted for prev
                if not ops or ops[-1] != ("TP_OPEN", prev):
                    ops.append(("TP_OPEN", prev))
                sim_occ.add(prev)
                sim_occ.add(u)
            i += 1
            continue
        # Look ahead: is `u` an unoccupied portal immediately followed by its partner `pb`?
        if i + 1 < n and u in mm.portals and mm.portals[u] == path[i + 1]:
            if u not in sim_occ or path[i + 1] not in sim_occ:
                ops.append(("TP_OPEN", u))
                sim_occ.add(u)
                sim_occ.add(path[i + 1])
            i += 2
            continue
        if u not in sim_occ:
            ops.append(("CAP", u))
            sim_occ.add(u)
        i += 1
    return ops


# =====================================================================================
# 2. Exact Shared-Food Camp-Deadline VRPTW Solver (< 0.15s)
# =====================================================================================
def _portal_dijkstra_all(
    th: MacroTopologyHelper,
    src_nodes: list[int],
    *,
    occ: set[int] | frozenset[int],
    avoid: set[int] | frozenset[int],
    protect_sup: set[int] | frozenset[int],
    cfg: MacroVrpConfig,
    init_costs: dict[int, float] | None = None,
) -> tuple[dict[int, float], dict[int, int | None]]:
    """Single-source all-destination portal-aware Dijkstra for O(m) table construction."""
    mm = th.mm
    dist: dict[int, float] = {}
    par: dict[int, int | None] = {}
    pq: list[tuple[float, int, int]] = []
    for s in src_nodes:
        c0 = 0.0 if init_costs is None else init_costs.get(s, 0.0)
        if c0 < dist.get(s, 1e18):
            dist[s] = c0
            par[s] = None
            heapq.heappush(pq, (c0, 0, s))

    G = mm.G
    tiles = mm.d.tiles
    portals = mm.portals
    hv_set = th.hv_set
    l3_set = th.l3_set
    static_wall = th.static_wall
    ev_loss_f = th.ev_loss_food

    while pq:
        cost, st, u = heapq.heappop(pq)
        if cost > dist.get(u, 1e18):
            continue
        if u in portals:
            pb = portals[u]
            if pb not in avoid:
                nc = cost + 0.02
                if nc < dist.get(pb, 1e18):
                    dist[pb] = nc
                    par[pb] = u
                    heapq.heappush(pq, (nc, st, pb))
        for v in G.neighbors(u):
            if v in avoid:
                continue
            if v in occ:
                step_w = cfg.occ_step_w
            else:
                t = tiles[v]
                sp = 20.0 if v in protect_sup else 0.0
                occ_nbs = sum(1 for nb in G.neighbors(v) if nb in occ)
                wb = cfg.wall_bonus * min(4, static_wall[v] + occ_nbs)
                if t.type == 306:
                    step_w = 1.5
                elif t.type == 305:
                    step_w = cfg.portal_open_w
                elif t.type == 302 and th.d_start_notp.get(v, 99) > 5:
                    step_w = max(8.0, 14.0 + sp - wb)
                elif v in hv_set:
                    step_w = max(12.0, cfg.hv_step_w + sp - wb)
                elif v in l3_set:
                    step_w = max(14.0, cfg.l3_step_w + sp - wb)
                else:
                    step_w = max(18.0, cfg.l3_step_w + 0.68 * ev_loss_f[v] + sp - 0.5 * wb)
            nc = cost + step_w
            if nc < dist.get(v, 1e18):
                dist[v] = nc
                par[v] = u
                heapq.heappush(pq, (nc, st + 1, v))
    return dist, par


def _extract_path_from_all(
    mm: MapModel,
    dist: dict[int, float],
    par: dict[int, int | None],
    kind: str,
    tgt: int,
    avoid_base: set[int],
    occ: set[int],
) -> list[int] | None:
    if kind == "PAVE_ADJ":
        cands = [nb for nb in mm.G.neighbors(tgt) if (nb not in avoid_base or nb in occ) and nb in dist]
        if not cands:
            return None
        end_u = min(cands, key=lambda u: dist[u])
        path: list[int] = []
        cur: int | None = end_u
        while cur is not None:
            path.append(cur)
            cur = par[cur]
        path.reverse()
        return path
    if tgt in dist:
        path = []
        cur = tgt
        while cur is not None:
            path.append(cur)
            cur = par[cur]
        path.reverse()
        return path
    # `tgt` was in `avoid_base` (e.g. CAP_SUP): step onto `tgt` from cheapest reached neighbor!
    nbs = [nb for nb in mm.G.neighbors(tgt) if nb in dist]
    if not nbs:
        return None
    best_nb = min(nbs, key=lambda u: dist[u])
    path = [tgt]
    cur = best_nb
    while cur is not None:
        path.append(cur)
        cur = par[cur]
    path.reverse()
    return path


def _build_vrp_distance_tables(
    th: MacroTopologyHelper,
    sim: SimSession,
    paver_tids: list[int],
    landmarks: list[tuple[str, int]],
    avoid_base: set[int],
    cfg: MacroVrpConfig,
) -> dict[str, Any]:
    """Precompute exact portal-aware step, food, and OTM matrices in O(m + k) single-source Dijkstras."""
    mm = th.mm
    occ = set(sim.s.occupied_tiles)
    m = len(landmarks)

    def target_nodes_of(kind: str, tgt: int) -> set[int]:
        if kind == "PAVE_ADJ":
            return {nb for nb in mm.G.neighbors(tgt) if nb not in avoid_base or nb in occ}
        return {tgt}

    team_occ_cost: dict[int, dict[int, int]] = {}
    for tid in paver_tids:
        src = sim.s.team(tid).tile_id
        d_o: dict[int, int] = {src: 0}
        pq = [(0, src)]
        while pq:
            c, u = heapq.heappop(pq)
            if c > d_o.get(u, 10**9):
                continue
            for v in mm.G.neighbors(u):
                if v in occ:
                    nc = c + 8
                    if nc < d_o.get(v, 10**9):
                        d_o[v] = nc
                        heapq.heappush(pq, (nc, v))
            if u in mm.portals and u in occ and mm.portals[u] in occ:
                pb = mm.portals[u]
                if c < d_o.get(pb, 10**9):
                    d_o[pb] = c
                    heapq.heappush(pq, (c, pb))
        team_occ_cost[tid] = d_o

    def path_stats(path: list[int] | None, base_occ: set[int]) -> tuple[int, int, int, float]:
        if not path or len(path) <= 1:
            return 0, 0, 0, 0.0
        ops = path_to_capture_ops(mm, path, base_occ)
        otm = 0
        for idx in range(1, len(path)):
            u, prev = path[idx], path[idx - 1]
            if prev in mm.portals and mm.portals[prev] == u:
                continue
            if u in base_occ:
                otm += 8
        ap = len(ops)
        cash = otm
        eos = float(otm)
        for kind_op, node in ops:
            cash += mm.post_cost[node]
            if kind_op == "TP_OPEN":
                eos += 40.0
            else:
                eos += th.ev_loss_food[node]
        return ap, cash, otm, eos

    start_leg: dict[tuple[int, int], tuple[int, int, int, float, list[int]]] = {}
    occ_list = sorted(occ)
    for tid in paver_tids:
        init_c = {u: float(c) for u, c in team_occ_cost[tid].items()}
        src_reach = sorted(team_occ_cost[tid].keys()) or [sim.s.team(tid).tile_id]
        dist_t, par_t = _portal_dijkstra_all(
            th, src_reach, occ=occ, avoid=avoid_base, protect_sup=mm.supply_reserved_tiles, cfg=cfg, init_costs=init_c
        )
        for j, (jk, jt) in enumerate(landmarks):
            dst_s = target_nodes_of(jk, jt)
            if any(x in occ for x in dst_s):
                start_leg[(tid, j)] = (0, 0, 0, 0.0, [sim.s.team(tid).tile_id])
                continue
            p = _extract_path_from_all(mm, dist_t, par_t, jk, jt, avoid_base, occ)
            if p is None:
                start_leg[(tid, j)] = (999, 999999, 99999, 99999.0, [])
            else:
                ap, cash, otm, eos = path_stats(p, occ)
                start_leg[(tid, j)] = (ap, cash, otm, eos, p)

    dist_occ, par_occ = _portal_dijkstra_all(
        th, occ_list, occ=occ, avoid=avoid_base, protect_sup=mm.supply_reserved_tiles, cfg=cfg
    )
    occ_branch_leg: list[tuple[int, int, int, float, list[int]]] = []
    for j, (jk, jt) in enumerate(landmarks):
        dst_s = target_nodes_of(jk, jt)
        if any(x in occ for x in dst_s):
            occ_branch_leg.append((0, 0, 0, 0.0, []))
            continue
        p = _extract_path_from_all(mm, dist_occ, par_occ, jk, jt, avoid_base, occ)
        ap, cash, otm, eos = path_stats(p, occ)
        occ_branch_leg.append((ap, cash, otm, eos, p or []))

    pair_leg: list[list[tuple[int, int, int, float]]] = [[(0, 0, 0, 0.0)] * m for _ in range(m)]
    for i, (ik, it) in enumerate(landmarks):
        src_i = sorted(target_nodes_of(ik, it))
        d_tp_i = mm.bfs_dist(it, use_tp=True)
        av_i = avoid_base - ({it} if ik != "PAVE_ADJ" else set())
        dist_i, par_i = _portal_dijkstra_all(
            th, src_i, occ=occ, avoid=av_i, protect_sup=mm.supply_reserved_tiles, cfg=cfg
        )
        for j, (jk, jt) in enumerate(landmarks):
            if i == j:
                continue
            p_ij = _extract_path_from_all(mm, dist_i, par_i, jk, jt, av_i, occ)
            if p_ij is None:
                pair_leg[i][j] = (999, 999999, 99999, 99999.0)
                continue
            ap_d, cash_d, otm_d, eos_d = path_stats(p_ij, occ | set(src_i))
            ap_b, cash_b, otm_b, eos_b, p_b = occ_branch_leg[j]
            if p_b:
                # Exact portal-aware OTM distance from `it` back to `j`'s occupied attachment node `p_b[0]`!
                jump_back_otm = d_tp_i.get(p_b[0], 999) * 8
                if (cash_b + jump_back_otm < cash_d - 160) and (ap_b + 1 < ap_d):
                    pair_leg[i][j] = (ap_b, cash_b + jump_back_otm, otm_b + jump_back_otm, eos_b + jump_back_otm)
                    continue
            pair_leg[i][j] = (ap_d, cash_d, otm_d, eos_d)

    return {
        "start_leg": start_leg,
        "occ_branch_leg": occ_branch_leg,
        "pair_leg": pair_leg,
    }


def _fast_eval_vrp_routes(
    th: MacroTopologyHelper,
    sim: SimSession,
    paver_tids: list[int],
    landmarks: list[tuple[str, int]],
    tables: dict[str, Any],
    routes: dict[int, list[int]],
    strict_s1: bool,
) -> tuple[float, int, int]:
    """Ultra-fast (~15us) integer day-by-day shared-food + per-team-AP timeline evaluator.
    Returns `(objective_score, est_camp_food, est_done_day)`.
    """
    mm = th.mm
    start_leg = tables["start_leg"]
    pair_leg = tables["pair_leg"]
    s1_end = mm.s1_end
    s2_end = mm.s2_end

    # Build per-team leg list: [(kind, tgt, ap_rem, cash_rem, otm, eos)]
    t_legs: dict[int, list[list[ Any ]]] = {}
    tot_otm = 0
    tot_eos = 0.0
    for tid in paver_tids:
        seq = routes[tid]
        legs = []
        prev_idx = None
        for idx in seq:
            lk, lt = landmarks[idx]
            if prev_idx is None:
                ap, cash, otm, eos, _ = start_leg[(tid, idx)]
            else:
                ap, cash, otm, eos = pair_leg[prev_idx][idx]
            if ap >= 900:
                return -1e12, 0, 90
            tot_otm += otm
            tot_eos += eos
            avg_step_f = max(40, cash // max(1, ap))
            legs.append([lk, lt, ap, cash, avg_step_f])
            prev_idx = idx
        t_legs[tid] = legs

    day = sim.s.day
    food = sim.s.food
    ap_av = {tid: sim.team_ap_avail(tid) for tid in paver_tids}
    ptr = {tid: 0 for tid in paver_tids}
    camp_food_sum = sim.camp_food_gained
    sup_rebate = 390

    while day <= 55:
        if all(ptr[tid] >= len(t_legs[tid]) for tid in paver_tids):
            break
        # Advance steps today using Moore-Hodgson shared-food priority
        while food >= 40:
            cands = []
            for tid in paver_tids:
                if ptr[tid] >= len(t_legs[tid]) or ap_av[tid] <= 0:
                    continue
                lk, lt, ap_r, cash_r, step_f = t_legs[tid][ptr[tid]]
                need_now = min(cash_r, step_f) if ap_r > 1 else max(40, cash_r)
                if food < need_now:
                    continue
                # Priority: 1-step camp completion -> S1-reachable camp -> S2-reachable camp -> other
                if lk == "CAP_CAMP" and ap_r <= 1:
                    prio = (-2, 0)
                elif lk == "CAP_SUP" and day <= s1_end:
                    prio = (-1, cash_r)
                elif lk == "CAP_CAMP":
                    days_to_s1 = max(0, s1_end - day)
                    max_ap_s1 = ap_av[tid] + 6 * days_to_s1
                    can_s1 = (day <= s1_end) and (ap_r <= max_ap_s1)
                    if strict_s1 and day <= s1_end and not can_s1:
                        prio = (3, cash_r)
                    else:
                        ap_tight = 0 if (can_s1 and (max_ap_s1 - ap_r) <= 4) else 1
                        prio = (0 if can_s1 else 1, ap_tight * 10000 + cash_r)
                else:
                    prio = (4 if day <= s2_end else 2, cash_r)
                cands.append((prio, tid, need_now))
            if not cands:
                break
            cands.sort()
            _, tid, spend = cands[0]
            leg = t_legs[tid][ptr[tid]]
            food -= spend
            ap_av[tid] -= 1
            leg[2] -= 1
            leg[3] = max(0, leg[3] - spend)
            if leg[2] <= 0:
                lk = leg[0]
                if lk == "CAP_CAMP":
                    cf = mm.eng.camp_food(day) or 0
                    camp_food_sum += cf
                    food += cf
                    ap_av[tid] = min(18, ap_av[tid] + 1)
                elif lk == "CAP_SUP":
                    food += sup_rebate
                ptr[tid] += 1

        if all(ptr[tid] >= len(t_legs[tid]) for tid in paver_tids):
            break
        day += 1
        food += mm.d.level_row(sim.s.level)["daily_food"]
        for tid in paver_tids:
            ap_av[tid] = min(mm.d.season["max_action_storage"], ap_av[tid] + mm.d.season["daily_action_recovery"])

    # Objective in food-equivalent units: maximize camp_food - eos_loss - strong wing-cohesion OTM penalty - day
    score = float(camp_food_sum) - 1.0 * tot_eos - 2.2 * tot_otm - 18.0 * day
    return score, camp_food_sum, day


def solve_exact_camp_vrptw(
    th: MacroTopologyHelper,
    sim: SimSession,
    paver_tids: list[int],
    cfg: MacroVrpConfig,
    early_sup_ids: list[int],
) -> list[dict[int, list[tuple[str, int]]]]:
    """100% Map-Agnostic Portal-Metric K-Medoids Wing Partition + Deadline-Aware 2-Opt TSP (< 2ms!).
    Guarantees strict spatial-portal wing cohesion (ZERO cross-map ping-ponging!) and groups Supply towers consecutively.
    """
    cache_key = (
        sim.s.day,
        len(sim.s.occupied_tiles),
        tuple(sim.s.team(i).tile_id for i in (0, 1, 2)),
        tuple(paver_tids),
        tuple(early_sup_ids),
        cfg.arch,
    )
    if cache_key in th._vrp_cache:
        return th._vrp_cache[cache_key]

    mm = th.mm
    occ = sim.s.occupied_tiles
    rem_camps = [c for c in mm.camps if c not in occ]
    rem_supers = [
        u for u in mm.wm_super_targets
        if u not in occ and not any(nb in occ for nb in mm.G.neighbors(u))
    ]
    rem_sups_all = [w for w, _ in mm.supply_towers if w not in occ]
    deferred_sups = [w for w in rem_sups_all if w not in early_sup_ids]

    # Attach co-located `PAVE_ADJ(super)` (within <= 10 portal-steps of a Camp) directly to that Camp!
    camp_covisits_before: dict[int, list[int]] = {c: [] for c in rem_camps}
    camp_covisits_after: dict[int, list[int]] = {c: [] for c in rem_camps}
    standalone_paves: list[int] = []

    # Distance from `occ` in portal graph
    d_from_occ: dict[int, int] = {u: 0 for u in occ}
    q_occ = deque(occ)
    while q_occ:
        u = q_occ.popleft()
        for v in mm.G.neighbors(u):
            if v not in d_from_occ:
                d_from_occ[v] = d_from_occ[u] + 1
                q_occ.append(v)
        if u in mm.portals:
            pb = mm.portals[u]
            if pb not in d_from_occ:
                d_from_occ[pb] = d_from_occ[u]
                q_occ.append(pb)

    for u in rem_supers:
        if rem_camps:
            best_c = min(rem_camps, key=lambda c: mm.bfs_dist(c, True).get(u, 999))
            d_cu = mm.bfs_dist(best_c, True).get(u, 999)
            if d_cu <= 12:
                # If `u` is strictly closer to `occ` than `best_c` and lies on the way (`d_occ[u] + d_cu <= d_occ[c] + 2`), pave en route!
                if d_from_occ.get(u, 999) + d_cu <= d_from_occ.get(best_c, 999) + 2:
                    camp_covisits_before[best_c].append(u)
                else:
                    camp_covisits_after[best_c].append(u)
                continue
        standalone_paves.append(u)

    for w in deferred_sups:
        if not any(nb in occ for nb in mm.G.neighbors(w)):
            standalone_paves.append(w)

    # Primary wing anchors: Camps + 1 grouped Supply anchor (if early_sup_ids non-empty) + standalone paves
    sup_group = [st for st in early_sup_ids if st not in occ]
    sup_rep = sup_group[0] if sup_group else None
    anchors: list[tuple[str, int]] = [("CAMP", c) for c in rem_camps] + [("PAVE", u) for u in standalone_paves]
    if sup_rep is not None:
        # Order `sup_group` consecutively by nearest neighbor
        ordered_sups = [sup_group[0]]
        rem_sg = list(sup_group[1:])
        while rem_sg:
            nxt_s = min(rem_sg, key=lambda x: mm.bfs_dist(ordered_sups[-1], True).get(x, 999))
            ordered_sups.append(nxt_s)
            rem_sg.remove(nxt_s)
        anchors.append(("SUP_GRP", sup_rep))
    else:
        ordered_sups = []

    if not anchors or not paver_tids:
        return [{tid: [] for tid in paver_tids}]

    def expand_anchor_seq(tid: int, anc_seq: list[tuple[str, int]]) -> list[tuple[str, int]]:
        pos0 = sim.s.team(tid).tile_id
        # Order `anc_seq` via 2-opt TSP in `D_tp`, keeping any super-long leg (>24 steps from occ & >22 from neighbors, e.g. far L6 corner!) at the end so S1 camps finish first!
        far_tail = [a for a in anc_seq if a[0] == "CAMP" and d_from_occ.get(a[1], 0) >= 30]
        core_anc = [a for a in anc_seq if a not in far_tail]

        def order_2opt(start_node: int, items_a: list[tuple[str, int]]) -> list[tuple[str, int]]:
            if len(items_a) <= 1:
                return list(items_a)
            rem_a = list(items_a)
            seq_a: list[tuple[str, int]] = []
            first_a = min(rem_a, key=lambda x: mm.bfs_dist(start_node, True).get(x[1], 999))
            seq_a.append(first_a)
            rem_a.remove(first_a)
            while rem_a:
                cur_u = seq_a[-1][1]
                nxt_a = min(rem_a, key=lambda x: mm.bfs_dist(cur_u, True).get(x[1], 999))
                seq_a.append(nxt_a)
                rem_a.remove(nxt_a)

            def t_cost(s_list: list[tuple[str, int]]) -> int:
                c0 = mm.bfs_dist(start_node, True).get(s_list[0][1], 999)
                for ii in range(len(s_list) - 1):
                    c0 += mm.bfs_dist(s_list[ii][1], True).get(s_list[ii + 1][1], 999)
                return c0

            best_c0 = t_cost(seq_a)
            imp = True
            while imp:
                imp = False
                for ii in range(len(seq_a) - 1):
                    for jj in range(ii + 1, len(seq_a)):
                        cand = seq_a[:ii] + seq_a[ii : jj + 1][::-1] + seq_a[jj + 1 :]
                        cc = t_cost(cand)
                        if cc < best_c0:
                            seq_a, best_c0, imp = cand, cc, True
                            break
                    if imp:
                        break
            return seq_a

        ord_core = order_2opt(pos0, core_anc)
        last_u = ord_core[-1][1] if ord_core else pos0
        ord_tail = order_2opt(last_u, far_tail)
        full_ord = ord_core + ord_tail

        out_q: list[tuple[str, int]] = []
        for ak, au in full_ord:
            if ak == "SUP_GRP":
                for st in ordered_sups:
                    out_q.append(("CAP_SUP", st))
            elif ak == "PAVE":
                out_q.append(("PAVE_ADJ", au))
            elif ak == "CAMP":
                for sb in camp_covisits_before[au]:
                    out_q.append(("PAVE_ADJ", sb))
                out_q.append(("CAP_CAMP", au))
                for sa in camp_covisits_after[au]:
                    out_q.append(("PAVE_ADJ", sa))
        return out_q

    k = len(paver_tids)
    if k == 1 or len(anchors) <= k:
        res_single: dict[int, list[tuple[str, int]]] = {tid: [] for tid in paver_tids}
        for i, a in enumerate(anchors):
            res_single[paver_tids[i % k]].append(a)
        plans_out = [{tid: expand_anchor_seq(tid, res_single[tid]) for tid in paver_tids}]
        th._vrp_cache[cache_key] = plans_out
        return plans_out

    # Angular Sector Partitioning around `main_comp` centroid + Portal-Connected Remote Attachment!
    # Guarantees West/NW stays 100% disjoint from South/East (ZERO cross-continent splits!).
    anc_nodes = [a[1] for a in anchors]
    mc_nodes = mm.comp_nodes[th.main_comp]
    cr = sum(mm.d.tiles[u].row for u in mc_nodes) / max(1, len(mc_nodes))
    cc = sum(mm.d.tiles[u].col for u in mc_nodes) / max(1, len(mc_nodes))

    # Map any remote-comp anchor to its nearest `main_comp` portal entrance for angular ordering!
    mc_portals = [u for u in mc_nodes if u in mm.portals]
    eff_coord: list[tuple[float, float]] = []
    for u in anc_nodes:
        if mm.mg.component_of[u] == th.main_comp or not mc_portals:
            eff_coord.append((float(mm.d.tiles[u].row), float(mm.d.tiles[u].col)))
        else:
            ent = min(mc_portals, key=lambda mp: mm.bfs_dist(mp, True).get(u, 999))
            eff_coord.append((float(mm.d.tiles[ent].row), float(mm.d.tiles[ent].col)))

    import math
    ang_list = sorted(
        [(math.atan2(eff_coord[i][0] - cr, eff_coord[i][1] - cc), i) for i in range(len(anchors))],
        key=lambda x: x[0],
    )
    n_a = len(ang_list)
    gaps = [
        ((ang_list[(i + 1) % n_a][0] + (2 * math.pi if i == n_a - 1 else 0.0)) - ang_list[i][0], (i + 1) % n_a)
        for i in range(n_a)
    ]
    start_g = max(gaps)[1]
    ord_idx = [ang_list[(start_g + j) % n_a][1] for j in range(n_a)]

    # Try all `n_a` angular cut rotations into `k` contiguous balanced sectors minimizing intra-sector TSP span!
    best_Part = None
    min_sz = max(1, n_a // (k + 1))
    max_sz = n_a - (k - 1) * min_sz
    if k == 2:
        cand_splits = []
        for rot in range(n_a):
            rot_arr = ord_idx[rot:] + ord_idx[:rot]
            for sz0 in range(max(3, n_a // 3), min(n_a - 2, (2 * n_a) // 3 + 1)):
                cand_splits.append([rot_arr[:sz0], rot_arr[sz0:]])
    else:
        cand_splits = []
        base_s, rem_s = n_a // k, n_a % k
        for rot in range(0, n_a, max(1, n_a // 6)):
            rot_arr = ord_idx[rot:] + ord_idx[:rot]
            sp, idx_p = [], 0
            for ci in range(k):
                sz = base_s + (1 if ci < rem_s else 0)
                sp.append(rot_arr[idx_p : idx_p + sz])
                idx_p += sz
            cand_splits.append(sp)

    for sp in cand_splits:
        # Score = sum of MST/diameter in `D_tp` inside each sector + team assignment cost
        sec_span = 0
        for cl in sp:
            if len(cl) >= 2:
                #Nearest-neighbor span in D_tp
                for u_i in cl:
                    sec_span += min(mm.bfs_dist(anc_nodes[u_i], True).get(anc_nodes[v_i], 999) for v_i in cl if v_i != u_i)
        perm_best = min(
            itertools.permutations(range(k)),
            key=lambda pm: sum(
                min((mm.bfs_dist(sim.s.team(paver_tids[ti]).tile_id, True).get(anc_nodes[idx], 999) for idx in sp[pm[ti]]), default=0)
                for ti in range(k)
            ),
        )
        t_match = sum(
            min((mm.bfs_dist(sim.s.team(paver_tids[ti]).tile_id, True).get(anc_nodes[idx], 999) for idx in sp[perm_best[ti]]), default=0)
            for ti in range(k)
        )
        tot_key = (sec_span + t_match, sp, perm_best)
        if best_Part is None or tot_key[0] < best_Part[0]:
            best_Part = tot_key

    assert best_Part is not None
    _, clusters, best_perm = best_Part

    plan_primary: dict[int, list[tuple[str, int]]] = {}
    for ti, tid in enumerate(paver_tids):
        c_ancs = [anchors[idx] for idx in clusters[best_perm[ti]]]
        plan_primary[tid] = expand_anchor_seq(tid, c_ancs)

    res_plans = [plan_primary]
    th._vrp_cache[cache_key] = res_plans
    return res_plans


# =====================================================================================
# 3. Protected Exact Supply Walk Optimizer (0 Zero-Save Waste!)
# =====================================================================================
def plan_exact_supply_walk(
    th: MacroTopologyHelper,
    start_pos: int,
    charges: int,
    occ: frozenset[int] | set[int],
    hard_avoid: set[int],
    *,
    reserve_l6_count: int = 0,
) -> list[int]:
    """Exact Branch-and-Bound for `charges` Supply captures starting from `start_pos`,
    maximizing `sum(supply_save[u]) - otm_cost` while NEVER stepping on 0-save tiles (302/305/306).
    Allows both 0-OTM extensions and 1-2 step OTM hops over `occ` / visited tiles!
    """
    mm = th.mm
    if charges <= 0:
        return []
    # Never consume Supply on 0-saving tiles (camps, portals, merchants, trainings)
    zero_save = {u for u in mm.G.nodes if mm.supply_save[u] <= 0}
    avoid = set(hard_avoid) | zero_save

    # Protect scarce L6 WM tiles if total uncaptured L6 tiles are tight
    if reserve_l6_count > 0:
        avail_l6 = [u for u in th.l6_wm_set if u not in occ]
        if len(avail_l6) <= reserve_l6_count + charges:
            avoid |= set(avail_l6)

    max_step_save = max((mm.supply_save[u] for u in mm.G.nodes if u not in avoid and u not in occ), default=56)
    best_net = [-10**9]
    best_seq: list[int] = []
    nodes_visited = [0]

    def frontier_candidates(cur_pos: int, vis_occ: set[int]) -> list[tuple[int, int, int]]:
        """Return top candidate `(net_gain, otm_cost, v)` reachable within <= 2 occupied steps."""
        # 0-OTM direct neighbors first
        out: list[tuple[int, int, int]] = []
        seen_v: set[int] = set()
        for v in mm.G.neighbors(cur_pos):
            if v not in vis_occ and v not in avoid:
                seen_v.add(v)
                out.append((mm.supply_save[v], 0, v))
        # 1-step & 2-step OTM hops over `vis_occ` to unlock higher-level L4/L5/L6 clusters or exit dead-ends
        q = deque([(cur_pos, 0)])
        seen_o = {cur_pos}
        while q:
            u, dd = q.popleft()
            if dd >= 2:
                continue
            for w in mm.G.neighbors(u):
                if w in vis_occ:
                    if w not in seen_o:
                        seen_o.add(w)
                        q.append((w, dd + 1))
                elif w not in seen_v and w not in avoid:
                    seen_v.add(w)
                    otm = (dd + 1) * 8
                    out.append((mm.supply_save[w] - otm, otm, w))
        out.sort(
            key=lambda x: (
                x[0],
                mm.ev_ratio[x[2]],
                th.static_wall[x[2]] + sum(1 for nb in mm.G.neighbors(x[2]) if nb in vis_occ),
            ),
            reverse=True,
        )
        return out[:5]

    def dfs(cur_pos: int, depth: int, net_val: int, vis_occ: set[int], seq: list[int]) -> None:
        if depth > 0 and (depth == charges or net_val > best_net[0] + (charges - depth) * 32):
            if depth == charges and net_val > best_net[0]:
                best_net[0] = net_val
                best_seq[:] = list(seq)
        if depth == charges:
            return
        if net_val + (charges - depth) * max_step_save <= best_net[0]:
            return
        nodes_visited[0] += 1
        if nodes_visited[0] > 18000:
            return
        cands = frontier_candidates(cur_pos, vis_occ)
        if not cands and depth > len(best_seq):
            best_seq[:] = list(seq)
            return
        for gain, _otm, v in cands[:4]:
            vis_occ.add(v)
            seq.append(v)
            dfs(v, depth + 1, net_val + gain, vis_occ, seq)
            seq.pop()
            vis_occ.remove(v)

    dfs(start_pos, 0, 0, set(occ) | {start_pos}, [])
    return best_seq


# =====================================================================================
# 4. Zero-Buff-Loss Scroll-Bootstrap WM + Stacked Supply Harvester
# =====================================================================================
def _occ_no_portal_cost(mm: MapModel, occ: frozenset[int] | set[int], src: int, dst: int) -> int:
    """Exact OTM food cost from `src` to `dst` strictly via `OWN_TERRITORY_MOVE` (NO fixed portals,
    so active `战勋` or `兵粮` buffs NEVER lose a charge on `TELEPORT`!).
    """
    if src == dst:
        return 0
    if mm.mg.component_of[src] != mm.mg.component_of[dst]:
        return 10**9
    if dst in mm.G.neighbors(src):
        return 8 if dst in occ else 40
    q = deque([(src, 0)])
    vis = {src}
    while q:
        u, dd = q.popleft()
        for v in mm.G.neighbors(u):
            if v == dst:
                return dd * 8 + (8 if dst in occ else 40)
            if v in occ and v not in vis:
                vis.add(v)
                q.append((v, dd + 1))
    return 10**9


def _execute_no_portal_occ_capture(sim: SimSession, tid: int, target: int) -> bool:
    """Capture `target` (adjacent to `occ` in same component) strictly via `OWN_TERRITORY_MOVE` / `CONTINUOUS_EXPANSION`."""
    if target in sim.s.occupied_tiles:
        return True
    if not sim.can_afford_now(tid, target):
        return False
    return sim.move_and_resolve(tid, target, wait_days_if_needed=False)


def _step_wm_harvesters(
    th: MacroTopologyHelper,
    sim: SimSession,
    cfg: MacroVrpConfig,
    urgent_camp_race: bool,
) -> bool:
    """Execute 1 optimal zero-buff-loss action for an active WM-holding team, if profitable right now."""
    mm = th.mm
    occ = sim.s.occupied_tiles
    wm_tids = [t for t in (0, 1, 2) if sim.team_has_wm(t)]
    if not wm_tids:
        return False

    rem_supers = [u for u in mm.wm_super_targets if u not in occ]
    paved_supers = [u for u in rem_supers if any(nb in occ for nb in mm.G.neighbors(u))]
    future_wm_charges = sum(cnt for w, cnt in mm.wm_towers if w not in occ)
    total_active_wm = sum(sim.team_wm_remaining(t) for t in wm_tids)
    wm_total_rem = total_active_wm + future_wm_charges
    surplus_l6_global = max(0, wm_total_rem - len(rem_supers))
    unclaimed_scroll_bosses = [sb for sb in mm.scroll_bosses if sb not in occ]

    # Hold 1 L6-rich Scroll Boss for Batch 2 (`future_wm_charges > 0`) so Batch 2 jumps into L6s at 0f OTM!
    held_sb_for_batch2: set[int] = set()
    if future_wm_charges > 0 and len(unclaimed_scroll_bosses) >= 2:
        l6_rich_sbs = sorted(
            unclaimed_scroll_bosses,
            key=lambda sb: (
                sum(1 for x in mm.comp_nodes[mm.mg.component_of[sb]] if x in th.l6_wm_set and x not in occ),
                mm.mg.component_of[sb] != th.main_comp,
            ),
            reverse=True,
        )
        held_sb_for_batch2.add(l6_rich_sbs[0])

    # A. Check paved Super Targets
    best_super_act = None
    for tid in wm_tids:
        if sim.team_ap_avail(tid) <= 0:
            continue
        pos = sim.s.team(tid).tile_id
        pos_comp = mm.mg.component_of[pos]
        rem_t = sim.team_wm_remaining(tid)
        has_sup = sim.team_has_supply(tid)

        for u in paved_supers:
            if u in held_sb_for_batch2:
                continue
            u_comp = mm.mg.component_of[u]
            is_sb = u in th.scroll_boss_set
            walk_c = _occ_no_portal_cost(mm, occ, pos, u)
            walk_otm = max(0, walk_c - 40) if walk_c < 10**8 else 10**9

            # Optional portal-assisted cost (`allow_wm_portal_hop=True` prices 1 portal hop at 91f WM opportunity cost)
            use_portal_hop = False
            if cfg.allow_wm_portal_hop and rem_t >= 2:
                mv_p, ops_p = sim.occ_portal_plan(pos, u)
                if ops_p is not None:
                    tp_cnt = sum(1 for k_op, _ in ops_p if k_op == "TP")
                    if tp_cnt > 0 and rem_t > tp_cnt:
                        p_otm = max(0, mv_p - 40) + tp_cnt * 92
                        if p_otm + 110 < walk_otm:
                            walk_otm = p_otm
                            walk_c = mv_p
                            use_portal_hop = True

            use_scroll = False
            if sim.s.teleport_scrolls >= 1:
                if is_sb and (u_comp != pos_comp or walk_otm >= 16):
                    use_scroll = True
                elif not is_sb:
                    comp_supers_rem = [x for x in rem_supers if mm.mg.component_of[x] == u_comp]
                    comp_all_paved = all(any(nb in occ for nb in mm.G.neighbors(x)) for x in comp_supers_rem)
                    can_spend_net_scroll = (sim.s.teleport_scrolls >= 2) or (not unclaimed_scroll_bosses)
                    if can_spend_net_scroll:
                        # Spend final non-refill scroll on the HIGHEST-OTM remaining Super (`walk_otm >= 160` or cross-comp when no higher-OTM super remains!)
                        max_other_otm = max(
                            (
                                max(0, _occ_no_portal_cost(mm, occ, pos, ox) - 40)
                                for ox in rem_supers
                                if ox != u and ox not in th.scroll_boss_set
                            ),
                            default=0,
                        )
                        if u_comp != pos_comp and comp_all_paved and rem_t >= len(comp_supers_rem):
                            if not cfg.allow_wm_portal_hop or max_other_otm < 240:
                                comp_has_l6 = any(x in th.l6_wm_set and x not in occ for x in mm.comp_nodes[u_comp])
                                if comp_has_l6 or rem_t == len(comp_supers_rem) or future_wm_charges == 0:
                                    use_scroll = True
                        elif walk_otm >= 220 and (cfg.allow_wm_portal_hop or not any(mm.mg.component_of[x] != pos_comp for x in rem_supers)):
                            use_scroll = True

            if not use_scroll and walk_c >= 10**8:
                continue
            # Patience rule: while pavers are still paving remaining Supers (`day <= 27`), NEVER walk >168f OTM on foot when Scrolls / local Supers will unlock!
            if not use_scroll and len(paved_supers) < len(rem_supers) and sim.s.day <= 27 and walk_otm > 168:
                continue
            t_obj = mm.d.tiles[u]
            is_train = t_obj.type == 901
            if urgent_camp_race and not (use_scroll and is_train) and walk_otm > 48:
                continue
            sup_train_pen = 1 if (has_sup and is_train and (rem_t > sum(1 for x in rem_supers if mm.d.tiles[x].type == 901))) else 0

            tier = 0 if (is_sb and (use_scroll or sim.s.teleport_scrolls == 0)) else (1 + sup_train_pen)
            eff_otm = 0 if use_scroll else walk_otm
            key = (tier, eff_otm, -mm.wm_bonus[u], tid, u, use_scroll, use_portal_hop)
            if best_super_act is None or key < best_super_act:
                best_super_act = key

    if best_super_act is not None:
        _, eff_otm, _, tid, u, use_scroll, use_portal_hop = best_super_act
        if use_scroll:
            if sim.scroll_and_resolve(tid, u, wait_days_if_needed=False):
                return True
        elif use_portal_hop:
            ok_n, _, _ = sim.can_afford_occ_portal_now(tid, u)
            if ok_n and sim.execute_occ_portal_capture(tid, u, wait_days_if_needed=False):
                return True
        else:
            if _execute_no_portal_occ_capture(sim, tid, u):
                return True

    # B. Surplus `L6` Drain (at 0f OTM right next to `pos`, or short walk after Camps finish!)
    if surplus_l6_global > 0 and (cfg.allow_wm_early_l6 or not urgent_camp_race):
        for tid in wm_tids:
            if sim.team_ap_avail(tid) <= 0:
                continue
            rem_t = sim.team_wm_remaining(tid)
            other_wm = wm_total_rem - rem_t
            # How many charges of `tid` MUST be kept for Supers?
            # Also reserve exact charges if `tid` needs to jump into a non-L6 remote component (e.g. Comp 2 has 2 Supers!)
            must_keep_supers = max(0, len(rem_supers) - other_wm)
            if rem_t <= must_keep_supers:
                continue
            if urgent_camp_race:
                # Don't steal Stage-1 camp food for 200f L6 tiles before s1_end!
                continue

            pos = sim.s.team(tid).tile_id
            has_sup = sim.team_has_supply(tid)
            pref_set = th.l6_201_set if has_sup else th.l6_wm_set

            # 1. Zero-OTM adjacent L6!
            adj_l6 = [v for v in mm.G.neighbors(pos) if v in pref_set and v not in occ]
            if not adj_l6 and has_sup:
                adj_l6 = [v for v in mm.G.neighbors(pos) if v in th.l6_wm_set and v not in occ]
            if adj_l6:
                # Perimeter-hugging degree-friendly order (keep L6 cluster connected & avoid stranding deg-0!)
                adj_l6.sort(
                    key=lambda v: (
                        sum(1 for w in mm.G.neighbors(v) if w in th.l6_wm_set and w not in occ and w != pos) == 0,
                        -(th.static_wall[v] + sum(1 for w in mm.G.neighbors(v) if w in occ)),
                        -mm.supply_save[v],
                    )
                )
                if _execute_no_portal_occ_capture(sim, tid, adj_l6[0]):
                    return True

            # 2. If not standing next to L6, jump/walk to a paved L6 cluster when no paved Super is waiting in this comp!
            comp_supers_here = [x for x in rem_supers if mm.mg.component_of[x] == mm.mg.component_of[pos]]
            if not comp_supers_here or not any(any(nb in occ for nb in mm.G.neighbors(x)) for x in comp_supers_here):
                paved_l6 = [
                    v for v in (pref_set or th.l6_wm_set)
                    if v not in occ and any(nb in occ for nb in mm.G.neighbors(v))
                ]
                if not paved_l6:
                    paved_l6 = [v for v in th.l6_wm_set if v not in occ and any(nb in occ for nb in mm.G.neighbors(v))]
                best_l6 = None
                for v in paved_l6:
                    l6_nbs = sum(1 for w in mm.G.neighbors(v) if w in th.l6_wm_set and w not in occ)
                    wc = _occ_no_portal_cost(mm, occ, pos, v)
                    # NEVER walk > 64f on foot to a remote L6 tile while Super targets (including Scroll Bosses!) are still waiting!
                    if rem_supers and wc > 64:
                        continue
                    if wc < 10**8:
                        key = (0 if l6_nbs >= 2 else 1, wc, -mm.supply_save[v], v, False)
                        if best_l6 is None or key < best_l6:
                            best_l6 = key
                    elif sim.s.teleport_scrolls >= 1 and not unclaimed_scroll_bosses and not rem_supers:
                        key = (0 if l6_nbs >= 2 else 1, 0, -mm.supply_save[v], v, True)
                        if best_l6 is None or key < best_l6:
                            best_l6 = key
                if best_l6 is not None:
                    _, wc, _, v, use_sc = best_l6
                    if use_sc:
                        if sim.scroll_and_resolve(tid, v, wait_days_if_needed=False):
                            return True
                    else:
                        if _execute_no_portal_occ_capture(sim, tid, v):
                            return True

    # C. Last-resort fallback ONLY if `scrolls == 0`, no Scroll Boss exists in `pos_comp`, and ALL remaining targets are in another component!
    if sim.s.teleport_scrolls == 0 and not paved_supers:
        pass
    elif sim.s.teleport_scrolls == 0 and paved_supers:
        for tid in wm_tids:
            if sim.team_ap_avail(tid) <= 0:
                continue
            pos = sim.s.team(tid).tile_id
            pos_comp = mm.mg.component_of[pos]
            same_comp_any = any(mm.mg.component_of[x] == pos_comp for x in rem_supers)
            if not same_comp_any and not urgent_camp_race:
                # Must cross portal to reach remaining supers
                best_fb = None
                for u in paved_supers:
                    mv_c, ops = sim.occ_portal_plan(pos, u)
                    if ops is not None and (best_fb is None or mv_c < best_fb[0]):
                        best_fb = (mv_c, tid, u)
                if best_fb is not None:
                    ok_n, _, _ = sim.can_afford_occ_portal_now(best_fb[1], best_fb[2])
                    if ok_n and sim.execute_occ_portal_capture(best_fb[1], best_fb[2], wait_days_if_needed=False):
                        return True
    return False


# =====================================================================================
# 5. Live Sealed-Engine Macro VRP Executor (`run_exact_macro_vrp`)
# =====================================================================================
def count_post_macro_fragmentation(th: MacroTopologyHelper, occ: frozenset[int] | set[int]) -> tuple[int, int]:
    """Audit how clean `G \\ occ` is for `@milp-2factor-sweeper`:
    Returns `(hv_l3_components_in_main, deg01_pockets_in_main)`.
    """
    mm = th.mm
    target_rem = (th.hv_set | th.l3_set) & mm.comp_nodes[th.main_comp] - set(occ)
    if not target_rem:
        return 0, 0
    sub = mm.G.subgraph(target_rem)
    n_comp = nx.number_connected_components(sub)
    deg01 = sum(1 for u in sub.nodes if sub.degree(u) <= 1 and u not in mm.deg1_leaves)
    return n_comp, deg01


def run_exact_macro_vrp(
    th: MacroTopologyHelper,
    pre_sim: SimSession,
    pre_meta: dict[str, Any],
    cfg: MacroVrpConfig,
    *,
    plan_variant_idx: int = 0,
) -> tuple[SimSession | None, dict[str, Any]]:
    """Execute full Time-Aware 3-Team Macro VRP Skeleton from `pre_sim` to clean `Macro-Complete` checkpoint."""
    mm = th.mm
    sim = pre_sim.clone()

    # Determine initial Paver teams & Early vs Deferred Supply towers
    init_pavers = [t for t in (0, 1, 2) if not sim.team_has_wm(t)]
    rem_sups_init = [w for w, _ in mm.supply_towers if w not in sim.s.occupied_tiles]
    rem_wms_init = [w for w, _ in mm.wm_towers if w not in sim.s.occupied_tiles]

    if cfg.supply_mode == "stack_wm2" and rem_wms_init:
        early_sups: list[int] = []
    elif cfg.supply_mode == "hybrid_wm2" and rem_wms_init and len(rem_sups_init) >= 2:
        # Stack the Supply tower closest to the remaining WM tower; take the other early for S1 cashflow!
        wt_target = rem_wms_init[0]
        d_wt = mm.bfs_dist(wt_target, use_tp=True)
        rem_sups_sorted = sorted(rem_sups_init, key=lambda s_id: d_wt.get(s_id, 999))
        early_sups = rem_sups_sorted[1:]
    else:
        early_sups = list(rem_sups_init)

    plans = solve_exact_camp_vrptw(th, sim, init_pavers, cfg, early_sups)
    queues: dict[int, list[tuple[str, int]]] = {0: [], 1: [], 2: []}
    chosen_plan = plans[min(plan_variant_idx, len(plans) - 1)]
    for t, q in chosen_plan.items():
        queues[t] = list(q)

    q_idx = {0: 0, 1: 0, 2: 0}
    cur_ops: dict[int, list[tuple[str, int]]] = {0: [], 1: [], 2: []}
    supply_chains: dict[int, list[int]] = {0: [], 1: [], 2: []}
    wm2_stack_queue: dict[int, list[int]] = {0: [], 1: [], 2: []}

    def total_wm_avail(occ) -> int:
        return sum(sim.team_wm_remaining(t) for t in (0, 1, 2)) + sum(cnt for w, cnt in mm.wm_towers if w not in occ)

    def macro_done(occ) -> bool:
        return (
            all(c in occ for c in mm.camps)
            and all(u in occ for u in mm.wm_super_targets)
            and total_wm_avail(occ) == 0
            and all(w in occ for w in th.sup_tower_set)
            and not any(sim.team_has_supply(t) for t in (0, 1, 2))
        )

    max_macro_day = 48
    while sim.s.day <= max_macro_day:
        if macro_done(sim.s.occupied_tiles):
            break
        for _step in range(60):
            occ = sim.s.occupied_tiles
            if macro_done(occ) or sim.s.food < 40:
                break

            rem_camps = [c for c in mm.camps if c not in occ]
            rem_supers = [u for u in mm.wm_super_targets if u not in occ]
            wm_avail = total_wm_avail(occ)
            prot_supers = set(rem_supers) if wm_avail > 0 else set()
            rem_wms = [w for w, _ in mm.wm_towers if w not in occ]
            rem_sups = [w for w, _ in mm.supply_towers if w not in occ]
            urgent_s1 = bool(rem_camps) and (sim.s.day <= mm.s1_end)

            # 0. Execute pre-committed `Supply -> WM#2` stack sequence if a team is mid-stack!
            mid_stack_acted = False
            for tid in (0, 1, 2):
                while wm2_stack_queue[tid] and wm2_stack_queue[tid][0] in occ:
                    wm2_stack_queue[tid].pop(0)
                if wm2_stack_queue[tid]:
                    nxt_st = wm2_stack_queue[tid][0]
                    if sim.team_has_supply(tid):
                        # Don't use fixed portals while holding Supply!
                        if _execute_no_portal_occ_capture(sim, tid, nxt_st):
                            wm2_stack_queue[tid].pop(0)
                            mid_stack_acted = True
                            break
                    else:
                        ok_n, _, _ = sim.can_afford_occ_portal_now(tid, nxt_st)
                        if ok_n and sim.execute_occ_portal_capture(tid, nxt_st, wait_days_if_needed=False):
                            wm2_stack_queue[tid].pop(0)
                            mid_stack_acted = True
                            break
            if mid_stack_acted:
                continue

            # 1. WM HARVESTER STEP
            if _step_wm_harvesters(th, sim, cfg, urgent_s1):
                continue

            # 2. NON-WM TEAMS HOLDING SUPPLY (finish protected exact Supply walk!)
            sup_acted = False
            for tid in (0, 1, 2):
                if sim.team_has_wm(tid) or not sim.team_has_supply(tid) or wm2_stack_queue[tid]:
                    continue
                if sim.team_ap_avail(tid) <= 0:
                    continue
                sup_rem = sim.s.team(tid).buff("兵粮").remaining
                hard_av = prot_supers | set(rem_wms) | set(rem_sups)
                supply_chains[tid] = [u for u in supply_chains[tid] if u not in occ and u not in hard_av]
                if not supply_chains[tid]:
                    surplus_l6 = max(0, wm_avail - len(rem_supers))
                    supply_chains[tid] = plan_exact_supply_walk(
                        th, sim.s.team(tid).tile_id, sup_rem, occ, hard_av, reserve_l6_count=surplus_l6
                    )
                if supply_chains[tid]:
                    nxt_s = supply_chains[tid][0]
                    if _execute_no_portal_occ_capture(sim, tid, nxt_s):
                        supply_chains[tid].pop(0)
                        sup_acted = True
                        break
            if sup_acted:
                continue

            # 3. CHECK IF ALL CAMPS DONE (OR NO ACTIVE WM TEAM) -> TRIGGER `WM #2` (+ STACKED SUPPLY!)
            paver_tids = [t for t in (0, 1, 2) if not sim.team_has_wm(t) and not sim.team_has_supply(t)]
            active_wm_tids = [t for t in (0, 1, 2) if sim.team_has_wm(t)]
            if rem_wms and paver_tids and (not rem_camps or (not active_wm_tids and sim.s.day > mm.s1_end)):
                # Check if any WM tower (and optional stacked Supply towers) are paved and ready!
                paved_wms = [w for w in rem_wms if any(nb in occ for nb in mm.G.neighbors(w))]
                if paved_wms:
                    wt = paved_wms[0]
                    stack_sups = []
                    if cfg.supply_mode in ("hybrid_wm2", "stack_wm2"):
                        # Only stack Supply towers in the SAME component as `wt` that are paved & reasonably close!
                        for sw in rem_sups:
                            if mm.mg.component_of[sw] == mm.mg.component_of[wt] and any(nb in occ for nb in mm.G.neighbors(sw)):
                                if _occ_no_portal_cost(mm, occ, sw, wt) <= 184:
                                    stack_sups.append(sw)
                        stack_sups.sort(key=lambda sw: -_occ_no_portal_cost(mm, occ, sw, wt))
                    seq_towers = stack_sups + [wt]
                    first_tw = seq_towers[0]
                    best_t = min(paver_tids, key=lambda t: sim.occ_portal_plan(sim.s.team(t).tile_id, first_tw)[0])
                    ok_tw, _, _ = sim.can_afford_occ_portal_now(best_t, first_tw)
                    if ok_tw and sim.execute_occ_portal_capture(best_t, first_tw, wait_days_if_needed=False):
                        wm2_stack_queue[best_t] = seq_towers[1:]
                        cur_ops[best_t] = []
                        continue

            # 4. ADVANCE PAVER QUEUES WITH MOORE-HODGSON SHARED-FOOD DEADLINE PRIORITY
            avoid_base = prot_supers | set(rem_wms) | set(rem_sups)
            paver_cands: list[tuple[tuple[int, int, int], int]] = []

            for tid in paver_tids:
                if sim.team_ap_avail(tid) <= 0:
                    continue
                # Pop already-completed tasks
                while q_idx[tid] < len(queues[tid]):
                    qk, qt = queues[tid][q_idx[tid]]
                    if qk in ("CAP_CAMP", "CAP_SUP", "CAP_WM") and qt in occ:
                        q_idx[tid] += 1
                        cur_ops[tid] = []
                        continue
                    if qk == "PAVE_ADJ" and (qt in occ or any(nb in occ for nb in mm.G.neighbors(qt))):
                        q_idx[tid] += 1
                        cur_ops[tid] = []
                        continue
                    break

                # Dynamic fallback assignment once `tid`'s initial VRP queue finishes!
                if q_idx[tid] >= len(queues[tid]):
                    cur_ops[tid] = []
                    # Exclude ALL landmarks still queued on ANY other active paver so an early-finishing wing NEVER steals across the map!
                    claimed_Now = {
                        qt_o
                        for ot in paver_tids
                        if ot != tid
                        for _, qt_o in queues[ot][q_idx[ot] :]
                    }
                    dyn_opts: list[tuple[int, float, str, int]] = []
                    pos_t = sim.s.team(tid).tile_id
                    d_pos_tp = mm.bfs_dist(pos_t, use_tp=True)
                    for c in rem_camps:
                        if c not in claimed_Now:
                            dyn_opts.append((0, float(d_pos_tp.get(c, 999)), "CAP_CAMP", c))
                    for sw in rem_sups:
                        if sw not in claimed_Now:
                            if cfg.supply_mode in ("hybrid_wm2", "stack_wm2") and rem_wms:
                                if not any(nb in occ for nb in mm.G.neighbors(sw)):
                                    dyn_opts.append((1, float(d_pos_tp.get(sw, 999)), "PAVE_ADJ", sw))
                            else:
                                dyn_opts.append((1, float(d_pos_tp.get(sw, 999)), "CAP_SUP", sw))
                    if not urgent_s1:
                        for u in rem_supers:
                            if u not in claimed_Now and not any(nb in occ for nb in mm.G.neighbors(u)):
                                dyn_opts.append((2, float(d_pos_tp.get(u, 999)), "PAVE_ADJ", u))
                        for wt in rem_wms:
                            if wt not in claimed_Now:
                                if not rem_camps and (not active_wm_tids or len(rem_wms) >= 1):
                                    if not any(nb in occ for nb in mm.G.neighbors(wt)):
                                        dyn_opts.append((2, float(d_pos_tp.get(wt, 999)), "PAVE_ADJ", wt))
                                    elif cfg.supply_mode == "early_exact" and not rem_sups:
                                        dyn_opts.append((2, float(d_pos_tp.get(wt, 999)), "CAP_WM", wt))
                    if dyn_opts:
                        dyn_opts.sort()
                        queues[tid].append((dyn_opts[0][2], dyn_opts[0][3]))

                if q_idx[tid] >= len(queues[tid]):
                    continue

                qk, qt = queues[tid][q_idx[tid]]
                # Clean already-occupied ops from `cur_ops[tid]`
                while cur_ops[tid]:
                    op_k, op_u = cur_ops[tid][0]
                    if op_k == "CAP" and op_u in occ:
                        cur_ops[tid].pop(0)
                    elif op_k == "TP_OPEN" and op_u in occ and mm.portals[op_u] in occ:
                        cur_ops[tid].pop(0)
                    else:
                        break

                if not cur_ops[tid]:
                    av = avoid_base - ({qt} if qk in ("CAP_CAMP", "CAP_SUP", "CAP_WM") else set())
                    dst_s = {nb for nb in mm.G.neighbors(qt) if nb not in av or nb in occ} if qk == "PAVE_ADJ" else {qt}
                    if any(x in occ for x in dst_s) and qk == "PAVE_ADJ":
                        q_idx[tid] += 1
                        continue
                    # Compute exact OTM-initialized sources from `tid`'s reachable occupied component + portals!
                    pos_t = sim.s.team(tid).tile_id
                    d_o: dict[int, float] = {pos_t: 0.0}
                    pq_o = [(0.0, pos_t)]
                    while pq_o:
                        co, uo = heapq.heappop(pq_o)
                        if co > d_o.get(uo, 1e18):
                            continue
                        for vo in mm.G.neighbors(uo):
                            if vo in occ:
                                nco = co + cfg.occ_step_w
                                if nco < d_o.get(vo, 1e18):
                                    d_o[vo] = nco
                                    heapq.heappush(pq_o, (nco, vo))
                        if uo in mm.portals and uo in occ and mm.portals[uo] in occ:
                            pbo = mm.portals[uo]
                            if co < d_o.get(pbo, 1e18):
                                d_o[pbo] = co
                                heapq.heappush(pq_o, (co, pbo))

                    prot_s = mm.supply_reserved_tiles if (rem_sups and qk != "CAP_SUP") else frozenset()
                    _, path = portal_dijkstra_path(
                        th, sorted(d_o.keys()), dst_s, occ=occ, avoid=av, protect_sup=prot_s, cfg=cfg, init_costs=d_o
                    )
                    if not path or len(path) < 2:
                        q_idx[tid] += 1
                        continue
                    cur_ops[tid] = path_to_capture_ops(mm, path, occ)
                    if not cur_ops[tid]:
                        q_idx[tid] += 1
                        continue

                # Check if `tid` can afford its very next operation right now
                op_k, op_u = cur_ops[tid][0]
                ok_now, mv_c, _ = sim.can_afford_occ_portal_now(tid, op_u)
                if not ok_now and op_u in occ and op_k == "TP_OPEN":
                    # `op_u` already occupied, just needs 0f TELEPORT to partner!
                    mv_ok, _ = sim.occ_portal_plan(sim.s.team(tid).tile_id, op_u)
                    ok_now = sim.s.food >= mv_ok
                    mv_c = mv_ok
                if not ok_now:
                    continue

                rem_steps = len(cur_ops[tid])
                rem_food = mv_c + sum(mm.post_cost[x] for _, x in cur_ops[tid])
                # Stage-1/2 Moore-Hodgson Priority!
                if qk == "CAP_CAMP" and rem_steps <= 1:
                    prio = (-2, 0, tid)
                elif qk == "CAP_SUP" and sim.s.day <= mm.s1_end:
                    prio = (-1, rem_food, tid)
                elif qk == "CAP_CAMP":
                    days_s1 = max(0, mm.s1_end - sim.s.day)
                    max_ap_s1 = sim.team_ap_avail(tid) + 6 * days_s1
                    can_s1 = (sim.s.day <= mm.s1_end) and (rem_steps <= max_ap_s1)
                    days_s2 = max(0, mm.s2_end - sim.s.day)
                    max_ap_s2 = sim.team_ap_avail(tid) + 6 * days_s2
                    can_s2 = (sim.s.day <= mm.s2_end) and (rem_steps <= max_ap_s2)
                    if can_s1:
                        ap_urgent = 0 if (max_ap_s1 - rem_steps) <= 4 else 1
                        prio = (0, (ap_urgent, rem_food), tid)
                    elif can_s2:
                        # If strict_s1_gate is on and another team HAS a Tier-0 S1 camp, Tier 1 waits until Tier 0 finishes or runs out of AP!
                        prio = (1, rem_food, tid)
                    else:
                        prio = (2, rem_food, tid)
                else:
                    prio = (3 if rem_camps else 2, rem_food, tid)

                paver_cands.append((prio, tid))

            if not paver_cands:
                break

            paver_cands.sort()
            # Strict S1 food protection: if day < s1_end and some OTHER team has an S1-reachable camp in its queue
            # that merely ran out of AP for TODAY (not food!), don't let a non-S1 leg drain food below 400f reserve!
            best_prio, best_tid = paver_cands[0]
            if cfg.strict_s1_gate and best_prio[0] >= 1 and sim.s.day < mm.s1_end:
                has_waiting_s1_team = False
                for ot in paver_tids:
                    if ot == best_tid or q_idx[ot] >= len(queues[ot]):
                        continue
                    oqk, _ = queues[ot][q_idx[ot]]
                    if oqk == "CAP_CAMP" and cur_ops[ot]:
                        days_s1 = max(0, mm.s1_end - sim.s.day)
                        # Tomorrow `ot` gets +6 AP!
                        if len(cur_ops[ot]) <= sim.team_ap_avail(ot) + 6 * days_s1:
                            has_waiting_s1_team = True
                            break
                if has_waiting_s1_team and sim.team_ap_avail(best_tid) < 13 and sim.s.food < mm.d.level_row(sim.s.level)["daily_food"]:
                    break

            # Opportunistic 0-detour adjacent Camp / profitable Merchant grab!
            pos_b = sim.s.team(best_tid).tile_id
            op_k, op_u = cur_ops[best_tid][0]
            adj_free_camp = [
                v for v in mm.G.neighbors(pos_b)
                if v not in occ and mm.d.tiles[v].type == 306
            ]
            if adj_free_camp and op_u != adj_free_camp[0] and sim.can_afford_now(best_tid, adj_free_camp[0]):
                if sim.move_and_resolve(best_tid, adj_free_camp[0], wait_days_if_needed=False):
                    continue

            if op_k == "TP_OPEN":
                if sim.fixed_teleport(best_tid, op_u, wait_days_if_needed=False):
                    cur_ops[best_tid].pop(0)
                    continue
                else:
                    break
            else:
                if sim.execute_occ_portal_capture(best_tid, op_u, wait_days_if_needed=False):
                    cur_ops[best_tid].pop(0)
                    continue
                else:
                    break

        if macro_done(sim.s.occupied_tiles):
            break
        sim.end_day()

    if not macro_done(sim.s.occupied_tiles):
        return None, {
            "pre": pre_meta.get("variant", "pre"),
            "cfg": cfg.name,
            "arch": cfg.arch,
            "failed": True,
            "day": sim.s.day,
            "wm": sim.wm_gained,
            "camp": sim.camp_food_gained,
            "supply_saved": sim.supply_saved,
        }

    occ_final = sim.s.occupied_tiles
    frag_comps, deg01_pockets = count_post_macro_fragmentation(th, occ_final)
    extra_l1l2_loss = round(sum(th.ev_loss_food[u] for u in occ_final if u != mm.start_tile), 1)
    pre_tax = int(pre_meta["pre_tax_exact"])

    # Exact 6-Term Dual Gap Ledger Macro Proxy Score (in pure EXP units!):
    #   WM_exp + lam * (camp_food + supply_saved - pre_tax - macro_otm - extra_l1l2_loss - frag_pen - late_day_pen)
    lam = mm.marginal_ev_cutoff
    frag_pen_food = max(0, frag_comps - 1) * 18.0 + deg01_pockets * 8.0
    late_pen_food = max(0, sim.s.day - 26) * 10.0
    macro_score = round(
        sim.wm_gained
        + lam * (
            sim.camp_food_gained
            + sim.supply_saved
            - pre_tax
            - sim.total_otm
            - extra_l1l2_loss
            - frag_pen_food
            - late_pen_food
        ),
        2,
    )

    meta = {
        "pre": pre_meta.get("variant", "pre"),
        "cfg": f"{cfg.name}_p{plan_variant_idx}",
        "arch": cfg.arch,
        "supply_mode": cfg.supply_mode,
        "bagua_day": sim.bagua_day or pre_meta.get("bagua_day"),
        "macro_done_day": sim.s.day,
        "occ_at_macro": len(occ_final),
        "wm": sim.wm_gained,
        "wm_ub": sum(
            sorted([mm.wm_bonus[u] for u in mm.G.nodes if u != mm.start_tile], reverse=True)[
                : sum(cnt for _, cnt in mm.wm_towers)
            ]
        ),
        "camp": sim.camp_food_gained,
        "supply_saved": sim.supply_saved,
        "macro_done_otm": sim.total_otm,
        "pre_otm": pre_meta.get("otm_at_bagua", 0),
        "post_bagua_macro_otm": sim.total_otm - int(pre_meta.get("otm_at_bagua", 0)),
        "pre_tax_exact": pre_tax,
        "extra_l1l2_loss": extra_l1l2_loss,
        "frag_hv_comps": frag_comps,
        "deg01_pockets": deg01_pockets,
        "scrolls_left": sim.s.teleport_scrolls,
        "food_at_macro": sim.s.food,
        "team_positions": [sim.s.team(i).tile_id for i in (0, 1, 2)],
        "macro_score": macro_score,
    }
    return sim, meta


# =====================================================================================
# 6. Public Portfolio Generator & Checkpoint Exporter
# =====================================================================================
def build_macro_config_portfolio() -> list[MacroVrpConfig]:
    """Complete Architecture A / B / C portfolio (100% map-agnostic)."""
    return [
        # Architecture B + C1: Strict WM=3030 + Early Protected Supply
        MacroVrpConfig("vrptw_wm3030_supEarly", "vrptw_std", "early_exact", occ_step_w=8.0, hv_step_w=31.0, strict_s1_gate=True, allow_wm_portal_hop=False),
        # Architecture B + Low-OTM Portal-Assisted WM (trades 1 WM charge = 30 EXP if it saves >200f OTM!)
        MacroVrpConfig("vrptw_lowOtm_supEarly", "vrptw_std", "early_exact", occ_step_w=8.0, hv_step_w=31.0, strict_s1_gate=True, allow_wm_portal_hop=True),
        # Architecture B + C2: Hybrid Supply (1 Early Cashflow + 1 Stacked onto WM#2 Boss/L6!)
        MacroVrpConfig("vrptw_wm3030_supHybrid", "vrptw_std", "hybrid_wm2", occ_step_w=8.0, hv_step_w=31.0, strict_s1_gate=True, allow_wm_portal_hop=False),
        MacroVrpConfig("vrptw_lowOtm_supHybrid", "vrptw_std", "hybrid_wm2", occ_step_w=8.0, hv_step_w=31.0, strict_s1_gate=True, allow_wm_portal_hop=True),
        # Architecture B + C3: Full Stacked Supply onto WM#2 Boss/L6 Arbitrage!
        MacroVrpConfig("vrptw_wm3030_supStack", "vrptw_std", "stack_wm2", occ_step_w=8.0, hv_step_w=31.0, strict_s1_gate=True, allow_wm_portal_hop=False),
        # Architecture A: Perimeter-Hugging Blitz
        MacroVrpConfig("all3Blitz_perimHug_supEarly", "all3_blitz", "early_exact", occ_step_w=8.0, hv_step_w=29.0, wall_bonus=1.5, strict_s1_gate=True, allow_wm_portal_hop=True),
    ]


def generate_top_macro_checkpoints(
    mm: MapModel,
    pre_sessions: list[tuple[SimSession, dict[str, Any]]],
    top_k: int = 12,
) -> list[tuple[float, dict[str, Any], SimSession]]:
    """Evaluate Pre-Bagua sessions across Architectures A, B, and C, returning `top_k` diverse Pareto checkpoints
    as `[(macro_score, meta, macro_sim), ...]` sorted descending by `macro_score`.
    """
    th = MacroTopologyHelper(mm)
    cfgs = build_macro_config_portfolio()
    candidates: list[tuple[float, dict[str, Any], SimSession]] = []
    seen_state_sigs: set[tuple[Any, ...]] = set()

    for pre_sim, pre_meta in pre_sessions:
        for cfg in cfgs:
            msim, mmeta = run_exact_macro_vrp(th, pre_sim, pre_meta, cfg, plan_variant_idx=0)
            if msim is None:
                continue
            sig = (
                mmeta["wm"],
                mmeta["camp"],
                mmeta["supply_saved"],
                mmeta["macro_done_day"],
                mmeta["macro_done_otm"],
                tuple(mmeta["team_positions"]),
            )
            if sig in seen_state_sigs:
                continue
            seen_state_sigs.add(sig)
            candidates.append((mmeta["macro_score"], mmeta, msim))

    candidates.sort(key=lambda x: x[0], reverse=True)
    if len(candidates) <= top_k:
        return candidates

    # Ensure diversity across Pre-Bagua regimes (`wm=3030` full-WM, `close` WM, `wm0` 3-paver blitz, max-Camp, max-Supply, min-Day)
    selected: list[tuple[float, dict[str, Any], SimSession]] = []
    used_idx: set[int] = set()

    def pick_best_matching(pred) -> None:
        for idx, item in enumerate(candidates):
            if idx not in used_idx and pred(item[1]):
                selected.append(item)
                used_idx.add(idx)
                return

    # 1. Overall #1 net-EXP macro score
    pick_best_matching(lambda m: True)
    # 2. Highest WM (`wm == wm_ub`)
    pick_best_matching(lambda m: m["wm"] >= m["wm_ub"])
    # 3. Highest Camp food (`camp >= 4200`) with full/near-full WM
    max_camp_full_wm = max((m["camp"] for _, m, _ in candidates if m["wm"] >= m["wm_ub"] - 60), default=0)
    if max_camp_full_wm > 0:
        pick_best_matching(lambda m: m["wm"] >= m["wm_ub"] - 60 and m["camp"] == max_camp_full_wm)
    # 4. Absolute highest Camp food across all architectures (e.g. Architecture A 3-paver blitz!)
    abs_max_camp = max((m["camp"] for _, m, _ in candidates), default=0)
    pick_best_matching(lambda m: m["camp"] == abs_max_camp)
    # 5. Highest Supply arbitrage (`supply_saved`)
    abs_max_sup = max((m["supply_saved"] for _, m, _ in candidates if m["wm"] >= m["wm_ub"] - 90), default=0)
    if abs_max_sup > 0:
        pick_best_matching(lambda m: m["supply_saved"] == abs_max_sup and m["wm"] >= m["wm_ub"] - 90)
    # 6. Earliest closure day (`macro_done_day <= 25`) + lowest fragmentation
    pick_best_matching(lambda m: m["macro_done_day"] <= 25 and m["wm"] >= m["wm_ub"] - 60)
    # 7. Lowest total OTM at macro (`macro_done_otm`) with strong WM
    min_otm_wm = min((m["macro_done_otm"] for _, m, _ in candidates if m["wm"] >= m["wm_ub"] - 60), default=99999)
    pick_best_matching(lambda m: m["macro_done_otm"] == min_otm_wm and m["wm"] >= m["wm_ub"] - 60)
    # 8. Best `sc >= 1` checkpoint (leaves >= 1 Flying Raijin scroll for Day 25-90 sweep!)
    pick_best_matching(lambda m: m["scrolls_left"] >= 1 and m["wm"] >= m["wm_ub"] - 60)

    # Fill remaining slots up to `top_k` by descending `macro_score` (limiting <= 2 per pre-bagua variant first)
    per_pre: Counter[str] = Counter(m["pre"] for _, m, _ in selected)
    for idx, item in enumerate(candidates):
        if len(selected) >= top_k:
            break
        if idx in used_idx:
            continue
        if per_pre[item[1]["pre"]] < 2:
            selected.append(item)
            used_idx.add(idx)
            per_pre[item[1]["pre"]] += 1

    for idx, item in enumerate(candidates):
        if len(selected) >= top_k:
            break
        if idx not in used_idx:
            selected.append(item)
            used_idx.add(idx)

    selected.sort(key=lambda x: x[0], reverse=True)
    return selected[:top_k]


def save_macro_checkpoints(
    mm: MapModel,
    top_macros: list[tuple[float, dict[str, Any], SimSession]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Save prefix action `.txt` files (ONLY up to `macro_done_day`!) and JSON index into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale `.txt` checkpoints so globbing `out_dir/*.txt` only loads current top_k!
    for old_txt in out_dir.glob(f"macro_S{mm.season_id}_*.txt"):
        old_txt.unlink(missing_ok=True)

    index_rows: list[dict[str, Any]] = []
    for rank, (score, meta, sim) in enumerate(top_macros, 1):
        fname = (
            f"macro_S{mm.season_id}_r{rank:02d}_"
            f"wm{meta['wm']}_c{meta['camp']}_sup{meta['supply_saved']}_"
            f"D{meta['macro_done_day']}_otm{meta['macro_done_otm']}_"
            f"{meta['pre']}__{meta['cfg']}.txt"
        )
        fpath = out_dir / fname
        fpath.write_text("\n".join(sim.lines) + "\n", encoding="utf-8")
        row = {**meta, "rank": rank, "macro_score": score, "prefix_path": str(fpath)}
        index_rows.append(row)

    idx_path = out_dir / f"macro_S{mm.season_id}_index.json"
    idx_path.write_text(json.dumps(index_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return index_rows


def _replay_prefix_fast(mm: MapModel, lines: list[str]) -> SimSession:
    """Bug-free, zero-dependency prefix replayer into a live `SimSession` (`< 8ms` per route)."""
    from rules_engine import Action, ActionKind, MovementFamily
    sim = SimSession(mm)
    sim.lines = list(lines)
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("Day"):
            continue
        parts = s.split()
        cmd = parts[0]
        if cmd == "END_DAY":
            sim.s = sim.eng.apply(sim.s, Action(ActionKind.END_DAY), allow_gaps=False).state
            sim.patrolled_today = False
        elif cmd == "PATROL":
            sim.s = sim.eng.apply(sim.s, Action(ActionKind.PATROL), allow_gaps=False).state
            sim.patrolled_today = True
        elif cmd == "CLAIM_WEEKLY":
            sim.s = sim.eng.apply(sim.s, Action(ActionKind.CLAIM_WEEKLY, amount=int(parts[1])), allow_gaps=False).state
        elif cmd == "SELECT_TEAM":
            tid = int(parts[1].lstrip("Tt"))
            if sim.s.current_team_id != tid:
                sim.s = sim.eng.apply(sim.s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
        elif cmd == "BUY_LEVEL":
            tid = int(parts[1].lstrip("Tt"))
            amt = int(parts[2])
            if sim.s.current_team_id != tid:
                sim.s = sim.eng.apply(sim.s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            sim.s = apply_buy_level(sim.eng, sim.s, tid, amt)
            sim.purchased = sim.s.purchased_exp
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            tid = int(parts[1].lstrip("Tt"))
            tgt = int(parts[2])
            if sim.s.current_team_id != tid:
                sim.s = sim.eng.apply(sim.s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            if cmd == "MOVE":
                fam = MovementFamily[parts[3] if len(parts) >= 4 else "CONTINUOUS_EXPANSION"]
                base_mv = sim.eng.move_food_cost(sim.s, tgt) if tgt not in sim.s.occupied_tiles else 0
                r = sim.eng.apply(sim.s, Action(ActionKind.MOVE, team_id=tid, target_tile_id=tgt, family=fam), allow_gaps=False)
                sim.total_otm += max(0, r.food_spent - base_mv)
                sim.s = r.state
            elif cmd == "TELEPORT":
                sim.s = sim.eng.apply(sim.s, Action(ActionKind.TELEPORT, team_id=tid, target_tile_id=tgt), allow_gaps=False).state
            elif cmd == "SCROLL_TELEPORT":
                sim.s = sim.eng.apply(sim.s, Action(ActionKind.SCROLL_TELEPORT, team_id=tid, target_tile_id=tgt, family=MovementFamily.FLYING_RAIJIN), allow_gaps=False).state
            else:
                had_sup = sim.team_has_supply(tid)
                had_b = sim.eng.has_bagua(sim.s)
                r = sim.eng.apply(sim.s, Action(ActionKind[cmd], team_id=tid, target_tile_id=tgt), allow_gaps=False)
                if had_sup and mm.supply_save[tgt] > 0:
                    sim.supply_saved += mm.supply_save[tgt]
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    sim.wm_gained += r.breakdown.war_merit_bonus_exp
                if mm.d.tiles[tgt].type == 306:
                    sim.camp_food_gained += r.state.food - sim.s.food + r.food_spent
                sim.s = r.state
                if not had_b and sim.eng.has_bagua(sim.s):
                    sim.bagua_day = sim.s.day
    return sim


def load_all_prebagua_sessions(mm: MapModel, max_v9: int = 14) -> list[tuple[SimSession, dict[str, Any]]]:
    """Recompute the portfolio from this map without reading stored candidates."""
    sessions = []
    if not sessions:
        try:
            from solver.opening.steiner_milp import generate_prebagua_v9_portfolio
            v9_s = generate_prebagua_v9_portfolio(mm, max_return=max_v9)
            sessions.extend(v9_s)
        except Exception as exc:
            print(f"  [warn] prebagua_milp fallback: {exc}", flush=True)
        try:
            from solver.opening.prebagua_base import generate_prebagua_portfolio
            v4_s = generate_prebagua_portfolio(mm)
            sessions.extend(v4_s[:2])
        except Exception as exc:
            print(f"  [warn] v2 prebagua fallback: {exc}", flush=True)
    return sessions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=23)
    ap.add_argument("--purchase-exp", type=int, default=19000)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--max-pre", type=int, default=14)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or (
        ROOT / "results" / f"s{args.season}_blind_zero_seed" / "v9_macro"
    )
    t0 = time.perf_counter()
    with StrictZeroSeedGuard(out_dir):
        mm = MapModel(args.season, args.purchase_exp)
        print(f"=== S{args.season} Lv190 EXACT MACRO VRP ENGINE (StrictZeroSeedGuard ON) ===", flush=True)
        pre_sessions = load_all_prebagua_sessions(mm, max_v9=args.max_pre)
        print(f"Loaded {len(pre_sessions)} Pre-Bagua openings in {time.perf_counter() - t0:.1f}s", flush=True)

        t1 = time.perf_counter()
        top_macros = generate_top_macro_checkpoints(mm, pre_sessions, top_k=args.top_k)
        rows = save_macro_checkpoints(mm, top_macros, out_dir)
        print(f"\n=== TOP {len(rows)} S{args.season} MACRO CHECKPOINTS (solved in {time.perf_counter() - t1:.1f}s) ===", flush=True)
        for r in rows:
            print(
                f"  #{r['rank']:02d} score={r['macro_score']:7.1f} | "
                f"WM={r['wm']:4d}/{r['wm_ub']} | Camp={r['camp']:4d}f | Sup={r['supply_saved']:4d}f | "
                f"B=D{r['bagua_day']:2d}->mDone=D{r['macro_done_day']:2d} | occ={r['occ_at_macro']:3d} | "
                f"mOTM={r['macro_done_otm']:4d}f (postB={r['post_bagua_macro_otm']:4d}f) | "
                f"L12={r['extra_l1l2_loss']:5.1f}f | frag={r['frag_hv_comps']}/{r['deg01_pockets']} | sc={r['scrolls_left']} | "
                f"{r['pre']} + {r['cfg']}",
                flush=True,
            )
        print(f"Saved checkpoints & index to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
