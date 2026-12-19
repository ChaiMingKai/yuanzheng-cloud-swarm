"""Universal v6 Map-Agnostic Smooth-Polygon Multi-Start Articulation-Free 0-OTM Sweep Optimizer.

100% map-agnostic — zero hardcoded tile coordinates.
Core algorithmic upgrades over v5:
  1. Exact Food-Budgeted Smooth Unified Target Polygon (`build_smooth_target_set`):
     - Computes exact remaining food from `macro_sim` through Day 90.
     - Includes 100% of remaining HV tiles (L6/L5/L4/302-Merchants+bridges/303-Quizzes/203-Trials)
       PLUS a smooth, notch-filling contiguous subset of marginal L3 tiles sized to the food budget,
       leaving any excess uncaptured L3 tiles in ONE single contiguous outer corner (ZERO Swiss-cheese holes!).
     - Sweeping the unified smooth polygon eliminates jagged HV/L3 notches that caused 120+ tiny OTM jumps!
  2. Triangle-Tip + 2-Hop Articulation-Free Warnsdorff Peeler across 24 diverse geometries
     (live Voronoi, angular sectors, row/col bands, lawnmower zig-zags, spirals, free shared peel,
     both strict HV-first and unified-polygon-with-HV-priority!).
  3. Post-Sweep Unused-Scroll OTM Killer + Windowed Hamiltonian OTM Crusher + Exact Endgame Cashout.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Any

from solver.core.model import MapModel, SimSession
from solver.sweep.otm_tail import (
    append_endgame_cashout_to_lines,
    apply_unused_scroll_otm_killer,
    find_ham_path_fast,
    replay_and_score_lines,
)


@dataclass(frozen=True)
class SweepStrategy:
    name: str
    sector_mode: str         # "voronoi" | "none" | "ang0" | "ang60" | "row_band" | "col_band"
    peel_mode: str           # "warnsdorff" | "row_zig" | "col_zig" | "cw_spiral" | "ccw_spiral"
    unified_mode: str        # "smooth_unified" | "hv_soft_unified" | "strict_hv_first"


def estimate_remaining_food(mm: MapModel, sim: SimSession) -> int:
    """Project future food grants using the weekly calendar."""
    from solver.core.economics import projected_food
    return projected_food(mm, sim.s)


def build_smooth_target_set(
    mm: MapModel,
    sim: SimSession,
    hv_set: set[int],
    l3_set: set[int],
    *,
    l3_buffer_tiles: int = 18,
) -> tuple[set[int], set[int]]:
    """Select ALL remaining HV tiles + a smooth, notch-filling contiguous subset of L3 tiles matching food budget.
    Leaves any unbudgeted excess L3 tiles grouped together in ONE contiguous corner rather than scattering holes!
    Returns (unified_target_set, chosen_l3_set).
    """
    occ = sim.s.occupied_tiles
    rem_hv = hv_set - occ
    rem_l3 = l3_set - occ
    if not rem_l3:
        return set(rem_hv), set()

    rem_food = estimate_remaining_food(mm, sim)
    hv_cost = sum(mm.post_cost[u] for u in rem_hv)
    surplus = max(0, rem_food - hv_cost)
    l3_unit = next((mm.post_cost[u] for u in rem_l3), 136)
    k_l3 = min(len(rem_l3), max(0, surplus // max(1, l3_unit)) + l3_buffer_tiles)

    if k_l3 >= len(rem_l3):
        return rem_hv | rem_l3, set(rem_l3)

    # We want to EXCLUDE `n_drop = len(rem_l3) - k_l3` L3 tiles in ONE contiguous low-HV-contact corner!
    # Start peeling L3 tiles to DROP from the L3 tile with fewest HV neighbors (deepest inside pure-L3 region),
    # growing a single contiguous dropped blob via BFS so the KEPT `rem_hv | kept_l3` stays thick & notch-free!
    n_drop = len(rem_l3) - k_l3
    # Compute distance of each L3 tile from `rem_hv` (farthest from HV = safest to drop without splitting HV!)
    d_hv: dict[int, int] = {u: 0 for u in rem_hv}
    q = deque(rem_hv)
    while q:
        u = q.popleft()
        for v in mm.G.neighbors(u):
            if v not in d_hv and (v in rem_l3 or v in occ):
                d_hv[v] = d_hv[u] + 1
                q.append(v)

    # Seed the dropped blob at the rem_l3 tile with max distance from rem_hv (and min HV-neighbor count)!
    seed = max(
        rem_l3,
        key=lambda u: (
            d_hv.get(u, 99),
            -sum(1 for w in mm.G.neighbors(u) if w in rem_hv),
            -sum(1 for w in mm.G.neighbors(u) if w in occ),
        ),
    )
    dropped: set[int] = {seed}
    frontier = [v for v in mm.G.neighbors(seed) if v in rem_l3 and v not in dropped]
    # Grow `dropped` contiguously preferring highest `d_hv`, fewest `rem_hv` neighbors, and MOST `dropped` neighbors (compact ball!)
    while len(dropped) < n_drop and frontier:
        # Score frontier candidates
        best_v = max(
            frontier,
            key=lambda u: (
                sum(1 for w in mm.G.neighbors(u) if w in dropped),
                d_hv.get(u, 99),
                -sum(1 for w in mm.G.neighbors(u) if w in rem_hv),
            ),
        )
        frontier.remove(best_v)
        if best_v in dropped:
            continue
        # Quick check: don't drop a tile that is the sole bridge between two rem_hv neighbors
        hv_nbs = [w for w in mm.G.neighbors(best_v) if w in rem_hv]
        if len(hv_nbs) >= 2 and len(frontier) > 0:
            continue
        dropped.add(best_v)
        for nb in mm.G.neighbors(best_v):
            if nb in rem_l3 and nb not in dropped and nb not in frontier:
                frontier.append(nb)

    kept_l3 = rem_l3 - dropped
    return rem_hv | kept_l3, kept_l3


def _make_sectors(mm: MapModel, sim: SimSession, mode: str) -> dict[int, set[int]] | None:
    if mode == "none":
        return None
    nodes = list(mm.comp_nodes[mm.start_comp])
    sectors: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
    pts = {t.team_id: (mm.d.tiles[t.tile_id].row, mm.d.tiles[t.tile_id].col) for t in sim.s.teams}

    if mode == "voronoi":
        for u in nodes:
            ur, uc = mm.d.tiles[u].row, mm.d.tiles[u].col
            best_t = min((0, 1, 2), key=lambda tid: (ur - pts[tid][0]) ** 2 + (uc - pts[tid][1]) ** 2)
            sectors[best_t].add(u)
        return sectors

    if mode in ("ang0", "ang60"):
        avg_r = sum(mm.d.tiles[u].row for u in nodes) / len(nodes)
        avg_c = sum(mm.d.tiles[u].col for u in nodes) / len(nodes)
        off = 0.0 if mode == "ang0" else (math.pi / 3.0)
        sec_nodes: list[set[int]] = [set(), set(), set()]
        for u in nodes:
            a = (math.atan2(mm.d.tiles[u].row - avg_r, mm.d.tiles[u].col - avg_c) + off + 3 * math.pi) % (2 * math.pi)
            sec_nodes[int((a / (2 * math.pi)) * 3) % 3].add(u)
        centroids = [
            (sum(mm.d.tiles[u].row for u in sn) / max(1, len(sn)), sum(mm.d.tiles[u].col for u in sn) / max(1, len(sn)))
            for sn in sec_nodes
        ]
        best_p = min(
            itertools.permutations([0, 1, 2]),
            key=lambda p: sum((pts[tid][0] - centroids[p[tid]][0]) ** 2 + (pts[tid][1] - centroids[p[tid]][1]) ** 2 for tid in (0, 1, 2)),
        )
        return {tid: sec_nodes[best_p[tid]] for tid in (0, 1, 2)}

    if mode in ("row_band", "col_band"):
        vals = sorted(mm.d.tiles[u].row if mode == "row_band" else mm.d.tiles[u].col for u in nodes)
        c1, c2 = vals[len(vals) // 3], vals[(2 * len(vals)) // 3]
        bands: list[set[int]] = [set(), set(), set()]
        for u in nodes:
            val = mm.d.tiles[u].row if mode == "row_band" else mm.d.tiles[u].col
            bands[0 if val <= c1 else (1 if val <= c2 else 2)].add(u)
        centroids = [
            (sum(mm.d.tiles[u].row for u in bn) / max(1, len(bn)), sum(mm.d.tiles[u].col for u in bn) / max(1, len(bn)))
            for bn in bands
        ]
        best_p = min(
            itertools.permutations([0, 1, 2]),
            key=lambda p: sum((pts[tid][0] - centroids[p[tid]][0]) ** 2 + (pts[tid][1] - centroids[p[tid]][1]) ** 2 for tid in (0, 1, 2)),
        )
        return {tid: bands[best_p[tid]] for tid in (0, 1, 2)}
    return None


def _is_local_cut_vertex(mm: MapModel, v: int, pool: set[int], pos: int) -> bool:
    """Fast 2-hop local articulation check inside `pool \\ {pos, v}`."""
    nbs = [w for w in mm.G.neighbors(v) if w in pool and w != pos]
    if len(nbs) <= 1:
        return False
    seen = {nbs[0]}
    q = deque([(nbs[0], 0)])
    while q:
        u, dd = q.popleft()
        if dd >= 2:
            continue
        for w in mm.G.neighbors(u):
            if w in pool and w != pos and w != v and w not in seen:
                seen.add(w)
                q.append((w, dd + 1))
    return any(nb not in seen for nb in nbs)


def pick_articulation_free_step(
    sim: SimSession,
    mm: MapModel,
    tid: int,
    hv_comp: set[int],
    l3_comp: set[int],
    *,
    avoid: set[int],
    reserved_leaves: set[int],
    sector_pref: set[int] | None,
    strat: SweepStrategy,
    center_rc: tuple[float, float],
) -> int | None:
    """Triangle-Tip + 2-Hop Articulation-Free 0-OTM Step Picker."""
    occ = sim.s.occupied_tiles
    pos = sim.s.team(tid).tile_id
    rem_hv = (hv_comp - occ) - avoid
    rem_l3 = (l3_comp - occ) - avoid

    def score_adj(pool: set[int], *, prefer_hv_tie: bool = False) -> int | None:
        adj = [v for v in mm.G.neighbors(pos) if v in pool]
        if not adj:
            return None
        rem_nbs_map = {v: [w for w in mm.G.neighbors(v) if w in pool and w != pos] for v in adj}
        adj_set = set(adj)

        best_v = None
        best_key = None
        cr, cc = center_rc
        for v in adj:
            rn = rem_nbs_map[v]
            deg = len(rn)
            is_res = 1 if (v in reserved_leaves and len(adj) > 1) else 0
            is_dead = 1 if (deg == 0 and len(adj) > 1) else 0
            is_tri_tip = -1 if (deg == 1 and rn[0] in adj_set) else 0
            strands_tip = sum(1 for u in adj if u != v and len(rem_nbs_map[u]) == 1 and rem_nbs_map[u][0] == v)
            is_cut = 1 if (deg >= 2 and _is_local_cut_vertex(mm, v, pool, pos)) else 0
            wall_touch = sum(1 for w in mm.G.neighbors(v) if w in occ or w not in pool)
            in_sec = 0 if (sector_pref is None or v in sector_pref) else 1
            deg_tier = 0 if deg == 1 else (1 if deg == 2 else (2 if deg >= 3 else 3))

            t = mm.d.tiles[v]
            if strat.peel_mode == "row_zig":
                geo = (t.row, t.col if (t.row % 2 == 0) else -t.col)
            elif strat.peel_mode == "col_zig":
                geo = (t.col, t.row if (t.col % 2 == 0) else -t.row)
            elif strat.peel_mode == "cw_spiral":
                geo = (math.atan2(t.row - cr, t.col - cc), -((t.row - cr) ** 2 + (t.col - cc) ** 2))
            elif strat.peel_mode == "ccw_spiral":
                geo = (-math.atan2(t.row - cr, t.col - cc), -((t.row - cr) ** 2 + (t.col - cc) ** 2))
            else:
                geo = (-wall_touch, -mm.ev_ratio[v])

            hv_tie = (0 if v in rem_hv else 1) if prefer_hv_tie else 0
            is_merch = -1 if t.type == 302 else 0
            key = (is_res, is_dead, in_sec, is_tri_tip, strands_tip, is_cut, deg_tier, deg, hv_tie, -wall_touch, is_merch, geo)
            if best_key is None or key < best_key:
                best_key = key
                best_v = v
        if best_v is not None and sim.can_afford_now(tid, best_v):
            return best_v
        return -1

    # Mode 1: Smooth Unified Polygon (HV + smooth-budgeted L3 swept as ONE thick notch-free polygon!)
    if strat.unified_mode in ("smooth_unified", "hv_soft_unified"):
        pool_all = rem_hv | rem_l3
        if pool_all:
            res = score_adj(pool_all, prefer_hv_tie=(strat.unified_mode == "hv_soft_unified"))
            if res == -1:
                return None
            if res is not None:
                return res
            # Stuck -> hop over shortest occupied path (or 0-OTM unbudgeted L3 if any) to nearest boundary tile in pool_all (prefer HV if any!)
            q = deque([(pos, 0)])
            vis = {pos}
            cands: list[tuple[int, int, int, int, int, int]] = []
            min_d = 999
            while q:
                u, dd = q.popleft()
                if dd > min_d + 2 or dd > 38:
                    break
                for v in mm.G.neighbors(u):
                    if v in occ:
                        if v not in vis:
                            vis.add(v)
                            q.append((v, dd + 1))
                    elif v in pool_all:
                        in_sec = 0 if (sector_pref is None or v in sector_pref) else 1
                        if dd < min_d:
                            min_d = dd
                        if dd <= min_d + 2:
                            deg = sum(1 for w in mm.G.neighbors(v) if w in pool_all)
                            deg_pref = 0 if deg == 1 else (1 if deg == 2 else (3 if deg == 0 else 2))
                            hv_p = 0 if v in rem_hv else 1
                            cands.append((in_sec, dd, hv_p, deg_pref, deg, v))
            if cands:
                cands.sort()
                for _, _, _, _, _, v in cands[:8]:
                    if sim.can_afford_now(tid, v):
                        return v
        return None

    # Mode 2: Strict HV-First (0-OTM HV peel -> 0-OTM L3 bridge to next HV -> 0-OTM L3 peel)
    if rem_hv:
        res = score_adj(rem_hv)
        if res == -1:
            return None
        if res is not None:
            return res

        dist: dict[int, float] = {pos: 0.0}
        first_unocc: dict[int, int] = {}
        pq: list[tuple[float, int]] = [(0.0, pos)]
        best_cand: tuple[float, int, int] | None = None
        while pq:
            cost, u = heapq.heappop(pq)
            if cost > dist.get(u, 1e18):
                continue
            if best_cand is not None and cost > best_cand[0] + 12.0:
                break
            for v in mm.G.neighbors(u):
                if v in avoid:
                    continue
                if v in rem_hv:
                    sec_pen = 0.0 if (sector_pref is None or v in sector_pref) else 10.0
                    hdeg = sum(1 for w in mm.G.neighbors(v) if w in rem_hv)
                    merch_bonus = -4.0 if mm.d.tiles[v].type == 302 else 0.0
                    sc = cost + sec_pen + (0.0 if hdeg <= 2 else 2.5) + merch_bonus
                    step_tile = first_unocc.get(u, v)
                    if best_cand is None or sc < best_cand[0]:
                        best_cand = (sc, step_tile, v)
                    continue
                if v in occ:
                    w_e = 13.0
                    fu = first_unocc.get(u)
                elif v in rem_l3:
                    w_e = 3.0
                    fu = first_unocc.get(u, v)
                else:
                    w_e = 22.0
                    fu = first_unocc.get(u, v)
                nc = cost + w_e
                if nc < dist.get(v, 1e18):
                    dist[v] = nc
                    if fu is not None:
                        first_unocc[v] = fu
                    heapq.heappush(pq, (nc, v))
        if best_cand is not None:
            step_tile = best_cand[1]
            if sim.can_afford_now(tid, step_tile):
                return step_tile
            return None

    if rem_l3:
        res = score_adj(rem_l3)
        if res == -1:
            return None
        if res is not None:
            return res
        q = deque([(pos, 0)])
        vis = {pos}
        cands2: list[tuple[int, int, int, int, int]] = []
        min_d = 999
        while q:
            u, dd = q.popleft()
            if dd > min_d + 2 or dd > 36:
                break
            for v in mm.G.neighbors(u):
                if v in occ:
                    if v not in vis:
                        vis.add(v)
                        q.append((v, dd + 1))
                elif v in rem_l3:
                    in_sec = 0 if (sector_pref is None or v in sector_pref) else 1
                    if dd < min_d:
                        min_d = dd
                    if dd <= min_d + 2:
                        deg = sum(1 for w in mm.G.neighbors(v) if w in rem_l3)
                        deg_pref = 0 if deg == 1 else (1 if deg == 2 else (3 if deg == 0 else 2))
                        cands2.append((in_sec, dd, deg_pref, deg, v))
        if cands2:
            cands2.sort()
            for _, _, _, _, v in cands2[:8]:
                if sim.can_afford_now(tid, v):
                    return v
    return None


def default_sweep_strategies() -> list[SweepStrategy]:
    return [
        # Smooth Unified Polygon (eliminates jagged HV/L3 notches -> ultra-low OTM!)
        SweepStrategy("vor_warn_smooth", "voronoi", "warnsdorff", "smooth_unified"),
        SweepStrategy("vor_rowzig_smooth", "voronoi", "row_zig", "smooth_unified"),
        SweepStrategy("vor_colzig_smooth", "voronoi", "col_zig", "smooth_unified"),
        SweepStrategy("vor_cw_smooth", "voronoi", "cw_spiral", "smooth_unified"),
        SweepStrategy("vor_ccw_smooth", "voronoi", "ccw_spiral", "smooth_unified"),
        SweepStrategy("none_warn_smooth", "none", "warnsdorff", "smooth_unified"),
        SweepStrategy("none_rowzig_smooth", "none", "row_zig", "smooth_unified"),
        SweepStrategy("none_cw_smooth", "none", "cw_spiral", "smooth_unified"),
        SweepStrategy("ang0_warn_smooth", "ang0", "warnsdorff", "smooth_unified"),
        SweepStrategy("ang60_warn_smooth", "ang60", "warnsdorff", "smooth_unified"),
        SweepStrategy("rowband_warn_smooth", "row_band", "warnsdorff", "smooth_unified"),
        SweepStrategy("colband_warn_smooth", "col_band", "warnsdorff", "smooth_unified"),
        # HV-Soft-Unified (thick polygon with HV tiebreak so final tiles left over are L3!)
        SweepStrategy("vor_warn_hvsoft", "voronoi", "warnsdorff", "hv_soft_unified"),
        SweepStrategy("vor_rowzig_hvsoft", "voronoi", "row_zig", "hv_soft_unified"),
        SweepStrategy("none_warn_hvsoft", "none", "warnsdorff", "hv_soft_unified"),
        SweepStrategy("ang0_warn_hvsoft", "ang0", "warnsdorff", "hv_soft_unified"),
        SweepStrategy("rowband_warn_hvsoft", "row_band", "warnsdorff", "hv_soft_unified"),
        SweepStrategy("colband_warn_hvsoft", "col_band", "warnsdorff", "hv_soft_unified"),
        # Strict HV-First (guarantees 100% HV even on tight budgets)
        SweepStrategy("vor_warn_strict", "voronoi", "warnsdorff", "strict_hv_first"),
        SweepStrategy("vor_cw_strict", "voronoi", "cw_spiral", "strict_hv_first"),
        SweepStrategy("none_warn_strict", "none", "warnsdorff", "strict_hv_first"),
        SweepStrategy("rowband_warn_strict", "row_band", "warnsdorff", "strict_hv_first"),
        SweepStrategy("colband_warn_strict", "col_band", "warnsdorff", "strict_hv_first"),
        SweepStrategy("ang60_warn_strict", "ang60", "warnsdorff", "strict_hv_first"),
    ]


def run_sweep_from_checkpoint(
    mm: MapModel,
    macro_sim: SimSession,
    hv_set: set[int],
    l3_set: set[int],
    strat: SweepStrategy,
) -> tuple[SimSession, dict[str, Any]]:
    """Run clean smooth-polygon articulation-free sweep from a Macro-Complete SimSession through Day 90."""
    from solver.macro.macro_sweep_base import _run_endgame_frontier_polish

    sim = macro_sim.clone()
    if strat.unified_mode in ("smooth_unified", "hv_soft_unified"):
        _, chosen_l3 = build_smooth_target_set(mm, sim, hv_set, l3_set, l3_buffer_tiles=16)
    else:
        chosen_l3 = set(l3_set)

    sectors = _make_sectors(mm, sim, strat.sector_mode)
    reserved_leaves = {u for u in mm.deg1_leaves if u in (hv_set | chosen_l3)}
    remote_comp_set = set(mm.remote_comps)
    comp_exits: dict[int, list[tuple[int, int, int]]] = {c: [] for c in mm.comp_nodes}
    for a, b in mm.inter_portals:
        ca, cb = mm.mg.component_of[a], mm.mg.component_of[b]
        comp_exits[ca].append((a, b, cb))
        comp_exits[cb].append((b, a, ca))

    comp_centers: dict[int, tuple[float, float]] = {}
    for c, nodes in mm.comp_nodes.items():
        comp_centers[c] = (
            sum(mm.d.tiles[u].row for u in nodes) / len(nodes),
            sum(mm.d.tiles[u].col for u in nodes) / len(nodes),
        )

    done = False
    while sim.s.day <= mm.season_days and not done:
        tp_today: set[tuple[int, int]] = set()
        for _ in range(55):
            if sim.s.food < 40:
                if sim.s.day >= mm.season_days:
                    done = True
                else:
                    sim.end_day()
                break
            acted = False
            occ = sim.s.occupied_tiles
            for tid in (0, 1, 2):
                pos = sim.s.team(tid).tile_id
                pos_comp = mm.mg.component_of[pos]
                comp_hv = hv_set & mm.comp_nodes[pos_comp]
                comp_l3 = chosen_l3 & mm.comp_nodes[pos_comp]

                if pos_comp in remote_comp_set:
                    if (comp_hv | comp_l3) - occ:
                        nxt = pick_articulation_free_step(
                            sim, mm, tid, comp_hv, comp_l3,
                            avoid=set(), reserved_leaves=reserved_leaves,
                            sector_pref=None, strat=strat, center_rc=comp_centers[pos_comp],
                        )
                        if nxt is not None and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                            acted = True
                            continue
                        continue
                    # Remote comp 100% cleared -> exit via closest portal to an uncleared comp!
                    best_ex = None
                    for pa, pb, bc in comp_exits.get(pos_comp, []):
                        if (tid, pa) in tp_today or pa not in occ:
                            continue
                        rem_b = len((hv_set & mm.comp_nodes[bc]) - occ)
                        if bc in remote_comp_set and rem_b == 0:
                            continue
                        key = (0 if (bc in remote_comp_set and rem_b > 0) else 1, sim.occ_portal_plan(pos, pa)[0], pa, pb)
                        if best_ex is None or key < best_ex:
                            best_ex = key
                    if best_ex is not None:
                        _, _, pa, pb = best_ex
                        if sim.fixed_teleport(tid, pa, wait_days_if_needed=False):
                            tp_today.add((tid, pa))
                            tp_today.add((tid, pb))
                            acted = True
                            continue
                    continue

                # If an uncleared remote comp has NO team inside it, send the closest team through its entry portal!
                entered_rem = False
                for rc in mm.remote_comps:
                    rem_rc = (hv_set & mm.comp_nodes[rc]) - occ
                    if rem_rc and not any(mm.mg.component_of[sim.s.team(t).tile_id] == rc for t in (0, 1, 2)):
                        for pa, pb, cb in comp_exits.get(pos_comp, []):
                            if cb == rc and pa in occ and (tid, pa) not in tp_today:
                                c_pa, _ = sim.occ_portal_plan(pos, pa)
                                # Only enter if we are closest team to `pa`!
                                min_other = min(
                                    (sim.occ_portal_plan(sim.s.team(t).tile_id, pa)[0] for t in (0, 1, 2) if t != tid),
                                    default=10**9,
                                )
                                if c_pa <= min_other and c_pa <= 120:
                                    if sim.fixed_teleport(tid, pa, wait_days_if_needed=False):
                                        tp_today.add((tid, pa))
                                        tp_today.add((tid, pb))
                                        acted = True
                                        entered_rem = True
                                        break
                        if entered_rem:
                            break
                if entered_rem:
                    continue

                sec = sectors[tid] if sectors is not None else None
                nxt = pick_articulation_free_step(
                    sim, mm, tid, comp_hv, comp_l3,
                    avoid=set(), reserved_leaves=reserved_leaves,
                    sector_pref=sec, strat=strat, center_rc=comp_centers[pos_comp],
                )
                if nxt is not None and sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                    acted = True
                    continue

                # If our smooth `chosen_l3` finished with surplus food, expand into remaining `l3_set`!
                if not ((comp_hv | comp_l3) - occ):
                    extra_l3 = (l3_set & mm.comp_nodes[pos_comp]) - occ
                    if extra_l3:
                        nxt2 = pick_articulation_free_step(
                            sim, mm, tid, set(), extra_l3,
                            avoid=set(), reserved_leaves=reserved_leaves,
                            sector_pref=sec, strat=strat, center_rc=comp_centers[pos_comp],
                        )
                        if nxt2 is not None and sim.move_and_resolve(tid, nxt2, wait_days_if_needed=False):
                            acted = True
                            continue

            if not acted:
                if sim.s.day >= mm.season_days:
                    _run_endgame_frontier_polish(sim, mm)
                    done = True
                    break
                sim.end_day()
                break
        else:
            if sim.s.day >= mm.season_days:
                _run_endgame_frontier_polish(sim, mm)
                done = True
            else:
                sim.end_day()

    sim.close_remaining_days()
    return sim, {
        "sweep": strat.name,
        "pure_exp": sim.pure_exp(),
        "food_left": sim.s.food,
        "otm": sim.total_otm,
        "wm": sim.wm_gained,
        "camp": sim.camp_food_gained,
        "supply_saved": sim.supply_saved,
        "occ": len(sim.s.occupied_tiles),
        "scrolls_left": sim.s.teleport_scrolls,
    }


def apply_windowed_ham_otm_crusher(mm: MapModel, lines: list[str], *, min_day: int = 20, max_iters: int = 50) -> list[str]:
    """Post-process route lines:
      1. Unused-Scroll OTM Killer
      2. Windowed Hamiltonian re-sequencing around every post-macro OTM jump >= 16f
      3. Exact Endgame Frontier Cashout
    """
    cur_lines = apply_unused_scroll_otm_killer(mm, list(lines))
    ok, st = replay_and_score_lines(mm, cur_lines)
    if not ok:
        return cur_lines

    special_types = {202, 304, 305, 306, 901}
    for _it in range(max_iters):
        team_caps: dict[int, list[tuple[int, int, int, int, int]]] = {0: [], 1: [], 2: []}
        cur_d = 1
        i = 0
        while i < len(cur_lines):
            ln = cur_lines[i].strip()
            if ln == "END_DAY":
                cur_d += 1
                i += 1
                continue
            if cur_d >= min_day and ln.startswith("MOVE T") and i + 1 < len(cur_lines):
                parts = ln.split()
                tid = int(parts[1][1:])
                tgt = int(parts[2])
                fam = parts[3]
                nxt_ln = cur_lines[i + 1].strip()
                if nxt_ln.startswith(("OCCUPY ", "TRADE ")) and mm.d.tiles[tgt].type not in special_types:
                    is_otm = 1 if fam == "OWN_TERRITORY_MOVE" else 0
                    team_caps[tid].append((cur_d, i, i + 1, tgt, is_otm))
                    i += 2
                    continue
            i += 1

        improved = False
        for tid in (0, 1, 2):
            caps = team_caps[tid]
            otm_pos = [k for k, c in enumerate(caps) if c[4] == 1]
            for k in otm_pos:
                for win_back, win_fwd in ((4, 8), (6, 10), (8, 12), (2, 12), (10, 6)):
                    lo = max(1, k - win_back)
                    hi = min(len(caps) - 1, k + win_fwd)
                    if hi - lo < 4 or hi - lo > 22:
                        continue
                    span_lo = caps[lo - 1][2] + 1
                    span_hi = caps[hi][2]
                    if any(
                        f" T{tid} " in cur_lines[li] and any(cur_lines[li].strip().startswith(p) for p in ("TELEPORT", "SCROLL_TELEPORT", "TRAIN"))
                        for li in range(span_lo, span_hi + 1)
                    ):
                        continue
                    prev_tile = caps[lo - 1][3]
                    next_tile = caps[hi + 1][3] if hi + 1 < len(caps) else None
                    win_tiles = [caps[j][3] for j in range(lo, hi + 1)]
                    sub_G = mm.G.subgraph(set(win_tiles))
                    starts = [u for u in win_tiles if mm.G.has_edge(prev_tile, u)]
                    ends = {u for u in win_tiles if mm.G.has_edge(u, next_tile)} if next_tile is not None else None
                    if not starts or (ends is not None and not ends):
                        continue
                    hp = None
                    for st_u in starts:
                        hp = find_ham_path_fast(sub_G, st_u, ends, max_nodes=25000)
                        if hp is not None:
                            break
                    if hp is None or hp == win_tiles:
                        continue
                    new_lines = list(cur_lines)
                    for idx_w, new_u in enumerate(hp):
                        _, mv_i, op_i, _, _ = caps[lo + idx_w]
                        new_lines[mv_i] = f"MOVE T{tid} {new_u} CONTINUOUS_EXPANSION"
                        t_u = mm.d.tiles[new_u]
                        new_lines[op_i] = f"{'TRADE' if t_u.type == 302 else 'OCCUPY'} T{tid} {new_u}"
                    if next_tile is not None and mm.G.has_edge(hp[-1], next_tile):
                        new_lines[caps[hi + 1][1]] = f"MOVE T{tid} {next_tile} CONTINUOUS_EXPANSION"
                    ok2, st2 = replay_and_score_lines(mm, new_lines)
                    if ok2 and st2["otm"] < st["otm"] and st2["pure_exp"] >= st["pure_exp"]:
                        cur_lines = new_lines
                        st = st2
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    cur_lines = append_endgame_cashout_to_lines(mm, cur_lines)
    return cur_lines
