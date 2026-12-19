"""Map-Agnostic Low-OTM Sector-Trail Macro & Coupled Live WM Planner.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).

Core architecture:
  1. Sector-Committed Open-Trail VRP with S1/S2 Deadline Awareness:
     Partitions unclaimed camps, super-target gates, and unclaimed WM towers into
     contiguous, non-overlapping sector trails across free pavers so teams sweep
     cleanly along map boundaries without ping-ponging across occupied territory.
  2. Boundary-Hugging Articulation-Aware Paving:
     Prices fresh tiles with `ev_loss`, wall-hugging, `articulation_points` of both
     `fresh` and `fresh & high_yield` (preserving low `pure_hv_components`), and strict
     negative-EV (`203_L1` / over-bridged `302`) avoidance.
  3. On-Route 0-OTM Supply Harvesting & Early Scroll-Unfreeze:
     Grabs Supply towers strictly on-route (zero large detours) and spends charges
     along forward paving paths; optionally unfreezes a pre-Bagua WM carrier via an
     early 0-OTM scroll onto an L6-adjacent scroll boss to gain a 3rd S2 camp paver.
  4. Exact Coupled Live-Graph Multi-Carrier WM + Scroll + Mid-Tour L6 Drain DP:
     Solves the exact 2-carrier post-Bagua WM tour on the LIVE occupied+portal graph,
     supporting mid-tour 0-loss L6 drains before scrolling to low-level termini,
     optional fresh L5/L6 bridge paving when net-EV positive, and hard `rem_wm == 0`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import itertools
from math import ceil, inf
from typing import Any

import networkx as nx

from solver.core.model import MapModel, SimSession
from solver.macro.merit_tours import drain_residual_wm
from solver.macro.wings import WingMacro, net_positive_high_tiles
from solver.macro.wm_planner import _get_geo, solve_wm_scroll_dp

_INF_INT = 10**8



@dataclass(frozen=True)
class SectorMacroConfig:
    name: str
    urgency: float = 9.5                # fresh tile base urgency (keeps paths tight & direct: D31..34!)
    interior_w: float = 1.6             # regional high-yield interior penalty (keeps hvC <= 14!)
    cut_strength: float = 1.5           # gentle econ-articulation guard (avoids snaking detours)
    occ_mult: float = 1.95              # multiplier on occupied-step cost during paving (low ord OTM!)
    s1_focus_pad: int = 2               # focus on camps only until day <= s1_end + pad, then single-pass VRP!
    camp_lateness_w: float = 0.25       # linear lateness weight on camps inside unified VRP
    s1_cliff_w: float = 65.0            # VRP penalty per camp missing S1 deadline
    s2_cliff_w: float = 220.0           # VRP penalty per camp missing S2 deadline (0-S3 target!)
    makespan_w: float = 0.35            # VRP balance weight across teams
    supply_mode: str = "post_s1"        # "on_route" | "post_s1" | "post_s2"
    supply_max_otm: int = 88            # max occupied-walk OTM food to enter a high-save Supply chain
    early_unfreeze: bool = True         # unfreeze Carrier #1 early if L6 scroll boss opens & viable
    prioritize_scroll_gate: bool = False  # pull nearest L6 scroll-boss gate ahead in S1/S2
    wm_l5_bridge: bool = True           # allow WM carriers to pave fresh L5/L6 shortcuts if net+EV
    sector_bias: int = 0                # deterministic tie-break perturbation for sector diversity
    park_wm_max_steps: int = 10         # only walk to park next to open WM tower if within this dist


def _neg_ev_avoid_set(mm: MapModel) -> set[int]:
    cached = getattr(mm, "_v11_neg_ev_avoid", None)
    if cached is not None:
        return cached
    nph = net_positive_high_tiles(mm)
    lam = mm.marginal_ev_cutoff
    avoid = {m for m in mm.merchants if m not in nph} | {
        u for u in mm.G if mm.d.tiles[u].type == 203 and mm.ev_ratio[u] < lam - 1e-6
    }
    setattr(mm, "_v11_neg_ev_avoid", avoid)
    return avoid


def _merchant_cp_ok(sim: SimSession) -> bool:
    return sim.can_trade()


def _is_open(mm: MapModel, occ: set[int] | frozenset[int], u: int) -> bool:
    return u in occ or any(nb in occ for nb in mm.G.neighbors(u))


def _occ_portal_dists(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    src: int,
    *,
    max_hops: int = 2,
    allow_target_set: set[int] | None = None,
) -> list[dict[int, tuple[int, int]]]:
    """Exact live occupied-territory + occupied-portal distances from `src` by fixed-portal hop count.

    Returns `layers[h][u] = (otm_food, steps)` to reach tile `u` (which is either in `occ`
    or in `allow_target_set` adjacent to `occ`) using AT MOST `h` fixed-portal hops.
    Note: stepping onto an unoccupied `u in allow_target_set` pays 0 OTM on that final step
    (its move_unocc is paid by `move_and_resolve` regardless of origin); intermediate occupied
    steps pay `walk = mm.eng._bagua_move_occ`.
    """
    walk = int(mm.eng._bagua_move_occ)
    portals = mm.portals
    adj = mm.G
    allowed = allow_target_set or set()

    # layer 0: pure occupied walk (0 portal hops)
    d0: dict[int, int] = {src: 0}
    pq: list[tuple[int, int]] = [(0, src)]
    while pq:
        du, u = heapq.heappop(pq)
        if du != d0[u]:
            continue
        if u != src and u not in occ:
            continue
        for v in adj.neighbors(u):
            if v in occ:
                nd = du + walk
                if nd < d0.get(v, _INF_INT):
                    d0[v] = nd
                    heapq.heappush(pq, (nd, v))
            elif v in allowed:
                # Final step onto unoccupied target pays 0 OTM!
                nd = du
                if nd < d0.get(v, _INF_INT):
                    d0[v] = nd

    layers_raw: list[dict[int, int]] = [d0]
    for _ in range(max_hops):
        prev = layers_raw[-1]
        cur = dict(prev)
        pq = []
        for pa, pb in portals.items():
            if pa in occ and pa in prev:
                nd = prev[pa]
                if pb in occ or pb in allowed:
                    if nd < cur.get(pb, _INF_INT):
                        cur[pb] = nd
                        if pb in occ:
                            heapq.heappush(pq, (nd, pb))
        while pq:
            du, u = heapq.heappop(pq)
            if du != cur[u]:
                continue
            for v in adj.neighbors(u):
                if v in occ:
                    nd = du + walk
                    if nd < cur.get(v, _INF_INT):
                        cur[v] = nd
                        heapq.heappush(pq, (nd, v))
                elif v in allowed:
                    nd = du
                    if nd < cur.get(v, _INF_INT):
                        cur[v] = nd
        layers_raw.append(cur)

    return [{u: (c, c // max(1, walk)) for u, c in layer.items()} for layer in layers_raw]


def _live_occ_portal_path_with_hop_cap(
    sim: SimSession,
    src: int,
    dst: int,
    *,
    max_hops: int,
) -> tuple[int, int, list[tuple[str, int]]] | None:
    """Exact minimum-OTM occupied+portal path from `src` to `dst` using <= `max_hops` portal hops.

    Returns `(otm_food, hops_used, ops)` where `ops` are `('TP', pa)` and final `('CAP'|'MOV', dst)`.
    """
    mm = sim.mm
    occ = sim.s.occupied_tiles
    walk = int(mm.eng._bagua_move_occ)
    if src == dst:
        return 0, 0, []
    if dst in mm.G.neighbors(src):
        return (walk if dst in occ else 0), 0, [("MOV" if dst in occ else "CAP", dst)]

    dist: dict[tuple[int, int], int] = {(src, 0): 0}
    par: dict[tuple[int, int], tuple[int, int, str] | None] = {(src, 0): None}
    pq: list[tuple[int, int, int]] = [(0, 0, src)]
    best_goal: tuple[int, int] | None = None

    while pq:
        cost, h, u = heapq.heappop(pq)
        if cost > dist.get((u, h), _INF_INT):
            continue
        if u == dst:
            best_goal = (u, h)
            break
        if u != src and u not in occ:
            continue
        for v in mm.G.neighbors(u):
            if v == dst:
                nc = cost + (walk if dst in occ else 0)
                if nc < dist.get((v, h), _INF_INT):
                    dist[(v, h)] = nc
                    par[(v, h)] = (u, h, "STEP")
                    heapq.heappush(pq, (nc, h, v))
            elif v in occ:
                nc = cost + walk
                if nc < dist.get((v, h), _INF_INT):
                    dist[(v, h)] = nc
                    par[(v, h)] = (u, h, "STEP")
                    heapq.heappush(pq, (nc, h, v))
        if h < max_hops and u in mm.portals and u in occ:
            pb = mm.portals[u]
            if pb in occ or pb == dst:
                if cost < dist.get((pb, h + 1), _INF_INT):
                    dist[(pb, h + 1)] = cost
                    par[(pb, h + 1)] = (u, h, "TP")
                    heapq.heappush(pq, (cost, h + 1, pb))

    if best_goal is None:
        return None
    gu, gh = best_goal
    tps: list[int] = []
    cur: tuple[int, int] | None = (gu, gh)
    while cur is not None and par[cur] is not None:
        pu, ph, kind = par[cur]  # type: ignore[misc]
        if kind == "TP":
            tps.append(pu)
        cur = (pu, ph)
    tps.reverse()
    ops: list[tuple[str, int]] = [("TP", pa) for pa in tps]
    ops.append(("MOV" if dst in occ else "CAP", dst))
    return dist[best_goal], gh, ops


def _fresh_wm_bridge_path(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    src: int,
    dst: int,
    *,
    max_fresh_wm: int,
    avoid: set[int],
    min_level: int = 5,
) -> list[tuple[int, float, int, list[int]]]:
    """Find Pareto-optimal 0-portal-hop paths from `src` to `dst` using 1..`max_fresh_wm` fresh L5/L6 tiles.

    Returns list of `(fresh_used, extra_wm_exp_loss, otm_food, fresh_seq_before_dst)`.
    Note: `src` and `dst` are already accounted for; only intermediate fresh L5/L6 tiles consume WM charges.
    """
    if max_fresh_wm <= 0:
        return []
    walk = int(mm.eng._bagua_move_occ)
    lam = mm.marginal_ev_cutoff
    max_wm = mm.max_normal_wm
    # Eligible intermediate fresh tiles: high-level 201 tiles (L5/L6) with WM bonus!
    fresh_elig = {
        u for u in mm.G.nodes
        if u not in occ and u != dst and u not in avoid
        and mm.d.tiles[u].type == 201 and mm.d.tiles[u].level >= min_level and mm.wm_bonus[u] > 0
    }
    if not fresh_elig:
        return []

    # Bounded state Dijkstra over (u, fresh_used) minimizing total_loss_exp = otm*lam + wm_delta_exp
    best_exp: dict[tuple[int, int], float] = {(src, 0): 0.0}
    best_meta: dict[tuple[int, int], tuple[int, float]] = {(src, 0): (0, 0.0)}  # (otm_food, wm_loss_exp)
    par: dict[tuple[int, int], tuple[int, int] | None] = {(src, 0): None}
    pq: list[tuple[float, int, int]] = [(0.0, 0, src)]
    cap_exp = 160.0  # prune overly long bridges quickly

    while pq:
        loss, k, u = heapq.heappop(pq)
        if loss > best_exp.get((u, k), inf) + 1e-9 or loss > cap_exp:
            continue
        if u == dst:
            continue
        otm_u, wml_u = best_meta[(u, k)]
        for v in mm.G.neighbors(u):
            if v == dst:
                if k > 0 and loss + 1e-9 < best_exp.get((dst, k), inf):
                    best_exp[(dst, k)] = loss
                    best_meta[(dst, k)] = (otm_u, wml_u)
                    par[(dst, k)] = (u, k)
            elif v in occ:
                n_otm = otm_u + walk
                nl = n_otm * lam + wml_u
                if nl + 1e-9 < best_exp.get((v, k), inf) and nl <= cap_exp:
                    best_exp[(v, k)] = nl
                    best_meta[(v, k)] = (n_otm, wml_u)
                    par[(v, k)] = (u, k)
                    heapq.heappush(pq, (nl, k, v))
            elif v in fresh_elig and k < max_fresh_wm:
                dw = float(max(0, max_wm - mm.wm_bonus[v])) + max(0.0, mm.post_cost[v] * lam - mm.base_exp[v])
                n_wml = wml_u + dw
                nl = otm_u * lam + n_wml
                if nl + 1e-9 < best_exp.get((v, k + 1), inf) and nl <= cap_exp:
                    best_exp[(v, k + 1)] = nl
                    best_meta[(v, k + 1)] = (otm_u, n_wml)
                    par[(v, k + 1)] = (u, k)
                    heapq.heappush(pq, (nl, k + 1, v))

    out: list[tuple[int, float, int, list[int]]] = []
    for k in range(1, max_fresh_wm + 1):
        if (dst, k) not in best_exp:
            continue
        otm_f, wml_e = best_meta[(dst, k)]
        seq: list[int] = []
        cur: tuple[int, int] | None = (dst, k)
        while cur is not None:
            prev = par[cur]
            if prev is not None and cur[0] != dst and cur[0] not in occ:
                seq.append(cur[0])
            cur = prev
        seq.reverse()
        out.append((k, wml_e, otm_f, seq))
    return out


def _best_local_drain_chain(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    start_pos: int,
    count: int,
    *,
    min_level: int = 6,
    avoid: set[int],
) -> list[int] | None:
    """Find a contiguous 0-OTM chain of `count` fresh tiles of level >= `min_level` starting adjacent to `start_pos`."""
    if count <= 0:
        return []
    elig = {
        u for u in mm.G.nodes
        if u not in occ and u not in avoid
        and mm.d.tiles[u].type == 201 and mm.d.tiles[u].level >= min_level and mm.wm_bonus[u] > 0
    }
    firsts = [v for v in mm.G.neighbors(start_pos) if v in elig]
    if not firsts:
        return None
    # Beam search length `count` preferring highest wm_bonus and boundary tiles (low fresh degree -> clean sweep!)
    beam: list[tuple[float, int, tuple[int, ...]]] = []
    for v in firsts:
        deg_f = sum(1 for nb in mm.G.neighbors(v) if nb not in occ)
        sc = float(mm.wm_bonus[v]) * 10.0 - 0.15 * deg_f
        beam.append((sc, v, (v,)))
    for _ in range(count - 1):
        nxt = []
        for sc, loc, path in beam:
            for v in mm.G.neighbors(loc):
                if v in elig and v not in path:
                    deg_f = sum(1 for nb in mm.G.neighbors(v) if nb not in occ and nb not in path)
                    nxt.append((sc + float(mm.wm_bonus[v]) * 10.0 - 0.15 * deg_f, v, path + (v,)))
        if not nxt:
            return None
        nxt.sort(reverse=True)
        beam = []
        per_end: dict[int, int] = {}
        for item in nxt:
            v = item[1]
            if per_end.get(v, 0) < 3:
                per_end[v] = per_end.get(v, 0) + 1
                beam.append(item)
                if len(beam) >= 36:
                    break
    return list(beam[0][2]) if beam else None


def execute_live_coupled_wm_harvest(
    sim: SimSession,
    *,
    allow_l5_bridge: bool = True,
    min_bridge_level: int = 5,
    prefer_max: bool = False,
) -> bool:
    """Solve and execute the exact coupled multi-carrier WM + Scroll + Mid-Tour L6 Drain harvest on live `sim`!

    Handles:
      - Any unclaimed WM tower (activates it with the closest free team, paying minimal OTM).
      - All unclaimed super-targets (bosses + training grounds) using exact live occupied+portal DP.
      - Mid-tour 0-OTM L6 draining at L6-adjacent super-targets BEFORE scrolling to low-level termini!
      - Optional fresh L5/L6 bridge shortcuts when spare WM charges make them strictly net-EV positive.
      - Hard `rem_wm == 0` terminal drain via `drain_residual_wm`.
    """
    mm = sim.mm
    geo = _get_geo(mm)
    lam = geo.lam
    occ = sim.s.occupied_tiles
    neg_avoid = _neg_ev_avoid_set(mm)
    supers = sorted(set(mm.wm_super_targets) - occ)
    unclaimed_wts = sorted(w for w, _ in mm.wm_towers if w not in occ)
    active_carriers = sorted(t.team_id for t in sim.s.teams if t.unlocked and sim.team_has_wm(t.team_id))

    if not supers and not unclaimed_wts:
        if active_carriers:
            dr = drain_residual_wm(sim, max_charges=10, prefer_max=prefer_max)
            if dr is not None:
                sim.__dict__.update(dr.__dict__)
                return True
        return True

    # Ensure every unclaimed super and unclaimed WM tower is open (adjacent to occupied)!
    if any(not _is_open(mm, occ, u) for u in supers) or any(not _is_open(mm, occ, w) for w in unclaimed_wts):
        return False

    # Assign unclaimed WM towers to closest free teams (only if needed or remaining supers > active charges)
    free_teams = [t.team_id for t in sim.s.teams if t.unlocked and not sim.team_has_wm(t.team_id)]
    # Virtual carrier roles: active carriers + unclaimed WM towers (each mapped to best free team)
    wt_to_free: dict[int, int] = {}
    wt_entry_otm: dict[int, int] = {}
    used_free: set[int] = set()
    for w in unclaimed_wts:
        cands = [t for t in free_teams if t not in used_free]
        if not cands:
            continue
        best_t = min(cands, key=lambda t: (sim.occ_portal_plan(sim.s.team(t).tile_id, w)[0], t))
        wt_to_free[w] = best_t
        wt_entry_otm[w] = sim.occ_portal_plan(sim.s.team(best_t).tile_id, w)[0]
        used_free.add(best_t)

    # Build up to 2 carrier slots for exact DP: (role_id, start_pos, init_charges, is_tower, team_id)
    roles: list[tuple[int, int, int, bool, int]] = []
    for tid in active_carriers:
        roles.append((tid, sim.s.team(tid).tile_id, sim.team_wm_remaining(tid), False, tid))
    for w in unclaimed_wts:
        if w in wt_to_free:
            roles.append((-w, w, dict(mm.wm_towers)[w], True, wt_to_free[w]))

    if not roles:
        return False
    # If > 2 roles (unlikely on standard 2-WT maps), keep top 2 by charges
    roles = roles[:2]
    while len(roles) < 2:
        roles.append((99, mm.start_tile, 0, False, -1))

    nS = len(supers)
    full = (1 << nS) - 1
    nodes: list[int] = list(supers)
    nidx: dict[int, int] = {u: i for i, u in enumerate(nodes)}
    for _, pos, chg, _, _ in roles:
        if chg > 0 and pos not in nidx:
            nidx[pos] = len(nodes)
            nodes.append(pos)
    done_idx = len(nodes)

    avoid_bridge = set(mm.wm_super_targets) | set(dict(mm.wm_towers)) | set(dict(mm.supply_towers)) | set(mm.camps) | neg_avoid
    allow_targets = set(supers)
    hop_debit = geo.hop_debit
    wm_max = float(geo.wm_max)
    scroll_cap = geo.scroll_cap
    ovf_loss = float(geo.move_unocc) * lam

    # Precompute live occupied+portal transitions AND optional fresh L5/L6 bridge transitions!
    # trans[src_i][dst_i] = list of (kind, extra_charges, otm_food, hops, loss_exp, payload)
    walk_cost = int(mm.eng._bagua_move_occ)
    occ_portal_pairs = [(pa, pb) for pa, pb in mm.portals.items() if pa in occ and pb in occ]
    pb_d0: dict[int, dict[int, tuple[int, int]]] = {}
    pb_exit_bridges: dict[tuple[int, int], list[tuple[int, float, int, list[int]]]] = {}
    if allow_l5_bridge and occ_portal_pairs:
        for _, pb in occ_portal_pairs:
            if pb not in pb_d0:
                pb_d0[pb] = _occ_portal_dists(mm, occ, pb, max_hops=0, allow_target_set=allow_targets)[0]
                for dst in supers:
                    if dst in pb_d0[pb] and pb_d0[pb][dst][0] >= 2 * walk_cost:
                        pb_exit_bridges[(pb, dst)] = _fresh_wm_bridge_path(
                            mm, occ, pb, dst, max_fresh_wm=4, avoid=avoid_bridge, min_level=min_bridge_level
                        )

    trans: list[list[list[tuple[str, int, int, int, float, Any]]]] = []
    for u in nodes:
        layers = _occ_portal_dists(mm, occ, u, max_hops=2, allow_target_set=allow_targets)
        entry_bridges_u: dict[int, list[tuple[int, float, int, list[int]]]] = {}
        if allow_l5_bridge and occ_portal_pairs:
            for pa, _ in occ_portal_pairs:
                if pa not in entry_bridges_u and pa in layers[0] and layers[0][pa][0] >= 2 * walk_cost:
                    entry_bridges_u[pa] = _fresh_wm_bridge_path(
                        mm, occ, u, pa, max_fresh_wm=4, avoid=avoid_bridge, min_level=min_bridge_level
                    )
        row: list[list[tuple[str, int, int, int, float, Any]]] = []
        for dst in supers:
            opts: list[tuple[str, int, int, int, float, Any]] = []
            best_otm = _INF_INT
            best_hop1_otm = _INF_INT
            for h in range(3):
                if dst in layers[h]:
                    otm_f, _ = layers[h][dst]
                    if h == 1 and otm_f < best_hop1_otm:
                        best_hop1_otm = otm_f
                    if otm_f < best_otm:
                        best_otm = otm_f
                        hb = h * hop_debit
                        opts.append(("PORTAL" if h > 0 else "WALK", hb, otm_f, h, otm_f * lam + hb * wm_max, ()))
            # Optional fresh L5/L6 bridge (0 portal hops!) ONLY if strictly net-EV cheaper than pure occupied walk!
            if allow_l5_bridge and best_otm >= 2 * walk_cost:
                bridges = _fresh_wm_bridge_path(
                    mm, occ, u, dst, max_fresh_wm=5, avoid=avoid_bridge, min_level=min_bridge_level
                )
                for fk, wml_e, b_otm, fseq in bridges:
                    bloss = b_otm * lam + wml_e
                    if b_otm + walk_cost <= best_otm and bloss < best_otm * lam - 0.25:
                        opts.append(("BRIDGE", fk, b_otm, 0, bloss, tuple(fseq)))
            # Optional 1-portal-hop + entry/exit fresh L5/L6 bridge!
            if allow_l5_bridge and occ_portal_pairs:
                best_pb_by_chg: dict[int, tuple[str, int, int, int, float, Any]] = {}
                for pa, pb in occ_portal_pairs:
                    if pa not in layers[0] or dst not in pb_d0.get(pb, {}):
                        continue
                    base_e_otm = layers[0][pa][0]
                    base_x_otm = pb_d0[pb][dst][0]
                    e_cands: list[tuple[int, float, int, tuple[int, ...]]] = [(0, 0.0, base_e_otm, ())]
                    for fk, wml_e, b_otm, fseq in entry_bridges_u.get(pa, ()):
                        # Stepping from last fresh bridge tile onto occupied portal pad `pa` pays +walk_cost!
                        adj_otm = b_otm + walk_cost
                        if adj_otm + walk_cost <= base_e_otm:
                            e_cands.append((fk, wml_e, adj_otm, tuple(fseq)))
                    x_cands: list[tuple[int, float, int, tuple[int, ...]]] = [(0, 0.0, base_x_otm, ())]
                    for fk, wml_e, b_otm, fseq in pb_exit_bridges.get((pb, dst), ()):
                        if b_otm + walk_cost <= base_x_otm:
                            x_cands.append((fk, wml_e, b_otm, tuple(fseq)))
                    for ek, ewml, eotm, eseq in e_cands:
                        for xk, xwml, xotm, xseq in x_cands:
                            if ek == 0 and xk == 0:
                                continue
                            if ek + xk > 5:
                                continue
                            if eseq and xseq and (set(eseq) & set(xseq)):
                                continue
                            tot_otm = eotm + xotm
                            if tot_otm + walk_cost > min(base_e_otm + base_x_otm, best_hop1_otm):
                                continue
                            ex_chg = hop_debit + ek + xk
                            bloss = tot_otm * lam + hop_debit * wm_max + ewml + xwml
                            ref_loss = min(best_hop1_otm, base_e_otm + base_x_otm) * lam + hop_debit * wm_max
                            if bloss < ref_loss - 0.25:
                                prev = best_pb_by_chg.get(ex_chg)
                                if prev is None or bloss < prev[4] - 1e-9:
                                    best_pb_by_chg[ex_chg] = (
                                        "PORTAL_BRIDGE",
                                        ex_chg,
                                        tot_otm,
                                        1,
                                        bloss,
                                        (pa, eseq, xseq),
                                    )
                opts.extend(best_pb_by_chg.values())
            row.append(opts)
        trans.append(row)

    # Precompute which super-targets have an adjacent fresh L6 cluster (for 0-loss mid-tour drain!)
    l6_adj_cap: list[int] = []
    for u in nodes:
        if any(
            nb not in occ and nb not in avoid_bridge and mm.d.tiles[nb].type == 201 and mm.d.tiles[nb].level == 6
            for nb in mm.G.neighbors(u)
        ):
            # Find max contiguous fresh L6 component size adjacent to u
            seen_l6 = set()
            dq = deque(
                nb for nb in mm.G.neighbors(u)
                if nb not in occ and nb not in avoid_bridge and mm.d.tiles[nb].type == 201 and mm.d.tiles[nb].level == 6
            )
            seen_l6.update(dq)
            while dq and len(seen_l6) < 10:
                x = dq.popleft()
                for y in mm.G.neighbors(x):
                    if y not in seen_l6 and y not in occ and y not in avoid_bridge and mm.d.tiles[y].type == 201 and mm.d.tiles[y].level == 6:
                        seen_l6.add(y)
                        dq.append(y)
            l6_adj_cap.append(len(seen_l6))
        else:
            l6_adj_cap.append(0)

    # Precompute terminal drain cost from every node using live `occ`!
    max_r = max(roles[0][2], roles[1][2], 1)
    drain_tbl: list[list[list[tuple[int, float, dict[str, Any]]]]] = []
    for u in nodes:
        rl: list[list[tuple[int, float, dict[str, Any]]]] = [[]]
        for r in range(1, max_r + 1):
            opts_d = geo.drain_options(u, r, occupied=occ)
            # If u is directly adjacent to enough fresh L6 tiles, guarantee a 0-OTM 0-loss L6 drain option!
            if l6_adj_cap[nidx[u]] >= r:
                opts_d = [{
                    "action": "DRAIN", "at": u, "mode": "L6_LOCAL", "charges": r,
                    "l5_drains": 0, "low_drains": 0, "otm_food": 0, "portal_burns": 0,
                    "scrolls_used": 0, "loss_exp": 0.0,
                }]
            rl.append([(o["scrolls_used"], o["loss_exp"], o) for o in opts_d])
        drain_tbl.append(rl)

    # Only physically connected occupied approaches can become flight legs.
    can_fly = []
    for origin in nodes:
        actor = sim.s.unlocked_team_ids[0]
        probe = sim.s.clone()
        probe.team(actor).tile_id = origin
        probe.occupied_tiles.add(origin)
        targets = sim.eng.flying_targets(probe, actor)
        can_fly.append([u in targets for u in supers])
    gain_sc = [1 if u in geo.scroll_bosses else 0 for u in supers]

    def pack(m: int, p1: int, r1: int, p2: int, r2: int, sc: int) -> int:
        return (m << 24) | (p1 << 19) | (r1 << 14) | (p2 << 9) | (r2 << 4) | sc

    p1_0 = nidx[roles[0][1]] if roles[0][2] > 0 else done_idx
    p2_0 = nidx[roles[1][1]] if roles[1][2] > 0 else done_idx
    st0 = pack(0, p1_0, roles[0][2], p2_0, roles[1][2], sim.s.teleport_scrolls)

    dist: dict[int, float] = {st0: 0.0}
    par: dict[int, tuple[int | None, Any]] = {st0: (None, None)}
    pq: list[tuple[float, int]] = [(0.0, st0)]
    best_goal: int | None = None

    while pq:
        cost, st = heapq.heappop(pq)
        if cost > dist[st] + 1e-9:
            continue
        m = st >> 24
        p1 = (st >> 19) & 31
        r1 = (st >> 14) & 31
        p2 = (st >> 9) & 31
        r2 = (st >> 4) & 31
        sc = st & 15

        if m == full and r1 == 0 and r2 == 0:
            best_goal = st
            break

        if m == full:
            o1s = drain_tbl[p1][r1] if r1 > 0 else [None]
            o2s = drain_tbl[p2][r2] if r2 > 0 else [None]
            for o1 in o1s:
                sc1 = o1[0] if o1 else 0
                for o2 in o2s:
                    sc2 = o2[0] if o2 else 0
                    if sc1 + sc2 > sc:
                        continue
                    nc = cost + (o1[1] if o1 else 0.0) + (o2[1] if o2 else 0.0)
                    nst = pack(full, done_idx, 0, done_idx, 0, sc - sc1 - sc2)
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        par[nst] = (st, ("FINAL_DRAIN", o1[2] if o1 else None, o2[2] if o2 else None))
                        heapq.heappush(pq, (nc, nst))
            continue

        rem_s = nS - m.bit_count()
        if r1 + r2 < rem_s:
            continue

        # Mid-tour 0-loss L6 drain option when standing at an L6-adjacent super-target BEFORE scrolling!
        # Only branch when carrier has spare charges AND scroll is available (prevents state blowup!).
        if sc >= 1:
            for who, px, rx, other_r in ((0, p1, r1, r2), (1, p2, r2, r1)):
                spare_here = min(rx - 1, rx + other_r - rem_s)
                if rx > 1 and spare_here > 0 and px < len(l6_adj_cap) and l6_adj_cap[px] >= 1:
                    # Try draining 1..min(spare_here, l6_adj_cap[px]) charges right here at 0 loss!
                    max_d = min(spare_here, l6_adj_cap[px])
                    for d_cnt in (1, max_d) if max_d > 1 else (1,):
                        nrx = rx - d_cnt
                        # Only allow mid-tour drain followed immediately by a SCROLL to an unclaimed super
                        for i in range(nS):
                            bit = 1 << i
                            if m & bit or not can_fly[px][i]:
                                continue
                            nm = m | bit
                            nr_after = nrx - 1
                            if nr_after < 0 or nr_after + other_r < rem_s - 1:
                                continue
                            nsc = sc - 1 + gain_sc[i]
                            nc = cost + (ovf_loss if nsc > scroll_cap else 0.0)
                            nsc = min(scroll_cap, nsc)
                            npx = done_idx if nr_after == 0 else i
                            nst = pack(nm, npx, nr_after, p2, r2, nsc) if who == 0 else pack(nm, p1, r1, npx, nr_after, nsc)
                            if nc + 1e-9 < dist.get(nst, inf):
                                dist[nst] = nc
                                par[nst] = (st, ("MID_DRAIN_SCROLL", who, nodes[px], d_cnt, supers[i]))
                                heapq.heappush(pq, (nc, nst))

        # Standard walk / portal / bridge / scroll moves to next super-target
        for i in range(nS):
            bit = 1 << i
            if m & bit:
                continue
            nm = m | bit
            gsc = gain_sc[i]
            for who, px, rx, other_r in ((0, p1, r1, r2), (1, p2, r2, r1)):
                if rx <= 0:
                    continue
                for kind, ex_chg, otm_f, hops, bloss, fseq in trans[px][i]:
                    nr = rx - 1 - ex_chg
                    if nr < 0 or nr + other_r < rem_s - 1:
                        continue
                    nsc = sc + gsc
                    nc = cost + bloss + (ovf_loss if nsc > scroll_cap else 0.0)
                    nsc = min(scroll_cap, nsc)
                    npx = done_idx if nr == 0 else i
                    nst = pack(nm, npx, nr, p2, r2, nsc) if who == 0 else pack(nm, p1, r1, npx, nr, nsc)
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        par[nst] = (st, (kind, who, nodes[px], supers[i], hops, fseq))
                        heapq.heappush(pq, (nc, nst))
                if sc >= 1 and can_fly[px][i]:
                    nr = rx - 1
                    if nr + other_r >= rem_s - 1:
                        nsc = sc - 1 + gsc
                        nc = cost + (ovf_loss if nsc > scroll_cap else 0.0)
                        nsc = min(scroll_cap, nsc)
                        npx = done_idx if nr == 0 else i
                        nst = pack(nm, npx, nr, p2, r2, nsc) if who == 0 else pack(nm, p1, r1, npx, nr, nsc)
                        if nc + 1e-9 < dist.get(nst, inf):
                            dist[nst] = nc
                            par[nst] = (st, ("SCROLL", who, nodes[px], supers[i], 0, ()))
                            heapq.heappush(pq, (nc, nst))

    if best_goal is None:
        return False

    # Reconstruct exact action sequence!
    steps = []
    cur: int | None = best_goal
    while cur is not None and par[cur][0] is not None:
        prev_st, action = par[cur]
        steps.append(action)
        cur = prev_st
    steps.reverse()

    # Execute strictly through live SimSession!
    tower_claimed = {0: not roles[0][3], 1: not roles[1][3]}

    def ensure_carrier_ready(who: int) -> int | None:
        role_id, w_pos, _, is_wt, tid = roles[who]
        if tid < 0:
            return None
        if not tower_claimed[who]:
            if w_pos not in sim.s.occupied_tiles:
                if not sim.execute_occ_portal_capture(tid, w_pos, wait_days_if_needed=True):
                    return None
            tower_claimed[who] = True
        return tid

    for act in steps:
        kind = act[0]
        if kind == "FINAL_DRAIN":
            continue
        if kind == "MID_DRAIN_SCROLL":
            _, who, at_u, d_cnt, target_u = act
            tid = ensure_carrier_ready(who)
            if tid is None:
                return False
            chain = _best_local_drain_chain(mm, sim.s.occupied_tiles, sim.s.team(tid).tile_id, d_cnt, min_level=6, avoid=avoid_bridge)
            if chain:
                for u_dr in chain:
                    if not sim.move_and_resolve(tid, u_dr, wait_days_if_needed=True):
                        return False
            if not sim.scroll_and_resolve(tid, target_u, wait_days_if_needed=True):
                return False
        elif kind == "SCROLL":
            _, who, _, target_u, _, _ = act
            tid = ensure_carrier_ready(who)
            if tid is None or not sim.scroll_and_resolve(tid, target_u, wait_days_if_needed=True):
                return False
        elif kind == "BRIDGE":
            _, who, _, target_u, _, fseq = act
            tid = ensure_carrier_ready(who)
            if tid is None:
                return False
            for u_br in fseq:
                if u_br not in sim.s.occupied_tiles:
                    if not sim.move_and_resolve(tid, u_br, wait_days_if_needed=True):
                        return False
            if target_u not in sim.s.occupied_tiles:
                if not sim.move_and_resolve(tid, target_u, wait_days_if_needed=True):
                    return False
        elif kind == "PORTAL_BRIDGE":
            _, who, _, target_u, _, payload = act
            tid = ensure_carrier_ready(who)
            if tid is None:
                return False
            pa, eseq, xseq = payload
            for u_br in eseq:
                if u_br not in sim.s.occupied_tiles:
                    if not sim.move_and_resolve(tid, u_br, wait_days_if_needed=True):
                        return False
            if sim.s.team(tid).tile_id != pa:
                if not sim.move_to_occupied(tid, pa, wait_days_if_needed=True):
                    return False
            if not sim.fixed_teleport(tid, pa, wait_days_if_needed=True):
                return False
            for u_br in xseq:
                if u_br not in sim.s.occupied_tiles:
                    if not sim.move_and_resolve(tid, u_br, wait_days_if_needed=True):
                        return False
            if target_u not in sim.s.occupied_tiles:
                if not sim.move_and_resolve(tid, target_u, wait_days_if_needed=True):
                    return False
        else:
            # WALK or PORTAL with exact hop cap!
            _, who, _, target_u, hops, _ = act
            tid = ensure_carrier_ready(who)
            if tid is None:
                return False
            res_p = _live_occ_portal_path_with_hop_cap(sim, sim.s.team(tid).tile_id, target_u, max_hops=hops)
            if res_p is None:
                if not sim.execute_occ_portal_capture(tid, target_u, wait_days_if_needed=True):
                    return False
            else:
                _, _, ops = res_p
                for op_k, node in ops:
                    if op_k == "TP":
                        if not sim.fixed_teleport(tid, node, wait_days_if_needed=True):
                            return False
                    elif op_k == "CAP":
                        if not sim.move_and_resolve(tid, node, wait_days_if_needed=True):
                            return False
                    elif op_k == "MOV":
                        if not sim.move_to_occupied(tid, node, wait_days_if_needed=True):
                            return False

    # Claim any still-unclaimed WM tower if somehow not activated yet
    for who in (0, 1):
        if roles[who][3] and not tower_claimed[who] and roles[who][1] not in sim.s.occupied_tiles:
            ensure_carrier_ready(who)

    # Drain all residual WM charges to 0!
    if sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams) > 0:
        dr = drain_residual_wm(sim, max_charges=10, prefer_max=prefer_max)
        if dr is None:
            return False
        sim.__dict__.update(dr.__dict__)
    return sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams) == 0


class SectorMacroPlanner:
    """100% map-agnostic Low-OTM Sector-Trail Boundary-Hugging Macro Engine."""

    def __init__(self, sim: SimSession, cfg: SectorMacroConfig) -> None:
        self.sim = sim
        self.mm = sim.mm
        self.cfg = cfg
        self.lam = self.mm.marginal_ev_cutoff
        self.walk = int(self.mm.eng._bagua_move_occ)
        self.camps = set(self.mm.camps)
        self.supers = set(self.mm.wm_super_targets)
        self.wms = dict(self.mm.wm_towers)
        self.supplies = dict(self.mm.supply_towers)
        self.neg_avoid = _neg_ev_avoid_set(self.mm)
        self.high_yield = net_positive_high_tiles(self.mm)
        self.teams = [t.team_id for t in sim.s.teams if t.unlocked]
        self._dist_cache: dict[int, dict[int, int]] = {}
        self._topo_occ_len = -1
        self.degree_left: dict[int, int] = {}
        self.cut_cost: dict[int, float] = {}
        self.sector_q: dict[int, list[tuple[str, int]]] = {t: [] for t in self.teams}
        self.cur_path: dict[int, list[tuple[int, int, bool]]] = {t: [] for t in self.teams}
        self.supply_plan: dict[int, list[int]] = {}
        self._unfreezing_teams: set[int] = set()
        self._plan_sig: Any = None
        self._early_drain_done = False

    @property
    def occ(self) -> set[int]:
        return self.sim.s.occupied_tiles

    def pos(self, t: int) -> int:
        return self.sim.s.team(t).tile_id

    def dist(self, u: int) -> dict[int, int]:
        if u not in self._dist_cache:
            self._dist_cache[u] = self.mm.bfs_dist(u, use_tp=True)
        return self._dist_cache[u]

    def _refresh_topology(self) -> None:
        n_occ = len(self.occ)
        if self._topo_occ_len >= 0 and n_occ - self._topo_occ_len < 3:
            return
        fresh = set(self.mm.G.nodes) - self.occ
        target = self.high_yield & fresh
        adj = self.mm.G
        self.degree_left = {u: sum(1 for v in adj.neighbors(u) if v in target) for u in target}
        econ_cuts = set(nx.articulation_points(self.mm.G.subgraph(target)))
        strength = self.cfg.cut_strength
        self.cut_cost = {u: strength for u in econ_cuts} if strength > 0 else {}
        self._topo_occ_len = n_occ

    def _paver_dijkstra(
        self,
        t: int,
        goals: set[int],
        *,
        urgent: bool,
    ) -> list[tuple[int, int, bool]]:
        """Regional boundary-hugging, zero-neg-EV Dijkstra from `pos(t)` to `goals`."""
        self._refresh_topology()
        mm = self.mm
        occ = self.occ
        src = self.pos(t)
        if src in goals:
            return []

        has_sup = self.sim.team_has_supply(t)
        day = self.sim.s.day
        allow_sup_pass = (
            (not has_sup)
            and (
                self.cfg.supply_mode == "on_route"
                or (self.cfg.supply_mode == "post_s1" and day > mm.s1_end)
                or (self.cfg.supply_mode == "post_s2" and not (self.camps - occ))
            )
        )
        blocked = (self.supers | self.wms.keys()) - occ - goals
        if not allow_sup_pass:
            blocked = blocked | (self.supplies.keys() - occ - goals)

        # On-route gate bonus: gently prefer opening unopened super/WM gates in stride
        unopened_strat = {u for u in (self.supers | self.wms.keys()) if not _is_open(mm, occ, u)}
        gate_nbs = {nb for u in unopened_strat for nb in mm.G.neighbors(u) if nb not in occ and nb not in blocked}

        occ_w = self.walk * (self.cfg.occ_mult if urgent else max(1.35, self.cfg.occ_mult))
        cut_scale = 0.65 if (urgent and day <= mm.s1_end) else 1.0
        base_step = self.cfg.urgency if urgent else max(4.5, self.cfg.urgency * 0.85)
        int_w = self.cfg.interior_w
        lam = self.lam
        neg = self.neg_avoid
        camps_rem = self.camps - occ
        sup_rem = self.supplies.keys() - occ
        cut_c = self.cut_cost
        portals = mm.portals
        adj = mm.G

        dist: dict[int, float] = {src: 0.0}
        par: dict[int, tuple[int, bool] | None] = {src: None}
        pq: list[tuple[float, int]] = [(0.0, src)]

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u] + 1e-9:
                continue
            if u in goals:
                out: list[tuple[int, int, bool]] = []
                cur = u
                while par[cur] is not None:
                    p, tp = par[cur]  # type: ignore[misc]
                    out.append((p, cur, tp))
                    cur = p
                out.reverse()
                return out
            for v in adj.neighbors(u):
                if v in blocked:
                    continue
                if v in occ:
                    w = occ_w
                elif v in goals:
                    w = 0.50
                elif v in camps_rem:
                    w = 0.45
                elif v in sup_rem:
                    w = 1.50 if allow_sup_pass else inf
                else:
                    ev_loss = max(-2.5, min(25.0, mm.post_cost[v] - mm.base_exp[v] / lam))
                    int_pen = 0.0
                    if int_w > 0.0 and mm.d.tiles[v].type == 201 and mm.ev_ratio[v] > lam:
                        interior = sum(1 for nb in adj.neighbors(v) if nb not in occ and mm.ev_ratio[nb] > lam)
                        if interior > 3:
                            int_pen = (interior - 3) * int_w
                    gate_bon = 1.6 if v in gate_nbs else 0.0
                    neg_pen = 38.0 if v in neg else 0.0
                    w = max(0.75, base_step + 0.75 * ev_loss + int_pen + cut_c.get(v, 0.0) * cut_scale + neg_pen - gate_bon)
                nd = d + w
                if nd + 1e-9 < dist.get(v, inf):
                    dist[v] = nd
                    par[v] = (u, False)
                    heapq.heappush(pq, (nd, v))
            if u in portals:
                pb = portals[u]
                if pb not in blocked:
                    nd = d + 0.12
                    if nd + 1e-9 < dist.get(pb, inf):
                        dist[pb] = nd
                        par[pb] = (u, True)
                        heapq.heappush(pq, (nd, pb))
        return []

    def _plan_sectors(self, cold_teams: list[int]) -> None:
        """Assign remaining camps, unopened gates, and WM-tower parking into contiguous sector trails.

        Key invariant (map-agnostic):
          1. While unclaimed camps exist, teams focus strictly on camps (opening nearby super/WM
             gates IN STRIDE via `_step_paver`'s 1-step hook and `_paver_dijkstra`'s gate bonus)
             so S1/S2 deadlines are NEVER delayed by non-deadline gate detours!
          2. Once camps finish, all remaining unopened super/WM gates + unclaimed supply towers
             are swept in one continuous pass, with every unclaimed WM tower PINNED as the FINAL
             parking destination of its team (guaranteeing 0f OTM tower activation in Phase 2!).
        """
        mm = self.mm
        occ = self.occ
        rem_camps = sorted(self.camps - occ)
        rem_gates = sorted(u for u in (self.supers | self.wms.keys()) if not _is_open(mm, occ, u))
        unclaimed_wms = sorted(w for w in self.wms if w not in occ)
        rem_sup = sorted(self.supplies.keys() - occ)

        # Single-pass transition: focus strictly on camps during S1 (+ small pad),
        # then sweep ALL remaining camps, gates, and supply towers in ONE unified regional pass (zero backtrack!).
        in_camp_phase = bool(rem_camps) and (self.sim.s.day <= mm.s1_end + self.cfg.s1_focus_pad)
        items: list[tuple[str, int]] = []
        pinned_wm_tails: list[tuple[str, int]] = []

        if in_camp_phase:
            items.extend(("CAMP", c) for c in rem_camps)
            if self.cfg.prioritize_scroll_gate and self.sim.s.teleport_scrolls >= 1:
                l6_sbs = [
                    sb for sb in mm.scroll_bosses
                    if sb in rem_gates and any(mm.d.tiles[nb].type == 201 and mm.d.tiles[nb].level == 6 for nb in mm.G.neighbors(sb))
                ]
                for sb in l6_sbs:
                    items.append(("GATE", sb))
        else:
            # Unified single-pass VRP: remaining camps + unopened gates + unclaimed supply towers!
            items.extend(("CAMP", c) for c in rem_camps)
            for g in rem_gates:
                if g not in unclaimed_wms:
                    items.append(("GATE", g))
                else:
                    # Open unopened WM tower cleanly in stride!
                    items.append(("GATE", g))
            for s in rem_sup:
                items.append(("SUP", s))
            # Only add PARK_WM terminal parking once all regular camps/gates/supplies are done and tower is nearby!
            if not items:
                for w in unclaimed_wms:
                    if not _is_open(mm, occ, w):
                        pinned_wm_tails.append(("PARK_WM", w))
                    elif cold_teams:
                        min_otm = min(self.sim.occ_portal_plan(self.pos(t), w)[0] for t in cold_teams)
                        min_d = min(self.dist(self.pos(t)).get(w, 999) for t in cold_teams)
                        if min_otm > 32 and min_d <= self.cfg.park_wm_max_steps:
                            pinned_wm_tails.append(("PARK_WM", w))

        # Keep committed sectors stable until cold_teams or phase changes or a team empties its queue!
        all_queued = {it for t in cold_teams for it in self.sector_q.get(t, ())}
        still_need = set(items) | set(pinned_wm_tails)
        sig = (tuple(cold_teams), in_camp_phase)
        if sig == self._plan_sig and still_need <= all_queued and all(
            any(it in still_need for it in self.sector_q.get(t, ())) for t in cold_teams
        ):
            return
        self._plan_sig = sig
        for t in self.teams:
            self.sector_q[t] = []
            self.cur_path[t] = []
        if not cold_teams or (not items and not pinned_wm_tails):
            return

        K = len(cold_teams)
        starts = [self.pos(t) for t in cold_teams]
        ap_now = [self.sim.team_ap_avail(t) for t in cold_teams]
        rec = max(1, int(mm.d.season["daily_action_recovery"]))
        day0 = self.sim.s.day
        s1_end = mm.s1_end
        s2_end = mm.s2_end
        s1_w = self.cfg.s1_cliff_w
        s2_w = self.cfg.s2_cliff_w
        mk_w = self.cfg.makespan_w
        late_w = self.cfg.camp_lateness_w
        bias = self.cfg.sector_bias
        prio_sb = self.cfg.prioritize_scroll_gate and self.sim.s.teleport_scrolls >= 1
        sb_set = set(mm.scroll_bosses)

        # Precompute exact occupied-territory exit cost ONLY from each team's starting position
        # (e.g. if T0 starts behind a portal on Day 9, walking occupied tiles to the portal costs 0 AP!)
        start_occ_steps: list[int] = []
        for s_pos in starts:
            # BFS over occupied tiles from s_pos to nearest occupied tile adjacent to fresh tiles
            if any(nb not in occ for nb in mm.G.neighbors(s_pos)):
                start_occ_steps.append(0)
            else:
                dq = deque([(s_pos, 0)])
                vis_s = {s_pos}
                found_st = 0
                while dq:
                    u_q, st_q = dq.popleft()
                    if any(nb not in occ for nb in mm.G.neighbors(u_q)):
                        found_st = st_q
                        break
                    for v_q in mm.G.neighbors(u_q):
                        if v_q in occ and v_q not in vis_s:
                            vis_s.add(v_q)
                            dq.append((v_q, st_q + 1))
                    if u_q in mm.portals and mm.portals[u_q] in occ and mm.portals[u_q] not in vis_s:
                        vis_s.add(mm.portals[u_q])
                        dq.appendleft((mm.portals[u_q], st_q))
                start_occ_steps.append(found_st)

        def d(a: int, b: int) -> int:
            return self.dist(a).get(b, 500)

        def score_routes(rs: list[list[tuple[str, int]]]) -> float:
            tot_d = 0.0
            max_ap = 0.0
            cliff_pen = 0.0
            for ti, r in enumerate(rs):
                cur = starts[ti]
                cum_ap = 0
                for idx_leg, (kind, u) in enumerate(r):
                    step = d(cur, u)
                    # Full geometric distance prevents cross-map X-crossings!
                    # Only discount already-occupied approach on leg 0 for AP estimate.
                    ap_step = max(1, step - start_occ_steps[ti]) if idx_leg == 0 else step
                    cum_ap += ap_step
                    tot_d += step
                    if kind == "CAMP":
                        ap_days = max(0, ceil((cum_ap - ap_now[ti]) / rec))
                        est_day = day0 + ap_days
                        cliff_pen += late_w * cum_ap
                        if est_day > s1_end:
                            cliff_pen += s1_w + 1.5 * (est_day - s1_end)
                        if est_day > s2_end:
                            cliff_pen += s2_w + 4.0 * (est_day - s2_end)
                    elif kind == "GATE" and prio_sb and u in sb_set:
                        cliff_pen += 0.65 * cum_ap
                    cur = u
                if cum_ap > max_ap:
                    max_ap = float(cum_ap)
            return tot_d + mk_w * max_ap + cliff_pen

        # Pin WM parking tails to distinct teams closest to them (evaluated over all assignments <= 6!)
        wm_perms = list(itertools.permutations(range(K), min(K, len(pinned_wm_tails)))) if pinned_wm_tails else [()]
        best_overall = None

        for wm_perm in wm_perms:
            tail_of: list[tuple[str, int] | None] = [None] * K
            for wi, ti in enumerate(wm_perm):
                tail_of[ti] = pinned_wm_tails[wi]

            routes: list[list[tuple[str, int]]] = [[tail_of[ti]] if tail_of[ti] is not None else [] for ti in range(K)]
            rest = list(items)
            if bias > 0 and len(rest) > 1:
                seed_it = rest.pop(bias % len(rest))
                best_t0 = min(range(K), key=lambda ti: d(starts[ti], seed_it[1]))
                routes[best_t0].insert(0, seed_it)

            while rest:
                best = None
                for it in rest:
                    cands = []
                    for ti in range(K):
                        r = routes[ti]
                        lim = len(r) - (1 if tail_of[ti] is not None else 0)
                        for pos in range(lim + 1):
                            prev_u = starts[ti] if pos == 0 else r[pos - 1][1]
                            nxt_u = r[pos][1] if pos < len(r) else None
                            extra = d(prev_u, it[1]) + (d(it[1], nxt_u) - d(prev_u, nxt_u) if nxt_u is not None else 0)
                            cands.append((extra, ti, pos))
                    cands.sort()
                    reg = (cands[1][0] - cands[0][0]) if len(cands) > 1 else 0
                    rank = (reg, -cands[0][0], -it[1])
                    if best is None or rank > best[0]:
                        best = (rank, it, cands[0])
                assert best is not None
                _, it_ch, (_, ti, pos) = best
                routes[ti].insert(pos, it_ch)
                rest.remove(it_ch)

            cur_sc = score_routes(routes)
            for _ in range(32):
                improved = False
                for ti in range(K):
                    lim_i = len(routes[ti]) - (1 if tail_of[ti] is not None else 0)
                    for idx in range(lim_i):
                        it = routes[ti][idx]
                        src_r = routes[ti][:idx] + routes[ti][idx + 1 :]
                        for tj in range(K):
                            base_j = src_r if tj == ti else routes[tj]
                            lim_j = len(base_j) - (1 if tail_of[tj] is not None else 0)
                            for pos in range(lim_j + 1):
                                if tj == ti and pos == idx:
                                    continue
                                cand = list(routes)
                                cand[ti] = src_r
                                cand[tj] = base_j[:pos] + [it] + base_j[pos:]
                                sc = score_routes(cand)
                                if sc + 1e-6 < cur_sc:
                                    routes, cur_sc, improved = cand, sc, True
                                    break
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    continue
                for ti in range(K):
                    r = routes[ti]
                    lim_i = len(r) - (1 if tail_of[ti] is not None else 0)
                    for a in range(lim_i):
                        for b in range(a + 2, lim_i + 1):
                            cand = list(routes)
                            cand[ti] = r[:a] + r[a:b][::-1] + r[b:]
                            sc = score_routes(cand)
                            if sc + 1e-6 < cur_sc:
                                routes, cur_sc, improved = cand, sc, True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if not improved:
                    break

            if best_overall is None or cur_sc < best_overall[0]:
                best_overall = (cur_sc, routes)

        assert best_overall is not None
        for t, r in zip(cold_teams, best_overall[1]):
            self.sector_q[t] = r

    def _try_early_scroll_unfreeze(self) -> bool:
        """Unfreeze Carrier #1 at 0 OTM & 0 WM loss if an L6-adjacent scroll boss is open and viable!"""
        if not self.cfg.early_unfreeze or self._early_drain_done:
            return False
        sim = self.sim
        mm = self.mm
        if sim.s.teleport_scrolls <= 0:
            return False
        warm = [t for t in self.teams if sim.team_has_wm(t) and t not in self._unfreezing_teams]
        if not warm:
            return False
        if not (self.camps - self.occ):
            return False
        if sim.s.day > mm.s2_end - 1:
            return False

        unclaimed_wt = sum(k for w, k in mm.wm_towers if w not in self.occ)
        unclaimed_sup = set(mm.wm_super_targets) - self.occ
        if unclaimed_wt == 0:
            return False

        avoid_d = self.supers | self.wms.keys() | self.supplies.keys() | self.camps | self.neg_avoid
        open_l6_sb = [
            sb for sb in mm.scroll_bosses
            if sb not in self.occ and _is_open(mm, self.occ, sb)
            and any(nb not in self.occ and nb not in avoid_d and mm.d.tiles[nb].type == 201 and mm.d.tiles[nb].level == 6 for nb in mm.G.neighbors(sb))
        ]
        if not open_l6_sb:
            return False

        for tid in warm:
            rem = sim.team_wm_remaining(tid)
            if rem <= 1 or len(unclaimed_sup) - 1 > unclaimed_wt - 1:
                continue
            if sim.team_ap_avail(tid) <= 0:
                continue
            target_sb: int | None = None
            taken_wts = [w for w, _ in mm.wm_towers if w in self.occ]
            if len(taken_wts) == 1 and not self.cfg.prioritize_scroll_gate:
                dp_r = solve_wm_scroll_dp(
                    mm, pre_wt=taken_wts[0], init_scrolls=sim.s.teleport_scrolls,
                    init_rem_charges=rem, start_pos_c1=self.pos(tid),
                )
                c1p = dp_r["by_pre_wt"][taken_wts[0]]["carrier1_plan"]
                if len(c1p) == 2 and c1p[0]["action"] == "SCROLL" and c1p[1]["action"] == "DRAIN" and c1p[1]["loss_exp"] <= 1.0:
                    if c1p[0]["to"] in open_l6_sb:
                        target_sb = c1p[0]["to"]
            else:
                # Aggressive 3rd-paver unfreeze: pick open L6 scroll boss with full L6 chain & nearest remaining camp!
                rem_c = self.camps - self.occ
                cands_sb = []
                for sb in open_l6_sb:
                    ch = _best_local_drain_chain(mm, self.occ, sb, rem - 1, min_level=6, avoid=avoid_d)
                    if ch is not None and len(ch) == rem - 1:
                        near_c = min((self.dist(sb).get(c, 999) for c in rem_c), default=999)
                        cands_sb.append((near_c, sb))
                if cands_sb and len(unclaimed_sup) - 1 <= unclaimed_wt - 1:
                    cands_sb.sort()
                    target_sb = cands_sb[0][1]

            if target_sb is None:
                continue
            # Check food affordability for the scroll boss capture itself; drain L6 tiles step-by-step without blocking other teams!
            if sim.scroll_and_resolve(tid, target_sb, wait_days_if_needed=False):
                self._unfreezing_teams.add(tid)
                self._early_drain_done = True
                self._plan_sig = None
                return True
        return False

    def _step_unfreezing_carrier(self, t: int) -> bool:
        """Drain remaining WM charges of an early-unfreezing carrier on contiguous 0-OTM L6 tiles."""
        sim = self.sim
        mm = self.mm
        if not sim.team_has_wm(t):
            self._unfreezing_teams.discard(t)
            self._plan_sig = None
            return False
        if sim.team_ap_avail(t) <= 0:
            return False
        rem = sim.team_wm_remaining(t)
        avoid_d = self.supers | self.wms.keys() | self.supplies.keys() | self.camps | self.neg_avoid
        ch = _best_local_drain_chain(mm, self.occ, self.pos(t), rem, min_level=6, avoid=avoid_d)
        if not ch:
            ch = _best_local_drain_chain(mm, self.occ, self.pos(t), 1, min_level=5, avoid=avoid_d)
        if ch and sim.can_afford_now(t, ch[0]):
            if sim.move_and_resolve(t, ch[0], wait_days_if_needed=False):
                if not sim.team_has_wm(t):
                    self._unfreezing_teams.discard(t)
                    self._plan_sig = None
                return True
        return False

    def _execute_supply_step(self, t: int, next_goal: int | None) -> bool:
        """Bounded-OTM Supply chain maximizing `sum(supply_save - 0.65*ev_loss - interior) - access` (0 portal hops!)."""
        mm = self.mm
        sim = self.sim
        occ = self.occ
        pos = self.pos(t)
        rem_sup = sim.s.team(t).buff_remaining("兵粮")
        if rem_sup <= 0 or sim.team_ap_avail(t) <= 0:
            return False

        # Reuse valid cached supply chain if intact!
        pending = self.supply_plan.get(t, [])
        if len(pending) == rem_sup and not occ.intersection(pending) and _is_open(mm, occ, pending[0]):
            v0 = pending[0]
            if v0 in mm.G.neighbors(pos):
                if sim.can_afford_now(t, v0) and sim.move_and_resolve(t, v0, wait_days_if_needed=False):
                    pending.pop(0)
                    self.cur_path[t] = []
                    return True
                return False
            res_p = _live_occ_portal_path_with_hop_cap(sim, pos, v0, max_hops=0)
            if res_p is not None:
                otm_f, _, _ = res_p
                if sim.s.food >= otm_f + mm.post_cost[v0] - mm.supply_save[v0]:
                    # Walk occupied tiles to an occupied neighbor of v0, then capture v0!
                    occ_nbs = [nb for nb in mm.G.neighbors(v0) if nb in occ]
                    if occ_nbs:
                        best_nb = min(occ_nbs, key=lambda nb: (_live_occ_portal_path_with_hop_cap(sim, pos, nb, max_hops=0) or (_INF_INT, 0, []))[0])
                        if best_nb != pos and not sim.move_to_occupied(t, best_nb, wait_days_if_needed=False):
                            return False
                        if sim.move_and_resolve(t, v0, wait_days_if_needed=False):
                            pending.pop(0)
                            self.cur_path[t] = []
                            return True
                return False

        # Replan optimal Supply chain over bounded 0-portal occupied entry!
        avoid_s = self.supers | self.wms.keys() | self.supplies.keys() | self.camps | self.neg_avoid
        eligible = {
            u for u in mm.G.nodes
            if u not in occ and u not in avoid_s and mm.supply_save[u] > 0
        }
        if not eligible:
            return False

        max_otm = 0 if (sim.s.day <= mm.s1_end and bool(self.camps - occ)) else self.cfg.supply_max_otm
        walk = self.walk
        adj = mm.G
        lam = self.lam

        # Bounded occupied-only Dijkstra from pos(t)
        occ_d: dict[int, int] = {pos: 0}
        pq: list[tuple[int, int]] = [(0, pos)]
        while pq:
            du, u = heapq.heappop(pq)
            if du != occ_d[u] or du >= max_otm:
                continue
            for v in adj.neighbors(u):
                if v in occ:
                    nd = du + walk
                    if nd <= max_otm and nd < occ_d.get(v, _INF_INT):
                        occ_d[v] = nd
                        heapq.heappush(pq, (nd, v))

        d_goal = self.dist(next_goal) if next_goal is not None else {}

        def tile_val(u: int) -> float:
            ev_l = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
            int_p = 0.0
            if mm.d.tiles[u].type == 201 and mm.ev_ratio[u] > lam:
                intr = sum(1 for nb in adj.neighbors(u) if nb not in occ and mm.ev_ratio[nb] > lam)
                int_p = max(0, intr - 3) * 0.45
            return float(mm.supply_save[u]) - 0.65 * ev_l - int_p

        first: list[tuple[float, int, tuple[int, ...]]] = []
        for u in eligible:
            access = min((occ_d[nb] for nb in adj.neighbors(u) if nb in occ_d), default=_INF_INT)
            if access > max_otm:
                continue
            dir_b = (d_goal.get(pos, 50) - d_goal.get(u, 50)) * 0.4 if (access == 0 and next_goal is not None) else 0.0
            first.append((tile_val(u) - float(access) + dir_b, u, (u,)))

        if not first:
            return False
        first.sort(reverse=True)
        frontier = first[:80]
        best_path: tuple[int, ...] = frontier[0][2]

        for depth in range(rem_sup - 1):
            nxt: list[tuple[float, int, tuple[int, ...]]] = []
            for val, loc, path in frontier:
                for v in adj.neighbors(loc):
                    if v not in eligible or v in path:
                        continue
                    nxt.append((val + tile_val(v), v, path + (v,)))
            if not nxt:
                break
            nxt.sort(reverse=True)
            frontier = []
            per_end: dict[int, int] = {}
            for item in nxt:
                v = item[1]
                if per_end.get(v, 0) < 3:
                    per_end[v] = per_end.get(v, 0) + 1
                    frontier.append(item)
                    if len(frontier) >= 96:
                        break
            if frontier:
                best_path = frontier[0][2]

        self.supply_plan[t] = list(best_path)
        v0 = best_path[0]
        if v0 in adj.neighbors(pos):
            if sim.can_afford_now(t, v0) and sim.move_and_resolve(t, v0, wait_days_if_needed=False):
                self.supply_plan[t].pop(0)
                self.cur_path[t] = []
                return True
            return False
        # Step over occupied tiles (0 portal hops!) directly onto v0!
        res_p = _live_occ_portal_path_with_hop_cap(sim, pos, v0, max_hops=0)
        if res_p is not None:
            otm_f, _, _ = res_p
            if sim.s.food >= otm_f + mm.post_cost[v0] - mm.supply_save[v0]:
                # Walk occupied tiles to an occupied neighbor of v0, then capture v0!
                best_nb = min((nb for nb in adj.neighbors(v0) if nb in occ_d), key=lambda nb: occ_d[nb])
                if best_nb != pos:
                    if not sim.move_to_occupied(t, best_nb, wait_days_if_needed=False):
                        return False
                if sim.move_and_resolve(t, v0, wait_days_if_needed=False):
                    self.supply_plan[t].pop(0)
                    self.cur_path[t] = []
                    return True
        return False

    def _step_paver(self, t: int, *, urgent: bool) -> bool:
        sim = self.sim
        mm = self.mm
        if sim.team_ap_avail(t) <= 0:
            return False
        occ = self.occ
        pos = self.pos(t)

        # 1. Opportunistically grab an adjacent unclaimed camp (+300/+250f!) at 0 OTM!
        adj_c = [v for v in mm.G.neighbors(pos) if v in self.camps and v not in occ]
        if adj_c and sim.can_afford_now(t, adj_c[0]):
            if sim.move_and_resolve(t, adj_c[0], wait_days_if_needed=False):
                self.cur_path[t] = []
                return True

        # 1b. If carrying Supply (兵粮), spend charges via bounded-OTM high-save Supply chain!
        if sim.team_has_supply(t):
            nxt_g = self.sector_q[t][0][1] if self.sector_q.get(t) else None
            if self._execute_supply_step(t, nxt_g):
                return True

        # 2. Opportunistically grab an adjacent unclaimed Supply tower on-route (0 OTM!)
        if not sim.team_has_supply(t):
            allow_sup = (
                self.cfg.supply_mode == "on_route"
                or (self.cfg.supply_mode == "post_s1" and sim.s.day > mm.s1_end)
                or (self.cfg.supply_mode == "post_s2" and not (self.camps - occ))
            )
            if allow_sup:
                adj_s = [v for v in mm.G.neighbors(pos) if v in self.supplies and v not in occ]
                if adj_s and sim.can_afford_now(t, adj_s[0]):
                    if sim.move_and_resolve(t, adj_s[0], wait_days_if_needed=False):
                        self.cur_path[t] = []
                        return True

        # 2b. Opportunistically step onto an adjacent 1-step gate tile if NOT delaying S1 camps!
        if not urgent or sim.s.day > mm.s1_end:
            unopened_strat = {u for u in (self.supers | self.wms.keys()) if not _is_open(mm, occ, u)}
            if unopened_strat:
                blocked_s = (self.supers | self.wms.keys() | self.supplies.keys()) - occ
                cur_g = self.sector_q[t][0][1] if self.sector_q.get(t) else None
                d_cur = self.dist(pos).get(cur_g, 999) if cur_g is not None else 999
                adj_g = [
                    v for v in mm.G.neighbors(pos)
                    if v not in occ and v not in blocked_s and v not in self.neg_avoid
                    and any(nb in unopened_strat for nb in mm.G.neighbors(v))
                    and (cur_g is None or self.dist(v).get(cur_g, 999) <= d_cur)
                ]
                if adj_g and sim.can_afford_now(t, adj_g[0]):
                    if sim.move_and_resolve(t, adj_g[0], wait_days_if_needed=False):
                        self.cur_path[t] = []
                        return True

        # 3. Pop completed waypoints
        q = self.sector_q[t]
        while q:
            kind, u = q[0]
            if kind in ("CAMP", "SUP"):
                done = u in occ
            elif kind == "PARK_WM":
                done = _is_open(mm, occ, u)
            else:
                done = _is_open(mm, occ, u)
            if done:
                q.pop(0)
                self.cur_path[t] = []
            else:
                break
        if not q:
            return False

        kind, u = q[0]
        if kind in ("CAMP", "SUP"):
            goals = {u}
        else:
            goals = {
                nb for nb in mm.G.neighbors(u)
                if nb in occ or nb not in (self.supers | self.wms.keys())
            }
        if not goals:
            q.pop(0)
            return False

        # Recompute path if empty or if next tile became occupied/blocked
        if not self.cur_path[t]:
            self.cur_path[t] = self._paver_dijkstra(t, goals, urgent=urgent)
        if not self.cur_path[t]:
            return False

        for i, (a, b, is_tp) in enumerate(self.cur_path[t]):
            if is_tp:
                if self.pos(t) == b or sim.fixed_teleport(t, a, wait_days_if_needed=False):
                    self.cur_path[t] = self.cur_path[t][i + 1 :]
                    return True
                return False
            if b not in occ:
                if mm.d.tiles[b].type == 302 and not _merchant_cp_ok(sim):
                    return False
                if sim.can_afford_now(t, b) and sim.move_and_resolve(t, b, wait_days_if_needed=False):
                    self.cur_path[t] = self.cur_path[t][i + 1 :]
                    return True
                return False
            # If parking next to WM tower and the final step is already occupied, walk onto it!
            if kind == "PARK_WM" and i == len(self.cur_path[t]) - 1:
                if sim.move_to_occupied(t, b, wait_days_if_needed=False):
                    self.cur_path[t] = []
                    return True
                return False
        self.cur_path[t] = []
        return False

    def run(self) -> dict[str, Any]:
        sim = self.sim
        mm = self.mm
        ap_cap = int(mm.d.season["max_action_storage"])
        ap_rec = int(mm.d.season["daily_action_recovery"])
        max_macro_day = min(mm.season_days - 10, mm.s2_end + 36)

        # PHASE 1: Open all camps, super-target gates, WM tower gates, and Supply towers!
        while sim.s.day <= max_macro_day:
            rem_camps = self.camps - self.occ
            rem_gates = {u for u in (self.supers | self.wms.keys()) if not _is_open(mm, self.occ, u)}
            rem_sup = self.supplies.keys() - self.occ
            cold = [t for t in self.teams if not sim.team_has_wm(t)]
            if not cold and not self._unfreezing_teams:
                break

            # Try 0-OTM early scroll-unfreeze if an L6 scroll boss just opened!
            if self._try_early_scroll_unfreeze():
                continue

            # Drain any carrier currently executing an early scroll-unfreeze without stalling pavers!
            unfrz_prog = False
            for ut in sorted(list(self._unfreezing_teams)):
                if self._step_unfreezing_carrier(ut):
                    unfrz_prog = True
                    break
            if unfrz_prog:
                continue

            unparked_wm = {
                w for w in self.wms
                if w not in self.occ
                and not any(w in mm.G.neighbors(self.pos(t)) for t in self.teams if not sim.team_has_wm(t))
                and not _is_open(mm, self.occ, w)
            }
            if not rem_camps and not rem_gates and not rem_sup and not unparked_wm:
                break

            self._plan_sectors(cold)
            urgent = bool(rem_camps) and sim.s.day <= mm.s2_end

            # Choose next team to act: prioritize AP-overflow risk, then tightest camp deadline / shortest next camp!
            def team_prio(t: int) -> tuple:
                ap = sim.team_ap_avail(t)
                if ap <= 0 or not self.sector_q[t]:
                    return (3, 0, 0, t)
                ovf = 0 if ap > ap_cap - ap_rec else 1
                next_u = self.sector_q[t][0][1]
                d_next = self.dist(self.pos(t)).get(next_u, 999)
                return (ovf, -len(self.sector_q[t]), d_next, t)

            order = sorted(cold, key=team_prio)
            prog = False
            for t in order:
                if not self.sector_q[t]:
                    continue
                if self._step_paver(t, urgent=urgent):
                    prog = True
                    break
            if prog:
                continue

            # If a team finished its sector while another team still has >1 waypoints, steal the farthest/unstarted one
            idle = [t for t in cold if not self.sector_q[t] and sim.team_ap_avail(t) > 0]
            if idle and any(len(self.sector_q[h]) >= 2 for h in cold):
                self._plan_sig = None
                self._plan_sectors(cold)
                prog2 = False
                for t in sorted(cold, key=team_prio):
                    if self.sector_q[t] and self._step_paver(t, urgent=urgent):
                        prog2 = True
                        break
                if prog2:
                    continue

            if sim.s.day >= max_macro_day:
                break
            sim.end_day()

        _open_remaining_gates_with_wing(sim)
        # Safety net: if any camp/gate/supply remained unopened (e.g. due to day cap), open via shortest path!
        for _ in range(40):
            cold = [t for t in self.teams if not sim.team_has_wm(t)]
            rem_all = (
                [("CAMP", c) for c in sorted(self.camps - self.occ)]
                + [("GATE", g) for g in sorted(u for u in (self.supers | self.wms.keys()) if not _is_open(mm, self.occ, u))]
                + [("SUP", s) for s in sorted(self.supplies.keys() - self.occ)]
            )
            if not rem_all or not cold or sim.s.day >= mm.season_days - 5:
                break
            kind, u = rem_all[0]
            goals = {u} if kind in ("CAMP", "SUP") else {
                nb for nb in mm.G.neighbors(u) if nb in self.occ or nb not in (self.supers | self.wms.keys())
            }
            best_t = min(cold, key=lambda t: self.dist(self.pos(t)).get(u, 999))
            path = self._paver_dijkstra(best_t, goals, urgent=False)
            if not path:
                break
            for a, b, is_tp in path:
                if is_tp:
                    if self.pos(best_t) != b and not sim.fixed_teleport(best_t, a, wait_days_if_needed=True):
                        break
                elif b not in self.occ:
                    if not sim.move_and_resolve(best_t, b, wait_days_if_needed=True):
                        break

        # Spend any remaining Supply charges via bounded-OTM high-save Supply chain before WM harvest!
        for t in self.teams:
            for _ in range(16):
                if not sim.team_has_supply(t) or sim.s.day >= max_macro_day:
                    break
                if self._execute_supply_step(t, None):
                    continue
                if sim.s.day < max_macro_day:
                    sim.end_day()
                else:
                    break

        # PHASE 2: Exact Coupled Live Multi-Carrier WM + Scroll + L6 Drain Harvest!
        ok_wm = execute_live_coupled_wm_harvest(sim, allow_l5_bridge=self.cfg.wm_l5_bridge)
        return {
            "ok_wm": ok_wm,
            "day": sim.s.day,
            "otm": sim.total_otm,
            "wm": sim.wm_gained,
            "camp": sim.camp_food_gained,
            "supply": sim.supply_saved,
        }


def default_sector_macro_configs() -> list[SectorMacroConfig]:
    """Diverse map-agnostic suite of v11 single-pass Regional Low-OTM SectorMacro designs."""
    cfgs: list[SectorMacroConfig] = [
        SectorMacroConfig("v11m_sp10_i13_o19", urgency=10.0, interior_w=1.3, cut_strength=0.0, occ_mult=1.90, s1_focus_pad=2, camp_lateness_w=0.25, s1_cliff_w=65.0, s2_cliff_w=220.0, makespan_w=0.30, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True),
        SectorMacroConfig("v11m_sp10_i15_o15", urgency=10.0, interior_w=1.5, cut_strength=0.0, occ_mult=1.50, s1_focus_pad=4, camp_lateness_w=0.30, s1_cliff_w=65.0, s2_cliff_w=220.0, makespan_w=0.25, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True),
        SectorMacroConfig("v11m_sp10_i25_o22", urgency=10.0, interior_w=2.5, cut_strength=1.5, occ_mult=2.20, s1_focus_pad=2, camp_lateness_w=0.25, s1_cliff_w=65.0, s2_cliff_w=220.0, makespan_w=0.30, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True),
        SectorMacroConfig("v11m_sp08_i18_o24", urgency=8.0, interior_w=1.8, cut_strength=1.5, occ_mult=2.40, s1_focus_pad=2, camp_lateness_w=0.25, s1_cliff_w=75.0, s2_cliff_w=220.0, makespan_w=0.35, supply_mode="post_s1", supply_max_otm=80, early_unfreeze=True),
        SectorMacroConfig("v11m_sp10_pad0_o18", urgency=10.0, interior_w=1.5, cut_strength=0.0, occ_mult=1.80, s1_focus_pad=0, camp_lateness_w=0.35, s1_cliff_w=70.0, s2_cliff_w=240.0, makespan_w=0.30, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True),
        SectorMacroConfig("v11m_sp10_pad6_s2", urgency=10.0, interior_w=1.5, cut_strength=0.0, occ_mult=1.90, s1_focus_pad=6, camp_lateness_w=0.25, s1_cliff_w=55.0, s2_cliff_w=320.0, makespan_w=0.80, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True),
        SectorMacroConfig("v11m_sp10_unfrz", urgency=10.0, interior_w=1.5, cut_strength=0.0, occ_mult=1.90, s1_focus_pad=2, camp_lateness_w=0.25, s1_cliff_w=55.0, s2_cliff_w=260.0, makespan_w=0.60, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True, prioritize_scroll_gate=True),
        SectorMacroConfig("v11m_sp10_onrte", urgency=10.0, interior_w=1.5, cut_strength=0.0, occ_mult=1.90, s1_focus_pad=2, camp_lateness_w=0.25, s1_cliff_w=65.0, s2_cliff_w=220.0, makespan_w=0.30, supply_mode="on_route", supply_max_otm=88, early_unfreeze=True),
        SectorMacroConfig("v11m_sp10_nol5br", urgency=10.0, interior_w=1.3, cut_strength=0.0, occ_mult=1.90, s1_focus_pad=4, camp_lateness_w=0.30, s1_cliff_w=65.0, s2_cliff_w=220.0, makespan_w=0.25, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True, wm_l5_bridge=False),
        SectorMacroConfig("v11m_sp12_i13_o16", urgency=12.0, interior_w=1.3, cut_strength=0.0, occ_mult=1.60, s1_focus_pad=4, camp_lateness_w=0.30, s1_cliff_w=85.0, s2_cliff_w=200.0, makespan_w=0.22, supply_mode="post_s1", supply_max_otm=96, early_unfreeze=True),
        SectorMacroConfig("v11m_sp07_i20_o28", urgency=7.5, interior_w=2.0, cut_strength=1.0, occ_mult=2.80, s1_focus_pad=4, camp_lateness_w=0.30, s1_cliff_w=65.0, s2_cliff_w=220.0, makespan_w=0.30, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True),
        SectorMacroConfig("v11m_sp10_bias3", urgency=10.0, interior_w=1.5, cut_strength=0.0, occ_mult=1.90, s1_focus_pad=4, camp_lateness_w=0.30, s1_cliff_w=65.0, s2_cliff_w=240.0, makespan_w=0.40, supply_mode="post_s1", supply_max_otm=88, early_unfreeze=True, sector_bias=3),
    ]
    return cfgs


def run_sector_macro(sim: SimSession, cfg: SectorMacroConfig) -> dict[str, Any]:
    return SectorMacroPlanner(sim, cfg).run()


@dataclass(frozen=True)
class HybridMacroConfig:
    """Regional single-pass paver (hvC<=14, balanced AP, bounded Supply) + exact live coupled WM harvest."""
    name: str
    urgency: float = 10.0           # base fresh-tile urgency (calibrated to preserve hvC<=14)
    interior_w: float = 1.3         # regional high-yield interior penalty
    occ_mult: float = 1.3           # occupied-step cost multiplier during paving
    s1_focus_pad: int = 4           # focus exclusively on camps until day <= s1_end + pad
    camp_lateness_w: float = 0.32   # linear camp lateness weight in VRP
    s2_cliff_w: float = 0.0         # extra S2 deadline cliff penalty (0-S3 rescue!)
    makespan_w: float = 0.22        # max-route-length balance weight
    supply_max_otm: int = 100       # max occupied-walk OTM to enter a high-save Supply chain
    supply_after_s1: bool = True    # avoid Supply detours before s1_end
    neg_ev_pen: float = 28.0        # avoid negative-EV 203_L1 and over-bridged 302 tiles
    early_unfreeze: bool = False    # early scroll-unfreeze C1 onto L6 scroll boss if sc>=1
    prioritize_scroll_gate: bool = False
    wm_l5_bridge: bool = True       # allow fresh L5/L6 bridges in live coupled WM DP
    force_camp_first: bool = False  # try assigning nearest S3-risk camp to fastest-finishing team


class HybridMacroPlanner:
    """100% map-agnostic Regional Paver + Exact Live Coupled WM Harvest."""

    def __init__(self, sim: SimSession, cfg: HybridMacroConfig) -> None:
        self.sim = sim
        self.mm = sim.mm
        self.cfg = cfg
        self.nb = {u: tuple(sorted(self.mm.G[u])) for u in self.mm.G}
        self.port = self.mm.portals
        self.high = set(self.mm.bosses) | set(self.mm.trainings)
        self.refill = set(self.mm.scroll_bosses)
        self.camps = set(self.mm.camps)
        self.wm = dict(self.mm.wm_towers)
        self.supply = dict(self.mm.supply_towers)
        self.teams = [t.team_id for t in sim.s.teams if t.unlocked]
        self.neg_avoid = _neg_ev_avoid_set(self.mm)
        self.bucket = self.mm.marginal_ev_cutoff
        self.walk = int(self.sim.eng._bagua_move_occ)
        self.path: dict[int, list[tuple[int, int, bool]]] = {t: [] for t in self.teams}
        self.jobs: dict[int, list[int]] = {t: [] for t in self.teams}
        self.jobs_key: Any = None
        self._static: dict[int, dict[int, int]] = {}
        self.supply_orders: dict[int, list[int]] = {}
        self._unfreezing_teams: set[int] = set()
        self._early_drain_done = False

    @property
    def occ(self) -> set[int]:
        return self.sim.s.occupied_tiles

    def pos(self, t: int) -> int:
        return self.sim.s.team(t).tile_id

    def is_open(self, u: int) -> bool:
        return u in self.occ or any(v in self.occ for v in self.nb[u])

    def _dist(self, src: int) -> dict[int, int]:
        if src not in self._static:
            self._static[src] = self.mm.bfs_dist(src, use_tp=True)
        return self._static[src]

    def _dijkstra(
        self,
        src: int,
        entry: dict[int, float],
        hop: float,
        goals: set[int] | None = None,
    ) -> tuple[float, list[tuple[int, int, bool]]] | dict[int, float]:
        dist: dict[int, float] = {src: 0.0}
        prev: dict[int, tuple[int, bool] | None] = {src: None}
        q: list[tuple[float, int]] = [(0.0, src)]
        nb = self.nb
        port = self.port
        while q:
            d, u = heapq.heappop(q)
            if d != dist[u]:
                continue
            if goals is not None and u in goals:
                path: list[tuple[int, int, bool]] = []
                while prev[u] is not None:
                    p, tele = prev[u]  # type: ignore[misc]
                    path.append((p, u, tele))
                    u = p
                path.reverse()
                return d, path
            for v in nb[u]:
                w = entry.get(v, inf)
                if w < inf:
                    nd = d + w
                    if nd < dist.get(v, inf):
                        dist[v] = nd
                        prev[v] = (u, False)
                        heapq.heappush(q, (nd, v))
            if u in port:
                v = port[u]
                nd = d + hop
                if nd < dist.get(v, inf):
                    dist[v] = nd
                    prev[v] = (u, True)
                    heapq.heappush(q, (nd, v))
        if goals is not None:
            return inf, []
        return dist

    def _paver_entry(self, t: int) -> dict[int, float]:
        mm = self.mm
        cfg = self.cfg
        occ = self.occ
        lam = self.bucket
        urg = cfg.urgency
        int_w = cfg.interior_w
        entry: dict[int, float] = {}
        occ_cost = self.walk * cfg.occ_mult
        blocked_high = (self.high | self.wm.keys()) - occ
        for u in self.nb:
            if u in occ:
                entry[u] = occ_cost
            elif u in blocked_high:
                entry[u] = inf
            elif u in self.camps:
                entry[u] = 0.6
            else:
                loss = max(-3.0, min(25.0, mm.post_cost[u] - mm.base_exp[u] / lam))
                val = max(0.75, urg + 0.75 * loss)
                if int_w > 0.0 and mm.d.tiles[u].type == 201 and mm.ev_ratio[u] > lam:
                    interior = sum(1 for v in self.nb[u] if v not in occ and mm.ev_ratio[v] > lam)
                    if interior > 3:
                        val += (interior - 3) * int_w
                entry[u] = val
        if cfg.neg_ev_pen > 0.0:
            for u in self.neg_avoid:
                if u not in occ and entry.get(u, inf) < inf:
                    entry[u] += cfg.neg_ev_pen
        block_sup = self.sim.team_has_supply(t) or (
            cfg.supply_after_s1 and self.sim.s.day <= mm.s1_end and bool(self.camps - occ)
        )
        if block_sup:
            for u in self.supply.keys() - occ:
                entry[u] = inf
        return entry

    def _is_job_done(self, u: int) -> bool:
        if u in self.high or u in self.wm:
            return self.is_open(u)
        return u in self.occ

    def _plan_jobs(self, team_ids: list[int]) -> None:
        mm = self.mm
        cfg = self.cfg
        occ = self.occ
        in_camp_window = bool(self.camps - occ) and (self.sim.s.day <= mm.s1_end + cfg.s1_focus_pad)
        if in_camp_window:
            remaining = set(self.camps - occ)
            if cfg.prioritize_scroll_gate and self.sim.s.teleport_scrolls >= 1:
                unopened_rb = [
                    sb for sb in self.refill - occ
                    if not self.is_open(sb)
                    and any(nb not in occ and mm.d.tiles[nb].type == 201 and mm.d.tiles[nb].level == 6 for nb in self.nb[sb])
                ]
                if unopened_rb and team_ids:
                    best_rb = min(unopened_rb, key=lambda u: min(self._dist(self.pos(t)).get(u, 999) for t in team_ids))
                    remaining.add(best_rb)
        else:
            remaining = (self.camps | self.supply.keys() | self.wm.keys() | self.high) - occ

        todo = {u for u in remaining if not self._is_job_done(u)}
        key = (tuple(team_ids), in_camp_window)
        if key == self.jobs_key and todo <= {u for t in team_ids for u in self.jobs[t]}:
            return
        self.jobs_key = key
        for t in self.teams:
            self.jobs[t] = []
            self.path[t] = []
        if not team_ids or not todo:
            return

        starts = [self.pos(t) for t in team_ids]
        ap_now = [self.sim.team_ap_avail(t) for t in team_ids]
        rec = max(1, int(mm.d.season["daily_action_recovery"]))
        day0 = self.sim.s.day
        points = sorted(todo)
        metric = {u: self._dist(u) for u in set(points) | set(starts)}

        def d(a: int, b: int) -> int:
            return metric[a].get(b, _INF_INT)

        routes: list[list[int]] = [[] for _ in team_ids]
        rest = set(points)
        while rest:
            best = None
            for u in sorted(rest):
                choices = []
                for j, route in enumerate(routes):
                    before = starts[j]
                    for i in range(len(route) + 1):
                        v = route[i] if i < len(route) else None
                        extra = d(before, u) + (d(u, v) - d(before, v) if v is not None else 0)
                        choices.append((extra, j, i))
                        before = v
                choices.sort()
                rank = (choices[1][0] - choices[0][0] if len(choices) > 1 else 0, -choices[0][0], -u)
                if best is None or rank > best[0]:
                    best = (rank, u, choices[0])
            assert best is not None
            _, u_ch, (_, j, i) = best
            routes[j].insert(i, u_ch)
            rest.remove(u_ch)

        late_w = cfg.camp_lateness_w
        mk_w = cfg.makespan_w
        s2_w = cfg.s2_cliff_w
        s1_end = mm.s1_end
        s2_end = mm.s2_end
        camps = self.camps
        prio_rb = cfg.prioritize_scroll_gate and self.sim.s.teleport_scrolls >= 1
        refill = self.refill

        def score(rs: list[list[int]]) -> float:
            lengths = []
            lateness = 0.0
            cliff = 0.0
            for idx_t, (start, route) in enumerate(zip(starts, rs)):
                length = 0
                cur = start
                for v in route:
                    length += d(cur, v)
                    if v in camps:
                        lateness += length
                        if s2_w > 0.0:
                            est_day = day0 + max(0, ceil((length - ap_now[idx_t]) / rec))
                            if est_day > s1_end:
                                cliff += 0.25 * s2_w
                            if est_day > s2_end:
                                cliff += s2_w + 1.5 * (est_day - s2_end)
                    elif prio_rb and v in refill:
                        lateness += 0.7 * length
                    cur = v
                lengths.append(length)
            return sum(lengths) + mk_w * max(lengths) + late_w * lateness + cliff

        cur_score = score(routes)
        for _ in range(28):
            best_score = cur_score
            best_routes = None
            for j, route in enumerate(routes):
                for i, u in enumerate(route):
                    for end in range(i + 2, len(route) + 1):
                        rr = routes.copy()
                        rr[j] = route[:i] + route[i:end][::-1] + route[end:]
                        c = score(rr)
                        if c < best_score - 1e-4:
                            best_score, best_routes = c, rr
                    base = routes.copy()
                    base[j] = route[:i] + route[i + 1 :]
                    for k, dest in enumerate(base):
                        for at in range(len(dest) + 1):
                            if j == k and i == at:
                                continue
                            rr = base.copy()
                            rr[k] = dest[:at] + [u] + dest[at:]
                            c = score(rr)
                            if c < best_score - 1e-4:
                                best_score, best_routes = c, rr
            if best_routes is None:
                break
            cur_score, routes = best_score, best_routes

        for t, route in zip(team_ids, routes):
            self.jobs[t] = route

    def _act(self, t: int, path: list[tuple[int, int, bool]]) -> tuple[bool, int]:
        sim = self.sim
        for i, (u, v, tele) in enumerate(path):
            if tele:
                if sim.fixed_teleport(t, u, wait_days_if_needed=False):
                    return True, i + 1
                return False, 0
            if v not in self.occ:
                if self.mm.d.tiles[v].type == 302 and not _merchant_cp_ok(sim):
                    return False, 0
                if sim.move_and_resolve(t, v, wait_days_if_needed=False):
                    return True, i + 1
                return False, 0
        return False, 0

    def _supply_chain(self, t: int) -> int | None:
        mm = self.mm
        pos = self.pos(t)
        occ = self.occ
        left = self.sim.s.team(t).buff_remaining("兵粮")
        if left <= 0:
            return None
        pending = self.supply_orders.get(t, [])
        if len(pending) == left and not occ.intersection(pending) and self.is_open(pending[0]):
            return pending.pop(0)
        eligible = (
            set(self.nb.keys()) - occ - self.high - self.wm.keys()
            - self.supply.keys() - self.camps - self.neg_avoid
        )
        owned_entry = {u: float(self.walk) for u in occ}
        dist_occ = self._dijkstra(pos, owned_entry, float(_INF_INT))
        assert isinstance(dist_occ, dict)
        max_acc = float(self.cfg.supply_max_otm)
        lam = self.bucket
        first = []
        for u in sorted(eligible):
            access = min((dist_occ.get(n, inf) for n in self.nb[u]), default=inf)
            if access > max_acc:
                continue
            loss = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
            int_p = 0.0
            if mm.d.tiles[u].type == 201 and mm.ev_ratio[u] > lam:
                intr = sum(1 for nb in self.nb[u] if nb not in occ and mm.ev_ratio[nb] > lam)
                int_p = max(0, intr - 3) * 0.35
            first.append((mm.supply_save[u] - 0.6 * loss - int_p - access, u, (u,)))
        frontier = sorted(first, reverse=True)[:80]
        best = None
        for depth in range(left):
            if not frontier:
                break
            best = frontier[0][2]
            if depth + 1 == left:
                break
            options = []
            for value, u, path in frontier:
                for v in self.nb[u]:
                    if v not in eligible or v in path:
                        continue
                    loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / lam)
                    int_p = 0.0
                    if mm.d.tiles[v].type == 201 and mm.ev_ratio[v] > lam:
                        intr = sum(1 for nb in self.nb[v] if nb not in occ and mm.ev_ratio[nb] > lam)
                        int_p = max(0, intr - 3) * 0.35
                    options.append((value + mm.supply_save[v] - 0.6 * loss - int_p, v, path + (v,)))
            frontier = []
            per_end: dict[int, int] = {}
            for cand in sorted(options, reverse=True):
                v = cand[1]
                if per_end.get(v, 0) < 3:
                    frontier.append(cand)
                    per_end[v] = per_end.get(v, 0) + 1
                    if len(frontier) == 100:
                        break
        if best:
            self.supply_orders[t] = list(best[1:])
            return best[0]
        return None

    def _pave(self, t: int) -> bool:
        goals = self.jobs[t]
        while goals and self._is_job_done(goals[0]):
            goals.pop(0)
            self.path[t] = []
        target = goals[0] if goals else None
        if self.sim.team_has_supply(t):
            v = self._supply_chain(t)
            if v is not None:
                if v in self.nb[self.pos(t)]:
                    return self._act(t, [(self.pos(t), v, False)])[0]
                # Bounded 0-portal occupied walk onto an occupied neighbor of v, then capture v!
                res_p = _live_occ_portal_path_with_hop_cap(self.sim, self.pos(t), v, max_hops=0)
                if res_p is not None:
                    otm_f, _, _ = res_p
                    if self.sim.s.food >= otm_f + self.mm.post_cost[v] - self.mm.supply_save[v]:
                        occ_nbs = [nb for nb in self.nb[v] if nb in self.occ]
                        if occ_nbs:
                            best_nb = min(
                                occ_nbs,
                                key=lambda nb: (_live_occ_portal_path_with_hop_cap(self.sim, self.pos(t), nb, max_hops=0) or (_INF_INT, 0, []))[0],
                            )
                            if best_nb != self.pos(t):
                                if not self.sim.move_to_occupied(t, best_nb, wait_days_if_needed=False):
                                    return False
                            if self.sim.move_and_resolve(t, v, wait_days_if_needed=False):
                                self.path[t] = []
                                return True
                return False
        if target is None:
            return False
        if not self.path[t]:
            dests = set(self.nb[target]) if target in self.high or target in self.wm else {target}
            res_d = self._dijkstra(self.pos(t), self._paver_entry(t), 0.15, dests)
            assert isinstance(res_d, tuple)
            self.path[t] = res_d[1]
        done, n = self._act(t, self.path[t])
        if done:
            self.path[t] = self.path[t][n:]
        return done

    def _try_early_unfreeze(self) -> bool:
        if not self.cfg.early_unfreeze or self._early_drain_done:
            return False
        sim = self.sim
        mm = self.mm
        if sim.s.teleport_scrolls <= 0 or not (self.camps - self.occ):
            return False
        if sim.s.day > mm.s2_end - 1:
            return False
        warm = [t for t in self.teams if sim.team_has_wm(t) and t not in self._unfreezing_teams]
        if not warm:
            return False
        unclaimed_wt = sum(k for w, k in mm.wm_towers if w not in self.occ)
        unclaimed_sup = set(mm.wm_super_targets) - self.occ
        if unclaimed_wt == 0:
            return False
        avoid_d = self.high | self.wm.keys() | self.supply.keys() | self.camps | self.neg_avoid
        open_l6_sb = [
            sb for sb in self.refill
            if sb not in self.occ and self.is_open(sb)
            and any(nb not in self.occ and nb not in avoid_d and mm.d.tiles[nb].type == 201 and mm.d.tiles[nb].level == 6 for nb in self.nb[sb])
        ]
        if not open_l6_sb:
            return False
        for tid in warm:
            rem = sim.team_wm_remaining(tid)
            if rem <= 1 or sim.team_ap_avail(tid) <= 0 or len(unclaimed_sup) - 1 > unclaimed_wt - 1:
                continue
            cands = []
            for sb in open_l6_sb:
                ch = _best_local_drain_chain(mm, self.occ, sb, rem - 1, min_level=6, avoid=avoid_d)
                if ch is not None and len(ch) == rem - 1:
                    near_c = min((self._dist(sb).get(c, 999) for c in (self.camps - self.occ)), default=999)
                    cands.append((near_c, sb))
            if not cands:
                continue
            cands.sort()
            if sim.scroll_and_resolve(tid, cands[0][1], wait_days_if_needed=False):
                self._unfreezing_teams.add(tid)
                self._early_drain_done = True
                self.jobs_key = None
                return True
        return False

    def _step_unfreezing(self, t: int) -> bool:
        sim = self.sim
        if not sim.team_has_wm(t):
            self._unfreezing_teams.discard(t)
            self.jobs_key = None
            return False
        if sim.team_ap_avail(t) <= 0:
            return False
        rem = sim.team_wm_remaining(t)
        avoid_d = self.high | self.wm.keys() | self.supply.keys() | self.camps | self.neg_avoid
        ch = _best_local_drain_chain(self.mm, self.occ, self.pos(t), rem, min_level=6, avoid=avoid_d)
        if not ch:
            ch = _best_local_drain_chain(self.mm, self.occ, self.pos(t), 1, min_level=5, avoid=avoid_d)
        if ch and sim.can_afford_now(t, ch[0]) and sim.move_and_resolve(t, ch[0], wait_days_if_needed=False):
            if not sim.team_has_wm(t):
                self._unfreezing_teams.discard(t)
                self.jobs_key = None
            return True
        return False

    def run(self) -> dict[str, Any]:
        sim = self.sim
        mm = self.mm
        max_day = min(mm.season_days - 8, mm.s2_end + 32)
        while sim.s.day <= max_day and not sim.eng.season_over(sim.s):
            rem_camps = self.camps - self.occ
            rem_gates = {u for u in (self.high | self.wm.keys()) if not self.is_open(u)}
            rem_sup = self.supply.keys() - self.occ
            has_sup_buff = any(sim.team_has_supply(t) for t in self.teams)
            if not rem_camps and not rem_gates and not rem_sup and not has_sup_buff and not self._unfreezing_teams:
                break

            if self._try_early_unfreeze():
                continue

            unfrz_prog = False
            for ut in sorted(list(self._unfreezing_teams)):
                if self._step_unfreezing(ut):
                    unfrz_prog = True
                    break
            if unfrz_prog:
                continue

            pavers = [t for t in self.teams if not sim.team_has_wm(t)]
            if not pavers:
                break
            self._plan_jobs(pavers)
            pavers.sort(key=lambda t: (-sim.team_ap_avail(t), t))
            acted = False
            for t in pavers:
                if self._pave(t):
                    acted = True
                    break
            if acted:
                continue
            # If any paver ran out of jobs while another has >=2 jobs, rebalance!
            if any(not self.jobs[t] and sim.team_ap_avail(t) > 0 for t in pavers) and any(len(self.jobs[t]) >= 2 for t in pavers):
                self.jobs_key = None
                self._plan_jobs(pavers)
                for t in sorted(pavers, key=lambda x: (-sim.team_ap_avail(x), x)):
                    if self._pave(t):
                        acted = True
                        break
                if acted:
                    continue
            if sim.s.day >= max_day:
                break
            sim.end_day()

        # Drain any remaining Supply charges cleanly before Phase 2 WM harvest
        for t in self.teams:
            for _ in range(16):
                if not sim.team_has_supply(t) or sim.s.day >= max_day:
                    break
                if self._pave(t):
                    continue
                if sim.s.day < max_day:
                    sim.end_day()
                else:
                    break

        ok_wm = execute_live_coupled_wm_harvest(sim, allow_l5_bridge=self.cfg.wm_l5_bridge)
        return {
            "ok_wm": ok_wm,
            "day": sim.s.day,
            "otm": sim.total_otm,
            "wm": sim.wm_gained,
            "camp": sim.camp_food_gained,
            "supply": sim.supply_saved,
        }


def default_hybrid_macro_configs() -> list[HybridMacroConfig]:
    """Diverse map-agnostic Regional Paver + Exact Live Coupled WM Harvest suite."""
    return [
        HybridMacroConfig("v11h_r22_l5b1", urgency=10.0, interior_w=1.3, occ_mult=1.30, s1_focus_pad=4, camp_lateness_w=0.32, s2_cliff_w=0.0, makespan_w=0.22, supply_after_s1=False, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r22_l5b0", urgency=10.0, interior_w=1.3, occ_mult=1.30, s1_focus_pad=4, camp_lateness_w=0.32, s2_cliff_w=0.0, makespan_w=0.22, supply_after_s1=False, wm_l5_bridge=False),
        HybridMacroConfig("v11h_r22_ps1_o16", urgency=10.0, interior_w=1.3, occ_mult=1.60, s1_focus_pad=4, camp_lateness_w=0.32, s2_cliff_w=0.0, makespan_w=0.22, supply_after_s1=True, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r22_s2c80", urgency=10.0, interior_w=1.3, occ_mult=1.40, s1_focus_pad=4, camp_lateness_w=0.35, s2_cliff_w=80.0, makespan_w=0.45, supply_after_s1=True, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r22_s2c180", urgency=10.0, interior_w=1.3, occ_mult=1.40, s1_focus_pad=6, camp_lateness_w=0.40, s2_cliff_w=180.0, makespan_w=0.75, supply_after_s1=True, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r22_unfrz", urgency=10.0, interior_w=1.3, occ_mult=1.40, s1_focus_pad=4, camp_lateness_w=0.35, s2_cliff_w=120.0, makespan_w=0.50, supply_after_s1=True, early_unfreeze=True, prioritize_scroll_gate=True, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r20_i30_o19", urgency=7.5, interior_w=3.0, occ_mult=1.90, s1_focus_pad=4, camp_lateness_w=0.20, s2_cliff_w=0.0, makespan_w=0.22, supply_after_s1=True, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r23_u13_o13", urgency=13.0, interior_w=1.3, occ_mult=1.30, s1_focus_pad=2, camp_lateness_w=0.45, s2_cliff_w=60.0, makespan_w=0.30, supply_after_s1=False, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r22_pad2_o19", urgency=10.0, interior_w=1.6, occ_mult=1.90, s1_focus_pad=2, camp_lateness_w=0.32, s2_cliff_w=60.0, makespan_w=0.25, supply_after_s1=True, wm_l5_bridge=True),
        HybridMacroConfig("v11h_r22_unfrz_no", urgency=10.0, interior_w=1.3, occ_mult=1.35, s1_focus_pad=4, camp_lateness_w=0.32, s2_cliff_w=0.0, makespan_w=0.22, supply_after_s1=True, early_unfreeze=True, prioritize_scroll_gate=False, wm_l5_bridge=True),
    ]


def run_hybrid_macro(sim: SimSession, cfg: HybridMacroConfig) -> dict[str, Any]:
    return HybridMacroPlanner(sim, cfg).run()


@dataclass(frozen=True)
class WingMacroConfig:
    """WingMacro topology-preserving boundary paver (hvC<=13) + S2 camp rescue + exact live coupled WM harvest."""
    name: str
    wing_design: int = 15            # WingMacro design (0..15; e.g. 12, 13, 14, 15!)
    defer_wm: bool = True            # hold WM carriers until all gates/camps/supplies open, then exact live DP!
    s2_camp_boost: float = 0.0       # extra reward on camps before s2_end (0..120)
    delay_supply_to_s2: bool = False  # suppress supply tower grabs until day > s1_end (or s2_end if >= 2)
    early_unfreeze: bool = False     # unfreeze Carrier #1 onto open L6 scroll boss if sc>=1 -> 3rd paver!
    prioritize_scroll_gate: bool = False
    wm_l5_bridge: bool = True        # allow net-EV-positive fresh L5/L6 bridges in Phase 2 WM DP
    neg_ev_avoid: bool = True        # hard avoidance of neg-EV 203_L1 and over-bridged 302 tiles
    occ_mult_scale: float = 1.0      # optional scale on WingMacro occupied-step weight


class WingMacroPlanner(WingMacro):
    """Map-agnostic v11 WingMacro: preserves hvC<=13 via articulation+ear absorption, then exact live coupled WM DP."""

    def __init__(self, sim: SimSession, cfg: WingMacroConfig) -> None:
        super().__init__(sim, cfg.wing_design)
        self.v11_cfg = cfg
        self.neg_avoid_v11 = _neg_ev_avoid_set(self.mm)
        self._unfreezing_teams: set[int] = set()
        self._early_drain_done = False
        self.cut = min(self.mm.season_days - 8, self.mm.s2_end + 32)

    def _paver_entry(self, t: int) -> dict[int, float]:
        res = super()._paver_entry(t)
        cfg = self.v11_cfg
        if abs(cfg.occ_mult_scale - 1.0) > 1e-6:
            for u in self.occ:
                res[u] = res[u] * cfg.occ_mult_scale
        if cfg.neg_ev_avoid:
            for u in self.neg_avoid_v11:
                if u not in self.occ and u in res and res[u] < inf:
                    res[u] += 36.0
        return res

    def _choose(self, t: int):
        sim = self.sim
        cfg = self.v11_cfg
        first = {r[0] for r in self.couriers.values() if r} if not cfg.defer_wm else set()
        pending = (self.camps | self.high | self.wm.keys() | self.supply.keys()) - self.occ
        held = {g for h, g in self.selection.items() if h != t and g in pending}
        costs = self._paver_entry(t)
        allow_sup = not sim.team_has_supply(t) and (
            not cfg.delay_supply_to_s2 or sim.s.day > self.mm.s1_end or not (self.camps - self.occ)
        )
        for u in self.supply.keys() - self.occ:
            if allow_sup:
                costs[u] = 3.0
            else:
                costs[u] = inf
        distances = self._dijkstra(self.pos(t), costs, 0.03)
        end = self.mm.s1_end if sim.s.day <= self.mm.s1_end else self.mm.s2_end
        camp_price = (115.0 + cfg.s2_camp_boost * 0.5) if sim.s.day <= self.mm.s1_end else (
            (90.0 + cfg.s2_camp_boost) if sim.s.day <= self.mm.s2_end else 35.0
        )
        cand = []
        for u in sorted(pending):
            if u in held:
                continue
            if u in self.supply and not allow_sup:
                continue
            gate_job = u in self.high or u in self.wm
            if gate_job and self.open(u):
                continue
            goals = set(self.nb[u]) if gate_job else {u}
            cost = min((distances.get(v, inf) for v in goals), default=inf)
            if cost == inf:
                continue
            nearest = self._dist(u)
            cluster = sum(1.0 / max(1, nearest.get(v, 999)) for v in pending if v != u)
            reward = 0.0
            if u in self.camps:
                reward = camp_price
                if sim.s.day <= end and nearest.get(self.pos(t), 999) <= (end - sim.s.day + 1) * 5:
                    reward += 24.0 + cfg.s2_camp_boost * 0.4
            if u in self.refill:
                if cfg.prioritize_scroll_gate and sim.s.teleport_scrolls >= 1 and sim.s.day <= self.mm.s2_end:
                    # Pull L6-adjacent scroll boss forward to trigger 0-loss early scroll-unfreeze!
                    if any(nb not in self.occ and self.mm.d.tiles[nb].type == 201 and self.mm.d.tiles[nb].level == 6 for nb in self.nb[u]):
                        reward += 135.0
                elif not cfg.defer_wm:
                    reward += (100.0, 60.0, 140.0)[(self.design // 3) % 3] if not sim.s.teleport_scrolls else 35.0
                else:
                    reward += 25.0
            if u in first:
                reward += 48.0
            if u in self.supply:
                reward += 22.0 if sim.s.day > self.mm.s1_end else -18.0
            crowd = sum(max(0, 9 - nearest.get(v, 999)) * 3.0 for v in held)
            cand.append((cost - reward - 15.0 * cluster + crowd, u, goals))
        if not cand:
            return None, []
        _, target, goals = min(cand)
        _, path = self._dijkstra(self.pos(t), costs, 0.03, goals)
        return target, path

    def _discount(self, t, *, excluded=(), anchor=None, horizon=None, cross_zone=False, origin_zone=None):
        ex = set(excluded) | (self.neg_avoid_v11 if self.v11_cfg.neg_ev_avoid else set())
        return super()._discount(
            t, excluded=ex, anchor=anchor, horizon=horizon, cross_zone=cross_zone, origin_zone=origin_zone
        )

    def _activate(self) -> bool:
        if self.v11_cfg.defer_wm:
            return False
        return super()._activate()

    def _try_early_unfreeze(self) -> bool:
        cfg = self.v11_cfg
        if not cfg.early_unfreeze or self._early_drain_done:
            return False
        sim = self.sim
        mm = self.mm
        if sim.s.teleport_scrolls <= 0 or not (self.camps - self.occ) or sim.s.day > mm.s2_end - 1:
            return False
        warm = [t for t in self.teams if sim.team_has_wm(t) and t not in self._unfreezing_teams]
        if not warm:
            return False
        unclaimed_wt = sum(k for w, k in mm.wm_towers if w not in self.occ)
        unclaimed_sup = set(mm.wm_super_targets) - self.occ
        if unclaimed_wt == 0:
            return False
        avoid_d = self.high | self.wm.keys() | self.supply.keys() | self.camps | self.neg_avoid_v11
        open_l6_sb = [
            sb for sb in self.refill
            if sb not in self.occ and self.open(sb)
            and any(nb not in self.occ and nb not in avoid_d and mm.d.tiles[nb].type == 201 and mm.d.tiles[nb].level == 6 for nb in self.nb[sb])
        ]
        if not open_l6_sb:
            return False
        for tid in warm:
            rem = sim.team_wm_remaining(tid)
            if rem <= 1 or sim.team_ap_avail(tid) <= 0 or len(unclaimed_sup) - 1 > unclaimed_wt - 1:
                continue
            cands = []
            for sb in open_l6_sb:
                ch = _best_local_drain_chain(mm, self.occ, sb, rem - 1, min_level=6, avoid=avoid_d)
                if ch is not None and len(ch) == rem - 1:
                    near_c = min((self._dist(sb).get(c, 999) for c in (self.camps - self.occ)), default=999)
                    cands.append((near_c, sb))
            if not cands:
                continue
            cands.sort()
            if sim.scroll_and_resolve(tid, cands[0][1], wait_days_if_needed=False):
                self._unfreezing_teams.add(tid)
                self._early_drain_done = True
                return True
        return False

    def _step_unfreezing(self, t: int) -> bool:
        sim = self.sim
        if not sim.team_has_wm(t):
            self._unfreezing_teams.discard(t)
            return False
        if sim.team_ap_avail(t) <= 0:
            return False
        rem = sim.team_wm_remaining(t)
        avoid_d = self.high | self.wm.keys() | self.supply.keys() | self.camps | self.neg_avoid_v11
        ch = _best_local_drain_chain(self.mm, self.occ, self.pos(t), rem, min_level=6, avoid=avoid_d)
        if not ch:
            ch = _best_local_drain_chain(self.mm, self.occ, self.pos(t), 1, min_level=5, avoid=avoid_d)
        if ch and sim.can_afford_now(t, ch[0]) and sim.move_and_resolve(t, ch[0], wait_days_if_needed=False):
            if not sim.team_has_wm(t):
                self._unfreezing_teams.discard(t)
            return True
        return False

    def _harvest(self, t: int) -> bool:
        if self.v11_cfg.defer_wm:
            if t in self._unfreezing_teams:
                return self._step_unfreezing(t)
            return False
        return super()._harvest(t)

    def run(self) -> dict[str, Any]:
        cfg = self.v11_cfg
        sim = self.sim
        if not cfg.defer_wm:
            res = super().run()
            # Ensure zero stranded WM or unopened supers via live coupled harvest!
            if (set(self.mm.wm_super_targets) - self.occ) or (set(self.wm) - self.occ) or sum(sim.team_wm_remaining(t) for t in self.teams) > 0:
                execute_live_coupled_wm_harvest(sim, allow_l5_bridge=cfg.wm_l5_bridge)
            return {
                "ok_wm": sum(sim.team_wm_remaining(t) for t in self.teams) == 0,
                "day": sim.s.day,
                "otm": sim.total_otm,
                "wm": sim.wm_gained,
                "camp": sim.camp_food_gained,
                "supply": sim.supply_saved,
            }

        # Deferred-WM mode: WingMacro opens ALL camps, super gates, WM tower gates, and supply towers at hvC<=13!
        while sim.s.day <= self.cut and not sim.eng.season_over(sim.s):
            rem_camps = self.camps - self.occ
            rem_gates = {u for u in (self.high | self.wm.keys()) if not self.open(u)}
            rem_sup = self.supply.keys() - self.occ
            has_sup = any(sim.team_has_supply(t) for t in self.teams)
            if not rem_camps and not rem_gates and not rem_sup and not has_sup and not self._unfreezing_teams:
                break

            if self._try_early_unfreeze():
                continue

            acted = False
            for ut in sorted(list(self._unfreezing_teams)):
                if self._step_unfreezing(ut):
                    acted = True
                    break
            if acted:
                continue

            pavers = [t for t in self.teams if not sim.team_has_wm(t)]
            if not pavers:
                break
            self._paver_jobs(pavers)
            pavers.sort(key=lambda t: (-sim.team_ap_avail(t), t))
            for t in pavers:
                if self._pave(t):
                    acted = True
                    break
            if acted:
                continue
            if sim.s.day >= self.cut:
                break
            sim.end_day()

        # Spend any remaining Supply charges cleanly before Phase 2 WM harvest
        for t in self.teams:
            for _ in range(16):
                if not sim.team_has_supply(t) or sim.s.day >= self.cut:
                    break
                if self._discount(t):
                    continue
                if sim.s.day < self.cut:
                    sim.end_day()
                else:
                    break

        ok_wm = execute_live_coupled_wm_harvest(sim, allow_l5_bridge=cfg.wm_l5_bridge)
        return {
            "ok_wm": ok_wm,
            "day": sim.s.day,
            "otm": sim.total_otm,
            "wm": sim.wm_gained,
            "camp": sim.camp_food_gained,
            "supply": sim.supply_saved,
        }


def default_wing_macro_configs() -> list[WingMacroConfig]:
    """Map-agnostic WingMacroPlanner designs combining WingMacro hvC<=13 with exact live coupled WM harvest."""
    return [
        WingMacroConfig("v11w_d15_def_l5b1", wing_design=15, defer_wm=True, s2_camp_boost=0.0, wm_l5_bridge=True),
        WingMacroConfig("v11w_d15_def_l5b0", wing_design=15, defer_wm=True, s2_camp_boost=0.0, wm_l5_bridge=False),
        WingMacroConfig("v11w_d12_def_l5b1", wing_design=12, defer_wm=True, s2_camp_boost=0.0, wm_l5_bridge=True),
        WingMacroConfig("v11w_d14_def_l5b1", wing_design=14, defer_wm=True, s2_camp_boost=0.0, wm_l5_bridge=True),
        WingMacroConfig("v11w_d15_s2b60", wing_design=15, defer_wm=True, s2_camp_boost=60.0, delay_supply_to_s2=True, wm_l5_bridge=True),
        WingMacroConfig("v11w_d15_s2b110", wing_design=15, defer_wm=True, s2_camp_boost=110.0, delay_supply_to_s2=True, wm_l5_bridge=True),
        WingMacroConfig("v11w_d15_unfrz", wing_design=15, defer_wm=True, s2_camp_boost=40.0, early_unfreeze=True, prioritize_scroll_gate=True, wm_l5_bridge=True),
        WingMacroConfig("v11w_d15_o135", wing_design=15, defer_wm=True, s2_camp_boost=30.0, occ_mult_scale=1.35, wm_l5_bridge=True),
        WingMacroConfig("v11w_d15_live", wing_design=15, defer_wm=False, s2_camp_boost=0.0, wm_l5_bridge=True),
        WingMacroConfig("v11w_d13_def_l5b1", wing_design=13, defer_wm=True, s2_camp_boost=20.0, wm_l5_bridge=True),
    ]


def run_wing_macro(sim: SimSession, cfg: WingMacroConfig) -> dict[str, Any]:
    return WingMacroPlanner(sim, cfg).run()


def _strip_wm_phase_jobs(
    mm: MapModel,
    base_sim: SimSession,
    jobs: dict[int, list[tuple[float, int, bool, bool]]],
) -> dict[int, list[tuple[float, int, bool, bool]]]:
    """Keep only free-paver paving jobs (camps, supply towers, and gate-open approaches), deferring all WM super captures."""
    camps = set(mm.camps)
    sups = set(dict(mm.supply_towers))
    supers = set(mm.wm_super_targets)
    wms = set(dict(mm.wm_towers))
    warm_at_bagua = {t.team_id for t in base_sim.s.teams if base_sim.team_has_wm(t.team_id)}
    out: dict[int, list[tuple[float, int, bool, bool]]] = {t: [] for t in jobs}
    for t, items in jobs.items():
        if t in warm_at_bagua:
            continue
        for idx, u, w, s in items:
            # Drop any WM-carrier job (super capture, WM tower capture, WM drain); keep camps, supplies, and paver approaches!
            if w or u in supers or u in wms:
                continue
            out[t].append((idx, u, False, s))
    return out


def _open_remaining_gates_with_wing(sim: SimSession, wing_design: int = 15) -> None:
    """Finish opening any still-closed super/WM gates or unclaimed supply towers using WingMacroPlanner paving."""
    mm = sim.mm
    high = set(mm.wm_super_targets) | set(dict(mm.wm_towers))
    camps = set(mm.camps)
    sups = set(dict(mm.supply_towers))
    rem_camps = camps - sim.s.occupied_tiles
    rem_gates = {u for u in high if not _is_open(mm, sim.s.occupied_tiles, u)}
    rem_sups = sups - sim.s.occupied_tiles
    has_sup = any(sim.team_has_supply(t.team_id) for t in sim.s.teams)
    if not rem_camps and not rem_gates and not rem_sups and not has_sup:
        return
    cfg = WingMacroConfig(
        name="v11_gate_close",
        wing_design=wing_design,
        defer_wm=True,
        s2_camp_boost=30.0,
        wm_l5_bridge=True,
    )
    runner = WingMacroPlanner(sim, cfg)
    while sim.s.day <= runner.cut and not sim.eng.season_over(sim.s):
        if (
            not (camps - sim.s.occupied_tiles)
            and not {u for u in high if not _is_open(mm, sim.s.occupied_tiles, u)}
            and not (sups - sim.s.occupied_tiles)
            and not any(sim.team_has_supply(t.team_id) for t in sim.s.teams)
        ):
            break
        pavers = [t for t in runner.teams if not sim.team_has_wm(t)]
        if not pavers:
            break
        runner._paver_jobs(pavers)
        pavers.sort(key=lambda t: (-sim.team_ap_avail(t), t))
        acted = False
        for t in pavers:
            if runner._pave(t):
                acted = True
                break
        if acted:
            continue
        if sim.s.day >= runner.cut:
            break
        sim.end_day()


def rethread_and_harvest(
    source: SimSession,
    *,
    flavor: int = 21,
    wing: int | None = 15,
    defer_wm_to_exact_dp: bool = True,
    allow_l5_bridge: bool = True,
    try_camp_advances: int = 0,
    use_residual_footprint: bool = False,
    submarg_scale: float = 1.0,
    enroute_302: bool = False,
    footprint_scale: float = 1.0,
) -> list[tuple[str, SimSession]]:
    """Rethread a macro skeleton through dynamic wing-aware pricing + exact live coupled WM harvest!

    100% map-agnostic. Returns list of `(tag, completed_sim)` candidates.
    """
    from solver.macro.deadlines import advance_camps, residual_prices
    from solver.macro.rethread import _landmarks, rethread

    mm = source.mm
    results: list[tuple[str, SimSession]] = []

    def _run_one(src: SimSession, tag_prefix: str) -> None:
        fp = None
        if use_residual_footprint and wing is None:
            raw_fp = residual_prices(src)
            fp = {u: w * footprint_scale for u, w in raw_fp.items()} if footprint_scale != 1.0 else raw_fp
        # Variant A: Direct wing-rethread with harvest=True (baseline comparator) + zero-stranded drain
        if not defer_wm_to_exact_dp:
            s_a = rethread(
                src,
                flavor,
                verbose=False,
                wing=wing,
                harvest=True,
                footprint=fp,
                submarg_scale=submarg_scale,
                enroute_302=enroute_302,
            )
            _open_remaining_gates_with_wing(s_a, wing_design=wing if wing is not None else 15)
            if (
                (set(mm.wm_super_targets) - s_a.s.occupied_tiles)
                or (set(dict(mm.wm_towers)) - s_a.s.occupied_tiles)
                or sum(s_a.team_wm_remaining(t.team_id) for t in s_a.s.teams) > 0
            ):
                execute_live_coupled_wm_harvest(s_a, allow_l5_bridge=allow_l5_bridge)
            results.append((f"{tag_prefix}_w{wing}_h1", s_a))
            return

        # Variant B: Strip old WM super moves -> rethread ONLY clean paving skeleton -> exact live coupled WM DP!
        base, jobs, cut, pretiles = _landmarks(src, False, True)
        paver_jobs = _strip_wm_phase_jobs(mm, base, jobs)
        s_b = rethread(
            src,
            flavor,
            setup=(base, paver_jobs, cut, pretiles),
            verbose=False,
            wing=wing,
            harvest=False,
            footprint=fp,
            submarg_scale=submarg_scale,
            enroute_302=enroute_302,
        )
        _open_remaining_gates_with_wing(s_b, wing_design=wing if wing is not None else 15)
        execute_live_coupled_wm_harvest(s_b, allow_l5_bridge=allow_l5_bridge)
        results.append((f"{tag_prefix}_w{wing}_dp{'b1' if allow_l5_bridge else 'b0'}", s_b))

    _run_one(source, "rt")

    if try_camp_advances > 0:
        for idx_c, (adv_sim, _edits) in enumerate(advance_camps(source, try_camp_advances)):
            _run_one(adv_sim, f"adv{idx_c}")

    return results


def _find_occ_walk_inner_merchants(sim: SimSession, tid: int, dst: int) -> list[int]:
    """Map-agnostic detection of uncaptured net-positive 302 merchants lying along an occupied walk."""
    mm = sim.mm
    lam = mm.marginal_ev_cutoff
    if sim.team_has_wm(tid) or sim.team_has_supply(tid):
        return []
    cur = sim.s.team(tid).tile_id
    occ = sim.s.occupied_tiles
    if cur == dst or cur not in occ or dst not in occ:
        return []
    occ_g = mm.G.subgraph(occ)
    if not nx.has_path(occ_g, cur, dst):
        return []
    sp = nx.shortest_path(occ_g, cur, dst)
    stops: list[int] = []
    seen: set[int] = set()
    for u in sp:
        for v in sorted(mm.G[u]):
            if v not in occ and v not in seen and mm.d.tiles[v].type == 302 and mm.ev_ratio[v] > lam:
                on_sp = sum(1 for nb in mm.G[v] if nb in sp)
                inner = all(mm.d.tiles[nb].level <= 2 for nb in mm.G[v] if mm.d.tiles[nb].type == 201)
                if on_sp >= 2 or inner:
                    stops.append(v)
                    seen.add(v)
    return stops


def _fresh_min_cost_path(
    mm: MapModel,
    occ: set[int],
    src: int,
    dst: int,
    avoid: set[int],
    *,
    occ_w: float = 8.0,
) -> tuple[float, list[int]]:
    """Shortest path src -> dst preferring net-positive 302/303/L3 tiles over occupied backtracks."""
    lam = mm.marginal_ev_cutoff
    dist: dict[int, float] = {src: 0.0}
    par: dict[int, int | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-9:
            continue
        if u == dst:
            path: list[int] = []
            cur: int | None = dst
            while cur is not None:
                path.append(cur)
                cur = par[cur]
            path.reverse()
            return d, path
        for v in mm.G[u]:
            if v != dst and v in avoid and v not in occ:
                continue
            if v in occ:
                w = occ_w
            elif mm.d.tiles[v].type == 302 and mm.ev_ratio[v] > lam:
                w = 0.05
            elif mm.d.tiles[v].type == 303 and mm.ev_ratio[v] >= lam:
                w = 0.10
            else:
                w = max(0.20, mm.post_cost[v] - mm.base_exp[v] / lam + 0.40)
            nd = d + w
            if nd + 1e-9 < dist.get(v, inf):
                dist[v] = nd
                par[v] = u
                heapq.heappush(pq, (nd, v))
    return inf, []


def _plan_deadend_return_via_302(
    mm: MapModel,
    occ: set[int],
    src: int,
    dst: int,
    avoid: set[int],
    *,
    max_steps: int = 18,
    max_merchants: int = 2,
    max_detour: int = 10,
    include_high_ev_203: bool = False,
) -> list[tuple[str, int]]:
    """Replace an expensive occupied dead-end backtrack with a fresh corridor through inner-ring 302s."""
    lam = mm.marginal_ev_cutoff
    d_src = mm.bfs_dist(src, use_tp=False)
    d_dst = mm.bfs_dist(dst, use_tp=False)
    direct = d_src.get(dst, 999)
    pool = set(mm.merchants)
    if include_high_ev_203:
        pool |= {u for u in mm.G if mm.d.tiles[u].type == 203 and mm.ev_ratio[u] > lam + 0.05}
    cands = [
        m for m in sorted(pool)
        if m not in occ and m not in avoid and mm.ev_ratio[m] > lam
        and d_src.get(m, 999) + d_dst.get(m, 999) <= direct + max_detour
        and d_src.get(m, 999) <= max(10, max_detour + 4)
    ]
    if not cands:
        return []
    sim_occ = set(occ)
    cur = src
    ops: list[tuple[str, int]] = []
    tot_steps = 0
    picked = 0
    rem = set(cands)
    while rem and picked < max_merchants:
        # Pick closest remaining candidate from current position (biased toward progress to dst)
        best_choice = None
        for m in sorted(rem):
            c_m, p_m = _fresh_min_cost_path(mm, sim_occ, cur, m, avoid, occ_w=10.0)
            if not p_m or len(p_m) - 1 > 10:
                continue
            _, p_d = _fresh_min_cost_path(mm, sim_occ | set(p_m), m, dst, avoid, occ_w=8.0)
            if not p_d or tot_steps + len(p_m) - 1 + len(p_d) - 1 > max_steps:
                continue
            key = (len(p_m) - 1 + 0.15 * (len(p_d) - 1), c_m, m)
            if best_choice is None or key < best_choice[0]:
                best_choice = (key, m, p_m)
        if best_choice is None:
            break
        _, m, p_m = best_choice
        rem.discard(m)
        for v in p_m[1:]:
            if v not in sim_occ:
                ops.append(("CAP", v))
                sim_occ.add(v)
            else:
                ops.append(("MOVE", v))
        tot_steps += len(p_m) - 1
        cur = m
        picked += 1
    if not picked:
        return []
    _, p_end = _fresh_min_cost_path(mm, sim_occ, cur, dst, avoid, occ_w=8.0)
    if not p_end:
        return []
    for v in p_end[1:]:
        if v not in sim_occ:
            ops.append(("CAP", v))
            sim_occ.add(v)
        else:
            ops.append(("MOVE", v))
    return ops


def refine_postbagua_macro(
    source: SimSession,
    *,
    enable_occ_merch: bool = True,
    leaf_trim_idx: int = 0,
    deadend_merchants: int = 0,
    deadend_max_steps: int = 18,
    deadend_max_detour: int = 10,
    deadend_include_203: bool = False,
    deadend_slack_days: float = 2.0,
    insert_triangle_surplus: bool = False,
    allow_l5_bridge: bool = True,
    min_bridge_level: int = 5,
) -> SimSession | None:
    """100% map-agnostic low-OTM post-Bagua macro refiner.

    Takes ANY completed macro `source`, locates its Bagua unlock and post-Bagua WM harvest
    boundary automatically from `MapModel`, and replays the free-paver queues with:
      1. En-route inner-ring 302 merchant sweeping along occupied walks (eliminates Stage-3
         return trips into starter/inner L1-L2 corridors!).
      2. Shortcut-preserving supply-loop leaf trimming (preserves S1 camp deadlines when
         en-route merchants are inserted before S1 without inflating supply OTM).
      3. Optional S2-slack-safe dead-end return corridors routed through inner-ring 302s.
      4. Coupled live 2-carrier WM + Mid-Tour L6 Drain + L5 bridge DP (`execute_live_coupled_wm_harvest`).
    """
    from solver.macro.dispatch import replay_prefix

    mm = source.mm
    lines = list(source.lines)
    bag_cut: int | None = None
    owned = {mm.start_tile}
    for i, line in enumerate(lines):
        p = line.split()
        if len(p) >= 3 and p[0] in ("OCCUPY", "TRAIN", "TRADE", "TELEPORT"):
            owned.add(int(p[2]))
            if mm.badge_set <= owned:
                bag_cut = i + 1
                break
    if bag_cut is None:
        return None

    # Locate the first post-Bagua WM tower capture (which starts the final coupled WM harvest)
    wm_set = set(dict(mm.wm_towers))
    s_bag = replay_prefix(SimSession(mm), lines[:bag_cut])
    unclaimed_wms = wm_set - s_bag.s.occupied_tiles
    pre_wm_cut = len(lines)
    if unclaimed_wms:
        for i in range(bag_cut, len(lines)):
            p = lines[i].split()
            if len(p) >= 3 and p[0] == "OCCUPY" and int(p[2]) in unclaimed_wms:
                j = i
                while j > bag_cut and lines[j - 1].startswith("MOVE "):
                    j -= 1
                pre_wm_cut = j
                break

    free_teams = sorted(t.team_id for t in s_bag.s.teams if not s_bag.team_has_wm(t.team_id))
    if not free_teams:
        return None

    qs: dict[int, list[tuple[str, int]]] = {tid: [] for tid in free_teams}
    for line in lines[bag_cut:pre_wm_cut]:
        p = line.split()
        if len(p) < 3 or p[0].startswith("Day") or p[0] in ("PATROL", "BUY_LEVEL", "SELECT_TEAM"):
            continue
        cmd, t, u = p[0], int(p[1][1:]), int(p[2])
        if t not in qs:
            continue
        if cmd == "MOVE":
            if len(p) >= 4 and p[3] == "CONTINUOUS_EXPANSION":
                continue
            qs[t].append(("MOVE", u))
        elif cmd == "TELEPORT":
            qs[t].append(("TELEPORT", u))
        elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
            qs[t].append(("CAP", u))

    # Shortcut-preserving 1-tile leaf trim on the first supply tower loop when occ-merch is active
    sup_set = set(dict(mm.supply_towers))
    if enable_occ_merch and leaf_trim_idx >= 0:
        for tid in free_teams:
            q = qs[tid]
            sup_idx = next((i for i, (k, u) in enumerate(q) if k == "CAP" and u in sup_set), None)
            if sup_idx is None:
                continue
            end_blk = sup_idx + 1
            while end_blk < len(q):
                k, u = q[end_blk]
                if k == "CAP" and (u in mm.camps or mm.d.tiles[u].level != 3):
                    break
                end_blk += 1
            blk = q[sup_idx + 1 : end_blk]
            caps = [u for k, u in blk if k == "CAP"]
            cands = [caps[i] for i in range(1, len(caps) - 1) if caps[i + 1] in mm.G[caps[i - 1]]]
            if cands and leaf_trim_idx < len(cands):
                dropped = cands[leaf_trim_idx]
                q[sup_idx + 1 : end_blk] = [(k, u) for (k, u) in blk if not (k == "CAP" and u == dropped)]
            break

    s = s_bag.clone()
    wm_avoid = set(mm.wm_super_targets) | wm_set | sup_set | set(mm.camps)
    deadend_cnt = 0

    def _next_camp_steps(tid: int) -> int:
        for idx, (k, u) in enumerate(qs[tid]):
            if k == "CAP" and u in mm.camps and u not in s.s.occupied_tiles:
                return idx
        return _INF_INT

    def _try_step(tid: int) -> bool:
        nonlocal deadend_cnt
        q = qs[tid]
        while q:
            kind, u = q[0]
            if kind == "CAP" and u in s.s.occupied_tiles:
                q.pop(0)
                continue
            if kind == "MOVE" and s.s.team(tid).tile_id == u:
                q.pop(0)
                continue
            break
        if not q:
            return False
        kind, u = q[0]
        if kind == "MOVE":
            if u not in s.s.occupied_tiles:
                q.pop(0)
                return True
            if enable_occ_merch:
                ms = _find_occ_walk_inner_merchants(s, tid, u)
                if ms:
                    q[:1] = [("CAP", m) for m in ms] + [("MOVE", u)]
                    kind, u = q[0]
            if kind == "MOVE":
                if s.move_to_occupied(tid, u, wait_days_if_needed=False):
                    q.pop(0)
                    return True
                return False
        if kind == "TELEPORT":
            pad = u if u in mm.portals and s.s.team(tid).tile_id == u else mm.portals.get(u, u)
            if pad not in mm.portals:
                q.pop(0)
                return True
            if pad in s.s.occupied_tiles and s.s.team(tid).tile_id != pad:
                if enable_occ_merch:
                    ms = _find_occ_walk_inner_merchants(s, tid, pad)
                    if ms:
                        q[:0] = [("CAP", m) for m in ms]
                        kind, u = q[0]
                if kind == "TELEPORT":
                    if not s.move_to_occupied(tid, pad, wait_days_if_needed=False):
                        return False
            if kind == "TELEPORT":
                if s.fixed_teleport(tid, pad, wait_days_if_needed=False):
                    q.pop(0)
                    return True
                return False
        if kind == "CAP":
            if (
                deadend_merchants > 0
                and deadend_cnt == 0
                and s.s.day > mm.s1_end
                and s.s.day <= mm.s2_end
                and not s.team_has_wm(tid)
                and not s.team_has_supply(tid)
                and u not in mm.camps
            ):
                cur = s.s.team(tid).tile_id
                occ_cost, _ = s.occ_portal_plan(cur, u)
                c_steps = _next_camp_steps(tid)
                days_to_s2 = mm.s2_end - s.s.day + 1
                if 56 <= occ_cost < 500 and (days_to_s2 - c_steps / 6.0) >= deadend_slack_days:
                    dst_idx = 0
                    dst_u = u
                    for k_i in range(1, min(9, len(q))):
                        if q[k_i][0] == "TELEPORT":
                            dst_idx = k_i
                            dst_u = q[k_i - 1][1] if q[k_i - 1][0] == "CAP" else u
                            break
                    alt = _plan_deadend_return_via_302(
                        mm, s.s.occupied_tiles, cur, dst_u, wm_avoid,
                        max_steps=deadend_max_steps,
                        max_merchants=deadend_merchants,
                        max_detour=deadend_max_detour,
                        include_high_ev_203=deadend_include_203,
                    )
                    if alt:
                        q[: (dst_idx if dst_idx > 0 else 1)] = alt
                        deadend_cnt += 1
                        return True
            if (
                insert_triangle_surplus
                and s.s.day > mm.s1_end
                and not s.team_has_wm(tid)
                and not s.team_has_supply(tid)
            ):
                cur_t = s.s.team(tid).tile_id
                if u in mm.G[cur_t]:
                    c_steps_t = _next_camp_steps(tid)
                    slack_ok = (c_steps_t >= _INF_INT) or (
                        s.s.day <= mm.s2_end and (mm.s2_end - s.s.day + 1) - c_steps_t / 6.0 >= 1.5
                    )
                    if slack_ok:
                        lam_t = mm.marginal_ev_cutoff
                        tri_cands = [
                            w for w in (set(mm.G[cur_t]) & set(mm.G[u]))
                            if w not in s.s.occupied_tiles
                            and w not in wm_avoid
                            and mm.d.tiles[w].type in (303, 203)
                            and mm.ev_ratio[w] > lam_t + 1e-6
                        ]
                        if tri_cands:
                            tri_cands.sort(key=lambda w: (-mm.ev_ratio[w], mm.post_cost[w], w))
                            w_pick = tri_cands[0]
                            if s.execute_occ_portal_capture(tid, w_pick, wait_days_if_needed=False):
                                return True
            if s.execute_occ_portal_capture(tid, u, wait_days_if_needed=False):
                q.pop(0)
                return True
            return False
        return False

    for _ in range(mm.playable_days):
        if all(not q for q in qs.values()):
            break
        for _step in range(80):
            prog = False
            order = sorted(free_teams, key=lambda tid: (_next_camp_steps(tid), -s.team_ap_avail(tid), tid))
            for tid in order:
                if _try_step(tid):
                    prog = True
                    break
            if not prog:
                break
        if all(not q for q in qs.values()):
            break
        s.end_day()

    execute_live_coupled_wm_harvest(s, allow_l5_bridge=allow_l5_bridge, min_bridge_level=min_bridge_level)
    return s

