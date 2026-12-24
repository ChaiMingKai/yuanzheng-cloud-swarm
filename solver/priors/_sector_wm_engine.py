"""Cross-Island Portal-Bounce WM-Sync & Monotone Sector-Snake Engine (Layer 3).

100% map-agnostic and zero-seed:
- Depends ONLY on Layer 1 (`SeasonModel`, `FastSim`) and Layer 3 private helpers.
- Zero hardcoded season numbers, coordinates, tile IDs, tower IDs, or day thresholds.
- Four unified universal mechanisms:
  1. Joint Merchant-Cluster Steiner Protection (`build_joint_merchant_solid_hull`):
     evaluates shared-bridge coastal Merchant archipelagos jointly via bottom-up Steiner
     forest ROI instead of discarding individual Merchants one by one.
  2. Exact Bitmask-DP Scroll-Aware TSP WM Sweep (`exact_scroll_tsp_first_step` &
     `pick_buffed_step_exact_tsp`): solves exact minimum-OTM visit order over up to 7
     exposed High-WM targets while accounting for mid-tour scroll refills (`grants_scroll`)
     and enforcing strict per-tower Voronoi ownership (`team_popped_wt`).
  3. Mechanism 1 (`discover_portal_bounce_wm_sync` & `build_portal_bounce_wm_sync_route`):
     pure graph-theoretic discovery of minimal-tile 2-active-team portal-bounce openings
     that expose remote High-WM Bagua Bosses while a companion sweeps local Bagua tiles
     onto a local WM Watchtower, then harvests all remote Bagua Bosses under WM buff
     with exact 1-scroll longest-leg elimination.
  4. Mechanism 2 (`run_monotone_sector_snake_stage2` & `build_monotone_sector_snake_route`):
     unblocked 0-OTM Camp-TSP chains followed by disjoint balanced Voronoi sector
     partitioning and wall-hugging non-articulation boundary-peeling sweeps with
     proximity-gated Watchtower triggers.
"""
from __future__ import annotations

from collections import deque
import heapq
import itertools
import math
import random
import time

from solver.fast_sim import FastSim, FastTeam
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    PERCENT_BASE,
    RouteCandidate,
    SeasonModel,
    TILE_BARRIER,
    TILE_BATTLE,
    TILE_BOSS,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    TILE_WATCHTOWER,
)
from solver.priors._full_team_hull_engine import (
    _build_pre_bagua_plan,
    _execute_pre_bagua_opening,
    _gene_extra,
    _pick_buffed_step_smart,
    _run_solid_hull_tour,
    daily_food_compound_bonus,
    is_full_team_start,
)
from solver.priors._parametric_engine import (
    _close_day,
    _harvest_endgame,
    _team_can_admit,
    _tile_actionable,
    compute_fractional_food_shadow,
)
from solver.priors._surplus_engine import (
    _reserved_wm_mask,
    _reverse_dijkstra,
    _supply_food_saved,
)
from solver.priors.registry import PriorGene


# ---------------------------------------------------------------------------
# Graph Utilities (100% Pure Graph Theory)
# ---------------------------------------------------------------------------


def _shortest_path_nodes(
    m: SeasonModel,
    starts: set[int],
    target: int,
    weights: list[float],
    *,
    allow_portals: bool = False,
) -> list[int]:
    if target in starts:
        return []
    n = m.num_tiles
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    dist = [1e15] * n
    par = [-1] * n
    pq: list[tuple[float, int]] = [(0.0, s) for s in starts]
    for s in starts:
        dist[s] = 0.0
    heapq.heapify(pq)
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == target:
            break
        if allow_portals and ttypes[u] == TILE_PORTAL and (po := partners[u]) >= 0:
            nd = d + (0.0 if po in starts else 1.0)
            if nd < dist[po]:
                dist[po] = nd
                par[po] = u
                heapq.heappush(pq, (nd, po))
        for nb in adj[u]:
            w = weights[nb]
            if w >= 1e9 and nb != target:
                continue
            sw = 0.5 if nb in starts else (1.0 if nb == target else w)
            nd = d + sw
            if nd < dist[nb]:
                dist[nb] = nd
                par[nb] = u
                heapq.heappush(pq, (nd, nb))
    if dist[target] >= 1e14:
        return []
    path: list[int] = []
    cur = target
    while cur != -1 and cur not in starts:
        path.append(cur)
        cur = par[cur]
    path.reverse()
    return path


def _order_tsp_chain(m: SeasonModel, start_u: int, targets: list[int]) -> list[int]:
    """Nearest-neighbor + 2-opt open-path TSP ordering over `targets` starting from `start_u`."""
    if len(targets) <= 1:
        return list(targets)
    hdist = m.hex_dist
    rem = list(targets)
    order: list[int] = []
    cur = start_u
    while rem:
        nxt = min(rem, key=lambda c: int(hdist[cur, c]))
        order.append(nxt)
        rem.remove(nxt)
        cur = nxt
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            prev_i = start_u if i == 0 else order[i - 1]
            for j in range(i + 1, len(order)):
                after_j = order[j + 1] if j + 1 < len(order) else -1
                old_c = int(hdist[prev_i, order[i]]) + (int(hdist[order[j], after_j]) if after_j >= 0 else 0)
                new_c = int(hdist[prev_i, order[j]]) + (int(hdist[order[i], after_j]) if after_j >= 0 else 0)
                if new_c < old_c:
                    order[i : j + 1] = reversed(order[i : j + 1])
                    improved = True
    return order


def _is_cut_in_rem(m: SeasonModel, u: int, rem_set: set[int]) -> tuple[bool, int]:
    """Fast local+bounded-BFS check for whether removing `u` disconnects `rem_set`."""
    adj = m.adj_indices
    nbs = [nb for nb in adj[u] if nb in rem_set]
    k = len(nbs)
    if k <= 1:
        return False, 0
    nb_set = set(nbs)
    vis_l = {nbs[0]}
    st_l = [nbs[0]]
    while st_l:
        x = st_l.pop()
        for y in adj[x]:
            if y in nb_set and y not in vis_l:
                vis_l.add(y)
                st_l.append(y)
    if len(vis_l) == k:
        return False, 0

    need = set(nbs[1:])
    vis = {nbs[0]}
    q: deque[int] = deque([nbs[0]])
    limit = min(len(rem_set), 180)
    while q and need and len(vis) < limit:
        cu = q.popleft()
        for nb in adj[cu]:
            if nb != u and nb in rem_set and nb not in vis:
                vis.add(nb)
                need.discard(nb)
                q.append(nb)
    if not need:
        return False, 0

    min_sz = len(vis)
    for r0 in list(need):
        v2 = {r0}
        q2: deque[int] = deque([r0])
        while q2 and len(v2) < 40:
            cu = q2.popleft()
            for nb in adj[cu]:
                if nb != u and nb in rem_set and nb not in v2:
                    v2.add(nb)
                    q2.append(nb)
        if len(v2) < min_sz:
            min_sz = len(v2)
    return True, min_sz


def _partition_comp_sectors(
    m: SeasonModel,
    comp_rem: set[int],
    comp_teams: list[FastTeam],
) -> dict[int, set[int]]:
    """Balanced connected multi-source BFS sector partition of `comp_rem` among `comp_teams`."""
    if not comp_teams or not comp_rem:
        return {t.team_id: set() for t in comp_teams}
    if len(comp_teams) == 1:
        return {comp_teams[0].team_id: set(comp_rem)}

    adj = m.adj_indices
    hdist = m.hex_dist
    target_sz = max(1, (len(comp_rem) + len(comp_teams) - 1) // len(comp_teams))
    sectors: dict[int, set[int]] = {t.team_id: set() for t in comp_teams}
    assigned: set[int] = set()
    pq: list[tuple[float, int, int]] = []
    for t in comp_teams:
        seed = min(comp_rem, key=lambda u: int(hdist[t.tile_idx, u]))
        heapq.heappush(pq, (0.0, t.team_id, seed))
    while pq and len(assigned) < len(comp_rem):
        d, tid, u = heapq.heappop(pq)
        if u in assigned:
            continue
        assigned.add(u)
        sectors[tid].add(u)
        load_w = 1.0 + 0.55 * (float(len(sectors[tid])) / float(target_sz))
        for nb in adj[u]:
            if nb in comp_rem and nb not in assigned:
                heapq.heappush(pq, (d + load_w, tid, nb))
    for u in comp_rem - assigned:
        bt = min(comp_teams, key=lambda t: (len(sectors[t.team_id]), int(hdist[t.tile_idx, u])))
        sectors[bt.team_id].add(u)
    return sectors


# ---------------------------------------------------------------------------
# Breakthrough 1: Joint Merchant-Cluster Steiner Solid-Hull Peeling
# ---------------------------------------------------------------------------


def build_joint_merchant_solid_hull(
    sim: FastSim,
    f_shadow: float,
    *,
    budget_slack: float = 0.985,
    peel_ratio: float = 0.94,
    hull_cohesion: float = 18.0,
    smooth_w: float = 0.022,
    tooth_w: float = 0.018,
    rng: random.Random | None = None,
) -> tuple[set[int], set[int]]:
    """Backward Convex Solid-Hull Peeling with Joint Merchant-Cluster Steiner Protection.

    Grows a minimum-food Steiner forest from `good_or_occ` connecting all reachable Merchants
    jointly, then runs bottom-up subtree ROI pruning so shared-bridge Merchant clusters stay
    intact while genuinely isolated sub-marginal Merchants are still peeled cleanly.
    """
    m = sim.model
    n = m.num_tiles
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    occ = sim.occupied_mask
    done = occ | sim.traded_mask | sim.trained_mask
    has_bg = sim.has_bagua
    mv_f = m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food
    ch_arr = m.post_bagua_challenge_food if has_bg else m.base_challenge_food

    rem_days = max(0, m.season_days - sim.day)
    top_lv = max(1, len(m.daily_food_by_level) - 1)
    proj_lv = min(top_lv, max(sim.level, m.level_for_exp(sim.exp + rem_days * 490)))
    rem_camp_f = sum(
        m.camp_food_by_day[min(m.season_days, sim.day + 4)]
        for c_i in m.camp_indices
        if _tile_actionable(sim, c_i)
    )
    open_sup_ch = sum(
        m.watchtower_by_idx[w].charges
        for w in m.watchtower_indices
        if m.watchtower_by_idx[w].buff_kind == BUFF_KIND_SUPPLY and _tile_actionable(sim, w)
    )
    max_ord_sup = max(
        (_supply_food_saved(m, u, has_bagua=has_bg) for u in range(n) if ttypes[u] == TILE_BATTLE),
        default=50,
    )
    rem_food_budget = float(
        sim.food + rem_days * m.daily_food_for_level(proj_lv) + rem_camp_f + open_sup_ch * max_ord_sup
    ) * budget_slack

    dist_occ = [-1] * n
    q_o: deque[int] = deque()
    for u in range(n):
        if (occ >> u) & 1:
            dist_occ[u] = 0
            q_o.append(u)
    while q_o:
        u = q_o.popleft()
        if ttypes[u] == TILE_PORTAL and (po := partners[u]) >= 0 and dist_occ[po] < 0:
            dist_occ[po] = dist_occ[u] + 1
            q_o.append(po)
        for v in adj[u]:
            if ttypes[v] != TILE_BARRIER and dist_occ[v] < 0:
                dist_occ[v] = dist_occ[u] + 1
                q_o.append(v)

    all_reach = {
        u
        for u in range(n)
        if dist_occ[u] > 0 and not ((done >> u) & 1) and ttypes[u] != TILE_BARRIER
    }
    if not all_reach:
        return set(), set()

    keep = set(all_reach)
    alive = occ
    for u in keep:
        alive |= 1 << u

    cost = [0.0] * n
    eff = [10.0] * n
    protected: set[int] = set()
    for u in keep:
        tt = ttypes[u]
        if tt == TILE_PORTAL:
            cost[u] = float(mv_f)
            protected.add(u)
        elif tt in (TILE_CAMP, TILE_BOSS, TILE_TRAINING) or (
            m.bagua_bit[u] and not (sim.bagua_mask & m.bagua_bit[u])
        ):
            ch = 0 if tt == TILE_TRAINING else ch_arr[u]
            cost[u] = float(mv_f + ch)
            protected.add(u)
        elif tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[u]
            ch = ch_arr[u]
            cost[u] = float(mv_f + ch)
            if wt.buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SUPPLY):
                protected.add(u)
            else:
                eff[u] = float(m.resolve_base_exp[u]) / float(max(1, mv_f + ch))
        elif tt == TILE_MERCHANT:
            cost[u] = float(mv_f)
            eff[u] = float(m.resolve_base_exp[u]) / float(max(1, mv_f))
            protected.add(u)
        else:
            ch = ch_arr[u]
            cost[u] = float(mv_f + ch)
            eff[u] = float(m.resolve_base_exp[u]) / float(max(1, mv_f + ch))

    sub_cutoff = f_shadow * min(0.975, max(0.91, peel_ratio))
    good_or_occ = {
        u
        for u in range(n)
        if ((occ >> u) & 1) or (u in keep and ttypes[u] == TILE_BATTLE and eff[u] >= sub_cutoff)
    }
    open_merchs = {u_m for u_m in m.merchant_indices if u_m in keep}
    tree_roots = set(good_or_occ)
    rem_m = open_merchs - tree_roots
    merch_parent: dict[int, int] = {}
    merch_branch_cost: dict[int, float] = {}
    merch_branch_exp: dict[int, float] = {}

    while rem_m:
        dist_m = [1e12] * n
        exp_m = [0.0] * n
        par_m = [-1] * n
        src_m = [-1] * n
        pq_m: list[tuple[float, int]] = []
        for s in tree_roots:
            dist_m[s] = 0.0
            src_m[s] = s
            pq_m.append((0.0, s))
        heapq.heapify(pq_m)
        hit = -1
        while pq_m:
            dc, cu = heapq.heappop(pq_m)
            if dc > dist_m[cu]:
                continue
            if cu in rem_m:
                hit = cu
                break
            for nb in adj[cu]:
                if nb not in keep:
                    continue
                sc = 0.0 if nb in tree_roots else (0.0 if ttypes[nb] == TILE_MERCHANT else cost[nb])
                se = (
                    0.0
                    if nb in tree_roots
                    else (0.0 if ttypes[nb] == TILE_MERCHANT else float(m.resolve_base_exp[nb]))
                )
                nc = dc + sc
                if nc < dist_m[nb]:
                    dist_m[nb] = nc
                    exp_m[nb] = exp_m[cu] + se
                    par_m[nb] = cu
                    src_m[nb] = src_m[cu]
                    heapq.heappush(pq_m, (nc, nb))
        if hit < 0:
            break
        if src_m[hit] != hit:
            merch_parent[hit] = src_m[hit]
        merch_branch_cost[hit] = cost[hit] + dist_m[hit]
        merch_branch_exp[hit] = float(m.resolve_base_exp[hit]) + exp_m[hit]
        cur = hit
        while cur >= 0 and cur not in tree_roots:
            tree_roots.add(cur)
            cur = par_m[cur]
        rem_m.discard(hit)

    ch_m: dict[int, list[int]] = {u_m: [] for u_m in open_merchs}
    for u_m, p_m in merch_parent.items():
        if p_m in ch_m and p_m != u_m:
            ch_m[p_m].append(u_m)
    memo_m: dict[int, tuple[float, float]] = {}

    def _sub_roi(u_m: int, visiting: set[int]) -> tuple[float, float]:
        if u_m in memo_m:
            return memo_m[u_m]
        visiting.add(u_m)
        tot_e = merch_branch_exp.get(u_m, float(m.resolve_base_exp[u_m]))
        tot_c = merch_branch_cost.get(u_m, cost[u_m])
        for c_m in ch_m.get(u_m, ()):
            if c_m in visiting:
                continue
            ce, cc = _sub_roi(c_m, visiting)
            if ce / max(1.0, cc) >= f_shadow * 1.005:
                tot_e += ce
                tot_c += cc
        visiting.discard(u_m)
        memo_m[u_m] = (tot_e, tot_c)
        return tot_e, tot_c

    for u_m in open_merchs:
        te, tc = _sub_roi(u_m, set())
        if u_m not in merch_branch_cost or (te / max(1.0, tc)) < f_shadow * 1.005:
            protected.discard(u_m)
            eff[u_m] = sub_cutoff * 0.98

    pruned_core = set(keep)
    total_food = sum(cost[u] for u in keep if ttypes[u] != TILE_PORTAL)
    deg = [sum(1 for nb in adj[u] if (alive >> nb) & 1) if u in keep else 0 for u in range(n)]
    deg_keep = [sum(1 for nb in adj[u] if nb in keep) if u in keep else 0 for u in range(n)]
    cut_tested_deg = [-1] * n

    def _is_non_cut_fast(u: int) -> bool:
        nbs = [nb for nb in adj[u] if (alive >> nb) & 1]
        k = len(nbs)
        if k <= 1:
            return True
        nb_set = set(nbs)
        vis_l = {nbs[0]}
        st_l = [nbs[0]]
        while st_l:
            x = st_l.pop()
            for y in adj[x]:
                if y in nb_set and y not in vis_l:
                    vis_l.add(y)
                    st_l.append(y)
        if len(vis_l) == k:
            return True
        if cut_tested_deg[u] == k:
            return False
        test_m = alive & ~(1 << u)
        need = set(nbs[1:])
        vis_b = {nbs[0]}
        qb = deque([nbs[0]])
        while qb and need:
            cu = qb.popleft()
            for nb2 in adj[cu]:
                if ((test_m >> nb2) & 1) and nb2 not in vis_b:
                    vis_b.add(nb2)
                    need.discard(nb2)
                    qb.append(nb2)
            if ttypes[cu] == TILE_PORTAL and (po := partners[cu]) >= 0:
                if ((test_m >> po) & 1) and po not in vis_b:
                    vis_b.add(po)
                    need.discard(po)
                    qb.append(po)
        if need:
            cut_tested_deg[u] = k
            return False
        return True

    coh_w = max(0.002, min(0.008, hull_cohesion * 0.00025))
    eff_smooth_w = max(0.0, float(smooth_w))
    eff_tooth_w = max(0.0, float(tooth_w))
    if rng is not None:
        theta_j = rng.uniform(0.0, 2.0 * math.pi)
        cx_j, cy_j = math.cos(theta_j) * 1e-5, math.sin(theta_j) * 1e-5
        tiles_map = m.data.tiles
        i2t = m.idx_to_tile
        jit_arr = [cx_j * tiles_map[i2t[u]].row + cy_j * tiles_map[i2t[u]].col for u in range(n)]
    else:
        jit_arr = [0.0] * n
    max_b_eff = max((eff[u] for u in keep if ttypes[u] == TILE_BATTLE), default=f_shadow)
    top_seeds = [
        u
        for u in keep
        if (u in protected) or (ttypes[u] == TILE_BATTLE and eff[u] >= max_b_eff * 0.955)
    ]
    dist_top = [60] * n
    qt: deque[int] = deque(top_seeds)
    for u_s in top_seeds:
        dist_top[u_s] = 0
    while qt:
        cu = qt.popleft()
        nd_t = dist_top[cu] + 1
        if nd_t >= 60:
            continue
        for nb in adj[cu]:
            if nb in keep and dist_top[nb] > nd_t:
                dist_top[nb] = nd_t
                qt.append(nb)

    def _new_teeth(u: int) -> float:
        t_cnt = 0.0
        for nb in adj[u]:
            if nb in keep:
                dk = deg_keep[nb]
                if dk == 2:
                    t_cnt += 1.0
                elif dk == 3:
                    t_cnt += 0.28
        return t_cnt

    lv1_cutoff = f_shadow * 0.90
    top_keep_cutoff = max_b_eff * 0.94

    def _peel_score(u: int) -> float:
        dk = deg_keep[u]
        # Tier-safe scoring: NEVER let tip_disc/smoothing cause a Lv4/Lv5/Lv6 tile to peel ahead
        # of sub-marginal Lv1/Lv2 tiles, and NEVER break early with Lv1 tiles still unpeeled!
        is_sub_lv1 = eff[u] < lv1_cutoff
        is_sub = eff[u] < sub_cutoff
        tier_base = -2.0 if is_sub_lv1 else (-1.0 if is_sub else 0.0)
        tip_disc = (-0.012 if (dk <= 1 and not is_sub_lv1 and eff[u] < top_keep_cutoff) else 0.0)
        sm_term = 0.0 if is_sub_lv1 else (eff_smooth_w * (float(dk) / 6.0) + eff_tooth_w * _new_teeth(u))
        return (
            tier_base
            + eff[u]
            + coh_w * (float(deg[u]) / 6.0)
            + sm_term
            + tip_disc
            - 0.00020 * float(dist_top[u])
            - 0.00004 * float(dist_occ[u])
            + jit_arr[u]
        )

    ver = [0] * n
    pq: list[tuple[float, int, int]] = []
    for u in keep:
        if u not in protected:
            heapq.heappush(pq, (_peel_score(u), 0, u))

    while pq:
        sc_u, v_snap, u = heapq.heappop(pq)
        if u not in keep or u in protected or ver[u] != v_snap:
            continue
        # Only stop once BOTH budget is met AND we are strictly past sub-marginal tiers (`sc_u >= 0`)!
        if total_food <= rem_food_budget and sc_u >= 0.0 and eff[u] >= sub_cutoff:
            break
        # Never peel top-tier (`Lv5/Lv6`) tiles when lower-tier tiles could cover budget
        if eff[u] >= top_keep_cutoff and total_food <= rem_food_budget * 1.03:
            continue
        if _is_non_cut_fast(u):
            keep.remove(u)
            alive &= ~(1 << u)
            total_food -= cost[u]
            touched: set[int] = set()
            for nb in adj[u]:
                if nb in keep:
                    deg[nb] -= 1
                    deg_keep[nb] -= 1
                    if nb not in protected:
                        touched.add(nb)
                    for nb2 in adj[nb]:
                        if nb2 in keep and nb2 not in protected:
                            touched.add(nb2)
            for tu in touched:
                ver[tu] += 1
                heapq.heappush(pq, (_peel_score(tu), ver[tu], tu))

    # Post-peel boundary smoothing: fill high-connectivity concave notch bridges & trim 1-tile Lv1-3 tips
    if eff_smooth_w > 0.0:
        notch_cands: list[tuple[int, float, int]] = []
        for v in all_reach - keep:
            if ttypes[v] != TILE_BATTLE or eff[v] < sub_cutoff * 0.97:
                continue
            k_nbs = [nb for nb in adj[v] if nb in keep]
            if len(k_nbs) >= 4:
                notch_cands.append((len(k_nbs), eff[v], v))
            elif len(k_nbs) >= 3 and eff[v] >= sub_cutoff:
                low_d_nbs = sum(1 for nb in k_nbs if deg_keep[nb] <= 2)
                if low_d_nbs >= 2:
                    notch_cands.append((2 + low_d_nbs, eff[v], v))
        notch_cands.sort(reverse=True)
        added_notches = 0
        for _, _, v in notch_cands:
            if added_notches >= 14:
                break
            k_nbs = [nb for nb in adj[v] if nb in keep]
            if len(k_nbs) < 3:
                continue
            if len(k_nbs) < 4 and sum(1 for nb in k_nbs if deg_keep[nb] <= 2) < 2:
                continue
            keep.add(v)
            alive |= 1 << v
            total_food += cost[v]
            deg[v] = sum(1 for nb in adj[v] if (alive >> nb) & 1)
            deg_keep[v] = len(k_nbs)
            for nb in adj[v]:
                if nb in keep:
                    deg[nb] += 1
                    deg_keep[nb] += 1
            added_notches += 1

        # Trim unprotected degree-1 sub-top tips (`Lv1/Lv2/Lv3` 1-tile dead ends costing >=8 OTM)
        tip_q: deque[int] = deque(
            sorted(
                (
                    u
                    for u in keep
                    if u not in protected
                    and deg_keep[u] <= 1
                    and ttypes[u] == TILE_BATTLE
                    and eff[u] < top_keep_cutoff
                ),
                key=lambda x: eff[x],
            )
        )
        while tip_q:
            u = tip_q.popleft()
            if u not in keep or u in protected or deg_keep[u] > 1:
                continue
            if total_food - cost[u] < rem_food_budget * 0.965 and eff[u] >= sub_cutoff:
                continue
            if _is_non_cut_fast(u):
                keep.remove(u)
                alive &= ~(1 << u)
                total_food -= cost[u]
                for nb in adj[u]:
                    if nb in keep:
                        deg[nb] -= 1
                        deg_keep[nb] -= 1
                        if (
                            nb not in protected
                            and deg_keep[nb] <= 1
                            and ttypes[nb] == TILE_BATTLE
                            and eff[nb] < top_keep_cutoff
                        ):
                            tip_q.append(nb)

    return keep, pruned_core


# ---------------------------------------------------------------------------
# Breakthrough 2: Exact Bitmask-DP Scroll-Aware TSP WM Sweep
# ---------------------------------------------------------------------------


def exact_scroll_tsp_first_step(
    sim: FastSim,
    team: FastTeam,
    targets: list[int],
    walks: dict[int, tuple[int, str]],
    flies: set[int],
    unocc_f: int,
    c_occ: int,
) -> tuple[int, str] | None:
    """Exact bitmask-DP minimum-OTM visit planner over <= 7 exposed High-WM targets,
    tracking mid-tour scroll refills (`grants_scroll`) so scrolls always eliminate
    the globally longest cross-map legs instead of short hops."""
    m = sim.model
    if not targets:
        return None
    hdist = m.hex_dist
    has_sup = team.has_buff(BUFF_KIND_SUPPLY)
    rem_ch = team.buff_remaining(BUFF_KIND_WAR_MERIT)
    if len(targets) > 7:
        targets = sorted(
            targets,
            key=lambda u: (
                0 if m.grants_scroll[u] else 1,
                walks[u][0] if u in walks else int(hdist[team.tile_idx, u]) * c_occ,
            ),
        )[:7]
    k = len(targets)
    max_take = min(k, max(1, rem_ch))
    grants = [1 if m.grants_scroll[u] else 0 for u in targets]
    ch_food = [
        0 if m.tile_type[u] == TILE_TRAINING else m.challenge_food(u, has_bagua=sim.has_bagua, has_supply=has_sup)
        for u in targets
    ]
    inf_c = 10**9
    # Solve the globally optimal scroll-aware TSP over ALL exposed targets first (ignoring
    # temporary end-of-day low food). If the globally optimal first step merely needs tomorrow's
    # daily food (e.g. a scroll-granting Boss with ch=200 vs a Training tile with ch=0), return
    # `(-1, "wait")` so we wait for `_close_day` instead of burning a scroll on the wrong target!
    w0_otm_plan = [
        (0 if walks[u][1] == "CONTINUOUS_EXPANSION" else max(0, walks[u][0] - unocc_f))
        if (u in walks)
        else inf_c
        for u in targets
    ]
    f0_ok_plan = [(u in flies) for u in targets]
    if sim.day >= m.season_days:
        w0_otm = [
            w0_otm_plan[i] if (w0_otm_plan[i] < inf_c and sim.food >= walks[targets[i]][0] + ch_food[i]) else inf_c
            for i in range(k)
        ]
        f0_ok = [f0_ok_plan[i] and sim.food >= ch_food[i] for i in range(k)]
    else:
        w0_otm = w0_otm_plan
        f0_ok = f0_ok_plan
    pw = [[int(hdist[targets[i], targets[j]]) * c_occ for j in range(k)] for i in range(k)]
    max_scr = m.max_scrolls
    init_scr = sim.scrolls

    dp: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    for i in range(k):
        bit = 1 << i
        if w0_otm[i] < inf_c:
            ns = min(max_scr, init_scr + grants[i])
            st = (bit, i, ns)
            val = (w0_otm[i], i, 0)
            if st not in dp or val[0] < dp[st][0]:
                dp[st] = val
        if init_scr > 0 and f0_ok[i]:
            ns = min(max_scr, init_scr - 1 + grants[i])
            st = (bit, i, ns)
            val = (0, i, 1)
            if st not in dp or val[0] < dp[st][0]:
                dp[st] = val

    cur_layer = dp
    for _step in range(1, max_take):
        nxt_layer: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        for (mask, last, scr), (cost_so_far, fi, ffly) in cur_layer.items():
            for j in range(k):
                if (mask >> j) & 1:
                    continue
                nmask = mask | (1 << j)
                ns_w = min(max_scr, scr + grants[j])
                cw = cost_so_far + pw[last][j]
                st_w = (nmask, j, ns_w)
                if st_w not in nxt_layer or cw < nxt_layer[st_w][0]:
                    nxt_layer[st_w] = (cw, fi, ffly)
                if scr > 0:
                    ns_f = min(max_scr, scr - 1 + grants[j])
                    st_f = (nmask, j, ns_f)
                    if st_f not in nxt_layer or cost_so_far < nxt_layer[st_f][0]:
                        nxt_layer[st_f] = (cost_so_far, fi, ffly)
        if not nxt_layer:
            break
        cur_layer = nxt_layer

    if not cur_layer:
        return None
    best_end = min(
        cur_layer.items(),
        key=lambda kv: (kv[1][0], -kv[0][2], -m.resolve_wm_bonus_exp[targets[kv[1][1]]]),
    )
    _, (_, fi, ffly) = best_end
    tgt_u = targets[fi]
    need_f = ch_food[fi] if ffly else (walks[tgt_u][0] + ch_food[fi])
    if sim.food < need_f:
        return (-1, "wait")
    return tgt_u, ("fly" if ffly else "walk")


def _compute_static_wm_partition(
    sim: FastSim,
    wm_towers: list[int],
    hwm_targets: list[int],
    top_ord: set[int],
) -> dict[int, set[int]]:
    """Map-agnostic static balanced Voronoi/TSP partition of `hwm_targets` across `wm_towers`.

    Prevents dual WM towers from cross-stealing targets and rewards ending each tower's HWM
    sweep adjacent to untouched top-tier (`Lv6`) tiles when leftover ordinary WM charges exist.
    """
    m = sim.model
    out: dict[int, set[int]] = {w: set() for w in wm_towers}
    if not wm_towers or not hwm_targets:
        return out
    hdist = m.hex_dist
    pdist = m.portal_dist

    by_comp_w: dict[int, list[int]] = {}
    for w in wm_towers:
        by_comp_w.setdefault(m.component_id[w], []).append(w)

    for cid, wts in by_comp_w.items():
        tgts = [u for u in hwm_targets if m.component_id[u] == cid]
        if not tgts:
            continue
        if len(wts) == 1:
            out[wts[0]] = set(tgts)
            continue

        near_top_cnt = {
            u: sum(1 for v in top_ord if _tile_actionable(sim, v) and int(hdist[u, v]) <= 5)
            for u in (*tgts, *wts)
        }

        def _tour_cost_for(w: int, sub: list[int], init_scr: int) -> float:
            ch_w = m.watchtower_by_idx[w].charges
            if not sub:
                miss_top = max(0, ch_w - near_top_cnt.get(w, 0))
                return float(miss_top) * 18.0
            leftover = max(0, ch_w - len(sub))
            max_s = m.max_scrolls

            def _eval_perm(perm: tuple[int, ...] | list[int]) -> float:
                # Causal scroll simulation: a scroll granted by `u` is only usable AFTER visiting `u`!
                legs = [int(hdist[w, perm[0]])] + [
                    int(hdist[perm[i], perm[i + 1]]) for i in range(len(perm) - 1)
                ]
                # Exact DP over `(leg_idx, scrolls_held)` -> min walk hexes
                dp_s: dict[int, int] = {init_scr: 0}
                for idx_l, leg_d in enumerate(legs):
                    gr = 1 if m.grants_scroll[perm[idx_l]] else 0
                    ndp: dict[int, int] = {}
                    for sc_h, cost_h in dp_s.items():
                        # Walk this leg
                        ns_w = min(max_s, sc_h + gr)
                        cw = cost_h + leg_d
                        if ns_w not in ndp or cw < ndp[ns_w]:
                            ndp[ns_w] = cw
                        # Fly this leg if holding a scroll
                        if sc_h > 0:
                            ns_f = min(max_s, sc_h - 1 + gr)
                            if ns_f not in ndp or cost_h < ndp[ns_f]:
                                ndp[ns_f] = cost_h
                    dp_s = ndp
                best_otm = min(dp_s.values())
                miss_top = max(0, leftover - near_top_cnt.get(perm[-1], 0))
                vor_coh = 0.35 * float(sum(int(hdist[w, u_p]) for u_p in perm))
                return float(best_otm) + float(miss_top) * 10.0 + vor_coh

            if len(sub) <= 6:
                return min(_eval_perm(perm) for perm in itertools.permutations(sub))
            return _eval_perm(_order_tsp_chain(m, w, sub))

        if len(wts) == 2 and len(tgts) <= 10:
            wa, wb = wts[0], wts[1]
            ca, cb = m.watchtower_by_idx[wa].charges, m.watchtower_by_idx[wb].charges
            best_part: tuple[float, set[int], set[int]] | None = None
            nt = len(tgts)
            min_each = 2 if (nt >= 4 and ca >= 2 and cb >= 2) else (1 if nt >= 2 else 0)
            for mask in range(1 << nt):
                sa = [tgts[i] for i in range(nt) if (mask >> i) & 1]
                sb = [tgts[i] for i in range(nt) if not ((mask >> i) & 1)]
                if len(sa) > ca or len(sb) > cb:
                    continue
                if len(sa) < min_each or len(sb) < min_each:
                    continue
                # Account for starting scroll on the tower that benefits most
                c_a0, c_a1 = _tour_cost_for(wa, sa, 0), _tour_cost_for(wa, sa, min(1, sim.scrolls))
                c_b0, c_b1 = _tour_cost_for(wb, sb, 0), _tour_cost_for(wb, sb, min(1, sim.scrolls))
                tot_c = min(c_a1 + c_b0, c_a0 + c_b1) if sim.scrolls > 0 else (c_a0 + c_b0)
                if best_part is None or tot_c < best_part[0]:
                    best_part = (tot_c, set(sa), set(sb))
            if best_part is not None:
                out[wa] = best_part[1]
                out[wb] = best_part[2]
                continue

        # General >=3 WM towers fallback: balanced Voronoi by portal distance
        for u in sorted(tgts, key=lambda x: min(int(pdist[w, x]) for w in wts)):
            bw = min(wts, key=lambda w: int(pdist[w, u]) + len(out[w]) * 5)
            out[bw].add(u)
    return out


def pick_buffed_step_exact_tsp(
    sim: FastSim,
    team: FastTeam,
    f_shadow: float,
    wm_thresh: int,
    *,
    open_wm_towers: list[int],
    reserved_wm_mask: int,
    allow_fallback: bool,
    team_popped_wt: int = -1,
    allowed_hwm_set: set[int] | None = None,
    forbidden_hwm_mask: int = 0,
    rng: random.Random | None = None,
) -> tuple[int, str] | None:
    """Exact Scroll-Aware TSP WM Sweep with static balanced ownership across open WM towers."""
    m = sim.model
    tid = team.team_id
    if team.has_buff(BUFF_KIND_WAR_MERIT) and wm_thresh > 0:
        unocc_f, c_occ = (
            (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
            if sim.has_bagua
            else (m.move_unoccupied_food, m.move_occupied_food)
        )
        if sim.scrolls > 0:
            walks, fly_l = sim.reachable_moves_combined(tid)
            flies = set(fly_l)
        else:
            walks, flies = sim.reachable_walk_moves(tid), set()
        all_dests = set(walks) | flies
        has_sup = team.has_buff(BUFF_KIND_SUPPLY)
        pdist = m.portal_dist
        cur_comp = m.component_id[team.tile_idx]
        anchor_w = team_popped_wt if team_popped_wt >= 0 else team.tile_idx

        exposed_hwm: list[int] = []
        for d in all_dests:
            if not (_tile_actionable(sim, d) and m.resolve_wm_bonus_exp[d] >= wm_thresh and _team_can_admit(m, team, d)):
                continue
            if has_sup and m.tile_type[d] == TILE_TRAINING:
                continue
            if m.component_id[d] != cur_comp:
                continue
            if (forbidden_hwm_mask >> d) & 1:
                continue
            if allowed_hwm_set is not None and open_wm_towers:
                if d not in allowed_hwm_set:
                    continue
            elif open_wm_towers:
                d_anchor = int(pdist[anchor_w, d])
                d_other_w = min(int(pdist[w, d]) for w in open_wm_towers)
                # Strict Voronoi-half ownership: NEVER steal a High-WM target belonging to an open WM tower!
                if d_anchor > 9 and d_other_w + 3 < d_anchor:
                    continue
            exposed_hwm.append(d)
        if exposed_hwm:
            res = exact_scroll_tsp_first_step(sim, team, exposed_hwm, walks, flies, unocc_f, c_occ)
            if res is not None:
                if res[1] == "wait":
                    return None
                return res
    return _pick_buffed_step_smart(
        sim,
        team,
        f_shadow,
        wm_thresh,
        open_wm_towers=open_wm_towers,
        reserved_wm_mask=reserved_wm_mask,
        allow_fallback=allow_fallback,
        team_popped_wt=team_popped_wt,
        forbidden_hwm_mask=forbidden_hwm_mask,
        rng=rng,
    )


# ---------------------------------------------------------------------------
# Breakthrough 3 (Mechanism 1): Portal-Bounce Cross-Island WM-Sync
# ---------------------------------------------------------------------------


def discover_portal_bounce_wm_sync(
    m: SeasonModel,
    wm_thresh: int = 115,
    *,
    prefer_min_sync_otm: bool = False,
) -> dict | None:
    """Pure graph-theoretic discovery of Minimal-Tile 2-Active-Team Portal-Bounce WM-Sync."""
    if not m.portal_pairs or m.max_teams < 3:
        return None
    start_c = m.component_id[m.start_idx]
    hdist = m.hex_dist
    req_bg: list[int] = []
    for b_bit in m.bagua_badge_bits_by_id.values():
        cs = [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit]
        if cs:
            req_bg.append(min(cs, key=lambda u: int(m.portal_dist[m.start_idx, u])))
    remote_bg = [u for u in req_bg if m.component_id[u] != start_c]
    local_bg = [u for u in req_bg if m.component_id[u] == start_c]
    remote_bg_hwm = [u for u in remote_bg if m.resolve_wm_bonus_exp[u] >= wm_thresh]
    remote_bg_non_hwm = [u for u in remote_bg if u not in remote_bg_hwm]
    if not remote_bg_hwm:
        return None
    rem_c = m.component_id[remote_bg_hwm[0]]
    local_wm_wts = [
        w
        for w in m.watchtower_indices
        if m.watchtower_by_idx[w].buff_kind == BUFF_KIND_WAR_MERIT
        and m.component_id[w] == start_c
        and m.watchtower_by_idx[w].charges >= len(remote_bg_hwm)
    ]
    if not local_wm_wts:
        return None

    s_to_r: list[tuple[int, int]] = []
    r_to_s: list[tuple[int, int]] = []
    for a, b in m.portal_pairs:
        if m.component_id[a] == start_c and m.component_id[b] == rem_c:
            s_to_r.append((a, b))
            r_to_s.append((b, a))
        elif m.component_id[b] == start_c and m.component_id[a] == rem_c:
            s_to_r.append((b, a))
            r_to_s.append((a, b))
    if not s_to_r:
        return None

    def _best_chain_end(start_u: int, nodes: list[int], end_u: int) -> tuple[int, list[int]]:
        if not nodes:
            return int(hdist[start_u, end_u]), []
        if len(nodes) <= 6:
            best = None
            for perm in itertools.permutations(nodes):
                d = (
                    int(hdist[start_u, perm[0]])
                    + sum(int(hdist[perm[i], perm[i + 1]]) for i in range(len(perm) - 1))
                    + int(hdist[perm[-1], end_u])
                )
                if best is None or d < best[0]:
                    best = (d, list(perm))
            assert best is not None
            return best
        ord_n = _order_tsp_chain(m, start_u, nodes)
        d = (
            int(hdist[start_u, ord_n[0]])
            + sum(int(hdist[ord_n[i], ord_n[i + 1]]) for i in range(len(ord_n) - 1))
            + int(hdist[ord_n[-1], end_u])
        )
        return d, ord_n

    def _best_boss_sync_otm(p_rem: int) -> tuple[int, list[int]]:
        perms = list(itertools.permutations(remote_bg_hwm)) if len(remote_bg_hwm) <= 6 else [tuple(remote_bg_hwm)]
        best = None
        for perm in perms:
            legs = [int(hdist[p_rem, perm[0]])] + [
                int(hdist[perm[i], perm[i + 1]]) for i in range(len(perm) - 1)
            ]
            tot = sum(legs) - max(legs)
            if best is None or tot < best[0]:
                best = (tot, list(perm))
        assert best is not None
        return best

    best_all = None
    for entry_in, entry_out in s_to_r:
        d_trunk = int(hdist[m.start_idx, entry_in])
        for bounce_in, bounce_out in r_to_s:
            is_bounce = bounce_in != entry_out
            d_bounce = int(hdist[entry_out, bounce_in]) if is_bounce else 0
            for w_sync in local_wm_wts:
                ch_pen = float(m.watchtower_by_idx[w_sync].charges) * 2.0
                t1_start = bounce_out if is_bounce else m.start_idx
                # Search over ALL portals `(sync_p_ent, sync_p_ext)` reachable on T1's connected road:
                # when `is_bounce` is True, `entry_in` sits on T0's disconnected start corridor,
                # so `sync_p_ent` must be `bounce_out` or a portal T1 visits along its own path!
                for sync_p_ent, sync_p_ext in s_to_r:
                    if is_bounce and sync_p_ent == entry_in:
                        continue
                    extra_t1 = [sync_p_ent] if sync_p_ent not in (bounce_out, entry_in) else []
                    d_t1_loc, loc_ord_raw = _best_chain_end(t1_start, [*local_bg, *extra_t1], w_sync)
                    t2_targets = list(remote_bg)
                    if sync_p_ext not in (bounce_in, entry_out):
                        t2_targets.append(sync_p_ext)
                    t2_ord = _order_tsp_chain(m, entry_out, t2_targets)
                    d_t2 = int(hdist[entry_out, t2_ord[0]]) + sum(
                        int(hdist[t2_ord[i], t2_ord[i + 1]]) for i in range(len(t2_ord) - 1)
                    )
                    ov = min(d_bounce, int(hdist[entry_out, t2_ord[0]])) * 0.4 if is_bounce else 0.0
                    d_t1_tot = d_bounce + d_t1_loc
                    skel_tiles = d_trunk + d_t1_tot + d_t2 - ov
                    makespan = max(d_t1_tot, d_t2)
                    d_boss_otm, boss_ord = _best_boss_sync_otm(sync_p_ext)
                    sync_otm_steps = int(hdist[w_sync, sync_p_ent]) + d_boss_otm
                    sync_w = 3.2 if prefer_min_sync_otm else 1.35
                    score = skel_tiles * 1.15 + makespan * 1.55 + sync_otm_steps * sync_w + ch_pen
                    if best_all is None or score < best_all[0]:
                        best_all = (
                            score,
                            {
                                "start_c": start_c,
                                "rem_c": rem_c,
                                "entry_in": entry_in,
                                "entry_out": entry_out,
                                "is_bounce": is_bounce,
                                "bounce_in": bounce_in,
                                "bounce_out": bounce_out,
                                "w_sync": w_sync,
                                "sync_p_ent": sync_p_ent,
                                "sync_p_ext": sync_p_ext,
                                "local_bg_order": [u for u in loc_ord_raw if u != sync_p_ent],
                                "local_visit_order": loc_ord_raw,
                                "remote_order": t2_ord,
                                "boss_order": boss_ord,
                                "remote_bg_hwm": list(remote_bg_hwm),
                                "remote_bg_non_hwm": list(remote_bg_non_hwm),
                            },
                        )
    return best_all[1] if best_all is not None else None


def _run_portal_bounce_wm_sync_stage1(
    sim: FastSim,
    topo: dict,
    f_shadow: float,
    wm_thresh: int,
    *,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    m = sim.model
    n = m.num_tiles
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    hdist = m.hex_dist
    pdist = m.portal_dist

    start_c = topo["start_c"]
    rem_c = topo["rem_c"]
    entry_in = topo["entry_in"]
    is_bounce = topo["is_bounce"]
    bounce_in = topo["bounce_in"]
    bounce_out = topo["bounce_out"]
    w_sync = topo["w_sync"]
    sync_p_ent = topo["sync_p_ent"]
    sync_p_ext = topo["sync_p_ext"]
    local_bg_order = list(topo["local_bg_order"])
    remote_order = list(topo["remote_order"])
    boss_order = list(topo["boss_order"])
    remote_bg_hwm = set(topo["remote_bg_hwm"])

    res_wm_non_bg = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False)
    wt_other_hold = sum(
        1 << w
        for w in m.watchtower_indices
        if w != w_sync and m.watchtower_by_idx[w].buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SUPPLY)
    )
    bg_hwm_mask = sum(1 << u for u in remote_bg_hwm)

    def _base_w(avoid_mask: int, forbid_portals: bool = True) -> list[float]:
        mv_f = float(m.bagua_move_unoccupied_food if sim.has_bagua else m.move_unoccupied_food)
        ch_arr = m.post_bagua_challenge_food if sim.has_bagua else m.base_challenge_food
        w = [1e10] * n
        for u in range(n):
            tt = ttypes[u]
            if tt == TILE_BARRIER or (forbid_portals and tt == TILE_PORTAL):
                continue
            if (avoid_mask >> u) & 1:
                w[u] = 9500.0
                continue
            if tt == TILE_PORTAL:
                w[u] = mv_f * 0.6
            elif tt == TILE_CAMP:
                w[u] = 1.0
            elif tt == TILE_MERCHANT:
                w[u] = 25.0
            elif tt == TILE_WATCHTOWER and m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SWIFT:
                w[u] = mv_f * 0.3
            else:
                ch = float(ch_arr[u])
                w[u] = 100.0 + max(0.0, ch - 100.0) * 0.14 - float(m.resolve_base_exp[u]) * 0.05
        return w

    swift_wt = -1
    sw_cands = [
        w
        for w in m.watchtower_indices
        if m.watchtower_by_idx[w].buff_kind == BUFF_KIND_SWIFT
        and m.component_id[w] == start_c
        and int(hdist[m.start_idx, w]) <= 10
    ]
    if sw_cands:
        swift_wt = min(
            sw_cands,
            key=lambda w: int(hdist[m.start_idx, w]) + int(hdist[w, entry_in]) - int(hdist[m.start_idx, entry_in]),
        )
        if int(hdist[m.start_idx, swift_wt]) + int(hdist[swift_wt, entry_in]) > int(hdist[m.start_idx, entry_in]) + 7:
            swift_wt = -1

    w_d1 = _base_w(res_wm_non_bg | wt_other_hold | bg_hwm_mask | (1 << w_sync), forbid_portals=True)
    corridor: list[int] = []
    cur_s = {m.start_idx}
    if swift_wt >= 0:
        p1 = _shortest_path_nodes(m, cur_s, swift_wt, w_d1, allow_portals=False)
        corridor.extend(p1)
        cur_s.update(p1)
    corridor.extend(_shortest_path_nodes(m, cur_s, entry_in, w_d1, allow_portals=False))

    unlock_lvs = sorted(ulv for tid_u, ulv in m.team_unlock_levels if tid_u > 0)
    if m.purchase_exp > 0 and sim.day == 1:
        c_idx = 0
        while c_idx < len(corridor) and (sim.teams[0].ap > 0 or sim.teams[0].has_buff(BUFF_KIND_SWIFT)):
            nxt = corridor[c_idx]
            if not _tile_actionable(sim, nxt):
                c_idx += 1
                continue
            if nxt in adj[sim.teams[0].tile_idx] and ttypes[nxt] != TILE_PORTAL:
                ch_n = 0 if ttypes[nxt] in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nxt, has_bagua=False, has_supply=False)
                if sim.food >= m.move_unoccupied_food + ch_n and sim.step_walk(0, nxt, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(0):
                    c_idx += 1
                    continue
            break
        if len(unlock_lvs) >= 2:
            need_t1 = max(0, m.exp_for_level(unlock_lvs[0]) - sim.exp)
            buy1 = min(((need_t1 + PERCENT_BASE - 1) // PERCENT_BASE) * PERCENT_BASE, m.purchase_exp - sim.purchased_exp)
            if buy1 > 0:
                sim.buy_level(0, buy1)
            if len(sim.teams) > 1 and sim.teams[1].unlocked:
                while c_idx < len(corridor) and sim.teams[1].ap > 0:
                    nxt = corridor[c_idx]
                    if not _tile_actionable(sim, nxt):
                        c_idx += 1
                        continue
                    if nxt in adj[sim.teams[1].tile_idx] and ttypes[nxt] != TILE_PORTAL:
                        ch_n = 0 if ttypes[nxt] in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nxt, has_bagua=False, has_supply=False)
                        if sim.food >= m.move_unoccupied_food + ch_n and sim.step_walk(1, nxt, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(1):
                            c_idx += 1
                            continue
                    break
                rem_buy = m.purchase_exp - sim.purchased_exp
                if rem_buy > 0:
                    sim.buy_level(1, rem_buy)
                if len(sim.teams) > 2 and sim.teams[2].unlocked:
                    while c_idx < len(corridor) and sim.teams[2].ap > 0:
                        nxt = corridor[c_idx]
                        if not _tile_actionable(sim, nxt):
                            c_idx += 1
                            continue
                        if nxt in adj[sim.teams[2].tile_idx] and ttypes[nxt] != TILE_PORTAL:
                            ch_n = 0 if ttypes[nxt] in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nxt, has_bagua=False, has_supply=False)
                            if sim.food >= m.move_unoccupied_food + ch_n and sim.step_walk(2, nxt, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(2):
                                c_idx += 1
                                continue
                        break
        else:
            rem_buy = m.purchase_exp - sim.purchased_exp
            if rem_buy > 0:
                sim.buy_level(0, rem_buy)

    queues: dict[int, deque[tuple[int, str]]] = {t.team_id: deque() for t in sim.teams}
    if is_bounce:
        queues[1].append((entry_in, "portal"))
        queues[1].append((bounce_in, "portal"))
        near_bc = [
            c for c in m.camp_indices if m.component_id[c] == start_c and int(hdist[bounce_out, c]) <= 4
        ]
        for nc in sorted(near_bc, key=lambda c: int(hdist[bounce_out, c]))[:1]:
            queues[1].append((nc, "occupy"))
    local_visit = list(topo.get("local_visit_order", local_bg_order))
    for u in local_visit:
        queues[1].append((u, "expose" if u == sync_p_ent else "occupy"))
    queues[1].append((w_sync, "w_sync"))

    queues[2].append((entry_in, "portal"))
    for u in remote_order:
        queues[2].append((u, "expose" if (u in remote_bg_hwm or u == sync_p_ext) else "occupy"))

    stage1_end = int(m.camp_stages[0].day_end) if m.camp_stages else 14
    max_s1_day = min(max(stage1_end + 8, 22), max(1, m.season_days - 6))
    sync_triggered = False
    sync_failed = False

    def _all_remote_bosses_exposed() -> bool:
        for ub in remote_bg_hwm:
            if _tile_actionable(sim, ub) and not any((sim.occupied_mask >> nb) & 1 for nb in adj[ub]):
                return False
        return True

    def _sync_portal_connected_to_bosses() -> bool:
        occ = sim.occupied_mask
        # Verify `sync_p_ent` is physically hex-connected via `occ` to `w_sync` (not a disconnected island!)
        starts_e = [sync_p_ent] if ((occ >> sync_p_ent) & 1) else [nb for nb in adj[sync_p_ent] if (occ >> nb) & 1]
        if not starts_e:
            return False
        vis_e = 0
        q_e = deque(starts_e)
        for s in starts_e:
            vis_e |= 1 << s
        while q_e:
            cu = q_e.popleft()
            for nb in adj[cu]:
                if ((occ >> nb) & 1) and not ((vis_e >> nb) & 1):
                    vis_e |= 1 << nb
                    q_e.append(nb)
        if not (((vis_e >> w_sync) & 1) or any((vis_e >> nb) & 1 for nb in adj[w_sync])):
            return False
        starts_c = [sync_p_ext] if ((occ >> sync_p_ext) & 1) else [nb for nb in adj[sync_p_ext] if (occ >> nb) & 1]
        if not starts_c:
            return False
        vis = 0
        q_c = deque(starts_c)
        for s in starts_c:
            vis |= 1 << s
        while q_c:
            cu = q_c.popleft()
            for nb in adj[cu]:
                if ((occ >> nb) & 1) and not ((vis >> nb) & 1):
                    vis |= 1 << nb
                    q_c.append(nb)
        for ub in remote_bg_hwm:
            if _tile_actionable(sim, ub) and not any((vis >> nb) & 1 for nb in adj[ub]):
                return False
        return True

    while not sim.season_over and not sim.has_bagua and sim.day <= max_s1_day:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if sim.day > stage1_end + 4 and not sync_triggered:
            sync_failed = True
        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 220 and not sim.has_bagua:
            guard += 1
            progressed = False
            if (
                (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0)
                and sim.conquest_points < m.merchant_price
                and sim.occupied_count >= m.patrol_unlock_min_occupied
            ):
                sim.patrol()
            unocc_f, c_occ = (
                (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
                if sim.has_bagua
                else (m.move_unoccupied_food, m.move_occupied_food)
            )

            acted_wm = False
            for t in sim.teams:
                if not t.unlocked or not t.has_buff(BUFF_KIND_WAR_MERIT):
                    continue
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    acted_wm = True
                    break
                cur_c = m.component_id[t.tile_idx]
                open_bosses = [ub for ub in boss_order if _tile_actionable(sim, ub)]
                if not open_bosses:
                    continue
                if cur_c == start_c:
                    if t.tile_idx == sync_p_ent and t.ap >= m.portal_action_cost:
                        grp = m.portal_group_idx[sync_p_ent]
                        if (tid, grp) not in portals_today and sim.step_portal(tid):
                            portals_today.add((tid, grp))
                            progressed = True
                            acted_wm = True
                            break
                    walks_w = sim.reachable_walk_moves(tid)
                    if sync_p_ent in walks_w and t.ap >= m.portal_action_cost:
                        wc_p, wf_p = walks_w[sync_p_ent]
                        if sim.food >= wc_p:
                            grp = m.portal_group_idx[sync_p_ent]
                            if (tid, grp) not in portals_today and sim.step_walk(tid, sync_p_ent, family=wf_p) and sim.step_portal(tid):
                                portals_today.add((tid, grp))
                                progressed = True
                                acted_wm = True
                                break
                    continue

                walks_b, fly_l = (
                    sim.reachable_moves_combined(tid) if sim.scrolls > 0 else (sim.reachable_walk_moves(tid), [])
                )
                flies_b = set(fly_l)
                rem_b = [ub for ub in open_bosses if (ub in walks_b or ub in flies_b)]
                if not rem_b:
                    continue
                best_ch = None
                perms_r = list(itertools.permutations(rem_b)) if len(rem_b) <= 5 else [tuple(rem_b)]
                for perm in perms_r:
                    b0 = perm[0]
                    if b0 in walks_b:
                        wc0, wf0 = walks_b[b0]
                        ch0 = m.challenge_food(b0, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food >= wc0 + ch0:
                            otm0 = 0 if wf0 == "CONTINUOUS_EXPANSION" else max(0, wc0 - unocc_f)
                            later = [int(hdist[perm[i], perm[i + 1]]) * c_occ for i in range(len(perm) - 1)]
                            sv = max(later, default=0) if sim.scrolls > 0 else 0
                            cand = (otm0 + sum(later) - sv, 0, b0)
                            if best_ch is None or cand < best_ch:
                                best_ch = cand
                    if sim.scrolls > 0 and b0 in flies_b:
                        ch0 = m.challenge_food(b0, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food >= ch0:
                            later = [int(hdist[perm[i], perm[i + 1]]) * c_occ for i in range(len(perm) - 1)]
                            sv = max(later, default=0) if sim.scrolls > 1 else 0
                            cand = (sum(later) - sv, 1, b0)
                            if best_ch is None or cand < best_ch:
                                best_ch = cand
                if best_ch is not None:
                    _, use_sc, tgt_b = best_ch
                    if use_sc:
                        if sim.step_scroll(tid, tgt_b) and sim.resolve_current_tile(tid):
                            progressed = True
                            acted_wm = True
                            break
                    else:
                        if sim.step_walk(tid, tgt_b) and sim.resolve_current_tile(tid):
                            progressed = True
                            acted_wm = True
                            break
            if acted_wm:
                continue

            bosses_ready = _all_remote_bosses_exposed() and _sync_portal_connected_to_bosses()
            avoid_now = res_wm_non_bg | wt_other_hold | (0 if sync_failed else bg_hwm_mask)
            if not bosses_ready and not sync_failed:
                avoid_now |= 1 << w_sync

            if not queues[0] and sim.day >= 3 and sim.food >= 1200:
                loc_cs = [
                    c
                    for c in m.camp_indices
                    if m.component_id[c] == start_c
                    and _tile_actionable(sim, c)
                    and int(hdist[sim.teams[0].tile_idx, c]) <= (18 if sim.day <= stage1_end else 12)
                    and int(hdist[w_sync, c]) >= 8
                ]
                if loc_cs:
                    queues[0].append((min(loc_cs, key=lambda c: int(hdist[sim.teams[0].tile_idx, c])), "occupy"))

            t_order = sorted(
                (t for t in sim.teams if t.unlocked and not t.has_buff(BUFF_KIND_WAR_MERIT)),
                key=lambda t: (0 if t.team_id in (1, 2) else 1, -t.ap, t.team_id),
            )
            for t in t_order:
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    break
                if sim.food < unocc_f:
                    continue

                qt = queues[tid]
                while qt:
                    g_u, g_mode = qt[0]
                    if g_mode == "occupy" and not _tile_actionable(sim, g_u):
                        qt.popleft()
                    elif g_mode == "expose" and (
                        (
                            ((sim.occupied_mask >> g_u) & 1)
                            or any((sim.occupied_mask >> nb) & 1 for nb in adj[g_u])
                        )
                        if ttypes[g_u] == TILE_PORTAL
                        else (
                            not _tile_actionable(sim, g_u)
                            or any((sim.occupied_mask >> nb) & 1 for nb in adj[g_u])
                        )
                    ):
                        qt.popleft()
                    elif g_mode == "portal":
                        po_g = partners[g_u]
                        if po_g >= 0 and m.component_id[t.tile_idx] == m.component_id[po_g]:
                            qt.popleft()
                        else:
                            break
                    elif g_mode == "w_sync" and (not _tile_actionable(sim, g_u) or sync_failed):
                        qt.popleft()
                    else:
                        break

                if not qt:
                    if sync_failed:
                        open_bg = [
                            u
                            for u in (*remote_bg_hwm, *remote_order, *local_bg_order)
                            if ttypes[u] != TILE_PORTAL and _tile_actionable(sim, u)
                        ]
                        if open_bg:
                            qt.append((min(open_bg, key=lambda u: int(pdist[t.tile_idx, u])), "occupy"))
                    elif tid == 2 and m.component_id[t.tile_idx] == rem_c:
                        if not _sync_portal_connected_to_bosses():
                            qt.append((sync_p_ext, "expose"))
                        elif sim.day >= stage1_end - 1 and sim.food >= 1000:
                            rem_cs = [
                                c
                                for c in m.camp_indices
                                if m.component_id[c] == rem_c
                                and _tile_actionable(sim, c)
                                and int(hdist[t.tile_idx, c]) <= 15
                            ]
                            if rem_cs:
                                qt.append((min(rem_cs, key=lambda c: int(hdist[t.tile_idx, c])), "occupy"))
                    elif tid == 1 and m.component_id[t.tile_idx] == start_c:
                        if not (((sim.occupied_mask >> sync_p_ent) & 1) or any((sim.occupied_mask >> nb) & 1 for nb in adj[sync_p_ent])):
                            qt.append((sync_p_ent, "expose"))
                if not qt:
                    continue

                goal, g_mode = qt[0]
                if g_mode == "portal" and t.tile_idx == goal and t.ap >= m.portal_action_cost:
                    grp = m.portal_group_idx[goal]
                    if (tid, grp) not in portals_today and sim.step_portal(tid):
                        portals_today.add((tid, grp))
                        qt.popleft()
                        progressed = True
                        break

                if g_mode == "w_sync":
                    walks_ws = sim.reachable_walk_moves(tid)
                    if bosses_ready and w_sync in walks_ws:
                        wc_w, wf_w = walks_ws[w_sync]
                        ch_w = m.challenge_food(w_sync, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food >= wc_w + ch_w + 400 and t.ap >= 2:
                            if sim.step_walk(tid, w_sync, family=wf_w) and sim.resolve_current_tile(tid):
                                sync_triggered = True
                                qt.popleft()
                                progressed = True
                                break
                    if w_sync in adj[t.tile_idx] and not bosses_ready:
                        continue

                eff_goal = goal
                if m.component_id[t.tile_idx] != m.component_id[goal]:
                    best_p = None
                    for a, b in m.portal_pairs:
                        for pe, px in ((a, b), (b, a)):
                            if m.component_id[pe] == m.component_id[t.tile_idx] and m.component_id[px] == m.component_id[goal]:
                                d_p = int(hdist[t.tile_idx, pe]) + int(hdist[px, goal])
                                if best_p is None or d_p < best_p[0]:
                                    best_p = (d_p, pe)
                    if best_p is not None:
                        eff_goal = best_p[1]

                w_now = _base_w(avoid_now, forbid_portals=True)
                for u_i in range(n):
                    if (sim.occupied_mask >> u_i) & 1:
                        w_now[u_i] = 36.0
                if g_mode in ("expose", "w_sync"):
                    w_now[eff_goal] = 1.0
                rd = _reverse_dijkstra(m, eff_goal, w_now, allow_portals=False)
                walks = sim.reachable_walk_moves(tid)
                d_cur = rd[t.tile_idx]
                h_cur = int(hdist[t.tile_idx, eff_goal])

                best_step: tuple[float, int, str] | None = None
                for p_otm in (6, 20):
                    if best_step is not None:
                        break
                    for dest, (wc, wf) in walks.items():
                        tt = ttypes[dest]
                        if tt == TILE_BARRIER:
                            continue
                        otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                        if dest == eff_goal and tt == TILE_PORTAL and g_mode == "portal":
                            if t.ap >= m.portal_action_cost and sim.food >= wc and otm_c <= max(16, p_otm) * c_occ:
                                sc = 2600.0 - float(otm_c) * 4.0
                                if best_step is None or sc > best_step[0]:
                                    best_step = (sc, dest, "portal_walk")
                            continue
                        if tt == TILE_PORTAL:
                            continue
                        if not _tile_actionable(sim, dest) or not _team_can_admit(m, t, dest) or ((avoid_now >> dest) & 1):
                            continue
                        if g_mode in ("expose", "w_sync") and dest == eff_goal:
                            continue
                        if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                            continue
                        if (
                            tt == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[dest] is not None
                            and t.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food < wc + ch:
                            continue
                        if otm_c > p_otm * c_occ and dest != eff_goal:
                            continue
                        h_prog = h_cur - int(hdist[dest, eff_goal])
                        s_prog = (d_cur - rd[dest]) if (d_cur < 1e10 and rd[dest] < 1e10) else 0.0
                        if dest == eff_goal:
                            sc = 2300.0 - float(otm_c) * 4.0
                        elif g_mode in ("expose", "w_sync") and dest in adj[eff_goal]:
                            sc = 2200.0 - float(otm_c) * 5.0
                        elif tt == TILE_CAMP and otm_c <= 2 * c_occ and h_prog >= -1:
                            sc = 1350.0 - float(otm_c) * 5.0
                        elif tt == TILE_MERCHANT and otm_c == 0 and h_prog > 0:
                            sc = 850.0 + float(h_prog) * 20.0
                        elif h_prog > 0 or s_prog > 8.0:
                            exp_v = float(m.resolve_base_exp[dest])
                            net_v = exp_v - float(wc + ch) * f_shadow
                            zb = 240.0 if otm_c == 0 else -float(otm_c) * 6.5
                            sc = 200.0 + zb + float(h_prog) * 35.0 + min(200.0, max(-50.0, s_prog)) * 0.8 + net_v
                        else:
                            continue
                        if rng is not None:
                            sc += rng.uniform(-0.1, 0.1)
                        if best_step is None or sc > best_step[0]:
                            best_step = (sc, dest, "walk")

                if best_step is not None:
                    _, cd, mk = best_step
                    if mk == "portal_walk":
                        grp = m.portal_group_idx[cd]
                        if (tid, grp) not in portals_today and sim.step_walk(tid, cd) and sim.step_portal(tid):
                            portals_today.add((tid, grp))
                            if qt and qt[0] == (cd, "portal"):
                                qt.popleft()
                            progressed = True
                            break
                    elif sim.step_walk(tid, cd) and sim.resolve_current_tile(tid):
                        progressed = True
                        break
        if not sim.has_bagua:
            _close_day(sim)


def _drain_wm_and_rebalance_remote(sim: FastSim, topo: dict, wm_thresh: int) -> None:
    """Drain remaining WM charges on the sync team while companions grab immediate Camps & rebalance."""
    m = sim.model
    start_c = topo["start_c"]
    rem_c = topo["rem_c"]
    hdist = m.hex_dist
    ttypes = m.tile_type
    wt_hold = sum(
        1 << w
        for w in m.watchtower_indices
        if m.watchtower_by_idx[w].buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SUPPLY)
    )
    avoid_tr = wt_hold | _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False)
    rem_camps_q = deque(
        _order_tsp_chain(
            m,
            sim.teams[2].tile_idx,
            [c for c in m.camp_indices if m.component_id[c] == rem_c and _tile_actionable(sim, c)],
        )
    )
    loc_camps_q = deque(
        _order_tsp_chain(
            m,
            sim.teams[0].tile_idx,
            [c for c in m.camp_indices if m.component_id[c] == start_c and _tile_actionable(sim, c)],
        )
    )
    last_rc = rem_camps_q[-1] if rem_camps_q else sim.teams[2].tile_idx
    open_sc = [c for c in m.camp_indices if m.component_id[c] == start_c and _tile_actionable(sim, c)]
    best_rp = None
    for a, b in m.portal_pairs:
        for pe, px in ((a, b), (b, a)):
            if m.component_id[pe] == rem_c and m.component_id[px] == start_c:
                d_rp = int(hdist[last_rc, pe]) + min((int(hdist[px, c]) for c in open_sc), default=0) * 0.4
                if best_rp is None or d_rp < best_rp[0]:
                    best_rp = (d_rp, pe)
    ret_p_ent = best_rp[1] if best_rp is not None else -1

    for _ in range(10):
        if sim.season_over:
            break
        if (
            not any(t.unlocked and t.has_buff(BUFF_KIND_WAR_MERIT) for t in sim.teams)
            and m.component_id[sim.teams[2].tile_idx] == start_c
        ):
            break
        prog_d = True
        gd = 0
        p_today: set[tuple[int, int]] = set()
        while prog_d and gd < 140:
            gd += 1
            prog_d = False
            if (
                (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0)
                and sim.conquest_points < m.merchant_price
                and sim.occupied_count >= m.patrol_unlock_min_occupied
            ):
                sim.patrol()
            unocc_f, c_occ = (
                (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
                if sim.has_bagua
                else (m.move_unoccupied_food, m.move_occupied_food)
            )

            for bt in sim.teams:
                if not bt.unlocked or not bt.has_buff(BUFF_KIND_WAR_MERIT) or bt.ap <= 0:
                    continue
                if sim.can_resolve_current_tile(bt.team_id) and sim.resolve_current_tile(bt.team_id):
                    prog_d = True
                    break
                walks_bt = sim.reachable_walk_moves(bt.team_id)
                best_l6 = None
                for max_o in (3, 14):
                    if best_l6 is not None:
                        break
                    for d, (wc, wf) in walks_bt.items():
                        tt = ttypes[d]
                        if tt in (TILE_BARRIER, TILE_PORTAL, TILE_WATCHTOWER) or not _tile_actionable(sim, d) or not _team_can_admit(m, bt, d):
                            continue
                        if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                            continue
                        if (
                            tt == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[d] is not None
                            and bt.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(d, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food < wc + ch:
                            continue
                        otm = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                        if otm > max_o * c_occ:
                            continue
                        sc = float(m.resolve_wm_bonus_exp[d]) * 25.0 + float(m.resolve_base_exp[d]) - float(otm) * 4.5
                        if best_l6 is None or sc > best_l6[0]:
                            best_l6 = (sc, d, wf)
                if best_l6 is not None and sim.step_walk(bt.team_id, best_l6[1], family=best_l6[2]) and sim.resolve_current_tile(bt.team_id):
                    prog_d = True
                    break
            if prog_d:
                continue

            t2 = sim.teams[2]
            if (
                t2.unlocked
                and not t2.has_buff(BUFF_KIND_WAR_MERIT)
                and m.component_id[t2.tile_idx] == rem_c
                and t2.ap > 0
                and sim.food >= unocc_f
            ):
                while rem_camps_q and not _tile_actionable(sim, rem_camps_q[0]):
                    rem_camps_q.popleft()
                tgt2 = rem_camps_q[0] if rem_camps_q else ret_p_ent
                if tgt2 >= 0:
                    if t2.tile_idx == tgt2 and ttypes[tgt2] == TILE_PORTAL and t2.ap >= m.portal_action_cost:
                        grp = m.portal_group_idx[tgt2]
                        if (2, grp) not in p_today and sim.step_portal(2):
                            p_today.add((2, grp))
                            prog_d = True
                            continue
                    walks2 = sim.reachable_walk_moves(2)
                    if tgt2 in walks2 and ttypes[tgt2] == TILE_PORTAL and t2.ap >= m.portal_action_cost:
                        wc2, wf2 = walks2[tgt2]
                        grp = m.portal_group_idx[tgt2]
                        if sim.food >= wc2 and (2, grp) not in p_today and sim.step_walk(2, tgt2, family=wf2) and sim.step_portal(2):
                            p_today.add((2, grp))
                            prog_d = True
                            continue
                    h2 = int(hdist[t2.tile_idx, tgt2])
                    best2 = None
                    for d, (wc, wf) in walks2.items():
                        tt = ttypes[d]
                        if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, d) or not _team_can_admit(m, t2, d) or ((avoid_tr >> d) & 1):
                            continue
                        if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                            continue
                        if (
                            tt == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[d] is not None
                            and t2.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(d, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food < wc + ch:
                            continue
                        otm = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                        if otm > 8 * c_occ and d != tgt2:
                            continue
                        hp = h2 - int(hdist[d, tgt2])
                        if d == tgt2 or tt == TILE_CAMP:
                            sc = 3000.0 - float(otm) * 4.0
                        elif hp > 0 or (otm == 0 and hp >= 0):
                            sc = 500.0 + float(hp) * 40.0 + (140.0 if otm == 0 else -float(otm) * 6.5) + float(m.resolve_base_exp[d]) * 0.4
                        else:
                            continue
                        if best2 is None or sc > best2[0]:
                            best2 = (sc, d, wf)
                    if best2 is not None and sim.step_walk(2, best2[1], family=best2[2]) and sim.resolve_current_tile(2):
                        prog_d = True
                        continue

            t0_tm = sim.teams[0]
            if t0_tm.unlocked and not t0_tm.has_buff(BUFF_KIND_WAR_MERIT) and t0_tm.ap > 0 and sim.food >= unocc_f:
                while loc_camps_q and not _tile_actionable(sim, loc_camps_q[0]):
                    loc_camps_q.popleft()
                if loc_camps_q:
                    tgt0 = loc_camps_q[0]
                    walks0 = sim.reachable_walk_moves(0)
                    h0 = int(hdist[t0_tm.tile_idx, tgt0])
                    best0 = None
                    for d, (wc, wf) in walks0.items():
                        tt = ttypes[d]
                        if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, d) or not _team_can_admit(m, t0_tm, d) or ((avoid_tr >> d) & 1):
                            continue
                        if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                            continue
                        if (
                            tt == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[d] is not None
                            and t0_tm.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(d, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food < wc + ch:
                            continue
                        otm = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                        if otm > 8 * c_occ and d != tgt0:
                            continue
                        hp = h0 - int(hdist[d, tgt0])
                        if d == tgt0 or tt == TILE_CAMP:
                            sc = 3000.0 - float(otm) * 4.0
                        elif hp > 0 or (otm == 0 and hp >= 0):
                            sc = 500.0 + float(hp) * 40.0 + (140.0 if otm == 0 else -float(otm) * 6.5) + float(m.resolve_base_exp[d]) * 0.4
                        else:
                            continue
                        if best0 is None or sc > best0[0]:
                            best0 = (sc, d, wf)
                    if best0 is not None and sim.step_walk(0, best0[1], family=best0[2]) and sim.resolve_current_tile(0):
                        prog_d = True
                        continue
        if (
            any(t.unlocked and t.has_buff(BUFF_KIND_WAR_MERIT) for t in sim.teams)
            or m.component_id[sim.teams[2].tile_idx] != start_c
        ):
            _close_day(sim)


# ---------------------------------------------------------------------------
# Breakthrough 4 (Mechanism 2): Unblocked 0-OTM Camp-TSP + 2-Sector Wall-Hugging Snake
# ---------------------------------------------------------------------------


def run_monotone_sector_snake_stage2(
    sim: FastSim,
    f_shadow: float,
    wm_thresh: int,
    *,
    tower_defer_frac: float = 0.58,
    peel_ratio: float = 0.955,
    budget_slack: float = 0.978,
    max_wt_pop_otm: int = 4,
    smooth_w: float = 0.008,
    tooth_w: float = 0.006,
    pocket_close_max: int = 3,
    soft_protect_pen: float = 0.0,
    starve_reanchor_cap: int = 0,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    """Monotone Sector-Snake Stage 2 (Wave 5 Upgraded):
    1. Smooth Joint Merchant-Cluster Solid Hull (`build_joint_merchant_solid_hull`).
    2. Full-team (all 2/3 teams) 0-OTM Camp-TSP with dynamic camp stealing + non-abandoning
       component rebalance (remote islands clear Camps/Merchants/Hull before returning).
    3. Disjoint balanced Voronoi sector sweep with 0-OTM adjacent Merchant recovery, in-place
       1-6 tile dead-end pocket closure, and AP anti-starvation re-anchor + dynamic sector rebuild.
    4. Midgame static balanced dual-WM partition + tower/HWM top-tier (`Lv6`) soft protection +
       0-OTM proximity-triggered Supply/WM watchtowers + Exact Scroll-Aware TSP WM Sweep.
    """
    m = sim.model
    n = m.num_tiles
    adj = m.adj_indices
    ttypes = m.tile_type
    hdist = m.hex_dist
    pdist = m.portal_dist

    hull_set, pruned_core = build_joint_merchant_solid_hull(
        sim,
        f_shadow,
        budget_slack=budget_slack,
        peel_ratio=peel_ratio,
        hull_cohesion=20.0,
        smooth_w=smooth_w,
        tooth_w=tooth_w,
        rng=rng,
    )
    if not hull_set:
        _harvest_endgame(sim)
        return

    wm_wt_all = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]
    sup_wt_all = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SUPPLY]
    hwm_all = [
        u
        for u in (*m.boss_indices, *m.training_indices)
        if _tile_actionable(sim, u) and m.resolve_wm_bonus_exp[u] >= wm_thresh
    ]
    sup_sv_arr = [
        _supply_food_saved(m, u, has_bagua=True) if ttypes[u] == TILE_BATTLE else 0
        for u in range(n)
    ]
    max_sup_sv = max(sup_sv_arr, default=50)
    top_ord = {
        u
        for u in range(n)
        if ttypes[u] == TILE_BATTLE and sup_sv_arr[u] >= int(max_sup_sv * 0.96)
    }
    stage2_end = int(m.camp_stages[1].day_end) if len(m.camp_stages) > 1 else 24

    # Static balanced dual-WM target ownership computed ONCE before any Stage 2 WM tower pops
    open_wm_init = [w for w in wm_wt_all if _tile_actionable(sim, w)]
    static_wm_targets = _compute_static_wm_partition(sim, open_wm_init, hwm_all, top_ord)

    # Precompute Supply tower neighborhood tier profile (100% map-agnostic)
    sup_wt_best_sv: dict[int, int] = {}
    sup_wt_near_tiles: dict[int, list[int]] = {}
    for ws in sup_wt_all:
        if not _tile_actionable(sim, ws):
            continue
        near12 = [
            u
            for u in range(n)
            if ttypes[u] == TILE_BATTLE
            and m.component_id[u] == m.component_id[ws]
            and _tile_actionable(sim, u)
            and int(hdist[ws, u]) <= 12
        ]
        best_sv = max((sup_sv_arr[u] for u in near12), default=0)
        # If no top-tier tile exists within 12 hexes, look at best tier within 8 hexes (avoid 20-tile OTM walk!)
        if best_sv < int(max_sup_sv * 0.96):
            near8 = [u for u in near12 if int(hdist[ws, u]) <= 8]
            best_sv = max((sup_sv_arr[u] for u in near8), default=best_sv)
            near_best = [u for u in near8 if sup_sv_arr[u] >= best_sv]
        else:
            near_best = [u for u in near12 if sup_sv_arr[u] >= best_sv]
        near_best.sort(key=lambda u: int(hdist[ws, u]))
        sup_wt_best_sv[ws] = best_sv
        sup_wt_near_tiles[ws] = near_best

    comp_hull_cnt: dict[int, int] = {}
    for u in hull_set:
        c_u = m.component_id[u]
        comp_hull_cnt[c_u] = comp_hull_cnt.get(c_u, 0) + 1
    main_c = max(comp_hull_cnt, key=lambda c: comp_hull_cnt[c])

    rebal_portal_goal: dict[int, int] = {}
    camp_chains: dict[int, deque[int]] = {t.team_id: deque() for t in sim.teams}
    sectors: dict[int, set[int]] = {t.team_id: set() for t in sim.teams}
    team_popped_wt: dict[int, int] = {t.team_id: -1 for t in sim.teams}
    sectors_built = False

    def _assign_camp_chains() -> None:
        """Assign open camps across ALL unlocked teams per component (supports 1, 2, 3+ teams)."""
        by_comp_t: dict[int, list[FastTeam]] = {}
        for t in sim.teams:
            camp_chains[t.team_id].clear()
            if t.unlocked and not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY):
                by_comp_t.setdefault(m.component_id[t.tile_idx], []).append(t)
        for cid, tlist in by_comp_t.items():
            open_c = [c for c in m.camp_indices if m.component_id[c] == cid and _tile_actionable(sim, c)]
            if not open_c:
                continue
            k_t = len(tlist)
            if k_t == 1 or len(open_c) == 1:
                best_t = min(tlist, key=lambda tm: min(int(hdist[tm.tile_idx, c]) for c in open_c))
                camp_chains[best_t.team_id] = deque(_order_tsp_chain(m, best_t.tile_idx, open_c))
            else:
                buckets: list[list[int]] = [[] for _ in range(k_t)]

                def _margin(c_u: int) -> int:
                    ds = sorted(int(hdist[tm.tile_idx, c_u]) for tm in tlist)
                    return ds[1] - ds[0]

                for c_u in sorted(open_c, key=_margin, reverse=True):
                    min_d_c = min(int(hdist[tm.tile_idx, c_u]) for tm in tlist)
                    # Only allow teams reasonably close to `c_u` (avoid dragging a distant team
                    # across 35 tiles of Lv1 desert for a camp 10 tiles from a teammate!)
                    elig = [idx for idx in range(k_t) if int(hdist[tlist[idx].tile_idx, c_u]) <= min_d_c + 18]
                    if not elig:
                        elig = list(range(k_t))
                    bi = min(elig, key=lambda idx: int(hdist[tlist[idx].tile_idx, c_u]) + len(buckets[idx]) * 2)
                    buckets[bi].append(c_u)
                for idx, tm in enumerate(tlist):
                    if buckets[idx]:
                        camp_chains[tm.team_id] = deque(_order_tsp_chain(m, tm.tile_idx, buckets[idx]))

    def _steal_camps_if_idle() -> None:
        """Dynamically rebalance/steal remaining open camps whenever a team finishes its chain."""
        by_comp_t: dict[int, list[FastTeam]] = {}
        for t in sim.teams:
            if t.unlocked and not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY):
                by_comp_t.setdefault(m.component_id[t.tile_idx], []).append(t)
        for cid, tlist in by_comp_t.items():
            if len(tlist) < 2:
                continue
            idle_ts = [tm for tm in tlist if not camp_chains[tm.team_id]]
            if not idle_ts:
                continue
            # Check if any teammate on the same component has >= 2 camps left
            donors = [tm for tm in tlist if len(camp_chains[tm.team_id]) >= 2]
            if not donors:
                continue
            # Re-partition all remaining open camps on `cid` across all unbuffed teams on `cid`
            open_c = [c for c in m.camp_indices if m.component_id[c] == cid and _tile_actionable(sim, c)]
            if len(open_c) >= 2:
                for tm in tlist:
                    camp_chains[tm.team_id].clear()
                buckets: list[list[int]] = [[] for _ in range(len(tlist))]
                for c_u in sorted(
                    open_c,
                    key=lambda c: sorted(int(hdist[tm.tile_idx, c]) for tm in tlist)[1]
                    - sorted(int(hdist[tm.tile_idx, c]) for tm in tlist)[0],
                    reverse=True,
                ):
                    min_d_c = min(int(hdist[tm.tile_idx, c_u]) for tm in tlist)
                    elig = [idx for idx in range(len(tlist)) if int(hdist[tlist[idx].tile_idx, c_u]) <= min_d_c + 18]
                    if not elig:
                        elig = list(range(len(tlist)))
                    bi = min(elig, key=lambda idx: int(hdist[tlist[idx].tile_idx, c_u]) + len(buckets[idx]) * 2)
                    buckets[bi].append(c_u)
                for idx, tm in enumerate(tlist):
                    if buckets[idx]:
                        camp_chains[tm.team_id] = deque(_order_tsp_chain(m, tm.tile_idx, buckets[idx]))

    def _comp_work_remaining(t_o: FastTeam, cur_avoid: int) -> tuple[int, int, int]:
        """Return `(open_camps_on_island, open_hull_merch_on_island, reachable_hull_tiles)`."""
        cid = m.component_id[t_o.tile_idx]
        oc = sum(1 for c in m.camp_indices if m.component_id[c] == cid and _tile_actionable(sim, c))
        om = sum(
            1
            for u in hull_set
            if m.component_id[u] == cid and ttypes[u] == TILE_MERCHANT and _tile_actionable(sim, u)
        )
        unocc_r, c_occ_r = (
            (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
            if sim.has_bagua
            else (m.move_unoccupied_food, m.move_occupied_food)
        )
        # If food is temporarily below 1 move right before end_day, don't falsely treat island as empty!
        if sim.food < unocc_r:
            oh_tot = sum(
                1
                for u in hull_set
                if m.component_id[u] == cid and ttypes[u] != TILE_PORTAL and _tile_actionable(sim, u) and not ((cur_avoid >> u) & 1)
            )
            return oc, om, oh_tot
        walks_r = sim.reachable_walk_moves(t_o.team_id)
        oh = 0
        for u, (wc_u, _) in walks_r.items():
            if m.component_id[u] != cid or u not in hull_set or ttypes[u] == TILE_PORTAL:
                continue
            if not _tile_actionable(sim, u) or not _team_can_admit(m, t_o, u) or ((cur_avoid >> u) & 1):
                continue
            if (
                ttypes[u] == TILE_TRIAL
                and m.track_trial_buffs
                and m.trial_buff_id[u] is not None
                and t_o.trial_count >= m.max_trial_buffs_per_team
            ):
                continue
            if max(0, wc_u - unocc_r) <= 10 * c_occ_r:
                oh += 1
        return oc, om, oh

    def _check_rebalance(cur_avoid: int = 0) -> None:
        m_teams = [t for t in sim.teams if t.unlocked and m.component_id[t.tile_idx] == main_c]
        rem_main_h = sum(1 for u in hull_set if m.component_id[u] == main_c and _tile_actionable(sim, u))
        rem_days_now = max(1, m.season_days - sim.day)
        need_teams = min(
            len([t for t in sim.teams if t.unlocked]),
            max(1, int(math.ceil(rem_main_h / max(1.0, float(rem_days_now * m.daily_action_recovery) * 0.90)))),
        )
        if len(m_teams) < need_teams and not rebal_portal_goal:
            other_ts = [
                t
                for t in sim.teams
                if t.unlocked
                and m.component_id[t.tile_idx] != main_c
                and not t.has_buff(BUFF_KIND_WAR_MERIT)
                and not t.has_buff(BUFF_KIND_SUPPLY)
            ]
            if other_ts and m.portal_pairs:
                comp_team_cnt: dict[int, int] = {}
                for tm in sim.teams:
                    if tm.unlocked:
                        cid_t = m.component_id[tm.tile_idx]
                        comp_team_cnt[cid_t] = comp_team_cnt.get(cid_t, 0) + 1
                best_rb = None
                for t_o in other_ts:
                    co = m.component_id[t_o.tile_idx]
                    oc_o, om_o, oh_o = _comp_work_remaining(t_o, cur_avoid)
                    # Keep the last team on a remote island until remote Camps are captured AND
                    # reachable remote hull tiles / Merchants are cleared (bounded by stage2_end+12)!
                    if comp_team_cnt.get(co, 0) <= 1 and sim.day < min(stage2_end + 12, m.season_days - 12):
                        can_trade = (
                            sim.conquest_points >= m.merchant_price
                            or sim.daily_patrol_flags > 0
                            or sim.patrol_flags > 0
                        )
                        if oc_o > 0 or (oh_o > 0 and (om_o > 0 and can_trade or oh_o >= 2)):
                            continue
                    for a, b in m.portal_pairs:
                        for ent, ext in ((a, b), (b, a)):
                            if m.component_id[ent] == co and m.component_id[ext] == main_c:
                                d_e = int(hdist[t_o.tile_idx, ent])
                                if best_rb is None or d_e < best_rb[0]:
                                    best_rb = (d_e, t_o.team_id, ent)
                if best_rb is not None:
                    rebal_portal_goal[best_rb[1]] = best_rb[2]

    def _rebuild_sectors(rem_set: set[int]) -> None:
        for tid_k in sectors:
            sectors[tid_k].clear()
        by_comp: dict[int, list[FastTeam]] = {}
        for t in sim.teams:
            if t.unlocked:
                by_comp.setdefault(m.component_id[t.tile_idx], []).append(t)
        for cid, tlist in by_comp.items():
            c_tiles = {u for u in rem_set if m.component_id[u] == cid}
            if c_tiles:
                part = _partition_comp_sectors(m, c_tiles, tlist)
                for tid_k, s_set in part.items():
                    sectors[tid_k] = s_set

    def _small_rem_comp_size(start_u: int, rem_set: set[int], limit: int = 7) -> int:
        """Fast bounded BFS checking if `start_u` sits in a disconnected <=6 tile pocket of `rem_set`."""
        if start_u not in rem_set:
            return limit
        vis_s = {start_u}
        q_s = deque([start_u])
        while q_s and len(vis_s) < limit:
            cu = q_s.popleft()
            for nb in adj[cu]:
                if nb in rem_set and nb not in vis_s:
                    vis_s.add(nb)
                    if len(vis_s) >= limit:
                        return limit
                    q_s.append(nb)
        return len(vis_s)

    def _pick_reanchor_jump(
        teams_to_check: list[FastTeam],
        rem_hull_now: set[int],
        avoid_now: int,
        res_wm_now: int,
        open_hwm_now: list[int],
        unocc_f_now: int,
        c_occ_now: int,
        *,
        max_steps_cap: int = 24,
    ) -> tuple[float, int, int, str] | None:
        best_j: tuple[float, int, int, str] | None = None
        for t in teams_to_check:
            tid = t.team_id
            if t.ap <= 0 or (sim.food < unocc_f_now and sim.scrolls == 0):
                continue
            walks_j = sim.reachable_walk_moves(tid)
            my_sec = sectors.get(tid) or set()
            my_rem = {u for u in my_sec if u in rem_hull_now}
            for dest, (wc, wf) in walks_j.items():
                tt = ttypes[dest]
                if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, dest) or not _team_can_admit(m, t, dest) or ((avoid_now >> dest) & 1):
                    continue
                if dest not in rem_hull_now and not (res_wm_now == 0 and dest in open_hwm_now) and tt != TILE_MERCHANT:
                    continue
                if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                    continue
                if (
                    tt == TILE_TRIAL
                    and m.track_trial_buffs
                    and m.trial_buff_id[dest] is not None
                    and t.trial_count >= m.max_trial_buffs_per_team
                ):
                    continue
                ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                if sim.food < wc + ch:
                    continue
                otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f_now)
                eff_cap = max_steps_cap if max_steps_cap < 24 else (30 if (dest in open_hwm_now or tt == TILE_CAMP) else 24)
                if otm_c > eff_cap * c_occ_now:
                    continue
                in_own = 90.0 if (not my_rem or dest in my_rem) else 0.0
                rdeg = sum(1 for x in adj[dest] if x in rem_hull_now)
                cont_b = 140.0 if rdeg >= 1 else (-50.0 if tt != TILE_MERCHANT else 90.0)
                wall_b = (6 - rdeg) * 14.0 if rdeg >= 1 else 0.0
                val_b = 200.0 if tt in (TILE_CAMP, TILE_MERCHANT, TILE_BOSS, TILE_TRAINING) else 0.0
                sc_j = 800.0 + in_own + cont_b + wall_b + val_b - float(otm_c) * 14.0
                if best_j is None or sc_j > best_j[0]:
                    best_j = (sc_j, tid, dest, wf)
        return best_j

    _assign_camp_chains()
    _check_rebalance()

    last_dir: dict[int, tuple[float, float]] = {t.team_id: (0.0, 0.0) for t in sim.teams}
    coords = [(m.data.tiles[m.idx_to_tile[u]].row, m.data.tiles[m.idx_to_tile[u]].col) for u in range(n)]
    initial_occ = sim.occupied_count
    total_hull_n = max(1, len(hull_set))
    bridged_sp: set[int] = set()
    camp_rd_cache: dict[int, list[float]] = {}

    is_hull_rim = [
        any(nb not in hull_set and ttypes[nb] != TILE_BARRIER for nb in adj[u])
        or any(ttypes[nb] == TILE_BARRIER for nb in adj[u])
        for u in range(n)
    ]
    expose_nbs: set[int] = set()
    for sp in (*hwm_all, *wm_wt_all, *sup_wt_all):
        for nb in adj[sp]:
            if nb in hull_set:
                expose_nbs.add(nb)
            if sp in hwm_all:
                for nb2 in adj[nb]:
                    if nb2 in hull_set and nb2 != sp:
                        expose_nbs.add(nb2)

    while not sim.season_over:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        camp_rd_cache.clear()
        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 260:
            guard += 1
            progressed = False
            if (
                (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0)
                and sim.conquest_points < m.merchant_price
                and sim.occupied_count >= m.patrol_unlock_min_occupied
            ):
                sim.patrol()

            unocc_f, c_occ = (
                (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
                if sim.has_bagua
                else (m.move_unoccupied_food, m.move_occupied_food)
            )
            prog = float(max(0, sim.occupied_count - initial_occ)) / float(total_hull_n)
            open_wm = [w for w in wm_wt_all if _tile_actionable(sim, w)]
            open_sup = [w for w in sup_wt_all if _tile_actionable(sim, w)]
            open_hwm = [u for u in hwm_all if _tile_actionable(sim, u)]
            exp_hwm = [u for u in open_hwm if any((sim.occupied_mask >> nb) & 1 for nb in adj[u])]
            exp_hwm_set = set(exp_hwm)
            open_top = sum(1 for u in top_ord if _tile_actionable(sim, u))
            exp_top = sum(
                1 for u in top_ord if _tile_actionable(sim, u) and any((sim.occupied_mask >> nb) & 1 for nb in adj[u])
            )
            need_top = sum(m.watchtower_by_idx[w].charges for w in open_sup) + max(
                0, sum(m.watchtower_by_idx[w].charges for w in open_wm) - len(open_hwm)
            )

            late_s = sim.day >= max(1, m.season_days - 20)
            urg_s = sim.day >= max(1, m.season_days - 10)

            # Use STATIC balanced WM partition (no cross-tower stealing!)
            ready_wm_set: set[int] = set()
            for w in open_wm:
                w_tgts = [uh for uh in static_wm_targets.get(w, ()) if _tile_actionable(sim, uh)]
                if not w_tgts and open_hwm and len(open_wm) == 1:
                    w_tgts = [uh for uh in open_hwm if m.component_id[uh] == m.component_id[w]]
                all_w_exp = all(uh in exp_hwm_set for uh in w_tgts)
                if urg_s or (
                    all_w_exp
                    and (late_s or prog >= tower_defer_frac or open_top <= need_top + 45)
                ):
                    ready_wm_set.add(w)
            # Also allow 0-2 OTM opportunistic pop of a WM tower once its static targets are all exposed
            opp_wm_set = {
                w
                for w in open_wm
                if prog >= min(0.28, tower_defer_frac)
                and all(
                    uh in exp_hwm_set
                    for uh in static_wm_targets.get(w, ())
                    if _tile_actionable(sim, uh)
                )
            }

            sup_ready = bool(open_sup) and (
                late_s
                or open_top <= need_top + 50
                or (prog >= min(0.36, tower_defer_frac) and exp_top >= min(6, max(1, open_top)))
            )
            any_wm = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
            any_sup = any(tm.unlocked and tm.has_buff(BUFF_KIND_SUPPLY) for tm in sim.teams)
            hold_wm = wm_thresh > 0 and sim.day <= m.season_days - 4 and (any_wm or bool(open_wm))
            res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False) if hold_wm else 0
            hold_wt = sum(1 << w for w in open_wm if w not in ready_wm_set and w not in opp_wm_set) | (
                sum(1 << w for w in open_sup) if (not sup_ready and prog < 0.22) else 0
            )
            avoid_mask = res_wm | hold_wt

            # Soft-protect top-tier (`Lv6` / best local tier) clusters around unpopped Supply & WM towers/HWM
            # so unbuffed teams naturally skirt around them without wasting OTM!
            soft_protect_top: set[int] = set()
            if sim.day < m.season_days - 12:
                for ws in open_sup:
                    ch_s = m.watchtower_by_idx[ws].charges
                    kept_s = 0
                    for u_s in sup_wt_near_tiles.get(ws, ()):
                        if _tile_actionable(sim, u_s):
                            soft_protect_top.add(u_s)
                            kept_s += 1
                            if kept_s >= ch_s + 3:
                                break
                for ww in open_wm:
                    w_tgts = [uh for uh in static_wm_targets.get(ww, ()) if _tile_actionable(sim, uh)]
                    left_ch = max(0, m.watchtower_by_idx[ww].charges - len(w_tgts))
                    if left_ch > 0:
                        anchors_w = w_tgts if w_tgts else [ww]
                        near_top_w = sorted(
                            (
                                u_t
                                for u_t in top_ord
                                if m.component_id[u_t] == m.component_id[ww]
                                and _tile_actionable(sim, u_t)
                                and min(int(hdist[a_w, u_t]) for a_w in anchors_w) <= 6
                            ),
                            key=lambda u_t: min(int(hdist[a_w, u_t]) for a_w in anchors_w),
                        )
                        soft_protect_top.update(near_top_w[: left_ch + 3])

            # Earlier bridging of unexposed HWM/Watchtowers via shortest path from `occ`
            # so NO Watchtower or High-WM target is ever stranded unexposed!
            if prog >= max(0.32, tower_defer_frac - 0.18) or sim.day >= max(1, m.season_days - 28):
                for uw in (*open_hwm, *open_wm, *open_sup):
                    if uw in bridged_sp or any((sim.occupied_mask >> nb) & 1 for nb in adj[uw]):
                        continue
                    bridged_sp.add(uw)
                    for nb in adj[uw]:
                        if ttypes[nb] not in (TILE_BARRIER, TILE_PORTAL):
                            hull_set.add(nb)
                            expose_nbs.add(nb)
                    # Also ensure shortest non-barrier path from `occ` to `uw` is in `hull_set`
                    cid_u = m.component_id[uw]
                    dist_b = [-1] * n
                    par_b = [-1] * n
                    qb: deque[int] = deque()
                    for ui in range(n):
                        if ((sim.occupied_mask >> ui) & 1) and m.component_id[ui] == cid_u:
                            dist_b[ui] = 0
                            qb.append(ui)
                    hit_b = -1
                    while qb:
                        cu = qb.popleft()
                        if cu in adj[uw] and cu != uw:
                            hit_b = cu
                            break
                        for nb in adj[cu]:
                            if dist_b[nb] < 0 and nb != uw and ttypes[nb] not in (TILE_BARRIER, TILE_PORTAL) and not ((avoid_mask >> nb) & 1):
                                dist_b[nb] = dist_b[cu] + 1
                                par_b[nb] = cu
                                qb.append(nb)
                    cur_b = hit_b
                    while cur_b >= 0 and not ((sim.occupied_mask >> cur_b) & 1):
                        hull_set.add(cur_b)
                        expose_nbs.add(cur_b)
                        cur_b = par_b[cur_b]

            _check_rebalance(avoid_mask)

            rem_hull = {
                u
                for u in hull_set
                if _tile_actionable(sim, u) and not ((avoid_mask >> u) & 1) and ttypes[u] != TILE_PORTAL
            }

            for t in sim.teams:
                if t.unlocked:
                    cc = camp_chains[t.team_id]
                    while cc and not _tile_actionable(sim, cc[0]):
                        cc.popleft()
            if sim.day <= stage2_end + 6:
                _steal_camps_if_idle()
            active_camp_tids = {
                t.team_id
                for t in sim.teams
                if t.unlocked and camp_chains[t.team_id] and sim.day <= stage2_end + 6
            }
            main_camp_active = any(
                m.component_id[sim.teams[tid_c].tile_idx] == main_c for tid_c in active_camp_tids
            )
            if (not main_camp_active) and (not sectors_built):
                _rebuild_sectors(rem_hull)
                sectors_built = True

            # 0. Component Rebalance Transfer
            acted_rb = False
            for r_tid, p_ent in list(rebal_portal_goal.items()):
                t_rb = sim.teams[r_tid]
                if m.component_id[t_rb.tile_idx] == main_c:
                    rebal_portal_goal.pop(r_tid, None)
                    _assign_camp_chains()
                    _rebuild_sectors(rem_hull)
                    continue
                if t_rb.ap <= 0 or sim.food < unocc_f:
                    continue
                if t_rb.tile_idx == p_ent and t_rb.ap >= m.portal_action_cost:
                    grp = m.portal_group_idx[p_ent]
                    if (r_tid, grp) not in portals_today and sim.step_portal(r_tid):
                        portals_today.add((r_tid, grp))
                        rebal_portal_goal.pop(r_tid, None)
                        _assign_camp_chains()
                        _rebuild_sectors(rem_hull)
                        progressed = True
                        acted_rb = True
                        break
                walks_rb = sim.reachable_walk_moves(r_tid)
                if p_ent in walks_rb and t_rb.ap >= m.portal_action_cost:
                    wc_p, _ = walks_rb[p_ent]
                    if sim.food >= wc_p:
                        grp = m.portal_group_idx[p_ent]
                        if (r_tid, grp) not in portals_today and sim.step_walk(r_tid, p_ent) and sim.step_portal(r_tid):
                            portals_today.add((r_tid, grp))
                            rebal_portal_goal.pop(r_tid, None)
                            _assign_camp_chains()
                            _rebuild_sectors(rem_hull)
                            progressed = True
                            acted_rb = True
                            break
                h_cur_rb = int(hdist[t_rb.tile_idx, p_ent])
                best_rbs = None
                for dest, (wc, wf) in walks_rb.items():
                    tt = ttypes[dest]
                    if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, dest) or not _team_can_admit(m, t_rb, dest) or ((avoid_mask >> dest) & 1):
                        continue
                    if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                        continue
                    ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                    if sim.food < wc + ch:
                        continue
                    otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                    if otm_c > 14 * c_occ:
                        continue
                    hp = h_cur_rb - int(hdist[dest, p_ent])
                    sc = float(hp) * 40.0 - float(otm_c) * 4.0 + (60.0 if otm_c == 0 else 0.0)
                    if best_rbs is None or sc > best_rbs[0]:
                        best_rbs = (sc, dest, wf)
                if best_rbs is not None and sim.step_walk(r_tid, best_rbs[1], family=best_rbs[2]) and sim.resolve_current_tile(r_tid):
                    progressed = True
                    acted_rb = True
                    break
            if acted_rb:
                continue

            # 1. Buffed teams ALWAYS act first (Exact Scroll-Aware TSP + Static Balanced WM Partition!)
            acted_buff = False
            for t in sorted(
                (tm for tm in sim.teams if tm.unlocked and (tm.has_buff(BUFF_KIND_WAR_MERIT) or tm.has_buff(BUFF_KIND_SUPPLY))),
                key=lambda tm: (-(2 if tm.has_buff(BUFF_KIND_WAR_MERIT) else 1), -tm.ap, tm.team_id),
            ):
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    acted_buff = True
                    break
                my_anchor = team_popped_wt.get(tid, -1)
                allowed_hwm: set[int] | None = None
                forb_hwm_mask = 0
                if t.has_buff(BUFF_KIND_WAR_MERIT) and open_wm and sim.day < m.season_days - 10:
                    if my_anchor in static_wm_targets:
                        allowed_hwm = {
                            u for u in static_wm_targets[my_anchor] if _tile_actionable(sim, u)
                        }
                        for ow in open_wm:
                            for u_ow in static_wm_targets.get(ow, ()):
                                if u_ow not in allowed_hwm and _tile_actionable(sim, u_ow):
                                    forb_hwm_mask |= 1 << u_ow
                my_open_hwm = (
                    list(allowed_hwm)
                    if allowed_hwm is not None
                    else [
                        u
                        for u in open_hwm
                        if not open_wm
                        or my_anchor < 0
                        or int(pdist[my_anchor, u]) <= min(int(pdist[w, u]) for w in open_wm) + 3
                    ]
                )
                allow_fb = (
                    (not t.has_buff(BUFF_KIND_WAR_MERIT))
                    or (len(my_open_hwm) == 0)
                    or (len(exp_hwm) == 0 and bool(open_wm))
                    or (sim.day >= m.season_days - 9)
                    or (bool(open_wm) and (t.ap + m.daily_action_recovery) > m.max_action_storage)
                )
                b_act = pick_buffed_step_exact_tsp(
                    sim,
                    t,
                    f_shadow,
                    wm_thresh,
                    open_wm_towers=open_wm,
                    reserved_wm_mask=res_wm,
                    allow_fallback=allow_fb,
                    team_popped_wt=my_anchor,
                    allowed_hwm_set=allowed_hwm,
                    forbidden_hwm_mask=forb_hwm_mask,
                    rng=rng,
                )
                if b_act is not None:
                    b_dst, b_kind = b_act
                    ok_b = False
                    if b_kind == "portal_walk":
                        grp_b = m.portal_group_idx[b_dst]
                        if (tid, grp_b) not in portals_today:
                            ok_b = sim.step_walk(tid, b_dst) and sim.step_portal(tid)
                            if ok_b:
                                portals_today.add((tid, grp_b))
                    elif b_kind == "fly":
                        ok_b = sim.step_scroll(tid, b_dst) and sim.resolve_current_tile(tid)
                    else:
                        ok_b = sim.step_walk(tid, b_dst) and sim.resolve_current_tile(tid)
                    if ok_b:
                        progressed = True
                        acted_buff = True
                        break
            if acted_buff:
                continue

            # 2. Proximity-Gated Midgame Watchtower Pop + Anchor Tracking (`team_popped_wt`)
            acted_wt = False
            unbuf_teams = [
                t
                for t in sim.teams
                if t.unlocked and not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY)
            ]
            for t in unbuf_teams:
                team_popped_wt[t.team_id] = -1

            for t in unbuf_teams:
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    acted_wt = True
                    break
                cand_wts: list[tuple[int, int]] = []  # (wt_idx, max_otm_steps)
                if not any_wm:
                    for w in open_wm:
                        if m.component_id[w] != m.component_id[t.tile_idx]:
                            continue
                        if w in ready_wm_set:
                            cap_w = 40 if urg_s else (18 if late_s else max_wt_pop_otm)
                            cand_wts.append((w, cap_w))
                        elif w in opp_wm_set:
                            cand_wts.append((w, 2))
                if not any_sup:
                    for ws in open_sup:
                        if m.component_id[ws] != m.component_id[t.tile_idx]:
                            continue
                        ch_s = m.watchtower_by_idx[ws].charges
                        best_sv_w = sup_wt_best_sv.get(ws, 0)
                        near_avail = sum(1 for u_s in sup_wt_near_tiles.get(ws, ()) if _tile_actionable(sim, u_s))
                        has_top_near = best_sv_w >= int(max_sup_sv * 0.96)
                        if urg_s:
                            cand_wts.append((ws, 24))
                        elif late_s:
                            cand_wts.append((ws, 12))
                        elif sup_ready and near_avail >= min(ch_s, 5):
                            cand_wts.append((ws, 3 if has_top_near else 2))
                        elif prog >= 0.22 and near_avail >= min(ch_s, 4):
                            # 0-2 OTM adjacent opportunistic Supply pop: never walk past a Supply WT!
                            cand_wts.append((ws, 1 if has_top_near else 0))
                if cand_wts:
                    walks_w = sim.reachable_walk_moves(tid)
                    best_wt: tuple[int, int, str] | None = None
                    for w, cap_w in cand_wts:
                        if w in walks_w and _team_can_admit(m, t, w):
                            wc, wf = walks_w[w]
                            otm_w = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                            ch_w = m.challenge_food(w, has_bagua=sim.has_bagua, has_supply=False)
                            if otm_w <= cap_w * c_occ and sim.food >= wc + ch_w:
                                if best_wt is None or otm_w < best_wt[0]:
                                    best_wt = (otm_w, w, wf)
                    if best_wt is not None and sim.step_walk(tid, best_wt[1], family=best_wt[2]) and sim.resolve_current_tile(tid):
                        if m.watchtower_by_idx[best_wt[1]].buff_kind == BUFF_KIND_WAR_MERIT:
                            team_popped_wt[tid] = best_wt[1]
                        progressed = True
                        acted_wt = True
                        break
            if acted_wt:
                continue

            def _get_camp_rd(cg: int) -> list[float]:
                if cg not in camp_rd_cache:
                    ws = [1e9] * n
                    for ui in range(n):
                        ttu = ttypes[ui]
                        if ttu == TILE_BARRIER or ttu == TILE_PORTAL:
                            continue
                        if (sim.occupied_mask >> ui) & 1:
                            # Occupied tiles cost OTM with zero EXP: strictly costlier than unoccupied tiles!
                            ws[ui] = 160.0
                        elif (avoid_mask >> ui) & 1:
                            ws[ui] = 600.0
                        elif ui == cg or ttu == TILE_CAMP:
                            ws[ui] = 1.0
                        elif ui in hull_set:
                            ws[ui] = 8.0 if is_hull_rim[ui] else 12.0
                        else:
                            # Curve around non-hull Lv1 deserts via hull_set Lv3/Lv4 instead of
                            # marching straight through 35 Lv1 tiles!
                            ch_u = m.post_bagua_challenge_food[ui] if sim.has_bagua else m.base_challenge_food[ui]
                            eff_u = float(m.resolve_base_exp[ui]) / float(max(1, unocc_f + ch_u))
                            if eff_u < f_shadow * 0.90:
                                ws[ui] = 135.0
                            elif eff_u < f_shadow * 0.96:
                                ws[ui] = 56.0
                            else:
                                ws[ui] = 24.0
                    camp_rd_cache[cg] = _reverse_dijkstra(m, cg, ws, allow_portals=False)
                return camp_rd_cache[cg]

            # 2.4 Late-Sweep Watchtower & High-WM Exposure Safety Mission:
            # Fires ONLY once bulk 0-OTM sweep is >=72% complete (or <=26 days left) so it never
            # causes midgame D17-45 OTM spikes, while guaranteeing 100% of Watchtowers & HWM pop!
            expose_mission_tids: set[int] = set()
            if (prog >= 0.72 or sim.day >= max(1, m.season_days - 26)) and unbuf_teams:
                unexp_goals = [
                    uw
                    for uw in (*open_wm, *open_sup, *open_hwm)
                    if not any((sim.occupied_mask >> nb) & 1 for nb in adj[uw])
                ]
                if unexp_goals:
                    best_exp_mv: tuple[float, int, int, str] | None = None
                    # Assign each unexposed special to its closest unbuffed team on the same component
                    assigned_exp: dict[int, int] = {}
                    for uw in sorted(
                        unexp_goals,
                        key=lambda x: (
                            0 if x in open_hwm else (1 if x in open_wm else 2),
                            min((int(hdist[tm.tile_idx, x]) for tm in unbuf_teams if m.component_id[tm.tile_idx] == m.component_id[x]), default=999),
                        ),
                    ):
                        cands_t = [
                            tm
                            for tm in unbuf_teams
                            if m.component_id[tm.tile_idx] == m.component_id[uw]
                            and tm.team_id not in assigned_exp
                            and tm.ap > 0
                        ]
                        if cands_t:
                            pick_tm = min(cands_t, key=lambda tm: int(hdist[tm.tile_idx, uw]))
                            assigned_exp[pick_tm.team_id] = uw
                    for e_tid, uw in assigned_exp.items():
                        expose_mission_tids.add(e_tid)
                        t_e = sim.teams[e_tid]
                        if sim.food < unocc_f:
                            continue
                        u_pos = t_e.tile_idx
                        rd_e = _get_camp_rd(uw)
                        d_cur_e = rd_e[u_pos]
                        h_cur_e = int(hdist[u_pos, uw])
                        walks_e = sim.reachable_walk_moves(e_tid)
                        has_z_e = any(
                            wf == "CONTINUOUS_EXPANSION"
                            and d != uw
                            and _tile_actionable(sim, d)
                            and not ((avoid_mask >> d) & 1)
                            and (d in adj[uw] or rd_e[d] + 0.5 < d_cur_e or int(hdist[d, uw]) < h_cur_e)
                            for d, (_, wf) in walks_e.items()
                        )
                        for dest, (wc, wf) in walks_e.items():
                            tt = ttypes[dest]
                            if dest == uw or tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, dest) or not _team_can_admit(m, t_e, dest) or ((avoid_mask >> dest) & 1):
                                continue
                            if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                continue
                            if (
                                tt == TILE_TRIAL
                                and m.track_trial_buffs
                                and m.trial_buff_id[dest] is not None
                                and t_e.trial_count >= m.max_trial_buffs_per_team
                            ):
                                continue
                            ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                            if sim.food < wc + ch:
                                continue
                            otm_e = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                            if has_z_e and otm_e > 0 and dest not in adj[uw]:
                                continue
                            if otm_e > (10 if late_s else 4) * c_occ:
                                continue
                            hp_e = h_cur_e - int(hdist[dest, uw])
                            sp_e = (d_cur_e - rd_e[dest]) if (d_cur_e < 1e8 and rd_e[dest] < 1e8) else 0.0
                            if dest in adj[uw]:
                                sc_e = 4800.0 - float(otm_e) * 5.0
                            elif sp_e > 0.5 or hp_e > 0:
                                zb_e = 280.0 if otm_e == 0 else -float(otm_e) * 7.0
                                inh_e = 60.0 if dest in hull_set else -120.0
                                sc_e = 2000.0 + zb_e + min(120.0, sp_e) * 10.0 + float(hp_e) * 55.0 + inh_e
                            else:
                                continue
                            if best_exp_mv is None or sc_e > best_exp_mv[0]:
                                best_exp_mv = (sc_e, e_tid, dest, wf)
                    if best_exp_mv is not None:
                        _, e_tid, e_dst, e_wf = best_exp_mv
                        if sim.step_walk(e_tid, e_dst, family=e_wf) and sim.resolve_current_tile(e_tid):
                            last_dir[e_tid] = (0.0, 0.0)
                            progressed = True
                            continue

            # 2.5 Unblocked Stage 2A Camp-TSP Phase (strictly per-team; idle non-camp teams fall through to Step 3!)
            if active_camp_tids:
                best_camp_mv: tuple[float, int, int, str] | None = None
                for t in unbuf_teams:
                    tid = t.team_id
                    if tid not in active_camp_tids or t.ap <= 0 or sim.food < unocc_f:
                        continue
                    cc = camp_chains[tid]
                    if not cc:
                        continue
                    cg = cc[0]
                    u_pos = t.tile_idx
                    rd_c = _get_camp_rd(cg)
                    d_cur = rd_c[u_pos]
                    h_cur = int(hdist[u_pos, cg])
                    walks_c = sim.reachable_walk_moves(tid)
                    has_z_imp = any(
                        wf == "CONTINUOUS_EXPANSION"
                        and _tile_actionable(sim, d)
                        and not ((avoid_mask >> d) & 1)
                        and (d == cg or ttypes[d] == TILE_CAMP or (rd_c[d] + 0.5 < d_cur) or (int(hdist[d, cg]) < h_cur))
                        for d, (_, wf) in walks_c.items()
                    )
                    for dest, (wc, wf) in walks_c.items():
                        tt = ttypes[dest]
                        if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, dest) or not _team_can_admit(m, t, dest) or ((avoid_mask >> dest) & 1):
                            continue
                        if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                            continue
                        if (
                            tt == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[dest] is not None
                            and t.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food < wc + ch:
                            continue
                        otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                        if has_z_imp and otm_c > 0 and dest != cg and tt != TILE_CAMP:
                            continue
                        if otm_c > (10 if (dest == cg or tt == TILE_CAMP) else 6) * c_occ:
                            continue
                        hp = h_cur - int(hdist[dest, cg])
                        sp = (d_cur - rd_c[dest]) if (d_cur < 1e8 and rd_c[dest] < 1e8) else 0.0
                        eff_d = float(m.resolve_base_exp[dest]) / float(max(1, wc + ch))
                        if dest in hull_set or tt in (TILE_CAMP, TILE_MERCHANT):
                            in_h_b = 0.0
                        elif eff_d < f_shadow * 0.90:
                            # Strongly penalize non-hull Lv1 desert shortcuts so Camp-TSP stays on Lv3/Lv4!
                            in_h_b = -280.0
                        else:
                            in_h_b = -65.0
                        rim_b = 30.0 if is_hull_rim[dest] else 0.0
                        if dest == cg or tt == TILE_CAMP:
                            sc = 5500.0 - float(otm_c) * 4.0
                        elif tt == TILE_MERCHANT and otm_c == 0 and hp >= -2:
                            sc = 3900.0 + float(hp) * 20.0
                        elif sp > 0.5 or hp > 0:
                            zb = 320.0 if otm_c == 0 else -float(otm_c) * 7.0
                            sc = 1800.0 + zb + min(140.0, max(-40.0, sp)) * 12.0 + float(hp) * 40.0 + rim_b + eff_d * 180.0 + in_h_b
                        elif otm_c == 0 and dest in hull_set and hp >= 0:
                            sc = 950.0 + rim_b
                        else:
                            continue
                        if dest in soft_protect_top and soft_protect_pen > 0.0:
                            sc -= soft_protect_pen * 0.40
                        if m.component_id[u_pos] == main_c:
                            sc += 180.0
                        if rng is not None:
                            sc += rng.uniform(-0.1, 0.1)
                        if best_camp_mv is None or sc > best_camp_mv[0]:
                            best_camp_mv = (sc, tid, dest, wf)
                if best_camp_mv is not None:
                    _, c_tid, c_dst, c_wf = best_camp_mv
                    if sim.step_walk(c_tid, c_dst, family=c_wf) and sim.resolve_current_tile(c_tid):
                        progressed = True
                        continue

            # 3. Stage 2B: Disjoint Sector Wall-Hugging Snake + Adjacent Merchant Sweep +
            #    In-Place 1-6 Tile Dead-End Closure + AP Anti-Starvation Re-Anchor!
            snake_teams = [t for t in unbuf_teams if t.team_id not in active_camp_tids]
            best_zero_otm_move: tuple[float, int, int] | None = None
            starving_teams: list[FastTeam] = []

            for t in snake_teams:
                tid = t.team_id
                if t.ap <= 0 or sim.food < unocc_f:
                    continue
                u_pos = t.tile_idx
                my_sec = sectors.get(tid) or set()
                my_rem = {u for u in my_sec if u in rem_hull}
                comp_rem = {u for u in rem_hull if m.component_id[u] == m.component_id[u_pos]}
                if (not my_rem) and len(comp_rem) >= 10:
                    _rebuild_sectors(rem_hull)
                    my_sec = sectors.get(tid) or set()
                    my_rem = {u for u in my_sec if u in rem_hull}
                eff_rem = my_rem if my_rem else comp_rem

                z_nbs: list[int] = []
                for nb in adj[u_pos]:
                    tt = ttypes[nb]
                    if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, nb) or not _team_can_admit(m, t, nb):
                        continue
                    if (avoid_mask >> nb) & 1:
                        continue
                    if tt == TILE_MERCHANT:
                        if sim.conquest_points < m.merchant_price and (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0) and sim.occupied_count >= m.patrol_unlock_min_occupied:
                            sim.patrol()
                        if sim.conquest_points < m.merchant_price:
                            continue
                    if (
                        tt == TILE_TRIAL
                        and m.track_trial_buffs
                        and m.trial_buff_id[nb] is not None
                        and t.trial_count >= m.max_trial_buffs_per_team
                    ):
                        continue
                    if nb not in hull_set and tt not in (TILE_CAMP, TILE_MERCHANT, TILE_BOSS, TILE_TRAINING):
                        continue
                    ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
                    if sim.food < unocc_f + ch:
                        continue
                    z_nbs.append(nb)

                if not z_nbs:
                    if comp_rem and (
                        (t.ap + m.daily_action_recovery) > m.max_action_storage
                        or t.ap >= m.max_action_storage - 2
                    ):
                        starving_teams.append(t)
                    continue

                # Never hide an adjacent Merchant/Camp behind sector boundary
                in_sec_nbs = [nb for nb in z_nbs if nb in eff_rem or ttypes[nb] in (TILE_MERCHANT, TILE_CAMP)]
                cand_nbs = in_sec_nbs if in_sec_nbs else z_nbs

                r_u, c_u = coords[u_pos]
                ld_r, ld_c = last_dir[tid]
                for nb in cand_nbs:
                    tt = ttypes[nb]
                    rdeg = sum(1 for x in adj[nb] if x in eff_rem)
                    rdeg_glob = sum(1 for x in adj[nb] if x in rem_hull)
                    ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
                    eff_nb = float(m.resolve_base_exp[nb]) / float(max(1, unocc_f + ch))

                    if tt == TILE_MERCHANT:
                        # 0-OTM adjacent Merchant recovery (post-patrol unlock): grab immediately!
                        sc = 5200.0 - float(rdeg_glob) * 15.0
                    elif tt == TILE_CAMP:
                        is_cut_c, _ = _is_cut_in_rem(m, nb, eff_rem) if nb in eff_rem else (False, 0)
                        sc = 4800.0 - (400.0 if is_cut_c else 0.0)
                    else:
                        # In-place 1..pocket_close_max tile dead-end pocket closure
                        pocket_sz = (
                            _small_rem_comp_size(nb, rem_hull, limit=pocket_close_max + 1)
                            if (pocket_close_max > 0 and nb in rem_hull)
                            else (pocket_close_max + 1)
                        )
                        if pocket_close_max > 0 and pocket_sz <= pocket_close_max:
                            sc = 3400.0 - float(pocket_sz) * 45.0 + float(6 - rdeg_glob) * 30.0 + eff_nb * 60.0
                        else:
                            is_cut, small_sz = _is_cut_in_rem(m, nb, eff_rem) if nb in eff_rem else (False, 0)
                            wall_contact = 6 - rdeg
                            r_v, c_v = coords[nb]
                            vr, vc = float(r_v - r_u), float(c_v - c_u)
                            v_norm = math.hypot(vr, vc)
                            mom = (vr * ld_r + vc * ld_c) / v_norm if (v_norm > 1e-6 and (ld_r != 0.0 or ld_c != 0.0)) else 0.0

                            u_rem_nbs = [x for x in adj[u_pos] if x in eff_rem and x != nb]
                            stranded_pen = 0.0
                            for ox in u_rem_nbs:
                                rem_d_ox = sum(1 for y in adj[ox] if y in eff_rem and y != nb)
                                if rem_d_ox == 0:
                                    stranded_pen += 340.0
                                elif rem_d_ox == 1:
                                    stranded_pen += 75.0

                            if rdeg == 0:
                                if tt in (TILE_BOSS, TILE_TRAINING):
                                    sc = 1520.0
                                else:
                                    sc = 140.0 + eff_nb * 50.0
                            else:
                                cut_pen = (3000.0 - min(small_sz, 20) * 60.0) if is_cut else 0.0
                                if is_cut and small_sz == 1:
                                    cut_pen = 850.0
                                wall_sc = float(wall_contact) * 65.0 + (45.0 if rdeg == 1 else 0.0)
                                exp_b = 180.0 if nb in expose_nbs else 0.0
                                sc = 1200.0 + wall_sc + exp_b + mom * 30.0 + eff_nb * 60.0 - cut_pen - stranded_pen

                    if nb in soft_protect_top and soft_protect_pen > 0.0:
                        sc -= soft_protect_pen
                    if t.ap >= m.max_action_storage - 2:
                        sc += 55.0
                    # Finish small remote islands briskly in early Stage 2 so the remote team
                    # grabs remote Camps + Merchants and portals back to main_c within 3-4 days!
                    if m.component_id[u_pos] != main_c and sim.day <= stage2_end + 8:
                        sc += 260.0
                    elif m.component_id[u_pos] == main_c:
                        sc += 40.0
                    if rng is not None:
                        sc += rng.uniform(-0.15, 0.15)
                    if best_zero_otm_move is None or sc > best_zero_otm_move[0]:
                        best_zero_otm_move = (sc, tid, nb)

            # AP Anti-Starvation Re-Anchor (when enabled via `starve_reanchor_cap > 0`)
            if starving_teams and starve_reanchor_cap > 0:
                starve_jump = _pick_reanchor_jump(
                    starving_teams, rem_hull, avoid_mask, res_wm, open_hwm, unocc_f, c_occ, max_steps_cap=starve_reanchor_cap
                )
                if starve_jump is not None:
                    _, sj_tid, sj_dst, sj_wf = starve_jump
                    if sim.step_walk(sj_tid, sj_dst, family=sj_wf) and sim.resolve_current_tile(sj_tid):
                        last_dir[sj_tid] = (0.0, 0.0)
                        if sj_dst not in (sectors.get(sj_tid) or set()):
                            _rebuild_sectors(rem_hull - {sj_dst})
                        progressed = True
                        continue

            if best_zero_otm_move is not None:
                _, pick_tid, pick_dst = best_zero_otm_move
                old_u = sim.teams[pick_tid].tile_idx
                if sim.step_walk(pick_tid, pick_dst, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(pick_tid):
                    r0, c0 = coords[old_u]
                    r1, c1 = coords[pick_dst]
                    dr, dc = float(r1 - r0), float(c1 - c0)
                    dn = math.hypot(dr, dc)
                    if dn > 1e-6:
                        last_dir[pick_tid] = (dr / dn, dc / dn)
                    progressed = True
                    continue

            # 4. Strict Low-OTM Re-Anchor when no team has a 0-OTM move
            best_jump = _pick_reanchor_jump(
                unbuf_teams, rem_hull, avoid_mask, res_wm, open_hwm, unocc_f, c_occ
            )

            # Endgame-only 0-OTM Realized-Efficiency Dominance: ONLY after all Watchtowers & HWM
            # targets are cleared and no Lv4+ remains in `rem_hull`, prefer a 0-OTM adjacent Lv3+
            # over a >= 6-step (>=48 OTM) lone-tile jump!
            if (
                best_jump is not None
                and not open_wm
                and not open_sup
                and not open_hwm
                and sim.day >= m.season_days - 8
            ):
                _, bj_tid, bj_dst, bj_wf = best_jump
                bj_tt = ttypes[bj_dst]
                if (
                    bj_wf != "CONTINUOUS_EXPANSION"
                    and bj_tt == TILE_BATTLE
                    and bj_dst not in top_ord
                    and sum(1 for x in adj[bj_dst] if x in rem_hull) == 0
                ):
                    bj_walks = sim.reachable_walk_moves(bj_tid)
                    bj_wc = bj_walks[bj_dst][0] if bj_dst in bj_walks else (unocc_f + 10 * c_occ)
                    bj_otm = max(0, bj_wc - unocc_f)
                    if bj_otm >= 6 * c_occ:
                        bj_ch = m.challenge_food(bj_dst, has_bagua=sim.has_bagua, has_supply=False)
                        bj_real_eff = float(m.resolve_base_exp[bj_dst]) / float(max(1, bj_wc + bj_ch))
                        best_alt_z: tuple[float, int, int] | None = None
                        for ta in unbuf_teams:
                            if ta.ap <= 0 or not ((sim.occupied_mask >> ta.tile_idx) & 1):
                                continue
                            for nb_a in adj[ta.tile_idx]:
                                tt_a = ttypes[nb_a]
                                if tt_a != TILE_BATTLE or not _tile_actionable(sim, nb_a) or not _team_can_admit(m, ta, nb_a) or ((avoid_mask >> nb_a) & 1):
                                    continue
                                ch_a = m.challenge_food(nb_a, has_bagua=sim.has_bagua, has_supply=False)
                                if sim.food < unocc_f + ch_a:
                                    continue
                                eff_a = float(m.resolve_base_exp[nb_a]) / float(max(1, unocc_f + ch_a))
                                if eff_a >= f_shadow * 0.99 and eff_a > bj_real_eff + 0.03:
                                    if best_alt_z is None or eff_a > best_alt_z[0]:
                                        best_alt_z = (eff_a, ta.team_id, nb_a)
                        if best_alt_z is not None:
                            best_jump = (9999.0, best_alt_z[1], best_alt_z[2], "CONTINUOUS_EXPANSION")

            if best_jump is None:
                for uw in (*open_hwm, *open_wm, *open_sup):
                    if uw in bridged_sp or any((sim.occupied_mask >> nb) & 1 for nb in adj[uw]):
                        continue
                    bridged_sp.add(uw)
                    for nb in adj[uw]:
                        if ttypes[nb] not in (TILE_BARRIER, TILE_PORTAL):
                            hull_set.add(nb)
                for fb_cap in (16, 48):
                    if best_jump is not None:
                        break
                    for t in unbuf_teams:
                        tid = t.team_id
                        if t.ap <= 0 or sim.food < unocc_f:
                            continue
                        walks_f = sim.reachable_walk_moves(tid)
                        for dest, (wc, wf) in walks_f.items():
                            tt = ttypes[dest]
                            if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, dest) or not _team_can_admit(m, t, dest) or ((avoid_mask >> dest) & 1):
                                continue
                            if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                continue
                            if (
                                tt == TILE_TRIAL
                                and m.track_trial_buffs
                                and m.trial_buff_id[dest] is not None
                                and t.trial_count >= m.max_trial_buffs_per_team
                            ):
                                continue
                            ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                            if sim.food < wc + ch:
                                continue
                            otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                            if otm_c > fb_cap * c_occ:
                                continue
                            eff_f = float(m.resolve_base_exp[dest]) / float(max(1, wc + ch))
                            sc_f = eff_f * 200.0 - float(otm_c) * 4.5 + (60.0 if dest in pruned_core else 0.0)
                            if best_jump is None or sc_f > best_jump[0]:
                                best_jump = (sc_f, tid, dest, wf)

            if best_jump is not None:
                _, j_tid, j_dst, j_wf = best_jump
                used_scr = False
                if sim.scrolls > 0 and not open_hwm and j_wf != "CONTINUOUS_EXPANSION":
                    walks_chk = sim.reachable_walk_moves(j_tid)
                    if j_dst in walks_chk and walks_chk[j_dst][0] >= unocc_f + 8 * c_occ:
                        _, fl_chk = sim.reachable_moves_combined(j_tid)
                        ch_j = 0 if ttypes[j_dst] in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(j_dst, has_bagua=sim.has_bagua, has_supply=False)
                        if j_dst in fl_chk and sim.food >= ch_j and sim.step_scroll(j_tid, j_dst) and sim.resolve_current_tile(j_tid):
                            used_scr = True
                            progressed = True
                if not used_scr:
                    if sim.step_walk(j_tid, j_dst, family=j_wf) and sim.resolve_current_tile(j_tid):
                        last_dir[j_tid] = (0.0, 0.0)
                        if j_dst not in (sectors.get(j_tid) or set()):
                            _rebuild_sectors(rem_hull - {j_dst})
                        progressed = True
                        continue
                if used_scr:
                    last_dir[j_tid] = (0.0, 0.0)
                    if j_dst not in (sectors.get(j_tid) or set()):
                        _rebuild_sectors(rem_hull - {j_dst})
                    continue

        if sim.day >= m.season_days and sim.food >= min(m.move_unoccupied_food, m.bagua_move_unoccupied_food):
            _harvest_endgame(sim)
            break
        _close_day(sim)

    if not sim.season_over:
        _harvest_endgame(sim)
    if not sim.season_over:
        sim.close_season()


# ---------------------------------------------------------------------------
# Public Layer-3 Entry Points for Isolated Plugins
# ---------------------------------------------------------------------------


def build_portal_bounce_wm_sync_route(
    sim: FastSim,
    gene: PriorGene,
    *,
    rng: random.Random | None = None,
    tag: str = "prior:portal_bounce_wm_sync",
    deadline: float | None = None,
) -> RouteCandidate:
    """Complete Mechanism 1 builder: Portal-Bounce WM-Sync + Stage 2 Sector Snake or Solid Hull."""
    m = sim.model
    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    f_sh = compute_fractional_food_shadow(m, use_bagua=True) + float(gene.food_shadow_offset)
    defer_f = float(_gene_extra(gene, "tower_defer_frac", 0.55))
    slack_f = float(_gene_extra(gene, "budget_slack", 0.976))
    peel_r = float(_gene_extra(gene, "low_eff_cutoff_ratio", 0.955))
    s2_mode = int(round(_gene_extra(gene, "stage2_mode", 0.0)))
    max_wt_o = max(1, int(round(_gene_extra(gene, "max_wt_pop_otm", 4.0))))
    smooth_w = float(_gene_extra(gene, "hull_smooth_w", 0.005))
    tooth_w = float(_gene_extra(gene, "hull_tooth_w", 0.004))
    pk_max = max(0, int(round(_gene_extra(gene, "pocket_close_max", 2.0))))
    st_cap = max(0, int(round(_gene_extra(gene, "starve_reanchor_cap", 0.0))))
    min_sync_otm = bool(_gene_extra(gene, "prefer_min_sync_otm", 0.0) >= 0.5)

    topo = discover_portal_bounce_wm_sync(
        m, wm_thresh=max(1, wm_thresh), prefer_min_sync_otm=min_sync_otm
    )
    if topo is not None:
        _run_portal_bounce_wm_sync_stage1(sim, topo, f_sh, wm_thresh=wm_thresh, rng=rng, deadline=deadline)
        if not sim.season_over:
            _drain_wm_and_rebalance_remote(sim, topo, wm_thresh=wm_thresh)
    elif m.purchase_exp > 0 and sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

    if not sim.season_over:
        if s2_mode == 1:
            _run_solid_hull_tour(
                sim,
                gene,
                f_sh,
                tower_defer_frac=defer_f,
                peel_ratio=peel_r,
                hull_cohesion=float(_gene_extra(gene, "hull_cohesion", 18.0)),
                rng=rng,
                deadline=deadline,
            )
        else:
            run_monotone_sector_snake_stage2(
                sim,
                f_sh,
                wm_thresh=wm_thresh,
                tower_defer_frac=defer_f,
                peel_ratio=peel_r,
                budget_slack=slack_f,
                max_wt_pop_otm=max_wt_o,
                smooth_w=smooth_w,
                tooth_w=tooth_w,
                pocket_close_max=pk_max,
                starve_reanchor_cap=st_cap,
                rng=rng,
                deadline=deadline,
            )
    if not sim.season_over:
        _harvest_endgame(sim)
    if not sim.season_over:
        sim.close_season()
    return sim.to_candidate(tag=tag)


def build_monotone_sector_snake_route(
    sim: FastSim,
    gene: PriorGene,
    *,
    rng: random.Random | None = None,
    tag: str = "prior:monotone_sector_snake",
    deadline: float | None = None,
) -> RouteCandidate:
    """Complete Mechanism 2 builder: Multi-Topology Steiner Stage 1 + Monotone Sector-Snake Stage 2."""
    m = sim.model
    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    f_sh = compute_fractional_food_shadow(m, use_bagua=True) + float(gene.food_shadow_offset)
    s_mode = int(round(_gene_extra(gene, "steiner_mode", 2.0)))
    c_cap = float(_gene_extra(gene, "camp_branch_cap", 840.0))
    exp_w = float(_gene_extra(gene, "steiner_exp_w", 0.45))
    lv_p = float(_gene_extra(gene, "steiner_lv_pen", 38.0))
    r0 = int(gene.buy_delay_steps)
    r1 = int(round(_gene_extra(gene, "relay_steps_t1", 6.0)))
    g_sw = bool(_gene_extra(gene, "grab_start_swift", 1.0) >= 0.5)
    defer_f = float(_gene_extra(gene, "tower_defer_frac", 0.56))
    slack_f = float(_gene_extra(gene, "budget_slack", 0.976))
    peel_r = float(_gene_extra(gene, "low_eff_cutoff_ratio", 0.955))
    max_wt_o = max(1, int(round(_gene_extra(gene, "max_wt_pop_otm", 4.0))))
    smooth_w = float(_gene_extra(gene, "hull_smooth_w", 0.0))
    tooth_w = float(_gene_extra(gene, "hull_tooth_w", 0.0))
    pk_max = max(0, int(round(_gene_extra(gene, "pocket_close_max", 0.0))))
    st_cap = max(0, int(round(_gene_extra(gene, "starve_reanchor_cap", 0.0))))

    res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False)
    wt_hold = sum(
        1 << w
        for w in m.watchtower_indices
        if m.watchtower_by_idx[w].buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SUPPLY)
    )
    req_bg: list[int] = []
    for b_bit in m.bagua_badge_bits_by_id.values():
        cs = [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit and _tile_actionable(sim, u)]
        if cs:
            req_bg.append(min(cs, key=lambda u: int(m.portal_dist[m.start_idx, u])))

    stage1_end = int(m.camp_stages[0].day_end) if m.camp_stages else 14
    if req_bg:
        full_t, brs = _build_pre_bagua_plan(
            sim,
            req_bg,
            list(m.camp_indices),
            reserved_mask=res_wm | wt_hold,
            camp_branch_cap=c_cap,
            f_shadow=f_sh,
            steiner_mode=s_mode,
            exp_weight=exp_w,
            lv_pen=lv_p,
            prefer_swift=g_sw,
            rng=rng,
        )
        _execute_pre_bagua_opening(
            sim,
            full_t,
            brs,
            relay_steps_t0=r0,
            relay_steps_t1=r1,
            hold_mask=res_wm | wt_hold,
            max_day=min(max(stage1_end + 8, 22), max(1, m.season_days - 6)),
            shared_trunk=(s_mode in (1, 2)),
            wm_thresh=wm_thresh,
            grab_start_swift=g_sw,
            rng=rng,
            deadline=deadline,
        )
    elif m.purchase_exp > 0 and sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

    if not sim.season_over:
        run_monotone_sector_snake_stage2(
            sim,
            f_sh,
            wm_thresh=wm_thresh,
            tower_defer_frac=defer_f,
            peel_ratio=peel_r,
            budget_slack=slack_f,
            max_wt_pop_otm=max_wt_o,
            smooth_w=smooth_w,
            tooth_w=tooth_w,
            pocket_close_max=pk_max,
            starve_reanchor_cap=st_cap,
            rng=rng,
            deadline=deadline,
        )
    if not sim.season_over:
        _harvest_endgame(sim)
    if not sim.season_over:
        sim.close_season()
    return sim.to_candidate(tag=tag)
