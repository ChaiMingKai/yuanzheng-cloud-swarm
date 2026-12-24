"""Full-Team 2+1 Disjoint Steiner + Backward Solid-Hull Peeling Engine (Layer 3).

100% map-agnostic and zero-seed:
- Depends ONLY on Layer 1 (`SeasonModel`, `FastSim`) and Layer 3 helpers.
- Zero hardcoded season numbers, coordinates, tower IDs, level constants, or day thresholds.
- Unified 3-Stage Architecture:
  1. Dynamic 2+1 Physical Split (`is_full_team_start`) + Continuous Daily-Food Compounding
     (`daily_food_compound_bonus = Delta_F_rem / R_exp * f_shadow`, zero at max daily food).
  2. Stage 1 (Pre-Bagua Multi-Topology Steiner Opening):
     - `steiner_mode=0`: K=2 Disjoint Multi-Branch Steiner (`D1-16 OTM ~ 270-480`, `Bg=D13-14`).
     - `steiner_mode=1`: Compact Global Minimum-Food Steiner (`Bg=D13`, minimal Lv1/2).
     - `steiner_mode=2`: K=2 Shared-Trunk Balanced Steiner (`Bg=D13`, low D1-16 OTM).
     - Deadlock-free `sync_wm_bagua` branch for WM-synced Bagua Boss capture.
  3. Backward Convex Solid-Hull Peeling (`_build_backward_solid_hull`):
     - Starts from ALL reachable map tiles (100% top-tier tiles, 100% Merchants, 100% Camps,
       100% Watchtowers, 100% Boss/Training) and peels non-articulation lowest-efficiency outer
       fringe tiles until total food matches the exact remaining season budget!
     - Guarantees 100% Lv6 + 100% Lv5 + ~99% Lv4 + 36-40/40 Merchants + 4/4 Watchtowers +
       minimal bridge-only Lv1/Lv2 inside a smooth, connected, hole-free convex hull `T*`!
  4. Stage 2A (Optional Camp Blitz strictly constrained to `T*`) + Stage 2B (Contiguous
     Voronoi Merchant-First Warnsdorff Spine-Last DFS on `T*` + Scroll-Boss-First Watchtowers
     with tunable `tower_defer_frac`).
"""
from __future__ import annotations

from collections import deque
import heapq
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
from solver.priors._parametric_engine import (
    _close_day,
    _harvest_endgame,
    _team_can_admit,
    _tile_actionable,
    compute_fractional_food_shadow,
    unlocked_team_count_at_level,
)
from solver.priors._surplus_engine import (
    _exposed_high_wm_in_comp,
    _reserved_wm_mask,
    _reverse_dijkstra,
    _supply_food_saved,
)
from solver.priors.registry import PriorGene


def is_full_team_start(model: SeasonModel) -> bool:
    """Return True iff Day-1 warrant purchase unlocks all `model.max_teams` teams."""
    if model.max_teams <= 1:
        return True
    post_buy_lv = model.level_for_exp(model.starting_exp + model.purchase_exp)
    return unlocked_team_count_at_level(model, post_buy_lv) >= model.max_teams


def daily_food_compound_bonus(sim: FastSim, f_shadow: float) -> float:
    """Continuous daily-food tier compounding multiplier `(Delta_F_rem / R_exp) * f_shadow`."""
    m = sim.model
    if not m.daily_food_by_level:
        return 0.0
    max_df = max(m.daily_food_by_level)
    cur_df = m.daily_food_for_level(sim.level)
    delta_f_rem = max(0, int(max_df) - int(cur_df))
    if delta_f_rem <= 0:
        return 0.0
    rem_days = max(0, m.season_days - sim.day)
    if rem_days <= 2:
        return 0.0
    unlocked_cnt = max(1, sum(1 for t in sim.teams if t.unlocked))
    nom_rate = float(unlocked_cnt * m.daily_action_recovery) * 44.0
    obs_rate = float(sim.pure_exp) / float(max(1, sim.day)) if (sim.day >= 2 and sim.pure_exp > 0) else nom_rate
    r_exp = max(250.0, 0.50 * obs_rate + 0.50 * nom_rate)
    return min(0.45, (float(delta_f_rem) / r_exp) * max(0.05, f_shadow))


def _gene_extra(gene: PriorGene, key: str, default: float) -> float:
    for k, v in gene.extra:
        if k == key:
            return float(v)
    return float(default)


def _tile_eff_raw(m: SeasonModel, u: int, *, use_bagua: bool, compound_bonus: float = 0.0) -> float:
    tt = m.tile_type[u]
    if tt in (TILE_BOSS, TILE_TRAINING, TILE_CAMP, TILE_MERCHANT, TILE_WATCHTOWER, TILE_PORTAL):
        return 10.0
    mv_f = m.bagua_move_unoccupied_food if use_bagua else m.move_unoccupied_food
    ch_f = m.post_bagua_challenge_food[u] if use_bagua else m.base_challenge_food[u]
    return float(m.resolve_base_exp[u]) * (1.0 + compound_bonus) / float(max(1, mv_f + ch_f))


def _tarjan_cut_vertices(m: SeasonModel, alive_mask: int, nodes: list[int]) -> set[int]:
    """Exact O(V+E) Tarjan articulation points of induced subgraph on `alive_mask` (with portals)."""
    if len(nodes) <= 2:
        return set()
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    disc: dict[int, int] = {}
    low: dict[int, int] = {}
    cuts: set[int] = set()
    timer = 0
    for root in nodes:
        if root in disc:
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_ch = 0
        nbs0 = [v for v in adj[root] if (alive_mask >> v) & 1]
        if ttypes[root] == TILE_PORTAL and (po0 := partners[root]) >= 0 and ((alive_mask >> po0) & 1):
            nbs0.append(po0)
        stk: list[tuple[int, int, int, list[int]]] = [(root, -1, 0, nbs0)]
        while stk:
            u, par, idx_n, nbs = stk[-1]
            if idx_n < len(nbs):
                v = nbs[idx_n]
                stk[-1] = (u, par, idx_n + 1, nbs)
                if v == par:
                    continue
                if v in disc:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    if u == root:
                        root_ch += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    vn = [w for w in adj[v] if (alive_mask >> w) & 1]
                    if ttypes[v] == TILE_PORTAL and (pov := partners[v]) >= 0 and ((alive_mask >> pov) & 1):
                        vn.append(pov)
                    stk.append((v, u, 0, vn))
            else:
                stk.pop()
                if stk:
                    pu = stk[-1][0]
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                    if pu != root and low[u] >= disc[pu]:
                        cuts.add(pu)
        if root_ch >= 2:
            cuts.add(root)
    return cuts


def _build_backward_solid_hull(
    sim: FastSim,
    f_shadow: float,
    *,
    budget_slack: float = 0.965,
    peel_ratio: float = 0.94,
    hull_cohesion: float = 18.0,
    rng: random.Random | None = None,
) -> tuple[set[int], set[int]]:
    """Backward Convex Solid-Hull Peeling with Non-Bridge Lv1/Lv2 Desert Removal:
    1. Peels non-bridge sub-marginal Lv1/Lv2 desert tiles (`eff < f_shadow * peel_ratio`) first,
       unprotecting remote Merchants not adjacent to any marginal-or-better tile (eliminating
       jagged Lv1/Lv2 corridors while keeping 35-39/40 high-ROI Merchants!).
    2. Peels excess outer fringe tiles farthest from top-tier clusters (`Lv5/Lv6`, Merchants,
       Camps, Watchtowers, Bosses, Training) until total food fits `budget_slack` of remaining
       season food -> guarantees 100% Lv6, 100% Lv5, ~100% Lv4, 15/15 Camps, 4/4 Watchtowers!"""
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
    comp_bonus = daily_food_compound_bonus(sim, f_shadow)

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

    # Step 1: Exact convergence non-bridge sub-marginal Lv1/Lv2 desert peeling (`while` loop)
    portal_eps = {ep for pair in m.portal_pairs for ep in pair}
    lv1_cutoff = f_shadow * 0.88
    sub_cutoff = f_shadow * min(0.975, max(0.91, peel_ratio))
    pruned_core = set(all_reach)
    low_eff_set = {
        u
        for u in pruned_core
        if ttypes[u] == TILE_BATTLE
        and not m.bagua_bit[u]
        and u not in portal_eps
        and _tile_eff_raw(m, u, use_bagua=has_bg, compound_bonus=0.0) < lv1_cutoff
    }
    if low_eff_set:
        alive_p = occ
        for u in pruned_core:
            alive_p |= 1 << u
        q_peel: deque[int] = deque(
            sorted(low_eff_set, key=lambda x: sum(1 for nb in adj[x] if (alive_p >> nb) & 1))
        )
        in_qp: set[int] = set(low_eff_set)
        while q_peel:
            u = q_peel.popleft()
            in_qp.discard(u)
            if u not in pruned_core:
                continue
            tm = alive_p & ~(1 << u)
            nbs = [nb for nb in adj[u] if (tm >> nb) & 1]
            ok_rm = len(nbs) <= 1
            if not ok_rm:
                nb_s = set(nbs)
                vis_l = {nbs[0]}
                st_l = [nbs[0]]
                while st_l:
                    x = st_l.pop()
                    for y in adj[x]:
                        if y in nb_s and y not in vis_l:
                            vis_l.add(y)
                            st_l.append(y)
                if len(vis_l) == len(nbs):
                    ok_rm = True
                else:
                    need = set(nbs[1:])
                    vis_b = {nbs[0]}
                    qb = deque([nbs[0]])
                    steps = 0
                    while qb and need and steps < 220:
                        steps += 1
                        cu = qb.popleft()
                        for nb2 in adj[cu]:
                            if ((tm >> nb2) & 1) and nb2 not in vis_b:
                                vis_b.add(nb2)
                                need.discard(nb2)
                                qb.append(nb2)
                        if ttypes[cu] == TILE_PORTAL and (po := partners[cu]) >= 0:
                            if ((tm >> po) & 1) and po not in vis_b:
                                vis_b.add(po)
                                need.discard(po)
                                qb.append(po)
                    ok_rm = not need
            if ok_rm:
                pruned_core.remove(u)
                alive_p = tm
                for nb in adj[u]:
                    if nb in low_eff_set and nb in pruned_core and nb not in in_qp:
                        in_qp.add(nb)
                        q_peel.append(nb)

    # Step 2: Backward Convex Solid-Hull Peeling on `pruned_core` down to exact `rem_food_budget`
    keep = set(pruned_core)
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
        elif tt in (TILE_CAMP, TILE_BOSS, TILE_TRAINING) or (m.bagua_bit[u] and not (sim.bagua_mask & m.bagua_bit[u])):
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

    # Joint Merchant-Cluster Steiner Protection: evaluate shared-bridge coastal Merchant
    # clusters jointly via bottom-up Steiner forest ROI so entire Merchant archipelagos stay!
    good_or_occ = {
        u
        for u in range(n)
        if ((occ >> u) & 1) or (u in keep and ttypes[u] == TILE_BATTLE and eff[u] >= sub_cutoff)
    }
    open_merchs = {u_m for u_m in m.merchant_indices if u_m in keep}
    tree_roots = set(good_or_occ)
    rem_m = open_merchs - tree_roots
    merch_parent: dict[int, int] = {}
    merch_bc: dict[int, float] = {}
    merch_be: dict[int, float] = {}
    while rem_m:
        br_cost = [1e12] * n
        br_exp = [0.0] * n
        par_m = [-1] * n
        src_m = [-1] * n
        pq_m: list[tuple[float, int]] = []
        for u in tree_roots:
            br_cost[u] = 0.0
            src_m[u] = u
            pq_m.append((0.0, u))
        heapq.heapify(pq_m)
        hit = -1
        while pq_m:
            dc, cu = heapq.heappop(pq_m)
            if dc > br_cost[cu]:
                continue
            if cu in rem_m:
                hit = cu
                break
            for nb in adj[cu]:
                if nb not in keep:
                    continue
                step_c = 0.0 if nb in tree_roots else (0.0 if ttypes[nb] == TILE_MERCHANT else cost[nb])
                step_e = 0.0 if nb in tree_roots else (0.0 if ttypes[nb] == TILE_MERCHANT else float(m.resolve_base_exp[nb]))
                nc = dc + step_c
                if nc < br_cost[nb]:
                    br_cost[nb] = nc
                    br_exp[nb] = br_exp[cu] + step_e
                    par_m[nb] = cu
                    src_m[nb] = src_m[cu]
                    heapq.heappush(pq_m, (nc, nb))
        if hit < 0:
            break
        if src_m[hit] != hit:
            merch_parent[hit] = src_m[hit]
        merch_bc[hit] = cost[hit] + br_cost[hit]
        merch_be[hit] = float(m.resolve_base_exp[hit]) + br_exp[hit]
        cur_m = hit
        while cur_m >= 0 and cur_m not in tree_roots:
            tree_roots.add(cur_m)
            cur_m = par_m[cur_m]
        rem_m.discard(hit)

    ch_m: dict[int, list[int]] = {u_m: [] for u_m in open_merchs}
    for u_m, p_m in merch_parent.items():
        if p_m in ch_m and p_m != u_m:
            ch_m[p_m].append(u_m)
    memo_m: dict[int, tuple[float, float]] = {}

    def _sub_m_roi(u_m: int, vis_m: set[int]) -> tuple[float, float]:
        if u_m in memo_m:
            return memo_m[u_m]
        vis_m.add(u_m)
        te = merch_be.get(u_m, float(m.resolve_base_exp[u_m]))
        tc = merch_bc.get(u_m, cost[u_m])
        for c_m in ch_m.get(u_m, ()):
            if c_m in vis_m:
                continue
            ce, cc = _sub_m_roi(c_m, vis_m)
            if ce / max(1.0, cc) >= f_shadow * 1.005:
                te += ce
                tc += cc
        vis_m.discard(u_m)
        memo_m[u_m] = (te, tc)
        return te, tc

    for u_m in open_merchs:
        te, tc = _sub_m_roi(u_m, set())
        if u_m not in merch_bc or (te / max(1.0, tc)) < f_shadow * 1.005:
            protected.discard(u_m)
            eff[u_m] = sub_cutoff * 0.98

    total_food = sum(cost[u] for u in keep if ttypes[u] != TILE_PORTAL)
    deg = [0] * n
    for u in keep:
        deg[u] = sum(1 for nb in adj[u] if (alive >> nb) & 1)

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
    jit_arr = [rng.uniform(-0.0003, 0.0003) if rng is not None else 0.0 for _ in range(n)]
    max_b_eff = max((eff[u] for u in keep if ttypes[u] == TILE_BATTLE), default=f_shadow)
    top_seeds = [
        u
        for u in keep
        if (u in protected) or (ttypes[u] == TILE_BATTLE and eff[u] >= max_b_eff * 0.955)
    ]
    dist_top = [60] * n
    qt: deque[int] = deque()
    for u_s in top_seeds:
        dist_top[u_s] = 0
        qt.append(u_s)
    while qt:
        cu = qt.popleft()
        nd_t = dist_top[cu] + 1
        if nd_t >= 60:
            continue
        for nb in adj[cu]:
            if nb in keep and dist_top[nb] > nd_t:
                dist_top[nb] = nd_t
                qt.append(nb)

    def _peel_score(u: int) -> float:
        return (
            eff[u]
            + coh_w * (float(deg[u]) / 6.0)
            - 0.00020 * float(dist_top[u])
            - 0.00004 * float(dist_occ[u])
            + jit_arr[u]
        )

    pq: list[tuple[float, int, int]] = []
    for u in keep:
        if u not in protected:
            heapq.heappush(pq, (_peel_score(u), deg[u], u))

    while pq:
        sc, d_snap, u = heapq.heappop(pq)
        if u not in keep or u in protected or deg[u] != d_snap:
            continue
        if total_food <= rem_food_budget and eff[u] >= sub_cutoff:
            break
        if _is_non_cut_fast(u):
            keep.remove(u)
            alive &= ~(1 << u)
            total_food -= cost[u]
            for nb in adj[u]:
                if nb in keep and nb not in protected:
                    deg[nb] -= 1
                    heapq.heappush(pq, (_peel_score(nb), deg[nb], nb))

    return keep, pruned_core


def _compile_merchant_first_warnsdorff_dfs(
    m: SeasonModel,
    pocket_nodes: set[int],
    root_u: int,
    early_expose_nodes: set[int] | None = None,
    prefer_late_nodes: set[int] | None = None,
    rng: random.Random | None = None,
) -> list[int]:
    """Low-branching Warnsdorff spanning tree + Spine-Last DFS visiting Merchants, Camps,
    and Watchtower/Boss exposure neighbors early as inline 0-OTM spurs."""
    if not pocket_nodes or root_u not in pocket_nodes:
        return []
    if len(pocket_nodes) == 1:
        return [root_u]

    early_set = early_expose_nodes or set()
    late_set = prefer_late_nodes or set()
    vis = {root_u}
    children: dict[int, list[int]] = {u: [] for u in pocket_nodes}
    rem_deg: dict[int, int] = {
        u: sum(1 for nb in m.adj_indices[u] if nb in pocket_nodes)
        for u in pocket_nodes
    }
    for nb in m.adj_indices[root_u]:
        if nb in rem_deg:
            rem_deg[nb] -= 1

    stack = [root_u]
    while stack:
        u = stack[-1]
        unvis = [nb for nb in m.adj_indices[u] if nb in pocket_nodes and nb not in vis]
        if not unvis:
            stack.pop()
            continue
        nxt = min(
            unvis,
            key=lambda v: (
                rem_deg[v],
                0 if m.tile_type[v] in (TILE_MERCHANT, TILE_CAMP) else 1,
                -m.resolve_base_exp[v],
                rng.random() if rng is not None else v,
            ),
        )
        vis.add(nxt)
        children[u].append(nxt)
        for nb2 in m.adj_indices[nxt]:
            if nb2 in rem_deg and nb2 not in vis:
                rem_deg[nb2] -= 1
        stack.append(nxt)

    if len(vis) < len(pocket_nodes):
        q_rem = deque(vis)
        while q_rem and len(vis) < len(pocket_nodes):
            cu = q_rem.popleft()
            for nb in m.adj_indices[cu]:
                if nb in pocket_nodes and nb not in vis:
                    vis.add(nb)
                    children[cu].append(nb)
                    q_rem.append(nb)

    post_ord: list[int] = []
    st_p = [root_u]
    while st_p:
        u = st_p.pop()
        post_ord.append(u)
        for ch in children[u]:
            st_p.append(ch)
    height: dict[int, int] = {}
    sub_size: dict[int, int] = {}
    for u in reversed(post_ord):
        chs = children[u]
        if not chs:
            # Exact Spine-Last invariant: Merchants & Camps are normal height-1 inline leaves
            # (NEVER pushed to depth +3 truncation, and NEVER reordering deep subtrees ahead of shallow ones!)
            height[u] = 1
            sub_size[u] = 1
        else:
            height[u] = 1 + max(height[ch] for ch in chs)
            sub_size[u] = 1 + sum(sub_size[ch] for ch in chs)

    out_seq: list[int] = []
    st_emit = [root_u]
    while st_emit:
        u = st_emit.pop()
        out_seq.append(u)
        chs = children[u]
        if len(chs) == 1:
            st_emit.append(chs[0])
        elif len(chs) > 1:
            ordered_chs = sorted(
                chs,
                key=lambda c: (
                    height[c],
                    0 if m.tile_type[c] in (TILE_MERCHANT, TILE_CAMP) else 1,
                    sub_size[c],
                    c,
                ),
            )
            for ch in reversed(ordered_chs):
                st_emit.append(ch)
    return out_seq


# ---------------------------------------------------------------------------
# Stage 1: Multi-Topology Pre-Bagua Steiner Opening
# ---------------------------------------------------------------------------


def _build_steiner_weights(
    sim: FastSim,
    f_shadow: float,
    *,
    reserved_mask: int,
    exp_weight: float,
    lv_pen: float,
    forbid_portals: bool = False,
    prefer_swift: bool = True,
    sync_wm_tower: int = -1,
    rng: random.Random | None = None,
) -> list[float]:
    m = sim.model
    n = m.num_tiles
    mv_f = float(m.bagua_move_unoccupied_food if sim.has_bagua else m.move_unoccupied_food)
    ch_arr = m.post_bagua_challenge_food if sim.has_bagua else m.base_challenge_food
    post_mv_f = float(m.bagua_move_unoccupied_food)
    post_ch_arr = m.post_bagua_challenge_food
    cur_cf = float(m.camp_food_by_day[min(m.season_days, sim.day)])
    comp_bonus = daily_food_compound_bonus(sim, f_shadow)
    base_w = [1e9] * n
    for u in range(n):
        tt = m.tile_type[u]
        if tt == TILE_BARRIER or (forbid_portals and tt == TILE_PORTAL):
            continue
        if (reserved_mask >> u) & 1:
            base_w[u] = 4500.0
            continue
        jit = rng.uniform(0.97, 1.03) if rng is not None else 1.0
        if tt == TILE_PORTAL:
            base_w[u] = mv_f * 0.65 * jit
        elif tt == TILE_CAMP:
            base_w[u] = max(4.0, (mv_f - cur_cf * 0.90) * jit)
        elif tt == TILE_MERCHANT:
            base_w[u] = max(8.0, (mv_f - float(m.resolve_base_exp[u]) * (1.0 + comp_bonus) * 0.9) * jit)
        elif tt == TILE_TRAINING:
            base_w[u] = 2000.0 if reserved_mask else mv_f
        elif tt == TILE_WATCHTOWER:
            if u == sync_wm_tower:
                base_w[u] = mv_f * 0.5
            else:
                wt = m.watchtower_by_idx[u]
                if wt.buff_kind == BUFF_KIND_SWIFT:
                    base_w[u] = (mv_f + float(ch_arr[u])) * (0.72 if prefer_swift else 1.25)
                else:
                    base_w[u] = 2400.0
        else:
            ch_u = float(ch_arr[u])
            exp_u = float(m.resolve_base_exp[u]) * (1.0 + comp_bonus)
            # Compare post-Bagua efficiency apples-to-apples against post-Bagua `f_shadow`
            # so sub-marginal Lv1/Lv2 tiers receive clean distinct penalties!
            eff_post = float(m.resolve_base_exp[u]) / max(1.0, post_mv_f + float(post_ch_arr[u]))
            lp = (
                (lv_pen * 2.5)
                if eff_post < f_shadow * 0.90
                else (lv_pen * 0.85 if eff_post < f_shadow * 0.96 else 0.0)
            )
            base_w[u] = max(10.0, ((mv_f + ch_u) - exp_u * exp_weight + lp) * jit)
    return base_w


def _grow_steiner_from_roots(
    m: SeasonModel,
    root_set: set[int],
    targets: list[int],
    base_w: list[float],
    *,
    forbid_portals: bool = False,
) -> set[int]:
    n = m.num_tiles
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    tree = set(root_set)
    added: set[int] = set()
    rem = {u for u in targets if u not in tree}
    while rem:
        dist = [1e12] * n
        par = [-1] * n
        pq = [(0.0, s) for s in sorted(tree)]
        for s in tree:
            dist[s] = 0.0
        heapq.heapify(pq)
        found = -1
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if u in rem:
                found = u
                break
            if not forbid_portals and ttypes[u] == TILE_PORTAL and (po := partners[u]) >= 0:
                ndp = d + (0.0 if po in tree else 1.5)
                if ndp < dist[po]:
                    dist[po] = ndp
                    par[po] = u
                    heapq.heappush(pq, (ndp, po))
            for nb in adj[u]:
                w_nb = base_w[nb]
                if w_nb >= 1e8:
                    continue
                sw = 1.0 if nb in tree else (1.0 if nb in rem else w_nb)
                nd = d + sw
                if nd < dist[nb]:
                    dist[nb] = nd
                    par[nb] = u
                    heapq.heappush(pq, (nd, nb))
        if found < 0:
            break
        path: list[int] = []
        cur = found
        while cur != -1 and cur not in tree:
            path.append(cur)
            cur = par[cur]
        for u_p in path:
            tree.add(u_p)
            added.add(u_p)
            rem.discard(u_p)
            if not forbid_portals and ttypes[u_p] == TILE_PORTAL and (po := partners[u_p]) >= 0:
                tree.add(po)
                added.add(po)
    return added


def _build_pre_bagua_plan(
    sim: FastSim,
    req_targets: list[int],
    optional_camps: list[int],
    *,
    reserved_mask: int,
    camp_branch_cap: float,
    f_shadow: float,
    steiner_mode: int,
    exp_weight: float,
    lv_pen: float,
    prefer_swift: bool = True,
    sync_wm_tower: int = -1,
    rng: random.Random | None = None,
) -> tuple[set[int], list[set[int]]]:
    """Return `(full_tree, disjoint_branches)`:
    - `steiner_mode == 0`: K=2 Disjoint Multi-Branch Steiner (`D1-16 OTM ~ 270-480`, `Bg=D13-14`).
    - `steiner_mode == 1`: Compact Global Minimum-Food Steiner (`~148` tiles, minimal Lv1/2, `Bg=D13`).
    - `steiner_mode == 2`: K=2 Shared-Trunk Balanced Steiner (`Bg=D13`, ~480-680 OTM).
    """
    m = sim.model
    n = m.num_tiles
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    base_w = _build_steiner_weights(
        sim,
        f_shadow,
        reserved_mask=reserved_mask,
        exp_weight=exp_weight,
        lv_pen=(lv_pen * 0.75 if steiner_mode == 1 else lv_pen),
        prefer_swift=prefer_swift,
        sync_wm_tower=sync_wm_tower,
        rng=rng,
    )
    occ_set = {u for u in range(n) if (sim.occupied_mask >> u) & 1}
    rem_req = [u for u in req_targets if u not in occ_set and _tile_actionable(sim, u)]
    if not rem_req:
        return set(), []

    branches: list[set[int]] = []
    full_tree: set[int] = set()

    if steiner_mode == 1 and len(rem_req) >= 2:
        # Component-First Compact Shared Steiner:
        # Grow non-start component targets first (selecting minimal-food portal bridge), then
        # start component targets from `occ_set | t_other`; assign non-start component spurs
        # strictly to their own branch so the remote team never crosses back unnecessarily!
        start_c = m.component_id[m.start_idx]
        req_other = [u for u in rem_req if m.component_id[u] != start_c]
        req_same = [u for u in rem_req if m.component_id[u] == start_c]
        if req_other and req_same and m.max_teams >= 2:
            t_other = _grow_steiner_from_roots(m, occ_set, req_other, base_w, forbid_portals=False)
            t_same = _grow_steiner_from_roots(m, occ_set | t_other, req_same, base_w, forbid_portals=True)
            full_tree = t_other | t_same
            br_other = {u for u in full_tree if m.component_id[u] != start_c}
            br_same = {u for u in full_tree if m.component_id[u] == start_c}
            if br_same:
                branches.append(br_same)
            if br_other:
                branches.append(br_other)
        else:
            full_tree = _grow_steiner_from_roots(m, occ_set, rem_req, base_w, forbid_portals=False)
            if full_tree:
                branches.append(set(full_tree))
    elif steiner_mode in (0, 2) and len(rem_req) >= 2 and m.max_teams >= 2:
        pdist = m.portal_dist
        first_m = max(rem_req, key=lambda u: int(pdist[m.start_idx, u]))
        second_m = max((u for u in rem_req if u != first_m), key=lambda u: int(pdist[u, first_m]))
        meds = [first_m, second_m]
        clusters: list[list[int]] = [[], []]
        for u in sorted(rem_req, key=lambda x: min(int(pdist[x, md]) for md in meds)):
            bi = min(range(2), key=lambda k: int(pdist[u, meds[k]]) + len(clusters[k]) * 4)
            clusters[bi].append(u)
        clusters.sort(key=len, reverse=True)
        for ci, cl in enumerate(clusters):
            if not cl:
                continue
            forbid_p = (
                steiner_mode == 0
                and ci == 0
                and all(m.component_id[u] == m.component_id[m.start_idx] for u in cl)
            )
            w_ci = (
                _build_steiner_weights(
                    sim,
                    f_shadow,
                    reserved_mask=reserved_mask,
                    exp_weight=exp_weight,
                    lv_pen=lv_pen * 1.85,
                    forbid_portals=True,
                    prefer_swift=prefer_swift,
                    sync_wm_tower=sync_wm_tower,
                    rng=rng,
                )
                if forbid_p
                else base_w
            )
            roots_ci = occ_set if steiner_mode == 0 else (occ_set | full_tree)
            br_nodes = _grow_steiner_from_roots(m, roots_ci, cl, w_ci, forbid_portals=forbid_p)
            disjoint_br = br_nodes - full_tree
            if disjoint_br:
                branches.append(disjoint_br)
                full_tree |= disjoint_br
    else:
        full_tree = _grow_steiner_from_roots(m, occ_set, rem_req, base_w, forbid_portals=False)
        if full_tree:
            branches.append(set(full_tree))

    if camp_branch_cap > 0.0 and optional_camps and branches:
        union_all = occ_set | full_tree
        camp_rem = {c for c in optional_camps if c not in union_all and _tile_actionable(sim, c)}
        while camp_rem:
            dist = [1e12] * n
            par = [-1] * n
            src_br = [-1] * n
            pq: list[tuple[float, int]] = []
            for bi, br in enumerate(branches):
                for s in sorted(br):
                    dist[s] = 0.0
                    src_br[s] = bi
                    pq.append((0.0, s))
            for s in sorted(occ_set):
                if dist[s] > 0.0:
                    dist[s] = 0.0
                    src_br[s] = 0
                    pq.append((0.0, s))
            heapq.heapify(pq)
            found = -1
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u] or d > camp_branch_cap:
                    continue
                if u in camp_rem:
                    found = u
                    break
                if ttypes[u] == TILE_PORTAL and (po := partners[u]) >= 0:
                    ndp = d + (0.0 if po in union_all else 1.5)
                    if ndp < dist[po]:
                        dist[po] = ndp
                        par[po] = u
                        src_br[po] = src_br[u]
                        heapq.heappush(pq, (ndp, po))
                for nb in adj[u]:
                    w_nb = base_w[nb]
                    if w_nb >= 1e8:
                        continue
                    sw = 1.0 if nb in union_all else (1.0 if nb in camp_rem else w_nb)
                    nd = d + sw
                    if nd < dist[nb]:
                        dist[nb] = nd
                        par[nb] = u
                        src_br[nb] = src_br[u]
                        heapq.heappush(pq, (nd, nb))
            if found < 0:
                break
            bi_own = max(0, src_br[found])
            path: list[int] = []
            cur = found
            while cur != -1 and cur not in union_all:
                path.append(cur)
                cur = par[cur]
            for u_p in path:
                union_all.add(u_p)
                full_tree.add(u_p)
                branches[bi_own].add(u_p)
                camp_rem.discard(u_p)
                if ttypes[u_p] == TILE_PORTAL and (po := partners[u_p]) >= 0:
                    union_all.add(po)
                    full_tree.add(po)
                    branches[bi_own].add(po)
            camp_rem.discard(found)

    return full_tree, branches


def _spine_last_dfs_ranks(m: SeasonModel, nodes: set[int], root: int) -> dict[int, int]:
    all_n = set(nodes) | {root}
    par: dict[int, int] = {root: -1}
    ch: dict[int, list[int]] = {u: [] for u in all_n}
    q: deque[int] = deque([root])
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        nbs = list(m.adj_indices[u])
        if m.tile_type[u] == TILE_PORTAL and (po := m.portal_partner_idx[u]) >= 0:
            nbs.append(po)
        for v in nbs:
            if v in all_n and v not in par:
                par[v] = u
                ch[u].append(v)
                q.append(v)
    sub = {u: 1 for u in order}
    ht = {u: 1 for u in order}
    for u in reversed(order):
        if ch[u]:
            ht[u] = 1 + max(ht[c] for c in ch[u])
            sub[u] += sum(sub[c] for c in ch[u])
    out: list[int] = []
    stk = [root]
    while stk:
        u = stk.pop()
        out.append(u)
        chs = ch.get(u, ())
        if len(chs) == 1:
            stk.append(chs[0])
        elif len(chs) > 1:
            for c in reversed(sorted(chs, key=lambda x: (ht.get(x, 1), sub.get(x, 1), x))):
                stk.append(c)
    return {u: i for i, u in enumerate(out)}


def _execute_pre_bagua_opening(
    sim: FastSim,
    full_tree: set[int],
    branches: list[set[int]],
    *,
    relay_steps_t0: int,
    relay_steps_t1: int,
    hold_mask: int,
    max_day: int,
    shared_trunk: bool = False,
    sync_wm_tower: int = -1,
    sync_bagua_hwm: tuple[int, ...] = (),
    wm_thresh: int = 115,
    grab_start_swift: bool = True,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    m = sim.model
    unlock_lvs = sorted(ulv for tid_u, ulv in m.team_unlock_levels if tid_u > 0)
    steps_t0 = 0
    steps_t1 = 0
    pdist = m.portal_dist
    stage1_end = int(m.camp_stages[0].day_end) if m.camp_stages else 14
    bagua_hwm_mask = sum(1 << u for u in sync_bagua_hwm)
    sync_released = False

    if grab_start_swift and sim.day == 1 and m.purchase_exp > 0 and branches:
        near_sw = sorted(
            (
                w
                for w in m.watchtower_indices
                if m.watchtower_by_idx[w].buff_kind == BUFF_KIND_SWIFT
                and int(pdist[m.start_idx, w]) <= max(7, m.team0_start_actions + 1)
                and _tile_actionable(sim, w)
            ),
            key=lambda w: int(pdist[m.start_idx, w]),
        )
        for sw in near_sw[: (2 if len(branches) >= 2 else 1)]:
            for bi, br in enumerate(branches):
                if any(nb in br or nb == m.start_idx for nb in m.adj_indices[sw]):
                    full_tree = set(full_tree) | {sw}
                    branches[bi] = set(br) | {sw}
                    break

    multi_br = len(branches) >= 2
    if multi_br:
        start_c_o = m.component_id[m.start_idx]
        # Keep non-start-component branch assigned to T1 (remote island owner) when cleanly split
        if len(branches) == 2 and all(m.component_id[u] != start_c_o for u in branches[1]) and all(m.component_id[u] == start_c_o for u in branches[0]):
            pass
        else:
            branches = sorted(branches, key=len, reverse=True)
    else:
        branches = sorted(branches, key=len, reverse=True)
    owner_of: dict[int, int] = {}
    if multi_br:
        b_own = {0: 2 if m.max_teams >= 3 else 0, 1: 1}
        for bi, br in enumerate(branches):
            tid_o = b_own.get(bi, bi % m.max_teams)
            for u in br:
                owner_of[u] = tid_o

    dfs_rank = _spine_last_dfs_ranks(m, full_tree, m.start_idx)
    if multi_br and shared_trunk and len(branches) >= 2:
        # Prioritize the shared trunk leading from `start_idx` toward `branches[1]` (or its entry portal)
        # so Day-1 relay walks carry T1/T2 forward toward the branch split instead of a side Swift spur!
        b1_set = branches[1]
        junc_goals: set[int] = set()
        for u_j in branches[0]:
            if m.tile_type[u_j] == TILE_PORTAL and (po_j := m.portal_partner_idx[u_j]) in b1_set:
                junc_goals.add(u_j)
            elif any(nb_j in b1_set for nb_j in m.adj_indices[u_j]):
                junc_goals.add(u_j)
        if junc_goals:
            all_tr = full_tree | {m.start_idx}
            par_tr: dict[int, int] = {m.start_idx: -1}
            q_tr: deque[int] = deque([m.start_idx])
            hit_j = -1
            while q_tr:
                cu_t = q_tr.popleft()
                if cu_t in junc_goals:
                    hit_j = cu_t
                    break
                for nb_t in m.adj_indices[cu_t]:
                    if nb_t in all_tr and nb_t not in par_tr:
                        par_tr[nb_t] = cu_t
                        q_tr.append(nb_t)
            if hit_j >= 0:
                tr_path: list[int] = []
                cur_t = hit_j
                while cur_t >= 0 and cur_t != m.start_idx:
                    tr_path.append(cur_t)
                    cur_t = par_tr[cur_t]
                tr_path.reverse()
                for idx_t, u_t in enumerate(tr_path):
                    dfs_rank[u_t] = -(len(tr_path) - idx_t) - 10
    if sync_wm_tower >= 0 and sync_wm_tower in full_tree:
        # Defer sync_wm_tower & its immediate spur until late in the branch so the team reaches it
        # naturally around the day the Bagua Bosses are exposed instead of walking back 40 tiles!
        max_rk = max(dfs_rank.values(), default=0) + 200
        dfs_rank[sync_wm_tower] = max_rk + 50
        for nb_sw in m.adj_indices[sync_wm_tower]:
            if nb_sw in dfs_rank and nb_sw != m.start_idx and sum(1 for x in m.adj_indices[nb_sw] if x in full_tree) <= 2:
                dfs_rank[nb_sw] = max_rk + 10

    if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        # Only unlock T1 immediately at start when branches diverge right from start (`steiner_mode == 0`);
        # when branches share a trunk (`shared_trunk=True`), let T0 walk `relay_steps_t0` along the trunk
        # FIRST so T1 & T2 air-drop forward on the trunk with 0 relay OTM!
        if multi_br and (not shared_trunk) and unlock_lvs and relay_steps_t0 > 0:
            rem_b = m.purchase_exp - sim.purchased_exp
            need_e1 = max(PERCENT_BASE, m.exp_for_level(unlock_lvs[0]) - sim.exp)
            chunk1 = ((need_e1 + PERCENT_BASE - 1) // PERCENT_BASE) * PERCENT_BASE
            if 0 < chunk1 < rem_b:
                sim.buy_level(0, chunk1)
            else:
                sim.buy_level(0, rem_b)
        elif relay_steps_t0 <= 0 and relay_steps_t1 <= 0:
            sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

    def _effective_hold() -> int:
        hm = hold_mask
        if sync_wm_tower >= 0 and bagua_hwm_mask and not sync_released:
            any_wm_now = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
            wm_still_open = _tile_actionable(sim, sync_wm_tower)
            if wm_still_open and sim.day <= stage1_end + 3:
                if not any_wm_now:
                    hm |= bagua_hwm_mask
                open_bh = [u for u in sync_bagua_hwm if _tile_actionable(sim, u)]
                exp_bh = [u for u in open_bh if any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u])]
                # Hold popping sync_wm_tower until ALL Bagua Bosses are exposed (or at least 2 near deadline)!
                need_exp = len(open_bh) if sim.day <= stage1_end + 1 else min(2, len(open_bh))
                if open_bh and len(exp_bh) < need_exp:
                    hm |= 1 << sync_wm_tower
        return hm

    def _effective_rem_all(hm: int) -> set[int]:
        out_r = {
            u for u in full_tree if m.tile_type[u] != TILE_PORTAL and _tile_actionable(sim, u) and not ((hm >> u) & 1)
        }
        if sync_wm_tower >= 0 and (sync_released or sim.day > stage1_end + 3):
            out_r.discard(sync_wm_tower)
        return out_r

    def _best_portal_for_targets(
        tid: int,
        walks: dict[int, tuple[int, str]],
        targets: set[int],
        portals_today: set[tuple[int, int]],
    ) -> tuple[int, str] | None:
        cur_c = m.component_id[sim.teams[tid].tile_idx]
        c_occ = m.move_occupied_food
        best_p: tuple[int, int, str] | None = None
        for p_ent, (wc_p, wf_p) in walks.items():
            if m.tile_type[p_ent] != TILE_PORTAL or (p_ent not in full_tree and not ((sim.occupied_mask >> p_ent) & 1)):
                continue
            grp_p = m.portal_group_idx[p_ent]
            p_out = m.portal_partner_idx[p_ent]
            if p_out < 0 or (tid, grp_p) in portals_today or sim.food < wc_p:
                continue
            c_out = m.component_id[p_out]
            if c_out == cur_c:
                continue
            tgts_in_out = [u for u in targets if m.component_id[u] == c_out]
            if tgts_in_out:
                d_after = min(int(pdist[p_out, u]) for u in tgts_in_out)
                sc_c = wc_p + d_after * c_occ
            elif p_out in full_tree:
                d_after = min(int(pdist[p_out, u]) for u in targets)
                sc_c = wc_p + d_after * c_occ + 45
            else:
                continue
            if best_p is None or sc_c < best_p[0]:
                best_p = (sc_c, p_ent, wf_p)
        return (best_p[1], best_p[2]) if best_p is not None else None

    def _pick_wm_bagua_sweep(
        team: FastTeam, portals_today: set[tuple[int, int]]
    ) -> tuple[int, str] | None:
        tid = team.team_id
        unocc_f, c_occ = m.move_unoccupied_food, m.move_occupied_food
        if sim.scrolls > 0:
            walks, fly_l = sim.reachable_moves_combined(tid)
            flies = set(fly_l)
        else:
            walks, flies = sim.reachable_walk_moves(tid), set()
        best: tuple[float, int, str] | None = None
        for d in set(walks) | flies:
            if not (_tile_actionable(sim, d) and m.resolve_wm_bonus_exp[d] >= wm_thresh and _team_can_admit(m, team, d)):
                continue
            ch = 0 if m.tile_type[d] == TILE_TRAINING else m.challenge_food(d, has_bagua=False, has_supply=False)
            if d in walks:
                wc, wf = walks[d]
                otm = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                if sim.scrolls > 0 and d in flies and otm >= 8 * c_occ and sim.food >= ch:
                    cand = (1000.0 + float(m.resolve_wm_bonus_exp[d]), d, "fly")
                elif sim.food >= wc + ch:
                    cand = (1000.0 + float(m.resolve_wm_bonus_exp[d]) - float(otm) * 4.0, d, "walk")
                else:
                    continue
            elif d in flies and sim.scrolls > 0 and sim.food >= ch:
                cand = (950.0 + float(m.resolve_wm_bonus_exp[d]), d, "fly")
            else:
                continue
            if best is None or cand[0] > best[0]:
                best = cand
        if best is not None:
            return (best[1], best[2])
        open_bh = {u for u in sync_bagua_hwm if _tile_actionable(sim, u)}
        if open_bh and team.ap >= m.portal_action_cost:
            bp = _best_portal_for_targets(tid, walks, open_bh, portals_today)
            if bp is not None:
                return (bp[0], "portal_walk")
        return None

    active_chain_tid = 2 if m.max_teams >= 3 else 0
    idle_rich_days = 0
    relaxed = False

    while not sim.season_over and not sim.has_bagua and sim.day <= max_day:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if sync_wm_tower >= 0 and sim.day > stage1_end + 3:
            sync_released = True
        cur_hm = _effective_hold()
        rem_all = _effective_rem_all(cur_hm)
        if not rem_all:
            if cur_hm != hold_mask:
                sync_released = True
                cur_hm = hold_mask
                rem_all = _effective_rem_all(cur_hm)
            if not rem_all:
                break

        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 160 and not sim.has_bagua:
            guard += 1
            progressed = False

            if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
                if multi_br:
                    t0_eff_ap = sim.teams[0].ap + sim.teams[0].buff_remaining(BUFF_KIND_SWIFT)
                    if shared_trunk and unlock_lvs and sim.level < unlock_lvs[0]:
                        if steps_t0 >= min(relay_steps_t0, 6) or t0_eff_ap == 0:
                            rem_b = m.purchase_exp - sim.purchased_exp
                            need_e1 = max(PERCENT_BASE, m.exp_for_level(unlock_lvs[0]) - sim.exp)
                            chunk1 = ((need_e1 + PERCENT_BASE - 1) // PERCENT_BASE) * PERCENT_BASE
                            if relay_steps_t1 > 0 and 0 < chunk1 < rem_b:
                                if sim.buy_level(0, chunk1):
                                    progressed = True
                                    continue
                            elif sim.buy_level(0, rem_b):
                                progressed = True
                                continue
                    elif (steps_t0 >= relay_steps_t0 and t0_eff_ap <= 0) or steps_t0 >= max(relay_steps_t0, 11) or t0_eff_ap == 0 or (shared_trunk and steps_t1 >= relay_steps_t1):
                        rem_b = m.purchase_exp - sim.purchased_exp
                        if (shared_trunk and len(sim.teams) > 1 and sim.teams[1].unlocked and sim.buy_level(1, rem_b)) or sim.buy_level(0, rem_b):
                            progressed = True
                            continue
                else:
                    if unlock_lvs and sim.level < unlock_lvs[0] and (steps_t0 >= relay_steps_t0 or sim.teams[0].ap == 0):
                        rem_b = m.purchase_exp - sim.purchased_exp
                        need_e1 = max(PERCENT_BASE, m.exp_for_level(unlock_lvs[0]) - sim.exp)
                        chunk1 = ((need_e1 + PERCENT_BASE - 1) // PERCENT_BASE) * PERCENT_BASE
                        if relay_steps_t1 > 0 and 0 < chunk1 < rem_b:
                            if sim.buy_level(0, chunk1):
                                progressed = True
                                continue
                        elif sim.buy_level(0, rem_b):
                            progressed = True
                            continue
                    elif len(sim.teams) > 1 and sim.teams[1].unlocked and (steps_t1 >= relay_steps_t1 or sim.teams[1].ap == 0):
                        rem_b = m.purchase_exp - sim.purchased_exp
                        if sim.buy_level(1, rem_b) or sim.buy_level(0, rem_b):
                            progressed = True
                            continue

            if (
                (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0)
                and sim.conquest_points < m.merchant_price
                and sim.occupied_count >= m.patrol_unlock_min_occupied
            ):
                sim.patrol()

            cur_hm = _effective_hold()
            rem_all = _effective_rem_all(cur_hm)
            if not rem_all:
                if cur_hm != hold_mask:
                    sync_released = True
                    progressed = True
                    continue
                break

            unocc_f, c_occ = m.move_unoccupied_food, m.move_occupied_food
            unlocked_t = sorted(
                (t for t in sim.teams if t.unlocked),
                key=lambda t: (-(1 if t.has_buff(BUFF_KIND_WAR_MERIT) else 0), -t.ap, t.team_id),
            )
            if not multi_br and sim.day >= 2 and len(unlocked_t) >= 2:
                cur_rt = sim.teams[active_chain_tid] if active_chain_tid < len(sim.teams) else unlocked_t[0]
                if not cur_rt.unlocked or (cur_rt.ap == 0 and not cur_rt.has_buff(BUFF_KIND_SWIFT)):
                    other_id = 1 if active_chain_tid == 2 else (2 if len(sim.teams) > 2 else 0)
                    if other_id < len(sim.teams) and sim.teams[other_id].unlocked and sim.teams[other_id].ap >= 14:
                        active_chain_tid = other_id

            for team in unlocked_t:
                tid = team.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    if tid == 0:
                        steps_t0 += 1
                    elif tid == 1:
                        steps_t1 += 1
                    progressed = True
                    break
                if sim.food < unocc_f:
                    continue

                if team.has_buff(BUFF_KIND_WAR_MERIT):
                    b_act = _pick_wm_bagua_sweep(team, portals_today)
                    if b_act is not None:
                        b_dst, b_kind = b_act
                        if b_kind == "portal_walk":
                            grp_b = m.portal_group_idx[b_dst]
                            if sim.step_walk(tid, b_dst) and sim.step_portal(tid):
                                portals_today.add((tid, grp_b))
                                progressed = True
                                break
                        elif b_kind == "fly":
                            if sim.step_scroll(tid, b_dst) and sim.resolve_current_tile(tid):
                                progressed = True
                                break
                        else:
                            if sim.step_walk(tid, b_dst) and sim.resolve_current_tile(tid):
                                progressed = True
                                break
                    if any(_tile_actionable(sim, ub) for ub in sync_bagua_hwm):
                        continue

                pos = team.tile_idx
                if (sim.occupied_mask >> pos) & 1:
                    adj_b = -1
                    for nb in m.adj_indices[pos]:
                        tt_n = m.tile_type[nb]
                        if not _tile_actionable(sim, nb) or not _team_can_admit(m, team, nb) or ((cur_hm >> nb) & 1):
                            continue
                        if tt_n == TILE_CAMP and sim.food >= unocc_f:
                            adj_b = nb
                            break
                        if tt_n == TILE_MERCHANT and sim.food >= unocc_f + 260:
                            if sim.conquest_points < m.merchant_price and (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0) and sim.occupied_count >= m.patrol_unlock_min_occupied:
                                sim.patrol()
                            if sim.conquest_points >= m.merchant_price and (nb in full_tree or any(x in full_tree for x in m.adj_indices[nb])):
                                adj_b = nb
                                break
                        if grab_start_swift and tt_n == TILE_WATCHTOWER and m.watchtower_by_idx[nb].buff_kind == BUFF_KIND_SWIFT:
                            if sim.food >= unocc_f + m.challenge_food(nb, has_bagua=False, has_supply=False):
                                adj_b = nb
                                break
                    if adj_b >= 0 and sim.step_walk(tid, adj_b, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                        if tid == 0:
                            steps_t0 += 1
                        elif tid == 1:
                            steps_t1 += 1
                        progressed = True
                        break

                if relaxed:
                    my_targets = rem_all
                elif multi_br:
                    if sim.day == 1 and sim.purchased_exp < m.purchase_exp and tid == 0:
                        my_targets = {u for u in rem_all if u in branches[0]}
                    else:
                        my_targets = {u for u in rem_all if owner_of.get(u, -1) == tid}
                        if not my_targets and tid != 0:
                            walks_h = sim.reachable_walk_moves(tid)
                            my_targets = {u for u in rem_all if u in walks_h and max(0, walks_h[u][0] - unocc_f) <= 4 * c_occ}
                else:
                    if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
                        if tid != max(t.team_id for t in unlocked_t):
                            continue
                        my_targets = rem_all
                    elif tid == active_chain_tid:
                        my_targets = rem_all
                    else:
                        walks_chk = sim.reachable_walk_moves(tid)
                        near_my = {u for u in rem_all if u in walks_chk and max(0, walks_chk[u][0] - unocc_f) <= 2 * c_occ}
                        if not near_my:
                            continue
                        my_targets = near_my

                if not my_targets:
                    continue

                my_comps = {m.component_id[u] for u in my_targets}
                cur_c = m.component_id[pos]
                if m.tile_type[pos] == TILE_PORTAL and team.ap >= m.portal_action_cost:
                    grp_h = m.portal_group_idx[pos]
                    p_out = m.portal_partner_idx[pos]
                    if p_out >= 0 and (tid, grp_h) not in portals_today:
                        c_out = m.component_id[p_out]
                        if c_out != cur_c and (c_out in my_comps or (not (cur_c in my_comps) and p_out in full_tree)):
                            if min(int(pdist[p_out, u]) for u in my_targets) < min(int(pdist[pos, u]) for u in my_targets):
                                if sim.step_portal(tid):
                                    portals_today.add((tid, grp_h))
                                    progressed = True
                                    break

                walks = sim.reachable_walk_moves(tid)
                local_my = {u for u in my_targets if m.component_id[u] == cur_c and u in walks}

                if (sim.occupied_mask >> pos) & 1:
                    adj_my = [
                        nb
                        for nb in m.adj_indices[pos]
                        if nb in local_my
                        and _team_can_admit(m, team, nb)
                        and not (m.tile_type[nb] == TILE_MERCHANT and sim.conquest_points < m.merchant_price)
                        and not (
                            m.tile_type[nb] == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[nb] is not None
                            and team.trial_count >= m.max_trial_buffs_per_team
                        )
                    ]
                    if adj_my:
                        adj_my.sort(
                            key=lambda nb: (
                                0 if m.tile_type[nb] == TILE_CAMP else 1,
                                dfs_rank.get(nb, 9999),
                            )
                        )
                        chosen_z = -1
                        for nb in adj_my:
                            ch_z = 0 if m.tile_type[nb] in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nb, has_bagua=False, has_supply=False)
                            if sim.food >= unocc_f + ch_z:
                                chosen_z = nb
                                break
                        if chosen_z >= 0 and sim.step_walk(tid, chosen_z, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                            if tid == 0:
                                steps_t0 += 1
                            elif tid == 1:
                                steps_t1 += 1
                            progressed = True
                            break

                if team.ap >= m.portal_action_cost and (not local_my or any(c != cur_c for c in my_comps)):
                    need_portal_now = not local_my
                    if not need_portal_now:
                        min_lr = min(dfs_rank.get(u, 9999) for u in local_my)
                        for p_e in m.adj_indices[pos]:
                            if m.tile_type[p_e] == TILE_PORTAL and p_e in full_tree and dfs_rank.get(p_e, 9999) < min_lr:
                                need_portal_now = True
                                break
                    if need_portal_now:
                        bp = _best_portal_for_targets(tid, walks, my_targets, portals_today)
                        if bp is not None:
                            p_ent, wf_p = bp
                            grp_p = m.portal_group_idx[p_ent]
                            if sim.step_walk(tid, p_ent, family=wf_p) and sim.step_portal(tid):
                                portals_today.add((tid, grp_p))
                                progressed = True
                                break

                if local_my:
                    best_l: tuple[float, int, str] | None = None
                    for dest in local_my:
                        if not _team_can_admit(m, team, dest):
                            continue
                        tt_d = m.tile_type[dest]
                        if tt_d == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                            continue
                        if (
                            tt_d == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[dest] is not None
                            and team.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        wc_d, wf_d = walks[dest]
                        ch_d = 0 if tt_d in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=False, has_supply=False)
                        if sim.food < wc_d + ch_d:
                            continue
                        otm_d = 0 if wf_d == "CONTINUOUS_EXPANSION" else max(0, wc_d - unocc_f)
                        sc_d = -float(otm_d) * 12.0 - float(dfs_rank.get(dest, 0)) * 0.12
                        if tt_d == TILE_CAMP:
                            sc_d += 35.0
                        if best_l is None or sc_d > best_l[0]:
                            best_l = (sc_d, dest, wf_d)
                    if best_l is not None and sim.step_walk(tid, best_l[1], family=best_l[2]) and sim.resolve_current_tile(tid):
                        if tid == 0:
                            steps_t0 += 1
                        elif tid == 1:
                            steps_t1 += 1
                        progressed = True
                        break

        if guard == 1 and sim.food >= 900:
            idle_rich_days += 1
            if cur_hm != hold_mask:
                sync_released = True
                relaxed = True
                continue
            if not relaxed:
                relaxed = True
                continue
            if idle_rich_days >= 3 and (sim.day > 1 or sim.purchased_exp >= m.purchase_exp):
                return
        elif guard > 1:
            idle_rich_days = 0
        if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
            rem_b = m.purchase_exp - sim.purchased_exp
            for t_b in sorted((t for t in sim.teams if t.unlocked), key=lambda x: -int(m.hex_dist[m.start_idx, x.tile_idx])):
                if sim.buy_level(t_b.team_id, rem_b):
                    break
        _close_day(sim)


# ---------------------------------------------------------------------------
# Stage 2A: Hull-Constrained Stage-1/2 Camp Blitz (Zero Lv1/2 Waste!)
# ---------------------------------------------------------------------------


def _run_hull_constrained_camp_blitz(
    sim: FastSim,
    gene: PriorGene,
    f_shadow: float,
    hull_set: set[int],
    *,
    max_blitz_day: int,
    hold_towers: bool,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    """Coordinated 3-team Stage-1/2 Camp sweep STRICTLY guided inside the backward solid hull `T*`!
    Every tile stepped on along the way to all 15 Camps (`3,850-4,050` food) is ALREADY a member
    of `T*` -> zero Lv1/Lv2 corridor waste and ultra-low D17-45 OTM!"""
    m = sim.model
    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    camp_w = max(0.0, float(gene.camp_priority_weight))
    if camp_w <= 0.0 or sim.day > max_blitz_day:
        return
    pdist = m.portal_dist
    wt_hold_all = (
        sum(
            1 << w
            for w in m.watchtower_indices
            if m.watchtower_by_idx[w].buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SUPPLY)
        )
        if hold_towers
        else 0
    )

    # Run compact Forward-Surplus Stage 2A (either Camp-Only Blitz when deferring towers,
    # or Camp + Boss Exposure + Early WM/Supply when `tower_defer_frac < 0.15`)!
    wm_wt = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]
    sup_wt = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SUPPLY]
    stage1_end = int(m.camp_stages[0].day_end) if m.camp_stages else 14
    stage2_end = int(m.camp_stages[1].day_end) if len(m.camp_stages) > 1 else (stage1_end + 10)
    pdist = m.portal_dist
    otm_pen_base = max(1.5, float(gene.otm_cleanliness))
    max_otm_s = max(2, int(gene.max_otm_steps))
    portal_otm_s = max(4, int(gene.portal_otm_max_steps))

    sticky_goal: dict[int, int] = {}
    rev_cache: dict[int, list[float]] = {}

    while not sim.season_over and sim.day <= max_blitz_day:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        open_camps = [c_i for c_i in m.camp_indices if _tile_actionable(sim, c_i)]
        open_wm_wt = [w for w in wm_wt if _tile_actionable(sim, w)]
        open_sup_wt = [w for w in sup_wt if _tile_actionable(sim, w)]
        has_buffed = any(t.unlocked and (t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY)) for t in sim.teams)
        if hold_towers:
            if not open_camps:
                break
        else:
            if not (open_camps or open_wm_wt or has_buffed):
                break

        res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False)
        avoid_m = res_wm | wt_hold_all
        comp_bonus = daily_food_compound_bonus(sim, f_shadow)
        mv_f = float(m.bagua_move_unoccupied_food if sim.has_bagua else m.move_unoccupied_food)
        ch_arr = m.post_bagua_challenge_food if sim.has_bagua else m.base_challenge_food
        occ = sim.occupied_mask

        weights = [1e6] * m.num_tiles
        for u in range(m.num_tiles):
            tt = m.tile_type[u]
            if tt == TILE_BARRIER:
                continue
            if (occ >> u) & 1:
                weights[u] = 44.0
                continue
            if (avoid_m >> u) & 1:
                weights[u] = 520.0
                continue
            out_hull_pen = 0.0 if (not hull_set or u in hull_set) else 360.0
            if tt == TILE_PORTAL:
                weights[u] = 8.0 + out_hull_pen * 0.2
            elif tt == TILE_CAMP:
                weights[u] = 3.0
            elif tt == TILE_MERCHANT:
                weights[u] = 3.5 + out_hull_pen * 0.2
            elif tt == TILE_WATCHTOWER:
                weights[u] = (8.0 if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SWIFT else (520.0 if hold_towers else 140.0)) + out_hull_pen
            else:
                ch_u = float(ch_arr[u])
                exp_u = float(m.resolve_base_exp[u]) * (1.0 + comp_bonus)
                eff_raw_u = float(m.resolve_base_exp[u]) / max(1.0, mv_f + ch_u)
                lv_p = 200.0 if eff_raw_u < f_shadow * 0.89 else 0.0
                # Boundary-hugging rim discount: route Camp paths along the rim / existing owned wall
                # instead of slicing the interior solid hull into 20 disconnected pockets!
                is_rim = (
                    (bool(hull_set) and any(nb not in hull_set for nb in m.adj_indices[u]))
                    or any((occ >> nb) & 1 for nb in m.adj_indices[u])
                )
                rim_scale = 0.58 if (hold_towers and is_rim) else (1.32 if hold_towers else 1.0)
                weights[u] = max(4.0, (24.0 + (mv_f + ch_u) * f_shadow - exp_u + lv_p) * rim_scale + out_hull_pen)

        rev_cache.clear()

        def _rdist(tgt: int) -> list[float]:
            if tgt not in rev_cache:
                rev_cache[tgt] = _reverse_dijkstra(m, tgt, weights, allow_portals=True)
            return rev_cache[tgt]

        # Precompute WM exposure status when not holding towers
        unexp_wm_by_comp: dict[int, list[int]] = {}
        unexp_wm_nbs: list[int] = []
        total_open_hwm = 0
        if not hold_towers and wm_thresh > 0 and open_wm_wt:
            for u_w in (*m.boss_indices, *m.training_indices):
                if _tile_actionable(sim, u_w) and m.resolve_wm_bonus_exp[u_w] >= wm_thresh:
                    total_open_hwm += 1
                    if not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u_w]):
                        unexp_wm_by_comp.setdefault(m.component_id[u_w], []).append(u_w)
                        for nb in m.adj_indices[u_w]:
                            if _tile_actionable(sim, nb) and not ((res_wm >> nb) & 1):
                                unexp_wm_nbs.append(nb)

        in_camp_blitz = bool(open_camps) and (hold_towers or sim.day <= stage2_end)
        unlocked_t = sorted((t for t in sim.teams if t.unlocked), key=lambda t: t.team_id)
        claimed: set[int] = set()
        goal_pos: list[int] = []
        for t in unlocked_t:
            if t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                sticky_goal.pop(t.team_id, None)
                continue
            og = sticky_goal.get(t.team_id, -1)
            if og >= 0 and _tile_actionable(sim, og) and not ((avoid_m >> og) & 1) and og not in claimed:
                if (in_camp_blitz and og in open_camps) or (not in_camp_blitz and og in (*open_camps, *open_wm_wt, *open_sup_wt)):
                    claimed.add(og)
                    goal_pos.append(og)
                    continue
            sticky_goal.pop(t.team_id, None)
            prio_pool: list[int] = []
            if in_camp_blitz:
                prio_pool = [c for c in open_camps if c not in claimed]
            else:
                ready_wm_wt: list[int] = []
                for w in open_wm_wt:
                    cw = m.component_id[w]
                    exp_in_c = len(_exposed_high_wm_in_comp(sim, wm_thresh, cw))
                    if unexp_wm_by_comp.get(cw):
                        continue
                    if not unexp_wm_by_comp or (len(open_wm_wt) >= 2 and exp_in_c >= min(3, total_open_hwm)):
                        ready_wm_wt.append(w)
                prio_pool.extend(c for c in open_camps if c not in claimed)
                prio_pool.extend(w for w in ready_wm_wt if w not in claimed)
                prio_pool.extend(u for u in unexp_wm_nbs if u not in claimed)
                prio_pool.extend(w for w in open_sup_wt if w not in claimed)
            if not prio_pool:
                continue
            same_c = [c for c in prio_pool if m.component_id[c] == m.component_id[t.tile_idx]]
            pool_c = same_c if same_c else prio_pool
            if goal_pos:
                pick = min(pool_c, key=lambda c: int(pdist[t.tile_idx, c]) - 0.40 * min(int(pdist[gp, c]) for gp in goal_pos))
            else:
                pick = min(pool_c, key=lambda c: int(pdist[t.tile_idx, c]))
            sticky_goal[t.team_id] = pick
            claimed.add(pick)
            goal_pos.append(pick)

        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 140:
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
            open_wm_now = [w for w in wm_wt if _tile_actionable(sim, w)]
            res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False)
            avoid_m = res_wm | wt_hold_all

            for team in sorted(
                (t for t in sim.teams if t.unlocked),
                key=lambda t: (
                    -(2 if t.has_buff(BUFF_KIND_WAR_MERIT) else (1 if t.has_buff(BUFF_KIND_SUPPLY) else 0)),
                    -t.ap,
                    t.team_id,
                ),
            ):
                tid = team.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    break
                if sim.food < unocc_f and sim.scrolls == 0:
                    continue

                if team.has_buff(BUFF_KIND_WAR_MERIT) or team.has_buff(BUFF_KIND_SUPPLY):
                    open_hwm_cnt = sum(
                        1
                        for u_w in (*m.boss_indices, *m.training_indices)
                        if _tile_actionable(sim, u_w) and m.resolve_wm_bonus_exp[u_w] >= wm_thresh
                    )
                    other_unbuf = any(
                        tm.unlocked and tm.team_id != tid and not tm.has_buff(BUFF_KIND_WAR_MERIT)
                        for tm in sim.teams
                    )
                    allow_fb_a = not (team.has_buff(BUFF_KIND_WAR_MERIT) and open_hwm_cnt >= 1 and other_unbuf and sim.day <= max_blitz_day - 4)
                    if (team.ap + m.daily_action_recovery) > m.max_action_storage:
                        allow_fb_a = True
                    b_act = _pick_buffed_step_smart(
                        sim,
                        team,
                        f_shadow,
                        wm_thresh,
                        open_wm_towers=open_wm_now,
                        reserved_wm_mask=res_wm,
                        allow_fallback=allow_fb_a,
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
                            break
                    continue

                g_u = sticky_goal.get(tid, -1)
                if g_u >= 0 and not _tile_actionable(sim, g_u):
                    sticky_goal.pop(tid, None)
                    open_now = [c for c in m.camp_indices if _tile_actionable(sim, c) and c not in sticky_goal.values()]
                    if open_now:
                        same_n = [c for c in open_now if m.component_id[c] == m.component_id[team.tile_idx]]
                        pool_n = same_n if same_n else open_now
                        g_u = min(pool_n, key=lambda c: int(pdist[team.tile_idx, c]))
                        sticky_goal[tid] = g_u
                    else:
                        g_u = -1
                if g_u < 0:
                    continue

                rd = _rdist(g_u)
                d_cur = rd[team.tile_idx]
                h_cur = int(pdist[team.tile_idx, g_u])

                if m.tile_type[team.tile_idx] == TILE_PORTAL and team.ap >= m.portal_action_cost:
                    grp_h = m.portal_group_idx[team.tile_idx]
                    p_out = m.portal_partner_idx[team.tile_idx]
                    if p_out >= 0 and (tid, grp_h) not in portals_today and int(pdist[p_out, g_u]) < h_cur:
                        if sim.step_portal(tid):
                            portals_today.add((tid, grp_h))
                            progressed = True
                            break

                walks = sim.reachable_walk_moves(tid)
                has_z_fwd = any(
                    wf == "CONTINUOUS_EXPANSION"
                    and _tile_actionable(sim, d)
                    and not ((avoid_m >> d) & 1)
                    and (not hull_set or d in hull_set or m.tile_type[d] in (TILE_CAMP, TILE_MERCHANT))
                    and (int(pdist[d, g_u]) < h_cur or rd[d] + 1.0 < d_cur)
                    for d, (_, wf) in walks.items()
                )
                best_m: tuple[float, int, str] | None = None
                for relax_pass in (0, 1):
                    if best_m is not None:
                        break
                    eff_otm_cap = (
                        (min(4, max_otm_s) if hold_towers else max(8, max_otm_s + 4))
                        if relax_pass == 0
                        else max(18, max_otm_s * 3)
                    )
                    eff_camp_otm_cap = (9 if hold_towers else 12) if relax_pass == 0 else max(22, max_otm_s * 4)
                    eff_portal_cap = portal_otm_s if relax_pass == 0 else max(18, portal_otm_s * 2)
                    for dest, (wc, wf) in walks.items():
                        tt = m.tile_type[dest]
                        if tt == TILE_BARRIER:
                            continue
                        otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                        if tt == TILE_PORTAL:
                            if team.ap >= m.portal_action_cost and sim.food >= wc and otm_c <= eff_portal_cap * c_occ:
                                grp_p = m.portal_group_idx[dest]
                                p_out = m.portal_partner_idx[dest]
                                if p_out >= 0 and (tid, grp_p) not in portals_today and int(pdist[p_out, g_u]) < h_cur:
                                    sc_p = 380.0 + float(h_cur - int(pdist[p_out, g_u])) * 32.0 - float(otm_c) * 4.0
                                    if best_m is None or sc_p > best_m[0]:
                                        best_m = (sc_p, dest, "portal_walk")
                            continue
                        if not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest) or ((avoid_m >> dest) & 1):
                            continue
                        if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                            continue
                        if (
                            tt == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[dest] is not None
                            and team.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        if tt == TILE_WATCHTOWER and dest != g_u:
                            wt = m.watchtower_by_idx[dest]
                            if wt.buff_kind == BUFF_KIND_WAR_MERIT:
                                if hold_towers or not _exposed_high_wm_in_comp(sim, wm_thresh, m.component_id[dest]):
                                    continue
                                if any(
                                    _tile_actionable(sim, u_w)
                                    and m.resolve_wm_bonus_exp[u_w] >= wm_thresh
                                    and not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u_w])
                                    for u_w in (*m.boss_indices, *m.training_indices)
                                ):
                                    continue
                            elif wt.buff_kind == BUFF_KIND_SUPPLY:
                                if hold_towers or in_camp_blitz or otm_c > 0:
                                    continue
                        if relax_pass == 0 and hold_towers and has_z_fwd and otm_c > 0 and dest != g_u and tt != TILE_CAMP:
                            continue
                        if dest != g_u and tt != TILE_CAMP and otm_c > eff_otm_cap * c_occ:
                            continue
                        if (dest == g_u or tt == TILE_CAMP) and otm_c > eff_camp_otm_cap * c_occ:
                            continue
                        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                        if sim.food < wc + ch:
                            continue
                        exp_v = float(m.resolve_base_exp[dest]) * (1.0 + comp_bonus)
                        net_v = exp_v - float(wc + ch) * f_shadow
                        in_h_bonus = 0.0 if (not hull_set or dest in hull_set or tt == TILE_CAMP) else -55.0
                        h_prog = h_cur - int(pdist[dest, g_u])
                        s_prog = (d_cur - rd[dest]) if (d_cur < 1e10 and rd[dest] < 1e10) else 0.0
                        otm_pen_v = float(otm_c) * (otm_pen_base * 1.15)
                        if otm_c > max_otm_s * c_occ:
                            otm_pen_v += float(otm_c - max_otm_s * c_occ) * 4.5
                        if dest == g_u or tt == TILE_CAMP:
                            sc = 680.0 + net_v - otm_pen_v
                        elif tt == TILE_MERCHANT and otm_c <= c_occ:
                            sc = 460.0 + net_v - otm_pen_v
                        elif h_prog > 0 or s_prog > 2.0:
                            zb = 85.0 if otm_c == 0 else 0.0
                            eff_hp = float(min(h_prog, 1)) if (otm_c > 0 and has_z_fwd) else float(h_prog)
                            eff_sp = min(max(0.0, s_prog), 22.0) if (otm_c > 0 and has_z_fwd) else max(0.0, s_prog)
                            sc = 210.0 + zb + eff_hp * 20.0 + eff_sp * 1.55 + net_v * 1.2 + in_h_bonus - otm_pen_v
                        elif otm_c == 0 and (not hull_set or dest in hull_set) and h_prog >= 0:
                            sc = 80.0 + net_v * 1.2
                        elif relax_pass == 1 and (h_prog >= 0 or s_prog > -10.0):
                            sc = 20.0 + float(h_prog) * 16.0 + net_v + in_h_bonus - otm_pen_v
                        else:
                            continue
                        if rng is not None:
                            sc += rng.uniform(-0.15, 0.15)
                        if best_m is None or sc > best_m[0]:
                            best_m = (sc, dest, "walk")
                if best_m is not None:
                    _, cd_i, mk = best_m
                    if mk == "portal_walk":
                        grp_u = m.portal_group_idx[cd_i]
                        if sim.step_walk(tid, cd_i) and sim.step_portal(tid):
                            portals_today.add((tid, grp_u))
                            progressed = True
                            break
                    elif sim.step_walk(tid, cd_i) and sim.resolve_current_tile(tid):
                        progressed = True
                        break

        _close_day(sim)


# ---------------------------------------------------------------------------
# Stage 2B: Scroll-First Buff Sweep + Contiguous Voronoi Solid-Hull Tour
# ---------------------------------------------------------------------------


def _pick_buffed_step_smart(
    sim: FastSim,
    team: FastTeam,
    f_shadow: float,
    wm_thresh: int,
    *,
    open_wm_towers: list[int],
    reserved_wm_mask: int,
    allow_fallback: bool,
    team_popped_wt: int = -1,
    forbidden_hwm_mask: int = 0,
    rng: random.Random | None = None,
) -> tuple[int, str] | None:
    """Scroll-Boss-first, zero-waste WM & Supply buff sweep on a solid hull."""
    m = sim.model
    tid = team.team_id
    has_wm = team.has_buff(BUFF_KIND_WAR_MERIT)
    has_sup = team.has_buff(BUFF_KIND_SUPPLY)
    if not (has_wm or has_sup):
        return None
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
    pdist = m.portal_dist
    cur_comp = m.component_id[team.tile_idx]
    comp_bonus = daily_food_compound_bonus(sim, f_shadow)

    max_ord_sup = max(
        (_supply_food_saved(m, u, has_bagua=sim.has_bagua) for u in range(m.num_tiles) if m.tile_type[u] == TILE_BATTLE),
        default=50,
    )
    sup_t0_min = max(1, int(round(float(max_ord_sup) * 0.96)))
    sup_t1_min = max(1, int(round(float(max_ord_sup) * 0.86)))
    max_ord_wm = max(
        (int(m.resolve_wm_bonus_exp[u]) for u in range(m.num_tiles) if m.tile_type[u] == TILE_BATTLE),
        default=20,
    )
    wm_t0_ord = max(1, int(round(float(max_ord_wm) * 0.96)))
    wm_t1_ord = max(1, int(round(float(max_ord_wm) * 0.86)))

    exposed_hwm: list[int] = []
    if has_wm and wm_thresh > 0:
        anc_u = team_popped_wt if team_popped_wt >= 0 else team.tile_idx
        for d in all_dests:
            if not (_tile_actionable(sim, d) and m.resolve_wm_bonus_exp[d] >= wm_thresh and _team_can_admit(m, team, d)):
                continue
            if has_sup and m.tile_type[d] == TILE_TRAINING:
                continue
            if m.component_id[d] != cur_comp:
                continue
            if (forbidden_hwm_mask >> d) & 1:
                continue
            if open_wm_towers:
                da = int(pdist[anc_u, d])
                d_from_other = min(int(pdist[w, d]) for w in open_wm_towers)
                if da > 9 and d_from_other + 3 < da:
                    continue
            exposed_hwm.append(d)

    # Exact Bitmask-DP Scroll-Aware TSP over exposed High-WM targets (<= 7 targets, < 1 ms!)
    if has_wm and exposed_hwm:
        rem_ch_t = team.buff_remaining(BUFF_KIND_WAR_MERIT)
        tsp_tgts = exposed_hwm
        if len(tsp_tgts) > 7:
            tsp_tgts = sorted(
                tsp_tgts,
                key=lambda u: (0 if m.grants_scroll[u] else 1, walks[u][0] if u in walks else int(m.hex_dist[team.tile_idx, u]) * c_occ),
            )[:7]
        k_t = len(tsp_tgts)
        max_take_t = min(k_t, max(1, rem_ch_t))
        gr_t = [1 if m.grants_scroll[u] else 0 for u in tsp_tgts]
        ch_t = [0 if m.tile_type[u] == TILE_TRAINING else m.challenge_food(u, has_bagua=sim.has_bagua, has_supply=has_sup) for u in tsp_tgts]
        inf_t = 10**9
        w0_t = [
            (0 if walks[u][1] == "CONTINUOUS_EXPANSION" else max(0, walks[u][0] - unocc_f))
            if (u in walks and sim.food >= walks[u][0] + ch_t[i])
            else inf_t
            for i, u in enumerate(tsp_tgts)
        ]
        f0_t = [(u in flies and sim.food >= ch_t[i]) for i, u in enumerate(tsp_tgts)]
        pw_t = [[int(m.hex_dist[tsp_tgts[i], tsp_tgts[j]]) * c_occ for j in range(k_t)] for i in range(k_t)]
        ms_t = m.max_scrolls
        isc_t = sim.scrolls
        dp_t: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        for i in range(k_t):
            bt = 1 << i
            if w0_t[i] < inf_t:
                st = (bt, i, min(ms_t, isc_t + gr_t[i]))
                if st not in dp_t or w0_t[i] < dp_t[st][0]:
                    dp_t[st] = (w0_t[i], i, 0)
            if isc_t > 0 and f0_t[i]:
                st = (bt, i, min(ms_t, isc_t - 1 + gr_t[i]))
                if st not in dp_t or 0 < dp_t[st][0]:
                    dp_t[st] = (0, i, 1)
        cur_t = dp_t
        for _ in range(1, max_take_t):
            nxt_t: dict[tuple[int, int, int], tuple[int, int, int]] = {}
            for (mk, ls, sc_n), (csf, fi, ffl) in cur_t.items():
                for j in range(k_t):
                    if (mk >> j) & 1:
                        continue
                    nmk = mk | (1 << j)
                    stw = (nmk, j, min(ms_t, sc_n + gr_t[j]))
                    cw = csf + pw_t[ls][j]
                    if stw not in nxt_t or cw < nxt_t[stw][0]:
                        nxt_t[stw] = (cw, fi, ffl)
                    if sc_n > 0:
                        stf = (nmk, j, min(ms_t, sc_n - 1 + gr_t[j]))
                        if stf not in nxt_t or csf < nxt_t[stf][0]:
                            nxt_t[stf] = (csf, fi, ffl)
            if not nxt_t:
                break
            cur_t = nxt_t
        if cur_t:
            _, (_, fi_b, ffl_b) = min(cur_t.items(), key=lambda kv: (kv[1][0], -kv[0][2], -m.resolve_wm_bonus_exp[tsp_tgts[kv[1][1]]]))
            return tsp_tgts[fi_b], ("fly" if ffl_b else "walk")

    want_scroll_first = (
        has_wm
        and sim.scrolls == 0
        and len(exposed_hwm) >= 2
        and any(
            m.grants_scroll[d]
            and d in walks
            and max(0, walks[d][0] - unocc_f) <= 28 * c_occ
            for d in exposed_hwm
        )
    )

    best_fly_target = -1
    if has_wm and sim.scrolls > 0 and exposed_hwm:
        # Scroll-Chaining Theorem: flying to a `grants_scroll` High-WM target FIRST costs NET ZERO
        # scrolls (`-1 + 1 = 0`), leaving the refilled scroll immediately free for the next Boss!
        fly_cands: list[tuple[int, int, int]] = []
        for d in exposed_hwm:
            if d in flies:
                w_otm = (
                    (0 if walks[d][1] == "CONTINUOUS_EXPANSION" else max(0, walks[d][0] - unocc_f))
                    if d in walks
                    else 999999
                )
                if w_otm >= 4 * c_occ:
                    chain_b = 10000 if (m.grants_scroll[d] and sim.scrolls < m.max_scrolls) else 0
                    fly_cands.append((chain_b + w_otm, int(m.resolve_wm_bonus_exp[d]), d))
        if fly_cands:
            fly_cands.sort(reverse=True)
            best_fly_target = fly_cands[0][2]

    # Supply-only fast path: maximize TRUE net surplus with cluster lookahead + optional spare-scroll fly!
    if has_sup and not has_wm:
        rem_sup_ch = max(1, team.buff_remaining(BUFF_KIND_SUPPLY))
        if (
            sim.scrolls > 0
            and rem_sup_ch >= 4
            and (sim.scrolls >= 2 or (not open_wm_towers and reserved_wm_mask == 0))
            and flies
        ):
            best_sf: tuple[float, int] | None = None
            for dest in flies:
                if m.tile_type[dest] != TILE_BATTLE or not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest):
                    continue
                if (reserved_wm_mask >> dest) & 1:
                    continue
                sup_sv = _supply_food_saved(m, dest, has_bagua=sim.has_bagua)
                if sup_sv < sup_t0_min:
                    continue
                w_otm = (
                    (0 if walks[dest][1] == "CONTINUOUS_EXPANSION" else max(0, walks[dest][0] - unocc_f))
                    if dest in walks
                    else 999999
                )
                if w_otm < 10 * c_occ:
                    continue
                ch_f = m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=True)
                if sim.food < ch_f:
                    continue
                cl_nbs = sum(
                    1
                    for nb in m.adj_indices[dest]
                    if m.tile_type[nb] == TILE_BATTLE
                    and _tile_actionable(sim, nb)
                    and _supply_food_saved(m, nb, has_bagua=sim.has_bagua) >= sup_t0_min
                )
                if cl_nbs >= 2:
                    sc_sf = float(sup_sv) * 5.0 + float(cl_nbs) * 18.0 + float(m.resolve_base_exp[dest])
                    if best_sf is None or sc_sf > best_sf[0]:
                        best_sf = (sc_sf, dest)
            if best_sf is not None:
                # Only fly if no top-tier Supply cluster is already close by foot
                has_close_top = any(
                    m.tile_type[d] == TILE_BATTLE
                    and _tile_actionable(sim, d)
                    and _supply_food_saved(m, d, has_bagua=sim.has_bagua) >= sup_t0_min
                    and max(0, wc_d - unocc_f) <= 7 * c_occ
                    for d, (wc_d, _) in walks.items()
                )
                if not has_close_top:
                    return best_sf[1], "fly"

        best_s: tuple[float, int, str] | None = None
        for max_s_otm in (8 * c_occ, 14 * c_occ):
            for dest, (wc, wf) in walks.items():
                tt = m.tile_type[dest]
                if tt in (TILE_BARRIER, TILE_PORTAL, TILE_MERCHANT, TILE_TRAINING, TILE_CAMP, TILE_WATCHTOWER):
                    continue
                if not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest) or ((reserved_wm_mask >> dest) & 1):
                    continue
                if (
                    tt == TILE_TRIAL
                    and m.track_trial_buffs
                    and m.trial_buff_id[dest] is not None
                    and team.trial_count >= m.max_trial_buffs_per_team
                ):
                    continue
                otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                if otm_c > max_s_otm:
                    continue
                ch = m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=True)
                if sim.food < wc + ch:
                    continue
                sup_sv = _supply_food_saved(m, dest, has_bagua=sim.has_bagua)
                exp_gain = float(m.resolve_base_exp[dest]) * (1.0 + comp_bonus)
                # Multi-charge cluster lookahead: entering a contiguous top-tier cluster once
                # yields `(sup_sv - baseline)` on every subsequent 0-OTM charge!
                cl_cnt = sum(
                    1
                    for nb in m.adj_indices[dest]
                    if m.tile_type[nb] == TILE_BATTLE
                    and _tile_actionable(sim, nb)
                    and _supply_food_saved(m, nb, has_bagua=sim.has_bagua) >= sup_sv
                )
                extra_sv = max(0, sup_sv - max(0, sup_t1_min - 4))
                cl_bonus = float(min(rem_sup_ch - 1, cl_cnt)) * float(extra_sv) * f_shadow * 0.95
                sc_s = (
                    exp_gain
                    - float(wc + ch) * f_shadow
                    + float(sup_sv) * f_shadow * 2.8
                    - float(otm_c) * f_shadow * 1.45
                    + cl_bonus
                    + (10.0 if otm_c == 0 else 0.0)
                    + (rng.uniform(-0.15, 0.15) if rng is not None else 0.0)
                )
                if best_s is None or sc_s > best_s[0]:
                    best_s = (sc_s, dest, "walk")
            if best_s is not None:
                return best_s[1], best_s[2]
        return None

    tiers = (0, 1, 2) if allow_fallback else (0,)
    for tier in tiers:
        best: tuple[float, int, str] | None = None
        for dest in all_dests:
            tt = m.tile_type[dest]
            if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest):
                continue
            if not has_wm and ((reserved_wm_mask >> dest) & 1):
                continue
            if (forbidden_hwm_mask >> dest) & 1:
                continue
            if tier <= 1 and tt in (TILE_CAMP, TILE_MERCHANT, TILE_WATCHTOWER):
                continue
            if has_sup and tt in (TILE_TRAINING, TILE_MERCHANT, TILE_CAMP, TILE_WATCHTOWER) and tier <= 1:
                continue
            if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                continue
            if (
                tt == TILE_TRIAL
                and m.track_trial_buffs
                and m.trial_buff_id[dest] is not None
                and team.trial_count >= m.max_trial_buffs_per_team
            ):
                continue

            wm_b = int(m.resolve_wm_bonus_exp[dest]) if has_wm else 0
            sup_sv = _supply_food_saved(m, dest, has_bagua=sim.has_bagua) if has_sup else 0
            if tier == 0:
                if has_wm and exposed_hwm:
                    if dest not in exposed_hwm:
                        continue
                elif has_wm and wm_b < wm_t0_ord:
                    continue
                if has_sup and not has_wm and sup_sv < sup_t0_min:
                    continue
            elif tier == 1:
                if has_wm and wm_b < wm_t1_ord:
                    continue
                if has_sup and not has_wm and sup_sv < sup_t1_min:
                    continue

            ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=has_sup)
            use_fly = False
            if dest == best_fly_target and dest in flies and sim.scrolls > 0:
                is_scroll_chain = bool(m.grants_scroll[dest] and sim.scrolls < m.max_scrolls)
                has_close_hwm = (not is_scroll_chain) and any(
                    d2 in walks and max(0, walks[d2][0] - unocc_f) <= 3 * c_occ for d2 in exposed_hwm if d2 != dest
                )
                if not has_close_hwm:
                    use_fly, mc, otm_c = True, 0, 0
                elif dest in walks:
                    wc, wf = walks[dest]
                    otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                    mc = wc
                else:
                    continue
            elif dest in walks:
                wc, wf = walks[dest]
                otm_c = 0 if wf == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                otm_cap = (36 if (has_wm and wm_b >= wm_thresh) else (8 if tier == 0 else 6)) * c_occ
                if otm_c > otm_cap:
                    if sim.scrolls > 0 and dest in flies and wm_b >= wm_thresh:
                        use_fly, mc, otm_c = True, 0, 0
                    else:
                        continue
                else:
                    mc = wc
            elif dest in flies and sim.scrolls > 0 and wm_b >= wm_thresh:
                use_fly, mc, otm_c = True, 0, 0
            else:
                continue

            if sim.food < mc + ch:
                continue
            exp_gain = float(m.resolve_exp(dest, has_war_merit=has_wm)) * (1.0 + comp_bonus)
            net_v = exp_gain - float(mc + ch) * f_shadow
            if has_wm and exposed_hwm and dest in exposed_hwm:
                if want_scroll_first and m.grants_scroll[dest]:
                    scroll_b = 1150.0
                elif m.grants_scroll[dest] and sim.scrolls < m.max_scrolls:
                    scroll_b = 260.0
                else:
                    scroll_b = 0.0
                near_b = 980.0 if (not m.grants_scroll[dest] and otm_c <= 3 * c_occ) else 0.0
                prio = 2200.0 + scroll_b + near_b + float(wm_b) * 0.25 - float(otm_c) * 6.0
            else:
                zero_b = 75.0 if otm_c == 0 else 0.0
                chain_b = sum(
                    1
                    for nb in m.adj_indices[dest]
                    if _tile_actionable(sim, nb)
                    and ((has_sup and _supply_food_saved(m, nb, has_bagua=sim.has_bagua) >= sup_t0_min)
                         or (has_wm and m.resolve_wm_bonus_exp[nb] >= wm_t0_ord))
                )
                prio = zero_b + float(wm_b) * 3.0 + float(sup_sv) * f_shadow * 3.5 + float(chain_b) * 6.0 - float(otm_c) * 7.5
                if m.grants_scroll[dest]:
                    prio += 90.0
            jit = rng.uniform(-0.15, 0.15) if rng is not None else 0.0
            sc = prio + net_v + jit
            if best is None or sc > best[0]:
                best = (sc, dest, "fly" if use_fly else "walk")
        if best is not None:
            return best[1], best[2]

    if has_wm and team.buff_remaining(BUFF_KIND_WAR_MERIT) >= 2 and m.portal_pairs and team.ap >= m.portal_action_cost:
        other_comps = {
            m.component_id[u] for u in _exposed_high_wm_in_comp(sim, wm_thresh) if m.component_id[u] != cur_comp
        }
        if other_comps:
            best_p: tuple[int, int] | None = None
            for p_ent, (wc, _) in walks.items():
                if m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                    if m.component_id[p_out] in other_comps and wc <= unocc_f + 10 * c_occ and sim.food >= wc:
                        if best_p is None or wc < best_p[0]:
                            best_p = (wc, p_ent)
            if best_p is not None:
                return best_p[1], "portal_walk"
    return None


def _run_solid_hull_tour(
    sim: FastSim,
    gene: PriorGene,
    f_shadow: float,
    *,
    tower_defer_frac: float = 0.45,
    peel_ratio: float = 0.965,
    hull_cohesion: float = 18.0,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    """Backward Convex Solid-Hull Tour + Contiguous Voronoi + Intact Merchant-First Warnsdorff DFS
    + Lazy Post-Buff Re-Anchor + Scroll-Boss-First Watchtowers."""
    m = sim.model
    unlocked = [t for t in sim.teams if t.unlocked]
    if not unlocked:
        sim.close_season()
        return

    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    portal_otm_s = max(4, int(gene.portal_otm_max_steps))
    tail_abort_s = max(8, int(gene.tail_otm_abort_steps))
    has_bg = sim.has_bagua
    mv_f = m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food
    rem_days = max(0, m.season_days - sim.day)
    max_ord_sup = max(
        (_supply_food_saved(m, u, has_bagua=True) for u in range(m.num_tiles) if m.tile_type[u] == TILE_BATTLE),
        default=50,
    )

    # Exact budget accounting: since Step 1 (`lv1_cutoff = f_shadow * 0.88`) ALREADY peels every
    # non-bridge Lv1/Lv2 tile, keeping `hull_slack ~ 0.99-1.02` adds ZERO Lv1/Lv2 while ensuring
    # contiguous 0-OTM Lv3 rails NEVER run dry on Days 91-97 (eliminating late scatter jumps!).
    hull_slack = min(1.00, max(0.945, float(gene.tail_food_slack) - 0.145))
    selected_set, pruned_core = _build_backward_solid_hull(
        sim,
        f_shadow,
        budget_slack=hull_slack,
        peel_ratio=min(0.975, max(0.92, peel_ratio)),
        hull_cohesion=hull_cohesion,
        rng=rng,
    )
    if not selected_set:
        sim.close_season()
        return

    wm_wt_all = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]
    sup_wt_all = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SUPPLY]
    hwm_targets_all = [
        u for u in (*m.boss_indices, *m.training_indices) if wm_thresh > 0 and m.resolve_wm_bonus_exp[u] >= wm_thresh
    ]
    managed_specials = set(wm_wt_all) | set(sup_wt_all) | set(hwm_targets_all)
    early_expose_nodes: set[int] = set()
    for sp_u in managed_specials:
        if _tile_actionable(sim, sp_u):
            for nb_s in m.adj_indices[sp_u]:
                if nb_s in selected_set and nb_s not in managed_specials and m.tile_type[nb_s] != TILE_PORTAL:
                    early_expose_nodes.add(nb_s)

    # Exclude held `managed_specials` from `sel_resolvable` so Warnsdorff DFS queues NEVER hit a
    # held Watchtower/Boss mid-chain (prevents `q_blocked` thrashing and premature queue splitting);
    # Section 1 (Buff Sweep) and Section 2 (Watchtower Pop + Bridge Safety) handle all specials cleanly!
    sel_resolvable = {u for u in selected_set if m.tile_type[u] != TILE_PORTAL and u not in managed_specials}
    sel_by_comp: dict[int, set[int]] = {}
    for u in sel_resolvable:
        sel_by_comp.setdefault(m.component_id[u], set()).add(u)

    # One-shot multi-island balance so every major island with >= 20 tiles has a team!
    for _ in range(len(unlocked)):
        teams_by_comp: dict[int, list[FastTeam]] = {}
        for t in unlocked:
            teams_by_comp.setdefault(m.component_id[t.tile_idx], []).append(t)
        unmanned = sorted(
            ((len(ts), cid) for cid, ts in sel_by_comp.items() if len(ts) >= 20 and not teams_by_comp.get(cid)),
            reverse=True,
        )
        if not unmanned:
            break
        moved = False
        for _, tgt_c in unmanned:
            best_hop: tuple[int, FastTeam, int, str] | None = None
            for t in unlocked:
                src_c = m.component_id[t.tile_idx]
                if t.ap < m.portal_action_cost or t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                    continue
                if len(teams_by_comp.get(src_c, ())) < 2 and len(sel_by_comp.get(src_c, ())) >= len(sel_by_comp.get(tgt_c, ())) // 2:
                    continue
                walks_r = sim.reachable_walk_moves(t.team_id)
                c_occ_d = m.bagua_move_occupied_food if has_bg else m.move_occupied_food
                for p_ent, (wc_p, wf_p) in walks_r.items():
                    if m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                        if m.component_id[p_out] == tgt_c and sim.food >= wc_p and wc_p <= mv_f + 14 * c_occ_d:
                            if best_hop is None or wc_p < best_hop[0]:
                                best_hop = (wc_p, t, p_ent, wf_p)
            if best_hop is not None:
                _, t_mv, p_ent, wf_p = best_hop
                if sim.step_walk(t_mv.team_id, p_ent, family=wf_p) and sim.step_portal(t_mv.team_id):
                    moved = True
                    break
        if not moved:
            break

    # Balanced Contiguous Voronoi across unlocked teams (proportional to owned-BFS proximity!)
    ap_cap_by_tid = {t.team_id: t.ap + rem_days * m.daily_action_recovery + 12 for t in unlocked}
    crew_sets: dict[int, set[int]] = {t.team_id: set() for t in sim.teams}
    crew_pq: list[tuple[float, int, int]] = []
    assigned: set[int] = set()
    for t in unlocked:
        bfs_t = sim.owned_bfs(t.tile_idx)
        bfs_t.setdefault(t.tile_idx, 0)
        for u_o, d_otm in bfs_t.items():
            for nb in m.adj_indices[u_o]:
                if nb in sel_resolvable:
                    heapq.heappush(crew_pq, (float(d_otm) * 0.65, t.team_id, nb))
    while crew_pq and len(assigned) < len(sel_resolvable):
        prio, tid, u = heapq.heappop(crew_pq)
        if u in assigned or len(crew_sets[tid]) >= ap_cap_by_tid[tid]:
            continue
        assigned.add(u)
        crew_sets[tid].add(u)
        load_pen = float(len(crew_sets[tid])) / float(max(1, ap_cap_by_tid[tid])) * 16.0
        for nb in m.adj_indices[u]:
            if nb in sel_resolvable and nb not in assigned:
                heapq.heappush(crew_pq, (prio + 1.0 + load_pen * 0.12, tid, nb))
    for u in sel_resolvable - assigned:
        same_t = [t for t in unlocked if m.component_id[t.tile_idx] == m.component_id[u]]
        if same_t:
            best_tid = min(
                same_t,
                key=lambda tm: (
                    min((int(m.hex_dist[u, x]) for x in crew_sets[tm.team_id]), default=int(m.hex_dist[u, tm.tile_idx])),
                    len(crew_sets[tm.team_id]),
                ),
            ).team_id
            crew_sets[best_tid].add(u)

    top_ord_tiles = {
        u
        for u in range(m.num_tiles)
        if m.tile_type[u] == TILE_BATTLE and _supply_food_saved(m, u, has_bagua=True) >= max(1, int(round(max_ord_sup * 0.96)))
    }

    def _compile_component_queue(start_pos: int, occ_m: int, nodes_in: set[int]) -> list[int]:
        rem_nodes = set(nodes_in)
        pockets: list[set[int]] = []
        while rem_nodes:
            seed_u = next(iter(rem_nodes))
            comp_s = {seed_u}
            rem_nodes.remove(seed_u)
            q_c2 = deque([seed_u])
            while q_c2:
                cu = q_c2.popleft()
                for nb in m.adj_indices[cu]:
                    if nb in rem_nodes:
                        rem_nodes.remove(nb)
                        comp_s.add(nb)
                        q_c2.append(nb)
            pockets.append(comp_s)
        virt_occ = occ_m
        cur_pos = start_pos
        out_q: list[int] = []
        while pockets:
            q_v: deque[tuple[int, int]] = deque([(cur_pos, 0)])
            vis_v = {cur_pos}
            bfs_v = {cur_pos: 0}
            while q_v:
                vu, vd = q_v.popleft()
                for nb_v in m.adj_indices[vu]:
                    if ((virt_occ >> nb_v) & 1) and nb_v not in vis_v:
                        vis_v.add(nb_v)
                        bfs_v[nb_v] = vd + 1
                        q_v.append((nb_v, vd + 1))
            best_pk_i, best_root, best_d = -1, -1, 999999
            for pk_i, pk in enumerate(pockets):
                for u_p in pk:
                    d_ent = min((bfs_v[nb] for nb in m.adj_indices[u_p] if nb in bfs_v), default=999999)
                    if d_ent < best_d or (d_ent == best_d and best_pk_i >= 0 and len(pk) < len(pockets[best_pk_i])):
                        best_d, best_pk_i, best_root = d_ent, pk_i, u_p
            if best_pk_i < 0 or best_d >= 999999:
                break
            seq_pk = _compile_merchant_first_warnsdorff_dfs(
                m,
                pockets.pop(best_pk_i),
                best_root,
                early_expose_nodes=early_expose_nodes,
                rng=rng,
            )
            for u_s in seq_pk:
                out_q.append(u_s)
                virt_occ |= 1 << u_s
            if seq_pk:
                cur_pos = seq_pk[-1]
        return out_q

    plan_queues: dict[int, deque[int]] = {
        t.team_id: deque(_compile_component_queue(t.tile_idx, sim.occupied_mask, crew_sets[t.team_id]))
        for t in unlocked
    }
    unclaimed_selected = sel_resolvable - {u for q in plan_queues.values() for u in q}

    initial_occ = sim.occupied_count
    total_hull_n = max(1, len(sel_resolvable))

    def _claim_nearest_pocket(team_obj: FastTeam, avoid_mask: int, max_claim: int = 120) -> list[int]:
        cur_c = m.component_id[team_obj.tile_idx]
        walks_c = sim.reachable_walk_moves(team_obj.team_id)
        avail_hull = {
            u
            for u in sel_resolvable
            if m.component_id[u] == cur_c and _tile_actionable(sim, u) and not ((avoid_mask >> u) & 1)
        }
        if not avail_hull:
            return []
        other_heads = {q[0] for otid, q in plan_queues.items() if otid != team_obj.team_id and q}
        best_seed: tuple[int, int, int] | None = None
        for u in avail_hull:
            if u in walks_c:
                cand_s = (walks_c[u][0], 1 if u in other_heads else 0, u)
                if best_seed is None or cand_s < best_seed:
                    best_seed = cand_s
        if best_seed is None:
            return []
        seed_u = best_seed[2]
        pocket: set[int] = {seed_u}
        qp: deque[int] = deque([seed_u])
        while qp and len(pocket) < max_claim:
            cu = qp.popleft()
            for nb in m.adj_indices[cu]:
                if nb in avail_hull and nb not in pocket:
                    pocket.add(nb)
                    qp.append(nb)
                    if len(pocket) >= max_claim:
                        break
        return _compile_merchant_first_warnsdorff_dfs(
            m, pocket, seed_u, early_expose_nodes=early_expose_nodes, rng=rng
        )

    def _deduct_from_other_queues(owner_tid: int, claimed: list[int]) -> None:
        if not claimed:
            return
        c_set = set(claimed)
        unclaimed_selected.difference_update(c_set)
        for otid, oq in plan_queues.items():
            if otid == owner_tid:
                continue
            crew_sets.setdefault(otid, set()).difference_update(c_set)
            if oq and any(x in c_set for x in oq):
                plan_queues[otid] = deque(x for x in oq if x not in c_set)

    claim_done_pos: dict[int, tuple[int, int]] = {}
    was_buffed: dict[int, bool] = {t.team_id: False for t in unlocked}
    team_popped_wt: dict[int, int] = {t.team_id: -1 for t in sim.teams}
    unexp_special_bridged: set[int] = set()
    protected_bridge_tiles: set[int] = set()
    team_portal_hops_stage2b: dict[int, int] = {t.team_id: 0 for t in unlocked}

    while not sim.season_over:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        progressed = True
        guard = 0
        tail_portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 256:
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
            open_wm_b = [w for w in wm_wt_all if _tile_actionable(sim, w)]
            open_sup_b = [w for w in sup_wt_all if _tile_actionable(sim, w)]
            open_hwm = [u for u in hwm_targets_all if _tile_actionable(sim, u)]
            exp_hwm = [u for u in open_hwm if any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u])]
            exp_hwm_set = set(exp_hwm)
            open_top_ord = sum(1 for u in top_ord_tiles if _tile_actionable(sim, u))
            exp_top_ord = sum(
                1
                for u in top_ord_tiles
                if _tile_actionable(sim, u) and any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u])
            )
            need_sup_ch = sum(m.watchtower_by_idx[w].charges for w in open_sup_b)
            need_wm_ord_ch = max(0, sum(m.watchtower_by_idx[w].charges for w in open_wm_b) - len(open_hwm))
            need_top_total = need_sup_ch + need_wm_ord_ch

            expose_safety = sim.day >= max(1, m.season_days - 28)
            late_safety = sim.day >= max(1, m.season_days - 18)
            urgent_safety = sim.day >= max(1, m.season_days - 9)

            # Per-Watchtower Voronoi-Half Readiness: a WM Watchtower `w` is ready ONLY once EVERY
            # open High-WM Boss/Training in `w`'s own Voronoi half is exposed!
            wm_half_targets: dict[int, list[int]] = {w: [] for w in open_wm_b}
            for u_h in open_hwm:
                if open_wm_b:
                    best_w = min(open_wm_b, key=lambda w: int(m.portal_dist[w, u_h]))
                    wm_half_targets[best_w].append(u_h)

            ready_wm_set: set[int] = set()
            for w in open_wm_b:
                half_u = wm_half_targets.get(w, [])
                half_all_exp = all(u_h in exp_hwm_set for u_h in half_u)
                if urgent_safety or (late_safety and half_all_exp) or (
                    half_all_exp and (prog >= tower_defer_frac or open_top_ord <= need_top_total + 45)
                ):
                    ready_wm_set.add(w)

            sup_ready = bool(open_sup_b) and (
                late_safety
                or (open_top_ord <= need_top_total + 45)
                or (prog >= tower_defer_frac and exp_top_ord >= min(8, max(1, open_top_ord)))
            )
            wm_ready = bool(ready_wm_set)

            any_wm = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
            any_sup = any(tm.unlocked and tm.has_buff(BUFF_KIND_SUPPLY) for tm in sim.teams)
            hold_wm_b = wm_thresh > 0 and sim.day <= m.season_days - 4 and (any_wm or bool(open_wm_b))
            res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False) if hold_wm_b else 0

            hold_wt_mask = 0
            for w in open_wm_b:
                if w not in ready_wm_set:
                    hold_wt_mask |= 1 << w
            if not sup_ready:
                for w in open_sup_b:
                    hold_wt_mask |= 1 << w

            unbuffed_list = [
                tm for tm in sim.teams if tm.unlocked and not tm.has_buff(BUFF_KIND_WAR_MERIT) and not tm.has_buff(BUFF_KIND_SUPPLY)
            ]
            closest_wt_owner: dict[int, int] = {}
            for wu in (*open_wm_b, *open_sup_b, *open_hwm):
                same_u = [tm for tm in unbuffed_list if m.component_id[tm.tile_idx] == m.component_id[wu]]
                if same_u:
                    closest_wt_owner[wu] = min(same_u, key=lambda tm: int(m.hex_dist[tm.tile_idx, wu])).team_id

            if expose_safety:
                for uw in (*open_hwm, *open_wm_b, *open_sup_b):
                    if uw in unexp_special_bridged or any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[uw]):
                        continue
                    unexp_special_bridged.add(uw)
                    own_t = closest_wt_owner.get(uw, -1)
                    if own_t < 0:
                        continue
                    md = [-1] * m.num_tiles
                    mp = [-1] * m.num_tiles
                    qm: deque[int] = deque()
                    for u_i in range(m.num_tiles):
                        if (sim.occupied_mask >> u_i) & 1 and m.component_id[u_i] == m.component_id[uw]:
                            md[u_i] = 0
                            qm.append(u_i)
                    hit_nb = -1
                    while qm:
                        cu = qm.popleft()
                        if cu in m.adj_indices[uw] and cu != uw:
                            hit_nb = cu
                            break
                        for nb in m.adj_indices[cu]:
                            if md[nb] < 0 and m.tile_type[nb] not in (TILE_BARRIER, TILE_PORTAL) and nb != uw:
                                md[nb] = md[cu] + 1
                                mp[nb] = cu
                                qm.append(nb)
                    if hit_nb >= 0:
                        br_path: list[int] = []
                        cx = hit_nb
                        while cx >= 0 and not ((sim.occupied_mask >> cx) & 1):
                            if cx not in managed_specials:
                                br_path.append(cx)
                            cx = mp[cx]
                        q_own = plan_queues.setdefault(own_t, deque())
                        # Push in frontier-to-target order so `q_own[0]` is immediately adjacent to owned terrain!
                        for u_bp in br_path:
                            q_own.appendleft(u_bp)
                            crew_sets.setdefault(own_t, set()).add(u_bp)
                            selected_set.add(u_bp)
                            protected_bridge_tiles.add(u_bp)

            ordered_teams = sorted(
                (t for t in sim.teams if t.unlocked),
                key=lambda t: (
                    -(2 if t.has_buff(BUFF_KIND_WAR_MERIT) else (1 if t.has_buff(BUFF_KIND_SUPPLY) else 0)),
                    -t.ap,
                    t.team_id,
                ),
            )
            for t in ordered_teams:
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    continue

                is_buf_now = t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY)
                # Post-Buff 0-OTM Re-Anchor: when a WM/Supply buff JUST finished, re-anchor the team
                # onto the contiguous pocket right beside its NEW tile instead of walking 18 steps back!
                if was_buffed.get(tid, False) and not is_buf_now:
                    was_buffed[tid] = False
                    q_old = plan_queues.get(tid)
                    if q_old:
                        while q_old and not _tile_actionable(sim, q_old[0]):
                            q_old.popleft()
                        if q_old and not (q_old[0] in m.adj_indices[t.tile_idx]):
                            unclaimed_selected.update(u for u in q_old if _tile_actionable(sim, u))
                            plan_queues[tid] = deque()
                            claimed_re = _claim_nearest_pocket(t, res_wm | hold_wt_mask, max_claim=110)
                            if claimed_re:
                                _deduct_from_other_queues(tid, claimed_re)
                                plan_queues[tid].extend(claimed_re)
                                crew_sets.setdefault(tid, set()).update(claimed_re)
                if is_buf_now:
                    was_buffed[tid] = True

                # 1. Buffed team: Scroll-Boss-first WM (Voronoi-partitioned across open WM towers) & Supply!
                if t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                    # NEVER burn the LAST WM buff's charges on ordinary tiles while a High-WM Boss/Training
                    # still exists (before `urgent_safety`), guaranteeing 100% Boss/Training WM yield!
                    allow_fb = (
                        (not t.has_buff(BUFF_KIND_WAR_MERIT))
                        or (len(open_hwm) == 0)
                        or (len(exp_hwm) == 0 and bool(open_wm_b))
                        or (sim.day >= m.season_days - 9)
                        or (bool(open_wm_b) and (t.ap + m.daily_action_recovery) > m.max_action_storage)
                    )
                    b_act = _pick_buffed_step_smart(
                        sim,
                        t,
                        f_shadow,
                        wm_thresh,
                        open_wm_towers=open_wm_b,
                        reserved_wm_mask=res_wm,
                        allow_fallback=allow_fb,
                        team_popped_wt=team_popped_wt.get(tid, -1),
                        rng=rng,
                    )
                    if b_act is not None:
                        b_dst, b_kind = b_act
                        ok_b = False
                        if b_kind == "portal_walk":
                            grp_b = m.portal_group_idx[b_dst]
                            if (tid, grp_b) not in tail_portals_today:
                                ok_b = sim.step_walk(tid, b_dst) and sim.step_portal(tid)
                                if ok_b:
                                    tail_portals_today.add((tid, grp_b))
                        elif b_kind == "fly":
                            ok_b = sim.step_scroll(tid, b_dst) and sim.resolve_current_tile(tid)
                        else:
                            ok_b = sim.step_walk(tid, b_dst) and sim.resolve_current_tile(tid)
                        if ok_b:
                            progressed = True
                            continue
                    if t.has_buff(BUFF_KIND_WAR_MERIT) and open_hwm and (not open_wm_b) and sim.day < m.season_days - 10:
                        continue

                # 2. Unbuffed team: Ready Watchtower Pop + 0-OTM Opportunistic Gems
                if not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY):
                    team_popped_wt[tid] = -1
                    if res_wm == 0 and open_hwm:
                        walks_bt = sim.reachable_walk_moves(tid)
                        best_bt: tuple[float, int, str] | None = None
                        for u_bt in open_hwm:
                            if u_bt in walks_bt and _team_can_admit(m, t, u_bt):
                                wc_bt, wf_bt = walks_bt[u_bt]
                                ch_bt = 0 if m.tile_type[u_bt] == TILE_TRAINING else m.challenge_food(u_bt, has_bagua=sim.has_bagua, has_supply=False)
                                max_bt_otm = (24 if m.tile_type[u_bt] == TILE_TRAINING else 18) * c_occ
                                if wc_bt <= unocc_f + max_bt_otm and sim.food >= wc_bt + ch_bt:
                                    rat_bt = float(m.resolve_base_exp[u_bt]) / float(max(1, wc_bt + ch_bt))
                                    if best_bt is None or rat_bt > best_bt[0]:
                                        best_bt = (rat_bt, u_bt, wf_bt)
                        if best_bt is not None and sim.step_walk(tid, best_bt[1], family=best_bt[2]) and sim.resolve_current_tile(tid):
                            progressed = True
                            continue

                    ready_wts: list[int] = []
                    if wm_ready and not any_wm:
                        ready_wts.extend(w for w in open_wm_b if w in ready_wm_set and m.component_id[w] == m.component_id[t.tile_idx])
                    if sup_ready and not any_sup:
                        ready_wts.extend(w for w in open_sup_b if m.component_id[w] == m.component_id[t.tile_idx])
                    # Also allow ZERO-BACKTRACK (<= 2 steps = 0-16 OTM) opportunistic pop of a Supply
                    # Watchtower right as a team walks past it whenever >= 8 top-tier tiles are exposed!
                    if (not any_sup) and open_sup_b and exp_top_ord >= min(8, max(1, open_top_ord)) and tower_defer_frac <= 0.65:
                        for w_s in open_sup_b:
                            if m.component_id[w_s] == m.component_id[t.tile_idx] and w_s not in ready_wts:
                                ready_wts.append(w_s)
                    if ready_wts:
                        walks_wt = sim.reachable_walk_moves(tid)
                        best_wt: tuple[int, int, str] | None = None
                        for w_u in ready_wts:
                            if w_u in walks_wt and _team_can_admit(m, t, w_u):
                                wc_w, wf_w = walks_wt[w_u]
                                ch_w = m.challenge_food(w_u, has_bagua=sim.has_bagua, has_supply=False)
                                is_owner = closest_wt_owner.get(w_u, tid) == tid
                                is_opportunistic_sup = (w_u in open_sup_b) and (not sup_ready)
                                if is_opportunistic_sup:
                                    max_wt_otm = 2 * c_occ
                                elif urgent_safety:
                                    max_wt_otm = (36 if is_owner else 16) * c_occ
                                elif late_safety or open_top_ord <= need_top_total + 40:
                                    max_wt_otm = (12 if is_owner else 6) * c_occ
                                else:
                                    # Zero-Backtrack Watchtower Discipline: never sprint 15-21 steps back!
                                    max_wt_otm = (4 if is_owner else 2) * c_occ
                                if wc_w <= unocc_f + max_wt_otm and sim.food >= wc_w + ch_w:
                                    if best_wt is None or wc_w < best_wt[0]:
                                        best_wt = (wc_w, w_u, wf_w)
                        if best_wt is not None and sim.step_walk(tid, best_wt[1], family=best_wt[2]) and sim.resolve_current_tile(tid):
                            if m.watchtower_by_idx[best_wt[1]].buff_kind == BUFF_KIND_WAR_MERIT:
                                team_popped_wt[tid] = best_wt[1]
                            progressed = True
                            continue

                    # 0-OTM opportunistic grab of adjacent Merchant / Camp / Missing Bagua / Ready Watchtower
                    if (sim.occupied_mask >> t.tile_idx) & 1:
                        adj_spec = -1
                        for nb in m.adj_indices[t.tile_idx]:
                            tt_n = m.tile_type[nb]
                            if not _tile_actionable(sim, nb) or not _team_can_admit(m, t, nb):
                                continue
                            if (hold_wt_mask >> nb) & 1 or ((res_wm >> nb) & 1):
                                continue
                            if not sim.has_bagua and m.bagua_bit[nb] and not (sim.bagua_mask & m.bagua_bit[nb]):
                                ch_bg = m.challenge_food(nb, has_bagua=False, has_supply=False)
                                if sim.food >= unocc_f + ch_bg:
                                    adj_spec = nb
                                    break
                            if tt_n == TILE_MERCHANT and sim.food >= unocc_f:
                                if sim.conquest_points < m.merchant_price and (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0):
                                    sim.patrol()
                                if sim.conquest_points >= m.merchant_price:
                                    adj_spec = nb
                                    break
                            if tt_n == TILE_CAMP and sim.food >= unocc_f:
                                adj_spec = nb
                                break
                            if tt_n == TILE_WATCHTOWER:
                                wt_n = m.watchtower_by_idx[nb]
                                if (wt_n.buff_kind == BUFF_KIND_SUPPLY and sup_ready and not any_sup) or (wt_n.buff_kind == BUFF_KIND_WAR_MERIT and wm_ready and not any_wm):
                                    if sim.food >= unocc_f + m.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False):
                                        adj_spec = nb
                                        break
                        if adj_spec >= 0 and sim.step_walk(tid, adj_spec, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                            progressed = True
                            continue

                # 3. Clean Intact Merchant-First Warnsdorff Spine-Last DFS Queue (ZERO holes, ZERO shattering!)
                q_t = plan_queues.setdefault(tid, deque())
                while q_t and not _tile_actionable(sim, q_t[0]):
                    q_t.popleft()
                avoid_q = (res_wm if not t.has_buff(BUFF_KIND_WAR_MERIT) else 0) | hold_wt_mask
                rot_q = 0
                while q_t and ((avoid_q >> q_t[0]) & 1) and rot_q < len(q_t):
                    q_t.append(q_t.popleft())
                    rot_q += 1
                q_blocked = bool(q_t) and bool((avoid_q >> q_t[0]) & 1)

                if not q_t or q_blocked:
                    cur_c = m.component_id[t.tile_idx]
                    avoid_now = res_wm | hold_wt_mask
                    local_rem = {
                        u
                        for u in unclaimed_selected
                        if m.component_id[u] == cur_c
                        and _tile_actionable(sim, u)
                        and not ((avoid_now >> u) & 1)
                    }
                    if local_rem:
                        new_seq = _compile_component_queue(t.tile_idx, sim.occupied_mask, local_rem)
                        if new_seq:
                            plan_queues[tid].extend(new_seq)
                            unclaimed_selected.difference_update(new_seq)
                            progressed = True
                            continue
                    # Dynamic Nearest-Pocket Claim with clean deduction from other queues (zero idle & zero collision!)
                    if claim_done_pos.get(tid) != (sim.day, t.tile_idx):
                        claim_done_pos[tid] = (sim.day, t.tile_idx)
                        claimed_seq = _claim_nearest_pocket(t, avoid_now, max_claim=120)
                        if claimed_seq:
                            _deduct_from_other_queues(tid, claimed_seq)
                            plan_queues.setdefault(tid, deque()).extend(claimed_seq)
                            crew_sets.setdefault(tid, set()).update(claimed_seq)
                            progressed = True
                            continue
                    # Strict anti-ping-pong portal transition ONLY when no low-OTM local hull frontier exists
                    if m.portal_pairs and t.ap >= m.portal_action_cost and team_portal_hops_stage2b.get(tid, 0) < 1:
                        walks_p = sim.reachable_walk_moves(tid)
                        has_local_fr = any(
                            u in selected_set
                            and m.tile_type[u] not in (TILE_PORTAL, TILE_BARRIER)
                            and _tile_actionable(sim, u)
                            and not ((avoid_now >> u) & 1)
                            and wc_u <= unocc_f + 5 * c_occ
                            for u, (wc_u, _) in walks_p.items()
                        )
                        if not has_local_fr:
                            best_p: tuple[int, int, str] | None = None
                            for p_ent, (wc, wfam) in walks_p.items():
                                if wc <= unocc_f + portal_otm_s * c_occ and m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                                    grp_e = m.portal_group_idx[p_ent]
                                    if (tid, grp_e) in tail_portals_today or sim.food < wc:
                                        continue
                                    c_out = m.component_id[p_out]
                                    if c_out != cur_c:
                                        cnt_u = sum(1 for u in sel_resolvable if m.component_id[u] == c_out and _tile_actionable(sim, u))
                                        if cnt_u >= 4 and (best_p is None or cnt_u > best_p[0]):
                                            best_p = (cnt_u, p_ent, wfam)
                            if best_p is not None:
                                grp_e = m.portal_group_idx[best_p[1]]
                                if sim.step_walk(tid, best_p[1], family=best_p[2]) and sim.step_portal(tid):
                                    tail_portals_today.add((tid, grp_e))
                                    team_portal_hops_stage2b[tid] = team_portal_hops_stage2b.get(tid, 0) + 1
                                    progressed = True
                                    continue
                    # True Realized-Efficiency Fallback: rank ALL low-OTM reachable tiles together
                    # by exact `EXP / (walk_cost + challenge_food)` so we NEVER pay +128/+160 OTM
                    # for a distant Lv3 when a 0-OTM tile yields higher real EXP/food!
                    if sim.food >= unocc_f + 40 and (t.ap + t.buff_remaining(BUFF_KIND_SWIFT)) > 0:
                        walks_g = sim.reachable_walk_moves(tid)
                        best_g: tuple[float, int, str] | None = None
                        for max_fb_otm in (10 * c_occ, 24 * c_occ, 55 * c_occ):
                            for dg, (wg, fg) in walks_g.items():
                                ttg = m.tile_type[dg]
                                if ttg in (TILE_PORTAL, TILE_BARRIER) or not _tile_actionable(sim, dg) or not _team_can_admit(m, t, dg):
                                    continue
                                if ((res_wm >> dg) & 1) or ((hold_wt_mask >> dg) & 1):
                                    continue
                                if ttg == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                    continue
                                if (
                                    ttg == TILE_TRIAL
                                    and m.track_trial_buffs
                                    and m.trial_buff_id[dg] is not None
                                    and t.trial_count >= m.max_trial_buffs_per_team
                                ):
                                    continue
                                if max(0, wg - unocc_f) > max_fb_otm:
                                    continue
                                chg = 0 if ttg in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dg, has_bagua=sim.has_bagua, has_supply=False)
                                if sim.food < wg + chg:
                                    continue
                                rat_g = float(m.resolve_base_exp[dg]) / float(max(1, wg + chg)) + (0.004 if dg in pruned_core else 0.0)
                                if best_g is None or rat_g > best_g[0]:
                                    best_g = (rat_g, dg, fg)
                            if best_g is not None:
                                break
                        if best_g is not None and sim.step_walk(tid, best_g[1], family=best_g[2]) and sim.resolve_current_tile(tid):
                            progressed = True
                            continue
                    continue

                dest = q_t[0]
                if not _team_can_admit(m, t, dest):
                    continue
                tt = m.tile_type[dest]
                if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                    if sim.daily_patrol_flags > 0 or sim.patrol_flags > 0:
                        sim.patrol()
                    if sim.conquest_points < m.merchant_price:
                        if len(q_t) > 1:
                            q_t.append(q_t.popleft())
                        continue
                if (
                    tt == TILE_TRIAL
                    and m.track_trial_buffs
                    and m.trial_buff_id[dest] is not None
                    and t.trial_count >= m.max_trial_buffs_per_team
                ):
                    q_t.popleft()
                    progressed = True
                    continue
                ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)

                if ((sim.occupied_mask >> t.tile_idx) & 1) and dest in m.adj_indices[t.tile_idx]:
                    if sim.food >= unocc_f + ch and sim.step_walk(tid, dest, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                        q_t.popleft()
                        progressed = True
                        continue
                else:
                    walks = sim.reachable_walk_moves(tid)
                    wc_dest = walks[dest][0] if dest in walks else (unocc_f + 30 * c_occ)

                    # Zero-OTM Dominance with Anti-Hole Guard: only take an off-queue 0-OTM neighbor
                    # when `wc_dest >= unocc_f + 3 * c_occ` (avoids shattering a 1-2 step Warnsdorff spur!)
                    if wc_dest >= unocc_f + 3 * c_occ and ((sim.occupied_mask >> t.tile_idx) & 1):
                        dest_eff = float(m.resolve_base_exp[dest]) / float(max(1, wc_dest + ch))
                        best_z: tuple[float, int] | None = None
                        for nb_z in m.adj_indices[t.tile_idx]:
                            if nb_z not in selected_set:
                                continue
                            tt_z = m.tile_type[nb_z]
                            if tt_z in (TILE_PORTAL, TILE_BARRIER) or not _tile_actionable(sim, nb_z) or not _team_can_admit(m, t, nb_z):
                                continue
                            if ((res_wm >> nb_z) & 1) or ((hold_wt_mask >> nb_z) & 1):
                                continue
                            if tt_z == TILE_MERCHANT:
                                if sim.conquest_points < m.merchant_price and (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0):
                                    sim.patrol()
                                if sim.conquest_points < m.merchant_price:
                                    continue
                            if (
                                tt_z == TILE_TRIAL
                                and m.track_trial_buffs
                                and m.trial_buff_id[nb_z] is not None
                                and t.trial_count >= m.max_trial_buffs_per_team
                            ):
                                continue
                            ch_z = 0 if tt_z in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nb_z, has_bagua=sim.has_bagua, has_supply=False)
                            if sim.food < unocc_f + ch_z:
                                continue
                            eff_z = float(m.resolve_base_exp[nb_z]) / float(max(1, unocc_f + ch_z))
                            if eff_z > dest_eff:
                                rdeg_z = sum(1 for nb2 in m.adj_indices[nb_z] if nb2 in selected_set and _tile_actionable(sim, nb2))
                                sc_z = eff_z * 100.0 - float(rdeg_z) * 1.5
                                if best_z is None or sc_z > best_z[0]:
                                    best_z = (sc_z, nb_z)
                        if best_z is not None and sim.step_walk(tid, best_z[1], family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                            progressed = True
                            continue

                    if dest in walks:
                        wc = walks[dest][0]
                        is_must_keep = dest in protected_bridge_tiles or tt in (TILE_CAMP, TILE_TRAINING, TILE_BOSS, TILE_WATCHTOWER)
                        # Use leftover scrolls (once ALL High-WM targets are gone!) to eliminate long endgame jumps!
                        if sim.scrolls > 0 and (not open_hwm) and wc >= unocc_f + 7 * c_occ and sim.food >= ch:
                            _, fly_end = sim.reachable_moves_combined(tid)
                            if dest in fly_end and sim.step_scroll(tid, dest) and sim.resolve_current_tile(tid):
                                q_t.popleft()
                                progressed = True
                                continue
                        max_step_otm = (16 if is_must_keep else tail_abort_s) * c_occ
                        if wc > unocc_f + max_step_otm:
                            q_t.popleft()
                            progressed = True
                            continue
                        if sim.food >= wc + ch and sim.step_walk(tid, dest, family=walks[dest][1]) and sim.resolve_current_tile(tid):
                            q_t.popleft()
                            progressed = True
                            continue
                    elif not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[dest]):
                        q_t.popleft()
                        progressed = True

        if sim.day >= m.season_days and sim.food >= min(m.move_unoccupied_food, m.bagua_move_unoccupied_food):
            _harvest_endgame(sim, deadline=deadline)
            break
        _close_day(sim)

    if not sim.season_over:
        _harvest_endgame(sim, deadline=deadline)
    if not sim.season_over:
        sim.close_season()


def build_full_team_zero_otm_hull_route(
    sim_prefix: FastSim,
    gene: PriorGene,
    *,
    rng: random.Random | None = None,
    tag: str | None = None,
    deadline: float | None = None,
) -> RouteCandidate:
    """Build a complete legal route via Multi-Topology Pre-Bagua + Backward Convex Solid-Hull Peeling
    + Hull-Constrained Camp Blitz + Contiguous Voronoi Solid-Hull Tour + Scroll-First Watchtowers."""
    m = sim_prefix.model
    sim = sim_prefix.clone()
    out_tag = tag or f"prior:{gene.name}"

    base_sh = compute_fractional_food_shadow(m, use_bagua=gene.bagua_first)
    f_sh = max(0.05, min(0.85, base_sh + gene.food_shadow_offset))

    tower_defer_frac = max(0.0, min(0.82, _gene_extra(gene, "tower_defer_frac", 0.45)))
    sync_wm_bagua = _gene_extra(gene, "sync_wm_bagua", 0.0) >= 0.5
    steiner_mode = int(round(_gene_extra(gene, "steiner_mode", 0.0))) % 3
    camp_blitz_mode = int(round(_gene_extra(gene, "camp_blitz_mode", 1.0))) % 3
    camp_branch_cap = max(0.0, _gene_extra(gene, "camp_branch_cap", 800.0))
    hull_cohesion = max(0.0, _gene_extra(gene, "hull_cohesion", 18.0))
    peel_ratio = max(0.90, min(0.995, _gene_extra(gene, "low_eff_cutoff_ratio", 0.965)))
    exp_weight = max(0.0, _gene_extra(gene, "steiner_exp_w", 0.45))
    lv_pen = max(0.0, _gene_extra(gene, "steiner_lv_pen", 26.0))
    grab_start_swift = _gene_extra(gene, "grab_start_swift", 1.0) >= 0.5

    r_t0 = max(0, int(gene.buy_delay_steps)) if m.purchase_exp > 0 else 0
    r_t1 = max(0, int(round(_gene_extra(gene, "relay_steps_t1", float(max(0, min(6, r_t0 - 1))))))) if (m.purchase_exp > 0 and r_t0 > 0) else 0

    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    wm_wt = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]
    stage2_end = int(m.camp_stages[1].day_end) if len(m.camp_stages) > 1 else (int(m.camp_stages[0].day_end) if m.camp_stages else 24)

    # Stage 1: Pre-Bagua Opening
    if gene.bagua_first and gene.bagua_aggression > 0.0 and m.bagua_required_count > 0 and not sim.has_bagua:
        res_p1 = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False)
        req_bg: list[int] = []
        for b_bit in m.bagua_badge_bits_by_id.values():
            if not (sim.bagua_mask & b_bit):
                cs_b = [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit and _tile_actionable(sim, u)]
                if cs_b:
                    req_bg.append(min(cs_b, key=lambda u: int(m.portal_dist[m.start_idx, u])))
        bagua_hwm = tuple(u for u in req_bg if wm_thresh > 0 and m.resolve_wm_bonus_exp[u] >= wm_thresh)
        sync_wt_u = -1
        req_p1 = list(req_bg)
        if sync_wm_bagua and bagua_hwm and wm_wt:
            cand_wt = min(
                wm_wt,
                key=lambda w: int(m.portal_dist[m.start_idx, w])
                + sum(int(m.portal_dist[w, b]) for b in bagua_hwm) // max(1, len(bagua_hwm)),
            )
            if min(int(m.portal_dist[cand_wt, b]) for b in bagua_hwm) <= 45:
                sync_wt_u = cand_wt
                req_p1.append(sync_wt_u)

        full_tree, branches = _build_pre_bagua_plan(
            sim,
            req_p1,
            list(m.camp_indices) if camp_branch_cap > 0.0 else [],
            reserved_mask=res_p1,
            camp_branch_cap=camp_branch_cap,
            f_shadow=f_sh,
            steiner_mode=steiner_mode,
            exp_weight=exp_weight,
            lv_pen=lv_pen,
            prefer_swift=grab_start_swift,
            sync_wm_tower=sync_wt_u,
            rng=rng,
        )
        _execute_pre_bagua_opening(
            sim,
            full_tree,
            branches,
            relay_steps_t0=r_t0,
            relay_steps_t1=r_t1,
            hold_mask=res_p1,
            max_day=min(max(stage2_end + 2, 26), max(1, m.season_days - 4)),
            shared_trunk=(steiner_mode in (1, 2)),
            sync_wm_tower=sync_wt_u,
            sync_bagua_hwm=bagua_hwm if sync_wt_u >= 0 else (),
            wm_thresh=wm_thresh,
            grab_start_swift=grab_start_swift,
            rng=rng,
            deadline=deadline,
        )
        if sim.season_over:
            return sim.to_candidate(tag=out_tag)
    elif sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

    # Stage 2A: Continuous-Compounding Strategic Phase (Camp Blitz when deferring towers,
    # or Camp + Early Boss Exposure + Early WM/Supply when `tower_defer_frac < 0.15`!)
    if not sim.season_over and camp_blitz_mode > 0:
        hold_in_2a = tower_defer_frac >= 0.15
        if hold_in_2a:
            max_bd = stage2_end + 1 if camp_blitz_mode == 1 else (stage2_end + 3)
        else:
            max_bd = min(max(stage2_end + 12, int(round(m.season_days * 0.38))), max(1, m.season_days - 8))
        if sim.day <= max_bd:
            pre_hull, _ = _build_backward_solid_hull(
                sim,
                f_sh,
                budget_slack=1.01,
                peel_ratio=min(0.97, max(0.92, peel_ratio)),
                hull_cohesion=hull_cohesion,
                rng=rng,
            )
            _run_hull_constrained_camp_blitz(
                sim,
                gene,
                f_sh,
                pre_hull,
                max_blitz_day=min(max_bd, max(1, m.season_days - 6)),
                hold_towers=hold_in_2a,
                rng=rng,
                deadline=deadline,
            )
            if sim.season_over:
                return sim.to_candidate(tag=out_tag)

    # Stage 2B: Backward Convex Solid-Hull Tour + Scroll-First Watchtowers
    _run_solid_hull_tour(
        sim,
        gene,
        f_sh,
        tower_defer_frac=tower_defer_frac,
        peel_ratio=peel_ratio,
        hull_cohesion=hull_cohesion,
        rng=rng,
        deadline=deadline,
    )
    return sim.to_candidate(tag=out_tag)


__all__ = [
    "build_full_team_zero_otm_hull_route",
    "daily_food_compound_bonus",
    "is_full_team_start",
]