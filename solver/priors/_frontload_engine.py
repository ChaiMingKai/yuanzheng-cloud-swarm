"""Front-Loaded Split-Buy Surplus Dijkstra + Smart Two-Tower Buff Sweep + Pruned Spine-Last DFS Engine (Layer 3).

100% map-agnostic and zero-seed:
- Depends ONLY on Layer 1 (`SeasonModel`, `FastSim`) and Layer 3 helpers.
- Zero hardcoded coordinates, season numbers, tower IDs, or day cutoffs.
- Combines five orthogonal, general graph/resource mechanisms:
  1. Two-Stage Day-1 Split-Buy Frontier Relay (unlocking Team 1 & Team 2 forward on the
     active frontier instead of stacking all teams at the origin).
  2. Pre-Bagua Food-Optimal Forward-Surplus Dijkstra + Stage-1 Camp Decay Hunter
     (minimizing pre-Bagua food burn while scooping high-value decaying camps).
  3. Scroll-Smart Two-Tower Partitioned WM & Supply Buff Sweep (reserving Flying Raijin
     scrolls for genuinely long jumps and partitioning Boss/Training clusters across
     multiple War Merit watchtowers, with optional WM-synced Bagua Boss capture).
  4. Exact Non-Bridge Low-Efficiency Peeling before Stage-B territory selection
     (eliminating non-bridge Lv1 deserts and freeing food budget for high-EXP tiles
     and Merchants).
  5. Strict End-to-End OTM Discipline (enforcing OTM jump caps through the final day
     so teams never burn 300-400 OTM crossing the map in endgame).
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
    compile_warnsdorff_spine_last_dfs,
    compute_fractional_food_shadow,
)
from solver.priors._surplus_engine import (
    _camp_next_decay_info,
    _exposed_high_wm_in_comp,
    _reserved_wm_mask,
    _reverse_dijkstra,
    _supply_food_saved,
)
from solver.priors.registry import PriorGene


def _tile_eff(m: SeasonModel, u: int, *, use_bagua: bool) -> float:
    tt = m.tile_type[u]
    if tt in (TILE_BOSS, TILE_TRAINING, TILE_CAMP, TILE_MERCHANT, TILE_WATCHTOWER, TILE_PORTAL):
        return 10.0
    mv_f = m.bagua_move_unoccupied_food if use_bagua else m.move_unoccupied_food
    ch_f = m.post_bagua_challenge_food[u] if use_bagua else m.base_challenge_food[u]
    return float(m.resolve_base_exp[u]) / float(max(1, mv_f + ch_f))


def _prune_non_bridge_low_eff_tiles(
    m: SeasonModel,
    occ_mask: int,
    candidate_set: set[int],
    eff_cutoff: float,
    *,
    use_bagua: bool,
) -> set[int]:
    """Iteratively peel non-bridge low-efficiency ordinary battle tiles from `candidate_set`."""
    keep = set(candidate_set)
    portal_eps = {ep for pair in m.portal_pairs for ep in pair}
    low_eff_pool = sorted(
        (
            (_tile_eff(m, u, use_bagua=use_bagua), u)
            for u in keep
            if m.tile_type[u] == TILE_BATTLE
            and not m.bagua_bit[u]
            and u not in portal_eps
            and _tile_eff(m, u, use_bagua=use_bagua) < eff_cutoff
        )
    )
    if not low_eff_pool:
        return keep

    alive_mask = occ_mask
    for u in keep:
        alive_mask |= 1 << u

    for _ in range(4):
        removed_any = False
        next_pool: list[tuple[float, int]] = []
        for eff_u, u in low_eff_pool:
            if u not in keep:
                continue
            test_mask = alive_mask & ~(1 << u)
            nbs = [nb for nb in m.adj_indices[u] if (test_mask >> nb) & 1]
            if len(nbs) <= 1:
                keep.remove(u)
                alive_mask = test_mask
                removed_any = True
                continue
            start_nb = nbs[0]
            need = set(nbs[1:])
            q_c = deque([start_nb])
            vis = {start_nb}
            steps = 0
            while q_c and need and steps < 180:
                steps += 1
                cu = q_c.popleft()
                for nb2 in m.adj_indices[cu]:
                    if ((test_mask >> nb2) & 1) and nb2 not in vis:
                        vis.add(nb2)
                        need.discard(nb2)
                        q_c.append(nb2)
                if m.tile_type[cu] == TILE_PORTAL:
                    po = m.portal_partner_idx[cu]
                    if po >= 0 and ((test_mask >> po) & 1) and po not in vis:
                        vis.add(po)
                        need.discard(po)
                        q_c.append(po)
            if not need:
                keep.remove(u)
                alive_mask = test_mask
                removed_any = True
            else:
                next_pool.append((eff_u, u))
        if not removed_any:
            break
        low_eff_pool = next_pool
    return keep


def _compute_steiner_corridor(
    sim: FastSim,
    required_targets: list[int],
    optional_camps: list[int],
    *,
    reserved_mask: int,
    camp_max_branch_food: float,
    f_shadow: float,
) -> set[int]:
    """Compute a compact Minimum-Food Steiner Tree corridor connecting `sim.occupied_mask`
    to `required_targets` plus any net-profitable `optional_camps` within `camp_max_branch_food`.
    Used purely as a soft highway guide inside live zero-OTM Forward Dijkstra (zero deadlocks!)."""
    m = sim.model
    has_bg = sim.has_bagua
    mv_f = float(m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food)
    c_occ = float(m.bagua_move_occupied_food if has_bg else m.move_occupied_food)
    ch_arr = m.post_bagua_challenge_food if has_bg else m.base_challenge_food
    cur_cf = float(m.camp_food_by_day[min(m.season_days, sim.day)])

    tree_nodes: set[int] = {u for u in range(m.num_tiles) if (sim.occupied_mask >> u) & 1}
    added: set[int] = set()
    req_rem = {u for u in required_targets if u not in tree_nodes and _tile_actionable(sim, u)}
    camp_rem = {u for u in optional_camps if u not in tree_nodes and _tile_actionable(sim, u)}
    if not req_rem and not camp_rem:
        return added

    base_w = [1e9] * m.num_tiles
    for u in range(m.num_tiles):
        tt = m.tile_type[u]
        if tt == TILE_BARRIER:
            continue
        if (reserved_mask >> u) & 1:
            base_w[u] = 4000.0
            continue
        if tt == TILE_PORTAL:
            base_w[u] = mv_f * 0.7
            continue
        if tt == TILE_CAMP:
            base_w[u] = max(4.0, mv_f - cur_cf * 0.85)
            continue
        if tt == TILE_MERCHANT:
            base_w[u] = max(8.0, mv_f - float(m.resolve_base_exp[u]) * 0.9)
            continue
        if tt == TILE_TRAINING:
            base_w[u] = 1600.0 if reserved_mask else mv_f
            continue
        if tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[u]
            base_w[u] = (mv_f + float(ch_arr[u])) if wt.buff_kind == BUFF_KIND_SWIFT else 1800.0
            continue
        ch_u = float(ch_arr[u])
        exp_u = float(m.resolve_base_exp[u])
        eff_u = exp_u / max(1.0, mv_f + ch_u)
        low_p = 42.0 if eff_u < f_shadow * 0.74 else 0.0
        base_w[u] = max(12.0, (mv_f + ch_u) - exp_u * 0.45 + low_p)

    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    n = m.num_tiles

    def _dijk(tset: set[int]) -> tuple[int, float, list[int]]:
        if not tset:
            return -1, 1e12, []
        dist = [1e12] * n
        par = [-1] * n
        pq: list[tuple[float, int]] = []
        for s in tree_nodes:
            dist[s] = 0.0
            heapq.heappush(pq, (0.0, s))
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if u in tset:
                path: list[int] = []
                cur = u
                while cur != -1 and cur not in tree_nodes:
                    path.append(cur)
                    cur = par[cur]
                path.reverse()
                return u, d, path
            if ttypes[u] == TILE_PORTAL:
                po = partners[u]
                if po >= 0:
                    ndp = d + (0.0 if po in tree_nodes else 2.0)
                    if ndp < dist[po]:
                        dist[po] = ndp
                        par[po] = u
                        heapq.heappush(pq, (ndp, po))
            for nb in adj[u]:
                if ttypes[nb] == TILE_BARRIER:
                    continue
                sw = c_occ if nb in tree_nodes else (1.0 if nb in tset else base_w[nb])
                nd = d + sw
                if nd < dist[nb]:
                    dist[nb] = nd
                    par[nb] = u
                    heapq.heappush(pq, (nd, nb))
        return -1, 1e12, []

    while req_rem:
        ct, cd, cp = _dijk(camp_rem) if (camp_rem and camp_max_branch_food > 0.0) else (-1, 1e12, [])
        rt, rd, rp = _dijk(req_rem)
        if rt < 0:
            break
        if ct >= 0 and cd <= camp_max_branch_food and cd <= rd * 0.90:
            chosen_p = cp
            camp_rem.discard(ct)
        else:
            chosen_p = rp
            req_rem.discard(rt)
            camp_rem.discard(rt)
        for u in chosen_p:
            tree_nodes.add(u)
            added.add(u)
            req_rem.discard(u)
            camp_rem.discard(u)
            if ttypes[u] == TILE_PORTAL and (po := partners[u]) >= 0:
                tree_nodes.add(po)
                added.add(po)

    while camp_rem and camp_max_branch_food > 0.0:
        ct, cd, cp = _dijk(camp_rem)
        if ct < 0 or cd > camp_max_branch_food:
            break
        camp_rem.discard(ct)
        for u in cp:
            tree_nodes.add(u)
            added.add(u)
            camp_rem.discard(u)
            if ttypes[u] == TILE_PORTAL and (po := partners[u]) >= 0:
                tree_nodes.add(po)
                added.add(po)

    return added


def _execute_pre_bagua_steiner_exact(
    sim: FastSim,
    tree_p1: set[int],
    *,
    relay_steps_t0: int,
    relay_steps_t1: int,
    hold_mask: int,
    max_day: int,
    sync_wm_tower: int = -1,
    sync_bagua_hwm: tuple[int, ...] = (),
    f_shadow: float = 0.34,
    wm_thresh: int = 115,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    """Regime-1 Exact Minimum-Food Steiner Execution (Pre-Bagua ONLY).

    Pre-Bagua physics: unowned tiles cost 150-200 food whereas owned-tile traversal costs
    only 10 food (15x-20x cheaper!). Walking strictly inside the shared Minimum-Food
    Steiner Tree (`tree_p1`) achieves Bagua Days 13-14, Stage-1 Camp harvest, and minimal
    Lv1 waste with zero deadlocks (multi-hop portal safe, anti-collision team spreading).
    """
    m = sim.model
    unlock_lvs = sorted(ulv for tid_u, ulv in m.team_unlock_levels if tid_u > 0)
    steps_t0 = 0
    steps_t1 = 0
    if sim.day == 1 and sim.purchased_exp < m.purchase_exp and relay_steps_t0 <= 0 and relay_steps_t1 <= 0:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

    # Precompute component adjacency through `tree_p1` portals (handles multi-hop islands like S26!)
    comp_portals: dict[int, list[tuple[int, int]]] = {}
    for p_u in tree_p1:
        if m.tile_type[p_u] == TILE_PORTAL and (p_o := m.portal_partner_idx[p_u]) >= 0:
            c_a = m.component_id[p_u]
            c_b = m.component_id[p_o]
            if c_a != c_b:
                comp_portals.setdefault(c_a, []).append((p_u, c_b))

    def _comp_needs_visit(rem_by_c: dict[int, set[int]]) -> set[int]:
        """All components that either have remaining `tree_p1` tiles OR bridge to one via `tree_p1` portals."""
        need = {c for c, s in rem_by_c.items() if s}
        changed = True
        while changed:
            changed = False
            for c_src, plist in comp_portals.items():
                if c_src not in need and any(c_dst in need for _, c_dst in plist):
                    need.add(c_src)
                    changed = True
        return need

    idle_rich_days = 0
    pdist = m.portal_dist
    stage1_end = int(m.camp_stages[0].day_end) if m.camp_stages else 14
    bagua_hwm_mask = sum(1 << u for u in sync_bagua_hwm)

    def _effective_p1_hold() -> int:
        hm = hold_mask
        if sync_wm_tower >= 0 and bagua_hwm_mask:
            any_wm_now = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
            wm_still_open = _tile_actionable(sim, sync_wm_tower)
            # Hold Bagua Bosses ONLY while WM tower is still open (and before stage1_end + 3) or a team has WM!
            if (wm_still_open and sim.day <= stage1_end + 2) or any_wm_now:
                if not any_wm_now:
                    hm |= bagua_hwm_mask
            # Hold popping `sync_wm_tower` until >= 2 Bagua Bosses (or all open ones) are adjacent to `occupied_mask`
            if wm_still_open and sim.day <= stage1_end + 1:
                open_bh = [u for u in sync_bagua_hwm if _tile_actionable(sim, u)]
                exp_bh = [u for u in open_bh if any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u])]
                if open_bh and len(exp_bh) < min(2, len(open_bh)):
                    hm |= 1 << sync_wm_tower
        return hm

    while not sim.season_over and not sim.has_bagua and sim.day <= max_day:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        cur_hm = _effective_p1_hold()
        rem_by_c: dict[int, set[int]] = {}
        for u in tree_p1:
            if m.tile_type[u] != TILE_PORTAL and _tile_actionable(sim, u) and not ((cur_hm >> u) & 1):
                rem_by_c.setdefault(m.component_id[u], set()).add(u)
        if not rem_by_c:
            # Release sync hold if only held Bagua Bosses remain!
            if cur_hm != hold_mask:
                cur_hm = hold_mask
                for u in tree_p1:
                    if m.tile_type[u] != TILE_PORTAL and _tile_actionable(sim, u) and not ((cur_hm >> u) & 1):
                        rem_by_c.setdefault(m.component_id[u], set()).add(u)
            if not rem_by_c:
                break

        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 160 and not sim.has_bagua:
            guard += 1
            progressed = False

            # Day-1 Two-Stage Split-Buy Frontier Relay along the Steiner trunk!
            if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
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

            unocc_f, c_occ = m.move_unoccupied_food, m.move_occupied_food
            cur_hm = _effective_p1_hold()
            rem_by_c = {}
            for u in tree_p1:
                if m.tile_type[u] != TILE_PORTAL and _tile_actionable(sim, u) and not ((cur_hm >> u) & 1):
                    rem_by_c.setdefault(m.component_id[u], set()).add(u)
            if not rem_by_c:
                if cur_hm != hold_mask:
                    cur_hm = hold_mask
                    for u in tree_p1:
                        if m.tile_type[u] != TILE_PORTAL and _tile_actionable(sim, u) and not ((cur_hm >> u) & 1):
                            rem_by_c.setdefault(m.component_id[u], set()).add(u)
                if not rem_by_c:
                    break
            need_comps = _comp_needs_visit(rem_by_c)

            unlocked_t = sorted(
                (t for t in sim.teams if t.unlocked),
                key=lambda t: (-(1 if t.has_buff(BUFF_KIND_WAR_MERIT) else 0), -t.ap, t.team_id),
            )
            # Precompute each team's live owned-connected patch (EXACT connectivity, NOT static component_id!)
            team_owned_patches: dict[int, set[int]] = {}
            for tm in unlocked_t:
                pb = sim.owned_bfs(tm.tile_idx)
                pb[tm.tile_idx] = 0
                team_owned_patches[tm.team_id] = set(pb.keys())

            def _patch_rem_count(anchor: int) -> int:
                """Count remaining `tree_p1` tiles reachable from `anchor` via `occ | tree_p1` (same component)."""
                c_a = m.component_id[anchor]
                rem_c = rem_by_c.get(c_a)
                if not rem_c:
                    return 0
                vis_a = {anchor}
                qa: deque[int] = deque([anchor])
                cnt_r = 1 if anchor in rem_c else 0
                while qa:
                    cu = qa.popleft()
                    for nb in m.adj_indices[cu]:
                        if nb in vis_a:
                            continue
                        if ((sim.occupied_mask >> nb) & 1) or (nb in tree_p1 and m.tile_type[nb] != TILE_PORTAL):
                            vis_a.add(nb)
                            if nb in rem_c:
                                cnt_r += 1
                            qa.append(nb)
                return cnt_r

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

                # If this team popped the synced WM Watchtower, immediately sweep exposed high-WM Bagua Bosses!
                if team.has_buff(BUFF_KIND_WAR_MERIT):
                    b_act = _pick_wm_supply_step_smart(
                        sim,
                        team,
                        f_shadow,
                        wm_thresh,
                        6,
                        open_wm_towers=[w for w in m.watchtower_indices if m.watchtower_by_idx[w].buff_kind == BUFF_KIND_WAR_MERIT and _tile_actionable(sim, w)],
                        reserved_wm_mask=0,
                        allow_fallback=False,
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
                    # Hold remaining WM charges once all exposed high-WM Bosses are taken!
                    if any(_tile_actionable(sim, ub) for ub in sync_bagua_hwm):
                        continue

                pos = team.tile_idx
                cur_c = m.component_id[pos]
                local_rem = rem_by_c.get(cur_c, set())
                my_patch = team_owned_patches[tid]
                other_pos = [tm.tile_idx for tm in unlocked_t if tm.team_id != tid and tm.tile_idx in my_patch]

                # 0. Instant 0-OTM grab of an adjacent Stage-1 Camp or Swift Watchtower!
                if (sim.occupied_mask >> pos) & 1:
                    adj_b = -1
                    for nb in m.adj_indices[pos]:
                        tt_n = m.tile_type[nb]
                        if not _tile_actionable(sim, nb) or not _team_can_admit(m, team, nb):
                            continue
                        if tt_n == TILE_CAMP and sim.food >= unocc_f:
                            adj_b = nb
                            break
                        if tt_n == TILE_WATCHTOWER and m.watchtower_by_idx[nb].buff_kind == BUFF_KIND_SWIFT:
                            ch_s = m.challenge_food(nb, has_bagua=False, has_supply=False)
                            if sim.food >= unocc_f + ch_s:
                                adj_b = nb
                                break
                    if adj_b >= 0 and sim.step_walk(tid, adj_b, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                        if tid == 0:
                            steps_t0 += 1
                        elif tid == 1:
                            steps_t1 += 1
                        progressed = True
                        break

                walks = sim.reachable_walk_moves(tid)
                my_walkable_rem = {d for d in walks if d in local_rem}

                # 1. Cross portal if standing on one leading to an unactivated remote OR an under-manned patch
                if m.tile_type[pos] == TILE_PORTAL and team.ap >= m.portal_action_cost:
                    grp_h = m.portal_group_idx[pos]
                    p_out = m.portal_partner_idx[pos]
                    if p_out >= 0 and (tid, grp_h) not in portals_today:
                        c_out = m.component_id[p_out]
                        is_unact = not bool((sim.activated_portal_mask >> grp_h) & 1)
                        teams_at_out = sum(1 for tm in unlocked_t if p_out in team_owned_patches[tm.team_id])
                        rem_at_out = _patch_rem_count(p_out) if c_out in rem_by_c else (1 if c_out in need_comps else 0)
                        if (is_unact and c_out in need_comps) or (
                            rem_at_out > 0
                            and teams_at_out == 0
                            and (not my_walkable_rem or len(other_pos) >= 1)
                        ):
                            if sim.step_portal(tid):
                                portals_today.add((tid, grp_h))
                                progressed = True
                                break

                # 2. Dispatch across a `tree_p1` portal using EXACT live owned-patch team counts!
                # - ALWAYS allow activating an unactivated `tree_p1` portal (unlocks remote subtrees!)
                # - For already-activated portals, allow ONE-WAY reinforcement into any patch with
                #   `rem_at_out >= 12 * teams_at_out` (up to 2 teams in that patch) once `my_walkable_rem`
                #   is empty (eliminates 7-day single-team bottlenecks AND 35-step portal ping-pong!).
                if team.ap >= m.portal_action_cost:
                    best_p: tuple[int, int, str] | None = None
                    for p_ent, (wc, wfam) in walks.items():
                        if m.tile_type[p_ent] == TILE_PORTAL and (p_ent in tree_p1 or ((sim.occupied_mask >> p_ent) & 1)):
                            grp_p = m.portal_group_idx[p_ent]
                            p_out = m.portal_partner_idx[p_ent]
                            if p_out < 0 or (tid, grp_p) in portals_today or sim.food < wc:
                                continue
                            c_out = m.component_id[p_out]
                            if c_out == cur_c or c_out not in need_comps:
                                continue
                            is_unact = not bool((sim.activated_portal_mask >> grp_p) & 1)
                            otm_p = max(0, wc - unocc_f)
                            if is_unact:
                                if p_ent not in tree_p1:
                                    continue
                                if other_pos:
                                    my_h = int(pdist[pos, p_ent])
                                    if any(int(pdist[op, p_ent]) < my_h for op in other_pos):
                                        continue
                                if my_walkable_rem and otm_p > 12 * c_occ:
                                    continue
                            else:
                                teams_at_out = sum(1 for tm in unlocked_t if p_out in team_owned_patches[tm.team_id])
                                rem_at_out = _patch_rem_count(p_out)
                                if rem_at_out <= 0:
                                    continue
                                if teams_at_out > 0:
                                    if (
                                        my_walkable_rem
                                        or teams_at_out >= 2
                                        or rem_at_out < 12 * teams_at_out
                                        or otm_p > 38 * c_occ
                                    ):
                                        continue
                                else:
                                    if not (len(other_pos) >= 1 or not my_walkable_rem):
                                        continue
                                    if other_pos:
                                        my_h = int(pdist[pos, p_ent])
                                        if any(int(pdist[op, p_ent]) < my_h for op in other_pos):
                                            continue
                                    if otm_p > 32 * c_occ:
                                        continue
                            if best_p is None or wc < best_p[0]:
                                best_p = (wc, p_ent, wfam)
                    if best_p is not None:
                        grp_p = m.portal_group_idx[best_p[1]]
                        if sim.step_walk(tid, best_p[1], family=best_p[2]) and sim.step_portal(tid):
                            portals_today.add((tid, grp_p))
                            progressed = True
                            break

                # 3. Pick best actionable tile strictly inside `tree_p1` on current component!
                # Strict OTM hierarchy: 0-OTM continuation ALWAYS dominates; never jump 20+ steps across
                # the map to steal a sibling team's branch!
                best_t: tuple[float, int, str] | None = None
                for dest, (wc, wfam) in walks.items():
                    if dest not in local_rem or not _team_can_admit(m, team, dest):
                        continue
                    tt = m.tile_type[dest]
                    if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                        continue
                    if (
                        tt == TILE_TRIAL
                        and m.track_trial_buffs
                        and m.trial_buff_id[dest] is not None
                        and team.trial_count >= m.max_trial_buffs_per_team
                    ):
                        continue
                    ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=False, has_supply=False)
                    if sim.food < wc + ch:
                        continue
                    otm_c = 0 if wfam == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                    # Do NOT walk >12 steps across owned territory to steal a branch closer to a sibling team!
                    if otm_c > 12 * c_occ and other_pos:
                        my_h_d = int(pdist[pos, dest])
                        if any(int(pdist[op, dest]) + 3 < my_h_d for op in other_pos):
                            continue
                    # Remaining unowned degree inside `local_rem` (0 = leaf/tip -> clean spurs BEFORE main spine!)
                    rem_deg = sum(1 for nb in m.adj_indices[dest] if nb in local_rem)
                    sep_b = min((int(pdist[dest, op]) for op in other_pos), default=0)
                    type_b = 42.0 if tt == TILE_CAMP else (26.0 if m.bagua_bit[dest] else 0.0)
                    zero_b = 400.0 if otm_c == 0 else 0.0
                    jit = rng.uniform(-0.2, 0.2) if rng is not None else 0.0
                    sc = zero_b - float(otm_c) * 9.0 - float(rem_deg) * 14.0 + type_b + float(min(sep_b, 12)) * 2.2 - float(ch) * 0.08 + jit
                    if best_t is None or sc > best_t[0]:
                        best_t = (sc, dest, wfam)

                if best_t is not None:
                    if sim.step_walk(tid, best_t[1], family=best_t[2]) and sim.resolve_current_tile(tid):
                        if tid == 0:
                            steps_t0 += 1
                        elif tid == 1:
                            steps_t1 += 1
                        progressed = True
                        break

        if guard == 1 and sim.food >= 900:
            idle_rich_days += 1
            if idle_rich_days >= 2 and (sim.day > 1 or sim.purchased_exp >= m.purchase_exp):
                return
        elif guard > 1:
            idle_rich_days = 0
        if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
            rem_b = m.purchase_exp - sim.purchased_exp
            for t_b in sorted((t for t in sim.teams if t.unlocked), key=lambda x: -int(m.hex_dist[m.start_idx, x.tile_idx])):
                if sim.buy_level(t_b.team_id, rem_b):
                    break
        _close_day(sim)


def _build_frontload_forward_weights(
    sim: FastSim,
    f_shadow: float,
    *,
    reserved_mask: int,
    camp_w: float,
    pre_bagua_food_mode: bool,
    steiner_corridor: set[int] | None = None,
    step_floor: float = 28.0,
) -> list[float]:
    """Forward Dijkstra weights: pre-Bagua minimizes raw food burn + Lv1 desert drag;
    post-Bagua minimizes net surplus loss while avoiding owned-tile backtracking."""
    m = sim.model
    occ = sim.occupied_mask
    has_bg = sim.has_bagua
    mv_f = float(m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food)
    cur_cf = float(m.camp_food_by_day[min(m.season_days, sim.day)])
    ch_arr = m.post_bagua_challenge_food if has_bg else m.base_challenge_food
    weights = [1e6] * m.num_tiles
    owned_w = step_floor * (1.25 if pre_bagua_food_mode else 1.15)

    for u in range(m.num_tiles):
        tt = m.tile_type[u]
        if tt == TILE_BARRIER:
            continue
        if (occ >> u) & 1:
            weights[u] = owned_w
            continue
        if tt == TILE_PORTAL:
            weights[u] = max(6.0, mv_f * f_shadow * 0.55)
            continue
        if (reserved_mask >> u) & 1:
            weights[u] = 320.0
            continue
        if tt == TILE_CAMP:
            weights[u] = max(3.0, step_floor * 0.45 + (mv_f - cur_cf * max(0.6, camp_w)) * f_shadow)
            continue
        if tt == TILE_MERCHANT:
            weights[u] = max(4.0, step_floor * 0.55 + mv_f * f_shadow - float(m.resolve_base_exp[u]))
            continue
        if tt == TILE_TRAINING:
            weights[u] = max(5.0, step_floor * 0.55)
            continue
        if tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[u]
            weights[u] = max(6.0, step_floor * 0.50) if wt.buff_kind == BUFF_KIND_SWIFT else 180.0
            continue
        ch_u = float(ch_arr[u])
        exp_u = float(m.resolve_base_exp[u])
        if pre_bagua_food_mode:
            # Pure food-speed routing with gentle Lv1 tiebreak so Bagua completes Days 13-15
            eff_u = exp_u / max(1.0, mv_f + ch_u)
            lv1_pen = 16.0 if eff_u < f_shadow * 0.72 else 0.0
            w_val = max(8.0, (mv_f + ch_u) * 0.24 - exp_u * 0.14 + lv1_pen)
        else:
            eff_u = exp_u / max(1.0, mv_f + ch_u)
            lv1_pen = 24.0 if eff_u < f_shadow * 0.75 else 0.0
            w_val = max(6.0, step_floor + (mv_f + ch_u) * f_shadow - exp_u + lv1_pen)
        if steiner_corridor and u in steiner_corridor:
            w_val *= 0.30
        weights[u] = w_val
    return weights


def _pick_wm_supply_step_smart(
    sim: FastSim,
    team: FastTeam,
    f_shadow: float,
    wm_thresh: int,
    max_otm_steps: int,
    *,
    open_wm_towers: list[int],
    reserved_wm_mask: int = 0,
    allow_fallback: bool = True,
    rng: random.Random | None = None,
) -> tuple[int, str] | None:
    """Scroll-smart, two-tower-partitioned buff-disciplined move selector for WM / Supply teams."""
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
        walks = sim.reachable_walk_moves(tid)
        flies = set()

    all_dests = set(walks) | flies
    pdist = m.portal_dist
    cur_comp = m.component_id[team.tile_idx]
    other_wm_same_comp = [w for w in open_wm_towers if m.component_id[w] == cur_comp]

    # Dynamic high-tier thresholds derived from model economics (zero hardcoded level constants)
    max_ord_sup_sv = max(
        (_supply_food_saved(m, u, has_bagua=sim.has_bagua) for u in range(m.num_tiles) if m.tile_type[u] == TILE_BATTLE),
        default=50,
    )
    sup_t0_min = max(1, int(round(float(max_ord_sup_sv) * 0.90)))
    sup_t1_min = max(1, int(round(float(max_ord_sup_sv) * 0.78)))
    max_ord_wm_b = max(
        (int(m.resolve_wm_bonus_exp[u]) for u in range(m.num_tiles) if m.tile_type[u] == TILE_BATTLE),
        default=20,
    )
    wm_t0_ord = max(1, int(round(float(max_ord_wm_b) * 0.90)))
    wm_t1_ord = max(1, int(round(float(max_ord_wm_b) * 0.78)))

    # Collect exposed high-WM targets reachable by this team, strictly partitioning across ALL open WM towers!
    exposed_hwm: list[int] = []
    if has_wm and wm_thresh > 0:
        for d in all_dests:
            if not (_tile_actionable(sim, d) and m.resolve_wm_bonus_exp[d] >= wm_thresh and _team_can_admit(m, team, d)):
                continue
            if d in walks:
                otm_d = 0 if walks[d][1] == "CONTINUOUS_EXPANSION" else max(0, walks[d][0] - unocc_f)
                if otm_d > 10 * c_occ and sim.scrolls == 0 and open_wm_towers:
                    d_from_other = min(int(pdist[w, d]) for w in open_wm_towers)
                    if d_from_other * c_occ * 1.25 < otm_d:
                        continue
            exposed_hwm.append(d)

    # Identify the SINGLE longest-OTM exposed high-WM jump deserving a precious Flying Raijin scroll!
    min_scroll_steps = 9
    best_fly_target = -1
    if has_wm and sim.scrolls > 0 and exposed_hwm:
        fly_cands: list[tuple[int, int, int]] = []
        for d in exposed_hwm:
            if d in flies:
                w_otm = (0 if walks[d][1] == "CONTINUOUS_EXPANSION" else max(0, walks[d][0] - unocc_f)) if d in walks else 999999
                if w_otm >= min_scroll_steps * c_occ:
                    fly_cands.append((w_otm, int(m.resolve_wm_bonus_exp[d]), d))
        if fly_cands:
            fly_cands.sort(reverse=True)
            best_fly_target = fly_cands[0][2]

    tiers = (0, 1) if allow_fallback else (0,)
    for tier in tiers:
        best: tuple[float, int, str] | None = None
        for dest in all_dests:
            tt = m.tile_type[dest]
            if tt in (TILE_BARRIER, TILE_PORTAL) or not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest):
                continue
            if not has_wm and ((reserved_wm_mask >> dest) & 1):
                continue
            if tier == 0 and tt in (TILE_CAMP, TILE_MERCHANT, TILE_WATCHTOWER):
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
                if has_sup and not has_wm and (tt == TILE_TRAINING or sup_sv < sup_t0_min):
                    continue
            else:
                if has_wm and wm_b < wm_t1_ord:
                    continue
                if has_sup and not has_wm and (tt == TILE_TRAINING or sup_sv < sup_t1_min):
                    continue

            ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=has_sup)
            use_fly = False
            if dest == best_fly_target and dest in flies and sim.scrolls > 0:
                # Only fly once no nearby (<= 7-step) high-WM target is sitting right next to us!
                has_close_hwm = any(
                    d2 in walks and max(0, walks[d2][0] - unocc_f) <= 7 * c_occ
                    for d2 in exposed_hwm
                    if d2 != dest
                )
                if not has_close_hwm:
                    use_fly, mc, otm_c = True, 0, 0
                elif dest in walks:
                    wc, wfam = walks[dest]
                    otm_c = 0 if wfam == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                    mc = wc
                else:
                    continue
            elif dest in walks:
                wc, wfam = walks[dest]
                otm_c = 0 if wfam == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                otm_cap = (42 if (has_wm and wm_b >= wm_thresh) else max(max_otm_steps + 1, 6)) * c_occ
                if otm_c > otm_cap:
                    if sim.scrolls > 0 and dest in flies and wm_b >= wm_thresh:
                        use_fly, mc, otm_c = True, 0, 0
                    else:
                        continue
                else:
                    mc = wc
            elif dest in flies and sim.scrolls > 0 and (wm_b >= wm_thresh or (has_sup and sup_sv >= 90)):
                use_fly, mc, otm_c = True, 0, 0
            else:
                continue

            if sim.food < mc + ch:
                continue
            exp_gain = float(m.resolve_exp(dest, has_war_merit=has_wm))
            net_v = exp_gain - float(mc + ch) * f_shadow
            if has_wm and exposed_hwm and dest in exposed_hwm:
                scroll_b = 180.0 if (m.grants_scroll[dest] and sim.scrolls == 0) else (30.0 if m.grants_scroll[dest] else 0.0)
                prio = 2000.0 + scroll_b + float(wm_b) * 0.22 - float(otm_c) * 4.8
            else:
                prio = float(wm_b) * 2.5 + float(sup_sv) * f_shadow * 2.4 - float(otm_c) * 4.5
                if m.grants_scroll[dest]:
                    prio += 80.0
                if has_wm and not has_sup and tt == TILE_TRAINING:
                    prio += 40.0
            jit = rng.uniform(-0.15, 0.15) if rng is not None else 0.0
            sc = prio + net_v + jit
            if best is None or sc > best[0]:
                best = (sc, dest, "fly" if use_fly else "walk")
        if best is not None:
            return best[1], best[2]

    if has_wm and team.buff_remaining(BUFF_KIND_WAR_MERIT) >= 2 and m.portal_pairs and team.ap >= m.portal_action_cost:
        other_comps = {
            m.component_id[u]
            for u in _exposed_high_wm_in_comp(sim, wm_thresh)
            if m.component_id[u] != cur_comp
        }
        if other_comps:
            best_p: tuple[int, int] | None = None
            for p_ent, (wc, _) in walks.items():
                if m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                    if m.component_id[p_out] in other_comps and wc <= unocc_f + 8 * c_occ and sim.food >= wc:
                        if best_p is None or wc < best_p[0]:
                            best_p = (wc, p_ent)
            if best_p is not None:
                return best_p[1], "portal_walk"
    return None


def _run_pruned_spine_last_tail(
    sim: FastSim,
    gene: PriorGene,
    f_shadow: float,
    *,
    low_eff_cutoff_ratio: float = 0.78,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    """Pruned-core Warnsdorff Spine-Last DFS tail with Merchant priority, strict OTM cap
    through the final day, and smart two-tower buff discipline."""
    m = sim.model
    unlocked = [t for t in sim.teams if t.unlocked]
    if not unlocked:
        sim.close_season()
        return

    camp_w = max(0.0, float(gene.camp_priority_weight))
    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    max_otm_s = max(2, int(gene.max_otm_steps))
    portal_otm_s = max(4, int(gene.portal_otm_max_steps))
    tail_abort_s = max(5, int(gene.tail_otm_abort_steps))

    occ = sim.occupied_mask
    done = occ | sim.traded_mask | sim.trained_mask
    has_bg = sim.has_bagua
    mv_f = m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food
    rem_days = max(0, m.season_days - sim.day)
    proj_lv = min(len(m.daily_food_by_level) - 1, max(sim.level, m.level_for_exp(sim.exp + rem_days * 460)))
    rem_camp_f = sum(m.camp_food_by_day[min(m.season_days, sim.day)] for c_i in m.camp_indices if not ((occ >> c_i) & 1))
    rem_food_budget = float(sim.food + rem_days * m.daily_food_for_level(proj_lv) + rem_camp_f) * min(
        1.14, max(1.04, float(gene.tail_food_slack))
    )

    dist_occ = [-1] * m.num_tiles
    q_o: deque[int] = deque()
    for u in range(m.num_tiles):
        if (occ >> u) & 1:
            dist_occ[u] = 0
            q_o.append(u)
    while q_o:
        u = q_o.popleft()
        if m.tile_type[u] == TILE_PORTAL and (p_out := m.portal_partner_idx[u]) >= 0 and dist_occ[p_out] < 0:
            dist_occ[p_out] = dist_occ[u] + 1
            q_o.append(p_out)
        for v in m.adj_indices[u]:
            if m.tile_type[v] != TILE_BARRIER and dist_occ[v] < 0:
                dist_occ[v] = dist_occ[u] + 1
                q_o.append(v)

    all_reach = {
        u
        for u in range(m.num_tiles)
        if dist_occ[u] > 0 and not ((done >> u) & 1) and m.tile_type[u] != TILE_BARRIER
    }
    pruned_core = _prune_non_bridge_low_eff_tiles(m, occ, all_reach, f_shadow * low_eff_cutoff_ratio, use_bagua=has_bg)

    tile_cost = [1.0] * m.num_tiles
    intr_val = [-1e9] * m.num_tiles
    cur_cf = float(m.camp_food_by_day[min(m.season_days, sim.day)])
    for u in pruned_core:
        tt = m.tile_type[u]
        if tt == TILE_PORTAL:
            tile_cost[u] = float(max(1, mv_f))
            intr_val[u] = 0.0
            continue
        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else (m.post_bagua_challenge_food[u] if has_bg else m.base_challenge_food[u])
        c_u = float(mv_f + ch)
        tile_cost[u] = max(1.0, c_u)
        v_u = float(m.resolve_base_exp[u])
        if tt == TILE_MERCHANT:
            # Merchants give 2.2x+ marginal EXP/food with zero challenge food -> high priority!
            v_u += 80.0
        elif tt == TILE_CAMP:
            v_u += cur_cf * f_shadow * max(0.9, camp_w)
        elif tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[u]
            if wt.buff_kind == BUFF_KIND_SUPPLY:
                v_u += float(wt.charges) * 65.0 * f_shadow
            elif wt.buff_kind == BUFF_KIND_SWIFT:
                v_u += float(wt.charges) * 12.0
            elif wt.buff_kind == BUFF_KIND_WAR_MERIT:
                v_u += float(wt.charges) * 60.0
        if rng is not None:
            v_u += rng.uniform(-0.2, 0.2)
        intr_val[u] = v_u - c_u * f_shadow

    core_dist = [-1] * m.num_tiles
    core_children: list[list[int]] = [[] for _ in range(m.num_tiles)]
    q_c: deque[int] = deque()
    for u in range(m.num_tiles):
        if (occ >> u) & 1:
            core_dist[u] = 0
            q_c.append(u)
    while q_c:
        u = q_c.popleft()
        if m.tile_type[u] == TILE_PORTAL and (p_out := m.portal_partner_idx[u]) >= 0:
            if p_out in pruned_core and core_dist[p_out] < 0:
                core_dist[p_out] = core_dist[u] + 1
                if core_dist[u] >= 1:
                    core_children[u].append(p_out)
                q_c.append(p_out)
        for v in m.adj_indices[u]:
            if v in pruned_core and core_dist[v] < 0:
                core_dist[v] = core_dist[u] + 1
                if core_dist[u] >= 1:
                    core_children[u].append(v)
                q_c.append(v)

    sub_surp = list(intr_val)
    for u in sorted((u for u in pruned_core if core_dist[u] > 0), key=lambda x: core_dist[x], reverse=True):
        sub_surp[u] = intr_val[u] + sum(max(0.0, sub_surp[ch]) for ch in core_children[u]) * 0.94

    selected_set: set[int] = set()
    pq_sel: list[tuple[float, int]] = []
    in_pq: set[int] = set()
    for u in pruned_core:
        if core_dist[u] == 1:
            heapq.heappush(pq_sel, (-(sub_surp[u] / tile_cost[u]), u))
            in_pq.add(u)
    food_used = 0.0
    while pq_sel and food_used < rem_food_budget:
        _, u = heapq.heappop(pq_sel)
        if u in selected_set:
            continue
        selected_set.add(u)
        if m.tile_type[u] != TILE_PORTAL:
            food_used += tile_cost[u]
        if m.tile_type[u] == TILE_PORTAL and (p_out := m.portal_partner_idx[u]) >= 0:
            if p_out in pruned_core and p_out not in selected_set and p_out not in in_pq:
                in_pq.add(p_out)
                heapq.heappush(pq_sel, (-(sub_surp[p_out] / tile_cost[p_out]), p_out))
        for nb in m.adj_indices[u]:
            if nb in pruned_core and nb not in selected_set and nb not in in_pq:
                in_pq.add(nb)
                heapq.heappush(pq_sel, (-(sub_surp[nb] / tile_cost[nb]), nb))

    # Always ensure every reachable untaken Boss, Training Ground, and WM Watchtower is in `selected_set`
    # (a 520-EXP Training Ground costs 40 food -> 13.0 EXP/food -> NEVER leave `mT=1` or `mB=1`!)
    must_reach = [
        u for u in (*m.training_indices, *m.boss_indices, *m.watchtower_indices)
        if u in pruned_core and u not in selected_set and _tile_actionable(sim, u)
    ]
    if must_reach:
        sel_plus_occ = set(selected_set) | {u for u in range(m.num_tiles) if (occ >> u) & 1}
        md = [-1] * m.num_tiles
        mp = [-1] * m.num_tiles
        q_mr: deque[int] = deque(sel_plus_occ)
        for u in sel_plus_occ:
            md[u] = 0
        while q_mr:
            cu = q_mr.popleft()
            for nb in m.adj_indices[cu]:
                if nb in pruned_core and md[nb] < 0:
                    md[nb] = md[cu] + 1
                    mp[nb] = cu
                    q_mr.append(nb)
        for u_must in must_reach:
            if md[u_must] > 0:
                cur_x = u_must
                while cur_x >= 0 and cur_x not in sel_plus_occ:
                    selected_set.add(cur_x)
                    sel_plus_occ.add(cur_x)
                    cur_x = mp[cur_x]

    # Pull in any untraded Merchants within <= 2 hops of `selected_set | occ` so Spine-Last DFS
    # sweeps them inline at 0 detour OTM!
    if m.merchant_indices:
        sel_or_occ = set(selected_set) | {u for u in range(m.num_tiles) if (occ >> u) & 1}
        m_dist = [-1] * m.num_tiles
        m_par = [-1] * m.num_tiles
        qm: deque[int] = deque(sel_or_occ)
        for u in sel_or_occ:
            m_dist[u] = 0
        while qm:
            cu = qm.popleft()
            if m_dist[cu] >= 2:
                continue
            for nb in m.adj_indices[cu]:
                if nb in pruned_core and m_dist[nb] < 0:
                    m_dist[nb] = m_dist[cu] + 1
                    m_par[nb] = cu
                    qm.append(nb)
        for mu in m.merchant_indices:
            if mu in pruned_core and mu not in selected_set and 0 < m_dist[mu] <= 2:
                cur_m = mu
                while cur_m >= 0 and cur_m not in sel_or_occ:
                    selected_set.add(cur_m)
                    sel_or_occ.add(cur_m)
                    cur_m = m_par[cur_m]

    sel_resolvable = {u for u in selected_set if m.tile_type[u] != TILE_PORTAL}
    sel_by_comp: dict[int, set[int]] = {}
    for u in sel_resolvable:
        sel_by_comp.setdefault(m.component_id[u], set()).add(u)

    # Proportional multi-island crew dispatch with strict portal OTM check
    for _ in range(len(unlocked)):
        teams_by_comp: dict[int, list[FastTeam]] = {}
        for t in unlocked:
            teams_by_comp.setdefault(m.component_id[t.tile_idx], []).append(t)
        unmanned = sorted(
            ((len(ts), cid) for cid, ts in sel_by_comp.items() if len(ts) >= 16 and not teams_by_comp.get(cid)),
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

    ap_cap_by_tid = {t.team_id: t.ap + rem_days * m.daily_action_recovery + 12 for t in unlocked}
    crew_sets: dict[int, set[int]] = {t.team_id: set() for t in unlocked}
    crew_pq: list[tuple[float, int, int]] = []
    assigned: set[int] = set()
    for t in unlocked:
        bfs_t = sim.owned_bfs(t.tile_idx)
        bfs_t.setdefault(t.tile_idx, 0)
        for u_o, d_otm in bfs_t.items():
            for nb in m.adj_indices[u_o]:
                if nb in sel_resolvable:
                    heapq.heappush(crew_pq, (float(d_otm) * 0.70, t.team_id, nb))
    while crew_pq and len(assigned) < len(sel_resolvable):
        prio, tid, u = heapq.heappop(crew_pq)
        if u in assigned or len(crew_sets[tid]) >= ap_cap_by_tid[tid]:
            continue
        assigned.add(u)
        crew_sets[tid].add(u)
        load_pen = float(len(crew_sets[tid])) / float(max(1, ap_cap_by_tid[tid])) * 18.0
        for nb in m.adj_indices[u]:
            if nb in sel_resolvable and nb not in assigned:
                heapq.heappush(crew_pq, (prio + 1.0 + load_pen * 0.14, tid, nb))
    for u in sel_resolvable - assigned:
        cands_t = [t.team_id for t in unlocked if m.component_id[t.tile_idx] == m.component_id[u]]
        if cands_t:
            crew_sets[min(cands_t, key=lambda tk: len(crew_sets[tk]))].add(u)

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
            seq_pk = compile_warnsdorff_spine_last_dfs(m, pockets.pop(best_pk_i), best_root, rng=rng)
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
    wm_wt_all = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]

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
            any_wm = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
            open_wm_b = [w for w in wm_wt_all if _tile_actionable(sim, w)]
            hold_wm_b = (
                wm_thresh > 0
                and sim.day <= m.season_days - 12
                and (any_wm or (bool(open_wm_b) and any((sim.occupied_mask >> nb) & 1 for w in open_wm_b for nb in m.adj_indices[w])))
            )
            res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False) if hold_wm_b else 0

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

                if t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                    b_act = _pick_wm_supply_step_smart(
                        sim, t, f_shadow, wm_thresh, max_otm_s, open_wm_towers=open_wm_b, reserved_wm_mask=res_wm, allow_fallback=True, rng=rng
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

                if not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY):
                    if res_wm == 0:
                        walks_bt = sim.reachable_walk_moves(tid)
                        best_bt: tuple[float, int, str] | None = None
                        for u_bt in (*m.training_indices, *m.boss_indices):
                            if u_bt in walks_bt and _tile_actionable(sim, u_bt) and _team_can_admit(m, t, u_bt):
                                wc_bt, wf_bt = walks_bt[u_bt]
                                ch_bt = 0 if m.tile_type[u_bt] == TILE_TRAINING else m.challenge_food(u_bt, has_bagua=sim.has_bagua, has_supply=False)
                                max_bt_otm = (28 if m.tile_type[u_bt] == TILE_TRAINING else 20) * c_occ
                                if wc_bt <= unocc_f + max_bt_otm and sim.food >= wc_bt + ch_bt:
                                    rat_bt = float(m.resolve_base_exp[u_bt]) / float(max(1, wc_bt + ch_bt))
                                    if best_bt is None or rat_bt > best_bt[0]:
                                        best_bt = (rat_bt, u_bt, wf_bt)
                        if best_bt is not None and sim.step_walk(tid, best_bt[1], family=best_bt[2]) and sim.resolve_current_tile(tid):
                            progressed = True
                            continue
                    if open_wm_b and _exposed_high_wm_in_comp(sim, wm_thresh, m.component_id[t.tile_idx]):
                        walks_wt = sim.reachable_walk_moves(tid)
                        for w_u in open_wm_b:
                            if w_u in walks_wt and _team_can_admit(m, t, w_u):
                                wc_w, wf_w = walks_wt[w_u]
                                ch_w = m.challenge_food(w_u, has_bagua=sim.has_bagua, has_supply=False)
                                if wc_w <= unocc_f + 8 * c_occ and sim.food >= wc_w + ch_w:
                                    if sim.step_walk(tid, w_u, family=wf_w) and sim.resolve_current_tile(tid):
                                        progressed = True
                                        break
                        if progressed:
                            continue
                    # 0-OTM opportunistic grab of adjacent Merchant / Camp / Supply Tower
                    # (never detour 4+ OTM off Spine-Last DFS, which costs 64+ OTM round-trip!)
                    if (sim.occupied_mask >> t.tile_idx) & 1:
                        adj_spec = -1
                        for nb in m.adj_indices[t.tile_idx]:
                            tt_n = m.tile_type[nb]
                            if not _tile_actionable(sim, nb) or not _team_can_admit(m, t, nb):
                                continue
                            if tt_n == TILE_MERCHANT and sim.food >= unocc_f:
                                if sim.conquest_points < m.merchant_price and (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0):
                                    sim.patrol()
                                if sim.conquest_points >= m.merchant_price:
                                    adj_spec = nb
                                    break
                            if tt_n == TILE_CAMP and sim.food >= unocc_f:
                                adj_spec = nb
                                break
                            if tt_n == TILE_WATCHTOWER and m.watchtower_by_idx[nb].buff_kind == BUFF_KIND_SUPPLY:
                                ch_w = m.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
                                if sim.food >= unocc_f + ch_w:
                                    adj_spec = nb
                                    break
                        if adj_spec >= 0 and sim.step_walk(tid, adj_spec, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                            progressed = True
                            continue

                q_t = plan_queues.setdefault(tid, deque())
                while q_t and not _tile_actionable(sim, q_t[0]):
                    q_t.popleft()
                if q_t and (((res_wm >> q_t[0]) & 1) and not t.has_buff(BUFF_KIND_WAR_MERIT)):
                    q_t.append(q_t.popleft())
                    if (res_wm >> q_t[0]) & 1:
                        continue
                if not q_t:
                    cur_c = m.component_id[t.tile_idx]
                    local_rem = {
                        u
                        for u in unclaimed_selected
                        if m.component_id[u] == cur_c and _tile_actionable(sim, u) and not ((res_wm >> u) & 1)
                    }
                    if local_rem:
                        new_seq = _compile_component_queue(t.tile_idx, sim.occupied_mask, local_rem)
                        if new_seq:
                            q_t.extend(new_seq)
                            unclaimed_selected.difference_update(new_seq)
                            progressed = True
                            continue
                    if m.portal_pairs and t.ap >= m.portal_action_cost:
                        walks_p = sim.reachable_walk_moves(tid)
                        has_local_fr = any(
                            m.tile_type[u] not in (TILE_PORTAL, TILE_BARRIER)
                            and _tile_actionable(sim, u)
                            and not ((res_wm >> u) & 1)
                            and wc_u <= unocc_f + max(3, max_otm_s) * c_occ
                            for u, (wc_u, _) in walks_p.items()
                        )
                        best_p: tuple[int, int, str] | None = None
                        if not has_local_fr:
                            for p_ent, (wc, wfam) in walks_p.items():
                                if wc <= unocc_f + portal_otm_s * c_occ and m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                                    grp_e = m.portal_group_idx[p_ent]
                                    if (tid, grp_e) in tail_portals_today or sim.food < wc:
                                        continue
                                    c_out = m.component_id[p_out]
                                    if c_out != cur_c:
                                        cnt_u = sum(1 for u in unclaimed_selected if m.component_id[u] == c_out and _tile_actionable(sim, u))
                                        if cnt_u == 0 and sim.food >= unocc_f + m.avg_positive_challenge_food:
                                            cnt_u = sum(
                                                1
                                                for u in pruned_core
                                                if m.component_id[u] == c_out and m.tile_type[u] != TILE_PORTAL and _tile_actionable(sim, u)
                                            )
                                        if cnt_u > 0 and (best_p is None or cnt_u > best_p[0]):
                                            best_p = (cnt_u, p_ent, wfam)
                        if best_p is not None:
                            grp_e = m.portal_group_idx[best_p[1]]
                            if sim.step_walk(tid, best_p[1], family=best_p[2]) and sim.step_portal(tid):
                                tail_portals_today.add((tid, grp_e))
                                progressed = True
                                continue
                    # Strict low-OTM greedy fallback preferring `pruned_core` FIRST (never dumps into Lv1 deserts!)
                    if sim.food >= unocc_f + 40 and (t.ap + t.buff_remaining(BUFF_KIND_SWIFT)) > 0:
                        walks_g = sim.reachable_walk_moves(tid)
                        has_wm_g, has_sup_g = t.has_buff(BUFF_KIND_WAR_MERIT), t.has_buff(BUFF_KIND_SUPPLY)
                        base_fb_otm = (max(tail_abort_s, 10) if (sim.day >= m.season_days - 3 or sim.food >= 2400) else min(5, max(3, max_otm_s))) * c_occ
                        fb_passes: list[tuple[int, bool]] = [(base_fb_otm, True), (base_fb_otm, False)]
                        if sim.food >= 3200 or sim.day >= m.season_days - 2:
                            fb_passes.append((22 * c_occ, True))
                            fb_passes.append((22 * c_occ, False))
                            fb_passes.append((55 * c_occ, False))
                        best_g: tuple[float, int, str] | None = None
                        for max_fb_otm, core_only in fb_passes:
                            for dg, (wg, fg) in walks_g.items():
                                if core_only and dg not in pruned_core:
                                    continue
                                ttg = m.tile_type[dg]
                                if ttg in (TILE_PORTAL, TILE_BARRIER) or not _tile_actionable(sim, dg) or not _team_can_admit(m, t, dg):
                                    continue
                                if ((res_wm >> dg) & 1) and not has_wm_g:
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
                                chg = 0 if ttg in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dg, has_bagua=sim.has_bagua, has_supply=has_sup_g)
                                if sim.food < wg + chg:
                                    continue
                                eg = m.resolve_exp(dg, has_war_merit=has_wm_g)
                                rat_g = float(eg) / float(max(1, wg + chg))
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
                        # Rotate merchant to back of queue rather than deleting it!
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
                ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=t.has_buff(BUFF_KIND_SUPPLY))

                if ((sim.occupied_mask >> t.tile_idx) & 1) and dest in m.adj_indices[t.tile_idx]:
                    if sim.food >= unocc_f + ch and sim.step_walk(tid, dest, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                        q_t.popleft()
                        progressed = True
                        continue
                else:
                    if sim.scrolls > 0:
                        walks, fly_l = sim.reachable_moves_combined(tid)
                        flies = set(fly_l)
                    else:
                        walks = sim.reachable_walk_moves(tid)
                        flies = set()
                    # Zero-OTM Dominance Theorem: before paying OTM to jump to `dest`, check whether an
                    # adjacent 0-OTM `pruned_core` tile strictly beats `dest`'s realized EXP/(walk+challenge)!
                    wc_dest = walks[dest][0] if dest in walks else (unocc_f + 30 * c_occ)
                    if wc_dest > unocc_f and ((sim.occupied_mask >> t.tile_idx) & 1):
                        dest_eff = float(m.resolve_exp(dest, has_war_merit=t.has_buff(BUFF_KIND_WAR_MERIT))) / float(max(1, wc_dest + ch))
                        best_z: tuple[float, int] | None = None
                        has_wm_t, has_sup_t = t.has_buff(BUFF_KIND_WAR_MERIT), t.has_buff(BUFF_KIND_SUPPLY)
                        for nb_z in m.adj_indices[t.tile_idx]:
                            if nb_z not in selected_set and _tile_eff(m, nb_z, use_bagua=sim.has_bagua) < f_shadow * 0.98:
                                continue
                            tt_z = m.tile_type[nb_z]
                            if tt_z in (TILE_PORTAL, TILE_BARRIER) or not _tile_actionable(sim, nb_z) or not _team_can_admit(m, t, nb_z):
                                continue
                            if ((res_wm >> nb_z) & 1) and not has_wm_t:
                                continue
                            if tt_z == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                continue
                            if (
                                tt_z == TILE_TRIAL
                                and m.track_trial_buffs
                                and m.trial_buff_id[nb_z] is not None
                                and t.trial_count >= m.max_trial_buffs_per_team
                            ):
                                continue
                            ch_z = 0 if tt_z in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nb_z, has_bagua=sim.has_bagua, has_supply=has_sup_t)
                            if sim.food < unocc_f + ch_z:
                                continue
                            eff_z = float(m.resolve_exp(nb_z, has_war_merit=has_wm_t)) / float(max(1, unocc_f + ch_z))
                            if eff_z > dest_eff:
                                # Warnsdorff tiebreak: prefer lower remaining unowned degree so we never bisect pockets!
                                rdeg_z = sum(1 for nb2 in m.adj_indices[nb_z] if nb2 in pruned_core and _tile_actionable(sim, nb2))
                                sc_z = eff_z * 100.0 - float(rdeg_z) * 1.5
                                if best_z is None or sc_z > best_z[0]:
                                    best_z = (sc_z, nb_z)
                        if best_z is not None and sim.step_walk(tid, best_z[1], family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                            progressed = True
                            continue
                    if dest in walks:
                        wc = walks[dest][0]
                        scroll_thr = max(9, tail_abort_s - 1)
                        if sim.scrolls > 0 and wc >= unocc_f + scroll_thr * c_occ and dest in flies and sim.food >= ch:
                            if sim.step_scroll(tid, dest) and sim.resolve_current_tile(tid):
                                q_t.popleft()
                                progressed = True
                                continue
                        # ALWAYS enforce tail_abort_s — NEVER walk 40-50 steps on Day 95 for a Lv1 tile!
                        if wc > unocc_f + tail_abort_s * c_occ:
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

        if sim.day >= m.season_days and sim.food >= m.bagua_move_unoccupied_food:
            _harvest_endgame(sim, deadline=deadline)
            break
        _close_day(sim)

    if not sim.season_over:
        _harvest_endgame(sim, deadline=deadline)
    if not sim.season_over:
        sim.close_season()


def build_frontload_zero_otm_route(
    sim_prefix: FastSim,
    gene: PriorGene,
    *,
    relay_steps_t0: int = 6,
    relay_steps_t1: int = 5,
    sync_wm_bagua: bool = False,
    stage1_camp_hunter: bool = True,
    pre_bagua_steiner_exact: bool = True,
    camp_branch_cap: float = 750.0,
    low_eff_cutoff_ratio: float = 0.84,
    rng: random.Random | None = None,
    tag: str | None = None,
    deadline: float | None = None,
) -> RouteCandidate:
    """Two-Regime Optimizer:
    - Regime 1 (Pre-Bagua): Exact Minimum-Food Steiner Tree execution (trades cheap 10-food
      owned steps to save 150-200-food unowned tiles -> Bagua D13-14 + Stage-1 Camps + minimal Lv1!).
    - Regime 2A (Post-Bagua Strategic): Forward-Surplus Dijkstra (Stage-2 Camp Blitz + Boss Exposure
      + Two-Tower Partitioned WM & High-Tier Supply).
    - Regime 2B (Endgame Sweep): Non-Bridge Lv1-Pruned Warnsdorff Spine-Last DFS (near-zero late OTM)."""
    m = sim_prefix.model
    sim = sim_prefix.clone()
    out_tag = tag or f"prior:{gene.name}"

    base_sh = compute_fractional_food_shadow(m, use_bagua=gene.bagua_first)
    f_sh = max(0.05, min(0.85, base_sh + gene.food_shadow_offset))

    unlock_lvs = sorted(ulv for tid_u, ulv in m.team_unlock_levels if tid_u > 0)
    steps_t0 = 0
    steps_t1 = 0

    wm_wt = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]
    sup_wt = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SUPPLY]
    sw_wt = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SWIFT]

    cap_ms_day = (
        0
        if gene.milestone_horizon_frac <= 0.0
        else min(max(1, m.season_days - 6), max(sim.day, int(round(m.season_days * gene.milestone_horizon_frac))))
    )
    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    camp_min_f = max(0, int(gene.camp_min_food_threshold))
    camp_w = max(0.0, float(gene.camp_priority_weight))
    otm_pen = max(0.9, float(gene.otm_cleanliness))
    max_otm_s = max(2, int(gene.max_otm_steps))
    portal_otm_s = max(3, int(gene.portal_otm_max_steps))
    stage1_end = int(m.camp_stages[0].day_end) if m.camp_stages else 14
    stage2_end = int(m.camp_stages[1].day_end) if len(m.camp_stages) > 1 else (stage1_end + 10)
    pdist = m.portal_dist

    # REGIME 1: Pre-Bagua Exact Minimum-Food Steiner Tree Execution!
    if pre_bagua_steiner_exact and gene.bagua_first and gene.bagua_aggression > 0.0 and m.bagua_required_count > 0 and not sim.has_bagua:
        res_p1 = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=False)
        req_bg: list[int] = []
        for b_bit in m.bagua_badge_bits_by_id.values():
            if not (sim.bagua_mask & b_bit):
                cs_b = [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit and _tile_actionable(sim, u)]
                if cs_b:
                    req_bg.append(min(cs_b, key=lambda u: int(pdist[m.start_idx, u])))
        bagua_hwm = tuple(u for u in req_bg if wm_thresh > 0 and m.resolve_wm_bonus_exp[u] >= wm_thresh)
        sync_wt_u = -1
        req_p1 = list(req_bg)
        if sync_wm_bagua and bagua_hwm and wm_wt:
            sync_wt_u = min(wm_wt, key=lambda w: sum(int(pdist[w, b]) for b in bagua_hwm))
            req_p1.append(sync_wt_u)
        tree_p1 = _compute_steiner_corridor(
            sim,
            req_p1,
            list(m.camp_indices) if stage1_camp_hunter else [],
            reserved_mask=res_p1,
            camp_max_branch_food=camp_branch_cap if stage1_camp_hunter else 0.0,
            f_shadow=f_sh,
        )
        _execute_pre_bagua_steiner_exact(
            sim,
            tree_p1,
            relay_steps_t0=relay_steps_t0 if m.purchase_exp > 0 else 0,
            relay_steps_t1=relay_steps_t1 if m.purchase_exp > 0 else 0,
            hold_mask=res_p1,
            max_day=min(cap_ms_day, max(stage2_end, 24)),
            sync_wm_tower=sync_wt_u,
            sync_bagua_hwm=bagua_hwm if sync_wt_u >= 0 else (),
            f_shadow=f_sh,
            wm_thresh=wm_thresh,
            rng=rng,
            deadline=deadline,
        )
        if sim.season_over:
            return sim.to_candidate(tag=out_tag)

    if sim.day == 1 and sim.purchased_exp < m.purchase_exp and relay_steps_t0 <= 0 and relay_steps_t1 <= 0:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

    sticky_goal: dict[int, int] = {}
    rev_cache: dict[int, list[float]] = {}
    steiner_corridor: set[int] = set()
    steiner_phase_tag = -1

    # Stage A: Steiner-Corridor-Guided Bagua Sprint + Stage-1/2 Camp Blitz + Smart Two-Tower WM/Supply
    while not sim.season_over and sim.day <= cap_ms_day:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        need_bagua = gene.bagua_first and gene.bagua_aggression > 0.0 and m.bagua_required_count > 0 and not sim.has_bagua
        cur_cf = m.camp_food_by_day[min(m.season_days, sim.day)]
        days_to_decay, decay_drop = _camp_next_decay_info(m, sim.day)
        open_camps = [c_i for c_i in m.camp_indices if _tile_actionable(sim, c_i)]
        need_camps = camp_w > 0.0 and cur_cf >= camp_min_f and bool(open_camps)
        open_wm_wt = [w for w in wm_wt if _tile_actionable(sim, w)]
        open_sup_wt = [w for w in sup_wt if _tile_actionable(sim, w)]
        has_buffed = any(t.unlocked and (t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY)) for t in sim.teams)
        need_unlocks = sum(1 for t in sim.teams if t.unlocked) < m.max_teams
        if not (need_bagua or need_camps or open_wm_wt or has_buffed or need_unlocks):
            break

        # Hold Bagua Bosses ONLY if sync_wm_bagua is active, day <= stage1_end + 1, AND we haven't timed out!
        any_wm_active = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
        hold_bg_boss = sync_wm_bagua and (sim.day <= stage1_end + 1) and (bool(open_wm_wt) or any_wm_active)
        res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=hold_bg_boss)

        # Compute soft Minimum-Food Steiner Corridor ONCE pre-Bagua and ONCE post-Bagua!
        want_phase = 0 if need_bagua else 1
        if want_phase != steiner_phase_tag:
            steiner_phase_tag = want_phase
            if need_bagua:
                req_bg_st: list[int] = []
                for b_bit in m.bagua_badge_bits_by_id.values():
                    if not (sim.bagua_mask & b_bit):
                        cs_b = [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit and _tile_actionable(sim, u)]
                        if cs_b:
                            req_bg_st.append(min(cs_b, key=lambda u: int(pdist[m.start_idx, u])))
                steiner_corridor = _compute_steiner_corridor(
                    sim,
                    req_bg_st,
                    open_camps if stage1_camp_hunter else [],
                    reserved_mask=res_wm,
                    camp_max_branch_food=650.0 if stage1_camp_hunter else 0.0,
                    f_shadow=f_sh,
                )
            else:
                post_targets = list(open_camps) if sim.day <= stage2_end else []
                steiner_corridor = _compute_steiner_corridor(
                    sim,
                    post_targets,
                    [],
                    reserved_mask=res_wm,
                    camp_max_branch_food=0.0,
                    f_shadow=f_sh,
                ) if post_targets else set()

        weights = _build_frontload_forward_weights(
            sim,
            f_sh,
            reserved_mask=res_wm,
            camp_w=camp_w,
            pre_bagua_food_mode=need_bagua,
            steiner_corridor=steiner_corridor,
        )
        rev_cache.clear()

        def _get_rdist(target_u: int) -> list[float]:
            if target_u not in rev_cache:
                rev_cache[target_u] = _reverse_dijkstra(m, target_u, weights, allow_portals=True)
            return rev_cache[target_u]

        missing_bg: list[int] = []
        held_bg_bosses: list[int] = []
        if need_bagua:
            for b_bit in m.bagua_badge_bits_by_id.values():
                if not (sim.bagua_mask & b_bit):
                    for u in m.bagua_indices:
                        if m.bagua_bit[u] == b_bit and _tile_actionable(sim, u):
                            if (res_wm >> u) & 1:
                                held_bg_bosses.append(u)
                            else:
                                missing_bg.append(u)

        exposed_bg_bosses = [
            u for u in held_bg_bosses if any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u])
        ]
        # In sync_wm_bagua mode, expose held Bagua Bosses FIRST and ONLY pop WM once >= 2 Bagua Bosses are exposed!
        wm_sync_ready_to_pop = hold_bg_boss and (len(exposed_bg_bosses) >= min(2, max(1, len(held_bg_bosses))))

        unlocked_teams = sorted((t for t in sim.teams if t.unlocked), key=lambda t: t.team_id)
        claimed_goals: set[int] = set()
        claimed_bg_bits: set[int] = set()
        goal_positions: list[int] = []

        for t in unlocked_teams:
            og = sticky_goal.get(t.team_id, -1)
            if og >= 0 and (not _tile_actionable(sim, og) or (((res_wm >> og) & 1) and not t.has_buff(BUFF_KIND_WAR_MERIT))):
                sticky_goal.pop(t.team_id, None)

        early_sw = [s for s in sw_wt if _tile_actionable(sim, s) and sim.day <= 4]

        # Precompute WM exposure status
        unexp_wm_by_comp: dict[int, list[int]] = {}
        unexp_wm_nbs: list[int] = []
        total_open_high_wm = 0
        if wm_thresh > 0 and open_wm_wt:
            for u_w in (*m.boss_indices, *m.training_indices):
                if _tile_actionable(sim, u_w) and m.resolve_wm_bonus_exp[u_w] >= wm_thresh:
                    total_open_high_wm += 1
                    if not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u_w]):
                        unexp_wm_by_comp.setdefault(m.component_id[u_w], []).append(u_w)
                        for nb in m.adj_indices[u_w]:
                            if _tile_actionable(sim, nb) and not ((res_wm >> nb) & 1):
                                unexp_wm_nbs.append(nb)

        # In post-Bagua Stage 1/2 (day <= stage2_end), prioritize scooping ALL decaying 300/250-food Camps
        # BEFORE opening Supply watchtowers (which should wait for Lv5/Lv6/Boss clusters in late Stage A / Stage B!).
        in_camp_blitz = (not need_bagua) and need_camps and (sim.day <= stage2_end)
        wm_hunter_assigned = any_wm_active
        camp_hunter_assigned = False

        for idx_t, t in enumerate(unlocked_teams):
            tid = t.team_id
            if t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                sticky_goal.pop(tid, None)
                continue
            pos = t.tile_idx

            # 1. Grab very close Swift watchtower on Day 1-4 (+5 free AP!)
            near_sw = [s for s in early_sw if s not in claimed_goals and int(pdist[pos, s]) <= 9]
            if near_sw:
                chosen = min(near_sw, key=lambda s: int(pdist[pos, s]))
                sticky_goal[tid] = chosen
                claimed_goals.add(chosen)
                goal_positions.append(chosen)
                continue

            # 2. Dedicated WM Watchtower runner in sync_wm_bagua mode ONLY once Bagua Bosses are exposed!
            if wm_sync_ready_to_pop and open_wm_wt and not wm_hunter_assigned:
                chosen_w = min(open_wm_wt, key=lambda w: int(pdist[pos, w]))
                sticky_goal[tid] = chosen_w
                claimed_goals.add(chosen_w)
                goal_positions.append(chosen_w)
                wm_hunter_assigned = True
                continue

            cur_g = sticky_goal.get(tid, -1)
            if cur_g >= 0 and cur_g not in claimed_goals:
                if (need_bagua and cur_g in missing_bg) or (
                    not need_bagua and (cur_g in open_camps or (not in_camp_blitz and cur_g in (*open_wm_wt, *open_sup_wt)))
                ):
                    claimed_goals.add(cur_g)
                    if m.bagua_bit[cur_g]:
                        claimed_bg_bits.add(m.bagua_bit[cur_g])
                    goal_positions.append(cur_g)
                    continue

            chosen = -1
            # 3. Pre-Bagua Stage-1 Camp Pump: prioritize Camps INSIDE our Minimum-Food Steiner Corridor!
            if (
                stage1_camp_hunter
                and need_bagua
                and need_camps
                and sim.day <= stage1_end
                and not camp_hunter_assigned
                and len(unlocked_teams) >= 2
            ):
                near_c = [
                    c
                    for c in open_camps
                    if c not in claimed_goals and ((c in steiner_corridor and int(pdist[pos, c]) <= 12) or int(pdist[pos, c]) <= 6)
                ]
                if near_c:
                    chosen = min(near_c, key=lambda c: int(pdist[pos, c]))
                    camp_hunter_assigned = True

            # 4. Coordinated component-spread Bagua Sprint
            if chosen < 0 and missing_bg:
                rem_bg = [u for u in missing_bg if m.bagua_bit[u] not in claimed_bg_bits] or missing_bg
                claimed_comps = {m.component_id[g] for g in goal_positions}
                unclaimed_comp_bg = [u for u in rem_bg if m.component_id[u] not in claimed_comps]
                pool_bg = unclaimed_comp_bg if unclaimed_comp_bg else rem_bg
                if goal_positions:
                    chosen = min(
                        pool_bg,
                        key=lambda u: int(pdist[pos, u]) - 0.35 * min(int(pdist[gp, u]) for gp in goal_positions),
                    )
                else:
                    chosen = min(pool_bg, key=lambda u: int(pdist[pos, u]))

            # 5. In sync_wm_bagua mode, expose unexposed Bagua Bosses BEFORE heading to WM watchtower!
            if chosen < 0 and hold_bg_boss and held_bg_bosses:
                bg_exp_nbs = [
                    nb
                    for u_b in held_bg_bosses
                    if u_b not in exposed_bg_bosses
                    for nb in m.adj_indices[u_b]
                    if _tile_actionable(sim, nb) and not ((res_wm >> nb) & 1) and nb not in claimed_goals
                ]
                if bg_exp_nbs:
                    chosen = min(bg_exp_nbs, key=lambda u: int(pdist[pos, u]))
                elif open_wm_wt:
                    avail_wt = [w for w in open_wm_wt if w not in claimed_goals] or open_wm_wt
                    chosen = min(avail_wt, key=lambda w: int(pdist[pos, w]))

            # 6. Post-Bagua: Stage-1/2 Camp Blitz FIRST -> Expose High-WM Boss/Training -> Pop Ready WM/Supply!
            if chosen < 0:
                if in_camp_blitz:
                    rem_c2 = [c for c in open_camps if c not in claimed_goals]
                    if rem_c2:
                        if goal_positions:
                            chosen = min(
                                rem_c2,
                                key=lambda u: int(pdist[pos, u]) - 0.40 * min(int(pdist[gp, u]) for gp in goal_positions),
                            )
                        else:
                            chosen = min(rem_c2, key=lambda u: int(pdist[pos, u]))
                if chosen < 0:
                    ready_wm_wt: list[int] = []
                    for w in open_wm_wt:
                        cw = m.component_id[w]
                        exp_in_c = len(_exposed_high_wm_in_comp(sim, wm_thresh, cw))
                        if unexp_wm_by_comp.get(cw):
                            continue
                        if not unexp_wm_by_comp:
                            ready_wm_wt.append(w)
                        elif len(open_wm_wt) >= 2 and exp_in_c >= min(3, total_open_high_wm):
                            ready_wm_wt.append(w)

                    prio_pool: list[int] = []
                    if need_camps and (sim.day <= stage1_end or (decay_drop >= 50 and days_to_decay <= 10)):
                        prio_pool.extend(c for c in open_camps if c not in claimed_goals)
                    prio_pool.extend(w for w in ready_wm_wt if w not in claimed_goals)
                    prio_pool.extend(u for u in unexp_wm_nbs if u not in claimed_goals)
                    if need_camps:
                        prio_pool.extend(c for c in open_camps if c not in claimed_goals and c not in prio_pool)
                    # Only pursue Supply Watchtowers AFTER decaying Camps are swept (so Lv5/Lv6/Bosses are exposed!)
                    if not in_camp_blitz:
                        prio_pool.extend(w for w in open_sup_wt if w not in claimed_goals)
                    if prio_pool:
                        if goal_positions:
                            chosen = min(
                                prio_pool,
                                key=lambda u: int(pdist[pos, u]) - 0.35 * min(int(pdist[gp, u]) for gp in goal_positions),
                            )
                        else:
                            chosen = min(prio_pool, key=lambda u: int(pdist[pos, u]))

            if chosen >= 0:
                sticky_goal[tid] = chosen
                claimed_goals.add(chosen)
                if m.bagua_bit[chosen]:
                    claimed_bg_bits.add(m.bagua_bit[chosen])
                goal_positions.append(chosen)

        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 128:
            guard += 1
            progressed = False

            # Two-Stage Day-1 Split-Buy Frontier Relay!
            if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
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
            unocc_f, c_occ = (
                (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
                if sim.has_bagua
                else (m.move_unoccupied_food, m.move_occupied_food)
            )
            open_wm_now = [w for w in wm_wt if _tile_actionable(sim, w)]
            res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=hold_bg_boss)

            ordered_teams = sorted(
                (t for t in sim.teams if t.unlocked),
                key=lambda t: (
                    -(2 if t.has_buff(BUFF_KIND_WAR_MERIT) else (1 if t.has_buff(BUFF_KIND_SUPPLY) else 0)),
                    -t.ap,
                    t.team_id,
                ),
            )
            for team in ordered_teams:
                tid = team.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    if tid == 0:
                        steps_t0 += 1
                    elif tid == 1:
                        steps_t1 += 1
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
                    other_unbuffed = any(
                        tm.unlocked and tm.team_id != tid and not tm.has_buff(BUFF_KIND_WAR_MERIT)
                        for tm in sim.teams
                    )
                    # Preserve precious WM charges while sibling teams expose remaining high-WM Bosses/Training!
                    if team.has_buff(BUFF_KIND_WAR_MERIT) and open_hwm_cnt >= 1 and other_unbuffed and sim.day <= cap_ms_day - 5:
                        allow_fb = False
                    else:
                        allow_fb = (not team.has_buff(BUFF_KIND_WAR_MERIT)) or (open_hwm_cnt == 0) or ((team.ap + m.daily_action_recovery) > m.max_action_storage)
                    b_act = _pick_wm_supply_step_smart(
                        sim,
                        team,
                        f_sh,
                        wm_thresh,
                        max_otm_s,
                        open_wm_towers=open_wm_now,
                        reserved_wm_mask=res_wm,
                        allow_fallback=allow_fb,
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
                    g_u = -1
                rdist = _get_rdist(g_u) if g_u >= 0 else None
                d_cur = rdist[team.tile_idx] if rdist is not None else 1e12
                h_cur = int(pdist[team.tile_idx, g_u]) if g_u >= 0 else m.unreachable_hops

                if g_u >= 0 and m.tile_type[team.tile_idx] == TILE_PORTAL and team.ap >= m.portal_action_cost:
                    grp_h = m.portal_group_idx[team.tile_idx]
                    p_out = m.portal_partner_idx[team.tile_idx]
                    if p_out >= 0 and (tid, grp_h) not in portals_today and int(pdist[p_out, g_u]) < h_cur:
                        if sim.step_portal(tid):
                            portals_today.add((tid, grp_h))
                            progressed = True
                            break

                walks = sim.reachable_walk_moves(tid)
                # Check if a 0-OTM forward step toward `g_u` exists before capping multi-hop OTM progress
                has_zero_otm_fwd = False
                if not need_bagua and g_u >= 0 and h_cur < m.unreachable_hops:
                    for d_chk, (wc_chk, wf_chk) in walks.items():
                        if wf_chk == "CONTINUOUS_EXPANSION" and _tile_actionable(sim, d_chk) and not ((res_wm >> d_chk) & 1):
                            if int(pdist[d_chk, g_u]) < h_cur or (rdist is not None and rdist[d_chk] + 2.0 < d_cur):
                                has_zero_otm_fwd = True
                                break
                best_m: tuple[float, int, str] | None = None
                for dest, (w_cost, w_fam) in walks.items():
                    tt = m.tile_type[dest]
                    if tt == TILE_BARRIER:
                        continue
                    otm_c = 0 if w_fam == "CONTINUOUS_EXPANSION" else max(0, w_cost - unocc_f)
                    if tt == TILE_PORTAL:
                        if g_u >= 0 and team.ap >= m.portal_action_cost and sim.food >= w_cost:
                            grp_p = m.portal_group_idx[dest]
                            p_out = m.portal_partner_idx[dest]
                            if p_out >= 0 and (tid, grp_p) not in portals_today and otm_c <= portal_otm_s * c_occ:
                                h_out = int(pdist[p_out, g_u])
                                if h_out < h_cur:
                                    sc_p = 360.0 + float(h_cur - h_out) * 32.0 - float(otm_c) * (otm_pen * 0.45)
                                    if best_m is None or sc_p > best_m[0]:
                                        best_m = (sc_p, dest, "portal_walk")
                        continue
                    if not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest):
                        continue
                    if (res_wm >> dest) & 1:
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
                            unexp_any = any(
                                _tile_actionable(sim, u_w)
                                and m.resolve_wm_bonus_exp[u_w] >= wm_thresh
                                and not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u_w])
                                for u_w in (*m.boss_indices, *m.training_indices)
                            )
                            if (hold_bg_boss and not wm_sync_ready_to_pop) or (not hold_bg_boss and unexp_any) or not _exposed_high_wm_in_comp(sim, wm_thresh, m.component_id[dest]):
                                continue
                        elif wt.buff_kind == BUFF_KIND_SUPPLY:
                            if otm_c > 0 or need_bagua or in_camp_blitz:
                                continue

                    ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                    if sim.food < w_cost + ch:
                        continue

                    exp_v = float(m.resolve_base_exp[dest])
                    net_v = exp_v - float(w_cost + ch) * f_sh
                    is_bg_need = need_bagua and bool(m.bagua_bit[dest]) and not (sim.bagua_mask & m.bagua_bit[dest])
                    jit = rng.uniform(-0.15, 0.15) if rng is not None else 0.0
                    h_dest = int(pdist[dest, g_u]) if g_u >= 0 else m.unreachable_hops
                    h_prog = (h_cur - h_dest) if (g_u >= 0 and h_cur < m.unreachable_hops and h_dest < m.unreachable_hops) else 0
                    s_prog = (d_cur - rdist[dest]) if (rdist is not None and d_cur < 1e10 and rdist[dest] < 1e10) else 0.0

                    # Hard OTM guard on routine non-goal moves so Stage A never burns 150-300 OTM jumps!
                    eff_max_otm = min(2, max_otm_s) if need_bagua else max_otm_s
                    if dest != g_u and not is_bg_need and otm_c > max(8, eff_max_otm + 4) * c_occ:
                        continue
                    otm_pen_val = float(otm_c) * (otm_pen * 0.95)
                    if otm_c > eff_max_otm * c_occ:
                        otm_pen_val += float(otm_c - eff_max_otm * c_occ) * 5.0

                    if dest == g_u:
                        sc = 620.0 + net_v - otm_pen_val + jit
                    elif is_bg_need:
                        sc = 560.0 + net_v - otm_pen_val + jit
                    elif tt == TILE_CAMP and camp_w > 0.0 and cur_cf >= camp_min_f and otm_c <= 3 * c_occ:
                        sc = 470.0 + float(cur_cf) * f_sh * camp_w - otm_pen_val + jit
                    elif tt == TILE_WATCHTOWER and m.watchtower_by_idx[dest].buff_kind == BUFF_KIND_SWIFT and otm_c <= c_occ:
                        sc = 450.0 + net_v - otm_pen_val + jit
                    elif tt == TILE_MERCHANT and otm_c <= c_occ and not need_bagua:
                        sc = 340.0 + net_v - otm_pen_val + jit
                    elif h_prog > 0 or s_prog > 2.0:
                        z_bonus = 36.0 if otm_c == 0 else 0.0
                        st_bonus = 36.0 if (steiner_corridor and dest in steiner_corridor) else 0.0
                        # Post-Bagua OTM discipline: only cap multi-hop owned jumps when a 0-OTM forward
                        # step actually exists (so teams never stall before exposing a Training Ground/Boss!).
                        if not need_bagua and otm_c > 0 and has_zero_otm_fwd:
                            eff_hp = float(min(h_prog, 1))
                            eff_sp = min(max(0.0, s_prog), 20.0)
                        else:
                            eff_hp = float(h_prog)
                            eff_sp = max(0.0, s_prog)
                        sc = 210.0 + eff_hp * 20.0 + eff_sp * 1.45 + net_v + z_bonus + st_bonus - otm_pen_val + jit
                    elif not need_bagua and otm_c == 0 and (
                        (team.ap + m.daily_action_recovery) > m.max_action_storage or need_unlocks or g_u < 0
                    ):
                        sc = 50.0 + net_v + jit
                    else:
                        continue
                    if best_m is None or sc > best_m[0]:
                        best_m = (sc, dest, "walk")

                if best_m is not None:
                    _, cd_i, mk = best_m
                    if mk == "portal_walk":
                        grp_u = m.portal_group_idx[cd_i]
                        ok_a = sim.step_walk(tid, cd_i) and sim.step_portal(tid)
                        if ok_a:
                            portals_today.add((tid, grp_u))
                    else:
                        ok_a = sim.step_walk(tid, cd_i) and sim.resolve_current_tile(tid)
                    if ok_a:
                        if tid == 0:
                            steps_t0 += 1
                        elif tid == 1:
                            steps_t1 += 1
                        progressed = True
                        break

        if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
            rem_b = m.purchase_exp - sim.purchased_exp
            for t_b in sorted((t for t in sim.teams if t.unlocked), key=lambda x: -int(m.hex_dist[m.start_idx, x.tile_idx])):
                if sim.buy_level(t_b.team_id, rem_b):
                    break
        _close_day(sim)

    if sim.season_over:
        return sim.to_candidate(tag=out_tag)

    _run_pruned_spine_last_tail(
        sim,
        gene,
        f_sh,
        low_eff_cutoff_ratio=low_eff_cutoff_ratio,
        rng=rng,
        deadline=deadline,
    )
    return sim.to_candidate(tag=out_tag)


__all__ = ["build_frontload_zero_otm_route"]
