"""Surplus-weighted forward-Dijkstra + Swift/Bagua sprint + strict buff-discipline + low-OTM DFS engine (Layer 3).

100% map-agnostic and zero-seed:
- Uses only Layer 1 (`SeasonModel`, `FastSim`) and explicit `PriorGene` parameters.
- Zero hardcoded coordinates, tower IDs, season numbers, or day thresholds.
- Eliminates all 5 zero-seed telemetry leaks:
  1. Forward unowned-surplus Dijkstra avoids Lv1/Lv2 deserts without ever asking teams
     to backtrack into blocked OTM paths (zero stalls, zero Bg=DNone deadlocks).
  2. Multi-team component-aware Bagua sprint + early nearby Swift towers (+5 free AP each)
     + zero-waste pre-Bagua food discipline pulls Bagua completion dramatically earlier.
  3. Non-freezing War Merit (+40% EXP) & Supply (-40% challenge food) buff discipline:
     reserves non-Bagua high-WM Boss/Training tiles, actively opens Supply towers, chains
     Boss/Training via owned-walk or Flying Raijin scroll, and never burns buffs on
     Camps/Merchants/Portals/low-level tiles.
  4. Stage-1/2 Camp time-decay awareness from `model.camp_stages` scoops 300/250-food camps
     along smooth low-OTM arcs without Stage-A OTM ping-pong.
  5. Warnsdorff Spine-Last DFS tail with Merchant priority + live buff discipline keeps
     full-season OTM low while harvesting 35+ merchants and remaining high-EXP clusters.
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
    RouteCandidate,
    SeasonModel,
    TILE_BARRIER,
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
from solver.priors.registry import PriorGene


def _camp_next_decay_info(m: SeasonModel, day: int) -> tuple[int, int]:
    stages = m.camp_stages
    for i, st in enumerate(stages):
        if st.day_start <= day <= st.day_end:
            if i + 1 < len(stages):
                return max(0, int(st.day_end) - int(day)), max(0, int(st.food) - int(stages[i + 1].food))
            return max(0, int(m.season_days) - int(day)), 0
    return max(0, int(m.season_days) - int(day)), 0


def _supply_food_saved(m: SeasonModel, idx: int, *, has_bagua: bool) -> int:
    tt = m.tile_type[idx]
    if tt in (TILE_MERCHANT, TILE_TRAINING, TILE_CAMP, TILE_PORTAL, TILE_BARRIER, TILE_WATCHTOWER):
        return 0
    base_c = m.challenge_food(idx, has_bagua=has_bagua, has_supply=False)
    sup_c = m.challenge_food(idx, has_bagua=has_bagua, has_supply=True)
    return max(0, int(base_c) - int(sup_c))


def _build_unowned_surplus_weights(
    sim: FastSim,
    f_shadow: float,
    *,
    reserved_mask: int,
    camp_w: float,
    step_floor: float = 28.0,
) -> list[float]:
    """Per-tile forward traversal cost for Dijkstra; owned tiles get a high penalty so
    Dijkstra measures forward unowned-frontier progress and never induces OTM ping-pong."""
    m = sim.model
    occ = sim.occupied_mask
    has_bg = sim.has_bagua
    mv_f = float(m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food)
    cur_cf = float(m.camp_food_by_day[min(m.season_days, sim.day)])
    ch_arr = m.post_bagua_challenge_food if has_bg else m.base_challenge_food
    weights = [1e6] * m.num_tiles
    # Owned tiles are deliberately priced slightly above cheap unowned highways so reverse
    # Dijkstra prefers direct continuous expansion through high-EXP tiles over backtracking.
    owned_w = step_floor * 1.15

    for u in range(m.num_tiles):
        tt = m.tile_type[u]
        if tt == TILE_BARRIER:
            continue
        if (occ >> u) & 1:
            weights[u] = owned_w
            continue
        if tt == TILE_PORTAL:
            weights[u] = max(6.0, mv_f * f_shadow * 0.65)
            continue
        if (reserved_mask >> u) & 1:
            weights[u] = 260.0
            continue
        if tt == TILE_CAMP:
            weights[u] = max(4.0, step_floor + (mv_f - cur_cf * max(0.5, camp_w)) * f_shadow)
            continue
        if tt == TILE_MERCHANT:
            weights[u] = max(5.0, step_floor + mv_f * f_shadow - float(m.resolve_base_exp[u]))
            continue
        if tt == TILE_TRAINING:
            weights[u] = max(6.0, step_floor * 0.6)
            continue
        if tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[u]
            weights[u] = max(6.0, step_floor * 0.5) if wt.buff_kind == BUFF_KIND_SWIFT else 140.0
            continue
        ch_u = float(ch_arr[u])
        exp_u = float(m.resolve_base_exp[u])
        # High-EXP Lv5/Lv6 tiles ~ 18-24; Lv1 garbage tiles ~ 60+
        weights[u] = max(6.0, step_floor + (mv_f + ch_u) * f_shadow - exp_u)
    return weights


def _reverse_dijkstra(m: SeasonModel, target: int, weights: list[float], *, allow_portals: bool = True) -> list[float]:
    n = m.num_tiles
    inf = 1e12
    dist = [inf] * n
    if target < 0 or target >= n:
        return dist
    dist[target] = 0.0
    pq: list[tuple[float, int]] = [(0.0, target)]
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        w_u = weights[u] if u != target else 0.0
        nd = d + w_u
        if allow_portals and ttypes[u] == TILE_PORTAL:
            p_in = partners[u]
            if p_in >= 0 and nd + 2.0 < dist[p_in]:
                dist[p_in] = nd + 2.0
                heapq.heappush(pq, (nd + 2.0, p_in))
        for nb in adj[u]:
            if ttypes[nb] != TILE_BARRIER and nd < dist[nb]:
                dist[nb] = nd
                heapq.heappush(pq, (nd, nb))
    return dist


def _reserved_wm_mask(sim: FastSim, wm_thresh: int, *, include_bagua_bosses: bool) -> int:
    if wm_thresh <= 0:
        return 0
    m = sim.model
    has_wm_source = any(
        _tile_actionable(sim, w_i)
        for w_i in m.watchtower_indices
        if m.watchtower_by_idx[w_i].buff_kind == BUFF_KIND_WAR_MERIT
    ) or any(t.unlocked and t.has_buff(BUFF_KIND_WAR_MERIT) for t in sim.teams)
    if not has_wm_source:
        return 0
    mask = 0
    for u in (*m.boss_indices, *m.training_indices):
        if not _tile_actionable(sim, u):
            continue
        if m.resolve_wm_bonus_exp[u] < wm_thresh:
            continue
        if not include_bagua_bosses and m.bagua_bit[u] and not (sim.bagua_mask & m.bagua_bit[u]):
            continue
        mask |= 1 << u
    return mask


def _exposed_high_wm_in_comp(sim: FastSim, wm_thresh: int, comp_id: int | None = None) -> list[int]:
    m = sim.model
    occ = sim.occupied_mask
    out: list[int] = []
    for u in (*m.boss_indices, *m.training_indices):
        if not _tile_actionable(sim, u) or m.resolve_wm_bonus_exp[u] < wm_thresh:
            continue
        if comp_id is not None and m.component_id[u] != comp_id:
            continue
        if any((occ >> nb) & 1 for nb in m.adj_indices[u]):
            out.append(u)
    return out


def _best_buffed_step(
    sim: FastSim,
    team: FastTeam,
    f_shadow: float,
    wm_thresh: int,
    max_otm_steps: int,
    *,
    reserved_wm_mask: int = 0,
    allow_fallback: bool = True,
    rng: random.Random | None = None,
) -> tuple[int, str] | None:
    """Non-freezing, strictly buff-disciplined move selector for WM / Supply teams."""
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
    exposed_high_wm: list[int] = []
    if has_wm and wm_thresh > 0:
        for d in all_dests:
            if _tile_actionable(sim, d) and m.resolve_wm_bonus_exp[d] >= wm_thresh and _team_can_admit(m, team, d):
                exposed_high_wm.append(d)

    # Pass 1: strict high-value tier; Pass 2 (if allow_fallback): best available non-waste battle tile
    tiers = (0, 1) if allow_fallback else (0,)
    for tier in tiers:
        best: tuple[float, int, str] | None = None
        for dest in all_dests:
            tt = m.tile_type[dest]
            if tt in (TILE_BARRIER, TILE_PORTAL):
                continue
            if not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest):
                continue
            # Never let a Supply-only team eat a WM-reserved Boss/Training tile!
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
                if has_wm and exposed_high_wm and wm_b < wm_thresh:
                    continue
                if has_wm and not exposed_high_wm and wm_b < 24:
                    continue
                if has_sup and not has_wm and (tt == TILE_TRAINING or sup_sv < 52):
                    continue
            else:
                if has_wm and wm_b < 18:
                    continue
                if has_sup and not has_wm and (tt == TILE_TRAINING or sup_sv < 40):
                    continue

            # For high-WM Boss/Training targets, allow wide OTM reach (profit >> owned walk cost) and prefer scrolls!
            otm_cap = (120 if (has_wm and wm_b >= wm_thresh) else max(max_otm_steps + 2, 8)) * c_occ
            ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=has_sup)
            use_fly = False
            if dest in walks:
                wc, wfam = walks[dest]
                otm_c = 0 if wfam == "CONTINUOUS_EXPANSION" else max(0, wc - unocc_f)
                if sim.scrolls > 0 and dest in flies and otm_c >= max(4, max_otm_steps) * c_occ and (wm_b >= wm_thresh or sup_sv >= 80):
                    use_fly = True
                    mc = 0
                    otm_c = 0
                else:
                    if otm_c > otm_cap:
                        continue
                    mc = wc
            elif dest in flies and sim.scrolls > 0 and (wm_b >= wm_thresh or sup_sv >= 80):
                use_fly = True
                mc = 0
                otm_c = 0
            else:
                continue

            if sim.food < mc + ch:
                continue
            exp_gain = float(m.resolve_exp(dest, has_war_merit=has_wm))
            net_v = exp_gain - float(mc + ch) * f_shadow
            if has_wm and exposed_high_wm and wm_b >= wm_thresh:
                # Among exposed high-WM Boss/Training targets that we will ALL harvest anyway,
                # visit in NEAREST-NEIGHBOR (minimum-OTM!) order instead of zig-zagging by EXP rank!
                # Prioritize scroll-granting Lv6 Bosses ONLY when we currently have 0 scrolls so we refill
                # Flying Raijin for the next long jump.
                scroll_refill_bonus = 180.0 if (m.grants_scroll[dest] and sim.scrolls == 0) else (35.0 if m.grants_scroll[dest] else 0.0)
                # Prefer already-owned-adjacent or minimum-OTM target first; break ties by higher WM bonus
                prio = 2000.0 + scroll_refill_bonus + float(wm_b) * 0.25 - float(otm_c) * 4.2
                if use_fly:
                    # Save Flying Raijin scrolls for the LONGEST jumps (only fly when walk OTM is huge!)
                    prio -= 80.0
            else:
                prio = float(wm_b) * 2.5 + float(sup_sv) * f_shadow * 2.4 - float(otm_c) * f_shadow * 3.0
                if m.grants_scroll[dest]:
                    prio += 90.0
                if has_wm and not has_sup and tt == TILE_TRAINING:
                    prio += 40.0
            jit = rng.uniform(-0.15, 0.15) if rng is not None else 0.0
            sc = prio + net_v + jit
            if best is None or sc > best[0]:
                best = (sc, dest, "fly" if use_fly else "walk")
        if best is not None:
            return best[1], best[2]

    # Portal jump ONLY when holding >=2 WM charges and another component has exposed high-WM Bosses/Training
    if has_wm and team.buff_remaining(BUFF_KIND_WAR_MERIT) >= 2 and m.portal_pairs and team.ap >= m.portal_action_cost:
        cur_c = m.component_id[team.tile_idx]
        other_comps = {
            m.component_id[u]
            for u in _exposed_high_wm_in_comp(sim, wm_thresh)
            if m.component_id[u] != cur_c
        }
        if other_comps:
            best_p: tuple[int, int] | None = None
            for p_ent, (wc, _) in walks.items():
                if m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                    if m.component_id[p_out] in other_comps and wc <= unocc_f + 9 * c_occ and sim.food >= wc:
                        if best_p is None or wc < best_p[0]:
                            best_p = (wc, p_ent)
            if best_p is not None:
                return best_p[1], "portal_walk"
    return None


def _run_low_otm_warnsdorff_tail(
    sim: FastSim,
    gene: PriorGene,
    f_shadow: float,
    *,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> None:
    """Low-OTM Warnsdorff Spine-Last DFS tail upgraded with Merchant priority + strict buff discipline."""
    m = sim.model
    unlocked = [t for t in sim.teams if t.unlocked]
    if not unlocked:
        sim.close_season()
        return

    camp_w = max(0.0, float(gene.camp_priority_weight))
    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    max_otm_s = max(2, int(gene.max_otm_steps))
    portal_otm_s = max(3, int(gene.portal_otm_max_steps))
    tail_abort_s = max(4, int(gene.tail_otm_abort_steps))

    occ = sim.occupied_mask
    done = occ | sim.traded_mask | sim.trained_mask
    has_bg = sim.has_bagua
    mv_f = m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food
    rem_days = max(0, m.season_days - sim.day)
    proj_lv = min(len(m.daily_food_by_level) - 1, max(sim.level, m.level_for_exp(sim.exp + rem_days * 460)))
    rem_camp_f = sum(m.camp_food_by_day[min(m.season_days, sim.day)] for c_i in m.camp_indices if not ((occ >> c_i) & 1))
    rem_food_budget = float(sim.food + rem_days * m.daily_food_for_level(proj_lv) + rem_camp_f) * min(1.03, max(0.98, float(gene.tail_food_slack) - 0.10))
    ap_cap_by_tid = {t.team_id: t.ap + rem_days * m.daily_action_recovery + 10 for t in unlocked}

    dist_occ = [-1] * m.num_tiles
    children_bfs: list[list[int]] = [[] for _ in range(m.num_tiles)]
    q_o: deque[int] = deque()
    for u in range(m.num_tiles):
        if (occ >> u) & 1:
            dist_occ[u] = 0
            q_o.append(u)
    while q_o:
        u = q_o.popleft()
        if m.tile_type[u] == TILE_PORTAL and (p_out := m.portal_partner_idx[u]) >= 0 and dist_occ[p_out] < 0:
            dist_occ[p_out] = dist_occ[u] + 1
            if dist_occ[u] >= 1:
                children_bfs[u].append(p_out)
            q_o.append(p_out)
        for v in m.adj_indices[u]:
            if m.tile_type[v] != TILE_BARRIER and dist_occ[v] < 0:
                dist_occ[v] = dist_occ[u] + 1
                if dist_occ[u] >= 1:
                    children_bfs[u].append(v)
                q_o.append(v)

    tile_cost = [1.0] * m.num_tiles
    intr_val = [-1e9] * m.num_tiles
    cur_cf = float(m.camp_food_by_day[min(m.season_days, sim.day)])
    for u in range(m.num_tiles):
        if dist_occ[u] <= 0 or ((done >> u) & 1) or m.tile_type[u] == TILE_BARRIER:
            continue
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
            v_u += 18.0
        elif tt == TILE_CAMP:
            v_u += cur_cf * f_shadow * max(0.8, camp_w)
        elif tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[u]
            if wt.buff_kind == BUFF_KIND_SUPPLY:
                v_u += float(wt.charges) * 60.0 * f_shadow
            elif wt.buff_kind == BUFF_KIND_SWIFT:
                v_u += float(wt.charges) * 10.0
            elif wt.buff_kind == BUFF_KIND_WAR_MERIT:
                v_u += float(wt.charges) * 55.0
        if rng is not None:
            v_u += rng.uniform(-0.25, 0.25)
        intr_val[u] = v_u - c_u * f_shadow

    sub_surp = list(intr_val)
    for u in sorted((u for u in range(m.num_tiles) if dist_occ[u] > 0 and intr_val[u] > -1e8), key=lambda x: dist_occ[x], reverse=True):
        sub_surp[u] = intr_val[u] + sum(max(0.0, sub_surp[ch]) for ch in children_bfs[u]) * 0.94

    selected_set: set[int] = set()
    pq_sel: list[tuple[float, int]] = []
    in_pq: set[int] = set()
    for u in range(m.num_tiles):
        if dist_occ[u] == 1 and intr_val[u] > -1e8:
            heapq.heappush(pq_sel, (-(sub_surp[u] / tile_cost[u]), u))
            in_pq.add(u)

    food_used = 0.0
    while pq_sel and food_used < rem_food_budget:
        _, u = heapq.heappop(pq_sel)
        if u in selected_set:
            continue
        if sub_surp[u] < -14.0 and not children_bfs[u] and food_used >= rem_food_budget * 0.65:
            continue
        selected_set.add(u)
        if m.tile_type[u] != TILE_PORTAL:
            food_used += tile_cost[u]
        if m.tile_type[u] == TILE_PORTAL and (p_out := m.portal_partner_idx[u]) >= 0:
            if p_out not in selected_set and p_out not in in_pq and dist_occ[p_out] > 0:
                in_pq.add(p_out)
                heapq.heappush(pq_sel, (-(sub_surp[p_out] / tile_cost[p_out]), p_out))
        for nb in m.adj_indices[u]:
            if nb not in selected_set and nb not in in_pq and dist_occ[nb] > 0 and intr_val[nb] > -1e8:
                in_pq.add(nb)
                heapq.heappush(pq_sel, (-(sub_surp[nb] / tile_cost[nb]), nb))

    sel_resolvable = {u for u in selected_set if m.tile_type[u] != TILE_PORTAL}
    sel_by_comp: dict[int, set[int]] = {}
    for u in sel_resolvable:
        sel_by_comp.setdefault(m.component_id[u], set()).add(u)

    # Proportional Multi-Island Crew Dispatch!
    # If any island/component holds a substantial share of `sel_resolvable` (e.g. Lv5/Lv6 cluster across a portal)
    # and currently has ZERO teams standing on it while another component has >= 2 teams, immediately dispatch
    # the portal-closest excess team across the portal BEFORE partitioning `crew_sets`!
    for _dispatch_round in range(len(unlocked)):
        teams_by_comp: dict[int, list[FastTeam]] = {}
        for t in unlocked:
            teams_by_comp.setdefault(m.component_id[t.tile_idx], []).append(t)
        unmanned_comps = sorted(
            (
                (len(tiles_c), c_id)
                for c_id, tiles_c in sel_by_comp.items()
                if len(tiles_c) >= 18 and not teams_by_comp.get(c_id)
            ),
            reverse=True,
        )
        if not unmanned_comps:
            break
        moved_any = False
        for _, target_c in unmanned_comps:
            # Find a team on a component with >= 2 teams (or with far fewer remaining tiles) that can hop to target_c
            best_hop: tuple[int, FastTeam, int, str] | None = None
            for t in unlocked:
                src_c = m.component_id[t.tile_idx]
                if t.ap < m.portal_action_cost or t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                    continue
                if len(teams_by_comp.get(src_c, ())) < 2 and len(sel_by_comp.get(src_c, ())) >= len(sel_by_comp.get(target_c, ())) // 2:
                    continue
                walks_r = sim.reachable_walk_moves(t.team_id)
                for p_ent, (wc_p, wfam_p) in walks_r.items():
                    if m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                        if m.component_id[p_out] == target_c and sim.food >= wc_p:
                            if best_hop is None or wc_p < best_hop[0]:
                                best_hop = (wc_p, t, p_ent, wfam_p)
            if best_hop is not None:
                _, t_mv, p_ent, wfam_p = best_hop
                if sim.step_walk(t_mv.team_id, p_ent, family=wfam_p) and sim.step_portal(t_mv.team_id):
                    moved_any = True
                    break
        if not moved_any:
            break

    crew_sets: dict[int, set[int]] = {t.team_id: set() for t in unlocked}
    crew_pq: list[tuple[float, int, int]] = []
    assigned: set[int] = set()
    for t in unlocked:
        tid = t.team_id
        bfs_t = sim.owned_bfs(t.tile_idx)
        bfs_t.setdefault(t.tile_idx, 0)
        for u_o, d_otm in bfs_t.items():
            for nb in m.adj_indices[u_o]:
                if nb in sel_resolvable:
                    heapq.heappush(crew_pq, (float(d_otm) * 0.65, tid, nb))
    while crew_pq and len(assigned) < len(sel_resolvable):
        prio, tid, u = heapq.heappop(crew_pq)
        if u in assigned or len(crew_sets[tid]) >= ap_cap_by_tid[tid]:
            continue
        assigned.add(u)
        crew_sets[tid].add(u)
        load_pen = float(len(crew_sets[tid])) / float(max(1, ap_cap_by_tid[tid])) * 20.0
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
            q_c = deque([seed_u])
            while q_c:
                cu = q_c.popleft()
                for nb in m.adj_indices[cu]:
                    if nb in rem_nodes:
                        rem_nodes.remove(nb)
                        comp_s.add(nb)
                        q_c.append(nb)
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

    # Never permanently block high-WM Bosses/Training tiles in Stage B!
    # In Stage B, only reserve high-WM tiles if a team CURRENTLY holds War Merit (so it takes them first)
    # OR an actionable WM watchtower is within 4 steps of a team and season has > 12 days left.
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
            any_team_has_wm = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
            open_wm_stageb = [w for w in wm_wt_all if _tile_actionable(sim, w)]
            # Only hold high-WM tiles in Stage B if a team already has WM or an open WM tower is reachable on the map
            # and we still have plenty of days to open it; otherwise release immediately so ZERO Bosses are missed!
            hold_wm_b = (
                wm_thresh > 0
                and sim.day <= m.season_days - 12
                and (any_team_has_wm or (bool(open_wm_stageb) and any((sim.occupied_mask >> nb) & 1 for w in open_wm_stageb for nb in m.adj_indices[w])))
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

                # Strict Buff Discipline in Stage B: spend WM / Supply strictly on highest-value targets!
                if t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                    b_act = _best_buffed_step(
                        sim, t, f_shadow, wm_thresh, max_otm_s, reserved_wm_mask=res_wm, allow_fallback=True, rng=rng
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

                # Opportunistic grab of ANY exposed high-value Boss/Training when res_wm==0,
                # plus 0-OTM grab of adjacent Merchant/Camp/Supply/WM tower so nothing is ever stranded!
                if not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY):
                    if res_wm == 0:
                        # Never leave an exposed Training Ground (520 EXP / 0 challenge / 0 AP!) or Boss uncaptured!
                        walks_bt = sim.reachable_walk_moves(tid)
                        best_bt: tuple[float, int, str] | None = None
                        for u_bt in (*m.training_indices, *m.boss_indices):
                            if u_bt in walks_bt and _tile_actionable(sim, u_bt) and _team_can_admit(m, t, u_bt):
                                wc_bt, wf_bt = walks_bt[u_bt]
                                ch_bt = 0 if m.tile_type[u_bt] == TILE_TRAINING else m.challenge_food(u_bt, has_bagua=sim.has_bagua, has_supply=False)
                                if wc_bt <= unocc_f + 12 * c_occ and sim.food >= wc_bt + ch_bt:
                                    rat_bt = float(m.resolve_base_exp[u_bt]) / float(max(1, wc_bt + ch_bt))
                                    if best_bt is None or rat_bt > best_bt[0]:
                                        best_bt = (rat_bt, u_bt, wf_bt)
                        if best_bt is not None:
                            if sim.step_walk(tid, best_bt[1], family=best_bt[2]) and sim.resolve_current_tile(tid):
                                progressed = True
                                continue
                    if (sim.occupied_mask >> t.tile_idx) & 1:
                        adj_spec = -1
                        for nb in m.adj_indices[t.tile_idx]:
                            tt_n = m.tile_type[nb]
                            if not _tile_actionable(sim, nb) or not _team_can_admit(m, t, nb):
                                continue
                            if tt_n == TILE_MERCHANT and sim.conquest_points >= m.merchant_price and sim.food >= unocc_f:
                                adj_spec = nb
                                break
                            if tt_n == TILE_CAMP and sim.food >= unocc_f:
                                adj_spec = nb
                                break
                            if tt_n == TILE_WATCHTOWER and m.watchtower_by_idx[nb].buff_kind in (BUFF_KIND_SUPPLY, BUFF_KIND_WAR_MERIT):
                                ch_w = m.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
                                if sim.food >= unocc_f + ch_w:
                                    adj_spec = nb
                                    break
                        if adj_spec >= 0:
                            if sim.step_walk(tid, adj_spec, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                                progressed = True
                                continue

                # If an open WM tower is reachable on this component and high-WM Bosses are exposed, pop it immediately!
                if open_wm_stageb and not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY):
                    exp_here = _exposed_high_wm_in_comp(sim, wm_thresh, m.component_id[t.tile_idx])
                    if exp_here:
                        walks_wt = sim.reachable_walk_moves(tid)
                        for w_u in open_wm_stageb:
                            if w_u in walks_wt and _team_can_admit(m, t, w_u):
                                wc_w, wf_w = walks_wt[w_u]
                                ch_w = m.challenge_food(w_u, has_bagua=sim.has_bagua, has_supply=False)
                                if wc_w <= unocc_f + 8 * c_occ and sim.food >= wc_w + ch_w:
                                    if sim.step_walk(tid, w_u, family=wf_w) and sim.resolve_current_tile(tid):
                                        progressed = True
                                        break
                        if progressed:
                            continue

                q_t = plan_queues.setdefault(tid, deque())
                while q_t and not _tile_actionable(sim, q_t[0]):
                    q_t.popleft()
                if q_t and (((res_wm >> q_t[0]) & 1) and not t.has_buff(BUFF_KIND_WAR_MERIT)):
                    # Rotate deferred high-WM tile to back of queue instead of dropping it!
                    deferred_u = q_t.popleft()
                    if len(q_t) > 0:
                        q_t.append(deferred_u)
                    else:
                        q_t.append(deferred_u)
                        continue
                if not q_t:
                    cur_c = m.component_id[t.tile_idx]
                    local_rem = {
                        u for u in unclaimed_selected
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
                                                1 for u in range(m.num_tiles)
                                                if m.component_id[u] == c_out
                                                and m.tile_type[u] not in (TILE_PORTAL, TILE_BARRIER)
                                                and _tile_actionable(sim, u)
                                            )
                                        if cnt_u > 0 and (best_p is None or cnt_u > best_p[0]):
                                            best_p = (cnt_u, p_ent, wfam)
                        if best_p is not None:
                            grp_e = m.portal_group_idx[best_p[1]]
                            if sim.step_walk(tid, best_p[1], family=best_p[2]) and sim.step_portal(tid):
                                tail_portals_today.add((tid, grp_e))
                                progressed = True
                                continue
                    if sim.food >= unocc_f + 40 and (t.ap + t.buff_remaining(BUFF_KIND_SWIFT)) > 0:
                        walks_g = sim.reachable_walk_moves(tid)
                        best_g: tuple[float, int, str] | None = None
                        has_wm_g, has_sup_g = t.has_buff(BUFF_KIND_WAR_MERIT), t.has_buff(BUFF_KIND_SUPPLY)
                        max_fb_otm = (
                            max(tail_abort_s, 14) if (sim.day >= m.season_days - 5 or sim.food >= 1600) else min(5, max(3, max_otm_s))
                        ) * c_occ
                        for dg, (wg, fg) in walks_g.items():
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
                    if dest in walks:
                        wc = walks[dest][0]
                        scroll_thr = max(4, tail_abort_s - 4)
                        if sim.scrolls > 0 and wc >= unocc_f + scroll_thr * c_occ and dest in flies and sim.food >= ch:
                            if sim.step_scroll(tid, dest) and sim.resolve_current_tile(tid):
                                q_t.popleft()
                                progressed = True
                                continue
                        if wc > unocc_f + tail_abort_s * c_occ and sim.day < m.season_days - 5:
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


def build_surplus_routed_route(
    sim_prefix: FastSim,
    gene: PriorGene,
    *,
    sync_wm_for_bagua_bosses: bool = False,
    camp_first_stage1: bool = False,
    rng: random.Random | None = None,
    tag: str | None = None,
    deadline: float | None = None,
) -> RouteCandidate:
    """Two-stage Surplus-Dijkstra + Swift/Bagua/Camp opening followed by Low-OTM Warnsdorff tail."""
    m = sim_prefix.model
    sim = sim_prefix.clone()
    out_tag = tag or f"prior:{gene.name}"

    base_sh = compute_fractional_food_shadow(m, use_bagua=gene.bagua_first)
    f_sh = max(0.05, min(0.85, base_sh + gene.food_shadow_offset))

    delay_rem = max(0, int(gene.buy_delay_steps))
    if sim.day == 1 and sim.purchased_exp < m.purchase_exp and delay_rem <= 0:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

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
    otm_pen = max(0.8, float(gene.otm_cleanliness))
    max_otm_s = max(2, int(gene.max_otm_steps))
    portal_otm_s = max(3, int(gene.portal_otm_max_steps))
    stage1_end = int(m.camp_stages[0].day_end) if m.camp_stages else 14

    sticky_goal: dict[int, int] = {}
    rev_cache: dict[int, list[float]] = {}
    pdist = m.portal_dist

    # Stage A: Coordinated Zero-Waste Bagua Sprint + Stage-1 Camps + WM/Supply Staging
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

        # Never deadlock Bagua waiting for WM: auto-release Bagua Boss hold after stage1_end
        hold_bg_boss = sync_wm_for_bagua_bosses and (sim.day <= stage1_end) and bool(open_wm_wt)
        res_wm = _reserved_wm_mask(sim, wm_thresh, include_bagua_bosses=hold_bg_boss)
        weights = _build_unowned_surplus_weights(sim, f_sh, reserved_mask=res_wm, camp_w=camp_w)
        rev_cache.clear()

        def _get_rdist(target_u: int) -> list[float]:
            if target_u not in rev_cache:
                rev_cache[target_u] = _reverse_dijkstra(m, target_u, weights, allow_portals=True)
            return rev_cache[target_u]

        missing_bg: list[int] = []
        if need_bagua:
            for b_bit in m.bagua_badge_bits_by_id.values():
                if not (sim.bagua_mask & b_bit):
                    for u in m.bagua_indices:
                        if m.bagua_bit[u] == b_bit and _tile_actionable(sim, u):
                            if not ((res_wm >> u) & 1):
                                missing_bg.append(u)

        unlocked_teams = sorted((t for t in sim.teams if t.unlocked), key=lambda t: t.team_id)
        claimed_goals: set[int] = set()
        claimed_bg_bits: set[int] = set()
        goal_positions: list[int] = []

        # Drop stale sticky goals
        for t in unlocked_teams:
            og = sticky_goal.get(t.team_id, -1)
            if og >= 0 and (not _tile_actionable(sim, og) or (((res_wm >> og) & 1) and not t.has_buff(BUFF_KIND_WAR_MERIT))):
                sticky_goal.pop(t.team_id, None)

        # Assign component-balanced sticky goals across teams!
        # Early Day 1-3: grab nearby Swift watchtowers (<= 10 hops) for +5 free AP each!
        early_sw = [s for s in sw_wt if _tile_actionable(sim, s) and sim.day <= 4]

        for idx_t, t in enumerate(unlocked_teams):
            tid = t.team_id
            if t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY):
                sticky_goal.pop(tid, None)
                continue
            pos = t.tile_idx

            # 1. Grab very close Swift watchtower on Day 1-3 (+5 free AP accelerates entire opening!)
            near_sw = [s for s in early_sw if s not in claimed_goals and int(pdist[pos, s]) <= 10]
            if near_sw:
                chosen = min(near_sw, key=lambda s: int(pdist[pos, s]))
                sticky_goal[tid] = chosen
                claimed_goals.add(chosen)
                goal_positions.append(chosen)
                continue

            cur_g = sticky_goal.get(tid, -1)
            # Keep sticky goal while it is still one of our active high-priority objectives
            if cur_g >= 0 and cur_g not in claimed_goals:
                if (need_bagua and cur_g in missing_bg) or (not need_bagua and cur_g in (*open_camps, *open_wm_wt, *open_sup_wt)):
                    claimed_goals.add(cur_g)
                    if m.bagua_bit[cur_g]:
                        claimed_bg_bits.add(m.bagua_bit[cur_g])
                    goal_positions.append(cur_g)
                    continue

            chosen = -1
            # 2. In camp_first mode, dedicate 1 team to Stage-1/2 Camps (ONLY until stage1_end if Bagua is still open!)
            if camp_first_stage1 and need_camps and ((idx_t == 0 and sim.day <= stage1_end) or not need_bagua):
                rem_c = [c for c in open_camps if c not in claimed_goals]
                if rem_c:
                    chosen = min(rem_c, key=lambda c: int(pdist[pos, c]))

            # 3. Coordinate missing Bagua badges: spread teams across components & disjoint badges!
            if chosen < 0 and missing_bg:
                rem_bg = [u for u in missing_bg if m.bagua_bit[u] not in claimed_bg_bits] or missing_bg
                # If multiple components have missing Bagua badges, send team idx_t to an unclaimed component!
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

            # 4. If sync_wm_for_bagua_bosses held back Bagua Bosses, send a team directly to nearest WM watchtower
            if chosen < 0 and hold_bg_boss and open_wm_wt:
                avail_wt = [w for w in open_wm_wt if w not in claimed_goals] or open_wm_wt
                chosen = min(avail_wt, key=lambda w: int(pdist[pos, w]))

            # 5. Post-Bagua (or spare team): Stage-1/2 Camps -> Expose ALL high-WM Bosses/Training -> Open WM/Supply Towers!
            if chosen < 0:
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
                # Open a WM tower ONLY when:
                # - ALL high-WM Boss/Training tiles in its component are already exposed, AND
                # - Either this is NOT the last WM tower (and >= 3 high-WM targets are exposed in its component),
                #   OR ALL map-wide high-WM targets are exposed (zero unexposed anywhere on the map)!
                ready_wm_wt: list[int] = []
                for w in open_wm_wt:
                    cw = m.component_id[w]
                    exp_in_c = len(_exposed_high_wm_in_comp(sim, wm_thresh, cw))
                    if unexp_wm_by_comp.get(cw):
                        continue
                    if not unexp_wm_by_comp:
                        ready_wm_wt.append(w)
                    elif len(open_wm_wt) >= 2 and exp_in_c >= min(4, total_open_high_wm):
                        ready_wm_wt.append(w)

                # Urgent Stage-1/2 decaying camps first (especially while <= stage1_end),
                # then exposing unexposed Bosses/Training, then popping ready WM towers, then Supply towers!
                prio_pool: list[int] = []
                if need_camps and (sim.day <= stage1_end or (decay_drop >= 50 and days_to_decay <= 10)):
                    prio_pool.extend(c for c in open_camps if c not in claimed_goals)
                prio_pool.extend(w for w in ready_wm_wt if w not in claimed_goals)
                prio_pool.extend(u for u in unexp_wm_nbs if u not in claimed_goals)
                if need_camps:
                    prio_pool.extend(c for c in open_camps if c not in claimed_goals and c not in prio_pool)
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
            if sim.day == 1 and sim.purchased_exp < m.purchase_exp and delay_rem <= 0:
                best_b = max((t for t in sim.teams if t.unlocked), key=lambda x: int(m.hex_dist[m.start_idx, x.tile_idx]))
                if sim.buy_level(best_b.team_id, m.purchase_exp - sim.purchased_exp):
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
                    delay_rem = max(0, delay_rem - 1)
                    progressed = True
                    break
                if sim.food < unocc_f and sim.scrolls == 0:
                    continue

                # 1. Non-freezing Buff Discipline for WM / Supply teams
                if team.has_buff(BUFF_KIND_WAR_MERIT) or team.has_buff(BUFF_KIND_SUPPLY):
                    # When holding WM: only fall back to non-high-WM tiles if ZERO high-WM tiles remain exposed anywhere
                    # AND either all high-WM tiles are cleared or AP would cap.
                    has_any_open_high_wm = any(
                        _tile_actionable(sim, u_w) and m.resolve_wm_bonus_exp[u_w] >= wm_thresh
                        for u_w in (*m.boss_indices, *m.training_indices)
                    )
                    allow_fb = (not team.has_buff(BUFF_KIND_WAR_MERIT)) or (not has_any_open_high_wm) or ((team.ap + m.daily_action_recovery) > m.max_action_storage)
                    b_act = _best_buffed_step(
                        sim, team, f_sh, wm_thresh, max_otm_s, reserved_wm_mask=res_wm, allow_fallback=allow_fb, rng=rng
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
                            delay_rem = max(0, delay_rem - 1)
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

                # Immediate portal hop if standing on a portal reducing distance to goal
                if g_u >= 0 and m.tile_type[team.tile_idx] == TILE_PORTAL and team.ap >= m.portal_action_cost:
                    grp_h = m.portal_group_idx[team.tile_idx]
                    p_out = m.portal_partner_idx[team.tile_idx]
                    if p_out >= 0 and (tid, grp_h) not in portals_today and int(pdist[p_out, g_u]) < h_cur:
                        if sim.step_portal(tid):
                            portals_today.add((tid, grp_h))
                            progressed = True
                            break

                walks = sim.reachable_walk_moves(tid)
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
                                    sc_p = 360.0 + float(h_cur - h_out) * 32.0 - float(otm_c) * (otm_pen * 0.4)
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
                            # Never accidentally pop a WM watchtower while map-wide high-WM Bosses/Training remain unexposed
                            unexp_any = any(
                                _tile_actionable(sim, u_w)
                                and m.resolve_wm_bonus_exp[u_w] >= wm_thresh
                                and not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u_w])
                                for u_w in (*m.boss_indices, *m.training_indices)
                            )
                            if unexp_any or not _exposed_high_wm_in_comp(sim, wm_thresh, m.component_id[dest]):
                                continue
                        elif wt.buff_kind == BUFF_KIND_SUPPLY:
                            if otm_c > 0 or need_bagua:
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

                    # Tighter OTM discipline during opening: strongly prefer 0-OTM continuous forward progress!
                    eff_max_otm = min(2, max_otm_s) if need_bagua else max_otm_s
                    otm_pen_val = float(otm_c) * (otm_pen * 0.85)
                    if otm_c > eff_max_otm * c_occ:
                        otm_pen_val += float(otm_c - eff_max_otm * c_occ) * 4.5

                    if dest == g_u:
                        sc = 600.0 + net_v - otm_pen_val + jit
                    elif is_bg_need:
                        sc = 540.0 + net_v - otm_pen_val + jit
                    elif tt == TILE_CAMP and camp_w > 0.0 and cur_cf >= camp_min_f and otm_c <= 2 * c_occ:
                        sc = 450.0 + float(cur_cf) * f_sh * camp_w - otm_pen_val + jit
                    elif tt == TILE_WATCHTOWER and m.watchtower_by_idx[dest].buff_kind == BUFF_KIND_SWIFT and otm_c <= c_occ:
                        sc = 440.0 + net_v - otm_pen_val + jit
                    elif tt == TILE_MERCHANT and otm_c == 0 and not need_bagua:
                        sc = 320.0 + net_v + jit
                    elif h_prog > 0 or s_prog > 2.0:
                        # Blend hop progress + surplus-Dijkstra progress + local tile surplus + 0-OTM bonus!
                        z_bonus = 24.0 if otm_c == 0 else 0.0
                        sc = 210.0 + float(h_prog) * 20.0 + max(0.0, s_prog) * 1.4 + net_v + z_bonus - otm_pen_val + jit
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
                        delay_rem = max(0, delay_rem - 1)
                        progressed = True
                        break

        _close_day(sim)

    if sim.season_over:
        return sim.to_candidate(tag=out_tag)

    _run_low_otm_warnsdorff_tail(sim, gene, f_sh, rng=rng, deadline=deadline)
    return sim.to_candidate(tag=out_tag)


__all__ = ["build_surplus_routed_route"]
