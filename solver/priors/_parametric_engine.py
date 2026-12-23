"""Fully parameterized multi-component milestone & spine-last DFS route builder (Layer 3 engine).

Zero hardcoded season thresholds: every behavioral choice (Bagua urgency, War Merit
reservation threshold, Camp minimum food threshold, OTM step tolerances, team spread
mode, food shadow offset, milestone horizon fraction) is driven explicitly by `PriorGene`.
Depends ONLY on Layer 1 (`solver.model`, `solver.fast_sim`) and `solver.priors.registry`.
"""
from __future__ import annotations

from collections import deque
import hashlib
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
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    TILE_WATCHTOWER,
)
from solver.priors.registry import PriorGene


def make_prior_rng(seed: int, shard_index: int, shard_count: int, variant_idx: int) -> random.Random:
    digest = hashlib.sha256(
        f"{seed}:{shard_index}:{shard_count}:{variant_idx}".encode("utf-8")
    ).digest()
    return random.Random(digest)


def unlocked_team_count_at_level(model: SeasonModel, level: int) -> int:
    return 1 + sum(1 for tid_u, ulv in model.team_unlock_levels if tid_u > 0 and level >= ulv)


def compute_fractional_food_shadow(
    model: SeasonModel,
    *,
    use_bagua: bool | None = None,
    budget_food: float | None = None,
    done_mask: int = 0,
) -> float:
    """Compute exact fractional food-knapsack clearing EXP/food ratio across remaining map tiles."""
    if use_bagua is None:
        use_bagua = model.bagua_required_count > 0 and len(model.bagua_indices) >= model.bagua_required_count
    mv_f = model.bagua_move_unoccupied_food if use_bagua else model.move_unoccupied_food
    ch_arr = model.post_bagua_challenge_food if use_bagua else model.base_challenge_food
    if budget_food is None:
        top_lv = max(1, len(model.daily_food_by_level) - 1)
        budget_food = float(
            model.starting_food
            + max(0, model.season_days - 1) * model.daily_food_for_level(top_lv)
            + len(model.camp_indices) * (model.camp_food_by_day[1] if model.season_days >= 1 else 0) * 0.75
        )

    items: list[tuple[float, float]] = []
    for i in range(model.num_tiles):
        if i == model.start_idx or ((done_mask >> i) & 1):
            continue
        tt = model.tile_type[i]
        if tt in (TILE_PORTAL, TILE_TRAINING, TILE_CAMP):
            continue
        exp_i = model.resolve_base_exp[i]
        cost_i = mv_f + (0 if tt == TILE_MERCHANT else ch_arr[i])
        if exp_i > 0 and cost_i > 0:
            items.append((float(exp_i) / float(cost_i), float(cost_i)))

    if not items:
        return 1.0 / float(PERCENT_BASE)
    items.sort(key=lambda pair: pair[0], reverse=True)
    rem = float(budget_food)
    for r_i, c_i in items:
        if rem <= c_i:
            return max(0.05, min(0.85, r_i))
        rem -= c_i
    return 1.0 / float(PERCENT_BASE)


def konoha_marginal_value(sim: FastSim) -> float:
    """Value Konoha badges strictly by marginal CP deficit against untraded merchants."""
    m = sim.model
    if sim.has_konoha or m.konoha_required_count <= 0 or m.merchant_price <= 0 or not m.merchant_mask:
        return 0.0
    rem_merch = (m.merchant_mask & ~(sim.occupied_mask | sim.traded_mask)).bit_count()
    if rem_merch <= 0:
        return 0.0
    need_cp = float(rem_merch * m.merchant_price)
    if float(sim.conquest_points) >= need_cp:
        return 0.0
    rem_patrols = max(0, (m.season_days - sim.day) + sim.daily_patrol_flags + sim.patrol_flags)
    top_lv = max(sim.level, min(len(m.daily_food_by_level) - 1, sim.level + max(0, m.season_days - sim.day) * 2))
    est_base_per_patrol = float(m.patrol_count_for_level(top_lv) * m.max_patrol_points) * 0.85
    proj_no_kn = float(sim.conquest_points) + float(rem_patrols) * est_base_per_patrol
    if proj_no_kn >= need_cp:
        return 0.0
    deficit_cp = need_cp - proj_no_kn
    kn_gain_cp = float(rem_patrols) * est_base_per_patrol * float(m.konoha_patrol_bonus_percent) / float(PERCENT_BASE)
    unlocked_merch = min(deficit_cp, max(0.0, kn_gain_cp)) / float(m.merchant_price)
    return unlocked_merch * m.merchant_avg_exp


def bagua_net_food_savings(sim: FastSim, avg_pos_ch: int) -> float:
    """Estimate full-season remaining Bagua move + challenge food savings net of acquisition."""
    m = sim.model
    if sim.has_bagua or m.bagua_required_count <= 0:
        return 0.0
    miss_bits = [b_bit for b_bit in m.bagua_badge_bits_by_id.values() if not (sim.bagua_mask & b_bit)]
    if not miss_bits:
        return 0.0
    unlocked = [t for t in sim.teams if t.unlocked] or [sim.teams[0]]
    acq_hops = 0
    for b_bit in miss_bits:
        cands = [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit]
        if not cands:
            return 0.0
        d_min = min(int(m.portal_dist[t.tile_idx, u]) for t in unlocked for u in cands)
        if d_min >= m.unreachable_hops:
            return 0.0
        acq_hops += max(1, d_min // max(1, len(miss_bits)))
    pre_tile_f = float(m.move_unoccupied_food + max(80, avg_pos_ch))
    acq_food = float(max(len(miss_bits), acq_hops)) * pre_tile_f

    rem_days = max(0, m.season_days - sim.day)
    top_lv = max(1, len(m.daily_food_by_level) - 1)
    proj_lv = min(top_lv, max(sim.level, m.level_for_exp(sim.exp + rem_days * 350)))
    rem_food = float(sim.food + rem_days * m.daily_food_for_level(proj_lv))
    post_food = max(0.0, rem_food - acq_food)
    post_tile_f = float(
        m.bagua_move_unoccupied_food + max(60, int(round(float(avg_pos_ch) * (1.0 + m.bagua_challenge_mod))))
    )
    rem_ap = float(
        sum(t.ap for t in unlocked)
        + rem_days * max(len(unlocked), unlocked_team_count_at_level(m, proj_lv)) * m.daily_action_recovery
    )
    post_caps = min(rem_ap, post_food / max(1.0, post_tile_f))
    per_cap_save = float(max(0, m.move_unoccupied_food - m.bagua_move_unoccupied_food)) + float(
        max(0, int(round(float(avg_pos_ch) * (-m.bagua_challenge_mod))))
    )
    return max(0.0, post_caps * per_cap_save)


def _tile_actionable(sim: FastSim, idx: int) -> bool:
    tt, bit = sim.model.tile_type[idx], 1 << idx
    if tt == TILE_BARRIER:
        return False
    if tt == TILE_PORTAL:
        return True
    if tt == TILE_TRAINING:
        return not bool(sim.trained_mask & bit)
    if tt == TILE_MERCHANT:
        return not bool((sim.occupied_mask | sim.traded_mask) & bit)
    return not bool(sim.occupied_mask & bit)


def _team_can_admit(m: SeasonModel, team: FastTeam, idx: int) -> bool:
    ap_c = m.ap_cost[idx]
    if ap_c == 0:
        return True
    if m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT):
        return (team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0
    return team.ap >= ap_c


def _close_day(sim: FastSim) -> None:
    m = sim.model
    if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        rem_b = m.purchase_exp - sim.purchased_exp
        for t in sorted(
            (tm for tm in sim.teams if tm.unlocked),
            key=lambda x: (-int(m.hex_dist[m.start_idx, x.tile_idx]), x.team_id),
        ):
            if sim.buy_level(t.team_id, rem_b):
                break
    if sim.weekly_pool:
        nall = m.level_for_exp(sim.exp + sum(sim.weekly_pool))
        crosses_ul = any(tid_u > 0 and sim.level < ulv <= nall for tid_u, ulv in m.team_unlock_levels)
        if (
            (sim.day >= m.season_days)
            or ((sim.day + 1) in m.weekly_refresh_days)
            or crosses_ul
            or (m.daily_food_for_level(nall) > m.daily_food_for_level(sim.level))
            or (m.patrol_count_for_level(nall) > m.patrol_count_for_level(sim.level))
        ):
            best_t = max(
                (t for t in sim.teams if t.unlocked),
                key=lambda t: (int(m.hex_dist[m.start_idx, t.tile_idx]), -t.team_id),
                default=sim.teams[0],
            )
            sim.select_team(best_t.team_id)
            for amt in sorted(sim.weekly_pool):
                sim.claim_weekly(amt)
    if sim.daily_patrol_flags > 0:
        sim.patrol()
    sim.end_day()


def compile_warnsdorff_spine_last_dfs(
    m: SeasonModel,
    pocket_nodes: set[int],
    root_u: int,
    rng: random.Random | None = None,
) -> list[int]:
    """Low-branching Warnsdorff spanning tree + Spine-Last DFS placing merchants at tips."""
    if not pocket_nodes or root_u not in pocket_nodes:
        return []
    if len(pocket_nodes) == 1:
        return [root_u]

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
        non_merch = [nb for nb in unvis if m.tile_type[nb] != TILE_MERCHANT]
        pool = non_merch if non_merch else unvis
        nxt = min(
            pool,
            key=lambda v: (
                rem_deg[v],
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
        tip_bonus = 3 if m.tile_type[u] == TILE_MERCHANT else 0
        if not chs:
            height[u] = 1 + tip_bonus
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
            ordered_chs = sorted(chs, key=lambda c: (height[c], sub_size[c], c))
            for ch in reversed(ordered_chs):
                st_emit.append(ch)
    return out_seq


def _harvest_endgame(sim: FastSim, deadline: float | None = None) -> None:
    """Spend residual food at season end on highest EXP/food frontier moves."""
    m = sim.model
    while not sim.season_over:
        if deadline is not None and time.perf_counter() >= deadline:
            break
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
        best_mv: tuple[float, int, int, bool] | None = None
        if sim.food >= unocc_f or sim.scrolls > 0:
            for t in sim.teams:
                if not t.unlocked:
                    continue
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    best_mv = (1e9, tid, -1, False)
                    break
                if (t.ap + t.buff_remaining(BUFF_KIND_SWIFT)) <= 0 and not any(
                    m.ap_cost[u] == 0 and _tile_actionable(sim, u) for u in (*m.training_indices, *m.camp_indices)
                ):
                    continue
                if sim.scrolls > 0:
                    walks, fly_l = sim.reachable_moves_combined(tid)
                    flies = set(fly_l)
                else:
                    walks = sim.reachable_walk_moves(tid)
                    flies = set()
                has_wm = t.has_buff(BUFF_KIND_WAR_MERIT)
                has_sup = t.has_buff(BUFF_KIND_SUPPLY)
                for dest in set(walks) | flies:
                    tt = m.tile_type[dest]
                    if tt in (TILE_PORTAL, TILE_BARRIER) or not _tile_actionable(sim, dest) or not _team_can_admit(m, t, dest):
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
                    ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=has_sup)
                    use_fly = False
                    if dest in walks:
                        mc = walks[dest][0]
                        if dest in flies and mc >= unocc_f + 4 * c_occ:
                            use_fly, mc = True, 0
                    else:
                        use_fly, mc = True, 0
                    tot_c = mc + ch
                    if sim.food < tot_c:
                        continue
                    eg = m.resolve_exp(dest, has_war_merit=has_wm)
                    cf_g = m.camp_food_by_day[min(m.season_days, sim.day)] if tt == TILE_CAMP else 0
                    rat = float(eg) / float(max(1, tot_c - cf_g))
                    if best_mv is None or rat > best_mv[0]:
                        best_mv = (rat, tid, dest, use_fly)
        if best_mv is not None:
            if best_mv[2] == -1:
                continue
            _, b_tid, b_dst, b_fly = best_mv
            if (sim.step_scroll(b_tid, b_dst) if b_fly else sim.step_walk(b_tid, b_dst)) and sim.resolve_current_tile(b_tid):
                continue
        _close_day(sim)


def build_route_from_gene(
    sim_prefix: FastSim,
    gene: PriorGene,
    *,
    f_shadow: float | None = None,
    milestone_cap_day_override: int | None = None,
    rng: random.Random | None = None,
    tag: str | None = None,
    deadline: float | None = None,
) -> RouteCandidate:
    """Construct a complete, 100% legal route parameterized solely by `PriorGene`."""
    m = sim_prefix.model
    sim = sim_prefix.clone()
    out_tag = tag or f"prior:{gene.name}"

    base_sh = float(f_shadow) if f_shadow is not None else compute_fractional_food_shadow(m, use_bagua=gene.bagua_first)
    f_sh = max(0.05, min(0.85, base_sh + (0.0 if f_shadow is not None else gene.food_shadow_offset)))

    delay_rem = max(0, int(gene.buy_delay_steps))
    if sim.day == 1 and sim.purchased_exp < m.purchase_exp and delay_rem <= 0:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)

    wm_wt = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]
    if milestone_cap_day_override is not None:
        cap_ms_day = min(max(1, m.season_days - 2), max(0, int(milestone_cap_day_override)))
    elif gene.milestone_horizon_frac <= 0.0:
        cap_ms_day = 0
    else:
        cap_ms_day = min(max(1, m.season_days - 4), max(sim.day, int(round(m.season_days * gene.milestone_horizon_frac))))

    wm_thresh = max(0, int(gene.preserve_high_wm_threshold))
    camp_min_f = max(0, int(gene.camp_min_food_threshold))
    camp_w = max(0.0, float(gene.camp_priority_weight))
    bg_agg = max(0.0, float(gene.bagua_aggression))
    otm_pen = max(0.2, float(gene.otm_cleanliness))
    max_otm_s = max(1, int(gene.max_otm_steps))
    portal_otm_s = max(1, int(gene.portal_otm_max_steps))
    spread_mode = gene.team_spread_mode
    prog_w = float(gene.prog_weight)

    # Stage A: Parametric portal_dist-guided multi-team milestone phase
    pdist = m.portal_dist
    unreach = m.unreachable_hops
    while not sim.season_over and cap_ms_day >= sim.day:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        need_bagua = gene.bagua_first and bg_agg > 0.0 and m.bagua_required_count > 0 and not sim.has_bagua
        cur_cf_d = m.camp_food_by_day[min(m.season_days, sim.day)]
        need_camps = camp_w > 0.0 and cur_cf_d >= camp_min_f and any(_tile_actionable(sim, c_i) for c_i in m.camp_indices)
        need_wm_wt = (
            wm_thresh > 0
            and (
                any(_tile_actionable(sim, w_i) for w_i in wm_wt)
                or any(t.unlocked and (t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY)) for t in sim.teams)
            )
        )
        need_unlocks = sum(1 for t in sim.teams if t.unlocked) < m.max_teams
        if not (need_bagua or need_camps or need_wm_wt or need_unlocks):
            break

        progressed = True
        guard = 0
        portal_hops_today: set[tuple[int, int]] = set()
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
            occ = sim.occupied_mask
            need_bagua = gene.bagua_first and bg_agg > 0.0 and m.bagua_required_count > 0 and not sim.has_bagua
            high_wm_open = (
                [u for u in (*m.boss_indices, *m.training_indices) if _tile_actionable(sim, u) and m.resolve_wm_bonus_exp[u] >= wm_thresh]
                if wm_thresh > 0
                else []
            )
            unexp_wm = [u for u in high_wm_open if not any((occ >> nb) & 1 for nb in m.adj_indices[u])]

            missing_bg: list[int] = []
            if need_bagua:
                for b_bit in m.bagua_badge_bits_by_id.values():
                    if not (sim.bagua_mask & b_bit):
                        cands_b = [u for u in m.bagua_indices if m.bagua_bit[u] == b_bit and _tile_actionable(sim, u)]
                        if cands_b:
                            missing_bg.extend(cands_b)
            camp_goals = [c_i for c_i in m.camp_indices if _tile_actionable(sim, c_i)] if (camp_w > 0.0 and cur_cf_d >= camp_min_f) else []
            wm_goals = [w_i for w_i in wm_wt if _tile_actionable(sim, w_i)] if wm_thresh > 0 else []
            portal_goals: list[int] = []
            if spread_mode == "portal_first" and m.portal_pairs:
                for grp_i, (pa, pb) in enumerate(m.portal_pairs):
                    if not ((sim.activated_portal_mask >> grp_i) & 1):
                        portal_goals.extend((pa, pb))

            claimed_bits: set[int] = set()
            claimed_goals: set[int] = set()
            chosen_goal_positions: list[int] = []
            team_goal: dict[int, int] = {}

            for tm_g in sorted((t for t in sim.teams if t.unlocked), key=lambda t: t.team_id):
                pos_t = tm_g.tile_idx
                if tm_g.has_buff(BUFF_KIND_WAR_MERIT) and high_wm_open:
                    g_wm = min(high_wm_open, key=lambda u: int(pdist[pos_t, u]))
                    team_goal[tm_g.team_id] = g_wm
                    chosen_goal_positions.append(g_wm)
                    continue
                if camp_w >= 1.8 and camp_goals and (not need_bagua or tm_g.team_id % 2 == 1 or len(camp_goals) > 0):
                    rem_c = [u for u in camp_goals if u not in claimed_goals] or camp_goals
                    g_pick = min(rem_c, key=lambda u: int(pdist[pos_t, u]))
                    team_goal[tm_g.team_id] = g_pick
                    claimed_goals.add(g_pick)
                    chosen_goal_positions.append(g_pick)
                    continue
                if missing_bg:
                    rem_bg = [u for u in missing_bg if m.bagua_bit[u] not in claimed_bits] or missing_bg
                    if spread_mode == "sector_fanout" and chosen_goal_positions:
                        g_pick = min(
                            rem_bg,
                            key=lambda u: int(pdist[pos_t, u])
                            - 0.45 * min(int(pdist[gp, u]) for gp in chosen_goal_positions),
                        )
                    else:
                        g_pick = min(rem_bg, key=lambda u: int(pdist[pos_t, u]))
                    team_goal[tm_g.team_id] = g_pick
                    claimed_bits.add(m.bagua_bit[g_pick])
                    chosen_goal_positions.append(g_pick)
                    continue
                pool_g = [
                    u
                    for u in (*camp_goals, *portal_goals, *wm_goals, *unexp_wm)
                    if u not in claimed_goals
                ] or [*camp_goals, *portal_goals, *wm_goals, *unexp_wm]
                if not pool_g:
                    # Control-group fallback: aim toward nearest uncaptured high-EXP tile
                    pool_g = [
                        u
                        for u in (*m.boss_indices, *m.training_indices, *m.merchant_indices, *m.camp_indices)
                        if _tile_actionable(sim, u) and u not in claimed_goals
                    ]
                if pool_g:
                    if spread_mode == "sector_fanout" and chosen_goal_positions:
                        g_pick = min(
                            pool_g,
                            key=lambda u: int(pdist[pos_t, u])
                            - 0.55 * min(int(pdist[gp, u]) for gp in chosen_goal_positions),
                        )
                    else:
                        g_pick = min(pool_g, key=lambda u: int(pdist[pos_t, u]))
                    team_goal[tm_g.team_id] = g_pick
                    claimed_goals.add(g_pick)
                    chosen_goal_positions.append(g_pick)

            for team in sorted(
                (t for t in sim.teams if t.unlocked),
                key=lambda t: (-(1 if t.has_buff(BUFF_KIND_WAR_MERIT) else 0), -t.ap, t.team_id),
            ):
                tid = team.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    delay_rem = max(0, delay_rem - 1)
                    progressed = True
                    break
                has_ap = (
                    (team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0
                    if (m.swift_allows_zero_raw_ap and team.has_buff(BUFF_KIND_SWIFT))
                    else (team.ap > 0)
                )
                if not has_ap and not any(m.ap_cost[c_i] == 0 and _tile_actionable(sim, c_i) for c_i in m.camp_indices):
                    if not (m.portal_action_cost == 0 and m.portal_pairs):
                        continue
                if sim.food < unocc_f and sim.scrolls == 0:
                    continue

                has_wm = team.has_buff(BUFF_KIND_WAR_MERIT)
                has_sup = team.has_buff(BUFF_KIND_SUPPLY)
                cur_pos = team.tile_idx
                g_u = team_goal.get(tid, -1)
                d_cur = int(pdist[cur_pos, g_u]) if g_u >= 0 else unreach

                if (
                    g_u >= 0
                    and m.tile_type[cur_pos] == TILE_PORTAL
                    and team.ap >= m.portal_action_cost
                    and not has_wm
                    and not has_sup
                ):
                    grp_h = m.portal_group_idx[cur_pos]
                    p_out = m.portal_partner_idx[cur_pos]
                    if p_out >= 0 and (tid, grp_h) not in portal_hops_today and int(pdist[p_out, g_u]) < d_cur:
                        if sim.step_portal(tid):
                            portal_hops_today.add((tid, grp_h))
                            progressed = True
                            break

                if sim.scrolls > 0 and has_wm:
                    walks, fly_l = sim.reachable_moves_combined(tid)
                    flies = set(fly_l)
                else:
                    walks = sim.reachable_walk_moves(tid)
                    flies = set()

                best_m: tuple[float, int, str] | None = None
                for dest in set(walks) | flies:
                    tt = m.tile_type[dest]
                    if tt == TILE_BARRIER:
                        continue
                    if tt == TILE_PORTAL:
                        if g_u >= 0 and team.ap >= m.portal_action_cost and not has_wm and not has_sup and dest in walks:
                            grp_p = m.portal_group_idx[dest]
                            p_out = m.portal_partner_idx[dest]
                            if p_out >= 0 and (tid, grp_p) not in portal_hops_today:
                                d_out = int(pdist[p_out, g_u])
                                if d_out < d_cur or (spread_mode == "portal_first" and not ((sim.activated_portal_mask >> grp_p) & 1)):
                                    w_cost_p = walks[dest][0]
                                    otm_p = max(0, w_cost_p - unocc_f)
                                    if otm_p <= portal_otm_s * c_occ:
                                        p_bonus = 90.0 if spread_mode == "portal_first" else 0.0
                                        sc_p = 340.0 + p_bonus + float(max(0, d_cur - d_out)) * 35.0 - float(otm_p) * (otm_pen * 0.35)
                                        if best_m is None or sc_p > best_m[0]:
                                            best_m = (sc_p, dest, "portal_walk")
                        continue
                    if not _tile_actionable(sim, dest) or not _team_can_admit(m, team, dest):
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
                    is_bg_need = need_bagua and bool(m.bagua_bit[dest]) and not (sim.bagua_mask & m.bagua_bit[dest])
                    if wm_thresh > 0 and not has_wm and m.resolve_wm_bonus_exp[dest] >= wm_thresh and not is_bg_need:
                        continue
                    if tt == TILE_WATCHTOWER and wm_thresh > 0:
                        wt = m.watchtower_by_idx[dest]
                        comp_d = m.component_id[dest]
                        if wt.buff_kind == BUFF_KIND_WAR_MERIT:
                            if has_wm or has_sup or any(m.component_id[u_w] == comp_d for u_w in unexp_wm):
                                continue
                        elif wt.buff_kind == BUFF_KIND_SUPPLY and (has_wm or has_sup):
                            continue

                    ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=has_sup)
                    if has_wm and wm_thresh > 0 and dest in flies and m.resolve_wm_bonus_exp[dest] >= wm_thresh and sim.food >= ch:
                        w_eq = walks[dest][0] if dest in walks else 999999
                        if w_eq >= unocc_f + max(2, max_otm_s - 2) * c_occ:
                            sc_f = 600.0 + float(m.resolve_wm_bonus_exp[dest]) * 2.0 + (80.0 if m.grants_scroll[dest] else 0.0)
                            if best_m is None or sc_f > best_m[0]:
                                best_m = (sc_f, dest, "fly")
                            continue
                    if dest not in walks or sim.food < walks[dest][0] + ch:
                        continue
                    w_cost, w_fam = walks[dest]
                    otm_c = 0 if w_fam == "CONTINUOUS_EXPANSION" else max(0, w_cost - unocc_f)
                    jit = rng.uniform(-0.25, 0.25) if rng is not None else 0.0
                    d_dest = int(pdist[dest, g_u]) if g_u >= 0 else unreach
                    prog = (d_cur - d_dest) if (g_u >= 0 and d_dest < unreach and d_cur < unreach) else 0

                    if has_wm and wm_thresh > 0:
                        wm_b = m.resolve_wm_bonus_exp[dest]
                        if wm_b < max(1, wm_thresh // 5):
                            continue
                        sc = 400.0 + float(wm_b) * 2.0 - float(otm_c) * (otm_pen * 0.25) + (60.0 if m.grants_scroll[dest] else 0.0) + jit
                    elif is_bg_need:
                        if otm_c > max(max_otm_s, int(round(max_otm_s * 1.8))) * c_occ:
                            continue
                        sc = 340.0 + 180.0 * bg_agg - float(otm_c) * (otm_pen * 0.3) + jit
                    elif tt == TILE_CAMP and not has_wm and camp_w > 0.0 and cur_cf_d >= camp_min_f and otm_c <= max_otm_s * c_occ:
                        sc = 260.0 + (170.0 + float(cur_cf_d) * 0.4) * camp_w - float(otm_c) * (otm_pen * 0.3) + jit
                    elif (
                        tt == TILE_WATCHTOWER
                        and wm_thresh > 0
                        and m.watchtower_by_idx[dest].buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SWIFT)
                        and otm_c <= max_otm_s * c_occ
                    ):
                        sc = 410.0 - float(otm_c) * (otm_pen * 0.3) + jit
                    elif prog > 0 and otm_c <= max_otm_s * c_occ:
                        sc = 220.0 + float(prog) * prog_w + float(m.resolve_base_exp[dest]) - float(w_cost + ch) * f_sh - float(otm_c) * otm_pen + jit
                    elif w_fam == "CONTINUOUS_EXPANSION" and (
                        (team.ap + m.daily_action_recovery) > m.max_action_storage
                        or need_unlocks
                        or (g_u >= 0 and d_dest <= d_cur)
                        or g_u < 0
                    ):
                        sc = 40.0 + float(m.resolve_base_exp[dest]) - float(w_cost + ch) * f_sh + jit
                    else:
                        continue
                    if best_m is None or sc > best_m[0]:
                        best_m = (sc, dest, "walk")

                if best_m is not None:
                    _, cd_i, mk = best_m
                    ok_a = False
                    if mk == "portal_walk":
                        grp_u = m.portal_group_idx[cd_i]
                        ok_a = sim.step_walk(tid, cd_i) and sim.step_portal(tid)
                        if ok_a:
                            portal_hops_today.add((tid, grp_u))
                    elif mk == "fly":
                        ok_a = sim.step_scroll(tid, cd_i) and sim.resolve_current_tile(tid)
                    else:
                        ok_a = sim.step_walk(tid, cd_i) and sim.resolve_current_tile(tid)
                    if ok_a:
                        delay_rem = max(0, delay_rem - 1)
                        progressed = True
                        break

        _close_day(sim)

    if sim.season_over:
        return sim.to_candidate(tag=out_tag)

    # Stage B: Portal-Aware K-Crew Connected Subgraph + Warnsdorff Spine-Last DFS Tail Compiler
    unlocked = [t for t in sim.teams if t.unlocked]
    if not unlocked:
        sim.close_season()
        return sim.to_candidate(tag=out_tag)

    occ = sim.occupied_mask
    done = occ | sim.traded_mask | sim.trained_mask
    mv_f = m.bagua_move_unoccupied_food if sim.has_bagua else m.move_unoccupied_food
    rem_days = max(0, m.season_days - sim.day)
    proj_lv = min(len(m.daily_food_by_level) - 1, max(sim.level, m.level_for_exp(sim.exp + rem_days * 450)))
    rem_camp_f = sum(m.camp_food_by_day[min(m.season_days, sim.day)] for c_i in m.camp_indices if not ((occ >> c_i) & 1))
    rem_food_budget = float(sim.food + rem_days * m.daily_food_for_level(proj_lv) + rem_camp_f) * max(1.02, float(gene.tail_food_slack))
    ap_cap_by_tid = {t.team_id: t.ap + rem_days * m.daily_action_recovery + 8 for t in unlocked}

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
            if m.tile_type[v] == TILE_BARRIER:
                continue
            if dist_occ[v] < 0:
                dist_occ[v] = dist_occ[u] + 1
                if dist_occ[u] >= 1:
                    children_bfs[u].append(v)
                q_o.append(v)

    tile_cost = [1.0] * m.num_tiles
    intr_val = [-1e9] * m.num_tiles
    for u in range(m.num_tiles):
        if dist_occ[u] <= 0 or ((done >> u) & 1) or m.tile_type[u] == TILE_BARRIER:
            continue
        tt = m.tile_type[u]
        if tt == TILE_PORTAL:
            tile_cost[u] = float(max(1, mv_f))
            intr_val[u] = 0.0
            continue
        ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else (m.post_bagua_challenge_food[u] if sim.has_bagua else m.base_challenge_food[u])
        c_u = float(mv_f + ch)
        tile_cost[u] = max(1.0, c_u)
        v_u = float(m.resolve_base_exp[u])
        if tt == TILE_CAMP:
            v_u += float(m.camp_food_by_day[min(m.season_days, sim.day)]) * f_sh * max(0.5, camp_w)
        elif tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[u]
            if wt.buff_kind == BUFF_KIND_SUPPLY:
                v_u += float(wt.charges) * 32.0 * f_sh
            elif wt.buff_kind == BUFF_KIND_SWIFT:
                v_u += float(wt.charges) * 8.0
            elif wt.buff_kind == BUFF_KIND_WAR_MERIT:
                v_u += float(wt.charges) * 40.0
        if rng is not None:
            v_u += rng.uniform(-0.35, 0.35)
        intr_val[u] = v_u - c_u * f_sh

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

    for t in unlocked:
        cid = m.component_id[t.tile_idx]
        if len(sel_by_comp.get(cid, ())) < 12 and t.ap >= m.portal_action_cost and not t.has_buff(BUFF_KIND_WAR_MERIT):
            walks_r = sim.reachable_walk_moves(t.team_id)
            best_hop: tuple[int, int, str] | None = None
            for p_ent, (wc, wfam) in walks_r.items():
                if m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                    cnt_out = len(sel_by_comp.get(m.component_id[p_out], ()))
                    if cnt_out >= 15 and (best_hop is None or cnt_out > best_hop[0]):
                        best_hop = (cnt_out, p_ent, wfam)
            if best_hop is not None:
                sim.step_walk(t.team_id, best_hop[1], family=best_hop[2])
                sim.step_portal(t.team_id)

    crew_sets: dict[int, set[int]] = {t.team_id: set() for t in unlocked}
    crew_pq: list[tuple[float, int, int]] = []
    assigned: set[int] = set()
    otm_seed_w = 0.85 if spread_mode == "nearest_greedy" else 0.35
    load_scale = 32.0 if spread_mode == "sector_fanout" else (6.0 if spread_mode == "nearest_greedy" else 18.0)
    for t in unlocked:
        tid = t.team_id
        bfs_t = sim.owned_bfs(t.tile_idx)
        bfs_t.setdefault(t.tile_idx, 0)
        for u_o, d_otm in bfs_t.items():
            for nb in m.adj_indices[u_o]:
                if nb in sel_resolvable:
                    heapq.heappush(crew_pq, (float(d_otm) * otm_seed_w, tid, nb))
    while crew_pq and len(assigned) < len(sel_resolvable):
        prio, tid, u = heapq.heappop(crew_pq)
        if u in assigned or len(crew_sets[tid]) >= ap_cap_by_tid[tid]:
            continue
        assigned.add(u)
        crew_sets[tid].add(u)
        load_pen = float(len(crew_sets[tid])) / float(max(1, ap_cap_by_tid[tid])) * load_scale
        for nb in m.adj_indices[u]:
            if nb in sel_resolvable and nb not in assigned:
                heapq.heappush(crew_pq, (prio + 1.0 + load_pen * 0.15, tid, nb))

    if len(assigned) < len(sel_resolvable):
        for u in sel_resolvable - assigned:
            cands_t = [
                t.team_id
                for t in unlocked
                if m.component_id[t.tile_idx] == m.component_id[u] and len(crew_sets[t.team_id]) < ap_cap_by_tid[t.team_id]
            ]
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
    tail_abort_s = max(4, int(gene.tail_otm_abort_steps))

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
            for t in sim.teams:
                if not t.unlocked:
                    continue
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    continue
                q_t = plan_queues.setdefault(tid, deque())
                while q_t and not _tile_actionable(sim, q_t[0]):
                    q_t.popleft()
                if not q_t:
                    cur_c = m.component_id[t.tile_idx]
                    local_rem = {u for u in unclaimed_selected if m.component_id[u] == cur_c and _tile_actionable(sim, u)}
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
                            and wc_u <= unocc_f + max(3, max_otm_s - 1) * c_occ
                            for u, (wc_u, _) in walks_p.items()
                        )
                        best_p: tuple[int, int, str] | None = None
                        if not has_local_fr:
                            for p_ent, (wc, wfam) in walks_p.items():
                                if wc <= unocc_f + portal_otm_s * c_occ and m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                                    grp_e = m.portal_group_idx[p_ent]
                                    if (tid, grp_e) in tail_portals_today:
                                        continue
                                    c_out = m.component_id[p_out]
                                    if c_out != cur_c:
                                        cnt_u = sum(1 for u in unclaimed_selected if m.component_id[u] == c_out and _tile_actionable(sim, u))
                                        if cnt_u == 0 and sim.food >= unocc_f + m.avg_positive_challenge_food:
                                            cnt_u = sum(
                                                1
                                                for u in range(m.num_tiles)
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
                    if sim.food >= unocc_f + 60 and (t.ap + t.buff_remaining(BUFF_KIND_SWIFT)) > 0:
                        walks_g = sim.reachable_walk_moves(tid)
                        best_g: tuple[float, int, str] | None = None
                        has_wm_g, has_sup_g = t.has_buff(BUFF_KIND_WAR_MERIT), t.has_buff(BUFF_KIND_SUPPLY)
                        max_fb_otm = (
                            max(tail_abort_s, 20)
                            if (sim.day >= m.season_days - 8 or sim.food >= 1000)
                            else max_otm_s
                        ) * c_occ
                        for dg, (wg, fg) in walks_g.items():
                            ttg = m.tile_type[dg]
                            if ttg in (TILE_PORTAL, TILE_BARRIER) or not _tile_actionable(sim, dg) or not _team_can_admit(m, t, dg):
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
    return sim.to_candidate(tag=out_tag)


__all__ = [
    "bagua_net_food_savings",
    "build_route_from_gene",
    "compile_warnsdorff_spine_last_dfs",
    "compute_fractional_food_shadow",
    "konoha_marginal_value",
    "make_prior_rng",
    "unlocked_team_count_at_level",
]
