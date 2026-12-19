"""Time-indexed global master relaxation and guided `FastSim` beam rollout decoder."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import heapq
import random
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from solver.bounds import DominanceTable, canonicalize_leaf_order
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, FastTeam
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    PERCENT_BASE,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    TILE_WATCHTOWER,
    RouteCandidate,
    SeasonModel,
)


@dataclass(frozen=True)
class _TimeBucket:
    index: int
    day_start: int
    day_end: int
    rollovers: int
    weekly_exp: int
    camp_food: int
    patrol_days: int
    est_level: int
    est_unlocked_teams: int
    est_daily_food: int
    marginal_food_per_exp: float
    marginal_ap_per_exp: float


@dataclass(frozen=True)
class _HarvestGroup:
    anchor_idx: int
    count: int
    ap_cost: int
    food_pre: int
    food_post: int
    cp_cost: int
    n_ch: int
    base_exp: int
    n_wm: int


@dataclass(frozen=True)
class _VoronoiGraph:
    anchors: tuple[int, ...]
    anchor_of_tile: dict[int, int]
    start_anchor: int
    owner_of_tile: tuple[int, ...]
    bridges: tuple[tuple[int, int, tuple[int, ...]], ...]
    harvest_groups: tuple[_HarvestGroup, ...]


@dataclass(frozen=True)
class _ProfileWeights:
    bagua_scale: float
    konoha_scale: float
    camp_scale: float
    tower_scale: float
    prog_scale: float
    portal_jitter: tuple[float, ...]
    anchor_jitter: tuple[float, ...]
    tile_jitter: tuple[float, ...]
    urgency_tilt: float
    late_decay: bool


@dataclass(frozen=True)
class _UnitSpec:
    fp: float
    fq: float
    is_camp: bool
    exp_v: float
    ap_v: float
    cp_v: float
    sup_g: float
    wm_g: float
    n_ch: float
    n_wm: float
    cap: float
    no_post: bool


@dataclass(frozen=True)
class _TargetVecs:
    t_arr: np.ndarray
    base_exp: np.ndarray
    target_day: np.ndarray
    ttype: np.ndarray
    is_bg: np.ndarray
    is_kn: np.ndarray
    is_sel: np.ndarray
    is_tr_buff: np.ndarray
    tw_val: np.ndarray
    tr_pos: tuple[tuple[int, int], ...]
    po_pos: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class _MasterPlan:
    buckets: tuple[_TimeBucket, ...]
    day_to_bucket: tuple[int, ...]
    weights: _ProfileWeights
    target_bagua_bucket: int | None
    bagua_ready_day: int
    active_portal_mask: int
    selected_mask: int
    tile_target_day: tuple[float, ...]
    tvecs: _TargetVecs
    inv_dist_plus_one: np.ndarray
    food_shadow: float
    wm_charge_val: float
    sup_charge_val: float
    min_pos_ch: int
    avg_pos_ch: int
    wm_occ_mask: int
    wm_train_mask: int
    pos_ch_mask: int
    zero_ap_mask: int
    sup_table: tuple[tuple[int, int, int], ...]
    wm_table: tuple[tuple[int, int, bool], ...]
    comp_masks: tuple[int, ...]
    comp_hops: tuple[int, ...]
    sb_mask: int
    pull_cache: dict


_DEFAULT_PLAN_CACHE: dict[tuple[int, int, int], _MasterPlan] = {}


def _make_rng(seed: int, shard_index: int, shard_count: int, profile_idx: int) -> random.Random:
    digest = hashlib.sha256(
        f"{seed}:{shard_index}:{shard_count}:{profile_idx}".encode("utf-8")
    ).digest()
    return random.Random(digest)


def _unlocked_team_count_at_level(model: SeasonModel, level: int) -> int:
    return 1 + sum(1 for tid_u, ulv in model.team_unlock_levels if tid_u > 0 and level >= ulv)


def _build_time_buckets(
    model: SeasonModel, max_buckets: int
) -> tuple[tuple[_TimeBucket, ...], tuple[int, ...]]:
    s_days = model.season_days
    num_b = max(1, min(s_days, int(max_buckets)))
    fresh_wk = sum(model.weekly_fresh_pool)
    day_to_b = [0] * (s_days + 1)
    raw: list[tuple[int, int, int, int, int]] = []
    for b in range(num_b):
        d0 = (b * s_days) // num_b + 1
        d1 = ((b + 1) * s_days) // num_b
        for dy in range(d0, d1 + 1):
            day_to_b[dy] = b
        wk = (fresh_wk if d0 == 1 else 0) + sum(
            fresh_wk for dy in range(max(2, d0), d1 + 1) if dy in model.weekly_refresh_days
        )
        rolls = sum(1 for dy in range(d0, d1 + 1) if dy < s_days)
        cf = max(model.camp_food_by_day[dy] for dy in range(d0, d1 + 1))
        raw.append((d0, d1, rolls, wk, cf))

    top_lv = max(1, len(model.daily_food_by_level) - 1)
    avg_tile_exp = max(
        35.0,
        float(sum(e for e in model.resolve_base_exp if e > 0))
        / float(max(1, sum(1 for e in model.resolve_base_exp if e > 0))),
    )
    avg_tile_food = max(
        100.0,
        float(model.bagua_move_unoccupied_food)
        + float(sum(c for c in model.post_bagua_challenge_food if c > 0))
        / float(max(1, sum(1 for c in model.post_bagua_challenge_food if c > 0))),
    )

    est_levels: list[int] = []
    est_teams: list[int] = []
    est_dfoods: list[int] = []
    cur_exp = float(model.starting_exp + model.purchase_exp)
    cur_food_buf = float(model.starting_food)
    for b, (d0, d1, rolls, wk, cf) in enumerate(raw):
        lv_start = min(top_lv, model.level_for_exp(int(cur_exp)))
        teams_now = _unlocked_team_count_at_level(model, lv_start)
        span_days = d1 - d0 + 1
        ap_span = float(span_days * teams_now * model.daily_action_recovery) + (
            float(sum(wt.charges for wt in model.watchtower_by_idx.values() if wt.buff_kind == BUFF_KIND_SWIFT))
            if b == 0
            else 0.0
        )
        df_now = model.daily_food_for_level(lv_start)
        food_in = (cur_food_buf if b == 0 else 0.0) + float(rolls * df_now) + (float(cf * 2) if b <= 2 and model.camp_indices else 0.0)
        caps = min(ap_span, food_in / avg_tile_food)
        mid_exp = cur_exp + float(wk) * 0.5 + caps * avg_tile_exp * 0.5
        lv_mid = min(top_lv, model.level_for_exp(int(mid_exp)))
        est_levels.append(lv_mid)
        est_teams.append(_unlocked_team_count_at_level(model, lv_mid))
        est_dfoods.append(model.daily_food_for_level(lv_mid))
        cur_exp += float(wk) + caps * avg_tile_exp

    f_slopes: list[float] = []
    for b, lv0 in enumerate(est_levels):
        if lv0 >= top_lv or model.daily_food_for_level(lv0) >= model.daily_food_for_level(top_lv):
            f_slopes.append(0.0)
        else:
            rem_exp = max(float(model.exp_per_level), float(model.exp_for_level(top_lv) - model.exp_for_level(lv0)))
            df_gap = max(0.0, float(model.daily_food_for_level(top_lv) - model.daily_food_for_level(lv0)))
            f_slopes.append(df_gap / rem_exp)

    out_buckets: list[_TimeBucket] = []
    for b, (d0, d1, rolls, wk, cf) in enumerate(raw):
        rem_rolls = sum(raw[bp][2] for bp in range(b, num_b))
        marg_f = f_slopes[b] * float(rem_rolls)
        lv_b = est_levels[b]
        marg_ap = 0.0
        for tid_u, ulv in model.team_unlock_levels:
            if tid_u > 0 and lv_b < ulv:
                exp_gap = max(float(model.exp_per_level), float(model.exp_for_level(ulv) - model.exp_for_level(lv_b)))
                marg_ap += float(model.daily_action_recovery * max(1, rem_rolls // 4)) / exp_gap
        out_buckets.append(
            _TimeBucket(
                index=b,
                day_start=d0,
                day_end=d1,
                rollovers=rolls,
                weekly_exp=wk,
                camp_food=cf,
                patrol_days=d1 - d0 + 1,
                est_level=lv_b,
                est_unlocked_teams=est_teams[b],
                est_daily_food=est_dfoods[b],
                marginal_food_per_exp=marg_f,
                marginal_ap_per_exp=marg_ap,
            )
        )
    return tuple(out_buckets), tuple(day_to_b)


def _run_voronoi_pass(
    model: SeasonModel, anchor_set: set[int]
) -> tuple[list[int], list[int], list[int], dict[tuple[int, int], tuple[int, int]]]:
    anchors, n, inf_w = sorted(anchor_set), model.num_tiles, float("inf")
    tile_w = [float(model.move_unoccupied_food + model.base_challenge_food[i]) for i in range(n)]
    dist, owner, parent, pq = [inf_w] * n, [-1] * n, [-1] * n, []
    for ai, ti in enumerate(anchors):
        dist[ti], owner[ti] = 0.0, ai
        heapq.heappush(pq, (0.0, ti))
    while pq:
        du, u = heapq.heappop(pq)
        if du <= dist[u]:
            for v in model.adj_indices[u]:
                if du + tile_w[v] < dist[v]:
                    dist[v], owner[v], parent[v] = du + tile_w[v], owner[u], u
                    heapq.heappush(pq, (dist[v], v))
    bridges: dict[tuple[int, int], tuple[float, int, int]] = {}
    for u in range(n):
        if (ou := owner[u]) >= 0:
            for v in model.adj_indices[u]:
                if (ov := owner[v]) > ou:
                    cand_w = dist[u] + dist[v]
                    if bridges.get((ou, ov)) is None or cand_w < bridges[(ou, ov)][0]:
                        bridges[(ou, ov)] = (cand_w, u, v)
    return anchors, owner, parent, {k: (v[1], v[2]) for k, v in bridges.items()}


def _build_voronoi_graph(model: SeasonModel) -> _VoronoiGraph:
    base_a: set[int] = {
        model.start_idx,
        *model.bagua_indices,
        *model.konoha_indices,
        *model.camp_indices,
        *model.watchtower_indices,
        *model.boss_indices,
        *model.training_indices,
        *model.merchant_indices,
        *(ep for pair in model.portal_pairs for ep in pair),
    }
    _, _, par0, br0 = _run_voronoi_pass(model, base_a)
    children: dict[int, set[int]] = {}
    on_br: set[int] = set()
    for u, v in br0.values():
        for cur in (u, v):
            while par0[cur] >= 0:
                children.setdefault(par0[cur], set()).add(cur)
                on_br.add(cur)
                cur = par0[cur]
    anchors, owner, parent, br_map = _run_voronoi_pass(
        model, base_a | {i for i in on_br if len(children.get(i, ())) >= 2}
    )
    anchor_of = {t: i for i, t in enumerate(anchors)}
    used = set(anchors)
    bridges: list[tuple[int, int, tuple[int, ...]]] = []
    for (ou, ov), (u, v) in sorted(br_map.items()):
        inter: list[int] = []
        for cur, root in ((u, anchors[ou]), (v, anchors[ov])):
            while cur != root and cur >= 0:
                if cur not in used:
                    inter.append(cur)
                cur = parent[cur]
        dedup = tuple(dict.fromkeys(inter))
        used.update(dedup)
        bridges.append((ou, ov, dedup))

    grouped: dict[tuple[int, int, int, int, int, int, int, int], int] = {}
    for idx in range(model.num_tiles):
        if (oi := owner[idx]) >= 0 and idx not in used and (tt := model.tile_type[idx]) != TILE_PORTAL:
            sc = model.move_unoccupied_food if model.grants_scroll[idx] else 0
            fp = (0 if tt == TILE_TRAINING else model.move_unoccupied_food + model.base_challenge_food[idx]) - sc
            fq = (0 if tt == TILE_TRAINING else model.bagua_move_unoccupied_food + model.post_bagua_challenge_food[idx]) - sc
            gk = (
                oi,
                model.ap_cost[idx],
                fp,
                fq,
                model.merchant_price if tt == TILE_MERCHANT else 0,
                1 if model.base_challenge_food[idx] > 0 else 0,
                model.resolve_base_exp[idx],
                1 if model.resolve_wm_bonus_exp[idx] > 0 else 0,
            )
            grouped[gk] = grouped.get(gk, 0) + 1
    return _VoronoiGraph(
        tuple(anchors),
        anchor_of,
        anchor_of[model.start_idx],
        tuple(owner),
        tuple(bridges),
        tuple(
            _HarvestGroup(ai, cnt, ap, fp, fq, cp, nch, be, nwm)
            for (ai, ap, fp, fq, cp, nch, be, nwm), cnt in sorted(grouped.items())
        ),
    )


def _sample_profile_weights(
    model: SeasonModel,
    graph: _VoronoiGraph,
    rng: random.Random,
    *,
    shard_index: int,
    profile_idx: int,
) -> _ProfileWeights:
    np_p, na, nt = len(model.portal_pairs), len(graph.anchors), model.num_tiles
    if shard_index == 0 and profile_idx == 0:
        return _ProfileWeights(
            1.0, 1.0, 1.0, 1.0, 1.0, (0.0,) * np_p, (0.0,) * na, (0.0,) * nt, 0.0, True
        )
    bg = (
        0.5 * rng.uniform(0.0, 1.0)
        if (shard_index == 0 and profile_idx == 1)
        else (
            1.0 + rng.uniform(0.5, 1.0)
            if (shard_index == 0 and profile_idx == 2)
            else rng.uniform(0.4, 2.2)
        )
    )
    return _ProfileWeights(
        bg,
        rng.uniform(0.5, 2.0),
        rng.uniform(0.6, 2.0),
        rng.uniform(0.6, 2.0),
        rng.uniform(0.6, 2.0),
        tuple(rng.uniform(-1.0, 1.0) for _ in range(np_p)),
        tuple(rng.uniform(-1.0, 1.0) for _ in range(na)),
        tuple(rng.uniform(-0.5, 0.5) for _ in range(nt)),
        rng.uniform(-0.5, 0.5),
        profile_idx <= 2,
    )


def _compute_inv_distances(
    model: SeasonModel, active_portal_mask: int, target_indices: tuple[int, ...]
) -> np.ndarray:
    if not target_indices:
        return np.zeros((model.num_tiles, 0), dtype=np.float32)
    t_arr = np.asarray(target_indices, dtype=np.int32)
    dist_mat = model.hex_dist[:, t_arr].copy()
    if model.portal_pairs:
        endpoints = [ep for pair in model.portal_pairs for ep in pair]
        ep_arr = np.asarray(endpoints, dtype=np.int32)
        ep_pos = {ti: pos for pos, ti in enumerate(endpoints)}
        m_ep = len(endpoints)
        ep_mat = model.hex_dist[np.ix_(ep_arr, ep_arr)].copy()
        for p_idx, (u, v) in enumerate(model.portal_pairs):
            hop_w = 1 if ((active_portal_mask >> p_idx) & 1) else 2
            iu, iv = ep_pos[u], ep_pos[v]
            ep_mat[iu, iv] = min(ep_mat[iu, iv], hop_w)
            ep_mat[iv, iu] = min(ep_mat[iv, iu], hop_w)
        for k in range(m_ep):
            ep_mat = np.minimum(ep_mat, ep_mat[:, k][:, None] + ep_mat[k, :][None, :])
        np.clip(ep_mat, 0, model.unreachable_hops, out=ep_mat)
        via_ep = np.minimum.reduce(model.hex_dist[:, ep_arr][:, :, None] + ep_mat[None, :, :], axis=1)
        from_ep = model.hex_dist[np.ix_(ep_arr, t_arr)]
        for b_i in range(m_ep):
            np.minimum(dist_mat, via_ep[:, b_i][:, None] + from_ep[b_i, :][None, :], out=dist_mat)
        np.clip(dist_mat, 0, model.unreachable_hops, out=dist_mat)
    return np.where(dist_mat < model.unreachable_hops, 1.0 / (1.0 + dist_mat.astype(np.float32)), 0.0).astype(
        np.float32
    )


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
    # Food budget exceeds all available tiles on the map -> food constraint is non-binding!
    return 1.0 / float(PERCENT_BASE)


def _calibrate_prices(model: SeasonModel, selected_mask: int) -> tuple[float, float, float, int, int, int]:
    use_bg = (
        model.bagua_required_count > 0
        and (
            selected_mask == 0
            or sum(1 for i in model.bagua_indices if (selected_mask >> i) & 1) >= model.bagua_required_count
        )
    )
    food_shadow = compute_fractional_food_shadow(model, use_bagua=use_bg)
    pos_ch = [model.base_challenge_food[i] for i in range(model.num_tiles) if model.base_challenge_food[i] > 0]
    sup_cap = max(1, sum(s.charges for s in model.watchtower_by_idx.values() if s.buff_kind == BUFF_KIND_SUPPLY))
    wm_cap = max(1, sum(s.charges for s in model.watchtower_by_idx.values() if s.buff_kind == BUFF_KIND_WAR_MERIT))
    sup_sl = sorted(
        (
            max(0, model.base_challenge_food[i] - model.supply_challenge_food[i])
            for i in range(model.num_tiles)
            if model.base_challenge_food[i] > 0
        ),
        reverse=True,
    )[:sup_cap]
    wm_sl = sorted(
        (model.resolve_wm_bonus_exp[i] for i in range(model.num_tiles) if model.resolve_wm_bonus_exp[i] > 0),
        reverse=True,
    )[:wm_cap]
    return (
        food_shadow,
        (float(sum(wm_sl)) / float(max(1, len(wm_sl))) if wm_sl else 0.0),
        (float(sum(sup_sl)) / float(max(1, len(sup_sl))) if sup_sl else 0.0),
        (min(pos_ch) if pos_ch else 0),
        (sum(pos_ch) // len(pos_ch) if pos_ch else 0),
        (max(pos_ch) if pos_ch else 0),
    )


def _konoha_marginal_value(sim: FastSim) -> float:
    """Value Konoha badges strictly by marginal CP deficit against untraded merchants."""
    m = sim.model
    if sim.has_konoha or m.konoha_required_count <= 0 or m.merchant_price <= 0 or not m.merchant_indices:
        return 0.0
    done = sim.occupied_mask | sim.traded_mask
    rem_merch = sum(1 for idx in m.merchant_indices if not ((done >> idx) & 1))
    if rem_merch <= 0:
        return 0.0
    need_cp = float(rem_merch * m.merchant_price)
    if float(sim.conquest_points) >= need_cp:
        return 0.0
    rem_patrols = max(0, (m.season_days - sim.day) + sim.daily_patrol_flags + sim.patrol_flags)
    top_lv = max(sim.level, min(len(m.daily_food_by_level) - 1, sim.level + max(0, m.season_days - sim.day) * 2))
    top_pts = max(m.patrol_points, default=0)
    est_base_per_patrol = float(m.patrol_count_for_level(top_lv) * top_pts) * 0.85
    proj_no_kn = float(sim.conquest_points) + float(rem_patrols) * est_base_per_patrol
    if proj_no_kn >= need_cp:
        return 0.0
    deficit_cp = need_cp - proj_no_kn
    kn_gain_cp = float(rem_patrols) * est_base_per_patrol * float(m.konoha_patrol_bonus_percent) / float(PERCENT_BASE)
    avg_m_exp = float(sum(m.resolve_base_exp[idx] for idx in m.merchant_indices)) / float(len(m.merchant_indices))
    unlocked_merch = min(deficit_cp, max(0.0, kn_gain_cp)) / float(m.merchant_price)
    return unlocked_merch * avg_m_exp


def _bagua_net_food_savings(sim: FastSim, avg_pos_ch: int) -> float:
    """Estimate full-season remaining Bagua move + challenge food savings net of acquisition."""
    m = sim.model
    if sim.has_bagua or m.bagua_required_count <= 0:
        return 0.0
    miss_bits = [
        b_bit for b_bit in m.bagua_badge_bits_by_id.values() if not (sim.bagua_mask & b_bit)
    ]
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
        + rem_days * max(len(unlocked), _unlocked_team_count_at_level(m, proj_lv)) * m.daily_action_recovery
    )
    post_caps = min(rem_ap, post_food / max(1.0, post_tile_f))
    per_cap_save = float(max(0, m.move_unoccupied_food - m.bagua_move_unoccupied_food)) + float(
        max(0, int(round(float(avg_pos_ch) * (-m.bagua_challenge_mod))))
    )
    return max(0.0, post_caps * per_cap_save)


def _solve_master_milp(
    model: SeasonModel,
    graph: _VoronoiGraph,
    buckets: tuple[_TimeBucket, ...],
    day_to_b: tuple[int, ...],
    weights: _ProfileWeights,
    time_limit_s: float,
) -> _MasterPlan:
    t_m0 = time.perf_counter()
    num_a, num_b, num_h = len(graph.anchors), len(buckets), len(graph.harvest_groups)
    a_start, unit_pct, inf_f = graph.start_anchor, 1.0 / float(PERCENT_BASE), float("inf")
    base_food_sh, avg_wm_bonus, avg_sup_save, min_ch0, avg_ch0, max_ch0 = _calibrate_prices(model, 0)

    a_pre = [
        0.0 if ai == a_start else float(model.move_unoccupied_food + model.base_challenge_food[ti])
        for ai, ti in enumerate(graph.anchors)
    ]
    a_post = [
        0.0 if ai == a_start else float(model.bagua_move_unoccupied_food + model.post_bagua_challenge_food[ti])
        for ai, ti in enumerate(graph.anchors)
    ]
    undir = [
        (
            ou,
            ov,
            float(sum(model.move_unoccupied_food + model.base_challenge_food[w] for w in inter)),
            float(sum(model.bagua_move_unoccupied_food + model.post_bagua_challenge_food[w] for w in inter)),
            sum(model.ap_cost[w] for w in inter),
            sum(model.resolve_base_exp[w] for w in inter),
            -1,
            inter,
        )
        for ou, ov, inter in graph.bridges
    ]
    for p_idx, (u, v) in enumerate(model.portal_pairs):
        undir.append(
            (graph.anchor_of_tile[u], graph.anchor_of_tile[v], 0.0, 0.0, model.portal_action_cost, model.portal_remote_exp, p_idx, ())
        )
    adj0: list[list[int]] = [[] for _ in range(num_a)]
    for ou, ov, *_ in undir:
        adj0[ou].append(ov)
        adj0[ov].append(ou)
    reach, stack = {a_start}, [a_start]
    while stack:
        for v in adj0[stack.pop()]:
            if v not in reach:
                reach.add(v)
                stack.append(v)

    dir_edges: list[tuple[int, int, float, float, int, int, int, tuple[int, ...]]] = []
    anti_pairs: list[tuple[int, int]] = []
    for ou, ov, fp, fq, ap_c, ex_c, p_idx, inter in undir:
        if ou in reach:
            i_f = len(dir_edges) if ov != a_start else None
            if ov != a_start:
                dir_edges.append((ou, ov, fp, fq, ap_c, ex_c, p_idx, inter))
            i_r = len(dir_edges) if ou != a_start else None
            if ou != a_start:
                dir_edges.append((ov, ou, fp, fq, ap_c, ex_c, p_idx, tuple(reversed(inter))))
            if i_f is not None and i_r is not None:
                anti_pairs.append((i_f, i_r))

    # Compact time-indexed formulation:
    # - Anchors `num_a` and harvest groups `num_h` are bucket-indexed (`num_uh = num_a + num_h`).
    # - Directed bridges `num_e` use scalar `z_e` + `fl_e` (saving 10,000+ redundant bucket vars!).
    num_e = len(dir_edges)
    num_uh = num_a + num_h
    off_za = 0
    off_ze = off_za + num_a
    off_fl = off_ze + num_e
    off_x = off_fl + num_e
    off_cum = off_x + num_uh * num_b
    off_bg = off_cum + num_a * num_b
    off_bc = off_bg + num_b
    off_kn = off_bc + num_b
    off_kc = off_kn + num_b
    off_sbg = off_kc + num_b
    off_fb = off_sbg + num_b
    off_ab = off_fb + num_b
    off_cb = off_ab + num_b
    off_su = off_cb + num_b
    off_sb = off_su + num_b
    off_wu = off_sb + num_b
    off_wb = off_wu + num_b
    n_vars = off_wb + num_b

    c_obj = np.zeros(n_vars, dtype=float)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    integ = np.zeros(n_vars, dtype=np.int8)
    integ[off_bg:off_bc] = 1
    integ[off_kn:off_kc] = 1
    for ai, ti in enumerate(graph.anchors):
        if model.bagua_bit[ti] or model.konoha_bit[ti] or model.tile_type[ti] in (TILE_CAMP, TILE_WATCHTOWER):
            integ[off_za + ai] = 1

    cap_fl = float(max(1, len(reach) - 1))
    scr_v = float(model.move_unoccupied_food)
    lb[off_za + a_start] = 1.0
    lb[off_x + a_start * num_b] = 1.0
    ub[off_fl : off_fl + num_e] = cap_fl
    ub[off_sbg:] = inf_f

    u_specs: list[_UnitSpec] = []
    for ai, ti in enumerate(graph.anchors):
        if ai not in reach:
            ub[off_za + ai] = 0.0
        tt, ea, sp = model.tile_type[ti], float(model.resolve_base_exp[ti]), model.watchtower_by_idx.get(ti)
        nap = (
            float(model.ap_cost[ti])
            - (1.0 if tt == TILE_CAMP else 0.0)
            - (float(sp.charges) if sp is not None and sp.buff_kind == BUFF_KIND_SWIFT else 0.0)
        )
        sg = float(sp.charges) if sp is not None and sp.buff_kind == BUFF_KIND_SUPPLY else 0.0
        wg = float(sp.charges) if sp is not None and sp.buff_kind == BUFF_KIND_WAR_MERIT else 0.0
        sc_s = scr_v if model.grants_scroll[ti] else 0.0
        u_specs.append(
            _UnitSpec(
                a_pre[ai] - sc_s,
                a_post[ai] - sc_s,
                tt == TILE_CAMP,
                ea,
                nap,
                float(model.merchant_price) if tt == TILE_MERCHANT else 0.0,
                sg,
                wg,
                1.0 if model.base_challenge_food[ti] > 0 else 0.0,
                1.0 if model.resolve_wm_bonus_exp[ti] > 0 else 0.0,
                1.0,
                ai == a_start or model.bagua_bit[ti] != 0,
            )
        )
        lag0 = tt == TILE_CAMP and model.hex_dist[model.start_idx, ti] > 2 and num_b > 1
        for b, bk in enumerate(buckets):
            if (ai == a_start and b > 0) or (lag0 and b == 0):
                ub[off_x + ai * num_b + b] = 0.0
            extra = (
                float(bk.camp_food) * base_food_sh * weights.camp_scale if tt == TILE_CAMP else 0.0
            ) + (float(sp.charges) * (weights.tower_scale * 8.0) if sp is not None else 0.0)
            c_obj[off_x + ai * num_b + b] = -(
                ea * (1.0 + bk.marginal_food_per_exp * base_food_sh * weights.prog_scale)
                + (weights.urgency_tilt * float(num_b - b) + weights.anchor_jitter[ai]) * unit_pct
                + extra
            )

    for ei, (_, ov, fp, fq, ap_ce, ex_ce, p_idx, _) in enumerate(dir_edges):
        rem_act = p_idx >= 0 and model.portal_activates_remote
        pj = weights.portal_jitter[p_idx] if p_idx >= 0 else 0.0
        eff_fp = -a_post[ov] if rem_act else fq
        eff_ex = 0.0 if rem_act else float(ex_ce)
        c_obj[off_ze + ei] = -(eff_ex - eff_fp * base_food_sh + pj)

    for hi, hg in enumerate(graph.harvest_groups):
        ui = num_a + hi
        u_specs.append(
            _UnitSpec(
                float(hg.food_pre),
                float(hg.food_post),
                False,
                float(hg.base_exp),
                float(hg.ap_cost),
                float(hg.cp_cost),
                0.0,
                0.0,
                float(hg.n_ch),
                float(hg.n_wm),
                float(hg.count),
                False,
            )
        )
        for b, bk in enumerate(buckets):
            ub[off_x + ui * num_b + b] = float(hg.count)
            c_obj[off_x + ui * num_b + b] = -float(hg.base_exp) * (
                1.0 + bk.marginal_food_per_exp * base_food_sh * weights.prog_scale
            )

    for b in range(num_b):
        c_obj[off_wu + b] = -avg_wm_bonus * weights.tower_scale
        c_obj[off_fb + b] = -unit_pct * unit_pct if b == num_b - 1 else 0.0
        # Reward earlier Bagua completion across remaining buckets (`bc` cumulative!)
        c_obj[off_bc + b] = -float(buckets[b].patrol_days) * 12.0 * base_food_sh * weights.bagua_scale

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_lo: list[float] = []
    b_hi: list[float] = []

    def add_row(rc: list[int], rv: list[float], lo: float, hi: float) -> None:
        r_idx = len(b_lo)
        rows.extend([r_idx] * len(rc))
        cols.extend(rc)
        vals.extend(rv)
        b_lo.append(lo)
        b_hi.append(hi)

    can_bg = model.bagua_required_count > 0 and len(model.bagua_badge_bits_by_id) >= model.bagua_required_count
    can_kn = model.konoha_required_count > 0 and len(model.konoha_badge_bits_by_id) >= model.konoha_required_count
    if not can_bg:
        ub[off_bg : off_bc + num_b] = 0.0
        ub[off_sbg : off_sbg + num_b] = 0.0
    if not can_kn:
        ub[off_kn : off_kc + num_b] = 0.0

    ub[off_sbg] = 0.0
    max_teams = max(1, len(model.team_unlock_levels) + 1)
    per_tile_disc = float(
        max(1, model.move_unoccupied_food - model.bagua_move_unoccupied_food)
        + max(0, int(round(float(max_ch0) * (-model.bagua_challenge_mod))))
    )
    for b, bk in enumerate(buckets):
        add_row(
            [off_bc + b, off_bg + b] if b == 0 else [off_bc + b, off_bc + b - 1, off_bg + b],
            [1.0, -1.0] if b == 0 else [1.0, -1.0, -1.0],
            0.0,
            0.0,
        )
        add_row(
            [off_kc + b, off_kn + b] if b == 0 else [off_kc + b, off_kc + b - 1, off_kn + b],
            [1.0, -1.0] if b == 0 else [1.0, -1.0, -1.0],
            0.0,
            0.0,
        )
        if b > 0 and can_bg:
            add_row(
                [off_sbg + b, off_bc + b - 1],
                [1.0, -per_tile_disc * float(max(2, bk.patrol_days * max_teams * model.daily_action_recovery * 2))],
                -inf_f,
                0.0,
            )
            d_pairs = [
                (off_x + ui * num_b + b, -(sp_u.fp - sp_u.fq))
                for ui, sp_u in enumerate(u_specs)
                if not sp_u.no_post and sp_u.fp != sp_u.fq
            ]
            add_row([off_sbg + b, *(c for c, _ in d_pairs)], [1.0, *(v for _, v in d_pairs)], -inf_f, 0.0)

    for ai in range(num_a):
        for b in range(num_b):
            ix, ic = off_x + ai * num_b + b, off_cum + ai * num_b + b
            add_row(
                [ic, ix] if b == 0 else [ic, ic - 1, ix],
                [1.0, -1.0] if b == 0 else [1.0, -1.0, -1.0],
                0.0,
                0.0,
            )
        add_row([off_cum + ai * num_b + (num_b - 1), off_za + ai], [1.0, -1.0], 0.0, 0.0)

    for i1, i2 in anti_pairs:
        add_row([off_ze + i1, off_ze + i2], [1.0, 1.0], -inf_f, 1.0)

    in_e: list[list[int]] = [[] for _ in range(num_a)]
    out_e: list[list[int]] = [[] for _ in range(num_a)]
    for ei, (u, v, *_r) in enumerate(dir_edges):
        in_e[v].append(ei)
        out_e[u].append(ei)
        add_row([off_ze + ei, off_za + u], [1.0, -1.0], -inf_f, 0.0)
        add_row([off_fl + ei, off_ze + ei], [1.0, -cap_fl], -inf_f, 0.0)

    for ai in range(num_a):
        if ai != a_start:
            inc, outc = in_e[ai], out_e[ai]
            add_row([off_za + ai, *(off_ze + ei for ei in inc)], [-1.0, *([1.0] * len(inc))], 0.0, 0.0)
            add_row(
                [off_za + ai, *(off_fl + ei for ei in inc), *(off_fl + ei for ei in outc)],
                [-1.0, *([1.0] * len(inc)), *([-1.0] * len(outc))],
                0.0,
                0.0,
            )
            preds = sorted({dir_edges[ei][0] for ei in inc})
            for b in range(num_b):
                add_row(
                    [off_cum + ai * num_b + b, *(off_cum + pu * num_b + b for pu in preds)],
                    [1.0, *([-1.0] * len(preds))],
                    -inf_f,
                    0.0,
                )

    for flag, bmap, attr, oc in (
        (can_bg, model.bagua_badge_bits_by_id, model.bagua_bit, off_bc),
        (can_kn, model.konoha_badge_bits_by_id, model.konoha_bit, off_kc),
    ):
        if flag:
            for rbit in bmap.values():
                h_ai = [ai for ai, ti in enumerate(graph.anchors) if attr[ti] == rbit]
                for b in range(num_b):
                    add_row(
                        [off_cum + ai * num_b + b for ai in h_ai] + [oc + b],
                        [1.0] * len(h_ai) + [-1.0],
                        0.0,
                        inf_f,
                    )

    for hi, hg in enumerate(graph.harvest_groups):
        ui = num_a + hi
        add_row(
            [off_x + ui * num_b + b for b in range(num_b)] + [off_za + hg.anchor_idx],
            [1.0] * num_b + [-float(hg.count)],
            -inf_f,
            0.0,
        )
        for b in range(num_b):
            add_row(
                [off_x + ui * num_b + b, off_cum + hg.anchor_idx * num_b + b],
                [1.0, -float(hg.count)],
                -inf_f,
                0.0,
            )

    base_lv0 = model.level_for_exp(model.starting_exp + model.purchase_exp)
    teams0 = _unlocked_team_count_at_level(model, base_lv0)
    top_pts = max(model.patrol_points, default=0)

    for b, bk in enumerate(buckets):
        f_c = [off_fb + b, off_sbg + b] if b == 0 else [off_fb + b, off_fb + b - 1, off_sbg + b]
        f_v = [1.0, -1.0] if b == 0 else [1.0, -1.0, -1.0]
        a_c = [off_ab + b] if b == 0 else [off_ab + b, off_ab + b - 1]
        a_v = [1.0] if b == 0 else [1.0, -1.0]
        p_c = [off_cb + b] if b == 0 else [off_cb + b, off_cb + b - 1]
        p_v = [1.0] if b == 0 else [1.0, -1.0]
        su_c = [off_sb + b, off_su + b] if b == 0 else [off_sb + b, off_su + b, off_sb + b - 1]
        su_v = [1.0, 1.0] if b == 0 else [1.0, 1.0, -1.0]
        wm_c = [off_wb + b, off_wu + b] if b == 0 else [off_wb + b, off_wu + b, off_wb + b - 1]
        wm_v = [1.0, 1.0] if b == 0 else [1.0, 1.0, -1.0]
        ch_c, ch_v, ex_c_l, ex_v_l = [off_su + b], [1.0], [off_wu + b], [1.0]

        for ui, sp_u in enumerate(u_specs):
            if ui != a_start:
                ix = off_x + ui * num_b + b
                cf_adj = float(bk.camp_food) if sp_u.is_camp else 0.0
                f_c.append(ix)
                f_v.append(sp_u.fp - cf_adj)
                a_c.append(ix)
                a_v.append(sp_u.ap_v)
                if sp_u.cp_v > 0.0:
                    p_c.append(ix)
                    p_v.append(sp_u.cp_v)
                if sp_u.sup_g > 0.0:
                    su_c.append(ix)
                    su_v.append(-sp_u.sup_g)
                if sp_u.wm_g > 0.0:
                    wm_c.append(ix)
                    wm_v.append(-sp_u.wm_g)
                if sp_u.n_ch > 0.0:
                    ch_c.append(ix)
                    ch_v.append(-sp_u.n_ch)
                if sp_u.n_wm > 0.0:
                    ex_c_l.append(ix)
                    ex_v_l.append(-sp_u.n_wm)

        if b == num_b - 1:
            for ei, (_, ov, fp, fq, ap_ce, _, p_idx, _) in enumerate(dir_edges):
                rem_act = p_idx >= 0 and model.portal_activates_remote
                eff_fp = -a_post[ov] if rem_act else fq
                if eff_fp != 0.0:
                    f_c.append(off_ze + ei)
                    f_v.append(eff_fp)
                if ap_ce != 0:
                    a_c.append(off_ze + ei)
                    a_v.append(float(ap_ce))

        f_c.append(off_su + b)
        f_v.append(-avg_sup_save)
        rhs_f = (
            float(model.starting_food + model.starting_scrolls * model.move_unoccupied_food) if b == 0 else 0.0
        ) + float(bk.rollovers * bk.est_daily_food)
        spawn_ap_b = 0.0
        if b == 0:
            spawn_ap_b = float(model.team0_start_actions + max(0, teams0 - 1) * model.new_team_spawn_actions)
        elif bk.est_unlocked_teams > buckets[b - 1].est_unlocked_teams:
            spawn_ap_b = float(
                (bk.est_unlocked_teams - buckets[b - 1].est_unlocked_teams) * model.new_team_spawn_actions
            )
        rhs_a = spawn_ap_b + float(bk.rollovers * bk.est_unlocked_teams * model.daily_action_recovery)
        base_pat = float(bk.patrol_days * model.patrol_count_for_level(bk.est_level) * top_pts)
        if (kn_ex := base_pat * float(model.konoha_patrol_bonus_percent) * unit_pct) > 0.0:
            p_c.append(off_kc + b)
            p_v.append(-kn_ex)
        for rc, rv, lo, hi in (
            (f_c, f_v, rhs_f, rhs_f),
            (a_c, a_v, rhs_a, rhs_a),
            (p_c, p_v, base_pat, base_pat),
            (su_c, su_v, 0.0, 0.0),
            (wm_c, wm_v, 0.0, 0.0),
            (ch_c, ch_v, -inf_f, 0.0),
            (ex_c_l, ex_v_l, -inf_f, 0.0),
        ):
            add_row(rc, rv, lo, hi)

    mat = coo_matrix(
        (np.asarray(vals, dtype=float), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(len(b_lo), n_vars),
    ).tocsc()
    lin_con = LinearConstraint(mat, np.asarray(b_lo, dtype=float), np.asarray(b_hi, dtype=float))
    bnds = Bounds(lb, ub)
    res = milp(
        c=c_obj,
        integrality=integ,
        bounds=bnds,
        constraints=lin_con,
        options={"time_limit": max(unit_pct, float(time_limit_s) * 0.65)},
    )
    sol_vec: np.ndarray | None = res.x if (res.x is not None and float(np.sum(res.x[off_za : off_za + num_a])) > 1.0 + unit_pct) else None
    if sol_vec is None:
        rem_lp = max(unit_pct, float(time_limit_s) - (time.perf_counter() - t_m0))
        eq_mask = np.isclose(b_lo, b_hi) & np.isfinite(b_lo)
        ub_mask = (~eq_mask) & np.isfinite(b_hi)
        lb_mask = (~eq_mask) & np.isfinite(b_lo)
        a_eq = mat[eq_mask, :] if np.any(eq_mask) else None
        b_eq = np.asarray(b_lo, dtype=float)[eq_mask] if np.any(eq_mask) else None
        ub_blocks = []
        b_ub_blocks = []
        if np.any(ub_mask):
            ub_blocks.append(mat[ub_mask, :])
            b_ub_blocks.append(np.asarray(b_hi, dtype=float)[ub_mask])
        if np.any(lb_mask):
            ub_blocks.append(-mat[lb_mask, :])
            b_ub_blocks.append(-np.asarray(b_lo, dtype=float)[lb_mask])
        from scipy.sparse import vstack
        a_ub = vstack(ub_blocks, format="csc") if ub_blocks else None
        b_ub_v = np.concatenate(b_ub_blocks) if b_ub_blocks else None
        lp_res = linprog(
            c=c_obj,
            A_ub=a_ub,
            b_ub=b_ub_v,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=list(zip(lb.tolist(), [None if not np.isfinite(u) else u for u in ub.tolist()])),
            method="highs-ipm",
            options={"time_limit": rem_lp},
        )
        if lp_res.x is not None and float(np.sum(lp_res.x[off_za : off_za + num_a])) > 1.0 + unit_pct:
            sol_vec = lp_res.x

    has_sol = sol_vec is not None
    sol = sol_vec if sol_vec is not None else np.zeros(n_vars, dtype=float)
    target_bg_b = (
        next((b for b in range(num_b) if sol[off_bc + b] > 0.5), None)
        if has_sol
        else (min(2, num_b - 1) if can_bg and weights.bagua_scale >= 0.5 else None)
    )
    bagua_ready_day = buckets[target_bg_b].day_start if target_bg_b is not None else model.season_days + 1
    active_portal_mask = 0 if has_sol else (1 << len(model.portal_pairs)) - 1
    selected_mask = 1 << model.start_idx
    tile_target_day = [float(bagua_ready_day if not has_sol else model.season_days + 1)] * model.num_tiles
    tile_target_day[model.start_idx] = 1.0

    def _unit_day(ui: int) -> float:
        ws = float(np.sum(sol[off_x + ui * num_b : off_x + (ui + 1) * num_b]))
        if ws <= unit_pct:
            return float(model.season_days)
        return (
            sum(sol[off_x + ui * num_b + b] * 0.5 * float(bk.day_start + bk.day_end) for b, bk in enumerate(buckets))
            / ws
        )

    if has_sol:
        for ai, ti in enumerate(graph.anchors):
            if sol[off_za + ai] > 0.5:
                selected_mask |= 1 << ti
                tile_target_day[ti] = _unit_day(ai)
        for ei, (ou, ov, _, _, _, _, p_idx, inter) in enumerate(dir_edges):
            if sol[off_ze + ei] > 0.5:
                if p_idx >= 0:
                    active_portal_mask |= 1 << p_idx
                ed = min(tile_target_day[graph.anchors[ou]], tile_target_day[graph.anchors[ov]])
                for w in inter:
                    selected_mask |= 1 << w
                    tile_target_day[w] = min(tile_target_day[w], ed)
        rem_grp = {
            (hg.anchor_idx, hg.ap_cost, hg.food_pre, hg.base_exp): int(
                round(float(np.sum(sol[off_x + (num_a + hi) * num_b : off_x + (num_a + hi + 1) * num_b])))
            )
            for hi, hg in enumerate(graph.harvest_groups)
        }
        for idx in canonicalize_leaf_order(model, 0, range(model.num_tiles)):
            if not ((selected_mask >> idx) & 1) and (oi := graph.owner_of_tile[idx]) >= 0 and sol[off_za + oi] > 0.5:
                tt = model.tile_type[idx]
                sc = model.move_unoccupied_food if model.grants_scroll[idx] else 0
                gk = (
                    oi,
                    model.ap_cost[idx],
                    (0 if tt == TILE_TRAINING else model.move_unoccupied_food + model.base_challenge_food[idx]) - sc,
                    model.resolve_base_exp[idx],
                )
                if rem_grp.get(gk, 0) > 0:
                    rem_grp[gk] -= 1
                    selected_mask |= 1 << idx
                    tile_target_day[idx] = tile_target_day[graph.anchors[oi]]
    else:
        selected_mask |= sum(
            1 << i
            for i in range(model.num_tiles)
            if model.resolve_base_exp[i] > 0
            or model.bagua_bit[i]
            or model.konoha_bit[i]
            or model.tile_type[i] in (TILE_CAMP, TILE_WATCHTOWER, TILE_PORTAL, TILE_TRAINING, TILE_MERCHANT)
        )

    food_shadow, avg_wm, avg_sup, min_ch, avg_ch, _ = _calibrate_prices(model, selected_mask)
    prio = tuple(
        i
        for i in range(model.num_tiles)
        if i != model.start_idx
        and (((selected_mask >> i) & 1) or model.resolve_base_exp[i] > 0 or model.tile_type[i] == TILE_PORTAL)
    )
    tr_pos = tuple((k, i) for k, i in enumerate(prio) if model.tile_type[i] == TILE_TRAINING)
    po_pos = tuple(
        (
            k,
            model.portal_group_idx[i],
            float(model.exp_per_level) * (2.0 if ((active_portal_mask >> model.portal_group_idx[i]) & 1) else 0.5),
        )
        for k, i in enumerate(prio)
        if model.tile_type[i] == TILE_PORTAL and model.portal_group_idx[i] >= 0
    )
    tvecs = _TargetVecs(
        np.asarray(prio, dtype=np.int32),
        np.asarray([max(1, model.resolve_base_exp[i]) for i in prio], dtype=np.float32),
        np.asarray([tile_target_day[i] for i in prio], dtype=np.float32),
        np.asarray([model.tile_type[i] for i in prio], dtype=np.int32),
        np.asarray([model.bagua_bit[i] != 0 for i in prio]),
        np.asarray([model.konoha_bit[i] != 0 for i in prio]),
        np.asarray([((selected_mask >> i) & 1) != 0 for i in prio]),
        np.asarray(
            [model.tile_type[i] == TILE_TRIAL and model.track_trial_buffs and model.trial_buff_id[i] is not None for i in prio]
        ),
        np.asarray(
            [
                float(
                    max(1, model.resolve_base_exp[i])
                    + (model.watchtower_by_idx[i].charges * (model.exp_per_level // 2) if i in model.watchtower_by_idx else 0)
                )
                for i in prio
            ],
            dtype=np.float32,
        ),
        tr_pos,
        po_pos,
    )
    wm_occ_m = sum(
        1 << i for i in range(model.num_tiles) if model.resolve_wm_bonus_exp[i] > 0 and model.tile_type[i] != TILE_TRAINING
    )
    wm_tr_m = sum(
        1 << i for i in range(model.num_tiles) if model.resolve_wm_bonus_exp[i] > 0 and model.tile_type[i] == TILE_TRAINING
    )
    pos_ch_m = sum(1 << i for i in range(model.num_tiles) if model.base_challenge_food[i] > 0)
    zap_m = sum(
        1 << i for i in range(model.num_tiles) if model.ap_cost[i] == 0 and model.tile_type[i] != TILE_PORTAL
    )
    disc_f = 1.0 - unit_pct
    sup_t = tuple(
        sorted(
            (
                (
                    model.base_challenge_food[u] - model.supply_challenge_food[u],
                    model.post_bagua_challenge_food[u] - model.both_discount_challenge_food[u],
                    u,
                )
                for u in range(model.num_tiles)
                if model.tile_type[u] not in (TILE_PORTAL, TILE_TRAINING, TILE_MERCHANT, TILE_WATCHTOWER)
                and (
                    model.base_challenge_food[u] > model.supply_challenge_food[u]
                    or model.post_bagua_challenge_food[u] > model.both_discount_challenge_food[u]
                )
            ),
            reverse=True,
        )
    )
    c_masks, c_hops = [], []
    sb_m = sum(1 << u for u in range(model.num_tiles) if model.grants_scroll[u])
    for c_i in range(model.num_components):
        cu = [u for u in range(model.num_tiles) if model.component_id[u] == c_i and model.tile_type[u] != TILE_PORTAL]
        c_masks.append(sum(1 << u for u in cu))
        if len(cu) >= 2:
            u1 = max(
                cu,
                key=lambda v: int(model.hex_dist[cu[0], v])
                if int(model.hex_dist[cu[0], v]) < model.unreachable_hops
                else 0,
            )
            c_hops.append(
                max(2, max(int(model.hex_dist[u1, v]) for v in cu if int(model.hex_dist[u1, v]) < model.unreachable_hops) - 2)
            )
        else:
            c_hops.append(2)
    wm_t = tuple(
        sorted(
            (
                (model.resolve_wm_bonus_exp[u], u, model.tile_type[u] == TILE_TRAINING)
                for u in range(model.num_tiles)
                if model.resolve_wm_bonus_exp[u] > 0 and model.tile_type[u] != TILE_WATCHTOWER
            ),
            reverse=True,
        )
    )
    return _MasterPlan(
        buckets,
        day_to_b,
        weights,
        target_bg_b,
        bagua_ready_day,
        active_portal_mask,
        selected_mask,
        tuple(tile_target_day),
        tvecs,
        _compute_inv_distances(model, active_portal_mask, prio),
        food_shadow,
        avg_wm * disc_f,
        avg_sup * food_shadow * disc_f,
        min_ch if min_ch else min_ch0,
        avg_ch if avg_ch else avg_ch0,
        wm_occ_m,
        wm_tr_m,
        pos_ch_m,
        zap_m,
        sup_t,
        wm_t,
        tuple(c_masks),
        tuple(c_hops),
        sb_m,
        {},
    )


def _scroll_tier_foods(sim: FastSim, c_masks: tuple[int, ...], c_hops: tuple[int, ...]) -> tuple[float, float]:
    m, occ = sim.model, sim.occupied_mask
    mv_u, mv_o = (
        (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
        if sim.has_bagua
        else (m.move_unoccupied_food, m.move_occupied_food)
    )
    best_h = max((c_hops[c_i] for c_i in range(m.num_components) if (c_masks[c_i] & ~occ).bit_count() >= 2), default=2)
    return float(mv_u + best_h * mv_o), float(mv_u) + 0.5 * float(best_h * mv_o)


def _sup_reach_ideal(
    sim: FastSim, sup_tbl: tuple[tuple[int, int, int], ...], start_i: int, q_s: int, need_reach: bool = True
) -> tuple[int, int]:
    if q_s <= 0 or not sup_tbl:
        return 0, 0
    m, occ, bag, s_comp = sim.model, sim.occupied_mask, sim.has_bagua, sim.model.component_id[start_i]
    s_same, s_all = [], []
    for s_pre, s_bag, u in sup_tbl:
        if u != start_i and not ((occ >> u) & 1) and (sv := (s_bag if bag else s_pre)) > 0:
            if len(s_all) < q_s:
                s_all.append(sv)
            if m.component_id[u] == s_comp and len(s_same) < q_s:
                s_same.append(sv)
            if len(s_same) >= q_s and len(s_all) >= q_s:
                break
    cross_q = max(0, q_s - (1 if (m.portal_consumes_buff and m.num_components > 1) else 0))
    ideal = max(sum(s_same[:q_s]), sum(s_all[:cross_q]))
    if not need_reach or not (ref := (s_same if len(s_same) >= q_s else s_all)):
        return 0, ideal
    cut_s, allow_p = ref[min(len(ref) - 1, q_s - 1)], len(s_same) < q_s
    if (eff_q := (cross_q if (allow_p and m.portal_consumes_buff) else q_s)) <= 0:
        return 0, ideal
    hi_g, seen_h, vis, q = [], set(), {start_i}, deque((start_i,))
    while q and len(seen_h) < eff_q * 2:
        cur = q.popleft()
        if allow_p and m.tile_type[cur] == TILE_PORTAL and (pt := m.portal_partner_idx[cur]) >= 0 and pt not in vis:
            vis.add(pt)
            q.append(pt)
        for nb in m.adj_indices[cur]:
            if ((occ >> nb) & 1) or (allow_p and m.tile_type[nb] == TILE_PORTAL):
                if nb not in vis:
                    vis.add(nb)
                    q.append(nb)
            elif m.tile_type[nb] not in (TILE_PORTAL, TILE_TRAINING, TILE_MERCHANT, TILE_WATCHTOWER):
                sv = (
                    (m.post_bagua_challenge_food[nb] - m.both_discount_challenge_food[nb])
                    if bag
                    else (m.base_challenge_food[nb] - m.supply_challenge_food[nb])
                )
                if sv >= cut_s and nb not in seen_h:
                    seen_h.add(nb)
                    hi_g.append(sv)
                    q.append(nb)
    hi_g.sort(reverse=True)
    return sum(hi_g[:eff_q]), ideal


def _day_food_shadow(sim: FastSim, plan: _MasterPlan) -> float:
    m, unit_sq = sim.model, 1.0 / float(PERCENT_BASE * PERCENT_BASE)
    if sim.season_over or sim.day > m.season_days:
        return unit_sq
    if (plan.pos_ch_mask & ~sim.occupied_mask) == 0:
        return unit_sq
    rem_d = max(0, m.season_days - sim.day)
    n_u = max(1, sum(1 for t in sim.teams if t.unlocked))
    rem_ap = sum(t.ap + t.buff_remaining(BUFF_KIND_SWIFT) for t in sim.teams if t.unlocked) + rem_d * n_u * m.daily_action_recovery
    max_tile_f = (m.bagua_move_unoccupied_food if sim.has_bagua else m.move_unoccupied_food) + max(150, plan.avg_pos_ch)
    proj_f = sim.food + rem_d * m.daily_food_for_level(sim.level)
    if proj_f >= max(1, rem_ap * max_tile_f):
        return unit_sq
    # Regime-consistent shadow price: pre-Bagua tiles cost 1.25x post-Bagua food, so scale down pre-Bagua shadow price so active expansion never loses to idle END_DAY!
    base_sh = plan.food_shadow if sim.has_bagua else (plan.food_shadow * 0.68 if m.bagua_required_count > 0 else plan.food_shadow)
    if sim.day >= m.season_days and plan.weights.late_decay:
        base_sh *= 0.75
    return max(unit_sq, base_sh)


def _eff_buff_costs(sim: FastSim, plan: _MasterPlan) -> tuple[float, float, int, int]:
    k_wm = sum(t.buff_remaining(BUFF_KIND_WAR_MERIT) for t in sim.teams if t.unlocked)
    k_sup = sum(t.buff_remaining(BUFF_KIND_SUPPLY) for t in sim.teams if t.unlocked)
    rem_wm = (plan.wm_occ_mask & ~sim.occupied_mask).bit_count() + (plan.wm_train_mask & ~sim.trained_mask).bit_count()
    rem_sup = (plan.pos_ch_mask & ~sim.occupied_mask).bit_count()
    wm_opp_v = 0.0
    if k_wm > 0 and rem_wm > k_wm and sim.day < sim.model.season_days:
        cnt_w = 0
        for bon, u, is_tr in plan.wm_table:
            if not (((sim.trained_mask if is_tr else sim.occupied_mask) >> u) & 1):
                cnt_w += 1
                if cnt_w == k_wm:
                    wm_opp_v = float(bon) * 0.92
                    break
    sup_opp_v = 0.0
    if k_sup > 0 and rem_sup > k_sup and sim.day < sim.model.season_days:
        bag = sim.has_bagua
        cnt_s = 0
        for s_pre, s_bag, u in plan.sup_table:
            if not ((sim.occupied_mask >> u) & 1):
                cnt_s += 1
                if cnt_s == k_sup:
                    sup_opp_v = float(s_bag if bag else s_pre) * plan.food_shadow * 0.92
                    break
    return wm_opp_v, sup_opp_v, min(k_wm, rem_wm), min(k_sup, rem_sup)


def _target_weights(sim: FastSim, plan: _MasterPlan, trial_capped: bool = False) -> np.ndarray:
    m, tv, low_food = sim.model, plan.tvecs, sim.food <= sim.model.move_unoccupied_food * 2
    if tv.t_arr.size == 0:
        return tv.base_exp
    ck = (
        sim.day,
        trial_capped,
        sim.occupied_mask,
        sim.trained_mask,
        sim.activated_portal_mask,
        sim.has_bagua,
        sim.has_konoha,
        sim.level,
        low_food,
    )
    if (cached := plan.pull_cache.get(ck)) is not None:
        return cached
    cur_day, occ, tr_m, pw = sim.day, sim.occupied_mask, sim.trained_mask, plan.weights
    td = np.float32(1.0) / (np.float32(1.0) + np.maximum(np.float32(0.0), tv.target_day - np.float32(cur_day)))
    w_t = np.where(
        tv.ttype == TILE_WATCHTOWER,
        tv.tw_val * np.float32(pw.tower_scale) * td,
        np.where(tv.is_sel, tv.base_exp, tv.base_exp * np.float32(0.5) * td),
    )
    cf = m.camp_food_by_day[min(cur_day, m.season_days)]
    urg = float(max(1, cf)) / float(max(1, m.camp_food_by_day[m.season_days])) + (1.0 if low_food else 0.0)
    w_t = np.where(
        tv.ttype == TILE_CAMP,
        np.float32((float(cf) * plan.food_shadow + float(m.daily_action_recovery)) * urg * pw.camp_scale),
        w_t,
    )
    if not sim.has_konoha:
        kn_val = _konoha_marginal_value(sim)
        if kn_val > 0.0:
            per_kn = kn_val / float(max(1, m.konoha_required_count - sim.konoha_mask.bit_count()))
            w_t = np.where(tv.is_kn, tv.base_exp + np.float32(per_kn * pw.konoha_scale), w_t)
    if not sim.has_bagua and plan.target_bagua_bucket is not None:
        bg_save_f = _bagua_net_food_savings(sim, plan.avg_pos_ch)
        miss_bg = max(1, m.bagua_required_count - sim.bagua_mask.bit_count())
        bg_u = (bg_save_f * plan.food_shadow) / float(miss_bg)
        w_t = np.where(
            tv.is_bg,
            tv.base_exp + np.float32(bg_u * pw.bagua_scale / (1.0 + 0.15 * max(0.0, float(plan.bagua_ready_day - cur_day)))),
            w_t,
        )
    if trial_capped:
        w_t = np.where(tv.is_tr_buff, np.float32(0.0), w_t)
    all_unocc = (
        np.flip(np.frombuffer(bin(occ | (1 << m.num_tiles)).encode("ascii"), dtype=np.uint8))[: m.num_tiles]
        == ord("0")
    )
    w_t = np.where(all_unocc[tv.t_arr], w_t, np.float32(0.0))
    for k, ti in tv.tr_pos:
        w_t[k] = tv.base_exp[k] if ((tr_m >> ti) & 1) == 0 else np.float32(0.0)
    for k, grp, pv in tv.po_pos:
        w_t[k] = np.float32(pv) if ((sim.activated_portal_mask >> grp) & 1) == 0 else np.float32(0.0)
    if len(plan.pull_cache) > PERCENT_BASE * 2:
        plan.pull_cache.clear()
    plan.pull_cache[ck] = w_t
    return w_t


def _pull_map(sim: FastSim, plan: _MasterPlan, query_indices: set[int], trial_capped: bool = False) -> dict[int, float]:
    if not query_indices or plan.tvecs.t_arr.size == 0:
        return {i: 0.0 for i in query_indices}
    q_list = sorted(query_indices)
    w_t = _target_weights(sim, plan, trial_capped)
    vals = np.max(plan.inv_dist_plus_one[np.asarray(q_list, dtype=np.int32)] * w_t[None, :], axis=1)
    return {i: float(v) for i, v in zip(q_list, vals)}


def _recent_portal_targets(sim: FastSim, tid: int) -> set[int]:
    seen, t_tag = set(), f" T{tid} "
    for ln in reversed(sim.lines):
        if ln.startswith("Day") or ln == "END_DAY":
            break
        if t_tag in ln:
            if ln.startswith(("OCCUPY", "TRAIN", "TRADE", "BUY_LEVEL")):
                break
            if ln.startswith("TELEPORT"):
                seen.add(int(ln.split()[-1]))
    return seen


def _can_afford_resolve(
    sim: FastSim,
    dest_idx: int,
    food_after_move: int,
    can_pt: bool,
    ap_ok_one: bool,
    raw_ap: int,
    is_cap: bool,
    ch_tbl: tuple[int, ...],
) -> tuple[bool, bool]:
    m, bit, tt = sim.model, 1 << dest_idx, sim.model.tile_type[dest_idx]
    if tt == TILE_TRAINING:
        return not bool(sim.trained_mask & bit), False
    if tt == TILE_PORTAL or bool(sim.occupied_mask & bit):
        return False, False
    if (base_ap := m.ap_cost[dest_idx]) > 0 and not (ap_ok_one if base_ap == 1 else (ap_ok_one or raw_ap >= base_ap)):
        return False, False
    if tt == TILE_MERCHANT:
        if sim.traded_mask & bit:
            return False, False
        if sim.conquest_points >= m.merchant_price:
            return True, False
        return (True, True) if can_pt else (False, False)
    if tt == TILE_TRIAL and is_cap and m.trial_buff_id[dest_idx] is not None:
        return False, False
    return food_after_move >= ch_tbl[dest_idx], False


def _pre_score_resolve(
    sim: FastSim,
    plan: _MasterPlan,
    p_dest: float,
    team: FastTeam,
    dest_idx: int,
    move_food: int,
    used_scroll: bool,
    sb_front: bool,
    early_f: float,
    cur_scr_f: float,
    wm_opp: float,
    sup_opp: float,
    f_sh: float,
    exp_mult: float,
    has_bg: bool,
    has_kn: bool,
    has_wm: bool,
    has_sup: bool,
    other_wm: bool,
    ch_tbl: tuple[int, ...],
) -> float:
    m, pw, tt, wb = sim.model, plan.weights, sim.model.tile_type[dest_idx], sim.model.resolve_wm_bonus_exp[dest_idx]
    d_exp = float(m.resolve_base_exp[dest_idx] + (wb if has_wm else 0))
    ch_cost = 0 if tt in (TILE_TRAINING, TILE_MERCHANT) else ch_tbl[dest_idx]
    eff_f = f_sh * exp_mult
    score = (
        d_exp * exp_mult
        + float((m.camp_food_by_day[sim.day] if tt == TILE_CAMP else 0) - move_food - ch_cost) * eff_f
        + pw.tile_jitter[dest_idx]
        + 0.35 * p_dest
    )
    if has_wm and tt != TILE_WATCHTOWER:
        score -= wm_opp * exp_mult
    elif other_wm and float(wb) > max(wm_opp, plan.wm_charge_val * 0.5):
        score -= float(wb) * 2.0 + float(m.exp_per_level) * 2.0
    if has_sup and tt != TILE_WATCHTOWER:
        score -= sup_opp * exp_mult
    elif (
        not has_sup
        and tt not in (TILE_WATCHTOWER, TILE_PORTAL, TILE_TRAINING, TILE_MERCHANT)
        and float(
            sv := (
                (m.post_bagua_challenge_food[dest_idx] - m.both_discount_challenge_food[dest_idx])
                if has_bg
                else (m.base_challenge_food[dest_idx] - m.supply_challenge_food[dest_idx])
            )
        )
        * f_sh
        > max(sup_opp, plan.sup_charge_val)
        and any(
            ot.unlocked
            and ot.team_id != team.team_id
            and ot.has_buff(BUFF_KIND_SUPPLY)
            and m.component_id[ot.tile_idx] == m.component_id[dest_idx]
            for ot in sim.teams
        )
    ):
        score -= float(sv) * max(f_sh, plan.food_shadow) * 2.0

    if used_scroll and not m.grants_scroll[dest_idx] and not (sim.scrolls >= m.max_scrolls and sb_front) and sim.day + 1 < m.season_days:
        score -= cur_scr_f * eff_f
    if m.grants_scroll[dest_idx] and not used_scroll and sim.scrolls >= m.max_scrolls and sim.day < m.season_days:
        score -= early_f * eff_f

    if m.bagua_bit[dest_idx] and not has_bg:
        bg_save_f = _bagua_net_food_savings(sim, plan.avg_pos_ch)
        miss_bg = max(1, m.bagua_required_count - sim.bagua_mask.bit_count())
        completes_bg = (
            m.bagua_required_count > 0
            and (sim.bagua_mask | m.bagua_bit[dest_idx]).bit_count() >= m.bagua_required_count
        )
        if bg_save_f <= float(move_food + ch_cost) or plan.target_bagua_bucket is None:
            score -= float(m.exp_per_level)
        elif completes_bg:
            score += bg_save_f * eff_f * pw.bagua_scale / float(miss_bg) + float(m.exp_per_level)
        else:
            score += (bg_save_f * eff_f * 0.65 * pw.bagua_scale) / float(miss_bg)
    elif not ((plan.selected_mask >> dest_idx) & 1) and (plan.selected_mask & plan.pos_ch_mask & ~sim.occupied_mask) != 0:
        score -= float(m.exp_per_level) * 0.4

    if m.konoha_bit[dest_idx] and not has_kn:
        kn_val = _konoha_marginal_value(sim)
        if kn_val > 0.0:
            score += (kn_val / float(max(1, m.konoha_required_count - sim.konoha_mask.bit_count()))) * pw.konoha_scale

    if tt == TILE_CAMP:
        score += float(m.daily_action_recovery) * 2.0 * pw.camp_scale + (
            float(m.exp_per_level) * 1.5 if sim.food <= m.move_unoccupied_food * 2 or team.ap == 0 else 0.0
        )
    if tt == TILE_WATCHTOWER:
        spec = m.watchtower_by_idx[dest_idx]
        held_k = sum(1 for q in team.buff_queues if q)
        tw_v = (
            plan.wm_charge_val
            if spec.buff_kind == BUFF_KIND_WAR_MERIT
            else (plan.sup_charge_val if spec.buff_kind == BUFF_KIND_SUPPLY else float(m.exp_per_level) * 0.45 * exp_mult)
        )
        score += (float(spec.charges) * tw_v * 0.75 + float(held_k * m.daily_action_recovery)) * pw.tower_scale
        if spec.buff_kind == BUFF_KIND_SUPPLY:
            rc_f, id_f = _sup_reach_ideal(sim, plan.sup_table, dest_idx, spec.charges)
            score -= float(max(0, id_f - rc_f)) * max(f_sh, plan.food_shadow) * 2.0
    if tt == TILE_TRIAL and m.track_trial_buffs:
        score += float(max(0, m.max_trial_buffs_per_team - team.trial_count)) / float(max(1, m.max_trial_buffs_per_team))
    return score


def _next_team_unlock_exp(sim: FastSim) -> int | None:
    return next(
        (sim.model.exp_for_level(ulv) for tid_u, ulv in sim.model.team_unlock_levels if tid_u > 0 and sim.exp < sim.model.exp_for_level(ulv)),
        None,
    )


def _relay_portal_island(sim: FastSim, plan: _MasterPlan, tid: int) -> FastSim | None:
    ch, m, stepped = sim.clone(), sim.model, False
    for _ in range(len(m.portal_pairs)):
        t_cur, w_m = ch.teams[tid], ch.reachable_walk_moves(tid)
        is_cap = m.track_trial_buffs and t_cur.trial_count >= m.max_trial_buffs_per_team
        if (
            t_cur.ap < m.portal_action_cost
            or ch.can_resolve_current_tile(tid)
            or any(
                m.tile_type[d] != TILE_PORTAL
                and not (is_cap and m.tile_type[d] == TILE_TRIAL and m.trial_buff_id[d] is not None)
                for d in w_m
            )
        ):
            break
        rec = _recent_portal_targets(ch, tid)
        p_cands = [
            d
            for d in w_m
            if m.tile_type[d] == TILE_PORTAL
            and m.portal_partner_idx[d] >= 0
            and m.idx_to_tile[m.portal_partner_idx[d]] not in rec
        ]
        if not p_cands:
            break
        p_map = _pull_map(ch, plan, {m.portal_partner_idx[d] for d in p_cands}, is_cap)
        p_opts = [(p_map[m.portal_partner_idx[d]], d) for d in p_cands if p_map[m.portal_partner_idx[d]] > 0.0]
        if not p_opts or not (ch.step_walk(tid, max(p_opts)[1]) and ch.step_portal(tid)):
            break
        stepped = True
    return ch if stepped else None


def _apply_macro_spec(sim: FastSim, kind: str, tid: int, arg: int, need_pt: bool) -> FastSim | None:
    ch = sim.clone()
    if kind in ("res", "w_res", "s_res"):
        ok_mv = (
            True
            if kind == "res"
            else (ch.step_walk(tid, arg) if kind == "w_res" else ch.step_scroll(tid, arg))
        )
        if not ok_mv:
            return None
        if need_pt:
            ch.patrol()
        return ch if ch.resolve_current_tile(tid) else None
    if kind in ("port", "w_port", "s_port"):
        ok_p = (
            ch.step_portal(tid)
            if kind == "port"
            else ((ch.step_walk(tid, arg) and ch.step_portal(tid)) if kind == "w_port" else (ch.step_scroll(tid, arg) and ch.step_portal(tid)))
        )
        return ch if ok_p else None
    if kind == "buy":
        return ch if ch.buy_level(tid, arg) else None
    ch.select_team(tid)
    return ch if ch.claim_weekly(arg) else None


def _expand_macro_children(
    sim: FastSim, plan: _MasterPlan, branch_limit: int, deadline: float | None = None
) -> list[tuple[float, FastSim]]:
    m, f_sh, has_bg, has_kn = sim.model, _day_food_shadow(sim, plan), sim.has_bagua, sim.has_konoha
    wm_opp, sup_opp, _, _ = _eff_buff_costs(sim, plan)
    last_f, early_f = _scroll_tier_foods(sim, plan.comp_masks, plan.comp_hops)
    cur_scr_f = early_f if (sim.scrolls + (plan.sb_mask & ~sim.occupied_mask).bit_count()) >= 2 else last_f
    bk_cur = plan.buckets[plan.day_to_bucket[min(sim.day, m.season_days)]]
    exp_mult = min(2.2, 1.0 + bk_cur.marginal_food_per_exp * f_sh * plan.weights.prog_scale)
    specs: list[tuple[float, str, int, int, bool]] = []
    can_pt = False
    req_unlock = _next_team_unlock_exp(sim)
    over_time = deadline is not None and time.perf_counter() >= deadline

    if (
        sim.conquest_points < m.merchant_price
        and sim.occupied_count >= m.patrol_unlock_min_occupied
        and (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0)
    ):
        probe = sim.clone(copy_lines=False)
        can_pt = probe.patrol() and probe.conquest_points >= m.merchant_price

    any_zero_ap = (plan.zero_ap_mask & ~sim.occupied_mask) != 0 or (plan.zero_ap_mask & ~sim.trained_mask) != 0
    scr_opp = cur_scr_f * f_sh * exp_mult
    c_unocc = m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food
    q_base: set[int] = {t.tile_idx for t in sim.teams if t.unlocked}
    q_cap: set[int] = set()
    team_ctx = []

    for t in sim.teams:
        if not t.unlocked:
            continue
        tid, has_wm, has_sup = t.team_id, t.has_buff(BUFF_KIND_WAR_MERIT), t.has_buff(BUFF_KIND_SUPPLY)
        has_ap = t.ap > 0 or (m.swift_allows_zero_raw_ap and t.has_buff(BUFF_KIND_SWIFT))
        can_hop = t.ap >= m.portal_action_cost
        if not has_ap and not any_zero_ap and not (can_hop and bool(m.portal_pairs)) and not sim.can_resolve_current_tile(tid):
            continue
        is_cap = m.track_trial_buffs and t.trial_count >= m.max_trial_buffs_per_team
        can_res_any = has_ap or any_zero_ap
        ap_ok_one = (
            (t.ap + t.buff_remaining(BUFF_KIND_SWIFT) > 0)
            if (m.swift_allows_zero_raw_ap and t.has_buff(BUFF_KIND_SWIFT))
            else (t.ap >= 1)
        )
        ch_tbl = (
            (m.both_discount_challenge_food if has_sup else m.post_bagua_challenge_food)
            if has_bg
            else (m.supply_challenge_food if has_sup else m.base_challenge_food)
        )
        adj_w = (
            {
                nb: (c_unocc, "")
                for nb in m.adj_indices[t.tile_idx]
                if not ((sim.occupied_mask >> nb) & 1)
                and _can_afford_resolve(sim, nb, sim.food - c_unocc, can_pt, ap_ok_one, t.ap, is_cap, ch_tbl)[0]
            }
            if (over_time and has_bg and can_res_any and ((sim.occupied_mask >> t.tile_idx) & 1) and sim.food >= c_unocc)
            else {}
        )
        walk_map = adj_w if adj_w else sim.reachable_walk_moves(tid)
        w_ord = (
            (list(walk_map.keys()) if adj_w else canonicalize_leaf_order(m, sim.occupied_mask, walk_map.keys()))
            if can_res_any
            else [d for d in walk_map if m.tile_type[d] == TILE_PORTAL]
        )
        s_ord = (
            []
            if (sim.scrolls <= 0 or (over_time and (bool(adj_w) or sim.scrolls < m.max_scrolls)))
            else (
                canonicalize_leaf_order(m, sim.occupied_mask, sim.legal_flying_targets(tid))
                if can_res_any
                else [d for d in sim.legal_flying_targets(tid) if m.tile_type[d] == TILE_PORTAL]
            )
        )
        q_set = q_cap if is_cap else q_base
        q_set.add(t.tile_idx)
        if (ps := m.portal_partner_idx[t.tile_idx]) >= 0:
            q_set.add(ps)
        for d in (*w_ord, *s_ord):
            q_set.add(m.portal_partner_idx[d] if m.tile_type[d] == TILE_PORTAL and m.portal_partner_idx[d] >= 0 else d)
        team_ctx.append((t, tid, has_ap, can_hop, is_cap, has_wm, has_sup, ch_tbl, ap_ok_one, walk_map, w_ord, s_ord))

    p_base = _pull_map(sim, plan, q_base, False)
    p_cap = _pull_map(sim, plan, q_cap, True) if q_cap else p_base

    if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        rem_b = m.purchase_exp - sim.purchased_exp
        b_chunks = {
            rem_b,
            min(rem_b, PERCENT_BASE),
            *(
                min(rem_b, ((m.exp_for_level(ulv) - sim.exp + PERCENT_BASE - 1) // PERCENT_BASE) * PERCENT_BASE)
                for tid_u, ulv in m.team_unlock_levels
                if tid_u > 0 and sim.exp < m.exp_for_level(ulv)
            ),
        }
        for buy_amt in sorted(c for c in b_chunks if c > 0):
            unlocks_now = req_unlock is not None and sim.exp + buy_amt >= req_unlock
            multi_u = (
                buy_amt == rem_b
                and req_unlock is not None
                and sum(1 for tid_u, ulv in m.team_unlock_levels if tid_u > 0 and sim.exp < m.exp_for_level(ulv) <= sim.exp + buy_amt) >= 2
            )
            for t in (tm for tm in sim.teams if tm.unlocked):
                fwd_b = p_base[t.tile_idx] if t.tile_idx != m.start_idx else -float(m.move_unoccupied_food) * f_sh
                specs.append(
                    (
                        ((float(m.new_team_spawn_actions * m.daily_action_recovery) + fwd_b) if unlocks_now else (-float(m.exp_per_level) + float(buy_amt) / float(max(1, rem_b))))
                        - (float(m.daily_action_recovery) if multi_u else 0.0),
                        "buy",
                        t.team_id,
                        buy_amt,
                        False,
                    )
                )

    for amt in sorted(set(sim.weekly_pool)):
        unlocks_wk = req_unlock is not None and sim.exp + amt >= req_unlock
        for t in (tm for tm in sim.teams if tm.unlocked):
            fwd_w = p_base[t.tile_idx] if (t.tile_idx != m.start_idx or len(m.team_unlock_levels) <= 1) else -float(m.exp_per_level) * 0.5
            specs.append(
                (
                    (float(amt) + fwd_w) if unlocks_wk else (-float(m.exp_per_level) * 2.0 + float(amt) / float(max(1, PERCENT_BASE))),
                    "wk",
                    t.team_id,
                    amt,
                    False,
                )
            )

    for t, tid, has_ap, can_hop, is_cap, has_wm, has_sup, ch_tbl, ap_ok_one, walk_map, w_ord, s_ord in team_ctx:
        other_wm = not has_wm and any(
            ot.unlocked and ot.team_id != tid and ot.has_buff(BUFF_KIND_WAR_MERIT) and (ot.ap > 0 or sim.day < m.season_days)
            for ot in sim.teams
        )
        recent_p = _recent_portal_targets(sim, tid)
        p_map = p_cap if is_cap else p_base
        burn_p = (
            ((wm_opp * 1.5 if has_wm else 0.0) + (sup_opp * 1.5 if has_sup else 0.0) + (float(m.daily_action_recovery) if t.has_buff(BUFF_KIND_SWIFT) else 0.0))
            if m.portal_consumes_buff
            else 0.0
        )
        sb_front = any(m.grants_scroll[d] and not ((sim.occupied_mask >> d) & 1) for d in walk_map)
        p_here = p_map[t.tile_idx]
        local_work = sim.can_resolve_current_tile(tid) or any(
            m.tile_type[d] != TILE_PORTAL and not (is_cap and m.tile_type[d] == TILE_TRIAL and m.trial_buff_id[d] is not None)
            for d in walk_map
        )
        if sim.can_resolve_current_tile(tid):
            specs.append(
                (
                    _pre_score_resolve(
                        sim, plan, p_here, t, t.tile_idx, 0, False, sb_front, early_f, cur_scr_f, wm_opp, sup_opp, f_sh, exp_mult, has_bg, has_kn, has_wm, has_sup, other_wm, ch_tbl
                    ),
                    "res",
                    tid,
                    t.tile_idx,
                    False,
                )
            )
        if (p_self := m.portal_partner_idx[t.tile_idx]) >= 0 and can_hop:
            loop_p = float(m.exp_per_level) * 2.0 if (m.idx_to_tile[p_self] in recent_p or p_map[p_self] <= 0.0) else 0.0
            idle_p = float(m.exp_per_level) * 1.5 if (not local_work and has_ap and p_map[p_self] >= p_here - 0.5) else 0.0
            specs.append(((p_map[p_self] - p_here) + idle_p - burn_p - loop_p, "port", tid, p_self, False))
        for dest_idx in w_ord:
            w_cost = walk_map[dest_idx][0]
            if m.tile_type[dest_idx] == TILE_PORTAL:
                grp, partner = m.portal_group_idx[dest_idx], m.portal_partner_idx[dest_idx]
                if partner >= 0 and can_hop:
                    was_act = grp >= 0 and bool((sim.activated_portal_mask >> grp) & 1)
                    loop_p = float(m.exp_per_level) * 2.0 if (m.idx_to_tile[partner] in recent_p or p_map[partner] <= 0.0) else 0.0
                    idle_wp = float(m.exp_per_level) * 1.5 if (not local_work and has_ap and p_map[partner] >= p_here - 0.5) else 0.0
                    act_b = (
                        float(m.move_unoccupied_food) * f_sh * (2.0 if ((plan.active_portal_mask >> grp) & 1) else 0.5)
                        if not was_act
                        else idle_wp
                    )
                    specs.append(((p_map[partner] - p_here) * 0.5 + act_b - float(w_cost) * f_sh - burn_p - loop_p, "w_port", tid, dest_idx, False))
            else:
                ok_res, need_pt = _can_afford_resolve(sim, dest_idx, sim.food - w_cost, can_pt, ap_ok_one, t.ap, is_cap, ch_tbl)
                if ok_res:
                    specs.append(
                        (
                            _pre_score_resolve(
                                sim, plan, p_map[dest_idx], t, dest_idx, w_cost, False, sb_front, early_f, cur_scr_f, wm_opp, sup_opp, f_sh, exp_mult, has_bg, has_kn, has_wm, has_sup, other_wm, ch_tbl
                            ),
                            "w_res",
                            tid,
                            dest_idx,
                            need_pt,
                        )
                    )
        for dest_idx in s_ord:
            if m.tile_type[dest_idx] == TILE_PORTAL:
                if (partner := m.portal_partner_idx[dest_idx]) >= 0 and can_hop:
                    loop_p = float(m.exp_per_level) * 2.0 if (m.idx_to_tile[partner] in recent_p or p_map[partner] <= 0.0) else 0.0
                    idle_sp = (float(m.exp_per_level) if (not local_work and has_ap and p_map[partner] > p_here + 2.0) else 0.0) - scr_opp
                    specs.append(((p_map[partner] - p_here) * 0.5 + idle_sp - burn_p - loop_p, "s_port", tid, dest_idx, False))
            else:
                ok_res, need_pt = _can_afford_resolve(sim, dest_idx, sim.food, can_pt, ap_ok_one, t.ap, is_cap, ch_tbl)
                if ok_res:
                    specs.append(
                        (
                            _pre_score_resolve(
                                sim, plan, p_map[dest_idx], t, dest_idx, 0, True, sb_front, early_f, cur_scr_f, wm_opp, sup_opp, f_sh, exp_mult, has_bg, has_kn, has_wm, has_sup, other_wm, ch_tbl
                            ),
                            "s_res",
                            tid,
                            dest_idx,
                            need_pt,
                        )
                    )

    specs.sort(key=lambda item: item[0], reverse=True)
    out, deferred = [], []
    for sc, kind, tid, arg, need_pt in specs:
        if (ch := _apply_macro_spec(sim, kind, tid, arg, need_pt)) is not None:
            rel = (
                _relay_portal_island(ch, plan, tid)
                if (
                    kind in ("port", "w_port", "s_port")
                    and not ch.can_resolve_current_tile(tid)
                    and all(
                        (((ch.occupied_mask | ch.trained_mask | ch.traded_mask) >> nb) & 1) or m.tile_type[nb] == TILE_PORTAL
                        for nb in m.adj_indices[ch.teams[tid].tile_idx]
                    )
                )
                else None
            )
            if rel is not None:
                out.append((sc, rel))
                deferred.append((sc - float(m.exp_per_level), ch))
            else:
                out.append((sc, ch))
            if len(out) >= branch_limit:
                break
    if len(out) < branch_limit and deferred:
        out.extend(deferred[: branch_limit - len(out)])
    return out


def _best_forward_team(sim: FastSim, p_map: dict[int, float]) -> int:
    return max(
        (t for t in sim.teams if t.unlocked),
        key=lambda t: p_map.get(t.tile_idx, 0.0) + float(sim.model.hex_dist[sim.model.start_idx, t.tile_idx]),
        default=sim.teams[0],
    ).team_id


def _minimal_threshold_subset(pool: tuple[int, ...], target_delta: int) -> list[int] | None:
    if target_delta <= 0 or sum(pool) < target_delta:
        return None
    best_sub, best_sum, dp = None, sum(pool) + 1, {0: []}
    for amt in sorted(pool, reverse=True):
        for s_prev, chosen in list(dp.items()):
            s_new, cand = s_prev + amt, chosen + [amt]
            if s_new >= target_delta:
                if s_new < best_sum or (s_new == best_sum and (best_sub is None or len(cand) < len(best_sub))):
                    best_sum, best_sub = s_new, cand
            elif s_new not in dp or len(cand) < len(dp[s_new]):
                dp[s_new] = cand
    return best_sub


def _finalize_day_states(sim: FastSim, plan: _MasterPlan) -> list[FastSim]:
    m = sim.model
    p_map = _pull_map(sim, plan, {t.tile_idx for t in sim.teams if t.unlocked}, False)
    base = sim.clone()
    if base.day == 1 and base.purchased_exp < m.purchase_exp:
        rem = m.purchase_exp - base.purchased_exp
        if not base.buy_level(_best_forward_team(base, p_map), rem):
            for t in base.teams:
                if t.unlocked and base.buy_level(t.team_id, rem):
                    break
    variants: list[FastSim] = []
    if ((base.day >= m.season_days) or ((base.day + 1) in m.weekly_refresh_days)) and base.weekly_pool:
        flushed = base.clone()
        if _next_team_unlock_exp(flushed) is not None:
            flushed.select_team(_best_forward_team(flushed, p_map))
        for amt in list(flushed.weekly_pool):
            flushed.claim_weekly(amt)
        variants.append(flushed)
    elif base.weekly_pool:
        claimed, top_lv = base.clone(), len(m.daily_food_by_level) - 1
        while claimed.weekly_pool:
            cur_df, cur_pc = m.daily_food_for_level(claimed.level), m.patrol_count_for_level(claimed.level)
            max_lv = min(top_lv, m.level_for_exp(claimed.exp + sum(claimed.weekly_pool)))
            next_lv = next(
                (
                    lv
                    for lv in range(claimed.level + 1, max_lv + 1)
                    if m.daily_food_for_level(lv) > cur_df
                    or (claimed.daily_patrol_flags > 0 and m.patrol_count_for_level(lv) > cur_pc)
                ),
                None,
            )
            if not (sub := (None if next_lv is None else _minimal_threshold_subset(claimed.weekly_pool, m.exp_for_level(next_lv) - claimed.exp))):
                break
            if _next_team_unlock_exp(claimed) is not None:
                claimed.select_team(_best_forward_team(claimed, p_map))
            for amt in sub:
                claimed.claim_weekly(amt)
        variants.append(claimed)
        if len(claimed.weekly_pool) != len(base.weekly_pool):
            variants.append(base)
    else:
        variants.append(base)
    for st in variants:
        if st.daily_patrol_flags > 0:
            st.patrol()
        st.end_day()
    return variants


def _state_beam_key(sim: FastSim, plan: _MasterPlan, *, closing_today: bool = False) -> tuple[float, int, int, int]:
    m, tot_e = sim.model, sim.pure_exp + (sum(sim.weekly_pool) if not sim.season_over else 0)
    if sim.season_over or (closing_today and sim.day >= m.season_days):
        return (float(tot_e), tot_e, sim.food, -sim.total_otm)
    f_sh = _day_food_shadow(sim, plan)
    bk = plan.buckets[plan.day_to_bucket[min(sim.day, m.season_days)]]
    exp_mult = min(2.2, 1.0 + bk.marginal_food_per_exp * f_sh * plan.weights.prog_scale)
    eff_f = f_sh * exp_mult

    _, _, eff_wm, _ = _eff_buff_costs(sim, plan)
    uncap_wm = sum(
        m.watchtower_by_idx[w].charges
        for w in m.watchtower_indices
        if not ((sim.occupied_mask >> w) & 1) and m.watchtower_by_idx[w].buff_kind == BUFF_KIND_WAR_MERIT
    )
    need_wm = eff_wm + uncap_wm
    wm_sum_top = 0
    if need_wm > 0:
        taken_w = 0
        for bon, u, is_tr in plan.wm_table:
            if not (((sim.trained_mask if is_tr else sim.occupied_mask) >> u) & 1):
                wm_sum_top += bon
                taken_w += 1
                if taken_w >= need_wm:
                    break
    tot_wm_v = float(wm_sum_top) * 0.88

    sup_v = sum(
        float(_sup_reach_ideal(sim, plan.sup_table, w, wt.charges, False)[1]) * eff_f * 0.5
        for w in m.watchtower_indices
        if not ((sim.occupied_mask >> w) & 1) and (wt := m.watchtower_by_idx[w]).buff_kind == BUFF_KIND_SUPPLY
    )
    for t in sim.teams:
        if t.unlocked and (qs := t.buff_remaining(BUFF_KIND_SUPPLY)) > 0:
            rc_f, id_f = _sup_reach_ideal(sim, plan.sup_table, t.tile_idx, qs)
            sup_v += float(rc_f * 0.88 - max(0, id_f - rc_f)) * eff_f

    eff_scr = min(
        max(0, m.season_days - sim.day) + 1,
        min(m.max_scrolls, sim.scrolls) + (plan.sb_mask & ~sim.occupied_mask).bit_count(),
    )
    last_f, early_f = _scroll_tier_foods(sim, plan.comp_masks, plan.comp_hops)
    scr_v = ((last_f if eff_scr >= 1 else 0.0) + float(max(0, eff_scr - 1)) * early_f) * eff_f

    # Do NOT reward hoarding raw AP or unspent Swift charges over expanding today!
    ap_cap = max(0, m.max_action_storage - m.daily_action_recovery)
    ap_tie = sum(min(t.ap, ap_cap) if closing_today else t.ap for t in sim.teams if t.unlocked)
    ap_overflow_pen = (
        sum(max(0, t.ap - ap_cap) for t in sim.teams if t.unlocked) * 4.0
        if (closing_today and sim.food >= m.move_unoccupied_food * 2 and _next_team_unlock_exp(sim) is not None)
        else 0.0
    )
    bagua_prog = 0.0
    if sim.has_bagua:
        bagua_prog = _bagua_net_food_savings(FastSim(m), plan.avg_pos_ch) * f_sh * 0.15
    elif m.bagua_required_count > 0:
        bagua_prog = (
            _bagua_net_food_savings(sim, plan.avg_pos_ch)
            * eff_f
            * 0.55
            * (float(sim.bagua_mask.bit_count()) / float(m.bagua_required_count))
        )

    done = sim.occupied_mask | sim.traded_mask
    rem_m = sum(1 for idx in m.merchant_indices if not ((done >> idx) & 1))
    cp_cap = float(rem_m * m.merchant_price)
    cp_v = (
        min(float(sim.conquest_points), cp_cap)
        * (30.0 - float(m.bagua_move_unoccupied_food if sim.has_bagua else m.move_unoccupied_food) * f_sh)
        / float(max(1, m.merchant_price))
        * 0.5
        if cp_cap > 0.0
        else 0.0
    )
    wk_hold = float(sum(sim.weekly_pool)) / float(PERCENT_BASE * PERCENT_BASE)
    val = (
        float(tot_e) * exp_mult
        + float(sim.food) * eff_f * 0.42
        + tot_wm_v
        + sup_v
        + scr_v
        + bagua_prog
        + max(0.0, cp_v)
        + float(ap_tie) * 0.02
        - ap_overflow_pen
        + wk_hold
        - float(sim.total_otm) * (1.0 / float(PERCENT_BASE * PERCENT_BASE))
    )
    return (val, tot_e, sim.food, -sim.total_otm)


def _board_dedup_sig(sim: FastSim) -> tuple:
    return (
        sim.occupied_mask,
        sim.trained_mask,
        sim.traded_mask,
        sim.activated_portal_mask,
        sim.purchased_exp,
        sim.scrolls,
        sim.model.daily_food_for_level(sim.level),
        sim.model.patrol_count_for_level(sim.level),
        tuple(
            (
                t.unlocked,
                t.tile_idx if t.unlocked else -1,
                t.ap if t.unlocked else 0,
                t.trial_count if sim.model.track_trial_buffs else 0,
                t.buff_signature(),
            )
            for t in sim.teams
        ),
    )


def _stratify_top(items: list, limit: int, sim_fn) -> list:
    if len(items) <= limit:
        return list(items)
    cnts: dict[tuple, int] = {}
    ranked = []
    for i, it in enumerate(items):
        k = _board_dedup_sig(sim_fn(it))
        c = cnts.get(k, 0) + 1
        cnts[k] = c
        ranked.append((c, i, it))
    return [it for _, _, it in sorted(ranked)[:limit]]


def _progress_rank(sim: FastSim, plan: _MasterPlan | None = None) -> int:
    live_t = (
        sum(
            1
            for t in sim.teams
            if t.unlocked and (plan.comp_masks[sim.model.component_id[t.tile_idx]] & ~sim.occupied_mask) != 0
        )
        if plan is not None
        else 0
    )
    return (
        sim.occupied_count
        + sim.trained_mask.bit_count()
        + sim.traded_mask.bit_count()
        + sim.activated_portal_mask.bit_count()
        + sim.purchased_exp
        + sim.weekly_claimed_total
        + live_t
    )


def expand_macro_actions(sim: FastSim, budget: SearchBudget, plan: _MasterPlan | None = None) -> list[FastSim]:
    """Expand all soft-scored intra-day and end-of-day macro children up to budget capacity."""
    if sim.season_over:
        return []
    m, unit_pct = sim.model, 1.0 / float(PERCENT_BASE)
    ck = (id(m), m.season_days, int(budget.master_time_buckets))
    if plan is None and (plan := _DEFAULT_PLAN_CACHE.get(ck)) is None:
        buckets, day_to_b = _build_time_buckets(m, budget.master_time_buckets)
        graph = _build_voronoi_graph(m)
        plan = _solve_master_milp(
            m,
            graph,
            buckets,
            day_to_b,
            _sample_profile_weights(m, graph, _make_rng(0, 0, 1, 0), shard_index=0, profile_idx=0),
            min(0.25, max(unit_pct, budget.master_milp_seconds)),
        )
        _DEFAULT_PLAN_CACHE[ck] = plan
    limit = max(1, int(budget.master_beam_width) * int(budget.max_revisit_copies_per_tile) * int(budget.master_time_buckets))
    return [ch for _, ch in _expand_macro_children(sim, plan, limit)] + [
        st for st in _finalize_day_states(sim, plan) if st.day > sim.day or st.season_over
    ]


def _decode_plan_beam(
    model: SeasonModel, plan: _MasterPlan, budget: SearchBudget, tag: str, deadline: float
) -> RouteCandidate:
    beam_w = max(1, int(budget.master_beam_width))
    micro_w = max(1, (beam_w + 1) // 2)
    branch_w = max(1, ((beam_w + 1) // 2 + 1) // 2)
    unit_pct = 1.0 / float(PERCENT_BASE)
    root = FastSim(model)
    day_beam: list[FastSim] = []
    if model.purchase_exp > 0:
        bought = root.clone()
        bought.buy_level(0, model.purchase_exp)
        day_beam.append(bought)
        if beam_w >= 2:
            day_beam.append(root)
    else:
        day_beam.append(root)

    for _ in range(model.season_days):
        if not day_beam or day_beam[0].season_over:
            break
        if time.perf_counter() >= deadline:
            day_beam, beam_w, micro_w, branch_w = [day_beam[0]], 1, 1, min(branch_w, 2)
        active = list(day_beam[:micro_w])
        finished_today = list(day_beam[micro_w:])
        intra_dom = DominanceTable(budget)
        stall = 0
        for st in active:
            intra_dom.is_dominated_or_insert(st)
        for _ in range(max(2, model.num_tiles * 2)):
            if not active:
                break
            if micro_w > 1 and time.perf_counter() >= deadline:
                active, beam_w, micro_w, branch_w = [active[0]], 1, 1, min(branch_w, 2)
            finished_today.extend(active)
            has_any_ap = any(t.ap > 0 or t.has_buff(BUFF_KIND_SWIFT) for t in active[0].teams if t.unlocked)
            stall_lim = (
                (2 if has_any_ap else 1)
                if time.perf_counter() >= deadline
                else (int(budget.max_revisit_copies_per_tile) + (active[0].activated_portal_mask.bit_count() * 2 if has_any_ap else 0))
            )
            if stall >= stall_lim:
                break
            next_active = []
            for st in active:
                p0 = _progress_rank(st, plan)
                for sc, ch in _expand_macro_children(st, plan, branch_w, deadline):
                    if not intra_dom.is_dominated_or_insert(ch):
                        next_active.append((_state_beam_key(ch, plan)[0] + sc * unit_pct, ch, _progress_rank(ch, plan) > p0))
                if micro_w > 1 and time.perf_counter() >= deadline and next_active:
                    beam_w, micro_w, branch_w = 1, 1, min(branch_w, 2)
                    break
            if not next_active:
                break
            next_active.sort(key=lambda item: (item[0], item[1].pure_exp, item[1].food, -item[1].total_otm), reverse=True)
            kept = _stratify_top(next_active, micro_w, lambda it: it[1])
            active = [item[1] for item in kept]
            stall = 0 if any(item[2] for item in kept) else stall + 1
        finished_today.sort(key=lambda s: _state_beam_key(s, plan, closing_today=True), reverse=True)
        day_dom = DominanceTable(budget)
        next_day_states: list[FastSim] = []
        for st in finished_today[: max(beam_w, micro_w * 2)]:
            for rolled in _finalize_day_states(st, plan):
                if not day_dom.is_dominated_or_insert(rolled):
                    next_day_states.append(rolled)
        next_day_states.sort(key=lambda s: _state_beam_key(s, plan), reverse=True)
        dedup_day = _stratify_top(next_day_states, beam_w, lambda s: s)
        day_beam = dedup_day if dedup_day else [finished_today[0].close_season()]
    return max((st.clone().close_season().to_candidate(tag=tag) for st in day_beam), key=lambda cand: cand.rank_key)


def generate_initial_portfolio(
    model: SeasonModel,
    budget: SearchBudget,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
    seed: int = 0,
) -> list[RouteCandidate]:
    """Generate a diversified, 100% legal initial route portfolio via MILP + `FastSim` beam."""
    t_start = time.perf_counter()
    portfolio_target = max(1, int(budget.master_portfolio_size))
    safe_shards = max(1, int(shard_count))
    safe_idx = int(shard_index) % safe_shards
    unit_pct = 1.0 / float(PERCENT_BASE)
    buckets, day_to_b = _build_time_buckets(model, budget.master_time_buckets)
    graph = _build_voronoi_graph(model)
    deadline = t_start + budget.total_seconds * 0.5
    seen_sigs: set[tuple[int, int, int, int]] = set()
    portfolio: list[RouteCandidate] = []
    for prof_i in range(portfolio_target):
        now = time.perf_counter()
        if prof_i > 0 and now >= deadline:
            break
        milp_share = (
            budget.master_milp_seconds * 0.5
            if (prof_i == 0 and portfolio_target > 1)
            else (budget.master_milp_seconds / float(portfolio_target))
        )
        weights = _sample_profile_weights(
            model, graph, _make_rng(seed, safe_idx, safe_shards, prof_i), shard_index=safe_idx, profile_idx=prof_i
        )
        plan = _solve_master_milp(
            model,
            graph,
            buckets,
            day_to_b,
            weights,
            min(0.18 if budget.total_seconds <= 5.0 else milp_share, max(unit_pct, (deadline - now) * 0.35)),
        )
        cand = _decode_plan_beam(model, plan, budget, tag=f"master_s{safe_idx}_p{prof_i}", deadline=deadline)
        sig = (cand.pure_exp, cand.food_left, cand.total_otm, cand.occupied_count)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            portfolio.append(cand)
    portfolio.sort(key=lambda c: c.rank_key, reverse=True)
    return portfolio


__all__ = ["compute_fractional_food_shadow", "expand_macro_actions", "generate_initial_portfolio"]
