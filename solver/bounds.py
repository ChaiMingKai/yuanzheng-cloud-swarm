"""Lossless dual upper bounds, exact Pareto state dominance, and twin-leaf symmetry breaking."""
from __future__ import annotations
from bisect import bisect_right
from collections import OrderedDict
from functools import reduce
from itertools import accumulate
import operator
from typing import Any, Iterable, NamedTuple
import weakref

from solver import (
    BUFF_KIND_SUPPLY, BUFF_KIND_SWIFT, BUFF_KIND_WAR_MERIT, PERCENT_BASE,
    TILE_CAMP, TILE_MERCHANT, TILE_PORTAL, TILE_TRAINING, TILE_TRIAL, SearchBudget, SeasonModel,
)
from solver.fast_sim import FastSim


class _TileBucket(NamedTuple):
    mask: int; base_exp: int; wm_bonus: int; ap_cost: int; base_ch: int; bagua_ch: int; supply_ch: int; both_ch: int
    is_training: bool; is_merchant: bool; is_buff_trial: bool; is_portal_ep: bool

    def ch_bounds(self, use_bagua: bool) -> tuple[int, int]:
        c0 = min(self.base_ch, self.bagua_ch) if use_bagua else self.base_ch
        return c0, (min(c0, self.supply_ch, self.both_ch) if use_bagua else min(c0, self.supply_ch))

class _ModelBoundCache(NamedTuple):
    all_tiles_mask: int; portal_comp_of: tuple[int, ...]; portal_comp_masks: tuple[int, ...]
    max_daily_food_up_to_lv: tuple[int, ...]; max_patrol_cnt_up_to_lv: tuple[int, ...]; patrol_buckets: tuple[tuple[int, int], ...]
    refresh_prefix: tuple[int, ...]; fresh_weekly_total: int; camp_suffix_max: tuple[int, ...]; scroll_boss_mask: int
    camp_mask: int; portal_ep_mask: int; exp_buckets: tuple[_TileBucket, ...]; non_exp_pos_ch_indices: tuple[int, ...]
    adj_bitmask: tuple[int, ...]; leaf_static_sig: tuple[tuple[Any, ...], ...]; has_any_static_twin: bool
    all_patrol_base_by_cnt: tuple[int, ...]

_MODEL_CACHE: dict[int, tuple[weakref.ReferenceType[SeasonModel], _ModelBoundCache]] = {}

def _tile_ch_bounds(m: SeasonModel, idx: int, use_bagua: bool) -> tuple[int, int]:
    c0 = min(m.base_challenge_food[idx], m.post_bagua_challenge_food[idx]) if use_bagua else m.base_challenge_food[idx]
    return c0, (min(c0, m.supply_challenge_food[idx], m.both_discount_challenge_food[idx]) if use_bagua else min(c0, m.supply_challenge_food[idx]))


def _get_model_cache(m: SeasonModel) -> _ModelBoundCache:
    key = id(m)
    if (entry := _MODEL_CACHE.get(key)) is not None and entry[0]() is m:
        return entry[1]
    n, all_mask, unreach = m.num_tiles, (1 << m.num_tiles) - 1, m.unreachable_hops
    comp_of, comp_masks, pdist = [-1] * n, [], m.portal_dist
    for s in range(n):
        if comp_of[s] < 0:
            cid, cmask, row = len(comp_masks), 0, pdist[s]
            for v in range(n):
                if int(row[v]) < unreach:
                    comp_of[v], cmask = cid, cmask | (1 << v)
            comp_masks.append(cmask)
    p_masks, p_pts = {}, {}
    for idx in range(n):
        if (pts := m.patrol_points[idx]) > 0 and m.tile_type[idx] != TILE_PORTAL:
            lv = m.tile_level[idx]
            p_masks[lv], p_pts[lv] = p_masks.get(lv, 0) | (1 << idx), pts
    s_days, camp_suf = m.season_days, [0] * (m.season_days + 2)
    ref_pref = [0, *accumulate(1 if dy in m.weekly_refresh_days else 0 for dy in range(1, s_days + 1))]
    for dy in range(s_days, 0, -1):
        camp_suf[dy] = max(m.camp_food_by_day[dy], camp_suf[dy + 1])
    scroll_boss_mask = camp_mask = portal_ep_mask = 0
    bucket_masks: dict[tuple[Any, ...], int] = {}
    non_exp_ch, adj_bmask, leaf_sigs, orn_set = [], [], [], frozenset(m.ornament_indices)
    for u in range(n):
        bit, tt, is_pep = 1 << u, m.tile_type[u], m.portal_group_idx[u] >= 0
        scroll_boss_mask, camp_mask, portal_ep_mask = scroll_boss_mask | (bit if m.grants_scroll[u] else 0), camp_mask | (bit if tt == TILE_CAMP else 0), portal_ep_mask | (bit if is_pep else 0)
        adj_bmask.append(reduce(operator.or_, (1 << nb for nb in m.adj_indices[u]), 0))
        wt = m.watchtower_by_idx.get(u)
        leaf_sigs.append((tt, m.tile_level[u], m.ap_cost[u], m.base_challenge_food[u], m.post_bagua_challenge_food[u], m.supply_challenge_food[u], m.both_discount_challenge_food[u], m.occupy_base_exp[u], m.resolve_base_exp[u], m.resolve_wm_bonus_exp[u], m.patrol_points[u], m.badge_id[u], m.trial_buff_id[u], m.grants_scroll[u], u in orn_set, (wt.buff_kind, wt.charges) if wt is not None else None))
        if (res_exp := (0 if tt == TILE_PORTAL else m.resolve_base_exp[u])) > 0:
            is_tr, is_mr, is_bt = tt == TILE_TRAINING, tt == TILE_MERCHANT, (tt == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[u] is not None)
            bkey = (res_exp, m.resolve_wm_bonus_exp[u], 0 if is_tr else m.ap_cost[u], 0 if is_tr else m.base_challenge_food[u], 0 if is_tr else m.post_bagua_challenge_food[u], 0 if is_tr else m.supply_challenge_food[u], 0 if is_tr else m.both_discount_challenge_food[u], is_tr, is_mr, is_bt, is_pep)
            bucket_masks[bkey] = bucket_masks.get(bkey, 0) | bit
        elif tt != TILE_PORTAL and m.base_challenge_food[u] > 0:
            non_exp_ch.append(u)
    patrol_buckets = tuple((p_masks[lv], p_pts[lv]) for lv in sorted(p_masks, reverse=True))
    max_patrol_cnt_up_to_lv = tuple(accumulate(m.patrol_count_by_level, max))
    max_pc = max_patrol_cnt_up_to_lv[-1] if max_patrol_cnt_up_to_lv else 0
    all_p_base = [0] * (max_pc + 1)
    for pc in range(1, max_pc + 1):
        rem_p, base_p = pc, 0
        for lv_m, pts_p in patrol_buckets:
            if rem_p <= 0:
                break
            take_p = min(lv_m.bit_count(), rem_p)
            base_p += take_p * pts_p
            rem_p -= take_p
        all_p_base[pc] = base_p
    seen_static_twins: set[tuple[int, tuple[Any, ...]]] = set()
    has_static_twin = False
    for u in range(n):
        if m.portal_partner_idx[u] < 0:
            sk = (adj_bmask[u], leaf_sigs[u])
            if sk in seen_static_twins:
                has_static_twin = True
                break
            seen_static_twins.add(sk)
    built = _ModelBoundCache(all_mask, tuple(comp_of), tuple(comp_masks), tuple(accumulate(m.daily_food_by_level, max)), max_patrol_cnt_up_to_lv, patrol_buckets, tuple(ref_pref), sum(m.weekly_fresh_pool), tuple(camp_suf), scroll_boss_mask, camp_mask, portal_ep_mask, tuple(_TileBucket(m_val, *bk) for bk, m_val in bucket_masks.items()), tuple(non_exp_ch), tuple(adj_bmask), tuple(leaf_sigs), has_static_twin, tuple(all_p_base))
    try:
        _MODEL_CACHE[key] = (weakref.ref(m, lambda _r, k=key: _MODEL_CACHE.pop(k, None)), built)
    except TypeError:
        pass
    return built


def _build_prefix_knapsack(items: list[tuple[int, int, int]]) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    free_val = sum(val * cnt for val, w, cnt in items if val > 0 and cnt > 0 and w <= 0)
    weighted = sorted(((val / w, val, w, cnt) for val, w, cnt in items if val > 0 and cnt > 0 and w > 0), reverse=True)
    cum_w = [0, *accumulate(w * cnt for _, _, w, cnt in weighted)]
    cum_v = [free_val, *accumulate((val * cnt for _, val, _, cnt in weighted), initial=free_val)][1:]
    return cum_w, cum_v, [(val, w) for _, val, w, _ in weighted]

def _query_prefix_knapsack(cum_w: list[int], cum_v: list[int], vw: list[tuple[int, int]], budget_w: int) -> int:
    if budget_w <= 0 or budget_w >= cum_w[-1]:
        return cum_v[0] if budget_w <= 0 else cum_v[-1]
    val, w = vw[idx := bisect_right(cum_w, budget_w) - 1]
    return cum_v[idx] + (val * (budget_w - cum_w[idx])) // w

def _kth_largest_counted(pairs: list[tuple[int, int]], k_skip: int) -> int:
    rem = k_skip
    for val, cnt in (sorted(pairs, reverse=True) if rem >= 0 else ()):
        if val <= 0 or rem < cnt:
            return max(0, val) if rem < cnt else 0
        rem -= cnt
    return 0

def _top_k_sum_counted(pairs: list[tuple[int, int]], k_take: int) -> int:
    rem, total = k_take, 0
    for val, cnt in sorted(pairs, reverse=True):
        if val <= 0 or rem <= 0:
            break
        total, rem = total + val * (take := min(cnt, rem)), rem - take
    return total

def _build_patrol_reward_by_cnt(cache: _ModelBoundCache, m: SeasonModel, elig_mask: int, has_konoha: bool) -> tuple[int, ...]:
    kon_pct = m.konoha_patrol_bonus_percent if has_konoha else 0
    if elig_mask == cache.all_tiles_mask:
        if kon_pct == 0:
            return cache.all_patrol_base_by_cnt
        return tuple(b + (b * kon_pct) // PERCENT_BASE if b > 0 else 0 for b in cache.all_patrol_base_by_cnt)
    max_pc = cache.max_patrol_cnt_up_to_lv[-1] if cache.max_patrol_cnt_up_to_lv else 0
    bucket_cnts = [((elig_mask & lv_mask).bit_count(), pts) for lv_mask, pts in cache.patrol_buckets]
    out = [0] * (max_pc + 1)
    for pc in range(1, max_pc + 1):
        rem, base = pc, 0
        for cnt, pts in bucket_cnts:
            if rem <= 0:
                break
            if cnt > 0:
                take = cnt if cnt < rem else rem
                base += take * pts
                rem -= take
        out[pc] = base + (base * kon_pct) // PERCENT_BASE if (kon_pct > 0 and base > 0) else base
    return tuple(out)


def _max_patrol_reward(cache: _ModelBoundCache, m: SeasonModel, elig_mask: int, lv: int, has_konoha: bool) -> int:
    rem, base = cache.max_patrol_cnt_up_to_lv[max(1, min(lv, len(cache.max_patrol_cnt_up_to_lv) - 1))], 0
    for lv_mask, pts in cache.patrol_buckets:
        if rem <= 0:
            break
        base, rem = base + (take := min((elig_mask & lv_mask).bit_count(), rem)) * pts, rem - take
    return base + (base * m.konoha_patrol_bonus_percent) // PERCENT_BASE if (has_konoha and base > 0) else base


def _eval_dual_knapsack(rows: list[tuple[int, int, int, int, bool, bool]], weights: list[int],
                        cap_w: int, ap_avail: int, wm_charges: int, merch_cap: int, trial_cap: int, passes: int) -> int:
    if cap_w < 0 or not rows:
        return 0
    total_cnt = sum(cnt for _, _, _, cnt, _, _ in rows)
    wm_cands = [0, b_th * PERCENT_BASE] if 0 < wm_charges < total_cnt and (b_th := _kth_largest_counted([(b_v, cnt) for _, b_v, _, cnt, _, _ in rows], wm_charges)) > 0 else [0]
    merch_tot, trial_tot = sum(cnt for _, _, _, cnt, is_m, _ in rows if is_m), sum(cnt for _, _, _, cnt, _, is_t in rows if is_t)
    best_ub: int | None = None
    for mu in wm_cands:
        nm_list = [0, th_m] if merch_tot > merch_cap and (th_m := _kth_largest_counted([(e_v * PERCENT_BASE + max(0, b_v * PERCENT_BASE - mu), cnt) for e_v, b_v, _, cnt, is_m, _ in rows if is_m], merch_cap)) > 0 else [0]
        nt_list = [0, th_t] if trial_tot > trial_cap and (th_t := _kth_largest_counted([(e_v * PERCENT_BASE + max(0, b_v * PERCENT_BASE - mu), cnt) for e_v, b_v, _, cnt, _, is_t in rows if is_t], trial_cap)) > 0 else [0]
        for nm in nm_list:
            for nt in nt_list:
                base_const = mu * wm_charges + nm * merch_cap + nt * trial_cap
                adj_vals = [e_v * PERCENT_BASE + max(0, b_v * PERCENT_BASE - mu) - (nm if is_m else 0) - (nt if is_t else 0) for e_v, b_v, _, _, is_m, is_t in rows]

                def eval_lam(lam: int) -> tuple[int, float]:
                    val_sum, ap_used, weighted_lam = base_const + lam * ap_avail, 0.0, []
                    for adj_v, (_, _, ap_c, cnt, _, _), w in zip(adj_vals, rows, weights):
                        if (v := adj_v - lam * ap_c) > 0:
                            if w <= 0:
                                val_sum, ap_used = val_sum + v * cnt, ap_used + float(ap_c * cnt)
                            else:
                                weighted_lam.append((v / w, v, w, cnt, ap_c))
                    rem = cap_w
                    for _, v, w, cnt, ap_c in sorted(weighted_lam, reverse=True):
                        if rem <= 0:
                            break
                        if rem >= (tot_w := w * cnt):
                            val_sum, ap_used, rem = val_sum + v * cnt, ap_used + float(ap_c * cnt), rem - tot_w
                        else:
                            val_sum, ap_used = val_sum + (v * rem) // w, ap_used + ap_c * (rem / w); break
                    return val_sum // PERCENT_BASE, ap_used

                ub0, ap0 = eval_lam(0)
                best_ub = ub0 if best_ub is None or ub0 < best_ub else best_ub
                if ap0 > float(ap_avail):
                    lo, hi = 0, max((adj_v // ap_c + 1 for adj_v, (_, _, ap_c, _, _, _) in zip(adj_vals, rows) if ap_c > 0 and adj_v > 0), default=0)
                    for _ in range(passes):
                        if lo >= hi:
                            break
                        ub_m, ap_m = eval_lam(mid := (lo + hi) // 2)
                        best_ub, (lo, hi) = min(best_ub, ub_m), ((mid + 1, hi) if ap_m > float(ap_avail) else (lo, mid))
    return best_ub if best_ub is not None else 0

def _future_badge_bits(m: SeasonModel, idxs: tuple[int, ...], bits: tuple[int, ...], unocc_reach: int, not_traded: int) -> int:
    return reduce(operator.or_, (bits[i] for i in idxs if ((unocc_reach >> i) & 1) and (m.tile_type[i] != TILE_MERCHANT or ((not_traded >> i) & 1))), 0)


def admissible_upper_bound(sim: FastSim, budget: SearchBudget) -> int:
    """Return a provably lossless integer upper bound `>= Z*(sim)` on final `pure_exp`."""
    m = sim.model
    if sim.season_over or sim.day > m.season_days:
        return int(sim.pure_exp)
    cache, passes = _get_model_cache(m), max(1, int(budget.bound_relaxation_passes))
    occ_mask = sim.occupied_mask & cache.all_tiles_mask
    team_comps = {cache.portal_comp_of[t.tile_idx] for t in sim.teams if t.unlocked}
    reach_mask = cache.all_tiles_mask if len(cache.portal_comp_masks) == 1 else sum(cmask for cid, cmask in enumerate(cache.portal_comp_masks) if (occ_mask & cmask) or cid in team_comps)
    unocc_reach = reach_mask & (cache.all_tiles_mask ^ occ_mask)

    team_pos_mask = cur_raw_ap = held_swift = held_supply = held_wm = unlocked_trial_rem = unlocked_cnt = 0
    for t in sim.teams:
        if t.unlocked:
            unlocked_cnt, team_pos_mask, cur_raw_ap = unlocked_cnt + 1, team_pos_mask | (1 << t.tile_idx), cur_raw_ap + t.ap
            held_swift, held_supply, held_wm = held_swift + t.buff_remaining(BUFF_KIND_SWIFT), held_supply + t.buff_remaining(BUFF_KIND_SUPPLY), held_wm + t.buff_remaining(BUFF_KIND_WAR_MERIT)
            unlocked_trial_rem += max(0, m.max_trial_buffs_per_team - t.trial_count) if m.track_trial_buffs else 0

    locked_unlocks = [(tid_u, ulv) for tid_u, ulv in m.team_unlock_levels if not sim.teams[tid_u].unlocked]
    cur_day, rem_rollovers, cur_weekly = sim.day, m.season_days - sim.day, sum(sim.weekly_pool)
    rem_purchase = max(0, m.purchase_exp - sim.purchased_exp) if cur_day <= 1 else 0
    rem_weekly = cur_weekly + (cache.refresh_prefix[m.season_days] - cache.refresh_prefix[cur_day]) * cache.fresh_weekly_total
    portal_exp_ub = sum(m.portal_remote_exp for grp_i, (u, v) in enumerate(m.portal_pairs) if m.portal_remote_exp > 0 and ((reach_mask >> u) & 1) and not ((sim.activated_portal_mask >> grp_i) & 1) and not (((occ_mask >> u) & 1) and ((occ_mask >> v) & 1)))

    uncap_swift = uncap_supply = uncap_wm = 0
    for wt_idx in (wi for wi in m.watchtower_indices if (unocc_reach >> wi) & 1):
        spec = m.watchtower_by_idx[wt_idx]
        ch = spec.charges if m.grant_buff_after_consume else max(0, spec.charges - 1)
        uncap_swift, uncap_supply, uncap_wm = uncap_swift + (ch if spec.buff_kind == BUFF_KIND_SWIFT else 0), uncap_supply + (ch if spec.buff_kind == BUFF_KIND_SUPPLY else 0), uncap_wm + (ch if spec.buff_kind == BUFF_KIND_WAR_MERIT else 0)
    total_swift, total_supply, total_wm = held_swift + uncap_swift, held_supply + uncap_supply, held_wm + uncap_wm
    max_scrolls = max(0, sim.scrolls) + ((unocc_reach & cache.scroll_boss_mask).bit_count() if m.max_scrolls > 0 else 0)
    uncap_camp_mask, max_camp_food = unocc_reach & cache.camp_mask, cache.camp_suffix_max[cur_day]
    free_camp_ap = sum(max(0, 1 - m.ap_cost[c]) for c in m.camp_indices if (uncap_camp_mask >> c) & 1)

    not_traded, not_trained = cache.all_tiles_mask ^ (sim.traded_mask & cache.all_tiles_mask), cache.all_tiles_mask ^ (sim.trained_mask & cache.all_tiles_mask)
    active_buckets = [(b, fc := (act.bit_count() if b.is_portal_ep else (act & (occ_mask | team_pos_mask)).bit_count()), act.bit_count() - fc)
                      for b in cache.exp_buckets if (act := ((b.mask & reach_mask & not_trained) if b.is_training else ((b.mask & unocc_reach & not_traded) if b.is_merchant else (b.mask & unocc_reach))))]
    if not active_buckets:
        return int(sim.pure_exp + rem_weekly + portal_exp_ub)

    can_ever_konoha = sim.has_konoha or (bool(m.konoha_badge_bits_by_id) and m.konoha_required_count > 0 and (sim.konoha_mask | _future_badge_bits(m, m.konoha_indices, m.konoha_bit, unocc_reach, not_traded)).bit_count() >= m.konoha_required_count)
    already_bagua = sim.has_bagua or m.bagua_required_count <= 0
    can_reach_bagua = already_bagua or ((sim.bagua_mask | _future_badge_bits(m, m.bagua_indices, m.bagua_bit, unocc_reach, not_traded)).bit_count() >= m.bagua_required_count)

    cur_lv_idx = max(1, min(sim.level, len(cache.max_daily_food_up_to_lv) - 1))
    cur_pc_idx = max(1, min(sim.level, len(cache.max_patrol_cnt_up_to_lv) - 1))
    elig_patrol_mask, rec = occ_mask | reach_mask, m.daily_action_recovery
    at_plateau = not locked_unlocks and cache.max_daily_food_up_to_lv[cur_lv_idx] == cache.max_daily_food_up_to_lv[-1] and cache.max_patrol_cnt_up_to_lv[cur_pc_idx] == cache.max_patrol_cnt_up_to_lv[-1]
    if at_plateau:
        total_rollover_food, num_unlockable = rem_rollovers * cache.max_daily_food_up_to_lv[cur_lv_idx], 0
        total_ap_avail = cur_raw_ap + rem_rollovers * unlocked_cnt * rec + total_swift + free_camp_ap
        patrol_by_cnt = _build_patrol_reward_by_cnt(cache, m, elig_patrol_mask, can_ever_konoha)
        max_conquest = sim.conquest_points + (max(0, sim.daily_patrol_flags) + rem_rollovers + max(0, sim.patrol_flags)) * patrol_by_cnt[cache.max_patrol_cnt_up_to_lv[cur_pc_idx]]
    else:
        min_mv_u = min(m.move_unoccupied_food, m.bagua_move_unoccupied_food) if can_reach_bagua else m.move_unoccupied_food
        b_th_fast = _kth_largest_counted([(b.wm_bonus if total_wm > 0 else 0, c0 + c1) for b, c0, c1 in active_buckets], total_wm)
        wm_const_fast, ap_m0, ap_mb, fd_m0, fd_mb, sav_fast = b_th_fast * total_wm, [], [], [], [], []
        for b, free_cnt, walk_cnt in active_buckets:
            tot_cnt, eff_b = free_cnt + walk_cnt, (b.wm_bonus if total_wm > 0 else 0)
            v0, vb, (ch0, ch1) = b.base_exp + eff_b, b.base_exp + max(0, eff_b - b_th_fast), b.ch_bounds(can_reach_bagua)
            ap_m0.append((v0, b.ap_cost, tot_cnt)); ap_mb.append((vb, b.ap_cost, tot_cnt))
            if ch0 > ch1:
                sav_fast.append((ch0 - ch1, tot_cnt))
            for mv_c, cnt_part in ((0, free_cnt), (min_mv_u, walk_cnt)):
                if cnt_part > 0:
                    fd_m0.append((v0, mv_c + ch0, cnt_part)); fd_mb.append((vb, mv_c + ch0, cnt_part))
        sav_fast.extend((ch_ne[0] - ch_ne[1], 1) for u_ne in cache.non_exp_pos_ch_indices if (unocc_reach >> u_ne) & 1 and (ch_ne := _tile_ch_bounds(m, u_ne, can_reach_bagua))[0] > ch_ne[1])
        ap_p0, ap_pb, fd_p0, fd_pb = _build_prefix_knapsack(ap_m0), _build_prefix_knapsack(ap_mb), _build_prefix_knapsack(fd_m0), _build_prefix_knapsack(fd_mb)
        fast_credit = uncap_camp_mask.bit_count() * max_camp_food + max_scrolls * min_mv_u + _top_k_sum_counted(sav_fast, total_supply)
        level_ub = [m.max_level] * (rem_rollovers + 1)
        total_rollover_food = total_ap_avail = num_unlockable = 0
        max_df_tbl = cache.max_daily_food_up_to_lv
        max_df_len = len(max_df_tbl) - 1
        ref_pref = cache.refresh_prefix
        ref_cur = ref_pref[cur_day]
        fresh_wk_tot = cache.fresh_weekly_total
        base_exp_fixed = sim.exp + rem_purchase + portal_exp_ub
        exp_per_lv = m.exp_per_level
        max_lv = m.max_level
        ap_cw0, ap_cv0, ap_vw0 = ap_p0
        ap_cwb, ap_cvb, ap_vwb = ap_pb
        fd_cw0, fd_cv0, fd_vw0 = fd_p0
        fd_cwb, fd_cvb, fd_vwb = fd_pb
        for p_idx in range(passes):
            cum_rf = [0] * (rem_rollovers + 1)
            acc_rf = 0
            for off in range(rem_rollovers):
                lv_o = level_ub[off]
                acc_rf += max_df_tbl[max_df_len if lv_o > max_df_len else (1 if lv_o < 1 else lv_o)]
                cum_rf[off + 1] = acc_rf
            total_rollover_food = acc_rf
            unlock_offs = [uo for _, ulv in locked_unlocks if (uo := next((off for off in range(rem_rollovers + 1) if level_ub[off] >= ulv), -1)) >= 0]
            num_unlockable = len(unlock_offs)
            total_ap_avail = cur_raw_ap + rem_rollovers * unlocked_cnt * rec + sum(m.new_team_spawn_actions + (rem_rollovers - uo) * rec for uo in unlock_offs) + total_swift + free_camp_ap
            if p_idx + 1 >= passes:
                break
            changed = False
            base_ap = cur_raw_ap + total_swift + free_camp_ap
            base_fd = sim.food + fast_credit
            for off in range(rem_rollovers + 1):
                ap_d = base_ap + off * unlocked_cnt * rec
                for uo in unlock_offs:
                    if uo <= off:
                        ap_d += m.new_team_spawn_actions + (off - uo) * rec
                fd_d = base_fd + cum_rf[off]
                wk_d = cur_weekly + (ref_pref[cur_day + off] - ref_cur) * fresh_wk_tot
                u1 = _query_prefix_knapsack(ap_cw0, ap_cv0, ap_vw0, ap_d)
                u2 = wm_const_fast + _query_prefix_knapsack(ap_cwb, ap_cvb, ap_vwb, ap_d)
                u3 = _query_prefix_knapsack(fd_cw0, fd_cv0, fd_vw0, fd_d)
                u4 = wm_const_fast + _query_prefix_knapsack(fd_cwb, fd_cvb, fd_vwb, fd_d)
                ub_d = u1 if u1 < u2 else u2
                if u3 < ub_d:
                    ub_d = u3
                if u4 < ub_d:
                    ub_d = u4
                nlv = (base_exp_fixed + wk_d + ub_d) // exp_per_lv + 1
                if nlv > max_lv:
                    nlv = max_lv
                if nlv < level_ub[off]:
                    level_ub[off] = nlv
                    changed = True
            if not changed:
                break
        patrol_by_cnt = _build_patrol_reward_by_cnt(cache, m, elig_patrol_mask, can_ever_konoha)
        pc_tbl = cache.max_patrol_cnt_up_to_lv
        pc_len = len(pc_tbl) - 1
        lv0 = level_ub[0]
        patrol_pts = (max(0, sim.daily_patrol_flags) * patrol_by_cnt[pc_tbl[pc_len if lv0 > pc_len else (1 if lv0 < 1 else lv0)]])
        for off in range(1, rem_rollovers + 1):
            lvo = level_ub[off]
            patrol_pts += patrol_by_cnt[pc_tbl[pc_len if lvo > pc_len else (1 if lvo < 1 else lvo)]]
        if sim.patrol_flags > 0:
            lvm = max(level_ub)
            patrol_pts += sim.patrol_flags * patrol_by_cnt[pc_tbl[pc_len if lvm > pc_len else (1 if lvm < 1 else lvm)]]
        max_conquest = sim.conquest_points + patrol_pts

    merch_cap = (max_conquest // m.merchant_price) if m.merchant_price > 0 else m.num_tiles
    trial_cap = unlocked_trial_rem + num_unlockable * m.max_trial_buffs_per_team if m.track_trial_buffs else m.num_tiles

    def eval_regime(use_bagua: bool, surcharge: int) -> int:
        mv_u, camp_total, walk_camps = (m.bagua_move_unoccupied_food if use_bagua else m.move_unoccupied_food), 0, []
        for c in (ci for ci in m.camp_indices if (uncap_camp_mask >> ci) & 1):
            g_scr = max(0, max_camp_food - _tile_ch_bounds(m, c, use_bagua)[1])
            if ((team_pos_mask | cache.portal_ep_mask) >> c) & 1:
                camp_total += g_scr
            else:
                walk_camps.append((g_scr - (gw := max(0, g_scr - mv_u)), g_scr, gw))
        camp_total += sum(g_scr if idx_c < max_scrolls else gw for idx_c, (_, g_scr, gw) in enumerate(sorted(walk_camps, reverse=True)))
        if (f_avail := sim.food + total_rollover_food + camp_total - surcharge) < 0:
            return -1
        rows, req_moves, c0_list, c1_list, sav_pairs = [], [], [], [], []
        for b, free_cnt, walk_cnt in active_buckets:
            if (b.is_merchant and merch_cap <= 0) or (b.is_buff_trial and trial_cap <= 0) or b.ap_cost > total_ap_avail:
                continue
            c0, c1, eff_wm = *b.ch_bounds(use_bagua), (b.wm_bonus if total_wm > 0 else 0)
            for req_m, raw_cnt in ((0, free_cnt), (mv_u, walk_cnt)):
                if raw_cnt > 0 and ((0 if max_scrolls > 0 else req_m) + (c1 if total_supply > 0 else c0)) <= f_avail:
                    cnt = min(raw_cnt, merch_cap if b.is_merchant else raw_cnt, trial_cap if b.is_buff_trial else raw_cnt)
                    rows.append((b.base_exp, eff_wm, b.ap_cost, cnt, b.is_merchant, b.is_buff_trial))
                    req_moves.append(req_m); c0_list.append(c0); c1_list.append(c1)
                    if c0 > c1:
                        sav_pairs.append((c0 - c1, cnt))
        if not rows:
            return 0
        sav_pairs.extend((ch_ne[0] - ch_ne[1], 1) for u_ne in cache.non_exp_pos_ch_indices if (unocc_reach >> u_ne) & 1 and (ch_ne := _tile_ch_bounds(m, u_ne, use_bagua))[0] > ch_ne[1])
        sup_cr, scr_cr = _top_k_sum_counted(sav_pairs, total_supply), max_scrolls * mv_u
        models: list[tuple[list[int], int, int]] = [([ap_c for _, _, ap_c, _, _, _ in rows], total_ap_avail, 1), ([rm + c0 for rm, c0 in zip(req_moves, c0_list)], f_avail + scr_cr + sup_cr, passes)]
        if sup_cr > 0:
            models.append(([rm + c1 for rm, c1 in zip(req_moves, c1_list)], f_avail + scr_cr, passes))
        if scr_cr > 0:
            models.append((c0_list, f_avail + sup_cr, passes))
            if sup_cr > 0:
                models.append((c1_list, f_avail, passes))
        return min(_eval_dual_knapsack(rows, w_vec, cap_v, total_ap_avail, total_wm, merch_cap, trial_cap, ps) for w_vec, cap_v, ps in models)

    map_ub = max(0, eval_regime(already_bagua, 0))
    if not already_bagua and can_reach_bagua:
        miss, b_ch, b_ap, b_wk = max(0, m.bagua_required_count - sim.bagua_mask.bit_count()), {}, {}, {}
        for bi in m.bagua_indices:
            bbit, tt_b = m.bagua_bit[bi], m.tile_type[bi]
            if not bbit or (sim.bagua_mask & bbit) or not ((unocc_reach >> bi) & 1):
                continue
            if (tt_b == TILE_MERCHANT and (not ((not_traded >> bi) & 1) or merch_cap <= 0)) or (tt_b == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[bi] is not None and trial_cap <= 0):
                continue
            ch_s = max(0, min(m.base_challenge_food[bi] - m.post_bagua_challenge_food[bi], m.supply_challenge_food[bi] - m.both_discount_challenge_food[bi]))
            nw = 0 if (((team_pos_mask | cache.portal_ep_mask) >> bi) & 1) else 1
            b_ch[bbit], b_ap[bbit], b_wk[bbit] = min(b_ch.get(bbit, ch_s), ch_s), min(b_ap.get(bbit, m.ap_cost[bi]), m.ap_cost[bi]), min(b_wk.get(bbit, nw), nw)
        if len(b_ch) >= miss and sum(sorted(b_ap.values())[:miss]) <= total_ap_avail:
            mv_sur = max(0, sum(sorted(b_wk.values())[:miss]) - max_scrolls) * max(0, m.move_unoccupied_food - m.bagua_move_unoccupied_food)
            map_ub = max(map_ub, eval_regime(True, sum(sorted(b_ch.values())[:miss]) + mv_sur))
    return int(sim.pure_exp + rem_weekly + portal_exp_ub + map_ub)


class DominanceTable:
    """Exact same-day Pareto dominance cache bounded by `budget.dominance_table_capacity`."""

    def __init__(self, budget: SearchBudget) -> None:
        self.capacity = max(1, int(budget.dominance_table_capacity))
        self._buckets: OrderedDict[tuple[Any, ...], list[tuple[int, ...]]] = OrderedDict()
        self._size = self.queries = self.hits = 0

    @property
    def size(self) -> int:
        return self._size

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        self._buckets.clear(); self._size = 0

    def is_dominated_or_insert(self, sim: FastSim) -> bool:
        """Return True iff `sim` is dominated by (or duplicates) a stored same-key state."""
        self.queries += 1
        track_tr, unlocked_cnt = sim.model.track_trial_buffs, sum(1 for t in sim.teams if t.unlocked)
        team_sig = tuple((t.unlocked, t.tile_idx if t.unlocked else -1, t.trial_count if track_tr else 0, t.buff_signature()) for t in sim.teams)
        anchor_sig = sim.current_team_id if (unlocked_cnt < len(sim.teams) and unlocked_cnt > 1) else 0
        key = (sim.season_over, sim.day, sim.purchased_exp, sim.occupied_mask, sim.activated_portal_mask, sim.traded_mask, sim.trained_mask, sim.bagua_mask, sim.konoha_mask, tuple(sim.weekly_pool), anchor_sig, team_sig)
        vec = (sim.food, sim.exp, sim.conquest_points, sim.scrolls, sim.daily_patrol_flags, sim.patrol_flags, *(t.ap if t.unlocked else 0 for t in sim.teams))
        if (frontier := self._buckets.get(key)) is not None:
            if any(all(a >= b for a, b in zip(old, vec)) for old in frontier):
                self._buckets.move_to_end(key); self.hits += 1
                return True
            kept = [old for old in frontier if not all(v >= o for v, o in zip(vec, old))]
            self._size += 1 - (len(frontier) - len(kept))
            kept.append(vec); self._buckets[key] = kept; self._buckets.move_to_end(key)
        else:
            self._buckets[key] = [vec]; self._size += 1
        while self._size > self.capacity and self._buckets:
            _, oldest_list = next(iter(self._buckets.items()))
            if len(oldest_list) <= 1 or self._size - len(oldest_list) >= self.capacity:
                self._size -= len(self._buckets.popitem(last=False)[1])
            else:
                oldest_list.pop(0); self._size -= 1
        return False


def canonicalize_leaf_order(model: SeasonModel, occupied_mask: int, candidate_indices: Iterable[int]) -> list[int]:
    """Keep canonical representatives among exact twin unoccupied tiles in deterministic order."""
    cache, n = _get_model_cache(model), model.num_tiles
    if not cache.has_any_static_twin:
        return sorted({int(c) for c in candidate_indices if 0 <= int(c) < n})
    occ, seen_twins, out = occupied_mask & cache.all_tiles_mask, set(), []
    for idx in sorted({int(c) for c in candidate_indices if 0 <= int(c) < n}):
        if ((occ >> idx) & 1) or model.portal_partner_idx[idx] >= 0:
            out.append(idx)
        elif (twin_key := ((adj_occ := (adj_m := cache.adj_bitmask[idx]) & occ), adj_m ^ adj_occ, cache.leaf_static_sig[idx])) not in seen_twins:
            seen_twins.add(twin_key); out.append(idx)
    return out


__all__ = ["DominanceTable", "admissible_upper_bound", "canonicalize_leaf_order"]
