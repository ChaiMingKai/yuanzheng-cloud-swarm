"""Analytical fractional shadow pricing and marginal resource evaluators (Layer 2).

Pure functions depending strictly on Layer 1 (`solver.model`, `solver.fast_sim`).
Zero strategy bias, zero hardcoded season/tile IDs.
"""
from __future__ import annotations

from solver.fast_sim import FastSim
from solver.model import (
    PERCENT_BASE,
    SeasonModel,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
)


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


__all__ = [
    "bagua_net_food_savings",
    "compute_fractional_food_shadow",
    "konoha_marginal_value",
    "unlocked_team_count_at_level",
]
