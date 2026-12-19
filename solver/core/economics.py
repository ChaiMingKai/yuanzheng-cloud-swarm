"""Data-derived resource prices and account progression."""


def connector_regret(m, v):
    """Irrecoverable food deficit of a first claim at the sweep price."""
    if v in m.camps:
        return 0.
    return max(0., m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff)


def merchant_price(eng):
    return eng._v10["blocks"]["merchant"]["exchange_price"]["value"]


def liquid_points(eng, state):
    amount = state.conquest_points
    if eng.patrol_offer(state) is not None:
        amount += eng.patrol_reward(eng.patrol_candidates(state), state)
    return amount


def purchase_to_threshold(sim, threshold):
    unit = sim.d.season["exp_per_level"]
    gap = max(0, threshold - sim.s.exp)
    return min(sim.mm.purchase_exp - sim.s.purchased_exp, -(-gap // unit) * unit)


def daily(eng, exp):
    return eng.data.level_row(eng.level_for_exp(exp))["daily_food"]


def projected_food(mm, state, pending_purchase=0):
    """Conservative projection with available and future weekly claims, excluding future captures."""
    eng = mm.eng
    exp = state.exp + pending_purchase + state.weekly_exp_remaining()
    total = state.food
    for day in range(state.day, eng.season_days):
        total += daily(eng, exp)
        if eng.calendar.cycle_of(day + 1) != eng.calendar.cycle_of(day):
            exp += eng.weekly_plan.total
    return total


def ration_step(mm, actor, tile, depth, reserve, price):
    """Food-equivalent marginal value after prior debits along a proposed chain.

    A zero-reward action can be worthwhile as a bridge. Preserve scarce
    strategic charges by pricing their displaced alternative on this prefix.
    """
    value = mm.supply_save[tile] - reserve
    base = mm.base_exp[tile]
    if depth < actor.war_merit:
        value += (mm.wm_bonus[tile] - mm.max_normal_wm) / price
    elif tile in mm.wm_super_targets:
        value -= max(0, mm.wm_bonus[tile] - mm.max_normal_wm) / price
    if depth < actor.buff_remaining("迅疾") and not mm.d.occupy_action_cost(mm.d.tiles[tile])["value"]:
        value -= mm.eng._bagua_move_occ
    return value - max(0, mm.post_cost[tile] - base / price)
