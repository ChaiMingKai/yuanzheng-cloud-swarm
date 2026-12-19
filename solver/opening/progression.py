"""Unrestricted team count opener and a low-budget legal frontier search."""
from collections import deque

from solver.core.economics import purchase_to_threshold
from solver.core.model import SimSession
from solver.core.transitions import can_take_trial


def _frontier(sim, team):
    """Nearest affordable layer. Transit may include any owned hex."""
    mm, state = sim.mm, sim.s
    src = state.team(team).tile_id
    queue = deque([(src, 0)])
    seen = {src}
    best = None
    while queue:
        u, depth = queue.popleft()
        if best and depth > best[0]:
            break
        if u not in state.occupied_tiles and u != src:
            continue
        for v in mm.G[u]:
            if v in seen:
                continue
            if v in state.occupied_tiles:
                seen.add(v)
                queue.append((v, depth + 1))
                continue
            if u not in state.occupied_tiles:
                continue
            seen.add(v)
            tile = mm.d.tiles[v]
            if not can_take_trial(sim.eng, state, team, tile):
                continue
            if not sim.eng.can_initiate_occupation(state.team(team), tile)[0]:
                continue
            if tile.type == 302 and not sim.can_trade():
                continue
            price = mm.post_cost[v] + (0 if sim.eng.has_bagua(state) else mm.pre_tax[v])
            if sim.team_has_supply(team):
                price -= mm.supply_save[v]
            step = sim.eng._bagua_move_occ if sim.eng.has_bagua(state) else sim.eng._move_occupied
            if depth * step + price > state.food:
                continue
            exp = mm.base_exp[v] + (mm.wm_bonus[v] if sim.team_has_wm(team) else 0)
            rebate = (sim.eng.camp_food(state.day) or 0) if tile.type == 306 else 0
            priority = (tile.type == 306, v in mm.badge_set, tile.type == 304,
                        exp / max(1, price - rebate), len(set(mm.G[v]) - state.occupied_tiles))
            option = (depth, tuple(-x for x in priority), v)
            if best is None or option < best:
                best = option
    return best[-1] if best else None


def progress(mm, *, until_unlocked=False, limit=None):
    """Construct a legal D0 prefix, adapting to each level-up as it happens."""
    sim = SimSession(mm)
    unlocks = sorted(mm.d.teams["unlock_levels"], key=lambda row: row["unlock_level"])
    unit = mm.d.season["exp_per_level"]
    while not sim.eng.season_over(sim.s):
        sim.claim_all_weekly()
        while True:
            ids = sim.s.unlocked_team_ids
            if until_unlocked and len(ids) == len(unlocks) and sim.s.purchased_exp == mm.purchase_exp:
                return sim
            if limit and len(sim.s.occupied_tiles) >= limit:
                break
            acted = False
            for team in sorted(ids, key=lambda t: -sim.team_ap_avail(t)):
                u = _frontier(sim, team)
                if u is not None and sim.move_and_resolve(team, u, wait_days_if_needed=False):
                    acted = True
                    break
            if acted:
                continue
            if not sim.s.day == 1 or sim.s.purchased_exp == mm.purchase_exp:
                break
            threshold = ((unlocks[len(ids)]["unlock_level"] - 1) * unit
                         if len(ids) < len(unlocks) else sim.s.exp + mm.purchase_exp)
            amount = purchase_to_threshold(sim, threshold)
            if not amount:
                raise ValueError("Inconsistent unlock thresholds")
            actor = sim.s.current_team_id
            sim.buy_level(actor, amount)
        if sim.s.day == 1 and sim.s.purchased_exp < mm.purchase_exp:
            sim.buy_level(sim.s.current_team_id, mm.purchase_exp - sim.s.purchased_exp)
        sim.end_day()
        if limit and len(sim.s.occupied_tiles) >= limit:
            sim.close_remaining_days()
            break
    return sim


def needs_progression(mm):
    level = mm.eng.level_for_exp(mm.s0.exp + mm.purchase_exp)
    return mm.d.level_row(level)["team_count"] < len(mm.d.teams["unlock_levels"])


def progression_openings(mm, max_return):
    """Reach the team thresholds before assigning multi-team Steiner trails."""
    from solver.opening.planner import OpeningConfig, build_opening
    prefix = progress(mm, until_unlocked=True)
    if mm.eng.season_over(prefix.s):
        return []
    ids = tuple(prefix.s.unlocked_team_ids)
    # A low-level account may spend most of the first two stages unlocking
    # crews. Give them the same planning time after spawning as on Day 1.
    # Camp payouts still use the original season dates throughout.
    deadline = min(mm.playable_days, prefix.s.day - 1 + mm.s2_end)
    configs = [OpeningConfig("progress", (), False, ids, paving_deadline=deadline)]
    configs.extend(OpeningConfig(f"progress_w{i}", (i,), True, ids, paving_deadline=deadline)
                   for i in range(len(mm.wm_towers)))
    openings = []
    for cfg in configs:
        live, meta = build_opening(mm, cfg, prefix=prefix)
        if live is not None:
            openings.append((live, meta))
    return sorted(openings, key=lambda x: -x[1]["coupled_exp"])[:max_return]
