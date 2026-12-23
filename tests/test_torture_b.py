"""Red-Team Adversarial Torture Test Suite B (`T4`, `T5`, `T6`).

Certifies 0-gap `OPTIMAL` ground truth via `tests.exact_oracle.solve_exact_oracle`
and verifies 100% parity of the production solver (`solver.lns.run_anytime_search`)
under `StrictZeroSeedGuard`, strict `RulesEngine` replay (`allow_gaps=False`,
`track_trial_buffs=True`), honoring `SOLVER_CP_WORKERS` (default `1`).
"""
from __future__ import annotations

from typing import Any, Sequence

import pytest

from rules_engine import (
    Action,
    ActionKind,
    MovementFamily,
    POLICY_GUARANTEED,
    RulesEngine,
    apply_buy_level,
    parse_txt_route_actions,
)
from rules_engine.engine import SUPPLY, _hex_dist_rowcol
from solver.budget import SearchBudget, resolve_cp_workers
from solver.fast_sim import verify_against_engine
from solver.lns import run_anytime_search
from solver.model import SeasonModel
from tests.exact_oracle import solve_exact_oracle
from tests.torture_maps_b import (
    T4_SPEC,
    T5_SPEC,
    T6_SPEC,
    build_t4_engine,
    build_t5_engine,
    build_t6_engine,
)

ORACLE_MAX_SECONDS = 8.0


def _audit_route_mechanics(
    eng: RulesEngine,
    route_lines: Sequence[str],
    *,
    purchase_exp: int = 0,
) -> dict[str, Any]:
    """Replay `route_lines` on `eng` (`allow_gaps=False`) and record detailed mechanics."""
    RulesEngine.clear_movement_caches()
    s = eng.initial_state()
    d = eng.data
    comp_of = eng.movement_graph.component_of

    day1_camps: list[int] = []
    day1_patrol = False
    max_buff_kinds = 0
    max_buff_entries = 0
    portal_hops_with_buff_burn = 0
    supply_before_trains: list[int] = []
    supply_discounted_tiles: list[tuple[int, int]] = []
    scroll_flights: list[tuple[int, int, int, int, int]] = []
    scroll_refills = 0
    konoha_day: int | None = None
    bagua_day: int | None = None
    merchants_traded: list[int] = []
    team_spawn_tile: dict[int, int] = {0: s.team(0).tile_id}
    team_spawn_comp: dict[int, int] = {0: comp_of[s.team(0).tile_id]}
    camp_food_gained = 0
    war_merit_bonus = 0
    total_otm_food = 0

    def _record_unlocks(prev_unlocked: set[int], cur_state) -> None:
        for t in cur_state.teams:
            if t.unlocked and t.team_id not in prev_unlocked:
                team_spawn_tile[t.team_id] = t.tile_id
                team_spawn_comp[t.team_id] = comp_of[t.tile_id]

    def _record_buffs(cur_state) -> None:
        nonlocal max_buff_kinds, max_buff_entries
        for t in cur_state.teams:
            if not t.unlocked:
                continue
            active = [b for b in t.strategic_buffs if b.remaining > 0]
            max_buff_entries = max(max_buff_entries, len(active))
            max_buff_kinds = max(max_buff_kinds, len({b.kind for b in active}))

    def _select(cur_state, team_id: int):
        if cur_state.current_team_id == team_id:
            return cur_state
        return eng.apply(
            cur_state,
            Action(ActionKind.SELECT_TEAM, team_id=team_id),
            allow_gaps=False,
        ).state

    for act in parse_txt_route_actions(route_lines):
        cmd = act["kind"]
        tid = act["team_id"]
        target = act["target_tile_id"]
        prev_unlocked = set(s.unlocked_team_ids)

        if cmd == "BUY_LEVEL":
            s = apply_buy_level(eng, s, tid, act["amount"])
        elif cmd == "SELECT_TEAM":
            s = _select(s, tid)
        elif cmd == "CLAIM_WEEKLY":
            s = eng.apply(
                s,
                Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]),
                allow_gaps=False,
            ).state
        elif cmd == "PATROL":
            if s.day == 1:
                day1_patrol = True
            s = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
        elif cmd == "END_DAY":
            s = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False).state
        elif cmd == "MOVE":
            s = _select(s, tid)
            fam = MovementFamily[act["family"]] if act["family"] else None
            res = eng.apply(
                s,
                Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam),
                allow_gaps=False,
            )
            if target in s.occupied_tiles:
                total_otm_food += res.food_spent
            else:
                total_otm_food += max(0, res.food_spent - eng.move_food_cost(s, target))
            s = res.state
        elif cmd == "TELEPORT":
            s = _select(s, tid)
            held_before = len({b.kind for b in s.team(tid).strategic_buffs if b.remaining > 0})
            res = eng.apply(
                s,
                Action(
                    ActionKind.TELEPORT,
                    team_id=tid,
                    target_tile_id=target,
                    family=MovementFamily.FIXED_TELEPORT,
                ),
                allow_gaps=False,
            )
            if held_before > 0 and res.breakdown and res.breakdown.strategic_buff_counts_used > 0:
                portal_hops_with_buff_burn += 1
            s = res.state
        elif cmd == "SCROLL_TELEPORT":
            s = _select(s, tid)
            src_tid = s.team(tid).tile_id
            res = eng.apply(
                s,
                Action(
                    ActionKind.SCROLL_TELEPORT,
                    team_id=tid,
                    target_tile_id=target,
                    family=MovementFamily.FLYING_RAIJIN,
                ),
                allow_gaps=False,
            )
            scroll_flights.append(
                (tid, src_tid, target, comp_of[src_tid], comp_of[target])
            )
            s = res.state
        elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
            s = _select(s, tid)
            had_bagua = eng.has_bagua(s)
            had_konoha = eng.has_konoha_badge_set(s)
            prev_scrolls = s.teleport_scrolls
            team_before = s.team(tid)
            supply_before = team_before.buff_remaining(SUPPLY)
            tile = d.tiles[target]
            if cmd == "TRAIN" and target not in s.training_first_cleared:
                supply_before_trains.append(supply_before)
            res = eng.apply(
                s,
                Action(ActionKind[cmd], team_id=tid, target_tile_id=target),
                allow_gaps=False,
            )
            if cmd == "OCCUPY" and tile.type == 306:
                camp_food_gained += res.state.food - s.food + res.food_spent
                if s.day == 1:
                    day1_camps.append(target)
            if cmd == "TRADE":
                merchants_traded.append(target)
            if res.breakdown and res.breakdown.supply_discount < 0.0:
                supply_discounted_tiles.append((target, res.breakdown.base_challenge))
            if res.breakdown and res.breakdown.war_merit_bonus_exp:
                war_merit_bonus += res.breakdown.war_merit_bonus_exp
            if res.state.teleport_scrolls > prev_scrolls:
                scroll_refills += res.state.teleport_scrolls - prev_scrolls
            s = res.state
            if not had_bagua and eng.has_bagua(s):
                bagua_day = s.day
            if not had_konoha and eng.has_konoha_badge_set(s):
                konoha_day = s.day
        else:
            raise ValueError(f"Unexpected action kind: {cmd}")

        _record_unlocks(prev_unlocked, s)
        _record_buffs(s)

    assert eng.season_over(s), f"Route did not close season (day={s.day}/{eng.season_days})"
    assert s.purchased_exp == purchase_exp, (
        f"Expected purchased_exp={purchase_exp}, got {s.purchased_exp}"
    )

    trials_per_team = {t.team_id: len(t.buff_ids) for t in s.teams if t.unlocked}
    return {
        "pure_exp": s.pure_exp,
        "food_left": s.food,
        "level": s.level,
        "occupied_count": len(s.occupied_tiles),
        "occupied_tiles": set(s.occupied_tiles),
        "conquest_points": s.conquest_points,
        "scrolls_left": s.teleport_scrolls,
        "day1_camps": day1_camps,
        "day1_patrol": day1_patrol,
        "camp_food_gained": camp_food_gained,
        "war_merit_bonus": war_merit_bonus,
        "total_otm_food": total_otm_food,
        "max_buff_kinds": max_buff_kinds,
        "max_buff_entries": max_buff_entries,
        "portal_hops_with_buff_burn": portal_hops_with_buff_burn,
        "supply_before_trains": supply_before_trains,
        "supply_discounted_tiles": supply_discounted_tiles,
        "scroll_flights": scroll_flights,
        "scroll_refills": scroll_refills,
        "has_bagua": eng.has_bagua(s),
        "bagua_day": bagua_day,
        "has_konoha": eng.has_konoha_badge_set(s),
        "konoha_day": konoha_day,
        "merchants_traded": merchants_traded,
        "team_spawn_tile": team_spawn_tile,
        "team_spawn_comp": team_spawn_comp,
        "trials_per_team": trials_per_team,
        "total_trials": sum(trials_per_team.values()),
    }


def _run_solver_under_guard(eng: RulesEngine, purchase_exp: int):
    model = SeasonModel.from_engine(eng, purchase_exp=purchase_exp)
    budget = SearchBudget.preset("ci", cp_workers=resolve_cp_workers())
    routes = run_anytime_search(model, budget)
    assert routes, "run_anytime_search returned zero candidates"
    best = routes[0]
    replay = verify_against_engine(model, best.lines)
    assert replay["season_over"] is True
    assert replay["pure_exp"] == best.pure_exp
    assert replay["trial_loadout_verified"] is True
    return best, replay


@pytest.mark.parametrize(
    ("spec", "builder"),
    [
        (T4_SPEC, build_t4_engine),
        (T5_SPEC, build_t5_engine),
        (T6_SPEC, build_t6_engine),
    ],
    ids=["T4", "T5", "T6"],
)
def test_torture_b_map_geometry_and_size_contracts(spec, builder):
    eng = builder()
    walkable = [t for t in eng.data.tiles.values() if t.walkable]
    assert 25 <= len(walkable) <= 40, f"{spec['name']}: expected 25..40 tiles, got {len(walkable)}"
    assert 25 <= eng.season_days <= 35, f"{spec['name']}: expected 25..35 days, got {eng.season_days}"
    assert eng.track_trial_buffs is True
    for t in walkable:
        for nb in t.normal_neighbors_walkable:
            other = eng.data.tiles[nb]
            assert _hex_dist_rowcol(t.row, t.col, other.row, other.col) == 1, (
                f"{spec['name']}: edge ({t.tile_id}, {nb}) is not hex distance 1"
            )


def test_torture_b_structural_counterfactuals():
    # T5 counterfactual: without the 3-badge Konoha (+10%) patrol bonus, even holding
    # top non-305 patrol tiles cannot reach 5000 CP (5 merchants) over 26 days.
    eng5 = build_t5_engine()
    m5 = SeasonModel.from_engine(eng5, purchase_exp=0)
    gated_by_m3 = {3201, 3202}
    pre_m3_pts = sorted(
        (
            eng5.patrol_points_for_tile_level(t.level)
            for t in eng5.data.tiles.values()
            if t.walkable and t.type != 305 and t.tile_id not in gated_by_m3
        ),
        reverse=True,
    )
    all_non_portal_pts = sorted(
        (
            eng5.patrol_points_for_tile_level(t.level)
            for t in eng5.data.tiles.values()
            if t.walkable and t.type != 305
        ),
        reverse=True,
    )
    # Days 1..5 cannot reach Lv60 (5900 EXP -> 5 patrol grids): max food through Day 5
    # (1240 + 4*120 = 1720) is strictly below the 1750+ food needed for 5900 EXP without merchants.
    # Thus Days 1..5 get <= 4 grids (pre-M3), Day 6 gets <= 5 grids (still <1000 CP before patrol),
    # and Days 7..26 (20 days) get at most 5 grids across all non-305 tiles.
    max_cp_no_konoha = (
        5 * sum(pre_m3_pts[:4])
        + sum(pre_m3_pts[:5])
        + (eng5.season_days - 6) * sum(all_non_portal_pts[:5])
    )
    merchant_cnt = sum(1 for t in eng5.data.tiles.values() if t.type == 302)
    assert merchant_cnt == 5
    assert max_cp_no_konoha < merchant_cnt * m5.merchant_price, (
        f"T5 must require Konoha (+10%) to buy all {merchant_cnt} merchants; "
        f"no-Konoha UB={max_cp_no_konoha} >= {merchant_cnt * m5.merchant_price}"
    )

    # T6 counterfactual: 8 Trial (203) tiles strictly exceed single-team cap of 6,
    # and starting_scrolls == max_scrolls == 1 forces spending Scroll #1 before Lv6 Boss refill.
    eng6 = build_t6_engine()
    trial_cnt = sum(1 for t in eng6.data.tiles.values() if t.type == 203 and t.buff_id)
    assert trial_cnt == 8 > eng6.data.buffs["max_buffs_per_team"] == 6
    s6 = eng6.initial_state()
    assert s6.teleport_scrolls == eng6.data.movement_rules["teleport_scroll"]["max_per_season"] == 1


def test_t4_zero_food_camp_rescue_and_triple_buff_stack():
    eng = build_t4_engine()
    oracle = solve_exact_oracle(
        eng,
        purchase_exp=0,
        max_seconds=ORACLE_MAX_SECONDS,
        cp_workers=resolve_cp_workers(),
    )
    assert oracle.solve_seconds <= ORACLE_MAX_SECONDS
    audit = _audit_route_mechanics(eng, oracle.route_lines, purchase_exp=0)
    assert audit["pure_exp"] == oracle.optimal_pure_exp
    # 1. Day-1 low-food (150) mid-day camp rescue before Stage-1 expiry & Day-1 patrol
    assert 405 in audit["day1_camps"], "Optimal T4 must rescue Day 1 via C1 (405)"
    assert 408 in audit["day1_camps"], "Optimal T4 must capture expiring Stage-1 C2 (408) on Day 1"
    assert audit["day1_patrol"] is True, "Optimal T4 must unlock Day-1 Patrol before 05:00"
    assert audit["camp_food_gained"] == 600
    # 2. Triple strategic buff stack (all 3 kinds & 4 FIFO counters on same team)
    assert audit["max_buff_kinds"] == 3, "Optimal T4 must stack Swift + Supply + War Merit simultaneously"
    assert audit["max_buff_entries"] >= 4, "Optimal T4 must hold >=4 simultaneous buff counters"
    assert audit["portal_hops_with_buff_burn"] >= 1
    # 3. Drain Supply on 200-food Bosses BEFORE 901 Training (0 challenge food)
    assert audit["supply_before_trains"], "Optimal T4 must resolve 901 Training"
    assert all(rem == 0 for rem in audit["supply_before_trains"]), (
        f"Optimal T4 must drain Supply before 901 Training, saw {audit['supply_before_trains']}"
    )
    assert sum(1 for _, base_f in audit["supply_discounted_tiles"] if base_f == 200) >= 4
    assert audit["food_left"] < 80, (
        f"Tightened T4 must leave <80 food so wasting Supply on 901 Training is infeasible (left={audit['food_left']})"
    )

    # Production solver parity under StrictZeroSeedGuard
    best, _ = _run_solver_under_guard(build_t4_engine(), purchase_exp=0)
    solver_audit = _audit_route_mechanics(build_t4_engine(), best.lines, purchase_exp=0)
    assert best.pure_exp == oracle.optimal_pure_exp, (
        f"T4 solver gap: got {best.pure_exp}, oracle Z*={oracle.optimal_pure_exp}"
    )
    assert solver_audit["pure_exp"] == oracle.optimal_pure_exp
    assert solver_audit["max_buff_kinds"] == 3 and solver_audit["max_buff_entries"] >= 4
    assert all(rem == 0 for rem in solver_audit["supply_before_trains"])


def test_t5_lv1_atomic_weekly_spawn_and_konoha_merchants():
    eng = build_t5_engine()
    assert eng.weekly_plan == POLICY_GUARANTEED
    oracle = solve_exact_oracle(
        eng,
        purchase_exp=0,
        max_seconds=ORACLE_MAX_SECONDS,
        cp_workers=resolve_cp_workers(),
    )
    assert oracle.solve_seconds <= ORACLE_MAX_SECONDS
    audit = _audit_route_mechanics(eng, oracle.route_lines, purchase_exp=0)
    assert audit["pure_exp"] == oracle.optimal_pure_exp
    # 1. Early Konoha 3-badge set (+10% patrol, excluding 305 portals) buys all 5 merchants
    assert audit["has_konoha"] is True
    assert audit["konoha_day"] is not None and audit["konoha_day"] < eng.season_days
    assert len(audit["merchants_traded"]) == 5, (
        f"Optimal T5 must trade all 5 merchants, got {audit['merchants_traded']}"
    )
    # 2. Forward hub spawns: T1 (Lv20) and T2 (Lv60) spawn off Start Island 0!
    start_comp = audit["team_spawn_comp"][0]
    assert 1 in audit["team_spawn_comp"] and audit["team_spawn_comp"][1] != start_comp, (
        f"T1 must spawn on a forward island, spawned at {audit['team_spawn_tile'].get(1)}"
    )
    assert 2 in audit["team_spawn_comp"] and audit["team_spawn_comp"][2] != start_comp, (
        f"T2 must spawn on a forward island, spawned at {audit['team_spawn_tile'].get(2)}"
    )

    # Production solver parity under StrictZeroSeedGuard
    best, _ = _run_solver_under_guard(build_t5_engine(), purchase_exp=0)
    solver_audit = _audit_route_mechanics(build_t5_engine(), best.lines, purchase_exp=0)
    assert best.pure_exp == oracle.optimal_pure_exp, (
        f"T5 solver gap: got {best.pure_exp}, oracle Z*={oracle.optimal_pure_exp}"
    )
    assert solver_audit["pure_exp"] == oracle.optimal_pure_exp
    assert solver_audit["has_konoha"] is True and len(solver_audit["merchants_traded"]) == 5
    assert solver_audit["team_spawn_comp"][1] != start_comp


def test_t6_mobile_supply_relay_scroll_refill_and_trial_cap():
    eng = build_t6_engine()
    oracle = solve_exact_oracle(
        eng,
        purchase_exp=0,
        max_seconds=ORACLE_MAX_SECONDS,
        cp_workers=resolve_cp_workers(),
    )
    assert oracle.solve_seconds <= ORACLE_MAX_SECONDS
    audit = _audit_route_mechanics(eng, oracle.route_lines, purchase_exp=0)
    assert audit["pure_exp"] == oracle.optimal_pure_exp
    # 1. Mobile Supply Relay: 5 Supply charges relay onto high-cost Boss/Lv6 tiles (>=900 base food
    #    => >=360 food saved, >=4 charges on >=150f tiles; includes both 3x200+2x150 and 4x200+1x100 optima)
    assert len(audit["supply_discounted_tiles"]) == 5
    assert sum(base_f for _, base_f in audit["supply_discounted_tiles"]) >= 900, (
        f"Optimal T6 must save >=360 Supply food (>=900 base food), saw {audit['supply_discounted_tiles']}"
    )
    assert sum(1 for _, base_f in audit["supply_discounted_tiles"] if base_f >= 150) >= 4, (
        f"Optimal T6 must relay >=4 Supply charges onto >=150f Boss/Lv6 tiles, saw {audit['supply_discounted_tiles']}"
    )
    # 2. Flying Raijin strictly within connected component + scroll spent BEFORE Lv6 Boss refill
    assert audit["scroll_refills"] >= 1, "Must spend initial scroll before Lv6 Boss so +1 refill is not wasted"
    assert len(audit["scroll_flights"]) >= 2, (
        f"Optimal T6 must execute >=2 scroll flights (initial + refill), got {audit['scroll_flights']}"
    )
    assert all(src_c == dst_c for _, _, _, src_c, dst_c in audit["scroll_flights"]), (
        "Flying Raijin must stay strictly within physically hex-connected owned components"
    )
    # 3. Trial (203) 6-cap split across 2 unlocked teams (<= 6 each, total 8 captured)
    assert audit["total_trials"] == 8, f"Optimal T6 must capture all 8 trials, got {audit['trials_per_team']}"
    assert all(cnt <= 6 for cnt in audit["trials_per_team"].values())
    assert sum(1 for cnt in audit["trials_per_team"].values() if cnt > 0) >= 2

    # Production solver parity under StrictZeroSeedGuard
    best, _ = _run_solver_under_guard(build_t6_engine(), purchase_exp=0)
    solver_audit = _audit_route_mechanics(build_t6_engine(), best.lines, purchase_exp=0)
    assert best.pure_exp == oracle.optimal_pure_exp, (
        f"T6 solver gap: got {best.pure_exp}, oracle Z*={oracle.optimal_pure_exp}"
    )
    assert solver_audit["pure_exp"] == oracle.optimal_pure_exp
    assert all(base_f >= 150 for _, base_f in solver_audit["supply_discounted_tiles"])
    assert solver_audit["scroll_refills"] >= 1 and len(solver_audit["scroll_flights"]) >= 2
    assert solver_audit["total_trials"] == 8 and all(cnt <= 6 for cnt in solver_audit["trials_per_team"].values())
