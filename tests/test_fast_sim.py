"""Bit-for-bit `FastSim` vs sealed `RulesEngine` parity and micro-mechanic tests."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import pytest

from rules_engine import (
    CANONICAL_PLAN,
    POLICY_OPTIMISTIC_100,
    RulePolicy,
    RulesEngine,
    SwiftZeroPolicy,
    detect_route_weekly_plan,
    detect_s25_route_start_grid,
    load_season_expedition_data,
    season_rule_policy,
)
from rules_engine.policy import BuffAcquisitionOrder
from solver.fast_sim import (
    FastSim,
    FastTeam,
    replay_route_lines,
    verify_against_engine,
)
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    PERCENT_BASE,
    SeasonModel,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    TILE_WATCHTOWER,
)

ROOT = Path(__file__).resolve().parents[1]
ROUTES = ROOT / "routes"


@lru_cache(maxsize=16)
def _cached_model(
    season_id: int,
    start_grid: int | None,
    weekly_policy_name: str,
    track_trial_buffs: bool,
) -> SeasonModel:
    data = load_season_expedition_data(season_id, start_grid_override=start_grid)
    pol, _ = season_rule_policy(season_id)
    wp = CANONICAL_PLAN if weekly_policy_name == CANONICAL_PLAN.policy else POLICY_OPTIMISTIC_100
    eng = RulesEngine(
        data, policy=pol, weekly_plan=wp, track_trial_buffs=track_trial_buffs
    )
    return SeasonModel.from_engine(eng, purchase_exp=0)


def _build_model_for_route(
    route_path: Path,
    season_id: int,
    *,
    track_trial_buffs: bool = True,
) -> tuple[SeasonModel, list[str]]:
    lines = route_path.read_text(encoding="utf-8-sig").splitlines()
    weekly_plan = detect_route_weekly_plan(lines)
    start_grid = detect_s25_route_start_grid(lines) if season_id == 25 else None
    model = _cached_model(
        season_id, start_grid, weekly_plan.policy, track_trial_buffs
    )
    return model, lines


def _assert_sim_matches_ref(sim: FastSim, ref: dict) -> None:
    assert sim.pure_exp == ref["pure_exp"]
    assert sim.exp == ref["exp"]
    assert sim.purchased_exp == ref["purchased_exp"]
    assert sim.level == ref["level"]
    assert sim.food == ref["food"]
    assert sim.conquest_points == ref["conquest_points"]
    assert sim.scrolls == ref["scrolls"]
    assert sim.occupied_count == ref["occupied_count"]
    assert sim.total_otm == ref["total_otm"]
    assert sim.has_bagua == ref["has_bagua"]
    assert sim.bagua_day == ref["bagua_day"]
    assert sim.has_konoha == ref["has_konoha"]
    assert sim.camp_food_gained == ref["camp_food_gained"]
    assert sim.war_merit_bonus == ref["war_merit_bonus"]
    assert sim.weekly_claimed_total == ref["weekly_claimed_total"]
    assert sim.day == ref["day"]
    assert sim.season_over == ref["season_over"]


@pytest.fixture(scope="module")
def s25_model() -> SeasonModel:
    return _cached_model(25, 5442, POLICY_OPTIMISTIC_100.policy, True)


# ---------------------------------------------------------------------------
# 1. Full-season & prefix parity against sealed RulesEngine across S23-S26
# ---------------------------------------------------------------------------


def test_full_season_live_engine_parity_s26():
    """Full 90-day live `FastSim` vs `verify_against_engine` + round-trip on S26."""
    model, lines = _build_model_for_route(ROUTES / "S26_Lv1_0Buy_64713.txt", 26)
    sim = replay_route_lines(model, lines)
    ref = verify_against_engine(model, lines)
    _assert_sim_matches_ref(sim, ref)
    assert (sim.pure_exp, sim.food, sim.occupied_count, sim.total_otm) == (64713, 14, 1032, 1242)
    assert (sim.bagua_day, sim.camp_food_gained, sim.war_merit_bonus) == (13, 3800, 2228)
    assert sim.season_over and sim.day == 91

    # Round-trip canonical lines emitted by FastSim itself
    sim2 = replay_route_lines(model, sim.lines)
    _assert_sim_matches_ref(sim2, ref)
    cand = sim.to_candidate("s26-check")
    assert cand.pure_exp == ref["pure_exp"]
    assert cand.food_left == ref["food_left"]
    assert cand.total_otm == ref["total_otm"]
    assert cand.occupied_count == ref["occupied_count"]
    assert cand.closed_days == 90
    assert cand.bagua_day == 13
    assert cand.camp_food == 3800
    assert cand.war_merit_bonus == 2228
    assert cand.tag == "s26-check"


@pytest.mark.parametrize(
    "filename,sid,track_trials,prefix_day,expected",
    [
        (
            "S25_Lv190_70203.txt",
            25,
            True,
            16,
            (70203, 4, 1144, 2242, 14, 3900, 2328, 97),
        ),
        (
            "S25_Lv1_0Buy_66878.txt",
            25,
            True,
            20,
            (66878, 0, 1071, 1100, 19, 3550, 2088, 97),
        ),
        (
            "S23_Lv190_67325.txt",
            23,
            False,
            10,
            (67325, 8, 1074, 1716, 8, 3950, 2820, 90),
        ),
    ],
)
def test_curated_routes_full_fast_sim_and_prefix_engine_parity(
    filename: str,
    sid: int,
    track_trials: bool,
    prefix_day: int,
    expected: tuple[int, int, int, int, int, int, int, int],
):
    """Verify full-season FastSim totals and live RulesEngine prefix parity on S23/S25."""
    model, lines = _build_model_for_route(
        ROUTES / filename, sid, track_trial_buffs=track_trials
    )
    sim = replay_route_lines(model, lines)
    pure_exp, food, occ, otm, bagua_day, camp_food, wm_bonus, closed_days = expected
    assert (sim.pure_exp, sim.food, sim.occupied_count, sim.total_otm) == (
        pure_exp, food, occ, otm,
    )
    assert (sim.bagua_day, sim.camp_food_gained, sim.war_merit_bonus) == (
        bagua_day, camp_food, wm_bonus,
    )
    assert sim.season_over and sim.day - 1 == closed_days

    # Live RulesEngine parity past Bagua, portals, camps, buy/unlocks, and scrolls
    prefix_sim = replay_route_lines(model, lines, stop_before_day=prefix_day)
    assert prefix_sim.day == prefix_day and not prefix_sim.season_over
    prefix_ref = verify_against_engine(model, prefix_sim.lines)
    _assert_sim_matches_ref(prefix_sim, prefix_ref)


def test_legacy_routes_strict_rejection_and_prefix_parity():
    """Confirm FastSim & RulesEngine reject identical legacy violations and match before them."""
    # 1. S24_Lv190_67112.txt: cross-portal Flying Raijin on Day 17 (2205 -> 4848)
    s24_model, s24_lines = _build_model_for_route(ROUTES / "S24_Lv190_67112.txt", 24)
    with pytest.raises(ValueError, match="SCROLL_TELEPORT"):
        replay_route_lines(s24_model, s24_lines)
    with pytest.raises(ValueError, match="4848 is not a legal FLYING_RAIJIN"):
        verify_against_engine(s24_model, s24_lines)
    s24_prefix = replay_route_lines(s24_model, s24_lines, stop_before_day=12)
    s24_ref = verify_against_engine(s24_model, s24_prefix.lines)
    _assert_sim_matches_ref(s24_prefix, s24_ref)
    assert s24_prefix.day == 12

    # 2. S23_Lv1_0Buy_65000.txt: plain-waypoint legacy split OTM rejected identically on Day 5
    s23_model, s23_lines = _build_model_for_route(
        ROUTES / "S23_Lv1_0Buy_65000.txt", 23, track_trial_buffs=False
    )
    with pytest.raises(ValueError, match="MOVE"):
        replay_route_lines(s23_model, s23_lines)
    with pytest.raises(ValueError, match="2721 is not a legal OWN_TERRITORY_MOVE"):
        verify_against_engine(s23_model, s23_lines)
    s23_prefix = replay_route_lines(s23_model, s23_lines, stop_before_day=5)
    s23_ref = verify_against_engine(s23_model, s23_prefix.lines)
    _assert_sim_matches_ref(s23_prefix, s23_ref)
    assert s23_prefix.day == 5

    # 3. S23_Lv190_67325.txt with track_trial_buffs=True: rejected at 7th trial
    s23_strict, s23_190_lines = _build_model_for_route(
        ROUTES / "S23_Lv190_67325.txt", 23, track_trial_buffs=True
    )
    with pytest.raises(ValueError, match="OCCUPY"):
        replay_route_lines(s23_strict, s23_190_lines)


# ---------------------------------------------------------------------------
# 2. Micro-mechanics unit tests
# ---------------------------------------------------------------------------


def test_owned_bfs_unowned_frontier_detour_and_reenterable_stops(s25_model: SeasonModel):
    sim = FastSim(s25_model)
    m = s25_model
    start = m.start_idx
    nbs = m.adj_indices[start]
    a, b = nbs[0], nbs[1]

    # Step onto unowned frontier `a` without occupying it
    assert sim.step_walk(0, a)
    assert sim.food == m.starting_food - m.move_unoccupied_food
    assert sim.total_otm == 0
    assert not ((sim.occupied_mask >> a) & 1)

    # From unowned `a`, owned_bfs steps into adjacent owned `start` at dist 1
    bfs = sim.owned_bfs(a)
    assert bfs == {a: 0, start: 1}

    # CONTINUOUS_EXPANSION from unowned `a` is illegal; OTM detour a -> start -> b costs 10 + 50
    assert not sim.step_walk(0, b, family="CONTINUOUS_EXPANSION")
    moves = sim.reachable_walk_moves(0)
    assert moves[b] == (m.move_occupied_food + m.move_unoccupied_food, "OWN_TERRITORY_MOVE")
    assert start not in moves  # ordinary occupied tile is not re-enterable
    assert sim.step_walk(0, b)
    assert sim.total_otm == m.move_occupied_food
    _assert_sim_matches_ref(sim, verify_against_engine(m, sim.lines))

    # Re-enterable occupied 305/901 tile IS allowed as walk destination
    tr_idx = m.training_indices[0]
    tr_nb = m.adj_indices[tr_idx][0]
    sim2 = FastSim(m)
    sim2.occupied_mask |= (1 << tr_idx) | (1 << tr_nb)
    sim2.occupied_count += 2
    sim2.teams[0].tile_idx = tr_nb
    moves2 = sim2.reachable_walk_moves(0)
    assert moves2[tr_idx] == (m.move_occupied_food, "OWN_TERRITORY_MOVE")


def test_flying_raijin_connected_component_strict_no_cross_portal(s25_model: SeasonModel):
    m = s25_model
    sim = FastSim(m)
    u, v = m.portal_pairs[0]
    u_nb = m.adj_indices[u][0]
    v_nb = m.adj_indices[v][0]
    assert m.component_id[u] != m.component_id[v] or u_nb != v_nb

    # Occupy portal pair `(u, v)` + `u_nb` in u's component; place team on `u`
    sim.occupied_mask = (1 << u) | (1 << u_nb) | (1 << v)
    sim.occupied_count = 3
    sim.activated_portal_mask = 1 << m.portal_group_idx[u]
    sim.teams[0].tile_idx = u
    targets = set(sim.legal_flying_targets(0))

    assert u not in targets
    # Neighbor of `u_nb` (same hex component) IS legal; remote portal `v` and its neighbor are NOT
    u_frontier = next(nb for nb in m.adj_indices[u_nb] if not ((sim.occupied_mask >> nb) & 1))
    assert u_frontier in targets
    assert v not in targets
    if v_nb not in m.adj_indices[u] and v_nb not in m.adj_indices[u_nb]:
        assert v_nb not in targets
        assert not sim.step_scroll(0, v_nb)

    # Flying from an unoccupied tile is illegal
    sim_unocc = sim.clone()
    sim_unocc.occupied_mask &= ~(1 << u)
    assert sim_unocc.legal_flying_targets(0) == []

    # Legal flight costs 0 food, 0 AP, 0 buff charges, -1 scroll
    sim.teams[0].push_buff(BUFF_KIND_WAR_MERIT, 2)
    food_before, ap_before = sim.food, sim.teams[0].ap
    assert sim.step_scroll(0, u_frontier)
    assert sim.scrolls == m.starting_scrolls - 1
    assert sim.food == food_before and sim.teams[0].ap == ap_before
    assert sim.teams[0].buff_remaining(BUFF_KIND_WAR_MERIT) == 2
    assert sim.legal_flying_targets(0) == []  # 0 scrolls left


def test_portal_activation_and_buff_consumption_every_hop(s25_model: SeasonModel):
    m = s25_model
    sim = FastSim(m)
    u, v = m.portal_pairs[0]
    sim.teams[0].tile_idx = u
    sim.teams[0].push_buff(BUFF_KIND_SWIFT, 3)
    sim.teams[0].push_buff(BUFF_KIND_WAR_MERIT, 2)
    assert not sim.can_resolve_current_tile(0)  # 305 cannot use OCCUPY

    # First hop activates both endpoints and consumes 1 from each held kind
    assert sim.step_portal(0)
    assert sim.teams[0].tile_idx == v
    assert (sim.occupied_mask >> u) & 1 and (sim.occupied_mask >> v) & 1
    assert (sim.activated_portal_mask >> m.portal_group_idx[u]) & 1
    assert sim.teams[0].buff_remaining(BUFF_KIND_SWIFT) == 2
    assert sim.teams[0].buff_remaining(BUFF_KIND_WAR_MERIT) == 1

    # Return hop on ALREADY-ACTIVATED pair STILL consumes 1 from each held kind
    assert sim.step_portal(0)
    assert sim.teams[0].tile_idx == u
    assert sim.teams[0].buff_remaining(BUFF_KIND_SWIFT) == 1
    assert sim.teams[0].buff_remaining(BUFF_KIND_WAR_MERIT) == 0


def test_swift_zero_ap_additive_discounts_and_watchtower_fifo(s25_model: SeasonModel):
    # Default policy: Swift allows 0 raw AP & GRANT_AFTER_CONSUME
    m = s25_model
    sim = FastSim(m)
    wt_idx = m.watchtower_indices[0]
    wt = m.watchtower_by_idx[wt_idx]
    sim.bagua_mask = sum(m.bagua_badge_bits_by_id.values())
    assert sim.has_bagua
    sim.teams[0].tile_idx = wt_idx
    sim.teams[0].ap = 0
    sim.teams[0].push_buff(BUFF_KIND_SWIFT, 2)
    sim.teams[0].push_buff(BUFF_KIND_SUPPLY, 3)
    sim.teams[0].push_buff(BUFF_KIND_SUPPLY, 2)
    assert sim.can_resolve_current_tile(0)

    food_before = sim.food
    expected_cost = m.challenge_food(wt_idx, has_bagua=True, has_supply=True)
    assert expected_cost == int(round(m.base_challenge_food[wt_idx] * (1.0 + m.bagua_challenge_mod + m.supply_challenge_mod)))
    assert sim.resolve_current_tile(0)
    assert food_before - sim.food == expected_cost
    assert sim.teams[0].ap == 0
    # FIFO decrement on pre-existing buffs ONLY; newly granted tower buff untouched
    if wt.buff_kind == BUFF_KIND_SWIFT:
        assert sim.teams[0].buff_queues[BUFF_KIND_SWIFT] == [1, wt.charges]
        assert sim.teams[0].buff_queues[BUFF_KIND_SUPPLY] == [2, 2]
    elif wt.buff_kind == BUFF_KIND_SUPPLY:
        assert sim.teams[0].buff_queues[BUFF_KIND_SWIFT] == [1]
        assert sim.teams[0].buff_queues[BUFF_KIND_SUPPLY] == [2, 2, wt.charges]
    else:
        assert sim.teams[0].buff_queues[BUFF_KIND_SWIFT] == [1]
        assert sim.teams[0].buff_queues[BUFF_KIND_SUPPLY] == [2, 2]
        assert sim.teams[0].buff_queues[BUFF_KIND_WAR_MERIT] == [wt.charges]

    # Alternative policies: REQUIRE_RAW_ACTION & CONSUME_ON_ACQUISITION
    data = load_season_expedition_data(25)
    alt_pol = RulePolicy(
        swift_zero=SwiftZeroPolicy.REQUIRE_RAW_ACTION,
        buff_acquisition=BuffAcquisitionOrder.CONSUME_ON_ACQUISITION,
    )
    alt_model = SeasonModel.from_engine(RulesEngine(data, policy=alt_pol))
    sim_alt = FastSim(alt_model)
    sim_alt.teams[0].tile_idx = wt_idx
    sim_alt.teams[0].ap = 0
    sim_alt.teams[0].push_buff(BUFF_KIND_SWIFT, 2)
    assert not sim_alt.can_resolve_current_tile(0)  # blocked at raw AP 0
    sim_alt.teams[0].ap = 1
    assert sim_alt.resolve_current_tile(0)
    assert sim_alt.teams[0].ap == 1  # Swift still waives the decrement once admitted
    if wt.buff_kind == BUFF_KIND_WAR_MERIT:
        assert sim_alt.teams[0].buff_queues[BUFF_KIND_WAR_MERIT] == [wt.charges - 1]


def test_camp_scroll_boss_trial_cap_training_and_merchant(s25_model: SeasonModel):
    m = s25_model
    sim = FastSim(m)

    # 1. Camp: 0 food, 0 AP -> +1 AP (capped at max_action_storage) & +camp_food_by_day[day]
    camp_idx = m.camp_indices[0]
    sim.teams[0].tile_idx = camp_idx
    sim.teams[0].ap = m.max_action_storage
    sim.food = 0
    assert sim.resolve_current_tile(0)
    assert sim.teams[0].ap == m.max_action_storage
    assert sim.food == m.camp_food_by_day[1]
    assert sim.camp_food_gained == m.camp_food_by_day[1]

    # 2. Scroll Boss: grants +1 scroll capped at max_scrolls
    scroll_boss = next(i for i in m.boss_indices if m.grants_scroll[i])
    sim.food = 1000
    sim.scrolls = m.max_scrolls - 1
    sim.teams[0].tile_idx = scroll_boss
    assert sim.resolve_current_tile(0)
    assert sim.scrolls == m.max_scrolls
    scroll_boss_2 = next(i for i in m.boss_indices if m.grants_scroll[i] and i != scroll_boss)
    sim.teams[0].tile_idx = scroll_boss_2
    assert sim.resolve_current_tile(0)
    assert sim.scrolls == m.max_scrolls  # capped

    # 3. Trial 6-cap enforcement when track_trial_buffs is True
    sim.teams[0].trial_count = m.max_trial_buffs_per_team
    trial_idx = next(i for i in m.trial_indices if m.trial_buff_id[i] is not None)
    sim.teams[0].tile_idx = trial_idx
    assert not sim.can_resolve_current_tile(0)
    assert not sim.resolve_current_tile(0)

    # 4. Training (901): 0 food, 0 AP, War Merit bonus, consumes 1 buff charge once
    tr_idx = m.training_indices[0]
    sim.teams[0].tile_idx = tr_idx
    sim.teams[0].ap = 0
    sim.food = 0
    sim.teams[0].push_buff(BUFF_KIND_WAR_MERIT, 2)
    exp_before = sim.exp
    assert sim.resolve_current_tile(0)
    expected_wm = (m.training_full_exp * m.war_merit_percent) // PERCENT_BASE
    assert sim.exp - exp_before == m.training_full_exp + expected_wm
    assert sim.teams[0].buff_remaining(BUFF_KIND_WAR_MERIT) == 1
    assert not sim.can_resolve_current_tile(0)  # already cleared

    # 5. Merchant (302): requires conquest_points >= merchant_price, Swift works at 0 AP
    merch_idx = m.merchant_indices[0]
    sim.teams[0].tile_idx = merch_idx
    sim.conquest_points = m.merchant_price - 1
    sim.teams[0].push_buff(BUFF_KIND_SWIFT, 1)
    assert not sim.can_resolve_current_tile(0)
    sim.conquest_points = m.merchant_price
    assert sim.resolve_current_tile(0)
    assert sim.conquest_points == 0
    assert (sim.traded_mask >> merch_idx) & 1
    assert not sim.can_resolve_current_tile(0)


def test_buy_level_weekly_atomic_patrol_konoha_and_terminal_close():
    m = _cached_model(25, 5442, CANONICAL_PLAN.policy, True)
    sim = FastSim(m)

    # Patrol blocked below 5 occupied tiles; portal counts for admission, excluded from pool
    assert not sim.patrol()
    non_portals = [i for i in range(m.num_tiles) if m.patrol_points[i] > 0 and i != m.start_idx][:3]
    portal_ep = m.portal_pairs[0][0]
    for i in non_portals:
        sim.occupied_mask |= 1 << i
        sim.occupied_count += 1
    assert sim.occupied_count == 4 and not sim.patrol()
    sim.occupied_mask |= 1 << portal_ep
    sim.occupied_count += 1
    assert sim.occupied_count == 5

    # Konoha 3-badge set adds floor(base * 10 / 100)
    sim.konoha_mask = sum(m.konoha_badge_bits_by_id.values())
    assert sim.has_konoha
    expected_base = sum(m.patrol_points[i] for i in [m.start_idx, *non_portals])
    assert sim.patrol()
    assert sim.conquest_points == expected_base + (expected_base * m.konoha_patrol_bonus_percent) // PERCENT_BASE
    assert sim.daily_patrol_flags == 0 and not sim.patrol()

    # Atomic weekly claim under CANONICAL_PLAN (100, 100, 100, 200) without War Merit
    sim.teams[0].push_buff(BUFF_KIND_WAR_MERIT, 2)
    assert not sim.claim_weekly(300)
    assert sim.claim_weekly(200)
    assert sim.weekly_pool == (100, 100, 100)
    assert sim.exp == 200 and sim.war_merit_bonus == 0
    assert sim.teams[0].buff_remaining(BUFF_KIND_WAR_MERIT) == 2

    # Buy level on Day 1 unlocks T1 on active team's tile; fails on Day 2
    assert sim.buy_level(0, 1900)
    assert sim.purchased_exp == 1900 and sim.pure_exp == 200
    assert sim.teams[1].unlocked and sim.teams[1].tile_idx == sim.teams[0].tile_idx
    assert sim.teams[1].ap == m.new_team_spawn_actions
    assert sim.select_team(1) and sim.current_team_id == 1

    # Clone deep isolation
    dup = sim.clone(copy_lines=False)
    assert dup.lines == []
    dup.teams[0].push_buff(BUFF_KIND_SWIFT, 5)
    dup.teams[0].trial_buffs.append(99)
    assert sim.teams[0].buff_remaining(BUFF_KIND_SWIFT) == 0
    assert sim.teams[0].trial_buffs == []

    # Ordinary rollover vs terminal season close (zero grants on last day)
    assert sim.end_day()
    assert sim.day == 2 and not sim.buy_level(0, 100)  # Day 1 only
    sim.close_season()
    assert sim.season_over and sim.day == m.season_days + 1
    food_at_close = sim.food
    assert not sim.end_day()
    assert not sim.patrol()
    assert not sim.claim_weekly(100)
    assert sim.food == food_at_close

    # Verify terminal day end_day grants ZERO food, ZERO AP, ZERO patrol flag
    sim_last = FastSim(m)
    sim_last.day = m.season_days
    sim_last.food = 77
    sim_last.daily_patrol_flags = 0
    sim_last.teams[0].ap = 0
    sim_last.weekly_pool = ()
    assert sim_last.end_day()
    assert sim_last.season_over and sim_last.day == m.season_days + 1
    assert sim_last.food == 77 and sim_last.teams[0].ap == 0 and sim_last.daily_patrol_flags == 0
    assert sim_last.weekly_pool == ()
