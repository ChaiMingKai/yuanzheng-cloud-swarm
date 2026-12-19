"""End-to-end exact oracle & zero-seed solver certification for Torture Maps A (`T1a..T3`)."""
from __future__ import annotations

import pytest

from solver import SearchBudget, SeasonModel
from solver.bounds import admissible_upper_bound
from solver.fast_sim import FastSim, replay_route_lines, verify_against_engine
from solver.lns import run_anytime_search
from tests.torture_maps_a import (
    T1A_LATE_BAGUA,
    T1B_SKIP_BAGUA_FOREVER,
    T2_PORTAL_LABYRINTH_11PAIRS,
    T3_CROSS_ISLAND_RELAY_AND_PENINSULA_DOUBLEBACK,
    TORTURE_MAPS_A,
    TORTURE_MAPS_A_BY_NAME,
    TortureMapSpecA,
    inspect_route_mechanics,
)


def _assert_counterintuitive_property(case: TortureMapSpecA, audit: dict) -> None:
    if case.name == "T1a_late_bagua":
        assert audit["has_bagua"] is True
        assert audit["bagua_day"] is not None and audit["bagua_day"] >= 28, (
            f"Expected late Bagua completion on Day >= 28, got {audit['bagua_day']}"
        )
    elif case.name == "T1b_skip_bagua_forever":
        assert audit["has_bagua"] is False and audit["bagua_day"] is None, (
            f"Expected Bagua skipped forever, got has_bagua={audit['has_bagua']}, day={audit['bagua_day']}"
        )
    elif case.name == "T2_portal_labyrinth_11pairs":
        assert audit["activated_portals"] >= 10, (
            f"Expected >= 10 activated portal pairs, got {audit['activated_portals']}"
        )
        assert audit["bidirectional_portal_pairs"] >= 1 and audit["reused_portal_hops"] >= 2, (
            f"Expected bidirectional hops across already-activated portals, got {audit}"
        )
    elif case.name == "T3_cross_island_relay_and_peninsula_doubleback":
        assert audit["cross_team_shared_tiles_count"] >= 6, (
            f"Expected cross-team OTM bridge sharing, got {audit['cross_team_shared_tiles_count']}"
        )
        assert audit["single_team_revisit_otm_moves"] >= 1 and audit["max_single_team_tile_visits"] >= 2, (
            f"Expected single-team Y-peninsula OTM double-back revisit >= 2, got {audit}"
        )


@pytest.mark.parametrize("case", TORTURE_MAPS_A, ids=[c.name for c in TORTURE_MAPS_A])
def test_torture_a_map_geometry_witness_and_bounds(case: TortureMapSpecA) -> None:
    eng = case.build_engine()
    model = SeasonModel.from_engine(eng, case.purchase_exp)
    assert 25 <= model.num_tiles <= 40
    assert 25 <= model.season_days <= 35

    witness = case.build_witness_route(eng)
    audit = inspect_route_mechanics(eng, witness, purchase_exp=case.purchase_exp)
    assert audit["pure_exp"] == case.expected_optimal_pure_exp
    assert audit["season_over"] is True
    assert audit["closed_days"] == model.season_days
    _assert_counterintuitive_property(case, audit)

    sim_replayed = replay_route_lines(model, witness)
    eng_summary = verify_against_engine(model, witness)
    assert sim_replayed.pure_exp == eng_summary["pure_exp"] == case.expected_optimal_pure_exp
    assert sim_replayed.food == eng_summary["food_left"] == audit["food_left"]
    assert sim_replayed.total_otm == eng_summary["total_otm"] == audit["total_otm_food"]
    assert sim_replayed.war_merit_bonus == eng_summary["war_merit_bonus"] == audit["war_merit_bonus"]

    budget = SearchBudget.preset("ci")
    root_sim = FastSim(model)
    if case.purchase_exp > 0:
        assert root_sim.buy_level(0, case.purchase_exp)
    assert admissible_upper_bound(root_sim, budget) >= case.expected_optimal_pure_exp


def test_torture_a_structural_suboptimality_of_human_biases() -> None:
    # 1. T1a structural proof: any route completing Bagua on Day <= 27 burns 1 of T0's 10
    #    War Merit charges on B8 (+14 WM) instead of M10 (+200 WM), losing >= 186 EXP.
    eng_1a = T1A_LATE_BAGUA.build_engine()
    m_1a = SeasonModel.from_engine(eng_1a, 0)
    max_base_exp = sum(m_1a.resolve_base_exp[i] for i in range(m_1a.num_tiles) if i != m_1a.start_idx)
    max_weekly_exp = sum(m_1a.weekly_fresh_pool) * (1 + len(m_1a.weekly_refresh_days))
    wm_sorted = sorted(
        (m_1a.resolve_wm_bonus_exp[i] for i in range(m_1a.num_tiles) if i != m_1a.start_idx and i not in m_1a.watchtower_indices),
        reverse=True,
    )
    theoretical_ceiling_1a = max_base_exp + max_weekly_exp + sum(wm_sorted[:10])
    assert theoretical_ceiling_1a == T1A_LATE_BAGUA.expected_optimal_pure_exp == 3323
    # Day 27 cumulative base food (696 + 26 * 52 = 2048) < 2050 needed to reach M9 & unlock T1!
    max_day27_food_without_camps = m_1a.starting_food + 26 * m_1a.daily_food_for_level(1)
    assert max_day27_food_without_camps == 2048 < 2050
    b8_idx = m_1a.tile_to_idx[2018]
    m10_idx = m_1a.tile_to_idx[2920]
    early_bagua_ceiling = theoretical_ceiling_1a - (m_1a.resolve_wm_bonus_exp[m10_idx] - m_1a.resolve_wm_bonus_exp[b8_idx])
    assert early_bagua_ceiling == 3137 < T1A_LATE_BAGUA.expected_optimal_pure_exp

    # 2. T1b structural proof: collecting all 8 Bagua badges requires >= 2,752 food before
    #    any North H-tile gets discounted, leaving <= 543 food (<= 3 H-tiles) -> <= 1,265 EXP < 1,580.
    eng_1b = T1B_SKIP_BAGUA_FOREVER.build_engine()
    m_1b = SeasonModel.from_engine(eng_1b, 0)
    total_season_food_1b = m_1b.starting_food + (m_1b.season_days - 1) * m_1b.daily_food_for_level(1)
    min_pre_bagua_spend_1b = 7 * 190 + 9 * 150 + 72
    rem_after_bagua_1b = total_season_food_1b - min_pre_bagua_spend_1b
    max_post_h_tiles = rem_after_bagua_1b // 152
    max_8badge_exp = 7 * 55 + 9 * 35 + max_post_h_tiles * 55 + 400
    assert max_8badge_exp == 1265 < T1B_SKIP_BAGUA_FOREVER.expected_optimal_pure_exp == 1580


_ORACLE_CACHE_A: dict[str, tuple] = {}


def _get_oracle_for_map(map_name: str):
    cached = _ORACLE_CACHE_A.get(map_name)
    if cached is not None:
        return cached
    from tests.exact_oracle import solve_exact_oracle

    case = TORTURE_MAPS_A_BY_NAME[map_name]
    eng = case.build_engine()
    res = solve_exact_oracle(
        eng,
        purchase_exp=case.purchase_exp,
        max_seconds=8.0,
    )
    _ORACLE_CACHE_A[map_name] = (eng, res)
    return eng, res


@pytest.mark.parametrize("map_name", [c.name for c in TORTURE_MAPS_A])
def test_torture_a_exact_oracle_certification(map_name: str) -> None:
    case = TORTURE_MAPS_A_BY_NAME[map_name]
    eng, oracle = _get_oracle_for_map(map_name)
    assert oracle.solve_seconds <= 8.0, f"{map_name} oracle took {oracle.solve_seconds:.2f}s > 8.0s"
    assert oracle.optimal_pure_exp == case.expected_optimal_pure_exp, (
        f"{map_name}: oracle={oracle.optimal_pure_exp} != expected={case.expected_optimal_pure_exp}"
    )
    audit = inspect_route_mechanics(eng, oracle.route_lines, purchase_exp=case.purchase_exp)
    assert audit["pure_exp"] == oracle.optimal_pure_exp
    _assert_counterintuitive_property(case, audit)


def test_torture_a_counterfactual_constrained_oracle() -> None:
    from tests.exact_oracle import solve_exact_oracle

    eng_1a, oracle_1a = _get_oracle_for_map("T1a_late_bagua")
    early_1a = solve_exact_oracle(
        eng_1a,
        purchase_exp=T1A_LATE_BAGUA.purchase_exp,
        max_bagua_day=24,
        max_seconds=8.0,
    )
    assert early_1a.optimal_pure_exp == 3137 < oracle_1a.optimal_pure_exp

    eng_1b, oracle_1b = _get_oracle_for_map("T1b_skip_bagua_forever")
    forced_bagua_1b = solve_exact_oracle(
        eng_1b,
        purchase_exp=T1B_SKIP_BAGUA_FOREVER.purchase_exp,
        require_bagua=True,
        max_seconds=8.0,
    )
    assert forced_bagua_1b.optimal_pure_exp == 1265 < oracle_1b.optimal_pure_exp


@pytest.mark.parametrize("map_name", [c.name for c in TORTURE_MAPS_A])
def test_torture_a_zero_seed_solver_matches_exact_oracle(map_name: str) -> None:
    case = TORTURE_MAPS_A_BY_NAME[map_name]
    eng, oracle = _get_oracle_for_map(map_name)
    model = SeasonModel.from_engine(eng, case.purchase_exp)
    budget = SearchBudget.preset("ci", total_seconds=2.5)

    candidates = run_anytime_search(model, budget)

    assert candidates, f"{map_name}: solver returned empty candidate list"
    best = candidates[0]
    assert best.pure_exp == oracle.optimal_pure_exp, (
        f"{map_name}: solver={best.pure_exp} < oracle={oracle.optimal_pure_exp} "
        f"(gap={oracle.optimal_pure_exp - best.pure_exp})"
    )
    audit = inspect_route_mechanics(eng, best.lines, purchase_exp=case.purchase_exp)
    assert audit["pure_exp"] == oracle.optimal_pure_exp
    assert audit["season_over"] is True
    assert audit["closed_days"] == model.season_days
    _assert_counterintuitive_property(case, audit)
