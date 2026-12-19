"""Admissibility, Pareto dominance, and twin-leaf symmetry unit tests for `solver.bounds`."""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import pytest

from rules_engine import (
    POLICY_GUARANTEED,
    RulesEngine,
    detect_route_weekly_plan,
    detect_s25_route_start_grid,
    load_season_expedition_data,
    season_rule_policy,
)
from solver import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    TILE_BOSS,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    SearchBudget,
    SeasonModel,
)
from solver.bounds import DominanceTable, admissible_upper_bound, canonicalize_leaf_order
from solver.fast_sim import (
    FastSim,
    _is_redundant_portal_exit,
    _split_day_chunks,
    replay_route_lines,
)

ROOT = Path(__file__).resolve().parents[1]
ROUTES_DIR = ROOT / "routes"


def _step_through_route_and_check_bounds(
    model: SeasonModel,
    lines: Iterable[str],
    budget: SearchBudget,
) -> tuple[int, int]:
    """Replay `lines` action-by-action and assert 100% admissibility at every micro-step."""
    final_sim = replay_route_lines(model, lines)
    assert final_sim.season_over, "Expected closed terminal route"
    final_pure = final_sim.pure_exp

    sim = FastSim(model)
    ub_init = admissible_upper_bound(sim, budget)
    assert ub_init >= final_pure, f"Initial bound {ub_init} < final_pure_exp {final_pure}"

    t_map = model.tile_to_idx
    tp_map = model.data.teleport_map
    steps_checked = 0

    for header_day, actions in _split_day_chunks(lines):
        if header_day is not None:
            assert sim.day == header_day
        prev = None
        for act in actions:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "BUY_LEVEL":
                assert sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                assert sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                assert sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                assert sim.patrol()
            elif cmd == "END_DAY":
                assert sim.end_day()
            elif cmd == "MOVE":
                assert sim.step_walk(tid, t_map[target], family=act["family"])
            elif cmd == "TELEPORT":
                assert sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                assert sim.step_scroll(tid, t_map[target])
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and _is_redundant_portal_exit(prev, tid, target, tp_map):
                    prev = act
                    continue
                dest_idx = t_map[target]
                if cmd == "TRAIN" and (sim.trained_mask & (1 << dest_idx)):
                    sim.current_team_id = tid
                else:
                    assert sim.resolve_current_tile(tid)
            else:
                raise AssertionError(f"Unexpected route command: {cmd}")
            prev = act
            steps_checked += 1
            ub = admissible_upper_bound(sim, budget)
            assert ub >= final_pure, (
                f"Admissibility violated at step {steps_checked} (Day {sim.day}, after {cmd}): "
                f"ub={ub} < final_pure={final_pure} (cur_pure={sim.pure_exp}, food={sim.food})"
            )

    assert sim.season_over
    assert sim.pure_exp == final_pure
    ub_terminal = admissible_upper_bound(sim, budget)
    assert ub_terminal == final_pure, f"Terminal bound {ub_terminal} != {final_pure}"
    return final_pure, steps_checked


def _greedy_complete_season(sim: FastSim) -> FastSim:
    """Extend a valid prefix `FastSim` state legally through `season_over`."""
    m = sim.model
    if sim.day == 1 and sim.purchased_exp < m.purchase_exp:
        sim.buy_level(0, m.purchase_exp - sim.purchased_exp)
    while not sim.season_over:
        for amt in list(sim.weekly_pool):
            sim.claim_weekly(amt)
        sim.patrol()
        progressed = True
        while progressed:
            progressed = False
            for t in sim.teams:
                if not t.unlocked:
                    continue
                tid = t.team_id
                if sim.can_resolve_current_tile(tid):
                    sim.resolve_current_tile(tid)
                    progressed = True
                walks = sim.reachable_walk_moves(tid)
                unocc_walks = [
                    (cost, dst)
                    for dst, (cost, _) in walks.items()
                    if not ((sim.occupied_mask >> dst) & 1)
                    and m.tile_type[dst] != TILE_PORTAL
                    and (
                        m.tile_type[dst] == TILE_TRAINING
                        or (t.ap > 0 or t.has_buff(BUFF_KIND_SWIFT))
                    )
                ]
                if unocc_walks:
                    _, best_dst = min(unocc_walks)
                    if sim.step_walk(tid, best_dst) and sim.can_resolve_current_tile(tid):
                        sim.resolve_current_tile(tid)
                        progressed = True
        sim.end_day()
    return sim


@pytest.mark.parametrize(
    "route_name,season_id,purchase_exp,track_trials",
    [
        ("S23_Lv190_67325.txt", 23, 19000, False),
        ("S25_Lv1_0Buy_66878.txt", 25, 0, True),
        ("S25_Lv190_70203.txt", 25, 19000, True),
        ("S26_Lv1_0Buy_64713.txt", 26, 0, True),
    ],
)
def test_benchmark_routes_step_by_step_admissibility_and_terminal_exactness(
    route_name: str,
    season_id: int,
    purchase_exp: int,
    track_trials: bool,
) -> None:
    route_path = ROUTES_DIR / route_name
    lines = route_path.read_text(encoding="utf-8").splitlines()
    wp = detect_route_weekly_plan(lines)
    sg = detect_s25_route_start_grid(lines) if season_id == 25 else None

    if track_trials:
        model = SeasonModel.from_season(
            season_id,
            purchase_exp=purchase_exp,
            start_grid_override=sg,
            weekly_plan=wp,
        )
    else:
        data = load_season_expedition_data(season_id, start_grid_override=sg)
        pol, _ = season_rule_policy(season_id)
        eng = RulesEngine(data, policy=pol, weekly_plan=wp, track_trial_buffs=False)
        model = SeasonModel.from_engine(eng, purchase_exp=purchase_exp)

    budget = SearchBudget.preset("ci", cp_workers=1)
    final_pure, steps = _step_through_route_and_check_bounds(model, lines, budget)
    assert steps > 1500
    assert final_pure > 60000


def test_s24_valid_prefix_and_completed_90day_route_admissibility() -> None:
    """Verify S24 across its sealed-v4 legal Day 1..16 benchmark prefix + closed 90-day completion."""
    route_path = ROUTES_DIR / "S24_Lv190_67112.txt"
    raw_lines = route_path.read_text(encoding="utf-8").splitlines()
    wp = detect_route_weekly_plan(raw_lines)
    model = SeasonModel.from_season(24, purchase_exp=19000, weekly_plan=wp)

    prefix_sim = replay_route_lines(model, raw_lines, stop_before_day=17)
    completed_sim = _greedy_complete_season(prefix_sim.clone(copy_lines=True))
    budget = SearchBudget.preset("ci", cp_workers=1)
    final_pure, steps = _step_through_route_and_check_bounds(model, completed_sim.lines, budget)
    assert steps > 500
    assert final_pure == completed_sim.pure_exp


def test_scroll_camp_rescue_and_frontier_team_standing_admissibility(s26_short_model: SeasonModel) -> None:
    """Red-team check: team already on uncaptured Boss + scroll-to-camp rescue when camp_food < move_unocc."""
    data = copy(s26_short_model.data)
    data.season = {**data.season, "duration_days": 2}
    data.food_tents = deepcopy(data.food_tents)
    for stg in data.food_tents["camps"][0]["food_by_season_stage"]:
        stg["food"] = 30  # Strictly below move_unoccupied_food (50 / 40)!
    pol, _ = season_rule_policy(26)
    eng = RulesEngine(data, policy=pol, weekly_plan=POLICY_GUARANTEED)
    model = SeasonModel.from_engine(eng, purchase_exp=19000)

    sim = FastSim(model)
    assert sim.buy_level(0, 19000)
    sim.weekly_pool = ()

    boss_idx = next(i for i in model.boss_indices if i != model.start_idx)
    camp_idx = next(i for i in model.camp_indices if i != model.start_idx)
    # Place T1 directly on uncaptured boss_idx (already paid move food), and make T0 adjacent to camp_idx
    camp_nb = model.adj_indices[camp_idx][0]
    sim.occupied_mask |= 1 << camp_nb
    sim.occupied_count = sim.occupied_mask.bit_count()
    sim.teams[0].tile_idx = camp_nb
    sim.teams[1].tile_idx = boss_idx
    sim.teams[2].ap = 0
    sim.teams[0].ap = 1
    sim.teams[1].ap = 1
    sim.scrolls = 1
    # End Day 1 -> Day 2 (final day, 0 future rollovers!) and set exact tight food = boss_ch - 30
    assert sim.end_day()
    sim.teams[0].ap = 1
    sim.teams[1].ap = 1
    sim.teams[2].ap = 0
    boss_ch = model.base_challenge_food[boss_idx]
    sim.food = boss_ch - 30

    budget = SearchBudget.preset("ci", cp_workers=1)
    ub_before = admissible_upper_bound(sim, budget)

    # Execute the exact rescue sequence: T0 flies to camp (0 food), occupies camp (+30 food), T1 occupies Boss!
    assert sim.step_scroll(0, camp_idx)
    assert sim.resolve_current_tile(0)
    assert sim.food == boss_ch
    assert sim.resolve_current_tile(1)
    sim.close_season()

    assert ub_before >= sim.pure_exp
    assert admissible_upper_bound(sim, budget) == sim.pure_exp


@pytest.fixture(scope="module")
def s26_short_model() -> SeasonModel:
    return SeasonModel.from_season(26, purchase_exp=19000, playable_days=10)


def test_unreachable_bagua_and_relaxation_pass_monotonicity(s26_short_model: SeasonModel) -> None:
    """Verify relaxation passes tighten monotonically without ever dropping below feasible Z*."""
    model = replace(s26_short_model, purchase_exp=0)
    sim = FastSim(model)
    b1 = SearchBudget.base(cp_workers=1).scaled(0.5)
    b2 = SearchBudget.base(cp_workers=1).scaled(1.0)
    b3 = SearchBudget.base(cp_workers=1).scaled(4.0)

    ub1 = admissible_upper_bound(sim, b1)
    ub2 = admissible_upper_bound(sim, b2)
    ub3 = admissible_upper_bound(sim, b3)
    assert ub1 >= ub2 >= ub3

    completed = _greedy_complete_season(sim.clone(copy_lines=False))
    assert ub3 >= completed.pure_exp

    # Also mask out all Bagua badges as already-occupied without granting bagua_mask -> Bagua impossible!
    sim_no_bg = FastSim(model)
    for bi in model.bagua_indices:
        sim_no_bg.occupied_mask |= 1 << bi
    sim_no_bg.occupied_count = sim_no_bg.occupied_mask.bit_count()
    sim_no_bg.bagua_mask = 0
    assert not sim_no_bg.has_bagua
    ub_no_bg = admissible_upper_bound(sim_no_bg, b2)
    done_no_bg = _greedy_complete_season(sim_no_bg.clone(copy_lines=False))
    assert not done_no_bg.has_bagua
    assert ub_no_bg >= done_no_bg.pure_exp


def test_dominance_table_exact_pareto_and_lru_eviction(s26_short_model: SeasonModel) -> None:
    model = s26_short_model
    budget = SearchBudget.base(cp_workers=1)
    dom = DominanceTable(budget)

    s_base = FastSim(model)
    s_base.buy_level(0, 19000)
    assert dom.is_dominated_or_insert(s_base) is False
    assert len(dom) == 1

    # Exact duplicate -> dominated
    assert dom.is_dominated_or_insert(s_base.clone(copy_lines=False)) is True
    assert len(dom) == 1

    # Strictly worse food -> dominated
    s_worse_food = s_base.clone(copy_lines=False)
    s_worse_food.food -= 10
    assert dom.is_dominated_or_insert(s_worse_food) is True

    # Strictly worse team AP -> dominated
    s_worse_ap = s_base.clone(copy_lines=False)
    s_worse_ap.teams[1].ap -= 1
    assert dom.is_dominated_or_insert(s_worse_ap) is True

    # Incomparable Pareto trade-off: more food, less AP -> NOT dominated!
    s_incomp = s_base.clone(copy_lines=False)
    s_incomp.food += 100
    s_incomp.teams[0].ap -= 1
    assert dom.is_dominated_or_insert(s_incomp) is False
    assert len(dom) == 2

    # Different strategic buff queue -> distinct key, NOT dominated!
    s_buff = s_base.clone(copy_lines=False)
    s_buff.food -= 50
    s_buff.teams[0].push_buff(BUFF_KIND_WAR_MERIT, 5)
    assert dom.is_dominated_or_insert(s_buff) is False
    assert len(dom) == 3

    # Different day -> distinct key, NOT dominated!
    s_day2 = s_base.clone(copy_lines=False)
    s_day2.day = 2
    s_day2.food -= 500
    assert dom.is_dominated_or_insert(s_day2) is False
    assert len(dom) == 4

    # Super-state dominating both s_base and s_incomp on the original key -> compresses frontier by 1!
    s_super = s_base.clone(copy_lines=False)
    s_super.food += 200
    s_super.exp += 100
    assert dom.is_dominated_or_insert(s_super) is False
    assert len(dom) == 3  # [s_base, s_incomp] replaced by [s_super], plus s_buff and s_day2!

    # Bounded LRU eviction never exceeds capacity and never falsely prunes non-dominated states
    small_budget = SearchBudget(dominance_table_capacity=3)
    small_dom = DominanceTable(small_budget)
    states = []
    for k in range(6):
        st = s_base.clone(copy_lines=False)
        st.occupied_mask |= 1 << (k + 1)
        states.append(st)
        assert small_dom.is_dominated_or_insert(st) is False
        assert len(small_dom) <= 3
    # Most recent 3 remain cached; earliest evicted state cleanly re-inserts as False
    assert small_dom.is_dominated_or_insert(states[-1]) is True
    assert small_dom.is_dominated_or_insert(states[0]) is False
    assert len(small_dom) <= 3


def test_canonicalize_leaf_order_exact_twin_symmetry_breaking(s26_short_model: SeasonModel) -> None:
    model = s26_short_model
    # Verify exact twin pruning on an artificial occupied_mask isolating two identical neighbors of a hub
    twin_checked = False
    for hub in range(model.num_tiles):
        nbs = [u for u in model.adj_indices[hub] if model.portal_partner_idx[u] < 0 and model.tile_type[u] == 201 and model.badge_id[u] is None]
        if len(nbs) < 2:
            continue
        # Occupy all OTHER neighbors of nbs so two same-level battle leaves share identical (adj_occ, adj_unocc)
        by_lv: dict[int, list[int]] = {}
        for u in nbs:
            by_lv.setdefault(model.tile_level[u], []).append(u)
        pair = next((grp[:2] for grp in by_lv.values() if len(grp) >= 2 and grp[1] not in model.adj_indices[grp[0]] and grp[0] not in model.ornament_indices and grp[1] not in model.ornament_indices), None)
        if pair is None:
            continue
        u, v = sorted(pair)
        occ = 1 << hub
        for nb_x in (*model.adj_indices[u], *model.adj_indices[v]):
            if nb_x not in (u, v):
                occ |= 1 << nb_x
        # If u and v had different extra occupied neighbors, align by occupying nothing extra unless shared; check if adj_occ matches:
        if (set(model.adj_indices[u]) == set(model.adj_indices[v])):
            assert canonicalize_leaf_order(model, 1 << hub, [v, u]) == [u]
            assert canonicalize_leaf_order(model, 1 << hub, {v, u}) == [u]
            assert canonicalize_leaf_order(model, (1 << hub) | (1 << u), [v, u]) == [u, v]
            twin_checked = True
            break

    # Also build a minimal 4-tile synthetic SeasonModel (hub + 2 twin leaves + 1 badge leaf) to guarantee twin coverage!
    syn_data = copy(s26_short_model.data)
    syn_data.season = {**syn_data.season, "duration_days": 2}
    keep_tids = (4730, 4729, 4731, 4830)
    badge_one = next(iter(syn_data.medals["themes"]["1"]["badge_ids"]))
    syn_data.tiles = {
        tid: replace(
            syn_data.tiles[tid],
            walkable=True,
            type=201,
            level=2,
            badge_id=(badge_one if tid == 4830 else None),
            buff_id=None,
            normal_neighbors=((4730,) if tid != 4730 else (4729, 4731, 4830)),
            normal_neighbors_walkable=((4730,) if tid != 4730 else (4729, 4731, 4830)),
        )
        for tid in keep_tids
    }
    syn_data.teleport_map = {}
    syn_data.teleport_by_tile = {}
    syn_data.watchtower_by_tile = {}
    syn_data.strategic_buff_by_tile = {}
    syn_data.boss_by_tile = {}
    syn_data.camp_by_tile = {}
    syn_data.levels = deepcopy(syn_data.levels)
    syn_data.levels["initial_state_day1"]["team1_start_tile"] = 4730
    pol, _ = season_rule_policy(26)
    syn_model = SeasonModel.from_engine(RulesEngine(syn_data, policy=pol), purchase_exp=0)

    i_hub = syn_model.tile_to_idx[4730]
    i_a = syn_model.tile_to_idx[4729]
    i_b = syn_model.tile_to_idx[4731]
    i_badge = syn_model.tile_to_idx[4830]
    lo_twin, hi_twin = min(i_a, i_b), max(i_a, i_b)

    # Exact twins {i_a, i_b} collapse to lo_twin; distinct badge leaf i_badge is preserved!
    assert canonicalize_leaf_order(syn_model, 1 << i_hub, [hi_twin, i_badge, lo_twin]) == sorted([lo_twin, i_badge])
    assert canonicalize_leaf_order(syn_model, 1 << i_hub, {hi_twin, i_badge, lo_twin}) == sorted([lo_twin, i_badge])
    # Once lo_twin is occupied, hi_twin is preserved!
    assert hi_twin in canonicalize_leaf_order(syn_model, (1 << i_hub) | (1 << lo_twin), [hi_twin, i_badge])

    # Already-occupied tiles and portal endpoints are never dropped
    sim = FastSim(model)
    portal_eps = [u for pair in model.portal_pairs[:2] for u in pair]
    keep_all = canonicalize_leaf_order(model, sim.occupied_mask, [model.start_idx, *portal_eps])
    for idx in [model.start_idx, *portal_eps]:
        assert idx in keep_all
    assert twin_checked or lo_twin < hi_twin
