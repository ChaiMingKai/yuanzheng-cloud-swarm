"""S26 account, live map, official camp windows and full local playback."""
import json
from pathlib import Path

import pytest

from rules_engine import Action, ActionKind, MovementFamily, verify_universal_route
from rules_engine.season_adapter import make_season_engine
from rules_engine.season_archive import load_archive
from simulator.route_panel import discover_routes, replay_txt_route
from simulator.season_integrated import ArchiveBaseMap, SameSimulatorArchiveApp
from solver.core.model import verify_solver_route

ROOT = Path(__file__).resolve().parents[1]
ROUTE = ROOT / "routes" / "S26_Lv1_0Buy_64713.txt"


@pytest.fixture(scope="module")
def engine():
    return make_season_engine(26)


def test_account_map_and_towers(engine):
    data, s = engine.data, engine.initial_state()
    assert (s.season_id, s.map_id, engine.season_days) == (26, 30, 90)
    assert (s.level, s.exp, s.food, s.teams[0].action_times) == (1, 0, 6800, 6)
    assert s.teams[0].tile_id == 4730 and set(s.occupied_tiles) == {4730}
    assert len(data.tiles) == 1605 and sum(t.walkable for t in data.tiles.values()) == 1481
    assert len(data.teleport_map) == 30
    assert all(data.teleport_map[v] == k for k, v in data.teleport_map.items())
    assert len(data.map["regions_normal_adjacency_only"]) == 8
    assert len(data.map["regions_with_teleports"]) == 1
    assert {u: (g["buff"], g["count"]) for u, g in data.strategic_buff_by_tile.items()} == {
        2543: ("兵粮", 10), 2815: ("兵粮", 10), 3638: ("战勋", 8),
        3722: ("战勋", 8), 5325: ("迅疾", 5), 5334: ("迅疾", 5),
    }
    for tower in data.watchtowers["watchtowers"]:
        assert len(tower["affected_tile_ids"]) == (10 if tower["tile_id"] == 5325 else 12)
    base_map = ArchiveBaseMap(load_archive(26))
    assert base_map.has_image and base_map._image is not None and base_map._image.size == (6820, 5407)


def test_current_level_rewards(engine):
    rows = json.loads((ROOT / "season_data/s26/S26_LEVELS.json").read_text(encoding="utf-8"))["levels"]
    assert len(rows) == 200
    for row in rows:
        level = engine.data.level_row(row["level"])
        assert level["daily_food"] == row["foodDaily"]
        assert level["team_count"] == row["teamCount"]
        assert level["patrol_grid_count"] == row["patrolGridCount"]
        assert level["gold_reward_ids"] == row["goldRewardId"]
        assert level["silver_reward_ids"] == row["silverRewardId"]


@pytest.mark.parametrize("day,food", [
    (1, 300), (14, 300), (15, 250), (21, 250), (22, 200),
    (35, 200), (36, 150), (56, 150), (57, 100), (90, 100),
])
def test_camp_credit_on_each_side_of_reset(engine, day, food):
    assert engine.camp_food(0) is None and engine.camp_food(91) is None
    assert engine.camp_food(day) == food
    # Synthetic local state exercises the payout even for phases with no stops.
    s = engine.initial_state(start_tile_id=4726)
    s.day = day
    moved = engine.apply(s, Action(ActionKind.MOVE, team_id=0, target_tile_id=4826,
                                   family=MovementFamily.CONTINUOUS_EXPANSION)).state
    taken = engine.apply(moved, Action(ActionKind.OCCUPY, team_id=0, target_tile_id=4826)).state
    assert moved.food == 6750 and taken.food - moved.food == food


def test_full_route():
    expected = dict(pure_exp=64713, purchase_exp=0, food_left=14, occupied_count=1032,
                    closed_days=90, bagua_day=13, camp_food=3800, final_level=648,
                    trial_loadout_verified=True)
    universal = verify_universal_route(ROUTE, season_id=26, purchase_exp=0,
                                       verify_trial_loadout=True, verbose=False)
    solver = verify_solver_route(ROUTE, season_id=26, purchase_exp=0, verbose=False)
    assert solver["weekly_claimed_total"] == 7000
    for result in (universal, solver):
        assert {k: result[k] for k in expected} == expected


def test_route_replay_headless():
    assert ROUTE in [p.resolve() for _, p in discover_routes(26)]
    result, engine, states = replay_txt_route(ROUTE)
    assert result.best_rank_exp == 64713 and engine.season_over(states[-1])
    assert len(states) == len(result.actions) + 1
    assert {s.day for s in states} == set(range(1, 92))
    assert all(s.food >= 0 and all(0 <= t.action_times <= 18 for t in s.teams) for s in states)
    assert [(b.day, b.teams[-1].tile_id) for a, b in zip(states, states[1:])
            if len(a.teams) < len(b.teams)] == [(4, 3615), (7, 2226)]
    final = states[-1]
    assert (final.day, final.exp, final.food, len(final.occupied_tiles)) == (91, 64713, 14, 1032)


def test_simulator_s26_select_playback_and_manual(tmp_path):
    assert ROUTE in [p.resolve() for _, p in discover_routes(26)]
    result, engine, states = replay_txt_route(ROUTE)
    assert result.best_rank_exp == 64713 and engine.season_over(states[-1])
    assert len(states) == len(result.actions) + 1
    assert {s.day for s in states} == set(range(1, 92))
    assert all(s.food >= 0 and all(0 <= t.action_times <= 18 for t in s.teams) for s in states)
    assert [(b.day, b.teams[-1].tile_id) for a, b in zip(states, states[1:])
            if len(a.teams) < len(b.teams)] == [(4, 3615), (7, 2226)]
    app = SameSimulatorArchiveApp(26, settings_path=tmp_path / "settings.json")
    try:
        app.withdraw()
        app.update_idletasks()
        for tid in (4730, 2543, 5325, 5408, 5233):
            app.select(tid)
        assert "3.85.92" in app.tabs["evidence"].get("1.0", "end")
        app.mode.set("求解路线")
        app._on_mode()
        app.route_var.set(next(label for label, path in discover_routes(26) if path.resolve() == ROUTE))
        app._route_load()
        assert app.player and app.player.state().food == 6800
        app.route_day_var.set("90")
        app._route_goto_day()
        assert app.display_state.day == 90
        app._route_goto(app.player.step_count)
        final = app.player.state()
        assert (final.day, final.exp, final.food, len(final.occupied_tiles)) == (91, 64713, 14, 1032)
        app.mode.set("手动模拟")
        app._on_mode()
        app._manual_start()
        assert (app.session.state.teams[0].tile_id, app.session.state.food) == (4730, 6800)
    finally:
        app.destroy()
