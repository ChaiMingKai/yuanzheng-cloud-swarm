"""Rules engine seal integrity, live-verified movement/cost invariants, and curated route replay."""
from __future__ import annotations

from collections import Counter

import hashlib
import json
from pathlib import Path

import pytest

import rules_engine
from rules_engine import (
    CANONICAL_PLAN,
    Action,
    ActionKind,
    EventKind,
    RuleNotResolved,
    SeasonOver,
    SwiftZeroPolicy,
    apply_buy_level,
    MovementFamily,
    RulePolicy,
    RulesEngine,
    make_season_engine,
    parse_txt_route_actions,
    verify_universal_route,
)
from rules_engine.mechanics import MECHANICS, Mechanic, movement_mechanics
from rules_engine.movement import OwnTerritoryMoveProvider, default_movement_model
from rules_engine.engine import SUPPLY, SWIFT, WAR_MERIT
from rules_engine.movement import is_reentry_destination
from rules_engine.state import GameState, StrategicBuff, TeamState

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "rules_engine" / "SEAL_MANIFEST.json"


def _sha256_normalized(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def test_rules_engine_seal_manifest_matches_all_files():
    assert rules_engine.RULES_ENGINE_SEAL_STATUS == "SEALED"
    assert MANIFEST_PATH.exists(), "rules_engine/SEAL_MANIFEST.json is missing"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["seal_version"] == rules_engine.RULES_ENGINE_SEAL_VERSION
    assert manifest["movement_model"] == "OWN_TERRITORY_STANDARD"

    assert manifest["seal_version"] == "2026-12-15-v4-live-verified"
    assert manifest["sealed_at"] == "2026-12-15"
    assert manifest["live_verification_ledger"]["v4_live_client_and_probe_seal"]
    assert manifest["sealed_file_count"] == len(manifest["sha256_manifest"])
    recorded: dict[str, str] = manifest["sha256_manifest"]
    for rel_path, expected_hash in recorded.items():
        fp = ROOT / rel_path
        assert fp.exists(), f"Sealed file missing: {rel_path}"
        assert _sha256_normalized(fp) == expected_hash, f"Seal hash mismatch for {rel_path}"

    actual_re = {p.relative_to(ROOT).as_posix() for p in (ROOT / "rules_engine").glob("*.py")}
    recorded_re = {k for k in recorded if k.startswith("rules_engine/") and k.endswith(".py")}
    assert actual_re == recorded_re

    actual_canon = {p.relative_to(ROOT).as_posix() for p in (ROOT / "canonical").rglob("*.json")}
    recorded_canon = {k for k in recorded if k.startswith("canonical/") and k.endswith(".json")}
    assert actual_canon == recorded_canon


def test_grid_jump_permanently_removed_and_four_families_verified(data):
    assert not hasattr(rules_engine, "GridJumpProvider")
    assert not hasattr(rules_engine, "GridJumpPolicy")
    assert not hasattr(MovementFamily, "GRID_JUMP")
    assert not hasattr(ActionKind, "JUMP")
    assert not hasattr(Mechanic, "GRID_JUMP")
    assert not hasattr(RulePolicy(), "grid_jump")

    expected = {
        "CONTINUOUS_EXPANSION",
        "OWN_TERRITORY_MOVE",
        "FLYING_RAIJIN",
        "FIXED_TELEPORT",
    }
    eng = RulesEngine(data)
    assert eng.movement_model.label == "OWN_TERRITORY_STANDARD"
    assert {f.value for f in eng.movement_model.families()} == expected
    assert {f.value for f in MovementFamily} == expected
    assert {m.value for m in movement_mechanics()} == expected
    assert set(MECHANICS) >= set(movement_mechanics())

    with pytest.raises(ValueError, match="Unknown command"):
        parse_txt_route_actions(["Day1", "JUMP T0 4515"])

    with pytest.raises(TypeError):
        default_movement_model(grid_jump_enabled=True)  # type: ignore[call-arg]


def test_live_verified_cost_invariants_and_owned_movement():
    eng = make_season_engine(24, weekly_plan=CANONICAL_PLAN)
    expected_201 = {1: 100, 2: 110, 3: 120, 4: 130, 5: 140, 6: 150}
    for tile in eng.data.tiles.values():
        if not tile.walkable:
            continue
        base = eng.base_challenge_cost(tile)["value"]
        if tile.type == 201:
            assert base == expected_201[tile.level]
        elif tile.type in (203, 303, 304):
            assert base == 100
        elif tile.type == 202:
            assert base == 200
        elif tile.type in (302, 305, 306, 901):
            assert base == 0

    s = eng.initial_state()
    s.collected_badges.update(eng.data.medals["themes"]["1"]["badge_ids"])
    start = s.teams[0].tile_id
    n1 = eng.data.tiles[start].normal_neighbors_walkable[0]
    n2 = next(
        x for x in eng.data.tiles[n1].normal_neighbors_walkable
        if x != start and x not in eng.data.tiles[start].normal_neighbors_walkable
    )
    s.occupied_tiles.update({n1, n2})
    offers = {
        o.dest_tile_id: o for o in eng.movement_offers(s, s.teams[0])
        if o.family is MovementFamily.OWN_TERRITORY_MOVE
    }
    assert n1 not in offers and n2 not in offers
    assert offers[4413].path == (start, n1, n2, 4413)
    assert offers[4413].food_delta == 56


def test_public_purchased_exp_and_cache_reset():
    eng = make_season_engine(24, weekly_plan=CANONICAL_PLAN)
    s0 = eng.initial_state()
    assert len(s0.teams) == 1
    s1, events = eng.apply_purchased_exp(s0, 19000, select_team=0)
    assert s1.exp == s0.exp + 19000
    assert s1.level > s0.level
    assert len(s1.teams) == 3
    assert events
    RulesEngine.clear_movement_caches()


def test_live_13_samples_owned_bfs_movement(engine):
    bagua_badges = frozenset(engine.data.medals["themes"]["1"]["badge_ids"])
    t2_occupied = {
        2209, 2309, 2409, 2509, 2609, 2709, 2809, 2110, 2610, 2810,
        2211, 2311, 2411, 2511, 2811, 1912, 2012, 2112, 2512, 2712,
        1813, 1913, 2213, 2313, 2413, 2513, 2713, 2414, 2514, 2614,
        2415, 2515,
    }
    s1 = GameState(
        day=10,
        teams=(TeamState(0, 4415, 6, True), TeamState(1, 4415, 6, True), TeamState(2, 2415, 6, True)),
        occupied_tiles=frozenset(t2_occupied),
        collected_badges=bagua_badges,
        food=2000,
    )
    assert engine.has_bagua(s1) is True
    _ = OwnTerritoryMoveProvider(bagua=True, allow_final_frontier_step=True)
    ctx1 = engine.movement_context(s1, s1.team(2))
    reach1 = ctx1.owned_reachable()
    best_frontier1: dict[int, int] = {}
    for tid, path in reach1.items():
        for n in ctx1.neighbours(tid):
            if n in ctx1.occupied or not ctx1.walkable(n):
                continue
            k = len(path) - 1
            if n not in best_frontier1 or k < best_frontier1[n]:
                best_frontier1[n] = k

    expected = {
        2314: 40, 2613: 56, 2714: 64, 2611: 64, 2114: 72,
        2510: 72, 2711: 80, 2911: 88, 2010: 96,
    }
    for target, exp_cost in expected.items():
        assert target in best_frontier1
        assert 40 + 8 * best_frontier1[target] == exp_cost


@pytest.mark.parametrize(
    "name,buy,pure,food,splits,team",
    [("S23_Lv1_0Buy_65000.txt", 0, 65000, 6, 16, 0),
     ("S23_Lv190_67325.txt", 19000, 67325, 8, 0, 2)],
)
def test_curated_benchmark_routes_exact_replay(name, buy, pure, food, splits, team):
    summary = verify_universal_route(
        ROOT / "routes" / name, season_id=23, purchase_exp=buy, verbose=False,
        allow_legacy_split_otm=bool(splits),
    )
    assert (summary["pure_exp"], summary["food_left"]) == (pure, food)
    assert summary["legacy_split_walks"] == splits
    assert summary["closed_days"] == 90
    assert summary["teams_over_trial_cap"] == [team]
    assert not summary["trial_loadout_verified"]


def test_strict_route_rejects_plain_waypoint_and_unresolved_loadout():
    with pytest.raises(ValueError, match="2721 is not a legal OWN_TERRITORY_MOVE"):
        verify_universal_route(ROOT / "routes/S23_Lv1_0Buy_65000.txt", season_id=23)
    with pytest.raises(RuleNotResolved, match="UNK-BUFF-REPLACE"):
        verify_universal_route(ROOT / "routes/S23_Lv190_67325.txt", season_id=23,
                               purchase_exp=19000, verify_trial_loadout=True)


@pytest.mark.parametrize("name,buy,src,dst", [
    ("S24_Lv1_0Buy_64791.txt", 0, 629, 4849),
    ("S24_Lv190_67112.txt", 19000, 2205, 4848),
])
def test_legacy_cross_portal_flight_rejected(name, buy, src, dst):
    with pytest.raises(ValueError, match=f"{dst} is not a legal FLYING_RAIJIN target from {src}"):
        verify_universal_route(ROOT / "routes" / name, season_id=24, purchase_exp=buy)


def test_s25_live_verified_portal_patrol_and_watchtowers():
    eng = make_season_engine(25, start_grid_override=5442, weekly_plan=CANONICAL_PLAN)
    assert eng.policy.fixed_teleport.activates_near_endpoint_as_occupied is True

    # All 6 S25 watchtowers confirmed against live Day 1-94 footage
    expected_towers = {
        3830: "兵粮",
        4537: "战勋",
        4822: "兵粮",
        3317: "战勋",
        5045: "迅疾",
        5536: "迅疾",
    }
    for tid, kind in expected_towers.items():
        info = eng.data.watchtowers[tid]
        assert info["strategic_gain_name"] == kind

    # Occupied type=305 fixed teleport portals must be excluded from patrol (S25 Day 4: 5xLv3 + 2xLv1 = 1500)
    s = GameState(
        day=4,
        level=20,
        exp=1900,
        teams=(TeamState(0, 1241, 6, True),),
        occupied_tiles=frozenset({5442, 5342, 3655, 742, 842, 942, 1042, 1142, 1241}),
        food=1000,
    )
    cands = eng.patrol_candidates(s)
    assert all(t.type != 305 for t in cands)
    assert 742 not in {t.tile_id for t in cands}
    assert 3655 not in {t.tile_id for t in cands}
    assert len(cands) == 7
    assert eng.patrol_reward(cands) == 1500


@pytest.fixture(scope="module")
def live():
    return make_season_engine(25)


def _at(eng, tile_id, ap=0, food=0, buffs=()):
    s = eng.initial_state(starting_food=food)
    team = s.team(0)
    team.tile_id = tile_id
    team.action_times = ap
    team.strategic_buffs = [StrategicBuff(kind, count, 1) for kind, count in buffs]
    return s


def _quotes(eng, s, kind):
    return [q for q in eng.legal_actions(s) if q.action.kind is kind]


@pytest.mark.parametrize("bagua,step,frontier", [(False, 10, 50), (True, 8, 40)])
def test_frontier_detour_and_move_only_budget(live, bagua, step, frontier):
    a, c, b = 5632, 5733, 5633
    s = live.initial_state(starting_food=frontier)
    s.team(0).action_times = 0
    if bagua:
        s.collected_badges.update(live.data.medals["themes"]["1"]["badge_ids"])
    assert live.challenge_cost(s, s.team(0), live.get_tile(a))[0] > 0
    move = Action(ActionKind.MOVE, 0, a)
    assert any(q.action.target_tile_id == a for q in _quotes(live, s, ActionKind.MOVE))
    first = live.apply(s, move)
    assert first.food_spent == frontier and first.state.food == 0
    assert first.state.teleport_scrolls == 1 and a not in first.state.occupied_tiles
    s = first.state
    assert b in live.data.neighbors_of(a)
    assert not live.flying_targets(s, 0)
    assert not _quotes(live, s, ActionKind.SCROLL_TELEPORT)
    s.food = step + frontier
    ctx = live.movement_context(s, s.team(0))
    assert ctx.owned_reachable() == {a: [a], c: [a, c]}
    with pytest.raises(ValueError):
        live.apply(s, Action(ActionKind.MOVE, 0, b, MovementFamily.CONTINUOUS_EXPANSION))
    with pytest.raises(ValueError):
        live.apply(s, Action(ActionKind.MOVE, 0, a))
    result = live.apply(s, Action(ActionKind.MOVE, 0, b))
    assert result.breakdown.move_path == [a, c, b]
    assert result.food_spent == step + frontier
    assert result.state.food == result.actions_spent == 0
    assert result.state.teleport_scrolls == 1
    s.food -= 1
    with pytest.raises(ValueError, match="not enough food"):
        live.apply(s, Action(ActionKind.MOVE, 0, b))


@pytest.mark.parametrize("kind", [201, 202, 203, 302, 303, 304, 305, 306, 901])
def test_owned_stops_for_walking_and_flight(live, kind):
    tile = next(t for t in live.data.tiles.values() if t.type == kind and t.normal_neighbors_walkable)
    dst = tile.tile_id
    src = tile.normal_neighbors_walkable[0]
    s = _at(live, src, food=10, buffs=[(SUPPLY, 2)])
    s.occupied_tiles = {src, dst}
    ctx = live.movement_context(s, s.team(0))
    reusable = kind in (305, 901)
    assert is_reentry_destination(dst, occupied=ctx.occupied, tile_type=ctx.tile_type) == reusable
    assert (dst in live.flying_targets(s, 0)) == reusable
    for k in (ActionKind.MOVE, ActionKind.SCROLL_TELEPORT):
        action = Action(k, 0, dst)
        if not reusable:
            with pytest.raises(ValueError):
                live.apply(s, action)
            continue
        r = live.apply(s, action)
        assert r.food_spent == (10 if k is ActionKind.MOVE else 0)
        assert r.state.teleport_scrolls == (1 if k is ActionKind.MOVE else 0)
        assert r.state.occupied_tiles == s.occupied_tiles
        assert r.state.team(0).buff_remaining(SUPPLY) == 2
        assert r.exp_gained == r.actions_spent == 0
        assert dst not in live.flying_targets(r.state, 0)
        if kind == 305:
            hop = live.apply(r.state, Action(ActionKind.TELEPORT))
            assert hop.state.team(0).tile_id == live.data.teleport_map[dst]
            assert hop.state.team(0).buff_remaining(SUPPLY) == 1
    if reusable:
        s.occupied_tiles.remove(src)
        s.collected_badges.update(live.data.medals["themes"]["1"]["badge_ids"])
        assert live.apply(s, Action(ActionKind.MOVE, 0, dst)).food_spent == 8


def test_physical_flight_and_shared_boss_scrolls(live):
    s = _at(live, 5217, buffs=[(WAR_MERIT, 2)])
    s.occupied_tiles = {5217, 5216, 2107}
    s.activated_teleport_groups.add(2107)
    target = next(n for n in live.data.neighbors_of(5216)
                  if n not in s.occupied_tiles and n not in live.data.neighbors_of(5217))
    for dst in (5217, 2107, live.data.neighbors_of(2107)[0]):
        with pytest.raises(ValueError):
            live.apply(s, Action(ActionKind.SCROLL_TELEPORT, 0, dst))
    flight = Action(ActionKind.SCROLL_TELEPORT, 0, target)
    r = live.apply(s, flight)
    assert (r.food_spent, r.actions_spent, r.exp_gained, r.state.teleport_scrolls) == (0, 0, 0, 0)
    assert r.state.team(0).war_merit == 2 and r.state.occupied_tiles == s.occupied_tiles
    s = r.state
    s.teams.append(TeamState(1, 5217, 0))
    with pytest.raises(ValueError):
        live.apply(s, Action(ActionKind.SCROLL_TELEPORT, 1, target))
    s.food = 400
    s.team(0).action_times = 2
    for boss in (2345, 3240):
        s.team(0).tile_id = boss
        s = live.apply(s, Action(ActionKind.OCCUPY, 0, boss)).state
    assert s.teleport_scrolls == 2
    assert live.apply(s, Action(ActionKind.SCROLL_TELEPORT, 1, target)).state.teleport_scrolls == 1
    capped = _at(live, 2345, ap=1, food=200)
    capped.teleport_scrolls = 3
    assert live.apply(capped, Action(ActionKind.OCCUPY)).state.teleport_scrolls == 3


def test_family_isolation_and_required_targets(live):
    s = _at(live, 5217)
    s.occupied_tiles.add(5217)
    for kind in (ActionKind.MOVE, ActionKind.SCROLL_TELEPORT):
        with pytest.raises(ValueError, match="target"):
            live.apply(s, Action(kind))
        with pytest.raises(ValueError, match="target"):
            parse_txt_route_actions([f"{kind.value} T0"])
    for kind, allowed in [
        (ActionKind.MOVE, {MovementFamily.CONTINUOUS_EXPANSION, MovementFamily.OWN_TERRITORY_MOVE}),
        (ActionKind.TELEPORT, {MovementFamily.FIXED_TELEPORT}),
        (ActionKind.SCROLL_TELEPORT, {MovementFamily.FLYING_RAIJIN}),
        (ActionKind.OCCUPY, set()),
    ]:
        for fam in set(MovementFamily) - allowed:
            with pytest.raises(ValueError, match="cannot use"):
                live.apply(s, Action(kind, 0, 2107, fam))
            with pytest.raises(ValueError, match="Incompatible"):
                parse_txt_route_actions([f"{kind.value} T0 2107 {fam.value}"])
    with pytest.raises(ValueError):
        live.apply(s, Action(ActionKind.MOVE, 0, 2107))
    with pytest.raises(ValueError, match="food"):
        live.apply(s, Action(ActionKind.MOVE, 0, 5216))


@pytest.mark.parametrize("already", [set(), {1619}, {3446}, {1619, 3446}])
def test_fixed_portal_activation_and_repeat(engine, already):
    s = _at(engine, 1619, buffs=[(SWIFT, 3), (WAR_MERIT, 2)])
    s.occupied_tiles.update(already)
    engine.normalise_activation(s)
    assert not _quotes(engine, s, ActionKind.OCCUPY)
    with pytest.raises(ValueError):
        engine.apply(s, Action(ActionKind.OCCUPY, 0, 1619))
    for i, dst in enumerate((3446, 1619)):
        offer, = [o for o in engine.movement_offers(s, s.team(0))
                  if o.family is MovementFamily.FIXED_TELEPORT]
        assert offer.strategic_buff_delta == {"*": 1} and not offer.unknown_ids
        assert offer.occupied_delta == {1619, 3446} - s.occupied_tiles
        r = engine.apply(s, Action(ActionKind.TELEPORT))
        assert not r.gaps and r.food_spent == r.actions_spent == r.exp_gained == 0
        assert r.state.occupied_tiles == s.occupied_tiles | {1619, 3446}
        assert r.state.team(0).tile_id == dst
        assert r.state.team(0).buff_remaining(SWIFT) == 2 - i
        assert r.state.team(0).war_merit == 1 - i
        s = r.state


def test_route_normalization_boundaries(tmp_path):
    src, dst = "OCCUPY T0 5217", "TELEPORT T0 2107"
    assert parse_txt_route_actions([src, "# comment", dst]) == parse_txt_route_actions([dst])
    for lines in ([src], [src, "TELEPORT T1 2107"], [src, "TELEPORT T0 5217"],
                  [src, "PATROL", dst], [src, "Day2", dst]):
        assert parse_txt_route_actions(lines)[0]["kind"] == "OCCUPY"
    for x in (5217, 2139, 5632):
        lines = [f"MOVE T0 {x} OWN_TERRITORY_MOVE", "MOVE T0 5633 CONTINUOUS_EXPANSION"]
        assert len(parse_txt_route_actions(lines)) == 2
    path = tmp_path / "route.txt"
    path.write_text("OCCUPY T0 5632\nTELEPORT T0 2107", encoding="utf8")
    with pytest.raises(ValueError, match="Invalid portal pair"):
        verify_universal_route(path, season_id=25, start_grid_override=5217)


@pytest.mark.parametrize("sid,walkable,edges,regions,konoha", [
    (23, 1535, 7704, [57, 139, 1339], [913, 1520, 2017]),
    (24, 1452, 7786, [43, 50, 66, 361, 932], [1808, 2316, 3315]),
    (25, 1626, 8352, [221, 1405], [3154, 4912, 5433]),
])
def test_map_integrity_hex_and_patrol(sid, walkable, edges, regions, konoha):
    eng = make_season_engine(sid)
    data = eng.data
    meta = data.map
    assert meta["map_id"] == sid + 4 == data.season["raw_config_row"]["mapId"]
    assert meta["tile_count"] == len(data.tiles)
    assert meta["walkable_tiles"] == meta["walkable_count"] == walkable
    assert meta["barrier_tiles"] == meta["barrier_count"] == len(data.tiles) - walkable
    assert meta["teleport_endpoint_count"] == len(data.teleport_map)
    assert meta["type_counts"] == meta["counts_by_type"] == Counter(str(t.type) for t in data.tiles.values())
    assert meta["level_counts"] == Counter(str(t.level) for t in data.tiles.values())
    assert sorted(r["size"] for r in meta["regions_normal_adjacency_only"]) == regions
    assert eng.movement_graph.matches_canonical_regions(data)
    assert [r["size"] for r in meta["regions_with_teleports"]] == [walkable]
    count = 0
    for tid in eng.movement_graph.walkable:
        for n in data.neighbors_of(tid):
            assert tid in data.neighbors_of(n)
            assert eng._hex_distance(tid, n) == 1
            count += 1
    assert count == edges

    theme = data.medals["themes"]["3"]
    ids = [data.tiles[t].badge_id for t in konoha]
    assert theme["badge_count"] == len(theme["badge_ids"]) == 3
    assert set(theme["badge_ids"]) == set(ids) == {20610101, 20610102, 20610103}
    s = eng.initial_state()
    s.occupied_tiles = set([t.tile_id for t in data.tiles.values() if t.type == 201][:4])
    assert not eng.patrol_offer(s) and not _quotes(eng, s, ActionKind.PATROL)
    with pytest.raises(ValueError):
        eng.apply(s, Action(ActionKind.PATROL))
    s.occupied_tiles.add(next(iter(data.teleport_map)))
    assert eng.patrol_offer(s) in eng.legal_actions(s)
    assert not any(q.action.kind is ActionKind.PATROL for q in eng.legal_actions(s, 0))
    pool = eng.patrol_candidates(s)
    assert len(pool) == 4 and all(t.type == 201 for t in pool)
    base = sum(190 + 10 * t.level for t in pool)
    s.collected_badges.update(ids[:2])
    assert eng.apply(s, Action(ActionKind.PATROL)).state.conquest_points == base
    s.collected_badges.add(ids[2])
    result = eng.apply(s, Action(ActionKind.PATROL))
    assert result.state.conquest_points == base + base * 10 // 100
    assert not eng.patrol_offer(result.state)
    s.occupied_tiles.update(eng.movement_graph.walkable)
    for level, size in [(1, 5), (200, 15)]:
        s.level = level
        best = eng.patrol_candidates(s)
        assert len(best) == size and all(t.level == 6 and t.type != 305 for t in best)


@pytest.mark.parametrize("sid,boosted", [(23, 780), (24, 728), (25, 728)])
def test_training_automatic_acting_team_settlement(sid, boosted):
    eng = make_season_engine(sid)
    tid = next(t.tile_id for t in eng.data.tiles.values() if t.type == 901)
    s = _at(eng, tid)
    s.teams.append(TeamState(1, tid, 0, strategic_buffs=[StrategicBuff(WAR_MERIT, 2, 2)]))
    assert [eng.training_rank_exp(i * 1000) for i in range(9)] == [0, 30, 60, 110, 160, 240, 320, 420, 520]
    assert eng.apply(s, Action(ActionKind.TRAIN, 0, tid)).exp_gained == 520
    action = Action(ActionKind.TRAIN, 1, tid)
    r = eng.apply(s, action, score=8000)
    assert (r.food_spent, r.actions_spent, r.exp_gained) == (0, 0, boosted)
    assert r.state.exp == boosted and r.state.team(1).war_merit == 1
    assert tid in r.state.occupied_tiles and r.state.current_team_id == 1
    repeat = eng.apply(r.state, action, score=9000)
    assert repeat.exp_gained == 0 and repeat.state.team(1).war_merit == 1


def test_training_partial_and_recovery(live):
    s = _at(live, 2139, buffs=[(WAR_MERIT, 2), (SWIFT, 2)])
    action = Action(ActionKind.TRAIN)
    for score, gain, best, charges in [(999, 0, 999, 2), (1000, 42, 1000, 1),
                                       (500, 0, 1000, 1), (8000, 686, 8000, 1)]:
        r = live.apply(s, action, score=score)
        s = GameState.from_dict(json.loads(r.state.to_json()))
        assert r.exp_gained == gain and s.training_best_score[2139] == best
        assert (2139 in s.occupied_tiles) == (best >= 1000)
        assert s.team(0).war_merit == s.team(0).buff_remaining(SWIFT) == charges
    assert s.exp == 728


def test_merchant_swift_and_relevel(live):
    s = _at(live, 4947)
    s.exp = 70
    s.conquest_points = 1000
    action = Action(ActionKind.TRADE, 0, 4947)
    assert not _quotes(live, s, ActionKind.TRADE)
    with pytest.raises(ValueError, match="action count"):
        live.apply(s, action)
    s.team(0).action_times = 1
    normal = live.apply(s, action)
    assert (normal.exp_gained, normal.actions_spent, normal.state.level) == (30, 1, 2)
    s.team(0).action_times = 0
    s.team(0).strategic_buffs = [StrategicBuff(k, 2, 1) for k in (SWIFT, SUPPLY, WAR_MERIT)]
    quote, = _quotes(live, s, ActionKind.TRADE)
    assert quote.fully_resolved and quote.action_cost == quote.food_cost == 0
    assert quote.breakdown.action_waived_by_swift
    r = live.apply(s, action)
    assert (r.exp_gained, r.state.level, r.food_spent, r.actions_spent) == (42, 2, 0, 0)
    assert r.state.conquest_points == 0 and not r.gaps
    assert [b.remaining for b in r.state.team(0).strategic_buffs] == [1, 1, 1]
    r.state.conquest_points = 1000
    assert not _quotes(live, r.state, ActionKind.TRADE)
    with pytest.raises(ValueError):
        live.apply(r.state, action)
    s.conquest_points = 999
    assert not _quotes(live, s, ActionKind.TRADE)
    with pytest.raises(ValueError):
        live.apply(s, action)


@pytest.mark.parametrize("tid,kind", [(4947, ActionKind.TRADE), (5632, ActionKind.OCCUPY)])
def test_swift_zero_policy_agreement(live, tid, kind):
    s = _at(live, tid, food=200, buffs=[(SWIFT, 1)])
    s.conquest_points = 1000
    alternate = RulesEngine(live.data, policy=RulePolicy(swift_zero=SwiftZeroPolicy.REQUIRE_RAW_ACTION))
    assert not _quotes(alternate, s, kind)
    with pytest.raises(ValueError, match="action count"):
        alternate.apply(s, Action(kind))
    quote, = _quotes(live, s, kind)
    assert quote.fully_resolved and quote.action_cost == 0
    assert not live.apply(s, quote.action).gaps


@pytest.mark.parametrize("day,food", [(1, 300), (14, 300), (15, 250), (25, 200),
                                     (43, 150), (64, 100), (97, 100)])
def test_camp_stages_zero_ap_and_storage_cap(live, day, food):
    tid = next(iter(live.data.camp_by_tile))
    s = _at(live, tid, buffs=[(WAR_MERIT, 1)])
    s.day = day
    quote, = _quotes(live, s, ActionKind.OCCUPY)
    assert quote.fully_resolved and quote.food_cost == quote.action_cost == 0
    r = live.apply(s, quote.action)
    assert r.state.food == food and r.state.team(0).action_times == 1
    assert r.state.team(0).war_merit == r.exp_gained == r.actions_spent == 0
    with pytest.raises(ValueError):
        live.apply(r.state, quote.action)
    s.team(0).action_times = 18
    assert live.apply(s, quote.action).state.team(0).action_times == 18


def test_tower_fifo_and_no_magnitude_stacking(live):
    s = _at(live, 5045, food=500, buffs=[(SWIFT, 2), (SUPPLY, 3), (SUPPLY, 2)])
    s.collected_badges.update(live.data.medals["themes"]["1"]["badge_ids"])
    r = live.apply(s, Action(ActionKind.OCCUPY))
    assert r.actions_spent == 0 and r.food_spent == 40
    assert r.breakdown.strategic_buff_counts_used == 2
    buffs = r.state.team(0).strategic_buffs
    assert [(b.kind, b.remaining) for b in buffs] == [(SWIFT, 1), (SUPPLY, 2), (SUPPLY, 2), (SWIFT, 5)]
    assert buffs[-1].source_tile_id == 5045


def test_weekly_and_split_purchases(live):
    s = _at(live, 5632, food=100, buffs=[(WAR_MERIT, 2)])
    assert "purchased_exp" not in s.to_dict()
    s = apply_buy_level(live, s, 0, 1800)
    weekly = Action(ActionKind.CLAIM_WEEKLY, amount=100)
    s = live.apply(s, weekly).state
    assert s.level == 20 and s.team(0).war_merit == 2
    assert (s.team(1).tile_id, s.team(1).action_times) == (5632, 6)
    s = live.apply(s, Action(ActionKind.MOVE, 1, 5634)).state
    assert s.current_team_id == 1
    s = apply_buy_level(live, s, 1, 4000)
    assert s.level == 60 and (s.team(2).tile_id, s.team(2).action_times) == (5634, 6)
    assert s.exp == 5900 and s.purchased_exp == 5800 and s.pure_exp == 100
    assert GameState.from_dict(json.loads(s.to_json())).to_dict() == s.to_dict()
    assert GameState.from_dict(live.initial_state().to_dict()).purchased_exp == 0
    s = apply_buy_level(live, live.initial_state(), 0, 1900)
    assert s.team(1).tile_id == s.team(0).tile_id
    s = live.apply(s, Action(ActionKind.MOVE, 1, 5632)).state
    s = apply_buy_level(live, s, 1, 3900)
    s = live.apply(s, weekly).state
    assert s.level == 60 and s.team(2).tile_id == 5632


def test_team_selection_and_level_cap(live):
    s = live.initial_state()
    s.teams.append(TeamState(1, 5632, 0, unlocked=False))
    for tid in (1, 2):
        with pytest.raises((KeyError, ValueError)):
            live.apply(s, Action(ActionKind.SELECT_TEAM, tid))
        with pytest.raises((KeyError, ValueError)):
            live.apply_purchased_exp(s, 19000, select_team=tid)
    s, _ = live.apply_purchased_exp(s, 1_000_000, select_team=0)
    assert s.level == 9999 and s.unlocked_team_ids == (0, 1, 2)
    assert live.apply(s, Action(ActionKind.SELECT_TEAM, 1)).state.current_team_id == 1
    row = live.data.level_row(200)
    assert (row["daily_food"], row["patrol_grid_count"], row["team_count"]) == (1600, 15, 3)
    assert all(live.data.level_row(lv) == row for lv in range(201, 10000))
    r = live.apply(s, Action(ActionKind.END_DAY))
    assert not r.gaps and r.state.food == s.food + 1600


def test_strict_effect_and_cost_gaps(live, monkeypatch):
    tid = next(iter(live.data.trial_by_tile))
    s = _at(live, tid, food=100, ap=1)
    s.team(0).buff_ids = list(range(6))
    with pytest.raises(RuleNotResolved, match="UNK-BUFF-REPLACE"):
        live.apply(s, Action(ActionKind.OCCUPY), allow_gaps=False)
    assert tid not in s.occupied_tiles and s.food == 100
    r = live.apply(s, Action(ActionKind.OCCUPY), allow_gaps=True)
    assert [g.unknown_id for g in r.gaps] == ["UNK-BUFF-REPLACE"]
    monkeypatch.setattr(live, "base_challenge_cost", lambda tile: {"value": None})
    with pytest.raises(RuleNotResolved, match="UNK-CHALLENGE-COST"):
        live.apply(s, Action(ActionKind.OCCUPY), allow_gaps=False)


def test_last_day_closes_without_grants(live):
    s = live.initial_state()
    assert live.season_days == 97
    s.day = 97
    s.daily_patrol_flags = s.team(0).action_times = 0
    s.weekly_pool = ()
    r = live.apply(s, Action(ActionKind.END_DAY))
    assert [e.kind for e in r.day_events] == [EventKind.SEASON_END]
    assert r.state.day == 98 and live.season_over(r.state)
    assert r.state.food == s.food and r.state.weekly_pool == ()
    assert r.state.daily_patrol_flags == r.state.team(0).action_times == 0
    assert not live.legal_actions(r.state)
    with pytest.raises(SeasonOver):
        live.apply(r.state, Action(ActionKind.END_DAY))
    with pytest.raises(SeasonOver):
        live.apply_purchased_exp(r.state, 100)
