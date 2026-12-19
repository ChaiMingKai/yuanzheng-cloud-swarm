"""Strict dual-verifier for Expedition routes under the sealed RulesEngine."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from rules_engine import Action, ActionKind, MovementFamily, RulesEngine, WeeklyRewardPlan, load_data, verify_universal_route
from rules_engine.season_adapter import apply_buy_level, detect_route_weekly_plan, detect_s25_route_start_grid, make_season_engine, parse_txt_route_actions
from solver.model import ScenarioSpec, TILE_CAMP, make_solver_engine, scenario_snapshot

_DUAL_KEYS = ("pure_exp", "purchase_exp", "food_left", "occupied_count", "closed_days",
              "bagua_day", "camp_food", "final_level", "trial_loadout_verified", "total_otm_food", "war_merit_bonus")

def _index_day_headers(raw_lines: list[str]) -> tuple[dict[int, list[tuple[int, int]]], int | None]:
    day_by_idx, idx, last_occ, first_mv = {}, 0, None, None
    for line_no, raw in enumerate(raw_lines, 1):
        s = raw.lstrip("\ufeff").strip()
        if not s: continue
        if s.startswith("Day"): day_by_idx.setdefault(idx, []).append((line_no, int(s.removeprefix("Day").split()[0].rstrip(":")))); last_occ = None; continue
        if s.startswith("#"):
            if "[BUY_LEVEL" in s or "[Warrant Purchase]" in s: idx += 1; last_occ = None
            continue
        parts = s.split(); cmd = parts[0]
        if cmd in ("PATROL", "END_DAY", "CLAIM_WEEKLY", "SELECT_TEAM"): last_occ = None
        else:
            tid, target = int(parts[1].removeprefix("T")), int(parts[2])
            if cmd == "MOVE" and first_mv is None: first_mv = target
            if cmd == "TELEPORT" and last_occ and last_occ[0] == tid and last_occ[1] != target: idx -= 1; last_occ = None
            else: last_occ = (tid, target) if cmd == "OCCUPY" else None
        idx += 1
    return day_by_idx, first_mv

def _check_days(day_by_idx: dict[int, list[tuple[int, int]]], idx: int, cur_day: int) -> None:
    for line_no, day_num in day_by_idx.get(idx, ()):
        if cur_day != day_num: raise ValueError(f"Line {line_no}: expected Day {cur_day}, got Day{day_num}")

def verify_solver_route(
    route_path: str | Path, *, season_id: int | None = None, purchase_exp: int = 0, playable_days: int | None = None,
    start_grid_override: int | None = None, starting_food: int | None = None, tower_buff_override: dict[int, str] | None = None,
    weekly_plan: WeeklyRewardPlan | None = None, engine: RulesEngine | None = None, verbose: bool = True,
) -> dict[str, Any]:
    """Strictly replay and verify a `.txt` route step-by-step on `RulesEngine`."""
    sid = int(load_data().season["season_id"]) if season_id is None else int(season_id)
    raw_lines = Path(route_path).read_text(encoding="utf-8-sig").splitlines()
    wplan = weekly_plan if weekly_plan is not None else detect_route_weekly_plan(raw_lines)
    day_by_idx, first_mv = _index_day_headers(raw_lines); parsed = parse_txt_route_actions(raw_lines)
    eng = engine or make_solver_engine(sid, playable_days=playable_days, start_grid_override=start_grid_override,
                                       starting_food=starting_food, tower_buff_override=tower_buff_override, weekly_plan=wplan)
    if engine is None and start_grid_override is None and first_mv is not None:
        s0_tile = eng.initial_state().team(0).tile_id
        if first_mv not in eng.data.neighbors_of(s0_tile):
            cand = detect_s25_route_start_grid(raw_lines)
            if cand != s0_tile and cand in eng.data.tiles and first_mv in eng.data.neighbors_of(cand):
                eng = make_solver_engine(sid, playable_days=playable_days, start_grid_override=cand,
                                         starting_food=starting_food, tower_buff_override=tower_buff_override, weekly_plan=wplan)
    data, s, total_otm, bought, wm_bonus, camp_food, bagua_day = eng.data, eng.initial_state(), 0, 0, 0, 0, None
    for idx, act in enumerate(parsed):
        _check_days(day_by_idx, idx, s.day); cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
        if cmd == "BUY_LEVEL": s = apply_buy_level(eng, s, tid, act["amount"]); bought += act["amount"]
        elif cmd == "SELECT_TEAM":
            if s.current_team_id != tid: s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
        elif cmd in ("CLAIM_WEEKLY", "PATROL", "END_DAY"): s = eng.apply(s, Action(ActionKind[cmd], amount=act["amount"]), allow_gaps=False).state
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            if s.current_team_id != tid: s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            fam, had_bagua = (MovementFamily[act["family"]] if act["family"] else None), eng.has_bagua(s)
            r = eng.apply(s, Action(ActionKind[cmd], team_id=tid, target_tile_id=target, family=fam), allow_gaps=False)
            if cmd == "MOVE": total_otm += r.food_spent if target in s.occupied_tiles else max(0, r.food_spent - eng.move_food_cost(s, target))
            elif cmd == "OCCUPY" and data.tiles[target].type == TILE_CAMP: camp_food += r.state.food - s.food + r.food_spent
            if r.breakdown and r.breakdown.war_merit_bonus_exp: wm_bonus += r.breakdown.war_merit_bonus_exp
            s = r.state
            if cmd == "OCCUPY" and not had_bagua and eng.has_bagua(s): bagua_day = s.day
        else: raise ValueError(f"Unknown command at action {idx}: {cmd}")
    _check_days(day_by_idx, len(parsed), s.day); closed_days = s.day - 1
    if not eng.season_over(s) or closed_days != eng.season_days: raise ValueError(f"Expected {eng.season_days} closed days, got {closed_days}")
    if bought != purchase_exp or s.purchased_exp != purchase_exp: raise ValueError(f"Expected purchased_exp={purchase_exp}, got {s.purchased_exp}")
    summary = {"season_id": int(data.season["season_id"]), "map_id": int(data.map["map_id"]), "purchase_exp": s.purchased_exp,
               "pure_exp": s.pure_exp, "final_level": s.level, "food_left": s.food, "occupied_count": len(s.occupied_tiles),
               "total_otm_food": total_otm, "bagua_day": bagua_day, "war_merit_bonus": wm_bonus, "camp_food": camp_food,
               "weekly_claimed_total": s.weekly_claimed_total, "trial_loadout_verified": bool(eng.track_trial_buffs),
               "closed_days": closed_days, "playable_days": eng.season_days, "weekly_policy": eng.weekly_plan.policy, "scenario": scenario_snapshot(eng, s.purchased_exp)}
    if verbose: print(f"S{summary['season_id']} verified: PureEXP={summary['pure_exp']}, Food={s.food}, Days={closed_days}/{eng.season_days}, OTM={total_otm}")
    return summary

def double_verify_route_file(route_path: str | Path, scenario: ScenarioSpec, *, verbose: bool = False) -> dict[str, Any]:
    """Verify a route via `verify_solver_route` and `verify_universal_route` when compatible."""
    summary = verify_solver_route(route_path, season_id=scenario.season_id, purchase_exp=scenario.purchase_exp, playable_days=scenario.playable_days,
                                  start_grid_override=scenario.start_grid_override, starting_food=scenario.starting_food,
                                  tower_buff_override=scenario.tower_buff_override, weekly_plan=scenario.weekly_plan, engine=scenario.engine_override, verbose=verbose)
    if not summary["trial_loadout_verified"]: raise ValueError("Route failed strict trial loadout verification")
    if scenario.engine_override is not None: return summary
    std_eng = make_season_engine(scenario.season_id, start_grid_override=scenario.start_grid_override, tower_buff_override=scenario.tower_buff_override,
                                 weekly_plan=detect_route_weekly_plan(Path(route_path).read_text(encoding="utf-8-sig").splitlines()))
    if std_eng.season_days == summary["playable_days"] and std_eng.initial_state().food == summary["scenario"]["initial_food"]:
        univ = verify_universal_route(route_path, season_id=scenario.season_id, purchase_exp=scenario.purchase_exp, start_grid_override=scenario.start_grid_override,
                                      tower_buff_override=scenario.tower_buff_override, verify_trial_loadout=True, allow_legacy_split_otm=False, verbose=verbose)
        for key in _DUAL_KEYS:
            if univ.get(key) != summary.get(key): raise ValueError(f"Dual-verifier mismatch on {key}: {summary.get(key)!r} != {univ.get(key)!r}")
    return summary
