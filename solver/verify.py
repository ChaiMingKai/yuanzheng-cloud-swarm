"""Independent replay, movement attribution, and ledger audit for solver exports."""
import argparse
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import hashlib
import json
from pathlib import Path

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import apply_buy_level, parse_txt_route_actions
from solver.sweep.global_milp import (
    MapModel,
    StrictZeroSeedGuard,
    audit_route_against_ledger,
    compute_dual_ledger,
    SimSession,
    coverage,
    mandatory_coverage,
    mandatory_coverage_ok,
    ornament_coverage,
    output_directory,
    verify_solver_route,
    _json,
)
from solver.diagnostics import format_diagnostics_table, run_leak_diagnostics
from solver.macro.wm_planner import solve_wm_scroll_dp


def profile(mm, lines):
    engine = mm.eng
    state = engine.initial_state()
    bins = Counter()
    days = Counter()
    trips = []
    camps = []
    weekly = Counter()
    merit_spent = Counter()
    merit_earned = Counter()
    supply_spent = Counter()
    supply_saved = Counter()
    for act in parse_txt_route_actions(lines):
        k = act["kind"]
        t, u = act.get("team_id"), act.get("target_tile_id")
        if k == "BUY_LEVEL":
            state = apply_buy_level(engine, state, t, act["amount"])
            continue
        family = MovementFamily[act["family"]] if act.get("family") else None
        a = Action(ActionKind[k], team_id=t, target_tile_id=u, amount=act.get("amount"), family=family)
        res = engine.apply(state, a, allow_gaps=False)
        capture = k in ("OCCUPY","TRAIN","TRADE")
        if capture or (k=="TELEPORT" and engine.policy.fixed_teleport.strategic_buff_counts_consumed):
            tile = mm.d.tiles[u]
            category = ("fixed_portal" if k=="TELEPORT" else
                        f"L{tile.level}" if tile.type==201 else f"type_{tile.type}")
            if state.team(t).buff_remaining("战勋"):
                merit_spent[category] += 1
                if capture and res.breakdown:
                    merit_earned[category] += res.breakdown.war_merit_bonus_exp
            if state.team(t).buff_remaining("兵粮"):
                supply_spent[category] += 1
                if capture:
                    supply_saved[category] += mm.supply_save[u]
        if k=="CLAIM_WEEKLY":
            if act["amount"]!=100:
                raise ValueError("Champion contains a weekly claim outside the 5x100 plan")
            weekly[engine.calendar.cycle_of(state.day)] += 1
        if k == "MOVE":
            cost = res.food_spent - (engine.move_food_cost(state,u) if u not in state.occupied_tiles else 0)
            if cost:
                team = state.team(t)
                phase = "pre_bagua" if not engine.has_bagua(state) else "post_bagua"
                buff = "wm" if team.buff("战勋") else "supply" if team.buff("兵粮") else "ordinary"
                period = "early" if state.day<=mm.s2_end else "late"
                key = "/".join((period,phase,buff))
                bins[key] += cost
                days[state.day] += cost
                trips.append(dict(food=cost,day=state.day,team=t,source=team.tile_id,
                                  target=u,tile_type=mm.d.tiles[u].type,phase=key))
        if k == "OCCUPY" and u in mm.camps:
            camps.append([state.day, res.state.food-state.food+res.food_spent])
        state = res.state
    replayed=SimSession(mm)
    replayed.s=state
    return dict(otm_food=sum(bins.values()), by_phase=dict(bins), by_day=dict(sorted(days.items())),
                expensive_legs=sorted(trips,key=lambda i:-i["food"])[:25], camps=camps,
                merit_charges=dict(merit_spent),merit_exp=dict(merit_earned),
                supply_charges=dict(supply_spent),supply_food=dict(supply_saved),
                weekly_claims=dict(weekly),coverage=coverage(replayed),
                mandatory_coverage=mandatory_coverage(replayed),
                mandatory_coverage_ok=mandatory_coverage_ok(replayed),
                ornaments=ornament_coverage(replayed))


def check(season, *, out_dir=None, purchase_exp=None, **overrides):
    directory = Path(out_dir) if out_dir else output_directory(season)
    with StrictZeroSeedGuard(directory):
        index = json.loads((directory / "champion.json").read_text(encoding="utf-8"))
        entry = index.get("route") or index["optimistic"]
        scenario = entry["scenario"]
        setup = dict(start_grid_override=scenario["start_tile"], starting_food=scenario["initial_food"],
                     playable_days=scenario["days"],
                     tower_buff_override={int(u): grant[0] for u, grant in scenario["towers"].items()})
        setup.update({k: v for k, v in overrides.items() if v is not None})
        if purchase_exp is None:
            purchase_exp = scenario["purchase_exp"]
        mm = MapModel(season, purchase_exp, **setup)
        if json.loads(mm.fingerprint) != scenario:
            raise ValueError("Champion was generated for a different scenario")
        ledger = compute_dual_ledger(season, purchase_exp, **setup)
        name = entry["file"]
        if Path(name).name != name:
            raise ValueError("Champion filename must be local to its output directory")
        p = directory / name
        report = verify_solver_route(p, season_id=season, purchase_exp=purchase_exp, **setup, verbose=False)
        assert report["closed_days"] == mm.playable_days
        audit = audit_route_against_ledger(p, season, purchase_exp, ledger, **setup)
        lines=p.read_text(encoding="utf-8-sig").splitlines()
        if index.get("action_sha256"):
            assert hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()==index["action_sha256"]
        movement = profile(mm, lines)
        assert movement["otm_food"] == report["total_otm_food"]
        assert sum(movement["merit_exp"].values()) == report["war_merit_bonus"]
        assert sum(movement["supply_food"].values()) == audit["gaps"]["supply"]["actual_food"]
        for key in ("pure_exp","food_left","total_otm_food","camp_food","war_merit_bonus"):
            assert report[key]==entry[key],key
        assert all(n==5 for n in movement["weekly_claims"].values())
        assert 100*sum(movement["weekly_claims"].values())==ledger["weekly_exp"]
        from solver.diagnostics import LiveSeasonConfig
        live = LiveSeasonConfig.from_dict(dict(
            season_id=season, start_grid=mm.start_tile, starting_food=mm.s0.food,
            playable_days=mm.playable_days, calendar_window_days=mm.calendar_window_days,
            watchtower_overrides=mm.tower_buff_override))
        leak_diagnostics = run_leak_diagnostics(
            p, season, purchase_exp=purchase_exp, live_config=live, wm_dp_fn=solve_wm_scroll_dp
        )
        result = {
            "route": dict(file=name, replay=report, audit=audit),
            "movement": movement,
            "leak_diagnostics": leak_diagnostics,
        }
        _json(directory / "verification.json", result)
        print(season, report["pure_exp"], report["food_left"], movement["by_phase"], movement["camps"], flush=True)
        print("Top movement costs", [(x["day"], x["food"], x["tile_type"], x["phase"]) for x in movement["expensive_legs"][:9]], flush=True)
        print(format_diagnostics_table(leak_diagnostics), flush=True)


def guarded_seal(seasons):
    import pytest
    transcript=StringIO()
    with StrictZeroSeedGuard(output_directory(seasons[0])),redirect_stdout(transcript),redirect_stderr(transcript):
        status=pytest.main(["-q","-p","no:cacheprovider","--capture=sys","--tb=line","tests/test_rules_engine_seal.py"])
    lines=transcript.getvalue().splitlines()
    blocked=any("StrictZeroSeedGuard" in line or "Blocked read" in line for line in lines)
    report={"pytest_exit_code":int(status),"summary":lines[-1] if lines else "",
            "historical_fixture_read_blocked":blocked}
    for season in seasons:
        _json(output_directory(season)/"seal_test.json",report)
    print(report,flush=True)
    return int(status)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seasons",nargs="+",type=int)
    parser.add_argument("--seal",action="store_true",help="run the unchanged seal tests behind the route-read guard")
    from solver.core.scenario import add_options, options
    add_options(parser)
    parser.add_argument("--purchase-exp", type=int)
    parser.add_argument("--out-dir", type=Path)
    args=parser.parse_args()
    if args.seal:
        raise SystemExit(guarded_seal(args.seasons))
    for season in args.seasons:
        check(season, out_dir=args.out_dir, purchase_exp=args.purchase_exp, **options(args))
