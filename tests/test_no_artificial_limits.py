"""Structural solver hygiene, SearchBudget monotonicity, legal completeness, and warm-start LNS gates."""
from __future__ import annotations

import ast
from dataclasses import fields as dataclass_fields, replace
from functools import lru_cache
from pathlib import Path
import random
import time

import pytest

from rules_engine import verify_universal_route
from solver.bounds import canonicalize_leaf_order
from solver.budget import SearchBudget, resolve_cp_workers
from solver.fast_sim import FastSim, replay_route_lines
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_WAR_MERIT,
    PERCENT_BASE,
    SeasonModel,
    TILE_BATTLE,
    TILE_PORTAL,
)

ROOT = Path(__file__).resolve().parents[1]
SOLVER_DIR = ROOT / "solver"

REQUIRED_SOLVER_RELPATHS: tuple[str, ...] = (
    "__init__.py",
    "__main__.py",
    "budget.py",
    "model.py",
    "fast_sim.py",
    "bounds.py",
    "master_plan.py",
    "subproblem.py",
    "lns.py",
    "verify.py",
    "core/__init__.py",
    "core/model.py",
    "core/result.py",
    "core/scenario_policy.py",
)

FORBIDDEN_IMPORT_ROOTS: frozenset[str] = frozenset({"tests", "simulator", "tkinter"})


def _iter_solver_py_files() -> list[Path]:
    if not SOLVER_DIR.is_dir():
        return []
    return [p for p in sorted(SOLVER_DIR.rglob("*.py")) if "__pycache__" not in p.parts]


def _rel_solver_path(path: Path) -> str:
    return path.relative_to(SOLVER_DIR).as_posix()


def _call_func_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def audit_forbidden_imports(tree: ast.Module, rel_path: str) -> list[str]:
    """Forbid `solver/` from importing `tests`, `simulator`, or `tkinter`."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"{rel_path}:{node.lineno}: forbidden import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top in FORBIDDEN_IMPORT_ROOTS:
                violations.append(f"{rel_path}:{node.lineno}: forbidden from-import `{node.module}`")
        elif isinstance(node, ast.Call):
            fname = _call_func_name(node.func)
            if fname in ("import_module", "__import__") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    top = arg0.value.split(".")[0]
                    if top in FORBIDDEN_IMPORT_ROOTS:
                        violations.append(f"{rel_path}:{node.lineno}: dynamic import of `{arg0.value}`")
    return violations


def test_required_solver_core_modules_exist():
    missing = [rel for rel in REQUIRED_SOLVER_RELPATHS if not (SOLVER_DIR / rel).is_file()]
    assert not missing, f"Missing required core solver modules: {missing}"


def test_solver_never_imports_tests_or_simulator():
    violations: list[str] = []
    for path in _iter_solver_py_files():
        rel = _rel_solver_path(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(audit_forbidden_imports(tree, rel))
    assert not violations, "Forbidden solver imports:\n" + "\n".join(violations)


def test_search_budget_strict_monotonicity_and_unboundedness():
    factors = (0.25, 0.5, 1.0, 2.0, 5.0, 50.0, 10000.0)
    base = SearchBudget.base(cp_workers=1)
    scaled_budgets = [(f, base.scaled(f)) for f in factors]
    huge = base.scaled(100000.0)

    scaled_fields = [
        f.name for f in dataclass_fields(SearchBudget) if f.name != "cp_workers"
    ]
    assert len(scaled_fields) >= 15

    for fname in scaled_fields:
        for i in range(len(scaled_budgets)):
            f1, b1 = scaled_budgets[i]
            v1 = getattr(b1, fname)
            assert v1 > 0, f"{fname} must be > 0 at scale {f1}, got {v1}"
            for j in range(i + 1, len(scaled_budgets)):
                f2, b2 = scaled_budgets[j]
                v2 = getattr(b2, fname)
                assert v2 >= v1
                if f2 >= 2.0 * f1:
                    assert v2 > v1
        huge_val = getattr(huge, fname)
        if fname == "scale_factor":
            assert huge_val >= 100_000
        else:
            assert huge_val > 100_000

    presets = [
        SearchBudget.preset(name, cp_workers=1)
        for name in ("smoke", "ci", "standard", "cloud")
    ]
    for fname in scaled_fields:
        vals = [getattr(b, fname) for b in presets]
        assert vals == sorted(vals), f"Presets not monotone for {fname}: {vals}"


def test_search_budget_honors_solver_cp_workers_env(monkeypatch):
    monkeypatch.delenv("SOLVER_CP_WORKERS", raising=False)
    assert resolve_cp_workers() == 1
    assert SearchBudget.preset("ci").cp_workers == 1

    monkeypatch.setenv("SOLVER_CP_WORKERS", "3")
    assert resolve_cp_workers() == 3
    assert SearchBudget.base().cp_workers == 3
    assert SearchBudget.preset("smoke").cp_workers == 3
    assert SearchBudget.preset("cloud").cp_workers == 3

    assert resolve_cp_workers(1) == 1
    assert SearchBudget.preset("ci", cp_workers=2).cp_workers == 2

    monkeypatch.setenv("SOLVER_CP_WORKERS", "0")
    assert resolve_cp_workers() == 1
    monkeypatch.setenv("SOLVER_CP_WORKERS", "invalid")
    assert resolve_cp_workers() == 1

    with pytest.raises(ValueError):
        resolve_cp_workers(0)


@lru_cache(maxsize=4)
def _cached_s26_model(purchase_exp: int, playable_days: int | None) -> SeasonModel:
    return SeasonModel.from_season(26, purchase_exp, playable_days=playable_days)


def _portal_hop_occurred(sim: FastSim, child: FastSim, team_id: int, dst_idx: int) -> bool:
    if child.teams[team_id].tile_idx == dst_idx:
        return True
    dst_tid = sim.model.idx_to_tile[dst_idx]
    prefix = f"TELEPORT T{team_id} {dst_tid}"
    return any(ln.startswith(prefix) for ln in child.lines[len(sim.lines) :])


def test_legal_action_completeness_under_scaled_budget():
    """Soft-pricing law: under scaled SearchBudget, neither expander drops legal moves."""
    from solver.master_plan import expand_macro_actions
    from solver.subproblem import expand_window_actions

    m0 = _cached_s26_model(0, 2)
    m19k = _cached_s26_model(19000, 2)
    scaled_budget = SearchBudget.preset("ci", cp_workers=1).scaled(8.0)

    expanders = (
        ("expand_macro_actions", expand_macro_actions),
        ("expand_window_actions", expand_window_actions),
    )

    sim1a = FastSim(m19k)
    nb1 = canonicalize_leaf_order(
        m19k,
        sim1a.occupied_mask,
        [i for i in m19k.adj_indices[m19k.start_idx] if m19k.tile_type[i] == TILE_BATTLE],
    )[0]
    sim1b = FastSim(m19k)
    assert sim1b.step_walk(0, nb1) and sim1b.resolve_current_tile(0)
    first_ulv = next(
        ulv for tid_u, ulv in m19k.team_unlock_levels if tid_u > 0 and ulv > sim1b.level
    )
    lv20_buy = (
        (max(PERCENT_BASE, m19k.exp_for_level(first_ulv) - sim1b.exp) + PERCENT_BASE - 1)
        // PERCENT_BASE
    ) * PERCENT_BASE
    assert sim1b.buy_level(0, lv20_buy)
    assert sim1b.teams[1].unlocked and sim1b.teams[1].tile_idx == nb1

    sim2 = FastSim(m0)
    nb2 = canonicalize_leaf_order(
        m0,
        sim2.occupied_mask,
        [
            i
            for i in m0.adj_indices[m0.start_idx]
            if m0.base_challenge_food[i] > 0 and m0.tile_type[i] != TILE_PORTAL
        ],
    )[0]
    sim2.scrolls = max(1, sim2.scrolls)
    sim2.food = m0.challenge_food(nb2, has_bagua=False, has_supply=False)

    tr_idx = next(
        i for i in m0.trial_indices if m0.trial_buff_id[i] is not None and m0.adj_indices[i]
    )
    tr_anchor = m0.adj_indices[tr_idx][0]
    sim3 = FastSim(m0)
    sim3.occupied_mask |= 1 << tr_anchor
    sim3.occupied_count = sim3.occupied_mask.bit_count()
    sim3.teams[0].tile_idx = tr_anchor
    sim3.teams[0].ap = m0.daily_action_recovery
    sim3.teams[0].trial_count = m0.max_trial_buffs_per_team - 1
    sim3.teams[0].trial_buffs = [1] * (m0.max_trial_buffs_per_team - 1)
    sim3.teams[1].unlocked = True
    sim3.teams[1].tile_idx = m0.start_idx
    sim3.teams[1].ap = m0.daily_action_recovery
    sim3.teams[1].trial_count = 0

    pa, pb = next(
        (u, v)
        for u, v in m0.portal_pairs
        if any(m0.tile_type[nb] != TILE_PORTAL for nb in m0.adj_indices[v])
        and m0.adj_indices[u]
    )
    pb_adj = next(nb for nb in m0.adj_indices[pb] if m0.tile_type[nb] != TILE_PORTAL)
    sim4 = FastSim(m0)
    sim4.occupied_mask |= (1 << pa) | (1 << pb)
    sim4.occupied_count = sim4.occupied_mask.bit_count()
    sim4.activated_portal_mask |= 1 << m0.portal_group_idx[pa]
    sim4.teams[0].tile_idx = pb
    sim4.teams[0].ap = m0.daily_action_recovery

    sim4_zero_on = sim4.clone()
    sim4_zero_on.teams[0].ap = 0

    sim4_zero_adj = FastSim(m0)
    sim4_zero_adj.occupied_mask |= (1 << pa) | (1 << pb) | (1 << pb_adj)
    sim4_zero_adj.occupied_count = sim4_zero_adj.occupied_mask.bit_count()
    sim4_zero_adj.activated_portal_mask |= 1 << m0.portal_group_idx[pa]
    sim4_zero_adj.teams[0].tile_idx = pb_adj
    sim4_zero_adj.teams[0].ap = 0

    train_idx = next(i for i in m0.training_indices if m0.adj_indices[i])
    train_anchor = m0.adj_indices[train_idx][0]
    sim5a = FastSim(m0)
    sim5a.occupied_mask |= 1 << train_anchor
    sim5a.occupied_count = sim5a.occupied_mask.bit_count()
    sim5a.teams[0].tile_idx = train_anchor
    sim5a.teams[0].ap = m0.daily_action_recovery
    sim5a.teams[0].push_buff(BUFF_KIND_SUPPLY, 5)
    sim5a.teams[0].push_buff(BUFF_KIND_WAR_MERIT, 5)

    camp_idx = next(i for i in m0.camp_indices if m0.adj_indices[i])
    camp_anchor = m0.adj_indices[camp_idx][0]
    sim5b = FastSim(m0)
    sim5b.occupied_mask |= 1 << camp_anchor
    sim5b.occupied_count = sim5b.occupied_mask.bit_count()
    sim5b.teams[0].tile_idx = camp_anchor
    sim5b.teams[0].ap = m0.daily_action_recovery
    sim5b.teams[0].push_buff(BUFF_KIND_SUPPLY, 5)
    sim5b.teams[0].push_buff(BUFF_KIND_WAR_MERIT, 5)

    sim6 = FastSim(m0)
    nb6 = canonicalize_leaf_order(
        m0,
        sim6.occupied_mask,
        [i for i in m0.adj_indices[m0.start_idx] if m0.tile_type[i] == TILE_BATTLE],
    )[0]
    assert sim6.step_walk(0, nb6)
    legal_walk_targets = [
        u
        for u in canonicalize_leaf_order(
            m0, sim6.occupied_mask, sim6.reachable_walk_moves(0).keys()
        )
        if m0.tile_type[u] != TILE_PORTAL
        and (probe := sim6.clone()).step_walk(0, u)
        and probe.resolve_current_tile(0)
    ]
    assert legal_walk_targets

    for name, expand_fn in expanders:
        ch1a = expand_fn(sim1a, scaled_budget)
        assert any(0 < c.purchased_exp < m19k.purchase_exp for c in ch1a), f"{name} dropped staged Day-1 buy_level"
        assert any(c.purchased_exp == m19k.purchase_exp for c in ch1a), f"{name} dropped full Day-1 buy_level"
        assert any(c.day == sim1a.day + 1 for c in ch1a), f"{name} dropped end_day"

        ch1b = expand_fn(sim1b, scaled_budget)
        assert any(sim1b.purchased_exp < c.purchased_exp < m19k.purchase_exp for c in ch1b)
        assert any(c.purchased_exp == m19k.purchase_exp for c in ch1b)

        ch2 = expand_fn(sim2, scaled_budget)
        assert any(((c.occupied_mask >> nb2) & 1) and c.scrolls == sim2.scrolls - 1 for c in ch2)

        ch3 = expand_fn(sim3, scaled_budget)
        assert any(((c.occupied_mask >> tr_idx) & 1) and c.teams[0].trial_count == m0.max_trial_buffs_per_team for c in ch3)

        ch4 = expand_fn(sim4, scaled_budget)
        assert any(_portal_hop_occurred(sim4, c, 0, pa) for c in ch4)
        if m0.portal_action_cost == 0:
            ch4b = expand_fn(sim4_zero_on, scaled_budget)
            assert any(_portal_hop_occurred(sim4_zero_on, c, 0, pa) for c in ch4b)
            ch4c = expand_fn(sim4_zero_adj, scaled_budget)
            assert any(_portal_hop_occurred(sim4_zero_adj, c, 0, pa) for c in ch4c)

        ch5a = expand_fn(sim5a, scaled_budget)
        assert any((c.trained_mask >> train_idx) & 1 for c in ch5a)
        ch5b = expand_fn(sim5b, scaled_budget)
        assert any((c.occupied_mask >> camp_idx) & 1 for c in ch5b)

        ch6 = expand_fn(sim6, scaled_budget)
        assert any(((c.occupied_mask >> nb6) & 1) and c.teams[0].tile_idx == nb6 and c.day == sim6.day for c in ch6)
        for u in legal_walk_targets:
            assert any((((c.occupied_mask | c.trained_mask) >> u) & 1) and c.day == sim6.day for c in ch6)
        assert any(c.weekly_claimed_total > sim6.weekly_claimed_total for c in ch6)
        assert any(c.day == sim6.day + 1 for c in ch6)


def test_multi_portal_hub_completeness_under_scaled_budget():
    from solver.master_plan import expand_macro_actions
    from solver.subproblem import expand_window_actions
    from tests.torture_maps_a import T2_SPEC, build_engine_from_spec

    eng = build_engine_from_spec(T2_SPEC)
    m_hub = SeasonModel.from_engine(eng, 0)
    hub_idx = m_hub.start_idx
    hub_portals = [nb for nb in m_hub.adj_indices[hub_idx] if m_hub.tile_type[nb] == TILE_PORTAL]
    assert len(hub_portals) >= 2
    p_in = hub_portals[0]
    p_remote = m_hub.portal_partner_idx[p_in]
    outgoing_partners = [m_hub.portal_partner_idx[p] for p in hub_portals[1:] if m_hub.portal_partner_idx[p] >= 0]

    sim_hub = FastSim(m_hub)
    sim_hub.occupied_mask |= (1 << hub_idx) | (1 << p_in) | (1 << p_remote)
    sim_hub.occupied_count = sim_hub.occupied_mask.bit_count()
    sim_hub.activated_portal_mask |= 1 << m_hub.portal_group_idx[p_in]
    sim_hub.teams[0].tile_idx = p_remote
    sim_hub.teams[0].ap = m_hub.daily_action_recovery
    sim_hub.food = m_hub.starting_food

    hub_comp = m_hub.component_id[hub_idx]
    scaled_budget = SearchBudget.preset("ci", cp_workers=1).scaled(8.0)

    for name, expand_fn in (
        ("expand_macro_actions", expand_macro_actions),
        ("expand_window_actions", expand_window_actions),
    ):
        step1 = expand_fn(sim_hub, scaled_budget)
        reached: list[FastSim] = list(step1)
        hub_landings = [
            c for c in step1
            if c.day == sim_hub.day and m_hub.component_id[c.teams[0].tile_idx] == hub_comp
        ]
        for c1 in hub_landings:
            reached.extend(expand_fn(c1, scaled_budget))

        missing = [
            m_hub.idx_to_tile[partner]
            for partner in outgoing_partners
            if not any(_portal_hop_occurred(sim_hub, c, 0, partner) for c in reached)
        ]
        assert not missing, f"{name} missed outgoing portals: {missing}"


def test_s26_full_map_scale_lns_no_deadlock(tmp_path):
    from solver.lns import propose_lns_windows, run_anytime_search
    from solver.subproblem import solve_coupled_window

    t0 = time.perf_counter()
    model = _cached_s26_model(0, None)
    ref_path = ROOT / "routes" / "S26_Lv1_0Buy_64718.txt"
    ref_lines = ref_path.read_text(encoding="utf-8-sig").splitlines()

    prefix80 = replay_route_lines(model, ref_lines, stop_before_day=81)
    idle_sim = prefix80.clone().close_season()
    idle_exp = idle_sim.pure_exp
    idle_cand = idle_sim.to_candidate(tag="idle80")

    scale_budget = replace(
        SearchBudget.preset("ci", cp_workers=1),
        total_seconds=2.5,
        subproblem_max_tiles=64,
        subproblem_max_days=120,
        subproblem_seconds=0.8,
        master_milp_seconds=0.6,
        master_portfolio_size=2,
        lns_max_iterations=2,
    )

    proposals = propose_lns_windows(model, idle_cand, scale_budget, 0, random.Random(0))
    assert any((int(p[1]) - int(p[0]) + 1) < model.season_days for p in proposals)

    blind_cands = run_anytime_search(model, scale_budget, seed=0)
    assert blind_cands
    blind_best = max(blind_cands, key=lambda c: c.rank_key)
    blind_file = tmp_path / "s26_blind_scale.txt"
    blind_file.write_text("\n".join(blind_best.lines) + "\n", encoding="utf-8")

    rep_blind = verify_universal_route(
        blind_file,
        season_id=26,
        purchase_exp=0,
        verify_trial_loadout=True,
        allow_legacy_split_otm=False,
        verbose=False,
    )
    assert rep_blind["trial_loadout_verified"] is True
    assert rep_blind["occupied_count"] == blind_best.occupied_count >= 850
    assert rep_blind["pure_exp"] == blind_best.pure_exp >= 55000
    assert rep_blind["food_left"] == blind_best.food_left < 500

    rebuilt = solve_coupled_window(
        prefix80,
        idle_cand,
        replace(scale_budget, subproblem_seconds=1.2),
        day_start=81,
        day_end=model.season_days,
        seed=0,
    )
    assert rebuilt is not None
    assert rebuilt.pure_exp >= idle_exp + 2000

    lns_rebuilt_cands = run_anytime_search(
        model,
        replace(
            scale_budget,
            total_seconds=1.5,
            subproblem_seconds=0.6,
            master_portfolio_size=1,
            lns_max_iterations=2,
        ),
        initial_routes=[idle_cand],
        seed=0,
    )
    assert lns_rebuilt_cands
    assert max(lns_rebuilt_cands, key=lambda c: c.rank_key).pure_exp >= idle_exp + 2000
    assert (time.perf_counter() - t0) <= 20.0


def test_warm_start_cli_and_team_aware_suffix_rebase(tmp_path):
    """Verify `--seed-route` CLI warm-start and zero-OTM-explosion suffix rebasing on S25."""
    from solver.__main__ import main as cli_main
    from solver.subproblem import _rebase_suffix_onto_sim, extract_route_resolutions

    m_s25 = SeasonModel.from_season(
        25, 0, playable_days=97, start_grid_override=5442, starting_food=6800
    )
    ref_s25 = ROOT / "routes" / "S25_Lv1_0Buy_66878.txt"
    lines = ref_s25.read_text(encoding="utf-8-sig").splitlines()

    pre50 = replay_route_lines(m_s25, lines, stop_before_day=50)
    suf50 = [e for e in extract_route_resolutions(m_s25, lines) if e[0] >= 50]
    rebased = _rebase_suffix_onto_sim(pre50, suf50, incumbent_lines=lines)
    assert rebased.pure_exp >= 66878, f"Suffix rebase degraded identical prefix: {rebased.pure_exp} < 66878"
    assert rebased.total_otm <= 1500, f"Suffix rebase exploded OTM: {rebased.total_otm}"

    out_dir = tmp_path / "warm_s25"
    rc = cli_main([
        "solve",
        "--season", "25",
        "--purchase-exp", "0",
        "--start-grid", "5442",
        "--starting-food", "6800",
        "--playable-days", "97",
        "--budget", "smoke",
        "--seconds", "1.5",
        "--seed-route", str(ref_s25),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "champion.json").is_file()
