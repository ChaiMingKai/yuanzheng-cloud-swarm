"""AST static architecture isolation, zero-hardcode, plugin-deletion, and macro-operator gates."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
import pkgutil
import random

import pytest

from solver.budget import SearchBudget
from solver.fast_sim import verify_against_engine
from solver.lns import run_anytime_search
from solver.model import SeasonModel
from solver.priors.registry import PriorRegistry, default_registry
from solver.search_core.operators import (
    corridor_block_destroy_repair,
    cross_topology_crossover,
    post_bagua_macro_resweep,
    territory_boundary_repartition,
)

ROOT = Path(__file__).resolve().parents[1]
SOLVER_DIR = ROOT / "solver"

LAYER1_RELPATHS: frozenset[str] = frozenset({
    "__init__.py",
    "budget.py",
    "model.py",
    "fast_sim.py",
    "_fast_kernel.py",
    "bounds.py",
    "verify.py",
    "core/__init__.py",
    "core/model.py",
    "core/result.py",
    "core/scenario_policy.py",
})

LAYER2_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "solver.master_plan",
    "solver.priors.plugins",
    "solver.priors._parametric_engine",
    "solver.priors._milp_beam_engine",
    "solver.priors._surplus_engine",
    "solver.priors._frontload_engine",
    "solver.priors._full_team_hull_engine",
)


def _extract_imported_modules(tree: ast.Module, rel_path: str) -> list[tuple[int, str]]:
    """Return `(lineno, full_module_name)` for all static and dynamic imports in `tree`."""
    pkg_parts = ["solver", *Path(rel_path).parent.parts]
    pkg_parts = [p for p in pkg_parts if p and p != "."]
    found: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                if node.module:
                    mod = ".".join([*base, node.module])
                else:
                    mod = ".".join(base)
                found.append((node.lineno, mod))
                for alias in node.names:
                    found.append((node.lineno, f"{mod}.{alias.name}"))
            elif node.module:
                found.append((node.lineno, node.module))
                for alias in node.names:
                    found.append((node.lineno, f"{node.module}.{alias.name}"))
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else None
            )
            if fn in ("import_module", "__import__") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    found.append((node.lineno, arg0.value))
    return found


def _iter_py(subdir: Path) -> list[Path]:
    return [p for p in sorted(subdir.rglob("*.py")) if "__pycache__" not in p.parts]


def test_layer1_never_imports_layer2_or_layer3():
    """Layer 1 (Zero-Bias Physics & Bounds) must never depend on Layer 2, Layer 3, or CLI."""
    forbidden = (
        "solver.search_core",
        "solver.subproblem",
        "solver.lns",
        "solver.priors",
        "solver.master_plan",
        "solver.__main__",
    )
    violations: list[str] = []
    for rel in sorted(LAYER1_RELPATHS):
        fp = SOLVER_DIR / rel
        assert fp.is_file(), f"Missing Layer 1 file: {rel}"
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for lineno, mod in _extract_imported_modules(tree, rel):
            if any(mod == fb or mod.startswith(fb + ".") for fb in forbidden):
                violations.append(f"{rel}:{lineno}: Layer 1 imported `{mod}`")
    assert not violations, "Layer 1 isolation violations:\n" + "\n".join(violations)


def test_layer2_never_imports_concrete_priors_or_master_plan():
    """Layer 2 (Unbiased Search Core) may import only Layer 1, Layer 2, and `solver.priors.registry`."""
    layer2_files = [
        SOLVER_DIR / "subproblem.py",
        SOLVER_DIR / "lns.py",
        *_iter_py(SOLVER_DIR / "search_core"),
    ]
    violations: list[str] = []
    for fp in layer2_files:
        rel = fp.relative_to(SOLVER_DIR).as_posix()
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for lineno, mod in _extract_imported_modules(tree, rel):
            if any(mod == fb or mod.startswith(fb + ".") for fb in LAYER2_FORBIDDEN_PREFIXES):
                violations.append(f"{rel}:{lineno}: Layer 2 imported concrete prior `{mod}`")
            # Any import from `solver.priors` must target strictly `solver.priors.registry`
            if mod.startswith("solver.priors.") and not mod.startswith("solver.priors.registry"):
                violations.append(f"{rel}:{lineno}: Layer 2 imported non-registry prior module `{mod}`")
    assert not violations, "Layer 2 isolation violations:\n" + "\n".join(violations)


def test_layer3_plugins_never_import_each_other_or_layer2():
    """Concrete Layer 3 strategy plugins must be mutually isolated and never import Layer 2."""
    plugins_dir = SOLVER_DIR / "priors" / "plugins"
    plugin_files = [p for p in _iter_py(plugins_dir) if p.name != "__init__.py"]
    assert len(plugin_files) >= 5, f"Expected >= 5 isolated prior plugins, found {len(plugin_files)}"

    forbidden_l2 = ("solver.search_core", "solver.subproblem", "solver.lns", "solver.master_plan")
    violations: list[str] = []
    for fp in plugin_files:
        rel = fp.relative_to(SOLVER_DIR).as_posix()
        own_mod = f"solver.priors.plugins.{fp.stem}"
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for lineno, mod in _extract_imported_modules(tree, rel):
            if any(mod == fb or mod.startswith(fb + ".") for fb in forbidden_l2):
                violations.append(f"{rel}:{lineno}: Layer 3 plugin imported `{mod}`")
            if mod.startswith("solver.priors.plugins.") and mod != own_mod:
                violations.append(f"{rel}:{lineno}: Cross-plugin import `{mod}`")
    assert not violations, "Layer 3 plugin isolation violations:\n" + "\n".join(violations)


def test_zero_hardcoded_surgical_cutoffs_and_zero_route_leakage_in_solver():
    """Verify legacy magic surgical thresholds and historical route references are absent in `solver/`."""
    surgical_txt = (SOLVER_DIR / "search_core" / "surgical.py").read_text(encoding="utf-8")
    kernel_txt = (SOLVER_DIR / "_fast_kernel.py").read_text(encoding="utf-8")

    for banned in ("min_safe_day = 22", "eff_i < 0.332", "resolve_base_exp[idx] <= 45", "day >= 22 or level >= 180"):
        assert banned not in surgical_txt, f"Legacy magic cutoff found in surgical.py: {banned}"
        assert banned not in kernel_txt, f"Legacy magic cutoff found in _fast_kernel.py: {banned}"

    # Zero-seed guard: solver/ must never reference bundled historical route filenames
    route_names = [p.name for p in (ROOT / "routes").glob("*.txt")]
    for fp in _iter_py(SOLVER_DIR):
        txt = fp.read_text(encoding="utf-8")
        for rname in route_names:
            assert rname not in txt, f"Historical route leakage `{rname}` in {fp.relative_to(ROOT)}"


def test_priors_declare_explicit_genes_and_include_unbiased_control():
    reg = default_registry(reload=True)
    plugins = reg.list_priors()
    assert len(plugins) >= 5
    controls = [p for p in plugins if p.spec.is_control]
    assert controls, "Layer 3 must include an explicit unbiased control-group prior plugin"
    ctrl_genes = controls[0].spec.default_genes
    assert ctrl_genes and any((not g.bagua_first) and g.preserve_high_wm_threshold == 0 for g in ctrl_genes)

    for p in plugins:
        assert p.spec.name and p.spec.description
        assert p.spec.scope in ("small", "large", "universal")
        assert p.spec.default_genes, f"Prior `{p.spec.name}` must expose explicit PriorGene defaults"
        for g in p.spec.default_genes:
            gd = g.to_dict()
            assert "bagua_aggression" in gd and "preserve_high_wm_threshold" in gd and "otm_cleanliness" in gd


def test_removing_any_single_prior_plugin_keeps_core_operational(monkeypatch):
    """Simulate deleting every individual Layer 3 plugin file one-by-one; core must keep running."""
    plugins_dir = SOLVER_DIR / "priors" / "plugins"
    plugin_stems = sorted(p.stem for p in _iter_py(plugins_dir) if p.name != "__init__.py")
    assert len(plugin_stems) >= 5

    orig_iter_modules = pkgutil.iter_modules
    model_small = SeasonModel.from_season(26, purchase_exp=0, playable_days=4)
    smoke_b = replace(
        SearchBudget.preset("smoke", cp_workers=1),
        total_seconds=0.8,
        master_portfolio_size=2,
        lns_max_iterations=1,
    )

    for hidden_stem in plugin_stems:
        def _filtered_iter_modules(path=None, prefix="", _hide=hidden_stem):
            for info in orig_iter_modules(path, prefix):
                if info.name == _hide:
                    continue
                yield info

        monkeypatch.setattr(pkgutil, "iter_modules", _filtered_iter_modules)
        reg = PriorRegistry(autoload=True)
        assert hidden_stem not in reg.names(), f"Failed to mask plugin {hidden_stem}"
        assert reg.names(), f"Registry became empty after hiding {hidden_stem}"
        cands = reg.generate_portfolio(model_small, smoke_b, seed=0)
        assert cands, f"Empty portfolio after removing plugin `{hidden_stem}`"
        best = cands[0]
        rep = verify_against_engine(model_small, best.lines)
        assert rep["season_over"] is True and rep["pure_exp"] == best.pure_exp

    # Also verify run_anytime_search end-to-end with one plugin removed
    def _hide_first(path=None, prefix=""):
        for info in orig_iter_modules(path, prefix):
            if info.name == plugin_stems[0]:
                continue
            yield info

    monkeypatch.setattr(pkgutil, "iter_modules", _hide_first)
    default_registry(reload=True)
    try:
        lns_cands = run_anytime_search(model_small, smoke_b, seed=1)
        assert lns_cands
        rep = verify_against_engine(model_small, lns_cands[0].lines)
        assert rep["season_over"] is True and rep["pure_exp"] == lns_cands[0].pure_exp
    finally:
        monkeypatch.setattr(pkgutil, "iter_modules", orig_iter_modules)
        default_registry(reload=True)


def test_three_universal_graph_operators_produce_strictly_legal_routes():
    """Verify Territory Repartition, Corridor Block Destroy/Repair, and Cross-Topology Crossover."""
    model = SeasonModel.from_season(26, purchase_exp=0, playable_days=20)
    budget = replace(
        SearchBudget.preset("smoke", cp_workers=1),
        total_seconds=12.0,
        master_portfolio_size=3,
        subproblem_seconds=1.5,
    )
    reg = default_registry(reload=True)
    seeds = reg.generate_portfolio(model, budget, seed=0)
    assert len(seeds) >= 2
    p_a, p_b = seeds[0], seeds[1]

    rng = random.Random(42)
    op1 = territory_boundary_repartition(model, p_a, budget, cut_day=8, rng=rng)
    assert op1 is not None
    rep1 = verify_against_engine(model, op1.lines)
    assert rep1["season_over"] is True and rep1["pure_exp"] == op1.pure_exp

    op2 = corridor_block_destroy_repair(model, p_a, budget, min_block=8, max_block=20, rng=rng)
    assert op2 is not None
    rep2 = verify_against_engine(model, op2.lines)
    assert rep2["season_over"] is True and rep2["pure_exp"] == op2.pure_exp

    op3 = cross_topology_crossover(model, p_a, p_b, budget, cut_day=10, rng=rng)
    assert op3 is not None
    rep3 = verify_against_engine(model, op3.lines)
    assert rep3["season_over"] is True and rep3["pure_exp"] == op3.pure_exp

    op4 = post_bagua_macro_resweep(model, p_a, budget, cut_day=8, rng=rng)
    assert op4 is not None
    rep4 = verify_against_engine(model, op4.lines)
    assert rep4["season_over"] is True and rep4["pure_exp"] == op4.pure_exp
