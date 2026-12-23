"""Layer 2 compatibility facade delegating subproblem and operator calls to `solver.search_core`."""
from __future__ import annotations

from solver.search_core.operators import (
    corridor_block_destroy_repair,
    cross_topology_crossover,
    recombine_routes,
    territory_boundary_repartition,
)
from solver.search_core.surgical import (
    optimize_route_otm_and_scrolls,
    polish_endgame_residue,
    surgical_leaf_swap_and_graft,
)
from solver.search_core.window_solver import (
    MacroDirective,
    _rebase_suffix_onto_sim,
    expand_window_actions,
    extract_route_resolutions,
    solve_coupled_window,
)

__all__ = [
    "MacroDirective",
    "_rebase_suffix_onto_sim",
    "corridor_block_destroy_repair",
    "cross_topology_crossover",
    "expand_window_actions",
    "extract_route_resolutions",
    "optimize_route_otm_and_scrolls",
    "polish_endgame_residue",
    "recombine_routes",
    "solve_coupled_window",
    "surgical_leaf_swap_and_graft",
    "territory_boundary_repartition",
]
