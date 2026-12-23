"""Layer 2: Unbiased Core Search, Graph Macro Operators, Telemetry, and Aggregation."""
from __future__ import annotations

from .aggregate import aggregate_shard_routes, select_diverse_peaks
from .economics import (
    bagua_net_food_savings,
    compute_fractional_food_shadow,
    konoha_marginal_value,
)
from .lns_engine import propose_lns_windows, run_anytime_search
from .operators import (
    TopologyFingerprint,
    corridor_block_destroy_repair,
    cross_topology_crossover,
    jaccard_distance,
    recombine_routes,
    route_topology_fingerprint,
    territory_boundary_repartition,
)
from .surgical import (
    optimize_route_otm_and_scrolls,
    polish_endgame_residue,
    surgical_leaf_swap_and_graft,
)
from .telemetry import (
    build_route_telemetry,
    compute_global_admissible_ub,
    render_leaderboard_markdown,
)
from .window_solver import (
    MacroDirective,
    expand_window_actions,
    extract_route_resolutions,
    solve_coupled_window,
)

__all__ = [
    "MacroDirective",
    "TopologyFingerprint",
    "aggregate_shard_routes",
    "bagua_net_food_savings",
    "build_route_telemetry",
    "compute_fractional_food_shadow",
    "compute_global_admissible_ub",
    "corridor_block_destroy_repair",
    "cross_topology_crossover",
    "expand_window_actions",
    "extract_route_resolutions",
    "jaccard_distance",
    "konoha_marginal_value",
    "optimize_route_otm_and_scrolls",
    "polish_endgame_residue",
    "propose_lns_windows",
    "recombine_routes",
    "render_leaderboard_markdown",
    "route_topology_fingerprint",
    "run_anytime_search",
    "select_diverse_peaks",
    "solve_coupled_window",
    "surgical_leaf_swap_and_graft",
    "territory_boundary_repartition",
]
