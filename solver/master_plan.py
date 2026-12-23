"""Layer 3 compatibility facade delegating initial portfolio generation to `solver.priors`."""
from __future__ import annotations

import random
from typing import Sequence

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._milp_beam_engine import expand_macro_actions
from solver.priors._parametric_engine import (
    build_route_from_gene,
    compute_fractional_food_shadow,
)
from solver.priors.registry import (
    PriorGene,
    generate_portfolio_from_registry,
)


def construct_fast_tail_from_sim(
    sim_prefix: FastSim,
    *,
    f_shadow: float | None = None,
    bagua_first: bool = True,
    milestone_cap_day: int = 40,
    buy_delay_steps: int = 0,
    prog_weight: float = 12.0,
    otm_pen: float = 4.0,
    max_otm_steps: int = 6,
    preserve_high_wm_threshold: int = 120,
    camp_min_food_threshold: int = 200,
    camp_priority_weight: float = 1.0,
    team_spread_mode: str = "balanced_voronoi",
    rng: random.Random | None = None,
    tag: str = "fast_cold",
    deadline: float | None = None,
) -> RouteCandidate:
    """Backward-compatible wrapper delegating to the parameterized Layer 3 gene engine."""
    gene = PriorGene(
        name=tag,
        bagua_first=bagua_first,
        bagua_aggression=1.2 if bagua_first else 0.0,
        otm_cleanliness=otm_pen,
        max_otm_steps=max_otm_steps,
        preserve_high_wm_threshold=preserve_high_wm_threshold,
        camp_priority_weight=camp_priority_weight,
        camp_min_food_threshold=camp_min_food_threshold,
        team_spread_mode=team_spread_mode,
        prog_weight=prog_weight,
        buy_delay_steps=buy_delay_steps,
    )
    return build_route_from_gene(
        sim_prefix,
        gene,
        f_shadow=f_shadow,
        milestone_cap_day_override=milestone_cap_day,
        rng=rng,
        tag=tag,
        deadline=deadline,
    )


def generate_initial_portfolio(
    model: SeasonModel,
    budget: SearchBudget,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
    seed: int = 0,
    prior_names: Sequence[str] | None = None,
) -> list[RouteCandidate]:
    """Delegate diversified initial portfolio generation to `solver.priors.registry`."""
    return generate_portfolio_from_registry(
        model,
        budget,
        shard_index=shard_index,
        shard_count=shard_count,
        seed=seed,
        prior_names=prior_names,
    )


__all__ = [
    "compute_fractional_food_shadow",
    "construct_fast_tail_from_sim",
    "expand_macro_actions",
    "generate_initial_portfolio",
]
