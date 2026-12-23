"""Isolated Prior Plugin: Small-Map Exact Time-Indexed Voronoi MILP + Beam."""
from __future__ import annotations

from solver.budget import SearchBudget
from solver.model import RouteCandidate, SeasonModel
from solver.priors._milp_beam_engine import generate_milp_beam_portfolio
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec


class SmallMapMilpBeamPlugin(PriorPlugin):
    spec = PriorSpec(
        name="small_map_milp_beam",
        description="Time-indexed Voronoi MILP relaxation decoded via FastSim beam search for compact maps.",
        scope="small",
        default_genes=(
            PriorGene(
                name="small_milp_balanced",
                bagua_first=True,
                bagua_aggression=1.0,
                otm_cleanliness=3.0,
                max_otm_steps=8,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=0,
                camp_priority_weight=1.0,
                camp_min_food_threshold=0,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=1.0,
            ),
        ),
        is_control=False,
        priority_small=100,
        priority_large=0,
    )

    def generate(
        self,
        model: SeasonModel,
        budget: SearchBudget,
        *,
        seed: int = 0,
        shard_index: int = 0,
        shard_count: int = 1,
        count: int = 1,
        gene_override: PriorGene | None = None,
        deadline: float | None = None,
    ) -> list[RouteCandidate]:
        g = gene_override or self.spec.default_genes[0]
        return generate_milp_beam_portfolio(
            model,
            budget,
            shard_index=shard_index,
            shard_count=shard_count,
            seed=seed,
            count=count,
            bagua_bias=max(0.1, g.bagua_aggression),
            camp_bias=max(0.1, g.camp_priority_weight),
            tag_prefix=f"prior:{self.spec.name}",
            deadline=deadline,
        )


def build_plugin() -> PriorPlugin:
    return SmallMapMilpBeamPlugin()
