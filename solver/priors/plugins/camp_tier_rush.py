"""Isolated Prior Plugin: Early Camp-Tier Priority Rush."""
from __future__ import annotations

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._parametric_engine import build_route_from_gene, make_prior_rng
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


class CampTierRushPlugin(PriorPlugin):
    spec = PriorSpec(
        name="camp_tier_rush",
        description="Prioritizes high-yield early camp tiers and cross-portal camp clusters before decay.",
        scope="universal",
        default_genes=(
            PriorGene(
                name="camp_rush_stage1",
                bagua_first=True,
                bagua_aggression=1.1,
                otm_cleanliness=3.0,
                max_otm_steps=7,
                portal_otm_max_steps=9,
                preserve_high_wm_threshold=120,
                camp_priority_weight=2.2,
                camp_min_food_threshold=250,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.44,
                food_shadow_offset=0.010,
                prog_weight=22.0,
                buy_delay_steps=0,
                tail_food_slack=1.18,
                tail_otm_abort_steps=14,
            ),
            PriorGene(
                name="camp_rush_all_stages",
                bagua_first=True,
                bagua_aggression=0.8,
                otm_cleanliness=3.4,
                max_otm_steps=6,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=0,
                camp_priority_weight=2.0,
                camp_min_food_threshold=150,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.50,
                food_shadow_offset=-0.010,
                prog_weight=18.0,
                buy_delay_steps=0,
                tail_food_slack=1.20,
                tail_otm_abort_steps=15,
            ),
        ),
        is_control=False,
        priority_small=35,
        priority_large=85,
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
        out: list[RouteCandidate] = []
        genes = self.spec.default_genes
        for i in range(max(1, int(count))):
            rng = make_prior_rng(seed, shard_index, shard_count, i + 202)
            base_g = gene_override if gene_override is not None else genes[(shard_index + i) % len(genes)]
            g = base_g if (i == 0 and shard_index == 0 and gene_override is None) else perturb_gene(base_g, rng.random(), i)
            cand = build_route_from_gene(
                FastSim(model),
                g,
                rng=rng,
                tag=f"prior:{self.spec.name}:{g.name}",
                deadline=None,
            )
            out.append(cand)
        return out


def build_plugin() -> PriorPlugin:
    return CampTierRushPlugin()
