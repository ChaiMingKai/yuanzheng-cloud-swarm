"""Isolated Prior Plugin: Ultra-Low-OTM Single-Stroke Continuous Sweep."""
from __future__ import annotations

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._parametric_engine import build_route_from_gene, make_prior_rng
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


class LowOtmStrokePlugin(PriorPlugin):
    spec = PriorSpec(
        name="low_otm_stroke",
        description="Strict low-OTM single-stroke continuous expansion minimizing backtracking.",
        scope="universal",
        default_genes=(
            PriorGene(
                name="low_otm_clean_sweep",
                bagua_first=True,
                bagua_aggression=1.0,
                otm_cleanliness=4.6,
                max_otm_steps=5,
                portal_otm_max_steps=6,
                preserve_high_wm_threshold=120,
                camp_priority_weight=0.9,
                camp_min_food_threshold=200,
                team_spread_mode="nearest_greedy",
                milestone_horizon_frac=0.38,
                food_shadow_offset=0.0,
                prog_weight=12.0,
                buy_delay_steps=0,
                tail_food_slack=1.16,
                tail_otm_abort_steps=11,
            ),
            PriorGene(
                name="low_otm_pure_spine",
                bagua_first=False,
                bagua_aggression=0.0,
                otm_cleanliness=5.5,
                max_otm_steps=4,
                portal_otm_max_steps=5,
                preserve_high_wm_threshold=0,
                camp_priority_weight=1.0,
                camp_min_food_threshold=0,
                team_spread_mode="nearest_greedy",
                milestone_horizon_frac=0.0,
                food_shadow_offset=-0.012,
                prog_weight=10.0,
                buy_delay_steps=0,
                tail_food_slack=1.15,
                tail_otm_abort_steps=10,
            ),
        ),
        is_control=False,
        priority_small=45,
        priority_large=95,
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
            rng = make_prior_rng(seed, shard_index, shard_count, i + 101)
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
    return LowOtmStrokePlugin()
