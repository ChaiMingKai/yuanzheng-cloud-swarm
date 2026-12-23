"""Isolated Prior Plugin: Unbiased Control Group (No Boss Reservation, No Forced Early Bagua)."""
from __future__ import annotations

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._parametric_engine import build_route_from_gene, make_prior_rng
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


class UnbiasedControlPlugin(PriorPlugin):
    spec = PriorSpec(
        name="unbiased_control",
        description=(
            "Control-group prior with zero Boss/War-Merit reservation and zero forced early Bagua, "
            "preventing unproven heuristics from locking out alternative optima."
        ),
        scope="universal",
        default_genes=(
            PriorGene(
                name="control_no_bagua_no_wm_hold",
                bagua_first=False,
                bagua_aggression=0.0,
                otm_cleanliness=3.5,
                max_otm_steps=6,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=0,
                camp_priority_weight=0.8,
                camp_min_food_threshold=0,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.22,
                food_shadow_offset=0.0,
                prog_weight=14.0,
                buy_delay_steps=0,
                tail_food_slack=1.18,
                tail_otm_abort_steps=14,
            ),
            PriorGene(
                name="control_pure_density_sweep",
                bagua_first=False,
                bagua_aggression=0.0,
                otm_cleanliness=4.2,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=0,
                camp_priority_weight=1.0,
                camp_min_food_threshold=0,
                team_spread_mode="sector_fanout",
                milestone_horizon_frac=0.0,
                food_shadow_offset=0.015,
                prog_weight=10.0,
                buy_delay_steps=0,
                tail_food_slack=1.20,
                tail_otm_abort_steps=16,
            ),
        ),
        is_control=True,
        priority_small=25,
        priority_large=82,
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
            rng = make_prior_rng(seed, shard_index, shard_count, i + 404)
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
    return UnbiasedControlPlugin()
