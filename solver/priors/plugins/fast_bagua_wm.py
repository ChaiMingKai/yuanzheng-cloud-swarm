"""Isolated Prior Plugin: Fast-Bagua + High-War-Merit Sprint."""
from __future__ import annotations

from dataclasses import replace

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._parametric_engine import build_route_from_gene, make_prior_rng
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


class FastBaguaWarMeritPlugin(PriorPlugin):
    spec = PriorSpec(
        name="fast_bagua_wm",
        description="Aggressive early Bagua sprint paired with high-War-Merit Boss/Training preservation.",
        scope="universal",
        default_genes=(
            PriorGene(
                name="fast_bagua_wm_sprint",
                bagua_first=True,
                bagua_aggression=1.9,
                otm_cleanliness=2.4,
                max_otm_steps=8,
                portal_otm_max_steps=9,
                preserve_high_wm_threshold=120,
                camp_priority_weight=1.0,
                camp_min_food_threshold=200,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.40,
                food_shadow_offset=-0.006,
                prog_weight=30.0,
                buy_delay_steps=0,
                tail_food_slack=1.18,
                tail_otm_abort_steps=15,
            ),
            PriorGene(
                name="fast_bagua_wm_delayed_buy",
                bagua_first=True,
                bagua_aggression=2.1,
                otm_cleanliness=2.2,
                max_otm_steps=8,
                portal_otm_max_steps=10,
                preserve_high_wm_threshold=100,
                camp_priority_weight=1.2,
                camp_min_food_threshold=200,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.46,
                food_shadow_offset=0.008,
                prog_weight=28.0,
                buy_delay_steps=3,
                tail_food_slack=1.16,
                tail_otm_abort_steps=14,
            ),
        ),
        is_control=False,
        priority_small=40,
        priority_large=90,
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
            rng = make_prior_rng(seed, shard_index, shard_count, i)
            base_g = gene_override if gene_override is not None else genes[(shard_index + i) % len(genes)]
            g = base_g if (i == 0 and shard_index == 0 and gene_override is None) else perturb_gene(base_g, rng.random(), i)
            if model.purchase_exp == 0 and g.buy_delay_steps > 0:
                g = replace(g, buy_delay_steps=0)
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
    return FastBaguaWarMeritPlugin()
