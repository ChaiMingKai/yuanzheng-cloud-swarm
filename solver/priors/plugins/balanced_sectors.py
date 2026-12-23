"""Isolated Prior Plugin: Multi-Team Early Balanced Sector Fan-Out."""
from __future__ import annotations

from dataclasses import replace

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._parametric_engine import build_route_from_gene, make_prior_rng
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


class BalancedSectorsPlugin(PriorPlugin):
    spec = PriorSpec(
        name="balanced_sectors",
        description="Early multi-team directional fan-out and AP-balanced Voronoi territory partitioning.",
        scope="universal",
        default_genes=(
            PriorGene(
                name="balanced_sector_fanout",
                bagua_first=True,
                bagua_aggression=1.3,
                otm_cleanliness=3.2,
                max_otm_steps=7,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=120,
                camp_priority_weight=1.1,
                camp_min_food_threshold=200,
                team_spread_mode="sector_fanout",
                milestone_horizon_frac=0.36,
                food_shadow_offset=0.006,
                prog_weight=18.0,
                buy_delay_steps=2,
                tail_food_slack=1.16,
                tail_otm_abort_steps=13,
            ),
            PriorGene(
                name="balanced_voronoi_compact",
                bagua_first=True,
                bagua_aggression=1.0,
                otm_cleanliness=3.8,
                max_otm_steps=6,
                portal_otm_max_steps=7,
                preserve_high_wm_threshold=80,
                camp_priority_weight=1.0,
                camp_min_food_threshold=180,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.30,
                food_shadow_offset=-0.016,
                prog_weight=15.0,
                buy_delay_steps=0,
                tail_food_slack=1.14,
                tail_otm_abort_steps=12,
            ),
        ),
        is_control=False,
        priority_small=30,
        priority_large=88,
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
            rng = make_prior_rng(seed, shard_index, shard_count, i + 303)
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
    return BalancedSectorsPlugin()
