"""Isolated Prior Plugin: Surplus-Weighted Steiner Opening + Strict Buff Discipline."""
from __future__ import annotations

from dataclasses import replace
import time

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._parametric_engine import make_prior_rng
from solver.priors._surplus_engine import build_surplus_routed_route
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


class SurplusSteinerOpeningPlugin(PriorPlugin):
    spec = PriorSpec(
        name="surplus_steiner_opening",
        description=(
            "Surplus-Dijkstra multi-team early Bagua + War Merit/Supply strict buff discipline "
            "+ zero-OTM Warnsdorff frontier sweep."
        ),
        scope="large",
        default_genes=(
            PriorGene(
                name="surplus_bagua_wm_sync",
                bagua_first=True,
                bagua_aggression=2.2,
                otm_cleanliness=3.2,
                max_otm_steps=4,
                portal_otm_max_steps=6,
                preserve_high_wm_threshold=115,
                camp_priority_weight=1.6,
                camp_min_food_threshold=200,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.46,
                food_shadow_offset=0.0,
                prog_weight=34.0,
                buy_delay_steps=0,
                tail_food_slack=1.14,
                tail_otm_abort_steps=11,
            ),
            PriorGene(
                name="surplus_bagua_ultra_sprint",
                bagua_first=True,
                bagua_aggression=2.6,
                otm_cleanliness=3.4,
                max_otm_steps=4,
                portal_otm_max_steps=6,
                preserve_high_wm_threshold=115,
                camp_priority_weight=1.7,
                camp_min_food_threshold=200,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.44,
                food_shadow_offset=0.008,
                prog_weight=38.0,
                buy_delay_steps=0,
                tail_food_slack=1.15,
                tail_otm_abort_steps=10,
            ),
        ),
        is_control=False,
        priority_small=0,
        priority_large=96,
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
            if out and deadline is not None and time.perf_counter() >= deadline:
                break
            rng = make_prior_rng(seed, shard_index, shard_count, i)
            base_g = gene_override if gene_override is not None else genes[(shard_index + i) % len(genes)]
            g = base_g if (i == 0 and shard_index == 0 and gene_override is None) else perturb_gene(base_g, rng.random(), i)
            if model.purchase_exp == 0 and g.buy_delay_steps > 0:
                g = replace(g, buy_delay_steps=0)
            sync_wm = False
            cand = build_surplus_routed_route(
                FastSim(model),
                g,
                sync_wm_for_bagua_bosses=sync_wm,
                camp_first_stage1=False,
                rng=rng,
                tag=f"prior:{self.spec.name}:{g.name}",
                deadline=None,
            )
            out.append(cand)
        return out


def build_plugin() -> PriorPlugin:
    return SurplusSteinerOpeningPlugin()
