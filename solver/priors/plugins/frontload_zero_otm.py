"""Isolated Prior Plugin: Front-Loaded Split-Buy Sprint + Pruned Live Zero-OTM Wavefront."""
from __future__ import annotations

from dataclasses import replace
import time

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._frontload_engine import build_frontload_zero_otm_route
from solver.priors._parametric_engine import make_prior_rng
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


class FrontloadZeroOtmPlugin(PriorPlugin):
    spec = PriorSpec(
        name="frontload_zero_otm",
        description=(
            "Day-1 split-buy frontier relay + front-loaded Bagua/Stage-1 Camp/WM-synced opening "
            "+ exact non-bridge low-efficiency pruning + live dynamic zero-OTM Warnsdorff wavefront."
        ),
        scope="large",
        default_genes=(
            PriorGene(
                name="frontload_wm_sync_wavefront",
                bagua_first=True,
                bagua_aggression=2.4,
                otm_cleanliness=2.2,
                max_otm_steps=6,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.0,
                camp_min_food_threshold=200,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.46,
                food_shadow_offset=0.0,
                prog_weight=34.0,
                buy_delay_steps=8,
                tail_food_slack=1.10,
                tail_otm_abort_steps=10,
            ),
            PriorGene(
                name="frontload_fast_bagua_wavefront",
                bagua_first=True,
                bagua_aggression=2.8,
                otm_cleanliness=2.4,
                max_otm_steps=5,
                portal_otm_max_steps=7,
                preserve_high_wm_threshold=115,
                camp_priority_weight=1.9,
                camp_min_food_threshold=200,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.45,
                food_shadow_offset=0.006,
                prog_weight=36.0,
                buy_delay_steps=6,
                tail_food_slack=1.10,
                tail_otm_abort_steps=10,
            ),
        ),
        is_control=False,
        priority_small=0,
        priority_large=99,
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
            if model.purchase_exp == 0:
                g = replace(g, buy_delay_steps=0)
            mode = (shard_index + i + seed) % 4
            use_exact_st = mode != 3
            sync_wm = mode == 1
            base_camp_cap = (620.0, 750.0, 850.0, 650.0)[mode]
            base_cutoff = 0.84 if (mode in (0, 2)) else 0.80
            if i == 0 and shard_index == 0 and seed == 0 and gene_override is None:
                camp_cap = base_camp_cap
                cutoff_r = base_cutoff
                r_t0 = max(0, int(g.buy_delay_steps))
                r_t1 = max(0, min(7, r_t0 - 2)) if r_t0 >= 4 else 0
            else:
                camp_cap = max(400.0, min(1050.0, base_camp_cap + rng.uniform(-160.0, 160.0)))
                cutoff_r = max(0.76, min(0.87, base_cutoff + rng.uniform(-0.04, 0.03)))
                r_t0 = max(0, min(14, int(g.buy_delay_steps) + rng.randint(-2, 2))) if model.purchase_exp > 0 else 0
                r_t1 = max(0, min(8, r_t0 - rng.randint(1, 3))) if r_t0 >= 4 else 0
            cand = build_frontload_zero_otm_route(
                FastSim(model),
                g,
                relay_steps_t0=r_t0,
                relay_steps_t1=r_t1,
                sync_wm_bagua=sync_wm,
                stage1_camp_hunter=True,
                pre_bagua_steiner_exact=use_exact_st,
                camp_branch_cap=camp_cap,
                low_eff_cutoff_ratio=cutoff_r,
                rng=rng,
                tag=f"prior:{self.spec.name}:{g.name}",
                deadline=None,
            )
            out.append(cand)
        return out


def build_plugin() -> PriorPlugin:
    return FrontloadZeroOtmPlugin()
