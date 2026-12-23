"""Isolated Prior Plugin: Cross-Island Portal-Bounce WM-Synced Bagua Boss Harvest."""
from __future__ import annotations

from dataclasses import replace
import time

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._full_team_hull_engine import is_full_team_start
from solver.priors._parametric_engine import make_prior_rng
from solver.priors._sector_wm_engine import (
    build_portal_bounce_wm_sync_route,
    discover_portal_bounce_wm_sync,
)
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


def _with_extra(gene: PriorGene, updates: dict[str, float]) -> PriorGene:
    merged = dict(gene.extra)
    merged.update(updates)
    return replace(gene, extra=tuple(sorted(merged.items())))


class PortalBounceWmSyncPlugin(PriorPlugin):
    spec = PriorSpec(
        name="portal_bounce_wm_sync",
        description=(
            "Cross-island portal-bounce WM-synced Bagua Boss harvest: minimal-tile 2-team "
            "skeleton + exact 1-scroll longest-leg Bagua Boss sweep under WM buff + companion "
            "rebalance + Joint Merchant Steiner hull + exact scroll-aware TSP WM sweep."
        ),
        scope="large",
        default_genes=(
            PriorGene(
                name="wm_sync_snake_mid55",
                bagua_first=True,
                bagua_aggression=2.6,
                otm_cleanliness=3.8,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.2,
                camp_min_food_threshold=150,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.30,
                food_shadow_offset=0.0,
                prog_weight=30.0,
                buy_delay_steps=8,
                tail_food_slack=1.12,
                tail_otm_abort_steps=11,
                extra=(
                    ("budget_slack", 0.960),
                    ("hull_cohesion", 18.0),
                    ("low_eff_cutoff_ratio", 0.955),
                    ("max_wt_pop_otm", 4.0),
                    ("stage2_mode", 0.0),
                    ("tower_defer_frac", 0.55),
                ),
            ),
            PriorGene(
                name="wm_sync_hull_mid55",
                bagua_first=True,
                bagua_aggression=2.6,
                otm_cleanliness=3.8,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.2,
                camp_min_food_threshold=150,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.30,
                food_shadow_offset=0.0,
                prog_weight=30.0,
                buy_delay_steps=8,
                tail_food_slack=1.12,
                tail_otm_abort_steps=11,
                extra=(
                    ("budget_slack", 0.965),
                    ("hull_cohesion", 18.0),
                    ("low_eff_cutoff_ratio", 0.955),
                    ("max_wt_pop_otm", 4.0),
                    ("stage2_mode", 1.0),
                    ("tower_defer_frac", 0.55),
                ),
            ),
            PriorGene(
                name="wm_sync_snake_late70",
                bagua_first=True,
                bagua_aggression=2.5,
                otm_cleanliness=3.9,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.2,
                camp_min_food_threshold=150,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.30,
                food_shadow_offset=0.0,
                prog_weight=30.0,
                buy_delay_steps=8,
                tail_food_slack=1.12,
                tail_otm_abort_steps=10,
                extra=(
                    ("budget_slack", 0.975),
                    ("hull_cohesion", 20.0),
                    ("low_eff_cutoff_ratio", 0.955),
                    ("max_wt_pop_otm", 5.0),
                    ("stage2_mode", 0.0),
                    ("tower_defer_frac", 0.70),
                ),
            ),
        ),
        is_control=False,
        priority_small=0,
        priority_large=102,
    )

    def supports(self, model: SeasonModel) -> bool:
        return (
            model.num_tiles > 200
            and is_full_team_start(model)
            and discover_portal_bounce_wm_sync(model, wm_thresh=115) is not None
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
        defer_grid = (0.35, 0.50, 0.62, 0.72)
        slack_grid = (0.955, 0.965, 0.975, 0.985)
        for i in range(max(1, int(count))):
            if out and deadline is not None and time.perf_counter() >= deadline:
                break
            rng = make_prior_rng(seed, shard_index, shard_count, i + 131)
            base_g = gene_override if gene_override is not None else genes[(shard_index + i) % len(genes)]
            if i == 0 and shard_index == 0 and seed == 0 and gene_override is None:
                g = base_g
            else:
                g = perturb_gene(base_g, rng.random(), i)
                d_choice = defer_grid[(shard_index + i + seed) % len(defer_grid)]
                s_choice = slack_grid[(shard_index + i + (seed // 2)) % len(slack_grid)]
                s2_mode = 0.0 if ((shard_index + i + seed) % 3 != 2) else 1.0
                g = _with_extra(
                    g,
                    {
                        "tower_defer_frac": max(0.20, min(0.82, d_choice + rng.uniform(-0.06, 0.06))),
                        "budget_slack": max(0.94, min(0.995, s_choice + rng.uniform(-0.008, 0.008))),
                        "low_eff_cutoff_ratio": max(0.945, min(0.975, 0.955 + rng.uniform(-0.008, 0.012))),
                        "hull_cohesion": max(10.0, min(28.0, 18.0 + rng.uniform(-6.0, 8.0))),
                        "max_wt_pop_otm": float(max(2, min(7, 4 + rng.randint(-1, 2)))),
                        "stage2_mode": s2_mode,
                    },
                )
            cand = build_portal_bounce_wm_sync_route(
                FastSim(model),
                g,
                rng=rng,
                tag=f"prior:{self.spec.name}:{g.name}",
                deadline=None,
            )
            out.append(cand)
        return out


def build_plugin() -> PriorPlugin:
    return PortalBounceWmSyncPlugin()
