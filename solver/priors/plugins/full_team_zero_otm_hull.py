"""Isolated Prior Plugin: Full-Team 2+1 Disjoint-Branch Steiner + Zero-OTM Solid-Hull Wavefront."""
from __future__ import annotations

from dataclasses import replace
import time

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._full_team_hull_engine import (
    build_full_team_zero_otm_hull_route,
    is_full_team_start,
)
from solver.priors._parametric_engine import make_prior_rng
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


def _with_extra(gene: PriorGene, updates: dict[str, float]) -> PriorGene:
    merged = dict(gene.extra)
    merged.update(updates)
    return replace(gene, extra=tuple(sorted(merged.items())))


class FullTeamZeroOtmHullPlugin(PriorPlugin):
    spec = PriorSpec(
        name="full_team_zero_otm_hull",
        description=(
            "Full-team 2+1 split prior: continuous daily-food compounding + anti-leapfrog "
            "disjoint-branch Steiner opening + zero-OTM solid-hull wavefront + merchant magnet "
            "+ tunable watchtower deferral gene (early/mid/late & optional WM-Bagua sync)."
        ),
        scope="large",
        default_genes=(
            PriorGene(
                name="hull_defer_early30_shared",
                bagua_first=True,
                bagua_aggression=2.6,
                otm_cleanliness=3.8,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.2,
                camp_min_food_threshold=150,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.25,
                food_shadow_offset=0.0,
                prog_weight=28.0,
                buy_delay_steps=8,
                tail_food_slack=1.12,
                tail_otm_abort_steps=11,
                extra=(
                    ("camp_blitz_mode", 1.0),
                    ("camp_branch_cap", 840.0),
                    ("grab_start_swift", 1.0),
                    ("hull_cohesion", 18.0),
                    ("low_eff_cutoff_ratio", 0.965),
                    ("merchant_magnet", 95.0),
                    ("relay_steps_t1", 6.0),
                    ("steiner_exp_w", 0.45),
                    ("steiner_lv_pen", 38.0),
                    ("steiner_mode", 2.0),
                    ("sync_wm_bagua", 0.0),
                    ("tower_defer_frac", 0.30),
                ),
            ),
            PriorGene(
                name="hull_defer_mid55_compfirst",
                bagua_first=True,
                bagua_aggression=2.6,
                otm_cleanliness=4.0,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.3,
                camp_min_food_threshold=150,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.25,
                food_shadow_offset=0.0,
                prog_weight=28.0,
                buy_delay_steps=9,
                tail_food_slack=1.11,
                tail_otm_abort_steps=10,
                extra=(
                    ("camp_blitz_mode", 1.0),
                    ("camp_branch_cap", 860.0),
                    ("grab_start_swift", 1.0),
                    ("hull_cohesion", 20.0),
                    ("low_eff_cutoff_ratio", 0.965),
                    ("merchant_magnet", 100.0),
                    ("relay_steps_t1", 8.0),
                    ("steiner_exp_w", 0.45),
                    ("steiner_lv_pen", 40.0),
                    ("steiner_mode", 1.0),
                    ("sync_wm_bagua", 0.0),
                    ("tower_defer_frac", 0.55),
                ),
            ),
            PriorGene(
                name="hull_defer_late70_disjoint",
                bagua_first=True,
                bagua_aggression=2.5,
                otm_cleanliness=3.8,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.1,
                camp_min_food_threshold=150,
                team_spread_mode="balanced_voronoi",
                milestone_horizon_frac=0.28,
                food_shadow_offset=0.004,
                prog_weight=30.0,
                buy_delay_steps=6,
                tail_food_slack=1.12,
                tail_otm_abort_steps=10,
                extra=(
                    ("camp_blitz_mode", 1.0),
                    ("camp_branch_cap", 820.0),
                    ("grab_start_swift", 1.0),
                    ("hull_cohesion", 16.0),
                    ("low_eff_cutoff_ratio", 0.965),
                    ("merchant_magnet", 95.0),
                    ("relay_steps_t1", 6.0),
                    ("steiner_exp_w", 0.45),
                    ("steiner_lv_pen", 38.0),
                    ("steiner_mode", 1.0),
                    ("sync_wm_bagua", 0.0),
                    ("tower_defer_frac", 0.72),
                ),
            ),
            PriorGene(
                name="hull_wm_sync_bagua_defer0",
                bagua_first=True,
                bagua_aggression=2.5,
                otm_cleanliness=3.6,
                max_otm_steps=5,
                portal_otm_max_steps=8,
                preserve_high_wm_threshold=115,
                camp_priority_weight=2.1,
                camp_min_food_threshold=150,
                team_spread_mode="portal_first",
                milestone_horizon_frac=0.35,
                food_shadow_offset=-0.004,
                prog_weight=32.0,
                buy_delay_steps=8,
                tail_food_slack=1.12,
                tail_otm_abort_steps=11,
                extra=(
                    ("camp_blitz_mode", 1.0),
                    ("camp_branch_cap", 820.0),
                    ("grab_start_swift", 1.0),
                    ("hull_cohesion", 18.0),
                    ("low_eff_cutoff_ratio", 0.96),
                    ("merchant_magnet", 95.0),
                    ("relay_steps_t1", 6.0),
                    ("steiner_exp_w", 0.42),
                    ("steiner_lv_pen", 36.0),
                    ("steiner_mode", 2.0),
                    ("sync_wm_bagua", 1.0),
                    ("tower_defer_frac", 0.0),
                ),
            ),
        ),
        is_control=False,
        priority_small=0,
        priority_large=100,
    )

    def supports(self, model: SeasonModel) -> bool:
        return model.num_tiles > 200 and is_full_team_start(model)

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
        defer_grid = (0.0, 0.25, 0.55, 0.75)
        for i in range(max(1, int(count))):
            if out and deadline is not None and time.perf_counter() >= deadline:
                break
            rng = make_prior_rng(seed, shard_index, shard_count, i + 77)
            base_g = gene_override if gene_override is not None else genes[(shard_index + i) % len(genes)]
            if i == 0 and shard_index == 0 and seed == 0 and gene_override is None:
                g = base_g
            else:
                g = perturb_gene(base_g, rng.random(), i)
                # Explore rich opening + tower-deferral space across shards and variants!
                d_choice = defer_grid[(shard_index + i + seed) % len(defer_grid)]
                s_mode = float((shard_index + i + (seed // 2)) % 3)
                sync_flag = 1.0 if ((shard_index + i + seed) % 5 == 4) else 0.0
                r0 = max(0, min(11, int(base_g.buy_delay_steps) + rng.randint(-3, 3))) if model.purchase_exp > 0 else 0
                r1 = max(0, min(8, r0 + rng.randint(-2, 1))) if r0 > 0 else 0
                g = replace(g, buy_delay_steps=r0)
                g = _with_extra(
                    g,
                    {
                        "tower_defer_frac": max(0.0, min(0.85, d_choice + rng.uniform(-0.08, 0.08))),
                        "steiner_mode": s_mode,
                        "camp_blitz_mode": 1.0 if ((shard_index + i + seed) % 2 == 0) else 2.0,
                        "sync_wm_bagua": sync_flag,
                        "relay_steps_t1": float(r1),
                        "low_eff_cutoff_ratio": max(0.955, min(0.99, 0.968 + rng.uniform(-0.01, 0.018))),
                        "camp_branch_cap": max(500.0, min(1150.0, 850.0 + rng.uniform(-220.0, 220.0))),
                        "hull_cohesion": max(8.0, min(30.0, 18.0 + rng.uniform(-8.0, 10.0))),
                        "merchant_magnet": max(65.0, min(140.0, 100.0 + rng.uniform(-25.0, 30.0))),
                        "grab_start_swift": 1.0 if ((shard_index + i) % 3 != 2) else 0.0,
                    },
                )
            cand = build_full_team_zero_otm_hull_route(
                FastSim(model),
                g,
                rng=rng,
                tag=f"prior:{self.spec.name}:{g.name}",
                deadline=None,
            )
            out.append(cand)
        return out


def build_plugin() -> PriorPlugin:
    return FullTeamZeroOtmHullPlugin()
