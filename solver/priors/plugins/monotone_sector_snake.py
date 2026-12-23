"""Isolated Prior Plugin: Monotone 2-Sector Wall-Hugging Snake + Unblocked 0-OTM Camp-TSP."""
from __future__ import annotations

from dataclasses import replace
import time

from solver.budget import SearchBudget
from solver.fast_sim import FastSim
from solver.model import RouteCandidate, SeasonModel
from solver.priors._full_team_hull_engine import is_full_team_start
from solver.priors._parametric_engine import make_prior_rng
from solver.priors._sector_wm_engine import build_monotone_sector_snake_route
from solver.priors.registry import PriorGene, PriorPlugin, PriorSpec, perturb_gene


def _with_extra(gene: PriorGene, updates: dict[str, float]) -> PriorGene:
    merged = dict(gene.extra)
    merged.update(updates)
    return replace(gene, extra=tuple(sorted(merged.items())))


class MonotoneSectorSnakePlugin(PriorPlugin):
    spec = PriorSpec(
        name="monotone_sector_snake",
        description=(
            "Multi-topology Steiner opening + unblocked 0-OTM Camp-TSP chains + disjoint "
            "balanced Voronoi 2-sector wall-hugging non-cut boundary-peeling sweep + Joint "
            "Merchant Steiner hull + proximity-gated Watchtowers + exact scroll-aware TSP WM."
        ),
        scope="large",
        default_genes=(
            PriorGene(
                name="snake_shared_mid50",
                bagua_first=True,
                bagua_aggression=2.6,
                otm_cleanliness=3.9,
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
                    ("budget_slack", 0.968),
                    ("camp_branch_cap", 840.0),
                    ("grab_start_swift", 1.0),
                    ("low_eff_cutoff_ratio", 0.955),
                    ("max_wt_pop_otm", 4.0),
                    ("relay_steps_t1", 6.0),
                    ("steiner_exp_w", 0.45),
                    ("steiner_lv_pen", 38.0),
                    ("steiner_mode", 2.0),
                    ("tower_defer_frac", 0.48),
                ),
            ),
            PriorGene(
                name="snake_compfirst_mid60",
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
                    ("budget_slack", 0.978),
                    ("camp_branch_cap", 860.0),
                    ("grab_start_swift", 1.0),
                    ("low_eff_cutoff_ratio", 0.955),
                    ("max_wt_pop_otm", 4.0),
                    ("relay_steps_t1", 8.0),
                    ("steiner_exp_w", 0.45),
                    ("steiner_lv_pen", 40.0),
                    ("steiner_mode", 1.0),
                    ("tower_defer_frac", 0.60),
                ),
            ),
            PriorGene(
                name="snake_disjoint_late68",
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
                food_shadow_offset=0.002,
                prog_weight=30.0,
                buy_delay_steps=6,
                tail_food_slack=1.12,
                tail_otm_abort_steps=10,
                extra=(
                    ("budget_slack", 0.982),
                    ("camp_branch_cap", 820.0),
                    ("grab_start_swift", 1.0),
                    ("low_eff_cutoff_ratio", 0.955),
                    ("max_wt_pop_otm", 5.0),
                    ("relay_steps_t1", 6.0),
                    ("steiner_exp_w", 0.45),
                    ("steiner_lv_pen", 38.0),
                    ("steiner_mode", 0.0),
                    ("tower_defer_frac", 0.68),
                ),
            ),
        ),
        is_control=False,
        priority_small=0,
        priority_large=101,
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
        defer_grid = (0.38, 0.50, 0.60, 0.70)
        slack_grid = (0.962, 0.972, 0.980, 0.988)
        for i in range(max(1, int(count))):
            if out and deadline is not None and time.perf_counter() >= deadline:
                break
            rng = make_prior_rng(seed, shard_index, shard_count, i + 179)
            base_g = gene_override if gene_override is not None else genes[(shard_index + i) % len(genes)]
            if i == 0 and shard_index == 0 and seed == 0 and gene_override is None:
                g = base_g
            else:
                g = perturb_gene(base_g, rng.random(), i)
                d_choice = defer_grid[(shard_index + i + seed) % len(defer_grid)]
                s_choice = slack_grid[(shard_index + i + (seed // 2)) % len(slack_grid)]
                s_mode = float((shard_index + i + (seed // 2)) % 3)
                r0 = max(0, min(11, int(base_g.buy_delay_steps) + rng.randint(-3, 3))) if model.purchase_exp > 0 else 0
                r1 = max(0, min(8, r0 + rng.randint(-2, 1))) if r0 > 0 else 0
                g = replace(g, buy_delay_steps=r0)
                g = _with_extra(
                    g,
                    {
                        "tower_defer_frac": max(0.25, min(0.80, d_choice + rng.uniform(-0.06, 0.06))),
                        "budget_slack": max(0.95, min(0.995, s_choice + rng.uniform(-0.008, 0.008))),
                        "steiner_mode": s_mode,
                        "relay_steps_t1": float(r1),
                        "low_eff_cutoff_ratio": max(0.945, min(0.975, 0.955 + rng.uniform(-0.008, 0.012))),
                        "camp_branch_cap": max(520.0, min(1100.0, 840.0 + rng.uniform(-200.0, 200.0))),
                        "max_wt_pop_otm": float(max(2, min(7, 4 + rng.randint(-1, 2)))),
                        "grab_start_swift": 1.0 if ((shard_index + i) % 3 != 2) else 0.0,
                    },
                )
            cand = build_monotone_sector_snake_route(
                FastSim(model),
                g,
                rng=rng,
                tag=f"prior:{self.spec.name}:{g.name}",
                deadline=None,
            )
            out.append(cand)
        return out


def build_plugin() -> PriorPlugin:
    return MonotoneSectorSnakePlugin()
