"""Abstract prior registry & dynamic isolated plugin loader (Layer 3 interface).

Layer 2 (`solver/search_core/`) may import ONLY this module (the abstract protocol
and dynamic registry), never any concrete strategy plugin module. Concrete plugins
live under `solver/priors/plugins/` and are discovered dynamically at runtime so
removing any individual plugin file never breaks core execution or tests.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
import importlib
import pkgutil
import time
from typing import Any, Sequence

from solver.budget import SearchBudget
from solver.model import RouteCandidate, SeasonModel


@dataclass(frozen=True)
class PriorGene:
    """Explicitly parameterized strategy gene (zero hidden heuristic constants)."""

    name: str
    bagua_first: bool = True
    bagua_aggression: float = 1.0
    otm_cleanliness: float = 4.0
    max_otm_steps: int = 6
    portal_otm_max_steps: int = 8
    preserve_high_wm_threshold: int = 120
    camp_priority_weight: float = 1.0
    camp_min_food_threshold: int = 200
    team_spread_mode: str = "balanced_voronoi"
    milestone_horizon_frac: float = 0.42
    food_shadow_offset: float = 0.0
    prog_weight: float = 14.0
    buy_delay_steps: int = 0
    tail_food_slack: float = 1.16
    tail_otm_abort_steps: int = 14
    extra: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bagua_first": self.bagua_first,
            "bagua_aggression": self.bagua_aggression,
            "otm_cleanliness": self.otm_cleanliness,
            "max_otm_steps": self.max_otm_steps,
            "portal_otm_max_steps": self.portal_otm_max_steps,
            "preserve_high_wm_threshold": self.preserve_high_wm_threshold,
            "camp_priority_weight": self.camp_priority_weight,
            "camp_min_food_threshold": self.camp_min_food_threshold,
            "team_spread_mode": self.team_spread_mode,
            "milestone_horizon_frac": self.milestone_horizon_frac,
            "food_shadow_offset": self.food_shadow_offset,
            "prog_weight": self.prog_weight,
            "buy_delay_steps": self.buy_delay_steps,
            "tail_food_slack": self.tail_food_slack,
            "tail_otm_abort_steps": self.tail_otm_abort_steps,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class PriorSpec:
    """Self-describing metadata declared by every pluggable prior."""

    name: str
    description: str
    scope: str = "universal"  # "small" | "large" | "universal"
    default_genes: tuple[PriorGene, ...] = ()
    is_control: bool = False
    priority_small: int = 50
    priority_large: int = 50


class PriorPlugin(ABC):
    """Abstract base interface implemented by every isolated Layer 3 prior plugin."""

    spec: PriorSpec

    def supports(self, model: SeasonModel) -> bool:
        if self.spec.scope == "small":
            return model.num_tiles <= 200
        if self.spec.scope == "large":
            return model.num_tiles > 200
        return True

    @abstractmethod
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
        """Generate `1..count` legal initial `RouteCandidate` objects for `model`."""


class PriorRegistry:
    """Dynamic plugin registry discovering isolated priors under `solver.priors.plugins`."""

    def __init__(self, *, autoload: bool = True) -> None:
        self._plugins: dict[str, PriorPlugin] = {}
        self._load_errors: dict[str, str] = {}
        if autoload:
            self.discover_builtin_plugins()

    def register(self, plugin: PriorPlugin) -> None:
        self._plugins[plugin.spec.name] = plugin

    def unregister(self, name: str) -> None:
        self._plugins.pop(name, None)

    @property
    def load_errors(self) -> dict[str, str]:
        return dict(self._load_errors)

    def discover_builtin_plugins(self) -> None:
        """Dynamically discover plugins in `solver.priors.plugins` without static coupling."""
        try:
            pkg = importlib.import_module("solver.priors.plugins")
        except ImportError as exc:
            self._load_errors["solver.priors.plugins"] = str(exc)
            return
        pkg_paths = getattr(pkg, "__path__", None)
        if not pkg_paths:
            return
        for mod_info in sorted(pkgutil.iter_modules(pkg_paths), key=lambda m: m.name):
            if mod_info.name.startswith("_"):
                continue
            full_name = f"solver.priors.plugins.{mod_info.name}"
            try:
                mod = importlib.import_module(full_name)
            except Exception as exc:  # pragma: no cover - defensive isolation
                self._load_errors[full_name] = str(exc)
                continue
            factory = getattr(mod, "build_plugin", None)
            if callable(factory):
                plugin = factory()
                if isinstance(plugin, PriorPlugin):
                    self.register(plugin)
            else:
                direct = getattr(mod, "PLUGIN", None)
                if isinstance(direct, PriorPlugin):
                    self.register(direct)

    def names(self, model: SeasonModel | None = None) -> list[str]:
        return [p.spec.name for p in self.list_priors(model=model)]

    def get(self, name: str) -> PriorPlugin | None:
        return self._plugins.get(name)

    def list_priors(self, model: SeasonModel | None = None) -> list[PriorPlugin]:
        is_small = model is not None and model.num_tiles <= 200
        plugins = [p for p in self._plugins.values() if model is None or p.supports(model)]
        plugins.sort(
            key=lambda p: (
                -(p.spec.priority_small if is_small else p.spec.priority_large),
                p.spec.name,
            )
        )
        return plugins

    def select_for_shard(
        self,
        model: SeasonModel,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        requested_names: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
    ) -> list[PriorPlugin]:
        """Select a deterministic, shard-diversified ordered list of compatible priors."""
        excluded = set(exclude_names or ())
        avail = [p for p in self.list_priors(model) if p.spec.name not in excluded]
        if not avail:
            return []

        if requested_names:
            req_clean = [n.strip() for n in requested_names if n.strip() and n.strip().lower() != "auto"]
            if req_clean:
                picked = [self._plugins[n] for n in req_clean if n in self._plugins and self._plugins[n].supports(model) and n not in excluded]
                if picked:
                    return picked

        # Small maps prioritize exact small-map plugins first, then universal backups
        if model.num_tiles <= 200:
            small_first = [p for p in avail if p.spec.scope == "small"]
            others = [p for p in avail if p.spec.scope != "small"]
            if shard_index > 0 and len(others) > 1:
                rot = shard_index % len(others)
                others = others[rot:] + others[:rot]
            return small_first + others

        # Large maps: rotate primary strategy across shards while keeping control/orthogonal mix
        safe_cnt = max(1, int(shard_count))
        safe_idx = int(shard_index) % safe_cnt
        n = len(avail)
        if n <= 1:
            return avail
        rot = safe_idx % n
        ordered = avail[rot:] + avail[:rot]
        # Ensure at least one control group prior stays in every shard's top-3 when available
        controls = [p for p in ordered if p.spec.is_control]
        if controls and controls[0] not in ordered[:3] and len(ordered) >= 3:
            c0 = controls[0]
            ordered.remove(c0)
            ordered.insert(2, c0)
        return ordered

    def generate_portfolio(
        self,
        model: SeasonModel,
        budget: SearchBudget,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        seed: int = 0,
        prior_names: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        deadline: float | None = None,
    ) -> list[RouteCandidate]:
        """Generate a diversified initial candidate portfolio via registered plugins."""
        target = max(1, int(budget.master_portfolio_size))
        selected = self.select_for_shard(
            model,
            shard_index=shard_index,
            shard_count=shard_count,
            requested_names=prior_names,
            exclude_names=exclude_names,
        )
        if not selected:
            return []

        t_now = time.perf_counter()
        eff_dl = deadline if deadline is not None else (
            t_now + (max(0.35, budget.total_seconds * 0.72) if model.num_tiles > 200 else budget.total_seconds * 0.5)
        )

        # On small maps where a dedicated small-map MILP plugin is present, give it primary share
        if model.num_tiles <= 200 and selected[0].spec.scope == "small":
            small_cands = selected[0].generate(
                model,
                budget,
                seed=seed,
                shard_index=shard_index,
                shard_count=shard_count,
                count=target,
                deadline=eff_dl,
            )
            seen_s: set[tuple[int, int, int, int]] = {
                (c.pure_exp, c.food_left, c.total_otm, c.occupied_count) for c in small_cands
            }
            out_s = list(small_cands)
            if len(out_s) < target and len(selected) > 1 and time.perf_counter() < eff_dl:
                for p_fb in selected[1:]:
                    if len(out_s) >= target or time.perf_counter() >= eff_dl:
                        break
                    for c in p_fb.generate(
                        model,
                        budget,
                        seed=seed + len(out_s),
                        shard_index=shard_index,
                        shard_count=shard_count,
                        count=1,
                        deadline=eff_dl,
                    ):
                        sig = (c.pure_exp, c.food_left, c.total_otm, c.occupied_count)
                        if sig not in seen_s:
                            seen_s.add(sig)
                            out_s.append(c)
            out_s.sort(key=lambda c: c.rank_key, reverse=True)
            return out_s

        # Round-robin across selected orthogonal priors so every topology family competes!
        seen_sigs: set[tuple[int, int, int, int]] = set()
        portfolio: list[RouteCandidate] = []
        round_idx = 0
        max_rounds = max(1, (target + len(selected) - 1) // len(selected))
        while len(portfolio) < target and round_idx < max_rounds:
            for p_i, plugin in enumerate(selected):
                if len(portfolio) >= target:
                    break
                if portfolio and time.perf_counter() >= eff_dl:
                    break
                sub_seed = seed + round_idx * 97 + p_i * 13
                cands = plugin.generate(
                    model,
                    budget,
                    seed=sub_seed,
                    shard_index=shard_index,
                    shard_count=shard_count,
                    count=1,
                    deadline=eff_dl,
                )
                for c in cands:
                    sig = (c.pure_exp, c.food_left, c.total_otm, c.occupied_count)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        portfolio.append(c)
                        if len(portfolio) >= target:
                            break
            round_idx += 1

        portfolio.sort(key=lambda c: c.rank_key, reverse=True)
        return portfolio


_DEFAULT_REGISTRY: PriorRegistry | None = None


def default_registry(*, reload: bool = False) -> PriorRegistry:
    """Return the singleton default `PriorRegistry` (with dynamic plugin discovery)."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None or reload:
        _DEFAULT_REGISTRY = PriorRegistry(autoload=True)
    return _DEFAULT_REGISTRY


def generate_portfolio_from_registry(
    model: SeasonModel,
    budget: SearchBudget,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
    seed: int = 0,
    prior_names: Sequence[str] | None = None,
    exclude_names: Sequence[str] | None = None,
    deadline: float | None = None,
) -> list[RouteCandidate]:
    """Convenience entry point used by Layer 2 without importing concrete plugins."""
    return default_registry().generate_portfolio(
        model,
        budget,
        shard_index=shard_index,
        shard_count=shard_count,
        seed=seed,
        prior_names=prior_names,
        exclude_names=exclude_names,
        deadline=deadline,
    )


def perturb_gene(gene: PriorGene, rng_val: float, variant_idx: int) -> PriorGene:
    """Create a deterministic gene perturbation for multi-sample / stall-switch & opening exploration."""
    # Deterministic secondary quasi-random projections in [0, 1) from (rng_val, variant_idx)
    r1 = float(rng_val)
    r2 = (r1 * 1.61803398875 + float(variant_idx) * 0.38196601125) % 1.0
    r3 = (r1 * 2.41421356237 + float(variant_idx) * 0.29289321881) % 1.0
    delta = (r1 - 0.5) * 0.036

    new_buy_delay = gene.buy_delay_steps
    if gene.buy_delay_steps > 0:
        shift_b = int(round((r2 - 0.5) * 6.0))
        new_buy_delay = max(1, min(14, gene.buy_delay_steps + shift_b))

    new_extra_list: list[tuple[str, float]] = []
    for k, v in gene.extra:
        fv = float(v)
        if k == "tower_defer_frac":
            nv = max(0.0, min(0.85, fv + (r2 - 0.5) * 0.40))
        elif k == "camp_branch_cap":
            nv = max(350.0, min(1300.0, fv + (r3 - 0.5) * 320.0))
        elif k == "low_eff_cutoff_ratio":
            nv = max(0.75, min(0.99, fv + (r2 - 0.5) * 0.04))
        elif k == "merchant_magnet":
            nv = max(40.0, min(160.0, fv + (r3 - 0.5) * 45.0))
        elif k == "steiner_mode":
            nv = float((int(round(fv)) + variant_idx) % 3)
        elif k == "camp_blitz_mode":
            nv = float((int(round(fv)) + variant_idx) % 3)
        elif k == "sync_wm_bagua":
            nv = 1.0 if ((int(round(fv)) + (1 if r3 > 0.78 else 0)) % 2 == 1) else 0.0
        elif k == "relay_steps_t1" and new_buy_delay > 0:
            nv = float(max(0, min(10, int(round(fv + (r3 - 0.5) * 4.0)))))
        else:
            nv = fv
        new_extra_list.append((k, nv))

    return replace(
        gene,
        name=f"{gene.name}_v{variant_idx}",
        food_shadow_offset=max(-0.045, min(0.045, gene.food_shadow_offset + delta)),
        milestone_horizon_frac=max(0.0, min(0.65, gene.milestone_horizon_frac + (r1 - 0.5) * 0.14)),
        otm_cleanliness=max(1.2, gene.otm_cleanliness * (0.85 + 0.30 * r1)),
        camp_priority_weight=max(0.0, gene.camp_priority_weight * (0.82 + 0.36 * r2)),
        buy_delay_steps=new_buy_delay,
        tail_food_slack=max(1.04, min(1.22, gene.tail_food_slack + (r3 - 0.5) * 0.06)),
        extra=tuple(new_extra_list),
    )


__all__ = [
    "PriorGene",
    "PriorSpec",
    "PriorPlugin",
    "PriorRegistry",
    "default_registry",
    "generate_portfolio_from_registry",
    "perturb_gene",
]
