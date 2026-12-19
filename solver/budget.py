"""Centralized, strictly monotone, unbounded search-budget configuration.

All heuristic widths, horizon discretizations, window sizes, node revisit
multiplicities, iteration counts, and solver time limits live exclusively in
`SearchBudget`. Business logic modules in `solver/` must never embed magic
cutoff literals outside `SearchBudget`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os


def resolve_cp_workers(explicit: int | None = None) -> int:
    """Resolve CP-SAT / parallel solver thread count from explicit arg or env."""
    if explicit is not None:
        if int(explicit) < 1:
            raise ValueError(f"cp_workers must be >= 1, got {explicit}")
        return int(explicit)
    raw = os.environ.get("SOLVER_CP_WORKERS", "").strip()
    if not raw:
        return 1
    try:
        val = int(raw)
    except ValueError:
        return 1
    return max(1, val)


def _scale_int(base_val: int, factor: float) -> int:
    return max(1, int(math.ceil(base_val * factor)))


def _scale_float(base_val: float, factor: float) -> float:
    return float(base_val) * float(factor)


@dataclass(frozen=True)
class SearchBudget:
    """Single source of heuristic search widths and solver compute budgets.

    Every capacity, window, multiplicity, and iteration field scales
    monotonically without upper ceiling under `.scaled(factor)`.
    """

    scale_factor: float = 1.0
    total_seconds: float = 10.0
    cp_workers: int = 1

    # Global master time-indexed relaxation & rollout decoding (`master_plan.py`)
    master_time_buckets: int = 20
    master_portfolio_size: int = 6
    master_milp_seconds: float = 2.0
    master_beam_width: int = 8

    # Admissible dual relaxation & exact dominance cache (`bounds.py`)
    bound_relaxation_passes: int = 4
    dominance_table_capacity: int = 8192

    # Coupled spatio-temporal window solver (`subproblem.py`)
    subproblem_max_tiles: int = 64
    subproblem_max_days: int = 48
    max_revisit_copies_per_tile: int = 4
    subproblem_seconds: float = 1.5
    tail_beam_width: int = 32

    # Cross-period anytime LNS engine (`lns.py`)
    lns_max_iterations: int = 60
    macro_candidates_per_iter: int = 8
    accept_temperature_init: float = 16.0

    def __post_init__(self) -> None:
        if self.scale_factor <= 0.0 or not math.isfinite(self.scale_factor):
            raise ValueError(f"scale_factor must be finite and > 0, got {self.scale_factor}")
        if self.total_seconds <= 0.0 or not math.isfinite(self.total_seconds):
            raise ValueError(f"total_seconds must be finite and > 0, got {self.total_seconds}")
        if self.cp_workers < 1:
            raise ValueError(f"cp_workers must be >= 1, got {self.cp_workers}")

    def scaled(self, factor: float) -> SearchBudget:
        """Return a strictly monotone, ceiling-free scaled copy of this budget."""
        f = float(factor)
        if f <= 0.0 or not math.isfinite(f):
            raise ValueError(f"factor must be finite and > 0, got {factor}")
        return SearchBudget(
            scale_factor=_scale_float(self.scale_factor, f),
            total_seconds=_scale_float(self.total_seconds, f),
            cp_workers=self.cp_workers,
            master_time_buckets=_scale_int(self.master_time_buckets, f),
            master_portfolio_size=_scale_int(self.master_portfolio_size, f),
            master_milp_seconds=_scale_float(self.master_milp_seconds, f),
            master_beam_width=_scale_int(self.master_beam_width, f),
            bound_relaxation_passes=_scale_int(self.bound_relaxation_passes, f),
            dominance_table_capacity=_scale_int(self.dominance_table_capacity, f),
            subproblem_max_tiles=_scale_int(self.subproblem_max_tiles, f),
            subproblem_max_days=_scale_int(self.subproblem_max_days, f),
            max_revisit_copies_per_tile=_scale_int(self.max_revisit_copies_per_tile, f),
            subproblem_seconds=_scale_float(self.subproblem_seconds, f),
            tail_beam_width=_scale_int(self.tail_beam_width, f),
            lns_max_iterations=_scale_int(self.lns_max_iterations, f),
            macro_candidates_per_iter=_scale_int(self.macro_candidates_per_iter, f),
            accept_temperature_init=_scale_float(self.accept_temperature_init, f),
        )

    def with_overrides(
        self,
        *,
        total_seconds: float | None = None,
        cp_workers: int | None = None,
    ) -> SearchBudget:
        """Override wall-clock seconds (proportionally scaling sub-timeouts) or workers."""
        updates: dict[str, int | float] = {}
        if total_seconds is not None:
            new_total = float(total_seconds)
            if new_total <= 0.0 or not math.isfinite(new_total):
                raise ValueError(f"total_seconds must be finite and > 0, got {total_seconds}")
            ratio = new_total / self.total_seconds
            updates["total_seconds"] = new_total
            updates["master_milp_seconds"] = _scale_float(self.master_milp_seconds, ratio)
            updates["subproblem_seconds"] = _scale_float(self.subproblem_seconds, ratio)
        if cp_workers is not None:
            updates["cp_workers"] = resolve_cp_workers(cp_workers)
        return replace(self, **updates) if updates else self

    @classmethod
    def base(cls, *, cp_workers: int | None = None) -> SearchBudget:
        """Return the unit-scale baseline budget."""
        return cls(cp_workers=resolve_cp_workers(cp_workers))

    @classmethod
    def preset(
        cls,
        name: str = "standard",
        *,
        total_seconds: float | None = None,
        cp_workers: int | None = None,
    ) -> SearchBudget:
        """Build a named preset by scaling the canonical base budget."""
        key = name.strip().lower()
        presets: dict[str, tuple[float, float]] = {
            "smoke": (0.5, 3.0),
            "ci": (1.0, 10.0),
            "standard": (2.0, 120.0),
            "cloud": (4.0, 420.0),
        }
        if key not in presets:
            raise ValueError(f"Unknown SearchBudget preset {name!r}; expected one of {sorted(presets)}")
        scale, default_sec = presets[key]
        scaled_b = cls.base(cp_workers=cp_workers).scaled(scale)
        preset_b = replace(scaled_b, total_seconds=default_sec)
        return preset_b.with_overrides(
            total_seconds=total_seconds,
            cp_workers=cp_workers,
        )
