"""Compatibility re-exports for `solver.core.model`."""
from __future__ import annotations

from solver.model import StrictZeroSeedGuard, make_solver_engine, scenario_snapshot
from solver.verify import verify_solver_route

__all__ = ["StrictZeroSeedGuard", "make_solver_engine", "scenario_snapshot", "verify_solver_route"]
