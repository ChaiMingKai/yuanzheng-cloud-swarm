"""Simulator pure serialization compatibility package."""
from __future__ import annotations

from .model import StrictZeroSeedGuard, make_solver_engine, scenario_snapshot, verify_solver_route
from .result import (
    BEST_FOUND, PROVEN_STATUSES, ROUTE_INDEX_NAME, SEASON_TERMINAL_LEXICOGRAPHIC,
    ReplayMismatch, ReplayStep, ResultError, SensitivityFinding, SolverResult,
    build_step, encode_action, engine_for, route_header, route_index, route_label, rules_fingerprint, state_digest,
)
from .scenario_policy import (
    SCENARIO_BLOCKED_UNKNOWN, SCENARIO_CONDITIONAL_POSITION_ONLY,
    SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48, SCENARIO_CONDITIONAL_POSITION_ONLY_V48,
    SCENARIOS, fixed_teleport_policy,
)
