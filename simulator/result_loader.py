"""Scenario-aware engine reconstruction for Simulator JSON result playback."""
from __future__ import annotations

from rules_engine.engine import RulesEngine
from rules_engine.movement import default_movement_model
from rules_engine.policy import RulePolicy, SwiftZeroPolicy, TradeReleveling
from rules_engine.weekly import WEEKLY_POLICIES
from solver.core import result as _solver_result
from solver.core.result import ResultError, SolverResult
from solver.core.scenario_policy import fixed_teleport_policy


def engine_for(result: SolverResult, data=None) -> RulesEngine:
    """Rebuild the exact RulesEngine for a viewer, including named Solver scenarios."""
    p = result.policies
    if p.get("fixed_teleport") != "SCENARIO":
        return _solver_result.engine_for(result, data)

    scenario = p.get("scenario")
    if not scenario:
        raise ResultError(
            "artifact uses a SCENARIO fixed-teleport policy but stores no named scenario; "
            "the unresolved scenario numbers cannot be guessed"
        )

    try:
        fixed_teleport = fixed_teleport_policy(scenario)
        swift = SwiftZeroPolicy(
            p.get("swift_zero", SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO.value)
        )
        weekly = WEEKLY_POLICIES[p.get("weekly", "GUARANTEED")]
        trade_relevel = TradeReleveling(
            p.get("trade_relevel", TradeReleveling.PRE_V38_TRADE_DOES_NOT_RELEVEL.value)
        )
    except (KeyError, ValueError) as exc:
        raise ResultError(
            f"artifact names a scenario or policy this build does not have: {exc}"
        ) from exc

    label = p.get("movement_model", "OWN_TERRITORY_STANDARD")
    no_otm_labels = (
        "NO_OWN_TERRITORY_MOVE_RETIRED_V13_READING",
        "V16_NO_OWN_TERRITORY_MOVE_RETIRED_V13_READING",
    )
    valid_otm_labels = ("OWN_TERRITORY_STANDARD", "V17_GRID_JUMP_DISABLED")
    if label not in (*valid_otm_labels, *no_otm_labels):
        raise ResultError(
            f"artifact was produced under movement model {label!r}, which is no longer supported"
        )
    policy = RulePolicy(
        swift_zero=swift,
        fixed_teleport=fixed_teleport,
        trade_relevel=trade_relevel,
    )
    model = default_movement_model(
        fixed_teleport=policy.fixed_teleport,
        own_territory_move=label not in no_otm_labels,
    )
    return RulesEngine(data, policy=policy, movement_model=model, weekly_plan=weekly)
