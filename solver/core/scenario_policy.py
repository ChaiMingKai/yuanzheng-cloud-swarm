"""Named scenarios for fixed-teleport rule resolution."""
from __future__ import annotations
from rules_engine.policy import FixedTeleportFirstUse, FixedTeleportPolicy

SCENARIO_BLOCKED_UNKNOWN = "blocked_unknown"
SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48 = "conditional_fixed_teleport_position_only"
SCENARIO_CONDITIONAL_POSITION_ONLY = "conditional_fixed_teleport_position_only_v48"
SCENARIO_CONDITIONAL_POSITION_ONLY_V48 = SCENARIO_CONDITIONAL_POSITION_ONLY
SCENARIOS = (SCENARIO_BLOCKED_UNKNOWN, SCENARIO_CONDITIONAL_POSITION_ONLY, SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48)


def fixed_teleport_policy(name: str) -> FixedTeleportPolicy:
    """Return the fixed-teleport policy for a named scenario."""
    if name == SCENARIO_BLOCKED_UNKNOWN: return FixedTeleportPolicy()
    if name == SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48:
        return FixedTeleportPolicy(first_use=FixedTeleportFirstUse.SCENARIO, activates_near_endpoint_as_occupied=False,
                                   activates_remote_endpoint_as_occupied=False, remote_endpoint_rank_exp=0,
                                   strategic_buff_counts_consumed=0, action_cost_after_activation=0,
                                   confidence="PRE_V48_CONDITIONAL_POSITION_ONLY_MANUAL_REPLAY")
    if name in (SCENARIO_CONDITIONAL_POSITION_ONLY, SCENARIO_CONDITIONAL_POSITION_ONLY_V48):
        return FixedTeleportPolicy(first_use=FixedTeleportFirstUse.SCENARIO, activates_near_endpoint_as_occupied=False,
                                   activates_remote_endpoint_as_occupied=True, remote_endpoint_rank_exp=0,
                                   strategic_buff_counts_consumed=1, action_cost_after_activation=0,
                                   confidence="CONDITIONAL_POSITION_ONLY_V48_MANUAL_REPLAY")
    raise ValueError(f"unknown Solver scenario {name!r}; expected one of {SCENARIOS}")
