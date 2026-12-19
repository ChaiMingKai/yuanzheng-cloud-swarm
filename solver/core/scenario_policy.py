"""Named Solver scenarios for unresolved fixed-teleport semantics.

The names are part of run identity.  They do not close the underlying server
unknown; the current conditional scenario supplies only the remaining numeric
hypotheses while preserving the fixed-teleport structure already closed by
user evidence.

v48 identity note
-----------------
The pre-v48 conditional scenario used the literal
``conditional_fixed_teleport_position_only`` and also assumed that first
activation did *not* occupy the remote endpoint and consumed 0 strategic-buff
counts.  v47/v48 evidence closed those two quantities in the opposite
direction.  Reusing the old scenario string would silently reinterpret saved
artifacts, so the current scenario has a versioned identity instead.  The old
identity remains available only as an explicitly named historical replay world;
compatibility checks therefore reject mixing it with the current v48 world.
"""
from __future__ import annotations

from rules_engine.policy import FixedTeleportFirstUse, FixedTeleportPolicy

SCENARIO_BLOCKED_UNKNOWN = "blocked_unknown"
SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48 = "conditional_fixed_teleport_position_only"
SCENARIO_CONDITIONAL_POSITION_ONLY = "conditional_fixed_teleport_position_only_v48"
# Backward-compatible alias for saved JSON scenario tags
SCENARIO_CONDITIONAL_POSITION_ONLY_V48 = SCENARIO_CONDITIONAL_POSITION_ONLY
SCENARIOS = (
    SCENARIO_BLOCKED_UNKNOWN,
    SCENARIO_CONDITIONAL_POSITION_ONLY,
    SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48,
)

__all__ = [
    "SCENARIO_BLOCKED_UNKNOWN",
    "SCENARIO_CONDITIONAL_POSITION_ONLY",
    "SCENARIO_CONDITIONAL_POSITION_ONLY_V48",
    "SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48",
    "SCENARIOS",
    "fixed_teleport_policy",
]


def fixed_teleport_policy(name: str) -> FixedTeleportPolicy:
    """Return the explicit fixed-teleport policy for a named Solver scenario."""
    if name == SCENARIO_BLOCKED_UNKNOWN:
        return FixedTeleportPolicy()
    if name == SCENARIO_CONDITIONAL_POSITION_ONLY_PRE_V48:
        return FixedTeleportPolicy(
            first_use=FixedTeleportFirstUse.SCENARIO,
            activates_near_endpoint_as_occupied=False,
            activates_remote_endpoint_as_occupied=False,
            remote_endpoint_rank_exp=0,
            strategic_buff_counts_consumed=0,
            action_cost_after_activation=0,
            confidence="PRE_V48_CONDITIONAL_POSITION_ONLY_MANUAL_REPLAY",
        )
    if name in (SCENARIO_CONDITIONAL_POSITION_ONLY, SCENARIO_CONDITIONAL_POSITION_ONLY_V48):
        return FixedTeleportPolicy(
            first_use=FixedTeleportFirstUse.SCENARIO,
            activates_near_endpoint_as_occupied=False,
            # v47 USER-CONFIRMED baseline: first activation occupies remote B.
            activates_remote_endpoint_as_occupied=True,
            remote_endpoint_rank_exp=0,
            # v48 USER-CONFIRMED baseline: every actual hop spends one count.
            strategic_buff_counts_consumed=1,
            action_cost_after_activation=0,
            confidence="CONDITIONAL_POSITION_ONLY_V48_MANUAL_REPLAY",
        )
    raise ValueError(f"unknown Solver scenario {name!r}; expected one of {SCENARIOS}")
