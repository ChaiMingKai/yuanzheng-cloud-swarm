"""Live rules and explicit alternatives for historical replay.

The default policy admits Swift at zero AP, activates both portal endpoints
on first use, and spends one charge per active strategic buff on every hop.

2026-11-27 live-server disproof of GRID_JUMP (跳格子)
-----------------------------------------------------
Cross-unoccupied `GRID_JUMP` was 100% disproved via 12 zero-cost live server
queries on S25 (Map 29) and permanently removed from `rules_engine/`,
`canonical/`, and adapters. The live server strictly uses pure owned-territory
connected-graph `OWN_TERRITORY_MOVE` (`50 + 10n`, or `40 + 8n` under 八卦,
matching `NinkaiEnseiMapPath` A* over `grid_bitset`). Do NOT re-introduce
`GridJumpPolicy` or cross-unoccupied jumping.

None of these carries a default that pretends to be evidence.  Every policy
object states its own `confidence`, and anything the search produces while a
non-`SERVER_CONFIRMED` policy is active must be reported with that label
attached -- see `solver.confidence`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

#: A rule the client indicates strongly but the server owns.  Not evidence.
STRONG_CLIENT_EVIDENCE = "STRONG_CLIENT_EVIDENCE"
SERVER_UNCONFIRMED = "SERVER_UNCONFIRMED"
SERVER_ONLY = "SERVER_ONLY"
SCENARIO_INPUT = "SCENARIO_INPUT"


# ---------------------------------------------------------------- 迅疾 at 0
class SwiftZeroPolicy(str, Enum):
    """v13 36.A / 36.E P0-2.

    ``ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO`` reproduces the only admission gate
    the client actually contains -- ``NinkaiEnseiMapTeamItem.onTargetSweepBtnClick``
    computes ``actionRemain = action_times + sum(remaining_steps for gain_type == 1)``
    and rejects only when that total is ``<= 0``.  Five examined gates contain no
    separate ``raw action_times > 0`` test.

    ``REQUIRE_RAW_ACTION`` is the opposite hypothesis: the server keeps a raw
    action check and 迅疾 only skips the decrement.  It exists so a sensitivity
    run can price the difference from the confirmed S25 behavior.
    """
    ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO = "ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO"
    REQUIRE_RAW_ACTION = "REQUIRE_RAW_ACTION"

    @property
    def confidence(self) -> str:
        if self is SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO:
            return f"VIDEO_CONFIRMED_S25_DAY1 + {STRONG_CLIENT_EVIDENCE}"
        return f"ALTERNATIVE_HYPOTHESIS / {SERVER_UNCONFIRMED}"

    @property
    def unknown_id(self) -> str:
        return "UNK-SWIFT-ZERO-ACTION"


#: Live-confirmed on S25 Day 1.
DEFAULT_SWIFT_ZERO_POLICY = SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO


# ----------------------------------------------- 远征商人 and the warrant level
class TradeReleveling(str, Enum):
    """Does a 远征商人 transaction re-level the warrant the way every other
    EXP-paying tile resolution does?

    ``RELEVEL_LIKE_EVERY_OTHER_TILE`` is the rule.  ``TRADE`` resolves a tile,
    pays that tile's Rank EXP through ``_occupy_tile``, and 100 EXP is 100 EXP
    wherever it came from -- ``levels.json`` names one flat ladder and no
    exception for merchants.

    ``PRE_V38_TRADE_DOES_NOT_RELEVEL`` is what the engine actually did until
    v38: the ``OCCUPY``, ``TRAIN`` and ``CLAIM_WEEKLY`` branches each called
    ``_relevel`` and the ``TRADE`` branch did not, so a merchant that crossed a
    100-EXP boundary left ``level`` one behind until the next occupation.  It was
    found by `solver.independent_audit`, which recomputes the level from the
    canonical ladder instead of reading it back out of the engine.

    It matters twice, and neither is cosmetic:

    * the 05:00 Food grant reads the level held **at that instant**
      (``NinkaiEnseiLevelConfig.foodDaily``), so a trade late in a day that
      should have levelled the warrant paid the previous level's grant;
    * ``_apply_team_unlocks`` is driven by level, so a Lv20 / Lv60 crossing that
      a merchant paid for could be deferred, and with it a team's spawn.

    The superseded reading is retained because every V33-V37 artifact was
    produced under it -- ``solver.result.engine_for`` selects it for them, so
    they still replay digest-for-digest against the rule that wrote them.
    """
    RELEVEL_LIKE_EVERY_OTHER_TILE = "RELEVEL_LIKE_EVERY_OTHER_TILE"
    PRE_V38_TRADE_DOES_NOT_RELEVEL = "PRE_V38_TRADE_DOES_NOT_RELEVEL"

    @property
    def confidence(self) -> str:
        if self is TradeReleveling.RELEVEL_LIKE_EVERY_OTHER_TILE:
            return "CONFIRMED_TEXT (RuleConfig 271, one flat 100-EXP ladder)"
        return "SUPERSEDED_ENGINE_BEHAVIOUR — retained for replaying pre-v38 artifacts"

    @property
    def unknown_id(self) -> str:
        return "V38-TRADE-RELEVEL"


DEFAULT_TRADE_RELEVELING = TradeReleveling.RELEVEL_LIKE_EVERY_OTHER_TILE


# ------------------------------------------- 迅疾 / 兵粮 / 战勋 acquisition order
class BuffAcquisitionOrder(str, Enum):
    """Is a strategic buff active during the very occupation that GRANTED it?

    canonical/strategic_buffs.json `consume_rule` is VIDEO_CONFIRMED and says "a
    successful occupation of any tile consumes one count".  It settles which
    *actions* consume a count.  It says nothing about **ordering** -- whether a
    buff a tower hands over is already running while that tower is being taken --
    and up to v20 the engine happened to grant first and consume second, so
    taking the Lv1 迅疾 tower 3511 produced 迅疾 = 4 out of 5.

    ``GRANT_AFTER_CONSUME`` is the reading the user observed live while hand-
    playing the uploader's route in 手动模拟: after occupying 3511 the game shows
    **5**.  It is `USER_CONFIRMED`, and it does not contradict `consume_rule` --
    it refines it.  A buff that did not exist when the action began cannot have
    been spent by it.  Note the engine already got the *other* half right: cost
    and reward are computed from the pre-action state, so a fresh 兵粮 never
    discounted its own tower and a fresh 战勋 never boosted its own EXP.  Only
    the decrement was ordered wrongly.

    ``CONSUME_ON_ACQUISITION`` is the v12-v20 behaviour, kept reachable so the
    difference stays measurable rather than argued about. It is not known to be
    right; it is known to disagree with a live observation.
    """
    GRANT_AFTER_CONSUME = "GRANT_AFTER_CONSUME"
    CONSUME_ON_ACQUISITION = "CONSUME_ON_ACQUISITION"

    @property
    def confidence(self) -> str:
        if self is BuffAcquisitionOrder.GRANT_AFTER_CONSUME:
            return f"USER_CONFIRMED / {SERVER_UNCONFIRMED}"
        return f"SUPERSEDED_BY_USER_OBSERVATION / {SERVER_UNCONFIRMED}"

    @property
    def unknown_id(self) -> str:
        return "UNK-BUFF-ACQUISITION-ORDER"


#: v21 default.  See the class docstring: a live observation, not a guess.
DEFAULT_BUFF_ACQUISITION_ORDER = BuffAcquisitionOrder.GRANT_AFTER_CONSUME


# ------------------------------------------------------- fixed teleport A/B
class FixedTeleportFirstUse(str, Enum):
    """Retain the unresolved option for historical scenarios."""
    BLOCKED_UNKNOWN = "BLOCKED_UNKNOWN"
    SCENARIO = "SCENARIO"


@dataclass(frozen=True)
class FixedTeleportPolicy:
    """Default to both endpoints and zero EXP. None indicates an unresolved input."""
    first_use: FixedTeleportFirstUse = FixedTeleportFirstUse.SCENARIO
    activates_near_endpoint_as_occupied: bool | None = True
    activates_remote_endpoint_as_occupied: bool | None = True
    remote_endpoint_rank_exp: int | None = 0
    strategic_buff_counts_consumed: int | None = 1
    action_cost_after_activation: int | None = 0
    confidence: str = "VIDEO_CONFIRMED_ALL_SEASONS_BOTH_ENDPOINTS"
    unknown_id: str = "UNK-TELEPORT-STATE-TRANSITION"

    @property
    def first_use_resolved(self) -> bool:
        return self.first_use is FixedTeleportFirstUse.SCENARIO and not self.open_questions()

    def open_questions(self) -> tuple[str, ...]:
        out = []
        if self.activates_near_endpoint_as_occupied is None:
            out.append("near-endpoint occupied state on first activation")
        if self.activates_remote_endpoint_as_occupied is None:
            out.append("remote endpoint occupation")
        if self.strategic_buff_counts_consumed is None:
            out.append("strategic buff consumption")
        if self.action_cost_after_activation is None:
            out.append("action cost")
        if self.remote_endpoint_rank_exp is None:
            out.append("Rank EXP paid by the remote endpoint")
        return tuple(out)


DEFAULT_FIXED_TELEPORT_POLICY = FixedTeleportPolicy()


# --------------------------------------------------------- 跳过战斗 semantics
@dataclass(frozen=True)
class SkipBattlePolicy:
    """What the live 跳过战斗 checkbox does.  A COMBAT-RESOLUTION mode, not movement.

    The trace (`tools.v15_rules.SKIP_BATTLE`) found a combat-power-gated battle
    presentation preference: a client PlayerPref, read at battle start, that
    sends ``{operate = 4, dst_grid}`` -- byte-identical to a normal challenge on
    the SAME target grid.  It skips the battle *scene*, never a map grid.

    Under this project's objective -- combat power ignored, every legal battle
    assumed winnable -- it is objective-neutral, which is why no transition
    branches on it.  It is modelled on OCCUPY via
    `RulesEngine.skip_battle_available`.

    **This policy holds no movement fields, by design.**  v14 gave it a
    `assume_skips_intermediate_tiles` switch and a hypothesised price, which was
    the conflation this module now exists to prevent.
    """
    #: the client-code reading: a presentation mode, no state effect.
    battle_presentation_only: bool = True
    #: the tile config field that gates the toggle (NinkaiEnseiGridSummaryConfig args[2])
    combat_power_gate_arg_index: int = 2
    #: only ordinary battle tiles ever show the toggle
    applies_to_tile_types: tuple[int, ...] = (201,)
    confidence: str = "CONFIRMED_CLIENT_CODE"
    unknown_id: str = "UNK-SKIP-BATTLE-TRANSITION"
    label: str = "BATTLE_PRESENTATION_ONLY"

    @property
    def is_movement(self) -> bool:
        """Always False.  Kept as an explicit assertion rather than a comment."""
        return False

    @property
    def changes_any_delta(self) -> bool:
        """Whether ticking the box can alter Food, Action, EXP, occupied or buffs.

        False, and the reason is stronger than an inference: the server receives
        an identical request either way, so it cannot charge differently.
        """
        return not self.battle_presentation_only


DEFAULT_SKIP_BATTLE_POLICY = SkipBattlePolicy()


# ------------------------------------------------------------------- bundle
@dataclass(frozen=True)
class RulePolicy:
    """The complete switchable-rule configuration for one engine instance."""
    swift_zero: SwiftZeroPolicy = DEFAULT_SWIFT_ZERO_POLICY
    fixed_teleport: FixedTeleportPolicy = field(default_factory=FixedTeleportPolicy)
    #: combat resolution -- NOT movement (v15)
    skip_battle: SkipBattlePolicy = field(default_factory=SkipBattlePolicy)
    #: v21: whether a tower buff is already running during its own capture
    buff_acquisition: BuffAcquisitionOrder = DEFAULT_BUFF_ACQUISITION_ORDER
    #: v38: whether a merchant transaction re-levels the warrant
    trade_relevel: TradeReleveling = DEFAULT_TRADE_RELEVELING

    def confidence_notes(self) -> dict[str, str]:
        """What a result produced under this policy must be reported with."""
        return {
            self.swift_zero.unknown_id: f"{self.swift_zero.value} ({self.swift_zero.confidence})",
            self.fixed_teleport.unknown_id:
                f"{self.fixed_teleport.first_use.value} ({self.fixed_teleport.confidence})",
            self.skip_battle.unknown_id:
                f"{self.skip_battle.label} ({self.skip_battle.confidence})",
            self.buff_acquisition.unknown_id:
                f"{self.buff_acquisition.value} ({self.buff_acquisition.confidence})",
            self.trade_relevel.unknown_id:
                f"{self.trade_relevel.value} ({self.trade_relevel.confidence})",
        }

    def is_fully_server_confirmed(self) -> bool:
        """Always False today, and it must stay honest about why."""
        return False


DEFAULT_POLICY = RulePolicy()
