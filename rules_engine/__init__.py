"""Headless, deterministic Expedition rules engine (CP0 §19, v13 §36).

SEALED / 封板 (2026-12-15, v4-live-verified)
--------------------------------------------
The movement and resource rules use live server and client evidence (`3.84.114` + live S25 user
probes: occupied stop targets strictly 305/901, unoccupied-origin OTM detour
via adjacent owned tiles without self-loops, patrol >= 5 total occupied tiles
excluding 305 from reward pool + Konoha 3-badge +10% conquest points, strict
fixed-teleport single-buff-burn activation, 0-AP Swift / Camp / Training /
Scroll / Teleport rules, hex distance parity, and weekly EXP warrant leveling)
and are sealed via `rules_engine/SEAL_MANIFEST.json` and
`tests/test_rules_engine.py`.

Do NOT modify rule mechanics or reopen disproved rule hypotheses (including
cross-unoccupied `GRID_JUMP`, permanently removed on 2026-11-27, and
cross-portal `FLYING_RAIJIN`, permanently closed on 2026-12-15) without
explicit user unseal authorization.

No GUI dependency, no hidden globals, no search/optimisation.
"""
RULES_ENGINE_SEAL_VERSION = "2026-12-15-v4-live-verified"
RULES_ENGINE_SEAL_STATUS = "SEALED"
from .data import ExpeditionData, load_data
from .events import (DayEvent, DayPhase, EventKind, EventLog, DAILY_EVENT_ORDER,
                     SEASON_END_EVENT_ORDER)
from .movement import (ContinuousExpansionProvider, FixedTeleportProvider,
                       FlyingRaijinProvider, Legality,
                       MovementContext, MovementFamily, MovementModel, MovementOffer,
                       MovementTransitionProvider, OwnTerritoryMoveProvider,
                       clear_reachable_cache, default_movement_model,
                       legal_flying_destinations, reusable_when_occupied)
from .policy import (DEFAULT_POLICY, FixedTeleportFirstUse, FixedTeleportPolicy,
                     RulePolicy, SkipBattlePolicy, SwiftZeroPolicy)
from .state import Action, ActionKind, GameState, TeamState, StateOwnership
from .weekly import (CANONICAL_PLAN, GUARANTEED, OPTIMISTIC_100, POLICY_GUARANTEED,
                     POLICY_OPTIMISTIC_100, REWARD_DENOMINATIONS, WEEKLY_POLICIES,
                     WEEKLY_EXP_CAP, WeeklyCalendar, WeeklyRewardPlan, claim_item,
                     distinct_claimable)
from .engine import (RulesEngine, LegalAction, ApplyResult, RuleGap, RuleNotResolved,
                     SeasonOver)
from .season_adapter import (apply_buy_level, detect_route_weekly_plan,
                             detect_s25_route_start_grid, load_season_expedition_data,
                             make_season_engine, parse_txt_route_actions,
                             season_rule_policy, verify_universal_route)

__all__ = [
    "RULES_ENGINE_SEAL_VERSION",
    "RULES_ENGINE_SEAL_STATUS",
    "ExpeditionData",
    "load_data",
    "GameState",
    "TeamState",
    "Action",
    "ActionKind",
    "StateOwnership",
    "RulesEngine",
    "LegalAction",
    "ApplyResult",
    "RuleGap",
    "RuleNotResolved",
    "SeasonOver",
    # events
    "DayPhase",
    "DayEvent",
    "EventKind",
    "EventLog",
    "DAILY_EVENT_ORDER",
    "SEASON_END_EVENT_ORDER",
    # movement
    "MovementFamily",
    "Legality",
    "MovementOffer",
    "MovementContext",
    "MovementModel",
    "MovementTransitionProvider",
    "ContinuousExpansionProvider",
    "OwnTerritoryMoveProvider",
    "FlyingRaijinProvider",
    "FixedTeleportProvider",
    "clear_reachable_cache",
    "default_movement_model",
    "legal_flying_destinations",
    "reusable_when_occupied",
    # policy
    "RulePolicy",
    "SwiftZeroPolicy",
    "FixedTeleportPolicy",
    "FixedTeleportFirstUse",
    "SkipBattlePolicy",
    "DEFAULT_POLICY",
    # weekly
    "WeeklyRewardPlan",
    "WeeklyCalendar",
    "WEEKLY_EXP_CAP",
    "REWARD_DENOMINATIONS",
    "CANONICAL_PLAN",
    "GUARANTEED",
    "OPTIMISTIC_100",
    "WEEKLY_POLICIES",
    "POLICY_GUARANTEED",
    "POLICY_OPTIMISTIC_100",
    # season adapter
    "load_season_expedition_data",
    "make_season_engine",
    "season_rule_policy",
    "apply_buy_level",
    "detect_route_weekly_plan",
    "detect_s25_route_start_grid",
    "parse_txt_route_actions",
    "verify_universal_route",
    "claim_item",
    "distinct_claimable",
]
