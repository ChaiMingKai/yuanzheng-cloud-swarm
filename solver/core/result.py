"""Serialised solver results: the final best route, and nothing else (v17).

Why this module exists
----------------------
The Solver stays headless and fast.  What a person needs to *see* is not the
search — not the branches, the rejected routes, the transposition hits or the
bound exploration — but the one deterministic plan it ended up proving.  So a
run produces a single artifact holding **the final best replay**, and the
simulator reads that artifact instead of ever starting a search.

The one design rule everything here follows
--------------------------------------------
**The action trace is the source of truth; every displayed number is replayed
from it through the canonical engine.**

A tempting alternative is to store per-step state snapshots and let the UI show
them directly.  That is exactly how a UI and an engine drift apart: the snapshot
says one thing, the rules say another, and nothing notices.  Here the per-step
rows exist for *display convenience*, and `SolverResult.replay` recomputes every
one of them from the actions, comparing a digest at each step.  If they ever
disagree the artifact is rejected with `ReplayMismatch` rather than shown.

That also means no field in a step may be invented: each is either a value the
engine reported for that transition, or a difference between two replayed
states.  Where a quantity is genuinely unknown the field is `None`, never 0.

Status
------
Six values, and the distinctions between them are the point.  v18 split the old
single `PROVEN_OPTIMAL` in two directions at once, because that one name was
answering two different questions with the same word:

*which optimum was proved* —

``LOCAL_HORIZON_PROVEN_OPTIMAL``
    proven, **for this horizon only**.  The route maximises EXP through the end
    of the horizon and is NOT proven to be part of the full-season optimum.
    Reading Day 1 = 710 as "the season's opening move" is exactly the mistake
    this label exists to prevent.
``SEASON_PRIMARY_PROVEN_OPTIMAL``
    the season objective was used and final Rank EXP is proven maximal.  Gold
    boxes, accessories and weekly grind are NOT proven among the routes that tie.
``SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL``
    the whole tuple is proven: the tie set was explored, not merely met.

*and whether anything was proved at all* —

``BEST_FOUND``
    a valid, replay-verified incumbent, but the optimum is not proven — either
    the search stopped on a limit, or a gap remains.
``CONDITIONAL``
    the result depends on an unresolved policy or hypothesis that has **not**
    been shown irrelevant.
``INTERRUPTED_BEST_FOUND``
    the user stopped the run.  The route is real; nothing about optimality is
    claimed, whatever the displayed gap says.

Every proven status is three conjuncts: the search **completed**, the achieved
value equals the **admissible upper bound**, and no unresolved rule that could
change the result is still load-bearing.  All three, or it is none of them.

A gap that merely *displays* 0 after an interrupted search cannot produce a
proven status: `search_complete` is a separate, required conjunct, `interrupted`
is checked before the gap is even looked at, and `compute_status` refuses
without both.  Nor can a run declare its own unknowns harmless —
`SensitivityFinding` requires a stated reason per unknown, and an unknown with
no finding is treated as load-bearing.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from rules_engine.engine import RulesEngine
from rules_engine.movement import MovementFamily
from rules_engine.state import Action, ActionKind, GameState

from solver.core.objective import (
    LOCAL_HORIZON_BENCHMARK,
    SEASON_TERMINAL_LEXICOGRAPHIC,
    Objective,
    ObjectiveValue,
)

SCHEMA_VERSION = 3

#: Which terminal rule the artifact's recorded states were produced under.
#:
#: V36 fixed a defect at exactly one transition: the 05:00 out of season day 90
#: used to pay the four daily grants, so a Day90 artifact recorded a final state
#: holding 1,600 Food, six Actions per team and a patrol flag for a day 91 the
#: season does not have. The route, the Rank EXP and every other step are
#: unaffected -- only the last state is.
#:
#: The V33/V34/V35 official routes are preserved byte for byte, so a reader has
#: to be told which rule produced their digests. An artifact without the field
#: is pre-V36 by definition; anything this build writes says so explicitly.
TERMINAL_PRE_V36 = "PRE_V36_DAY91_GRANT"
TERMINAL_SEASON_CLOSE = "V36_SEASON_CLOSE"

#: v18 replaces the single `PROVEN_OPTIMAL` with labels that say WHICH optimum.
#: The old name was true and misleading at the same time: Day 1 = 710 really is
#: proven, but proven *for a one-day horizon*, and reading it as "the Day-1 move
#: of the season plan" is exactly the error the season objective exists to stop.
LOCAL_HORIZON_PROVEN_OPTIMAL = "LOCAL_HORIZON_PROVEN_OPTIMAL"
SEASON_PRIMARY_PROVEN_OPTIMAL = "SEASON_PRIMARY_PROVEN_OPTIMAL"
SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL = "SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL"
BEST_FOUND = "BEST_FOUND"
CONDITIONAL = "CONDITIONAL"
INTERRUPTED_BEST_FOUND = "INTERRUPTED_BEST_FOUND"

STATUSES = (LOCAL_HORIZON_PROVEN_OPTIMAL, SEASON_PRIMARY_PROVEN_OPTIMAL,
            SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL, BEST_FOUND, CONDITIONAL,
            INTERRUPTED_BEST_FOUND)

#: What a stored artifact IS. A search result and a feasibility seed are both
#: legal replay-verified routes, and only one of them is an attempt at an
#: optimum -- so they are told apart by a field, not by a naming convention.
SEARCH_RESULT = "SEARCH_RESULT"
FEASIBLE_SEED = "FEASIBLE_SEED"
ARTIFACT_KINDS = (SEARCH_RESULT, FEASIBLE_SEED)

ARTIFACT_KIND_MEANING = {
    SEARCH_RESULT: "a route a search found and offered as its incumbent.",
    FEASIBLE_SEED: "a known feasible LOWER BOUND, built by replaying a shorter-horizon "
                   "route and extending it legally. Not optimal, not a proof, not a "
                   "search result, and not a frozen prefix.",
}

#: statuses that assert an optimum of some kind. Nothing outside this set may be
#: presented as proven, and membership here is never enough on its own -- see
#: `compute_status` for the conjuncts each one still has to satisfy.
PROVEN_STATUSES = (LOCAL_HORIZON_PROVEN_OPTIMAL, SEASON_PRIMARY_PROVEN_OPTIMAL,
                   SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL)

#: What each status is allowed to mean, in one line, for a report or a tooltip.
STATUS_MEANING = {
    LOCAL_HORIZON_PROVEN_OPTIMAL:
        "Local horizon optimum. This route maximises EXP only through this horizon. "
        "It is NOT proven to be part of the full-season optimum.",
    SEASON_PRIMARY_PROVEN_OPTIMAL:
        "Final Rank EXP is proven maximal for this horizon under the season objective. "
        "Gold boxes, accessories and weekly grind are NOT yet proven optimal among the "
        "routes that tie on Rank EXP.",
    SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL:
        "The whole objective tuple is proven optimal for this horizon: the tie set was "
        "explored, not merely met.",
    BEST_FOUND:
        "A valid, replay-verified route. The optimum is not proven -- the search stopped "
        "on a limit, or a gap remains.",
    CONDITIONAL:
        "The result depends on an unresolved rule that has not been shown irrelevant.",
    INTERRUPTED_BEST_FOUND:
        "The user stopped the run. The route is real and replay-verified; nothing about "
        "optimality is claimed, whatever the displayed gap says.",
}

SWIFT = "迅疾"
SUPPLY = "兵粮"
WAR_MERIT = "战勋"


class ResultError(ValueError):
    """The artifact is malformed, or from a schema this build cannot read."""


class ReplayMismatch(ResultError):
    """Replaying the stored actions did not reproduce the stored result.

    Raised rather than repaired.  A mismatch means the artifact and the rules
    engine disagree about what the plan does, and showing either one would be
    showing something untrue.
    """


# --------------------------------------------------------------------- steps
@dataclass(frozen=True)
class ReplayStep:
    """One applied action, with every quantity a viewer needs.

    Nothing here is stored that cannot be re-derived: the `*_before` / `*_after`
    pairs come from the two replayed states around the action, and the cost
    fields come from the engine's own `CostBreakdown` for that transition.
    """
    index: int
    day: int
    day_phase: str
    #: "ACTION" for a player decision, "DAY_BOUNDARY" for the 05:00 rollover
    event: str
    action_kind: str
    movement_family: str | None
    team_id: int | None
    selected_team_id: int
    source_tile: int | None
    target_tile: int | None
    movement_path: tuple[int, ...]
    movement_steps: int
    #: Food charged by the repositioning itself
    move_food: int | None
    #: Food charged by the target's Challenge / Occupy
    challenge_food: int | None
    food_delta: int
    food_before: int
    food_after: int
    #: acting team's Action count; None when no team acts (weekly claim, end day)
    action_before: int | None
    action_after: int | None
    action_spent: int
    action_waived_by_swift: bool
    swift_before: int | None
    swift_after: int | None
    supply_before: int | None
    supply_after: int | None
    war_merit_before: int | None
    war_merit_after: int | None
    strategic_buff_counts_used: int
    weekly_claim_amount: int | None
    weekly_pool_before: tuple[int, ...]
    weekly_pool_after: tuple[int, ...]
    #: v18: weekly EXP claimed since the start of the run, across every cycle.
    #: The per-cycle figure is recoverable from the pool; this is not, because
    #: the Monday refresh throws the pool away.
    weekly_claimed_total_after: int
    #: v18: 征服积分, so a merchant transaction shows what it actually cost
    conquest_points_before: int
    conquest_points_after: int
    #: v18: the 远征商人 / 金箱子 node this step traded with, or None
    merchant_tile: int | None
    #: v18: 饰品地块 newly taken by this step, or ()
    accessory_tiles_taken: tuple[int, ...]
    #: v18: running totals of the two secondary objectives after this step
    gold_box_count_after: int
    accessory_count_after: int
    exp_before: int
    exp_delta: int
    exp_after: int
    #: base EXP before 战勋, and the 战勋 part, when the engine reported them
    exp_base: int | None
    exp_war_merit_bonus: int | None
    level_before: int
    level_after: int
    occupied_before: int
    occupied_added: tuple[int, ...]
    occupied_after: int
    teleport_scrolls_before: int
    teleport_scrolls_after: int
    flying_used: bool
    fixed_teleport_used: bool
    teleport_group_activated: int | None
    #: (team_id, spawn tile) when this step crossed a Lv20 / Lv60 threshold
    team_unlocked: tuple[int, int] | None
    position_after: int | None
    team_positions_after: tuple[tuple[int, int], ...]
    events: tuple[str, ...]
    movement_confidence: str
    #: sha256 of the canonical state AFTER this step
    state_digest: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("movement_path", "occupied_added", "weekly_pool_before",
                  "weekly_pool_after", "events", "accessory_tiles_taken"):
            d[k] = list(d[k])
        if d["team_unlocked"] is not None:
            d["team_unlocked"] = list(d["team_unlocked"])
        d["team_positions_after"] = [list(x) for x in d["team_positions_after"]]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ReplayStep":
        d = dict(d)
        for k in ("movement_path", "occupied_added", "weekly_pool_before",
                  "weekly_pool_after", "events", "accessory_tiles_taken"):
            d[k] = tuple(d.get(k) or ())
        if d.get("team_unlocked") is not None:
            d["team_unlocked"] = tuple(d["team_unlocked"])
        d["team_positions_after"] = tuple(tuple(x) for x in (d.get("team_positions_after") or ()))
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ResultError(f"replay step carries unknown fields: {sorted(unknown)}")
        missing = known - set(d)
        if missing:
            raise ResultError(f"replay step is missing fields: {sorted(missing)}")
        return cls(**d)


# -------------------------------------------------------------- sensitivity
@dataclass(frozen=True)
class SensitivityFinding:
    """Why one unresolved rule is, or is not, load-bearing for this run.

    A run may not simply assert that its unknowns do not matter. Each finding
    carries `method` — how it was established — and `load_bearing`. An unknown
    with **no** finding counts as load-bearing, so silence never upgrades a
    status.
    """
    unknown_id: str
    load_bearing: bool
    #: "MEASURED" (both ends of the envelope solved and agreed), "STRUCTURAL"
    #: (the mechanic is provably out of reach at this horizon), or "OPEN"
    method: str
    detail: str
    #: named configurations compared, when `method` is MEASURED
    configurations: tuple[str, ...] = ()
    #: what each configuration scored, when `method` is MEASURED
    values: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["configurations"] = list(self.configurations)
        d["values"] = list(self.values)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SensitivityFinding":
        d = dict(d)
        d["configurations"] = tuple(d.get("configurations") or ())
        d["values"] = tuple(d.get("values") or ())
        return cls(**d)


def compute_status(*, search_complete: bool, best_rank_exp: int, upper_bound: int,
                   findings: Sequence[SensitivityFinding],
                   declared_unknowns: Iterable[str],
                   objective_kind: str = LOCAL_HORIZON_BENCHMARK,
                   tie_exploration: bool = False,
                   interrupted: bool = False) -> tuple[str, str]:
    """(status, reason).  The single place a status is decided.

    Order matters. An unresolved dependency that has not been shown irrelevant
    makes a result CONDITIONAL **whatever** its gap, because the number rests on
    a choice the evidence has not made. Only once every declared unknown has a
    finding saying otherwise can exactness be claimed -- and then it still needs
    `search_complete` and `best == upper_bound`, both of them.

    v18 adds two more conjuncts and one more failure mode:

    * a run the user stopped is `INTERRUPTED_BEST_FOUND`, never proven, however
      small the displayed gap happens to be at the moment it was stopped;
    * a proven result must say WHICH optimum it proved. A benchmark run proves a
      **local horizon** optimum and nothing about the season. A season run with
      `tie_exploration` proves the whole lexicographic tuple; a season run
      without it proves only the primary, because it stopped looking the moment
      it matched the bound and so never saw the routes that tie on Rank EXP.
    """
    covered = {f.unknown_id: f for f in findings}
    unexplained = sorted(u for u in declared_unknowns if u not in covered)
    load_bearing = sorted(f.unknown_id for f in findings if f.load_bearing)
    if unexplained or load_bearing:
        bits = []
        if load_bearing:
            bits.append(f"load-bearing: {', '.join(load_bearing)}")
        if unexplained:
            bits.append(f"no sensitivity finding on file: {', '.join(unexplained)}")
        if interrupted:
            bits.append("and the user stopped the run, so the value is a lower bound")
        elif not search_complete:
            bits.append("and the search stopped on a limit, so the value is a lower bound")
        elif best_rank_exp != upper_bound:
            bits.append(f"and a gap of {upper_bound - best_rank_exp} remains")
        return CONDITIONAL, "; ".join(bits)
    if interrupted:
        return INTERRUPTED_BEST_FOUND, (
            "the user stopped this run. The route is replay-verified and is the best "
            "found so far; it is not proven optimal, whatever the displayed gap is")
    if not search_complete:
        return BEST_FOUND, ("the search stopped on a limit, so the value is a lower bound "
                            "however small the displayed gap is")
    if best_rank_exp != upper_bound:
        return BEST_FOUND, (f"search complete but a gap of {upper_bound - best_rank_exp} "
                            "remains against the admissible bound")
    if objective_kind == LOCAL_HORIZON_BENCHMARK:
        return LOCAL_HORIZON_PROVEN_OPTIMAL, (
            "search complete, achieved value meets the admissible upper bound, and every "
            "declared unknown has been shown not to be load-bearing at this horizon. "
            "This is a LOCAL horizon optimum: the route maximises EXP only through this "
            "horizon and is NOT proven to be part of the full-season optimum")
    if tie_exploration:
        return SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL, (
            "search complete under the season objective with tie exploration on, achieved "
            "value meets the admissible upper bound, and every declared unknown has been "
            "shown not to be load-bearing: the whole objective tuple is proven optimal "
            "for this horizon")
    return SEASON_PRIMARY_PROVEN_OPTIMAL, (
        "search complete under the season objective and final Rank EXP meets the "
        "admissible upper bound, but ties on Rank EXP were pruned rather than explored, "
        "so the gold-box, accessory and weekly-grind components are NOT proven optimal "
        "among the routes that tie")


# -------------------------------------------------------------------- result
@dataclass
class SolverResult:
    run_id: str
    horizon_days: int
    season_day_range: tuple[int, int]
    starting_food: int
    start_tile: int
    best_rank_exp: int
    upper_bound: int
    search_complete: bool
    status: str
    status_reason: str
    actions: tuple[dict[str, Any], ...]
    steps: tuple[ReplayStep, ...]
    policies: dict[str, str] = field(default_factory=dict)
    features: dict[str, bool] = field(default_factory=dict)
    unresolved_dependencies: dict[str, str] = field(default_factory=dict)
    sensitivity: tuple[SensitivityFinding, ...] = ()
    stats: dict[str, Any] = field(default_factory=dict)
    peak_memory_bytes: int = 0
    final_state_digest: str = ""
    verdict: str = ""
    notes: tuple[str, ...] = ()
    generated_at: str = ""
    schema_version: int = SCHEMA_VERSION
    # ------------------------------------------------------------ v18
    #: LOCAL_HORIZON_BENCHMARK or SEASON_TERMINAL_LEXICOGRAPHIC. Which one this
    #: was decides what the status is allowed to claim.
    objective_kind: str = LOCAL_HORIZON_BENCHMARK
    #: the full objective description, including which metrics were used
    objective: dict[str, Any] = field(default_factory=dict)
    #: the incumbent's objective tuple and the root bound's, as lists
    best_vector: tuple[int, ...] = ()
    bound_vector: tuple[int, ...] = ()
    #: the four components, reported even by a benchmark run that ignored three
    gold_box_metric: int = 0
    accessory_metric: int = 0
    weekly_claimed_total: int = 0
    #: which nodes, so the simulator can mark them and a reader can check them
    gold_boxes_collected: tuple[int, ...] = ()
    accessory_tiles_collected: tuple[int, ...] = ()
    #: True when ties on the primary were EXPLORED rather than pruned. Without
    #: it only the primary can ever be proven.
    tie_exploration: bool = False
    #: True when the user stopped the run
    interrupted: bool = False
    #: per-day weekly claim guidance; see `solver.weekly_claim`
    weekly_analysis: tuple[dict[str, Any], ...] = ()
    #: what the artifact was produced against, so a resume or a replay can
    #: refuse an incompatible build instead of silently disagreeing
    fingerprints: dict[str, str] = field(default_factory=dict)
    #: how the run ended: "" (ran out of space), MAX_NODES, MAX_SECONDS,
    #: MAX_MEMORY or STOP_REQUESTED
    stop_reason: str = ""
    #: SEARCH_RESULT (a route a search found) or FEASIBLE_SEED (a route built by
    #: extending a shorter-horizon artifact, installed as a starting lower
    #: bound). A seed is a legal, replay-verified route and nothing more: it is
    #: not optimal, not a proof, and not a search result, and the distinction is
    #: a field rather than a note so a viewer cannot miss it.
    artifact_kind: str = SEARCH_RESULT
    #: for a FEASIBLE_SEED: where it came from and how it was extended
    seed_info: dict[str, Any] = field(default_factory=dict)
    # ------------------------------------------------------------ v36
    #: TERMINAL_SEASON_CLOSE or TERMINAL_PRE_V36 -- see the constants. Which
    #: 05:00 rule produced `steps[-1].state_digest` and `final_state_digest`.
    terminal_semantics: str = TERMINAL_SEASON_CLOSE

    # ------------------------------------------------------------- derived
    @property
    def gap(self) -> int:
        return self.upper_bound - self.best_rank_exp

    @property
    def relative_gap(self) -> float | None:
        return round(self.gap / self.upper_bound, 6) if self.upper_bound else None

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def primary_gap_zero(self) -> bool:
        """Rank EXP proven maximal. Says nothing about the secondaries."""
        return (self.search_complete and not self.interrupted
                and self.best_rank_exp == self.upper_bound)

    @property
    def lexicographic_gap_zero(self) -> bool:
        """The WHOLE tuple proven optimal among the routes that tie on EXP.

        A benchmark run can never satisfy this even at gap zero, and that is the
        honest reading rather than a technicality: it pruned every state that
        merely matched the incumbent's EXP, so it never looked at the other
        routes scoring the same. The Day-1 710 route happens to take one
        accessory tile; whether some other 710 route takes two is a question
        that search did not ask.
        """
        return self.primary_gap_zero and self.tie_exploration

    @property
    def is_seed(self) -> bool:
        return self.artifact_kind == FEASIBLE_SEED

    @property
    def weekly_exp(self) -> int:
        """Rank EXP that came from weekly claims."""
        return self.weekly_claimed_total

    @property
    def non_weekly_exp(self) -> int:
        """Rank EXP that came from the MAP -- tiles, bosses, training, merchants.

        The number the Day-7 diagnosis turned on: a route showing 1 465 total
        with 1 000 weekly is a 465-EXP map route, and that was invisible while
        only the total was displayed.
        """
        return self.best_rank_exp - self.weekly_claimed_total

    @property
    def is_season_objective(self) -> bool:
        return self.objective_kind == SEASON_TERMINAL_LEXICOGRAPHIC

    @property
    def status_meaning(self) -> str:
        return STATUS_MEANING.get(self.status, "")

    @property
    def objective_value(self) -> ObjectiveValue:
        return ObjectiveValue(rank_exp=self.best_rank_exp, gold_box=self.gold_box_metric,
                              accessory=self.accessory_metric,
                              weekly_grind_neg=-self.weekly_claimed_total)

    @property
    def load_bearing_unknowns(self) -> tuple[str, ...]:
        return tuple(f.unknown_id for f in self.sensitivity if f.load_bearing)

    @property
    def declared_unknowns(self) -> tuple[str, ...]:
        """The canonical unresolved-rule ids this run's ledger names.

        The ledger also carries model descriptions (HORIZON, MOVEMENT_MODEL,
        the feature flags): those are configuration, not open questions, and a
        status must not demand a sensitivity finding for them. The `UNK-` prefix
        is the registry's own naming rule, so it is the filter.
        """
        return tuple(sorted(k for k in self.unresolved_dependencies if k.startswith("UNK-")))

    def expected_status(self) -> tuple[str, str]:
        return compute_status(search_complete=self.search_complete,
                              best_rank_exp=self.best_rank_exp,
                              upper_bound=self.upper_bound,
                              findings=self.sensitivity,
                              declared_unknowns=self.declared_unknowns,
                              objective_kind=self.objective_kind,
                              tie_exploration=self.tie_exploration,
                              interrupted=self.interrupted)

    # ----------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "terminal_semantics": self.terminal_semantics,
            "run_id": self.run_id,
            "generated_at": self.generated_at,
            "horizon_days": self.horizon_days,
            "season_day_range": list(self.season_day_range),
            "starting_food": self.starting_food,
            "start_tile": self.start_tile,
            "best_rank_exp": self.best_rank_exp,
            "upper_bound": self.upper_bound,
            "gap": self.gap,
            "relative_gap": self.relative_gap,
            "search_complete": self.search_complete,
            "status": self.status,
            "status_reason": self.status_reason,
            "verdict": self.verdict,
            "policies": dict(self.policies),
            "features": dict(self.features),
            "unresolved_dependencies": dict(self.unresolved_dependencies),
            "sensitivity": [f.to_dict() for f in self.sensitivity],
            "stats": dict(self.stats),
            "peak_memory_bytes": self.peak_memory_bytes,
            "step_count": self.step_count,
            "declared_unknowns": list(self.declared_unknowns),
            "load_bearing_unknowns": list(self.load_bearing_unknowns),
            "final_state_digest": self.final_state_digest,
            "notes": list(self.notes),
            "objective_kind": self.objective_kind,
            "objective": dict(self.objective),
            "best_vector": list(self.best_vector),
            "bound_vector": list(self.bound_vector),
            "gold_box_metric": self.gold_box_metric,
            "accessory_metric": self.accessory_metric,
            "weekly_claimed_total": self.weekly_claimed_total,
            "gold_boxes_collected": list(self.gold_boxes_collected),
            "accessory_tiles_collected": list(self.accessory_tiles_collected),
            "tie_exploration": self.tie_exploration,
            "interrupted": self.interrupted,
            "primary_gap_zero": self.primary_gap_zero,
            "lexicographic_gap_zero": self.lexicographic_gap_zero,
            "status_meaning": self.status_meaning,
            "weekly_analysis": [dict(x) for x in self.weekly_analysis],
            "fingerprints": dict(self.fingerprints),
            "stop_reason": self.stop_reason,
            "artifact_kind": self.artifact_kind,
            "artifact_kind_meaning": ARTIFACT_KIND_MEANING.get(self.artifact_kind, ""),
            "seed_info": dict(self.seed_info),
            "actions": [dict(a) for a in self.actions],
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SolverResult":
        if not isinstance(d, dict):
            raise ResultError("a solver result must be a JSON object")
        version = d.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ResultError(
                f"unsupported schema_version {version!r}; this build reads {SCHEMA_VERSION}")
        for required in ("run_id", "best_rank_exp", "upper_bound", "search_complete",
                         "status", "actions", "steps", "final_state_digest"):
            if required not in d:
                raise ResultError(f"solver result is missing {required!r}")
        if d["status"] not in STATUSES:
            raise ResultError(f"unknown status {d['status']!r}; expected one of {STATUSES}")
        out = cls(
            run_id=d["run_id"],
            horizon_days=d.get("horizon_days", 0),
            season_day_range=tuple(d.get("season_day_range") or (1, d.get("horizon_days", 0))),
            starting_food=d.get("starting_food", 0),
            start_tile=d.get("start_tile", 0),
            best_rank_exp=d["best_rank_exp"],
            upper_bound=d["upper_bound"],
            search_complete=bool(d["search_complete"]),
            status=d["status"],
            status_reason=d.get("status_reason", ""),
            actions=tuple(dict(a) for a in d["actions"]),
            steps=tuple(ReplayStep.from_dict(s) for s in d["steps"]),
            policies=dict(d.get("policies") or {}),
            features=dict(d.get("features") or {}),
            unresolved_dependencies=dict(d.get("unresolved_dependencies") or {}),
            sensitivity=tuple(SensitivityFinding.from_dict(x)
                              for x in (d.get("sensitivity") or [])),
            stats=dict(d.get("stats") or {}),
            peak_memory_bytes=d.get("peak_memory_bytes", 0),
            final_state_digest=d["final_state_digest"],
            verdict=d.get("verdict", ""),
            notes=tuple(d.get("notes") or ()),
            generated_at=d.get("generated_at", ""),
            schema_version=version,
            objective_kind=d.get("objective_kind", LOCAL_HORIZON_BENCHMARK),
            objective=dict(d.get("objective") or {}),
            best_vector=tuple(d.get("best_vector") or ()),
            bound_vector=tuple(d.get("bound_vector") or ()),
            gold_box_metric=d.get("gold_box_metric", 0),
            accessory_metric=d.get("accessory_metric", 0),
            weekly_claimed_total=d.get("weekly_claimed_total", 0),
            gold_boxes_collected=tuple(d.get("gold_boxes_collected") or ()),
            accessory_tiles_collected=tuple(d.get("accessory_tiles_collected") or ()),
            tie_exploration=bool(d.get("tie_exploration", False)),
            interrupted=bool(d.get("interrupted", False)),
            weekly_analysis=tuple(dict(x) for x in (d.get("weekly_analysis") or ())),
            fingerprints=dict(d.get("fingerprints") or {}),
            stop_reason=d.get("stop_reason", ""),
            artifact_kind=d.get("artifact_kind", SEARCH_RESULT),
            seed_info=dict(d.get("seed_info") or {}),
            # absent means the file predates V36, which is the whole point of
            # the default: an old artifact must not silently claim the new rule
            terminal_semantics=d.get("terminal_semantics", TERMINAL_PRE_V36),
        )
        if out.objective_kind not in (LOCAL_HORIZON_BENCHMARK, SEASON_TERMINAL_LEXICOGRAPHIC):
            raise ResultError(f"unknown objective_kind {out.objective_kind!r}")
        if out.artifact_kind not in ARTIFACT_KINDS:
            raise ResultError(f"unknown artifact_kind {out.artifact_kind!r}; expected one "
                              f"of {ARTIFACT_KINDS}")
        # a stored status must be the status the stated facts imply. Otherwise a
        # hand-edited or stale artifact could show PROVEN_OPTIMAL on a run that
        # never earned it.
        expected, _reason = out.expected_status()
        if out.status != expected:
            raise ResultError(
                f"stored status {out.status!r} contradicts the recorded facts, which imply "
                f"{expected!r} (complete={out.search_complete}, best={out.best_rank_exp}, "
                f"bound={out.upper_bound}, load-bearing={list(out.load_bearing_unknowns)})")
        if len(out.actions) != len(out.steps):
            raise ResultError(
                f"{len(out.actions)} actions against {len(out.steps)} replay steps")
        return out

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=1, **kw)

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> "SolverResult":
        path = Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ResultError(f"{path.name} is not valid JSON: {exc}") from exc
        return cls.from_dict(raw)

    # ---------------------------------------------------------------- replay
    def decoded_actions(self) -> tuple[Action, ...]:
        return tuple(decode_action(a) for a in self.actions)

    def replay(self, engine: RulesEngine, *, start: GameState | None = None,
               verify: bool = True) -> list[GameState]:
        """Re-apply the stored actions and return every state, index 0 = start.

        This is what the simulator displays. It never trusts the stored per-step
        rows: it recomputes them and, with `verify`, compares the digest of each
        replayed state against the one recorded. The result is that a divergence
        between the artifact and the rules engine is a loud failure rather than
        a quietly wrong picture.
        """
        state = start.clone() if start is not None else engine.initial_state(
            self.start_tile or None, starting_food=self.starting_food or None)
        states = [state]
        for i, action in enumerate(self.decoded_actions()):
            previous = state
            try:
                if action.kind is ActionKind.END_DAY:
                    state = engine.end_day(state).state
                else:
                    state = engine.apply(state, action, amount=action.amount).state
            except Exception as exc:
                # The engine refusing a stored action IS a replay mismatch: the
                # artifact describes a plan these rules do not permit. It is
                # re-raised as one so a caller has a single failure type to
                # catch -- the GUI shows the message instead of crashing.
                raise ReplayMismatch(
                    f"step {i + 1} ({action}) could not be replayed under "
                    f"{engine.movement_model.label}: {exc}") from exc
            states.append(state)
            if verify:
                digest = state_digest(state)
                stored = self.steps[i].state_digest
                if digest != stored and not self._is_stale_season_close(
                        engine, i, previous, digest, stored):
                    raise ReplayMismatch(
                        f"step {i + 1} ({action}) replayed to digest {digest[:12]} but the "
                        f"artifact recorded {stored[:12]}")
        if verify:
            if state.exp != self.best_rank_exp:
                raise ReplayMismatch(
                    f"replay finished at {state.exp} Rank EXP, artifact says "
                    f"{self.best_rank_exp}")
            if (state_digest(state) != self.final_state_digest
                    and not self._is_stale_season_close(
                        engine, len(states) - 2, states[-2],
                        state_digest(state), self.final_state_digest)):
                raise ReplayMismatch("final state digest does not match the artifact")
        return states

    def _is_stale_season_close(self, engine: RulesEngine, index: int,
                               previous: GameState | None, replayed: str,
                               stored: str) -> bool:
        """Is this mismatch exactly the Day91 grant a pre-V36 artifact recorded?

        Not a waiver. Skipping the last step's comparison would let any
        divergence through; this instead REPRODUCES the state the old rule would
        have produced and requires the stored digest to equal it exactly. So the
        artifact is still verified digest-for-digest -- against the rule that
        wrote it -- and any other difference is still a loud failure.

        It applies to one step only: the final action of a route that closes the
        season, in a file that declares (or, by being older, implies) pre-V36
        terminal semantics.
        """
        if self.terminal_semantics != TERMINAL_PRE_V36:
            return False
        if previous is None or index != len(self.steps) - 1:
            return False
        if int(previous.day) != engine.season_days:
            return False
        legacy = engine.rollover_as_pre_v36(previous).state
        return state_digest(legacy) == stored


# ------------------------------------------------------------------ helpers
def state_digest(state: GameState) -> str:
    """Stable identity of a replayed state.

    Deliberately built from `GameState.to_dict` minus the human-readable log,
    which carries wording rather than state and would make the digest brittle
    against a message being reworded.
    """
    d = state.to_dict()
    d.pop("log", None)
    blob = json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def encode_action(a: Action) -> dict[str, Any]:
    return {"kind": a.kind.value, "team_id": a.team_id,
            "target_tile_id": a.target_tile_id,
            "family": a.family.value if a.family else None,
            "amount": a.amount}


def decode_action(d: dict[str, Any]) -> Action:
    try:
        kind = ActionKind(d["kind"])
    except (KeyError, ValueError) as exc:
        raise ResultError(f"unknown action kind in artifact: {d.get('kind')!r}") from exc
    fam = d.get("family")
    try:
        family = MovementFamily(fam) if fam else None
    except ValueError as exc:
        raise ResultError(f"unknown movement family in artifact: {fam!r}") from exc
    return Action(kind=kind, team_id=d.get("team_id", 0),
                  target_tile_id=d.get("target_tile_id"), family=family,
                  amount=d.get("amount"))


def _buff(state: GameState, team_id: int | None, kind: str) -> int | None:
    if team_id is None:
        return None
    for t in state.teams:
        if t.team_id == team_id:
            return t.buff_remaining(kind)
    return None


def _actions_of(state: GameState, team_id: int | None) -> int | None:
    if team_id is None:
        return None
    for t in state.teams:
        if t.team_id == team_id:
            return t.action_times
    return None


def _position_of(state: GameState, team_id: int | None) -> int | None:
    if team_id is None:
        return None
    for t in state.teams:
        if t.team_id == team_id:
            return t.tile_id
    return None


def build_step(index: int, engine: RulesEngine, before: GameState, after: GameState,
               action: Action, res, *,
               accessory_tiles: frozenset[int] | None = None) -> ReplayStep:
    """One replay row, derived entirely from the two states and the engine result.

    `accessory_tiles` defaults to the canonical twelve. It is a parameter only so
    a test can build a step against a toy tile set; nothing here re-derives the
    classification from a reward pool, because paying a 饰品补给券 does not make
    a tile an accessory tile and 1418 tiles pay one.
    """
    if accessory_tiles is None:
        accessory_tiles = frozenset(engine.data.accessory_tile_ids)
    b = res.breakdown
    team_id = action.team_id if action.kind not in (ActionKind.END_DAY,
                                                    ActionKind.CLAIM_WEEKLY) else None
    before_teams = {t.team_id for t in before.teams}
    spawned = [t for t in after.teams if t.team_id not in before_teams]
    activated = sorted(set(after.activated_teleport_groups)
                       - set(before.activated_teleport_groups))
    fam = None
    if b is not None and b.movement_family is not None:
        fam = b.movement_family.value
    is_move = action.kind in (ActionKind.MOVE, ActionKind.TELEPORT,
                              ActionKind.SCROLL_TELEPORT)
    return ReplayStep(
        index=index,
        day=before.day,
        day_phase=before.day_phase.value,
        event="DAY_BOUNDARY" if action.kind is ActionKind.END_DAY else "ACTION",
        action_kind=action.kind.value,
        movement_family=fam,
        team_id=team_id,
        selected_team_id=before.current_team_id,
        source_tile=_position_of(before, team_id),
        target_tile=action.target_tile_id,
        movement_path=tuple(b.move_path) if b is not None else (),
        movement_steps=b.move_steps if b is not None else 0,
        move_food=(b.final_move if (b is not None and is_move) else None),
        challenge_food=(b.final_challenge if (b is not None and not is_move
                                              and b.final_challenge) else None),
        food_delta=after.food - before.food,
        food_before=before.food,
        food_after=after.food,
        action_before=_actions_of(before, team_id),
        action_after=_actions_of(after, team_id),
        action_spent=res.actions_spent,
        action_waived_by_swift=bool(b.action_waived_by_swift) if b is not None else False,
        swift_before=_buff(before, team_id, SWIFT),
        swift_after=_buff(after, team_id, SWIFT),
        supply_before=_buff(before, team_id, SUPPLY),
        supply_after=_buff(after, team_id, SUPPLY),
        war_merit_before=_buff(before, team_id, WAR_MERIT),
        war_merit_after=_buff(after, team_id, WAR_MERIT),
        strategic_buff_counts_used=(b.strategic_buff_counts_used if b is not None else 0),
        weekly_claim_amount=(action.amount if action.kind is ActionKind.CLAIM_WEEKLY else None),
        weekly_pool_before=tuple(before.weekly_pool),
        weekly_pool_after=tuple(after.weekly_pool),
        weekly_claimed_total_after=after.weekly_claimed_total,
        conquest_points_before=before.conquest_points,
        conquest_points_after=after.conquest_points,
        merchant_tile=(action.target_tile_id if action.kind is ActionKind.TRADE
                       else (sorted(set(after.traded_merchants)
                                    - set(before.traded_merchants)) or [None])[0]),
        accessory_tiles_taken=tuple(sorted(
            (set(after.occupied_tiles) - set(before.occupied_tiles)) & accessory_tiles)),
        gold_box_count_after=len(after.traded_merchants),
        accessory_count_after=len(set(after.occupied_tiles) & accessory_tiles),
        exp_before=before.exp,
        exp_delta=after.exp - before.exp,
        exp_after=after.exp,
        exp_base=(b.base_exp if (b is not None and b.base_exp) else None),
        exp_war_merit_bonus=(b.war_merit_bonus_exp if (b is not None
                                                       and b.war_merit_bonus_exp) else None),
        level_before=before.level,
        level_after=after.level,
        occupied_before=len(before.occupied_tiles),
        occupied_added=tuple(sorted(set(after.occupied_tiles) - set(before.occupied_tiles))),
        occupied_after=len(after.occupied_tiles),
        teleport_scrolls_before=before.teleport_scrolls,
        teleport_scrolls_after=after.teleport_scrolls,
        flying_used=action.kind is ActionKind.SCROLL_TELEPORT,
        fixed_teleport_used=action.kind is ActionKind.TELEPORT,
        teleport_group_activated=(activated[0] if activated else None),
        team_unlocked=((spawned[0].team_id, spawned[0].tile_id) if spawned else None),
        position_after=_position_of(after, team_id),
        team_positions_after=tuple((t.team_id, t.tile_id) for t in after.teams),
        events=tuple(res.events),
        movement_confidence=(b.movement_confidence if b is not None else ""),
        state_digest=state_digest(after),
    )


def rules_fingerprint(engine: RulesEngine) -> dict[str, str]:
    """What this artifact was produced against.

    Not decoration: a resumed search or a replayed route that meets a different
    rule model would produce different numbers with no visible symptom, so the
    launcher refuses to resume across a fingerprint change. The canonical hash
    covers the data layer; the rules hash covers the switchable policies that
    the data does not fix.
    """
    from rules_engine.data import CANONICAL_DIR
    files = sorted(CANONICAL_DIR.glob("*.json"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(hashlib.sha256(f.read_bytes()).digest())
    policy = json.dumps({
        "movement_model": engine.movement_model.label,
        "swift_zero": engine.policy.swift_zero.value,
        "weekly": engine.weekly_plan.policy,
        "weekly_items": list(engine.weekly_plan.items),
        # v21: a run played before the acquisition-order correction reaches
        # different buff counters, and therefore different Action spend, from an
        # identical action trace.  It belongs in the fingerprint or a stale
        # artifact would replay silently under the new reading.
        "buff_acquisition": engine.policy.buff_acquisition.value,
        # v38: same argument for the merchant re-level. A pre-v38 route replayed
        # under the corrected rule diverges from its own recorded digests at the
        # first merchant that crosses a level boundary, so the reading has to
        # travel with the artifact.
        "trade_relevel": engine.policy.trade_relevel.value,
    }, sort_keys=True, ensure_ascii=False)
    return {
        "canonical_sha256": h.hexdigest(),
        "canonical_files": str(len(files)),
        "rules_sha256": hashlib.sha256(policy.encode("utf-8")).hexdigest(),
        "schema_version": str(SCHEMA_VERSION),
    }


def build_result(*, run_id: str, engine: RulesEngine, problem, search_result,
                 policies: dict[str, str] | None = None,
                 features: dict[str, bool] | None = None,
                 sensitivity: Sequence[SensitivityFinding] = (),
                 peak_memory_bytes: int = 0,
                 notes: Sequence[str] = (),
                 weekly_analysis: Sequence[dict[str, Any]] = (),
                 artifact_kind: str = SEARCH_RESULT,
                 seed_info: dict[str, Any] | None = None) -> SolverResult:
    """Turn a finished search into an artifact, replaying it exactly once.

    The replay here is not a formality: it is the same walk the simulator will
    do, and it is what produces every displayed number. If it does not end on
    the value the search reported, the artifact is not written.
    """
    state = problem.initial()
    start_state = state.clone()
    steps: list[ReplayStep] = []
    encoded: list[dict[str, Any]] = []
    for i, action in enumerate(search_result.best_plan, 1):
        before = state
        if action.kind is ActionKind.END_DAY:
            res = engine.end_day(before)
        else:
            res = engine.apply(before, action, amount=action.amount)
        state = res.state
        steps.append(build_step(i, engine, before, state, action, res))
        encoded.append(encode_action(action))
    if state.exp != search_result.best_value:
        raise ReplayMismatch(
            f"replay produced {state.exp} but the search reported "
            f"{search_result.best_value}: the plan and the incumbent have drifted apart")

    deps = dict(search_result.confidence.dependencies)
    spec = getattr(problem, "objective_spec", None) or Objective.benchmark()
    interrupted = bool(getattr(search_result, "interrupted", False))
    tie = bool(getattr(search_result, "tie_exploration", False))
    status, reason = compute_status(
        search_complete=search_result.complete,
        best_rank_exp=search_result.best_value,
        upper_bound=search_result.root_bound,
        findings=sensitivity,
        # v38: an unknown the engine has marked NOT_APPLICABLE is one no route
        # this engine can produce depends on -- the 跳格子 questions once the
        # family is not installed. It stays in `dependencies` so the record
        # still says the unknown is open; it is not a DEPENDENCY of this result,
        # so it must not make the result CONDITIONAL.
        declared_unknowns=sorted(k for k, v in deps.items()
                                 if k.startswith("UNK-")
                                 and not str(v).startswith("NOT_APPLICABLE")),
        objective_kind=spec.kind, tie_exploration=tie, interrupted=interrupted)
    # Report all four components whatever the run OPTIMISED. A benchmark run
    # still collects gold boxes and accessory tiles; it simply did not let them
    # influence the search, and saying so needs the numbers to be present.
    final = Objective.season(engine.data).value(state)
    accessory_tiles = frozenset(engine.data.accessory_tile_ids)
    return SolverResult(
        run_id=run_id,
        horizon_days=problem.horizon_days,
        season_day_range=(start_state.day, problem.horizon_days),
        starting_food=start_state.food,
        start_tile=start_state.teams[0].tile_id,
        best_rank_exp=search_result.best_value,
        upper_bound=search_result.root_bound,
        search_complete=search_result.complete,
        status=status,
        status_reason=reason,
        actions=tuple(encoded),
        steps=tuple(steps),
        policies=dict(policies or {}),
        features=dict(features or {}),
        unresolved_dependencies=deps,
        sensitivity=tuple(sensitivity),
        stats=search_result.stats.as_dict(),
        peak_memory_bytes=peak_memory_bytes,
        final_state_digest=state_digest(state),
        verdict=search_result.verdict(),
        notes=tuple(notes),
        generated_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        objective_kind=spec.kind,
        objective=spec.describe(),
        best_vector=tuple(getattr(search_result, "best_vector", ()) or ()),
        bound_vector=tuple(getattr(search_result, "root_bound_vector", ()) or ()),
        gold_box_metric=final.gold_box,
        accessory_metric=final.accessory,
        weekly_claimed_total=state.weekly_claimed_total,
        gold_boxes_collected=tuple(sorted(state.traded_merchants)),
        accessory_tiles_collected=tuple(sorted(state.occupied_tiles & accessory_tiles)),
        tie_exploration=tie,
        interrupted=interrupted,
        weekly_analysis=tuple(dict(x) for x in weekly_analysis),
        fingerprints=rules_fingerprint(engine),
        stop_reason=search_result.stats.stop_reason,
        artifact_kind=artifact_kind,
        seed_info=dict(seed_info or {}),
    )


def engine_for(result: "SolverResult", data=None) -> RulesEngine:
    """Rebuild the exact rule model an artifact was produced under.

    A viewer must not replay a result through whatever engine it happens to have
    lying around: a Day-3 run under `OPTIMISTIC_100`, or a sensitivity run with
    the jump removed, would replay differently and the digests would not match --
    which is the failure being prevented, but it is better prevented by using the
    right engine in the first place.

    Only policies the artifact fully records can be rebuilt. A scenario-valued
    fixed-teleport policy carries numbers that are deliberately NOT stored (they
    are unresolved), so it is refused rather than approximated.
    """
    from rules_engine.movement import default_movement_model
    from rules_engine.policy import (FixedTeleportFirstUse,
                                     FixedTeleportPolicy, RulePolicy, SwiftZeroPolicy,
                                     TradeReleveling)
    from rules_engine.weekly import WEEKLY_POLICIES

    p = result.policies
    try:
        swift = SwiftZeroPolicy(p.get("swift_zero", SwiftZeroPolicy.
                                      ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO.value))
        weekly = WEEKLY_POLICIES[p.get("weekly", "GUARANTEED")]
        teleport_use = FixedTeleportFirstUse(p.get("fixed_teleport",
                                                   FixedTeleportFirstUse.BLOCKED_UNKNOWN.value))
        # v38. An artifact that does not name the reading was written before it
        # existed, so it was written under the OLD one; defaulting to the new
        # one would silently replay a pre-v38 route under a rule it never saw.
        trade_relevel = TradeReleveling(
            p.get("trade_relevel", TradeReleveling.PRE_V38_TRADE_DOES_NOT_RELEVEL.value))
    except (KeyError, ValueError) as exc:
        raise ResultError(f"artifact names a policy this build does not have: {exc}") from exc
    if teleport_use is not FixedTeleportFirstUse.BLOCKED_UNKNOWN:
        raise ResultError(
            "this artifact was produced under a SCENARIO fixed-teleport policy, whose "
            "numbers are unresolved and deliberately not stored, so the engine cannot be "
            "rebuilt from it")
    label = p.get("movement_model", "OWN_TERRITORY_STANDARD")
    no_otm_labels = ("NO_OWN_TERRITORY_MOVE_RETIRED_V13_READING",
                     "V16_NO_OWN_TERRITORY_MOVE_RETIRED_V13_READING")
    valid_otm_labels = ("OWN_TERRITORY_STANDARD", "V17_GRID_JUMP_DISABLED")
    if label not in (*valid_otm_labels, *no_otm_labels):
        raise ResultError(
            f"artifact was produced under movement model {label!r}, which is no longer "
            "supported (cross-unoccupied GRID_JUMP was disproved by live server on 2026-11-27)")
    policy = RulePolicy(swift_zero=swift,
                        fixed_teleport=FixedTeleportPolicy(),
                        trade_relevel=trade_relevel)
    model = default_movement_model(
        fixed_teleport=policy.fixed_teleport,
        own_territory_move=label not in no_otm_labels)
    return RulesEngine(data, policy=policy, movement_model=model, weekly_plan=weekly)


# ------------------------------------------------------- cheap route headers
#: How much of an artifact has to be read to describe it.  `to_json` writes the
#: header fields first -- schema_version, run_id, horizon_days, best_rank_exp,
#: status, notes, artifact_kind -- and the action list last, so the first few KB
#: carry everything a picker needs.  Published Day-90 artifacts run to 5 MB;
#: loading 57 of them to fill a dropdown is what this exists to avoid.
#:
#: 16 KB rather than 8: ``artifact_kind`` lands at byte 8,223 in the V43-A
#: artifact and 8,496 in V43-B1, so an 8 KB window found it in some routes and
#: not others and the labels were quietly inconsistent.
ROUTE_HEADER_BYTES = 16384

#: The name of the index a directory of routes may carry.  Optional: every route
#: is discoverable and loadable without it, and it only ever supplies display
#: text -- a label and a classification a person chose, which no artifact field
#: can be derived from.  See `route_index`.
ROUTE_INDEX_NAME = "ROUTES.json"

_HEADER_FIELDS = (
    ("schema_version", re.compile(rb'"schema_version"\s*:\s*(\d+)'), int),
    ("run_id", re.compile(rb'"run_id"\s*:\s*"([^"]*)"'), lambda b: b.decode("utf-8", "replace")),
    ("horizon_days", re.compile(rb'"horizon_days"\s*:\s*(\d+)'), int),
    ("best_rank_exp", re.compile(rb'"best_rank_exp"\s*:\s*(-?\d+)'), int),
    ("status", re.compile(rb'"status"\s*:\s*"([^"]*)"'), lambda b: b.decode("utf-8", "replace")),
    ("artifact_kind", re.compile(rb'"artifact_kind"\s*:\s*"([^"]*)"'),
     lambda b: b.decode("utf-8", "replace")),
)


def route_header(path: Path | str) -> dict[str, object] | None:
    """Describe a route artifact without parsing it.  ``None`` if it is not one.

    A bounded read and a handful of anchored patterns, so a directory of large
    artifacts can be listed in a UI without the cost of loading any of them.  It
    is deliberately *not* a parser: anything it cannot find it simply omits, and
    a file whose ``schema_version`` this build does not read is reported as not a
    route rather than as a broken one.  `SolverResult.load` remains the only
    thing that decides whether an artifact is actually usable.
    """
    path = Path(path)
    try:
        with path.open("rb") as handle:
            head = handle.read(ROUTE_HEADER_BYTES)
    except OSError:
        return None
    out: dict[str, object] = {}
    for name, pattern, cast in _HEADER_FIELDS:
        match = pattern.search(head)
        if match is not None:
            try:
                out[name] = cast(match.group(1))
            except (ValueError, UnicodeDecodeError):       # pragma: no cover
                pass
    if out.get("schema_version") != SCHEMA_VERSION:
        return None
    return out


def route_index(directory: Path | str) -> dict[str, dict]:
    """The optional display index for a directory of routes.

    ``solver_outputs/ROUTES.json`` maps a route's path, relative to that
    directory and POSIX-separated, to display fields:

        {"routes": {"V43A_...Day90.json": {"status": "OFFICIAL_BEST",
                                           "label": "V43-A"}}}

    It carries **only** things that cannot be derived from an artifact -- which
    of several valid routes a person considers current, and what to call it.
    Every score, horizon and status in a label still comes from the artifact
    itself, so the index can never disagree with a route about what the route
    is.  A missing file, a missing entry or a malformed one all degrade to the
    derived label; nothing here can make a route undiscoverable.
    """
    path = Path(directory) / ROUTE_INDEX_NAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    routes = raw.get("routes")
    if not isinstance(routes, dict):
        return {}
    return {str(k): v for k, v in routes.items() if isinstance(v, dict)}


def route_label(path: Path | str, *, header: dict[str, object] | None = None,
                entry: dict | None = None) -> str:
    """A one-line name for a route, for a picker.  Falls back to the filename.

    Everything in it comes from the artifact, so a route published tomorrow gets
    a label without anyone editing a list.  `publish_route` already puts the
    version and the horizon in the filename, so the label adds what the filename
    cannot carry: the score, and whether the artifact is a search result or a
    feasible seed.
    """
    path = Path(path)
    header = header if header is not None else route_header(path)
    if not header:
        return path.name
    entry = entry or {}
    name = entry.get("label")
    bits = [str(name) if name else path.name]
    exp = header.get("best_rank_exp")
    if isinstance(exp, int):
        bits.append(f"{exp:,} EXP")
    status = entry.get("status")
    if isinstance(status, str) and status:
        bits.append(status.replace("_", " "))
    return "  —  ".join(bits)
