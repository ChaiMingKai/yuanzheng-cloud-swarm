"""The objective a search maximises (v18).

Why this module exists
----------------------
Up to v17 the objective was one integer: `GameState.exp`.  That is exactly right
for a *correctness benchmark* — a horizon is fixed, the number is compared
against an admissible bound, and gap zero means something.  It is the wrong
objective for the thing the user actually wants:

    MAXIMISE FINAL RANK EXP AT THE END OF THE FULL SEASON,

with three strictly lower-priority preferences underneath it.

The lexicographic rule, and why it is not a weighted sum
--------------------------------------------------------
::

    maximise  (final_rank_exp, gold_box, accessory, -weekly_grind)

compared as a **native tuple**.  The tempting alternative —

    rank_exp * 1_000_000 + gold * 1_000 + accessory * 10 - grind

— is forbidden here, and the reason is not style.  A scalar is only safe if no
lower-priority term can ever pay for one lost Rank EXP, which requires a
provable bound on every lower term for every horizon, in advance, forever.  The
first time a season reaches 1001 gold boxes that guarantee silently dies and the
search starts trading EXP away with no symptom.  Tuple comparison cannot have
that bug: `(65000, 0, 0, 0) > (64999, 100, 100, 0)` is true by construction.

What the four components are
----------------------------
``rank_exp``
    `GameState.exp`.  The one that matters.
``gold_box``
    远征商人 / 金箱子 transactions completed.  A transaction costs 1000 征服积分,
    no Food, and pays 30 Rank EXP — **less** than a Lv3 (45) or Lv6 (60) normal
    tile.  So the merchant is never preferred by rule; it wins Actions by
    winning the primary objective, exactly like every other tile, and only
    breaks ties once final EXP is equal.
``accessory``
    饰品地块 occupied, from the twelve USER_CONFIRMED tiles.  The metric is a
    named function so accessory quality or set completion can replace the count
    later without touching the search.
``-weekly_grind``
    Negated `GameState.weekly_claimed_total`.  Among routes that finish on the
    same EXP, gold and accessories, the one that made the user grind fewer
    weekly tasks wins.  Negated so that, like the others, bigger is better and
    one tuple comparison decides everything.

The fifth level — the deterministic tie-break — is not a component.  Incumbent
replacement uses a **strict** `>`, so among genuinely identical tuples the route
found first under the deterministic action ordering is kept.  That is stable
across runs of the same build and carries no strategic meaning, which is what
the specification asks of it.

Every component is a function of `GameState` alone
--------------------------------------------------
This is load-bearing for the search, not a coincidence.  `exp`,
`traded_merchants`, `occupied_tiles` and `weekly_claimed_total` are all state
fields, and all four are inside both `solver.keys.state_key` and
`solver.keys.structural_key`.  Therefore:

* two states sharing a transposition key have the *same* objective vector, so
  the table stays sound;
* two states sharing a structural key have the same gold / accessory / grind, so
  the existing dominance relation — which compares only `exp`, Food, 征服积分,
  scrolls and Actions — cannot discard a route that was better on a secondary.

Had any component been path-dependent instead, both prunes would have needed
new, weaker rules.  `weekly_claimed_total` exists as a stored field for exactly
this reason: the weekly refresh destroys the per-cycle figure, so the run total
is not recoverable from anything else.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Sequence

from rules_engine.state import GameState

# ------------------------------------------------------------------- kinds
#: One horizon, one number.  The v13-v17 objective, kept because it is the
#: correctness instrument: it is what "Day 1 = 710, bound 710, gap 0" means.
LOCAL_HORIZON_BENCHMARK = "LOCAL_HORIZON_BENCHMARK"

#: The real thing.  Rank EXP at the END of the selected horizon first, then the
#: three tie-breakers.  For the true objective the horizon is the season.
SEASON_TERMINAL_LEXICOGRAPHIC = "SEASON_TERMINAL_LEXICOGRAPHIC"

OBJECTIVE_KINDS = (LOCAL_HORIZON_BENCHMARK, SEASON_TERMINAL_LEXICOGRAPHIC)

#: How the fifth priority level is realised.  Named so a report can state it.
DETERMINISTIC_TIEBREAK = "FIRST_FOUND_UNDER_DETERMINISTIC_ACTION_ORDER"


class ObjectiveValue(NamedTuple):
    """The season tuple.  Every field is 'bigger is better'."""
    rank_exp: int
    gold_box: int
    accessory: int
    weekly_grind_neg: int

    @property
    def weekly_grind(self) -> int:
        return -self.weekly_grind_neg

    def as_dict(self) -> dict[str, int]:
        return {"rank_exp": self.rank_exp, "gold_box": self.gold_box,
                "accessory": self.accessory, "weekly_grind": self.weekly_grind}


# ----------------------------------------------------------------- metrics
GoldBoxMetricFn = Callable[[GameState], int]
AccessoryMetricFn = Callable[[GameState], int]


def gold_box_count(state: GameState) -> int:
    """Completed 远征商人 transactions.

    Count rather than value, and deliberately so: under the current canonical
    model every merchant node pays the same 30 Rank EXP for the same 1000
    征服积分, so no distinguishable per-node value exists to sum.  Inventing one
    to make a richer metric would be inventing game data.  If canonical data
    later distinguishes them, `gold_box_value` below becomes the metric and
    nothing else changes.
    """
    return len(state.traded_merchants)


def make_gold_box_value(values: dict[int, int]) -> GoldBoxMetricFn:
    """Sum of per-node merchant reward values, for when canonical data has them.

    Kept as a factory rather than a stub with a guessed table: it can only be
    built from values that exist.
    """
    if not values:
        raise ValueError("no per-node merchant values are available; use gold_box_count")

    def metric(state: GameState) -> int:
        return sum(values[t] for t in state.traded_merchants if t in values)

    return metric


def make_accessory_count(accessory_tiles: frozenset[int] | Sequence[int]) -> AccessoryMetricFn:
    """How many of the twelve 饰品地块 this route has taken.

    The initial metric, as specified.  It is produced by a factory so the tile
    set always comes from the canonical layer rather than being repeated here.
    """
    tiles = frozenset(accessory_tiles)

    def metric(state: GameState) -> int:
        return len(state.occupied_tiles & tiles)

    return metric


def make_accessory_set_value(accessory_tiles: frozenset[int] | Sequence[int],
                             set_of_tile: dict[int, int]) -> AccessoryMetricFn:
    """An example pluggable replacement: reward completing a six-piece set.

    Not the default.  It exists to show the metric really is swappable — the
    search reads `Objective.accessory_metric` and nothing else — and it is only
    usable with a real tile -> set mapping from canonical data.
    """
    tiles = frozenset(accessory_tiles)

    def metric(state: GameState) -> int:
        held = state.occupied_tiles & tiles
        by_set: dict[int, int] = {}
        for t in held:
            by_set[set_of_tile[t]] = by_set.get(set_of_tile[t], 0) + 1
        complete = sum(1 for n in by_set.values() if n == 6)
        return len(held) + 10 * complete

    return metric


# --------------------------------------------------------------- objective
@dataclass(frozen=True)
class Objective:
    """What a search maximises, and how a bound is compared against it.

    `vector(state)` is what an achieved plan scores.  `bound_vector(state, b)`
    takes the problem's admissible **primary** bound `b` and returns a
    component-wise upper bound on everything.  Component-wise is enough for
    sound lexicographic pruning: if that vector is `<=` the incumbent
    lexicographically then no descendant can beat the incumbent, because any
    descendant is `<=` it in every position.
    """
    kind: str = LOCAL_HORIZON_BENCHMARK
    gold_box_metric: GoldBoxMetricFn | None = None
    accessory_metric: AccessoryMetricFn | None = None
    #: names for the report, so an artifact can say WHICH metric it used
    gold_box_metric_name: str = "gold_box_count"
    accessory_metric_name: str = "accessory_tile_count"
    #: merchant tiles and accessory tiles, for the secondary bounds
    merchant_tiles: frozenset[int] = frozenset()
    accessory_tiles: frozenset[int] = frozenset()
    #: May the secondary ceilings be capped by the Action budget?
    #:
    #: Only when the canonical layer CONFIRMS that taking the tile costs an
    #: Action. 饰品地块 are ordinary 普通战斗 tiles and their 1-Action cost is
    #: CONFIRMED_TEXT, so the cap is sound. The merchant's is INFERRED_STRONG --
    #: the rule text only says it costs no *food* -- and an inference is not
    #: good enough to tighten a bound with: if the real cost were 0, a capped
    #: ceiling could fall below an achievable count and delete the optimum.
    #: Loose is safe, tight is not (strict bound validity policy).
    merchant_costs_action: bool = False
    accessory_costs_action: bool = False

    def __post_init__(self) -> None:
        if self.kind not in OBJECTIVE_KINDS:
            raise ValueError(f"unknown objective kind {self.kind!r}; expected one of "
                             f"{OBJECTIVE_KINDS}")
        if self.kind is SEASON_TERMINAL_LEXICOGRAPHIC or self.kind == SEASON_TERMINAL_LEXICOGRAPHIC:
            if self.gold_box_metric is None or self.accessory_metric is None:
                raise ValueError(
                    "the season objective needs both a gold-box and an accessory metric; "
                    "build it with Objective.season(data)")

    # ------------------------------------------------------------ builders
    @classmethod
    def benchmark(cls) -> "Objective":
        """Rank EXP only — the v13-v17 objective, unchanged.

        Used for the Day-1 / Day-3 correctness benchmarks.  Its result is a
        LOCAL horizon optimum and the artifact says so.
        """
        return cls(kind=LOCAL_HORIZON_BENCHMARK)

    @classmethod
    def season(cls, data, *, gold_box_metric: GoldBoxMetricFn | None = None,
               accessory_metric: AccessoryMetricFn | None = None,
               gold_box_metric_name: str = "gold_box_count",
               accessory_metric_name: str = "accessory_tile_count") -> "Objective":
        """The real objective, with both tile sets taken from canonical data."""
        accessory = frozenset(data.accessory_tile_ids)
        merchants = frozenset(data.merchant_tile_ids)
        return cls(
            kind=SEASON_TERMINAL_LEXICOGRAPHIC,
            gold_box_metric=gold_box_metric or gold_box_count,
            accessory_metric=accessory_metric or make_accessory_count(accessory),
            gold_box_metric_name=gold_box_metric_name,
            accessory_metric_name=accessory_metric_name,
            merchant_tiles=merchants,
            accessory_tiles=accessory,
            merchant_costs_action=_action_cost_is_confirmed(data, 302),
            accessory_costs_action=_action_cost_is_confirmed(data, 201))

    # -------------------------------------------------------------- values
    @property
    def arity(self) -> int:
        return 1 if self.kind == LOCAL_HORIZON_BENCHMARK else 4

    @property
    def is_lexicographic(self) -> bool:
        return self.kind == SEASON_TERMINAL_LEXICOGRAPHIC

    def vector(self, state: GameState) -> tuple[int, ...]:
        if self.kind == LOCAL_HORIZON_BENCHMARK:
            return (state.exp,)
        return ObjectiveValue(
            rank_exp=state.exp,
            gold_box=self.gold_box_metric(state),
            accessory=self.accessory_metric(state),
            weekly_grind_neg=-state.weekly_claimed_total)

    def value(self, state: GameState) -> ObjectiveValue:
        """The full four-component reading, whatever the search optimises.

        A benchmark run still *reports* gold boxes and accessories — it simply
        does not let them influence the search.  Reporting them costs nothing
        and makes the two objectives comparable in a report.
        """
        return ObjectiveValue(
            rank_exp=state.exp,
            gold_box=(self.gold_box_metric or gold_box_count)(state),
            accessory=(self.accessory_metric(state) if self.accessory_metric else 0),
            weekly_grind_neg=-state.weekly_claimed_total)

    def bound_vector(self, state: GameState, primary_bound: int, *,
                     action_budget: int | None = None) -> tuple[int, ...]:
        """A component-wise admissible upper bound.

        The primary term is the problem's own bound and is **never inflated** by
        a secondary: a gold box is worth 30 Rank EXP that the primary bound has
        already counted as tile EXP, and adding it again would make the bound
        inadmissible.  The secondary terms are separate quantities, so they get
        their own crude-but-sound ceilings.
        """
        if self.kind == LOCAL_HORIZON_BENCHMARK:
            return (primary_bound,)
        untraded = len(self.merchant_tiles - state.traded_merchants)
        unowned = len(self.accessory_tiles - state.occupied_tiles)
        if action_budget is not None:
            if self.merchant_costs_action:
                untraded = min(untraded, max(action_budget, 0))
            if self.accessory_costs_action:
                unowned = min(unowned, max(action_budget, 0))
        return ObjectiveValue(
            rank_exp=primary_bound,
            gold_box=len(state.traded_merchants) + untraded,
            accessory=len(state.occupied_tiles & self.accessory_tiles) + unowned,
            # claiming can only ever push weekly_claimed_total UP, so the
            # negated value can only go down: what it is now IS its ceiling.
            weekly_grind_neg=-state.weekly_claimed_total)

    def describe(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "arity": self.arity,
            "components": (["rank_exp"] if not self.is_lexicographic else
                           ["rank_exp", "gold_box", "accessory", "-weekly_grind"]),
            "gold_box_metric": self.gold_box_metric_name if self.is_lexicographic else None,
            "accessory_metric": self.accessory_metric_name if self.is_lexicographic else None,
            "deterministic_tiebreak": DETERMINISTIC_TIEBREAK,
            "comparison": "native lexicographic tuple comparison",
            "weighted_scalar": "FORBIDDEN — no weight can guarantee a lower priority "
                               "cannot buy back one lost Rank EXP",
        }


def _action_cost_is_confirmed(data, tile_type: int) -> bool:
    """Does canonical data CONFIRM that this tile type costs an Action?

    Anything short of confirmation reads as "may be free", which is the
    conservative direction for a ceiling.
    """
    entry = (data.tile_types["types"].get(str(tile_type)) or {}).get("occupy_action_cost")
    if not entry:
        return False
    return bool(entry.get("value")) and str(entry.get("status", "")).startswith("CONFIRMED")


# -------------------------------------------------------------- comparison
def better(a: tuple[int, ...], b: tuple[int, ...] | None) -> bool:
    """Strictly better, lexicographically.  `None` means 'nothing yet'.

    Strict on purpose: an equal tuple never displaces the incumbent, which is
    what makes the fifth priority level — the deterministic tie-break — simply
    'the first one found'.
    """
    if b is None:
        return True
    if len(a) != len(b):
        raise ValueError(f"objective vectors of different arity: {len(a)} vs {len(b)}")
    return a > b


def component_wise_at_least(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """`a >= b` in every position.  Used by the transposition table.

    Stronger than lexicographic `>=` and that is deliberate: it is the property
    that actually licenses discarding `b`, because every continuation from `b`
    is matched by the same continuation from `a` with an outcome at least as
    good in every component.
    """
    if len(a) != len(b):
        raise ValueError(f"objective vectors of different arity: {len(a)} vs {len(b)}")
    return all(x >= y for x, y in zip(a, b))
