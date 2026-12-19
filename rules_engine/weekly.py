"""The weekly 500 as a POLICY ENVELOPE over atomic reward items (v15).

The model has now moved three times, and the reasons matter more than the shapes:

* **v12** — a divisible pool with a configurable 100-EXP chunk size.  Rejected
  because a divisible pool makes every EXP total reachable at every moment,
  which deletes the level-crossing decision entirely.
* **v13** — a multiset of individual reward items, treated as a required input
  because the per-cycle composition looked unknowable.
* **v14** — five interchangeable 100-EXP units.
* **v15** — a **policy envelope** over atomic items.

Why v14's five units was too generous
-------------------------------------
v14 argued that because a weekly task costs no Food, no Action and no map state,
a +200 task is "two +100 units back to back".  That is true of the *total* but
not of the *timing*, and timing is the whole decision.  A +200 item is one
atomic claim: it cannot be half-claimed before an 05:00 boundary and half after,
and it cannot place a Lv20 crossing 100 EXP earlier than its own size allows.
Modelling it as two independently-schedulable 100s hands the Solver flexibility
the game has not been shown to offer.

What is actually known
----------------------
* the weekly task pool is **fixed across weeks** (`USER_CONFIRMED`);
* rewards are **100 or 200 only**, never 300 (`USER_CONFIRMED`);
* the cap is **500** (`VIDEO_CONFIRMED`);
* enough suitable tasks can be completed on day 1 of a cycle to reach 500;
* a capped week's panel showed completed rewards of **100, 100, 100, 200** —
  a directly demonstrated, feasible way to reach exactly 500;
* other 100/200 tasks exist but were hidden once the cap was reached, so the
  full pool is larger than those four and **its composition is unknown**.

The envelope
------------
Rather than guess, the model runs both ends of what the evidence permits:

``POLICY_GUARANTEED``      ``[100, 100, 100, 200]``
    Directly demonstrated as achievable.  The conservative default.  Under it a
    200 is atomic: claiming it moves EXP by 200 in one event, at one place.

``POLICY_OPTIMISTIC_100``  ``[100, 100, 100, 100, 100]``
    **Not a claim about the real task list.**  It is the maximum 100-granularity
    claim-timing flexibility consistent with the 500 cap, and exists to bound
    the other side of the envelope.

If both policies produce the same exact optimum and the same strategically
relevant claim decisions for a horizon, record
``WEEKLY_GRANULARITY_IRRELEVANT_FOR_HORIZON_<N>`` — for that horizon only.  If
they differ, the exact weekly composition becomes a real data requirement for
any Gap = 0 claim, and that is worth knowing before a long run is attempted.

Neither policy is a divisible pool.  Under `POLICY_GUARANTEED` the reachable
claimed totals are {0, 100, 200, 300, 400, 500} by subset sum, and 150 / 250 /
350 / 450 remain unreachable under both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

#: VIDEO_CONFIRMED off the weekly-task panel (远征队经验每周上限 0/500).
WEEKLY_EXP_CAP = 500

#: USER_CONFIRMED: the only two reward denominations that exist. There is no 300.
REWARD_DENOMINATIONS = (100, 200)

#: Directly observed on a capped week's panel. A real, feasible way to reach 500.
OBSERVED_COMPLETED_SET = (100, 100, 100, 200)

GUARANTEED = "GUARANTEED"
OPTIMISTIC_100 = "OPTIMISTIC_100"
SCENARIO = "SCENARIO"


@dataclass(frozen=True)
class WeeklyRewardPlan:
    """One end of the envelope: the atomic reward items a cycle offers.

    `items` is a multiset of **atomic** claim amounts. Atomic is the load-bearing
    word: a 200 in this list is claimed whole or not at all, at one moment and
    one place. `policy` and `status` travel into every `SearchResult` so a run
    can always say which end of the envelope it assumed.
    """
    items: tuple[int, ...]
    policy: str = SCENARIO
    status: str = "SCENARIO_INPUT"
    source: str = "caller-supplied"
    note: str = ""

    def __post_init__(self) -> None:
        if any(v <= 0 for v in self.items):
            raise ValueError("a weekly reward item must be a positive EXP amount")
        if any(v not in REWARD_DENOMINATIONS for v in self.items):
            raise ValueError(
                f"weekly rewards are {REWARD_DENOMINATIONS} only — there is no 300 task "
                f"(got {sorted(self.items)})")
        if self.total > WEEKLY_EXP_CAP:
            raise ValueError(
                f"the weekly items total {self.total}, above the {WEEKLY_EXP_CAP} cap")
        object.__setattr__(self, "items", tuple(sorted(self.items)))

    @property
    def total(self) -> int:
        return sum(self.items)

    @property
    def reaches_cap(self) -> bool:
        return self.total == WEEKLY_EXP_CAP

    @property
    def is_hypothetical(self) -> bool:
        """True when the composition is NOT a directly demonstrated set."""
        return self.policy != GUARANTEED

    def reachable_totals(self) -> set[int]:
        """Every claimed total this cycle can reach, by subset sums.

        This is what separates the discrete model from a divisible pool: with
        (100, 100, 100, 200) the reachable totals are {0,100,200,300,400,500} —
        the same *set* an all-100 pool reaches, which is exactly why the two
        policies can only differ through claim TIMING, never through totals.
        """
        sums = {0}
        for v in self.items:
            sums |= {s + v for s in sums}
        return sums

    def fresh_pool(self) -> tuple[int, ...]:
        return self.items


#: The conservative default: directly demonstrated as achievable.
POLICY_GUARANTEED = WeeklyRewardPlan(
    OBSERVED_COMPLETED_SET, policy=GUARANTEED, status="VIDEO_CONFIRMED_FEASIBLE_SET",
    source="a capped week's task panel showed completed rewards 100/100/100/200",
    note="a real, feasible way to reach exactly 500. NOT a claim that this is the whole "
         "pool — other 100/200 tasks exist but were hidden once the cap was reached")

#: The other end of the envelope. Explicitly hypothetical.
POLICY_OPTIMISTIC_100 = WeeklyRewardPlan(
    (100,) * 5, policy=OPTIMISTIC_100, status="HYPOTHETICAL_ENVELOPE_BOUND",
    source="maximum 100-granularity claim-timing flexibility consistent with the 500 cap",
    note="NOT a claim that the game offers five independent 100 claims. It exists to bound "
         "how much the optimum could move if the real pool were maximally fine-grained")

WEEKLY_POLICIES = {GUARANTEED: POLICY_GUARANTEED, OPTIMISTIC_100: POLICY_OPTIMISTIC_100}

#: What an engine gets unless a run names the other end.
CANONICAL_PLAN = POLICY_GUARANTEED


@dataclass(frozen=True)
class WeeklyCalendar:
    """Which season day belongs to which weekly cycle.

    S24 opens Friday 2026-06-12 05:00 and the weekly task refreshes Monday
    05:00, so cycle 0 is the three-day opening stub (Fri/Sat/Sun) and every
    later cycle is a full seven days.  v13 confirms the opening stub has its own
    500 pool rather than waiting for the first Monday, so a Solver that lines
    cycles up on `(day - 1) % 7` mis-times every refresh boundary in the season.
    """
    #: weekday of season day 1, Monday = 0 (Friday = 4 for S24).
    first_day_weekday: int = 4

    @property
    def days_in_first_cycle(self) -> int:
        return (7 - self.first_day_weekday) % 7 or 7

    def cycle_of(self, day: int) -> int:
        if day <= self.days_in_first_cycle:
            return 0
        return (day - self.days_in_first_cycle - 1) // 7 + 1

    def is_refresh_day(self, day: int) -> bool:
        """True when this day's 05:00 is a weekly refresh."""
        return day > 1 and self.cycle_of(day) != self.cycle_of(day - 1)


@dataclass(frozen=True)
class ClaimOutcome:
    """The result of claiming one item -- deltas only, no state."""
    amount: int
    remaining_pool: tuple[int, ...]


def claim_item(pool: Sequence[int], amount: int) -> ClaimOutcome:
    """Remove exactly one item worth `amount` from `pool`.

    Raises if no such item is available.  There is no partial claim and no
    splitting: under `POLICY_GUARANTEED` a 200 is claimed whole or not at all,
    which is precisely the constraint v14's unit model had discarded.
    """
    rest = list(pool)
    try:
        rest.remove(amount)
    except ValueError:
        raise ValueError(
            f"no claimable weekly item worth {amount} EXP; this cycle still offers "
            f"{sorted(pool) or 'nothing'}. Items are atomic — a 200 cannot be split "
            "into two 100 claims") from None
    return ClaimOutcome(amount=amount, remaining_pool=tuple(sorted(rest)))


def distinct_claimable(pool: Iterable[int]) -> list[int]:
    """The distinct amounts claimable right now, descending.

    Two items of the same value are interchangeable, so the search branches on
    the distinct values rather than on item identity: `POLICY_GUARANTEED` gives
    at most two branches (200, 100) and `POLICY_OPTIMISTIC_100` exactly one.
    """
    return sorted(set(pool), reverse=True)
