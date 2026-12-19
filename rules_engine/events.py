"""Explicit 05:00 / weekly event ordering (v13 task 2).

The season is not a sequence of days, it is a sequence of *events*, and two of
them are easy to get subtly wrong:

1.  **The daily Food grant reads the level held at that 05:00 instant.**  EXP
    claimed later the same day does not retroactively top up the grant already
    paid -- it only raises the next one.  A model that recomputes the day's Food
    after a claim invents Food that the game never gave.
2.  **The weekly refresh sits on Monday 05:00, not on a 7-day stride from day
    1.**  S24 opens on a Friday, so cycle 0 is three days long.  Unclaimed items
    expire at that boundary.

`DayPhase` makes the first one representable: a state is either before or after
this day's grant, and a claim in the two phases is a different decision.  The
initial state is `AFTER_DAILY_GRANT`, because day 1's 800 is already inside the
6800 zero-purchase opening figure.

The *relative* order of the individual 05:00 operations is server-side and not
observable (`UNK-DAILY-ORDER`).  Under the current rule model that does not
matter, and the reason is worth stating rather than assuming: the Food grant
depends only on level, the Action restore only on unlock state, and the weekly
refresh changes neither -- so the three commute.  If a future rule ever couples
them (say a weekly item that grants Food), the order becomes load-bearing and
the gap must be resolved before that rule is modelled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class DayPhase(str, Enum):
    """Where a state sits relative to this day's 05:00 grant."""
    #: the day has rolled over but the 05:00 operations have not been applied
    BEFORE_DAILY_GRANT = "BEFORE_DAILY_GRANT"
    #: the grant for `state.day` has been applied; decisions now belong to today
    AFTER_DAILY_GRANT = "AFTER_DAILY_GRANT"


class EventKind(str, Enum):
    DAY_ROLLOVER = "DAY_ROLLOVER"
    #: V36: the 05:00 that ENDS the season. Season day 90 is the last playable
    #: day, so the rollover out of it opens nothing: no Food grant, no Action
    #: restore, no patrol flag, no weekly refresh. It is a boundary marker, not
    #: a day.
    SEASON_END = "SEASON_END"
    WEEKLY_REFRESH = "WEEKLY_REFRESH"
    DAILY_FOOD_GRANT = "DAILY_FOOD_GRANT"
    ACTION_RESTORE = "ACTION_RESTORE"
    DAILY_FLAG_RESET = "DAILY_FLAG_RESET"
    WEEKLY_CLAIM = "WEEKLY_CLAIM"
    LEVEL_UP = "LEVEL_UP"
    TEAM_UNLOCK = "TEAM_UNLOCK"
    PLAYER_ACTION = "PLAYER_ACTION"


@dataclass(frozen=True)
class DayEvent:
    """One thing that happened, in order, with the numbers it used."""
    kind: EventKind
    day: int
    detail: str
    #: the level the event *read*, for grants whose size depends on it
    level_used: int | None = None
    amount: int | None = None
    team_id: int | None = None
    tile_id: int | None = None


#: The order `RulesEngine.end_day` applies the 05:00 operations in.  It is a
#: modelling choice, not extracted evidence -- see UNK-DAILY-ORDER -- and it is
#: stated here so a future disagreement has one place to change.
DAILY_EVENT_ORDER: tuple[EventKind, ...] = (
    EventKind.DAY_ROLLOVER,
    EventKind.WEEKLY_REFRESH,     # expire unclaimed items, re-arm the pool
    EventKind.DAILY_FOOD_GRANT,   # reads the level held at this instant
    EventKind.ACTION_RESTORE,     # per unlocked team, capped at 18
    EventKind.DAILY_FLAG_RESET,
)

#: V36: what the 05:00 out of the LAST season day applies. Nothing. Season day
#: 90 is the final playable day; the season closes at the 05:00 that follows it
#: and there is no day 91 to be granted anything for. `RulesEngine.end_day`
#: emits exactly this tuple at the boundary and `DAILY_EVENT_ORDER` everywhere
#: else, so "which grants happened" is answered by the log, not by inference.
SEASON_END_EVENT_ORDER: tuple[EventKind, ...] = (EventKind.SEASON_END,)

DAILY_ORDER_RATIONALE = (
    "The three 05:00 grants commute under the current rule model: the Food grant "
    "reads only the level, the Action restore reads only unlock state, and the "
    "weekly refresh changes neither. The order below is therefore observationally "
    "irrelevant today and is fixed only for deterministic replay. UNK-DAILY-ORDER "
    "stays open because a future rule that couples them would make it load-bearing."
)


@dataclass
class EventLog:
    """Ordered, replayable record of what a transition did."""
    events: list[DayEvent] = field(default_factory=list)

    def add(self, kind: EventKind, day: int, detail: str, **kw) -> None:
        self.events.append(DayEvent(kind=kind, day=day, detail=detail, **kw))

    def of_kind(self, kind: EventKind) -> list[DayEvent]:
        return [e for e in self.events if e.kind is kind]

    def __iter__(self):
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)
