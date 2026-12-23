"""Manual route validation: play a real player's route and see what we compute.

Why this exists
---------------
The Solver's Day-7 greedy seed reaches 3 275 Rank EXP.  A real uploader is
reported to have reached roughly **4 270** by Day 7.  Before concluding that the
difference is search quality, one question has to be answered first:

    **Can the current rule engine reproduce the uploader's actual route?**

If it can, the remaining gap is a search problem.  If it cannot, we still have a
mechanics or reward discrepancy, and no amount of search work would fix it.

Answering that needs a person to be able to *play* the route — click the same
tiles, claim the same weekly items at the same moments, end each day where the
video ends it — and then compare, field by field, against what the video shows.
That is what this module is.

The one rule everything here follows
------------------------------------
**Every transition goes through `RulesEngine`.**  There is no arithmetic in this
module and none in the UI above it: no `food -= 100`, no `exp += 35`.  A preview
is produced by applying the action to a *clone* and diffing the two states, so
the preview is not a prediction of the transition — it **is** the transition,
just not committed yet.  That is the only way reproducing 4 270 would prove
anything.

What this is not
----------------
It is not a solver.  It never picks a target, a weekly amount, a merchant or a
Flying use for the user.  A human route may be strong at Day 7 and poor at Day
90; reproducing it *exactly*, including its mistakes, is the entire point.

It is also not a state editor.  There is no way to type in an EXP value.  Every
state this module can reach is reached by legal engine transitions, because a
harness that could be told the answer could not validate anything.

`4270` appears nowhere in the engine or in any reward table.  It is a number the
user may type into a checkpoint as an *observation*, and the only thing the code
does with it is subtract.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from rules_engine.engine import ApplyResult, RuleNotResolved, RulesEngine
from rules_engine.movement import Legality, MovementFamily, is_reentry_destination
from rules_engine.state import Action, ActionKind, GameState
from rules_engine.weekly import distinct_claimable

#: 3 (v21): the log gained `buff_counts_before`, so each entry states the
#: strategic-buff counters on BOTH sides of the action it records -- which is
#: what makes "迅疾 5 -> 4" readable per step instead of inferred by diffing
#: neighbours.
#: 2 (v20): the patrol-flag counters and the swept-tile list.
SCHEMA_VERSION = 3

#: Versions this build can REPLAY. A bump that only adds log fields stays
#: readable, because loading consumes `actions`, `action_kwargs` and
#: `checkpoints` and nothing else -- the log is rebuilt from the replay. A file
#: whose actions this build could not interpret would be refused instead, which
#: is why this is an explicit list and not `<= SCHEMA_VERSION`.
READABLE_SCHEMA_VERSIONS = (2, 3)
ARTIFACT_KIND = "MANUAL_VALIDATION_RUN"

#: Where manual runs are saved. Deliberately NOT `solver_outputs/`: a hand-played
#: route and a search result are different kinds of thing, and a directory that
#: held both would invite reading one as the other.
MANUAL_RUNS = Path(__file__).resolve().parent.parent / "simulator_runs"

#: Where 导出动作 writes readable route files. A separate directory from the
#: runs themselves: a `.json` here is a replayable artifact, a `.txt` in
#: `exports/` is for a person to read beside a video.
MANUAL_EXPORTS = MANUAL_RUNS / "exports"


# --------------------------------------------------------------- rejections
#: Reason codes for a refused action.
#:
#: These are **labels for the engine's own message**, not a second implementation
#: of the rules. `classify_rejection` matches the text the engine raised and
#: tags it; the original message always travels alongside, and an unmatched
#: message gets `REJECTED_BY_RULE_ENGINE` rather than a guess. Re-deriving
#: legality here would mean two sources of truth for what is legal, which is the
#: one thing a validation harness must not have.
NOT_FRONTIER = "NOT_FRONTIER"
DIFFERENT_MOVEMENT_COMPONENT = "DIFFERENT_MOVEMENT_COMPONENT"
INSUFFICIENT_FOOD = "INSUFFICIENT_FOOD"
NO_ACTION_REMAINING = "NO_ACTION_REMAINING"
TEAM_LOCKED = "TEAM_LOCKED"
TARGET_ALREADY_OCCUPIED = "TARGET_ALREADY_OCCUPIED"
MERCHANT_ALREADY_CONSUMED = "MERCHANT_ALREADY_CONSUMED"
INSUFFICIENT_CONQUEST_POINTS = "INSUFFICIENT_CONQUEST_POINTS"
TELEPORT_NOT_ACTIVATED = "TELEPORT_NOT_ACTIVATED"
NO_FLYING_SCROLL = "NO_FLYING_SCROLL"
WEEKLY_REWARD_NOT_CLAIMABLE = "WEEKLY_REWARD_NOT_CLAIMABLE"
NO_PATROL_FLAG = "NO_PATROL_FLAG"
NO_PATROL_TARGET = "NO_PATROL_TARGET"
SERVER_SEMANTICS_UNRESOLVED = "SERVER_SEMANTICS_UNRESOLVED"
WRONG_TILE_TYPE = "WRONG_TILE_TYPE"
TARGET_IS_BARRIER = "TARGET_IS_BARRIER"
NOT_REACHABLE = "NOT_REACHABLE"
REJECTED_BY_RULE_ENGINE = "REJECTED_BY_RULE_ENGINE"

REASON_CN = {
    NOT_FRONTIER: "目标不是扩张前沿（必须与已占领地块相邻）",
    DIFFERENT_MOVEMENT_COMPONENT: "目标不在本队伍的普通移动连通域内（只能用固定传送进入）",
    INSUFFICIENT_FOOD: "粮草不足",
    NO_ACTION_REMAINING: "行动次数不足",
    TEAM_LOCKED: "该队伍尚未解锁",
    TARGET_ALREADY_OCCUPIED: "目标已被占领",
    MERCHANT_ALREADY_CONSUMED: "该远征商人已交易过",
    INSUFFICIENT_CONQUEST_POINTS: "征服积分不足（远征商人需要 1000）",
    TELEPORT_NOT_ACTIVATED: "固定传送首次激活语义未封板",
    NO_FLYING_SCROLL: "没有飞雷神卷轴",
    WEEKLY_REWARD_NOT_CLAIMABLE: "该周任务奖励项当前不可领取",
    NO_PATROL_FLAG: "没有巡逻令旗（每日 05:00 恢复 1 个；普通令旗每周限兑 1 个）",
    NO_PATROL_TARGET: "没有可巡逻的地块（巡逻只在已占领地块上进行）",
    SERVER_SEMANTICS_UNRESOLVED: "该转移依赖尚未封板的服务器语义，不予模拟",
    WRONG_TILE_TYPE: "该地块类型不支持这个动作",
    TARGET_IS_BARRIER: "目标是屏障",
    NOT_REACHABLE: "目标不可到达",
    REJECTED_BY_RULE_ENGINE: "规则引擎拒绝了这个动作",
}

#: (substring the engine raised, code). Order matters: first match wins.
_REJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    # The two patrol refusals come FIRST on purpose: the engine's flag message
    # explains where a 普通巡逻令旗 comes from, and that sentence contains the
    # words 征服积分, which the merchant pattern below would otherwise claim.
    ("巡逻令旗", NO_PATROL_FLAG),
    ("可巡逻的地块", NO_PATROL_TARGET),
    ("not enough food", INSUFFICIENT_FOOD),
    ("粮草", INSUFFICIENT_FOOD),
    ("not enough action", NO_ACTION_REMAINING),
    ("行动次数", NO_ACTION_REMAINING),
    ("征服积分", INSUFFICIENT_CONQUEST_POINTS),
    ("already been traded", MERCHANT_ALREADY_CONSUMED),
    ("already occupied", TARGET_ALREADY_OCCUPIED),
    ("tile already occupied", TARGET_ALREADY_OCCUPIED),
    ("is a barrier", TARGET_IS_BARRIER),
    ("远征商人 tile is occupied by TRADE", WRONG_TILE_TYPE),
    ("only applies to", WRONG_TILE_TYPE),
    ("uses TRAIN", WRONG_TILE_TYPE),
    ("no claimable weekly item", WEEKLY_REWARD_NOT_CLAIMABLE),
    ("CLAIM_WEEKLY needs", WEEKLY_REWARD_NOT_CLAIMABLE),
    ("no scroll", NO_FLYING_SCROLL),
    ("teleport_scrolls", NO_FLYING_SCROLL),
    ("not unlocked", TEAM_LOCKED),
    ("frontier", NOT_FRONTIER),
    ("component", DIFFERENT_MOVEMENT_COMPONENT),
    ("unreachable", NOT_REACHABLE),
)


def classify_rejection(message: str) -> str:
    low = message.lower()
    for needle, code in _REJECTION_PATTERNS:
        if needle.lower() in low:
            return code
    return REJECTED_BY_RULE_ENGINE


# ------------------------------------------------------------------ preview
@dataclass(frozen=True)
class Preview:
    """What an action would do, computed by actually doing it on a clone.

    Not a forecast. `Preview.after` is the state the engine produced; committing
    the action re-runs the same call and reaches the same place. There is no
    separate "estimate" path that could drift from the real one.
    """
    action: Action
    legal: bool
    before: GameState | None = None
    after: GameState | None = None
    result: ApplyResult | None = None
    reason: str = ""
    message: str = ""
    #: unresolved rule ids this transition would depend on
    unknown_ids: tuple[str, ...] = ()

    @property
    def reason_cn(self) -> str:
        return REASON_CN.get(self.reason, self.reason)

    def delta(self, field_name: str) -> int:
        if self.before is None or self.after is None:
            return 0
        return getattr(self.after, field_name) - getattr(self.before, field_name)

    @property
    def exp_delta(self) -> int:
        return self.delta("exp")

    @property
    def food_delta(self) -> int:
        return self.delta("food")

    @property
    def conquest_delta(self) -> int:
        return self.delta("conquest_points")

    @property
    def scroll_delta(self) -> int:
        return self.delta("teleport_scrolls")

    @property
    def free_patrol_delta(self) -> int:
        return self.delta("daily_patrol_flags")

    @property
    def patrol_flag_delta(self) -> int:
        return self.delta("patrol_flags")

    @property
    def action_delta(self) -> int:
        return -(self.result.actions_spent if self.result else 0)

    @property
    def occupied_added(self) -> tuple[int, ...]:
        if self.before is None or self.after is None:
            return ()
        return tuple(sorted(set(self.after.occupied_tiles) - set(self.before.occupied_tiles)))

    @property
    def move_food(self) -> int | None:
        b = self.result.breakdown if self.result else None
        return b.final_move if b and b.final_move else None

    @property
    def challenge_food(self) -> int | None:
        b = self.result.breakdown if self.result else None
        return b.final_challenge if b and b.final_challenge else None


# ------------------------------------------------------------- EXP sources
#: Where a Rank EXP gain came from. Attributed from the ACTION KIND and the
#: TILE TYPE the engine acted on -- both facts the engine reports -- never
#: guessed from the amount.
EXP_WEEKLY = "weekly"
EXP_NORMAL_TILE = "normal_tile"
EXP_BOSS = "boss"
EXP_MERCHANT = "merchant"
EXP_TRAINING = "training"
EXP_SPECIAL_TILE = "special_tile"
EXP_MOVEMENT = "movement"
EXP_OTHER = "other"

EXP_SOURCE_CN = {
    EXP_WEEKLY: "周任务",
    EXP_NORMAL_TILE: "普通地块",
    EXP_BOSS: "首领",
    EXP_MERCHANT: "远征商人",
    EXP_TRAINING: "历练之地",
    EXP_SPECIAL_TILE: "其他特殊地块",
    EXP_MOVEMENT: "移动获得",
    EXP_OTHER: "其他",
}


def attribute_exp(engine: RulesEngine, action: Action, tile_id: int | None) -> str:
    """Which bucket this action's Rank EXP belongs to.

    Determined by the action kind and, for an occupation, the canonical tile
    type -- both of which the engine states. Nothing here inspects the *amount*,
    so the decomposition cannot silently invent a category to make numbers fit.
    """
    if action.kind is ActionKind.CLAIM_WEEKLY:
        return EXP_WEEKLY
    if action.kind is ActionKind.TRADE:
        return EXP_MERCHANT
    if action.kind is ActionKind.TRAIN:
        return EXP_TRAINING
    if action.kind in (ActionKind.MOVE, ActionKind.TELEPORT,
                       ActionKind.SCROLL_TELEPORT):
        return EXP_MOVEMENT
    if action.kind is ActionKind.OCCUPY and tile_id is not None:
        tile = engine.data.tiles.get(tile_id)
        if tile is None:
            return EXP_OTHER
        if tile.type == 201:
            return EXP_NORMAL_TILE
        if tile.type == 202:
            return EXP_BOSS
        if tile.type == 901:
            return EXP_TRAINING
        return EXP_SPECIAL_TILE
    return EXP_OTHER


# ------------------------------------------------------------------- steps
@dataclass
class LogEntry:
    """One committed action, with the deltas a person needs to audit it."""
    index: int
    day: int
    action: Action
    label: str
    exp_before: int
    exp_after: int
    exp_source: str
    exp_base: int | None
    exp_war_merit_bonus: int | None
    food_before: int
    food_after: int
    action_before: int | None
    action_after: int | None
    conquest_before: int
    conquest_after: int
    scrolls_before: int
    scrolls_after: int
    weekly_claimed_before: int
    weekly_claimed_after: int
    weekly_pool_after: tuple[int, ...]
    level_before: int
    level_after: int
    team_id: int | None
    position_before: int | None
    position_after: int | None
    occupied_added: tuple[int, ...]
    accessory_added: tuple[int, ...]
    merchant_traded: int | None
    buff_counts_after: tuple[tuple[str, int], ...]
    team_unlocked: tuple[int, int] | None
    events: tuple[str, ...]
    unknown_ids: tuple[str, ...] = ()
    #: 每日巡逻令旗 (canonical item 20600004) before/after this action
    free_patrol_before: int = 0
    free_patrol_after: int = 0
    #: 普通巡逻令旗 (item 20600003), the weekly point-shop one
    patrol_flags_before: int = 0
    patrol_flags_after: int = 0
    #: (tile_id, level) this PATROL swept, from `RulesEngine.patrol_candidates`
    #: on the PRE-action state. Recorded, never re-derived from the reward.
    patrol_tiles: tuple[tuple[int, int], ...] = ()
    #: 战略增益 counters BEFORE this action. With `buff_counts_after` this makes
    #: every entry self-contained: a tower capture reads 迅疾 - -> 5 and the next
    #: occupation reads 迅疾 5 -> 4, without diffing against a neighbour.
    buff_counts_before: tuple[tuple[str, int], ...] = ()

    @property
    def exp_delta(self) -> int:
        return self.exp_after - self.exp_before

    @property
    def food_delta(self) -> int:
        return self.food_after - self.food_before

    def one_line(self) -> str:
        bits = [f"{self.index:03d}", f"{self.label:<34s}"]
        if self.exp_delta:
            bits.append(f"EXP {self.exp_delta:+d}")
        if self.food_delta:
            bits.append(f"粮草 {self.food_delta:+d}")
        if self.action_before is not None and self.action_after is not None:
            spent = self.action_after - self.action_before
            if spent:
                bits.append(f"行动 {spent:+d}")
        if self.conquest_after != self.conquest_before:
            bits.append(f"积分 {self.conquest_after - self.conquest_before:+d}")
        if self.scrolls_after != self.scrolls_before:
            bits.append(f"飞雷神 {self.scrolls_after - self.scrolls_before:+d}")
        if self.accessory_added:
            bits.append(f"饰品 +{len(self.accessory_added)}")
        if self.free_patrol_after != self.free_patrol_before:
            bits.append(f"巡逻令旗 {self.free_patrol_before}->{self.free_patrol_after}")
        elif self.patrol_flags_after != self.patrol_flags_before:
            bits.append(f"普通令旗 {self.patrol_flags_before}->{self.patrol_flags_after}")
        if self.patrol_tiles:
            bits.append(f"巡逻 {len(self.patrol_tiles)} 格")
        if self.merchant_traded is not None:
            bits.append("金箱子 +1")
        if self.team_unlocked:
            bits.append(f"解锁 T{self.team_unlocked[0] + 1}@{self.team_unlocked[1]}")
        for kind, before, after in self.buff_changes():
            bits.append(f"{kind} {before if before is not None else '-'}->{after}")
        return "  ".join(bits)

    def buff_changes(self) -> list[tuple[str, int | None, int]]:
        """(kind, before, after) for every 战略增益 counter this action moved.

        `before` is None when the buff did not exist before the action -- which
        is exactly what a tower capture looks like, and the case v21 had to stop
        recording as a decrement.
        """
        before = dict(self.buff_counts_before)
        after = dict(self.buff_counts_after)
        out = []
        for kind in sorted(set(before) | set(after)):
            b, a = before.get(kind), after.get(kind, 0)
            if b != a:
                out.append((kind, b, a))
        return out

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "action"}
        d["action"] = encode_action(self.action)
        for key in ("weekly_pool_after", "occupied_added", "accessory_added",
                    "events", "unknown_ids"):
            d[key] = list(d[key])
        d["buff_counts_after"] = [list(x) for x in d["buff_counts_after"]]
        d["patrol_tiles"] = [list(x) for x in d["patrol_tiles"]]
        d["buff_counts_before"] = [list(x) for x in d["buff_counts_before"]]
        if d["team_unlocked"] is not None:
            d["team_unlocked"] = list(d["team_unlocked"])
        return d


def encode_action(a: Action) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": a.kind.value, "team_id": a.team_id}
    if a.target_tile_id is not None:
        out["target_tile_id"] = a.target_tile_id
    if a.family is not None:
        out["family"] = a.family.value
    if a.amount is not None:
        out["amount"] = a.amount
    return out


def decode_action(d: dict[str, Any]) -> Action:
    return Action(kind=ActionKind(d["kind"]), team_id=d.get("team_id", 0),
                  target_tile_id=d.get("target_tile_id"),
                  family=MovementFamily(d["family"]) if d.get("family") else None,
                  amount=d.get("amount"))


# ------------------------------------------------------------- checkpoints
@dataclass
class ValidationCheckpoint:
    """What the video showed, beside what the simulator computed.

    The observed values are typed in by a person watching a recording. They are
    an *observation*, never an input to a transition: nothing in this class can
    change what the engine does, and `matches` only ever subtracts.
    """
    label: str
    day: int
    step_index: int
    #: what the video showed. Only the keys the user actually filled in.
    observed: dict[str, Any] = field(default_factory=dict)
    #: what the simulator held at that moment, captured automatically
    simulated: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    video_timestamp: str = ""

    #: fields a checkpoint may compare, and what to call them
    FIELDS = (("rank_exp", "Rank EXP"), ("food", "Food"), ("level", "Level"),
              ("action", "Action"), ("position", "Position"),
              ("conquest_points", "Conquest Points"),
              ("flying_remaining", "Flying remaining"),
              ("weekly_claimed", "Weekly claimed"),
              ("free_patrol", "Free Patrol"))

    def compared(self) -> list[tuple[str, Any, Any, Any, bool]]:
        """(label, observed, simulated, delta, match) for each observed field."""
        rows = []
        for key, label in self.FIELDS:
            if key not in self.observed or self.observed[key] is None:
                continue
            obs, sim = self.observed[key], self.simulated.get(key)
            delta: Any
            if isinstance(obs, int) and isinstance(sim, int):
                delta = sim - obs
                ok = delta == 0
            else:
                delta = "=" if obs == sim else "≠"
                ok = obs == sim
            rows.append((label, obs, sim, delta, ok))
        return rows

    @property
    def matched(self) -> bool:
        rows = self.compared()
        return bool(rows) and all(r[4] for r in rows)

    @property
    def mismatches(self) -> list[tuple[str, Any, Any, Any, bool]]:
        return [r for r in self.compared() if not r[4]]

    def render(self) -> str:
        head = f"{self.label}  (Day {self.day}, step {self.step_index}"
        head += f", {self.video_timestamp})" if self.video_timestamp else ")"
        lines = [head, f"{'':<20}{'VIDEO':>10}{'SIM':>10}{'DELTA':>10}"]
        for label, obs, sim, delta, ok in self.compared():
            lines.append(f"{label:<20}{obs:>10}{sim if sim is not None else '-':>10}"
                         f"{delta:>10}{'' if ok else '   MISMATCH'}")
        rows = self.compared()
        if not rows:
            lines.append("(no observed values recorded)")
        else:
            lines.append("Overall: " + ("MATCH" if self.matched else "MISMATCH"))
        if self.note:
            lines.append(f"note: {self.note}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "day": self.day, "step_index": self.step_index,
                "observed": dict(self.observed), "simulated": dict(self.simulated),
                "note": self.note, "video_timestamp": self.video_timestamp,
                "matched": self.matched}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ValidationCheckpoint":
        return cls(label=d["label"], day=d.get("day", 0),
                   step_index=d.get("step_index", 0),
                   observed=dict(d.get("observed") or {}),
                   simulated=dict(d.get("simulated") or {}),
                   note=d.get("note", ""), video_timestamp=d.get("video_timestamp", ""))


# ----------------------------------------------------------------- session
class ManualError(RuntimeError):
    """The session refused something. Carries the engine's own message."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message

    @property
    def reason_cn(self) -> str:
        return REASON_CN.get(self.reason, self.reason)


class ManualSession:
    """A hand-played run: history, undo/redo, log, EXP audit, checkpoints.

    Headless on purpose. Everything the UI shows is computed here and tested
    without Tk, which is the same split `simulator.playback` already uses for
    solver replay -- and it is what keeps game rules out of the GUI
    (single-source-of-truth presentation policy).
    """

    def __init__(self, engine: RulesEngine, *, start: GameState | None = None,
                 starting_food: int | None = None, start_tile: int | None = None,
                 title: str = "") -> None:
        self.engine = engine
        self.title = title
        self.starting_food = starting_food
        self.start_tile = start_tile
        self.initial = (start.clone() if start is not None
                        else engine.initial_state(start_tile, starting_food=starting_food))
        #: index 0 is the initial state; index i is the state AFTER action i
        self._states: list[GameState] = [self.initial.clone()]
        self._actions: list[Action] = []
        self.log: list[LogEntry] = []
        #: actions undone and still redoable, most recent first
        self._redo: list[tuple[Action, dict[str, Any]]] = []
        self._kwargs: list[dict[str, Any]] = []
        self.checkpoints: list[ValidationCheckpoint] = []
        self.notes: list[str] = []
        #: display-only observed target, e.g. an uploader's reported Day-7 score
        self.observed_target_exp: int | None = None
        self.accessory_tiles = frozenset(engine.data.accessory_tile_ids)

    # ------------------------------------------------------------- state
    @property
    def state(self) -> GameState:
        return self._states[-1]

    @property
    def step_count(self) -> int:
        return len(self._actions)

    @property
    def can_undo(self) -> bool:
        return bool(self._actions)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def team(self, team_id: int | None = None):
        s = self.state
        return s.team(s.current_team_id if team_id is None else team_id)

    # ----------------------------------------------------------- preview
    def preview(self, action: Action, **kw) -> Preview:
        """What this action would do, by doing it on a throwaway clone.

        `RulesEngine.apply` clones its input, so this cannot touch the session's
        state -- and because it is the *same call* `execute` makes, the preview
        and the commit can never disagree.
        """
        before = self.state
        try:
            res = self.engine.apply(before.clone(), action, **kw)
        except RuleNotResolved as exc:
            return Preview(action=action, legal=False,
                           reason=SERVER_SEMANTICS_UNRESOLVED, message=str(exc))
        except (ValueError, KeyError) as exc:
            return Preview(action=action, legal=False,
                           reason=classify_rejection(str(exc)), message=str(exc))
        return Preview(action=action, legal=True, before=before, after=res.state,
                       result=res, message="；".join(res.events),
                       unknown_ids=tuple(g.unknown_id for g in res.gaps))

    def preview_end_day(self) -> Preview:
        before = self.state
        res = self.engine.end_day(before.clone())
        return Preview(action=Action(ActionKind.END_DAY), legal=True, before=before,
                       after=res.state, result=res, message="；".join(res.events))

    # ----------------------------------------------------------- execute
    def execute(self, action: Action, **kw) -> LogEntry:
        """Commit one action through the rules engine, or raise `ManualError`.

        Nothing is mutated until the engine has produced a state. On refusal the
        session is exactly where it was, which is what makes following a video
        with the occasional mis-click survivable.
        """
        before = self.state
        try:
            if action.kind is ActionKind.END_DAY:
                res = self.engine.end_day(before.clone())
            else:
                res = self.engine.apply(before.clone(), action, **kw)
        except RuleNotResolved as exc:
            raise ManualError(SERVER_SEMANTICS_UNRESOLVED, str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise ManualError(classify_rejection(str(exc)), str(exc)) from exc

        entry = self._make_entry(len(self._actions) + 1, before, res, action)
        self._states.append(res.state)
        self._actions.append(action)
        self._kwargs.append(dict(kw))
        self.log.append(entry)
        self._redo.clear()
        return entry

    def _make_entry(self, index: int, before: GameState, res: ApplyResult,
                    action: Action) -> LogEntry:
        after = res.state
        b = res.breakdown
        # PATROL is global like END_DAY and CLAIM_WEEKLY: the game picks the
        # tiles, no team walks anywhere, and pinning it to a team would put a
        # team's Action count into the log beside an action that never touched it.
        team_id = (None if action.kind in (ActionKind.END_DAY, ActionKind.CLAIM_WEEKLY,
                                           ActionKind.PATROL)
                   else action.team_id)
        before_teams = {t.team_id for t in before.teams}
        spawned = [t for t in after.teams if t.team_id not in before_teams]
        added = tuple(sorted(set(after.occupied_tiles) - set(before.occupied_tiles)))
        traded = sorted(set(after.traded_merchants) - set(before.traded_merchants))
        return LogEntry(
            index=index, day=before.day, action=action, label=describe(self.engine, action),
            exp_before=before.exp, exp_after=after.exp,
            exp_source=attribute_exp(self.engine, action,
                                     action.target_tile_id if action.target_tile_id
                                     else _position(before, team_id)),
            exp_base=(b.base_exp if b and b.base_exp else None),
            exp_war_merit_bonus=(b.war_merit_bonus_exp
                                 if b and b.war_merit_bonus_exp else None),
            food_before=before.food, food_after=after.food,
            action_before=_actions_of(before, team_id),
            action_after=_actions_of(after, team_id),
            conquest_before=before.conquest_points, conquest_after=after.conquest_points,
            scrolls_before=before.teleport_scrolls, scrolls_after=after.teleport_scrolls,
            weekly_claimed_before=before.weekly_claimed_total,
            weekly_claimed_after=after.weekly_claimed_total,
            weekly_pool_after=tuple(after.weekly_pool),
            level_before=before.level, level_after=after.level,
            team_id=team_id, position_before=_position(before, team_id),
            position_after=_position(after, team_id),
            occupied_added=added,
            accessory_added=tuple(t for t in added if t in self.accessory_tiles),
            merchant_traded=(traded[0] if traded else None),
            buff_counts_after=tuple(
                (bf.kind, bf.remaining)
                for t in after.teams for bf in t.strategic_buffs if bf.remaining > 0),
            buff_counts_before=tuple(
                (bf.kind, bf.remaining)
                for t in before.teams for bf in t.strategic_buffs if bf.remaining > 0),
            team_unlocked=((spawned[0].team_id, spawned[0].tile_id) if spawned else None),
            events=tuple(res.events),
            unknown_ids=tuple(g.unknown_id for g in res.gaps),
            free_patrol_before=before.daily_patrol_flags,
            free_patrol_after=after.daily_patrol_flags,
            patrol_flags_before=before.patrol_flags,
            patrol_flags_after=after.patrol_flags,
            # asked of the engine on the PRE-action state, which is the state
            # the engine itself chose from -- not reconstructed from the reward
            patrol_tiles=(tuple((t.tile_id, t.level or 0)
                                for t in self.engine.patrol_candidates(before))
                          if action.kind is ActionKind.PATROL else ()))

    # -------------------------------------------------------- undo / redo
    def undo(self) -> Action | None:
        """Drop the last action and restore the WHOLE prior state.

        The previous `GameState` is kept, not reconstructed: reversing an action
        field by field would be a second, unverified implementation of every
        transition, and the first buff or level-crossing it got wrong would
        poison the rest of the session silently.
        """
        if not self._actions:
            return None
        action = self._actions.pop()
        kw = self._kwargs.pop()
        self._states.pop()
        self.log.pop()
        self._redo.append((action, kw))
        return action

    def redo(self) -> LogEntry | None:
        if not self._redo:
            return None
        action, kw = self._redo.pop()
        redo_stack = list(self._redo)
        entry = self.execute(action, **kw)
        self._redo = redo_stack          # `execute` clears it; a redo must not
        return entry

    def reset(self) -> None:
        self._states = [self.initial.clone()]
        self._actions.clear()
        self._kwargs.clear()
        self.log.clear()
        self._redo.clear()

    def state_at(self, index: int) -> GameState:
        """State after `index` actions. 0 is the initial state."""
        return self._states[index]

    # ---------------------------------------------------------- EXP audit
    def exp_breakdown(self) -> dict[str, int]:
        """Rank EXP by source, summed from the committed log.

        Every entry is attributed from facts the engine reported, so the parts
        always add up to the whole -- asserted by `exp_breakdown_is_complete`.
        """
        out: dict[str, int] = {}
        for entry in self.log:
            if entry.exp_delta:
                out[entry.exp_source] = out.get(entry.exp_source, 0) + entry.exp_delta
        return out

    @property
    def weekly_exp(self) -> int:
        return self.state.weekly_claimed_total

    @property
    def non_weekly_exp(self) -> int:
        return self.state.exp - self.state.weekly_claimed_total

    @property
    def war_merit_bonus_exp(self) -> int:
        """How much of the total came from the 战勋 multiplier, as reported."""
        return sum(e.exp_war_merit_bonus or 0 for e in self.log)

    def exp_breakdown_is_complete(self) -> bool:
        return sum(self.exp_breakdown().values()) == self.state.exp - self.initial.exp

    # -------------------------------------------------------- checkpoints
    def snapshot(self) -> dict[str, Any]:
        """What the simulator holds right now, in checkpoint field names."""
        s = self.state
        team = s.team(s.current_team_id)
        return {
            "rank_exp": s.exp, "food": s.food, "level": s.level,
            "action": team.action_times, "position": team.tile_id,
            "conquest_points": s.conquest_points,
            "flying_remaining": s.teleport_scrolls,
            "weekly_claimed": s.weekly_claimed_total,
            "free_patrol": s.daily_patrol_flags,
            "patrol_flags": s.patrol_flags,
            "day": s.day, "occupied": len(s.occupied_tiles),
            "accessories": len(s.occupied_tiles & self.accessory_tiles),
            "gold_boxes": len(s.traded_merchants),
        }

    def add_checkpoint(self, label: str, observed: dict[str, Any], *,
                       note: str = "", video_timestamp: str = "") -> ValidationCheckpoint:
        """Record what the video showed here, beside what we computed.

        The simulated side is captured automatically and cannot be typed in.
        """
        cp = ValidationCheckpoint(
            label=label, day=self.state.day, step_index=self.step_count,
            observed={k: v for k, v in observed.items() if v is not None},
            simulated=self.snapshot(), note=note, video_timestamp=video_timestamp)
        self.checkpoints.append(cp)
        return cp

    def first_divergence(self) -> ValidationCheckpoint | None:
        """The earliest checkpoint that disagrees with the video.

        Ordered by when it was taken, not by when it was entered, so adding a
        Day-1 checkpoint after a Day-5 one still reports the Day-1 one first --
        the whole value of this is knowing where the model FIRST parted company
        with reality.
        """
        ordered = sorted(self.checkpoints, key=lambda c: (c.day, c.step_index))
        for cp in ordered:
            if cp.mismatches:
                return cp
        return None

    def divergence_report(self) -> str:
        if not self.checkpoints:
            return "尚未记录验证检查点。"
        lines = []
        for cp in sorted(self.checkpoints, key=lambda c: (c.day, c.step_index)):
            mark = "MATCH" if cp.matched else "MISMATCH"
            detail = ""
            if cp.mismatches:
                label, obs, sim, delta, _ = cp.mismatches[0]
                detail = f"  {label}: {delta:+} (video {obs}, sim {sim})" if isinstance(
                    delta, int) else f"  {label}: video {obs}, sim {sim}"
            lines.append(f"Day{cp.day} step {cp.step_index} {cp.label}: {mark}{detail}")
        first = self.first_divergence()
        lines.append("")
        if first is None:
            lines.append("FIRST OBSERVED DIVERGENCE: none — every checkpoint matches.")
        else:
            label, obs, sim, delta, _ = first.mismatches[0]
            where = f"Day{first.day}"
            if first.video_timestamp:
                where += f" / video {first.video_timestamp}"
            lines.append(f"FIRST OBSERVED DIVERGENCE:\n  {where}\n"
                         f"  {label}: expected {obs}, simulator {sim}")
        return "\n".join(lines)

    def target_comparison(self) -> str | None:
        """Display only. The target never touches a transition or a reward."""
        if self.observed_target_exp is None:
            return None
        diff = self.state.exp - self.observed_target_exp
        return (f"Simulator current EXP: {self.state.exp}\n"
                f"Observed target:       {self.observed_target_exp}\n"
                f"Difference:            {diff:+d}")

    # ------------------------------------------------------ day summaries
    def action_restore_rows(self, preview: Preview | None = None):
        """Per-team Action carry-over across the next 05:00.

        Returns `(team_index, before, after, note)`, one row per team SLOT --
        locked ones included, because "T3 LOCKED" is information a validator
        needs and a missing row is not.

        Read as a **difference between the two states the engine produced**, not
        recomputed. `preview_end_day` runs the real `end_day` on a clone, so
        these rows are the transition, and the numbers a person confirms in the
        dialog are by construction the numbers the commit will produce. Writing
        `before + 6` here would be a second implementation of the rule living in
        the presentation layer -- violating single-source-of-truth rules.
        """
        preview = preview or self.preview_end_day()
        before, after = preview.before, preview.after
        cap = self.engine.data.season["max_action_storage"]
        gain = self.engine.data.season["daily_action_recovery"]
        rows = []
        for index in range(self.engine.data.teams["max_teams"]):
            try:
                was = before.team(index).action_times
            except KeyError:
                rows.append((index, None, None, "LOCKED"))
                continue
            now = after.team(index).action_times
            # "the cap bit" read off the two states: sitting at the cap having
            # gained less than a full grant. Deliberately not `was + gain > cap`
            # -- that would be the rule itself, restated where it must not live.
            note = f"上限 {cap}" if now == cap and now - was < gain else ""
            rows.append((index, was, now, note))
        return rows

    def action_restore_text(self, preview: Preview | None = None) -> str:
        """The carry-over rows as the block shown before and after END_DAY."""
        gain = self.engine.data.season["daily_action_recovery"]
        lines = []
        for index, was, now, note in self.action_restore_rows(preview):
            if was is None:
                lines.append(f"  T{index + 1} 行动次数    未解锁")
            else:
                lines.append(f"  T{index + 1} 行动次数    {was} + {gain} -> {now}"
                             + (f"（{note}）" if note else ""))
        return "\n".join(lines)

    def log_by_day(self, *, newest_first: bool = True, include_day: int | None = None):
        """The committed log grouped into days, for DISPLAY.

        Returns `[(day, [entry, ...]), ...]`. With `newest_first` the day GROUPS
        come back in descending order; the entries inside each group are always
        ascending, because within a day the order actions happened in is the
        information.

        This is a **view** over `self.log`. It copies; it never reorders the
        stored list. The action trace, the export, the replay, save/load, the
        first-divergence walk and every sequence number all keep reading the log
        in the order the actions were executed -- reversing that array to make a
        panel read nicely would break replay, which is the one thing the whole
        harness rests on.
        """
        groups: dict[int, list] = {}
        for entry in self.log:
            groups.setdefault(entry.day, []).append(entry)
        if include_day is not None:
            # The day just opened by an END_DAY has no actions in it yet. It
            # still gets a header, at the top, so "which day am I on" is answered
            # by the panel rather than inferred from the absence of one.
            groups.setdefault(include_day, [])
        order = sorted(groups, reverse=newest_first)
        return [(day, groups[day]) for day in order]

    def current_state_text(self) -> str:
        """The compact CURRENT state, for the pinned block at the top of 手动.

        Every value is read straight off `self.state` and `self.snapshot()` --
        the same snapshot the validation checkpoints compare against -- so the
        pinned block and the day summary below it cannot drift apart. The UI
        formats this string and computes nothing (single-source-of-truth presentation policy).
        """
        st = self.state
        snap = self.snapshot()
        rows = [
            f"DAY {st.day}   {st.day_phase.value}   Lv{st.level}",
            f"令状经验 {st.exp}   周任务 {self.weekly_exp} / 地图 {self.non_weekly_exp}",
            f"粮草 {st.food}   征服积分 {st.conquest_points}   飞雷神 {st.teleport_scrolls}",
            f"已占领 {snap['occupied']}   饰品 {snap['accessories']}/12   "
            f"金箱子 {snap['gold_boxes']}   巡逻令旗 {st.daily_patrol_flags}",
            f"周任务剩余 {list(st.weekly_pool) or '无'}",
        ]
        for team in st.teams:
            mark = "▶" if team.team_id == st.current_team_id else " "
            buffs = "，".join(f"{b.kind}{b.remaining}" for b in team.strategic_buffs
                              if b.remaining > 0) or "无"
            rows.append(f"{mark}T{team.team_id + 1} @{team.tile_id}  "
                        f"行动 {team.action_times}  增益 {buffs}")
        rows.append(f"步数 {self.step_count}"
                    + ("  可撤销" if self.can_undo else "")
                    + ("  可重做" if self.can_redo else ""))
        return "\n".join(rows)

    def day_summary(self, day: int | None = None) -> str:
        s = self.state
        day = s.day if day is None else day
        acc = sorted(s.occupied_tiles & self.accessory_tiles)
        lines = [
            f"DAY {day}",
            f"  Rank EXP          {s.exp}",
            f"    Weekly EXP      {self.weekly_exp}",
            f"    Non-Weekly EXP  {self.non_weekly_exp}",
        ]
        for source, amount in sorted(self.exp_breakdown().items(), key=lambda kv: -kv[1]):
            lines.append(f"      {EXP_SOURCE_CN.get(source, source):<10s} {amount}")
        lines += [
            f"  Level             {s.level}",
            f"  Tiles occupied    {len(s.occupied_tiles)}",
            f"  Accessories       {len(acc)} / 12  {acc}",
            f"  Gold boxes        {len(s.traded_merchants)}",
            f"  Bosses            {len(s.defeated_bosses)}",
            f"  Training cleared  {len(s.training_first_cleared)}",
            f"  Food remaining    {s.food}",
            f"  Conquest Points   {s.conquest_points}",
            f"  Flying remaining  {s.teleport_scrolls}",
            f"  Weekly pool left  {list(s.weekly_pool) or '无'}",
        ]
        for t in s.teams:
            mark = "*" if t.team_id == s.current_team_id else " "
            buffs = "，".join(f"{b.kind}{b.remaining}" for b in t.strategic_buffs
                             if b.remaining > 0) or "无"
            lines.append(f"  {mark}T{t.team_id + 1} @{t.tile_id} 行动{t.action_times} "
                         f"{'已解锁' if t.unlocked else '未解锁'} 增益 {buffs}")
        return "\n".join(lines)

    def validation_summary(self, *, horizon_day: int = 7) -> str:
        """The end-of-run comparison, for the day the validation targets.

        Deliberately a *summary*, not a verdict: it prints what the model
        computed, what the recording said, and where the two first parted
        company. It never adjusts anything to close the gap.
        """
        lines = [f"DAY {self.state.day} VALIDATION SUMMARY", "=" * 34,
                 self.day_summary()]
        if self.checkpoints:
            lines += ["", self.divergence_report()]
        else:
            lines += ["", "尚未记录任何检查点，无法与视频对照。"]
        target = self.target_comparison()
        if target:
            lines += ["", target,
                      "（仅显示：该目标不参与任何转移或奖励计算）"]
        if self.state.day < horizon_day:
            lines += ["", f"注意：当前才第 {self.state.day} 天，"
                          f"尚未到达第 {horizon_day} 天。"]
        return "\n".join(lines)

    # ------------------------------------------------------------ export
    def action_trace_text(self) -> str:
        """The route, in the readable form `docs/UP_VIDEO_ROUTE` accepts back."""
        lines: list[str] = []
        day = None
        for entry in self.log:
            if entry.day != day:
                day = entry.day
                lines.append(f"Day{day}")
            lines.append("  " + trace_line(entry.action))
        return "\n".join(lines)

    # -------------------------------------------------- readable route export
    def route_report_text(self) -> str:
        """The whole run as a person reads it: one block per step, split by day.

        Derived ENTIRELY from the committed log, which is derived entirely from
        engine results. Nothing here reconstructs a step from the final state --
        a report that worked backwards from a total could agree with itself
        while disagreeing with the route, which is the one thing a validation
        document must not do.

        Every line is a value the engine reported or a difference between two
        states it produced. A quantity that did not move is omitted rather than
        printed as 0, so what is on the page is what the action actually did.
        """
        head = [
            "S24 / Map28 manual route",
            f"Run: {self.title or '(unnamed)'}",
            f"Actions: {self.step_count}",
            f"Opening: tile {self.initial.teams[0].tile_id}, food {self.initial.food}, "
            f"day {self.initial.day}",
            f"Rules: movement={self.engine.movement_model.label}, "
            f"weekly={self.engine.weekly_plan.policy}, "
            f"buff_acquisition={self.engine.policy.buff_acquisition.value}",
            "",
            "Derived from the ACTION TRACE by replaying it through the production "
            "RulesEngine.",
            "It is a record of what a person did, NOT a solver result and NOT a "
            "claim of optimality.",
        ]
        lines = list(head)
        day = None
        for e in self.log:
            if e.day != day:
                day = e.day
                lines += ["", f"DAY {day}", "=" * 40]
            lines.append("")
            lines.append(f"{e.index:03d} {_export_verb(e)}")
            lines.extend(f"    {row}" for row in _export_rows(self, e))
        lines += ["", "=" * 40, "FINAL", "=" * 40]
        lines.extend(f"  {k:<22s} {v}" for k, v in self.snapshot().items())
        split = self.exp_breakdown()
        lines.append("")
        lines.append("  Rank EXP by source")
        for source, amount in sorted(split.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {EXP_SOURCE_CN.get(source, source):<12s} {amount}")
        if not self.exp_breakdown_is_complete():
            lines.append("    (decomposition does not sum to the total -- this is a defect)")
        return "\n".join(lines)

    def export_route(self, path: Path | str | None = None) -> Path:
        """Write `route_report_text` to disk and return where it went.

        Defaults to `simulator_runs/exports/<title>.txt`. The caller is expected
        to show the returned path: an export the user cannot find is an export
        that did not happen.
        """
        if path is None:
            name = (self.title or "manual_route").strip().replace(" ", "_")
            path = MANUAL_EXPORTS / f"{name}.txt"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.route_report_text(), encoding="utf-8")
        return path

    # ------------------------------------------------------ save and load
    def fingerprints(self) -> dict[str, str]:
        from solver.core.result import rules_fingerprint
        return rules_fingerprint(self.engine)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": ARTIFACT_KIND,
            "artifact_kind_meaning":
                "a route a PERSON played by hand to validate the rule model. Not a "
                "search result, not an optimum, and not a recommendation.",
            "title": self.title,
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "fingerprints": self.fingerprints(),
            "policies": {
                "weekly": self.engine.weekly_plan.policy,
                "movement_model": self.engine.movement_model.label,
                "swift_zero": self.engine.policy.swift_zero.value,
                "fixed_teleport": self.engine.policy.fixed_teleport.first_use.value,
            },
            "starting_scenario": {
                "starting_food": self.initial.food,
                "start_tile": self.initial.teams[0].tile_id,
                "season_id": self.initial.season_id,
                "map_id": self.initial.map_id,
                # v20: a load rebuilds the opening from `starting_food` and
                # `start_tile`, which is the whole opening for any run started
                # from the UI. A session handed a bespoke `start` state (tests,
                # scenarios) does NOT round-trip through those two fields, and
                # this digest is what says so on load instead of letting the
                # replay quietly begin somewhere else.
                "start_digest": _digest(self.initial),
            },
            "step_count": self.step_count,
            "actions": [encode_action(a) for a in self._actions],
            "action_kwargs": [dict(k) for k in self._kwargs],
            "log": [e.to_dict() for e in self.log],
            "checkpoints": [c.to_dict() for c in self.checkpoints],
            "first_divergence": (self.first_divergence().to_dict()
                                 if self.first_divergence() else None),
            "final_state": self.state.to_dict(),
            "final_snapshot": self.snapshot(),
            "exp_breakdown": self.exp_breakdown(),
            "exp_total": self.state.exp,
            "exp_weekly": self.weekly_exp,
            "exp_non_weekly": self.non_weekly_exp,
            "observed_target_exp": self.observed_target_exp,
            "observed_target_note":
                "display only. Never used by any transition or reward calculation.",
            "notes": list(self.notes),
            "action_trace": self.action_trace_text(),
        }

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path | str, engine: RulesEngine, *,
             allow_fingerprint_mismatch: bool = False) -> tuple["ManualSession", list[str]]:
        """Rebuild by REPLAYING the stored actions, never by trusting the state.

        Returns `(session, warnings)`. The stored `final_state` is written for a
        reader's benefit and is deliberately not loaded: if the rules moved under
        the route, the honest thing is to say so and re-derive, not to show a
        number the current engine no longer produces.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("schema_version") not in READABLE_SCHEMA_VERSIONS:
            raise ManualError(REJECTED_BY_RULE_ENGINE,
                              f"unsupported schema_version {raw.get('schema_version')!r}; "
                              f"this build reads {list(READABLE_SCHEMA_VERSIONS)}")
        if raw.get("artifact_kind") != ARTIFACT_KIND:
            raise ManualError(REJECTED_BY_RULE_ENGINE,
                              f"{Path(path).name} is a {raw.get('artifact_kind')!r}, not a "
                              f"{ARTIFACT_KIND}")
        warnings = fingerprint_warnings(raw, engine)
        if warnings and not allow_fingerprint_mismatch:
            raise ManualError(REJECTED_BY_RULE_ENGINE, "; ".join(warnings))

        scenario = raw.get("starting_scenario") or {}
        session = cls(engine, starting_food=scenario.get("starting_food"),
                      start_tile=scenario.get("start_tile"),
                      title=raw.get("title", ""))
        stored_start = scenario.get("start_digest")
        if stored_start is not None and stored_start != _digest(session.initial):
            warnings.append(
                "this run did not begin from the canonical Day-1 opening, and the "
                "artifact records only starting_food and start_tile: the replay "
                "starts from the canonical opening instead. Every number below is "
                "from that opening, not the one the run was played on.")
        kwargs = raw.get("action_kwargs") or [{}] * len(raw["actions"])
        for encoded, kw in zip(raw["actions"], kwargs):
            session.execute(decode_action(encoded), **kw)
        for c in raw.get("checkpoints") or []:
            cp = ValidationCheckpoint.from_dict(c)
            # the SIMULATED side is re-derived from this replay, never restored:
            # that is the whole point of replaying under current rules
            cp.simulated = session.state_snapshot_at(cp.step_index)
            session.checkpoints.append(cp)
        session.notes = list(raw.get("notes") or [])
        session.observed_target_exp = raw.get("observed_target_exp")
        stored = raw.get("exp_total")
        if stored is not None and stored != session.state.exp:
            warnings.append(
                f"replaying under the current rules reaches {session.state.exp} Rank EXP, "
                f"but this file was saved at {stored}. The replayed value is the one shown.")
        return session, warnings

    def state_snapshot_at(self, index: int) -> dict[str, Any]:
        s = self._states[min(index, len(self._states) - 1)]
        team = s.team(s.current_team_id)
        return {"rank_exp": s.exp, "food": s.food, "level": s.level,
                "action": team.action_times, "position": team.tile_id,
                "conquest_points": s.conquest_points,
                "flying_remaining": s.teleport_scrolls,
                "weekly_claimed": s.weekly_claimed_total,
                "free_patrol": s.daily_patrol_flags,
                "patrol_flags": s.patrol_flags, "day": s.day,
                "occupied": len(s.occupied_tiles),
                "accessories": len(s.occupied_tiles & self.accessory_tiles),
                "gold_boxes": len(s.traded_merchants)}


def _digest(state: GameState) -> str:
    """The engine-side state hash, imported lazily to keep the import graph flat."""
    from solver.core.result import state_digest
    return state_digest(state)


def _export_verb(e: LogEntry) -> str:
    """`OCCUPY T1 3511` -- the action, in the route format's own vocabulary."""
    kind = e.action.kind.value
    if kind in ("END_DAY", "PATROL"):
        return kind
    if kind == "CLAIM_WEEKLY":
        return f"CLAIM_WEEKLY {e.action.amount}"
    bits = [kind, f"T{(e.team_id or 0) + 1}"]
    if e.position_before is not None and e.position_before != e.position_after:
        bits.append(f"{e.position_before} -> {e.position_after}")
    elif e.action.target_tile_id is not None:
        bits.append(str(e.action.target_tile_id))
    if e.action.family is not None:
        bits.append(f"[{e.action.family.value}]")
    return " ".join(bits)


def _export_rows(session: "ManualSession", e: LogEntry) -> list[str]:
    """Every delta this step moved, and nothing it did not."""
    rows = []
    if e.exp_delta:
        rows.append(f"EXP        {e.exp_before} -> {e.exp_after} ({e.exp_delta:+d})")
        if e.exp_war_merit_bonus:
            rows.append(f"  战勋加成 base {e.exp_base} + {e.exp_war_merit_bonus}")
    if e.food_delta:
        rows.append(f"Food       {e.food_before} -> {e.food_after} ({e.food_delta:+d})")
    if (e.action_before is not None and e.action_after is not None
            and e.action_before != e.action_after):
        rows.append(f"Action     {e.action_before} -> {e.action_after} "
                    f"({e.action_after - e.action_before:+d})")
    if e.conquest_after != e.conquest_before:
        rows.append(f"征服积分   {e.conquest_before} -> {e.conquest_after} "
                    f"({e.conquest_after - e.conquest_before:+d})")
    if e.weekly_claimed_after != e.weekly_claimed_before:
        rows.append(f"Weekly EXP {e.weekly_claimed_before} -> {e.weekly_claimed_after}"
                    f"   pool left {list(e.weekly_pool_after) or '-'}")
    if e.scrolls_after != e.scrolls_before:
        rows.append(f"飞雷神     {e.scrolls_before} -> {e.scrolls_after}   [FLYING]")
    if e.level_after != e.level_before:
        rows.append(f"Level      {e.level_before} -> {e.level_after}")
    for kind, before, after in e.buff_changes():
        tag = "BUFF GAINED" if before is None else "BUFF"
        rows.append(f"{kind:<8s}   {before if before is not None else '-'} -> {after}"
                    f"   [{tag}]")
    if e.free_patrol_after != e.free_patrol_before:
        rows.append(f"巡逻令旗   {e.free_patrol_before} -> {e.free_patrol_after}")
    if e.patrol_tiles:
        rows.append(f"[PATROL] {len(e.patrol_tiles)} grids: "
                    + ", ".join(f"{t}(Lv{lv})" for t, lv in e.patrol_tiles))
    if e.merchant_traded is not None:
        rows.append(f"[MERCHANT] gold box at {e.merchant_traded}")
    if e.accessory_added:
        rows.append(f"[ACCESSORY] {list(e.accessory_added)}")
    for tid in e.occupied_added:
        tile = session.engine.data.tiles.get(tid)
        if tile is None:
            continue
        if tile.type == 304:
            rows.append(f"[TOWER] {tid} 瞭望塔 Lv{tile.level}")
        elif tile.type == 202:
            rows.append(f"[BOSS] {tid}")
        elif tile.type == 305:
            rows.append(f"[TELEPORT] {tid}")
        elif tile.type == 901:
            rows.append(f"[TRAINING] {tid}")
        elif tile.type not in (201, 302):
            rows.append(f"[SPECIAL] {tid} {tile.type_name_cn}")
    if e.team_unlocked:
        rows.append(f"[TEAM UNLOCK] T{e.team_unlocked[0] + 1} spawns at {e.team_unlocked[1]}")
    if e.action.kind is ActionKind.END_DAY:
        rows.append("[END DAY] -> 05:00")
    if e.unknown_ids:
        rows.append(f"[CONDITIONAL] depends on {list(e.unknown_ids)}")
    return rows or ["(no state change recorded)"]


def fingerprint_warnings(raw: dict[str, Any], engine: RulesEngine) -> list[str]:
    """Every stored fingerprint that no longer matches this build."""
    from solver.core.result import rules_fingerprint
    now = rules_fingerprint(engine)
    stored = raw.get("fingerprints") or {}
    out = []
    if stored.get("canonical_sha256") != now["canonical_sha256"]:
        out.append("the canonical data layer has changed since this run was saved")
    if stored.get("rules_sha256") != now["rules_sha256"]:
        out.append("the rule policies differ from the ones this run was played under")
    policies = raw.get("policies") or {}
    if policies.get("weekly") not in (None, engine.weekly_plan.policy):
        out.append(f"this run used the {policies['weekly']} weekly policy, this build "
                   f"uses {engine.weekly_plan.policy}")
    return out


# ------------------------------------------------------------ description
def describe(engine: RulesEngine, action: Action) -> str:
    """A human label for one action, in the game's own terms."""
    kind = action.kind
    if kind is ActionKind.END_DAY:
        return "结束当天（05:00）"
    if kind is ActionKind.CLAIM_WEEKLY:
        return f"领取周任务 +{action.amount}"
    if kind is ActionKind.SELECT_TEAM:
        return f"切换到 T{action.team_id + 1}"
    if kind is ActionKind.PATROL:
        return "巡逻（消耗 1 令旗，获得征服积分）"
    tile = engine.data.tiles.get(action.target_tile_id or 0)
    name = tile.type_name_cn if tile else ""
    where = f"{action.target_tile_id}" if action.target_tile_id else ""
    if kind is ActionKind.OCCUPY:
        return f"占领 {where} {name}".rstrip()
    if kind is ActionKind.TRADE:
        return f"远征商人交易 {where}"
    if kind is ActionKind.TRAIN:
        return f"历练之地 {where}"
    if kind is ActionKind.TELEPORT:
        return f"固定传送 -> {where}"
    if kind is ActionKind.SCROLL_TELEPORT:
        return f"飞雷神 -> {where}"
    if kind is ActionKind.MOVE:
        return f"移动 -> {where}"
    return f"{kind.value} {where}".strip()


def trace_line(action: Action) -> str:
    """One line of the exportable action trace. See `docs/UP_VIDEO_ROUTE.md`."""
    parts = [action.kind.value]
    if action.kind is ActionKind.CLAIM_WEEKLY:
        parts.append(str(action.amount))
        return " ".join(parts)
    if action.kind is ActionKind.END_DAY:
        return "END_DAY"
    if action.kind is ActionKind.PATROL:
        # no team and no target: the game chooses the tiles, so there is nothing
        # for the route file to name
        return "PATROL"
    parts.append(f"T{action.team_id}")
    if action.target_tile_id is not None:
        parts.append(str(action.target_tile_id))
    if action.family is not None:
        parts.append(action.family.value)
    return " ".join(parts)


def _actions_of(state: GameState, team_id: int | None) -> int | None:
    if team_id is None:
        return None
    try:
        return state.team(team_id).action_times
    except KeyError:
        return None


def _position(state: GameState, team_id: int | None) -> int | None:
    if team_id is None:
        return None
    try:
        return state.team(team_id).tile_id
    except KeyError:
        return None


# --------------------------------------------------------------- offers
@dataclass(frozen=True)
class TileOffer:
    """One action the user could try on a tile, with its preview attached.

    Both legal and illegal offers are returned. That is deliberate: the user is
    here to find out where our model disagrees with a video, and an action that
    silently does not appear teaches them nothing. An illegal offer carries the
    reason code and the engine's own message.
    """
    action: Action
    label: str
    preview: Preview
    #: MOVE-family offers carry which family produced the cost
    family: MovementFamily | None = None
    #: extra lines the ENGINE produced for this offer (patrol's swept tiles, the
    #: open questions canonical/patrol.json still marks UNKNOWN). Strings only:
    #: nothing here is computed by the UI, and nothing here is a transition.
    detail: tuple[str, ...] = ()
    #: why this offer is listed under 其他可用方式 rather than as the primary one,
    #: or "" when it IS the primary. Set by `tile_offers` after it can see every
    #: offer for the destination -- one offer alone cannot know it is second best.
    alternative_reason: str = ""

    @property
    def is_alternative(self) -> bool:
        return bool(self.alternative_reason)

    @property
    def legal(self) -> bool:
        return self.preview.legal

    @property
    def reason(self) -> str:
        return self.preview.reason

    @property
    def reason_cn(self) -> str:
        return self.preview.reason_cn

    @property
    def consumes_scarce(self) -> str:
        """A one-time season resource this offer would spend, or "".

        Shown loudly because the cheapest offer by Food is often the Flying
        Raijin scroll: it costs 0 Food and one of at most three scrolls in the
        whole season. Someone following a video must not spend one by reaching
        for the top of a list that happened to be sorted by price.
        """
        p = self.preview
        if p.legal and p.scroll_delta < 0:
            return "飞雷神卷轴"
        if p.legal and p.conquest_delta < 0:
            return "征服积分"
        if self.family is MovementFamily.FIXED_TELEPORT:
            return "固定传送首次激活"
        return ""

    def summary(self) -> str:
        """The preview block shown before Execute."""
        p = self.preview
        if not p.legal:
            return f"{self.label}\n不可执行：{p.reason_cn}\n引擎说明：{p.message}"
        rows = [self.label]
        if p.move_food:
            rows.append(f"  移动粮草   {p.move_food}")
        if p.challenge_food:
            rows.append(f"  挑战粮草   {p.challenge_food}")
        if p.food_delta:
            rows.append(f"  粮草       {p.before.food} -> {p.after.food} ({p.food_delta:+d})")
        if p.action_delta:
            rows.append(f"  行动       {p.action_delta:+d}")
        if p.exp_delta:
            rows.append(f"  令状经验   {p.before.exp} -> {p.after.exp} ({p.exp_delta:+d})")
        b = p.result.breakdown if p.result else None
        if b is not None and b.war_merit_bonus_exp:
            rows.append(f"    其中战勋 基础 {b.base_exp} + 战勋 {b.war_merit_bonus_exp}")
        if p.conquest_delta:
            rows.append(f"  征服积分   {p.before.conquest_points} -> "
                        f"{p.after.conquest_points} ({p.conquest_delta:+d})")
        if p.free_patrol_delta:
            rows.append(f"  每日巡逻令旗 {p.before.daily_patrol_flags} -> "
                        f"{p.after.daily_patrol_flags}")
        if p.patrol_flag_delta:
            rows.append(f"  普通巡逻令旗 {p.before.patrol_flags} -> "
                        f"{p.after.patrol_flags}")
        if p.scroll_delta:
            rows.append(f"  飞雷神     {p.before.teleport_scrolls} -> "
                        f"{p.after.teleport_scrolls}")
        if p.occupied_added:
            rows.append(f"  新占领     {list(p.occupied_added)}")
        if p.unknown_ids:
            rows.append(f"  依赖未封板规则 {list(p.unknown_ids)}  [CONDITIONAL]")
        if self.consumes_scarce:
            rows.append(f"  ⚠ 消耗稀缺资源：{self.consumes_scarce}")
        if self.alternative_reason:
            rows.append(f"  ↳ 其他可用方式：{self.alternative_reason}")
        rows.extend(f"  {line}" for line in self.detail)
        return "\n".join(rows)


def _movement_offer(session: "ManualSession", team, offer) -> TileOffer:
    """One `MovementOffer` as a `TileOffer`, aimed at the ENGINE's destination.

    The single place a movement action is constructed, because the destination
    has to come from `offer.dest_tile_id` and never from whichever tile the user
    happened to click. v23 fixed exactly that confusion: a fixed teleport was
    built as `Action(TELEPORT, team, <selected tile>)`, so standing on the
    endpoint 1619 and selecting it offered "固定传送 -> 1619" -- a move to where
    the team already was. The engine refused it correctly, naming 3446 as the one
    legal target, which is how we know the rules layer was right and the offer
    layer was wrong.
    """
    kind = _MOVEMENT_KIND.get(offer.family, ActionKind.MOVE)
    dest = offer.dest_tile_id
    action = Action(kind, team.team_id, dest, family=offer.family)
    label = f"{offer.family.value} -> {dest}"
    if offer.legality is Legality.UNKNOWN:
        # v19 semantics, preserved: a 固定传送 is OFFERED with `allow_gaps` and
        # flagged CONDITIONAL rather than hidden or refused. Its pair is
        # canonical -- only the first-activation side effects are unresolved --
        # so the engine can step the position across it while settling no Food,
        # no Action, no EXP and no buff decrement, and the dependency travels on
        # the log entry.
        #
        # Deliberately NOT extended to any other family. Where the unresolved
        # part is the COST -- an unpriced 跳格子 -- stepping over it would hand
        # out free movement, so those stay refused with their reason shown.
        if offer.family is MovementFamily.FIXED_TELEPORT:
            return TileOffer(action, label,
                             session.preview(action, allow_gaps=True),
                             family=offer.family)
        return TileOffer(
            action, label,
            Preview(action=action, legal=False,
                    reason=SERVER_SEMANTICS_UNRESOLVED,
                    message=f"{offer.family.value} 的成本或合法性尚未封板"
                            f"（{', '.join(offer.unknown_ids) or offer.confidence}）",
                    unknown_ids=offer.unknown_ids),
            family=offer.family)
    return TileOffer(action, label, session.preview(action), family=offer.family)


def _ranked(offers):
    """Ordinary movement first, scarce-resource families last -- NOT cheapest
    first. Flying Raijin costs 0 Food and would otherwise head the list."""
    return sorted(offers, key=lambda o: (_FAMILY_RANK.get(o.family, 9),
                                         o.food_delta is None, o.food_delta or 0))


def _resolve_same_target(offers: list) -> list:
    """Order competing ways to reach ONE destination, and say which is primary.

    The user selects a tile and the list auto-selects its first row, so whatever
    is first is what gets executed by someone following a video at speed. That
    makes the order a correctness question, not a cosmetic one.

    Two tiers, in this order:

    1. **ORDINARY** -- 逐格扩张 and 己方领地内移动. Fully priced, spending only
       Food, resting on no unresolved rule. Among these the cheapest in Food
       wins, so the direct one-step expansion beats a longer walk to the same
       frontier tile.
    2. **SPECIAL** -- 跳格子, 固定传送, 飞雷神. Demoted whenever ANY ordinary
       family can reach the destination.

    Cost does not decide the tier, and it must not: a 跳格子 to an adjacent tile
    is cheaper in Food than walking there, and it is still not the ordinary way
    to go. What it saves in Food it borrows from two open server questions.

    Nothing is hidden or made illegal. Every offer stays in the list, priced,
    with `alternative_reason` saying why it is not the primary one -- so a person
    who *wants* to spend a scroll still can, deliberately.
    """
    # Work in SPEND, not delta: `food_delta` is negative when Food is paid, and
    # comparing negatives is exactly how the first version of this got the
    # cheaper path backwards.
    def spend(offer) -> int:
        return -offer.preview.food_delta

    legal_ordinary = [o for o in offers
                      if o.legal and o.family in ORDINARY_FAMILIES]
    cheapest = min((spend(o) for o in legal_ordinary), default=None)
    out = []
    for offer in offers:
        reason = ""
        if legal_ordinary and offer.family not in ORDINARY_FAMILIES:
            reason = "普通扩张已可到达；此方式依赖稀缺资源或未封板规则"
        elif (offer.legal and offer.family in ORDINARY_FAMILIES
              and cheapest is not None and spend(offer) > cheapest):
            reason = f"同为普通移动，但多花 {spend(offer) - cheapest} 粮草"
        out.append(replace(offer, alternative_reason=reason) if reason else offer)
    return sorted(out, key=lambda o: (o.is_alternative,
                                      _FAMILY_RANK.get(o.family, 9)))


def tile_offers(session: "ManualSession", tile_id: int, *,
                team_id: int | None = None) -> list[TileOffer]:
    """Everything the selected team could try on `tile_id`, legal or not.

    Movement offers come from `RulesEngine.movement_offers`, so each family is
    kept separate with its own cost and legality -- a 跳格子 can never be served
    by an own-territory walk, and 跳过战斗 never appears as movement at all
    because it is not a movement family.
    """
    engine, state = session.engine, session.state
    team = state.team(state.current_team_id if team_id is None else team_id)
    out: list[TileOffer] = []

    if tile_id != team.tile_id:
        offers = [o for o in engine.movement_offers(state, team)
                  if o.dest_tile_id == tile_id]
        # An owned ORDINARY Lv1-Lv6 tile is not something the live client offers
        # as a destination, so it is not offered here either.  Presentation
        # only: `is_reentry_destination` is deliberately not applied inside the
        # movement model, because v14 37.B closed the ENGINE rule the other way
        # (RuleConfig 270 prices the step, and the client confirms it).  The two
        # readings are both recorded; see that function's docstring.
        if not is_reentry_destination(tile_id, occupied=state.occupied_tiles,
                                      tile_type=lambda t: (
                                          engine.data.tiles[t].type
                                          if t in engine.data.tiles else None)):
            offers = []
        seen: set[MovementFamily] = set()
        for offer in _ranked(offers):
            if offer.family in seen or offer.legality is Legality.ILLEGAL:
                continue
            seen.add(offer.family)
            out.append(_movement_offer(session, team, offer))
        # v24: decide which of the competing families is the PRIMARY one, now
        # that every offer for this destination exists and their real costs are
        # known. One offer on its own cannot tell that it is second best.
        out = _resolve_same_target(out)
        if not out:
            action = Action(ActionKind.MOVE, team.team_id, tile_id)
            out.append(TileOffer(
                action, f"移动 -> {tile_id}",
                Preview(action=action, legal=False, reason=NOT_REACHABLE,
                        message=f"当前移动模型 {engine.movement_model.label} 下，"
                                f"T{team.team_id + 1}@{team.tile_id} 到 {tile_id} "
                                "没有任何可用的移动方式")))
    else:
        # Standing on it. Two different things live here and they must not be
        # confused:
        #
        #   * the tile's OWN interactions -- occupy it, trade with it, train on
        #     it. These act on the tile underfoot, so the action's target IS the
        #     selected tile.
        #   * movement that DEPARTS from it. A fixed teleport is the only one:
        #     both endpoints of a pair are real tiles, so a team can be standing
        #     on one and want to leave for the other. Its target is the OTHER
        #     endpoint, and asking the engine is the only way to know which.
        #
        # v23: these used to share one loop that stamped `target_tile_id =
        # tile_id` on everything, which turned a departure into a self-move.
        tile = engine.data.tiles.get(tile_id)
        kinds: list[ActionKind] = []
        if tile is not None:
            if tile.type == 302:
                kinds.append(ActionKind.TRADE)
            elif tile.type == 901:
                # 历练之地 is re-challengeable, so TRAIN stays offered whether or
                # not the tile is owned; the repeat simply pays no Rank EXP.
                kinds.append(ActionKind.TRAIN)
            elif tile_id not in state.occupied_tiles:
                kinds.append(ActionKind.OCCUPY)
            # else: already owned, so there is nothing to occupy.  This used to
            # be an unconditional `else`, which put a redundant "占领 1619 传送点"
            # on an activated endpoint AND -- because the list auto-selects its
            # first row -- made it the DEFAULT, ahead of the departure the
            # player actually wants.  Dropping it leaves the 固定传送 hop
            # leading, with no pair named anywhere.
        for kind in kinds:
            action = Action(kind, team.team_id, tile_id)
            out.append(TileOffer(action, describe(engine, action),
                                 session.preview(action)))
        # Departures. Taken from `movement_offers` -- the same production helper
        # the "somewhere else" branch uses -- so the destination, the legality
        # and the unresolved-rule ids all come from the engine. The UI does not
        # look up the pair itself, and therefore cannot get the direction wrong.
        seen_here: set[MovementFamily] = set()
        for offer in _ranked(o for o in engine.movement_offers(state, team)
                             if o.dest_tile_id != tile_id
                             and o.legality is not Legality.ILLEGAL
                             and o.family is MovementFamily.FIXED_TELEPORT):
            if offer.family in seen_here:
                continue
            seen_here.add(offer.family)
            out.append(_movement_offer(session, team, offer))
    return out


#: Display order within a tier.  v24 put CONTINUOUS_EXPANSION first: it had been
#: second, behind OWN_TERRITORY_MOVE, and since the list auto-selects its first
#: row the DEFAULT action for a frontier tile was whichever detour through owned
#: ground happened to exist. On the user's real Day-7 state that meant 4543 was
#: offered as a 60-Food two-step walk (4544 -> 4444 -> 4543) instead of the
#: 50-Food single step the tile is actually adjacent for.
_FAMILY_RANK = {
    MovementFamily.CONTINUOUS_EXPANSION: 0,
    MovementFamily.OWN_TERRITORY_MOVE: 1,
    MovementFamily.FIXED_TELEPORT: 2,
    MovementFamily.FLYING_RAIJIN: 3,
}

#: ORDINARY movement: fully priced in Food, spends nothing the season cannot
#: replace, and rests on no unresolved server semantics.
#:
#: The distinction is not about cost. 固定传送 has an unresolved first
#: activation, and 飞雷神 burns one of at most three scrolls in the whole season.
#:
#: Note (2026-11-27): cross-unoccupied 跳格子 (GRID_JUMP) was 100% disproved by
#: live server queries and permanently removed.
#:
#: So when an ordinary family can reach a destination, the special ones are
#: demoted to alternatives. They stay visible, priced and one click away -- this
#: is an ORDERING rule, not a legality rule, and it changes nothing in the engine.
ORDINARY_FAMILIES = frozenset({
    MovementFamily.CONTINUOUS_EXPANSION,
    MovementFamily.OWN_TERRITORY_MOVE,
})

_MOVEMENT_KIND = {
    MovementFamily.FLYING_RAIJIN: ActionKind.SCROLL_TELEPORT,
    MovementFamily.FIXED_TELEPORT: ActionKind.TELEPORT,
}


def weekly_offers(session: "ManualSession") -> list[TileOffer]:
    """One offer per DISTINCT claimable atomic reward item.

    Never a "claim 300" button: 300 is a subset sum, not a reward, and offering
    it would hide the atomicity the weekly model exists to preserve. Under
    GUARANTEED the pool is [100, 100, 100, 200], so this yields a 200 offer and
    a 100 offer -- claim the 100 three times to reach 300.
    """
    out = []
    for amount in distinct_claimable(session.state.weekly_pool):
        action = Action(ActionKind.CLAIM_WEEKLY, amount=amount)
        out.append(TileOffer(action, f"领取周任务 +{amount}",
                             session.preview(action, amount=amount)))
    return out


def patrol_offers(session: "ManualSession") -> list[TileOffer]:
    """The 巡逻 offer, always exactly one, legal or refused with the reason.

    Patrol carries **no target**: canonical/patrol.json says the game sweeps
    "the highest-level occupied tiles, up to patrolGridCount", so there is
    nothing for a person to pick and nothing for this function to choose. What
    it does instead is *show* the choice the engine already made, by asking the
    engine — `patrol_candidates` on the live state — so the user following a
    video can see which tiles are about to be counted and at what level.

    Always returned even when it is refused. A validator who cannot patrol needs
    to be told whether the flag is gone or the tiles are, not handed an empty
    list.
    """
    engine, state = session.engine, session.state
    action = Action(ActionKind.PATROL)
    tiles = engine.patrol_candidates(state)
    detail: list[str] = []
    if tiles:
        detail.append(
            f"巡逻地块 {len(tiles)}/{engine.patrol_grid_count(state)}（令状 {state.level} 级）：")
        for t in tiles:
            detail.append(f"  {t.tile_id} Lv{t.level} "
                          f"+{engine.patrol_points_for_tile_level(t.level)} 征服积分")
    detail.extend(f"未封板：{u}" for u in engine.patrol_unresolved())
    label = f"巡逻 {len(tiles)} 格" if tiles else "巡逻"
    return [TileOffer(action, label, session.preview(action), detail=tuple(detail))]


def team_offers(session: "ManualSession") -> list[TileOffer]:
    """Switching the selected team. Locked teams are shown, and refused."""
    out = []
    for t in session.state.teams:
        if t.team_id == session.state.current_team_id:
            continue
        action = Action(ActionKind.SELECT_TEAM, t.team_id)
        if not t.unlocked:
            out.append(TileOffer(action, f"切换到 T{t.team_id + 1}",
                                 Preview(action=action, legal=False, reason=TEAM_LOCKED,
                                         message=f"T{t.team_id + 1} 尚未解锁")))
            continue
        out.append(TileOffer(action, f"切换到 T{t.team_id + 1}", session.preview(action)))
    return out


def legal_targets(session: "ManualSession", *, team_id: int | None = None) -> dict[int, str]:
    """Reachable destinations for the selected team -> a legality tag.

    `LEGAL` or `CONDITIONAL`. Nothing is marked legal on the strength of a rule
    the evidence has not closed: an offer whose family is `Legality.UNKNOWN`
    comes back CONDITIONAL, which is what the map paints in a different colour.
    """
    state = session.state
    team = state.team(state.current_team_id if team_id is None else team_id)
    out: dict[int, str] = {}
    for offer in session.engine.movement_offers(state, team):
        if offer.legality is Legality.ILLEGAL:
            continue
        tag = "LEGAL" if offer.legality is Legality.LEGAL else "CONDITIONAL"
        if out.get(offer.dest_tile_id) != "LEGAL":
            out[offer.dest_tile_id] = tag
    return out
