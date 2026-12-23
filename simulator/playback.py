"""Playback navigation and presentation helpers for stored solver results.

`RoutePlayback` owns only the current replay index.  The formatting/statistics
helpers below are equally read-only: they consume replay-verified `ReplayStep`
rows and never invoke search or mutate game state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from solver.core.result import ReplayStep, SolverResult


ACTION_CN = {
    "MOVE": "移动",
    "JUMP": "跳格子",
    "OCCUPY": "挑战 / 占领",
    "TRADE": "远征商人交易",
    "TRAIN": "历练之地",
    "TELEPORT": "固定传送",
    "SCROLL_TELEPORT": "飞雷神",
    "CLAIM_WEEKLY": "领取周任务",
    "END_DAY": "结束当天（05:00）",
    "SELECT_TEAM": "切换队伍",
    "PATROL": "巡逻",
}


@dataclass
class RoutePlayback:
    """An index over `[start_state, *after_each_step]`, plus play/pause."""
    result: SolverResult
    states: Sequence[object]
    index: int = 0
    playing: bool = False
    _digest_at_load: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if len(self.states) != len(self.result.steps) + 1:
            raise ValueError(
                f"{len(self.states)} replayed states for {len(self.result.steps)} steps; "
                "expected one more state than steps")
        self._digest_at_load = self.result.final_state_digest

    @property
    def step_count(self) -> int:
        return len(self.result.steps)

    @property
    def at_start(self) -> bool:
        return self.index <= 0

    @property
    def at_end(self) -> bool:
        return self.index >= self.step_count

    def goto(self, index: int) -> int:
        self.index = max(0, min(int(index), self.step_count))
        return self.index

    def next(self) -> int:
        return self.goto(self.index + 1)

    def previous(self) -> int:
        return self.goto(self.index - 1)

    def reset(self) -> int:
        self.playing = False
        return self.goto(0)

    def seek(self, value) -> int:
        try:
            return self.goto(int(float(value)))
        except (TypeError, ValueError):
            return self.index

    def play(self) -> None:
        if self.at_end:
            self.goto(0)
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def tick(self) -> bool:
        """Advance one step. Returns False when playback has finished."""
        if not self.playing:
            return False
        if self.at_end:
            self.playing = False
            return False
        self.next()
        if self.at_end:
            self.playing = False
        return True

    def state(self):
        return self.states[self.index]

    def current_step(self) -> ReplayStep | None:
        """The step that PRODUCED the current state, or None at index 0."""
        if self.index <= 0:
            return None
        return self.result.steps[self.index - 1]

    def progress_text(self) -> str:
        return f"步骤 {self.index} / {self.step_count}"

    def unchanged(self) -> bool:
        return self.result.final_state_digest == self._digest_at_load


# ---------------------------------------------------------------- formatting

def _get(obj, name, default=None):
    return getattr(obj, name, default)


def _signed(value: int) -> str:
    return f"{int(value):+d}"


def _team_text(step) -> str:
    tid = _get(step, "team_id")
    return f"T{tid + 1}" if tid is not None else "—"


def _tile_text(step) -> str:
    src, dst = _get(step, "source_tile"), _get(step, "target_tile")
    if src is None and dst is None:
        return "—"
    return f"{src} → {dst}"


def route_current_step_text(result, index: int) -> str:
    """Detailed, self-contained text for the pinned current-step box."""
    total = len(result.steps)
    index = max(0, min(int(index), total))
    if index == 0:
        return f"当前步骤  0 / {total}\n初始状态：尚未执行任何动作。"

    step = result.steps[index - 1]
    action = ACTION_CN.get(_get(step, "action_kind", ""), _get(step, "action_kind", ""))
    fam = _get(step, "movement_family")
    lines = [
        f"当前步骤  {index} / {total}  ·  Day {_get(step, 'day', '—')}",
        f"动作      {action}" + (f"（{fam}）" if fam else "")
        + f" [{_get(step, 'action_kind', '')}]",
        f"队伍      {_team_text(step)}",
        f"地块      {_tile_text(step)}",
    ]
    path = tuple(_get(step, "movement_path", ()) or ())
    if path:
        lines.append("移动路径  " + " → ".join(map(str, path))
                     + f"（{_get(step, 'movement_steps', max(0, len(path) - 1))} 格）")
    if _get(step, "move_food") is not None:
        lines.append(f"移动粮草  {_get(step, 'move_food')}")
    if _get(step, "challenge_food") is not None:
        lines.append(f"挑战粮草  {_get(step, 'challenge_food')}")
    lines.append(
        f"粮草      {_get(step, 'food_before', 0)} "
        f"{_signed(_get(step, 'food_delta', 0))} → {_get(step, 'food_after', 0)}")
    if _get(step, "action_before") is not None:
        waived = "（迅疾免除）" if _get(step, "action_waived_by_swift", False) else ""
        lines.append(
            f"行动次数  {_get(step, 'action_before')} -{_get(step, 'action_spent', 0)} "
            f"→ {_get(step, 'action_after')}{waived}")
    lines.append(
        f"经验      {_get(step, 'exp_before', 0)} "
        f"{_signed(_get(step, 'exp_delta', 0))} → {_get(step, 'exp_after', 0)}")
    cp_before = _get(step, "conquest_points_before")
    cp_after = _get(step, "conquest_points_after")
    if cp_before is not None and cp_after is not None and cp_before != cp_after:
        lines.append(f"征服积分  {cp_before} {_signed(cp_after - cp_before)} → {cp_after}")
    occupied_added = tuple(_get(step, "occupied_added", ()) or ())
    lines.append(
        f"已占领    {_get(step, 'occupied_before', 0)} → {_get(step, 'occupied_after', 0)}"
        + (f"（新增 {list(occupied_added)}）" if occupied_added else ""))
    if _get(step, "fixed_teleport_used", False):
        lines.append(f"固定传送  激活组 {_get(step, 'teleport_group_activated', '—')}")
    if _get(step, "flying_used", False):
        lines.append(
            f"飞雷神    卷轴 {_get(step, 'teleport_scrolls_before', '—')} → "
            f"{_get(step, 'teleport_scrolls_after', '—')}")
    if _get(step, "merchant_tile") is not None:
        lines.append(f"商人/金箱 地块 {_get(step, 'merchant_tile')} · 累计 {_get(step, 'gold_box_count_after', 0)}")
    if _get(step, "accessory_tiles_taken", ()):
        lines.append(f"饰品地块  {list(_get(step, 'accessory_tiles_taken'))}")
    for event in tuple(_get(step, "events", ()) or ()):
        lines.append(f"· {event}")
    return "\n".join(lines)


def _log_line(step, ordinal: int) -> str:
    action = ACTION_CN.get(_get(step, "action_kind", ""), _get(step, "action_kind", ""))
    bits = [f"#{ordinal:03d}", _team_text(step), action]
    if _get(step, "source_tile") is not None or _get(step, "target_tile") is not None:
        bits.append(_tile_text(step).replace(" ", ""))
    if _get(step, "move_food") is not None:
        bits.append(f"移动粮{_get(step, 'move_food')}")
    if _get(step, "challenge_food") is not None:
        bits.append(f"挑战粮{_get(step, 'challenge_food')}")
    if _get(step, "food_before") is not None and _get(step, "food_after") is not None:
        bits.append(f"Food {_get(step, 'food_before')}→{_get(step, 'food_after')}")
    if _get(step, "exp_before") is not None and _get(step, "exp_after") is not None:
        bits.append(
            f"EXP {_get(step, 'exp_before')}{_signed(_get(step, 'exp_delta', 0))}"
            f"→{_get(step, 'exp_after')}")
    cp_before, cp_after = _get(step, "conquest_points_before"), _get(step, "conquest_points_after")
    if cp_before is not None and cp_after is not None and cp_before != cp_after:
        bits.append(f"CP {cp_before}{_signed(cp_after - cp_before)}→{cp_after}")
    if _get(step, "fixed_teleport_used", False):
        bits.append("固定传送")
    if _get(step, "flying_used", False):
        bits.append("飞雷神")
    return "  ".join(bits)


def route_log_text(result, upto_index: int) -> str:
    """Executed replay steps grouped like the manual log.

    Newest Day is first; within a Day, actions stay chronological. This mirrors
    the manual simulator's log policy while the pinned box separately keeps the
    exact current step visible at all times.
    """
    upto = max(0, min(int(upto_index), len(result.steps)))
    if upto == 0:
        return "回放日志\n尚未执行任何动作。"
    groups: dict[int, list[tuple[int, object]]] = {}
    for ordinal, step in enumerate(result.steps[:upto], 1):
        groups.setdefault(int(_get(step, "day", 0)), []).append((ordinal, step))
    lines = ["回放日志"]
    for day in sorted(groups, reverse=True):
        lines.append(f"Day {day}")
        for ordinal, step in groups[day]:
            lines.append("  " + _log_line(step, ordinal))
            for event in tuple(_get(step, "events", ()) or ()):
                lines.append(f"      · {event}")
        lines.append("")
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------- statistics
@dataclass(frozen=True)
class DailyRouteStats:
    day: int
    exp: int
    food: int
    cp: int
    gold: int
    accessory: int
    occupied: int
    team_positions: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class RouteStats:
    final_exp: int
    weekly_exp: int
    non_weekly_exp: int
    total_steps: int
    jump_count: int
    movement_food: int
    challenge_food: int
    food_used: int
    food_gained: int
    final_food: int
    cp_earned: int
    cp_spent: int
    final_cp: int
    occupied_tiles: int
    gold_boxes: int
    accessories: int
    fixed_teleports: int
    flying_uses: int
    daily: Mapping[int, DailyRouteStats]


def route_stats(result) -> RouteStats:
    """Aggregate a replay-verified result without inventing any game rule."""
    steps = tuple(result.steps)
    final = steps[-1] if steps else None
    movement_food = sum(int(_get(s, "move_food", 0) or 0) for s in steps)
    challenge_food = sum(int(_get(s, "challenge_food", 0) or 0) for s in steps)
    food_used = 0
    food_gained = 0
    for s in steps:
        before = _get(s, "food_before")
        after = _get(s, "food_after")
        if before is None or after is None:
            continue
        delta = int(after) - int(before)
        if delta < 0:
            food_used += -delta
        elif delta > 0:
            food_gained += delta
    jump_count = sum(
        1 for s in steps
        if _get(s, "action_kind") == "JUMP" or _get(s, "movement_family") == "GRID_JUMP")
    cp_earned = 0
    cp_spent = 0
    daily: dict[int, DailyRouteStats] = {}
    for s in steps:
        before = int(_get(s, "conquest_points_before", 0) or 0)
        after = int(_get(s, "conquest_points_after", 0) or 0)
        delta = after - before
        if delta > 0:
            cp_earned += delta
        elif delta < 0:
            cp_spent += -delta
        day = int(_get(s, "day", 0) or 0)
        daily[day] = DailyRouteStats(
            day=day,
            exp=int(_get(s, "exp_after", 0) or 0),
            food=int(_get(s, "food_after", 0) or 0),
            cp=after,
            gold=int(_get(s, "gold_box_count_after", 0) or 0),
            accessory=int(_get(s, "accessory_count_after", 0) or 0),
            occupied=int(_get(s, "occupied_after", 0) or 0),
            team_positions=tuple(tuple(x) for x in (_get(s, "team_positions_after", ()) or ())),
        )
    starting_food = int(_get(result, "starting_food", 0) or 0)
    final_food = int(_get(final, "food_after", starting_food) if final is not None else starting_food)
    final_cp = int(_get(final, "conquest_points_after", 0) if final is not None else 0)
    occupied = int(_get(final, "occupied_after", 0) if final is not None else 0)
    return RouteStats(
        final_exp=int(_get(result, "best_rank_exp", _get(final, "exp_after", 0)) or 0),
        weekly_exp=int(_get(result, "weekly_exp", 0) or 0),
        non_weekly_exp=int(_get(result, "non_weekly_exp", 0) or 0),
        total_steps=len(steps),
        jump_count=jump_count,
        movement_food=movement_food,
        challenge_food=challenge_food,
        food_used=food_used,
        food_gained=food_gained,
        final_food=final_food,
        cp_earned=cp_earned,
        cp_spent=cp_spent,
        final_cp=final_cp,
        occupied_tiles=occupied,
        gold_boxes=int(_get(result, "gold_box_metric", _get(final, "gold_box_count_after", 0)) or 0),
        accessories=int(_get(result, "accessory_metric", _get(final, "accessory_count_after", 0)) or 0),
        fixed_teleports=sum(1 for s in steps if _get(s, "fixed_teleport_used", False)),
        flying_uses=sum(1 for s in steps if _get(s, "flying_used", False)),
        daily=daily,
    )


def _delta(value: int) -> str:
    return f"{value:+d}"


def compare_route_stats_text(name_a: str, a: RouteStats, name_b: str, b: RouteStats) -> str:
    """Human-readable A/B table; delta is always B minus A."""
    lines = ["路线比较", f"A  {name_a}", f"B  {name_b}", "", "总览（Δ = B - A）"]
    rows = (
        ("最终经验", a.final_exp, b.final_exp),
        ("周任务经验", a.weekly_exp, b.weekly_exp),
        ("非周常经验", a.non_weekly_exp, b.non_weekly_exp),
        ("总步骤", a.total_steps, b.total_steps),
        ("跳格次数", a.jump_count, b.jump_count),
        ("移动粮草", a.movement_food, b.movement_food),
        ("挑战粮草", a.challenge_food, b.challenge_food),
        ("总粮草消耗", a.food_used, b.food_used),
        ("粮草获得", a.food_gained, b.food_gained),
        ("最终粮草", a.final_food, b.final_food),
        ("征服积分获得", a.cp_earned, b.cp_earned),
        ("征服积分消费", a.cp_spent, b.cp_spent),
        ("最终征服积分", a.final_cp, b.final_cp),
        ("最终占领格数", a.occupied_tiles, b.occupied_tiles),
        ("金箱子", a.gold_boxes, b.gold_boxes),
        ("饰品地块", a.accessories, b.accessories),
        ("固定传送次数", a.fixed_teleports, b.fixed_teleports),
        ("飞雷神次数", a.flying_uses, b.flying_uses),
    )
    lines.append(f"{'指标':<16} {'A':>9} {'B':>9} {'Δ':>9}")
    for label, va, vb in rows:
        lines.append(f"{label:<16} {va:>9} {vb:>9} {_delta(vb - va):>9}")

    lines += ["", "逐日（累计状态）",
              f"{'Day':>3} {'A EXP':>8} {'B EXP':>8} {'ΔEXP':>8} "
              f"{'A Food':>8} {'B Food':>8} {'ΔFood':>8} {'A CP':>7} {'B CP':>7}"]
    days = sorted(set(a.daily) | set(b.daily))
    for day in days:
        da, db = a.daily.get(day), b.daily.get(day)
        aexp, bexp = (da.exp if da else 0), (db.exp if db else 0)
        afood, bfood = (da.food if da else 0), (db.food if db else 0)
        acp, bcp = (da.cp if da else 0), (db.cp if db else 0)
        lines.append(
            f"{day:>3} {aexp:>8} {bexp:>8} {_delta(bexp - aexp):>8} "
            f"{afood:>8} {bfood:>8} {_delta(bfood - afood):>8} {acp:>7} {bcp:>7}")
        if da or db:
            apos = da.team_positions if da else ()
            bpos = db.team_positions if db else ()
            if apos != bpos:
                lines.append(f"    队伍位置 A {list(apos)}  |  B {list(bpos)}")
    return "\n".join(lines)


# Enriched Day-by-Day forensics (direct exports, no runtime monkey-patching).
from simulator.forensics import (  # noqa: E402, F401
    DailyRouteStats,
    RouteStats,
    compare_route_stats_text,
    route_stats,
)
