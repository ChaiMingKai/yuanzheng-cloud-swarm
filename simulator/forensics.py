"""Read-only Day-by-Day forensics for replay-verified solver routes.

This module derives presentation statistics only from stored ReplayStep fields.
It owns no game rules and never executes search or mutates a GameState.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from simulator.theme import ACTION_CN


def _get(obj, name, default=None):
    return getattr(obj, name, default)


def _delta(value: int) -> str:
    return f"{int(value):+d}"


def _ratio(food_used: int, exp_delta: int) -> str:
    if exp_delta <= 0:
        return "—"
    return f"{food_used / exp_delta:.2f}"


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
    exp_delta: int = 0
    weekly_exp_delta: int = 0
    non_weekly_exp_delta: int = 0
    exp_base: int = 0
    war_merit_bonus: int = 0
    exp_sources: Mapping[str, int] = field(default_factory=dict)
    jump_count: int = 0
    jump_distance: int = 0
    movement_steps: int = 0
    movement_food: int = 0
    challenge_food: int = 0
    food_used: int = 0
    food_gained: int = 0
    cp_earned: int = 0
    cp_spent: int = 0
    occupied_added: int = 0
    gold_gained: int = 0
    accessory_gained: int = 0
    fixed_teleports: int = 0
    flying_uses: int = 0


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


def _new_daily_acc() -> dict:
    return {
        "exp_delta": 0,
        "weekly_exp_delta": 0,
        "non_weekly_exp_delta": 0,
        "exp_base": 0,
        "war_merit_bonus": 0,
        "exp_sources": {},
        "jump_count": 0,
        "jump_distance": 0,
        "movement_steps": 0,
        "movement_food": 0,
        "challenge_food": 0,
        "food_used": 0,
        "food_gained": 0,
        "cp_earned": 0,
        "cp_spent": 0,
        "occupied_added": 0,
        "gold_gained": 0,
        "accessory_gained": 0,
        "fixed_teleports": 0,
        "flying_uses": 0,
    }


def route_stats(result) -> RouteStats:
    """Aggregate overall and per-Day statistics from a stored action trace."""
    steps = tuple(result.steps)
    final = steps[-1] if steps else None

    movement_food = 0
    challenge_food = 0
    food_used = 0
    food_gained = 0
    jump_count = 0
    cp_earned = 0
    cp_spent = 0
    fixed_teleports = 0
    flying_uses = 0

    daily_acc: dict[int, dict] = {}
    daily_final: dict[int, object] = {}
    previous_gold = 0
    previous_accessory = 0

    for step in steps:
        day = int(_get(step, "day", 0) or 0)
        acc = daily_acc.setdefault(day, _new_daily_acc())
        daily_final[day] = step

        kind = str(_get(step, "action_kind", "") or "")
        exp_delta = int(_get(step, "exp_delta", 0) or 0)
        acc["exp_delta"] += exp_delta
        if kind == "CLAIM_WEEKLY":
            acc["weekly_exp_delta"] += exp_delta
        else:
            acc["non_weekly_exp_delta"] += exp_delta
        acc["exp_base"] += int(_get(step, "exp_base", exp_delta) or 0)
        acc["war_merit_bonus"] += int(_get(step, "exp_war_merit_bonus", 0) or 0)
        if exp_delta:
            sources = acc["exp_sources"]
            sources[kind] = sources.get(kind, 0) + exp_delta

        move_steps = int(_get(step, "movement_steps", 0) or 0)
        acc["movement_steps"] += move_steps
        is_jump = kind == "JUMP" or _get(step, "movement_family") == "GRID_JUMP"
        if is_jump:
            jump_count += 1
            acc["jump_count"] += 1
            acc["jump_distance"] += move_steps

        move_food = int(_get(step, "move_food", 0) or 0)
        challenge = int(_get(step, "challenge_food", 0) or 0)
        movement_food += move_food
        challenge_food += challenge
        acc["movement_food"] += move_food
        acc["challenge_food"] += challenge

        food_before = _get(step, "food_before")
        food_after = _get(step, "food_after")
        if food_before is not None and food_after is not None:
            food_delta = int(food_after) - int(food_before)
            if food_delta < 0:
                spent = -food_delta
                food_used += spent
                acc["food_used"] += spent
            elif food_delta > 0:
                food_gained += food_delta
                acc["food_gained"] += food_delta

        cp_before = int(_get(step, "conquest_points_before", 0) or 0)
        cp_after = int(_get(step, "conquest_points_after", 0) or 0)
        cp_delta = cp_after - cp_before
        if cp_delta > 0:
            cp_earned += cp_delta
            acc["cp_earned"] += cp_delta
        elif cp_delta < 0:
            spent = -cp_delta
            cp_spent += spent
            acc["cp_spent"] += spent

        acc["occupied_added"] += len(tuple(_get(step, "occupied_added", ()) or ()))

        gold_after = int(_get(step, "gold_box_count_after", previous_gold) or 0)
        if gold_after > previous_gold:
            acc["gold_gained"] += gold_after - previous_gold
        previous_gold = gold_after

        accessory_after = int(_get(step, "accessory_count_after", previous_accessory) or 0)
        if accessory_after > previous_accessory:
            acc["accessory_gained"] += accessory_after - previous_accessory
        previous_accessory = accessory_after

        if _get(step, "fixed_teleport_used", False):
            fixed_teleports += 1
            acc["fixed_teleports"] += 1
        if _get(step, "flying_used", False):
            flying_uses += 1
            acc["flying_uses"] += 1

    daily: dict[int, DailyRouteStats] = {}
    for day, step in daily_final.items():
        acc = daily_acc[day]
        daily[day] = DailyRouteStats(
            day=day,
            exp=int(_get(step, "exp_after", 0) or 0),
            food=int(_get(step, "food_after", 0) or 0),
            cp=int(_get(step, "conquest_points_after", 0) or 0),
            gold=int(_get(step, "gold_box_count_after", 0) or 0),
            accessory=int(_get(step, "accessory_count_after", 0) or 0),
            occupied=int(_get(step, "occupied_after", 0) or 0),
            team_positions=tuple(tuple(x) for x in (_get(step, "team_positions_after", ()) or ())),
            exp_delta=acc["exp_delta"],
            weekly_exp_delta=acc["weekly_exp_delta"],
            non_weekly_exp_delta=acc["non_weekly_exp_delta"],
            exp_base=acc["exp_base"],
            war_merit_bonus=acc["war_merit_bonus"],
            exp_sources=dict(acc["exp_sources"]),
            jump_count=acc["jump_count"],
            jump_distance=acc["jump_distance"],
            movement_steps=acc["movement_steps"],
            movement_food=acc["movement_food"],
            challenge_food=acc["challenge_food"],
            food_used=acc["food_used"],
            food_gained=acc["food_gained"],
            cp_earned=acc["cp_earned"],
            cp_spent=acc["cp_spent"],
            occupied_added=acc["occupied_added"],
            gold_gained=acc["gold_gained"],
            accessory_gained=acc["accessory_gained"],
            fixed_teleports=acc["fixed_teleports"],
            flying_uses=acc["flying_uses"],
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
        fixed_teleports=fixed_teleports,
        flying_uses=flying_uses,
        daily=daily,
    )


def _source_text(day: DailyRouteStats) -> str:
    if not day.exp_sources:
        return "无"
    ordered = sorted(day.exp_sources.items(), key=lambda kv: (-kv[1], kv[0]))
    return " / ".join(
        f"{ACTION_CN.get(kind, kind)} {_delta(amount)}" for kind, amount in ordered)


def _detail_lines(label: str, day: DailyRouteStats) -> list[str]:
    return [
        (f"  {label} EXP {_delta(day.exp_delta)}（周任务 {_delta(day.weekly_exp_delta)} / "
         f"非周常 {_delta(day.non_weekly_exp_delta)}）  基础 {day.exp_base}  "
         f"战勋 {_delta(day.war_merit_bonus)}"),
        f"    EXP来源 {_source_text(day)}",
        (f"    跳格 {day.jump_count} 次 / {day.jump_distance} 格  "
         f"移动总格 {day.movement_steps}  移动粮草 {day.movement_food}  "
         f"挑战粮草 {day.challenge_food}"),
        (f"    粮草 消耗 {day.food_used} / 获得 {day.food_gained} / 结束 {day.food}  "
         f"粮草/非周常EXP {_ratio(day.food_used, day.non_weekly_exp_delta)}"),
        (f"    新占领 {day.occupied_added}  CP +{day.cp_earned}/-{day.cp_spent}  "
         f"金箱 +{day.gold_gained}  饰品 +{day.accessory_gained}  "
         f"固定传送 {day.fixed_teleports}  飞雷神 {day.flying_uses}"),
        f"    结束队伍位置 {list(day.team_positions)}",
    ]


def compare_route_stats_text(name_a: str, a: RouteStats, name_b: str, b: RouteStats) -> str:
    """Human-readable A/B comparison; all deltas are B minus A."""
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

    days = sorted(set(a.daily) | set(b.daily))
    lines += ["", "逐日（累计状态）",
              f"{'Day':>3} {'A EXP':>8} {'B EXP':>8} {'ΔEXP':>8} "
              f"{'A Food':>8} {'B Food':>8} {'ΔFood':>8} {'A CP':>7} {'B CP':>7}"]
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

    lines += ["", "每日详细分析（当日增量）"]
    for day in days:
        lines.append(f"Day {day}")
        da, db = a.daily.get(day), b.daily.get(day)
        if da is not None:
            lines.extend(_detail_lines("A", da))
        else:
            lines.append("  A 无该日数据")
        if db is not None:
            lines.extend(_detail_lines("B", db))
        else:
            lines.append("  B 无该日数据")
        if da is not None and db is not None:
            lines.append(
                f"  Δ(B-A) EXP {_delta(db.exp_delta - da.exp_delta)}  "
                f"粮草消耗 {_delta(db.food_used - da.food_used)}  "
                f"跳格次数 {_delta(db.jump_count - da.jump_count)}  "
                f"跳格距离 {_delta(db.jump_distance - da.jump_distance)}")
        lines.append("")
    return "\n".join(lines).rstrip()
