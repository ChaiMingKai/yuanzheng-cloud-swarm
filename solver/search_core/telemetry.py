"""Structured 5-item loss-audit telemetry and Markdown leaderboard rendering (Layer 2).

Computes self-diagnosable route metrics purely from sealed rules & `SeasonModel`,
without needing any reference human route.
"""
from __future__ import annotations

from typing import Any, Sequence

from solver.bounds import admissible_upper_bound
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, replay_route_lines
from solver.model import RouteCandidate, SeasonModel
from solver.search_core.operators import route_topology_fingerprint


def compute_global_admissible_ub(model: SeasonModel, budget: SearchBudget | None = None) -> int:
    """Compute provably lossless global upper bound for `model`."""
    eff_b = budget or SearchBudget.preset("ci", cp_workers=1)
    ub = admissible_upper_bound(FastSim(model), eff_b)
    if model.purchase_exp > 0:
        sim_b = FastSim(model)
        if sim_b.buy_level(0, model.purchase_exp):
            ub = max(ub, admissible_upper_bound(sim_b, eff_b))
    return int(ub)


def _split_source_tag(tag: str) -> tuple[str, str]:
    t = (tag or "unknown").strip()
    if t.startswith("prior:"):
        parts = t.split(":")
        prior_name = parts[1] if len(parts) > 1 else t
        return prior_name, "prior_init"
    if t.startswith("seed:"):
        return t, "warm_start"
    return "mixed", t


def build_route_telemetry(
    model: SeasonModel,
    cand: RouteCandidate,
    *,
    admissible_ub: int | None = None,
    budget: SearchBudget | None = None,
    milestones: Sequence[dict[str, Any]] | None = None,
    source_prior: str | None = None,
    source_operator: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured JSON telemetry with self-diagnosable 5-item loss audit."""
    ub = int(admissible_ub) if admissible_ub is not None else compute_global_admissible_ub(model, budget)

    # Replay cleanly to compute exact rollover food & total food spent
    sim = FastSim(model)
    rollover_food = 0
    t_map = model.tile_to_idx
    tp_map = model.data.teleport_map
    from solver.fast_sim import _split_day_chunks

    for header_day, actions in _split_day_chunks(cand.lines):
        if header_day is not None and sim.day != header_day:
            break
        prev: dict[str, Any] | None = None
        for act in actions:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "END_DAY":
                f_before = sim.food
                sim.end_day()
                if not sim.season_over:
                    rollover_food += max(0, sim.food - f_before)
            elif cmd == "BUY_LEVEL":
                sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                sim.patrol()
            elif cmd == "MOVE":
                di = t_map.get(target)
                if di is not None:
                    sim.step_walk(tid, di, family=act["family"])
            elif cmd == "TELEPORT":
                sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target)
                if di is not None:
                    sim.step_scroll(tid, di)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map:
                    prev = act
                    continue
                di = t_map.get(target)
                if di is not None and not (cmd == "TRAIN" and (sim.trained_mask & (1 << di))):
                    sim.resolve_current_tile(tid)
            prev = act

    total_food_in = model.starting_food + rollover_food + sim.camp_food_gained
    total_food_spent = max(1, total_food_in - sim.food)
    avg_exp_per_food = round(float(sim.pure_exp) / float(total_food_spent), 4)
    inferred_prior, inferred_op = _split_source_tag(cand.tag)
    fp = route_topology_fingerprint(model, cand)

    payload: dict[str, Any] = {
        "season_id": model.season_id,
        "map_id": model.map_id,
        "purchase_exp": model.purchase_exp,
        "start_tile": model.start_tile,
        "starting_food": model.starting_food,
        "playable_days": model.season_days,
        "pure_exp": int(sim.pure_exp),
        "admissible_ub": int(ub),
        "gap_to_ub": int(ub - sim.pure_exp),
        "food_left": int(sim.food),
        "total_otm": int(sim.total_otm),
        "occupied_count": int(sim.occupied_count),
        "bagua_day": sim.bagua_day,
        "camp_food": int(sim.camp_food_gained),
        "war_merit_bonus": int(sim.war_merit_bonus),
        "rollover_food": int(rollover_food),
        "total_food_spent": int(total_food_spent),
        "avg_exp_per_food": avg_exp_per_food,
        "source_prior": source_prior or inferred_prior,
        "source_operator": source_operator or inferred_op,
        "tag": cand.tag,
        "topology_fingerprint": fp.to_dict(),
        "milestones": list(milestones or ()),
    }
    if extra:
        payload.update(extra)
    return payload


def render_leaderboard_markdown(
    title: str,
    entries: Sequence[dict[str, Any]],
    *,
    milestones: Sequence[dict[str, Any]] | None = None,
    notes: Sequence[str] | None = None,
) -> str:
    """Render a concise GitHub-Flavored Markdown leaderboard and 5-item loss audit table."""
    lines: list[str] = [f"# {title}", ""]
    if notes:
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")

    lines.append("## Top Structurally Diverse Peaks & 5-Item Loss Audit")
    lines.append("")
    lines.append(
        "| Rank | PureEXP | Admissible UB | Gap | Food Left | OTM | Occupied | Bagua Day | Camp Food | WM Bonus | EXP/Food | Source Prior / Op |"
    )
    lines.append(
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |"
    )
    for rank, e in enumerate(entries, 1):
        bg = f"D{e['bagua_day']}" if e.get("bagua_day") is not None else "None"
        src = f"`{e.get('source_prior', '-')}` / `{e.get('source_operator', e.get('tag', '-'))}`"
        lines.append(
            f"| {rank} | **{e['pure_exp']:,}** | {e['admissible_ub']:,} | {e['gap_to_ub']:,} | "
            f"{e['food_left']} | {e['total_otm']:,} | {e['occupied_count']} | {bg} | "
            f"{e['camp_food']:,} | {e['war_merit_bonus']:,} | {e['avg_exp_per_food']:.4f} | {src} |"
        )
    lines.append("")

    if milestones:
        lines.append("## Discovery Timeline (Milestones)")
        lines.append("")
        lines.append("| Elapsed (s) | PureEXP | Food Left | OTM | Event / Tag |")
        lines.append("| ---: | ---: | ---: | ---: | :--- |")
        for ms in milestones[:30]:
            lines.append(
                f"| {float(ms.get('elapsed_s', 0.0)):.2f} | **{int(ms.get('pure_exp', 0)):,}** | "
                f"{int(ms.get('food_left', 0))} | {int(ms.get('total_otm', 0)):,} | `{ms.get('tag', '-')}` |"
            )
        lines.append("")

    return "\n".join(lines)


__all__ = [
    "build_route_telemetry",
    "compute_global_admissible_ub",
    "render_leaderboard_markdown",
]
