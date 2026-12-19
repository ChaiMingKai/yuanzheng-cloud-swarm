"""Map-agnostic zero-seed bridge exposing verified components of the existing solver.

Provides clean, reusable adapters for Wave 2 breakthrough engines without modifying
`rules_engine/`, `canonical/`, or legacy solver modules:
  1. OR-Tools `_deps` path bootstrap (`ensure_ortools_path`, `ortools_available`).
  2. Core session/map factories (`make_map_model`, `make_session`, `replay_lines`).
  3. Collision-free full-v4 state-key deduplication (`v4_state_key`, `v4_state_sha256`,
     `dedup_v4_states`, `dominates_v4_same_topology`, `select_diverse_macros_v4`),
     eliminating the lossy macro-key collision documented in `d0_short_s25/REPORT.md`.
  4. Capture-aware food projection (`projected_food_accurate`) for low-level (Lv1)
     accounts prior to reaching the top daily-food level tier.
  5. Verified Stage 1 / Stage 2 / Stage 3 / Adaptive / Circuit component adapters
     (`finish_sweep`, `refit_sweep`, `splice_regions`, `rethread_and_harvest`,
     `execute_live_coupled_wm_harvest`, `optimize_tail`, `fourth_circuit`, etc.).
  6. Composable end-to-end Wave 2 wrappers (`finish_from_prefix`,
     `polish_complete_route`, `export_and_verify_strict`).

100% map-agnostic and strict zero-seed (zero hardcoded tile IDs or historical routes).
"""
from __future__ import annotations

import os

for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_ORTOOLS_DEPS_DIR = ROOT / "results" / "s25_fourth_alternative" / "_deps"

# Core verified solver primitives
from rules_engine import (
    Action,
    ActionKind,
    GameState,
    MovementFamily,
    POLICY_GUARANTEED,
    POLICY_OPTIMISTIC_100,
    RULES_ENGINE_SEAL_VERSION,
    RulesEngine,
)
from rules_engine.season_adapter import (
    make_season_engine,
    parse_txt_route_actions,
    verify_universal_route,
)
from solver.core.economics import daily, projected_food
from solver.core.ledger import compute_dual_ledger
from solver.core.model import (
    MapModel,
    SimSession,
    StrictZeroSeedGuard,
    make_solver_engine,
    scenario_snapshot,
    verify_solver_route,
)
from solver.core.named_moves import use_named_moves
from solver.core.scenario import Scenario

# Stage 1 (opening / progression)
from solver.opening.branch_births import gateways
from solver.opening.corridors import departures
from solver.opening.planner import OpeningConfig, build_opening, generate_openings
from solver.opening.progression import needs_progression, progress, progression_openings
from solver.opening.steiner_milp import build_steiner_prebagua, default_steiner_configs

# Stage 2 (macro / sector / camp tours / scorer)
from solver.macro.camp_tours import assignments, harvest_reserve, paired_harvest, pave
from solver.macro.dispatch import replay_prefix
from solver.macro.logistics import complete_remaining, run_macro
from solver.macro.scorer import (
    _count_camp_stages,
    _extract_entry_parts,
    _pre_wm_tower_sig,
    compute_net_positive_targets,
    score_macro_state,
)
from solver.macro.sector import (
    SectorMacroConfig,
    SectorMacroPlanner,
    execute_live_coupled_wm_harvest,
    rethread_and_harvest,
)
from solver.macro.wings import high_tiles, net_positive_high_tiles

# Stage 3 (sweep / splice / refit / polish / tail)
from solver.sweep.budget import trade_ears
from solver.sweep.corridors import smooth_trails
from solver.sweep.factor import factor_paths
from solver.sweep.global_milp import (
    coverage,
    legalize_opening,
    macro_inventory,
    mandatory_coverage_ok,
    mandatory_missing,
    ornament_coverage,
    portfolio_estimate,
    remaining_food,
)
from solver.sweep.metric import metric_trails
from solver.sweep.otm_tail import optimize_tail
from solver.sweep.polish import finish_sweep, refit_sweep
from solver.sweep.region import improve_regions
from solver.sweep.replay import polish
from solver.sweep.splice import splice_regions
from solver.sweep.stitch import balance_budget, projected_cost, replay_ordered
from solver.sweep.sweep_pricing import realized_trails

# Adaptive / floating-supply primitives
from solver.adaptive_d0.calendar import day_beam
from solver.adaptive_d0.rebuild import extract as extract_visits, play as play_visits
from solver.alternative.floating_supply import ration as ration_supply, replay_supply


def ensure_ortools_path() -> Path | None:
    """Prepend the local OR-Tools `_deps` directory to `sys.path` if present."""
    if _ORTOOLS_DEPS_DIR.is_dir():
        deps_str = str(_ORTOOLS_DEPS_DIR)
        if deps_str not in sys.path:
            sys.path.insert(0, deps_str)
        return _ORTOOLS_DEPS_DIR
    return None


def ortools_available() -> bool:
    """Return True if OR-Tools CP-SAT can be imported (after checking `_deps`)."""
    ensure_ortools_path()
    try:
        from ortools.sat.python import cp_model  # noqa: F401
        return True
    except Exception:
        return False


def make_map_model(
    season_id: int,
    purchase_exp: int = 0,
    *,
    start_grid_override: int | None = None,
    starting_food: int | None = None,
    playable_days: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
) -> MapModel:
    """Construct a map-agnostic `MapModel` from explicit scenario parameters."""
    return MapModel(
        season_id,
        purchase_exp,
        start_grid_override=start_grid_override,
        starting_food=starting_food,
        playable_days=playable_days,
        tower_buff_override=tower_buff_override,
    )


def make_session(mm: MapModel, *, named_moves: bool = False) -> SimSession:
    """Create a fresh live `SimSession` on `mm`."""
    sim = SimSession(mm)
    return use_named_moves(sim) if named_moves else sim


def replay_lines(mm: MapModel, lines: Sequence[str], *, named_moves: bool = False) -> SimSession:
    """Strictly replay action lines into a live `SimSession`."""
    base = make_session(mm, named_moves=named_moves)
    return replay_prefix(base, list(lines), named_moves=named_moves)


# ---------------------------------------------------------------------------
# Safe full-v4 state-key deduplication (fixes D32 collision in macro/scorer.py)
# ---------------------------------------------------------------------------


def _as_state(state_or_sim: GameState | SimSession) -> GameState:
    return state_or_sim.s if isinstance(state_or_sim, SimSession) else state_or_sim


def v4_state_key(
    state_or_sim: GameState | SimSession,
    *,
    include_current_team: bool = False,
) -> tuple[Any, ...]:
    """Exact, hashable v4 GameState equivalence key (excluding only `log`).

    Prevents the non-equivalent state collisions documented in `d0_short_s25/REPORT.md`
    (where `solver.macro.scorer.select_diverse_macros` merged states with identical
    occupied tiles and positions but differing food, AP, conquest points, or buffs).
    Setting `include_current_team=False` (default) treats `SELECT_TEAM` as 0-cost
    equivalent; set `True` for strict identity including active team cursor.
    """
    s = _as_state(state_or_sim)
    teams_key = tuple(
        (
            t.team_id,
            t.tile_id,
            t.action_times,
            t.camp_times,
            t.dispose_times,
            bool(t.unlocked),
            tuple(sorted(t.buff_ids)),
            tuple(
                (b.kind, b.remaining, b.tower_level, b.source_tile_id)
                for b in t.strategic_buffs
                if b.remaining > 0
            ),
        )
        for t in sorted(s.teams, key=lambda tm: tm.team_id)
    )
    return (
        s.season_id,
        s.map_id,
        s.day,
        s.day_phase.value,
        s.level,
        s.exp,
        s.purchased_exp,
        s.food,
        s.conquest_points,
        s.badge_essence,
        s.supply_coupons,
        s.teleport_scrolls,
        tuple(sorted(s.weekly_pool)),
        s.weekly_cycle,
        s.weekly_claimed_total,
        s.daily_patrol_flags,
        s.patrol_flags,
        frozenset(s.occupied_tiles),
        frozenset(s.activated_teleport_groups),
        frozenset(s.collected_badges),
        frozenset(s.defeated_bosses),
        frozenset(s.traded_merchants),
        frozenset(s.training_first_cleared),
        tuple(sorted(s.training_best_score.items())),
        teams_key,
        s.current_team_id if include_current_team else None,
    )


def v4_state_sha256(
    state_or_sim: GameState | SimSession,
    *,
    include_current_team: bool = True,
) -> str:
    """Canonical SHA-256 of the v4 GameState dict (excluding `log`), matching `d0_short_s25/verify.py`."""
    s = _as_state(state_or_sim)
    data = s.to_dict()
    data.pop("log", None)
    if not include_current_team:
        data.pop("current_team_id", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def dedup_v4_states(
    items: Iterable[Any],
    *,
    extract_sim: Callable[[Any], GameState | SimSession] = lambda x: x,
    score_fn: Callable[[Any], Any] | None = None,
    include_current_team: bool = False,
) -> list[Any]:
    """Deduplicate items strictly by exact `v4_state_key`, keeping the best item per key."""
    best_by_key: dict[tuple[Any, ...], tuple[Any, int, Any]] = {}
    for idx, item in enumerate(items):
        key = v4_state_key(extract_sim(item), include_current_team=include_current_team)
        rank = score_fn(item) if score_fn is not None else -idx
        prev = best_by_key.get(key)
        if prev is None or (rank, -idx) > (prev[0], prev[1]):
            best_by_key[key] = (rank, -idx, item)
    ordered = sorted(best_by_key.values(), key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [entry[2] for entry in ordered]


def dominates_v4_same_topology(
    a: GameState | SimSession,
    b: GameState | SimSession,
) -> bool:
    """Sound dominance check: True iff `a` provably dominates `b` on identical topology/day/buffs.

    Requires identical calendar state, occupied/progress sets, weekly pool, patrol flags,
    team unlock/positions/buffs/loadouts, and `a >= b` on every monotone scalar resource
    (`exp`, `pure_exp`, `food`, `conquest_points`, `teleport_scrolls`, per-team `action_times`).
    """
    sa = _as_state(a)
    sb = _as_state(b)
    if (
        sa.season_id != sb.season_id
        or sa.map_id != sb.map_id
        or sa.day != sb.day
        or sa.day_phase != sb.day_phase
        or sa.purchased_exp != sb.purchased_exp
        or sa.weekly_cycle != sb.weekly_cycle
        or sorted(sa.weekly_pool) != sorted(sb.weekly_pool)
        or sa.weekly_claimed_total != sb.weekly_claimed_total
        or sa.daily_patrol_flags != sb.daily_patrol_flags
        or sa.patrol_flags != sb.patrol_flags
        or sa.badge_essence != sb.badge_essence
        or sa.supply_coupons != sb.supply_coupons
        or sa.occupied_tiles != sb.occupied_tiles
        or sa.activated_teleport_groups != sb.activated_teleport_groups
        or sa.collected_badges != sb.collected_badges
        or sa.defeated_bosses != sb.defeated_bosses
        or sa.traded_merchants != sb.traded_merchants
        or sa.training_first_cleared != sb.training_first_cleared
        or sa.training_best_score != sb.training_best_score
    ):
        return False
    teams_a = sorted(sa.teams, key=lambda t: t.team_id)
    teams_b = sorted(sb.teams, key=lambda t: t.team_id)
    if len(teams_a) != len(teams_b):
        return False
    for ta, tb in zip(teams_a, teams_b):
        if (
            ta.team_id != tb.team_id
            or ta.tile_id != tb.tile_id
            or ta.unlocked != tb.unlocked
            or ta.camp_times != tb.camp_times
            or ta.dispose_times != tb.dispose_times
            or sorted(ta.buff_ids) != sorted(tb.buff_ids)
            or [
                (x.kind, x.remaining, x.tower_level, x.source_tile_id)
                for x in ta.strategic_buffs
                if x.remaining > 0
            ]
            != [
                (x.kind, x.remaining, x.tower_level, x.source_tile_id)
                for x in tb.strategic_buffs
                if x.remaining > 0
            ]
        ):
            return False
        if ta.action_times < tb.action_times:
            return False
    return (
        sa.exp >= sb.exp
        and sa.pure_exp >= sb.pure_exp
        and sa.food >= sb.food
        and sa.conquest_points >= sb.conquest_points
        and sa.teleport_scrolls >= sb.teleport_scrolls
    )


def select_diverse_macros_v4(scored_entries: Iterable[Any], keep: int = 24) -> list[Any]:
    """Safe drop-in replacement for `solver.macro.scorer.select_diverse_macros`.

    Uses exact `v4_state_key` for deduplication (fixing the D32 collision bug where
    states with different food/AP/conquest points/day were silently collapsed) while
    preserving niche-stratified topological diversity selection.
    """
    if keep <= 0:
        return []
    parsed = []
    for idx, entry in enumerate(scored_entries):
        score, sim, row, metrics = _extract_entry_parts(entry)
        if sim is not None and hasattr(sim, "s"):
            full_sig: Any = v4_state_key(sim, include_current_team=False)
            s1, s2, s3 = (
                (metrics["s1_camps"], metrics["s2_camps"], metrics["s3_camps"])
                if "s3_camps" in metrics
                else _count_camp_stages(sim)
            )
            wm_val = int(getattr(sim, "wm_gained", row.get("wm", 0)))
        else:
            full_sig = (
                row.get("opening"),
                row.get("macro"),
                row.get("refit"),
                row.get("otm"),
                row.get("camp"),
                row.get("wm"),
                row.get("day"),
                row.get("food"),
                idx,
            )
            s1 = int(metrics.get("s1_camps", 0))
            s2 = int(metrics.get("s2_camps", 0))
            s3 = int(metrics.get("s3_camps", 0))
            wm_val = int(row.get("wm", 0))
        open_raw = str(row.get("opening") or "unknown")
        pre_prefix = (open_raw.split("_end")[0].split("_matched")[0], row.get("pre_tax"), row.get("pre_otm"))
        pre_wm = _pre_wm_tower_sig(sim, row)
        camp_wm = (s1, s2, s3, round(wm_val / 30.0))
        parsed.append((score, -idx, full_sig, pre_prefix, pre_wm, camp_wm, entry))

    parsed.sort(key=lambda x: (x[0], x[1]), reverse=True)
    dedup = []
    seen_keys = set()
    for item in parsed:
        if item[2] not in seen_keys:
            seen_keys.add(item[2])
            dedup.append(item)
    if len(dedup) <= keep:
        return [x[6] for x in dedup]

    chosen_idx: list[int] = []
    chosen_set: set[int] = set()
    niche_cap = max(2, keep // 6)
    niche_counts: dict[Any, int] = defaultdict(int)

    def _pick(i: int) -> None:
        chosen_set.add(i)
        chosen_idx.append(i)
        niche_counts[(dedup[i][3], dedup[i][4])] += 1

    seen_open_niche = set()
    for i, item in enumerate(dedup):
        if len(chosen_idx) >= keep:
            break
        key = (item[4], item[3])
        if key not in seen_open_niche:
            seen_open_niche.add(key)
            _pick(i)

    seen_profile = set()
    for i, item in enumerate(dedup):
        if len(chosen_idx) >= keep:
            break
        if i in chosen_set:
            continue
        key = (item[4], item[5])
        if key not in seen_profile and niche_counts[(item[3], item[4])] < niche_cap:
            seen_profile.add(key)
            _pick(i)

    for respect_cap in (True, False):
        for i, item in enumerate(dedup):
            if len(chosen_idx) >= keep:
                break
            if i in chosen_set:
                continue
            if respect_cap and niche_counts[(item[3], item[4])] >= niche_cap:
                continue
            _pick(i)

    chosen_idx.sort(key=lambda i: (dedup[i][0], dedup[i][1]), reverse=True)
    return [dedup[i][6] for i in chosen_idx[:keep]]


# ---------------------------------------------------------------------------
# Accurate food projection & diagnostics
# ---------------------------------------------------------------------------


def projected_food_accurate(sim: SimSession, *, capture_aware: bool = True) -> int:
    """Estimate remaining food including daily-food tier step-ups from ongoing captures.

    `solver.core.economics.projected_food` ignores capture EXP when computing future
    `daily(eng, exp)`, which significantly underestimates remaining food for Lv1 0-buy
    states that have not yet reached the top daily-food tier. Once the account is at
    the top daily-food tier, this matches `projected_food` identically.
    """
    mm = sim.mm
    s = sim.s
    eng = sim.eng
    if not capture_aware:
        return projected_food(mm, s)

    max_daily = max(int(row["daily_food"]) for row in mm.d.levels["levels"])
    if daily(eng, s.exp + s.weekly_exp_remaining()) >= max_daily:
        return projected_food(mm, s)

    exp = s.exp + s.weekly_exp_remaining()
    bank = s.food
    total = s.food
    effective_ev = max(0.25, float(mm.marginal_ev_cutoff) * 1.02)
    recovery = int(mm.d.season["daily_action_recovery"])
    avg_tile_cost = 140
    for day in range(s.day, eng.season_days):
        row = mm.d.level_row(eng.level_for_exp(exp))
        n_teams = int(row.get("team_count", 1))
        spend = min(bank, n_teams * recovery * avg_tile_cost)
        bank -= spend
        exp += int(spend * effective_ev)
        grant = daily(eng, exp)
        bank += grant
        total += grant
        if eng.calendar.cycle_of(day + 1) != eng.calendar.cycle_of(day):
            exp += eng.weekly_plan.total
    return int(total)


def route_metrics(sim: SimSession) -> dict[str, Any]:
    """Return a clean summary dictionary of a live or finished `SimSession`."""
    mm = sim.mm
    inv = macro_inventory(sim)
    return {
        "pure_exp": int(sim.pure_exp()),
        "panel_exp": int(sim.s.exp + 100),
        "level": int(sim.s.level),
        "day": int(sim.s.day),
        "closed_days": int(sim.s.day - 1),
        "season_over": bool(sim.eng.season_over(sim.s)),
        "purchased_exp": int(sim.s.purchased_exp),
        "eligible": bool(sim.eng.season_over(sim.s) and sim.s.purchased_exp == mm.purchase_exp),
        "food": int(sim.s.food),
        "otm": int(sim.total_otm),
        "wm": int(sim.wm_gained),
        "camp": int(sim.camp_food_gained),
        "supply": int(sim.supply_saved),
        "rollover_food": int(sim.rollover_food),
        "bagua_day": sim.bagua_day,
        "occupied_count": int(len(sim.s.occupied_tiles)),
        "merchants": int(sum(1 for u in sim.s.occupied_tiles if mm.d.tiles[u].type == 302)),
        "scrolls_left": int(sim.s.teleport_scrolls),
        "missing": mandatory_missing(sim),
        "inventory": inv,
        "state_sha256": v4_state_sha256(sim),
    }


def _better_route_key(sim: SimSession) -> tuple[Any, ...]:
    mm = sim.mm
    eligible = bool(sim.eng.season_over(sim.s) and sim.s.purchased_exp == mm.purchase_exp)
    return (
        eligible,
        int(sim.pure_exp()),
        int(sum(1 for u in sim.s.occupied_tiles if mm.d.tiles[u].type == 302)),
        -int(sim.total_otm),
        -int(sim.s.food),
    )


# ---------------------------------------------------------------------------
# High-level Wave 2 bridge workflows
# ---------------------------------------------------------------------------


def finish_from_prefix(
    prefix: SimSession,
    *,
    seed: int = 0,
    seconds: float = 10.0,
    mode: str = "full",
    toll: float = 2.5,
    price_rounds: int = 2,
    exchanges: int = 3,
    capacity: bool = False,
    suffix: tuple[int, ...] = (25, 15),
    use_splice: bool = True,
    region_attempts: int = 20,
    splice_attempts: int = 20,
    surplus_boost: bool = True,
    open_end_merchants: bool = True,
    price_merchants: bool = False,
    run_otm_tail: bool = True,
    complete_wm_first: bool = False,
    allow_l5_bridge: bool = True,
    details: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[SimSession, dict[str, Any]]:
    """Finish ANY live post-Bagua prefix via `finish_sweep` + `optimize_tail`.

    Designed so Wave 2 engines (e.g., new Lv1 progression openers or deferred-tower
    macro planners) can hand off any valid post-Bagua `SimSession` directly to the
    strongest verified Stage-3 sweep/splice/refit/tail components.
    """
    t0 = perf_counter()
    start = prefix.clone()
    if not start.eng.has_bagua(start.s):
        raise ValueError("finish_from_prefix requires a live post-Bagua SimSession")
    if complete_wm_first:
        inv = macro_inventory(start)
        if not inv["strategic_complete"] and inv["camp_remaining"] == 0 and inv["unclaimed_supply"] == 0:
            execute_live_coupled_wm_harvest(start, allow_l5_bridge=allow_l5_bridge)

    _, sim, sweep_diag = finish_sweep(
        start,
        seed=seed,
        seconds=seconds,
        details=dict(details or {"bridge": "finish_from_prefix", "mode": mode}),
        mode=mode,
        toll=toll,
        price_rounds=price_rounds,
        exchanges=exchanges,
        capacity=capacity,
        suffix=suffix,
        use_splice=use_splice,
        region_attempts=region_attempts,
        splice_attempts=splice_attempts,
        surplus_boost=surplus_boost,
        include_open_end_merchants=open_end_merchants,
        price_merchants=price_merchants,
        verbose=verbose,
    )
    tail_info = None
    if run_otm_tail:
        cand_sim, tail_info = optimize_tail(sim)
        if _better_route_key(cand_sim) >= _better_route_key(sim):
            sim = cand_sim

    report = {
        "metrics": route_metrics(sim),
        "sweep": {
            "mode": mode,
            "seed": seed,
            "toll": toll,
            "splice": sweep_diag.get("splice_stats"),
            "replay": sweep_diag.get("replay"),
        },
        "tail": tail_info,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    return sim, report


def run_circuit_polish(
    base_prefix: SimSession,
    incumbent: SimSession,
    *,
    seed: int = 0,
    seconds: float = 15.0,
    exchange_step: int = 16,
) -> tuple[SimSession, dict[str, Any]]:
    """Run OR-Tools CP-SAT `fourth_circuit.improve` from `base_prefix` on `incumbent`."""
    if not ortools_available():
        raise RuntimeError("OR-Tools is not available; expected in results/s25_fourth_alternative/_deps")
    from solver.alternative.fourth_circuit import improve as circuit_improve

    logs: list[tuple[Any, ...]] = []

    def _log(*args: Any) -> None:
        logs.append(args)

    deadline = perf_counter() + float(seconds)
    improved, stats = circuit_improve(
        base_prefix.clone(),
        incumbent.clone(),
        seed,
        deadline,
        _log,
        exchange_step=exchange_step,
    )
    if _better_route_key(improved) > _better_route_key(incumbent):
        return improved, {"promoted": True, "before": incumbent.pure_exp(), "after": improved.pure_exp(), "stats": stats}
    return incumbent, {"promoted": False, "before": incumbent.pure_exp(), "after": incumbent.pure_exp(), "stats": stats}


def polish_complete_route(
    sim: SimSession,
    *,
    seed: int = 0,
    seconds: float = 8.0,
    suffix_days: tuple[int, ...] = (30, 18),
    run_circuit: bool = False,
    circuit_seconds: float = 15.0,
    circuit_checkpoint_day: int | None = None,
    run_otm_tail: bool = True,
    verbose: bool = False,
) -> tuple[SimSession, dict[str, Any]]:
    """Strictly monotone post-polisher for ANY complete season `SimSession`.

    Applies suffix `finish_sweep` rebuilds (with `splice_regions` + `refit_sweep`),
    optional OR-Tools CP-SAT circuit improvement from a chosen day checkpoint, and
    `optimize_tail`, retaining ONLY strict improvements on `(eligible, pure_exp, merchants, -otm, -food)`.
    """
    t0 = perf_counter()
    best = sim.clone()
    mm = best.mm
    initial_exp = best.pure_exp()
    history: list[dict[str, Any]] = []

    for days in suffix_days:
        checkpoint = mm.season_days - days + 1
        marker = f"Day{checkpoint}"
        if checkpoint <= 1 or checkpoint >= mm.season_days or marker not in best.lines:
            continue
        live = replay_prefix(best, best.lines[: best.lines.index(marker) + 1])
        if not live.eng.has_bagua(live.s) or live.s.purchased_exp != mm.purchase_exp:
            continue
        if len(high_tiles(mm) - live.s.occupied_tiles) < 5:
            continue
        cand, rep = finish_from_prefix(
            live,
            seed=seed + days,
            seconds=seconds,
            mode="pruned",
            price_rounds=1,
            exchanges=2,
            capacity=True,
            suffix=(),
            use_splice=True,
            region_attempts=12,
            splice_attempts=12,
            run_otm_tail=False,
            verbose=verbose,
        )
        promoted = _better_route_key(cand) > _better_route_key(best)
        history.append({"stage": f"suffix_D{checkpoint}", "cand_exp": cand.pure_exp(), "promoted": promoted})
        if promoted:
            best = cand

    if run_circuit and ortools_available():
        ck_day = circuit_checkpoint_day
        if ck_day is None:
            ck_day = max(2, mm.season_days - 35)
        marker = f"Day{ck_day}"
        if marker in best.lines:
            base = replay_prefix(best, best.lines[: best.lines.index(marker) + 1])
            if base.eng.has_bagua(base.s) and base.s.purchased_exp == mm.purchase_exp:
                cand_c, c_info = run_circuit_polish(base, best, seed=seed, seconds=circuit_seconds)
                history.append({"stage": f"circuit_D{ck_day}", "cand_exp": cand_c.pure_exp(), "promoted": c_info["promoted"]})
                if c_info["promoted"]:
                    best = cand_c

    if run_otm_tail:
        cand_t, tail_info = optimize_tail(best)
        promoted = _better_route_key(cand_t) > _better_route_key(best)
        history.append({"stage": "otm_tail", "cand_exp": cand_t.pure_exp(), "promoted": promoted, "tail": tail_info})
        if promoted:
            best = cand_t

    return best, {
        "before_exp": initial_exp,
        "after_exp": best.pure_exp(),
        "delta_exp": best.pure_exp() - initial_exp,
        "history": history,
        "metrics": route_metrics(best),
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def export_and_verify_strict(
    sim: SimSession,
    route_path: str | Path,
    *,
    verify_trial_loadout: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Export route lines and verify via BOTH `verify_solver_route` and `verify_universal_route`.

    Both verifiers enforce `allow_gaps=False` on every action under the sealed v4 engine.
    Raises `ValueError` if the two verifiers disagree or if closed_days / pure_exp mismatch.
    """
    mm = sim.mm
    path = Path(route_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sim.lines) + "\n", encoding="utf-8")

    v_solver = verify_solver_route(
        path,
        season_id=mm.season_id,
        purchase_exp=mm.purchase_exp,
        verbose=verbose,
        **mm.scenario.options(),
    )

    standard = make_season_engine(
        mm.season_id,
        start_grid_override=mm.start_tile,
        tower_buff_override=mm.tower_buff_override,
    )
    v_univ = None
    if standard.season_days == mm.playable_days and standard.initial_state().food == mm.s0.food:
        v_univ = verify_universal_route(
            path,
            season_id=mm.season_id,
            purchase_exp=mm.purchase_exp,
            start_grid_override=mm.start_tile,
            tower_buff_override=mm.tower_buff_override,
            verbose=verbose,
            allow_legacy_split_otm=False,
            verify_trial_loadout=verify_trial_loadout,
        )
        for key in (
            "pure_exp",
            "food_left",
            "closed_days",
            "occupied_count",
            "total_otm_food",
            "war_merit_bonus",
            "camp_food",
        ):
            if v_solver[key] != v_univ[key]:
                raise ValueError(f"Verifier mismatch on {key}: solver={v_solver[key]} vs universal={v_univ[key]}")

    if v_solver["closed_days"] != mm.playable_days:
        raise ValueError(f"Expected {mm.playable_days} closed days, got {v_solver['closed_days']}")
    if v_solver["pure_exp"] != sim.pure_exp():
        raise ValueError(f"Replay pure_exp={v_solver['pure_exp']} != live pure_exp={sim.pure_exp()}")
    if verify_trial_loadout and not v_solver.get("trial_loadout_verified", False):
        raise ValueError("Trial loadout verification did not pass")

    return {
        "file": str(path),
        "engine_seal": RULES_ENGINE_SEAL_VERSION,
        "allow_gaps": False,
        "solver": v_solver,
        "universal": v_univ,
    }


__all__ = [
    # Environment / OR-Tools
    "ROOT",
    "ensure_ortools_path",
    "ortools_available",
    # Core models & sessions
    "Action",
    "ActionKind",
    "GameState",
    "MapModel",
    "MovementFamily",
    "POLICY_GUARANTEED",
    "POLICY_OPTIMISTIC_100",
    "RULES_ENGINE_SEAL_VERSION",
    "RulesEngine",
    "Scenario",
    "SimSession",
    "StrictZeroSeedGuard",
    "compute_dual_ledger",
    "make_map_model",
    "make_season_engine",
    "make_session",
    "make_solver_engine",
    "parse_txt_route_actions",
    "replay_lines",
    "replay_prefix",
    "scenario_snapshot",
    "use_named_moves",
    "verify_solver_route",
    "verify_universal_route",
    # Safe v4 state-key dedup
    "dedup_v4_states",
    "dominates_v4_same_topology",
    "select_diverse_macros_v4",
    "v4_state_key",
    "v4_state_sha256",
    # Economics & metrics
    "daily",
    "projected_food",
    "projected_food_accurate",
    "route_metrics",
    # Stage 1 / 2 / 3 / Adaptive existing primitives
    "OpeningConfig",
    "SectorMacroConfig",
    "SectorMacroPlanner",
    "assignments",
    "balance_budget",
    "build_opening",
    "build_steiner_prebagua",
    "complete_remaining",
    "compute_net_positive_targets",
    "coverage",
    "day_beam",
    "default_steiner_configs",
    "departures",
    "execute_live_coupled_wm_harvest",
    "extract_visits",
    "factor_paths",
    "finish_sweep",
    "gateways",
    "generate_openings",
    "harvest_reserve",
    "high_tiles",
    "improve_regions",
    "legalize_opening",
    "macro_inventory",
    "mandatory_coverage_ok",
    "mandatory_missing",
    "metric_trails",
    "needs_progression",
    "net_positive_high_tiles",
    "optimize_tail",
    "ornament_coverage",
    "paired_harvest",
    "pave",
    "play_visits",
    "polish",
    "portfolio_estimate",
    "progress",
    "progression_openings",
    "projected_cost",
    "ration_supply",
    "realized_trails",
    "refit_sweep",
    "remaining_food",
    "replay_ordered",
    "replay_supply",
    "rethread_and_harvest",
    "run_macro",
    "score_macro_state",
    "smooth_trails",
    "splice_regions",
    "trade_ears",
    # High-level Wave 2 bridge workflows
    "export_and_verify_strict",
    "finish_from_prefix",
    "polish_complete_route",
    "run_circuit_polish",
]
