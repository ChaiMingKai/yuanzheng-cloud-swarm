"""Unbiased cross-period anytime LNS + macro graph operators engine (Layer 2).

STRICT ISOLATION:
- Depends ONLY on Layer 1, Layer 2 (`solver.search_core.*`), and the abstract
  prior registry interface (`solver.priors.registry`).
- NEVER imports concrete prior plugin modules or `solver.master_plan`.
- Evaluates candidates purely on real game rules and `(pure_exp, food_left, -total_otm)`
  plus structural topology diversity.
"""
from __future__ import annotations

from dataclasses import replace
import math
import random
import time
from typing import Any, Callable, Sequence

from solver._fast_kernel import (
    ST_BG_DAY,
    ST_CAMP_FOOD,
    ST_DAY,
    ST_EXP,
    ST_FOOD,
    ST_OCC_CNT,
    ST_PURCHASED,
    ST_TOTAL_OTM,
    ST_WM_BONUS,
    encode_route_lines,
    fast_daily_otm_hotspots,
    get_kernel_batch_eval_count,
    get_kernel_tables,
    kernel_replay_stream,
    make_bfs_scratch,
    make_state_pack,
)
from solver.bounds import admissible_upper_bound
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, replay_route_lines
from solver.model import PERCENT_BASE, RouteCandidate, SeasonModel
from solver.priors.registry import default_registry, generate_portfolio_from_registry
from solver.search_core.operators import (
    corridor_block_destroy_repair,
    cross_topology_crossover,
    jaccard_distance,
    post_bagua_macro_resweep,
    route_topology_fingerprint,
    territory_boundary_repartition,
)
from solver.search_core.surgical import (
    optimize_route_otm_and_scrolls,
    polish_endgame_residue,
    surgical_leaf_swap_and_graft,
)
from solver.search_core.window_solver import (
    MacroDirective,
    extract_route_resolutions,
    solve_coupled_window,
)


def _verify_on_fast_sim(model: SeasonModel, cand: RouteCandidate, tag: str | None = None) -> RouteCandidate | None:
    """Strictly verify `cand.lines` via bitboard kernel (fast path) or `FastSim` close."""
    if cand.closed_days == model.season_days:
        try:
            enc = encode_route_lines(model, cand.lines)
            if enc.header_ok:
                kt = get_kernel_tables(model)
                st = make_state_pack(kt)
                bfs = make_bfs_scratch(kt)
                fail = kernel_replay_stream(enc.ops, enc.tids, enc.args, -1, kt, st, bfs)
                if fail == -1:
                    sc = st.sc
                    if int(sc[ST_DAY]) > model.season_days and int(sc[ST_PURCHASED]) == model.purchase_exp:
                        bg_d = int(sc[ST_BG_DAY])
                        return RouteCandidate(
                            lines=list(cand.lines),
                            pure_exp=int(sc[ST_EXP] - sc[ST_PURCHASED]),
                            food_left=int(sc[ST_FOOD]),
                            total_otm=int(sc[ST_TOTAL_OTM]),
                            occupied_count=int(sc[ST_OCC_CNT]),
                            closed_days=int(sc[ST_DAY] - 1),
                            bagua_day=None if bg_d < 0 else bg_d,
                            camp_food=int(sc[ST_CAMP_FOOD]),
                            war_merit_bonus=int(sc[ST_WM_BONUS]),
                            tag=tag or cand.tag,
                        )
                    return None
        except ValueError:
            return None
    try:
        sim = replay_route_lines(model, cand.lines)
    except ValueError:
        return None
    if not sim.season_over:
        if sim.day == 1 and sim.purchased_exp < model.purchase_exp:
            if not sim.buy_level(0, model.purchase_exp - sim.purchased_exp):
                return None
        while not sim.season_over:
            if (sim.day >= model.season_days) or ((sim.day + 1) in model.weekly_refresh_days):
                for amt in list(sim.weekly_pool):
                    sim.claim_weekly(amt)
            if sim.daily_patrol_flags > 0:
                sim.patrol()
            sim.end_day()
    return sim.to_candidate(tag=tag or cand.tag) if sim.purchased_exp == model.purchase_exp else None


def _fallback_seed_route(model: SeasonModel) -> RouteCandidate:
    sim = FastSim(model)
    if model.purchase_exp > 0:
        sim.buy_level(0, model.purchase_exp)
    sim.close_season()
    return sim.to_candidate(tag="fallback")


def _global_admissible_ub(model: SeasonModel, budget: SearchBudget) -> int:
    sim_raw = FastSim(model)
    ub = admissible_upper_bound(sim_raw, budget)
    if model.purchase_exp > 0:
        sim_buy = FastSim(model)
        if sim_buy.buy_level(0, model.purchase_exp):
            ub = max(ub, admissible_upper_bound(sim_buy, budget))
    return ub


def _clamp_subproblem_budget(
    budget: SearchBudget, remaining_sec: float, *, allow_double: bool = False
) -> SearchBudget:
    floor_sec = 1.0 / float(PERCENT_BASE)
    eff_total = max(floor_sec, remaining_sec)
    cap_s = budget.subproblem_seconds * (1.6 if allow_double else 1.0)
    return replace(budget, total_seconds=eff_total, subproblem_seconds=max(floor_sec, min(cap_s, eff_total)))


def _daily_otm_hotspots(model: SeasonModel, lines: list[str]) -> list[int]:
    return fast_daily_otm_hotspots(model, lines)


def _find_bottleneck_days(model: SeasonModel, cand: RouteCandidate) -> list[int]:
    s_days = model.season_days
    q_day = max(2, (s_days // 2) // 2)
    pivots: set[int] = {1, q_day, max(2, s_days // 2)}
    if cand.bagua_day is not None:
        pivots.add(max(1, cand.bagua_day - 4))
        pivots.add(max(1, cand.bagua_day - 2))
        pivots.add(cand.bagua_day)
    for st in model.camp_stages:
        pivots.add(max(1, st.day_start))
        pivots.add(max(1, st.day_end))
    for r_d in model.weekly_refresh_days:
        pivots.add(max(1, r_d - 1))
    wt_set, camp_set = frozenset(model.watchtower_indices), frozenset(model.camp_indices)
    last_act_d = 0
    for dy, _, idx, _ in extract_route_resolutions(model, cand.lines):
        if dy > last_act_d:
            last_act_d = dy
        if idx in wt_set or idx in camp_set:
            pivots.add(max(1, dy - 2))
            pivots.add(max(1, dy - 1))
            pivots.add(dy)
    for hot_d in _daily_otm_hotspots(model, cand.lines):
        pivots.add(max(1, hot_d - 2))
        pivots.add(hot_d)
    if 0 < last_act_d < s_days:
        pivots.add(last_act_d + 1)
    return sorted(d for d in pivots if 1 <= d <= s_days)


def propose_lns_windows(
    model: SeasonModel,
    current: RouteCandidate,
    budget: SearchBudget,
    iteration: int,
    rng: random.Random,
    *,
    warm_started: bool = False,
) -> list[tuple[int, int, set[int], MacroDirective, str]]:
    """Construct up to `budget.macro_candidates_per_iter` multi-scale LNS proposals."""
    macro_props: list[tuple[int, int, set[int], MacroDirective, str]] = []
    local_props: list[tuple[int, int, set[int], MacroDirective, str]] = []
    s_days = model.season_days
    all_portals = frozenset(range(len(model.portal_pairs)))
    portal_eps = {ep for pair in model.portal_pairs for ep in pair}
    high_val = {
        *model.boss_indices,
        *model.training_indices,
        *model.watchtower_indices,
        *model.camp_indices,
        *model.merchant_indices,
    }
    pivots = _find_bottleneck_days(model, current)
    hot_otm_days = _daily_otm_hotspots(model, current.lines)

    if model.bagua_indices:
        late_days = sorted({max(2, s_days - 2), max(2, s_days - 1), *(min(s_days, st.day_end + 1) for st in model.camp_stages)})
        min_bg_d = late_days[iteration % len(late_days)]
        macro_props.append(
            (
                1,
                s_days,
                {*high_val, *model.bagua_indices},
                MacroDirective(min_bagua_day=min_bg_d, protect_wm_strict=True),
                f"macro_late_bagua_d{min_bg_d}",
            )
        )
        macro_props.append(
            (
                1,
                s_days,
                set(high_val),
                MacroDirective(forbid_bagua=True, protect_wm_strict=True, prize_jitter=float(iteration % 2)),
                "macro_skip_bagua",
            )
        )
        macro_props.append(
            (
                1,
                s_days,
                {*high_val, *model.bagua_indices},
                MacroDirective(protect_wm_strict=True, protect_supply_strict=True),
                "macro_wm_protected_bagua",
            )
        )

    if model.konoha_indices or model.merchant_indices:
        macro_props.append(
            (
                1,
                s_days,
                {*model.konoha_indices, *model.merchant_indices, *model.training_indices, *portal_eps},
                MacroDirective(defer_weekly_for_spawn=True, prioritize_konoha=True, priority_portal_groups=all_portals),
                "macro_weekly_konoha_merch",
            )
        )

    if model.portal_pairs:
        macro_props.append(
            (1, s_days, {*portal_eps, *high_val}, MacroDirective(priority_portal_groups=all_portals), "macro_portals_open")
        )
        n_p = len(model.portal_pairs)
        drop_g = (iteration + rng.randrange(n_p)) % n_p
        macro_props.append(
            (
                1,
                s_days,
                {*portal_eps, *high_val},
                MacroDirective(blocked_portal_groups=frozenset({drop_g}), priority_portal_groups=all_portals - {drop_g}),
                f"macro_portal_drop_{drop_g}",
            )
        )

    scroll_bosses = {idx for idx in model.boss_indices if model.grants_scroll[idx]}
    if scroll_bosses or model.trial_indices:
        macro_props.append(
            (
                1,
                s_days,
                {*scroll_bosses, *model.trial_indices, *model.watchtower_indices, *portal_eps},
                MacroDirective(force_scroll_before_boss=True, balance_trials_across_teams=True, protect_supply_strict=True),
                "macro_scroll_refill_trial_split",
            )
        )

    if model.watchtower_indices or model.camp_indices:
        first_stage_end = model.camp_stages[0].day_end if model.camp_stages else s_days
        camp_caps = tuple((c_i, first_stage_end) for c_i in model.camp_indices)
        stack_team = iteration % max(1, model.max_teams)
        stack_hints = tuple((wt, stack_team) for wt in model.watchtower_indices)
        macro_props.append(
            (
                1,
                s_days,
                {*model.camp_indices, *model.watchtower_indices, *model.boss_indices, *model.training_indices},
                MacroDirective(tower_team_hint=stack_hints, camp_max_day=camp_caps, protect_supply_strict=True, protect_wm_strict=True),
                "macro_camp_rescue_triple_stack",
            )
        )
        if model.watchtower_indices and pivots:
            defer_pivots = [d for d in pivots if d >= 2] or [max(2, s_days // 2)]
            defer_d = defer_pivots[iteration % len(defer_pivots)]
            wt_defer = tuple((wt, defer_d) for wt in model.watchtower_indices)
            macro_props.append(
                (
                    1,
                    s_days,
                    {*model.watchtower_indices, *model.boss_indices, *model.training_indices, *model.trial_indices},
                    MacroDirective(tower_min_day=wt_defer, protect_supply_strict=True, balance_trials_across_teams=True),
                    f"macro_tower_defer_d{defer_d}",
                )
            )

    if s_days > 1:
        span_short = min(s_days - 1, max(6 if s_days >= 20 else 1, s_days // 9))
        span_mid = min(s_days - 1, max(12 if s_days >= 30 else 2, min(budget.subproblem_max_days, s_days // 5)))
        span_wide = min(s_days - 1, max(20 if s_days >= 50 else 3, min(budget.subproblem_max_days, s_days // 3)))

        if s_days >= 20:
            open_end = min(s_days - 1, max(6, s_days // 6) + (iteration % 3) * 4)
            local_props.append(
                (
                    1,
                    open_end,
                    {*high_val, *model.bagua_indices, *portal_eps},
                    MacroDirective(priority_portal_groups=all_portals, protect_wm_strict=True, prize_jitter=0.4 * float(iteration % 3)),
                    f"local_opening_1_{open_end}",
                )
            )

        if hot_otm_days:
            hd = hot_otm_days[iteration % len(hot_otm_days)]
            hs = max(1, min(s_days - span_short, hd - span_short // 3))
            he = min(s_days, hs + span_short - 1)
            if (he - hs + 1) >= s_days:
                he = s_days - 1
            local_props.append(
                (
                    hs,
                    he,
                    {*high_val, *model.bagua_indices, *portal_eps},
                    MacroDirective(protect_wm_strict=True, protect_supply_strict=True, priority_portal_groups=all_portals),
                    f"local_otm_hot_{hs}_{he}",
                )
            )

        res_days = [dy for dy, _, _, _ in extract_route_resolutions(model, current.lines)]
        stall_d = (max(res_days) + 1) if res_days and max(res_days) < s_days else max(1, s_days - span_short + 1)
        if stall_d == 1 and s_days > 1:
            stall_d = 2
        local_props.append((stall_d, s_days, set(high_val), MacroDirective(protect_supply_strict=True), f"local_tail_{stall_d}_{s_days}"))

        for sp_idx, span in enumerate(sorted({span_short, span_mid, span_wide})):
            stride = max(1, span // 2)
            starts = sorted(
                {
                    *range(1, max(2, s_days - span + 2), stride),
                    max(1, s_days - span + 1),
                    *(max(1, min(s_days - span + 1, p_d - stride // 2)) for p_d in pivots),
                }
            )
            w_start = starts[(iteration + sp_idx + rng.randrange(len(starts))) % len(starts)]
            w_end = min(s_days, w_start + span - 1)
            if w_start == 1 and w_end >= s_days:
                w_end = s_days - 1
            local_props.append(
                (
                    w_start,
                    w_end,
                    {*high_val, *model.bagua_indices},
                    MacroDirective(
                        protect_wm_strict=True,
                        protect_supply_strict=True,
                        priority_portal_groups=all_portals,
                        prize_jitter=0.35 * float((iteration + sp_idx) % 4),
                    ),
                    f"local_win_{w_start}_{w_end}",
                )
            )

    k_cap = max(1, budget.macro_candidates_per_iter)
    if macro_props:
        rot = iteration % len(macro_props)
        macro_props = macro_props[rot:] + macro_props[:rot]
    if k_cap == 1 and local_props:
        return local_props[:k_cap]

    if warm_started and model.num_tiles > 200 and local_props:
        keep_local = min(len(local_props), max(1, (k_cap * 3 + 3) // 4))
    else:
        keep_local = min(len(local_props), max(1, k_cap // max(2, budget.bound_relaxation_passes))) if local_props else 0
    keep_macro = max(0, k_cap - keep_local)
    sel_local, sel_macro = local_props[:keep_local], macro_props[:keep_macro]
    merged: list[tuple[int, int, set[int], MacroDirective, str]] = []
    for i_m in range(max(len(sel_local), len(sel_macro))):
        if i_m < len(sel_local):
            merged.append(sel_local[i_m])
        if i_m < len(sel_macro):
            merged.append(sel_macro[i_m])
    return merged[:k_cap]


def _accept_candidate(incumbent: RouteCandidate, cand: RouteCandidate, temperature: float, rng: random.Random) -> bool:
    if cand.rank_key >= incumbent.rank_key:
        return True
    if temperature <= 0.0:
        return False
    delta = float(cand.pure_exp - incumbent.pure_exp)
    return True if delta >= 0.0 else (rng.random() < math.exp(max(-float(PERCENT_BASE), delta / temperature)))


def _pick_diverse_partner(
    model: SeasonModel,
    anchor: RouteCandidate,
    candidates: Sequence[RouteCandidate],
    rng: random.Random,
) -> RouteCandidate | None:
    if len(candidates) < 2:
        return None
    fp_a = route_topology_fingerprint(model, anchor)
    scored: list[tuple[float, RouteCandidate]] = []
    for c in candidates:
        if c.lines == anchor.lines:
            continue
        fp_c = route_topology_fingerprint(model, c)
        dist = jaccard_distance(fp_a.occupied_mask, fp_c.occupied_mask)
        if fp_c.bagua_day != fp_a.bagua_day:
            dist += 0.12
        if fp_c.activated_portal_mask != fp_a.activated_portal_mask:
            dist += 0.15
        scored.append((dist + rng.uniform(0.0, 0.04), c))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def run_anytime_search(
    model: SeasonModel,
    budget: SearchBudget,
    *,
    initial_routes: list[RouteCandidate] | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    seed: int = 0,
    prior_names: Sequence[str] | None = None,
    stall_switch_seconds: float | None = None,
    stall_exit_seconds: float | None = None,
    telemetry_out: dict[str, Any] | None = None,
    on_new_best: Callable[[RouteCandidate], None] | None = None,
) -> list[RouteCandidate]:
    """Run unbiased anytime LNS + 3 graph macro operators + adaptive stall switching."""
    t_start = time.perf_counter()
    deadline = t_start + budget.total_seconds
    eff_seed = (seed * PERCENT_BASE) + shard_index * (1 + shard_count)
    rng = random.Random(eff_seed)
    global_ub = _global_admissible_ub(model, budget)
    k_eval_start = get_kernel_batch_eval_count()
    full_routes_evaluated = 0
    portfolio: dict[tuple[str, ...], RouteCandidate] = {}
    milestones: list[dict[str, Any]] = []
    used_priors: set[str] = set()
    stall_switches = 0
    stop_reason = "budget_exhausted"
    last_improve_ts = t_start
    last_switch_ts = t_start
    best_seen_key: tuple[int, int, int] | None = None

    def _record(cand: RouteCandidate | None, tag: str | None = None) -> RouteCandidate | None:
        nonlocal best_seen_key, last_improve_ts, last_switch_ts, full_routes_evaluated
        if cand is None:
            return None
        full_routes_evaluated += 1
        if (verified := _verify_on_fast_sim(model, cand, tag=tag)) is None:
            return None
        key = tuple(verified.lines)
        if key not in portfolio or verified.rank_key > portfolio[key].rank_key:
            portfolio[key] = verified
        if best_seen_key is None or verified.rank_key > best_seen_key:
            best_seen_key = verified.rank_key
            now_m = time.perf_counter()
            last_improve_ts = now_m
            last_switch_ts = now_m
            milestones.append(
                {
                    "elapsed_s": round(now_m - t_start, 3),
                    "pure_exp": verified.pure_exp,
                    "food_left": verified.food_left,
                    "total_otm": verified.total_otm,
                    "bagua_day": verified.bagua_day,
                    "tag": verified.tag,
                }
            )
            if on_new_best is not None:
                on_new_best(verified)
        return verified

    had_seed = False
    if initial_routes:
        for r_cand in initial_routes:
            if _record(r_cand, tag=r_cand.tag) is not None:
                had_seed = True

    if not had_seed:
        if (rem_after_ckpt := deadline - time.perf_counter()) > 1.0 / float(PERCENT_BASE):
            init_share = rem_after_ckpt / float(max(2, budget.bound_relaxation_passes // 2 + 1))
            init_sec = max(1.0 / float(PERCENT_BASE), min(init_share, budget.master_milp_seconds * 2.0))
            if model.num_tiles > 200 and rem_after_ckpt > 12.0:
                init_sec = max(init_sec, min(rem_after_ckpt * 0.28, 28.0))
            m_budget = replace(
                budget.with_overrides(total_seconds=init_sec),
                master_milp_seconds=min(init_sec * 0.5, budget.master_milp_seconds),
            )
            for p_cand in generate_portfolio_from_registry(
                model,
                m_budget,
                shard_index=shard_index,
                shard_count=shard_count,
                seed=eff_seed,
                prior_names=prior_names,
            ):
                if p_cand.tag.startswith("prior:"):
                    parts = p_cand.tag.split(":")
                    if len(parts) > 1:
                        used_priors.add(parts[1])
                _record(p_cand)
        if not portfolio:
            _record(_fallback_seed_route(model))

    best = current = max(portfolio.values(), key=lambda c: c.rank_key)

    if had_seed and best.pure_exp < global_ub and (rem_surg := deadline - time.perf_counter()) > 0.15:
        surg_dl = time.perf_counter() + min(rem_surg * 0.25, max(1.5, budget.subproblem_seconds * 2.0))
        top_seeds = sorted(portfolio.values(), key=lambda c: c.rank_key, reverse=True)[:3]
        for s_i, sc_seed in enumerate(top_seeds):
            if time.perf_counter() >= surg_dl:
                break
            c_otm = optimize_route_otm_and_scrolls(model, sc_seed, budget=budget, deadline=surg_dl)
            if (v_otm := _record(c_otm, tag="surg_otm_scroll")) is not None and v_otm.rank_key > best.rank_key:
                best = current = v_otm
            c_leaf = surgical_leaf_swap_and_graft(
                model, v_otm or sc_seed, budget=budget, rng=random.Random(eff_seed + s_i * 31), deadline=surg_dl
            )
            if (v_leaf := _record(c_leaf, tag="surg_leaf_graft")) is not None and v_leaf.rank_key > best.rank_key:
                best = current = v_leaf

        elites_init = sorted(portfolio.values(), key=lambda c: c.rank_key, reverse=True)[:4]
        if len(elites_init) >= 2 and time.perf_counter() < surg_dl and model.season_days >= 10:
            cut_choices = sorted({max(2, (elites_init[0].bagua_day or 15) + 1), max(2, model.season_days // 4), max(2, model.season_days // 2)})
            for p_a, p_b in ((elites_init[0], elites_init[1]), (elites_init[1], elites_init[0])):
                if time.perf_counter() >= surg_dl:
                    break
                c_day = cut_choices[(shard_index + rng.randrange(len(cut_choices))) % len(cut_choices)]
                xc = cross_topology_crossover(model, p_a, p_b, budget, cut_day=c_day, rng=rng, deadline=surg_dl)
                if (vx := _record(xc, tag=f"init_xover_d{c_day}")) is not None and vx.rank_key > best.rank_key:
                    best = current = vx

    if not had_seed and best.pure_exp < global_ub and (rem_init := deadline - time.perf_counter()) > 1.0 / float(PERCENT_BASE):
        if model.num_tiles > 200:
            surg_init_dl = time.perf_counter() + (min(rem_init * 0.14, 4.5) if rem_init > 20.0 else min(rem_init * 0.25, 1.2))
            for s_i, sc_c in enumerate(sorted(portfolio.values(), key=lambda c: c.rank_key, reverse=True)[:3]):
                if time.perf_counter() >= surg_init_dl:
                    break
                c_otm = optimize_route_otm_and_scrolls(model, sc_c, budget=budget, deadline=surg_init_dl)
                c_lf = surgical_leaf_swap_and_graft(
                    model, c_otm, budget=budget, rng=random.Random(eff_seed + s_i * 17), deadline=surg_init_dl
                )
                if (v_lf := _record(c_lf, tag="cold_surg")) is not None and v_lf.rank_key > best.rank_key:
                    best = current = v_lf
            if (rem_rs := deadline - time.perf_counter()) > 3.0:
                rs_dl = time.perf_counter() + min(rem_rs * 0.25, 3.2)
                rs_init = post_bagua_macro_resweep(
                    model, best, budget, rng=random.Random(eff_seed + 503), deadline=rs_dl
                )
                if (v_rs := _record(rs_init, tag=rs_init.tag if rs_init else None)) is not None and v_rs.rank_key > best.rank_key:
                    best = current = v_rs
        else:
            sub_b = _clamp_subproblem_budget(budget, min(rem_init * 0.5, budget.subproblem_seconds))
            v0 = _record(
                solve_coupled_window(FastSim(model), current, sub_b, day_start=1, day_end=model.season_days, seed=eff_seed),
                tag="coupled_init",
            )
            if v0 is not None and v0.rank_key > best.rank_key:
                best = current = v0

    is_large_map = model.num_tiles > 200
    base_pol_reserve = min(
        budget.subproblem_seconds * 0.85,
        budget.total_seconds / float(max(2, budget.bound_relaxation_passes)),
    )
    pol_reserve = (
        min(max(1.0, budget.total_seconds * 0.08), base_pol_reserve)
        if is_large_map
        else base_pol_reserve
    )
    lns_deadline = deadline - pol_reserve
    max_iters = budget.lns_max_iterations
    # Agile per-iteration time slice on large maps (>200 tiles): strictly proportional to budget
    # (no artificial ceiling), preventing cloud presets (`21s x 32`) from stalling 270s/iter!
    agile_slice = (
        min(
            budget.subproblem_seconds,
            max(0.8, budget.total_seconds / float(max(24, min(max_iters, 120)))),
        )
        if is_large_map
        else budget.subproblem_seconds
    )
    min_prop_s = max(
        1.0 / float(PERCENT_BASE),
        min(budget.subproblem_seconds * 0.25, agile_slice * 0.25) if is_large_map else budget.subproblem_seconds * 0.25,
    )

    if had_seed and shard_index > 0 and len(portfolio) >= 2:
        ranked_p = sorted(portfolio.values(), key=lambda c: c.rank_key, reverse=True)
        current = ranked_p[shard_index % min(len(ranked_p), 3)]

    all_avail_priors = default_registry().names(model)

    for it in range(max_iters):
        now_it = time.perf_counter()
        if best.pure_exp >= global_ub:
            stop_reason = "proven_optimal_ub"
            break
        if (lns_deadline - now_it) <= min_prop_s:
            stop_reason = "time_budget"
            break

        # Adaptive stall early exit (never waste runner time idling!)
        if (
            stall_exit_seconds is not None
            and stall_exit_seconds > 0.0
            and (now_it - last_improve_ts) >= stall_exit_seconds
            and (stall_switch_seconds is None or stall_switch_seconds <= 0.0 or stall_switches >= 1)
        ):
            stop_reason = "stall_early_exit"
            break

        # Adaptive stall topology switch or macro destroy restart
        if (
            stall_switch_seconds is not None
            and stall_switch_seconds > 0.0
            and (now_it - last_switch_ts) >= stall_switch_seconds
        ):
            stall_switches += 1
            last_switch_ts = now_it
            unexplored = [p for p in all_avail_priors if p not in used_priors]
            switch_dl = min(lns_deadline, time.perf_counter() + max(0.8, agile_slice))
            if is_large_map and (unexplored or stall_switches % 2 == 1):
                if unexplored:
                    next_p = unexplored[stall_switches % len(unexplored)]
                    used_priors.add(next_p)
                    target_priors: list[str] | None = [next_p]
                else:
                    # Explore fresh perturbed genes across the full plugin registry!
                    target_priors = [all_avail_priors[(shard_index + stall_switches) % len(all_avail_priors)]]
                sw_b = replace(budget, master_portfolio_size=2, total_seconds=max(0.5, switch_dl - time.perf_counter()))
                fresh = generate_portfolio_from_registry(
                    model,
                    sw_b,
                    shard_index=shard_index + stall_switches * 7,
                    shard_count=shard_count,
                    seed=eff_seed + stall_switches * 997,
                    prior_names=target_priors,
                    deadline=switch_dl,
                )
                for fc in fresh:
                    vf = _record(fc, tag=fc.tag)
                    if vf is not None:
                        q_f = min(switch_dl, time.perf_counter() + 1.2)
                        sf = surgical_leaf_swap_and_graft(
                            model,
                            optimize_route_otm_and_scrolls(model, vf, budget=budget, deadline=q_f),
                            budget=budget,
                            rng=rng,
                            deadline=q_f,
                        )
                        vsf = _record(sf, tag=f"stall_sw_{stall_switches}")
                        chosen_f = vsf if (vsf is not None and vsf.rank_key > vf.rank_key) else vf
                        # Also test a post-Bagua solid-hull resweep on strong fresh Day 1-14 openings!
                        if time.perf_counter() < switch_dl and chosen_f.pure_exp >= best.pure_exp - 900:
                            rs_f = post_bagua_macro_resweep(
                                model, chosen_f, budget, rng=rng, deadline=min(switch_dl, time.perf_counter() + 1.5)
                            )
                            if (vrs := _record(rs_f, tag=f"stall_resweep_{stall_switches}")) is not None and vrs.rank_key > chosen_f.rank_key:
                                chosen_f = vrs
                        current = chosen_f
                        if chosen_f.rank_key > best.rank_key:
                            best = chosen_f
            else:
                # Heavy macro destroy restart via post-Bagua resweep, corridor destroy, or repartition
                restarted = (
                    post_bagua_macro_resweep(model, current, budget, rng=rng, deadline=switch_dl)
                    if stall_switches % 3 == 0
                    else (
                        corridor_block_destroy_repair(model, current, budget, rng=rng, deadline=switch_dl)
                        if stall_switches % 3 == 1
                        else territory_boundary_repartition(model, current, budget, rng=rng, deadline=switch_dl)
                    )
                )
                if (vr := _record(restarted, tag=f"stall_restart_{stall_switches}")) is not None:
                    current = vr
                    if vr.rank_key > best.rank_key:
                        best = vr

        progress = min(1.0, max((time.perf_counter() - t_start) / budget.total_seconds, float(it) / float(max(1, max_iters))))
        temp = budget.accept_temperature_init * max(0.0, 1.0 - progress)
        proposals = propose_lns_windows(model, current, budget, it + shard_index, rng, warm_started=had_seed)
        if is_large_map:
            # On large maps (>200 tiles), avoid spending 20-35s per full-season 256-tile MILP proposal;
            # run at most 1 compact local window per agile round and devote the majority of wall time
            # to high-speed graph macro operators, fresh gene diversity, and 120k+ eval/s bitboard surgery!
            local_only = [p for p in proposals if not (p[0] == 1 and p[1] >= model.season_days)]
            if local_only:
                pick_i = (it + shard_index) % len(local_only)
                run_props = [local_only[pick_i]]
            else:
                run_props = []
        else:
            run_props = proposals

        for p_idx, (d_s, d_e, focus, directive, p_tag) in enumerate(run_props):
            if best.pure_exp >= global_ub or (rem_now := lns_deadline - time.perf_counter()) <= min_prop_s:
                break
            is_macro = d_s == 1 and d_e >= model.season_days
            win_cap = min(rem_now * 0.35, min(agile_slice * 0.4, 2.5)) if is_large_map else rem_now * 0.50
            sub_b = _clamp_subproblem_budget(budget, win_cap, allow_double=(is_macro and not is_large_map))
            prefix_sim = FastSim(model) if d_s == 1 else replay_route_lines(model, current.lines, stop_before_day=d_s)
            cand = solve_coupled_window(
                prefix_sim,
                current,
                sub_b,
                day_start=d_s,
                day_end=d_e,
                focus_indices=focus,
                seed=eff_seed + it * PERCENT_BASE + p_idx,
                directive=directive,
            )
            verified = _record(cand, tag=p_tag)
            if verified is None:
                continue
            if (had_seed or model.num_tiles > 100) and verified.pure_exp >= best.pure_exp - 80 and (lns_deadline - time.perf_counter()) > 0.15:
                q_dl = min(lns_deadline, time.perf_counter() + max(0.35, min(1.5, agile_slice * 0.35)))
                surg = surgical_leaf_swap_and_graft(
                    model,
                    optimize_route_otm_and_scrolls(model, verified, budget=budget, deadline=q_dl),
                    budget=budget,
                    rng=rng,
                    deadline=q_dl,
                )
                if (v_surg := _record(surg, tag=f"{p_tag}+surg")) is not None and v_surg.rank_key > verified.rank_key:
                    verified = v_surg
            if verified.rank_key > best.rank_key:
                best = current = verified
            elif _accept_candidate(current, verified, temp, rng):
                current = verified

        # On large maps: run high-speed graph macro operators + Day 1-14 opening exploration + bitboard surgery!
        if model.num_tiles > 100 and (rem_op := lns_deadline - time.perf_counter()) > 0.25:
            op_budget_s = min(rem_op * 0.65, max(1.0, agile_slice))
            op_dl = time.perf_counter() + op_budget_s
            op_slot = (it + shard_index) % 5
            op_cand: RouteCandidate | None = None
            if op_slot == 0:
                op_cand = territory_boundary_repartition(model, current, budget, rng=rng, deadline=op_dl)
            elif op_slot == 1:
                op_cand = corridor_block_destroy_repair(model, current, budget, rng=rng, deadline=op_dl)
            elif op_slot == 2 and len(portfolio) >= 2 and model.season_days >= 10:
                elites = sorted(portfolio.values(), key=lambda c: c.rank_key, reverse=True)[:10]
                partner = _pick_diverse_partner(model, best, elites, rng)
                if partner is not None:
                    cut_d = rng.randint(max(2, model.season_days // 6), max(3, (model.season_days * 4) // 5))
                    op_cand = cross_topology_crossover(model, best, partner, budget, cut_day=cut_d, rng=rng, deadline=op_dl)
            elif op_slot == 3 and model.season_days >= 10:
                rs_op_dl = min(lns_deadline, time.perf_counter() + min(rem_op * 0.72, max(2.2, agile_slice)))
                op_cand = post_bagua_macro_resweep(model, current, budget, rng=rng, deadline=rs_op_dl)
            else:
                # Fresh Day 1-14 opening & gene exploration + bitboard surgical leaf/pair swap
                if is_large_map and not had_seed and all_avail_priors:
                    pick_p = all_avail_priors[(shard_index + it) % len(all_avail_priors)]
                    used_priors.add(pick_p)
                    g_b = replace(budget, master_portfolio_size=1, total_seconds=max(0.4, (op_dl - time.perf_counter()) * 0.5))
                    for fc in generate_portfolio_from_registry(
                        model,
                        g_b,
                        shard_index=shard_index + it * 3,
                        shard_count=shard_count,
                        seed=eff_seed + it * 131,
                        prior_names=[pick_p],
                        deadline=op_dl,
                    ):
                        vf = _record(fc, tag=fc.tag)
                        if vf is not None:
                            if vf.rank_key > best.rank_key:
                                best = current = vf
                            elif vf.pure_exp >= best.pure_exp - 700 and time.perf_counter() < op_dl:
                                sf_open = surgical_leaf_swap_and_graft(
                                    model,
                                    optimize_route_otm_and_scrolls(model, vf, budget=budget, deadline=op_dl),
                                    budget=budget,
                                    rng=rng,
                                    deadline=op_dl,
                                )
                                if (vsfo := _record(sf_open, tag=f"{fc.tag}+surg")) is not None and vsfo.rank_key > best.rank_key:
                                    best = current = vsfo
                if time.perf_counter() < op_dl:
                    op_cand = surgical_leaf_swap_and_graft(
                        model,
                        optimize_route_otm_and_scrolls(model, current, budget=budget, deadline=op_dl),
                        budget=budget,
                        rng=rng,
                        deadline=op_dl,
                    )
            if (v_op := _record(op_cand, tag=op_cand.tag if op_cand else None)) is not None:
                if v_op.rank_key > best.rank_key:
                    best = current = v_op
                elif _accept_candidate(current, v_op, temp, rng):
                    current = v_op

        if it % 2 == 1 and current.rank_key < best.rank_key:
            current = best

    if best.pure_exp < global_ub:
        rem_tail = max(1.0 / float(PERCENT_BASE), deadline - time.perf_counter())
        polished = _record(
            polish_endgame_residue(model, best, _clamp_subproblem_budget(budget, rem_tail), seed=eff_seed),
            tag="polish_final",
        )
        if polished is not None and polished.rank_key > best.rank_key:
            best = polished

    if telemetry_out is not None:
        kernel_batch_evals = max(0, get_kernel_batch_eval_count() - k_eval_start)
        telemetry_out.clear()
        telemetry_out.update(
            {
                "elapsed_seconds": round(time.perf_counter() - t_start, 3),
                "admissible_ub": global_ub,
                "stall_switches": stall_switches,
                "stop_reason": stop_reason,
                "used_priors": sorted(used_priors),
                "milestones": milestones,
                "full_routes_evaluated": int(full_routes_evaluated),
                "kernel_batch_evals": int(kernel_batch_evals),
                "portfolio_unique_count": len(portfolio),
            }
        )

    return sorted(portfolio.values(), key=lambda c: c.rank_key, reverse=True)[: max(3, budget.master_portfolio_size)]


__all__ = ["propose_lns_windows", "run_anytime_search"]
