"""Cross-period anytime Large Neighborhood Search (LNS) and Genetic Crossover route optimizer."""
from __future__ import annotations

from dataclasses import replace
import math
import random
import time
from typing import Iterable

from solver.bounds import admissible_upper_bound
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, _split_day_chunks, replay_route_lines
from solver.master_plan import generate_initial_portfolio
from solver.model import PERCENT_BASE, RouteCandidate, SeasonModel
from solver.subproblem import (
    MacroDirective,
    extract_route_resolutions,
    optimize_route_otm_and_scrolls,
    polish_endgame_residue,
    pre_create_food_slack,
    recombine_routes,
    solve_coupled_window,
    surgical_leaf_swap_and_graft,
)


def _verify_on_fast_sim(model: SeasonModel, cand: RouteCandidate, tag: str | None = None) -> RouteCandidate | None:
    """Strictly replay `cand.lines` on `FastSim` and close through `season_days`."""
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
    budget: SearchBudget, remaining_sec: float, *, allow_double: bool = False, warm_large: bool = False
) -> SearchBudget:
    floor_sec = 1.0 / float(PERCENT_BASE)
    eff_total = max(floor_sec, remaining_sec)
    cap_s = budget.subproblem_seconds * (2.0 if allow_double else 1.0)
    if warm_large:
        cap_s = min(cap_s, 4.5)
    return replace(budget, total_seconds=eff_total, subproblem_seconds=max(floor_sec, min(cap_s, eff_total)))


def _select_diverse_elites(
    model: SeasonModel, candidates: Iterable[RouteCandidate], max_k: int = 6
) -> list[RouteCandidate]:
    """Select lineage-diverse elites (`(bagua_day, wm_tier)` + `>= 14` tile Hamming distance) before clones."""
    ranked = sorted(candidates, key=lambda c: c.rank_key, reverse=True)
    if len(ranked) <= 1:
        return ranked[:max_k]
    chosen: list[RouteCandidate] = []
    chosen_masks: list[int] = []
    seen_lin: set[tuple[int | None, int]] = set()
    # Pass 1: strictly distinct lineages & >= 14-tile symmetric difference
    for cand in ranked:
        if len(chosen) >= max_k:
            break
        try:
            occ_c = replay_route_lines(model, cand.lines).occupied_mask
        except Exception:
            continue
        lin = (cand.bagua_day, cand.war_merit_bonus // 24)
        if chosen and lin in seen_lin and all((occ_c ^ m_prev).bit_count() < 14 for m_prev in chosen_masks):
            continue
        chosen.append(cand)
        chosen_masks.append(occ_c)
        seen_lin.add(lin)
    # Pass 2: fill up to `max_k` if needed
    chosen_keys = {tuple(c.lines) for c in chosen}
    for cand in ranked:
        if len(chosen) >= max_k:
            break
        if tuple(cand.lines) not in chosen_keys:
            chosen.append(cand)
            chosen_keys.add(tuple(cand.lines))
    return chosen


def _best_crossover_cut_days(model: SeasonModel, pa: RouteCandidate, pb: RouteCandidate) -> list[int]:
    """Scan days `12 .. min(55, s_days - 5)` to find minimum symmetric-difference & post-milestone cut days."""
    s_days = model.season_days
    lo_d, hi_d = max(2, min(12, s_days // 5)), max(3, min(55, s_days - 3))
    if lo_d >= hi_d:
        return [max(2, s_days // 2)]

    def _daily_occ(lines: tuple[str, ...] | list[str]) -> dict[int, int]:
        sim = FastSim(model)
        out: dict[int, int] = {1: sim.occupied_mask}
        t_map, tp_map = model.tile_to_idx, model.data.teleport_map
        for _, actions in _split_day_chunks(lines):
            pv = None
            for act in actions:
                ck, tk, tg = act["kind"], act["team_id"], act["target_tile_id"]
                if ck == "END_DAY":
                    sim.end_day()
                    out[sim.day] = sim.occupied_mask
                elif ck == "BUY_LEVEL":
                    sim.buy_level(tk, act["amount"])
                elif ck == "SELECT_TEAM":
                    sim.select_team(tk)
                elif ck == "CLAIM_WEEKLY":
                    sim.claim_weekly(act["amount"])
                elif ck == "PATROL":
                    sim.patrol()
                elif ck == "MOVE":
                    di = t_map.get(tg)
                    if di is not None:
                        sim.step_walk(tk, di, family=act["family"])
                elif ck == "TELEPORT":
                    sim.step_portal(tk)
                elif ck == "SCROLL_TELEPORT":
                    di = t_map.get(tg)
                    if di is not None:
                        sim.step_scroll(tk, di)
                elif ck in ("OCCUPY", "TRADE", "TRAIN"):
                    if not (ck == "OCCUPY" and pv and pv["kind"] == "TELEPORT" and tg in tp_map):
                        sim.resolve_current_tile(tk)
                pv = act
            if sim.day > hi_d + 1:
                break
        return out

    occ_a, occ_b = _daily_occ(pa.lines), _daily_occ(pb.lines)
    scored_d: list[tuple[float, int]] = []
    bg_cut = max(pa.bagua_day or 14, pb.bagua_day or 14) + 1
    for d in range(lo_d, hi_d + 1):
        ma, mb = occ_a.get(d, 0), occ_b.get(d, 0)
        union_cnt = max(1, (ma | mb).bit_count())
        sym_ratio = float((ma ^ mb).bit_count()) / float(union_cnt)
        # Reward post-Bagua (`bg_cut..bg_cut+4`) and post-Camp/WM (`34..37`) clean-slate cuts
        bonus = -0.08 if (bg_cut <= d <= bg_cut + 4 or 34 <= d <= 37) else 0.0
        scored_d.append((sym_ratio + bonus, d))
    scored_d.sort()
    picks: list[int] = []
    for _, d in scored_d:
        if all(abs(d - p) >= 2 for p in picks):
            picks.append(d)
        if len(picks) >= 6:
            break
    for fixed_d in (bg_cut, bg_cut + 2, 17, 18, 35):
        if lo_d <= fixed_d <= hi_d and fixed_d not in picks:
            picks.append(fixed_d)
    return picks[:8] or [max(2, s_days // 2)]


def _daily_otm_hotspots(model: SeasonModel, lines: list[str]) -> list[int]:
    """Return top days ranked by intra-day OTM food wasted in `lines`."""
    try:
        sim = FastSim(model)
        otm_by_day: dict[int, int] = {}
        t_map = model.tile_to_idx
        for header_day, actions in _split_day_chunks(lines):
            for act in actions:
                cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
                if cmd == "END_DAY":
                    sim.end_day()
                elif cmd == "BUY_LEVEL":
                    sim.buy_level(tid, act["amount"])
                elif cmd == "SELECT_TEAM":
                    sim.select_team(tid)
                elif cmd == "CLAIM_WEEKLY":
                    sim.claim_weekly(act["amount"])
                elif cmd == "PATROL":
                    sim.patrol()
                elif cmd == "MOVE":
                    b_otm = sim.total_otm
                    di = t_map.get(target)
                    if di is not None:
                        sim.step_walk(tid, di, family=act["family"])
                    d_otm = sim.total_otm - b_otm
                    if d_otm > 0:
                        otm_by_day[sim.day] = otm_by_day.get(sim.day, 0) + d_otm
                elif cmd == "TELEPORT":
                    sim.step_portal(tid)
                elif cmd == "SCROLL_TELEPORT":
                    di = t_map.get(target)
                    if di is not None:
                        sim.step_scroll(tid, di)
                elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                    di = t_map.get(target)
                    if di is not None and not (cmd == "OCCUPY" and model.tile_type[di] == 305):
                        sim.resolve_current_tile(tid)
        ranked = sorted(((v, d) for d, v in otm_by_day.items() if v >= 40), reverse=True)
        return [d for _, d in ranked[:6]]
    except Exception:
        return []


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

    # Full-horizon macro proposals (critical for small torture maps & global structural shifts)
    if model.bagua_indices:
        macro_props.append(
            (
                1,
                s_days,
                {*high_val, *model.bagua_indices},
                MacroDirective(protect_wm_strict=True, protect_supply_strict=True),
                "macro_wm_protected_bagua",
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
        late_days = sorted({max(2, s_days - 2), max(2, s_days - 1), *(min(s_days, st.day_end + 1) for st in model.camp_stages)})
        min_bg_d = late_days[(iteration + rng.randrange(len(late_days))) % len(late_days)]
        macro_props.append(
            (
                1,
                s_days,
                {*high_val, *model.bagua_indices},
                MacroDirective(min_bagua_day=min_bg_d, protect_wm_strict=True),
                f"macro_late_bagua_d{min_bg_d}",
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

    # Multi-scale local spatio-temporal windows (strictly `< s_days` when `s_days > 1`)
    if s_days > 1:
        span_short = min(s_days - 1, max(6 if s_days >= 20 else 1, s_days // 9))
        span_mid = min(s_days - 1, max(12 if s_days >= 30 else 2, min(budget.subproblem_max_days, s_days // 5)))
        span_wide = min(s_days - 1, max(20 if s_days >= 50 else 3, min(budget.subproblem_max_days, s_days // 3)))

        # 1. Opening / Spawn / Bagua / Early-WM window (`D1 .. D16..D24`)
        all_res_ev = extract_route_resolutions(model, current.lines)
        if s_days >= 20:
            open_end = min(s_days - 1, 15 + (iteration % 3) * 4)
            local_props.append(
                (
                    1,
                    open_end,
                    {*high_val, *model.bagua_indices, *portal_eps},
                    MacroDirective(priority_portal_groups=all_portals, protect_wm_strict=True, prize_jitter=0.4 * float(iteration % 3)),
                    f"local_opening_1_{open_end}",
                )
            )

        # 1b. Camp-Stage Cliff Pull window (`d_cliff - 5 .. d_camp + 2` forcing `camp_max_day <= d_cliff`)
        if (warm_started or model.num_tiles > 200) and model.camp_stages and model.camp_indices:
            cliffs = [st.day_end for st in model.camp_stages if st.day_end < s_days]
            missed_camps: list[tuple[int, int, int]] = []  # `(gap, c_idx, d_cl)`
            camp_day_map = {idx: dy for dy, _, idx, _ in all_res_ev if idx in frozenset(model.camp_indices)}
            for c_i in model.camp_indices:
                dy_c = camp_day_map.get(c_i, s_days + 1)
                for d_cl in cliffs:
                    if d_cl < dy_c <= d_cl + 12:
                        missed_camps.append((dy_c - d_cl, c_i, d_cl))
                        break
            missed_camps.sort()
            if missed_camps:
                _, c_pick, cl_pick = missed_camps[(iteration + rng.randrange(len(missed_camps))) % len(missed_camps)]
                dy_pick = min(s_days, camp_day_map.get(c_pick, cl_pick + 4))
                cs_w = max(1, cl_pick - max(4, span_short // 2))
                ce_w = min(s_days, max(cl_pick + 2, dy_pick + 1))
                if cs_w == 1 and ce_w >= s_days:
                    ce_w = s_days - 1
                # Preserve existing stage achievements on already-early camps too!
                enforced_caps = tuple(
                    (ci, cl_pick if ci == c_pick else camp_day_map[ci])
                    for ci in model.camp_indices
                    if ci == c_pick or (ci in camp_day_map and camp_day_map[ci] <= ce_w)
                )
                local_props.append(
                    (
                        cs_w,
                        ce_w,
                        {c_pick, *model.camp_indices, *model.watchtower_indices, *model.bagua_indices, *portal_eps},
                        MacroDirective(
                            camp_max_day=enforced_caps,
                            protect_wm_strict=True,
                            protect_supply_strict=True,
                            priority_portal_groups=all_portals,
                        ),
                        f"local_camp_cliff_{model.idx_to_tile[c_pick]}_d{cl_pick}",
                    )
                )

        # 1c. Watchtower WM/Supply Buff-Burst & Cross-Portal Boss window (`d_wt - 6 .. d_wt + 8`)
        if (warm_started or model.num_tiles > 200) and model.watchtower_indices and s_days >= 12:
            wt_day_map = {idx: dy for dy, _, idx, _ in all_res_ev if idx in frozenset(model.watchtower_indices)}
            wt_pick = model.watchtower_indices[(iteration + rng.randrange(len(model.watchtower_indices))) % len(model.watchtower_indices)]
            d_wt = wt_day_map.get(wt_pick, min(s_days // 3, 14))
            ws_b = max(1, min(s_days - span_mid, d_wt - max(4, span_mid // 3)))
            we_b = min(s_days, ws_b + span_mid - 1)
            if ws_b == 1 and we_b >= s_days:
                we_b = s_days - 1
            local_props.append(
                (
                    ws_b,
                    we_b,
                    {wt_pick, *high_val, *model.bagua_indices, *portal_eps},
                    MacroDirective(
                        protect_wm_strict=True,
                        protect_supply_strict=True,
                        priority_portal_groups=all_portals,
                        force_scroll_before_boss=True,
                    ),
                    f"local_wt_burst_{model.idx_to_tile[wt_pick]}_{ws_b}_{we_b}",
                )
            )

        # 2. Direct OTM-hotspot window surgery!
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

        # 3. Endgame residue / stall tail window
        res_days = [dy for dy, _, _, _ in all_res_ev]
        stall_d = (max(res_days) + 1) if res_days and max(res_days) < s_days else max(1, s_days - span_short + 1)
        if stall_d == 1 and s_days > 1:
            stall_d = 2
        local_props.append((stall_d, s_days, set(high_val), MacroDirective(protect_supply_strict=True), f"local_tail_{stall_d}_{s_days}"))

        # 4. Sliding multi-scale windows (`8..35` days) across bottleneck pivots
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
    if local_props and (warm_started or model.num_tiles > 200):
        rot_l = iteration % len(local_props)
        local_props = local_props[rot_l:] + local_props[:rot_l]
    if k_cap == 1 and local_props:
        return local_props[:k_cap]

    # Mandatory Fix 1: On warm-started large maps (`num_tiles > 200`), `keep_macro = 0` (ban cold 97-day beam re-decodes!)
    if warm_started and model.num_tiles > 200 and local_props:
        return local_props[: min(k_cap, 4)]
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


def run_anytime_search(
    model: SeasonModel,
    budget: SearchBudget,
    *,
    initial_routes: list[RouteCandidate] | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    seed: int = 0,
) -> list[RouteCandidate]:
    """Run cold-start or warm-start anytime LNS + surgical leaf/scroll + genetic crossover."""
    t_start = time.perf_counter()
    deadline = t_start + budget.total_seconds
    eff_seed = (seed * PERCENT_BASE) + shard_index * (1 + shard_count)
    rng = random.Random(eff_seed)
    global_ub = _global_admissible_ub(model, budget)
    portfolio: dict[tuple[str, ...], RouteCandidate] = {}

    def _record(cand: RouteCandidate | None, tag: str | None = None) -> RouteCandidate | None:
        if cand is None or (verified := _verify_on_fast_sim(model, cand, tag=tag)) is None:
            return None
        key = tuple(verified.lines)
        if key not in portfolio or verified.rank_key > portfolio[key].rank_key:
            portfolio[key] = verified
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
            m_budget = replace(
                budget.with_overrides(total_seconds=init_sec),
                master_milp_seconds=min(init_sec * 0.5, budget.master_milp_seconds),
            )
            for p_cand in generate_initial_portfolio(model, m_budget, shard_index=shard_index, shard_count=shard_count, seed=eff_seed):
                _record(p_cand)
        if not portfolio:
            _record(_fallback_seed_route(model))

    best = current = max(portfolio.values(), key=lambda c: c.rank_key)
    warm_large = had_seed and model.num_tiles > 200

    # Immediate Warm-Start Surgical Climb & Lineage-Diverse Multi-Cut Crossover Phase!
    if had_seed and best.pure_exp < global_ub and (rem_surg := deadline - time.perf_counter()) > 0.15:
        surg_dl = time.perf_counter() + min(rem_surg * 0.30, max(2.5, min(18.0, budget.subproblem_seconds * 2.5)))
        top_seeds = _select_diverse_elites(model, portfolio.values(), max_k=4)
        for s_i, sc_seed in enumerate(top_seeds):
            if time.perf_counter() >= surg_dl:
                break
            c_otm = optimize_route_otm_and_scrolls(model, sc_seed, deadline=surg_dl)
            if (v_otm := _record(c_otm, tag="surg_otm_scroll")) is not None and v_otm.rank_key > best.rank_key:
                best = current = v_otm
            c_leaf = surgical_leaf_swap_and_graft(
                model, v_otm or sc_seed, rng=random.Random(eff_seed + s_i * 31), deadline=surg_dl
            )
            if (v_leaf := _record(c_leaf, tag="surg_leaf_graft")) is not None and v_leaf.rank_key > best.rank_key:
                best = current = v_leaf

        # Mandatory Fix 4: Lineage-diverse multi-cut genetic recombination (`d_1*=D17/18`, `d_2*=D35`, min-symdiff cuts)
        elites_init = _select_diverse_elites(model, portfolio.values(), max_k=4)
        if len(elites_init) >= 2 and time.perf_counter() < surg_dl and model.season_days >= 10:
            pa0, pb0 = elites_init[0], elites_init[1 + (shard_index % (len(elites_init) - 1))]
            cut_choices = _best_crossover_cut_days(model, pa0, pb0)
            for idx_c, c_day in enumerate(cut_choices[:4]):
                if time.perf_counter() >= surg_dl:
                    break
                for p_a, p_b in ((pa0, pb0), (pb0, pa0)):
                    if time.perf_counter() >= surg_dl:
                        break
                    per_x_dl = min(surg_dl, time.perf_counter() + 2.2)
                    xc = recombine_routes(model, p_a, p_b, c_day, budget, deadline=per_x_dl)
                    if (vx := _record(xc, tag=f"init_xover_d{c_day}")) is not None and vx.rank_key > best.rank_key:
                        best = current = vx

    if not had_seed and best.pure_exp < global_ub and (rem_init := deadline - time.perf_counter()) > 1.0 / float(PERCENT_BASE):
        sub_b = _clamp_subproblem_budget(budget, min(rem_init * 0.5, budget.subproblem_seconds))
        v0 = _record(
            solve_coupled_window(FastSim(model), current, sub_b, day_start=1, day_end=model.season_days, seed=eff_seed),
            tag="coupled_init",
        )
        if v0 is not None and v0.rank_key > best.rank_key:
            best = current = v0

    pol_reserve = min(4.0 if warm_large else budget.subproblem_seconds * 0.6, budget.total_seconds / float(max(2, budget.bound_relaxation_passes)))
    lns_deadline = deadline - pol_reserve
    max_iters = max(budget.lns_max_iterations, 400 if warm_large else budget.lns_max_iterations)
    min_prop_s = 0.6 if warm_large else max(1.0 / float(PERCENT_BASE), budget.subproblem_seconds * 0.25)

    # Shard De-Shadowing (#26): assign distinct shards across lineage-diverse elites so alternative basins (`D13` / `D17`) climb directly!
    diverse_pool = _select_diverse_elites(model, portfolio.values(), max_k=5)
    home_anchor = best
    if had_seed and shard_index > 0 and len(diverse_pool) >= 2:
        home_anchor = current = diverse_pool[shard_index % len(diverse_pool)]

    for it in range(max_iters):
        if best.pure_exp >= global_ub or (lns_deadline - time.perf_counter()) <= min_prop_s:
            break
        progress = min(1.0, max((time.perf_counter() - t_start) / budget.total_seconds, float(it) / float(max(1, max_iters))))
        temp = budget.accept_temperature_init * max(0.0, 1.0 - progress)
        # Mandatory Fix 3: Alternate between exact `current` and pre-pruned `+420..+780f` food-slack incumbent so early/mid windows have graft budget!
        win_incumbent = current
        if warm_large and it % 2 == 1 and current.food_left < 160:
            win_incumbent = pre_create_food_slack(
                model, current, target_slack_food=420 + 180 * ((it // 2) % 3), rng=rng
            )
        proposals = propose_lns_windows(model, win_incumbent, budget, it + shard_index, rng, warm_started=had_seed)
        for p_idx, (d_s, d_e, focus, directive, p_tag) in enumerate(proposals):
            if best.pure_exp >= global_ub or (rem_now := lns_deadline - time.perf_counter()) <= min_prop_s:
                break
            is_macro = d_s == 1 and d_e >= model.season_days
            sub_b = _clamp_subproblem_budget(budget, rem_now * 0.5, allow_double=is_macro, warm_large=warm_large)
            prefix_sim = FastSim(model) if d_s == 1 else replay_route_lines(model, win_incumbent.lines, stop_before_day=d_s)
            cand = solve_coupled_window(
                prefix_sim,
                win_incumbent,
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
            # Run surgical OTM + multi-corridor CP-SAT periphery polish on all competitive window candidates!
            if (had_seed or model.num_tiles > 100) and verified.pure_exp >= max(best.pure_exp - 260, home_anchor.pure_exp - 200) and (lns_deadline - time.perf_counter()) > 0.25:
                q_dl = min(lns_deadline, time.perf_counter() + 0.75)
                surg = surgical_leaf_swap_and_graft(
                    model,
                    optimize_route_otm_and_scrolls(model, verified, deadline=q_dl),
                    rng=rng,
                    deadline=q_dl,
                )
                if (v_surg := _record(surg, tag=f"{p_tag}+surg")) is not None and v_surg.rank_key > verified.rank_key:
                    verified = v_surg
            if verified.rank_key > best.rank_key:
                best = current = home_anchor = verified
            elif verified.rank_key > home_anchor.rank_key:
                home_anchor = current = verified
            elif _accept_candidate(current, verified, temp, rng):
                current = verified

        # Periodic Lineage-Diverse Multi-Cut Genetic Crossover (>= 20% shard cadence on warm large maps)
        xover_mod = (it % 2 == 1) if warm_large else (it % 4 == 3)
        if xover_mod and len(portfolio) >= 2 and (rem_x := lns_deadline - time.perf_counter()) > 0.45 and model.season_days >= 10:
            elites = _select_diverse_elites(model, portfolio.values(), max_k=5)
            if len(elites) >= 2:
                pa = elites[(it // 2) % min(2, len(elites))]
                pb = elites[1 + (it + shard_index) % (len(elites) - 1)]
                if pa.lines == pb.lines:
                    pb = elites[0]
                cut_list = _best_crossover_cut_days(model, pa, pb)
                cut_d = cut_list[(it + shard_index) % len(cut_list)]
                x_dl = time.perf_counter() + min(rem_x * 0.35, 3.0 if warm_large else budget.subproblem_seconds)
                xc = recombine_routes(model, pa, pb, cut_d, budget, deadline=x_dl)
                if (vx := _record(xc, tag=f"xover_d{cut_d}")) is not None:
                    if vx.rank_key > best.rank_key:
                        best = current = home_anchor = vx
                    elif vx.rank_key > home_anchor.rank_key:
                        home_anchor = current = vx
                    elif _accept_candidate(current, vx, temp, rng):
                        current = vx

        reset_mod = (it % 3 == 2) if warm_large else (it % 2 == 1)
        if reset_mod and current.rank_key < home_anchor.rank_key:
            current = home_anchor

    if best.pure_exp < global_ub:
        rem_tail = max(1.0 / float(PERCENT_BASE), deadline - time.perf_counter())
        polished = _record(
            polish_endgame_residue(model, best, _clamp_subproblem_budget(budget, rem_tail), seed=eff_seed),
            tag="polish_final",
        )
        if polished is not None and polished.rank_key > best.rank_key:
            best = polished

    return sorted(portfolio.values(), key=lambda c: c.rank_key, reverse=True)[: max(3, budget.master_portfolio_size)]


__all__ = ["propose_lns_windows", "run_anytime_search"]
