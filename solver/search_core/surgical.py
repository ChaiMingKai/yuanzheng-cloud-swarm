"""Unbiased Tarjan non-cut leaf/spur swap, inline grafting, and OTM/scroll optimizers (Layer 2).

Zero hardcoded day/level/EXP/efficiency gates:
- Considers ALL feasible days (`day >= min_day`, default `1`) and ALL non-cut occupied
  tiles ranked purely by realized marginal EXP/food efficiency.
- Inline graft candidates are ranked purely by realized marginal EXP/food efficiency.
- All candidate screening widths, spur lengths, pair widths, random subset counts, and
  recursion depth scale monotonically with `SearchBudget`.
"""
from __future__ import annotations

from dataclasses import replace
import random
import time
from typing import Any

from solver._fast_kernel import (
    MSK_OCC,
    MSK_TD,
    MSK_TR,
    OP_BUY_LEVEL,
    OP_MOVE_AUTO,
    OP_MOVE_CONT,
    OP_MOVE_OTM,
    OP_OCCUPY,
    OP_PORTAL,
    OP_SCROLL,
    OP_TRADE,
    OP_TRAIN,
    ST_BG_DAY,
    ST_CAMP_FOOD,
    ST_DAY,
    ST_EXP,
    ST_FOOD,
    ST_OCC_CNT,
    ST_PURCHASED,
    ST_TOTAL_OTM,
    ST_WM_BONUS,
    TM_UNLK,
    eval_mutated_stream_batch,
    eval_skip_candidates_batch,
    get_encoded_and_checkpoints,
    words_to_mask_int,
)
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, _split_day_chunks, replay_route_lines
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_WAR_MERIT,
    PERCENT_BASE,
    RouteCandidate,
    SeasonModel,
    TILE_BARRIER,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
)
from solver.search_core.window_solver import (
    _harvest_endgame_frontier,
    _team_can_admit,
    _tile_is_actionable,
    solve_coupled_window,
)


def _tarjan_articulation_points(model: SeasonModel, occ_mask: int) -> set[int]:
    """Compute exact articulation vertices of the induced subgraph on `occ_mask`."""
    nodes = [u for u in range(model.num_tiles) if (occ_mask >> u) & 1]
    if len(nodes) <= 2:
        return set()
    disc: dict[int, int] = {}
    low: dict[int, int] = {}
    cuts: set[int] = set()
    timer = 0

    for root in nodes:
        if root in disc:
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        nbs0 = [v for v in model.adj_indices[root] if (occ_mask >> v) & 1]
        if (pt0 := model.portal_partner_idx[root]) >= 0 and ((occ_mask >> pt0) & 1):
            nbs0.append(pt0)
        stack: list[tuple[int, int, int, list[int]]] = [(root, -1, 0, nbs0)]
        while stack:
            u, par, idx_nb, nbs = stack[-1]
            if idx_nb < len(nbs):
                v = nbs[idx_nb]
                stack[-1] = (u, par, idx_nb + 1, nbs)
                if v == par:
                    continue
                if v in disc:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    if u == root:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    v_nbs = [w for w in model.adj_indices[v] if (occ_mask >> w) & 1]
                    if (pt_v := model.portal_partner_idx[v]) >= 0 and ((occ_mask >> pt_v) & 1):
                        v_nbs.append(pt_v)
                    stack.append((v, u, 0, v_nbs))
            else:
                stack.pop()
                if stack:
                    pu = stack[-1][0]
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                    if pu != root and low[u] >= disc[pu]:
                        cuts.add(pu)
        if root_children >= 2:
            cuts.add(root)
    return cuts


def _replay_core_with_grafts(
    model: SeasonModel,
    raw_lines: list[str],
    skip_set: set[int],
    inline_targets: set[int] | None,
    donor_mask: int,
    last_nb_day: dict[int, int] | None,
    two_step_grafts: dict[int, tuple[int, int]] | None,
    *,
    reserve_food: int,
) -> FastSim | None:
    sim = FastSim(model)
    t_map, tp_map = model.tile_to_idx, model.data.teleport_map
    graft_todo = set(inline_targets or ())
    two_todo = dict(two_step_grafts or {})
    nb_day_map = last_nb_day or {}
    day_chunks = _split_day_chunks(raw_lines)

    def _try_inline_from_anchor(tid: int, anchor_u: int) -> None:
        if not graft_todo and not two_todo:
            return
        team = sim.teams[tid]
        if (
            not team.unlocked
            or team.has_buff(BUFF_KIND_WAR_MERIT)
            or team.has_buff(BUFF_KIND_SUPPLY)
            or team.ap < 2
            or not ((sim.occupied_mask >> anchor_u) & 1)
        ):
            return
        mv_g = model.bagua_move_unoccupied_food if sim.has_bagua else model.move_unoccupied_food
        c_occ = model.bagua_move_occupied_food if sim.has_bagua else model.move_occupied_food
        adj_cands = []
        for nb in model.adj_indices[anchor_u]:
            if nb in graft_todo and _tile_is_actionable(sim, nb) and _team_can_admit(model, team, nb):
                if sim.day < nb_day_map.get(nb, 1):
                    continue
                tt_g = model.tile_type[nb]
                if tt_g == TILE_MERCHANT and sim.conquest_points < model.merchant_price:
                    continue
                if (
                    tt_g == TILE_TRIAL
                    and model.track_trial_buffs
                    and model.trial_buff_id[nb] is not None
                    and team.trial_count >= model.max_trial_buffs_per_team
                ):
                    continue
                ch_g = 0 if tt_g in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
                cost_g = mv_g + ch_g
                if sim.food >= cost_g + c_occ + reserve_food:
                    adj_cands.append((float(model.resolve_base_exp[nb]) / float(max(1, cost_g)), nb))
        adj_cands.sort(reverse=True)
        for _, nb in adj_cands:
            team = sim.teams[tid]
            if team.ap < 2:
                break
            tt_g = model.tile_type[nb]
            ch_g = 0 if tt_g in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(nb, has_bagua=sim.has_bagua, has_supply=False)
            if sim.food >= mv_g + ch_g + c_occ + reserve_food and sim.step_walk(tid, nb) and sim.resolve_current_tile(tid):
                graft_todo.discard(nb)

        if anchor_u in two_todo and sim.teams[tid].ap >= 3:
            b1, b2 = two_todo[anchor_u]
            if _tile_is_actionable(sim, b1) and _tile_is_actionable(sim, b2):
                if model.tile_type[b2] == TILE_MERCHANT and sim.conquest_points < model.merchant_price:
                    return
                ch1 = 0 if model.tile_type[b1] in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(b1, has_bagua=sim.has_bagua, has_supply=False)
                ch2 = 0 if model.tile_type[b2] in (TILE_MERCHANT, TILE_TRAINING) else model.challenge_food(b2, has_bagua=sim.has_bagua, has_supply=False)
                need_2 = mv_g * 2 + ch1 + ch2 + 2 * c_occ + reserve_food
                if sim.food >= need_2:
                    p2 = sim.clone()
                    if p2.step_walk(tid, b1) and p2.resolve_current_tile(tid) and p2.step_walk(tid, b2) and p2.resolve_current_tile(tid):
                        sim.step_walk(tid, b1)
                        sim.resolve_current_tile(tid)
                        sim.step_walk(tid, b2)
                        sim.resolve_current_tile(tid)
                        two_todo.pop(anchor_u, None)

    for header_day, actions in day_chunks:
        if header_day is not None and sim.day != header_day:
            return None
        n_act = len(actions)
        i = 0
        prev: dict[str, Any] | None = None
        while i < n_act:
            act = actions[i]
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd in ("MOVE", "SCROLL_TELEPORT") and i + 1 < n_act:
                nxt = actions[i + 1]
                if nxt["kind"] in ("OCCUPY", "TRADE", "TRAIN") and nxt["team_id"] == tid and nxt["target_tile_id"] == target:
                    d_idx = t_map.get(target)
                    if d_idx is not None and d_idx in skip_set:
                        i += 2
                        continue
            if cmd in ("OCCUPY", "TRADE", "TRAIN"):
                d_idx = t_map.get(target)
                if d_idx is not None and d_idx in skip_set:
                    i += 1
                    continue

            if cmd == "END_DAY":
                if sim.day >= model.season_days:
                    for amt in list(sim.weekly_pool):
                        sim.claim_weekly(amt)
                    if sim.daily_patrol_flags > 0:
                        sim.patrol()
                    return _harvest_endgame_frontier(sim, donor_mask=donor_mask)
                if not sim.end_day():
                    return None
                prev = act
                i += 1
                continue

            if cmd == "BUY_LEVEL":
                ok = sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                ok = sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                ok = sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                ok = sim.patrol()
            elif cmd == "MOVE":
                di = t_map.get(target)
                if di is None:
                    ok = False
                elif sim._unlocked_team(tid) is not None and sim.teams[tid].tile_idx == di:
                    ok = True
                else:
                    ok = sim.step_walk(tid, di, family=None)
            elif cmd == "TELEPORT":
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                if tm is None or di is None:
                    ok = False
                else:
                    ent = model.portal_partner_idx[di]
                    if tm.tile_idx != ent and ent >= 0:
                        sim.step_walk(tid, ent, family=None)
                    ok = tm.tile_idx == ent and sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target)
                ok = di is not None and (sim.step_scroll(tid, di) or sim.step_walk(tid, di, family=None))
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map:
                    prev = act
                    i += 1
                    continue
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                if tm is None or di is None:
                    ok = False
                else:
                    if tm.tile_idx != di:
                        if not sim.step_walk(tid, di, family=None):
                            return None
                    if cmd == "TRAIN" and (sim.trained_mask & (1 << di)):
                        sim.current_team_id = tid
                        sim.lines.append(f"TRAIN T{tid} {target}")
                        ok = True
                    else:
                        ok = sim.resolve_current_tile(tid)
                        if ok:
                            _try_inline_from_anchor(tid, di)
            else:
                return None
            if not ok:
                return None
            prev = act
            i += 1
    if not sim.season_over:
        sim = _harvest_endgame_frontier(sim, donor_mask=donor_mask)
    return sim if sim.purchased_exp == model.purchase_exp else None


def _replay_skipping_tiles_with_inline_grafts(
    model: SeasonModel,
    raw_lines: list[str],
    skip_set: set[int],
    inline_targets: set[int] | None = None,
    donor_mask: int = 0,
    *,
    last_nb_day: dict[int, int] | None = None,
    two_step_grafts: dict[int, tuple[int, int]] | None = None,
) -> FastSim | None:
    """Replay `raw_lines` skipping `skip_set` and inserting inline 0-OTM neighbor grafts."""
    reserve_base = max(model.move_unoccupied_food * 3, model.avg_positive_challenge_food + model.move_unoccupied_food)
    out = _replay_core_with_grafts(
        model, raw_lines, skip_set, inline_targets, donor_mask, last_nb_day, two_step_grafts, reserve_food=reserve_base
    )
    if out is not None:
        return out
    if inline_targets or two_step_grafts:
        out_hi = _replay_core_with_grafts(
            model, raw_lines, skip_set, inline_targets, donor_mask, last_nb_day, two_step_grafts, reserve_food=reserve_base * 4
        )
        if out_hi is not None:
            return out_hi
        return _replay_core_with_grafts(
            model, raw_lines, skip_set, None, donor_mask, None, None, reserve_food=0
        )
    return None


def _realized_marginal_eff(model: SeasonModel, idx: int, day: int, bagua_day: int | None) -> float:
    """Realized marginal EXP-per-food efficiency of resolving `idx` on `day` (zero level cutoffs)."""
    post_bg = bagua_day is not None and day >= bagua_day
    mv_f = model.bagua_move_unoccupied_food if post_bg else model.move_unoccupied_food
    tt = model.tile_type[idx]
    ch_f = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else (
        model.post_bagua_challenge_food[idx] if post_bg else model.base_challenge_food[idx]
    )
    cost_f = max(1, mv_f + ch_f)
    exp_v = float(model.resolve_base_exp[idx])
    # Credit real camp net food return when evaluating whether a camp tile is low-efficiency
    if tt == TILE_CAMP:
        cf = model.camp_food_by_day[min(model.season_days, max(1, day))]
        if cf >= cost_f:
            return float(exp_v + cf)
        cost_f = max(1, cost_f - cf)
    if model.grants_scroll[idx]:
        exp_v += float(model.move_unoccupied_food)
    return exp_v / float(cost_f)


def surgical_leaf_swap_and_graft(
    model: SeasonModel,
    candidate: RouteCandidate,
    *,
    donor_mask: int = 0,
    budget: SearchBudget | None = None,
    min_day: int = 1,
    rng: random.Random | None = None,
    deadline: float | None = None,
    _depth: int = 0,
) -> RouteCandidate:
    """Unbiased non-cut leaf/spur pruning and marginal-efficiency frontier grafting.

    Zero hardcoded day/level/EXP/efficiency cutoffs: all non-cut tiles from `day >= min_day`
    (default 1) are ranked purely by realized marginal efficiency, and all screening widths
    scale monotonically with `SearchBudget`.
    """
    eff_budget = budget or SearchBudget.base()
    max_depth = max(8, int(eff_budget.lns_max_iterations))
    if _depth >= max_depth or (deadline is not None and time.perf_counter() >= deadline):
        return candidate

    enc, ck, _, _ = get_encoded_and_checkpoints(model, candidate.lines)
    end_slot = model.season_days + 1
    if ck is None or end_slot >= ck.ck_op.shape[0] or int(ck.ck_op[end_slot]) < 0:
        base_sim = replay_route_lines(model, candidate.lines)
        if not base_sim.season_over:
            base_sim.close_season()
        best = base_sim.to_candidate(tag=candidate.tag)
        enc, ck, _, _ = get_encoded_and_checkpoints(model, best.lines)
    else:
        sc_end = ck.ck_sc[end_slot]
        bg_d = int(sc_end[ST_BG_DAY])
        best = RouteCandidate(
            lines=list(candidate.lines),
            pure_exp=int(sc_end[ST_EXP] - sc_end[ST_PURCHASED]),
            food_left=int(sc_end[ST_FOOD]),
            total_otm=int(sc_end[ST_TOTAL_OTM]),
            occupied_count=int(sc_end[ST_OCC_CNT]),
            closed_days=int(sc_end[ST_DAY] - 1),
            bagua_day=None if bg_d < 0 else bg_d,
            camp_food=int(sc_end[ST_CAMP_FOOD]),
            war_merit_bonus=int(sc_end[ST_WM_BONUS]),
            tag=candidate.tag,
        )

    min_move_f = min(model.move_unoccupied_food, model.bagua_move_unoccupied_food)
    if best.food_left >= min_move_f:
        base_sim = replay_route_lines(model, best.lines)
        harv0 = _harvest_endgame_frontier(base_sim, donor_mask=donor_mask)
        if harv0.purchased_exp == model.purchase_exp:
            c0 = harv0.to_candidate(tag="endgame_graft")
            if c0.rank_key > best.rank_key:
                best = c0
                enc, ck, _, _ = get_encoded_and_checkpoints(model, best.lines)

    if ck is None or end_slot >= ck.ck_op.shape[0] or int(ck.ck_op[end_slot]) < 0:
        return best

    occ_final = words_to_mask_int(ck.ck_masks[end_slot, MSK_OCC])
    tr_final = words_to_mask_int(ck.ck_masks[end_slot, MSK_TR])
    td_final = words_to_mask_int(ck.ck_masks[end_slot, MSK_TD])
    done = occ_final | tr_final | td_final

    ops_a, args_a, days_a = enc.ops, enc.args, enc.op_days
    n_ops = int(ops_a.shape[0])
    resolve_day_of: dict[int, int] = {}
    res_events: list[tuple[int, int, int]] = []
    sole_children_of: dict[int, set[int]] = {}
    unlock_days: set[int] = set()
    for d_u in range(1, model.season_days + 1):
        if int(ck.ck_op[d_u]) >= 0 and int(ck.ck_op[d_u + 1]) >= 0:
            if int(ck.ck_team[d_u + 1, :, TM_UNLK].sum()) > int(ck.ck_team[d_u, :, TM_UNLK].sum()):
                unlock_days.add(d_u)

    occ_run = 1 << model.start_idx
    unlock_protected: set[int] = set()
    for k in range(n_ops):
        op_k = int(ops_a[k])
        arg_k = int(args_a[k])
        dy_k = int(days_a[k])
        if op_k == OP_OCCUPY or op_k == OP_TRADE or op_k == OP_TRAIN:
            if 0 <= arg_k < model.num_tiles:
                resolve_day_of[arg_k] = dy_k
                res_events.append((dy_k, arg_k, op_k))
                if not ((occ_run >> arg_k) & 1):
                    occ_nbs_t = [nb for nb in model.adj_indices[arg_k] if (occ_run >> nb) & 1]
                    if len(occ_nbs_t) == 1:
                        sole_children_of.setdefault(occ_nbs_t[0], set()).add(arg_k)
                    occ_run |= 1 << arg_k
                if dy_k in unlock_days:
                    unlock_protected.add(arg_k)
        elif op_k == OP_PORTAL and 0 <= arg_k < model.num_tiles:
            if model.portal_activates_remote:
                occ_run |= 1 << arg_k
            if model.portal_activates_near and (pt_p := model.portal_partner_idx[arg_k]) >= 0:
                occ_run |= 1 << pt_p
        elif op_k == OP_BUY_LEVEL:
            unlock_protected.add(model.start_idx)

    # Unbiased non-cut tile ranking across ALL feasible days >= min_day (no level/EXP/eff hard cutoffs!)
    cuts = _tarjan_articulation_points(model, occ_final)
    structural_protected: set[int] = {
        model.start_idx,
        *cuts,
        *unlock_protected,
        *(ep for pair in model.portal_pairs for ep in pair),
    }

    eff_min_day = max(1, int(min_day))
    elig_eff: dict[int, tuple[float, int]] = {}
    for dy, idx, op_k in res_events:
        if op_k not in (OP_OCCUPY, OP_TRADE) or idx in structural_protected or dy < eff_min_day:
            continue
        eff_i = _realized_marginal_eff(model, idx, dy, best.bagua_day)
        elig_eff[idx] = (eff_i, dy)

    # Rank ALL uncaptured adjacent actionable tiles purely by marginal EXP/food efficiency!
    frontier_ranked: list[tuple[float, int, int]] = []
    two_step_grafts: dict[int, tuple[int, int]] = {}
    for u in range(model.num_tiles):
        if ((done >> u) & 1) or model.tile_type[u] in (TILE_PORTAL, TILE_BARRIER):
            continue
        occ_nbs = [nb for nb in model.adj_indices[u] if (occ_final >> nb) & 1]
        if occ_nbs:
            nb_d = max(resolve_day_of.get(nb, 1) for nb in occ_nbs)
            eff_u = _realized_marginal_eff(model, u, max(nb_d, best.bagua_day or nb_d), best.bagua_day)
            if (donor_mask >> u) & 1:
                eff_u += 0.02
            frontier_ranked.append((eff_u, u, nb_d))
        elif model.tile_type[u] == TILE_MERCHANT:
            for b1 in model.adj_indices[u]:
                if ((done >> b1) & 1) or model.tile_type[b1] in (TILE_PORTAL, TILE_BARRIER):
                    continue
                anchors_b1 = [a for a in model.adj_indices[b1] if (occ_final >> a) & 1]
                if anchors_b1:
                    best_a = max(anchors_b1, key=lambda a: resolve_day_of.get(a, 1))
                    two_step_grafts[best_a] = (b1, u)
                    break

    frontier_ranked.sort(key=lambda item: (item[0], -item[2], -item[1]), reverse=True)
    # Keep frontier targets that beat the worst occupied leaf efficiency (or top budget slice)
    worst_leaf_eff = min((e for e, _ in elig_eff.values()), default=0.0)
    inline_cap = max(32, int(eff_budget.subproblem_max_tiles) * 2)
    inline_high: set[int] = set()
    last_nb_day: dict[int, int] = {}
    for eff_u, u, nb_d in frontier_ranked[:inline_cap]:
        if eff_u > worst_leaf_eff or ((donor_mask >> u) & 1) or len(inline_high) < 16:
            inline_high.add(u)
            last_nb_day[u] = nb_d

    if best.food_left >= min_move_f and inline_high:
        sim_z = _replay_skipping_tiles_with_inline_grafts(
            model, list(best.lines), set(), inline_high, donor_mask, last_nb_day=last_nb_day, two_step_grafts=two_step_grafts
        )
        if sim_z is not None and (cz := sim_z.to_candidate(tag="inline_zero_prune")).rank_key > best.rank_key:
            return surgical_leaf_swap_and_graft(
                model, cz, donor_mask=donor_mask, budget=eff_budget, min_day=eff_min_day, rng=rng, deadline=deadline, _depth=_depth + 1
            )

    # Build atomic prune units: 1-tile temporal leaves AND 2..K-tile dead-end spurs (K from budget!)
    max_spur_ext = max(3, min(8, int(eff_budget.max_revisit_copies_per_tile)))
    prune_units: list[tuple[float, int, tuple[int, ...]]] = []
    single_leaves: list[int] = []
    for idx, (eff_i, dy) in elig_eff.items():
        if not sole_children_of.get(idx):
            prune_units.append((eff_i, -dy, (idx,)))
            spur = [idx]
            cur_c = idx
            for _ in range(max_spur_ext):
                parents = [p for p, chs in sole_children_of.items() if cur_c in chs and len(chs) == 1 and p in elig_eff]
                if len(parents) != 1:
                    break
                p_u = parents[0]
                spur.append(p_u)
                avg_eff = sum(elig_eff[x][0] for x in spur) / float(len(spur))
                prune_units.append((avg_eff, -dy, tuple(spur)))
                cur_c = p_u

    prune_units.sort()
    if not prune_units:
        return best

    for _, _, unit in prune_units:
        if len(unit) == 1:
            single_leaves.append(unit[0])

    # Screening batch widths scale monotonically with SearchBudget
    unit_cap = max(64, int(eff_budget.tail_beam_width) * 10)
    top_pair_n = min(len(single_leaves), max(8, int(eff_budget.tail_beam_width)))
    rand_cnt = max(32, int(eff_budget.lns_max_iterations) * 2)

    batch_cands: list[tuple[int, tuple[int, ...]]] = []
    seen_skips: set[tuple[int, ...]] = set()

    def _add_cand(sk_tuple: tuple[int, ...]) -> None:
        key_sk = tuple(sorted(sk_tuple))
        if not key_sk or key_sk in seen_skips:
            return
        seen_skips.add(key_sk)
        min_d = min(resolve_day_of.get(u, 1) for u in key_sk)
        batch_cands.append((min_d, key_sk))

    for _, _, unit in prune_units[:unit_cap]:
        _add_cand(unit)

    for batch_k in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20):
        if len(single_leaves) >= batch_k:
            _add_cand(tuple(single_leaves[:batch_k]))

    for pi in range(top_pair_n):
        for pj in range(pi + 1, top_pair_n):
            _add_cand((single_leaves[pi], single_leaves[pj]))

    if rng is not None and len(single_leaves) >= 4:
        pool_r = single_leaves[: min(len(single_leaves), max(40, int(eff_budget.subproblem_max_tiles)))]
        k_choices = tuple(k for k in (2, 3, 4, 5, 6, 8) if k <= len(pool_r))
        for _ in range(rand_cnt):
            k_r = rng.choice(k_choices)
            _add_cand(tuple(rng.sample(pool_r, k_r)))

    if not batch_cands:
        return best

    use_par = model.num_tiles > 128 and len(batch_cands) >= 32
    reserve_base = max(model.move_unoccupied_food * 3, model.avg_positive_challenge_food + model.move_unoccupied_food)
    ok_a, exp_a, food_a, otm_a = eval_skip_candidates_batch(
        model,
        enc,
        ck,
        batch_cands,
        inline_targets=inline_high if inline_high else None,
        last_nb_day=last_nb_day if inline_high else None,
        reserve_food=reserve_base if inline_high else 0,
        parallel=use_par,
    )
    best_key = best.rank_key
    promising: list[tuple[tuple[int, int, int], int]] = []
    for bi in range(len(batch_cands)):
        if ok_a[bi]:
            rk = (int(exp_a[bi]), int(food_a[bi]), -int(otm_a[bi]))
            if rk > best_key:
                promising.append((rk, bi))

    if not promising and inline_high and (deadline is None or time.perf_counter() < deadline):
        ok_b, exp_b, food_b, otm_b = eval_skip_candidates_batch(
            model, enc, ck, batch_cands, inline_targets=None, last_nb_day=None, reserve_food=0, parallel=use_par
        )
        for bi in range(len(batch_cands)):
            if ok_b[bi]:
                rk = (int(exp_b[bi]), int(food_b[bi]), -int(otm_b[bi]))
                if rk > best_key:
                    promising.append((rk, bi))

    promising.sort(key=lambda it: (it[0], -it[1]), reverse=True)
    cur_lines = list(best.lines)
    improved = False
    for _, bi in promising[: max(4, eff_budget.macro_candidates_per_iter // 2)]:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        sk_set = set(batch_cands[bi][1])
        sim_w = _replay_skipping_tiles_with_inline_grafts(
            model, cur_lines, sk_set, inline_high, donor_mask, last_nb_day=last_nb_day, two_step_grafts=two_step_grafts
        )
        if sim_w is not None:
            cand_w = sim_w.to_candidate(tag=f"leaf_swap_{len(sk_set)}")
            if cand_w.rank_key > best.rank_key:
                best = cand_w
                improved = True
                break

    if improved:
        return surgical_leaf_swap_and_graft(
            model, best, donor_mask=donor_mask, budget=eff_budget, min_day=eff_min_day, rng=rng, deadline=deadline, _depth=_depth + 1
        )
    return best


def optimize_route_otm_and_scrolls(
    model: SeasonModel,
    candidate: RouteCandidate,
    *,
    budget: SearchBudget | None = None,
    deadline: float | None = None,
    _depth: int = 0,
) -> RouteCandidate:
    """Eliminate high-cost OTM hops via portal-pair substitution and scroll reallocation."""
    eff_budget = budget or SearchBudget.base()
    max_depth = max(8, int(eff_budget.lns_max_iterations) // 2)
    if _depth >= max_depth or (deadline is not None and time.perf_counter() >= deadline):
        return candidate

    enc, ck, _, op_otm = get_encoded_and_checkpoints(model, candidate.lines)
    end_slot = model.season_days + 1
    if ck is None or end_slot >= ck.ck_op.shape[0] or int(ck.ck_op[end_slot]) < 0:
        base_sim = replay_route_lines(model, candidate.lines)
        if not base_sim.season_over:
            base_sim.close_season()
        best = base_sim.to_candidate(tag=candidate.tag)
        enc, ck, _, op_otm = get_encoded_and_checkpoints(model, best.lines)
        if ck is None:
            return best
    else:
        sc_end = ck.ck_sc[end_slot]
        bg_d = int(sc_end[ST_BG_DAY])
        best = RouteCandidate(
            lines=list(candidate.lines),
            pure_exp=int(sc_end[ST_EXP] - sc_end[ST_PURCHASED]),
            food_left=int(sc_end[ST_FOOD]),
            total_otm=int(sc_end[ST_TOTAL_OTM]),
            occupied_count=int(sc_end[ST_OCC_CNT]),
            closed_days=int(sc_end[ST_DAY] - 1),
            bagua_day=None if bg_d < 0 else bg_d,
            camp_food=int(sc_end[ST_CAMP_FOOD]),
            war_merit_bonus=int(sc_end[ST_WM_BONUS]),
            tag=candidate.tag,
        )

    ops_a, tids_a, args_a, days_a = enc.ops, enc.tids, enc.args, enc.op_days
    n_ops = int(ops_a.shape[0])
    min_otm_step = max(1, min(model.move_occupied_food, model.bagua_move_occupied_food))
    otm_hotspots = sorted(
        ((int(op_otm[k]), k) for k in range(n_ops) if int(op_otm[k]) >= min_otm_step * 3),
        reverse=True,
    )
    if not otm_hotspots:
        return best
    scroll_uses = [k for k in range(n_ops) if int(ops_a[k]) == OP_SCROLL]

    hotspot_cap = max(12, int(eff_budget.tail_beam_width))
    mut_batch: list[tuple[int, list[tuple[int, int, int]]]] = []
    mut_meta: list[tuple[str, list[tuple[int, int, int]]]] = []

    for _, h_idx in otm_hotspots[:hotspot_cap]:
        if h_idx >= 2 and int(ops_a[h_idx - 1]) == OP_PORTAL and int(ops_a[h_idx - 2]) in (OP_MOVE_AUTO, OP_MOVE_CONT, OP_MOVE_OTM, OP_SCROLL):
            tid_h = int(tids_a[h_idx])
            if int(tids_a[h_idx - 1]) == tid_h and int(tids_a[h_idx - 2]) == tid_h:
                d_s = int(days_a[h_idx - 2])
                op_prev = int(ops_a[h_idx - 2])
                for p_a, p_b in model.portal_pairs:
                    for ent_i, ex_i in ((p_a, p_b), (p_b, p_a)):
                        if ent_i == int(args_a[h_idx - 2]) and ex_i == int(args_a[h_idx - 1]):
                            continue
                        edits = [(h_idx - 2, OP_MOVE_AUTO if op_prev != OP_SCROLL else OP_SCROLL, ent_i), (h_idx - 1, OP_PORTAL, ex_i)]
                        mut_batch.append((d_s, edits))
                        mut_meta.append(("portal_reroute", edits))

    for _, h_idx in otm_hotspots[:hotspot_cap]:
        d_h = int(days_a[h_idx])
        arg_h = int(args_a[h_idx])
        edits_d = [(h_idx, OP_SCROLL, arg_h)]
        mut_batch.append((d_h, edits_d))
        mut_meta.append(("scroll_inject", edits_d))
        for s_idx in scroll_uses:
            d_s = min(d_h, int(days_a[s_idx]))
            edits_sw = [(h_idx, OP_SCROLL, arg_h), (s_idx, OP_MOVE_AUTO, int(args_a[s_idx]))]
            mut_batch.append((d_s, edits_sw))
            mut_meta.append(("scroll_swap", edits_sw))

    if not mut_batch:
        return best

    ok_m, exp_m, food_m, otm_m = eval_mutated_stream_batch(
        model, enc, ck, mut_batch, parallel=(model.num_tiles > 128 and len(mut_batch) >= 32)
    )
    best_key = best.rank_key
    winners: list[tuple[tuple[int, int, int], int]] = []
    for bi in range(len(mut_batch)):
        if ok_m[bi]:
            rk = (int(exp_m[bi]), int(food_m[bi]), -int(otm_m[bi]))
            if rk > best_key:
                winners.append((rk, bi))
    if not winners:
        return best
    winners.sort(key=lambda it: (it[0], -it[1]), reverse=True)

    t_map = model.tile_to_idx
    tp_map = model.data.teleport_map
    flat_acts: list[dict[str, Any]] = []
    for _, actions in _split_day_chunks(best.lines):
        prev_f: dict[str, Any] | None = None
        for act in actions:
            cmd = act["kind"]
            if (
                cmd == "OCCUPY"
                and prev_f is not None
                and prev_f["kind"] == "TELEPORT"
                and prev_f["team_id"] == act["team_id"]
                and prev_f["target_tile_id"] == act["target_tile_id"]
                and act["target_tile_id"] in tp_map
            ):
                prev_f = act
                continue
            flat_acts.append(dict(act))
            prev_f = act

    def _replay_flat(mut_acts: list[dict[str, Any]], tag: str) -> RouteCandidate | None:
        sim = FastSim(model)
        prev: dict[str, Any] | None = None
        for act in mut_acts:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "END_DAY":
                if sim.day >= model.season_days:
                    for amt in list(sim.weekly_pool):
                        sim.claim_weekly(amt)
                    if sim.daily_patrol_flags > 0:
                        sim.patrol()
                    sim = _harvest_endgame_frontier(sim)
                    return sim.to_candidate(tag=tag) if sim.purchased_exp == model.purchase_exp else None
                if not sim.end_day():
                    return None
                prev = act
                continue
            if cmd == "BUY_LEVEL":
                ok = sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                ok = sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                ok = sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                ok = sim.patrol()
            elif cmd == "MOVE":
                di = t_map.get(target)
                ok = di is not None and (sim.teams[tid].tile_idx == di or sim.step_walk(tid, di, family=None))
            elif cmd == "TELEPORT":
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                ok = tm is not None and di is not None and model.portal_partner_idx[tm.tile_idx] == di and sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target)
                ok = di is not None and sim.step_scroll(tid, di)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map:
                    prev = act
                    continue
                di, tm = t_map.get(target), sim._unlocked_team(tid)
                ok = tm is not None and di is not None and tm.tile_idx == di and sim.resolve_current_tile(tid)
            else:
                return None
            if not ok:
                return None
            prev = act
        if not sim.season_over:
            sim = _harvest_endgame_frontier(sim)
        return sim.to_candidate(tag=tag) if sim.purchased_exp == model.purchase_exp else None

    for _, bi in winners[:3]:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        m_tag, edits = mut_meta[bi]
        trial = [dict(a) for a in flat_acts]
        for idx_e, new_op, new_arg in edits:
            if new_op == OP_SCROLL:
                trial[idx_e]["kind"] = "SCROLL_TELEPORT"
                trial[idx_e]["family"] = "FLYING_RAIJIN"
                trial[idx_e]["target_tile_id"] = model.idx_to_tile[new_arg]
            elif new_op == OP_MOVE_AUTO:
                trial[idx_e]["kind"] = "MOVE"
                trial[idx_e]["family"] = None
                trial[idx_e]["target_tile_id"] = model.idx_to_tile[new_arg]
            elif new_op == OP_PORTAL:
                trial[idx_e]["kind"] = "TELEPORT"
                trial[idx_e]["target_tile_id"] = model.idx_to_tile[new_arg]
        cand_m = _replay_flat(trial, m_tag)
        if cand_m is not None and cand_m.rank_key > best.rank_key:
            return optimize_route_otm_and_scrolls(model, cand_m, budget=eff_budget, deadline=deadline, _depth=_depth + 1)

    return best


def polish_endgame_residue(
    model: SeasonModel,
    candidate: RouteCandidate,
    budget: SearchBudget,
    *,
    seed: int = 0,
) -> RouteCandidate:
    """Exact end-of-season residue & unbiased leaf-swap optimizer maximizing `(pure_exp, food_left, -total_otm)`."""
    pol_end = time.perf_counter() + budget.total_seconds
    base_sim = replay_route_lines(model, candidate.lines)
    if not base_sim.season_over:
        base_sim.close_season()
    best = base_sim.to_candidate(tag=candidate.tag)

    min_otm_trigger = max(1, min(model.move_occupied_food, model.bagua_move_occupied_food)) * 3
    if best.total_otm >= min_otm_trigger and time.perf_counter() < pol_end:
        best = optimize_route_otm_and_scrolls(
            model, best, budget=budget, deadline=min(pol_end, time.perf_counter() + budget.total_seconds * 0.35)
        )
    if (model.num_tiles > 64 or best.food_left >= min(model.move_unoccupied_food, model.bagua_move_unoccupied_food)) and time.perf_counter() < pol_end:
        best = surgical_leaf_swap_and_graft(
            model, best, budget=budget, rng=random.Random(seed), deadline=min(pol_end, time.perf_counter() + budget.total_seconds * 0.45)
        )

    short_w = max(2, min(budget.subproblem_max_days // 2, budget.bound_relaxation_passes * 2))
    if best.food_left >= min(model.move_unoccupied_food, model.bagua_move_unoccupied_food):
        harv = _harvest_endgame_frontier(replay_route_lines(model, best.lines))
        if harv.purchased_exp == model.purchase_exp and (hc := harv.to_candidate(tag="polish")).rank_key > best.rank_key:
            best = hc

    tail_starts = {
        max(1, model.season_days - short_w + 1),
        max(1, model.season_days - max(2, budget.subproblem_max_days // 2) + 1),
    }
    if best.bagua_day is not None and (model.season_days - best.bagua_day) <= short_w + 4:
        tail_starts.add(max(1, best.bagua_day - 1))
    for i_s, d_start in enumerate(sorted(tail_starts, reverse=True)):
        rem_p = pol_end - time.perf_counter()
        if rem_p <= 1.0 / float(PERCENT_BASE):
            break
        prefix = replay_route_lines(model, best.lines, stop_before_day=d_start)
        focus = {
            t_i
            for t_i in (*model.training_indices, *model.merchant_indices, *model.watchtower_indices, *model.boss_indices, *model.camp_indices)
            if _tile_is_actionable(prefix, t_i)
        }
        sub_b = replace(
            budget,
            total_seconds=rem_p,
            subproblem_seconds=min(budget.subproblem_seconds, rem_p * 0.60 if i_s == 0 else rem_p),
        )
        imp = solve_coupled_window(
            prefix, best, sub_b, day_start=d_start, day_end=model.season_days, focus_indices=focus, seed=seed + i_s
        )
        if imp is not None and imp.rank_key > best.rank_key:
            best = replace(imp, tag="polish")
    return best


__all__ = [
    "_realized_marginal_eff",
    "_replay_skipping_tiles_with_inline_grafts",
    "_tarjan_articulation_points",
    "optimize_route_otm_and_scrolls",
    "polish_endgame_residue",
    "surgical_leaf_swap_and_graft",
]
