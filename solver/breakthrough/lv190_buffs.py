"""Map-agnostic connected-component War Merit, Supply, and Flying Raijin harvest planner.

Strictly zero-seed and map-agnostic: zero hardcoded tile IDs, zero 4-digit literals,
and zero external route reads. Evaluates both separate and stacked (War Merit + Supply)
multi-carrier sequences with exact scroll refunds on live SimSession clones.
"""
from __future__ import annotations

from collections import deque
import heapq
from itertools import permutations
from math import inf
from typing import Any

import networkx as nx

from solver.core.economics import connector_regret
from solver.core.model import MapModel, SimSession


_BIG = 10**8


def _neg_ev_trials(mm: MapModel) -> set[int]:
    lam = mm.marginal_ev_cutoff
    return {
        u for u in mm.G
        if mm.d.tiles[u].type == 203 and mm.ev_ratio[u] < lam - 1e-6
    }


def reserved_buff_landmarks(mm: MapModel) -> set[int]:
    """Return all mainland/home-component buff towers and super-targets to protect for harvest."""
    home = mm.comp_nodes[mm.start_comp]
    wts = {u for u, _ in mm.wm_towers if u in home}
    sups = {u for u, _ in mm.supply_towers if u in home}
    supers = {u for u in mm.wm_super_targets if u in home and u not in mm.badge_set}
    return wts | sups | supers


def find_peak_combat_tiles(mm: MapModel) -> set[int]:
    """Tiles giving maximum normal battle War Merit bonus AND maximum normal Supply saving."""
    home = mm.comp_nodes[mm.start_comp]
    normal = [u for u in home if mm.d.tiles[u].type == 201]
    if not normal:
        return set()
    max_wm = max(mm.wm_bonus[u] for u in normal)
    max_sup = max(mm.supply_save[u] for u in normal)
    return {
        u for u in normal
        if mm.wm_bonus[u] == max_wm and mm.supply_save[u] == max_sup
    }


def _owned_component_from(mm: MapModel, occ: set[int] | frozenset[int], src: int) -> dict[int, int]:
    """BFS step distances over physically hex-connected `occ` tiles starting at `src`."""
    if src not in occ:
        return {}
    dist = {src: 0}
    q = deque([src])
    adj = mm.G.adj
    while q:
        u = q.popleft()
        nd = dist[u] + 1
        for v in adj[u]:
            if v in occ and v not in dist:
                dist[v] = nd
                q.append(v)
    return dist


def _frontier_otm_from(mm: MapModel, occ: set[int] | frozenset[int], src: int, step_occ: int) -> dict[int, int]:
    """Return minimum OTM food `steps * step_occ` from `src` to each frontier tile adjacent to `src`'s owned component."""
    comp_d = _owned_component_from(mm, occ, src)
    out: dict[int, int] = {}
    adj = mm.G.adj
    for u, d in comp_d.items():
        otm = d * step_occ
        for v in adj[u]:
            if v not in occ:
                prev = out.get(v)
                if prev is None or otm < prev:
                    out[v] = otm
    return out


def _best_connected_chain(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    start_u: int,
    length: int,
    allowed: set[int],
    value_fn,
    *,
    beam_width: int = 32,
) -> tuple[float, tuple[int, ...]] | None:
    """Find a connected simple walk of `length` fresh tiles in `allowed` starting at `start_u`."""
    if length <= 0:
        return 0.0, ()
    if start_u not in allowed or start_u in occ:
        return None
    v0 = float(value_fn(start_u))
    if length == 1:
        return v0, (start_u,)
    adj = mm.G.adj
    beam: list[tuple[float, int, tuple[int, ...]]] = [(v0, start_u, (start_u,))]
    for _ in range(length - 1):
        nxt_map: dict[tuple[int, frozenset[int]], tuple[float, int, tuple[int, ...]]] = {}
        for sc, cur, path in beam:
            for nb in adj[cur]:
                if nb in allowed and nb not in occ and nb not in path:
                    npath = path + (nb,)
                    # Degree lookahead so we don't trap inside a 2-tile pocket
                    deg_rem = sum(1 for w in adj[nb] if w in allowed and w not in occ and w not in npath)
                    nsc = sc + float(value_fn(nb)) + 0.01 * min(deg_rem, 4)
                    key = (nb, frozenset(npath))
                    prev = nxt_map.get(key)
                    if prev is None or nsc > prev[0]:
                        nxt_map[key] = (nsc, nb, npath)
        if not nxt_map:
            return None
        ranked = sorted(nxt_map.values(), key=lambda x: -x[0])
        beam = []
        per_head: dict[int, int] = {}
        for item in ranked:
            h = item[1]
            if per_head.get(h, 0) < 4:
                per_head[h] = per_head.get(h, 0) + 1
                beam.append(item)
                if len(beam) >= beam_width:
                    break
    best = max(beam, key=lambda x: x[0])
    return best[0], best[2]


def pave_to_buff_frontier(
    sim: SimSession,
    targets: set[int],
    *,
    protected: set[int],
    urgency: float = 1.2,
    repeat_mult: float = 1.0,
) -> SimSession | None:
    """Pave minimum-regret corridors until every tile in `targets` is adjacent to `sim.s.occupied_tiles`,
    and all mainland teams belong to the same connected owned component.
    """
    mm = sim.mm
    s = sim.clone()
    home = mm.comp_nodes[mm.start_comp]
    targets_home = {u for u in targets if u in home} - s.s.occupied_tiles
    peak_tiles = find_peak_combat_tiles(mm)
    neg_trials = _neg_ev_trials(mm)
    hard_block = (protected | neg_trials | set(mm.portals)) - s.s.occupied_tiles
    step_occ = float(s.eng._bagua_move_occ)
    lam = mm.marginal_ev_cutoff

    def _unreached() -> list[int]:
        occ = s.s.occupied_tiles
        return sorted(u for u in targets_home if not any(nb in occ for nb in mm.G[u]))

    # Also ensure peak combat cluster is touched by occupied territory
    need_peak_touch = bool(peak_tiles) and not any(
        nb in s.s.occupied_tiles for u in peak_tiles for nb in mm.G[u] if u not in s.s.occupied_tiles
    )

    max_iters = 160
    for _ in range(max_iters):
        if s.eng.season_over(s.s):
            return None
        missing = _unreached()
        occ = s.s.occupied_tiles
        if need_peak_touch and any(nb in occ for u in peak_tiles - occ for nb in mm.G[u]):
            need_peak_touch = False
        # Check if all mainland teams are in the main start_tile owned component
        main_owned = set(_owned_component_from(mm, occ, mm.start_tile).keys())
        disconnected_teams = [
            t.team_id for t in s.s.teams
            if t.unlocked and t.tile_id in home and t.tile_id not in main_owned
        ]
        if not missing and not need_peak_touch and not disconnected_teams:
            return s

        # Pick best (team, next_path) to open the nearest missing target/peak/merge
        land_teams = [
            t.team_id for t in s.s.teams
            if t.unlocked and t.tile_id in home
            and not s.team_has_wm(t.team_id) and not s.team_has_supply(t.team_id)
        ]
        if not land_teams:
            return None

        goals_for_dijkstra: set[int] = set()
        for u in missing:
            for nb in mm.G[u]:
                if nb not in hard_block:
                    goals_for_dijkstra.add(nb)
        if need_peak_touch:
            for u in peak_tiles - occ:
                goals_for_dijkstra.add(u)
        if not goals_for_dijkstra and disconnected_teams:
            goals_for_dijkstra.update(main_owned)

        best_leg: tuple[float, int, list[int]] | None = None
        for tid in land_teams:
            src = s.s.team(tid).tile_id
            # Dijkstra from src to goals_for_dijkstra
            dist: dict[int, float] = {src: 0.0}
            par: dict[int, int | None] = {src: None}
            pq: list[tuple[float, int]] = [(0.0, src)]
            while pq:
                d_u, u = heapq.heappop(pq)
                if d_u > dist[u] + 1e-9:
                    continue
                if u in goals_for_dijkstra and u != src and (u not in occ or src not in main_owned):
                    path: list[int] = []
                    cur: int | None = u
                    while cur is not None:
                        path.append(cur)
                        cur = par[cur]
                    path.reverse()
                    # Prefer teams with available AP today
                    ap_pen = 0.0 if s.team_ap_avail(tid) > 0 else 4.0
                    cand = (d_u + ap_pen, tid, path)
                    if best_leg is None or cand[0] < best_leg[0]:
                        best_leg = cand
                    break
                for v in mm.G[u]:
                    if v in occ:
                        w = repeat_mult * step_occ
                    else:
                        if v in hard_block and v not in goals_for_dijkstra:
                            continue
                        if mm.d.tiles[v].type == 302:
                            w = 0.25 if s.can_trade() else 25.0
                        elif mm.d.tiles[v].type == 306:
                            w = 0.15
                        else:
                            # Mildly avoid eating too many peak L6 tiles before harvest unless needed
                            peak_pen = 4.5 if (v in peak_tiles and v not in goals_for_dijkstra) else 0.0
                            surp = mm.post_cost[v] - mm.base_exp[v] / lam
                            w = max(0.35, urgency + max(-2.5, surp) + peak_pen)
                    nd = d_u + w
                    if nd + 1e-9 < dist.get(v, inf):
                        dist[v] = nd
                        par[v] = u
                        heapq.heappush(pq, (nd, v))

        if best_leg is None:
            return None
        _, chosen_tid, path = best_leg
        # Execute the first fresh capture along `path` (SimSession coalesces occupied steps automatically!)
        acted = False
        for node in path[1:]:
            if node not in s.s.occupied_tiles:
                if not s.move_and_resolve(chosen_tid, node, wait_days_if_needed=True):
                    return None
                acted = True
                break
        if not acted:
            # Pure occupied merge step
            if not s.move_to_occupied(chosen_tid, path[-1], wait_days_if_needed=True):
                return None
    return None


def _drain_single_buff_team(
    sim: SimSession,
    tid: int,
    charges: int,
    *,
    mode: str,  # "wm" | "supply" | "both"
    allow_scroll: bool,
    protected: set[int],
) -> SimSession | None:
    """Drain `charges` active buff charges on `tid` into optimal connected peak/high-tier tiles."""
    if charges <= 0:
        return sim
    mm = sim.mm
    occ = sim.s.occupied_tiles
    src = sim.s.team(tid).tile_id
    step_occ = mm.eng._bagua_move_occ
    arrive = mm.eng._bagua_move_unocc
    lam = mm.marginal_ev_cutoff
    neg_trials = _neg_ev_trials(mm)
    forbid = protected | neg_trials | set(mm.portals) | set(mm.camps) | set(mm.trainings) | set(mm.merchants)
    if mode == "supply":
        forbid |= set(mm.bosses)

    # Value of each tile in food-equivalent units
    def tile_val(u: int) -> float:
        regret = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
        gain = 0.0
        if mode in ("wm", "both"):
            gain += mm.wm_bonus[u] / lam
        if mode in ("supply", "both"):
            gain += float(mm.supply_save[u])
        return gain - regret

    all_fresh = {
        u for u in mm.comp_nodes[mm.mg.component_of[src]]
        if u not in occ and u not in forbid and mm.supply_save[u] > 0 and mm.wm_bonus[u] > 0
    }
    peak = find_peak_combat_tiles(mm) & all_fresh

    otm_map = _frontier_otm_from(mm, occ, src, step_occ)
    if not otm_map:
        return None

    # Candidate pools: try pure peak L6 first, then L5+L6 fallback
    pools = [peak] if len(peak) >= charges else []
    l56 = {u for u in all_fresh if (mm.d.tiles[u].level or 0) >= 5}
    if len(l56) >= charges:
        pools.append(l56)
    pools.append(all_fresh)

    best_cand: tuple[float, SimSession] | None = None
    fly_legal = sim.eng.flying_targets(sim.s, tid) if (allow_scroll and sim.s.teleport_scrolls > 0) else set()
    scroll_shadow = 64.0  # opportunity cost of spending a scroll (vs saving 40f move + OTM elsewhere)

    for pool in pools:
        starts = [u for u in otm_map if u in pool]
        if not starts:
            continue
        # Rank candidate starts by (low OTM, high neighbor degree in pool)
        starts_walk = sorted(starts, key=lambda u: (otm_map[u], -tile_val(u), u))[:8]
        starts_fly = sorted(
            [u for u in starts if u in fly_legal],
            key=lambda u: (
                -tile_val(u),
                -sum(1 for w in mm.G[u] if w in pool),
                -otm_map[u],
                u,
            ),
        )[:8]
        eval_starts = sorted(set(starts_walk) | set(starts_fly))

        for st_u in eval_starts:
            ch = _best_connected_chain(mm, occ, st_u, charges, pool, tile_val, beam_width=28)
            if ch is None:
                continue
            chain_val, path = ch
            otm_cost = otm_map[st_u]

            # Option A: Walk
            sc_walk = chain_val - otm_cost
            if best_cand is None or sc_walk > best_cand[0] - 25.0:
                c_walk = sim.clone()
                ok = True
                for u in path:
                    if not c_walk.move_and_resolve(tid, u, wait_days_if_needed=True):
                        ok = False
                        break
                if ok and (best_cand is None or sc_walk > best_cand[0]):
                    best_cand = (sc_walk, c_walk)

            # Option B: Scroll onto st_u (saves otm_cost + 40f unoccupied move!)
            if st_u in fly_legal and otm_cost + arrive > scroll_shadow:
                sc_fly = chain_val + arrive - scroll_shadow
                if best_cand is None or sc_fly > best_cand[0]:
                    c_fly = sim.clone()
                    ok = c_fly.scroll_and_resolve(tid, path[0], wait_days_if_needed=True)
                    if ok:
                        for u in path[1:]:
                            if not c_fly.move_and_resolve(tid, u, wait_days_if_needed=True):
                                ok = False
                                break
                    if ok and (best_cand is None or sc_fly > best_cand[0]):
                        best_cand = (sc_fly, c_fly)

        if best_cand is not None and pool is peak:
            # Peak pool succeeded; also check if 2nd pool could beat it ONLY if OTM was huge
            if otm_map[starts_walk[0]] <= 2 * step_occ or bool(fly_legal):
                break

    return best_cand[1] if best_cand is not None else None


def _eval_sim_food_eq(base: SimSession, cand: SimSession) -> float:
    """Exact food-equivalent progress from `base` to `cand` accounting for days elapsed."""
    mm = base.mm
    lam = mm.marginal_ev_cutoff
    daily_food = mm.d.level_row(cand.s.level)["daily_food"]
    rem_food = cand.s.food + (mm.playable_days - cand.s.day) * daily_food
    # Exclude weekly claims so mid-week timing doesn't skew comparison
    earned_map_exp = (cand.pure_exp() - cand.s.weekly_claimed_total) - (
        base.pure_exp() - base.s.weekly_claimed_total
    )
    return earned_map_exp / lam + rem_food


def _plan_2carrier_wm_super_sequence(
    sim: SimSession,
    c1: int,
    wt1: int,
    c2: int,
    wt2: int,
    supers: list[int],
    *,
    stack_sup_on: tuple[int, int] | None = None,  # (carrier_tid, sup_tower_id) after carrier clears its trainings!
    protected_rest: set[int] = frozenset(),
) -> list[SimSession]:
    """Exact beam search over 2-carrier WM (+ optional stacked Supply) super-target & scroll trajectories."""
    mm = sim.mm
    lam = mm.marginal_ev_cutoff
    step_occ = mm.eng._bagua_move_occ
    arrive = mm.eng._bagua_move_unocc
    scroll_bosses = set(mm.scroll_bosses)
    trainings = set(mm.trainings)
    bosses = set(mm.bosses)

    s_init = sim.clone()
    for tid, wt in ((c1, wt1), (c2, wt2)):
        if wt not in s_init.s.occupied_tiles:
            if not s_init.move_and_resolve(tid, wt, wait_days_if_needed=True):
                return []

    n_sup = len(supers)
    full_mask = (1 << n_sup) - 1

    # State in beam: (score_est, mask_done, sup_taken_bool, SimSession)
    # Keep top states per (mask_done, sup_taken_bool, scrolls, pos1, pos2)
    beam: list[tuple[float, int, bool, SimSession]] = [(0.0, 0, stack_sup_on is None, s_init)]
    total_steps = n_sup + (1 if stack_sup_on is not None else 0)

    for _ in range(total_steps):
        nxt_bucket: dict[tuple, tuple[float, int, bool, SimSession]] = {}
        for sc_so_far, mask, sup_done, cur_s in beam:
            occ = cur_s.s.occupied_tiles
            # Precompute frontier OTM for both carriers
            otm_by_c = {
                tid: _frontier_otm_from(mm, occ, cur_s.s.team(tid).tile_id, step_occ)
                for tid in (c1, c2)
            }
            fly_by_c = {
                tid: (cur_s.eng.flying_targets(cur_s.s, tid) if cur_s.s.teleport_scrolls > 0 else set())
                for tid in (c1, c2)
            }

            # Branch 1: Take stacked supply tower if not yet taken (ONLY before bosses & when no more trainings on this carrier!)
            if not sup_done and stack_sup_on is not None:
                st_tid, sup_wt = stack_sup_on
                rem_wm = cur_s.team_wm_remaining(st_tid)
                # Must have >=2 WM charges left (1 for sup_wt + >=1 for bosses)
                if rem_wm >= 3 and sup_wt in otm_by_c[st_tid]:
                    otm_c = otm_by_c[st_tid][sup_wt]
                    for use_fly in ((False, True) if (sup_wt in fly_by_c[st_tid] and otm_c >= 80) else (False,)):
                        ns = cur_s.clone()
                        ok = (
                            ns.scroll_and_resolve(st_tid, sup_wt, wait_days_if_needed=True)
                            if use_fly
                            else ns.move_and_resolve(st_tid, sup_wt, wait_days_if_needed=True)
                        )
                        if ok:
                            nsc = _eval_sim_food_eq(s_init, ns) + 58.0 * ns.s.teleport_scrolls
                            key = (
                                mask,
                                True,
                                ns.s.teleport_scrolls,
                                ns.s.team(c1).tile_id,
                                ns.s.team(c2).tile_id,
                                ns.team_wm_remaining(c1),
                            )
                            prev = nxt_bucket.get(key)
                            if prev is None or nsc > prev[0]:
                                nxt_bucket[key] = (nsc, mask, True, ns)

            # Branch 2: Take an undone super-target `supers[idx]` with c1 or c2
            for idx, target in enumerate(supers):
                if mask & (1 << idx):
                    continue
                is_train = target in trainings
                is_boss = target in bosses
                for tid in (c1, c2):
                    if cur_s.team_wm_remaining(tid) <= 0:
                        continue
                    # Never waste an active Supply charge on a 0-challenge-food 901 Training!
                    if is_train and cur_s.team_has_supply(tid):
                        continue
                    # If this carrier is scheduled to pick up stacked supply, prefer taking supply BEFORE bosses
                    # (still allow 1 boss before supply in case boss is right next to WM tower!)
                    if target not in otm_by_c[tid]:
                        continue
                    otm_c = otm_by_c[tid][target]
                    modes = [False]
                    if target in fly_by_c[tid] and (otm_c >= 64 or target in scroll_bosses):
                        modes.append(True)
                    for use_fly in modes:
                        ns = cur_s.clone()
                        ok = (
                            ns.scroll_and_resolve(tid, target, wait_days_if_needed=True)
                            if use_fly
                            else ns.move_and_resolve(tid, target, wait_days_if_needed=True)
                        )
                        if not ok:
                            continue
                        nmask = mask | (1 << idx)
                        # Value remaining WM & Supply charges + remaining scrolls
                        rem_sup_c = sum(
                            b.remaining for tm in ns.s.teams for b in tm.strategic_buffs if b.kind == "兵粮"
                        )
                        rem_wm_c = sum(ns.team_wm_remaining(t) for t in (c1, c2))
                        nsc = (
                            _eval_sim_food_eq(s_init, ns)
                            + 58.0 * ns.s.teleport_scrolls
                            + rem_wm_c * (mm.max_normal_wm / lam)
                            + rem_sup_c * 60.0
                        )
                        key = (
                            nmask,
                            sup_done,
                            ns.s.teleport_scrolls,
                            ns.s.team(c1).tile_id,
                            ns.s.team(c2).tile_id,
                            ns.team_wm_remaining(c1),
                        )
                        prev = nxt_bucket.get(key)
                        if prev is None or nsc > prev[0]:
                            nxt_bucket[key] = (nsc, nmask, sup_done, ns)

        if not nxt_bucket:
            return []
        beam = sorted(nxt_bucket.values(), key=lambda x: -x[0])[:36]

    completed = [st for _, msk, sd, st in beam if msk == full_mask and sd]
    if not completed:
        return []

    # Drain residual WM and Supply charges on both carriers into connected peak L6 clusters!
    finished_list: list[SimSession] = []
    for cand in completed[:8]:
        cur: SimSession | None = cand.clone()
        # Drain any carrier holding BOTH WM + Supply first, then remaining WM, then remaining Supply
        for tid in sorted((c1, c2), key=lambda t: -(cand.team_wm_remaining(t) + int(cand.team_has_supply(t)) * 20)):
            if cur is None:
                break
            while cur is not None and (cur.team_wm_remaining(tid) > 0 or cur.team_has_supply(tid)):
                w_rem = cur.team_wm_remaining(tid)
                s_rem = sum(b.remaining for b in cur.s.team(tid).strategic_buffs if b.kind == "兵粮")
                if w_rem > 0 and s_rem > 0:
                    k = min(w_rem, s_rem)
                    cur = _drain_single_buff_team(
                        cur, tid, k, mode="both", allow_scroll=True, protected=protected_rest
                    )
                elif w_rem > 0:
                    cur = _drain_single_buff_team(
                        cur, tid, w_rem, mode="wm", allow_scroll=True, protected=protected_rest
                    )
                elif s_rem > 0:
                    cur = _drain_single_buff_team(
                        cur, tid, s_rem, mode="supply", allow_scroll=True, protected=protected_rest
                    )
        if cur is not None:
            finished_list.append(cur)

    finished_list.sort(key=lambda x: -_eval_sim_food_eq(sim, x))
    return finished_list[:3]


def execute_optimal_buff_harvest(
    sim: SimSession,
    *,
    pave_first: bool = True,
) -> tuple[SimSession | None, dict[str, Any]]:
    """Execute the globally optimal connected-mainland War Merit + Supply + Scroll harvest.

    Evaluates:
      1. Pure Separate (`WM` carriers clear all Trainings + Bosses + peak L6; `Supply` carriers
         drain 100% into peak L6 chains via Scrolls / minimal OTM).
      2. Stacked `WM + Supply` (`Supply` tower picked up by a `WM` carrier after Trainings so
         Mainland Bosses earn BOTH `+40%` EXP AND `-40%` challenge food simultaneously!).
    Returns `(best_sim, diagnostics)`.
    """
    mm = sim.mm
    home = mm.comp_nodes[mm.start_comp]
    occ0 = sim.s.occupied_tiles

    rem_wm_towers = sorted(u for u, _ in mm.wm_towers if u in home and u not in occ0)
    rem_sup_towers = sorted(u for u, _ in mm.supply_towers if u in home and u not in occ0)
    rem_supers = sorted(u for u in mm.wm_super_targets if u in home and u not in occ0)

    all_targets = set(rem_wm_towers) | set(rem_sup_towers) | set(rem_supers)
    base = sim.clone()
    if pave_first and all_targets:
        paved = pave_to_buff_frontier(base, all_targets, protected=all_targets)
        if paved is None:
            return None, {"error": "pave_to_buff_frontier_failed"}
        base = paved

    occ = base.s.occupied_tiles
    rem_wm_towers = sorted(u for u, _ in mm.wm_towers if u in home and u not in occ)
    rem_sup_towers = sorted(u for u, _ in mm.supply_towers if u in home and u not in occ)
    rem_supers = sorted(u for u in mm.wm_super_targets if u in home and u not in occ)

    land_teams = sorted(
        t.team_id for t in base.s.teams
        if t.unlocked and t.tile_id in home
    )
    if len(rem_wm_towers) == 2 and len(land_teams) >= 2:
        wt1, wt2 = rem_wm_towers[0], rem_wm_towers[1]
        # Rank team pairs by entry OTM to (wt1, wt2)
        pair_cands = []
        for c1, c2 in permutations(land_teams, 2):
            c_otm = base.occ_path_cost(base.s.team(c1).tile_id, wt1)[0] + base.occ_path_cost(base.s.team(c2).tile_id, wt2)[0]
            pair_cands.append((c_otm, c1, c2))
        pair_cands.sort()

        candidates_after_wm: list[tuple[str, SimSession]] = []
        # 1. Pure separate WM harvest (top 3 carrier pairings)
        for _, c1, c2 in pair_cands[:3]:
            prot = set(rem_sup_towers)
            res_list = _plan_2carrier_wm_super_sequence(
                base, c1, wt1, c2, wt2, rem_supers, stack_sup_on=None, protected_rest=prot
            )
            for r in res_list[:2]:
                candidates_after_wm.append((f"sep_c{c1}_{c2}", r))

        # 2. Stacked Supply on largest Supply tower (top 2 carrier pairings)
        if rem_sup_towers:
            sup_ranked = sorted(rem_sup_towers, key=lambda u: -dict(mm.supply_towers)[u])
            big_sup = sup_ranked[0]
            other_sups = set(rem_sup_towers) - {big_sup}
            for _, c1, c2 in pair_cands[:2]:
                for st_c in (c1, c2):
                    res_list = _plan_2carrier_wm_super_sequence(
                        base, c1, wt1, c2, wt2, rem_supers,
                        stack_sup_on=(st_c, big_sup),
                        protected_rest=other_sups,
                    )
                    for r in res_list[:1]:
                        candidates_after_wm.append((f"stack_{big_sup}_on_T{st_c}_c{c1}_{c2}", r))
    else:
        candidates_after_wm = [("direct", base)]

    if not candidates_after_wm:
        return None, {"error": "no_wm_harvest_candidate"}

    # Now drain any remaining unclaimed Supply towers on each candidate!
    best_final: tuple[float, str, SimSession] | None = None
    sup_cap_map = dict(mm.supply_towers)

    for tag, mid_s in candidates_after_wm:
        left_sups = sorted(
            [u for u in rem_sup_towers if u not in mid_s.s.occupied_tiles],
            key=lambda u: -sup_cap_map[u],
        )
        cur_pool: list[SimSession] = [mid_s]
        for sup_wt in left_sups:
            nxt_pool: list[SimSession] = []
            k_charges = sup_cap_map[sup_wt]
            other_prot = set(left_sups) - {sup_wt}
            for st in cur_pool:
                # Try assigning sup_wt to the nearest buff-free mainland team(s)
                avail_t = [
                    t.team_id for t in st.s.teams
                    if t.unlocked and t.tile_id in home
                    and not st.team_has_supply(t.team_id) and not st.team_has_wm(t.team_id)
                ]
                avail_t.sort(key=lambda t: st.occ_path_cost(st.s.team(t).tile_id, sup_wt)[0])
                for tid in avail_t[:2]:
                    otm_to_wt = st.occ_path_cost(st.s.team(tid).tile_id, sup_wt)[0]
                    fly_wt = sup_wt in st.eng.flying_targets(st.s, tid) if st.s.teleport_scrolls > 0 else False
                    # Usually save the scroll for jumping FROM sup_wt INTO the peak L6 cluster,
                    # unless sup_wt itself is already adjacent to peak L6 and very far from tid!
                    for fly_in in ((False, True) if (fly_wt and otm_to_wt >= 120) else (False,)):
                        s2 = st.clone()
                        ok = (
                            s2.scroll_and_resolve(tid, sup_wt, wait_days_if_needed=True)
                            if fly_in
                            else s2.move_and_resolve(tid, sup_wt, wait_days_if_needed=True)
                        )
                        if not ok:
                            continue
                        drained = _drain_single_buff_team(
                            s2, tid, k_charges, mode="supply", allow_scroll=True, protected=other_prot
                        )
                        if drained is not None and not drained.team_has_supply(tid):
                            nxt_pool.append(drained)
            nxt_pool.sort(key=lambda x: -_eval_sim_food_eq(sim, x))
            cur_pool = nxt_pool[:3]
            if not cur_pool:
                break

        for fin_s in cur_pool:
            val = _eval_sim_food_eq(sim, fin_s)
            if best_final is None or val > best_final[0]:
                best_final = (val, tag, fin_s)

    if best_final is None:
        return None, {"error": "supply_drain_failed"}

    _, best_tag, best_sim = best_final
    diag = {
        "mode": best_tag,
        "day_end": best_sim.s.day,
        "wm_gained": best_sim.wm_gained,
        "supply_saved": best_sim.supply_saved,
        "total_otm": best_sim.total_otm,
        "scrolls_left": best_sim.s.teleport_scrolls,
    }
    return best_sim, diag
