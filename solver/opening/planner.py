"""Map-Agnostic Joint Pre-Bagua Steiner-Chord & Forward-Trail Opening Planner.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Jointly optimizes:
    wm_gained - lam * (pre_tax + pre_otm + ev_loss - camp_food + wakeup_otm) - post_wm_dp_loss - day_pen

Key structural innovations over v9/v10 Steiner-tree openings:
  1. Steiner-Anchored Live-Chord Multi-Team Trails:
     Starts from the exact Portal-Contracted Dreyfus-Wagner Steiner Tree (protecting
     minimum `pre_tax` and on-route Stage-1 camps), extracts all leaf/anchor waypoints,
     partitions them across K active teams (both true 3-team Day-8 parallel splits where
     every team is active AND 2-team low-backtrack splits), and executes every waypoint
     transition with live occupied-vs-fresh Dijkstra that keeps the Steiner backbone
     while AUTOMATICALLY replacing expensive dead-end twig backtracks (`>= 50f` OTM)
     with cheaper 0-OTM fresh ring chords!
  2. Zero-Backtrack WM-Anchor-Last Invariant:
     Every chosen WM tower is pinned as the final stop of its assigned team while other
     teams open nearby badge bosses, eliminating the `boss_anchor -> wm_tower -> boss`
     double-back!
  3. Exact Joint Pre-Bagua + Post-Bagua WM Coupling:
     Evaluates all WM towers (1-WM on each tower + 2-WM split, sc_pre=0/1, optional
     nearest Swiftness tower) using exact `solve_wm_scroll_dp` from each realized
     Bagua state.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
from math import inf
from typing import Any
import networkx as nx

from solver.core.model import MapModel, SimSession
from solver.macro.wm_planner import solve_coupled_2carrier_wm_dp, solve_wm_scroll_dp
from solver.opening.steiner_milp import (
    _compute_exact_prebagua_tax,
    _compute_tree_metrics,
    _day1_unlock_amounts,
    _extract_heavy_trunk,
    _rank_wm_towers,
    solve_exact_steiner_tree,
)


_INF_INT = 10**8


@dataclass(frozen=True)
class OpeningConfig:
    name: str
    wm_indices: tuple[int, ...]         # indices into ranked WM towers: (0,), (1,), (0, 1)
    use_scroll_phase_b: bool            # allow 1 Flying Raijin scroll in Phase B
    active_teams: tuple[int, ...]       # (0, 1, 2) or (1, 2)
    swift_idx: int | None = None        # None or index into nearest Swiftness towers
    otm_weight: float = 1.15            # relative weight of pre-Bagua OTM vs fresh pre_tax
    steiner_discount: float = 0.80      # discount on Steiner-tree fresh tiles (preserves min-tax backbone)
    day_weight: float = 120.0           # food-equivalent weight per Bagua day
    force_all_active: bool = True       # require all teams in active_teams to take >=1 waypoint
    grab_adj_camps: bool = True         # grab adjacent Stage-1 camps (+300f) en route
    end_boss_idx: int | None = None     # optional forced final badge boss index for WM coupling
    include_tree_camps: bool = True     # preserve Steiner-tree on-route Stage-1 camps as waypoints
    nearby_camp_radius: int = 0         # weave Stage-1 camps within <= radius hexes into exact Steiner tree
    pin_free_tail_rank: int | None = None  # pin rank-th farthest non-WM waypoint as a free team's final stop
    excluded_portals: tuple[int, ...] = ()  # exclude pairs during paving only
    paving_deadline: int | None = None
    held_indices: tuple[int, ...] | None = None
    defer_rations: bool = False
    entry_rank: int | None = None
    split_births: bool = False
    approach_rank: int = 0


def _merchant_cp_ok(sim: SimSession) -> bool:
    return sim.can_trade()


def _live_fresh_tile_weight(
    mm: MapModel,
    u: int,
    lam: float,
    *,
    camp_bonus: float = 22.0,
    wall_bonus: float = 0.45,
) -> float:
    """True pre-Bagua food-equivalent cost of occupying fresh tile `u`."""
    if u == mm.start_tile:
        return 0.0
    t = mm.d.tiles[u]
    pt = float(mm.pre_tax[u])
    if t.type == 306:
        return max(0.5, pt - camp_bonus)
    if t.type == 302:
        return pt
    if t.type == 305:
        return pt + float(mm.post_cost[u]) * 0.75
    ev_loss = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
    sup_pen = 16.0 if u in mm.supply_reserved_tiles else 0.0
    wall_touch = max(0, 6 - mm.G.degree(u))
    return max(1.0, pt + ev_loss + sup_pen - wall_bonus * wall_touch)


def _live_dijkstra_to_goals(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    src: int,
    goals: set[int],
    *,
    avoid: set[int],
    fresh_w: dict[int, float],
    steiner_nodes: set[int],
    steiner_discount: float,
    occ_step_cost: float,
    allow_portals: bool = True,
) -> tuple[float, list[tuple[int, int, bool]]]:
    """Shortest path on `mm.G` from `src` to nearest node in `goals`.

    Occupied tiles pay `occ_step_cost` (OTM); Steiner-tree fresh tiles pay
    `fresh_w[v] * steiner_discount`; non-Steiner fresh chord tiles pay `fresh_w[v]`.
    """
    if src in goals:
        return 0.0, []
    dist: dict[int, float] = {src: 0.0}
    par: dict[int, tuple[int, bool] | None] = {src: None}
    pq: list[tuple[float, int]] = [(0.0, src)]
    portals = mm.portals
    adj = mm.G

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-9:
            continue
        if u in goals:
            out: list[tuple[int, int, bool]] = []
            cur = u
            while par[cur] is not None:
                p, is_tp = par[cur]  # type: ignore[misc]
                out.append((p, cur, is_tp))
                cur = p
            out.reverse()
            return d, out
        for v in adj.neighbors(u):
            if v not in goals and v in avoid and v not in occ:
                continue
            if v in occ:
                w = occ_step_cost
            else:
                w = fresh_w[v] * (steiner_discount if v in steiner_nodes else 1.0)
            nd = d + w
            if nd + 1e-9 < dist.get(v, inf):
                dist[v] = nd
                par[v] = (u, False)
                heapq.heappush(pq, (nd, v))
        if allow_portals and u in portals:
            pb = portals[u]
            if pb in occ or pb in goals or pb not in avoid:
                nd = d + 0.05
                if nd + 1e-9 < dist.get(pb, inf):
                    dist[pb] = nd
                    par[pb] = (u, True)
                    heapq.heappush(pq, (nd, pb))
    return inf, []


def _pair_matrix_with_occ(
    mm: MapModel,
    occ: set[int] | frozenset[int],
    points: list[int],
    *,
    avoid: set[int],
    fresh_w: dict[int, float],
    steiner_nodes: set[int],
    steiner_discount: float,
    occ_step_cost: float,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
    """Pairwise live-weighted cost AND fresh-AP step count among `points` using portals."""
    cost_m: dict[tuple[int, int], float] = {}
    ap_m: dict[tuple[int, int], int] = {}
    pts_set = set(points)
    portals = mm.portals
    adj = mm.G
    for s in points:
        dist: dict[int, float] = {s: 0.0}
        aps: dict[int, int] = {s: 0}
        pq: list[tuple[float, int, int]] = [(0.0, 0, s)]
        while pq:
            d, ap, u = heapq.heappop(pq)
            if d > dist[u] + 1e-9:
                continue
            for v in adj.neighbors(u):
                if v not in pts_set and v in avoid and v not in occ:
                    continue
                if v in occ:
                    w = occ_step_cost
                    nap = ap
                else:
                    w = fresh_w[v] * (steiner_discount if v in steiner_nodes else 1.0)
                    nap = ap + 1
                nd = d + w
                if nd + 1e-9 < dist.get(v, inf):
                    dist[v] = nd
                    aps[v] = nap
                    heapq.heappush(pq, (nd, nap, v))
            if u in portals:
                pb = portals[u]
                if pb in occ or pb in pts_set or pb not in avoid:
                    nd = d + 0.05
                    if nd + 1e-9 < dist.get(pb, inf):
                        dist[pb] = nd
                        aps[pb] = ap
                        heapq.heappush(pq, (nd, ap, pb))
        for t in points:
            cost_m[(s, t)] = dist.get(t, inf)
            ap_m[(s, t)] = aps.get(t, _INF_INT)
    return cost_m, ap_m


def _partition_steiner_trails(
    mm: MapModel,
    sim: SimSession,
    active_teams: tuple[int, ...],
    reg_terms: list[int],
    leaf_terms: list[int],
    wm_towers_chosen: list[int],
    leaf_anchors: dict[int, int],
    *,
    avoid: set[int],
    fresh_w: dict[int, float],
    steiner_nodes: set[int],
    steiner_discount: float,
    occ_step_cost: float,
    day_weight: float,
    force_all_active: bool,
    pin_free_tail_rank: int | None = None,
) -> tuple[dict[int, list[tuple[str, int]]], dict[int, int | None]]:
    """Partition Phase-A waypoints into K ordered Steiner-anchored forward trails.

    Crucially uses exact live `occ` entry cost AND AP makespan, and enforces that:
      - Every chosen WM tower is pinned as the FINAL stop of a distinct team (0f WM backtrack!).
      - When `force_all_active=True`, every team in `active_teams` gets >=1 waypoint so T0
        never sleeps behind a portal bottleneck while T1/T2 miss Day-8 Bagua!
    """
    occ = sim.s.occupied_tiles
    wm_set = set(wm_towers_chosen)
    items: list[tuple[str, int]] = [("REG", u) for u in reg_terms if u != mm.start_tile and u not in occ]
    for lt in leaf_terms:
        if lt in wm_set:
            if lt not in occ:
                items.append(("LEAF", lt))
        else:
            if lt not in occ and not any(nb in occ for nb in mm.G.neighbors(lt)):
                items.append(("LEAF", lt))

    proxy: dict[tuple[str, int], int] = {}
    for kind, u in items:
        if kind == "REG":
            proxy[(kind, u)] = u
        else:
            proxy[(kind, u)] = leaf_anchors.get(u, u)

    team_starts = {tid: sim.s.team(tid).tile_id for tid in active_teams}
    pts = sorted(set(team_starts.values()) | set(proxy.values()))
    cost_m, ap_m = _pair_matrix_with_occ(
        mm, occ, pts, avoid=avoid, fresh_w=fresh_w,
        steiner_nodes=steiner_nodes, steiner_discount=steiner_discount, occ_step_cost=occ_step_cost,
    )

    K = len(active_teams)
    non_wm = [it for it in items if not (it[0] == "LEAF" and it[1] in wm_set)]
    wm_items = [("LEAF", w) for w in wm_towers_chosen if ("LEAF", w) in items]

    pinned_free_item: tuple[str, int] | None = None
    if pin_free_tail_rank is not None and len(wm_items) < K and non_wm:
        d_s0 = mm.bfs_dist(mm.start_tile, use_tp=False)
        outer_camps = set(mm.camps) - steiner_nodes
        def _outer_key(it: tuple[str, int]) -> tuple[int, int, int]:
            p = proxy[it]
            dp = mm.bfs_dist(p, use_tp=False)
            near_c = min((dp.get(c, 999) for c in outer_camps), default=999)
            return (d_s0.get(p, 0), -near_c, -p)
        ranked_non_wm = sorted(non_wm, key=_outer_key, reverse=True)
        if pin_free_tail_rank < len(ranked_non_wm):
            pinned_free_item = ranked_non_wm[pin_free_tail_rank]

    def eval_routes(routes: list[list[tuple[str, int]]]) -> float:
        tot_w = 0.0
        max_ap = 0
        empty_pen = 0.0
        for ti, r in enumerate(routes):
            if not r:
                if force_all_active:
                    empty_pen += 600.0
                continue
            cur = team_starts[active_teams[ti]]
            ap = 0
            for it in r:
                p = proxy[it]
                tot_w += cost_m[(cur, p)]
                ap += ap_m[(cur, p)]
                cur = p
            if ap > max_ap:
                max_ap = ap
        est_days = (max_ap + 5) // 6
        return tot_w + day_weight * est_days + 3.0 * max_ap + empty_pen

    wm_team_perms = list(itertools.permutations(range(K), len(wm_items))) if wm_items else [()]
    best_overall = None

    for wm_perm in wm_team_perms:
        free_slots = [ti for ti in range(K) if ti not in wm_perm]
        free_tail_choices: list[int | None] = (
            free_slots if (pinned_free_item is not None and free_slots) else [None]
        )
        for ft_ti in free_tail_choices:
            tail_wm: list[tuple[str, int] | None] = [None] * K
            for wi, ti in enumerate(wm_perm):
                tail_wm[ti] = wm_items[wi]
            tail_locked: list[tuple[str, int] | None] = list(tail_wm)
            if ft_ti is not None and pinned_free_item is not None:
                tail_locked[ft_ti] = pinned_free_item

            # Seed initial routes; if force_all_active, give any empty team its closest non-WM item first!
            routes: list[list[tuple[str, int]]] = [
                [tail_locked[ti]] if tail_locked[ti] is not None else [] for ti in range(K)
            ]
            rest = [it for it in non_wm if it != pinned_free_item or ft_ti is None]

            if force_all_active:
                for ti in range(K):
                    if not routes[ti] and rest:
                        best_it = min(rest, key=lambda it: (cost_m[(team_starts[active_teams[ti]], proxy[it])], it[1]))
                        routes[ti].insert(0, best_it)
                        rest.remove(best_it)

            while rest:
                best_ins = None
                for it in rest:
                    p = proxy[it]
                    cands = []
                    for ti in range(K):
                        r = routes[ti]
                        max_pos = len(r) - (1 if tail_locked[ti] is not None else 0)
                        for pos in range(max_pos + 1):
                            prev_u = team_starts[active_teams[ti]] if pos == 0 else proxy[r[pos - 1]]
                            nxt_u = proxy[r[pos]] if pos < len(r) else None
                            delta = cost_m[(prev_u, p)] + (
                                cost_m[(p, nxt_u)] - cost_m[(prev_u, nxt_u)] if nxt_u is not None else 0.0
                            )
                            cands.append((delta, ti, pos))
                    cands.sort()
                    regret = (cands[1][0] - cands[0][0]) if len(cands) > 1 else 0.0
                    rank = (regret, -cands[0][0], -it[1])
                    if best_ins is None or rank > best_ins[0]:
                        best_ins = (rank, it, cands[0])
                assert best_ins is not None
                _, chosen_it, (_, ti, pos) = best_ins
                routes[ti].insert(pos, chosen_it)
                rest.remove(chosen_it)

            cur_sc = eval_routes(routes)
            for _ in range(36):
                improved = False
                for ti in range(K):
                    lim_i = len(routes[ti]) - (1 if tail_locked[ti] is not None else 0)
                    for idx in range(lim_i):
                        it = routes[ti][idx]
                        r_src = routes[ti][:idx] + routes[ti][idx + 1 :]
                        for tj in range(K):
                            base_j = r_src if tj == ti else routes[tj]
                            lim_j = len(base_j) - (1 if tail_locked[tj] is not None else 0)
                            for pos in range(lim_j + 1):
                                if tj == ti and pos == idx:
                                    continue
                                cand_r = list(routes)
                                cand_r[ti] = r_src
                                cand_r[tj] = base_j[:pos] + [it] + base_j[pos:]
                                sc = eval_routes(cand_r)
                                if sc + 1e-6 < cur_sc:
                                    routes, cur_sc, improved = cand_r, sc, True
                                    break
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    continue
                # Cross-team swaps of non-locked items
                for ti in range(K):
                    lim_i = len(routes[ti]) - (1 if tail_locked[ti] is not None else 0)
                    for tj in range(ti + 1, K):
                        lim_j = len(routes[tj]) - (1 if tail_locked[tj] is not None else 0)
                        for a in range(lim_i):
                            for b in range(lim_j):
                                cand_r = list(routes)
                                ra = list(routes[ti])
                                rb = list(routes[tj])
                                ra[a], rb[b] = rb[b], ra[a]
                                cand_r[ti], cand_r[tj] = ra, rb
                                sc = eval_routes(cand_r)
                                if sc + 1e-6 < cur_sc:
                                    routes, cur_sc, improved = cand_r, sc, True
                                    break
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    continue
                # Intra-route 2-opt
                for ti in range(K):
                    lim_i = len(routes[ti]) - (1 if tail_locked[ti] is not None else 0)
                    for a in range(lim_i):
                        for b in range(a + 2, lim_i + 1):
                            cand_r = list(routes)
                            cand_r[ti] = routes[ti][:a] + routes[ti][a:b][::-1] + routes[ti][b:]
                            sc = eval_routes(cand_r)
                            if sc + 1e-6 < cur_sc:
                                routes, cur_sc, improved = cand_r, sc, True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if not improved:
                    break

            if best_overall is None or cur_sc < best_overall[0]:
                best_overall = (cur_sc, routes, tail_wm)

    assert best_overall is not None
    _, best_routes, best_tails = best_overall
    trails = {active_teams[ti]: best_routes[ti] for ti in range(K)}
    wm_end = {active_teams[ti]: (best_tails[ti][1] if best_tails[ti] is not None else None) for ti in range(K)}
    return trails, wm_end


def _run_day1_relay(
    mm: MapModel,
    sim: SimSession,
    trunk: list[int],
    portal_edges: set[tuple[int, int]],
) -> None:
    """Execute Day-1 BUY_LEVEL frontier relay along `trunk` (multiple-of-100 BUY_LEVEL)."""
    t1_exp_req, _ = _day1_unlock_amounts(mm)

    def walk_trunk(tid: int, idx: int) -> int:
        while idx < len(trunk):
            u = trunk[idx]
            prev = sim.s.team(tid).tile_id
            if (prev, u) in portal_edges:
                if not sim.fixed_teleport(tid, prev, wait_days_if_needed=False):
                    break
                idx += 1
                continue
            if u in sim.s.occupied_tiles:
                if not sim.move_to_occupied(tid, u, wait_days_if_needed=False):
                    break
                idx += 1
                continue
            ap_need = int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)
            if ap_need > 0 and sim.team_ap_avail(tid) < ap_need:
                break
            if mm.d.tiles[u].type == 302 and not _merchant_cp_ok(sim):
                break
            if not sim.move_and_resolve(tid, u, wait_days_if_needed=False):
                break
            idx += 1
            if idx < len(trunk) and (u, trunk[idx]) in portal_edges:
                if sim.s.team(tid).tile_id == trunk[idx] or sim.fixed_teleport(tid, u, wait_days_if_needed=False):
                    idx += 1
        return idx

    def _maybe_frontier_step(tid: int, cur_idx: int, buy_amt: int) -> None:
        """Legal Day-1 0-AP frontier step onto trunk[cur_idx] right before BUY_LEVEL spawns the next team."""
        if buy_amt <= 0 or cur_idx >= len(trunk):
            return
        cur_teams = sum(1 for tm in sim.s.teams if tm.unlocked)
        after_lv = sim.eng.level_for_exp(sim.s.exp + buy_amt)
        if int(mm.d.level_row(after_lv)["team_count"]) <= cur_teams:
            return
        nxt = trunk[cur_idx]
        prev = sim.s.team(tid).tile_id
        if nxt in sim.s.occupied_tiles or (prev, nxt) in portal_edges:
            return
        if nxt not in mm.G.neighbors(prev):
            return
        sim.step_onto_frontier(tid, nxt)

    idx = 1
    idx = walk_trunk(0, idx)
    from solver.core.economics import purchase_to_threshold
    need_t1 = purchase_to_threshold(sim, t1_exp_req)
    if need_t1 > 0:
        _maybe_frontier_step(0, idx, need_t1)
        sim.buy_level(0, need_t1)
    if 1 in sim.s.unlocked_team_ids:
        idx = walk_trunk(1, idx)
    rem_buy = mm.purchase_exp - sim.purchased
    if rem_buy > 0:
        _maybe_frontier_step(1, idx, rem_buy)
        sim.buy_level(1, rem_buy)
    if 2 in sim.s.unlocked_team_ids:
        idx = walk_trunk(2, idx)
    sim.end_day()


def _badge_leg(sim, tid, target, allow_scroll):
    """Compare actual transits, including a legal flight to an owned portal."""
    actor = sim.s.team(tid)
    mm = sim.mm
    choices = []
    if allow_scroll and sim.s.teleport_scrolls:
        reachable = sim.eng.flying_targets(sim.s, tid)
        if target in reachable:
            choices.append((0, target))
        for gate in sorted(reachable & sim.s.occupied_tiles & mm.portals.keys()):
            cost, path = sim.occ_path_cost(mm.portals[gate], target)
            if path:
                choices.append((cost, gate))
    ordinary, ops = sim.occ_portal_plan(actor.tile_id, target)
    if ops is not None:
        choices.append((ordinary, None))
    best = None
    for _, landing in choices:
        child = sim.clone()
        if landing is None:
            ok = child.execute_occ_portal_capture(tid, target, wait_days_if_needed=True)
        elif landing == target:
            ok = child.scroll_and_resolve(tid, target)
        else:
            ok = (child.scroll_reposition(tid, landing)
                  and child.fixed_teleport(tid, landing)
                  and child.move_and_resolve(tid, target))
        if not ok:
            continue
        score = (child.wm_gained + mm.max_normal_wm * child.team_wm_remaining(tid)
                 - mm.marginal_ev_cutoff * (child.total_otm + (0 if landing == target
                                                                else sim.eng._move_unoccupied)))
        if best is None or score > best[0]:
            best = score, child
    return best[1] if best else None


def _execute_phase_b_exact(
    mm: MapModel,
    sim: SimSession,
    wm_owners: list[tuple[int, int]],
    held_bosses: set[int],
    *,
    allow_scroll: bool,
    end_boss: int | None = None,
) -> bool:
    """Exact Phase-B WM boss harvest with optional forced ending badge boss."""
    for tid, wt in wm_owners:
        if wt not in sim.s.occupied_tiles:
            if not sim.execute_occ_portal_capture(tid, wt, wait_days_if_needed=True):
                return False

    rem = sorted(b for b in held_bosses if b not in sim.s.occupied_tiles)
    if not rem:
        return True

    wm_tids = [tid for tid, _ in wm_owners]
    best_plan = None
    best_cost = _INF_INT
    for assign in itertools.product(wm_tids, repeat=len(rem)):
        by_t: dict[int, list[int]] = {tid: [] for tid in wm_tids}
        for b, tid in zip(rem, assign):
            by_t[tid].append(b)
        perms = [list(itertools.permutations(by_t[tid])) for tid in wm_tids]
        for combo in itertools.product(*perms):
            if end_boss is not None and len(wm_tids) == 1:
                if not combo[0] or combo[0][-1] != end_boss:
                    continue
            steps = [(tid, b) for tid, seq in zip(wm_tids, combo) for b in seq]
            # Reprice after each kill. A newly claimed boss can change which
            # frontier or portal belongs to the carrier's physical component.
            for index in ([-1, *range(len(steps))] if allow_scroll and sim.s.teleport_scrolls else [-1]):
                trial = sim
                for i, (tid, b) in enumerate(steps):
                    trial = _badge_leg(trial, tid, b, i == index)
                    if trial is None:
                        break
                if trial is None:
                    continue
                bonus = trial.wm_gained + sum(trial.team_wm_remaining(t) for t in wm_tids) * mm.max_normal_wm
                spent = sim.s.food - trial.s.food + trial.rollover_food - sim.rollover_food
                eff = spent - bonus / mm.marginal_ev_cutoff
                if eff < best_cost:
                    best_cost = eff
                    best_plan = trial

    if best_plan is None:
        return False
    sim.__dict__.update(best_plan.__dict__)
    return True


def _score_coupled_opening(mm: MapModel, sim: SimSession, cfg_name: str) -> dict[str, Any]:
    """Compute exact coupled opening value (pre-Bagua + post-Bagua WM DP + wakeup + Bagua day)."""
    lam = mm.marginal_ev_cutoff
    exact_pre_tax = _compute_exact_prebagua_tax(mm, sim.lines)
    ev_loss_occ = 0.0
    for u in sim.s.occupied_tiles:
        if u == mm.start_tile:
            continue
        t = mm.d.tiles[u]
        if t.type == 305:
            ev_loss_occ += mm.post_cost[u] * 0.5
        elif t.type not in (306, 302, 202, 901):
            ev_loss_occ += max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)

    rem_camps = set(mm.camps) - sim.s.occupied_tiles
    free_teams = [t.team_id for t in sim.s.teams if not sim.team_has_wm(t.team_id)]
    # Exact wakeup drag: if a free team is stuck far behind an intra-component portal from all unclaimed camps
    wakeup_otm = 0
    for tid in free_teams:
        pos = sim.s.team(tid).tile_id
        d_pos = mm.bfs_dist(pos, use_tp=True)
        near_c = min((d_pos.get(c, 999) for c in rem_camps), default=0)
        if near_c >= 20:
            # Estimate occupied walk to nearest frontier facing a camp
            occ = sim.s.occupied_tiles
            best_f = min(
                (sim.occ_portal_plan(pos, u)[0] for u in occ if any(nb not in occ for nb in mm.G.neighbors(u)) and min(mm.bfs_dist(u, use_tp=True).get(c, 999) for c in rem_camps) <= 15),
                default=0,
            )
            wakeup_otm += min(best_f, 160)

    carriers = [t.team_id for t in sim.s.teams if sim.team_has_wm(t.team_id)]
    taken_wts = [w for w, _ in mm.wm_towers if w in sim.s.occupied_tiles]
    post_wm_dp_loss = 0.0
    if len(carriers) == 1 and len(taken_wts) == 1:
        c1 = carriers[0]
        dp_res = solve_wm_scroll_dp(
            mm,
            pre_wt=taken_wts[0],
            init_scrolls=sim.s.teleport_scrolls,
            init_rem_charges=sim.team_wm_remaining(c1),
            start_pos_c1=sim.s.team(c1).tile_id,
        )
        post_wm_dp_loss = float(dp_res["by_pre_wt"][taken_wts[0]]["min_loss_exp"])
    elif len(carriers) == 2:
        c1, c2 = carriers[0], carriers[1]
        rem_sup = set(mm.wm_super_targets) - sim.s.occupied_tiles
        dp2 = solve_coupled_2carrier_wm_dp(
            mm,
            sim.s.team(c1).tile_id,
            sim.team_wm_remaining(c1),
            sim.s.team(c2).tile_id,
            sim.team_wm_remaining(c2),
            init_scrolls=sim.s.teleport_scrolls,
            remaining_supers=rem_sup,
        )
        post_wm_dp_loss = float(dp2["min_loss_exp"])

    net_pre_exp = sim.wm_gained + lam * (sim.camp_food_gained - exact_pre_tax - sim.total_otm - ev_loss_occ)
    bagua_day = sim.bagua_day or sim.s.day
    day_pen_exp = max(0, bagua_day - 8) * 28.0 + (45.0 if len(free_teams) < 2 else 0.0)
    # A stranded stack either pays a charged exit or accepts weaker local targets.
    exit_loss = 0
    for tid in carriers:
        tm = sim.s.team(tid)
        local = mm.comp_nodes[mm.mg.component_of[tm.tile_id]] - sim.s.occupied_tiles
        top = sorted((mm.wm_bonus[u] for u in local), reverse=True)[:tm.war_merit]
        exit_loss += min(mm.max_normal_wm, max(0, tm.war_merit * mm.max_normal_wm - sum(top)))
    coupled_exp = net_pre_exp - max(exit_loss, post_wm_dp_loss) - lam * wakeup_otm - day_pen_exp

    return {
        "variant": cfg_name,
        "bagua_day": bagua_day,
        "occ_at_bagua": len(sim.s.occupied_tiles),
        "food_at_bagua": sim.s.food,
        "pre_tax_exact": exact_pre_tax,
        "otm_at_bagua": sim.total_otm,
        "ev_loss_est": round(ev_loss_occ, 1),
        "wm_at_bagua": sim.wm_gained,
        "wm_rem_at_bagua": sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams),
        "camp_at_bagua": sim.camp_food_gained,
        "scrolls_left": sim.s.teleport_scrolls,
        "free_teams": free_teams,
        "team_positions": [t.tile_id for t in sim.s.teams],
        "team_ap": [sim.team_ap_avail(t.team_id) for t in sim.s.teams],
        "wakeup_otm_est": wakeup_otm,
        "post_wm_dp_loss": round(post_wm_dp_loss, 2),
        "net_pre_score": round(net_pre_exp, 2),
        "coupled_exp": round(coupled_exp, 2),
    }


def build_opening(
    mm: MapModel,
    cfg: OpeningConfig,
    *,
    steiner_cache: dict[tuple, dict[str, Any] | None] | None = None,
    prefix: SimSession | None = None,
) -> tuple[SimSession | None, dict[str, Any]]:
    """Build a single v11 Steiner-Chord low-OTM Pre-Bagua opening."""
    ranked_wms = _rank_wm_towers(mm)
    if any(i >= len(ranked_wms) for i in cfg.wm_indices):
        return None, {"variant": cfg.name, "error": "wm_idx_oob"}
    chosen_wms = [ranked_wms[i][0] for i in cfg.wm_indices]
    held_bosses = set(mm.badge_bosses) if chosen_wms else set()
    if cfg.held_indices is not None:
        held_bosses &= {mm.badge_bosses[i] for i in cfg.held_indices}
    if cfg.entry_rank is not None and prefix is None:
        from solver.opening.branch_births import gateways
        from solver.opening.corridors import departures
        gates = gateways(mm)
        if not 0 <= cfg.entry_rank < len(gates):
            return None, {"variant": cfg.name, "error": "no_entry"}
        try:
            state = departures(mm, gates[cfg.entry_rank], split=cfg.split_births,
                               variant=cfg.approach_rank, hold=held_bosses,
                               tower=next(iter(chosen_wms), None))
        except nx.NetworkXNoPath:
            state = None
        if state is None:
            return None, {"variant": cfg.name, "error": "no_corridor"}
        return state, _score_coupled_opening(mm, state, cfg.name)

    chosen_swift: int | None = None
    if cfg.swift_idx is not None:
        d_s0 = mm.bfs_dist(mm.start_tile, use_tp=False)
        sws = sorted(mm.swift_towers, key=lambda x: (d_s0.get(x[0], 999), x[0]))
        if cfg.swift_idx >= len(sws):
            return None, {"variant": cfg.name, "error": "swift_idx_oob"}
        chosen_swift = sws[cfg.swift_idx][0]

    reg_terms = sorted((set(mm.badges) - held_bosses) | ({chosen_swift} if chosen_swift is not None else set()))
    leaf_terms = sorted(held_bosses | set(chosen_wms))

    d_start_notp = mm.bfs_dist(mm.start_tile, use_tp=False)
    early_merch_avoid = {u for u in mm.merchants if d_start_notp.get(u, 999) <= 5 and u not in reg_terms}
    avoid_base = (
        (set(mm.bosses) - set(mm.badge_bosses))
        | set(mm.trainings)
        | (set(dict(mm.supply_towers)) if cfg.defer_rations else set())
        | ({w for w, _ in mm.wm_towers} - set(chosen_wms))
        | set(cfg.excluded_portals)
        | {mm.portals[u] for u in cfg.excluded_portals}
    )
    phase_a_avoid = avoid_base | set(leaf_terms) | early_merch_avoid

    lam = mm.marginal_ev_cutoff
    fresh_w = {u: _live_fresh_tile_weight(mm, u, lam) for u in mm.G.nodes}

    ckey = (mm.fingerprint, tuple(reg_terms), tuple(leaf_terms), tuple(sorted(avoid_base)))
    if steiner_cache is not None and ckey in steiner_cache:
        st = steiner_cache[ckey]
    else:
        st = solve_exact_steiner_tree(mm, reg_terms, leaf_terms, avoid=avoid_base, allow_portals=True)
        if steiner_cache is not None:
            steiner_cache[ckey] = st
    if st is None:
        return None, {"variant": cfg.name, "error": "steiner_infeasible"}

    # Optionally weave Stage-1 camps within <= nearby_camp_radius hexes directly into the exact Steiner tree!
    if cfg.nearby_camp_radius > 0:
        base_nodes = set(st["tree_nodes"])
        extra_camps: set[int] = set()
        for c in mm.camps:
            if c in base_nodes or c in avoid_base or c in leaf_terms:
                continue
            dc = mm.bfs_dist(c, use_tp=True)
            if min((dc.get(u, 999) for u in base_nodes), default=999) <= cfg.nearby_camp_radius:
                extra_camps.add(c)
        if extra_camps:
            reg_terms_w = sorted(set(reg_terms) | extra_camps)
            ckey2 = (mm, tuple(reg_terms_w), tuple(leaf_terms), tuple(sorted(avoid_base)))
            if steiner_cache is not None and ckey2 in steiner_cache:
                st2 = steiner_cache[ckey2]
            else:
                st2 = solve_exact_steiner_tree(mm, reg_terms_w, leaf_terms, avoid=avoid_base, allow_portals=True)
                if steiner_cache is not None:
                    steiner_cache[ckey2] = st2
            if st2 is not None:
                st = st2
                reg_terms = reg_terms_w

    steiner_nodes: set[int] = set(st["tree_nodes"])
    leaf_anchors: dict[int, int] = dict(st["leaf_anchors"])
    _, sub_steps, _ = _compute_tree_metrics(mm.start_tile, st["children"], st["portal_edges"])
    trunk = _extract_heavy_trunk(mm, mm.start_tile, st["children"], st["portal_edges"], sub_steps, priority_node=chosen_swift)

    # Preserve on-route Stage-1 camps inside the Steiner tree as regular waypoints so we never miss +300f camps!
    if cfg.include_tree_camps:
        tree_camps = sorted(u for u in steiner_nodes if u in mm.camps)
        reg_terms_exec = sorted(set(reg_terms) | set(tree_camps))
    else:
        reg_terms_exec = list(reg_terms)

    # DAY 1 RELAY
    sim = prefix.clone() if prefix is not None else SimSession(mm)
    if prefix is None:
        _run_day1_relay(mm, sim, trunk, st["portal_edges"])

    if not set(cfg.active_teams).issubset(sim.s.unlocked_team_ids):
        return None, {"variant": cfg.name, "error": "teams_locked"}
    occ_step_cost = float(mm.eng._move_occupied) * cfg.otm_weight
    trails, team_wm_end = _partition_steiner_trails(
        mm,
        sim,
        cfg.active_teams,
        reg_terms_exec,
        leaf_terms,
        chosen_wms,
        leaf_anchors,
        avoid=phase_a_avoid,
        fresh_w=fresh_w,
        steiner_nodes=steiner_nodes,
        steiner_discount=cfg.steiner_discount,
        occ_step_cost=occ_step_cost,
        day_weight=cfg.day_weight,
        force_all_active=cfg.force_all_active,
        pin_free_tail_rank=cfg.pin_free_tail_rank,
    )

    camp_set = set(mm.camps)
    cur_path: dict[int, list[tuple[int, int, bool]]] = {tid: [] for tid in cfg.active_teams}
    exec_order = tuple(sorted(cfg.active_teams, reverse=True))

    def target_done(kind: str, u: int) -> bool:
        occ = sim.s.occupied_tiles
        if kind == "REG":
            return u in occ
        return u in occ or any(nb in occ for nb in mm.G.neighbors(u))

    def phase_a_done() -> bool:
        occ = sim.s.occupied_tiles
        for r in reg_terms:
            if r not in occ:
                return False
        for lt in leaf_terms:
            if lt not in occ and not any(nb in occ for nb in mm.G.neighbors(lt)):
                return False
        return True

    max_days = min(cfg.paving_deadline or mm.s2_end, mm.playable_days)
    while not sim.eng.has_bagua(sim.s) and not phase_a_done() and sim.s.day <= max_days:
        for _ in range(90):
            prog = False
            step_order = sorted(exec_order, key=lambda t: (-sim.team_ap_avail(t), -t))
            for tid in step_order:
                if sim.eng.has_bagua(sim.s) or phase_a_done():
                    break
                occ = sim.s.occupied_tiles
                q = trails[tid]
                while q:
                    kind, u = q[0]
                    is_my_wm = (kind == "LEAF" and u == team_wm_end.get(tid))
                    if is_my_wm:
                        if u in mm.G.neighbors(sim.s.team(tid).tile_id):
                            q.pop(0)
                            cur_path[tid] = []
                            continue
                        break
                    if target_done(kind, u):
                        q.pop(0)
                        cur_path[tid] = []
                        continue
                    break
                if not q:
                    continue

                if cfg.grab_adj_camps:
                    pos = sim.s.team(tid).tile_id
                    adj_c = [v for v in mm.G.neighbors(pos) if v in camp_set and v not in occ]
                    if adj_c and sim.can_afford_now(tid, adj_c[0]):
                        if sim.move_and_resolve(tid, adj_c[0], wait_days_if_needed=False):
                            cur_path[tid] = []
                            prog = True
                            continue

                kind, u = q[0]
                goals = {u} if kind == "REG" else {nb for nb in mm.G.neighbors(u) if nb in occ or nb not in phase_a_avoid}
                if not goals:
                    continue

                if not cur_path[tid]:
                    _, p = _live_dijkstra_to_goals(
                        mm,
                        occ,
                        sim.s.team(tid).tile_id,
                        goals,
                        avoid=phase_a_avoid,
                        fresh_w=fresh_w,
                        steiner_nodes=steiner_nodes,
                        steiner_discount=cfg.steiner_discount,
                        occ_step_cost=occ_step_cost,
                        allow_portals=True,
                    )
                    cur_path[tid] = p

                if not cur_path[tid]:
                    continue

                acted = False
                # Anti-leapfrog streak: advance contiguous 0-OTM fresh steps along this team's corridor
                # before yielding so two teams sharing an opening trunk never alternate 1-for-1 (-10f/step)!
                while cur_path[tid] and not sim.eng.has_bagua(sim.s) and not phase_a_done():
                    occ = sim.s.occupied_tiles
                    step_acted = False
                    for step_i, (a, b, is_tp) in enumerate(cur_path[tid]):
                        if is_tp:
                            if sim.s.team(tid).tile_id == b or sim.fixed_teleport(tid, a, wait_days_if_needed=False):
                                cur_path[tid] = cur_path[tid][step_i + 1 :]
                                acted = True
                                step_acted = True
                            break
                        if b not in occ:
                            if mm.d.tiles[b].type == 302 and not _merchant_cp_ok(sim):
                                break
                            was_adj = b in mm.G.neighbors(sim.s.team(tid).tile_id)
                            if sim.can_afford_now(tid, b) and sim.move_and_resolve(tid, b, wait_days_if_needed=False):
                                cur_path[tid] = cur_path[tid][step_i + 1 :]
                                acted = True
                                step_acted = True
                                if not was_adj:
                                    # Stop streak after an OTM jump so path stays fresh
                                    step_acted = False
                            break
                        if step_i == len(cur_path[tid]) - 1:
                            if sim.move_to_occupied(tid, b, wait_days_if_needed=False):
                                cur_path[tid] = []
                                acted = True
                            break
                    if not step_acted:
                        break
                    # Yield once current waypoint completes or team is out of AP
                    if target_done(kind, u) or sim.team_ap_avail(tid) <= 0:
                        break
                if acted:
                    prog = True
                    # Invalidate other teams' cached paths that depended on tiles just occupied
                    occ_now = sim.s.occupied_tiles
                    for ot in cfg.active_teams:
                        if ot != tid and cur_path[ot]:
                            if any(b in occ_now for _, b, _ in cur_path[ot]):
                                cur_path[ot] = []
                else:
                    cur_path[tid] = []
            if not prog or sim.eng.has_bagua(sim.s) or phase_a_done():
                break
        if not sim.eng.has_bagua(sim.s) and not phase_a_done():
            if sim.s.day >= max_days:
                break
            sim.end_day()

    if not phase_a_done():
        return None, {"variant": cfg.name, "error": f"phase_a_incomplete_D{sim.s.day}"}

    # PHASE B: Exact multi-carrier WM harvest
    if chosen_wms and not sim.eng.has_bagua(sim.s):
        wm_owners: list[tuple[int, int]] = []
        used_t: set[int] = set()
        for wt in chosen_wms:
            pref = next((t for t, w_e in team_wm_end.items() if w_e == wt and t not in used_t), None)
            if pref is not None:
                bt = pref
            else:
                cands = [t for t in cfg.active_teams if t not in used_t] or [t for t in (0, 1, 2) if t not in used_t]
                bt = min(cands, key=lambda t: sim.occ_portal_plan(sim.s.team(t).tile_id, wt)[0])
            wm_owners.append((bt, wt))
            used_t.add(bt)
        end_boss_tile = None
        if cfg.end_boss_idx is not None:
            bs = sorted(mm.badge_bosses)
            if cfg.end_boss_idx < len(bs):
                end_boss_tile = bs[cfg.end_boss_idx]
        if not _execute_phase_b_exact(
            mm, sim, wm_owners, held_bosses, allow_scroll=cfg.use_scroll_phase_b, end_boss=end_boss_tile
        ):
            return None, {"variant": cfg.name, "error": f"phase_b_failed_D{sim.s.day}"}

    if not sim.eng.has_bagua(sim.s):
        return None, {"variant": cfg.name, "error": f"no_bagua_D{sim.s.day}"}

    meta = _score_coupled_opening(mm, sim, cfg.name)
    return sim, meta


def default_opening_configs(mm: MapModel) -> list[OpeningConfig]:
    """Generate a comprehensive, map-agnostic suite of Steiner-Chord v11 Pre-Bagua configs."""
    cfgs: list[OpeningConfig] = []
    n_wm = len(mm.wm_towers)
    n_bb = len(mm.badge_bosses)
    n_sw = len(mm.swift_towers)

    for wi in range(n_wm):
        wtag = f"wm1_{wi}"
        for sc in (True, False):
            stag = "sc" if sc else "nosc"
            # True 3-team Day-8/9 parallel openings with sharp Steiner backbone (0 pre-tax bloat!)
            for ow, sd, ncr in (
                (1.10, 0.35, 0),
                (1.10, 0.35, 3),
                (1.40, 0.45, 3),
                (1.15, 0.65, 0),
                (1.50, 0.78, 0),
            ):
                ctag = f"_nc{ncr}" if ncr > 0 else ""
                cfgs.append(
                    OpeningConfig(
                        name=f"v11_{wtag}_{stag}_3t_ow{int(ow*100)}_sd{int(sd*100)}{ctag}",
                        wm_indices=(wi,),
                        use_scroll_phase_b=sc,
                        active_teams=(0, 1, 2),
                        otm_weight=ow,
                        steiner_discount=sd,
                        day_weight=140.0,
                        force_all_active=True,
                        nearby_camp_radius=ncr,
                    )
                )
            # 2-team low-backtrack chord openings (T0 banks 18 AP!) + outer free-leaf alignment
            for ow, sd, ncr, pft in (
                (1.10, 0.35, 0, None),
                (1.10, 0.35, 3, None),
                (1.10, 0.35, 0, 0),
                (1.10, 0.35, 0, 1),
                (1.10, 0.35, 3, 0),
                (1.10, 0.35, 3, 1),
                (1.10, 0.72, 0, None),
                (1.55, 0.80, 0, None),
            ):
                ctag = f"_nc{ncr}" if ncr > 0 else ""
                ftag = f"_ft{pft}" if pft is not None else ""
                cfgs.append(
                    OpeningConfig(
                        name=f"v11_{wtag}_{stag}_2t_ow{int(ow*100)}_sd{int(sd*100)}{ctag}{ftag}",
                        wm_indices=(wi,),
                        use_scroll_phase_b=sc,
                        active_teams=(1, 2),
                        otm_weight=ow,
                        steiner_discount=sd,
                        day_weight=110.0,
                        force_all_active=True,
                        nearby_camp_radius=ncr,
                        pin_free_tail_rank=pft,
                    )
                )
            # Explicit end-boss alignment (3t & 2t) for post-Bagua WM coupling
            for eb in range(n_bb):
                cfgs.append(
                    OpeningConfig(
                        name=f"v11_{wtag}_{stag}_3t_eb{eb}",
                        wm_indices=(wi,),
                        use_scroll_phase_b=sc,
                        active_teams=(0, 1, 2),
                        otm_weight=1.15,
                        steiner_discount=0.35,
                        day_weight=140.0,
                        force_all_active=True,
                        end_boss_idx=eb,
                        nearby_camp_radius=3,
                    )
                )
            # Swiftness tower Day-1 boost (tests both nearest Swiftness towers if available!)
            for sw_i in range(min(2, n_sw)):
                cfgs.append(
                    OpeningConfig(
                        name=f"v11_{wtag}_{stag}_3t_sw{sw_i}",
                        wm_indices=(wi,),
                        use_scroll_phase_b=sc,
                        active_teams=(0, 1, 2),
                        swift_idx=sw_i,
                        otm_weight=1.15,
                        steiner_discount=0.35,
                        day_weight=140.0,
                        force_all_active=True,
                        nearby_camp_radius=3,
                    )
                )

    # 2-WM split (both WM towers pre-Bagua -> minimal WM OTM!)
    if n_wm >= 2:
        for sc in (True, False):
            stag = "sc" if sc else "nosc"
            for ow in (1.15, 1.60):
                cfgs.append(
                    OpeningConfig(
                        name=f"v11_wm2_{stag}_3t_ow{int(ow*100)}",
                        wm_indices=(0, 1),
                        use_scroll_phase_b=sc,
                        active_teams=(0, 1, 2),
                        otm_weight=ow,
                        steiner_discount=0.75,
                        day_weight=140.0,
                        force_all_active=True,
                    )
                )
    from itertools import combinations
    cfgs.insert(0, OpeningConfig("fast", (), False, (0, 1, 2)))
    for count in range(1, min(n_wm, 2) + 1):
        for towers in combinations(range(n_wm), count):
            for k in range(n_bb):
                for subset in combinations(range(n_bb), k):
                    name = "hold_" + "_".join(map(str, towers)) + "_boss_" + "_".join(map(str, subset))
                    cfgs.append(OpeningConfig(name, towers, True, (0, 1, 2), held_indices=subset))
    return cfgs


def generate_openings(
    mm: MapModel,
    *,
    configs: list[OpeningConfig] | None = None,
    max_return: int = 16,
) -> list[tuple[SimSession, dict[str, Any]]]:
    """Generate and rank a diverse portfolio of v11 low-OTM Pre-Bagua openings."""
    cfgs = configs if configs is not None else default_opening_configs(mm)
    st_cache: dict[tuple, dict[str, Any] | None] = {}
    raw: list[tuple[SimSession, dict[str, Any]]] = []
    seen: set[tuple] = set()
    for cfg in cfgs:
        sim, meta = build_opening(mm, cfg, steiner_cache=st_cache)
        if sim is None:
            continue
        sig = (
            meta["bagua_day"],
            meta["pre_tax_exact"],
            meta["otm_at_bagua"],
            meta["wm_at_bagua"],
            meta["camp_at_bagua"],
            meta["scrolls_left"],
            tuple(meta["team_positions"]),
            tuple(t.war_merit for t in sim.s.teams), frozenset(sim.s.occupied_tiles),
        )
        if sig in seen:
            continue
        seen.add(sig)
        raw.append((sim, meta))

    raw.sort(key=lambda x: (x[1]["coupled_exp"], -x[1]["otm_at_bagua"]), reverse=True)
    chosen: list[tuple[SimSession, dict[str, Any]]] = []
    chosen_ids: set[int] = set()
    niches: set[tuple] = set()
    for sim, meta in raw:
        taken_wt = tuple(sorted(w for w, _ in mm.wm_towers if w in sim.s.occupied_tiles))
        nkey = (taken_wt, meta["scrolls_left"], meta["bagua_day"], len(meta["free_teams"]))
        if nkey not in niches:
            niches.add(nkey)
            chosen.append((sim, meta))
            chosen_ids.add(id(sim))
            if len(chosen) >= max_return:
                break
    for sim, meta in raw:
        if len(chosen) >= max_return:
            break
        if id(sim) not in chosen_ids:
            chosen.append((sim, meta))
            chosen_ids.add(id(sim))
    chosen.sort(key=lambda x: x[1]["coupled_exp"], reverse=True)
    return chosen
