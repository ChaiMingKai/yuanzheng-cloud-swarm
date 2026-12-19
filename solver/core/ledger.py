"""Map-Agnostic, Zero-Token 6-Term Mathematical Dual Gap Ledger.

Derives all map structure, resource budgets, and assumption-free dual bounds
purely from `make_season_engine(season_id)` — zero hardcoded tile coordinates,
zero pre-existing route reads.

Supports:
  - Computing the 6-Term Dual Upper Bound & Structural X-Ray for any season
    (S23, S24, S25, or any future map).
  - Auditing any verified route against the 6-Term Dual Ledger to expose the
    exact remaining food/EXP gap in each of the 6 additive terms.
"""
from __future__ import annotations
from rules_engine.season_adapter import apply_buy_level

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from collections import Counter, defaultdict, deque
import heapq
import json
from pathlib import Path
import sys
import time
from typing import Any

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import (
    detect_route_weekly_plan,
    make_season_engine,
    parse_txt_route_actions,
    verify_universal_route,
)


def _season_stage_cutoffs(eng) -> list[tuple[int, int, int, int]]:
    """Return [(stage_idx, day_from, day_to, food), ...] dynamically from eng.camp_food."""
    out: list[tuple[int, int, int, int]] = []
    cur_f = None
    start_d = 1
    stage_i = 0
    for dy in range(1, eng.season_days + 1):
        f = eng.camp_food(dy)
        if f != cur_f:
            if cur_f is not None:
                stage_i += 1
                out.append((stage_i, start_d, dy - 1, cur_f))
            cur_f = f
            start_d = dy
    if cur_f is not None:
        stage_i += 1
        out.append((stage_i, start_d, eng.season_days, cur_f))
    return out


def _tile_post_bagua_cost_and_exp(eng, tile) -> tuple[int, int, int, int]:
    """Return (post_bagua_total_cost, pre_bagua_extra_tax, base_exp, supply_saving)."""
    d = eng.data
    mv_pre = eng._move_unoccupied
    mv_post = eng._bagua_move_unocc
    # Move cost + challenge cost
    if tile.type == 302:  # merchant
        pre_ch, post_ch = 0, 0
        supply_save = 0
        exp = eng.base_tile_exp(tile) or 30
    elif tile.type == 305:  # teleport
        pre_ch, post_ch = 0, 0
        supply_save = 0
        exp = eng.base_tile_exp(tile) or 0
    elif tile.type == 306:  # camp
        pre_ch, post_ch = 0, 0
        supply_save = 0
        exp = eng.base_tile_exp(tile) or 0
    elif tile.type == 901:  # training
        base_ch = eng.base_challenge_cost(tile).get("value") or 0
        pre_ch = base_ch
        post_ch = int(round(base_ch * (1.0 + eng._bagua_challenge))) if base_ch > 0 else 0
        supply_save = int(round(base_ch * (-eng._supply_challenge))) if base_ch > 0 else 0
        exp = eng.training_rank_exp(eng._v10["blocks"]["training"]["first_clear_full_score"]["value"])
    else:
        base_ch = eng.base_challenge_cost(tile).get("value") or 0
        pre_ch = base_ch
        post_ch = int(round(base_ch * (1.0 + eng._bagua_challenge))) if base_ch > 0 else 0
        supply_save = int(round(base_ch * (-eng._supply_challenge))) if base_ch > 0 else 0
        exp = eng.base_tile_exp(tile) or 0

    post_total = mv_post + post_ch
    pre_total = mv_pre + pre_ch
    pre_tax = pre_total - post_total
    return post_total, pre_tax, exp, supply_save


def _build_graph(eng) -> nx.Graph:
    d = eng.data
    G = nx.Graph()
    for tid, t in d.tiles.items():
        if t.walkable:
            G.add_node(tid, type=t.type, level=t.level, comp=eng.movement_graph.component_of[tid])
            for nb in t.normal_neighbors_walkable:
                if nb in d.tiles and d.tiles[nb].walkable:
                    G.add_edge(tid, nb)
    return G


def _exact_supply_connected_ub(G: nx.Graph, tower_id: int, charges: int, supply_save_of: dict[int, int]) -> dict[str, Any]:
    """Compute both admissible top-k-within-radius UB and exact max connected walk of length `charges` from tower_id."""
    # Admissible UB: BFS up to distance `charges` (any connected k-tile walk after occupying tower_id stays within dist <= charges)
    dist = {tower_id: 0}
    q = deque([tower_id])
    while q:
        u = q.popleft()
        if dist[u] == charges:
            continue
        for v in G.neighbors(u):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    cands = sorted([(supply_save_of[u], u, dist[u]) for u in dist if u != tower_id], reverse=True)
    radius_topk = sum(x[0] for x in cands[:charges])

    # Exact max-weight simple path of length `charges` starting at tower_id (branch-and-bound, fast for k<=10)
    # Note: a team CAN also do OTM over already-occupied tiles while holding supply, so a non-simple walk / disconnected
    # subset within the component could technically reach slightly farther tiles at OTM cost; hence `radius_topk` is
    # the strictly admissible 0-OTM connected UB, while simple-path max gives the tight 0-OTM constructive target!
    max_per_step = max((supply_save_of[u] for u in dist if u != tower_id), default=0)
    best_val = [0]
    best_path: list[int] = []
    # Sort neighbors by descending supply saving for instant strong incumbent
    nbs_sorted = {u: sorted(G.neighbors(u), key=lambda x: supply_save_of[x], reverse=True) for u in dist}
    nodes_exp = [0]

    def dfs(u: int, depth: int, cur_val: int, vis: set[int], path: list[int]) -> None:
        if depth == charges:
            if cur_val > best_val[0]:
                best_val[0] = cur_val
                best_path[:] = list(path)
            return
        if cur_val + (charges - depth) * max_per_step <= best_val[0]:
            return
        nodes_exp[0] += 1
        if nodes_exp[0] > 250000:
            return
        for v in nbs_sorted[u]:
            if v not in vis and v in dist:
                vis.add(v)
                path.append(v)
                dfs(v, depth + 1, cur_val + supply_save_of[v], vis, path)
                path.pop()
                vis.remove(v)

    dfs(tower_id, 0, 0, {tower_id}, [])

    # Also compute exact 0-OTM best discount by BFS distance layer (provable connected-walk UB!):
    # Every step i (1..charges) of a 0-OTM walk is at graph distance <= i from tower_id.
    # Maximum weight matching of steps {1..k} to distinct tiles u with dist(u) <= step is an EXACT admissible UB
    # for ANY 0-OTM walk (even with revisiting already-occupied tiles, because newly occupied tile i has dist <= i)!
    # Greedy from step k down to 1 with max-heap gives the exact optimal bipartite matching!
    by_dist: dict[int, list[int]] = defaultdict(list)
    for u, dd in dist.items():
        if u != tower_id and dd <= charges:
            by_dist[dd].append(supply_save_of[u])
    avail: list[int] = []
    layer_ub = 0
    for step in range(1, charges + 1):
        for w in by_dist[step]:
            heapq.heappush(avail, -w)
        # Wait: step i can pick any tile with dist <= i; so processing step=1..k doesn't allow putting a dist=1 tile
        # into step 2 if needed — processing k DOWN to 1? No, dist <= step means earlier steps are MORE restricted!
        # Wait: an element with dist=d can serve ANY step s in [d, k]. To maximize sum, sort tiles by weight DESC
        # and assign each to the EARLIEST available step >= d!
    used_step = [False] * (charges + 1)
    layer_ub = 0
    layer_picks: list[tuple[int, int, int]] = []
    for w, u, dd in cands:
        for st in range(dd, charges + 1):
            if not used_step[st]:
                used_step[st] = True
                layer_ub += w
                layer_picks.append((st, u, w))
                break
        if all(used_step[1:]):
            break

    return {
        "tower_id": tower_id,
        "charges": charges,
        "exact_0otm_layer_ub": layer_ub,
        "radius_topk_ub": radius_topk,
        "best_0otm_simple_path_val": best_val[0],
        "best_0otm_simple_path": best_path,
        "global_max_possible_if_teleported": charges * max(supply_save_of.values()),
    }


def _compute_tile_portfolio_frontier(eng, start_tile: int) -> dict[str, Any]:
    """Compute exact concave upper bound EXP(net_post_bagua_food) over ALL walkable tiles."""
    d = eng.data
    tiles_info = []
    for tid, t in sorted(d.tiles.items()):
        if not t.walkable or tid == start_tile:
            continue
        post_c, pre_t, exp, sup = _tile_post_bagua_cost_and_exp(eng, t)
        tiles_info.append({
            "tid": tid,
            "type": t.type,
            "level": t.level,
            "post_cost": post_c,
            "pre_tax": pre_t,
            "exp": exp,
            "supply_save": sup,
            "ratio": (exp / post_c) if post_c > 0 else float("inf"),
        })
    # Group by (type, level, post_cost, exp)
    by_bucket: dict[tuple[int, int, int, int], int] = Counter()
    for x in tiles_info:
        by_bucket[(x["type"], x["level"], x["post_cost"], x["exp"])] += 1

    # Sort all EXP-paying tiles by ratio descending (exact fractional knapsack UB)
    # Note: 305 (teleports) & 306 (camps) & 304 (watchtowers) have exp=0 or low exp but provide buffs/food/connectivity;
    # in the unconditional LP relaxation, 0-EXP tiles are excluded unless paid for separately, while 306 camps are counted in camp_food!
    exp_tiles = sorted(
        [x for x in tiles_info if x["exp"] > 0],
        key=lambda x: (x["ratio"], x["exp"], -x["post_cost"]),
        reverse=True,
    )
    return {
        "tiles_info": tiles_info,
        "by_bucket": by_bucket,
        "exp_tiles_sorted": exp_tiles,
        "total_walkable_excl_start": len(tiles_info),
    }


def eval_knapsack_ub(exp_tiles_sorted: list[dict[str, Any]], food_budget: float) -> tuple[float, int, dict[str, int]]:
    """Exact fractional knapsack upper bound on tile EXP for a given post-Bagua food budget."""
    rem = float(food_budget)
    tot_exp = 0.0
    taken = 0
    marginal_bucket = {}
    for x in exp_tiles_sorted:
        c = x["post_cost"]
        e = x["exp"]
        if rem >= c:
            rem -= c
            tot_exp += e
            taken += 1
        else:
            if c > 0 and rem > 0:
                tot_exp += e * (rem / c)
                marginal_bucket = {"type": x["type"], "level": x["level"], "cost": c, "exp": e, "ratio": round(e / c, 5)}
                rem = 0.0
            break
    return tot_exp, taken, marginal_bucket


def _compute_prebagua_lb(eng, G: nx.Graph, start_tile: int, pre_tax_of: dict[int, int], post_cost_of: dict[int, int]) -> dict[str, Any]:
    """Compute exact pairwise pre-Bagua tax/step matrix for Theme-1 badges + 3-team partition lower bound."""
    d = eng.data
    theme1 = d.medals["themes"]["1"]
    badge_ids = set(theme1["badge_ids"])
    badges = sorted(tid for tid, m in d.medal_by_tile.items() if m.get("badge_id") in badge_ids)

    # Augmented graph with 0-cost teleport edges (teleports cost 10f pre-tax to occupy endpoint A, 0 to hop to B)
    def dijkstra_tax(src: int) -> tuple[dict[int, int], dict[int, int]]:
        # Lexicographic (pre_tax, steps) excluding src itself
        dist = {src: (0, 0)}
        pq = [(0, 0, src)]
        while pq:
            tx, st, u = heapq.heappop(pq)
            if (tx, st) != dist[u]:
                continue
            for v in G.neighbors(u):
                nt = tx + pre_tax_of[v]
                ns = st + 1
                if (nt, ns) < dist.get(v, (10**9, 10**9)):
                    dist[v] = (nt, ns)
                    heapq.heappush(pq, (nt, ns, v))
            # Teleport hop if u is a teleport endpoint
            if u in d.teleport_map:
                v = d.teleport_map[u]
                if (tx, st) < dist.get(v, (10**9, 10**9)):
                    dist[v] = (tx, st)
                    heapq.heappush(pq, (tx, st, v))
        return {k: v[0] for k, v in dist.items()}, {k: v[1] for k, v in dist.items()}

    anchors = [start_tile] + badges
    tax_mat: dict[int, dict[int, int]] = {}
    step_mat: dict[int, dict[int, int]] = {}
    for a in anchors:
        tx, st = dijkstra_tax(a)
        tax_mat[a] = {b: tx.get(b, 10**9) for b in anchors}
        step_mat[a] = {b: st.get(b, 10**9) for b in anchors}

    # Exact MST lower bound over {start} U badges (note: a Steiner tree can share edges so divide by 2 for 2-approx?
    # Better: compute exact minimum single-path / 2-branch / 3-branch TSP over the 8 badges in metric closure!)
    # Also compute exact 1-team min-steps to reach each badge from start_tile
    dist_steps_start = step_mat[start_tile]
    max_badge_dist = max(dist_steps_start[b] for b in badges)

    # Exact DP for best 1-team path covering any subset S of the 8 badges starting from start_tile
    n = len(badges)
    full = (1 << n) - 1
    # dp_tax[mask][last] = min pre-tax (note: upper estimate if overlapping paths; lower bound via MST on tax_mat / 2)
    # More usefully: compute exact minimum-step 3-team makespan (earliest Bagua day lower bound!)
    # A team has 6 AP/day (Lv190: all 3 teams unlocked Day 1). Reaching a badge at distance `d` from start requires
    # at least `d` total occupies/steps along its path; with 3 teams leapfrogging, the earliest day any team can stand
    # at distance `d` is ceil(d / 18) if all 3 relay, or limited by total food & AP!
    # Compute exact MST on step_mat over {start} U badges -> minimum total unique tiles to connect all 8 badges!
    # Wait: MST on shortest-path metric can exceed true Steiner tree by up to factor 2; for an ADMISSIBLE lower bound
    # on total unique pre-Bagua tiles, sum of pairwise min-edges / 2 (or exact 1-tree / half-MST) is admissible,
    # while greedy-Steiner / 3-team DP gives a tight constructive estimate!
    # Let's compute BOTH:
    #   (a) Admissible lower bound: min_u dist(start, b) + sum over badges of min edge to nearest other terminal / 2
    #   (b) Constructive 3-team TSP over badges (exact Held-Karp DP for subset -> min (tax, steps))
    INF = 10**9
    hk_tax = [[INF] * n for _ in range(1 << n)]
    hk_st = [[INF] * n for _ in range(1 << n)]
    for i, b in enumerate(badges):
        hk_tax[1 << i][i] = tax_mat[start_tile][b]
        hk_st[1 << i][i] = step_mat[start_tile][b]
    for mask in range(1, 1 << n):
        for i in range(n):
            if not (mask & (1 << i)) or hk_tax[mask][i] >= INF:
                continue
            ct, cs = hk_tax[mask][i], hk_st[mask][i]
            bi = badges[i]
            rem = full ^ mask
            m = rem
            while m:
                lb = m & -m
                j = lb.bit_length() - 1
                bj = badges[j]
                nt = ct + tax_mat[bi][bj]
                ns = cs + step_mat[bi][bj]
                nmask = mask | lb
                if nt < hk_tax[nmask][j]:
                    hk_tax[nmask][j] = nt
                if ns < hk_st[nmask][j]:
                    hk_st[nmask][j] = ns
                m ^= lb
    sub_min_tax = [min(hk_tax[mask]) for mask in range(1 << n)]
    sub_min_st = [min(hk_st[mask]) for mask in range(1 << n)]
    sub_min_tax[0] = 0
    sub_min_st[0] = 0

    # Best 3-team partition minimizing max(steps_0, steps_1, steps_2) (earliest Bagua day proxy)
    best_makespan = INF
    best_3_st_sum = INF
    best_3_tax_sum = INF
    for m1 in range(1 << n):
        if sub_min_st[m1] >= best_makespan and sub_min_st[m1] >= INF:
            continue
        rem1 = full ^ m1
        m2 = rem1
        while True:
            m3 = rem1 ^ m2
            if m2 >= m3:
                mk = max(sub_min_st[m1], sub_min_st[m2], sub_min_st[m3])
                if mk < best_makespan:
                    best_makespan = mk
                ssum = sub_min_st[m1] + sub_min_st[m2] + sub_min_st[m3]
                if ssum < best_3_st_sum:
                    best_3_st_sum = ssum
                tsum = sub_min_tax[m1] + sub_min_tax[m2] + sub_min_tax[m3]
                if tsum < best_3_tax_sum:
                    best_3_tax_sum = tsum
            if m2 == 0:
                break
            m2 = (m2 - 1) & rem1

    # Strictly admissible LB on unique pre-Bagua tiles (Steiner Tree LB via min-terminal-radius packing)
    # Each badge tile itself MUST be occupied pre-Bagua (except the 8th badge which triggers Bagua ON occupy, so it pays pre-Bagua tax too!)
    badge_self_tax = sum(pre_tax_of[b] for b in badges)
    # Min tax along shortest path from start to farthest badge (strictly admissible!)
    farthest_badge_tax = max(tax_mat[start_tile][b] for b in badges)

    return {
        "badges": badges,
        "badge_comps": {b: eng.movement_graph.component_of[b] for b in badges},
        "dist_from_start": {b: dist_steps_start[b] for b in badges},
        "tax_from_start": {b: tax_mat[start_tile][b] for b in badges},
        "badge_self_tax_sum": badge_self_tax,
        "farthest_badge_tax_lb": farthest_badge_tax,
        "single_team_tsp_tax": sub_min_tax[full],
        "single_team_tsp_steps": sub_min_st[full],
        "three_team_min_makespan_steps": best_makespan,
        "three_team_min_steps_sum_upper": best_3_st_sum,
        "three_team_min_tax_sum_upper": best_3_tax_sum,
        "earliest_bagua_day_ap_lb": max(1, (best_makespan + 5) // 6),
    }


def _compute_camp_ub(eng, G: nx.Graph, start_tile: int, post_cost_of: dict[int, int]) -> dict[str, Any]:
    """Compute exact distance/cost to every camp and Stage-1/2/3 ceiling."""
    d = eng.data
    stages = _season_stage_cutoffs(eng)
    camps = sorted(d.camp_by_tile.keys())

    # Shortest steps & cheapest post-Bagua food from start_tile (allowing teleport hops at 0 steps, 40f portal occupy)
    def dijkstra_food(src: int) -> tuple[dict[int, int], dict[int, int]]:
        dist = {src: (0, 0)}
        pq = [(0, 0, src)]
        while pq:
            st, fd, u = heapq.heappop(pq)
            if (st, fd) != dist[u]:
                continue
            for v in G.neighbors(u):
                ns = st + 1
                nf = fd + post_cost_of[v]
                if (ns, nf) < dist.get(v, (10**9, 10**9)):
                    dist[v] = (ns, nf)
                    heapq.heappush(pq, (ns, nf, v))
            if u in d.teleport_map:
                v = d.teleport_map[u]
                if (st, fd) < dist.get(v, (10**9, 10**9)):
                    dist[v] = (st, fd)
                    heapq.heappush(pq, (st, fd, v))
        return {k: v[0] for k, v in dist.items()}, {k: v[1] for k, v in dist.items()}

    st_from_start, fd_from_start = dijkstra_food(start_tile)
    camp_rows = []
    for c in camps:
        camp_rows.append({
            "tid": c,
            "level": d.tiles[c].level,
            "comp": eng.movement_graph.component_of[c],
            "min_steps_from_start": st_from_start.get(c, 999),
            "min_post_food_from_start": fd_from_start.get(c, 999999),
        })
    camp_rows.sort(key=lambda x: x["min_steps_from_start"])

    # Stage 1 cutoff day (e.g., D14 for S23, D10 for S24)
    s1_end = stages[0][2]
    s1_food = stages[0][3]
    s2_end = stages[1][2] if len(stages) > 1 else s1_end

    # Simple admissible UB: any camp whose min_steps > s1_end * 18 cannot be reached in Stage 1 (even with 3-team relay);
    # tighter check: max total food available by s1_end (if all k camps taken in Stage 1) vs sum of disjoint approach costs
    max_all_s1 = len(camps) * s1_food
    s1_reachable = sum(1 for r in camp_rows if r["min_steps_from_start"] <= s1_end * 18)
    s2_reachable = sum(1 for r in camp_rows if r["min_steps_from_start"] <= s2_end * 18)

    return {
        "stages": stages,
        "camp_count": len(camps),
        "max_theoretical_all_stage1": max_all_s1,
        "s1_day_cutoff": s1_end,
        "s2_day_cutoff": s2_end,
        "s1_distance_reachable": s1_reachable,
        "s2_distance_reachable": s2_reachable,
        "camps": camp_rows,
    }


def _compute_topology_otm_xray(eng, G: nx.Graph, start_tile: int) -> dict[str, Any]:
    """Identify degree-1 leaves, portal islands, dead-end pockets, and topological OTM structure."""
    d = eng.data
    mg = eng.movement_graph
    start_comp = mg.component_of[start_tile]

    # High-value core (all tiles with level >= 4 OR special types 202, 203, 302, 303, 304, 306, 901)
    hv_nodes = [u for u in G.nodes if d.tiles[u].level >= 4 or d.tiles[u].type in (202, 203, 302, 303, 304, 306, 901)]
    G_hv = G.subgraph(hv_nodes)

    deg1_full = sorted(u for u in G.nodes if G.degree(u) == 1)
    deg1_hv = sorted(u for u in G_hv.nodes if G_hv.degree(u) == 1)

    # Components summary
    comps_summary = {}
    for comp_id in sorted(set(mg.component_of.values())):
        nodes = [u for u, c in mg.component_of.items() if c == comp_id and u in G]
        portals = sorted(u for u in nodes if u in d.teleport_map)
        portal_links = [(u, d.teleport_map[u], mg.component_of[d.teleport_map[u]]) for u in portals]
        camps = sorted(u for u in nodes if u in d.camp_by_tile)
        bosses = sorted(u for u in nodes if u in d.boss_by_tile)
        trainings = sorted(u for u in nodes if d.tiles[u].type == 901)
        towers = sorted(u for u in nodes if u in d.watchtower_by_tile)
        lv_counts = dict(sorted(Counter(d.tiles[u].level for u in nodes).items()))
        comps_summary[comp_id] = {
            "size": len(nodes),
            "is_start_comp": comp_id == start_comp,
            "portals": portal_links,
            "camps": camps,
            "bosses": bosses,
            "trainings": trainings,
            "towers": towers,
            "levels": lv_counts,
        }

    # Every degree-1 leaf in the full graph that gets occupied MUST either be a team's final resting tile (at most 3)
    # or cost at least 1 occupied step (8f post-Bagua) to exit!
    # Specifically count high-EV deg-1 leaves (L4/5/6, Boss, Training, Camp, Merchant)
    must_deg1 = [u for u in deg1_full if d.tiles[u].level >= 4 or d.tiles[u].type in (202, 302, 306, 901)]
    leaf_otm_lb = max(0, len(must_deg1) - 3) * eng._bagua_move_occ

    return {
        "components": comps_summary,
        "deg1_full_count": len(deg1_full),
        "deg1_full_must_count": len(must_deg1),
        "deg1_must_tiles": [(u, d.tiles[u].type, d.tiles[u].level, mg.component_of[u]) for u in must_deg1],
        "deg1_hv_count": len(deg1_hv),
        "must_leaf_otm_lb": leaf_otm_lb,
    }


def compute_dual_ledger(
    season_id: int,
    purchase_exp: int = 19000,
    *,
    playable_days: int | None = None,
    starting_food: int | None = None,
    start_grid_override: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute the complete 0-token 6-Term Dual Gap Ledger for `season_id`."""
    from solver.core.model import make_solver_engine

    t0 = time.perf_counter()
    eng = make_solver_engine(
        season_id,
        playable_days=playable_days,
        starting_food=starting_food,
        start_grid_override=start_grid_override,
        tower_buff_override=tower_buff_override,
    )
    d = eng.data
    s0 = eng.initial_state()
    start_tile = s0.teams[0].tile_id
    G = _build_graph(eng)

    post_cost_of: dict[int, int] = {}
    pre_tax_of: dict[int, int] = {}
    exp_of: dict[int, int] = {}
    supply_save_of: dict[int, int] = {}
    for tid, t in d.tiles.items():
        if t.walkable:
            pc, pt, ex, ss = _tile_post_bagua_cost_and_exp(eng, t)
            post_cost_of[tid] = pc
            pre_tax_of[tid] = pt
            exp_of[tid] = ex
            supply_save_of[tid] = ss

    # 1. Tile portfolio
    portfolio = _compute_tile_portfolio_frontier(eng, start_tile)

    # 2. War Merit UB
    wm_towers = []
    total_wm_charges = 0
    for tid in sorted(d.watchtower_by_tile):
        sb = d.strategic_buff_for_tile(tid)
        if sb["buff"] == "战勋":
            wm_towers.append((tid, sb["count"], eng.movement_graph.component_of[tid]))
            total_wm_charges += int(sb["count"])
    pct = eng._war_merit_percent
    wm_bonuses = sorted(
        [((exp_of[tid] * pct) // 100, tid, d.tiles[tid].type, d.tiles[tid].level) for tid in G.nodes if tid != start_tile and exp_of[tid] > 0],
        reverse=True,
    )
    wm_ub = sum(x[0] for x in wm_bonuses[:total_wm_charges])
    wm_breakdown = Counter((x[2], x[3], x[0]) for x in wm_bonuses[:total_wm_charges])

    # 3. Supply UB
    supply_towers = []
    total_supply_layer_ub = 0
    total_supply_simple_max = 0
    total_supply_global_ub = 0
    for tid in sorted(d.watchtower_by_tile):
        sb = d.strategic_buff_for_tile(tid)
        if sb["buff"] == "兵粮":
            info = _exact_supply_connected_ub(G, tid, int(sb["count"]), supply_save_of)
            supply_towers.append(info)
            total_supply_layer_ub += info["exact_0otm_layer_ub"]
            total_supply_simple_max += info["best_0otm_simple_path_val"]
            total_supply_global_ub += info["global_max_possible_if_teleported"]

    # 4. Camp UB
    camp_info = _compute_camp_ub(eng, G, start_tile, post_cost_of)

    # 5. Pre-Bagua LB
    prebagua = _compute_prebagua_lb(eng, G, start_tile, pre_tax_of, post_cost_of)

    # 6. Topology OTM X-ray
    topo = _compute_topology_otm_xray(eng, G, start_tile)

    # Base season food & weekly EXP (Lv190 max daily food = 1600/day for days-1 rollovers)
    weekly_cycles = len({eng.calendar.cycle_of(dy) for dy in range(1, eng.season_days + 1)})
    weekly_exp = weekly_cycles * eng.weekly_plan.total
    max_daily_food = eng.data.level_row(d.levels["max_configured_level"])["daily_food"]
    rollover_food = (eng.season_days - 1) * max_daily_food
    base_food_no_camp = s0.food + rollover_food

    # Compute Unconditional Optimistic Total EXP UB (assuming all camps Stage-1, global Supply UB,
    # minimal pre-Bagua farthest-badge tax, minimal must-leaf OTM, 0 portal/watchtower waste except mandatory towers!)
    # Mandatory 0-EXP tiles to get Supply + WM + Camp buffs: 15 camps (40f each) + wm_towers + supply_towers
    mandatory_0exp_cost = (
        len(d.camp_by_tile) * eng._bagua_move_occ * 0  # wait: camp occupy costs 40f move!
        + len(d.camp_by_tile) * eng._bagua_move_unocc
        + sum(post_cost_of[tid] for tid, _, _ in wm_towers)
        + sum(post_cost_of[t["tower_id"]] for t in supply_towers)
    )
    optimistic_net_food = (
        base_food_no_camp
        + camp_info["max_theoretical_all_stage1"]
        + total_supply_global_ub
        - mandatory_0exp_cost
        - prebagua["farthest_badge_tax_lb"]
        - topo["must_leaf_otm_lb"]
    )
    tile_exp_ub, tiles_taken_ub, marg = eval_knapsack_ub(portfolio["exp_tiles_sorted"], optimistic_net_food)
    unconditional_exp_ub = int(weekly_exp + wm_ub + tile_exp_ub)

    return {
        "season_id": season_id,
        "map_id": d.map.get("map_id"),
        "purchase_exp": purchase_exp,
        "season_days": eng.season_days,
        "playable_days": eng.playable_days,
        "calendar_window_days": eng.calendar_window_days,
        "start_tile": start_tile,
        "base_food_no_camp": base_food_no_camp,
        "weekly_cycles": weekly_cycles,
        "weekly_exp": weekly_exp,
        "wm": {
            "towers": wm_towers,
            "total_charges": total_wm_charges,
            "unconditional_ub": wm_ub,
            "top_breakdown": {f"t{k[0]}_L{k[1]}(+{k[2]})": v for k, v in sorted(wm_breakdown.items(), reverse=True)},
        },
        "supply": {
            "towers": supply_towers,
            "total_0otm_layer_ub": total_supply_layer_ub,
            "total_0otm_simple_max": total_supply_simple_max,
            "total_global_ub": total_supply_global_ub,
        },
        "camp": camp_info,
        "prebagua": prebagua,
        "topology": topo,
        "portfolio_summary": {
            "mandatory_0exp_cost": mandatory_0exp_cost,
            "optimistic_net_food": optimistic_net_food,
            "tile_exp_ub": round(tile_exp_ub, 2),
            "tiles_taken_ub": tiles_taken_ub,
            "marginal_tile": marg,
            "unconditional_exp_ub": unconditional_exp_ub,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def audit_route_against_ledger(
    route_path: str | Path,
    season_id: int,
    purchase_exp: int = 19000,
    ledger: dict[str, Any] | None = None,
    *,
    playable_days: int | None = None,
    starting_food: int | None = None,
    start_grid_override: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compare any route against the 6-Term Dual Gap Ledger and print exact per-term gaps."""
    from solver.core.model import make_solver_engine, verify_solver_route

    resolved_days = playable_days if playable_days is not None else (ledger.get("playable_days") if ledger else None)
    path = Path(route_path)
    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    resolved_start = start_grid_override
    if ledger is None:
        ledger = compute_dual_ledger(
            season_id,
            purchase_exp,
            playable_days=resolved_days, starting_food=starting_food,
            start_grid_override=resolved_start,
            tower_buff_override=tower_buff_override,
        )
    eng = make_solver_engine(
        season_id,
        playable_days=resolved_days, starting_food=starting_food,
        start_grid_override=resolved_start,
        tower_buff_override=tower_buff_override,
    )
    d = eng.data
    summary = verify_solver_route(
        path,
        season_id=season_id,
        purchase_exp=purchase_exp,
        playable_days=resolved_days, starting_food=starting_food,
        start_grid_override=resolved_start,
        tower_buff_override=tower_buff_override,
        verbose=False,
    )

    # Replay to decompose exact pre-Bagua tax, Supply savings, 0-EXP tile waste, etc.
    eng2 = make_solver_engine(
        season_id,
        playable_days=resolved_days, starting_food=starting_food,
        start_grid_override=resolved_start,
        tower_buff_override=tower_buff_override,
        weekly_plan=detect_route_weekly_plan(raw_lines),
    )
    s = eng2.initial_state()
    actions = parse_txt_route_actions(raw_lines)
    k_cmd = "cmd" if "cmd" in actions[0] else ("kind" if "kind" in actions[0] else list(actions[0].keys())[0])
    supply_saved = 0
    pre_bagua_tax_paid = 0
    zero_exp_cost = 0
    zero_exp_tiles = Counter()
    camp_days = {}
    for act in actions:
        cmd = act[k_cmd]
        tid = act.get("team_id")
        if cmd == "BUY_LEVEL":
            s = apply_buy_level(eng2, s, tid, act["amount"])
        elif cmd == "SELECT_TEAM":
            if s.current_team_id != tid:
                s = eng2.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
        elif cmd == "CLAIM_WEEKLY":
            s = eng2.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
        elif cmd == "PATROL":
            s = eng2.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
        elif cmd == "END_DAY":
            s = eng2.apply(s, Action(ActionKind.END_DAY), allow_gaps=False).state
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            target = act["target_tile_id"]
            if s.current_team_id != tid:
                s = eng2.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            had_bagua = eng2.has_bagua(s)
            if cmd == "MOVE":
                r = eng2.apply(s, Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=MovementFamily[act["family"]]), allow_gaps=False)
                if not had_bagua and target not in s.occupied_tiles:
                    pre_bagua_tax_paid += (eng2._move_unoccupied - eng2._bagua_move_unocc)
                s = r.state
            elif cmd == "TELEPORT":
                s = eng2.apply(s, Action(ActionKind.TELEPORT, team_id=tid, target_tile_id=target), allow_gaps=False).state
            elif cmd == "SCROLL_TELEPORT":
                s = eng2.apply(s, Action(ActionKind.SCROLL_TELEPORT, team_id=tid, target_tile_id=target, family=MovementFamily[act["family"] or "FLYING_RAIJIN"]), allow_gaps=False).state
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                kind = ActionKind[cmd]
                tm_obj = s.team(tid)
                had_sup = bool(tm_obj.buff("兵粮"))
                t_obj = d.tiles[target]
                pc, pt, ex, ss = _tile_post_bagua_cost_and_exp(eng2, t_obj)
                if had_sup and ss > 0:
                    supply_saved += ss
                if not had_bagua:
                    # challenge portion of pre-bagua tax
                    pre_bagua_tax_paid += (pt - (eng2._move_unoccupied - eng2._bagua_move_unocc))
                if ex == 0:
                    zero_exp_cost += pc
                    zero_exp_tiles[t_obj.type] += 1
                r = eng2.apply(s, Action(kind, team_id=tid, target_tile_id=target), allow_gaps=False)
                if t_obj.type == 306:
                    camp_days[target] = (s.day, r.state.food - s.food + r.food_spent)
                s = r.state

    marg_ratio = ledger["portfolio_summary"]["marginal_tile"].get("ratio", 0.3125)
    wm_gap = ledger["wm"]["unconditional_ub"] - summary["war_merit_bonus"]
    sup_gap_0otm = ledger["supply"]["total_0otm_layer_ub"] - supply_saved
    camp_gap_all_s1 = ledger["camp"]["max_theoretical_all_stage1"] - summary["camp_food"]
    otm_above_leaf = summary["total_otm_food"] - ledger["topology"]["must_leaf_otm_lb"]
    extra_0exp_waste = zero_exp_cost - ledger["portfolio_summary"]["mandatory_0exp_cost"]

    return {
        "route": path.name,
        "pure_exp": summary["pure_exp"],
        "food_left": summary["food_left"],
        "closed_days": summary["closed_days"],
        "weekly_policy": summary["weekly_policy"],
        "bagua_day": summary["bagua_day"],
        "gaps": {
            "wm": {"actual": summary["war_merit_bonus"], "ub": ledger["wm"]["unconditional_ub"], "gap_exp": wm_gap},
            "supply": {"actual_food": supply_saved, "ub_0otm_food": ledger["supply"]["total_0otm_layer_ub"], "gap_food": sup_gap_0otm, "gap_exp_est": round(sup_gap_0otm * marg_ratio, 1)},
            "camp": {"actual_food": summary["camp_food"], "ub_all_s1": ledger["camp"]["max_theoretical_all_stage1"], "gap_food": camp_gap_all_s1, "gap_exp_est": round(camp_gap_all_s1 * marg_ratio, 1), "camp_days": camp_days},
            "prebagua_tax": {"actual_food": pre_bagua_tax_paid, "farthest_lb": ledger["prebagua"]["farthest_badge_tax_lb"], "three_team_ref": ledger["prebagua"]["three_team_min_tax_sum_upper"]},
            "otm": {"actual_food": summary["total_otm_food"], "d1_24": summary["otm_days_1_24"], "d25_90": summary["otm_days_25_90"], "must_leaf_lb": ledger["topology"]["must_leaf_otm_lb"], "above_leaf_lb": otm_above_leaf},
            "extra_0exp_waste": {"actual_0exp_cost": zero_exp_cost, "mandatory_0exp_cost": ledger["portfolio_summary"]["mandatory_0exp_cost"], "extra_food": extra_0exp_waste, "types": dict(zero_exp_tiles)},
        },
        "total_unconditional_ub": ledger["portfolio_summary"]["unconditional_exp_ub"],
        "total_gap_vs_unconditional_ub": ledger["portfolio_summary"]["unconditional_exp_ub"] - summary["pure_exp"],
    }


def print_ledger(ledger: dict[str, Any]) -> None:
    print(f"================ 6-TERM DUAL GAP LEDGER: S{ledger['season_id']} (Map {ledger['map_id']}, Lv190) ================")
    p_days = ledger.get("playable_days", ledger["season_days"])
    c_days = ledger.get("calendar_window_days", p_days)
    day_str = f"{p_days} (calendar={c_days})" if c_days != p_days else f"{p_days}"
    print(f"Start={ledger['start_tile']} | Days={day_str} | BaseFood={ledger['base_food_no_camp']} | Weekly={ledger['weekly_exp']} ({ledger['weekly_cycles']} cycles)")
    print(f"[1. Portfolio]  Unconditional EXP UB = {ledger['portfolio_summary']['unconditional_exp_ub']} | Marginal tile = {ledger['portfolio_summary']['marginal_tile']}")
    print(f"[2. War Merit]  UB = {ledger['wm']['unconditional_ub']} ({ledger['wm']['total_charges']} charges from {ledger['wm']['towers']}) | {ledger['wm']['top_breakdown']}")
    print(f"[3. Supply]     0-OTM Layer UB = {ledger['supply']['total_0otm_layer_ub']}f | Best 0-OTM Simple Path = {ledger['supply']['total_0otm_simple_max']}f | Global UB = {ledger['supply']['total_global_ub']}f")
    for st in ledger["supply"]["towers"]:
        print(f"                Tower {st['tower_id']} (k={st['charges']}): layer_ub={st['exact_0otm_layer_ub']}f, simple_path={st['best_0otm_simple_path_val']}f, path={st['best_0otm_simple_path']}")
    print(f"[4. Camps]      Stages={ledger['camp']['stages']} | Max(all S1)={ledger['camp']['max_theoretical_all_stage1']}f (D<={ledger['camp']['s1_day_cutoff']} reachable={ledger['camp']['s1_distance_reachable']}/{ledger['camp']['camp_count']})")
    for c in ledger["camp"]["camps"]:
        print(f"                Camp {c['tid']:4d} (C{c['comp']}, L{c['level']}): min_steps={c['min_steps_from_start']:2d}, min_post_food={c['min_post_food_from_start']}f")
    pb = ledger["prebagua"]
    print(f"[5. Pre-Bagua]  Badges={pb['badges']} | Earliest AP Day LB=D{pb['earliest_bagua_day_ap_lb']} (makespan={pb['three_team_min_makespan_steps']} st)")
    print(f"                Farthest-Badge Tax LB={pb['farthest_badge_tax_lb']}f | 3-Team Metric Sum={pb['three_team_min_tax_sum_upper']}f ({pb['three_team_min_steps_sum_upper']} st)")
    tp = ledger["topology"]
    print(f"[6. Topology]   Deg-1 Full={tp['deg1_full_count']} (Must-HV={tp['deg1_full_must_count']} -> Leaf OTM LB={tp['must_leaf_otm_lb']}f)")
    for cid, ci in tp["components"].items():
        print(f"                Comp {cid} (size={ci['size']}, start={ci['is_start_comp']}): portals={ci['portals']} camps={ci['camps']} bosses={ci['bosses']} train={ci['trainings']}")
    print(f"Elapsed: {ledger['elapsed_sec']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--purchase-exp", type=int, default=19000)
    ap.add_argument("--audit-route", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    led = compute_dual_ledger(args.season, args.purchase_exp)
    print_ledger(led)
    out = {"ledger": led}
    if args.audit_route:
        aud = audit_route_against_ledger(args.audit_route, args.season, args.purchase_exp, led)
        out["audit"] = aud
        print("\n=== ROUTE AUDIT AGAINST 6-TERM DUAL LEDGER ===")
        print(json.dumps(aud, indent=2, ensure_ascii=False))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
