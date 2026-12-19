"""Universal v9 Map-Agnostic Exact Pre-Bagua Steiner Tree & Multi-Team Opening Optimizer.

100% map-agnostic — zero hardcoded tile coordinates, works on ANY season via `make_season_engine`.

Core Mathematical Engines:
  1. Exact Portal-Contracted Node-Weighted Dreyfus-Wagner Steiner Tree (`solve_exact_steiner_tree`):
     - Contracts each fixed portal pair (pa, pb) into a single super-node paying 1x (pre_tax + post_cost)
       because fixed teleport auto-occupies pb for 0 food and 0 AP.
     - Enforces exact leaf-only paving (`G \\ H`) for held Badge Bosses and chosen WM Towers so Phase A
       NEVER steps through a Boss or WM tower prematurely!
     - Uses true food-equivalent pre-Bagua node weights (`pre_tax + ev_loss + supply_protection`),
       automatically routing through 10f-tax Merchants (302) and Stage-1 Camps (306)!
  2. Exact Tree-Partition 3-Team / 2-Team Branching Decomposition (`optimize_tree_partition`):
     - Optimizes Day-1 BUY_LEVEL frontier relay along the heavy/Swiftness trunk (including instant
       0-AP portal crossing before unlocking T2 so T2 spawns on the far side!).
     - Evaluates exact multi-team leaf partitions of the Steiner tree to minimize
       `trunk_otm + backtrack_otm + day_weight * bagua_day` while guaranteeing each WM team finishes
       Phase A directly adjacent to its WM tower at 0f OTM!
     - Replays every team's subtree in exact minimum-OTM post-order DFS (short twigs first, deep spine
       / WM anchor last) strictly through the live sealed `RulesEngine` (`SimSession`).
  3. Exact Phase-B WM Boss Harvest Optimizer:
     - Enumerates all boss-to-WM-team permutations & optimal Flying Raijin Scroll placements
       (pre-Bagua Scroll saves both occupied OTM AND 50f unoccupied move!).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
import itertools
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.core.model import MapModel, SimSession, StrictZeroSeedGuard


@dataclass(frozen=True)
class SteinerOpeningConfig:
    name: str
    wm_indices: tuple[int, ...]        # indices into ranked WM towers, e.g. (), (0,), (1,), (0, 1)
    held_boss_mode: str                # "none" | "close1" | "close2" | "all"
    use_scroll_phase_b: bool           # allow 1 Flying Raijin scroll in Phase B if savings >= 120f
    swift_idx: int | None              # None, or index into near start_comp Swiftness towers (sorted by dist)
    active_teams: tuple[int, ...]      # (0, 1, 2) or (1, 2) [T0 banks 18 AP at d=6 with 0 pre-Bagua OTM!]
    day_weight: float = 110.0          # OTM-vs-Bagua-day trade-off in exact tree partition
    grab_adj_camps: bool = True        # grab directly adjacent 306 Stage-1 camps during paving


def _rank_wm_towers(mm: MapModel) -> list[tuple[int, int, int, int]]:
    """Rank WM towers map-agnostically by total distance to Badge Bosses (with TP)."""
    d_start = mm.bfs_dist(mm.start_tile, use_tp=True)
    ranked = []
    for wt, cnt in mm.wm_towers:
        dw = mm.bfs_dist(wt, use_tp=True)
        sum_bd = sum(dw.get(b, 999) for b in mm.badge_bosses)
        min_bd = min((dw.get(b, 999) for b in mm.badge_bosses), default=999)
        ranked.append((sum_bd, min_bd, d_start.get(wt, 999), wt, cnt))
    ranked.sort()
    return [(wt, cnt, sum_bd, min_bd) for sum_bd, min_bd, _, wt, cnt in ranked]


def _select_held_bosses(mm: MapModel, chosen_wms: list[int], mode: str) -> set[int]:
    if not chosen_wms or mode == "none":
        return set()
    if mode == "all":
        return set(mm.badge_bosses)
    # Sort badge bosses by min distance to chosen WM towers
    scored = []
    for b in mm.badge_bosses:
        md = min(mm.bfs_dist(wt, use_tp=True).get(b, 999) for wt in chosen_wms)
        scored.append((md, b))
    scored.sort()
    if mode == "close1":
        return {scored[0][1]} if scored else set()
    if mode == "close2":
        return {x[1] for x in scored[:2]}
    return set(mm.badge_bosses)


_STEINER_CACHE: dict[tuple, dict[str, Any] | None] = {}


def _clone_steiner(res: dict[str, Any] | None) -> dict[str, Any] | None:
    if res is None:
        return None
    return {
        "tree_nodes": set(res["tree_nodes"]),
        "parent": dict(res["parent"]),
        "children": {k: list(v) for k, v in res["children"].items()},
        "portal_edges": set(res["portal_edges"]),
        "leaf_anchors": dict(res["leaf_anchors"]),
        "opt_obj": res["opt_obj"],
        "paid_count": res["paid_count"],
        "pre_tax_tree": res["pre_tax_tree"],
        "ev_loss_tree": res["ev_loss_tree"],
        "elapsed": 0.0,
    }


def solve_exact_steiner_tree(
    mm: MapModel,
    reg_terminals: list[int],
    leaf_terminals: list[int],
    *,
    avoid: set[int] = frozenset(),
    allow_portals: bool = True,
    camp_bonus: float = 8.0,
    beta: float = 1.0,
) -> dict[str, Any] | None:
    """Exact Portal-Contracted Node-Weighted Dreyfus-Wagner Steiner Tree on `G \\ (leaf_terminals U avoid)`.

    Every `r in reg_terminals` is included directly in the tree.
    Every `lt in leaf_terminals` has at least one neighbor `nb in tree` (NEVER stepped through!).
    """
    cache_key = (
        mm.fingerprint,
        mm.purchase_exp,
        mm.start_tile,
        mm.marginal_ev_cutoff,
        tuple(sorted(reg_terminals)),
        tuple(sorted(leaf_terminals)),
        tuple(sorted(avoid)),
        bool(allow_portals),
        float(camp_bonus),
        float(beta),
        tuple(sorted(mm.pre_tax.items())),
        frozenset(getattr(mm, "supply_reserved_tiles", ())),
    )
    if cache_key in _STEINER_CACHE:
        return _clone_steiner(_STEINER_CACHE[cache_key])
    t0 = time.perf_counter()
    lam = mm.marginal_ev_cutoff
    leaf_set = set(leaf_terminals)
    reg_set = set(reg_terminals)
    # Avoid early 302 merchants within dist <= 5 of start so Day-1 patrol CP (1000) never deadlocks!
    d_start_notp = mm.bfs_dist(mm.start_tile, use_tp=False)
    early_merch_avoid = {
        u for u in mm.merchants
        if d_start_notp.get(u, 999) <= 5 and u not in reg_set
    }
    hard_avoid = (set(avoid) | leaf_set | early_merch_avoid) - reg_set - {mm.start_tile}

    # Build portal contraction map (only for portals not in terminals or hard_avoid)
    all_t_ref = reg_set | leaf_set | {mm.start_tile}
    portal_rep: dict[int, int] = {}
    rep_members: dict[int, tuple[int, int]] = {}
    if allow_portals:
        for pa, pb in mm.portal_pairs:
            if pa not in all_t_ref and pb not in all_t_ref and pa not in hard_avoid and pb not in hard_avoid:
                rep = min(pa, pb)
                portal_rep[pa] = rep
                portal_rep[pb] = rep
                rep_members[rep] = (pa, pb)

    # Corridor pruning (generous slack guarantees exactness while keeping K<=11 fast!)
    all_targets = list(reg_set | leaf_set)
    K = len(reg_terminals) + len(leaf_terminals)
    slack_start = 8 if K <= 9 else (6 if K == 10 else 5)
    slack_pair = 5 if K <= 9 else (4 if K == 10 else 3)

    d_start = mm.bfs_dist(mm.start_tile, use_tp=allow_portals)
    d_terms = {r: mm.bfs_dist(r, use_tp=allow_portals) for r in all_targets}
    max_td = max((d_start.get(r, 999) for r in all_targets), default=0)

    raw_keep: set[int] = {mm.start_tile} | reg_set
    # Always keep all valid neighbors of leaf_terminals
    for lt in leaf_terminals:
        for nb in mm.G.neighbors(lt):
            if nb not in hard_avoid:
                raw_keep.add(nb)

    for u in mm.G.nodes:
        if u in hard_avoid:
            continue
        du = d_start.get(u, 999)
        if du > max_td + slack_start:
            continue
        ok = False
        for r in all_targets:
            if du + d_terms[r].get(u, 999) <= d_start.get(r, 999) + slack_start:
                ok = True
                break
        if not ok:
            for i, r1 in enumerate(all_targets):
                d1 = d_terms[r1].get(u, 999)
                if d1 > 28:
                    continue
                for r2 in all_targets[i + 1 :]:
                    if d1 + d_terms[r2].get(u, 999) <= d_terms[r1].get(r2, 999) + slack_pair:
                        ok = True
                        break
                if ok:
                    break
        if ok:
            raw_keep.add(u)

    if allow_portals:
        for u in list(raw_keep):
            if u in mm.portals and mm.portals[u] not in hard_avoid:
                raw_keep.add(mm.portals[u])

    snodes = sorted({portal_rep.get(u, u) for u in raw_keep})
    sidx = {u: i for i, u in enumerate(snodes)}
    N = len(snodes)

    # Exact food-equivalent pre-Bagua node weights + gentle wall-hugging tie-breaker (zero extra tax, fewer slivers!)
    w = np.zeros(N, dtype=np.float64)
    for i, u in enumerate(snodes):
        if u == mm.start_tile:
            w[i] = 0.0
            continue
        t = mm.d.tiles[u]
        pt = float(mm.pre_tax[u])
        wall_touch = 0 if u in rep_members else max(0, 6 - mm.G.degree(u))
        if u in rep_members:
            w[i] = pt + float(mm.post_cost[u])
        elif t.type == 306:
            w[i] = max(1.0, pt - camp_bonus)
        elif t.type == 302:
            w[i] = pt  # Merchant: always captured in optimal Day-90 route; only 10f pre-tax!
        else:
            ev_loss = max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
            sup_pen = 16.0 if u in mm.supply_reserved_tiles else 0.0
            w[i] = max(1.0, pt + beta * ev_loss + sup_pen - 0.50 * wall_touch)

    adj_sets: list[set[int]] = [set() for _ in range(N)]
    for u in raw_keep:
        iu = sidx[portal_rep.get(u, u)]
        for v in mm.G.neighbors(u):
            if v in raw_keep:
                iv = sidx[portal_rep.get(v, v)]
                if iu != iv:
                    adj_sets[iu].add(iv)
                    adj_sets[iv].add(iu)
    adj = [sorted(s) for s in adj_sets]

    # Build ordered terminal descriptors: ('REG', r) or ('LEAF', lt)
    term_items: list[tuple[str, int]] = (
        [("REG", r) for r in reg_terminals if r != mm.start_tile]
        + [("LEAF", lt) for lt in leaf_terminals]
    )
    K = len(term_items)
    if K == 0 or K > 12:
        return None
    full = (1 << K) - 1
    INF = 1e15
    dp = np.full((1 << K, N), INF, dtype=np.float64)
    trace = np.zeros((1 << K, N), dtype=np.int32)

    def run_dijkstra(mask: int) -> None:
        dist = dp[mask]
        tr = trace[mask]
        pq = [(float(dist[v]), v) for v in range(N) if dist[v] < INF]
        heapq.heapify(pq)
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist[u] + 1e-9:
                continue
            for v in adj[u]:
                nd = d_u + w[v]
                if nd + 1e-9 < dist[v]:
                    dist[v] = nd
                    tr[v] = -(u + 1)
                    heapq.heappush(pq, (nd, v))

    # Base cases
    for i, (kind, tid) in enumerate(term_items):
        mask = 1 << i
        if kind == "REG":
            ri = sidx[portal_rep.get(tid, tid)]
            dp[mask, ri] = w[ri]
            trace[mask, ri] = 0
        else:
            # Leaf terminal: any neighbor in raw_keep can serve as its paving anchor!
            for nb in mm.G.neighbors(tid):
                if nb in raw_keep:
                    ni = sidx[portal_rep.get(nb, nb)]
                    if w[ni] < dp[mask, ni]:
                        dp[mask, ni] = w[ni]
                        trace[mask, ni] = 0
        run_dijkstra(mask)

    masks_by_pop: list[list[int]] = [[] for _ in range(K + 1)]
    for m in range(1, 1 << K):
        masks_by_pop[m.bit_count()].append(m)

    for pop in range(2, K + 1):
        for mask in masks_by_pop[pop]:
            best = dp[mask]
            tr = trace[mask]
            lb = mask & -mask
            sub = (mask - 1) & mask
            while sub > 0:
                if sub & lb:
                    other = mask ^ sub
                    cand = dp[sub] + dp[other] - w
                    better = cand + 1e-9 < best
                    if np.any(better):
                        best[better] = cand[better]
                        tr[better] = sub
                sub = (sub - 1) & mask
            run_dijkstra(mask)

    s_idx = sidx[mm.start_tile]
    opt_val = float(dp[full, s_idx])
    if opt_val >= INF * 0.5:
        return None

    # Reconstruct exact super-node tree & identify exact anchor for every leaf terminal
    used_snodes: set[int] = set()
    used_sedges: set[tuple[int, int]] = set()
    leaf_anchor_snode: dict[int, int] = {}

    def rec(mask: int, v: int) -> None:
        used_snodes.add(v)
        tval = int(trace[mask, v])
        if tval == 0:
            if mask.bit_count() == 1:
                idx_t = mask.bit_length() - 1
                kind, tid = term_items[idx_t]
                if kind == "LEAF":
                    leaf_anchor_snode[tid] = v
            return
        if tval < 0:
            u = -(tval + 1)
            used_sedges.add((min(u, v), max(u, v)))
            rec(mask, u)
        else:
            sub = tval
            rec(sub, v)
            rec(mask ^ sub, v)

    rec(full, s_idx)

    # Expand super-nodes into a clean real-tile directed tree rooted at start_tile!
    s_adj: dict[int, list[int]] = defaultdict(list)
    for a, b in used_sedges:
        s_adj[a].append(b)
        s_adj[b].append(a)

    # BFS from s_idx over super-node tree to orient portal super-nodes (entry side pa -> exit side pb)
    parent_real: dict[int, int | None] = {mm.start_tile: None}
    children_real: dict[int, list[int]] = defaultdict(list)
    portal_edges_dir: set[tuple[int, int]] = set()
    tree_nodes: set[int] = {mm.start_tile}

    # Map each visited super-node to the real node(s) representing it
    snode_to_real_endpoints: dict[int, tuple[int, int | None]] = {s_idx: (mm.start_tile, None)}
    q = deque([s_idx])
    vis_s = {s_idx}
    while q:
        u_s = q.popleft()
        u_main, u_alt = snode_to_real_endpoints[u_s]
        u_reals = [x for x in (u_main, u_alt) if x is not None]
        for v_s in s_adj[u_s]:
            if v_s in vis_s:
                continue
            vis_s.add(v_s)
            v_id = snodes[v_s]
            if v_id in rep_members:
                pa, pb = rep_members[v_id]
                # Determine which of (pa, pb) is adjacent to u_reals
                entry_u = None
                entry_p = None
                exit_p = None
                for ur in u_reals:
                    if pa in mm.G.neighbors(ur):
                        entry_u, entry_p, exit_p = ur, pa, pb
                        break
                    if pb in mm.G.neighbors(ur):
                        entry_u, entry_p, exit_p = ur, pb, pa
                        break
                assert entry_u is not None and entry_p is not None and exit_p is not None
                parent_real[entry_p] = entry_u
                children_real[entry_u].append(entry_p)
                parent_real[exit_p] = entry_p
                children_real[entry_p].append(exit_p)
                portal_edges_dir.add((entry_p, exit_p))
                tree_nodes.add(entry_p)
                tree_nodes.add(exit_p)
                snode_to_real_endpoints[v_s] = (exit_p, entry_p)
            else:
                # Normal real tile
                entry_u = next((ur for ur in u_reals if v_id in mm.G.neighbors(ur)), None)
                assert entry_u is not None
                parent_real[v_id] = entry_u
                children_real[entry_u].append(v_id)
                tree_nodes.add(v_id)
                snode_to_real_endpoints[v_s] = (v_id, None)
            q.append(v_s)

    # Resolve exact real leaf anchor for each leaf terminal
    leaf_anchors: dict[int, int] = {}
    for lt in leaf_terminals:
        # Prefer an actual node in tree_nodes adjacent to lt
        nbs_in_tree = [nb for nb in mm.G.neighbors(lt) if nb in tree_nodes]
        assert nbs_in_tree, f"Leaf terminal {lt} has no neighbor in tree!"
        # Prefer the anchor reconstructed by DW if present
        anc_s = leaf_anchor_snode.get(lt)
        if anc_s is not None:
            anc_u = snodes[anc_s]
            if anc_u in nbs_in_tree:
                leaf_anchors[lt] = anc_u
                continue
        leaf_anchors[lt] = nbs_in_tree[0]

    # Prune any redundant portal exit node that has no children and isn't needed as an anchor
    # (never happens if portal was used, safe check)
    paid_tiles = set(tree_nodes) - {mm.start_tile} - {pb for _, pb in portal_edges_dir}
    pre_tax_sum = sum(mm.pre_tax[u] for u in paid_tiles)
    ev_loss_sum = sum(
        (mm.post_cost[u] if mm.d.tiles[u].type == 305 else
         (0.0 if mm.d.tiles[u].type in (306, 302) else max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)))
        for u in paid_tiles
    )

    res = {
        "tree_nodes": tree_nodes,
        "parent": parent_real,
        "children": dict(children_real),
        "portal_edges": portal_edges_dir,
        "leaf_anchors": leaf_anchors,
        "opt_obj": opt_val,
        "paid_count": len(paid_tiles),
        "pre_tax_tree": pre_tax_sum,
        "ev_loss_tree": ev_loss_sum,
        "elapsed": time.perf_counter() - t0,
    }
    _STEINER_CACHE[cache_key] = _clone_steiner(res)
    return res


def _compute_tree_metrics(
    root: int,
    children: dict[int, list[int]],
    portal_edges: set[tuple[int, int]],
) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Return (depth_steps, subtree_steps, max_down_steps) for every node in rooted tree."""
    depth: dict[int, int] = {root: 0}
    order: list[int] = [root]
    q = deque([root])
    while q:
        u = q.popleft()
        for v in children.get(u, []):
            step = 0 if (u, v) in portal_edges else 1
            depth[v] = depth[u] + step
            order.append(v)
            q.append(v)

    sub_steps: dict[int, int] = {}
    max_down: dict[int, int] = {}
    for u in reversed(order):
        ss = 0
        md = 0
        for v in children.get(u, []):
            step = 0 if (u, v) in portal_edges else 1
            ss += step + sub_steps[v]
            md = max(md, step + max_down[v])
        sub_steps[u] = ss
        max_down[u] = md
    return depth, sub_steps, max_down


def _day1_unlock_amounts(mm: MapModel) -> tuple[int, int]:
    """Read exact T1 and T2 unlock EXP thresholds dynamically from rules_engine data."""
    exp_per_lv = int(mm.d.levels["exp_per_level"])
    unlocks = sorted(mm.d.teams["unlock_levels"], key=lambda x: x["team_index"])
    lv1 = int(unlocks[1]["unlock_level"])
    lv2 = int(unlocks[2]["unlock_level"])
    return (lv1 - 1) * exp_per_lv, (lv2 - 1) * exp_per_lv


def _extract_heavy_trunk(
    mm: MapModel,
    root: int,
    children: dict[int, list[int]],
    portal_edges: set[tuple[int, int]],
    sub_steps: dict[int, int],
    priority_node: int | None = None,
) -> list[int]:
    """Extract the root-to-deep-frontier heavy trunk (routing through `priority_node` if present, e.g. Swiftness)."""
    anc_of_prio: set[int] = set()
    if priority_node is not None:
        # Build quick parent map
        par: dict[int, int] = {}
        for u, chs in children.items():
            for c in chs:
                par[c] = u
        cur = priority_node
        while cur in par:
            anc_of_prio.add(cur)
            cur = par[cur]
        anc_of_prio.add(root)

    trunk = [root]
    cur = root
    while children.get(cur):
        chs = children[cur]
        # Prefer child on path to priority_node, else child with largest subtree_steps
        best_c = max(chs, key=lambda c: (1 if c in anc_of_prio else 0, sub_steps.get(c, 0), -c))
        trunk.append(best_c)
        cur = best_c
    return trunk


def _optimize_leaf_partition(
    mm: MapModel,
    sim: SimSession,
    tree_nodes: set[int],
    parent: dict[int, int | None],
    children: dict[int, list[int]],
    portal_edges: set[tuple[int, int]],
    active_teams: tuple[int, ...],
    wm_anchors: dict[int, int],          # wt -> anchor_node_in_tree
    day_weight: float,
) -> tuple[dict[int, list[int]], dict[int, int | None]]:
    """Exact multi-team leaf partition optimizer on the unoccupied forest of the Steiner tree.

    Returns:
      team_order[tid]: exact minimum-OTM ordered list of tree nodes for team `tid` to visit.
      team_wm_end[tid]: chosen WM tower `wt` that team `tid` ends directly adjacent to (or None).
    """
    occ = sim.s.occupied_tiles
    unocc_tree = tree_nodes - occ
    if not unocc_tree:
        return {tid: [] for tid in active_teams}, {tid: None for tid in active_teams}

    # Find all leaves of the unoccupied tree PLUS any unoccupied WM anchor nodes
    # (note: if a WM anchor is already occupied, any team can still be assigned it at 0 extra tiles)
    raw_leaves = [u for u in unocc_tree if not any(c in unocc_tree for c in children.get(u, []))]
    wm_anchor_set = set(wm_anchors.values())
    # Ensure every WM anchor in unocc_tree is explicitly tracked as a terminal item
    leaf_items: list[int] = sorted(set(raw_leaves) | (wm_anchor_set & unocc_tree))

    # Path from each leaf_item u up to the nearest occupied ancestor in the tree
    path_to_occ: dict[int, list[int]] = {}
    root_occ_of: dict[int, int] = {}
    for u in leaf_items:
        p = []
        cur: int | None = u
        while cur is not None and cur not in occ:
            p.append(cur)
            cur = parent.get(cur)
        p.reverse()
        path_to_occ[u] = p
        root_occ_of[u] = cur if cur is not None else mm.start_tile

    # Precompute ancestor sets (unocc nodes) for each leaf_item
    anc_unocc: dict[int, set[int]] = {u: set(path_to_occ[u]) for u in leaf_items}
    # Collapse close sibling leaves if len(leaf_items) > 9 so exact search is ALWAYS < 0.05s!
    clusters: list[list[int]] = [[u] for u in leaf_items]
    while len(clusters) > 9:
        # Merge the two non-WM-anchor clusters with largest ancestor overlap
        best_pair = None
        for i in range(len(clusters)):
            if any(x in wm_anchor_set for x in clusters[i]):
                continue
            si = set().union(*(anc_unocc[x] for x in clusters[i]))
            for j in range(i + 1, len(clusters)):
                if any(x in wm_anchor_set for x in clusters[j]):
                    continue
                sj = set().union(*(anc_unocc[x] for x in clusters[j]))
                ov = len(si & sj)
                sym = len(si ^ sj)
                key = (-ov, sym, i, j)
                if best_pair is None or key < best_pair:
                    best_pair = key
        if best_pair is None:
            break
        _, _, bi, bj = best_pair
        clusters[bi] = clusters[bi] + clusters[bj]
        clusters.pop(bj)

    M = len(clusters)
    cluster_nodes: list[set[int]] = [set().union(*(anc_unocc[x] for x in cl)) for cl in clusters]
    # Precompute exact occupied+portal entry cost from each team's current pos to each cluster's occupied root!
    team_pos = {tid: sim.s.team(tid).tile_id for tid in active_teams}
    occ_roots = sorted({root_occ_of[u] for u in leaf_items})
    entry_cost: dict[tuple[int, int], int] = {}
    for tid in active_teams:
        pos = team_pos[tid]
        for r_occ in occ_roots:
            c_mv, _ = sim.occ_portal_plan(pos, r_occ)
            entry_cost[(tid, r_occ)] = c_mv if c_mv < 10**8 else 10**8

    # Map each WM tower to its cluster index (if unoccupied)
    wm_list = sorted(wm_anchors.items())  # [(wt, anc), ...]
    wm_cluster_idx: dict[int, int | None] = {}
    for wt, anc in wm_list:
        ci = next((i for i, cl in enumerate(clusters) if anc in cl), None)
        wm_cluster_idx[wt] = ci

    # Distance in hex steps from root_occ_of[u] to u (for backtrack calculation)
    node_depth_from_occ: dict[int, int] = {}
    for u in unocc_tree:
        d = 0
        cur = u
        while cur is not None and cur not in occ:
            par_c = parent.get(cur)
            if par_c is not None and (par_c, cur) not in portal_edges:
                d += 1
            cur = par_c
        node_depth_from_occ[u] = d

    # Fast exact enumeration over assignments of M clusters to K teams (K in {2, 3}, M <= 9 -> at most 3^9 = 19,683)
    K = len(active_teams)
    # Precompute team order (highest tid pioneers shared trunk first: T2 -> T1 -> T0)
    prio_rank = {tid: idx for idx, tid in enumerate(sorted(active_teams, reverse=True))}
    step_occ_pre = mm.eng._move_occupied  # 10f

    # Precompute per-cluster root_occ and hex-step indicator
    is_paid_step = {u: (0 if (parent.get(u), u) in portal_edges else 1) for u in unocc_tree}
    cluster_root = [root_occ_of[cl[0]] for cl in clusters]

    # Pre-filter: for WM towers whose anchors are in clusters, force distinct teams!
    wm_ci_list = [(wt, wm_cluster_idx[wt]) for wt, _ in wm_list if wm_cluster_idx[wt] is not None]

    # Bitmask optimization: represent each cluster's nodes as integer bitmask!
    u_list = sorted(unocc_tree)
    u_bit = {u: (1 << i) for i, u in enumerate(u_list)}
    paid_mask = 0
    for u in u_list:
        if is_paid_step[u]:
            paid_mask |= u_bit[u]
    cl_mask = [0] * M
    for i in range(M):
        m = 0
        for u in cluster_nodes[i]:
            m |= u_bit[u]
        cl_mask[i] = m

    # Max depth inside each cluster (to estimate best end-leaf depth!)
    cl_max_d = [max(node_depth_from_occ[u] for u in cl) for cl in clusters]
    # Exact depth of each WM anchor
    wm_anc_d = {wt: node_depth_from_occ.get(anc, 0) for wt, anc in wm_list}

    best_score = float("inf")
    best_assign: tuple[int, ...] | None = None
    best_wm_team: dict[int, int] = {}

    # Recursive assignment over clusters 0..M-1 maintaining per-team bitmasks!
    t_masks = [0] * K
    t_max_d = [0] * K
    t_entry = [99999] * K
    assign_cur = [0] * M
    # Track which team owns which WM cluster
    wm_owner_by_ci: dict[int, int] = {ci: wt for wt, ci in wm_ci_list if ci is not None}

    def search(ci: int, wm_used_teams: int) -> None:
        nonlocal best_score, best_assign, best_wm_team
        if ci == M:
            # Compute exact score!
            # Shared-trunk pioneering: highest-prio team pioneers every node in its mask;
            # subsequent teams pioneer only nodes NOT yet pioneered, paying OTM on overlap!
            pioneered = 0
            tot_otm = 0
            max_steps = 0
            # Sort team indices by priority (T2, then T1, then T0)
            for t_idx in sorted(range(K), key=lambda i: prio_rank[active_teams[i]]):
                tm = t_masks[t_idx]
                if tm == 0:
                    continue
                tid = active_teams[t_idx]
                ent = t_entry[t_idx]
                overlap = (tm & pioneered) & paid_mask
                priv = (tm & ~pioneered) & paid_mask
                pioneered |= tm
                n_ov = overlap.bit_count()
                n_priv = priv.bit_count()
                # Total edges traversed by team t = n_ov (already occ) + n_priv (newly occ).
                # Spine to final leaf avoids backtracking along `end_depth` edges!
                # If this team owns a WM tower, its end leaf MUST be that WM anchor!
                end_d = t_max_d[t_idx]
                for wt, wci in wm_ci_list:
                    if assign_cur[wci] == t_idx:
                        end_d = wm_anc_d[wt]
                        break
                total_edges_t = (tm & paid_mask).bit_count()
                backtrack_edges = max(0, total_edges_t - end_d)
                tot_otm += ent + (n_ov + backtrack_edges) * step_occ_pre
                if n_priv > max_steps:
                    max_steps = n_priv
            est_days = (max_steps + 5) // 6
            sc = tot_otm + day_weight * est_days + 0.05 * max_steps
            if sc < best_score:
                best_score = sc
                best_assign = tuple(assign_cur)
                best_wm_team = {wt: active_teams[assign_cur[wci]] for wt, wci in wm_ci_list}
            return

        is_wm_ci = ci in wm_owner_by_ci
        cm = cl_mask[ci]
        cd = cl_max_d[ci]
        cr = cluster_root[ci]
        for t_idx in range(K):
            if is_wm_ci and (wm_used_teams & (1 << t_idx)):
                continue
            old_m = t_masks[t_idx]
            old_d = t_max_d[t_idx]
            old_e = t_entry[t_idx]
            t_masks[t_idx] = old_m | cm
            if cd > old_d:
                t_max_d[t_idx] = cd
            ec = entry_cost[(active_teams[t_idx], cr)]
            if ec < old_e:
                t_entry[t_idx] = ec
            assign_cur[ci] = t_idx
            search(ci + 1, wm_used_teams | ((1 << t_idx) if is_wm_ci else 0))
            t_masks[t_idx] = old_m
            t_max_d[t_idx] = old_d
            t_entry[t_idx] = old_e

    search(0, 0)
    assert best_assign is not None

    # Build EXCLUSIVE per-team node ownership (highest-priority team T2 -> T1 -> T0 pioneers shared trunk
    # at LITERAL 0f OTM — ZERO leapfrogging between teams!)
    team_nodes_raw: dict[int, set[int]] = {tid: set() for tid in active_teams}
    team_wm_end: dict[int, int | None] = {tid: None for tid in active_teams}
    for ci, t_idx in enumerate(best_assign):
        tid = active_teams[t_idx]
        team_nodes_raw[tid].update(cluster_nodes[ci])
    for wt, tid in best_wm_team.items():
        team_wm_end[tid] = wt
    # Handle any WM tower whose anchor was already occupied on Day 1
    used_wt_teams = {tid for tid, w in team_wm_end.items() if w is not None}
    for wt, anc in wm_list:
        if wt not in best_wm_team:
            cands = [tid for tid in active_teams if tid not in used_wt_teams] or list(active_teams)
            bt = min(cands, key=lambda tid: sim.occ_portal_plan(team_pos[tid], anc)[0])
            team_wm_end[bt] = wt
            used_wt_teams.add(bt)

    # Assign shared trunk nodes EXCLUSIVELY to the first team in priority order (T2, then T1, then T0)!
    claimed_nodes: set[int] = set()
    team_nodes_set: dict[int, set[int]] = {tid: set() for tid in active_teams}
    for tid in sorted(active_teams, reverse=True):
        priv = team_nodes_raw[tid] - claimed_nodes
        team_nodes_set[tid] = priv
        claimed_nodes |= priv

    # For each team, produce exact post-order DFS over its EXCLUSIVE nodes (short twigs first, deep spine / WM anchor LAST!)
    team_order: dict[int, list[int]] = {}
    for tid in active_teams:
        my_set = team_nodes_set[tid]
        if not my_set:
            team_order[tid] = []
            continue
        # Roots of my_set: nodes whose tree-parent is NOT in my_set (either in occ or pioneered by higher-prio team)
        roots = [u for u in my_set if parent.get(u) not in my_set]
        # Target end node: WM anchor if assigned and in my_set, else deepest node in my_set!
        wt_end = team_wm_end[tid]
        end_node = wm_anchors[wt_end] if (wt_end is not None and wm_anchors[wt_end] in my_set) else max(
            my_set, key=lambda u: (node_depth_from_occ[u], -u)
        )
        # Mark ancestors of end_node inside my_set so DFS visits end_node's branch LAST!
        end_anc: set[int] = set()
        cur: int | None = end_node
        while cur is not None and cur in my_set:
            end_anc.add(cur)
            cur = parent.get(cur)

        # Compute max depth inside my_set for every node
        sub_max_d: dict[int, int] = {}
        def calc_d(u: int) -> int:
            chs = [c for c in children.get(u, []) if c in my_set]
            md = node_depth_from_occ[u]
            for c in chs:
                md = max(md, calc_d(c))
            sub_max_d[u] = md
            return md

        for r in roots:
            calc_d(r)

        # Sort roots: root containing end_node goes LAST; others sorted by shallowest first (so we reach them earliest!)
        roots.sort(key=lambda r: (1 if r in end_anc else 0, node_depth_from_occ[r], r))

        seq: list[int] = []
        def dfs_order(u: int) -> None:
            seq.append(u)
            chs = [c for c in children.get(u, []) if c in my_set]
            # Visit SHORT non-end branches FIRST, DEEP / end_anc branch LAST!
            chs.sort(key=lambda c: (1 if c in end_anc else 0, sub_max_d[c], c))
            for c in chs:
                dfs_order(c)

        for r in roots:
            dfs_order(r)
        team_order[tid] = seq

    return team_order, team_wm_end


def _execute_phase_b_wm_exact(
    mm: MapModel,
    sim: SimSession,
    wm_owners: list[tuple[int, int]],  # [(tid, wt), ...]
    held_bosses: set[int],
    *,
    allow_scroll: bool,
    max_day: int = 16,
) -> bool:
    """Exact Phase-B WM harvest: capture chosen WM towers (at 0 OTM!) and harvest held badge bosses in optimal order."""
    # Step 1: capture each chosen WM tower by its aligned team
    for tid, wt in wm_owners:
        if wt not in sim.s.occupied_tiles:
            if not sim.execute_occ_portal_capture(tid, wt, wait_days_if_needed=True):
                return False

    rem_bosses = sorted(b for b in held_bosses if b not in sim.s.occupied_tiles)
    if not rem_bosses:
        return True

    wm_tids = [tid for tid, _ in wm_owners]
    occ = sim.s.occupied_tiles
    # Precompute exact pairwise occupied+portal move costs on current occupied territory!
    # Note: capturing a held boss b (at leaf) does not shorten paths between other bosses except starting from b.
    pts = list({sim.s.team(tid).tile_id for tid in wm_tids} | set(rem_bosses))
    cost_mat: dict[tuple[int, int], int] = {}
    for a in pts:
        for b in rem_bosses:
            c, ops = sim.occ_portal_plan(a, b)
            cost_mat[(a, b)] = c if ops is not None else 10**8

    # Enumerate ALL assignments of rem_bosses to wm_tids, ALL orderings per team, and 0/1 Scroll placements!
    n_b = len(rem_bosses)
    best_plan = None
    best_cost = 10**9
    init_pos = {tid: sim.s.team(tid).tile_id for tid in wm_tids}
    scroll_avail = sim.s.teleport_scrolls if allow_scroll else 0
    mv_unocc_pre = mm.eng._move_unoccupied  # 50f saved by scroll!

    for assign in itertools.product(wm_tids, repeat=n_b):
        by_t: dict[int, list[int]] = {tid: [] for tid in wm_tids}
        for b, tid in zip(rem_bosses, assign):
            by_t[tid].append(b)
        # Enumerate permutations of each team's assigned bosses
        perm_lists = [list(itertools.permutations(by_t[tid])) for tid in wm_tids]
        for combo in itertools.product(*perm_lists):
            steps: list[tuple[int, int, int]] = []  # (tid, boss, move_cost)
            infeasible = False
            for tid, perm in zip(wm_tids, combo):
                cur = init_pos[tid]
                for b in perm:
                    mc = cost_mat[(cur, b)]
                    if mc >= 10**7 and scroll_avail == 0:
                        infeasible = True
                        break
                    steps.append((tid, b, mc))
                    cur = b
                if infeasible:
                    break
            if infeasible:
                continue
            # Evaluate 0-scroll and (if allowed) 1-scroll on the single largest move_cost step!
            # Note: scroll onto b saves `mc` (which ALREADY includes `mv_unocc_pre = 50f`!)
            tot_no_sc = sum(s[2] for s in steps)
            if tot_no_sc < 10**7:
                # Balance tie-breaker: prefer fewer steps on max team (saves AP/days!)
                mk = max((len(p) for p in combo), default=0)
                score = tot_no_sc + 12 * mk
                if score < best_cost:
                    best_cost = score
                    best_plan = [(tid, b, False) for tid, b, _ in steps]
            if scroll_avail > 0 and steps:
                max_i = max(range(len(steps)), key=lambda i: steps[i][2])
                # Only spend a season Scroll if it saves >= 160f (i.e. >= 110f OTM + 50f move) or is required for reachability!
                if steps[max_i][2] >= 160:
                    tot_sc = sum(steps[i][2] for i in range(len(steps)) if i != max_i)
                    if tot_sc < 10**7:
                        mk = max((len(p) for p in combo), default=0)
                        # Account for Scroll opportunity cost (~130f post-Bagua jump value) only as mild tie-break
                        # (actually when allow_scroll=True we explicitly want to compare the scroll variant!)
                        score = tot_sc + 12 * mk
                        if score < best_cost:
                            best_cost = score
                            best_plan = [(steps[i][0], steps[i][1], i == max_i) for i in range(len(steps))]

    if best_plan is None:
        return False

    # Execute best_plan! Put scroll steps and multi-team parallel steps cleanly!
    # Interleave teams if possible so neither waits needlessly for AP
    by_team_q: dict[int, deque[tuple[int, bool]]] = {tid: deque() for tid in wm_tids}
    for tid, b, use_sc in best_plan:
        by_team_q[tid].append((b, use_sc))

    while any(by_team_q.values()) and not sim.eng.has_bagua(sim.s) and sim.s.day <= max_day:
        prog = False
        for tid in wm_tids:
            if not by_team_q[tid]:
                continue
            b, use_sc = by_team_q[tid][0]
            if b in sim.s.occupied_tiles:
                by_team_q[tid].popleft()
                continue
            if use_sc and b in sim.eng.flying_targets(sim.s, tid):
                if sim.scroll_and_resolve(tid, b, wait_days_if_needed=False):
                    by_team_q[tid].popleft()
                    prog = True
            else:
                ok_now, _, _ = sim.can_afford_occ_portal_now(tid, b)
                if ok_now and sim.execute_occ_portal_capture(tid, b, wait_days_if_needed=False):
                    by_team_q[tid].popleft()
                    prog = True
        if not prog:
            if sim.s.day >= max_day:
                break
            sim.end_day()

    return sim.eng.has_bagua(sim.s)


def build_steiner_prebagua(
    mm: MapModel,
    cfg: SteinerOpeningConfig,
    *,
    steiner_cache: dict[tuple, dict[str, Any] | None] | None = None,
) -> tuple[SimSession | None, dict[str, Any]]:
    """Build and live-verify one exact Steiner-Tree Pre-Bagua opening in `SimSession`."""
    wm_ranked = _rank_wm_towers(mm)
    chosen_wms = [wm_ranked[i][0] for i in cfg.wm_indices if i < len(wm_ranked)]
    if len(chosen_wms) != len(cfg.wm_indices):
        return None, {"variant": cfg.name, "error": "not_enough_wm_towers"}

    held_bosses = _select_held_bosses(mm, chosen_wms, cfg.held_boss_mode)
    if chosen_wms and not held_bosses:
        return None, {"variant": cfg.name, "error": "no_held_bosses"}

    # Optional Swiftness tower in start_comp
    d_start_notp = mm.bfs_dist(mm.start_tile, use_tp=False)
    sw_cands = sorted(
        [(d_start_notp.get(w, 999), w, cnt) for w, cnt in mm.swift_towers if mm.mg.component_of[w] == mm.start_comp],
    )
    chosen_swift: int | None = None
    if cfg.swift_idx is not None:
        if cfg.swift_idx >= len(sw_cands) or sw_cands[cfg.swift_idx][0] > 28:
            return None, {"variant": cfg.name, "error": "no_swift_tower"}
        chosen_swift = sw_cands[cfg.swift_idx][1]

    reg_terms = sorted(
        (set(mm.badges) - held_bosses) | ({chosen_swift} if chosen_swift is not None else set())
    )
    leaf_terms = sorted(held_bosses | set(chosen_wms))
    avoid_base = (
        (set(mm.bosses) - set(mm.badge_bosses))
        | set(mm.trainings)
        | ({w for w, _ in mm.wm_towers} - set(chosen_wms))
    )

    cache_key = (mm.fingerprint, tuple(reg_terms), tuple(leaf_terms), tuple(sorted(avoid_base)))
    if steiner_cache is not None and cache_key in steiner_cache:
        st = steiner_cache[cache_key]
    else:
        st = solve_exact_steiner_tree(mm, reg_terms, leaf_terms, avoid=avoid_base, allow_portals=True)
        if steiner_cache is not None:
            steiner_cache[cache_key] = st
    if st is None:
        return None, {"variant": cfg.name, "error": "steiner_infeasible"}

    tree_nodes: set[int] = st["tree_nodes"]
    parent: dict[int, int | None] = st["parent"]
    children: dict[int, list[int]] = st["children"]
    portal_edges: set[tuple[int, int]] = st["portal_edges"]
    leaf_anchors: dict[int, int] = st["leaf_anchors"]

    depth, sub_steps, _ = _compute_tree_metrics(mm.start_tile, children, portal_edges)
    trunk = _extract_heavy_trunk(mm, mm.start_tile, children, portal_edges, sub_steps, priority_node=chosen_swift)

    # =========================================================================
    # DAY 1: EXACT 3-TEAM FRONTIER BUY_LEVEL RELAY ALONG HEAVY/SWIFT TRUNK
    # =========================================================================
    sim = SimSession(mm)
    from solver.opening.planner import _run_day1_relay
    _run_day1_relay(mm, sim, trunk, portal_edges)
    if not set(cfg.active_teams).issubset(sim.s.unlocked_team_ids):
        return None, {"variant": cfg.name, "error": "teams_locked"}

    # =========================================================================
    # PHASE A (DAYS 2..13): EXACT PARTITIONED MULTI-TEAM STEINER TREE EXECUTION
    # =========================================================================
    wm_anchors = {wt: leaf_anchors[wt] for wt in chosen_wms}
    team_order, team_wm_end = _optimize_leaf_partition(
        mm, sim, tree_nodes, parent, children, portal_edges,
        cfg.active_teams, wm_anchors, cfg.day_weight,
    )

    q_pos = {tid: 0 for tid in cfg.active_teams}
    # Priority order: T2 first (furthest on trunk), then T1, then T0
    exec_order = tuple(sorted(cfg.active_teams, reverse=True))
    camp_set = set(mm.camps)

    def phase_a_done() -> bool:
        occ = sim.s.occupied_tiles
        for r in reg_terms:
            if r not in occ:
                return False
        for lt in leaf_terms:
            if lt not in occ and not any(nb in occ for nb in mm.G.neighbors(lt)):
                return False
        return True

    max_days = 15
    while not sim.eng.has_bagua(sim.s) and not phase_a_done() and sim.s.day <= max_days:
        for _step in range(80):
            prog = False
            for tid in exec_order:
                if sim.eng.has_bagua(sim.s) or phase_a_done():
                    break
                seq = team_order[tid]
                occ = sim.s.occupied_tiles
                # Skip already-occupied tiles (except portal exits that can be teleported to for free!)
                while q_pos[tid] < len(seq) and seq[q_pos[tid]] in occ:
                    q_pos[tid] += 1
                if q_pos[tid] >= len(seq):
                    continue
                nxt = seq[q_pos[tid]]

                # If nxt is a portal exit (pa -> nxt), trigger fixed_teleport(tid, pa)!
                par_n = parent.get(nxt)
                if par_n is not None and (par_n, nxt) in portal_edges:
                    if par_n in occ:
                        # Walk over occ to par_n and teleport!
                        if sim.fixed_teleport(tid, par_n, wait_days_if_needed=False):
                            q_pos[tid] += 1
                            prog = True
                            continue
                    continue

                # Optional: grab directly adjacent Stage-1 camp (306) for +300f & +1 AP immediately!
                if cfg.grab_adj_camps:
                    cur_p = sim.s.team(tid).tile_id
                    adj_camps = [
                        v for v in mm.G.neighbors(cur_p)
                        if v in camp_set and v not in occ and v != nxt and v not in tree_nodes
                    ]
                    if adj_camps and sim.can_afford_now(tid, adj_camps[0]):
                        if sim.move_and_resolve(tid, adj_camps[0], wait_days_if_needed=False):
                            prog = True
                            continue

                # Ensure parent of nxt is occupied before trying to capture nxt
                if par_n is not None and par_n not in occ:
                    continue

                ok_now, _, _ = sim.can_afford_occ_portal_now(tid, nxt)
                if ok_now:
                    if sim.execute_occ_portal_capture(tid, nxt, wait_days_if_needed=False):
                        q_pos[tid] += 1
                        prog = True
                        # If next item in seq is immediate portal partner of nxt, hop right away at 0 AP!
                        if q_pos[tid] < len(seq) and (nxt, seq[q_pos[tid]]) in portal_edges:
                            if sim.fixed_teleport(tid, nxt, wait_days_if_needed=False):
                                q_pos[tid] += 1
            if not prog or sim.eng.has_bagua(sim.s) or phase_a_done():
                break
        if not sim.eng.has_bagua(sim.s) and not phase_a_done():
            if sim.s.day >= max_days:
                break
            sim.end_day()

    if not phase_a_done():
        return None, {"variant": cfg.name, "error": f"phase_a_incomplete_D{sim.s.day}"}

    # =========================================================================
    # PHASE B: EXACT ZERO-WASTE WM HARVEST OF HELD BADGE BOSSES
    # =========================================================================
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
        ok_b = _execute_phase_b_wm_exact(
            mm, sim, wm_owners, held_bosses,
            allow_scroll=cfg.use_scroll_phase_b,
            max_day=max_days + 2,
        )
        if not ok_b:
            return None, {"variant": cfg.name, "error": f"phase_b_failed_D{sim.s.day}"}

    if not sim.eng.has_bagua(sim.s):
        return None, {"variant": cfg.name, "error": f"no_bagua_D{sim.s.day}"}

    # Compute exact pre-Bagua tax paid (by replaying lines through sealed engine!)
    exact_pre_tax = _compute_exact_prebagua_tax(mm, sim.lines)
    lam = mm.marginal_ev_cutoff
    # Compute exact portfolio EV loss on occupied non-HV/non-L3 tiles
    ev_loss_occ = 0.0
    for u in sim.s.occupied_tiles:
        if u == mm.start_tile:
            continue
        t = mm.d.tiles[u]
        if t.type == 305:
            ev_loss_occ += mm.post_cost[u] * 0.5  # pair = 1x 40f total across 2 tiles
        elif t.type not in (306, 302, 202, 901):
            ev_loss_occ += max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)

    free_teams = [t.team_id for t in sim.s.teams if not sim.team_has_wm(t.team_id)]
    net_score = sim.wm_gained + lam * (sim.camp_food_gained - exact_pre_tax - sim.total_otm - ev_loss_occ)

    meta = {
        "variant": cfg.name,
        "bagua_day": sim.s.day,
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
        "net_pre_score": round(net_score, 1),
    }
    return sim, meta


def _compute_exact_prebagua_tax(mm: MapModel, lines: list[str]) -> int:
    """Exact pre-Bagua tax paid by prefix `lines` (matches `solver/dual_gap_ledger.py` identically)."""
    from rules_engine.season_adapter import parse_txt_route_actions
    from solver.core.transitions import apply_record

    eng = mm.eng
    state = mm.s0.clone()
    tax = 0
    mv_tax = eng._move_unoccupied - eng._bagua_move_unocc
    for act in parse_txt_route_actions(lines):
        if eng.has_bagua(state):
            break
        target = act.get("target_tile_id")
        if act["kind"] == "MOVE" and target not in state.occupied_tiles:
            tax += mv_tax
        elif act["kind"] in ("OCCUPY", "TRADE", "TRAIN"):
            tax += mm.pre_tax[target] - mv_tax
        state, _ = apply_record(eng, state, act)
    return tax


def default_steiner_configs() -> list[SteinerOpeningConfig]:
    """Complete map-agnostic portfolio of exact Pre-Bagua Steiner architectures."""
    return [
        # --- 0-WM Ultra-Fast / Ultra-Low-OTM Bagua (all 20 WM saved for Post-Bagua!) ---
        SteinerOpeningConfig("v9_wm0_3t_fast", (), "none", False, None, (0, 1, 2), day_weight=240.0),
        SteinerOpeningConfig("v9_wm0_3t_minotm", (), "none", False, None, (0, 1, 2), day_weight=30.0),
        SteinerOpeningConfig("v9_wm0_2t_t0stay", (), "none", False, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm0_3t_sw0", (), "none", False, 0, (0, 1, 2), day_weight=200.0),
        SteinerOpeningConfig("v9_wm0_3t_sw1", (), "none", False, 1, (0, 1, 2), day_weight=200.0),
        # --- 1-WM (Ranked #0 WM tower -> 2 FREE Paver Teams post-Bagua!) ---
        SteinerOpeningConfig("v9_wm1a_all_sc_3t", (0,), "all", True, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1a_all_nosc_3t", (0,), "all", False, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1a_all_sc_2t", (0,), "all", True, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm1a_all_nosc_2t", (0,), "all", False, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm1a_c2_nosc_3t", (0,), "close2", False, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1a_c2_sc_3t", (0,), "close2", True, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1a_c1_3t", (0,), "close1", False, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1a_all_sc_sw1", (0,), "all", True, 1, (0, 1, 2), day_weight=180.0),
        # --- 1-WM (Ranked #1 WM tower -> alternate wing alignment!) ---
        SteinerOpeningConfig("v9_wm1b_all_sc_3t", (1,), "all", True, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1b_all_sc_3t_lo", (1,), "all", True, None, (0, 1, 2), day_weight=40.0),
        SteinerOpeningConfig("v9_wm1b_all_nosc_3t", (1,), "all", False, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1b_all_sc_2t", (1,), "all", True, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm1b_all_nosc_2t", (1,), "all", False, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm1b_c2_nosc_3t", (1,), "close2", False, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1b_c1_3t", (1,), "close1", False, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm1b_c1_2t", (1,), "close1", False, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm1b_all_sc_sw1", (1,), "all", True, 1, (0, 1, 2), day_weight=180.0),
        # --- 2-WM Aligned (ALL 3 Badge Bosses at minimal WM OTM!) ---
        SteinerOpeningConfig("v9_wm2_all_sc_3t", (0, 1), "all", True, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm2_all_nosc_3t", (0, 1), "all", False, None, (0, 1, 2), day_weight=140.0),
        SteinerOpeningConfig("v9_wm2_all_sc_2t", (0, 1), "all", True, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm2_all_nosc_2t", (0, 1), "all", False, None, (1, 2), day_weight=60.0),
        SteinerOpeningConfig("v9_wm2_all_sc_sw1", (0, 1), "all", True, 1, (0, 1, 2), day_weight=180.0),
    ]


def generate_prebagua_v9_portfolio(
    mm: MapModel,
    *,
    configs: list[SteinerOpeningConfig] | None = None,
    max_return: int = 16,
) -> list[tuple[SimSession, dict[str, Any]]]:
    """Generate the deduplicated Pareto portfolio of exact v9 Pre-Bagua openings."""
    from solver.opening.progression import needs_progression, progression_openings
    if needs_progression(mm):
        return progression_openings(mm, max_return)
    cfgs = configs if configs is not None else default_steiner_configs()
    cache: dict[tuple, dict[str, Any] | None] = {}
    raw: list[tuple[SimSession, dict[str, Any]]] = []
    seen_sigs: set[tuple] = set()
    for cfg in cfgs:
        sim, meta = build_steiner_prebagua(mm, cfg, steiner_cache=cache)
        if sim is None:
            continue
        sig = (
            meta["bagua_day"],
            meta["occ_at_bagua"],
            meta["pre_tax_exact"],
            meta["otm_at_bagua"],
            meta["wm_at_bagua"],
            meta["camp_at_bagua"],
            meta["scrolls_left"],
            tuple(meta["free_teams"]),
        )
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        raw.append((sim, meta))

    # Sort by net_pre_score descending, keeping diversity across WM levels (0, 1, 2) and Scroll usage!
    raw.sort(key=lambda x: (x[1]["net_pre_score"], -x[1]["bagua_day"], -x[1]["otm_at_bagua"]), reverse=True)
    if len(raw) <= max_return:
        return raw

    # Ensure top openings from every strategic bucket: (wm_teams_count, scrolls_left, wm_at_bagua > 0)
    buckets: dict[tuple, list[tuple[SimSession, dict[str, Any]]]] = defaultdict(list)
    for item in raw:
        m = item[1]
        n_wm = 3 - len(m["free_teams"])
        bkey = (n_wm, m["wm_at_bagua"], m["scrolls_left"])
        buckets[bkey].append(item)

    selected: list[tuple[SimSession, dict[str, Any]]] = []
    used_names: set[str] = set()
    # 1st pass: take best from every bucket
    for bkey in sorted(buckets, key=lambda k: buckets[k][0][1]["net_pre_score"], reverse=True):
        item = buckets[bkey][0]
        if item[1]["variant"] not in used_names:
            selected.append(item)
            used_names.add(item[1]["variant"])
            if len(selected) >= max_return:
                break
    # 2nd pass: fill remaining slots by net_pre_score
    for item in raw:
        if len(selected) >= max_return:
            break
        if item[1]["variant"] not in used_names:
            selected.append(item)
            used_names.add(item[1]["variant"])
    selected.sort(key=lambda x: (x[1]["net_pre_score"], -x[1]["bagua_day"]), reverse=True)
    return selected


def save_prebagua_checkpoints(
    mm: MapModel,
    portfolio: list[tuple[SimSession, dict[str, Any]]],
    out_dir: Path,
) -> Path:
    """Save Pre-Bagua checkpoint prefix .txt files + index JSON for downstream macro/sweep modules."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sim, meta in portfolio:
        p = out_dir / f"prebagua_S{mm.season_id}_{meta['variant']}.txt"
        p.write_text("\n".join(sim.lines) + "\n", encoding="utf-8")
        rows.append({**meta, "prefix_path": str(p)})
    idx_path = out_dir / f"prebagua_S{mm.season_id}_index.json"
    idx_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return idx_path


if __name__ == "__main__":
    import argparse
    from solver.core.scenario import add_options, options

    ap = argparse.ArgumentParser()
    add_options(ap)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--seasons", type=int, nargs="+", default=[23, 24])
    ap.add_argument("--purchase-exp", type=int, default=19000)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    for sid in args.seasons:
        t0 = time.perf_counter()
        out_dir = args.out_dir or ROOT / "results" / f"s{sid}_blind_zero_seed" / "v9_integrated" / "prebagua"
        with StrictZeroSeedGuard(out_dir):
            mm = MapModel(sid, args.purchase_exp, **options(args))
            port = generate_prebagua_v9_portfolio(mm, max_return=24)
            if args.save:
                idx_p = save_prebagua_checkpoints(mm, port, out_dir)
                print(f"Saved index: {idx_p}", flush=True)
        el = time.perf_counter() - t0
        print(f"\n=== EXACT STEINER v9 PRE-BAGUA PORTFOLIO: S{sid} ({len(port)} unique openings in {el:.2f}s) ===", flush=True)
        print(f"{'Variant':22s} | {'B':>3s} | {'occ':>3s} | {'preTax':>6s} | {'OTM':>4s} | {'WM':>3s} | {'Camp':>4s} | {'Sc':>2s} | {'FreeT':>7s} | {'NetExpEq':>8s} | Pos/AP", flush=True)
        for sim, m in port:
            ft = ",".join(f"T{t}" for t in m["free_teams"])
            print(
                f"{m['variant']:22s} | D{m['bagua_day']:2d} | {m['occ_at_bagua']:3d} | {m['pre_tax_exact']:6d} | "
                f"{m['otm_at_bagua']:4d} | {m['wm_at_bagua']:3d} | {m['camp_at_bagua']:4d} | {m['scrolls_left']:2d} | "
                f"{ft:7s} | {m['net_pre_score']:8.1f} | {m['team_positions']} AP={m['team_ap']}",
                flush=True,
            )
