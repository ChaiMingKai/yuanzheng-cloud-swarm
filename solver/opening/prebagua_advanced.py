"""Universal v10 Non-Tree / Anti-Leapfrog / Multi-WM Pre-Bagua Opening Engine.

100% map-agnostic, strict zero-seed (reads ONLY MapModel(season_id)).
Directly attacks the 3 structural causes of Pre-Bagua OTM (~1,050-1,140f):
1. Anti-Leapfrog Straight-Corridor Relay: never let two teams leapfrog down a
   degree-2 trunk/bottleneck; trailing teams diverge onto disjoint branches or
   grab local Stage-1 camps / local WM tower at 0f OTM until the lead reaches a fork.
2. Cycle-Shortcut Twig Transitions: when switching between branches, compare
   backtracking OTM (`10f * steps`) against fresh low-tax shortcut chords on `mm.G`
   (`pre_tax + ev_loss`), taking 0-OTM cycle chords whenever cheaper!
3. Exact Economic Multi-WM Phase-B: evaluates 0-WM, 1-WM (all/econ/close2/close1),
   and true 2-WM split (both WM towers on distinct wings!), with both `scroll=0`
   and `scroll=1` variants, plus optional local start_comp Stage-1 camp harvesting.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
from math import inf
from typing import Any

import networkx as nx

from solver.core.model import MapModel, SimSession
from solver.opening.steiner_milp import (
    _compute_exact_prebagua_tax,
    _compute_tree_metrics,
    _day1_unlock_amounts,
    _extract_heavy_trunk,
    _rank_wm_towers,
    _select_held_bosses,
    solve_exact_steiner_tree,
)


@dataclass(frozen=True)
class V10OpeningConfig:
    name: str
    wm_indices: tuple[int, ...]        # (), (0,), (1,), (0, 1)
    held_mode: str                     # "none", "all", "econ", "close2", "close1"
    use_scroll: bool                   # allow 1 Flying Raijin scroll in Phase B
    day_weight: float                  # trade-off between earlier Bagua day vs OTM
    use_chords: bool = True            # allow 0-OTM fresh cycle shortcuts between twigs
    fork_day1: bool = False            # let T0/T1 diverge onto side branches on Day 1 if available
    anti_leapfrog: bool = True         # strictly prevent 2 teams walking same corridor before fork
    grab_adj_camps: bool = True        # grab adjacent Stage-1 camps (+300f, +1 AP) en route
    active_teams: tuple[int, ...] = (0, 1, 2)


def _fresh_shortcut_path(
    mm: MapModel,
    sim: SimSession,
    src: int,
    dst: int,
    *,
    avoid: set[int],
    max_fresh_steps: int = 5,
) -> tuple[float, list[int]] | None:
    """Find a low-tax fresh cycle shortcut from `src` to `dst` if strictly cheaper than OTM backtracking."""
    occ = sim.s.occupied_tiles
    otm_cost, _ = sim.occ_portal_plan(src, dst)
    if otm_cost <= 30:
        return None
    lam = mm.marginal_ev_cutoff
    # Cost of taking a fresh tile v strictly as a bridge = pre_tax[v] + ev_loss(v) - camp_bonus(v)
    # Note: we must land on dst (already paid either way), so only price intermediate fresh nodes!
    best_dist: dict[tuple[int, int], float] = {(src, 0): 0.0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {(src, 0): None}
    pq: list[tuple[float, int, int]] = [(0.0, 0, src)]
    step_occ = sim.eng._move_occupied  # 10f
    camp_set = set(mm.camps)

    while pq:
        d, used_fresh, u = heapq.heappop(pq)
        if d > best_dist.get((u, used_fresh), inf) + 1e-9:
            continue
        if d >= otm_cost - 5.0:
            break
        if u == dst:
            # Reconstruct node path (excluding src)
            path = []
            cur: tuple[int, int] | None = (u, used_fresh)
            while cur is not None and cur[0] != src:
                path.append(cur[0])
                cur = parent[cur]
            path.reverse()
            # Only worthwhile if it actually uses >=1 intermediate fresh tile!
            if any(x not in occ and x != dst for x in path):
                return d, path
            return None

        for v in mm.G.neighbors(u):
            if v == dst:
                nd = d
                nf = used_fresh
            elif v in occ:
                nd = d + step_occ
                nf = used_fresh
            else:
                if v in avoid or used_fresh >= max_fresh_steps:
                    continue
                if v in camp_set:
                    w = 0.0  # Stage-1 camp pays +300f & +1 AP -> huge win!
                else:
                    ev_loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / lam)
                    w = mm.pre_tax[v] + ev_loss
                nd = d + w
                nf = used_fresh + 1
            if nd < otm_cost - 5.0 and nd < best_dist.get((v, nf), inf):
                best_dist[(v, nf)] = nd
                parent[(v, nf)] = (u, used_fresh)
                heapq.heappush(pq, (nd, nf, v))
    return None


def _select_econ_held_bosses(
    mm: MapModel,
    chosen_wms: list[int],
    mode: str,
) -> set[int]:
    """Map-agnostic economic selection of Badge Bosses to hold for WM."""
    if not chosen_wms or mode == "none":
        return set()
    if mode in ("all", "close2", "close1"):
        return _select_held_bosses(mm, chosen_wms, mode)
    # "econ": hold every badge boss whose shortest distance from nearest chosen WM tower
    # (or from another closer held boss) is strictly profitable vs (wm_bonus - max_normal_wm) / rho!
    lam = mm.marginal_ev_cutoff
    step_pre = mm.eng._move_occupied  # 10f
    bosses = sorted(mm.badge_bosses)
    dists = {u: mm.bfs_dist(u, use_tp=True) for u in list(chosen_wms) + bosses}
    # Start from chosen_wms, greedily add bosses whose incremental walk * 10f <= 0.85 * net_wm_food
    anchors = list(chosen_wms)
    held: set[int] = set()
    for _ in range(len(bosses)):
        best = None
        for b in bosses:
            if b in held:
                continue
            net_food = (mm.wm_bonus[b] - mm.max_normal_wm) / lam
            d_min = min(dists[a].get(b, 999) for a in anchors)
            walk_food = d_min * step_pre
            margin = net_food - walk_food
            if margin >= 40.0 and (best is None or margin > best[0]):
                best = (margin, b)
        if best is None:
            break
        held.add(best[1])
        anchors.append(best[1])
    if not held:
        return _select_held_bosses(mm, chosen_wms, "close1")
    return held


def _decompose_subtrees_after_day1(
    mm: MapModel,
    sim: SimSession,
    tree_nodes: set[int],
    parent: dict[int, int | None],
    children: dict[int, list[int]],
    portal_edges: set[tuple[int, int]],
    active_teams: tuple[int, ...],
    wm_anchors: dict[int, int],
    day_weight: float,
    anti_leapfrog: bool,
) -> tuple[dict[int, list[int]], dict[int, int | None]]:
    """Decompose unoccupied Steiner tree into balanced, zero-leapfrog per-team sequences.

    Key improvement over prebagua_milp._optimize_leaf_partition:
    1. Identifies true branch-split clusters (each leaf/branch beyond the shared bottleneck).
    2. Never lets two teams leapfrog along the same straight bottleneck corridor:
       if all unoccupied nodes stem from ONE single root behind a straight corridor,
       the lead team pioneers the straight corridor up to the first true fork at 0f OTM,
       and only after the fork do teams fan out onto disjoint subtrees!
    3. Explicitly optimizes BOTH total OTM (including team entry from Day-1 position)
       AND makespan across ALL 3 teams (eliminating idle T0!).
    """
    occ = sim.s.occupied_tiles
    unocc = {u for u in tree_nodes if u not in occ}
    if not unocc:
        return {tid: [] for tid in active_teams}, {tid: None for tid in active_teams}

    # Find each unocc node's ancestor-in-occ and depth from occ
    root_occ_of: dict[int, int] = {}
    depth_occ: dict[int, int] = {}
    for u in unocc:
        cur = u
        d = 0
        while cur is not None and cur not in occ:
            par = parent.get(cur)
            if par is not None and (par, cur) not in portal_edges:
                d += 1
            cur = par
        root_occ_of[u] = cur if cur is not None else mm.start_tile
        depth_occ[u] = d

    # Identify all leaves in `unocc` plus WM anchors in `unocc`
    unocc_ch = {u: [c for c in children.get(u, []) if c in unocc] for u in unocc}
    leaves = sorted(u for u in unocc if not unocc_ch[u])
    wm_list = list(wm_anchors.items())
    for _, anc in wm_list:
        if anc in unocc and anc not in leaves:
            leaves.append(anc)
    leaves = sorted(set(leaves))

    # Build path from root_occ to each leaf
    leaf_path: dict[int, set[int]] = {}
    for lf in leaves:
        path = set()
        cur: int | None = lf
        while cur is not None and cur in unocc:
            path.add(cur)
            cur = parent.get(cur)
        leaf_path[lf] = path

    # Merge sibling leaves that share a deep twig (<= 3 distinct edges) to keep cluster count <= 11
    clusters: list[list[int]] = [[lf] for lf in leaves]
    while len(clusters) > 11:
        best_pair = None
        for i in range(len(clusters)):
            pi = set().union(*(leaf_path[lf] for lf in clusters[i]))
            for j in range(i + 1, len(clusters)):
                pj = set().union(*(leaf_path[lf] for lf in clusters[j]))
                sym = len(pi ^ pj)
                if best_pair is None or sym < best_pair[0]:
                    best_pair = (sym, i, j)
        assert best_pair is not None
        _, i, j = best_pair
        clusters[i].extend(clusters[j])
        clusters.pop(j)

    M = len(clusters)
    cl_nodes = [set().union(*(leaf_path[lf] for lf in cl)) for cl in clusters]
    cl_root = [root_occ_of[cl[0]] for cl in clusters]
    cl_max_d = [max(depth_occ[u] for u in cl) for cl in clusters]

    wm_cl_idx: dict[int, int | None] = {}
    for wt, anc in wm_list:
        found = next((i for i, cl in enumerate(clusters) if anc in cl), None)
        if found is None and anc in unocc:
            found = next((i for i, ns in enumerate(cl_nodes) if anc in ns), None)
        wm_cl_idx[wt] = found

    # Precompute team entry cost to every root_occ
    team_pos = {tid: sim.s.team(tid).tile_id for tid in active_teams}
    entry_cost: dict[tuple[int, int], int] = {}
    for tid in active_teams:
        for ro in set(cl_root):
            c, ops = sim.occ_portal_plan(team_pos[tid], ro)
            entry_cost[(tid, ro)] = c if ops is not None else 10**6

    # Bitmasks for fast exact search over K^M assignments
    u_list = sorted(unocc)
    u_bit = {u: (1 << i) for i, u in enumerate(u_list)}
    paid_mask = 0
    for u in u_list:
        if (parent.get(u), u) not in portal_edges:
            paid_mask |= u_bit[u]
    cl_mask = [0] * M
    for i in range(M):
        m = 0
        for u in cl_nodes[i]:
            m |= u_bit[u]
        cl_mask[i] = m

    K = len(active_teams)
    # Pioneer order: team closest to deepest cluster pioneers shared trunk first (usually T2 -> T1 -> T0)
    team_order_prio = sorted(
        range(K),
        key=lambda idx: (
            min(entry_cost[(active_teams[idx], ro)] for ro in set(cl_root)),
            -active_teams[idx],
        ),
    )
    step_pre = mm.eng._move_occupied  # 10f
    wm_ci_list = [(wt, wm_cl_idx[wt]) for wt, _ in wm_list if wm_cl_idx[wt] is not None]
    wm_owner_by_ci = {ci: wt for wt, ci in wm_ci_list if ci is not None}
    wm_anc_d = {wt: depth_occ.get(anc, 0) for wt, anc in wm_list}

    best_score = inf
    best_assign: tuple[int, ...] | None = None
    best_wm_team: dict[int, int] = {}

    t_masks = [0] * K
    t_max_d = [0] * K
    t_entry = [10**8] * K
    cur_assign = [0] * M

    def dfs(ci: int, wm_used: int) -> None:
        nonlocal best_score, best_assign, best_wm_team
        if ci == M:
            pioneered = 0
            tot_otm = 0
            max_days_t = 0.0
            max_priv = 0
            # Track pioneer wait: if trailing team needs shared trunk pioneered by lead team,
            # its effective arrival day = pioneer_steps_to_fork/6 + priv_steps/6, with ZERO leapfrog OTM!
            for idx in team_order_prio:
                tm = t_masks[idx]
                if tm == 0:
                    continue
                ent = t_entry[idx]
                overlap = (tm & pioneered) & paid_mask
                priv = (tm & ~pioneered) & paid_mask
                pioneered |= tm
                n_ov = overlap.bit_count()
                n_priv = priv.bit_count()
                end_d = t_max_d[idx]
                for wt, wci in wm_ci_list:
                    if cur_assign[wci] == idx:
                        end_d = wm_anc_d[wt]
                        break
                tot_edges = (tm & paid_mask).bit_count()
                backtrack = max(0, tot_edges - end_d)
                # Under anti_leapfrog, trailing team walks the already-paved shared trunk ONCE
                # (10f * n_ov) — NO leapfrog — and then walks its private subtree!
                tot_otm += ent + (n_ov + backtrack) * step_pre
                # Effective days for this team: if it has overlap, it waits until overlap is paved (at most n_ov/6 days)
                eff_steps = n_priv + (n_ov if anti_leapfrog and n_ov > 0 else 0)
                if n_priv > max_priv:
                    max_priv = n_priv
                d_t = (eff_steps + 5) // 6
                if d_t > max_days_t:
                    max_days_t = d_t
            sc = tot_otm + day_weight * max_days_t + 0.08 * max_priv
            if sc < best_score:
                best_score = sc
                best_assign = tuple(cur_assign)
                best_wm_team = {wt: active_teams[cur_assign[wci]] for wt, wci in wm_ci_list}
            return

        is_wm = ci in wm_owner_by_ci
        cm = cl_mask[ci]
        cd = cl_max_d[ci]
        cr = cl_root[ci]
        for idx in range(K):
            if is_wm and (wm_used & (1 << idx)):
                continue
            om, od, oe = t_masks[idx], t_max_d[idx], t_entry[idx]
            t_masks[idx] = om | cm
            if cd > od:
                t_max_d[idx] = cd
            ec = entry_cost[(active_teams[idx], cr)]
            if ec < oe:
                t_entry[idx] = ec
            cur_assign[ci] = idx
            dfs(ci + 1, wm_used | ((1 << idx) if is_wm else 0))
            t_masks[idx], t_max_d[idx], t_entry[idx] = om, od, oe

    dfs(0, 0)
    assert best_assign is not None

    team_raw: dict[int, set[int]] = {tid: set() for tid in active_teams}
    team_wm_end: dict[int, int | None] = {tid: None for tid in active_teams}
    for ci, idx in enumerate(best_assign):
        team_raw[active_teams[idx]].update(cl_nodes[ci])
    for wt, tid in best_wm_team.items():
        team_wm_end[tid] = wt
    used_wt = {tid for tid, w in team_wm_end.items() if w is not None}
    for wt, anc in wm_list:
        if wt not in best_wm_team:
            cands = [tid for tid in active_teams if tid not in used_wt] or list(active_teams)
            bt = min(cands, key=lambda tid: sim.occ_portal_plan(team_pos[tid], anc)[0])
            team_wm_end[bt] = wt
            used_wt.add(bt)

    # Exclusive ownership: lead team pioneers ALL shared trunk nodes FIRST -> ZERO leapfrogging!
    claimed: set[int] = set()
    team_sets: dict[int, set[int]] = {tid: set() for tid in active_teams}
    for idx in team_order_prio:
        tid = active_teams[idx]
        priv = team_raw[tid] - claimed
        team_sets[tid] = priv
        claimed |= priv

    # Build DFS order per team (short twigs first, WM anchor / deepest leaf LAST)
    team_seq: dict[int, list[int]] = {}
    for tid in active_teams:
        ms = team_sets[tid]
        if not ms:
            team_seq[tid] = []
            continue
        roots = [u for u in ms if parent.get(u) not in ms]
        wt_end = team_wm_end[tid]
        end_node = (
            wm_anchors[wt_end]
            if (wt_end is not None and wm_anchors[wt_end] in ms)
            else max(ms, key=lambda u: (depth_occ[u], -u))
        )
        end_anc: set[int] = set()
        cur: int | None = end_node
        while cur is not None and cur in ms:
            end_anc.add(cur)
            cur = parent.get(cur)

        sub_d: dict[int, int] = {}
        def calc_d(u: int) -> int:
            md = depth_occ[u]
            for c in children.get(u, []):
                if c in ms:
                    md = max(md, calc_d(c))
            sub_d[u] = md
            return md

        for r in roots:
            calc_d(r)
        roots.sort(key=lambda r: (1 if r in end_anc else 0, depth_occ[r], r))

        seq: list[int] = []
        def emit(u: int) -> None:
            seq.append(u)
            chs = [c for c in children.get(u, []) if c in ms]
            chs.sort(key=lambda c: (1 if c in end_anc else 0, sub_d[c], c))
            for c in chs:
                emit(c)

        for r in roots:
            emit(r)
        team_seq[tid] = seq

    return team_seq, team_wm_end


def _execute_phase_b_v10(
    mm: MapModel,
    sim: SimSession,
    wm_owners: list[tuple[int, int]],
    held_bosses: set[int],
    *,
    allow_scroll: bool,
) -> bool:
    """Exact Phase-B multi-carrier WM harvest with 0/1 scroll placement."""
    for tid, wt in wm_owners:
        if wt not in sim.s.occupied_tiles:
            if not sim.execute_occ_portal_capture(tid, wt, wait_days_if_needed=True):
                return False

    rem = sorted(b for b in held_bosses if b not in sim.s.occupied_tiles)
    if not rem:
        return True

    wm_tids = [tid for tid, _ in wm_owners]
    pts = list({sim.s.team(tid).tile_id for tid in wm_tids} | set(rem))
    cost_mat: dict[tuple[int, int], int] = {}
    for a in pts:
        for b in rem:
            c, ops = sim.occ_portal_plan(a, b)
            cost_mat[(a, b)] = c if ops is not None else 10**8

    init_pos = {tid: sim.s.team(tid).tile_id for tid in wm_tids}
    scroll_avail = sim.s.teleport_scrolls if allow_scroll else 0
    mv_unocc = mm.eng._move_unoccupied

    best_plan = None
    best_cost = 10**9
    for assign in itertools.product(wm_tids, repeat=len(rem)):
        by_t: dict[int, list[int]] = {tid: [] for tid in wm_tids}
        for b, tid in zip(rem, assign):
            by_t[tid].append(b)
        perms = [list(itertools.permutations(by_t[tid])) for tid in wm_tids]
        for combo in itertools.product(*perms):
            steps: list[tuple[int, int, int]] = []
            tot = 0
            ok = True
            for tid, seq in zip(wm_tids, combo):
                cur = init_pos[tid]
                for b in seq:
                    c = cost_mat[(cur, b)]
                    if c >= 10**7:
                        ok = False
                        break
                    steps.append((tid, b, c))
                    tot += c
                    cur = b
                if not ok:
                    break
            if not ok:
                continue
            # Evaluate without scroll and with scroll on single most expensive leg
            scroll_idx = -1
            eff = tot
            if scroll_avail > 0 and steps:
                mi = max(range(len(steps)), key=lambda i: steps[i][2])
                if steps[mi][2] + mv_unocc >= 140:
                    eff = tot - steps[mi][2] - mv_unocc
                    scroll_idx = mi
            if eff < best_cost:
                best_cost = eff
                best_plan = (steps, scroll_idx)

    if best_plan is None:
        return False
    steps, scroll_idx = best_plan
    for idx, (tid, b, _) in enumerate(steps):
        if idx == scroll_idx and sim.s.teleport_scrolls > 0:
            if not sim.scroll_and_resolve(tid, b, wait_days_if_needed=True):
                return False
        else:
            if not sim.execute_occ_portal_capture(tid, b, wait_days_if_needed=True):
                return False
    return True


def build_v10_opening(
    mm: MapModel,
    cfg: V10OpeningConfig,
    *,
    steiner_cache: dict[tuple, dict[str, Any] | None] | None = None,
) -> tuple[SimSession | None, dict[str, Any]]:
    """Build a single v10 zero-seed Pre-Bagua opening."""
    ranked_wms = _rank_wm_towers(mm)
    if any(i >= len(ranked_wms) for i in cfg.wm_indices):
        return None, {"variant": cfg.name, "error": "wm_idx_oob"}
    chosen_wms = [ranked_wms[i][0] for i in cfg.wm_indices]
    held_bosses = _select_econ_held_bosses(mm, chosen_wms, cfg.held_mode)
    if chosen_wms and not held_bosses:
        return None, {"variant": cfg.name, "error": "no_held_bosses"}

    reg_terms = sorted(set(mm.badges) - held_bosses)
    leaf_terms = sorted(held_bosses | set(chosen_wms))
    avoid_base = (
        (set(mm.bosses) - set(mm.badge_bosses))
        | set(mm.trainings)
        | ({w for w, _ in mm.wm_towers} - set(chosen_wms))
        | {w for w, _ in mm.supply_towers}
    )

    ckey = (tuple(reg_terms), tuple(leaf_terms), tuple(sorted(avoid_base)))
    if steiner_cache is not None and ckey in steiner_cache:
        st = steiner_cache[ckey]
    else:
        st = solve_exact_steiner_tree(mm, reg_terms, leaf_terms, avoid=avoid_base, allow_portals=True)
        if steiner_cache is not None:
            steiner_cache[ckey] = st
    if st is None:
        return None, {"variant": cfg.name, "error": "steiner_infeasible"}

    tree_nodes: set[int] = st["tree_nodes"]
    parent: dict[int, int | None] = st["parent"]
    children: dict[int, list[int]] = st["children"]
    portal_edges: set[tuple[int, int]] = st["portal_edges"]
    leaf_anchors: dict[int, int] = st["leaf_anchors"]

    _, sub_steps, _ = _compute_tree_metrics(mm.start_tile, children, portal_edges)
    trunk = _extract_heavy_trunk(mm, mm.start_tile, children, portal_edges, sub_steps)

    # DAY 1: Exact Lv191 frontier relay (rounded to whole 100s for exact adapter legality!)
    sim = SimSession(mm)
    t1_exp_req, _ = _day1_unlock_amounts(mm)
    camp_set = set(mm.camps)

    def walk_trunk_day1(tid: int, idx: int) -> int:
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
            if mm.d.tiles[u].type == 302 and sim.s.conquest_points < mm.merchant_price:
                if not sim.patrolled_today and len(sim.s.occupied_tiles) >= 5:
                    sim.patrol_if_needed()
                if sim.s.conquest_points < mm.merchant_price:
                    break
            if not sim.move_and_resolve(tid, u, wait_days_if_needed=False):
                break
            idx += 1
            if idx < len(trunk) and (u, trunk[idx]) in portal_edges:
                if sim.fixed_teleport(tid, u, wait_days_if_needed=False):
                    idx += 1
        return idx

    idx = 1
    idx = walk_trunk_day1(0, idx)
    # Whole-level (multiple of 100) BUY_LEVEL
    need_t1 = min(mm.purchase_exp, ((max(0, t1_exp_req - sim.s.exp) + 99) // 100) * 100)
    if need_t1 > 0:
        sim.buy_level(0, need_t1)
    if sim.s.exp + mm.purchase_exp - sim.purchased < _day1_unlock_amounts(mm)[1]:
        return None, {"variant": cfg.name, "error": "teams_locked"}
    idx = walk_trunk_day1(1, idx)
    rem_buy = mm.purchase_exp - sim.purchased
    if rem_buy > 0:
        sim.buy_level(1, rem_buy)
    idx = walk_trunk_day1(2, idx)
    sim.end_day()

    # PHASE A: Zero-leapfrog 3-team execution + optional 0-OTM fresh cycle shortcuts!
    wm_anchors = {wt: leaf_anchors[wt] for wt in chosen_wms}
    team_order, team_wm_end = _decompose_subtrees_after_day1(
        mm, sim, tree_nodes, parent, children, portal_edges,
        cfg.active_teams, wm_anchors, cfg.day_weight, cfg.anti_leapfrog,
    )
    q_pos = {tid: 0 for tid in cfg.active_teams}
    # Priority order: team with deepest / furthest position pioneers shared trunk FIRST
    exec_order = tuple(sorted(cfg.active_teams, reverse=True))
    chord_avoid = avoid_base | held_bosses | set(chosen_wms) | set(mm.bosses) | set(mm.trainings)

    def phase_a_done() -> bool:
        occ = sim.s.occupied_tiles
        for r in reg_terms:
            if r not in occ:
                return False
        for lt in leaf_terms:
            if lt not in occ and not any(nb in occ for nb in mm.G.neighbors(lt)):
                return False
        return True

    pending_chord: dict[int, list[int]] = {tid: [] for tid in cfg.active_teams}
    max_days = 16
    while not sim.eng.has_bagua(sim.s) and not phase_a_done() and sim.s.day <= max_days:
        for _ in range(90):
            prog = False
            for tid in exec_order:
                if sim.eng.has_bagua(sim.s) or phase_a_done():
                    break
                occ = sim.s.occupied_tiles
                # Advance pending 0-OTM cycle shortcut if active
                if pending_chord[tid]:
                    while pending_chord[tid] and pending_chord[tid][0] in occ:
                        pending_chord[tid].pop(0)
                    if pending_chord[tid]:
                        cnxt = pending_chord[tid][0]
                        if sim.can_afford_now(tid, cnxt):
                            if sim.move_and_resolve(tid, cnxt, wait_days_if_needed=False):
                                pending_chord[tid].pop(0)
                                prog = True
                                continue
                        continue

                seq = team_order[tid]
                while q_pos[tid] < len(seq) and seq[q_pos[tid]] in occ:
                    q_pos[tid] += 1
                if q_pos[tid] >= len(seq):
                    continue
                nxt = seq[q_pos[tid]]
                par_n = parent.get(nxt)
                if par_n is not None and (par_n, nxt) in portal_edges:
                    if par_n in occ:
                        if sim.fixed_teleport(tid, par_n, wait_days_if_needed=False):
                            q_pos[tid] += 1
                            prog = True
                            continue
                    continue

                if cfg.grab_adj_camps:
                    cur_p = sim.s.team(tid).tile_id
                    adj_c = [v for v in mm.G.neighbors(cur_p) if v in camp_set and v not in occ and v != nxt and v not in tree_nodes]
                    if adj_c and sim.can_afford_now(tid, adj_c[0]):
                        if sim.move_and_resolve(tid, adj_c[0], wait_days_if_needed=False):
                            prog = True
                            continue

                if par_n is not None and par_n not in occ:
                    continue

                # Check if reaching `nxt` requires large OTM backtracking -> try a 0-OTM fresh cycle shortcut!
                if cfg.use_chords:
                    cur_p = sim.s.team(tid).tile_id
                    if nxt not in mm.G.neighbors(cur_p):
                        sc_res = _fresh_shortcut_path(mm, sim, cur_p, nxt, avoid=chord_avoid, max_fresh_steps=5)
                        if sc_res is not None:
                            _, chord_nodes = sc_res
                            # Queue chord nodes (last one is `nxt`!)
                            pending_chord[tid] = list(chord_nodes[:-1])
                            if pending_chord[tid]:
                                cnxt = pending_chord[tid][0]
                                if sim.can_afford_now(tid, cnxt) and sim.move_and_resolve(tid, cnxt, wait_days_if_needed=False):
                                    pending_chord[tid].pop(0)
                                    prog = True
                                    continue

                ok_now, _, _ = sim.can_afford_occ_portal_now(tid, nxt)
                if ok_now and sim.execute_occ_portal_capture(tid, nxt, wait_days_if_needed=False):
                    q_pos[tid] += 1
                    prog = True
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
        if not _execute_phase_b_v10(mm, sim, wm_owners, held_bosses, allow_scroll=cfg.use_scroll):
            return None, {"variant": cfg.name, "error": f"phase_b_failed_D{sim.s.day}"}

    if not sim.eng.has_bagua(sim.s):
        return None, {"variant": cfg.name, "error": f"no_bagua_D{sim.s.day}"}

    exact_pre_tax = _compute_exact_prebagua_tax(mm, sim.lines)
    lam = mm.marginal_ev_cutoff
    ev_loss_occ = 0.0
    for u in sim.s.occupied_tiles:
        if u == mm.start_tile:
            continue
        t = mm.d.tiles[u]
        if t.type == 305:
            ev_loss_occ += mm.post_cost[u] * 0.5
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


def default_v10_configs() -> list[V10OpeningConfig]:
    """Map-agnostic v10 opening suite covering 0-WM, 1-WM (econ/all/c2/c1), and true 2-WM split with cycle chords."""
    cfgs: list[V10OpeningConfig] = []
    # 2-WM Split (slash 600f single-carrier walk down to ~180-360f!)
    for sc in (True, False):
        for dw in (40.0, 140.0, 260.0):
            for ch in (True, False):
                tag = f"v10_wm2_{'sc' if sc else 'nosc'}_dw{int(dw)}{'_ch' if ch else ''}"
                cfgs.append(V10OpeningConfig(tag, (0, 1), "all", sc, dw, use_chords=ch))
    # 1-WM (tower 0 and tower 1) with econ / all / close2 / close1 + cycle chords + low-OTM 2t wake-up
    for ti in (0, 1):
        for hm in ("all", "econ", "close2", "close1"):
            for sc in (True, False):
                if hm == "close1" and sc:
                    continue
                for dw in (40.0, 160.0):
                    tag = f"v10_wm1{('a' if ti == 0 else 'b')}_{hm}_{'sc' if sc else 'nosc'}_dw{int(dw)}_ch"
                    cfgs.append(V10OpeningConfig(tag, (ti,), hm, sc, dw, use_chords=True))
        for sc in (True, False):
            tag2 = f"v10_wm1{('a' if ti == 0 else 'b')}_all_{'sc' if sc else 'nosc'}_2t_ch"
            cfgs.append(V10OpeningConfig(tag2, (ti,), "all", sc, 60.0, use_chords=True, active_teams=(1, 2)))
    # Ultra-fast 0-WM (minimal pre-Bagua OTM + earliest Bagua + scroll kept)
    for dw in (30.0, 180.0, 320.0):
        cfgs.append(V10OpeningConfig(f"v10_wm0_dw{int(dw)}_ch", (), "none", False, dw, use_chords=True))
    return cfgs


def generate_prebagua_v10_portfolio(
    mm: MapModel,
    *,
    configs: list[V10OpeningConfig] | None = None,
    max_return: int = 24,
) -> list[tuple[SimSession, dict[str, Any]]]:
    cfgs = configs if configs is not None else default_v10_configs()
    cache: dict[tuple, dict[str, Any] | None] = {}
    out: list[tuple[SimSession, dict[str, Any]]] = []
    seen: set[tuple] = set()
    for cfg in cfgs:
        sim, meta = build_v10_opening(mm, cfg, steiner_cache=cache)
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
        if sig in seen:
            continue
        seen.add(sig)
        out.append((sim, meta))
    out.sort(key=lambda x: (x[1]["net_pre_score"], -x[1]["bagua_day"], -x[1]["otm_at_bagua"]), reverse=True)
    return out[:max_return]


# =====================================================================================
# TRUE NON-TREE PARADIGM: HUB-FORK 3-ARM TRIDENT OPENING GENERATOR (0-BACKTRACK ARMS!)
# =====================================================================================
def _dijkstra_drag_path(
    mm: MapModel,
    src: int,
    blocked: set[int],
    *,
    occ_free: set[int] | None = None,
) -> tuple[dict[int, float], dict[int, int], dict[int, tuple[int, bool] | None]]:
    """Shortest low-drag path on mm.G U portals (with already-occupied tiles priced at 10f OTM)."""
    lam = mm.marginal_ev_cutoff
    camp_set = set(mm.camps)
    occ = occ_free or set()
    step_occ = mm.eng._move_occupied

    def w_node(v: int) -> float:
        if v in occ:
            return float(step_occ)
        if v in camp_set:
            return max(0.0, mm.pre_tax[v] - 240.0)
        t = mm.d.tiles[v]
        if t.type == 305:
            ev_loss = mm.post_cost[v] * 0.5
        elif t.type in (302, 202, 901):
            ev_loss = 0.0
        else:
            ev_loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / lam)
        return mm.pre_tax[v] + ev_loss

    dist: dict[int, float] = {src: 0.0}
    steps: dict[int, int] = {src: 0}
    prev: dict[int, tuple[int, bool] | None] = {src: None}
    pq: list[tuple[float, int, int]] = [(0.0, 0, src)]
    while pq:
        d, st, u = heapq.heappop(pq)
        if d > dist[u] + 1e-9:
            continue
        for v in mm.G.neighbors(u):
            if v in blocked:
                continue
            nd = d + w_node(v)
            ns = st + 1
            if nd < dist.get(v, inf) - 1e-9:
                dist[v] = nd
                steps[v] = ns
                prev[v] = (u, False)
                heapq.heappush(pq, (nd, ns, v))
        if u in mm.portals:
            v = mm.portals[u]
            if v not in blocked:
                nd = d + (0.0 if v in occ else w_node(v))
                if nd < dist.get(v, inf) - 1e-9:
                    dist[v] = nd
                    steps[v] = st
                    prev[v] = (u, True)
                    heapq.heappush(pq, (nd, st, v))
    return dist, steps, prev


def _trace_drag_path(prev: dict[int, tuple[int, bool] | None], dst: int) -> list[tuple[int, int, bool]]:
    out = []
    cur = dst
    while prev.get(cur) is not None:
        p, tele = prev[cur]
        out.append((p, cur, tele))
        cur = p
    out.reverse()
    return out


def _candidate_hubs(mm: MapModel, avoid: set[int]) -> list[int]:
    """Select top map-agnostic fork hubs: portal exits from start_comp + geometric central hubs."""
    d_start = mm.bfs_dist(mm.start_tile, use_tp=True)
    badge_dists = [mm.bfs_dist(b, use_tp=True) for b in mm.badges]
    hubs: list[int] = []
    # 1. Portal exits reachable within 35 steps (e.g. Comp 2 -> Comp 0 bridge on multi-comp maps!)
    for u, v in mm.portal_pairs:
        for src, dst in ((u, v), (v, u)):
            if mm.mg.component_of[src] == mm.start_comp and mm.mg.component_of[dst] != mm.start_comp:
                if d_start.get(src, 999) <= 35 and dst not in avoid:
                    hubs.append(dst)
    # 2. Top geometric median vertices between start_tile and the 8 badges
    scored = []
    for u in mm.G:
        if u in avoid or u in mm.badges:
            continue
        ds = d_start.get(u, 999)
        if ds > 42 or ds < 6:
            continue
        sb = sum(db.get(u, 999) for db in badge_dists)
        scored.append((ds * 1.15 + sb * 0.28, ds, u))
    scored.sort()
    for _, _, u in scored:
        if all(mm.bfs_dist(u, use_tp=False).get(h, 999) >= 5 for h in hubs):
            hubs.append(u)
            if len(hubs) >= 6:
                break
    return hubs


def _solve_trident_arms(
    mm: MapModel,
    hub: int,
    reg_terms: list[int],
    leaf_terms: list[int],
    wm_set: set[int],
    avoid: set[int],
    day_weight: float,
    num_arms: int = 3,
) -> list[list[int]] | None:
    """Exact Held-Karp partition of remaining terminals into `num_arms` non-backtracking paths from `hub`."""
    # For each leaf_term (held boss or WM tower), pick its best non-avoid neighbor toward hub as gate!
    d_hub, _, _ = _dijkstra_drag_path(mm, hub, avoid | set(leaf_terms))
    term_target: dict[int, int] = {}
    for r in reg_terms:
        term_target[r] = r
    for lt in leaf_terms:
        g_cands = [nb for nb in mm.G.neighbors(lt) if nb not in avoid and nb not in leaf_terms and nb in d_hub]
        if not g_cands:
            return None
        term_target[lt] = min(g_cands, key=lambda x: (d_hub[x], mm.pre_tax[x], x))

    # Deduplicate target gates while preserving which gates belong to WM towers
    gate_is_wm: dict[int, bool] = {}
    for t_id, gate in term_target.items():
        gate_is_wm[gate] = gate_is_wm.get(gate, False) or (t_id in wm_set)
    gates = sorted(gate_is_wm.keys())
    n = len(gates)
    if n == 0 or n > 12:
        return None

    blk = avoid | set(leaf_terms)
    D: dict[int, dict[int, float]] = {}
    S: dict[int, dict[int, int]] = {}
    for p in [hub] + gates:
        D[p], S[p], _ = _dijkstra_drag_path(mm, p, blk - {p})

    # Exact Held-Karp DP: dp[mask][i] = min drag path from hub visiting `mask` ending at gates[i]
    full = (1 << n) - 1
    dp = [[inf] * n for _ in range(1 << n)]
    dp_st = [[999] * n for _ in range(1 << n)]
    dp_par = [[-1] * n for _ in range(1 << n)]
    for i, g in enumerate(gates):
        dp[1 << i][i] = D[hub].get(g, inf)
        dp_st[1 << i][i] = S[hub].get(g, 999)

    for mask in range(1, 1 << n):
        for i in range(n):
            ci = dp[mask][i]
            if ci >= inf:
                continue
            gi = gates[i]
            rem = full ^ mask
            m = rem
            while m:
                lb = m & -m
                j = lb.bit_length() - 1
                gj = gates[j]
                nc = ci + D[gi].get(gj, inf)
                ns = dp_st[mask][i] + S[gi].get(gj, 999)
                nm = mask | lb
                if nc < dp[nm][j]:
                    dp[nm][j] = nc
                    dp_st[nm][j] = ns
                    dp_par[nm][j] = i
                m ^= lb

    wm_bits = [i for i, g in enumerate(gates) if gate_is_wm[g]]
    wm_mask_all = sum(1 << i for i in wm_bits)

    # Best path cost & endpoint for each mask (if mask contains a WM gate, force it to end at that WM gate!)
    sub_best: list[tuple[float, int, int]] = [(0.0, 0, -1)] * (1 << n)
    for mask in range(1, 1 << n):
        wm_in = mask & wm_mask_all
        if wm_in.bit_count() > 1:
            # Never assign 2 WM towers to the SAME team arm!
            sub_best[mask] = (inf, 999, -1)
            continue
        if wm_in:
            end_i = wm_in.bit_length() - 1
            sub_best[mask] = (dp[mask][end_i], dp_st[mask][end_i], end_i)
        else:
            bi = min(range(n), key=lambda i: dp[mask][i])
            sub_best[mask] = (dp[mask][bi], dp_st[mask][bi], bi)

    def reconstruct(mask: int, end_i: int) -> list[int]:
        seq = []
        cur_m, cur_i = mask, end_i
        while cur_i != -1:
            seq.append(gates[cur_i])
            pi = dp_par[cur_m][cur_i]
            cur_m ^= (1 << cur_i)
            cur_i = pi
        seq.reverse()
        return seq

    # Find best 2-arm or 3-arm partition!
    best_obj = inf
    best_masks: tuple[int, ...] = ()
    if num_arms == 2:
        for m1 in range(1, full):
            m2 = full ^ m1
            if m1 > m2:
                continue
            c1, s1, _ = sub_best[m1]
            c2, s2, _ = sub_best[m2]
            if c1 >= inf or c2 >= inf:
                continue
            obj = c1 + c2 + day_weight * ((max(s1, s2) + 5) // 6)
            if obj < best_obj:
                best_obj = obj
                best_masks = (m1, m2)
    else:
        for m1 in range(1, full):
            c1, s1, _ = sub_best[m1]
            if c1 >= best_obj:
                continue
            rem1 = full ^ m1
            m2 = rem1
            while m2:
                m3 = rem1 ^ m2
                if m1 <= m2 <= m3 and m3 > 0:
                    c2, s2, _ = sub_best[m2]
                    c3, s3, _ = sub_best[m3]
                    if c2 < inf and c3 < inf:
                        obj = c1 + c2 + c3 + day_weight * ((max(s1, s2, s3) + 5) // 6)
                        if obj < best_obj:
                            best_obj = obj
                            best_masks = (m1, m2, m3)
                m2 = (m2 - 1) & rem1

    if not best_masks:
        return None
    arms = [reconstruct(m, sub_best[m][2]) for m in best_masks]
    return arms


def build_trident_openings(mm: MapModel, *, max_return: int = 16) -> list[tuple[SimSession, dict[str, Any]]]:
    """Generate true non-tree Hub-Fork 2/3-Arm Trident openings (0-backtrack arms + zero Day-2/3 leapfrogging)."""
    ranked_wms = _rank_wm_towers(mm)
    base_avoid = (set(mm.bosses) - set(mm.badge_bosses)) | set(mm.trainings) | {w for w, _ in mm.supply_towers}
    hubs = _candidate_hubs(mm, base_avoid | {w for w, _ in mm.wm_towers})
    camp_set = set(mm.camps)
    t1_exp_req, _ = _day1_unlock_amounts(mm)

    results: list[tuple[SimSession, dict[str, Any]]] = []
    seen_sig: set[tuple] = set()

    # Test regimes: 2-WM (sc/nosc), 1-WM0 (all/econ, sc/nosc), 1-WM1 (all/econ, sc/nosc), 0-WM
    regimes = [
        ("wm2_sc", (0, 1), "all", True),
        ("wm2_nosc", (0, 1), "all", False),
        ("wm1a_all_sc", (0,), "all", True),
        ("wm1a_econ_nosc", (0,), "econ", False),
        ("wm1b_all_sc", (1,), "all", True),
        ("wm1b_all_nosc", (1,), "all", False),
        ("wm1b_econ_nosc", (1,), "econ", False),
        ("wm0", (), "none", False),
    ]

    for hub_idx, hub in enumerate(hubs[:4]):
        for rname, wm_idxs, hmode, use_sc in regimes:
            if any(i >= len(ranked_wms) for i in wm_idxs):
                continue
            chosen_wms = [ranked_wms[i][0] for i in wm_idxs]
            held = _select_econ_held_bosses(mm, chosen_wms, hmode)
            if chosen_wms and not held:
                continue
            reg_terms = sorted(set(mm.badges) - held)
            leaf_terms = sorted(held | set(chosen_wms))
            avoid = base_avoid | ({w for w, _ in mm.wm_towers} - set(chosen_wms))

            # Build trunk from start_tile -> hub
            dist_tr, _, prev_tr = _dijkstra_drag_path(mm, mm.start_tile, avoid | set(leaf_terms))
            if hub not in dist_tr:
                continue
            trunk_edges = _trace_drag_path(prev_tr, hub)
            trunk_nodes = [mm.start_tile] + [v for _, v, _ in trunk_edges]
            trunk_portals = {(u, v) for u, v, tele in trunk_edges if tele}

            # Remaining terminals not yet satisfied along trunk
            trunk_set = set(trunk_nodes)
            rem_reg = [r for r in reg_terms if r not in trunk_set]
            rem_leaf = [lt for lt in leaf_terms if not any(nb in trunk_set for nb in mm.G.neighbors(lt))]
            arms = _solve_trident_arms(mm, hub, rem_reg, rem_leaf, set(chosen_wms), avoid, day_weight=140.0, num_arms=3)
            if not arms:
                arms = _solve_trident_arms(mm, hub, rem_reg, rem_leaf, set(chosen_wms), avoid, day_weight=140.0, num_arms=2)
            if not arms:
                continue

            # Expand each arm from hub through its ordered gates into an explicit edge list
            blk_arm = avoid | set(leaf_terms)
            arm_steps: list[list[tuple[int, int, bool]]] = []
            for arm in arms:
                seq: list[tuple[int, int, bool]] = []
                cur = hub
                for g in arm:
                    _, _, p_arm = _dijkstra_drag_path(mm, cur, blk_arm - {cur, g})
                    if g not in p_arm:
                        seq = []
                        break
                    seq.extend(_trace_drag_path(p_arm, g))
                    cur = g
                if not seq:
                    arm_steps = []
                    break
                arm_steps.append(seq)
            if not arm_steps:
                continue

            # Sort arms longest first -> T2 (closest to hub!) takes longest arm, T1 next, T0 shortest
            arm_steps.sort(key=len, reverse=True)

            # Simulate Day 1 frontier relay along trunk (+ first arm if trunk < 18 steps!)
            lead_seq = list(trunk_edges) + list(arm_steps[0])
            sim = SimSession(mm)

            def walk_day1(tid: int, pos_i: int) -> int:
                while pos_i < len(lead_seq):
                    u, v, tele = lead_seq[pos_i]
                    if tele:
                        if not sim.fixed_teleport(tid, u, wait_days_if_needed=False):
                            break
                        pos_i += 1
                        continue
                    if v in sim.s.occupied_tiles:
                        if not sim.move_to_occupied(tid, v, wait_days_if_needed=False):
                            break
                        pos_i += 1
                        continue
                    ap_need = int(mm.d.occupy_action_cost(mm.d.tiles[v]).get("value") or 0)
                    if ap_need > 0 and sim.team_ap_avail(tid) < ap_need:
                        break
                    if mm.d.tiles[v].type == 302 and sim.s.conquest_points < mm.merchant_price:
                        if not sim.patrolled_today and len(sim.s.occupied_tiles) >= 5:
                            sim.patrol_if_needed()
                        if sim.s.conquest_points < mm.merchant_price:
                            break
                    if not sim.move_and_resolve(tid, v, wait_days_if_needed=False):
                        break
                    pos_i += 1
                    if pos_i < len(lead_seq) and lead_seq[pos_i][2] and lead_seq[pos_i][0] == v:
                        if sim.fixed_teleport(tid, v, wait_days_if_needed=False):
                            pos_i += 1
                return pos_i

            pi = 0
            pi = walk_day1(0, pi)
            need_t1 = min(mm.purchase_exp, ((max(0, t1_exp_req - sim.s.exp) + 99) // 100) * 100)
            if need_t1 > 0:
                sim.buy_level(0, need_t1)
            if sim.s.exp + mm.purchase_exp - sim.purchased < _day1_unlock_amounts(mm)[1]:
                continue
            pi = walk_day1(1, pi)
            rem_buy = mm.purchase_exp - sim.purchased
            if rem_buy > 0:
                sim.buy_level(1, rem_buy)
            pi = walk_day1(2, pi)
            sim.end_day()

            # Build per-team queues: T2 finishes trunk (if not yet at hub!) + arm 0; T1 does arm 1; T0 does arm 2!
            # ZERO LEAPFROGGING: T1 & T0 wait until `hub` is occupied, then walk ONCE to `hub` and fan out on their own arm!
            queues: dict[int, list[tuple[int, int, bool]]] = {0: [], 1: [], 2: []}
            queues[2] = lead_seq[pi:]
            if len(arm_steps) >= 2:
                queues[1] = list(arm_steps[1])
            if len(arm_steps) >= 3:
                queues[0] = list(arm_steps[2])
            qidx = {0: 0, 1: 0, 2: 0}

            def phase_a_ok() -> bool:
                occ = sim.s.occupied_tiles
                for r in reg_terms:
                    if r not in occ:
                        return False
                for lt in leaf_terms:
                    if lt not in occ and not any(nb in occ for nb in mm.G.neighbors(lt)):
                        return False
                return True

            max_days = 15
            while not sim.eng.has_bagua(sim.s) and not phase_a_ok() and sim.s.day <= max_days:
                for _ in range(90):
                    prog = False
                    for tid in (2, 1, 0):
                        if sim.eng.has_bagua(sim.s) or phase_a_ok():
                            break
                        occ = sim.s.occupied_tiles
                        # Wait until hub is opened before trailing teams start their arms -> ZERO leapfrogging!
                        if tid != 2 and hub not in occ:
                            continue
                        seq = queues[tid]
                        while qidx[tid] < len(seq):
                            u, v, tele = seq[qidx[tid]]
                            if v in occ and not tele:
                                qidx[tid] += 1
                                continue
                            break
                        if qidx[tid] >= len(seq):
                            continue
                        u, v, tele = seq[qidx[tid]]
                        # Grab directly adjacent Stage-1 camp en route at 0f OTM!
                        cur_p = sim.s.team(tid).tile_id
                        adj_c = [c for c in mm.G.neighbors(cur_p) if c in camp_set and c not in occ and c != v]
                        if adj_c and sim.can_afford_now(tid, adj_c[0]):
                            if sim.move_and_resolve(tid, adj_c[0], wait_days_if_needed=False):
                                prog = True
                                continue
                        if tele:
                            if u in occ and sim.fixed_teleport(tid, u, wait_days_if_needed=False):
                                qidx[tid] += 1
                                prog = True
                            continue
                        if u not in occ:
                            continue
                        ok_now, _, _ = sim.can_afford_occ_portal_now(tid, v)
                        if ok_now and sim.execute_occ_portal_capture(tid, v, wait_days_if_needed=False):
                            qidx[tid] += 1
                            prog = True
                            if qidx[tid] < len(seq) and seq[qidx[tid]][2] and seq[qidx[tid]][0] == v:
                                if sim.fixed_teleport(tid, v, wait_days_if_needed=False):
                                    qidx[tid] += 1
                    if not prog or sim.eng.has_bagua(sim.s) or phase_a_ok():
                        break
                if not sim.eng.has_bagua(sim.s) and not phase_a_ok():
                    if sim.s.day >= max_days:
                        break
                    sim.end_day()

            if not phase_a_ok():
                continue

            # Phase B exact multi-carrier WM harvest
            if chosen_wms and not sim.eng.has_bagua(sim.s):
                wm_owners: list[tuple[int, int]] = []
                used_t: set[int] = set()
                for wt in chosen_wms:
                    cands = [t for t in (0, 1, 2) if t not in used_t]
                    bt = min(cands, key=lambda t: sim.occ_portal_plan(sim.s.team(t).tile_id, wt)[0])
                    wm_owners.append((bt, wt))
                    used_t.add(bt)
                if not _execute_phase_b_v10(mm, sim, wm_owners, held, allow_scroll=use_sc):
                    continue

            if not sim.eng.has_bagua(sim.s):
                continue

            exact_pre_tax = _compute_exact_prebagua_tax(mm, sim.lines)
            lam = mm.marginal_ev_cutoff
            ev_loss_occ = 0.0
            for u in sim.s.occupied_tiles:
                if u == mm.start_tile:
                    continue
                t = mm.d.tiles[u]
                if t.type == 305:
                    ev_loss_occ += mm.post_cost[u] * 0.5
                elif t.type not in (306, 302, 202, 901):
                    ev_loss_occ += max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
            free_teams = [t.team_id for t in sim.s.teams if not sim.team_has_wm(t.team_id)]
            net_score = sim.wm_gained + lam * (sim.camp_food_gained - exact_pre_tax - sim.total_otm - ev_loss_occ)
            sig = (sim.s.day, len(sim.s.occupied_tiles), exact_pre_tax, sim.total_otm, sim.wm_gained, sim.camp_food_gained, sim.s.teleport_scrolls, tuple(free_teams))
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            meta = {
                "variant": f"trident_h{hub_idx}_{rname}",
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
            results.append((sim, meta))

    results.sort(key=lambda x: (x[1]["net_pre_score"], -x[1]["bagua_day"], -x[1]["otm_at_bagua"]), reverse=True)
    return results[:max_return]


def build_fork_split_openings(mm: MapModel, *, max_return: int = 16) -> list[tuple[SimSession, dict[str, Any]]]:
    """Enumerate Day-1 BUY_LEVEL fork-split relay points on exact min-tax Steiner trees.

    Instead of blindly running T0->6, T1->12, T2->18 along a single straight line (which
    leaves T0 idle for 8 days or causes T1/T2 leapfrogging), allow T0/T1 to trigger BUY_LEVEL
    early along the Day-1 trunk and immediately spend remaining Day-1 AP branching onto
    disjoint tree subtrees at 0f OTM!
    """
    ranked_wms = _rank_wm_towers(mm)
    t1_exp_req, _ = _day1_unlock_amounts(mm)
    camp_set = set(mm.camps)
    steiner_cache: dict[tuple, dict[str, Any] | None] = {}
    results: list[tuple[SimSession, dict[str, Any]]] = []
    seen_sig: set[tuple] = set()

    # Core Steiner templates: 1-WM(0), 1-WM(1), 2-WM(0,1), 0-WM across scroll/noscroll & day_weights
    templates = [
        ("fs_wm1b_sc", (1,), "all", True, 40.0),
        ("fs_wm1b_nosc", (1,), "all", False, 40.0),
        ("fs_wm1b_fast_sc", (1,), "all", True, 240.0),
        ("fs_wm1a_lo_sc", (0,), "all", True, 40.0),
        ("fs_wm1a_lo_nosc", (0,), "all", False, 40.0),
        ("fs_wm1a_sc", (0,), "all", True, 160.0),
        ("fs_wm1a_fast_sc", (0,), "all", True, 320.0),
        ("fs_wm1a_fast_nosc", (0,), "all", False, 320.0),
        ("fs_wm2_sc", (0, 1), "all", True, 60.0),
        ("fs_wm2_nosc", (0, 1), "all", False, 60.0),
        ("fs_wm0", (), "none", False, 180.0),
    ]

    for tname, wm_idxs, hmode, use_sc, dw in templates:
        if any(i >= len(ranked_wms) for i in wm_idxs):
            continue
        chosen_wms = [ranked_wms[i][0] for i in wm_idxs]
        held = _select_econ_held_bosses(mm, chosen_wms, hmode)
        if chosen_wms and not held:
            continue
        reg_terms = sorted(set(mm.badges) - held)
        leaf_terms = sorted(held | set(chosen_wms))
        avoid_base = (
            (set(mm.bosses) - set(mm.badge_bosses))
            | set(mm.trainings)
            | ({w for w, _ in mm.wm_towers} - set(chosen_wms))
            | {w for w, _ in mm.supply_towers}
        )
        ckey = (tuple(reg_terms), tuple(leaf_terms), tuple(sorted(avoid_base)))
        if ckey not in steiner_cache:
            steiner_cache[ckey] = solve_exact_steiner_tree(mm, reg_terms, leaf_terms, avoid=avoid_base, allow_portals=True)
        st = steiner_cache[ckey]
        if st is None:
            continue

        tree_nodes = st["tree_nodes"]
        parent = st["parent"]
        children = st["children"]
        portal_edges = st["portal_edges"]
        leaf_anchors = st["leaf_anchors"]
        _, sub_steps, _ = _compute_tree_metrics(mm.start_tile, children, portal_edges)
        trunk = _extract_heavy_trunk(mm, mm.start_tile, children, portal_edges, sub_steps)
        wm_anchors = {wt: leaf_anchors[wt] for wt in chosen_wms}

        # Try Day-1 relay step budgets (k0, k1) where T0 unlocks T1 after k0 steps, T1 unlocks T2 after k1 steps!
        # When k0 < 6 or k1 < 6, T0/T1 keep leftover Day-1 AP to immediately start branching on Day 1!
        for k0, k1 in ((6, 6), (4, 6), (2, 6), (6, 3), (3, 3)):
            sim = SimSession(mm)

            def walk_k(tid: int, idx: int, max_steps: int) -> int:
                taken = 0
                while idx < len(trunk) and taken < max_steps:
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
                    if mm.d.tiles[u].type == 302 and sim.s.conquest_points < mm.merchant_price:
                        if not sim.patrolled_today and len(sim.s.occupied_tiles) >= 5:
                            sim.patrol_if_needed()
                        if sim.s.conquest_points < mm.merchant_price:
                            break
                    if not sim.move_and_resolve(tid, u, wait_days_if_needed=False):
                        break
                    idx += 1
                    taken += 1
                    if idx < len(trunk) and (u, trunk[idx]) in portal_edges:
                        if sim.fixed_teleport(tid, u, wait_days_if_needed=False):
                            idx += 1
                return idx

            idx = 1
            idx = walk_k(0, idx, k0)
            need_t1 = min(mm.purchase_exp, ((max(0, t1_exp_req - sim.s.exp) + 99) // 100) * 100)
            if need_t1 > 0:
                sim.buy_level(0, need_t1)
            if sim.s.exp + mm.purchase_exp - sim.purchased < _day1_unlock_amounts(mm)[1]:
                continue
            idx = walk_k(1, idx, k1)
            rem_buy = mm.purchase_exp - sim.purchased
            if rem_buy > 0:
                sim.buy_level(1, rem_buy)
            idx = walk_k(2, idx, 6)

            # Decompose remaining tree BEFORE ending Day 1 so T0/T1 can spend leftover Day-1 AP on side branches!
            team_order, team_wm_end = _decompose_subtrees_after_day1(
                mm, sim, tree_nodes, parent, children, portal_edges,
                (0, 1, 2), wm_anchors, dw, anti_leapfrog=True,
            )
            q_pos = {0: 0, 1: 0, 2: 0}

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
                for _ in range(90):
                    prog = False
                    for tid in (2, 1, 0):
                        if sim.eng.has_bagua(sim.s) or phase_a_done():
                            break
                        occ = sim.s.occupied_tiles
                        seq = team_order[tid]
                        while q_pos[tid] < len(seq) and seq[q_pos[tid]] in occ:
                            q_pos[tid] += 1
                        if q_pos[tid] >= len(seq):
                            continue
                        nxt = seq[q_pos[tid]]
                        par_n = parent.get(nxt)
                        if par_n is not None and (par_n, nxt) in portal_edges:
                            if par_n in occ and sim.fixed_teleport(tid, par_n, wait_days_if_needed=False):
                                q_pos[tid] += 1
                                prog = True
                            continue
                        cur_p = sim.s.team(tid).tile_id
                        adj_c = [v for v in mm.G.neighbors(cur_p) if v in camp_set and v not in occ and v != nxt and v not in tree_nodes]
                        if adj_c and sim.can_afford_now(tid, adj_c[0]):
                            if sim.move_and_resolve(tid, adj_c[0], wait_days_if_needed=False):
                                prog = True
                                continue
                        if par_n is not None and par_n not in occ:
                            continue
                        ok_now, _, _ = sim.can_afford_occ_portal_now(tid, nxt)
                        if ok_now and sim.execute_occ_portal_capture(tid, nxt, wait_days_if_needed=False):
                            q_pos[tid] += 1
                            prog = True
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
                continue

            if chosen_wms and not sim.eng.has_bagua(sim.s):
                wm_owners: list[tuple[int, int]] = []
                used_t: set[int] = set()
                for wt in chosen_wms:
                    pref = next((t for t, w_e in team_wm_end.items() if w_e == wt and t not in used_t), None)
                    bt = pref if pref is not None else min([t for t in (0, 1, 2) if t not in used_t], key=lambda t: sim.occ_portal_plan(sim.s.team(t).tile_id, wt)[0])
                    wm_owners.append((bt, wt))
                    used_t.add(bt)
                if not _execute_phase_b_v10(mm, sim, wm_owners, held, allow_scroll=use_sc):
                    continue

            if not sim.eng.has_bagua(sim.s):
                continue

            exact_pre_tax = _compute_exact_prebagua_tax(mm, sim.lines)
            lam = mm.marginal_ev_cutoff
            ev_loss_occ = 0.0
            for u in sim.s.occupied_tiles:
                if u == mm.start_tile:
                    continue
                t = mm.d.tiles[u]
                if t.type == 305:
                    ev_loss_occ += mm.post_cost[u] * 0.5
                elif t.type not in (306, 302, 202, 901):
                    ev_loss_occ += max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
            free_teams = [t.team_id for t in sim.s.teams if not sim.team_has_wm(t.team_id)]
            net_score = sim.wm_gained + lam * (sim.camp_food_gained - exact_pre_tax - sim.total_otm - ev_loss_occ)
            sig = (sim.s.day, len(sim.s.occupied_tiles), exact_pre_tax, sim.total_otm, sim.wm_gained, sim.camp_food_gained, sim.s.teleport_scrolls, tuple(t.tile_id for t in sim.s.teams))
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            meta = {
                "variant": f"{tname}_k{k0}_{k1}",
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
            results.append((sim, meta))

    results.sort(key=lambda x: (x[1]["net_pre_score"], -x[1]["bagua_day"], -x[1]["otm_at_bagua"]), reverse=True)
    return results[:max_return]


