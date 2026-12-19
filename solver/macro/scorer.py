"""True Stage-3 Parity + Bridge Macro Scorer & Topological Diversity Selector (P2).

Replaces `solver/continuous.py`'s static-singleton-polluted component penalty with a
fast (`<= 0.05s`/state), 100% map-agnostic physical estimator of Stage-3 residual cost:
  1. Unpolluted net-positive Stage-3 target set (L4/L5/L6, positive-EV 203, net-EV 302,
     excluding negative-EV 203_L1 and over-bridged starter-ring singletons).
  2. Sub-marginal L1/L2 + fresh-portal bridge drag connecting target clusters to `occupied`.
  3. Stage-3 handshaking parity & component-crossing OTM lower bound wrapping
     `solver.sweep.factor._component_bounds` (3 team endpoints, degree-1 leaves, articulations).
  4. Explicit S3-camp penalty and stratified diversity selection (`select_diverse_macros`).
"""
from __future__ import annotations

from collections import defaultdict, deque
import heapq
import math
from typing import Any, Iterable

import networkx as nx

from solver.sweep.factor import _component_bounds, _problem
from solver.sweep.global_milp import portfolio_estimate


def compute_net_positive_targets(
    mm,
    occupied: set[int] | frozenset[int],
) -> tuple[set[int], set[int], dict[str, int]]:
    """Return `(net_ev_targets, pure_hv_tiles, dropped_stats)` on fresh tiles.

    Excludes negative-EV `203_L1` and over-bridged starter-ring singletons/pockets
    whose minimum L1/L2 bridge + return-OTM cost exceeds their marginal food surplus.
    """
    lam = mm.marginal_ev_cutoff
    step = float(mm.eng._bagua_move_occ)
    d = mm.d
    occ = set(occupied)
    fresh = set(mm.G) - occ

    core = {
        u for u in fresh
        if (d.tiles[u].type == 201 and d.tiles[u].level >= 3)
        or (d.tiles[u].type in (203, 303) and mm.ev_ratio[u] >= lam - 1e-6)
        or d.tiles[u].type in (202, 901)
    }
    # Fast connected components on core using direct adjacency (avoid NetworkX subgraph overhead)
    nb_map = {u: mm.d.tiles[u].normal_neighbors_walkable for u in mm.G}
    reach_zone = set(occ)
    isolated_core: list[set[int]] = []
    seen_core: set[int] = set()
    for root in core:
        if root in seen_core:
            continue
        comp = {root}
        seen_core.add(root)
        dq = deque([root])
        touches_occ = False
        while dq:
            u = dq.popleft()
            for v in nb_map[u]:
                if v in occ:
                    touches_occ = True
                elif v in core and v not in seen_core:
                    seen_core.add(v)
                    comp.add(v)
                    dq.append(v)
        if len(comp) >= 6 or touches_occ:
            reach_zone.update(comp)
        else:
            isolated_core.append(comp)

    # Boundary-seeded (entry_drag_f, entry_steps) Dijkstra aligned with wings.net_positive_high_tiles
    drag_f = {
        u: 0.0 if u in reach_zone else (
            float(mm.post_cost[u]) if d.tiles[u].type == 305
            else max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
        )
        for u in mm.G
    }
    dist_d: dict[int, float] = {u: 0.0 for u in reach_zone}
    dist_s: dict[int, int] = {u: 0 for u in reach_zone}
    pq: list[tuple[float, int, int]] = []
    for u in reach_zone:
        if any(v not in reach_zone for v in nb_map[u]) or (u in mm.portals and mm.portals[u] not in reach_zone):
            pq.append((0.0, 0, u))
    heapq.heapify(pq)
    while pq:
        du, su, u = heapq.heappop(pq)
        if du > dist_d.get(u, math.inf) + 1e-9 or du > 120.0:
            continue
        add_d = drag_f[u]
        for v in nb_map[u]:
            if v in reach_zone:
                continue
            nd = du + add_d
            ns = su + 1
            old = dist_d.get(v, math.inf)
            if nd < old - 1e-9 or (abs(nd - old) <= 1e-9 and ns < dist_s.get(v, 10**9)):
                dist_d[v] = nd
                dist_s[v] = ns
                heapq.heappush(pq, (nd, ns, v))
        if u in mm.portals and (u in occ or d.tiles[u].type == 305):
            pb = mm.portals[u]
            nd = du + add_d
            old = dist_d.get(pb, math.inf)
            if nd < old - 1e-9 or (abs(nd - old) <= 1e-9 and su < dist_s.get(pb, 10**9)):
                dist_d[pb] = nd
                dist_s[pb] = su
                heapq.heappush(pq, (nd, su, pb))

    def _excursion_cost(ed: float, es: int, u_set: set[int]) -> float:
        if ed > 1e-9:
            return ed + min(es * step, ed)
        ext_zero = {v for x in u_set for v in nb_map[x] if v not in u_set and drag_f[v] <= 1e-9}
        fresh_zero = {v for v in ext_zero if v not in occ}
        return 0.0 if (len(ext_zero) >= 2 and (not occ or fresh_zero)) else step

    targets: set[int] = set()
    pure_hv: set[int] = set()
    dropped = {"203_neg_ev": 0, "302_overbridged": 0, "isolated_hv_pockets": 0}

    for u in fresh:
        t = d.tiles[u]
        if t.type in (202, 901):
            targets.add(u)
            pure_hv.add(u)
        elif t.type == 306:
            targets.add(u)
        elif t.type == 203:
            if mm.ev_ratio[u] <= lam + 1e-7:
                dropped["203_neg_ev"] += 1
            else:
                surp = mm.base_exp[u] / lam - mm.post_cost[u]
                ed, es = dist_d.get(u, math.inf), dist_s.get(u, 10**9)
                if surp > _excursion_cost(ed, es, {u}) + 1e-6:
                    targets.add(u)
        elif t.type == 201 and t.level >= 4 and u in reach_zone:
            targets.add(u)
            pure_hv.add(u)

    for comp in isolated_core:
        hv_in_comp = [
            u for u in comp
            if (d.tiles[u].type == 201 and d.tiles[u].level >= 4)
            or (d.tiles[u].type == 203 and mm.ev_ratio[u] > lam + 1e-7)
        ]
        if not hv_in_comp:
            continue
        surplus_f = sum(max(0.0, mm.base_exp[u] / lam - mm.post_cost[u]) for u in comp)
        ed = min((dist_d.get(u, math.inf) for u in comp), default=math.inf)
        es = min((dist_s.get(u, 10**9) for u in comp if abs(dist_d.get(u, math.inf) - ed) < 1e-6), default=10**9)
        if surplus_f > _excursion_cost(ed, es, comp) + 1e-6:
            targets.update(hv_in_comp)
            pure_hv.update(u for u in hv_in_comp if d.tiles[u].type == 201 and d.tiles[u].level >= 4)
        else:
            dropped["isolated_hv_pockets"] += 1

    for m in mm.merchants:
        if m in occ:
            continue
        surplus_f = mm.base_exp[m] / lam - mm.post_cost[m]
        ed, es = dist_d.get(m, math.inf), dist_s.get(m, 10**9)
        if surplus_f > _excursion_cost(ed, es, {m}) + 1e-6:
            targets.add(m)
        else:
            dropped["302_overbridged"] += 1

    return targets, pure_hv, dropped


def _count_camp_stages(sim) -> tuple[int, int, int]:
    """Count realized `(s1_camps, s2_camps, s3_camps)` directly from `sim.lines`."""
    mm = sim.mm
    camp_set = set(mm.camps)
    seen: set[int] = set()
    s1 = s2 = s3 = 0
    day = 1
    for raw in getattr(sim, "lines", ()):
        s = raw.strip()
        if not s:
            continue
        if s.startswith("Day"):
            day = int(s[3:].split()[0].rstrip(":"))
        elif s == "END_DAY":
            day += 1
        elif s.startswith("OCCUPY "):
            parts = s.split()
            if len(parts) >= 3:
                u = int(parts[2])
                if u in camp_set and u not in seen:
                    seen.add(u)
                    if day <= mm.s1_end:
                        s1 += 1
                    elif day <= mm.s2_end:
                        s2 += 1
                    else:
                        s3 += 1
    return s1, s2, s3


def _submarginal_bridge_drag_exp(mm, occ: set[int], targets: set[int]) -> float:
    """Fast Steiner-MST approximation of L1/L2 + fresh-portal EXP drag to connect `targets` to `occ`."""
    lam = mm.marginal_ev_cutoff
    d = mm.d
    fresh = set(mm.G) - occ
    zero_fresh = {
        u for u in fresh
        if mm.ev_ratio[u] >= lam - 1e-6 or d.tiles[u].type in (202, 901, 306)
    }

    nb_map = {u: mm.d.tiles[u].normal_neighbors_walkable for u in mm.G}
    # Expand occupied root across adjacent zero-drag fresh tiles and open portals
    connected = set(occ)
    q = deque(occ)
    while q:
        u = q.popleft()
        for v in nb_map[u]:
            if v in zero_fresh and v not in connected:
                connected.add(v)
                q.append(v)
        if u in mm.portals and u in occ:
            pb = mm.portals[u]
            if pb in zero_fresh and pb not in connected:
                connected.add(pb)
                q.append(pb)

    rem_zero = zero_fresh - connected
    clusters: list[set[int]] = []
    node_to_cl: dict[int, int] = {}
    seen_rz: set[int] = set()
    for root in rem_zero:
        if root in seen_rz:
            continue
        comp = {root}
        seen_rz.add(root)
        dq = deque([root])
        while dq:
            u = dq.popleft()
            for v in nb_map[u]:
                if v in rem_zero and v not in seen_rz:
                    seen_rz.add(v)
                    comp.add(v)
                    dq.append(v)
        if comp & targets:
            cid = len(clusters)
            clusters.append(comp)
            for u in comp:
                node_to_cl[u] = cid
    if not clusters:
        return 0.0

    drag_exp: dict[int, float] = {}
    for u in fresh:
        if u in zero_fresh:
            drag_exp[u] = 0.0
        elif d.tiles[u].type == 305:
            drag_exp[u] = float(mm.post_cost[u]) * lam
        else:
            drag_exp[u] = max(0.0, lam * mm.post_cost[u] - mm.base_exp[u])

    # Single-pass multi-source Voronoi Dijkstra + Kruskal MST across {root, C_0..C_{m-1}} (fast O(E log V))
    owner: dict[int, int] = {u: 0 for u in connected}
    dist: dict[int, float] = {u: 0.0 for u in connected}
    par: dict[int, int | None] = {u: None for u in connected}
    pq: list[tuple[float, int, int]] = []
    for u in connected:
        if any(v not in connected for v in nb_map[u]) or (u in mm.portals and mm.portals[u] not in connected):
            pq.append((0.0, 0, u))
    for cid, comp in enumerate(clusters, 1):
        for u in comp:
            owner[u], dist[u], par[u] = cid, 0.0, None
            if any(v not in comp for v in nb_map[u]):
                pq.append((0.0, cid, u))
    heapq.heapify(pq)
    links: dict[tuple[int, int], tuple[float, int, int]] = {}
    while pq:
        du, ou, u = heapq.heappop(pq)
        if du > dist.get(u, math.inf) + 1e-9:
            continue
        for v in nb_map[u]:
            w = drag_exp.get(v, 0.0)
            ov = owner.get(v)
            if ov is not None and ov != ou:
                a, b = (ou, ov) if ou < ov else (ov, ou)
                cand = (du + dist[v], u, v)
                if (a, b) not in links or cand < links[(a, b)]:
                    links[(a, b)] = cand
            elif du + w + 1e-9 < dist.get(v, math.inf):
                dist[v], owner[v], par[v] = du + w, ou, u
                heapq.heappush(pq, (du + w, ou, v))
        if u in mm.portals and (u in occ or d.tiles[u].type == 305):
            pb = mm.portals[u]
            ov = owner.get(pb)
            if ov is not None and ov != ou:
                a, b = (ou, ov) if ou < ov else (ov, ou)
                cand = (du + dist[pb], u, pb)
                if (a, b) not in links or cand < links[(a, b)]:
                    links[(a, b)] = cand
            elif du + 1e-9 < dist.get(pb, math.inf):
                dist[pb], owner[pb], par[pb] = du, ou, u
                heapq.heappush(pq, (du, ou, pb))

    uf = nx.utils.UnionFind(range(len(clusters) + 1))
    bridge_nodes: set[int] = set()
    for (a, b), (_, u, v) in sorted(links.items(), key=lambda kv: kv[1][0]):
        if uf[a] == uf[b]:
            continue
        uf.union(a, b)
        for start_n in (u, v):
            cur: int | None = start_n
            while cur is not None and cur not in bridge_nodes:
                if drag_exp.get(cur, 0.0) > 0.0:
                    bridge_nodes.add(cur)
                cur = par.get(cur)
    return sum(drag_exp[u] for u in bridge_nodes)


def _stage3_parity_and_crossing_otm(
    mm,
    occ: set[int],
    targets: set[int],
    team_positions: list[int],
) -> tuple[float, float]:
    """Compute Stage-3 handshaking parity & component-crossing OTM lower bound."""
    lam = mm.marginal_ev_cutoff
    step = float(mm.eng._bagua_move_occ)
    fresh = set(mm.G) - occ
    if not targets:
        return 0.0, 0.0

    # Fresh zero-drag sweep subgraph (targets + L3/303 zero-drag connectors)
    nb_map = {u: mm.d.tiles[u].normal_neighbors_walkable for u in mm.G}
    h_nodes = {u for u in fresh if mm.ev_ratio[u] >= lam - 1e-6 or u in targets}
    h_adj = {u: [v for v in nb_map[u] if v in h_nodes] for u in h_nodes}
    nodes, adj, _, req_idx, comps = _problem(h_adj, {}, targets)
    if not comps:
        return 0.0, 0.0

    bounds = _component_bounds(adj, comps, req_idx)
    path_lb = sum(bounds)
    n_teams = max(1, len(team_positions))
    n_comps = len(comps)

    # Occupied-territory (+ open portals) distance MST across target-bearing fresh components
    cross_steps_lb = 0
    if n_comps > n_teams:
        dist: dict[int, int] = {}
        owner: dict[int, int] = {}
        pq: list[tuple[int, int, int]] = []
        edges: dict[tuple[int, int], int] = {}
        for ci, grp in enumerate(comps):
            for idx in grp:
                u = nodes[idx]
                for nb in nb_map[u]:
                    if nb not in occ:
                        continue
                    prev_ci = owner.get(nb)
                    if prev_ci is None:
                        dist[nb] = 1
                        owner[nb] = ci
                        pq.append((1, ci, nb))
                    elif prev_ci != ci:
                        # Two fresh components share the same 1-tile occupied corridor!
                        a, b = (ci, prev_ci) if ci < prev_ci else (prev_ci, ci)
                        edges[(a, b)] = 1
        heapq.heapify(pq)
        while pq:
            du, cu, u = heapq.heappop(pq)
            if du > dist.get(u, 10**9):
                continue
            for v in nb_map[u]:
                if v not in occ:
                    continue
                if v in owner and owner[v] != cu:
                    a, b = (cu, owner[v]) if cu < owner[v] else (owner[v], cu)
                    cand = du + dist[v]
                    if cand < edges.get((a, b), 10**9):
                        edges[(a, b)] = cand
                elif du + 1 < dist.get(v, 10**9):
                    dist[v] = du + 1
                    owner[v] = cu
                    heapq.heappush(pq, (du + 1, cu, v))
            if u in mm.portals:
                pb = mm.portals[u]
                if pb in occ:
                    if pb in owner and owner[pb] != cu:
                        a, b = (cu, owner[pb]) if cu < owner[pb] else (owner[pb], cu)
                        cand = max(0, du + dist[pb] - 1)
                        if cand < edges.get((a, b), 10**9):
                            edges[(a, b)] = cand
                    elif du < dist.get(pb, 10**9):
                        dist[pb] = du
                        owner[pb] = cu
                        heapq.heappush(pq, (du, cu, pb))
        uf = nx.utils.UnionFind(range(n_comps))
        mst_w: list[int] = []
        for (a, b), w in sorted(edges.items(), key=lambda kv: kv[1]):
            if uf[a] != uf[b]:
                uf.union(a, b)
                mst_w.append(w)
        mst_w.sort()
        keep_edges = max(0, len(mst_w) - (n_teams - 1))
        cross_steps_lb = sum(mst_w[:keep_edges])

    # Initial team entry steps from current occupied positions to fresh zero-drag frontier
    frontier_occ = {nb for u in h_nodes for nb in nb_map[u] if nb in occ}
    init_steps = 0
    if frontier_occ:
        d_front: dict[int, int] = {u: 0 for u in frontier_occ}
        dq = deque(frontier_occ)
        while dq:
            u = dq.popleft()
            du = d_front[u]
            if u in mm.portals:
                pb = mm.portals[u]
                if pb in occ and du < d_front.get(pb, 10**9):
                    d_front[pb] = du
                    dq.appendleft(pb)
            for v in nb_map[u]:
                if v in occ and du + 1 < d_front.get(v, 10**9):
                    d_front[v] = du + 1
                    dq.append(v)
        for pos in team_positions:
            init_steps += min(d_front.get(pos, 0), 25)

    extra_paths = max(0, path_lb - n_teams)
    cross_trans = max(0, n_comps - n_teams)
    intra_trans = max(0, extra_paths - cross_trans)
    parity_otm_food = float((init_steps + cross_steps_lb + intra_trans) * step)
    return parity_otm_food, parity_otm_food * lam


def score_macro_state(sim, ledger: dict[str, Any], net_ev_targets: set[int] | None = None) -> dict[str, Any]:
    """Score a post-macro `SimSession` using unpolluted Stage-3 bridge + parity OTM + S3 camp penalty."""
    mm = sim.mm
    occ = set(sim.s.occupied_tiles)
    est = float(portfolio_estimate(sim, ledger))

    if net_ev_targets is None:
        targets, pure_hv, _ = compute_net_positive_targets(mm, occ)
    else:
        targets = set(net_ev_targets) - occ
        pure_hv = {
            u for u in targets
            if (mm.d.tiles[u].type == 201 and mm.d.tiles[u].level >= 4)
            or mm.d.tiles[u].type in (202, 901)
        }

    # Fast pure-HV component count without NetworkX subgraph overhead
    nb_map = {u: mm.d.tiles[u].normal_neighbors_walkable for u in mm.G}
    pure_hv_components = 0
    seen_hv: set[int] = set()
    for root in pure_hv:
        if root in seen_hv:
            continue
        pure_hv_components += 1
        seen_hv.add(root)
        dq = deque([root])
        while dq:
            u = dq.popleft()
            for v in nb_map[u]:
                if v in pure_hv and v not in seen_hv:
                    seen_hv.add(v)
                    dq.append(v)
    bridge_drag_exp = _submarginal_bridge_drag_exp(mm, occ, targets)
    team_pos = [t.tile_id for t in sim.s.teams if t.unlocked]
    parity_otm_food, parity_otm_exp = _stage3_parity_and_crossing_otm(mm, occ, targets, team_pos)
    s1_camps, s2_camps, s3_camps = _count_camp_stages(sim)

    # Explicit S3-camp penalty (on top of realized food loss in `est`) + mild excess pure-HV island drag
    s3_camp_penalty = 8.0 * s3_camps
    hv_island_drag = 0.85 * max(0, pure_hv_components - max(1, len(team_pos)))
    score = est - bridge_drag_exp - parity_otm_exp - s3_camp_penalty - hv_island_drag

    return {
        "score": round(score, 3),
        "portfolio_estimate": round(est, 3),
        "bridge_drag_exp": round(bridge_drag_exp, 3),
        "parity_otm_food": round(parity_otm_food, 2),
        "parity_otm_exp": round(parity_otm_exp, 3),
        "pure_hv_components": int(pure_hv_components),
        "s3_camps": int(s3_camps),
        "s1_camps": int(s1_camps),
        "s2_camps": int(s2_camps),
    }


def _extract_entry_parts(entry: Any) -> tuple[float, Any, dict[str, Any], dict[str, Any]]:
    """Normalize `(score_or_dict, sim, row)` tuples or dict records for `select_diverse_macros`."""
    if isinstance(entry, dict):
        sc_obj = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else entry
        score = float(entry["score"]["score"] if isinstance(entry.get("score"), dict) else entry["score"])
        return score, entry.get("sim"), entry.get("row") or entry, sc_obj
    head, sim, row = entry[0], entry[1], entry[2] if len(entry) > 2 else {}
    if isinstance(head, dict):
        return float(head["score"]), sim, row if isinstance(row, dict) else {}, head
    return float(head), sim, row if isinstance(row, dict) else {}, row if isinstance(row, dict) else {}


def _pre_wm_tower_sig(sim: Any, row: dict[str, Any]) -> Any:
    if row.get("pre_wm_tower") is not None:
        return row["pre_wm_tower"]
    if sim is not None and hasattr(sim, "mm") and hasattr(sim, "lines"):
        wm_set = {w for w, _ in sim.mm.wm_towers}
        badges_left = set(sim.mm.badges)
        pre_wms = []
        for raw in sim.lines:
            parts = raw.split()
            if len(parts) >= 3 and parts[0] in ("OCCUPY", "TRAIN", "TRADE"):
                u = int(parts[2])
                if u in wm_set and u not in pre_wms:
                    pre_wms.append(u)
                badges_left.discard(u)
                if not badges_left:
                    break
        if pre_wms:
            return tuple(pre_wms)
    opening = str(row.get("opening") or "")
    for tag in ("wm1a", "wm1b", "wm2", "wm0"):
        if tag in opening:
            return tag
    return "none"


def select_diverse_macros(scored_entries: Iterable[Any], keep: int = 24) -> list[Any]:
    """Select top-`keep` distinct macro endings balancing score and topological/opening diversity."""
    if keep <= 0:
        return []
    parsed = []
    for idx, entry in enumerate(scored_entries):
        score, sim, row, metrics = _extract_entry_parts(entry)
        if sim is not None and hasattr(sim, "s"):
            phys_sig: Any = (
                frozenset(sim.s.occupied_tiles),
                tuple((t.tile_id, sim.team_wm_remaining(t.team_id), t.buff_remaining("兵粮")) for t in sim.s.teams),
                sim.s.teleport_scrolls,
            )
            s1, s2, s3 = (
                (metrics["s1_camps"], metrics["s2_camps"], metrics["s3_camps"])
                if "s3_camps" in metrics else _count_camp_stages(sim)
            )
            wm_val = int(getattr(sim, "wm_gained", row.get("wm", 0)))
        else:
            phys_sig = (
                row.get("opening"), row.get("macro"), row.get("refit"),
                row.get("otm"), row.get("camp"), row.get("wm"), row.get("day"), idx,
            )
            s1, s2, s3 = int(metrics.get("s1_camps", 0)), int(metrics.get("s2_camps", 0)), int(metrics.get("s3_camps", 0))
            wm_val = int(row.get("wm", 0))
        open_raw = str(row.get("opening") or "unknown")
        pre_prefix = (open_raw.split("_end")[0].split("_matched")[0], row.get("pre_tax"), row.get("pre_otm"))
        pre_wm = _pre_wm_tower_sig(sim, row)
        camp_wm = (s1, s2, s3, round(wm_val / 30.0))
        parsed.append((score, -idx, phys_sig, pre_prefix, pre_wm, camp_wm, entry))

    # 1. Deduplicate identical physical states (retain best score per physical state)
    parsed.sort(key=lambda x: (x[0], x[1]), reverse=True)
    dedup = []
    seen_phys = set()
    for item in parsed:
        if item[2] not in seen_phys:
            seen_phys.add(item[2])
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

    # 2. Best representative per (pre_wm_tower, pre_bagua_prefix) niche
    seen_open_niche = set()
    for i, item in enumerate(dedup):
        if len(chosen_idx) >= keep:
            break
        key = (item[4], item[3])
        if key not in seen_open_niche:
            seen_open_niche.add(key)
            _pick(i)

    # 3. Best representative per (pre_wm_tower, camp_wm_profile) niche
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

    # 4. Fill remaining slots by score while respecting niche cap, then relax cap if needed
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
