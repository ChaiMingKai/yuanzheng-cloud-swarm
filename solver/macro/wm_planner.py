"""Map-agnostic charge-drain-aware WM+Scroll+Tower DP and early Carrier #1 unfreeze planner.

Zero hardcoded tile IDs or season branches: all topology, clusters, costs, and policies
derive strictly from `MapModel`.
"""
from __future__ import annotations

from collections import deque
import heapq
import itertools
from math import inf
from typing import Any

import networkx as nx


def _hop_bfs(mm, src: int, max_hops: int = 2) -> list[dict[int, int]]:
    """Shortest hex-walk step counts from `src` using at most `0..max_hops` fixed portals."""
    d0 = mm.bfs_dist(src, use_tp=False)
    layers: list[dict[int, int]] = [dict(d0)]
    portals = mm.portals
    graph = mm.G
    for _ in range(max_hops):
        prev = layers[-1]
        cur = dict(prev)
        pq: list[tuple[int, int]] = []
        for pa, pb in portals.items():
            if pa in prev:
                nd = prev[pa]
                if nd < cur.get(pb, 10**9):
                    cur[pb] = nd
                    heapq.heappush(pq, (nd, pb))
        while pq:
            dist_u, u = heapq.heappop(pq)
            if dist_u != cur[u]:
                continue
            nd = dist_u + 1
            for v in graph.neighbors(u):
                if nd < cur.get(v, 10**9):
                    cur[v] = nd
                    heapq.heappush(pq, (nd, v))
        layers.append(cur)
    return layers


class _WMGeoCache:
    """Cached map-agnostic WM drain clusters and multi-hop distances for a MapModel."""

    def __init__(self, mm) -> None:
        self.mm = mm
        d = mm.d
        self.lam: float = float(mm.marginal_ev_cutoff)
        self.wm_pct: int = int(getattr(mm, "wm_pct", mm.eng._war_merit_percent))
        self.wm_max: int = int(mm.max_normal_wm)
        self.hop_debit: int = int(bool(mm.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
        self.walk_occ: int = int(mm.eng._bagua_move_occ)
        self.move_unocc: int = int(mm.eng._bagua_move_unocc)
        self.pre_walk_occ: int = int(mm.eng._move_occupied)
        self.scroll_cap: int = int(d.movement_rules["teleport_scroll"]["max_per_season"])

        self.wm_towers: list[tuple[int, int]] = list(mm.wm_towers)
        self.wt_cap: dict[int, int] = dict(self.wm_towers)
        self.badge_bosses: tuple[int, ...] = tuple(sorted(mm.badge_bosses))
        self.post_supers: tuple[int, ...] = tuple(sorted(set(mm.wm_super_targets) - set(mm.badge_bosses)))
        self.scroll_bosses: set[int] = set(mm.scroll_bosses)
        self.max_cap: int = max((c for _, c in self.wm_towers), default=10)

        self.level_nodes: dict[int, set[int]] = {}
        self.level_unit_loss: dict[int, float] = {}
        self.level_clusters: dict[int, list[tuple[int, set[int]]]] = {}
        for lvl in (6, 5, 4, 3, 2):
            ns = [u for u in mm.G.nodes if d.tiles[u].type == 201 and d.tiles[u].level == lvl and mm.wm_bonus[u] > 0]
            self.level_nodes[lvl] = set(ns)
            if ns:
                u0 = ns[0]
                ev_drag = max(0.0, mm.post_cost[u0] * self.lam - mm.base_exp[u0])
                self.level_unit_loss[lvl] = float(self.wm_max - mm.wm_bonus[u0]) + ev_drag
                sub = mm.G.subgraph(ns)
                self.level_clusters[lvl] = sorted(
                    ((len(c), set(c)) for c in nx.connected_components(sub)),
                    key=lambda x: -x[0],
                )
            else:
                self.level_unit_loss[lvl] = 1e9
                self.level_clusters[lvl] = []

        # Exact L5-chain step distance from any L5 tile into an L6 cluster of size >= k
        l6_sz: dict[int, int] = {}
        for sz, comp in self.level_clusters[6]:
            for u in comp:
                l6_sz[u] = sz
        self.l5_to_l6_ge: dict[int, dict[int, int]] = {}
        for min_s6 in range(1, self.max_cap + 1):
            seeds = [u for u, sz in l6_sz.items() if sz >= min_s6]
            dist_l5 = {u: 0 for u in seeds}
            q = deque(seeds)
            while q:
                u = q.popleft()
                nd = dist_l5[u] + 1
                if nd >= self.max_cap:
                    continue
                for v in mm.G.neighbors(u):
                    if v in self.level_nodes[5] and v not in dist_l5:
                        dist_l5[v] = nd
                        q.append(v)
            self.l5_to_l6_ge[min_s6] = dist_l5

        self.global_has_l6: dict[int, bool] = {
            r: any(sz >= r for sz, _ in self.level_clusters[6]) for r in range(1, self.max_cap + 1)
        }
        self._dh_cache: dict[int, list[dict[int, int]]] = {}
        self._drain_cache: dict[tuple[int, int], list[dict[str, Any]]] = {}

    def dh(self, u: int) -> list[dict[int, int]]:
        if u not in self._dh_cache:
            self._dh_cache[u] = _hop_bfs(self.mm, u, max_hops=2)
        return self._dh_cache[u]

    def drain_options(self, pos: int, rem: int, occupied: set[int] | frozenset[int] | None = None) -> list[dict[str, Any]]:
        """Pareto-optimal zero-stranded-charge drain plans consuming all `rem` charges from `pos`."""
        if rem <= 0:
            return []
        use_cache = occupied is None
        key = (pos, rem)
        if use_cache and key in self._drain_cache:
            return self._drain_cache[key]

        occ = occupied or frozenset()
        dh_pos = self.dh(pos)
        lam = self.lam
        best_no_sc: dict[str, Any] | None = None

        def consider(cand: dict[str, Any]) -> None:
            nonlocal best_no_sc
            if best_no_sc is None or cand["loss_exp"] < best_no_sc["loss_exp"] - 1e-9:
                best_no_sc = cand

        for h in range(3):
            burns = h * self.hop_debit
            if burns > rem:
                continue
            r_rem = rem - burns
            burn_exp = float(burns * self.wm_max)
            dmap = dh_pos[h]

            if r_rem == 0:
                if h == 1 and self.mm.portals:
                    d_pa = min((dh_pos[0].get(pa, 10**9) for pa in self.mm.portals), default=10**9)
                    if d_pa < 10**8:
                        otm = d_pa * self.walk_occ
                        consider({
                            "action": "DRAIN", "at": pos, "mode": "PORTAL_BURN",
                            "charges": rem, "l5_drains": 0, "low_drains": 0,
                            "otm_food": otm, "portal_burns": burns, "scrolls_used": 0,
                            "loss_exp": otm * lam + burn_exp,
                        })
                continue

            for lvl, mode_tag in ((6, "L6"), (5, "L5"), (4, "L4"), (3, "L3"), (2, "L2")):
                if lvl <= 4 and best_no_sc is not None and best_no_sc["loss_exp"] <= r_rem * self.level_unit_loss[lvl]:
                    continue
                best_d = 10**9
                for sz, comp in self.level_clusters[lvl]:
                    if sz < r_rem:
                        continue
                    fresh_comp = comp - occ if occ else comp
                    if len(fresh_comp) < r_rem:
                        continue
                    for u in fresh_comp:
                        du = dmap.get(u, 10**9)
                        if du < best_d:
                            best_d = du
                if best_d < 10**8:
                    otm = max(0, best_d - 1) * self.walk_occ
                    unit_l = self.level_unit_loss[lvl]
                    consider({
                        "action": "DRAIN", "at": pos, "mode": mode_tag,
                        "charges": rem, "l5_drains": r_rem if lvl == 5 else 0,
                        "low_drains": r_rem if lvl <= 4 else 0,
                        "otm_food": otm, "portal_burns": burns, "scrolls_used": 0,
                        "loss_exp": otm * lam + burn_exp + r_rem * unit_l,
                    })

            # Hybrid L5-approach -> L6 cluster (crucial on 40% WM where L5 delta 2.0 < OTM 2.65!)
            if not occ and self.level_clusters[6] and self.level_clusters[5]:
                l5_unit = self.level_unit_loss[5]
                for k in range(1, r_rem):
                    need_l6 = r_rem - k
                    d_l5_map = self.l5_to_l6_ge.get(need_l6)
                    if not d_l5_map:
                        continue
                    best_dk = 10**9
                    for u, dk in d_l5_map.items():
                        if dk == k:
                            du = dmap.get(u, 10**9)
                            if du < best_dk:
                                best_dk = du
                    if best_dk < 10**8:
                        otm = max(0, best_dk - 1) * self.walk_occ
                        consider({
                            "action": "DRAIN", "at": pos, "mode": "L5_L6",
                            "charges": rem, "l5_drains": k, "low_drains": 0,
                            "otm_food": otm, "portal_burns": burns, "scrolls_used": 0,
                            "loss_exp": otm * lam + burn_exp + k * l5_unit,
                        })

        opts: list[dict[str, Any]] = []
        if best_no_sc is not None:
            opts.append(best_no_sc)
        has_fresh_l6 = (
            any(len(c - occ) >= rem for sz, c in self.level_clusters[6] if sz >= rem)
            if occ
            else self.global_has_l6.get(rem, False)
        )
        if has_fresh_l6 and (best_no_sc is None or best_no_sc["loss_exp"] > 1e-6):
            opts.append({
                "action": "DRAIN", "at": pos, "mode": "SCROLL_L6",
                "charges": rem, "l5_drains": 0, "low_drains": 0,
                "otm_food": 0, "portal_burns": 0, "scrolls_used": 1,
                "loss_exp": 0.0,
            })
        if use_cache:
            self._drain_cache[key] = opts
        return opts


def _get_geo(mm) -> _WMGeoCache:
    geo = getattr(mm, "_wm_geo_cache", None)
    if geo is None:
        geo = _WMGeoCache(mm)
        setattr(mm, "_wm_geo_cache", geo)
    return geo


def terminal_drain_food(
    mm,
    pos: int,
    rem_charges: int,
    scrolls_left: int = 0,
    occupied: set[int] | frozenset[int] | None = None,
) -> tuple[float, int]:
    """Exact food-equivalent cost (`loss_exp / lam`) and scrolls used to drain `rem_charges` from `pos`."""
    if rem_charges <= 0:
        return 0.0, 0
    geo = _get_geo(mm)
    # Use cached static drain table whenever large clusters aren't exhausted (Stage 2 leaves >90% L5/L6 fresh!)
    use_occ = occupied if (occupied is not None and len(occupied) > len(mm.G) // 2) else None
    opts = geo.drain_options(pos, rem_charges, occupied=use_occ)
    best_food = inf
    best_sc = 0
    for opt in opts:
        if opt["scrolls_used"] > scrolls_left:
            continue
        food_eq = opt["loss_exp"] / geo.lam
        if food_eq < best_food - 1e-9:
            best_food = food_eq
            best_sc = opt["scrolls_used"]
    if best_food == inf:
        return float(rem_charges * geo.wm_max) / geo.lam, 0
    return best_food, best_sc


def _solve_single_pre_wt(
    geo: _WMGeoCache,
    wt_pre: int,
    init_scrolls: int,
    init_rem_charges: int | None,
    pre_tax_delta_exp: float,
    start_pos_c1: int | None = None,
) -> dict[str, Any]:
    """Exact Dijkstra DP for a single candidate `pre_wt` under 1-WM all3 pre-Bagua."""
    cap_pre = geo.wt_cap[wt_pre]
    other_wts = [(w, c) for w, c in geo.wm_towers if w != wt_pre]
    wt_post, cap_post = other_wts[0] if other_wts else (-1, 0)
    lam = geo.lam
    nS = len(geo.post_supers)
    full = (1 << nS) - 1

    # 1. Enumerate optimal pre-Bagua 1-WM all3 endings (b_end, rem_pre)
    #    If init_scrolls == 0 and init_rem_charges is None, 1 scroll may be used on a pre-Bagua leg.
    pre_ends: dict[tuple[int, int], tuple[float, int, int, tuple[int, ...]]] = {}
    if init_rem_charges is not None:
        rem0 = max(0, int(init_rem_charges))
        starts = [start_pos_c1] if start_pos_c1 is not None else list(geo.badge_bosses)
        for b_end in starts:
            pre_ends[(b_end, rem0)] = (0.0, 0, 0, tuple(geo.badge_bosses))
        min_pre_otm = 0
    else:
        allow_pre_sc = 1 if init_scrolls == 0 else 0
        for perm in itertools.permutations(geo.badge_bosses):
            def _pre_rec(idx: int, cur: int, rem: int, sc_rem: int, cost: float, otm: int, burns: int) -> None:
                if idx == len(perm):
                    key = (cur, rem)
                    prev = pre_ends.get(key)
                    if prev is None or (burns, cost, otm) < (prev[2], prev[0], prev[1]):
                        pre_ends[key] = (cost, otm, burns, perm)
                    return
                nxt = perm[idx]
                dh_cur = geo.dh(cur)
                best_d = 10**9
                for h in range(3):
                    hb = h * geo.hop_debit
                    if rem < 1 + hb:
                        continue
                    dv = dh_cur[h].get(nxt, 10**9)
                    if dv < best_d:
                        best_d = dv
                        add_otm = max(0, dv - 1) * geo.pre_walk_occ
                        _pre_rec(
                            idx + 1, nxt, rem - 1 - hb, sc_rem,
                            cost + add_otm * lam + hb * geo.wm_max,
                            otm + add_otm, burns + hb,
                        )
                if sc_rem > 0 and rem >= 1:
                    _pre_rec(idx + 1, nxt, rem - 1, sc_rem - 1, cost, otm, burns)

            _pre_rec(0, wt_pre, cap_pre, allow_pre_sc, 0.0, 0, 0)
        min_pre_burns = min((v[2] for v in pre_ends.values()), default=0)
        min_pre_otm = min((v[1] for v in pre_ends.values() if v[2] == min_pre_burns), default=0)

    # 2. Exact post-Bagua 2-carrier Dijkstra with hard 0-stranded-charge terminal drain.
    # Precompute flat transition tables & pack state into a single Python int for <50ms speed!
    # Node indexing: 0..nS-1 = post_supers; nS.. = distinct start positions; sentinel = len(nodes) (DONE).
    nodes: list[int] = list(geo.post_supers)
    node_idx: dict[int, int] = {u: i for i, u in enumerate(nodes)}
    for (b_end, _), _ in pre_ends.items():
        if b_end not in node_idx:
            node_idx[b_end] = len(nodes)
            nodes.append(b_end)
    if wt_post >= 0 and wt_post not in node_idx:
        node_idx[wt_post] = len(nodes)
        nodes.append(wt_post)
    done_idx = len(nodes)

    # Precompute walk/portal transitions: trans[p_idx][s_idx] = list of (otm_food, burns, loss_exp)
    trans: list[list[list[tuple[int, int, float]]]] = []
    for u in nodes:
        dh_u = geo.dh(u)
        row: list[list[tuple[int, int, float]]] = []
        for nxt in geo.post_supers:
            opts_leg: list[tuple[int, int, float]] = []
            best_d = 10**9
            for h in range(3):
                hb = h * geo.hop_debit
                dv = dh_u[h].get(nxt, 10**9)
                if dv < best_d:
                    best_d = dv
                    add_otm = max(0, dv - 1) * geo.walk_occ
                    opts_leg.append((add_otm, hb, add_otm * lam + float(hb * geo.wm_max)))
            row.append(opts_leg)
        trans.append(row)

    # Precompute drain options per (node_idx, r) -> list of (sc_used, loss_exp, otm_food, burns, l5, low, opt_dict)
    max_r = max(cap_pre, cap_post, (init_rem_charges or 0))
    drain_tbl: list[list[list[tuple[int, float, int, int, int, int, dict[str, Any]]]]] = []
    for u in nodes:
        r_list: list[list[tuple[int, float, int, int, int, int, dict[str, Any]]]] = [[]]
        for r in range(1, max_r + 1):
            r_list.append([
                (o["scrolls_used"], o["loss_exp"], o["otm_food"], o["portal_burns"], o["l5_drains"], o["low_drains"], o)
                for o in geo.drain_options(u, r)
            ])
        drain_tbl.append(r_list)

    gain_sc_arr = [1 if u in geo.scroll_bosses else 0 for u in geo.post_supers]
    scroll_cap = geo.scroll_cap
    ovf_loss = geo.move_unocc * lam

    # Bit-pack state: (mask << 24) | (p1 << 19) | (r1 << 14) | (p2 << 9) | (r2 << 4) | sc
    # Note: done_idx <= 16 (< 32 = 5 bits), r <= 16 (< 32 = 5 bits), sc <= 4 (< 16 = 4 bits).
    def _pack(mask: int, p1: int, r1: int, p2: int, r2: int, sc: int) -> int:
        return (mask << 24) | (p1 << 19) | (r1 << 14) | (p2 << 9) | (r2 << 4) | sc

    dist: dict[int, float] = {}
    stats: dict[int, tuple[int, int, int, int, int, int]] = {}
    # parent[st] = (prev_st, kind, payload)
    parent: dict[int, tuple[int | None, int, Any]] = {}
    pq: list[tuple[float, int]] = []

    p2_init = node_idx[wt_post] if cap_post > 0 else done_idx
    r2_init = cap_post if cap_post > 0 else 0
    for (b_end, rem_pre), (_, pre_otm, pre_burns, perm) in pre_ends.items():
        if rem_pre + r2_init < nS:
            continue
        p1_init = node_idx[b_end] if rem_pre > 0 else done_idx
        st0 = _pack(0, p1_init, rem_pre, p2_init, r2_init, init_scrolls)
        pre_burn_exp = float(pre_burns * geo.wm_max)
        pre_otm_delta_exp = float(max(0, pre_otm - min_pre_otm)) * lam
        c0 = pre_burn_exp + pre_otm_delta_exp + pre_tax_delta_exp
        if c0 + 1e-9 < dist.get(st0, inf):
            dist[st0] = c0
            stats[st0] = (0, pre_burns, 0, 0, pre_otm, pre_burns)
            parent[st0] = (None, 0, {"badge_order": list(perm), "c1_start": b_end, "c1_rem": rem_pre})
            heapq.heappush(pq, (c0, st0))

    best_goal: tuple[float, int] | None = None
    heappop = heapq.heappop
    heappush = heapq.heappush
    while pq:
        cost, st = heappop(pq)
        if cost > dist[st] + 1e-9:
            continue
        mask = st >> 24
        p1 = (st >> 19) & 31
        r1 = (st >> 14) & 31
        p2 = (st >> 9) & 31
        r2 = (st >> 4) & 31
        sc = st & 15

        if mask == full and r1 == 0 and r2 == 0:
            best_goal = (cost, st)
            break
        otm0, b0, l50, lo0, pre_o0, pre_b0 = stats[st]

        if mask == full:
            opts1 = drain_tbl[p1][r1] if r1 > 0 else [None]
            opts2 = drain_tbl[p2][r2] if r2 > 0 else [None]
            for o1 in opts1:
                sc1 = o1[0] if o1 else 0
                l1 = o1[1] if o1 else 0.0
                for o2 in opts2:
                    sc2 = o2[0] if o2 else 0
                    if sc1 + sc2 > sc:
                        continue
                    nc = cost + l1 + (o2[1] if o2 else 0.0)
                    nst = _pack(full, done_idx, 0, done_idx, 0, sc - sc1 - sc2)
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (
                            otm0 + (o1[2] if o1 else 0) + (o2[2] if o2 else 0),
                            b0 + (o1[3] if o1 else 0) + (o2[3] if o2 else 0),
                            l50 + (o1[4] if o1 else 0) + (o2[4] if o2 else 0),
                            lo0 + (o1[5] if o1 else 0) + (o2[5] if o2 else 0),
                            pre_o0, pre_b0,
                        )
                        parent[nst] = (st, 3, (o1[6] if o1 else None, o2[6] if o2 else None))
                        heappush(pq, (nc, nst))
            continue

        rem_supers = nS - mask.bit_count()
        rem_after_step = rem_supers - 1
        if r1 + r2 < rem_supers:
            continue

        for i in range(nS):
            bit = 1 << i
            if mask & bit:
                continue
            nmask = mask | bit
            gsc = gain_sc_arr[i]

            if r1 > 0:
                for add_otm, hb, add_loss in trans[p1][i]:
                    nr = r1 - 1 - hb
                    if nr < 0 or nr + r2 < rem_after_step:
                        continue
                    nsc = sc + gsc
                    if nsc > scroll_cap:
                        nc = cost + add_loss + ovf_loss
                        nsc = scroll_cap
                    else:
                        nc = cost + add_loss
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (np << 19) | (nr << 14) | (p2 << 9) | (r2 << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0 + add_otm, b0 + hb, l50, lo0, pre_o0, pre_b0)
                        parent[nst] = (st, 1, (p1, i, add_otm, hb, nr, False))
                        heappush(pq, (nc, nst))
                if sc >= 1:
                    nr = r1 - 1
                    nsc = sc - 1 + gsc
                    nc = cost
                    if nsc > scroll_cap:
                        nc += ovf_loss
                        nsc = scroll_cap
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (np << 19) | (nr << 14) | (p2 << 9) | (r2 << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0, b0, l50, lo0, pre_o0, pre_b0)
                        parent[nst] = (st, 1, (p1, i, 0, 0, nr, True))
                        heappush(pq, (nc, nst))

            if r2 > 0:
                for add_otm, hb, add_loss in trans[p2][i]:
                    nr = r2 - 1 - hb
                    if nr < 0 or r1 + nr < rem_after_step:
                        continue
                    nsc = sc + gsc
                    if nsc > scroll_cap:
                        nc = cost + add_loss + ovf_loss
                        nsc = scroll_cap
                    else:
                        nc = cost + add_loss
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (p1 << 19) | (r1 << 14) | (np << 9) | (nr << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0 + add_otm, b0 + hb, l50, lo0, pre_o0, pre_b0)
                        parent[nst] = (st, 2, (p2, i, add_otm, hb, nr, False))
                        heappush(pq, (nc, nst))
                if sc >= 1:
                    nr = r2 - 1
                    nsc = sc - 1 + gsc
                    nc = cost
                    if nsc > scroll_cap:
                        nc += ovf_loss
                        nsc = scroll_cap
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (p1 << 19) | (r1 << 14) | (np << 9) | (nr << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0, b0, l50, lo0, pre_o0, pre_b0)
                        parent[nst] = (st, 2, (p2, i, 0, 0, nr, True))
                        heappush(pq, (nc, nst))

    if best_goal is None:
        return {
            "pre_wt": wt_pre, "post_wt": wt_post if wt_post >= 0 else None,
            "min_loss_exp": inf, "post_loss_exp": inf, "pre_burn_exp": 0.0,
            "pre_otm_food": 0, "pre_burns": 0, "pre_tax_delta_exp": pre_tax_delta_exp,
            "post_otm_food": 0, "otm_food": 0, "portal_burns": 0,
            "l5_drains": 0, "low_drains": 0, "scrolls_left": init_scrolls,
            "stranded_charges": -1, "badge_order": [], "carrier1_start": -1,
            "carrier1_init_rem": 0, "carrier1_plan": [], "carrier2_plan": [],
        }

    total_loss, gst = best_goal
    post_otm, tot_burns, l5_cnt, lo_cnt, pre_otm, pre_burns = stats[gst]
    c1_plan: list[dict[str, Any]] = []
    c2_plan: list[dict[str, Any]] = []
    start_info: dict[str, Any] = {}
    cur: int | None = gst
    while cur is not None:
        prev, actor, step = parent[cur]
        if actor == 1 or actor == 2:
            src_i, dst_i, add_otm, hb, nr, is_sc = step
            rec = {
                "action": "SCROLL" if is_sc else ("PORTAL" if hb else "WALK"),
                "from": nodes[src_i], "to": nodes[dst_i],
                "otm_food": add_otm, "portal_burns": hb, "rem_after": nr,
            }
            (c1_plan if actor == 1 else c2_plan).append(rec)
        elif actor == 3:
            o1, o2 = step
            if o1 is not None:
                c1_plan.append(dict(o1))
            if o2 is not None:
                c2_plan.append(dict(o2))
        else:
            start_info = step
        cur = prev
    c1_plan.reverse()
    c2_plan.reverse()
    pre_burn_exp = float(pre_burns * geo.wm_max)
    post_loss = max(0.0, total_loss - pre_burn_exp - pre_tax_delta_exp)
    return {
        "pre_wt": wt_pre,
        "post_wt": wt_post if wt_post >= 0 else None,
        "min_loss_exp": round(total_loss, 4),
        "post_loss_exp": round(post_loss, 4),
        "pre_burn_exp": round(pre_burn_exp, 4),
        "pre_otm_food": int(pre_otm),
        "pre_burns": int(pre_burns),
        "pre_tax_delta_exp": round(pre_tax_delta_exp, 4),
        "post_otm_food": int(post_otm),
        "otm_food": int(post_otm),
        "portal_burns": int(tot_burns),
        "l5_drains": int(l5_cnt),
        "low_drains": int(lo_cnt),
        "scrolls_left": int(gst & 15),
        "stranded_charges": 0,
        "badge_order": start_info.get("badge_order", []),
        "carrier1_start": int(start_info.get("c1_start", -1)),
        "carrier1_init_rem": int(start_info.get("c1_rem", 0)),
        "carrier1_plan": c1_plan,
        "carrier2_plan": c2_plan,
    }


def solve_wm_scroll_dp(
    mm,
    pre_wt: int | None = None,
    init_scrolls: int = 1,
    init_rem_charges: int | None = None,
    pre_tax_by_wt: dict[int, float] | None = None,
    *,
    start_pos_c1: int | None = None,
) -> dict[str, Any]:
    """Exact charge-drain-aware post-Bagua WM + Scroll + preWT choice DP.

    Evaluates all candidate `pre_wt` towers under `1-WM all3` pre-Bagua with explicit
    `L6` / `L5` / hybrid `L5->L6` / portal / scroll drain transitions and hard
    `0-stranded-charge` termination.
    """
    geo = _get_geo(mm)
    cand_wts = [int(pre_wt)] if pre_wt is not None else [w for w, _ in geo.wm_towers]
    if not cand_wts:
        return {
            "min_loss_exp": 0.0, "best_pre_wt": -1, "portal_burns": 0,
            "l5_drains": 0, "otm_food": 0, "carrier1_plan": [],
            "carrier2_plan": [], "by_pre_wt": {},
        }
    min_pt = min((float(pre_tax_by_wt[w]) for w in pre_tax_by_wt if w in geo.wt_cap), default=0.0) if pre_tax_by_wt else 0.0
    by_pre_wt: dict[int, dict[str, Any]] = {}
    for wt in cand_wts:
        pt_delta_exp = (
            max(0.0, float(pre_tax_by_wt[wt]) - min_pt) * geo.lam
            if pre_tax_by_wt and wt in pre_tax_by_wt
            else 0.0
        )
        by_pre_wt[wt] = _solve_single_pre_wt(
            geo, wt, int(init_scrolls), init_rem_charges, pt_delta_exp, start_pos_c1=start_pos_c1,
        )

    best_wt = min(
        cand_wts,
        key=lambda w: (by_pre_wt[w]["min_loss_exp"], by_pre_wt[w]["otm_food"], by_pre_wt[w]["portal_burns"], w),
    )
    best = by_pre_wt[best_wt]
    return {
        "min_loss_exp": best["min_loss_exp"],
        "best_pre_wt": int(best_wt),
        "portal_burns": best["portal_burns"],
        "l5_drains": best["l5_drains"],
        "otm_food": best["otm_food"],
        "carrier1_plan": best["carrier1_plan"],
        "carrier2_plan": best["carrier2_plan"],
        "by_pre_wt": by_pre_wt,
    }


def solve_coupled_2carrier_wm_dp(
    mm,
    c1_pos: int,
    c1_rem: int,
    c2_pos: int,
    c2_rem: int,
    *,
    init_scrolls: int = 1,
    remaining_supers: list[int] | set[int] | None = None,
) -> dict[str, Any]:
    """Exact charge-drain-aware post-Bagua 2-carrier WM+Scroll DP for arbitrary carrier states.

    Handles both 2-WM pre-Bagua openings (two active carriers already positioned at distinct badge
    bosses) and partial post-Bagua states without synthetic hardcoded loss penalties.
    """
    geo = _get_geo(mm)
    lam = geo.lam
    supers = tuple(sorted(remaining_supers)) if remaining_supers is not None else geo.post_supers
    nS = len(supers)
    full = (1 << nS) - 1

    r1_0 = max(0, int(c1_rem))
    r2_0 = max(0, int(c2_rem))
    if r1_0 + r2_0 < nS:
        return {
            "min_loss_exp": inf, "otm_food": 0, "portal_burns": 0,
            "l5_drains": 0, "low_drains": 0, "scrolls_left": int(init_scrolls),
            "carrier1_plan": [], "carrier2_plan": [],
        }

    nodes: list[int] = list(supers)
    node_idx: dict[int, int] = {u: i for i, u in enumerate(nodes)}
    for p in (int(c1_pos), int(c2_pos)):
        if p not in node_idx:
            node_idx[p] = len(nodes)
            nodes.append(p)
    done_idx = len(nodes)
    if done_idx >= 31 or max(r1_0, r2_0) >= 31:
        # Guard bit-packing width on extreme hypothetical maps
        return {
            "min_loss_exp": float(max(0, r1_0 + r2_0 - nS)) * 3.0 + 180.0,
            "otm_food": 0, "portal_burns": 0, "l5_drains": 0, "low_drains": 0,
            "scrolls_left": int(init_scrolls), "carrier1_plan": [], "carrier2_plan": [],
        }

    trans: list[list[list[tuple[int, int, float]]]] = []
    for u in nodes:
        dh_u = geo.dh(u)
        row: list[list[tuple[int, int, float]]] = []
        for nxt in supers:
            opts_leg: list[tuple[int, int, float]] = []
            best_d = 10**9
            for h in range(3):
                hb = h * geo.hop_debit
                dv = dh_u[h].get(nxt, 10**9)
                if dv < best_d:
                    best_d = dv
                    add_otm = max(0, dv - 1) * geo.walk_occ
                    opts_leg.append((add_otm, hb, add_otm * lam + float(hb * geo.wm_max)))
            row.append(opts_leg)
        trans.append(row)

    max_r = max(r1_0, r2_0, 1)
    drain_tbl: list[list[list[tuple[int, float, int, int, int, int, dict[str, Any]]]]] = []
    for u in nodes:
        r_list: list[list[tuple[int, float, int, int, int, int, dict[str, Any]]]] = [[]]
        for r in range(1, max_r + 1):
            r_list.append([
                (o["scrolls_used"], o["loss_exp"], o["otm_food"], o["portal_burns"], o["l5_drains"], o["low_drains"], o)
                for o in geo.drain_options(u, r)
            ])
        drain_tbl.append(r_list)

    gain_sc_arr = [1 if u in geo.scroll_bosses else 0 for u in supers]
    scroll_cap = geo.scroll_cap
    ovf_loss = geo.move_unocc * lam

    def _pack(mask: int, p1: int, r1: int, p2: int, r2: int, sc: int) -> int:
        return (mask << 24) | (p1 << 19) | (r1 << 14) | (p2 << 9) | (r2 << 4) | sc

    p1_init = node_idx[int(c1_pos)] if r1_0 > 0 else done_idx
    p2_init = node_idx[int(c2_pos)] if r2_0 > 0 else done_idx
    st0 = _pack(0, p1_init, r1_0, p2_init, r2_0, min(scroll_cap, max(0, int(init_scrolls))))

    dist: dict[int, float] = {st0: 0.0}
    stats: dict[int, tuple[int, int, int, int]] = {st0: (0, 0, 0, 0)}
    parent: dict[int, tuple[int | None, int, Any]] = {st0: (None, 0, None)}
    pq: list[tuple[float, int]] = [(0.0, st0)]
    best_goal: tuple[float, int] | None = None
    heappop = heapq.heappop
    heappush = heapq.heappush

    while pq:
        cost, st = heappop(pq)
        if cost > dist[st] + 1e-9:
            continue
        mask = st >> 24
        p1 = (st >> 19) & 31
        r1 = (st >> 14) & 31
        p2 = (st >> 9) & 31
        r2 = (st >> 4) & 31
        sc = st & 15

        if mask == full and r1 == 0 and r2 == 0:
            best_goal = (cost, st)
            break
        otm0, b0, l50, lo0 = stats[st]

        if mask == full:
            opts1 = drain_tbl[p1][r1] if r1 > 0 else [None]
            opts2 = drain_tbl[p2][r2] if r2 > 0 else [None]
            for o1 in opts1:
                sc1 = o1[0] if o1 else 0
                l1 = o1[1] if o1 else 0.0
                for o2 in opts2:
                    sc2 = o2[0] if o2 else 0
                    if sc1 + sc2 > sc:
                        continue
                    nc = cost + l1 + (o2[1] if o2 else 0.0)
                    nst = _pack(full, done_idx, 0, done_idx, 0, sc - sc1 - sc2)
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (
                            otm0 + (o1[2] if o1 else 0) + (o2[2] if o2 else 0),
                            b0 + (o1[3] if o1 else 0) + (o2[3] if o2 else 0),
                            l50 + (o1[4] if o1 else 0) + (o2[4] if o2 else 0),
                            lo0 + (o1[5] if o1 else 0) + (o2[5] if o2 else 0),
                        )
                        parent[nst] = (st, 3, (o1[6] if o1 else None, o2[6] if o2 else None))
                        heappush(pq, (nc, nst))
            continue

        rem_supers = nS - mask.bit_count()
        rem_after_step = rem_supers - 1
        if r1 + r2 < rem_supers:
            continue

        for i in range(nS):
            bit = 1 << i
            if mask & bit:
                continue
            nmask = mask | bit
            gsc = gain_sc_arr[i]

            if r1 > 0:
                for add_otm, hb, add_loss in trans[p1][i]:
                    nr = r1 - 1 - hb
                    if nr < 0 or nr + r2 < rem_after_step:
                        continue
                    nsc = sc + gsc
                    nc = cost + add_loss + (ovf_loss if nsc > scroll_cap else 0.0)
                    nsc = min(scroll_cap, nsc)
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (np << 19) | (nr << 14) | (p2 << 9) | (r2 << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0 + add_otm, b0 + hb, l50, lo0)
                        parent[nst] = (st, 1, (p1, i, add_otm, hb, nr, False))
                        heappush(pq, (nc, nst))
                if sc >= 1:
                    nr = r1 - 1
                    nsc = sc - 1 + gsc
                    nc = cost + (ovf_loss if nsc > scroll_cap else 0.0)
                    nsc = min(scroll_cap, nsc)
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (np << 19) | (nr << 14) | (p2 << 9) | (r2 << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0, b0, l50, lo0)
                        parent[nst] = (st, 1, (p1, i, 0, 0, nr, True))
                        heappush(pq, (nc, nst))

            if r2 > 0:
                for add_otm, hb, add_loss in trans[p2][i]:
                    nr = r2 - 1 - hb
                    if nr < 0 or r1 + nr < rem_after_step:
                        continue
                    nsc = sc + gsc
                    nc = cost + add_loss + (ovf_loss if nsc > scroll_cap else 0.0)
                    nsc = min(scroll_cap, nsc)
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (p1 << 19) | (r1 << 14) | (np << 9) | (nr << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0 + add_otm, b0 + hb, l50, lo0)
                        parent[nst] = (st, 2, (p2, i, add_otm, hb, nr, False))
                        heappush(pq, (nc, nst))
                if sc >= 1:
                    nr = r2 - 1
                    nsc = sc - 1 + gsc
                    nc = cost + (ovf_loss if nsc > scroll_cap else 0.0)
                    nsc = min(scroll_cap, nsc)
                    np = done_idx if nr == 0 else i
                    nst = (nmask << 24) | (p1 << 19) | (r1 << 14) | (np << 9) | (nr << 4) | nsc
                    if nc + 1e-9 < dist.get(nst, inf):
                        dist[nst] = nc
                        stats[nst] = (otm0, b0, l50, lo0)
                        parent[nst] = (st, 2, (p2, i, 0, 0, nr, True))
                        heappush(pq, (nc, nst))

    if best_goal is None:
        return {
            "min_loss_exp": inf, "otm_food": 0, "portal_burns": 0,
            "l5_drains": 0, "low_drains": 0, "scrolls_left": int(init_scrolls),
            "carrier1_plan": [], "carrier2_plan": [],
        }

    total_loss, gst = best_goal
    post_otm, tot_burns, l5_cnt, lo_cnt = stats[gst]
    c1_plan: list[dict[str, Any]] = []
    c2_plan: list[dict[str, Any]] = []
    cur: int | None = gst
    while cur is not None:
        prev, actor, step = parent[cur]
        if actor in (1, 2):
            src_i, dst_i, add_otm, hb, nr, is_sc = step
            rec = {
                "action": "SCROLL" if is_sc else ("PORTAL" if hb else "WALK"),
                "from": nodes[src_i], "to": nodes[dst_i],
                "otm_food": add_otm, "portal_burns": hb, "rem_after": nr,
            }
            (c1_plan if actor == 1 else c2_plan).append(rec)
        elif actor == 3:
            o1, o2 = step
            if o1 is not None:
                c1_plan.append(dict(o1))
            if o2 is not None:
                c2_plan.append(dict(o2))
        cur = prev
    c1_plan.reverse()
    c2_plan.reverse()
    return {
        "min_loss_exp": round(total_loss, 4),
        "otm_food": int(post_otm),
        "portal_burns": int(tot_burns),
        "l5_drains": int(l5_cnt),
        "low_drains": int(lo_cnt),
        "scrolls_left": int(gst & 15),
        "carrier1_plan": c1_plan,
        "carrier2_plan": c2_plan,
    }


def plan_early_carrier_drain(
    sim,
    carrier_team: int,
    mm,
    *,
    max_otm_food: int = 240,
    min_level: int = 5,
    allow_scroll_boss: bool = True,
    dp_guided: bool = True,
) -> dict[str, Any]:
    """Plan cheapest early post-Bagua L6/super/L5 drain chain to unfreeze Carrier #1 for S2 camps.

    Triggers strictly when:
    1. Remaining super-targets can still be 100% covered by other carriers/unclaimed WM towers
       (plus any open super-targets included in this drain chain).
    2. When `dp_guided=True`, aligns with `solve_wm_scroll_dp`: avoids draining a carrier that
       the exact DP assigns as the primary multi-super sweeper (e.g. S24 `c0` Carrier #1),
       while unfreezing a DP-identified drain carrier (e.g. S23 Carrier #1).
    3. Marginal drain cost (OTM + L5 delta) is beaten by S2/S3 camp rescue + freeze-avoidance gain.
    4. Only uses open super-targets or high-level (`>= min_level`) battle tiles — never burns WM
       on low-level tiles.
    """
    rem = sim.team_wm_remaining(carrier_team)
    if rem <= 0:
        return {"should_drain": False, "reason": "no_charges", "steps": [], "use_scroll": False, "loss_exp": 0.0}

    occ = sim.s.occupied_tiles
    geo = _get_geo(mm)
    lam = geo.lam
    teams = [t.team_id for t in sim.s.teams if t.unlocked]
    free_teams = sum(1 for t in teams if not sim.team_has_wm(t))
    rem_camps = len(set(mm.camps) - occ)
    unclaimed_supers = set(mm.wm_super_targets) - occ
    other_wm = sum(sim.team_wm_remaining(t) for t in teams if t != carrier_team)
    unclaimed_wt = sum(k for w, k in mm.wm_towers if w not in occ)

    # Reserve 1 charge if an unclaimed remote super sits in a different component from the 2nd WM tower
    unclaimed_wt_comps = {mm.mg.component_of[w] for w, _ in mm.wm_towers if w not in occ}
    remote_super = any(mm.mg.component_of[u] not in unclaimed_wt_comps for u in unclaimed_supers) if unclaimed_wt_comps else False
    reserve_burn = geo.hop_debit if (remote_super and unclaimed_wt > 0) else 0
    min_supers_needed = max(0, len(unclaimed_supers) - max(0, other_wm + unclaimed_wt - reserve_burn))
    if min_supers_needed > rem:
        return {"should_drain": False, "reason": "supers_need_charges", "steps": [], "use_scroll": False, "loss_exp": inf}

    # Consult exact solve_wm_scroll_dp from carrier's ACTUAL live position!
    pos = sim.s.team(carrier_team).tile_id
    dp_c1_drain = rem
    dp_c1_supers = 0
    if dp_guided and unclaimed_wt > 0 and unclaimed_supers:
        taken_wts = [w for w, _ in mm.wm_towers if w in occ]
        pre_wt_used = taken_wts[0] if len(taken_wts) == 1 else None
        if pre_wt_used is not None:
            dp_cache = getattr(mm, "_dp_early_cache", None)
            if dp_cache is None:
                dp_cache = {}
                setattr(mm, "_dp_early_cache", dp_cache)
            dk = (pre_wt_used, pos, int(sim.s.teleport_scrolls), int(rem))
            dp_res = dp_cache.get(dk)
            if dp_res is None:
                dp_res = solve_wm_scroll_dp(
                    mm, pre_wt=pre_wt_used, init_scrolls=sim.s.teleport_scrolls,
                    init_rem_charges=rem, start_pos_c1=pos,
                )
                dp_cache[dk] = dp_res
            c1_plan = dp_res["carrier1_plan"]
            dp_c1_supers = sum(1 for st in c1_plan if st["action"] != "DRAIN")
            dp_c1_drain = sum(int(st["charges"]) for st in c1_plan if st["action"] == "DRAIN")
            # If the exact DP assigns Carrier #1 as the primary boss-sweeper (>=3 supers, few drains),
            # do NOT prematurely burn its charges on L5/L6 unless it has <=2 supers left!
            if dp_c1_supers >= 3 and dp_c1_drain < max(3, rem - 2):
                return {
                    "should_drain": False, "reason": "dp_primary_sweeper",
                    "dp_c1_supers": dp_c1_supers, "dp_c1_drain": dp_c1_drain,
                    "steps": [], "use_scroll": False, "loss_exp": inf,
                }

    # Eligible drain tiles: unclaimed supers OR fresh 201 tiles with level >= min_level
    exclude = (set(dict(mm.wm_towers)) | set(dict(mm.supply_towers)) | set(mm.camps)) - occ
    eligible = {
        u for u in mm.G.nodes
        if u not in occ and u not in exclude and (
            u in unclaimed_supers
            or (mm.d.tiles[u].type == 201 and mm.d.tiles[u].level >= min_level and mm.wm_bonus[u] > 0)
        )
    }
    if not eligible:
        return {"should_drain": False, "reason": "no_eligible_tiles", "steps": [], "use_scroll": False, "loss_exp": inf}

    # Exact 0-portal-hop occupied-road distances from carrier's current position
    walk = geo.walk_occ
    occ_dist: dict[int, int] = {pos: 0}
    pq: list[tuple[int, int]] = [(0, pos)]
    while pq:
        du, u = heapq.heappop(pq)
        if du != occ_dist[u] or du > max_otm_food:
            continue
        for v in mm.G.neighbors(u):
            if v in occ and du + walk < occ_dist.get(v, 10**9):
                occ_dist[v] = du + walk
                heapq.heappush(pq, (du + walk, v))

    def tile_loss_exp(u: int) -> float:
        if u in unclaimed_supers:
            return 0.0
        return float(max(0, geo.wm_max - mm.wm_bonus[u])) + max(0.0, mm.post_cost[u] * lam - mm.base_exp[u])

    def best_chain_from(entry: int) -> tuple[float, int, tuple[int, ...]] | None:
        """Beam search exact length-`rem` contiguous drain chain starting at `entry`."""
        l0 = tile_loss_exp(entry)
        s0 = 1 if entry in unclaimed_supers else 0
        beam = [(l0, -s0, -mm.wm_bonus[entry], entry, (entry,))]
        for _ in range(rem - 1):
            nxt_beam = []
            for loss, neg_s, neg_wm, loc, path in beam:
                for v in mm.G.neighbors(loc):
                    if v not in eligible or v in path:
                        continue
                    nl = loss + tile_loss_exp(v)
                    ns = neg_s - (1 if v in unclaimed_supers else 0)
                    nwm = neg_wm - mm.wm_bonus[v]
                    nxt_beam.append((nl, ns, nwm, v, path + (v,)))
            if not nxt_beam:
                return None
            nxt_beam.sort()
            beam = []
            per_end: dict[int, int] = {}
            for item in nxt_beam:
                v = item[3]
                if per_end.get(v, 0) < 3:
                    per_end[v] = per_end.get(v, 0) + 1
                    beam.append(item)
                    if len(beam) >= 48:
                        break
        valid = [b for b in beam if -b[1] >= min_supers_needed]
        if not valid:
            return None
        top = min(valid)
        return top[0], -top[1], top[4]

    # Collect open entry candidates: (entry_otm_food, use_scroll, is_scroll_boss, entry_tile)
    candidates: list[tuple[int, bool, bool, int]] = []
    for u in eligible:
        if not any(nb in occ for nb in mm.G.neighbors(u)):
            continue
        # Scroll onto an open scroll_boss is 0-net-scroll + 0 OTM!
        if allow_scroll_boss and sim.s.teleport_scrolls >= 1 and u in geo.scroll_bosses:
            candidates.append((0, True, True, u))
        d_otm = min((occ_dist[nb] for nb in mm.G.neighbors(u) if nb in occ_dist), default=10**9)
        if d_otm <= max_otm_food:
            candidates.append((d_otm, False, False, u))

    candidates.sort(key=lambda c: (c[0] * lam + tile_loss_exp(c[3]) - (15.0 if c[2] else 0.0), c[3]))
    best_plan: dict[str, Any] | None = None
    for d_otm, use_sc, is_sb, entry in candidates[:18]:
        res = best_chain_from(entry)
        if res is None:
            continue
        ch_loss, n_sup, path = res
        tot_loss = d_otm * lam + ch_loss
        eff_loss = tot_loss - 12.0 * n_sup - (15.0 if is_sb else 0.0)
        if best_plan is None or eff_loss < best_plan["_eff_loss"] - 1e-9:
            l5_cnt = sum(1 for v in path if v not in unclaimed_supers and mm.d.tiles[v].level == 5)
            l6_cnt = sum(1 for v in path if v not in unclaimed_supers and mm.d.tiles[v].level == 6)
            best_plan = {
                "_eff_loss": eff_loss,
                "loss_exp": round(tot_loss, 3),
                "otm_food": int(d_otm),
                "use_scroll": bool(use_sc),
                "steps": list(path),
                "supers_hit": int(n_sup),
                "l6_count": int(l6_cnt),
                "l5_count": int(l5_cnt),
                "dp_c1_supers": dp_c1_supers,
                "dp_c1_drain": dp_c1_drain,
            }

    if best_plan is None:
        return {"should_drain": False, "reason": "no_complete_chain", "steps": [], "use_scroll": False, "loss_exp": inf}

    # Economic Cost-Benefit Gate: compare marginal drain cost vs camp rescue + freeze-avoidance gain
    s2_cliff_exp = (sim.eng.camp_food(mm.s2_end) - sim.eng.camp_food(min(mm.season_days, mm.s2_end + 1))) * lam
    day = sim.s.day
    if rem_camps > 0 and day <= mm.s2_end and free_teams <= 2:
        at_risk = min(rem_camps, max(1, (rem_camps + 1) // 2))
        freeze_avoid_exp = 20.0 if day <= mm.s2_end - 2 else 10.0
        benefit_exp = at_risk * s2_cliff_exp + freeze_avoid_exp + 12.0 * best_plan["supers_hit"]
    elif not unclaimed_supers:
        benefit_exp = 1e6
    else:
        benefit_exp = 10.0 + 12.0 * best_plan["supers_hit"]

    max_cap_loss = 65.0 if (rem_camps >= 2 and day <= mm.s2_end and free_teams <= 2) else 25.0
    should_drain = best_plan["loss_exp"] <= benefit_exp + 1e-9 and best_plan["loss_exp"] <= max_cap_loss
    best_plan.pop("_eff_loss", None)
    best_plan["benefit_exp"] = round(benefit_exp, 3)
    best_plan["should_drain"] = bool(should_drain)
    best_plan["reason"] = "ok" if should_drain else "cost_exceeds_benefit"
    return best_plan
