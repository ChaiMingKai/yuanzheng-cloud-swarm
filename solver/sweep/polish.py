"""Map-Agnostic Stage-3 Low-OTM Sweep & Ear Polisher.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Reuses the proven `solver.sweep` Stage-3 building blocks (`factor_paths`,
`metric_trails`, `smooth_trails`, `improve_regions`, `splice_regions`, `refit_sweep`,
`balance_budget`, `trade_ears`, `replay_ordered`, `polish`) while fixing three
structural Stage-3 leaks:
  1. Activates cross-crew free-pairing regional MILP splicing (`splice_regions`),
     which `solver.continuous.finish` never invoked, eliminating cross-team OTM hops.
  2. Sweeps lower & higher corridor bridge tolls (e.g., `toll=0.8..4.0`) and gives
     positive-surplus non-mandatory tiles (such as ruin tablets with `ev_ratio > lam`)
     exact unclamped economic priority inside `factor_paths` and ear exchanges.
  3. Runs a dedicated 0-OTM Positive-Surplus Ear & Open-End MILP exchange pass on
     realized trails (`_v11_surplus_ear_exchange`) plus multi-depth `trade_ears`
     and multi-checkpoint suffix rebuilds (`suffix`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.sweep.budget import trade_ears
from solver.sweep.corridors import smooth_trails
from solver.macro.dispatch import replay_prefix
from solver.sweep.factor import factor_paths
from solver.sweep.global_milp import (
    coverage,
    mandatory_coverage_ok,
    mandatory_missing,
    ornament_coverage,
    remaining_food,
    select_polygon,
)
from solver.sweep.metric import metric_trails
from solver.sweep.region import improve_regions
from solver.sweep.replay import polish
from solver.sweep.euler import _distances
from solver.sweep.splice import splice_regions
from solver.sweep.stitch import balance_budget, projected_cost, redundant_portals, replay_ordered
from solver.sweep.sweep_pricing import _guided, realized_trails, refit_sweep as _base_refit_sweep
from solver.macro.wings import high_tiles, net_positive_high_tiles

_POLY_RESERVE = 65 * 100


def _route_rank(sim: SimSession) -> tuple:
    eligible = sim.eng.season_over(sim.s) and sim.s.purchased_exp == sim.mm.purchase_exp
    return (
        eligible,
        sim.pure_exp(),
        coverage(sim)["merchants"]["taken"],
        ornament_coverage(sim)["taken"],
        -sim.s.food,
        -sim.total_otm,
        sim.camp_food_gained,
        sim.wm_gained,
    )


def _v11_surplus_ear_exchange(
    base: SimSession,
    trails: dict[int, list[int]],
    slack: int,
    *,
    seconds: float = 6.0,
    extra_ap: dict[int, int] | None = None,
    max_open_depth: int = 5,
    max_ear_depth: int = 5,
    bonus_merchants: set[int] | None = None,
    price_merchants: bool = False,
) -> tuple[dict[int, list[int]] | None, dict[str, Any]]:
    """Unclamped surplus-aware ear, loop, and open-end exchange MILP.

    Price surplus at its signed marginal value while generating open-end extensions,
    1..3-tile ears along every edge, single/multi-tile interior shortcuts
    removing non-mandatory L2/L3/OTM detours, and tail trims!
    """
    mm = base.mm
    owned = base.s.occupied_tiles
    step = base.eng._bagua_move_occ
    lam = mm.marginal_ev_cutoff
    counts = Counter(v for p in trails.values() for v in p[1:])
    mandatory = high_tiles(mm, occupied=owned) | set(bonus_merchants or ()) | {
        u for u in counts if mm.d.tiles[u].type in (301, 304, 305, 306)
    }
    if price_merchants:
        mandatory.difference_update(mm.merchants)
    fresh = {
        v for v in mm.G
        if v not in owned and not counts[v] and mm.base_exp[v] > 0
    }
    max_buffs = int(mm.d.buffs["max_buffs_per_team"])
    team_trials = {
        t: Counter(u for u in p[1:] if u not in owned and mm.d.tiles[u].type == 203)
        for t, p in trails.items()
    }
    trial_room = {
        t: max_buffs - len(base.s.team(t).buff_ids) - len(team_trials[t])
        for t in trails
    }

    choices: list[tuple[int, int, int, tuple[int, ...], int, int, int, int, int]] = []
    slots: dict[tuple[int, int], list[int]] = defaultdict(list)
    tiles: dict[int, list[int]] = defaultdict(list)
    seen_offers: set[tuple[int, int, int, tuple[int, ...]]] = set()

    def offer(t: int, i: int, j: int, original: tuple[int, ...], extra: tuple[int, ...]) -> None:
        okey = (t, i, j, extra)
        if okey in seen_offers:
            return
        seen_offers.add(okey)
        delta = Counter(extra)
        delta.subtract(original)
        delta = {u: n for u, n in delta.items() if n}
        if not delta:
            return
        food = xp = repeat = ap = d_tr = 0
        for u, n in delta.items():
            before = counts[u]
            first = int(u not in owned) * (int(before + n > 0) - int(before > 0))
            if first < 0 and u in mandatory:
                return
            food += first * mm.post_cost[u] + (n - first) * step
            xp += first * mm.base_exp[u]
            repeat += n - first
            ap += first * int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)
            if u not in owned and mm.d.tiles[u].type == 203:
                bt = team_trials[t][u]
                d_tr += int(bt + n > 0) - int(bt > 0)
        if food >= 0 and xp <= 0:
            return
        if d_tr > trial_room[t]:
            return
        k = len(choices)
        choices.append((t, i, j, extra, food, xp, repeat, ap, d_tr))
        for e in range(i, j):
            slots[(t, e)].append(k)
        for u in delta:
            tiles[u].append(k)

    def _tile_regret(v: int) -> float:
        # Unclamped: positive-surplus tiles (ev_ratio > lam) get NEGATIVE regret!
        return float(mm.post_cost[v]) - float(mm.base_exp[v]) / lam

    for t, p in trails.items():
        n = len(p)
        # 1. Open-end extensions from p[-1] (0-OTM pure additions of surplus/L3 tiles)
        if n >= 1:
            end_u = p[-1]
            layer: list[tuple[float, int, tuple[int, ...]]] = [(0.0, end_u, ())]
            for depth in range(1, max_open_depth + 1):
                nxt: list[tuple[float, int, tuple[int, ...]]] = []
                for reg, u, walk in layer:
                    for v in mm.G[u]:
                        if v not in fresh or v in walk:
                            continue
                        nreg = reg + _tile_regret(v)
                        if nreg > 18.0:
                            continue
                        nxt.append((nreg, v, walk + (v,)))
                nxt.sort(key=lambda x: (x[0], -len(x[2]), x[1]))
                for _, _, walk in nxt[:10]:
                    offer(t, n - 1, n, (), walk)
                layer = []
                used_v: set[int] = set()
                for item in nxt:
                    if item[1] not in used_v and len(layer) < 16:
                        layer.append(item)
                        used_v.add(item[1])
                if not layer:
                    break

        # 2. Open-end tail trims (drop non-mandatory trailing low-yield/OTM suffix!)
        for trim_len in range(1, min(20, n)):
            i = n - 1 - trim_len
            tail = tuple(p[i + 1 : n])
            if any(u in mandatory and counts[u] <= tail.count(u) for u in tail):
                break
            if any(mm.portals.get(a) == b for a, b in zip(p[i : n - 1], p[i + 1 : n])):
                break
            offer(t, i, n, tail, ())

        # 2b. Open-end bonus merchant excursions (reach excluded 302 merchants at ZERO return OTM!)
        if bonus_merchants and n >= 1:
            import heapq
            from math import inf
            # Search from last up-to-6 trail points (trimming any non-mandatory tail after `i`!)
            for trim_len in range(0, min(6, n)):
                i = n - 1 - trim_len
                tail = tuple(p[i + 1 : n])
                if tail and any(u in mandatory and counts[u] <= tail.count(u) for u in tail):
                    break
                if tail and any(mm.portals.get(a) == b for a, b in zip(p[i : n - 1], p[i + 1 : n])):
                    break
                src_u = p[i]
                # Fast Dijkstra up to 55f drag/OTM to any uncaptured bonus merchant!
                dist_m: dict[int, float] = {src_u: 0.0}
                par_m: dict[int, int | None] = {src_u: None}
                pq_m: list[tuple[float, int]] = [(0.0, src_u)]
                found_m: set[int] = set()
                while pq_m:
                    dm, u = heapq.heappop(pq_m)
                    if dm > dist_m[u] + 1e-9 or dm > 58.0:
                        continue
                    if u in bonus_merchants and u in fresh and u not in found_m:
                        found_m.add(u)
                        walk_m: list[int] = []
                        cur_m: int | None = u
                        while cur_m is not None and cur_m != src_u:
                            walk_m.append(cur_m)
                            cur_m = par_m[cur_m]
                        walk_m.reverse()
                        if walk_m:
                            offer(t, i, n, tail, tuple(walk_m))
                        continue
                    for v in mm.G[u]:
                        if v in owned or counts[v] > tail.count(v):
                            w = float(step)
                        else:
                            w = max(0.05, _tile_regret(v) + 0.1)
                        nd = dm + w
                        if nd + 1e-9 < dist_m.get(v, inf) and nd <= 58.0:
                            dist_m[v] = nd
                            par_m[v] = u
                            heapq.heappush(pq_m, (nd, v))

        # 3. Edge insertions (1..max_ear_depth fresh zero-OTM ears, prioritizing surplus tiles!)
        for i in range(n - 1):
            a, b = p[i], p[i + 1]
            if mm.portals.get(a) == b:
                continue
            na = set(mm.G[a])
            nb = set(mm.G[b])
            for v in na & nb & fresh:
                offer(t, i, i + 1, (), (v,))
            # BFS up to max_ear_depth preferring negative/zero regret tiles
            elayer: list[tuple[float, int, tuple[int, ...]]] = [(0.0, a, ())]
            for sz in range(1, max_ear_depth + 1):
                enxt: list[tuple[float, int, tuple[int, ...]]] = []
                for reg, u, walk in elayer:
                    for v in mm.G[u]:
                        if v not in fresh or v in walk:
                            continue
                        nreg = reg + _tile_regret(v)
                        if nreg > 16.0:
                            continue
                        enxt.append((nreg, v, walk + (v,)))
                enxt.sort(key=lambda x: (x[0], x[1]))
                closed = [(reg, walk) for reg, v, walk in enxt if v in nb]
                for _, walk in closed[:4]:
                    offer(t, i, i + 1, (), walk)
                if sz >= 2:
                    loops = [(reg + step, walk + (a,)) for reg, v, walk in enxt if v in na]
                    for _, walk in sorted(loops)[:2]:
                        offer(t, i, i + 1, (), walk)
                elayer = []
                seen_v: set[int] = set()
                for item in enxt:
                    if item[1] not in seen_v and len(elayer) < 12:
                        elayer.append(item)
                        seen_v.add(item[1])
                if not elayer:
                    break

            # 4. Short interior replacements & removals (1..9 tiles without losing mandatory)
            for j in range(i + 2, min(n, i + 11)):
                interior = tuple(p[i + 1 : j])
                if any(u in mandatory and counts[u] <= interior.count(u) for u in interior):
                    break
                if any(mm.portals.get(u) == v for u, v in zip(p[i:j], p[i + 1 : j + 1])):
                    break
                c = p[j]
                nc = set(mm.G[c])
                if c in na:
                    offer(t, i, j, interior, ())
                for v in na & nc & fresh:
                    offer(t, i, j, interior, (v,))
                for v in na & fresh:
                    for w in set(mm.G[v]) & nc & fresh:
                        if _tile_regret(v) + _tile_regret(w) <= 12.0:
                            offer(t, i, j, interior, (v, w))
                # Occupied shortcut replacing expensive fresh L2/L1 interior
                for v in (na & nc) - set(interior):
                    if v in owned or counts[v] > interior.count(v):
                        offer(t, i, j, interior, (v,))

    # Also offer closed 2-way fresh ears AND occupied-return out-and-back ears to nearby bonus merchants!
    if bonus_merchants:
        import heapq
        from math import inf
        for m in sorted(bonus_merchants):
            if m not in fresh:
                continue
            d_m = mm.bfs_dist(m, use_tp=False)
            reach = 1 + int(max(0., -_tile_regret(m)) / max(1, step))
            best_hooks: list[tuple[int, int, int]] = []
            for t, p in trails.items():
                for i in range(len(p) - 1):
                    if d_m.get(p[i], 99) <= reach and d_m.get(p[i + 1], 99) <= reach and mm.portals.get(p[i]) != p[i + 1]:
                        best_hooks.append((d_m[p[i]] + d_m[p[i + 1]], t, i))
            best_hooks.sort()
            # Helper: shortest fresh drag path
            def _sp_fresh(src: int, dst: int, ban: set[int]) -> list[int]:
                dist = {src: 0.0}
                par: dict[int, int | None] = {src: None}
                pq = [(0.0, src)]
                while pq:
                    dd, uu = heapq.heappop(pq)
                    if dd > dist[uu] + 1e-9 or dd > 50.0:
                        continue
                    if uu == dst:
                        out = []
                        cc: int | None = dst
                        while cc is not None and cc != src:
                            out.append(cc)
                            cc = par[cc]
                        out.reverse()
                        return out
                    for vv in mm.G[uu]:
                        if vv != dst and (vv in ban or vv not in fresh):
                            continue
                        ww = 0.0 if vv == dst else max(0.05, _tile_regret(vv) + 0.1)
                        nd = dd + ww
                        if nd + 1e-9 < dist.get(vv, inf) and nd <= 50.0:
                            dist[vv] = nd
                            par[vv] = uu
                            heapq.heappush(pq, (nd, vv))
                return []

            for _, t, i in best_hooks[:4]:
                a, b = trails[t][i], trails[t][i + 1]
                p1 = _sp_fresh(a, m, set())
                if not p1:
                    continue
                # 1) Out-and-back occupied-return spur: a -> p1 (ending at m) -> walk back to a -> b!
                #    Only needs 1-way fresh drag + (len(p1)-1)*step return OTM!
                back_to_a = list(reversed(p1[:-1])) + [a]
                offer(t, i, i + 1, (), tuple(p1 + back_to_a))
                # 2) Pure fresh loop: a -> p1 -> p2 -> b
                p2 = _sp_fresh(m, b, set(p1[:-1]))
                if p2 and len(p2) >= 2:
                    offer(t, i, i + 1, (), tuple(p1 + p2[:-1]))
            # 3) Open-end 1-way spur from any team's trail end if close enough
            for t, p in trails.items():
                if not p:
                    continue
                if d_m.get(p[-1], 99) <= reach:
                    p1 = _sp_fresh(p[-1], m, set())
                    if p1:
                        offer(t, len(p) - 1, len(p), (), tuple(p1))

    if not choices:
        return None, {}

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    lb: list[float] = []
    ub: list[float] = []

    def add_c(terms: list[tuple[int, float]], lower: float, upper: float) -> None:
        r = len(lb)
        for col, coef in terms:
            rows.append(r)
            cols.append(col)
            data.append(coef)
        lb.append(lower)
        ub.append(upper)

    for grp in (*slots.values(), *tiles.values()):
        if len(grp) > 1:
            add_c([(i, 1.0) for i in grp], 0.0, 1.0)
    add_c([(i, float(e[4])) for i, e in enumerate(choices)], -np.inf, float(slack))
    if extra_ap is not None:
        for team, room in extra_ap.items():
            terms = [(i, float(e[7])) for i, e in enumerate(choices) if e[0] == team and e[7]]
            if terms:
                add_c(terms, -np.inf, float(room))
    for team, room in trial_room.items():
        terms = [(i, float(e[8])) for i, e in enumerate(choices) if e[0] == team and e[8]]
        if terms:
            add_c(terms, -np.inf, float(max(0, room)))

    obj = np.array([-v[5] + 0.00004 * v[4] + 0.001 * v[6] for v in choices], dtype=float)
    A = coo_matrix((data, (rows, cols)), shape=(len(lb), len(obj))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
        fit = milp(
            obj,
            integrality=np.ones(len(obj), dtype=np.uint8),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(A, lb, ub),
            options={"threads": 1, "time_limit": float(seconds), "mip_rel_gap": 0.0},
        )
    if fit.x is None:
        return None, {}
    selected = [choices[i] for i in np.flatnonzero(fit.x > 0.5)]
    if not selected:
        return None, {}
    new_trails = {t: list(p) for t, p in trails.items()}
    for t, i, j, extra, *_ in sorted(selected, key=lambda v: -v[1]):
        new_trails[t][i + 1 : j] = list(extra)
    return new_trails, {
        "options": len(choices),
        "selected": len(selected),
        "net_food": sum(v[4] for v in selected),
        "net_exp": sum(v[5] for v in selected),
        "status": int(fit.status),
    }


def _open_end_bonus_merchants(
    base: SimSession,
    existing_targets: set[int],
    *,
    min_net_food_gain: float = 14.0,
) -> set[int]:
    """Map-agnostic discovery of up to K (number of unlocked teams) excluded 302 merchants
    that are strictly net-positive as OPEN TRAIL ENDS (zero return OTM!).

    `net_positive_high_tiles` requires `surplus > entry_drag + return_cost`, which drops
    inner-ring merchants (e.g. 3 steps into L1/L2) that fail the round-trip test yet yield
    `+15..+30f` (+5..+10 EXP each) when placed at an open route end!
    """
    mm = base.mm
    occ = base.s.occupied_tiles
    lam = mm.marginal_ev_cutoff
    if lam <= 0:
        return set()
    n_teams = sum(1 for t in base.s.teams if t.unlocked)
    if n_teams <= 0:
        return set()

    # Anchor set: ONLY zero-drag tiles in the connected reach of `occ | existing_targets`
    # (never let isolated 303 tablets deep inside the L1 starter forest seed 0-cost anchors!).
    from collections import deque
    zero_fresh = {
        u for u in mm.G
        if u not in occ and mm.ev_ratio[u] >= lam - 1e-6 and mm.d.tiles[u].type in (201, 303, 203)
    }
    zero_set = set(occ) | set(existing_targets)
    dq = deque(zero_set)
    while dq:
        u = dq.popleft()
        for v in mm.G[u]:
            if v in zero_fresh and v not in zero_set:
                zero_set.add(v)
                dq.append(v)
    import heapq
    from math import inf
    dist_d: dict[int, float] = {u: 0.0 for u in zero_set}
    pq: list[tuple[float, int]] = []
    for u in zero_set:
        if any(v not in zero_set for v in mm.G[u]):
            pq.append((0.0, u))
    heapq.heapify(pq)
    while pq:
        du, u = heapq.heappop(pq)
        if du > dist_d[u] + 1e-9 or du > 60.0:
            continue
        add_d = 0.0 if u in zero_set else max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
        for v in mm.G[u]:
            if v in zero_set:
                continue
            nd = du + add_d
            if nd + 1e-9 < dist_d.get(v, inf):
                dist_d[v] = nd
                heapq.heappush(pq, (nd, v))

    cands: list[tuple[float, int]] = []
    for m in mm.merchants:
        if m in occ or m in existing_targets:
            continue
        if mm.ev_ratio[m] <= lam + 1e-7:
            continue
        surp = mm.base_exp[m] / lam - mm.post_cost[m]
        ed = dist_d.get(m, inf)
        net = surp - ed
        if net >= min_net_food_gain:
            cands.append((net, m))
    cands.sort(key=lambda x: (-x[0], x[1]))
    return {m for _, m in cands[:n_teams]}


def _attach_open_end_bonus_merchants(
    base: SimSession,
    trails: dict[int, list[int]],
    bonus_merchants: set[int],
) -> dict[int, list[int]]:
    """Map-agnostic post-refit open-end attachment of excluded net-positive open-end 302 merchants.

    Checks whether any bonus merchant `m` not yet in `trails` can be appended to the open end
    of a team's trail with strictly positive food-equivalent net value (`surplus > path_drag + otm`)!
    """
    if not bonus_merchants:
        return trails
    mm = base.mm
    owned = base.s.occupied_tiles
    lam = mm.marginal_ev_cutoff
    step = float(base.eng._bagua_move_occ)
    import heapq
    from math import inf

    new_trails = {t: list(p) for t, p in trails.items()}
    covered = set(owned) | {u for p in new_trails.values() for u in p}
    used_teams: set[int] = set()

    for m in sorted(bonus_merchants):
        if m in covered:
            continue
        surp = mm.base_exp[m] / lam - mm.post_cost[m]
        best_att = None
        for t, p in new_trails.items():
            if t in used_teams or not p:
                continue
            end_u = p[-1]
            # Shortest drag+OTM path from end_u to m (using portals if free!)
            dist: dict[int, float] = {end_u: 0.0}
            par: dict[int, int | None] = {end_u: None}
            pq: list[tuple[float, int]] = [(0.0, end_u)]
            while pq:
                dd, uu = heapq.heappop(pq)
                if dd > dist[uu] + 1e-9 or dd >= surp - 6.0:
                    continue
                if uu == m:
                    walk: list[int] = []
                    cc: int | None = m
                    while cc is not None and cc != end_u:
                        walk.append(cc)
                        cc = par[cc]
                    walk.reverse()
                    net = surp - dd
                    if best_att is None or net > best_att[0]:
                        best_att = (net, t, walk)
                    break
                for vv in mm.G[uu]:
                    if vv == m:
                        ww = 0.0
                    elif vv in covered:
                        ww = step
                    else:
                        ww = max(0.0, mm.post_cost[vv] - mm.base_exp[vv] / lam) + 0.05
                    nd = dd + ww
                    if nd + 1e-9 < dist.get(vv, inf) and nd < surp - 6.0:
                        dist[vv] = nd
                        par[vv] = uu
                        heapq.heappush(pq, (nd, vv))
                pb = mm.portals.get(uu)
                if pb is not None and uu in covered and pb in covered:
                    nd = dd + 0.05
                    if nd + 1e-9 < dist.get(pb, inf) and nd < surp - 6.0:
                        dist[pb] = nd
                        par[pb] = uu
                        heapq.heappush(pq, (nd, pb))
        if best_att is not None:
            _, t_win, walk = best_att
            new_trails[t_win].extend(walk)
            covered.update(walk)
            used_teams.add(t_win)
    return new_trails


def refit_sweep(
    sim: SimSession,
    trails: dict[int, list[int]],
    seed: int,
    rounds: int = 2,
    *,
    extra_mandatory: set[int] | None = None,
    pin_extra_to_open_ends: bool = True,
) -> dict[int, list[int]]:
    """Map-agnostic upgrade of `refit_sweep` that protects `extra_mandatory` (open-end bonus
    302 merchants!) inside `_guided` + `_open_end_polish` using an asymmetric sink penalty so
    bonus merchants land strictly at open trail ends (0 exit OTM, zero 2-way L1/L2 bridge)!"""
    if not extra_mandatory:
        return _base_refit_sweep(sim, trails, seed, rounds)
    mm = sim.mm
    occ = sim.s.occupied_tiles
    extra_set = set(extra_mandatory) - occ
    if not extra_set:
        return _base_refit_sweep(sim, trails, seed, rounds)
    mandatory = (high_tiles(mm, occupied=occ) | extra_set) - occ
    nodes = sorted(mm.G)
    ix = {u: i for i, u in enumerate(nodes)}
    teams = sorted(trails)

    def objective(paths: dict[int, list[int]]) -> float:
        fresh = {v for p in paths.values() for v in p} - occ
        paid = projected_cost(sim, paths)
        budget = remaining_food(sim)
        return paid - sum(mm.base_exp[v] for v in fresh) / mm.marginal_ev_cutoff + max(0, paid - budget) * 0.65

    best = trails
    value = objective(best)
    universe = sorted(mandatory)
    if len(universe) < 4:
        return best
    compact = {u: i for i, u in enumerate(universe)}
    sites = universe + [sim.s.team(t).tile_id for t in teams]
    origin = np.arange(len(universe), len(sites), dtype=np.int64)
    ends = np.full(len(teams), len(sites), dtype=np.int64)
    ap = np.array([int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0) for u in sites], dtype=np.int64)
    capacity = np.array(
        [
            sim.team_ap_avail(t) + (mm.season_days - sim.s.day) * mm.d.season["daily_action_recovery"]
            for t in teams
        ],
        dtype=np.float64,
    )
    tot_fresh = max(len(mandatory), sum(len(set(p) - occ) for p in best.values()))
    capacity = (capacity * len(mandatory) / tot_fresh).astype(np.int64)
    selected = np.array([ix[u] for u in sites], dtype=np.int64)
    rng = np.random.default_rng(seed)
    base_req = high_tiles(mm, occupied=occ) - occ

    for epoch in range(rounds):
        counts = Counter(u for p in best.values() for u in p[1:])
        walk = sim.eng._bagua_move_occ
        fees = []
        for u in nodes:
            if u in occ or u in mandatory:
                fees.append(walk)
            else:
                activation = (
                    max(0.0, mm.post_cost[u] - mm.base_exp[u] / mm.marginal_ev_cutoff)
                    + (1.8 + epoch) * mm.post_cost[u] / 140.0
                )
                fees.append(max(0.1, walk + (activation - walk) / max(1, counts[u])))
        fee = np.array(fees, dtype=float)
        distances, prev = _distances(mm, nodes, ix, fee)
        d = np.maximum(0.0, distances[np.ix_(selected, selected)] - fee[selected][None, :])
        cost = np.zeros((len(sites) + 1, len(sites) + 1), dtype=float)
        cost[:-1, :-1] = (d + d.T) * 0.5
        if pin_extra_to_open_ends:
            # Asymmetric open-end sink penalty: leaving an open-end bonus merchant for another tile
            # pays +500, while ending a team's route at that merchant pays 0!
            for m in extra_set:
                mi = compact[m]
                cost[mi, :-1] += 500.0
                cost[mi, -1] = 0.0
        within = cost[: len(universe), : len(universe)].copy()
        within += rng.uniform(0.0, 0.03, within.shape)
        np.fill_diagonal(within, np.inf)
        near = np.argsort(within, axis=1)[:, : min(24, len(universe) - 1)]

        # Build per-team initial orders; place each extra_mandatory at a distinct team's open end!
        per_t: list[list[int]] = [[] for _ in teams]
        seen: set[int] = set()
        for ti, t in enumerate(teams):
            for u in best[t]:
                if u in mandatory and u not in extra_set and u not in seen:
                    per_t[ti].append(compact[u])
                    seen.add(u)
        if not base_req <= seen:
            return best
        # Assign each extra_mandatory to a distinct non-empty team (preferring nearest team vertex/end)
        used_end_teams: set[int] = set()
        for u in sorted(extra_set):
            ui = compact[u]
            avail_ti = [ti for ti in range(len(teams)) if ti not in used_end_teams and per_t[ti]]
            if not avail_ti:
                avail_ti = [ti for ti in range(len(teams)) if ti not in used_end_teams] or list(range(len(teams)))
            best_ti = min(
                avail_ti,
                key=lambda ti: min((cost[x, ui] for x in per_t[ti]), default=cost[int(origin[ti]), ui]),
            )
            per_t[best_ti].append(ui)
            used_end_teams.add(best_ti)
            seen.add(u)
        order: list[int] = []
        for ti, seq_t in enumerate(per_t):
            order.extend(seq_t)
            if ti + 1 < len(per_t):
                order.append(-1)

        seq = _guided(np.array(order, dtype=np.int64), cost, near, origin, ends, ap, capacity, seed + 127 * epoch)
        new: dict[int, list[int]] = {t: [sim.s.team(t).tile_id] for t in teams}
        crew = 0
        for j in seq:
            if j < 0:
                crew += 1
                continue
            p = new[teams[crew]]
            a, b = ix[p[-1]], ix[universe[j]]
            back = []
            while a != b:
                back.append(nodes[b])
                b = int(prev[a, b])
                if b < 0:
                    raise ValueError("refit_sweep selected an unreachable target")
            p.extend(reversed(back))
        sc = objective(new)
        # Accept on epoch 0 if best didn't yet cover extra_mandatory, or whenever objective improves!
        best_cov = {v for p in best.values() for v in p}
        if sc < value or not (mandatory <= best_cov):
            best, value = new, sc
    return best


def finish_sweep(
    start: SimSession,
    seed: int,
    seconds: float,
    details: dict[str, Any],
    *,
    mode: str = "full",
    toll: float = 2.5,
    price_rounds: int = 2,
    refit_seeds: tuple[int, ...] = (),
    exchanges: int = 3,
    capacity: bool = False,
    suffix: tuple[int, ...] = (25, 15),
    use_splice: bool = True,
    region_attempts: int = 24,
    splice_attempts: int = 24,
    surplus_boost: bool = True,
    include_open_end_merchants: bool = True,
    open_end_min_net_food: float = 14.0,
    price_merchants: bool = False,
    on_candidate=None,
    verbose: bool = False,
) -> tuple[tuple, SimSession, dict[str, Any]]:
    """Map-agnostic v11 Stage-3 sweeper with cross-crew MILP splicing, open-end bonus merchants, & surplus ears."""
    mm = start.mm
    occ0 = start.s.occupied_tiles
    static_mandatory = net_positive_high_tiles(mm)
    targets = net_positive_high_tiles(mm, occupied=occ0) - occ0
    # Drop any non-static-mandatory 302 merchant that was only pulled in via occupied-trunk adjacency
    # if its nearest distance from the remaining Stage-3 targets/team positions exceeds its food surplus!
    step_otm = float(start.eng._bagua_move_occ)
    lam_guard = mm.marginal_ev_cutoff
    if step_otm > 0 and lam_guard > 0:
        core_anchors = (
            {u for u in targets if mm.d.tiles[u].type != 302}
            | {t.tile_id for t in start.s.teams if t.unlocked}
        )
        if core_anchors:
            # Multi-source BFS on G + activated portals from core Stage-3 anchors
            from collections import deque as _deque
            _d_core: dict[int, int] = {u: 0 for u in core_anchors}
            _dq = _deque(core_anchors)
            while _dq:
                _u = _dq.popleft()
                _du = _d_core[_u]
                if _du >= 18:
                    continue
                for _v in mm.G[_u]:
                    if _v not in _d_core:
                        _d_core[_v] = _du + 1
                        _dq.append(_v)
                _pb = mm.portals.get(_u)
                if _pb is not None and _u in occ0 and _pb in occ0 and _pb not in _d_core:
                    _d_core[_pb] = _du
                    _dq.appendleft(_pb)
            drop_isolated_302: set[int] = set()
            for _m in list(targets):
                if mm.d.tiles[_m].type != 302 or _m in static_mandatory:
                    continue
                _surp = mm.base_exp[_m] / lam_guard - mm.post_cost[_m]
                _dc = _d_core.get(_m, 999)
                # Even a 1-way trip along occupied trunk costs >= (_dc - 1) * step_otm;
                # if surrounded by occupied/low tiles and 1-way approach already kills surplus, drop!
                if (_dc - 1) * step_otm >= _surp - 4.0:
                    drop_isolated_302.add(_m)
            if drop_isolated_302:
                targets -= drop_isolated_302
    open_end_bonus: set[int] = set()
    if include_open_end_merchants:
        open_end_bonus = _open_end_bonus_merchants(start, targets, min_net_food_gain=open_end_min_net_food)
        # Let the integer budget price each extra merchant in its actual
        # insertion window, even when far from the current open ends.
        open_end_bonus.update(u for u in mm.merchants if u not in occ0 and u not in targets
                              and mm.ev_ratio[u] > lam_guard)
    # Keep factor_paths & metric_trails strictly on pure `targets` so bonus merchants never
    # force mid-trail 2-way L1/L2 detours! Sink-pinned open-end refit branches run AFTER clean refit.
    graph = mm.G.copy()
    redundant = redundant_portals(mm, occ0)
    graph.add_edges_from(
        (a, b) for a, b in mm.portal_pairs
        if (a in occ0 and b in occ0) or (a not in redundant and b not in redundant)
    )

    lam = mm.marginal_ev_cutoff
    cost: dict[int, float] = {}
    for u in graph:
        if u in occ0:
            cost[u] = -float(start.eng._bagua_move_occ)
        else:
            raw_loss = mm.post_cost[u] - mm.base_exp[u] / lam
            if surplus_boost and raw_loss < -1e-6:
                # Reward positive-surplus non-mandatory tiles (e.g. ruin tablets) as cheap bridges!
                cost[u] = -max(0.25, 1.0 + raw_loss)
            else:
                cost[u] = -max(1.0, 2.0 + raw_loss)

    if mode in ("polygon", "connected"):
        selected, _ = select_polygon(start, variant=seed, reserve=_POLY_RESERVE)
        if mode == "polygon":
            targets |= selected
            graph = mm.G.subgraph(targets).copy()
        else:
            # Keep the full graph for connectivity. A cut is guidance, not
            # an obligation to cross a low-yield district a second time.
            for u in selected - targets:
                loss = mm.post_cost[u] - mm.base_exp[u] / lam
                cost[u] = -(.25 + max(0., loss))
    elif mode == "islands":
        graph = mm.G.subgraph(targets).copy()

    paths, factor = factor_paths(graph, cost, targets, time_limit=seconds, seed=seed)
    if mode == "pruned":
        paths = [[u for u in p if u in targets] for p in paths]
        paths = [p for p in paths if p]

    trails, stitch = metric_trails(
        start, paths, seed=seed, toll=toll, open_routes=True, three_opt=24
    )
    smooth_trails(start, trails, seed=seed, reserve=500, passes=5)
    improve_regions(start, trails, attempts=region_attempts, seed=seed, reserve=500)
    splice_stats = None
    if use_splice:
        splice_stats = splice_regions(start, trails, attempts=splice_attempts, seed=seed, reserve=500)
        smooth_trails(start, trails, seed=seed + 17, reserve=500, passes=3)
    if price_rounds:
        def projected_loss(paths):
            fresh = {v for p in paths.values() for v in p} - occ0
            paid = projected_cost(start, paths)
            return (paid - sum(mm.base_exp[v] for v in fresh) / lam
                    + .65 * max(0, paid - remaining_food(start)))

        trails = min((refit_sweep(start, trails, k, price_rounds)
                      for k in refit_seeds or (seed,)), key=projected_loss)
        if use_splice:
            splice_regions(start, trails, attempts=max(8, splice_attempts // 2), seed=seed + 31, reserve=500)
            improve_regions(start, trails, attempts=max(8, region_attempts // 2), seed=seed + 41, reserve=500)

    budget = balance_budget(start, trails, reserve=450, respect_ap=capacity)
    choices: list[tuple[dict[int, list[int]], Any]] = [(trails, None)]
    diff = budget["budget"] - budget["scheduled_cost"]
    for allowance in (diff + 450, diff + 370):
        options, stats = trade_ears(
            start,
            trails,
            allowance,
            seconds=seconds,
            price_merchants=price_merchants,
            extra_ap=budget["crew_ap_room"] if capacity else None,
        )
        if options is not None:
            choices.append((options, stats))

    best: tuple[tuple, SimSession, dict[str, Any]] | None = None
    coverage_repair = False

    def _eval_tour(tour: dict[int, list[int]], trade: Any, extra_diag: dict[str, Any] | None = None) -> tuple[tuple, SimSession, dict[str, Any]]:
        sim = start.clone()
        replay = replay_ordered(sim, tour)
        if not sim.eng.season_over(sim.s):
            polish(sim, variant=seed)
        sim.close_remaining_days()
        rk = _route_rank(sim)
        if on_candidate is not None and rk[0] and (best is None or rk > best[0]):
            on_candidate(sim)
        diag = dict(
            details,
            sweep_variant=seed,
            sweep_cover=mode,
            sweep_toll=toll,
            use_splice=use_splice,
            splice_stats=splice_stats,
            replay=replay,
            budget=budget,
            ear_exchange=trade,
            factor=factor,
            stitch=stitch,
        )
        if extra_diag:
            diag.update(extra_diag)
        if verbose:
            print(
                f"V11_SWEEP s={seed} m={mode} toll={toll} exp={sim.pure_exp()} f={sim.s.food} otm={sim.total_otm} elig={rk[0]}",
                flush=True,
            )
        return rk, sim, diag

    i = 0
    while i < len(choices):
        tour, trade = choices[i]
        sim = start.clone()
        replay = replay_ordered(sim, tour)
        if tour is trails and not any(replay["remaining_steps"]) and not sim.eng.season_over(sim.s):
            slack = remaining_food(sim)
            ap_room = {
                t.team_id: sim.team_ap_avail(t.team_id)
                + (mm.season_days - sim.s.day) * mm.d.season["daily_action_recovery"]
                for t in sim.s.teams
            }
            for margin in (0, 8):
                options, stats = trade_ears(
                    start, tour, slack - margin, seconds=seconds, extra_ap=ap_room,
                    depth=(8 if price_merchants else 6) if margin == 0 else 0,
                    price_merchants=price_merchants,
                )
                if options is not None:
                    choices.append((options, stats))
            v11_opts, v11_st = _v11_surplus_ear_exchange(
                start, tour, slack, seconds=max(4.0, seconds * 0.7), extra_ap=ap_room,
                bonus_merchants=open_end_bonus,
                max_open_depth=9 if price_merchants else 5,
                max_ear_depth=8 if price_merchants else 5,
                price_merchants=price_merchants,
            )
            if v11_opts is not None:
                choices.append((v11_opts, {"v11_surplus": v11_st}))
        if not sim.eng.season_over(sim.s):
            polish(sim, variant=seed)
        sim.close_remaining_days()
        rk = _route_rank(sim)
        if on_candidate is not None and rk[0] and (best is None or rk > best[0]):
            on_candidate(sim)
        diag = dict(
            details,
            sweep_variant=seed,
            sweep_cover=mode,
            sweep_toll=toll,
            use_splice=use_splice,
            splice_stats=splice_stats,
            replay=replay,
            budget=budget,
            ear_exchange=trade,
            factor=factor,
            stitch=stitch,
        )
        if verbose:
            print(
                f"V11_SWEEP s={seed} m={mode} toll={toll} exp={sim.pure_exp()} f={sim.s.food} otm={sim.total_otm} elig={rk[0]}",
                flush=True,
            )
        if best is None or rk > best[0]:
            best = (rk, sim, diag)
        if i + 1 == len(choices) and not coverage_repair:
            coverage_repair = True
            if not mandatory_coverage_ok(best[1]):
                missed = net_positive_high_tiles(mm) - best[1].s.occupied_tiles
                shortfall = sum(mm.post_cost[u] for u in missed)
                for extra in (shortfall, (3 * shortfall + 1) // 2):
                    repaired = {t: list(p) for t, p in trails.items()}
                    amended = balance_budget(start, repaired, reserve=450 + extra, respect_ap=True)
                    if repaired != trails:
                        choices.append((repaired, {"coverage_reserve": extra, "amended_budget": amended}))
        i += 1

    assert best is not None
    if exchanges and best[0][0]:
        for iteration in range(exchanges):
            prev_rank, incumbent, diagnostics = best
            actual = realized_trails(start, incumbent)
            if actual is None:
                break
            room = {t.team_id: incumbent.team_ap_avail(t.team_id) for t in incumbent.s.teams}
            # 1. Standard realized trade_ears with district columns
            for margin in (0, 48):
                tour, stats = trade_ears(
                    start,
                    actual,
                    incumbent.s.food - margin,
                    seconds=seconds,
                    extra_ap=room,
                    depth=8 + iteration % 3 if price_merchants else 6,
                    windows=(220 if price_merchants else 140) if margin == 0 else 0,
                    price_merchants=price_merchants,
                )
                if tour is not None:
                    cand = _eval_tour(tour, stats, {"realized_exchange": stats, "exchange_round": iteration + 1})
                    if cand[0] > best[0]:
                        best = cand
            # 2. Unclamped v11 surplus ear + open-end + tail-trim exchange!
            for margin in (0, 16):
                tour2, stats2 = _v11_surplus_ear_exchange(
                    start,
                    actual,
                    incumbent.s.food - margin,
                    seconds=max(5.0, seconds * 0.8),
                    extra_ap=room,
                    bonus_merchants=open_end_bonus,
                    max_open_depth=9 if price_merchants else 5,
                    max_ear_depth=8 + iteration % 3 if price_merchants else 5,
                    price_merchants=price_merchants,
                )
                if tour2 is not None:
                    cand2 = _eval_tour(tour2, stats2, {"v11_realized_surplus": stats2, "exchange_round": iteration + 1})
                    if cand2[0] > best[0]:
                        best = cand2
            # 3. Also test cross-crew splice directly on the realized trails!
            if use_splice and iteration == 0:
                spliced = {t: list(p) for t, p in actual.items()}
                sp_res = splice_regions(start, spliced, attempts=18, seed=seed + 73, reserve=300)
                if sp_res.get("improvements", 0) > 0:
                    cand3 = _eval_tour(spliced, sp_res, {"v11_realized_splice": sp_res})
                    if cand3[0] > best[0]:
                        best = cand3
            if best[0] <= prev_rank and not refit_seeds:
                break

    for days in suffix:
        checkpoint = mm.season_days - days + 1
        if checkpoint <= start.s.day or checkpoint >= mm.season_days:
            continue
        incumbent = best[1]
        marker = f"Day{checkpoint}"
        if marker not in incumbent.lines:
            continue
        live = replay_prefix(incumbent, incumbent.lines[: incumbent.lines.index(marker) + 1])
        if refit_seeds:
            use_named_moves(live)
        if len(high_tiles(mm) - live.s.occupied_tiles) < 5:
            continue
        tail_info = dict(details, rebuilt_from_day=checkpoint, parent_sweep_score=best[0][1])
        alternative = finish_sweep(
            live,
            seed + days,
            seconds,
            tail_info,
            mode="pruned",
            toll=toll,
            price_rounds=min(1, price_rounds),
            exchanges=min(1, exchanges),
            capacity=True,
            suffix=(),
            use_splice=use_splice,
            region_attempts=max(8, region_attempts // 2),
            splice_attempts=max(8, splice_attempts // 2),
            surplus_boost=surplus_boost,
            include_open_end_merchants=include_open_end_merchants,
            open_end_min_net_food=open_end_min_net_food,
            price_merchants=price_merchants,
            on_candidate=on_candidate,
            verbose=verbose,
        )
        if alternative[0] > best[0]:
            best = alternative

    return best
