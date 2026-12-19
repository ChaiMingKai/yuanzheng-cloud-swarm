"""Optimize the physical map as one CP-SAT circuit through all crew origins.

The synthetic arc into each origin ends the preceding crew's trail for free.
Every other arc represents one physical step. Repeated visits use copies of
the cell, with a symmetry constraint that at least one normal visit is paid.
Outside a selected neighborhood, a whole segment becomes a mandatory node
with either orientation available, unless its direction determines a portal.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from random import Random
from time import perf_counter

import networkx as nx
from ortools.sat.python import cp_model as cp

from solver.alternative.floating_supply import (
    has_active_supply,
    initial_supply,
    mobile_towers,
    ration,
    replay_supply,
    shared_claims,
    tariff,
)
from solver.alternative.paid import apply_changes, choose, generate
from solver.alternative.recombine import hot_spots, materialize, value
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, redundant_portals, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def _supply_ration(base, paths, *, claims=None):
    if not has_active_supply(base, paths):
        return 0, {t: [] for t in paths}
    init = initial_supply(base, paths)
    return ration(
        base.mm,
        base.s.occupied_tiles,
        paths,
        claims=claims,
        initial=init if any(init.values()) else None,
    )


def _sim_supply_segment(m, seg, fresh_set, towers, c):
    n = c
    save = 0
    seen = set()
    for idx, u in enumerate(seg):
        if idx > 0 and m.portals.get(seg[idx - 1]) == u:
            if n:
                n -= 1
            continue
        if u in fresh_set and u not in seen:
            seen.add(u)
            if n:
                n -= 1
                save += m.supply_save[u]
            if u in towers:
                n += towers[u]
    return save, n


def _add_supply_flow(
    model, base, segments, seg_new, sources, depot, copies, next_arc,
    included, original, active, free_portals,
):
    m = base.mm
    old = base.s.occupied_tiles
    towers = dict(m.supply_towers)
    init = initial_supply(base, original)
    depot_out = {}
    for t, s in sources.items():
        q = init[t]
        for a, b in pairwise(segments[s]):
            if m.portals.get(a) == b and q:
                q -= 1
        depot_out[s] = q

    def _is_hop(i, j):
        u_end = segments[i][-1]
        p_dst = free_portals.get(u_end)
        return (
            p_dst is not None
            and p_dst in active
            and p_dst not in m.G[u_end]
            and segments[j][0] == p_dst
        )

    cap_sup = sum(depot_out.values()) + sum(k for u, k in m.supply_towers if u not in old)
    graph = defaultdict(list)
    hop_sources = set()
    for i, j in next_arc:
        if j in depot:
            continue
        hop = _is_hop(i, j)
        graph[i].append((j, hop))
        if hop:
            hop_sources.add(i)

    maxin = defaultdict(int)
    maxout = defaultdict(int)
    work = []
    for s, q in depot_out.items():
        if q > 0:
            maxout[s] = min(cap_sup, q)
            work.append(s)
    for j in included:
        _, o0 = _sim_supply_segment(m, segments[j], seg_new[j], towers, 0)
        if o0 > 0:
            maxout[j] = min(cap_sup, o0)
            work.append(j)
    while work:
        i = work.pop()
        oi = maxout[i]
        for j, hop in graph[i]:
            in_j = max(0, oi - 1) if hop else oi
            if in_j > maxin[j]:
                maxin[j] = min(cap_sup, in_j)
                _, oj = _sim_supply_segment(m, segments[j], seg_new[j], towers, maxin[j])
                oj = min(cap_sup, oj)
                if oj > maxout[j]:
                    maxout[j] = oj
                    work.append(j)

    start_in = {}
    start_out = {}
    start_save = {}
    current = 0
    for t, row in original.items():
        q = depot_out[row[0]]
        start_out[row[0]] = q
        for prev_i, j in pairwise(row):
            if _is_hop(prev_i, j) and q:
                q -= 1
            start_in[j] = q
            sv, q = _sim_supply_segment(m, segments[j], seg_new[j], towers, q)
            start_save[j] = sv
            start_out[j] = q
            current += sv

    before = {}
    after = {}
    save_terms = []
    for t, s in sources.items():
        before[s] = 0
        after[s] = depot_out[s]

    for j in included:
        k = maxin[j]
        seg = segments[j]
        fresh = seg_new[j]
        if len(seg) == 1:
            u = seg[0]
            if not k:
                before[j] = 0
                if u in fresh and u in towers:
                    after[j] = towers[u] * included[j]
                else:
                    after[j] = 0
                continue
            n = before[j] = model.new_int_var(0, k, "")
            model.add_hint(n, min(k, start_in.get(j, 0)))
            model.add(n <= k * included[j])
            if u not in fresh:
                after[j] = n
                continue
            live = model.new_bool_var("")
            model.add_hint(live, int(start_in.get(j, 0) > 0))
            model.add(n >= live)
            model.add(n <= k * live)
            if m.supply_save[u]:
                save_terms.append(m.supply_save[u] * live)
            if u in towers:
                after[j] = n - live + towers[u] * included[j]
            else:
                after[j] = n - live
            continue

        # Multi-node fixed block: exact table lookup on incoming charge count.
        pairs = [_sim_supply_segment(m, seg, fresh, towers, c) for c in range(k + 1)]
        save_tbl = [sv for sv, _ in pairs]
        out_tbl = [ot for _, ot in pairs]
        if not k:
            before[j] = 0
            if save_tbl[0]:
                save_terms.append(save_tbl[0] * included[j])
            after[j] = out_tbl[0] * included[j] if out_tbl[0] else 0
            continue
        n = before[j] = model.new_int_var(0, k, "")
        model.add_hint(n, min(k, start_in.get(j, 0)))
        model.add(n <= k * included[j])
        if min(save_tbl) == max(save_tbl):
            if save_tbl[0]:
                save_terms.append(save_tbl[0] * included[j])
        else:
            raw_s = model.new_int_var(min(save_tbl), max(save_tbl), "")
            model.add_element(n, save_tbl, raw_s)
            model.add_hint(raw_s, save_tbl[min(k, start_in.get(j, 0))])
            if save_tbl[0] == 0:
                save_terms.append(raw_s)
            else:
                eff_s = model.new_int_var(0, max(save_tbl), "")
                model.add(eff_s == raw_s).only_enforce_if(included[j])
                model.add(eff_s == 0).only_enforce_if(~included[j])
                model.add_hint(eff_s, start_save.get(j, 0))
                save_terms.append(eff_s)
        if min(out_tbl) == max(out_tbl):
            after[j] = out_tbl[0] * included[j] if out_tbl[0] else 0
        else:
            raw_o = model.new_int_var(min(out_tbl), max(out_tbl), "")
            model.add_element(n, out_tbl, raw_o)
            model.add_hint(raw_o, out_tbl[min(k, start_in.get(j, 0))])
            if out_tbl[0] == 0:
                after[j] = raw_o
            else:
                eff_o = model.new_int_var(0, max(out_tbl), "")
                model.add(eff_o == raw_o).only_enforce_if(included[j])
                model.add(eff_o == 0).only_enforce_if(~included[j])
                model.add_hint(eff_o, start_out.get(j, 0))
                after[j] = eff_o

    after_hop = {}
    for i in hop_sources:
        if maxout[i] <= 0:
            after_hop[i] = 0
        elif isinstance(after[i], int):
            after_hop[i] = max(0, after[i] - 1)
        else:
            h = model.new_int_var(0, max(0, maxout[i] - 1), "")
            model.add_max_equality(h, [0, after[i] - 1])
            model.add_hint(h, max(0, start_out.get(i, 0) - 1))
            after_hop[i] = h

    for (i, j), x in next_arc.items():
        if j in depot:
            continue
        rhs = after_hop[i] if _is_hop(i, j) else after[i]
        lhs = before[j]
        if isinstance(lhs, int) and isinstance(rhs, int) and lhs == rhs:
            continue
        model.add(lhs == rhs).only_enforce_if(x)

    return sum(save_terms) - current, current


def capacity(base, paths):
    recovery = base.mm.d.season["daily_action_recovery"]
    return {t: base.team_ap_avail(t)+(base.eng.season_days-base.s.day)*recovery
            for t in paths}


def circuit(base, paths, region, seed, seconds, *, budget=False, reverse=True,
            duplicates=True, free_ends=True, use_caps=True, explore=0,
            reward_model=None):
    m = base.mm
    model = cp.CpModel()
    rng = Random(seed)
    old = base.s.occupied_tiles
    # Unoccupied portals stay immutable to preserve which side got the free landing.
    # Already-occupied portals (both sides owned) act as free 0-food bidirectional edges.
    frozen_portals = {u for u, v in m.portals.items() if u not in old or v not in old}
    free_portals = {u: v for u, v in m.portals.items() if u in old and v in old}
    active = set(region) - frozen_portals
    for u in list(active):
        if u in free_portals:
            active.add(free_portals[u])
    walk = base.eng._bagua_move_occ
    rate = Fraction(m.marginal_ev_cutoff).limit_denominator(10000)
    quota = remaining_food(base)
    room = capacity(base, paths)
    ap = {u: int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
          for u in m.G}
    max_buffs = int(m.d.buffs["max_buffs_per_team"])
    is_trial = {u: int(m.d.tiles[u].type == 203) for u in m.G}
    special = (
        set(dict(m.supply_towers + m.wm_towers + m.swift_towers))
        | set(m.camps)
        | set(m.badge_set)
        | set(m.wm_super_targets)
    )
    jobs = {}
    trial_jobs = {}
    seg_new = {}
    copies = defaultdict(list)
    blocks = []
    segments = []
    sources = {}
    original = {}
    fixed = set(old)
    used = Counter(u for p in paths.values() for u in p[1:])
    for t,p in paths.items():
        sources[t] = len(segments)
        prefix = 1
        while prefix < len(p) and m.portals.get(p[prefix-1]) == p[prefix] and p[prefix-1] not in active:
            prefix += 1
        segments.append(tuple(p[:prefix]))
        fixed.update(p[:prefix])
        jobs[sources[t]] = 0
        trial_jobs[sources[t]] = 0
        seg_new[sources[t]] = set()
        original[t] = [sources[t]]
    depot = set(sources.values())
    for t, p in paths.items():
        i = len(segments[sources[t]])
        while i < len(p):
            u = p[i]
            a = len(segments)
            original[t].append(a)
            if u in active:
                copies[u].append(a)
                segments.append((u,))
                i += 1
                continue
            j = i+1
            while j < len(p) and p[j] not in active:
                j += 1
            piece = tuple(p[i:j])
            new_piece = set(piece)-fixed
            jobs[a] = sum(ap[v] for v in new_piece)
            trial_jobs[a] = sum(is_trial[v] for v in new_piece)
            seg_new[a] = new_piece
            fixed.update(piece)
            segments.append(piece)
            reversible = (reverse and len(piece)>1 and piece[-1]!=piece[0]
                          and not frozen_portals.intersection(piece))
            if reversible:
                jobs[a+1] = jobs[a]
                trial_jobs[a+1] = trial_jobs[a]
                seg_new[a+1] = new_piece
                segments.append(piece[::-1])
            blocks.append((a, reversible))
            i = j
    # Extra walk copies are concentrated at physical bottlenecks, free portals,
    # high-EV spur anchors, and occupied trunk bridges inside local balls.
    for u in sorted(active):
        near_hot = (
            len(active) < 180
            and any(
                v not in old and not used[v] and m.ev_ratio[v] > m.marginal_ev_cutoff + 0.01
                for v in m.G[u]
            )
        )
        trunk_bridge = (
            u in old
            and len(active) < 180
            and sum(1 for v in m.G[u] if v in active and v not in old) >= 2
        )
        extra = duplicates and (
            u in free_portals
            or near_hot
            or trunk_bridge
            or (u not in old and (
                used[u] > 1 or sum(used[v] > 0 for v in m.G[u]) < 3
                or (len(active) < 180 and rng.random() < .12)))
        )
        n = max(1+int(extra), used[u])
        if u in free_portals and duplicates:
            n = max(n, 2)
        while len(copies[u]) < n:
            copies[u].append(len(segments))
            segments.append((u,))
        for k, a in enumerate(copies[u]):
            jobs[a] = 0 if k or u in old else ap[u]
            trial_jobs[a] = 0 if k or u in old else is_trial[u]
            seg_new[a] = {u} if (u not in old and not k) else set()

    starts = defaultdict(list)
    for j, seg in enumerate(segments):
        if j not in depot:
            starts[seg[0]].append(j)
    order = [i for route in original.values() for i in route]
    warm = set(pairwise(order + [order[0]]))
    occupied = set(order)
    allowed_ends = set(route[-1] for route in original.values())
    next_arc = {}
    arcs = []
    included = {}
    cost = []
    bonus = []
    gain = []
    arrival = {}
    initial_cap = {}
    track_trials = use_caps and any(trial_jobs.values())
    trial_arrival = {}
    initial_trial = {}
    for t, route in original.items():
        free = max(room[t], sum(jobs[j] for j in route))
        room[t] = free
        for j in route:
            free -= jobs[j]
            initial_cap[j] = free
        if track_trials:
            t_free = max(max(0, max_buffs - len(base.s.team(t).buff_ids)),
                         sum(trial_jobs[j] for j in route))
            for j in route:
                t_free -= trial_jobs[j]
                initial_trial[j] = t_free
    max_t_cap = max(max_buffs, max(initial_trial.values(), default=0)) if track_trials else 0
    for i in range(len(segments)):
        if i in depot:
            if use_caps:
                arrival[i] = initial_cap[i]
            if track_trials:
                trial_arrival[i] = initial_trial[i]
            continue
        include = model.new_bool_var("")
        included[i] = include
        arcs.append((i, i, ~include))
        model.add_hint(include, int(i in occupied))
        if use_caps:
            rem = model.new_int_var(0, max(room.values()), "")
            arrival[i] = rem
            model.add_hint(rem, initial_cap.get(i, 0))
        if track_trials:
            t_rem = model.new_int_var(0, max_t_cap, "")
            trial_arrival[i] = t_rem
            model.add_hint(t_rem, initial_trial.get(i, 0))
    # Pure length-2 unoccupied portal hops (u, v) whose endpoints appear nowhere else
    # in `paths` become optional so CP-SAT can delete a redundant 40f portal activation.
    portal_pairs_blocks = defaultdict(list)
    for j, reversible in blocks:
        if not reversible and len(segments[j]) == 2:
            u0, v0 = segments[j]
            if m.portals.get(u0) == v0 and u0 not in old and v0 not in old:
                portal_pairs_blocks[(min(u0, v0), max(u0, v0))].append(j)
    optional_portal_blocks = set()
    for (u0, v0), ids in portal_pairs_blocks.items():
        if used[u0] == len(ids) and used[v0] == len(ids):
            optional_portal_blocks.update(ids)
            price0 = m.post_cost[segments[ids[0]][0]]
            xp0 = m.base_exp[u0] + m.base_exp[v0]
            if len(ids) == 1:
                pair_active = included[ids[0]]
            else:
                pair_active = model.new_bool_var("")
                model.add_hint(pair_active, 1)
                for j in ids:
                    model.add(pair_active >= included[j])
                model.add(pair_active <= sum(included[j] for j in ids))
            d_act = pair_active - 1
            d_hops = sum(included[j] - 1 for j in ids)
            cost.append((price0 - walk) * d_act + walk * d_hops)
            if xp0:
                bonus.append(xp0 * d_act)
            gain.append(
                xp0 * rate.denominator * d_act
                - ((price0 - walk) * d_act + walk * d_hops) * rate.numerator
            )
    for j, reversible in blocks:
        if reversible:
            model.add(included[j] + included[j+1] == 1)
        elif j not in optional_portal_blocks:
            model.add(included[j] == 1)
    for u, ids in copies.items():
        for a,b in pairwise(ids):
            model.add_implication(included[b], included[a])
        for k,j in enumerate(ids):
            principal = u not in old and not k
            price = m.post_cost[u] if principal else walk
            xp = m.base_exp[u] if principal else 0
            dc = included[j]-int(j in occupied)
            cost.append(dc*price)
            bonus.append(dc*xp)
            # Multiplying by the denominator keeps the local value exact.
            coeff = xp*rate.denominator-price*rate.numerator
            if explore:
                coeff += rng.randint(-explore, explore)*rate.numerator
            if coeff:
                gain.append(dc*coeff)
            if principal and used[u] and (
                u in special
                or (m.ev_ratio[u] > m.marginal_ev_cutoff + .02 and m.d.tiles[u].type != 302)
            ):
                model.add(included[j] == 1)
    for i, segment in enumerate(segments):
        u_end = segment[-1]
        nbs = list(m.G[u_end])
        p_dst = free_portals.get(u_end)
        if p_dst is not None and p_dst in active and p_dst not in m.G[u_end]:
            nbs.append(p_dst)
        candidates = [j for v in nbs for j in starts.get(v, ())]
        if free_ends or i in allowed_ends:
            candidates.extend(sorted(depot))
        for j in candidates:
            if i == j:
                continue
            x = model.new_bool_var("")
            arcs.append((i,j,x))
            next_arc[i,j] = x
            model.add_hint(x, int((i,j) in warm))
            if use_caps and j not in depot:
                model.add(arrival[j] == arrival[i]-jobs[j]).only_enforce_if(x)
            if track_trials and j not in depot:
                model.add(trial_arrival[j] == trial_arrival[i]-trial_jobs[j]).only_enforce_if(x)
            if (j not in depot and p_dst is not None and p_dst in active
                    and p_dst not in m.G[u_end] and segments[j][0] == p_dst):
                d_hop = x - int((i,j) in warm)
                cost.append(-walk * d_hop)
                gain.append(walk * rate.numerator * d_hop)
    missing = warm - next_arc.keys()
    if missing:
        return None, dict(reason="missing physical edge", count=len(missing))
    model.add_circuit(arcs)
    supply_credit = 0
    if has_active_supply(base, paths):
        supply_delta, supply_credit = _add_supply_flow(
            model, base, segments, seg_new, sources, depot, copies, next_arc,
            included, original, active, free_portals,
        )
        cost.append(-supply_delta)
        gain.append(rate.numerator * supply_delta)
    left = quota - projected_cost(base, paths) + supply_credit
    total = sum(cost)
    if reward_model is not None:
        extra = reward_model(model, base, segments, sources, copies, next_arc,
                             included, original)
        bonus.append(extra)
        gain.append(rate.denominator * extra)
    if budget:
        model.add(total <= max(0, left))
        model.maximize(10000*sum(bonus)-total)
    else:
        model.add(total <= max(0, left + 1150))
        model.add(total >= min(0, left - 1150))
        model.maximize(sum(gain))
    solver = cp.CpSolver()
    opts = solver.parameters
    opts.num_workers = int(__import__("os").environ.get("SOLVER_CP_WORKERS", "1"))
    opts.max_time_in_seconds = seconds
    opts.random_seed = seed
    opts.cp_model_presolve = False
    opts.symmetry_level = 0
    opts.linearization_level = 2 if len(active) > 70 else 1
    opts.use_optimization_hints = True
    status = solver.solve(model)
    info = dict(nodes=len(segments), region=len(active), arcs=len(arcs),
                status=solver.status_name(status), time=round(solver.wall_time,3))
    if status not in (cp.FEASIBLE, cp.OPTIMAL):
        return None, info
    info["objective"] = round(solver.objective_value)
    if solver.objective_value < .5:
        return None, info
    succ = {a:b for (a,b),x in next_arc.items() if solver.boolean_value(x)}
    result = {}
    for t, s in sources.items():
        p = list(segments[s])
        u = succ[s]
        while u not in depot:
            p.extend(segments[u])
            u = succ[u]
        result[t] = p
    return result, info


def report(base, paths):
    m = base.mm
    counts = Counter(u for p in paths.values() for u in p[1:])
    old = base.s.occupied_tiles
    new = set(counts)-old
    missed = set(m.G)-set(counts)-old
    poor = {u for u in new if m.ev_ratio[u]+1.e-7 < m.marginal_ev_cutoff}
    hot = {u for u in missed if m.ev_ratio[u] > m.marginal_ev_cutoff+1.e-7}
    credit, _ = _supply_ration(base, paths)
    return dict(value=round(value(base, paths) + credit, 3), room=sweep_ap_room(base, paths),
                food=remaining_food(base)-projected_cost(base, paths)+credit,
                exp=sum(m.base_exp[u] for u in new),
                pay=sum(counts.values())-len(new), poor=len(poor), missed=len(hot),
                low=sum(m.d.tiles[u].type == 201 and m.d.tiles[u].level <= 2 for u in new),
                merchant=len(set(m.merchants) & missed))


def neighborhood(base, paths, spots, heat, rng, k):
    m = base.mm
    if k == 0:
        return set(m.G), "whole"
    if k % 24 == 0:
        nodes = {u for p in paths.values() for u in p}
        return nodes | {v for u in nodes for v in m.G[u]}, "active"
    if k % 15 == 0:
        region = set(spots)
        region.update(v for u in list(region) for v in m.G[u])
        return region, "all_tolls"
    if k % 11 == 0:
        return {u for p in paths.values() for u in p}, "used"
    if k % 8 == 2:
        old = base.s.occupied_tiles
        red = redundant_portals(m, old)
        red_used = sorted({
            (min(u, m.portals[u]), max(u, m.portals[u]))
            for p in paths.values() for u in p[1:] if u in red
        })
        if red_used and (k // 8) % 2 == 0:
            u, v = red_used[(k // 16) % len(red_used)]
            area = set(nx.single_source_shortest_path_length(m.G, u, cutoff=3))
            area.update(nx.single_source_shortest_path_length(m.G, v, cutoff=3))
            return area, "portal"
        towers = sorted(mobile_towers(base, paths))
        if towers:
            step = k // 8
            pick = towers[step % len(towers)]
            variant = (step // len(towers)) % 3
            if variant == 1:
                old = base.s.occupied_tiles
                charges = dict(m.supply_towers).get(pick, 10)
                best_ch = []
                best_val = -1
                top_save = max((m.supply_save[u] for u in m.G if u not in old), default=0)

                def _dfs(u, vis, chain, val):
                    nonlocal best_ch, best_val
                    if len(chain) == charges:
                        if val > best_val:
                            best_val, best_ch = val, list(chain)
                        return
                    if val + (charges - len(chain)) * top_save <= best_val:
                        return
                    nbs = sorted(
                        (v for v in m.G[u] if v not in old and v not in vis),
                        key=lambda v: -m.supply_save[v],
                    )
                    for v in nbs[:4]:
                        vis.add(v)
                        chain.append(v)
                        _dfs(v, vis, chain, val + m.supply_save[v])
                        chain.pop()
                        vis.remove(v)

                _dfs(pick, {pick}, [], 0)
                core = [pick, *best_ch]
                area = set(core) | {v for u in core for v in m.G[u]}
                for p in paths.values():
                    if pick in p[1:]:
                        area.update(nx.single_source_shortest_path_length(m.G, p[-1], cutoff=1))
                return area, "supply"
            rad = 2 if variant == 0 else 3
            area = set(nx.single_source_shortest_path_length(m.G, pick, cutoff=rad))
            return area, "supply"
        old = base.s.occupied_tiles
        pairs = sorted({(min(u, v), max(u, v)) for u, v in m.portals.items() if u in old and v in old})
        if pairs:
            u, v = pairs[(k // 8) % len(pairs)]
            area = set(nx.single_source_shortest_path_length(m.G, u, cutoff=3))
            area.update(nx.single_source_shortest_path_length(m.G, v, cutoff=3))
            return area, "portal"
    if k % 8 == 0:
        region = set()
        for p in paths.values():
            region.update(nx.single_source_shortest_path_length(m.G, p[-1], cutoff=3))
        return region, "sinks"
    choices = sorted(spots, key=lambda u: -(spots[u]+rng.uniform(0,20))/(1+heat[u]))
    if not choices:
        choices = list(m.G)
        rng.shuffle(choices)
    pick = choices[0]
    radius = (4, 5, 3, 4, 6, 3, 5, 3)[k % 8]
    area = set(nx.single_source_shortest_path_length(m.G, pick, cutoff=radius))
    if k % 5 in (1, 3):
        for other in choices[1:]:
            if other in area:
                continue
            area.update(nx.single_source_shortest_path_length(m.G, other, cutoff=3))
            if k%5 == 1 or len(area)>108:
                break
        return area, "paired"
    if k % 3 == 0:
        anchors = [p[0] for p in paths.values()] + [p[-1] for p in paths.values()]
        for u in anchors:
            area.update(nx.single_source_shortest_path_length(m.G, u, cutoff=2))
        return area, "dispatch"
    return area, "district"


def dispatch(base, incumbent, paths, seed, log, hard=False):
    mobile = has_active_supply(base, paths)
    claims = shared_claims(base, paths, incumbent) if mobile else None
    credit, _ = _supply_ration(base, paths, claims=claims)
    slack = remaining_food(base)-projected_cost(base, paths)+credit
    room = sweep_ap_room(base, paths)
    opts = generate(base, paths, radius=30, depth=8, flip=True)
    if mobile:
        opts = list(tariff(base, paths, opts, claims=claims))
    picks = choose(opts, slack, room, seconds=6 if hard else 2)
    planned = apply_changes(paths, picks)
    new_credit, spans = _supply_ration(base, planned, claims=claims)
    info = dict(slack=slack, picked=len(picks),
                gain=sum(p.exp for p in picks), difference=sum(p.food for p in picks))
    if mobile:
        info["supply"] = new_credit
    if projected_cost(base, planned)-new_credit>remaining_food(base)+120:
        info["skip"] = "over budget"
        return incumbent, info
    try:
        if mobile:
            trial, stats = replay_supply(base, planned, seed, new_credit, spans, claims=claims)
        else:
            trial, stats = materialize(base, planned, seed)
    except ValueError as err:
        info["rejected"] = str(err)
        return incumbent, info
    if any(stats["remaining_steps"]) and sum(stats["remaining_steps"]) <= 12 and picks:
        # Live replay can lose ~50f when a late camp crosses a stage cliff or a
        # supply claim shifts. Retry once with a tighter budget to finish cleanly.
        picks2 = choose(opts, slack - 80, room, seconds=3 if hard else 1.5)
        planned2 = apply_changes(paths, picks2)
        credit2, spans2 = _supply_ration(base, planned2, claims=claims)
        if projected_cost(base, planned2) - credit2 <= remaining_food(base) + 60:
            try:
                if mobile:
                    t2, s2 = replay_supply(base, planned2, seed + 1, credit2, spans2, claims=claims)
                else:
                    t2, s2 = materialize(base, planned2, seed + 1)
                if (not any(s2["remaining_steps"]), t2.pure_exp(), -t2.total_otm) > (
                    not any(stats["remaining_steps"]), trial.pure_exp(), -trial.total_otm
                ):
                    trial, stats, new_credit = t2, s2, credit2
                    info.update(
                        picked=len(picks2),
                        gain=sum(p.exp for p in picks2),
                        difference=sum(p.food for p in picks2),
                        retry=True,
                    )
                    if mobile:
                        info["supply"] = new_credit
            except ValueError:
                pass
    info.update(score=trial.pure_exp(), food=trial.s.food,
                otm=trial.total_otm, pending=stats["remaining_steps"])
    if (trial.pure_exp(), -trial.total_otm) > (incumbent.pure_exp(), -incumbent.total_otm):
        if mobile:
            trial._repair_base = base
        if hasattr(log, "offer"):
            log.offer(trial, "dispatch")
        info["promoted"] = True
        log("promoted", info)
        return trial, info
    return incumbent, info


def improve(base, first, seed, deadline, log, *, exchange_step=16):
    rng = Random(seed)
    incumbent = first
    best = paths = realized_trails(base, first)
    statistics = report(base, paths)
    log("circuit entry", statistics)
    initial = statistics.copy()
    heat = Counter()
    last_dispatch = -1
    improvements = 0
    events, replay = [], []
    if exchange_step == 0 and perf_counter() < deadline - 30:
        from solver.alternative.fourth_exchange import districts
        incumbent, best, extra = districts(base, incumbent, best, seed, deadline, log)
        statistics = report(base, best)
        paths = best
        replay.append(dict(step=0, exchange=extra))
    k = 0
    while perf_counter() < deadline - 9:
        spots = hot_spots(base, paths)
        area, mode = neighborhood(base, paths, spots, heat, rng, k)
        if mode == "whole" and len(area) > 350 and (deadline - perf_counter()) < 180:
            k += 1
            continue
        for u in area:
            heat[u] += .6
        timeout = min(deadline-perf_counter()-8,
                      36. if mode=="whole" else 12. if len(area)>300 else
                      6. if len(area)>120 else 4.5 if mode=="supply" else
                      3.0 if len(area)>62 else 1.8)
        if timeout <= 0.2:
            break
        alternate = k % 7 == 6
        candidate, detail = circuit(base, paths, area, rng.randrange(10000000), timeout,
                                    budget=k%9==3, reverse=k%6!=2, duplicates=k%5!=1,
                                    free_ends=k%4!=2, use_caps=k%8!=5,
                                    explore=(2 if alternate else 0))
        detail.update(step=k, mode=mode)
        if candidate:
            prior = report(base, paths)
            after = report(base, candidate)
            delta = round(after["value"]-prior["value"], 3)
            detail.update(delta=delta, revised=after)
            if min(after["room"].values()) >= -2 and (
                    delta>0 or (alternate and delta>=-14) or
                    (delta==0 and after["pay"]<=prior["pay"])):
                paths = candidate
                if (after["value"], -after["pay"]) > (statistics["value"], -statistics["pay"]):
                    statistics, best = after, paths
                    improvements += 1
                    detail["promoted"] = improvements
            log("change", detail)
        elif k%6==0 or "reason" in detail:
            log("circuit", detail)
        events.append(detail)
        if (improvements > last_dispatch and k%6==4) or k%16==15:
            incumbent, status = dispatch(base, incumbent, best, seed+k, log)
            last_dispatch = improvements
            replay.append(dict(step=k, **status))
            log("replay", k, status)
            bad_replay = bool(
                status.get("skip")
                or status.get("rejected")
                or any(status.get("pending", ()))
            )
            realized = realized_trails(base, incumbent)
            if realized:
                live = report(base, realized)
                if bad_replay or status.get("promoted") or live["value"] > statistics["value"]:
                    best, statistics = realized, live
                paths = best
        k += 1
        if exchange_step and k == exchange_step:
            from solver.alternative.fourth_exchange import districts
            incumbent, best, extra = districts(base, incumbent, best, seed, deadline, log)
            statistics = report(base, best)
            paths = best
            replay.append(dict(step=k, exchange=extra))
    incumbent, final = dispatch(base, incumbent, best, seed+k, log, hard=True)
    replay.append(dict(step=k, **final))
    log("final", incumbent.pure_exp(), statistics, final)
    return incumbent, dict(initial=initial, final=statistics, events=events, replays=replay)
