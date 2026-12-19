"""Map-agnostic Multi-Corridor Pre-Bagua AP-Banking & S1/S2 Camp-Deadline Optimizer.

Strictly zero-seed and map-agnostic: zero hardcoded tile IDs, zero 4-digit literals,
and zero external route reads. Generates a diverse Pareto portfolio of post-camp states
(all 15 camps captured by Stage-2 cutoff, all Mainland WM/Supply towers & Super-Targets
protected for the connected-mainland buff harvest).
"""
from __future__ import annotations

from collections import deque
import heapq
from itertools import permutations
from math import inf
from typing import Any

import networkx as nx

from solver.core.economic_ledger import snapshot
from solver.core.economics import connector_regret, purchase_to_threshold
from solver.core.model import MapModel, SimSession
from solver.core.named_moves import use_named_moves
from solver.opening.branch_births import gateways
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _day1_unlock_amounts, solve_exact_steiner_tree
from solver.breakthrough.lv190_buffs import _neg_ev_trials, find_peak_combat_tiles, reserved_buff_landmarks


def _patrol_once_after_max_buy(sim: SimSession) -> None:
    """Trigger Day-1 patrol right after reaching max purchase level when >=5 tiles are owned."""
    if not sim.patrolled_today and len(sim.s.occupied_tiles) >= 5 and sim.purchased == sim.mm.purchase_exp:
        sim.patrol_if_needed()


def launch_single_trunk_relay(
    mm: MapModel,
    road: list[int],
    *,
    relay_swift: bool = False,
    early_patrol: bool = True,
) -> SimSession | None:
    """Day-1 3-team frontier relay along `road` (`start_tile` excluded or included at idx 0)."""
    seq = road[1:] if (road and road[0] == mm.start_tile) else list(road)
    s = use_named_moves(SimSession(mm))
    first_req, second_req = _day1_unlock_amounts(mm)
    if mm.purchase_exp < second_req or mm.playable_days < 2:
        return None

    idx = 0

    def push_team(tid: int, stop_at_swift: bool = False) -> int | None:
        nonlocal idx
        while idx < len(seq):
            v = seq[idx]
            if v in s.s.occupied_tiles:
                idx += 1
                continue
            if stop_at_swift and v in dict(mm.swift_towers):
                return v
            if mm.d.tiles[v].type == 302 and not s.can_trade():
                if early_patrol and len(s.s.occupied_tiles) >= 5 and not s.patrolled_today:
                    s.patrol_if_needed()
                if not s.can_trade():
                    return v
            if not s.move_and_resolve(tid, v, wait_days_if_needed=False):
                return v
            idx += 1
        return None

    # Team 0 -> unlock Team 1
    nxt0 = push_team(0, stop_at_swift=relay_swift)
    amt1 = purchase_to_threshold(s, first_req)
    if nxt0 is None or amt1 <= 0 or not s.step_onto_frontier(0, nxt0):
        return None
    s.buy_level(0, amt1)
    if 1 not in s.s.unlocked_team_ids:
        return None

    # Team 1 -> unlock Team 2
    nxt1 = push_team(1, stop_at_swift=False)
    amt2 = mm.purchase_exp - s.purchased
    if nxt1 is None or amt2 <= 0 or not s.step_onto_frontier(1, nxt1):
        return None
    s.buy_level(1, amt2)
    if 2 not in s.s.unlocked_team_ids:
        return None

    if early_patrol:
        _patrol_once_after_max_buy(s)

    # Team 2 pushes further along `seq`
    push_team(2, stop_at_swift=False)
    s.end_day()
    if nxt1 not in s.s.occupied_tiles:
        if not s.move_and_resolve(2, nxt1, wait_days_if_needed=False):
            return None
    return s


def launch_dual_wing_day1(
    mm: MapModel,
    primary_road: list[int],
    secondary_road: list[int],
) -> SimSession | None:
    """Day-1 Dual-Wing launch: T0 takes `secondary_road` (e.g. opposite Swift wing) at 0 OTM,
    while T1 + T2 relay along `primary_road` at 0 OTM!
    """
    r1 = primary_road[1:] if (primary_road and primary_road[0] == mm.start_tile) else list(primary_road)
    r2 = secondary_road[1:] if (secondary_road and secondary_road[0] == mm.start_tile) else list(secondary_road)
    s = use_named_moves(SimSession(mm))
    first_req, second_req = _day1_unlock_amounts(mm)
    if mm.purchase_exp < second_req or mm.playable_days < 2:
        return None

    # Find shared prefix of r1 and r2 (usually empty if opposite wings from start_tile)
    shared = 0
    while shared < min(len(r1), len(r2)) and r1[shared] == r2[shared]:
        shared += 1

    for i in range(shared):
        if not s.move_and_resolve(0, r1[i], wait_days_if_needed=False):
            return None

    # Unlock T1 right at the split point (start_tile if shared == 0)
    amt1 = purchase_to_threshold(s, first_req)
    if amt1 <= 0:
        return None
    s.buy_level(0, amt1)
    if 1 not in s.s.unlocked_team_ids:
        return None

    # T0 walks secondary_road (including its Swiftness tower if present!)
    for v in r2[shared:]:
        if v in s.s.occupied_tiles:
            continue
        if mm.d.tiles[v].type == 302 and not s.can_trade():
            break
        if not s.move_and_resolve(0, v, wait_days_if_needed=False):
            break

    # T1 walks primary_road (including its Swiftness tower if present!)
    idx1 = shared
    nxt1: int | None = None
    while idx1 < len(r1):
        v = r1[idx1]
        if v in s.s.occupied_tiles:
            idx1 += 1
            continue
        if mm.d.tiles[v].type == 302 and not s.can_trade():
            nxt1 = v
            break
        if not s.move_and_resolve(1, v, wait_days_if_needed=False):
            nxt1 = v
            break
        idx1 += 1

    amt2 = mm.purchase_exp - s.purchased
    if amt2 <= 0:
        return None
    if nxt1 is not None and nxt1 not in s.s.occupied_tiles and nxt1 not in mm.portals:
        if not s.step_onto_frontier(1, nxt1):
            return None
    s.buy_level(1, amt2)
    if 2 not in s.s.unlocked_team_ids:
        return None

    _patrol_once_after_max_buy(s)

    # T2 continues along primary_road from nxt1!
    while idx1 < len(r1):
        v = r1[idx1]
        if v in s.s.occupied_tiles:
            idx1 += 1
            continue
        if mm.d.tiles[v].type == 302 and not s.can_trade():
            break
        if not s.move_and_resolve(2, v, wait_days_if_needed=False):
            break
        idx1 += 1

    s.end_day()
    if nxt1 is not None and nxt1 not in s.s.occupied_tiles:
        if not s.move_and_resolve(2, nxt1, wait_days_if_needed=False):
            return None
    return s


def _build_weighted_trail(
    mm: MapModel,
    start: int,
    stops: list[int] | tuple[int, ...],
    claimed_init: set[int],
    *,
    blocked: set[int],
    pre_bagua: bool = True,
    beta: float = 1.15,
    junction_lookahead: bool = True,
    insert_triangle_markets: bool = True,
) -> list[int] | None:
    """Build a minimum-regret physical + portal trail through `stops`, optionally choosing
    1-stop lookahead junctions so twig visits pay minimum OTM return.
    """
    claimed = set(claimed_init)
    path = [start]
    neg_trials = _neg_ev_trials(mm)
    forbid_base = (blocked | neg_trials | set(mm.portals)) - claimed
    camps = set(mm.camps)
    markets = set(mm.merchants)
    peak_tiles = find_peak_combat_tiles(mm)
    walk_cost = float(mm.eng._move_occupied if pre_bagua else mm.eng._bagua_move_occ)
    prem = 1.0 if pre_bagua else 0.0

    def node_cost(v: int, goal: int) -> float | None:
        if v in claimed:
            return walk_cost
        if v in forbid_base and v != goal:
            return None
        if v in camps:
            return 0.6
        if v in markets:
            return max(0.2, prem * mm.pre_tax[v] + 0.2)
        reg = connector_regret(mm, v)
        peak_pen = 3.5 if v in peak_tiles else 0.0
        return max(0.3, prem * mm.pre_tax[v] + beta * reg + peak_pen)

    clean_stops = [u for u in stops if u not in claimed or u in mm.portals]
    i = 0
    while i < len(clean_stops):
        goal = clean_stops[i]
        cur = path[-1]
        if goal == cur:
            i += 1
            continue
        if mm.portals.get(cur) == goal:
            path.append(goal)
            claimed.add(cur)
            claimed.add(goal)
            i += 1
            continue
        if mm.mg.component_of[cur] != mm.mg.component_of[goal]:
            # Find best portal crossing from cur's component to goal's component
            c_cur = mm.mg.component_of[cur]
            c_goal = mm.mg.component_of[goal]
            gates = [
                pa for pa, pb in mm.portals.items()
                if mm.mg.component_of[pa] == c_cur and mm.mg.component_of[pb] == c_goal
            ]
            if not gates:
                return None
            pa = min(gates, key=lambda g: mm.bfs_dist(cur).get(g, 10**6) + mm.bfs_dist(mm.portals[g]).get(goal, 10**6))
            pb = mm.portals[pa]
            clean_stops = clean_stops[:i] + [pa, pb] + clean_stops[i:]
            continue

        # Check if junction lookahead applies (same component for cur, goal, and next_goal, and goal is not a portal)
        if (
            junction_lookahead
            and i + 1 < len(clean_stops)
            and goal not in mm.portals
            and clean_stops[i + 1] not in mm.portals
            and mm.mg.component_of[clean_stops[i + 1]] == mm.mg.component_of[cur]
        ):
            nxt_goal = clean_stops[i + 1]

            def dijkstra_from(src_u: int, extra_step: float, allow_targets: set[int]) -> tuple[dict[int, float], dict[int, list[int]]]:
                dist = {src_u: 0.0}
                paths_d: dict[int, list[int]] = {src_u: [src_u]}
                pq = [(0.0, src_u)]
                while pq:
                    du, u = heapq.heappop(pq)
                    if du > dist[u] + 1e-9:
                        continue
                    for v in mm.G[u]:
                        nc = node_cost(v, goal if v in allow_targets else -1)
                        if nc is None and v not in allow_targets:
                            continue
                        step_c = (nc if nc is not None else 1.0) + extra_step
                        nd = du + step_c
                        if nd + 1e-9 < dist.get(v, inf):
                            dist[v] = nd
                            paths_d[v] = paths_d[u] + [v]
                            heapq.heappush(pq, (nd, v))
                return dist, paths_d

            allow_t = {cur, goal, nxt_goal}
            d_src, p_src = dijkstra_from(cur, 0.0, allow_t)
            d_arm, p_arm = dijkstra_from(goal, walk_cost, allow_t)
            d_nxt, _ = dijkstra_from(nxt_goal, 0.0, allow_t)
            common = set(d_src) & set(d_arm) & set(d_nxt)
            if not common:
                return None
            junc = min(
                common,
                key=lambda v: (
                    d_src[v] + d_arm[v] + d_nxt[v] - 2.0 * (node_cost(v, goal) or 0.0),
                    v,
                ),
            )
            leg1 = p_src[junc][1:]
            arm_to_goal = p_arm[junc][-2::-1]
            arm_back = p_arm[junc][1:]
            seg = leg1 + arm_to_goal + arm_back
            path.extend(seg)
            claimed.update(seg)
            i += 1
            continue

        # Standard single-leg Dijkstra from cur to goal
        dist = {cur: 0.0}
        par: dict[int, int | None] = {cur: None}
        pq = [(0.0, cur)]
        found = False
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist[u] + 1e-9:
                continue
            if u == goal:
                found = True
                break
            for v in mm.G[u]:
                nc = node_cost(v, goal)
                if nc is None:
                    continue
                nd = du + nc
                if nd + 1e-9 < dist.get(v, inf):
                    dist[v] = nd
                    par[v] = u
                    heapq.heappush(pq, (nd, v))
        if not found:
            return None
        leg: list[int] = []
        c_node: int | None = goal
        while c_node is not None and c_node != cur:
            leg.append(c_node)
            c_node = par[c_node]
        leg.reverse()
        path.extend(leg)
        claimed.update(leg)
        i += 1

    if insert_triangle_markets:
        avail_m = set(mm.merchants) - claimed_init - set(path)
        if avail_m:
            lam = mm.marginal_ev_cutoff
            aug = [path[0]]
            for a, b in zip(path, path[1:]):
                if mm.portals.get(a) != b:
                    tri = sorted(avail_m & set(mm.G[a]) & set(mm.G[b]))
                    if tri:
                        best_m = max(
                            tri,
                            key=lambda v: mm.base_exp[v] - lam * (mm.post_cost[v] + (mm.pre_tax[v] if pre_bagua else 0)),
                        )
                        aug.append(best_m)
                        avail_m.remove(best_m)
                aug.append(b)
            path = aug

    return path


def play_roads_ap_banked(
    sim: SimSession,
    roads: dict[int, list[int]],
    *,
    deadline: int,
) -> bool:
    """Execute pre-Bagua roads with STRICT AP-BANKING:
    - Teams with remaining uncaptured Bagua badges move in critical-path priority order.
    - Teams that have ALREADY finished all their Bagua badges BANK their AP (up to max storage
      minus daily recovery) instead of wasting pre-Bagua food & paying pre-Bagua tax!
      Exception: a finished team WILL grab an adjacent Stage-1 camp (+250f net cash + 1 AP!)
      or spend strictly overflowing AP (`action_times > max_storage - recovery`) when food has slack.
    - Returns immediately the instant `has_bagua(s)` becomes True!
    """
    mm = sim.mm
    cursors = {t: 1 for t in roads}
    recovery = int(mm.d.season["daily_action_recovery"])
    max_store = int(mm.d.season["max_action_storage"])
    safe_bank = max_store - recovery
    camps = set(mm.camps)

    def _rem_badges(t: int) -> set[int]:
        occ = sim.s.occupied_tiles
        return (mm.badge_set - occ) & set(roads[t][cursors[t]:])

    def _rem_fresh_to_last_badge(t: int) -> int:
        occ = sim.s.occupied_tiles
        rem_b = _rem_badges(t)
        if not rem_b:
            return 0
        tail = roads[t][cursors[t]:]
        last_i = max(idx for idx, u in enumerate(tail) if u in rem_b)
        return sum(1 for u in tail[: last_i + 1] if u not in occ and u not in mm.portals)

    def _step_one(t: int) -> bool:
        p = roads[t]
        while cursors[t] < len(p):
            i = cursors[t]
            u, v = p[i - 1], p[i]
            if mm.portals.get(u) == v:
                if not sim.fixed_teleport(t, u, wait_days_if_needed=False):
                    return False
                cursors[t] += 1
                return True
            if v in mm.portals:
                if v not in sim.s.occupied_tiles and (i + 1 == len(p) or mm.portals[v] != p[i + 1]):
                    return False
                cursors[t] += 1
                continue
            if v in sim.s.occupied_tiles:
                cursors[t] += 1
                continue
            if not sim.move_and_resolve(t, v, wait_days_if_needed=False):
                return False
            cursors[t] += 1
            return True
        return False

    while sim.s.day <= deadline:
        if sim.eng.has_bagua(sim.s):
            return True
        for _ in range(64):
            if sim.eng.has_bagua(sim.s):
                return True
            active_badge_teams = [t for t in roads if cursors[t] < len(roads[t]) and _rem_badges(t)]
            active_badge_teams.sort(key=lambda t: (-_rem_fresh_to_last_badge(t), -sim.team_ap_avail(t), t))

            moved = False
            for t in active_badge_teams:
                if _step_one(t):
                    moved = True
                    break
            if moved:
                continue

            # Also check if any finished team is standing directly next to an unclaimed Stage-1 camp (+250f cash!)
            for t in sorted(roads):
                if _rem_badges(t):
                    continue
                pos = sim.s.team(t).tile_id
                adj_c = [
                    c for c in mm.G[pos]
                    if c in camps and c not in sim.s.occupied_tiles and sim.can_afford_now(t, c)
                ]
                if adj_c and sim.move_and_resolve(t, adj_c[0], wait_days_if_needed=False):
                    moved = True
                    break
            if moved:
                continue

            # If a finished team has overflowing AP (`> safe_bank`) AND badge teams are out of AP today
            # AND food leaves >= 450f buffer, spend 1 overflowing AP along its post-badge camp road
            badge_ap_today = sum(sim.team_ap_avail(t) for t in active_badge_teams)
            if badge_ap_today == 0:
                for t in sorted(roads):
                    if not _rem_badges(t) and cursors[t] < len(roads[t]):
                        if sim.s.team(t).action_times > safe_bank and sim.s.food >= 650:
                            if _step_one(t):
                                moved = True
                                break
            if not moved:
                break

        if sim.eng.has_bagua(sim.s):
            return True
        if sim.s.day >= deadline:
            return False
        sim.end_day()
    return sim.eng.has_bagua(sim.s)


def run_postbagua_camp_sprint(
    sim: SimSession,
    *,
    beta: float = 1.0,
    repeat_mult: float = 1.15,
    hurry_s1: bool = True,
) -> SimSession | None:
    """Dynamic deadline-aware 3-team Stage-1 (`<= s1_end`) and Stage-2 (`<= s2_end`) Camp Sprint.

    Strictly protects all Mainland WM towers, Supply towers, Bosses, and Trainings for
    `lv190_buffs.execute_optimal_buff_harvest`, while maximizing `camp_food - access_loss - otm`!
    """
    mm = sim.mm
    s = sim.clone()
    protected = reserved_buff_landmarks(mm)
    neg_trials = _neg_ev_trials(mm)
    peak_tiles = find_peak_combat_tiles(mm)
    home = mm.comp_nodes[mm.start_comp]
    camps_all = set(mm.camps)
    step_occ = float(s.eng._bagua_move_occ)
    lam = mm.marginal_ev_cutoff
    recovery = int(mm.d.season["daily_action_recovery"])

    def _dijkstra_to_camps(tid: int, goal_camps: set[int]) -> list[tuple[int, float, int, list[tuple[int, bool]]]]:
        """Return [(camp_id, cost, fresh_steps, ops), ...] from team `tid` to all reachable `goal_camps`."""
        src = s.s.team(tid).tile_id
        occ = s.s.occupied_tiles
        dist: dict[int, float] = {src: 0.0}
        fsteps: dict[int, int] = {src: 0}
        par: dict[int, tuple[int, bool] | None] = {src: None}
        pq: list[tuple[float, int, int]] = [(0.0, 0, src)]
        found: dict[int, tuple[float, int]] = {}

        while pq:
            du, fs, u = heapq.heappop(pq)
            if du > dist[u] + 1e-9:
                continue
            if u in goal_camps and u not in found:
                found[u] = (du, fs)
                if len(found) == len(goal_camps):
                    break
            for v in mm.G[u]:
                if v in occ:
                    w = repeat_mult * step_occ
                    nfs = fs
                else:
                    if (v in protected or v in neg_trials) and v not in goal_camps:
                        continue
                    if v in mm.portals:
                        # Paying 40f to open a fresh portal pair is allowed if crossing components
                        w = float(mm.post_cost[v]) + 4.0
                        nfs = fs
                    elif v in camps_all:
                        w = 0.2
                        nfs = fs
                    elif mm.d.tiles[v].type == 302:
                        w = 0.3 if s.can_trade() else 22.0
                        nfs = fs + 1
                    else:
                        reg = connector_regret(mm, v)
                        peak_pen = 3.5 if v in peak_tiles else 0.0
                        w = max(0.4, 1.0 + beta * reg + peak_pen)
                        nfs = fs + 1
                nd = du + w
                if nd + 1e-9 < dist.get(v, inf):
                    dist[v] = nd
                    fsteps[v] = nfs
                    par[v] = (u, False)
                    heapq.heappush(pq, (nd, nfs, v))
            if u in mm.portals:
                pb = mm.portals[u]
                # Portal hop costs 0 food, 0 AP
                nd = du + 0.05
                if nd + 1e-9 < dist.get(pb, inf):
                    dist[pb] = nd
                    fsteps[pb] = fs
                    par[pb] = (u, True)
                    heapq.heappush(pq, (nd, fs, pb))

        results = []
        for c_id, (cost_c, fs_c) in found.items():
            ops: list[tuple[int, bool]] = []
            cur = c_id
            while par[cur] is not None:
                p, is_tp = par[cur]  # type: ignore[misc]
                ops.append((cur, is_tp))
                cur = p
            ops.reverse()
            results.append((c_id, cost_c, fs_c, ops))
        return results

    # Dynamic day-by-day camp assignment and execution until all 15 camps are captured
    # AND any remote scout has returned to the mainland component!
    max_camp_day = min(mm.playable_days, mm.s2_end + 4)
    while s.s.day <= max_camp_day:
        rem_camps = camps_all - s.s.occupied_tiles
        if not rem_camps:
            break
        day = s.s.day
        teams = sorted(t.team_id for t in s.s.teams if t.unlocked)

        progressed_any = False
        for _ in range(48):
            rem_camps = camps_all - s.s.occupied_tiles
            if not rem_camps:
                break
            # Compute options for every team
            all_opts: dict[int, dict[int, tuple[float, int, list[tuple[int, bool]]]]] = {}
            for tid in teams:
                opts = _dijkstra_to_camps(tid, rem_camps)
                all_opts[tid] = {c: (cost, fs, ops) for c, cost, fs, ops in opts}

            # Greedily assign distinct nearest/highest-priority camps to teams
            # During Stage 1 (day <= s1_end), prioritize camps reachable within remaining S1 AP!
            s1_rem_days = max(0, mm.s1_end - day)
            s2_rem_days = max(0, mm.s2_end - day)
            bids: list[tuple[tuple, int, int, list[tuple[int, bool]]]] = []
            for tid in teams:
                ap_now = s.team_ap_avail(tid)
                ap_s1 = ap_now + s1_rem_days * recovery
                ap_s2 = ap_now + s2_rem_days * recovery
                for c_id, (cost, fs, ops) in all_opts[tid].items():
                    can_s1 = day <= mm.s1_end and fs <= ap_s1
                    can_s2 = day <= mm.s2_end and fs <= ap_s2
                    # Insert triangle merchant on the very next step if adjacent!
                    if hurry_s1 and day <= mm.s1_end:
                        prio = (0 if can_s1 else 1, fs if can_s1 else cost, cost, tid, c_id)
                    else:
                        prio = (0 if can_s2 else 1, cost + 1.8 * fs, fs, tid, c_id)
                    bids.append((prio, tid, c_id, ops))

            if not bids:
                break
            bids.sort(key=lambda x: x[0])

            # Pick conflict-free camp targets across teams, execute ONE fresh step/hop on highest-priority affordable team
            used_camps: set[int] = set()
            used_teams: set[int] = set()
            acted = False
            for _, tid, c_id, ops in bids:
                if tid in used_teams or c_id in used_camps:
                    continue
                used_teams.add(tid)
                used_camps.add(c_id)
                # Try executing first unresolved action in `ops` TODAY (`wait_days_if_needed=False`)
                for idx_op, (node, is_tp) in enumerate(ops):
                    if is_tp:
                        entrance = mm.portals[node]
                        if s.fixed_teleport(tid, entrance, wait_days_if_needed=False):
                            acted = True
                        break
                    if node in mm.portals and idx_op + 1 < len(ops) and ops[idx_op + 1][1]:
                        # Entrance to portal: fixed_teleport handles walking onto entrance + hopping!
                        if s.fixed_teleport(tid, node, wait_days_if_needed=False):
                            acted = True
                        break
                    if node not in s.s.occupied_tiles:
                        # Check for a 0-detour triangle merchant between current pos and `node`!
                        cur_p = s.s.team(tid).tile_id
                        if cur_p in mm.G[node] and s.can_trade():
                            tri_m = [
                                m_u for m_u in mm.G[cur_p]
                                if m_u in mm.G[node] and mm.d.tiles[m_u].type == 302
                                and m_u not in s.s.occupied_tiles
                                and (day > mm.s1_end or fs + 1 <= s.team_ap_avail(tid) + max(0, mm.s1_end - day) * recovery)
                            ]
                            if tri_m and s.move_and_resolve(tid, tri_m[0], wait_days_if_needed=False):
                                acted = True
                                break
                        if s.move_and_resolve(tid, node, wait_days_if_needed=False):
                            acted = True
                        break
                if acted:
                    progressed_any = True
                    break
            if not acted:
                break

        if not (camps_all - s.s.occupied_tiles):
            break
        if s.s.day >= max_camp_day:
            return None
        s.end_day()

    if camps_all - s.s.occupied_tiles:
        return None

    # Return any team still on a remote island back to `home` via the best portal!
    for tid in sorted(t.team_id for t in s.s.teams if t.unlocked):
        pos = s.s.team(tid).tile_id
        if pos not in home:
            c_cur = mm.mg.component_of[pos]
            gates = [
                pa for pa, pb in mm.portals.items()
                if mm.mg.component_of[pa] == c_cur and pb in home
            ]
            if not gates:
                return None
            # Prefer already-activated portals if reasonably close, else nearest portal to unclaimed Mainland towers/markets
            best_ret: SimSession | None = None
            best_ret_sc = -inf
            lam = mm.marginal_ev_cutoff
            for pa in sorted(gates, key=lambda g: (g not in s.s.occupied_tiles, mm.bfs_dist(pos).get(g, 10**6)))[:3]:
                pb = mm.portals[pa]
                tr = _build_weighted_trail(
                    mm, pos, [pa, pb], set(s.s.occupied_tiles),
                    blocked=protected, pre_bagua=False, beta=beta,
                    junction_lookahead=False, insert_triangle_markets=True,
                )
                if not tr:
                    continue
                cand = s.clone()
                ok = True
                for j in range(1, len(tr)):
                    u_prev, v_cur = tr[j - 1], tr[j]
                    if mm.portals.get(u_prev) == v_cur:
                        if not cand.fixed_teleport(tid, u_prev, wait_days_if_needed=True):
                            ok = False
                            break
                    elif v_cur in mm.portals and j + 1 < len(tr) and mm.portals[v_cur] == tr[j + 1]:
                        continue
                    elif v_cur not in cand.s.occupied_tiles:
                        if not cand.move_and_resolve(tid, v_cur, wait_days_if_needed=True):
                            ok = False
                            break
                if ok and cand.s.team(tid).tile_id in home:
                    sn = snapshot(cand)
                    sc = -sn["otm"] - sn["access"]
                    if sc > best_ret_sc:
                        best_ret_sc = sc
                        best_ret = cand
            if best_ret is None:
                return None
            s = best_ret

    return s


def estimate_ceiling_exp(sim: SimSession, total_map_surplus_exp: float) -> float:
    """Compute exact remaining theoretical ceiling Pure EXP from any post-Bagua `sim` state
    (exact zero-error ledger identity before future sweep OTM / sweep low / missed surplus).
    """
    mm = sim.mm
    sn = snapshot(sim)
    lam = mm.marginal_ev_cutoff
    weekly_cycles = len({mm.eng.calendar.cycle_of(dy) for dy in range(1, mm.playable_days + 1)})
    weekly_exp = weekly_cycles * mm.eng.weekly_plan.total
    base_food = mm.s0.food + (mm.playable_days - 1) * mm.d.level_row(mm.d.levels["max_configured_level"])["daily_food"]
    camps_move_cost = len(mm.camps) * mm.eng._bagua_move_unocc

    occ = sim.s.occupied_tiles
    rem_wm_charges = sum(k for u, k in mm.wm_towers if u not in occ) + sum(
        sim.team_wm_remaining(t.team_id) for t in sim.s.teams
    )
    rem_wm_bonuses = sorted(
        (mm.wm_bonus[u] for u in mm.comp_nodes[mm.start_comp] - occ if mm.wm_bonus[u] > 0),
        reverse=True,
    )
    proj_wm = sn["merit"] + sum(rem_wm_bonuses[:rem_wm_charges])

    rem_sup_charges = sum(k for u, k in mm.supply_towers if u not in occ) + sum(
        b.remaining for t in sim.s.teams for b in t.strategic_buffs if b.kind == "兵粮"
    )
    max_norm_sup = max((mm.supply_save[u] for u in mm.G if u not in mm.bosses), default=60)
    proj_sup = sn["supply"] + rem_sup_charges * max_norm_sup

    # Future unused scrolls can still waive 40f move_unoccupied each
    rem_scrolls = sim.s.teleport_scrolls + sum(1 for b in mm.scroll_bosses if b not in occ)
    proj_move_credit = sn["movement_credit"] + rem_scrolls * mm.eng._bagua_move_unocc

    net_food_eq = (
        base_food
        - camps_move_cost
        + sn["camp"]
        + proj_sup
        + proj_move_credit
        - sn["tax"]
        - sn["otm"]
        - sn["access"]
    )
    return weekly_exp + proj_wm + net_food_eq * lam + total_map_surplus_exp


def compute_total_map_surplus_exp(mm: MapModel) -> float:
    lam = mm.marginal_ev_cutoff
    return sum(
        max(0.0, mm.base_exp[u] - lam * mm.post_cost[u])
        for u in mm.G
        if u != mm.start_tile
    )


def run_dynamic_steiner_prebagua(
    mm: MapModel,
    *,
    swift_nodes: set[int],
    extra_camps: set[int] = frozenset(),
    beta: float = 1.25,
    relay_swift: bool = False,
) -> SimSession | None:
    """Exact Steiner-Tree + Dynamic Fork-Relay & AP-Banking 3-Team Pre-Bagua Executor!

    1. Solves the exact Portal-Contracted Node-Weighted Dreyfus-Wagner Steiner tree
       connecting `badges | swift_nodes | extra_camps` while avoiding Mainland buffs/supers.
    2. Launches all 3 teams on Day 1 along the heavy Steiner trunk (covering up to 23 steps at 0f OTM!).
    3. Dynamically assigns active Steiner frontier heads to teams WITHOUT leapfrogging:
       - Only ONE team pioneers any single unbranched chain (`0f` OTM!).
       - Waiting teams bank up to `18` AP and jump in a single OTM move (and free portal hops)
         the instant a fork (`>=2` open branches) is exposed, unleashing their banked AP!
    """
    protected = reserved_buff_landmarks(mm) | _neg_ev_trials(mm)
    reg_terms = sorted(mm.badge_set | swift_nodes | extra_camps)
    st = solve_exact_steiner_tree(
        mm, reg_terms, [], avoid=protected, allow_portals=True, camp_bonus=24.0, beta=beta
    )
    if st is None:
        return None

    children: dict[int, list[int]] = st["children"]
    parent: dict[int, int | None] = st["parent"]
    portal_edges: set[tuple[int, int]] = st["portal_edges"]
    tree_nodes: set[int] = st["tree_nodes"]

    # Compute subtree step count & deepest badge depth for every node in tree
    sub_size: dict[int, int] = {}
    max_rem_depth: dict[int, int] = {}

    def dfs_metrics(u: int) -> tuple[int, int]:
        sz = 0 if u == mm.start_tile else 1
        md = 0
        for c in children.get(u, ()):
            step_w = 0 if (u, c) in portal_edges else 1
            csz, cmd = dfs_metrics(c)
            sz += csz
            if cmd + step_w > md:
                md = cmd + step_w
        sub_size[u] = sz
        max_rem_depth[u] = md
        return sz, md

    dfs_metrics(mm.start_tile)

    # Extract heavy trunk from start_tile (prioritizing swift_nodes first if present!)
    trunk = [mm.start_tile]
    cur = mm.start_tile
    while children.get(cur):
        chs = children[cur]
        # Prefer child whose subtree contains an unvisited swift_node, else largest sub_size
        def ch_key(c: int) -> tuple[int, int, int]:
            has_sw = int(bool(swift_nodes) and any(
                sw == c or sw in nx.descendants_at_distance(nx.DiGraph(children), c, d)
                for sw in swift_nodes for d in range(12)
            )) if False else 0
            return (sub_size[c], max_rem_depth[c], -c)

        # Exact subtree-contains-swift check
        def has_swift_in_sub(node: int) -> bool:
            if node in swift_nodes:
                return True
            return any(has_swift_in_sub(ch) for ch in children.get(node, ()))

        nxt = max(chs, key=lambda c: (int(has_swift_in_sub(c)), sub_size[c], max_rem_depth[c], -c))
        if (cur, nxt) in portal_edges:
            break
        trunk.append(nxt)
        cur = nxt

    s = launch_single_trunk_relay(mm, trunk, relay_swift=relay_swift, early_patrol=True)
    if s is None:
        return None

    # Track exclusive branch ownership: `branch_owner[head_node] = team_id`
    # Once a team claims a head_node, if it advances to a single child, ownership transfers
    # to that child (`0f` OTM continuation!); at a fork (`>=2` children), the team keeps the
    # DEEPEST child (or shortest twig if another team has MORE banked AP to blast the deep spine!!).
    camps_set = set(mm.camps)
    deadline = min(mm.s2_end, mm.playable_days)

    while s.s.day <= deadline and not s.eng.has_bagua(s.s):
        for _ in range(72):
            if s.eng.has_bagua(s.s):
                break
            occ = s.s.occupied_tiles

            # First: immediately execute any free portal hop `(u, v) in portal_edges` where `u in occ` and `v not in occ`!
            hopped = False
            for u, v in sorted(portal_edges):
                if u in occ and v not in occ:
                    # Prefer team already standing on `u`, else nearest team with AP
                    t_cands = sorted(
                        (t.team_id for t in s.s.teams if t.unlocked),
                        key=lambda tid: (s.s.team(tid).tile_id != u, s.occ_portal_plan(s.s.team(tid).tile_id, u)[0]),
                    )
                    for tid in t_cands[:1]:
                        if s.fixed_teleport(tid, u, wait_days_if_needed=False):
                            hopped = True
                            break
                if hopped:
                    break
            if hopped:
                continue

            # Find all open frontier heads of the Steiner tree: `v in tree_nodes - occ` with `parent[v] in occ`
            open_heads = [
                v for v in tree_nodes
                if v not in occ and v != mm.start_tile and parent.get(v) in occ
                and (parent.get(v), v) not in portal_edges
            ]
            if not open_heads:
                break

            # Also grab any 0-detour adjacent Stage-1 camp right next to a team's current tile!
            camp_grabbed = False
            for tm in s.s.teams:
                if not tm.unlocked:
                    continue
                adj_c = [
                    c for c in mm.G[tm.tile_id]
                    if c in camps_set and c not in occ and s.can_afford_now(tm.team_id, c)
                ]
                if adj_c and s.move_and_resolve(tm.team_id, adj_c[0], wait_days_if_needed=False):
                    camp_grabbed = True
                    break
            if camp_grabbed:
                continue

            # Match `open_heads` to teams with available AP today!
            # Key rule: NEVER let a distant team pay >0 OTM to steal a head that a team is ALREADY standing adjacent to
            # UNLESS the adjacent team has 0 AP today AND the head is on the critical path (`max_rem_depth >= 12`)
            # AND the jumping team has >= 12 banked AP (true fork/trunk relay!).
            avail_teams = [t.team_id for t in s.s.teams if t.unlocked and s.team_ap_avail(t.team_id) > 0]
            if not avail_teams:
                break

            # Order heads by critical-path depth descending (`max_rem_depth[h]`)
            open_heads.sort(key=lambda h: (-max_rem_depth[h], -sub_size[h], h))

            acted = False
            for h in open_heads:
                # Check if any team is ALREADY adjacent to `h` (0 OTM!)
                adj_teams = [
                    tid for tid in (t.team_id for t in s.s.teams if t.unlocked)
                    if h in mm.G[s.s.team(tid).tile_id]
                ]
                adj_with_ap = [tid for tid in adj_teams if tid in avail_teams]
                if adj_with_ap:
                    chosen_t = max(adj_with_ap, key=lambda tid: s.team_ap_avail(tid))
                    ok_now, _, _ = s.can_afford_occ_portal_now(chosen_t, h)
                    if ok_now and s.execute_occ_portal_capture(chosen_t, h, wait_days_if_needed=False):
                        acted = True
                        break
                    continue

                # If an adjacent team exists (0 AP left today), should another team relay past it, or wait for tomorrow?
                if adj_teams:
                    # Only relay past an out-of-AP pioneer if jumping team has >= 12 banked AP AND OTM <= 80f AND critical depth >= 14!
                    relay_cands = []
                    for tid in avail_teams:
                        if s.team_ap_avail(tid) >= 12 and max_rem_depth[h] >= 14:
                            ok_now, mv_c, _ = s.can_afford_occ_portal_now(tid, h)
                            otm_c = mv_c - s.eng.move_food_cost(s.s, h)
                            if ok_now and otm_c <= 80:
                                relay_cands.append((otm_c, -s.team_ap_avail(tid), tid))
                    if relay_cands:
                        relay_cands.sort()
                        if s.execute_occ_portal_capture(relay_cands[0][2], h, wait_days_if_needed=False):
                            acted = True
                            break
                    continue

                # Otherwise `h` is an exposed FORK / TWIG head with NO team standing adjacent to it!
                # Assign the best available team (preferring lowest OTM + sufficient AP; if `max_rem_depth[h]` is deep,
                # strongly prefer a team with high banked AP!).
                fork_cands = []
                for tid in avail_teams:
                    ok_now, mv_c, _ = s.can_afford_occ_portal_now(tid, h)
                    if not ok_now:
                        continue
                    # Don't pull a team away if it is currently adjacent to ANOTHER open head!
                    pos_t = s.s.team(tid).tile_id
                    if any(oh != h and oh in mm.G[pos_t] for oh in open_heads):
                        continue
                    otm_c = mv_c - s.eng.move_food_cost(s.s, h)
                    ap_t = s.team_ap_avail(tid)
                    sc_f = otm_c - (4.0 * ap_t if max_rem_depth[h] >= 10 else 0.5 * ap_t)
                    fork_cands.append((sc_f, tid))
                if fork_cands:
                    fork_cands.sort()
                    if s.execute_occ_portal_capture(fork_cands[0][1], h, wait_days_if_needed=False):
                        acted = True
                        break

            if not acted:
                break

        if s.eng.has_bagua(s.s):
            return s
        if s.s.day >= deadline:
            return None
        s.end_day()

    return s if s.eng.has_bagua(s.s) else None


def generate_opening_camp_portfolio(
    mm: MapModel,
    *,
    max_keep: int = 8,
    verbose: bool = True,
) -> list[tuple[float, str, SimSession]]:
    """Generate and rank a diverse map-agnostic portfolio of post-camp (`15/15` camps!) states."""
    protected = reserved_buff_landmarks(mm)
    home = mm.comp_nodes[mm.start_comp]
    gates = gateways(mm)
    total_surplus = compute_total_map_surplus_exp(mm)

    prebagua_candidates: list[tuple[str, SimSession]] = []

    # -------------------------------------------------------------------------
    # Family 0: Exact Portal-Contracted Steiner Tree + Dynamic Fork-Relay & AP-Banking!
    # -------------------------------------------------------------------------
    d_st_notp = mm.bfs_dist(mm.start_tile, use_tp=False)
    near_swifts = [w for w, _ in mm.swift_towers if d_st_notp.get(w, 999) <= 8]
    swift_subsets: list[tuple[str, set[int]]] = [("sw_none", set())]
    for idx_sw, w in enumerate(near_swifts):
        swift_subsets.append((f"sw{idx_sw}", {w}))

    # Also find Stage-1 camps within <= 3 steps of any badge
    near_badge_camps = sorted(
        c for c in mm.camps
        if min((mm.bfs_dist(c, use_tp=True).get(b, 999) for b in mm.badges), default=999) <= 6
    )
    camp_subsets: list[tuple[str, set[int]]] = [("c0", set())]
    if near_badge_camps:
        camp_subsets.append(("c_near", set(near_badge_camps[:2])))

    for sw_tag, sw_set in swift_subsets:
        for c_tag, c_set in camp_subsets:
            for beta in (1.0, 1.6, 2.2):
                for r_sw in ((False, True) if sw_set else (False,)):
                    sb_st = run_dynamic_steiner_prebagua(
                        mm, swift_nodes=sw_set, extra_camps=c_set, beta=beta, relay_swift=r_sw
                    )
                    if sb_st is not None:
                        prebagua_candidates.append((f"f0_steiner_{sw_tag}_{c_tag}_b{beta}_r{int(r_sw)}", sb_st))

    # -------------------------------------------------------------------------
    # Family 1: Single-Gateway Relay -> 2 Mainland Teams + 1 Island Team (or Return-Portal 2 Island + 1 Mainland)
    # -------------------------------------------------------------------------
    for g_idx, gate in enumerate(gates):
        dst = mm.portals[gate]
        away = set(mm.bfs_dist(dst))
        away_badges = sorted(mm.badge_set & away)
        home_badges = sorted(mm.badge_set & home)
        if not away_badges or not home_badges:
            continue

        approaches = list(delayed_approaches(mm, gate))
        if not approaches:
            approaches = [(nx.shortest_path(mm.G, mm.start_tile, gate), None)]

        # Pick top 2 distinct approaches (preferring Swift tower inclusion)
        approaches.sort(key=lambda pair: (not bool(set(pair[0]) & set(dict(mm.swift_towers))), len(pair[0])))
        for ap_idx, (road, _) in enumerate(approaches[:2]):
            for relay_sw in (False, True):
                s_d1 = launch_single_trunk_relay(mm, road, relay_swift=relay_sw, early_patrol=True)
                if s_d1 is None:
                    continue

                # Best Island badge tour from dst (with optional near Stage-1 camp on Island!)
                away_camps = sorted(away & set(mm.camps), key=lambda c: mm.bfs_dist(dst)[c])
                best_away_ord = min(
                    permutations(away_badges),
                    key=lambda row: sum(mm.bfs_dist(a)[b] for a, b in zip((dst, *row), row)),
                )
                sea_variants: list[tuple[str, list[int]]] = [("pure", list(best_away_ord))]
                if away_camps:
                    c_near = away_camps[0]
                    # Insert c_near at minimum-detour slot in best_away_ord
                    best_ins = min(
                        range(len(best_away_ord) + 1),
                        key=lambda k: (
                            mm.bfs_dist(dst if k == 0 else best_away_ord[k - 1])[c_near]
                            + (mm.bfs_dist(c_near)[best_away_ord[k]] if k < len(best_away_ord) else 0)
                            - (
                                mm.bfs_dist(dst if k == 0 else best_away_ord[k - 1])[best_away_ord[k]]
                                if k < len(best_away_ord)
                                else 0
                            )
                        ),
                    )
                    sea_with_c = list(best_away_ord[:best_ins]) + [c_near] + list(best_away_ord[best_ins:])
                    sea_variants.append(("icamp", sea_with_c))

                # Best Mainland badge order from gate
                best_home_ord = min(
                    permutations(home_badges),
                    key=lambda row: sum(mm.bfs_dist(a)[b] for a, b in zip((gate, *row), row)),
                )
                near_home_camps = sorted(home & set(mm.camps), key=lambda c: mm.bfs_dist(gate)[c])

                for sea_tag, sea_stops in sea_variants:
                    for beta in (0.9, 1.3):
                        # Subfamily 1A: 1 Land (T1) + 1 Sea (T2), T0 banks AP or grabs nearest home Stage-1 camp!
                        for h_camp in (near_home_camps[:1] if near_home_camps else []) + [None]:
                            s = s_d1.clone()
                            occ = set(s.s.occupied_tiles)
                            rem_trunk = [v for v in road if v not in occ]
                            sea_tr = _build_weighted_trail(
                                mm, dst, sea_stops, occ | set(rem_trunk),
                                blocked=protected, pre_bagua=True, beta=beta,
                            )
                            main_stops = ([h_camp] if h_camp is not None else []) + list(best_home_ord)
                            land_tr = _build_weighted_trail(
                                mm, s.s.team(1).tile_id, main_stops, occ | set(rem_trunk),
                                blocked=protected, pre_bagua=True, beta=beta,
                            )
                            if sea_tr and land_tr:
                                full_sea = [s.s.team(2).tile_id] + rem_trunk + sea_tr
                                roads_map: dict[int, list[int]] = {2: full_sea, 1: land_tr}
                                if play_roads_ap_banked(s, roads_map, deadline=min(mm.s2_end, mm.playable_days)):
                                    tag = f"f1a_g{g_idx}_a{ap_idx}_rsw{int(relay_sw)}_{sea_tag}_hc{int(h_camp is not None)}_b{beta}"
                                    prebagua_candidates.append((tag, s))

                        # Subfamily 1B: TRUE 3-TEAM SPLIT (T1 takes 3 home badges, T0 branches to the farthest/separate home badge!)
                        if len(home_badges) >= 2:
                            for split_k in (len(home_badges) - 1, len(home_badges) // 2):
                                part1 = list(best_home_ord[:split_k])
                                part0 = list(best_home_ord[split_k:])
                                if near_home_camps:
                                    part1 = [near_home_camps[0]] + part1
                                s = s_d1.clone()
                                occ = set(s.s.occupied_tiles)
                                rem_trunk = [v for v in road if v not in occ]
                                sea_tr = _build_weighted_trail(
                                    mm, dst, sea_stops, occ | set(rem_trunk),
                                    blocked=protected, pre_bagua=True, beta=beta,
                                )
                                land1_tr = _build_weighted_trail(
                                    mm, s.s.team(1).tile_id, part1, occ | set(rem_trunk),
                                    blocked=protected, pre_bagua=True, beta=beta,
                                )
                                if sea_tr and land1_tr:
                                    land0_tr = _build_weighted_trail(
                                        mm, s.s.team(0).tile_id, part0,
                                        occ | set(rem_trunk) | set(land1_tr),
                                        blocked=protected, pre_bagua=True, beta=beta,
                                    )
                                    if land0_tr:
                                        full_sea = [s.s.team(2).tile_id] + rem_trunk + sea_tr
                                        roads_map = {2: full_sea, 1: land1_tr, 0: land0_tr}
                                        if play_roads_ap_banked(s, roads_map, deadline=min(mm.s2_end, mm.playable_days)):
                                            tag = f"f1b_3t_g{g_idx}_a{ap_idx}_rsw{int(relay_sw)}_{sea_tag}_k{split_k}_b{beta}"
                                            prebagua_candidates.append((tag, s))

        # Subfamily 1C: Return-Portal 3-Team Architecture (especially strong on low-L1/L2 gateways!)
        # T2 crosses `gate -> dst`, sweeps spine to a second portal `p_ret -> p_main`, and takes Mainland badges!
        ret_gates = [
            pa for pa, pb in mm.portals.items()
            if pa in away and pb in home and pa != dst
        ]
        for p_ret in ret_gates:
            p_main = mm.portals[p_ret]
            # Split home_badges between T0 (near `gate`) and T2 (emerging at `p_main`)!
            t0_home = [b for b in home_badges if mm.bfs_dist(gate)[b] < mm.bfs_dist(p_main)[b]]
            t2_home = [b for b in home_badges if b not in t0_home]
            if not t2_home:
                continue
            # Split away_badges between T2 (on spine `dst -> p_ret`) and T1 (off-spine twigs!)
            d_dst = mm.bfs_dist(dst)
            d_ret = mm.bfs_dist(p_ret)
            span = d_dst[p_ret]
            t2_away = sorted(
                [b for b in away_badges if d_dst[b] + d_ret[b] <= span + 8],
                key=lambda b: d_dst[b],
            )
            t1_away = sorted(
                [b for b in away_badges if b not in t2_away],
                key=lambda b: d_dst[b],
            )
            if not t1_away and len(t2_away) >= 2:
                # Let T1 take the largest-detour away badge so T2 reaches p_ret faster
                worst_b = max(away_badges, key=lambda b: d_dst[b] + d_ret[b] - span)
                t1_away = [worst_b]
                t2_away = [b for b in t2_away if b != worst_b]

            road0 = approaches[0][0]
            s_d1 = launch_single_trunk_relay(mm, road0, relay_swift=False, early_patrol=True)
            if s_d1 is None:
                continue
            for beta in (1.0, 1.4):
                s = s_d1.clone()
                occ = set(s.s.occupied_tiles)
                rem_trunk = [v for v in road0 if v not in occ]

                t2_home_ord = list(
                    min(
                        permutations(t2_home),
                        key=lambda row: sum(mm.bfs_dist(a)[b] for a, b in zip((p_main, *row), row)),
                    )
                )
                # Include near camp next to p_main if <= 4 steps away!
                near_pm_camps = [c for c in (home & set(mm.camps)) if mm.bfs_dist(p_main)[c] <= 4]
                t2_stops = t2_away + [p_ret, p_main] + near_pm_camps[:1] + t2_home_ord
                t2_tr = _build_weighted_trail(
                    mm, dst, t2_stops, occ | set(rem_trunk),
                    blocked=protected, pre_bagua=True, beta=beta, junction_lookahead=False,
                )
                if not t2_tr:
                    continue

                away_camps = [c for c in (away & set(mm.camps)) if mm.bfs_dist(dst)[c] <= 10]
                t1_stops = away_camps[:1] + t1_away
                t1_tr = _build_weighted_trail(
                    mm, dst, t1_stops, occ | set(rem_trunk) | set(t2_tr),
                    blocked=protected, pre_bagua=True, beta=beta,
                )
                roads_map = {2: [s.s.team(2).tile_id] + rem_trunk + t2_tr}
                if t1_tr and t1_stops:
                    roads_map[1] = [s.s.team(1).tile_id] + [v for v in road0 if v not in occ] + [dst] + t1_tr[1:]
                if t0_home:
                    near_g_camps = [c for c in (home & set(mm.camps)) if mm.bfs_dist(gate)[c] <= 14]
                    t0_stops = near_g_camps[:1] + t0_home
                    t0_tr = _build_weighted_trail(
                        mm, s.s.team(0).tile_id, t0_stops,
                        occ | set(rem_trunk) | set(t2_tr),
                        blocked=protected, pre_bagua=True, beta=beta,
                    )
                    if not t0_tr:
                        continue
                    roads_map[0] = t0_tr

                if play_roads_ap_banked(s, roads_map, deadline=min(mm.s2_end, mm.playable_days)):
                    tag = f"f1c_ret_{gate}_{p_ret}_b{beta}"
                    prebagua_candidates.append((tag, s))

    # -------------------------------------------------------------------------
    # Family 2: Dual-Wing Day-1 Split (when >=2 gates / 2 Swift towers exist)
    # -------------------------------------------------------------------------
    if len(gates) >= 2:
        for pri_i, sec_i in ((0, 1), (1, 0)):
            g_pri, g_sec = gates[pri_i], gates[sec_i]
            ap_pri = list(delayed_approaches(mm, g_pri))
            ap_sec = list(delayed_approaches(mm, g_sec))
            if not ap_pri or not ap_sec:
                continue
            r_pri = ap_pri[0][0]
            r_sec = ap_sec[0][0]
            s_dw = launch_dual_wing_day1(mm, r_pri, r_sec)
            if s_dw is None:
                continue
            dst_pri = mm.portals[g_pri]
            away = set(mm.bfs_dist(dst_pri))
            away_badges = sorted(mm.badge_set & away)
            home_badges = sorted(mm.badge_set & home)
            # Assign home_badges closer to T0's wing to T0, rest to T1!
            pos0 = s_dw.s.team(0).tile_id
            pos1 = s_dw.s.team(1).tile_id
            t0_hb = [b for b in home_badges if mm.bfs_dist(pos0)[b] + 4 < mm.bfs_dist(g_pri)[b]]
            t1_hb = [b for b in home_badges if b not in t0_hb]
            if not t0_hb or not t1_hb:
                continue
            s = s_dw.clone()
            occ = set(s.s.occupied_tiles)
            rem_pri = [v for v in r_pri if v not in occ]
            best_away_ord = min(
                permutations(away_badges),
                key=lambda row: sum(mm.bfs_dist(a)[b] for a, b in zip((dst_pri, *row), row)),
            )
            t1_ord = min(
                permutations(t1_hb),
                key=lambda row: sum(mm.bfs_dist(a)[b] for a, b in zip((g_pri, *row), row)),
            )
            t0_ord = min(
                permutations(t0_hb),
                key=lambda row: sum(mm.bfs_dist(a)[b] for a, b in zip((pos0, *row), row)),
            )
            sea_tr = _build_weighted_trail(mm, dst_pri, list(best_away_ord), occ | set(rem_pri), blocked=protected, pre_bagua=True)
            l1_tr = _build_weighted_trail(mm, pos1, list(t1_ord), occ | set(rem_pri), blocked=protected, pre_bagua=True)
            l0_tr = _build_weighted_trail(mm, pos0, list(t0_ord), occ | set(rem_pri) | set(l1_tr or ()), blocked=protected, pre_bagua=True)
            if sea_tr and l1_tr and l0_tr:
                roads_map = {
                    2: [s.s.team(2).tile_id] + rem_pri + sea_tr,
                    1: l1_tr,
                    0: l0_tr,
                }
                if play_roads_ap_banked(s, roads_map, deadline=min(mm.s2_end, mm.playable_days)):
                    prebagua_candidates.append((f"f2_dualwing_{pri_i}_{sec_i}", s))

    # Deduplicate pre-Bagua states and rank by pre-Bagua snapshot quality
    uniq_pre: dict[tuple, tuple[float, str, SimSession]] = {}
    for tag, sim_b in prebagua_candidates:
        sn = snapshot(sim_b)
        sig = (
            sim_b.s.day,
            frozenset(sim_b.s.occupied_tiles),
            tuple(t.tile_id for t in sim_b.s.teams),
        )
        # Score pre-Bagua state: lower tax + lower otm + lower access - camp food - banked AP bonus
        banked_ap = sum(sim_b.team_ap_avail(t.team_id) for t in sim_b.s.teams)
        pre_sc = sn["camp"] - sn["tax"] - sn["otm"] - 0.85 * sn["access"] + 18.0 * banked_ap - 120.0 * sim_b.s.day
        prev = uniq_pre.get(sig)
        if prev is None or pre_sc > prev[0]:
            uniq_pre[sig] = (pre_sc, tag, sim_b)

    ranked_pre = sorted(uniq_pre.values(), key=lambda x: -x[0])
    if verbose:
        print(f"[lv190_opening] Generated {len(prebagua_candidates)} raw -> {len(ranked_pre)} unique Bagua states.", flush=True)
        for sc, tg, sb in ranked_pre[:10]:
            sn = snapshot(sb)
            ap_str = [sb.team_ap_avail(t.team_id) for t in sb.s.teams]
            print(
                f"  Bagua {tg:38s} | D{sb.s.day:2d} | PreCl={sn['pre_claims']:3d} Tax={sn['tax']:4d} "
                f"OTM={sn['otm']:4d} Low={sn['low']:5.1f} Camp={sn['camp']:4d} AP={ap_str}",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Stage 1B: Run Post-Bagua S1/S2 Camp Sprint on top unique Bagua states!
    # Also include `corridors` style camp tours (`assignments` + `pave` with `reserve=supply_towers`)
    # so we strictly dominate any existing baseline!
    # -------------------------------------------------------------------------
    post_camp_pool: dict[tuple, tuple[float, str, SimSession]] = {}

    for _, tg, sb in ranked_pre[:14]:
        for beta, rep_m, hr in ((0.85, 1.15, True), (1.25, 1.35, True), (1.0, 1.15, False)):
            after_c = run_postbagua_camp_sprint(sb, beta=beta, repeat_mult=rep_m, hurry_s1=hr)
            if after_c is None:
                continue
            ceil_exp = estimate_ceiling_exp(after_c, total_surplus)
            sig = (
                after_c.s.day,
                after_c.camp_food_gained,
                frozenset(after_c.s.occupied_tiles),
                tuple(t.tile_id for t in after_c.s.teams),
            )
            full_tg = f"{tg}_cs(b{beta},r{rep_m},h{int(hr)})"
            prev = post_camp_pool.get(sig)
            if prev is None or ceil_exp > prev[0]:
                post_camp_pool[sig] = (ceil_exp, full_tg, after_c)

    # Also test `camp_tours.assignments + pave(reserve=all_buff_towers)` on compatible Bagua states
    from solver.macro.camp_tours import assignments, pave
    all_buff_towers = sorted(dict(mm.supply_towers + mm.wm_towers))
    for _, tg, sb in ranked_pre[:10]:
        try:
            job_iter = list(assignments(sb, return_markets=True))
        except Exception:
            job_iter = []
        for p_idx, jobs in enumerate(job_iter[:3]):
            for urg, drn in ((1.0, 0.25), (0.6, 0.25)):
                paved = pave(sb.clone(), jobs, urgency=urg, drain=drn, hurry=True, reserve=all_buff_towers, repeat=1.0)
                if paved is None:
                    continue
                ceil_exp = estimate_ceiling_exp(paved, total_surplus)
                sig = (
                    paved.s.day,
                    paved.camp_food_gained,
                    frozenset(paved.s.occupied_tiles),
                    tuple(t.tile_id for t in paved.s.teams),
                )
                full_tg = f"{tg}_ct(p{p_idx},u{urg})"
                prev = post_camp_pool.get(sig)
                if prev is None or ceil_exp > prev[0]:
                    post_camp_pool[sig] = (ceil_exp, full_tg, paved)

    out_ranked = sorted(post_camp_pool.values(), key=lambda x: -x[0])
    if verbose:
        print(f"[lv190_opening] Built {len(out_ranked)} unique 15-camp states. Top candidates:", flush=True)
        for ceil_e, tg, sc_sim in out_ranked[:max_keep]:
            sn = snapshot(sc_sim)
            print(
                f"  PostCamp {tg:46s} | Ceil={ceil_e:8.2f} | D{sn['day']:2d} | Camp={sn['camp']:4d} "
                f"Tax={sn['tax']:4d} OTM={sn['otm']:4d} Low={sn['low']:5.1f} Access={sn['access']:5.1f}",
                flush=True,
            )
    return out_ranked[:max_keep]
