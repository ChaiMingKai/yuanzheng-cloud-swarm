"""Legal D1 launch labels. No preselected corridor or required coincident pair."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from time import perf_counter

import networkx as nx

from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _day1_unlock_amounts


@dataclass
class Birth:
    state: SimSession
    gate: int
    anchors: tuple
    mode: str
    score: float
    deferred: int | None = None


def label(s):
    state = s.s
    return (
        state.day,
        s.purchased,
        state.exp,
        state.current_team_id,
        frozenset(state.occupied_tiles),
        frozenset(state.traded_merchants),
        frozenset(state.activated_teleport_groups),
        frozenset(state.collected_badges),
        state.teleport_scrolls,
        tuple(state.weekly_pool),
        state.weekly_claimed_total,
        s.patrolled_today,
        state.daily_patrol_flags,
        state.conquest_points,
        tuple(
            (
                t.tile_id,
                t.action_times,
                tuple(t.buff_ids),
                tuple((b.source_tile_id, b.remaining) for b in t.strategic_buffs),
            )
            for t in state.teams
        ),
    )


def unlock(s, team, *, frontier=None):
    """Buy just through the next unlock, spending the balance on the last one."""
    lo, hi = _day1_unlock_amounts(s.mm)
    unit = s.d.levels["exp_per_level"]
    count = len(s.s.teams)
    left = s.mm.purchase_exp - s.purchased
    if count not in (1, 2) or team >= count:
        return False
    buy = ((lo - s.s.exp + unit - 1) // unit) * unit if count == 1 else left
    if not 0 < buy <= left or buy % unit:
        return False
    if count == 1 and not lo <= s.s.exp + buy < hi:
        return False
    if count == 2 and s.s.exp + buy < hi:
        return False
    if frontier is not None and not s.step_onto_frontier(team, frontier):
        return False
    s.buy_level(team, buy)
    return len(s.s.teams) == count + 1


def gateways(m):
    home = set(m.bfs_dist(m.start_tile))
    badges = home & m.badge_set

    def key(u):
        d = m.bfs_dist(u)
        other = m.bfs_dist(m.portals[u])
        return (
            d[m.start_tile],
            min((d[v] for v in badges), default=0),
            tuple(sorted(other[b] for b in m.badges if b in other)),
        )

    return sorted(
        (u for u, v in m.portals.items() if u in home and v not in home), key=key
    )


def _walk(s, team, road, limit):
    done = 0
    for u in road:
        if done == limit or u in s.s.occupied_tiles:
            break
        if u in dict(s.mm.swift_towers) and s.s.team(team).buff("迅疾"):
            break
        if not s.move_and_resolve(team, u, wait_days_if_needed=False):
            break
        done += 1
    return done


def _launch(blank, road, mode, gate, deferred):
    m = blank.mm
    s = blank.clone()
    ap = m.s0.team(0).action_times
    cap = (
        len(road) if mode in ("relay", "fork", "side") else ap if mode == "swift" else 0
    )
    if mode == "stem":
        junction = next(
            (k for k, v in enumerate(road, 1) if v in dict(m.swift_towers)), ap
        )
        cap = min(junction, max(1, ap // 2))
    n = _walk(s, 0, road, cap)
    frontier = mode in ("relay", "fork", "side", "stem")
    if n == len(road) or not unlock(s, 0, frontier=road[n] if frontier else None):
        return
    first = s.s.team(1).tile_id
    second_anchor = 0 if mode == "side" else 1
    n += _walk(s, 1, road[n:], len(road) if mode != "spawn" else 0)
    if n == len(road):
        return
    ahead = road[n] if frontier and second_anchor else None
    if not unlock(s, second_anchor, frontier=ahead):
        return
    second = s.s.team(2).tile_id
    if (
        ahead is not None
        and not s.move_and_resolve(2, ahead, wait_days_if_needed=False)
        and ahead not in m.merchants
    ):
        return
    if mode != "relay":
        # Grow separate fronts only along new ground. An unused crew can
        # still choose an arbitrary destination in the joint tree DP.
        targets = set(m.camps) | m.badge_set | {gate}
        for t in (2, 0, 1):
            here = s.s.team(t).tile_id
            if here not in s.s.occupied_tiles:
                continue
            nearby = m.bfs_dist(here, True)
            goals = targets & nearby.keys()
            if mode == "stem" and t == 0:
                goals = (m.badge_set | set(m.camps)) & m.bfs_dist(here).keys()
            if not goals:
                continue
            goal = gate if t == 2 and gate in nearby else min(goals, key=nearby.get)
            dist = m.bfs_dist(goal, True)
            eligible = set(m.G[here]) - s.s.occupied_tiles - set(m.portals)
            eligible -= set(m.wm_super_targets) | set(
                dict(m.supply_towers + m.wm_towers)
            )
            if eligible and s.team_ap_avail(t):
                v = min(eligible, key=lambda u: (dist[u], m.pre_tax[u], -m.base_exp[u]))
                if dist[v] < dist[here]:
                    _walk(s, t, [v], 1)
    s.end_day()
    if (
        ahead is not None
        and ahead not in s.s.occupied_tiles
        and not s.move_and_resolve(2, ahead, wait_days_if_needed=False)
    ):
        return
    if any(t.tile_id not in s.s.occupied_tiles for t in s.s.teams):
        return
    costs = sum(
        m.pre_tax[u] + max(0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
        for u in s.s.occupied_tiles - m.s0.occupied_tiles
    )
    distances = sorted(m.bfs_dist(gate)[t.tile_id] for t in s.s.teams)
    deferred_cost = m.bfs_dist(first)[deferred] if deferred is not None else 0
    return Birth(
        s,
        gate,
        (first, second),
        mode,
        costs + distances[0] * 42 + distances[1] * 9 + deferred_cost,
        deferred,
    )


def branched_births(m, *, seed, keep=48, deadline=float("inf")):
    """Bounded label DP over purchase timing, parent crew and stem choices."""
    blank = use_named_moves(SimSession(m))
    rng = Random(seed)
    labels = defaultdict(dict)
    gates = gateways(m)
    # Take a round across all entry families before spending time on detours.
    roads = {}
    for gate in gates:
        if perf_counter() >= deadline:
            break
        choices = list(delayed_approaches(m, gate))
        if not choices:
            choices = [(nx.shortest_path(m.G, m.start_tile, gate), None)]
        choices.sort(
            key=lambda pair: (
                not bool(set(pair[0]) & set(dict(m.swift_towers))),
                pair[1] is None,
                len(pair[0]),
                rng.random(),
            )
        )
        roads[gate] = choices[:5]
    for i in range(5):
        for gate, choices in roads.items():
            if i >= len(choices) or perf_counter() >= deadline:
                continue
            road, delayed = choices[i]
            for mode in ("relay", "fork", "side", "swift", "spawn", "stem"):
                if perf_counter() >= deadline:
                    break
                b = _launch(blank, road[1:], mode, gate, delayed)
                if not b:
                    continue
                key = label(b.state)
                bucket = labels[gate, mode]
                prior = bucket.get(key)
                if prior is None or (b.state.s.food, b.state.s.conquest_points) > (
                    prior.state.s.food,
                    prior.state.s.conquest_points,
                ):
                    bucket[key] = b
    groups = [sorted(row.values(), key=lambda b: b.score) for row in labels.values()]
    return [
        r[i]
        for i in range(max(map(len, groups), default=0))
        for r in groups
        if i < len(r)
    ][:keep]
