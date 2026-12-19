"""Collect pre-Bagua scroll drops under merit, and distribute remote bosses."""

from __future__ import annotations

from itertools import pairwise, permutations
from random import Random

from solver.opening.joint_plan import WalkBid, dispatch, priced_tree
from solver.opening.junction import _trails


def refill_bids(m, seed, rounds):
    """Find refill gates close to existing badge corridors from map data."""
    rng = Random(seed)
    ranks = sorted(m.scroll_bosses, key=lambda u: min(m.bfs_dist(u, True)[v] for v in m.badge_set))
    if not ranks or not 0 < len(m.badge_bosses) <= 6:
        return
    for turn in range(rounds):
        refill = ranks[(turn // 3) % len(ranks)]
        for tower, _ in m.wm_towers:
            d = m.bfs_dist(tower, True)
            ends = sorted(m.badge_set - set(m.badge_bosses), key=lambda u: (-d[u], u))
            remote = sorted(m.badge_bosses, key=lambda u: (-d[u], u))
            if not ends:
                continue
            for terminal in (ends[turn % len(ends)], remote[turn % len(remote)]):
                order = min(
                    permutations(m.badge_bosses),
                    key=lambda seq: sum(m.bfs_dist(a, True)[b] for a, b in pairwise(seq)),
                )
                yield WalkBid(
                    tower,
                    terminal,
                    (refill, *order),
                    0,
                    repeat=(1.0, 1.4, 0.75)[turn % 3],
                    reserve=(0.0, 5.0, 2.0)[turn % 3],
                    noise=turn % 3,
                    seed=seed + turn,
                    camps=rng.choice((9.0, 12.0, 18.0)),
                )


def _legs(start, tid, stops):
    """Label merit tours by last tile, consumed charges and remaining scrolls."""
    m = start.mm
    at = start.s.team(tid).tile_id
    credit = start.team_wm_remaining(tid)
    cap = m.d.movement_rules["teleport_scroll"]["max_per_season"]
    cost = {}
    for u in [at, *stops]:
        for v in stops:
            if u != v:
                base, commands = start.occ_portal_plan(u, v)
                if commands is not None:
                    cost[u, v] = (
                        base,
                        sum(k == "TP" for k, _ in commands)
                        * int(m.eng.policy.fixed_teleport.strategic_buff_counts_consumed),
                    )
    states = {(frozenset(), at, credit, start.s.teleport_scrolls): (0, ())}
    for _ in stops:
        nxt = {}
        for (seen, u, left, scrolls), (food, actions) in states.items():
            for v in stops:
                if v in seen:
                    continue
                # The feature being tested is an actual drop before Bagua.
                if not seen and v not in m.scroll_bosses:
                    continue
                options = []
                if scrolls:
                    options.append((0, 0, 1))
                if (u, v) in cost:
                    options.append((*cost[u, v], 0))
                for fee, hops, fly in options:
                    if left <= hops:
                        continue
                    key = (
                        seen | {v},
                        v,
                        left - 1 - hops,
                        min(cap, scrolls - fly + (v in m.scroll_bosses)),
                    )
                    candidate = (food + fee, actions + ((v, fly),))
                    if key not in nxt or candidate < nxt[key]:
                        nxt[key] = candidate
        states = nxt
    loss = m.max_normal_wm / m.marginal_ev_cutoff
    return sorted(
        (food - rem * loss - stock * 270, actions)
        for (_, _, rem, stock), (food, actions) in states.items()
    )


def exits(start, tid, bid, *, keep=2):
    """Compare full merit coverage with a local crew taking an outlying boss."""
    m = start.mm
    other = [t.team_id for t in start.s.teams if t.team_id != tid]
    local = min(
        (
            (start.occ_portal_plan(start.s.team(t).tile_id, u)[0], t, u)
            for u in m.badge_bosses
            for t in other
        ),
        default=None,
    )
    for skip in [None, local] if local and local[0] <= 120 else [None]:
        sim = start.clone()
        if skip and not sim.execute_occ_portal_capture(skip[1], skip[2], wait_days_if_needed=True):
            continue
        if not sim.execute_occ_portal_capture(tid, bid.tower, wait_days_if_needed=True):
            continue
        goals = [u for u in bid.bosses if u not in sim.s.occupied_tiles]
        alternatives = _legs(sim, tid, goals)
        for _, actions in alternatives[:keep]:
            b = sim.clone()
            for u, fly in actions:
                ok = b.scroll_and_resolve if fly else b.execute_occ_portal_capture
                if not ok(tid, u, wait_days_if_needed=True):
                    break
            else:
                if b.eng.has_bagua(b.s) and b.team_has_wm(tid):
                    yield b, {"legs": actions, "unboosted": skip}


def refill_openings(blank, bid, *, keep=2):
    """In-memory generation only, from the supplied new account."""
    m = blank.mm
    option = priced_tree(m, bid)
    if not option:
        return
    tree, anchors, price = option
    tips = anchors[bid.tower], anchors[bid.terminal]
    if tips[0] == tips[1]:
        return
    pairs = list(_trails(tree, m.start_tile, tips))

    def rank(pair):
        a, b = map(set, pair)
        return max(len(a - b), len(b - a)) + 0.1 * abs(len(a) - len(b))

    for j, pair in enumerate(sorted(pairs, key=rank)[:keep]):
        for front in (0, 1):
            result = dispatch(blank, pair, front=front, hold=0, jump=False, spawn_early=j % 2 == 1)
            if not result:
                continue
            s, tid = result
            for b, info in exits(s, tid, bid, keep=2):
                yield b, dict(**info, front=front, price=price, tree=len(tree), crew=tid)
