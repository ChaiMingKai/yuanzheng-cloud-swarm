"""Price independent local and remote badge walks at every possible relay fork."""

from __future__ import annotations

from itertools import pairwise, permutations

import networkx as nx
import numpy as np

from solver.core.named_moves import use_named_moves
from solver.macro.spatial_plan import _connect, _edge_price
from solver.opening.frontier_relay import frontier_relay
from solver.opening.junction import _execute, _trails
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.rush_relay import delayed_approaches


def _pack(rows):
    a = np.full((len(rows), max(map(len, rows))), -1, dtype=np.int64)
    for i, vals in enumerate(rows):
        a[i, : len(vals)] = vals
    return a


def walk_labels(
    m,
    component,
    targets,
    exit_at,
    links=(),
    *,
    block=(),
    credit=0.0,
    split=None,
    budget=0.0,
    backtrack=1.0,
):
    """All possible start labels for one walk with an open end.

    Each fresh cell is charged once. Off the path to exit_at, the walker
    must return. Count later merit crossings along these branches as well.
    """
    held = set(m.badge_bosses) | dict(m.wm_towers).keys()
    blocked = set(m.wm_super_targets) | held | dict(m.supply_towers).keys() | set(block)
    cells = sorted(set(component) - blocked)
    idx = {u: i for i, u in enumerate(cells)}
    keys = sorted(set(targets))
    if not 0 < len(keys) <= 8 or exit_at not in keys or not cells:
        return
    anchors = [sorted(idx[v] for v in (m.G[u] if u in held else [u]) if v in idx) for u in keys]
    if not all(anchors):
        return
    nb = _pack([sorted(idx[v] for v in m.G[u] if v in idx) for u in cells])
    tips = [keys.index(exit_at)] if split is None else [keys.index(exit_at), keys.index(split)]
    fees = _edge_price(
        len(keys),
        tips,
        [(keys.index(a), keys.index(b)) for a, b in links],
        m.eng._move_occupied * backtrack,
        1.0,
        1.0,
    )
    gain = m.marginal_ev_cutoff

    def weight(u):
        if u in m.camps:
            return 0.25
        if u in m.portals:
            return m.post_cost[u] + m.pre_tax[u]
        loss = max(0.0, m.post_cost[u] - m.base_exp[u] / gain)
        return max(
            0.5,
            m.pre_tax[u]
            + loss
            - credit * (6 - m.G.degree(u))
            + budget * (m.post_cost[u] + m.pre_tax[u]),
        )

    values, trace = _connect(np.array([weight(u) for u in cells]), nb, _pack(anchors), fees)

    def unwind(origin):
        if origin not in idx or values[idx[origin]] >= 1e19:
            return
        g = nx.Graph()
        g.add_node(origin)
        stack = [((1 << len(keys)) - 1, idx[origin])]
        tip = None
        while stack:
            mask, j = stack.pop()
            op = int(trace[mask, j])
            if op > 0:
                stack.extend([(op, j), (mask ^ op, j)])
            elif op < 0:
                g.add_edge(cells[j], cells[-op - 1])
                stack.append((mask, -op - 1))
            elif keys[mask.bit_length() - 1] == exit_at:
                tip = cells[j]
        if split is not None:
            if not nx.is_tree(g):
                g = nx.bfs_tree(g, origin).to_undirected()
            return float(values[idx[origin]] - weight(origin)), list(_trails(g, origin, (tip, split)))
        path = nx.shortest_path(g, origin, tip)
        occupied = set(path)
        children = dict(nx.bfs_successors(g, origin))

        def visit(u):
            yield u
            for v in children.get(u, ()):
                if v not in occupied:
                    yield from visit(v)
                    yield u

        road = [v for u in path for v in visit(u)]
        return float(values[idx[origin]] - weight(origin)), road

    return unwind


def frontiers(m, *, alternative=False, camps=1):
    """Choose one gate to cross. The local path can leave anywhere before it."""
    home = m.bfs_dist(m.start_tile)
    near = sorted((home[u], u) for u in m.portals if u in home and m.portals[u] not in home)
    bosses = sorted(m.badge_bosses)
    if not near or not 1 <= len(bosses) <= 4:
        return
    for length, gate in near:
        if length > near[0][0] + 5:
            break
        remote = m.portals[gate]
        far = m.bfs_dist(remote)
        if not set(bosses) <= far.keys() or not m.badge_set <= home.keys() | far.keys():
            continue
        far_goals = m.badge_set & far.keys()
        local_goals = m.badge_set & home.keys()
        remotes = []
        orders = [p for p in permutations(bosses) if p[0] <= p[-1]]
        for order in orders:
            for tip in (order[0], order[-1]):
                labels = walk_labels(m, far, far_goals, tip, pairwise(order), credit=0.35)
                if labels and (part := labels(remote)):
                    remotes.append((*part, tip))
        if not remotes:
            continue
        away, road, tip = min(remotes)
        for tower, _ in m.wm_towers:
            if tower not in home:
                continue
            goals = local_goals | {tower}
            scan = walk_labels(m, home, goals, tower, credit=0.35)
            if not scan or not (base := scan(gate)):
                continue
            around = sorted(
                (min(m.bfs_dist(c).get(v, 999) for v in base[1]), c)
                for c in m.camps
                if c in home and c not in base[1]
            )
            extra = [u for d, u in around if d <= 3][:camps]
            # Reserve a near camp if the added cost is small. Nearby drops
            # otherwise have to be covered by one of the two middle-game crews.
            placed = walk_labels(m, home, goals | set(extra), tower, credit=0.35) if extra else scan
            if not placed:
                continue
            for trunk, delay in delayed_approaches(m, gate):
                if not (set(trunk) & dict(m.swift_towers).keys()):
                    continue
                start = frontier_relay(m, trunk[1:], defer_trade=True)
                if not start:
                    continue
                blank, done = start
                births = [t.tile_id for t in blank.s.teams]
                choices = []
                for k in range(done, len(trunk)):
                    part = placed(trunk[k])
                    if not part:
                        continue
                    local_cost, p = part
                    overlap = set(p[1:]) & set(trunk[k + 1 :])
                    # The local branch may coincide with the remote queue.
                    if alternative and overlap:
                        continue
                    if alternative and k == len(trunk) - 1:
                        continue
                    toll = m.eng._move_occupied * (k - done + len(overlap))
                    reuse = sum(m.pre_tax[v] for v in overlap)
                    choices.append((local_cost + toll - reuse, k, p))
                if not choices:
                    continue
                cost, k, p = min(choices)
                info = {
                    "gate": gate,
                    "tower": tower,
                    "extra": extra,
                    "delay": delay,
                    "births": births,
                    "fork": trunk[k],
                    "tip": tip,
                    "internal_cost": round(cost + away, 2),
                }
                yield use_named_moves(blank), {1: trunk[:k] + p, 2: trunk + road}, info


def relay_openings(m, *, alternative=False, camps=1, far_gate=False, calendar=False):
    seen = set()
    pool = (
        diverted(m, camps=camps, calendar=calendar)
        if far_gate or calendar
        else frontiers(m, alternative=alternative, camps=camps)
    )
    for day2, tasks, info in pool:
        for lead in (1, 2):
            s = day2.clone()
            if not _execute(s, tasks, m.s2_end, lead):
                continue
            if not _execute_phase_b_exact(
                m, s, [(1, info["tower"])], set(m.badge_bosses), allow_scroll=True
            ):
                continue
            key = s.s.day, s.s.food, tuple(t.tile_id for t in s.s.teams), frozenset(s.s.occupied_tiles)
            if key in seen or not m.eng.has_bagua(s.s):
                continue
            seen.add(key)
            yield s, dict(**info, lead=lead, day=s.s.day, otm=s.total_otm, rem=s.s.food)


def diverted(m, *, camps=1, calendar=False):
    """Route to a swift tower, then branch to a different portal.

    Start new labels at the actual second unlock, not at the default
    origin. Only the initial courier moves need be near the first gate.
    """
    home = m.bfs_dist(m.start_tile)
    near = sorted((d, u) for u, d in home.items() if u in m.portals and m.portals[u] not in home)
    if len(near) < 2 or len(m.badge_bosses) > 4 or not m.badge_bosses:
        return
    births = []
    for d, direction in near:
        if d > near[0][0] + 5:
            break
        if calendar:
            for state, merchant in birth_options(m, direction):
                births.append((direction, merchant, use_named_moves(state)))
            continue
        for path, delay in delayed_approaches(m, direction):
            if not delay or not set(path) & dict(m.swift_towers).keys():
                continue
            first = frontier_relay(m, path[1:], defer_trade=True)
            if not first:
                continue
            state, _ = first
            births.append((direction, delay, use_named_moves(state)))
    for length, gate in near:
        if (length <= near[0][0] + 5) != calendar:
            continue
        out = m.portals[gate]
        far = m.bfs_dist(out)
        if not set(m.badge_bosses) <= far.keys() or not m.badge_set <= home.keys() | far.keys():
            continue
        remote = []
        for seq in permutations(m.badge_bosses):
            f = walk_labels(m, far, m.badge_set & far.keys(), seq[-1], pairwise(seq), credit=0.35)
            if f and (part := f(out)):
                remote.append((*part, seq[-1]))
        if not remote:
            continue
        price, away, tip = min(remote)
        for tower, _ in m.wm_towers:
            if tower not in home:
                continue
            required = (home.keys() & m.badge_set) | {tower, gate}
            base = walk_labels(m, home, required, tower, split=gate, credit=0.35)
            if not base:
                continue
            cache = {(): base}
            for direction, delay, state in births:
                if calendar and direction != gate:
                    continue
                origin = state.s.team(2).tile_id
                plan = base(origin)
                if not plan:
                    continue
                paved = {v for p in plan[1][0] for v in p}
                neighbors = sorted(
                    (min(m.bfs_dist(c).get(u, 999) for u in paved), c)
                    for c in m.camps
                    if c in home and c not in paved
                )
                extra = tuple(c for d, c in neighbors if d <= (4 if calendar else 2))[:camps]
                if extra not in cache:
                    cache[extra] = walk_labels(
                        m, home, required | set(extra), tower, split=gate, credit=0.35
                    )
                proposals = cache[extra]
                if not proposals or not (trial := proposals(origin)):
                    continue
                val, branches = trial
                for local, head in branches:
                    shared = len(set(local) & set(head))
                    info = {
                        "gate": gate,
                        "direction": direction,
                        "tower": tower,
                        "extra": extra,
                        "delay": delay,
                        "births": [t.tile_id for t in state.s.teams],
                        "shared": shared,
                        "tip": tip,
                        "internal_cost": round(price + val, 2),
                    }
                    yield state, {1: local, 2: head + away}, info


def birth_options(m, direction, limit=6):
    """Optimize a constrained merchant count through a swiftness tower.

    Expand shortest outward steps for one action budget, retaining the
    best path for every endpoint and distinct merchant set. Verify the
    two unlocks in the engine before pricing the downstream branches.
    """
    root = m.start_tile
    d0 = m.bfs_dist(root)
    dg = m.bfs_dist(direction)
    ap = m.s0.team(0).action_times
    blocks = (
        set(m.wm_super_targets)
        | dict(m.wm_towers).keys()
        | dict(m.supply_towers).keys()
        | m.portals.keys()
    )
    traders = set(m.merchants)
    for speed, extra in m.swift_towers:
        if speed not in d0 or speed not in dg or d0[speed] > ap or d0[speed] + dg[speed] > dg[root] + 3:
            continue
        need = 2 * ap + extra + 1
        delta = m.bfs_dist(speed)
        labels = {(root, ()): (0.0, [])}
        for step in range(1, need + 1):
            more = {}
            for (u, shops), (v, path) in labels.items():
                for w in sorted(m.G[u]):
                    if w in blocks or w in path or w == root:
                        continue
                    if step <= d0[speed] and step + delta[w] != d0[speed]:
                        continue
                    if step > d0[speed] and dg[w] > dg[u]:
                        continue
                    if w in traders and (step <= ap or shops):
                        continue
                    trade = (*shops, w) if w in traders else shops
                    price = m.pre_tax[w] + max(0, m.post_cost[w] - m.base_exp[w] / m.marginal_ev_cutoff)
                    key = (w, trade)
                    result = (v + price, path + [w])
                    if key not in more or result < more[key]:
                        more[key] = result
            labels = more
        seen = set()
        for _, shops, path in sorted(
            (cost + dg[u] * 39, shops, path) for (u, shops), (cost, path) in labels.items()
        ):
            if len(seen) >= limit:
                break
            if (path[-1], shops) in seen:
                continue
            first = frontier_relay(m, path, defer_trade=True)
            if first and first[1] == need:
                seen.add((path[-1], shops))
                yield first[0], shops


def accelerated(m, *, transfer=False):
    """Schedule badge crews around the first camp deadline.

    For each gate, re-solve both arms for different exchange rates between
    permanent loss and food that must be spent before the discount arrives.
    Each local rerouting can reserve a second camp. Optionally transfer
    the end of the remote arm to the carrier while the paving team
    can head to nearby camps sooner.
    """
    home = m.bfs_dist(m.start_tile)
    pairs = sorted((d, u) for u, d in home.items() if u in m.portals and m.portals[u] not in home)
    if not pairs or not 1 <= len(m.badge_bosses) <= 4:
        return
    for distance, gate in pairs:
        if distance > pairs[0][0] + 4:
            break
        far = m.bfs_dist(m.portals[gate])
        if not set(m.badge_bosses) <= far.keys() or not m.badge_set <= home.keys() | far.keys():
            continue
        accepted = {}
        for trunk, deferred in delayed_approaches(m, gate):
            if not deferred or not set(trunk) & dict(m.swift_towers).keys():
                continue
            start = frontier_relay(m, trunk[1:], defer_trade=True)
            if not start:
                continue
            s, done = start
            if done < len(trunk):
                accepted[deferred] = use_named_moves(s), trunk
        if not accepted:
            continue
        towers = sorted((home[t], t) for t, _ in m.wm_towers if t in home)
        cache = set()
        for budget, backtrack in ((0.3, 1.0), (0.6, 2.0), (0.05, 0.8), (0.0, 1.0)):
            arms = []
            for order in permutations(m.badge_bosses):
                f = walk_labels(
                    m,
                    far,
                    m.badge_set & far.keys(),
                    order[-1],
                    pairwise(order),
                    credit=0.4,
                    budget=budget,
                    backtrack=backtrack,
                )
                if f and (arm := f(m.portals[gate])):
                    arms.append((*arm, order))
            if not arms:
                continue
            _, away, order = min(arms)
            for _, tower in towers:
                goals = (home.keys() & m.badge_set) | {tower}

                def build(stops, tower=tower, budget=budget, backtrack=backtrack, gate=gate):
                    f = walk_labels(
                        m, home, stops, tower, credit=0.4, budget=budget, backtrack=backtrack
                    )
                    if f:
                        return f(gate)

                first = build(goals)
                if not first:
                    continue
                camps = sorted(
                    (min(m.bfs_dist(c).get(v, 999) for v in first[1]), c) for c in m.camps if c in home
                )
                extra = [c for d, c in camps if d <= 4][:2]
                for k in range(1, len(extra) + 1):
                    part = build(goals | set(extra[:k]))
                    if not part:
                        continue
                    _, local = part
                    key = (tower, frozenset(local), frozenset(away))
                    if key in cache:
                        continue
                    cache.add(key)
                    for deferred, (blank, trunk) in accepted.items():
                        paths = {1: trunk + local[1:], 2: trunk + away}
                        if transfer:
                            if k > 1:
                                continue
                            for s, detail in remote_handoff(blank, paths, tower):
                                info = {
                                    "gate": gate,
                                    "tower": tower,
                                    "extra": extra[:k],
                                    "delay": deferred,
                                    "births": [t.tile_id for t in blank.s.teams],
                                    "budget": budget,
                                    "backtrack": backtrack,
                                    "day": s.s.day,
                                    "otm": s.total_otm,
                                    "rem": s.s.food,
                                }
                                yield s, info | detail
                            continue
                        for lead in (1, 2):
                            s = blank.clone()
                            if not _execute(s, paths, m.s1_end, lead):
                                continue
                            if not _execute_phase_b_exact(
                                m, s, [(1, tower)], set(m.badge_bosses), allow_scroll=True
                            ):
                                continue
                            if s.s.day > m.s1_end or not m.eng.has_bagua(s.s):
                                continue
                            info = {
                                "gate": gate,
                                "tower": tower,
                                "extra": extra[:k],
                                "delay": deferred,
                                "lead": lead,
                                "births": [t.tile_id for t in blank.s.teams],
                                "budget": budget,
                                "backtrack": backtrack,
                                "day": s.s.day,
                                "otm": s.total_otm,
                                "rem": s.s.food,
                            }
                            yield s, info


def remote_handoff(blank, paths, tower):
    """Let the active carrier build the final remote leg and claim its boss.

    The first scroll is used at the other end of the badge chain. Retain
    one charge for the later scroll-boss harvest. Compare the savings in
    repeat walking to the lower immediate bonus on the new approach.
    """
    m = blank.mm
    a, b = paths[1], paths[2]
    bosses = set(m.badge_bosses)
    if not 2 <= len(bosses) <= 4:
        return
    tip = next((v for v in sorted(bosses) if b[-1] in m.G[v]), None)
    if tip is None:
        return
    room = dict(m.wm_towers)[tower] - len(bosses) - 1
    for cut in range(1, min(room, 5) + 1):
        trail = b[-cut:]
        roads = {1: a, 2: b[:-cut]}
        if set(trail) & (set(a) | set(roads[2]) | m.badge_set | m.portals.keys()):
            break
        if any(not (set(m.G[u]) & set(roads[2])) for u in bosses - {tip}):
            break
        stage = blank.clone()
        if not _execute(stage, roads, m.s1_end, 1):
            continue
        if not stage.execute_occ_portal_capture(1, tower, wait_days_if_needed=True):
            continue
        for order in permutations(sorted(bosses - {tip})):
            s = stage.clone()
            if not s.scroll_and_resolve(1, order[0], wait_days_if_needed=True):
                continue
            stops = (*order[1:], *trail, tip)
            if not all(s.execute_occ_portal_capture(1, u, wait_days_if_needed=True) for u in stops):
                continue
            if s.s.day <= m.s1_end and s.team_has_wm(1) and m.eng.has_bagua(s.s):
                yield (
                    s,
                    {
                        "handoff": cut,
                        "order": (*order, tip),
                        "carrier_road": trail,
                        "charges": s.team_wm_remaining(1),
                        "bonus": s.wm_gained,
                    },
                )
