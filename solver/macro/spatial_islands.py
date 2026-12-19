"""Island merchants and post-camp free endpoints in the current map.

A portal is a choice of approach, not a required extra stop. Estimate the
cost of capturing a subset on the way to the mainland before comparing it
with routes that end the sweep in the remote component.
"""

from __future__ import annotations

from itertools import pairwise, permutations
from math import inf

from solver.macro.deferred_rewards import retime
from solver.macro.road_network import merchant_debt
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


def island_allocations(s, jobs, *, limit=4):
    """Try subsets and orders on every crew near an existing crossing.

    Allow a runner to cross into the island on an already occupied pair
    before the first mainland assignment. Only insert after local camps,
    so the high-value first deadline is still reachable.
    """
    m = s.mm
    old = s.s.occupied_tiles
    component = m.mg.component_of
    for zone in sorted(m.remote_comps):
        shops = sorted(v for v in m.merchants if v not in old and component[v] == zone)
        if not shops or len(shops) > limit:
            continue
        positions = {}
        for t, path in jobs.items():
            home = s.s.team(t).tile_id
            seen = [i for i, u in enumerate(path) if component[u] == zone]
            if seen or component[home] == zone:
                pos = max(seen, default=-1) + 1
            else:
                pos = 0
            positions[t] = pos
        # For a split between two runners, record the fewest extra steps
        # to the next mainland job at the end of either island excursion.
        options = {}
        for t, pos in positions.items():
            origin = jobs[t][pos - 1] if pos else s.s.team(t).tile_id
            onward = jobs[t][pos] if pos < len(jobs[t]) else None
            dist = {u: m.bfs_dist(u, True) for u in [origin, *shops]}
            for mask in range(1 << len(shops)):
                selected = [v for i, v in enumerate(shops) if mask & (1 << i)]

                def price(order, origin=origin, onward=onward, dist=dist):
                    seq = [origin, *order]
                    if onward is not None:
                        seq.append(onward)
                    return sum(dist[a].get(b, inf) for a, b in pairwise(seq))

                options[t, mask] = min(
                    (price(seq), seq) for seq in permutations(selected)
                )
        if len(positions) != 2:
            continue
        a, b = sorted(positions)
        proposals = []
        full = (1 << len(shops)) - 1
        for left in range(full + 1):
            for right in range(full + 1):
                if left & right or not (left | right):
                    continue
                route = {}
                added = 0
                for t, mask in ((a, left), (b, right)):
                    length, order = options[t, mask]
                    added += length - options[t, 0][0]
                    p = jobs[t]
                    j = positions[t]
                    route[t] = [*p[:j], *order, *p[j:]]
                proposals.append((added, left, right, route))
        for added, left, right, route in sorted(proposals):
            yield (
                route,
                {
                    "zone": zone,
                    "added": added,
                    "shops": shops,
                    "served": (left | right).bit_count(),
                    "allocation": [left, right],
                },
            )


def terminal_shops(s, jobs, sink, *, reach=10):
    """Bridge the last camp and dense terrain via one or two traders.

    Compare an open connection with collecting each trader later out
    and back from nearby high-level tiles. The runner carrying the last
    merit tower must stay on schedule, so it cannot take a new endpoint.
    """
    m = s.mm
    occupied = s.s.occupied_tiles
    busy = set(occupied).union(*jobs.values())
    high = {
        u
        for u in m.G
        if u not in busy
        and m.d.tiles[u].type == 201
        and m.ev_ratio[u] > m.marginal_ev_cutoff
    }
    proposals = []
    for t, route in jobs.items():
        if t == sink or not route:
            continue
        start = route[-1]
        nearby = m.bfs_dist(start)
        shops = sorted(
            v for v in set(m.merchants) - busy if nearby.get(v, inf) <= reach
        )
        distances = {u: m.bfs_dist(u) for u in [start, *shops]}
        exits = {
            u: min((d[v] for v in high if v in d), default=inf)
            for u, d in distances.items()
        }
        for size in (1, 2):
            for stops in permutations(shops, size):
                steps = sum(distances[u][v] for u, v in zip((start, *stops), stops))
                if steps > reach + 4 or exits[stops[-1]] == inf:
                    continue
                price = (
                    steps
                    + exits[stops[-1]]
                    - exits[start]
                    - sum(1.55 * min(6, exits[v]) for v in stops)
                )
                proposals.append((price, t, stops))
    if not proposals:
        return None
    price, t, stops = min(proposals)
    return jobs | {t: [*jobs[t], *stops]}, {
        "team": t,
        "stops": stops,
        "price": round(price, 2),
    }


def _first_camps(s, jobs):
    first = {}
    m = s.mm
    for t, route in jobs.items():
        home = m.mg.component_of[s.s.team(t).tile_id]
        local = [u for u in route if u in m.camps and m.mg.component_of[u] == home]
        first[t] = local if home in m.remote_comps else local[:1]
    return first


def meet_first_deadline(s, jobs, *, log=None):
    """Send each runner to its first camp and any other local island camps.

    On the last day of a camp tier, spending food to cross existing roads
    can be better than arriving a day late via unused tiles. Compare several
    prices by playing the short joint schedule before extending the winner.
    """
    m = s.mm
    first = _first_camps(s, jobs)
    candidates = []
    for rush, mainland, island in (
        (7.0, 8.0, 7.0),
        (7.0, 8.0, 4.0),
        (13.0, 7.0, 7.0),
        (15.0, 8.0, 6.0),
        (19.0, 10.0, 8.0),
        (24.0, 6.0, 4.0),
    ):
        b = pave_districts(
            s,
            first,
            pace=1.0,
            toll=mainland,
            interior=0.0,
            priority=0.0,
            rush=rush,
            mid_rush=6.0,
            merchants=0.14,
            foreign=(1.0, island, 0.84),
        )
        if b is None or b.s.day > m.s1_end:
            continue
        # Compare only within the same income tier and same day.
        score = b.pure_exp() + b.s.food * m.marginal_ev_cutoff
        info = {
            "first": first,
            "rush": rush,
            "toll": mainland,
            "crossing": island,
            "food": b.s.food,
            "day": b.s.day,
            "camps": b.camp_food_gained,
        }
        candidates.append(((b.camp_food_gained, -b.s.day, score), b, info))
    if not candidates:
        return None
    _, b, info = max(candidates, key=lambda item: item[0])
    if log:
        log("early", info)
    return b, info


def disconnected_food(s):
    """Estimate paid exits where paving cuts the future sweep into pieces.

    Connect tiles at least as good as the marginal tier. A component with
    no strictly better ordinary tile can be skipped. A component touching
    a current crew can be entered for free. Count other entrances and the
    dead ends that a simple open trail cannot absorb in that component.
    """
    m = s.mm
    old = s.s.occupied_tiles
    cutoff = m.marginal_ev_cutoff
    fresh = {v for v in m.G if v not in old and m.ev_ratio[v] >= cutoff - 1.0e-8}
    entry = {v for team in s.s.teams if team.unlocked for v in m.G[team.tile_id]}
    remaining = fresh.copy()
    debt = 0.0
    while remaining:
        stack = [remaining.pop()]
        worth = reachable = False
        dead = 0
        while stack:
            v = stack.pop()
            worth |= m.d.tiles[v].type == 201 and m.ev_ratio[v] > cutoff + 1.0e-8
            reachable |= v in entry
            links = set(m.G[v]) & fresh
            if m.portals.get(v) in fresh:
                links.add(m.portals[v])
            dead += int(len(links) < 2)
            for u in links & remaining:
                stack.append(u)
                remaining.remove(u)
        if worth:
            debt += (not reachable) + 0.6 * max(0, dead - 2)
    return debt * m.eng._bagua_move_occ


def preserve_core(opening, candidates, *, log=None):
    """Replan the corridors of the best schedules with peninsula pricing."""
    m = opening.mm
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    best = None
    seen = set()
    for b, meta in candidates:
        start = meet_first_deadline(opening, meta["orders"])
        if start is None:
            continue
        early, _ = start
        for pace, interior, trade in (
            (1.0, 0.0, 0.14),
            (0.8, 0.22, 0.12),
            (1.7, 0.38, 0.18),
            (1.25, 0.08, 0.45),
            (2.0, 0.6, 0.08),
        ):
            costs = meta["params"] | {
                "pace": pace,
                "interior": interior,
                "merchants": trade,
            }
            if costs == meta["params"]:
                r = b
            else:
                r = pave_districts(early, meta["orders"], **costs)
                if r is None or r.camp_food_gained < b.camp_food_gained:
                    continue
                if not execute_live_coupled_wm_harvest(r, allow_l5_bridge=True):
                    continue
                if not macro_inventory(r)["sweep_eligible"]:
                    continue
            key = frozenset(r.s.occupied_tiles), r.total_otm, r.wm_gained
            if key in seen:
                continue
            seen.add(key)
            food = disconnected_food(r)
            rank = portfolio_estimate(r, ledger) - m.marginal_ev_cutoff * (
                food + merchant_debt(r)
            )
            if best is None or rank > best[0]:
                if log:
                    log(
                        "core",
                        meta["rank"],
                        pace,
                        interior,
                        trade,
                        round(food, 1),
                        r.camp_food_gained,
                        r.total_otm,
                        round(rank, 2),
                    )
                best = rank, r, meta | {"params": costs, "disconnected": food}
    if best is None:
        raise RuntimeError("No eligible connected corridor plan")
    return best[1:]


def island_macros(s, *, trials=8, keep=5, log=None, extend=False, transfer=False):
    """Re-evaluate each path with live terrain, crew charges and daily income."""
    m = s.mm
    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    pop = []
    seen = set()
    early = {}
    for j, (jobs, info) in enumerate(retime(s, keep=trials)):
        for p, plan in island_allocations(s, jobs):
            if plan["added"] > 44 or (plan["served"] < len(plan["shops"]) and j % 2):
                continue
            if extend:
                result = terminal_shops(s, p, info["sink"])
                if result is None:
                    continue
                p, plan["endpoint"] = result
            speed = 6.0 if j % 3 else 0.0
            prices = {
                "pace": 1.0,
                "toll": 8.0,
                "interior": 0.0,
                "priority": 0.0,
                "rush": 7.0,
                "mid_rush": speed,
                "merchants": 0.14,
                "foreign": (1.0, 7.0, 0.84),
            }
            base = s
            if transfer:
                key = tuple(
                    (t, tuple(route)) for t, route in _first_camps(s, p).items()
                )
                if key not in early:
                    early[key] = meet_first_deadline(s, p, log=log)
                if early[key] is None:
                    continue
                base, plan["transfer"] = early[key]
            cand = pave_districts(base, p, **prices)
            if cand is None:
                continue
            key = (
                frozenset(cand.s.occupied_tiles),
                cand.total_otm,
                cand.camp_food_gained,
            )
            if key in seen:
                continue
            seen.add(key)
            value = portfolio_estimate(
                cand, ledger
            ) - m.marginal_ev_cutoff * merchant_debt(cand)
            meta = info | plan | {"orders": p, "params": prices, "rank": j}
            if log and (not pop or value > max(item[0] for item in pop)):
                log(
                    "front",
                    j,
                    plan,
                    cand.s.day,
                    cand.total_otm,
                    cand.camp_food_gained,
                    round(value, 1),
                )
            pop.append((value, cand, meta))
    finalists = []
    for _, b, meta in sorted(pop, key=lambda x: -x[0])[:keep]:
        if not execute_live_coupled_wm_harvest(b, allow_l5_bridge=True):
            continue
        if not macro_inventory(b)["sweep_eligible"]:
            continue
        value = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * merchant_debt(b)
        if log:
            log(
                "macro",
                meta["rank"],
                meta["allocation"],
                b.s.day,
                b.total_otm,
                b.camp_food_gained,
                b.wm_gained,
                b.supply_saved,
                round(value, 1),
            )
        finalists.append((value, b, meta))
    for _, b, meta in sorted(finalists, key=lambda x: -x[0]):
        yield b, meta


def branch_shops(m, *, log=None, scout=False):
    """Attach a remote trader to the least expensive badge-tree detour.

    A whole branch may be rerouted between two nearby trunk vertices.
    This preserves early doors and removes the return trip to a merchant.
    Rebuild both crew schedules from the original account before scoring.
    """
    import networkx as nx

    from solver.core.named_moves import use_named_moves
    from solver.macro.spatial_plan import BranchGraph, branch_orders
    from solver.opening.frontier_relay import frontier_relay
    from solver.opening.junction import _execute, _trails
    from solver.opening.planner import _execute_phase_b_exact
    from solver.opening.rush_relay import delayed_approaches
    from solver.opening.steiner_milp import _rank_wm_towers
    from solver.sweep.global_milp import legalize_opening

    if (
        not m.badge_bosses
        or not m.wm_towers
        or not m.inter_portals
        or len(m.badges) > 8
    ):
        return
    tower = _rank_wm_towers(m)[0][0]
    start = m.bfs_dist(m.start_tile)
    avoid = min(m.inter_portals, key=lambda pair: min(start.get(u, inf) for u in pair))
    tip = max(m.badge_bosses, key=lambda u: m.bfs_dist(tower, True)[u])
    graph = BranchGraph(m, tower, avoid=avoid)
    choices = []
    for links in branch_orders(m, tower, graph.held):
        if any(tower in p for p in links):
            continue
        plan = graph.propose(tip, links, wall=0.36)
        if plan:
            choices.append((plan[2], links, plan))
    if not choices:
        return
    _, links, (tree, ends, _) = min(choices, key=lambda row: row[:2])
    d, camp = min(
        (
            (min(m.bfs_dist(c).get(v, inf) for v in tree), c)
            for c in set(m.camps) - set(tree)
        ),
        default=(inf, None),
    )
    if d <= 2:
        branch = BranchGraph(m, tower, avoid=avoid, extra=(camp,))
        extended = branch.propose(tip, links, wall=0.36)
        if extended:
            graph = branch
            tree, ends, _ = extended
    remote = [
        v for v in m.merchants if v not in tree and m.mg.component_of[v] != m.start_comp
    ]
    protected = (
        set(m.merchants)
        | set(m.badges)
        | set(m.camps)
        | set(m.portals)
        | set(ends)
        | {v for v in tree if tree.degree(v) != 2}
    )
    for high in m.badge_bosses:
        protected.update(set(tree).intersection(m.G[high]))
    banned = (
        set(m.wm_super_targets)
        | set(m.portals)
        | set(dict(m.supply_towers + m.wm_towers))
    )
    proposals = []
    for shop in remote:
        # Keep the rest of the tree unavailable as an interior vertex.
        targets = [
            u for u in tree if m.bfs_dist(shop).get(u, inf) <= 7 and u not in banned
        ]
        legs = {}
        for u in sorted(targets):
            g = m.G.subgraph((set(m.G) - set(tree) - banned) | {u})
            try:
                legs[u] = nx.shortest_path(g, shop, u)
            except nx.NetworkXNoPath:
                continue
        for a, pa in legs.items():
            for b, pb in legs.items():
                if a > b or (a != b and set(pa[1:]).intersection(pb[1:])):
                    continue
                old = nx.shortest_path(tree, a, b)[1:-1] if a != b else []
                if protected.intersection(old):
                    continue
                route = list(reversed(pa)) + pb[1:]
                extra = set(route) - set(tree)
                gain = sum(m.pre_tax[v] for v in extra) - sum(m.pre_tax[v] for v in old)
                if a == b:
                    gain += (len(pa) - 1) * m.eng._move_occupied
                proposals.append((gain, shop, a, b, route, old))
    seen = set()
    for cost, shop, a, b, route, old in sorted(proposals):
        variant = tree.copy()
        if a != b and not old:
            variant.remove_edge(a, b)
        variant.remove_nodes_from(old)
        nx.add_path(variant, route)
        key = frozenset(variant)
        if key in seen or not nx.is_tree(variant):
            continue
        seen.add(key)
        if log:
            log("trader", shop, cost, route, old)
        for walks in _trails(variant, m.start_tile, ends):
            gate = next(
                (u for u, v in pairwise(walks[0]) if m.portals.get(u) == v), None
            )
            if gate is None or gate not in walks[1]:
                continue
            for path, defer in delayed_approaches(m, gate):
                if defer is None or not set(path).intersection(dict(m.swift_towers)):
                    continue
                opening = frontier_relay(m, path[1:], defer_trade=True)
                if opening is None:
                    continue
                s = use_named_moves(opening[0])
                if defer not in m.G[s.s.team(0).tile_id]:
                    continue
                tasks = {
                    i + 1: path + p[p.index(gate) + 1 :] for i, p in enumerate(walks)
                }
                if scout:
                    tasks[2].append(tip)
                if not _execute(s, tasks, m.s1_end, 1):
                    continue
                if not _execute_phase_b_exact(
                    m, s, [(1, tower)], graph.held, allow_scroll=True
                ):
                    continue
                if not m.eng.has_bagua(s.s) or shop not in s.s.occupied_tiles:
                    continue
                legalize_opening(s)
                yield (
                    s,
                    {
                        "shop": shop,
                        "branch": route,
                        "removed": old,
                        "gate": gate,
                        "deferred": defer,
                        "scout": scout,
                    },
                )
        if len(seen) >= 4:
            break
