"""Two-period trees with a mobile handover from paving to camp collection.

The path to the scout's first camp has a prefix on the badge tree. That
prefix ends wherever the last badge excursion rejoins it. The remainder of
the path is first visited at the lower price. Both periods are selected in
one subset dynamic program. Neither a gate nor a fork nor a handover tile is
prescribed. The spare crew may cross the same tree after the discount.
"""

from __future__ import annotations

from heapq import heapify, heappop, heappush
from itertools import pairwise, permutations, product
from math import inf
from random import Random

import networkx as nx
import numpy as np

from solver.macro.spatial_plan import BranchGraph, njit
from solver.opening.joint_next import _pack
from solver.opening.junction import _execute, _trails
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.steiner_milp import _rank_wm_towers


@njit
def connect(nb, prices, leaves, phases, toll):
    """DP excludes the local root. Its phase is known only on a parent edge."""
    n = len(nb)
    nmasks = len(phases)
    dp = np.full((nmasks, n), 1e20)
    trace = np.zeros((nmasks, n), np.int32)
    # A second child cannot independently price an already selected exit
    # as fresh land in the later period. Merge at the actual fork instead.
    used = np.zeros((nmasks, n), np.uint32)
    reverse = np.zeros(nb.shape, np.uint32)
    if nb.shape[1] > 32:
        raise ValueError("Only boards with at most 32 local neighbors are supported")
    for u in range(n):
        for j in range(nb.shape[1]):
            v = nb[u, j]
            if v < 0:
                break
            for k in range(nb.shape[1]):
                if nb[v, k] == u:
                    reverse[u, j] = 1 << k
                    break
    for j in range(len(leaves)):
        for u in leaves[j]:
            if u >= 0:
                dp[1 << j, u] = 0.0
    for mask in range(1, nmasks):
        row = dp[mask]
        child = (mask - 1) & mask
        anchor = mask & -mask
        while child:
            if child & anchor:
                other = mask ^ child
                a = dp[child]
                b = dp[other]
                for u in range(n):
                    val = a[u] + b[u]
                    if val < row[u] - 1.0e-9 and not (used[child, u] & used[other, u]):
                        row[u] = val
                        trace[mask, u] = child
                        used[mask, u] = used[child, u] | used[other, u]
            child = (child - 1) & mask
        phase = phases[mask]
        fee = toll[mask]
        # Every predecessor of u pays the same marginal fare for u.
        # A queue key includes that fare so a vertex can be finalized once.
        q = [(row[u] + prices[phase, u], u) for u in range(n) if row[u] < 1.0e19]
        heapify(q)
        while q:
            d, u = heappop(q)
            if d > row[u] + prices[phase, u] + 1.0e-8:
                continue
            z = d + fee
            for j in range(nb.shape[1]):
                v = int(nb[u, j])
                if v < 0:
                    break
                if z < row[v] - 1.0e-8 and not (used[mask, u] & (1 << j)):
                    trace[mask, v] = -u - 1
                    used[mask, v] = reverse[u, j]
                    row[v] = z
                    heappush(q, (z + prices[phase, v], v))
    return dp[-1], trace


def crossings(
    early,
    station,
    late,
    *,
    scout=(),
    relay=(),
    merit=(),
    pre=10.0,
    post=8.0,
    bias=1.0,
    active=False,
    balance=0.0,
):
    """Count traversals on both sides of a cut, first visits charged separately.

    'early' includes all mandatory badge and tower leaves. The first camp of
    the scout doubles as the direction of its free tip in the paving period.
    """
    n = early + late
    prefix = (1 << early) - 1
    if not scout or not relay or max((*scout, *relay)) >= n:
        raise ValueError("Unknown terminal")
    phases = np.zeros(1 << n, np.int8)
    extra = np.zeros(1 << n)
    for mask in range(1, 1 << n):

        def hit(i, mask=mask):
            return (mask >> i) & 1

        def count(orders):
            return sum(hit(a) ^ hit(b) for a, b in orders)

        full = bool(mask & prefix)
        phases[mask] = int(full)
        # The relay is still at the common departure point after the
        # discount. The scout is already on its outermost early segment.
        secondary = hit(relay[0]) + count(pairwise(relay)) + count(pairwise(scout))
        if full:
            outbound = hit(station) + hit(scout[0]) + int(active) * hit(relay[0])
            if active:
                secondary -= hit(relay[0])
            single = hit(station) - hit(scout[0])
            overload = max(0.0, balance * single)
            extra[mask] = (
                pre * (1 if not outbound else outbound - 1)
                + pre * bias * count(merit)
                + post * secondary
                + overload
            )
        else:
            payments = secondary + hit(scout[0])
            if payments < 1:
                raise ValueError("A late leaf has no visitor")
            extra[mask] = post * (payments - 1)
    return phases, extra


class Watershed:
    """Solve across the whole board, contracting each fixed portal pair once."""

    def __init__(self, m, origin, tower, late, *, early=(), already=(), slack=8):
        self.m = m
        self.origin = origin
        self.tower = tower
        self.early = list(early)
        self.late = list(late)
        self.old = set(already)
        self.map = g = BranchGraph(m, tower, extra=early)
        node = {v: i for i, group in enumerate(g.groups) for v in group}
        if len(set(late) | set(g.targets)) != len(late) + len(g.targets):
            raise ValueError("A must-visit leaf occurs twice")
        if origin not in node or not all(u in node for u in late):
            raise ValueError("Missing open approaches")
        self.leaves = list(g.targets) + list(late)
        groups = [[int(x) for x in row if x >= 0] for row in g.anchors]
        groups.extend([[node[u]] for u in late])
        if not all(groups):
            raise ValueError("No open neighbour")
        board = nx.Graph()
        for i, row in enumerate(g.adj):
            board.add_node(i)
            board.add_edges_from((i, int(x)) for x in row if x >= 0)
        # Reduce the candidate graph only by physical proximity to pairs
        # of leaves. All gates are still permitted when their detour fits.
        root = node[origin]
        rootarea = set(nx.node_connected_component(board, root))
        keep = rootarea
        if slack is not None:
            sets = [*groups, [root]]
            dist = [
                nx.multi_source_dijkstra_path_length(board, keys, weight=None)
                for keys in sets
            ]
            keep = set()
            for i, left in enumerate(dist):
                for j in range(i):
                    path = min(left.get(u, inf) for u in sets[j])
                    if path == inf:
                        continue
                    right = dist[j]
                    keep.update(
                        u for u in left if left[u] + right.get(u, inf) <= path + slack
                    )
            keep &= rootarea
        self.nodes = sorted(keep)
        self.ix = ix = {v: i for i, v in enumerate(self.nodes)}
        self.root = ix[root]
        self.anchors = _pack([[ix[v] for v in group if v in ix] for group in groups])
        self.nb = _pack(
            [sorted(ix[v] for v in board[u] if v in ix) for u in self.nodes]
        )
        self.units = [g.nodes[j] for j in self.nodes]
        self.camps = set(m.camps)
        self.shops = set(m.merchants)

    def prices(
        self, *, delay=0.04, hurry=6.0, wall=0.3, credit=5.0, noise=0.0, seed=71
    ):
        m = self.m
        rng = Random(seed)
        costs = np.zeros((2, len(self.nodes)))
        for j, u in enumerate(self.units):
            wasted = max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
            if u in self.old:
                first, after = m.eng._move_occupied, m.eng._bagua_move_occ
            elif u in m.portals:
                first, after = m.post_cost[u] + m.pre_tax[u], m.post_cost[u]
            elif u in self.camps:
                first, after = 1.0, 0.5
            elif u in self.shops:
                first = m.pre_tax[u] - credit
                after = 0.4
            else:
                first = m.pre_tax[u] + wasted - wall * (6 - m.G.degree(u))
                after = wasted + hurry
            if u not in self.old:
                first += delay * (m.post_cost[u] + m.pre_tax[u])
            costs[0, j] = max(0.05, after + noise * rng.uniform(-0.4, 0.4))
            costs[1, j] = max(0.05, first + noise * rng.uniform(-1.0, 1.0))
        costs[:, self.root] = 0
        return costs

    def proposal(
        self,
        scout,
        relay,
        merit,
        *,
        pre=1.0,
        post=1.0,
        bias=1.0,
        active=False,
        balance=0.0,
        **params,
    ):
        m, g = self.m, self.map
        index = self.leaves.index
        phases, extra = crossings(
            len(g.targets),
            index(self.tower),
            len(self.late),
            scout=tuple(map(index, scout)),
            relay=tuple(map(index, relay)),
            merit=[(index(a), index(b)) for a, b in merit],
            pre=pre * m.eng._move_occupied,
            post=post * m.eng._bagua_move_occ,
            bias=bias,
            active=active,
            balance=balance,
        )
        weights = self.prices(**params)
        values, trace = connect(self.nb, weights, self.anchors, phases, extra)
        if values[self.root] >= 1e19:
            return
        prior = nx.Graph()
        prior.add_node(self.origin)
        full = nx.Graph()
        full.add_node(self.origin)
        terminal = {}
        tasks = [(len(phases) - 1, self.root)]
        while tasks:
            mask, j = tasks.pop()
            u = self.nodes[j]
            orders = [prior, full] if phases[mask] else [full]
            if len(g.groups[u]) == 2:
                for graph in orders:
                    graph.add_edge(*g.groups[u])
            ref = int(trace[mask, j])
            if ref > 0:
                tasks.extend([(ref, j), (mask ^ ref, j)])
            elif ref < 0:
                v = self.nodes[-ref - 1]
                for graph in orders:
                    graph.add_edge(*g.edges[u, v])
                tasks.append((mask, -ref - 1))
            else:
                leaf = self.leaves[mask.bit_length() - 1]
                terminal[leaf] = next(
                    v for v in g.groups[u] if v == leaf or v in m.G[leaf]
                )
        if not nx.is_connected(full) or not nx.is_connected(prior):
            return
        if not nx.is_tree(prior):
            prior = nx.bfs_tree(prior, self.origin).to_undirected()
        path = nx.shortest_path(full, self.origin, scout[0])
        handover = next(v for v in reversed(path) if v in prior)

        def routes(points):
            steps = [points[0]]
            for a, b in pairwise(points):
                steps.extend(nx.shortest_path(full, a, b)[1:])
            return steps

        standby = self.origin
        if active:
            path = nx.shortest_path(full, self.origin, relay[0])
            standby = next(v for v in reversed(path) if v in prior)
        post_routes = (routes([standby, *relay]), routes([handover, *scout]))
        tips = (terminal[self.tower], handover)
        if active:
            tips = tips + (standby,)
        return float(values[self.root]), prior, tips, post_routes


def walks(tree, root, tips, limit=20):
    """All mandatory branches are serviced once, including three-way forks."""
    if len(tips) == 2:
        yield from _trails(tree, root, tips)
        return
    arms = [nx.shortest_path(tree, root, u) for u in tips]
    trunk = set().union(*arms)
    children = dict(nx.bfs_successors(tree, root))
    options = {}
    for u in sorted(trunk):
        for v in children.get(u, ()):
            if v not in trunk:
                options[v] = [i for i, p in enumerate(arms) if u in p]

    def visit(u):
        yield u
        for v in children.get(u, ()):
            yield from visit(v)
            yield u

    def itinerary(owners, j):
        for u in arms[j]:
            yield u
            for v in children.get(u, ()):
                if owners.get(v) == j:
                    yield from visit(v)
                    yield u

    choices = []
    for i, vals in enumerate(product(*options.values())):
        order = dict(zip(options, vals))
        result = [list(itinerary(order, j)) for j in range(len(arms))]
        choices.append((max(map(len, result)), result))
        if i >= 255:
            break
    for _, p in sorted(choices)[:limit]:
        yield tuple(p)


def deployments(m, gate, *, reverse=False, release=False):
    """Buy both levels on real first-day frontiers in this process."""
    from solver.core.named_moves import use_named_moves
    from solver.opening.frontier_relay import frontier_relay
    from solver.opening.rush_relay import delayed_approaches

    towers = _rank_wm_towers(m)
    if int(reverse) >= len(towers):
        return
    tower = towers[int(reverse)][0]
    for road, delay in delayed_approaches(m, gate):
        if not set(road) & dict(m.swift_towers).keys() or (not delay and not release):
            continue
        ready = frontier_relay(m, road[1:], defer_trade=True)
        if not ready:
            continue
        s = use_named_moves(ready[0])
        if s.s.team(1).tile_id != s.s.team(2).tile_id:
            continue
        yield s, delay, tower


def forks(m, parts, seed, log, *, repeats=8):
    """Price gate and arm choices jointly on both sides of the first deadline."""
    from solver.sweep.global_milp import legalize_opening

    rng = Random(seed)
    origin_dist = m.bfs_dist(m.start_tile)
    home = set(origin_dist)
    entry = [v for v in m.portals if v in home and m.portals[v] not in home]
    if not entry:
        return
    near = min(origin_dist[u] for u in entry)
    entry = [u for u in entry if origin_dist[u] <= near + 4]

    def approach(u):
        d = m.bfs_dist(m.portals[u])
        return min((d[v] for v in m.camps if v in d), default=inf), u

    gate = (min if "outer" in parts else max)(entry, key=approach)
    starts = list(
        deployments(m, gate, reverse="reverse" in parts, release="fast" in parts)
    )
    crews = sorted({s.s.team(1).tile_id for s, _, _ in starts})
    remote = set(m.bfs_dist(m.portals[gate]))
    across = sorted(set(m.camps) & remote)
    if len(across) != 2:
        return
    bonus = set(m.badge_bosses)
    links = sorted(
        (sum(m.bfs_dist(a)[b] for a, b in pairwise(seq)), seq)
        for seq in permutations(sorted(bonus))
    )
    if not links:
        return
    seen = set()
    for origin in crews:
        states = [z for z in starts if z[0].s.team(1).tile_id == origin]
        tower = states[0][2]
        common = set.intersection(*(z.s.occupied_tiles for z, _, _ in states))
        d = m.bfs_dist(origin)
        closest = sorted(home & set(m.camps), key=lambda v: (d[v], v))
        # Additional early camp choices arise by proximity to badge leaves,
        # irrespective of whether the associated gate is activated at all.
        local_badges = m.badge_set & home
        nearby = (
            sorted(
                (min(m.bfs_dist(c)[u] for u in local_badges), c) for c in closest[1:]
            )
            if local_badges
            else []
        )
        relay = closest[0]
        extras = [nearby[0][1]] if nearby and "extra" in parts else []
        late = [*across, relay]
        board = Watershed(m, origin, tower, late, early=extras, already=common, slack=6)
        log("board", origin, gate, tower, extras, len(board.nodes), len(board.leaves))
        for i in range(repeats):
            pair = sorted(across, key=lambda u: (-m.bfs_dist(m.portals[gate])[u], u))
            if i % 3 == 2:
                pair.reverse()
            one = [relay]
            if "each" in parts:
                one = [pair[0], relay]
                pair = pair[1:]
            if "cross" in parts:
                pair, one = one, pair
            active = "triple" in parts or ("alternating" in parts and i % 2 == 1)
            balance = (0.0, 4.0, 8.0, -4.0, 12.0, 18.0, -7.0, 2.0)[i % 8]
            params = {
                "active": active,
                "balance": balance,
                "delay": (0.0, 0.06, 0.03, 0.12, 0.18, 0.29, 0.05, 0.02)[i % 8],
                "hurry": (8.0, 6.0, 2.0, 5.3, 11.0, 15.0, 8.0, 3.2)[i % 8],
                "pre": (1.0, 1.0, 0.76, 1.4, 0.85, 1.1, 1.2, 0.88)[i % 8],
                "post": (1.0, 1.0, 1.0, 0.6, 0.85, 1.1, 1.2, 1.35)[i % 8],
                "bias": rng.uniform(0.6, 1.55),
                "noise": min(i * 1.3, 7.3),
                "seed": seed + i,
            }
            pairs = list(pairwise(links[0][1]))
            scout = None
            if "scout" in parts:
                scout = max(bonus, key=lambda v: m.bfs_dist(m.portals[gate])[v])
                pairs = [(a, b) for a, b in pairs if scout not in (a, b)]
            plan = board.proposal(pair, one, pairs, **params)
            if not plan:
                continue
            price, tree, tips, post = plan
            doors = sorted(m.portals.keys() & set(tree))
            notice = {
                "round": i,
                "origin": origin,
                "fork": tips,
                "goals": [one, pair],
                "rank": round(price, 2),
                "network": len(tree),
                "doors": doors,
                "active": active,
                "approach": gate,
                "tower": tower,
                "advance": extras,
            }
            log("plan", notice)
            for j, paths in enumerate(walks(tree, origin, tips)):
                if j >= 12:
                    break
                tasks = dict(zip((1, 2, 0), paths))
                if scout:
                    # The cheapest handover may be on the way back from
                    # the badge leaf. Visit the boss on that excursion.
                    hits = [i for i, v in enumerate(tasks[2]) if v in m.G[scout]]
                    if not hits:
                        continue
                    k = hits[-1] + 1
                    tasks[2] = tasks[2][:k] + [scout] + tasks[2][k:]
                for blank, delay, _ in states:
                    for first in (1, 2):
                        s = blank.clone()
                        if not _execute(s, tasks, m.s1_end + 2, first):
                            continue
                        if not _execute_phase_b_exact(
                            m, s, [(1, tower)], bonus, allow_scroll=True
                        ):
                            continue
                        if not s.eng.has_bagua(s.s) or s.s.day > m.s1_end + 2:
                            continue
                        key = (
                            frozenset(s.s.occupied_tiles),
                            s.s.food,
                            s.s.day,
                            tuple((t.tile_id, t.action_times) for t in s.s.teams),
                            tuple(map(tuple, post)),
                        )
                        if key in seen:
                            continue
                        seen.add(key)
                        legalize_opening(s)
                        yield (
                            s,
                            {0: post[0], 2: post[1]},
                            notice
                            | {
                                "lead": first,
                                "delay": delay,
                                "bagua": s.s.day,
                                "pre_food": s.s.food,
                                "pre_paid": s.total_otm,
                            },
                        )


def starts(m, parts, seed, log):
    """Dispatch real landings before comparing their camp rewards."""
    from solver.macro.camp_windows import _camp_paths
    from solver.macro.road_network import merchant_debt
    from solver.sweep.global_milp import portfolio_estimate

    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(i) for i in range(1, m.playable_days + 1)})
    }
    winners = {}
    best = -inf
    activations = 0
    seen = set()
    for s, orders, info in forks(m, parts, seed, log, repeats=9):
        activations += 1
        options = [orders]
        if info["delay"] and info["delay"] not in s.s.occupied_tiles:
            options.append({0: [info["delay"], *orders[0]], 2: orders[2]})
        for t in (0, 2):
            stops = [
                u for u in orders[t] if u not in s.s.occupied_tiles and u in m.camps
            ]
            root = s.s.team(t).tile_id
            if not stops or any(v not in m.bfs_dist(root) for v in stops):
                continue
            distant = m.mg.component_of[root] != m.start_comp
            for path in list(_camp_paths(s, t, stops, island=distant))[:4]:
                other = options[:2] if t == 2 else options[:1]
                for pair in other:
                    options.append(pair | {t: list(path)})
        for trial in options:
            for leader in (0, 2):
                z = s.clone()
                if not _execute(z, trial, m.s1_end + 4, leader):
                    continue
                pending = set(m.camps) - z.s.occupied_tiles
                if len(pending) > 13:
                    continue
                marker = (
                    frozenset(z.s.occupied_tiles),
                    z.s.day,
                    z.s.food,
                    tuple((t.tile_id, t.action_times) for t in z.s.teams),
                )
                if marker in seen:
                    continue
                seen.add(marker)
                value = portfolio_estimate(z, ledger)
                price = value - m.marginal_ev_cutoff * (
                    merchant_debt(z)
                    + len(pending)
                    * (z.eng.camp_food(z.s.day) - z.eng.camp_food(m.s2_end))
                )
                price -= 0.017 * max(0, (z.s.day - m.s1_end) * 1600 - z.s.food)
                record = info | {
                    "first": leader,
                    "camp": z.camp_food_gained,
                    "day": z.s.day,
                    "paid": z.total_otm,
                    "cash": z.s.food,
                    "value": round(price, 3),
                    "pool": round(value, 3),
                }
                sig = (
                    tuple(sorted(pending)),
                    tuple(sorted(set(m.merchants) & z.s.occupied_tiles)),
                    z.camp_food_gained,
                    z.s.team(0).tile_id,
                    z.s.team(2).tile_id,
                )
                if sig not in winners or price > winners[sig][0]:
                    winners[sig] = price, z, record
                if price > best:
                    log("dispatch improved", record)
                    best = price
                if z.s.day <= m.s1_end:
                    break
    log("two periods", activations, len(seen), len(winners))
    yield from sorted(winners.values(), key=lambda r: -r[0])


def solve(m, parts, seed, iterations, log):
    from solver.macro.mesh import search

    for i, (_, s, info) in enumerate(starts(m, parts, seed, log)):
        if i > 2:
            break
        log("launch", i, info)
        for z, meta in search(
            s,
            seed + 35 * i,
            log,
            iterations=iterations,
            regions=True,
            dual="both" in parts,
        ):
            yield z, meta | {"launch": info}
            return
