"""Price both directions of a portal crossing before selecting the badge fork.

Generate a menu of trees. Charge each edge for the crews that must traverse
it, including the merit runner. The return leg may leave the outbound tree
entirely. It chooses its own exit on the actual paid/free graph. No route or
prior run data is read.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, pairwise, permutations
from math import inf

import networkx as nx
import numpy as np

from solver.core.named_moves import use_named_moves
from solver.macro.spatial_plan import _connect, _edge_price
from solver.opening.frontier_relay import frontier_relay
from solver.opening.joint_next import _pack
from solver.opening.junction import _execute, _trails
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.rush_relay import delayed_approaches
from solver.opening.steiner_milp import _rank_wm_towers
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


class Branch:
    """One local tree with two possible tips and a later inter-leaf walk."""

    def __init__(self, m, area, start, targets, split, *, old=()):
        self.m = m
        self.held = set(m.badge_bosses) | dict(m.wm_towers).keys()
        self.start = start
        self.goals = set(targets)
        self.split = split
        if split is not None:
            self.goals.add(split)
        forbidden = (
            set(m.wm_super_targets)
            | dict(m.supply_towers).keys()
            | self.held
            | m.portals.keys()
        ) - {start, split}
        # Do not back up along the common trunk. A branch deliberately
        # splitting there uses the corresponding earlier launch instead.
        allowed = (area - forbidden) - (set(old) - {start})
        self.ids = sorted(allowed)
        self.ix = {v: j for j, v in enumerate(self.ids)}
        self.nb = _pack(
            [sorted(self.ix[v] for v in m.G[u] if v in allowed) for u in self.ids]
        )
        self.anchors = {
            v: sorted(
                self.ix[u] for u in (m.G[v] if v in self.held else [v]) if u in allowed
            )
            for v in self.goals | set(m.merchants) | set(m.camps)
        }
        self.eligible = start in self.ix and all(self.anchors[v] for v in self.goals)
        self.local = set(m.merchants) & allowed
        self.camps = set(m.camps) & allowed
        self.ap = np.array([m.post_cost[u] + m.pre_tax[u] for u in self.ids], float)
        self.wall = np.array([6 - m.G.degree(u) for u in self.ids], float)
        self.weight = np.array(
            [
                (
                    0.75
                    if u in self.camps
                    else 1.0
                    if u in self.local
                    else m.pre_tax[u]
                    + max(0.0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
                )
                for u in self.ids
            ],
            float,
        )
        self.merchant = np.array([float(v in self.local) for v in self.ids])

    def trees(
        self,
        tip,
        links,
        extra,
        *,
        budget=0.0,
        wall=0.0,
        walk=1.0,
        share=1.0,
        merit=1.0,
        noise=0.0,
        credit=0.0,
        focus=None,
    ):
        if not self.eligible:
            return
        targets = sorted(self.goals | set(extra))
        if (
            len(targets) > 9
            or tip not in targets
            or not all(self.anchors[v] for v in targets)
        ):
            return
        positions = {v: j for j, v in enumerate(targets)}
        ends = [positions[tip]] + (
            [] if self.split is None else [positions[self.split]]
        )
        edges = _edge_price(
            len(targets),
            ends,
            [(positions[a], positions[b]) for a, b in links],
            self.m.eng._move_occupied * walk,
            share,
            merit,
        )
        anchor = _pack([self.anchors[v] for v in targets])
        weights = (
            self.weight
            + budget * self.ap
            - wall * self.wall
            + noise
            + self.merchant * credit
        )
        if focus:
            weights = weights.copy()
            for v, coefficient in focus.items():
                if v in self.ix:
                    weights[self.ix[v]] += coefficient
        price, trace = _connect(np.maximum(0.08, weights), self.nb, anchor, edges)
        initial = self.ix[self.start]
        if price[initial] >= 1e19:
            return
        g = nx.Graph()
        g.add_node(self.start)
        tasks = [((1 << len(targets)) - 1, initial)]
        destination = None
        while tasks:
            mask, u = tasks.pop()
            change = int(trace[mask, u])
            if change > 0:
                tasks.extend([(change, u), (mask ^ change, u)])
            elif change < 0:
                v = -change - 1
                g.add_edge(self.ids[u], self.ids[v])
                tasks.append((mask, v))
            elif mask == 1 << positions[tip]:
                destination = self.ids[u]
        if destination is None:
            return
        if not nx.is_tree(g):
            g = nx.bfs_tree(g, self.start).to_undirected()
        if self.split is not None:
            yield from _trails(g, self.start, (destination, self.split))
            return
        main = nx.shortest_path(g, self.start, destination)
        chain = set(main)
        children = dict(nx.bfs_successors(g, self.start))

        def branch(u):
            yield u
            for v in children.get(u, ()):
                if v not in chain:
                    yield from branch(v)
                    yield u

        yield [v for u in main for v in branch(u)], []


def expenses(m, taken, *, reachable=(), credit=0.0):
    """Food equivalent versus leaving a cell to a flexible late crew."""
    loss = 0.0
    for u in taken:
        if u in m.portals:
            loss += 0.5 * (m.pre_tax[u] + m.post_cost[u])
        elif u in m.camps:
            loss += m.pre_tax[u] - 50
        else:
            fee = m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff
            loss += m.pre_tax[u] + max(fee, 0.0)
            if u in m.merchants and u not in reachable:
                loss -= credit
    return loss


def local_routes(branch, tower, seed, *, runs=42):
    """The approach may pass through one or more later camp corridors."""
    m = branch.m
    rng = np.random.default_rng(seed)
    seen = {}
    stops = [()]
    for i in range(runs):
        params = {
            "budget": (0.0, 0.12, 0.46, 0.015, 0.04)[i % 5],
            "wall": rng.uniform(-1.0, 2.1),
            "share": rng.uniform(0.2, 1.8),
            "walk": rng.uniform(0.35, 2.8),
            "credit": rng.uniform(-6.0, 12.0),
            "noise": rng.uniform(-1.0, 1.0, len(branch.ids)) * rng.uniform(0.0, 10.0),
        }
        if i == 0:
            params = {}
        for a, b in branch.trees(tower, (), stops[i % len(stops)], **params):
            union = set(a) | set(b)
            key = (frozenset(union), a[-1])
            if i == 0 and branch.camps:
                closest = sorted(
                    (min(m.bfs_dist(c)[v] for v in union), c) for c in branch.camps
                )
                optional = [c for d, c in closest if d <= 5][:3]
                stops += [(v,) for v in optional] + list(combinations(optional, 2))
            extra = len(a) + len(b) - len(union) - int(bool(b))
            price = expenses(m, union, credit=5) + extra * m.eng._move_occupied
            if key not in seen or price < seen[key][0]:
                seen[key] = (price, a, b)
    yield from sorted(seen.values(), key=lambda r: r[0])


def landings(m, parts, seed, log):
    """Do not reject a launch that sends both free crews to remote camps."""
    from solver.macro.road_network import merchant_debt
    from solver.opening.coast import itinerary

    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(i) for i in range(1, m.playable_days + 1)})
    }

    def price(s):
        later = len(set(m.camps) - s.s.occupied_tiles)
        drop = (s.eng.camp_food(s.s.day) - s.eng.camp_food(m.s2_end)) * later
        return portfolio_estimate(s, ledger) - m.marginal_ev_cutoff * (
            drop + merchant_debt(s)
        )

    d0 = m.bfs_dist(m.start_tile)
    gates = sorted(
        (v for v in m.portals if v in d0 and m.portals[v] not in d0),
        key=lambda v: (d0[v], v),
    )
    if not gates:
        return
    nearest = [u for u in gates if d0[u] <= d0[gates[0]] + 4]

    # Distinguish the gate whose remote landing is closest to a camp
    # from a busier one leading to another round trip across the island.
    def passage(u):
        d = m.bfs_dist(m.portals[u])
        return min((d[v] for v in m.camps if v in d), default=inf), u

    gate = (min if "camp" in parts else max)(nearest, key=passage)
    rows = []
    for s, detail in approach(
        m,
        gate,
        cross="cross" in parts,
        scout="scout" in parts,
        second="reverse" in parts,
        seed=seed,
        log=log,
        keep=60,
    ):
        tempo = 0.74 * (s.team_ap_avail(2) + s.team_ap_avail(0))
        score = price(s) + tempo
        rows.append((-score, s, detail))
    log("starts", len(rows))
    choices = sample(
        rows,
        lambda r: (
            r[2]["delay"],
            r[2]["return_stops"],
            tuple(sorted(r[1].s.occupied_tiles & set(m.camps))),
            r[1].s.team(2).tile_id,
            r[1].s.day,
        ),
        10,
    )
    old = set()
    result = {}
    for rank, (_, s, detail) in enumerate(choices):
        local = list(itinerary(s, 0, home=True))
        remote = list(itinerary(s, 2))
        pair = []
        if "camp" in parts and len(set(m.camps) - s.s.occupied_tiles) <= 13:
            pair.append(((), (), (), ()))
        if "camp" in parts:
            # The other crew is free to cross the open gate and take one
            # island camp, or re-enter the native road from the far side.
            from solver.macro.camp_windows import _camp_paths

            dest = m.portals[gate]
            visits = m.bfs_dist(dest)
            off = sorted(
                (visits[x], x) for x in set(m.camps) - s.s.occupied_tiles if x in visits
            )
            if off:
                c = off[0][1]
                air = s.clone()
                if air.fixed_teleport(0, gate, wait_days_if_needed=True):
                    for p in list(_camp_paths(air, 0, [c], island=True))[:2]:
                        for q in list(
                            _camp_paths(s, 2, [x for d, x in off[1:]], island=True)
                        )[:2]:
                            pair.append(
                                (
                                    (gate, dest, *p),
                                    q,
                                    (c,),
                                    tuple(x for d, x in off[1:]),
                                )
                            )
            # Let the home team stay at its fork while the other clears
            # both camps. The mainland task solver can select the next camp.
            for q, v in remote[:4]:
                pair.append(((), q, (), v))
        if "coast" in parts or not pair:
            for p, u in local:
                for q, v in remote:
                    pair.append((p, q, u, v))
        for p, q, u, v in pair:
            for lead in (0, 2):
                z = s.clone()
                if not _execute(z, {0: p, 2: q}, m.s1_end + 6, lead):
                    continue
                pending = set(m.camps) - z.s.occupied_tiles
                if len(pending) > 13:
                    continue
                key = (
                    frozenset(z.s.occupied_tiles),
                    z.s.day,
                    z.s.food,
                    tuple((t.tile_id, t.action_times) for t in z.s.teams),
                )
                if key in old:
                    continue
                old.add(key)
                val = price(z)
                # Price any new disadvantage against a departure on the
                # first day with the discount. Daily income is common.
                val -= 0.017 * max(0, (z.s.day - m.s1_end) * 1600 - z.s.food)
                sig = (
                    tuple(sorted(pending)),
                    z.s.day,
                    z.s.team(0).tile_id,
                    z.s.team(2).tile_id,
                    tuple(sorted(set(m.merchants) - z.s.occupied_tiles)),
                )
                info = detail | {
                    "origin": rank,
                    "first": lead,
                    "camp_orders": (u, v),
                    "income": z.camp_food_gained,
                    "day": z.s.day,
                    "food": z.s.food,
                    "otm": z.total_otm,
                    "price": round(val, 3),
                }
                if sig not in result or val > result[sig][0]:
                    result[sig] = val, z, info
                if z.s.day <= m.s1_end:
                    break
    log("shore", len(old), len(result))
    yield from sorted(result.values(), key=lambda r: -r[0])


def solve(m, parts, seed, iterations, log):
    from solver.macro.mesh import search

    for i, (price, s, info) in enumerate(landings(m, parts, seed, log)):
        if i >= 3:
            break
        log("chosen landing", i, price, info)
        for z, meta in search(
            s,
            seed + 23 * i,
            log,
            iterations=iterations,
            split="paired" in parts,
            regions=True,
            dual="both" in parts,
        ):
            yield z, meta | {"launch": info}
            return


def ferry_costs(m, area, origin, taken, *, haste=1.4, camp_pace=6.5):
    """Price fresh alternatives on the return. Do not force the tree in reverse."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    cells = sorted(area)
    idx = {u: i for i, u in enumerate(cells)}
    exits = sorted(u for u in area if u in m.portals and m.portals[u] not in area)
    merchants = sorted((area & set(m.merchants)) - taken)
    camps = sorted((area & set(m.camps)) - taken)
    if len(merchants) > 6 or len(camps) > 3 or not exits:
        return
    anchors = sorted(set(merchants + camps + [origin]))
    keys = [idx[u] for u in anchors]
    step = m.eng._bagua_move_occ
    arcs = [(idx[u], idx[v]) for u in cells for v in m.G[u] if v in idx]
    left, right = zip(*arcs)

    def cost(v, rush):
        if v in taken:
            return step
        if v in camps or v in merchants:
            return 0.05
        return max(0.0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff) + rush

    def distances(rush):
        weights = np.array([cost(u, rush) for u in cells])
        mat = coo_matrix(
            (weights[np.array(right)], (left, right)), shape=(len(cells), len(cells))
        ).tocsr()
        distances = dijkstra(mat, indices=keys)
        return {u: dict(zip(cells, row)) for u, row in zip(anchors, distances)}

    before = distances(camp_pace)
    after = distances(haste)
    # A merchant may be skipped if reaching another portal wins more.
    value = {
        u: m.base_exp[u] / m.marginal_ev_cutoff - m.post_cost[u] for u in merchants
    }
    starts = {origin: (0.0, ())}
    if camps:
        starts = {}
        for perm in permutations(camps):
            price = sum(before[u][v] for u, v in pairwise((origin,) + perm))
            if price < starts.get(perm[-1], (inf,))[0]:
                starts[perm[-1]] = price, perm
    labels = {0: starts}
    best = {}
    for mask in range(1 << len(merchants)):
        for u, (spent, path) in labels.get(mask, {}).items():
            for gate in exits:
                estimate = spent + after[u][gate]
                if estimate < best.get(gate, (inf,))[0]:
                    best[gate] = estimate, path
            for j, v in enumerate(merchants):
                if (mask >> j) & 1:
                    continue
                row = labels.setdefault(mask | (1 << j), {})
                estimate = spent + after[u][v] - value[v]
                if estimate < row.get(v, (inf,))[0]:
                    row[v] = estimate, path + (v,)
    for v, (price, path) in best.items():
        yield float(price + sum(value.values())), v, path


def sample(values, key, limit, *, rank=0):
    """Keep several geography classes even where a minimum has many ties."""
    classes = defaultdict(list)
    for value in values:
        classes[key(value)].append(value)
    rows = []
    for group in classes.values():
        for i, v in enumerate(sorted(group, key=lambda a: a[0])):
            rows.append((i, float(v[0]), v))
    return [
        v
        for i, d, v in sorted(rows, key=lambda a: (a[1] + a[0] * 17.0, a[0]))[
            rank : rank + limit
        ]
    ]


def approach(
    m, gate, *, cross=True, scout=False, second=False, seed=170, log=print, keep=32
):
    """Price all launch, island, return and landward route combinations."""
    home = set(m.comp_nodes[m.start_comp])
    enter = m.portals[gate]
    remote = set(m.comp_nodes[m.mg.component_of[enter]])
    tower = _rank_wm_towers(m)[int(second)][0]
    doors = sorted((remote & m.portals.keys()) - {enter}, key=m.bfs_dist(enter).get)
    tower_set = (m.badge_set & home) | {tower}
    launches = []
    for road, delay in delayed_approaches(m, gate):
        if not set(road) & dict(m.swift_towers).keys():
            continue
        state = frontier_relay(m, road[1:], defer_trade=True)
        if not state:
            continue
        s, done = state
        launches.append((road, delay, use_named_moves(s), done))
    if not launches:
        return
    branches = []
    local_cache = {}
    choices = doors[:2] if cross else [None]
    for j, door in enumerate(choices):
        offshore = Branch(m, remote, enter, m.badge_set & remote, door)
        pool = []
        for price, p, q in outward_routes(offshore, seed + 20 * j, scout=scout):
            used = set(p) | set(q) | set(m.badge_bosses)
            # Final landing is selected jointly with the subsequent approach
            # into camp country. Use the first currently outstanding camp.
            bids = []
            for fee, ret, stops in ferry_costs(m, remote, p[-1], used):
                port = m.portals[ret]
                dist = m.bfs_dist(port)
                charge = min(
                    (dist[v] for v in set(m.camps) & home if v != m.portals.get(door)),
                    default=0,
                )
                bids.append((fee + charge * 3, ret, stops))
            if not bids:
                continue
            fee, ret, stops = min(bids)
            cost = price + fee
            pool.append((cost, p, q, ret, stops, round(fee, 2)))
        if not pool:
            continue
        away = sample(pool, lambda r: (r[1][-1], r[3], r[4], len(r[1])), 12)
        log(
            "return menu",
            gate,
            door,
            len(pool),
            [(round(c, 2), a[-1], b, plan) for c, a, _, b, plan, _ in away[:3]],
        )
        for road, delay, s, done in launches:
            start = m.portals[door] if door is not None else road[done]
            canon = (start, tuple(road[:done]) if door is None else ())
            if canon not in local_cache:
                local = Branch(
                    m, home, start, tower_set, None if door else gate, old=canon[1]
                )
                raw = list(local_routes(local, tower, seed + 17))
                local_cache[canon] = sample(
                    raw,
                    lambda r: (
                        r[1][-1],
                        tuple(v for v in r[1] if v in m.camps),
                        len(r[1]),
                    ),
                    12,
                )
            for c, a, b in local_cache[canon]:
                for d, p, q, ret, stops, fee in away:
                    if door:
                        trunk = road
                        left = road + q + a
                        right = road + p
                    else:
                        trunk = road[:done]
                        left = trunk + a
                        right = trunk + b + p
                    repeated = len(trunk) - done - 1
                    source = expenses(m, set(trunk[1:]), credit=8)
                    # The two area models charge half the pair on each side.
                    # The launch gate is already on the local walk when a
                    # crew stays on the mainland.
                    rank = c + d + source + repeated * m.eng._move_occupied
                    union = set(left) | set(right)
                    minutes = sum(
                        m.post_cost[u] + m.pre_tax[u]
                        for u in union
                        if u not in m.portals
                    )
                    rank += max(0, minutes - 24300) * 0.033
                    info = {
                        "gate": gate,
                        "cross": door,
                        "tower": tower,
                        "delay": delay,
                        "returning": ret,
                        "return_stops": stops,
                        "return_price": fee,
                        "away": round(d, 2),
                        "local": round(c, 2),
                        "pref": round(rank, 2),
                        "first_arms": (len(left), len(right)),
                    }
                    branches.append((rank, s, {1: left, 2: right}, info))
    log("combined", gate, len(branches))
    leaders = sample(
        branches,
        lambda k: (
            k[3]["delay"],
            k[3]["cross"],
            k[3]["return_stops"],
            k[3]["first_arms"],
            k[2][1][-1],
            k[2][2][-1],
        ),
        keep,
    )
    unique = set()
    for price, blank, jobs, info in leaders:
        for leader in (2, 1):
            s = blank.clone()
            if not _execute(s, jobs, m.s1_end + 3, leader):
                continue
            if not _execute_phase_b_exact(
                m, s, [(1, tower)], set(m.badge_bosses), allow_scroll=True
            ):
                continue
            if not s.eng.has_bagua(s.s) or s.s.day > m.s1_end + 3:
                continue
            sig = (
                frozenset(s.s.occupied_tiles),
                s.s.food,
                s.s.day,
                tuple((t.tile_id, t.action_times) for t in s.s.teams),
            )
            if sig in unique:
                continue
            unique.add(sig)
            legalize_opening(s)
            yield (
                s,
                info
                | {
                    "lead": leader,
                    "bagua": s.s.day,
                    "repeated": s.total_otm,
                    "grain": s.s.food,
                },
            )


def outward_routes(branch, seed, *, scout=False, runs=64):
    """Explore all merit endpoints, then repair the island trunk around shops."""
    m = branch.m
    rng = np.random.default_rng(seed)
    bosses = sorted(m.badge_bosses)
    if not 1 <= len(bosses) <= 4:
        return
    candidates = {}
    for order in permutations(bosses):
        tip = order[-1]
        links = list(pairwise(order[:-1] if scout else order))
        if not scout and order[0] > tip:
            continue
        for end in [order[0], tip] if not scout else [tip]:
            for a, b in branch.trees(end, links, ()):
                union = set(a) | set(b)
                tree = m.G.subgraph(union | set(bosses))
                charge = sum(nx.shortest_path_length(tree, x, y) - 1 for x, y in links)
                repeat = len(a) + len(b) - len(union) - int(bool(b))
                key = end, tuple(links)
                cost = (
                    expenses(m, union, credit=18)
                    + (repeat + charge) * m.eng._move_occupied
                )
                if key not in candidates or cost < candidates[key][0]:
                    candidates[key] = cost, union
    seen = {}
    for rank, ((end, links), (estimate, base)) in enumerate(
        sorted(candidates.items(), key=lambda r: r[1][0])[:4]
    ):
        close = sorted(
            (min(m.bfs_dist(c)[v] for v in base), c)
            for c in branch.local | branch.camps
        )
        near = [v for d, v in close if d <= 4][:5]
        stops = [()] + [(v,) for v in near] + list(combinations(near, 2))
        for i in range(max(5, runs // (rank + 1))):
            params = {
                "budget": (0.0, 0.1, 0.45, 0.02)[i % 4],
                "wall": rng.uniform(-0.65, 1.2),
                "walk": rng.uniform(0.4, 1.9),
                "share": rng.uniform(0.25, 1.75),
                "merit": rng.uniform(0.3, 2.0),
                "credit": rng.uniform(-3, 10),
                "noise": rng.uniform(-1, 1, len(branch.ids)) * rng.uniform(0.5, 6.0),
            }
            if i == 0:
                params = {}
            for a, b in branch.trees(end, links, stops[i % len(stops)], **params):
                if scout:
                    a = a + [end]
                union = set(a) | set(b) | set(bosses)
                key = frozenset(union), a[-1]
                tree = m.G.subgraph(union)
                remaining = set(bosses) - set(a)
                charge = min(
                    sum(nx.shortest_path_length(tree, x, y) - 1 for x, y in pairwise(r))
                    for r in permutations(remaining)
                )
                repeat = len(a) + len(b) - len(set(a) | set(b)) - int(bool(b))
                price = expenses(m, union) + (repeat + charge) * m.eng._move_occupied
                if key not in seen or price < seen[key][0]:
                    seen[key] = price, a, b
    yield from sorted(seen.values(), key=lambda r: r[0])
