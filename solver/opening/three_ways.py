"""Three simultaneous pre-discount walks with a free third destination.

With three launches and two prescribed endpoints, one crew can wind up
anywhere on the map. Across a cut the necessary number of traversals
depends on the net number of starts and ends on one side. A zero balance
requires a round trip for an otherwise unserved branch. A single subset
calculation prices a different last endpoint at every vertex, including
the case where the third crew need never leave its initial position.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from itertools import pairwise, permutations
from random import Random
from time import perf_counter

import networkx as nx
import numpy as np

from solver.macro.spatial_plan import _connect
from solver.opening.joint_next import _pack
from solver.opening.junction import _execute
from solver.opening.paired_lines import Atlas, births
from solver.opening.planner import _execute_phase_b_exact
from solver.opening.steiner_milp import _rank_wm_towers


def crossing(keys, origins, fixed_ends, pairs, toll, rate):
    """Return extra travel beyond the first claim per tree edge."""
    balance = Counter(origins)
    balance.subtract(fixed_ends)
    pos = {v: j for j, v in enumerate(keys)}
    links = [(pos[u], pos[v]) for u, v in pairs]
    cost = np.zeros(1 << len(keys))
    for mask in range(1, len(cost)):
        n = sum(count for u, count in balance.items() if mask & (1 << pos[u]))
        levy = abs(n) - 1 if n else 1
        work = sum(((mask >> i) ^ (mask >> j)) & 1 for i, j in links)
        cost[mask] = toll * (levy + rate * work)
    return cost


def divide(tree, starts, ends, opened):
    """Pair each role with a real start and cover the unused branches.

    A common stem can be free to a team already stationed at its end.
    A multi-source traversal attaches side branches once. Both ends of
    every remaining connection between starts are already reachable.
    """
    options = []
    for order in sorted(set(permutations(range(3)))):
        if starts[1] == starts[2] and order[1] > order[2]:
            continue
        arms = [nx.shortest_path(tree, src, ends[i]) for i, src in zip(order, starts)]
        active = {v for p in arms for v in p}
        others = set(tree) - active - set(opened)
        core = sum(len(p) - 1 for p in arms)
        options.append((core + 2 * len(others), order, arms, active))
    floor = min(x[0] for x in options)
    for cost, order, arms, active in sorted(options):
        if cost > floor + 4:
            break
        children = defaultdict(list)
        pending = deque(sorted(active))
        seen = set(active)
        while pending:
            u = pending.popleft()
            for v in sorted(tree[u]):
                if v in seen:
                    continue
                seen.add(v)
                children[u].append(v)
                pending.append(v)

        def branch(u, children=children):
            result = []
            for v in children[u]:
                stem = branch(v)
                if v not in opened or stem:
                    result.extend([v, *stem, u])
            return result

        loads = [len(p) for p in arms]
        add = {}
        for u in sorted(active):
            extra = branch(u)
            if not extra:
                continue
            k = min(
                (i for i, row in enumerate(arms) if u in row), key=loads.__getitem__
            )
            add[k, u] = extra
            loads[k] += len(extra)
        paths = {}
        for i, p in enumerate(arms):
            paths[i] = [x for u in p for x in [u, *add.get((i, u), [])]]
        yield order, paths


class Junctions:
    def __init__(self, state, atlas, tower, tip, *, scout=False, extra=(), loose=False,
                 gateways=None):
        self.state = state
        m = self.m = state.mm
        self.tower = tower
        self.tip = tip
        self.atlas = atlas
        self.roots = tuple(t.tile_id for t in state.s.teams)
        self.old = state.s.occupied_tiles
        self.reserved = m.badge_bosses and set(m.badge_bosses) - (
            {tip} if scout else set()
        )
        targets = set(m.badge_set) | set(self.roots) | set(extra) | {tower}
        self.demand = sorted(targets)
        if len(self.demand) > 12:
            raise ValueError("Choose a smaller set of branch terminals")
        hidden = set(self.reserved) | {tower}
        blocked = set(m.wm_super_targets) | set(dict(m.wm_towers))
        blocked.update(hidden)
        if not loose:
            blocked.update(dict(m.supply_towers))
        blocked -= targets - hidden
        rep = atlas.rep
        if gateways is not None:
            allowed = {rep[u] for u in gateways}
            blocked.update(u for u in m.portals if rep[u] not in allowed)
        g = atlas.graph.subgraph(set(atlas.graph) - {rep[u] for u in blocked})
        self.ids = sorted(g)
        ix = self.ix = {u: i for i, u in enumerate(self.ids)}
        self.nb = _pack([sorted(ix[v] for v in g[u]) for u in self.ids])
        options = []
        for u in self.demand:
            row = m.G[u] if u in hidden else (u,)
            options.append(sorted(ix[rep[v]] for v in row if rep[v] in ix))
        if not all(options):
            raise ValueError("Inaccessible terminal")
        self.options = _pack(options)
        self.stations = tuple(rep[u] for u in self.roots)

    def batch(
        self,
        links,
        seed,
        *,
        reward=1.0,
        noise=0.2,
        speed=0.0,
        scarce=1.0,
        width=1.0,
        post=0.0,
        waive=0,
        anchors=(),
    ):
        started = perf_counter()
        m = self.m
        old = self.old
        rng = Random(seed)
        rate = m.marginal_ev_cutoff
        levy = crossing(
            self.demand,
            self.roots,
            (self.tower, self.tip),
            links,
            m.eng._move_occupied * width,
            reward,
        )
        weights = []
        for v in self.ids:
            if v in old:
                price = 0.05 if v in self.stations else m.eng._move_occupied
            elif v in m.camps:
                price = 1.0
            elif v in m.portals:
                price = m.post_cost[v] + m.pre_tax[v]
            elif v in m.merchants:
                price = 0.4 + speed * m.post_cost[v]
            else:
                debt = max(0.0, m.post_cost[v] - m.base_exp[v] / rate)
                price = (
                    m.pre_tax[v]
                    + scarce * debt
                    + speed * (m.post_cost[v] + m.pre_tax[v])
                )
            weights.append(max(0.1, price + rng.uniform(-noise, noise)))
        values, parent = _connect(np.array(weights), self.nb, self.options, levy)
        self.elapsed = perf_counter() - started
        self.parent = parent
        self.values = values
        home = set(m.bfs_dist(self.roots[0]))
        local = home & set(m.camps) - old
        likely = min(local, key=m.bfs_dist(self.roots[0]).get)
        destinations = m.bfs_dist(likely)
        self.next_camp = likely
        rows = []
        for i, u in enumerate(self.ids):
            if u not in home or values[i] > 1e18 or u in m.portals:
                continue
            d = destinations[u]
            score = values[i] + post * d - waive * (u in m.camps)
            rows.append((float(score), u))
        enforced = set(anchors) | {self.roots[0], self.roots[1], likely}
        return sorted(rows), [(price, u) for price, u in sorted(rows) if u in enforced]

    def trace(self, hub):
        mask = (1 << len(self.demand)) - 1
        stack = [(mask, self.ix[hub])]
        tree = nx.Graph()
        tree.add_node(hub)
        touched = {}
        while stack:
            mask, i = stack.pop()
            op = int(self.parent[mask, i])
            u = self.ids[i]
            if op > 0:
                stack.extend([(op, i), (mask ^ op, i)])
            elif op < 0:
                j = -op - 1
                tree.add_edge(u, self.ids[j])
                stack.append((mask, j))
            else:
                v = self.demand[mask.bit_length() - 1]
                touched[v] = u
        if not nx.is_tree(tree):
            tree = nx.bfs_tree(tree, hub).to_undirected()
        return tree, (touched[self.tower], touched[self.tip], hub)

    def walks(self, hub):
        tree, ends = self.trace(hub)
        opened = {self.atlas.rep[v] for v in self.old}
        for roles, arms in divide(tree, self.stations, ends, opened):
            paths = {}
            for i, way in arms.items():
                paths[i] = self.atlas.expand(self.roots[i], way)
            owner = roles.index(0)
            scout = roles.index(1)
            third = roles.index(2)
            if paths[owner][-1] not in self.m.G[self.tower]:
                continue
            yield paths, owner, scout, third


def remote_markets(m, paths, zone, already):
    """Attach cheap one-edge market spurs only where a return trip is unlikely."""
    result = {t: list(p) for t, p in paths.items()}
    used = set(already) | {v for p in paths.values() for v in p}
    for u in sorted((set(m.merchants) & zone) - used):
        if (
            m.base_exp[u] / m.marginal_ev_cutoff
            < m.post_cost[u] + m.pre_tax[u] + m.eng._move_occupied
        ):
            continue
        choices = []
        for t, p in result.items():
            for j, (a, b) in enumerate(pairwise(p)):
                if a in m.G[u]:
                    choices.append((int(b not in m.G[u]), j, t))
        if choices:
            charge, j, t = min(choices)
            route = result[t]
            route[j + 1 : j + 1] = [u, route[j]] if charge else [u]
    return result


def auction(m, parts, seed, log):
    """Price different directions, free stations and the crew serving each branch."""
    world = Atlas(m)
    home = set(m.bfs_dist(m.start_tile))
    away = set(m.G) - home
    if not set(m.badge_bosses) <= away:
        return
    tower = _rank_wm_towers(m)[0][0]
    recent = sorted(
        set(m.camps) & home,
        key=lambda u: min(m.bfs_dist(u)[v] for v in m.badge_set & home),
    )
    launches = {}
    for (pos, via, delay), s in births(m):
        if delay is None:
            continue
        cost = m.bfs_dist(pos[0])[delay]
        if via not in launches or cost < launches[via][0]:
            launches[via] = (cost, s, delay)
    if not launches:
        return
    seen = set()
    leaders = {}
    tries = 0
    rate = m.marginal_ev_cutoff
    missions = 0
    for gate, (distance, state, delay) in sorted(launches.items()):
        south = "outer" in parts
        inland = home & m.badge_set
        cold = min(m.bfs_dist(gate)[v] for v in inland)
        if len(launches) > 1:
            inner = min(min(m.bfs_dist(g)[v] for v in inland) for g in launches)
            if (cold > inner) != south:
                continue
        tip = max(m.badge_bosses, key=m.bfs_dist(m.portals[gate]).get)
        scouts = "survey" in parts
        charges = set(m.badge_bosses) - ({tip} if scouts else set())
        sequence = min(
            permutations(charges),
            key=lambda p: sum(m.bfs_dist(a)[b] for a, b in pairwise(p)),
        )
        branch = Junctions(state, world, tower, tip, extra=recent[:1], scout=scouts)
        for run in range(5):
            option = seed + run * 79
            steps = list(pairwise(sequence))
            paths, fixed = branch.batch(
                steps,
                option,
                reward=(1.0, 0.82, 1.24, 0.18, 1.07)[run],
                noise=(0.1, 0.9, 1.1, 2.5, 1.7)[run],
                speed=(0.0, 0.03, 0.06, 0.11, 0.015)[run],
                scarce=(1.0, 0.7, 1.6, 0.5, 0.9)[run],
                width=(1.0, 0.85, 1.6, 0.38, 2.1)[run],
                post=6.0,
                waive=32,
                anchors=recent[:2],
            )
            if not paths:
                continue
            candidates = dict.fromkeys(fixed + paths[:6] + paths[6:23:5])
            log(
                "three starts",
                gate,
                tip,
                run,
                round(branch.elapsed, 3),
                len(paths),
                [(u, round(p)) for p, u in fixed],
            )
            for price, hub in candidates:
                if price > paths[0][0] + 335 and hub not in m.camps:
                    continue
                for legs, owner, scout, third in branch.walks(hub):
                    if "change" in parts and third == 0:
                        continue
                    if "go" in parts and (len(legs[third]) < 3 or third != 0):
                        continue
                    if "rest" in parts and third != 0:
                        continue
                    if "relay" in parts and scout == 2:
                        continue
                    improved = remote_markets(m, legs, away, state.s.occupied_tiles)
                    for roads in (improved, legs):
                        rep = tuple(tuple(roads[i]) for i in (0, 1, 2))
                        k = (gate, owner, scout, rep)
                        if k in seen:
                            continue
                        seen.add(k)
                        missions += 1
                        for first in (third, owner, scout):
                            a = state.clone()
                            if not _execute(a, roads, m.s1_end + 2, first):
                                continue
                            if not _execute_phase_b_exact(
                                m, a, [(owner, tower)], charges, allow_scroll=True
                            ):
                                continue
                            if not a.eng.has_bagua(a.s) or a.s.day > m.s1_end + 2:
                                continue
                            if (
                                a.s.team(third).tile_id not in home
                                or a.s.team(scout).tile_id not in away
                            ):
                                continue
                            if "go" in parts and (
                                a.s.team(third).tile_id == branch.roots[third]
                                or a.s.team(third).tile_id in branch.old
                            ):
                                continue
                            opened = a.s.occupied_tiles
                            covered = set(m.camps) & opened
                            merchants = set(m.merchants) & opened
                            remote = set(m.merchants) & away - opened
                            tax = sum(
                                m.pre_tax[v]
                                for v in opened
                                if v != m.start_tile and v not in m.portals
                            )
                            grade = sum(
                                max(0, m.post_cost[v] - m.base_exp[v] / rate)
                                for v in opened
                                if v != m.start_tile
                                and v not in m.portals
                                and v not in m.camps
                            )
                            transit = (
                                len(set(m.portals) & opened)
                                // 2
                                * m.eng._move_unoccupied
                            )
                            origin = a.s.team(third).tile_id
                            target = min(
                                m.bfs_dist(origin)[v]
                                for v in set(m.camps) & home - opened
                            )
                            forecast = (
                                tax
                                + grade
                                + a.total_otm
                                + transit
                                + 6.7 * target
                                + 26 * len(remote)
                                - 48 * len(covered)
                                - 15 * len(merchants)
                                + 40 * max(0, a.s.day - m.s1_end)
                            )
                            tries += 1
                            sign = (
                                tuple(sorted(covered)),
                                tuple(sorted(merchants)),
                                tuple(t.tile_id for t in a.s.teams),
                                a.s.day,
                                a.total_otm,
                            )
                            desc = {
                                "gate": gate,
                                "tip": tip,
                                "delay": delay,
                                "owner": owner,
                                "departure": first,
                                "pioneer": third,
                                "island": scout,
                                "hub": hub,
                                "positions": tuple(t.tile_id for t in a.s.teams),
                                "graph": run,
                                "day": a.s.day,
                                "tax": tax,
                                "grade": round(grade, 2),
                                "old": a.total_otm,
                                "toll": transit,
                                "camps": sorted(covered),
                                "remote": sorted(remote),
                                "estimate": round(forecast, 2),
                            }
                            if sign not in leaders or leaders[sign][0] > forecast:
                                leaders[sign] = (forecast, a, desc)
                            if (
                                first == third
                                and a.s.team(third).tile_id == branch.roots[third]
                            ):
                                break
    log("three crews", missions, tries, len(leaders))
    for k, (_, a, desc) in enumerate(sorted(leaders.values(), key=lambda row: row[0])):
        if k < 3:
            log("proposal", k, desc)
        yield a, desc


def departures(m, parts, seed, log):
    from solver.macro.camp_windows import first_period
    from solver.macro.fringe_roads import return_paths
    from solver.macro.road_network import merchant_debt
    from solver.sweep.global_milp import legalize_opening, portfolio_estimate

    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    home = set(m.bfs_dist(m.start_tile))
    candidates = []
    known = set()
    penalty = m.marginal_ev_cutoff
    for j, (s, meta) in enumerate(auction(m, parts, seed, log)):
        if j >= 14:
            break
        first = meta["pioneer"]
        second = meta["island"]
        for z, details in first_period(s, late=True):
            old = z.s.occupied_tiles
            key = (
                frozenset(old),
                z.s.day,
                z.s.food,
                tuple((t.tile_id, t.action_times) for t in z.s.teams),
            )
            if key in known:
                continue
            known.add(key)
            if (set(m.camps) - home) - old:
                continue
            shores = m.bfs_dist(z.s.team(second).tile_id)
            exits = sorted(
                (
                    shores[u]
                    + min(m.bfs_dist(v)[c] for c in set(m.camps) & home - old),
                    u,
                )
                for u, v in m.portals.items()
                if u in shores and v in home and u not in old
            )
            if not exits:
                continue
            gate = exits[0][1]
            trips = list(return_paths(z, second, gate, direct=True))
            if not trips:
                continue
            foot = set(m.merchants) - home - old
            remain = m.s2_end - z.s.day
            room = [
                int(z.team_ap_avail(t) + m.d.season["daily_action_recovery"] * remain)
                for t in (first, second)
            ]
            cash = int(z.s.food + remain * m.d.level_row(z.s.level)["daily_food"])
            tools = []
            for seq, paid, count in trips:
                expense = paid * m.eng._bagua_move_occ + sum(
                    m.post_cost[u] for u in set(seq[:-1]) - old
                )
                debt = paid * m.eng._bagua_move_occ + len(foot - set(seq)) * 50.67
                terms = (
                    debt
                    + 0.008 * expense
                    + max(0, 38 + count - room[1]) * 16
                    + max(0, 13700 - cash + expense) * 0.18
                )
                tools.append((terms, expense, count, paid))
            exit_loss, expense, count, paid = min(tools)
            lost = merchant_debt(z)
            cost = exit_loss + lost + max(0, 68 - room[0]) * 15
            reserved = len(set(m.camps) - old) * (
                m.eng.camp_food(z.s.day) - m.eng.camp_food(m.s2_end)
            )
            value = portfolio_estimate(z, ledger) - penalty * (cost + reserved)
            plan = meta | {
                "ferry": gate,
                "landing_cost": expense,
                "repeats": paid,
                "actions": room,
                "available": cash,
                "rank": round(value, 3),
                "early": details["day"],
                "income": details["camp"],
                "otm": z.total_otm,
            }
            z._badge_frontier = s
            candidates.append((value, z, plan))
    log("three clocks", len(known), len(candidates))
    for row in sorted(candidates, key=lambda r: -r[0])[:6]:
        legalize_opening(row[1])
        log("sail", row[2])
        yield row
