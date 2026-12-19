"""Plan distinct walks on the original island by edge multiplicity.

A crew need not visit terminals in a specified order. Its degree imbalances
describe the two ends of a walk. The tip of one crew's scouting walk is
also its departure point after the discount. Connectivity is imposed by
separating cuts and checked when extracting the Euler trails.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from random import Random
from time import perf_counter

import networkx as nx

from solver.macro.commodity import LinearSolution


def corridor(graph, stops, *, extra):
    """Keep the union of near-shortest connections between required sites."""
    distances = {
        p: nx.single_source_shortest_path_length(graph, p) for p in sorted(stops)
    }
    area = set(stops)
    for a, b in combinations(stops, 2):
        if b not in distances[a]:
            continue
        ceiling = distances[a][b] + extra
        area.update(
            u
            for u, d in distances[a].items()
            if d + distances[b].get(u, 10**6) <= ceiling
        )
    return area


def draw(graph, origin, finish):
    """A connected undirected multigraph defines a legal physical traversal."""
    if graph.size() == 0 and origin == finish:
        return [origin]
    if not nx.is_connected(graph) or origin not in graph or finish not in graph:
        raise ValueError("Disconnected circuit")
    if {v for v, d in graph.degree() if d % 2} != ({origin} ^ {finish}):
        raise ValueError("Incorrect end degrees")
    trail = [origin]
    for a, b in nx.eulerian_path(graph, source=origin):
        assert trail[-1] == a
        trail.append(b)
    if trail[-1] != finish:
        raise ValueError("Incorrect path terminal")
    return trail


def flag(model, variables):
    seen = list(variables)
    if not seen:
        return 0
    if len(seen) == 1:
        return seen[0]
    y = model.new_bool_var("")
    for x in seen:
        model.add(y >= x)
    model.add(y <= sum(seen))
    return y


@dataclass
class Walk:
    graph: nx.Graph
    edges: dict
    count: dict
    on: dict
    mandatory: set
    root: int
    start: dict
    finish: dict
    cuts: set

    @classmethod
    def make(cls, model, graph, start, finish, required, root):
        on = {}
        edges = {}
        count = {}
        around = defaultdict(list)
        simple = nx.Graph(graph)
        for a, b in sorted(simple.edges()):
            x = edges[a, b] = model.new_int_var(0, 2, "")
            around[a].append(x)
            around[b].append(x)
        force = set(required) | {root}
        for u in simple:
            begin = start.get(u, 0)
            end = finish.get(u, 0)
            n = count[u] = model.new_int_var(0, max(1, len(around[u])), "")
            use = on[u] = model.new_bool_var("")
            # Degree equals the sum of arrivals and departures.
            model.add(2 * n + begin - end == sum(around[u]))
            model.add(n + begin >= use)
            model.add(use >= end)
            model.add(use >= begin)
            if u in force:
                model.add(use == 1)
        for (a, b), x in edges.items():
            model.add(x <= 2 * on[a])
            model.add(x <= 2 * on[b])
        if not force <= set(on) or not (set(start) | set(finish)) <= set(on):
            raise ValueError("Walk targets outside domain")
        task = cls(simple, edges, count, on, force, root, start, finish, set())
        task.seed_cuts(model)
        return task

    def cut(self, model, component, anchor):
        """Any visited component not containing root needs at least one crossing."""
        side = frozenset(component)
        if self.root in side:
            side = frozenset(set(self.on) - side)
        if not side:
            return False
        fixed = side & self.mandatory
        if fixed:
            anchor = min(fixed)
        if anchor not in side:
            return False
        edge_ids = tuple(
            sorted((a, b) for a, b in self.edges if (a in side) != (b in side))
        )
        partial = [value for v, value in self.start.items() if v in side]
        partial.extend(value for v, value in self.finish.items() if v in side)
        key = (
            edge_ids,
            anchor,
            tuple(sorted(side & (set(self.start) | set(self.finish)))),
        )
        if key in self.cuts:
            return False
        self.cuts.add(key)
        crossing = sum(self.edges[a, b] for a, b in edge_ids)
        # Cut parity is odd when just one endpoint lies inside.
        model.add(crossing >= 2 * self.on[anchor] - sum(partial))
        if partial:
            model.add(crossing >= sum(partial))
        return True

    def seed_cuts(self, model):
        for anchor in sorted(self.mandatory - {self.root}):
            depths = nx.single_source_shortest_path_length(self.graph, anchor)
            for r in range(depths.get(self.root, 1)):
                side = {u for u, d in depths.items() if d <= r}
                self.cut(model, side, anchor)
        for v in nx.articulation_points(self.graph):
            rest = self.graph.subgraph(set(self.on) - {v})
            for group in nx.connected_components(rest):
                if self.root not in group and group & self.mandatory:
                    self.cut(model, group, min(group & self.mandatory))

    def decode(self, model, solver):
        start = next(u for u, q in self.start.items() if solver.value(q))
        end = next(u for u, q in self.finish.items() if solver.value(q))
        g = nx.MultiGraph()
        g.add_nodes_from(u for u, p in self.on.items() if solver.value(p))
        for (u, v), edge in self.edges.items():
            for _ in range(int(solver.value(edge))):
                g.add_edge(u, v)
        if nx.is_connected(g):
            return draw(g, start, end), 0
        amounts = 0
        for side in nx.connected_components(g):
            if self.root in side:
                continue
            anchor = min(side)
            amounts += int(self.cut(model, side, anchor))
            if not side & self.mandatory:
                for u in sorted(side)[1:]:
                    amounts += int(self.cut(model, side, u))
        return None, amounts


def variable_stop(model, domain):
    choose = {u: model.new_bool_var("") for u in sorted(domain)}
    model.add(sum(choose.values()) == 1)
    return choose


class Island:
    def __init__(
        self,
        m,
        enter,
        back,
        exit_node,
        bosses,
        camps,
        *,
        slack=2,
        radius=4,
        extra_charges=0,
        markets=True,
        flip=False,
    ):
        from solver.alternative.fourth import cp

        self.m = m
        self.model = model = cp.CpModel()
        self.range = nx.node_connected_component(m.G, enter)
        away = set(self.range) - set(m.portals)
        normal = away - set(m.badge_bosses) - set(m.camps)
        hidden = {v: next(iter(m.G[v])) for v in bosses}
        active = (set(m.badge_set) & self.range) - set(m.badge_bosses)
        g = nx.Graph(m.G.subgraph(normal | {enter, back, exit_node}))
        market = set(m.merchants) & normal
        self.market = market
        self.start = enter
        self.bosses = set(bosses)
        first, last = bosses[0], bosses[-1]
        exposed = hidden[first]
        if flip:
            exposed = hidden[last]
        self.tip = exposed
        region = nx.single_source_shortest_path_length(g, exposed, cutoff=radius)
        junction = variable_stop(model, set(region) & normal)

        def make(valid, stops, origin, finish, root, spare=slack, other=()):
            target = set(stops) | {root}
            include = set(origin) | set(finish) | target
            arena = m.G.subgraph(valid | include)
            area = corridor(arena, target | set(other), extra=spare) | include
            return Walk.make(model, arena.subgraph(area), origin, finish, target, root)

        aprons = set(hidden.values())
        prefix = active | (aprons if not extra_charges else {hidden[first]})
        self.arms = {}
        self.arms["land"] = make(normal, {enter, back}, {enter: 1}, {back: 1}, enter)
        self.arms["ocean"] = make(
            normal, prefix | {enter}, {enter: 1}, junction, enter, other=aprons
        )
        self.arms["award"] = make(
            normal | set(bosses),
            bosses,
            {first: 1},
            {last: 1},
            first,
            spare=min(slack, 2),
        )
        for u in bosses:
            model.add(self.arms["award"].count[u] == int(u != first))
        self.arms["camp"] = make(
            normal | set(camps),
            camps,
            junction,
            {camps[-1]: 1},
            camps[-1],
            slack + 1,
            other={exposed},
        )
        self.arms["ferry"] = make(
            normal,
            {exit_node, camps[-1]},
            {camps[-1]: 1},
            {exit_node: 1},
            exit_node,
            spare=slack + (7 if markets else 2),
        )
        self.remaining = extra_charges
        self.windows = defaultdict(dict)
        for task, arm in self.arms.items():
            for v, hit in arm.on.items():
                self.windows[v][task] = hit
        if markets:
            for v in market:
                for arm in self.arms.values():
                    if v not in arm.on or v == arm.root:
                        continue
                    levels = nx.single_source_shortest_path_length(arm.graph, v)
                    for r in range(0, min(12, levels.get(arm.root, 1)), 2):
                        side = {u for u, p in levels.items() if p <= r}
                        arm.cut(model, side, v)

    def price(self, seed, *, speed=0.01, rush=0.06, market=1.0, perturb=0.01):
        m, model = self.m, self.model
        rho = m.marginal_ev_cutoff
        random = Random(seed)
        walk = m.eng._move_occupied
        paid = m.eng._bagua_move_occ
        objective = []
        self.metrics = {}
        bonus = []
        value = []
        before = []
        early = []
        repetition = []
        visits = []
        for u, bins in sorted(self.windows.items()):

            def hit(order, bins=bins):
                return flag(model, (bins[k] for k in order if k in bins))

            def count(order, u=u, bins=bins):
                return sum(self.arms[k].count[u] for k in order if k in bins)

            if u == self.start:
                objective.append(walk * count(("land", "ocean", "award")))
                continue
            ready = hit(("land", "ocean"))
            claimed = hit(("land", "ocean", "award"))
            taken = hit(("land", "ocean", "award", "camp"))
            all_legs = hit(tuple(self.arms))
            pre = count(("land", "ocean", "award"))
            post = count(("camp", "ferry"))
            if u in self.bosses:
                continue
            if "award" in bins:
                bonus.append(claimed - ready)
                value.append(
                    (m.max_normal_wm - m.wm_bonus[u]) / rho * (claimed - ready)
                )
            over = pre - claimed
            after = post + claimed - all_legs
            cost = m.post_cost[u]
            grade = cost - m.base_exp[u] / rho
            if u in m.merchants:
                grade *= market
            elif u in m.camps or u in m.portals:
                grade = 0.0
            else:
                grade = max(0.0, grade)
            visits.append(all_legs)
            value.extend(
                [walk * over + paid * after, m.pre_tax[u] * claimed, grade * all_legs]
            )
            before.append(m.pre_tax[u] * claimed + walk * over)
            early.append(taken * cost)
            repetition.append(paid * (count(("camp",)) + claimed - taken))
            objective.append(random.uniform(-perturb, perturb) * all_legs)
        model.add(sum(bonus) <= self.remaining)
        self.metrics = {
            "charge": sum(bonus),
            "first": sum(before),
            "amount": sum(early),
            "cash": sum(before) + sum(early) + sum(repetition),
            "cells": sum(visits),
        }
        objective.extend([sum(value), rush * sum(before), speed * sum(early)])
        self.expense = sum(objective)
        model.minimize(self.expense)
        self.value = sum(value)

    def retime(self, ceiling, weight):
        """Reprice the same circuit choices for a measured early food shortage."""
        deficit = self.model.new_int_var(0, 100000, "")
        self.model.add(deficit >= self.metrics["cash"] - int(ceiling))
        self.model.minimize(self.expense + float(weight) * deficit)

    def solve(self, seconds, seed, *, log=None):
        from solver.alternative.fourth import cp

        begin = perf_counter()
        cuts = 0
        for k in range(50):
            remaining = seconds + begin - perf_counter()
            if remaining < 0.1:
                return None
            lp = LinearSolution(remaining, seed + 5 * k)
            status = lp.solve(self.model)
            if status not in (cp.FEASIBLE, cp.OPTIMAL):
                if log:
                    log("unsolved", k, lp.status_name(status), cuts)
                return None
            walks = {}
            extra = 0
            for name, arm in self.arms.items():
                p, n = arm.decode(self.model, lp)
                walks[name] = p
                extra += n
            if log:
                log(
                    "separate",
                    k,
                    round(lp.objective_value, 2),
                    extra,
                    round(perf_counter() - begin, 2),
                )
            if not extra:
                if not all(walks.values()):
                    raise ValueError("Unresolved circuit")
                stats = {k: int(lp.value(v)) for k, v in self.metrics.items()}
                stats.update(
                    time=round(perf_counter() - begin, 3),
                    cuts=cuts,
                    model=lp.status_name(status),
                    value=round(lp.objective_value, 3),
                    lengths={k: len(p) - 1 for k, p in walks.items()},
                )
                return walks, stats
            cuts += extra
        return None
