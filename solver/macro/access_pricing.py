"""Joint prices for connecting sparse rewards to productive territory."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from time import perf_counter

import networkx as nx

from solver.core.economic_ledger import access_relaxation, prices, rate


@dataclass(frozen=True)
class Access:
    remaining: float
    corridors: frozenset
    omitted: frozenset
    bound: float = 0.0


def pack(connectors, toll, prize, required, *, seconds, seed):
    """Choose an approach per reward, sharing first-claim costs across roads."""
    from solver.alternative.fourth import cp

    model = cp.CpModel()
    paid = {}
    missing = {}
    users = {}
    for u, options in connectors.items():
        routes = []
        for road in options:
            take = model.new_bool_var("")
            routes.append(take)
            for v in road:
                if toll.get(v, 0):
                    if v not in paid:
                        paid[v] = model.new_bool_var("")
                        users[v] = []
                    model.add(take <= paid[v])
                    users[v].append(take)
        if u not in required:
            missing[u] = model.new_bool_var("")
            routes.append(missing[u])
        model.add_exactly_one(routes)
    for v, uses in users.items():
        model.add(paid[v] <= sum(uses))
    model.minimize(
        sum(toll[v] * x for v, x in paid.items())
        + sum(prize[v] * x for v, x in missing.items())
    )
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_time_in_seconds = seconds
    if solver.solve(model) not in (cp.OPTIMAL, cp.FEASIBLE):
        return None
    return (
        round(solver.objective_value),
        frozenset(u for u, x in paid.items() if solver.value(x)),
        frozenset(u for u, x in missing.items() if solver.value(x)),
    )


class AccessPricing:
    """Cache by the occupied low-grade connectors and outstanding obligations.

    This restricted-path estimate is for ranking. Only the independent
    connected LP relaxation can be used as a lower bound.
    """

    def __init__(self, m, seed):
        from solver.opening.paired_lines import Atlas

        self.m = m
        self.seed = seed
        self.atlas = Atlas(m)
        self.unit = rate(m)[0]
        value = prices(m)
        self.required = (
            set(m.camps)
            | set(m.wm_super_targets)
            | set(dict(m.supply_towers + m.wm_towers))
        )
        if len(m.badge_set) == m.d.medals["themes"]["1"]["badge_count"]:
            self.required.update(m.badge_set)
        g = self.atlas.graph
        self.toll = {v: 0 if v in m.camps else max(0, -value[v]) for v in g}
        self.prize = {v: max(0, value[v]) for v in g}
        self.costly = {u for u in g if self.toll[u]}
        self.core = max(
            nx.connected_components(g.subgraph(set(g) - self.costly)), key=len
        )
        self.goals = (self.required | set(m.merchants)) - self.core
        self.cache = {}
        self.bounds = {}

    def evaluate(self, s, *, deadline=float("inf"), certify=False):
        owned = frozenset(self.atlas.rep[v] for v in s.s.occupied_tiles)
        key = owned & (self.costly | self.goals)
        result = self.cache.get(key)
        if result is None:
            result = self._connect(key, deadline)
            if result is None:
                # Never cache a timeout as a permanent estimate for later rounds.
                missing = frozenset(self.goals - key)
                return Access(
                    sum(self.prize[v] for v in missing) / self.unit,
                    frozenset(),
                    missing,
                )
            self.cache[key] = result
        if certify and deadline - perf_counter() > 20:
            if owned not in self.bounds:
                estimate = access_relaxation(self.m, self.required, owned, rounds=6)
                self.bounds[owned] = estimate.lower / self.unit
            return Access(
                max(result.remaining, self.bounds[owned]),
                result.corridors,
                result.omitted,
                self.bounds[owned],
            )
        return result

    def _connect(self, owned, deadline):
        g = self.atlas.graph
        todo = self.goals - owned
        if not todo:
            return Access(0.0, frozenset(), frozenset())
        toll = {v: self.toll[v] for v in self.costly - owned}
        choices = {v: set() for v in todo}
        # Reprice used connectors to discover alternative shared corridors.
        roots = self.core | owned
        paths = {}
        for iteration in range(3):
            if perf_counter() >= deadline:
                break
            popular = set().union(
                *(set(p) for options in choices.values() for p in options)
            )

            def fee(a, b, attrs, iteration=iteration, popular=popular):
                mult = (0.42 if iteration == 1 else 1.8) if b in popular else 1
                return 1 + toll.get(b, 0) * mult

            paths = nx.multi_source_dijkstra_path(g, roots, weight=fee)
            for v in todo:
                if v in paths:
                    choices[v].add(tuple(u for u in paths[v] if u in toll))
        # Fan in through different final neighbors, even when the direct
        # shortest path is unique.
        if todo and perf_counter() < deadline:
            for v in todo:
                for w in islice(sorted(g[v]), 6):
                    if w in paths and v not in paths[w]:
                        choices[v].add(tuple(u for u in (*paths[w], v) if u in toll))
            seconds = min(0.55, deadline - perf_counter())
            if seconds > 0:
                result = pack(
                    {v: sorted(rows) for v, rows in sorted(choices.items())},
                    toll,
                    self.prize,
                    self.required,
                    seconds=seconds,
                    seed=self.seed,
                )
                if result:
                    cost, cells, missed = result
                    return Access(cost / self.unit, cells, missed)
        return None
