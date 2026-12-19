"""Reachability constraints for moving the roads to charged visits.

Every input is a required first visit by a ground crew before the charge
window. A small Boolean circuit accepts any set of visits that permits each
reward leg at the original price or less. Scroll access requires at least
one exposed neighbour. Old roads are undirected, without portal shortcuts
inside one paid move. The ordinary simulator still executes the result.
"""

from __future__ import annotations

import networkx as nx
import numpy as np


class Access:
    """Registers 0 and 1 are constants. Negative first operands denote OR."""

    def __init__(self):
        self.variables = {}
        self.expressions = {}
        self.gates = []
        self.size = 2
        self.answer = 1
        self.distances = []

    def leaf(self, u):
        if u not in self.variables:
            self.variables[u] = self.size
            self.size += 1
        return self.variables[u]

    def operator(self, x, y, *, either):
        if x == y:
            return x
        if x in (0, 1):
            return x if bool(x) == either else y
        if y in (0, 1):
            return y if bool(y) == either else x
        x, y = sorted((x, y))
        a, b = (-x if either else x), y
        key = a, b
        if key not in self.expressions:
            self.expressions[key] = self.size
            self.gates.append((a, b, self.size))
            self.size += 1
        return self.expressions[key]

    def one_of(self, inputs):
        result = 0
        for item in inputs:
            result = self.operator(result, item, either=True)
            if result == 1:
                break
        return result

    def require(self, r):
        self.answer = self.operator(self.answer, r, either=False)

    def reach(self, g, origin, target, distance, enabled):
        """Encode walks of length at most distance without enumerating paths."""
        if distance < 0:
            return 0
        dist = nx.single_source_shortest_path_length(g, target, cutoff=distance)
        current = {origin: 1}
        for left in range(distance - 1, -1, -1):
            choices = {
                w for v in current for w in g[v] if dist.get(w, distance + 1) <= left
            }
            # Wait at the origin or at any reachable vertex at zero cost.
            # With at-most budgets, the fixed point also includes shorter walks.
            future = {
                u: q for u, q in current.items() if dist.get(u, distance + 1) <= left
            }
            for u in sorted(choices):
                if u == target:
                    future[target] = self.operator(
                        future.get(target, 0),
                        self.one_of(
                            current[v] for v in sorted(g[target]) if v in current
                        ),
                        either=True,
                    )
                    continue
                allowed = enabled(u)
                if allowed == 0:
                    continue
                incoming = self.one_of(
                    current[v] for v in sorted(g[u]) if v in current and v != target
                )
                candidate = self.operator(allowed, incoming, either=False)
                if candidate:
                    future[u] = self.operator(future.get(u, 0), candidate, either=True)
            current = future
        return current.get(target, 0)

    def compile(self, source, front, steps, excluded=()):
        """Produce the circuit without reading or assuming a particular approach."""
        m = source.mm
        positions = {t.team_id: t.tile_id for t in front.s.teams}
        before = set(source.s.occupied_tiles)
        occupied = set(front.s.occupied_tiles)
        blocked = set(excluded) | {u for _, u, _ in steps}

        def enabled(u):
            if u in before:
                return 1
            if u in blocked:
                return 0
            return self.leaf(u)

        for team, goal, fly in steps:
            if goal in occupied:
                raise ValueError("Reward claimed before its turn")
            origin = positions[team]
            if fly:
                self.require(self.one_of(enabled(u) for u in sorted(m.G[goal])))
                self.distances.append(None)
            elif origin != goal:
                graph = m.G.subgraph(occupied | {goal})
                steps_paid = nx.shortest_path_length(graph, origin, goal)
                self.require(self.reach(m.G, origin, goal, steps_paid, enabled))
                self.distances.append(steps_paid)
            positions[team] = goal
            before.add(goal)
            occupied.add(goal)
        self.prune()
        if not self.test(front.s.occupied_tiles):
            raise ValueError("Access circuit rejected the current departure")
        return self

    def prune(self):
        needed = {0, 1, self.answer}
        keep = []
        for a, b, c in reversed(self.gates):
            if c in needed:
                needed.update((abs(a), b))
                keep.append((a, b, c))
        index = {k: i for i, k in enumerate(sorted(needed))}
        self.variables = {u: index[k] for u, k in self.variables.items() if k in index}
        self.gates = [
            (index[abs(a)] * (1 if a > 0 else -1), index[b], index[c])
            for a, b, c in reversed(keep)
        ]
        self.expressions = {(a, b): c for a, b, c in self.gates}
        self.answer = index[self.answer]
        self.size = len(index)

    def test(self, occupied):
        values = [False] * self.size
        values[1] = True
        for u, key in self.variables.items():
            values[key] = u in occupied
        for a, b, c in self.gates:
            values[c] = (
                (values[-a] or values[b]) if a < 0 else (values[a] and values[b])
            )
        return values[self.answer]

    def install(self, rules, physical, cells, finish):
        if len(self.gates) > finish:
            raise ValueError("Excessive number of road dependencies")
        width = 17
        expanded = np.zeros((len(rules), width), np.int32)
        expanded[:, : rules.shape[1]] = rules
        by_node = np.asarray([self.variables.get(u, 0) for u in cells], dtype=np.int32)
        expanded[:finish, 13] = by_node[np.asarray(physical[:finish])]
        if self.gates:
            expanded[: len(self.gates), 14:17] = self.gates
        expanded[finish, 13:16] = self.size, len(self.gates), self.answer
        return expanded
