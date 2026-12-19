"""Rate an unfinished map by the actual roads left for every crew.

Solve a capacitated fractional cover with movable endpoints. Price a crossing
whenever a valuable residual district would otherwise stay detached. Carry
these prices back to the live campaign. Results are planning estimates only.
"""

from __future__ import annotations

import warnings
from collections import Counter
from time import perf_counter

import networkx as nx
import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from solver.sweep.global_milp import remaining_food


class Continuation:
    """The current ending positions and each potential first capture bill."""

    def __init__(self, state):
        self.start = perf_counter()
        m = self.m = state.mm
        old = self.old = set(state.s.occupied_tiles)
        self.rho = m.marginal_ev_cutoff
        self.walk = state.eng._bagua_move_occ
        self.budget = remaining_food(state)
        self.origin = {t.team_id: t.tile_id for t in state.s.teams}
        # Contract activated pairs. An unused pair is a potential paid visit.
        rep = self.rep = {
            v: min(v, m.portals[v]) if v in old and m.portals.get(v) in old else v
            for v in m.G
        }
        graph = nx.Graph()
        graph.add_nodes_from(rep.values())
        graph.add_edges_from(
            (rep[u], rep[v]) for u, v in m.G.edges() if rep[u] != rep[v]
        )
        starts = Counter(rep[t] for t in self.origin.values())
        self.graph = graph
        self.nodes = sorted(graph)
        self.ix = idx = {u: i for i, u in enumerate(self.nodes)}
        self.n = n = len(self.nodes)
        self.src = np.array([starts[u] for u in self.nodes], dtype=float)
        self.total = sum(starts.values())
        self.edges = list(graph.edges())
        self.e = e = len(self.edges)
        self.a, self.b = np.array([(idx[x], idx[y]) for x, y in self.edges], np.int32).T
        self.act = np.array([v not in old for v in self.nodes], bool)
        cost = self.cost = np.array(
            [float(m.post_cost[u]) if u not in old else 0.0 for u in self.nodes]
        )
        exp = self.exp = np.array(
            [float(m.base_exp[u]) if u not in old else 0.0 for u in self.nodes]
        )
        self.prize = exp / self.rho - cost
        self.important = self.prize > self.walk * 0.7
        self.crosses = set()
        self.r = []
        self.c = []
        self.x = []
        self.bounds = []
        self.f = 2 * e
        self.repeat = 2 * e + n
        self.ends = 2 * e + 2 * n
        self.nvar = 2 * e + 3 * n
        self.margin = (
            state.pure_exp()
            + m.eng.weekly_plan.total
            * len({m.eng.calendar.cycle_of(i) for i in range(1, m.playable_days + 1)})
            - sum(
                int(line.split()[1])
                for line in state.lines
                if line.startswith("CLAIM_WEEKLY ")
            )
        )
        self.degree = self._degrees()
        self.cut_history = []
        self.shadow = {}

    def _degrees(self):
        n, e = self.n, self.e
        edges = np.arange(e)
        cells = np.arange(n)
        # degree = 2*fresh + 2*revisits + origin - end
        rows = np.concatenate(
            (self.a, self.b, self.a, self.b, cells, cells, cells, np.full(n, n))
        )
        cols = np.concatenate(
            (
                edges,
                edges,
                edges + e,
                edges + e,
                cells + self.f,
                cells + self.repeat,
                cells + self.ends,
                cells + self.ends,
            )
        )
        data = np.concatenate((np.ones(4 * e), np.full(2 * n, -2.0), np.ones(2 * n)))
        return coo_matrix((data, (rows, cols)), shape=(n + 1, self.nvar)).tocsc()

    def add(self, cols, values, rhs):
        self.r.extend([len(self.bounds)] * len(cols))
        self.c.extend(cols)
        self.x.extend(values)
        self.bounds.append(rhs)

    def cut(self, block, anchor):
        """A visited district with no launch needs two ports or one endpoint."""
        members = tuple(sorted(block))
        if not members or (members, anchor) in self.crosses:
            return False
        mask = np.zeros(self.n, bool)
        mask[list(members)] = True
        if self.src[mask].sum():
            return False
        self.crosses.add((members, anchor))
        border = np.flatnonzero(mask[self.a] != mask[self.b])
        variables = [*border, *(border + self.e), *(np.asarray(members) + self.ends)]
        self.add(variables + [self.f + anchor], [-1.0] * len(variables) + [2.0], 0.0)
        return True

    def price_frontiers(self, depth):
        """Add cuts from the edge of a free district to its surrounding tolls."""
        graph = self.graph
        nodes = self.nodes
        idx = self.ix
        groups = list(
            nx.connected_components(
                graph.subgraph(
                    [
                        v
                        for i, v in enumerate(nodes)
                        if self.act[i] and self.prize[i] >= -1.0e-7
                    ]
                )
            )
        )
        for group in groups:
            inside = {idx[v] for v in group}
            anchor = max(inside, key=lambda i: self.prize[i])
            if self.prize[anchor] < 0.1 or self.src[list(inside)].sum():
                continue
            self.cut(inside, anchor)
            extra = 5 if self.prize[anchor] >= self.walk * 3 else 0
            for _ in range(depth + extra):
                edge = {idx[u] for i in inside for u in graph[nodes[i]]} - inside
                if not edge or self.src[list(edge)].sum():
                    break
                inside.update(edge)
                if not self.cut(inside, anchor):
                    break

    def split(self, x):
        links = x[: self.e] + x[self.e : self.f]
        keep = links > 1.0e-6
        a, b = self.a[keep], self.b[keep]
        graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(self.n, self.n)).tocsr()
        _, label = connected_components(graph, directed=False)
        remote = set(label) - set(label[self.src > 0])
        first = x[self.f : self.repeat]
        groups = {}
        for i in np.flatnonzero((first > 0.001) & (self.prize > 0.1)):
            if label[i] in remote:
                groups.setdefault(label[i], []).append(i)
        extra = 0
        for k, hot in groups.items():
            key = max(hot, key=lambda u: self.prize[u] * first[u])
            if (
                2 * first[key]
                <= sum(x[self.ends + i] for i in np.flatnonzero(label == k)) + 0.00001
            ):
                continue
            extra += self.cut(np.flatnonzero(label == k), key)
        return extra

    def solve(self, *, passes=4, depth=2, epsilon=0.0002, deadline=float("inf")):
        self.price_frontiers(depth)
        # Select the position of the final visit of the last crew in the
        # same model as payment for the trip. A second traversal is allowed.
        first_ub = self.act.astype(float)
        limits = np.r_[
            np.ones(self.f), first_ub, np.full(self.n, 3.0), np.maximum(1, self.src)
        ]
        # An endpoint cannot be moved across disconnected components. In
        # particular, a fractional terminal on an unlaunched island would
        # otherwise permit a fraction of each collectible there.
        for component in nx.connected_components(self.graph):
            if len(component) == self.n:
                break
            indexes = np.array(sorted(self.ix[u] for u in component))
            crews = self.src[indexes].sum()
            if crews:
                self.add(self.ends + indexes, np.ones(len(indexes)), crews)
            else:
                for offset in (self.f, self.repeat, self.ends):
                    limits[offset + indexes] = 0.0
        # Repeat implies a first service on fresh land. Without it, a cell
        # costing more than one paid step can be crossed without capture.
        for i in np.flatnonzero(self.act):
            self.add([self.repeat + i, self.f + i], [1.0, -3.0], 0)
        self.add(
            [*range(self.f, self.ends)],
            [*self.cost, *np.full(self.n, self.walk)],
            self.budget,
        )
        fees = np.r_[
            np.full(self.e, epsilon),
            np.full(self.e, 0.09),
            -self.prize,
            np.full(self.n, self.walk),
            np.zeros(self.n),
        ]
        rounds = 0
        for k in range(passes):
            left = deadline - perf_counter()
            if left <= 0:
                raise TimeoutError("Continuation screen exhausted its budget")
            lhs = coo_matrix(
                (self.x, (self.r, self.c)), shape=(len(self.bounds), self.nvar)
            ).tocsc()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                sol = linprog(
                    fees,
                    A_ub=lhs,
                    b_ub=self.bounds,
                    A_eq=self.degree,
                    b_eq=np.r_[self.src, self.total],
                    bounds=np.c_[np.zeros(self.nvar), limits],
                    method="highs-ds",
                    options={"threads": 1, "presolve": True,
                             **({"time_limit": left} if left < float("inf") else {})},
                )
            if sol.status == 1:
                raise TimeoutError(sol.message)
            if not sol.success:
                raise RuntimeError(sol.message)
            rounds += 1
            extra = self.split(sol.x) if k + 1 < passes else 0
            self.cut_history.append((len(self.crosses), extra))
            if not extra:
                break
        x = sol.x
        self.shadow = {
            v: float(
                np.clip(
                    -sol.upper.marginals[i + self.f] - max(0, self.prize[i]),
                    0,
                    self.walk,
                )
            )
            for i, v in enumerate(self.nodes)
            if self.act[i]
        }
        use = x[self.f : self.repeat]
        old = x[self.repeat : self.ends]
        missed = float(np.maximum(self.prize, 0) @ (1 - use))
        grades = float(np.maximum(-self.prize, 0) @ use)
        paid = float(old.sum() * self.walk)
        toll = missed + paid + grades
        # The working forecast assumes any slack buys marginal tiles.
        power = self.margin + self.rho * (
            self.budget + np.maximum(self.prize, 0).sum() - toll
        )
        desc = {
            "walk": round(paid, 2),
            "missing": round(missed, 2),
            "grades": round(grades, 2),
            "toll": round(toll, 2),
            "cuts": len(self.crosses),
            "rounds": rounds,
            "open": round(float(self.budget - self.cost @ use - paid), 1),
            "forecast": round(float(power), 3),
            "seconds": round(perf_counter() - self.start, 4),
        }
        return float(power), desc, x


def choose(offers, log, *, quick=50, finalists=9):
    """Use inexpensive disconnected estimates only for the first screening."""
    seen = set()
    entries = []
    start = perf_counter()
    for old, z, meta in sorted(offers, key=lambda row: -row[0]):
        sig = (
            frozenset(z.s.occupied_tiles),
            z.s.food,
            tuple(t.tile_id for t in z.s.teams),
            z.s.day,
        )
        if sig in seen:
            continue
        seen.add(sig)
        model = Continuation(z)
        score, detail, _ = model.solve(passes=1, depth=1)
        entries.append((score, z, meta, old, detail))
        if len(entries) >= quick:
            break
    log("road screen", len(entries), round(perf_counter() - start, 3))
    final = []
    for score, z, meta, old, initial in sorted(entries, key=lambda p: -p[0])[
        :finalists
    ]:
        model = Continuation(z)
        price, detail, _ = model.solve(passes=5, depth=4)
        # A crew on the coast can be marooned once it finishes there.
        # Slightly prefer earlier releases of the two mobile crews.
        delay = max(0, z.s.day - z.mm.s3_end + 3)
        use = price - delay * 1.2
        desc = {
            "prior": round(old, 3),
            "coarse": initial,
            "fine": detail,
            "wait": delay,
        }
        if not final or use > max(p[0] for p in final):
            log("connected continuation", round(score, 3), detail, z.s.day)
        final.append((use, z, meta | {"residual": desc}))
    for _, z, meta in sorted(final, key=lambda p: -p[0]):
        yield z, meta
