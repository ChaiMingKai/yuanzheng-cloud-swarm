"""Reassign successors of an entire paid walk using sparse matching.

Each visit can point to itself (withdraw), to an adjacent visit, or to a
terminal. The perfect matching may move any number of visits simultaneously.
Patch detached cycles along real grid edges. Only replayed walks can be
promoted by the calling solver.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise
from random import Random
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from solver.alternative.recombine import value
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def components(succ, starts):
    """Return open walks and closed segments that need other crews."""
    seen = set()
    roots = set(starts)
    covered = {}
    for a in starts:
        u = a
        route = [a]
        seen.add(a)
        while succ[u] not in roots:
            u = succ[u]
            if u in seen:
                raise ValueError("Assignment has duplicate incoming arc")
            route.append(u)
            seen.add(u)
        covered[a] = route
    loops = []
    for a, b in enumerate(succ):
        if a in seen or a == b:
            continue
        u = a
        ring = []
        while u not in seen:
            seen.add(u)
            ring.append(u)
            u = succ[u]
        if u != a:
            raise ValueError("Not a permutation")
        loops.append(ring)
    return covered, loops


def insertions(segment, ring, adjacency, *, open_end):
    """Edge exchanges between two rings or a ring and a linear walk."""
    locations = {v: i for i, v in enumerate(ring)}
    for i, a in enumerate(segment):
        b = (
            segment[(i + 1) % len(segment)]
            if i + 1 < len(segment) or not open_end
            else None
        )
        for x in adjacency[a]:
            j = locations.get(x)
            if j is None:
                continue
            for sign in (1, -1):
                y = ring[(j - sign) % len(ring)]
                if b is None or b in adjacency[y]:
                    yield i, j, sign
                if len(ring) <= 2:
                    break


def join(segment, ring, choice):
    i, j, sign = choice
    part = [ring[(j + k * sign) % len(ring)] for k in range(len(ring))]
    return segment[: i + 1] + part + segment[i + 1 :]


def patch(trails, loops, adj, weight, ap, capacity, rng, reverse):
    """Join neighboring rings before discarding any low-value orphan."""
    loops = list(loops)
    loads = {a: sum(ap[v] for v in seq) for a, seq in trails.items()}
    missing = []
    while loops:
        nxt = []
        changed = False
        for ring in loops:
            candidates = []
            delta = sum(ap[v] for v in ring)
            for a, line in trails.items():
                spare = capacity[a] - loads[a] - delta
                for pick in insertions(line, ring, adj, open_end=True):
                    if pick[2] < 0 and not reverse:
                        continue
                    candidates.append(
                        (max(0, -spare) * 30 + rng.random() - 0.02 * spare, a, pick)
                    )
            if candidates:
                _, a, choice = min(candidates)
                trails[a] = join(trails[a], ring, choice)
                loads[a] += delta
                changed = True
                continue
            for i, prior in enumerate(nxt):
                choice = next(
                    (
                        p
                        for p in insertions(prior, ring, adj, open_end=False)
                        if reverse or p[2] > 0
                    ),
                    None,
                )
                if choice:
                    nxt[i] = join(prior, ring, choice)
                    changed = True
                    break
            else:
                nxt.append(ring)
        loops = nxt
        if not changed:
            missing = [r for r in loops if sum(weight[u] for u in r) > 0.01]
            break
    return trails, missing


class Successors:
    """An assignment relaxation around one freshly generated set of walks."""

    def __init__(self, base, paths):
        m = self.m = base.mm
        old = base.s.occupied_tiles
        self.paths = paths
        self.start = {}
        self.team = {}
        self.revenue = np.zeros(1)
        physical = []
        at = defaultdict(list)
        warm = {}
        crew = []
        pos = []
        required = set()
        lock = set()
        for t, line in paths.items():
            a = len(physical)
            self.start[t] = a
            self.team[a] = t
            physical.append(line[0])
            pos.append(0)
            crew.append(t)
            u = a
            for j, v in enumerate(line[1:], 1):
                k = len(physical)
                physical.append(v)
                if v in m.portals:
                    required.add(k)
                    lock.add(k)
                    lock.add(u)
                at[v].append(k)
                warm[u] = k
                u = k
                pos.append(j)
                crew.append(t)
            warm[u] = a
        self.active = len(physical)
        # Remote components not touched by any crew contain no legal
        # physical extension. Exclude them before relaxing connectivity.
        usable = (
            {m.mg.component_of[p[0]] for p in paths.values()}
            if hasattr(m, "mg")
            else None
        )
        for v in sorted(m.G):
            if v in at or v in m.portals:
                continue
            if usable is not None and m.mg.component_of[v] not in usable:
                continue
            k = len(physical)
            physical.append(v)
            pos.append(-1)
            crew.append(-1)
            at[v].append(k)
            warm[k] = k
        n = len(physical)
        self.cells = physical
        self.ap = [0] * n
        self.revenue = np.zeros(n)
        self.fee = np.zeros(n)
        for v, indices in at.items():
            for j, i in enumerate(indices):
                if v not in old and not j:
                    self.ap[i] = int(
                        m.d.occupy_action_cost(m.d.tiles[v]).get("value") or 0
                    )
                    self.fee[i] = m.post_cost[v]
                    self.revenue[i] = m.base_exp[v] / m.marginal_ev_cutoff - self.fee[i]
                    if len(indices) > 1:
                        required.add(i)
                else:
                    self.fee[i] = base.eng._bagua_move_occ
                    self.revenue[i] = -self.fee[i]
        self.roots = list(self.start.values())
        self.current = [warm[i] for i in range(n)]
        self.adj = [tuple(i for w in m.G[v] for i in at.get(w, ())) for v in physical]
        self.note = lock
        avail = sweep_ap_room(base, paths)
        self.cap = {
            a: sum(k for i, k in enumerate(self.ap) if crew[i] == t) + max(0, avail[t])
            for t, a in self.start.items()
        }
        # Build CSR once. Only prices and a handful of local cuts change.
        row = []
        col = []
        cost = []
        jumps = []
        gap = []
        changed = []
        endpoint = []
        self.edges = {}
        self.skip = {}
        self.bycell = at
        for i in range(n):
            choices = sorted({*self.adj[i], *self.roots, warm[i]})
            if i not in self.team and i not in required:
                choices.append(i)
            if i in lock:
                choices = [warm[i]]
            for j in choices:
                idx = len(row)
                row.append(i)
                col.append(j)
                self.edges[i, j] = idx
                if i == j and i not in self.team:
                    self.skip[i] = idx
                changed.append(int(warm[i] != j))
                cost.append(0 if i == j else 1)
                cross = (
                    crew[i] != crew[j]
                    and min(crew[i], crew[j]) >= 0
                    and j not in self.team
                )
                jumps.append(int(cross))
                gap.append(
                    min(1.0, max(0.0, (abs(pos[i] - pos[j]) - 7) / 38))
                    if not cross
                    and i != j
                    and min(pos[i], pos[j]) >= 0
                    and j not in self.team
                    else 0.0
                )
                endpoint.append(int(j in self.team))
        self.n = n
        self.r = np.array(row, np.int32)
        self.c = np.array(col, np.int32)
        self.move = np.array(cost)
        self.cross = np.array(jumps)
        self.gap = np.array(gap)
        self.changed = np.array(changed)
        self.endpoint = np.array(endpoint)
        self.targets = [
            i for i in self.skip if self.revenue[i] < -0.01 and i < self.active
        ]
        self.forbid = bool(required.intersection(lock))
        self.budget = remaining_food(base)
        self.balance = self.budget - projected_cost(base, paths)

    def attempt(self, seed, step, *, cuts=6):
        rng = Random(seed)
        engine = np.random.default_rng(seed)
        levy = (0.003, 0.001, 0.008, 0.012, 0.0005, 0.004, 0.023, 0.0014)[step % 8]
        turnover = (0.48, 0.075, 1.2, 0.3, 0.7, 1.9, 0.25, 0.06)[step % 8]
        caution = (2.0, 0.5, 0.15, 0.0, 7.0, 1.4, 0.8, 0.06)[(step // 2) % 8]
        prices = levy * self.fee - self.revenue
        if step % 4 in (1, 3):
            prices[self.targets] *= rng.uniform(1.4, 2.7)
        if step % 3 == 2 and self.targets:
            for i in rng.sample(
                self.targets, min(len(self.targets), rng.randint(1, 6))
            ):
                prices[i] += rng.uniform(18.0, 84.0)
        weight = self.move * prices[self.c] + self.changed * (
            turnover * (0.3 + engine.uniform(0.0, 1.5, size=len(self.r)))
            + caution * (self.cross + 0.21 * self.gap)
            + self.endpoint * turnover * 0.4
        )
        # A positive common translation leaves a perfect matching unchanged.
        weight += max(200.0, 1.0 - np.min(weight))
        stats = {"round": step, "changes": 0, "cuts": 0, "cycles": 0}
        best = None
        for k in range(cuts):
            matrix = coo_matrix(
                (weight, (self.r, self.c)), shape=(self.n, self.n)
            ).tocsr()
            _, solution = min_weight_full_bipartite_matching(matrix)
            succ = solution.tolist()
            if succ == self.current:
                return best, stats
            paths, rings = components(succ, self.roots)
            stats["cycles"] = len(rings)
            stats["changes"] = sum(a != b for a, b in zip(succ, self.current))
            rng.shuffle(rings)
            try_paths, left = patch(
                paths,
                rings,
                self.adj,
                self.revenue,
                self.ap,
                self.cap,
                rng,
                not self.forbid,
            )
            walks = {
                self.team[t]: [self.cells[u] for u in p] for t, p in try_paths.items()
            }
            if any(
                a not in self.m.G[b] and self.m.portals.get(a) != b
                for p in walks.values()
                for a, b in pairwise(p)
            ):
                return best, stats
            best = walks
            if not left:
                return best, stats
            stats["cuts"] += len(left)
            # Penalize the edges actually selected on a detached cycle.
            # The next matching can merge it by replacing many remote arcs.
            for ring in left:
                loss = rng.uniform(1.7, 5.0) * (k + 1) / max(1, len(ring) ** 0.42)
                for a in ring:
                    weight[self.edges[a, succ[a]]] += loss
        return best, stats


def explore(base, paths, *, seed, log, attempts=300, deadline=None):
    budget = remaining_food(base)
    boot = value(base, paths)
    rng = Random(seed)
    current = paths
    match = Successors(base, current)
    previous = -100
    score = boot
    promotions = []
    summary = Counter()
    for k in range(attempts):
        if deadline and k and perf_counter() > deadline:
            break
        proposal, info = match.attempt(rng.randrange(1000000000), k, cuts=7)
        summary["attempts"] += 1
        summary["cycles"] += info["cycles"]
        summary["cuts"] += info["cuts"]
        if proposal is None:
            continue
        summary["complete"] += 1
        slack = budget - projected_cost(base, proposal)
        if slack < -950:
            continue
        room = sweep_ap_room(base, proposal)
        if min(room.values()) < -4:
            continue
        summary["priced"] += 1
        objective = value(base, proposal) - 0.005 * max(0, -slack)
        if objective > score + 0.001:
            current = proposal
            report = info | {
                "gain": round(objective - score, 3),
                "total": round(objective - boot, 3),
                "slack": slack,
                "room": room,
            }
            promotions.append(report)
            log("matching gain", report)
            previous = k
            score = objective
            match = Successors(base, proposal)
            yield current, report
        if k > previous + 128 and promotions:
            break
    log("matching", dict(summary), len(promotions))


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.alternating import Grid
    from solver.alternative.fourth import sweep as route
    from solver.alternative.fourth_circuit import dispatch

    start = perf_counter()
    r, info = route(
        base, seed=seed, toll=toll, seconds=min(160, max(90, 0.38 * seconds)), log=log
    )
    paths = realized_trails(base, r)
    if not paths:
        return r, info
    deadline = start + seconds
    grid = Grid(base)
    rng = Random(seed + 3179)
    events = []
    for j in range(16):
        if j and perf_counter() > deadline - 8:
            break
        active = paths
        price = value(base, active)
        count = 0
        for p, progress in explore(
            base,
            active,
            seed=rng.randrange(1000000000),
            log=log,
            attempts=176,
            deadline=min(deadline, perf_counter() + 19),
        ):
            active = p
            count += 1
        if value(base, active) > price + 0.1:
            r, record = dispatch(base, r, active, seed + j * 42, log, hard=True)
            if record.get("promoted"):
                paths = realized_trails(base, r) or paths
        candidate, meta = grid.optimize(
            active,
            rng.randrange(1000000000),
            heat=rng.uniform(0.3, 5.7),
            iterations=100000,
            reuse=0.09 if j % 3 else 0.0,
            reserve=(0, 540, 1320)[j % 3],
        )
        if value(base, candidate) > value(base, paths) + 0.01:
            r, record = dispatch(base, r, candidate, seed + j * 42 + 17, log, hard=True)
            if record.get("promoted"):
                paths = realized_trails(base, r) or paths
        events.append({"pass": j, "rounds": count, "physical": meta})
        log("matched", events[-1])
    info.update(
        changes=events, seconds=round(perf_counter() - start, 3), score=r.pure_exp()
    )
    return r, info
