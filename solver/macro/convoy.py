"""Open two simultaneous mainland fronts after the early camp deadline.

Keep the island crew moving. It can take over the second merit station, a
supply tower or the entire remaining supply route. Compare the assignments
without allowing a cheap idle crew to suppress the other topologies before
their physical paths have been optimized.
"""

from __future__ import annotations

from itertools import permutations
from random import Random

from solver.macro.mesh import Roads, alter, search


def distribute(tasks, supply, tower, owner, crews, allocation, distance):
    """Reassign pending strategic tasks, retaining the first visit to each camp."""
    road = [[u for u in tasks[t] if u not in supply and u != tower] for t in crews]
    if not all(road):
        return
    for a, b in permutations(sorted(supply)):
        outcomes = []
        if allocation == "together":
            outcomes = [(owner, owner)]
        elif allocation == "other":
            outcomes = [(1 - owner, 1 - owner)]
        elif allocation == "split":
            outcomes = [(0, 1)]
        elif allocation == "station":
            outcomes = [(0, 1), (owner, owner), (1 - owner, 1 - owner)]
        for i, j in outcomes:
            result = [r.copy() for r in road]
            result[i].append(a)
            result[j].append(b)
            result[owner].append(tower)
            cost = (
                distance[road[i][-1]][a]
                + distance[road[j][-1] if i != j else a][b]
                + distance[result[owner][-2]][tower]
            )
            yield cost, tuple(tuple(p) for p in result)


class Convoy(Roads):
    def arrange(self, parts):
        m = self.m
        self.away = next(
            i
            for i, t in enumerate(self.actor)
            if m.mg.component_of[self.s.s.team(t).tile_id] != m.start_comp
        )
        self.owner = self.away if "island" in parts else 1 - self.away
        self.tower = self.merit.root
        self.stocks = set(dict(m.supply_towers)) - self.s.s.occupied_tiles
        self.role = next(
            v for v in parts if v in {"together", "other", "split", "station"}
        )
        self.reverse = "reverse" in parts
        self.reserve_camps = True
        self.activity = set(m.camps) | self.stocks | {self.tower}
        self.reorder = "flex" in parts

    def valid(self, orders):
        if not orders[self.owner] or orders[self.owner][-1] != self.tower:
            return False
        if any(not p for p in orders):
            return False
        k = len(set(orders[self.owner]) & self.stocks)
        if self.role == "together" and k != len(self.stocks):
            return False
        if self.role == "split" and k != 1:
            return False
        if self.role == "other" and k:
            return False
        for p in orders:
            closing = False
            for v in p:
                if v in self.stocks:
                    closing = True
                if closing and v in self.m.camps:
                    return False
        return True

    def sources(self):
        m = self.m
        dist = {
            v: m.bfs_dist(v, True)
            for v in sorted(self.activity | set(m.wm_super_targets) | set(m.merchants))
        }
        seen = set()
        positions = [self.s.s.team(t).tile_id for t in self.actor]
        touch = {self.tower, *self.stocks, *m.wm_super_targets}
        # An inland crew can approach the exposed reward from a different
        # side. Reinsert it between the camps closest to the landing.
        for order in super().sources():
            if not all(order):
                continue
            proposed = [list(p) for p in order]
            p = proposed[self.away]
            indexes = [i for i, v in enumerate(p) if v in m.camps]
            if len(indexes) < 2:
                continue
            flip = p.copy()
            if len(indexes) >= 3:
                i, j = indexes[-2:]
                flip[i : j + 1] = reversed(flip[i : j + 1])
            for branch in [flip] if self.reverse else [p, flip]:
                temp = [q.copy() for q in proposed]
                temp[self.away] = branch
                for rearrange in (False, True):
                    jobs = [r.copy() for r in temp]
                    if rearrange:
                        share = set(m.wm_super_targets) - self.s.s.occupied_tiles
                        jobs = [[v for v in r if v not in share] for r in jobs]
                        for v in sorted(share):
                            options = []
                            for j, r in enumerate(jobs):
                                core = [u for u in r if u not in touch]
                                if not core:
                                    continue
                                d = dist[v]
                                for i, u in enumerate(r):
                                    if u in touch:
                                        continue
                                    x = r[i - 1] if i else positions[j]
                                    added = d[x] + d[u] - m.bfs_dist(x, True)[u]
                                    options.append((added, j, i))
                                options.append(
                                    (d[core[-1]] + 3, j, r.index(core[-1]) + 1)
                                )
                            if options:
                                _, j, k = min(options)
                                jobs[j].insert(k, v)
                    for delta, state in distribute(
                        jobs,
                        self.stocks,
                        self.tower,
                        self.owner,
                        [0, 1],
                        self.role,
                        dist,
                    ):
                        if state in seen or not self.valid(state):
                            continue
                        seen.add(state)
                        yield delta, state

    def mutate(self, orders, rng):
        for _ in range(7):
            modified = alter(self.m, orders, rng)
            if modified == orders or not self.valid(modified):
                continue
            if not self.reorder and any(
                [u for u in a if u in self.m.camps]
                != [u for u in b if u in self.m.camps]
                for a, b in zip(orders, modified)
            ):
                continue
            return modified
        return orders


class Selected(Convoy):
    def sources(self):
        menu = sorted(super().sources())
        if not menu:
            return
        # Keep several unrelated assignments among frequent near ties.
        rng = Random(self.s.s.food + len(menu))
        offered = set()
        batch = []
        rest = []
        for score, state in menu:
            key = tuple(tuple(v for v in p if v in self.activity) for p in state)
            if key not in offered:
                offered.add(key)
                batch.append(state)
            else:
                rest.append(state)
        rng.shuffle(rest)
        merged = batch[:112] + rest[:80]
        yield from merged


def solve(m, parts, seed, iterations, log):
    if "joint" in parts:
        from solver.opening.rendezvous import departures

        best = next(departures(m, parts, seed, log), None)
        if not best:
            return
        _, early, detail = best
    else:
        from solver.opening.passage import choose_passage

        ready = choose_passage(m, "camps-trade", log)
        if not ready:
            return
        _, detail, _, (early, _) = ready
    model = Selected(early, seed, regions=True, dual="dual" in parts)
    model.arrange(parts)
    log(
        "convoy",
        model.role,
        "station",
        model.actor[model.owner],
        "outward",
        model.actor[model.away],
    )
    for z, meta in search(
        early,
        seed,
        log,
        iterations=iterations,
        regions=True,
        dual=model.dual,
        model=model,
    ):
        yield z, meta | {"opening": detail}
        return
