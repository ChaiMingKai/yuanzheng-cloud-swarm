"""Combine signed exchanges across entire walks, including disconnected pieces.

Every column describes a difference of two unordered edge multisets, plus
a possible move of a terminal. The master chooses changes with a single
food balance, arc availability and actual first-service accounting. End
labels and path directions are assigned only after choosing the bundle.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations, pairwise
from random import Random
from time import perf_counter

from solver.alternative.paid import generate
from solver.alternative.undirected import balance, edge, links, thread
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


@dataclass(frozen=True, slots=True)
class Change:
    removed: tuple
    added: tuple
    ends: tuple
    counts: tuple
    xp: int
    food: int

    @property
    def signature(self):
        return self.ends, self.counts


class Inventory:
    """Produce columns from a newly generated and executed post-award map."""

    def __init__(self, base, paths):
        self.base = base
        self.m = base.mm
        self.paths = paths
        self.old = base.s.occupied_tiles
        self.counts = Counter(v for p in paths.values() for v in p[1:])
        self.starts = {t: p[0] for t, p in paths.items()}
        self.stops = Counter(p[-1] for p in paths.values())
        self.warm = links(paths)
        self.budget = remaining_food(base) - projected_cost(base, paths)
        self.table = defaultdict(list)
        self.used = set()
        self.graph = self.m.G
        self.allowed = set(self.graph) - set(self.m.portals)
        self.walk = base.eng._bagua_move_occ
        self.rate = self.m.marginal_ev_cutoff
        self.near = defaultdict(list)
        for (a, b), n in self.warm.items():
            if {a, b} <= self.allowed:
                self.near[a].extend([b] * n)
                self.near[b].extend([a] * n)

    def offer(self, removed, added, ends=(), *, tolerance=7.0):
        before = Counter(removed)
        after = Counter(added)
        minus = tuple(sorted((before - after).elements()))
        plus = tuple(sorted((after - before).elements()))
        k = (minus, plus, tuple(ends))
        if k in self.used or (not minus and not plus):
            return
        self.used.add(k)
        if any(self.warm[e] < n for e, n in Counter(minus).items()):
            return
        if any(a == b or b not in self.graph[a] for a, b in plus):
            return
        change = Counter(v for e in plus for v in e)
        change.subtract(v for e in minus for v in e)
        for a, b in ends:
            change[a] -= 1
            change[b] += 1
        if any(x % 2 or u not in self.allowed for u, x in change.items() if x):
            return
        counts = tuple(sorted((u, x // 2) for u, x in change.items() if x))
        if not counts:
            return
        food = xp = 0
        for u, n in counts:
            had = self.counts[u]
            if had + n < 0:
                return
            gain = int(u not in self.old) * (int(had + n > 0) - int(had > 0))
            food += gain * self.m.post_cost[u] + (n - gain) * self.walk
            xp += gain * self.m.base_exp[u]
        if xp - self.rate * food < -tolerance:
            return
        action = Change(minus, plus, tuple(ends), counts, xp, food)
        row = self.table[action.signature]
        row.append(action)
        if len(row) > 5:
            row.sort(key=lambda p: len(p.removed) + len(p.added))
            del row[5:]
        return action

    def segments(self):
        proposals = generate(self.base, self.paths, radius=32, depth=9, flip=True)
        for p in proposals:
            src = self.paths[p.team]
            seq = src[p.start : p.stop + 1]
            if len(seq) < 2:
                continue
            alt = [seq[0], *p.inner, seq[-1]]
            self.offer(
                [edge(a, b) for a, b in pairwise(seq)],
                [edge(a, b) for a, b in pairwise(alt)],
            )
        # A crew is allowed to finish elsewhere or shed several ordinary cells.
        for path in self.paths.values():
            for i in range(1, min(14, len(path))):
                seq = path[-i - 1 :]
                if any(v not in self.allowed for v in seq):
                    break
                self.offer(
                    [edge(a, b) for a, b in pairwise(seq)], [], [(seq[-1], seq[0])]
                )
            for u in self.graph[path[-1]]:
                self.offer([], [edge(path[-1], u)], [(path[-1], u)])

    def useful(self):
        for u in self.allowed:
            count = self.counts[u]
            earn = (
                (self.m.base_exp[u] / self.rate - self.m.post_cost[u])
                if u not in self.old
                else 0
            )
            if count > int(u not in self.old) or (count and earn < -0.01):
                yield u, -1
            elif not count and earn > 0.01:
                yield u, 1

    def ribbons(self, rng, *, breadth=6, depth=12):
        """Enumerate exchanges with two loose ends on other crews or remote streets.

        An alternating path through previously used and unused edges has
        zero effect on all interior visit counts. End imbalances can be
        combined by cancelling a visit or by adding a desirable new cell.
        The intermediate result need not be connected.
        """
        signed = list(self.useful())
        spare = [
            u
            for u in self.counts
            if u in self.allowed
            and self.counts[u] == 1
            and u not in self.old
            and abs(self.m.ev_ratio[u] - self.rate) < 0.001
        ]
        rng.shuffle(spare)
        signed.extend((u, -1) for u in spare[:45])
        rng.shuffle(signed)
        for v, delta in signed:
            if delta < 0:
                mates = list(combinations(self.near[v], 2))
            else:
                eligible = [a for a in self.graph[v] if self.near.get(a)]
                mates = list(combinations(eligible, 2))
            rng.shuffle(mates)
            for a, b in mates[:breadth]:
                first = [edge(v, a), edge(v, b)]
                banned = set(first)
                free = delta < 0
                # Each state asks for a new (+) or an existing (-) edge.
                # Only matched endpoints and single service deviations have cost.
                queue = deque([(a, free, (), (), None)])
                seen = Counter()
                found = 0
                while queue and found < 7:
                    u, expand, drop, add, extra = queue.popleft()
                    if len(add) + len(drop) > depth:
                        continue
                    if u == b and expand != free:
                        r = (*first, *drop) if free else drop
                        q = add if free else (*first, *add)
                        if self.offer(r, q):
                            found += 1
                        continue
                    tag = u, expand, extra is not None
                    if seen[tag] >= 2:
                        continue
                    seen[tag] += 1
                    opts = list(self.graph[u] if expand else self.near[u])
                    rng.shuffle(opts)
                    for w in opts:
                        if w not in self.allowed or w == v:
                            continue
                        link = edge(u, w)
                        if link in add or link in drop or link in banned:
                            continue
                        if (
                            expand
                            and w != b
                            and not self.near.get(w)
                            and (
                                extra is not None
                                or w in self.old
                                or self.m.ev_ratio[w] < self.rate - 0.001
                            )
                        ):
                            continue
                        minus = drop if expand else (*drop, link)
                        plus = (*add, link) if expand else add
                        if w == b and expand == free:
                            queue.appendleft((w, not expand, minus, plus, extra))
                        elif w in self.near:
                            queue.append((w, not expand, minus, plus, extra))
                        if extra is None and w != b:
                            if not expand:
                                if not self.counts[w] or (
                                    w not in self.old
                                    and self.m.ev_ratio[w] > self.rate + 0.005
                                ):
                                    continue
                            elif (
                                w in self.old
                                or self.counts[w]
                                or self.m.ev_ratio[w] < self.rate - 0.001
                            ):
                                continue
                            queue.append((w, expand, minus, plus, w))

    def sample(self, rng, limit=1600):
        """Diverse reconnections with the same net collection are interchangeable only for pricing."""
        groups = []
        pool = []
        for group in self.table.values():
            ranked = sorted(
                group,
                key=lambda p: (len(p.removed) + len(p.added)) * rng.uniform(0.75, 1.4),
            )
            col = ranked[0]
            diff = col.xp / self.rate - col.food
            key = diff + rng.uniform(-4, 4) - 0.07 * len(col.removed)
            groups.append((-key, rng.random(), col))
            if len(ranked) > 1:
                pool.extend(ranked[1:])
        proposals = [row[2] for row in sorted(groups)[:limit]]
        if len(proposals) < limit:
            rng.shuffle(pool)
            proposals.extend(pool[: limit - len(proposals)])
        return proposals

    def changes(self, choices):
        count = self.warm.copy()
        stops = self.stops.copy()
        for col in choices:
            count.subtract(col.removed)
            count.update(col.added)
            for a, b in col.ends:
                stops[a] -= 1
                stops[b] += 1
        if min(count.values(), default=0) < 0 or min(stops.values(), default=0) < 0:
            raise ArithmeticError("A selected physical arc or endpoint was unavailable")
        return +count, +stops

    def plan(self, rng, options, *, seconds, attempts=24, strict=True):
        from solver.alternative.fourth import cp

        until = perf_counter() + seconds
        model = cp.CpModel()
        on = [model.new_bool_var("") for _ in options]
        service = defaultdict(list)
        occupied = defaultdict(list)
        original = defaultdict(list)
        incidence = defaultdict(list)
        ends = defaultdict(list)
        impact = defaultdict(list)
        for x, col in zip(on, options):
            for u, delta in col.counts:
                service[u].append(x)
                impact[u].append(x * delta)
            for key in col.removed:
                occupied[key].append(x)
                incidence[key].append(-x)
            for key in col.added:
                incidence[key].append(x)
            for a, b in col.ends:
                original[a].append(x)
                ends[a].append(-x)
                ends[b].append(x)
        for seq in service.values():
            if len(seq) > 1:
                model.add_at_most_one(seq)
        for key, seq in occupied.items():
            if len(seq) > self.warm[key]:
                model.add(sum(seq) <= self.warm[key])
        for v, seq in original.items():
            model.add(sum(seq) <= self.stops[v])
        xp = sum(x * col.xp for x, col in zip(on, options))
        food = sum(x * col.food for x, col in zip(on, options))
        complexity = sum(
            x * rng.randrange(1, 5) * (1 + len(col.removed))
            for x, col in zip(on, options)
        )
        model.add(food <= self.budget)
        model.add(xp >= 1 if strict else xp >= 0)
        model.maximize(100000 * xp - 6 * food - complexity)
        solver = cp.CpSolver()
        settings = solver.parameters
        settings.num_workers = int(__import__("os").environ.get("SOLVER_CP_WORKERS", "1"))
        settings.linearization_level = 2
        settings.random_seed = rng.randrange(1 << 29)
        settings.cp_model_probing_level = 0
        settings.symmetry_level = 0
        settings.max_presolve_iterations = 1
        usedcuts = set()
        for i in range(attempts):
            left = until - perf_counter()
            if left < 0.075:
                break
            settings.max_time_in_seconds = min(3.2, left)
            status = solver.solve(model)
            meta = {
                "step": i,
                "status": solver.status_name(status),
                "seconds": round(solver.wall_time, 3),
            }
            if status not in (cp.OPTIMAL, cp.FEASIBLE):
                yield None, meta
                break
            picked = [j for j, x in enumerate(on) if solver.value(x)]
            if not picked:
                break
            bundle = [options[j] for j in picked]
            counts, stops = self.changes(bundle)
            curves, cuts = thread(
                self.graph, counts, self.starts, stops, rng, attempts=4
            )
            gain = solver.value(xp)
            spent = solver.value(food)
            meta.update(
                size=len(options),
                picked=len(picked),
                xp=gain,
                food=spent,
                fragments=len(cuts),
            )
            if curves:
                # Global costs must be exactly additive, even across teams
                # or when an entire chain has been reversed by the splice.
                if (
                    projected_cost(self.base, curves)
                    != projected_cost(self.base, self.paths) + spent
                ):
                    raise ArithmeticError("Incorrect road account")
                grown = {u for path in curves.values() for u in path[1:]} - self.old
                usual = self.counts.keys() - self.old
                if (
                    sum(self.m.base_exp[u] for u in grown - usual)
                    - sum(self.m.base_exp[u] for u in usual - grown)
                    != gain
                ):
                    raise ArithmeticError("Incorrect reward account")
                curves = balance(self.base, curves, rng)
                if curves:
                    yield curves, meta
                    if strict:
                        break
                else:
                    meta["unbalanced"] = True
                    yield None, meta
            else:
                yield None, meta
            for block in cuts:
                stamp = frozenset(block)
                if stamp in usedcuts:
                    continue
                usedcuts.add(stamp)
                bridge = []
                for a in block:
                    for b in self.graph[a]:
                        if b in block:
                            continue
                        key = edge(a, b)
                        bridge.append(self.warm[key] + sum(incidence[key]))
                    b = self.m.portals.get(a)
                    if b is not None and b not in block:
                        bridge.append(self.warm[edge(a, b)])
                boundary = sum(bridge)
                roots = sum(v in block for v in self.starts.values())
                terminals = sum(self.stops[v] + sum(ends[v]) for v in block)
                model.add(boundary >= roots - terminals)
                model.add(boundary >= terminals - roots)
                if not roots:
                    anchor = max(
                        sorted(block),
                        key=lambda u: (self.counts[u] > 0, self.m.ev_ratio[u]),
                    )
                    visits = self.counts[anchor] + sum(impact[anchor])
                    chosen = model.new_bool_var("")
                    model.add(visits == 0).only_enforce_if(~chosen)
                    model.add(visits >= 1).only_enforce_if(chosen)
                    model.add(boundary + terminals >= 2 * chosen)
            model.add(sum(on[j] for j in picked) < len(picked))


def pool(base, incumbent, paths, seed, deadline, log):
    from solver.alternative.fourth_circuit import report
    from solver.alternative.recombine import materialize

    rng = Random(seed + 113)
    log("exchange collection", report(base, paths))
    start = perf_counter()
    records = []
    board = None
    for i in range(80):
        if perf_counter() > deadline - 1.0:
            break
        if any(
            base.mm.portals.get(u) == v and v not in base.s.occupied_tiles
            for p in paths.values()
            for u, v in pairwise(p)
        ):
            break
        if board is None:
            board = Inventory(base, paths)
            board.segments()
        if i % 4 == 0 or i % 4 == 1:
            board.ribbons(rng, depth=(8, 13, 16, 20)[(i // 2) % 4])
        options = board.sample(rng, limit=rng.choice((450, 730, 1150, 1750)))
        if not options:
            break
        notes = []
        for proposal, meta in board.plan(
            rng,
            options,
            seconds=min(16.0, deadline - perf_counter()),
            strict=i % 4 != 2,
        ):
            notes.append(meta)
            if not proposal:
                continue
            if min(sweep_ap_room(base, proposal).values()) < 0:
                continue
            try:
                actual, outcome = materialize(base, proposal, seed + 31 * i)
            except ValueError as e:
                meta["rejected"] = str(e)
                continue
            meta.update(
                live=actual.pure_exp(),
                closed=actual.s.day,
                pending=outcome.get("remaining_steps"),
            )
            if (actual.pure_exp(), -actual.total_otm) > (
                incumbent.pure_exp(),
                -incumbent.total_otm,
            ):
                if hasattr(log, "offer"):
                    log.offer(actual, "edge exchanges")
                incumbent = actual
                paths = realized_trails(base, actual)
                meta["promoted"] = True
                log("exchange accepted", i, meta)
                board = None
                break
        log(
            "patch bank",
            i,
            len(options),
            len(notes),
            round(perf_counter() - start, 3),
            notes[-1] if notes else {},
        )
        records.append({"i": i, "options": len(options), "notes": notes})
        if not paths:
            break
    return incumbent, records
