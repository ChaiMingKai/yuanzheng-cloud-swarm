"""An orientation-free integer path cover with variable stops and lazy cuts.

Arcs are undirected and integral. Unused land has degree zero. Each first
visit earns the cell exactly once and further visits incur only a road fee.
Balance sources and sinks before orienting any path. Closed components can be
spliced costlessly into a walk, or separated and priced in the next pass.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import pairwise, permutations
from random import Random
from time import perf_counter

from solver.alternative.recombine import hot_spots, value
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room


def edge(u, v):
    return (u, v) if u < v else (v, u)


def links(paths):
    return Counter(edge(u, v) for p in paths.values() for u, v in pairwise(p))


def _take(adj, a, b):
    adj[a][b] -= 1
    adj[b][a] -= 1
    if not adj[a][b]:
        del adj[a][b]
        del adj[b][a]


def _reach(adj, src, dest=None):
    parent = {src: None}
    queue = deque([src])
    while queue:
        u = queue.popleft()
        if u == dest:
            break
        for v in adj[u]:
            if v not in parent:
                queue.append(v)
                parent[v] = u
    return parent


def _route(adj, a, b):
    parent = _reach(adj, a, b)
    if b not in parent:
        return
    out = [b]
    while out[-1] != a:
        u = parent[out[-1]]
        _take(adj, u, out[-1])
        out.append(u)
    return out[::-1]


def _tour(adj, root, rng):
    seq = []
    stack = [root]
    while stack:
        u = stack[-1]
        if not adj[u]:
            seq.append(stack.pop())
            continue
        v = next(iter(adj[u])) if len(adj[u]) == 1 else rng.choice(list(adj[u]))
        _take(adj, u, v)
        stack.append(v)
    if seq[-1] != root or seq[0] != root:
        raise ValueError("The remaining edges do not form cycles")
    return seq


def _attach(g, line, tour, rng):
    # A splice preserves the number of visits at every physical cell.
    index = {u: i for i, u in enumerate(tour[:-1])}
    joins = []
    for i, u in enumerate(line):
        if u in index:
            joins.append((i, index[u], 0))
    if not joins:
        for i, (a, b) in enumerate(pairwise(line)):
            for u in g[a]:
                if u not in index:
                    continue
                j = index[u]
                n = len(tour) - 1
                if tour[(j - 1) % n] in g[b]:
                    joins.append((i, j, 1))
                if tour[(j + 1) % n] in g[b]:
                    joins.append((i, j, -1))
    if not joins:
        return
    i, j, step = rng.choice(joins)
    if step == 0:
        return line[:i] + tour[j:-1] + tour[: j + 1] + line[i + 1 :]
    n = len(tour) - 1
    return line[: i + 1] + [tour[(j + k * step) % n] for k in range(n)] + line[i + 1 :]


def fragments(count, roots, stops):
    """Separate missing endpoints and disconnected districts on the physical board."""
    adj = defaultdict(Counter)
    for (a, b), n in count.items():
        if n > 0:
            adj[a][b] += n
            adj[b][a] += n
    crew = Counter(roots.values())
    seen = set()
    split = []
    free = []
    for u in [*crew, *stops, *adj]:
        if u in seen:
            continue
        block = set(_reach(adj, u))
        seen.update(block)
        k = sum(crew[a] for a in block)
        q = sum(stops[a] for a in block)
        if k != q:
            split.append(block)
        elif not k:
            free.append(block)
    return adj, split, free


def thread(g, count, roots, stops, rng, *, attempts=5):
    """Orient matched starts, sweep residual loops, splice along a vertex or edge."""
    orig, bad, free = fragments(count, roots, stops)
    if bad:
        return None, bad
    assignments = list(permutations(stops.elements()))
    for k in range(attempts):
        order = list(roots)
        if k:
            rng.shuffle(order)
            rng.shuffle(assignments)
        for ends in assignments:
            adj = {u: row.copy() for u, row in orig.items()}
            paths = {}
            for t, b in zip(order, ends):
                seq = _route(adj, roots[t], b)
                if not seq:
                    break
                paths[t] = seq
            if len(paths) != len(order):
                continue
            todo = []
            for u, row in adj.items():
                if row:
                    todo.append(_tour(adj, u, rng))
            if not todo:
                return paths, []
            while todo:
                rng.shuffle(todo)
                next_round = []
                for tour in todo:
                    for t in sorted(
                        paths, key=lambda x: len(paths[x]) + rng.uniform(-16, 16)
                    ):
                        new = _attach(g, paths[t], tour, rng)
                        if new is not None:
                            paths[t] = new
                            break
                    else:
                        next_round.append(tour)
                if len(next_round) == len(todo):
                    break
                todo = next_round
            if not todo:
                return paths, []
            # A detached loop may be one step wider than a smaller one.
            for j in range(len(todo) - 1, 0, -1):
                for i in range(j):
                    merged = _attach(g, todo[i], todo[j], rng)
                    if merged:
                        todo[i] = merged
                        todo.pop(j)
                        break
            if len(todo) == 1:
                for t, seq in paths.items():
                    new = _attach(g, seq, todo[0], rng)
                    if new:
                        paths[t] = new
                        return paths, []
            break
    return None, free


def balance(base, paths, rng):
    """Move a suffix between neighboring walks to respect remaining crew actions."""
    g = base.mm.G
    rooms = sweep_ap_room(base, paths)

    def deficit(room):
        return sum(max(0, -s) for s in room.values())

    for _ in range(5):
        current = deficit(rooms)
        if not current:
            return paths
        best = None
        for t, line in paths.items():
            if rooms[t] >= 0:
                continue
            for other, a in paths.items():
                if rooms[other] <= 0:
                    continue
                index = defaultdict(list)
                for j, v in enumerate(a):
                    index[v].append(j)
                candidates = []
                for i, u in enumerate(line[:-1]):
                    for v in g[u]:
                        for j in index.get(v, ()):
                            if j + 1 < len(a) and a[j + 1] not in g[u]:
                                continue
                            if line[i + 1] not in g[v]:
                                continue
                            load = len(line) - i - len(a) + j
                            projected = max(0, -rooms[t] - load) + max(
                                0, load - rooms[other]
                            )
                            candidates.append((projected + rng.random(), i, j))
                    for j in index.get(u, ()):
                        candidates.append((rng.random(), i, j))
                for _, i, j in sorted(candidates)[:16]:
                    p = dict(paths)
                    p[t] = line[: i + 1] + a[j + 1 :]
                    p[other] = a[: j + 1] + line[i + 1 :]
                    test = sweep_ap_room(base, p)
                    current_load = deficit(test)
                    if current_load < current and (
                        best is None or current_load < best[0]
                    ):
                        best = current_load, p, test
                        if not current_load:
                            return p
        if not best:
            break
        _, paths, rooms = best
    return paths if min(rooms.values()) >= 0 else None


class Mosaic:
    """One materialized sweep expressed in first visits, repeats and unit arcs."""

    def __init__(
        self, base, paths, active, seed, *, hard=False, toll=1.0, max_changes=None
    ):
        from solver.alternative.fourth import cp

        self.paths = paths
        self.base = base
        m = base.mm
        self.seed = seed
        rng = Random(seed)
        active = set(active) - set(m.portals)
        self.roots = {t: p[0] for t, p in paths.items()}
        count = self.count = links(paths)
        starts = Counter(self.roots.values())
        stops = self.stops = Counter(p[-1] for p in paths.values())
        prior = Counter(v for p in paths.values() for v in p[1:])
        self.prior = prior
        old = base.s.occupied_tiles
        clock = m.eng._bagua_move_occ
        model = self.model = cp.CpModel()

        def var(ub, n):
            if not ub:
                return 0
            x = model.new_bool_var("") if ub == 1 else model.new_int_var(0, ub, "")
            model.add_hint(x, n)
            return x

        inward = defaultdict(list)
        obj = []
        travel = []
        prize = []
        changes = []
        arc = self.arc = {}
        for a in sorted(active):
            for b in sorted(m.G[a]):
                if b <= a or b not in active:
                    continue
                k = count[a, b]
                limit = max(2 if k or a in old or b in old else 1, k)
                x = arc[a, b] = var(limit, k)
                inward[a].append(x)
                inward[b].append(x)
                if k:
                    changes.append(k - x)
                    obj.append(round(toll * rng.uniform(0.65, 1.4) * 100) * x)
                else:
                    obj.append(round(rng.uniform(-0.15, 0.15) * toll * 100) * x)
        if max_changes:
            model.add(sum(changes) <= max_changes)
        for (a, b), k in count.items():
            if (a, b) not in arc:
                inward[a].append(k)
                inward[b].append(k)
        end = self.end = {}
        visit = self.service = {}
        repeats = {}
        self.incident = inward
        self.active = active
        for u in sorted(active):
            n = prior[u]
            earned = int(u not in old and n > 0)
            v = visit[u] = var(int(u not in old), earned)
            r = repeats[u] = var(
                max(n - earned, 2 if u in old or n > 1 else 1), n - earned
            )
            f = end[u] = var(max(1, stops[u]), stops[u])
            model.add(sum(inward[u]) + f == starts[u] + 2 * (v + r))
            if u not in old:
                model.add(r <= max(2, n) * v)
                model.add(f <= v)
                if earned and m.ev_ratio[u] > m.marginal_ev_cutoff + 0.003:
                    model.add(v == 1)
            else:
                model.add(f <= r + starts[u])
            travel.append((v - earned) * m.post_cost[u] + (r - n + earned) * clock)
            prize.append((v - earned) * m.base_exp[u])
        model.add(sum(end.values()) == sum(stops[u] for u in active))
        self.exp = sum(prize)
        self.food = sum(travel)
        slack = remaining_food(base) - projected_cost(base, paths)
        rate = Fraction(m.marginal_ev_cutoff).limit_denominator(10000)
        if hard:
            model.add(self.food <= max(0, slack))
            model.add(self.exp >= 0)
            model.maximize(46000 * self.exp - 45 * self.food + sum(obj))
        else:
            model.add(self.food <= max(0, slack + 780))
            model.add(self.food >= min(0, slack - 2350))
            # Integer representation of net food value. A small tie-breaker
            # favors retained edges but permits distant coordinated changes.
            gain = self.exp * rate.denominator - self.food * rate.numerator
            model.add(gain >= 0)
            model.maximize(20 * gain + sum(obj))
        self.cuts = set()
        self.hard = hard

    def separate(self, block):
        bag = frozenset(block)
        if bag in self.cuts:
            return False
        self.cuts.add(bag)
        # All starts and all endpoints in a component must balance. Any
        # serviced block with no start must connect to a launch by road.
        bounds = [
            self.arc.get((a, b), k)
            for (a, b), k in self.count.items()
            if (a in bag) != (b in bag)
        ]
        for a in bag & self.active:
            for b in self.base.mm.G[a]:
                if b not in self.active or b in bag:
                    continue
                link = edge(a, b)
                if link not in self.count:
                    bounds.append(self.arc[link])
        rows = sum(bounds)
        sources = sum(v in bag for v in self.roots.values())
        stops = sum(self.end.get(v, self.stops[v]) for v in bag)
        model = self.model
        model.add(rows >= stops - sources)
        model.add(rows >= sources - stops)
        if not sources:
            eligible = (bag - self.base.s.occupied_tiles) & (
                self.active | self.prior.keys()
            )
            if eligible:
                anchor = max(
                    eligible,
                    key=lambda v: (v not in self.active, self.base.mm.ev_ratio[v]),
                )
                model.add(rows + stops >= 2 * self.service.get(anchor, 1))
        return True

    def solutions(self, rng, seconds, records, history):
        from solver.alternative.fourth import cp

        allcuts = [k for k in history if self.active.intersection(k)]
        for block in allcuts[-130:]:
            self.separate(block)
        solver = cp.CpSolver()
        p = solver.parameters
        p.num_workers = int(__import__("os").environ.get("SOLVER_CP_WORKERS", "1"))
        p.linearization_level = 2
        p.cp_model_probing_level = 0
        p.symmetry_level = 0
        p.random_seed = self.seed
        p.max_presolve_iterations = 1
        p.repair_hint = False
        until = perf_counter() + seconds
        for i in range(14):
            left = until - perf_counter()
            if left < 0.12:
                break
            p.max_time_in_seconds = min(left, max(0.4, seconds * 0.37))
            status = solver.solve(self.model)
            report = {
                "try": i,
                "status": solver.status_name(status),
                "sec": round(solver.wall_time, 3),
            }
            records.append(report)
            if status not in (cp.OPTIMAL, cp.FEASIBLE):
                break
            score, food = solver.value(self.exp), solver.value(self.food)
            a = self.count.copy()
            for k, v in self.arc.items():
                x = solver.value(v)
                if x:
                    a[k] = x
                elif k in a:
                    del a[k]
            endpoint = self.stops.copy()
            for k, v in self.end.items():
                endpoint[k] = solver.value(v)
            endpoint = +endpoint
            delta = sum((self.count - a).values())
            report.update(added=score, food=food, changed=delta)
            if not delta and a == self.count:
                break
            routes, cuts = thread(self.base.mm.G, a, self.roots, endpoint, rng)
            if cuts:
                fresh = []
                for block in cuts:
                    if self.separate(block):
                        fresh.append(frozenset(block))
                report.update(unrooted=len(cuts), new=len(fresh))
                history.extend(fresh)
                if fresh:
                    continue
            if not routes:
                break
            assert all(routes[t][0] == start for t, start in self.roots.items())
            assert all(
                v in self.base.mm.G[u] or self.base.mm.portals.get(u) == v
                for path in routes.values()
                for u, v in pairwise(path)
            )
            assert (
                projected_cost(self.base, routes)
                == projected_cost(self.base, self.paths) + food
            )
            moved = balance(self.base, routes, rng)
            if moved:
                report["legal_load"] = True
                yield moved
                break
            report["legal_load"] = False
            # Keep the endpoint and connectivity cuts, forbid this
            # deployment of mandatory arcs and let the packing rotate.
            over = sweep_ap_room(self.base, routes)
            for t in routes:
                if over[t] >= 0:
                    continue
                segment = set(routes[t])
                if len(segment) < 3:
                    continue
                inside = [
                    (self.arc[key], k)
                    for key, k in a.items()
                    if key in self.arc and set(key) <= segment
                ]
                if inside:
                    self.model.add(
                        sum(x for x, k in inside) < sum(k for x, k in inside)
                    )


def neighborhoods(base, paths, round_id, rng):
    # Return a cluster of available cells. Most passes contain separated
    # charges, so the optimizer can exchange land between distant regions.
    g = base.mm.G
    tariff = hot_spots(base, paths)
    if round_id % 10 == 0:
        return set(g), "global"
    if round_id % 10 == 5:
        cells = {u for line in paths.values() for u in line}
        radius = 1
        name = "frontier"
    elif round_id % 5 == 1:
        cells = set(tariff) | {p[-1] for p in paths.values()}
        radius = round_id % 3 + 1
        name = "fees"
    elif round_id % 7 == 2:
        cells = {p[-1] for p in paths.values()}
        radius = 7
        name = "ends"
    else:
        choices = sorted(
            tariff, key=lambda u: -(0.5 + rng.random()) * min(24, tariff[u])
        )
        cells = set(choices[: rng.randint(1, 5)])
        cells.update(rng.sample(list(tariff), min(len(tariff), rng.randint(1, 6))))
        radius = rng.randint(2, 5)
        name = "district"
    for _ in range(radius):
        cells.update({v for u in cells for v in g[u]})
    return cells, name


def optimize(base, final, paths, seed, deadline, log):
    from solver.alternative.fourth_circuit import dispatch, report
    from solver.sweep.sweep_pricing import realized_trails

    rng = Random(seed + 2941)
    current = paths
    records = []
    cuts = []
    log("lattice starts", report(base, paths))
    for k in range(128):
        start = perf_counter()
        if start > deadline - 3:
            break
        if k % 4 == 0:
            current = paths
        if any(
            base.mm.portals.get(u) == v and v not in base.s.occupied_tiles
            for p in current.values()
            for u, v in pairwise(p)
        ):
            log("retain first portal activation")
            break
        cells, name = neighborhoods(base, current, k, rng)
        hard = k % 5 in (2, 3)
        toll = rng.choice([0.6, 2.0, 6.0, 12.0])
        if k % 10 == 0:
            toll = 2.3
        model = Mosaic(
            base,
            current,
            cells,
            rng.randrange(1 << 29),
            hard=hard,
            toll=toll,
            max_changes=None if k % 4 == 0 else rng.randrange(45, 140),
        )
        attempts = []
        rec = {
            "round": k,
            "name": name,
            "hard": hard,
            "n": len(cells),
            "steps": attempts,
        }
        seconds = min(
            max(2.3, min(19.0, len(cells) * 0.013)), deadline - perf_counter()
        )
        for alt in model.solutions(rng, seconds, attempts, cuts):
            gain = value(base, alt) - value(base, current)
            rec["net"] = round(gain, 3)
            if gain >= -0.001 or hard:
                current = alt
            if (gain > 0 or hard or value(base, alt) > value(base, paths)) and value(
                base, alt
            ) >= value(base, paths) - 14:
                final, detail = dispatch(
                    base, final, alt, seed + 37 * k, log, hard=True
                )
                rec["dispatch"] = detail
                if detail.get("promoted"):
                    paths = realized_trails(base, final) or alt
                    current = paths
        rec["time"] = round(perf_counter() - start, 3)
        records.append(rec)
        log(
            "lattice",
            k,
            name,
            len(cells),
            rec.get("net"),
            len(attempts),
            len(cuts),
            attempts[-1] if attempts else {},
        )
    return final, records
