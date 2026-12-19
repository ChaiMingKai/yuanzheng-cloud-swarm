"""Alternating paths on the actual hex grid, with three interchangeable ends.

Each visit is a pair of half-edges. An edit removes a visit or opens a seam,
then alternates unused grid edges and current links. Intermediate states can
split a tour and can contain loops. Only a complete set of walks joining every
start to a distinct finish may be accepted. No external solution is read.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise
from random import Random
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from solver.macro.spatial_plan import njit
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost
from solver.sweep.sweep_pricing import realized_trails


@njit
def _reaches(mate, finish, starts, rules):
    """Mark only visits that happen before the two ground crews hand over."""
    registers = np.zeros(rules[finish, 13], np.uint8)
    for start in starts:
        if not rules[start, 6]:
            continue
        side = start * 2
        while True:
            p = mate[side]
            v = p // 2
            if v >= finish:
                break
            registers[rules[v, 13]] = 1
            if rules[v, 5]:
                break
            side = p ^ 1
    registers[0] = 0
    registers[1] = 1
    for k in range(rules[finish, 14]):
        a, b, dst = rules[k, 14], rules[k, 15], rules[k, 16]
        if a < 0:
            registers[dst] = registers[-a] | registers[b]
        else:
            registers[dst] = registers[a] & registers[b]
    return bool(registers[rules[finish, 15]])


@njit
def _legal(mate, finish, starts, limit, loads, size, rules):
    """A matching is complete only if all visits lie on a crew path."""
    seen = 0
    shared = rules.shape[1] >= 10 and rules[starts[0], 8] > 0
    first = second = 0
    for j in range(len(starts)):
        port = 2 * starts[j]
        left = limit[j]
        stamp = 0
        spent = 0
        paving = rules[starts[j], 6] != 0
        while True:
            to = mate[port]
            if to < 0:
                return False
            vertex = to // 2
            if vertex >= finish:
                if rules[vertex, 0] and rules[vertex, 0] != j + 1:
                    return False
                break
            seen += 1
            if seen > size:
                return False
            if vertex >= starts[0]:
                return False
            left -= loads[vertex]
            if left < 0:
                return False
            if paving:
                if rules[vertex, 6]:
                    return False
                spent += rules[vertex, 3]
            if rules[vertex, 0]:
                if rules[vertex, 0] != j + 1:
                    return False
                if rules[vertex, 1]:
                    stamp += 1
                    if stamp != rules[vertex, 1]:
                        return False
                if rules[vertex, 2] > 0 and limit[j] - left > rules[vertex, 2]:
                    return False
                if rules[vertex, 4] > 0 and spent > rules[vertex, 4]:
                    return False
                if shared:
                    mark = rules[vertex, 7]
                    if mark & 1:
                        first += spent
                        if first > rules[starts[0], 8]:
                            return False
                    if mark & 2:
                        second += spent
                        if second > rules[starts[0], 9]:
                            return False
                if rules[vertex, 5]:
                    # Unused action points before the wait cannot be
                    # banked in excess of the game's storage limit.
                    left = min(left, rules[vertex, 5] - 1)
                    paving = False
            port = to ^ 1
    if seen != size:
        return False
    if rules.shape[1] >= 17:
        return _reaches(mate, finish, starts, rules)
    return True


@njit
def _score(value, cash):
    if cash < 0:
        return value + 0.040 * cash
    return value - 0.0015 * cash


@njit
def _ration(mate, finish, starts, rules):
    """Evaluate charges in visit order on each complete physical walk."""
    if rules.shape[1] < 13:
        return 0
    bank = 0
    for origin in starts:
        side = 2 * origin
        left = 0
        while True:
            link = mate[side]
            i = link // 2
            if i >= finish:
                break
            if rules[i, 10]:
                if left > 0:
                    bank += rules[i, 11]
                    left -= 1
                left += rules[i, 12]
            side = link ^ 1
    return bank


@njit
def _join(mate, a, b):
    mate[a] = b
    mate[b] = a


def restrict_revisits(rules, physical, first_copy, stop):
    """A tile claimed during the flight cannot be crossed earlier by any visit."""
    if stop > first_copy:
        rules[first_copy:stop, 6] = rules[physical[first_copy:stop], 6]


@njit
def improve(
    mate,
    physical,
    neighbors,
    links,
    distance,
    price,
    benefit,
    loads,
    starts,
    finish,
    limit,
    lock,
    rules,
    primary,
    iterations,
    seed,
    balance,
    heat,
    reuse,
):
    """Alternate links through several occupied regions, and change membership."""
    np.random.seed(seed)
    n = len(physical)
    maxdepth = 23
    teams = len(starts)
    cut = starts[0]
    samples = np.zeros(10, np.int64)
    taboo = np.zeros(n, np.int64)
    live = np.zeros(n, np.int32)
    counts = np.zeros(len(neighbors), np.int32)
    size = 0
    for i in range(cut):
        if mate[i * 2] >= 0:
            live[size] = i
            size += 1
            counts[physical[i]] += 1
    if not _legal(mate, finish, starts, limit, loads, size, rules):
        samples[0] = -1
        return mate, samples
    vouchers = rules.shape[1] >= 13
    saved = _ration(mate, finish, starts, rules)
    balance += saved
    bucket = np.zeros(cut, np.int32)
    bucket_size = 0
    best = mate.copy()
    value = 0.0
    cash = balance
    score = _score(value, cash)
    best_score = score
    left = np.zeros(maxdepth + 1, np.int32)
    right = np.zeros(maxdepth + 1, np.int32)
    cum = np.zeros(maxdepth + 1)
    cashflow = np.zeros(maxdepth + 1, np.int64)
    amount = np.zeros(maxdepth + 1, np.int32)
    fresh = np.zeros(maxdepth + 1, np.uint8)
    count = np.zeros(maxdepth + 1, np.int32)
    option = np.zeros((maxdepth + 1, 94), np.int32)
    order = np.zeros((maxdepth + 1, 94))
    for trial in range(1, iterations + 1):
        if not size:
            break
        if trial % 3072 == 1:
            bucket_size = 0
            for q in range(size):
                i = live[q]
                if not lock[i] and not rules[i, 0] and benefit[i] < -0.01:
                    bucket[bucket_size] = i
                    bucket_size += 1
        # Pick a costly visit, or break a link to expand an entirely new
        # area. At some seams the only possible gain is moving an open end.
        ix = np.random.randint(size)
        vertex = live[ix]
        if bucket_size and np.random.random() < 0.54:
            vertex = bucket[np.random.randint(bucket_size)]
            if mate[2 * vertex] < 0:
                continue
            ix = -1
        if lock[vertex]:
            continue
        u = physical[vertex]
        temp = 0.005 + heat * (1.0 - trial / iterations) ** 2
        omit = benefit[vertex] < 0.001 or (
            benefit[vertex] < 9 and np.random.random() < 0.12
        )
        if benefit[vertex] >= 0 and np.random.random() < 0.45:
            omit = False
        if vouchers and rules[vertex, 12]:
            omit = False
        if rules[vertex, 0] or (primary[vertex] and counts[u] > 1):
            omit = False
        if omit:
            first = 2 * vertex + np.random.randint(2)
            a = mate[first]
            b = mate[first ^ 1]
            gain = -benefit[vertex]
            refund = price[vertex]
            taboo[vertex] = trial
        else:
            a = 2 * vertex + np.random.randint(2)
            b = mate[a]
            first = -1
            gain = 0.0
            refund = 0
        if a < 0 or b < 0 or lock[a // 2] or lock[b // 2] or a // 2 == b // 2:
            continue
        if a // 2 >= finish or (b // 2 < finish and np.random.random() < 0.5):
            a, b = b, a
            if omit:
                first = first ^ 1
        if a // 2 >= finish:
            continue
        taboo[a // 2] = trial
        taboo[b // 2] = trial
        depth = 0
        left[0] = a
        cum[0] = gain
        cashflow[0] = refund
        amount[0] = 0
        descend = True
        trials = 0
        height = np.random.randint(4, maxdepth + 1)
        budget = 16 if not omit else 60
        if bucket_size and omit and benefit[vertex] < 0:
            budget = 112
        # Bias toward link rotations for interior visits and fresh shoulders
        # for a dead end. The price includes every new visit in this chain.
        preference = np.random.random() * 2.2 - 1.55
        while depth >= 0 and trials < budget:
            x = left[depth]
            if descend:
                trials += 1
                c = x // 2
                here = physical[c]
                dist = (
                    0
                    if b // 2 >= finish or c >= finish
                    else distance[here, physical[b // 2]]
                )
                close = dist == 1 or c >= finish or b // 2 >= finish
                if c >= finish and b // 2 >= finish:
                    close = False
                if close and (depth or omit) and c != b // 2:
                    profit = value + cum[depth]
                    money = cash + cashflow[depth]
                    change = _score(profit, money) - score
                    # Do not constantly "solve" an open seam by immediately
                    # returning it to the same free terminal.
                    if (
                        change >= 0
                        or np.random.random() < np.exp(max(-80.0, change / temp))
                    ) and ((change != 0 or np.random.random() < 0.35) or omit):
                        samples[1] += 1
                        if omit:
                            mate[first] = mate[first ^ 1] = -1
                        for j in range(depth):
                            _join(mate, left[j], right[j])
                        _join(mate, x, b)
                        new_size = size + amount[depth] - int(omit)
                        ok = _legal(mate, finish, starts, limit, loads, new_size, rules)
                        if ok and vouchers:
                            actual = _ration(mate, finish, starts, rules)
                            if actual != saved:
                                profit += actual - saved
                                money += actual - saved
                                revised = _score(profit, money) - score
                                if revised < min(0.0, change):
                                    ok = np.random.random() < np.exp(
                                        max(-80.0, (revised - min(0.0, change)) / temp)
                                    )
                                change = revised
                            if ok:
                                saved = actual
                        if ok:
                            if omit:
                                if ix < 0:
                                    for j in range(size):
                                        if live[j] == vertex:
                                            ix = j
                                            break
                                size -= 1
                                live[ix] = live[size]
                                counts[u] -= 1
                                samples[3] += 1
                            for j in range(depth):
                                if fresh[j]:
                                    w = right[j] // 2
                                    live[size] = w
                                    counts[physical[w]] += 1
                                    size += 1
                                    samples[4] += 1
                            samples[2] += 1
                            samples[5] += depth
                            value, cash = profit, money
                            score += change
                            if score > best_score + 1e-6 and cash >= min(balance, 0):
                                best[:] = mate
                                best_score = score
                                samples[6] += 1
                                samples[7] = round(100 * value)
                                samples[8] = cash
                                samples[9] = trial
                            break
                        # Restore every cut, including the optional removed
                        # visit. Each rotated link was taken from one pair.
                        for j in range(depth):
                            if fresh[j]:
                                mate[right[j]] = mate[right[j] ^ 1] = -1
                            else:
                                _join(mate, right[j], left[j + 1])
                        if omit:
                            _join(mate, first, a)
                            _join(mate, first ^ 1, b)
                        else:
                            _join(mate, a, b)
                count[depth] = 0
                descend = False
                if depth < height and c < finish:
                    nb = links[here]
                    cnt = 0
                    for v in nb:
                        if v < 0:
                            break
                        if taboo[v] == trial or lock[v]:
                            continue
                        i = 2 * v
                        if mate[i] < 0:
                            if v >= cut:
                                continue
                            if primary[v]:
                                if counts[physical[v]] > 0:
                                    continue
                            else:
                                # A new paid shoulder can thread a route
                                # across an old seam but can never be
                                # substituted for a first capture.
                                if (
                                    reuse <= 0.0
                                    or mate[2 * physical[v]] < 0
                                    or (omit and u == physical[v])
                                    or np.random.random() >= reuse
                                ):
                                    continue
                            if amount[depth] >= 5:
                                continue
                            # Temporary debt can be offset by deleting an
                            # ordinary visit elsewhere in the same search.
                            if cash + cashflow[depth] - price[v] < -360:
                                continue
                            d = (
                                0
                                if b // 2 >= finish
                                else distance[physical[v], physical[b // 2]]
                            )
                            if d > 2 * (height - depth) + 1:
                                continue
                            option[depth, cnt] = i
                            order[depth, cnt] = (
                                0.39 * d
                                + np.random.random() * 2.4
                                + preference
                                - min(15.0, benefit[v]) * 0.16
                            )
                            cnt += 1
                        else:
                            for t in range(2):
                                p = i + t
                                y = mate[p]
                                if y < 0 or taboo[y // 2] == trial or lock[y // 2]:
                                    continue
                                if y // 2 >= finish and b // 2 >= finish:
                                    continue
                                d = (
                                    0
                                    if y // 2 >= finish or b // 2 >= finish
                                    else distance[physical[y // 2], physical[b // 2]]
                                )
                                if d > 2 * (height - depth) + 1:
                                    continue
                                option[depth, cnt] = p
                                order[depth, cnt] = 0.39 * d + np.random.random() * 2.4
                                cnt += 1
                    # A free end may be moved to the open stub. Its former
                    # neighbour is the next stub, so duties can switch sides.
                    if b // 2 < finish:
                        for v in range(finish, finish + teams):
                            y = mate[2 * v]
                            if (
                                y < 0
                                or lock[v]
                                or taboo[v] == trial
                                or taboo[y // 2] == trial
                                or lock[y // 2]
                            ):
                                continue
                            option[depth, cnt] = 2 * v
                            order[depth, cnt] = 2.4 + np.random.random() * 2.0
                            cnt += 1
                    count[depth] = cnt
            cnt = count[depth]
            if cnt == 0:
                depth -= 1
                if depth >= 0:
                    taboo[right[depth] // 2] = 0
                    taboo[left[depth + 1] // 2] = 0
                continue
            bestopt = 0
            for k in range(1, cnt):
                if order[depth, k] < order[depth, bestopt]:
                    bestopt = k
            p = option[depth, bestopt]
            count[depth] = cnt - 1
            option[depth, bestopt] = option[depth, cnt - 1]
            order[depth, bestopt] = order[depth, cnt - 1]
            y = mate[p]
            insert = y < 0
            if insert:
                y = p ^ 1
            right[depth] = p
            fresh[depth] = int(insert)
            taboo[p // 2] = trial
            taboo[y // 2] = trial
            left[depth + 1] = y
            cum[depth + 1] = cum[depth] + (benefit[p // 2] if insert else 0.0)
            cashflow[depth + 1] = cashflow[depth] - (price[p // 2] if insert else 0)
            amount[depth + 1] = amount[depth] + int(insert)
            depth += 1
            descend = True
        samples[0] += trials
    return best, samples


class Grid:
    def __init__(self, base):
        self.base = base
        m = base.mm
        self.nodes = ids = sorted(m.G)
        self.ix = ix = {v: k for k, v in enumerate(ids)}
        n = len(ids)
        self.nb = np.full((n, max(map(len, m.G.adj.values()))), -1, np.int32)
        edges = []
        for j, u in enumerate(ids):
            for i, v in enumerate(sorted(m.G[u])):
                self.nb[j, i] = ix[v]
                edges.append((j, ix[v]))
        a, b = zip(*edges)
        matrix = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
        self.dist = dijkstra(matrix, unweighted=True).clip(0, 10000).astype(np.int16)
        self.walk = base.eng._bagua_move_occ
        self.total = remaining_food(base)

    def optimize(
        self,
        paths,
        seed,
        *,
        iterations,
        heat,
        policy=None,
        reuse=0.0,
        reserve=0,
        adjust=None,
        vouchers=False,
        access=None,
    ):
        base = self.base
        m = base.mm
        old = base.s.occupied_tiles
        rho = m.marginal_ev_cutoff
        ids = self.nodes
        n = len(ids)
        # The first layer contains all possible first visits. Further
        # visits are distinct and can be deleted independently.
        phys = list(range(n))
        primary = [True] * n
        visits = defaultdict(list)
        times = Counter()
        for j in range(n):
            visits[j] = [j]
        tour = {}
        for t, seq in paths.items():
            nodes = tour[t] = []
            for v in seq[1:]:
                j = self.ix[v]
                if times[j]:
                    visits[j].append(len(phys))
                    phys.append(j)
                    primary.append(False)
                nodes.append(visits[j][-1])
                times[j] += 1
        if reuse > 0.0:
            for j in sorted(times):
                if ids[j] not in m.portals:
                    visits[j].append(len(phys))
                    phys.append(j)
                    primary.append(False)
        crews = sorted(paths)
        starts = np.arange(len(phys), len(phys) + len(crews), dtype=np.int32)
        for t, k in zip(crews, starts):
            j = self.ix[paths[t][0]]
            phys.append(j)
            visits[j].append(k)
        finish = len(phys)
        phys.extend([0] * len(crews))
        primary.extend([False] * len(crews) * 2)
        mate = np.full(len(phys) * 2, -1, np.int32)
        for j, t in enumerate(crews):
            end = starts[j] * 2
            for i in tour[t]:
                mate[2 * i] = end
                mate[end] = 2 * i
                end = 2 * i + 1
            v = 2 * (finish + j)
            mate[end] = v
            mate[v] = end
        neighbors = [[i for j in row if j >= 0 for i in visits[j]] for row in self.nb]
        width = max(map(len, neighbors))
        if 2 * width + len(crews) > 94:
            raise ValueError("Too many visits to adjacent cells")
        links = np.full((n, width), -1, np.int32)
        for j, row in enumerate(neighbors):
            links[j, : len(row)] = row
        lock = np.zeros(len(phys), np.uint8)
        price = np.zeros(len(phys), np.int64)
        benefit = np.zeros(len(phys))
        ap = np.zeros(len(phys), np.int32)
        for i, j in enumerate(phys[: starts[0]]):
            u = ids[j]
            if u in m.portals:
                lock[i] = 1
            if i < n and u not in old:
                ap[i] = int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
                price[i] = m.post_cost[u]
                benefit[i] = m.base_exp[u] / rho - price[i]
            else:
                price[i] = self.walk
                benefit[i] = -self.walk
        future = (base.eng.season_days - base.s.day) * m.d.season[
            "daily_action_recovery"
        ]
        rules = np.zeros((len(phys), 13 if vouchers else 10), np.int32)
        if vouchers:
            towers = dict(m.supply_towers)
            for i, u in enumerate(ids):
                if u not in old:
                    rules[i, 10:13] = 1, m.supply_save[u], towers.get(u, 0)
        if policy is None:
            limit = np.array(
                [
                    max(base.team_ap_avail(t) + future, sum(ap[i] for i in tour[t]))
                    for t in crews
                ],
                np.int32,
            )
        else:
            rules[:, 3] = price
            limit = policy(paths, crews, tour, finish, rules, lock, ap)
            restrict_revisits(rules, phys, n, starts[0])
        if access is not None:
            rules = access.install(rules, phys, ids, finish)
        offset = np.zeros(len(phys))
        if adjust is not None:
            for i, j in enumerate(phys[: starts[0]]):
                if not lock[i] and not rules[i, 0]:
                    key = ids[j], i >= n or ids[j] in old
                    offset[i] = adjust.get(key, 0.0)
            benefit += offset
        initial_bias = sum(offset[i] for row in tour.values() for i in row)
        cost = projected_cost(base, paths)
        initial_credit = _ration(mate, finish, starts, rules) if vouchers else 0
        solved, counts = improve(
            mate,
            np.array(phys, np.int32),
            self.nb,
            links,
            self.dist,
            price,
            benefit,
            ap,
            starts,
            finish,
            limit,
            lock,
            rules,
            np.array(primary, np.uint8),
            iterations,
            seed,
            self.total - cost - reserve,
            heat,
            reuse,
        )
        if counts[0] < 0:
            raise ValueError("Initial paths violate crew assignments or checkpoints")
        out = {}
        bias = -initial_bias
        for t, k in zip(crews, starts):
            port = 2 * k
            p = out[t] = [paths[t][0]]
            while True:
                y = int(solved[port])
                if y < 0 or len(p) > len(phys):
                    raise RuntimeError("Broken half edge")
                if y // 2 >= finish:
                    break
                bias += offset[y // 2]
                p.append(ids[phys[y // 2]])
                port = y ^ 1
            if any(u not in m.G[v] and m.portals.get(v) != u for v, u in pairwise(p)):
                raise RuntimeError("Broken grid edge")
        new_cost = projected_cost(base, out)
        final_credit = _ration(solved, finish, starts, rules) if vouchers else 0
        fresh = set().union(*out.values()) - old
        prior = set().union(*paths.values()) - old
        delta = sum(m.base_exp[u] for u in fresh - prior) - sum(
            m.base_exp[u] for u in prior - fresh
        )
        true = delta / rho + cost - new_cost + final_credit - initial_credit
        if counts[6] and (
            abs(true + bias - counts[7] / 100) > 0.011
            or self.total - new_cost - reserve + final_credit != counts[8]
        ):
            raise ValueError(
                f"Unexpected change in travel cost: {counts}, {true:.3f}, {self.total - new_cost}"
            )
        return out, {
            "attempts": iterations,
            "states": int(counts[0]),
            "checks": int(counts[1]),
            "legal": int(counts[2]),
            "dropped": int(counts[3]),
            "added": int(counts[4]),
            "depth": round(float(counts[5]) / max(1, int(counts[2])), 2),
            "improvements": int(counts[6]),
            "gain": round(true, 3),
            "slack": self.total - new_cost + final_credit,
            **({"saved": final_credit, "before": initial_credit} if vouchers else {}),
            "last": int(counts[9]),
        }


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.fourth import sweep as route
    from solver.alternative.fourth_circuit import dispatch, report
    from solver.alternative.recombine import value

    start = perf_counter()
    deadline = start + seconds
    r, info = route(
        base, seed=seed, toll=toll, seconds=max(75, min(156, seconds * 0.46)), log=log
    )
    paths = realized_trails(base, r)
    if not paths:
        return r, info
    rng = Random(seed + 234)
    grid = Grid(base)
    active = paths
    records = []
    log("physical start", report(base, active))
    for j in range(52):
        if j and perf_counter() > deadline - 7:
            break
        t = perf_counter()
        temp = (0.05, 2.3, 3.8, 0.41, 1.3, 5.1, 2.6)[j % 7]
        updated, meta = grid.optimize(
            active,
            rng.randrange(1000000000),
            iterations=18000 if not j else 78000,
            heat=temp,
        )
        meta.update(pass_no=j, heat=temp, seconds=round(perf_counter() - t, 3))
        records.append(meta)
        if (meta["gain"] > 0 or (j % 7 == 5 and active != paths)) and value(
            base, updated
        ) > value(base, paths) - 8:
            r, trial = dispatch(base, r, updated, seed + 31 * j, log, hard=True)
            meta["live"] = trial
            if trial.get("promoted"):
                paths = realized_trails(base, r) or updated
        if j % 4 == 3 or value(base, updated) < value(base, paths) - 25:
            active = paths
        else:
            active = updated
        log("alternating", meta)
    info.update(
        trails=records, seconds=round(perf_counter() - start, 3), score=r.pure_exp()
    )
    return r, info
