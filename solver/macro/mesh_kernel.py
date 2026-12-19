"""Dense map arrays for large batches of two-crew logistics proposals.

This planner only proposes walks. It cannot issue commands or score a route.
Run the shortlisted walks in the season engine before assigning any merit.
"""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np

from solver.macro.spatial_plan import njit


@njit
def _road(nb, port, land, old, start, goal, active, prices, noise, rates, offset):
    n = len(old)
    terminal = land[goal, 0] == 4 or land[goal, 0] == 5
    target = np.zeros(n, np.uint8)
    if terminal:
        for v in nb[goal]:
            if v < 0:
                break
            target[v] = 1
    else:
        target[goal] = 1
    if target[start]:
        return np.empty(0, np.int32)
    length = np.full(n, 1e9)
    parent = np.full(n, -1, np.int32)
    length[start] = 0.0
    heap = [(0.0, int(start))]
    walk = rates[1] if active else rates[3]
    pace = rates[0] if active else rates[2]
    while heap:
        d, u = heappop(heap)
        if length[u] < d:
            continue
        if target[u]:
            count = 0
            v = u
            while v != start:
                v = parent[v]
                count += 1
            path = np.empty(count, np.int32)
            v = u
            for j in range(count - 1, -1, -1):
                path[j] = v
                v = parent[v]
            return path
        if port[u] >= 0:
            v = port[u]
            cand = d + 0.01
            if cand < length[v]:
                parent[v] = u
                length[v] = cand
                heappush(heap, (cand, int(v)))
        for v in nb[u]:
            if v < 0:
                break
            if old[v]:
                step = walk
            else:
                kind = land[v, 0]
                if kind == 4 or kind == 5:
                    continue
                if kind == 3 and v != goal:
                    continue
                if kind == 1 or kind == 2:
                    step = 0.08
                elif kind == 6:
                    step = land[v, 1] * rates[4] if v != goal else 0.15
                else:
                    step = max(
                        0.1,
                        pace
                        + prices[v, 0]
                        + rates[5] * prices[v, 1]
                        - rates[6] * prices[v, 2]
                        + prices[v, 3]
                        + rates[7] * noise[(v + offset) % n],
                    )
            other = d + step
            if other < length[v] - 1.0e-7:
                length[v] = other
                parent[v] = u
                heappush(heap, (other, int(v)))
    return np.full(1, -1, np.int32)


@njit
def _choose_charge(nb, land, old, start, goal, dist, prices, heading, depth):
    """Look ahead over fresh challenge chains, trading discount for exit cost."""
    best = -1e9
    action = -1
    seq = np.empty(depth + 1, np.int32)
    ptr = np.zeros(depth + 1, np.int32)
    total = np.zeros(depth + 1)
    seq[0] = start
    i = 0
    while i >= 0:
        u = seq[i]
        if ptr[i] >= nb.shape[1] or nb[u, ptr[i]] < 0:
            ptr[i] = 0
            i -= 1
            continue
        v = nb[u, ptr[i]]
        ptr[i] += 1
        if old[v] or land[v, 0] != 0:
            continue
        repeated = False
        for j in range(i + 1):
            if seq[j] == v:
                repeated = True
                break
        if repeated:
            continue
        seq[i + 1] = v
        total[i + 1] = total[i] + land[v, 3] - prices[v, 0] - 0.75 * prices[v, 3]
        if i + 1 == depth:
            value = total[i + 1] - heading * dist[v, goal]
            if value > best:
                best = value
                action = seq[1]
        else:
            i += 1
    return action


@njit
def build(
    nb,
    port,
    land,
    initial,
    origin,
    jobs,
    prices,
    noise,
    rates,
    dist,
    deadline,
    offset,
    preferred=None,
):
    """Construct both walks, repricing every future leg on the growing network."""
    n = len(initial)
    paid = initial.copy()
    pos = origin.copy()
    ptr = np.zeros(2, np.int32)
    steps = np.zeros(2, np.int32)
    routes = np.full((2, 2 * n), -1, np.int32)
    loads = np.zeros(2, np.int32)
    spent = np.zeros(2, np.int64)
    active = np.zeros(2, np.uint8)
    counts = np.zeros(2, np.int32)
    for t in range(2):
        for k in range(jobs.shape[1]):
            u = jobs[t, k]
            if u >= 0 and land[u, 0] == 1:
                counts[t] += 1
    for iteration in range(2 * n):
        who = -1
        cost = 1e12
        for t in range(2):
            while ptr[t] < jobs.shape[1] and jobs[t, ptr[t]] >= 0:
                target = jobs[t, ptr[t]]
                kind = land[target, 0]
                done = paid[target] != 0
                if kind == 4 or kind == 5:
                    for v in nb[target]:
                        if v < 0:
                            break
                        if (kind == 4 and paid[v]) or (kind == 5 and pos[t] == v):
                            done = True
                            break
                if not done:
                    break
                if kind == 1:
                    counts[t] -= 1
                ptr[t] += 1
            if (ptr[t] >= jobs.shape[1] or jobs[t, ptr[t]] < 0) and active[t] == 0:
                continue
            weight = (loads[t] - deadline[t]) * 0.85 + spent[t] * 0.001
            if counts[t] == 0:
                weight += 200
            if weight < cost:
                cost, who = weight, t
        if who < 0:
            break
        t = who
        v = pos[t]
        goal = jobs[t, ptr[t]] if ptr[t] < jobs.shape[1] else -1
        if active[t]:
            if goal < 0:
                goal = v
            w = -1
            if preferred is not None and preferred[v] >= 0 and not paid[preferred[v]]:
                w = preferred[v]
            if w < 0:
                w = _choose_charge(
                    nb, land, paid, v, goal, dist, prices, rates[8], min(4, active[t])
                )
            if w < 0:
                return False, routes, steps, paid
            path = np.empty(1, np.int32)
            path[0] = w
        else:
            if goal < 0:
                return False, routes, steps, paid
            path = _road(
                nb,
                port,
                land,
                paid,
                v,
                goal,
                counts[t] > 0,
                prices,
                noise,
                rates,
                offset,
            )
            if len(path) == 0 or path[0] < 0:
                return False, routes, steps, paid
        for w in path:
            if steps[t] >= 2 * n:
                return False, routes, steps, paid
            routes[t, steps[t]] = w
            steps[t] += 1
            if port[v] == w:
                paid[w] = 1
            elif paid[w]:
                spent[t] += 8
            else:
                paid[w] = 1
                loads[t] += land[w, 2]
                spent[t] += land[w, 1]
                if active[t]:
                    spent[t] -= land[w, 3]
                    active[t] -= 1
                if land[w, 0] == 3:
                    active[t] = land[w, 4]
                if land[w, 0] == 1:
                    loads[t] -= 1
                    spent[t] -= land[w, 5]
            v = w
            pos[t] = w
    else:
        return False, routes, steps, paid
    return True, routes, steps, paid


@njit
def calendar(
    nb,
    port,
    land,
    initial,
    origin,
    routes,
    steps,
    world,
    food_by_day,
    prices,
    first,
    threshold,
    reserve_camps=False,
):
    """Estimate dates by scheduling contiguous chunks up to each new cell."""
    old = initial.copy()
    pos = origin.copy()
    ptr = np.zeros(2, np.int32)
    day, food, recover, maximum, walk, cut = world[:6]
    ap = world[6:8].copy()
    supply = np.zeros(2, np.int32)
    cost = 0.0
    extra = 0
    camps = 0
    saved = 0
    late = 0
    who = first
    stops = np.zeros(2, np.int32)
    if reserve_camps:
        for t in range(2):
            for i in range(steps[t]):
                u = routes[t, i]
                if land[u, 0] == 1 and not initial[u]:
                    stops[t] = i + 1
    while ptr[0] < steps[0] or ptr[1] < steps[1]:
        if day > cut:
            return False, 1.0e9, 0, 0, 0, day
        go = False
        for j in range(2):
            t = (who + j) % 2
            ix = ptr[t]
            if ix >= steps[t]:
                continue
            if (
                reserve_camps
                and day <= threshold
                and ix >= stops[t]
                and ptr[1 - t] < stops[1 - t]
            ):
                continue
            transit = 0
            u = pos[t]
            v = u
            arrival = False
            while ix < steps[t]:
                v = routes[t, ix]
                ix += 1
                if port[u] == v:
                    arrival = True
                    break
                if old[v] == 0:
                    break
                transit += walk
                u = v
            fresh = not arrival and old[v] == 0
            pay = transit
            if fresh:
                pay += land[v, 1]
                if supply[t] > 0:
                    pay -= land[v, 3]
                if ap[t] < land[v, 2]:
                    continue
            if food < pay:
                continue
            go = True
            ptr[t] = ix
            pos[t] = v
            food -= pay
            extra += transit
            cost += transit
            if arrival:
                old[v] = 1
                if supply[t] > 0:
                    supply[t] -= 1
            if fresh:
                old[v] = 1
                ap[t] -= land[v, 2]
                cost += prices[v, 0]
                if supply[t] > 0:
                    cost -= land[v, 3]
                    saved += land[v, 3]
                    supply[t] -= 1
                if land[v, 0] == 3:
                    supply[t] = land[v, 4]
                elif land[v, 0] == 1:
                    camps += food_by_day[day]
                    cost -= food_by_day[day]
                    food += food_by_day[day]
                    ap[t] = min(maximum, ap[t] + 1)
                    late += max(0, day - threshold)
            who = 1 - t
            break
        if not go:
            day += 1
            food += world[8]
            for t in range(2):
                ap[t] = min(maximum, ap[t] + recover)
    return True, cost + late * 0.15, extra, camps, saved, day


@njit
def bridge_cost(nb, land, old, chain, capacity, walk, fee):
    """Shortest path across ordered rewards with a shared challenge allowance."""
    n = len(old)
    init = np.full(capacity + 1, 1.0e8)
    init[0] = 0.0
    for j in range(1, len(chain)):
        src = chain[j - 1]
        dest = chain[j]
        costs = np.full((capacity + 1, n), 1.0e8)
        remain = np.full(capacity + 1, 1.0e8)
        heap = [(1.0e9, 0, 0)]
        for k in range(capacity + 1):
            if init[k] < 1.0e8:
                costs[k, src] = init[k]
                heappush(heap, (init[k], src, k))
        base = init.min()
        while heap:
            d, u, k = heappop(heap)
            if d > base + 260:
                break
            if d > costs[k, u]:
                continue
            for v in nb[u]:
                if v < 0:
                    break
                if v == dest:
                    remain[k] = min(remain[k], d)
                    continue
                if old[v]:
                    cand = d + walk
                    if cand < costs[k, v]:
                        costs[k, v] = cand
                        heappush(heap, (cand, v, k))
                elif land[v, 0] == 0:
                    if k < capacity and fee[v] < 200.0:
                        cand = d + fee[v]
                        if cand < costs[k + 1, v]:
                            costs[k + 1, v] = cand
                            heappush(heap, (cand, v, k + 1))
                    cand = d + walk + 26.0
                    if cand < costs[k, v]:
                        costs[k, v] = cand
                        heappush(heap, (cand, v, k))
        init = remain
    return init[-1]


@njit
def edge_debt(nb, land, old, prices, fee):
    """Charge pavement that leaves high-value neighbours with one or no exits."""
    debt = 0.0
    for i in range(len(old)):
        if old[i] or fee[i] > 14:
            continue
        ways = 0
        for u in nb[i]:
            if u < 0:
                break
            if old[u] == 0 and prices[u, 0] < 0.01:
                ways += 1
        if ways < 2:
            debt += 8 * (2 - ways)
        elif ways == 2:
            debt += 0.8
    return debt


@njit
def sections(nb, old, gain, launches, walk):
    """Count the cost of entering and leaving separated profitable regions.

    The three sweep starts can enter a neighbouring region without crossing
    paid ground. Distinguish a small pocket from a region that has enough
    value to justify its own crossing. An open route can absorb one pocket
    without paying for the return. All prices here rank candidates only.
    """
    n = len(old)
    labels = np.full(n, -1, np.int32)
    stack = np.empty(n, np.int32)
    touches = np.zeros(n, np.int32)
    teams = len(launches)
    for j, u in enumerate(launches):
        for v in nb[u]:
            if v < 0:
                break
            touches[v] |= 1 << j
    dp = np.full((1 << teams, teams + 1), 1e20)
    dp[0, 0] = 0.0
    count = 0
    for root in range(n):
        if old[root] or labels[root] >= 0 or gain[root] < -1e-7:
            continue
        labels[root] = root
        stack[0] = root
        active = 1
        value = 0.0
        rich = 0
        leaves = 0
        attached = 0
        leaf_starts = 0
        while active > 0:
            active -= 1
            u = stack[active]
            attached |= touches[u]
            value += gain[u]
            if gain[u] > 5:
                rich += 1
            degree = 0
            for v in nb[u]:
                if v < 0:
                    break
                if old[v] or gain[v] < -1e-7:
                    continue
                degree += 1
                if labels[v] < 0:
                    labels[v] = root
                    stack[active] = v
                    active += 1
            if gain[u] > 5:
                leaves += max(0, 2 - degree)
                if degree < 2:
                    leaf_starts |= touches[u]
        if not rich:
            continue
        count += 1
        # A crew can start only once. Reserve a different terminal credit for
        # each open end. A start on a leaf supplies its missing incident edge.
        nxt = dp + min(value, walk * max(2, leaves))
        for mask in range(1 << teams):
            for ends in range(teams + 1):
                before = dp[mask, ends]
                if before >= 1e19:
                    continue
                if ends < teams:
                    nxt[mask, ends + 1] = min(
                        nxt[mask, ends + 1], before + walk * max(1, leaves - 1)
                    )
                available = attached & ~mask
                while available:
                    bit = available & -available
                    available ^= bit
                    pending = leaves - int((bit & leaf_starts) != 0)
                    nxt[mask | bit, ends] = min(
                        nxt[mask | bit, ends], before + walk * max(1, pending)
                    )
                    if ends < teams:
                        nxt[mask | bit, ends + 1] = min(
                            nxt[mask | bit, ends + 1],
                            before + walk * max(0, pending - 1),
                        )
        dp = nxt
    return dp.min(), count
