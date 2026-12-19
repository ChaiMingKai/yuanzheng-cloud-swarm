"""Food-price upper bounds for continuations of a settled Bagua opening.

All relaxations are optimistic. Relax the remaining map to fractional
knapsack, then charge unavoidable access costs via weighted separating
sets. A second use of the same argument limits camp income by deadline.
"""
from fractions import Fraction
from functools import lru_cache
from heapq import heapify, heappop, heappush


def _camp_trees(adj, owned, landing, camps):
    """Minimum landing food connecting k camps to an occupied region.

    For small remaining sets use exact subset DP on the relaxed graph.
    Owned cells are all free and can serve as one common root. Camp
    landings have zero weight here and are charged against refunds later.
    """
    if not camps:
        return [0]
    inf = 10**18
    root = object()
    graph = {v: {root if u in owned else u for u in adj[v]}
             for v in adj if v not in owned}
    graph[root] = {v for v in graph if root in graph[v]}
    costs = dict(landing)
    costs[root] = 0
    best = [0] + [inf]*len(camps)
    dp = [None]
    for mask in range(1, 1 << len(camps)):
        bit = mask & -mask
        dist = dict.fromkeys(graph, inf)
        if mask == bit:
            dist[camps[mask.bit_length()-1]] = 0
        else:
            sub = mask ^ bit
            while sub:
                a, b = dp[sub], dp[mask ^ sub]
                for u in graph:
                    val = a[u]+b[u]-costs[u]
                    if val < dist[u]:
                        dist[u] = val
                sub = (sub-1) & (mask ^ bit)
        # The root is an object, so break equal heap distances by sequence.
        q = [(d,i,u) for i,(u,d) in enumerate(dist.items()) if d < inf]
        heapify(q)
        tick = len(graph)
        while q:
            d, _, u = heappop(q)
            if d != dist[u]:
                continue
            for v in graph[u]:
                alt = d+costs[v]
                if alt < dist[v]:
                    dist[v] = alt
                    tick += 1
                    heappush(q, (alt, tick, v))
        dp.append(dist)
        count = mask.bit_count()
        best[count] = min(best[count], dist[root])
    return best


def _merit_debt(sim, unseen, num, den, charges, merit, scrolls, *,
                waypoints=(), separate=False, price=None, merged=False, reserved=None):
    """Minimum combined merit shortfall and paid steps under that buff.

    A charged walk starts at a tower or a currently buffed team. It can
    reach each high reward by walking or by spending one of the remaining
    scrolls. Let each normal charge absorb one step for free, even when
    spent elsewhere. The final step onto a prize is already in its food
    budget. If all scroll drops are claimed under merit, at least one
    carrier must reach the first drop without flying from an empty stock.
    Waypoints are additional captures known to consume a merit charge.
    Ignore the rest of the ordering and all staging requirements.
    """
    m, s = sim.mm, sim.s
    stacks = [(v, n) for v, n in m.wm_towers if v in unseen]
    stacks += [(t.tile_id, t.buff_remaining("战勋")) for t in s.teams if t.buff_remaining("战勋")]
    if merged:
        # The active team takes the one remaining tower under merit.
        waypoints = (*waypoints, stacks[0][0])
        stacks = [(stacks[1][0], charges)]
    origins = [u for u, _ in stacks]
    normal = m.max_normal_wm
    targets = sorted(u for u in unseen if m.wm_bonus[u] > normal)
    targets.extend(sorted(set(waypoints) - set(targets)))
    size = len(targets)
    if not origins or len(origins) > 2 or not 0 < size <= (10 if merged else 9):
        return 0
    step = num * m.eng._bagua_move_occ
    # Charge a nonnegative shadow price per intermediate occupation.
    # Unused charges may always earn the best ordinary reward instead.
    fee = step if price is None else price
    toll = {v: min(step, fee + (normal-m.wm_bonus[v])*den)
            if v in unseen and m.wm_bonus[v] <= normal else step for v in m.G}
    if reserved:
        for v, amount in reserved.items():
            toll[v] -= amount*num
    # Intermediate flights can replace an entire leg. Fixed hops have
    # zero travel toll but, when enabled, use one unproductive charge.
    # An implicit first activation may already have paid the fresh entry.
    # Leave the fee off the hop so that the spare-charge credit can cover it.
    hop = normal * den if m.eng.policy.fixed_teleport.strategic_buff_counts_consumed else 0
    inf = 10**18
    walk = {}
    for source in origins + targets:
        cost = {source: 0}
        q = [(0, source)]
        while q:
            d, u = heappop(q)
            if d != cost[u]:
                continue
            for v in m.G[u]:
                if d+toll[v] < cost.get(v, inf):
                    cost[v] = d+toll[v]
                    heappush(q, (d+toll[v], v))
            if u in m.portals:
                v = m.portals[u]
                if d+hop < cost.get(v, inf):
                    cost[v] = d+hop
                    heappush(q, (d+hop, v))
        walk[source] = [max(0, cost.get(u, inf)-toll[u]) for u in targets]

    drops = unseen.intersection(m.scroll_bosses)
    drop_mask = sum(1 << i for i, u in enumerate(targets) if u in drops)

    @lru_cache(None)
    def route(source, mask, free, earn=False):
        if not mask:
            return inf if earn else 0
        best = inf
        for i, v in enumerate(targets):
            if mask & (1 << i):
                rest = mask ^ (1 << i)
                best = min(best, walk[source][i] + route(v, rest, free, earn and v not in drops))
                if free and not earn:
                    best = min(best, route(v, rest, free-1))
        return best

    required = sum(1 << i for i, v in enumerate(targets) if v in waypoints)
    best = merit * den
    for mask in range(1 << size):
        if mask & required != required:
            continue
        spare = charges-mask.bit_count()
        if spare < 0:
            continue
        captured = sum(m.wm_bonus[v] for i,v in enumerate(targets) if mask & (1 << i))
        debt = (merit-captured-normal*spare)*den
        if debt >= best:
            continue
        need = (not s.teleport_scrolls and bool(drops) and
                drop_mask.bit_count() == len(drops) and mask & drop_mask == drop_mask)
        def part(i, subset, k, earn):
            left = stacks[i][1] - subset.bit_count()
            if separate and left < 0:
                return inf
            cost = route(origins[i], subset, k, earn)
            return max(0, cost - fee*left) if separate else cost

        travel = part(0, mask, scrolls, need)
        if len(origins) == 2:
            b = mask
            while b:
                for k in range(scrolls+1):
                    for first in ((0, 1) if need else (None,)):
                        travel = min(travel, part(0, mask ^ b, k, first == 0)
                                     + part(1, b, scrolls-k, first == 1))
                b = (b-1) & mask
        best = min(best, debt + (travel if separate else max(0, travel-fee*spare)))
    return max(0, best)


def _priced_merit(sim, unseen, num, den, charges, merit, scrolls, forced=(), *, reserved=None):
    """Keep each team's remaining charges separate unless towers overlap."""
    m = sim.mm
    live = sum(bool(t.buff_remaining("战勋")) for t in sim.s.teams)
    new = sum(v in unseen for v, _ in m.wm_towers)
    # Two future towers may be stacked in either order. Keep the original
    # pooled relaxation there. With one live and one fresh stack, enumerate
    # both cases and keep the cheaper of their individual lower bounds.
    values = []
    step = num*m.eng._bagua_move_occ
    for merged in ([False, True] if new == live == 1 else [False]):
        values.append(max(_merit_debt(sim, unseen, num, den, charges, merit, scrolls,
                                      waypoints=forced, separate=new < 2, price=p,
                                        merged=merged, reserved=reserved)
                          for p in (0, step//4, step//2, step)))
    pooled = _merit_debt(sim, unseen, num, den, charges, merit, scrolls,
                         waypoints=forced, reserved=reserved)
    return max(pooled, min(values))


def _supply_walk(m, unseen, origin, charges, exits, top, *, reserved=None):
    """Upper bound on savings minus travel before the next strategic grant.

    Every normal step can either be paid or consume a charge on a fresh
    cell. Allow repeat rewards and free fixed hops. At a new supply or
    merit tower, release the remaining charges at their global best value.
    Thus no paid movement after the grant is counted against this walk.
    """
    step = m.eng._bagua_move_occ
    reserved = reserved or {}
    frontier = {origin: 0}
    best = 0
    for left in range(charges, 0, -1):
        # Dijkstra on negated rewards, with an optimistic stopping value.
        q = [(-value, u) for u, value in frontier.items()]
        heapify(q)
        nxt = {}
        while q:
            neg, u = heappop(q)
            if -neg != frontier[u] or top[left] - neg <= best:
                continue
            if u in m.portals:
                v = m.portals[u]
                if -neg > frontier.get(v, -10**18):
                    frontier[v] = -neg
                    heappush(q, (neg, v))
            for v in m.G[u]:
                walk = step-reserved.get(v, 0)
                if -neg-walk > frontier.get(v, -10**18):
                    frontier[v] = -neg-walk
                    heappush(q, (neg+walk, v))
                if v in unseen:
                    gain = m.supply_save[v] - neg
                    best = max(best, gain)
                    if v in exits:
                        best = max(best, gain + top[left-1])
                    elif left > 1 and gain > nxt.get(v, -10**18):
                        nxt[v] = gain
        frontier = nxt
    return min(best, top[charges])


def _joint_debt(sim, unseen, num, den, charges, merit, scrolls, supply, base, *, reserved=None):
    """Split flights and movement between merit and supply without overlap.

    A supply stack already under merit gets a free global allowance. For
    future stacks, branch on whether the grant itself consumes merit.
    Each other stack uses a separate supply-only walk up to the first new
    grant. If it flies in this interval, release its entire allowance but
    take that scroll out of the merit budget. Unused stacks cost nothing.
    """
    from itertools import accumulate, product

    m, s = sim.mm, sim.s
    towers = {u for u, _ in m.supply_towers + m.wm_towers if u in unseen}
    stacks = [(u, n, True) for u, n in m.supply_towers if u in unseen]
    stacks += [(t.tile_id, t.buff_remaining("兵粮"), False)
               for t in s.teams if t.buff_remaining("兵粮") and not t.buff_remaining("战勋")]
    if not stacks or len(stacks) > 3:
        return base
    top = list(accumulate(sorted((m.supply_save[v] for v in unseen), reverse=True), initial=0))
    initial = sum(t.buff_remaining("兵粮") for t in s.teams if t.buff_remaining("战勋"))
    top += [top[-1]] * (initial + sum(n for _, n, _ in stacks))
    allowance = [_supply_walk(m, unseen, u, n, towers - {u}, top, reserved=reserved)
                 for u, n, _ in stacks]
    best = 10**18
    # 0 = local walk, 1 = spends a separate flight, 2 = grant under merit.
    memo = {(scrolls, ()): base}
    for modes in product(*(range(3 if new else 2) for _, _, new in stacks)):
        free = scrolls - modes.count(1)
        if free < 0:
            continue
        forced = tuple(u for (u, _, _), k in zip(stacks, modes) if k == 2)
        if len(forced) > charges:
            continue
        released = initial + sum(n for (_, n, _), k in zip(stacks, modes) if k)
        bound = top[released] + sum(v for k, v in zip(modes, allowance) if not k)
        loss = max(0, supply-bound)*num
        if loss + base >= best:
            continue
        if (free, forced) not in memo:
            memo[free, forced] = _priced_merit(sim, unseen, num, den, charges, merit,
                                              free, forced, reserved=reserved)
        best = min(best, loss + max(base, memo[free, forced]))
    return best


def _cuts(adj, owned, prices, prizes, order):
    """Distribute each prize's missed value over vertex separators.

    Every reached target pays for a member of every separator around it.
    An unreached target forfeits at least the sum of its separator weights.
    Decrementing all boundary capacities prevents double-counting.
    """
    left = prices.copy()
    total = 0
    for t in order:
        credit = prizes[t]
        visited = {t}
        front = {t}
        while credit:
            stack = [u for u in front if not left[u]]
            front.difference_update(stack)
            while stack:
                u = stack.pop()
                if u in owned:
                    return_to_root = True
                    break
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        if left[v]:
                            front.add(v)
                        else:
                            stack.append(v)
            else:
                return_to_root = False
            if return_to_root:
                break
            price = min(credit, min((left[u] for u in front), default=credit))
            for u in front:
                left[u] -= price
            total += price
            credit -= price
    return total


def _travel_access(sim, adj, permanent, prizes, rep, num, rounds, scrolls):
    """Account for crossings of old territory without charging a step twice.

    Start connectivity at actual team positions. Every previously owned
    non-portal vertex used by a walk must be entered at least once. Pay
    that step in the access LP, and remove it from *every* potential buff
    walk that enters that vertex. Give each remaining flight an additional
    free component. Portal endpoints and all original team positions are
    exempt, including any newly unlocked teams at their parent's position.
    """
    from solver.core.access_bound import access_lower_bound

    m = sim.mm
    roots = {rep[t.tile_id] for t in sim.s.teams if t.unlocked}
    toll = permanent.copy()
    saved = {}
    for v in sim.s.occupied_tiles:
        if v not in m.portals and rep[v] not in roots:
            saved[v] = m.eng._bagua_move_occ
            toll[rep[v]] = num*saved[v]
    bound = access_lower_bound(adj, roots, toll, prizes, rounds=rounds, jumps=scrolls)
    return bound, saved


def continuation_bound(sim, *, access_rounds=0, joint_buffs=False, travel_rounds=0):
    """Upper-bound pure EXP from a post-Bagua state, including accrued EXP.

    Requires all teams on occupied tiles and no more purchases. Uses the
    model's confirmed additive discounts and one-use first-clear rewards.
    Fixed-portal pairs are contracted, even for an unactivated gate. This
    grants both ends for the price of one entry and unlimited free hops.
    A positive access_rounds limit adds a connectivity LP with a checked
    dual bound. Set joint_buffs to share scrolls between supply discounts
    and merit travel, accounting for overlapping grants. Positive
    travel_rounds also accounts for the locations of the active teams.
    """
    m, s = sim.mm, sim.s
    if not sim.eng.has_bagua(s) or sim.purchased != m.purchase_exp:
        raise ValueError("Requires Bagua and completed purchases")
    if any(t.tile_id not in s.occupied_tiles for t in s.teams):
        raise ValueError("An unsettled move may already have paid its landing cost")
    if sim.eng.season_over(s):
        return {"upper": sim.pure_exp()}
    num, den = Fraction(m.marginal_ev_cutoff).limit_denominator().as_integer_ratio()
    if num <= 0:
        raise ValueError("A positive food price is required")
    unseen = set(m.G) - s.occupied_tiles
    remaining = m.playable_days - s.day
    daily = max(row["daily_food"] for row in m.d.levels_by_level.values())
    weekly = len({m.eng.calendar.cycle_of(day) for day in range(1, m.playable_days+1)})
    weekly = weekly * m.eng.weekly_plan.total - s.weekly_claimed_total
    wm = sum(t.buff_remaining("战勋") for t in s.teams)
    wm += sum(n for u, n in m.wm_towers if u in unseen)
    merit = sum(sorted((m.wm_bonus[u] for u in unseen), reverse=True)[:wm])
    sup = sum(t.buff_remaining("兵粮") for t in s.teams)
    sup += sum(n for u, n in m.supply_towers if u in unseen)
    supply = sum(sorted((m.supply_save[u] for u in unseen), reverse=True)[:sup])
    move = m.eng._bagua_move_unocc
    scrolls = s.teleport_scrolls + len(unseen.intersection(m.scroll_bosses))
    free = scrolls * move
    camps = sorted(unseen.intersection(m.camps))
    reward = max(m.eng.camp_food(d) for d in range(s.day, m.playable_days+1))
    base = s.food + free + supply
    food = base + daily * remaining + len(camps) * max(0, reward-move)
    rep = {u: min(u, m.portals.get(u, u)) for u in m.G}
    owned = {rep[u] for u in s.occupied_tiles}
    adj = {i: set() for i in rep.values()}
    for a, b in m.G.edges:
        adj[rep[a]].add(rep[b])
        adj[rep[b]].add(rep[a])
    permanent = {}
    landing = {}
    prizes = {}
    surplus = 0
    stages = [(end, value) for _, _, end, value in m.camp_stages if end >= s.day]
    decreasing = stages and stages[-1][1] >= move and all(
        a >= b for (_, a), (_, b) in zip(stages, stages[1:]))
    if decreasing:
        prizes.update(dict.fromkeys(camps, (stages[-1][1]-move)*num))
    for u in adj:
        if u in owned or u in camps:
            permanent[u] = landing[u] = 0
            continue
        landing[u] = m.post_cost[u]
        net = m.base_exp[u] * den - landing[u] * num
        surplus += max(0, net)
        permanent[u] = max(0, -net)
        if net > 0:
            prizes[u] = net
    gross = (sim.pure_exp() + weekly + merit) * den + food * num + surplus
    # Small prizes first, so a long route to a large prize does not absorb
    # the entire toll capacity near independent merchants.
    order = sorted(prizes, key=lambda u: (prizes[u], u))
    access = max(_cuts(adj, owned, permanent, prizes, p) for p in (order, reversed(order)))
    detail = {}
    if access_rounds:
        from solver.core.access_bound import access_lower_bound
        estimate = access_lower_bound(adj, owned, permanent, prizes, rounds=access_rounds)
        detail = dict(separator_scaled=access, lp_scaled=estimate.lower,
                      lp_rounds=estimate.rounds, lp_cuts=estimate.cuts)
        access = max(access, estimate.lower)
    deadline = 0
    if camps and decreasing:
        # The first k reached camps refund at most k*(reward-move).
        # For penalty P, separating cuts bound ordinary food spent plus
        # P per missed camp. Invert the inequality at each deadline.
        refund = reward-move
        trees = _camp_trees(adj, owned, landing, camps) if len(camps) <= 6 else None
        penalties = [refund + move * steps for steps in (4, 8, 16, 24, 36, 56, 80)]
        cuts = [(p, max(_cuts(adj, owned, landing, dict.fromkeys(camps, p), order)
                        for order in (camps, reversed(camps)))) for p in penalties]
        for (end, now), (_, later) in zip(stages, stages[1:]):
            if end >= m.playable_days:
                continue
            budget = base + daily*(end-s.day) + len(camps)*(reward-move)
            missed = max(-((budget-val)//(p-refund)) for p, val in cuts)
            if trees is not None:
                available = base+daily*(end-s.day)
                reach = max(k for k,cost in enumerate(trees) if cost <= available+k*refund)
                missed = max(missed, len(camps)-reach)
            deadline += max(0, missed)*(now-later)*num
    debt = _merit_debt(sim, unseen, num, den, wm, merit, scrolls)
    joint = debt
    if joint_buffs:
        priced = _priced_merit(sim, unseen, num, den, wm, merit, scrolls)
        joint = _joint_debt(sim, unseen, num, den, wm, merit, scrolls, supply, max(debt, priced))
    charge = access+joint
    if travel_rounds:
        estimate, reserved = _travel_access(sim, adj, permanent, prizes, rep,
                                            num, travel_rounds, scrolls)
        if estimate.lower > access:
            adjusted = _merit_debt(sim, unseen, num, den, wm, merit, scrolls, reserved=reserved)
            if joint_buffs:
                priced = _priced_merit(sim, unseen, num, den, wm, merit, scrolls,
                                       reserved=reserved)
                adjusted = _joint_debt(sim, unseen, num, den, wm, merit, scrolls, supply,
                                        max(adjusted, priced), reserved=reserved)
            charge = max(charge, estimate.lower+adjusted)
            detail["travel_buff_scaled"] = adjusted
        detail.update(travel_scaled=estimate.lower, travel_rounds=estimate.rounds,
                      travel_gain_scaled=charge-access-joint)
    return dict(upper=(gross-charge-deadline)//den, gross=gross//den,
                joint_debt_scaled=joint,
                merit_debt_scaled=debt,
                access_scaled=access, deadline_scaled=deadline, denominator=den,
                supply_food=supply, scroll_food=free, remaining_merit=merit, **detail)
