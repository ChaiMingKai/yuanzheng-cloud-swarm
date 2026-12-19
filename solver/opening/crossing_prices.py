"""Price a departure through several uncollected merchants at both camp deadlines.

The paid roads into the starting district do not earn anything, while an
extra trip on previously unoccupied routes can change the score and how
many camps will still be affordable. Keep labels for different merchant
subsets, food use, action use and repeated steps.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count, product

from solver.opening.junction import _execute
from solver.sweep.global_milp import legalize_opening, portfolio_estimate


@dataclass(slots=True)
class Label:
    loss: float
    food: int
    ap: int
    u: int
    shops: int
    prior: object
    live: bool = True

    def cells(self):
        u = self
        while u is not None:
            yield u.u
            u = u.prior

    def beats(self, item):
        return (
            self.loss <= item.loss + 0.00001
            and self.food <= item.food
            and self.ap <= item.ap
        )


def pricing(s, t, goal, *, stretch=9, width=7, extra=3):
    """Generate simple paths with different affordable access to the next region."""
    m = s.mm
    start = s.s.team(t).tile_id
    left = m.bfs_dist(start)
    if goal not in left:
        return
    right = m.bfs_dist(goal)
    distance = left[goal]
    old = s.s.occupied_tiles
    exclude = (
        (
            set(m.camps)
            | set(m.portals)
            | set(m.wm_super_targets)
            | dict(m.supply_towers + m.wm_towers).keys()
        )
        - old
        - {goal}
    )
    base = {
        u for u in left if u not in exclude and left[u] + right[u] <= distance + stretch
    }
    shops = sorted((set(m.merchants) & base) - old)
    key = {v: 1 << k for k, v in enumerate(shops)}
    loss = {}
    price = {}
    action = {}
    for u in base:
        if u in old:
            price[u] = s.eng._bagua_move_occ
            loss[u] = s.eng._bagua_move_occ
            action[u] = 0
        else:
            price[u] = m.post_cost[u]
            action[u] = int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
            loss[u] = (
                0.0
                if u in m.camps
                else max(0.0, price[u] - m.base_exp[u] / m.marginal_ev_cutoff)
            )
    room = s.team_ap_avail(t) + m.d.season["daily_action_recovery"] * (
        m.s1_end - s.s.day + extra
    )
    todo = []
    ids = count()
    root = Label(0.0, 0, 0, start, 0, None)
    labels = defaultdict(list)
    labels[start, 0].append(root)
    heappush(todo, (0.0, next(ids), root))
    while todo:
        _, _, lbl = heappop(todo)
        if not lbl.live or lbl.u == goal:
            continue
        prior = set(lbl.cells())
        if len(prior) >= distance + stretch:
            continue
        for u in m.G[lbl.u]:
            if (
                u not in base
                or u in prior
                or len(prior) + right[u] > distance + stretch
            ):
                continue
            if lbl.ap + action[u] > room:
                continue
            item = Label(
                lbl.loss + loss[u],
                lbl.food + price[u],
                lbl.ap + action[u],
                u,
                lbl.shops | key.get(u, 0),
                lbl,
            )
            row = labels[u, item.shops]
            if any(z.beats(item) for z in row):
                continue
            for z in row:
                if item.beats(z):
                    z.live = False
            choices = [z for z in row if z.live] + [item]
            if len(choices) > width:
                choices.sort(key=lambda z: z.loss + z.food * 0.015 + z.ap * 2.0)
                choices.pop().live = False
            labels[u, item.shops] = choices
            if item.live:
                heappush(
                    todo,
                    (
                        item.loss + 0.012 * item.food + 1.4 * item.ap + right[u] * 0.2,
                        next(ids),
                        item,
                    ),
                )
    for (u, mask), row in labels.items():
        if u != goal:
            continue
        for item in row:
            if item.live:
                path = tuple(reversed(list(item.cells())))
                yield path, tuple(v for v in shops if mask & key[v]), item


def alternatives(s, *, t=0, stretch=10):
    m = s.mm
    origin = s.s.team(t).tile_id
    dist = m.bfs_dist(origin)
    targets = set(dist) & set(m.camps) - s.s.occupied_tiles
    if not targets:
        return
    goal = min(targets, key=dist.get)
    for path, traders, n in pricing(s, t, goal, stretch=stretch):
        paid = 0
        useful = 0
        for v in path[1:]:
            if v in s.s.occupied_tiles:
                paid += 1
            elif v in m.merchants:
                useful += m.base_exp[v] / m.marginal_ev_cutoff - m.post_cost[v]
        yield (
            path,
            {
                "actions": n.ap,
                "cash": n.food,
                "paid": paid,
                "loss": round(n.loss, 2),
                "traders": traders,
                "price": round(n.loss - useful, 2),
            },
        )


def upper(s, parts, log):
    from solver.macro.camp_windows import _camp_paths

    m = s.mm
    home = set(m.bfs_dist(m.start_tile))
    land = set(m.G) - home
    starts = sorted(
        set(m.camps) & land - s.s.occupied_tiles,
        key=m.bfs_dist(s.s.team(2).tile_id).get,
    )
    if len(starts) != 2:
        return
    hand = 1
    motions = [(tuple(path), ()) for path in _camp_paths(s, 2, starts, island=True)]
    if "carry" in parts:
        motions = []
        # Two separate camp claims on opposite sides of the last island fork.
        for j in range(2):
            first = list(_camp_paths(s, 2, [starts[j]], island=True))
            second = list(_camp_paths(s, hand, [starts[1 - j]], island=True))
            for p, q in product(first[:5], second[:5]):
                burn = set(q) - s.s.occupied_tiles - set(p)
                if len(burn) <= s.team_wm_remaining(hand) - 2:
                    motions.append((tuple(p), tuple(q)))
    if not motions:
        return
    choices = list(alternatives(s, stretch=16))
    if not choices:
        return
    least = min(desc["paid"] for _, desc in choices)
    if "inland" in parts:
        choices = [(p, d) for p, d in choices if d["paid"] <= least + 4]
    if "shops" in parts:
        far = sorted(
            (set(m.merchants) - s.s.occupied_tiles) & home,
            key=m.bfs_dist(s.s.team(0).tile_id).get,
        )[:2]
        choices = [(p, d) for p, d in choices if set(d["traders"]) & set(far)]
    grouped = defaultdict(list)
    for p, d in choices:
        by = d["traders"]
        grouped[by].append((p, d))
    options = []
    for group in grouped.values():
        low = min(group, key=lambda p: p[1]["loss"])
        cheap = min(group, key=lambda p: p[1]["cash"])
        options.append(low)
        if low != cheap:
            options.append(cheap)
    log("departure targets", len(choices), len(options), len(motions), least)
    if not options:
        return
    motions = sorted(motions, key=lambda x: len(x[0]) + len(x[1]))
    best = {}
    for p, q in motions:
        fresh = set(p + q) - s.s.occupied_tiles
        cost = (
            sum(m.post_cost[v] for v in fresh)
            + (len(p + q) - len(fresh)) * s.eng._bagua_move_occ
        )
        row = (round(cost / 128), len(set(q) - s.s.occupied_tiles))
        best.setdefault(row, (p, q))
    for (local, d), (p, q) in product(options, list(best.values())[:6]):
        for lead in (0, 2) if not q else (0, 1, 2):
            z = s.clone()
            queues = {0: local, 2: p}
            if q:
                queues[1] = q
            if not _execute(z, queues, m.s1_end + 4, lead):
                continue
            if z.team_wm_remaining(hand) < 2:
                continue
            yield (
                z,
                d
                | {
                    "deadline": z.s.day,
                    "wanted": starts,
                    "first": lead,
                    "carrier": list(q),
                    "camp": z.camp_food_gained,
                    "crew": [t.tile_id for t in z.s.teams],
                    "otm": z.total_otm,
                    "reserve": z.s.food,
                    "charges": z.team_wm_remaining(hand),
                },
            )


def departures(m, parts, seed, log):
    from solver.macro.road_network import merchant_debt
    from solver.opening.passage import passages
    from solver.opening.rendezvous import bases

    ledger = {
        "weekly_exp": len(
            {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
        )
        * m.eng.weekly_plan.total
    }
    if "carry" in parts or "linked" in parts:
        sources = (
            (s, desc)
            for s, _, desc in bases(
                m, [*parts, "backward"] if "carry" in parts else parts, seed, log
            )
        )
    else:
        sources = passages(m, scout="scout" in parts, log=None, limit=10)
    seen = set()
    fingerprints = set()
    front = {}
    home = set(m.bfs_dist(m.start_tile))
    for s, data in sources:
        signature = (
            s.s.day,
            s.s.food,
            tuple(t.tile_id for t in s.s.teams),
            frozenset(s.s.occupied_tiles & set(m.merchants)),
            s.total_otm,
            s.wm_gained,
        )
        if signature in seen:
            continue
        seen.add(signature)
        if len(seen) > 8:
            break
        log("island entry", s.s.day, s.s.food, s.total_otm, s.wm_gained)
        for z, plan in upper(s, parts, log):
            if set(m.camps) - home - z.s.occupied_tiles:
                continue
            signature = (
                z.s.food,
                z.s.day,
                tuple((t.tile_id, t.action_times) for t in z.s.teams),
                frozenset(z.s.occupied_tiles),
                z.wm_gained,
                z.team_wm_remaining(1),
            )
            if signature in fingerprints:
                continue
            fingerprints.add(signature)
            fee = portfolio_estimate(z, ledger)
            distance = len(set(m.camps) - z.s.occupied_tiles) * (
                m.eng.camp_food(z.s.day) - m.eng.camp_food(m.s2_end)
            )
            cash = (
                z.s.food + (m.s2_end - z.s.day) * m.d.level_row(z.s.level)["daily_food"]
            )
            load = (
                z.team_ap_avail(0)
                + (m.s2_end - z.s.day) * m.d.season["daily_action_recovery"]
            )
            behind = max(0, 68 - load)
            need = merchant_debt(z)
            extra = len(set(m.merchants) - home - z.s.occupied_tiles)
            score = fee - m.marginal_ev_cutoff * (
                distance + 0.76 * need + 20 * extra + behind * 6.0 - 0.019 * cash
            )
            plan.update(estimate=round(score, 3), flow=load, bulk=cash, met=data)
            if not front or score > max(row[0] for row in front.values()):
                log("joint roads", len(fingerprints), str(plan)[:310])
            k = (plan["traders"], plan["charges"], z.s.day, plan["crew"][2])
            if k not in front or score > front[k][0]:
                front[k] = score, z, plan
    log("front", len(seen), len(fingerprints), len(front))
    for entry in sorted(front.values(), key=lambda row: -row[0]):
        legalize_opening(entry[1])
        yield entry
