"""Generate large portfolios of complete camp, supply, and merit approaches.

Vary both work allocations and physical walks. The fast path model proposes
roads. The final ranking uses actual live states and the verified sweep still
starts at the last camp and prize assignment of the selected candidate.
"""

from __future__ import annotations

import itertools
from random import Random

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from solver.macro import mesh_kernel as kernel
from solver.macro.atlas4 import reserve_landing
from solver.macro.atlas4_paths import Corridors
from solver.macro.backbone import access, link_price
from solver.macro.final_camps import camp_first
from solver.macro.road_network import merchant_debt, merit_roads
from solver.macro.spatial_islands import disconnected_food, island_allocations
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


class Roads:
    def __init__(
        self, s, seed, split=False, *, regions=False, dual=False, reserve_camps=False
    ):
        m = self.m = s.mm
        self.s = s
        self.split = split
        self.regions = regions
        self.dual = dual
        self.reserve_camps = reserve_camps
        self.deferred = frozenset()
        self.actor = [t.team_id for t in s.s.teams if not s.team_has_wm(t.team_id)]
        if len(self.actor) != 2:
            raise ValueError("Need two free crews and a standby carrier")
        if dual:
            from solver.macro.dual_merit import TwoCarriers

            self.merit = TwoCarriers(s, transfer=split)
            self.held = set()
        else:
            self.merit = Corridors(s)
            self.held = reserve_landing(s, self.merit, split=split)
        self.ids = ids = sorted(m.G)
        self.ix = ix = {v: i for i, v in enumerate(ids)}
        self.pos = np.array([ix[s.s.team(t).tile_id] for t in self.actor], np.int64)
        n = len(ids)
        self.nb = np.full((n, max(map(len, m.G.adj.values()))), -1, np.int64)
        self.port = np.full(n, -1, np.int64)
        self.old = np.zeros(n, np.uint8)
        self.land = np.zeros((n, 6), np.int64)
        self.prices = np.zeros((n, 4))
        self.fee = np.full(n, 1e3)
        self.noise = np.random.default_rng(seed).uniform(-1.0, 1.0, size=n)
        self.walk = int(m.eng._bagua_move_occ)
        self.ap = np.array([s.team_ap_avail(t) for t in self.actor], np.int64)
        self.world = np.array(
            [
                s.s.day,
                s.s.food,
                m.d.season["daily_action_recovery"],
                m.d.season["max_action_storage"],
                self.walk,
                m.playable_days,
                *self.ap,
                m.d.level_row(s.s.level)["daily_food"],
            ],
            np.int64,
        )
        self.food = np.array(
            [0] + [s.eng.camp_food(i) for i in range(1, m.playable_days + 1)], np.int64
        )
        credit = merit_roads(s)
        supply = dict(m.supply_towers)
        special = {
            v: k
            for k, group in enumerate(
                [
                    m.camps,
                    m.merchants,
                    list(supply),
                    m.wm_super_targets,
                    dict(m.wm_towers),
                    m.portals,
                ],
                1,
            )
            for v in group
        }
        arcs = []
        self.shopdebt = np.zeros(n)
        self.gain = np.array(
            [m.base_exp[u] / m.marginal_ev_cutoff - m.post_cost[u] for u in ids]
        )
        for j, v in enumerate(ids):
            fee = max(0, m.post_cost[v] - m.base_exp[v] / m.marginal_ev_cutoff)
            self.old[j] = int(v in s.s.occupied_tiles)
            for k, u in enumerate(sorted(m.G[v])):
                self.nb[j, k] = ix[u]
                arcs.append((j, ix[u]))
            if v in m.portals:
                self.port[j] = ix[m.portals[v]]
                arcs.append((j, self.port[j]))
            typ = int(special.get(v, 0))
            ap = m.d.occupy_action_cost(m.d.tiles[v]).get("value") or 0
            self.land[j] = (
                typ,
                m.post_cost[v],
                ap,
                m.supply_save[v],
                supply.get(v, 0),
                s.eng.camp_food(m.s2_end),
            )
            self.prices[j] = (
                fee,
                max(0, m.G.degree(v) - 3),
                credit.get(v, 0),
                70.0 * (v in self.held),
            )
            if v in self.merit.drain:
                self.fee[j] = (
                    m.max_normal_wm - m.wm_bonus[v]
                ) / m.marginal_ev_cutoff + 0.02
            if v in m.merchants:
                near = sum(m.ev_ratio[u] >= m.marginal_ev_cutoff for u in m.G[v])
                self.shopdebt[j] = max(4.0, 47.0 - near * 8.8)
                if m.mg.component_of[v] != m.start_comp:
                    self.shopdebt[j] = 49.0
        a, b = zip(*arcs)
        graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
        self.dist = dijkstra(graph, unweighted=True).clip(0, 10000).astype(np.int16)
        self.chains = [
            [(np.array([ix[v] for v in chain], np.int64), self.merit.cap - int(split))]
            for _, chain, _, _ in self.merit.tours[:3]
        ]
        if dual:
            self.chains = [
                [
                    (np.array([ix[v] for v in seq], np.int64), k)
                    for seq, k in (
                        (item.first, item.bridge_a),
                        (item.second, item.bridge_b),
                    )
                ]
                for item in self.merit.duties[:2]
            ]
            d = self.merit.duties[0]
            for chain in (d.first, d.second):
                for a, b in itertools.pairwise(chain):
                    da = m.bfs_dist(a)
                    db = m.bfs_dist(b)
                    for v, va in da.items():
                        if va + db[v] == da[b] and self.land[ix[v], 0] == 0:
                            self.prices[ix[v], 2] += 1.2
        self.camps = np.array([ix[v] for v in m.camps], np.int64)
        if regions:
            from solver.macro.throughways import cover_prices

            _, shadow = cover_prices(
                m, s.s.occupied_tiles, [v.tile_id for v in s.s.teams]
            )
            for u, x in shadow.items():
                if u not in self.held and self.land[ix[u], 0] == 0:
                    self.prices[ix[u], 3] += 0.72 * x

    def sources(self):
        for tasks, _ in camp_first(self.s, keep=54):
            assignment = next(island_allocations(self.s, tasks), None)
            if assignment:
                tasks = assignment[0]
            yield tuple(tuple(tasks[t]) for t in self.actor)

    def mutate(self, orders, rng):
        return alter(self.m, orders, rng)

    def reached_boundary(self, live):
        inventory = macro_inventory(live)
        if not self.deferred:
            return inventory["sweep_eligible"]
        return (
            not inventory["high_remaining"]
            and not inventory["camp_remaining"]
            and not inventory["unclaimed_wm"]
            and not inventory["rem_wm"]
            and set(dict(self.m.supply_towers)) - live.s.occupied_tiles == self.deferred
        )

    def construct(self, orders, rates, offset):
        n = max(map(len, orders))
        jobs = np.full((2, n + 1), -1, np.int64)
        for t, order in enumerate(orders):
            jobs[t, : len(order)] = [self.ix[v] for v in order]
        return kernel.build(
            self.nb,
            self.port,
            self.land,
            self.old,
            self.pos,
            jobs,
            self.prices,
            self.noise,
            np.asarray(rates, dtype=np.float64),
            self.dist,
            self.ap,
            offset,
        )

    def evaluate(self, orders, rates, offset):
        ok, steps, count, end = self.construct(orders, rates, offset)
        if not ok or not end[self.camps].all():
            return
        trials = []
        for first in (0, 1):
            clock = kernel.calendar(
                self.nb,
                self.port,
                self.land,
                self.old,
                self.pos,
                steps,
                count,
                self.world,
                self.food,
                self.prices,
                first,
                self.m.s2_end,
                self.reserve_camps,
            )
            if clock[0]:
                trials.append((*clock[1:], first))
        if not trials:
            return
        price, otm, camps, supply, day, first = min(trials)
        if day > self.m.s3_end + 9:
            return
        paths = tuple(
            tuple(self.ids[j] for j in path[:k]) for path, k in zip(steps, count)
        )
        bridge = min(
            sum(
                kernel.bridge_cost(
                    self.nb,
                    self.land,
                    end,
                    chain,
                    cap,
                    self.walk,
                    self.fee,
                )
                for chain, cap in group
            )
            for group in self.chains
        )
        debt = np.sum(self.shopdebt * (1 - end))
        density = kernel.edge_debt(self.nb, self.land, end, self.prices, self.fee)
        score = float(
            price + bridge + debt + density * 0.48 + max(0, day - self.m.s3_end) * 3.0
        )
        detail = {}
        if self.regions:
            _, chain, refund, far = self.merit.tours[0]
            if self.dual:
                duties = self.merit.duties[0]
                far = duties.final
                chain = duties.second if self.split else duties.first
            other = next(
                (p[-1] for p in paths if p and self.merit.root not in self.m.G[p[-1]]),
                refund,
            )
            launches = np.array(
                [self.ix[chain[-1]], self.ix[far], self.ix[other]], np.int64
            )
            for v in self.merit.keys:
                end[self.ix[v]] = 1
            cost, count = kernel.sections(self.nb, end, self.gain, launches, self.walk)
            score += cost * 1.1 + density * 0.4 - debt * 0.42
            detail = {"sections": count, "access": round(cost, 2)}
        return (
            score,
            paths,
            {
                "first": int(first),
                "day": int(day),
                "retrace": int(otm),
                "camp": int(camps),
                "saved": int(supply),
                "bridge": round(bridge, 3),
                "floors": round(density, 3),
                "markets": round(float(debt), 3),
                "estimate": round(float(score), 3),
                **detail,
            },
        )

    def materialize(self, paths, meta):
        """Use only live moves. All portal hops, captures, trades and end days are real."""
        s = self.s.clone()
        m = s.mm
        cursor = [0, 0]
        first = meta["first"]
        stops = [0, 0]
        if self.reserve_camps:
            camps = set(m.camps) - s.s.occupied_tiles
            for j in range(2):
                stops[j] = max(
                    (i for i, u in enumerate(paths[j], 1) if u in camps), default=0
                )
        while s.s.day <= self.m.s3_end + 11:
            if all(cursor[j] == len(paths[j]) for j in range(2)):
                return s
            for j in (first, 1 - first):
                t = self.actor[j]
                p = paths[j]
                i = cursor[j]
                if i == len(p):
                    continue
                if (
                    self.reserve_camps
                    and s.s.day <= m.s2_end
                    and i >= stops[j]
                    and cursor[1 - j] < stops[1 - j]
                ):
                    continue
                u = s.s.team(t).tile_id
                while (
                    i < len(p)
                    and p[i] in s.s.occupied_tiles
                    and m.portals.get(u) != p[i]
                ):
                    u = p[i]
                    i += 1
                if i == len(p):
                    if not s.move_to_occupied(t, u, wait_days_if_needed=False):
                        continue
                elif m.portals.get(u) == p[i]:
                    if not s.fixed_teleport(t, u, wait_days_if_needed=False):
                        continue
                    i += 1
                else:
                    if not s.move_and_resolve(t, p[i], wait_days_if_needed=False):
                        continue
                    i += 1
                cursor[j] = i
                first = 1 - j
                break
            else:
                s.end_day()


def draw(rng):
    """Prices for early tasks, later tasks, portals, interior and shared bridges."""
    return (
        rng.uniform(2.2, 14.0),
        rng.uniform(4.8, 14.0),
        rng.uniform(0.45, 3.2),
        rng.uniform(6.0, 16.0),
        rng.uniform(0.35, 2.0),
        rng.uniform(-0.25, 0.36),
        rng.uniform(0.1, 6.6),
        rng.uniform(0.0, 3.0),
        rng.uniform(0.0, 2.2),
    )


def alter(m, orders, rng):
    """Change the partition, service order or approach set for two crews."""
    route = [list(p) for p in orders]
    goods = set(m.merchants)
    protected = set(dict(m.wm_towers))
    t = rng.randrange(2)
    other = t if rng.random() < 0.65 else 1 - t
    eligible = [i for i, v in enumerate(route[t]) if v not in protected]
    if not eligible:
        return orders
    i = rng.choice(eligible)
    place = rng.random()
    if place < 0.23 and route[t][i] in goods:
        route[t].pop(i)
    elif place < 0.20 and i + 1 < len(route[t]):
        a, b = route[t][i : i + 2]
        possible = [
            (m.bfs_dist(u, True).get(a, 500) + m.bfs_dist(u, True).get(b, 500), u)
            for u in goods.difference(*route)
        ]
        if possible:
            route[t].insert(i + 1, rng.choice(sorted(possible)[:3])[1])
    elif place < 0.5 and len(eligible) > 1:
        j = rng.choice(eligible)
        i, j = min(i, j), max(i, j)
        route[t][i : j + 1] = reversed(route[t][i : j + 1])
    else:
        value = route[t].pop(i)
        seq = route[other]
        near = []
        d = m.bfs_dist(value, True)
        for j, b in enumerate(seq):
            size = d.get(b, 500)
            if j:
                a = seq[j - 1]
                size += d.get(a, 500) - m.bfs_dist(a, True).get(b, 0)
            near.append((size + rng.random() * 4, j))
        if not seq or seq[-1] not in protected:
            near.append((d.get(seq[-1], 0) if seq else 0, len(seq)))
        if near:
            seq.insert(min(near)[1], value)
        else:
            return orders
    return tuple(tuple(p) for p in route)


def search(
    s, seed, log, *, iterations=2400, split=False, regions=False, dual=False, model=None
):
    """Select from physical trials by calendar, bridge feasibility and merchant access."""
    m = s.mm
    if model is None:
        model = Roads(s, seed, split, regions=regions, dual=dual)
    elif model.s is not s or (model.split, model.regions, model.dual) != (
        split,
        regions,
        dual,
    ):
        raise ValueError("The path model must have the same live origin and award plan")
    if dual:
        log("dual chains", len(model.merit.duties), model.merit.duties[:3])
    log("paths", len(model.chains), model.actor, sorted(model.held))
    rng = Random(seed)
    sources = list(model.sources())
    if not sources:
        return
    pool = []
    seen = set()
    unique = {}
    for i in range(iterations):
        if i and i % 180 == 0:
            pool = sorted(unique.values(), key=lambda p: p[0])[:60]
            if pool:
                log("families", i, len(seen), len(unique), pool[0][-1])
        rates = draw(rng)
        if not pool or rng.random() < 0.22:
            orders = sources[i % len(sources)]
        else:
            _, orders, prior, _, _ = pool[int(rng.random() ** 1.6 * len(pool))]
            if rng.random() < 0.77:
                for _ in range(1 + int(rng.random() < 0.3)):
                    orders = model.mutate(orders, rng)
            if rng.random() < 0.75:
                rates = tuple(
                    v if rng.random() < 0.43 else a * 0.8 + v * 0.2
                    for a, v in zip(prior, rates)
                )
        outcome = model.evaluate(orders, rates, rng.randrange(len(model.ids)))
        if not outcome:
            continue
        value, paths, meta = outcome
        if paths in seen:
            continue
        seen.add(paths)
        # Keep distinct assignments and islands even if one work allocation
        # generates many paths with otherwise indistinguishable prices.
        sig = (
            orders,
            meta["camp"],
            meta["saved"],
            meta["day"] // 3,
            meta.get("sections"),
        )
        if sig not in unique or value < unique[sig][0]:
            unique[sig] = (value, orders, rates, paths, meta)
    log("built", len(seen), len(unique))
    leaderboard = []
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    attempts = 0
    exact = 0
    for _, orders, rates, paths, meta in sorted(unique.values(), key=lambda v: v[0])[
        :145
    ]:
        b = model.materialize(paths, meta)
        attempts += 1
        if b is None:
            continue
        if (
            b.s.day == meta["day"]
            and b.total_otm - s.total_otm == meta["retrace"]
            and b.camp_food_gained - s.camp_food_gained == meta["camp"]
        ):
            exact += 1
        for offer in model.merit.offers(b, keep=4, split=split):
            result = model.merit.execute(b, offer)
            if not result:
                continue
            z, merit = result
            if not model.reached_boundary(z):
                continue
            # Only the live candidate keeps its own simulation history.
            # This gives the joint planner access to both sides of the
            # merit flights without restoring any state from disk.
            z._live_stages = (model, b, meta["first"])
            base = portfolio_estimate(z, ledger)
            rank = base - m.marginal_ev_cutoff * (
                0.93 * merchant_debt(z) + 0.63 * disconnected_food(z)
            )
            info = {
                "orders": orders,
                "params": rates,
                "plan": meta,
                "merit": merit,
                "actual": {
                    "day": z.s.day,
                    "otm": z.total_otm,
                    "camp": z.camp_food_gained,
                    "saved": z.supply_saved,
                    "merit": z.wm_gained,
                },
            }
            if not leaderboard or rank > max(row[0] for row in leaderboard):
                log(
                    "live",
                    len(leaderboard),
                    round(rank, 3),
                    round(base, 3),
                    info["actual"],
                )
            leaderboard.append((rank, z, info))
            break
        if len(leaderboard) >= (56 if regions else 32):
            break
    log("played", attempts, exact, len(leaderboard))
    ranked = []
    for _, b, info in sorted(leaderboard, key=lambda v: -v[0])[: 24 if regions else 14]:
        links = link_price(b)
        tree = access(b)
        paid = 0.65 * tree + 0.25 * disconnected_food(b) + 0.75 * links
        if regions:
            from solver.macro.throughways import cover_prices

            fee, _ = cover_prices(m, b.s.occupied_tiles, [t.tile_id for t in b.s.teams])
            paid = 0.52 * tree + 0.23 * disconnected_food(b) + 0.36 * links + 0.7 * fee
            info["cover"] = fee
        value = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * paid
        ranked.append((value, b, info | {"links": links, "tree": tree}))
    for _, b, info in sorted(ranked, key=lambda r: -r[0]):
        yield b, info
