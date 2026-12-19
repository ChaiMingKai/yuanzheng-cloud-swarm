"""Join an independently optimized outer route to the live strategic search."""

from __future__ import annotations

from itertools import pairwise, permutations
from math import inf
from time import perf_counter

import networkx as nx
import numpy as np

from solver.macro import mesh_kernel as kernel
from solver.macro.final_camps import camp_first
from solver.macro.fringe import partition
from solver.macro.mesh import Roads, alter, search


def return_gates(m, owned, island, inland, *, reuse):
    """Rank approaches in occupied-step equivalents, with one activation per new pair."""
    step = m.eng._bagua_move_occ
    return sorted(
        (step * (island[u] + inland[v]) + (0 if u in owned else m.post_cost[u] - step), u, v)
        for u, v in m.portals.items()
        if u in island and v in inland and (reuse or u not in owned)
    )


def return_paths(s, who, exit_tile, *, direct=False):
    """Enumerate merchant stops on the path to the selected gate."""
    m = s.mm
    origin = s.s.team(who).tile_id
    region = set(m.bfs_dist(origin))
    if exit_tile not in region:
        return
    pending = sorted((region & set(m.merchants)) - s.s.occupied_tiles)
    board = m.G.subgraph(region - (set(m.portals) - {exit_tile}))
    seen = {}
    if len(pending) > 4:
        return
    stops = list(permutations(pending))
    if direct:
        for length in range(len(pending)):
            stops.extend(permutations(pending, length))
    for order in stops:
        for speed in (0.01, 2.0, 4.5, 6.2, 8.1, 12.5, 24.0):
            paid = set(s.s.occupied_tiles)
            steps = [origin]
            repeats = 0
            for goal in (*order, exit_tile):
                if goal in paid and goal != exit_tile:
                    continue

                def price(a, b, attrs, speed=speed, paid=paid):
                    if b in paid:
                        return m.eng._bagua_move_occ
                    return speed if b not in pending else 0.01

                if not nx.has_path(board, steps[-1], goal):
                    break
                path = nx.shortest_path(board, steps[-1], goal, weight=price)
                repeats += sum(v in paid for v in path[1:])
                steps.extend(path[1:])
                paid.update(path)
            if steps[-1] != exit_tile:
                continue
            seq = tuple(steps[1:]) + (m.portals[exit_tile],)
            seen[seq] = (repeats, len(steps) - 1 - repeats)
    for seq, (paid, fresh) in sorted(seen.items(), key=lambda kv: kv[1]):
        yield seq, paid, fresh


class FringeRoads(Roads):
    """Preserve the peninsula path while rerouting the inland camp crew."""

    def prepare(self, parts, seed, log, *, deadline=inf, rounds=5):
        m = self.m
        old = self.s.s.occupied_tiles
        coast = [
            i
            for i, t in enumerate(self.actor)
            if m.mg.component_of[self.s.s.team(t).tile_id] != m.start_comp
        ]
        if len(coast) != 1:
            return
        self.wing = coast[0]
        self.other = 1 - self.wing
        who = self.actor[self.wing]
        far = self.merit.tours[0][-1]
        d = m.bfs_dist(self.s.s.team(who).tile_id)
        inland = m.bfs_dist(far)
        doors = return_gates(m, old, d, inland, reuse="reuse" in parts)
        if not doors:
            return
        reverse_shore = "cape" in parts
        if reverse_shore:
            ex = self.outer_exit
            landing = m.portals[ex]
        else:
            _, ex, landing = doors[0]
        log("return gates", [(u, v, u in old, cost) for cost, u, v in doors])
        flexible = reverse_shore or "shore" in parts or "flex" in parts
        ferry = list(return_paths(self.s, who, ex, direct=flexible))
        if not ferry:
            return
        available = self.s.team_ap_avail(who) + m.d.season["daily_action_recovery"] * (
            m.s2_end - self.s.s.day
        )
        if "reuse" in parts and self.s.s.day > m.s1_end + 1:
            # A late opening may trade a payout tier for shorter roads.
            # The live materializer awards the actual day, never the LP tier.
            available += 2 * m.d.season["daily_action_recovery"]
        fresh = min(v[2] for v in ferry)
        optional = set(m.merchants).intersection(d) - old

        def missed_cost(seq):
            return sum(
                m.base_exp[u] / m.marginal_ev_cutoff - m.post_cost[u]
                for u in optional - set(seq)
            )

        self.plans = {}
        cost = {}
        joint = "strand" in parts
        for j in range(6 if joint else min(rounds, 5)):
            left = deadline - perf_counter()
            if left < 0.2 or (self.plans and left < 29):
                break
            if joint:
                from solver.macro.shoreline import solve

                sol = solve(
                    self.s,
                    landing,
                    far,
                    seed=seed + 57 * j,
                    limit=available - fresh - 2 * (j % 3),
                    cap=min(13.0, left),
                    width=2 + j % 3,
                    bias=(0.5, 0.12, 1.2, 1.9, 0.04, 0.29)[j],
                    switch=True
                    if "swap" in parts
                    else False
                    if "stay" in parts
                    else None,
                    backwards="round" in parts or (j > 3 and "plain" not in parts),
                    demand=1 if "reach" in parts or j in (1, 4) else 0,
                    depth=21 + 2 * (j % 3),
                    narrow="trim" in parts,
                )
            else:
                sol = partition(
                    self.s,
                    landing,
                    far,
                    reverse="reverse" in parts,
                    returning="return" in parts,
                    depth=38 if reverse_shore else 21 if "short" in parts else 28,
                    slack=4 + j % 3,
                    seconds=min(6.4, left),
                    seed=seed + j * 1141,
                    ap_limit=max(
                        0,
                        available
                        - fresh
                        - ((0, -4, 1, -8, -2) if reverse_shore else (1, 4, 0, 6, 2))[j],
                    ),
                    final_dock=reverse_shore,
                    direction=1 if j % 2 == 0 else -1,
                    speed=(0.65, 0.17, 1.2, 2.2, 0.08)[j],
                    offset=(0.0, 0.08, 0.0, 0.2, 0.48)[j],
                    return_length=24 if "return" in parts else 15,
                    free_length=23,
                )
            if not sol:
                log("peninsula infeasible", j, available - fresh)
                continue
            path, desc = sol
            log("shore circuit" if joint else "peninsula", j, desc)
            if "break" in parts:
                tail = ()
            elif "return" in parts and not joint:
                # Keep later work on equal footing with the other crews.
                tail = tuple(path["foot"][1:5])
            else:
                tail = tuple(path["foot"][1:])
            for sea, paid, apps in ferry:
                if apps + desc["ap"] > available + (9 if reverse_shore else 3):
                    continue
                fixed = (*sea, *path["camps"][1:], *tail)
                if old.union(fixed).isdisjoint(m.G[far]):
                    continue
                price = (
                    desc["value"]
                    + paid * self.walk
                    + (missed_cost(sea) if flexible else 0)
                    + max(0, apps + desc["ap"] - available) * 50
                )
                if fixed in cost and cost[fixed] <= price:
                    continue
                cost[fixed] = price
                self.plans[fixed] = (
                    np.array([self.ix[u] for u in fixed], np.int64),
                    path["air"],
                    desc | {"entry": ex, "approach": apps, "sea_paid": paid},
                )
        if not self.plans:
            return
        if "tip" in parts:
            # Explore the topology that ends furthest from the flight
            # landing, even when generic cover prices reject that endpoint.
            farthest = max(inland[k[-1]] for k in self.plans)
            self.plans = {
                k: v for k, v in self.plans.items() if inland[k[-1]] == farthest
            }
        self.wings = sorted(self.plans, key=lambda v: cost[v])
        self.claimed = set(self.wings[0]) | {far}
        self.forbidden = set(m.merchants) - {
            v for v in m.merchants if v in inland and inland[v] > 14
        }
        log("coast plans", len(ferry), len(self.plans), available)
        return True

    def pair(self, local, away):
        return (tuple(local), away) if self.wing else (away, tuple(local))

    def sources(self):
        old = self.s.s.occupied_tiles
        m = self.m
        tower = self.merit.root
        duties = (
            (set(m.camps) | set(dict(m.supply_towers)) | set(m.wm_super_targets))
            - old
            - self.claimed
            - self.deferred
        )
        seen = set()
        for jobs, _ in camp_first(self.s, keep=72):
            a = jobs[self.actor[self.other]]
            b = jobs[self.actor[self.wing]]
            route = [v for v in a if v in duties]
            for v in b:
                if v in duties and v not in route:
                    # Insert any duty left on the camp side near the best
                    # inland predecessor. The two legs keep a common board.
                    row = [self.s.s.team(self.actor[self.other]).tile_id, *route, tower]
                    d = self.m.bfs_dist(v)
                    _, k = min(
                        (
                            d.get(x, inf)
                            + d.get(y, inf)
                            - self.m.bfs_dist(x).get(y, 0),
                            i,
                        )
                        for i, (x, y) in enumerate(pairwise(row))
                    )
                    route.insert(k, v)
            key = tuple(route) + (tower,)
            if key in seen or (set(m.camps) - old - self.claimed - set(route)):
                continue
            seen.add(key)
            for wing in self.wings:
                yield self.pair(key, wing)

    def mutate(self, orders, rng):
        local = orders[self.other]
        wing = orders[self.wing]
        if rng.random() < 0.35:
            wing = rng.choice(self.wings)
        for _ in range(5):
            changed = alter(self.m, (local, ()), rng)
            if (
                not changed[1]
                and changed[0] != local
                and self.forbidden.isdisjoint(changed[0])
            ):
                local = changed[0]
                break
        return self.pair(local, wing)

    def construct(self, orders, rates, offset):
        home = orders[self.other]
        fixed = self.plans[orders[self.wing]][0]
        x = np.full((2, len(home) + 1), -1, np.int64)
        x[self.other, : len(home)] = [self.ix[v] for v in home]
        visited = self.old.copy()
        visited[fixed] = 1
        ok, steps, count, end = kernel.build(
            self.nb,
            self.port,
            self.land,
            visited,
            self.pos,
            x,
            self.prices,
            self.noise,
            np.asarray(rates, dtype=np.float64),
            self.dist,
            self.ap,
            offset,
        )
        steps[self.wing, : len(fixed)] = fixed
        count[self.wing] = len(fixed)
        return ok, steps, count, end


def solve(m, parts, seed, iterations, log):
    from solver.opening.passage import choose_passage

    if "joint" in parts:
        from solver.opening.rendezvous import departures

        _, early, description = next(departures(m, parts, seed, log))
    else:
        picked = choose_passage(m, "camps-trade", log)
        if not picked:
            return
        _, description, _, (early, _) = picked
    model = FringeRoads(early, seed, regions=True, reserve_camps=True)
    if not model.prepare(parts, seed, log):
        return
    for z, meta in search(
        early, seed, log, iterations=iterations, regions=True, model=model
    ):
        wing = meta["orders"][model.wing]
        _, exit_path, desc = model.plans[wing]
        if "exit" in parts:
            traveler = next(
                (t.team_id for t in z.s.teams if t.tile_id == exit_path[0]), None
            )
            if traveler is None:
                continue
            if not all(
                u in z.s.occupied_tiles or z.move_and_resolve(traveler, u)
                for u in exit_path[1:]
            ):
                continue
        yield z, meta | {"start": description, "outer": desc}
        return
