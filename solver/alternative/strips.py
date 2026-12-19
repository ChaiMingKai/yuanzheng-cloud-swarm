"""Eliminate hexes across a strip, retaining unfinished paths at the cut.

Remove every internal edge of the region at once. A surviving excursion
through the exterior is represented by its two attachment points. A
partial path has exactly two exposed ends; a pair of roots, a pair of
finishes or a closed component without any root is never an itinerary.
Every new edge is an actual grid edge. Revisits and terminal locations
are choices, not properties carried over from another run.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, pairwise
from random import Random
from time import perf_counter

import networkx as nx

from solver.alternative.floating_supply import (
    mobile_towers,
    ration,
    repair,
    shared_claims,
)
from solver.alternative.recombine import value
from solver.alternative.terminal_exchange import rank
from solver.alternative.undirected import balance, edge, links, thread
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room

START = -2
END = -1


def ordered(a, b):
    return (a, b) if a <= b else (b, a)


def fixed_hops(m, paths):
    return Counter(
        (u, v) for p in paths.values() for u, v in pairwise(p) if m.portals.get(u) == v
    )


@lru_cache(maxsize=16384)
def join_pairs(ports):
    """Possible pairings left after one vertex has been suppressed."""
    if len(ports) % 2:
        return ()
    if not ports:
        return ((),)
    a = ports[0]
    result = set()
    for i in range(1, len(ports)):
        b = ports[i]
        if i > 1 and b == ports[i - 1]:
            continue
        if a == b and a < 0:
            continue
        for tail in join_pairs(ports[1:i] + ports[i + 1 :]):
            if a < 0 and b < 0:
                result.add(tail)
            else:
                result.add(tuple(sorted((*tail, ordered(a, b)))))
    return tuple(sorted(result))


def exterior(paths, ix):
    """Encode fixed fragments as mandatory arrivals and future returns."""
    fixed = [[] for _ in ix]
    roots = Counter()
    free = 0
    for p in paths.values():
        marks = [(i, ix[u]) for i, u in enumerate(p) if u in ix]
        if not marks:
            continue
        i, left = marks[0]
        fixed[left].append(START)
        if i == 0:
            roots[left] += 1
        for (i, a), (j, b) in pairwise(marks):
            if j > i + 1:
                lo, hi = ordered(a, b)
                fixed[lo].append(hi)
        j, right = marks[-1]
        if j < len(p) - 1:
            fixed[right].append(END)
        else:
            free += 1
    return [tuple(sorted(row)) for row in fixed], roots, free


def pop_vertex(pairs, i, mandatory):
    """All earlier fragments incident to this vertex, with rings identified."""
    ports = []
    pending = []
    loops = 0
    for a, b in pairs:
        if a == i and b == i:
            loops += 1
        elif a == i:
            ports.append(b)
        elif b == i:
            ports.append(a)
        else:
            pending.append((a, b))
    for b in mandatory:
        if b == i:
            loops += 1
        else:
            ports.append(b)
    return tuple(ports), tuple(pending), loops


@lru_cache(maxsize=2048)
def exits(neighbors, available, repeat, maximum):
    by_count = [[] for _ in range(maximum + 1)]
    for just in range(1 + int(available)):
        for n in range(maximum + 1 - just):
            for exit_ in (combinations_with_replacement if repeat else combinations)(
                neighbors, n
            ):
                if n >= 3 and any(exit_[k] == exit_[k + 2] for k in range(n - 2)):
                    continue
                row = (END,) * just + exit_
                by_count[len(row)].append((row, just))
    return tuple(tuple(row) for row in by_count)


def debt(m, owned, u, n):
    """Net lost food relative to selecting every profitable site."""
    walk = m.eng._bagua_move_occ
    if u in owned:
        return n * walk, n * walk
    gain = m.base_exp[u] / m.marginal_ev_cutoff - m.post_cost[u]
    if not n:
        return max(gain, 0), 0
    return max(-gain, 0) + (n - 1) * walk, m.post_cost[u] + (n - 1) * walk


class Strip:
    def __init__(self, base, paths, order):
        self.base = base
        self.paths = paths
        self.order = list(dict.fromkeys(order))
        self.ix = ix = {u: i for i, u in enumerate(self.order)}
        m = self.m = base.mm
        if set(order) & set(m.portals):
            raise ValueError("Use one side of a portal at a time")
        self.now = Counter(v for p in paths.values() for v in p[1:])
        self.old = base.s.occupied_tiles
        self.towers = mobile_towers(base, paths)
        self.fixed, self.roots, self.free = exterior(paths, ix)
        self.neighbors = [
            tuple(sorted(ix[v] for v in m.G[u] if v in ix and ix[v] > i))
            for i, u in enumerate(self.order)
        ]
        self.old_bill = [debt(m, self.old, u, self.now[u]) for u in self.order]
        self.incumbent_cost = sum(x for x, y in self.old_bill)
        self.incumbent_spend = sum(y for x, y in self.old_bill)

    def solve(
        self, *, width=840, repeat=False, density=0.0, relax=0.0, seed=0, stop=None,
        slack=None, evict=None
    ):
        """Minimize loss; width=None runs the full frontier recurrence."""
        begin = perf_counter()
        rng = Random(seed)
        stats = {
            "cells": len(self.order),
            "runs": 0,
            "branches": 0,
            "cuts": 0,
            "front": 0,
            "fee": round(self.incumbent_cost, 3),
            "free": self.free,
        }
        if evict is not None:
            stats["evict"] = evict
        # For a tight cut, retain an affordable label even if the same
        # topology has a marginally better, more expensive tablet cover.
        # Intermediate debt can still be repaid beyond the frontier.
        labels = {((), self.free, False): (0, 0, 0, None)}
        baseline = 0
        noise = [rng.uniform(-relax, relax) for _ in self.order]
        for i, u in enumerate(self.order):
            if stop and perf_counter() >= stop:
                return None, stats | {"skip": "time"}
            next_states = {}
            root = self.roots[i]
            maximum = max(4, 2 * (self.now[u] + root))
            if maximum > 8 or len(self.neighbors[i]) > 6:
                return None, stats | {"skip": "degree"}
            bills = [debt(self.m, self.old, u, n) for n in range(maximum // 2 + 1)]
            fixed = self.fixed[i]
            future = self.neighbors[i]
            baseline += self.old_bill[i][1]
            # Keep a record of each actual choice, independent of orientation.
            for (paired, remaining, _), (raw, used, criterion, trail) in labels.items():
                arrived, waiting, loops = pop_vertex(paired, i, fixed)
                left = len(arrived)
                bound = maximum - 2 * loops - left
                if bound < 0:
                    continue
                options = exits(future, remaining > 0, repeat, maximum)
                for n in range(left % 2, bound + 1, 2):
                    degree = left + n
                    if loops and not degree:
                        # This component has no connection to a start.
                        continue
                    visits = loops + degree // 2 - root
                    # The unoriented frontier cannot price a lost tower.
                    # Keep the claim and evaluate its charges after threading.
                    if visits < 0 or (not visits and u in self.towers):
                        continue
                    if u == evict and visits >= self.now[u]:
                        continue
                    charge, money = bills[visits]
                    cost = raw + charge
                    if cost > self.incumbent_cost + relax * 3 + 0.0001:
                        continue
                    pay = used + money
                    over = slack is not None and pay > baseline + slack
                    merit = (
                        criterion
                        + charge
                        + money * density
                        + (noise[i] if visits else 0)
                    )
                    for outgoing, ends in options[n]:
                        for joins in join_pairs(tuple(sorted(arrived + outgoing))):
                            stats["branches"] += 1
                            key = (tuple(sorted(waiting + joins)), remaining - ends, over)
                            old = next_states.get(key)
                            if old and (old[2], old[1]) <= (merit, pay):
                                continue
                            next_states[key] = (cost, pay, merit, (trail, outgoing))
            states = len(next_states)
            stats["runs"] += len(labels)
            stats["front"] = max(stats["front"], states)
            if not states:
                return None, stats | {"skip": "empty", "at": i}
            if width and states > width:
                stats["cuts"] += 1
                # A pending visit already owes a first arrival on its far
                # side. Avoid silently moving a fee one cell beyond the cut.
                fore = {}

                def rank(item, fore=fore):
                    (crosses, _, _), (_, _, metric, _) = item
                    j = tuple(sorted(x for row in crosses for x in row if x >= 0))
                    if j not in fore:
                        extra = 0
                        for a, c in Counter(j).items():
                            v = self.order[a]
                            owes = max(0, (c + 1) // 2 - self.roots[a])
                            if owes:
                                extra += debt(self.m, self.old, v, owes)[0]
                        fore[j] = extra
                    return metric + fore[j] + 0.019 * len(j) + rng.random() * 0.052

                next_states = dict(sorted(next_states.items(), key=rank)[:width])
            labels = next_states
        if ((), 0, False) not in labels:
            return None, stats | {"skip": "budget" if ((), 0, True) in labels else "open end"}
        raw, used, _, hist = labels[(), 0, False]
        new = Counter(
            {
                e: n
                for e, n in links(self.paths).items()
                if e[0] not in self.ix or e[1] not in self.ix
            }
        )
        end = Counter(p[-1] for p in self.paths.values() if p[-1] not in self.ix)
        for u in reversed(self.order):
            hist, options = hist
            for v in options:
                if v == END:
                    end[u] += 1
                else:
                    new[edge(u, self.order[v])] += 1
        stats.update(
            delta=round(self.incumbent_cost - raw, 3),
            change=used - self.incumbent_spend,
            elapsed=round(perf_counter() - begin, 4),
        )
        return (new, end), stats


def local_thread(graph, paths, arcs, ends, rng):
    """Orient only the stretches incident to a changed edge.

    The global multigraph has many Euler decompositions. Reorienting a
    distant loop can move an entire charge window to the wrong crew.
    Keep each prefix and suffix in place, including its traversal order.
    """
    original = links(paths)
    added, removed = arcs - original, original - arcs
    previous = Counter(p[-1] for p in paths.values())
    if not added and not removed and previous == ends:
        return paths
    changed = {v for e in (*added, *removed) for v in e}
    changed.update((previous - ends).keys())
    windows = {}
    pieces = {}
    stops = Counter(ends)
    for t, path in paths.items():
        touched = [i for i, v in enumerate(path) if v in changed]
        if not touched:
            stops[path[-1]] -= 1
            continue
        a, b = touched[0], touched[-1]
        windows[t] = a, b
        pieces[t] = path[a:b + 1]
        if b < len(path) - 1:
            stops[path[-1]] -= 1
            stops[path[b]] += 1
    if not pieces or any(n < 0 for n in stops.values()):
        return None
    inside = links(pieces)
    inside.subtract(removed)
    inside.update(added)
    roots = {t: p[0] for t, p in pieces.items()}
    # Try the original crew assignment first, even if two stretches meet.
    ordered_stops = Counter({p[-1]: 0 for p in pieces.values()})
    ordered_stops.update(stops)
    roads, _ = thread(graph, inside, roots, ordered_stops, rng, attempts=2)
    if not roads:
        return None
    output = dict(paths)
    for t, road in roads.items():
        path = paths[t]
        a, b = windows[t]
        if b < len(path) - 1 and road[-1] != path[b]:
            return None
        output[t] = path[:a] + road + path[b + 1:]
    return output


def recover(base, paths, proposal, stats, rng, *, attempts=9, claims=None):
    """Orient the new cover and test exact payment before repairing AP."""
    starts = {t: p[0] for t, p in paths.items()}
    arcs, ends = proposal
    before = value(base, paths)
    money = projected_cost(base, paths)
    hops = fixed_hops(base.mm, paths)
    mobile = mobile_towers(base, paths)
    old = base.s.occupied_tiles
    prior = ration(base.mm, old, paths, claims=claims)[0] if mobile else 0
    best = None
    least, saved = 1e9, 0
    for attempt in range(attempts):
        updated = local_thread(base.mm.G, paths, arcs, ends, rng) if not attempt else None
        local = updated is not None
        if not local:
            updated, _ = thread(base.mm.G, arcs, starts, ends, rng, attempts=3)
        if updated is None:
            continue
        if fixed_hops(base.mm, updated) != hops:
            continue
        if not all(
            v in base.mm.G[u] or (u, v) in hops
            for p in updated.values() for u, v in pairwise(p)
        ):
            raise ValueError("Broken edge from a cut")
        change = projected_cost(base, updated) - money
        if (
            abs(value(base, updated) - before - stats["delta"]) > 0.001
            or change != stats["change"]
        ):
            raise ValueError("Frontier and physical ledger disagree")
        score = sum(max(0, -r) for r in sweep_ap_room(base, updated).values())
        if score:
            fixed = balance(base, updated, rng)
            if isinstance(fixed, dict) and fixed_hops(base.mm, fixed) == hops:
                updated = fixed
                score = sum(max(0, -r) for r in sweep_ap_room(base, updated).values())
        credit = ration(base.mm, old, updated, claims=claims)[0] if mobile else 0
        if (score, -credit) < (least, -saved):
            best = updated
            least, saved = score, credit
            stats["local"] = local
        if not score and credit >= prior:
            break
    stats["short"] = least
    if mobile:
        stats.update(credits=saved, supply_delta=saved - prior)
    return best


def districts(base, paths, rng, count, *, depth, focus=None):
    """Choose an axis across a cluster of losses and sweep in both directions."""
    from solver.alternative.recombine import hot_spots

    m = base.mm
    penalty = hot_spots(base, paths)
    occupied = set().union(*paths.values())
    graph = m.G
    scope = set()
    for v in occupied:
        scope.update(graph[v])
    anchors = [v for v in penalty if v in scope or v in occupied]
    if focus is not None:
        anchors = [v for v in anchors if v in focus]
    # Include both the current free end and the missed merchant in a cut.
    # A district around adjacent losses alone may never reach the last step.
    shops = set(m.merchants) - base.s.occupied_tiles - occupied
    finishes = sorted(
        (dist[v], p[-1], v)
        for p in paths.values()
        for dist in [m.bfs_dist(p[-1])]
        for v in shops
        if dist.get(v, float("inf")) <= 2 * depth
    )
    if focus is not None:
        finishes = []
    if not anchors and not finishes:
        return
    hot = sorted(anchors, key=lambda x: -penalty[x])
    counts = Counter(u for p in paths.values() for u in p[1:])
    repeats = [v for v in hot if counts[v] > int(v not in base.s.occupied_tiles)]
    for k in range(count):
        if finishes and (not hot or k % 5 == 4):
            _, a, b = rng.choice(finishes[:3])
            d = m.bfs_dist(a)
        else:
            if repeats and k % 3 == 0:
                a = rng.choice(repeats)
            else:
                a = rng.choice(hot[:5]) if k % 2 == 0 else rng.choice(hot)
            d = m.bfs_dist(a)
            far = [v for v in hot if 4 <= d.get(v, 10000) <= depth]
            if not far:
                far = [v for v, s in d.items() if s == depth and v in occupied]
            if not far:
                continue
            b = rng.choice(far[:12])
        f = m.bfs_dist(b)
        size = d[b]
        span = 1 + k % 4
        area = {
            v for v, s in d.items() if s + f[v] <= size + span and v not in m.portals
        }
        # A two-hex halo can include a new attack or an alternative paid step.
        path = nx.shortest_path(graph, a, b)
        if len(area) > 74 or k % 3 == 0:
            radius = rng.choice((1, 2, 3))
            area = set()
            for v in path:
                area.update(u for u, steps in m.bfs_dist(v).items() if steps <= radius)
            area -= set(m.portals)
        if len(area) > 92:
            area = {v for v in area if min(m.bfs_dist(w)[v] for w in path) <= 2}
        if not area & occupied or len(area) < 7:
            continue
        direction = rng.choice((-1, 1))
        by = rng.choice((-1, 1))
        order = sorted(area, key=lambda v: (direction * (d[v] - f[v]), by * v))
        yield a, b, order


def campaign_cut(plan, paths, rng, focus, *, stop):
    """Rethread a loss cluster across the pre-flight and sweep walks.

    The extra crew is a virtual walk ending at the airlift. Its AP and
    deadline constraints belong to the campaign policy, so do not send
    it to the ordinary post-flight crew balancer.
    """
    base = plan.grid.base
    m = base.mm
    fixed = plan.ready | plan.earned | plan.towers | set().union(*plan.required.values())
    starts = {t: p[0] for t, p in paths.items()}
    hops = fixed_hops(m, paths)
    for _, _, order in districts(base, paths, rng, 6, depth=rng.choice((6, 9, 12)), focus=focus):
        if perf_counter() >= stop:
            break
        region = [u for u in order if u not in fixed]
        if len(region) < 4:
            continue
        strip = Strip(base, paths, region)
        if strip.incumbent_cost < 0.1:
            continue
        solution, report = strip.solve(
            width=360, repeat=True, seed=rng.randrange(1 << 29), stop=stop,
            density=rng.choice((0.0001, 0.002, 0.005)),
        )
        if not solution:
            continue
        arcs, ends = solution
        if report["delta"] <= 0.001 and report["change"] >= 0:
            continue
        trial = local_thread(m.G, paths, arcs, ends, rng)
        if not trial:
            trial, _ = thread(m.G, arcs, starts, ends, rng, attempts=2)
        if not trial or fixed_hops(m, trial) != hops:
            continue
        try:
            pre, lead, _, tail = plan.divide(trial)
        except ValueError:
            continue
        # A reconnection may put a charge target or tower on a ground
        # crew, or continue the virtual crew past its final checkpoint.
        if len(trial[plan.extra]) != 1 + len(pre[plan.owner]) + len(lead[plan.owner]):
            continue
        paved = set().union(*pre.values(), *lead.values())
        if not paved.isdisjoint(plan.earned | plan.towers):
            continue
        if tail[plan.standby][0] != plan.plane.s.team(plan.standby).tile_id:
            continue
        if plan.access and not plan.access.test(plan.source.s.occupied_tiles.union(paved)):
            continue
        if plan.price(trial) >= plan.price(paths) - 0.001:
            return trial, report
    return paths, None


def optimize(base, incumbent, clock, seconds, seed, log):
    from solver.alternative.alternating import Grid
    from solver.alternative.fourth_circuit import dispatch
    from solver.alternative.population import clip_transfers, legal_walks
    from solver.sweep.sweep_pricing import realized_trails

    deadline = clock + seconds
    rng = Random(20912 + seed)
    base = getattr(incumbent, "_repair_base", base)
    if incumbent.lines[: len(base.lines)] != base.lines:
        return incumbent, []

    def walks_of(result):
        full = realized_trails(base, result)
        if full and mobile_towers(base, full):
            # A transfer can precede a tower or consume a charge. Keep it
            # outside the cut, with its physical direction checked in recover.
            return full
        walks = clip_transfers(base, full)
        return walks if legal_walks(base, walks) else None

    paths = walks_of(incumbent)
    if not paths:
        return incumbent, []
    mobile = bool(mobile_towers(base, paths))
    claims = shared_claims(base, paths, incumbent) if mobile else None

    budget = remaining_food(base)

    def account(walks):
        credit = 0
        if mobile:
            credit, _ = ration(base.mm, base.s.occupied_tiles, walks, claims=claims)
        return value(base, walks) + credit, budget - projected_cost(base, walks) + credit

    peak = paths
    price, slack = account(paths)
    active = paths
    stats = []
    checks = set()
    grid = None
    agenda = []
    improvement = 0
    last_merge = last_check = -100
    for k in range(1450):
        if perf_counter() > deadline - 6:
            break
        if not agenda or k % 9 == 0:
            active = peak
            agenda = list(
                districts(base, active, rng, 10, depth=rng.choice((6, 8, 11, 13)))
            )
            if not agenda:
                break
        a, b, order = agenda.pop()
        strip = Strip(base, active, order)
        if strip.incumbent_cost < 0.1 and k % 4 != 0:
            continue
        rngseed = rng.randrange(1 << 29)
        use_repeat = k % 3 != 0
        available = slack if active is peak else account(active)[1]
        target = None
        if (k % 4 == 2 and a in strip.ix and a not in strip.towers
                and strip.now[a] and strip.old_bill[strip.ix[a]][0] > 0.01):
            target = a
        proposal, report = strip.solve(
            width=(215, 480, 1150, 670, 1500, 325, 780)[k % 7],
            repeat=use_repeat,
            density=(0.001, 0.003, -0.001, 0.0001)[k % 4],
            relax=(0, 2.7, 0.15, 1.35, 0.0)[k % 5],
            seed=rngseed,
            stop=min(deadline - 5, perf_counter() + 3.2),
            slack=available if k % 3 else None,
            evict=target,
        )
        report.update(k=k, points=(a, b), repeat=use_repeat)
        stats.append(report)
        if k % 35 == 0:
            log("strip", k, report)
        if not proposal:
            continue
        if not mobile and report["delta"] < -6.5:
            continue
        test = recover(base, active, proposal, report, rng, claims=claims)
        if not test or report["short"] > 10:
            continue
        quality, cash = account(test)
        report.update(peak_slack=slack, cut_slack=cash)
        if quality < price - 12:
            continue
        merge = quality > price + 0.01 or (k - last_merge >= 8 and perf_counter() < deadline - 4)
        if merge and not fixed_hops(base.mm, test):
            last_merge = k
            if grid is None:
                grid = Grid(base)
            merged, details = grid.optimize(
                test,
                rng.randrange(1 << 30),
                iterations=32000,
                heat=0.12 if k == 0 or quality > price else rng.choice((0.35, 1.6, 3.8)),
                reserve=0,
                reuse=0.05,
                vouchers=mobile,
            )
            report["merge"] = details["gain"]
            joined, merged_cash = account(merged)
            report["merge_slack"] = merged_cash
            if merged_cash >= min(0, cash) and joined >= quality - 0.001:
                test = merged
                quality, cash = joined, merged_cash
        report["proposal_slack"] = cash
        # A useful but expensive cut may still win after global packing.
        # Never use its unrepaired geometry as the next district's input.
        if cash >= 0 and quality >= price - 11:
            active = test
        if quality >= price + 0.01 or (quality >= price - 0.002 and k - last_check >= 16):
            key = tuple(tuple(test[t]) for t in sorted(test))
            if key in checks:
                continue
            checks.add(key)
            last_check = k
            if mobile:
                seconds_left = deadline - perf_counter()
                if seconds_left < 1:
                    break
                trial, check = repair(
                    base,
                    test,
                    seed + 791 * k,
                    seconds=min(3.8, seconds_left - 0.5),
                    claims=claims,
                )
                if trial is not None and rank(trial) > rank(incumbent):
                    trial._repair_base = base
                    incumbent = trial
                    check["promoted"] = True
                    if hasattr(log, "offer"):
                        log.offer(trial, "strip supply")
            else:
                incumbent, check = dispatch(
                    base, incumbent, test, seed + 791 * k, log, hard=True
                )
            report["play"] = check
            report["net"] = round(quality - price, 3)
            if check.get("promoted"):
                improvement += 1
                aligned = walks_of(incumbent)
                if not aligned:
                    break
                if mobile:
                    claims = shared_claims(base, aligned, incumbent)
                price, slack = account(aligned)
                peak = active = aligned
                report["realized_slack"] = slack
            elif cash < 0:
                active = peak
            log("released", k, report)
    log("strip summary", len(stats), len(checks), improvement)
    return incumbent, stats


def sweep(base, *, seed, toll, seconds, log):
    from solver.alternative.alternating import sweep as weave

    start = perf_counter()
    incumbent, info = weave(
        base, seed=seed, toll=toll, seconds=max(158, min(325, seconds * 0.40)), log=log
    )
    result, records = optimize(base, incumbent, start, seconds, seed, log)
    info.update(
        strips=records,
        score=result.pure_exp(),
        seconds=round(perf_counter() - start, 3),
    )
    return result, info
