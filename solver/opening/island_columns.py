"""Generate connected alternatives and let different stages select independently."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise, permutations
from random import Random
from time import perf_counter

import networkx as nx


def edge(a, b):
    return (a, b) if a < b else (b, a)


def visits(lane):
    return Counter(edge(a, b) for a, b in pairwise(lane))


def restrict(model, task, lanes):
    """An accepted solution of this reduced model is connected by construction."""
    options = []
    start = defaultdict(list)
    last = defaultdict(list)
    selection = defaultdict(list)
    tested = set()
    for path in lanes:
        if not path or path[0] not in task.start or path[-1] not in task.finish:
            continue
        if not task.mandatory <= set(path):
            continue
        count = visits(path)
        if max(count.values(), default=0) > 2:
            continue
        if any(not task.graph.has_edge(a, b) for a, b in count):
            continue
        label = tuple(sorted(count.items())), path[0], path[-1]
        if label in tested:
            continue
        tested.add(label)
        take = model.new_bool_var("")
        options.append(take)
        start[path[0]].append(take)
        last[path[-1]].append(take)
        for key, n in count.items():
            selection[key].append(n * take)
    if not options:
        # Never silently turn an empty sampled phase into unrestricted flow.
        model.add_bool_or([])
        return 0
    model.add(sum(options) == 1)
    for v, literal in task.start.items():
        model.add(sum(start[v]) == literal)
    for v, literal in task.finish.items():
        model.add(sum(last[v]) == literal)
    for (x, y), value in task.edges.items():
        model.add(value == sum(selection[edge(x, y)]))
    return len(options)


def lane(g, a, b, stops, weight, *, partial=False):
    """Order open visits by the shortest accumulated cost with repaving."""
    distances = {}
    middle = set(stops) - {a, b}
    if len(middle) > 6:
        raise ValueError("Too many simultaneous via points")
    if not middle:
        try:
            return nx.shortest_path(g, a, b, weight=weight)
        except nx.NetworkXNoPath:
            return None
    for u in sorted({a} | middle):
        distances[u] = nx.single_source_dijkstra_path_length(g, u, weight=weight)
    choices = []
    for perm in permutations(sorted(middle)):
        row = (a, *perm, b)
        choices.append((sum(distances[x].get(y, 1e8) for x, y in pairwise(row)), row))
    length, order = min(choices)
    if length >= 1e8:
        return None
    path = [a]
    old = set(path)
    for x, y in pairwise(order):

        def bill(u, v, k):
            return weight(u, v, k) * (0.35 if partial and v in old else 1.0)

        p = nx.shortest_path(g, x, y, weight=bill)[1:]
        path.extend(p)
        old.update(p)
    return path


def samples(plan, seed, *, count=116, randomness=1.0):
    """Include mutually compatible charged and scouting paths; no stored templates."""
    from solver.opening.birth_lattice import shorten

    m = plan.m
    wings = plan.arms
    rng = Random(seed)
    shops = plan.market
    graph = {name: task.graph for name, task in wings.items()}
    rows = defaultdict(set)

    def push(name, path):
        if path and max(visits(path).values(), default=0) <= 2:
            rows[name].add(tuple(path))
            return True
        return False

    reward = wings["award"]
    source = next(iter(reward.start))
    dest = next(iter(reward.finish))
    outside = plan.tip
    middle = sorted(plan.bosses - {source, dest})
    reverse = [dest, *reversed(middle), source]
    if outside in m.G[dest]:
        reverse.reverse()
    names = ("land", "ocean", "award", "camp", "ferry")
    start = plan.start
    other = sorted(
        set(wings["ocean"].mandatory)
        - {start}
        - set().union(*(set(m.G[v]) for v in plan.bosses))
    )
    charged_nodes = set(graph["award"]) - set(plan.bosses)
    ocean_core = graph["ocean"].subgraph(charged_nodes)
    for i in range(count):
        noise = (0.0, 0.016, 0.15, 0.47, 0.76, 0.98)[i % 6] * randomness
        prices = {
            u: max(0.04, 1 + rng.uniform(-noise, noise)) for u in sorted(plan.range)
        }
        for u in shops:
            prices[u] *= rng.choice((0.03, 0.09, 0.5, 1.05))

        def weight(a, b, k, prices=prices):
            return prices[b]

        for name in ("land", "ferry"):
            task = wings[name]
            g = graph[name]
            a = next(iter(task.start))
            b = next(iter(task.finish))
            targets = list(task.mandatory)
            choices = sorted(set(g) & shops)
            if choices and i % 5:
                targets += rng.sample(
                    choices, rng.randrange(1, min(3, len(choices)) + 1)
                )
            push(name, lane(g, a, b, targets, weight, partial=i % 2))
        local = graph["ocean"]
        needs = other.copy()
        if i % 4:
            eligible = sorted((set(local) & shops) - set(wings["land"].graph))
            if eligible:
                needs.extend(
                    rng.sample(eligible, 1 if i % 4 != 2 else min(2, len(eligible)))
                )
        cut = plan.remaining
        spots = []
        for boss in reverse:
            q = next(iter(m.G[boss]))
            depth = (
                0
                if boss == source or q == outside or not cut or i < 3
                else rng.randrange(cut + 1)
            )
            spot = shorten(m, q, depth)
            if spot not in ocean_core:
                spot = q
            else:
                cut -= depth
            spots.append(spot)
        path = lane(local, start, spots[0], needs, weight, partial=i % 3 == 1)
        if not path:
            continue
        recovery = set(path)
        for a, b in pairwise(spots):

            def fee(u, v, k, recovery=recovery, prices=prices, i=i):
                return prices[v] * (0.28 if i % 3 and v in recovery else 1.0)

            if a not in ocean_core or b not in ocean_core:
                break
            try:
                path.extend(nx.shortest_path(ocean_core, a, b, weight=fee)[1:])
            except nx.NetworkXNoPath:
                break
            recovery.update(path)
        if path[-1] != outside:
            continue
        junction = outside if not i % 3 else rng.choice(sorted(wings["ocean"].finish))
        if junction not in local:
            continue
        if path[-1] != junction:
            try:
                path.extend(
                    nx.shortest_path(local, path[-1], junction, weight=weight)[1:]
                )
            except nx.NetworkXNoPath:
                continue
        if not push("ocean", path):
            continue
        taken = set(path)
        enabled = taken | set(plan.bosses)
        for v in plan.bosses:
            enabled.add(next(iter(m.G[v])))
        for a, b in zip(reverse, spots):
            enabled.update(nx.shortest_path(m.G, a, b))
        award = graph["award"].subgraph(enabled)
        air = lane(award, source, dest, middle, weight)
        if air:
            push("award", air)
        if plan.remaining:

            def shore(a, b, k, prices=prices, taken=taken):
                return prices[b] * 0.58 if b in taken else prices[b]

            push("award", lane(graph["award"], source, dest, middle, shore))
        camp = wings["camp"]
        g = graph["camp"]
        terminal = next(iter(camp.finish))
        todo = set(camp.mandatory)
        options = set(g) & shops
        if i % 3 and options:
            todo.add(rng.choice(sorted(options)))
        if junction in g:
            push("camp", lane(g, junction, terminal, todo, weight))
            if i % 3:
                push(
                    "camp",
                    lane(
                        g,
                        junction,
                        terminal,
                        todo,
                        lambda a, b, k, taken=taken, weight=weight: (
                            weight(a, b, k) * (0.15 if b not in taken else 1.0)
                        ),
                    ),
                )
    return {name: sorted(rows[name]) for name in names}


def reduce(plan, seed, *, log=None, **kwargs):
    t = perf_counter()
    deck = samples(plan, seed, **kwargs)
    if log:
        log(
            "samples",
            {k: len(d) for k, d in deck.items()},
            round(perf_counter() - t, 3),
        )
    brief = {
        name: restrict(plan.model, plan.arms[name], lanes)
        for name, lanes in deck.items()
    }
    if log:
        log("allowed", brief, round(perf_counter() - t, 3))
    return brief
