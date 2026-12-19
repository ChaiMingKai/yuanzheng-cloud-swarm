"""Route several independently drawn camp campaigns through a common road pool.

Only live states from the current search enter this module. A population
member owns its calendar up through the last flight. All territory walks
beyond that instant are exchangeable; they are repriced on the receiving
board, reconnected and rescheduled. Nothing survives a new invocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from random import Random
from time import perf_counter

import networkx as nx

from solver.alternative.alternating import Grid
from solver.alternative.floating_supply import ration, repair
from solver.alternative.recombine import value
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def positions(state):
    return tuple(t.tile_id for t in state.s.teams)


def alternatives(options, *, maximum=9):
    """Avoid re-solving the same claim set with merely different supply roads."""
    seen = set()
    distinct = []
    for s, meta in options:
        source = getattr(s, "_post_airlift", None)
        if source is None:
            continue
        signature = (positions(source), frozenset(source.s.occupied_tiles))
        if signature in seen:
            continue
        seen.add(signature)
        distinct.append((s, meta))
        if len(distinct) >= maximum:
            break
    return distinct


def join(m, start, walk, old):
    """Reconnect a new origin to a donor, or leave an unneeded crew idle."""
    if start == walk[0]:
        return list(walk)
    if len(walk) == 1 or start == walk[-1]:
        return [start]
    if start in walk:
        return walk[walk.index(start) :]
    graph = m.G.subgraph(set(m.bfs_dist(start)) - set(m.portals))
    if start not in graph:
        return None
    price = {}
    for u in graph:
        prize = m.base_exp[u] / m.marginal_ev_cutoff - m.post_cost[u]
        price[u] = 8.0 if u in old else max(0.25, -prize)
    d, paths = nx.single_source_dijkstra(graph, start, weight=lambda a, b, e: price[b])
    options = []
    gap = 0
    for i, u in enumerate(walk[:30]):
        if u in d:
            options.append((d[u] + gap, i))
        if u not in old:
            gap += max(0.0, m.base_exp[u] / m.marginal_ev_cutoff - m.post_cost[u])
    if not options:
        return None
    _, i = min(options)
    return paths[walk[i]] + walk[i + 1 :]


def transfer(source, donor, reserve):
    """Match the two airborne crews by landing cell, independent of team ID."""
    received = {}
    occupied = source.s.occupied_tiles
    used = set()
    for t, start in enumerate(positions(source)):
        nodes = next(
            (p for u, p in donor.items() if p[0] == start and u not in used), None
        )
        if nodes is not None:
            who = next(u for u, p in donor.items() if p is nodes and u not in used)
            used.add(who)
            received[t] = list(nodes)
    unmatched = [t for t in donor if t not in used]
    if len(unmatched) > 1:
        return None
    for t, start in enumerate(positions(source)):
        if t not in received:
            own = reserve.get(t, [start])
            other = donor[unmatched[0]]
            patch = join(source.mm, start, other, occupied)
            received[t] = patch if patch is not None else list(own)
    return dict(sorted(received.items()))


def quality(source, walks):
    m = source.mm
    credit, _ = ration(m, source.s.occupied_tiles, walks)
    room = sweep_ap_room(source, walks)
    balance = remaining_food(source) + credit - projected_cost(source, walks)
    rating = value(source, walks) + credit
    penalty = (
        3.75 * sum(max(0, -v) for v in room.values()) + max(0, -balance - 245) * 0.016
    )
    return rating - penalty


@dataclass
class Member:
    ready: object
    meta: dict
    source: object
    grid: Grid
    reserve: dict
    peak: dict | None = None
    price: float = -1e15
    won: int = 0
    repaired: int = 0
    count: int = 0

    @classmethod
    def create(cls, ready, meta):
        source = ready._post_airlift
        if ready.lines[: len(source.lines)] != source.lines:
            raise ValueError("Airlift and supply roads must share this live history")
        reserve = realized_trails(source, ready)
        if not reserve or source.s.teleport_scrolls:
            raise ValueError("Population requires a completed flight campaign")
        return cls(ready, meta, source, Grid(source), reserve)

    def assess(self, paths):
        score = quality(self.source, paths)
        if score > self.price + 0.001:
            self.peak = paths
            self.price = score
        return score


def clip_transfers(source, walks):
    """Drop terminal jumps before exchanging physical paths on the same board."""
    if not walks:
        return None
    result = {}
    for t, p in walks.items():
        stop = next(
            (j for j, v in enumerate(p[1:], 1) if v in source.mm.portals), len(p)
        )
        result[t] = p[:stop]
    return result


def legal_walks(source, walks):
    if not walks:
        return False
    m = source.mm
    return all(
        p
        and p[0] == source.s.team(t).tile_id
        and all(v in m.G[u] and v not in m.portals for u, v in pairwise(p))
        for t, p in walks.items()
    )


def sweep(proposals, *, seed, toll, seconds, log):
    from solver.alternative.alternating import sweep as weave

    clock = perf_counter()
    live = alternatives(proposals)
    if not live:
        raise ValueError("Use a layout with a post-airlift supply stage")
    log("population campaigns", len(proposals), len(live))
    root, top_meta = live[0]
    champion, first = weave(
        root, seed=seed, toll=toll, seconds=max(160, min(seconds * 0.28, 325)), log=log
    )
    people = [Member.create(s, config) for s, config in live]
    exact = clip_transfers(
        people[0].source, realized_trails(people[0].source, champion)
    )
    if not legal_walks(people[0].source, exact):
        return champion, top_meta | {"rerouted": first}
    rng = Random(1031 + seed)
    winner = 0
    history = []
    duplicates = set()
    for k, participant in enumerate(people):
        start = transfer(participant.source, exact, participant.reserve)
        if legal_walks(participant.source, start):
            participant.assess(start)
        log(
            "branch",
            k,
            positions(participant.source),
            participant.source.s.day,
            participant.source.total_otm,
            round(participant.price, 2),
        )
    for k in range(540):
        if perf_counter() >= clock + seconds - 6:
            break
        n = len(people)
        if k < 2 * n:
            role = k % n
        elif k % 5 == 4:
            role = winner
        elif k % 5 == 1:
            role = rng.randrange(n)
        else:
            role = max(
                range(n),
                key=lambda t: (
                    (people[t].won + 1) / (people[t].count + 1) + 0.22 * rng.random()
                ),
            )
        agent = people[role]
        donor = winner if k < 2 * n or k % 3 else rng.randrange(n)
        working = agent.peak
        if (working is None or k % 4 in (0, 3)) and people[donor].peak is not None:
            update = transfer(agent.source, people[donor].peak, agent.reserve)
            if legal_walks(agent.source, update):
                working = update
        agent.count += 1
        if working is None:
            continue
        started = perf_counter()
        before = agent.price
        stages = []
        length = 5 if k < n else (2, 4, 3, 5)[k % 4]
        source = agent.source
        for j in range(length):
            if perf_counter() >= clock + seconds - 6:
                break
            heat = (3.1, 6.6, 4.4, 1.1, 0.32)[5 - length + j]
            if j == 0 and k % 4 in (0, 3):
                heat = 5.4
            try:
                update, stat = agent.grid.optimize(
                    working,
                    rng.randrange(1 << 30),
                    iterations=80400,
                    heat=heat,
                    reuse=0.135 if j < length - 2 else 0.04,
                    reserve=-rng.choice([40, 92, 180, 270, 308]),
                    vouchers=True,
                )
            except ValueError as err:
                stages.append({"failed": str(err)})
                break
            current = agent.assess(update)
            stages.append(
                (round(current, 2), stat["slack"], stat["saved"], stat["legal"])
            )
            working = update if current > agent.price - 32 or j == 0 else agent.peak
        sample = {
            "cycle": k,
            "receiver": role,
            "donor": donor,
            "stages": stages,
            "gain": round(agent.price - before, 2),
            "winner": winner,
        }
        if agent.peak is not None:
            key = role, tuple(tuple(p) for p in agent.peak.values())
            if key not in duplicates and (
                agent.price > before + 0.01 or k < 2 * n or k % 3 == 0
            ):
                duplicates.add(key)
                agent.repaired += 1
                closed, stats = repair(source, agent.peak, seed + 811 * k, seconds=3.55)
                sample["calendar"] = stats
                if closed is not None and (closed.pure_exp(), -closed.total_otm) > (
                    champion.pure_exp(),
                    -champion.total_otm,
                ):
                    champion = closed
                    winner = role
                    top_meta = agent.meta
                    sample["improved"] = True
                    agent.won += 1
                    if hasattr(log, "offer"):
                        log.offer(champion, "population")
                    replay = clip_transfers(source, realized_trails(source, champion))
                    if legal_walks(source, replay):
                        agent.assess(replay)
        sample["seconds"] = round(perf_counter() - started, 3)
        history.append(sample)
        if k % 7 == 0 or "calendar" in sample:
            log("population", k, sample)
    first.update(
        score=champion.pure_exp(),
        cycles=history,
        champion=winner,
        population=[
            {
                "launch": p.source.s.day,
                "otm": p.source.total_otm,
                "turns": p.count,
                "validated": p.repaired,
                "gains": p.won,
            }
            for p in people
        ],
        seconds=round(perf_counter() - clock, 3),
    )
    return champion, top_meta | {"rerouted": first}
