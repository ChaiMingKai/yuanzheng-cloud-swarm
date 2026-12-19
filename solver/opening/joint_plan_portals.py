"""Explore distinct entrances, exits and team birth positions together."""

from __future__ import annotations

from itertools import pairwise, permutations

from solver.opening.joint_plan import WalkBid, openings


def portal_bids(m, seed, rounds):
    dist = m.bfs_dist(m.start_tile)
    gates = sorted((dist[u], u) for u in m.portals if u in dist)
    if not gates or not 0 < len(m.badge_bosses) <= 6:
        return
    near = [u for d, u in gates if d <= gates[0][0] + 10]
    for j in range(rounds):
        for entry in near:
            exclude = tuple(u for u in near if u != entry)
            exit_tile = m.portals[entry]
            far = m.bfs_dist(exit_tile)
            direct = m.bfs_dist(entry)
            swifts = [(dist.get(u, 999) + m.bfs_dist(u).get(entry, 999), u) for u, _ in m.swift_towers]
            swift = min(swifts)[1] if swifts and j % 3 == 1 else None
            for tower, _ in m.wm_towers:
                endpoints = sorted(m.badge_set & far.keys(), key=lambda u: (-far[u], u))
                if not endpoints:
                    continue
                rest = sorted(
                    m.badge_set & direct.keys(),
                    key=lambda u: m.bfs_dist(tower, True).get(u, 0),
                    reverse=True,
                )
                opts = endpoints[:1] + rest[:1] if j == 0 else endpoints[:2]
                for goal in opts:
                    best = min(
                        permutations(m.badge_bosses),
                        key=lambda p: sum(m.bfs_dist(a, True).get(b, 999) for a, b in pairwise(p)),
                    )
                    yield WalkBid(
                        tower,
                        goal,
                        best,
                        0,
                        repeat=(1.0, 0.9, 1.65)[j % 3],
                        reserve=(1.0, 2.0, 0.0)[j % 3],
                        camps=(12.0, 9.0, 8.0)[j % 3],
                        noise=j % 3,
                        swift=swift,
                        seed=seed + j,
                        blocked_portals=exclude,
                    )


def portal_openings(blank, bid, *, keep=2):
    yield from openings(blank, bid, keep=keep)
