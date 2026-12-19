"""Route some badge bosses to paving crews, conserving the start scroll."""

from __future__ import annotations

from solver.opening.joint_plan import WalkBid, dispatch, merit_exits, priced_tree
from solver.opening.junction import _trails


def split_bids(m, seed, rounds):
    if not 0 < len(m.badge_bosses) <= 6 or not m.badge_set - set(m.badge_bosses):
        return
    for r in range(rounds):
        for tower, _ in m.wm_towers:
            d = m.bfs_dist(tower, True)
            remote = sorted(m.badge_bosses, key=lambda u: -d[u])
            others = sorted(m.badge_set - set(remote), key=lambda u: -d[u])
            for j, terminal in enumerate((remote[r % len(remote)], others[r % len(others)])):
                for left in range(2):
                    remaining = [u for u in remote if u != remote[(r + left) % len(remote)]]
                    if left:
                        remaining.reverse()
                    yield WalkBid(
                        tower,
                        terminal,
                        tuple(remaining),
                        0,
                        repeat=(1.0, 1.6, 0.8)[r % 3],
                        reserve=0.0,
                        camps=12.0,
                        noise=r % 3,
                        seed=seed + r,
                    )


def _send_pairs(m, walks, omit):
    """Insert immediately beside an anchor, so pavers do not revisit it later."""
    paths = [list(p) for p in walks]
    for u in omit:
        candidates = []
        for i, p in enumerate(paths):
            for j, v in enumerate(p):
                if v in m.G[u]:
                    revisit = j + 1 < len(p) and p[j + 1] not in m.G[u]
                    candidates.append((int(revisit), len(p), i, j))
        if not candidates:
            return
        _, _, i, j = min(candidates)
        paths[i].insert(j + 1, u)
    return paths


def split_openings(blank, bid, *, keep=2):
    """Compare en-route boss captures with mass carrier retrieval."""
    m = blank.mm
    option = priced_tree(m, bid)
    if not option:
        return
    tree, anchors, price = option
    tips = anchors[bid.tower], anchors[bid.terminal]
    if tips[0] == tips[1]:
        return
    pairs = list(_trails(tree, m.start_tile, tips))

    def rank(pair):
        a, b = map(set, pair)
        return max(len(a - b), len(b - a)) + 0.05 * abs(len(a) - len(b))

    omit = sorted(set(m.badge_bosses) - set(bid.bosses))
    for j, pair in enumerate(sorted(pairs, key=rank)[:keep]):
        paths = _send_pairs(m, pair, omit)
        if not paths:
            continue
        for front in (0, 1):
            result = dispatch(blank, paths, front=front, hold=0, jump=False, spawn_early=j % 2 == 1)
            if not result:
                continue
            s, tid = result
            for b, info in merit_exits(s, tid, bid.tower, keep=2):
                yield b, dict(**info, front=front, price=price, tree=len(tree), crew=tid, omit=omit)
