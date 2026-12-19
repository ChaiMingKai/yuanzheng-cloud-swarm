"""Two charged itineraries in one joint road construction problem."""

from __future__ import annotations

from solver.macro.dual_merit import TwoCarriers, enumerate_duties


def ranked_pairs(board, parts):
    """Enumerate legal refund timing, charge counts and the last jump owner."""
    tours = board.merit
    m = board.m
    goals = set(tours.keys) - {tours.root}
    refunds = goals & set(m.scroll_bosses)
    links = {u: m.bfs_dist(u) for u in tours.keys}
    caps = tours.charges, board.s.team_wm_remaining(tours.active)
    last = tours.tours[0][-1]
    choices = []
    for transfer in [False, True]:
        if "deliver" in parts and not transfer:
            continue
        if "collect" in parts and transfer:
            continue
        for flow in enumerate_duties(
            tours.root, goals, refunds, caps, links, transfer=transfer, margin=10
        ):
            if flow.final == last:
                choices.append(flow)
    if not choices:
        return []
    best = min(r.moves for r in choices)
    return [
        q for q in sorted(choices) if q.moves <= best + (6 if "longer" in parts else 1)
    ]


def resolve(duty, harvest, known, price):
    """Split fresh claims in the same temporal order used in the constraints."""
    owned = set(known)
    rows = iter(harvest)

    def consume(chain, limit):
        claims = []
        paths = []
        owned.add(chain[0])
        for prize in chain[1:]:
            path = next(rows)
            paths.append(tuple(path))
            for cell in path:
                if cell not in owned:
                    claims.append(cell)
                    owned.add(cell)
            claims.append(prize)
            owned.add(prize)
        if len(claims) != len(chain) - 1 + limit:
            raise ValueError("Individual tower charge counts differ from construction")
        return (0.0, tuple(claims), (), tuple(paths))

    left = consume(duty.first, duty.bridge_a)
    right = consume(duty.second, duty.bridge_b)
    if next(rows, None) is not None:
        raise ValueError("Unknown reward segment")
    return price, duty, left, right


def execute(roads, live, offer):
    # The dual actor executor only requires the start station and carrier id.
    return TwoCarriers.execute(roads.merit, live, offer)
