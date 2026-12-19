"""Rebuild the first day of a generated trunk with two team unlocks."""
from solver.core.model import SimSession
from solver.opening.steiner_milp import _day1_unlock_amounts


def frontier_relay(mm, trunk, *, first_purchase=None, defer_trade=False):
    """Return a live day-two state and number of completed trunk targets.

    The trunk excludes the spawn. Pay for T1 while T0 is standing on the
    frontier, then for T2 when T1 runs out of actions or trade points.
    With defer_trade enabled, a merchant may be reached before rollover
    and traded in place by T2 after the following patrol. Use only on maps
    where the team can remain on that tile overnight. No portal hops here.
    """
    first, second = _day1_unlock_amounts(mm)
    if mm.purchase_exp < second or mm.playable_days < 2:
        return None
    s = SimSession(mm)
    i = 0
    for team in range(2):
        while i < len(trunk):
            u = trunk[i]
            pos = s.s.team(team).tile_id
            if u in s.s.occupied_tiles or (u != pos and u not in mm.G[pos]):
                return None
            if not s.move_and_resolve(team, u, wait_days_if_needed=False):
                break
            i += 1
        if i == len(trunk):
            return None
        target = trunk[i]
        if team == 0:
            amount = first_purchase
            if amount is None:
                amount = ((first - s.s.exp + 99) // 100) * 100
            if not first <= s.s.exp + amount < second:
                return None
        else:
            amount = mm.purchase_exp - s.purchased
        if amount <= 0 or amount % 100 or not s.step_onto_frontier(team, target):
            return None
        s.buy_level(team, amount)
        if not s.s.team(team + 1).unlocked:
            return None
    done = s.move_and_resolve(2, target, wait_days_if_needed=False)
    if not done and not (defer_trade and target in mm.merchants):
        return None
    s.end_day()
    if not done and not s.move_and_resolve(2, target, wait_days_if_needed=False):
        return None
    return s, i + 1
