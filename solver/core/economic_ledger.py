"""In-memory food and experience accounts for a live, generated campaign."""

from __future__ import annotations

from fractions import Fraction


def rate(m):
    """Return marginal EXP/food as a reduced integer pair."""
    p = Fraction(m.marginal_ev_cutoff).limit_denominator(10**6)
    if p <= 0:
        raise ValueError("A positive marginal price is required")
    return p.numerator, p.denominator


def prices(m):
    """Signed surplus in integer units. Occupied start cells have no prize."""
    exp, food = rate(m)
    return {u: food * m.base_exp[u] - exp * m.post_cost[u] for u in m.G}


def snapshot(session):
    """Reconcile a prefix, including any unresolved frontier move.

    R is the cost of low-value claims plus all still-unclaimed surplus.
    It is a terminal loss only on a closed campaign. During search, replace
    the unclaimed part by an estimate of the remaining access loss.
    """
    m = session.mm
    eng = m.eng
    unit, weight = rate(m)
    old = set(m.s0.occupied_tiles)
    reached = set(old)
    theme = m.d.medals["themes"]["1"]
    badges = set(m.s0.collected_badges)
    required = set(theme["badge_ids"])
    pre = not eng.has_bagua(m.s0)
    fresh = gates = hops = flights = waivers = 0
    challenge = move_tax = challenge_tax = pre_moves = pre_claims = 0
    base_move = eng._bagua_move_unocc
    premium = eng._move_unoccupied - base_move
    for line in session.lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        kind = fields[0]
        if kind not in (
            "MOVE",
            "SCROLL_TELEPORT",
            "TELEPORT",
            "TRAIN",
            "TRADE",
            "OCCUPY",
        ):
            continue
        u = int(fields[2])
        if kind == "MOVE":
            if u not in reached:
                fresh += 1
                gates += int(u in m.portals)
                if pre:
                    move_tax += premium
                    pre_moves += 1
        elif kind == "TELEPORT":
            hops += 1
            policy = eng.policy.fixed_teleport
            if policy.activates_near_endpoint_as_occupied:
                reached.add(m.portals[u])
            if policy.activates_remote_endpoint_as_occupied:
                reached.add(u)
        elif kind == "SCROLL_TELEPORT":
            flights += 1
            waivers += int(u not in reached)
        elif u not in reached:
            reached.add(u)
            challenge += m.post_cost[u] - base_move
            if pre:
                pre_claims += 1
                challenge_tax += m.pre_tax[u] - premium
                badges.add(m.d.tiles[u].badge_id)
                pre = len(required & badges) < theme["badge_count"]

    if reached != set(session.s.occupied_tiles):
        raise ValueError("Live first claims disagree with the generated action log")
    new = reached - old
    signed = prices(m)
    normal = new - set(m.camps) - set(m.portals)
    low = sum(max(0, -signed[u]) for u in normal)
    missed = sum(max(0, signed[u]) for u in signed.keys() - reached)
    shops = set(m.merchants) - reached
    # A portal pair needs one paid entrance. A scroll can waive that too.
    access = low + gates * base_move * unit
    tax = move_tax + challenge_tax
    income = m.s0.food + session.rollover_food
    spent = fresh * base_move + challenge + tax + session.total_otm
    cash = income + session.camp_food_gained + session.supply_saved - spent
    base = session.pure_exp() - session.wm_gained - session.s.weekly_claimed_total
    return {
        "day": session.s.day,
        "exp": session.pure_exp(),
        "base": base,
        "weekly": session.s.weekly_claimed_total,
        "merit": session.wm_gained,
        "food": session.s.food,
        "rollover": session.rollover_food,
        "camp": session.camp_food_gained,
        "supply": session.supply_saved,
        "otm": session.total_otm,
        "tax": tax,
        "move_tax": move_tax,
        "challenge_tax": challenge_tax,
        "pre_moves": pre_moves,
        "pre_claims": pre_claims,
        "gate_entries": gates,
        "hops": hops,
        "flights": flights,
        "movement_credit": waivers * base_move,
        "merchants": len(m.merchants) - len(shops),
        "merchant_missing": sum(max(0, signed[u]) for u in shops) / unit,
        "low": low / unit,
        "missed": missed / unit,
        "access": access / unit,
        "residual": (access + missed) / unit,
        "residual_units": access + missed,
        "unit": unit,
        "exp_weight": weight,
        "food_error": cash - session.s.food,
        "exp_error": base - sum(m.base_exp[u] for u in normal),
    }


def delta(before, after):
    return {k: after[k] - before[k] for k in before if k not in ("unit", "exp_weight")}


def terminal_value(row):
    """Maximize actual EXP. At equal scores preserve liquidity for further repair."""
    return row["exp"], row["food"], -row["otm"]


def access_relaxation(m, mandatory=(), occupied=None, *, rounds=35):
    """Checked connected-access bound in scaled units for a *remaining* map.

    A large prize forces each mandatory cell in every integer optimum. It
    exceeds the cost of taking the entire connected board. The root remains
    the live occupied set, even when it contains several components.
    """
    from solver.core.access_bound import access_lower_bound
    from solver.opening.paired_lines import Atlas

    atlas = Atlas(m)
    graph = atlas.graph
    owned = {
        atlas.rep[u] for u in (m.s0.occupied_tiles if occupied is None else occupied)
    }
    required = {atlas.rep[u] for u in mandatory}
    value = prices(m)
    toll = {v: 0 if v in m.camps else max(0, -value[v]) for v in graph}
    force = 1 + sum(toll.values())
    reward = {v: max(0, value[v]) + force * int(v in required) for v in graph}
    return access_lower_bound(graph.adj, owned, toll, reward, rounds=rounds)
