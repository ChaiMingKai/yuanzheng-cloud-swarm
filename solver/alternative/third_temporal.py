"""Pair early road revisions with late purchases, preserving daily resources."""

from collections import defaultdict

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import apply_buy_level, parse_txt_route_actions
from solver.core.model import SimSession
from solver.core.named_moves import use_named_moves
from solver.alternative.paid import Patch, apply_changes, choose, generate
from solver.alternative.recombine import materialize
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def prefix(m, lines, collect=False):
    """Replay a proposed prefix from day one. Record editable ordinary moves."""
    b = use_named_moves(SimSession(m))
    b.lines = lines.copy()
    moves = defaultdict(list)
    cursor = iter(parse_txt_route_actions(lines))
    for i, text in enumerate(lines):
        if text.startswith("Day") or not text:
            continue
        a = next(cursor)
        kind, t, u = a["kind"], a["team_id"], a["target_tile_id"]
        if kind == "BUY_LEVEL":
            b.s = apply_buy_level(b.eng, b.s, t, a["amount"])
            b.purchased += a["amount"]
            continue
        if u is not None and b.s.current_team_id != t:
            b.s = b.eng.apply(b.s, Action(ActionKind.SELECT_TEAM, team_id=t)).state
        action = Action(ActionKind[kind], team_id=t, target_tile_id=u,
                        amount=a["amount"],
                        family=MovementFamily[a["family"]] if a["family"] else None)
        result = b.eng.apply(b.s, action, allow_gaps=False)
        if kind == "MOVE":
            extra = result.food_spent - (0 if u in b.s.occupied_tiles
                                          else b.eng.move_food_cost(b.s, u))
            b.total_otm += extra
            if collect:
                editable = (i+1 < len(lines) and lines[i+1] == f"OCCUPY T{t} {u}"
                            and b.eng.has_bagua(b.s) and not b.s.team(t).strategic_buffs
                            and m.d.tiles[u].type == 201 and u not in m.badge_set
                            and u not in b.s.occupied_tiles)
                moves[t].append((i, b.s.team(t).tile_id, u, extra, editable))
        elif kind in ("TELEPORT", "SCROLL_TELEPORT"):
            if collect:
                moves[t].append((i, None, None, 0, False))
        elif kind in ("TRAIN", "TRADE", "OCCUPY"):
            if b.team_has_supply(t):
                b.supply_saved += m.supply_save[u]
            if result.breakdown:
                b.wm_gained += result.breakdown.war_merit_bonus_exp
            if u in m.camps:
                b.camp_food_gained += result.state.food - b.s.food + result.food_spent
            if not b.eng.has_bagua(b.s) and b.eng.has_bagua(result.state):
                b.bagua_day = b.s.day
        elif kind == "PATROL":
            b.patrolled_today = True
        elif kind == "END_DAY":
            b.patrolled_today = False
        b.s = result.state
    return b, moves


def roads(m, moves, blocked, offset):
    """Reconnect windows up to four captures, allowing interleaved teams.

    Never move a capture earlier in the calendar. Each replacement consumes
    at most the number of original slots and the next anchor stays fixed.
    """
    plans = []
    for t, steps in moves.items():
        for s, (i, src, _, _, allowed) in enumerate(steps[:-1]):
            if not allowed:
                continue
            old, indices = [], []
            paid = xp = 0
            fringe = [()]
            alternatives = [()]
            for end in range(s, min(s+4, len(steps)-1)):
                idx, _, a, step, ok = steps[end]
                j, prev, dest, next_toll, _ = steps[end+1]
                if not ok or prev != a or dest in m.portals:
                    break
                old.append(a)
                indices.append(idx)
                paid += m.post_cost[a]+step
                xp += m.base_exp[a]
                fringe = [p+(v,) for p in fringe for v in m.G[p[-1] if p else src]
                          if v not in blocked and v not in p and m.d.tiles[v].type == 201]
                alternatives.extend(fringe)
                for piece in alternatives:
                    if dest not in m.G[piece[-1] if piece else src]:
                        continue
                    cost = sum(m.post_cost[v] for v in piece)-paid-next_toll
                    gain = sum(m.base_exp[v] for v in piece)-xp
                    if cost > 0 or gain-cost*m.marginal_ev_cutoff < -4.5:
                        continue
                    if gain == 0 and cost == 0:
                        continue
                    # Store the original action line with the replacement.
                    # The following sweep uses positions in a separate range.
                    rewrites = tuple(zip(indices, piece+(None,)*(len(old)-len(piece))))
                    plans.append(Patch(t, offset+i, offset+j+1, rewrites, cost, gain,
                                       len(piece)-len(old), tuple(old)+piece))
    return plans


def edited(lines, picks, offset):
    result = lines.copy()
    for p in picks:
        j = p.stop-offset-1
        for i, v in p.inner:
            if v is None:
                result[i] = result[i+1] = ""
            else:
                result[i] = f"MOVE T{p.team} {v} CONTINUOUS_EXPANSION"
                result[i+1] = f"OCCUPY T{p.team} {v}"
        if (result[j].endswith("OWN_TERRITORY_MOVE") and j+1 < len(result)
                and result[j+1].startswith(("OCCUPY ", "TRADE ", "TRAIN "))):
            result[j] = result[j].replace("OWN_TERRITORY_MOVE", "CONTINUOUS_EXPANSION")
    return [v for v in result if v]


def rebudget(base, initial, seed, log):
    paths = realized_trails(base, initial)
    if not paths:
        return initial, []
    _, moves = prefix(base.mm, base.lines, collect=True)
    offset = max(map(len, paths.values()))+1
    early = roads(base.mm, moves, initial.s.occupied_tiles, offset)
    late = generate(base, paths, radius=24, depth=8, flip=True)
    supply = remaining_food(base)-projected_cost(base, paths)
    ap = sweep_ap_room(base, paths)
    winner, records = initial, []
    tried = set()
    for mode in ("all", "direct", "neutral"):
        pool = [p for p in early if mode == "all" or (mode == "direct" and p.ap < 0)
                or (mode == "neutral" and p.exp == 0)]
        if not pool:
            continue
        selected = choose(pool + late, supply, ap, 3.)
        head = [p for p in selected if p.start >= offset]
        tail = [p for p in selected if p.start < offset]
        key = frozenset(selected)
        if not head or key in tried:
            continue
        tried.add(key)
        event = dict(mode=mode, offered=len(pool), early=len(head), late=len(tail))
        records.append(event)
        try:
            b, _ = prefix(base.mm, edited(base.lines, head, offset))
        except ValueError as err:
            event["rejected"] = str(err)
            log("prefix rejected", event)
            continue
        event["new_food"] = b.s.food-base.s.food
        try:
            trial, status = materialize(b, apply_changes(paths, tail), seed)
        except ValueError as err:
            event["rejected"] = str(err)
            log("sweep rejected", event)
            continue
        event.update(score=trial.pure_exp(), remaining=status["remaining_steps"])
        log("temporal", event)
        if (trial.pure_exp(), -trial.total_otm) > (winner.pure_exp(), -winner.total_otm):
            winner = trial
    log("temporal offers", len(early), len(late))
    return winner, records
