"""Primitive transitions for solver-generated action streams."""
from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import apply_buy_level


def apply_record(eng, state, act):
    kind = act["kind"]
    team = act.get("team_id")
    if kind == "BUY_LEVEL":
        return apply_buy_level(eng, state, team, act["amount"]), None
    if kind == "PATROL" and eng.patrol_offer(state) is None:
        raise ValueError("Patrol unavailable")
    family = MovementFamily[act["family"]] if act.get("family") else None
    if kind == "SCROLL_TELEPORT" and family is None:
        family = MovementFamily.FLYING_RAIJIN
    action = Action(ActionKind[kind], team_id=team, target_tile_id=act.get("target_tile_id"),
                    amount=act.get("amount"), family=family)
    result = eng.apply(state, action, allow_gaps=False)
    return result.state, result


def can_take_trial(eng, state, actor, tile):
    return (tile.type != 203 or not tile.buff_id or
            len(state.team(actor).buff_ids) < eng.data.buffs["max_buffs_per_team"])
