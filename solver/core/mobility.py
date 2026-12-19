"""Actor-local movement predicates shared by cost and execution paths."""
from rules_engine import MovementFamily
from rules_engine.movement import REUSABLE_OCCUPIED_TILE_TYPES


def can_land(mm, occupied, target):
    return target in mm.G and (target not in occupied or
                               mm.d.tiles[target].type in REUSABLE_OCCUPIED_TILE_TYPES)


def flight_targets(eng, state, actor):
    if (not state.teleport_scrolls or actor not in state.unlocked_team_ids
            or eng.season_over(state) or state.team(actor).tile_id not in state.occupied_tiles):
        return set()
    return eng.flying_targets(state, actor)


def walking_family(mm, occupied, src, dst):
    if src in occupied and dst not in occupied and dst in mm.G[src]:
        return MovementFamily.CONTINUOUS_EXPANSION
    return MovementFamily.OWN_TERRITORY_MOVE
