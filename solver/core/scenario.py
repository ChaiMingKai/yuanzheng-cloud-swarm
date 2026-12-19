"""Picklable, complete search inputs for replay and worker construction."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Scenario:
    season_id: int
    purchase_exp: int
    start_grid_override: int | None = None
    starting_food: int | None = None
    playable_days: int | None = None
    tower_overrides: tuple[tuple[int, str], ...] = ()

    @classmethod
    def from_map(cls, mm):
        return cls(mm.season_id, mm.purchase_exp, mm.start_tile, mm.s0.food,
                   mm.playable_days, tuple(sorted((mm.tower_buff_override or {}).items())))

    def options(self):
        return dict(start_grid_override=self.start_grid_override, starting_food=self.starting_food,
                    playable_days=self.playable_days, tower_buff_override=dict(self.tower_overrides) or None)

    def model(self):
        from .model import MapModel
        return MapModel(self.season_id, self.purchase_exp, **self.options())


def add_options(parser):
    parser.add_argument("--start-grid", "--start-grid-override", dest="start_grid_override", type=int)
    parser.add_argument("--starting-food", type=int)
    parser.add_argument("--playable-days", type=int)
    parser.add_argument("--tower-buff-override", type=lambda s: {int(k): v for k, v in json.loads(s).items()},
                        help="JSON object mapping tower tile IDs to engine buff names")


def options(args):
    return {k: getattr(args, k, None) for k in
            ("start_grid_override", "starting_food", "playable_days", "tower_buff_override")}
