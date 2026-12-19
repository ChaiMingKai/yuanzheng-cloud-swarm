"""Deterministic Expedition rules engine, reconciled with the v14 rule state.

API: `initial_state`, `legal_actions`, `apply`, `end_day`, `get_tile`,
`get_tile_info`.  No search, no optimisation.

Rule philosophy (unchanged, and now the more important half):

    KNOWN rules are computed exactly.
    UNKNOWN rules are reported as UNKNOWN and are never defaulted.

Where a transition depends on a value the sources do not close, the action is
still *listed* by `legal_actions` but carries a `RuleGap` naming the canonical
unknown id.  `apply` raises `RuleNotResolved` unless the caller passes
`allow_gaps=True`, in which case the affected quantity is left unchanged and
the gap is returned in the result.  Nothing is silently defaulted.

What v13 moved out of this file, and what v14 then closed
---------------------------------------------------------
v13 (section 36) injected three rules the engine used to decide on its own:

* **movement** -- `rules_engine.movement.MovementModel`.  The engine does not
  know whether occupied ground is walkable; it asks the model for offers and
  prices exactly what the offer says.
* **迅疾 at raw Action 0** -- `policy.SwiftZeroPolicy`.  Live-confirmed.
* **fixed-teleport first activation** -- `policy.FixedTeleportPolicy`.  Live-confirmed.

v14 (section 37) then closed two of the questions those seams were built for,
and closing them touched nothing here:

* **own-territory movement is real** -- the in-game rule text prices it and a
  live dialog confirms it, so `OWN_TERRITORY_MOVE` went from hypothesis to
  CLOSED by editing one provider.
* **跳过战斗 is a battle-presentation mode** -- a combat-power-gated client
  preference sending a request identical to a normal challenge.  It is modelled
  on OCCUPY via `skip_battle_available`, changes no delta, and is NOT movement.

2026-11-27 live-server verification:

* **cross-unoccupied `GRID_JUMP` (跳格子) is 100% disproved and removed.**
  12 zero-cost live server queries on S25 (Map 29) confirmed that walking
  strictly routes over owned territory (`OWN_TERRITORY_MOVE`, `NinkaiEnseiMapPath`
  A* over `grid_bitset`).
* **the weekly 500** is an atomic-item multiset under a policy envelope --
  `POLICY_GUARANTEED` (the demonstrated 100/100/100/200) or
  `POLICY_OPTIMISTIC_100`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .data import ExpeditionData, Tile, load_data
from .events import (DAILY_EVENT_ORDER, SEASON_END_EVENT_ORDER, DayPhase, EventKind,
                     EventLog)
from .movement import (Legality, MovementContext, MovementFamily, MovementModel,
                       MovementOffer, clear_reachable_cache, default_movement_model,
                       derive_activated_teleport_groups)
from .policy import (BuffAcquisitionOrder, RulePolicy, SwiftZeroPolicy,
                     TradeReleveling)
from .state import Action, ActionKind, GameState, StrategicBuff, TeamState
from .topology import MovementGraph
from .weekly import (CANONICAL_PLAN, WEEKLY_EXP_CAP, WeeklyCalendar, WeeklyRewardPlan,
                     claim_item, distinct_claimable)

DAILY_RESET_HOUR = 5
SEASON_DAYS = 90

#: 征服积分, item 20600001 (canonical/economy.json).  Named so the patrol reward
#: pools can be split into "the currency this model tracks" and "everything else
#: they pay", without either half being decided by a bare literal.
CONQUEST_POINT_ITEM = 20600001

SWIFT = "迅疾"
SUPPLY = "兵粮"
WAR_MERIT = "战勋"


class RuleNotResolved(RuntimeError):
    """Raised when an action depends on a value no source closes."""


class SeasonOver(RuntimeError):
    """Raised when something tries to act after the season's last day.

    V36. Season day 90 is the final playable day; the 05:00 that follows it
    closes the season rather than opening day 91. A state past that boundary
    has no legal action and no further rollover, and asking for one is a defect
    in the caller, not a state to be defaulted through.
    """


@dataclass(frozen=True)
class RuleGap:
    unknown_id: str
    quantity: str
    reason: str

    def __str__(self) -> str:
        return f"{self.quantity}: unresolved ({self.unknown_id}) - {self.reason}"


@dataclass
class CostBreakdown:
    """Every term the simulator must be able to show for one action."""
    base_move: int = 0
    base_challenge: int = 0
    bagua_discount: float = 0.0
    supply_discount: float = 0.0
    final_move: int = 0
    final_challenge: int = 0
    action_cost: int = 0
    action_waived_by_swift: bool = False
    base_exp: int = 0
    war_merit_bonus_exp: int = 0
    final_exp: int = 0
    strategic_buff_counts_used: int = 0
    move_steps: int = 0
    move_path: list[int] = field(default_factory=list)
    #: which movement family produced this cost, when one did.  v13 36.D: the
    #: simulator and the Solver must both be able to see WHICH interpretation a
    #: number came from, never just the number.
    movement_family: MovementFamily | None = None
    movement_confidence: str = ""
    #: v16: does this repositioning change ONLY Food and position?  Copied from
    #: `MovementOffer.pure_reposition` rather than re-derived, so the Solver's
    #: cross-family move deduplication reads the offer's own answer instead of
    #: guessing from the family name.
    pure_reposition: bool = False
    gaps: list[RuleGap] = field(default_factory=list)

    @property
    def final_food(self) -> int:
        return self.final_move + self.final_challenge


@dataclass
class LegalAction:
    action: Action
    food_cost: int | None
    action_cost: int | None
    gaps: list[RuleGap] = field(default_factory=list)
    note: str = ""
    breakdown: CostBreakdown | None = None

    @property
    def fully_resolved(self) -> bool:
        return not self.gaps


@dataclass
class ApplyResult:
    state: GameState
    action: Action
    food_spent: int
    actions_spent: int
    exp_gained: int
    gaps: list[RuleGap] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    breakdown: CostBreakdown | None = None
    #: ordered 05:00 events, populated by `end_day` (v13 task 2)
    day_events: EventLog | None = None


class RulesEngine:
    """Canonical-data driven, deterministic, free of hidden global state."""

    def __init__(self, data: ExpeditionData | None = None, *,
                 policy: RulePolicy | None = None,
                 movement_model: MovementModel | None = None,
                 weekly_plan: WeeklyRewardPlan | None = None,
                 calendar: WeeklyCalendar | None = None,
                 track_trial_buffs: bool = True):
        # Combat-only loadouts have no input to the resource ledger. Full state
        # simulation requires resolving replacement at the six-buff cap.
        self.track_trial_buffs = track_trial_buffs
        self.data = data or load_data()
        self.policy = policy or RulePolicy()
        # v16: built once, shared by every movement context. The map is static,
        # so components and shortest paths never depend on the state -- only on
        # which tiles are walkable and how hex adjacency joins them.
        self.movement_graph = MovementGraph.from_data(self.data)
        self.movement_model = movement_model or default_movement_model(
            fixed_teleport=self.policy.fixed_teleport)
        # v15: the weekly pool is a POLICY ENVELOPE over atomic reward items.
        # The default is POLICY_GUARANTEED -- the directly demonstrated
        # 100/100/100/200 set. A run may name POLICY_OPTIMISTIC_100 instead to
        # bound how much claim granularity could be worth.
        self.weekly_plan = weekly_plan or CANONICAL_PLAN
        self.calendar = calendar or WeeklyCalendar(
            first_day_weekday=_weekday(self.data.season["begin_time_local"]))
        mv = self.data.movement_rules["move_food_cost"]
        self._move_unoccupied = mv["to_unoccupied_tile"]["value"]
        self._move_occupied = mv["per_step_over_occupied_tile"]["value"]
        mods = self.data.movement_rules["cost_modifiers"]
        self._bagua_challenge = mods["bagua_badge_set_challenge"]
        self._supply_challenge = mods["supply_binliang_challenge"]
        bagua = mv["with_bagua_badge_set"]
        self._bagua_move_unocc = bagua["to_unoccupied_tile"]
        self._bagua_move_occ = bagua["per_step_over_occupied_tile"]
        self._battle_cost = {
            int(k): v for k, v in
            self.data.tile_types["types"]["201"]["occupy_food_cost"]["by_level"].items()
        }
        self._sb = self.data.strategic_buffs
        self._v10 = self.data.v10
        self._war_merit_percent = self._sb["v12_war_merit_scope"]["value_percent"]
        #: V36: the season's last playable day, read from canonical data rather
        #: than from the module constant, so a differently-dated season closes
        #: on its own boundary.
        self.season_days = int(self.data.season["duration_days"])

    # ------------------------------------------------------------ queries
    def get_tile(self, tile_id: int) -> Tile:
        return self.data.tiles[tile_id]

    def get_tile_info(self, tile_id: int) -> dict:
        t = self.data.tiles[tile_id]
        d = self.data
        info = dict(t.raw)
        info["type_definition"] = d.tile_types["types"][str(t.type)]
        info["occupy_food_cost"] = self.base_challenge_cost(t)
        info["occupy_action_cost"] = d.occupy_action_cost(t)
        info["exp_reward_static"] = self.base_tile_exp(t)
        info["reward_pool_contents"] = d.economy["tile_reward_pool_contents"].get(str(t.reward_pool_id))
        info["reward_pool_desc"] = d.economy["tile_reward_pool_descs"].get(str(t.reward_pool_id))
        if t.tile_id in d.teleport_by_tile:
            info["teleport"] = d.teleport_by_tile[t.tile_id]
        if t.tile_id in d.watchtower_by_tile:
            info["watchtower"] = d.watchtower_by_tile[t.tile_id]
            info["strategic_buff"] = d.strategic_buff_for_tile(t.tile_id)
        if t.tile_id in d.boss_by_tile:
            info["boss"] = d.boss_by_tile[t.tile_id]
        if t.tile_id in d.camp_by_tile:
            info["camp"] = d.camp_by_tile[t.tile_id]
        if t.tile_id in d.medal_by_tile:
            info["badge"] = d.medal_by_tile[t.tile_id]
        if t.tile_id in d.trial_by_tile:
            info["trial"] = d.trial_by_tile[t.tile_id]
        if t.type == 302:
            info["merchant"] = self._v10["blocks"]["merchant"]
        if t.type == 901:
            info["training"] = self._v10["blocks"]["training"]
        covering = d.watchtower_effect_targets.get(t.tile_id)
        if covering:
            info["affected_by_watchtowers"] = covering
            info["watchtower_effect"] = "enemy 体/忍/防/抗 halved while any covering watchtower is occupied"
        return info

    # ------------------------------------------------------------ costs
    def has_bagua(self, state: GameState) -> bool:
        """All 8 theme-1 (远征/八卦) badges collected -> -20% challenge, cheaper moves."""
        theme = self.data.medals["themes"]["1"]
        return len(set(theme["badge_ids"]) & state.collected_badges) >= theme["badge_count"]

    def has_konoha_badge_set(self, state: GameState) -> bool:
        """All 3 theme-3 (木叶) badges collected -> +10% patrol 征服积分."""
        theme = self.data.medals.get("themes", {}).get("3")
        if not theme or not theme.get("badge_ids"):
            return False
        return len(set(theme["badge_ids"]) & state.collected_badges) >= int(theme["badge_count"])

    def base_challenge_cost(self, tile: Tile) -> dict:
        """Base (pre-discount) challenge/occupy food cost for a tile."""
        entry = dict(self.data.occupy_food_cost(tile))
        if tile.type == 201:
            lvl = tile.level
            entry = dict(entry)
            entry["value"] = self._battle_cost.get(lvl)
            entry["note"] = (f"level {lvl} normal battle = {entry['value']} food "
                             f"(v10, live S24 footage)")
        return entry

    def training_rank_exp(self, score: int) -> int:
        """Cumulative 历练 Rank EXP for a score (v12 35.C).

        The ladder pays every threshold the score reaches, once per node:
        1000..8000 -> 30/30/50/50/80/80/100/100, so a full run is 520.  It
        matches the eight 远征-历练之地N分 reward pools in the client.
        """
        ladder = self._sb["v12_war_merit_scope"]["training_ladder"]
        return sum(v for k, v in ladder.items() if score >= int(k))

    def base_tile_exp(self, tile: Tile) -> int | None:
        """First-clear warrant EXP before any 战勋 bonus."""
        if tile.type in (305, 306):
            # Portals and camps have no Rank EXP reward.
            return 0
        if tile.type == 202:
            boss = self.data.boss_by_tile.get(tile.tile_id)
            if boss and boss.get("rank_exp") is not None:
                return boss["rank_exp"]
        return self.data.tile_exp_reward(tile)

    def move_food_cost(self, state: GameState, dest_tile_id: int) -> int:
        """Food for one hex step onto `dest_tile_id`."""
        bagua = self.has_bagua(state)
        if dest_tile_id in state.occupied_tiles:
            return self._bagua_move_occ if bagua else self._move_occupied
        return self._bagua_move_unocc if bagua else self._move_unoccupied

    # ---- v13 36.D: movement is a swappable model, not a method -------------
    def movement_context(self, state: GameState, team: TeamState) -> MovementContext:
        """The read-only view the movement providers are allowed to see."""
        tiles = self.data.tiles
        bagua = self.has_bagua(state)
        return MovementContext(
            team_id=team.team_id,
            position=team.tile_id,
            occupied=frozenset(state.occupied_tiles),
            food=state.food,
            action_times=team.action_times,
            teleport_scrolls=state.teleport_scrolls,
            activated_teleport_groups=frozenset(state.activated_teleport_groups),
            neighbours=lambda t: tiles[t].normal_neighbors_walkable,
            walkable=lambda t: t in tiles and tiles[t].walkable,
            teleport_pairs=self.data.teleport_map,
            distance=self._hex_distance,
            move_food_unoccupied=self._bagua_move_unocc if bagua else self._move_unoccupied,
            move_food_occupied=self._bagua_move_occ if bagua else self._move_occupied,
            bagua=bagua,
            # ordinary-movement topology: teleport links are NOT edges of this graph.
            component_of=self.movement_graph.component_of.get,
            path_steps=self.movement_graph.path_steps,
            tile_type=lambda t: tiles[t].type if t in tiles else None,
            cache_scope=(self.data.season.get("season_id"), self.data.map.get("map_id"), id(self.movement_graph)),
        )

    def movement_offers(self, state: GameState, team: TeamState) -> list[MovementOffer]:
        """Every repositioning the active movement model can describe.

        Includes `Legality.UNKNOWN` offers for unresolved scenario policies.
        Callers that want only usable transitions filter on `offer.legality`.
        """
        return self.movement_model.offers(self.movement_context(state, team))

    def _hex_distance(self, a: int, b: int) -> int:
        ta, tb = self.data.tiles[a], self.data.tiles[b]
        return _hex_dist_rowcol(ta.row, ta.col, tb.row, tb.col)

    def move_paths(self, state: GameState, team: TeamState) -> dict[int, list[int]]:
        """Compatibility view: destination -> path, for LEGAL walking offers.

        This used to *be* the movement rule.  Under v13 it is a projection of
        whichever `MovementModel` is installed, kept because the simulator and
        the validator read it.  It deliberately excludes FLYING_RAIJIN and
        FIXED_TELEPORT: those are not walks and must not be priced as if they were.
        """
        walking = (MovementFamily.CONTINUOUS_EXPANSION, MovementFamily.OWN_TERRITORY_MOVE)
        out: dict[int, list[int]] = {}
        for o in self.movement_offers(state, team):
            if o.family not in walking or o.legality is not Legality.LEGAL:
                continue
            prev = out.get(o.dest_tile_id)
            if prev is None or len(o.path) < len(prev):
                out[o.dest_tile_id] = list(o.path)
        out.pop(team.tile_id, None)
        return out

    def path_food_cost(self, state: GameState, path: list[int]) -> int:
        """Food for a whole walking move.  `path` starts on the team's tile."""
        return sum(self.move_food_cost(state, t) for t in path[1:])

    def normalise_activation(self, state: GameState) -> GameState:
        """Infer activation only for pairs with both endpoints already occupied."""
        state.activated_teleport_groups |= derive_activated_teleport_groups(
            state.occupied_tiles, self.data.teleport_map)
        return state

    def flying_targets(self, state: GameState, team_id: int | None = None) -> set[int]:
        """Legal 时空间传送 / Flying Raijin destinations.

        A team standing on occupied ground may fly only along a physically
        hex-connected path of already-occupied tiles (`owned_reachable`, NEVER
        crossing fixed-teleport portals or unowned gaps) to either:
          - an unoccupied walkable frontier tile adjacent to that connected
            owned component, or
          - a re-enterable owned tile (activated 305 fixed-teleport endpoint
            or 901 历练之地) inside that same connected owned component
            (confirmed by S24 Day 20 live footage: 2205 -> 1619 -> portal
            3446 -> walk 3647).

        When `team_id` is provided, returns the exact legal targets for that
        team.  When omitted, returns the union across all unlocked teams for
        compatibility with state-level callers; `FlyingRaijinProvider` always
        enforces the acting team's own physically connected owned component.
        """
        if team_id is not None:
            team = state.team(team_id)
            if not team.unlocked:
                return set()
            return self.movement_context(state, team).flying_destinations()
        out: set[int] = set()
        for team in state.teams:
            if team.unlocked:
                out |= self.movement_context(state, team).flying_destinations()
        return out

    def challenge_cost(self, state: GameState, team: TeamState, tile: Tile) -> tuple[int | None, CostBreakdown]:
        """Final challenge cost with 八卦 and 兵粮 applied additively."""
        b = CostBreakdown()
        entry = self.base_challenge_cost(tile)
        base = entry.get("value")
        if base is None:
            b.gaps.append(RuleGap(
                "UNK-CHALLENGE-COST", f"challenge cost of tile type {tile.type}",
                entry.get("note", "not closed by any source")))
            return None, b
        b.base_challenge = base
        discount = 0.0
        if self.has_bagua(state) and base > 0:
            b.bagua_discount = self._bagua_challenge
            discount += self._bagua_challenge
        if team.buff(SUPPLY) and base > 0:
            b.supply_discount = self._supply_challenge
            discount += self._supply_challenge
        exact = base * (1.0 + discount)
        final = int(round(exact))
        if abs(exact - round(exact)) > 1e-9:
            b.gaps.append(RuleGap(
                "UNK-ROUNDING", "server rounding of a non-integer discounted cost",
                f"{base} x (1{discount:+.2f}) = {exact}; every closed sample is an integer so "
                f"floor/ceil/round is undetermined"))
        b.final_challenge = final
        return final, b

    def occupy_action_cost(self, team: TeamState, tile: Tile) -> tuple[int | None, bool, list[RuleGap]]:
        """(cost, waived_by_swift, gaps)

        The *cost* is the same under both swift policies - 迅疾 skips the
        decrement either way.  What the policies disagree about is the
        admission check, which lives in `can_initiate_occupation`.
        """
        entry = self.data.occupy_action_cost(tile)
        base = entry.get("value")
        gaps: list[RuleGap] = []
        if base is None:
            gaps.append(RuleGap("UNK-ACTION-COST", f"action cost of tile type {tile.type}",
                                entry.get("note", "not closed")))
            return None, False, gaps
        if base > 0 and team.buff(SWIFT):
            return 0, True, gaps
        return base, False, gaps

    # ---- v13 36.E P0-2: 迅疾 at raw Action 0 (S25 Day 1 live-confirmed) ----
    def can_initiate_occupation(self, team: TeamState, tile: Tile) -> tuple[bool, RuleGap | None]:
        """May this team start an occupation at all, given its action budget?

        `SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO` reproduces the live
        client and server behaviour confirmed on S25 Day 1 (`5045` -> 5 tiles
        occupied at raw `action_times == 0` including `4947` merchant):
        ``action_times + sum(remaining_steps for gain_type == 1) > 0``.
        `REQUIRE_RAW_ACTION` is retained as an explicit alternative sensitivity
        hypothesis only.
        """
        base = self.data.occupy_action_cost(tile).get("value")
        raw = team.action_times
        swift = team.buff_remaining(SWIFT)
        if base == 0:
            return True, None
        need = base if base is not None else 1
        if self.policy.swift_zero is SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO and swift > 0:
            return raw + swift > 0, None
        return raw >= need, None

    # ------------------------------------------------------------ state
    def initial_state(self, start_tile_id: int | None = None, *, starting_food: int | None = None) -> GameState:
        """Season day-1 state.

        `start_tile_id` defaults to the v10 value (4615).

        `starting_food` defaults to the v12 35.A zero-purchase THEORETICAL
        opening: 6800 = 800 daily base + 6000, the season maximum obtainable
        from 种植小屋.  That is a labelled MODEL_ASSUMPTION, not extracted
        evidence, and canonical/levels.json carries the label.  Replaying a real
        account still means passing the observed total explicitly - the live
        800 / 3200 figures are claim-state snapshots, not alternative starts.
        """
        init = self.data.levels["initial_state_day1"]
        if start_tile_id is None:
            start_tile_id = init["team1_start_tile"]
        if start_tile_id not in self.data.tiles:
            raise KeyError(f"tile {start_tile_id} is not on map {self.data.map.get('map_id')}")
        if starting_food is None:
            starting_food = init["starting_food"]["value"]
        season = self.data.season
        st = GameState(
            season_id=season["season_id"],
            map_id=season["map_id"],
            day=1,
            # v13 36.C / task 2: day 1's 05:00 grant is already inside the 6800
            # zero-purchase opening figure, so the state starts AFTER it.
            day_phase=DayPhase.AFTER_DAILY_GRANT,
            weekly_pool=self.weekly_plan.fresh_pool(),
            weekly_cycle=self.calendar.cycle_of(1),
            level=init["level"],
            exp=init["exp"],
            food=starting_food,
            teleport_scrolls=self.data.movement_rules["teleport_scroll"]["season_start_count"],
            daily_patrol_flags=1,
            teams=[TeamState(
                team_id=0,
                tile_id=start_tile_id,
                action_times=init["team1_start_actions"],
                dispose_times=season["daily_team_reconfigure_times"],
            )],
            current_team_id=0,
        )
        st.occupied_tiles.add(start_tile_id)
        st.log.append(
            f"initial_state: Lv{init['level']} EXP {init['exp']}/100, team 1 on {start_tile_id}, "
            f"food {starting_food} "
            f"({'v12 zero-purchase theoretical baseline' if starting_food == init['starting_food']['value'] else 'scenario input'})")
        return st

    # ------------------------------------------------------------ legality
    def legal_actions(self, state: GameState, team_id: int | None = None) -> list[LegalAction]:
        # V36: the season ends at the 05:00 after day `season_days`. Past that
        # boundary there is no day left to act in, so the list is empty -- not
        # "empty except END_DAY", which is what used to let a Day90 route roll
        # into a day 91 the season does not have.
        if self.season_over(state):
            return []
        out: list[LegalAction] = []
        teams = [t for t in state.teams if t.unlocked] if team_id is None else [state.team(team_id)]
        for team in teams:
            if not team.unlocked:
                continue
            tile = self.data.tiles[team.tile_id]
            occupied = team.tile_id in state.occupied_tiles

            if tile.type == 302:
                if not occupied and team.tile_id not in state.traded_merchants:
                    price = self._v10["blocks"]["merchant"]["exchange_price"]["value"]
                    if state.conquest_points >= price:
                        act, waived, agaps = self.occupy_action_cost(team, tile)
                        admitted, swift_gap = self.can_initiate_occupation(team, tile)
                        gaps = agaps + ([swift_gap] if swift_gap else [])
                        if admitted:
                            mb = CostBreakdown(
                                action_cost=act or 0,
                                action_waived_by_swift=waived,
                                gaps=list(gaps),
                            )
                            out.append(LegalAction(
                                Action(ActionKind.TRADE, team.team_id, team.tile_id),
                                0, act, gaps,
                                note=f"远征商人: pay {price} 征服积分 to occupy",
                                breakdown=mb))
            elif tile.type == 901:
                prev_best = state.training_best_score.get(team.tile_id, 0)
                rem_exp = max(0, self.training_rank_exp(8000) - self.training_rank_exp(prev_best))
                out.append(LegalAction(
                    Action(ActionKind.TRAIN, team.team_id, team.tile_id), 0, 0,
                    note="历练之地 challenge" if rem_exp > 0 else "历练之地 repeat (no Rank EXP)"))
            elif tile.type == 305:
                # Fixed teleport portals (305) have no standalone "occupy in place"
                # button in the live client; confirming TeleportDialog executes
                # TELEPORT (activating both endpoints and crossing the portal).
                pass
            elif not occupied and tile.walkable:
                food, b = self.challenge_cost(state, team, tile)
                act, waived, agaps = self.occupy_action_cost(team, tile)
                admitted, swift_gap = self.can_initiate_occupation(team, tile)
                gaps = b.gaps + agaps + ([swift_gap] if swift_gap else [])
                affordable = food is None or state.food >= food
                if affordable and admitted:
                    b.action_cost = act or 0
                    b.action_waived_by_swift = waived
                    out.append(LegalAction(
                        Action(ActionKind.OCCUPY, team.team_id, team.tile_id),
                        food, act, gaps, note=f"{tile.type_name_cn} {tile.level or ''}".strip(),
                        breakdown=b))

            # v13 36.D: every repositioning comes from the installed movement
            # model, and each family keeps its own legality and its own price.
            out.extend(self._movement_actions(state, team))

        if team_id is None:
            po = self.patrol_offer(state)
            if po is not None:
                out.append(po)
        out.extend(self._weekly_actions(state))
        out.append(LegalAction(Action(ActionKind.END_DAY), 0, 0, note="进入次日 (05:00 重置)"))
        return out

    # ---- v13 36.D ---------------------------------------------------------
    def _movement_actions(self, state: GameState, team: TeamState) -> list[LegalAction]:
        """Turn `MovementOffer`s into `LegalAction`s without flattening them.

        An offer whose legality is UNKNOWN is still listed - the Solver has to
        know the branch exists - but it carries the unknown's `RuleGap` and no
        cost, so nothing downstream can spend it by accident.
        """
        out: list[LegalAction] = []
        kind_of = {
            MovementFamily.CONTINUOUS_EXPANSION: ActionKind.MOVE,
            MovementFamily.OWN_TERRITORY_MOVE: ActionKind.MOVE,
            MovementFamily.FLYING_RAIJIN: ActionKind.SCROLL_TELEPORT,
            MovementFamily.FIXED_TELEPORT: ActionKind.TELEPORT,
        }
        for o in self.movement_offers(state, team):
            if o.legality is Legality.ILLEGAL:
                continue
            if (o.legality is Legality.LEGAL and o.food_delta is not None
                    and state.food < o.food_delta):
                continue
            if (o.legality is Legality.LEGAL and o.action_delta
                    and team.action_times < o.action_delta):
                continue
            b = CostBreakdown(base_move=o.food_delta or 0, final_move=o.food_delta or 0)
            b.move_path = list(o.path)
            b.move_steps = o.steps
            b.movement_family = o.family
            b.movement_confidence = o.confidence
            b.pure_reposition = o.pure_reposition
            gaps = [RuleGap(uid, f"{o.family.value} {o.dest_tile_id}", o.note)
                    for uid in o.unknown_ids] if o.legality is Legality.UNKNOWN else []
            b.gaps = list(gaps)
            out.append(LegalAction(
                Action(kind_of[o.family], team.team_id, o.dest_tile_id, family=o.family),
                o.food_delta, o.action_delta, gaps,
                note=f"[{o.family.value}] {o.note}", breakdown=b))
        return out

    # ---- v15 weekly policy envelope ---------------------------------------
    def _weekly_actions(self, state: GameState) -> list[LegalAction]:
        """One branch per DISTINCT claimable item value.

        Under `POLICY_GUARANTEED` that is at most two (200, 100); under
        `POLICY_OPTIMISTIC_100` exactly one. v14 collapsed this to a single
        100-unit branch, which quietly granted the Solver the ability to
        schedule half a 200 -- the flexibility v15 exists to remove.
        """
        return [LegalAction(
            Action(ActionKind.CLAIM_WEEKLY, amount=amount), 0, 0,
            note=f"周任务领取 +{amount} EXP（本周剩余 "
                 f"{sorted(state.weekly_pool, reverse=True)}，可延迟至周刷新前；"
                 f"档位策略 {self.weekly_plan.policy}）")
            for amount in distinct_claimable(state.weekly_pool)]

    # ---- v20 patrol -------------------------------------------------------
    #
    # 巡逻 is the ONLY source of 征服积分 in the model, and 征服积分 is the only
    # thing that can pay a 远征商人 (1000).  Without it the merchant branch is
    # unreachable, which is exactly why a person could not reproduce the
    # uploader's Day-1 gold box by hand before this existed.
    #
    # The whole mechanic comes from canonical/patrol.json, which comes from the
    # client:
    #
    #   * ONE patrol spends ONE 巡逻令旗.  每日巡逻令旗 (item 20600004) is
    #     restored to 1 at 05:00, expires the same day and is spent FIRST;
    #     普通巡逻令旗 (item 20600003) is bought from the point shop, one a week.
    #     Both counters already existed on `GameState` before this checkpoint
    #     (`daily_patrol_flags`, `patrol_flags`) and END_DAY already restored the
    #     daily one -- what was missing was the action that spends it.
    #   * ONE patrol covers UP TO `patrol_grid_count` tiles, read from the
    #     warrant-level table in canonical/levels.json (5 at Lv1, 15 at Lv100+).
    #   * The tiles are chosen by the GAME, not by the player: "the highest-level
    #     occupied tiles, up to patrolGridCount".  So the action carries no
    #     target and there is nothing here for a person -- or a Solver -- to pick.
    #   * Each patrolled tile pays its own level's 征服积分:
    #     200/210/220/230/240/250 for tile level 1..6, from reward pools
    #     79992180..79992185.
    #
    #   * Five occupied tiles unlock patrol. Portals count only for admission.
    #   * `duration_per_grid_minutes` = 10 is CONFIRMED_TEXT, but this model has
    #     no intra-day clock.  It is reported, never charged.  Nothing depends
    #     on it: the flag already limits patrol to once a day, and 5..15 tiles
    #     is 50..150 minutes, comfortably inside one 05:00-to-05:00 day.
    #   * The pools also pay 远征灵玉 (accessory upgrade material).  There is no
    #     GameState field for it, so it is REPORTED from the canonical pool and
    #     stored nowhere -- never quietly folded into another resource.
    def patrol_grid_count(self, state: GameState) -> int:
        """How many tiles ONE patrol covers at this warrant level."""
        return int(self.data.level_row(state.level)["patrol_grid_count"])

    def patrol_points_for_tile_level(self, tile_level: int | None) -> int | None:
        """征服积分 one patrolled tile of this level pays, or None with no pool."""
        if tile_level is None:
            return None
        return self.data.patrol["points_per_tile_level"].get(str(tile_level))

    def patrol_candidates(self, state: GameState) -> list[Tile]:
        """The tiles this patrol would actually sweep, best first.

        Ordered by level descending, then tile id.  The tie-break is arbitrary
        and it is *reward-invariant* -- two occupied tiles of the same level pay
        the same 征服积分 -- so which of two equals is listed cannot change any
        number, only the display.

        Fixed teleport portals (type 305) are excluded even when occupied:
        live S25 Day-4 patrol footage shows 5 Lv3 + 2 Lv1 tiles swept (1500 pts)
        despite 6 occupied Lv3 tiles including portal endpoint 742.
        A tile with no entry in the level->points table also contributes nothing
        and is left out, because the client has no reward pool for it.
        """
        pool = []
        for tid in state.occupied_tiles:
            tile = self.data.tiles.get(tid)
            if tile is None:
                continue
            if tile.type == 305:
                continue
            if self.patrol_points_for_tile_level(tile.level) is None:
                continue
            pool.append(tile)
        pool.sort(key=lambda t: (-(t.level or 0), t.tile_id))
        return pool[:self.patrol_grid_count(state)]

    def patrol_reward(self, tiles, state: GameState | None = None) -> int:
        """征服积分 these tiles pay, including 木叶徽章 +10% when collected."""
        base = sum(self.patrol_points_for_tile_level(t.level) or 0 for t in tiles)
        if state is not None and self.has_konoha_badge_set(state):
            return base + (base * 10) // 100
        return base

    def patrol_materials(self, tiles) -> dict[int, int]:
        """Non-积分 items the patrol pools pay: item id -> count.

        Reported so the user can see what the game hands over, and stored
        nowhere: 远征灵玉 has no GameState field, and inventing one -- or folding
        it into Food or EXP -- would be fabrication.
        """
        pools = self.data.patrol["reward_pool_contents"]
        by_level = self.data.patrol["reward_pools_by_tile_level"]
        out: dict[int, int] = {}
        for t in tiles:
            pid = by_level.get(str(t.level))
            for entry in pools.get(str(pid), ()):
                item = entry.get("ItemID")
                if item == CONQUEST_POINT_ITEM:
                    continue
                out[item] = out.get(item, 0) + entry.get("ItemCount", 0)
        return out

    def patrol_flag_source(self, state: GameState) -> str | None:
        """Which flag the next patrol would spend: "daily", "normal" or None.

        RuleConfig 274: 巡逻时优先消耗每日巡逻令旗 -- the daily flag goes first,
        because it expires at 05:00 and the purchased one does not.
        """
        if state.daily_patrol_flags > 0:
            return "daily"
        if state.patrol_flags > 0:
            return "normal"
        return None

    def patrol_unresolved(self) -> list[str]:
        """Patrol semantics canonical/patrol.json still marks UNKNOWN.

        Read out of the canonical file rather than written here, so the day the
        evidence closes one of them this list shortens by itself.
        """
        p = self.data.patrol
        out = []
        if p.get("instant_complete_status") == "UNKNOWN":
            out.append(f"instant_complete: {p['instant_complete']}")
        out.append(
            f"duration_per_grid_minutes = {p['duration_per_grid_minutes']} "
            "(CONFIRMED_TEXT) is reported but not charged: this model has no "
            "intra-day clock, and the daily flag already limits patrol to once a day")
        return out

    def patrol_offer(self, state: GameState) -> LegalAction | None:
        """The patrol branch, or None when <5 occupied tiles, no flag, or no eligible tile.

        Live Lua (`NinkaiEnseiMapView.lua:556`) enforces `Model.UnlockGridNum >= 5`
        (total occupied tiles including type-305 portals) before opening Patrol,
        while `patrol_candidates` excludes type-305 portals from the reward pool.
        """
        if self.season_over(state) or len(state.occupied_tiles) < 5:
            return None
        if self.patrol_flag_source(state) is None:
            return None
        tiles = self.patrol_candidates(state)
        if not tiles:
            return None
        return LegalAction(
            Action(ActionKind.PATROL), 0, 0,
            note=f"巡逻 {len(tiles)} 格（上限 {self.patrol_grid_count(state)}）："
                 f"征服积分 +{self.patrol_reward(tiles, state)}")

    def _patrol(self, s: GameState, action: Action) -> ApplyResult:
        """Spend one flag, sweep the chosen tiles, bank the 征服积分.

        Every number here comes from canonical/patrol.json and
        canonical/levels.json through the accessors above.  Nothing is defaulted:
        <5 occupied tiles, no flag, or no eligible tile all raise ValueError.
        """
        if len(s.occupied_tiles) < 5:
            raise ValueError("开启巡逻需占领地块数量至少为5")
        source = self.patrol_flag_source(s)
        if source is None:
            raise ValueError(
                "没有巡逻令旗：每日巡逻令旗每日 05:00 恢复 1 个（当日有效），"
                "普通巡逻令旗每周可用征服积分在积分商店兑换 1 个")
        tiles = self.patrol_candidates(s)
        if not tiles:
            raise ValueError(
                "没有可巡逻的地块：巡逻只在已占领地块上进行，且该地块要有对应等级的巡逻奖励池")

        if source == "daily":
            s.daily_patrol_flags -= 1
            flag_cn = "每日巡逻令旗"
        else:
            s.patrol_flags -= 1
            flag_cn = "普通巡逻令旗"

        gained = self.patrol_reward(tiles, s)
        s.conquest_points += gained
        konoha_note = "（含木叶徽章 +10%）" if self.has_konoha_badge_set(s) else ""

        events = [
            f"巡逻：消耗 1 个{flag_cn}，巡逻 {len(tiles)} 格"
            f"（令状 {s.level} 级上限 {self.patrol_grid_count(s)} 格），"
            f"征服积分 +{gained}{konoha_note} -> {s.conquest_points}",
            "  " + "，".join(
                f"{t.tile_id} Lv{t.level} +{self.patrol_points_for_tile_level(t.level)}"
                for t in tiles),
        ]
        materials = self.patrol_materials(tiles)
        if materials:
            items = self.data.economy["expedition_items"]
            events.append(
                "  同时获得（本模型不记账）："
                + "，".join(f"{items.get(str(i), {}).get('name', i)} x{n}"
                            for i, n in sorted(materials.items())))
        minutes = self.data.patrol["duration_per_grid_minutes"] * len(tiles)
        events.append(f"  耗时 {minutes} 分钟（{self.data.patrol['duration_per_grid_minutes']} "
                      f"分钟/格，仅报告，本模型无日内时钟）")
        s.log.extend(events)
        return ApplyResult(s, action, 0, 0, 0, [], events, CostBreakdown())

    # ------------------------------------------------------------ apply
    def apply(self, state: GameState, action: Action, *, allow_gaps: bool = False,
              amount: int | None = None, score: int | None = None) -> ApplyResult:
        if self.season_over(state):
            raise SeasonOver(
                f"season day {state.day} is past the {self.season_days}-day season; "
                f"{action.kind.value} has no day left to happen in")
        if action.family is not None and action.kind not in self._ALLOWED_MOVEMENT_FAMILIES:
            raise ValueError(f"{action.kind.value} cannot use a movement family")
        s = state.clone()
        events: list[str] = []
        gaps: list[RuleGap] = []
        b = CostBreakdown()
        food_spent = actions_spent = exp_gained = 0

        if action.kind is ActionKind.END_DAY:
            return self.end_day(s)
        if action.kind is ActionKind.SELECT_TEAM:
            sel_team = s.team(action.team_id)
            if not sel_team.unlocked:
                raise ValueError(f"team {action.team_id} is not unlocked")
            s.current_team_id = action.team_id
            return ApplyResult(s, action, 0, 0, 0, [], [f"selected team {action.team_id}"])

        if action.kind is ActionKind.PATROL:
            # v20: global, no team, no target -- the game picks the tiles.
            return self._patrol(s, action)

        if action.kind is ActionKind.CLAIM_WEEKLY:
            # v15: claim ONE atomic reward item. Items are atomic by design --
            # a 200 is claimed whole, at one moment, in one place.
            amount = amount if amount is not None else action.amount
            if amount is None:
                raise ValueError(
                    "CLAIM_WEEKLY needs the reward item to claim: weekly rewards are atomic "
                    "items, so there is no default "
                    f"(this cycle offers {sorted(s.weekly_pool, reverse=True) or 'nothing'})")
            outcome = claim_item(s.weekly_pool, amount)
            s.weekly_pool = outcome.remaining_pool
            # v18: the per-cycle figure is still derived; this is the run total,
            # which the weekly refresh would otherwise erase.
            s.weekly_claimed_total += outcome.amount
            s.exp += outcome.amount
            exp_gained = outcome.amount
            # 战勋 never touches weekly task EXP (v13 36.B / v14 37.A).
            claimed = self.weekly_claimed(s)
            events.append(f"周任务领取 +{outcome.amount} EXP"
                          f"（本周已领 {claimed}/{self.weekly_plan.total}，"
                          f"剩余 {sorted(s.weekly_pool, reverse=True) or '无'}）")
            self._relevel(s, events)
            s.log.extend(events)
            return ApplyResult(s, action, 0, 0, exp_gained, gaps, events, b)

        team = s.team(action.team_id)
        if not team.unlocked:
            raise ValueError(f"team {action.team_id} is not unlocked")
        s.current_team_id = team.team_id
        self._assert_target_is_the_team_tile(team, action)

        if action.kind in (ActionKind.MOVE, ActionKind.TELEPORT,
                           ActionKind.SCROLL_TELEPORT):
            offer = self._select_offer(s, team, action)
            if offer.legality is Legality.UNKNOWN:
                ogaps = [RuleGap(uid, f"{offer.family.value} -> {offer.dest_tile_id}", offer.note)
                         for uid in offer.unknown_ids] or [
                    RuleGap("UNK-JUMP-TRANSITION", offer.family.value, offer.note)]
                if not allow_gaps:
                    raise RuleNotResolved("; ".join(str(g) for g in ogaps))
                gaps.extend(ogaps)
                # v13 36.F: an unresolved transition may be *stepped over* for
                # structural tests, but it may never invent Food, Action, EXP or
                # a buff decrement.
                #
                # v47 widens what "stepped over" carries, and only that.  A
                # 固定传送 first activation has USER-CONFIRMED *structure* -- the
                # pair opens, the remote endpoint is occupied, the team arrives
                # -- while its *numbers* stay server-owned.  Those four
                # quantities are still untouched below; what changes is that the
                # structural consequences are no longer dropped on the floor.
                # Dropping them is why `activated_teleport_groups` could never
                # become non-empty: this return sits 22 lines above the line
                # that used to record it, so the recording never ran, and every
                # later hop read "not activated" and returned here again.
                team.tile_id = offer.dest_tile_id
                if offer.occupied_delta:
                    s.occupied_tiles |= set(offer.occupied_delta)
                b.movement_family = offer.family
                b.movement_confidence = offer.confidence
                b.move_path = list(offer.path)
                b.move_steps = offer.steps
                events.append(f"[{offer.family.value}] {offer.source_tile_id} -> "
                              f"{offer.dest_tile_id}：成本/合法性未封板，未结算任何数值")
                if offer.family is MovementFamily.FIXED_TELEPORT:
                    s.activated_teleport_groups.add(
                        min(offer.source_tile_id, offer.dest_tile_id))
                    self._consume_teleport_buff(team, b, events)
                s.log.extend(events)
                return ApplyResult(s, action, 0, 0, 0, gaps, events, b)

            cost = offer.food_delta or 0
            if s.food < cost:
                raise ValueError(f"not enough food: need {cost}, have {s.food}")
            s.food -= cost
            food_spent = cost
            if offer.action_delta:
                if team.action_times < offer.action_delta:
                    raise ValueError(f"not enough action count: need {offer.action_delta}")
                team.action_times -= offer.action_delta
                actions_spent = offer.action_delta
            b.base_move = cost
            b.final_move = cost
            b.move_path = list(offer.path)
            b.move_steps = offer.steps
            b.movement_family = offer.family
            b.movement_confidence = offer.confidence
            b.pure_reposition = offer.pure_reposition
            team.tile_id = offer.dest_tile_id
            if offer.family is MovementFamily.FLYING_RAIJIN:
                s.teleport_scrolls -= 1
            if offer.family is MovementFamily.FIXED_TELEPORT:
                s.activated_teleport_groups.add(
                    min(offer.source_tile_id, offer.dest_tile_id))
                self._consume_teleport_buff(team, b, events)
            if offer.occupied_delta:
                s.occupied_tiles |= set(offer.occupied_delta)
            if offer.rank_exp_delta:
                s.exp += offer.rank_exp_delta
                exp_gained = offer.rank_exp_delta
                self._relevel(s, events)
            events.append(f"[{offer.family.value}] 队伍{team.team_id} "
                          f"{offer.source_tile_id} -> {offer.dest_tile_id}，"
                          f"消耗 {cost} 粮草 / {offer.action_delta} 行动；{offer.note}")

        elif action.kind is ActionKind.TRADE:
            tile = self.data.tiles[team.tile_id]
            if tile.type != 302:
                raise ValueError("TRADE only applies to a 远征商人 tile")
            if tile.tile_id in s.traded_merchants or tile.tile_id in s.occupied_tiles:
                raise ValueError("this merchant has already been traded with")
            m = self._v10["blocks"]["merchant"]
            price = m["exchange_price"]["value"]
            if s.conquest_points < price:
                raise ValueError(f"need {price} 征服积分, have {s.conquest_points}")
            act, waived, agaps = self.occupy_action_cost(team, tile)
            admitted, swift_gap = self.can_initiate_occupation(team, tile)
            all_trade_gaps = agaps + ([swift_gap] if swift_gap else [])
            gaps.extend(all_trade_gaps)
            if all_trade_gaps and not allow_gaps:
                raise RuleNotResolved("; ".join(str(g) for g in all_trade_gaps))
            if not admitted:
                raise ValueError("not enough action count")
            if act:
                if team.action_times < act:
                    raise ValueError("not enough action count")
                team.action_times -= act
                actions_spent = act
            b.action_cost = act or 0
            b.action_waived_by_swift = waived
            if waived:
                events.append("迅疾：本次商人兑换不消耗行动次数")
            s.conquest_points -= price
            s.traded_merchants.add(tile.tile_id)
            exp_gained = self._occupy_tile(s, team, tile, b, events)
            events.append(f"远征商人交易：-{price} 征服积分")
            if self.policy.trade_relevel is TradeReleveling.RELEVEL_LIKE_EVERY_OTHER_TILE:
                self._relevel(s, events)

        elif action.kind is ActionKind.TRAIN:
            tile = self.data.tiles[team.tile_id]
            if tile.type != 901:
                raise ValueError("TRAIN only applies to a 历练之地 tile")
            tr = self._v10["blocks"]["training"]
            if score is None:
                score = tr["first_clear_full_score"]["value"]
            if score < 0:
                raise ValueError(f"training score must be non-negative, got {score}")
            prev_best = s.training_best_score.get(tile.tile_id, 0)
            new_best = max(prev_best, score)
            s.training_best_score[tile.tile_id] = new_best
            base = self.training_rank_exp(new_best) - self.training_rank_exp(prev_best)
            first_occupation = (tile.tile_id not in s.training_first_cleared) and (new_best >= 1000)
            if base <= 0 and not first_occupation:
                events.append(f"历练之地 {tile.tile_id} 挑战得分 {score}：无新增档位远征令状经验")
            else:
                b.base_exp = base
                gained = self._apply_war_merit(team, base, b) if base > 0 else 0
                s.exp += gained
                exp_gained = gained
                if first_occupation:
                    s.training_first_cleared.add(tile.tile_id)
                    s.occupied_tiles.add(tile.tile_id)
                    self._consume_strategic(team, b, events)
                events.append(f"历练之地挑战得分 {score}：基础 {base}，+{gained} 远征令状经验")
            self._relevel(s, events)

        elif action.kind is ActionKind.OCCUPY:
            tile = self.data.tiles[team.tile_id]
            if not tile.walkable:
                raise ValueError(f"tile {tile.tile_id} is a barrier")
            if tile.type == 302:
                raise ValueError("a 远征商人 tile is occupied by TRADE, not OCCUPY "
                                 "(moving onto it does not occupy it)")
            if tile.type == 901:
                raise ValueError("a 历练之地 tile uses TRAIN")
            if tile.tile_id in s.occupied_tiles:
                raise ValueError("tile already occupied")
            if tile.type == 305:
                raise ValueError(
                    "a 传送点 (305) tile is activated and traversed via TELEPORT, "
                    "not standalone OCCUPY")
            food, b = self.challenge_cost(s, team, tile)
            act, waived, agaps = self.occupy_action_cost(team, tile)
            admitted, swift_gap = self.can_initiate_occupation(team, tile)
            all_occ_gaps = b.gaps + agaps + ([swift_gap] if swift_gap else [])
            gaps.extend(all_occ_gaps)
            if all_occ_gaps and not allow_gaps:
                raise RuleNotResolved("; ".join(str(g) for g in all_occ_gaps))
            if not admitted:
                need_act = self.data.occupy_action_cost(tile).get("value") or 1
                raise ValueError(f"not enough action count: need {need_act}, have {team.action_times}")
            if food is not None:
                if s.food < food:
                    raise ValueError(f"not enough food: need {food}, have {s.food}")
                s.food -= food
                food_spent = food
            if act is not None:
                if team.action_times < act:
                    raise ValueError(f"not enough action count: need {act}, have {team.action_times}")
                team.action_times -= act
                actions_spent = act
            b.action_cost = act or 0
            b.action_waived_by_swift = waived
            if waived:
                events.append("迅疾：本次占领不消耗行动次数")
            exp_gained = self._occupy_tile(s, team, tile, b, events)
            self._relevel(s, events)
        else:
            raise ValueError(f"unhandled action kind {action.kind}")

        # gaps recorded on the breakdown during the effect phase (war merit scope,
        # unmapped tower, camp stage, buff cap...) must reach the caller too, and
        # must be strictly rejected when allow_gaps=False.
        for g in b.gaps:
            if g not in gaps:
                gaps.append(g)
        if gaps and not allow_gaps:
            raise RuleNotResolved("; ".join(str(g) for g in gaps))
        s.log.extend(events)
        return ApplyResult(s, action, food_spent, actions_spent, exp_gained, gaps, events, b)

    # ------------------------------------------------------------ helpers
    #: Kinds resolved on the tile the acting team is STANDING on.
    TILE_RESOLVED_KINDS = (ActionKind.OCCUPY, ActionKind.TRAIN, ActionKind.TRADE)

    def _assert_target_is_the_team_tile(self, team: TeamState, action: Action) -> None:
        """A tile-resolved action may not name a tile the team is not on (v38).

        `OCCUPY`, `TRAIN` and `TRADE` all resolve on ``team.tile_id``.  Until v38
        they also *accepted* an ``action.target_tile_id`` and ignored it, so an
        action reading ``OCCUPY T2 4133`` replayed at a state where T2 stood on
        5227 silently occupied 5227 and reported success.  The plan and the play
        disagreed about which tile was taken, and nothing anywhere said so.

        Silently guessing an unresolved cost is the worst available failure mode: the
        occupied set is the input to the frontier, to every reachability bound
        and to every later legality decision, so one wrong tile propagates
        through the rest of the season without ever raising.

        The check therefore lives HERE, in the engine, and not in the planner
        that happened to discover it (`solver.route_rebase`).  A planner-level
        guard protects the planner; an engine-level guard protects every caller,
        including a hand-written route and a replayed artifact.

        A `target_tile_id` of `None` is still accepted: it means "resolve on the
        team's tile" and cannot disagree with anything.
        """
        if action.kind not in self.TILE_RESOLVED_KINDS:
            return
        target = action.target_tile_id
        if target is None or int(target) == int(team.tile_id):
            return
        raise ValueError(
            f"{action.kind.value} names tile {target} but team {team.team_id} is on "
            f"{team.tile_id}: a tile-resolved action is settled on the team's own tile, so "
            f"this action would have silently resolved {team.tile_id} instead. Move the team "
            f"onto {target} first, or drop the target from the action.")

    _ALLOWED_MOVEMENT_FAMILIES = {
        ActionKind.MOVE: frozenset({
            MovementFamily.CONTINUOUS_EXPANSION,
            MovementFamily.OWN_TERRITORY_MOVE,
        }),
        ActionKind.SCROLL_TELEPORT: frozenset({MovementFamily.FLYING_RAIJIN}),
        ActionKind.TELEPORT: frozenset({MovementFamily.FIXED_TELEPORT}),
    }

    def _select_offer(self, s: GameState, team: TeamState, action: Action) -> MovementOffer:
        """Find the offer an Action names, refusing to guess across incompatible families.

        `ActionKind.MOVE` may NEVER implicitly select `FLYING_RAIJIN` (burning a
        season scroll) or `FIXED_TELEPORT`.
        """
        allowed_families = self._ALLOWED_MOVEMENT_FAMILIES.get(action.kind)
        if allowed_families is None:
            raise ValueError(f"{action.kind.value} is not a movement action")
        wanted = action.family
        if wanted is not None and wanted not in allowed_families:
            raise ValueError(
                f"{action.kind.value} cannot use movement family {wanted.value}; "
                f"allowed families: {sorted(f.value for f in allowed_families)}"
            )
        if wanted is None and len(allowed_families) == 1:
            wanted = next(iter(allowed_families))
        dest = action.target_tile_id
        if dest is None:
            if action.kind is ActionKind.TELEPORT:
                dest = self.data.teleport_map.get(team.tile_id)
            else:
                raise ValueError(f"{action.kind.value} requires an explicit target_tile_id")
        offers = self.movement_offers(s, team)
        candidates = [
            o for o in offers
            if o.family in allowed_families and o.legality is not Legality.ILLEGAL
            and (wanted is None or o.family is wanted)
            and (dest is None or o.dest_tile_id == dest)
        ]
        if not candidates:
            raise ValueError(self._no_offer_reason(s, team, action, wanted, dest, offers))
        # cheapest priced offer wins; an unpriced (UNKNOWN) one only if nothing
        # else exists, so an unresolved rule is never preferred by accident.
        priced = [o for o in candidates if o.legality is Legality.LEGAL]
        pool = priced or candidates
        return min(pool, key=lambda o: (o.food_delta if o.food_delta is not None else 1 << 30,
                                        o.steps))

    #: why each family can refuse a destination, in the family's own terms.
    _FAMILY_RULES = {
        MovementFamily.CONTINUOUS_EXPANSION:
            "逐格扩张 steps from OCCUPIED ground onto one ADJACENT unoccupied tile. A team "
            "standing on unoccupied ground it has not taken cannot walk on through unoccupied "
            "ground to another tile.",
        MovementFamily.OWN_TERRITORY_MOVE:
            "己方领地移动 may only cross tiles the team ALREADY owns, optionally finishing on "
            "one adjacent unoccupied tile. It can never route through unoccupied ground.",
        MovementFamily.FLYING_RAIJIN:
            "时空间传送 must follow a physically hex-connected path of already-occupied tiles "
            "from the acting team's current occupied tile (it CANNOT cross fixed-teleport portals "
            "or unowned gaps). It targets an unoccupied frontier tile adjacent to that connected "
            "owned component, or a re-enterable OWNED tile (activated 305 fixed-teleport endpoint "
            "or 901 历练之地) inside that same connected owned component. Owning an ordinary "
            "Lv1–Lv6 battle tile does NOT make it a landing site, it cannot fly a team to the "
            "tile it is already on, and it needs a scroll.",
        MovementFamily.FIXED_TELEPORT:
            "固定传送 only runs between the two endpoints of one configured pair, from a tile "
            "that is itself an endpoint.",
    }

    def _no_offer_reason(self, s: GameState, team: TeamState, action: Action,
                         wanted: MovementFamily | None, dest: int | None,
                         offers: list[MovementOffer]) -> str:
        model = self.movement_model.label
        if wanted is not None and not self.movement_model.has(wanted):
            return (f"the installed movement model ({model}) does not include "
                    f"{wanted.value} at all, so {action.kind.value} to {dest} has no "
                    "transition. v13 36.D forbids substituting a different family.")
        same_family = [o for o in offers if o.family in self._ALLOWED_MOVEMENT_FAMILIES[action.kind]
                       and (wanted is None or o.family is wanted)]
        rule = self._FAMILY_RULES.get(wanted, "")
        reachable = sorted(o.dest_tile_id for o in same_family)
        head = (f"tile {dest} is not a legal "
                f"{wanted.value if wanted else action.kind.value} target from {team.tile_id}")
        tail = (f" ({len(reachable)} legal targets from here"
                + (f", e.g. {reachable[:6]}" if reachable else "")
                + f"). {rule}")
        return (head + tail +
                " v13 36.D forbids substituting a different transition family to reach it.")

    # ---- v14 37.A weekly helpers ------------------------------------------
    def weekly_claimed(self, state: GameState) -> int:
        """EXP already claimed this cycle.  Derived, never stored.

        v13 asks for no state field that is purely a function of another, and
        this one is: the plan fixes the cycle total, `weekly_units` holds what is
        left, and the difference is what has been taken.
        """
        return self.weekly_plan.total - state.weekly_exp_remaining()

    def skip_battle_available(self, tile: Tile, combat_power: int | None = None) -> dict:
        """Whether the live 跳过战斗 option would be offered for this tile.

        Reported for the simulator's benefit, and to keep the mechanic modelled
        where it actually lives.  It changes **no** delta: v14's client trace
        shows the toggle only decides whether the battle scene is played, and
        the request it produces is byte-identical to an ordinary challenge, so
        the server cannot charge differently for the two.

        Under this project's objective -- combat power ignored, every legal
        battle assumed winnable -- it is therefore objective-neutral, which is
        why no transition branches on it.
        """
        p = self.policy.skip_battle
        idx = p.combat_power_gate_arg_index
        gate = tile.args[idx - 1] if len(tile.args) >= idx else 0
        offered = tile.type in p.applies_to_tile_types and gate > 0
        return {
            "offered": offered,
            "combat_power_gate": gate if offered else None,
            "eligible": None if combat_power is None else (offered and combat_power >= gate),
            "changes_any_delta": p.changes_any_delta,
            "confidence": p.confidence,
            "unknown_id": p.unknown_id,
            "note": "battle presentation only; identical operate=4 request either way "
                    "(v14 37.C client trace)",
        }

    def _occupy_tile(self, s: GameState, team: TeamState, tile: Tile,
                     b: CostBreakdown, events: list[str]) -> int:
        """Shared first-occupation effects.  Returns EXP gained."""
        s.occupied_tiles.add(tile.tile_id)
        base = self.base_tile_exp(tile)
        gained = 0
        if base is None:
            b.gaps.append(RuleGap("UNK-TILE-EXP", f"EXP reward of tile {tile.tile_id}",
                                  "this tile's reward pool is not catalogued"))
        else:
            b.base_exp = base
            gained = self._apply_war_merit(team, base, b)
            s.exp += gained
            events.append(f"+{gained} 远征令状经验" +
                          (f"（基础 {base} + 战勋 {b.war_merit_bonus_exp}）" if b.war_merit_bonus_exp else ""))
        if tile.badge_id:
            had_bagua = self.has_bagua(s)
            had_konoha = self.has_konoha_badge_set(s)
            s.collected_badges.add(tile.badge_id)
            events.append(f"获得徽章 {tile.badge_id}")
            if not had_bagua and self.has_bagua(s):
                events.append("八卦徽章集齐：粮草消耗 -20%")
            if not had_konoha and self.has_konoha_badge_set(s):
                events.append("木叶徽章集齐：征服积分获取 +10%")
        if tile.type == 202:
            s.defeated_bosses.add(tile.tile_id)
            boss = self.data.boss_by_tile[tile.tile_id]
            if boss.get("grants_teleport_scroll"):
                cap = self.data.movement_rules["teleport_scroll"]["max_per_season"]
                if s.teleport_scrolls < cap:
                    s.teleport_scrolls += 1
                    events.append("+1 时空间传送卷轴（6级首领）")
        if tile.type == 306:
            team.action_times = min(team.action_times + 1, self.data.season["max_action_storage"])
            food = self.camp_food(s.day)
            if food is None:
                b.gaps.append(RuleGap("UNK-CAMP-STAGE", "camp food for this day",
                                      "day is outside the configured season stages"))
            else:
                s.food += food
                events.append(f"远征营地：净 +1 行动次数，+{food} 粮草")
        if tile.type == 203 and tile.buff_id and self.track_trial_buffs:
            cap = self.data.buffs["max_buffs_per_team"]
            if len(team.buff_ids) < cap:
                team.buff_ids.append(tile.buff_id)
                events.append(f"试炼场增益 {tile.buff_id}")
            else:
                b.gaps.append(RuleGap("UNK-BUFF-REPLACE", "trial buff replacement at the 6 cap",
                                      "server-side"))
        # v21 ORDERING.  The buffs eligible to be spent by THIS occupation are
        # the ones the team already held when it began -- captured here, before
        # any tower grant, so a tower cannot pay for its own capture out of the
        # counter it is in the middle of handing over.
        #
        # The cost and reward halves were already right: `challenge_cost`,
        # `occupy_action_cost` and `_apply_war_merit` all run before this method
        # and all read the pre-action team.  Only the decrement was ordered
        # wrongly, which is why the symptom was a silent -1 on a fresh counter
        # (3511 迅疾 showing 4 of 5) and not a wrong Food or EXP number.
        held_before = list(team.strategic_buffs)
        if tile.type == 304:
            self._grant_strategic(s, team, tile, b, events)
        self._consume_strategic(team, b, events, eligible=held_before)
        return gained

    def _apply_war_merit(self, team: TeamState, base: int, b: CostBreakdown) -> int:
        wm = team.buff(WAR_MERIT)
        if not wm:
            b.final_exp = base
            return base
        # v12 35.C: 战勋 applies to every Rank EXP a MAP action produces, and to
        # nothing else. The client's own formula floors the bonus part only.
        pct = self._war_merit_percent
        total = base + (base * pct) // 100
        b.war_merit_bonus_exp = total - base
        b.final_exp = total
        return total

    def _grant_strategic(self, s: GameState, team: TeamState, tile: Tile,
                         b: CostBreakdown, events: list[str]) -> StrategicBuff | None:
        """Hand this tower's buff to the team.  Returns it, so the caller can
        keep it out of the same action's consumption."""
        entry = self.data.strategic_buff_for_tile(tile.tile_id)
        if entry is None:
            b.gaps.append(RuleGap(
                "UNK-TOWER-STRATEGIC-BUFF-MAP", f"strategic buff of watchtower {tile.tile_id}",
                "not in the v12 closed tower map"))
            return None
        granted = StrategicBuff(
            kind=entry["buff"], remaining=entry["count"],
            tower_level=entry["tower_level"], source_tile_id=tile.tile_id)
        team.strategic_buffs.append(granted)
        events.append(f"瞭望塔战略增益：{entry['buff']}（{entry['count']} 次）")
        return granted

    def _consume_teleport_buff(self, team: TeamState, b: CostBreakdown,
                               events: list[str]) -> None:
        """A 固定传送 hop spends one 战略增益 count.  USER-CONFIRMED.

        Every actual hop, an already-activated pair included -- which is the
        half the engine used to miss entirely, so a team ended a day holding one
        count more than the live game gave it (T2 finished Day 15 on 战勋1 where
        the game had 0).

        Routed through `_consume_strategic`, the same decrement every other
        consuming interaction uses, so the counter, the exhaustion event and the
        `strategic_buff_counts_used` breakdown all behave identically -- and the
        simulator's log and preview pick it up with no UI code of their own.

        `eligible` is not passed: a hop cannot grant a buff, so "held now" and
        "held when the action began" are the same list (the TRAIN caller passes
        None for exactly this reason).
        """
        if not self.policy.fixed_teleport.strategic_buff_counts_consumed:
            return
        self._consume_strategic(team, b, events)

    def _consume_strategic(self, team: TeamState, b: CostBreakdown, events: list[str],
                           *, eligible: list[StrategicBuff] | None = None) -> None:
        """One successful occupation consumes one count of every ACTIVE buff.

        "Active" means active *when the action began*.  `eligible` is the list
        the caller captured before any grant; under
        `BuffAcquisitionOrder.GRANT_AFTER_CONSUME` a buff not in it is skipped,
        because it did not exist while the occupation was being resolved.

        Object identity is the test rather than kind or count: two 迅疾 stacks
        from different towers are different counters, and matching on kind would
        let a newly captured Lv2 迅疾 absorb the decrement meant for the Lv1 one.

        `eligible=None` means "everything the team holds" and is what the
        non-tower callers (TRAIN) pass -- they cannot grant a buff, so the two
        readings coincide there.
        """
        pool = team.strategic_buffs
        if (eligible is not None
                and self.policy.buff_acquisition is BuffAcquisitionOrder.GRANT_AFTER_CONSUME):
            keep = {id(x) for x in eligible}
            pool = [x for x in team.strategic_buffs if id(x) in keep]
        consumed_kinds: set[str] = set()
        used = 0
        for buff in pool:
            # Same-kind stacks apply only one effect at a time (team.buff(kind)),
            # so they decrement sequentially (FIFO) rather than burning two stacks per step.
            if buff.remaining > 0 and buff.kind not in consumed_kinds:
                consumed_kinds.add(buff.kind)
                buff.remaining -= 1
                used += 1
                if buff.remaining == 0:
                    events.append(f"{buff.kind} 增益次数用尽")
        team.strategic_buffs = [x for x in team.strategic_buffs if x.remaining > 0]
        b.strategic_buff_counts_used = used

    def daily_action_restore(self, current: int) -> int:
        """The 05:00 Action grant for ONE unlocked team.

        `min(current + 6, 18)`, both numbers canonical
        (`season.daily_action_recovery`, `season.max_action_storage`).

        Exposed rather than inlined because the END_DAY *preview* has to show
        the user the same arithmetic the commit will perform, and a UI that
        recomputed `+6` itself would be a second implementation of a rule --
        which violates single-source-of-truth rule computation. Preview and commit call this.
        """
        return min(current + self.data.season["daily_action_recovery"],
                   self.data.season["max_action_storage"])

    def camp_food(self, day: int) -> int | None:
        """Camp food for a given season day (1-based) from the stage schedule."""
        stages = self.data.food_tents["camps"][0]["food_by_season_stage"]
        start = _date(self.data.season["begin_time_local"])
        cur = start + (day - 1)
        for st in stages:
            if _date(st["from"]) <= cur < _date(st["to"]):
                return st["food"]
        return None

    def _relevel(self, s: GameState, events: list[str]) -> None:
        new_level = self.level_for_exp(s.exp)
        if new_level != s.level:
            events.append(f"远征令状等级 {s.level} -> {new_level}")
            s.level = new_level
            self._apply_team_unlocks(s, events)

    def apply_purchased_exp(
        self,
        state: GameState,
        exp_gain: int,
        *,
        select_team: int | None = None,
    ) -> tuple[GameState, list[str]]:
        """Apply warrant-purchased EXP on a cloned state and resolve level/team unlocks."""
        if self.season_over(state):
            raise SeasonOver(
                f"season day {state.day} is past the {self.season_days}-day season; "
                "purchased EXP cannot be applied after season close")
        if exp_gain <= 0:
            raise ValueError(f"exp_gain must be positive, got {exp_gain}")
        after = state.clone()
        if select_team is not None:
            sel_team = after.team(select_team)
            if not sel_team.unlocked:
                raise ValueError(f"team {select_team} is not unlocked")
            after.current_team_id = select_team
        after.exp += exp_gain
        after.purchased_exp += exp_gain
        events: list[str] = []
        self._relevel(after, events)
        return after, events

    @staticmethod
    def clear_movement_caches() -> None:
        """Reset shared owned-territory movement caches before a fresh replay or season switch."""
        clear_reachable_cache()

    # ------------------------------------------------------------ day
    def end_day(self, state: GameState) -> ApplyResult:
        """Roll over to the next 05:00.

        Two ways this can end, and the difference is the whole of V36:

        * an ORDINARY day rolls into the next one and pays `DAILY_EVENT_ORDER`
          -- see `_ordinary_rollover`;
        * the LAST day of the season closes it and pays nothing at all -- see
          `_close_season`. Season day 90 is the final playable day, so there is
          no day 91 to be granted Food, Actions or a patrol flag for.

        Two things the ordinary path must get right, and both used to be wrong:

        * the Food grant reads the level held **at this instant**.  EXP claimed
          later today cannot top it up; it only raises tomorrow's.  So the grant
          is computed here, once, and never revisited.
        * the weekly refresh sits on **Monday 05:00**, which for an S24 season
          opening on a Friday is season day 4, not day 8.  Unclaimed items
          expire there; they do not roll into the next cycle.
        """
        if self.season_over(state):
            raise SeasonOver(
                f"season day {state.day} is past the {self.season_days}-day season; "
                "there is no further 05:00 to roll over to")
        if state.day >= self.season_days:
            return self._close_season(state.clone())
        return self._ordinary_rollover(state.clone())

    def rollover_as_pre_v36(self, state: GameState) -> ApplyResult:
        """The pre-V36 rollover, for reading historical artifacts ONLY.

        Before V36 `end_day` paid the four 05:00 operations at every boundary,
        including the one out of season day 90 -- so a Day90 artifact published
        by V33, V34 or V35 recorded a final state holding a Day91 Food grant,
        Day91 Actions and a Day91 patrol flag. Those files are the project's
        official routes and are preserved byte for byte, which means something
        has to be able to reproduce the state digest they recorded.

        This is that something, and it is nothing else. It is not a game
        transition and no solver, planner or simulator path may call it:
        `solver.result.SolverResult.replay` uses it to PROVE that a pre-V36
        artifact differs from the current rules in exactly the phantom grant and
        in nothing else, which is a stronger check than skipping the comparison
        would be. `tests/test_v36_terminal_boundary.py` pins that it has no
        other caller.
        """
        return self._ordinary_rollover(state.clone())

    def _ordinary_rollover(self, s: GameState) -> ApplyResult:
        """05:00 into an ordinary next day: the four grants, in order."""
        events: list[str] = []
        log = EventLog()
        s.day += 1
        s.day_phase = DayPhase.AFTER_DAILY_GRANT
        log.add(EventKind.DAY_ROLLOVER, s.day, f"05:00 第 {s.day} 天")

        # -- WEEKLY_REFRESH ------------------------------------------------
        new_cycle = self.calendar.cycle_of(s.day)
        if new_cycle != s.weekly_cycle:
            expired = s.weekly_exp_remaining()
            s.weekly_cycle = new_cycle
            s.weekly_pool = self.weekly_plan.fresh_pool()
            detail = (f"周任务刷新（周期 {new_cycle}）"
                      + (f"；上周未领取 {expired} EXP 作废" if expired else ""))
            events.append(detail)
            log.add(EventKind.WEEKLY_REFRESH, s.day, detail, amount=expired)

        # -- DAILY_FOOD_GRANT (reads the level held right now) -------------
        row = self.data.level_row(s.level)
        s.food += row["daily_food"]
        log.add(EventKind.DAILY_FOOD_GRANT, s.day,
                f"+{row['daily_food']} 粮草", level_used=s.level, amount=row["daily_food"])

        # -- ACTION_RESTORE ------------------------------------------------
        # v22 USER_CONFIRMED: the 05:00 grant is ADDITIVE and it BANKS.
        #
        #     new = min(old + 6, 18)
        #
        # It used to read `min(max(old, 6), 18)` -- "top up to at least 6" --
        # which is wrong in both directions at once. It DISCARDED unspent
        # Actions (5 became 6, not 11) and it never accumulated (12 stayed 12
        # instead of reaching the 18 cap). Both were invisible while every day
        # happened to end at 0, which is exactly how it survived to here: the
        # user hand-playing a real route ended Day 3 on 5 because 迅疾 waived two
        # occupations, and Day 4 opened on 6 where the game shows 11.
        #
        # This is the single production path for the daily grant. `_apply_team_unlocks`
        # gives a NEW team its spawn Actions, and 远征营地 adds one on occupation;
        # neither is a daily reset and neither overwrites this.
        recover = self.data.season["daily_action_recovery"]
        cap = self.data.season["max_action_storage"]
        for team in s.teams:
            # A locked team accrues nothing. It does not exist yet, so there is
            # no counter to add to -- and when it spawns it starts at its spawn
            # value, never at a backlog of the days it was absent for.
            if not team.unlocked:
                continue
            before = team.action_times
            team.action_times = self.daily_action_restore(before)
            team.dispose_times = self.data.season["daily_team_reconfigure_times"]
            capped = "（已达上限）" if team.action_times == cap and before + recover > cap else ""
            log.add(EventKind.ACTION_RESTORE, s.day,
                    f"行动次数 {before} + {recover} -> {team.action_times}{capped}",
                    team_id=team.team_id, amount=team.action_times)

        # -- DAILY_FLAG_RESET ----------------------------------------------
        s.daily_patrol_flags = 1
        log.add(EventKind.DAILY_FLAG_RESET, s.day, "每日巡逻令旗 +1")

        events.append(f"第 {s.day} 天：+{row['daily_food']} 粮草（{s.level} 级，按此刻等级发放），"
                      f"行动次数恢复至 {recover}（上限 {cap}），巡逻令旗 +1")
        s.log.extend(events)
        # The grants commute. Their presentation order is documented in events.py
        # and leaves no unresolved cost or effect.
        res = ApplyResult(s, Action(ActionKind.END_DAY), 0, 0, 0, [], events)
        res.day_events = log
        return res

    def _close_season(self, s: GameState) -> ApplyResult:
        """The 05:00 that ends the season, applying NONE of the daily grants.

        V36 defect fix. `end_day` used to be a single path: every rollover
        advanced the day and then paid the four 05:00 operations, including the
        one out of season day 90. A Day90 route therefore finished on a state
        that held a Day91 Food grant, a Day91 Action restore and a Day91 patrol
        flag -- resources for a day the season does not contain
        (`canonical/season.json`: 2026/6/12 05:00 -> 2026/9/10 05:00, 90 days).

        It never moved the objective, which is why it survived: Rank EXP, gold
        boxes, accessories and weekly grind are all unaffected by Food or
        Actions, so the score was right while the reported *state* was not, and
        every "leftover Food" figure in a Day90 artifact was 1600 too high.
        It also made the last day's arithmetic unfalsifiable -- a Day90 tail
        that spent Food down to 2 looked like it ended on 1,602.

        The day counter still advances, because that is how a horizon is
        detected as terminal and how `season_over` reads. What it advances INTO
        is a closed season, not day 91: nothing is granted, nothing resets, and
        `legal_actions` returns nothing there.
        """
        s.day += 1
        # Nothing was granted, so the state is not "after this day's grant".
        # BEFORE_DAILY_GRANT is the honest reading and it is what stops any
        # consumer from crediting a grant that the season never paid.
        s.day_phase = DayPhase.BEFORE_DAILY_GRANT
        log = EventLog()
        detail = (f"05:00 赛季结束（第 {self.season_days} "
                  f"天为最后一个可行动日）")
        log.add(EventKind.SEASON_END, s.day, detail)
        events = [detail + "：无粮草发放，"
                  "无行动次数恢复，无巡逻令旗"]
        s.log.extend(events)
        res = ApplyResult(s, Action(ActionKind.END_DAY), 0, 0, 0, [], events)
        res.day_events = log
        return res

    def season_over(self, state: GameState) -> bool:
        """Is this state past the last playable season day?

        True exactly when `state.day > season_days`. Such a state is the
        season's terminal reading: no action is legal from it and no further
        rollover exists.
        """
        return int(state.day) > self.season_days

    def day_event_order(self, state: GameState | None = None) -> tuple[EventKind, ...]:
        """Which 05:00 operations the NEXT `end_day` from `state` will apply.

        Without a state this answers for an ordinary day, which is what every
        caller before V36 meant. With one it also answers for the boundary, and
        the two answers are different tuples rather than the same tuple with a
        footnote.
        """
        if state is not None and int(state.day) >= self.season_days:
            return SEASON_END_EVENT_ORDER
        return DAILY_EVENT_ORDER

    # ------------------------------------------------------------ helpers
    def level_for_exp(self, exp: int) -> int:
        per = self.data.levels["exp_per_level"]
        max_lv = int(
            self.data.season.get("raw_config_row", {}).get("advancedEndLevel")
            or self.data.levels.get("levels_beyond_config", {}).get("advanced_end_level")
            or 9999
        )
        return min(exp // per + 1, max_lv)

    def exp_for_level(self, level: int) -> int:
        return (level - 1) * self.data.levels["exp_per_level"]

    def _apply_team_unlocks(self, s: GameState, events: list[str]) -> None:
        for entry in self.data.teams["unlock_levels"]:
            idx = entry["team_index"]
            if s.level < entry["unlock_level"]:
                continue
            existing = next((t for t in s.teams if t.team_id == idx), None)
            if existing is not None and existing.unlocked:
                continue
            anchor = s.team(s.current_team_id)
            if not anchor.unlocked:
                raise ValueError(f"anchor team {s.current_team_id} is not unlocked")
            if existing is None:
                existing = TeamState(team_id=idx, tile_id=anchor.tile_id, action_times=0)
                s.teams.append(existing)
            existing.unlocked = True
            existing.tile_id = anchor.tile_id
            existing.action_times = self.data.teams["new_team_spawn_actions"]
            existing.dispose_times = self.data.season["daily_team_reconfigure_times"]
            events.append(
                f"解锁队伍 {idx}（{entry['unlock_level']} 级），出生于当前选中队伍所在地块 "
                f"{anchor.tile_id}")

    def unresolved_rules(self) -> list[dict]:
        return self.data.unknowns["unknowns"]

    def missing_inputs(self) -> list[RuleGap]:
        """Solver inputs that are not rules but are not supplied either.

        Empty since v14 37.A: the weekly pool turned out to be fixed across
        weeks and to normalise to five interchangeable 100-EXP units, so it is
        canonical data rather than a per-cycle reading the user has to take.
        """
        return []

    def confidence_notes(self) -> dict[str, str]:
        """Everything a result computed by this engine depends on but cannot prove."""
        notes = dict(self.policy.confidence_notes())
        notes["MOVEMENT_MODEL"] = (
            f"{self.movement_model.label}: " +
            ", ".join(f"{k}={v}" for k, v in self.movement_model.confidence_notes().items()))
        notes["WEEKLY_POOL"] = (
            f"{self.weekly_plan.policy} {list(self.weekly_plan.items)} "
            f"({self.weekly_plan.status})")
        return notes


def _date(text: str) -> int:
    """'2026/6/12 5:00' or '2026-06-12 05:00' -> ordinal day number."""
    import datetime
    t = text.replace("/", "-").split(" ")[0]
    y, m, d = (int(x) for x in t.split("-"))
    return datetime.date(y, m, d).toordinal()


def _weekday(text: str) -> int:
    """Weekday of a config date string, Monday = 0.

    S24 opens Friday 2026-06-12, so the first weekly cycle is a three-day stub
    and the first Monday refresh lands on season day 4.  Deriving this from the
    configured `beginTime` keeps the boundary right for any season rather than
    baking in S24's offset.
    """
    import datetime
    return datetime.date.fromordinal(_date(text)).weekday()


def _hex_dist_rowcol(r1: int, c1: int, r2: int, c2: int) -> int:
    """Hex lattice distance on odd/even-column staggered expedition grids."""
    def to_cube(row: int, col: int) -> tuple[int, int, int]:
        x = col
        z = row - (col + (col & 1)) // 2
        return x, -x - z, z
    ax, ay, az = to_cube(r1, c1)
    bx, by, bz = to_cube(r2, c2)
    return max(abs(ax - bx), abs(ay - by), abs(az - bz))
