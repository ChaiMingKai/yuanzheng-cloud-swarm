"""Pure serialization and replay compatibility types for Simulator route playback."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, make_dataclass
import hashlib, json, re
from pathlib import Path
from typing import Any
from rules_engine.engine import SUPPLY, SWIFT, WAR_MERIT, RulesEngine
from rules_engine.movement import MovementFamily, default_movement_model
from rules_engine.policy import FixedTeleportFirstUse, FixedTeleportPolicy, RulePolicy, SwiftZeroPolicy, TradeReleveling
from rules_engine.state import Action, ActionKind, GameState
from rules_engine.weekly import WEEKLY_POLICIES

SCHEMA_VERSION, ROUTE_INDEX_NAME = 3, "ROUTES.json"
ROUTE_HEADER_BYTES = 16384
TERMINAL_PRE_V36, TERMINAL_SEASON_CLOSE = "PRE_V36_DAY91_GRANT", "V36_SEASON_CLOSE"
LOCAL_HORIZON_BENCHMARK, SEASON_TERMINAL_LEXICOGRAPHIC = "LOCAL_HORIZON_BENCHMARK", "SEASON_TERMINAL_LEXICOGRAPHIC"
BEST_FOUND, CONDITIONAL, INTERRUPTED_BEST_FOUND = "BEST_FOUND", "CONDITIONAL", "INTERRUPTED_BEST_FOUND"
PROVEN_STATUSES = ("LOCAL_HORIZON_PROVEN_OPTIMAL", "SEASON_PRIMARY_PROVEN_OPTIMAL", "SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL")
STATUSES = (*PROVEN_STATUSES, BEST_FOUND, CONDITIONAL, INTERRUPTED_BEST_FOUND)
SEARCH_RESULT, FEASIBLE_SEED = "SEARCH_RESULT", "FEASIBLE_SEED"
_HEADER_FIELDS = (
    ("schema_version", re.compile(rb'"schema_version"\s*:\s*(\d+)'), int),
    ("run_id", re.compile(rb'"run_id"\s*:\s*"([^"]*)"'), lambda b: b.decode("utf-8", "replace")),
    ("horizon_days", re.compile(rb'"horizon_days"\s*:\s*(\d+)'), int),
    ("best_rank_exp", re.compile(rb'"best_rank_exp"\s*:\s*(-?\d+)'), int),
    ("status", re.compile(rb'"status"\s*:\s*"([^"]*)"'), lambda b: b.decode("utf-8", "replace")),
    ("artifact_kind", re.compile(rb'"artifact_kind"\s*:\s*"([^"]*)"'), lambda b: b.decode("utf-8", "replace")),
)
_STEP_TUPLE_KEYS = ("movement_path", "occupied_added", "weekly_pool_before", "weekly_pool_after", "events", "accessory_tiles_taken")
_RES_TUPLE_KEYS = ("season_day_range", "notes", "best_vector", "bound_vector", "gold_boxes_collected", "accessory_tiles_collected")


class ResultError(ValueError): """Malformed or unsupported solver result artifact."""
class ReplayMismatch(ResultError): """Replayed action trace diverged from recorded digest or EXP."""


@dataclass(frozen=True)
class SensitivityFinding:
    unknown_id: str; load_bearing: bool; method: str; detail: str; configurations: tuple[str, ...] = (); values: tuple[int, ...] = ()
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SensitivityFinding:
        return cls(**{**d, "configurations": tuple(d.get("configurations") or ()), "values": tuple(d.get("values") or ())})


class _StepMixin:
    def to_dict(self) -> dict[str, Any]:
        d = {**asdict(self), **{k: list(getattr(self, k)) for k in _STEP_TUPLE_KEYS}, "team_positions_after": [list(x) for x in self.team_positions_after]}
        if d["team_unlocked"] is not None: d["team_unlocked"] = list(d["team_unlocked"])
        return d
    @classmethod
    def from_dict(cls, d: dict[str, Any]):
        row = {**d, **{k: tuple(d.get(k) or ()) for k in _STEP_TUPLE_KEYS}, "team_positions_after": tuple(tuple(x) for x in (d.get("team_positions_after") or ()))}
        if row.get("team_unlocked") is not None: row["team_unlocked"] = tuple(row["team_unlocked"])
        if set(row) != set(cls.__dataclass_fields__): raise ResultError("replay step fields mismatch")
        return cls(**row)


ReplayStep = make_dataclass("ReplayStep", (
    "index day day_phase event action_kind movement_family team_id selected_team_id source_tile target_tile movement_path movement_steps "
    "move_food challenge_food food_delta food_before food_after action_before action_after action_spent action_waived_by_swift swift_before "
    "swift_after supply_before supply_after war_merit_before war_merit_after strategic_buff_counts_used weekly_claim_amount weekly_pool_before "
    "weekly_pool_after weekly_claimed_total_after conquest_points_before conquest_points_after merchant_tile accessory_tiles_taken "
    "gold_box_count_after accessory_count_after exp_before exp_delta exp_after exp_base exp_war_merit_bonus level_before level_after "
    "occupied_before occupied_added occupied_after teleport_scrolls_before teleport_scrolls_after flying_used fixed_teleport_used "
    "teleport_group_activated team_unlocked position_after team_positions_after events movement_confidence state_digest"
).split(), bases=(_StepMixin,), frozen=True)


class _ResultMixin:
    gap = property(lambda s: s.upper_bound - s.best_rank_exp)
    relative_gap = property(lambda s: round(s.gap / s.upper_bound, 6) if s.upper_bound else None)
    step_count = property(lambda s: len(s.steps))
    primary_gap_zero = property(lambda s: s.search_complete and not s.interrupted and s.best_rank_exp == s.upper_bound)
    lexicographic_gap_zero = property(lambda s: s.primary_gap_zero and s.tie_exploration)
    is_seed = property(lambda s: s.artifact_kind == FEASIBLE_SEED)
    weekly_exp = property(lambda s: s.weekly_claimed_total)
    non_weekly_exp = property(lambda s: s.best_rank_exp - s.weekly_claimed_total)
    is_season_objective = property(lambda s: s.objective_kind == SEASON_TERMINAL_LEXICOGRAPHIC)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), **{k: list(getattr(self, k)) for k in _RES_TUPLE_KEYS}, "steps": [s.to_dict() for s in self.steps],
                "sensitivity": [{**asdict(f), "configurations": list(f.configurations), "values": list(f.values)} for f in self.sensitivity]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]):
        if not isinstance(d, dict) or d.get("schema_version") != SCHEMA_VERSION: raise ResultError("unsupported solver result")
        for req in ("run_id", "best_rank_exp", "upper_bound", "search_complete", "status", "actions", "steps", "final_state_digest"):
            if req not in d: raise ResultError(f"solver result missing {req!r}")
        if d["status"] not in STATUSES: raise ResultError(f"unknown status {d['status']!r}")
        kw = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        for k in ("policies", "features", "unresolved_dependencies", "stats", "objective", "fingerprints", "seed_info"): kw[k] = dict(d.get(k) or {})
        for k in _RES_TUPLE_KEYS: kw[k] = tuple(d.get(k) or (1, d.get("horizon_days", 0)) if k == "season_day_range" else (d.get(k) or ()))
        kw.update(search_complete=bool(d["search_complete"]), tie_exploration=bool(d.get("tie_exploration", False)), interrupted=bool(d.get("interrupted", False)),
                  actions=tuple(dict(a) for a in d["actions"]), steps=tuple(ReplayStep.from_dict(s) for s in d["steps"]),
                  sensitivity=tuple(SensitivityFinding.from_dict(x) for x in (d.get("sensitivity") or ())),
                  weekly_analysis=tuple(dict(x) for x in (d.get("weekly_analysis") or ())), terminal_semantics=d.get("terminal_semantics", TERMINAL_PRE_V36))
        out = cls(**kw)
        if len(out.actions) != len(out.steps): raise ResultError("actions/steps length mismatch")
        return out
    def to_json(self, **kw: Any) -> str: return json.dumps(self.to_dict(), ensure_ascii=False, indent=1, **kw)
    def save(self, path: Path | str) -> Path:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(self.to_json(), encoding="utf-8"); return p
    @classmethod
    def load(cls, path: Path | str):
        try: return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc: raise ResultError(f"invalid JSON: {exc}") from exc
    def decoded_actions(self) -> tuple[Action, ...]: return tuple(decode_action(a) for a in self.actions)
    def replay(self, engine: RulesEngine, *, start: GameState | None = None, verify: bool = True) -> list[GameState]:
        state = start.clone() if start is not None else engine.initial_state(self.start_tile or None, starting_food=self.starting_food or None)
        states = [state]
        for i, act in enumerate(self.decoded_actions()):
            prev = state
            try: state = engine.end_day(state).state if act.kind is ActionKind.END_DAY else engine.apply(state, act, amount=act.amount).state
            except Exception as exc: raise ReplayMismatch(f"step {i + 1} ({act}) failed: {exc}") from exc
            states.append(state)
            if verify and state_digest(state) != self.steps[i].state_digest and not self._stale_close(engine, i, prev, self.steps[i].state_digest):
                raise ReplayMismatch(f"step {i + 1} digest mismatch")
        if verify:
            if state.exp != self.best_rank_exp: raise ReplayMismatch(f"replay EXP {state.exp} != {self.best_rank_exp}")
            if state_digest(state) != self.final_state_digest and not self._stale_close(engine, len(states) - 2, states[-2], self.final_state_digest):
                raise ReplayMismatch("final state digest mismatch")
        return states
    def _stale_close(self, engine: RulesEngine, idx: int, prev: GameState | None, stored: str) -> bool:
        return (self.terminal_semantics == TERMINAL_PRE_V36 and prev is not None and idx == len(self.steps) - 1
                and int(prev.day) == engine.season_days and state_digest(engine.rollover_as_pre_v36(prev).state) == stored)

SolverResult = make_dataclass("SolverResult", [
    *"run_id horizon_days season_day_range starting_food start_tile best_rank_exp upper_bound search_complete status status_reason actions steps".split(),
    *[(k, dict, field(default_factory=dict)) for k in ("policies", "features", "unresolved_dependencies", "stats", "objective", "fingerprints", "seed_info")],
    *[(k, tuple, ()) for k in ("sensitivity", "notes", "best_vector", "bound_vector", "gold_boxes_collected", "accessory_tiles_collected", "weekly_analysis")],
    *[(k, int, 0) for k in ("peak_memory_bytes", "gold_box_metric", "accessory_metric", "weekly_claimed_total")],
    *[(k, str, "") for k in ("final_state_digest", "verdict", "generated_at", "stop_reason")],
    ("schema_version", int, SCHEMA_VERSION), ("objective_kind", str, LOCAL_HORIZON_BENCHMARK), ("tie_exploration", bool, False),
    ("interrupted", bool, False), ("artifact_kind", str, SEARCH_RESULT), ("terminal_semantics", str, TERMINAL_SEASON_CLOSE),
], bases=(_ResultMixin,))

def state_digest(state: GameState) -> str:
    d = state.to_dict(); d.pop("log", None)
    return hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
def encode_action(a: Action) -> dict[str, Any]:
    return {"kind": a.kind.value, "team_id": a.team_id, "target_tile_id": a.target_tile_id, "family": a.family.value if a.family else None, "amount": a.amount}
def decode_action(d: dict[str, Any]) -> Action:
    try: return Action(ActionKind(d["kind"]), d.get("team_id", 0), d.get("target_tile_id"), MovementFamily(d["family"]) if d.get("family") else None, d.get("amount"))
    except (KeyError, ValueError) as exc: raise ResultError(f"invalid action record {d!r}: {exc}") from exc
def _tf(state: GameState, tid: int | None, fn) -> int | None:
    return next((fn(t) for t in state.teams if t.team_id == tid), None) if tid is not None else None

def build_step(index: int, engine: RulesEngine, before: GameState, after: GameState, action: Action, res: Any, *, accessory_tiles: frozenset[int] | None = None) -> ReplayStep:
    acc = frozenset(engine.data.accessory_tile_ids) if accessory_tiles is None else accessory_tiles
    b, tid = res.breakdown, (action.team_id if action.kind not in (ActionKind.END_DAY, ActionKind.CLAIM_WEEKLY) else None)
    spawned = [t for t in after.teams if t.team_id not in {x.team_id for x in before.teams}]
    activated = sorted(set(after.activated_teleport_groups) - set(before.activated_teleport_groups))
    is_move = action.kind in (ActionKind.MOVE, ActionKind.TELEPORT, ActionKind.SCROLL_TELEPORT)
    added = tuple(sorted(set(after.occupied_tiles) - set(before.occupied_tiles)))
    return ReplayStep(
        index, before.day, before.day_phase.value, "DAY_BOUNDARY" if action.kind is ActionKind.END_DAY else "ACTION", action.kind.value,
        (b.movement_family.value if b and b.movement_family else None), tid, before.current_team_id, _tf(before, tid, lambda t: t.tile_id),
        action.target_tile_id, tuple(b.move_path) if b else (), b.move_steps if b else 0, (b.final_move if b and is_move else None),
        (b.final_challenge if b and not is_move and b.final_challenge else None), after.food - before.food, before.food, after.food,
        _tf(before, tid, lambda t: t.action_times), _tf(after, tid, lambda t: t.action_times), res.actions_spent, bool(b.action_waived_by_swift) if b else False,
        _tf(before, tid, lambda t: t.buff_remaining(SWIFT)), _tf(after, tid, lambda t: t.buff_remaining(SWIFT)),
        _tf(before, tid, lambda t: t.buff_remaining(SUPPLY)), _tf(after, tid, lambda t: t.buff_remaining(SUPPLY)),
        _tf(before, tid, lambda t: t.buff_remaining(WAR_MERIT)), _tf(after, tid, lambda t: t.buff_remaining(WAR_MERIT)),
        (b.strategic_buff_counts_used if b else 0), (action.amount if action.kind is ActionKind.CLAIM_WEEKLY else None), tuple(before.weekly_pool), tuple(after.weekly_pool),
        after.weekly_claimed_total, before.conquest_points, after.conquest_points,
        (action.target_tile_id if action.kind is ActionKind.TRADE else (sorted(set(after.traded_merchants) - set(before.traded_merchants)) or [None])[0]),
        tuple(sorted(set(added) & acc)), len(after.traded_merchants), len(set(after.occupied_tiles) & acc), before.exp, after.exp - before.exp, after.exp,
        (b.base_exp if b and b.base_exp else None), (b.war_merit_bonus_exp if b and b.war_merit_bonus_exp else None), before.level, after.level,
        len(before.occupied_tiles), added, len(after.occupied_tiles), before.teleport_scrolls, after.teleport_scrolls,
        action.kind is ActionKind.SCROLL_TELEPORT, action.kind is ActionKind.TELEPORT, (activated[0] if activated else None),
        ((spawned[0].team_id, spawned[0].tile_id) if spawned else None), _tf(after, tid, lambda t: t.tile_id),
        tuple((t.team_id, t.tile_id) for t in after.teams), tuple(res.events), (b.movement_confidence if b else ""), state_digest(after),
    )

def rules_fingerprint(engine: RulesEngine) -> dict[str, str]:
    from rules_engine.data import CANONICAL_DIR
    files, h = sorted(CANONICAL_DIR.glob("*.json")), hashlib.sha256()
    for f in files: h.update(f.name.encode("utf-8")); h.update(hashlib.sha256(f.read_bytes()).digest())
    pol = json.dumps({"movement_model": engine.movement_model.label, "swift_zero": engine.policy.swift_zero.value, "weekly": engine.weekly_plan.policy,
                      "weekly_items": list(engine.weekly_plan.items), "buff_acquisition": engine.policy.buff_acquisition.value, "trade_relevel": engine.policy.trade_relevel.value}, sort_keys=True, ensure_ascii=False)
    return {"canonical_sha256": h.hexdigest(), "canonical_files": str(len(files)), "rules_sha256": hashlib.sha256(pol.encode("utf-8")).hexdigest(), "schema_version": str(SCHEMA_VERSION)}

def engine_for(result: SolverResult, data=None) -> RulesEngine:
    p = result.policies
    try:
        swift, weekly = SwiftZeroPolicy(p.get("swift_zero", SwiftZeroPolicy.ALLOW_IF_ACTION_PLUS_SWIFT_GT_ZERO.value)), WEEKLY_POLICIES[p.get("weekly", "GUARANTEED")]
        tp_use, relevel = FixedTeleportFirstUse(p.get("fixed_teleport", FixedTeleportFirstUse.BLOCKED_UNKNOWN.value)), TradeReleveling(p.get("trade_relevel", TradeReleveling.PRE_V38_TRADE_DOES_NOT_RELEVEL.value))
    except (KeyError, ValueError) as exc: raise ResultError(f"unsupported policy: {exc}") from exc
    if tp_use is not FixedTeleportFirstUse.BLOCKED_UNKNOWN: raise ResultError("artifact uses a SCENARIO fixed-teleport policy")
    label, no_otm = p.get("movement_model", "OWN_TERRITORY_STANDARD"), ("NO_OWN_TERRITORY_MOVE_RETIRED_V13_READING", "V16_NO_OWN_TERRITORY_MOVE_RETIRED_V13_READING")
    if label not in ("OWN_TERRITORY_STANDARD", "V17_GRID_JUMP_DISABLED", *no_otm): raise ResultError(f"unsupported movement model {label!r}")
    policy = RulePolicy(swift_zero=swift, fixed_teleport=FixedTeleportPolicy(), trade_relevel=relevel)
    return RulesEngine(data, policy=policy, movement_model=default_movement_model(fixed_teleport=policy.fixed_teleport, own_territory_move=label not in no_otm), weekly_plan=weekly)

def route_header(path: Path | str) -> dict[str, object] | None:
    try:
        with Path(path).open("rb") as h: head = h.read(ROUTE_HEADER_BYTES)
    except OSError: return None
    out = {n: cast(m.group(1)) for n, pat, cast in _HEADER_FIELDS if (m := pat.search(head)) is not None}
    return out if out.get("schema_version") == SCHEMA_VERSION else None

def route_index(directory: Path | str) -> dict[str, dict]:
    try: routes = json.loads((Path(directory) / ROUTE_INDEX_NAME).read_text(encoding="utf-8")).get("routes")
    except (OSError, json.JSONDecodeError): return {}
    return {str(k): v for k, v in routes.items() if isinstance(v, dict)} if isinstance(routes, dict) else {}

def route_label(path: Path | str, *, header: dict[str, object] | None = None, entry: dict | None = None) -> str:
    p, hdr, ent = Path(path), (header if header is not None else route_header(path)), (entry or {})
    if not hdr: return p.name
    bits = [str(ent["label"]) if ent.get("label") else p.name]
    if isinstance(hdr.get("best_rank_exp"), int): bits.append(f"{hdr['best_rank_exp']:,} EXP")
    if isinstance(ent.get("status"), str) and ent["status"]: bits.append(ent["status"].replace("_", " "))
    return "  —  ".join(bits)
