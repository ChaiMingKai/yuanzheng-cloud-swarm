"""Universal v2 Map-Agnostic Core: MapModel, SimSession, StrictZeroSeedGuard, Dual-Weekly Exporter.

100% map-agnostic: every landmark, cost, buff, camp stage, portal, and leaf is
derived dynamically from `make_season_engine(season_id)`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import builtins
from collections import Counter, defaultdict, deque
import heapq
import json
from pathlib import Path
import re
import sys
from typing import Any

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import (
    Action,
    ActionKind,
    MovementFamily,
    RULES_ENGINE_SEAL_VERSION,
    POLICY_GUARANTEED,
    POLICY_OPTIMISTIC_100,
    RulesEngine,
)
from rules_engine.season_adapter import (
    apply_buy_level,
    detect_route_weekly_plan,
    load_season_expedition_data,
    make_season_engine,
    parse_txt_route_actions,
    season_rule_policy,
    verify_universal_route,
)
from solver.core.scenario import Scenario
from solver.core.economics import liquid_points, merchant_price, projected_food
from solver.core.mobility import can_land, flight_targets, walking_family
from solver.core.transitions import can_take_trial
from solver.core.ledger import _season_stage_cutoffs, _tile_post_bagua_cost_and_exp

_CONFIRMED_PLAYABLE_RE = re.compile(r"USER_CONFIRMED_(\d+)_PLAYABLE_DAYS")


def resolve_playable_days(
    season_id: int,
    data: Any | None = None,
    playable_days: int | None = None,
) -> tuple[int, int]:
    """Return ``(playable_days, calendar_window_days)`` from explicit override or season metadata."""
    if data is None:
        data = load_season_expedition_data(season_id)
    season_meta = data.season
    calendar_days = int(season_meta.get("calendar_window_days") or season_meta.get("duration_days", 90))
    if playable_days is not None:
        resolved = int(playable_days)
        if resolved <= 0:
            raise ValueError(f"playable_days must be positive, got {resolved}")
        return resolved, calendar_days

    status_path = ROOT / "season_data" / f"s{int(season_id)}" / f"S{int(season_id)}_STATUS.json"
    if status_path.is_file():
        try:
            status_doc = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status_doc = {}
        if isinstance(status_doc, dict):
            if isinstance(status_doc.get("playable_days"), int):
                return int(status_doc["playable_days"]), calendar_days
            sdf = status_doc.get("server_dynamic_fields", {})
            if isinstance(sdf, dict):
                if isinstance(sdf.get("playable_days"), int):
                    return int(sdf["playable_days"]), calendar_days
                for val in sdf.values():
                    m = _CONFIRMED_PLAYABLE_RE.search(str(val))
                    if m:
                        return int(m.group(1)), calendar_days
    return calendar_days, calendar_days


def make_solver_engine(
    season_id: int = 24,
    *,
    playable_days: int | None = None,
    start_grid_override: int | None = None,
    starting_food: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
    weekly_plan=POLICY_OPTIMISTIC_100,
) -> RulesEngine:
    """Build a sealed RulesEngine whose playable horizon respects ``playable_days`` vs ``calendar_window_days``."""
    RulesEngine.clear_movement_caches()
    data = load_season_expedition_data(
        season_id,
        start_grid_override=start_grid_override,
        tower_buff_override=tower_buff_override,
    )
    p_days, cal_days = resolve_playable_days(season_id, data, playable_days=playable_days)
    if starting_food is not None:
        if starting_food < 0:
            raise ValueError("Negative starting food")
        # The loader returns private scenario data. Keep all initial_state() callers consistent.
        from copy import deepcopy
        data.levels = deepcopy(data.levels)
        data.levels["initial_state_day1"]["starting_food"]["value"] = starting_food
    data.season["calendar_window_days"] = cal_days
    data.season["playable_days"] = p_days
    data.season["duration_days"] = p_days
    pol, _ = season_rule_policy(season_id)
    eng = RulesEngine(data, policy=pol, weekly_plan=weekly_plan)
    eng.playable_days = p_days
    eng.calendar_window_days = cal_days
    return eng


def scenario_snapshot(eng: RulesEngine, purchase_exp: int) -> dict[str, Any]:
    """JSON-stable opening and strategic rules used to compare score records.

    Read the resolved per-tile gains, including overrides. A level determines
    the duration of a grant and does not identify its kind.
    """
    start = eng.initial_state()
    policy = eng.policy.fixed_teleport
    towers = {}
    for tile in sorted(eng.data.watchtower_by_tile):
        grant = eng.data.strategic_buff_for_tile(tile)
        towers[str(tile)] = [grant["buff"], int(grant["count"])]
    return {
        "engine_seal": RULES_ENGINE_SEAL_VERSION,
        "map_id": eng.data.map["map_id"],
        "start_tile": start.team(0).tile_id,
        "initial_food": start.food,
        "purchase_exp": purchase_exp,
        "days": eng.season_days,
        "weekly_exp": eng.weekly_plan.total,
        "towers": towers,
        "merit_percent": eng._war_merit_percent,
        "supply_modifier": eng._supply_challenge,
        "portal": {
            "near": policy.activates_near_endpoint_as_occupied,
            "remote": policy.activates_remote_endpoint_as_occupied,
            "charges": policy.strategic_buff_counts_consumed,
        },
    }


def verify_solver_route(
    route_path: str | Path,
    *,
    season_id: int = 23,
    purchase_exp: int = 0,
    playable_days: int | None = None,
    start_grid_override: int | None = None,
    starting_food: int | None = None,
    tower_buff_override: dict[int, str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Strictly replay and verify a route under the sealed RulesEngine with explicit ``playable_days``."""
    path = Path(route_path)
    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    weekly_plan = detect_route_weekly_plan(raw_lines)
    resolved_start_grid = start_grid_override
    eng = make_solver_engine(
        season_id,
        playable_days=playable_days,
        starting_food=starting_food,
        start_grid_override=resolved_start_grid,
        tower_buff_override=tower_buff_override,
        weekly_plan=weekly_plan,
    )
    data = eng.data
    s = eng.initial_state()

    total_otm_food = 0
    otm_by_day: Counter[int] = Counter()
    purchased_so_far = 0
    rollover_food = 0
    bagua_day = None
    pre_bagua_occupies = 0
    war_merit_bonus = 0
    camp_food = 0

    day_positions: list[tuple[int, int, int]] = []
    action_idx = 0
    for line_no, raw in enumerate(raw_lines, 1):
        stripped = raw.lstrip("\ufeff").strip()
        if not stripped:
            continue
        if stripped.startswith("Day"):
            day_positions.append((action_idx, line_no, int(stripped[3:].split()[0].rstrip(":"))))
        elif stripped.startswith("#"):
            if "[BUY_LEVEL" in stripped or "[Warrant Purchase]" in stripped:
                action_idx += 1
        else:
            action_idx += 1
    parsed_actions = parse_txt_route_actions(raw_lines)
    day_by_idx: dict[int, list[tuple[int, int]]] = {}
    for pos, line_no, day_num in day_positions:
        day_by_idx.setdefault(pos, []).append((line_no, day_num))

    for act_idx, act in enumerate(parsed_actions):
        for line_no, day_num in day_by_idx.get(act_idx, ()):
            if s.day != day_num:
                raise ValueError(f"Line {line_no}: expected Day {s.day}, got Day{day_num}")
        cmd = act["kind"]
        tid = act["team_id"]
        if cmd == "BUY_LEVEL":
            amt = act["amount"]
            s = apply_buy_level(eng, s, tid, amt)
            purchased_so_far += amt
        elif cmd == "SELECT_TEAM":
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
        elif cmd == "CLAIM_WEEKLY":
            s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
        elif cmd == "PATROL":
            s = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
        elif cmd == "END_DAY":
            food_before = s.food
            r = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False)
            rollover_food += max(0, r.state.food - food_before)
            s = r.state
        elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
            target = act["target_tile_id"]
            if s.current_team_id != tid:
                s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            if cmd == "MOVE":
                fam = MovementFamily[act["family"]]
                r = eng.apply(
                    s,
                    Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                )
                base_mv = eng.move_food_cost(s, target)
                otm_this = 0
                if target in s.occupied_tiles:
                    otm_this = r.food_spent
                elif r.food_spent > base_mv:
                    otm_this = r.food_spent - base_mv
                total_otm_food += otm_this
                if otm_this > 0:
                    otm_by_day[s.day] += otm_this
                s = r.state
            elif cmd == "TELEPORT":
                s = eng.apply(s, Action(ActionKind.TELEPORT, team_id=tid, target_tile_id=target), allow_gaps=False).state
            elif cmd == "SCROLL_TELEPORT":
                fam = MovementFamily[act["family"] or "FLYING_RAIJIN"]
                s = eng.apply(
                    s,
                    Action(ActionKind.SCROLL_TELEPORT, team_id=tid, target_tile_id=target, family=fam),
                    allow_gaps=False,
                ).state
            elif cmd == "OCCUPY":
                had_bagua = eng.has_bagua(s)
                r = eng.apply(s, Action(ActionKind.OCCUPY, team_id=tid, target_tile_id=target), allow_gaps=False)
                if data.tiles[target].type == 306:
                    camp_food += r.state.food - s.food + r.food_spent
                if not had_bagua:
                    pre_bagua_occupies += 1
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                s = r.state
                if not had_bagua and eng.has_bagua(s):
                    bagua_day = s.day
            elif cmd == "TRADE":
                r = eng.apply(s, Action(ActionKind.TRADE, team_id=tid, target_tile_id=target), allow_gaps=False)
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                s = r.state
            elif cmd == "TRAIN":
                r = eng.apply(s, Action(ActionKind.TRAIN, team_id=tid, target_tile_id=target), allow_gaps=False)
                if r.breakdown and r.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += r.breakdown.war_merit_bonus_exp
                s = r.state
        else:
            raise ValueError(f"Unknown command at action {act_idx}: {cmd}")

    expected_days = eng.season_days
    if not eng.season_over(s) or s.day != expected_days + 1:
        raise ValueError(f"Expected {expected_days} closed days, got {s.day - 1}")
    if purchased_so_far != purchase_exp:
        raise AssertionError(f"Expected purchased_exp={purchase_exp}, got {purchased_so_far}")

    pure_exp = s.pure_exp
    otm_d1_24 = sum(v for d, v in otm_by_day.items() if d <= 24)
    otm_d25_90 = sum(v for d, v in otm_by_day.items() if d >= 25)
    summary = {
        "season_id": season_id,
        "map_id": data.map["map_id"],
        "purchase_exp": purchased_so_far,
        "pure_exp": pure_exp,
        "panel_exp": s.exp + 100,
        "final_level": s.level,
        "food_left": s.food,
        "occupied_count": len(s.occupied_tiles),
        "total_otm_food": total_otm_food,
        "otm_days_1_24": otm_d1_24,
        "otm_days_25_90": otm_d25_90,
        "rollover_food": rollover_food,
        "bagua_day": bagua_day,
        "pre_bagua_occupies": pre_bagua_occupies,
        "war_merit_bonus": war_merit_bonus,
        "camp_food": camp_food,
        "weekly_claimed_total": s.weekly_claimed_total,
        "trial_loadout_verified": eng.track_trial_buffs,
        "closed_days": s.day - 1,
        "playable_days": eng.playable_days,
        "calendar_window_days": eng.calendar_window_days,
        "weekly_policy": weekly_plan.policy,
        "scenario": scenario_snapshot(eng, purchased_so_far),
    }
    if verbose:
        print(
            f"S{season_id} (Map {data.map['map_id']}) verified: PureEXP={pure_exp}, "
            f"FoodLeft={s.food}, ClosedDays={summary['closed_days']}/{eng.playable_days} "
            f"(calendar={eng.calendar_window_days}), OTM={total_otm_food}, WM={war_merit_bonus}, Camp={camp_food}"
        )
    return summary


class StrictZeroSeedGuard:
    """Blocks reading any existing route/seed file during blind zero-seed runs."""

    def __init__(self, allowed_output_dir: Path) -> None:
        self.allowed_output_dir = allowed_output_dir.resolve()
        self._orig_open = builtins.open
        self._orig_path_open = Path.open
        self._orig_read_text = Path.read_text
        self._orig_read_bytes = Path.read_bytes

    def _is_blocked(self, target: Any) -> bool:
        try:
            p = Path(target).resolve()
        except Exception:
            return False
        parts = {part.casefold() for part in p.parts}
        if any(part == "routes" or part.endswith(("_routes", "_parity")) for part in parts):
            return True
        if "season_data" in parts and "_human_" in p.name.casefold():
            return True
        if self.allowed_output_dir in p.parents or p == self.allowed_output_dir:
            return False
        return bool({"scratch", "results"} & parts) and p.suffix.casefold() in {".txt", ".json"}

    def __enter__(self) -> "StrictZeroSeedGuard":
        guard = self

        def guarded_open(file, mode="r", *args, **kwargs):
            if "r" in str(mode) and guard._is_blocked(file):
                raise PermissionError(f"[StrictZeroSeedGuard] Blocked read of {file}")
            return guard._orig_open(file, mode, *args, **kwargs)

        def guarded_path_open(path_self, mode="r", *args, **kwargs):
            if "r" in str(mode) and guard._is_blocked(path_self):
                raise PermissionError(f"[StrictZeroSeedGuard] Blocked Path.open of {path_self}")
            return guard._orig_path_open(path_self, mode, *args, **kwargs)

        def guarded_read_text(path_self, *args, **kwargs):
            if guard._is_blocked(path_self):
                raise PermissionError(f"[StrictZeroSeedGuard] Blocked read_text of {path_self}")
            return guard._orig_read_text(path_self, *args, **kwargs)

        def guarded_read_bytes(path_self, *args, **kwargs):
            if guard._is_blocked(path_self):
                raise PermissionError(f"[StrictZeroSeedGuard] Blocked read_bytes of {path_self}")
            return guard._orig_read_bytes(path_self, *args, **kwargs)

        builtins.open = guarded_open  # type: ignore[assignment]
        Path.open = guarded_path_open  # type: ignore[method-assign]
        Path.read_text = guarded_read_text  # type: ignore[method-assign]
        Path.read_bytes = guarded_read_bytes  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc) -> None:
        builtins.open = self._orig_open  # type: ignore[assignment]
        Path.open = self._orig_path_open  # type: ignore[method-assign]
        Path.read_text = self._orig_read_text  # type: ignore[method-assign]
        Path.read_bytes = self._orig_read_bytes  # type: ignore[method-assign]


class MapModel:
    """Complete map-agnostic topological and economic model built from make_season_engine."""

    def __init__(
        self,
        season_id: int,
        purchase_exp: int = 19000,
        *,
        playable_days: int | None = None,
        start_grid_override: int | None = None,
        starting_food: int | None = None,
        tower_buff_override: dict[int, str] | None = None,
    ) -> None:
        self.season_id = season_id
        self.purchase_exp = purchase_exp
        self.start_grid_override = start_grid_override
        self.tower_buff_override = dict(tower_buff_override) if tower_buff_override else None
        self.eng = make_solver_engine(
            season_id,
            playable_days=playable_days,
            starting_food=starting_food,
            start_grid_override=start_grid_override,
            tower_buff_override=tower_buff_override,
            weekly_plan=POLICY_OPTIMISTIC_100,
        )
        self.d = self.eng.data
        self.mg = self.eng.movement_graph
        self.s0 = self.eng.initial_state()
        self.start_tile: int = self.s0.teams[0].tile_id
        self.start_comp: int = self.mg.component_of[self.start_tile]
        self.playable_days: int = int(self.eng.playable_days)
        self.calendar_window_days: int = int(self.eng.calendar_window_days)
        self.season_days: int = self.playable_days
        self.starting_food = self.s0.food
        self.merchant_price = merchant_price(self.eng)
        if purchase_exp < 0 or purchase_exp % self.d.season["exp_per_level"]:
            raise ValueError("Purchase must be a nonnegative whole number of levels")
        self.scenario = Scenario.from_map(self)
        self.fingerprint = json.dumps(scenario_snapshot(self.eng, purchase_exp), sort_keys=True)
        self.wm_pct: int = int(self.eng._war_merit_percent)

        # Build walkable graph
        self.G = nx.Graph()
        self.post_cost: dict[int, int] = {}
        self.pre_tax: dict[int, int] = {}
        self.base_exp: dict[int, int] = {}
        self.supply_save: dict[int, int] = {}
        self.wm_bonus: dict[int, int] = {}
        self.ev_ratio: dict[int, float] = {}
        pct = self.eng._war_merit_percent

        for tid, t in self.d.tiles.items():
            if not t.walkable:
                continue
            pc, pt, ex, ss = _tile_post_bagua_cost_and_exp(self.eng, t)
            self.post_cost[tid] = pc
            self.pre_tax[tid] = pt
            self.base_exp[tid] = ex
            self.supply_save[tid] = ss
            self.wm_bonus[tid] = (ex * pct) // 100
            self.ev_ratio[tid] = (ex / pc) if pc > 0 else 0.0
            self.G.add_node(tid, type=t.type, level=t.level, comp=self.mg.component_of[tid])
            for nb in t.normal_neighbors_walkable:
                if nb in self.d.tiles and self.d.tiles[nb].walkable:
                    self.G.add_edge(tid, nb)

        # Components
        self.comp_nodes: dict[int, set[int]] = defaultdict(set)
        for u in self.G.nodes:
            self.comp_nodes[self.mg.component_of[u]].add(u)
        self.remote_comps: list[int] = sorted(c for c in self.comp_nodes if c != self.start_comp)

        # Landmarks
        theme1 = set(self.d.medals["themes"]["1"]["badge_ids"])
        self.badges: list[int] = sorted(
            tid for tid, m in self.d.medal_by_tile.items() if m.get("badge_id") in theme1
        )
        self.badge_set: set[int] = set(self.badges)
        self.bosses: list[int] = sorted(self.d.boss_by_tile.keys())
        self.badge_bosses: list[int] = sorted(u for u in self.bosses if u in self.badge_set)
        self.scroll_bosses: list[int] = sorted(
            u for u, b in self.d.boss_by_tile.items() if b.get("grants_teleport_scroll")
        )
        self.trainings: list[int] = sorted(u for u in self.G.nodes if self.d.tiles[u].type == 901)
        self.camps: list[int] = sorted(self.d.camp_by_tile.keys())
        self.camp_stages: list[tuple[int, int, int, int]] = _season_stage_cutoffs(self.eng)
        ends = [stage[2] for stage in self.camp_stages]
        self.s1_end, self.s2_end, self.s3_end = (ends + [self.season_days] * 3)[:3]

        self.swift_towers: list[tuple[int, int]] = []
        self.supply_towers: list[tuple[int, int]] = []
        self.wm_towers: list[tuple[int, int]] = []
        for tid in sorted(self.d.watchtower_by_tile):
            sb = self.d.strategic_buff_for_tile(tid)
            if sb["buff"] == "迅疾":
                self.swift_towers.append((tid, int(sb["count"])))
            elif sb["buff"] == "兵粮":
                self.supply_towers.append((tid, int(sb["count"])))
            elif sb["buff"] == "战勋":
                self.wm_towers.append((tid, int(sb["count"])))

        self.portals: dict[int, int] = dict(self.d.teleport_map)
        self.portal_pairs: list[tuple[int, int]] = sorted({(min(a, b), max(a, b)) for a, b in self.portals.items()})
        self.intra_portals: list[tuple[int, int]] = [
            (a, b) for a, b in self.portal_pairs if self.mg.component_of[a] == self.mg.component_of[b]
        ]
        self.inter_portals: list[tuple[int, int]] = [
            (a, b) for a, b in self.portal_pairs if self.mg.component_of[a] != self.mg.component_of[b]
        ]
        self.merchants: list[int] = sorted(u for u in self.G.nodes if self.d.tiles[u].type == 302)
        self.deg1_leaves: list[int] = sorted(u for u in self.G.nodes if self.G.degree(u) == 1)

        # High-value WM targets sorted by bonus descending
        self.wm_super_targets: list[int] = sorted(
            set(self.trainings) | set(self.bosses),
            key=lambda u: (-self.wm_bonus[u], u),
        )
        # Precompute best 0-OTM Supply chains to protect during Pre-Bagua
        self.supply_best_chains: dict[int, list[int]] = {}
        self.supply_reserved_tiles: set[int] = set()
        for wt, k in self.supply_towers:
            ch = self._precompute_best_supply_path(wt, k)
            self.supply_best_chains[wt] = ch
            self.supply_reserved_tiles.update(ch)
        self.max_normal_wm: int = max(
            (self.wm_bonus[u] for u in self.G.nodes if self.d.tiles[u].type == 201),
            default=0,
        )
        # Compute marginal tile EV threshold for Lv190
        self.marginal_ev_cutoff: float = self._estimate_marginal_ev_cutoff()
        self._bfs_cache: dict[tuple[int, bool], dict[int, int]] = {}

    def _precompute_best_supply_path(self, start_tile: int, k: int) -> list[int]:
        best_val = [-1]
        best_path: list[int] = []
        max_step = max(self.supply_save.values()) if self.supply_save else 0
        avoid = {w for w, _ in self.wm_towers} | {w for w, _ in self.supply_towers}
        nodes = [0]

        def dfs(u: int, depth: int, val: int, vis: set[int], path: list[int]) -> None:
            if depth > 0 and val > best_val[0]:
                best_val[0] = val
                best_path[:] = list(path)
            if depth == k or val + (k - depth) * max_step <= best_val[0]:
                return
            nodes[0] += 1
            if nodes[0] > 12000:
                return
            nbs = [v for v in self.G.neighbors(u) if v not in vis and v not in avoid and v != self.start_tile]
            nbs.sort(key=lambda v: (self.supply_save[v], self.ev_ratio[v]), reverse=True)
            for v in nbs[:4]:
                vis.add(v)
                path.append(v)
                dfs(v, depth + 1, val + self.supply_save[v], vis, path)
                path.pop()
                vis.remove(v)

        dfs(start_tile, 0, 0, {start_tile}, [])
        return best_path

    def _estimate_marginal_ev_cutoff(self) -> float:
        from solver.core.economics import daily

        tiles = sorted(
            [u for u in self.G.nodes if u != self.start_tile and self.base_exp[u] > 0],
            key=lambda u: (-self.ev_ratio[u], -self.base_exp[u]),
        )
        eng = self.eng
        exp = self.s0.exp + self.purchase_exp + self.s0.weekly_exp_remaining()
        bank = self.s0.food
        est_food = self.s0.food
        top_n = max(1, len(tiles) // 2)
        avg_ev = sum(self.base_exp[u] for u in tiles[:top_n]) / max(
            1, sum(self.post_cost[u] for u in tiles[:top_n])
        )
        effective_ev = avg_ev * 0.85
        recovery = int(self.d.season["daily_action_recovery"])
        max_tile_cost = max((self.post_cost[u] for u in tiles), default=160)
        for day in range(self.s0.day, self.season_days):
            row = self.d.level_row(eng.level_for_exp(exp))
            n_teams = int(row.get("team_count", 1))
            spend = min(bank, n_teams * recovery * max_tile_cost)
            bank -= spend
            exp += int(spend * effective_ev)
            grant = daily(eng, exp)
            bank += grant
            est_food += grant
            if eng.calendar.cycle_of(day + 1) != eng.calendar.cycle_of(day):
                exp += eng.weekly_plan.total
        mid_day = min(self.season_days, self.s2_end)
        est_food += sum((eng.camp_food(mid_day) or 0) - self.post_cost[u] for u in self.camps)
        est_food += sum(
            sum(self.supply_save[u] for u in self.supply_best_chains.get(wt, ()))
            for wt, _ in self.supply_towers
        )
        rem = int(est_food * 0.93)
        last_r = 0.0
        for u in tiles:
            c = self.post_cost[u]
            if rem >= c:
                rem -= c
                last_r = self.ev_ratio[u]
            else:
                last_r = self.ev_ratio[u]
                break
        return last_r

    def bfs_dist(self, src: int, use_tp: bool = False) -> dict[int, int]:
        """Shortest walking distance, optionally granting every portal for free.

        This is a geometric lower bound. Live movement still needs a reachable
        entrance, and hops must consume the moving team's active buffs.
        """
        key = (src, use_tp)
        if key in self._bfs_cache:
            return self._bfs_cache[key]
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in self.G.neighbors(u):
                if v not in dist or dist[u] + 1 < dist[v]:
                    dist[v] = dist[u] + 1
                    q.append(v)
            if use_tp and u in self.portals:
                v = self.portals[u]
                if v not in dist or dist[u] < dist[v]:
                    dist[v] = dist[u]
                    q.appendleft(v)
        self._bfs_cache[key] = dist
        return dist

    def shortest_path_weighted(
        self,
        src: int,
        dst: int,
        *,
        weight_fn,
        occupied: set[int] | frozenset[int] = frozenset(),
        avoid: set[int] | frozenset[int] = frozenset(),
        allow_tp: bool = False,
    ) -> list[int] | None:
        """Dijkstra path from src to dst using weight_fn(v, is_occ)."""
        if src == dst:
            return [src]
        dist: dict[int, float] = {src: 0.0}
        par: dict[int, int | None] = {src: None}
        pq: list[tuple[float, int, int]] = [(0.0, 0, src)]
        while pq:
            cost, st, u = heapq.heappop(pq)
            if u == dst:
                path = []
                cur: int | None = dst
                while cur is not None:
                    path.append(cur)
                    cur = par[cur]
                return path[::-1]
            if cost > dist.get(u, 1e18):
                continue
            for v in self.G.neighbors(u):
                if v != dst and v in avoid:
                    continue
                w = weight_fn(v, v in occupied)
                nc = cost + w
                if nc < dist.get(v, 1e18):
                    dist[v] = nc
                    par[v] = u
                    heapq.heappush(pq, (nc, st + 1, v))
            if allow_tp and u in self.portals:
                v = self.portals[u]
                if v == dst or v not in avoid:
                    nc = cost + 0.01  # tiny epsilon to avoid useless hops
                    if nc < dist.get(v, 1e18):
                        dist[v] = nc
                        par[v] = u
                        heapq.heappush(pq, (nc, st, v))
        return None


class SimSession:
    """Clean, 100% live-RulesEngine-enforced route builder with automatic patrol/weekly/day rollover."""

    def __init__(self, mm: MapModel, *, weekly_plan=POLICY_OPTIMISTIC_100) -> None:
        self.mm = mm
        self.eng = make_solver_engine(
            mm.season_id,
            starting_food=mm.s0.food,
            playable_days=getattr(mm, "playable_days", mm.season_days),
            start_grid_override=getattr(mm, "start_grid_override", None),
            tower_buff_override=getattr(mm, "tower_buff_override", None),
            weekly_plan=weekly_plan,
        )
        self.d = self.eng.data
        self.s = self.eng.initial_state()
        self.lines: list[str] = ["Day1"]
        self.purchased = 0
        self.patrolled_today = False
        self.total_otm = 0
        self.wm_gained = 0
        self.camp_food_gained = 0
        self.supply_saved = 0
        self.rollover_food = 0
        self.bagua_day: int | None = None

    def clone(self) -> "SimSession":
        import copy
        c = SimSession.__new__(SimSession)
        c.mm = self.mm
        c.eng = self.eng
        c.d = self.d
        c.s = self.s.clone()
        c.lines = list(self.lines)
        c.purchased = self.purchased
        c.patrolled_today = self.patrolled_today
        c.total_otm = self.total_otm
        c.wm_gained = self.wm_gained
        c.camp_food_gained = self.camp_food_gained
        c.supply_saved = self.supply_saved
        c.rollover_food = self.rollover_food
        c.bagua_day = self.bagua_day
        return c

    def _select(self, team_id: int) -> None:
        if self.s.current_team_id != team_id:
            self.s = self.eng.apply(self.s, Action(ActionKind.SELECT_TEAM, team_id=team_id), allow_gaps=False).state
            self.lines.append(f"SELECT_TEAM T{team_id}")

    def buy_level(self, team_id: int, amount: int) -> None:
        if amount > self.mm.purchase_exp - self.s.purchased_exp:
            raise ValueError("Purchase exceeds scenario entitlement")
        self.s = apply_buy_level(self.eng, self.s, team_id, amount)
        self.purchased = self.s.purchased_exp
        self.lines.append(f"BUY_LEVEL T{team_id} {amount}")

    def claim_all_weekly(self) -> None:
        while self.s.weekly_pool:
            amt = max(self.s.weekly_pool)
            self.s = self.eng.apply(self.s, Action(ActionKind.CLAIM_WEEKLY, amount=amt), allow_gaps=False).state
            self.lines.append(f"CLAIM_WEEKLY {amt}")

    def can_trade(self) -> bool:
        return liquid_points(self.eng, self.s) >= self.mm.merchant_price

    def patrol_if_needed(self) -> bool:
        offer = self.eng.patrol_offer(self.s)
        if offer is None:
            return False
        self.s = self.eng.apply(self.s, offer.action, allow_gaps=False).state
        self.lines.append("PATROL")
        self.patrolled_today = True
        return True

    def end_day(self) -> None:
        # Claim before the grant. Preserve an explicit SELECT_TEAM at unlock thresholds.
        self.claim_all_weekly()
        if self.s.daily_patrol_flags:
            self.patrol_if_needed()
        before = self.s.food
        self.s = self.eng.apply(self.s, Action(ActionKind.END_DAY), allow_gaps=False).state
        self.rollover_food += self.s.food - before
        self.lines.append("END_DAY")
        self.patrolled_today = False
        if not self.eng.season_over(self.s):
            self.lines.append(f"Day{self.s.day}")

    def team_ap_avail(self, team_id: int) -> int:
        tm = self.s.team(team_id)
        swift = sum(b.remaining for b in tm.strategic_buffs if b.kind == "迅疾")
        return tm.action_times + swift

    def team_has_wm(self, team_id: int) -> bool:
        return bool(self.s.team(team_id).buff("战勋"))

    def team_wm_remaining(self, team_id: int) -> int:
        return sum(b.remaining for b in self.s.team(team_id).strategic_buffs if b.kind == "战勋")

    def team_has_supply(self, team_id: int) -> bool:
        return bool(self.s.team(team_id).buff("兵粮"))

    def occ_portal_plan(self, src: int, dst: int) -> tuple[int, list[tuple[str, int]] | None]:
        """Min-food path from `src` to unoccupied (or occupied) `dst` strictly via occupied tiles + occupied fixed portals.
        Returns (move_food_cost, ops) where ops is a list of ('TP', portal_a) followed by ('CAP', dst) or ('MOV', dst).
        """
        if src == dst:
            return 0, []
        occ = self.s.occupied_tiles
        step_occ = self.eng._bagua_move_occ if self.eng.has_bagua(self.s) else self.eng._move_occupied
        step_unocc = self.eng._bagua_move_unocc if self.eng.has_bagua(self.s) else self.eng._move_unoccupied
        if dst in self.mm.G.neighbors(src) and (src in occ or dst in occ):
            c = step_occ if dst in occ else step_unocc
            return c, [("MOV" if dst in occ else "CAP", dst)]

        dist: dict[int, int] = {src: 0}
        par: dict[int, tuple[int, str] | None] = {src: None}
        pq: list[tuple[int, int]] = [(0, src)]
        while pq:
            cost, u = heapq.heappop(pq)
            if u == dst:
                # Reconstruct TP hops
                tps: list[int] = []
                cur = dst
                while par[cur] is not None:
                    prev, kind = par[cur]  # type: ignore[misc]
                    if kind == "TP":
                        tps.append(prev)
                    cur = prev
                tps.reverse()
                ops: list[tuple[str, int]] = [("TP", pa) for pa in tps]
                ops.append(("MOV" if dst in occ else "CAP", dst))
                return cost, ops
            if cost > dist.get(u, 10**9):
                continue
            for v in self.mm.G.neighbors(u):
                if v == dst and (u in occ or dst in occ):
                    nc = cost + (step_occ if dst in occ else step_unocc)
                    if nc < dist.get(v, 10**9):
                        dist[v] = nc
                        par[v] = (u, "STEP")
                        heapq.heappush(pq, (nc, v))
                elif v in occ:
                    nc = cost + step_occ
                    if nc < dist.get(v, 10**9):
                        dist[v] = nc
                        par[v] = (u, "STEP")
                        heapq.heappush(pq, (nc, v))
            # Fixed portal edge: allowed if portal entrance `u` is already occupied!
            if u in self.mm.portals and u in occ:
                pb = self.mm.portals[u]
                if pb in occ or pb == dst:
                    nc = cost  # 0-food fixed teleport!
                    if nc < dist.get(pb, 10**9):
                        dist[pb] = nc
                        par[pb] = (u, "TP")
                        heapq.heappush(pq, (nc, pb))
        return 10**9, None

    def can_afford_occ_portal_now(self, team_id: int, target: int) -> tuple[bool, int, list[tuple[str, int]] | None]:
        """Check if team_id can afford capturing `target` via occupied tiles + occupied fixed portals RIGHT NOW."""
        if target in self.s.occupied_tiles:
            return False, 10**9, None
        tm = self.s.team(team_id)
        mv_c, ops = self.occ_portal_plan(tm.tile_id, target)
        if ops is None or mv_c >= 10**8:
            return False, 10**9, None
        if any(kind == "TP" for kind, _ in ops):
            probe = self.clone()
            for kind, node in ops:
                if kind == "TP" and not probe.fixed_teleport(team_id, node, wait_days_if_needed=False):
                    return False, mv_c, ops
            return probe.can_afford_now(team_id, target), mv_c, ops
        return self.can_afford_now(team_id, target), mv_c, ops

    def execute_occ_portal_capture(self, team_id: int, target: int, *, wait_days_if_needed: bool = False) -> bool:
        if target in self.s.occupied_tiles:
            return True
        _, ops = self.occ_portal_plan(self.s.team(team_id).tile_id, target)
        if ops is None:
            return False
        child = self.clone()
        for kind, node in ops:
            if kind == "TP" and not child.fixed_teleport(team_id, node, wait_days_if_needed=wait_days_if_needed):
                return False
        if not child.move_and_resolve(team_id, target, wait_days_if_needed=wait_days_if_needed):
            return False
        self.__dict__.update(child.__dict__)
        return True

    def occ_path_cost(self, src: int, dst: int) -> tuple[int, list[int] | None]:
        """Exact occupied-territory walking cost from src to dst (dst may be occupied or adjacent unoccupied)."""
        if src == dst:
            return 0, [src]
        occ = self.s.occupied_tiles
        step_occ = self.eng._bagua_move_occ if self.eng.has_bagua(self.s) else self.eng._move_occupied
        step_unocc = self.eng._bagua_move_unocc if self.eng.has_bagua(self.s) else self.eng._move_unoccupied
        if dst in self.mm.G.neighbors(src) and (src in occ or dst in occ):
            return (step_occ if dst in occ else step_unocc), [src, dst]
        # BFS strictly over occupied tiles (dst allowed as last step)
        q = deque([src])
        par: dict[int, int | None] = {src: None}
        while q:
            u = q.popleft()
            for v in self.mm.G.neighbors(u):
                if v in par:
                    continue
                if v == dst and (u in occ or dst in occ):
                    par[v] = u
                    path = []
                    cur: int | None = dst
                    while cur is not None:
                        path.append(cur)
                        cur = par[cur]
                    path.reverse()
                    # cost = intermediate occ steps * step_occ + (step_occ if dst in occ else step_unocc)
                    c = (len(path) - 2) * step_occ + (step_occ if dst in occ else step_unocc)
                    return c, path
                if v in occ:
                    par[v] = u
                    q.append(v)
        return 10**9, None

    def capture_cost(self, team_id: int, target: int) -> tuple[int, int, int]:
        """Return (move_food, challenge_food, ap_needed) to move & occupy/trade/train target from team's current tile."""
        tm = self.s.team(team_id)
        if target in self.s.occupied_tiles:
            return 10**9, 10**9, 99
        if tm.tile_id == target:
            mv_c, path = 0, [target]
        else:
            mv_c, path = self.occ_path_cost(tm.tile_id, target)
            if path is None:
                return 10**9, 10**9, 99
        t = self.d.tiles[target]
        ap_need = int(self.d.occupy_action_cost(t).get("value") or 0)
        if t.type == 302:
            return mv_c, 0, ap_need
        elif t.type in (305, 306):
            return mv_c, 0, ap_need
        elif t.type == 901:
            ch, _ = self.eng.challenge_cost(self.s, tm, t)
            return mv_c, (ch or 0), ap_need
        else:
            ch, _ = self.eng.challenge_cost(self.s, tm, t)
            return mv_c, (ch or 0), ap_need

    def can_afford_now(self, team_id: int, target: int) -> bool:
        if (self.eng.season_over(self.s) or team_id not in self.s.unlocked_team_ids
                or target in self.s.occupied_tiles or target not in self.mm.G):
            return False
        tile = self.d.tiles[target]
        mv, challenge, _ = self.capture_cost(team_id, target)
        return (mv + challenge <= self.s.food
                and can_take_trial(self.eng, self.s, team_id, tile)
                and self.eng.can_initiate_occupation(self.s.team(team_id), tile)[0]
                and (tile.type != 302 or self.can_trade()))

    def move_only(self, team_id: int, target: int, *, fly=False) -> bool:
        """Move without occupation, including legal departures from a fresh frontier."""
        occupied = self.s.occupied_tiles
        if (self.eng.season_over(self.s) or team_id not in self.s.unlocked_team_ids
                or not can_land(self.mm, occupied, target)):
            return False
        src = self.s.team(team_id).tile_id
        if src == target:
            return not fly
        if fly:
            if target not in flight_targets(self.eng, self.s, team_id):
                return False
            kind, family = ActionKind.SCROLL_TELEPORT, MovementFamily.FLYING_RAIJIN
        else:
            cost, path = self.occ_path_cost(src, target)
            if path is None or cost > self.s.food:
                return False
            kind, family = ActionKind.MOVE, walking_family(self.mm, occupied, src, target)
        action = Action(kind, team_id=team_id, target_tile_id=target, family=family)
        result = self.eng.apply(self.s, action, allow_gaps=False)
        if not fly:
            entry = 0 if target in occupied else self.eng.move_food_cost(self.s, target)
            self.total_otm += result.food_spent - entry
        self.s = result.state
        self.lines.append(f"{kind.name} T{team_id} {target} {family.name}")
        return True

    def step_onto_frontier(self, team_id: int, target: int) -> bool:
        return target not in self.s.occupied_tiles and self.move_only(team_id, target)

    def scroll_reposition(self, team_id: int, target: int) -> bool:
        return self.move_only(team_id, target, fly=True)

    def _wait_for_move(self, team_id, target, wait):
        while not self.move_only(team_id, target):
            if (not wait or self.s.day >= self.eng.season_days
                    or not can_land(self.mm, self.s.occupied_tiles, target)
                    or self.occ_path_cost(self.s.team(team_id).tile_id, target)[1] is None):
                return False
            self.end_day()
        return True

    def move_to_occupied(self, team_id: int, dst: int, *, wait_days_if_needed: bool = True) -> bool:
        if dst not in self.s.occupied_tiles:
            return False
        if self.s.team(team_id).tile_id == dst:
            return True
        return self._wait_for_move(team_id, dst, wait_days_if_needed)

    def fixed_teleport(self, team_id: int, portal_a: int, *, wait_days_if_needed: bool = True) -> bool:
        if portal_a not in self.mm.portals or team_id not in self.s.unlocked_team_ids:
            return False
        if not self._wait_for_move(team_id, portal_a, wait_days_if_needed):
            return False
        dest = self.mm.portals[portal_a]
        act = Action(ActionKind.TELEPORT, team_id=team_id, target_tile_id=dest)
        self.s = self.eng.apply(self.s, act, allow_gaps=False).state
        self.lines.append(f"TELEPORT T{team_id} {dest}")
        return True

    def _resolve(self, team_id, target, wait, fly):
        if team_id not in self.s.unlocked_team_ids or target not in self.mm.G:
            return False
        if target in self.s.occupied_tiles:
            return False
        tile = self.d.tiles[target]
        if not can_take_trial(self.eng, self.s, team_id, tile):
            return False
        if fly and not self.move_only(team_id, target, fly=True):
            return False
        if tile.type == 305:
            return self.fixed_teleport(team_id, target, wait_days_if_needed=wait)
        while not self.can_afford_now(team_id, target):
            if (not wait or self.s.day >= self.eng.season_days
                    or self.occ_path_cost(self.s.team(team_id).tile_id, target)[1] is None
                    or (tile.type == 302 and not self.can_trade() and len(self.s.occupied_tiles) < 5)):
                return False
            self.end_day()
        if tile.type == 302 and self.s.conquest_points < self.mm.merchant_price:
            if not self.patrol_if_needed():
                return False
        if not self.move_only(team_id, target):
            return False
        kind = {302: ActionKind.TRADE, 901: ActionKind.TRAIN}.get(tile.type, ActionKind.OCCUPY)
        prior = self.s
        result = self.eng.apply(prior, Action(kind, team_id=team_id, target_tile_id=target), allow_gaps=False)
        if self.team_has_supply(team_id):
            self.supply_saved += self.mm.supply_save[target]
        if result.breakdown:
            self.wm_gained += result.breakdown.war_merit_bonus_exp
        if tile.type == 306:
            self.camp_food_gained += result.state.food - prior.food + result.food_spent
        self.s = result.state
        self.lines.append(f"{kind.name} T{team_id} {target}")
        if not self.eng.has_bagua(prior) and self.eng.has_bagua(self.s):
            self.bagua_day = self.s.day
        return True

    def _capture(self, team_id, target, wait, fly):
        child = self.clone()
        if not child._resolve(team_id, target, wait, fly):
            return False
        self.__dict__.update(child.__dict__)
        return True

    def move_and_resolve(self, team_id: int, target: int, *, wait_days_if_needed: bool = True) -> bool:
        if target in self.s.occupied_tiles:
            return True
        return self._capture(team_id, target, wait_days_if_needed, False)

    def scroll_and_resolve(self, team_id: int, target: int, *, wait_days_if_needed: bool = True) -> bool:
        return self._capture(team_id, target, wait_days_if_needed, True)

    def close_remaining_days(self) -> None:
        while not self.eng.season_over(self.s):
            self.end_day()

    def pure_exp(self) -> int:
        return self.s.pure_exp

    def export_verified(self, out_prefix: Path) -> dict[str, Any]:
        """Write a single 5x100 weekly route file and strictly verify it."""
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        route_path = out_prefix.with_suffix(".txt")
        route_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        report = verify_solver_route(
            route_path,
            season_id=self.mm.season_id,
            purchase_exp=self.mm.purchase_exp,
            starting_food=self.mm.s0.food,
            playable_days=getattr(self.mm, "playable_days", self.mm.season_days),
            start_grid_override=getattr(self.mm, "start_grid_override", None),
            tower_buff_override=getattr(self.mm, "tower_buff_override", None),
            verbose=False,
        )
        return {"path": str(route_path), "report": report, "opt_path": str(route_path), "opt": report}

    def export_dual_verified(self, out_prefix: Path) -> dict[str, Any]:
        """Alias to single-file 5x100 export_verified (no redundant GUARANTEED copy)."""
        return self.export_verified(out_prefix)
