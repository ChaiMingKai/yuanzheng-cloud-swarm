"""Zero-allocation bitboard micro-simulator with exact `RulesEngine` parity."""
from __future__ import annotations

from collections import deque
from typing import Any, Iterable
import weakref

from rules_engine import (
    Action, ActionKind, MovementFamily, RulesEngine, apply_buy_level, parse_txt_route_actions,
)
from solver.model import (
    BUFF_KIND_SUPPLY, BUFF_KIND_SWIFT, BUFF_KIND_WAR_MERIT, NUM_STRATEGIC_BUFF_KINDS,
    PATROL_UNLOCK_MIN_OCCUPIED, PERCENT_BASE, REUSABLE_TILE_TYPES, RouteCandidate, SeasonModel,
    TILE_BARRIER, TILE_BATTLE, TILE_BOSS, TILE_CAMP, TILE_MERCHANT, TILE_PORTAL, TILE_TABLET,
    TILE_TRAINING, TILE_TRIAL, TILE_WATCHTOWER,
)

_FAM_CONT = MovementFamily.CONTINUOUS_EXPANSION.value
_FAM_OTM = MovementFamily.OWN_TERRITORY_MOVE.value
_FAM_FLY = MovementFamily.FLYING_RAIJIN.value
_FAM_PORTAL = MovementFamily.FIXED_TELEPORT.value
_OCCUPY_BLOCKED = frozenset({TILE_BARRIER, TILE_MERCHANT, TILE_TRAINING, TILE_PORTAL})
_OCCUPY_ALLOWED = frozenset({
    TILE_BATTLE, TILE_BOSS, TILE_TRIAL, TILE_TABLET, TILE_WATCHTOWER, TILE_CAMP,
})
_PATROL_BUCKET_CACHE: dict[int, tuple[weakref.ReferenceType[SeasonModel], tuple[tuple[int, int], ...]]] = {}


def _patrol_level_buckets(model: SeasonModel) -> tuple[tuple[int, int], ...]:
    key = id(model)
    cached = _PATROL_BUCKET_CACHE.get(key)
    if cached is not None and cached[0]() is model:
        return cached[1]
    masks: dict[int, int] = {}
    pts_by_lv: dict[int, int] = {}
    for idx in range(model.num_tiles):
        pts = model.patrol_points[idx]
        if pts > 0 and model.tile_type[idx] != TILE_PORTAL:
            lv = model.tile_level[idx]
            masks[lv] = masks.get(lv, 0) | (1 << idx)
            pts_by_lv[lv] = pts
    buckets = tuple((masks[lv], pts_by_lv[lv]) for lv in sorted(masks, reverse=True))
    try:
        _PATROL_BUCKET_CACHE[key] = (weakref.ref(model, lambda _r, k=key: _PATROL_BUCKET_CACHE.pop(k, None)), buckets)
    except TypeError:
        pass
    return buckets


class FastTeam:
    """Mutable per-team state with FIFO remaining-charge queues per strategic buff kind."""

    __slots__ = ("team_id", "unlocked", "tile_idx", "ap", "trial_count", "trial_buffs", "buff_queues")

    def __init__(self, team_id: int, unlocked: bool, tile_idx: int, ap: int,
                 trial_count: int = 0, trial_buffs: list[int] | None = None,
                 buff_queues: tuple[list[int], list[int], list[int]] | None = None) -> None:
        self.team_id, self.unlocked, self.tile_idx, self.ap, self.trial_count = team_id, unlocked, tile_idx, ap, trial_count
        self.trial_buffs: list[int] = list(trial_buffs) if trial_buffs is not None else []
        self.buff_queues: tuple[list[int], list[int], list[int]] = (
            (list(buff_queues[BUFF_KIND_SWIFT]), list(buff_queues[BUFF_KIND_SUPPLY]), list(buff_queues[BUFF_KIND_WAR_MERIT]))
            if buff_queues is not None else ([], [], [])
        )

    def has_buff(self, kind: int) -> bool:
        return bool(self.buff_queues[kind])

    def buff_remaining(self, kind: int) -> int:
        return sum(self.buff_queues[kind])

    def push_buff(self, kind: int, charges: int) -> None:
        if charges > 0:
            self.buff_queues[kind].append(charges)

    def buff_signature(self) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        q = self.buff_queues
        return (tuple(q[BUFF_KIND_SWIFT]), tuple(q[BUFF_KIND_SUPPLY]), tuple(q[BUFF_KIND_WAR_MERIT]))

    def clone(self) -> FastTeam:
        dup = FastTeam.__new__(FastTeam)
        dup.team_id, dup.unlocked, dup.tile_idx, dup.ap = self.team_id, self.unlocked, self.tile_idx, self.ap
        dup.trial_count, dup.trial_buffs = self.trial_count, list(self.trial_buffs)
        q = self.buff_queues
        dup.buff_queues = (list(q[BUFF_KIND_SWIFT]), list(q[BUFF_KIND_SUPPLY]), list(q[BUFF_KIND_WAR_MERIT]))
        return dup


class FastSim:
    """Zero-allocation bitboard micro-simulator with 100% sealed `RulesEngine` parity."""

    __slots__ = (
        "model", "_patrol_min_occupied", "_patrol_buckets",
        "day", "exp", "purchased_exp", "level", "food", "conquest_points", "scrolls",
        "daily_patrol_flags", "patrol_flags", "weekly_pool", "weekly_cycle", "weekly_claimed_total",
        "occupied_mask", "occupied_count", "activated_portal_mask",
        "bagua_mask", "bagua_day", "konoha_mask", "traded_mask", "trained_mask",
        "teams", "current_team_id", "total_otm", "camp_food_gained", "war_merit_bonus", "lines",
    )

    def __init__(self, model: SeasonModel) -> None:
        self.model = model
        self._patrol_min_occupied: int = getattr(model, "patrol_unlock_min_occupied", PATROL_UNLOCK_MIN_OCCUPIED)
        self._patrol_buckets = _patrol_level_buckets(model)
        self.day, self.exp, self.purchased_exp, self.level = 1, model.starting_exp, 0, model.starting_level
        self.food, self.conquest_points, self.scrolls = model.starting_food, 0, model.starting_scrolls
        self.daily_patrol_flags, self.patrol_flags = 1, 0
        self.weekly_pool: tuple[int, ...] = model.weekly_fresh_pool
        self.weekly_cycle, self.weekly_claimed_total = model.cycle_of_day[1], 0
        self.occupied_mask, self.occupied_count = 1 << model.start_idx, 1
        self.activated_portal_mask = self.bagua_mask = self.konoha_mask = self.traded_mask = self.trained_mask = 0
        self.bagua_day: int | None = None
        self.teams: list[FastTeam] = [
            FastTeam(t_id, t_id == 0, model.start_idx, model.team0_start_actions if t_id == 0 else 0)
            for t_id in range(model.max_teams)
        ]
        self.current_team_id = self.total_otm = self.camp_food_gained = self.war_merit_bonus = 0
        self.lines: list[str] = ["Day1"]

    @property
    def season_over(self) -> bool:
        return self.day > self.model.season_days

    @property
    def pure_exp(self) -> int:
        return self.exp - self.purchased_exp

    @property
    def has_bagua(self) -> bool:
        return self.bagua_mask.bit_count() >= self.model.bagua_required_count

    @property
    def has_konoha(self) -> bool:
        return bool(self.model.konoha_badge_bits_by_id) and self.konoha_mask.bit_count() >= self.model.konoha_required_count

    def _unlocked_team(self, team_id: int) -> FastTeam | None:
        return self.teams[team_id] if 0 <= team_id < len(self.teams) and self.teams[team_id].unlocked else None

    def _move_costs(self) -> tuple[int, int]:
        m = self.model
        return (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food) if self.has_bagua else (m.move_unoccupied_food, m.move_occupied_food)

    def _check_ap(self, team: FastTeam, idx: int) -> tuple[bool, int]:
        base_ap = self.model.ap_cost[idx]
        if base_ap == 0:
            return True, 0
        has_swift = team.has_buff(BUFF_KIND_SWIFT)
        if self.model.swift_allows_zero_raw_ap and has_swift:
            return (team.ap + team.buff_remaining(BUFF_KIND_SWIFT)) > 0, 0
        return (True, 0 if has_swift else base_ap) if team.ap >= base_ap else (False, 0)

    def _consume_strategic(self, team: FastTeam) -> None:
        queues = team.buff_queues
        for kind in range(NUM_STRATEGIC_BUFF_KINDS):
            q = queues[kind]
            if q:
                rem = q[0] - 1
                if rem > 0:
                    q[0] = rem
                else:
                    q.pop(0)

    def _relevel(self) -> None:
        new_level = self.model.level_for_exp(self.exp)
        if new_level == self.level:
            return
        self.level = new_level
        anchor_idx = self.teams[self.current_team_id].tile_idx
        spawn_ap = self.model.new_team_spawn_actions
        for team_id, unlock_lv in self.model.team_unlock_levels:
            if self.level >= unlock_lv and not self.teams[team_id].unlocked:
                t = self.teams[team_id]
                t.unlocked, t.tile_idx, t.ap = True, anchor_idx, spawn_ap

    def _apply_occupy_effects(self, team: FastTeam, idx: int) -> None:
        m, bit = self.model, 1 << idx
        if not (self.occupied_mask & bit):
            self.occupied_mask, self.occupied_count = self.occupied_mask | bit, self.occupied_count + 1
        base_exp = m.occupy_base_exp[idx]
        if base_exp > 0:
            wm = m.resolve_wm_bonus_exp[idx] if team.has_buff(BUFF_KIND_WAR_MERIT) else 0
            self.exp, self.war_merit_bonus = self.exp + base_exp + wm, self.war_merit_bonus + wm
        if m.bagua_bit[idx]:
            had = self.has_bagua
            self.bagua_mask |= m.bagua_bit[idx]
            if not had and self.has_bagua:
                self.bagua_day = self.day
        self.konoha_mask |= m.konoha_bit[idx]
        if m.grants_scroll[idx] and self.scrolls < m.max_scrolls:
            self.scrolls += 1
        tt = m.tile_type[idx]
        if tt == TILE_CAMP:
            team.ap = min(team.ap + 1, m.max_action_storage)
            cf = m.camp_food_by_day[self.day]
            self.food, self.camp_food_gained = self.food + cf, self.camp_food_gained + cf
        elif tt == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[idx] is not None:
            team.trial_buffs.append(m.trial_buff_id[idx])  # type: ignore[arg-type]
            team.trial_count += 1
        if tt == TILE_WATCHTOWER:
            wt = m.watchtower_by_idx[idx]
            if m.grant_buff_after_consume:
                self._consume_strategic(team)
                team.push_buff(wt.buff_kind, wt.charges)
                return
            team.push_buff(wt.buff_kind, wt.charges)
        self._consume_strategic(team)

    def owned_bfs(self, source_idx: int) -> dict[int, int]:
        """BFS step counts over `occupied_mask` from `source_idx` (allows unowned frontier origin)."""
        dist: dict[int, int] = {source_idx: 0}
        queue: deque[int] = deque((source_idx,))
        adj, occ = self.model.adj_indices, self.occupied_mask
        while queue:
            u = queue.popleft()
            du = dist[u] + 1
            for v in adj[u]:
                if ((occ >> v) & 1) and v not in dist:
                    dist[v] = du
                    queue.append(v)
        return dist

    def reachable_walk_moves(self, team_id: int) -> dict[int, tuple[int, str]]:
        """Legal walking moves `dest_idx -> (food_cost, family_str)` filtered by `food >= cost`."""
        team = None if self.season_over else self._unlocked_team(team_id)
        if team is None:
            return {}
        src, occ, food = team.tile_idx, self.occupied_mask, self.food
        cost_unocc, cost_occ = self._move_costs()
        adj, reenter = self.model.adj_indices, self.model.is_reenterable_occupied
        out: dict[int, tuple[int, str]] = {}
        if ((occ >> src) & 1) and food >= cost_unocc:
            for nb in adj[src]:
                if not ((occ >> nb) & 1):
                    out[nb] = (cost_unocc, _FAM_CONT)
        for u, steps in self.owned_bfs(src).items():
            if steps < 1:
                continue
            if reenter[u]:
                c_re = cost_occ * steps
                if food >= c_re:
                    out[u] = (c_re, _FAM_OTM)
            c_fr = cost_occ * steps + cost_unocc
            if food < c_fr:
                continue
            for nb in adj[u]:
                if nb != src and not ((occ >> nb) & 1):
                    prev = out.get(nb)
                    if prev is None or (prev[1] != _FAM_CONT and c_fr < prev[0]):
                        out[nb] = (c_fr, _FAM_OTM)
        return out

    def legal_flying_targets(self, team_id: int) -> list[int]:
        """Legal Flying Raijin destinations within physically hex-connected owned tiles only."""
        team = None if (self.season_over or self.scrolls <= 0) else self._unlocked_team(team_id)
        if team is None or not ((self.occupied_mask >> team.tile_idx) & 1):
            return []
        src, occ = team.tile_idx, self.occupied_mask
        adj, reenter = self.model.adj_indices, self.model.is_reenterable_occupied
        targets: set[int] = set()
        for u in self.owned_bfs(src):
            for nb in adj[u]:
                if not ((occ >> nb) & 1):
                    targets.add(nb)
            if reenter[u]:
                targets.add(u)
        targets.discard(src)
        return sorted(targets)

    def step_walk(self, team_id: int, dest_idx: int, *, family: str | None = None) -> bool:
        """Execute a legal `CONTINUOUS_EXPANSION` or `OWN_TERRITORY_MOVE` walk."""
        team = None if self.season_over else self._unlocked_team(team_id)
        m = self.model
        if team is None or dest_idx < 0 or dest_idx >= m.num_tiles or dest_idx == team.tile_idx:
            return False
        src, occ = team.tile_idx, self.occupied_mask
        cost_unocc, cost_occ = self._move_costs()
        dest_occ = bool((occ >> dest_idx) & 1)
        chosen_cost, chosen_family, otm_cost = -1, "", 0
        if family in (None, _FAM_CONT) and ((occ >> src) & 1) and not dest_occ and dest_idx in m.adj_indices[src]:
            chosen_cost, chosen_family = cost_unocc, _FAM_CONT
        elif family in (None, _FAM_OTM):
            reach = self.owned_bfs(src)
            if dest_occ:
                steps = reach.get(dest_idx, 0)
                if steps >= 1 and m.is_reenterable_occupied[dest_idx]:
                    otm_cost = chosen_cost = cost_occ * steps
                    chosen_family = _FAM_OTM
            else:
                best = min((reach[nb] for nb in m.adj_indices[dest_idx] if reach.get(nb, 0) >= 1), default=0)
                if best >= 1:
                    otm_cost = cost_occ * best
                    chosen_cost, chosen_family = otm_cost + cost_unocc, _FAM_OTM
        if not chosen_family or self.food < chosen_cost:
            return False
        self.food -= chosen_cost
        self.total_otm += otm_cost
        team.tile_idx, self.current_team_id = dest_idx, team_id
        self.lines.append(f"MOVE T{team_id} {m.idx_to_tile[dest_idx]} {chosen_family}")
        return True

    def step_portal(self, team_id: int) -> bool:
        """Traverse fixed portal `305`: activates endpoints on first hop, spends buff charge every hop."""
        team = None if self.season_over else self._unlocked_team(team_id)
        if team is None:
            return False
        m, src = self.model, team.tile_idx
        dst = m.portal_partner_idx[src]
        if dst < 0 or (m.portal_action_cost > 0 and team.ap < m.portal_action_cost):
            return False
        grp_bit = 1 << m.portal_group_idx[src]
        was_activated = bool(self.activated_portal_mask & grp_bit)
        if not was_activated:
            for ep, active in ((src, m.portal_activates_near), (dst, m.portal_activates_remote)):
                if active and not (self.occupied_mask & (1 << ep)):
                    self.occupied_mask, self.occupied_count = self.occupied_mask | (1 << ep), self.occupied_count + 1
            self.activated_portal_mask |= grp_bit
        team.ap -= m.portal_action_cost
        team.tile_idx, self.current_team_id = dst, team_id
        if m.portal_consumes_buff:
            self._consume_strategic(team)
        if not was_activated and m.portal_remote_exp > 0:
            self.exp += m.portal_remote_exp
            self._relevel()
        self.lines.append(f"TELEPORT T{team_id} {m.idx_to_tile[dst]}")
        return True

    def step_scroll(self, team_id: int, dest_idx: int) -> bool:
        """Execute Flying Raijin scroll flight strictly inside the physically hex-connected owned area."""
        team = None if (self.season_over or self.scrolls <= 0) else self._unlocked_team(team_id)
        m = self.model
        if team is None or dest_idx < 0 or dest_idx >= m.num_tiles or dest_idx == team.tile_idx:
            return False
        src, occ = team.tile_idx, self.occupied_mask
        if not ((occ >> src) & 1):
            return False
        reach = self.owned_bfs(src)
        legal = (
            ((dest_idx in reach) and m.is_reenterable_occupied[dest_idx])
            if ((occ >> dest_idx) & 1) else any(nb in reach for nb in m.adj_indices[dest_idx])
        )
        if not legal:
            return False
        self.scrolls -= 1
        team.tile_idx, self.current_team_id = dest_idx, team_id
        self.lines.append(f"SCROLL_TELEPORT T{team_id} {m.idx_to_tile[dest_idx]} {_FAM_FLY}")
        return True

    def _resolve_plan(self, team: FastTeam) -> tuple[str, int, int] | None:
        m, idx = self.model, team.tile_idx
        bit, tt = 1 << idx, m.tile_type[idx]
        if tt == TILE_TRAINING:
            return None if (self.trained_mask & bit) else ("TRAIN", 0, 0)
        if tt == TILE_MERCHANT:
            if (self.occupied_mask & bit) or (self.traded_mask & bit) or self.conquest_points < m.merchant_price:
                return None
            admitted, ap_spent = self._check_ap(team, idx)
            return ("TRADE", 0, ap_spent) if admitted else None
        if tt not in _OCCUPY_ALLOWED or (self.occupied_mask & bit):
            return None
        if tt == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[idx] is not None and team.trial_count >= m.max_trial_buffs_per_team:
            return None
        food_cost = m.challenge_food(idx, has_bagua=self.has_bagua, has_supply=team.has_buff(BUFF_KIND_SUPPLY))
        if self.food < food_cost:
            return None
        admitted, ap_spent = self._check_ap(team, idx)
        return ("OCCUPY", food_cost, ap_spent) if admitted else None

    def can_resolve_current_tile(self, team_id: int) -> bool:
        """Return True iff `resolve_current_tile(team_id)` is legal with new tile progress."""
        team = None if self.season_over else self._unlocked_team(team_id)
        return team is not None and self._resolve_plan(team) is not None

    def resolve_current_tile(self, team_id: int) -> bool:
        """Auto-dispatch `TRADE` (302), `TRAIN` (901), or `OCCUPY` on `team_id`'s current tile."""
        team = None if self.season_over else self._unlocked_team(team_id)
        plan = None if team is None else self._resolve_plan(team)
        if team is None or plan is None:
            return False
        cmd, food_cost, ap_spent = plan
        m, idx = self.model, team.tile_idx
        bit, tid = 1 << idx, m.idx_to_tile[idx]
        self.current_team_id = team_id
        if cmd == "TRAIN":
            base_exp = m.resolve_base_exp[idx]
            wm_bonus = m.resolve_wm_bonus_exp[idx] if (base_exp > 0 and team.has_buff(BUFF_KIND_WAR_MERIT)) else 0
            self.exp, self.war_merit_bonus, self.trained_mask = self.exp + base_exp + wm_bonus, self.war_merit_bonus + wm_bonus, self.trained_mask | bit
            if not (self.occupied_mask & bit):
                self.occupied_mask, self.occupied_count = self.occupied_mask | bit, self.occupied_count + 1
            self._consume_strategic(team)
            self._relevel()
        else:
            if ap_spent > 0:
                team.ap -= ap_spent
            if cmd == "TRADE":
                self.conquest_points -= m.merchant_price
                self.traded_mask |= bit
            else:
                self.food -= food_cost
            self._apply_occupy_effects(team, idx)
            if cmd != "TRADE" or m.trade_relevels:
                self._relevel()
        self.lines.append(f"{cmd} T{team_id} {tid}")
        return True

    def buy_level(self, team_id: int, amount: int) -> bool:
        """Day-1 warrant purchase anchored on an unlocked team on owned ground or frontier."""
        team = None if (self.season_over or self.day != 1 or amount <= 0 or amount % PERCENT_BASE != 0) else self._unlocked_team(team_id)
        if team is None:
            return False
        idx, occ = team.tile_idx, self.occupied_mask
        if not (((occ >> idx) & 1) or any((occ >> nb) & 1 for nb in self.model.adj_indices[idx])):
            return False
        self.current_team_id, self.exp, self.purchased_exp = team_id, self.exp + amount, self.purchased_exp + amount
        self._relevel()
        self.lines.append(f"BUY_LEVEL T{team_id} {amount}")
        return True

    def claim_weekly(self, amount: int) -> bool:
        """Claim one atomic weekly EXP item (no War Merit, no buff consumption)."""
        if self.season_over or amount not in self.weekly_pool:
            return False
        rest = list(self.weekly_pool)
        rest.remove(amount)
        self.weekly_pool, self.weekly_claimed_total, self.exp = tuple(rest), self.weekly_claimed_total + amount, self.exp + amount
        self._relevel()
        self.lines.append(f"CLAIM_WEEKLY {amount}")
        return True

    def patrol(self) -> bool:
        """Spend one patrol flag (daily first) sweeping top non-portal tiles with Konoha bonus."""
        if self.season_over or self.occupied_count < self._patrol_min_occupied or (self.daily_patrol_flags <= 0 and self.patrol_flags <= 0):
            return False
        remaining, base, swept, occ = self.model.patrol_count_for_level(self.level), 0, 0, self.occupied_mask
        for lv_mask, pts in self._patrol_buckets:
            if remaining <= 0:
                break
            cnt = (occ & lv_mask).bit_count()
            if cnt > 0:
                take = cnt if cnt < remaining else remaining
                base, swept, remaining = base + take * pts, swept + take, remaining - take
        if swept == 0:
            return False
        if self.daily_patrol_flags > 0:
            self.daily_patrol_flags -= 1
        else:
            self.patrol_flags -= 1
        self.conquest_points += base + ((base * self.model.konoha_patrol_bonus_percent) // PERCENT_BASE if self.has_konoha else 0)
        self.lines.append("PATROL")
        return True

    def select_team(self, team_id: int) -> bool:
        if self.season_over or self._unlocked_team(team_id) is None:
            return False
        if self.current_team_id != team_id:
            self.current_team_id = team_id
            self.lines.append(f"SELECT_TEAM T{team_id}")
        return True

    def end_day(self) -> bool:
        """Advance 05:00 rollover (or terminal season close on `day == season_days` with zero grants)."""
        if self.season_over:
            return False
        self.lines.append("END_DAY")
        m = self.model
        self.day += 1
        if self.day > m.season_days:
            return True
        new_cycle = m.cycle_of_day[self.day]
        if new_cycle != self.weekly_cycle:
            self.weekly_cycle, self.weekly_pool = new_cycle, m.weekly_fresh_pool
        self.food += m.daily_food_for_level(self.level)
        recover, cap = m.daily_action_recovery, m.max_action_storage
        for team in self.teams:
            if team.unlocked:
                team.ap = min(team.ap + recover, cap)
        self.daily_patrol_flags = 1
        self.lines.append(f"Day{self.day}")
        return True

    def close_season(self) -> FastSim:
        while not self.season_over:
            self.end_day()
        return self

    def clone(self, copy_lines: bool = True) -> FastSim:
        dup = FastSim.__new__(FastSim)
        dup.model, dup._patrol_min_occupied, dup._patrol_buckets = self.model, self._patrol_min_occupied, self._patrol_buckets
        dup.day, dup.exp, dup.purchased_exp, dup.level, dup.food = self.day, self.exp, self.purchased_exp, self.level, self.food
        dup.conquest_points, dup.scrolls, dup.daily_patrol_flags, dup.patrol_flags = self.conquest_points, self.scrolls, self.daily_patrol_flags, self.patrol_flags
        dup.weekly_pool, dup.weekly_cycle, dup.weekly_claimed_total = self.weekly_pool, self.weekly_cycle, self.weekly_claimed_total
        dup.occupied_mask, dup.occupied_count, dup.activated_portal_mask = self.occupied_mask, self.occupied_count, self.activated_portal_mask
        dup.bagua_mask, dup.bagua_day, dup.konoha_mask, dup.traded_mask, dup.trained_mask = self.bagua_mask, self.bagua_day, self.konoha_mask, self.traded_mask, self.trained_mask
        dup.teams, dup.current_team_id, dup.total_otm = [t.clone() for t in self.teams], self.current_team_id, self.total_otm
        dup.camp_food_gained, dup.war_merit_bonus, dup.lines = self.camp_food_gained, self.war_merit_bonus, (list(self.lines) if copy_lines else [])
        return dup

    def to_candidate(self, tag: str = "sim") -> RouteCandidate:
        return RouteCandidate(
            lines=list(self.lines), pure_exp=self.pure_exp, food_left=self.food,
            total_otm=self.total_otm, occupied_count=self.occupied_count,
            closed_days=self.day - 1, bagua_day=self.bagua_day,
            camp_food=self.camp_food_gained, war_merit_bonus=self.war_merit_bonus, tag=tag,
        )


def _split_day_chunks(lines: Iterable[str]) -> list[tuple[int | None, list[dict[str, Any]]]]:
    chunks: list[tuple[int | None, list[str]]] = []
    cur_day, cur_buf = None, []
    for raw in lines:
        s = raw.lstrip("\ufeff").strip()
        if not s:
            continue
        if s.startswith("Day"):
            if cur_day is not None or cur_buf:
                chunks.append((cur_day, cur_buf))
            cur_day, cur_buf = int(s.removeprefix("Day").split()[0].rstrip(":")), []
        else:
            cur_buf.append(raw)
    if cur_day is not None or cur_buf:
        chunks.append((cur_day, cur_buf))
    return [(d, parse_txt_route_actions(buf)) for d, buf in chunks]


def _is_redundant_portal_exit(prev: dict[str, Any] | None, tid: int, target: int, tp_map: dict[int, int]) -> bool:
    return prev is not None and prev["kind"] == "TELEPORT" and prev["team_id"] == tid and prev["target_tile_id"] == target and target in tp_map


def replay_route_lines(model: SeasonModel, lines: Iterable[str], *, stop_before_day: int | None = None) -> FastSim:
    """Replay canonical route text lines on `FastSim`, optionally stopping before a day."""
    sim = FastSim(model)
    if stop_before_day is not None and sim.day >= stop_before_day:
        return sim
    t_map, tp_map = model.tile_to_idx, model.data.teleport_map
    for header_day, actions in _split_day_chunks(lines):
        if header_day is not None and sim.day != header_day:
            raise ValueError(f"Expected Day {sim.day}, got Day{header_day}")
        if stop_before_day is not None and sim.day >= stop_before_day:
            return sim
        prev: dict[str, Any] | None = None
        for act in actions:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "END_DAY":
                if not sim.end_day():
                    raise ValueError(f"Illegal END_DAY on Day {sim.day}")
                if stop_before_day is not None and sim.day >= stop_before_day:
                    return sim
                prev = act
                continue
            if cmd == "BUY_LEVEL":
                ok = sim.buy_level(tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                ok = sim.select_team(tid)
            elif cmd == "CLAIM_WEEKLY":
                ok = sim.claim_weekly(act["amount"])
            elif cmd == "PATROL":
                ok = sim.patrol()
            elif cmd == "MOVE":
                dest_idx = t_map.get(target)
                ok = dest_idx is not None and sim.step_walk(tid, dest_idx, family=act["family"])
            elif cmd == "TELEPORT":
                dest_idx, team = t_map.get(target), sim._unlocked_team(tid)
                ok = team is not None and dest_idx is not None and model.portal_partner_idx[team.tile_idx] == dest_idx and sim.step_portal(tid)
            elif cmd == "SCROLL_TELEPORT":
                dest_idx = t_map.get(target)
                ok = dest_idx is not None and sim.step_scroll(tid, dest_idx)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and _is_redundant_portal_exit(prev, tid, target, tp_map):
                    prev = act
                    continue
                team, dest_idx = sim._unlocked_team(tid), t_map.get(target)
                tt = model.tile_type[dest_idx] if dest_idx is not None else -1
                bad = team is None or dest_idx is None or team.tile_idx != dest_idx or (cmd == "TRADE" and tt != TILE_MERCHANT) or (cmd == "TRAIN" and tt != TILE_TRAINING) or (cmd == "OCCUPY" and tt in _OCCUPY_BLOCKED)
                if bad:
                    ok = False
                elif cmd == "TRAIN" and (sim.trained_mask & (1 << dest_idx)):  # type: ignore[operator]
                    sim.current_team_id = tid
                    sim.lines.append(f"TRAIN T{tid} {target}")
                    ok = True
                else:
                    ok = sim.resolve_current_tile(tid)
            else:
                raise ValueError(f"Unknown route command: {cmd}")
            if not ok:
                raise ValueError(f"Illegal {cmd} ({act}) on Day {sim.day}")
            prev = act
    return sim


def verify_against_engine(model: SeasonModel, lines: Iterable[str]) -> dict[str, Any]:
    """Strictly replay `lines` step-by-step on `model.eng` with `allow_gaps=False`."""
    eng, data = model.eng, model.eng.data
    RulesEngine.clear_movement_caches()
    s = eng.initial_state()
    total_otm = camp_food = war_merit_bonus = actions_count = 0
    bagua_day: int | None = None
    _sel = lambda st, t_id: st if st.current_team_id == t_id else eng.apply(st, Action(ActionKind.SELECT_TEAM, team_id=t_id), allow_gaps=False).state

    for header_day, actions in _split_day_chunks(lines):
        if header_day is not None and s.day != header_day:
            raise ValueError(f"Expected Day {s.day}, got Day{header_day}")
        prev: dict[str, Any] | None = None
        for act in actions:
            cmd, tid, target = act["kind"], act["team_id"], act["target_tile_id"]
            if cmd == "BUY_LEVEL":
                s = apply_buy_level(eng, s, tid, act["amount"])
            elif cmd == "SELECT_TEAM":
                s = _sel(s, tid)
            elif cmd == "CLAIM_WEEKLY":
                s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
            elif cmd in ("PATROL", "END_DAY"):
                s = eng.apply(s, Action(ActionKind[cmd]), allow_gaps=False).state
            elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT"):
                s = _sel(s, tid)
                fam_name = act["family"] or (_FAM_PORTAL if cmd == "TELEPORT" else _FAM_FLY if cmd == "SCROLL_TELEPORT" else None)
                res = eng.apply(s, Action(ActionKind[cmd], team_id=tid, target_tile_id=target, family=MovementFamily[fam_name] if fam_name else None), allow_gaps=False)
                if cmd == "MOVE":
                    total_otm += res.food_spent if target in s.occupied_tiles else max(0, res.food_spent - eng.move_food_cost(s, target))
                s = res.state
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if cmd == "OCCUPY" and _is_redundant_portal_exit(prev, tid, target, data.teleport_map):
                    prev = act
                    continue
                s, had_bagua = _sel(s, tid), eng.has_bagua(s)
                res = eng.apply(s, Action(ActionKind[cmd], team_id=tid, target_tile_id=target), allow_gaps=False)
                if cmd == "OCCUPY" and data.tiles[target].type == TILE_CAMP:
                    camp_food += res.state.food - s.food + res.food_spent
                if res.breakdown and res.breakdown.war_merit_bonus_exp:
                    war_merit_bonus += res.breakdown.war_merit_bonus_exp
                s = res.state
                if not had_bagua and eng.has_bagua(s):
                    bagua_day = s.day
            else:
                raise ValueError(f"Unknown route command: {cmd}")
            actions_count, prev = actions_count + 1, act

    return {
        "season_id": model.season_id, "map_id": model.map_id, "day": s.day,
        "season_over": eng.season_over(s), "closed_days": s.day - 1, "exp": s.exp,
        "purchased_exp": s.purchased_exp, "pure_exp": s.pure_exp, "level": s.level,
        "food": s.food, "food_left": s.food, "conquest_points": s.conquest_points,
        "scrolls": s.teleport_scrolls, "occupied_count": len(s.occupied_tiles),
        "total_otm": total_otm, "total_otm_food": total_otm,
        "has_bagua": eng.has_bagua(s), "bagua_day": bagua_day, "has_konoha": eng.has_konoha_badge_set(s),
        "camp_food": camp_food, "camp_food_gained": camp_food, "war_merit_bonus": war_merit_bonus,
        "weekly_claimed_total": s.weekly_claimed_total, "trial_loadout_verified": eng.track_trial_buffs,
        "actions_count": actions_count,
    }


__all__ = ["FastTeam", "FastSim", "replay_route_lines", "verify_against_engine", "REUSABLE_TILE_TYPES"]
