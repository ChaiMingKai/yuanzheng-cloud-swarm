"""Zero-allocation bitboard micro-simulator with exact `RulesEngine` parity."""
from __future__ import annotations

from collections import OrderedDict, deque
import threading
from typing import Any, Iterable
import weakref

import numpy as np

from rules_engine import (
    Action, ActionKind, MovementFamily, RulesEngine, apply_buy_level, parse_txt_route_actions,
)
from solver._fast_kernel import (
    ModelKernelTables,
    get_kernel_tables,
    kernel_flying_legal,
    kernel_otm_steps,
    kernel_owned_bfs,
    kernel_reachable_walk_and_flying,
    mask_int_to_words,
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
_TLS = threading.local()
_PARSED_CHUNKS_CACHE: OrderedDict[tuple[str, ...], list[tuple[int | None, list[dict[str, Any]]]]] = OrderedDict()
_PARSED_CHUNKS_MAX = 128


def _get_tls_scratch(n: int, n_words: int):
    buf = getattr(_TLS, "buf", None)
    if buf is None or buf[0] < n or buf[1] < n_words:
        cap_n = max(n, 64)
        cap_w = max(n_words, 2)
        buf = (
            cap_n,
            cap_w,
            np.empty(cap_n, dtype=np.int32),   # 2: dist_buf
            np.empty(cap_w, dtype=np.uint64),  # 3: vis_f
            np.empty(cap_w, dtype=np.uint64),  # 4: vis_b
            np.empty(cap_n, dtype=np.int32),   # 5: qf
            np.empty(cap_n, dtype=np.int32),   # 6: qb
            np.empty(cap_w, dtype=np.uint64),  # 7: out_w_mask
            np.empty(cap_w, dtype=np.uint64),  # 8: out_f_mask
            np.empty(cap_n, dtype=np.int32),   # 9: walk_nodes
            np.empty(cap_n, dtype=np.int32),   # 10: walk_cost
            np.empty(cap_n, dtype=np.int8),    # 11: walk_fam
            np.empty(cap_n, dtype=np.int32),   # 12: fly_nodes
        )
        _TLS.buf = buf
    return buf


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
        tb = self.trial_buffs
        dup.trial_count, dup.trial_buffs = self.trial_count, (list(tb) if tb else [])
        q = self.buff_queues
        dup.buff_queues = (
            (list(q[0]), list(q[1]), list(q[2]))
            if (q[0] or q[1] or q[2])
            else ([], [], [])
        )
        return dup


class FastSim:
    """Zero-allocation bitboard micro-simulator with 100% sealed `RulesEngine` parity."""

    __slots__ = (
        "model", "_kt", "_occ_w", "_occ_sync_mask", "_patrol_min_occupied", "_patrol_buckets",
        "day", "exp", "purchased_exp", "level", "food", "conquest_points", "scrolls",
        "daily_patrol_flags", "patrol_flags", "weekly_pool", "weekly_cycle", "weekly_claimed_total",
        "occupied_mask", "occupied_count", "activated_portal_mask",
        "_bagua_mask", "_has_bagua", "bagua_day", "_konoha_mask", "_has_konoha",
        "traded_mask", "trained_mask",
        "teams", "current_team_id", "total_otm", "camp_food_gained", "war_merit_bonus", "lines",
    )

    def __init__(self, model: SeasonModel) -> None:
        self.model = model
        kt = get_kernel_tables(model)
        self._kt: ModelKernelTables = kt
        self._occ_w: np.ndarray | None = None
        self._patrol_min_occupied: int = getattr(model, "patrol_unlock_min_occupied", PATROL_UNLOCK_MIN_OCCUPIED)
        self._patrol_buckets = _patrol_level_buckets(model)
        self.day, self.exp, self.purchased_exp, self.level = 1, model.starting_exp, 0, model.starting_level
        self.food, self.conquest_points, self.scrolls = model.starting_food, 0, model.starting_scrolls
        self.daily_patrol_flags, self.patrol_flags = 1, 0
        self.weekly_pool: tuple[int, ...] = model.weekly_fresh_pool
        self.weekly_cycle, self.weekly_claimed_total = model.cycle_of_day[1], 0
        self.occupied_mask, self.occupied_count = 1 << model.start_idx, 1
        self._occ_sync_mask: int = -1
        self.activated_portal_mask = self.traded_mask = self.trained_mask = 0
        self._bagua_mask = 0
        self._has_bagua = 0 >= model.bagua_required_count
        self._konoha_mask = 0
        self._has_konoha = bool(model.konoha_badge_bits_by_id) and (0 >= model.konoha_required_count)
        self.bagua_day: int | None = None
        self.teams: list[FastTeam] = [
            FastTeam(t_id, t_id == 0, model.start_idx, model.team0_start_actions if t_id == 0 else 0)
            for t_id in range(model.max_teams)
        ]
        self.current_team_id = self.total_otm = self.camp_food_gained = self.war_merit_bonus = 0
        self.lines: list[str] = ["Day1"]

    def _sync_occ_words(self) -> np.ndarray:
        occ_w = self._occ_w
        if occ_w is None:
            occ_w = np.empty(self._kt.n_words, dtype=np.uint64)
            self._occ_w = occ_w
            mask_int_to_words(self.occupied_mask, self._kt.n_words, occ_w)
            self._occ_sync_mask = self.occupied_mask
        elif self._occ_sync_mask != self.occupied_mask:
            mask_int_to_words(self.occupied_mask, self._kt.n_words, occ_w)
            self._occ_sync_mask = self.occupied_mask
        return occ_w

    def _mark_occupied(self, idx: int, bit: int) -> None:
        if not (self.occupied_mask & bit):
            occ_w = self._occ_w
            if occ_w is not None:
                if self._occ_sync_mask != self.occupied_mask:
                    mask_int_to_words(self.occupied_mask, self._kt.n_words, occ_w)
                occ_w[idx >> 6] |= np.uint64(1) << np.uint64(idx & 63)
                self.occupied_mask |= bit
                self.occupied_count += 1
                self._occ_sync_mask = self.occupied_mask
            else:
                self.occupied_mask |= bit
                self.occupied_count += 1

    @property
    def season_over(self) -> bool:
        return self.day > self.model.season_days

    @property
    def pure_exp(self) -> int:
        return self.exp - self.purchased_exp

    @property
    def bagua_mask(self) -> int:
        return self._bagua_mask

    @bagua_mask.setter
    def bagua_mask(self, val: int) -> None:
        self._bagua_mask = val
        self._has_bagua = val.bit_count() >= self.model.bagua_required_count

    @property
    def konoha_mask(self) -> int:
        return self._konoha_mask

    @konoha_mask.setter
    def konoha_mask(self, val: int) -> None:
        self._konoha_mask = val
        m = self.model
        self._has_konoha = bool(m.konoha_badge_bits_by_id) and val.bit_count() >= m.konoha_required_count

    @property
    def has_bagua(self) -> bool:
        return self._has_bagua

    @property
    def has_konoha(self) -> bool:
        return self._has_konoha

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
        self._mark_occupied(idx, bit)
        base_exp = m.occupy_base_exp[idx]
        if base_exp > 0:
            wm = m.resolve_wm_bonus_exp[idx] if team.has_buff(BUFF_KIND_WAR_MERIT) else 0
            self.exp, self.war_merit_bonus = self.exp + base_exp + wm, self.war_merit_bonus + wm
        if m.bagua_bit[idx]:
            bbit = m.bagua_bit[idx]
            if not (self._bagua_mask & bbit):
                had = self._has_bagua
                self._bagua_mask |= bbit
                if not had and self._bagua_mask.bit_count() >= m.bagua_required_count:
                    self._has_bagua = True
                    self.bagua_day = self.day
        kbit = m.konoha_bit[idx]
        if kbit and not (self._konoha_mask & kbit):
            self._konoha_mask |= kbit
            if not self._has_konoha and m.konoha_badge_bits_by_id and self._konoha_mask.bit_count() >= m.konoha_required_count:
                self._has_konoha = True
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
        if self.occupied_count <= 48:
            occ = self.occupied_mask
            adj_m = self.model.adj_masks
            vis = 1 << source_idx
            res = {source_idx: 0}
            q_u = [source_idx]
            q_d = [0]
            head = 0
            while head < len(q_u):
                u = q_u[head]
                du = q_d[head] + 1
                head += 1
                rem = adj_m[u] & occ & ~vis
                while rem:
                    lsb = rem & -rem
                    rem ^= lsb
                    vis |= lsb
                    nb = lsb.bit_length() - 1
                    res[nb] = du
                    q_u.append(nb)
                    q_d.append(du)
            return res
        kt = self._kt
        occ_w = self._sync_occ_words()
        buf = _get_tls_scratch(kt.num_tiles, kt.n_words)
        dist_buf, vis_w, q_buf = buf[2], buf[3][: kt.n_words], buf[5]
        tail = kernel_owned_bfs(source_idx, occ_w, kt.adj_mat, kt.adj_deg, dist_buf, vis_w, q_buf)
        nodes = q_buf[:tail]
        return dict(zip(nodes.tolist(), dist_buf[nodes].tolist()))

    def _py_reachable_moves(self, src: int, want_fly: bool) -> tuple[dict[int, tuple[int, str]], list[int]]:
        occ = self.occupied_mask
        m = self.model
        adj_m = m.adj_masks
        reent = m.is_reenterable_occupied
        cost_unocc, cost_occ = self._move_costs()
        food = self.food
        src_occ = bool((occ >> src) & 1)
        walks: dict[int, tuple[int, str]] = {}
        fly_mask = 0
        if src_occ:
            unocc_src = adj_m[src] & ~occ
            if want_fly:
                fly_mask |= unocc_src
            if food >= cost_unocc:
                rem = unocc_src
                while rem:
                    lsb = rem & -rem
                    rem ^= lsb
                    walks[lsb.bit_length() - 1] = (cost_unocc, _FAM_CONT)
        vis = 1 << src
        q_u = [src]
        q_d = [0]
        head = 0
        do_fly = want_fly and src_occ
        while head < len(q_u):
            u = q_u[head]
            du = q_d[head] + 1
            head += 1
            rem = adj_m[u] & occ & ~vis
            while rem:
                lsb = rem & -rem
                rem ^= lsb
                vis |= lsb
                nb = lsb.bit_length() - 1
                q_u.append(nb)
                q_d.append(du)
                fc = cost_occ * du
                if reent[nb]:
                    if fc <= food:
                        walks[nb] = (fc, _FAM_OTM)
                    if do_fly:
                        fly_mask |= lsb
                unocc_nb = adj_m[nb] & ~occ
                if do_fly:
                    fly_mask |= unocc_nb
                fc_nb = fc + cost_unocc
                if fc_nb <= food:
                    fr = unocc_nb
                    while fr:
                        fl = fr & -fr
                        fr ^= fl
                        f_idx = fl.bit_length() - 1
                        prev = walks.get(f_idx)
                        if prev is None or fc_nb < prev[0]:
                            walks[f_idx] = (fc_nb, _FAM_OTM)
        if not fly_mask:
            return walks, []
        flies: list[int] = []
        while fly_mask:
            lsb = fly_mask & -fly_mask
            fly_mask ^= lsb
            flies.append(lsb.bit_length() - 1)
        return walks, flies

    def reachable_moves_combined(self, team_id: int) -> tuple[dict[int, tuple[int, str]], list[int]]:
        """Single-pass BFS returning `(walk_moves, flying_targets)` simultaneously."""
        team = None if self.season_over else self._unlocked_team(team_id)
        if team is None:
            return {}, []
        if self.occupied_count <= 48:
            return self._py_reachable_moves(team.tile_idx, self.scrolls > 0)
        kt = self._kt
        occ_w = self._sync_occ_words()
        cost_unocc, cost_occ = self._move_costs()
        want_fly = 1 if self.scrolls > 0 else 0
        buf = _get_tls_scratch(kt.num_tiles, kt.n_words)
        nw = kt.n_words
        w_cnt, f_cnt = kernel_reachable_walk_and_flying(
            team.tile_idx, self.food, cost_unocc, cost_occ, want_fly,
            occ_w, kt.is_reenterable, kt.adj_mat, kt.adj_deg,
            buf[2], buf[3][:nw], buf[5], buf[7][:nw], buf[8][:nw],
            buf[9], buf[10], buf[11], buf[12],
        )
        wn = buf[9][:w_cnt]
        walks = {
            u: (c, _FAM_CONT if f == 1 else _FAM_OTM)
            for u, c, f in zip(wn.tolist(), buf[10][wn].tolist(), buf[11][wn].tolist())
        }
        flies = sorted(buf[12][:f_cnt].tolist()) if f_cnt > 0 else []
        return walks, flies

    def reachable_walk_moves(self, team_id: int) -> dict[int, tuple[int, str]]:
        """Legal walking moves `dest_idx -> (food_cost, family_str)` filtered by `food >= cost`."""
        team = None if self.season_over else self._unlocked_team(team_id)
        if team is None:
            return {}
        if self.occupied_count <= 48:
            return self._py_reachable_moves(team.tile_idx, False)[0]
        kt = self._kt
        occ_w = self._sync_occ_words()
        cost_unocc, cost_occ = self._move_costs()
        buf = _get_tls_scratch(kt.num_tiles, kt.n_words)
        nw = kt.n_words
        w_cnt, _ = kernel_reachable_walk_and_flying(
            team.tile_idx, self.food, cost_unocc, cost_occ, 0,
            occ_w, kt.is_reenterable, kt.adj_mat, kt.adj_deg,
            buf[2], buf[3][:nw], buf[5], buf[7][:nw], buf[8][:nw],
            buf[9], buf[10], buf[11], buf[12],
        )
        wn = buf[9][:w_cnt]
        return {
            u: (c, _FAM_CONT if f == 1 else _FAM_OTM)
            for u, c, f in zip(wn.tolist(), buf[10][wn].tolist(), buf[11][wn].tolist())
        }

    def legal_flying_targets(self, team_id: int) -> list[int]:
        """Legal Flying Raijin destinations within physically hex-connected owned tiles only."""
        team = None if (self.season_over or self.scrolls <= 0) else self._unlocked_team(team_id)
        if team is None or not ((self.occupied_mask >> team.tile_idx) & 1):
            return []
        if self.occupied_count <= 48:
            return self._py_reachable_moves(team.tile_idx, True)[1]
        kt = self._kt
        occ_w = self._sync_occ_words()
        cost_unocc, cost_occ = self._move_costs()
        buf = _get_tls_scratch(kt.num_tiles, kt.n_words)
        nw = kt.n_words
        _, f_cnt = kernel_reachable_walk_and_flying(
            team.tile_idx, 0, cost_unocc, cost_occ, 1,
            occ_w, kt.is_reenterable, kt.adj_mat, kt.adj_deg,
            buf[2], buf[3][:nw], buf[5], buf[7][:nw], buf[8][:nw],
            buf[9], buf[10], buf[11], buf[12],
        )
        return sorted(buf[12][:f_cnt].tolist()) if f_cnt > 0 else []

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
            if dest_occ and not m.is_reenterable_occupied[dest_idx]:
                return False
            if self.occupied_count <= 48:
                adj_m = m.adj_masks
                target_m = (1 << dest_idx) if dest_occ else (adj_m[dest_idx] & occ & ~(1 << src))
                steps = 0
                if target_m:
                    vis = 1 << src
                    q_u = [src]
                    q_d = [0]
                    head = 0
                    while head < len(q_u):
                        u = q_u[head]
                        du = q_d[head] + 1
                        head += 1
                        rem = adj_m[u] & occ & ~vis
                        if rem & target_m:
                            steps = du
                            break
                        while rem:
                            lsb = rem & -rem
                            rem ^= lsb
                            vis |= lsb
                            q_u.append(lsb.bit_length() - 1)
                            q_d.append(du)
            else:
                kt = self._kt
                occ_w = self._sync_occ_words()
                buf = _get_tls_scratch(kt.num_tiles, kt.n_words)
                nw = kt.n_words
                steps = kernel_otm_steps(
                    src, dest_idx, occ_w, kt.adj_mat, kt.adj_deg,
                    buf[3][:nw], buf[4][:nw], buf[5], buf[6],
                )
            if steps >= 1:
                otm_cost = cost_occ * steps
                chosen_cost = otm_cost if dest_occ else (otm_cost + cost_unocc)
                chosen_family = _FAM_OTM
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
                if active:
                    self._mark_occupied(ep, 1 << ep)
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
        src = team.tile_idx
        if self.occupied_count <= 48:
            occ = self.occupied_mask
            if not ((occ >> src) & 1):
                return False
            if (occ >> dest_idx) & 1:
                if not m.is_reenterable_occupied[dest_idx]:
                    return False
                target_m = 1 << dest_idx
            else:
                target_m = m.adj_masks[dest_idx] & occ
                if not target_m:
                    return False
            ok_fly = bool(target_m & (1 << src))
            if not ok_fly:
                adj_m = m.adj_masks
                vis = 1 << src
                q_u = [src]
                head = 0
                while head < len(q_u):
                    u = q_u[head]
                    head += 1
                    rem = adj_m[u] & occ & ~vis
                    if rem & target_m:
                        ok_fly = True
                        break
                    while rem:
                        lsb = rem & -rem
                        rem ^= lsb
                        vis |= lsb
                        q_u.append(lsb.bit_length() - 1)
            if not ok_fly:
                return False
        else:
            kt = self._kt
            occ_w = self._sync_occ_words()
            buf = _get_tls_scratch(kt.num_tiles, kt.n_words)
            nw = kt.n_words
            if not kernel_flying_legal(
                src, dest_idx, occ_w, kt.is_reenterable, kt.adj_mat, kt.adj_deg,
                buf[3][:nw], buf[4][:nw], buf[5], buf[6],
            ):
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
            self._mark_occupied(idx, bit)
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
        dup.model, dup._kt = self.model, self._kt
        occ_w = self._occ_w
        dup._occ_w = None if occ_w is None else occ_w.copy()
        dup._occ_sync_mask = self._occ_sync_mask
        dup._patrol_min_occupied, dup._patrol_buckets = self._patrol_min_occupied, self._patrol_buckets
        dup.day, dup.exp, dup.purchased_exp, dup.level, dup.food = self.day, self.exp, self.purchased_exp, self.level, self.food
        dup.conquest_points, dup.scrolls, dup.daily_patrol_flags, dup.patrol_flags = self.conquest_points, self.scrolls, self.daily_patrol_flags, self.patrol_flags
        dup.weekly_pool, dup.weekly_cycle, dup.weekly_claimed_total = self.weekly_pool, self.weekly_cycle, self.weekly_claimed_total
        dup.occupied_mask, dup.occupied_count, dup.activated_portal_mask = self.occupied_mask, self.occupied_count, self.activated_portal_mask
        dup._bagua_mask, dup._has_bagua, dup.bagua_day = self._bagua_mask, self._has_bagua, self.bagua_day
        dup._konoha_mask, dup._has_konoha, dup.traded_mask, dup.trained_mask = self._konoha_mask, self._has_konoha, self.traded_mask, self.trained_mask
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
    cache_key: tuple[str, ...] | None = None
    if isinstance(lines, (list, tuple)):
        cache_key = tuple(lines)
        cached = _PARSED_CHUNKS_CACHE.get(cache_key)
        if cached is not None:
            _PARSED_CHUNKS_CACHE.move_to_end(cache_key)
            return cached
        iter_lines: Iterable[str] = cache_key
    else:
        iter_lines = lines

    chunks: list[tuple[int | None, list[str]]] = []
    cur_day, cur_buf = None, []
    for raw in iter_lines:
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
    parsed = [(d, parse_txt_route_actions(buf)) for d, buf in chunks]
    if cache_key is not None:
        _PARSED_CHUNKS_CACHE[cache_key] = parsed
        while len(_PARSED_CHUNKS_CACHE) > _PARSED_CHUNKS_MAX:
            _PARSED_CHUNKS_CACHE.popitem(last=False)
    return parsed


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
