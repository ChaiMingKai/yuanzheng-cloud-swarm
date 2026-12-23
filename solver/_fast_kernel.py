"""Cache-line-packed bitboard micro-simulator & graph kernels (Numba JIT + pure-Python fallback).

Design principles:
- 100% map- and rule-agnostic: every constant, cost, level table, and policy flag is loaded
  dynamically from `SeasonModel`.
- Data-oriented flat array layout (6 model arrays + 4 state arrays + 2 BFS scratch arrays)
  with the action-dispatch loop fully flattened inside each kernel (zero per-op function
  calls, zero NRT atomic refcount traffic inside hot loops):
  * `tprop: int32[N, 16]` packs all 16 per-tile properties into one 64-byte CPU cache line.
  * `masks_w: uint64[3, n_words]` packs `occupied`, `trained`, `traded` bitboards contiguously.
  * `team_buf: int32[max_teams, 64]` packs team state and 3 FIFO buff ring buffers together.
  * Transparent pure-Python fallback when Numba is unavailable.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import threading
from typing import Any, Iterable, NamedTuple
import weakref

import numpy as np

from rules_engine import parse_txt_route_actions
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    PATROL_UNLOCK_MIN_OCCUPIED,
    PERCENT_BASE,
    REUSABLE_TILE_TYPES,
    SeasonModel,
    TILE_BARRIER,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    TILE_WATCHTOWER,
)

try:
    from numba import njit as _njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def _njit(*_args, **_kwargs):
        def _deco(fn):
            return fn

        return _deco


# ---------------------------------------------------------------------------
# Compact Action Stream Opcodes
# ---------------------------------------------------------------------------
OP_END_DAY = 0
OP_BUY_LEVEL = 1
OP_SELECT_TEAM = 2
OP_CLAIM_WEEKLY = 3
OP_PATROL = 4
OP_MOVE_AUTO = 5
OP_MOVE_CONT = 6
OP_MOVE_OTM = 7
OP_PORTAL = 8
OP_SCROLL = 9
OP_RESOLVE = 10
OP_OCCUPY = 11
OP_TRADE = 12
OP_TRAIN = 13

# ---------------------------------------------------------------------------
# Per-Tile 64-Byte Cache-Line Property Indices (`tprop[idx, col]`, int32[N, 16])
# ---------------------------------------------------------------------------
TP_TYPE = 0
TP_LEVEL = 1
TP_AP = 2
TP_PATROL_PTS = 3
TP_OCC_EXP = 4
TP_RES_EXP = 5
TP_WM_EXP = 6
TP_CH_BASE = 7
TP_CH_BG = 8
TP_CH_SUP = 9
TP_CH_BOTH = 10
TP_WT_KIND = 11
TP_WT_CHG = 12
TP_PORTAL_PARTNER = 13
TP_PORTAL_GRP = 14
TP_FLAGS = 15
TP_COLS = 16

# ---------------------------------------------------------------------------
# Model Config Vector Indices (`cfg`, int64[CFG_LEN])
# ---------------------------------------------------------------------------
CFG_NUM_TILES = 0
CFG_N_WORDS = 1
CFG_START_IDX = 2
CFG_SEASON_DAYS = 3
CFG_MAX_TEAMS = 4
CFG_MAX_LEVEL = 5
CFG_EXP_PER_LEVEL = 6
CFG_STARTING_EXP = 7
CFG_STARTING_LEVEL = 8
CFG_STARTING_FOOD = 9
CFG_STARTING_SCROLLS = 10
CFG_MAX_SCROLLS = 11
CFG_TEAM0_START_AP = 12
CFG_SPAWN_AP = 13
CFG_DAILY_AP_REC = 14
CFG_MAX_AP_STORAGE = 15
CFG_MOVE_UNOCC = 16
CFG_MOVE_OCC = 17
CFG_BG_MOVE_UNOCC = 18
CFG_BG_MOVE_OCC = 19
CFG_PORTAL_AP_COST = 20
CFG_PORTAL_REMOTE_EXP = 21
CFG_PORTAL_ACT_NEAR = 22
CFG_PORTAL_ACT_REMOTE = 23
CFG_PORTAL_CONSUMES_BUFF = 24
CFG_MERCHANT_PRICE = 25
CFG_KONOHA_BONUS_PCT = 26
CFG_BAGUA_REQ = 27
CFG_KONOHA_REQ = 28
CFG_HAS_KONOHA_THEME = 29
CFG_PATROL_MIN_OCC = 30
CFG_TRACK_TRIAL_BUFFS = 31
CFG_MAX_TRIAL_BUFFS = 32
CFG_POLICY_FLAGS = 33
CFG_N_PATROL_LV = 34
CFG_N_UNLOCKS = 35
CFG_DF_MAX_LV = 36
CFG_PC_MAX_LV = 37
CFG_WK_FRESH_LEN = 38
CFG_WK_FRESH_BASE = 39
_MAX_WEEKLY_ITEMS = 8
CFG_LEN = CFG_WK_FRESH_BASE + _MAX_WEEKLY_ITEMS

SCH_CYCLE = 0
SCH_CAMP_FOOD = 1
SCH_DAILY_FOOD = 2
SCH_PATROL_CNT = 3

AUX_PATROL_LV_PTS = 0
AUX_PATROL_LV_ORD = 1
AUX_UNLOCK_TIDS = 2
AUX_UNLOCK_LVS = 3

# ---------------------------------------------------------------------------
# Mutable State Vector Indices (`sc`, int64[ST_SCALAR_LEN])
# ---------------------------------------------------------------------------
ST_DAY = 0
ST_EXP = 1
ST_PURCHASED = 2
ST_LEVEL = 3
ST_FOOD = 4
ST_CP = 5
ST_SCROLLS = 6
ST_DAILY_PF = 7
ST_PF = 8
ST_OCC_CNT = 9
ST_ACT_PORTAL = 10
ST_BG_MASK = 11
ST_HAS_BG = 12
ST_BG_DAY = 13
ST_KN_MASK = 14
ST_HAS_KN = 15
ST_CUR_TID = 16
ST_TOTAL_OTM = 17
ST_CAMP_FOOD = 18
ST_WM_BONUS = 19
ST_WK_CYCLE = 20
ST_WK_CLAIMED = 21
ST_WK_LEN = 22
ST_WK_BASE = 23
ST_SCALAR_LEN = ST_WK_BASE + _MAX_WEEKLY_ITEMS

TM_UNLK = 0
TM_POS = 1
TM_AP = 2
TM_TR_CNT = 3
TM_BQ_H0 = 4
TM_BQ_T0 = 7
TM_BQ_BASE = 10
_BUFF_Q_CAP = 16
_BUFF_Q_MASK = _BUFF_Q_CAP - 1
TM_COLS = 64

MSK_OCC = 0
MSK_TR = 1
MSK_TD = 2


# ---------------------------------------------------------------------------
# Python-Side Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelKernelTables:
    """Immutable cache-line-packed kernel tables derived strictly from `SeasonModel`."""

    num_tiles: int
    n_words: int
    max_deg: int
    max_teams: int
    n_lv: int
    cfg: np.ndarray
    tprop: np.ndarray
    adj_mat: np.ndarray
    adj_deg: np.ndarray
    sched: np.ndarray
    aux_tbl: np.ndarray
    is_reenterable: np.ndarray


class SimStatePack(NamedTuple):
    sc: np.ndarray
    masks_w: np.ndarray
    lv_hist: np.ndarray
    team_buf: np.ndarray


class BfsScratch(NamedTuple):
    vis_fb: np.ndarray
    q_fb: np.ndarray


@dataclass(frozen=True)
class EncodedRoute:
    ops: np.ndarray
    tids: np.ndarray
    args: np.ndarray
    op_days: np.ndarray
    header_ok: bool


class DayCheckpoints(NamedTuple):
    ck_op: np.ndarray
    ck_sc: np.ndarray
    ck_masks: np.ndarray
    ck_lv: np.ndarray
    ck_team: np.ndarray


# ---------------------------------------------------------------------------
# Thread Pool & Caches
# ---------------------------------------------------------------------------
_KT_CACHE: dict[int, tuple[weakref.ReferenceType[SeasonModel], ModelKernelTables]] = {}
_POOL_LOCK = threading.Lock()
_SHARED_POOL: ThreadPoolExecutor | None = None
_SHARED_POOL_WORKERS = 0
_ROUTE_CACHE_LOCK = threading.Lock()
_ROUTE_CACHE_MAX = 64
_KERNEL_COUNTER_LOCK = threading.Lock()
_KERNEL_BATCH_EVALS: int = 0


def get_kernel_batch_eval_count() -> int:
    """Return cumulative thread-safe count of bitboard batch candidate evaluations."""
    with _KERNEL_COUNTER_LOCK:
        return int(_KERNEL_BATCH_EVALS)


def get_kernel_workers() -> int:
    """Number of nogil bitboard worker threads (independent of OR-Tools CP workers)."""
    raw = os.environ.get("SOLVER_KERNEL_THREADS")
    if raw is not None:
        try:
            v = int(raw.strip())
            if v >= 1:
                return v
        except ValueError:
            pass
    return max(1, min(12, os.cpu_count() or 1))


def get_shared_pool(max_workers: int | None = None) -> ThreadPoolExecutor:
    """Return the process-wide nogil kernel thread pool (created once, never resized/shutdown)."""
    global _SHARED_POOL, _SHARED_POOL_WORKERS
    with _POOL_LOCK:
        if _SHARED_POOL is None:
            w = max(1, get_kernel_workers(), int(max_workers or 1))
            _SHARED_POOL = ThreadPoolExecutor(max_workers=w, thread_name_prefix="yz_kern")
            _SHARED_POOL_WORKERS = w
        return _SHARED_POOL


def make_state_pack(kt: ModelKernelTables) -> SimStatePack:
    return SimStatePack(
        sc=np.zeros(ST_SCALAR_LEN, dtype=np.int64),
        masks_w=np.zeros((3, kt.n_words), dtype=np.uint64),
        lv_hist=np.zeros(kt.n_lv, dtype=np.int32),
        team_buf=np.zeros((kt.max_teams, TM_COLS), dtype=np.int32),
    )


def make_bfs_scratch(kt: ModelKernelTables) -> BfsScratch:
    return BfsScratch(
        vis_fb=np.zeros((2, kt.n_words), dtype=np.uint64),
        q_fb=np.empty((2, max(1, kt.num_tiles)), dtype=np.int32),
    )


def mask_int_to_words(mask: int, n_words: int, out: np.ndarray | None = None) -> np.ndarray:
    arr = out if out is not None else np.zeros(n_words, dtype=np.uint64)
    if mask == 0:
        arr.fill(0)
        return arr
    raw = mask.to_bytes(n_words * 8, "little")
    arr[:] = np.frombuffer(raw, dtype=np.uint64, count=n_words)
    return arr


def words_to_mask_int(words: np.ndarray) -> int:
    return int.from_bytes(words.tobytes(), "little")


def _build_kernel_tables(model: SeasonModel) -> ModelKernelTables:
    n = model.num_tiles
    n_words = max(1, (n + 63) >> 6)
    max_deg = max((len(nbs) for nbs in model.adj_indices), default=1)
    max_deg = max(1, max_deg)

    adj_mat = np.full((n, max_deg), -1, dtype=np.int32)
    adj_deg = np.zeros(n, dtype=np.int32)
    for i, nbs in enumerate(model.adj_indices):
        adj_deg[i] = len(nbs)
        for j, nb in enumerate(nbs):
            adj_mat[i, j] = nb

    tprop = np.zeros((n, TP_COLS), dtype=np.int32)
    is_reent = np.zeros(n, dtype=np.int8)
    for i in range(n):
        tt = int(model.tile_type[i])
        tprop[i, TP_TYPE] = tt
        tprop[i, TP_LEVEL] = int(model.tile_level[i])
        tprop[i, TP_AP] = int(model.ap_cost[i])
        tprop[i, TP_PATROL_PTS] = int(model.patrol_points[i])
        tprop[i, TP_OCC_EXP] = int(model.occupy_base_exp[i])
        tprop[i, TP_RES_EXP] = int(model.resolve_base_exp[i])
        tprop[i, TP_WM_EXP] = int(model.resolve_wm_bonus_exp[i])
        tprop[i, TP_CH_BASE] = int(model.base_challenge_food[i])
        tprop[i, TP_CH_BG] = int(model.post_bagua_challenge_food[i])
        tprop[i, TP_CH_SUP] = int(model.supply_challenge_food[i])
        tprop[i, TP_CH_BOTH] = int(model.both_discount_challenge_food[i])
        wt = model.watchtower_by_idx.get(i)
        tprop[i, TP_WT_KIND] = int(wt.buff_kind) if wt is not None else -1
        tprop[i, TP_WT_CHG] = int(wt.charges) if wt is not None else 0
        tprop[i, TP_PORTAL_PARTNER] = int(model.portal_partner_idx[i])
        tprop[i, TP_PORTAL_GRP] = int(model.portal_group_idx[i])

        fl = 0
        if tt in REUSABLE_TILE_TYPES:
            fl |= 1
            is_reent[i] = 1
        if model.grants_scroll[i]:
            fl |= 2
        if model.trial_buff_id[i] is not None:
            fl |= 4
        bbit = int(model.bagua_bit[i])
        if bbit != 0:
            fl |= (bbit.bit_length()) << 8
        kbit = int(model.konoha_bit[i])
        if kbit != 0:
            fl |= (kbit.bit_length()) << 16
        tprop[i, TP_FLAGS] = fl

    max_tile_lv = max((int(lv) for lv in model.tile_level), default=1)
    n_lv = max_tile_lv + 2
    lv_pts_map: dict[int, int] = {}
    for i in range(n):
        pts = int(model.patrol_points[i])
        if pts > 0 and model.tile_type[i] != TILE_PORTAL:
            lv_pts_map[int(model.tile_level[i])] = pts
    patrol_lvs_desc = sorted(lv_pts_map.keys(), reverse=True)

    df_arr = list(model.daily_food_by_level)
    pc_arr = list(model.patrol_count_by_level)
    sched_len = max(
        len(model.cycle_of_day),
        len(model.camp_food_by_day),
        len(df_arr),
        len(pc_arr),
        model.season_days + 2,
    )
    sched = np.zeros((4, sched_len), dtype=np.int32)
    for idx_k, v in enumerate(model.cycle_of_day):
        sched[SCH_CYCLE, idx_k] = int(v)
    for idx_k, v in enumerate(model.camp_food_by_day):
        sched[SCH_CAMP_FOOD, idx_k] = int(v)
    for idx_k, v in enumerate(df_arr):
        sched[SCH_DAILY_FOOD, idx_k] = int(v)
    for idx_k, v in enumerate(pc_arr):
        sched[SCH_PATROL_CNT, idx_k] = int(v)

    unlock_pairs = list(model.team_unlock_levels)
    aux_len = max(n_lv, len(patrol_lvs_desc), len(unlock_pairs), 1)
    aux_tbl = np.zeros((4, aux_len), dtype=np.int32)
    for lv_k, pts_k in lv_pts_map.items():
        aux_tbl[AUX_PATROL_LV_PTS, lv_k] = pts_k
    for k, lv_k in enumerate(patrol_lvs_desc):
        aux_tbl[AUX_PATROL_LV_ORD, k] = lv_k
    for k, (tid_u, lv_u) in enumerate(unlock_pairs):
        aux_tbl[AUX_UNLOCK_TIDS, k] = int(tid_u)
        aux_tbl[AUX_UNLOCK_LVS, k] = int(lv_u)

    pflags = 0
    if model.swift_allows_zero_raw_ap:
        pflags |= 1
    if model.grant_buff_after_consume:
        pflags |= 2
    if model.trade_relevels:
        pflags |= 4

    wk_fresh = list(model.weekly_fresh_pool)[:_MAX_WEEKLY_ITEMS]
    cfg = np.zeros(CFG_LEN, dtype=np.int64)
    cfg[CFG_NUM_TILES] = n
    cfg[CFG_N_WORDS] = n_words
    cfg[CFG_START_IDX] = model.start_idx
    cfg[CFG_SEASON_DAYS] = model.season_days
    cfg[CFG_MAX_TEAMS] = model.max_teams
    cfg[CFG_MAX_LEVEL] = model.max_level
    cfg[CFG_EXP_PER_LEVEL] = model.exp_per_level
    cfg[CFG_STARTING_EXP] = model.starting_exp
    cfg[CFG_STARTING_LEVEL] = model.starting_level
    cfg[CFG_STARTING_FOOD] = model.starting_food
    cfg[CFG_STARTING_SCROLLS] = model.starting_scrolls
    cfg[CFG_MAX_SCROLLS] = model.max_scrolls
    cfg[CFG_TEAM0_START_AP] = model.team0_start_actions
    cfg[CFG_SPAWN_AP] = model.new_team_spawn_actions
    cfg[CFG_DAILY_AP_REC] = model.daily_action_recovery
    cfg[CFG_MAX_AP_STORAGE] = model.max_action_storage
    cfg[CFG_MOVE_UNOCC] = model.move_unoccupied_food
    cfg[CFG_MOVE_OCC] = model.move_occupied_food
    cfg[CFG_BG_MOVE_UNOCC] = model.bagua_move_unoccupied_food
    cfg[CFG_BG_MOVE_OCC] = model.bagua_move_occupied_food
    cfg[CFG_PORTAL_AP_COST] = model.portal_action_cost
    cfg[CFG_PORTAL_REMOTE_EXP] = model.portal_remote_exp
    cfg[CFG_PORTAL_ACT_NEAR] = 1 if model.portal_activates_near else 0
    cfg[CFG_PORTAL_ACT_REMOTE] = 1 if model.portal_activates_remote else 0
    cfg[CFG_PORTAL_CONSUMES_BUFF] = model.portal_consumes_buff
    cfg[CFG_MERCHANT_PRICE] = model.merchant_price
    cfg[CFG_KONOHA_BONUS_PCT] = model.konoha_patrol_bonus_percent
    cfg[CFG_BAGUA_REQ] = model.bagua_required_count
    cfg[CFG_KONOHA_REQ] = model.konoha_required_count
    cfg[CFG_HAS_KONOHA_THEME] = 1 if bool(model.konoha_badge_bits_by_id) else 0
    cfg[CFG_PATROL_MIN_OCC] = getattr(model, "patrol_unlock_min_occupied", PATROL_UNLOCK_MIN_OCCUPIED)
    cfg[CFG_TRACK_TRIAL_BUFFS] = 1 if model.track_trial_buffs else 0
    cfg[CFG_MAX_TRIAL_BUFFS] = model.max_trial_buffs_per_team
    cfg[CFG_POLICY_FLAGS] = pflags
    cfg[CFG_N_PATROL_LV] = len(patrol_lvs_desc)
    cfg[CFG_N_UNLOCKS] = len(unlock_pairs)
    cfg[CFG_DF_MAX_LV] = len(df_arr) - 1
    cfg[CFG_PC_MAX_LV] = len(pc_arr) - 1
    cfg[CFG_WK_FRESH_LEN] = len(wk_fresh)
    for k, v in enumerate(wk_fresh):
        cfg[CFG_WK_FRESH_BASE + k] = int(v)

    return ModelKernelTables(
        num_tiles=n,
        n_words=n_words,
        max_deg=max_deg,
        max_teams=model.max_teams,
        n_lv=n_lv,
        cfg=cfg,
        tprop=tprop,
        adj_mat=adj_mat,
        adj_deg=adj_deg,
        sched=sched,
        aux_tbl=aux_tbl,
        is_reenterable=is_reent,
    )


def get_kernel_tables(model: SeasonModel) -> ModelKernelTables:
    key = id(model)
    cached = _KT_CACHE.get(key)
    if cached is not None and cached[0]() is model:
        return cached[1]
    kt = _build_kernel_tables(model)
    try:
        _KT_CACHE[key] = (weakref.ref(model, lambda _r, k=key: _KT_CACHE.pop(k, None)), kt)
    except TypeError:
        pass
    return kt


# ---------------------------------------------------------------------------
# Graph & Bitboard Kernels (Used by Both FastSim & Batch Kernels)
# ---------------------------------------------------------------------------


@_njit(cache=True, nogil=True, boundscheck=False)
def kernel_owned_bfs(
    src: int,
    occ_w: np.ndarray,
    adj_mat: np.ndarray,
    adj_deg: np.ndarray,
    dist_buf: np.ndarray,
    vis_w: np.ndarray,
    q_buf: np.ndarray,
) -> int:
    """Bitboard BFS over occupied tiles from `src`. Returns number of visited nodes."""
    n_words = occ_w.shape[0]
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    for w in range(n_words):
        vis_w[w] = u0
    vis_w[src >> 6] = u1 << np.uint64(src & 63)
    dist_buf[src] = 0
    q_buf[0] = src
    head = 0
    tail = 1
    while head < tail:
        u = q_buf[head]
        head += 1
        du = dist_buf[u] + 1
        deg = adj_deg[u]
        for j in range(deg):
            nb = adj_mat[u, j]
            nw = nb >> 6
            nbit = u1 << np.uint64(nb & 63)
            if (occ_w[nw] & nbit) != u0 and (vis_w[nw] & nbit) == u0:
                vis_w[nw] |= nbit
                dist_buf[nb] = du
                q_buf[tail] = nb
                tail += 1
    return tail


@_njit(cache=True, nogil=True, boundscheck=False)
def kernel_otm_steps(
    src: int,
    dst: int,
    occ_w: np.ndarray,
    adj_mat: np.ndarray,
    adj_deg: np.ndarray,
    vis_f: np.ndarray,
    vis_b: np.ndarray,
    qf: np.ndarray,
    qb: np.ndarray,
) -> int:
    """Bidirectional bitboard BFS returning exact OTM owned-step count from `src` to `dst`."""
    if src == dst:
        return 0
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    n_words = occ_w.shape[0]
    dst_occ = ((occ_w[dst >> 6] >> np.uint64(dst & 63)) & u1) != u0

    deg_s = adj_deg[src]
    if dst_occ:
        for j in range(deg_s):
            if adj_mat[src, j] == dst:
                return 1

    for w in range(n_words):
        vis_f[w] = u0
        vis_b[w] = u0

    vis_f[src >> 6] = u1 << np.uint64(src & 63)
    qf[0] = src
    fh = 0
    ft = 1
    bh = 0
    bt = 0

    if dst_occ:
        vis_b[dst >> 6] = u1 << np.uint64(dst & 63)
        qb[0] = dst
        bt = 1
    else:
        deg_d = adj_deg[dst]
        for j in range(deg_d):
            nb = adj_mat[dst, j]
            if nb == src:
                continue
            nw = nb >> 6
            nbit = u1 << np.uint64(nb & 63)
            if (occ_w[nw] & nbit) != u0 and (vis_b[nw] & nbit) == u0:
                vis_b[nw] |= nbit
                qb[bt] = nb
                bt += 1
        if bt == 0:
            return 0
        for j in range(deg_s):
            nb = adj_mat[src, j]
            if nb == dst:
                continue
            nw = nb >> 6
            nbit = u1 << np.uint64(nb & 63)
            if (vis_b[nw] & nbit) != u0:
                return 1

    d_f = 0
    d_b = 0
    while fh < ft and bh < bt:
        if (ft - fh) <= (bt - bh):
            d_f += 1
            lvl_end = ft
            while fh < lvl_end:
                u = qf[fh]
                fh += 1
                deg_u = adj_deg[u]
                for j in range(deg_u):
                    nb = adj_mat[u, j]
                    nw = nb >> 6
                    nbit = u1 << np.uint64(nb & 63)
                    if (occ_w[nw] & nbit) != u0 and (vis_f[nw] & nbit) == u0:
                        if (vis_b[nw] & nbit) != u0:
                            return d_f + d_b
                        vis_f[nw] |= nbit
                        qf[ft] = nb
                        ft += 1
        else:
            d_b += 1
            lvl_end = bt
            while bh < lvl_end:
                u = qb[bh]
                bh += 1
                deg_u = adj_deg[u]
                for j in range(deg_u):
                    nb = adj_mat[u, j]
                    nw = nb >> 6
                    nbit = u1 << np.uint64(nb & 63)
                    if (occ_w[nw] & nbit) != u0 and (vis_b[nw] & nbit) == u0:
                        if (vis_f[nw] & nbit) != u0:
                            return d_f + d_b
                        vis_b[nw] |= nbit
                        qb[bt] = nb
                        bt += 1
    return 0


@_njit(cache=True, nogil=True, boundscheck=False)
def kernel_flying_legal(
    src: int,
    dst: int,
    occ_w: np.ndarray,
    is_reenterable: np.ndarray,
    adj_mat: np.ndarray,
    adj_deg: np.ndarray,
    vis_f: np.ndarray,
    vis_b: np.ndarray,
    qf: np.ndarray,
    qb: np.ndarray,
) -> int:
    """Return 1 iff Flying Raijin `src -> dst` is physically hex-connected over owned tiles."""
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    if src == dst or ((occ_w[src >> 6] >> np.uint64(src & 63)) & u1) == u0:
        return 0
    dst_occ = ((occ_w[dst >> 6] >> np.uint64(dst & 63)) & u1) != u0
    if dst_occ:
        if is_reenterable[dst] == 0:
            return 0
    else:
        deg_s = adj_deg[src]
        for j in range(deg_s):
            if adj_mat[src, j] == dst:
                return 1
    steps = kernel_otm_steps(src, dst, occ_w, adj_mat, adj_deg, vis_f, vis_b, qf, qb)
    return 1 if steps >= 1 else 0


@_njit(cache=True, nogil=True, boundscheck=False)
def kernel_reachable_walk_and_flying(
    src: int,
    food: int,
    c_unocc: int,
    c_occ: int,
    want_flying: int,
    occ_w: np.ndarray,
    is_reenterable: np.ndarray,
    adj_mat: np.ndarray,
    adj_deg: np.ndarray,
    dist_buf: np.ndarray,
    vis_w: np.ndarray,
    q_buf: np.ndarray,
    out_w_mask: np.ndarray,
    out_f_mask: np.ndarray,
    walk_nodes: np.ndarray,
    walk_cost: np.ndarray,
    walk_fam: np.ndarray,
    fly_nodes: np.ndarray,
) -> tuple[int, int]:
    """Single-pass bitboard BFS emitting both legal walk moves and flying targets."""
    n_words = occ_w.shape[0]
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    for w in range(n_words):
        out_w_mask[w] = u0
        if want_flying != 0:
            out_f_mask[w] = u0

    src_occ = ((occ_w[src >> 6] >> np.uint64(src & 63)) & u1) != u0
    w_cnt = 0
    f_cnt = 0

    if src_occ and food >= c_unocc:
        deg_s = adj_deg[src]
        for j in range(deg_s):
            nb = adj_mat[src, j]
            nw = nb >> 6
            nbit = u1 << np.uint64(nb & 63)
            if (occ_w[nw] & nbit) == u0:
                out_w_mask[nw] |= nbit
                walk_cost[nb] = c_unocc
                walk_fam[nb] = 1
                walk_nodes[w_cnt] = nb
                w_cnt += 1

    tail = kernel_owned_bfs(src, occ_w, adj_mat, adj_deg, dist_buf, vis_w, q_buf)
    do_fly = 1 if (want_flying != 0 and src_occ) else 0

    if do_fly != 0:
        deg_s = adj_deg[src]
        for j in range(deg_s):
            nb = adj_mat[src, j]
            nw = nb >> 6
            nbit = u1 << np.uint64(nb & 63)
            if (occ_w[nw] & nbit) == u0 and (out_f_mask[nw] & nbit) == u0:
                out_f_mask[nw] |= nbit
                fly_nodes[f_cnt] = nb
                f_cnt += 1

    for qi in range(1, tail):
        u = q_buf[qi]
        steps = dist_buf[u]
        if is_reenterable[u] != 0:
            c_re = c_occ * steps
            if food >= c_re:
                uw = u >> 6
                ubit = u1 << np.uint64(u & 63)
                if (out_w_mask[uw] & ubit) == u0:
                    out_w_mask[uw] |= ubit
                    walk_cost[u] = c_re
                    walk_fam[u] = 2
                    walk_nodes[w_cnt] = u
                    w_cnt += 1
                elif c_re < walk_cost[u]:
                    walk_cost[u] = c_re
                    walk_fam[u] = 2
            if do_fly != 0 and u != src:
                uw = u >> 6
                ubit = u1 << np.uint64(u & 63)
                if (out_f_mask[uw] & ubit) == u0:
                    out_f_mask[uw] |= ubit
                    fly_nodes[f_cnt] = u
                    f_cnt += 1

        c_fr = c_occ * steps + c_unocc
        can_walk_fr = food >= c_fr
        if not can_walk_fr and do_fly == 0:
            continue
        deg_u = adj_deg[u]
        for j in range(deg_u):
            nb = adj_mat[u, j]
            if nb == src:
                continue
            nw = nb >> 6
            nbit = u1 << np.uint64(nb & 63)
            if (occ_w[nw] & nbit) == u0:
                if can_walk_fr:
                    if (out_w_mask[nw] & nbit) == u0:
                        out_w_mask[nw] |= nbit
                        walk_cost[nb] = c_fr
                        walk_fam[nb] = 2
                        walk_nodes[w_cnt] = nb
                        w_cnt += 1
                    elif walk_fam[nb] != 1 and c_fr < walk_cost[nb]:
                        walk_cost[nb] = c_fr
                        walk_fam[nb] = 2
                if do_fly != 0 and (out_f_mask[nw] & nbit) == u0:
                    out_f_mask[nw] |= nbit
                    fly_nodes[f_cnt] = nb
                    f_cnt += 1

    return w_cnt, f_cnt


# ---------------------------------------------------------------------------
# Speed-of-Light Flattened Kernels (Zero Per-Op Function Calls Inside Loops!)
# ---------------------------------------------------------------------------


@_njit(cache=True, nogil=True, boundscheck=False)
def _save_ckpt_flat(
    d_idx: int,
    ck_sc: np.ndarray,
    ck_masks: np.ndarray,
    ck_lv: np.ndarray,
    ck_team: np.ndarray,
    sc: np.ndarray,
    masks_w: np.ndarray,
    lv_hist: np.ndarray,
    team_buf: np.ndarray,
) -> None:
    for i in range(sc.shape[0]):
        ck_sc[d_idx, i] = sc[i]
    nw = masks_w.shape[1]
    for r in range(3):
        for w in range(nw):
            ck_masks[d_idx, r, w] = masks_w[r, w]
    for i in range(lv_hist.shape[0]):
        ck_lv[d_idx, i] = lv_hist[i]
    mt = team_buf.shape[0]
    for ti in range(mt):
        for c in range(TM_COLS):
            ck_team[d_idx, ti, c] = team_buf[ti, c]


@_njit(cache=True, nogil=True, boundscheck=False)
def _load_ckpt_flat(
    d_idx: int,
    ck_sc: np.ndarray,
    ck_masks: np.ndarray,
    ck_lv: np.ndarray,
    ck_team: np.ndarray,
    sc: np.ndarray,
    masks_w: np.ndarray,
    lv_hist: np.ndarray,
    team_buf: np.ndarray,
) -> None:
    for i in range(sc.shape[0]):
        sc[i] = ck_sc[d_idx, i]
    nw = masks_w.shape[1]
    for r in range(3):
        for w in range(nw):
            masks_w[r, w] = ck_masks[d_idx, r, w]
    for i in range(lv_hist.shape[0]):
        lv_hist[i] = ck_lv[d_idx, i]
    mt = team_buf.shape[0]
    for ti in range(mt):
        for c in range(TM_COLS):
            team_buf[ti, c] = ck_team[d_idx, ti, c]


@_njit(cache=True, nogil=True, boundscheck=False)
def _kernel_replay_core(
    ops: np.ndarray,
    tids: np.ndarray,
    args: np.ndarray,
    stop_before_day: int,
    save_ckpts: int,
    cfg: np.ndarray,
    tprop: np.ndarray,
    adj_mat: np.ndarray,
    adj_deg: np.ndarray,
    sched: np.ndarray,
    aux_tbl: np.ndarray,
    ck_op: np.ndarray,
    ck_sc: np.ndarray,
    ck_masks: np.ndarray,
    ck_lv: np.ndarray,
    ck_team: np.ndarray,
    otm_by_day: np.ndarray,
    op_otm: np.ndarray,
    sc: np.ndarray,
    masks_w: np.ndarray,
    lv_hist: np.ndarray,
    team_buf: np.ndarray,
    vis_fb: np.ndarray,
    q_fb: np.ndarray,
) -> int:
    """Unified zero-overhead full replay & day-checkpoint builder (zero inner function calls)."""
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    n_tiles = int(cfg[CFG_NUM_TILES])
    n_words = int(cfg[CFG_N_WORDS])
    start_idx = int(cfg[CFG_START_IDX])
    season_days = int(cfg[CFG_SEASON_DAYS])
    max_teams = int(cfg[CFG_MAX_TEAMS])
    max_lv = int(cfg[CFG_MAX_LEVEL])
    exp_per_lv = int(cfg[CFG_EXP_PER_LEVEL])
    spawn_ap = int(cfg[CFG_SPAWN_AP])
    daily_ap_rec = int(cfg[CFG_DAILY_AP_REC])
    max_ap_cap = int(cfg[CFG_MAX_AP_STORAGE])
    mv_unocc_pre = int(cfg[CFG_MOVE_UNOCC])
    mv_occ_pre = int(cfg[CFG_MOVE_OCC])
    mv_unocc_bg = int(cfg[CFG_BG_MOVE_UNOCC])
    mv_occ_bg = int(cfg[CFG_BG_MOVE_OCC])
    portal_ap_cost = int(cfg[CFG_PORTAL_AP_COST])
    portal_rem_exp = int(cfg[CFG_PORTAL_REMOTE_EXP])
    portal_act_near = int(cfg[CFG_PORTAL_ACT_NEAR])
    portal_act_rem = int(cfg[CFG_PORTAL_ACT_REMOTE])
    portal_cons_buff = int(cfg[CFG_PORTAL_CONSUMES_BUFF])
    merch_price = int(cfg[CFG_MERCHANT_PRICE])
    kn_bonus_pct = int(cfg[CFG_KONOHA_BONUS_PCT])
    bg_req = int(cfg[CFG_BAGUA_REQ])
    kn_req = int(cfg[CFG_KONOHA_REQ])
    has_kn_theme = int(cfg[CFG_HAS_KONOHA_THEME])
    patrol_min_occ = int(cfg[CFG_PATROL_MIN_OCC])
    track_trials = int(cfg[CFG_TRACK_TRIAL_BUFFS])
    max_trials = int(cfg[CFG_MAX_TRIAL_BUFFS])
    pflags = int(cfg[CFG_POLICY_FLAGS])
    n_patrol_lv = int(cfg[CFG_N_PATROL_LV])
    n_unlocks = int(cfg[CFG_N_UNLOCKS])
    max_df_lv = int(cfg[CFG_DF_MAX_LV])
    max_pc_lv = int(cfg[CFG_PC_MAX_LV])
    wk_fresh_len = int(cfg[CFG_WK_FRESH_LEN])
    max_scrolls = int(cfg[CFG_MAX_SCROLLS])

    occ_w = masks_w[MSK_OCC]
    tr_w = masks_w[MSK_TR]
    td_w = masks_w[MSK_TD]
    vis_f = vis_fb[0]
    vis_b = vis_fb[1]
    qf = q_fb[0]
    qb = q_fb[1]

    # Init state
    for w in range(n_words):
        occ_w[w] = u0
        tr_w[w] = u0
        td_w[w] = u0
    occ_w[start_idx >> 6] = u1 << np.uint64(start_idx & 63)

    for i in range(lv_hist.shape[0]):
        lv_hist[i] = 0
    if tprop[start_idx, TP_TYPE] != TILE_PORTAL and tprop[start_idx, TP_PATROL_PTS] > 0:
        lv_hist[tprop[start_idx, TP_LEVEL]] = 1

    day = 1
    exp = int(cfg[CFG_STARTING_EXP])
    purchased = 0
    level = int(cfg[CFG_STARTING_LEVEL])
    food = int(cfg[CFG_STARTING_FOOD])
    cp = 0
    scrolls = int(cfg[CFG_STARTING_SCROLLS])
    daily_pf = 1
    pf = 0
    occ_cnt = 1
    act_portal = np.int64(0)
    bg_mask = np.int64(0)
    has_bg = 1 if bg_req <= 0 else 0
    bg_day = -1
    kn_mask = np.int64(0)
    has_kn = 1 if (has_kn_theme != 0 and kn_req <= 0) else 0
    cur_tid = 0
    total_otm = 0
    camp_food = 0
    wm_bonus = 0
    wk_cycle = int(sched[SCH_CYCLE, 1])
    wk_claimed = 0
    wk_len = wk_fresh_len
    for i in range(wk_len):
        sc[ST_WK_BASE + i] = cfg[CFG_WK_FRESH_BASE + i]

    for ti in range(max_teams):
        team_buf[ti, TM_UNLK] = 1 if ti == 0 else 0
        team_buf[ti, TM_POS] = start_idx
        team_buf[ti, TM_AP] = int(cfg[CFG_TEAM0_START_AP]) if ti == 0 else 0
        team_buf[ti, TM_TR_CNT] = 0
        for bk in range(3):
            team_buf[ti, TM_BQ_H0 + bk] = 0
            team_buf[ti, TM_BQ_T0 + bk] = 0

    if save_ckpts != 0:
        for d_i in range(ck_op.shape[0]):
            ck_op[d_i] = -1
            otm_by_day[d_i] = 0
        sc[ST_DAY] = day; sc[ST_EXP] = exp; sc[ST_PURCHASED] = purchased; sc[ST_LEVEL] = level
        sc[ST_FOOD] = food; sc[ST_CP] = cp; sc[ST_SCROLLS] = scrolls
        sc[ST_DAILY_PF] = daily_pf; sc[ST_PF] = pf; sc[ST_OCC_CNT] = occ_cnt
        sc[ST_ACT_PORTAL] = act_portal; sc[ST_BG_MASK] = bg_mask; sc[ST_HAS_BG] = has_bg; sc[ST_BG_DAY] = bg_day
        sc[ST_KN_MASK] = kn_mask; sc[ST_HAS_KN] = has_kn; sc[ST_CUR_TID] = cur_tid
        sc[ST_TOTAL_OTM] = total_otm; sc[ST_CAMP_FOOD] = camp_food; sc[ST_WM_BONUS] = wm_bonus
        sc[ST_WK_CYCLE] = wk_cycle; sc[ST_WK_CLAIMED] = wk_claimed; sc[ST_WK_LEN] = wk_len
        ck_op[1] = 0
        _save_ckpt_flat(1, ck_sc, ck_masks, ck_lv, ck_team, sc, masks_w, lv_hist, team_buf)

    fail_idx = -1
    if not (stop_before_day > 0 and day >= stop_before_day):
        m_ops = ops.shape[0]
        for k in range(m_ops):
            if day > season_days:
                fail_idx = k
                break
            op = int(ops[k])
            tid = int(tids[k])
            arg = int(args[k])

            if op == OP_MOVE_CONT or op == OP_MOVE_OTM or op == OP_MOVE_AUTO:
                if tid < 0 or tid >= max_teams or team_buf[tid, TM_UNLK] == 0 or arg < 0 or arg >= n_tiles:
                    fail_idx = k; break
                src = int(team_buf[tid, TM_POS])
                if arg == src:
                    fail_idx = k; break
                c_unocc = mv_unocc_bg if has_bg != 0 else mv_unocc_pre
                c_occ = mv_occ_bg if has_bg != 0 else mv_occ_pre
                src_occ = ((occ_w[src >> 6] >> np.uint64(src & 63)) & u1) != u0
                dst_occ = ((occ_w[arg >> 6] >> np.uint64(arg & 63)) & u1) != u0
                chosen_cost = -1
                otm_cost = 0
                if (op == OP_MOVE_CONT or op == OP_MOVE_AUTO) and src_occ and (not dst_occ):
                    deg_s = adj_deg[src]
                    for j in range(deg_s):
                        if adj_mat[src, j] == arg:
                            chosen_cost = c_unocc
                            break
                if chosen_cost < 0 and (op == OP_MOVE_OTM or op == OP_MOVE_AUTO):
                    if dst_occ and (tprop[arg, TP_FLAGS] & 1) == 0:
                        fail_idx = k; break
                    steps = kernel_otm_steps(src, arg, occ_w, adj_mat, adj_deg, vis_f, vis_b, qf, qb)
                    if steps < 1:
                        fail_idx = k; break
                    otm_cost = c_occ * steps
                    chosen_cost = otm_cost if dst_occ else (otm_cost + c_unocc)
                if chosen_cost < 0 or food < chosen_cost:
                    fail_idx = k; break
                food -= chosen_cost
                total_otm += otm_cost
                team_buf[tid, TM_POS] = arg
                cur_tid = tid
                if save_ckpts != 0:
                    op_otm[k] = otm_cost
                    if otm_cost > 0 and day < otm_by_day.shape[0]:
                        otm_by_day[day] += otm_cost

            elif op == OP_OCCUPY or op == OP_RESOLVE or op == OP_TRADE or op == OP_TRAIN:
                if tid < 0 or tid >= max_teams or team_buf[tid, TM_UNLK] == 0:
                    fail_idx = k; break
                idx = int(team_buf[tid, TM_POS])
                if arg >= 0 and arg != idx:
                    fail_idx = k; break
                tt = int(tprop[idx, TP_TYPE])
                iw = idx >> 6
                ib = u1 << np.uint64(idx & 63)

                if op == OP_TRAIN:
                    if tt != TILE_TRAINING:
                        fail_idx = k; break
                    if (tr_w[iw] & ib) != u0:
                        cur_tid = tid
                        continue
                elif op == OP_TRADE:
                    if tt != TILE_MERCHANT:
                        fail_idx = k; break
                elif op == OP_OCCUPY:
                    if tt == TILE_BARRIER or tt == TILE_MERCHANT or tt == TILE_TRAINING or tt == TILE_PORTAL:
                        fail_idx = k; break

                if tt == TILE_TRAINING:
                    if (tr_w[iw] & ib) != u0:
                        fail_idx = k; break
                    cur_tid = tid
                    has_wm = team_buf[tid, TM_BQ_H0 + BUFF_KIND_WAR_MERIT] != team_buf[tid, TM_BQ_T0 + BUFF_KIND_WAR_MERIT]
                    be = int(tprop[idx, TP_RES_EXP])
                    wb = int(tprop[idx, TP_WM_EXP]) if (be > 0 and has_wm) else 0
                    exp += be + wb
                    wm_bonus += wb
                    tr_w[iw] |= ib
                    if (occ_w[iw] & ib) == u0:
                        occ_w[iw] |= ib
                        occ_cnt += 1
                        if tprop[idx, TP_PATROL_PTS] > 0:
                            lv_hist[tprop[idx, TP_LEVEL]] += 1
                    for bk in range(3):
                        h_b = team_buf[tid, TM_BQ_H0 + bk]
                        if h_b != team_buf[tid, TM_BQ_T0 + bk]:
                            pos_b = TM_BQ_BASE + (bk << 4) + h_b
                            rem_b = team_buf[tid, pos_b] - 1
                            if rem_b > 0:
                                team_buf[tid, pos_b] = rem_b
                            else:
                                team_buf[tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                    nlv = exp // exp_per_lv + 1
                    if nlv > max_lv:
                        nlv = max_lv
                    if nlv != level:
                        level = nlv
                        anch = team_buf[cur_tid, TM_POS]
                        for ui in range(n_unlocks):
                            utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                            if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                team_buf[utid, TM_UNLK] = 1
                                team_buf[utid, TM_POS] = anch
                                team_buf[utid, TM_AP] = spawn_ap
                    continue

                base_ap = int(tprop[idx, TP_AP])
                ap_spent = 0
                if base_ap > 0:
                    has_sw = team_buf[tid, TM_BQ_H0 + BUFF_KIND_SWIFT] != team_buf[tid, TM_BQ_T0 + BUFF_KIND_SWIFT]
                    if (pflags & 1) != 0 and has_sw:
                        sw_s = 0
                        h_s = team_buf[tid, TM_BQ_H0 + BUFF_KIND_SWIFT]
                        t_s = team_buf[tid, TM_BQ_T0 + BUFF_KIND_SWIFT]
                        while h_s != t_s:
                            sw_s += team_buf[tid, TM_BQ_BASE + (BUFF_KIND_SWIFT << 4) + h_s]
                            h_s = (h_s + 1) & _BUFF_Q_MASK
                        if int(team_buf[tid, TM_AP]) + sw_s <= 0:
                            fail_idx = k; break
                        ap_spent = 0
                    else:
                        if int(team_buf[tid, TM_AP]) < base_ap:
                            fail_idx = k; break
                        ap_spent = 0 if has_sw else base_ap

                tfl = int(tprop[idx, TP_FLAGS])
                if tt == TILE_MERCHANT:
                    if (occ_w[iw] & ib) != u0 or (td_w[iw] & ib) != u0 or cp < merch_price:
                        fail_idx = k; break
                    cur_tid = tid
                    if ap_spent > 0:
                        team_buf[tid, TM_AP] -= ap_spent
                    cp -= merch_price
                    td_w[iw] |= ib
                else:
                    if tt == TILE_BARRIER or tt == TILE_PORTAL or (occ_w[iw] & ib) != u0:
                        fail_idx = k; break
                    if tt == TILE_TRIAL and track_trials != 0 and (tfl & 4) != 0 and team_buf[tid, TM_TR_CNT] >= max_trials:
                        fail_idx = k; break
                    has_sup = team_buf[tid, TM_BQ_H0 + BUFF_KIND_SUPPLY] != team_buf[tid, TM_BQ_T0 + BUFF_KIND_SUPPLY]
                    if has_bg != 0 and has_sup:
                        fc = int(tprop[idx, TP_CH_BOTH])
                    elif has_bg != 0:
                        fc = int(tprop[idx, TP_CH_BG])
                    elif has_sup:
                        fc = int(tprop[idx, TP_CH_SUP])
                    else:
                        fc = int(tprop[idx, TP_CH_BASE])
                    if food < fc:
                        fail_idx = k; break
                    cur_tid = tid
                    if ap_spent > 0:
                        team_buf[tid, TM_AP] -= ap_spent
                    food -= fc

                if (occ_w[iw] & ib) == u0:
                    occ_w[iw] |= ib
                    occ_cnt += 1
                    if tt != TILE_PORTAL and tprop[idx, TP_PATROL_PTS] > 0:
                        lv_hist[tprop[idx, TP_LEVEL]] += 1
                be = int(tprop[idx, TP_OCC_EXP])
                if be > 0:
                    has_wm = team_buf[tid, TM_BQ_H0 + BUFF_KIND_WAR_MERIT] != team_buf[tid, TM_BQ_T0 + BUFF_KIND_WAR_MERIT]
                    wb = int(tprop[idx, TP_WM_EXP]) if has_wm else 0
                    exp += be + wb
                    wm_bonus += wb
                b_sh = (tfl >> 8) & 127
                if b_sh != 0:
                    bbit = np.int64(1) << np.int64(b_sh - 1)
                    if (bg_mask & bbit) == 0:
                        bg_mask |= bbit
                        if has_bg == 0:
                            pc_b = 0
                            vv = bg_mask
                            while vv != 0:
                                vv &= vv - 1
                                pc_b += 1
                            if pc_b >= bg_req:
                                has_bg = 1
                                bg_day = day
                k_sh = (tfl >> 16) & 127
                if k_sh != 0:
                    kbit = np.int64(1) << np.int64(k_sh - 1)
                    if (kn_mask & kbit) == 0:
                        kn_mask |= kbit
                        if has_kn == 0 and has_kn_theme != 0:
                            pc_k = 0
                            vv = kn_mask
                            while vv != 0:
                                vv &= vv - 1
                                pc_k += 1
                            if pc_k >= kn_req:
                                has_kn = 1
                if (tfl & 2) != 0 and scrolls < max_scrolls:
                    scrolls += 1
                if tt == TILE_CAMP:
                    na = int(team_buf[tid, TM_AP]) + 1
                    team_buf[tid, TM_AP] = max_ap_cap if na > max_ap_cap else na
                    cf = int(sched[SCH_CAMP_FOOD, day])
                    food += cf
                    camp_food += cf
                elif tt == TILE_TRIAL and track_trials != 0 and (tfl & 4) != 0:
                    team_buf[tid, TM_TR_CNT] += 1
                if tt == TILE_WATCHTOWER:
                    wk = int(tprop[idx, TP_WT_KIND])
                    wc = int(tprop[idx, TP_WT_CHG])
                    if (pflags & 2) != 0:
                        for bk in range(3):
                            h_b = team_buf[tid, TM_BQ_H0 + bk]
                            if h_b != team_buf[tid, TM_BQ_T0 + bk]:
                                pos_b = TM_BQ_BASE + (bk << 4) + h_b
                                rem_b = team_buf[tid, pos_b] - 1
                                if rem_b > 0:
                                    team_buf[tid, pos_b] = rem_b
                                else:
                                    team_buf[tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                        if wc > 0:
                            ti_q = team_buf[tid, TM_BQ_T0 + wk]
                            team_buf[tid, TM_BQ_BASE + (wk << 4) + ti_q] = wc
                            team_buf[tid, TM_BQ_T0 + wk] = (ti_q + 1) & _BUFF_Q_MASK
                    else:
                        if wc > 0:
                            ti_q = team_buf[tid, TM_BQ_T0 + wk]
                            team_buf[tid, TM_BQ_BASE + (wk << 4) + ti_q] = wc
                            team_buf[tid, TM_BQ_T0 + wk] = (ti_q + 1) & _BUFF_Q_MASK
                        for bk in range(3):
                            h_b = team_buf[tid, TM_BQ_H0 + bk]
                            if h_b != team_buf[tid, TM_BQ_T0 + bk]:
                                pos_b = TM_BQ_BASE + (bk << 4) + h_b
                                rem_b = team_buf[tid, pos_b] - 1
                                if rem_b > 0:
                                    team_buf[tid, pos_b] = rem_b
                                else:
                                    team_buf[tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                else:
                    for bk in range(3):
                        h_b = team_buf[tid, TM_BQ_H0 + bk]
                        if h_b != team_buf[tid, TM_BQ_T0 + bk]:
                            pos_b = TM_BQ_BASE + (bk << 4) + h_b
                            rem_b = team_buf[tid, pos_b] - 1
                            if rem_b > 0:
                                team_buf[tid, pos_b] = rem_b
                            else:
                                team_buf[tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK

                if tt != TILE_MERCHANT or (pflags & 4) != 0:
                    nlv = exp // exp_per_lv + 1
                    if nlv > max_lv:
                        nlv = max_lv
                    if nlv != level:
                        level = nlv
                        anch = team_buf[cur_tid, TM_POS]
                        for ui in range(n_unlocks):
                            utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                            if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                team_buf[utid, TM_UNLK] = 1
                                team_buf[utid, TM_POS] = anch
                                team_buf[utid, TM_AP] = spawn_ap

            elif op == OP_END_DAY:
                day += 1
                if day <= season_days:
                    new_cyc = int(sched[SCH_CYCLE, day])
                    if new_cyc != wk_cycle:
                        wk_cycle = new_cyc
                        wk_len = wk_fresh_len
                        for i in range(wk_len):
                            sc[ST_WK_BASE + i] = cfg[CFG_WK_FRESH_BASE + i]
                    lv_c = level
                    if lv_c < 1:
                        lv_c = 1
                    elif lv_c > max_df_lv:
                        lv_c = max_df_lv
                    food += int(sched[SCH_DAILY_FOOD, lv_c])
                    for ti in range(max_teams):
                        if team_buf[ti, TM_UNLK] != 0:
                            na = int(team_buf[ti, TM_AP]) + daily_ap_rec
                            team_buf[ti, TM_AP] = max_ap_cap if na > max_ap_cap else na
                    daily_pf = 1
                if save_ckpts != 0 and day < ck_op.shape[0]:
                    sc[ST_DAY] = day; sc[ST_EXP] = exp; sc[ST_PURCHASED] = purchased; sc[ST_LEVEL] = level
                    sc[ST_FOOD] = food; sc[ST_CP] = cp; sc[ST_SCROLLS] = scrolls
                    sc[ST_DAILY_PF] = daily_pf; sc[ST_PF] = pf; sc[ST_OCC_CNT] = occ_cnt
                    sc[ST_ACT_PORTAL] = act_portal; sc[ST_BG_MASK] = bg_mask; sc[ST_HAS_BG] = has_bg; sc[ST_BG_DAY] = bg_day
                    sc[ST_KN_MASK] = kn_mask; sc[ST_HAS_KN] = has_kn; sc[ST_CUR_TID] = cur_tid
                    sc[ST_TOTAL_OTM] = total_otm; sc[ST_CAMP_FOOD] = camp_food; sc[ST_WM_BONUS] = wm_bonus
                    sc[ST_WK_CYCLE] = wk_cycle; sc[ST_WK_CLAIMED] = wk_claimed; sc[ST_WK_LEN] = wk_len
                    ck_op[day] = k + 1
                    _save_ckpt_flat(day, ck_sc, ck_masks, ck_lv, ck_team, sc, masks_w, lv_hist, team_buf)
                if stop_before_day > 0 and day >= stop_before_day:
                    break

            elif op == OP_PATROL:
                if occ_cnt < patrol_min_occ or (daily_pf <= 0 and pf <= 0):
                    fail_idx = k; break
                lv_c = level
                if lv_c < 1:
                    lv_c = 1
                elif lv_c > max_pc_lv:
                    lv_c = max_pc_lv
                rem = int(sched[SCH_PATROL_CNT, lv_c])
                base = 0
                swept = 0
                for i in range(n_patrol_lv):
                    if rem <= 0:
                        break
                    lv_k = int(aux_tbl[AUX_PATROL_LV_ORD, i])
                    cnt = int(lv_hist[lv_k])
                    if cnt > 0:
                        tk = cnt if cnt < rem else rem
                        base += tk * int(aux_tbl[AUX_PATROL_LV_PTS, lv_k])
                        swept += tk
                        rem -= tk
                if swept == 0:
                    fail_idx = k; break
                if daily_pf > 0:
                    daily_pf -= 1
                else:
                    pf -= 1
                bonus = (base * kn_bonus_pct) // PERCENT_BASE if has_kn != 0 else 0
                cp += base + bonus

            elif op == OP_CLAIM_WEEKLY:
                found = -1
                for i in range(wk_len):
                    if int(sc[ST_WK_BASE + i]) == arg:
                        found = i
                        break
                if found < 0:
                    fail_idx = k; break
                sc[ST_WK_BASE + found] = sc[ST_WK_BASE + wk_len - 1]
                wk_len -= 1
                wk_claimed += arg
                exp += arg
                nlv = exp // exp_per_lv + 1
                if nlv > max_lv:
                    nlv = max_lv
                if nlv != level:
                    level = nlv
                    anch = team_buf[cur_tid, TM_POS]
                    for ui in range(n_unlocks):
                        utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                        if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                            team_buf[utid, TM_UNLK] = 1
                            team_buf[utid, TM_POS] = anch
                            team_buf[utid, TM_AP] = spawn_ap

            elif op == OP_PORTAL:
                if tid < 0 or tid >= max_teams or team_buf[tid, TM_UNLK] == 0:
                    fail_idx = k; break
                src = int(team_buf[tid, TM_POS])
                dst = int(tprop[src, TP_PORTAL_PARTNER])
                if dst < 0 or (arg >= 0 and arg != dst):
                    fail_idx = k; break
                if portal_ap_cost > 0 and int(team_buf[tid, TM_AP]) < portal_ap_cost:
                    fail_idx = k; break
                grp = int(tprop[src, TP_PORTAL_GRP])
                grp_bit = np.int64(1) << np.int64(grp)
                was_act = (act_portal & grp_bit) != 0
                if not was_act:
                    if portal_act_near != 0:
                        sw = src >> 6; sb = u1 << np.uint64(src & 63)
                        if (occ_w[sw] & sb) == u0:
                            occ_w[sw] |= sb; occ_cnt += 1
                    if portal_act_rem != 0:
                        dw = dst >> 6; db = u1 << np.uint64(dst & 63)
                        if (occ_w[dw] & db) == u0:
                            occ_w[dw] |= db; occ_cnt += 1
                    act_portal |= grp_bit
                team_buf[tid, TM_AP] -= portal_ap_cost
                team_buf[tid, TM_POS] = dst
                cur_tid = tid
                for _ in range(portal_cons_buff):
                    for bk in range(3):
                        h_b = team_buf[tid, TM_BQ_H0 + bk]
                        if h_b != team_buf[tid, TM_BQ_T0 + bk]:
                            pos_b = TM_BQ_BASE + (bk << 4) + h_b
                            rem_b = team_buf[tid, pos_b] - 1
                            if rem_b > 0:
                                team_buf[tid, pos_b] = rem_b
                            else:
                                team_buf[tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                if (not was_act) and portal_rem_exp > 0:
                    exp += portal_rem_exp
                    nlv = exp // exp_per_lv + 1
                    if nlv > max_lv:
                        nlv = max_lv
                    if nlv != level:
                        level = nlv
                        anch = team_buf[cur_tid, TM_POS]
                        for ui in range(n_unlocks):
                            utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                            if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                team_buf[utid, TM_UNLK] = 1
                                team_buf[utid, TM_POS] = anch
                                team_buf[utid, TM_AP] = spawn_ap

            elif op == OP_SCROLL:
                if scrolls <= 0 or tid < 0 or tid >= max_teams or team_buf[tid, TM_UNLK] == 0 or arg < 0 or arg >= n_tiles:
                    fail_idx = k; break
                src = int(team_buf[tid, TM_POS])
                if src == arg or ((occ_w[src >> 6] >> np.uint64(src & 63)) & u1) == u0:
                    fail_idx = k; break
                dst_occ = ((occ_w[arg >> 6] >> np.uint64(arg & 63)) & u1) != u0
                ok_fly = 0
                if dst_occ:
                    if (tprop[arg, TP_FLAGS] & 1) == 0:
                        fail_idx = k; break
                else:
                    deg_s = adj_deg[src]
                    for j in range(deg_s):
                        if adj_mat[src, j] == arg:
                            ok_fly = 1; break
                if ok_fly == 0:
                    steps = kernel_otm_steps(src, arg, occ_w, adj_mat, adj_deg, vis_f, vis_b, qf, qb)
                    if steps < 1:
                        fail_idx = k; break
                scrolls -= 1
                team_buf[tid, TM_POS] = arg
                cur_tid = tid

            elif op == OP_SELECT_TEAM:
                if tid < 0 or tid >= max_teams or team_buf[tid, TM_UNLK] == 0:
                    fail_idx = k; break
                cur_tid = tid

            elif op == OP_BUY_LEVEL:
                if day != 1 or arg <= 0 or (arg % PERCENT_BASE) != 0 or tid < 0 or tid >= max_teams or team_buf[tid, TM_UNLK] == 0:
                    fail_idx = k; break
                idx = int(team_buf[tid, TM_POS])
                ok_pos = ((occ_w[idx >> 6] >> np.uint64(idx & 63)) & u1) != u0
                if not ok_pos:
                    deg_i = adj_deg[idx]
                    for j in range(deg_i):
                        nb = adj_mat[idx, j]
                        if ((occ_w[nb >> 6] >> np.uint64(nb & 63)) & u1) != u0:
                            ok_pos = True; break
                if not ok_pos:
                    fail_idx = k; break
                cur_tid = tid
                exp += arg
                purchased += arg
                nlv = exp // exp_per_lv + 1
                if nlv > max_lv:
                    nlv = max_lv
                if nlv != level:
                    level = nlv
                    anch = team_buf[cur_tid, TM_POS]
                    for ui in range(n_unlocks):
                        utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                        if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                            team_buf[utid, TM_UNLK] = 1
                            team_buf[utid, TM_POS] = anch
                            team_buf[utid, TM_AP] = spawn_ap
            else:
                fail_idx = k; break

    # Write final scalars back to `sc`
    sc[ST_DAY] = day; sc[ST_EXP] = exp; sc[ST_PURCHASED] = purchased; sc[ST_LEVEL] = level
    sc[ST_FOOD] = food; sc[ST_CP] = cp; sc[ST_SCROLLS] = scrolls
    sc[ST_DAILY_PF] = daily_pf; sc[ST_PF] = pf; sc[ST_OCC_CNT] = occ_cnt
    sc[ST_ACT_PORTAL] = act_portal; sc[ST_BG_MASK] = bg_mask; sc[ST_HAS_BG] = has_bg; sc[ST_BG_DAY] = bg_day
    sc[ST_KN_MASK] = kn_mask; sc[ST_HAS_KN] = has_kn; sc[ST_CUR_TID] = cur_tid
    sc[ST_TOTAL_OTM] = total_otm; sc[ST_CAMP_FOOD] = camp_food; sc[ST_WM_BONUS] = wm_bonus
    sc[ST_WK_CYCLE] = wk_cycle; sc[ST_WK_CLAIMED] = wk_claimed; sc[ST_WK_LEN] = wk_len
    return fail_idx


@_njit(cache=True, nogil=True, boundscheck=False)
def _kernel_eval_batch_core(
    mode: int,  # 0 = skip+inline batch, 1 = mutation batch
    cand_start_days: np.ndarray,
    cand_skip_offsets: np.ndarray,
    cand_skip_tiles: np.ndarray,
    mut_count: np.ndarray,
    mut_idx: np.ndarray,
    mut_op: np.ndarray,
    mut_arg: np.ndarray,
    inline_w: np.ndarray,
    inline_min_day: np.ndarray,
    reserve_food: int,
    ops_in: np.ndarray,
    tids: np.ndarray,
    args_in: np.ndarray,
    cfg: np.ndarray,
    tprop: np.ndarray,
    is_reenterable: np.ndarray,
    adj_mat: np.ndarray,
    adj_deg: np.ndarray,
    sched: np.ndarray,
    aux_tbl: np.ndarray,
    ck_op: np.ndarray,
    ck_sc: np.ndarray,
    ck_masks: np.ndarray,
    ck_lv: np.ndarray,
    ck_team: np.ndarray,
    sc: np.ndarray,
    masks_w: np.ndarray,
    lv_hist: np.ndarray,
    team_buf: np.ndarray,
    vis_fb: np.ndarray,
    q_fb: np.ndarray,
    out_ok: np.ndarray,
    out_exp: np.ndarray,
    out_food: np.ndarray,
    out_otm: np.ndarray,
) -> None:
    """Zero-overhead incremental batch evaluator for both skip/graft and portal/scroll mutations."""
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    n_tiles = int(cfg[CFG_NUM_TILES])
    n_words = int(cfg[CFG_N_WORDS])
    season_days = int(cfg[CFG_SEASON_DAYS])
    max_teams = int(cfg[CFG_MAX_TEAMS])
    max_lv = int(cfg[CFG_MAX_LEVEL])
    exp_per_lv = int(cfg[CFG_EXP_PER_LEVEL])
    spawn_ap = int(cfg[CFG_SPAWN_AP])
    daily_ap_rec = int(cfg[CFG_DAILY_AP_REC])
    max_ap_cap = int(cfg[CFG_MAX_AP_STORAGE])
    mv_unocc_pre = int(cfg[CFG_MOVE_UNOCC])
    mv_occ_pre = int(cfg[CFG_MOVE_OCC])
    mv_unocc_bg = int(cfg[CFG_BG_MOVE_UNOCC])
    mv_occ_bg = int(cfg[CFG_BG_MOVE_OCC])
    portal_ap_cost = int(cfg[CFG_PORTAL_AP_COST])
    portal_rem_exp = int(cfg[CFG_PORTAL_REMOTE_EXP])
    portal_act_near = int(cfg[CFG_PORTAL_ACT_NEAR])
    portal_act_rem = int(cfg[CFG_PORTAL_ACT_REMOTE])
    portal_cons_buff = int(cfg[CFG_PORTAL_CONSUMES_BUFF])
    merch_price = int(cfg[CFG_MERCHANT_PRICE])
    kn_bonus_pct = int(cfg[CFG_KONOHA_BONUS_PCT])
    bg_req = int(cfg[CFG_BAGUA_REQ])
    kn_req = int(cfg[CFG_KONOHA_REQ])
    has_kn_theme = int(cfg[CFG_HAS_KONOHA_THEME])
    patrol_min_occ = int(cfg[CFG_PATROL_MIN_OCC])
    track_trials = int(cfg[CFG_TRACK_TRIAL_BUFFS])
    max_trials = int(cfg[CFG_MAX_TRIAL_BUFFS])
    pflags = int(cfg[CFG_POLICY_FLAGS])
    n_patrol_lv = int(cfg[CFG_N_PATROL_LV])
    n_unlocks = int(cfg[CFG_N_UNLOCKS])
    max_df_lv = int(cfg[CFG_DF_MAX_LV])
    max_pc_lv = int(cfg[CFG_PC_MAX_LV])
    wk_fresh_len = int(cfg[CFG_WK_FRESH_LEN])
    max_scrolls = int(cfg[CFG_MAX_SCROLLS])

    occ_w = masks_w[MSK_OCC]
    tr_w = masks_w[MSK_TR]
    td_w = masks_w[MSK_TD]
    vis_f = vis_fb[0]
    vis_b = vis_fb[1]
    qf = q_fb[0]
    qb = q_fb[1]

    ops = ops_in.copy() if mode == 1 else ops_in
    args = args_in.copy() if mode == 1 else args_in

    skip_w = np.empty(n_words, dtype=np.uint64)
    graft_todo_w = np.empty(n_words, dtype=np.uint64)
    dist_buf = np.empty(n_tiles, dtype=np.int32)
    out_w_mask = np.empty(n_words, dtype=np.uint64)
    out_f_mask = np.empty(n_words, dtype=np.uint64)
    walk_nodes = np.empty(n_tiles, dtype=np.int32)
    walk_cost = np.empty(n_tiles, dtype=np.int32)
    walk_fam = np.empty(n_tiles, dtype=np.int8)
    fly_nodes = np.empty(n_tiles, dtype=np.int32)

    mq_op = np.empty(32, dtype=np.int8)
    mq_tid = np.empty(32, dtype=np.int8)
    mq_arg = np.empty(32, dtype=np.int32)
    mq_flags = np.empty(32, dtype=np.int8)

    has_inline = False
    if mode == 0:
        for w in range(n_words):
            if inline_w[w] != u0:
                has_inline = True
                break

    m_ops = ops.shape[0]
    n_b = cand_start_days.shape[0]

    for bi in range(n_b):
        start_day = int(cand_start_days[bi])
        k_start = int(ck_op[start_day])
        if k_start < 0:
            out_ok[bi] = 0
            continue

        _load_ckpt_flat(start_day, ck_sc, ck_masks, ck_lv, ck_team, sc, masks_w, lv_hist, team_buf)

        # Register-resident scalars!
        day = int(sc[ST_DAY]); exp = int(sc[ST_EXP]); purchased = int(sc[ST_PURCHASED]); level = int(sc[ST_LEVEL])
        food = int(sc[ST_FOOD]); cp = int(sc[ST_CP]); scrolls = int(sc[ST_SCROLLS])
        daily_pf = int(sc[ST_DAILY_PF]); pf = int(sc[ST_PF]); occ_cnt = int(sc[ST_OCC_CNT])
        act_portal = sc[ST_ACT_PORTAL]; bg_mask = sc[ST_BG_MASK]; has_bg = int(sc[ST_HAS_BG]); bg_day = int(sc[ST_BG_DAY])
        kn_mask = sc[ST_KN_MASK]; has_kn = int(sc[ST_HAS_KN]); cur_tid = int(sc[ST_CUR_TID])
        total_otm = int(sc[ST_TOTAL_OTM]); wk_cycle = int(sc[ST_WK_CYCLE]); wk_len = int(sc[ST_WK_LEN])

        has_skip = False
        if mode == 0:
            for w in range(n_words):
                skip_w[w] = u0
                graft_todo_w[w] = inline_w[w]
            s0 = int(cand_skip_offsets[bi])
            s1 = int(cand_skip_offsets[bi + 1])
            has_skip = s1 > s0
            for p in range(s0, s1):
                u = int(cand_skip_tiles[p])
                skip_w[u >> 6] |= u1 << np.uint64(u & 63)
        else:
            mc = int(mut_count[bi])
            for mi in range(mc):
                mp = int(mut_idx[bi, mi])
                ops[mp] = mut_op[bi, mi]
                args[mp] = mut_arg[bi, mi]

        mq_h = 0
        mq_t = 0
        i = k_start
        endgame_phase = 0
        endgame_steps = 0
        failed = False

        while True:
            if mq_h < mq_t:
                e_op = int(mq_op[mq_h])
                e_tid = int(mq_tid[mq_h])
                e_arg = int(mq_arg[mq_h])
                e_fl = int(mq_flags[mq_h])
                mq_h += 1
                if mq_h == mq_t:
                    mq_h = 0
                    mq_t = 0

                # ---- INLINE SINGLE-OP EXECUTION (ZERO FUNCTION CALLS!) ----
                ok = 0
                if day <= season_days:
                    if e_op == OP_MOVE_CONT or e_op == OP_MOVE_OTM or e_op == OP_MOVE_AUTO:
                        if 0 <= e_tid < max_teams and team_buf[e_tid, TM_UNLK] != 0 and 0 <= e_arg < n_tiles:
                            src = int(team_buf[e_tid, TM_POS])
                            if e_arg != src:
                                c_unocc = mv_unocc_bg if has_bg != 0 else mv_unocc_pre
                                c_occ = mv_occ_bg if has_bg != 0 else mv_occ_pre
                                src_occ = ((occ_w[src >> 6] >> np.uint64(src & 63)) & u1) != u0
                                dst_occ = ((occ_w[e_arg >> 6] >> np.uint64(e_arg & 63)) & u1) != u0
                                chosen_cost = -1
                                otm_cost = 0
                                if (e_op == OP_MOVE_CONT or e_op == OP_MOVE_AUTO) and src_occ and (not dst_occ):
                                    deg_s = adj_deg[src]
                                    for j in range(deg_s):
                                        if adj_mat[src, j] == e_arg:
                                            chosen_cost = c_unocc
                                            break
                                if chosen_cost < 0 and (e_op == OP_MOVE_OTM or e_op == OP_MOVE_AUTO):
                                    if (not dst_occ) or (tprop[e_arg, TP_FLAGS] & 1) != 0:
                                        steps = kernel_otm_steps(src, e_arg, occ_w, adj_mat, adj_deg, vis_f, vis_b, qf, qb)
                                        if steps >= 1:
                                            otm_cost = c_occ * steps
                                            chosen_cost = otm_cost if dst_occ else (otm_cost + c_unocc)
                                if chosen_cost >= 0 and food >= chosen_cost:
                                    food -= chosen_cost
                                    total_otm += otm_cost
                                    team_buf[e_tid, TM_POS] = e_arg
                                    cur_tid = e_tid
                                    ok = 1

                    elif e_op == OP_OCCUPY or e_op == OP_RESOLVE or e_op == OP_TRADE or e_op == OP_TRAIN:
                        if 0 <= e_tid < max_teams and team_buf[e_tid, TM_UNLK] != 0:
                            idx = int(team_buf[e_tid, TM_POS])
                            if e_arg < 0 or e_arg == idx:
                                tt = int(tprop[idx, TP_TYPE])
                                iw = idx >> 6
                                ib = u1 << np.uint64(idx & 63)
                                type_ok = 1
                                done_train = 0
                                if e_op == OP_TRAIN:
                                    if tt != TILE_TRAINING:
                                        type_ok = 0
                                    elif (tr_w[iw] & ib) != u0:
                                        cur_tid = e_tid
                                        ok = 1
                                        done_train = 1
                                elif e_op == OP_TRADE:
                                    if tt != TILE_MERCHANT:
                                        type_ok = 0
                                elif e_op == OP_OCCUPY:
                                    if tt == TILE_BARRIER or tt == TILE_MERCHANT or tt == TILE_TRAINING or tt == TILE_PORTAL:
                                        type_ok = 0
                                if type_ok != 0 and done_train == 0:
                                    if tt == TILE_TRAINING:
                                        if (tr_w[iw] & ib) == u0:
                                            cur_tid = e_tid
                                            has_wm = team_buf[e_tid, TM_BQ_H0 + BUFF_KIND_WAR_MERIT] != team_buf[e_tid, TM_BQ_T0 + BUFF_KIND_WAR_MERIT]
                                            be = int(tprop[idx, TP_RES_EXP])
                                            wb = int(tprop[idx, TP_WM_EXP]) if (be > 0 and has_wm) else 0
                                            exp += be + wb
                                            tr_w[iw] |= ib
                                            if (occ_w[iw] & ib) == u0:
                                                occ_w[iw] |= ib
                                                occ_cnt += 1
                                                if tprop[idx, TP_PATROL_PTS] > 0:
                                                    lv_hist[tprop[idx, TP_LEVEL]] += 1
                                            for bk in range(3):
                                                h_b = team_buf[e_tid, TM_BQ_H0 + bk]
                                                if h_b != team_buf[e_tid, TM_BQ_T0 + bk]:
                                                    pos_b = TM_BQ_BASE + (bk << 4) + h_b
                                                    rem_b = team_buf[e_tid, pos_b] - 1
                                                    if rem_b > 0:
                                                        team_buf[e_tid, pos_b] = rem_b
                                                    else:
                                                        team_buf[e_tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                                            nlv = exp // exp_per_lv + 1
                                            if nlv > max_lv:
                                                nlv = max_lv
                                            if nlv != level:
                                                level = nlv
                                                anch = team_buf[cur_tid, TM_POS]
                                                for ui in range(n_unlocks):
                                                    utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                                                    if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                                        team_buf[utid, TM_UNLK] = 1
                                                        team_buf[utid, TM_POS] = anch
                                                        team_buf[utid, TM_AP] = spawn_ap
                                            ok = 1
                                    else:
                                        base_ap = int(tprop[idx, TP_AP])
                                        ap_ok = 1
                                        ap_spent = 0
                                        if base_ap > 0:
                                            has_sw = team_buf[e_tid, TM_BQ_H0 + BUFF_KIND_SWIFT] != team_buf[e_tid, TM_BQ_T0 + BUFF_KIND_SWIFT]
                                            if (pflags & 1) != 0 and has_sw:
                                                sw_s = 0
                                                h_s = team_buf[e_tid, TM_BQ_H0 + BUFF_KIND_SWIFT]
                                                t_s = team_buf[e_tid, TM_BQ_T0 + BUFF_KIND_SWIFT]
                                                while h_s != t_s:
                                                    sw_s += team_buf[e_tid, TM_BQ_BASE + (BUFF_KIND_SWIFT << 4) + h_s]
                                                    h_s = (h_s + 1) & _BUFF_Q_MASK
                                                if int(team_buf[e_tid, TM_AP]) + sw_s <= 0:
                                                    ap_ok = 0
                                            else:
                                                if int(team_buf[e_tid, TM_AP]) < base_ap:
                                                    ap_ok = 0
                                                ap_spent = 0 if has_sw else base_ap
                                        if ap_ok != 0:
                                            tfl = int(tprop[idx, TP_FLAGS])
                                            res_ok = 0
                                            if tt == TILE_MERCHANT:
                                                if (occ_w[iw] & ib) == u0 and (td_w[iw] & ib) == u0 and cp >= merch_price:
                                                    cur_tid = e_tid
                                                    if ap_spent > 0:
                                                        team_buf[e_tid, TM_AP] -= ap_spent
                                                    cp -= merch_price
                                                    td_w[iw] |= ib
                                                    res_ok = 1
                                            else:
                                                if tt != TILE_BARRIER and tt != TILE_PORTAL and (occ_w[iw] & ib) == u0:
                                                    tr_ok = 1
                                                    if tt == TILE_TRIAL and track_trials != 0 and (tfl & 4) != 0 and team_buf[e_tid, TM_TR_CNT] >= max_trials:
                                                        tr_ok = 0
                                                    if tr_ok != 0:
                                                        has_sup = team_buf[e_tid, TM_BQ_H0 + BUFF_KIND_SUPPLY] != team_buf[e_tid, TM_BQ_T0 + BUFF_KIND_SUPPLY]
                                                        if has_bg != 0 and has_sup:
                                                            fc = int(tprop[idx, TP_CH_BOTH])
                                                        elif has_bg != 0:
                                                            fc = int(tprop[idx, TP_CH_BG])
                                                        elif has_sup:
                                                            fc = int(tprop[idx, TP_CH_SUP])
                                                        else:
                                                            fc = int(tprop[idx, TP_CH_BASE])
                                                        if food >= fc:
                                                            cur_tid = e_tid
                                                            if ap_spent > 0:
                                                                team_buf[e_tid, TM_AP] -= ap_spent
                                                            food -= fc
                                                            res_ok = 1
                                            if res_ok != 0:
                                                if (occ_w[iw] & ib) == u0:
                                                    occ_w[iw] |= ib
                                                    occ_cnt += 1
                                                    if tt != TILE_PORTAL and tprop[idx, TP_PATROL_PTS] > 0:
                                                        lv_hist[tprop[idx, TP_LEVEL]] += 1
                                                be = int(tprop[idx, TP_OCC_EXP])
                                                if be > 0:
                                                    has_wm = team_buf[e_tid, TM_BQ_H0 + BUFF_KIND_WAR_MERIT] != team_buf[e_tid, TM_BQ_T0 + BUFF_KIND_WAR_MERIT]
                                                    exp += be + (int(tprop[idx, TP_WM_EXP]) if has_wm else 0)
                                                b_sh = (tfl >> 8) & 127
                                                if b_sh != 0:
                                                    bbit = np.int64(1) << np.int64(b_sh - 1)
                                                    if (bg_mask & bbit) == 0:
                                                        bg_mask |= bbit
                                                        if has_bg == 0:
                                                            pc_b = 0; vv = bg_mask
                                                            while vv != 0:
                                                                vv &= vv - 1; pc_b += 1
                                                            if pc_b >= bg_req:
                                                                has_bg = 1; bg_day = day
                                                k_sh = (tfl >> 16) & 127
                                                if k_sh != 0:
                                                    kbit = np.int64(1) << np.int64(k_sh - 1)
                                                    if (kn_mask & kbit) == 0:
                                                        kn_mask |= kbit
                                                        if has_kn == 0 and has_kn_theme != 0:
                                                            pc_k = 0; vv = kn_mask
                                                            while vv != 0:
                                                                vv &= vv - 1; pc_k += 1
                                                            if pc_k >= kn_req:
                                                                has_kn = 1
                                                if (tfl & 2) != 0 and scrolls < max_scrolls:
                                                    scrolls += 1
                                                if tt == TILE_CAMP:
                                                    na = int(team_buf[e_tid, TM_AP]) + 1
                                                    team_buf[e_tid, TM_AP] = max_ap_cap if na > max_ap_cap else na
                                                    food += int(sched[SCH_CAMP_FOOD, day])
                                                elif tt == TILE_TRIAL and track_trials != 0 and (tfl & 4) != 0:
                                                    team_buf[e_tid, TM_TR_CNT] += 1
                                                if tt == TILE_WATCHTOWER:
                                                    wk = int(tprop[idx, TP_WT_KIND])
                                                    wc = int(tprop[idx, TP_WT_CHG])
                                                    if (pflags & 2) != 0:
                                                        for bk in range(3):
                                                            h_b = team_buf[e_tid, TM_BQ_H0 + bk]
                                                            if h_b != team_buf[e_tid, TM_BQ_T0 + bk]:
                                                                pos_b = TM_BQ_BASE + (bk << 4) + h_b
                                                                rem_b = team_buf[e_tid, pos_b] - 1
                                                                if rem_b > 0: team_buf[e_tid, pos_b] = rem_b
                                                                else: team_buf[e_tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                                                        if wc > 0:
                                                            ti_q = team_buf[e_tid, TM_BQ_T0 + wk]
                                                            team_buf[e_tid, TM_BQ_BASE + (wk << 4) + ti_q] = wc
                                                            team_buf[e_tid, TM_BQ_T0 + wk] = (ti_q + 1) & _BUFF_Q_MASK
                                                    else:
                                                        if wc > 0:
                                                            ti_q = team_buf[e_tid, TM_BQ_T0 + wk]
                                                            team_buf[e_tid, TM_BQ_BASE + (wk << 4) + ti_q] = wc
                                                            team_buf[e_tid, TM_BQ_T0 + wk] = (ti_q + 1) & _BUFF_Q_MASK
                                                        for bk in range(3):
                                                            h_b = team_buf[e_tid, TM_BQ_H0 + bk]
                                                            if h_b != team_buf[e_tid, TM_BQ_T0 + bk]:
                                                                pos_b = TM_BQ_BASE + (bk << 4) + h_b
                                                                rem_b = team_buf[e_tid, pos_b] - 1
                                                                if rem_b > 0: team_buf[e_tid, pos_b] = rem_b
                                                                else: team_buf[e_tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                                                else:
                                                    for bk in range(3):
                                                        h_b = team_buf[e_tid, TM_BQ_H0 + bk]
                                                        if h_b != team_buf[e_tid, TM_BQ_T0 + bk]:
                                                            pos_b = TM_BQ_BASE + (bk << 4) + h_b
                                                            rem_b = team_buf[e_tid, pos_b] - 1
                                                            if rem_b > 0: team_buf[e_tid, pos_b] = rem_b
                                                            else: team_buf[e_tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                                                if tt != TILE_MERCHANT or (pflags & 4) != 0:
                                                    nlv = exp // exp_per_lv + 1
                                                    if nlv > max_lv: nlv = max_lv
                                                    if nlv != level:
                                                        level = nlv
                                                        anch = team_buf[cur_tid, TM_POS]
                                                        for ui in range(n_unlocks):
                                                            utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                                                            if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                                                team_buf[utid, TM_UNLK] = 1
                                                                team_buf[utid, TM_POS] = anch
                                                                team_buf[utid, TM_AP] = spawn_ap
                                                ok = 1

                    elif e_op == OP_END_DAY:
                        day += 1
                        if day <= season_days:
                            new_cyc = int(sched[SCH_CYCLE, day])
                            if new_cyc != wk_cycle:
                                wk_cycle = new_cyc
                                wk_len = wk_fresh_len
                                for wi_r in range(wk_len):
                                    sc[ST_WK_BASE + wi_r] = cfg[CFG_WK_FRESH_BASE + wi_r]
                            lv_c = level
                            if lv_c < 1: lv_c = 1
                            elif lv_c > max_df_lv: lv_c = max_df_lv
                            food += int(sched[SCH_DAILY_FOOD, lv_c])
                            for ti in range(max_teams):
                                if team_buf[ti, TM_UNLK] != 0:
                                    na = int(team_buf[ti, TM_AP]) + daily_ap_rec
                                    team_buf[ti, TM_AP] = max_ap_cap if na > max_ap_cap else na
                            daily_pf = 1
                        ok = 1

                    elif e_op == OP_PATROL:
                        if occ_cnt >= patrol_min_occ and (daily_pf > 0 or pf > 0):
                            lv_c = level
                            if lv_c < 1: lv_c = 1
                            elif lv_c > max_pc_lv: lv_c = max_pc_lv
                            rem = int(sched[SCH_PATROL_CNT, lv_c])
                            base = 0; swept = 0
                            for pi in range(n_patrol_lv):
                                if rem <= 0: break
                                lv_k = int(aux_tbl[AUX_PATROL_LV_ORD, pi])
                                cnt = int(lv_hist[lv_k])
                                if cnt > 0:
                                    tk = cnt if cnt < rem else rem
                                    base += tk * int(aux_tbl[AUX_PATROL_LV_PTS, lv_k])
                                    swept += tk; rem -= tk
                            if swept > 0:
                                if daily_pf > 0: daily_pf -= 1
                                else: pf -= 1
                                cp += base + ((base * kn_bonus_pct) // PERCENT_BASE if has_kn != 0 else 0)
                                ok = 1

                    elif e_op == OP_CLAIM_WEEKLY:
                        found = -1
                        for wi_f in range(wk_len):
                            if int(sc[ST_WK_BASE + wi_f]) == e_arg:
                                found = wi_f; break
                        if found >= 0:
                            sc[ST_WK_BASE + found] = sc[ST_WK_BASE + wk_len - 1]
                            wk_len -= 1
                            exp += e_arg
                            nlv = exp // exp_per_lv + 1
                            if nlv > max_lv: nlv = max_lv
                            if nlv != level:
                                level = nlv
                                anch = team_buf[cur_tid, TM_POS]
                                for ui in range(n_unlocks):
                                    utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                                    if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                        team_buf[utid, TM_UNLK] = 1
                                        team_buf[utid, TM_POS] = anch
                                        team_buf[utid, TM_AP] = spawn_ap
                            ok = 1

                    elif e_op == OP_PORTAL:
                        if 0 <= e_tid < max_teams and team_buf[e_tid, TM_UNLK] != 0:
                            src = int(team_buf[e_tid, TM_POS])
                            dst = int(tprop[src, TP_PORTAL_PARTNER])
                            if dst >= 0 and (e_arg < 0 or e_arg == dst) and (portal_ap_cost <= 0 or int(team_buf[e_tid, TM_AP]) >= portal_ap_cost):
                                grp = int(tprop[src, TP_PORTAL_GRP])
                                grp_bit = np.int64(1) << np.int64(grp)
                                was_act = (act_portal & grp_bit) != 0
                                if not was_act:
                                    if portal_act_near != 0:
                                        sw = src >> 6; sb = u1 << np.uint64(src & 63)
                                        if (occ_w[sw] & sb) == u0: occ_w[sw] |= sb; occ_cnt += 1
                                    if portal_act_rem != 0:
                                        dw = dst >> 6; db = u1 << np.uint64(dst & 63)
                                        if (occ_w[dw] & db) == u0: occ_w[dw] |= db; occ_cnt += 1
                                    act_portal |= grp_bit
                                team_buf[e_tid, TM_AP] -= portal_ap_cost
                                team_buf[e_tid, TM_POS] = dst
                                cur_tid = e_tid
                                for _ in range(portal_cons_buff):
                                    for bk in range(3):
                                        h_b = team_buf[e_tid, TM_BQ_H0 + bk]
                                        if h_b != team_buf[e_tid, TM_BQ_T0 + bk]:
                                            pos_b = TM_BQ_BASE + (bk << 4) + h_b
                                            rem_b = team_buf[e_tid, pos_b] - 1
                                            if rem_b > 0: team_buf[e_tid, pos_b] = rem_b
                                            else: team_buf[e_tid, TM_BQ_H0 + bk] = (h_b + 1) & _BUFF_Q_MASK
                                if (not was_act) and portal_rem_exp > 0:
                                    exp += portal_rem_exp
                                    nlv = exp // exp_per_lv + 1
                                    if nlv > max_lv: nlv = max_lv
                                    if nlv != level:
                                        level = nlv
                                        anch = team_buf[cur_tid, TM_POS]
                                        for ui in range(n_unlocks):
                                            utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                                            if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                                team_buf[utid, TM_UNLK] = 1
                                                team_buf[utid, TM_POS] = anch
                                                team_buf[utid, TM_AP] = spawn_ap
                                ok = 1

                    elif e_op == OP_SCROLL:
                        if scrolls > 0 and 0 <= e_tid < max_teams and team_buf[e_tid, TM_UNLK] != 0 and 0 <= e_arg < n_tiles:
                            src = int(team_buf[e_tid, TM_POS])
                            if src != e_arg and ((occ_w[src >> 6] >> np.uint64(src & 63)) & u1) != u0:
                                dst_occ = ((occ_w[e_arg >> 6] >> np.uint64(e_arg & 63)) & u1) != u0
                                ok_fly = 0
                                allow_d = 1
                                if dst_occ:
                                    if (tprop[e_arg, TP_FLAGS] & 1) == 0:
                                        allow_d = 0
                                else:
                                    deg_s = adj_deg[src]
                                    for j in range(deg_s):
                                        if adj_mat[src, j] == e_arg:
                                            ok_fly = 1; break
                                if allow_d != 0:
                                    if ok_fly == 0:
                                        if kernel_otm_steps(src, e_arg, occ_w, adj_mat, adj_deg, vis_f, vis_b, qf, qb) >= 1:
                                            ok_fly = 1
                                    if ok_fly != 0:
                                        scrolls -= 1
                                        team_buf[e_tid, TM_POS] = e_arg
                                        cur_tid = e_tid
                                        ok = 1

                    elif e_op == OP_SELECT_TEAM:
                        if 0 <= e_tid < max_teams and team_buf[e_tid, TM_UNLK] != 0:
                            cur_tid = e_tid
                            ok = 1

                    elif e_op == OP_BUY_LEVEL:
                        if day == 1 and e_arg > 0 and (e_arg % PERCENT_BASE) == 0 and 0 <= e_tid < max_teams and team_buf[e_tid, TM_UNLK] != 0:
                            idx = int(team_buf[e_tid, TM_POS])
                            ok_pos = ((occ_w[idx >> 6] >> np.uint64(idx & 63)) & u1) != u0
                            if not ok_pos:
                                deg_i = adj_deg[idx]
                                for j in range(deg_i):
                                    nb = adj_mat[idx, j]
                                    if ((occ_w[nb >> 6] >> np.uint64(nb & 63)) & u1) != u0:
                                        ok_pos = True; break
                            if ok_pos:
                                cur_tid = e_tid; exp += e_arg; purchased += e_arg
                                nlv = exp // exp_per_lv + 1
                                if nlv > max_lv: nlv = max_lv
                                if nlv != level:
                                    level = nlv
                                    anch = team_buf[cur_tid, TM_POS]
                                    for ui in range(n_unlocks):
                                        utid = aux_tbl[AUX_UNLOCK_TIDS, ui]
                                        if nlv >= aux_tbl[AUX_UNLOCK_LVS, ui] and team_buf[utid, TM_UNLK] == 0:
                                            team_buf[utid, TM_UNLK] = 1
                                            team_buf[utid, TM_POS] = anch
                                            team_buf[utid, TM_AP] = spawn_ap
                                ok = 1

                if ok == 0:
                    if (e_fl & 16) != 0:
                        mq_h = 0; mq_t = 0; endgame_steps = 64
                        continue
                    if (e_fl & 2) != 0:
                        mq_op[mq_t] = OP_MOVE_AUTO; mq_tid[mq_t] = e_tid; mq_arg[mq_t] = e_arg; mq_flags[mq_t] = 0
                        mq_t += 1
                        continue
                    if (e_fl & 1) != 0:
                        continue
                    failed = True
                    break

                if (e_fl & 8) != 0 and e_arg >= 0:
                    graft_todo_w[e_arg >> 6] &= ~(u1 << np.uint64(e_arg & 63))

                if (e_fl & 4) != 0 and has_inline and e_arg >= 0:
                    if (
                        team_buf[e_tid, TM_BQ_H0 + BUFF_KIND_WAR_MERIT] == team_buf[e_tid, TM_BQ_T0 + BUFF_KIND_WAR_MERIT]
                        and team_buf[e_tid, TM_BQ_H0 + BUFF_KIND_SUPPLY] == team_buf[e_tid, TM_BQ_T0 + BUFF_KIND_SUPPLY]
                        and int(team_buf[e_tid, TM_AP]) >= 2
                        and ((occ_w[e_arg >> 6] >> np.uint64(e_arg & 63)) & u1) != u0
                    ):
                        mv_g = mv_unocc_bg if has_bg != 0 else mv_unocc_pre
                        c_occ_g = mv_occ_bg if has_bg != 0 else mv_occ_pre
                        deg_a = adj_deg[e_arg]
                        best_nb = -1
                        best_rat = -1.0
                        for j in range(deg_a):
                            nb = int(adj_mat[e_arg, j])
                            nw = nb >> 6
                            nbit = u1 << np.uint64(nb & 63)
                            if (graft_todo_w[nw] & nbit) == u0 or (occ_w[nw] & nbit) != u0:
                                continue
                            if day < int(inline_min_day[nb]):
                                continue
                            tt_g = int(tprop[nb, TP_TYPE])
                            if tt_g == TILE_MERCHANT and cp < merch_price:
                                continue
                            if tt_g == TILE_TRIAL and track_trials != 0 and (tprop[nb, TP_FLAGS] & 4) != 0 and team_buf[e_tid, TM_TR_CNT] >= max_trials:
                                continue
                            ch_g = 0 if (tt_g == TILE_MERCHANT or tt_g == TILE_TRAINING) else int(tprop[nb, TP_CH_BG] if has_bg != 0 else tprop[nb, TP_CH_BASE])
                            cost_g = mv_g + ch_g
                            if food >= cost_g + c_occ_g + reserve_food:
                                rat_g = float(tprop[nb, TP_RES_EXP]) / float(cost_g if cost_g > 0 else 1)
                                if rat_g > best_rat:
                                    best_rat = rat_g
                                    best_nb = nb
                        if best_nb >= 0 and mq_t + 2 <= 32:
                            mq_op[mq_t] = OP_MOVE_AUTO; mq_tid[mq_t] = e_tid; mq_arg[mq_t] = best_nb; mq_flags[mq_t] = 1
                            mq_t += 1
                            mq_op[mq_t] = OP_RESOLVE; mq_tid[mq_t] = e_tid; mq_arg[mq_t] = best_nb; mq_flags[mq_t] = 9
                            mq_t += 1
                continue

            if endgame_phase == 2:
                break

            if endgame_phase == 1:
                c_unocc = mv_unocc_bg if has_bg != 0 else mv_unocc_pre
                c_occ = mv_occ_bg if has_bg != 0 else mv_occ_pre
                best_tid = -1
                best_dst = -1
                best_fly = 0
                if endgame_steps < 64 and food >= c_unocc:
                    best_ratio = -1.0
                    for ti in range(max_teams):
                        if team_buf[ti, TM_UNLK] == 0:
                            continue
                        raw_ap = int(team_buf[ti, TM_AP])
                        has_sw = team_buf[ti, TM_BQ_H0 + BUFF_KIND_SWIFT] != team_buf[ti, TM_BQ_T0 + BUFF_KIND_SWIFT]
                        sw_s = 0
                        if has_sw:
                            h_s = team_buf[ti, TM_BQ_H0 + BUFF_KIND_SWIFT]
                            t_s = team_buf[ti, TM_BQ_T0 + BUFF_KIND_SWIFT]
                            while h_s != t_s:
                                sw_s += team_buf[ti, TM_BQ_BASE + (BUFF_KIND_SWIFT << 4) + h_s]
                                h_s = (h_s + 1) & _BUFF_Q_MASK
                        ap_avail = raw_ap + sw_s
                        if ap_avail <= 0:
                            continue
                        w_cnt, f_cnt = kernel_reachable_walk_and_flying(
                            int(team_buf[ti, TM_POS]), food, c_unocc, c_occ,
                            1 if scrolls > 0 else 0, occ_w, is_reenterable, adj_mat, adj_deg,
                            dist_buf, vis_f, qf, out_w_mask, out_f_mask, walk_nodes, walk_cost, walk_fam, fly_nodes,
                        )
                        has_wm = team_buf[ti, TM_BQ_H0 + BUFF_KIND_WAR_MERIT] != team_buf[ti, TM_BQ_T0 + BUFF_KIND_WAR_MERIT]
                        has_sup = team_buf[ti, TM_BQ_H0 + BUFF_KIND_SUPPLY] != team_buf[ti, TM_BQ_T0 + BUFF_KIND_SUPPLY]
                        for wi in range(w_cnt):
                            d_u = int(walk_nodes[wi])
                            tt_u = int(tprop[d_u, TP_TYPE])
                            if tt_u == TILE_PORTAL or tt_u == TILE_BARRIER:
                                continue
                            ap_c = int(tprop[d_u, TP_AP])
                            if ap_c > 0:
                                if (pflags & 1) != 0 and has_sw:
                                    if ap_avail <= 0: continue
                                elif raw_ap < ap_c:
                                    continue
                            dw = d_u >> 6
                            db = u1 << np.uint64(d_u & 63)
                            if tt_u == TILE_TRAINING:
                                if (tr_w[dw] & db) != u0: continue
                                fc_u = 0
                            elif tt_u == TILE_MERCHANT:
                                if (occ_w[dw] & db) != u0 or (td_w[dw] & db) != u0 or cp < merch_price: continue
                                fc_u = 0
                            else:
                                if (occ_w[dw] & db) != u0: continue
                                if tt_u == TILE_TRIAL and track_trials != 0 and (tprop[d_u, TP_FLAGS] & 4) != 0 and team_buf[ti, TM_TR_CNT] >= max_trials:
                                    continue
                                fc_u = int(tprop[d_u, TP_CH_BOTH] if (has_bg != 0 and has_sup) else (tprop[d_u, TP_CH_BG] if has_bg != 0 else (tprop[d_u, TP_CH_SUP] if has_sup else tprop[d_u, TP_CH_BASE])))
                            tot_c = int(walk_cost[d_u]) + fc_u
                            if food < tot_c: continue
                            eg = int(tprop[d_u, TP_RES_EXP]) + (int(tprop[d_u, TP_WM_EXP]) if has_wm else 0)
                            cf_g = int(sched[SCH_CAMP_FOOD, day]) if tt_u == TILE_CAMP else 0
                            net_c = tot_c - cf_g
                            rat = float(eg) / float(net_c if net_c > 0 else 1)
                            if rat > best_ratio:
                                best_ratio = rat; best_tid = ti; best_dst = d_u; best_fly = 0
                        if scrolls > 0:
                            for fi in range(f_cnt):
                                d_u = int(fly_nodes[fi])
                                tt_u = int(tprop[d_u, TP_TYPE])
                                if tt_u == TILE_PORTAL or tt_u == TILE_BARRIER: continue
                                ap_c = int(tprop[d_u, TP_AP])
                                if ap_c > 0:
                                    if (pflags & 1) != 0 and has_sw:
                                        if ap_avail <= 0: continue
                                    elif raw_ap < ap_c:
                                        continue
                                dw = d_u >> 6
                                db = u1 << np.uint64(d_u & 63)
                                if tt_u == TILE_TRAINING:
                                    if (tr_w[dw] & db) != u0: continue
                                    fc_u = 0
                                elif tt_u == TILE_MERCHANT:
                                    if (occ_w[dw] & db) != u0 or (td_w[dw] & db) != u0 or cp < merch_price: continue
                                    fc_u = 0
                                else:
                                    if (occ_w[dw] & db) != u0: continue
                                    if tt_u == TILE_TRIAL and track_trials != 0 and (tprop[d_u, TP_FLAGS] & 4) != 0 and team_buf[ti, TM_TR_CNT] >= max_trials:
                                        continue
                                    fc_u = int(tprop[d_u, TP_CH_BOTH] if (has_bg != 0 and has_sup) else (tprop[d_u, TP_CH_BG] if has_bg != 0 else (tprop[d_u, TP_CH_SUP] if has_sup else tprop[d_u, TP_CH_BASE])))
                                if food < fc_u: continue
                                eg = int(tprop[d_u, TP_RES_EXP]) + (int(tprop[d_u, TP_WM_EXP]) if has_wm else 0)
                                cf_g = int(sched[SCH_CAMP_FOOD, day]) if tt_u == TILE_CAMP else 0
                                net_c = fc_u - cf_g
                                rat = float(eg) / float(net_c if net_c > 0 else 1)
                                if rat > best_ratio:
                                    best_ratio = rat; best_tid = ti; best_dst = d_u; best_fly = 1
                if best_tid >= 0:
                    endgame_steps += 1
                    mq_op[0] = OP_SCROLL if best_fly != 0 else OP_MOVE_AUTO
                    mq_tid[0] = best_tid; mq_arg[0] = best_dst; mq_flags[0] = 16
                    mq_op[1] = OP_RESOLVE
                    mq_tid[1] = best_tid; mq_arg[1] = best_dst; mq_flags[1] = 16
                    mq_h = 0; mq_t = 2
                    continue
                mq_op[0] = OP_END_DAY; mq_tid[0] = 0; mq_arg[0] = 0; mq_flags[0] = 1
                mq_h = 0; mq_t = 1
                endgame_phase = 2
                continue

            if i >= m_ops:
                break
            op = int(ops[i])
            tid = int(tids[i])
            arg = int(args[i])

            if has_skip:
                if (op == OP_MOVE_AUTO or op == OP_MOVE_CONT or op == OP_MOVE_OTM or op == OP_SCROLL) and (i + 1) < m_ops:
                    nop = int(ops[i + 1])
                    if (nop == OP_RESOLVE or nop == OP_OCCUPY or nop == OP_TRADE or nop == OP_TRAIN) and int(tids[i + 1]) == tid and int(args[i + 1]) == arg:
                        if arg >= 0 and ((skip_w[arg >> 6] >> np.uint64(arg & 63)) & u1) != u0:
                            i += 2
                            continue
                if (op == OP_RESOLVE or op == OP_OCCUPY or op == OP_TRADE or op == OP_TRAIN) and arg >= 0:
                    if ((skip_w[arg >> 6] >> np.uint64(arg & 63)) & u1) != u0:
                        i += 1
                        continue

            i += 1
            if op == OP_END_DAY and day >= season_days:
                for wi_k in range(wk_len):
                    mq_op[mq_t] = OP_CLAIM_WEEKLY; mq_tid[mq_t] = 0; mq_arg[mq_t] = int(sc[ST_WK_BASE + wi_k]); mq_flags[mq_t] = 1
                    mq_t += 1
                if daily_pf > 0:
                    mq_op[mq_t] = OP_PATROL; mq_tid[mq_t] = 0; mq_arg[mq_t] = 0; mq_flags[mq_t] = 1
                    mq_t += 1
                endgame_phase = 1
                continue

            if op == OP_MOVE_AUTO or op == OP_MOVE_CONT or op == OP_MOVE_OTM:
                if 0 <= tid < max_teams and team_buf[tid, TM_UNLK] != 0 and int(team_buf[tid, TM_POS]) == arg:
                    continue
                mq_op[0] = OP_MOVE_AUTO; mq_tid[0] = tid; mq_arg[0] = arg; mq_flags[0] = 0
                mq_h = 0; mq_t = 1
            elif op == OP_PORTAL:
                mq_h = 0; mq_t = 0
                if 0 <= tid < max_teams and team_buf[tid, TM_UNLK] != 0 and arg >= 0:
                    ent = int(tprop[arg, TP_PORTAL_PARTNER])
                    if ent >= 0 and int(team_buf[tid, TM_POS]) != ent:
                        mq_op[mq_t] = OP_MOVE_AUTO; mq_tid[mq_t] = tid; mq_arg[mq_t] = ent; mq_flags[mq_t] = 1
                        mq_t += 1
                mq_op[mq_t] = OP_PORTAL; mq_tid[mq_t] = tid; mq_arg[mq_t] = arg; mq_flags[mq_t] = 0
                mq_t += 1
            elif op == OP_SCROLL:
                mq_op[0] = OP_SCROLL; mq_tid[0] = tid; mq_arg[0] = arg; mq_flags[0] = 2
                mq_h = 0; mq_t = 1
            elif op == OP_RESOLVE or op == OP_OCCUPY or op == OP_TRADE or op == OP_TRAIN:
                mq_h = 0; mq_t = 0
                if 0 <= tid < max_teams and team_buf[tid, TM_UNLK] != 0 and arg >= 0 and int(team_buf[tid, TM_POS]) != arg:
                    mq_op[mq_t] = OP_MOVE_AUTO; mq_tid[mq_t] = tid; mq_arg[mq_t] = arg; mq_flags[mq_t] = 0
                    mq_t += 1
                mq_op[mq_t] = op; mq_tid[mq_t] = tid; mq_arg[mq_t] = arg; mq_flags[mq_t] = 4 if has_inline else 0
                mq_t += 1
            else:
                mq_op[0] = op; mq_tid[0] = tid; mq_arg[0] = arg; mq_flags[0] = 0
                mq_h = 0; mq_t = 1

        if mode == 1:
            mc = int(mut_count[bi])
            for mi in range(mc):
                mp = int(mut_idx[bi, mi])
                ops[mp] = ops_in[mp]
                args[mp] = args_in[mp]

        if failed:
            out_ok[bi] = 0; out_exp[bi] = 0; out_food[bi] = 0; out_otm[bi] = 0
        else:
            out_ok[bi] = 1
            out_exp[bi] = exp - purchased
            out_food[bi] = food
            out_otm[bi] = total_otm


# ---------------------------------------------------------------------------
# High-Level Python Wrappers, Encoders & Deterministic Parallel Batch Runners
# ---------------------------------------------------------------------------

_DUMMY_I32_1 = np.zeros(1, dtype=np.int32)
_DUMMY_I64_2 = np.zeros((1, ST_SCALAR_LEN), dtype=np.int64)
_DUMMY_U64_3 = np.zeros((1, 3, 1), dtype=np.uint64)
_DUMMY_I32_2 = np.zeros((1, 1), dtype=np.int32)
_DUMMY_I32_3 = np.zeros((1, 1, TM_COLS), dtype=np.int32)
_DUMMY_I8_2 = np.zeros((1, 1), dtype=np.int8)
_DUMMY_U64_1 = np.zeros(1, dtype=np.uint64)


def kernel_replay_stream(
    ops: np.ndarray,
    tids: np.ndarray,
    args: np.ndarray,
    stop_before_day: int,
    kt: ModelKernelTables,
    st: SimStatePack,
    bfs: BfsScratch,
) -> int:
    """Replay encoded action stream into `st`. Returns -1 if legal, else failing op index."""
    return int(
        _kernel_replay_core(
            ops, tids, args, int(stop_before_day), 0,
            kt.cfg, kt.tprop, kt.adj_mat, kt.adj_deg, kt.sched, kt.aux_tbl,
            _DUMMY_I32_1, _DUMMY_I64_2, _DUMMY_U64_3, _DUMMY_I32_2, _DUMMY_I32_3,
            _DUMMY_I32_1, _DUMMY_I32_1,
            st.sc, st.masks_w, st.lv_hist, st.team_buf, bfs.vis_fb, bfs.q_fb,
        )
    )


def encode_route_lines(model: SeasonModel, lines: Iterable[str]) -> EncodedRoute:
    """Parse canonical `.txt` route lines once into a compact `EncodedRoute`."""
    ops: list[int] = []
    tids: list[int] = []
    args: list[int] = []
    op_days: list[int] = []
    t_map = model.tile_to_idx
    tp_map = model.data.teleport_map

    cur_day = 1
    header_ok = True
    cur_buf: list[str] = []
    chunks: list[tuple[int | None, list[str]]] = []
    hdr_day: int | None = None
    for raw in lines:
        s = raw.lstrip("\ufeff").strip()
        if not s:
            continue
        if s.startswith("Day"):
            if hdr_day is not None or cur_buf:
                chunks.append((hdr_day, cur_buf))
            hdr_day = int(s.removeprefix("Day").split()[0].rstrip(":"))
            cur_buf = []
        else:
            cur_buf.append(raw)
    if hdr_day is not None or cur_buf:
        chunks.append((hdr_day, cur_buf))

    for h_day, buf in chunks:
        if h_day is not None and cur_day != h_day:
            header_ok = False
        prev: dict[str, Any] | None = None
        for act in parse_txt_route_actions(buf):
            cmd = act["kind"]
            tid = int(act["team_id"] or 0)
            target = act["target_tile_id"]
            if cmd == "END_DAY":
                ops.append(OP_END_DAY); tids.append(0); args.append(0); op_days.append(cur_day)
                cur_day += 1
            elif cmd == "BUY_LEVEL":
                ops.append(OP_BUY_LEVEL); tids.append(tid); args.append(int(act["amount"])); op_days.append(cur_day)
            elif cmd == "SELECT_TEAM":
                ops.append(OP_SELECT_TEAM); tids.append(tid); args.append(0); op_days.append(cur_day)
            elif cmd == "CLAIM_WEEKLY":
                ops.append(OP_CLAIM_WEEKLY); tids.append(0); args.append(int(act["amount"])); op_days.append(cur_day)
            elif cmd == "PATROL":
                ops.append(OP_PATROL); tids.append(0); args.append(0); op_days.append(cur_day)
            elif cmd == "MOVE":
                di = t_map.get(target, -1)
                fam = act["family"]
                m_op = OP_MOVE_CONT if fam == "CONTINUOUS_EXPANSION" else (OP_MOVE_OTM if fam == "OWN_TERRITORY_MOVE" else OP_MOVE_AUTO)
                ops.append(m_op); tids.append(tid); args.append(di); op_days.append(cur_day)
            elif cmd == "TELEPORT":
                di = t_map.get(target, -1)
                ops.append(OP_PORTAL); tids.append(tid); args.append(di); op_days.append(cur_day)
            elif cmd == "SCROLL_TELEPORT":
                di = t_map.get(target, -1)
                ops.append(OP_SCROLL); tids.append(tid); args.append(di); op_days.append(cur_day)
            elif cmd in ("OCCUPY", "TRADE", "TRAIN"):
                if (
                    cmd == "OCCUPY"
                    and prev is not None
                    and prev["kind"] == "TELEPORT"
                    and prev["team_id"] == tid
                    and prev["target_tile_id"] == target
                    and target in tp_map
                ):
                    prev = act
                    continue
                di = t_map.get(target, -1)
                r_op = OP_OCCUPY if cmd == "OCCUPY" else (OP_TRADE if cmd == "TRADE" else OP_TRAIN)
                ops.append(r_op); tids.append(tid); args.append(di); op_days.append(cur_day)
            else:
                raise ValueError(f"Unknown route command: {cmd}")
            prev = act

    return EncodedRoute(
        ops=np.asarray(ops, dtype=np.int8),
        tids=np.asarray(tids, dtype=np.int8),
        args=np.asarray(args, dtype=np.int32),
        op_days=np.asarray(op_days, dtype=np.int32),
        header_ok=header_ok,
    )


def build_day_checkpoints(
    model: SeasonModel, enc: EncodedRoute
) -> tuple[DayCheckpoints | None, np.ndarray, np.ndarray]:
    """Build exact start-of-day snapshots, daily OTM histogram, and per-op OTM array."""
    kt = get_kernel_tables(model)
    d_slots = model.season_days + 2
    ck = DayCheckpoints(
        ck_op=np.full(d_slots, -1, dtype=np.int32),
        ck_sc=np.zeros((d_slots, ST_SCALAR_LEN), dtype=np.int64),
        ck_masks=np.zeros((d_slots, 3, kt.n_words), dtype=np.uint64),
        ck_lv=np.zeros((d_slots, kt.n_lv), dtype=np.int32),
        ck_team=np.zeros((d_slots, kt.max_teams, TM_COLS), dtype=np.int32),
    )
    otm_by_day = np.zeros(d_slots, dtype=np.int32)
    op_otm = np.zeros(enc.ops.shape[0], dtype=np.int32)
    st = make_state_pack(kt)
    bfs = make_bfs_scratch(kt)
    fail = _kernel_replay_core(
        enc.ops, enc.tids, enc.args, -1, 1,
        kt.cfg, kt.tprop, kt.adj_mat, kt.adj_deg, kt.sched, kt.aux_tbl,
        ck.ck_op, ck.ck_sc, ck.ck_masks, ck.ck_lv, ck.ck_team,
        otm_by_day, op_otm,
        st.sc, st.masks_w, st.lv_hist, st.team_buf, bfs.vis_fb, bfs.q_fb,
    )
    if fail >= 0:
        return None, otm_by_day, op_otm
    return ck, otm_by_day, op_otm


_ROUTE_OTM_CACHE: OrderedDict[
    tuple[int, tuple[str, ...]], tuple[EncodedRoute, DayCheckpoints | None, np.ndarray, np.ndarray]
] = OrderedDict()


def get_encoded_and_checkpoints(
    model: SeasonModel, lines: Iterable[str]
) -> tuple[EncodedRoute, DayCheckpoints | None, np.ndarray, np.ndarray]:
    """Thread-safe cached `(EncodedRoute, DayCheckpoints, otm_by_day, op_otm)` for `lines`."""
    l_tup = tuple(lines)
    ckey = (id(model), l_tup)
    with _ROUTE_CACHE_LOCK:
        hit = _ROUTE_OTM_CACHE.get(ckey)
        if hit is not None:
            _ROUTE_OTM_CACHE.move_to_end(ckey)
            return hit
    enc = encode_route_lines(model, l_tup)
    ck, otm_by_day, op_otm = build_day_checkpoints(model, enc)
    res = (enc, ck, otm_by_day, op_otm)
    with _ROUTE_CACHE_LOCK:
        _ROUTE_OTM_CACHE[ckey] = res
        while len(_ROUTE_OTM_CACHE) > _ROUTE_CACHE_MAX:
            _ROUTE_OTM_CACHE.popitem(last=False)
    return res


def fast_daily_otm_hotspots(model: SeasonModel, lines: Iterable[str]) -> list[int]:
    """Return top days ranked by intra-day OTM food wasted (>= 40) in ~0.03ms."""
    try:
        _, ck, otm_by_day, _ = get_encoded_and_checkpoints(model, lines)
        if ck is None:
            return []
        ranked = sorted(
            ((int(otm_by_day[d]), d) for d in range(1, model.season_days + 1) if otm_by_day[d] >= 40),
            reverse=True,
        )
        return [d for _, d in ranked[:6]]
    except Exception:
        return []


def eval_skip_candidates_batch(
    model: SeasonModel,
    enc: EncodedRoute,
    ck: DayCheckpoints,
    candidates: list[tuple[int, tuple[int, ...]]],
    inline_targets: set[int] | None = None,
    last_nb_day: dict[int, int] | None = None,
    reserve_food: int = 180,
    *,
    parallel: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `(start_day, skip_tiles)` batch incrementally with optional nogil threading."""
    kt = get_kernel_tables(model)
    nb = len(candidates)
    out_ok = np.zeros(nb, dtype=np.int8)
    out_exp = np.zeros(nb, dtype=np.int32)
    out_food = np.zeros(nb, dtype=np.int32)
    out_otm = np.zeros(nb, dtype=np.int32)
    if nb == 0:
        return out_ok, out_exp, out_food, out_otm
    global _KERNEL_BATCH_EVALS
    with _KERNEL_COUNTER_LOCK:
        _KERNEL_BATCH_EVALS += nb

    inline_w = np.zeros(kt.n_words, dtype=np.uint64)
    inline_min_day = np.ones(kt.num_tiles, dtype=np.int32)
    if inline_targets:
        u1 = np.uint64(1)
        for u in inline_targets:
            inline_w[u >> 6] |= u1 << np.uint64(u & 63)
        if last_nb_day:
            for u, dy in last_nb_day.items():
                inline_min_day[u] = dy

    def _run_slice(lo: int, hi: int) -> None:
        m_sub = hi - lo
        sd = np.empty(m_sub, dtype=np.int32)
        off = np.empty(m_sub + 1, dtype=np.int32)
        flat: list[int] = []
        for idx_l, (d_s, sk) in enumerate(candidates[lo:hi]):
            sd[idx_l] = max(1, min(int(d_s), model.season_days))
            off[idx_l] = len(flat)
            flat.extend(sk)
        off[m_sub] = len(flat)
        sk_a = np.asarray(flat, dtype=np.int32) if flat else _DUMMY_I32_1
        st = make_state_pack(kt)
        bfs = make_bfs_scratch(kt)
        _kernel_eval_batch_core(
            0, sd, off, sk_a, _DUMMY_I32_1, _DUMMY_I32_2, _DUMMY_I8_2, _DUMMY_I32_2,
            inline_w, inline_min_day, int(reserve_food),
            enc.ops, enc.tids, enc.args,
            kt.cfg, kt.tprop, kt.is_reenterable, kt.adj_mat, kt.adj_deg, kt.sched, kt.aux_tbl,
            ck.ck_op, ck.ck_sc, ck.ck_masks, ck.ck_lv, ck.ck_team,
            st.sc, st.masks_w, st.lv_hist, st.team_buf, bfs.vis_fb, bfs.q_fb,
            out_ok[lo:hi], out_exp[lo:hi], out_food[lo:hi], out_otm[lo:hi],
        )

    n_workers = get_kernel_workers()
    if parallel and HAS_NUMBA and n_workers > 1 and nb >= 96:
        chunks = min(n_workers, nb // 32)
        step = (nb + chunks - 1) // chunks
        ranges = [(i, min(nb, i + step)) for i in range(0, nb, step)]
        pool = get_shared_pool(n_workers)
        futs = [pool.submit(_run_slice, lo, hi) for lo, hi in ranges]
        for f in futs:
            f.result()
    else:
        _run_slice(0, nb)

    return out_ok, out_exp, out_food, out_otm


def eval_mutated_stream_batch(
    model: SeasonModel,
    enc: EncodedRoute,
    ck: DayCheckpoints,
    mutations: list[tuple[int, list[tuple[int, int, int]]]],
    *,
    parallel: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `(start_day, [(op_idx, new_op, new_arg), ...])` batch incrementally."""
    kt = get_kernel_tables(model)
    nb = len(mutations)
    out_ok = np.zeros(nb, dtype=np.int8)
    out_exp = np.zeros(nb, dtype=np.int32)
    out_food = np.zeros(nb, dtype=np.int32)
    out_otm = np.zeros(nb, dtype=np.int32)
    if nb == 0:
        return out_ok, out_exp, out_food, out_otm
    global _KERNEL_BATCH_EVALS
    with _KERNEL_COUNTER_LOCK:
        _KERNEL_BATCH_EVALS += nb

    empty_w = np.zeros(kt.n_words, dtype=np.uint64)
    empty_md = np.ones(kt.num_tiles, dtype=np.int32)

    def _run_slice(lo: int, hi: int) -> None:
        m_sub = hi - lo
        sd = np.empty(m_sub, dtype=np.int32)
        mc_a = np.empty(m_sub, dtype=np.int32)
        mi_a = np.zeros((m_sub, 3), dtype=np.int32)
        mo_a = np.zeros((m_sub, 3), dtype=np.int8)
        ma_a = np.zeros((m_sub, 3), dtype=np.int32)
        for idx_l, (d_s, edits) in enumerate(mutations[lo:hi]):
            sd[idx_l] = max(1, min(int(d_s), model.season_days))
            mc = min(3, len(edits))
            mc_a[idx_l] = mc
            for j in range(mc):
                mi_a[idx_l, j], mo_a[idx_l, j], ma_a[idx_l, j] = edits[j]
        st = make_state_pack(kt)
        bfs = make_bfs_scratch(kt)
        _kernel_eval_batch_core(
            1, sd, _DUMMY_I32_1, _DUMMY_I32_1, mc_a, mi_a, mo_a, ma_a,
            empty_w, empty_md, 0,
            enc.ops, enc.tids, enc.args,
            kt.cfg, kt.tprop, kt.is_reenterable, kt.adj_mat, kt.adj_deg, kt.sched, kt.aux_tbl,
            ck.ck_op, ck.ck_sc, ck.ck_masks, ck.ck_lv, ck.ck_team,
            st.sc, st.masks_w, st.lv_hist, st.team_buf, bfs.vis_fb, bfs.q_fb,
            out_ok[lo:hi], out_exp[lo:hi], out_food[lo:hi], out_otm[lo:hi],
        )

    n_workers = get_kernel_workers()
    if parallel and HAS_NUMBA and n_workers > 1 and nb >= 64:
        chunks = min(n_workers, nb // 16)
        step = (nb + chunks - 1) // chunks
        ranges = [(i, min(nb, i + step)) for i in range(0, nb, step)]
        pool = get_shared_pool(n_workers)
        futs = [pool.submit(_run_slice, lo, hi) for lo, hi in ranges]
        for f in futs:
            f.result()
    else:
        _run_slice(0, nb)

    return out_ok, out_exp, out_food, out_otm


__all__ = [
    "HAS_NUMBA",
    "OP_END_DAY",
    "OP_BUY_LEVEL",
    "OP_SELECT_TEAM",
    "OP_CLAIM_WEEKLY",
    "OP_PATROL",
    "OP_MOVE_AUTO",
    "OP_MOVE_CONT",
    "OP_MOVE_OTM",
    "OP_PORTAL",
    "OP_SCROLL",
    "OP_RESOLVE",
    "OP_OCCUPY",
    "OP_TRADE",
    "OP_TRAIN",
    "ST_DAY",
    "ST_EXP",
    "ST_PURCHASED",
    "ST_LEVEL",
    "ST_FOOD",
    "ST_CP",
    "ST_SCROLLS",
    "ST_OCC_CNT",
    "ST_TOTAL_OTM",
    "ST_BG_DAY",
    "ST_CAMP_FOOD",
    "ST_WM_BONUS",
    "TM_UNLK",
    "TM_POS",
    "TM_AP",
    "MSK_OCC",
    "MSK_TR",
    "MSK_TD",
    "ModelKernelTables",
    "SimStatePack",
    "BfsScratch",
    "EncodedRoute",
    "DayCheckpoints",
    "get_kernel_workers",
    "get_shared_pool",
    "get_kernel_batch_eval_count",
    "get_kernel_tables",
    "make_state_pack",
    "make_bfs_scratch",
    "mask_int_to_words",
    "words_to_mask_int",
    "kernel_owned_bfs",
    "kernel_otm_steps",
    "kernel_flying_legal",
    "kernel_reachable_walk_and_flying",
    "kernel_replay_stream",
    "build_day_checkpoints",
    "get_encoded_and_checkpoints",
    "fast_daily_otm_hotspots",
    "eval_skip_candidates_batch",
    "eval_mutated_stream_batch",
]
