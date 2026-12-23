"""Universal map-agnostic graph-theoretic macro operators (Layer 2).

Implements 3 structural large-neighborhood operators that operate purely on
real game rules and objective `(pure_exp, food_left, -total_otm)` without any
season-specific or coordinate-specific hardcoding:
1. `territory_boundary_repartition`: Multi-team connected subdomain / portal
   boundary re-partitioning to compress OTM backtracking.
2. `corridor_block_destroy_repair`: Contiguous 8..30-tile low-efficiency
   corridor or high-OTM detour removal + adjacent high-density block repair.
3. `cross_topology_crossover`: Multi-peak genetic recombination combining
   distinct topological basins (temporal skeleton splice, spatial union-repair,
   and donor block transplant).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import hashlib
import heapq
import random
import time

from solver._fast_kernel import (
    MSK_OCC,
    MSK_TD,
    MSK_TR,
    ST_ACT_PORTAL,
    ST_BG_DAY,
    fast_daily_otm_hotspots,
    get_encoded_and_checkpoints,
    words_to_mask_int,
)
from solver.budget import SearchBudget
from solver.fast_sim import FastSim, FastTeam, replay_route_lines
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    RouteCandidate,
    SeasonModel,
    TILE_BARRIER,
    TILE_BATTLE,
    TILE_BOSS,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
    TILE_WATCHTOWER,
)
from solver.search_core.surgical import (
    _realized_marginal_eff,
    _replay_skipping_tiles_with_inline_grafts,
    _tarjan_articulation_points,
    optimize_route_otm_and_scrolls,
    surgical_leaf_swap_and_graft,
)
from solver.search_core.window_solver import (
    _harvest_endgame_frontier,
    _rebase_suffix_onto_sim,
    _team_can_admit,
    _tile_is_actionable,
    extract_route_resolutions,
)


@dataclass(frozen=True)
class TopologyFingerprint:
    """Structural fingerprint distinguishing routes from different optimization basins."""

    action_sha256: str
    occupied_mask: int
    occupied_count: int
    bagua_day: int | None
    activated_portal_mask: int
    bucket_sig: str

    def to_dict(self) -> dict[str, object]:
        return {
            "action_sha256": self.action_sha256,
            "occupied_count": self.occupied_count,
            "bagua_day": self.bagua_day,
            "activated_portal_mask": self.activated_portal_mask,
            "bucket_sig": self.bucket_sig,
        }


def route_topology_fingerprint(model: SeasonModel, cand: RouteCandidate) -> TopologyFingerprint:
    """Compute a deterministic topology fingerprint for diversity & peak clustering."""
    action_sha = hashlib.sha256("\n".join(cand.lines).encode("utf-8")).hexdigest()
    _, ck, _, _ = get_encoded_and_checkpoints(model, cand.lines)
    end_slot = model.season_days + 1
    if ck is not None and end_slot < ck.ck_op.shape[0] and int(ck.ck_op[end_slot]) >= 0:
        occ_m = words_to_mask_int(ck.ck_masks[end_slot, MSK_OCC])
        act_p = int(ck.ck_sc[end_slot, ST_ACT_PORTAL])
        bg_raw = int(ck.ck_sc[end_slot, ST_BG_DAY])
        bg_d = None if bg_raw < 0 else bg_raw
    else:
        sim = replay_route_lines(model, cand.lines)
        occ_m = sim.occupied_mask
        act_p = sim.activated_portal_mask
        bg_d = sim.bagua_day
    bg_bucket = -1 if bg_d is None else (bg_d // 5)
    occ_hash = hashlib.sha256(occ_m.to_bytes((model.num_tiles + 7) // 8 + 1, "little")).hexdigest()[:12]
    return TopologyFingerprint(
        action_sha256=action_sha,
        occupied_mask=occ_m,
        occupied_count=occ_m.bit_count(),
        bagua_day=bg_d,
        activated_portal_mask=act_p,
        bucket_sig=f"bg{bg_bucket}_p{act_p}_m{occ_hash}",
    )


def jaccard_distance(mask_a: int, mask_b: int) -> float:
    """Exact Jaccard distance `1 - |A ∩ B| / |A ∪ B|` over occupied tile bitmasks."""
    union_cnt = (mask_a | mask_b).bit_count()
    if union_cnt == 0:
        return 0.0
    inter_cnt = (mask_a & mask_b).bit_count()
    return 1.0 - float(inter_cnt) / float(union_cnt)


def _spine_last_pocket_order(
    m: SeasonModel,
    pocket_nodes: set[int],
    root_u: int,
    rng: random.Random | None = None,
) -> list[int]:
    """Low-branching Warnsdorff spanning tree + spine-last DFS over a connected pocket."""
    if not pocket_nodes or root_u not in pocket_nodes:
        return []
    if len(pocket_nodes) == 1:
        return [root_u]

    vis = {root_u}
    children: dict[int, list[int]] = {u: [] for u in pocket_nodes}
    rem_deg: dict[int, int] = {
        u: sum(1 for nb in m.adj_indices[u] if nb in pocket_nodes)
        for u in pocket_nodes
    }
    for nb in m.adj_indices[root_u]:
        if nb in rem_deg:
            rem_deg[nb] -= 1

    stack = [root_u]
    while stack:
        u = stack[-1]
        unvis = [nb for nb in m.adj_indices[u] if nb in pocket_nodes and nb not in vis]
        if not unvis:
            stack.pop()
            continue
        # Strict Warnsdorff rule (min remaining degree first) with Merchant/Camp tiebreak
        nxt = min(
            unvis,
            key=lambda v: (
                rem_deg[v],
                0 if m.tile_type[v] in (TILE_MERCHANT, TILE_CAMP) else 1,
                -m.resolve_base_exp[v],
                rng.random() if rng is not None else v,
            ),
        )
        vis.add(nxt)
        children[u].append(nxt)
        for nb2 in m.adj_indices[nxt]:
            if nb2 in rem_deg and nb2 not in vis:
                rem_deg[nb2] -= 1
        stack.append(nxt)

    if len(vis) < len(pocket_nodes):
        q_rem = deque(vis)
        while q_rem and len(vis) < len(pocket_nodes):
            cu = q_rem.popleft()
            for nb in m.adj_indices[cu]:
                if nb in pocket_nodes and nb not in vis:
                    vis.add(nb)
                    children[cu].append(nb)
                    q_rem.append(nb)

    post_ord: list[int] = []
    st_p = [root_u]
    while st_p:
        u = st_p.pop()
        post_ord.append(u)
        for ch in children[u]:
            st_p.append(ch)
    height: dict[int, int] = {}
    sub_size: dict[int, int] = {}
    for u in reversed(post_ord):
        chs = children[u]
        if not chs:
            height[u] = 1
            sub_size[u] = 1
        else:
            height[u] = 1 + max(height[ch] for ch in chs)
            sub_size[u] = 1 + sum(sub_size[ch] for ch in chs)

    out_seq: list[int] = []
    st_emit = [root_u]
    while st_emit:
        u = st_emit.pop()
        out_seq.append(u)
        chs = children[u]
        if len(chs) == 1:
            st_emit.append(chs[0])
        elif len(chs) > 1:
            ordered_chs = sorted(
                chs,
                key=lambda c: (
                    height[c],
                    0 if m.tile_type[c] in (TILE_MERCHANT, TILE_CAMP) else 1,
                    sub_size[c],
                    c,
                ),
            )
            for ch in reversed(ordered_chs):
                st_emit.append(ch)
    return out_seq


def _compile_connected_queues(
    m: SeasonModel,
    start_pos: int,
    occ_mask: int,
    nodes_in: set[int],
    rng: random.Random | None = None,
) -> list[int]:
    """Decompose `nodes_in` into connected pockets and chain them by minimum owned-BFS OTM."""
    rem = set(nodes_in)
    pockets: list[set[int]] = []
    while rem:
        seed_u = next(iter(rem))
        comp = {seed_u}
        rem.remove(seed_u)
        q_c = deque([seed_u])
        while q_c:
            cu = q_c.popleft()
            for nb in m.adj_indices[cu]:
                if nb in rem:
                    rem.remove(nb)
                    comp.add(nb)
                    q_c.append(nb)
        pockets.append(comp)

    virt_occ = occ_mask
    cur_pos = start_pos
    out_q: list[int] = []
    while pockets:
        q_v: deque[tuple[int, int]] = deque([(cur_pos, 0)])
        vis_v = {cur_pos}
        bfs_v = {cur_pos: 0}
        while q_v:
            vu, vd = q_v.popleft()
            for nb_v in m.adj_indices[vu]:
                if ((virt_occ >> nb_v) & 1) and nb_v not in vis_v:
                    vis_v.add(nb_v)
                    bfs_v[nb_v] = vd + 1
                    q_v.append((nb_v, vd + 1))
        best_pk_i, best_root, best_d = -1, -1, 999999
        for pk_i, pk in enumerate(pockets):
            for u_p in pk:
                d_ent = min((bfs_v[nb] for nb in m.adj_indices[u_p] if nb in bfs_v), default=999999)
                if d_ent < best_d or (d_ent == best_d and best_pk_i >= 0 and len(pk) < len(pockets[best_pk_i])):
                    best_d, best_pk_i, best_root = d_ent, pk_i, u_p
        if best_pk_i < 0 or best_d >= 999999:
            break
        seq_pk = _spine_last_pocket_order(m, pockets.pop(best_pk_i), best_root, rng=rng)
        for u_s in seq_pk:
            out_q.append(u_s)
            virt_occ |= 1 << u_s
        if seq_pk:
            cur_pos = seq_pk[-1]
    return out_q


def _execute_partitioned_tail(
    sim_in: FastSim,
    target_set: set[int],
    *,
    rng: random.Random | None = None,
    boundary_jitter: float = 0.0,
    tag: str = "repart",
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Partition `target_set` across teams via graph Voronoi + portals and execute legally on `FastSim`."""
    m = sim_in.model
    sim = sim_in.clone()
    unlocked = [t for t in sim.teams if t.unlocked]
    if not unlocked:
        return None

    rem_days = max(0, m.season_days - sim.day)
    ap_cap = {t.team_id: t.ap + rem_days * m.daily_action_recovery + 12 for t in unlocked}
    resolvable = {u for u in target_set if m.tile_type[u] not in (TILE_PORTAL, TILE_BARRIER) and _tile_is_actionable(sim, u)}
    if not resolvable:
        sim = _harvest_endgame_frontier(sim)
        return sim.to_candidate(tag=tag) if sim.purchased_exp == m.purchase_exp else None

    # Multi-source graph Voronoi across owned terrain + portals with optional boundary jitter
    crew_sets: dict[int, set[int]] = {t.team_id: set() for t in sim.teams}
    pq: list[tuple[float, int, int]] = []
    assigned: set[int] = set()
    pdist = m.portal_dist
    team_bias = {t.team_id: (rng.uniform(-boundary_jitter, boundary_jitter) if (rng and boundary_jitter > 0) else 0.0) for t in unlocked}

    for t in unlocked:
        tid = t.team_id
        bfs_t = sim.owned_bfs(t.tile_idx)
        bfs_t.setdefault(t.tile_idx, 0)
        for u_o, d_otm in bfs_t.items():
            for nb in m.adj_indices[u_o]:
                if nb in resolvable:
                    heapq.heappush(pq, (float(d_otm) * 0.45 + team_bias[tid], tid, nb))
        # Also seed across activated/reachable portals in `resolvable`
        if m.portal_pairs:
            for u_r in resolvable:
                if m.component_id[u_r] != m.component_id[t.tile_idx]:
                    d_p = int(pdist[t.tile_idx, u_r])
                    if d_p < m.unreachable_hops:
                        heapq.heappush(pq, (float(d_p) + 4.0 + team_bias[tid], tid, u_r))

    while pq and len(assigned) < len(resolvable):
        prio, tid, u = heapq.heappop(pq)
        if u in assigned or len(crew_sets[tid]) >= ap_cap[tid]:
            continue
        assigned.add(u)
        crew_sets[tid].add(u)
        load_pen = float(len(crew_sets[tid])) / float(max(1, ap_cap[tid])) * 16.0
        for nb in m.adj_indices[u]:
            if nb in resolvable and nb not in assigned:
                jit = rng.uniform(0.0, boundary_jitter * 0.5) if (rng and boundary_jitter > 0) else 0.0
                heapq.heappush(pq, (prio + 1.0 + load_pen * 0.12 + jit, tid, nb))

    plan_queues: dict[int, deque[int]] = {
        t.team_id: deque(_compile_connected_queues(m, t.tile_idx, sim.occupied_mask, crew_sets[t.team_id], rng=rng))
        for t in unlocked
    }
    unclaimed = resolvable - {u for q in plan_queues.values() for u in q}

    while not sim.season_over:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 256:
            guard += 1
            progressed = False
            if (
                (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0)
                and sim.conquest_points < m.merchant_price
                and sim.occupied_count >= m.patrol_unlock_min_occupied
            ):
                sim.patrol()
            unocc_f, c_occ = (
                (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
                if sim.has_bagua
                else (m.move_unoccupied_food, m.move_occupied_food)
            )
            for t in sorted(
                (tm for tm in sim.teams if tm.unlocked),
                key=lambda tm: (-(2 if tm.has_buff(BUFF_KIND_WAR_MERIT) else (1 if tm.has_buff(BUFF_KIND_SUPPLY) else 0)), tm.team_id),
            ):
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    continue
                # Rule-pure buff discipline: when a team holds War Merit or Supply, pick the highest
                # realized EXP/food tile (including scrolls) before falling back to ordinary queue order!
                if (t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY)) and (sim.food >= unocc_f or sim.scrolls > 0):
                    has_wm_b = t.has_buff(BUFF_KIND_WAR_MERIT)
                    has_sup_b = t.has_buff(BUFF_KIND_SUPPLY)
                    if sim.scrolls > 0:
                        w_b, f_b_list = sim.reachable_moves_combined(tid)
                        f_b = set(f_b_list)
                    else:
                        w_b, f_b = sim.reachable_walk_moves(tid), set()
                    best_b: tuple[float, int, str] | None = None
                    for db in set(w_b) | f_b:
                        ttb = m.tile_type[db]
                        if ttb in (TILE_PORTAL, TILE_BARRIER, TILE_CAMP, TILE_MERCHANT) or not _tile_is_actionable(sim, db) or not _team_can_admit(m, t, db):
                            continue
                        if (
                            ttb == TILE_TRIAL
                            and m.track_trial_buffs
                            and m.trial_buff_id[db] is not None
                            and t.trial_count >= m.max_trial_buffs_per_team
                        ):
                            continue
                        chb = 0 if ttb == TILE_TRAINING else m.challenge_food(db, has_bagua=sim.has_bagua, has_supply=has_sup_b)
                        if db in w_b:
                            wcb, wfb = w_b[db]
                            otm_b = 0 if wfb == "CONTINUOUS_EXPANSION" else max(0, wcb - unocc_f)
                            if sim.scrolls > 0 and db in f_b and otm_b >= 10 * c_occ and m.resolve_wm_bonus_exp[db] >= 100 and sim.food >= chb:
                                mc_b, kind_b = 0, "fly"
                            elif otm_b <= (24 if (has_wm_b and m.resolve_wm_bonus_exp[db] >= 100) else 6) * c_occ and sim.food >= wcb + chb:
                                mc_b, kind_b = wcb, wfb
                            else:
                                continue
                        elif sim.scrolls > 0 and db in f_b and m.resolve_wm_bonus_exp[db] >= 100 and sim.food >= chb:
                            mc_b, kind_b = 0, "fly"
                        else:
                            continue
                        egb = float(m.resolve_exp(db, has_war_merit=has_wm_b))
                        wm_b_val = float(m.resolve_wm_bonus_exp[db]) if has_wm_b else 0.0
                        sup_b_sv = float(
                            max(0, m.challenge_food(db, has_bagua=sim.has_bagua, has_supply=False) - chb)
                        ) if has_sup_b else 0.0
                        sc_b = egb / float(max(1, mc_b + chb)) + wm_b_val * 0.05 + sup_b_sv * 0.015
                        if best_b is None or sc_b > best_b[0]:
                            best_b = (sc_b, db, kind_b)
                    if best_b is not None:
                        ok_bf = (
                            (sim.step_scroll(tid, best_b[1]) and sim.resolve_current_tile(tid))
                            if best_b[2] == "fly"
                            else (sim.step_walk(tid, best_b[1], family=best_b[2]) and sim.resolve_current_tile(tid))
                        )
                        if ok_bf:
                            progressed = True
                            continue
                q_t = plan_queues.setdefault(tid, deque())
                while q_t and not _tile_is_actionable(sim, q_t[0]):
                    q_t.popleft()
                if not q_t:
                    cur_c = m.component_id[t.tile_idx]
                    local_rem = {u for u in unclaimed if m.component_id[u] == cur_c and _tile_is_actionable(sim, u)}
                    if local_rem:
                        new_seq = _compile_connected_queues(m, t.tile_idx, sim.occupied_mask, local_rem, rng=rng)
                        if new_seq:
                            q_t.extend(new_seq)
                            unclaimed.difference_update(new_seq)
                            progressed = True
                            continue
                    if m.portal_pairs and t.ap >= m.portal_action_cost:
                        walks_p = sim.reachable_walk_moves(tid)
                        best_p: tuple[int, int, str] | None = None
                        for p_ent, (wc, wfam) in walks_p.items():
                            if wc <= unocc_f + 8 * c_occ and m.tile_type[p_ent] == TILE_PORTAL and (p_out := m.portal_partner_idx[p_ent]) >= 0:
                                grp_e = m.portal_group_idx[p_ent]
                                if (tid, grp_e) in portals_today or sim.food < wc:
                                    continue
                                c_out = m.component_id[p_out]
                                if c_out != cur_c:
                                    cnt_u = sum(1 for u in unclaimed if m.component_id[u] == c_out and _tile_is_actionable(sim, u))
                                    if cnt_u == 0 and sim.food >= unocc_f + m.avg_positive_challenge_food:
                                        cnt_u = sum(
                                            1 for u in range(m.num_tiles)
                                            if m.component_id[u] == c_out
                                            and m.tile_type[u] not in (TILE_PORTAL, TILE_BARRIER)
                                            and _tile_is_actionable(sim, u)
                                        )
                                    if cnt_u > 0 and (best_p is None or cnt_u > best_p[0]):
                                        best_p = (cnt_u, p_ent, wfam)
                        if best_p is not None:
                            grp_e = m.portal_group_idx[best_p[1]]
                            if sim.step_walk(tid, best_p[1], family=best_p[2]) and sim.step_portal(tid):
                                portals_today.add((tid, grp_e))
                                progressed = True
                                continue
                    # Live zero-OTM / low-OTM frontier expansion fallback so teams NEVER sit idle with unspent food!
                    if sim.food >= unocc_f and (t.ap + t.buff_remaining(BUFF_KIND_SWIFT)) > 0:
                        has_wm_f = t.has_buff(BUFF_KIND_WAR_MERIT)
                        has_sup_f = t.has_buff(BUFF_KIND_SUPPLY)
                        # Prefer 0-OTM continuous adjacent expansion first
                        best_fb: tuple[float, int, str] | None = None
                        if (sim.occupied_mask >> t.tile_idx) & 1:
                            for nb_f in m.adj_indices[t.tile_idx]:
                                tt_f = m.tile_type[nb_f]
                                if tt_f in (TILE_PORTAL, TILE_BARRIER) or not _tile_is_actionable(sim, nb_f) or not _team_can_admit(m, t, nb_f):
                                    continue
                                if tt_f == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                    continue
                                if (
                                    tt_f == TILE_TRIAL
                                    and m.track_trial_buffs
                                    and m.trial_buff_id[nb_f] is not None
                                    and t.trial_count >= m.max_trial_buffs_per_team
                                ):
                                    continue
                                ch_f = 0 if tt_f in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nb_f, has_bagua=sim.has_bagua, has_supply=has_sup_f)
                                if sim.food < unocc_f + ch_f:
                                    continue
                                eg_f = m.resolve_exp(nb_f, has_war_merit=has_wm_f)
                                cf_f = m.camp_food_by_day[min(m.season_days, sim.day)] if tt_f == TILE_CAMP else 0
                                rat_f = float(eg_f) / float(max(1, unocc_f + ch_f - cf_f))
                                if best_fb is None or rat_f > best_fb[0]:
                                    best_fb = (rat_f, nb_f, "CONTINUOUS_EXPANSION")
                        if best_fb is None:
                            walks_fb = sim.reachable_walk_moves(tid)
                            max_otm_fb = (12 if sim.day >= m.season_days - 6 else 5) * c_occ
                            for df, (wf, ff) in walks_fb.items():
                                ttf = m.tile_type[df]
                                if ttf in (TILE_PORTAL, TILE_BARRIER) or not _tile_is_actionable(sim, df) or not _team_can_admit(m, t, df):
                                    continue
                                if ttf == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                    continue
                                if (
                                    ttf == TILE_TRIAL
                                    and m.track_trial_buffs
                                    and m.trial_buff_id[df] is not None
                                    and t.trial_count >= m.max_trial_buffs_per_team
                                ):
                                    continue
                                if max(0, wf - unocc_f) > max_otm_fb:
                                    continue
                                chf = 0 if ttf in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(df, has_bagua=sim.has_bagua, has_supply=has_sup_f)
                                if sim.food < wf + chf:
                                    continue
                                egf = m.resolve_exp(df, has_war_merit=has_wm_f)
                                cff = m.camp_food_by_day[min(m.season_days, sim.day)] if ttf == TILE_CAMP else 0
                                ratf = float(egf) / float(max(1, wf + chf - cff))
                                if best_fb is None or ratf > best_fb[0]:
                                    best_fb = (ratf, df, ff)
                        if best_fb is not None and sim.step_walk(tid, best_fb[1], family=best_fb[2]) and sim.resolve_current_tile(tid):
                            progressed = True
                            continue
                    continue

                dest = q_t[0]
                if not _team_can_admit(m, t, dest):
                    continue
                tt = m.tile_type[dest]
                if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                    if sim.daily_patrol_flags > 0 or sim.patrol_flags > 0:
                        sim.patrol()
                    if sim.conquest_points < m.merchant_price:
                        continue
                if (
                    tt == TILE_TRIAL
                    and m.track_trial_buffs
                    and m.trial_buff_id[dest] is not None
                    and t.trial_count >= m.max_trial_buffs_per_team
                ):
                    q_t.popleft()
                    progressed = True
                    continue
                ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=t.has_buff(BUFF_KIND_SUPPLY))

                if ((sim.occupied_mask >> t.tile_idx) & 1) and dest in m.adj_indices[t.tile_idx]:
                    if sim.food >= unocc_f + ch and sim.step_walk(tid, dest, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                        q_t.popleft()
                        progressed = True
                        continue
                else:
                    if sim.scrolls > 0:
                        walks, fly_l = sim.reachable_moves_combined(tid)
                        flies = set(fly_l)
                    else:
                        walks = sim.reachable_walk_moves(tid)
                        flies = set()
                    if dest in walks:
                        wc = walks[dest][0]
                        if sim.scrolls > 0 and wc >= unocc_f + 8 * c_occ and dest in flies and sim.food >= ch:
                            if sim.step_scroll(tid, dest) and sim.resolve_current_tile(tid):
                                q_t.popleft()
                                progressed = True
                                continue
                        if sim.food >= wc + ch and sim.step_walk(tid, dest, family=walks[dest][1]) and sim.resolve_current_tile(tid):
                            q_t.popleft()
                            progressed = True
                            continue
                    elif m.component_id[dest] != m.component_id[t.tile_idx]:
                        unclaimed.add(q_t.popleft())
                        progressed = True
                    elif not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[dest]):
                        unclaimed.add(q_t.popleft())
                        progressed = True

        if sim.day >= m.season_days and sim.food >= min(m.move_unoccupied_food, m.bagua_move_unoccupied_food):
            sim = _harvest_endgame_frontier(sim)
            break
        if sim.weekly_pool:
            nall = m.level_for_exp(sim.exp + sum(sim.weekly_pool))
            if (
                (sim.day >= m.season_days)
                or ((sim.day + 1) in m.weekly_refresh_days)
                or any(tid_u > 0 and sim.level < ulv <= nall for tid_u, ulv in m.team_unlock_levels)
                or (m.daily_food_for_level(nall) > m.daily_food_for_level(sim.level))
            ):
                best_t = max(
                    (t for t in sim.teams if t.unlocked),
                    key=lambda t: (int(m.hex_dist[m.start_idx, t.tile_idx]), -t.team_id),
                    default=sim.teams[0],
                )
                sim.select_team(best_t.team_id)
                for amt in sorted(sim.weekly_pool):
                    sim.claim_weekly(amt)
        if sim.daily_patrol_flags > 0:
            sim.patrol()
        sim.end_day()

    if not sim.season_over:
        sim = _harvest_endgame_frontier(sim)
    if not sim.season_over:
        sim.close_season()
    return sim.to_candidate(tag=tag) if sim.purchased_exp == m.purchase_exp else None


# ---------------------------------------------------------------------------
# Operator 1: Multi-Team Territory Boundary Re-partition
# ---------------------------------------------------------------------------


def territory_boundary_repartition(
    model: SeasonModel,
    candidate: RouteCandidate,
    budget: SearchBudget,
    *,
    cut_day: int | None = None,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Re-partition post-cut conquered subdomains across unlocked teams to reduce OTM."""
    if model.season_days < 4:
        return None
    eff_rng = rng or random.Random(0)
    hotspots = fast_daily_otm_hotspots(model, candidate.lines)

    candidate_cuts: list[int] = []
    if cut_day is not None:
        candidate_cuts.append(max(2, min(model.season_days - 2, int(cut_day))))
    else:
        for hd in hotspots[:3]:
            d_c = max(2, min(model.season_days - 2, hd - 1))
            if d_c not in candidate_cuts:
                candidate_cuts.append(d_c)
        if candidate.bagua_day is not None and 2 <= candidate.bagua_day + 1 <= model.season_days - 2:
            if candidate.bagua_day + 1 not in candidate_cuts:
                candidate_cuts.append(candidate.bagua_day + 1)
        mid_d = max(2, min(model.season_days - 2, model.season_days // 2))
        if mid_d not in candidate_cuts:
            candidate_cuts.append(mid_d)

    all_ev = extract_route_resolutions(model, candidate.lines)
    trials = max(1, min(len(candidate_cuts), max(2, budget.macro_candidates_per_iter // 2)))
    best_out: RouteCandidate | None = None

    for idx_t in range(trials):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        d_c = candidate_cuts[idx_t]
        try:
            sim_pre = replay_route_lines(model, candidate.lines, stop_before_day=d_c)
        except ValueError:
            continue
        post_tiles = {tile_i for dy, _, tile_i, _ in all_ev if dy >= d_c}
        if len(post_tiles) < 4:
            continue
        rebuilt = _execute_partitioned_tail(
            sim_pre,
            post_tiles,
            rng=eff_rng,
            boundary_jitter=1.5 * float(idx_t),
            tag=f"op_repart_d{d_c}",
            deadline=deadline,
        )
        if rebuilt is None:
            continue
        if best_out is None or rebuilt.rank_key > best_out.rank_key:
            best_out = rebuilt

    if best_out is not None and (deadline is None or time.perf_counter() < deadline):
        pol = surgical_leaf_swap_and_graft(
            model,
            optimize_route_otm_and_scrolls(model, best_out, budget=budget, deadline=deadline),
            budget=budget,
            rng=eff_rng,
            deadline=deadline,
        )
        if pol.rank_key > best_out.rank_key:
            best_out = replace(pol, tag=best_out.tag)
    return best_out


# ---------------------------------------------------------------------------
# Operator 2: Corridor / Multi-Tile Block Destroy & Repair (8..30 tiles)
# ---------------------------------------------------------------------------


def _extract_removable_blocks(
    model: SeasonModel,
    occ_mask: int,
    resolve_day_of: dict[int, int],
    bagua_day: int | None,
    otm_hot_days: set[int],
    min_block: int,
    max_block: int,
    rng: random.Random,
) -> list[tuple[float, set[int], str]]:
    """Find contiguous removable blocks of `min_block..max_block` tiles via iterative leaf peeling."""
    occ_nodes = {u for u in range(model.num_tiles) if (occ_mask >> u) & 1}
    if len(occ_nodes) <= min_block + 2:
        return []
    portal_eps = {ep for pair in model.portal_pairs for ep in pair}
    hard_keep = {model.start_idx, *portal_eps}

    # Build realized efficiency map
    eff_map: dict[int, float] = {}
    for u in occ_nodes:
        if u not in hard_keep:
            eff_map[u] = _realized_marginal_eff(model, u, resolve_day_of.get(u, 1), bagua_day)

    blocks: list[tuple[float, set[int], str]] = []
    seen_frozen: set[frozenset[int]] = set()

    # Strategy A: Low-efficiency corridor peeling from multiple lowest-efficiency non-cut seeds
    cuts0 = _tarjan_articulation_points(model, occ_mask)
    non_cut_low = sorted(
        (eff_map[u], u) for u in eff_map if u not in cuts0
    )
    seed_pool: list[tuple[int, str]] = [(u, "low_eff_corridor") for _, u in non_cut_low[:10]]
    # Strategy B: High-OTM detour day seeds
    otm_seeds = [u for u in eff_map if resolve_day_of.get(u, 1) in otm_hot_days and u not in cuts0]
    rng.shuffle(otm_seeds)
    seed_pool.extend((u, "otm_detour_block") for u in otm_seeds[:6])

    for seed_u, mode_tag in seed_pool:
        target_sz = rng.randint(min_block, max_block)
        cur_occ = occ_mask & ~(1 << seed_u)
        removed: set[int] = {seed_u}
        frontier_pool: set[int] = {nb for nb in model.adj_indices[seed_u] if ((cur_occ >> nb) & 1) and nb not in hard_keep}

        while len(removed) < target_sz and frontier_pool:
            # Prefer adjacent tiles in `frontier_pool` with lowest efficiency that don't disconnect `cur_occ`
            cand_list = sorted(frontier_pool, key=lambda x: (eff_map.get(x, 1.0), -resolve_day_of.get(x, 1)))
            picked = -1
            for cand_v in cand_list[:12]:
                # Quick local degree-1 check or full BFS connectivity check on remaining `cur_occ`
                test_occ = cur_occ & ~(1 << cand_v)
                rem_nbs = [nb for nb in model.adj_indices[cand_v] if (test_occ >> nb) & 1]
                if len(rem_nbs) <= 1:
                    picked = cand_v
                    break
                # Local connectivity check between `rem_nbs` inside `test_occ` (bounded BFS)
                start_nb = rem_nbs[0]
                need_set = set(rem_nbs[1:])
                q_chk = deque([start_nb])
                vis_chk = {start_nb}
                steps_chk = 0
                while q_chk and need_set and steps_chk < 96:
                    steps_chk += 1
                    cu = q_chk.popleft()
                    for nb2 in model.adj_indices[cu]:
                        if ((test_occ >> nb2) & 1) and nb2 not in vis_chk:
                            vis_chk.add(nb2)
                            need_set.discard(nb2)
                            q_chk.append(nb2)
                if not need_set:
                    picked = cand_v
                    break
            if picked < 0:
                break
            cur_occ &= ~(1 << picked)
            removed.add(picked)
            frontier_pool.discard(picked)
            for nb in model.adj_indices[picked]:
                if ((cur_occ >> nb) & 1) and nb not in hard_keep and nb not in removed:
                    frontier_pool.add(nb)

        if len(removed) >= min_block:
            fz = frozenset(removed)
            if fz not in seen_frozen:
                seen_frozen.add(fz)
                avg_e = sum(eff_map.get(x, 0.5) for x in removed) / float(len(removed))
                blocks.append((avg_e, removed, mode_tag))

    blocks.sort(key=lambda item: item[0])
    return blocks


def _select_high_density_replacement_block(
    model: SeasonModel,
    surviving_occ: int,
    done_mask: int,
    excluded_block: set[int],
    bagua_day: int | None,
    budget_tiles: int,
) -> set[int]:
    """Grow a connected high-density unexplored block adjacent to `surviving_occ`."""
    use_bg = bagua_day is not None
    adj_frontier: list[tuple[float, int]] = []
    for u in range(model.num_tiles):
        if ((done_mask >> u) & 1) or u in excluded_block or model.tile_type[u] in (TILE_PORTAL, TILE_BARRIER):
            continue
        if any((surviving_occ >> nb) & 1 for nb in model.adj_indices[u]):
            eff_u = _realized_marginal_eff(model, u, model.season_days, bagua_day if use_bg else None)
            adj_frontier.append((eff_u, u))
    if not adj_frontier:
        return set()
    adj_frontier.sort(reverse=True)
    seed_u = adj_frontier[0][1]

    block: set[int] = set()
    pq: list[tuple[float, int]] = [(-adj_frontier[0][0], seed_u)]
    seen: set[int] = {seed_u}
    while pq and len(block) < budget_tiles:
        _, u = heapq.heappop(pq)
        block.add(u)
        for nb in model.adj_indices[u]:
            if nb in seen or ((done_mask >> nb) & 1) or nb in excluded_block or model.tile_type[nb] in (TILE_PORTAL, TILE_BARRIER):
                continue
            seen.add(nb)
            eff_nb = _realized_marginal_eff(model, nb, model.season_days, bagua_day if use_bg else None)
            heapq.heappush(pq, (-eff_nb, nb))
    return block


def corridor_block_destroy_repair(
    model: SeasonModel,
    candidate: RouteCandidate,
    budget: SearchBudget,
    *,
    min_block: int = 8,
    max_block: int = 30,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Destroy a contiguous 8..30-tile corridor/detour block and repair with a high-density unexplored block."""
    eff_rng = rng or random.Random(0)
    _, ck, _, _ = get_encoded_and_checkpoints(model, candidate.lines)
    end_slot = model.season_days + 1
    if ck is None or end_slot >= ck.ck_op.shape[0] or int(ck.ck_op[end_slot]) < 0:
        return None
    occ_final = words_to_mask_int(ck.ck_masks[end_slot, MSK_OCC])
    tr_final = words_to_mask_int(ck.ck_masks[end_slot, MSK_TR])
    td_final = words_to_mask_int(ck.ck_masks[end_slot, MSK_TD])
    done_final = occ_final | tr_final | td_final

    eff_min = min(min_block, max(2, occ_final.bit_count() // 6))
    eff_max = min(max_block, max(eff_min, min(30, max(eff_min, budget.subproblem_max_tiles // 2))))
    if eff_min < 2 or occ_final.bit_count() <= eff_min + 3:
        return None

    res_ev = extract_route_resolutions(model, candidate.lines)
    resolve_day_of = {idx: dy for dy, _, idx, _ in res_ev}
    hot_days = set(fast_daily_otm_hotspots(model, candidate.lines))
    blocks = _extract_removable_blocks(
        model, occ_final, resolve_day_of, candidate.bagua_day, hot_days, eff_min, eff_max, eff_rng
    )
    if not blocks:
        return None

    trials = max(2, min(len(blocks), max(3, budget.macro_candidates_per_iter // 2)))
    best_out: RouteCandidate | None = None

    for _, rm_block, mode_tag in blocks[:trials]:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        surv_occ = occ_final & ~sum((1 << u) for u in rm_block)
        rep_block = _select_high_density_replacement_block(
            model, surv_occ, done_final, rm_block, candidate.bagua_day, len(rm_block) + 4
        )
        last_nb_d = {
            u: max((resolve_day_of.get(nb, 1) for nb in model.adj_indices[u] if (surv_occ >> nb) & 1), default=1)
            for u in rep_block
        }
        donor_m = sum((1 << u) for u in rep_block)

        # Repair Path A: Skip removed corridor block & graft high-density replacement block inline/endgame
        sim_rep = _replay_skipping_tiles_with_inline_grafts(
            model,
            list(candidate.lines),
            rm_block,
            rep_block if rep_block else None,
            donor_m,
            last_nb_day=last_nb_d if rep_block else None,
        )
        if sim_rep is not None and sim_rep.purchased_exp == model.purchase_exp:
            cand_a = sim_rep.to_candidate(tag=f"op_{mode_tag}_{len(rm_block)}")
            if best_out is None or cand_a.rank_key > best_out.rank_key:
                best_out = cand_a

        # Repair Path B: Cut at earliest destroyed day and re-partition `(surviving_post | rep_block)` cleanly
        if deadline is None or time.perf_counter() < deadline:
            d_cut = max(2, min(model.season_days - 2, min(resolve_day_of.get(u, model.season_days) for u in rm_block)))
            try:
                sim_pre = replay_route_lines(model, candidate.lines, stop_before_day=d_cut)
            except ValueError:
                sim_pre = None
            if sim_pre is not None:
                surv_post = {idx for dy, _, idx, _ in res_ev if dy >= d_cut and idx not in rm_block}
                hybrid_set = surv_post | rep_block
                cand_b = _execute_partitioned_tail(
                    sim_pre,
                    hybrid_set,
                    rng=eff_rng,
                    boundary_jitter=0.5,
                    tag=f"op_block_repart_{len(rm_block)}",
                    deadline=deadline,
                )
                if cand_b is not None and (best_out is None or cand_b.rank_key > best_out.rank_key):
                    best_out = cand_b

    if best_out is not None and (deadline is None or time.perf_counter() < deadline):
        pol = surgical_leaf_swap_and_graft(model, best_out, budget=budget, rng=eff_rng, deadline=deadline)
        if pol.rank_key > best_out.rank_key:
            best_out = replace(pol, tag=best_out.tag)
    return best_out


# ---------------------------------------------------------------------------
# Operator 3: Cross-Topology Elite Genetic Crossover
# ---------------------------------------------------------------------------


def cross_topology_crossover(
    model: SeasonModel,
    parent_a: RouteCandidate,
    parent_b: RouteCandidate,
    budget: SearchBudget,
    *,
    cut_day: int | None = None,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Multi-mode cross-topology crossover recombining two distinct elite peaks."""
    eff_rng = rng or random.Random(0)
    if model.season_days < 4:
        return None
    d_cut = (
        max(2, min(model.season_days - 2, int(cut_day)))
        if cut_day is not None
        else max(2, min(model.season_days - 2, (parent_a.bagua_day or (model.season_days // 3)) + 2))
    )
    try:
        sim_a_pre = replay_route_lines(model, parent_a.lines, stop_before_day=d_cut)
        sim_a_full = replay_route_lines(model, parent_a.lines)
        sim_b_full = replay_route_lines(model, parent_b.lines)
    except ValueError:
        return None

    best_x: RouteCandidate | None = None
    suf_b = [e for e in extract_route_resolutions(model, parent_b.lines) if e[0] >= d_cut]

    def _sub_dl(frac: float) -> float | None:
        if deadline is None:
            return None
        rem_x = max(0.05, deadline - time.perf_counter())
        return time.perf_counter() + rem_x * frac

    # Mode 1: Temporal Skeleton Splice (A's early/midgame prefix + team-matched B suffix)
    dl_m1 = _sub_dl(0.45)
    spliced = _rebase_suffix_onto_sim(
        sim_a_pre,
        suf_b,
        None,
        budget.tail_beam_width,
        dl_m1,
        incumbent_lines=parent_b.lines,
    )
    if not spliced.season_over:
        spliced.close_season()
    if spliced.purchased_exp == model.purchase_exp:
        cand1 = surgical_leaf_swap_and_graft(
            model,
            spliced.to_candidate(tag=f"op_xover_splice_d{d_cut}"),
            donor_mask=sim_b_full.occupied_mask,
            budget=budget,
            rng=eff_rng,
            deadline=dl_m1,
        )
        best_x = cand1

    # Mode 2: Spatial Set Union-Repartition (A's prefix + B's post-cut tiles re-partitioned cleanly)
    if deadline is None or time.perf_counter() < deadline:
        dl_m2 = _sub_dl(0.45)
        b_post_set = {idx for _, _, idx, _ in suf_b}
        a_only_high = {
            u
            for u in range(model.num_tiles)
            if ((sim_a_full.occupied_mask & ~sim_b_full.occupied_mask) >> u) & 1
            and not ((sim_a_pre.occupied_mask >> u) & 1)
            and _realized_marginal_eff(model, u, model.season_days, parent_a.bagua_day)
            >= _realized_marginal_eff(model, model.start_idx, model.season_days, parent_a.bagua_day)
        }
        hybrid_tiles = b_post_set | a_only_high
        if len(hybrid_tiles) >= 4:
            cand2 = _execute_partitioned_tail(
                sim_a_pre,
                hybrid_tiles,
                rng=eff_rng,
                boundary_jitter=0.4,
                tag=f"op_xover_union_d{d_cut}",
                deadline=dl_m2,
            )
            if cand2 is not None and (best_x is None or cand2.rank_key > best_x.rank_key):
                best_x = cand2

    # Mode 3: Donor-Pocket Transplant (transplant unique tiles of B into A via unbiased surgical graft)
    if deadline is None or time.perf_counter() < deadline:
        dl_m3 = _sub_dl(0.80)
        donor_only = sim_b_full.occupied_mask & ~sim_a_full.occupied_mask
        if donor_only:
            grafted_a = surgical_leaf_swap_and_graft(
                model,
                parent_a,
                donor_mask=donor_only,
                budget=budget,
                rng=eff_rng,
                deadline=dl_m3,
            )
            if best_x is None or grafted_a.rank_key > best_x.rank_key:
                best_x = replace(grafted_a, tag="op_xover_donor")

    if best_x is not None and (deadline is None or time.perf_counter() < deadline):
        opt_x = optimize_route_otm_and_scrolls(model, best_x, budget=budget, deadline=deadline)
        if opt_x.rank_key > best_x.rank_key:
            best_x = replace(opt_x, tag=best_x.tag)
    return best_x


# ---------------------------------------------------------------------------
# Operator 4: Post-Bagua / Mid-Season Unbiased Macro Solid-Hull Resweep
# ---------------------------------------------------------------------------


def _unbiased_marginal_food_shadow(sim: FastSim) -> float:
    """Pure-model fractional food-knapsack shadow price over remaining actionable tiles."""
    m = sim.model
    has_bg = sim.has_bagua
    mv_f = m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food
    ch_arr = m.post_bagua_challenge_food if has_bg else m.base_challenge_food
    done = sim.occupied_mask | sim.traded_mask | sim.trained_mask
    rem_days = max(0, m.season_days - sim.day)
    top_lv = max(1, len(m.daily_food_by_level) - 1)
    proj_lv = min(top_lv, max(sim.level, m.level_for_exp(sim.exp + rem_days * 450)))
    rem_camp = sum(
        m.camp_food_by_day[min(m.season_days, sim.day)]
        for c in m.camp_indices
        if _tile_is_actionable(sim, c)
    )
    budget_f = float(sim.food + rem_days * m.daily_food_for_level(proj_lv) + rem_camp)
    items: list[tuple[float, float]] = []
    for u in range(m.num_tiles):
        if (done >> u) & 1:
            continue
        tt = m.tile_type[u]
        if tt in (TILE_BARRIER, TILE_PORTAL, TILE_CAMP, TILE_TRAINING):
            continue
        c_u = float(mv_f + (0 if tt == TILE_MERCHANT else ch_arr[u]))
        e_u = float(m.resolve_base_exp[u])
        if e_u > 0.0 and c_u > 0.0:
            items.append((e_u / c_u, c_u))
    if not items:
        return 0.30
    items.sort(key=lambda x: x[0], reverse=True)
    rem = budget_f
    for r_i, c_i in items:
        if rem <= c_i:
            return max(0.05, min(0.85, r_i))
        rem -= c_i
    return max(0.05, min(0.85, items[-1][0]))


def _unbiased_supply_saved(m: SeasonModel, u: int, *, has_bagua: bool) -> int:
    tt = m.tile_type[u]
    if tt in (TILE_BARRIER, TILE_PORTAL, TILE_MERCHANT, TILE_TRAINING, TILE_CAMP):
        return 0
    return max(
        0,
        m.challenge_food(u, has_bagua=has_bagua, has_supply=False)
        - m.challenge_food(u, has_bagua=has_bagua, has_supply=True),
    )


def _build_unbiased_solid_hull(
    sim: FastSim,
    f_shadow: float,
    *,
    budget_slack: float = 0.97,
    peel_ratio: float = 0.92,
    rng: random.Random | None = None,
) -> tuple[set[int], set[int]]:
    """Build a pure-model Lv1/Lv2-peeled exact-budget connected solid hull from `sim`."""
    m = sim.model
    n = m.num_tiles
    adj = m.adj_indices
    ttypes = m.tile_type
    partners = m.portal_partner_idx
    occ = sim.occupied_mask
    done = occ | sim.traded_mask | sim.trained_mask
    has_bg = sim.has_bagua
    mv_f = m.bagua_move_unoccupied_food if has_bg else m.move_unoccupied_food
    ch_arr = m.post_bagua_challenge_food if has_bg else m.base_challenge_food

    rem_days = max(0, m.season_days - sim.day)
    top_lv = max(1, len(m.daily_food_by_level) - 1)
    proj_lv = min(top_lv, max(sim.level, m.level_for_exp(sim.exp + rem_days * 480)))
    rem_camp = sum(
        m.camp_food_by_day[min(m.season_days, sim.day + 4)]
        for c in m.camp_indices
        if _tile_is_actionable(sim, c)
    )
    open_sup_ch = sum(
        m.watchtower_by_idx[w].charges
        for w in m.watchtower_indices
        if m.watchtower_by_idx[w].buff_kind == BUFF_KIND_SUPPLY and _tile_is_actionable(sim, w)
    )
    max_ord_sup = max(
        (_unbiased_supply_saved(m, u, has_bagua=has_bg) for u in range(n) if ttypes[u] == TILE_BATTLE),
        default=50,
    )
    rem_food = float(
        sim.food + rem_days * m.daily_food_for_level(proj_lv) + rem_camp + open_sup_ch * max_ord_sup
    ) * budget_slack

    dist_o = [-1] * n
    qo: deque[int] = deque()
    for u in range(n):
        if (occ >> u) & 1:
            dist_o[u] = 0
            qo.append(u)
    while qo:
        u = qo.popleft()
        if ttypes[u] == TILE_PORTAL and (po := partners[u]) >= 0 and dist_o[po] < 0:
            dist_o[po] = dist_o[u] + 1
            qo.append(po)
        for v in adj[u]:
            if ttypes[v] != TILE_BARRIER and dist_o[v] < 0:
                dist_o[v] = dist_o[u] + 1
                qo.append(v)

    all_reach = {
        u
        for u in range(n)
        if dist_o[u] > 0 and not ((done >> u) & 1) and ttypes[u] != TILE_BARRIER
    }
    if not all_reach:
        return set(), set()

    portal_eps = {ep for pair in m.portal_pairs for ep in pair}
    lv1_cut = f_shadow * 0.88
    sub_cut = f_shadow * peel_ratio
    pruned = set(all_reach)

    def _raw_eff(u: int) -> float:
        if ttypes[u] != TILE_BATTLE:
            return 10.0
        return float(m.resolve_base_exp[u]) / float(max(1, mv_f + ch_arr[u]))

    low_set = {
        u
        for u in pruned
        if ttypes[u] == TILE_BATTLE and not m.bagua_bit[u] and u not in portal_eps and _raw_eff(u) < lv1_cut
    }
    if low_set:
        alive_p = occ
        for u in pruned:
            alive_p |= 1 << u
        q_pl: deque[int] = deque(sorted(low_set, key=lambda x: sum(1 for nb in adj[x] if (alive_p >> nb) & 1)))
        in_qp: set[int] = set(low_set)
        while q_pl:
            u = q_pl.popleft()
            in_qp.discard(u)
            if u not in pruned:
                continue
            tm = alive_p & ~(1 << u)
            nbs = [nb for nb in adj[u] if (tm >> nb) & 1]
            ok_rm = len(nbs) <= 1
            if not ok_rm:
                nb_s = set(nbs)
                vl = {nbs[0]}
                sl = [nbs[0]]
                while sl:
                    x = sl.pop()
                    for y in adj[x]:
                        if y in nb_s and y not in vl:
                            vl.add(y)
                            sl.append(y)
                if len(vl) == len(nbs):
                    ok_rm = True
                else:
                    need = set(nbs[1:])
                    vb = {nbs[0]}
                    qb = deque([nbs[0]])
                    steps = 0
                    while qb and need and steps < 220:
                        steps += 1
                        cu = qb.popleft()
                        for nb2 in adj[cu]:
                            if ((tm >> nb2) & 1) and nb2 not in vb:
                                vb.add(nb2)
                                need.discard(nb2)
                                qb.append(nb2)
                        if ttypes[cu] == TILE_PORTAL and (po := partners[cu]) >= 0:
                            if ((tm >> po) & 1) and po not in vb:
                                vb.add(po)
                                need.discard(po)
                                qb.append(po)
                    ok_rm = not need
            if ok_rm:
                pruned.remove(u)
                alive_p = tm
                for nb in adj[u]:
                    if nb in low_set and nb in pruned and nb not in in_qp:
                        in_qp.add(nb)
                        q_pl.append(nb)

    keep = set(pruned)
    alive = occ
    for u in keep:
        alive |= 1 << u
    cost = [0.0] * n
    eff = [10.0] * n
    protected: set[int] = set()
    for u in keep:
        tt = ttypes[u]
        if tt == TILE_PORTAL:
            cost[u] = float(mv_f)
            protected.add(u)
        elif tt in (TILE_CAMP, TILE_BOSS, TILE_TRAINING) or (m.bagua_bit[u] and not (sim.bagua_mask & m.bagua_bit[u])):
            cost[u] = float(mv_f + (0 if tt == TILE_TRAINING else ch_arr[u]))
            protected.add(u)
        elif tt == TILE_WATCHTOWER:
            cost[u] = float(mv_f + ch_arr[u])
            if m.watchtower_by_idx[u].buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SUPPLY):
                protected.add(u)
            else:
                eff[u] = float(m.resolve_base_exp[u]) / float(max(1, mv_f + ch_arr[u]))
        elif tt == TILE_MERCHANT:
            cost[u] = float(mv_f)
            eff[u] = float(m.resolve_base_exp[u]) / float(max(1, mv_f))
            protected.add(u)
        else:
            cost[u] = float(mv_f + ch_arr[u])
            eff[u] = float(m.resolve_base_exp[u]) / float(max(1, mv_f + ch_arr[u]))

    good_or_occ = {
        u for u in range(n) if ((occ >> u) & 1) or (u in keep and ttypes[u] == TILE_BATTLE and eff[u] >= sub_cut)
    }
    # Joint Merchant-Cluster Steiner Protection (evaluates shared-bridge Merchant clusters jointly)
    open_merchs = {u_m for u_m in m.merchant_indices if u_m in keep}
    tree_roots = set(good_or_occ)
    rem_m = open_merchs - tree_roots
    merch_parent: dict[int, int] = {}
    merch_bc: dict[int, float] = {}
    merch_be: dict[int, float] = {}
    while rem_m:
        br_c = [1e12] * n
        br_e = [0.0] * n
        par_m = [-1] * n
        src_m = [-1] * n
        pqm: list[tuple[float, int]] = []
        for u in tree_roots:
            br_c[u] = 0.0
            src_m[u] = u
            pqm.append((0.0, u))
        heapq.heapify(pqm)
        hit = -1
        while pqm:
            dc, cu = heapq.heappop(pqm)
            if dc > br_c[cu]:
                continue
            if cu in rem_m:
                hit = cu
                break
            for nb in adj[cu]:
                if nb not in keep:
                    continue
                sc_n = 0.0 if nb in tree_roots else (0.0 if ttypes[nb] == TILE_MERCHANT else cost[nb])
                se_n = 0.0 if nb in tree_roots else (0.0 if ttypes[nb] == TILE_MERCHANT else float(m.resolve_base_exp[nb]))
                nc = dc + sc_n
                if nc < br_c[nb]:
                    br_c[nb] = nc
                    br_e[nb] = br_e[cu] + se_n
                    par_m[nb] = cu
                    src_m[nb] = src_m[cu]
                    heapq.heappush(pqm, (nc, nb))
        if hit < 0:
            break
        if src_m[hit] != hit:
            merch_parent[hit] = src_m[hit]
        merch_bc[hit] = cost[hit] + br_c[hit]
        merch_be[hit] = float(m.resolve_base_exp[hit]) + br_e[hit]
        cur_m = hit
        while cur_m >= 0 and cur_m not in tree_roots:
            tree_roots.add(cur_m)
            cur_m = par_m[cur_m]
        rem_m.discard(hit)

    ch_m: dict[int, list[int]] = {u_m: [] for u_m in open_merchs}
    for u_m, p_m in merch_parent.items():
        if p_m in ch_m and p_m != u_m:
            ch_m[p_m].append(u_m)
    memo_m: dict[int, tuple[float, float]] = {}

    def _sub_m_roi(u_m: int, vis_m: set[int]) -> tuple[float, float]:
        if u_m in memo_m:
            return memo_m[u_m]
        vis_m.add(u_m)
        te = merch_be.get(u_m, float(m.resolve_base_exp[u_m]))
        tc = merch_bc.get(u_m, cost[u_m])
        for c_m in ch_m.get(u_m, ()):
            if c_m in vis_m:
                continue
            ce, cc = _sub_m_roi(c_m, vis_m)
            if ce / max(1.0, cc) >= f_shadow * 1.005:
                te += ce
                tc += cc
        vis_m.discard(u_m)
        memo_m[u_m] = (te, tc)
        return te, tc

    for u_m in open_merchs:
        te, tc = _sub_m_roi(u_m, set())
        if u_m not in merch_bc or (te / max(1.0, tc)) < f_shadow * 1.005:
            protected.discard(u_m)
            eff[u_m] = sub_cut * 0.98

    tot_f = sum(cost[u] for u in keep if ttypes[u] != TILE_PORTAL)
    deg = [sum(1 for nb in adj[u] if (alive >> nb) & 1) if u in keep else 0 for u in range(n)]
    cut_deg = [-1] * n
    max_b_eff = max((eff[u] for u in keep if ttypes[u] == TILE_BATTLE), default=f_shadow)
    top_seeds = [u for u in keep if (u in protected) or (ttypes[u] == TILE_BATTLE and eff[u] >= max_b_eff * 0.955)]
    dtop = [60] * n
    qt: deque[int] = deque(top_seeds)
    for us in top_seeds:
        dtop[us] = 0
    while qt:
        cu = qt.popleft()
        if dtop[cu] >= 59:
            continue
        for nb in adj[cu]:
            if nb in keep and dtop[nb] > dtop[cu] + 1:
                dtop[nb] = dtop[cu] + 1
                qt.append(nb)

    jit = [rng.uniform(-0.0004, 0.0004) if rng is not None else 0.0 for _ in range(n)]
    pq: list[tuple[float, int, int]] = []
    for u in keep:
        if u not in protected:
            sc_u = eff[u] + 0.0045 * (float(deg[u]) / 6.0) - 0.0002 * float(dtop[u]) + jit[u]
            heapq.heappush(pq, (sc_u, deg[u], u))

    while pq:
        _, ds, u = heapq.heappop(pq)
        if u not in keep or u in protected or deg[u] != ds:
            continue
        if tot_f <= rem_food and eff[u] >= sub_cut:
            break
        nbs = [nb for nb in adj[u] if (alive >> nb) & 1]
        k = len(nbs)
        ok_nc = k <= 1
        if not ok_nc:
            nb_s = set(nbs)
            vl = {nbs[0]}
            sl = [nbs[0]]
            while sl:
                x = sl.pop()
                for y in adj[x]:
                    if y in nb_s and y not in vl:
                        vl.add(y)
                        sl.append(y)
            if len(vl) == k:
                ok_nc = True
            elif cut_deg[u] != k:
                tm = alive & ~(1 << u)
                need = set(nbs[1:])
                vb = {nbs[0]}
                qb = deque([nbs[0]])
                while qb and need:
                    cu = qb.popleft()
                    for nb2 in adj[cu]:
                        if ((tm >> nb2) & 1) and nb2 not in vb:
                            vb.add(nb2)
                            need.discard(nb2)
                            qb.append(nb2)
                    if ttypes[cu] == TILE_PORTAL and (po := partners[cu]) >= 0:
                        if ((tm >> po) & 1) and po not in vb:
                            vb.add(po)
                            need.discard(po)
                            qb.append(po)
                if not need:
                    ok_nc = True
                else:
                    cut_deg[u] = k
        if ok_nc:
            keep.remove(u)
            alive &= ~(1 << u)
            tot_f -= cost[u]
            for nb in adj[u]:
                if nb in keep and nb not in protected:
                    deg[nb] -= 1
                    sc_n = eff[nb] + 0.0045 * (float(deg[nb]) / 6.0) - 0.0002 * float(dtop[nb]) + jit[nb]
                    heapq.heappush(pq, (sc_n, deg[nb], nb))

    return keep, pruned


def _execute_resweep_solid_hull(
    sim_in: FastSim,
    hull_set: set[int],
    pruned_set: set[int],
    f_shadow: float,
    *,
    defer_frac: float = 0.45,
    boundary_jitter: float = 0.8,
    rng: random.Random | None = None,
    tag: str = "op_macro_resweep",
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Execute a pure-model multi-team Merchant-First Warnsdorff resweep with tunable Watchtower timing."""
    m = sim_in.model
    sim = sim_in.clone()
    unlocked = [t for t in sim.teams if t.unlocked]
    if not unlocked:
        return None
    n = m.num_tiles
    rem_days = max(0, m.season_days - sim.day)
    max_ord_sup = max(
        (_unbiased_supply_saved(m, u, has_bagua=sim.has_bagua) for u in range(n) if m.tile_type[u] == TILE_BATTLE),
        default=50,
    )
    max_ord_wm = max(
        (int(m.resolve_wm_bonus_exp[u]) for u in range(n) if m.tile_type[u] == TILE_BATTLE),
        default=20,
    )
    # High-WM Boss/Training threshold derived strictly from model (`>= 2.5x` max ordinary battle WM bonus)
    hwm_cut = max(1, int(round(float(max_ord_wm) * 2.5)))
    sup_t0 = max(1, int(round(float(max_ord_sup) * 0.96)))
    wm_t0 = max(1, int(round(float(max_ord_wm) * 0.96)))

    wm_wt_all = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_WAR_MERIT]
    sup_wt_all = [u for u in m.watchtower_indices if m.watchtower_by_idx[u].buff_kind == BUFF_KIND_SUPPLY]
    hwm_all = [u for u in (*m.boss_indices, *m.training_indices) if int(m.resolve_wm_bonus_exp[u]) >= hwm_cut]
    managed_sp = set(wm_wt_all) | set(sup_wt_all) | set(hwm_all)
    resolvable = {
        u
        for u in hull_set
        if m.tile_type[u] not in (TILE_PORTAL, TILE_BARRIER)
        and u not in managed_sp
        and _tile_is_actionable(sim, u)
    }
    if not resolvable:
        sim = _harvest_endgame_frontier(sim)
        return sim.to_candidate(tag=tag) if sim.purchased_exp == m.purchase_exp else None
    top_ord = {
        u
        for u in range(n)
        if m.tile_type[u] == TILE_BATTLE and _unbiased_supply_saved(m, u, has_bagua=True) >= sup_t0
    }

    ap_cap = {t.team_id: t.ap + rem_days * m.daily_action_recovery + 12 for t in unlocked}
    crew_sets: dict[int, set[int]] = {t.team_id: set() for t in sim.teams}
    pq: list[tuple[float, int, int]] = []
    assigned: set[int] = set()
    tbias = {t.team_id: (rng.uniform(-boundary_jitter, boundary_jitter) if (rng and boundary_jitter > 0) else 0.0) for t in unlocked}
    for t in unlocked:
        bfs_t = sim.owned_bfs(t.tile_idx)
        bfs_t.setdefault(t.tile_idx, 0)
        for uo, d_otm in bfs_t.items():
            for nb in m.adj_indices[uo]:
                if nb in resolvable:
                    heapq.heappush(pq, (float(d_otm) * 0.60 + tbias[t.team_id], t.team_id, nb))
    while pq and len(assigned) < len(resolvable):
        pr, tid, u = heapq.heappop(pq)
        if u in assigned or len(crew_sets[tid]) >= ap_cap[tid]:
            continue
        assigned.add(u)
        crew_sets[tid].add(u)
        lp = float(len(crew_sets[tid])) / float(max(1, ap_cap[tid])) * 16.0
        for nb in m.adj_indices[u]:
            if nb in resolvable and nb not in assigned:
                jit = rng.uniform(0.0, boundary_jitter * 0.35) if (rng and boundary_jitter > 0) else 0.0
                heapq.heappush(pq, (pr + 1.0 + lp * 0.12 + jit, tid, nb))
    for u in resolvable - assigned:
        same_t = [t for t in unlocked if m.component_id[t.tile_idx] == m.component_id[u]]
        if same_t:
            crew_sets[min(same_t, key=lambda tm: len(crew_sets[tm.team_id])).team_id].add(u)

    plan_queues: dict[int, deque[int]] = {
        t.team_id: deque(_compile_connected_queues(m, t.tile_idx, sim.occupied_mask, crew_sets[t.team_id], rng=rng))
        for t in unlocked
    }
    unclaimed = resolvable - {u for q in plan_queues.values() for u in q}
    init_occ = sim.occupied_count
    tot_hull = max(1, len(resolvable))
    portal_hops: dict[int, int] = {t.team_id: 0 for t in unlocked}
    claim_pos: dict[int, tuple[int, int]] = {}
    was_buf: dict[int, bool] = {t.team_id: False for t in unlocked}
    team_popped_wt: dict[int, int] = {t.team_id: -1 for t in sim.teams}
    bridged_sp: set[int] = set()
    prot_bridge: set[int] = set()

    def _resweep_exact_scroll_tsp(
        team_obj: FastTeam,
        targets: list[int],
        w_map: dict[int, tuple[int, str]],
        f_set: set[int],
        uf: int,
        co: int,
    ) -> tuple[int, str] | None:
        if not targets:
            return None
        has_s = team_obj.has_buff(BUFF_KIND_SUPPLY)
        rem_c = team_obj.buff_remaining(BUFF_KIND_WAR_MERIT)
        if len(targets) > 7:
            targets = sorted(
                targets,
                key=lambda u: (
                    0 if m.grants_scroll[u] else 1,
                    w_map[u][0] if u in w_map else int(m.hex_dist[team_obj.tile_idx, u]) * co,
                ),
            )[:7]
        k = len(targets)
        max_take = min(k, max(1, rem_c))
        gr = [1 if m.grants_scroll[u] else 0 for u in targets]
        ch_l = [0 if m.tile_type[u] == TILE_TRAINING else m.challenge_food(u, has_bagua=sim.has_bagua, has_supply=has_s) for u in targets]
        inf_v = 10**9
        w0 = [
            (0 if w_map[u][1] == "CONTINUOUS_EXPANSION" else max(0, w_map[u][0] - uf))
            if (u in w_map and sim.food >= w_map[u][0] + ch_l[i])
            else inf_v
            for i, u in enumerate(targets)
        ]
        f0 = [(u in f_set and sim.food >= ch_l[i]) for i, u in enumerate(targets)]
        pw = [[int(m.hex_dist[targets[i], targets[j]]) * co for j in range(k)] for i in range(k)]
        ms = m.max_scrolls
        isc = sim.scrolls
        dp: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        for i in range(k):
            bt = 1 << i
            if w0[i] < inf_v:
                st = (bt, i, min(ms, isc + gr[i]))
                if st not in dp or w0[i] < dp[st][0]:
                    dp[st] = (w0[i], i, 0)
            if isc > 0 and f0[i]:
                st = (bt, i, min(ms, isc - 1 + gr[i]))
                if st not in dp or 0 < dp[st][0]:
                    dp[st] = (0, i, 1)
        cur_l = dp
        for _ in range(1, max_take):
            nxt_l: dict[tuple[int, int, int], tuple[int, int, int]] = {}
            for (mk, ls, sc_n), (csf, fi, ffl) in cur_l.items():
                for j in range(k):
                    if (mk >> j) & 1:
                        continue
                    nmk = mk | (1 << j)
                    stw = (nmk, j, min(ms, sc_n + gr[j]))
                    cw = csf + pw[ls][j]
                    if stw not in nxt_l or cw < nxt_l[stw][0]:
                        nxt_l[stw] = (cw, fi, ffl)
                    if sc_n > 0:
                        stf = (nmk, j, min(ms, sc_n - 1 + gr[j]))
                        if stf not in nxt_l or csf < nxt_l[stf][0]:
                            nxt_l[stf] = (csf, fi, ffl)
            if not nxt_l:
                break
            cur_l = nxt_l
        if not cur_l:
            return None
        _, (_, fi, ffl) = min(cur_l.items(), key=lambda kv: (kv[1][0], -kv[0][2], -m.resolve_wm_bonus_exp[targets[kv[1][1]]]))
        return targets[fi], ("fly" if ffl else "walk")

    def _claim_nearest_resweep_pocket(team_obj: FastTeam, avoid_mask: int, max_claim: int = 120) -> list[int]:
        cur_c = m.component_id[team_obj.tile_idx]
        wc_map = sim.reachable_walk_moves(team_obj.team_id)
        avail = {
            u for u in resolvable
            if m.component_id[u] == cur_c and _tile_is_actionable(sim, u) and not ((avoid_mask >> u) & 1)
        }
        if not avail:
            return []
        o_heads = {q[0] for otid, q in plan_queues.items() if otid != team_obj.team_id and q}
        best_s: tuple[int, int, int] | None = None
        for u in avail:
            if u in wc_map:
                cs = (wc_map[u][0], 1 if u in o_heads else 0, u)
                if best_s is None or cs < best_s:
                    best_s = cs
        if best_s is None:
            return []
        su = best_s[2]
        pk: set[int] = {su}
        qp: deque[int] = deque([su])
        while qp and len(pk) < max_claim:
            cu = qp.popleft()
            for nb in m.adj_indices[cu]:
                if nb in avail and nb not in pk:
                    pk.add(nb)
                    qp.append(nb)
                    if len(pk) >= max_claim:
                        break
        return _spine_last_pocket_order(m, pk, su, rng=rng)

    def _deduct_resweep_queues(owner_tid: int, claimed_seq: list[int]) -> None:
        if not claimed_seq:
            return
        cs = set(claimed_seq)
        unclaimed.difference_update(cs)
        for otid, oq in plan_queues.items():
            if otid == owner_tid:
                continue
            crew_sets.setdefault(otid, set()).difference_update(cs)
            if oq and any(x in cs for x in oq):
                plan_queues[otid] = deque(x for x in oq if x not in cs)

    while not sim.season_over:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        progressed = True
        guard = 0
        portals_today: set[tuple[int, int]] = set()
        while progressed and guard < 256:
            guard += 1
            progressed = False
            if (
                (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0)
                and sim.conquest_points < m.merchant_price
                and sim.occupied_count >= m.patrol_unlock_min_occupied
            ):
                sim.patrol()
            unocc_f, c_occ = (
                (m.bagua_move_unoccupied_food, m.bagua_move_occupied_food)
                if sim.has_bagua
                else (m.move_unoccupied_food, m.move_occupied_food)
            )
            prog = float(max(0, sim.occupied_count - init_occ)) / float(tot_hull)
            open_wm = [w for w in wm_wt_all if _tile_is_actionable(sim, w)]
            open_sup = [w for w in sup_wt_all if _tile_is_actionable(sim, w)]
            open_hwm = [u for u in hwm_all if _tile_is_actionable(sim, u)]
            exp_hwm = [u for u in open_hwm if any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u])]
            open_top = sum(1 for u in top_ord if _tile_is_actionable(sim, u))
            exp_top = sum(1 for u in top_ord if _tile_is_actionable(sim, u) and any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[u]))
            need_top = sum(m.watchtower_by_idx[w].charges for w in open_sup) + max(
                0, sum(m.watchtower_by_idx[w].charges for w in open_wm) - len(open_hwm)
            )

            late_s = sim.day >= max(1, m.season_days - 18)
            urg_s = sim.day >= max(1, m.season_days - 9)
            exp_hwm_s = set(exp_hwm)
            wm_half: dict[int, list[int]] = {w: [] for w in open_wm}
            for uh in open_hwm:
                if open_wm:
                    wm_half[min(open_wm, key=lambda w: int(m.portal_dist[w, uh]))].append(uh)
            ready_wm_s = {
                w
                for w in open_wm
                if urg_s
                or (
                    all(uh in exp_hwm_s for uh in wm_half.get(w, ()))
                    and (late_s or prog >= defer_frac or open_top <= need_top + 45)
                )
            }
            sup_ready = bool(open_sup) and (
                late_s or open_top <= need_top + 45 or (prog >= defer_frac and exp_top >= min(8, max(1, open_top)))
            )
            wm_ready = bool(ready_wm_s)
            any_wm = any(tm.unlocked and tm.has_buff(BUFF_KIND_WAR_MERIT) for tm in sim.teams)
            any_sup = any(tm.unlocked and tm.has_buff(BUFF_KIND_SUPPLY) for tm in sim.teams)
            res_wm = (
                sum(1 << u for u in open_hwm if not m.bagua_bit[u])
                if (sim.day <= m.season_days - 4 and (any_wm or open_wm))
                else 0
            )
            hold_wt = sum(1 << w for w in open_wm if w not in ready_wm_s) | (sum(1 << w for w in open_sup) if not sup_ready else 0)

            if sim.day >= max(1, m.season_days - 24):
                unbuf_l = [tm for tm in sim.teams if tm.unlocked and not tm.has_buff(BUFF_KIND_WAR_MERIT) and not tm.has_buff(BUFF_KIND_SUPPLY)]
                for uw in (*open_hwm, *open_wm, *open_sup):
                    if uw in bridged_sp or any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[uw]):
                        continue
                    same_u = [tm for tm in unbuf_l if m.component_id[tm.tile_idx] == m.component_id[uw]]
                    if not same_u:
                        continue
                    bridged_sp.add(uw)
                    own_t = min(same_u, key=lambda tm: int(m.hex_dist[tm.tile_idx, uw])).team_id
                    md = [-1] * n
                    mp = [-1] * n
                    q_br: deque[int] = deque()
                    for ui in range(n):
                        if (sim.occupied_mask >> ui) & 1 and m.component_id[ui] == m.component_id[uw]:
                            md[ui] = 0
                            q_br.append(ui)
                    hit_nb = -1
                    while q_br:
                        cu = q_br.popleft()
                        if cu in m.adj_indices[uw] and cu != uw:
                            hit_nb = cu
                            break
                        for nb in m.adj_indices[cu]:
                            if md[nb] < 0 and m.tile_type[nb] not in (TILE_BARRIER, TILE_PORTAL) and nb != uw:
                                md[nb] = md[cu] + 1
                                mp[nb] = cu
                                q_br.append(nb)
                    if hit_nb >= 0:
                        cx = hit_nb
                        q_own = plan_queues.setdefault(own_t, deque())
                        while cx >= 0 and not ((sim.occupied_mask >> cx) & 1):
                            if cx != uw:
                                q_own.appendleft(cx)
                                hull_set.add(cx)
                                prot_bridge.add(cx)
                            cx = mp[cx]

            for t in sorted(
                (tm for tm in sim.teams if tm.unlocked),
                key=lambda tm: (-(2 if tm.has_buff(BUFF_KIND_WAR_MERIT) else (1 if tm.has_buff(BUFF_KIND_SUPPLY) else 0)), -tm.ap, tm.team_id),
            ):
                tid = t.team_id
                if sim.can_resolve_current_tile(tid) and sim.resolve_current_tile(tid):
                    progressed = True
                    continue

                is_b_now = t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY)
                if was_buf.get(tid, False) and not is_b_now:
                    was_buf[tid] = False
                    qo = plan_queues.get(tid)
                    if qo:
                        while qo and not _tile_is_actionable(sim, qo[0]):
                            qo.popleft()
                        if qo and qo[0] not in m.adj_indices[t.tile_idx]:
                            unclaimed.update(u for u in qo if _tile_is_actionable(sim, u))
                            plan_queues[tid] = deque()
                            cre = _claim_nearest_resweep_pocket(t, res_wm | hold_wt, max_claim=110)
                            if cre:
                                _deduct_resweep_queues(tid, cre)
                                plan_queues[tid].extend(cre)
                                crew_sets.setdefault(tid, set()).update(cre)
                if is_b_now:
                    was_buf[tid] = True

                # 1. Buffed team: Scroll-Boss-First WM (Two-Tower Partitioned!) & Top-Tier Supply sweep
                if (t.has_buff(BUFF_KIND_WAR_MERIT) or t.has_buff(BUFF_KIND_SUPPLY)) and (sim.food >= unocc_f or sim.scrolls > 0):
                    has_wm_b = t.has_buff(BUFF_KIND_WAR_MERIT)
                    has_sup_b = t.has_buff(BUFF_KIND_SUPPLY)
                    if sim.scrolls > 0:
                        w_b, f_bl = sim.reachable_moves_combined(tid)
                        f_b = set(f_bl)
                    else:
                        w_b, f_b = sim.reachable_walk_moves(tid), set()
                    all_d = set(w_b) | f_b
                    loc_hwm = []
                    if has_wm_b:
                        anc_w = team_popped_wt.get(tid, -1)
                        anc_u = anc_w if anc_w >= 0 else t.tile_idx
                        for d in all_d:
                            if not (_tile_is_actionable(sim, d) and int(m.resolve_wm_bonus_exp[d]) >= hwm_cut and _team_can_admit(m, t, d)):
                                continue
                            if has_sup_b and m.tile_type[d] == TILE_TRAINING:
                                continue
                            if m.component_id[d] != m.component_id[t.tile_idx]:
                                continue
                            if open_wm:
                                da = int(m.portal_dist[anc_u, d])
                                d_ow = min(int(m.portal_dist[w, d]) for w in open_wm)
                                if da > 9 and d_ow + 3 < da:
                                    continue
                            loc_hwm.append(d)
                    if has_wm_b and loc_hwm:
                        tsp_pick = _resweep_exact_scroll_tsp(t, loc_hwm, w_b, f_b, unocc_f, c_occ)
                        if tsp_pick is not None:
                            ok_t = (
                                (sim.step_scroll(tid, tsp_pick[0]) and sim.resolve_current_tile(tid))
                                if tsp_pick[1] == "fly"
                                else (sim.step_walk(tid, tsp_pick[0]) and sim.resolve_current_tile(tid))
                            )
                            if ok_t:
                                progressed = True
                                continue
                    best_fly_b = -1
                    if has_wm_b and sim.scrolls > 0 and loc_hwm:
                        fc = []
                        for d in loc_hwm:
                            if d in f_b:
                                wo = (0 if w_b[d][1] == "CONTINUOUS_EXPANSION" else max(0, w_b[d][0] - unocc_f)) if d in w_b else 999999
                                if wo >= 4 * c_occ:
                                    chain_b = 10000 if (m.grants_scroll[d] and sim.scrolls < m.max_scrolls) else 0
                                    fc.append((chain_b + wo, int(m.resolve_wm_bonus_exp[d]), d))
                        if fc:
                            fc.sort(reverse=True)
                            best_fly_b = fc[0][2]
                    best_b: tuple[float, int, str] | None = None
                    allow_fb = (
                        (not has_wm_b)
                        or (not open_hwm)
                        or (not exp_hwm and bool(open_wm))
                        or (sim.day >= m.season_days - 9)
                        or (bool(open_wm) and (t.ap + m.daily_action_recovery) > m.max_action_storage)
                    )
                    for tier in ((0, 1) if allow_fb else (0,)):
                        for db in all_d:
                            ttb = m.tile_type[db]
                            if ttb in (TILE_PORTAL, TILE_BARRIER, TILE_CAMP, TILE_MERCHANT, TILE_WATCHTOWER) or not _tile_is_actionable(sim, db) or not _team_can_admit(m, t, db):
                                continue
                            if not has_wm_b and ((res_wm >> db) & 1):
                                continue
                            if has_sup_b and ttb == TILE_TRAINING:
                                continue
                            if ttb == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[db] is not None and t.trial_count >= m.max_trial_buffs_per_team:
                                continue
                            wmb = int(m.resolve_wm_bonus_exp[db]) if has_wm_b else 0
                            supsv = _unbiased_supply_saved(m, db, has_bagua=sim.has_bagua) if has_sup_b else 0
                            if tier == 0:
                                if has_wm_b and loc_hwm:
                                    if db not in loc_hwm:
                                        continue
                                elif has_wm_b and wmb < wm_t0:
                                    continue
                                if has_sup_b and not has_wm_b and supsv < sup_t0:
                                    continue
                            chb = 0 if ttb == TILE_TRAINING else m.challenge_food(db, has_bagua=sim.has_bagua, has_supply=has_sup_b)
                            if db == best_fly_b and sim.scrolls > 0 and db in f_b and sim.food >= chb:
                                is_sc = bool(m.grants_scroll[db] and sim.scrolls < m.max_scrolls)
                                has_cl_h = (not is_sc) and any(d2 in w_b and max(0, w_b[d2][0] - unocc_f) <= 3 * c_occ for d2 in loc_hwm if d2 != db)
                                if not has_cl_h:
                                    mcb, kindb = 0, "fly"
                                elif db in w_b and max(0, w_b[db][0] - unocc_f) <= 20 * c_occ and sim.food >= w_b[db][0] + chb:
                                    mcb, kindb = w_b[db][0], w_b[db][1]
                                else:
                                    continue
                            elif db in w_b:
                                wcb, wfb = w_b[db]
                                otmb = 0 if wfb == "CONTINUOUS_EXPANSION" else max(0, wcb - unocc_f)
                                if otmb <= (24 if (has_wm_b and wmb >= hwm_cut) else 8) * c_occ and sim.food >= wcb + chb:
                                    mcb, kindb = wcb, wfb
                                elif sim.scrolls > 0 and db in f_b and wmb >= hwm_cut and sim.food >= chb:
                                    mcb, kindb = 0, "fly"
                                else:
                                    continue
                            elif sim.scrolls > 0 and db in f_b and wmb >= hwm_cut and sim.food >= chb:
                                mcb, kindb = 0, "fly"
                            else:
                                continue
                            egb = float(m.resolve_exp(db, has_war_merit=has_wm_b))
                            if has_sup_b and not has_wm_b:
                                scb = egb - float(mcb + chb) * f_shadow + float(supsv - max(0, mcb - unocc_f)) * f_shadow * 2.8 + (14.0 if mcb == unocc_f else 0.0)
                            else:
                                scb = egb - float(mcb + chb) * f_shadow + float(wmb) * 2.5 + float(supsv) * f_shadow * 3.0 - float(max(0, mcb - unocc_f)) * 5.0
                            if m.grants_scroll[db] and sim.scrolls == 0:
                                scb += 800.0
                            if best_b is None or scb > best_b[0]:
                                best_b = (scb, db, kindb)
                        if best_b is not None:
                            break
                    if best_b is not None:
                        ok_bf = (
                            (sim.step_scroll(tid, best_b[1]) and sim.resolve_current_tile(tid))
                            if best_b[2] == "fly"
                            else (sim.step_walk(tid, best_b[1], family=best_b[2]) and sim.resolve_current_tile(tid))
                        )
                        if ok_bf:
                            progressed = True
                            continue
                    if has_wm_b and open_hwm and not open_wm and sim.day < m.season_days - 10:
                        continue

                # 2. Unbuffed: Ready Watchtower Pop + 0-OTM Opportunistic Gems
                if not t.has_buff(BUFF_KIND_WAR_MERIT) and not t.has_buff(BUFF_KIND_SUPPLY):
                    team_popped_wt[tid] = -1
                    rwts = (
                        ([w for w in open_wm if w in ready_wm_s and m.component_id[w] == m.component_id[t.tile_idx]] if (wm_ready and not any_wm) else [])
                        + ([w for w in open_sup if m.component_id[w] == m.component_id[t.tile_idx]] if (sup_ready and not any_sup) else [])
                    )
                    if (not any_sup) and open_sup and exp_top >= min(8, max(1, open_top)) and defer_frac <= 0.65:
                        for ws in open_sup:
                            if m.component_id[ws] == m.component_id[t.tile_idx] and ws not in rwts:
                                rwts.append(ws)
                    if rwts:
                        ww = sim.reachable_walk_moves(tid)
                        bw: tuple[int, int, str] | None = None
                        for wu in rwts:
                            if wu in ww and _team_can_admit(m, t, wu):
                                wcw, wfw = ww[wu]
                                chw = m.challenge_food(wu, has_bagua=sim.has_bagua, has_supply=False)
                                is_opp_s = (wu in open_sup) and (not sup_ready)
                                max_wo = (2 if is_opp_s else (32 if urg_s else (12 if late_s or open_top <= need_top + 40 else 4))) * c_occ
                                if wcw <= unocc_f + max_wo and sim.food >= wcw + chw:
                                    if bw is None or wcw < bw[0]:
                                        bw = (wcw, wu, wfw)
                        if bw is not None and sim.step_walk(tid, bw[1], family=bw[2]) and sim.resolve_current_tile(tid):
                            if m.watchtower_by_idx[bw[1]].buff_kind == BUFF_KIND_WAR_MERIT:
                                team_popped_wt[tid] = bw[1]
                            progressed = True
                            continue
                    if (sim.occupied_mask >> t.tile_idx) & 1:
                        aspec = -1
                        for nb in m.adj_indices[t.tile_idx]:
                            if not _tile_is_actionable(sim, nb) or not _team_can_admit(m, t, nb) or ((hold_wt >> nb) & 1) or ((res_wm >> nb) & 1):
                                continue
                            ttn = m.tile_type[nb]
                            if ttn == TILE_CAMP and sim.food >= unocc_f:
                                aspec = nb
                                break
                            if ttn == TILE_MERCHANT and sim.food >= unocc_f:
                                if sim.conquest_points < m.merchant_price and (sim.daily_patrol_flags > 0 or sim.patrol_flags > 0):
                                    sim.patrol()
                                if sim.conquest_points >= m.merchant_price:
                                    aspec = nb
                                    break
                        if aspec >= 0 and sim.step_walk(tid, aspec, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                            progressed = True
                            continue

                # 3. Clean Warnsdorff Queue + Zero-OTM Dominance
                q_t = plan_queues.setdefault(tid, deque())
                while q_t and not _tile_is_actionable(sim, q_t[0]):
                    q_t.popleft()
                avoid_q = (res_wm if not t.has_buff(BUFF_KIND_WAR_MERIT) else 0) | hold_wt
                rq = 0
                while q_t and ((avoid_q >> q_t[0]) & 1) and rq < len(q_t):
                    q_t.append(q_t.popleft())
                    rq += 1
                q_blocked = bool(q_t) and bool((avoid_q >> q_t[0]) & 1)

                if not q_t or q_blocked:
                    cur_c = m.component_id[t.tile_idx]
                    lrem = {u for u in unclaimed if m.component_id[u] == cur_c and _tile_is_actionable(sim, u) and not ((avoid_q >> u) & 1)}
                    if lrem:
                        nseq = _compile_connected_queues(m, t.tile_idx, sim.occupied_mask, lrem, rng=rng)
                        if nseq:
                            plan_queues[tid].extend(nseq)
                            unclaimed.difference_update(nseq)
                            progressed = True
                            continue
                    if claim_pos.get(tid) != (sim.day, t.tile_idx):
                        claim_pos[tid] = (sim.day, t.tile_idx)
                        cseq = _claim_nearest_resweep_pocket(t, avoid_q, max_claim=120)
                        if cseq:
                            _deduct_resweep_queues(tid, cseq)
                            plan_queues.setdefault(tid, deque()).extend(cseq)
                            crew_sets.setdefault(tid, set()).update(cseq)
                            progressed = True
                            continue
                    if m.portal_pairs and t.ap >= m.portal_action_cost and portal_hops.get(tid, 0) < 1:
                        walks_p = sim.reachable_walk_moves(tid)
                        has_loc = any(
                            u in hull_set and m.tile_type[u] not in (TILE_PORTAL, TILE_BARRIER)
                            and _tile_is_actionable(sim, u) and not ((avoid_q >> u) & 1) and wcu <= unocc_f + 5 * c_occ
                            for u, (wcu, _) in walks_p.items()
                        )
                        if not has_loc:
                            bp: tuple[int, int, str] | None = None
                            for pe, (wcp, wfp) in walks_p.items():
                                if wcp <= unocc_f + 10 * c_occ and m.tile_type[pe] == TILE_PORTAL and (po := m.portal_partner_idx[pe]) >= 0:
                                    gp = m.portal_group_idx[pe]
                                    if (tid, gp) in portals_today or sim.food < wcp:
                                        continue
                                    co = m.component_id[po]
                                    if co != cur_c:
                                        cnt = sum(1 for u in resolvable if m.component_id[u] == co and _tile_is_actionable(sim, u))
                                        if cnt >= 4 and (bp is None or cnt > bp[0]):
                                            bp = (cnt, pe, wfp)
                            if bp is not None and sim.step_walk(tid, bp[1], family=bp[2]) and sim.step_portal(tid):
                                portals_today.add((tid, m.portal_group_idx[bp[1]]))
                                portal_hops[tid] = portal_hops.get(tid, 0) + 1
                                progressed = True
                                continue
                    if sim.food >= unocc_f + 40 and (t.ap + t.buff_remaining(BUFF_KIND_SWIFT)) > 0:
                        wg = sim.reachable_walk_moves(tid)
                        bg: tuple[float, int, str] | None = None
                        for mo in (10 * c_occ, 24 * c_occ, 55 * c_occ):
                            for dg, (wcg, fg) in wg.items():
                                ttg = m.tile_type[dg]
                                if ttg in (TILE_PORTAL, TILE_BARRIER) or not _tile_is_actionable(sim, dg) or not _team_can_admit(m, t, dg) or ((avoid_q >> dg) & 1):
                                    continue
                                if ttg == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                    continue
                                if ttg == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[dg] is not None and t.trial_count >= m.max_trial_buffs_per_team:
                                    continue
                                if max(0, wcg - unocc_f) > mo:
                                    continue
                                chg = 0 if ttg in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dg, has_bagua=sim.has_bagua, has_supply=False)
                                if sim.food < wcg + chg:
                                    continue
                                rat = float(m.resolve_base_exp[dg]) / float(max(1, wcg + chg)) + (0.004 if dg in pruned_set else 0.0)
                                if bg is None or rat > bg[0]:
                                    bg = (rat, dg, fg)
                            if bg is not None:
                                break
                        if bg is not None and sim.step_walk(tid, bg[1], family=bg[2]) and sim.resolve_current_tile(tid):
                            progressed = True
                            continue
                    continue

                dest = q_t[0]
                if not _team_can_admit(m, t, dest):
                    continue
                tt = m.tile_type[dest]
                if tt == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                    if len(q_t) > 1:
                        q_t.append(q_t.popleft())
                    continue
                if tt == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[dest] is not None and t.trial_count >= m.max_trial_buffs_per_team:
                    q_t.popleft()
                    progressed = True
                    continue
                ch = 0 if tt in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(dest, has_bagua=sim.has_bagua, has_supply=False)
                if ((sim.occupied_mask >> t.tile_idx) & 1) and dest in m.adj_indices[t.tile_idx]:
                    if sim.food >= unocc_f + ch and sim.step_walk(tid, dest, family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                        q_t.popleft()
                        progressed = True
                        continue
                else:
                    ww = sim.reachable_walk_moves(tid)
                    wc_d = ww[dest][0] if dest in ww else (unocc_f + 30 * c_occ)
                    if wc_d >= unocc_f + 3 * c_occ and ((sim.occupied_mask >> t.tile_idx) & 1):
                        d_eff = float(m.resolve_base_exp[dest]) / float(max(1, wc_d + ch))
                        best_z: tuple[float, int] | None = None
                        for nbz in m.adj_indices[t.tile_idx]:
                            if nbz not in hull_set:
                                continue
                            ttz = m.tile_type[nbz]
                            if ttz in (TILE_PORTAL, TILE_BARRIER) or not _tile_is_actionable(sim, nbz) or not _team_can_admit(m, t, nbz) or ((avoid_q >> nbz) & 1):
                                continue
                            if ttz == TILE_MERCHANT and sim.conquest_points < m.merchant_price:
                                continue
                            if ttz == TILE_TRIAL and m.track_trial_buffs and m.trial_buff_id[nbz] is not None and t.trial_count >= m.max_trial_buffs_per_team:
                                continue
                            chz = 0 if ttz in (TILE_MERCHANT, TILE_TRAINING) else m.challenge_food(nbz, has_bagua=sim.has_bagua, has_supply=False)
                            if sim.food < unocc_f + chz:
                                continue
                            ez = float(m.resolve_base_exp[nbz]) / float(max(1, unocc_f + chz))
                            if ez > d_eff:
                                rdz = sum(1 for nb2 in m.adj_indices[nbz] if nb2 in hull_set and _tile_is_actionable(sim, nb2))
                                scz = ez * 100.0 - float(rdz) * 1.5
                                if best_z is None or scz > best_z[0]:
                                    best_z = (scz, nbz)
                        if best_z is not None and sim.step_walk(tid, best_z[1], family="CONTINUOUS_EXPANSION") and sim.resolve_current_tile(tid):
                            progressed = True
                            continue
                    if dest in ww:
                        wc = ww[dest][0]
                        is_mk = dest in prot_bridge or tt in (TILE_CAMP, TILE_TRAINING, TILE_BOSS, TILE_WATCHTOWER)
                        if sim.scrolls > 0 and (not open_hwm) and wc >= unocc_f + 7 * c_occ and sim.food >= ch:
                            _, fly_e = sim.reachable_moves_combined(tid)
                            if dest in fly_e and sim.step_scroll(tid, dest) and sim.resolve_current_tile(tid):
                                q_t.popleft()
                                progressed = True
                                continue
                        if wc > unocc_f + (16 if is_mk else 11) * c_occ:
                            q_t.popleft()
                            progressed = True
                            continue
                        if sim.food >= wc + ch and sim.step_walk(tid, dest, family=ww[dest][1]) and sim.resolve_current_tile(tid):
                            q_t.popleft()
                            progressed = True
                            continue
                    elif not any((sim.occupied_mask >> nb) & 1 for nb in m.adj_indices[dest]):
                        q_t.popleft()
                        progressed = True

        if sim.day >= m.season_days and sim.food >= min(m.move_unoccupied_food, m.bagua_move_unoccupied_food):
            sim = _harvest_endgame_frontier(sim)
            break
        if sim.weekly_pool:
            nall = m.level_for_exp(sim.exp + sum(sim.weekly_pool))
            if (
                (sim.day >= m.season_days)
                or ((sim.day + 1) in m.weekly_refresh_days)
                or any(tid_u > 0 and sim.level < ulv <= nall for tid_u, ulv in m.team_unlock_levels)
                or (m.daily_food_for_level(nall) > m.daily_food_for_level(sim.level))
            ):
                best_t = max(
                    (tm for tm in sim.teams if tm.unlocked),
                    key=lambda tm: (int(m.hex_dist[m.start_idx, tm.tile_idx]), -tm.team_id),
                    default=sim.teams[0],
                )
                sim.select_team(best_t.team_id)
                for amt in sorted(sim.weekly_pool):
                    sim.claim_weekly(amt)
        if sim.daily_patrol_flags > 0:
            sim.patrol()
        sim.end_day()

    if not sim.season_over:
        sim = _harvest_endgame_frontier(sim)
    if not sim.season_over:
        sim.close_season()
    return sim.to_candidate(tag=tag) if sim.purchased_exp == m.purchase_exp else None


def post_bagua_macro_resweep(
    model: SeasonModel,
    candidate: RouteCandidate,
    budget: SearchBudget,
    *,
    cut_day: int | None = None,
    rng: random.Random | None = None,
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Cross-valley post-Bagua / pre-Watchtower solid-hull macro resweep (Layer 2, zero L3 imports).

    Cuts at `bagua_day + 1` (and/or the earliest post-Camp-Stage-2 / pre-Watchtower pivot derived
    dynamically from `model`), rebuilds a Lv1/Lv2-peeled exact-budget solid hull purely from
    `SeasonModel`, and sweeps across multiple Watchtower deferral fractions `(0.0, 0.30, 0.55, 0.72)`
    and Voronoi boundary seeds to escape high-OTM local basins."""
    if model.season_days < 6:
        return None
    eff_rng = rng or random.Random(0)
    all_ev = extract_route_resolutions(model, candidate.lines)

    cut_days: list[int] = []
    if cut_day is not None:
        cut_days.append(max(2, min(model.season_days - 3, int(cut_day))))
    else:
        wt_set = {
            w
            for w in model.watchtower_indices
            if model.watchtower_by_idx[w].buff_kind in (BUFF_KIND_WAR_MERIT, BUFF_KIND_SUPPLY)
        }
        first_wt_day = min((dy for dy, _, idx, _ in all_ev if idx in wt_set), default=None)
        if first_wt_day is not None and 2 <= first_wt_day <= model.season_days - 4:
            cut_days.append(first_wt_day)
        if len(model.camp_stages) >= 2:
            st2_cut = max(2, min(model.season_days - 4, int(model.camp_stages[1].day_end) + 1))
            if st2_cut not in cut_days:
                cut_days.append(st2_cut)
        if candidate.bagua_day is not None:
            bg_cut = max(2, min(model.season_days - 4, candidate.bagua_day + 1))
            if bg_cut not in cut_days:
                cut_days.append(bg_cut)
        if not cut_days:
            cut_days.append(max(2, min(model.season_days - 3, model.season_days // 4)))

    defer_choices = (0.30, 0.55, 0.72, 0.0)
    best_out: RouteCandidate | None = None
    trial_cap = max(2, min(4, budget.macro_candidates_per_iter))
    trials_run = 0
    defer_offset = eff_rng.randrange(len(defer_choices))

    for d_c in cut_days:
        if trials_run >= trial_cap or (deadline is not None and time.perf_counter() >= deadline):
            break
        try:
            sim_pre = replay_route_lines(model, candidate.lines, stop_before_day=d_c)
        except ValueError:
            continue
        f_sh = _unbiased_marginal_food_shadow(sim_pre)
        for t_i in range(2):
            if trials_run >= trial_cap or (deadline is not None and time.perf_counter() >= deadline):
                break
            d_frac = defer_choices[(defer_offset + trials_run) % len(defer_choices)]
            slack_v = 0.965 + 0.018 * float(t_i)
            hull_s, pruned_s = _build_unbiased_solid_hull(
                sim_pre, f_sh, budget_slack=slack_v, peel_ratio=0.96, rng=eff_rng
            )
            if len(hull_s) < 4:
                continue
            cand_r = _execute_resweep_solid_hull(
                sim_pre,
                hull_s,
                pruned_s,
                f_sh,
                defer_frac=d_frac,
                boundary_jitter=0.6 + 0.5 * float(t_i),
                rng=eff_rng,
                tag=f"op_resweep_d{d_c}_t{int(round(d_frac * 100))}",
                deadline=None,
            )
            trials_run += 1
            if cand_r is not None and (best_out is None or cand_r.rank_key > best_out.rank_key):
                best_out = cand_r

    if best_out is not None and (deadline is None or time.perf_counter() < deadline):
        opt_r = optimize_route_otm_and_scrolls(model, best_out, budget=budget, deadline=deadline)
        pol_r = surgical_leaf_swap_and_graft(model, opt_r, budget=budget, rng=eff_rng, deadline=deadline)
        if pol_r.rank_key > best_out.rank_key:
            best_out = replace(pol_r, tag=best_out.tag)
    return best_out


def recombine_routes(
    model: SeasonModel,
    parent_a: RouteCandidate,
    parent_b: RouteCandidate,
    cut_day: int,
    budget: SearchBudget,
    *,
    deadline: float | None = None,
) -> RouteCandidate | None:
    """Backward-compatible entry point delegating to `cross_topology_crossover`."""
    return cross_topology_crossover(
        model, parent_a, parent_b, budget, cut_day=cut_day, deadline=deadline
    )


__all__ = [
    "TopologyFingerprint",
    "corridor_block_destroy_repair",
    "cross_topology_crossover",
    "jaccard_distance",
    "post_bagua_macro_resweep",
    "recombine_routes",
    "route_topology_fingerprint",
    "territory_boundary_repartition",
]
