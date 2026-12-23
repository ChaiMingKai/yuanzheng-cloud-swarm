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
from solver.fast_sim import FastSim, replay_route_lines
from solver.model import (
    BUFF_KIND_SUPPLY,
    BUFF_KIND_SWIFT,
    BUFF_KIND_WAR_MERIT,
    RouteCandidate,
    SeasonModel,
    TILE_BARRIER,
    TILE_CAMP,
    TILE_MERCHANT,
    TILE_PORTAL,
    TILE_TRAINING,
    TILE_TRIAL,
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
        non_merch = [nb for nb in unvis if m.tile_type[nb] != TILE_MERCHANT]
        pool = non_merch if non_merch else unvis
        nxt = min(
            pool,
            key=lambda v: (
                rem_deg[v],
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
        tip_b = 3 if m.tile_type[u] == TILE_MERCHANT else 0
        if not chs:
            height[u] = 1 + tip_b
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
            ordered_chs = sorted(chs, key=lambda c: (height[c], sub_size[c], c))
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
    crew_sets: dict[int, set[int]] = {t.team_id: set() for t in unlocked}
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
    "recombine_routes",
    "route_topology_fingerprint",
    "territory_boundary_repartition",
]
