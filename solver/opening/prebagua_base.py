"""Universal v4 Map-Agnostic Pre-Bagua Opening Portfolio Generator.

100% map-agnostic — zero hardcoded tile coordinates.
Upgrades over v3:
  1. Sector-Aligned WM Tower Assignment: each team's Phase-A paving ends RIGHT AT its
     assigned WM tower (`wm1` or `wm2`), cutting Pre-Bagua WM OTM by >50%.
  2. Free-Refill Scroll & Close-Only WM Variants (`wm1_close_only`, `wm2_aligned`, `wm0_fast`):
     automatically adapts when one badge boss is far from WM towers.
  3. True Marginal-Cost Pre-Bagua Pathing + Supply-Chain Protection + Stage-1 On-Path Camps.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from solver.core.model import MapModel, SimSession


@dataclass(frozen=True)
class PreBaguaVariant:
    name: str
    use_swift_towers: bool
    use_shortcut_portals: bool
    wm_count: int                  # 0, 1, or 2 WM towers taken right before badge-boss harvest
    wm_pick_idx: int               # when wm_count == 1, which ranked WM tower (0 or 1)
    max_boss_wm_dist: int          # only hold badge bosses within this graph dist of chosen WM tower(s) (999=all)
    use_scroll_far_boss: bool      # use Scroll #1 for farthest held badge boss if occ OTM >= 120f
    keep_t0_nearside: bool         # keep T0 on near-side of primary portal for near Stage-1 camps
    prefer_merchants: bool = True


def _prebagua_weight_fn(mm: MapModel, *, prefer_merch: bool = True, avoid: set[int] = frozenset()):
    sup_res = mm.supply_reserved_tiles

    def w(v: int, is_occ: bool) -> float:
        if is_occ:
            return 10.0  # pre-Bagua OTM step = 10f
        if v in avoid:
            return 1e6
        t = mm.d.tiles[v]
        tx = float(mm.pre_tax[v])
        sup_pen = 16.0 if v in sup_res else 0.0
        if t.type == 302 and prefer_merch:
            return max(4.0, 20.0 + tx + sup_pen)
        if t.type == 306:
            return 2.0  # Stage-1 camp pays +300f & +1 AP immediately!
        if t.type == 305:
            return 42.0 + tx
        ev_pen = max(0.0, (mm.marginal_ev_cutoff - mm.ev_ratio[v]) * mm.post_cost[v] * 2.2) if t.type == 201 else 0.0
        return 40.0 + tx + ev_pen + sup_pen
    return w


def _find_primary_portal_and_swift(mm: MapModel, variant: PreBaguaVariant) -> tuple[list[int], tuple[int, int] | None]:
    d_start = mm.bfs_dist(mm.start_tile, use_tp=False)
    best_portal: tuple[float, int, int] | None = None
    if variant.use_shortcut_portals:
        for a, b in mm.portal_pairs:
            for pa, pb in ((a, b), (b, a)):
                if mm.mg.component_of[pa] != mm.start_comp:
                    continue
                da = d_start.get(pa, 999)
                if da > 38:
                    continue
                db_map = mm.bfs_dist(pb, use_tp=False)
                gains = [
                    d_start.get(bg, 999) - (da + db_map[bg])
                    for bg in mm.badges
                    if bg in db_map and (da + db_map[bg]) < d_start.get(bg, 999)
                ]
                if gains:
                    avg_g = sum(gains) / len(mm.badges)
                    if avg_g >= 2.5 and (best_portal is None or avg_g > best_portal[0]):
                        best_portal = (avg_g, pa, pb)

    portal_pair = (best_portal[1], best_portal[2]) if best_portal else None
    anchor_dst = portal_pair[0] if portal_pair else min(mm.badges, key=lambda b: d_start.get(b, 999))
    base_d = d_start.get(anchor_dst, 999)

    swift_list: list[int] = []
    if variant.use_swift_towers:
        cands = []
        for wt, cnt in mm.swift_towers:
            if mm.mg.component_of[wt] != mm.start_comp:
                continue
            d1 = d_start.get(wt, 999)
            d2 = mm.bfs_dist(wt, use_tp=False).get(anchor_dst, 999)
            if d1 <= 26 and (d1 + d2) <= base_d + cnt + 5:
                cands.append((d1, wt, cnt))
        cands.sort()
        cur = mm.start_tile
        for _, wt, cnt in cands:
            d_c_dst = mm.bfs_dist(cur, use_tp=False).get(anchor_dst, 999)
            d_c_wt = mm.bfs_dist(cur, use_tp=False).get(wt, 999)
            d_wt_dst = mm.bfs_dist(wt, use_tp=False).get(anchor_dst, 999)
            if d_c_wt + d_wt_dst <= d_c_dst + cnt + 3:
                swift_list.append(wt)
                cur = wt
    return swift_list, portal_pair


def _order_chain_from_hub(mm: MapModel, hub: int, nodes: list[int], end_at: int | None = None) -> list[int]:
    """Order `nodes` starting from `hub`, optionally finishing at `end_at` so team stops right next to its WM tower."""
    left = [u for u in nodes if u != end_at]
    cur = hub
    seq = []
    while left:
        nxt = min(left, key=lambda u: mm.bfs_dist(cur, True).get(u, 999))
        seq.append(nxt)
        left.remove(nxt)
        cur = nxt
    if end_at is not None and end_at in nodes:
        seq.append(end_at)
    return seq


def _build_single_prebagua(mm: MapModel, variant: PreBaguaVariant) -> tuple[SimSession | None, dict[str, Any]]:
    sim = SimSession(mm)
    avoid_init = set(mm.bosses) | set(mm.trainings) | {w for w, _ in mm.wm_towers} | {w for w, _ in mm.supply_towers}
    wfn = _prebagua_weight_fn(mm, prefer_merch=variant.prefer_merchants, avoid=avoid_init)

    swift_list, portal_pair = _find_primary_portal_and_swift(mm, variant)
    milestones = list(swift_list)
    if portal_pair:
        milestones.extend([portal_pair[0], portal_pair[1]])

    trunk = [mm.start_tile]
    cur = mm.start_tile
    for nxt in milestones:
        if cur in mm.portals and mm.portals[cur] == nxt:
            trunk.append(nxt)
            cur = nxt
            continue
        seg = mm.shortest_path_weighted(cur, nxt, weight_fn=wfn, avoid=avoid_init)
        if not seg:
            return None, {"variant": variant.name, "error": f"trunk {cur}->{nxt}"}
        trunk.extend(seg[1:])
        cur = nxt

    if len(trunk) < 12:
        non_boss = [b for b in mm.badges if b not in mm.bosses]
        hub0 = min(non_boss or mm.badges, key=lambda b: mm.bfs_dist(cur, True).get(b, 999))
        seg = mm.shortest_path_weighted(cur, hub0, weight_fn=wfn, avoid=avoid_init, allow_tp=True)
        if seg:
            trunk.extend(seg[1:])

    def walk_trunk_day(tid: int, idx: int) -> int:
        while idx < len(trunk):
            u = trunk[idx]
            prev = sim.s.team(tid).tile_id
            if prev in mm.portals and mm.portals[prev] == u:
                if not sim.fixed_teleport(tid, prev, wait_days_if_needed=False):
                    break
                idx += 1
                continue
            if u in sim.s.occupied_tiles:
                if not sim.move_to_occupied(tid, u, wait_days_if_needed=False):
                    break
                idx += 1
                continue
            ap_need = int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)
            if ap_need > 0 and sim.team_ap_avail(tid) < ap_need:
                break
            if mm.d.tiles[u].type == 302 and sim.s.conquest_points < mm.merchant_price:
                sim.patrol_if_needed()
                if sim.s.conquest_points < mm.merchant_price:
                    break
            if not sim.move_and_resolve(tid, u, wait_days_if_needed=False):
                break
            idx += 1
        return idx

    # Day-1 3-Team Frontier Relay!
    idx = 1
    idx = walk_trunk_day(0, idx)
    from solver.core.economics import purchase_to_threshold
    from solver.opening.steiner_milp import _day1_unlock_amounts
    first, second = _day1_unlock_amounts(mm)
    if sim.s.exp + mm.purchase_exp < second:
        return None, {"variant": variant.name, "error": "teams_locked"}
    buy = purchase_to_threshold(sim, first)
    if buy:
        sim.buy_level(0, buy)
    idx = walk_trunk_day(1, idx)
    if sim.purchased < mm.purchase_exp:
        sim.buy_level(1, mm.purchase_exp - sim.purchased)
    idx = walk_trunk_day(2, idx)

    while idx < len(trunk) and sim.s.day <= 5:
        idx = walk_trunk_day(2, idx)
        if idx < len(trunk):
            sim.end_day()

    hub = sim.s.team(2).tile_id
    d_hub = mm.bfs_dist(hub, use_tp=True)

    # Rank WM towers by total distance to badge bosses
    wm_ranked = []
    for wt, cnt in mm.wm_towers:
        dw = mm.bfs_dist(wt, use_tp=True)
        sum_bd = sum(dw.get(b, 999) for b in mm.badge_bosses)
        min_bd = min((dw.get(b, 999) for b in mm.badge_bosses), default=999)
        wm_ranked.append((sum_bd, min_bd, d_hub.get(wt, 999), wt, cnt))
    wm_ranked.sort()

    if variant.wm_count == 0 or not wm_ranked:
        chosen_wms: list[int] = []
    elif variant.wm_count == 1:
        pick = min(variant.wm_pick_idx, len(wm_ranked) - 1)
        chosen_wms = [wm_ranked[pick][3]]
    else:
        chosen_wms = [x[3] for x in wm_ranked[:2]]

    # Determine which badge bosses will be HELD for WM vs captured directly!
    held_bosses: set[int] = set()
    if chosen_wms:
        for b in mm.badge_bosses:
            min_d = min(mm.bfs_dist(wt, use_tp=True).get(b, 999) for wt in chosen_wms)
            if min_d <= variant.max_boss_wm_dist:
                held_bosses.add(b)
        if not held_bosses:
            chosen_wms = []

    rem_badges = [b for b in mm.badges if b not in sim.s.occupied_tiles]
    badge_teams = [2, 1] if (variant.keep_t0_nearside and portal_pair is not None) else [2, 1, 0]

    # Sector-aligned assignment:
    #   - Cluster badges + chosen_wms around angular sectors from hub, AND ensure each chosen WM tower
    #     is at the END of its team's Phase-A queue (so the team arrives RIGHT NEXT TO its WM tower at 0 OTM!)
    t_kind: dict[int, str] = {}
    for b in rem_badges:
        t_kind[b] = "PAVE_ADJ" if b in held_bosses else "CAP"
    for wt in chosen_wms:
        t_kind[wt] = "PAVE_ADJ"

    hr, hc = mm.d.tiles[hub].row, mm.d.tiles[hub].col
    all_pts = list(rem_badges)
    ang = sorted([(math.atan2(mm.d.tiles[u].row - hr, mm.d.tiles[u].col - hc), u) for u in all_pts])
    n = len(ang)
    gaps = [((ang[(i + 1) % n][0] + (2 * math.pi if i == n - 1 else 0.0)) - ang[i][0], (i + 1) % n) for i in range(n)]
    start_i = max(gaps)[1]
    ord_b = [ang[(start_i + j) % n][1] for j in range(n)]

    k = len(badge_teams)
    buckets: dict[int, list[int]] = {tid: [] for tid in badge_teams}
    base_sz, rem_sz = n // k, n % k
    pos_i = 0
    for idx_t, tid in enumerate(badge_teams):
        sz = base_sz + (1 if idx_t < rem_sz else 0)
        buckets[tid] = ord_b[pos_i : pos_i + sz]
        pos_i += sz

    # Assign each chosen WM tower to the distinct badge_team whose bucket is spatially closest to that WM tower!
    wm_team_end: dict[int, int] = {}
    used_wt_teams: set[int] = set()
    for wt in chosen_wms:
        dw = mm.bfs_dist(wt, use_tp=True)
        cands = [tid for tid in badge_teams if tid not in used_wt_teams]
        best_t = min(cands, key=lambda tid: min((dw.get(b, 999) for b in buckets[tid]), default=999))
        buckets[best_t].append(wt)
        wm_team_end[best_t] = wt
        used_wt_teams.add(best_t)

    team_tasks: dict[int, list[tuple[str, int]]] = {0: [], 1: [], 2: []}
    if portal_pair:
        pa, pb = portal_pair
        for tid in badge_teams:
            pos = sim.s.team(tid).tile_id
            if pos != pb and mm.bfs_dist(pos, False).get(pa, 999) <= 22:
                if d_hub.get(rem_badges[0], 999) < mm.bfs_dist(pos, False).get(rem_badges[0], 999):
                    team_tasks[tid].append(("TP", pa))

    for tid in badge_teams:
        seq = _order_chain_from_hub(mm, hub, buckets[tid], end_at=wm_team_end.get(tid))
        for u in seq:
            team_tasks[tid].append((t_kind[u], u))

    if 0 not in badge_teams:
        pos0 = sim.s.team(0).tile_id
        d0 = mm.bfs_dist(pos0, use_tp=False)
        near_camps = sorted([c for c in mm.camps if d0.get(c, 999) <= 26 and c not in sim.s.occupied_tiles], key=lambda c: d0[c])
        for c in near_camps[:3]:
            team_tasks[0].append(("CAP", c))
        near_trains = sorted([u for u in mm.trainings if d0.get(u, 999) <= 32 and u not in sim.s.occupied_tiles], key=lambda u: d0[u])
        for u in near_trains[:1]:
            team_tasks[0].append(("PAVE_ADJ", u))

    q_idx = {0: 0, 1: 0, 2: 0}
    cur_path: dict[int, list[int]] = {0: [], 1: [], 2: []}
    avoid_global = (set(mm.bosses) - (set(mm.badge_bosses) - held_bosses)) | set(mm.trainings) | {w for w, _ in mm.wm_towers} | {w for w, _ in mm.supply_towers}

    def phase_a_complete() -> bool:
        occ = sim.s.occupied_tiles
        for b in mm.badges:
            if b in held_bosses:
                if not any(nb in occ for nb in mm.G.neighbors(b)):
                    return False
            else:
                if b not in occ:
                    return False
        for wt in chosen_wms:
            if wt not in occ and not any(nb in occ for nb in mm.G.neighbors(wt)):
                return False
        return True

    max_days = 14
    while not sim.eng.has_bagua(sim.s) and not phase_a_complete() and sim.s.day <= max_days:
        tp_today: set[tuple[int, int]] = set()
        for _ in range(45):
            prog = False
            for tid in (2, 1, 0):
                if sim.eng.has_bagua(sim.s) or phase_a_complete():
                    break
                while q_idx[tid] < len(team_tasks[tid]):
                    kind, tgt = team_tasks[tid][q_idx[tid]]
                    occ = sim.s.occupied_tiles
                    if kind == "CAP" and tgt in occ:
                        q_idx[tid] += 1
                        cur_path[tid] = []
                        continue
                    if kind == "PAVE_ADJ" and (tgt in occ or any(nb in occ for nb in mm.G.neighbors(tgt))):
                        q_idx[tid] += 1
                        cur_path[tid] = []
                        continue
                    if kind == "TP":
                        pb = mm.portals[tgt]
                        pos = sim.s.team(tid).tile_id
                        if pos == pb or mm.bfs_dist(pos, False).get(pb, 999) < mm.bfs_dist(pos, False).get(tgt, 999):
                            q_idx[tid] += 1
                            cur_path[tid] = []
                            continue
                    break
                if q_idx[tid] >= len(team_tasks[tid]):
                    continue
                kind, tgt = team_tasks[tid][q_idx[tid]]
                occ = sim.s.occupied_tiles
                pos = sim.s.team(tid).tile_id

                if kind == "TP":
                    if tgt in occ and (tid, tgt) not in tp_today:
                        if sim.fixed_teleport(tid, tgt, wait_days_if_needed=False):
                            tp_today.add((tid, tgt))
                            tp_today.add((tid, mm.portals[tgt]))
                            q_idx[tid] += 1
                            cur_path[tid] = []
                            prog = True
                    continue

                if not cur_path[tid]:
                    av = set(avoid_global) - ({tgt} if kind == "CAP" else set())
                    w = _prebagua_weight_fn(mm, prefer_merch=variant.prefer_merchants, avoid=av)
                    p = mm.shortest_path_weighted(pos, tgt, weight_fn=w, occupied=occ, avoid=av, allow_tp=True)
                    if p and kind == "PAVE_ADJ":
                        p = p[:-1]
                    if not p or len(p) < 2:
                        continue
                    cur_path[tid] = p[1:]

                while cur_path[tid]:
                    nxt = cur_path[tid][0]
                    pos = sim.s.team(tid).tile_id
                    if nxt == pos:
                        cur_path[tid].pop(0)
                        continue
                    if pos in mm.portals and mm.portals[pos] == nxt:
                        if (tid, pos) in tp_today:
                            break
                        if sim.fixed_teleport(tid, pos, wait_days_if_needed=False):
                            tp_today.add((tid, pos))
                            tp_today.add((tid, nxt))
                            cur_path[tid].pop(0)
                            prog = True
                        break
                    if nxt in occ:
                        if len(cur_path[tid]) >= 2 and nxt in mm.portals and mm.portals[nxt] == cur_path[tid][1]:
                            if (tid, nxt) in tp_today:
                                break
                            if sim.fixed_teleport(tid, nxt, wait_days_if_needed=False):
                                tp_today.add((tid, nxt))
                                tp_today.add((tid, cur_path[tid][1]))
                                cur_path[tid].pop(0)
                                cur_path[tid].pop(0)
                                prog = True
                            break
                        cur_path[tid].pop(0)
                        continue
                    if nxt != tgt:
                        adj_camp = [v for v in mm.G.neighbors(pos) if v not in occ and mm.d.tiles[v].type == 306]
                        if adj_camp and sim.can_afford_now(tid, adj_camp[0]):
                            if sim.move_and_resolve(tid, adj_camp[0], wait_days_if_needed=False):
                                prog = True
                                break
                    if sim.can_afford_now(tid, nxt):
                        if sim.move_and_resolve(tid, nxt, wait_days_if_needed=False):
                            cur_path[tid].pop(0)
                            prog = True
                        break
                    break
            if not prog or sim.eng.has_bagua(sim.s) or phase_a_complete():
                break
        if not sim.eng.has_bagua(sim.s) and not phase_a_complete():
            if sim.s.day >= max_days:
                break
            sim.end_day()

    # Phase B: Sector-Aligned Zero-Waste WM Harvest of Held Badge Bosses!
    if chosen_wms and not sim.eng.has_bagua(sim.s):
        wm_owners: list[tuple[int, int]] = []
        used_t: set[int] = set()
        for wt in chosen_wms:
            # Prefer team that ended its Phase-A right at `wt`!
            pref = next((t for t, w_e in wm_team_end.items() if w_e == wt and t not in used_t), None)
            if pref is not None:
                best_t = pref
            else:
                cands = [tid for tid in badge_teams if tid not in used_t] or [tid for tid in (0, 1, 2) if tid not in used_t]
                best_t = min(cands, key=lambda tid: sim.occ_portal_plan(sim.s.team(tid).tile_id, wt)[0])
            wm_owners.append((best_t, wt))
            used_t.add(best_t)

        for tid, wt in wm_owners:
            if wt not in sim.s.occupied_tiles:
                if not sim.execute_occ_portal_capture(tid, wt, wait_days_if_needed=True):
                    return None, {"variant": variant.name, "error": f"wm_cap {wt}"}

        wm_tids = [tid for tid, _ in wm_owners]
        while not sim.eng.has_bagua(sim.s) and sim.s.day <= max_days + 2:
            rem_bb = [b for b in sorted(held_bosses) if b not in sim.s.occupied_tiles]
            if not rem_bb:
                break
            best_pair = None
            for tid in wm_tids:
                pos = sim.s.team(tid).tile_id
                for b in rem_bb:
                    c, _ = sim.occ_portal_plan(pos, b)
                    if best_pair is None or c < best_pair[0]:
                        best_pair = (c, tid, b)
            assert best_pair is not None
            c_min, tid, b = best_pair
            if variant.use_scroll_far_boss and sim.s.teleport_scrolls > 0 and c_min >= 130:
                if not sim.scroll_and_resolve(tid, b, wait_days_if_needed=True):
                    return None, {"variant": variant.name, "error": f"scroll_bb {b}"}
            else:
                if not sim.execute_occ_portal_capture(tid, b, wait_days_if_needed=True):
                    return None, {"variant": variant.name, "error": f"walk_bb {b}"}

    if not sim.eng.has_bagua(sim.s):
        return None, {
            "variant": variant.name,
            "failed": True,
            "day": sim.s.day,
            "badges": len(set(mm.d.medals["themes"]["1"]["badge_ids"]) & sim.s.collected_badges),
        }

    meta = {
        "variant": variant.name,
        "bagua_day": sim.s.day,
        "occ_at_bagua": len(sim.s.occupied_tiles),
        "food_at_bagua": sim.s.food,
        "otm_at_bagua": sim.total_otm,
        "wm_at_bagua": sim.wm_gained,
        "wm_rem_at_bagua": sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams),
        "camp_at_bagua": sim.camp_food_gained,
        "scrolls_left": sim.s.teleport_scrolls,
    }
    return sim, meta


def generate_prebagua_portfolio(mm: MapModel) -> list[tuple[SimSession, dict[str, Any]]]:
    variants = [
        # 2-WM Sector-Aligned Pave-Before-WM (lowest pre-Bagua WM OTM!)
        PreBaguaVariant("wm2_align_sc_nosw_3t", False, True, 2, 0, 999, True, False),
        PreBaguaVariant("wm2_align_nosc_nosw_3t", False, True, 2, 0, 999, False, False),
        PreBaguaVariant("wm2_align_sc_sw_3t", True, True, 2, 0, 999, True, False),
        # 1-WM Pave-Before-WM (ALL badge bosses vs CLOSE-ONLY badge bosses -> 2 free Paver teams!)
        PreBaguaVariant("wm1_idx0_all_sc_3t", False, True, 1, 0, 999, True, False),
        PreBaguaVariant("wm1_idx0_all_nosc_3t", False, True, 1, 0, 999, False, False),
        PreBaguaVariant("wm1_idx0_close18_3t", False, True, 1, 0, 19, False, False),
        PreBaguaVariant("wm1_idx1_close12_3t", False, True, 1, 1, 12, False, False),
        PreBaguaVariant("wm1_idx0_all_sc_2t", False, True, 1, 0, 999, True, True),
        # 0-WM Fast Bagua (earliest D9, minimal Pre-Bagua OTM, all 20 WM saved for Post-Bagua!)
        PreBaguaVariant("wm0_fast_nosw_3t", False, True, 0, 0, 999, False, False),
        PreBaguaVariant("wm0_fast_nosw_2t", False, True, 0, 0, 999, False, True),
    ]
    out = []
    for v in variants:
        sim, meta = _build_single_prebagua(mm, v)
        if sim is not None:
            out.append((sim, meta))
        else:
            print(f"  [PreBagua skip] {v.name}: {meta}", flush=True)
    return out
