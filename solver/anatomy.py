"""Map-agnostic structural anatomy & baseline profiler for Low-OTM Solver."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.core.ledger import audit_route_against_ledger, compute_dual_ledger
from solver.core.model import MapModel, StrictZeroSeedGuard, verify_solver_route
from solver.diagnostics import format_diagnostics_table, run_leak_diagnostics
from solver.verify import profile
from solver.macro.wm_planner import solve_wm_scroll_dp


def describe_map(season_id: int, purchase_exp: int = 19000) -> None:
    mm = MapModel(season_id, purchase_exp)
    d = mm.d
    print(f"=== S{season_id} (Map {d.map['map_id']}) Anatomy ===")
    print(f"playable_days={mm.playable_days}, wm_pct={mm.wm_pct}%, marginal_ev_cutoff={mm.marginal_ev_cutoff:.6f}")
    print(f"start_tile={mm.start_tile} (comp {mm.start_comp}, rc=({d.tiles[mm.start_tile].row},{d.tiles[mm.start_tile].col}))")
    print(f"camp_stages: {mm.camp_stages} (s1_end={mm.s1_end}, s2_end={mm.s2_end}, s3_end={mm.s3_end})")
    print(f"move costs: pre(unocc={mm.eng._move_unoccupied}, occ={mm.eng._move_occupied}), "
          f"post(unocc={mm.eng._bagua_move_unocc}, occ={mm.eng._bagua_move_occ})")
    print(f"bagua_challenge={mm.eng._bagua_challenge}, supply_challenge={mm.eng._supply_challenge}")
    print(f"fixed_teleport policy: {mm.eng.policy.fixed_teleport}")
    print(f"swift_zero policy: {mm.eng.policy.swift_zero}")
    print(f"buff_acquisition policy: {mm.eng.policy.buff_acquisition}")
    print(f"max_buffs_per_team (trial): {d.buffs['max_buffs_per_team']}")
    print(f"total walkable nodes={len(mm.G)}, edges={mm.G.number_of_edges()}, components={len(mm.comp_nodes)}")
    for c, ns in sorted(mm.comp_nodes.items()):
        tcnt = Counter((d.tiles[u].type, d.tiles[u].level) for u in ns)
        l6 = sum(1 for u in ns if d.tiles[u].type == 201 and d.tiles[u].level == 6)
        l5 = sum(1 for u in ns if d.tiles[u].type == 201 and d.tiles[u].level == 5)
        l4 = sum(1 for u in ns if d.tiles[u].type == 201 and d.tiles[u].level == 4)
        print(f"  comp {c}: {len(ns)} nodes (L6={l6}, L5={l5}, L4={l4}, "
              f"badges={len(ns & mm.badge_set)}, bosses={len(ns & set(mm.bosses))}, "
              f"trainings={len(ns & set(mm.trainings))}, camps={len(ns & set(mm.camps))})")

    ds0 = mm.bfs_dist(mm.start_tile, use_tp=False)
    dst = mm.bfs_dist(mm.start_tile, use_tp=True)

    def fmt(u: int) -> str:
        t = d.tiles[u]
        return (f"{u}(c{mm.mg.component_of[u]},r{t.row}c{t.col},t{t.type}L{t.level},"
                f"d0={ds0.get(u,999)},dt={dst.get(u,999)},pc={mm.post_cost[u]},pt={mm.pre_tax[u]},"
                f"exp={mm.base_exp[u]},wm={mm.wm_bonus[u]},sup={mm.supply_save[u]})")

    print("\n--- Badges (8) ---")
    for u in sorted(mm.badges, key=lambda x: (dst.get(x, 999), x)):
        tag = " [BADGE_BOSS]" if u in mm.badge_bosses else ""
        print(" ", fmt(u), tag)

    print("\n--- Bosses & Trainings (WM super targets) ---")
    for u in mm.wm_super_targets:
        tags = []
        if u in mm.badge_bosses:
            tags.append("BADGE_BOSS")
        if u in mm.scroll_bosses:
            tags.append("SCROLL_BOSS")
        print(" ", fmt(u), " ".join(tags))

    print("\n--- Watchtowers ---")
    for label, lst in (("WM", mm.wm_towers), ("SUPPLY", mm.supply_towers), ("SWIFT", mm.swift_towers)):
        for u, cnt in lst:
            nbs = sorted(mm.G.neighbors(u))
            nb_info = [(v, d.tiles[v].type, d.tiles[v].level, mm.supply_save[v]) for v in nbs]
            print(f"  [{label} x{cnt}] {fmt(u)} nbs={nb_info}")

    print("\n--- Portal Pairs ---")
    for a, b in mm.portal_pairs:
        kind = "INTER" if mm.mg.component_of[a] != mm.mg.component_of[b] else "INTRA"
        print(f"  [{kind}] {fmt(a)} <-> {fmt(b)}")

    print("\n--- Camps (15) ---")
    for u in sorted(mm.camps, key=lambda x: (dst.get(x, 999), x)):
        print(" ", fmt(u))

    # Pairwise distance matrix among key landmarks (with TP and without TP)
    keys = [mm.start_tile] + list(mm.badges) + [w for w, _ in mm.wm_towers] + [w for w, _ in mm.supply_towers] + [w for w, _ in mm.swift_towers]
    keys = list(dict.fromkeys(keys))
    print("\n--- Pairwise Distances (no-TP / with-TP) among Start, Badges, Towers ---")
    dists_no = {u: mm.bfs_dist(u, use_tp=False) for u in keys}
    dists_tp = {u: mm.bfs_dist(u, use_tp=True) for u in keys}
    header = "        " + " ".join(f"{v:>7}" for v in keys)
    print(header)
    for u in keys:
        row_s = f"{u:>7} " + " ".join(
            f"{dists_no[u].get(v,99):>2}/{dists_tp[u].get(v,99):<2}  " for v in keys
        )
        print(row_s)

    # Supply top-16 analysis
    all_sup = sorted(((mm.supply_save[u], u, d.tiles[u].type, d.tiles[u].level) for u in mm.G), reverse=True)
    tot_sup_charges = sum(c for _, c in mm.supply_towers)
    print(f"\n--- Supply Analysis (total charges={tot_sup_charges}) ---")
    print(f"  Top-{tot_sup_charges} sum = {sum(x[0] for x in all_sup[:tot_sup_charges])}f")
    sup_counts = Counter((d.tiles[u].type, d.tiles[u].level, mm.supply_save[u]) for u in mm.G if mm.supply_save[u] > 0)
    for k, v in sorted(sup_counts.items(), key=lambda kv: (-kv[0][2], kv[0])):
        print(f"  type={k[0]} L{k[1]}: supply_save={k[2]}f x {v} tiles")

    # Near-supply-tower high-value tiles (bosses & L6)
    print("\n--- Distance from each Supply Tower to Bosses & L6 clusters ---")
    import networkx as nx
    l6_nodes = [u for u in mm.G if d.tiles[u].type == 201 and d.tiles[u].level == 6]
    l6_comps = sorted((sorted(c) for c in nx.connected_components(mm.G.subgraph(l6_nodes))), key=lambda c: -len(c))
    print(f"  Total L6={len(l6_nodes)} across {len(l6_comps)} clusters: {[len(c) for c in l6_comps]}")
    for wt, cnt in mm.supply_towers:
        d0 = mm.bfs_dist(wt, use_tp=False)
        dt = mm.bfs_dist(wt, use_tp=True)
        print(f"  Supply WT {wt} (x{cnt}):")
        boss_d = sorted((dt.get(b, 99), d0.get(b, 99), b) for b in mm.bosses)
        print(f"    Bosses (tp,no_tp,id): {boss_d}")
        for ci, comp in enumerate(l6_comps):
            md_t = min(dt.get(u, 99) for u in comp)
            md_0 = min(d0.get(u, 99) for u in comp)
            print(f"    L6_cluster[{ci}] (sz={len(comp)}, comp={mm.mg.component_of[comp[0]]}): min_d_tp={md_t}, min_d_no_tp={md_0}")

    # Solve WM scroll DP baseline
    dp_res = solve_wm_scroll_dp(mm)
    print("\n--- WM Scroll DP Summary ---")
    print(f"  best_pre_wt={dp_res['best_pre_wt']}, min_loss_exp={dp_res['min_loss_exp']}, "
          f"otm_food={dp_res['otm_food']}, portal_burns={dp_res['portal_burns']}, l5_drains={dp_res['l5_drains']}")
    for wt, det in dp_res["by_pre_wt"].items():
        print(f"  pre_wt={wt}: min_loss={det['min_loss_exp']}, pre_otm={det['pre_otm_food']}, "
              f"post_otm={det['post_otm_food']}, burns={det['portal_burns']}, "
              f"badge_order={det['badge_order']}, c1_init_rem={det['carrier1_init_rem']}")
        print(f"    c1_plan={det['carrier1_plan']}")
        print(f"    c2_plan={det['carrier2_plan']}")

    # Check Bagua+Supply stacking arithmetic directly via RulesEngine!
    print("\n--- RulesEngine Exact Stacking Check ---")
    st = mm.eng.initial_state()
    # Give all 8 badges + both WM and Supply buffs to T0 and inspect challenge_cost on Boss & L6
    for bid in mm.d.medals["themes"]["1"]["badge_ids"]:
        st.collected_badges.add(bid)
    from rules_engine.state import StrategicBuff
    st.teams[0].strategic_buffs.append(StrategicBuff(kind="兵粮", remaining=8, tower_level=2, source_tile_id=mm.supply_towers[0][0]))
    st.teams[0].strategic_buffs.append(StrategicBuff(kind="战勋", remaining=10, tower_level=2, source_tile_id=mm.wm_towers[0][0]))
    for sample_name, u in (("Boss", mm.bosses[0]), ("L6", l6_nodes[0]), ("L5", next(u for u in mm.G if d.tiles[u].type == 201 and d.tiles[u].level == 5))):
        fc, br = mm.eng.challenge_cost(st, st.teams[0], d.tiles[u])
        st_no_sup = st.clone()
        st_no_sup.teams[0].strategic_buffs = [b for b in st_no_sup.teams[0].strategic_buffs if b.kind != "兵粮"]
        fc0, _ = mm.eng.challenge_cost(st_no_sup, st_no_sup.teams[0], d.tiles[u])
        wm_exp = mm.eng._apply_war_merit(st.teams[0], mm.base_exp[u], br)
        print(f"  {sample_name} {u}: base_ch={br.base_challenge}, bagua_only={fc0}, bagua+supply={fc} (save={fc0-fc}f), "
              f"base_exp={mm.base_exp[u]}, with_wm={wm_exp} (+{br.war_merit_bonus_exp})")
    # Also pre-Bagua + Supply on Boss!
    st_pre = mm.eng.initial_state()
    st_pre.teams[0].strategic_buffs.append(StrategicBuff(kind="兵粮", remaining=8, tower_level=2, source_tile_id=mm.supply_towers[0][0]))
    fc_pre_sup, br_pre = mm.eng.challenge_cost(st_pre, st_pre.teams[0], d.tiles[mm.bosses[0]])
    st_pre0 = mm.eng.initial_state()
    fc_pre0, _ = mm.eng.challenge_cost(st_pre0, st_pre0.teams[0], d.tiles[mm.bosses[0]])
    print(f"  Pre-Bagua Boss {mm.bosses[0]}: no_sup={fc_pre0}, with_sup={fc_pre_sup} (save={fc_pre0 - fc_pre_sup}f!)")


def inspect_baseline(route_path: Path, season_id: int = 23, purchase_exp: int = 19000) -> None:
    mm = MapModel(season_id, purchase_exp)
    ledger = compute_dual_ledger(season_id, purchase_exp, playable_days=mm.playable_days)
    rep = verify_solver_route(route_path, season_id=season_id, purchase_exp=purchase_exp, verbose=True)
    aud = audit_route_against_ledger(route_path, season_id, purchase_exp, ledger, playable_days=mm.playable_days)
    lines = route_path.read_text(encoding="utf-8-sig").splitlines()
    prof = profile(mm, lines)
    diag = run_leak_diagnostics(route_path, season_id, purchase_exp=purchase_exp, wm_dp_fn=solve_wm_scroll_dp)
    print(f"\n=== Baseline Profile: {route_path.name} ===")
    print("by_phase:", prof["by_phase"])
    print("supply_charges:", prof["supply_charges"], "supply_food:", prof["supply_food"], "total_sup:", sum(prof["supply_food"].values()))
    print("merit_charges:", prof["merit_charges"], "merit_exp:", prof["merit_exp"], "total_wm:", sum(prof["merit_exp"].values()))
    print("camps (day, food):", prof["camps"])
    print("Top 15 OTM legs:")
    for leg in prof["expensive_legs"][:15]:
        print(" ", leg)
    # Count tile types captured
    from rules_engine.season_adapter import parse_txt_route_actions
    cap_counts = Counter()
    for act in parse_txt_route_actions(lines):
        if act["kind"] in ("OCCUPY", "TRAIN", "TRADE"):
            u = act["target_tile_id"]
            t = mm.d.tiles[u]
            cap_counts[(t.type, t.level)] += 1
    print("Captured tile counts:", dict(sorted(cap_counts.items())))
    # Audit gaps
    print("Audit gaps:")
    for k, v in aud["gaps"].items():
        print(f"  {k}: {v}")
    print(format_diagnostics_table(diag))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=23)
    parser.add_argument("--baseline", type=str, nargs="*", default=[])
    args = parser.parse_args()
    out_dir = ROOT / "results" / "v11_s23_low_otm"
    out_dir.mkdir(parents=True, exist_ok=True)
    with StrictZeroSeedGuard(out_dir):
        describe_map(args.season)
        for bp in args.baseline:
            inspect_baseline(Path(bp), args.season)


if __name__ == "__main__":
    main()
