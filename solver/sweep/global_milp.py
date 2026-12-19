"""Blind seasonal optimization with an exact fixed-portfolio path-cover subproblem.

The knapsack relaxation prices food, a graph cut regularizes the tile boundary,
and a degree-constrained integer program covers the resulting polygon. The macro
search and polygon choice produce feasible incumbents for the full game. Only
the ledger and explicitly certified subproblems give upper or lower bounds.

Run from the repository root with python -B -m solver.sweep.global_milp.
"""
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
from collections import Counter, defaultdict
import heapq
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import Action, ActionKind, MovementFamily, POLICY_GUARANTEED, POLICY_OPTIMISTIC_100
from rules_engine.season_adapter import apply_buy_level, parse_txt_route_actions
from solver.core.ledger import audit_route_against_ledger, compute_dual_ledger, print_ledger
from solver.core.model import (
    MapModel,
    SimSession,
    StrictZeroSeedGuard,
    make_solver_engine,
    resolve_playable_days,
    verify_solver_route,
)
from solver.macro.wings import net_positive_high_tiles
from solver.opening.steiner_milp import default_steiner_configs, generate_prebagua_v9_portfolio


class NoOpening(ValueError):
    """The selected generic opening configuration is infeasible on this map."""


def output_directory(season_id: int) -> Path:
    root = ROOT / "results"
    default = root / f"s{season_id}_blind_zero_seed"
    legacy = root / f"s{season_id}_blind_sanity"
    directory = legacy if legacy.is_dir() and not default.is_dir() else default
    return directory / "solver_runs"


def remaining_food(sim: SimSession) -> int:
    from solver.core.economics import projected_food
    return projected_food(sim.mm, sim.s)


def legalize_opening(sim: SimSession) -> None:
    """Reject accounting discrepancies at the prefix boundary, without rewriting actions."""
    from solver.macro.dispatch import replay_prefix
    replay = replay_prefix(sim, sim.lines)
    if replay.s.purchased_exp != sim.mm.purchase_exp or replay.s != sim.s:
        raise ValueError("Opening replay diverged from its scenario or live state")


def portfolio_estimate(sim: SimSession, ledger: dict) -> float:
    """Fractionally relax remaining movement and time to rank live macro states."""
    mm = sim.mm
    fresh = set(mm.G) - sim.s.occupied_tiles
    budget = remaining_food(sim)
    budget += sum(sim.eng.camp_food(sim.s.day) - mm.post_cost[u] for u in fresh.intersection(mm.camps))
    charges = sum(k for u, k in mm.wm_towers if u in fresh)
    charges += sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams)
    supply = sum(k for u, k in mm.supply_towers if u in fresh)
    supply += sum(b.remaining for t in sim.s.teams for b in t.strategic_buffs if b.kind == "兵粮")
    budget += sum(sorted((mm.supply_save[u] for u in fresh), reverse=True)[:supply])
    claimed = sum(int(line.split()[1]) for line in sim.lines if line.startswith("CLAIM_WEEKLY "))
    total = sim.pure_exp() + ledger["weekly_exp"] - claimed
    total += sum(sorted((mm.wm_bonus[u] for u in fresh), reverse=True)[:charges])
    for u in sorted(fresh, key=lambda n: (-mm.ev_ratio[n], n)):
        if not mm.base_exp[u] or budget <= 0:
            break
        paid = min(budget, mm.post_cost[u])
        total += paid * mm.ev_ratio[u]
        budget -= paid
    return total


def macro_inventory(sim):
    mm = sim.mm
    fresh = set(mm.G)-sim.s.occupied_tiles
    active = sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams)
    unclaimed = [(u,k) for u,k in mm.wm_towers if u in fresh]
    charges = active+sum(k for _,k in unclaimed)
    high = len(fresh.intersection(mm.wm_super_targets))
    camps = len(fresh.intersection(mm.camps))
    supplies = len(fresh.intersection(dict(mm.supply_towers)))
    ceiling = sim.wm_gained+sum(sorted((mm.wm_bonus[u] for u in fresh), reverse=True)[:charges])
    return dict(high_remaining=high,camp_remaining=camps,rem_wm=active,unclaimed_wm=len(unclaimed),
                unclaimed_supply=supplies,wm_ceiling=ceiling,
                strategic_complete=not (high or camps or unclaimed or supplies) and active<=4,
                sweep_eligible=(sim.eng.has_bagua(sim.s) and not sim.eng.season_over(sim.s)
                                and sim.s.purchased_exp == mm.purchase_exp))


def _connector_tiles(mm: MapModel, fresh: set[int], targets: set[int], occupied: set[int], price: float) -> set[int]:
    """Kruskal on the terminal components' additively weighted graph Voronoi diagram.

    Occupied paths already exist for later movement. They are an alternative to
    buying an entire low-yield corridor. The chosen new corridor vertices become
    eligible fill even when their isolated tile value is below the cutoff.
    """
    groups = list(nx.connected_components(mm.G.subgraph(targets)))
    if not groups:
        return set()
    # Each connected occupied territory is a valid entry/exit set for replay.
    groups.extend(nx.connected_components(mm.G.subgraph(occupied)))
    parent = {}
    owner = {}
    dist = {}
    queue = []
    for i, group in enumerate(groups):
        for u in group:
            owner[u], dist[u], parent[u] = i, 0.0, None
            queue.append((0.0, u))
    heapq.heapify(queue)
    weight = {u: 0.75 + max(0.0, price * mm.post_cost[u] - mm.base_exp[u]) for u in fresh}
    links = {}
    while queue:
        du, u = heapq.heappop(queue)
        if du != dist[u]:
            continue
        for v in mm.G[u]:
            edge = (weight.get(u, 0.5) + weight.get(v, 0.5)) / 2
            dv = du + edge
            if dv < dist.get(v, math.inf):
                parent[v], owner[v], dist[v] = u, owner[u], dv
                heapq.heappush(queue, (dv, v))
            elif owner[u] != owner[v]:
                a, b = sorted((owner[u], owner[v]))
                candidate = (dv + dist[v], u, v)
                if (a, b) not in links or candidate < links[a, b]:
                    links[a, b] = candidate
    forest = nx.utils.UnionFind(range(len(groups)))
    chosen = set()
    for (a, b), (_, u, v) in sorted(links.items(), key=lambda p: p[1]):
        if forest[a] == forest[b]:
            continue
        forest.union(a, b)
        for start in (u, v):
            node = start
            while node is not None and node not in chosen:
                chosen.add(node)
                node = parent[node]
    return (chosen & fresh) - targets


def _regularized_cut(nodes, edges, prizes, costs, forced, price, smooth):
    """Exact binary Potts energy at this food price via an integer s-t min cut."""
    n = len(nodes)
    source, sink = n, n + 1
    precision = 1 / .001
    unary = np.rint(precision * (prizes - price * costs)).astype(np.int64)
    boundary = round(precision * smooth)
    # Forcing capacity exceeds the sum of every finite capacity, in either cut.
    unary[forced] = 1 + int(np.abs(unary).sum()) + 2 * boundary * len(edges[0])
    idx = np.arange(n, dtype=np.int32)
    rows = np.concatenate((edges[0], edges[1], np.full(n, source), idx))
    cols = np.concatenate((edges[1], edges[0], idx, np.full(n, sink)))
    cap = np.concatenate((np.full(2 * len(edges[0]), boundary), np.maximum(0, unary), np.maximum(0, -unary)))
    network = coo_matrix((cap, (rows, cols)), shape=(n + 2, n + 2)).tocsr()
    network.eliminate_zeros()
    flow = maximum_flow(network, source, sink)
    residual = network - flow.flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    return {nodes[i] for i in reachable if i < n}


def select_polygon(sim: SimSession, *, variant: int = 0, reserve: int = 140) -> tuple[set[int], dict]:
    mm = sim.mm
    fresh = set(mm.G).difference(sim.s.occupied_tiles)
    if not fresh:
        return set(), {"selected": 0}
    budget = max(0, remaining_food(sim) - reserve)
    price = mm.marginal_ev_cutoff
    # Net-EV-positive anchors: bosses, trainings, L5/L6, and net-positive 203/302/L4.
    # Negative-EV 203 (L1) and over-bridged excursions are excluded from forced anchors;
    # 303 ruin tablets (120f -> 40 EXP, +0.2941 EXP marginal surplus) compete natively in
    # the regularized cut & greedy fill without forcing OTM detours.
    major = net_positive_high_tiles(mm, occupied=sim.s.occupied_tiles) & fresh
    corridors = _connector_tiles(mm, fresh, major, set(sim.s.occupied_tiles), price)
    forced_nodes = major | corridors
    # If the remaining season cannot pay even for the anchors, allow the budget
    # to choose ordinary cells freely, e.g. when re-optimizing a late suffix.
    if sum(mm.post_cost[u] for u in forced_nodes) > budget:
        forced_nodes = set()
    nodes = sorted(fresh)
    index = {u: i for i, u in enumerate(nodes)}
    arcs = [(index[u], index[v]) for u in nodes for v in mm.G[u] if u < v and v in index]
    edges = np.asarray(arcs, dtype=np.int32).reshape(-1, 2).T
    forced = np.asarray([index[u] for u in forced_nodes], dtype=np.int32)
    costs = np.array([mm.post_cost[u] for u in nodes])
    prizes = np.array([mm.base_exp[u] for u in nodes], dtype=float)
    # A disconnected speck of free-standing cheap tiles must earn its perimeter.
    smooth = (0.95, 1.65, 0.5, 2.4)[variant % 4]
    low, high = 0.0, max(mm.ev_ratio.values()) + 1.0
    selected = set(forced_nodes)
    for _ in range(27):
        mid = (low + high) / 2
        chosen = _regularized_cut(nodes, edges, prizes, costs, forced, mid, smooth)
        if sum(mm.post_cost[u] for u in chosen) <= budget:
            selected, high = chosen, mid
        else:
            low = mid
    # Remove submarginal pendant branches before spending remaining food.
    # Count connections to the occupied network as well as other fresh nodes.
    occupied = sim.s.occupied_tiles
    while True:
        leaves = {v for v in selected - major if mm.ev_ratio[v] < price
                  and sum(w in selected or w in occupied for w in mm.G[v]) <= 1}
        if not leaves:
            break
        selected -= leaves
    # A parametric cut can jump by an entire L3 region. Fill this discontinuity
    # one whole tile at a time, rewarding notch closure and degree repair.
    left = budget - sum(mm.post_cost[u] for u in selected)
    degree = {u: sum(v in selected for v in mm.G[u]) for u in nodes}
    team_front = {v for t in sim.s.teams for v in mm.G[t.tile_id]}
    while left >= min(mm.post_cost.values()):
        best = None
        for u in fresh - selected:
            cost = mm.post_cost[u]
            if cost > left or not degree[u] and u not in team_front:
                continue
            if mm.ev_ratio[u] < price and degree[u] < 2:
                continue
            repair = sum(v in selected and degree[v] < 2 for v in mm.G[u])
            score = (mm.base_exp[u] - price * cost + smooth * (2 * degree[u] - mm.G.degree(u) + 2 * repair)) / cost
            key = (score, -u)
            if best is None or key > best[0]:
                best = key, u
        if best is None:
            break
        u = best[1]
        selected.add(u)
        left -= mm.post_cost[u]
        for v in mm.G[u]:
            if v in degree:
                degree[v] += 1
    return selected, {"selected": len(selected), "anchors": len(major), "connector_tiles": len(corridors),
                      "budget": budget, "modeled_food": budget - left, "price": price, "perimeter_price": smooth,
                      "components": sorted(map(len, nx.connected_components(mm.G.subgraph(selected))), reverse=True)}


def coverage(sim: SimSession) -> dict:
    mm = sim.mm
    owned = sim.s.occupied_tiles
    groups = {f"L{level}": [u for u in mm.G if mm.d.tiles[u].level == level and mm.d.tiles[u].type == 201]
              for level in (4, 5, 6)}
    groups.update(trials=[u for u in mm.G if mm.d.tiles[u].type == 203], merchants=mm.merchants,
                  bosses=mm.bosses, trainings=mm.trainings, camps=mm.camps)
    return {k: {"taken": sum(u in owned for u in nodes), "total": len(nodes)} for k, nodes in groups.items()}


def ornament_coverage(sim: SimSession) -> dict:
    mm = sim.mm
    owned = sim.s.occupied_tiles
    acc_ids = mm.d.accessory_tiles.get("tile_ids", ())
    return {"taken": sum(u in owned for u in acc_ids), "total": len(acc_ids)}


def mandatory_coverage(sim: SimSession) -> dict:
    """Net-EV-positive mandatory coverage per `d.season_objective` (excludes negative-EV 203_L1 & over-bridged excursions)."""
    mm = sim.mm
    owned = sim.s.occupied_tiles
    net_pos = net_positive_high_tiles(mm)
    groups = {
        "L4": [u for u in net_pos if mm.d.tiles[u].type == 201 and mm.d.tiles[u].level == 4],
        "L5": [u for u in mm.G if mm.d.tiles[u].type == 201 and mm.d.tiles[u].level == 5],
        "L6": [u for u in mm.G if mm.d.tiles[u].type == 201 and mm.d.tiles[u].level == 6],
        "trials": [u for u in net_pos if mm.d.tiles[u].type == 203],
        "merchants": [u for u in net_pos if mm.d.tiles[u].type == 302],
        "bosses": mm.bosses,
        "trainings": mm.trainings,
        "camps": mm.camps,
    }
    return {k: {"taken": sum(u in owned for u in nodes), "total": len(nodes)} for k, nodes in groups.items()}


def mandatory_missing(sim: SimSession) -> dict[str, int]:
    return {k: v["total"] - v["taken"] for k, v in mandatory_coverage(sim).items() if v["taken"] < v["total"]}


def mandatory_coverage_ok(sim: SimSession) -> bool:
    return all(v["taken"] == v["total"] for v in mandatory_coverage(sim).values())


def matches_scenario(record: dict, scenario: dict) -> bool:
    """An unstamped historical result cannot outrank a newly verified one."""
    route = record.get("route") or record.get("optimistic") or {}
    return bool(scenario) and route.get("scenario") == scenario


def publication_rank(record: dict) -> tuple:
    """Lexicographic season_objective rank: pure_exp > 302 merchants > ornaments > operational tie-breakers."""
    a = record.get("route") or record["optimistic"]
    cov = record.get("coverage", {})
    merchants = cov.get("merchants", {}).get("taken", 0)
    ornaments = record.get("ornaments", {}).get("taken", 0)
    return (
        a["pure_exp"],
        merchants,
        ornaments,
        -a["food_left"],
        -a["total_otm_food"],
        a["camp_food"],
        a["war_merit_bonus"],
    )


def _json(path: Path, obj) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_and_save(sim, directory, ledger, diagnostics):
    """Verify the 5x100 weekly route once on the sealed engine and publish the index."""
    sim.close_remaining_days()
    prefix = directory / f"S{sim.mm.season_id}_{sim.pure_exp()}_{sim.s.food}f"
    digest = hashlib.sha256("\n".join(sim.lines).encode("utf-8")).hexdigest()
    from solver.core.model import scenario_snapshot
    scenario = scenario_snapshot(sim.eng, sim.mm.purchase_exp)
    if prefix.with_suffix(".json").exists():
        prior = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        if prior.get("action_sha256") != digest or not matches_scenario(prior, scenario):
            stamp = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
            prefix = prefix.with_name(prefix.name + "_" + digest[:12] + "_" + stamp[:10])
    out = sim.export_verified(prefix)
    report = out["report"]
    if report["scenario"] != scenario:
        raise ValueError("Scenario changed between search and replay")
    if (report["pure_exp"], report["food_left"], report["closed_days"]) != (sim.pure_exp(), sim.s.food, sim.mm.playable_days):
        raise ValueError(f"Verified route differs from live session: {report}")
    audit = audit_route_against_ledger(
        out["path"], sim.mm.season_id, sim.mm.purchase_exp, ledger, playable_days=sim.mm.playable_days,
        starting_food=sim.mm.s0.food, start_grid_override=sim.mm.start_tile, tower_buff_override=sim.mm.tower_buff_override,
    )
    route_rec = {"file": Path(out["path"]).name, **report}
    mand_cov = mandatory_coverage(sim)
    mand_ok = all(x["taken"] == x["total"] for x in mand_cov.values())
    record = {
        "season_id": sim.mm.season_id,
        "purchase_exp": sim.mm.purchase_exp,
        "playable_days": sim.mm.playable_days,
        "calendar_window_days": sim.mm.calendar_window_days,
        "action_sha256": digest,
        "route": route_rec,
        "optimistic": route_rec,
        "coverage": coverage(sim),
        "mandatory_coverage": mand_cov,
        "mandatory_coverage_ok": mand_ok,
        "ornaments": ornament_coverage(sim),
        "audit": {"opt": audit},
        "search": diagnostics,
    }
    _json(prefix.with_suffix(".json"), record)
    if mand_ok:
        eligible = directory / "full_coverage.json"
        old_score = None
        if eligible.exists():
            old_data = json.loads(eligible.read_text(encoding="utf-8"))
            if matches_scenario(old_data, scenario):
                old_score = publication_rank(old_data)
        if old_score is None or publication_rank(record) >= old_score:
            _json(eligible, record)
    index = directory / "champion.json"
    if index.exists():
        prior = json.loads(index.read_text(encoding="utf-8"))
        if matches_scenario(prior, scenario) and publication_rank(prior) >= publication_rank(record):
            return record
    _json(index, record)
    print("VERIFIED", json.dumps({"exp": sim.pure_exp(), "food": sim.s.food, "ledger": audit}, ensure_ascii=True), flush=True)
    return record


def optimize(args, out_dir):
    from solver.sweep.factor import factor_paths
    from solver.macro.logistics import run_macro
    from solver.sweep.replay import polish, replay_paths
    from solver.sweep.stitch import balance_budget, replay_ordered, stitch_paths

    from solver.core.scenario import options
    mm = MapModel(args.season, args.purchase_exp, **options(args))
    ledger = compute_dual_ledger(mm.season_id, mm.purchase_exp, **mm.scenario.options())
    print_ledger(ledger)
    configs = default_steiner_configs()
    if args.configs:
        configs = [configs[i] for i in args.configs]
    openings = generate_prebagua_v9_portfolio(mm, configs=configs, max_return=len(configs))
    if args.geometry:
        from solver.opening.openings import alternative_openings
        openings.extend(alternative_openings(mm,configs,args.geometry))
    if not openings:
        raise NoOpening('No feasible blind opening')
    macro_states = []
    expanded = []
    for begin, meta in openings:
        legalize_opening(begin)
        expanded.append((begin,meta))
        if args.forks:
            from solver.sweep.forks import fork_openings
            for f in args.forks:
                found=fork_openings(begin,meta,f,args.fork_width)
                expanded.extend(found)
                print("FORKS",f,[(s.s.day,s.total_otm,s.wm_gained,m["pre_tax_exact"]) for s,m in found],flush=True)
        if args.insert_tower:
            from solver.macro.tower import tower_openings
            fresh=tower_openings(begin,meta,args.insert_tower)
            expanded.extend(fresh)
            print("TOWER INSERTIONS",[(m["variant"],s.s.day,s.total_otm,s.wm_gained,s.s.teleport_scrolls)
                                      for s,m in fresh],flush=True)
        if args.open_walk:
            from solver.sweep.open_walk import open_walks
            for f in args.open_walk:
                found=open_walks(begin,meta,f,args.open_seconds)
                expanded.extend(found)
                print("OPEN WALKS",f,[(s.s.day,s.total_otm,s.wm_gained,m["pre_tax_exact"]) for s,m in found],flush=True)
        if args.frontier:
            from solver.sweep.frontier import frontier_opening
            for f in args.frontier:
                option=frontier_opening(begin,meta,f)
                if option:
                    s,m=option
                    print("FRONTIER",f,s.s.day,s.total_otm,s.wm_gained,s.s.teleport_scrolls,m["pre_tax_exact"],flush=True)
                    expanded.append(option)
        if args.assign_opening:
            from solver.sweep.assignment import assignment
            for f in args.assign_opening:
                s = assignment(begin, f, args.seconds)
                m = dict(meta, variant=f"{meta['variant']}_assign{f}", bagua_day=s.bagua_day,
                         otm_at_bagua=s.total_otm, wm_at_bagua=s.wm_gained,
                         camp_at_bagua=s.camp_food_gained, food_at_bagua=s.s.food,
                         scrolls_left=s.s.teleport_scrolls,team_positions=[t.tile_id for t in s.s.teams])
                expanded.append((s,m))
                print("OPEN ASSIGN",m["variant"],s.s.day,s.total_otm,s.wm_gained,s.camp_food_gained,flush=True)
        if args.tree:
            from solver.sweep.tree import tree_openings
            for flavor in args.tree:
                expanded.extend(tree_openings(begin,meta,args.tree_width,flavor))
        if args.relay:
            from solver.sweep.tree import relay_start, tree_openings
            for f in args.relay:
                base=relay_start(begin,f)
                if base is not None:
                    m=dict(meta,variant=f"{meta['variant']}_relay{f}")
                    fresh=tree_openings(begin,m,args.tree_width,4+f%4,base=base)
                    print("RELAY",f,[(a.s.day,a.total_otm,a.wm_gained,a.s.teleport_scrolls) for a,_ in fresh],flush=True)
                    expanded.extend(fresh)
        if args.endpoints:
            from solver.opening.endpoints import endpoint_openings
            expanded.extend(endpoint_openings(begin,meta))
    for begin,meta in expanded:
        if args.pick and not any(x in meta['variant'] for x in args.pick):
            continue
        if args.vrptw:
            from solver.macro.vrp_exact import (
                MacroTopologyHelper,
                build_macro_config_portfolio,
                run_exact_macro_vrp,
            )
            th=MacroTopologyHelper(mm)
            configs_vrp=build_macro_config_portfolio()
            for j in args.vrptw:
                sim,detail=run_exact_macro_vrp(th,begin,meta,configs_vrp[j])
                if sim is None:
                    print("VRPTW",meta["variant"],j,"incomplete",flush=True)
                    continue
                estimate=portfolio_estimate(sim,ledger)
                print("VRPTW",meta["variant"],j,sim.s.day,sim.wm_gained,sim.camp_food_gained,
                      sim.supply_saved,sim.total_otm,round(estimate,1),flush=True)
                macro_states.append((estimate,sim,{"opening":meta,"macro_variant":j,"vrptw":True,"macro":detail}))
        for variant in args.macro:
            sim = begin.clone()
            result = run_macro(sim, variant=variant)
            estimate = portfolio_estimate(sim, ledger)
            print('MACRO', meta['variant'], variant, 'day', sim.s.day, 'camp', sim.camp_food_gained,
                  'wm', sim.wm_gained, 'supply', sim.supply_saved, 'otm', sim.total_otm,
                  'fractional', round(estimate, 1), flush=True)
            macro_states.append((estimate, sim, {"opening": meta, "macro_variant": variant, "macro": result}))
            with (out_dir / "macro_trials.jsonl").open("a",encoding="utf-8") as log:
                print(json.dumps({"opening":meta['variant'],"result":[round(estimate,1),variant,sim.s.day,
                          sim.wm_gained,sim.camp_food_gained,sim.supply_saved,sim.total_otm,
                          len(set(mm.wm_super_targets)-sim.s.occupied_tiles)]}),file=log)
    if not macro_states:
        raise NoOpening("The opening selector matched no feasible generated candidates")
    def rollout_rank(item):
        estimate, sim, _ = item
        outstanding = set(mm.wm_super_targets).difference(sim.s.occupied_tiles)
        # A fractional ranking assumes that every unspent charge can still be
        # permuted freely. Once the timed macro stops, walking through ordinary
        # battles can consume those charges before a distant boss is reached.
        return estimate - .85 * sum(mm.wm_bonus[u] for u in outstanding)
    macro_states.sort(key=rollout_rank, reverse=True)
    if args.overlap:
        from solver.sweep.overlap import overlap
        extra=[]
        for _,base,detail in macro_states[:args.search_starts]:
            for day in args.overlap:
                sim=overlap(base,day,args.seconds)
                estimate=portfolio_estimate(sim,ledger)
                print("OVERLAP",day,sim.s.day,sim.wm_gained,sim.camp_food_gained,sim.total_otm,round(estimate,1),flush=True)
                extra.append((estimate,sim,{**detail,"sweep_overlap_day":day}))
        macro_states.extend(extra)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.transplant:
        from solver.opening.transplant import transplant
        extra=[]
        for _,src,detail in macro_states[:args.search_starts]:
            trials=sorted(expanded,key=lambda z:-portfolio_estimate(z[0],ledger))
            visited=set()
            for opening,meta in trials:
                sig=(tuple((t.tile_id,opening.team_wm_remaining(t.team_id)) for t in opening.s.teams),
                     opening.total_otm,opening.s.day,opening.s.teleport_scrolls,frozenset(opening.s.occupied_tiles))
                if sig in visited:
                    continue
                visited.add(sig)
                for flexible in (False,True):
                    sim=transplant(src,opening,flexible=flexible)
                    if sim is None:
                        continue
                    estimate=portfolio_estimate(sim,ledger)
                    print("TRANSPLANT",meta["variant"],flexible,sim.s.day,sim.wm_gained,
                          sim.camp_food_gained,sim.total_otm,round(estimate,1),flush=True)
                    extra.append((estimate,sim,{**detail,"transplanted_opening":meta,"flexible_transplant":flexible}))
                if len(visited)>=args.transplant:
                    break
        macro_states.extend(extra)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.supply_handoffs:
        from solver.macro.supply import supply_handoffs
        extra=[]
        for _,base,detail in macro_states[:args.search_starts]:
            sim,stats=supply_handoffs(base,ledger,args.supply_handoffs)
            extra.append((portfolio_estimate(sim,ledger),sim,{**detail,"supply_handoffs":stats}))
        macro_states.extend(extra)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.landmark_search:
        from solver.macro.landmark_search import search_landmarks
        extra=[]
        for _,base,detail in macro_states[:args.search_starts]:
            for f in args.search_flavor:
                sim,statistics=search_landmarks(base,ledger,args.landmark_search,f)
                estimate=portfolio_estimate(sim,ledger)
                extra.append((estimate,sim,{**detail,"landmark_search":statistics,"rewired_otm":sim.total_otm}))
                print("JOINT MACRO",detail["opening"]["variant"],round(estimate,1),statistics,flush=True)
        macro_states.extend(extra)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.rethread:
        from solver.macro.rethread import rethread
        extra=[]
        for _,start,detail in macro_states[:max(2,args.keep)]:
            for f in args.rethread:
                rewired=rethread(start,f,harvest=args.harvest)
                estimate=portfolio_estimate(rewired,ledger)
                extra.append((estimate,rewired,{**detail,"rethread":f,"rewired_otm":rewired.total_otm}))
                print("RETHREADED",detail["opening"]["variant"],f,round(estimate,1),flush=True)
        macro_states.extend(extra)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.assignment:
        from solver.sweep.assignment import assignment
        extra = []
        for _,base,detail in macro_states[:max(3,args.keep)]:
            for f in args.assignment:
                sim = assignment(base, f, args.seconds)
                estimate = portfolio_estimate(sim,ledger)
                extra.append((estimate,sim,{**detail,"assignment":f,"assigned_otm":sim.total_otm}))
                print("ASSIGNED",detail["opening"]["variant"],f,sim.s.day,sim.wm_gained,
                      sim.camp_food_gained,sim.total_otm,round(estimate,1),flush=True)
        macro_states.extend(extra)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.flights:
        from solver.macro.dispatch import optimize_flights
        alternatives=[]
        for _,base,detail in macro_states[:max(3,args.keep)]:
            fitted=optimize_flights(base,tail_price=20.)
            estimate=portfolio_estimate(fitted,ledger)
            print("FLIGHTS",detail["opening"]["variant"],detail["macro_variant"],fitted.s.day,
                  fitted.wm_gained,fitted.camp_food_gained,fitted.total_otm,round(estimate,1),flush=True)
            alternatives.append((estimate,fitted,{**detail,"optimized_flights":True,"dispatched_otm":fitted.total_otm}))
        macro_states.extend(alternatives)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.beam:
        from solver.macro.dispatch import redispatch
        alternatives = []
        for _, base, detail in macro_states[:max(2,args.keep)]:
            for flavor in args.dispatch:
                refit = redispatch(base, width=args.beam, flavor=flavor)
                estimate = portfolio_estimate(refit,ledger)
                print('DISPATCH', detail['opening']['variant'], detail['macro_variant'], flavor,
                      refit.s.day, refit.wm_gained,refit.camp_food_gained,refit.supply_saved,
                      refit.total_otm, round(estimate,1),flush=True)
                alternatives.append((estimate,refit,{**detail,"dispatch_flavor":flavor,
                                     "dispatch_width":args.beam,"dispatched_otm":refit.total_otm,
                                     "dispatched_day":refit.s.day}))
        macro_states.extend(alternatives)
        macro_states.sort(key=rollout_rank,reverse=True)
    if args.blocks:
        from solver.sweep.blocks import reorder_blocks
        extra=[]
        for _,base,detail in macro_states[:args.search_starts]:
            for span in args.blocks:
                updated=reorder_blocks(base,args.block_width,span)
                estimate=portfolio_estimate(updated,ledger)
                print("BLOCK SCHEDULE",span,updated.s.day,updated.wm_gained,updated.camp_food_gained,
                      updated.total_otm,round(estimate,1),flush=True)
                extra.append((estimate,updated,{**detail,"block_span":span,"block_width":args.block_width}))
        macro_states.extend(extra)
        macro_states.sort(key=rollout_rank,reverse=True)
    distinct=[]
    seen=set()
    for row in macro_states:
        state=row[1]
        # Identical replay histories yield identical sweeps for a given price.
        signature=tuple(state.lines)
        if signature not in seen:
            seen.add(signature)
            distinct.append(row)
    macro_states=distinct
    if not macro_states:
        raise NoOpening("No completed macro qualified for the sweep")
    best = None
    for estimate, start, data in macro_states[:args.keep]:
        for variant in args.sweep:
            sim = start.clone()
            selected, poly = select_polygon(sim, variant=variant, reserve=args.reserve)
            graph = mm.G.subgraph(selected).copy()
            rewards = mm.base_exp
            if args.mode != "paths":
                # Protect every net-EV-positive endgame anchor when the budget-price cut has
                # a discontinuity that drops an entire level or remote island.
                anchors = net_positive_high_tiles(mm, occupied=sim.s.occupied_tiles) - sim.s.occupied_tiles
                selected=anchors if args.anchors_only else selected|anchors
                poly["anchors_only"]=args.anchors_only
                graph = mm.G.subgraph(selected).copy()
            if args.mode in ("augmented","euler") or args.factor_fill:
                # Previously occupied tiles are admissible paid bridges. The
                # min-cost fiber of the cover chooses which bridges to include.
                graph = mm.G.copy() if args.factor_fill<2 else mm.G.subgraph(set(mm.G)-sim.s.occupied_tiles).copy()
                graph.add_edges_from(mm.portal_pairs)
                rewards = {u: (-sim.eng._bagua_move_occ if u in sim.s.occupied_tiles else
                               -max(1., args.transit_price + mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff))
                           for u in graph}
            trails = None
            euler = None
            if args.mode == "euler":
                from solver.sweep.euler import euler_trails
                trails,euler = euler_trails(sim, selected, time_limit=args.seconds, seed=variant)
                print('EULER',euler,flush=True)
            if trails is None:
                paths=None
                if args.endpoint_price:
                    from solver.sweep.prize_factor import priced_cover
                    paths,factor=priced_cover(sim,selected,seconds=args.seconds,seed=variant,endpoint_price=args.endpoint_price)
                if paths is None:
                    paths, factor = factor_paths(graph, rewards, selected, time_limit=args.seconds, seed=variant)
            else:
                paths,factor = list(trails.values()),{"euler":euler}
            print('COVER', len(selected), 'tiles', len(paths), 'paths', 'components', poly['components'], flush=True)
            if args.mode == "paths":
                replay = replay_paths(sim, paths, variant=variant)
            else:
                if args.mode in ("metric","vehicles"):
                    from solver.sweep.metric import metric_trails
                    trails,link=metric_trails(sim,paths,seed=variant,toll=args.transit_price,open_routes=args.mode=="vehicles",
                                              three_opt=args.three_opt)
                elif trails is None:
                    trails, link = stitch_paths(sim, paths, seed=variant, fresh_toll=args.transit_price)
                else:
                    link = euler
                if args.corridors:
                    from solver.sweep.corridors import smooth_trails
                    link["corridors"]=smooth_trails(sim,trails,seed=variant,reserve=args.cashout,passes=args.corridors)
                if args.windows:
                    from solver.sweep.local_walk import refine_windows
                    link["local_milp"]=refine_windows(sim,trails,attempts=args.windows,seed=variant,reserve=args.cashout)
                if args.regions:
                    from solver.sweep.region import improve_regions
                    link["spatial_milp"]=improve_regions(sim,trails,attempts=args.regions,seed=variant,reserve=args.cashout)
                if args.splice:
                    from solver.sweep.splice import splice_regions
                    link["rejoined_regions"]=splice_regions(sim,trails,args.splice,variant,args.cashout)
                budget = balance_budget(sim,trails,reserve=args.cashout)
                if args.ears and budget["scheduled_cost"]>budget["budget"]+80:
                    from solver.sweep.budget import trade_ears
                    adjusted,stats=trade_ears(start,trails,budget["budget"]-budget["scheduled_cost"],seconds=args.seconds)
                    if adjusted is not None:
                        trails=adjusted
                        budget["pre_replay_exchanges"]=stats
                replay = {"mode":args.mode, "stitch":link, "budget":budget, **replay_ordered(sim,trails)}
                print("TOURS",replay,flush=True)
                if args.ears and not any(replay["remaining_steps"]):
                    from solver.sweep.budget import trade_ears
                    before=sim.clone()
                    polish(before,variant=variant)
                    before.close_remaining_days()
                    high=(before.pure_exp(),-before.s.food)
                    trial_best=None
                    for margin in args.ears:
                        ap_room={t.team_id:sim.team_ap_avail(t.team_id)+(mm.season_days-sim.s.day)*
                                 mm.d.season["daily_action_recovery"] for t in sim.s.teams}
                        rewired,stats=trade_ears(start,trails,remaining_food(sim)-margin,seconds=args.seconds,extra_ap=ap_room)
                        if rewired is None:
                            continue
                        test=start.clone()
                        played=replay_ordered(test,rewired)
                        polish(test,variant=variant)
                        test.close_remaining_days()
                        score=(test.pure_exp(),-test.s.food)
                        print("BUDGET EXCHANGES",margin,stats,score,played["remaining_steps"],flush=True)
                        if score > high:
                            high,trial_best=score,(test,stats)
                    if trial_best:
                        sim,replay["ear_exchanges"]=trial_best
                    else:
                        sim=before
            endgame = {} if sim.eng.season_over(sim.s) else polish(sim, variant=variant)
            sim.close_remaining_days()
            score = (sim.pure_exp(), -sim.s.food)
            print('CANDIDATE', score, 'otm', sim.total_otm, 'sweep', sim.total_otm - start.total_otm,
                  'coverage', coverage(sim), 'mandatory_ok', mandatory_coverage_ok(sim), flush=True)
            if sim.s.purchased_exp != mm.purchase_exp or not sim.eng.season_over(sim.s):
                continue
            if best is None or score > best:
                details = {**data, "parameters":vars(args), "macro_fractional_estimate": estimate, "sweep_variant": variant,
                           "polygon": poly, "factor": factor, "replay": replay, "polish": endgame}
                verify_and_save(sim, out_dir, ledger, details)
                best=max(score,best) if best is not None else score



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season', type=int, default=23)
    from solver.core.scenario import add_options
    add_options(parser)
    parser.add_argument("--out-dir")
    parser.add_argument('--purchase-exp', type=int, default=19000)
    parser.add_argument('--portfolio',action='store_true',help='run the shared portfolio used for both blind seasons')
    parser.add_argument('--configs', type=int, nargs='+', default=None, help='indices in the generic Steiner portfolio')
    parser.add_argument('--geometry', type=int, nargs='+', default=[],help='alternative spatial Steiner objective designs')
    parser.add_argument('--endpoints',action='store_true',help='enumerate the final Bagua-boss assignments and flights')
    parser.add_argument('--tree',type=int,nargs='+',default=[],help='joint three-team Steiner-corridor search variants')
    parser.add_argument('--tree-width',type=int,default=48)
    parser.add_argument('--relay',type=int,nargs='+',default=[],help='optimize Day 1 spawn times on the generated tree')
    parser.add_argument('--frontier',type=int,nargs='+',default=[],help='joint carrier and paving prices before Bagua')
    parser.add_argument('--forks',type=int,nargs='+',default=[],help='choose alternative Day 1 trunks and partition their branches')
    parser.add_argument('--fork-width',type=int,default=8,help='distinct Day 1 relay states to schedule')
    parser.add_argument('--open-walk',type=int,nargs='+',default=[],help='directed three-source Bagua walk MILPs')
    parser.add_argument('--insert-tower',type=int,default=0,help='selective acquisition of merit before the late Bagua bosses')
    parser.add_argument('--open-seconds',type=float,default=25.)
    parser.add_argument('--pick',nargs='+',help='restrict the generated opening portfolio by configuration name')
    parser.add_argument('--macro', type=int, nargs='+', default=[0])
    parser.add_argument('--vrptw',type=int,nargs='+',default=[],help='compare generated camp-tour assignments from the v9 portfolio')
    parser.add_argument('--sweep', type=int, nargs='+', default=[0])
    parser.add_argument('--keep', type=int, default=2, help='highest estimated macro states to sweep')
    parser.add_argument('--seconds', type=float, default=20, help='HiGHS cover time budget')
    parser.add_argument('--reserve', type=int, default=140, help='food reserved for transit and final polish')
    parser.add_argument('--mode', choices=('paths','stitch','augmented','euler','metric','vehicles'), default='metric')
    parser.add_argument('--transit-price', type=float, default=12., help='food price for an extra unselected transit tile')
    parser.add_argument('--anchors-only',action='store_true',help='price L3 and other fillers after the high-value tour is joined')
    parser.add_argument('--factor-fill',type=int,choices=(0,1,2),default=0,help='choose optional filler inside the degree MILP')
    parser.add_argument('--endpoint-price',type=float,default=0.,help='joint food-constrained degree cover with priced endpoints')
    parser.add_argument('--cashout',type=int,default=360,help='reserve for the live final-budget optimization')
    parser.add_argument('--corridors',type=int,default=0,help='local metric neighborhoods for paid sweep transfers')
    parser.add_argument('--windows',type=int,default=0,help='integer walk neighborhoods per sweep')
    parser.add_argument('--regions',type=int,default=0,help='joint connected spatial MILP neighborhoods')
    parser.add_argument('--splice',type=int,default=0,help='re-pair exterior trails through a shared connected regional MILP')
    parser.add_argument('--three-opt',type=int,default=0,help='metric three-edge search rounds')
    parser.add_argument('--ears',type=int,nargs='+',default=[],help='joint portfolio exchange cash reserves')
    parser.add_argument('--beam',type=int,default=0,help='team-assignment labels kept per timed macro event')
    parser.add_argument('--blocks',type=int,nargs='+',default=[],help='joint event order and crew assignment block sizes')
    parser.add_argument('--block-width',type=int,default=32,help='labels per completed occupation count inside a block')
    parser.add_argument('--assignment',type=int,nargs='+',default=[],help='time-ordered team-assignment MILP prices')
    parser.add_argument('--assign-opening',type=int,nargs='+',default=[],help='reassign the opening before macro planning')
    parser.add_argument('--rethread',type=int,nargs='+',default=[],help='rebuild landmark approaches over unused territory')
    parser.add_argument('--harvest',action="store_true",help='price all exposed super targets when dispatching a merit carrier')
    parser.add_argument('--landmark-search',type=int,default=0,help='live-replayed inter-team landmark permutations')
    parser.add_argument('--supply-handoffs',type=int,default=0,help='replay alternative supply-team assignments')
    parser.add_argument('--transplant',type=int,default=0,help='price opening and macro combinations after crew matching')
    parser.add_argument('--overlap',type=int,nargs='+',default=[],help='begin paving the global sweep during these macro days')
    parser.add_argument('--search-flavor',type=int,nargs='+',default=[21])
    parser.add_argument('--search-starts',type=int,default=1)
    parser.add_argument('--flights',action='store_true',help='globally price scroll use on the best generated macro assignments')
    parser.add_argument('--dispatch',type=int,nargs='+',default=[0])
    supplied=list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(supplied)
    if args.keep <= 0 or args.seconds <= 0 or args.reserve < 0 or min([args.block_width,*args.blocks])<=0:
        parser.error('keep and seconds must be positive, reserve must be nonnegative')
    out_dir = Path(args.out_dir) if args.out_dir else output_directory(args.season)
    with StrictZeroSeedGuard(out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        flags={a.split('=')[0] for a in supplied if a.startswith('--')}
        context_flags = {"--season", "--purchase-exp", "--starting-food", "--playable-days",
                         "--start-grid", "--start-grid-override", "--tower-buff-override", "--out-dir"}
        if args.portfolio or flags <= context_flags:
            if flags - context_flags - {'--portfolio'}:
                parser.error('use --portfolio alone with the season and purchase, or specify a custom search')
            # Apply every arm to the given engine. Configuration indices refer
            # to relative tower ranks and crew counts in the generic Steiner
            # builder. Each arm constructs an independent opening from scratch.
            common=['--season',str(args.season),'--purchase-exp',str(args.purchase_exp),'--mode','vehicles',
                    '--keep','1','--corridors','5','--ears','0','--cashout','600','--seconds','12']
            arms=[
                ['--configs','6','--macro','8','--assignment','1','--reserve','6500',
                 '--sweep','0','1','2','--transit-price','3'],
                ['--configs','6','--endpoints','--pick','end0','--macro','8','--assignment','1',
                 '--reserve','6500','--sweep','2','--transit-price','3'],
                ['--configs','14','--endpoints','--pick','end3','--macro','22','--rethread','21',
                 '--factor-fill','1','--anchors-only','--three-opt','35','--regions','26',
                 '--sweep','2','--transit-price','2'],
            ]
            finished=0
            for arm in arms:
                trial=parser.parse_args(common+arm)
                from solver.core.scenario import options
                vars(trial).update(options(args))
                try:
                    optimize(trial,out_dir)
                except NoOpening as exc:
                    print("Infeasible portfolio arm",arm,exc,flush=True)
                else:
                    finished+=1
            if not finished:
                raise NoOpening("The shared portfolio produced no feasible opening")
        else:
            optimize(args, out_dir)


if __name__ == '__main__':
    main()
