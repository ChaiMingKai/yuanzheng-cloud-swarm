"""Keep a second lane through bottlenecks needed by the final sweep.

A cheap way through a camp district can divide a valuable block. Update
the price of taking each tile when the party starts its next leg. Once the
major fights are played, charge disconnected regions for their joint access.
"""

from __future__ import annotations

from math import inf

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

from solver.macro.deferred_rewards import retime
from solver.macro.road_network import merchant_debt, merit_roads
from solver.macro.sector import execute_live_coupled_wm_harvest
from solver.macro.spatial_islands import (
    branch_shops,
    disconnected_food,
    island_allocations,
    meet_first_deadline,
)
from solver.macro.spatial_plan_districts import pave_districts
from solver.sweep.global_milp import macro_inventory, portfolio_estimate


class Lanes:
    """Extra price for taking a narrow continuation before the sweep."""

    def __init__(self, s, credit, strength, roads):
        m = s.mm
        self.m = m
        self.credit = credit
        self.strength = strength
        self.roads = roads
        self.rich = {
            v
            for v in m.G
            if m.ev_ratio[v] > m.marginal_ev_cutoff + 1.0e-7
            and m.d.tiles[v].type in (201, 203)
        }
        self.good = {
            v
            for v in m.G
            if m.ev_ratio[v] >= m.marginal_ev_cutoff - 1.0e-7
            and v not in m.wm_super_targets
        }

    def __call__(self, plan, t, target, entry):
        if self.m.mg.component_of[plan.pos(t)] != self.m.start_comp:
            return
        m = self.m
        still = self.good - plan.occ
        rich = self.rich - plan.occ
        degree = {v: sum(u in still for u in plan.nb[v]) for v in still}
        # Degree two on a valuable neighbour means at least one paid
        # entry once this cell is gone, unless a crew can finish there.
        penalty = {}
        for v in rich:
            if degree[v] <= 3:
                for u in plan.nb[v]:
                    if u in still:
                        penalty[u] = penalty.get(u, 0.0) + (
                            1.0 if degree[v] == 2 else 0.3
                        )
        if self.strength >= 0.8:
            graph = m.G.subgraph(still)
            for v in nx.articulation_points(graph):
                penalty[v] = penalty.get(v, 0.0) + 1.0
        for v, cost in penalty.items():
            if v not in m.merchants:
                entry[v] += self.strength * cost * plan.walk
        for v, amount in self.credit.items():
            if v not in plan.occ and entry.get(v, inf) < inf:
                entry[v] = max(0.08, entry[v] - self.roads * amount)


def access(s):
    """Join unserved pieces by a cheapest-bridge tree from the standing crews.

    Each bridge can serve several shops or valuable areas. Components are
    contracted only to rank candidates. No tree is imported into the walk.
    """
    m = s.mm
    owned = s.s.occupied_tiles
    rate = m.marginal_ev_cutoff
    fresh = {v for v in m.G if v not in owned and m.ev_ratio[v] >= rate - 1.0e-8}
    teams = {t.tile_id for t in s.s.teams}
    rich = {
        v
        for v in fresh
        if m.ev_ratio[v] > rate + 1.0e-7 and m.d.tiles[v].type in (201, 203, 302)
    }
    groups = [teams] + [
        c for c in nx.connected_components(m.G.subgraph(fresh)) if c & rich
    ]
    if len(groups) < 2:
        return 0.0
    nodes = sorted(m.G)
    ix = {v: i for i, v in enumerate(nodes)}
    costs = {
        v: s.eng._bagua_move_occ
        if v in owned
        else max(0.0, m.post_cost[v] - m.base_exp[v] / rate)
        for v in nodes
    }
    edges = [(ix[u], ix[v], 0.0001 + costs[v]) for u in nodes for v in m.G[u]]
    edges += [
        (ix[u], ix[v], 0.0001)
        for u, v in m.portals.items()
        if u in owned and v in owned
    ]
    arcs, cols, fees = zip(*edges)
    graph = coo_matrix((fees, (arcs, cols)), shape=(len(ix), len(ix))).tocsr()
    table = np.full((len(groups), len(groups)), inf)
    indexes = [[ix[v] for v in c] for c in groups]
    for i, start in enumerate(indexes[:-1]):
        dist = dijkstra(graph, indices=start, min_only=True)
        for j in range(i + 1, len(groups)):
            cost = float(min(dist[indexes[j]]))
            if not groups[j].isdisjoint(m.merchants):
                cost = min(
                    cost,
                    sum(
                        m.base_exp[v] / rate - m.post_cost[v] for v in groups[j] & rich
                    ),
                )
            table[i, j] = max(0.0001, cost)
    return float(minimum_spanning_tree(table).sum())


def link_price(s):
    """Cost of two distinct neighbours of every remaining high-value tile.

    The crews supply up to three initial edges. Three other edges may end
    freely. This small linear program only prices the residual graph and
    may place independent cycles. Access costs are handled separately.
    """
    import warnings

    from scipy.optimize import OptimizeWarning, linprog

    from solver.macro.wings import net_positive_high_tiles
    from solver.sweep.euler import _distances

    m = s.mm
    old = s.s.occupied_tiles
    targets = sorted(net_positive_high_tiles(m, occupied=old) - old)
    n = len(targets)
    if n < 3:
        return 0.0
    nodes = sorted(m.G)
    ix = {v: i for i, v in enumerate(nodes)}
    rate = m.marginal_ev_cutoff
    req = set(targets)
    fee = np.array(
        [
            s.eng._bagua_move_occ
            if v in req or v in old
            else 0.25 + max(0.0, m.post_cost[v] - m.base_exp[v] / rate)
            for v in nodes
        ]
    )
    distance, _ = _distances(m, nodes, ix, fee)
    x = [ix[v] for v in targets]
    prices = np.maximum(0.0, distance[:, x] - fee[x])
    edges = {}
    for i, u in enumerate(x):
        for j in np.argsort(prices[u], kind="stable")[:13]:
            if i != j:
                edges[min(i, j), max(i, j)] = prices[u, j]
    origins = [ix[t.tile_id] for t in s.s.teams]
    for j, u in enumerate(origins):
        for i in np.argsort(prices[u], kind="stable")[:15]:
            edges[i, j + n] = prices[u, i]
    # An unused crew can pair its starting edge with a free end.
    k = len(origins)
    for i in range(n + k):
        edges[i, n + k] = 0.0
    r, c = zip(*edges)
    cols = np.arange(len(edges))
    incidence = coo_matrix(
        (np.ones(2 * len(edges)), (np.r_[r, c], np.r_[cols, cols])),
        shape=(n + k + 1, len(edges)),
    ).tocsc()
    b = np.r_[np.full(n, 2.0), np.ones(k), float(k)]
    # HiGHS initializes its scheduler once per process. The downstream
    # route MILPs request a single thread and need the same setting here.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Unrecognized options detected.*",
            category=OptimizeWarning,
        )
        res = linprog(
            list(edges.values()),
            A_eq=incidence,
            b_eq=b,
            bounds=(0, 1),
            method="highs-ds",
            options={"threads": 1},
        )
    if res.status == 4:
        raise RuntimeError(f"Link pricing failed: {res.message}")
    return float(res.fun) if res.success else access(s)


def joint_lanes(m, style, log):
    from solver.opening.rush_relay import relays

    cycles = {m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)}
    ledger = {"weekly_exp": len(cycles) * m.eng.weekly_plan.total}
    physical = style.startswith("cover-")
    if physical:
        style = style.removeprefix("cover-")
    estuary = style.startswith("estuary-")
    traffic = style.startswith("traffic-")
    distribution = style.startswith("distribution-") or traffic
    passage = style.startswith("passage-") or estuary or distribution
    trade_on_route = style in ("shops", "links", "dual") or passage
    if traffic:
        from solver.opening.traffic import ready

        staged = ready(m, style.removeprefix("traffic-"), log)
        if staged is None:
            return
        s, op, choices, pair = staged
    elif distribution:
        from solver.opening.distribution import choose_distribution

        staged = choose_distribution(m, style.removeprefix("distribution-"), log)
        if staged is None:
            return
        s, op, choices, pair = staged
    elif estuary:
        from solver.opening.estuary import choose_estuary

        staged = choose_estuary(m, style.removeprefix("estuary-"), log)
        if staged is None:
            return
        s, op, choices, pair = staged
    elif passage:
        from solver.opening.passage import choose_passage

        staged = choose_passage(m, style.removeprefix("passage-"), log)
        if staged is None:
            return
        s, op, choices, pair = staged
    elif trade_on_route:
        choices = branch_shops(m, log=log, scout=style == "dual")
        s, op = max(choices, key=lambda pair: portfolio_estimate(pair[0], ledger))
    else:
        options = [
            (s, op)
            for s, op in relays(m, release=style == "scout", defer=True)
            if op["speed"] and s.s.day <= m.s1_end
        ]
        s, op = min(
            options,
            key=lambda pair: (
                pair[0].s.day,
                pair[0].total_otm,
                m.bfs_dist(pair[0].s.team(0).tile_id).get(
                    pair[1]["deferred"], len(m.G)
                ),
            ),
        )
    log("opening", op, s.s.day, s.total_otm)
    if not passage:
        choices = list(retime(s, keep=21))
        if not choices:
            return
        pair = meet_first_deadline(s, choices[0][0], log=log)
    if not pair:
        return
    early, deadline = pair
    camp_first_mode = (
        distribution
        or style.startswith("passage-camps")
        or (estuary and not style.startswith("estuary-inland"))
    )
    if camp_first_mode:
        from solver.macro.final_camps import camp_first

        choices = list(camp_first(early, keep=40, split_supply="split" in style))
    credit = merit_roads(early)
    if physical:
        from solver.macro.throughways import Throughways, cover_prices

        initial, prices0 = cover_prices(
            m, early.s.occupied_tiles, [t.tile_id for t in early.s.teams]
        )
        log(
            "throughways",
            round(initial, 2),
            sum(a > 1 for a in prices0.values()),
            sum(a < -1 for a in prices0.values()),
        )
    proposals = []
    tried = set()

    def evaluate(jobs, meta, prices):
        strength, roads, speed, pace = prices
        cfg = {
            "pace": pace,
            "toll": 8.0,
            "interior": 0.08,
            "priority": 0.0,
            "rush": 7.0,
            "mid_rush": speed,
            "merchants": 0.14,
            "foreign": (1.0, 7.0, 0.84),
        }
        policy = (
            Throughways(early, credit, strength, roads, prices0)
            if physical
            else Lanes(early, credit, strength, roads)
        )
        b = pave_districts(early, jobs, reprice=policy, **cfg)
        if b is None:
            return
        key = frozenset(b.s.occupied_tiles), b.camp_food_gained, b.total_otm
        if key in tried:
            return
        tried.add(key)
        v = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * (
            merchant_debt(b) + 0.65 * disconnected_food(b)
        )
        data = {
            "orders": jobs,
            "source": meta,
            "params": cfg,
            "strength": strength,
            "roads": roads,
        }
        if not proposals or v > max(r[0] for r in proposals):
            log(
                "lanes",
                len(tried),
                round(v, 2),
                b.s.day,
                b.total_otm,
                b.camp_food_gained,
                prices,
                meta,
            )
        proposals.append((v, b, data))

    for j, (jobs, meta) in enumerate(choices):
        if traffic:
            jobs = {**jobs, 2: deadline["leave"] + jobs[2]}
            meta = meta | {"trade": op["shops"]}
        elif trade_on_route:
            offer = min(
                island_allocations(early if camp_first_mode else s, jobs),
                key=lambda pair: pair[1]["added"],
                default=None,
            )
            if not offer and not passage:
                continue
            if offer:
                jobs, trade = offer
                meta = meta | {"trade": trade}
        evaluate(jobs, meta, (0.3, 0.4, 6.0 if j % 3 else 0.0, 0.88))
    patterns = set()
    for _, b, data in sorted(proposals, key=lambda row: -row[0]):
        jobs, meta = data["orders"], data["source"]
        pattern = frozenset(meta["later"])
        if pattern in patterns:
            continue
        patterns.add(pattern)
        for prices in (
            (0.65, 1.2, 6.0, 1.0),
            (0.85, 0.35, 4.0, 0.9),
            (0.18, 0.0, 0.0, 0.75),
            (1.1, 0.9, 0.0, 1.8),
            (0.45, 1.6, 4.0, 1.5),
            (0.11, 2.0, 7.0, 0.9),
        ):
            evaluate(jobs, meta, prices)
        if len(patterns) >= 5:
            break
    finalists = []
    price_links = style in ("links", "dual") or passage
    for j, (_, b, data) in enumerate(
        sorted(proposals, key=lambda row: -row[0])[: 18 if price_links else 12]
    ):
        if not execute_live_coupled_wm_harvest(
            b,
            allow_l5_bridge=True,
            min_bridge_level=4 if price_links and j % 3 == 2 else 5,
        ):
            continue
        if not macro_inventory(b)["sweep_eligible"]:
            continue
        tree = access(b)
        islands = disconnected_food(b)
        penalty = tree + islands * 0.7
        if price_links:
            links = link_price(b)
            data["links"] = links
            penalty = 0.58 * tree + 0.39 * islands + 0.68 * links
        if physical:
            paid, _ = cover_prices(
                m, b.s.occupied_tiles, [t.tile_id for t in b.s.teams]
            )
            data["physical"] = paid
            penalty = (
                0.49 * tree
                + 0.25 * islands
                + 0.32 * data.get("links", 0.0)
                + 0.62 * paid
            )
        rank = portfolio_estimate(b, ledger) - m.marginal_ev_cutoff * penalty
        log(
            "linked",
            round(rank, 2),
            b.s.day,
            b.wm_gained,
            b.total_otm,
            b.camp_food_gained,
            round(tree, 1),
            islands,
        )
        finalists.append(
            (
                rank,
                b,
                {"approach": op, "early": deadline, "tree": tree, "district": data},
            )
        )
    for _, b, details in sorted(finalists, key=lambda row: -row[0]):
        yield b, details
