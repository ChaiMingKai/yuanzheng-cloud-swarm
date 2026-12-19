"""Rebuild the three tours jointly via a variable-size metric closure.

After each guided local search, expand every arc into a legal physical walk.
Reprice high-throughput corridors for their actual number of paid visits.
The next closure can drop and insert ordinary captures anywhere in the map.
"""
from collections import Counter
from random import Random
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from solver.alternative.fourth_circuit import capacity, dispatch, report
from solver.sweep.stitch import balance_budget, redundant_portals
from solver.sweep.sweep_pricing import realized_trails


def reassignment(base, paths, rng, seconds, step):
    m = base.mm
    old = base.s.occupied_tiles
    paid = Counter(v for p in paths.values() for v in p[1:])
    rho = m.marginal_ev_cutoff
    walk = base.eng._bagua_move_occ
    positions = {t:p[0] for t,p in paths.items()}
    fresh = set(m.G)-old-set(m.portals)
    gain = {u:m.base_exp[u]/rho-m.post_cost[u] for u in fresh}
    special = (
        set(dict(m.supply_towers + m.wm_towers + m.swift_towers))
        | set(m.camps)
        | set(m.badge_set)
        | set(m.wm_super_targets)
    )
    required = {
        u for u in fresh
        if u in paid and (
            u in special
            or (gain[u] > 8 and m.d.tiles[u].type != 302)
        )
    }
    candidates = {u for u,g in gain.items() if g>.1} | required
    candidates.update(u for u in paid if u in fresh and gain[u]>=-.1)
    if step%3 == 1:
        candidates.update(u for u,g in gain.items() if g>=-.1 and (u in paid or any(v in paid for v in m.G[u])))
    if step%3 == 2:
        candidates.update(set(paid) & fresh)
    targets = sorted(candidates)
    index = {u:i for i,u in enumerate(targets)}
    ids = sorted(m.G)
    where = {u:i for i,u in enumerate(ids)}
    fee = {}
    redundant = redundant_portals(m, old)
    levy = (1.12, 2.25, .85, 3., 1.6)[step%5]
    for u in ids:
        if u in old or u in required:
            fee[u] = walk
        elif u in m.portals:
            fee[u] = m.post_cost[u] * (3.0 if u in redundant else 1.0)
        else:
            opening = levy+max(0., -gain[u])
            if u in candidates and u in paid:
                opening = max(opening, walk*.8)
            count = max(1, paid[u])
            fee[u] = (opening+(count-1)*walk)/count + rng.random()*.04
    triples = [(where[u], where[v], fee[v]) for u in ids for v in m.G[u]]
    triples.extend((where[u],where[v],.01) for u,v in m.portals.items())
    rows,cols,weights = zip(*triples)
    adjacency = coo_matrix((weights,(rows,cols)),shape=(len(ids),len(ids))).tocsr()
    teams = sorted(paths)
    sites = targets+[positions[t] for t in teams]
    origins = list(range(len(targets),len(sites)))
    sink = len(sites)
    selected = [where[u] for u in sites]
    distance, parent = dijkstra(adjacency, indices=selected, directed=True,
                                 return_predecessors=True)
    price = np.maximum(0., distance[:,selected]-np.array([fee[v] for v in sites]))
    table = np.zeros((sink+1,sink+1), dtype=np.int64)
    table[:-1,:-1] = np.minimum(np.rint(price*100), 1000000).astype(np.int64)
    for i,v in enumerate(targets):
        if gain[v]<0 and v not in required:
            table[:,i]+=round(-gain[v]*100)
    manager = pywrapcp.RoutingIndexManager(sink+1,len(teams), origins,[sink]*len(teams))
    router = pywrapcp.RoutingModel(manager)
    router.SetArcCostEvaluatorOfAllVehicles(router.RegisterTransitMatrix(table.tolist()))
    for i,u in enumerate(targets):
        if u not in required:
            router.AddDisjunction([manager.NodeToIndex(i)], int(round(max(.01,gain[u])*100)))
    original = []
    routes = []
    seen = set()
    demand = [int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
              for u in targets]+[0]*(len(teams)+1)
    for t in teams:
        sequence = []
        for u in paths[t][1:]:
            if u in index and u not in seen:
                sequence.append(index[u])
                seen.add(u)
        original.append(sum(demand[j] for j in sequence))
        routes.append(sequence)
    limit = capacity(base, paths)
    # The chosen endpoints pay an action while incident low-yield bridges
    # will also need actions during physical expansion.
    fraction = min(1.0, max(.80, sum(original)/max(1,len(set(paid)-old)) + .08))
    caps = [max(original[i], min(limit[t], int(fraction*limit[t])+3)) for i,t in enumerate(teams)]
    load = router.RegisterUnaryTransitVector(demand)
    router.AddDimensionWithVehicleCapacity(load,0,caps,True,"AP")
    max_buffs = int(m.d.buffs["max_buffs_per_team"])
    trial_demand = [1 if m.d.tiles[u].type == 203 else 0 for u in targets]+[0]*(len(teams)+1)
    if any(trial_demand):
        trial_orig = [sum(trial_demand[j] for j in seq) for seq in routes]
        trial_caps = [
            max(trial_orig[i], max(0, max_buffs - len(base.s.team(t).buff_ids)))
            for i,t in enumerate(teams)
        ]
        trial_load = router.RegisterUnaryTransitVector(trial_demand)
        router.AddDimensionWithVehicleCapacity(trial_load,0,trial_caps,True,"TRIAL")
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.guided_local_search_lambda_coefficient = (.07,.12,.24,.45)[step%4]
    params.time_limit.FromMilliseconds(round(1000*seconds))
    params.log_search = False
    params.sat_parameters.num_search_workers = int(__import__("os").environ.get("SOLVER_CP_WORKERS", "1"))
    router.CloseModelWithParameters(params)
    warm = router.ReadAssignmentFromRoutes(routes, True)
    if not warm:
        return None, dict(reason="infeasible starting assignment")
    sol = router.SolveFromAssignmentWithParameters(warm, params)
    if sol is None:
        return None, dict(reason="no guided assignment")
    ans = {}
    for team,t in enumerate(teams):
        cur = router.Start(team)
        p = [positions[t]]
        while True:
            nxt = sol.Value(router.NextVar(cur))
            if router.IsEnd(nxt):
                break
            a = manager.IndexToNode(cur)
            dest = manager.IndexToNode(nxt)
            j = selected[dest]
            trace = []
            while j!=selected[a]:
                trace.append(ids[j])
                j=int(parent[a,j])
                if j < 0:
                    return None, dict(reason="unreachable")
            p.extend(reversed(trace))
            cur = nxt
        ans[t] = p
    return ans, dict(size=len(targets), prior=warm.ObjectiveValue(), value=sol.ObjectiveValue(),
                     caps=caps, levy=levy)


def districts(base, incumbent, best, seed, deadline, log):
    rng = Random(seed+441)
    working = best
    data = []
    start = perf_counter()
    span = max(0., deadline - start)
    budget_end = min(deadline - 25, start + min(75., max(20., span * 0.35)))
    for k in range(6):
        left = budget_end - perf_counter()
        if left < 4.:
            break
        try:
            result, detail = reassignment(base, working, rng, min(13., left), k)
        except (ValueError, TypeError, AttributeError) as exc:
            log("metric model failed", str(exc))
            data.append(dict(error=str(exc)))
            break
        detail["step"] = k
        data.append(detail)
        if not result:
            log("metric", detail)
            working = best
            continue
        detail["physical"] = report(base,result)
        if (detail["physical"]["food"] < -3000 or detail["physical"]["food"] > 2500
                or min(detail["physical"]["room"].values())<-5):
            balance_budget(base,result,reserve=30,respect_ap=True)
        detail["balanced"] = report(base,result)
        if (min(detail["balanced"]["room"].values()) >= -2
                and detail["balanced"]["value"] >= report(base,best)["value"]-160):
            incumbent, status = dispatch(base, incumbent, result, seed+103*k, log)
            detail["live"] = status
            clean_replay = (
                not status.get("skip")
                and not status.get("rejected")
                and "pending" in status
                and not any(status["pending"])
            )
            if status.get("promoted"):
                legal = realized_trails(base, incumbent)
                if legal:
                    best = legal
            elif clean_replay and detail["balanced"]["value"] > report(base,best)["value"]:
                best = result
        working = best if (k%2 or not detail.get("live") or any(detail["live"].get("pending", ()))) else result
        log("metric", detail)
    if perf_counter() < min(deadline - 90, start + span * 0.45):
        from solver.alternative.fourth_bundle import bundles
        incumbent, best, stats = bundles(base, incumbent, best, seed, deadline, log)
        data.append(dict(bundles=stats))
    return incumbent, best, data

