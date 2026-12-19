"""Join factor paths on the priced movement graph and replay three ordered walks."""
from __future__ import annotations

from collections import Counter
from itertools import pairwise

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def _orientations(path, graph):
    choices = {}
    for p in (path, path[::-1]):
        choices[p[0], p[-1]] = p
        if len(p) > 2 and p[0] in graph[p[-1]]:
            for i in range(1, len(p)):
                q = p[i:] + p[:i]
                choices[q[0], q[-1]] = q
        else:
            for i in range(2, len(p)):
                if p[i] in graph[p[0]]:
                    q = p[:i][::-1] + p[i:]
                    choices[q[0], q[-1]] = q
                    for j in range(len(q)-2):
                        if q[j] in graph[q[-1]]:
                            v = q[:j+1] + q[j+1:][::-1]
                            choices[v[0], v[-1]] = v
    return list(choices.values())


def stitch_paths(sim, paths, *, seed=0, fresh_toll=12):
    mm = sim.mm
    graph = mm.G.copy()
    graph.add_edges_from(mm.portal_pairs)
    ids = sorted(graph)
    ix = {u: i for i, u in enumerate(ids)}
    occupied = sim.s.occupied_tiles
    selected = {u for path in paths for u in path}
    walk = sim.eng._bagua_move_occ
    price = mm.marginal_ev_cutoff
    weight = np.array([walk if u in occupied or u in selected else
                       fresh_toll + max(0, mm.post_cost[u] - mm.base_exp[u] / price) for u in ids])
    arcs = [(ix[u], ix[v], .02 if mm.portals.get(u) == v else weight[ix[v]])
            for u in graph for v in graph[u]]
    rows, cols, values = zip(*arcs)
    network = coo_matrix((values, (rows, cols)), shape=(len(ids), len(ids))).tocsr()
    distance, predecessors = dijkstra(network, directed=True, return_predecessors=True)
    access = np.maximum(0., distance - weight[None, :])
    recovery = int(mm.d.season["daily_action_recovery"])
    teams = [t for t in sim.s.teams if t.unlocked]
    cap = [sim.team_ap_avail(t.team_id) + recovery * (sim.eng.season_days - sim.s.day) for t in teams]
    # Cutting a long path leaves its halves connected by the same free expansion
    # edge, while making it available to two different teams if AP requires it.
    limit = max(20, min((90,145,210,65)[seed%4], max(cap) // 2))
    pieces = [list(path[j:j+limit]) for path in paths for j in range(0, len(path), limit)]
    k = len(pieces)
    options = [_orientations(p, graph) for p in pieces] + [[[t.tile_id]] for t in teams]
    starts = [np.array([ix[p[0]] for p in orders]) for orders in options]
    ends = [np.array([ix[p[-1]] for p in orders]) for orders in options]
    trans = {(i,j): access[np.ix_(ends[i], starts[j])] for i in range(len(options)) for j in range(k) if i != j}
    coarse = np.zeros((len(options), len(options)))
    for key, matrix in trans.items():
        coarse[key] = matrix.min()
    ap = [sum(int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)
              for u in path if u not in occupied) for path in pieces]

    def orient(order, t, extract=False):
        cost = np.array([0.])
        last = k+t
        trace = []
        for p in order:
            scores = cost[:, None] + trans[last,p]
            if extract:
                trace.append(scores.argmin(axis=0))
            cost = scores.min(axis=0)
            last = p
        if not extract:
            return float(cost.min())
        result = []
        state = int(cost.argmin())
        for p, parents in zip(reversed(order), reversed(trace)):
            result.append(options[p][state])
            state = int(parents[state])
        return result[::-1]

    def penalty(t, load):
        return 45 * max(0, load - cap[t] + 12)

    def arc_total(order, t):
        return sum(coarse[a,b] for a,b in pairwise([k+t] + order))

    def solve(rng):
        routes = [[] for _ in teams]
        load = [0] * len(teams)
        pending = set(range(k))
        while pending:
            best = None
            for u in pending:
                alternatives = []
                for t, route in enumerate(routes):
                    excess = penalty(t,load[t]+ap[u]) - penalty(t,load[t])
                    for j in range(len(route)+1):
                        a = route[j-1] if j else k+t
                        delta = coarse[a,u] + excess
                        if j < len(route):
                            b = route[j]
                            delta += coarse[u,b]-coarse[a,b]
                        alternatives.append((delta,t,j))
                alternatives.sort()
                regret = alternatives[min(1,len(alternatives)-1)][0]-1.1*alternatives[0][0] + rng.random()*8
                if best is None or regret > best[0]:
                    best = regret,u,alternatives[0]
            _,u,(_,t,j) = best
            routes[t].insert(j,u)
            load[t] += ap[u]
            pending.remove(u)
        for _ in range(16):
            costs = [orient(r,t) + penalty(t,load[t]) for t,r in enumerate(routes)]
            approximate = [arc_total(r,t) + penalty(t,load[t]) for t,r in enumerate(routes)]
            moves = []
            for t,r in enumerate(routes):
                for i,u in enumerate(r):
                    for j in range(i+2,len(r)+1):
                        q = r[:i]+r[i:j][::-1]+r[j:]
                        moves.append((arc_total(q,t)+penalty(t,load[t])-approximate[t],t,t,q,q))
                    sub = r[:i]+r[i+1:]
                    for h,other in enumerate(routes):
                        base = sub if h==t else other
                        for j in range(len(base)+1):
                            if h==t and i==j:
                                continue
                            q = base[:j]+[u]+base[j:]
                            estimate = arc_total(q,h)+penalty(h,load[h]+(ap[u] if h!=t else 0))-approximate[h]
                            if h!=t:
                                estimate += arc_total(sub,t)+penalty(t,load[t]-ap[u])-approximate[t]
                            moves.append((estimate,t,h,sub,q))
            change = None
            gain = .01
            for _,t,h,sub,q in sorted(moves,key=lambda x:x[0])[:max(40,2*k)]:
                new = orient(q,h)+penalty(h,sum(ap[p] for p in q))-costs[h]
                if t!=h:
                    new += orient(sub,t)+penalty(t,sum(ap[p] for p in sub))-costs[t]
                if -new > gain:
                    gain,change = -new,(t,h,sub,q)
            if change is None:
                break
            t,h,sub,q = change
            routes[t], routes[h] = sub,q
            load = [sum(ap[p] for p in r) for r in routes]
        objective = sum(orient(r,t)+penalty(t,load[t]) for t,r in enumerate(routes))
        return objective,routes

    value,tours = min((solve(np.random.default_rng(seed*77+i)) for i in range(2)), key=lambda x:x[0])
    trails = {}
    for t,r in enumerate(tours):
        trail = [teams[t].tile_id]
        for q in orient(r,t,True):
            a,b = ix[trail[-1]],ix[q[0]]
            link = []
            while b!=a:
                link.append(ids[b])
                b = int(predecessors[a,b])
                if b<0:
                    raise ValueError("No travel path to a sweep component")
            trail.extend(reversed(link))
            trail.extend(q[1:])
        trails[teams[t].team_id] = trail
    return trails, {"stitch_objective":value, "pieces":k, "walk_lengths":[len(r) for r in trails.values()]}


def projected_cost(sim, trails):
    mm = sim.mm
    count = Counter(u for r in trails.values() for u in r[1:])
    hops = Counter(v for r in trails.values() for u,v in pairwise(r) if mm.portals.get(u)==v)
    fresh = set(count)-sim.s.occupied_tiles
    # Landing is free. A round trip still pays for the initial entrance,
    # even though that entrance also appears as the second landing.
    paid = fresh - hops.keys()
    for v in hops:
        u = mm.portals[v]
        if u in hops and u in fresh and v in fresh and u < v:
            paid.add(u)
    ordinary = sum(count.values()) - sum(hops.values()) - len(paid)
    return (sim.eng._bagua_move_occ*ordinary + sum(mm.post_cost[u] for u in paid)
            - sum(sim.eng.camp_food(sim.s.day) or 0 for u in fresh.intersection(mm.camps)))


def redundant_portals(mm, owned):
    """Unoccupied portal endpoints whose land components are already connected via occupied portals."""
    comp = mm.mg.component_of
    parent = {c: c for c in set(comp.values())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in mm.portals.items():
        if u in owned and v in owned:
            ru, rv = find(comp[u]), find(comp[v])
            if ru != rv:
                parent[ru] = rv
    return {
        u
        for u, v in mm.portals.items()
        if (u not in owned or v not in owned) and find(comp[u]) == find(comp[v])
    }


def sweep_ap_room(sim,trails):
    mm=sim.mm
    future=(mm.season_days-sim.s.day)*mm.d.season['daily_action_recovery']
    return {t:sim.team_ap_avail(t)+future-sum(int(mm.d.occupy_action_cost(mm.d.tiles[u]).get('value') or 0)
                                             for u in set(p[1:])-sim.s.occupied_tiles) for t,p in trails.items()}


def balance_budget(sim, trails, *, reserve=160,respect_ap=False):
    from solver.alternative.floating_supply import has_active_supply, initial_supply, ration
    from solver.macro.wings import high_tiles
    mm = sim.mm
    cost = before = projected_cost(sim,trails)
    from solver.core.economics import projected_food
    base_budget = projected_food(mm, sim.s) - reserve
    has_sup = has_active_supply(sim, trails)
    init_sup = initial_supply(sim, trails) if has_sup else None
    credit = ration(mm, sim.s.occupied_tiles, trails, initial=init_sup)[0] if has_sup else 0
    budget = base_budget + credit
    counts = Counter(v for r in trails.values() for v in r[1:])
    keep = (
        high_tiles(mm, occupied=sim.s.occupied_tiles)
        | {u for u in mm.G if mm.d.tiles[u].type in (301, 304, 305, 306)}
    )
    room=sweep_ap_room(sim,trails) if respect_ap else {}
    ap={u:int(mm.d.occupy_action_cost(mm.d.tiles[u]).get('value') or 0) for u in mm.G} if respect_ap else {}
    removed = added = 0
    while cost>budget or any(v<0 for v in room.values()):
        choices = []
        for t,p in trails.items():
            if respect_ap and cost<=budget and room[t]>=0:
                continue
            for i in range(1,len(p)):
                u = p[i]
                if u in keep or u in sim.s.occupied_tiles or counts[u]!=1:
                    continue
                if i+1<len(p) and p[i+1] not in mm.G[p[i-1]]:
                    continue
                choices.append((int(respect_ap and room.get(t,0)>=0),mm.ev_ratio[u], max(0,mm.post_cost[u]-(cost-budget)), t,i,u))
        if not choices:
            break
        _,_,_,t,i,u = min(choices)
        trails[t].pop(i)
        counts[u] -= 1
        cost -= mm.post_cost[u]
        if has_sup:
            budget = base_budget + ration(mm, sim.s.occupied_tiles, trails, initial=init_sup)[0]
        if respect_ap:
            room[t]+=ap[u]
        removed += 1
    owned = sim.s.occupied_tiles | {u for u,n in counts.items() if n}
    cheapest = min(mm.post_cost.values())
    while cost+cheapest<=budget:
        move = None
        for t,p in trails.items():
            for i,u in enumerate(p):
                if i+1<len(p) and mm.portals.get(u)==p[i+1]:
                    continue
                for v in mm.G[u]:
                    if v in owned or mm.post_cost[v]>budget-cost:
                        continue
                    if respect_ap and ap[v]>room[t]:
                        continue
                    if i+1<len(p) and v not in mm.G[p[i+1]]:
                        continue
                    rank=(mm.ev_ratio[v],-len(p),-i,-v)
                    if move is None or rank>move[0]:
                        move=rank,t,i+1,v
        if move is None:
            break
        _,t,i,u=move
        trails[t].insert(i,u)
        owned.add(u)
        cost+=mm.post_cost[u]
        if has_sup:
            budget = base_budget + ration(mm, sim.s.occupied_tiles, trails, initial=init_sup)[0]
        if respect_ap:
            room[t]-=ap[u]
        added+=1
    return {"budget":budget,"initial_cost":before,"scheduled_cost":cost,"removed":removed,"inserted":added,"crew_ap_room":room}


def replay_ordered(sim, trails, *, first_claims=None):
    """Dispatch each team's contiguous trail with banked AP and shared daily food."""
    mm = sim.mm
    cursor = {t:1 for t in trails}
    start = sim.total_otm
    recovery = sim.d.season["daily_action_recovery"]
    ap = {u:int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0) for u in mm.G}
    potential={}
    seen=set(sim.s.occupied_tiles)
    for t,path in trails.items():
        old_steps=0
        for i,(a,b) in enumerate(pairwise(path),1):
            if mm.portals.get(a)==b:
                seen.add(b)
                old_steps=0
            elif b in seen:
                old_steps+=1
            else:
                potential[t,i]=sim.eng._bagua_move_unocc+sim.eng._bagua_move_occ*old_steps
                seen.add(b)
                old_steps=0
    flights=0
    while True:
        changed = False
        future = (sim.eng.season_days-sim.s.day)*recovery
        needed = {t:sum(ap[u] for u in set(p[cursor[t]:])-sim.s.occupied_tiles) for t,p in trails.items()}
        priority = sorted(trails,key=lambda t: -needed[t] / (1+sim.team_ap_avail(t)+future))
        for t in priority:
            p=trails[t]
            while cursor[t]<len(p):
                u,v = p[cursor[t]-1:cursor[t]+1]
                if mm.portals.get(u)==v:
                    if sim.s.team(t).tile_id != v and not sim.fixed_teleport(t,u,wait_days_if_needed=False):
                        break
                elif v in sim.s.occupied_tiles:
                    cursor[t]+=1
                    continue
                elif first_claims and first_claims.get(v, t) != t:
                    # A rival arriving early would change a supply window.
                    # Wait for the assigned crew to open this crossing.
                    break
                else:
                    fly=False
                    if sim.s.teleport_scrolls:
                        gains=sorted((g for (team,i),g in potential.items() if i>=cursor[team]),reverse=True)
                        threshold=gains[min(len(gains),sim.s.teleport_scrolls)-1] if gains else 0
                        travel,_,_=sim.capture_cost(t,v)
                        fly=(travel<10**8 and travel>=threshold and
                             sim.scroll_and_resolve(t,v,wait_days_if_needed=False))
                    if fly:
                        flights+=1
                    elif not sim.move_and_resolve(t,v,wait_days_if_needed=False):
                        max_buffs = mm.d.buffs["max_buffs_per_team"]
                        if mm.d.tiles[v].type != 203 or len(sim.s.team(t).buff_ids) < max_buffs:
                            break
                        # A capped actor can transit the trial after a different team clears it.
                        # Never yank a team with unfinished steps off its own land component.
                        v_comp = mm.mg.component_of[v]
                        alternates = sorted(
                            (
                                a
                                for a in sim.s.unlocked_team_ids
                                if a != t
                                and len(sim.s.team(a).buff_ids) < max_buffs
                                and (
                                    mm.mg.component_of[sim.s.team(a).tile_id] == v_comp
                                    or cursor[a] >= len(trails[a])
                                )
                            ),
                            key=lambda a: (
                                mm.mg.component_of[sim.s.team(a).tile_id] != v_comp,
                                sim.occ_portal_plan(sim.s.team(a).tile_id, v)[0],
                            ),
                        )
                        cleared = False
                        for a in alternates:
                            if mm.mg.component_of[sim.s.team(a).tile_id] == v_comp:
                                cleared = sim.move_and_resolve(a, v, wait_days_if_needed=False)
                            else:
                                cleared = sim.execute_occ_portal_capture(a, v, wait_days_if_needed=False)
                            if cleared:
                                break
                        if not cleared:
                            break
                cursor[t]+=1
                changed=True
                break
            if changed:
                # Spend the next unit of shared food on the team closest to
                # exhausting its remaining AP capacity. Equal turns can strand
                # a long L6 trail even with enough season food.
                break
        if all(n>=len(trails[t]) for t,n in cursor.items()):
            break
        if not changed:
            if sim.s.day>=sim.eng.season_days:
                break
            sim.end_day()
    return {"otm":sim.total_otm-start,"day":sim.s.day,"scrolls_used":flights,
            "remaining_steps":[len(p)-cursor[t] for t,p in trails.items()]}
