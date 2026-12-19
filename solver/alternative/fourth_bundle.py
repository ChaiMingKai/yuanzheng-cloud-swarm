"""Jointly price long branches for idle crews and removals on saturated crews.

A column is an entire extension with an exact food, action and experience
delta, evaluated relative to the three paid paths. All columns for one
endpoint conflict. The packing model can remove paid portions elsewhere.
"""

from collections import Counter, defaultdict
from heapq import nsmallest
from random import Random
from time import perf_counter

from solver.alternative.floating_supply import (
    has_active_supply,
    initial_supply,
    ration,
    replay_supply,
    shared_claims,
    tariff,
)
from solver.alternative.fourth_circuit import circuit, report, neighborhood
from solver.alternative.paid import Patch, apply_changes, choose, generate
from solver.alternative.recombine import materialize, hot_spots
from solver.sweep.sweep_pricing import realized_trails


def extensions(base, paths, team, limit, seed, width=1850, previous=False):
    m = base.mm
    rng = Random(seed)
    path = paths[team]
    index = len(path)-1
    origin = path[-1]
    occupied = set(base.s.occupied_tiles)
    walk = base.eng._bagua_move_occ
    rho = m.marginal_ev_cutoff
    active = {u for p in paths.values() for u in p[1:]}
    retired = active-occupied
    chosen = occupied | active
    ap = {u:int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
          for u in m.G}
    # Keep already occupied portals as zero-cost links. Fresh ones change
    # both sides of a pair, which is left to the physical circuit model.
    edges = {u:[(v,False) for v in m.G[u] if v not in m.portals or v in occupied]
             for u in m.G}
    for u,v in m.portals.items():
        if u in occupied and v in occupied:
            edges[u].append((v,True))
    # A movement-only suffix is useful for reaching fresh pockets, not as
    # a final destination. Keep one shortest approach for each endpoint.
    nodes = {u:1<<i for i,u in enumerate(sorted(m.G))}
    exact = {origin: 0}
    best = {}
    ranks = {}
    frontier = [(0., origin, 0, 0, 0, (), 0, ())]
    for depth in range(1, min(105, 28+limit//100)):
        pool = {}
        for _, u, food, xp, count, trace, seen, new in frontier:
            for v, jump in edges[u]:
                if seen & nodes[v] or v==origin:
                    continue
                if v in retired and not previous:
                    continue
                if v in chosen:
                    cost = food+(0 if jump else walk)
                    reward, actions, cells = xp,count,new
                    if not cells:
                        if exact.get(v, 10**9) <= cost:
                            continue
                        exact[v] = cost
                else:
                    cost = food+m.post_cost[v]
                    reward = xp+m.base_exp[v]
                    actions = count+ap[v]
                    cells = new+(v,)
                if cost > limit:
                    continue
                deficit = cost-reward/rho
                if deficit>220:
                    continue
                score = deficit + .22*depth
                if v in retired:
                    score += 1.8
                # A plausible detour can reach a high-value target by an
                # entirely different approach, even when its price is tied.
                ref = (v, len(cells), cells[-2] if len(cells)>1 else 0)
                previous_label = pool.get(ref)
                if previous_label and previous_label[0] <= score:
                    continue
                seq = trace+(v,)
                pool[ref] = (score,v,cost,reward,actions,seq,seen|nodes[v],cells)
                if v not in chosen:
                    key = (reward, actions)
                    if key not in ranks or ranks[key]>cost:
                        best[key] = Patch(team,index,index+1,seq,cost,reward,actions,
                                          tuple(sorted(set(seq))))
                        ranks[key] = cost
        if not pool:
            break
        frontier = nsmallest(width,pool.values(),key=lambda x:x[0]+rng.random()*2.3)
    # Suppress options that spend more of both resources for less experience.
    result = []
    for patch in sorted(best.values(), key=lambda p:(p.food,-p.exp,p.ap)):
        if any(q.ap<=patch.ap and q.exp>=patch.exp for q in result):
            continue
        result.append(patch)
    return result


def joint(base, source, seed, log, mode):
    start = report(base,source)
    slack = start["food"]
    room = start["room"]
    target = max(room,key=room.get)
    if room[target]<10:
        return None, dict(reason="no long free horizon")
    budget = min(6500, max(2100, slack+1750))
    mobile = has_active_supply(base, source)
    claims = shared_claims(base, source) if mobile else None
    columns = extensions(base,source,target,budget,seed,width=1750,previous=mode%2==0)
    opts = generate(base,source,radius=32,depth=8,flip=True)
    if mobile:
        columns = list(tariff(base, source, columns, claims=claims))
        opts = list(tariff(base, source, opts, claims=claims))
    # Repeated visits shared by crews can make the conservative room negative.
    # Let one branch use the actual remaining actions on live replay instead.
    if mode%3==1:
        room = {t:max(0,n) for t,n in room.items()}
    picks = choose(columns+opts,slack,room,seconds=4.)
    selected = [p for p in picks if p in columns]
    summary = dict(idle=target, columns=len(columns), room=room, slack=slack,
                   selected=len(picks), extension=[len(p.inner) for p in selected],
                   delta=sum(p.exp for p in picks), expense=sum(p.food for p in picks))
    if not picks:
        return None,summary
    physical = apply_changes(source,picks)
    summary["plan"] = report(base, physical)
    try:
        if mobile:
            init = initial_supply(base, physical)
            credit, spans = ration(
                base.mm, base.s.occupied_tiles, physical,
                claims=claims, initial=init if any(init.values()) else None,
            )
            result, status = replay_supply(base, physical, seed, credit, spans, claims=claims)
        else:
            result, status = materialize(base,physical,seed)
    except ValueError as err:
        summary["rejected"] = str(err)
        return None,summary
    if mobile:
        result._repair_base = base
    summary.update(score=result.pure_exp(),left=result.s.food,otm=result.total_otm,
                   unfinished=status["remaining_steps"])
    return result,summary


def bundles(base, incumbent, best, seed, deadline, log):
    rng = Random(seed+33)
    current = best
    history = []
    log("bundles entry",report(base,best),{t:(p[0],p[-1],len(p)) for t,p in best.items()})
    start = perf_counter()
    heat = Counter()
    for k in range(17):
        if perf_counter()>min(deadline-30,start+min(220, max(25., (deadline-start)*0.40))):
            break
        if k%3==0 or k==1:
            trial, detail = joint(base,current,seed+k*103,log,k)
            history.append(dict(step=k, extension=detail))
            log("bundle", k, detail)
            if trial and (trial.pure_exp(), -trial.total_otm) > (
                    incumbent.pure_exp(),-incumbent.total_otm):
                log("bundle promoted", trial.pure_exp(),trial.total_otm)
                incumbent = trial
                legal = realized_trails(base, incumbent)
                if legal:
                    best = current = legal
            elif detail.get("rejected") or any(detail.get("unfinished", ())):
                legal = realized_trails(base, incumbent)
                if legal:
                    best = current = legal
            if k%3==0:
                continue
        # Change roads near the three active ends and the expensive regions
        # simultaneously. Keep each free crew's departure point in view.
        spots = hot_spots(base,current)
        area, _ = neighborhood(base,current,spots,heat,rng,1+k%6)
        for t, p in current.items():
            if len(p)<100:
                for u in (p[0], p[-1]):
                    area.update(v for v,r in base.mm.bfs_dist(u).items() if r<=3)
        heat.update(area)
        candidate, info = circuit(base,current,area,seed+23*k,5.,budget=False,
                                   duplicates=k%2==0,reverse=True,explore=0)
        if candidate:
            updated = report(base,candidate)
            info["revision"] = updated
            if min(updated["room"].values())>=-2 and updated["value"]>report(base,current)["value"]:
                current = candidate
                if updated["value"]>report(base,best)["value"]:
                    best = current
                log("bundle circuit",k,info)
        history.append(dict(step=k, circuit=info))
    if perf_counter() < deadline-165:
        from solver.alternative.fourth_relief import relief
        incumbent, best, info = relief(base, incumbent, best, seed, deadline, log)
        history.append(dict(relief=info))
    return incumbent,best,history
