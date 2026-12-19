"""Search paired trail fragments around expensive cuts on a generated sweep.

The local Euler exchange reconnects every walk crossing a ball. Afterwards
the insertion/removal packing step budgets the aggregate changes across the
whole season. Monotone moves use the live rank, never the planning score.
"""
from collections import Counter
from random import Random

import networkx as nx

from solver.alternative.paid import apply_changes, choose, generate, optimize as paid_optimize
from solver.sweep.global_milp import remaining_food
from solver.sweep.replay import polish
from solver.sweep.splice import _exchange
from solver.sweep.stitch import projected_cost, replay_ordered, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def value(base, paths):
    m = base.mm
    fresh = {u for p in paths.values() for u in p[1:]} - base.s.occupied_tiles
    return (sum(m.base_exp[u] for u in fresh)/m.marginal_ev_cutoff
            - projected_cost(base, paths))


def hot_spots(base, paths):
    m = base.mm
    counts = Counter(u for path in paths.values() for u in path[1:])
    old = base.s.occupied_tiles
    step = base.eng._bagua_move_occ
    costs = {}
    for u, n in counts.items():
        if u in m.portals:
            continue
        paid = step * (n-int(u not in old))
        surplus = m.base_exp[u]/m.marginal_ev_cutoff-m.post_cost[u] if u not in old else 0
        if paid or surplus < 0:
            costs[u] = paid + max(0.,-surplus)
    for v in m.G:
        if v in counts or v in old:
            continue
        benefit = m.base_exp[v]/m.marginal_ev_cutoff-m.post_cost[v]
        if benefit > 0 and set(m.G[v]).intersection(counts):
            costs[v] = min(18., benefit)
    return {v: loss+.5*sum(costs.get(u,0.) for u in m.G[v]) for v,loss in costs.items()}


def adjust(base, start, rng, *, trials, log):
    m = base.mm
    required = set(m.portals)|set(m.wm_super_targets)|set(m.camps)
    required |= {u for u in m.G if m.d.tiles[u].type==201 and m.d.tiles[u].level>=5}
    # A regional exchange can temporarily exceed food. The closing global
    # packing model is allowed to offset this excess in another component.
    budget = remaining_food(base)
    best = start
    start_value = quality = value(base, best)
    seen = set()
    improvements = 0
    for k in range(trials):
        spots = hot_spots(base, best)
        choices = [u for u in sorted(spots) if u not in seen]
        if not choices:
            break
        center = max(choices, key=lambda u: spots[u]+rng.uniform(0, 6))
        radius = (3, 4, 3, 2, 4)[k%5]
        region = set(nx.single_source_shortest_path_length(m.G,center,cutoff=radius))
        seen.add(center)
        if radius>=4:
            seen.update(m.G[center])
        room = max(0, budget + 1350-projected_cost(base,best))
        proposal = _exchange(base, best, region, required, room, rng, .75)
        if proposal is None:
            continue
        score = value(base,proposal)
        # Never trust a solver's inferred ordering if it left a broken edge.
        if score>quality+.15 and all(
                a in m.G[b] or m.portals.get(a)==b
                for p in proposal.values() for a,b in zip(p,p[1:])):
            best,quality=proposal,score
            improvements += 1
    log("region", improvements, round(quality-start_value, 2), projected_cost(base,best)-budget)
    return best, dict(trials=trials, improvements=improvements, food_value=quality-start_value)


def materialize(base, paths, seed, *, first_claims=None):
    trial = base.clone()
    status = replay_ordered(trial, paths, first_claims=first_claims)
    if not trial.eng.season_over(trial.s):
        polish(trial,variant=seed)
    trial.close_remaining_days()
    return trial, status


def optimize(base, initial, seed, log, *, flip=False):
    best, records = paid_optimize(base, initial, seed, log, flip=flip)
    attempts = []
    for k in range(2):
        current = realized_trails(base, best)
        if current is None:
            break
        proposal, report = adjust(base,current,Random(seed+73*k),trials=28,log=log)
        slack = remaining_food(base)-projected_cost(base,proposal)
        ap = {t:max(0,n) for t,n in sweep_ap_room(base,proposal).items()}
        options = generate(base,proposal,radius=30,depth=9,flip=flip)
        selected = choose(options, slack, ap, seconds=7.)
        if not selected and slack<0:
            log("debt",slack)
            break
        paid = apply_changes(proposal, selected)
        candidate, stats = materialize(base, paid, seed+k)
        gain = candidate.pure_exp()-best.pure_exp()
        report.update(patches=len(selected), slack=slack, gain=gain, status=stats)
        attempts.append(report)
        log("replayed",k,gain,candidate.s.food,candidate.total_otm,stats["remaining_steps"])
        if gain>=0 and (gain>0 or best.total_otm>candidate.total_otm):
            best = candidate
        elif not report["improvements"]:
            break
    return best, dict(substitutions=records, regions=attempts)
