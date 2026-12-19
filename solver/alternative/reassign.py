"""Move the three ends by simultaneous, geographically disjoint exchanges."""
from random import Random

import networkx as nx

from solver.alternative.paid import apply_changes, choose, generate, optimize as paid_optimize
from solver.alternative.recombine import hot_spots, materialize, value
from solver.sweep.global_milp import remaining_food
from solver.sweep.splice import _exchange
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def neighborhood(graph, targets, ends, k):
    """See the most expensive cuts and at least one open end in a single solve."""
    focus = targets[0]
    selected = [ends[k % len(ends)]]
    if k % 3 == 0:
        selected = ends
    elif k % 3 == 1:
        selected = selected + targets[1:2]
    region = set(nx.single_source_shortest_path_length(graph, focus, cutoff=2+k%2))
    for u in selected:
        region.update(nx.single_source_shortest_path_length(graph, u, cutoff=2))
    return region


def reassign(base, paths, rng, log, trials=42):
    m = base.mm
    required = set(m.portals) | set(m.wm_super_targets) | set(m.camps)
    required |= {u for u in m.G if m.d.tiles[u].type == 201 and m.d.tiles[u].level >= 5}
    budget = remaining_food(base)
    current = paths
    start = best = value(base, paths)
    seen = set()
    events = []
    for k in range(trials):
        spots = hot_spots(base, current)
        candidates = [u for u in spots if u not in seen]
        if not candidates:
            break
        candidates.sort(key=lambda u: spots[u]+rng.uniform(0, 10), reverse=True)
        seen.add(candidates[0])
        ends = [p[-1] for p in current.values()]
        region = neighborhood(m.G, candidates, ends, k)
        room = max(0, budget + 1500 - projected_cost(base, current))
        draft = _exchange(base, current, region, required, room, rng, .8)
        if not draft or not all(a in m.G[b] or m.portals.get(a)==b
                                for p in draft.values() for a,b in zip(p,p[1:])):
            continue
        quality = value(base, draft)
        if quality <= best+.1 or min(sweep_ap_room(base,draft).values()) < -8:
            continue
        current = draft
        shifted = sum(paths[t][-1] != current[t][-1] for t in current)
        event = dict(k=k, moved_ends=shifted, saved=round(quality-best, 3))
        log("endpoint", event)
        events.append(event)
        best = quality
    return current, dict(trials=trials, events=events, food_value=round(best-start, 3))


def optimize(base, initial, seed, log, *, flip=False):
    best, records = paid_optimize(base, initial, seed, log, flip=flip)
    attempts = []
    for k in range(2):
        current = realized_trails(base, best)
        if current is None:
            break
        draft, report = reassign(base, current, Random(seed+97*k), log)
        attempts.append(report)
        if not report["events"]:
            log("no endpoint change", k)
            break
        slack = remaining_food(base)-projected_cost(base,draft)
        room = sweep_ap_room(base,draft)
        # Restore budget and action limits across all regions at once.
        options = generate(base,draft,radius=26,depth=8,flip=flip)
        edits = choose(options, slack, room, seconds=6.)
        candidate, stats = materialize(base, apply_changes(draft, edits), seed+k)
        gain = candidate.pure_exp()-best.pure_exp()
        report.update(patches=len(edits), slack=slack, gain=gain, status=stats)
        log("replayed", k, gain, candidate.s.food, candidate.total_otm, stats["remaining_steps"])
        if (gain,best.total_otm-candidate.total_otm)>(0,0):
            best = candidate
    return best, dict(substitutions=records, regions=attempts)
