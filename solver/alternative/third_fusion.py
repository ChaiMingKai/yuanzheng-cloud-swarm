"""Combine alternate physical walks within one fresh search.

Anchors are vertices on the recipient walk. Any contiguous slice of a
donor can replace the steps between two anchors, in either direction.
After incidence changes are priced over all crews, an integer packing
model can spend savings from one graft on another anywhere in the map.
"""

from collections import Counter, defaultdict
from random import Random

from solver.alternative.paid import Patch, apply_changes, choose, generate
from solver.alternative.recombine import materialize
from solver.sweep.global_milp import remaining_food
from solver.sweep.stitch import projected_cost, sweep_ap_room
from solver.sweep.sweep_pricing import realized_trails


def grafts(base, current, donors, limit, rng):
    m = base.mm
    old = base.s.occupied_tiles
    visits = Counter(v for p in current.values() for v in p[1:])
    move = base.eng._bagua_move_occ
    rate = m.marginal_ev_cutoff
    ap = {u: int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
          for u in m.G}
    options = {}

    def add(t, i, j, piece):
        prev = current[t][i+1:j]
        if piece == prev:
            return
        change = Counter(piece)
        change.subtract(prev)
        cells = tuple(sorted(u for u, n in change.items() if n))
        if not cells or any(v in m.portals for v in cells):
            return
        food = xp = actions = 0
        for v in cells:
            first = 0 if v in old else int(visits[v]+change[v] > 0)-int(visits[v] > 0)
            food += first*m.post_cost[v] + (change[v]-first)*move
            xp += first*m.base_exp[v]
            actions += first*ap[v]
        if (food >= 0 and xp <= 0) or xp-rate*food < -4.2:
            return
        key = t, food, xp, cells
        patch = Patch(t, i, j, tuple(piece), food, xp, actions, cells)
        if key not in options or j-i < options[key].stop-options[key].start:
            options[key] = patch

    for t, p in current.items():
        places = defaultdict(list)
        for i, u in enumerate(p):
            if u not in m.portals:
                places[u].append(i)
        for other in donors:
            for donor in other.values():
                for source in (donor, donor[::-1]):
                    anchors = [(a, i) for a, u in enumerate(source) for i in places[u]]
                    for k, (a, i) in enumerate(anchors):
                        for b, j in anchors[k+1:]:
                            if b-a > limit:
                                break
                            if b == a or j <= i or j-i > limit or abs(j-i-b+a) > 9:
                                continue
                            if b-a > 50 and rng.random() > .2:
                                continue
                            if p[i+1] == source[a+1] or p[j-1] == source[b-1]:
                                continue
                            if any(u in m.portals for u in source[a:b+1]+p[i:j+1]):
                                continue
                            add(t, i, j, source[a+1:b])
                        if 0 < len(source)-a <= limit and abs(len(source)-a-len(p)+i) <= 9:
                            if not any(u in m.portals for u in source[a:]+p[i:]):
                                add(t, i, len(p), source[a+1:])
    return list(options.values())


def search(base, pool, seed, log, rounds):
    rng = Random(seed)
    best = max(pool, key=lambda r: (r.pure_exp(), -r.total_otm))
    records = []
    seen = set()
    originals = [p for r in pool if (p := realized_trails(base, r))]
    order = sorted(pool, key=lambda r: -r.pure_exp())
    for k in range(len(pool) + rounds):
        parent = order[k] if k < len(pool) else best
        paths = realized_trails(base, parent)
        if not paths:
            continue
        donors = [p for p in originals if p != paths]
        options = grafts(base, paths, donors, 260, rng)
        ordinary = generate(base, paths, radius=26, depth=8, flip=True)
        room = sweep_ap_room(base, paths)
        supply = remaining_food(base)-projected_cost(base, paths)
        selected = choose(options+ordinary, supply, room, 4.)
        donors_used = set(options)
        chosen = [p for p in selected if p in donors_used]
        novel = donors_used.difference(ordinary)
        record = dict(parent=parent.pure_exp(), offers=len(options), unique=len(novel),
                      exclusive_picks=sum(p in novel for p in chosen),
                      grafts=len(chosen), picks=len(selected),
                      max_graft=max([p.stop-p.start for p in chosen] or [0]),
                      length=max([p.stop-p.start for p in selected] or [0]))
        records.append(record)
        if selected:
            signature = (id(parent), frozenset(selected))
            if signature in seen:
                record["duplicate"] = True
                log("fusion", record)
                continue
            seen.add(signature)
            try:
                trial, status = materialize(base, apply_changes(paths, selected), seed+k)
            except ValueError as error:
                record["rejected"] = str(error)
                log("fusion rejected", record)
                continue
            record.update(score=trial.pure_exp(), remaining=status["remaining_steps"])
            if (trial.pure_exp(), -trial.total_otm) > (best.pure_exp(), -best.total_otm):
                best = trial
                if p := realized_trails(base, best):
                    originals.append(p)
        log("fusion", record)
    return best, dict(packing=records)
