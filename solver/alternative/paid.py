"""Replace disjoint sections of three paid walks, permitting low-return omissions."""
import warnings
from collections import Counter, defaultdict
from heapq import heappop, heappush
from typing import NamedTuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from solver.sweep.replay import polish
from solver.sweep.stitch import replay_ordered
from solver.sweep.sweep_pricing import realized_trails


class Patch(NamedTuple):
    team: int
    start: int
    stop: int
    inner: tuple
    food: int
    exp: int
    ap: int
    changed: tuple


def apply_changes(paths, choices):
    result = {t: list(p) for t,p in paths.items()}
    # Endpoints are preserved. Two substitutions may touch at one endpoint.
    for p in sorted(choices, key=lambda c: -c.start):
        result[p.team][p.start+1:p.stop] = p.inner
    return result


def choose(patches, supply, ap, seconds):
    if not patches:
        return []
    slots = defaultdict(list)
    for j, p in enumerate(patches):
        for u in p.changed:
            slots["u",u].append(j)
        for i in range(p.start, p.stop):
            slots["e",p.team,i].append(j)
    n = len(patches)
    rows, cols, data, rhs = [], [], [], []
    def row(entries, limit):
        for j, coeff in entries:
            if coeff:
                rows.append(len(rhs))
                cols.append(j)
                data.append(coeff)
        rhs.append(limit)
    for ids in slots.values():
        if len(ids)>1:
            row(((i,1.) for i in ids), 1.)
    row(((j,p.food) for j,p in enumerate(patches)), supply)
    for t, cap in ap.items():
        row(((j,p.ap) for j,p in enumerate(patches) if p.team==t), cap)
    matrix = coo_matrix((data,(rows,cols)), shape=(len(rhs),n)).tocsc()
    objective = np.array([-p.exp+.000002*p.food for p in patches])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
        result = milp(objective, integrality=np.ones(n), bounds=Bounds(0,1),
                      constraints=LinearConstraint(matrix, -np.inf, rhs),
                      options={"threads":1,"time_limit":seconds,"mip_rel_gap":0.})
    if result.x is None:
        return []
    return [p for p,x in zip(patches,result.x) if x>.5]


def reverse_sections(m, team, path, offer):
    """Reconnect distant cuts via a reversed segment and at most one new vertex.

    Retain the two outer endpoints. At each side skip up to three former
    vertices. The interior can be arbitrarily long, but cannot cross a portal.
    One of the two reconnections must be a direct graph edge.
    """
    graph = m.G
    positions = defaultdict(list)
    block = [0]
    for j, u in enumerate(path):
        positions[u].append(j)
        block.append(block[-1]+int(u in m.portals))

    for i, u in enumerate(path):
        if u in m.portals:
            continue
        # path[i], ..., path[a], ..., path[b], ..., path[j]
        # becomes path[i], path[b], ..., path[a], [w], path[j].
        for v in graph[u]:
            for b in positions[v]:
                if b < i+3 or block[b+1] != block[i]:
                    continue
                for j in range(b+1, min(len(path), b+5)):
                    if path[j] in m.portals:
                        break
                    for a in range(i+1, min(b, i+5)):
                        if path[a] in graph[path[j]] and (a>i+1 or j>b+1):
                            offer(team, i, j, path[b:a-1:-1])
                        for w in graph[path[a]]:
                            if w not in m.portals and w in graph[path[j]]:
                                offer(team, i, j, [*path[b:a-1:-1], w])


def merchant_finishes(m, paths, new, prices, radius, depth, offer):
    """Find profitable one-way approaches even when the local beam fills up.

    Work back from unclaimed merchants to bound the fresh steps still needed.
    A path rotation can put the free end at an interior cell without dropping
    a claim or paying a return toll. Never reverse a teleport.
    """
    shops = new.intersection(m.merchants)
    if not shops or depth < 1:
        return
    distance = dict.fromkeys(shops, 0)
    layer = shops
    for k in range(1, depth):
        layer = {v for u in layer for v in m.G[u] if v in new and v not in distance}
        distance.update(dict.fromkeys(layer, k))
        if not layer:
            break

    def branches(u, seq=(), cost=0.0):
        for v in m.G[u]:
            if v in seq or len(seq) + distance.get(v, depth) >= depth:
                continue
            row = seq + (v,)
            price = cost + prices[v]
            if v in shops and price < 0:
                yield row
            if len(row) < depth:
                yield from branches(v, row, price)

    for t, path in paths.items():
        stop = len(path)
        for i in range(stop - 1, -1, -1):
            u = path[i]
            if u in m.portals and i + 1 < stop and m.portals[u] == path[i + 1]:
                break
            if stop - i <= radius:
                for row in branches(u):
                    offer(t, i, stop, row)
            if u in m.portals:
                break
            if i + 2 < stop and path[-1] in m.G[u]:
                for row in branches(path[i + 1]):
                    offer(t, i, stop, tuple(path[:i:-1]) + row)


def bypasses(m, paths, old, count, prices, radius, offer):
    """Bypass costly runs using both fresh ground and paid crossings.

    A fresh-only beam cannot cross an existing road to reach a parallel
    corridor. Search from just before a loss, using a nonnegative price for
    exploration. The caller reprices the complete symmetric difference.
    """
    walk = m.eng._bagua_move_occ
    for t, path in paths.items():
        for i, start in enumerate(path[:-2]):
            lost = path[i + 1]
            if start in m.portals or lost in m.portals:
                continue
            if lost not in old and count[lost] == 1 and prices[lost] < 0.01:
                continue
            goals = defaultdict(list)
            for j in range(i + 2, min(len(path), i + radius + 1)):
                if path[j] in m.portals:
                    break
                goals[path[j]].append(j)
            if not goals:
                continue
            # Already-paid shoulders have a different price from new
            # levels. A second pass trades density for a shorter trip.
            for rent in (0.2, 3.0):
                best = {start: 0.0}
                queue = [(0.0, start, ())]
                while queue:
                    cost, u, seq = heappop(queue)
                    if cost != best[u] or len(seq) >= radius:
                        continue
                    for v in m.G[u]:
                        if v in m.portals or v == lost:
                            continue
                        fee = walk if v in old or count[v] else max(0.0, prices[v])
                        price = cost + rent + fee
                        if price >= best.get(v, float("inf")):
                            continue
                        best[v] = price
                        for j in goals.get(v, ()):
                            offer(t, i, j, seq)
                        if price <= 3 * walk + 2 * rent:
                            heappush(queue, (price, v, (*seq, v)))


def generate(base, paths, *, radius, depth, flip=False, terminal=False):
    m = base.mm
    count = Counter(u for p in paths.values() for u in p[1:])
    old = base.s.occupied_tiles
    walk = base.eng._bagua_move_occ
    new = set(m.G)-old-set(count)-set(m.portals)
    rho = m.marginal_ev_cutoff
    ap = {u:int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0) for u in m.G}
    prices = {u: m.post_cost[u]-m.base_exp[u]/rho for u in m.G}
    protected = (
        set(dict(getattr(m, "supply_towers", ())))
        | set(dict(getattr(m, "wm_towers", ())))
        | set(dict(getattr(m, "swift_towers", ())))
        | set(getattr(m, "camps", ()))
        | set(getattr(m, "badge_set", ()))
        | set(getattr(m, "wm_super_targets", ()))
    )
    buffs_cfg = getattr(getattr(m, "d", None), "buffs", None)
    max_buffs = int(buffs_cfg["max_buffs_per_team"]) if buffs_cfg else None
    trial_room = {}
    team_trials = {}
    if max_buffs is not None and hasattr(getattr(base, "s", None), "team"):
        for t, p in paths.items():
            held = len(getattr(base.s.team(t), "buff_ids", ()))
            seen_t = Counter(u for u in p[1:] if u not in old and m.d.tiles[u].type == 203)
            team_trials[t] = seen_t
            trial_room[t] = max_buffs - held - len(seen_t)
    options = {}
    def offer(t, i, j, seq):
        p = paths[t]
        delta = Counter(seq)
        delta.subtract(p[i+1:j])
        changed = tuple(sorted(u for u,k in delta.items() if k))
        if not changed:
            return
        food = xp = actions = 0
        for u in changed:
            if u in m.portals:
                return
            first = (int(count[u]+delta[u]>0)-int(count[u]>0)) if u not in old else 0
            if first < 0 and u in protected:
                return
            food += first*m.post_cost[u]+(delta[u]-first)*walk
            xp += first*m.base_exp[u]
            actions += first*ap[u]
        if (food>=0 and xp<=0) or (not terminal and xp-rho*food < -5.5):
            return
        if trial_room:
            d_trials = 0
            for u in changed:
                if u in old or m.d.tiles[u].type != 203:
                    continue
                before_t = team_trials[t][u]
                after_t = before_t + delta[u]
                d_trials += int(after_t > 0) - int(before_t > 0)
            if d_trials > trial_room[t]:
                return
            if d_trials > 0 and trial_room[t] <= 1:
                changed = (*changed, ("trial_cap", t))
        key = (t,food,xp,changed,i if terminal else None, terminal and j == len(p))
        option = Patch(t, i, j, tuple(seq), food, xp, actions, changed)
        if key not in options or j-i < options[key].stop-options[key].start:
            options[key] = option
    if terminal:
        merchant_finishes(m, paths, new, prices, radius, depth, offer)
        bypasses(m, paths, old, count, prices, radius, offer)
    for t,p in paths.items():
        if flip:
            reverse_sections(m, t, p, offer)
        for i,u in enumerate(p):
            # A landing can anchor an edit on its walking side. Never split
            # an actual teleport edge or remove an endpoint.
            if u in m.portals and (not terminal or (i+1<len(p) and m.portals[u]==p[i+1])):
                continue
            if terminal:
                # An unused reward may be a single paid step off the tour,
                # behind a cell already owned when this phase began.
                for a in m.G[u]:
                    if a not in old or a in m.portals:
                        continue
                    for w in m.G[a]:
                        if w not in new or prices[w] > 0:
                            continue
                        if i+1 == len(p) or p[i+1] in m.G[w]:
                            offer(t,i,i+1,(a,w))
                        else:
                            offer(t,i,i+1,(a,w,a,u))
            # Reconnect any two nearby points through a clean path or the
            # minimum toll on the occupied cells inside a winding section.
            for j in range(i+2, min(i+radius+1,len(p)+1)):
                if p[j-1] in m.portals:
                    break
                if j==len(p):
                    offer(t,i,j,())
                    continue
                v = p[j]
                if v in m.G[u]:
                    offer(t,i,j,())
                for w in m.G[u]:
                    if v in m.G[w]:
                        offer(t,i,j,(w,))
            # Fresh insertions and local parallel paths. The interior may
            # also replace one or more marginal vertices on a different arc.
            fringe = [(0.,u,())]
            for length in range(1,depth+1):
                nxt = []
                for price,z,seq in fringe:
                    for w in m.G[z]:
                        if w not in new or w in seq:
                            continue
                        cost = price+prices[w]
                        if cost <= 25 or (terminal and cost <= 85):
                            nxt.append((cost,w,seq+(w,)))
                if not nxt:
                    break
                fringe = []
                seen = set()
                for cost,w,seq in sorted(nxt):
                    if w in seen and not terminal:
                        continue
                    seen.add(w)
                    for j in range(i+1, min(i+8,len(p)+1)):
                        if p[j-1] in m.portals:
                            break
                        if j==len(p) or p[j] in m.G[w]:
                            offer(t,i,j,seq)
                    if (terminal and cost < 0 and 8 <= len(p)-i <= radius
                            and all(x not in m.portals for x in p[i:])):
                        offer(t,i,len(p),seq)
                    if i+1<len(p) and w in m.G[u] and (cost<0 or terminal):
                        offer(t,i,i+1,seq+(u,))
                    elif terminal and i+1<len(p) and len(seq)<=2:
                        offer(t,i,i+1,seq+seq[-2::-1]+(u,))
                    fringe.append((cost,w,seq))
                    if len(fringe)>=12:
                        break
    return list(options.values())


def optimize(base, initial, seed, log, *, flip=False):
    record = []
    incumbent = initial
    for step in range(4):
        paths = realized_trails(base, incumbent)
        if paths is None:
            log("nonlocal scroll")
            break
        if not step:
            m = base.mm
            old = base.s.occupied_tiles
            unpaid = set(m.G)-incumbent.s.occupied_tiles
            lost = Counter((m.d.tiles[u].type, m.d.tiles[u].level) for u in unpaid
                           if m.ev_ratio[u] > m.marginal_ev_cutoff + 1e-8)
            log("missed", lost)
            for t,p in paths.items():
                spent = Counter((m.d.tiles[u].type,m.d.tiles[u].level) for u in p[1:]
                                if u not in old and m.ev_ratio[u]<m.marginal_ev_cutoff-1e-8)
                log("crew",t,len(p),len(set(p)-old),spent,incumbent.team_ap_avail(t))
        options = generate(base, paths, radius=22, depth=7, flip=flip)
        ap = {t.team_id:incumbent.team_ap_avail(t.team_id) for t in incumbent.s.teams}
        selected = choose(options, incumbent.s.food, ap, seconds=6.)
        log("substitutions", step, len(options), len(selected), sum(p.food for p in selected),
            sum(p.exp for p in selected))
        if not selected:
            break
        trial = base.clone()
        stats = replay_ordered(trial, apply_changes(paths, selected))
        if not trial.eng.season_over(trial.s):
            polish(trial, variant=seed+step)
        trial.close_remaining_days()
        gain = trial.pure_exp()-incumbent.pure_exp()
        record.append({"count": len(selected), "gain": gain, "replay": stats})
        if (gain,incumbent.total_otm-trial.total_otm) <= (0,0):
            break
        incumbent = trial
    return incumbent, record
