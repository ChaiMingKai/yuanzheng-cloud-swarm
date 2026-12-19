"""Joint crew dispatch on chains cut from a newly computed Bagua corridor."""
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush, nsmallest
from math import ceil


from solver.macro.dispatch import replay_prefix
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


def _chains(mm, corridor, owned, length):
    """Partition a frontier-rooted forest. Movement can use every induced edge."""
    graph = mm.G.subgraph(corridor).copy()
    graph.add_edges_from((a, b) for a, b in mm.portal_pairs if a in graph and b in graph)
    parent = {u: None for u in owned}
    children = {u: [] for u in graph}
    queue = deque(sorted(owned))
    while queue:
        u = queue.popleft()
        for v in sorted(graph[u]):
            if v not in parent:
                parent[v] = u
                children[u].append(v)
                queue.append(v)
    solitary = mm.badge_set | dict(mm.wm_towers).keys() | mm.portals.keys()
    chains = []

    def branch(v):
        seq = [v]
        while len(seq) < length and v not in solitary and len(children[v]) == 1:
            child = children[v][0]
            if child in solitary:
                break
            seq.append(child)
            v = child
        chains.append(tuple(seq))
        for child in children[v]:
            branch(child)

    for u in sorted(owned):
        for child in children[u]:
            branch(child)
    return chains


def joint_openings(source, meta, *, width=64, chain_length=6, limit=4, base=None):
    """Beam over the order, orientation, actor and entry mode of ready chains.

    The label's time estimate allows simultaneous activity by all three teams.
    Final AP, portal debits, scrolls, patrol and food are evaluated by live replay.
    """
    mm = source.mm
    if base is None:
        buy = max(i for i, line in enumerate(source.lines) if line.startswith("BUY_LEVEL "))
        base = replay_prefix(source, source.lines[:buy+1])
    owned = base.s.occupied_tiles
    corridor = source.s.occupied_tiles | owned
    chains = _chains(mm, corridor, owned, chain_length)
    if not chains or len(base.s.teams) != 3:
        return []
    ids = sorted(corridor)
    index = {u: i for i, u in enumerate(ids)}
    adj = [[index[v] for v in mm.G[u] if v in index] for u in ids]
    pad = {index[u]: index[v] for u, v in mm.portals.items() if u in index and v in index}
    bit = [1 << i for i in range(len(ids))]
    old = sum(bit[index[u]] for u in owned)
    masks = [sum(bit[index[u]] for u in chain) for chain in chains]
    badge_mask = sum(bit[index[u]] for u in mm.badges)
    towers = dict(mm.wm_towers)
    bosses = set(mm.badge_bosses)
    camps = set(mm.camps)
    rho = mm.marginal_ev_cutoff
    step = base.eng._move_occupied
    arriving = base.eng._move_unoccupied
    merit = mm.max_normal_wm
    debit = int(bool(mm.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    recovery = int(mm.d.season["daily_action_recovery"])
    daily = mm.d.level_row(base.s.level)["daily_food"]
    crew = [t.team_id for t in base.s.teams]
    start_ap = tuple(base.team_ap_avail(t) for t in crew)
    time_price = max(12., (base.eng.camp_food(mm.s1_end)-base.eng.camp_food(mm.s1_end+1))*.8)

    # The same crew endpoints and owned network recur under different timetables.
    @lru_cache(maxsize=10000)
    def roads(mask, src, hot):
        dist = {src: (0., 0, ())}
        heap = [(0., src)]
        while heap:
            value, u = heappop(heap)
            if dist[u][0] != value:
                continue
            _, spent, hops = dist[u]
            for v in adj[u]:
                if mask & bit[v] and value+step < dist.get(v, (float("inf"),))[0]:
                    dist[v] = value+step, spent+step, hops
                    heappush(heap, (value+step, v))
            v = pad.get(u)
            if v is not None and mask & bit[v]:
                cost = value+.02+(merit/rho if hot and debit else 0.)
                if cost < dist.get(v, (float("inf"),))[0]:
                    dist[v] = cost, spent, hops+(ids[u],)
                    heappush(heap, (cost, v))
        return dist

    # For a fixed chain orientation the ordinary captures consume identical
    # food and AP, whichever team supplies the entry. Only buffs change.
    modes = []
    for chain in chains:
        orientations = [chain] if len(chain) == 1 else [chain, chain[::-1]]
        opts = []
        for seq in orientations:
            fst, last = index[seq[0]], index[seq[-1]]
            ap = sum(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0 for u in seq)
            net = sum(mm.pre_tax[u]+mm.post_cost[u] for u in seq)
            net -= sum(base.eng.camp_food(base.s.day) for u in seq if u in camps)
            wm_losses = [max(0, merit-mm.wm_bonus[u]) for u in seq]
            opts.append((seq, fst, last, ap, net, wm_losses))
        modes.append(opts)
    term_distance = {u: mm.bfs_dist(u, use_tp=True) for u in mm.badges}
    remaining_towers = {index[u]: k for u, k in mm.wm_towers if u in index}
    def replace(values, k, val):
        return values[:k]+(val,)+values[k+1:]

    def replay(trace):
        s = base.clone()
        work = {t: deque() for t in crew}
        for tid, seq, hops, entry in trace:
            work[tid].extend(("pad", v) for v in hops)
            work[tid].append((entry, seq[0]))
            work[tid].extend(("walk", v) for v in seq[1:])
        while s.s.day <= mm.s1_end+4 and not s.eng.has_bagua(s.s):
            changed = False
            for tid in sorted(crew, key=lambda t: -s.team_ap_avail(t)):
                if not work[tid]:
                    continue
                mode, v = work[tid][0]
                if mode == "pad":
                    ok = v in s.s.occupied_tiles and s.fixed_teleport(tid, v, wait_days_if_needed=False)
                elif mode == "hop":
                    orig = mm.portals[v]
                    ok = orig in s.s.occupied_tiles and s.fixed_teleport(tid, orig, wait_days_if_needed=False)
                elif mode == "flight":
                    ok = s.scroll_and_resolve(tid, v, wait_days_if_needed=False)
                else:
                    ok = s.move_and_resolve(tid, v, wait_days_if_needed=False)
                if ok:
                    work[tid].popleft()
                    changed = True
                    if s.eng.has_bagua(s.s):
                        break
            if not changed:
                if not any(work.values()):
                    return None
                s.end_day()
        return s if s.eng.has_bagua(s.s) else None

    # mask, positions, remaining merit, spent AP by team, stock, cash spent,
    # accumulated food-equivalent opportunity loss, reconstruction.
    initial = (old, tuple(index[t.tile_id] for t in base.s.teams),
               tuple(base.team_wm_remaining(t) for t in crew), (0, 0, 0),
               base.s.teleport_scrolls, 0, 0., ())
    states = [initial]
    finished = {}
    for depth in range(len(chains)):
        labels = {}
        for mask, loc, wm, aps, stock, spent, loss, trace in states:
            rds = [roads(mask, p, bool(w)) for p, w in zip(loc, wm)]
            for j, opts in enumerate(modes):
                if mask & masks[j]:
                    continue
                new = mask | masks[j]
                for seq, fst, last, ap, net, missed in opts:
                    gates = [v for v in adj[fst] if mask & bit[v]]
                    partner = pad.get(fst)
                    can_hop = partner is not None and mask & bit[partner]
                    if not gates and not can_hop:
                        continue
                    first = seq[0]
                    for t, road in enumerate(rds):
                        choices = []
                        entry = min((road[v] for v in gates if v in road), default=None)
                        if entry:
                            choices.append(("walk", entry[1], entry[2]))
                        if can_hop and partner in road:
                            choices.append(("hop", road[partner][1], road[partner][2]))
                        if stock and gates and (first in bosses or first in towers or
                                                entry is None or entry[1] >= 10*step):
                            choices.append(("flight", 0, ()))
                        for kind, otm, hops in choices:
                            special_hop = kind == "hop"
                            burned = debit*(len(hops)+special_hop)
                            w = max(0, wm[t]-burned)
                            if first in towers and w:
                                continue
                            used = 0 if special_hop else min(w, len(seq))
                            extra = min(wm[t], burned)*merit + sum(missed[:used])
                            if first in bosses and not used:
                                extra += max(0, mm.wm_bonus[first]-merit)
                            charge = replace(wm, t, w-used+towers.get(first, 0))
                            nxt = replace(loc, t, last)
                            duties = replace(aps, t, aps[t]+(0 if special_hop else ap))
                            cash = spent+otm+(0 if special_hop else net)-(arriving if kind=="flight" else 0)
                            days = max(0, ceil((cash-base.s.food)/daily),
                                       max(ceil((a-b)/recovery) for a,b in zip(duties,start_ap)))
                            stock_left = stock-int(kind=="flight")
                            price = loss+otm+extra/rho-(arriving if kind=="flight" else 0)
                            left = [u for u in mm.badges if not new & bit[index[u]]]
                            distance = sum(min(term_distance[u][ids[p]] for p in nxt) for u in left)
                            # A carrier that crosses cheap terrain while there are still bosses
                            # to visit needs the residual charges in the tower supply.
                            reserve = sum(charge)+sum(k for v,k in remaining_towers.items() if not new & bit[v])
                            short = max(0, sum(u in bosses for u in left)-reserve)
                            rank = (price + time_price*days + 105*(base.s.teleport_scrolls-stock_left)
                                    + 2.8*distance - 2.2*(new ^ old).bit_count() + 100*short)
                            path = trace+((crew[t], seq, hops, kind),)
                            key = (new, nxt, charge, stock_left)
                            if not left:
                                sig = (nxt, charge, stock_left)
                                if sig not in finished or rank < finished[sig][0]:
                                    finished[sig] = rank, path
                            elif key not in labels or rank < labels[key][0]:
                                labels[key] = (rank, (new,nxt,charge,duties,stock_left,cash,price,path))
        if not labels:
            break
        states = [s for _,s in nsmallest(width, labels.values(), key=lambda x:x[0])]
    roads.cache_clear()
    final = []
    signatures = set()
    for _, trace in nsmallest(max(12, 4*limit), finished.values(), key=lambda x:x[0]):
        s = replay(trace)
        if s is None:
            continue
        sig = (s.total_otm,s.wm_gained,s.bagua_day,s.s.teleport_scrolls,
               tuple((t.tile_id,s.team_wm_remaining(t.team_id)) for t in s.s.teams))
        if sig in signatures:
            continue
        signatures.add(sig)
        remaining = sum(s.team_wm_remaining(t) for t in crew) + sum(
            k for u,k in mm.wm_towers if u not in s.s.occupied_tiles)
        value = (s.total_otm + time_price*s.s.day - (s.wm_gained+remaining*merit)/rho
                 - 105*s.s.teleport_scrolls)
        final.append((value,s))
    result = []
    for i,(_,s) in enumerate(nsmallest(limit, final, key=lambda x:x[0])):
        m = dict(meta,variant=f"{meta['variant']}_joint{chain_length}_{i}", bagua_day=s.s.day,
                 pre_tax_exact=_compute_exact_prebagua_tax(mm,s.lines), otm_at_bagua=s.total_otm,
                 wm_at_bagua=s.wm_gained, camp_at_bagua=s.camp_food_gained,
                 scrolls_left=s.s.teleport_scrolls, food_at_bagua=s.s.food,
                 wm_rem_at_bagua=sum(s.team_wm_remaining(t) for t in crew),
                 occ_at_bagua=len(s.s.occupied_tiles),team_positions=[t.tile_id for t in s.s.teams],
                 team_ap=[s.team_ap_avail(t) for t in crew],
                 free_teams=[t for t in crew if not s.team_has_wm(t)])
        result.append((s,m))
    return result
