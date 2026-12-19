"""Enumerate directed tree walks with selectable crew endpoints and camp side trips."""
from itertools import permutations
import networkx as nx

from solver.core.model import SimSession
from solver.opening.steiner_milp import solve_exact_steiner_tree
from solver.opening.junction import _trails
from solver.opening.planner import _run_day1_relay, _execute_phase_b_exact
from solver.alternative.run import run, estimate, log, distinct, legalize_opening


def tree_pairs(m, tower, exclude):
    blocked = set(m.wm_super_targets) | set(dict(m.wm_towers + m.supply_towers))
    tree = solve_exact_steiner_tree(m, sorted(m.badge_set-set(m.badge_bosses)),
                                   sorted([tower, *m.badge_bosses]), avoid=blocked|set(exclude))
    if not tree:
        return
    road = nx.Graph()
    road.add_edges_from((u, v) for u, a in tree["children"].items() for v in a)
    if not nx.is_tree(road):
        return
    # An approach to the merit tower is required, but it need not be the
    # *last* paving assignment. Enumerate arbitrary terminal customers.
    tips = sorted({v for v in road if road.degree(v) == 1} - {m.start_tile})
    approach = tree["leaf_anchors"][tower]
    options = []
    for x, y in permutations(tips, 2):
        for a, b in _trails(road, m.start_tile, (x, y)):
            arc = nx.shortest_path_length(road, x, approach)
            length = len(a) + len(b) - len(road) + arc
            split = len(set(a) & set(b))
            load = max(len(set(a)), len(set(b))) - split / 2
            value = length + .32 * load + .18 * arc
            options.append((value, x, y, a, b))
    seen = set()
    for value, x, y, a, b in sorted(options):
        if (x,y) in seen or len(seen) >= 5:
            continue
        seen.add((x,y))
        yield a, b


def side_trips(m, pair, radius):
    # Choose the cheapest insertion in either walk. Never introduce a new
    # portal crossing or touch a strategic target incidentally.
    taken = set().union(*pair)
    forbidden = set(m.wm_super_targets) | set(dict(m.wm_towers + m.supply_towers)) | set(m.portals)
    paths = [list(p) for p in pair]
    for camp in sorted(set(m.camps)-taken):
        opts = []
        for t, path in enumerate(paths):
            for i, u in enumerate(path[:-1]):
                if u in m.portals or path[i+1] in m.portals:
                    continue
                nears = set(m.G[camp])
                if u in nears:
                    trial = [camp] if path[i+1] in nears else [camp, u]
                    opts.append((len(trial)*10+i/10, t, i, trial))
                elif radius >= 2:
                    for v in sorted((set(m.G[u]) & nears)-taken-forbidden):
                        trip = [v, camp] if path[i+1] in nears else [v, camp, v, u]
                        penalty = m.pre_tax[v] + max(0, m.post_cost[v]-m.base_exp[v]/m.marginal_ev_cutoff)
                        opts.append((penalty + 10*(len(trip)-1)+i/10, t, i, trip))
        if opts:
            value, t, i, trip = min(opts)
            paths[t][i+1:i+1] = trip
            taken.update(trip)
    return paths


def build(m, initial, trail, tower):
    sim = initial.clone()
    todo = {1: trail[0], 2: trail[1]}
    ptr = {1:0, 2:0}
    crew = max(todo, key=lambda t: len(set(todo[t])))
    road = todo[crew]
    _run_day1_relay(m, sim, road, set(zip(road, road[1:])) & set(m.portals.items()))
    if sim.purchased != m.purchase_exp or len(sim.s.teams) < 3:
        return
    while sim.s.day <= m.s2_end:
        any_step = False
        for t in sorted(todo, key=lambda t: -(len(todo[t]) - ptr[t])):
            seq = todo[t]
            while ptr[t] < len(seq) and seq[ptr[t]] in sim.s.occupied_tiles:
                ptr[t] += 1
            if ptr[t] == len(seq):
                continue
            dest = seq[ptr[t]]
            # Route to the next *new* tile, suppressing unused return hops.
            # The trees contract both ends of any portal into one paid tile.
            if sim.execute_occ_portal_capture(t, dest, wait_days_if_needed=False):
                ptr[t] += 1
                any_step = True
                if dest in m.portals and m.portals[dest] not in sim.s.occupied_tiles:
                    if not sim.fixed_teleport(t, dest, wait_days_if_needed=False):
                        return
                break
        if all(ptr[t] == len(todo[t]) for t in todo):
            break
        if not any_step:
            sim.end_day()
    else:
        return
    # Carrier chosen by access cost after compression, not nominal endpoint.
    t = min(todo, key=lambda t: sim.occ_portal_plan(sim.s.team(t).tile_id, tower)[0])
    if _execute_phase_b_exact(m, sim, [(t, tower)], set(m.badge_bosses), allow_scroll=True):
        if m.eng.has_bagua(sim.s):
            legalize_opening(sim)
            return sim


def opening_rank(sim):
    # Revalue the remaining camps at a common price, so D14 and D15
    # openings are directly comparable even before we model their tours.
    m = sim.mm
    camps = len(set(m.camps)-sim.s.occupied_tiles)
    stage = sim.eng.camp_food(sim.s.day)
    return estimate(sim) - m.marginal_ev_cutoff * ((stage-235) * camps + 26*(sim.s.day-m.s1_end))


def openings(m, rounds=4):
    initial = SimSession(m)
    gates = sorted(m.inter_portals, key=lambda p: (min(m.bfs_dist(m.start_tile).get(u, 999) for u in p), p))
    options = []
    seen = set()
    for i in range(rounds):
        exclude = gates[0] if not i%2 else ()
        tower = m.wm_towers[-1+i//2][0]
        for a, b in tree_pairs(m, tower, exclude):
            for radius in (1, 2):
                pair = side_trips(m, (a, b), radius)
                signature = (tower, *map(tuple, pair))
                if signature in seen:
                    continue
                seen.add(signature)
                s = build(m, initial, pair, tower)
                if s is None:
                    continue
                meta = dict(tower=tower, exclude=exclude, tips=(a[-1], b[-1]), radius=radius)
                log("split", i, round(opening_rank(s)), s.s.day, s.total_otm, s.camp_food_gained,
                    [t.tile_id for t in s.s.teams], meta)
                options.append((opening_rank(s), s, meta))
    return distinct(options, 6, lambda s, meta: (meta["tower"], tuple(t.tile_id for t in s.s.teams)))


def solve(out, m, seed):
    first = openings(m)
    from solver.alternative.freight import optimize
    optimize(out, first, seed)


if __name__ == "__main__":
    run(solve)
