"""One priced network from crew creation to both mainland camp corridors.

The routes compete for the same hexes before and after the discount. There
is no pre-chosen first gate or mainland return portal. Each road segment
can purchase an optional waypoint such as an island shop. All spending is
charged to a shared calendar. The result is a proposal: route construction,
weekly claims, purchases, deadlines, movement and flights are played live.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise, permutations
from random import Random
from time import perf_counter

import networkx as nx

from solver.core.economic_ledger import snapshot
from solver.macro.co_design import linked
from solver.opening.handoff import read_path
from solver.opening.junction import _execute
from solver.opening.paired_lines import Atlas, births
from solver.opening.steiner_milp import _rank_wm_towers


@dataclass(frozen=True)
class Frame:
    main: tuple
    island: tuple
    paid: tuple
    local: tuple
    back: tuple
    first_land: tuple
    first_sea: tuple
    camp_order: tuple
    landing: int
    right_end: int


def chain_length(dist, path):
    return sum(dist[a][b] for a, b in pairwise(path))


def visit_order(m, start, required, stop=None):
    """Minimum-distance order for a small group of waypoints in one region."""
    d = {u: m.bfs_dist(u) for u in [start, *required]}
    end = (stop,) if stop is not None else ()
    return min(
        (chain_length(d, (start, *row, *end)), row)
        for row in permutations(sorted(required))
    )


def select_camps(m, origin, landing, pending, door, access, *, rank=0):
    """Partition the sites before selecting which new roads to expose.

    A short ferry can afford more mainland work. Keep the path that runs
    closest to the remote training ground on the crew arriving by sea.
    """
    from solver.macro.camp_partition import _cover

    points = sorted(pending)
    starts = origin, landing
    dist = {t: m.bfs_dist(t) for t in [*starts, *points]}
    a, b = _cover(dist, starts, points, starts)
    far = min(set(m.wm_super_targets) & dist[landing].keys(), key=dist[landing].get)
    need = m.bfs_dist(access)[door]
    full = (1 << len(points)) - 1
    options = []
    for mask in range(1, full):
        x, left = a[mask, False]
        y, right = b[full ^ mask, False]
        leave = min(dist[t][far] for t in [landing, *right])
        shore = y + need - 5
        value = x + shore + max(x, shore) * 1.06 + 2.2 * leave
        options.append((value, left, right))
    return sorted(options)[rank][1:]


def frames(
    state,
    atlas,
    *,
    scout=False,
    invert=False,
    turn=0,
    return_rank=0,
    simple=False,
    long=False,
    home_rank=0,
    order_rank=0,
):
    m = state.mm
    home = set(m.bfs_dist(m.start_tile))
    away = set(m.G) - home
    bosses = set(m.badge_bosses)
    if not bosses <= away or any(len(m.G[b]) != 1 for b in bosses):
        return
    root = tuple(t.tile_id for t in state.s.teams)
    hidden = {b: next(iter(m.G[b])) for b in bosses}
    anchors = set(away & m.badge_set) - bosses
    island_options = []
    rep = atlas.rep
    travel = nx.single_source_shortest_path_length(atlas.graph, rep[root[2]])
    for last in sorted(bosses):
        points = (anchors | set(hidden.values())) - {hidden[last]}
        for row in permutations(sorted(points)):
            path = (*row, hidden[last])
            length = travel[path[0]] + sum(m.bfs_dist(a)[b] for a, b in pairwise(path))
            island_options.append((length, path, last))
    endings = {}
    for length, path, last in sorted(island_options):
        endings.setdefault(last, path)
    for last, path in list(endings.items())[turn : turn + 1]:
        skip = {last} if scout else set()
        grades = list(permutations(sorted(bosses - skip)))
        _, paid = min(
            (sum(m.bfs_dist(a)[b] for a, b in pairwise(row)), row)
            for row in grades
            if scout or row[0] == last
        )
        tip = last if scout else path[-1]
        _, back = visit_order(m, tip, set(m.camps) & away)
        tower = _rank_wm_towers(m)[int(invert)][0]
        available = set(m.camps) & home
        reserve = min(available, key=m.bfs_dist(root[0]).get)
        mainland = home & m.badge_set
        near = min(
            available - {reserve}, key=lambda u: min(m.bfs_dist(v)[u] for v in mainland)
        )
        # Swap the camp that must be taken before the discount. The returning
        # crew is allowed to pay for either one even when the other arrives first.
        for first, other in [(near, reserve), (reserve, near), (None, reserve)]:
            marked = set(mainland)
            if first is not None:
                marked.add(first)
            candidates = []
            dist = nx.single_source_shortest_path_length(atlas.graph, rep[root[1]])
            for v in marked:
                fee, rest = visit_order(m, v, marked - {v}, tower)
                candidates.append((dist[v] + fee, (v, *rest, tower)))
            _, main = sorted(candidates)[home_rank]
            pending = available - {reserve, near}
            local = (other,) if first is not None else (reserve, near)
            start = local[-1]
            reach = sorted(
                (m.bfs_dist(back[-1])[u] + min(m.bfs_dist(v)[x] for x in pending), u, v)
                for u, v in m.portals.items()
                if u in away and v in home
            )
            if return_rank >= len(reach):
                continue
            _, door, landing = reach[return_rank]
            left, right = select_camps(
                m, start, landing, pending, door, back[-1], rank=order_rank
            )
            count = len(pending) if long else 1 if simple else 2
            first_land = (start, *left[:count])
            yield Frame(
                (root[1], *main),
                (root[2], *path, *sorted(skip)),
                paid,
                (root[0], *local),
                (tip, *back, door),
                first_land,
                (door, *right[:count]),
                tuple(sorted({reserve, near, *back})),
                landing,
                right[0],
            )


def passage(model, graph, a, b, *, width=3, axis=1, vary=0, forbidden=()):
    """Acyclic corridor with optional equal-length side branches.

    The order of equal-distance hexes can be reversed per leg. No prescribed
    list of paths is used. Width only bounds excess length, including any
    merchant visit. Endpoints are not allowed to leak flow to side paths.
    """
    if a == b:
        return {}, {}
    if forbidden:
        graph = graph.subgraph(set(graph) - set(forbidden))
    if a not in graph or b not in graph:
        return
    back = nx.single_source_shortest_path_length(graph, b)
    if a not in back:
        return
    length = back[a] + width
    lead = nx.single_source_shortest_path_length(graph, a, cutoff=length)
    valid = sorted(u for u, d in lead.items() if d + back[u] <= length)
    rank = {u: ((3 + vary) * lead[u] - (3 - vary) * back[u], axis * u) for u in valid}
    row = defaultdict(list)
    col = defaultdict(list)
    arcs = {}
    for u in valid:
        if u == b:
            continue
        for v in graph[u]:
            if (
                v == a
                or v not in rank
                or rank[v] <= rank[u]
                or lead[u] + back[v] >= length
            ):
                continue
            f = model.new_bool_var("")
            arcs[u, v] = f
            row[u].append(f)
            col[v].append(f)
    marks = {}
    for v in valid:
        model.add(sum(row[v]) - sum(col[v]) == int(v == a) - int(v == b))
        if v == a:
            continue
        hit = marks[v] = model.new_bool_var("")
        model.add(sum(col[v]) == hit)
    model.add(sum(arcs.values()) <= length)
    return arcs, marks


class JointClock:
    def __init__(self, state, atlas, frame):
        from solver.alternative.fourth import cp

        self.model = cp.CpModel()
        self.state = state
        self.frame = frame
        self.atlas = atlas
        self.m = state.mm
        self.by_cell = defaultdict(lambda: defaultdict(list))
        self.moves = defaultdict(list)

    def leg(self, phase, graph, a, b, *, width, axis, vary, avoid=()):
        rep = self.atlas.rep
        result = passage(
            self.model,
            graph,
            rep[a],
            rep[b],
            width=width,
            axis=axis,
            vary=vary,
            forbidden=avoid,
        )
        if not result:
            return False
        links, hit = result
        self.moves[phase].append((a, b, links))
        for u, h in hit.items():
            self.by_cell[rep[u]][phase].append(h)
        return True

    def build(self, seed, *, width=3, axis=1, flex=1, mode="open", market=False,
              extra_camps=False):
        fr = self.frame
        rng = Random(seed)
        m = self.m
        rep = self.atlas.rep
        old = self.state.s.occupied_tiles
        reserved = (
            set(m.wm_super_targets)
            | set(dict(m.wm_towers + m.supply_towers))
            | set(m.badge_bosses)
        )
        camps = set(m.camps)
        door = rep[fr.back[-1]]
        graph = self.atlas.graph
        home = {rep[u] for u in m.bfs_dist(m.start_tile)}
        ocean = {rep[u] for u in m.bfs_dist(fr.back[0])}
        dry = graph.subgraph(home - {rep[u] for u in m.portals})
        sea = graph.subgraph(ocean)
        ferry = fr.back[-2:]
        if market:
            h, last = ferry
            distances = m.bfs_dist(h)
            options = []
            for u in set(m.merchants) & set(distances):
                d = m.bfs_dist(u)
                extra = d[h] + d[last] - distances[last]
                alternative = min(
                    d[a] + d[b] - m.bfs_dist(a)[b]
                    for row in (fr.island[1:], fr.back[:-1])
                    for a, b in pairwise(row)
                )
                if extra <= 10:
                    options.append((extra - alternative, extra, u))
            if options:
                ferry = (h, min(options)[2], last)
        for stage, series in (
            ("land", fr.main),
            ("ocean", fr.island),
            ("award", fr.paid),
            ("home", fr.local),
            ("camp", fr.back[:-1]),
            ("ferry", ferry),
            ("trunk", fr.first_land),
            ("dock", fr.first_sea),
        ):
            for i, (a, b) in enumerate(pairwise(series)):
                avoid = set(reserved) | camps
                # The first two crews can open the return pair. The
                # contracted node is billed once and later approaches pay
                # for walking onto it, never for the hop itself.
                if stage not in ("land", "ocean"):
                    avoid.add(door)
                if extra_camps and stage in ("land", "home"):
                    avoid -= (camps & home) - set(fr.camp_order)
                if stage == "land" and i == 0 and mode == "direct":
                    terrain = dry
                elif stage in ("land", "ocean") and i == 0:
                    terrain = graph
                    if mode == "shared":
                        gate = min(
                            (u for u in m.portals if u in m.bfs_dist(m.start_tile)),
                            key=m.bfs_dist(a).get,
                        )
                        g = rep[gate]
                        if not self.leg(
                            stage,
                            terrain,
                            a,
                            gate,
                            width=width,
                            axis=axis,
                            vary=0,
                            avoid=avoid - {a, g},
                        ):
                            return False
                        a = gate
                        terrain = sea if stage == "ocean" else graph
                elif stage in ("ocean", "award", "camp", "ferry"):
                    terrain = sea
                    avoid.update(rep[u] for u in m.portals)
                else:
                    terrain = graph.subgraph(home)
                if a in old and a in m.portals:
                    avoid.discard(rep[a])
                avoid -= {rep[a], rep[b]}
                if stage in ("trunk", "dock", "home"):
                    avoid.update(
                        rep[u] for u in m.portals if rep[u] not in (rep[a], rep[b])
                    )
                extra = width + (3 if stage in ("ferry", "home", "trunk") else 0)
                if stage == "land" and i == 0 and mode == "open":
                    extra += 6
                if not self.leg(
                    stage,
                    terrain,
                    a,
                    b,
                    width=extra,
                    axis=axis if not i else rng.choice([-1, 1]),
                    vary=rng.choice([-flex, 0, flex]),
                    avoid=avoid,
                ):
                    return False
        return True

    def add_shops(self, *, distance=1, local=False, camp_radius=0):
        """An optional branch may leave and rejoin the same road junction.

        Acyclic path flows alone cannot express even one backtracking step.
        Charge both traversals and forbid buying the market twice.
        """
        m = self.m
        parties = (
            ("land", "ocean", "camp", "home", "trunk", "dock", "ferry")
            if local
            else ("land", "ocean", "camp", "ferry")
        )
        home = set(m.bfs_dist(m.start_tile))
        original = {
            (u, k): list(row)
            for u, groups in self.by_cell.items()
            for k, row in groups.items()
        }
        self.spurs = defaultdict(list)
        camps = (set(m.camps) & home) - set(self.frame.camp_order) if camp_radius else set()
        for shop in sorted((set(m.merchants) | camps) - self.state.s.occupied_tiles):
            camp = shop in camps
            if shop in home and not local and not camp:
                continue
            links = []
            for node, path in nx.single_source_shortest_path(
                m.G, shop, cutoff=camp_radius if camp else distance
            ).items():
                if node == shop or node in m.portals:
                    continue
                if set(path[1:-1]).intersection(
                    set(m.camps)
                    | set(m.merchants)
                    | set(m.portals)
                    | set(m.badge_set)
                    | set(m.wm_super_targets)
                ):
                    continue
                for stage in (("land", "home") if camp else parties):
                    active = original.get((node, stage))
                    if not active:
                        continue
                    option = self.model.new_bool_var("")
                    self.model.add(option <= sum(active))
                    links.append(option)
                    insert = list(reversed(path[:-1])) + path[1:]
                    for v in insert:
                        self.by_cell[v][stage].append(option)
                    self.spurs[stage].append((node, insert, option))
            if links:
                here = [x for (u, k), row in original.items()
                        if u == shop and (not camp or k in ("land", "home")) for x in row]
                self.model.add(sum(links) + linked(self.model, here) <= 1)

    def read(self, solver):
        out = {}
        for stage, segments in self.moves.items():
            road = []
            for a, b, edges in segments:
                seq = read_path(solver, edges, self.atlas.rep[a], self.atlas.rep[b])
                if road and seq[0] != road[-1]:
                    raise ValueError("Bad join")
                road.extend(seq[1:] if road else seq)
            first = segments[0][0]
            last = segments[-1][1]
            if stage == "dock":
                first = self.frame.landing
            out[stage] = self.atlas.expand(first, road, last)
            for node, branch, option in getattr(self, "spurs", {}).get(stage, ()):
                if solver.value(option):
                    end = out[stage].index(node) + 1
                    out[stage][end:end] = branch
        return out

    def price(
        self,
        seed,
        *,
        rush=0.02,
        vel=0.36,
        discount=1.0,
        release=0,
        spare=0,
        room=300,
        bonus=0,
        merchant=0.88,
        slope=0.04,
        bulk=0.0,
    ):
        """Post each first claim once and bill all later entries at the actual rate."""
        state = self.state
        m = self.m
        mod = self.model
        daily = m.d.level_row(state.s.level)["daily_food"]
        q1 = state.s.food + (m.s1_end - state.s.day) * daily
        q2 = q1 + (m.s2_end - m.s1_end) * daily
        rho = m.marginal_ev_cutoff
        old = {self.atlas.rep[v] for v in state.s.occupied_tiles}
        charged = set(self.frame.paid)
        move = m.eng._move_occupied
        after = m.eng._bagua_move_occ
        rng = Random(seed)
        first = self.frame.paid[0]
        # The scroll pays for travel to the first boss, not its challenge.
        flying = m.post_cost[first] + m.pre_tax[first] - m.eng._move_unoccupied
        cost = [flying]
        second = []
        expense = [m.pre_tax[first] - m.eng._move_unoccupied]
        use = []
        budget = []
        launch = []
        self.terms = {}
        owned_by_stage = defaultdict(list)

        def fee(item, tag):
            expense.append(item)
            owned_by_stage[tag].append(item)

        days = {
            t.team_id: state.team_ap_avail(t.team_id)
            + (m.s1_end - state.s.day) * m.d.season["daily_action_recovery"]
            for t in state.s.teams
        }
        cap = [[], [], []]
        for u, parts in self.by_cell.items():
            road = parts["land"] + parts["ocean"]
            paid = parts["award"]
            onward = parts["camp"] + parts["home"]
            last = parts["ferry"] + parts["trunk"] + parts["dock"]
            known = u in old
            before = 0 if known else linked(mod, road)
            pre = 0 if known else linked(mod, road + paid)
            early = 0 if known else linked(mod, road + paid + onward)
            present = 0 if known else linked(mod, road + paid + onward + last)
            if paid and u not in charged:
                add = pre - before
                use.append(add)
                fee((m.max_normal_wm - m.wm_bonus[u]) / rho * add, "merit")
                # Tower charges that wander onto a merchant also require
                # live transaction points and are priced at its map reward.
            first_count = sum(road) + sum(paid)
            unpaid = first_count - pre
            over = sum(onward) - early + pre
            outside = sum(last) - present + early
            fee(move * unpaid, "old")
            fee(after * over, "early")
            fee(after * outside, "late")
            fee(m.pre_tax[u] * pre, "badge")
            price = m.post_cost[u]
            cost.extend(
                (move * unpaid + after * over, m.pre_tax[u] * pre, price * early)
            )
            second.append(after * outside + price * (present - early))
            if u in m.camps:
                first_award = m.eng.camp_food(m.s1_end)
                second_award = m.eng.camp_food(m.s2_end)
                cost.append(-first_award * early)
                second.append(-second_award * (present - early))
                if u in self.frame.camp_order:
                    mod.add(early == 1)
                else:
                    # Other crews can still take it in the second window.
                    # Only the tier difference is an economic gain.
                    fee((second_award - first_award) * early, "advance")
            else:
                grade = price - m.base_exp[u] / rho
                if u in m.portals:
                    fee(grade * present, "toll")
                elif u in m.merchants:
                    fee(
                        grade
                        * present
                        * (1.0 if u not in m.bfs_dist(m.start_tile) else merchant),
                        "trade",
                    )
                elif grade > 0:
                    fee(grade * present * discount, "grade")
                fee(rng.uniform(-slope, slope) * present, "noise")
            ap = int(m.d.occupy_action_cost(m.d.tiles[u]).get("value") or 0)
            if ap and not known:
                if parts["home"]:
                    cap[0].append((early - pre) * ap)
                if parts["ocean"] and not parts["land"]:
                    cap[2].append(before * ap)
                if parts["land"] and not parts["ocean"]:
                    cap[1].append(before * ap)
                if parts["camp"]:
                    cap[2].append((early - pre) * ap)
                if parts["ferry"] or parts["dock"]:
                    launch.append((present - early) * ap)
                if parts["trunk"]:
                    budget.append((present - early) * ap)
        mod.add(sum(use) <= bonus)
        gap = mod.new_int_var(0, max(0, room), "")
        mod.add(sum(cost) + m.eng.camp_food(m.s1_end) + spare <= q1 + gap)
        # Estimate how much cash is needed by the other camp branches. Only
        # the live timetable can certify the remaining excursions.
        late = mod.new_int_var(0, 15000, "")
        mod.add(sum(cost) + sum(second) + release <= q2 + late)
        span = (m.s2_end - m.s1_end) * m.d.season["daily_action_recovery"]
        if len(self.frame.first_land) + len(self.frame.first_sea) - 2 >= len(
            m.camps
        ) - len(self.frame.camp_order):
            mod.add(sum(budget) <= span + 10 + len(self.frame.first_land))
            mod.add(sum(launch) <= span + 6 + len(self.frame.first_sea))
        for i, c in enumerate(cap):
            mod.add(sum(c) <= days[i] + 2)
        self.terms = {
            "q1": q1,
            "q2": q2,
            "first": sum(cost),
            "then": sum(second),
            "left": sum(budget),
            "right": sum(launch),
            "charges": sum(use),
            "miss": gap,
        }
        mod.minimize(
            sum(expense)
            + rush * sum(cost)
            + vel * (sum(launch) + sum(budget))
            + (0.19 + bulk) * gap
            + 0.18 * late
            + bulk * 0.12 * sum(second)
        )
        self.breakdown = owned_by_stage

    def fit(self, seconds, seed, *, linear=False):
        from solver.alternative.fourth import cp

        if linear:
            from solver.macro.commodity import LinearSolution

            start = perf_counter()
            solver = LinearSolution(seconds, seed)
            status = solver.solve(self.model)
            if status not in (cp.OPTIMAL, cp.FEASIBLE):
                return None, {"state": solver.status_name(status)}
            desc = {name: solver.value(x) for name, x in self.terms.items()}
            desc.update(
                state=solver.status_name(status),
                objective=round(solver.objective_value, 2),
                seconds=round(perf_counter() - start, 3),
            )
            return self.read(solver), desc
        solver = cp.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = seconds
        solver.parameters.random_seed = seed
        solver.parameters.linearization_level = 2
        status = solver.solve(self.model)
        if status not in (cp.OPTIMAL, cp.FEASIBLE):
            return None, {"state": solver.status_name(status)}
        desc = {name: solver.value(x) for name, x in self.terms.items()}
        desc.update(
            {
                name: round(solver.float_value(sum(row)), 2)
                for name, row in self.breakdown.items()
                if name != "noise"
            }
        )
        desc.update(
            state=solver.status_name(status), seconds=round(solver.wall_time, 3)
        )
        return self.read(solver), desc


def replay(s, paths, *, lead=1, early=2, late=2):
    """Check every proposal on the supplied cold-start session."""
    m = s.mm
    z = s.clone()
    if not _execute(z, {1: paths["land"], 2: paths["ocean"]}, m.s1_end + 1, lead):
        return None, "entry"
    flown, *jobs = paths["award"]
    # A flight cannot jump between disconnected physical components.
    # Reprice an actual portal crossing, including any charge it consumes.
    from solver.opening.planner import _badge_leg
    z = _badge_leg(z, 1, flown, True)
    if z is None:
        return None, "access"
    for u in jobs:
        if u not in z.s.occupied_tiles and not z.move_and_resolve(1, u):
            return None, "charged links"
    if not z.eng.has_bagua(z.s) or z.s.day > m.s1_end + 1 or z.team_wm_remaining(1) < 2:
        return None, "badge"
    source = z
    z = source.clone()
    if not _execute(z, {0: paths["home"], 2: paths["camp"]}, m.s1_end + 3, early):
        return None, "first camps"
    z._badge_frontier = source
    post = z.clone()
    coast = paths["ferry"] + paths["dock"]
    if not _execute(post, {0: paths["trunk"], 2: coast}, m.s2_end + 3, late):
        return None, "second camps"
    return (source, z, post), None


def departures(m, parts, seed, log, *, deadline=float("inf")):
    from solver.macro.road_network import merchant_debt
    from solver.sweep.global_milp import legalize_opening, portfolio_estimate

    clock = perf_counter()
    atlas = Atlas(m)
    ledger = {
        "weekly_exp": m.eng.weekly_plan.total
        * len({m.eng.calendar.cycle_of(d) for d in range(1, m.playable_days + 1)})
    }
    home = set(m.bfs_dist(m.start_tile))
    remote = (set(m.G) - home) & set(m.merchants)
    allowed = {}
    for (p, g, d), session in births(m):
        if d is None and "sleep" not in parts:
            continue
        if d is not None and "sleep" in parts:
            continue
        gap = 0 if d is None else m.bfs_dist(p[0])[d]
        if g not in allowed or gap < allowed[g][0]:
            allowed[g] = (gap, session, d)
    if not allowed:
        return
    central = min(
        allowed, key=lambda g: min(m.bfs_dist(g)[u] for u in m.badge_set & home)
    )
    _, s, delay = allowed[central]
    direct = "direct" in parts
    side = "overland" in parts
    mode = "direct" if direct else "open"
    known = set()
    scored = []
    cache = {}
    count = 9 if "all" in parts or "wide" in parts else 5
    mixed = not (direct or side or "fork" in parts)
    for i in range(count):
        if perf_counter() >= deadline:
            break
        order = 0 if direct or side else 1
        if "all" in parts and i % 2:
            order = 0
        ret_rank = (i - 6) if i >= 7 else 0
        profile = (
            "scout" in parts,
            order,
            "late" in parts and i >= 3,
            "wide" in parts,
            ret_rank,
        )
        if profile not in cache:
            cache[profile] = list(
                frames(
                    s,
                    atlas,
                    scout=profile[0],
                    home_rank=profile[1],
                    order_rank=int(profile[2]),
                    long=profile[3],
                    return_rank=profile[4],
                    simple="narrow" in parts,
                )
            )
        band = cache[profile]
        if not band:
            continue
        which = 2 if "late" in parts and i != 0 else 1 if "early" in parts else 0
        fr = band[min(which, len(band) - 1)]
        planner = JointClock(s, atlas, fr)
        build_mode = "shared" if order == 1 and i % 2 == 0 else mode
        extra_camps = "flex" in parts and i in (2, 5)
        if not planner.build(
            seed + 31 * i,
            width=(2, 3, 2, 3, 4, 4, 3, 3, 3)[i],
            axis=1 if i % 2 == 0 else -1,
            mode=build_mode,
            market=mixed and i % 4 != 3,
            extra_camps=extra_camps,
        ):
            log("no main network", i)
            continue
        if mixed:
            planner.add_shops(distance=1 + int(i in (2, 5)), local=i in (2, 3, 5),
                              camp_radius=4 if extra_camps else 0)
        planner.price(
            seed + 251 * i,
            rush=(0.015, 0.036, 0.008, 0.043, 0.027, 0.01, 0.05, 0.036, 0.036)[i],
            vel=(0.45, 1.8, 0.65, 1.35, 0.2, 0.8, 1.2, 1.8, 1.8)[i],
            room=0 if i in (0, 2, 4) else 400,
            bonus=0 if i not in (3, 6) else 2,
            merchant=(0.88, 0.93, 0.48, 0.36, 0.71, 0.58, 0.65, 0.93, 0.93)[i],
            release=m.eng.camp_food(m.s2_end) if profile[3] else 0,
            bulk=0.1 if i != 3 else 0.03,
        )
        remaining = deadline - perf_counter()
        if remaining <= 0:
            break
        paths, terms = planner.fit(
            min(remaining, 22 if profile[3] else 12), seed + i * 59, linear=mixed and i != 4
        )
        log("joint clock", i, terms)
        if not paths:
            continue
        start = 0
        for lead, early, late in ((1, 2, 2), (2, 0, 0), (1, 0, 2), (2, 2, 0)):
            answer, rejection = replay(s, paths, lead=lead, early=early, late=late)
            if not answer:
                if not start:
                    log("unavailable", i, rejection)
                start += 1
                continue
            source, z, arrive = answer
            k = (
                frozenset(z.s.occupied_tiles),
                z.s.food,
                z.s.day,
                tuple((t.tile_id, t.action_times) for t in z.s.teams),
                tuple(paths["ferry"]),
                tuple(paths["trunk"]),
                tuple(paths["dock"]),
            )
            if k in known:
                continue
            known.add(k)
            old = arrive.s.occupied_tiles
            claimed = len(set(m.camps) & old)
            badge, handover, arrival = map(snapshot, answer)
            if any(row["food_error"] or row["exp_error"] for row in (badge, handover, arrival)):
                raise ValueError("Opening ledger failed to reconcile")
            # This is the state the macro actually receives. Price remaining
            # camps at the next tier and charge each paid entrance once.
            pending = set(m.camps) - z.s.occupied_tiles
            handover_cost = (
                handover["tax"] + handover["otm"] + handover["access"]
                - handover["camp"] - len(pending) * m.eng.camp_food(m.s2_end)
            )
            back = sum(1 for u, v in pairwise(paths["land"]) if m.portals.get(u) == v)
            ability = m.d.season["daily_action_recovery"]
            ap = [
                arrive.team_ap_avail(t) + (m.s2_end - arrive.s.day) * ability
                for t in (0, 2)
            ]
            till = int(
                arrive.s.food
                + (m.s2_end - arrive.s.day)
                * m.d.level_row(arrive.s.level)["daily_food"]
            )
            quota = max(0, len(m.camps) - claimed)
            skipped = remote - old
            cost = (
                merchant_debt(arrive)
                + 25 * len(skipped)
                + max(0, quota * 970 - till) * 0.062
                + max(0, quota * 1.4 - min(ap)) * 4.0
            )
            # Rebates from camps on another date are counted by actual value.
            fee = quota * (m.eng.camp_food(arrive.s.day) - m.eng.camp_food(m.s2_end))
            # The portfolio already includes tax and gate costs via live
            # food. The ferry and first mainland roads are only a forecast.
            forecast = portfolio_estimate(arrive, ledger) - m.marginal_ev_cutoff * (
                cost + fee
            )
            due = len(pending) * (m.eng.camp_food(z.s.day) - m.eng.camp_food(m.s2_end))
            launch = portfolio_estimate(z, ledger) - m.marginal_ev_cutoff * (merchant_debt(z) + due)
            estimate = (launch + forecast) / 2
            desc = {
                "delay": delay,
                "variant": i,
                "geometry": build_mode,
                "crossings": back,
                "plan": terms,
                "first": fr.main,
                "second": fr.island,
                "after": [fr.first_land, fr.first_sea],
                "badge": badge,
                "handover": handover,
                "handover_cost": round(handover_cost, 3),
                "tax": badge["tax"],
                "gate_entries": badge["gate_entries"],
                "return_gate": fr.back[-1],
                "return_reused": fr.back[-1] in z.s.occupied_tiles,
                "late_entries": arrival["gate_entries"],
                "late_access": round(arrival["access"], 3),
                "early_camps": len(m.camps) - len(pending),
                "scout": profile[0],
                "day": source.s.day,
                "before": source.total_otm,
                "camp_day": z.s.day,
                "otm": z.total_otm,
                "cash": z.s.food,
                "ap": [z.team_ap_avail(t) for t in (0, 2)],
                "camp": z.camp_food_gained,
                "late_day": arrive.s.day,
                "late_camps": claimed,
                "late_otm": arrive.total_otm,
                "skipped": sorted(skipped),
                "balance": till,
                "slack": ap,
                "estimated": round(estimate, 2),
            }
            scored.append((estimate, z, desc))
            if z.s.day <= m.s1_end and arrive.s.day <= m.s2_end:
                break
    log("clock candidates", len(scored), round(perf_counter() - clock, 2))
    for score, z, meta in sorted(scored, key=lambda r: -r[0]):
        legalize_opening(z)
        log("clock chosen", meta)
        yield score, z, meta
