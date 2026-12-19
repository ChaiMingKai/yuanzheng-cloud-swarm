"""Schedule a path cover against the live expedition rules and finish the food budget."""
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import dataclass
import heapq
from itertools import groupby
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"

from rules_engine import Action, ActionKind


@dataclass(slots=True)
class _Tree:
    distance: dict
    parent: dict

    def trace(self, node):
        steps = []
        while self.parent[node] is not None:
            prev, kind = self.parent[node]
            steps.append((kind, node))
            if prev is None:
                break
            node = prev
        steps.reverse()
        return steps


def _portal(sim, team, entrance):
    return sim.fixed_teleport(team, entrance, wait_days_if_needed=False)


def _scroll_owned(sim, team, target):
    return sim.scroll_reposition(team, target)


class _Board:
    def __init__(self, sim, variant):
        self.mm = sim.mm
        self.adj = {u: tuple(sorted(nbs)) for u, nbs in self.mm.G.adj.items()}
        self.portals = self.mm.portals
        self.exp = self.mm.base_exp
        self.typ = {u: sim.d.tiles[u].type for u in self.adj}
        self.ap = {u: int(sim.d.occupy_action_cost(sim.d.tiles[u]).get("value") or 0)
                   for u in self.adj}
        self.rho = max(0.01, self.mm.marginal_ev_cutoff)
        self.variant = int(variant)
        self.price = int(sim.eng._v10["blocks"]["merchant"]["exchange_price"]["value"])
        self.buffs = dict(self.mm.supply_towers + self.mm.wm_towers)
        self.camps = set(self.mm.camps)
        self.report = Counter()

    def adjacent(self, u, v):
        return v in self.adj[u] or self.portals.get(u) == v

    def refresh(self, sim):
        bagua = sim.eng.has_bagua(sim.s)
        self.walk = sim.eng._bagua_move_occ if bagua else sim.eng._move_occupied
        self.move = sim.eng._bagua_move_unocc if bagua else sim.eng._move_unoccupied
        self.cost = (self.mm.post_cost if bagua else
                     {u: c + self.mm.pre_tax[u] for u, c in self.mm.post_cost.items()})
        self.camp = sim.eng.camp_food(sim.s.day) or 0

    def degree_value(self, u):
        """Food-equivalent surplus above the map's marginal knapsack tile."""
        return (self.exp[u] / self.rho - self.cost[u]
                + (self.camp if u in self.camps else 0)
                + 14 * self.buffs.get(u, 0))

    def forecast(self, sim):
        days = sim.eng.season_days - sim.s.day
        return sim.s.food + days * sim.d.level_row(sim.s.level)["daily_food"]

    def scroll_price(self, sim):
        days = sim.eng.season_days - sim.s.day
        left = sim.s.teleport_scrolls
        # A scroll always saves the last frontier move. Its additional value
        # depends on how many path restarts are still ahead.
        return min(self.move + (52, 80, 35, 105)[self.variant % 4],
                   max(0, days * 7 + sim.s.food / 200 - 10 * max(0, left - 1)))

    def frontier(self, occ):
        return {u for u, nbs in self.adj.items() if u not in occ and any(v in occ for v in nbs)}

    def can_pay(self, sim, u, ap, supply, movement):
        challenge = self.cost[u] - self.move - (self.mm.supply_save[u] if supply else 0)
        return (sim.s.food >= movement + challenge and ap >= self.ap[u] and
                (self.typ[u] != 302 or sim.can_trade()))

    def travel(self, sim, team, weights, frontier, allow_bridge=True):
        """One shortest-path tree for every possible path entry for this team.

        Walking on owned territory, opening a new connector, flying to a current
        frontier, and crossing a fixed portal each have their own transition.
        First captures must be affordable today. Subsequent captures can resume
        after a daily grant. The distance is travel regret in food units.
        """
        tm = sim.s.team(team)
        occ = sim.s.occupied_tiles
        ap = sim.team_ap_avail(team)
        supply = sim.team_has_supply(team)
        buff_cost = 9 * int(supply) + 23 * int(sim.team_has_wm(team))
        src = tm.tile_id
        dist, parents = {src: 0.0}, {src: None}
        # Until the first capture, track exact ordinary walking food as well.
        pre = {src: 0}
        queue = [(0., src)]
        if sim.s.teleport_scrolls:
            charge = self.scroll_price(sim)
            targets = sim.eng.flying_targets(sim.s, team)
            for u in sorted(targets - occ):
                if self.can_pay(sim, u, ap, supply, 0):
                    d = charge - self.move + weights[u]
                    dist[u], parents[u], pre[u] = d, (None, "fly"), -1
                    queue.append((d, u))
            for u in targets & occ:
                if charge < dist.get(u, 1e12):
                    dist[u], parents[u], pre[u] = charge, (None, "fly"), 0
                    queue.append((charge, u))
            heapq.heapify(queue)
        while queue:
            d, u = heapq.heappop(queue)
            if d != dist[u]:
                continue
            paid = pre[u]
            if not allow_bridge and u not in occ and u != src:
                continue
            for v in self.adj[u]:
                if v in occ:
                    nd = d + self.walk
                    before = paid + self.walk if paid >= 0 else -1
                    if before > sim.s.food:
                        continue
                else:
                    nd = d + weights[v]
                    before = -1
                    if paid >= 0 and not self.can_pay(sim, v, ap, supply, paid + self.move):
                        continue
                if nd < dist.get(v, 1e12):
                    dist[v], parents[v], pre[v] = nd, (u, "walk"), before
                    heapq.heappush(queue, (nd, v))
            v = self.portals.get(u)
            if v is not None:
                nd = d + .025 + buff_cost
                if nd < dist.get(v, 1e12):
                    dist[v], parents[v] = nd, (u, "portal")
                    pre[v] = paid if v in occ else -1
                    heapq.heappush(queue, (nd, v))
        return _Tree(dist, parents)

    def execute(self, sim, team, steps, limit=None):
        """Coalesce ordinary occupied walking into the engine's native OTM action."""
        before = len(sim.s.occupied_tiles)
        prev = sim.s.team(team).tile_id
        for kind, u in steps:
            if limit is not None and len(sim.s.occupied_tiles) - before >= limit:
                break
            if kind == "walk" and u in sim.s.occupied_tiles:
                prev = u
                continue
            if kind == "portal":
                if sim.s.team(team).tile_id == u:
                    prev = u
                    continue
                was_fresh = u not in sim.s.occupied_tiles
                if not _portal(sim, team, prev):
                    break
                self.report["portal_hops"] += 1
                self.report["portal_arrivals_captured"] += int(was_fresh)
            elif kind == "fly":
                if u in sim.s.occupied_tiles:
                    ok = _scroll_owned(sim, team, u)
                else:
                    ok = sim.scroll_and_resolve(team, u, wait_days_if_needed=False)
                if not ok:
                    break
                self.report["scrolls_used"] += 1
            elif not sim.move_and_resolve(team, u, wait_days_if_needed=False):
                break
            prev = u
        return len(sim.s.occupied_tiles) - before


def _runs(board, paths, occupied):
    for path in paths:
        if len(path) > 2 and board.adjacent(path[0], path[-1]):
            pivot = next((i for i, u in enumerate(path) if u in occupied), None)
            if pivot is not None:
                path = path[pivot:] + path[:pivot]
        for taken, group in groupby(path, key=occupied.__contains__):
            if not taken:
                yield tuple(group)


def _orders(board, run, distances):
    """Expose endpoints with path rotations before allowing an interior split."""
    n = len(run)
    if n == 1:
        yield run, 0
        return
    approaches = {}
    is_cycle = n > 2 and board.adjacent(run[0], run[-1])
    for seq in (run, run[::-1]):
        approaches[(seq[0], seq[1])] = (seq, 0)
        if is_cycle:
            # The most accessible entry per team plus the strongest local prizes.
            indices = set()
            for d in distances:
                indices.update(heapq.nsmallest(3, range(n), key=lambda i: d.get(seq[i], 1e12)))
            indices.update(heapq.nlargest(3, range(n), key=lambda i: board.degree_value(seq[i])))
            for i in sorted(indices):
                rotated = seq[i:] + seq[:i]
                approaches[(rotated[0], rotated[1])] = (rotated, 0)
            continue
        for i in range(2, n):
            if board.adjacent(seq[0], seq[i]):
                rotated = seq[:i][::-1] + seq[i:]
                approaches[(rotated[0], rotated[1])] = (rotated, 0)
        if n > 4:
            indices = set()
            for d in distances:
                indices.update(heapq.nsmallest(2, range(1, n-1),
                                               key=lambda i: d.get(seq[i], 1e12)))
            indices.add(max(range(1, n-1), key=lambda i: board.degree_value(seq[i])))
            for i in sorted(indices):
                approaches.setdefault((seq[i], seq[i+1]), (seq[i:], min(i, n-i)))
    yield from approaches.values()


def _path_insertions(board, seq, runs, values):
    """Splice short whole runs between adjacent steps without extra occupied travel."""
    if len(seq) < 2:
        return seq, 0
    by_start = {}
    used = set(seq)
    for run in runs:
        if len(run) <= 12 and run[0] not in used and run[-1] not in used:
            for r in ((run,) if len(run) == 1 else (run, run[::-1])):
                by_start.setdefault(r[0], []).append(r)
    result, inserted = [seq[0]], 0
    for v in seq[1:]:
        options = [r for a in board.adj[result[-1]] for r in by_start.get(a, ())
                   if r[0] not in used and board.adjacent(r[-1], v)]
        if options:
            r = max(options, key=lambda nodes: sum(values[u] + 8 for u in nodes))
            if sum(values[u] + 8 for u in r) >= 0:
                result.extend(r)
                used.update(r)
                inserted += len(r)
        result.append(v)
    return tuple(result), inserted


def replay_paths(sim, paths, *, variant=0):
    """Replay disjoint sweep paths. Mutate the session, leaving its final day open."""
    board = _Board(sim, variant)
    paths = [tuple(map(int, path)) for path in paths]
    paths = [p[:-1] if len(p) > 1 and p[0] == p[-1] else p for p in paths if p]
    targets = {u for path in paths for u in path}
    if not targets.issubset(board.adj):
        raise ValueError("sweep path contains a tile outside the walkable graph")
    for path in paths:
        if any(not board.adjacent(a, b) for a, b in zip(path, path[1:])):
            raise ValueError("sweep path contains a nonadjacent pair")
    start_occ = set(sim.s.occupied_tiles)
    start_otm, start_day = sim.total_otm, sim.s.day
    unreachable = False
    while not sim.eng.season_over(sim.s):
        board.refresh(sim)
        occ = sim.s.occupied_tiles
        remaining = targets - occ
        if not remaining:
            break
        days = sim.eng.season_days - sim.s.day
        if days == 0 and sim.s.food <= 960:
            break
        if days and sim.s.food < board.move:
            sim.end_day()
            continue
        runs = list(_runs(board, paths, occ))
        available = board.forecast(sim)
        target_cost = sum(board.cost[u] - (board.camp if u in board.camps else 0)
                          for u in remaining)
        shortage = (target_cost + len(runs) * 24 - available) / max(320, available)
        # When the whole cover cannot fit, rank the prefix we can actually afford.
        urgency = min(3., max(0.3, .55 + 5 * shortage) + (1 if days < 9 else 0))
        scores = {u: board.degree_value(u) for u in board.adj if u not in occ}
        weights = {u: max(3., 8 - min(40, scores[u]) * .45) if u in remaining
                   else max(7., 12 - scores[u]) for u in scores}
        frontier = board.frontier(occ) if sim.s.teleport_scrolls else ()
        teams = [t for t in sim.s.teams if t.unlocked]
        trees = {t.team_id: board.travel(sim, t.team_id, weights, frontier) for t in teams}
        distances = [tree.distance for tree in trees.values()]
        best, plan = -1e100, None
        for run in runs:
            for seq, split in _orders(board, run, distances):
                entry, tail = seq[0], seq[-1]
                n = len(seq)
                window = min(n, 10)
                mean = sum(max(-35., min(100., scores[u])) for u in seq[:window]) / window
                prize = max((min(1000., scores[u]) / (1 + i * .4)
                             for i, u in enumerate(seq[:22])), default=0)
                exit_cost = (9 if n > 1 and not any(v in remaining and v != seq[-2]
                                                    for v in board.adj[tail]) else 0)
                # A new run costs one future transfer. Clear cheap short islands
                # when locally accessible, before all three teams leave the area.
                run_bonus = 10 if n < 4 else min(13, n * .7)
                worth = (mean * (.56, .80, .40, 1.05)[variant % 4] * urgency
                         + .20 * max(0, prize - 40) + run_bonus - exit_cost
                         - (20 + min(20, split)) * bool(split))
                for t in teams:
                    team = t.team_id
                    tree = trees[team]
                    d = tree.distance.get(entry)
                    if d is None:
                        continue
                    # The entry's own occupation is part of the sweep, not a transfer.
                    incoming = tree.parent[entry]
                    if incoming is not None and incoming[1] != "portal":
                        d -= weights[entry]
                    overflow = max(0, t.action_times + sim.d.season["daily_action_recovery"]
                                   - sim.d.season["max_action_storage"])
                    bonus = min(5, overflow) + (2 if team == sim.s.current_team_id else 0)
                    if sim.team_has_wm(team):
                        bonus += min(90, board.mm.wm_bonus[entry] / board.rho)
                    candidate = worth - d + bonus
                    if candidate > best:
                        best, plan = candidate, (team, seq, split)
        if plan is None:
            if days and (sim.s.food < max(board.cost.values()) * 3 or
                         any(sim.team_ap_avail(t.team_id) < 2 for t in teams)):
                sim.end_day()
                continue
            unreachable = True
            break
        team, seq, split = plan
        approach = trees[team].trace(seq[0])
        # Starting a second, costly transfer late in a food-poor day rarely pays.
        # Banking the few remaining food/AP keeps the team's current path available.
        if days > 1 and sim.s.food < max(board.move + 20, min(board.cost[u] for u in remaining
                                                              if board.cost[u] > 0)):
            if best < -16 and sim.s.food < 120:
                sim.end_day()
                continue
        seq, inserted = _path_insertions(board, seq, runs, scores)
        steps = list(approach)
        for a, b in zip(seq, seq[1:]):
            steps.append(("portal" if board.portals.get(a) == b else "walk", b))
        count = board.execute(sim, team, steps, limit=16 if days > 8 else 8)
        board.report["planning_rounds"] += 1
        board.report["interior_starts"] += int(bool(split))
        board.report["insertion_tiles_planned"] += inserted
        if not count:
            if days:
                sim.end_day()
            else:
                break
    taken = sim.s.occupied_tiles - start_occ
    left = targets - sim.s.occupied_tiles
    return dict(board.report, paths=len(paths), target_count=len(targets), captured=len(taken),
                target_captured=len(taken & targets), bridge_captured=len(taken - targets),
                remaining_count=len(left), remaining_targets=sorted(left),
                start_day=start_day, day=sim.s.day, otm_food=sim.total_otm - start_otm,
                food=sim.s.food, disconnected=unreachable)


@dataclass(frozen=True, slots=True)
class _Pick:
    team: int
    tile: int
    kind: str
    portals: tuple
    gain: int
    net: int
    otm: int
    next_value: float

    def steps(self, board):
        if self.kind == "fly":
            return [("fly", self.tile)]
        steps = []
        for pad in self.portals:
            steps.extend((("walk", pad), ("portal", board.portals[pad])))
        if self.kind != "portal":
            steps.append(("walk", self.tile))
        return steps


def _prices(board, sim, team, frontier):
    """Enumerate single captures over strictly occupied territory and fixed portals."""
    tm, occ = sim.s.team(team), sim.s.occupied_tiles
    walk, budget = board.walk, sim.s.food
    src = tm.tile_id
    owned = {src: (0, ())}
    fresh = {}
    queue = [(0, 0, src)]
    while queue:
        food, hops, u = heapq.heappop(queue)
        if food != owned[u][0] or hops != len(owned[u][1]):
            continue
        portals = owned[u][1]
        for v in board.adj[u]:
            if v in occ:
                nfood = food + walk
                if nfood > budget:
                    continue
                old = owned.get(v)
                if old is None or (nfood, hops) < (old[0], len(old[1])):
                    owned[v] = nfood, portals
                    heapq.heappush(queue, (nfood, hops, v))
            else:
                nfood = food + board.move
                old = fresh.get(v)
                if nfood <= budget and (old is None or (nfood, hops) < (old[0], len(old[1]))):
                    fresh[v] = nfood, portals, "walk"
        v = board.portals.get(u)
        if v is None:
            continue
        chain = portals + (u,)
        if v in occ:
            old = owned.get(v)
            if old is None or (food, hops + 1) < (old[0], len(old[1])):
                owned[v] = food, chain
                heapq.heappush(queue, (food, hops + 1, v))
        else:
            old = fresh.get(v)
            if old is None or (food, hops + 1) < (old[0], len(old[1])):
                fresh[v] = food, chain, "portal"
    for u, (food, portals, kind) in fresh.items():
        yield u, food, portals, kind
    if sim.s.teleport_scrolls:
        for u in sim.eng.flying_targets(sim.s, team) - occ:
            yield u, 0, (), "fly"


def _choices(board, sim):
    occ = sim.s.occupied_tiles
    frontier = board.frontier(occ) if sim.s.teleport_scrolls else ()
    values = {}
    for tm in sim.s.teams:
        if not tm.unlocked:
            continue
        team = tm.team_id
        supply = tm.buff_remaining("兵粮")
        swift = tm.buff_remaining("迅疾")
        wm = sim.team_wm_remaining(team)
        consume = int(bool(sim.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
        for u, movement, portals, kind in _prices(board, sim, team, frontier):
            if board.typ[u] == 203 and len(tm.buff_ids) >= sim.d.buffs["max_buffs_per_team"]:
                continue
            hops = len(portals) * consume
            if kind == "portal":
                spend, base_exp = movement, 0
            else:
                if not board.can_pay(sim, u, tm.action_times + max(0, swift - hops),
                                     supply > hops, movement):
                    continue
                spend = movement + board.cost[u] - board.move
                if supply > hops:
                    spend -= board.mm.supply_save[u]
                base_exp = board.exp[u] + (board.mm.wm_bonus[u] if wm > hops else 0)
            if spend > sim.s.food:
                continue
            net = spend - (board.camp if u in board.camps else 0)
            otm = movement - (board.move if kind == "walk" else 0)
            if u not in values:
                nearby = list(board.adj[u])
                if u in board.portals:
                    nearby.extend(board.adj[board.portals[u]])
                best = max((board.degree_value(v) for v in nearby if v not in occ), default=0.)
                values[u] = max(0., min(550., best)) + 13 * board.buffs.get(u, 0)
            yield _Pick(team, u, kind, portals, base_exp, net, otm, values[u])


def _advance(board, sim, pick):
    return board.execute(sim, pick.team, pick.steps(board)) > 0


def _tail_table(board, sim):
    """Discrete tail estimate over remaining ordinary reward/cost buckets."""
    capacity = sim.s.food + len(board.camps - sim.s.occupied_tiles) * board.camp
    step = 4
    limit = capacity // step
    table = [0] * (limit + 1)
    counts = Counter((board.cost[u] // step, board.exp[u])
                     for u in board.adj if u not in sim.s.occupied_tiles
                     and 0 < board.exp[u] <= 65)
    # Bounded knapsack by binary multiplicities. Models price residues that a
    # fractional EXP/food estimate misses near the last two occupations.
    for (cost, gain), count in counts.items():
        qty = 1
        while count:
            batch = min(qty, count)
            weight, value = batch * cost, batch * gain
            for f in range(limit, weight-1, -1):
                table[f] = max(table[f], table[f-weight] + value)
            count -= batch
            qty *= 2
    return table, step


def _tail(board, sim):
    table, unit = _tail_table(board, sim)
    width = (12, 15, 10, 18)[board.variant % 4]
    base_exp, base_otm = sim.s.exp, sim.total_otm
    queue = [(sim, ())]
    best = (0, sim.s.food <= 16, 0, -sim.s.food)
    itinerary = ()
    affordable_best = None
    affordable_itinerary = ()
    nstates = 0
    depth_limit = min(28, 4 + sim.s.food // max(1, board.move) + len(board.camps - sim.s.occupied_tiles))
    for _ in range(depth_limit):
        proposals = []
        for branch, previous in queue:
            by_bucket = {}
            exp = branch.s.exp - base_exp
            otm = branch.total_otm - base_otm
            for p in _choices(board, branch):
                left = branch.s.food - p.net
                score = exp + p.gain
                end_key = (score, left <= 16, -otm - p.otm, -left)
                if end_key > best:
                    best, itinerary = end_key, previous + (p,)
                if left <= 16 and (affordable_best is None or end_key > affordable_best):
                    affordable_best, affordable_itinerary = end_key, previous + (p,)
                continuation = table[min(len(table)-1, left // unit)]
                potential = score + .91 * continuation + .09 * board.rho * left
                potential += min(36, p.next_value * .11) * min(1., left / 130)
                potential += min(6, (branch.s.teleport_scrolls - (p.kind == "fly")) * 2)
                key = (p.team, p.gain, p.net, p.kind == "fly")
                if key not in by_bucket or potential > by_bucket[key][0]:
                    by_bucket[key] = (potential, score, -p.otm, p, branch, previous)
            if by_bucket:
                top = heapq.nlargest(32, by_bucket.values(), key=lambda x: x[:3])
                proposals.extend(top)
        queue = []
        seen = set()
        per_cost = Counter()
        for potential, score, _, p, parent, previous in sorted(
                proposals, key=lambda x: x[:3], reverse=True):
            captures = frozenset(a.tile for a in previous) | {p.tile}
            positions = tuple(p.tile if t.team_id == p.team else t.tile_id for t in parent.s.teams)
            left = parent.s.food - p.net
            key = captures, positions, left, parent.s.teleport_scrolls - (p.kind == "fly")
            bucket = score, left
            if key in seen or per_cost[bucket] >= max(2, width // 3):
                continue
            seen.add(key)
            per_cost[bucket] += 1
            branch = copy(parent)
            branch.s = parent.s.clone()
            branch.s.log = []
            branch.lines = []
            probe_counter = board.report
            board.report = Counter()
            try:
                advanced = _advance(board, branch, p)
            finally:
                board.report = probe_counter
            if advanced:
                queue.append((branch, previous + (p,)))
                nstates += 1
            if len(queue) >= width:
                break
        if not queue:
            break
    # Give the feasible residue the tie among otherwise competitive paths.
    if affordable_best is not None and affordable_best[0] == best[0]:
        itinerary = affordable_itinerary
    done = 0
    for pick in itinerary:
        if not _advance(board, sim, pick):
            break
        done += 1
    board.report["beam_states"] += nstates
    board.report["beam_captures"] += done
    return done


def polish(sim, *, variant=0, deadline=float("inf")):
    """Harvest remaining valuable frontier tiles, then search live legal final-day captures."""
    from time import perf_counter
    board = _Board(sim, variant)
    start_exp, start_day, start_otm = sim.s.exp, sim.s.day, sim.total_otm
    start_count = len(sim.s.occupied_tiles)
    while not sim.eng.season_over(sim.s) and perf_counter() < deadline:
        board.refresh(sim)
        final = sim.s.day == sim.eng.season_days
        if final and sim.s.food <= sim.d.level_row(sim.s.level)["daily_food"]:
            if not _tail(board, sim):
                break
            continue
        price = board.scroll_price(sim)
        best, winner = -1e100, None
        for p in _choices(board, sim):
            future = .23 * p.next_value * board.rho
            economic = (p.gain + future + (board.camp * board.rho if p.tile in board.camps else 0))
            gross = p.net + (board.camp if p.tile in board.camps else 0)
            rate = economic / max(18, gross + (price if p.kind == "fly" else 0))
            score = rate + .001 * min(15, sim.s.team(p.team).action_times)
            if score > best:
                best, winner = score, p
        if winner is not None and best > .07 and _advance(board, sim, winner):
            continue
        if final:
            break
        sim.end_day()
    return dict(board.report, start_day=start_day, day=sim.s.day,
                captured=len(sim.s.occupied_tiles)-start_count, pure_exp_gain=sim.s.exp-start_exp,
                otm_food=sim.total_otm-start_otm, food=sim.s.food, food_within_16=sim.s.food <= 16)
