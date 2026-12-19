"""Explore simultaneous fronts using contracted trees and live route interleaving."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise, permutations, product
from time import perf_counter

from solver.core.economic_ledger import snapshot
from solver.macro.camp_windows import _steps
from solver.opening.branch_births import branched_births, gateways, label
from solver.opening.paired_lines import Atlas
from solver.opening.steiner_milp import _rank_wm_towers
from solver.opening.three_ways import Junctions, remote_markets


def _configurations(m, births, style):
    """Alternate entry, re-entry, tower and endpoint choices before changing rates."""
    gates = gateways(m)
    home = set(m.bfs_dist(m.start_tile))
    towers = [v[0] for v in _rank_wm_towers(m) if v[0] in home]
    bosses = set(m.badge_bosses)
    if not gates or not towers or not bosses or len(bosses) > 6:
        return
    # Entries closest to bosses and to mainland badges get separate slots.
    close = min(
        gates,
        key=lambda g: min(m.bfs_dist(m.portals[g]).get(b, len(m.G)) for b in bosses),
    )
    order = list(
        dict.fromkeys([close, *gates] if style in ("joint", "straits") else gates)
    )
    if style == "access":
        order = order[:1]
    flights = sorted(
        (sum(m.bfs_dist(u)[v] for u, v in pairwise(p)), p)
        for p in permutations(sorted(bosses))
    )
    modes = ("fork", "stem", "relay", "swift", "side", "spawn")
    if style == "access":
        modes = ("relay", "fork", "side")
    configs = product(range(len(modes) * len(towers) * 3), order)
    if style == "straits":
        # Test both orientations of the boss chain at the nearest island
        # entrance before widening to every other mainland approach.
        configs = sorted(
            configs, key=lambda item: (item[0] // 3, item[1] != close, item[0])
        )
    for j, gate in configs:
        choices = [
            v for v in births if v.gate == gate and v.mode == modes[j % len(modes)]
        ]
        if not choices:
            continue
        region = m.bfs_dist(m.portals[gate])
        if not bosses <= region.keys():
            continue
        tower = towers[(j // len(modes)) % len(towers)]
        returns = [v for v in gates if v != gate and m.portals[v] in region]
        returns.sort(
            key=lambda v: (
                min(
                    m.bfs_dist(v)[tower],
                    min(
                        (m.bfs_dist(v)[u] for u in home & m.badge_set), default=len(m.G)
                    ),
                )
                + region[m.portals[v]] * 0.2
            )
        )
        pair = [gate]
        if returns:
            if gate == close and j < len(modes):
                pair.append(min(returns, key=lambda v: m.bfs_dist(v)[tower]))
            else:
                pair.append(returns[(j // len(modes)) % len(returns)])
        best = [p for d, p in flights if d == flights[0][0]]
        best.sort(key=lambda p: -region[p[0]])
        flight = best[(j // 2) % len(best)]
        yield choices[(j // len(modes)) % len(choices)], pair, tower, flight, j


def _advance(s, t, road, cursor):
    """Advance as far as this calendar permits, including zero-AP camp and hop events."""
    m = s.mm
    while cursor < len(road):
        v = road[cursor]
        if cursor and m.portals.get(road[cursor - 1]) == v:
            if not s.fixed_teleport(t, road[cursor - 1], wait_days_if_needed=False):
                break
        elif cursor + 1 < len(road) and m.portals.get(v) == road[cursor + 1]:
            # fixed_teleport on the next edge also moves to the entrance.
            pass
        elif v not in s.s.occupied_tiles:
            if v in dict(m.swift_towers) and s.s.team(t).buff("迅疾"):
                break
            if not s.move_and_resolve(t, v, wait_days_if_needed=False):
                break
        cursor += 1
    return cursor


def schedule(start, paths, until, *, first, width=2, deadline=float("inf")):
    """Beam DP over day-boundary cursors, keeping actual AP, food and first claims."""
    crews = tuple(sorted(paths, key=lambda t: (t != first, -len(paths[t]))))
    final = tuple(len(paths[t]) for t in crews)
    beam = [(start, (0,) * len(crews))]
    for day in range(start.s.day, until + 1):
        candidates = {}
        for parent, cursors in beam:
            active = [i for i, k in enumerate(cursors) if k < final[i]]
            for order in permutations(active):
                if perf_counter() >= deadline:
                    return
                s = parent.clone()
                pos = list(cursors)
                for i in order:
                    t = crews[i]
                    pos[i] = _advance(s, t, paths[t], pos[i])
                if tuple(pos) == final:
                    yield s
                    if width == 1:
                        return
                    continue
                if day >= until:
                    continue
                s.end_day()
                key = (tuple(pos), label(s))
                if key not in candidates or s.s.food > candidates[key][0].s.food:
                    candidates[key] = s, tuple(pos)
                if width == 1:
                    break

        def rank(item):
            s, pos = item
            # Reserve AP on slower arms. Surplus actions on idle arms expire.
            recovery = s.mm.d.season["daily_action_recovery"]
            delay = max(
                (final[i] - pos[i] - s.team_ap_avail(t)) / recovery
                for i, t in enumerate(crews)
            )
            return sum(pos) - 2 * delay, s.s.food, -s.total_otm

        beam = sorted(candidates.values(), key=rank, reverse=True)[:width]
        if not beam:
            return


def _camp_options(s, t, targets):
    """A path column contains its fresh visits in true order, plus any paid returns."""
    m = s.mm
    pos = s.s.team(t).tile_id
    if not targets:
        return [(pos,)]
    choices = set()
    for urgency in (0.18, 0.045, 0.0):
        path = [pos]
        old = set(s.s.occupied_tiles)
        for goal in targets:
            if goal in old:
                continue
            roads = _steps(m, path[-1], goal, old, urgency, 0.9)
            options = list(roads)
            if not options:
                break
            seq = options[-1] if urgency == 0.0 else options[0]
            path.extend(seq)
            old.update(seq)
        else:
            choices.add(tuple(path))
    return sorted(choices, key=len)


def _columns(s, crews, rows, *, seed, deadline):
    """Select a road per free crew with a joint first-claim and S1 cash account."""
    from solver.alternative.fourth import cp
    from solver.macro.co_design import linked

    m = s.mm
    mod = cp.CpModel()
    picks, touched, debt, cash = {}, {}, [], []
    remaining = max(0, m.s1_end - s.s.day)
    for t, choices in zip(crews, rows):
        if not choices:
            return
        picks[t] = [mod.new_bool_var("") for p in choices]
        mod.add_exactly_one(picks[t])
        for take, road in zip(picks[t], choices):
            paid = set(s.s.occupied_tiles)
            here = road[0]
            ap = 0
            for v in road[1:]:
                touched.setdefault(v, []).append(take)
                if v not in paid:
                    ap += int(m.d.occupy_action_cost(m.d.tiles[v]).get("value") or 0)
                    ap -= int(v in m.camps)
                # The column is compressed. Recover paid travel between fresh visits.
                if v not in m.G[here]:
                    import networkx as nx

                    steps = (
                        nx.shortest_path_length(m.G.subgraph(paid | {v}), here, v) - 1
                    )
                    cash.append(steps * m.eng._bagua_move_occ * take)
                    debt.append(steps * m.eng._bagua_move_occ * take)
                paid.add(v)
                here = v
            room = s.team_ap_avail(t) + remaining * m.d.season["daily_action_recovery"]
            debt.append(8 * max(0, ap - room) * take)
    for u, hits in touched.items():
        first = linked(mod, hits)
        repeats = m.eng._bagua_move_occ * (sum(hits) - first)
        price = m.post_cost[u]
        if u in m.camps:
            price -= m.eng.camp_food(m.s1_end)
        else:
            cost = price - m.base_exp[u] / m.marginal_ev_cutoff
            debt.append(round(cost if u in m.merchants else max(0, cost)) * first)
        cash.extend((price * first, repeats))
        debt.append(repeats)
    available = s.s.food + remaining * m.d.level_row(s.s.level)["daily_food"]
    deficit = mod.new_int_var(0, sum(m.post_cost.values()), "")
    mod.add(sum(cash) + m.eng.camp_food(m.s1_end) <= available + deficit)
    mod.minimize(8 * sum(debt) + deficit)
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    for _ in range(3):
        if deadline - perf_counter() <= 0:
            return
        solver.parameters.max_time_in_seconds = min(0.3, deadline - perf_counter())
        if solver.solve(mod) not in (cp.FEASIBLE, cp.OPTIMAL):
            return
        chosen = {
            t: next(i for i, v in enumerate(xs) if solver.value(v))
            for t, xs in picks.items()
        }
        yield {t: row[chosen[t]] for t, row in zip(crews, rows)}
        mod.add(sum(picks[t][i] for t, i in chosen.items()) < len(crews))


def handovers(source, *, seed, deadline, wide):
    m = source.mm
    free = [t.team_id for t in source.s.teams if not source.team_has_wm(t.team_id)]
    if len(free) != 2:
        return
    regions = {t: m.bfs_dist(source.s.team(t).tile_id) for t in free}
    home = set(m.bfs_dist(m.start_tile))
    remaining = set(m.camps) - source.s.occupied_tiles
    allocations = {}
    for u in remaining:
        owner = min(free, key=lambda t: regions[t].get(u, len(m.G)))
        if u in regions[owner]:
            allocations.setdefault(owner, []).append(u)
    jobs = {t: sorted(allocations.get(t, []), key=regions[t].get) for t in free}
    seen = set()
    for n in (1, 2, 0, 3) if wide else (1, 2):
        stops = [jobs[t][:n] if m.start_tile in regions[t] else jobs[t] for t in free]
        if not any(stops) or perf_counter() >= deadline:
            continue
        if (remaining - home) - set().union(*stops):
            continue
        rows = [_camp_options(source, t, targets) for t, targets in zip(free, stops)]
        for roads in _columns(source, free, rows, seed=seed, deadline=deadline):
            for s in schedule(
                source,
                roads,
                m.s2_end,
                first=free[-1],
                width=2 if wide else 1,
                deadline=deadline,
            ):
                k = (label(s), s.s.food)
                if k in seen:
                    continue
                seen.add(k)
                s._badge_frontier = source
                yield s
            if not wide:
                break


def departures(m, style, seed, log, *, deadline, pricing=None, keep=16):
    atlas = Atlas(m)
    start = perf_counter()
    births = branched_births(m, seed=seed, deadline=deadline)
    home = set(m.bfs_dist(m.start_tile))
    away = set(m.G) - home
    log("birth labels", len(births), dict(Counter(b.mode for b in births)))
    offers, done = [], set()
    gates = gateways(m)
    wide = deadline - start >= 36
    for i, (birth, pair, tower, flight, j) in enumerate(
        _configurations(m, births, style)
    ):
        if perf_counter() >= deadline:
            break
        s = birth.state
        if len(m.badge_set | {tower} | {t.tile_id for t in s.s.teams}) > 12:
            continue
        tree = Junctions(
            s, atlas, tower, flight[0], gateways=pair if j % 4 != 3 else None
        )
        ranked, fixed = tree.batch(
            list(pairwise(flight)),
            seed + i,
            width=(0.72, 1.0, 0.4, 1.3)[j % 4],
            post=(4, 9, 2)[j % 3],
            reward=1,
            scarce=(1, 0.7, 1.35)[j % 3],
            noise=0.18 + (j % 3) * 0.35,
        )
        # Neighbouring minimizers can all park the third crew at its origin.
        # Also test a real mainland medal endpoint and the earliest camp.
        inland = [p for p in ranked if p[1] in m.badge_set and p[1] not in tree.old]
        camp = [p for p in fixed if p[1] in m.camps]
        samples = ranked[:1] + inland[:1] + camp + ranked[1:2] + fixed + inland[1:]
        hubs = list(dict.fromkeys(v for _, v in samples))
        found = 0
        for hub in hubs:
            if perf_counter() >= deadline or found >= (5 if wide else 3):
                break
            for paths, carrier, sea, third in tree.walks(hub):
                roads = remote_markets(m, paths, away, s.s.occupied_tiles)
                key = (
                    label(s),
                    tuple(tuple(roads[t]) for t in sorted(roads)),
                    carrier,
                    flight,
                )
                if key in done:
                    continue
                done.add(key)
                for z in schedule(
                    s,
                    roads,
                    m.s1_end + 2,
                    first=third,
                    width=2 if wide and j > 0 else 1,
                    deadline=deadline,
                ):
                    claims = Counter(
                        int(a[1][1:])
                        for line in z.lines[len(s.lines) :]
                        if (a := line.split()) and a[0] in ("OCCUPY", "TRADE", "TRAIN")
                    )
                    if not z.move_and_resolve(carrier, tower):
                        continue
                    from solver.opening.planner import _badge_leg
                    z = _badge_leg(z, carrier, flight[0], True)
                    if z is None:
                        continue
                    if not all(z.move_and_resolve(carrier, b) for b in flight[1:]):
                        continue
                    if (
                        not z.eng.has_bagua(z.s)
                        or z.s.day > m.s1_end + 2
                        or z.team_wm_remaining(carrier) < 2
                    ):
                        continue
                    badge = snapshot(z)
                    real = sorted(
                        k
                        for k, g in enumerate(gates)
                        if m.portals[g] in z.s.occupied_tiles
                        and g in z.s.occupied_tiles
                    )
                    productive = len(claims)
                    desc = {
                        "birth": birth.mode,
                        "origins": birth.anchors,
                        "gates": real,
                        "requested": [gates.index(g) for g in pair],
                        "tower": tower,
                        "roles": [carrier, sea, third],
                        "productive": productive,
                        "fresh_by_team": [claims[t.team_id] for t in z.s.teams],
                        "badge": badge,
                    }
                    log(
                        "front",
                        i,
                        birth.mode,
                        real,
                        desc["fresh_by_team"],
                        badge["day"],
                        badge["tax"],
                        badge["otm"],
                        round(badge["access"], 2),
                    )
                    found += 1
                    for y in handovers(z, seed=seed + i, deadline=deadline, wide=wide):
                        row = snapshot(y)
                        access = (
                            pricing.evaluate(y, deadline=deadline) if pricing else None
                        )
                        # Price the camps still pending at their next likely tier.
                        pending = set(m.camps) - y.s.occupied_tiles
                        score = (
                            row["camp"]
                            + len(pending) * m.eng.camp_food(m.s2_end)
                            - row["otm"]
                            - row["tax"]
                            - row["access"]
                            - (access.remaining if access else 0)
                        )
                        room = sum(
                            y.team_ap_avail(t.team_id)
                            for t in y.s.teams
                            if not y.team_has_wm(t.team_id)
                        )
                        score -= 12 * max(0, y.s.day - m.s1_end) + max(0, 12 - room) * 5
                        meta = dict(
                            desc,
                            handover=row,
                            price=round(score, 3),
                            access_due=round(access.remaining, 2) if access else None,
                        )
                        offers.append((score, y, meta))
                    if found >= 1:
                        break
                if found:
                    break
    log("front handovers", len(offers), round(perf_counter() - start, 2))
    # Preserve distinct geometries first. Exact duplicates never consume a slot.
    seen, pairs, priority, others = set(), set(), [], []
    for _, y, desc in sorted(offers, key=lambda r: -r[0]):
        key = (
            tuple(desc["gates"]),
            desc["birth"],
            tuple(desc["roles"]),
            desc["productive"],
            desc["tower"],
            desc["handover"]["camp"],
        )
        if key not in seen:
            seen.add(key)
            bucket = (
                tuple(desc["gates"]),
                desc["productive"],
                min(desc["fresh_by_team"]) >= m.d.season["daily_action_recovery"],
            )
            (others if bucket in pairs else priority).append((desc["price"], y, desc))
            pairs.add(bucket)
    yield from (priority + others)[:keep]
