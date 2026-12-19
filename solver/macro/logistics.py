"""Three-team post-Bagua logistics on the live season graph."""
from __future__ import annotations

from functools import lru_cache
import heapq
from itertools import permutations
from math import inf


class _Macro:
    def __init__(self, sim, variant, *, drain_aware=False):
        self.sim = sim
        self.mm = sim.mm
        self.variant = variant
        self.drain_aware = bool(drain_aware)
        self._neg_avoid_cache = None
        self.nb = {u: tuple(sorted(self.mm.G[u])) for u in self.mm.G}
        self.port = self.mm.portals
        self.high = set(self.mm.bosses) | set(self.mm.trainings)
        self.refill = set(self.mm.scroll_bosses)
        self.camps = set(self.mm.camps)
        self.wm = dict(self.mm.wm_towers)
        self.supply = dict(self.mm.supply_towers)
        self.teams = [t.team_id for t in sim.s.teams if t.unlocked]
        self.cut = min(self.mm.season_days, self.mm.s2_end + (15 if variant >= 4 else 7))
        self.path = {t: [] for t in self.teams}
        self.jobs = {t: [] for t in self.teams}
        self.jobs_key = None
        self.couriers = {}
        self.flights = {}
        self.owners = {}
        self.plan_key = None
        self.events = []
        self.snaps = {}
        self.bucket = self.mm.marginal_ev_cutoff
        self.walk = self.sim.eng._bagua_move_occ
        self.arrive = self.sim.eng._bagua_move_unocc
        self.max_wm = self.mm.max_normal_wm
        self._static = {}
        self.supply_orders = {}
        self.tuned = variant >= 8
        if 24 <= variant < 28:
            # Exact refill_first=True twins of regional+tuned variants 20..23 (e.g. 26 <-> 22)
            self.tuning = (variant - 24) + 12
            self.regional = True
            self.camp_sprint = False
            self.scroll_sprint = False
            self.refill_first = True
        elif variant == 28:
            # Tuned non-regional (mirrors 8) + refill_first + scroll_sprint
            self.tuning = 0
            self.regional = False
            self.camp_sprint = False
            self.scroll_sprint = True
            self.refill_first = True
        elif variant == 29:
            # Regional+tuned (mirrors 22) + refill_first + scroll_sprint
            self.tuning = 14
            self.regional = True
            self.camp_sprint = False
            self.scroll_sprint = True
            self.refill_first = True
        else:
            self.tuning = max(0, variant - 8)
            self.regional = variant >= 20
            self.camp_sprint = 30 <= variant < 40
            self.scroll_sprint = 36 <= variant < 40
            self.refill_first = variant >= 100 or (34 <= variant < 40)
        self.hop_charge = int(bool(sim.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
        if self.tuned:
            self.cut = min(self.mm.season_days, self.mm.s2_end + (24 if (self.camp_sprint or self.drain_aware) else 18))

    @property
    def occ(self):
        return self.sim.s.occupied_tiles

    def pos(self, t):
        return self.sim.s.team(t).tile_id

    def open(self, u):
        return u in self.occ or any(v in self.occ for v in self.nb[u])

    def _dijkstra(self, src, entry, hop, goals=None, *, count_hops=False):
        """Directed vertex-weighted paths. Portal hops are explicit in the predecessor tree."""
        dist = {src: 0.0}
        hops = {src: 0}
        prev = {src: None}
        queue = [(0.0, src)]
        while queue:
            d, u = heapq.heappop(queue)
            if d != dist[u]:
                continue
            if goals is not None and u in goals:
                path = []
                while prev[u] is not None:
                    p, tele = prev[u]
                    path.append((p, u, tele))
                    u = p
                return d, path[::-1]
            for v in self.nb[u]:
                nd = d + entry.get(v, inf)
                if nd < dist.get(v, inf):
                    dist[v] = nd
                    hops[v] = hops[u]
                    prev[v] = u, False
                    heapq.heappush(queue, (nd, v))
            if u in self.port:
                v = self.port[u]
                nd = d + hop
                if nd < dist.get(v, inf):
                    dist[v] = nd
                    hops[v] = hops[u] + 1
                    prev[v] = u, True
                    heapq.heappush(queue, (nd, v))
        if goals is not None:
            return inf, []
        return (dist, hops) if count_hops else dist

    def _dist(self, src):
        if src not in self._static:
            self._static[src] = self.mm.bfs_dist(src, use_tp=True)
        return self._static[src]

    def _record(self, t, tile, how):
        if tile in self.high | self.camps | self.wm.keys() | self.supply.keys():
            self.events.append((self.sim.s.day, t, tile, how))

    def _act(self, t, path):
        """Execute one occupation/hop, compressing any intervening occupied walk into one MOVE."""
        sim = self.sim
        for i, (u, v, tele) in enumerate(path):
            if tele or v not in self.occ:
                if (
                    i >= 1
                    and sim.eng.has_bagua(sim.s)
                    and not sim.team_has_wm(t)
                    and not sim.team_has_supply(t)
                    and u in self.occ
                    and self.pos(t) != u
                ):
                    from solver.macro.sector import _find_occ_walk_inner_merchants, _merchant_cp_ok
                    if _merchant_cp_ok(sim):
                        _ms = _find_occ_walk_inner_merchants(sim, t, u)
                        if _ms and sim.execute_occ_portal_capture(t, _ms[0], wait_days_if_needed=False):
                            self._record(t, _ms[0], 'enroute_302')
                            return True, 0
            if tele:
                if sim.fixed_teleport(t, u, wait_days_if_needed=False):
                    return True, i + 1
                return False, 0
            if v not in self.occ:
                if sim.move_and_resolve(t, v, wait_days_if_needed=False):
                    self._record(t, v, 'walk')
                    return True, i + 1
                return False, 0
        return False, 0

    def _neg_ev_avoid(self):
        """Map-agnostic set of negative-EV 203_L1 and over-bridged 302 tiles to avoid during paving."""
        if self._neg_avoid_cache is not None:
            return self._neg_avoid_cache
        cached = getattr(self.mm, "_neg_ev_avoid_cache", None)
        if cached is None:
            from solver.macro.wings import net_positive_high_tiles
            nph = net_positive_high_tiles(self.mm)
            lam = self.mm.marginal_ev_cutoff
            cached = {m for m in self.mm.merchants if m not in nph} | {
                u for u in self.mm.G
                if self.mm.d.tiles[u].type == 203 and self.mm.ev_ratio[u] < lam - 1e-6
            }
            setattr(self.mm, "_neg_ev_avoid_cache", cached)
        self._neg_avoid_cache = cached
        return cached

    def _paver_entry(self, t):
        mm = self.mm
        # A new capture also earns portfolio EXP. Travel over a paved cell pays
        # only food, while a fresh cell additionally consumes time before D14/21.
        new_time = (16.5, 23.0, 12.0, 19.0)[self.variant % 4]
        if self.sim.s.day > mm.s2_end:
            new_time *= .65
        entry = {u: new_time + max(-6, min(20, (self.bucket * mm.post_cost[u] - mm.base_exp[u]) * .72))
                 for u in self.nb}
        for u in self.camps:
            entry[u] = 2
        for u in self.supply:
            entry[u] = 3
        for u in self.occ:
            entry[u] = self.walk * (1.5, 1.1, 2.0, 1.55)[self.variant % 4]
        for u in (self.high | self.wm.keys()) - self.occ:
            entry[u] = inf
        if self.tuned:
            # A fresh tile on the marginal frontier costs food but also earns
            # the EXP that food would have bought at season close.
            urgency = (4.5, 7.5, 10., 13.)[self.tuning % 4]
            for u in self.nb.keys() - self.occ - self.high - self.wm.keys():
                loss = max(-3., min(25., mm.post_cost[u] - mm.base_exp[u] / self.bucket))
                entry[u] = max(.75, urgency + loss * .75)
                if u in self.camps:
                    entry[u] = .6
                elif self.regional and mm.d.tiles[u].type==201 and mm.ev_ratio[u]>self.bucket:
                    interior = sum(mm.ev_ratio[v]>self.bucket and v not in self.occ for v in self.nb[u])
                    entry[u] += max(0,interior-3) * (1.3,3.0,0.)[(self.tuning//4)%3]
            for u in self.occ:
                entry[u] = self.walk * (1.3, 1.9, 2.8)[(self.tuning // 4) % 3]
            if self.sim.team_has_supply(t):
                for u in self.supply.keys() - self.occ:
                    entry[u] = inf
        if self.drain_aware:
            for u in self._neg_ev_avoid():
                if u not in self.occ and u in entry and entry[u] < inf:
                    entry[u] += 28.0
        if self.camp_sprint:
            day = self.sim.s.day
            v4 = self.variant % 4
            tau = (3.2, 4.4, 2.4, 5.2)[v4] if day <= mm.s1_end else ((2.6, 3.6, 2.0, 4.2)[v4] if day <= mm.s2_end else 2.2)
            occ_mult = (1.35, 1.15, 1.65, 1.25)[v4] if day <= mm.s2_end else 1.85
            hug = (0.45, 0.25, 0.70, 0.15)[v4]
            occ_cost = self.walk * occ_mult
            entry = {}
            for u in self.nb:
                if u in self.occ:
                    entry[u] = occ_cost
                else:
                    nbs = self.nb[u]
                    adj_occ = sum(1 for v in nbs if v in self.occ)
                    fresh_deg = len(nbs) - adj_occ
                    topo = -0.9 * hug if adj_occ >= 2 else (-0.4 * hug if (adj_occ == 1 or len(nbs) <= 4) else (0.85 * hug if fresh_deg >= 6 else 0.0))
                    loss = max(0., min(25., mm.post_cost[u] - mm.base_exp[u] / self.bucket))
                    entry[u] = max(0.6, tau + 0.72 * loss + topo)
            for u in self.camps - self.occ:
                entry[u] = 0.35
            for u in (self.high | self.wm.keys()) - self.occ:
                entry[u] = inf
            if self.camps - self.occ and day <= mm.s2_end:
                for u in self.supply.keys() - self.occ:
                    entry[u] = inf
            else:
                for u in self.supply.keys() - self.occ:
                    entry[u] = inf if self.sim.team_has_supply(t) else 1.5
            return entry
        return entry

    def _is_job_done(self, u):
        if u in self.high or u in self.wm:
            return self.open(u)
        return u in self.occ

    def _paver_jobs(self, team_ids):
        """Open paths across the landmarks, assigning each job to a single paver."""
        remaining = (self.camps | self.supply.keys() | self.wm.keys() | self.high) - self.occ
        if self.scroll_sprint and self.sim.s.teleport_scrolls == 0 and (self.refill - self.occ):
            # When sc=0 post-Bagua (because Day 9 scroll saved 310-350f OTM!), promote the
            # nearest unopened Scroll Boss right alongside S1/S2 camps to refill sc=0 -> 1 early!
            unopened_refill = [u for u in (self.refill - self.occ) if not self.open(u)]
            if self.camps - self.occ and self.sim.s.day <= (self.mm.s2_end if self.camp_sprint else self.mm.s1_end + 2):
                remaining = set(self.camps - self.occ)
            if unopened_refill and team_ids:
                best_rb = min(unopened_refill, key=lambda u: min(self._dist(self.pos(t)).get(u, 999) for t in team_ids))
                remaining = set(remaining) | {best_rb}
        elif self.camp_sprint and self.camps - self.occ and self.sim.s.day <= self.mm.s2_end:
            remaining = self.camps - self.occ
        elif self.regional and self.sim.s.day <= self.mm.s1_end+((self.variant - 4 if 24 <= self.variant < 28 else (22 if self.variant == 29 else self.variant))%3)*2 and self.camps-self.occ:
            # During the high-reward window the distributed camp routes take
            # precedence. Nearby strategic sites can still be activated on the way.
            remaining = self.camps-self.occ
        todo = {u for u in remaining if not self._is_job_done(u)}
        key = (tuple(team_ids), self.sim.s.day if self.camp_sprint else 0)
        if key == self.jobs_key and todo <= {u for t in team_ids for u in self.jobs[t]}:
            return
        self.jobs_key = key
        for t in self.teams:
            self.jobs[t] = []
            self.path[t] = []
        if not team_ids or not todo:
            return
        starts = [self.pos(t) for t in team_ids]
        points = sorted(todo)
        metric = {u: self._dist(u) for u in points + starts}
        def d(a, b):
            return metric[a].get(b, 10000)

        # Insert the point whose second-best insertion is the most expensive.
        # Optimize open walks: returning from a remote terminal serves no goal.
        routes = [[] for _ in team_ids]
        rest = set(points)
        while rest:
            best = None
            for u in sorted(rest):
                choices = []
                for j, route in enumerate(routes):
                    before = starts[j]
                    for i in range(len(route) + 1):
                        v = route[i] if i < len(route) else None
                        extra = d(before, u) + (d(u, v) - d(before, v) if v is not None else 0)
                        choices.append((extra, j, i))
                        before = v
                choices.sort()
                rank = (choices[1][0] - choices[0][0] if len(choices)>1 else 0, -choices[0][0], -u)
                if best is None or rank > best[0]:
                    best = rank, u, choices[0]
            _, u, (_, j, i) = best
            routes[j].insert(i, u)
            rest.remove(u)

        days_to_s1 = max(0, self.mm.s1_end - self.sim.s.day + 1)
        days_to_s2 = max(0, self.mm.s2_end - self.sim.s.day + 1)
        s1_cap = days_to_s1 * (9.0, 10.5, 8.0, 11.5)[self.variant % 4]
        s2_cap = days_to_s2 * (9.0, 10.5, 8.0, 11.5)[self.variant % 4]

        def score(rs):
            lengths = []
            lateness = 0.
            cliff = 0.
            for start, route in zip(starts, rs):
                length = 0
                cur = start
                for v in route:
                    length += d(cur, v)
                    if v in self.camps:
                        lateness += length
                        if self.camp_sprint:
                            if days_to_s1 > 0 and length > s1_cap:
                                cliff += 22.0 + 0.65 * (length - s1_cap)
                            if days_to_s2 > 0 and length > s2_cap:
                                cliff += 26.0 + 0.65 * (length - s2_cap)
                    cur = v
                lengths.append(length)
            urgency = (.025, .055, .015, .04)[self.variant % 4]
            if self.camp_sprint:
                urgency = (.65, .40, .95, .30)[self.variant % 4]
            elif self.regional:
                urgency = (.10,.20,.32,.45)[self.variant%4]
            return sum(lengths) + .22 * max(lengths) + urgency * lateness + cliff

        cur_score = score(routes)
        for _ in range(22):
            best_score = cur_score
            best_routes = None
            for j, route in enumerate(routes):
                for i, u in enumerate(route):
                    for end in range(i + 2, len(route) + 1):
                        rr = routes.copy()
                        rr[j] = route[:i] + route[i:end][::-1] + route[end:]
                        cost = score(rr)
                        if cost < best_score - .0001:
                            best_score, best_routes = cost, rr
                    base = routes.copy()
                    base[j] = route[:i] + route[i+1:]
                    for k, dest in enumerate(base):
                        for at in range(len(dest)+1):
                            if j == k and i == at:
                                continue
                            rr = base.copy()
                            rr[k] = dest[:at] + [u] + dest[at:]
                            cost = score(rr)
                            if cost < best_score - .0001:
                                best_score, best_routes = cost, rr
            if best_routes is None:
                break
            cur_score, routes = best_score, best_routes
        for t, route in zip(team_ids, routes):
            self.jobs[t] = route

    def _supply_chain(self, t, next_goal):
        """Look through all remaining discounts, including where the chain leaves the team."""
        mm = self.mm
        pos = self.pos(t)
        left = self.sim.s.team(t).buff_remaining('兵粮')
        from solver.core.economics import ration_step
        actor = self.sim.s.team(t)
        savings = sorted((mm.supply_save[u] for u in self.nb.keys() - self.occ), reverse=True)
        reserve = savings[left] if len(savings) > left else 0

        def value_of(u, depth):
            return ration_step(mm, actor, u, depth, reserve, self.bucket)

        if self.variant>=8:
            pending = self.supply_orders.get(t, [])
            if (len(pending)==left and pending and pending[0] in self.nb[pos]
                    and not self.occ.intersection(pending)):
                return pending.pop(0)
            # A merchant earns the same EXP later on the sweep. Giving its
            # full surplus to this detour would spend a supply charge for zero
            # savings. Charge only the opportunity loss on submarginal cells.
            eligible = self.nb.keys() - self.occ
            owned_entry = {u:self.walk for u in self.occ}
            # Include activated gates. Their debit is shared by all active kinds.
            hop_price = reserve + mm.max_normal_wm / self.bucket * bool(actor.war_merit)
            hop_price += self.walk * bool(actor.buff_remaining("迅疾"))
            dist, hops = self._dijkstra(pos, owned_entry, hop_price, count_hops=True)
            first = []
            for u in sorted(eligible):
                access, debit = min(((dist[n], hops[n]) for n in self.nb[u] if n in dist), default=(inf, left))
                if debit >= left or access > self.arrive + hop_price * left:
                    continue
                first.append((value_of(u, debit) - access, u, (u,), debit))
            frontier = sorted(first,reverse=True)[:80]
            best = None
            for depth in range(left):
                if not frontier:
                    break
                best=frontier[0][2]
                if depth+1==left:
                    break
                options=[]
                for value,u,path,debit in frontier:
                    if depth + 1 + debit >= left:
                        continue
                    origin = self.port.get(u, u)
                    for v in self.nb[origin]:
                        if v not in eligible or v in path:
                            continue
                        options.append((value + value_of(v, depth + 1 + debit), v, path+(v,), debit))
                # Keep distinct endpoints, otherwise the whole beam can collapse
                # into permutations of the same little hexagon.
                frontier=[]
                per_end={}
                for cand in sorted(options,reverse=True):
                    v=cand[1]
                    if per_end.get(v,0)<3:
                        frontier.append(cand)
                        per_end[v]=per_end.get(v,0)+1
                        if len(frontier)==100:
                            break
            if best:
                self.supply_orders[t]=list(best[1:])
                return best[0]
        direction = self._dist(next_goal) if next_goal is not None else {}
        exclude = (self.wm.keys() | self.supply.keys()) - self.occ
        frontier = [(0., pos, ())]
        best = None
        for _ in range(left):
            options = []
            for value, u, path in frontier:
                for v in self.nb[u]:
                    if v in self.occ or v in exclude or v in path:
                        continue
                    gain = value_of(v, len(path))
                    if next_goal is not None:
                        gain += (direction.get(u, 10000) - direction.get(v, 10000)) * 8
                    if v == next_goal:
                        gain += 14
                    options.append((value + gain, v, path + (v,)))
            if not options:
                break
            options.sort(reverse=True)
            frontier = options[:60]
            best = frontier[0]
        if best is not None:
            return best[2][0]
        return None

    def _pave(self, t):
        goals = self.jobs[t]
        while goals and self._is_job_done(goals[0]):
            goals.pop(0)
            self.path[t] = []
        target = goals[0] if goals else None
        if self.sim.team_has_supply(t):
            v = self._supply_chain(t, target)
            if v is not None:
                if self.sim.execute_occ_portal_capture(t, v):
                    return True
        if target is None:
            return False
        if not self.path[t]:
            destinations = set(self.nb[target]) if target in self.high or target in self.wm else {target}
            _, self.path[t] = self._dijkstra(self.pos(t), self._paver_entry(t), .15, destinations)
        done, n = self._act(t, self.path[t])
        if done:
            self.path[t] = self.path[t][n:]
        return done

    def _schedule_merit(self):
        """Find the cheapest two open boss tours, including shared scroll refills."""
        sim = self.sim
        high = tuple(sorted(self.high - self.occ))
        active = [t for t in self.teams if sim.team_has_wm(t)]
        towers = sorted(self.wm.keys() - self.occ)
        # A virtual holder starts at a tower. A live paver will take that tower
        # once its first destination has a road.
        roles = tuple(active + [-u for u in towers])
        key = (high, roles, sim.s.teleport_scrolls, tuple(self.open(h) for h in high),
               tuple(sim.team_wm_remaining(t) for t in active))
        if key == self.plan_key:
            return
        self.plan_key = key
        self.couriers = {r: [] for r in roles}
        self.flights = {}
        if not high or not roles:
            return
        origins = {r: self.pos(r) if r >= 0 else -r for r in roles}
        capacity = {r: sim.team_wm_remaining(r) if r >= 0 else self.wm[-r] for r in roles}
        # Exact occupied roads beat approximate future roads. The latter let
        # the order account for a corner before its paver arrives.
        walk_entry = {u: self.walk * (1 if u in self.occ else 1.45) for u in self.nb}
        hop_price = self.walk * 4
        if self.tuned:
            hop_price = .1 + self.hop_charge * self.max_wm / self.bucket
        dist = {u: self._dijkstra(u, walk_entry, hop_price, count_hops=True)
                for u in set(origins.values()) | set(high)}
        # Residual charges are worth more at a terminus with a high-level
        # battle chain. Price each team's own terminal in the two-tour DP.
        fill_value = {u: max((self.mm.wm_bonus[v] for v in self.nb[u] if v not in self.high
                              and v not in self.occ), default=0) for u in dist}
        _drain_fn = None
        has_open_l6 = False
        if self.drain_aware:
            from solver.macro.wm_planner import terminal_drain_food as _drain_fn
            has_open_l6 = any(
                self.open(u) for u in self.nb
                if u not in self.occ and self.mm.d.tiles[u].type == 201 and self.mm.d.tiles[u].level == 6
            )
        _term_cache = {}
        def terminal(position, left, sc_avail=0, allow_scroll=True):
            if left <= 0:
                return 0., 0
            if _drain_fn is not None:
                eff_sc = sc_avail if allow_scroll else 0
                tk = (position, left, eff_sc)
                res_t = _term_cache.get(tk)
                if res_t is None:
                    res_t = _drain_fn(self.mm, position, left, scrolls_left=eff_sc, occupied=self.occ)
                    _term_cache[tk] = res_t
                return res_t
            if not self.tuned:
                return 0., 0
            return min(140., max(0, self.max_wm - fill_value[position]) * left / self.bucket), 0
        scroll_cap = sim.d.movement_rules['teleport_scroll']['max_per_season']
        best = (inf, ())
        full = (1 << len(high)) - 1
        for order in permutations(roles):
            @lru_cache(None)
            def visit(mask, j, pos, inventory, charges):
                if not mask:
                    t_cost, _ = terminal(pos, charges, inventory, allow_scroll=True)
                    return t_cost, ()
                if j >= len(order):
                    return inf, ()
                role = order[j]
                missing = sum(10000 + self.mm.wm_bonus[u] for i,u in enumerate(high) if mask & (1 << i))
                result = missing, ()
                if j + 1 < len(order):
                    nxt = order[j+1]
                    t_cost, sc_used = terminal(pos, charges, inventory, allow_scroll=has_open_l6)
                    result = visit(mask, j+1, origins[nxt], inventory - sc_used, capacity[nxt])
                    free_bonus = -550.0 if (len(active) >= 2 and (self.camps - self.occ) and mask == full and role >= 0) else 0.0
                    result = result[0] + t_cost + free_bonus, result[1]
                if charges <= 0:
                    return result
                for i, v in enumerate(high):
                    bit = 1 << i
                    if not mask & bit:
                        continue
                    for fly in range(1 + bool(inventory)):
                        if self.refill_first:
                            pending_refill = any(mask & (1 << k) and h in self.refill for k,h in enumerate(high))
                            if fly and inventory==1 and v not in self.refill and pending_refill:
                                continue
                            if not fly and inventory and v in self.refill and dist[pos][0].get(v,inf)>80:
                                continue
                        if fly and self.mm.mg.component_of[pos] != self.mm.mg.component_of[v]:
                            continue
                        hops = 0 if fly else self.hop_charge * dist[pos][1].get(v, 100)
                        if charges < 1 + hops:
                            continue
                        bank = min(scroll_cap, inventory - fly + int(v in self.refill))
                        price = 0 if fly else dist[pos][0].get(v, inf) + self.arrive - self.walk
                        # Reserve the last flight for a truly remote leg when
                        # the rest of a tour can be walked at similar cost.
                        if mask == bit:
                            price -= bank * (self.arrive + (self.walk if self.tuned else self.walk * 4))
                        future, seq = visit(mask ^ bit, j, v, bank, charges-1-hops)
                        if price + future < result[0]:
                            result = price + future, ((role, v, bool(fly)),) + seq
                return result
            result = visit(full, 0, origins[order[0]], sim.s.teleport_scrolls, capacity[order[0]])
            if result[0] < best[0]:
                best = result
            visit.cache_clear()
        for r, v, fly in best[1]:
            self.couriers[r].append(v)
            self.flights[r,v] = fly

    def _tower_ready(self, tower):
        route = self.couriers.get(-tower, [])
        if not self.open(tower):
            return False
        if not route:
            return not (self.high - self.occ) or self.sim.s.day >= self.mm.s2_end
        free = sum(not self.sim.team_has_wm(t) for t in self.teams)
        if free <= 1 and self.camps - self.occ and self.sim.s.day < self.mm.s2_end:
            return False
        return self.open(route[0]) or self.sim.s.day > self.mm.s2_end

    def _activate(self):
        sim = self.sim
        if self.camp_sprint and self.camps - self.occ and sim.s.day <= self.mm.s1_end and any(sim.team_has_wm(t) for t in self.teams):
            return False
        for tower in sorted(self.wm.keys() - self.occ):
            near = self.regional and any(not sim.team_has_wm(t) and tower in self.nb[self.pos(t)]
                                         and not sim.team_has_supply(t) for t in self.teams)
            if not self._tower_ready(tower) and not near:
                continue
            free_all = [
                t for t in self.teams
                if not sim.team_has_wm(t)
                and not (sim.team_has_supply(t) and (self.camps - self.occ) and not (near and self.regional))
            ]
            if not free_all:
                continue
            best_any = min(sim.occ_portal_plan(self.pos(t), tower)[0] for t in free_all)
            choices = []
            for t in free_all:
                ok, cost, ops = sim.can_afford_occ_portal_now(t, tower)
                if ok:
                    choices.append((cost, t, ops))
            if not choices:
                continue
            best_now, t, _ = min(choices)
            if self.drain_aware and best_now > best_any + 10 * self.walk and sim.s.day < self.cut - 3:
                continue
            if self.regional and best_now > self.arrive + 6 * self.walk and sim.s.day <= self.mm.s2_end + 6:
                if sim.s.day <= self.mm.s1_end:
                    continue
                # Pay for useful new cells en route instead of sending a team
                # back across the entire opening tree to an activated frontier.
                entry = self._paver_entry(t)
                entry[tower] = 1
                _, path = self._dijkstra(self.pos(t), entry, .1, {tower})
                if path and any(v not in self.occ and v!=tower for _,v,_ in path):
                    if self._act(t,path)[0]:
                        self.plan_key = None
                        return True
            if sim.execute_occ_portal_capture(t, tower, wait_days_if_needed=False):
                self._record(t,tower,'tower')
                self.plan_key = None
                return True
        return False

    def _filler(self, t):
        """Finish surplus merit on valuable battles, comparing 0-OTM local chain vs bounded L5/L6 reposition."""
        mm, sim = self.mm, self.sim
        pos = self.pos(t)
        rem_wm = sim.team_wm_remaining(t)
        if self.drain_aware and rem_wm > 0:
            # Scroll-to-L6 escape if carrier is trapped in a dead-end far from L5/L6
            if sim.s.teleport_scrolls >= 1 and rem_wm >= 2:
                from solver.macro.wm_planner import terminal_drain_food
                no_sc_f, _ = terminal_drain_food(mm, pos, rem_wm, scrolls_left=0, occupied=self.occ)
                if no_sc_f >= 90.0:
                    open_l6 = [u for u in self.nb if u not in self.occ and mm.d.tiles[u].type == 201
                               and mm.d.tiles[u].level == 6 and self.open(u)]
                    if open_l6:
                        best_l6 = max(open_l6, key=lambda u: sum(
                            1 for v in self.nb[u] if v not in self.occ and mm.d.tiles[v].type == 201 and mm.d.tiles[v].level == 6
                        ))
                        if sim.scroll_and_resolve(t, best_l6, wait_days_if_needed=False):
                            self._record(t, best_l6, 'scroll_drain')
                            return True
        depth = min(rem_wm, 10 if self.drain_aware else 6)
        levels = mm.wm_bonus
        exclude = (self.wm.keys() | self.supply.keys() | self.high | self.camps) - self.occ
        if self.drain_aware:
            exclude = exclude | (self._neg_ev_avoid() - self.occ)

        def best_chain_from(start_u, max_d, already_first=False):
            if max_d <= 0:
                return 0.0, ()
            if already_first:
                g0 = levels[start_u] / self.bucket - max(0., mm.post_cost[start_u] - mm.base_exp[start_u] / self.bucket)
                beam = [(g0, start_u, (start_u,))]
                steps_rem = max_d - 1
            else:
                beam = [(0.0, start_u, ())]
                steps_rem = max_d
            best_val, best_path = (-inf, ()) if not already_first else (beam[0][0], beam[0][2])
            for _ in range(steps_rem):
                nxt = []
                for val, loc, path in beam:
                    for v in self.nb[loc]:
                        if v in self.occ or v in path or v in exclude or levels[v] <= 0:
                            continue
                        loss = max(0., mm.post_cost[v] - mm.base_exp[v] / self.bucket)
                        gain = levels[v] / self.bucket - loss
                        nxt.append((val + gain, v, path + (v,)))
                if not nxt:
                    break
                nxt.sort(reverse=True)
                beam = nxt[:40]
                if beam[0][0] > best_val:
                    best_val, best_path = beam[0][0], beam[0][2]
            return best_val, best_path

        local_val, local_path = best_chain_from(pos, depth, already_first=False)
        best_score = local_val if local_path else -inf
        best_steps = [(pos, local_path[0], False)] if local_path else None

        # Compare against bounded occupied-road reposition (0 portal hops!) to an open high-WM tile
        pure_l6_val = depth * (self.max_wm / self.bucket)
        need_reposition = (
            (not local_path or len(local_path) < depth or local_val < pure_l6_val - 1.0)
            if self.drain_aware
            else (not local_path or levels[local_path[0]] < self.max_wm - 3)
        )
        if depth >= 1 and need_reposition:
            occ_entry = {u: self.walk for u in self.occ}
            dist = self._dijkstra(pos, occ_entry, 1e9)
            cands = []
            for u in self.nb:
                if u in self.occ or u in exclude or levels[u] <= 0:
                    continue
                if not self.drain_aware and levels[u] < self.max_wm - 4:
                    continue
                d_otm = min((dist.get(nb, inf) for nb in self.nb[u] if nb in self.occ), default=inf)
                lim = (360.0 if self.drain_aware else (64.0 if local_path else 240.0))
                if d_otm <= lim:
                    if self.drain_aware and levels[u] < self.max_wm - 4 and local_path and d_otm > 48.0:
                        continue
                    est_g = (levels[u] / self.bucket) * depth - d_otm
                    cands.append((-est_g, d_otm, -levels[u], u))
            cands.sort()
            cur_cmp = best_score + (15.0 * len(local_path) if self.drain_aware else 0.0) if local_path else -inf
            for _, d_otm, _, u in cands[:(14 if self.drain_aware else 8)]:
                c_val, c_path = best_chain_from(u, depth, already_first=True)
                net = c_val - d_otm + (15.0 * len(c_path) if self.drain_aware else 0.0)
                if net > cur_cmp + 2.0:
                    occ_entry2 = {x: self.walk for x in self.occ}
                    occ_entry2[u] = self.arrive
                    _, p_road = self._dijkstra(pos, occ_entry2, 1e9, {u})
                    if p_road:
                        best_score = c_val - d_otm
                        cur_cmp = net
                        local_path = c_path
                        best_steps = p_road
        if self.drain_aware and (self.high - self.occ) and (self.wm.keys() - self.occ):
            if best_steps is not None and best_score < depth * ((self.max_wm - 4.0) / self.bucket):
                return False
        if best_steps:
            return self._act(t, best_steps)[0]
        return False

    def _harvest(self, t):
        sim = self.sim
        route = self.couriers.get(t, [])
        if self.refill_first and sim.s.teleport_scrolls:
            ready=[u for u in self.refill-self.occ if self.open(u)]
            ready = [u for u in ready if u in sim.eng.flying_targets(sim.s, t)]
            if ready:
                # A flight onto this boss refunds its own scroll. First remove
                # the refill dependency, then allocate the remaining inventory
                # afresh across both teams' ordinary boss and training legs.
                def flight_order(u):
                    local=self._dist(u)
                    adjacent_supers=sum(1/max(1,local.get(h,200)) for h in self.high-self.occ if h!=u)
                    return (u in route,adjacent_supers,-u)
                goal=max(ready,key=flight_order)
                if sim.scroll_and_resolve(t,goal,wait_days_if_needed=False):
                    self._record(t,goal,"scroll_refill")
                    return True
        if not route:
            return self._filler(t)
        target = route[0]
        fly = self.flights[t,target]
        if fly and target in sim.eng.flying_targets(sim.s, t):
            if self.open(target) and sim.s.teleport_scrolls and sim.scroll_and_resolve(t,target,wait_days_if_needed=False):
                self._record(t, target, 'scroll')
                return True
            return False
        quota = sim.team_wm_remaining(t) - len(route)
        # A completely paved path needs no charges except its endpoint and
        # fixed-portal hops. Take short stretches of valuable fresh battles
        # on the way when the holder has extra charges.
        entry = {u: self.walk for u in self.occ}
        for u in self.nb.keys() - self.occ:
            if u in self.high or u in self.wm or u in self.camps or u in self.supply:
                continue
            entry[u] = 17 + (self.max_wm - self.mm.wm_bonus[u]) * 3.5
            if self.drain_aware:
                ev_drag = max(0., self.mm.post_cost[u] - self.mm.base_exp[u] / self.bucket)
                wm_gap = max(0, self.max_wm - self.mm.wm_bonus[u]) / self.bucket
                # Only step onto fresh L6 en route when spare quota exists; avoid wandering onto L5 mid-tour
                entry[u] = (1.5 if wm_gap == 0 else 2.5) + wm_gap + ev_drag
            elif self.tuned:
                entry[u] = 2.5 + max(0, self.max_wm - self.mm.wm_bonus[u]) / self.bucket
        entry[target] = self.walk
        hop_price = (self.max_wm / self.bucket * self.hop_charge + .1) if self.tuned else self.walk*5
        _, path = self._dijkstra(self.pos(t), entry, hop_price, {target})
        if not path:
            return False
        spend = sum(self.hop_charge if tele else int(v not in self.occ and v != target) for _,v,tele in path)
        if spend > quota:
            if self.open(target):
                occupied = {u: self.walk for u in self.occ}
                occupied[target] = self.walk
                _, road = self._dijkstra(self.pos(t), occupied, hop_price, {target})
                if road and sum(self.hop_charge * tele for _,_,tele in road) <= quota:
                    return self._act(t, road)[0]
            if quota <= 1 or spend > quota + 3:
                return False
        return self._act(t, path)[0]

    def _bridge_to_merit(self, carriers, pavers):
        """Repair a carrier road whose portal debits exceed its spare charges."""
        sim = self.sim
        targets = self.high-self.occ
        if not carriers or not targets or len(targets)>12 or not all(self.open(u) for u in targets):
            return False
        if not any(sim.team_ap_avail(t) for t in carriers) or sim.s.food < max(self.mm.post_cost[u] for u in targets):
            return False
        from solver.macro.stage import _merit_assignment
        schedule = _merit_assignment(sim)
        if schedule:
            t,u,pads,fly = schedule[0]
            if fly:
                return sim.scroll_and_resolve(t,u,wait_days_if_needed=False)
            if pads:
                return sim.fixed_teleport(t,pads[0],wait_days_if_needed=False)
            return sim.move_and_resolve(t,u,wait_days_if_needed=False)
        # Every boss has an occupied neighbor, but this can still leave an
        # unaffordable sequence of fixed portals between the carrier and gate.
        # Commission the missing interior road from either exposed end.
        total = sum(sim.team_wm_remaining(t) for t in carriers)+sum(k for u,k in self.wm.items() if u not in self.occ)
        slack = max(0,total-len(targets))
        tariff = .1+self.hop_charge*self.max_wm/self.bucket
        entries = {v:(self.walk if v in self.occ else
                     11.+max(0.,self.mm.post_cost[v]-self.mm.base_exp[v]/self.bucket))
                   for v in self.nb if v in self.occ or v not in self.high|self.wm.keys()|self.supply.keys()}
        alternatives = []
        for t in carriers:
            for u in sorted(targets):
                if sim.s.teleport_scrolls:
                    alternatives.append((0 if u in self.refill else 100,t,u,True,[]))
                entries[u]=.1
                cost,path=self._dijkstra(self.pos(t),entries,tariff,{u})
                del entries[u]
                hops=sum(self.hop_charge for _,_,hop in path if hop)
                if path and hops<sim.team_wm_remaining(t):
                    cost+=max(0,hops-slack)*tariff
                    if not sim.s.teleport_scrolls and u in self.refill:
                        cost-=125.
                    alternatives.append((cost,t,u,False,path))
        for _,t,u,fly,path in sorted(alternatives):
            if fly and sim.scroll_and_resolve(t,u,wait_days_if_needed=False):
                return True
            if fly:
                continue
            needed=[v for _,v,hop in path if v not in self.occ and v!=u and not hop]
            if not needed:
                if self._act(t,path)[0]:
                    return True
                continue
            bids=[]
            for h in pavers:
                for v in needed:
                    if not self.open(v):
                        continue
                    ok,price,_=sim.can_afford_occ_portal_now(h,v)
                    if ok:
                        bids.append((price,h,v))
            if bids:
                _,h,v=min(bids)
                if sim.execute_occ_portal_capture(h,v,wait_days_if_needed=False):
                    return True
        return False

    def run(self):
        sim = self.sim
        while sim.s.day <= self.cut and not sim.eng.season_over(sim.s):
            self._schedule_merit()
            if self._activate():
                continue
            acted = False
            carriers = [t for t in self.teams if sim.team_has_wm(t)]
            for t in carriers:
                if self._harvest(t):
                    acted = True
                    break
            if acted:
                continue
            pavers = [t for t in self.teams if t not in carriers]
            self._paver_jobs(pavers)
            # Give each side a share of today's food; the team with the most
            # stored actions can otherwise lose next morning's recovery.
            pavers.sort(key=lambda t: (-sim.team_ap_avail(t), t))
            for t in pavers:
                if self._pave(t):
                    acted = True
                    break
            if acted:
                continue
            if self._bridge_to_merit(carriers,pavers):
                self.plan_key=None
                continue
            self.snaps[sim.s.day] = (sim.wm_gained, sim.camp_food_gained, sim.supply_saved, sim.total_otm)
            if (not ((self.high | self.wm.keys() | self.supply.keys() | self.camps) - self.occ)
                    and not any(sim.team_has_wm(t) or sim.team_has_supply(t) for t in self.teams)):
                break
            if sim.s.day == self.cut:
                break
            sim.end_day()
        return {
            'variant': self.variant, 'day': sim.s.day,
            'wm': sim.wm_gained, 'camp': sim.camp_food_gained,
            'supply': sim.supply_saved, 'otm': sim.total_otm,
            'camp_remaining': len(self.camps - self.occ),
            'high_remaining': len(self.high - self.occ),
            'milestones': self.events, 'by_day': self.snaps,
        }


def complete_remaining(source):
    """Resume at the last capture and build a physical approach to each outstanding strategic job."""
    from solver.macro.dispatch import replay_prefix
    from solver.sweep.global_milp import macro_inventory
    end=max(i for i,line in enumerate(source.lines) if line.startswith(('TELEPORT ','OCCUPY ','TRADE ','TRAIN ')))
    sim=replay_prefix(source,source.lines[:end+1])
    start_day=sim.s.day
    planner=_Macro(sim,22)
    mm=sim.mm
    while sim.s.day<=min(mm.season_days-1,start_day+25):
        if macro_inventory(sim)['strategic_complete']:
            return sim
        owned=sim.s.occupied_tiles
        high=planner.high-owned
        towers=planner.wm.keys()-owned
        camps=planner.camps-owned
        supply=planner.supply.keys()-owned
        warm=[t for t in planner.teams if sim.team_has_wm(t)]
        future=sum(sim.team_wm_remaining(t) for t in warm)+sum(planner.wm[u] for u in towers)
        spare=max(0,future-len(high))
        options=[]
        for t in planner.teams:
            stock=sim.team_wm_remaining(t)
            entry=planner._paver_entry(t)
            for u in high|towers|supply:
                entry.pop(u,None)
            if stock:
                for u in set(entry)-owned:
                    entry[u]+=max(0,mm.max_normal_wm-mm.wm_bonus[u])/planner.bucket
            toll=.04+int(bool(stock))*planner.hop_charge*mm.max_normal_wm/planner.bucket
            if stock or future==0:
                for u in high:
                    refund=u in planner.refill
                    if sim.s.teleport_scrolls and u in sim.eng.flying_targets(sim.s, t):
                        options.append((25-80*refund,t,u,None))
                    entry[u]=.1
                    for tariff in (toll,1e5):
                        price,path=planner._dijkstra(planner.pos(t),entry,tariff,{u})
                        used=sum(planner.hop_charge if hop else (v not in owned and v!=u) for _,v,hop in path)
                        if path and (not stock or used<stock):
                            merit_loss=max(0,used-spare)*mm.max_normal_wm/planner.bucket
                            options.append((price+merit_loss-75*refund,t,u,path))
                    entry.pop(u)
            if not stock:
                goals=[(u,{u},-65 if not warm else 2) for u in towers]
                goals.extend((u,{u},-65 if sim.s.day<=mm.s2_end else -15) for u in camps)
                goals.extend((u,{u},-15) for u in supply)
                goals.extend((u,set(planner.nb[u])-owned,16) for u in high)
                for u,targets,bonus in goals:
                    if not targets:
                        continue
                    fees=entry.copy()
                    if u in targets:
                        fees[u]=.1
                    else:
                        targets-=high|towers|supply
                    price,path=planner._dijkstra(planner.pos(t),fees,toll,targets)
                    if path:
                        options.append((price+bonus,t,u,path))
            if stock and not high and not towers:
                goals={v for v in planner.nb.keys()-owned if mm.wm_bonus[v]>=mm.max_normal_wm-3}
                price,path=planner._dijkstra(planner.pos(t),entry,toll,goals)
                if path:
                    options.append((price,t,path[-1][1],path))
        for _,t,u,path in sorted(options,key=lambda k:k[:3]):
            trial=sim.clone()
            if path is None:
                trial.scroll_and_resolve(t,u,wait_days_if_needed=False)
            else:
                for a,b,hop in path:
                    if hop:
                        if not trial.fixed_teleport(t,a,wait_days_if_needed=False):
                            break
                    elif b not in trial.s.occupied_tiles:
                        trial.move_and_resolve(t,b,wait_days_if_needed=False)
                        break
                    if len(trial.s.occupied_tiles)>len(owned):
                        break
            if len(trial.s.occupied_tiles)>len(owned):
                sim=planner.sim=trial
                break
        else:
            if sim.s.day>=mm.season_days-1:
                break
            sim.end_day()
    return None


def run_macro(sim, *, variant=0):
    """Advance the live session through the camp deadlines and merit harvest."""
    if not sim.eng.has_bagua(sim.s):
        raise ValueError('The macro requires a live post-Bagua session')
    if 348 <= variant < 356:
        from solver.macro.camp_dispatch import CampDispatch
        return CampDispatch(sim, variant - 300).run()
    if 340 <= variant < 348:
        base_v = (8, 22, 26, 28, 29, 20, 21, 23)[variant - 340]
        return _Macro(sim, base_v, drain_aware=True).run()
    if 300<=variant<340:
        from solver.macro.camp_dispatch import CampDispatch
        return CampDispatch(sim,variant-300).run()
    if 280 <= variant < 296:
        from solver.macro.refills import RefundRelay
        return RefundRelay(sim,variant-280).run()
    if 240 <= variant < 280:
        from solver.macro.gate_tours import GateTours
        return GateTours(sim,variant-240).run()
    if 200 <= variant < 240:
        from solver.macro.wings import WingMacro
        return WingMacro(sim,variant-200).run()
    if variant>=160:
        from solver.macro.stage import StagedMacro
        return StagedMacro(sim,variant).run()
    if variant>=40:
        from solver.macro.landmarks import LandmarkMacro
        return LandmarkMacro(sim, variant).run()
    return _Macro(sim, variant).run()
