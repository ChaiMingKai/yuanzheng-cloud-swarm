"""Build camp and merit approaches while keeping the remaining sweep connected."""
import heapq
from math import ceil, inf

import networkx as nx

from solver.macro.landmarks import LandmarkMacro


def _bridge_excursion_costs(mm, base):
    """Multi-source Dijkstra from `base` computing (entry_drag_f, entry_steps) on walkable edges."""
    lam = mm.marginal_ev_cutoff
    if lam <= 0:
        return {u: 0.0 for u in mm.G}, {u: 0 for u in mm.G}
    drag = {
        u: 0.0 if u in base else max(0.0, mm.post_cost[u] - mm.base_exp[u] / lam)
        for u in mm.G
    }
    dist_drag = {u: 0.0 for u in base}
    dist_steps = {u: 0 for u in base}
    pq = [(0.0, 0, u) for u in base]
    heapq.heapify(pq)
    while pq:
        d, st, u = heapq.heappop(pq)
        if d > dist_drag[u] + 1e-9:
            continue
        add_d = 0.0 if u in base else drag[u]
        for v in mm.G[u]:
            nd = d + add_d
            nst = st + 1
            old = dist_drag.get(v, inf)
            if nd < old - 1e-9 or (abs(nd - old) <= 1e-9 and nst < dist_steps.get(v, 10**9)):
                dist_drag[v] = nd
                dist_steps[v] = nst
                heapq.heappush(pq, (nd, nst, v))
    return dist_drag, dist_steps


def net_positive_high_tiles(mm, occupied=None):
    """Map-agnostic net-EV-positive high-value tile set per canonical `d.season_objective`.

    Always includes bosses (202), trainings (901), and high-tier battles (201 L5/L6).
    Includes 201 L4 components, positive-EV 203 trials (`ev_ratio > marginal_ev_cutoff`),
    and 302 merchants ONLY when their food-equivalent surplus exceeds minimum bridge drag
    plus return OTM. Excludes negative-EV 203 (e.g. L1), over-bridged net-negative 203/302/L4
    excursions, and optional 303 ruin tablets (which remain eligible in polygon/ear/polish
    without forcing OTM detours).

    Guarantees monotonicity: `net_positive_high_tiles(mm) <= net_positive_high_tiles(mm, occupied)`.
    """
    if occupied is None:
        cached = getattr(mm, "_net_positive_high_tiles_cache", None)
        if cached is not None:
            return set(cached)
    lam = mm.marginal_ev_cutoff
    step = float(mm.eng._bagua_move_occ)
    occ_set = set(occupied) if occupied is not None else set()
    static_base = net_positive_high_tiles(mm, occupied=None) if occupied is not None else set()

    wm_sup = {u for u, _ in mm.wm_towers} | {u for u, _ in mm.supply_towers}
    always_high = {
        u for u in mm.G
        if mm.d.tiles[u].type in (202, 901)
        or (mm.d.tiles[u].type == 201 and mm.d.tiles[u].level in (5, 6) and mm.ev_ratio[u] > lam + 1e-7)
    }
    inter_p = {
        u for a, b in mm.inter_portals for u in (a, b)
        if mm.mg.component_of[u] != mm.start_comp or (a in occ_set and b in occ_set)
    }
    backbone = (
        always_high
        | occ_set
        | {mm.start_tile}
        | set(mm.badge_set)
        | set(mm.camps)
        | wm_sup
        | inter_p
        | {u for u in mm.G if mm.d.tiles[u].type == 201 and mm.d.tiles[u].level == 3 and mm.ev_ratio[u] >= lam - 1e-9}
    )

    def _is_zero_drag(v, base):
        return v in base or (lam > 0 and (mm.post_cost[v] - mm.base_exp[v] / lam) <= 1e-9)

    dd, ds = _bridge_excursion_costs(mm, backbone)
    l4_nodes = {u for u in mm.G if mm.d.tiles[u].type == 201 and mm.d.tiles[u].level == 4 and mm.ev_ratio[u] > lam + 1e-7}
    kept_l4 = set()
    for comp in nx.connected_components(mm.G.subgraph(l4_nodes)):
        if comp <= occ_set:
            kept_l4 |= comp
            continue
        rem = comp - occ_set
        tot_surp = sum(mm.base_exp[u] / lam - mm.post_cost[u] for u in rem)
        ed = min(dd.get(u, inf) for u in rem)
        if ed == inf:
            continue
        es = min(ds.get(u, 10**9) for u in rem if abs(dd.get(u, inf) - ed) < 1e-6)
        if ed > 1e-9:
            cost = ed + min(es * step, ed)
        else:
            ext_zero = {v for u in rem for v in mm.G[u] if v not in rem and _is_zero_drag(v, backbone)}
            fresh_zero = {v for v in ext_zero if v not in occ_set}
            cost = 0.0 if (len(ext_zero) >= 2 and (not occ_set or fresh_zero)) else step
        if tot_surp > cost + 1e-6:
            kept_l4 |= comp

    base = backbone | kept_l4
    dd, ds = _bridge_excursion_costs(mm, base)
    kept_spec = set()
    for u in mm.G:
        t = mm.d.tiles[u]
        if t.type not in (203, 302):
            continue
        if mm.ev_ratio[u] <= lam + 1e-7:
            continue
        if u in occ_set:
            kept_spec.add(u)
            continue
        surp = mm.base_exp[u] / lam - mm.post_cost[u]
        ed, es = dd.get(u, inf), ds.get(u, 10**9)
        if ed == inf:
            continue
        if ed > 1e-9:
            cost = ed + min(es * step, ed)
        else:
            zero_nbs = [v for v in mm.G[u] if _is_zero_drag(v, base)]
            fresh_zero_nbs = [v for v in zero_nbs if v not in occ_set]
            cost = 0.0 if (len(zero_nbs) >= 2 and (not occ_set or fresh_zero_nbs)) else step
        if surp > cost + 1e-6:
            kept_spec.add(u)

    result = always_high | kept_l4 | kept_spec | static_base
    if occupied is None:
        mm._net_positive_high_tiles_cache = frozenset(result)
    return result


def high_tiles(mm, occupied=None):
    return net_positive_high_tiles(mm, occupied=occupied)


def components(mm, members):
    sizes = [len(part) for part in nx.connected_components(mm.G.subgraph(members))]
    return {"components": len(sizes), "singletons": sizes.count(1)}


class WingMacro(LandmarkMacro):
    def __init__(self, sim, design):
        super().__init__(sim, 40+design)
        self.s2_deadline = design >= 16
        if self.s2_deadline:
            self.drain_aware = True
            self.refill_first = True
            k = design - 16
            self.allow_s2_supply = bool(k & 1)
            self.s2_cliff_heavy = bool((k >> 1) & 1)
            self.sprint_profile = bool((k >> 2) & 1)
            self.committed_camp = {}
            self.deep_owner = None
        self.high_yield = high_tiles(self.mm)
        self.topology_key = None
        self.supply_plan = {}
        self.selection = {}
        self.ears = 0
        self.crossings = 0
        self.opened_with = sum(sim.team_has_wm(t) for t in self.teams)
        self.cut = min(self.mm.season_days, self.mm.s2_end+26)
        if not self.s2_deadline:
            self.refill_first = False

    def _topology(self):
        if self.topology_key == len(self.occ):
            return
        fresh = self.nb.keys()-self.occ
        target = self.high_yield & fresh
        self.degree_left = {u: len(target.intersection(self.nb[u])) for u in target}
        if self.s2_deadline and self.topology_key is not None and len(self.occ) - self.topology_key < 5:
            # Reuse recent articulation cuts for 5x faster WingMacro while keeping fresh degrees exact.
            return
        # Splitting a narrow land bridge matters even when its connecting
        # tile has little intrinsic value. Both cuts exclude fixed-portal arcs.
        cuts = set(nx.articulation_points(self.mm.G.subgraph(fresh)))
        economic_cuts = set(nx.articulation_points(self.mm.G.subgraph(target)))
        self.cut_cost = {}
        if self.s2_deadline:
            strength = 6. if self.sprint_profile else 14.
        else:
            strength = (8.,16.,30.)[self.design % 3]
        for u in fresh:
            isolated = sum(self.degree_left.get(v) == 1 for v in self.nb[u])
            self.cut_cost[u] = strength*((u in cuts)+.7*(u in economic_cuts)+.65*isolated)
        self.topology_key = len(self.occ)

    def _paver_entry(self, t):
        self._topology()
        price = self.bucket
        urgent = self.sim.s.day <= self.mm.s2_end and bool(self.camps-self.occ)
        if self.s2_deadline:
            pace = (2.4 if self.sprint_profile else 3.6) if urgent else 2.4
            occ_mult = (1.35 if self.sprint_profile else 1.55) if urgent else 1.85
            cut_scale = (0.12 if self.sim.s.day <= self.mm.s1_end else 0.30) if urgent else 1.0
        else:
            pace = (4.,7.,10.)[(self.design//3) % 3] if urgent else 3.
            occ_mult = 1.15 if urgent else 1.6
            cut_scale = 1.0
        # The other paver's nearby unfinished wing is cheaper for that paver.
        others = [self._dist(self.pos(h)) for h in self.teams if h != t and not self.sim.team_has_wm(h)]
        home = self._dist(self.pos(t))
        result = {}
        for u in self.nb:
            if u in self.occ:
                result[u] = self.walk*occ_mult
                continue
            loss = max(0., self.mm.post_cost[u]-self.mm.base_exp[u]/price)
            degree = self.degree_left.get(u)
            frontier = 2.5 if degree is not None and degree <= 2 else 0.
            wing = min((d.get(u,999) for d in others),default=999)
            overlap = min(5.,max(0,home.get(u,999)-wing-3)*.6)
            cut_w = self.cut_cost.get(u, 0.) * cut_scale
            result[u] = max(.55, pace+.72*loss+cut_w+overlap-frontier)
        if self.s2_deadline:
            for u in self._neg_ev_avoid():
                if u not in self.occ and u in result:
                    result[u] += 36.
        for u in self.camps-self.occ:
            result[u] = .35 if self.s2_deadline else .4
        for u in (self.high | self.wm.keys() | self.supply.keys())-self.occ:
            result[u] = inf
        return result

    def _camp_s2_slack(self, t, camp_tile):
        """Map-agnostic estimated days of slack before `mm.s2_end` for paver `t` to reach `camp_tile`."""
        daily_ap = max(1, self.mm.d.season["daily_action_recovery"])
        d_steps = self._dist(camp_tile).get(self.pos(t), 999)
        days_left = max(1, self.mm.s2_end - self.sim.s.day + 1)
        return days_left - d_steps / (daily_ap * 0.85)

    def _wing_s2_dispatch_phase(self):
        """Food/AP-aware S1/S2 camp sprint using WingMacro boundary-hugging entry costs & neg-EV avoidance."""
        sim = self.sim
        mm = self.mm
        recovery = max(1, mm.d.season['daily_action_recovery'])
        ap_cap = mm.d.season.get('action_cap', 20)
        daily = mm.d.level_row(sim.s.level)['daily_food']
        deadline = mm.s2_end if (self.s2_cliff_heavy or self.sprint_profile) else mm.s1_end
        committed = self.committed_camp
        deep_owner = None
        while sim.s.day <= deadline and (self.camps - self.occ):
            cold = [t for t in self.teams if not sim.team_has_wm(t)]
            if not cold:
                break
            spent_sup = False
            for t in cold:
                if sim.team_has_supply(t):
                    if self._discount(t):
                        spent_sup = True
                        break
            if spent_sup:
                continue
            cliff = mm.s1_end if sim.s.day <= mm.s1_end else mm.s2_end
            remaining = self.camps - self.occ
            if deep_owner is not None and (deep_owner[1] in self.occ or deep_owner[0] not in cold):
                deep_owner = None
            raw = []
            for t in cold:
                entry = self._paver_entry(t)
                for u in self.supply.keys() - self.occ:
                    if self.allow_s2_supply and sim.s.day > mm.s1_end and not sim.team_has_supply(t) and len(remaining) <= 5:
                        entry[u] = 4.0
                    else:
                        entry[u] = inf
                for u in remaining:
                    entry[u] = .4
                dist_m, prev_m = self._dijkstra_tree(self.pos(t), entry, .04)
                for target in sorted(remaining):
                    if target not in dist_m:
                        continue
                    path = self._reconstruct(prev_m, target)
                    if not path:
                        continue
                    weight = dist_m[target]
                    fresh = [b for _, b, hop in path if not hop and b not in self.occ]
                    food = sum(mm.post_cost[v] for v in fresh) + self.walk * sum(not hop and b in self.occ for _, b, hop in path)
                    ap = sum(mm.d.occupy_action_cost(mm.d.tiles[v]).get('value') or 0 for v in fresh)
                    ap_days = max(0, ceil((ap - sim.team_ap_avail(t)) / recovery))
                    days = max(0, ap_days, ceil((food - sim.s.food) / daily))
                    near = min((self._dist(target).get(u, 999) for u in remaining if u != target), default=0)
                    merit_road = any(v in self.nb[u] for u in self.high - self.occ for v in fresh)
                    refill_road = (not sim.s.teleport_scrolls) and any(
                        v in self.nb[u] for u in self.refill - self.occ if not self.open(u) for v in fresh
                    )
                    raw.append((days, ap_days, food, weight, near, merit_road, refill_road, t, target, path))
            if self.s2_cliff_heavy and sim.s.day >= mm.s1_end and len(cold) >= 2 and len(remaining) >= 2 and deep_owner is None:
                by_c = {}
                for row in raw:
                    c_id = row[8]
                    cand = (row[1], row[2], row[7])
                    if c_id not in by_c or cand < by_c[c_id]:
                        by_c[c_id] = cand
                if by_c:
                    s2_left = max(1, mm.s2_end - sim.s.day + 1)
                    far_c, far_info = max(by_c.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                    if far_info[0] >= max(2, s2_left - 3):
                        deep_owner = (far_info[2], far_c)
            offers = []
            for days, ap_days, food, weight, near, merit_road, refill_road, t, target, path in raw:
                ap_now = sim.team_ap_avail(t)
                ap_ov = -26.0 if ap_now > ap_cap - recovery else -3.0 * ap_now
                is_deep = (deep_owner == (t, target))
                other_deep = (deep_owner is not None and deep_owner[1] == target and deep_owner[0] != t)
                prio = (
                    days * 44. + .052 * food + .48 * weight + near * 2.4
                    - 14. * merit_road - 30. * refill_road
                    - 18. * (committed.get(t) == target)
                    + 42. * any(h != t and v == target for h, v in committed.items())
                    + ap_ov - (85. if is_deep else 0.) + (110. if other_deep else 0.)
                )
                late = False if is_deep else (days + sim.s.day > cliff)
                offers.append((late, prio, t, target, path))
            offers.sort(key=lambda x: x[:4])
            if not offers:
                break
            if offers[0][0] and cliff == deadline and not self.s2_cliff_heavy:
                break
            changed = False
            chosen = set()
            for late, _, t, u, path in offers:
                if t in chosen or (late != offers[0][0] and not self.s2_cliff_heavy):
                    continue
                chosen.add(t)
                if self._act(t, path)[0]:
                    committed[t] = u
                    changed = True
                    break
            if changed:
                continue
            self._schedule_merit()
            if sim.s.food > daily * (.30 if self.sprint_profile else .45):
                if any(self._harvest(t) for t in self.teams if t not in cold):
                    continue
            if sim.s.day >= deadline:
                break
            sim.end_day()

    def _dijkstra_tree(self, src, entry, hop):
        dist = {src: 0.0}
        prev = {src: None}
        pq = [(0.0, src)]
        nb = self.nb
        port = self.port
        while pq:
            d, u = heapq.heappop(pq)
            if d != dist[u]:
                continue
            for v in nb[u]:
                w = entry.get(v, inf)
                if w < inf:
                    nd = d + w
                    if nd < dist.get(v, inf):
                        dist[v] = nd
                        prev[v] = (u, False)
                        heapq.heappush(pq, (nd, v))
            if u in port:
                v = port[u]
                nd = d + hop
                if nd < dist.get(v, inf):
                    dist[v] = nd
                    prev[v] = (u, True)
                    heapq.heappush(pq, (nd, v))
        return dist, prev

    @staticmethod
    def _reconstruct(prev, target):
        path = []
        u = target
        while prev.get(u) is not None:
            p, tele = prev[u]
            path.append((p, u, tele))
            u = p
        path.reverse()
        return path

    def _choose(self, t):
        sim = self.sim
        first = {r[0] for r in self.couriers.values() if r}
        pending = (self.camps | self.high | self.wm.keys() | self.supply.keys())-self.occ
        held = {g for h,g in self.selection.items() if h!=t and g in pending}
        costs = self._paver_entry(t)
        for u in self.supply.keys()-self.occ:
            if not sim.team_has_supply(t):
                costs[u] = 3.
        distances = self._dijkstra(self.pos(t),costs,.03)
        end = self.mm.s1_end if sim.s.day<=self.mm.s1_end else self.mm.s2_end
        camp_price = 115. if sim.s.day <= self.mm.s1_end else 90. if sim.s.day<=self.mm.s2_end else 35.
        cand = []
        for u in sorted(pending):
            if u in held:
                continue
            gate_job = u in self.high or u in self.wm
            if gate_job and self.open(u):
                continue
            goals = set(self.nb[u]) if gate_job else {u}
            cost = min((distances.get(v,inf) for v in goals),default=inf)
            if cost==inf:
                continue
            nearest = self._dist(u)
            cluster = sum(1/max(1,nearest.get(v,999)) for v in pending if v!=u)
            reward = 0.
            if u in self.camps:
                reward = camp_price
                if sim.s.day <= end and nearest.get(self.pos(t),999) <= (end-sim.s.day+1)*5:
                    reward += 24.
            if u in self.refill:
                if self.s2_deadline:
                    reward += 95. if not sim.s.teleport_scrolls else 35.
                else:
                    reward += (100.,60.,140.)[(self.design//3)%3] if not sim.s.teleport_scrolls else 35.
            if u in first:
                reward += 48.
            if u in self.supply:
                reward += 22. if sim.s.day>self.mm.s1_end else -10.
            crowd = sum(max(0,9-nearest.get(v,999))*3 for v in held)
            cand.append((cost-reward-15*cluster+crowd,u,goals))
        if not cand:
            return None, []
        _, target, goals = min(cand)
        _, path = self._dijkstra(self.pos(t),costs,.03,goals)
        return target, path

    def _activate(self):
        if not self.s2_deadline:
            return super()._activate()
        sim = self.sim
        rem_camps = self.camps - self.occ
        for tower in sorted(self.wm.keys() - self.occ):
            if not self.open(tower):
                continue
            roles = [t for t in self.teams if not sim.team_has_wm(t)]
            # Keep 2 pavers pushing camps until S2 camps are almost complete or Carrier #1 finishes.
            if rem_camps and sim.s.day <= self.mm.s2_end and len(roles) <= 2 and len(rem_camps) > 2:
                continue
            if len(roles) <= 1 and rem_camps and sim.s.day <= self.mm.s2_end:
                continue
            jobs = self.couriers.get(-tower, [])
            ready = not jobs or self.open(jobs[0]) or sim.s.day >= self.mm.s1_end
            best_any = min(sim.occ_portal_plan(self.pos(t), tower)[0] for t in roles)
            bids = []
            for t in roles:
                if sim.team_has_supply(t) and not ready:
                    continue
                entries = self._paver_entry(t)
                entries[tower] = 1.
                cost, path = self._dijkstra(self.pos(t), entries, .5, {tower})
                if cost < inf:
                    bids.append((cost, t, path))
            if not bids:
                continue
            cost, t, path = min(bids)
            if not ready and cost > 2:
                continue
            if sim.occ_portal_plan(self.pos(t), tower)[0] > best_any + 10 * self.walk and sim.s.day < self.cut - 3:
                continue
            if sim.s.day <= self.mm.s1_end and cost > 28:
                continue
            if sim.s.day <= self.mm.s2_end and cost > 75 and rem_camps:
                continue
            if self._act(t, path)[0]:
                self.selection.pop(t, None)
                self.path[t] = []
                self.plan_key = None
                return True
        return False

    def _discount(self, t, *, excluded=(), anchor=None, horizon=None,cross_zone=False,origin_zone=None):
        """Price entire supply walks launched by road, fixed portal or scroll."""
        sim = self.sim
        src = self.pos(t)
        original=self.mm.mg.component_of[src] if origin_zone is None else origin_zone
        charges = sim.s.team(t).buff_remaining("兵粮")
        if horizon is not None:
            charges=min(charges,horizon)
        stored = self.supply_plan.get(t)
        if stored and src in self.nb[stored[0]] and stored[0] not in self.occ:
            if sim.move_and_resolve(t,stored[0],wait_days_if_needed=False):
                stored.pop(0)
                return True
            return False
        eligible = self.nb.keys()-self.occ-self.high-self.camps-self.wm.keys()-self.supply.keys()-set(excluded)
        if self.s2_deadline:
            eligible = eligible - self._neg_ev_avoid()
        step = self.walk
        fee = {v:step for v in self.occ}
        # A portal consumes a discount before the team reaches its new wing.
        best_save = max((self.mm.supply_save[v] for v in eligible),default=0)
        portal_price = .02+self.hop_charge*best_save
        roads = self._dijkstra(src,fee,portal_price,count_hops=True)
        bank = sim.s.teleport_scrolls
        flight_price = (100. if self.high-self.occ else 5.) if bank else inf
        floor = self.bucket
        def gain(v):
            return self.mm.supply_save[v]-max(0.,self.mm.post_cost[v]-self.mm.base_exp[v]/floor)
        rows = []
        for v in sorted(eligible):
            if cross_zone and self.mm.mg.component_of[v]==original:
                continue
            gates = [p for p in self.nb[v] if p in self.occ]
            if not gates:
                continue
            gate = min(gates,key=lambda p:roads[0].get(p,inf))
            road = roads[0].get(gate,inf)
            hops = roads[1].get(gate,0)
            if road<=(650 if cross_zone else 200) and charges>hops*self.hop_charge:
                rows.append((gain(v)-road,(v,),False,charges-hops*self.hop_charge))
            if bank:
                rows.append((gain(v)+self.arrive-flight_price,(v,),True,charges))
        # Preserve competing entry regions through the first few expansions.
        beam = sorted(rows,reverse=True)[:130]
        best = None
        for depth in range(1,charges+1):
            expanded = []
            for score,seq,fly,available in beam:
                if depth == available:
                    if cross_zone and not any(self.mm.d.tiles[v].type==201 and self.mm.d.tiles[v].level>=5 for v in seq):
                        continue
                    net=score if anchor is None else score-5.*self._dist(anchor).get(seq[-1],len(self.nb))
                    if best is None or net>best[0]:
                        best = net,seq,fly
                    continue
                for v in self.nb[seq[-1]]:
                    if v in eligible and v not in seq:
                        expanded.append((score+gain(v),seq+(v,),fly,available))
            per_end = {}
            beam = []
            for row in sorted(expanded,reverse=True):
                end = row[1][-1]
                if per_end.get(end,0)<2:
                    beam.append(row)
                    per_end[end] = per_end.get(end,0)+1
                    if len(beam)>=130:
                        break
        if best is None:
            return super()._pave(t) if self.jobs[t] else False
        _,seq,fly = best
        crossing = original!=self.mm.mg.component_of[seq[0]]
        if fly:
            ok = sim.scroll_and_resolve(t,seq[0],wait_days_if_needed=False)
        else:
            fee[seq[0]]=self.arrive
            _, road = self._dijkstra(src,fee,portal_price,{seq[0]})
            ok,_ = self._act(t,road)
        if ok and seq[0] in self.occ:
            self.supply_plan[t] = list(seq[1:])
            self.crossings += int(crossing)
        return ok

    def _pave(self,t):
        if self.sim.team_has_supply(t):
            self.selection.pop(t,None)
            self.path[t] = []
            return self._discount(t)
        target = self.selection.get(t)
        if target is None or self._is_job_done(target) or not self.path[t]:
            target, self.path[t] = self._choose(t)
            self.selection[t] = target
        path = self.path[t]
        if not path:
            return False
        at = self.pos(t)
        a,b,hop = path[0]
        # Replacing one ordinary edge by two fresh edges leaves the next
        # milestone reachable from precisely the position used by the plan.
        allow_ear = True
        if self.s2_deadline and (self.camps - self.occ) and self.sim.s.day <= self.mm.s2_end:
            allow_ear = (target in self.camps and self._camp_s2_slack(t, target) > 4.5 and self.sim.s.day > self.mm.s1_end)
        if allow_ear and at==a and not hop and b not in self.occ:
            candidates = (set(self.nb[at]) & set(self.nb[b]) & self.high_yield
                          - self.occ - self.high - self.wm.keys() - self.supply.keys())
            if self.s2_deadline:
                candidates = candidates - self._neg_ev_avoid()
            remaining = self.high_yield-self.occ
            ears = [(len(remaining.intersection(self.nb[v])),v) for v in candidates]
            if ears:
                degree,v = min(ears)
                if degree <= (2 if self.sim.s.day>self.mm.s1_end else 1):
                    if self.sim.move_and_resolve(t,v,wait_days_if_needed=False):
                        self.ears += 1
                        path[0] = (v,b,False)
                        return True
        ok, used = self._act(t,path)
        if ok:
            self.path[t] = path[used:]
        return ok

    def _paver_jobs(self,team_ids):
        for t in self.teams:
            if t not in team_ids:
                self.selection.pop(t,None)
                self.path[t] = []

    def _harvest(self,t):
        sim = self.sim
        # When the global tour is waiting for a gate, try every currently
        # exposed super. Capturing a refund on foot opens another flight.
        route = self.couriers.get(t,[])
        if route and super()._harvest(t):
            return True
        goals = [u for u in self.high-self.occ if self.open(u)]
        fee = {v:self.walk for v in self.occ}
        hop_price = .02+self.hop_charge*self.max_wm/self.bucket
        distances = self._dijkstra(self.pos(t),fee,hop_price)
        options = []
        for u in goals:
            d = min((distances.get(v,inf) for v in self.nb[u]),default=inf)
            refund = u in self.refill
            others = [self._dist(self.pos(h)).get(u,999)*self.walk for h in self.teams
                      if h!=t and sim.team_has_wm(h)]
            if sim.s.teleport_scrolls and (refund or not (self.refill-self.occ) or d>=135):
                options.append(((0 if refund else 85),u,True))
            if d < (185 if refund and not sim.s.teleport_scrolls else 75):
                options.append((d + max(0,d-min(others,default=inf)) - (95 if refund else 0),u,False))
        for _,u,fly in sorted(options):
            if fly:
                ok=sim.scroll_and_resolve(t,u,wait_days_if_needed=False)
            else:
                fee[u]=self.walk
                _,path=self._dijkstra(self.pos(t),fee,hop_price,{u})
                del fee[u]
                ok,_=self._act(t,path)
            if ok:
                return True
        remaining = len(self.high-self.occ)
        stock = sum(sim.team_wm_remaining(h) for h in self.teams)+sum(k for u,k in self.wm.items() if u not in self.occ)
        if not remaining or (not route and stock>remaining and
                (len([h for h in self.teams if sim.team_has_wm(h)])>1 or not goals)):
            return self._filler(t)
        return False

    def run(self):
        if self.s2_deadline:
            self._wing_s2_dispatch_phase()
            self.selection.clear()
            self.path = {t: [] for t in self.teams}
            self.plan_key = None
        result = super().run()
        if self.s2_deadline:
            # Ensure zero stranded WM charges if all strategic landmarks finished before season close.
            rem_wm = sum(self.sim.team_wm_remaining(t) for t in self.teams)
            if rem_wm > 0 and not ((self.high | self.wm.keys() | self.camps) - self.occ):
                while self.sim.s.day < self.mm.season_days - 2 and sum(self.sim.team_wm_remaining(t) for t in self.teams) > 0:
                    progressed = False
                    for t in self.teams:
                        if self.sim.team_has_wm(t) and self._filler(t):
                            progressed = True
                            break
                    if not progressed:
                        self.sim.end_day()
                result['day'] = self.sim.s.day
                result['wm'] = self.sim.wm_gained
                result['otm'] = self.sim.total_otm
        fresh = self.nb.keys()-self.occ
        result.update(wing_design=self.design, triangle_captures=self.ears,
                      supply_zone_changes=self.crossings, initial_carriers=self.opened_with,
                      fresh=components(self.mm,fresh),high_value=components(self.mm,fresh & self.high_yield))
        return result
