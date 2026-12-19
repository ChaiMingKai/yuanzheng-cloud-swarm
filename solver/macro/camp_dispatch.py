"""Allocate today's food between camp approaches and merit carriers before each reward cliff."""
import heapq
import itertools
from math import ceil, inf, isfinite

import networkx as nx

from solver.macro.logistics import _Macro


class CampDispatch(_Macro):
    def __init__(self,sim,design):
        if design>=48:
            # 348..355: Steiner-Branch AP-balanced 0-S3-camp dispatch + drain-aware _Macro handoff
            handoffs=(26,22,28,8,26,22,28,8)
            base_v=handoffs[(design-48)%len(handoffs)]
        elif design>=36:
            # 336..339: Surgical S2-deadline + sticky deep-corridor + neg-EV-avoiding CampDispatch
            handoffs=(26,28,26,22)
            base_v=handoffs[(design-36)%len(handoffs)]
        elif design>=24:
            # 324..335: P1 charge-drain-aware + early Carrier #1 unfreeze S1/S2 camp blitz
            handoffs=(22,26,28,8,22,26,28,8,22,26,28,8)
            base_v=handoffs[(design-24)%len(handoffs)]
        elif design>=12:
            # 312..315: supply-protected S1/S2 camp sprint handing off to (26, 8, 22, 8)
            # 316..319: supply-protected S1/S2 camp sprint handing off to (28, 29, 28, 26)
            # 320..323: supply-protected S1/S2 camp sprint with higher carrier food share
            handoffs=(26,8,22,8,28,29,28,26,26,8,22,29)
            base_v=handoffs[(design-12)%len(handoffs)]
        else:
            base_v=(8,22,8,22)[design%4]
        super().__init__(sim,base_v,drain_aware=(design>=24))
        self.design=design
        self.protect_supply=design>=12
        self.early_unfreeze=24<=design<36
        self.surgical_s2=36<=design<40
        self.steiner_s2=design>=48
        self.drain_orders={}
        self._drain_checked=set()
        self.network=self.mm.G.copy()
        self.network.add_edges_from(self.mm.portal_pairs)

    def _step_early_drain(self,allow_otm=200,force_start=False):
        """Execute P1 early Carrier #1 drain to unfreeze a 3rd team for S2 camp blitz."""
        from solver.macro.wm_planner import plan_early_carrier_drain
        sim=self.sim
        mm=self.mm
        warm=[t for t in self.teams if sim.team_has_wm(t)]
        if not warm:
            return False
        # Continue any already-committed early drain chain first
        for t in warm:
            order=self.drain_orders.get(t)
            if not order:
                continue
            while order and order[0] in self.occ:
                order.pop(0)
            if not order:
                self.drain_orders.pop(t,None)
                continue
            nxt=order[0]
            if self.open(nxt):
                if sim.move_and_resolve(t,nxt,wait_days_if_needed=False):
                    self.events.append((sim.s.day,t,nxt,'early_drain'))
                    order.pop(0)
                    return True
                return False
            self.drain_orders.pop(t,None)
        # Memoize failed lookups on identical (day, occ_len, pos, rem, sc, allow_otm, force_start)
        if not force_start and sim.s.day<mm.s1_end-1:
            # Before s1_end-1, only trigger early drain if a 0-OTM scroll-boss + L6 drain is already open!
            for t in warm:
                ck=(sim.s.day,len(self.occ),t,self.pos(t),sim.team_wm_remaining(t),sim.s.teleport_scrolls,0,False)
                if ck in self._drain_checked:
                    continue
                plan=plan_early_carrier_drain(sim,t,mm,max_otm_food=0,min_level=6,allow_scroll_boss=True)
                if plan.get('should_drain') and plan.get('use_scroll') and plan.get('loss_exp',999)<=4.0:
                    steps=list(plan['steps'])
                    if steps and sim.scroll_and_resolve(t,steps[0],wait_days_if_needed=False):
                        self.events.append((sim.s.day,t,steps[0],'early_scroll_drain'))
                        if len(steps)>1:
                            self.drain_orders[t]=steps[1:]
                        return True
                self._drain_checked.add(ck)
            return False
        for t in warm:
            ck=(sim.s.day,len(self.occ),t,self.pos(t),sim.team_wm_remaining(t),sim.s.teleport_scrolls,allow_otm,True)
            if ck in self._drain_checked:
                continue
            plan=plan_early_carrier_drain(sim,t,mm,max_otm_food=allow_otm,min_level=5,allow_scroll_boss=True)
            if not plan.get('should_drain') or not plan.get('steps'):
                self._drain_checked.add(ck)
                continue
            steps=list(plan['steps'])
            if plan.get('use_scroll'):
                if sim.scroll_and_resolve(t,steps[0],wait_days_if_needed=False):
                    self.events.append((sim.s.day,t,steps[0],'early_scroll_drain'))
                    if len(steps)>1:
                        self.drain_orders[t]=steps[1:]
                    return True
            else:
                if sim.move_and_resolve(t,steps[0],wait_days_if_needed=False):
                    self.events.append((sim.s.day,t,steps[0],'early_drain'))
                    if len(steps)>1:
                        self.drain_orders[t]=steps[1:]
                    return True
            self._drain_checked.add(ck)
        return False

    def _fast_dijkstra(self, sources, w_fn, goals=None):
        nb = self.nb
        port = self.port
        dist = {s: 0.0 for s in sources}
        prev = {s: None for s in sources}
        pq = [(0.0, s) for s in sources]
        heapq.heapify(pq)
        rem_g = set(goals) if goals is not None else None
        while pq:
            d, u = heapq.heappop(pq)
            if d != dist[u]:
                continue
            if rem_g is not None and u in rem_g:
                rem_g.discard(u)
                if not rem_g:
                    break
            for v in nb[u]:
                w = w_fn(u, v, False)
                if w is None:
                    continue
                nd = d + w
                if nd < dist.get(v, inf):
                    dist[v] = nd
                    prev[v] = (u, False)
                    heapq.heappush(pq, (nd, v))
            if u in port:
                v = port[u]
                w = w_fn(u, v, True)
                if w is not None:
                    nd = d + w
                    if nd < dist.get(v, inf):
                        dist[v] = nd
                        prev[v] = (u, True)
                        heapq.heappush(pq, (nd, v))
        return dist, prev

    def _trace(self, prev, dst):
        out = []
        u = dst
        while prev.get(u) is not None:
            p, tele = prev[u]
            out.append((p, u, tele))
            u = p
        out.reverse()
        return out

    def _run_surgical_s2(self):
        """Map-agnostic S2 deadline + sticky deep-corridor + neg-EV-avoiding CampDispatch (336..339)."""
        sim, mm = self.sim, self.mm
        recovery = mm.d.season['daily_action_recovery']
        ap_cap = mm.d.season['max_action_storage']
        daily = mm.d.level_row(sim.s.level)['daily_food']
        deadline = mm.s2_end
        on_route_sup = (self.design in (36, 37))
        keep_sup_chain = (self.design == 36)
        occ_s2_mult = (1.0, 1.0, 0.75, 1.0)[self.design - 36]
        hug_interior = (self.design in (36, 39))
        neg_avoid = self._neg_ev_avoid()
        committed = {}
        deep_owner = {}
        while sim.s.day <= deadline and (self.camps - self.occ):
            cold = [t for t in self.teams if not sim.team_has_wm(t)]
            if not cold:
                break
            if (not on_route_sup) or keep_sup_chain:
                spent_sup = False
                for t in cold:
                    if sim.team_has_supply(t):
                        v = self._supply_chain(t, None)
                        if v is not None and self._act(t, [(self.pos(t), v, False)])[0]:
                            spent_sup = True
                            break
                if spent_sup:
                    continue
            day = sim.s.day
            cliff = mm.s1_end if day <= mm.s1_end else mm.s2_end
            s2_days_left = max(1, mm.s2_end - day + 1)
            remaining = self.camps - self.occ
            deep_owner = {c: t for c, t in deep_owner.items() if c in remaining and t in cold}
            raw_offers = []
            for t in cold:
                if on_route_sup and not sim.team_has_supply(t):
                    adj_sup = [v for v in self.nb[self.pos(t)] if v in self.supply and v not in self.occ]
                    if adj_sup and sim.move_and_resolve(t, adj_sup[0], wait_days_if_needed=False):
                        self._record(t, adj_sup[0], 'on_route_sup')
                        raw_offers = None
                        break
                entry = self._paver_entry(t)
                for u in self.supply.keys() - self.occ:
                    if on_route_sup and not sim.team_has_supply(t):
                        entry[u] = 28.0 if keep_sup_chain else 0.8
                    else:
                        entry[u] = inf
                for u in self.camps - self.occ:
                    entry[u] = 1.0
                if day > mm.s1_end and occ_s2_mult != 1.0:
                    for u in self.occ:
                        entry[u] = self.walk * occ_s2_mult
                for u in list(entry):
                    if u not in self.occ and u not in (self.camps | self.wm.keys() | self.supply.keys() | self.high):
                        base_c = 2.2 + max(0.0, mm.post_cost[u] - mm.base_exp[u] / self.bucket) + 0.035 * mm.post_cost[u]
                        if hug_interior and mm.d.tiles[u].type == 201 and mm.ev_ratio[u] > self.bucket:
                            interior = sum(mm.ev_ratio[v] > self.bucket and v not in self.occ for v in self.nb[u])
                            base_c += max(0, interior - 3) * 1.6
                        if u in neg_avoid:
                            base_c += 28.0
                        entry[u] = base_c
                def w_fn(a, b, is_port):
                    if is_port:
                        return 0.04
                    c = entry.get(b, inf)
                    return c if isfinite(c) else None
                costs, prev = self._fast_dijkstra([self.pos(t)], w_fn, goals=remaining)
                for target in remaining:
                    if target not in costs:
                        continue
                    path = self._trace(prev, target)
                    weight = costs[target]
                    fresh = [b for _, b, hop in path if not hop and b not in self.occ]
                    food = sum(mm.post_cost[v] for v in fresh) + self.walk * sum(not hop and b in self.occ for _, b, hop in path)
                    ap = sum(int(mm.d.occupy_action_cost(mm.d.tiles[v]).get('value') or 0) for v in fresh)
                    ap_days = max(0, ceil((ap - sim.team_ap_avail(t)) / recovery))
                    days = max(ap_days, ceil((food - sim.s.food) / daily))
                    near = min((self._dist(target).get(u, 999) for u in remaining if u != target), default=0)
                    merit_road = any(v in self.nb[u] for u in self.high - self.occ for v in fresh)
                    refill_road = (not sim.s.teleport_scrolls) and any(
                        v in self.nb[u] for u in self.refill - self.occ if not self.open(u) for v in fresh)
                    raw_offers.append((days, ap_days, food, weight, near, merit_road, refill_road, t, target, path))
            if raw_offers is None:
                continue
            if len(cold) >= 2 and len(remaining) >= 2 and day >= mm.s1_end and not deep_owner:
                min_by_camp = {}
                for days, ap_days, food, weight, _, _, _, t, tgt, _ in raw_offers:
                    cand = (ap_days, food, weight, t)
                    if tgt not in min_by_camp or cand < min_by_camp[tgt]:
                        min_by_camp[tgt] = cand
                if min_by_camp:
                    far_c, far_info = max(min_by_camp.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                    if far_info[0] >= max(2, s2_days_left - 2):
                        deep_owner[far_c] = far_info[3]
            offers = []
            for days, ap_days, food, weight, near, merit_road, refill_road, t, target, path in raw_offers:
                ap_now = sim.team_ap_avail(t)
                ap_overflow = -48.0 if ap_now > ap_cap - recovery else (-1.2 * ap_now)
                my_deep = next((c for c, owner in deep_owner.items() if owner == t), None)
                is_deep_pair = (my_deep == target)
                is_waypoint = False
                if my_deep is not None and target != my_deep:
                    d_dir = self._dist(self.pos(t)).get(my_deep, 999)
                    d_via = self._dist(self.pos(t)).get(target, 999) + self._dist(target).get(my_deep, 999)
                    if d_via <= d_dir + 8:
                        is_waypoint = True
                other_deep = (target in deep_owner and deep_owner[target] != t)
                active_deep = is_deep_pair or is_waypoint
                if active_deep and day <= mm.s1_end:
                    far_ap = next((r[1] for r in raw_offers if r[7] == t and r[8] == my_deep), 0)
                    has_s1 = any(r[0] + day <= mm.s1_end and r[7] == t for r in raw_offers)
                    if has_s1 and far_ap < s2_days_left:
                        active_deep = False
                priority = (
                    days * 44.0 + 0.055 * food + 0.50 * weight + near * 2.5
                    - 14.0 * merit_road - 32.0 * refill_road
                    - 17.0 * (committed.get(t) == target)
                    + 45.0 * any(h != t and v == target for h, v in committed.items())
                    + ap_overflow - (180.0 if active_deep else 0.0)
                    - (35.0 if is_waypoint and active_deep else 0.0)
                    + (140.0 if other_deep else 0.0)
                )
                late = False if (active_deep or day > mm.s1_end) else (days + day > cliff)
                offers.append((late, priority, t, target, path))
            offers.sort(key=lambda x: x[:4])
            if not offers:
                break
            changed = False
            chosen = set()
            for late, _, t, u, path in offers:
                if t in chosen:
                    continue
                chosen.add(t)
                if self._act(t, path)[0]:
                    committed[t] = u
                    changed = True
                    break
            if changed:
                continue
            if sim.s.day >= deadline:
                break
            sim.end_day()
        res = _Macro(sim, self.variant, drain_aware=True).run()
        res['milestones'] = self.events + res['milestones']
        return res

    def _run_steiner_s2(self):
        """Map-agnostic Steiner-branch AP-balanced 0-S3-camp dispatch (348..355)."""
        sim, mm = self.sim, self.mm
        recovery = mm.d.season['daily_action_recovery']
        ap_cap = mm.d.season['max_action_storage']
        daily = mm.d.level_row(sim.s.level)['daily_food']
        deadline = mm.s2_end
        neg_avoid = self._neg_ev_avoid()
        sub = self.design - 48
        on_route_sup = (sub % 4) in (0, 1, 2)
        allow_unfreeze = (sub >= 2)
        occ_w_scale = (0.55, 0.75, 0.60, 0.85)[sub % 4]
        non_st_pen = (14.0, 16.0, 14.0, 12.0)[sub % 4]
        s1_weight = 0.15 if (sub % 2 == 0) else 0.05

        def build_steiner_forest(remaining):
            occ = self.occ
            blocked = (self.high | self.wm.keys() | self.supply.keys()) - occ
            tree = set(occ)
            owner_camp = {}
            rem = set(remaining)
            parent_camp = {}
            camp_ap = {}
            camp_entry = {}
            camp_nodes = {}
            while rem:
                def w_fn(u, v, is_port):
                    if v in blocked and v not in rem:
                        return None
                    if is_port or v in tree:
                        return 0.01
                    loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / self.bucket)
                    pen = 22.0 if v in neg_avoid else 0.0
                    return 1.0 + 0.0025 * mm.post_cost[v] + 0.004 * loss + pen
                dist, prev = self._fast_dijkstra(tree, w_fn, goals=rem)
                best_c = min(rem, key=lambda c: (dist.get(c, inf), c))
                if not isfinite(dist.get(best_c, inf)):
                    break
                path = self._trace(prev, best_c)
                attach = path[0][0] if path else best_c
                new_nodes = [v for _, v, tele in path if not tele and v not in tree]
                ap_cost = sum(int(mm.d.occupy_action_cost(mm.d.tiles[v]).get('value') or 1) for v in new_nodes)
                par = owner_camp.get(attach)
                parent_camp[best_c] = par
                camp_ap[best_c] = ap_cost
                camp_nodes[best_c] = set(new_nodes)
                if par is None:
                    camp_entry[best_c] = attach
                else:
                    r = par
                    while parent_camp.get(r) is not None:
                        r = parent_camp[r]
                    camp_entry[best_c] = camp_entry[r]
                for v in new_nodes:
                    tree.add(v)
                    owner_camp[v] = best_c
                rem.remove(best_c)
            children = {c: [] for c in camp_ap}
            roots = []
            for c, par in parent_camp.items():
                if par is None:
                    roots.append(c)
                else:
                    children[par].append(c)
            branches = []
            for r in sorted(roots):
                seq = []
                def dfs(u):
                    seq.append(u)
                    for ch in sorted(children[u], key=lambda x: (camp_ap[x], x)):
                        dfs(ch)
                dfs(r)
                tot_ap = sum(max(0, camp_ap[c] - 1) for c in seq) + 1
                branches.append({
                    'root': r, 'entry': camp_entry[r], 'camps': seq, 'ap': tot_ap,
                    'nodes': set().union(*(camp_nodes[c] for c in seq)),
                })
            return branches, camp_ap, parent_camp, tree - occ

        def order_branch_internal(b, from_pos, camp_ap, parent_camp):
            cs = list(b['camps'])
            if len(cs) <= 2 or len(cs) > 6:
                return cs
            best = None
            for perm in itertools.permutations(cs):
                d_tot = self._dist(from_pos).get(perm[0], 50)
                for a, nxt in zip(perm, perm[1:]):
                    d_tot += self._dist(a).get(nxt, 50)
                dep_pen = 0
                seen = set()
                for x in perm:
                    par = parent_camp.get(x)
                    if par is not None and par in cs and par not in seen:
                        dep_pen += 8
                    seen.add(x)
                s1_pen = sum(i * camp_ap[x] * s1_weight for i, x in enumerate(perm))
                sc = d_tot + dep_pen + s1_pen
                if best is None or sc < best[0]:
                    best = (sc, list(perm))
            return best[1] if best is not None else cs

        def assign_branches(cold, branches, camp_ap, parent_camp):
            days_left = max(0, mm.s2_end - sim.s.day)
            cap_ap = {t: sim.team_ap_avail(t) + days_left * recovery for t in cold}
            k_cnt = len(cold)
            b_list = list(branches)
            max_b = 8 if k_cnt <= 2 else 6
            while len(b_list) > max_b:
                b_list.sort(key=lambda b: b['ap'])
                b0 = b_list.pop(0)
                best_j = min(range(len(b_list)), key=lambda j: self._dist(b0['root']).get(b_list[j]['root'], 999))
                bj = b_list[best_j]
                bj['camps'] = bj['camps'] + b0['camps']
                bj['ap'] += b0['ap']
                bj['nodes'] = bj['nodes'] | b0['nodes']
            b_cnt = len(b_list)
            best_score = (inf, inf, inf)
            best_q = {t: [] for t in cold}
            if k_cnt ** b_cnt > 512:
                # Greedy AP-balanced assignment when branch count is large (prevents exponential blowup)
                cur_ap = {t: 0 for t in cold}
                by_t = {t: [] for t in cold}
                for b in sorted(b_list, key=lambda x: -x['ap']):
                    best_t = min(cold, key=lambda t: (max(0, cur_ap[t] + b['ap'] - cap_ap[t]), cur_ap[t] - cap_ap[t], self._dist(self.pos(t)).get(b['entry'], 60)))
                    by_t[best_t].append(b)
                    cur_ap[best_t] += b['ap']
                tot_cost = 0.0
                for t in cold:
                    cur = self.pos(t)
                    seq = []
                    for b in by_t[t]:
                        ord_c = order_branch_internal(b, cur, camp_ap, parent_camp)
                        tot_cost += min(self._dist(cur).get(b['entry'], 60), self._dist(cur).get(ord_c[0], 60)) * self.walk
                        seq.extend(ord_c)
                        cur = ord_c[-1]
                    best_q[t] = seq
                overshoot = sum(max(0, cur_ap[t] - cap_ap[t]) for t in cold)
                max_over = max(0, max(cur_ap[t] - cap_ap[t] for t in cold))
                return best_q, (overshoot, max_over, tot_cost)
            for assign in itertools.product(range(k_cnt), repeat=b_cnt):
                cur_ap = [0] * k_cnt
                for bi, ti in enumerate(assign):
                    cur_ap[ti] += b_list[bi]['ap']
                overshoot = sum(max(0, cur_ap[ti] - cap_ap[cold[ti]]) for ti in range(k_cnt))
                max_over = max(0, max(cur_ap[ti] - cap_ap[cold[ti]] for ti in range(k_cnt)))
                if (overshoot, max_over) > (best_score[0], best_score[1]):
                    continue
                tot_cost = 0.0
                tq = {}
                for ti, t in enumerate(cold):
                    my_bs = [b_list[bi] for bi in range(b_cnt) if assign[bi] == ti]
                    if not my_bs:
                        tq[t] = []
                        continue
                    perms = list(itertools.permutations(range(len(my_bs)))) if len(my_bs) <= 5 else [tuple(range(len(my_bs)))]
                    best_b = None
                    for bp in perms:
                        cur = self.pos(t)
                        seq = []
                        c_otm = 0.0
                        for idx_b in bp:
                            b = my_bs[idx_b]
                            ord_c = order_branch_internal(b, cur, camp_ap, parent_camp)
                            d_tr = min(self._dist(cur).get(b['entry'], 60), self._dist(cur).get(ord_c[0], 60))
                            c_otm += d_tr * self.walk
                            seq.extend(ord_c)
                            cur = ord_c[-1]
                        if best_b is None or c_otm < best_b[0]:
                            best_b = (c_otm, seq)
                    tq[t] = best_b[1]
                    tot_cost += best_b[0]
                sc = (overshoot, max_over, tot_cost)
                if sc < best_score:
                    best_score = sc
                    best_q = tq
            return best_q, best_score

        team_q = {}
        camp_ap = {}
        steiner_nodes = set()
        plan_cold = None
        cur_path = {t: [] for t in self.teams}
        need_3rd = False
        while sim.s.day <= deadline and (self.camps - self.occ):
            cold = tuple(t for t in self.teams if not sim.team_has_wm(t))
            if not cold:
                break
            remaining = self.camps - self.occ
            if plan_cold != cold:
                branches, camp_ap, parent_camp, steiner_nodes = build_steiner_forest(remaining)
                team_q, assign_sc = assign_branches(list(cold), branches, camp_ap, parent_camp)
                plan_cold = cold
                cur_path = {t: [] for t in self.teams}
                need_3rd = assign_sc[0] > 0
            else:
                for t in cold:
                    while team_q.get(t) and team_q[t][0] in self.occ:
                        team_q[t].pop(0)
                        cur_path[t] = []
            if allow_unfreeze and len(cold) < len(self.teams) and (any(self.drain_orders.values()) or need_3rd):
                if sim.s.food > daily * 0.45 and self._step_early_drain(allow_otm=200 if need_3rd else 0, force_start=need_3rd):
                    continue
            if not on_route_sup:
                spent_sup = False
                for t in cold:
                    if sim.team_has_supply(t):
                        v = self._supply_chain(t, None)
                        if v is not None and self._act(t, [(self.pos(t), v, False)])[0]:
                            spent_sup = True
                            break
                if spent_sup:
                    continue
            idle_t = [t for t in cold if not team_q.get(t)]
            if idle_t:
                days_left = max(0, mm.s2_end - sim.s.day)
                for bt in cold:
                    if len(team_q.get(bt, [])) >= 2:
                        rem_ap_bt = sum(max(0, camp_ap.get(c, 12) - 1) for c in team_q[bt])
                        if rem_ap_bt > sim.team_ap_avail(bt) + days_left * recovery:
                            team_q[idle_t[0]].append(team_q[bt].pop())
                            cur_path[idle_t[0]] = []
                            break
            days_left = max(0, mm.s2_end - sim.s.day)
            cand_teams = [t for t in cold if team_q.get(t)]
            if not cand_teams:
                break
            def team_priority(t):
                ap_now = sim.team_ap_avail(t)
                if ap_now <= 0:
                    return (3, 0, 0, t)
                overflow_risk = 0 if ap_now > ap_cap - recovery else 1
                rem_ap = sum(max(0, camp_ap.get(c, 12) - 1) for c in team_q[t])
                slack = (ap_now + days_left * recovery) - rem_ap
                s1_boost = -5 if (sim.s.day <= mm.s1_end and camp_ap.get(team_q[t][0], 99) <= ap_now + (mm.s1_end - sim.s.day) * recovery) else 0
                return (overflow_risk, slack + s1_boost, -ap_now, t)
            cand_teams.sort(key=team_priority)
            acted = False
            blocked_base = (self.high | self.wm.keys()) - self.occ
            if not on_route_sup:
                blocked_base |= (self.supply.keys() - self.occ)
            for t in cand_teams:
                if sim.team_ap_avail(t) <= 0:
                    continue
                if on_route_sup and not sim.team_has_supply(t):
                    adj_sup = [v for v in self.nb[self.pos(t)] if v in self.supply and v not in self.occ]
                    if adj_sup and sim.move_and_resolve(t, adj_sup[0], wait_days_if_needed=False):
                        self._record(t, adj_sup[0], 'on_route_sup')
                        cur_path[t] = []
                        acted = True
                        break
                target = team_q[t][0]
                if not cur_path[t]:
                    occ_w = self.walk * occ_w_scale
                    has_sup = sim.team_has_supply(t)
                    blocked = blocked_base | ((self.supply.keys() - self.occ) if has_sup else set())
                    def w_pave(u, v, is_port):
                        if v in blocked and v != target:
                            return None
                        if is_port:
                            return 0.04
                        if v in self.occ:
                            return occ_w
                        if v == target or v in self.camps:
                            return 0.2
                        if v in self.supply:
                            return 0.5
                        loss = max(0.0, mm.post_cost[v] - mm.base_exp[v] / self.bucket)
                        pen = 35.0 if v in neg_avoid else 0.0
                        if v in steiner_nodes:
                            return 1.2 + 0.01 * mm.post_cost[v] + pen
                        return non_st_pen + 0.04 * mm.post_cost[v] + 0.4 * loss + pen
                    _, prev = self._fast_dijkstra([self.pos(t)], w_pave, goals={target})
                    cur_path[t] = self._trace(prev, target)
                if cur_path[t]:
                    done, n = self._act(t, cur_path[t])
                    if done:
                        cur_path[t] = cur_path[t][n:]
                        acted = True
                        break
            if acted:
                continue
            if sim.s.day >= deadline:
                break
            sim.end_day()
        res = _Macro(sim, self.variant, drain_aware=True).run()
        res['milestones'] = self.events + res['milestones']
        return res

    def run(self):
        if self.steiner_s2:
            return self._run_steiner_s2()
        if self.surgical_s2:
            return self._run_surgical_s2()
        sim=self.sim
        mm=self.mm
        recovery=mm.d.season['daily_action_recovery']
        daily=mm.d.level_row(sim.s.level)['daily_food']
        committed={}
        p1_mode=(self.design-24)//4 if self.early_unfreeze else -1
        # p1_mode 0 (324..327): DP-adaptive deadline (s2_end if drain-carrier else s1_end) + critical-slack S2 blitz
        # p1_mode 1 (328..331): aggressive S2 blitz + early unfreeze (allow_otm=320, start D>=s1_end-2)
        # p1_mode 2 (332..335): s1_end camp sprint -> drain-aware _Macro handoff (ideal when C1 is primary sweeper!)
        drain_start_day=(mm.s1_end-1,mm.s1_end-2,mm.s1_end)[p1_mode%3] if self.early_unfreeze else 999
        drain_max_otm=(240,320,200)[p1_mode%3] if self.early_unfreeze else 0
        # Map-agnostic L6-adjacent scroll bosses (opening one lets a frozen carrier scroll & drain at 0 loss!)
        l6_scroll_bosses={
            u for u in self.refill
            if any(mm.d.tiles[nb].type==201 and mm.d.tiles[nb].level==6 for nb in self.nb[u])
        }
        # Check once via exact DP from Carrier #1's LIVE position whether C1 is a drain-carrier vs primary sweeper
        c1_is_drain_carrier=False
        if self.early_unfreeze:
            warm0=[t for t in self.teams if sim.team_has_wm(t)]
            taken_wt=[w for w,_ in mm.wm_towers if w in self.occ]
            if len(warm0)==1 and len(taken_wt)==1:
                from solver.macro.wm_planner import solve_wm_scroll_dp
                r0=sim.team_wm_remaining(warm0[0])
                p0=self.pos(warm0[0])
                dp0=solve_wm_scroll_dp(mm,pre_wt=taken_wt[0],init_scrolls=sim.s.teleport_scrolls,
                                       init_rem_charges=r0,start_pos_c1=p0)
                c1_dr=sum(int(st['charges']) for st in dp0['carrier1_plan'] if st['action']=='DRAIN')
                c1_su=sum(1 for st in dp0['carrier1_plan'] if st['action']!='DRAIN')
                c1_is_drain_carrier=(c1_dr>=max(3,r0-2) or c1_su<=2)
        if self.early_unfreeze:
            if p1_mode==2:
                deadline=mm.s1_end
            elif p1_mode==0:
                deadline=mm.s2_end if c1_is_drain_carrier else mm.s1_end
            else:
                deadline=mm.s2_end
        elif self.design>=12:
            deadline=mm.s1_end if self.design%4<2 else mm.s2_end
        else:
            deadline=mm.s1_end if self.design%4<2 else mm.s2_end
        while sim.s.day<=deadline and self.camps-self.occ:
            cold=[t for t in self.teams if not sim.team_has_wm(t)]
            if not cold:
                break
            if self.early_unfreeze and sim.s.day>mm.s1_end and len(cold)<len(self.teams) and p1_mode==1 and sim.s.food>daily*0.35:
                if self._step_early_drain(allow_otm=drain_max_otm,force_start=True):
                    continue
            elif self.early_unfreeze and any(self.drain_orders.values()) and sim.s.food>daily*0.35:
                if self._step_early_drain(allow_otm=drain_max_otm,force_start=False):
                    continue
            if self.protect_supply:
                spent_sup=False
                for t in cold:
                    if sim.team_has_supply(t):
                        v=self._supply_chain(t,None)
                        if v is not None and self._act(t,[(self.pos(t),v,False)])[0]:
                            spent_sup=True
                            break
                if spent_sup:
                    continue
            cliff=mm.s1_end if sim.s.day<=mm.s1_end else mm.s2_end
            remaining=self.camps-self.occ
            # If Carrier #1 is a DP-confirmed drain-carrier with a scroll, open nearby L6 scroll-boss gate
            # so a passing camp paver opens it and Carrier #1 unfreezes at 0 OTM / 0 WM loss!
            extra_gates=set()
            if (self.early_unfreeze and c1_is_drain_carrier and len(cold)<len(self.teams)
                    and sim.s.teleport_scrolls>=1 and sim.s.day>=mm.s1_end-2):
                for sb in l6_scroll_bosses-self.occ:
                    if not self.open(sb):
                        if any(self._dist(self.pos(t)).get(sb,999)<=12 for t in cold):
                            for nb in self.nb[sb]:
                                if nb not in self.occ and nb not in self.high|self.wm.keys()|self.supply.keys():
                                    extra_gates.add((sb,nb))
                                    break
            # Critical-slack S2 reservation: once past s1_end (or 1 day before in aggressive mode),
            # assign the closest uncommitted team to the deepest remaining camp branch so long
            # 30-40 hex corridors start immediately and finish before s2_end (0 S3 camps!).
            in_s2_blitz=self.early_unfreeze and cliff==mm.s2_end and (
                sim.s.day>mm.s1_end or (p1_mode==1 and sim.s.day>=mm.s1_end)
            )
            s2_days_left=max(1,mm.s2_end-sim.s.day+1)
            raw_offers=[]
            for t in cold:
                entry=self._paver_entry(t)
                for u in self.supply.keys()-self.occ:
                    if self.early_unfreeze:
                        entry[u]=float('inf') if len(remaining)>=2 else 45.
                    else:
                        entry[u]=(float('inf') if self.design%4<2 else 45.) if self.protect_supply else 2.
                for u in self.camps-self.occ:
                    entry[u]=1.
                for u in list(entry):
                    if u not in self.occ and u not in self.camps|self.wm.keys()|self.supply.keys()|self.high:
                        entry[u]=2.2+max(0,mm.post_cost[u]-mm.base_exp[u]/self.bucket)+.035*mm.post_cost[u]
                def fee(a,b,_):
                    cost=.04 if mm.portals.get(a)==b else entry[b]
                    return cost if isfinite(cost) else None
                costs,paths=nx.single_source_dijkstra(self.network,self.pos(t),weight=fee)
                for target in remaining:
                    if target not in paths:
                        continue
                    way=paths[target]
                    path=[(a,b,mm.portals.get(a)==b) for a,b in zip(way,way[1:])]
                    weight=costs[target]
                    fresh=[b for _,b,hop in path if not hop and b not in self.occ]
                    food=sum(mm.post_cost[v] for v in fresh)+self.walk*sum(not hop and b in self.occ for _,b,hop in path)
                    ap=sum(mm.d.occupy_action_cost(mm.d.tiles[v]).get('value') or 0 for v in fresh)
                    days=max(0,ceil((ap-sim.team_ap_avail(t))/recovery),ceil((food-sim.s.food)/daily))
                    ap_days=max(0,ceil((ap-sim.team_ap_avail(t))/recovery))
                    near=min((self._dist(target).get(u,999) for u in remaining if u!=target),default=0)
                    merit_road=any(v in self.nb[u] for u in self.high-self.occ for v in fresh)
                    want_refill=(not sim.s.teleport_scrolls) or (self.early_unfreeze and c1_is_drain_carrier and len(cold)<len(self.teams))
                    refill_road=self.protect_supply and want_refill and any(
                        v in self.nb[u] for u in self.refill-self.occ if not self.open(u) for v in fresh)
                    overlap=sum(max(0.,mm.supply_save[v]-40.) for v in fresh) if sim.team_has_supply(t) else 0
                    raw_offers.append((days,ap_days,food,weight,near,merit_road,refill_road,overlap,t,target,path))
                for sb,gate in extra_gates:
                    if gate not in paths:
                        continue
                    way=paths[gate]
                    path=[(a,b,mm.portals.get(a)==b) for a,b in zip(way,way[1:])]
                    fresh=[b for _,b,hop in path if not hop and b not in self.occ]
                    if len(fresh)>11:
                        continue
                    food=sum(mm.post_cost[v] for v in fresh)+self.walk*sum(not hop and b in self.occ for _,b,hop in path)
                    ap=sum(mm.d.occupy_action_cost(mm.d.tiles[v]).get('value') or 0 for v in fresh)
                    days=max(0,ceil((ap-sim.team_ap_avail(t))/recovery),ceil((food-sim.s.food)/daily))
                    raw_offers.append((days,0,food,costs[gate],0,0,0,0,t,gate,path))
            # Pick ONE critical deep camp (longest min-AP distance across cold teams) during S2 blitz,
            # while balancing AP across teams so all 3 teams advance in parallel each day!
            reserved_pair=None
            if in_s2_blitz and len(cold)>=2 and len(remaining)>=2:
                by_camp={}
                for row in raw_offers:
                    tgt=row[9]
                    if tgt not in remaining:
                        continue
                    cand=(row[1],row[2],row[8])  # (ap_days, food, team)
                    if tgt not in by_camp or cand<by_camp[tgt]:
                        by_camp[tgt]=cand
                if by_camp:
                    far_camp,far_info=max(by_camp.items(),key=lambda kv:(kv[1][0],kv[1][1]))
                    if far_info[0]>=max(2,s2_days_left-2):
                        reserved_pair=(far_info[2],far_camp)
            offers=[]
            for days,ap_days,food,weight,near,merit_road,refill_road,overlap,t,target,path in raw_offers:
                ap_bal=-12.*sim.team_ap_avail(t) if self.early_unfreeze else 0.
                if target not in remaining:
                    offers.append((False,days*44.+.055*food+.45*weight-110.+ap_bal,t,target,path))
                    continue
                is_res=(reserved_pair==(t,target))
                other_res=(reserved_pair is not None and reserved_pair[1]==target and reserved_pair[0]!=t)
                priority=(days*44.+.055*food+.50*weight+near*2.5-14*merit_road-32*refill_road-.24*overlap
                          -17*(committed.get(t)==target)+40*any(h!=t and v==target for h,v in committed.items())
                          +ap_bal-(90. if is_res else 0.)+(120. if other_res else 0.))
                offers.append((False if is_res else (days+sim.s.day>cliff),priority,t,target,path))
            offers.sort(key=lambda x:x[:4])
            if not offers or (offers[0][0] and cliff==deadline and not self.early_unfreeze):
                break
            changed=False
            chosen=set()
            for late,_,t,u,path in offers:
                if t in chosen or (late!=offers[0][0] and not self.early_unfreeze):
                    continue
                chosen.add(t)
                if self._act(t,path)[0]:
                    committed[t]=u
                    changed=True
                    break
            if changed:
                continue
            # A waiting paver can share the unneeded balance with a carrier.
            # Under P1 early unfreeze, use surplus end-of-day food to drain Carrier #1 early!
            if self.early_unfreeze:
                if self._step_early_drain(allow_otm=drain_max_otm,force_start=(sim.s.day>=drain_start_day)):
                    continue
            self._schedule_merit()
            if sim.s.food>daily*(.20,.42,.62)[(self.design//4)%3]:
                if any(self._harvest(t) for t in self.teams if t not in cold):
                    continue
            if sim.s.day>=deadline:
                break
            sim.end_day()
        res=_Macro(sim,self.variant,drain_aware=self.drain_aware).run()
        res['milestones']=self.events+res['milestones']
        return res
