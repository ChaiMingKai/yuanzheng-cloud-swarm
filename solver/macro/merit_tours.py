"""Price two merit tours on the forecast road network, then rebuild their paving."""
from functools import lru_cache
import heapq
from math import inf

from solver.macro.dispatch import _roads
from solver.macro.rethread import _landmarks, rethread
from solver.macro.wm_planner import solve_wm_scroll_dp, terminal_drain_food


def _neg_ev_avoid_tiles(mm):
    cached = getattr(mm, "_neg_ev_avoid_cache", None)
    if cached is not None:
        return cached
    from solver.macro.wings import net_positive_high_tiles
    nph = net_positive_high_tiles(mm)
    lam = mm.marginal_ev_cutoff
    cached = {m for m in mm.merchants if m not in nph} | {
        u for u in mm.G if mm.d.tiles[u].type == 203 and mm.ev_ratio[u] < lam - 1e-6
    }
    setattr(mm, "_neg_ev_avoid_cache", cached)
    return cached


def evaluate_pre_wt_candidates(mm,*,init_scrolls=1,pre_tax_by_wt=None):
    """Evaluate all candidate `pre_wt` WM towers via exact drain-aware WM+Scroll DP."""
    return solve_wm_scroll_dp(mm,pre_wt=None,init_scrolls=init_scrolls,pre_tax_by_wt=pre_tax_by_wt)


def drain_residual_wm(source,*,max_charges=10,prefer_max=True):
    """Drain all remaining carrier WM charges to `rem_wm == 0` on optimal fresh L6/L5/battle chains."""
    mm = source.mm
    occ0 = source.s.occupied_tiles
    if (set(mm.wm_super_targets) - occ0) or (set(dict(mm.wm_towers)) - occ0) or (set(mm.camps) - occ0):
        return None
    tot0 = sum(source.team_wm_remaining(t.team_id) for t in source.s.teams)
    if tot0 == 0:
        return source
    if tot0 > max_charges:
        return None

    sim = source.clone()
    rho = mm.marginal_ev_cutoff
    walk = sim.eng._bagua_move_occ
    arrive = sim.eng._bagua_move_unocc
    neg_avoid = _neg_ev_avoid_tiles(mm)
    excl_base = set(mm.wm_super_targets) | set(dict(mm.wm_towers)) | set(dict(mm.supply_towers)) | set(mm.camps) | neg_avoid

    for _ in range(max_charges + 2):
        crews = [t.team_id for t in sim.s.teams if sim.team_wm_remaining(t.team_id) > 0]
        if not crews:
            return sim
        crews.sort(key=lambda tid: -sim.team_wm_remaining(tid))
        t = crews[0]
        n = sim.team_wm_remaining(t)
        occ = sim.s.occupied_tiles
        pos = sim.s.team(t).tile_id

        fresh = {u for u in mm.G if u not in occ and mm.wm_bonus[u] > 0 and u not in excl_base}
        if not fresh:
            fresh = {u for u in mm.G if u not in occ and mm.wm_bonus[u] > 0}
        if not fresh:
            return None

        occ_dist = {pos: 0}
        pq = [(0, pos)]
        while pq:
            du, u = heapq.heappop(pq)
            if du != occ_dist[u]:
                continue
            nd = du + walk
            for v in mm.G[u]:
                if v in occ and nd < occ_dist.get(v, 10**9):
                    occ_dist[v] = nd
                    heapq.heappush(pq, (nd, v))

        peak = {u for u in fresh if mm.wm_bonus[u] >= mm.max_normal_wm}
        if prefer_max and any(occ_dist.keys() & mm.G[u].keys() for u in peak):
            fresh = peak
        val = {u: mm.wm_bonus[u] / rho - max(0.0, mm.post_cost[u] - mm.base_exp[u] / rho) for u in fresh}

        def best_chain(start_u, depth):
            beam = [(val[start_u], start_u, (start_u,))]
            best = (val[start_u], (start_u,))
            for _ in range(depth - 1):
                nxt = []
                for sc, loc, path in beam:
                    for v in mm.G[loc]:
                        if v in fresh and v not in path:
                            nxt.append((sc + val[v], v, path + (v,)))
                if not nxt:
                    break
                nxt.sort(reverse=True)
                beam = []
                per_end = {}
                for item in nxt:
                    v = item[1]
                    if per_end.get(v, 0) < 3:
                        per_end[v] = per_end.get(v, 0) + 1
                        beam.append(item)
                        if len(beam) >= 36:
                            break
                if beam and (len(beam[0][2]), beam[0][0]) > (len(best[1]), best[0]):
                    best = (beam[0][0], beam[0][2])
            return best

        frontier = [u for u in fresh if any(nb in occ for nb in mm.G[u])]
        if not frontier:
            return None
        cands = []
        for u in frontier:
            d_otm = min((occ_dist.get(nb, 10**9) for nb in mm.G[u]), default=10**9)
            cands.append((val[u] - min(d_otm, 200) * 0.25, d_otm, u))
        cands.sort(reverse=True)
        eval_set = {u for _, _, u in cands[:24]}
        l6_front = sorted(
            frontier,
            key=lambda u: (-mm.wm_bonus[u], -sum(1 for nb in mm.G[u] if nb in fresh and mm.wm_bonus[nb] == mm.wm_bonus[u]), u),
        )
        eval_set.update(l6_front[:10])

        best_choice = None
        scroll_shadow = 55.0
        for u in sorted(eval_set):
            ch_val, path = best_chain(u, n)
            full_bonus = 200.0 * len(path)
            d_otm = min((occ_dist.get(nb, 10**9) for nb in mm.G[u]), default=10**9)
            if d_otm < 10**8:
                sc_walk = full_bonus + ch_val - d_otm
                if best_choice is None or sc_walk > best_choice[0]:
                    best_choice = (sc_walk, path, False)
            if sim.s.teleport_scrolls >= 1 and d_otm < 10**8:
                sc_fly = full_bonus + ch_val + arrive - scroll_shadow
                if best_choice is None or sc_fly > best_choice[0]:
                    best_choice = (sc_fly, path, True)
        if best_choice is None:
            return None
        _, path, use_scroll = best_choice
        for i, u in enumerate(path):
            if sim.s.day >= mm.season_days - 2:
                return None
            ok = (
                sim.scroll_and_resolve(t, u, wait_days_if_needed=True)
                if (i == 0 and use_scroll)
                else sim.move_and_resolve(t, u, wait_days_if_needed=True)
            )
            if not ok:
                return None
    return sim if sum(sim.team_wm_remaining(t.team_id) for t in sim.s.teams) == 0 else None


def redeem_residual_merit(source):
    """Allocate a completed macro's remaining charges to optimal connected fresh battles before the sweep."""
    drained = drain_residual_wm(source, max_charges=10)
    if drained is not None and drained.wm_gained > source.wm_gained:
        return drained
    return None


def merit_tours(source,design,*,setup=None,harvest=False):
    mm=source.mm
    base,jobs,cut,pre_tiles=_landmarks(source,False,True) if setup is None else setup
    targets=tuple(sorted(set(mm.wm_super_targets)-base.s.occupied_tiles))
    if not targets or len(targets)>12:
        return None
    wt=dict(mm.wm_towers)
    items=[]
    for t,seq in jobs.items():
        if base.team_has_wm(t):
            items.append((t,base.s.team(t).tile_id,base.team_wm_remaining(t),cut))
        for idx,u,_,_ in seq:
            if u in wt:
                items.append((t,u,wt[u],idx))
    if not items or len(set(x[0] for x in items))!=len(items):
        return None
    origins=tuple(x[1] for x in items)
    forecast=set(source.s.occupied_tiles)|base.s.occupied_tiles|set(targets)
    open_at={u:cut for u in base.s.occupied_tiles}
    for i,line in enumerate(source.lines[cut+1:],cut+1):
        p=line.split()
        if len(p)>=3 and p[0] in ("OCCUPY","TRAIN","TRADE","TELEPORT"):
            open_at.setdefault(int(p[2]),i)
    gates={u:forecast.intersection(mm.G[u]) for u in targets}
    gate_time={u:min((open_at.get(v,len(source.lines)) for v in gates[u]),default=len(source.lines)) for u in targets}
    step=base.eng._bagua_move_occ
    debit=int(bool(base.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    options={}
    for u in targets:
        for v in origins+targets:
            if u==v:
                continue
            # Do not march through an unclaimed super. Each leg starts at the
            # preceding real capture endpoint, which is safely on the road.
            paved=forecast-set(targets)|{v}
            available=gates[u]&paved
            choices={}
            for tariff in ((.03,160.) if debit else (.03,)):
                road,_=_roads(mm,paved,available,step,tariff)
                if v in road:
                    _,food,hops=road[v]
                    choices[food,hops*debit]=0
            options[v,u]=list(choices)
    refunds=set(mm.scroll_bosses)
    cap=base.d.movement_rules["teleport_scroll"]["max_per_season"]
    rho=mm.marginal_ev_cutoff
    length=max(1,len(source.lines)-cut)
    drain_aware=design>=12
    wing_mode=1 if design>=14 else None
    eff_design=(design-14 if design>=14 else design-12) if drain_aware else design
    # The shadow cost of delaying access varies between designs. All designs
    # share the same DP, constraints, and sealed physical evaluation.
    delay=(0.,25.,60.,120.)[eff_design%4]
    tail=(0.,45.,120.)[(eff_design//4)%3]
    gatespeed={u:max(0,gate_time[u]-cut)/length for u in targets}
    for i,u in enumerate(origins):
        gatespeed[u]=max(0,items[i][3]-cut)/length
    rents={u:max((mm.wm_bonus[v] for v in mm.G[u] if v not in forecast),default=0) for u in origins+targets}
    _mt_term_cache={}
    def _term_one(p,c,sc=0):
        k=(p,c,sc)
        res=_mt_term_cache.get(k)
        if res is None:
            f_dp, s_dp = terminal_drain_food(mm,p,c,scrolls_left=sc,occupied=forecast)
            if sc == 0 and c > 0 and rents.get(p, 0) < mm.max_normal_wm - 3:
                # Penalize ending with leftover WM charges at a dead-end with no adjacent L5/L6!
                local_floor = c * (mm.max_normal_wm - rents.get(p, 0)) * 0.65 / rho
                f_dp = max(f_dp, local_floor)
            res = (f_dp, s_dp)
            _mt_term_cache[k]=res
        return res
    def _terminal_cost(pos,remaining,bank):
        if not drain_aware:
            return tail*int(bank==0)+sum(min(3,c)*(mm.max_normal_wm-rents.get(p,0))*.5/rho
                                         for c,p in zip(remaining,pos))
        # Exact 0-stranded-charge terminal drain across all carriers, optionally allocating spare scrolls to SCROLL_L6!
        n_c = len(pos)
        if bank <= 0 or n_c == 0:
            return tail*int(bank==0)+sum(_term_one(p,c,0)[0] for c,p in zip(remaining,pos))
        if n_c == 1:
            c0, s0 = _term_one(pos[0], remaining[0], bank)
            return c0 + tail * int(bank - s0 == 0)
        best_tc = inf
        for s0 in range(bank + 1):
            c0, u0 = _term_one(pos[0], remaining[0], s0)
            rem_b = bank - u0
            c1, u1 = _term_one(pos[1], remaining[1], rem_b)
            rest_c = sum(_term_one(pos[k], remaining[k], 0)[0] for k in range(2, n_c))
            tc = c0 + c1 + rest_c + tail * int(rem_b - u1 == 0)
            if tc < best_tc:
                best_tc = tc
        return best_tc
    @lru_cache(None)
    def plan(mask,pos,remaining,bank):
        if not mask:
            return _terminal_cost(pos,remaining,bank),()
        best=inf,()
        for t,v in enumerate(pos):
            for j,u in enumerate(targets):
                if not mask>>j&1:
                    continue
                modes=[(f+base.eng._bagua_move_unocc,h,False) for f,h in options[v,u]]
                if bank:
                    modes.append((0,0,True))
                for food,hops,fly in modes:
                    if remaining[t]<=hops:
                        continue
                    pp=pos[:t]+(u,)+pos[t+1:]
                    cc=remaining[:t]+(remaining[t]-1-hops,)+remaining[t+1:]
                    bb=min(cap,bank-int(fly)+int(u in refunds))
                    rest,seq=plan(mask^(1<<j),pp,cc,bb)
                    charge=hops*mm.max_normal_wm/rho
                    timing=delay*max(0,gatespeed[u]-gatespeed[v])
                    value=rest+food+charge+timing
                    if value<best[0]:
                        best=value,((t,u,fly),)+seq
        return best
    price,order=plan((1<<len(targets))-1,origins,tuple(x[2] for x in items),base.s.teleport_scrolls)
    plan.cache_clear()
    if len(order)!=len(targets):
        return None
    jobs={t:[x for x in jobs[t] if x[1] not in targets] for t in jobs}
    expected={}
    for i,(crew,_,_,activation) in enumerate(items):
        chosen=[(j,u,fly) for j,(h,u,fly) in enumerate(order) if h==i]
        if not chosen:
            continue
        before=[a for a in jobs[crew] if a[0]<=activation]
        after=[a for a in jobs[crew] if a[0]>activation]
        tour=[]
        for j,u,fly in chosen:
            index=max(activation+1,cut+int(.72*length*(j+1)/len(order)),gate_time[u]) if design%2 else activation+j+1
            tour.append((index,u,True,False))
            expected[u]=fly
        jobs[crew]=before+tour+after
    sim=rethread(source,21,setup=(base,jobs,cut,pre_tiles),verbose=False,harvest=harvest,
                 flight_schedule=expected if eff_design<8 else None,wing=wing_mode)
    if drain_aware:
        drained = drain_residual_wm(sim, max_charges=10)
        if drained is not None:
            sim = drained
    taken_pre_wt=next((w for w,_ in mm.wm_towers if w in base.s.occupied_tiles),None)
    dp_ref=solve_wm_scroll_dp(mm,pre_wt=None,init_scrolls=base.s.teleport_scrolls) if drain_aware else None
    stats={"design":design,"drain_aware":drain_aware,"forecast_food_equivalent":round(price,2),
           "super_targets":len(order),"scheduled_flights":sum(expected.values()),"macro_otm":sim.total_otm}
    if dp_ref is not None:
        stats["pre_wt_used"]=taken_pre_wt
        stats["dp_best_pre_wt"]=dp_ref["best_pre_wt"]
        stats["dp_min_loss_exp"]=dp_ref["min_loss_exp"]
        stats["dp_by_pre_wt_loss"]={w:v["min_loss_exp"] for w,v in dp_ref["by_pre_wt"].items()}
    return sim,stats
