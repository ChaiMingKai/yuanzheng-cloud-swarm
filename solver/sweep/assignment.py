"""Three-team minimum-cost path cover of the generated occupation-event DAG.

Each selected arc sends the team that completed its tail to its head. An
event has exactly one predecessor and at most one successor. Since arcs run
forward in time, the assignment is a cover by paths from the live team
positions. Scroll inventory is constrained at each refill boundary. The
sealed engine independently prices and schedules the extracted solution.
"""
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from solver.macro.dispatch import _day_two, _events


def assignment(source, flavor=0, seconds=10.):
    base = _day_two(source)
    mm = base.mm
    events = _events(source,base)
    teams = list(base.s.teams)
    k,n = len(teams),len(events)
    if not n:
        return source
    origins = [t.tile_id for t in teams]+[e.tile for e in events]
    team_last = {t.team_id:i for i,t in enumerate(teams)}
    wm = {t.team_id:base.team_wm_remaining(t.team_id) for t in teams}
    supply = {t.team_id:t.buff_remaining("兵粮") for t in teams}
    wt,st = dict(mm.wm_towers),dict(mm.supply_towers)
    fixed_in = {}
    fixed_out = {}
    active = []
    for j,e in enumerate(events):
        t = e.actor
        active.append((wm[t],supply[t]))
        if wm[t] or supply[t]:
            i = team_last[t]
            fixed_in[j] = i
            fixed_out[i] = j
        wm[t] = max(0,wm[t]-1)+wt.get(e.tile,0)
        supply[t] = max(0,supply[t]-1)+st.get(e.tile,0)
        team_last[t] = k+j
    if flavor>=16:
        for last in team_last.values():
            fixed_out[last]=-1

    arcs = []
    objective = []
    incoming = [[] for _ in events]
    outgoing = [[] for _ in origins]
    flights = []
    rho = mm.marginal_ev_cutoff
    debit = int(bool(base.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    best_supply = max(mm.supply_save.values())
    # A convex idle price spreads ordinary work across the three paths. Buff
    # chains can legitimately idle for long periods while approaches are built.
    idle_price = (0., .018, .07, .18)[flavor % 4]
    flight_price = (7.,58.,110.,185.)[(flavor//4) % 4]
    def add(i,j,mode,cost):
        num = len(arcs)
        arcs.append((i,j,mode))
        objective.append(cost)
        incoming[j].append(num)
        outgoing[i].append(num)
        if mode==2:
            flights.append((j,num))

    refills = set(mm.scroll_bosses)
    for j,e in enumerate(events):
        for i in ([fixed_in[j]] if j in fixed_in else range(k+j)):
            if i in fixed_out and fixed_out[i]!=j:
                continue
            w,s = active[j]
            span = j+k-i if i>=k else j
            idle = 0 if j in fixed_in else idle_price*max(0,span-7)**2
            best = None
            for mode,(road,_) in enumerate(e.roads):
                leg = road.get(origins[i])
                if leg is None:
                    continue
                _,paid,hops = leg
                hops *= debit
                cost = paid+e.base_move+idle
                cost += min(w,hops)*(mm.max_normal_wm/rho)+min(s,hops)*best_supply
                if best is None or cost<best[0]:
                    best = cost,mode
            if best is not None:
                add(i,j,best[1],best[0])
            if not e.portal and (best is None or best[0]>idle+flight_price):
                add(i,j,2,idle+flight_price)
    rows,cols,values,low,high = [],[],[],[],[]
    def row(indices,lb,ub):
        r = len(low)
        rows.extend([r]*len(indices))
        cols.extend(indices)
        values.extend([1.]*len(indices))
        low.append(lb)
        high.append(ub)
    for a in incoming:
        row(a,1.,1.)
    for a in outgoing:
        if a:
            row(a,0.,1.)
    stock = base.s.teleport_scrolls
    cap = mm.d.movement_rules["teleport_scroll"]["max_per_season"]
    checkpoints = [j for j,e in enumerate(events) if e.tile in refills]
    for idx,last in enumerate(checkpoints+[n-1]):
        row([a for j,a in flights if j<=last],0.,stock+idx)
        for z,start in enumerate(checkpoints[:idx]):
            row([a for j,a in flights if start<j<=last],0.,cap+idx-z-1)
    if flavor>=16:
        row([a for _,a in flights],0.,stock+len(checkpoints)-source.s.teleport_scrolls)
    A = coo_matrix((values,(rows,cols)),shape=(len(low),len(arcs))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
        fit = milp(np.array(objective),integrality=np.ones(len(arcs),dtype=np.uint8),
                   bounds=Bounds(0,1),constraints=LinearConstraint(A,low,high),
                   options={"threads":1,"time_limit":float(seconds),"mip_rel_gap":.001})
    if fit.x is None:
        print("ASSIGN MODEL",int(fit.status),"no incumbent",flush=True)
        return source
    selected = {arcs[a][1]:arcs[a] for a in np.flatnonzero(fit.x>.5)}
    if len(selected)!=n:
        return source
    owner = {i:t.team_id for i,t in enumerate(teams)}
    sim = base.clone()
    for j,e in enumerate(events):
        i,_,mode = selected[j]
        t = owner[k+j] = owner[i]
        if mode==2:
            ok = sim.scroll_and_resolve(t,e.tile)
        else:
            at = sim.s.team(t).tile_id
            parent = e.roads[mode][1]
            while at in parent:
                nxt = parent[at]
                if mm.portals.get(at)==nxt and not sim.fixed_teleport(t,at):
                    print("ASSIGN REPLAY blocked portal",j,n,flush=True)
                    return source
                at = nxt
            ok = sim.fixed_teleport(t,mm.portals[e.tile]) if e.portal else sim.move_and_resolve(t,e.tile)
        if not ok:
            print("ASSIGN REPLAY blocked event",j,n,mode,sim.s.day,flush=True)
            return source
    if sim.s.occupied_tiles!=source.s.occupied_tiles:
        raise ValueError("Assignment changed the event set")
    print("ASSIGN MODEL",int(fit.status),"arcs",len(arcs),"day",sim.s.day,
          "otm",source.total_otm,sim.total_otm,"stock",sim.s.teleport_scrolls,flush=True)
    return sim
