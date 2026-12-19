"""Enumerate tower handoffs and price supply inventories on live boss itineraries."""
from itertools import product
import networkx as nx
from solver.sweep.global_milp import macro_inventory, portfolio_estimate
from solver.macro.rethread import _landmarks, rethread


def supply_handoffs(source,ledger,limit):
    mm=source.mm
    setup=_landmarks(source,False,True)
    base,old,_,_=setup
    towers=set(dict(mm.supply_towers))-base.s.occupied_tiles
    merit=set(dict(mm.wm_towers))
    special=set(mm.bosses)|set(mm.trainings)|set(mm.camps)|set(mm.badges)|merit|towers
    locations={t.team_id:t.tile_id for t in base.s.teams}
    g=mm.G.copy()
    g.add_edges_from(mm.portal_pairs)
    core={t:[x for x in a if x[1] not in towers and
             (not x[3] or x[2] or x[1] in special)] for t,a in old.items()}
    choices=[]
    for u in sorted(towers):
        dist=nx.single_source_shortest_path_length(g,u)
        options=[]
        for t,a in core.items():
            for j in range(len(a)+1):
                previous=a[j-1] if j else None
                next_=a[j] if j<len(a) else None
                if next_ is None:
                    continue
                v=previous[1] if previous else locations[t]
                w=next_[1]
                separation=nx.shortest_path_length(g,v,w)
                detour=dist[v]+dist[w]-separation
                future=a[j:j+8]
                discounts=sum(mm.supply_save[x[1]] for x in future)
                discounts+=(8-len(future))*max(mm.supply_save.values())*.63
                merit_chain=(previous and previous[2]) or next_[2]
                charge=(mm.max_normal_wm/mm.marginal_ev_cutoff if merit_chain else 0.)
                rank=(previous[0]+next_[0])/2 if previous else next_[0]-1
                value=discounts-8*detour-charge-3*dist[w]
                options.append((value,t,rank,u))
        options.sort(reverse=True)
        retained=[]
        for opt in options:
            if all(opt[1]!=other[1] or abs(opt[2]-other[2])>14 for other in retained):
                retained.append(opt)
                if len(retained)>=9:
                    break
        if retained:
            choices.append(retained)
    if not choices:
        return source,{}
    specs=sorted(product(*choices),key=lambda combo:-sum(q[0] for q in combo))
    best=None
    for j,spec in enumerate(specs[:limit]):
        plan={t:list(a) for t,a in core.items()}
        for _,t,rank,u in spec:
            plan[t].append((rank,u,False,False))
            plan[t].sort()
        candidate=rethread(source,21,plan=plan,verbose=False,setup=setup)
        missing=set(mm.wm_super_targets)-candidate.s.occupied_tiles
        estimate=portfolio_estimate(candidate,ledger)-sum(mm.wm_bonus[v] for v in missing)
        rank=macro_inventory(candidate)["sweep_eligible"],estimate
        if best is None or rank>best[0]:
            best=rank,candidate,j
            print("SUPPLY HANDOFF",j,candidate.s.day,candidate.wm_gained,candidate.camp_food_gained,
                  candidate.supply_saved,candidate.total_otm,round(estimate,1),len(missing),flush=True)
    return best[1],{"evaluations":min(limit,len(specs)),"candidate":best[2]}


def _late_station(base,plan,station):
    from solver.macro.footprint import _trace
    from solver.sweep.shortcuts import _capture
    from math import isfinite
    mm=base.mm
    work=[(t,k) for t,k in plan if k is not station]
    if not isfinite(_trace(base,work)):
        return
    sim=base.clone()
    for t,k in work:
        if k.kind=='portal':
            ok=sim.fixed_teleport(t,mm.portals[k.tile])
        else:
            ok=_capture(sim,t,k.tile,flight=k.kind=='flight')
        if not ok or station.tile in sim.s.occupied_tiles:
            return
    crews=sorted((sim.occ_portal_plan(h.tile_id,station.tile)[0],h.team_id) for h in sim.s.teams
                 if not sim.team_has_wm(h.team_id) and not sim.team_has_supply(h.team_id))
    for _,t in crews[:2]:
        trial=sim.clone()
        if _capture(trial,t,station.tile):
            yield trial


def supply_excursions(source,designs,*,only_tower=None):
    """Insert an out-and-back supply tour while preserving the generated strategic itinerary."""
    from solver.macro.calendar import _itineraries
    from solver.macro.dispatch import replay_prefix
    from solver.sweep.shortcuts import _capture
    from solver.macro.wings import WingMacro
    base,_,cut,_=_landmarks(source,False,True)
    mm=base.mm
    by_team=_itineraries(source,base,cut+1)
    plan=sorted(((t,k) for t,group in by_team.items() for k in group),key=lambda x:x[1].index)
    towers=dict(mm.supply_towers)
    seen=set()
    for i,(t,station) in enumerate(plan):
        if station.tile not in towers or not station.first or (only_tower is not None and station.tile!=only_tower):
            continue
        initial=replay_prefix(source,source.lines[:station.index+1])
        if initial.team_has_wm(t):
            continue
        future={k.tile for _,k in plan[i+1:] if k.first}
        essential=set(mm.wm_super_targets)|set(mm.camps)|towers.keys()|dict(mm.wm_towers).keys()
        for h,group in by_team.items():
            charged=base.team_wm_remaining(h)
            for job in group:
                if charged and job.index>station.index:
                    essential.add(job.tile)
                debit=int(job.kind!='portal' or bool(base.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
                charged=max(0,charged-debit)+dict(mm.wm_towers).get(job.tile,0)*job.first
        next_job=next((k.tile for h,k in plan[i+1:] if h==t),None)
        for design in designs:
            sim=initial.clone()
            driver=WingMacro(sim,design)
            budget=min(towers[station.tile],(4,7,towers[station.tile])[design%3])
            start=len(sim.s.occupied_tiles)
            idle=0
            progressed=set()
            latest=initial
            while len(sim.s.occupied_tiles)-start<budget and sim.team_has_supply(t) and idle<=2:
                key=(driver.pos(t),len(sim.s.occupied_tiles),sim.s.teleport_scrolls,sim.s.team(t).buff_remaining('兵粮'),sim.s.day)
                if key in progressed:
                    break
                progressed.add(key)
                room=budget-(len(sim.s.occupied_tiles)-start)
                force=design>=3 and driver.crossings==0 and len(sim.s.occupied_tiles)==start
                if driver._discount(t,excluded=essential if design>=3 else future,anchor=next_job,
                                    horizon=room,cross_zone=force,origin_zone=mm.mg.component_of[station.tile] if force else None):
                    if len(sim.s.occupied_tiles)>len(latest.s.occupied_tiles):
                        latest=sim.clone()
                    idle=0
                    continue
                if sim.s.day>=mm.season_days:
                    break
                sim.end_day()
                idle+=1
            sim=latest
            captured=len(sim.s.occupied_tiles)-start
            if not captured:
                continue
            for h,k in plan[i+1:]:
                if k.kind=='portal':
                    ok=sim.fixed_teleport(h,mm.portals[k.tile])
                elif k.tile in sim.s.occupied_tiles:
                    continue
                else:
                    ok=_capture(sim,h,k.tile,flight=k.kind=='flight')
                if not ok:
                    break
            else:
                sig=(frozenset(sim.s.occupied_tiles),sim.s.day,sim.total_otm,sim.supply_saved)
                if sig not in seen:
                    seen.add(sig)
                    yield sim,dict(design=design,captures=captured,zone_changes=driver.crossings)
        # A tower that was a leaf of the original paving need not be activated
        # until the far wing has an exposed landing or an occupied portal road.
        if only_tower is None and 5 in designs:
            from solver.macro.dispatch import optimize_flights
            for delayed in _late_station(base,plan,station):
                options=[delayed]
                if not delayed.s.teleport_scrolls:
                    saved=optimize_flights(delayed,tail_price=0.,min_scrolls=1)
                    if saved.s.teleport_scrolls:
                        options.append(saved)
                for start in options:
                    for alt,stats in supply_excursions(start,[5],only_tower=station.tile):
                        yield alt,dict(stats,deferred_station=True,scrolls_before_tour=start.s.teleport_scrolls)
