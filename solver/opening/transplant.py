"""Transport a generated post-Bagua plan across alternative blind openings."""
from itertools import permutations
from solver.macro.rethread import _landmarks, rethread


def _rebind(source,opening,jobs,mapping,cut,pretiles):
    """Reassign tower acquisitions and super tours against the new inventory."""
    from solver.macro.merit_tours import merit_tours
    mm=opening.mm
    owned=opening.s.occupied_tiles
    towers=dict(mm.wm_towers)
    supers=set(mm.wm_super_targets)
    strategic=set(mm.camps)|dict(mm.supply_towers).keys()
    routes={h:[x for x in jobs[t] if x[1] not in owned and x[1] not in supers and
               x[1] not in towers and (not x[2] or x[1] in strategic)] for t,h in mapping.items()}
    cold={t for t in routes if not opening.team_has_wm(t)}
    assigned=set()
    needed=(strategic-owned)-{x[1] for group in routes.values() for x in group}
    # Tower activation is inserted before its newly assigned carrier tour.
    # Additional camp and supply jobs account for different pre-Bagua branches.
    for u in sorted(towers.keys()-owned)+sorted(needed):
        candidates=[]
        pool=(cold-assigned if u in towers else cold) or set(routes)
        for t in sorted(pool):
            prev=cut
            pos=opening.s.team(t).tile_id
            for j in range(len(routes[t])+1):
                nex=routes[t][j] if j<len(routes[t]) else None
                du=mm.bfs_dist(pos,use_tp=True).get(u,len(mm.G))
                detour=du
                if nex is not None:
                    v=nex[1]
                    detour+=mm.bfs_dist(u,use_tp=True).get(v,len(mm.G))-mm.bfs_dist(pos,use_tp=True).get(v,len(mm.G))
                ix=(prev+nex[0])/2 if nex else prev+1
                early=(ix-cut)/max(1,len(source.lines)-cut)
                score=detour+.4*du+early*(12 if u in towers else 17 if u in mm.camps else 1)
                candidates.append((score,t,j,ix))
                if nex:
                    prev,pos=nex[:2]
        _,t,j,ix=min(candidates)
        routes[t].insert(j,(ix,u,False,False))
        if u in towers:
            assigned.add(t)
    setup=(opening,routes,cut,pretiles)
    fit=merit_tours(source,2,setup=setup,harvest=True)
    return fit[0] if fit else None


def transplant(source,opening,*,flexible=False):
    mm=source.mm
    base,jobs,cut,pretiles=_landmarks(source,False,True)
    oldids=[t.team_id for t in base.s.teams]
    ids=[t.team_id for t in opening.s.teams]
    def distance(pair):
        t,h=pair
        start=base.s.team(t)
        alt=opening.s.team(h)
        d=mm.bfs_dist(start.tile_id,use_tp=True).get(alt.tile_id,len(mm.G))
        return (abs(base.team_wm_remaining(t)-opening.team_wm_remaining(h))*95+
                abs(start.buff_remaining("兵粮")-alt.buff_remaining("兵粮"))*35+d*7)
    mapping=min((dict(zip(oldids,p)) for p in permutations(ids)),key=lambda m:sum(map(distance,m.items())))
    towers=set(dict(mm.wm_towers))
    pending=(towers|set(mm.camps)|set(mm.wm_super_targets)|dict(mm.supply_towers).keys())-opening.s.occupied_tiles
    planned={u for seq in jobs.values() for _,u,_,_ in seq}
    mismatched=any(base.team_has_wm(t)!=opening.team_has_wm(h) for t,h in mapping.items())
    if pending-planned or mismatched:
        if flexible:
            from solver.sweep.global_milp import macro_inventory
            fit=_rebind(source,opening,jobs,mapping,cut,pretiles)
            if fit is not None and macro_inventory(fit)["sweep_eligible"]:
                return fit
        from solver.macro.logistics import run_macro
        sim=opening.clone()
        run_macro(sim,variant=22 if flexible else 8)
        return sim
    if flexible:
        return rethread(source,21,setup=(opening,{mapping[t]:a for t,a in jobs.items()},cut,pretiles),verbose=False)
    return splice_itinerary(source,opening,actors=mapping,cut=cut)


def splice_itinerary(source, opening,*,actors=None,cut=None):
    """Retain explicit portal hops and price the surviving scroll flights afresh."""
    mm=source.mm
    if actors is None or cut is None:
        base,_,cut,_=_landmarks(source,False,True)
        ids=[t.team_id for t in base.s.teams]
        first={}
        for line in source.lines[cut+1:]:
            p=line.split()
            if len(p)>=3 and p[0] in ('OCCUPY','TRADE','TRAIN','TELEPORT'):
                u=int(p[2])
                first.setdefault(int(p[1][1:]),mm.portals[u] if p[0]=='TELEPORT' else u)
        def price(t,h):
            a,b=base.s.team(t),opening.s.team(h)
            next_job=first.get(t,a.tile_id)
            d=mm.bfs_dist(b.tile_id,use_tp=True)
            return (abs(a.buff_remaining('战勋')-b.buff_remaining('战勋'))*90+
                    abs(a.buff_remaining('兵粮')-b.buff_remaining('兵粮'))*40+
                    4*d.get(next_job,len(mm.G))+2*d.get(a.tile_id,len(mm.G)))
        mapping=min(permutations(ids),key=lambda order:sum(price(t,h) for t,h in zip(ids,order)))
        actors=dict(zip(ids,mapping))
    sim=opening.clone()
    expected_flight=None
    for line in source.lines[cut+1:]:
        p=line.split()
        if len(p)<3:
            continue
        if p[0] not in ("SCROLL_TELEPORT","OCCUPY","TRADE","TRAIN","TELEPORT"):
            continue
        t,u=actors[int(p[1][1:])],int(p[2])
        if p[0]=="SCROLL_TELEPORT":
            expected_flight=u
            continue
        if p[0]=="TELEPORT":
            if sim.s.team(t).tile_id!=u and not sim.fixed_teleport(t,mm.portals[u]):
                return None
            continue
        if u in sim.s.occupied_tiles:
            expected_flight=None
            continue
        if expected_flight==u and sim.s.teleport_scrolls:
            ok=sim.scroll_and_resolve(t,u)
        else:
            ok=sim.move_and_resolve(t,u)
        expected_flight=None
        if not ok and sim.s.day<mm.season_days:
            ok=sim.execute_occ_portal_capture(t,u,wait_days_if_needed=True)
            if not ok and sim.s.teleport_scrolls:
                ok=sim.scroll_and_resolve(t,u)
        if not ok:
            return None
    return sim
