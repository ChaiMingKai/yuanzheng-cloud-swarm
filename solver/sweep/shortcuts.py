"""Build physical shortcuts on the busiest roads of a generated badge opening."""
from dataclasses import dataclass
from math import inf

import networkx as nx

from solver.macro.dispatch import _day_two, _events, _roads
from solver.sweep.global_milp import macro_inventory
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


@dataclass
class Leg:
    index: int
    origin: int
    target: int
    owned: frozenset
    gates: set
    distance: float
    holder: bool


def _capture(sim, actor, tile, portal=False, flight=False):
    if flight and sim.s.teleport_scrolls and sim.scroll_and_resolve(actor,tile):
        return True
    mm=sim.mm
    owned=sim.s.occupied_tiles
    gates=({mm.portals[tile]} & owned) if portal else owned.intersection(mm.G[tile])
    if not gates:
        return False
    src=sim.s.team(actor).tile_id
    if src not in gates:
        rate=sim.eng._bagua_move_occ if sim.eng.has_bagua(sim.s) else sim.eng._move_occupied
        tariff=.03+int(sim.team_has_wm(actor))*mm.max_normal_wm/mm.marginal_ev_cutoff
        _,parent=_roads(mm,owned,gates,rate,tariff)
        if src not in parent:
            return False
        while src in parent:
            v=parent[src]
            if mm.portals.get(src)==v and not sim.fixed_teleport(actor,src):
                return False
            src=v
    return sim.fixed_teleport(actor,mm.portals[tile]) if portal else sim.move_and_resolve(actor,tile)


def shortcut_openings(source,meta,limit):
    mm=source.mm
    base=_day_two(source)
    events=_events(source,base)
    flights={int(p.split()[2]) for p in source.lines if p.startswith("SCROLL_TELEPORT ")}
    occupied=set(base.s.occupied_tiles)
    pos={t.team_id:t.tile_id for t in base.s.teams}
    stocks={t.team_id:base.team_wm_remaining(t.team_id) for t in base.s.teams}
    stations=dict(mm.wm_towers)
    legs=[]
    for i,e in enumerate(events):
        u,t=e.tile,e.actor
        old=pos[t]
        if u not in flights:
            gates=({mm.portals[u]} & occupied) if e.portal else occupied.intersection(mm.G[u])
            road=e.roads[-1 if stocks[t] else 0][0].get(old)
            if road is not None and road[1]>=3*base.eng._move_occupied:
                legs.append(Leg(i,old,u,frozenset(occupied),gates,road[1],bool(stocks[t])))
        stocks[t]=max(0,stocks[t]-1)+stations.get(u,0)
        occupied.add(u)
        pos[t]=u
    if not legs:
        return []
    network=mm.G.copy()
    network.add_edges_from(mm.portal_pairs)
    stop=set(mm.badge_set)|set(mm.wm_super_targets)|stations.keys()|dict(mm.supply_towers).keys()|mm.portals.keys()
    extra_food={u:mm.pre_tax[u]+max(0,mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff) for u in mm.G}
    step=base.eng._move_occupied
    proposed={}
    for leg in sorted(legs,key=lambda x:-x.distance)[:14]:
        for price in (.2,.55,1.1):
            def weight(a,b,_):
                if mm.portals.get(a)==b:
                    if b not in leg.owned:
                        return None
                    return .03+leg.holder*mm.max_normal_wm/mm.marginal_ev_cutoff
                if b in leg.owned:
                    return step
                if b in stop:
                    return None
                return 1.+price*max(2.,extra_food[b]-(32. if b in mm.camps else 0.))
            distances,paths=nx.single_source_dijkstra(network,leg.origin,weight=weight)
            gates=leg.gates if events[leg.index].portal else mm.G[leg.target]
            dest=min(gates,key=lambda u:distances.get(u,inf))
            if dest not in paths:
                continue
            bridge=tuple(u for u in paths[dest] if u not in leg.owned)
            if not bridge or len(bridge)>9:
                continue
            # Price every later paid transfer against the same new road. One
            # paved shortcut can serve multiple holders and both directions.
            gain=0.
            for later in legs:
                if later.index<leg.index:
                    continue
                roads=later.owned.union(bridge)
                tariff=.03+later.holder*mm.max_normal_wm/mm.marginal_ev_cutoff
                gates=later.gates if events[later.index].portal else roads.intersection(mm.G[later.target])
                quote,_=_roads(mm,roads,gates,step,tariff)
                if later.origin in quote:
                    gain+=max(0.,later.distance-quote[later.origin][1])
            score=gain-sum(extra_food[u] for u in bridge if u not in source.s.occupied_tiles)
            key=leg.index,bridge
            proposed[key]=max(score,proposed.get(key,-inf))
    options=[]
    signatures=set()
    for (deadline,bridge),_ in sorted(proposed.items(),key=lambda x:-x[1])[:max(4,2*limit)]:
        for lead in (0,8):
            sim=base.clone()
            pending=set(bridge)
            for i,e in enumerate(events):
                if i>=deadline-lead:
                    while pending:
                        bids=[]
                        for v in pending:
                            gates=set(mm.G[v]) & sim.s.occupied_tiles
                            if not gates:
                                continue
                            quote,_=_roads(mm,sim.s.occupied_tiles,gates,step,.03)
                            for h in sim.s.teams:
                                if sim.team_has_wm(h.team_id) or h.tile_id not in quote:
                                    continue
                                cost=quote[h.tile_id][1]
                                if i<deadline and cost>step:
                                    continue
                                bids.append((cost+step*int(not sim.team_ap_avail(h.team_id)),h.team_id,v))
                        if not bids:
                            break
                        _,who,v=min(bids)
                        if not _capture(sim,who,v):
                            break
                        pending.remove(v)
                if e.tile not in sim.s.occupied_tiles and not _capture(sim,e.actor,e.tile,e.portal,e.tile in flights):
                    break
                pending.difference_update(sim.s.occupied_tiles)
                if sim.eng.has_bagua(sim.s):
                    break
            if pending or not sim.eng.has_bagua(sim.s) or sim.s.day>mm.s1_end+1:
                continue
            sig=tuple(sim.lines)
            if sig in signatures:
                continue
            signatures.add(sig)
            tax=_compute_exact_prebagua_tax(mm,sim.lines)
            value=(macro_inventory(sim)["wm_ceiling"]+mm.marginal_ev_cutoff*(sim.camp_food_gained-tax-sim.total_otm)
                   +42*sim.s.teleport_scrolls-5*sim.s.day)
            info=dict(meta,variant=f"{meta['variant']}_shortcut{len(options)}",pre_tax_exact=tax,
                      bagua_day=sim.bagua_day,otm_at_bagua=sim.total_otm,shortcut_cells=len(bridge))
            options.append((value,sim,info))
    return [(s,m) for _,s,m in sorted(options,key=lambda x:-x[0])[:limit]]
