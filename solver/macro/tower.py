"""Insert a merit tower into a generated low-travel opening during construction."""
import networkx as nx
from solver.macro.dispatch import replay_prefix
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


def tower_openings(source,meta,limit):
    mm=source.mm
    if any(u in source.s.occupied_tiles for u,_ in mm.wm_towers):
        return []
    d2=source.lines.index("END_DAY")
    barriers=set(mm.bosses)|set(mm.trainings)|set(dict(mm.supply_towers))|set(dict(mm.wm_towers))
    graph=mm.G.copy()
    graph.add_edges_from(mm.portal_pairs)
    stations={u:nx.single_source_shortest_path_length(graph,u) for u,_ in mm.wm_towers}
    events=[]
    owned={mm.start_tile}
    for i,line in enumerate(source.lines):
        p=line.split()
        if len(p)<3 or p[0] not in ("TELEPORT","OCCUPY","TRADE","TRAIN"):
            continue
        u=int(p[2])
        if u not in owned:
            owned.add(u)
            if i>d2:
                events.append((i,int(p[1][1:]),u,p[0]=="TELEPORT"))
    if not events:
        return []
    reference=source.s.occupied_tiles
    rho=mm.marginal_ev_cutoff
    ranked=[]
    for j,(line,t,at,_) in enumerate(events):
        pending=[e for e in events[j+1:] if e[2] in mm.badge_bosses]
        if not pending:
            break
        for tower,d in stations.items():
            near=min(d[e[2]] for e in pending)
            score=d[at]+.25*near-.04*j-2*sum(e[1]==t for e in pending)
            ranked.append((score,j,t,tower))
    chosen=[]
    for _,j,t,u in sorted(ranked):
        if all(t!=ot or u!=ou or abs(i-j)>5 for i,ot,ou in chosen):
            chosen.append((j,t,u))
            if len(chosen)>=limit:
                break
    options={}
    for j,holder,tower in chosen:
        base=replay_prefix(source,source.lines[:events[j][0]+1])
        old=base.s.occupied_tiles
        if any(tower==v or v not in barriers for v in graph[base.s.team(holder).tile_id]):
            def weight(u,v,_):
                if mm.portals.get(u)==v:
                    return .1
                if v in old:
                    return base.eng._move_occupied
                if v in barriers and v!=tower:
                    return None
                if v in reference:
                    return 7.
                return mm.pre_tax[v]+max(0.,mm.post_cost[v]-mm.base_exp[v]/rho)+5.
            try:
                walk=nx.dijkstra_path(graph,base.s.team(holder).tile_id,tower,weight=weight)
            except nx.NetworkXNoPath:
                continue
        else:
            continue
        for a,b in zip(walk,walk[1:]):
            if mm.portals.get(a)==b:
                if not base.fixed_teleport(holder,a):
                    break
            elif b not in base.s.occupied_tiles and not base.move_and_resolve(holder,b):
                break
        if tower not in base.s.occupied_tiles:
            continue
        for f in range(3):
            sim=base.clone()
            for k,(_,orig,u,portal) in enumerate(events[j+1:],j+1):
                if u in sim.s.occupied_tiles:
                    continue
                wm=sim.team_wm_remaining(holder)
                remaining=sum(e[2] in mm.badge_bosses and e[2] not in sim.s.occupied_tiles for e in events[k:])
                offers=[]
                for team in sim.s.teams:
                    t=team.team_id
                    target=mm.portals[u] if portal else u
                    if portal:
                        cost,_=sim.occ_path_cost(team.tile_id,target)
                        methods=[(False,cost,1)]
                    else:
                        ok,cost,ops=sim.can_afford_occ_portal_now(t,target)
                        methods=[(False,cost,sum(op=="TP" for op,_ in ops))] if ops is not None else []
                        if sim.s.teleport_scrolls and sim.s.occupied_tiles.intersection(mm.G[target]):
                            methods.append((True,(105.,210.,360.)[f],0))
                    for fly,c,hops in methods:
                        if c>=10**8:
                            continue
                        price=c+(0 if t==orig else (15,30,5)[f])
                        if sim.team_ap_avail(t)==0:
                            price+=30.
                        if t==holder and wm:
                            price+=hops*mm.max_normal_wm/rho
                            if u in mm.badge_bosses and wm>hops:
                                price-=(mm.wm_bonus[u]-mm.max_normal_wm)/rho
                            elif not portal:
                                price+=(mm.max_normal_wm-min(mm.max_normal_wm,mm.wm_bonus[u]))/rho
                                if wm-hops<=remaining+3:
                                    price+=60.
                        offers.append((price,t,fly))
                progressed=False
                for _,t,fly in sorted(offers):
                    if portal:
                        ok=sim.fixed_teleport(t,mm.portals[u])
                    elif fly:
                        ok=sim.scroll_and_resolve(t,u)
                    else:
                        ok=sim.execute_occ_portal_capture(t,u,wait_days_if_needed=True)
                    if ok:
                        progressed=True
                        break
                if not progressed or sim.s.day>mm.s1_end+3:
                    break
                if sim.eng.has_bagua(sim.s):
                    break
            if not sim.eng.has_bagua(sim.s):
                continue
            tax=_compute_exact_prebagua_tax(mm,sim.lines)
            potential=(sim.wm_gained+sim.team_wm_remaining(holder)*mm.max_normal_wm+
                       rho*(sim.camp_food_gained-tax-sim.total_otm)+sim.s.teleport_scrolls*68-7*sim.s.day)
            key=(tuple((t.tile_id,t.buff_remaining("战勋")) for t in sim.s.teams),sim.s.teleport_scrolls)
            if key not in options or potential>options[key][0]:
                options[key]=(potential,sim,tax)
    result=[]
    for j,(_,sim,tax) in enumerate(sorted(options.values(),key=lambda x:-x[0])[:12]):
        m=dict(meta,variant=f"{meta['variant']}_station{j}",bagua_day=sim.bagua_day,pre_tax_exact=tax,
               camp_at_bagua=sim.camp_food_gained,wm_at_bagua=sim.wm_gained,otm_at_bagua=sim.total_otm,
               occ_at_bagua=len(sim.s.occupied_tiles),food_at_bagua=sim.s.food,scrolls_left=sim.s.teleport_scrolls,
               team_positions=[t.tile_id for t in sim.s.teams])
        result.append((sim,m))
    return result
