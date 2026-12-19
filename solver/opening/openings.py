"""Alternative Steiner geometries, scored and executed on unmodified season data."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
from math import sin
from itertools import combinations

import networkx as nx

from solver.opening.steiner_milp import (
    _rank_wm_towers,
    _select_held_bosses,
    build_steiner_prebagua,
    solve_exact_steiner_tree,
)


def alternative_openings(mm,configs,designs):
    ranked=_rank_wm_towers(mm)
    camp_distance=nx.multi_source_dijkstra_path_length(mm.G,mm.camps,weight=None) if mm.camps else {}
    cache={}
    openings=[]
    for design in designs:
        for cfg in configs:
            if cfg.swift_idx is not None or any(i>=len(ranked) for i in cfg.wm_indices):
                continue
            towers=[ranked[i][0] for i in cfg.wm_indices]
            held=_select_held_bosses(mm,towers,cfg.held_boss_mode)
            regular=sorted(set(mm.badges)-held)
            leaves=sorted(held|set(towers))
            supply={w for w,_ in mm.supply_towers}
            avoid=(set(mm.bosses)-set(mm.badge_bosses))|set(mm.trainings)|({w for w,_ in mm.wm_towers}-set(towers))|supply
            key=tuple(regular),tuple(leaves),tuple(sorted(avoid))
            ckey=(design,key)
            if ckey not in cache:
                if design >= 20:
                    if key not in cache:
                        cache[key]=solve_exact_steiner_tree(mm,regular,leaves,avoid=avoid,allow_portals=True)
                    original=cache[key]
                    if original is None:
                        continue
                    graph=mm.G.copy()
                    graph.add_edges_from(mm.portal_pairs)
                    trunk=set(original["tree_nodes"])
                    reach=nx.multi_source_dijkstra_path_length(graph,trunk,weight=None)
                    choices=sorted((u for u in mm.camps if u not in trunk),
                                   key=lambda u:(reach.get(u,len(graph)),mm.bfs_dist(u,use_tp=True).get(mm.start_tile,len(graph)),u))
                    extra=[]
                    index=design-20
                    if index<8 and choices:
                        extra=[choices[index%len(choices)]]
                    elif index<16:
                        extras=[u for u in set(mm.trainings)|set(mm.bosses)-held
                                if u not in trunk and any(v not in avoid for v in mm.G[u])]
                        extras.sort(key=lambda u:(reach.get(u,len(graph)),u))
                        if not extras:
                            continue
                        target=extras[(index-8)%len(extras)]
                        # Expose the extra super to a scroll or paved attack
                        # after Bagua. It remains unclaimed by the paver.
                        extra=[min((v for v in mm.G[target] if v not in avoid and v not in leaves),
                                   key=lambda v:(reach.get(v,len(graph)),mm.pre_tax[v],v),default=target)]
                    objective=copy(mm)
                    objective.pre_tax=dict(mm.pre_tax)
                    if index>=16:
                        pairs=sorted(combinations(sorted(held|set(towers)),2),
                                     key=lambda ab:mm.bfs_dist(ab[0],use_tp=True).get(ab[1],len(graph)))
                        if not pairs:
                            continue
                        a,b=pairs[(index-16)%len(pairs)]
                        da=mm.bfs_dist(a,use_tp=True)
                        db=mm.bfs_dist(b,use_tp=True)
                        width=2+(index-16)//len(pairs)
                        for u in graph:
                            excess=da.get(u,len(graph))+db.get(u,len(graph))-da[b]
                            objective.pre_tax[u]=max(1.,mm.pre_tax[u]-max(0,width+1-excess)*12)
                    cache[ckey]=solve_exact_steiner_tree(objective,sorted(set(regular+extra)),leaves,
                                                         avoid=avoid,allow_portals=True,camp_bonus=19.)
                    tree=cache[ckey]
                    if tree:
                        candidate=replace(cfg,name=f"{cfg.name}_geom{design}")
                        sim,meta=build_steiner_prebagua(mm,candidate,steiner_cache={key:tree})
                        if sim is not None:
                            openings.append((sim,meta))
                    continue
                # Modify only the optimization weights. All costs, positions,
                # rewards and actions used for replay come from the real model.
                objective=copy(mm)
                objective.pre_tax={}
                for u in mm.G:
                    t=mm.d.tiles[u]
                    field=sin(t.row*(.17+.025*(design%7))+t.col*.23+design*1.7)
                    camp_credit=max(0,5-camp_distance.get(u,6))*((design%4)*1.6)
                    edge_credit=(6-mm.G.degree(u))*((design//2)%4)*1.5
                    objective.pre_tax[u]=max(1.,mm.pre_tax[u]-camp_credit-edge_credit+
                                             (4.+design%5)*field)
                if design%3==0:
                    objective.supply_reserved_tiles=set()
                excluded=avoid-supply if design%4 in (1,2) else avoid
                cache[ckey]=solve_exact_steiner_tree(objective,regular,leaves,avoid=excluded,
                                                    allow_portals=True,camp_bonus=10.)
            tree=cache[ckey]
            if not tree:
                continue
            candidate=replace(cfg,name=f"{cfg.name}_geom{design}")
            sim,meta=build_steiner_prebagua(mm,candidate,steiner_cache={key:tree})
            if sim is not None:
                openings.append((sim,meta))
    return openings
