"""Schedule fresh sweep cells while another crew completes a timed landmark."""
from itertools import pairwise
import networkx as nx
from solver.macro.dispatch import replay_prefix
from solver.sweep.factor import factor_paths
from solver.sweep.global_milp import select_polygon
from solver.sweep.metric import metric_trails
from solver.macro.rethread import _landmarks, rethread


def overlap(source,day,seconds):
    mm=source.mm
    if day<=source.bagua_day or day>=source.s.day or f"Day{day}" not in source.lines:
        return source
    cut=source.lines.index(f"Day{day}")
    base=replay_prefix(source,source.lines[:cut+1])
    _,original,bagua_index,pretiles=_landmarks(source,False,True)
    jobs={t:[item for item in a if item[0]>cut and item[1] not in base.s.occupied_tiles]
          for t,a in original.items()}
    remaining={item[1] for a in jobs.values() for item in a}
    if not remaining:
        return source
    # This map copy only prices the residual paths. Each accepted action is
    # executed on a separate, unaltered replay of the Day-d state.
    geometric=base.clone()
    geometric.s.occupied_tiles.update(remaining)
    polygon,_=select_polygon(geometric,variant=day%3,reserve=6000+sum(mm.post_cost[u] for u in remaining))
    targets={u for u in mm.G if u not in geometric.s.occupied_tiles and
             (mm.d.tiles[u].type in (202,203,302,901) or (mm.d.tiles[u].type==201 and
              mm.ev_ratio[u]>mm.marginal_ev_cutoff+1.e-7))}
    selected=polygon|targets
    paths,_=factor_paths(mm.G.subgraph(selected).copy(),mm.base_exp,selected,time_limit=seconds,seed=day%3)
    trails,_=metric_trails(geometric,paths,seed=day%3,toll=3.,rounds=35,open_routes=True)
    edges={edge for p in trails.values() for edge in pairwise(p)}
    graph=mm.G.copy()
    graph.add_edges_from(mm.portal_pairs)
    distances={u:nx.single_source_shortest_path_length(graph,u) for u in remaining}
    advice={"members":{v for p in trails.values() for v in p},"edges":edges,"credit":7.,"distance":distances}
    return rethread(source,21,setup=(base,jobs,bagua_index,pretiles),advice=advice,harvest=True)


def forecast_wings(source, seconds):
    """Use the forecast three-vehicle exits to start each crew's sweep inside the macro."""
    from solver.macro.deadlines import residual_prices
    from solver.macro.wings import high_tiles
    mm=source.mm
    targets=high_tiles(mm)-source.s.occupied_tiles
    if not targets:
        return source
    paths,_=factor_paths(mm.G.subgraph(targets),mm.base_exp,targets,time_limit=seconds,seed=0)
    trails,_=metric_trails(source,paths,seed=0,toll=2.5,open_routes=True,rounds=40)
    base,jobs,cut,pretiles=_landmarks(source,False,True)
    future={u for items in jobs.values() for _,u,_,_ in items}
    wings={t:set(p)&targets for t,p in trails.items()}
    edges={e for p in trails.values() for e in pairwise(p)}
    advice={"members":targets,"edges":edges,"wings":wings,"credit":6.,
            "distance":{u:mm.bfs_dist(u,use_tp=True) for u in future}}
    return rethread(source,21,setup=(base,jobs,cut,pretiles),advice=advice,
                    footprint=residual_prices(source),harvest=True,verbose=False)
