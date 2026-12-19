"""Re-optimize the union of paid walks from different crew assignments.

Preserve agreement runs as reversible units. The graph of allowed switching
edges consists of actual traversals, and short new links around a selected
subset of repeated cells, omitted merchants, and low-yield corridors.
"""
from collections import Counter
from copy import copy
from itertools import pairwise
from random import Random
from time import perf_counter

import networkx as nx

from solver.alternative.fourth_circuit import circuit, dispatch, report
from solver.alternative.recombine import hot_spots
from solver.sweep.sweep_pricing import realized_trails


def overlay(base, reference, trials, seeds, radius):
    m = base.mm
    graph = nx.Graph()
    graph.add_nodes_from(m.G)
    edits = set()
    edges = {tuple(sorted((u,v))) for p in reference.values() for u,v in pairwise(p)}
    graph.add_edges_from((a,b) for a,b in edges if a in m.G[b])
    tips = {p[-1] for p in reference.values()}
    for sample in trials:
        other = {tuple(sorted((u,v))) for p in sample.values() for u,v in pairwise(p)}
        graph.add_edges_from((a,b) for a,b in other if a in m.G[b])
        for u,v in edges ^ other:
            edits.add(u)
            edits.add(v)
        tips.update(p[-1] for p in sample.values())
    protected = set()
    for center in seeds:
        ball = set(nx.single_source_shortest_path_length(m.G,center,cutoff=radius))
        protected |= ball
        for u in ball:
            graph.add_edges_from((u,v) for v in m.G[u])
    for u in tips:
        graph.add_edges_from((u,v) for v in m.G[u])
    # Copy the graph only. No engine, policy, or game state is modified.
    view = copy(base)
    view.mm = copy(m)
    view.mm.G = graph
    return view, tips | edits | protected


def connect(base, incumbent, best, bank, seed, deadline, log):
    rng = Random(seed+4109)
    history = []
    heat = Counter()
    physical = realized_trails(base, incumbent)
    if physical:
        best = physical
    group = [p for p in bank if p!=best]
    log("overlay entry",len(group),report(base,best))
    start = perf_counter()
    visited = set()
    for k in range(24):
        if perf_counter() > min(start+144,deadline-155):
            break
        spots = hot_spots(base,best)
        used = {u for p in best.values() for u in p}
        missing = set(base.mm.merchants)-base.s.occupied_tiles-used
        for u in missing:
            spots[u] = 24.
        ranked = sorted(spots,key=lambda u:-(spots[u]+rng.uniform(0,12))/(1+heat[u]))
        seeds = ranked[:1+k%3]
        heat.update(seeds)
        sample = rng.sample(group,min(len(group),(0,1,1,2)[k%4]))
        view, active = overlay(base,best,sample,seeds,(4,3,2,2)[k%4])
        candidate, detail = circuit(view,best,active,seed+771*k,6.,budget=k%5==2,
                                    reverse=k%6!=4, duplicates=False,
                                    free_ends=k%4!=1, use_caps=k%4!=2)
        detail.update(k=k, centers=len(seeds), donors=len(sample))
        history.append(detail)
        if candidate:
            quality = report(base,candidate)
            detail["plan"] = quality
            key = tuple(tuple(p) for p in candidate.values())
            if (key not in visited and min(quality["room"].values())>=-14
                    and quality["value"]>report(base,best)["value"]-.1):
                visited.add(key)
                incumbent, status = dispatch(base, incumbent,candidate,seed+k,log)
                detail["live"] = status
                if status.get("promoted"):
                    q = realized_trails(base,incumbent)
                    if q:
                        group.append(best)
                        best = q
                elif min(quality["room"].values())>=-2:
                    group.append(candidate)
        if k%4==0 or candidate:
            log("overlay",detail)
    return incumbent,best,history
