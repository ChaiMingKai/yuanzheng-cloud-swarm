"""Insert remote shop groups while both paving parties are still mobile."""
from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from math import inf

from solver.macro.logistics import _Macro


class Crossings:
    """Open path costs with occupied-step, first-clear, and return charges.

    Merchants close to the interior can wait. For others, compare entering
    the region once in transit with the cost of a later trip from the core.
    """

    def __init__(self, session, pace, toll, loss):
        self.source = session
        p = self.plan = _Macro(session,20)
        m = session.mm
        self.gates = p.high | p.wm.keys()
        self.owned = p.occ
        self.shops = set(m.merchants) - p.occ
        self.prices = {}
        self.save = {}
        for u in m.G:
            net = m.post_cost[u]-m.base_exp[u]/p.bucket
            self.prices[u] = pace + loss * max(0., net)
            if u in self.shops:
                self.save[u] = -net
        self.prices.update(dict.fromkeys(self.shops | p.camps, .1))
        self.prices.update(dict.fromkeys(self.gates, inf))
        self.prices.update(dict.fromkeys(p.occ, toll))
        self.legs = {}
        self.remote = {}
        for u in sorted(self.shops):
            # A shop surrounded by productive battle cells costs little on
            # the final cover, while an isolated one can justify a detour.
            d = m.bfs_dist(u,True)
            self.remote[u] = min((d[v] for v in m.G if v not in p.occ and m.d.tiles[v].type==201
                                  and m.ev_ratio[v]>p.bucket and v in d),default=99)

    def dist(self,a,b):
        if a not in self.legs:
            exit_tile = a
            m = self.source.mm
            if a in m.supply_best_chains:
                path = m.supply_best_chains[a]
                if path and self.owned.isdisjoint(path):
                    exit_tile = path[-1]
            row = self.plan._dijkstra(exit_tile,self.prices,.02)
            for u in self.gates:
                row[u] = min((row.get(v,inf) for v in m.G[u]),default=inf)
            self.legs[a] = row
        return self.legs[a].get(b,inf)

    def insert(self, jobs, gain, delay, *, min_distance=2, pairs=True):
        paths = {t:[self.plan.pos(t), *seq] for t,seq in jobs.items()}
        fresh = {v for v in self.shops if self.remote[v]>=min_distance}
        fresh.difference_update(v for p in paths.values() for v in p)
        points = sorted(fresh)
        rewards = {v:gain*min(self.save[v], (self.remote[v]-1)*12) for v in points}
        options = {v:[v] for v in points}
        if pairs:
            for u in points:
                for v in points:
                    if u!=v and self.dist(u,v)<=rewards[u]+rewards[v]+24:
                        options[u,v] = [u,v]

        @lru_cache(None)
        def choice(a,b):
            choices = []
            for p in options.values():
                fee = self.dist(a,p[0])+self.dist(p[-1],b)-self.dist(a,b)
                fee += sum(self.dist(x,y) for x,y in pairwise(p))
                choices.append((fee-sum(rewards[v] for v in p),p))
            return sorted(choices)

        while fresh:
            best = None
            for t,path in paths.items():
                for i,(a,b) in enumerate(pairwise(path),1):
                    after = sum(v in self.plan.camps for v in path[i:])
                    for val,seq in choice(a,b):
                        if val>=0:
                            break
                        if all(v in fresh for v in seq):
                            cand = (val+delay*after,t,i,seq)
                            if best is None or cand<best:
                                best = cand
                            break
            if best is None or best[0]>=0:
                break
            _,t,i,seq = best
            paths[t][i:i] = seq
            fresh.difference_update(seq)
        return {t:path[1:] for t,path in paths.items()}
