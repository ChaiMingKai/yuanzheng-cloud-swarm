"""Joint camp deadlines and construction tours to the actual merit entrances."""
import networkx as nx
import numpy as np
from numba import njit

from solver.macro.wings import WingMacro


@njit(cache=False)
def _price(order,distance,actions,cost,starts,ap,cash,daily,recover,days,types,cliffs,prizes):
    crew=0
    loc=starts[crew]
    action=0.
    spent=0.
    score=0.
    end=0.
    first_refund=100.
    for dest in order:
        if dest<0:
            crew+=1
            loc=starts[crew]
            action=spent=0.
            continue
        action+=actions[loc,dest]
        spent+=cost[loc,dest]
        elapsed=max(0.,(action-ap[crew])/recover,(spent*len(ap)-cash)/daily)
        end=max(end,elapsed)
        score+=distance[loc,dest]
        if types[dest]==1:
            day=days+elapsed
            for i in range(len(cliffs)):
                late=day-cliffs[i]-.5
                if late>0:
                    score+=prizes[i]*min(1.,.6+late*.4)
            score+=1.4*elapsed
        elif types[dest]==2:
            first_refund=min(first_refund,elapsed)
        loc=dest
    return score+4.*end+(3.*first_refund if first_refund<100 else 0.)


@njit(cache=False)
def _tours(data,seed,n):
    np.random.seed(seed)
    starts=data[3]
    order=np.arange(n+len(starts)-1)
    for i in range(n,len(order)):
        order[i]=-1
    np.random.shuffle(order)
    value=_price(order,*data)
    best=order.copy()
    best_value=value
    for it in range(26000):
        if it%6500==0:
            order=best.copy()
            value=best_value
        a,b=sorted((np.random.randint(len(order)),np.random.randint(len(order))))
        trial=order.copy()
        kind=np.random.randint(4)
        if kind==0:
            trial[a:b+1]=order[a:b+1][::-1]
        elif kind==1:
            trial[a],trial[b]=trial[b],trial[a]
        elif kind==2:
            trial[a+1:b+1]=order[a:b].copy()
            trial[a]=order[b]
        else:
            trial[a:b]=order[a+1:b+1].copy()
            trial[b]=order[a]
        cost=_price(trial,*data)
        temp=.4+40.*(1-(it%6500)/6500)**2
        if cost<=value or np.random.random()<np.exp(min(0.,(value-cost)/temp)):
            order=trial
            value=cost
            if value<best_value:
                best_value=value
                best=trial.copy()
    return best


class GateTours(WingMacro):
    def __init__(self,sim,design):
        super().__init__(sim,design)
        self.cut=min(self.mm.season_days,self.mm.s2_end+26)
        self.tour_key=None

    def _paver_jobs(self,team_ids):
        super()._paver_jobs(team_ids)
        if not team_ids:
            return
        pending={u for u in self.camps|self.high|self.wm.keys()|self.supply.keys() if not self._is_job_done(u)}
        phase=sum(self.sim.s.day>v for v in (self.mm.s1_end,self.mm.s2_end))
        key=tuple(team_ids),phase
        if self.tour_key==key and pending<={u for t in team_ids for u in self.jobs[t]}:
            return
        self.tour_key=key
        self.selection.clear()
        for t in self.teams:
            self.path[t]=[]
            self.jobs[t]=[]
        if not pending:
            return
        mm=self.mm
        occ=self.occ
        points=sorted(pending)
        gates=[set(self.nb[u]) if u in self.high or u in self.wm else {u} for u in points]
        gates.extend([{self.pos(t)} for t in team_ids])
        n=len(gates)
        costs=self._paver_entry(team_ids[0])
        for u in self.supply.keys()-occ:
            costs[u]=4.
        graph=mm.G.copy()
        graph.add_edges_from(mm.portal_pairs)
        def fee(a,b,_):
            if mm.portals.get(a)==b:
                return .05
            z=costs[b]
            return z if np.isfinite(z) else None
        distance=np.full((n,n),1e5)
        actions=np.full((n,n),1e3)
        cash=np.full((n,n),1e5)
        for i,origins in enumerate(gates):
            starts=origins-{u for u in origins if not np.isfinite(costs[u]) and u not in occ}
            if not starts:
                continue
            d,p=nx.multi_source_dijkstra(graph,starts,weight=fee)
            for j,g in enumerate(gates):
                valid=[x for x in g if x in d]
                if not valid:
                    continue
                v=min(valid,key=d.__getitem__)
                route=p[v]
                new=[b for a,b in zip(route,route[1:]) if b not in occ and mm.portals.get(a)!=b]
                distance[i,j]=d[v]
                actions[i,j]=sum(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0 for u in new)
                cash[i,j]=sum(mm.post_cost[u] for u in new)
                if j<len(points) and points[j] in self.camps:
                    cash[i,j]-=self.sim.eng.camp_food(self.sim.s.day)
        start=np.arange(len(points),n)
        ap=np.array([self.sim.team_ap_avail(t) for t in team_ids])
        kinds=np.array([1 if u in self.camps else 2 if u in self.refill and not self.sim.s.teleport_scrolls else 0
                        for u in points])
        cliffs=np.array([mm.s1_end,mm.s2_end])
        prizes=np.array([self.sim.eng.camp_food(int(d))-self.sim.eng.camp_food(int(d)+1) for d in cliffs])
        data=(distance,actions,cash,start,ap,self.sim.s.food,mm.d.level_row(self.sim.s.level)["daily_food"],
              mm.d.season["daily_action_recovery"],self.sim.s.day,kinds,cliffs,prizes)
        order=_tours(data,self.design+17*phase,len(points))
        t=0
        for i in order:
            if i<0:
                t+=1
            else:
                self.jobs[team_ids[t]].append(points[i])

    def _choose(self,t):
        while self.jobs[t] and self._is_job_done(self.jobs[t][0]):
            self.jobs[t].pop(0)
        if not self.jobs[t]:
            return None,[]
        u=self.jobs[t][0]
        entry=self._paver_entry(t)
        if u in self.supply:
            entry[u]=1.
        goals=set(self.nb[u]) if u in self.high or u in self.wm else {u}
        _,path=self._dijkstra(self.pos(t),entry,.05,goals)
        return u,path
