"""Joint bidding for camp deadlines, scroll-boss approaches, and buff towers."""
from __future__ import annotations

from itertools import product
from math import inf

from solver.macro.logistics import _Macro


class LandmarkMacro(_Macro):
    def __init__(self,sim,variant):
        super().__init__(sim,variant)
        self.design=variant-40
        self.cut=min(self.mm.season_days,self.mm.s2_end+20)
        self.regional=False
        self.reserve_goal={}

    def _paver_entry(self,t):
        pace=(3.,6.,9.,13.)[self.design%4]
        premium=(.75,1.3,2.4)[(self.design//4)%3]
        if self.sim.s.day>self.mm.s2_end:
            pace*=.55
        entries={}
        for u in self.nb:
            if u in self.occ:
                entries[u]=self.walk*premium
            else:
                loss=self.mm.post_cost[u]-self.mm.base_exp[u]/self.bucket
                entries[u]=max(1.,pace+max(-4,min(22,loss))*.8)
        for u in self.camps-self.occ:
            entries[u]=.5
        for u in (self.high|self.wm.keys())-self.occ:
            entries[u]=inf
        if self.sim.team_has_supply(t):
            for u in self.supply.keys()-self.occ:
                entries[u]=inf
        return entries

    def _paver_jobs(self,team_ids):
        todo={u for u in self.camps|self.supply.keys()|self.high|self.wm.keys()
              if not self._is_job_done(u)}
        for t in self.teams:
            if t not in team_ids or self.reserve_goal.get(t) not in todo:
                self.jobs[t]=[]
                self.path[t]=[]
                self.reserve_goal.pop(t,None)
        unassigned=[t for t in team_ids if t not in self.reserve_goal]
        if not unassigned or not todo:
            return
        held=set(self.reserve_goal.values())
        points=sorted(todo-held)
        if not points:
            return
        day=self.sim.s.day
        first={route[0] for route in self.couriers.values() if route}
        wet={t:self.sim.team_has_supply(t) for t in unassigned}
        near={u:self._dist(u) for u in points}
        camp_weight=(52.,84.,121.,164.)[(self.design//3)%4]
        lead_weight=(15.,45.,80.)[(self.design//5)%3]
        options=[]
        for t in unassigned:
            distances=self._dijkstra(self.pos(t),self._paver_entry(t),.5)
            bids=[]
            for u in points:
                if u in self.supply and wet[t]:
                    continue
                access=(min((distances.get(v,inf) for v in self.nb[u]),default=inf)
                        if u in self.high or u in self.wm else distances.get(u,inf))
                if access==inf:
                    continue
                priority=0.
                if u in self.camps:
                    priority=camp_weight*(1 if day<=self.mm.s1_end else .68 if day<=self.mm.s2_end else .36)
                if u in first:
                    priority+=lead_weight
                if u in self.refill:
                    priority+=15+(19 if not self.sim.s.teleport_scrolls else 0)
                if u in self.supply:
                    priority+=15 if day<=self.mm.s2_end else 40
                if u in self.wm and day>self.mm.s1_end:
                    priority+=12
                cluster=sum(1/max(1,near[u].get(v,100)) for v in todo if v!=u)
                crowd=sum(max(0,8-near[u].get(v,100))*3 for v in held)
                score=access-priority+crowd-17*cluster
                bids.append((score,u))
            options.append(sorted(bids)[:12]+[(1500.,None)])
        best=None
        for choice in product(*options):
            goals=[u for _,u in choice if u is not None]
            if len(set(goals))!=len(goals):
                continue
            score=sum(v for v,_ in choice)
            for i,u in enumerate(goals):
                for v in goals[:i]:
                    score+=max(0,12-near[u].get(v,100))*4
            if best is None or score<best[0]:
                best=score,choice
        if best:
            for t,(_,u) in zip(unassigned,best[1]):
                if u is not None:
                    self.reserve_goal[t]=u
                    self.jobs[t]=[u]
                    self.path[t]=[]

    def _activate(self):
        sim=self.sim
        for tower in sorted(self.wm.keys()-self.occ):
            if not self.open(tower):
                continue
            roles=[t for t in self.teams if not sim.team_has_wm(t)]
            if len(roles)<=1 and self.camps-self.occ and sim.s.day<=self.mm.s2_end:
                continue
            jobs=self.couriers.get(-tower,[])
            ready=not jobs or self.open(jobs[0]) or sim.s.day>=self.mm.s1_end
            bids=[]
            for t in roles:
                if sim.team_has_supply(t) and not ready:
                    continue
                entries=self._paver_entry(t)
                entries[tower]=1.
                cost,path=self._dijkstra(self.pos(t),entries,.5,{tower})
                if cost<inf:
                    bids.append((cost,t,path))
            if not bids:
                continue
            cost,t,path=min(bids)
            if not ready and cost>2:
                continue
            if sim.s.day<=self.mm.s1_end and cost>(10,28,55)[self.design%3]:
                continue
            if sim.s.day<=self.mm.s2_end and cost>80 and self.camps-self.occ:
                continue
            if self._act(t,path)[0]:
                self.reserve_goal.pop(t,None)
                self.plan_key=None
                return True
        return False
