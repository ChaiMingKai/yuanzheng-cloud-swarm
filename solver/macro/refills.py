"""Pave a carrier road to the first scroll refund while other crews collect camps."""
from solver.macro.logistics import _Macro


class RefundRelay(_Macro):
    def __init__(self,sim,design):
        super().__init__(sim,(8,22,30,32)[design%4])
        self.design=design
        self.relay_plan=None
        self.relay_events=[]

    def _plan(self,t):
        sim=self.sim
        pos=self.pos(t)
        pending=self.refill-self.occ
        all_wm=sum(sim.team_wm_remaining(h) for h in self.teams)+sum(k for u,k in self.wm.items() if u not in self.occ)
        spare=min(sim.team_wm_remaining(t)-1,max(0,all_wm-len(self.high-self.occ)))
        if spare<0:
            return None
        step=self.walk
        options=[]
        for goal in pending:
            if sim.s.teleport_scrolls and self.open(goal):
                options.append((0.,goal,True,[],set()))
                continue
            for portal in (.1+self.hop_charge*self.max_wm/self.bucket,1e5):
                entry={}
                for u in self.nb:
                    if u in self.occ:
                        entry[u]=step
                    elif u==goal:
                        entry[u]=.2
                    elif u not in self.high|self.wm.keys()|self.supply.keys():
                        loss=max(0,self.mm.post_cost[u]-self.mm.base_exp[u]/self.bucket)
                        premium=max(0,self.max_wm-self.mm.wm_bonus[u])/self.bucket
                        entry[u]=4.+loss+min(premium,step+5.)
                cost,path=self._dijkstra(pos,entry,portal,{goal})
                hops=sum(self.hop_charge for _,_,hop in path if hop)
                if not path or hops>spare:
                    continue
                intermediates=[v for _,v,hop in path if v not in self.occ and not hop and v!=goal]
                best=sorted(intermediates,key=lambda u:-self.mm.wm_bonus[u])[:spare-hops]
                carry={u for u in best if self.max_wm-self.mm.wm_bonus[u]<=3}
                pave=set(intermediates)-carry
                free=[self.pos(h) for h in self.teams if not sim.team_has_wm(h)]
                support=min((self._dist(h).get(v,999) for v in pave for h in free),default=0)
                if pave and not free:
                    continue
                options.append((cost+5*support,goal,False,path,pave))
        return min(options,key=lambda x:x[0]) if options else None

    def run(self):
        sim=self.sim
        cutoff=min(self.mm.s2_end,sim.s.day+6+self.design//4)
        while sim.s.day<=cutoff and self.refill-self.occ:
            warm=[t for t in self.teams if sim.team_has_wm(t)]
            free=[t for t in self.teams if t not in warm]
            plans=[(p[0],t,p) for t in warm if (p:=self._plan(t)) is not None]
            if not plans:
                break
            changed=False
            held=None
            for _,t,(_,goal,fly,path,pave) in sorted(plans,key=lambda x:x[0]):
                if fly:
                    changed=sim.scroll_and_resolve(t,goal,wait_days_if_needed=False)
                else:
                    next_point=next(((v,hop) for _,v,hop in path if hop or v not in self.occ),None)
                    if next_point is not None and next_point[0] not in pave:
                        changed=self._act(t,path)[0]
                    elif next_point is not None and free:
                        bids=[]
                        # Either end of the missing bridge can be nearer a paver.
                        for h in free:
                            entries=self._paver_entry(h)
                            cost,road=self._dijkstra(self.pos(h),entries,.03,pave)
                            if road:
                                bids.append((cost,h,road))
                        for _,h,road in sorted(bids):
                            if held is None:
                                held=h
                            if self._act(h,road)[0]:
                                changed=True
                                break
                if goal in self.occ:
                    self.relay_events.append((sim.s.day,"flight" if fly else "road",sim.s.teleport_scrolls))
                if changed:
                    break
            if changed:
                continue
            other=[t for t in free if t!=held]
            self._paver_jobs(other)
            if any(self._pave(t) for t in sorted(other,key=lambda t:-sim.team_ap_avail(t))):
                continue
            if sim.s.day==cutoff:
                break
            sim.end_day()
        self.jobs_key=self.plan_key=None
        self.path={t:[] for t in self.teams}
        result=super().run()
        result["refill_relay"]=self.relay_events
        return result
