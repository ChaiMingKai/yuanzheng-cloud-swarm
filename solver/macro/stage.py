"""Joint scroll-inventory dynamic program on fully exposed boss approaches."""
from functools import lru_cache
from math import inf

from solver.macro.dispatch import _roads
from solver.macro.landmarks import LandmarkMacro
from solver.macro.logistics import _Macro


def _merit_assignment(sim):
    mm=sim.mm
    holders=[tm.team_id for tm in sim.s.teams if sim.team_has_wm(tm.team_id)]
    high=sorted(set(mm.wm_super_targets)-sim.s.occupied_tiles)
    if not high:
        return []
    if not holders:
        return None
    origins=tuple(sim.s.team(t).tile_id for t in holders)
    occ=sim.s.occupied_tiles
    rho=mm.marginal_ev_cutoff
    hop=int(bool(sim.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    inventory_cap=sim.d.movement_rules["teleport_scroll"]["max_per_season"]
    destinations={}
    for u in high:
        gates=occ.intersection(mm.G[u])
        if not gates:
            return None
        options=[_roads(mm,occ,gates,sim.eng._bagua_move_occ,price) for price in (.02,110.)]
        for src in origins+tuple(high):
            candidates=[]
            for _,(labels,parent) in enumerate(options):
                # A captured super can depart from its own position or step
                # onto any neighboring road. Its final occupation is guaranteed.
                if src in labels:
                    access=(labels[src][0],src,0)
                elif src in mm.G[u]:
                    candidates.append((sim.eng._bagua_move_unocc,0,()))
                    continue
                else:
                    heads=[(labels[n][0]+sim.eng._bagua_move_occ,n,sim.eng._bagua_move_occ)
                           for n in mm.G[src] if n in labels]
                    if not heads:
                        continue
                    access=min(heads)
                _,w,extra=access
                _,food,hops=labels[w]
                sequence=[]
                v=w
                while v in parent:
                    q=parent[v]
                    if mm.portals.get(v)==q:
                        sequence.append(v)
                    v=q
                candidates.append((food+extra+sim.eng._bagua_move_unocc,hops*hop,tuple(sequence)))
            destinations[src,u]=list(dict.fromkeys(candidates))
    nearest={u:max((mm.wm_bonus[n] for n in mm.G[u] if n not in occ and n not in high),default=0)
             for u in origins+tuple(high)}
    @lru_cache(None)
    def solve(mask,positions,charges,bank):
        if not mask:
            # All super bonuses are now secured. The cheapest effective terminal
            # is where unused ordinary-battle charges can be harvested locally.
            terminal=sum(k*(mm.max_normal_wm-nearest[p])/rho for p,k in zip(positions,charges))
            return min(180.,terminal)-bank*38.,()
        best=inf,()
        for t,p in enumerate(positions):
            if not charges[t]:
                continue
            for i,u in enumerate(high):
                if not mask&(1<<i):
                    continue
                choices=[(f,h,z,False) for f,h,z in destinations[p,u]]
                if bank:
                    choices.append((0,0,(),True))
                for food,hops,pads,fly in choices:
                    if charges[t]<1+hops:
                        continue
                    loc=positions[:t]+(u,)+positions[t+1:]
                    rem=charges[:t]+(charges[t]-1-hops,)+charges[t+1:]
                    nbank=min(inventory_cap,bank-int(fly)+int(u in mm.scroll_bosses))
                    cost,tail=solve(mask^(1<<i),loc,rem,nbank)
                    cost+=food+hops*mm.max_normal_wm/rho
                    if cost<best[0]:
                        best=cost,((holders[t],u,pads,fly),)+tail
        return best
    _,route=solve((1<<len(high))-1,origins,tuple(sim.team_wm_remaining(t) for t in holders),
                  sim.s.teleport_scrolls)
    solve.cache_clear()
    return route if len(route)==len(high) else None


class StagedMacro(LandmarkMacro):
    def __init__(self,sim,variant):
        super().__init__(sim,40+(variant-160))
        self.stage_design=variant-160
        self.cut=min(sim.mm.season_days,sim.mm.s2_end+26)
        self.macro_variant=variant

    def run(self):
        sim=self.sim
        begun=sim.s.day
        pavers=[t for t in self.teams if not sim.team_has_wm(t)]
        if not pavers:
            return _Macro(sim,8).run()
        if self.macro_variant>=180:
            from solver.macro.camps import camp_orders
            fixed=camp_orders(self,pavers)
            if fixed:
                for t,jobs in fixed.items():
                    self.jobs[t]=jobs
                while any(self.jobs[t] for t in pavers) and sim.s.day<self.cut:
                    acted=False
                    for t in sorted(pavers,key=lambda t:-sim.team_ap_avail(t)):
                        if self._pave(t):
                            acted=True
                            break
                    if not acted:
                        if not any(self.jobs[t] for t in pavers):
                            break
                        sim.end_day()
                self.jobs_key=None
                self.reserve_goal.clear()
        # Preserve the second tower for one end of the two paver tours. High
        # actions are deliberately left on their frontier so neither paver
        # consumes the bonus reserved for the exact two-team assignment.
        while sim.s.day<self.cut:
            jobs=(self.camps|self.supply.keys()|self.high|self.wm.keys())-self.occ
            jobs={u for u in jobs if not self._is_job_done(u)}
            if not jobs and not any(sim.team_has_supply(t) for t in pavers):
                break
            if self.stage_design%3==0:
                _Macro._paver_jobs(self,pavers)
            else:
                self._paver_jobs(pavers)
            acted=False
            for t in sorted(pavers,key=lambda t:-sim.team_ap_avail(t)):
                if self._pave(t):
                    acted=True
                    break
            if not acted:
                sim.end_day()
        paved=sim.s.day
        # Activate unclaimed merit towers with the lowest-regret paver road.
        # All high destinations stay protected during this repositioning.
        while self.wm.keys()-self.occ and sim.s.day<self.cut+5:
            bids=[]
            for t in self.teams:
                if sim.team_has_wm(t):
                    continue
                for u in self.wm.keys()-self.occ:
                    entries=self._paver_entry(t)
                    entries[u]=1.
                    value,path=self._dijkstra(self.pos(t),entries,.01,{u})
                    if path:
                        bids.append((value,t,path))
            if not bids:
                break
            _,t,path=min(bids)
            if not self._act(t,path)[0]:
                sim.end_day()
        assigned=_merit_assignment(sim)
        if assigned is not None:
            for t,u,pads,fly in assigned:
                for p in pads:
                    if not sim.fixed_teleport(t,p):
                        raise RuntimeError("Unable to replay a priced merit portal")
                ok=(sim.scroll_and_resolve(t,u) if fly else sim.move_and_resolve(t,u))
                if not ok:
                    break
                self._record(t,u,"flight" if fly else "merit")
        else:
            # A graph with too few exposed roads may still have a feasible mixed
            # walking/paving continuation with charges from a single carrier.
            return _Macro(sim,8).run()
        for t in self.teams:
            while sim.team_has_wm(t) and sim.s.day<self.cut+8:
                if self._filler(t):
                    continue
                if not sim.team_ap_avail(t) or sim.s.food<max(self.mm.post_cost.values()):
                    sim.end_day()
                else:
                    break
        return {"variant":self.macro_variant,"start_day":begun,"paved_day":paved,"day":sim.s.day,
                "wm":sim.wm_gained,"camp":sim.camp_food_gained,"supply":sim.supply_saved,
                "otm":sim.total_otm,"camp_remaining":len(self.camps-self.occ),
                "high_remaining":len(self.high-self.occ),"milestones":self.events}
