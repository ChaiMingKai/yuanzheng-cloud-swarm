"""Enumerate legal final Bagua-boss orders and their resulting team endpoints."""
from __future__ import annotations

from itertools import permutations,product

from solver.macro.dispatch import replay_prefix
from solver.opening.steiner_milp import _compute_exact_prebagua_tax


def endpoint_openings(opening,meta,*,release=0):
    mm=opening.mm
    captures=[(i,int(line.split()[2])) for i,line in enumerate(opening.lines)
              if line.startswith(("OCCUPY ","TRAIN ","TRADE "))]
    bosses=[]
    while captures and captures[-1][1] in mm.badge_bosses:
        _,b=captures.pop()
        bosses.append(b)
    if len(bosses)<(1 if release else 2) or not captures:
        return []
    base=replay_prefix(opening,opening.lines[:captures[-1][0]+1])
    holders=[t.team_id for t in base.s.teams if base.team_has_wm(t.team_id)]
    if not holders:
        return []
    crews=[t.team_id for t in base.s.teams] if release else holders
    best={}
    for order in permutations(bosses):
        for teams in product(crews,repeat=len(order)):
            for flight in [-1]+(list(range(len(order))) if base.s.teleport_scrolls else []):
                sim=base.clone()
                for i,(tid,u) in enumerate(zip(teams,order)):
                    if not release and not sim.team_has_wm(tid):
                        break
                    if i==flight:
                        ok=sim.scroll_and_resolve(tid,u)
                    else:
                        ok=sim.execute_occ_portal_capture(tid,u,wait_days_if_needed=True)
                    if not ok:
                        break
                else:
                    if sim.eng.has_bagua(sim.s):
                        sig=(tuple(t.tile_id for t in sim.s.teams),sim.s.teleport_scrolls,
                             tuple(sim.team_wm_remaining(t.team_id) for t in sim.s.teams))
                        if release:
                            sig+=(sim.wm_gained,)
                        rank=(sim.total_otm,sim.s.day)
                        if sig not in best or rank<best[sig][0]:
                            best[sig]=rank,sim
    ordered=sorted(best.values(),key=lambda x:x[0])
    if release:
        from solver.sweep.global_milp import macro_inventory
        def value(item):
            s=item[1]
            remaining=set(mm.wm_super_targets)-s.s.occupied_tiles
            warm=[t.tile_id for t in s.s.teams if s.team_has_wm(t.team_id)]
            onward=min((mm.bfs_dist(u,use_tp=True).get(v,len(mm.G)) for u in warm for v in remaining),default=0)
            return (macro_inventory(s)['wm_ceiling']-mm.marginal_ev_cutoff*s.total_otm
                    +46*s.s.teleport_scrolls-4*s.s.day-2*onward)
        ordered.sort(key=value,reverse=True)
        groups={}
        for item in ordered:
            s=item[1]
            capacity=macro_inventory(s)['wm_ceiling']
            groups.setdefault((s.s.teleport_scrolls,capacity),item)
        representatives=sorted(groups.values(),key=value,reverse=True)
        ordered=(representatives+[item for item in ordered if item not in representatives])[:release]
    candidates=[]
    for j,(_,s) in enumerate(ordered):
        kind='badge' if release else 'end'
        m=dict(meta,variant=f"{meta['variant']}_{kind}{j}",bagua_day=s.s.day,otm_at_bagua=s.total_otm,
               food_at_bagua=s.s.food,scrolls_left=s.s.teleport_scrolls,
               pre_tax_exact=_compute_exact_prebagua_tax(mm,s.lines),wm_at_bagua=s.wm_gained,
               team_positions=[t.tile_id for t in s.s.teams],team_ap=[s.team_ap_avail(t.team_id) for t in s.s.teams])
        candidates.append((s,m))
    return candidates
