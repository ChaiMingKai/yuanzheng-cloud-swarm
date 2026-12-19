"""Joint three-team search on a freshly generated Steiner corridor.

Unlike a tree traversal followed by a separate boss tour, the carrier can take
the tower, advance a few cells and collect a badge while the other teams are
still paving. The state search uses no recorded season actions after Day 1.
"""
from __future__ import annotations

from functools import lru_cache
import heapq
from math import inf

from solver.macro.dispatch import _day_two
from solver.core.model import SimSession
from solver.opening.steiner_milp import _compute_exact_prebagua_tax, _day1_unlock_amounts


def relay_start(source,flavor):
    """Unlock crews at alternative vertices of the generated Day 1 trunk."""
    mm=source.mm
    sim=SimSession(mm)
    seq=[]
    for line in source.lines[:source.lines.index("END_DAY")]:
        p=line.split()
        if len(p)>=3 and p[0] in ("OCCUPY","TRAIN","TRADE","TELEPORT"):
            seq.append((p[0],int(p[2])))
    limits=(0,2,4,6)
    split=(limits[flavor%4],limits[(flavor//4)%4])
    target,_=_day1_unlock_amounts(mm)
    pos=0
    for t,lim in enumerate(split):
        if len(sim.s.teams)<=t:
            return None
        for _ in range(lim):
            if pos==len(seq):
                break
            k,u=seq[pos]
            ok=(sim.fixed_teleport(t,mm.portals[u],wait_days_if_needed=False) if k=="TELEPORT"
                else sim.move_and_resolve(t,u,wait_days_if_needed=False))
            if not ok:
                break
            pos+=1
        amount=(min(mm.purchase_exp,((max(0,target-sim.s.exp)+99)//100)*100) if t==0
                else mm.purchase_exp-sim.purchased)
        if amount:
            sim.buy_level(t,amount)
    return sim if len(sim.s.teams)==3 and sim.purchased==mm.purchase_exp else None


def tree_openings(source,meta,width=80,flavor=0,*,base=None):
    mm=source.mm
    if base is None:
        base=_day_two(source)
    nodes=sorted(source.s.occupied_tiles)
    ix={u:i for i,u in enumerate(nodes)}
    n=len(nodes)
    bit=[1<<i for i in range(n)]
    graph=[[ix[v] for v in mm.G[u] if v in ix] for u in nodes]
    pads={ix[u]:ix[v] for u,v in mm.portals.items() if u in ix and v in ix}
    neighbors=[sum(bit[v] for v in adj) for adj in graph]
    for u,v in pads.items():
        neighbors[u]|=bit[v]
    bosses=set(mm.badge_bosses)
    chosen={u:k for u,k in mm.wm_towers if u in ix}
    if not chosen or not mm.badge_set.issubset(nodes):
        return []
    badge_mask=sum(bit[ix[u]] for u in mm.badges)
    start_mask=sum(bit[ix[u]] for u in base.s.occupied_tiles)
    teamids=[t.team_id for t in base.s.teams]
    locations=tuple(ix[t.tile_id] for t in base.s.teams)
    floor=mm.marginal_ev_cutoff
    step=mm.eng._move_occupied
    arrival=mm.eng._move_unoccupied
    debit=int(bool(mm.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    apcost=[int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0) for u in nodes]
    foodcost=[mm.pre_tax[u]+mm.post_cost[u] for u in nodes]
    tax=[mm.pre_tax[u]+(max(0.,mm.post_cost[u]-mm.base_exp[u]/floor) if u not in mm.camps else 0)
         for u in nodes]
    camps=set(mm.camps)
    recovery=mm.d.season["daily_action_recovery"]
    capacity=mm.d.season["max_action_storage"]
    daily=mm.d.level_row(base.s.level)["daily_food"]
    target_indices=[ix[u] for u in mm.badges]
    targets={ix[u] for u in mm.badges}|{ix[u] for u in chosen}
    # Distances in the restricted corridor guide labels that have opened the
    # same number of cells but differ in how close they are to a terminal.
    distances=[]
    for start in range(n):
        queue=[start]
        d={start:0}
        for u in queue:
            adj=graph[u]+([pads[u]] if u in pads else [])
            for v in adj:
                if v not in d:
                    d[v]=d[u]+1
                    queue.append(v)
        distances.append([d.get(v,n) for v in range(n)])

    @lru_cache(maxsize=7000)
    def roads(mask,src,has_wm):
        # Store (priced distance, paid OTM, number of portal debits, entrance
        # sequence). A normal frontier step is priced separately.
        labels={src:(0.,0,0,())}
        ordinary={}
        remote={}
        queue=[(0.,0,0,src)]
        while queue:
            cost,paid,hops,u=heapq.heappop(queue)
            if (cost,paid,hops)!=labels[u][:3]:
                continue
            history=labels[u][3]
            for v in graph[u]:
                if not mask & bit[v]:
                    val=cost,paid,hops,history
                    if val<ordinary.get(v,(inf,0,0,())):
                        ordinary[v]=val
                    continue
                val=cost+step,paid+step,hops,history
                if val<labels.get(v,(inf,0,0,())):
                    labels[v]=val
                    heapq.heappush(queue,(*val[:3],v))
            if u in pads:
                v=pads[u]
                val=cost+.03+int(has_wm)*debit*70,paid,hops+debit,history+(u,)
                if not mask & bit[v]:
                    if val<remote.get(v,(inf,0,0,())):
                        remote[v]=val
                elif val<labels.get(v,(inf,0,0,())):
                    labels[v]=val
                    heapq.heappush(queue,(*val[:3],v))
        return ordinary,remote

    @lru_cache(maxsize=9000)
    def progress(mask):
        """An unbuilt minimum approach estimate for every pending terminal."""
        built=[i for i in range(n) if mask&bit[i]]
        return sum(min(distances[t][i] for i in built) for t in targets if not mask&bit[t])

    def repl(x,t,v):
        return x[:t]+(v,)+x[t+1:]

    bank=base.s.teleport_scrolls
    initial_ap=tuple(t.action_times for t in base.s.teams)
    zero=tuple(base.team_wm_remaining(t) for t in teamids)
    # Owned, positions, AP, WM, scrolls, day, food, price paid, decisions.
    states=[(start_mask,locations,initial_ap,zero,bank,base.s.day,base.s.food,0.,())]
    terminals=[]
    for depth in range(n-start_mask.bit_count()):
        pool={}
        for mask,pos,aps,wm,inventory,day,food,paid0,trace in states:
            front=set()
            offers=[]
            for t,src in enumerate(pos):
                ordinary,remote=roads(mask,src,wm[t]>0)
                front.update(ordinary)
                for tile,(_,cost,hops,pads_used) in ordinary.items():
                    offers.append((t,tile,cost,hops,pads_used,0))
                for tile,(_,cost,hops,pads_used) in remote.items():
                    offers.append((t,tile,cost,hops,pads_used,1))
            if inventory:
                for t in range(len(pos)):
                    for tile in front:
                        offers.append((t,tile,0,0,(),2))
            for t,i,otm,hops,pads_used,mode in offers:
                u=nodes[i]
                active=max(0,wm[t]-hops)
                if u in bosses and not active:
                    continue
                if u in chosen and wm[t]:
                    continue
                # Leave enough charges for every outstanding badge boss. This
                # avoids abandoning the required pre-Bagua merit package.
                use=mode!=1
                nb=inventory-int(mode==2)
                charge=max(0,active-int(use))+chosen.get(u,0)
                w=repl(wm,t,charge)
                new=mask|bit[i]
                future_boss=sum(not (new&bit[ix[b]]) for b in bosses)
                if sum(w)+sum(k for z,k in chosen.items() if not new&bit[ix[z]])<future_boss:
                    continue
                ap=apcost[i] if use else 0
                cost=otm+(foodcost[i]-(arrival if mode==2 else 0) if use else 0)
                wait=max(0,(ap-aps[t]+recovery-1)//recovery,(cost-food+daily-1)//daily)
                when=day+wait
                if when>mm.s1_end+1:
                    continue
                actions=tuple(min(capacity,a+wait*recovery) for a in aps) if wait else aps
                actions=repl(actions,t,min(capacity,actions[t]-ap+int(u in camps)))
                cash=food+wait*daily-cost+(base.eng.camp_food(when) if u in camps else 0)
                # Scalar prices only choose candidates. The achieved pre-tax,
                # merit, camp and OTM are measured afresh by the RulesEngine.
                loss=paid0+otm+(tax[i] if use else 0)
                loss+=(mm.max_normal_wm/floor)*min(wm[t],hops)
                if active and use and u not in bosses:
                    loss+=(mm.max_normal_wm-min(mm.max_normal_wm,mm.wm_bonus[u]))/floor
                if mode==2:
                    loss+=(125,230,75,185)[flavor%4]-arrival
                points=repl(pos,t,i)
                progress_price=.7 if flavor<4 else (7.,16.,25.,40.)[flavor%4]
                rank=loss+(when-base.s.day)*(13,35,6,60)[flavor%4]+progress_price*progress(new)
                # AP banks and multiple nearby unworked frontiers matter even
                # when two labels have spent exactly the same amount of food.
                rank-=.4*sum(actions)
                rank+=sum(3 for q in points if not neighbors[q]&~new)
                move=(t,i,pads_used,mode)
                item=(new,points,actions,w,nb,when,cash,loss,trace+(move,))
                if badge_mask & ~new==0:
                    terminals.append((rank,item))
                    continue
                key=(new,points,w,nb,when,tuple(a//4 for a in actions))
                if key not in pool or rank<pool[key][0]:
                    pool[key]=rank,item
        if not pool:
            break
        # Retain different endpoints and charge allocations, even when many
        # identical-price permutations realize the same forest.
        ranked=heapq.nsmallest(width*4,pool.values(),key=lambda a:a[0])
        states=[]
        seen={}
        for _,state in ranked:
            sig=(state[0],state[1],state[3],state[4])
            if seen.get(sig,0)>=2:
                continue
            seen[sig]=seen.get(sig,0)+1
            states.append(state)
            if len(states)==width:
                break
    roads.cache_clear()
    if not terminals:
        return []
    best={}
    for score,state in sorted(terminals,key=lambda x:x[0]):
        key=state[1],state[3],state[4]
        if key in best:
            continue
        sim=base.clone()
        ok=True
        for t,i,hops,mode in state[-1]:
            team=teamids[t]
            for pad in hops:
                if not sim.fixed_teleport(team,nodes[pad]):
                    ok=False
                    break
            if not ok:
                break
            if mode==1:
                ok=nodes[i] in sim.s.occupied_tiles
            elif mode==2:
                ok=sim.scroll_and_resolve(team,nodes[i])
            else:
                ok=sim.move_and_resolve(team,nodes[i])
            if not ok:
                break
        if ok and sim.eng.has_bagua(sim.s):
            m=dict(meta,variant=f"{meta['variant']}_tree{flavor}_{len(best)}",bagua_day=sim.s.day,
                   otm_at_bagua=sim.total_otm,wm_at_bagua=sim.wm_gained,camp_at_bagua=sim.camp_food_gained,
                   occ_at_bagua=len(sim.s.occupied_tiles),food_at_bagua=sim.s.food,scrolls_left=sim.s.teleport_scrolls,
                   pre_tax_exact=_compute_exact_prebagua_tax(mm,sim.lines),team_positions=[t.tile_id for t in sim.s.teams],
                   team_ap=[sim.team_ap_avail(t.team_id) for t in sim.s.teams])
            best[key]=(sim,m)
        if len(best)>=6:
            break
    return list(best.values())
