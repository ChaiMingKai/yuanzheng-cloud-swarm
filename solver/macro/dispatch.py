"""Time-dependent label search for reassigning a generated macro's occupations.

For a fixed occupation order the owned road network at every decision is known.
One reverse shortest-path tree prices transfers from *all* candidate team
positions. Labels carry each team's AP, buffs and location, shared food and
scrolls. Only the retained labels are expanded. The winner is replayed using
the ordinary SimSession entry points before it can enter the sweep search.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from math import inf

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import apply_buy_level, parse_txt_route_actions
from solver.core.model import SimSession
from solver.core.transitions import apply_record


def replay_prefix(source,lines, *, named_moves=False):
    sim = SimSession(source.mm)
    if named_moves:
        # Search only. Public verification always builds a full movement model.
        from solver.core.named_moves import use_named_moves
        use_named_moves(sim)
    sim.lines = list(lines)
    for act in parse_txt_route_actions(sim.lines):
        kind, team = act["kind"], act.get("team_id")
        u = act.get("target_tile_id")
        prior = sim.s
        after, res = apply_record(sim.eng, prior, act)
        if kind == "BUY_LEVEL":
            sim.s = after
            sim.purchased = after.purchased_exp
            continue
        if kind=="MOVE":
            sim.total_otm += (res.food_spent if u in prior.occupied_tiles else
                              max(0,res.food_spent-sim.eng.move_food_cost(prior,u)))
        if kind in ("OCCUPY","TRAIN","TRADE"):
            if sim.team_has_supply(team):
                sim.supply_saved+=sim.mm.supply_save[u]
            if u in sim.mm.camps:
                sim.camp_food_gained += res.state.food-prior.food+res.food_spent
            if res.breakdown:
                sim.wm_gained += res.breakdown.war_merit_bonus_exp
            if not sim.eng.has_bagua(prior) and sim.eng.has_bagua(res.state):
                sim.bagua_day=prior.day
        if kind=="PATROL":
            sim.patrolled_today=True
        elif kind=="END_DAY":
            sim.rollover_food += res.state.food - prior.food
            sim.patrolled_today=False
        sim.s=res.state
    return sim


def _day_two(source):
    end=source.lines.index("END_DAY")
    return replay_prefix(source,source.lines[:end+1]+["Day2"])


def _roads(mm, occupied, gates, step, hop_price):
    """Reverse Dijkstra with a separate physical food and portal count."""
    labels={u:(0.,0,0) for u in gates}
    next_step={}
    queue=[(0.,0,0,u) for u in gates]
    heapq.heapify(queue)
    while queue:
        score,food,hops,u=heapq.heappop(queue)
        if labels[u]!=(score,food,hops):
            continue
        for v in mm.G[u]:
            if v not in occupied:
                continue
            state=score+step,food+step,hops
            if state<labels.get(v,(inf,0,0)):
                labels[v]=state
                next_step[v]=u
                heapq.heappush(queue,(*state,v))
        v=mm.portals.get(u)
        if v in occupied:
            state=score+hop_price,food,hops+1
            if state<labels.get(v,(inf,0,0)):
                labels[v]=state
                next_step[v]=u
                heapq.heappush(queue,(*state,v))
    return labels,next_step


@dataclass
class Event:
    tile:int
    portal:bool
    base_move:int
    base_challenge:int
    ap:int
    roads:list
    actor:int
    occupied:frozenset

    def flight(self, initial, team, src):
        if self.portal or src not in self.occupied:
            return False
        probe = initial.s.clone()
        probe.occupied_tiles = set(self.occupied)
        probe.team(team).tile_id = src
        return self.tile in initial.eng.flying_targets(probe, team)


def _events(source,initial):
    mm=source.mm
    owned=set(initial.s.occupied_tiles)
    events=[]
    for a in parse_txt_route_actions(source.lines[source.lines.index("END_DAY")+1:]):
        kind=a["kind"]
        if kind not in ("OCCUPY","TRADE","TRAIN","TELEPORT"):
            continue
        u=a["target_tile_id"]
        if u in owned:
            continue
        portal=kind=="TELEPORT"
        entrance = mm.portals[u] if portal else u
        gates = owned.intersection(mm.G[entrance])
        bagua=mm.badge_set<=owned
        step=initial.eng._bagua_move_occ if bagua else initial.eng._move_occupied
        move=initial.eng._bagua_move_unocc if bagua else initial.eng._move_unoccupied
        effects=bool(initial.eng.policy.fixed_teleport.strategic_buff_counts_consumed)
        roads=[_roads(mm,owned,gates,step,.03)]
        if effects and any(a in owned and b in owned for a,b in mm.portal_pairs):
            roads.append(_roads(mm,owned,gates,step,160.))
        ch=mm.post_cost[u]+(0 if bagua else mm.pre_tax[u])-move
        ap=int(mm.d.occupy_action_cost(mm.d.tiles[u]).get("value") or 0)
        events.append(Event(u,portal,move,0 if portal else ch,0 if portal else ap,roads,a["team_id"],frozenset(owned)))
        owned.update((u, entrance))
    if owned!=source.s.occupied_tiles:
        raise ValueError("Macro event extraction lost an occupied tile")
    return events


def _set(values, i, x):
    return values[:i]+(x,)+values[i+1:]


def optimize_flights(source, *, tail_price=32., min_scrolls=0):
    """Exact scroll/road DP for a fixed generated assignment and occupation order.

    Capturing the same tile leaves the team at the same position under either
    movement family. The road network and each team's origins can therefore be
    precomputed independently of the scroll decisions. Buff inventories are
    kept in the label so that skipping a fixed portal is priced correctly.
    A follow-on job can reserve its required scroll inventory with min_scrolls.
    If its reservation cannot be replayed, the caller receives the source.
    """
    mm=source.mm
    initial=_day_two(source)
    if initial.s.unlocked_team_ids != source.s.unlocked_team_ids:
        return source
    events=_events(source,initial)
    teams=initial.s.teams
    team_index={t.team_id:i for i,t in enumerate(teams)}
    pos=[t.tile_id for t in teams]
    wt=dict(mm.wm_towers)
    st=dict(mm.supply_towers)
    refill=set(mm.scroll_bosses)
    max_bank=mm.d.movement_rules["teleport_scroll"]["max_per_season"]
    debit=int(bool(initial.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    rho=mm.marginal_ev_cutoff
    start=(initial.s.teleport_scrolls,tuple(t.buff_remaining("战勋") for t in teams),
           tuple(t.buff_remaining("兵粮") for t in teams))
    states={start:(0.,b"")}
    for event in events:
        t=team_index[event.actor]
        u=event.tile
        transitions=[]
        for method,(roads,_) in enumerate(event.roads):
            if pos[t] in roads:
                _,cost,hops=roads[pos[t]]
                value=(event.base_move+cost,(event.portal+hops)*debit)
                if not any((c,h)==value for _,c,h in transitions):
                    transitions.append((method,*value))
        if event.flight(initial,event.actor,pos[t]):
            transitions.append((2,0,0))
        next_states={}
        for (bank,wm,sup),(score,trace) in states.items():
            for method,cost,hops in transitions:
                if method==2 and not bank:
                    continue
                w=max(0,wm[t]-hops)
                s=max(0,sup[t]-hops)
                reward=(mm.wm_bonus[u] if w and not event.portal else 0)
                discount=mm.supply_save[u] if s and not event.portal else 0
                balance=score+reward+rho*(discount-cost)
                new_bank=min(max_bank,bank-int(method==2)+int(u in refill))
                new_w=_set(wm,t,max(0,w-int(not event.portal))+wt.get(u,0))
                new_s=_set(sup,t,max(0,s-int(not event.portal))+st.get(u,0))
                key=new_bank,new_w,new_s
                if key not in next_states or balance>next_states[key][0]:
                    next_states[key]=balance,trace+bytes([method])
        if not next_states:
            return source
        states=next_states
        pos[t]=u
    order=sorted((k for k in states if k[0]>=min_scrolls),
                 key=lambda k:states[k][0]+tail_price*k[0]+sum(k[1])*mm.max_normal_wm,reverse=True)
    top=None
    value=-inf
    for key in order[:3]:
        sim=initial.clone()
        for event,method in zip(events,states[key][1]):
            t,u=event.actor,event.tile
            if method==2:
                if not sim.scroll_and_resolve(t,u):
                    break
                continue
            v=sim.s.team(t).tile_id
            parent=event.roads[method][1]
            while v in parent:
                nxt=parent[v]
                if mm.portals.get(v)==nxt:
                    if not sim.fixed_teleport(t,v):
                        raise RuntimeError("A planned occupied portal hop could not be replayed")
                v=nxt
            ok=(sim.fixed_teleport(t,mm.portals[u]) if event.portal else sim.move_and_resolve(t,u))
            if not ok:
                break
        else:
            if sim.s.occupied_tiles!=source.s.occupied_tiles or sim.s.teleport_scrolls<min_scrolls:
                continue
            real=(sim.wm_gained+rho*(sim.s.food-sim.s.day*mm.d.level_row(sim.s.level)["daily_food"])
                  +tail_price*sim.s.teleport_scrolls)
            if real>value:
                value,top=real,sim
    return top if top is not None else source


def redispatch(source, *, width=60, flavor=0):
    mm=source.mm
    initial=_day_two(source)
    if initial.s.unlocked_team_ids != source.s.unlocked_team_ids:
        return source
    events=_events(source,initial)
    teams=initial.s.teams
    ids=[t.team_id for t in teams]
    camp=set(mm.camps)
    refill=set(mm.scroll_bosses)
    wm_add=dict(mm.wm_towers)
    sup_add=dict(mm.supply_towers)
    swift_add=dict(mm.swift_towers)
    cap=int(mm.d.season["max_action_storage"])
    gain=int(mm.d.season["daily_action_recovery"])
    scroll_cap=int(mm.d.movement_rules["teleport_scroll"]["max_per_season"])
    hop_debit=int(bool(initial.eng.policy.fixed_teleport.strategic_buff_counts_consumed))
    daily=mm.d.level_row(initial.s.level)["daily_food"]
    rho=mm.marginal_ev_cutoff
    camp_rewards={i:initial.eng.camp_food(i) or 0 for i in range(1,mm.season_days+1)}
    def buff(name):
        return tuple(t.buff_remaining(name) for t in teams)
    # Positions, AP, WM, supply, swift, scrolls, day, food, earned WM, decisions.
    states=[(tuple(t.tile_id for t in teams),tuple(t.action_times for t in teams),
             buff("战勋"),buff("兵粮"),buff("迅疾"),initial.s.teleport_scrolls,initial.s.day,
             initial.s.food,initial.wm_gained,b"")]
    left_high=sorted((mm.wm_bonus[e.tile] for e in events if e.tile in mm.wm_super_targets),reverse=True)
    future_wm=sum(wm_add.get(e.tile,0) for e in events)
    for j,event in enumerate(events):
        u=event.tile
        if u in mm.wm_super_targets:
            left_high.remove(mm.wm_bonus[u])
        future_wm-=wm_add.get(u,0)
        future_value=[0]
        for bonus in left_high+[mm.max_normal_wm]*(1+sum(wm_add.values())):
            future_value.append(future_value[-1]+bonus)
        dedup={}
        flights = {}
        for pos,ap,wm,sup,swift,bank,day,food,wm_exp,trace in states:
            for t,src in enumerate(pos):
                choices=[]
                last=None
                for method,(road,_) in enumerate(event.roads):
                    if src not in road:
                        continue
                    _,travel,hops=road[src]
                    if last==(travel,hops):
                        continue
                    choices.append((method,travel+event.base_move,(hops+event.portal)*hop_debit))
                    last=travel,hops
                if bank and (t, src) not in flights:
                    flights[t, src] = event.flight(initial, ids[t], src)
                if bank and flights[t, src]:
                    choices.append((2,0,0))
                for method,travel,spent in choices:
                    w=max(0,wm[t]-spent)
                    s=max(0,sup[t]-spent)
                    fast=max(0,swift[t]-spent)
                    action=event.ap if not fast else 0
                    cost=travel+event.base_challenge-(mm.supply_save[u] if s and not event.portal else 0)
                    delay=max(0,(cost-food+daily-1)//daily,(action-ap[t]+gain-1)//gain)
                    when=day+delay
                    if when>mm.season_days:
                        continue
                    aps=tuple(min(cap,a+delay*gain) for a in ap) if delay else ap
                    aps=_set(aps,t,min(cap,aps[t]-action+int(u in camp)))
                    cash=food+delay*daily-cost+(camp_rewards[when] if u in camp else 0)
                    wb=_set(wm,t,max(0,w-int(not event.portal))+wm_add.get(u,0))
                    sb=_set(sup,t,max(0,s-int(not event.portal))+sup_add.get(u,0))
                    fb=_set(swift,t,max(0,fast-int(not event.portal))+swift_add.get(u,0))
                    nb=min(scroll_cap,bank-int(method==2)+int(u in refill))
                    xp=wm_exp+(mm.wm_bonus[u] if w and not event.portal else 0)
                    locations=_set(pos,t,u)
                    remaining_wm=min(len(future_value)-1,future_wm+sum(wb))
                    merit=xp+future_value[remaining_wm]
                    value=(cash-when*daily)*rho+merit+sum(sb)*rho*(46+flavor%3*3)
                    value+=nb*(25+20*(flavor%4)) + .3*sum(aps)
                    if j+1<len(events):
                        near=events[j+1].roads[0][0]
                        value-=rho*.58*min((near.get(v,(0,250,0))[1] for v in locations),default=0)
                    if when>mm.s1_end and any(ev.tile in camp for ev in events[j+1:j+9]):
                        value-=min(5,when-mm.s1_end)*1.5
                    key=(locations,wb,sb,fb,nb,when,tuple(x//3 for x in aps))
                    if key not in dedup or value>dedup[key][0]:
                        choice=3*t+method
                        dedup[key]=(value,(locations,aps,wb,sb,fb,nb,when,cash,xp,trace+bytes([choice])))
        if not dedup:
            return source
        ranked=heapq.nlargest(width,dedup.values(),key=lambda rec:rec[0])
        states=[state for _,state in ranked]
    # Replay through the sealed engine. Capture times, resources and rewards
    # used below are all produced by that replay, including merchant CP gates.
    champion=None
    best=-inf
    for state in states[:min(4,len(states))]:
        sim=initial.clone()
        for event,code in zip(events,state[-1]):
            t,method=divmod(code,3)
            team=ids[t]
            if method==2:
                if not sim.scroll_and_resolve(team,event.tile):
                    break
                continue
            start=sim.s.team(team).tile_id
            parents=event.roads[method][1]
            v=start
            ok=True
            while v in parents:
                w=parents[v]
                if mm.portals.get(v)==w and not sim.fixed_teleport(team,v):
                    ok=False
                    break
                v=w
            if not ok:
                break
            if event.portal:
                ok=sim.fixed_teleport(team,mm.portals[event.tile])
            else:
                ok=sim.move_and_resolve(team,event.tile)
            if not ok:
                break
        else:
            if sim.s.occupied_tiles==source.s.occupied_tiles:
                value=sim.wm_gained+rho*(sim.s.food-daily*sim.s.day)
                value+=sum(sim.team_wm_remaining(t) for t in ids)*mm.max_normal_wm
                if value>best:
                    best,champion=value,sim
    return champion if champion is not None else source
