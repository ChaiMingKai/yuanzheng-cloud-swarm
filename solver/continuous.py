"""Blind, full-season portfolio coupling crew dispatch to the residual sweep."""
from solver.sweep.global_milp import (
    MapModel,
    StrictZeroSeedGuard,
    compute_dual_ledger,
    coverage,
    default_steiner_configs,
    generate_prebagua_v9_portfolio,
    legalize_opening,
    mandatory_coverage_ok,
    mandatory_missing,
    ornament_coverage,
    output_directory,
    portfolio_estimate,
    matches_scenario,
    publication_rank,
    _json,
    macro_inventory,
    remaining_food,
    select_polygon,
    verify_and_save,
)
import argparse
import hashlib
import json
from pathlib import Path
from solver.core.model import scenario_snapshot

from solver.sweep.assignment import assignment
from solver.sweep.budget import trade_ears
from solver.sweep.corridors import smooth_trails
from solver.macro.dispatch import optimize_flights
from solver.opening.endpoints import endpoint_openings
from solver.sweep.factor import factor_paths
from solver.opening.joint_opening import joint_openings
from solver.macro.logistics import run_macro
from solver.macro.scorer import score_macro_state, select_diverse_macros
from solver.sweep.metric import metric_trails
from solver.sweep.region import improve_regions
from solver.sweep.replay import polish
from solver.macro.rethread import rethread
from solver.sweep.stitch import balance_budget, replay_ordered
from solver.macro.wings import components, high_tiles, net_positive_high_tiles


def record_measurements(output, report, playable_days=None):
    """Retain numerical witnesses for separate structural objectives across completed experiments."""
    path=output/'wall_measurements.json'
    board=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    scenario=report["scenario"]
    board={k:v for k,v in board.items() if v.get("scenario")==scenario}
    def record(name,row,rank,parameters=None):
        prior=board.get(name)
        if prior is None or tuple(prior['rank'])<rank or (
                tuple(prior['rank'])==rank and 'file' in row and 'file' not in prior['measurement']):
            board[name]=dict(rank=rank,measurement=row,scenario=scenario,
                             parameters=report['parameters'] if parameters is None else parameters)
    for m in report.get('macros',[]):
        if not m.get('sweep_eligible'):
            continue
        for name,rank in (
            ('fewest_macro_components',(-m['fresh']['components'],m['camp'],m['wm'])),
            ('least_pre_bagua_movement',(-m['pre_otm'],m['wm'],m['camp'])),
            ('most_macro_camp_food',(m['camp'],m['wm'],-m['otm'])),
            ('most_macro_merit',(m['wm'],m['camp'],-m['otm'])),
            ('most_macro_supply',(m['supply'],m['camp'],m['wm'])),
        ):
            record(name,m,rank)
    def record_sweep(r,parameters=None):
        if r.get('eligible'):
            record('least_full_route_movement',r,(-r['otm'],r['score'],-r['food']),parameters)
            record('highest_full_route_score',r,(r['score'],-r['food'],-r['otm']),parameters)
            for field in ('supply','camp','wm'):
                if field in r:
                    record('most_full_route_'+field,r,(r[field],r['score'],-r['otm']),parameters)
    for r in report.get('sweeps',[]):
        record_sweep(r)
    index=output/'champion.json'
    published=json.loads(index.read_text(encoding='utf-8')) if index.exists() else {}
    if matches_scenario(published,scenario):
        replay=published.get('route') or published['optimistic']
        values=published['audit']['opt']['gaps']
        expected_days = playable_days or published.get('playable_days') or replay.get('playable_days') or 90
        mand_ok = published.get(
            'mandatory_coverage_ok',
            all(v['taken'] == v['total'] for v in published['coverage'].values()),
        )
        complete = (replay['closed_days'] == expected_days)
        record_sweep(dict(file=replay['file'],score=replay['pure_exp'],food=replay['food_left'],eligible=complete,
                          otm=replay['total_otm_food'],wm=replay['war_merit_bonus'],camp=replay['camp_food'],
                          supply=values['supply']['actual_food']),published.get('search',{}).get('parameters',{}))
    _json(path,board)


def finish(start, seed, seconds, details, mode="full", price_rounds=0, exchanges=0,capacity=False,suffix=()):
    mm = start.mm
    targets = net_positive_high_tiles(mm, occupied=start.s.occupied_tiles)-start.s.occupied_tiles
    graph = mm.G.copy()
    graph.add_edges_from(mm.portal_pairs)
    cost = {u: (-start.eng._bagua_move_occ if u in start.s.occupied_tiles else
                -max(1.,2.+mm.post_cost[u]-mm.base_exp[u]/mm.marginal_ev_cutoff)) for u in graph}
    if mode=="polygon":
        selected,_=select_polygon(start,variant=seed,reserve=remaining_food(start) // 15)
        targets|=selected
        graph=mm.G.subgraph(targets).copy()
    elif mode=="islands":
        graph=mm.G.subgraph(targets).copy()
    paths, factor = factor_paths(graph,cost,targets,time_limit=seconds,seed=seed)
    if mode=="pruned":
        paths=[[u for u in p if u in targets] for p in paths]
        paths=[p for p in paths if p]
    trails, stitch = metric_trails(start,paths,seed=seed,toll=2.5,open_routes=True,three_opt=20)
    smooth_trails(start,trails,seed=seed,reserve=500,passes=4)
    improve_regions(start,trails,attempts=16,seed=seed,reserve=500)
    if price_rounds:
        from solver.sweep.sweep_pricing import refit_sweep
        trails=refit_sweep(start,trails,seed,price_rounds)
    budget = balance_budget(start,trails,reserve=450,respect_ap=capacity)
    choices = [(trails,None)]
    diff = budget["budget"]-budget["scheduled_cost"]
    for allowance in (diff+450,diff+370):
        options,stats = trade_ears(start,trails,allowance,seconds=seconds,extra_ap=budget['crew_ap_room'] if capacity else None)
        if options is not None:
            choices.append((options,stats))
    best = None
    coverage_repair = False
    for i,(tour,trade) in enumerate(choices):
        sim = start.clone()
        replay = replay_ordered(sim,tour)
        if tour is trails and not any(replay["remaining_steps"]) and not sim.eng.season_over(sim.s):
            # The engine compresses occupied paths and can use spare scrolls.
            # Its realized slack is the shared budget for the last exchange.
            slack=remaining_food(sim)
            ap_room={t.team_id:sim.team_ap_avail(t.team_id)+(mm.season_days-sim.s.day)*mm.d.season["daily_action_recovery"]
                     for t in sim.s.teams}
            for margin in (0,8):
                options,stats=trade_ears(start,tour,slack-margin,seconds=seconds,extra_ap=ap_room,
                                         depth=6 if margin==0 else 0)
                if options is not None:
                    choices.append((options,stats))
        if not sim.eng.season_over(sim.s):
            polish(sim,variant=seed)
        sim.close_remaining_days()
        absent = mandatory_missing(sim)
        eligible = sim.eng.season_over(sim.s) and sim.s.purchased_exp == mm.purchase_exp
        print("SWEEP", seed, sim.pure_exp(), sim.s.food, sim.total_otm, "eligible", eligible, "missing", absent, flush=True)
        rank = (
            eligible,
            sim.pure_exp(),
            coverage(sim)["merchants"]["taken"],
            ornament_coverage(sim)["taken"],
            -sim.s.food,
            -sim.total_otm,
            sim.camp_food_gained,
            sim.wm_gained,
        )
        if best is None or rank>best[0]:
            best=rank,sim,dict(details,sweep_variant=seed,sweep_cover=mode,replay=replay,budget=budget,
                              ear_exchange=trade,factor=factor,stitch=stitch)
        if i+1==len(choices) and not coverage_repair:
            coverage_repair=True
            incomplete = not mandatory_coverage_ok(best[1])
            if incomplete:
                missed = net_positive_high_tiles(mm) - best[1].s.occupied_tiles
                shortfall=sum(mm.post_cost[u] for u in missed)
                for extra in (shortfall,(3*shortfall+1)//2):
                    repaired={t:list(p) for t,p in trails.items()}
                    amended=balance_budget(start,repaired,reserve=450+extra,respect_ap=True)
                    if repaired!=trails:
                        choices.append((repaired,dict(coverage_reserve=extra,amended_budget=amended)))
    if exchanges and best[0][0]:
        from solver.sweep.sweep_pricing import realized_trails
        for iteration in range(exchanges):
            rank,incumbent,diagnostics=best
            actual=realized_trails(start,incumbent)
            if actual is None:
                break
            room={t.team_id:incumbent.team_ap_avail(t.team_id) for t in incumbent.s.teams}
            for margin in (0,48):
                tour,stats=trade_ears(start,actual,incumbent.s.food-margin,seconds=seconds,extra_ap=room,
                                      depth=6,windows=100 if margin==0 else 0)
                if tour is None:
                    continue
                sim=start.clone()
                replay=replay_ordered(sim,tour)
                if not sim.eng.season_over(sim.s):
                    polish(sim,variant=seed)
                sim.close_remaining_days()
                eligible = sim.eng.season_over(sim.s) and sim.s.purchased_exp == mm.purchase_exp
                new_rank = (
                    eligible,
                    sim.pure_exp(),
                    coverage(sim)["merchants"]["taken"],
                    ornament_coverage(sim)["taken"],
                    -sim.s.food,
                    -sim.total_otm,
                    sim.camp_food_gained,
                    sim.wm_gained,
                )
                print("REALIZED EXCHANGE",iteration,sim.pure_exp(),sim.s.food,sim.total_otm,eligible,flush=True)
                if new_rank>best[0]:
                    best=new_rank,sim,dict(diagnostics,realized_exchange=stats,exchange_round=iteration+1,replay=replay)
            if best[0]<=rank:
                break
    for days in suffix:
        from solver.macro.dispatch import replay_prefix
        checkpoint=mm.season_days-days+1
        if checkpoint<=start.s.day or checkpoint>=mm.season_days:
            continue
        incumbent=best[1]
        marker=f'Day{checkpoint}'
        if marker not in incumbent.lines:
            continue
        live=replay_prefix(incumbent,incumbent.lines[:incumbent.lines.index(marker)+1])
        if len(high_tiles(mm)-live.s.occupied_tiles)<5:
            continue
        tail_info=dict(details,rebuilt_from_day=checkpoint,parent_sweep_score=best[0][1])
        alternative=finish(live,seed+days,seconds,tail_info,'pruned',min(1,price_rounds),min(1,exchanges),True)
        if alternative[0]>best[0]:
            best=alternative
    return best


def search(args, season):
    from solver.core.scenario import options
    output = Path(args.out_dir) if args.out_dir else output_directory(season)
    output.mkdir(parents=True,exist_ok=True)
    with StrictZeroSeedGuard(output):
        mm = MapModel(season, args.purchase_exp, **options(args))
        scenario = scenario_snapshot(mm.eng, mm.purchase_exp)
        ledger = compute_dual_ledger(season, mm.purchase_exp, **mm.scenario.options())
        configs = default_steiner_configs()
        openings = generate_prebagua_v9_portfolio(mm,configs=[configs[i] for i in args.configs],
                                                   max_return=len(args.configs))
        if args.v10:
            from solver.opening.prebagua_advanced import (
                build_fork_split_openings,
                generate_prebagua_v10_portfolio,
            )
            openings.extend(generate_prebagua_v10_portfolio(mm, max_return=args.v10))
            openings.extend(build_fork_split_openings(mm, max_return=args.v10))
        if args.geometry:
            from solver.opening.openings import alternative_openings
            openings.extend(alternative_openings(mm,[configs[i] for i in args.configs],args.geometry))
        states = []
        candidates = []
        summary = []
        finals = []
        progress=output/'continuous_progress.json'
        digest=hashlib.sha256()
        module_dir=Path(__file__).parent
        for path in sorted(Path(__file__).resolve().parent.rglob('*.py')):
            digest.update(path.read_bytes())
        digest.update(repr(sorted((u,mm.post_cost[u],mm.pre_tax[u],mm.base_exp[u],mm.wm_bonus[u],
                                   mm.supply_save[u],sorted(mm.G[u])) for u in mm.G)).encode())
        digest.update(repr((sorted(mm.portal_pairs),mm.s1_end,mm.s2_end,mm.season_days,mm.d.season,
                            sorted(mm.wm_towers),sorted(mm.supply_towers),sorted(mm.badges),ledger['weekly_exp'])).encode())
        digest.update(json.dumps(scenario,sort_keys=True).encode())
        version=digest.hexdigest()
        if progress.is_file():
            last=json.loads(progress.read_text(encoding='utf-8'))
            if last.get('parameters')==vars(args) and last.get('search_digest')==version:
                finals=list(last.get('sweeps',[]))
        def checkpoint(status):
            _json(progress,dict(season=season,status=status,parameters=vars(args),search_digest=version,
                                macros=summary,sweeps=finals))
        prefix_metrics={}
        special = set(mm.wm_super_targets) | set(mm.camps) | dict(mm.wm_towers).keys() | dict(mm.supply_towers).keys()
        def add(sim, info):
            badges=set(mm.badges)
            for i,line in enumerate(sim.lines):
                p=line.split()
                if len(p)>=3 and p[0] in ("OCCUPY","TRAIN","TRADE","TELEPORT"):
                    badges.discard(int(p[2]))
                if not badges:
                    break
            prefix=tuple(sim.lines[:i+1])
            if prefix not in prefix_metrics:
                from solver.macro.dispatch import replay_prefix
                from solver.opening.steiner_milp import _compute_exact_prebagua_tax
                b=replay_prefix(sim,prefix)
                stock=macro_inventory(b)
                prefix_metrics[prefix]=dict(bagua=b.bagua_day,pre_otm=b.total_otm,
                                            pre_tax=_compute_exact_prebagua_tax(mm,list(prefix)),
                                            pre_wm_earned=b.wm_gained,pre_live_wm=stock['rem_wm'],
                                            pre_wm_ceiling=stock['wm_ceiling'],pre_scrolls=b.s.teleport_scrolls)
            info={**info,**prefix_metrics[prefix]}
            missing = special-sim.s.occupied_tiles
            fresh = set(mm.G)-sim.s.occupied_tiles
            shape = components(mm,fresh)
            high_shape = components(mm,high_tiles(mm)&fresh)
            readiness=macro_inventory(sim)
            scorer = score_macro_state(sim, ledger)
            estimate = scorer["portfolio_estimate"] if scorer is not None else portfolio_estimate(sim, ledger)
            scorer_fields = (
                dict(
                    scorer=scorer,
                    macro_score=scorer["score"],
                    pure_hv_components=scorer["pure_hv_components"],
                    s1_camps=scorer["s1_camps"],
                    s2_camps=scorer["s2_camps"],
                    s3_camps=scorer["s3_camps"],
                    bridge_drag_exp=scorer["bridge_drag_exp"],
                    parity_otm_food=scorer["parity_otm_food"],
                    parity_otm_exp=scorer["parity_otm_exp"],
                )
                if scorer is not None
                else {}
            )
            row = dict(estimate=round(estimate,2),
                       fractional_ceiling=round(estimate,2),**readiness,
                       day=sim.s.day,wm=sim.wm_gained,camp=sim.camp_food_gained,
                       supply=sim.supply_saved,otm=sim.total_otm,remaining=len(missing),
                       fresh=shape,high_value=high_shape,**scorer_fields,**info)
            summary.append(row)
            checkpoint("macro search")
            value = scorer["score"]
            states.append((value,sim,row))
        seen = set()
        for begin,meta in openings:
            legalize_opening(begin)
            choices = [(begin,meta)]
            if args.station:
                from solver.macro.tower import tower_openings
                choices.extend(tower_openings(begin,meta,args.station))
            if args.shortcuts:
                from solver.sweep.shortcuts import shortcut_openings
                choices.extend(shortcut_openings(begin,meta,args.shortcuts))
            if args.chains:
                from solver.opening.chain_search import chain_search
                origins=[None]
                if args.origins:
                    from solver.macro.dispatch import replay_prefix
                    from solver.opening.relay_origins import branch_origins
                    purchase=max(i for i,line in enumerate(begin.lines) if line.startswith('BUY_LEVEL '))
                    initial=replay_prefix(begin,begin.lines[:purchase+1])
                    def origin_key(s):
                        return frozenset(s.s.occupied_tiles),tuple(t.tile_id for t in s.s.teams)
                    prior={origin_key(initial)}
                    for alt in branch_origins(begin,args.origins+2):
                        key=origin_key(alt)
                        if key not in prior:
                            origins.append(alt)
                            prior.add(key)
                        if len(origins)>args.origins:
                            break
                more=[]
                for j,origin in enumerate(origins):
                    source_meta=dict(meta,variant=f"{meta['variant']}_birth{j}") if j else meta
                    for price in args.chain_merit:
                        more.extend(chain_search(begin,source_meta,starts=args.chains,iterations=args.iterations,
                                                 merit_weight=price,base=origin,contracts=args.carriers))
                for s,m in more:
                    print("CHAINS",season,m["variant"],s.s.day,s.total_otm,s.wm_gained,
                          m["wm_rem_at_bagua"],s.s.teleport_scrolls,flush=True)
                choices.extend(more)
            if args.joint:
                choices.extend(joint_openings(begin,meta,width=args.width,limit=args.joint))
            if args.endpoints:
                choices.extend(endpoint_openings(begin,meta))
            if args.release_badges:
                choices.extend(endpoint_openings(begin,meta,release=args.release_badges))
            if args.match_open:
                from solver.sweep.matching import matched_dispatch
                from solver.opening.steiner_milp import _compute_exact_prebagua_tax
                fitted=matched_dispatch(begin,alternatives=args.match_open,preserve_ends=True)
                for i,s in enumerate(fitted):
                    ms=dict(meta,variant=f"{meta['variant']}_matched{i}",bagua_day=s.bagua_day,
                            pre_tax_exact=_compute_exact_prebagua_tax(mm,s.lines),otm_at_bagua=s.total_otm)
                    choices.append((s,ms))
            for s,m in choices:
                sig = (tuple((t.tile_id,s.team_wm_remaining(t.team_id)) for t in s.s.teams),
                       s.s.day,s.wm_gained,s.total_otm,s.s.teleport_scrolls,frozenset(s.s.occupied_tiles))
                if sig not in seen:
                    seen.add(sig)
                    candidates.append((s,m))
        direct=candidates
        if args.templates:
            cheapest={}
            for s,m in candidates:
                key=m['variant'].split('_end')[0],s.s.teleport_scrolls
                cheapest[key]=min(s.total_otm,cheapest.get(key,s.total_otm))
            direct=[(s,m) for s,m in candidates if '_end' not in m['variant'] or
                    s.total_otm<=cheapest[m['variant'].split('_end')[0],s.s.teleport_scrolls]]
        if args.opening_limit and len(direct)>args.opening_limit:
            def prospects(pair):
                s,_=pair
                camps=set(mm.camps)-s.s.occupied_tiles
                pavers=[tm.tile_id for tm in s.s.teams if not s.team_has_wm(tm.team_id)]
                all_teams=[tm.tile_id for tm in s.s.teams]
                daily=mm.d.level_row(s.s.level)['daily_food']
                cliff_value=s.eng.camp_food(mm.s1_end)-s.eng.camp_food(min(mm.season_days,mm.s1_end+1))
                miss=0.
                for u in camps:
                    distance=min(mm.bfs_dist(pos,use_tp=True).get(u,len(mm.G)) for pos in (pavers or all_teams))
                    day=s.s.day+distance*110./daily+.15*distance/max(1,len(pavers))
                    miss+=max(0.,min(1.,(day-mm.s1_end+.5)/2.))*cliff_value
                return portfolio_estimate(s,ledger)-mm.marginal_ev_cutoff*miss+38*s.s.teleport_scrolls
            ranked=sorted(direct,key=prospects,reverse=True)
            inventory={}
            for pair in ranked:
                s,_=pair
                key=(frozenset(dict(mm.wm_towers).keys()-s.s.occupied_tiles),s.s.teleport_scrolls,
                     sum(s.team_has_wm(t.team_id) for t in s.s.teams))
                inventory.setdefault(key,pair)
            representatives=list(inventory.values())[:max(1,args.opening_limit//3)]
            chosen=representatives+ranked[:max(1,args.opening_limit//2)]
            chosen+=sorted(direct,key=lambda p:(p[0].total_otm+25*p[0].s.day,-prospects(p)))[:max(1,args.opening_limit//6)]
            unique={id(s):(s,m) for s,m in chosen+ranked}
            direct=list(unique.values())[:args.opening_limit]
        for s,m in direct:
            for mode in args.macro:
                live = s.clone()
                run_macro(live,variant=mode)
                info = dict(opening=m["variant"],bagua=s.s.day,pre_otm=s.total_otm,
                            pre_tax=m["pre_tax_exact"],macro=mode)
                add(live,info)
                inv_live = macro_inventory(live)
                if (inv_live["high_remaining"] == 0 and inv_live["camp_remaining"] == 0
                        and inv_live["unclaimed_wm"] == 0 and inv_live["unclaimed_supply"] == 0
                        and inv_live["rem_wm"] > 0):
                    from solver.macro.merit_tours import drain_residual_wm
                    drained = drain_residual_wm(live, max_charges=10)
                    if drained is not None:
                        add(drained, dict(info, refit='zero-stranded-wm drain'))
                if args.rescue and not inv_live['strategic_complete']:
                    from solver.macro.logistics import complete_remaining
                    repaired=complete_remaining(live)
                    if repaired is not None:
                        add(repaired,dict(info,refit='completed strategic jobs'))
            print("OPENING",season,m["variant"],s.s.day,s.total_otm,"best macro",
                  round(max((x[0] for x in states),default=0),1),flush=True)
        def leaders(n,diverse=False):
            if n<=0:
                return []
            if diverse:
                return select_diverse_macros(states, keep=n)
            unique = {}
            for candidate in sorted(states,key=lambda r:r[0],reverse=True):
                unique.setdefault(tuple(candidate[1].lines),candidate)
                if len(unique)==n:
                    break
            return list(unique.values())
        initial_leaders=leaders(max(args.reprice,args.couple))
        for _,s,row in initial_leaders[:args.reprice]:
            info={k:row[k] for k in ("opening","bagua","pre_otm","pre_tax","macro")}
            for f in (21,):
                alt=rethread(s,f,verbose=False)
                add(alt,dict(info,refit="landmarks"))
            alt=assignment(s,1,max(2.,args.seconds/2))
            add(alt,dict(info,refit="crew assignment"))
            alt=optimize_flights(s)
            add(alt,dict(info,refit="flight inventory"))
            if args.match:
                from solver.sweep.matching import matched_dispatch
                for j,alt in enumerate(matched_dispatch(s,alternatives=args.match)):
                    add(alt,dict(info,refit=f"integral crew cover {j}"))
            for wing in args.wings:
                alt=rethread(s,21,verbose=False,wing=wing,harvest=True)
                add(alt,dict(info,refit=f"wing rethread {wing}"))
            if args.merit:
                from solver.macro.merit_tours import merit_tours
                for design in args.merit:
                    trial=merit_tours(s,design)
                    if trial is not None:
                        add(trial[0],dict(info,refit=f"merit tours {design}",merit_stats=trial[1]))
            if args.camps:
                from solver.macro.deadlines import advance_camps
                for trial,edits in advance_camps(s,args.camps):
                    add(trial,dict(info,refit="camp deadline insertion",camp_relocations=edits))
            if args.forecast:
                from solver.sweep.overlap import forecast_wings
                alt=forecast_wings(s,args.seconds)
                add(alt,dict(info,refit="forecast sweep wings"))
            if args.pockets:
                from solver.sweep.pockets import protect_pockets
                for design in args.pockets:
                    alt,stats=protect_pockets(s,design)
                    add(alt,dict(info,refit=f"residual components {design}",pockets=stats))
            if args.supply:
                from solver.macro.supply import supply_handoffs
                alt,stats=supply_handoffs(s,ledger,args.supply)
                add(alt,dict(info,refit="supply handoff",handoffs=stats))
        if args.couple:
            from solver.opening.transplant import transplant
            templates=leaders(args.couple,diverse=True)
            if args.movement_template and states:
                low=min(states,key=lambda x:(x[2]['otm'],-x[0]))
                if all(low[1] is not item[1] for item in templates):
                    templates.append(low)
            for _,template,record in templates:
                choices=candidates
                if args.transfer_limit:
                    points=[]
                    for s,m in candidates:
                        points.append((portfolio_estimate(s,ledger),macro_inventory(s)['wm_ceiling'],-s.total_otm,
                                       -m['pre_tax_exact'],-s.s.day,s.s.teleport_scrolls,s.wm_gained,s.camp_food_gained))
                    scale=[max(1,max(v)-min(v)) for v in zip(*points)]
                    quality=lambda i:points[i][0]+4*points[i][4]
                    selected=[max(range(len(points)),key=quality)]
                    while len(selected)<min(args.transfer_limit,len(points)):
                        def separation(i):
                            return min(sum(((a-b)/d)**2 for a,b,d in zip(points[i],points[j],scale)) for j in selected)
                        selected.append(max((i for i in range(len(points)) if i not in selected),
                                            key=lambda i:(separation(i)+.30*points[i][0]/scale[0],quality(i))))
                    choices=[candidates[i] for i in selected]
                for s,m in choices:
                    if m["variant"]==record["opening"]:
                        continue
                    for flexible in (False,True):
                        combined=transplant(template,s,flexible=flexible)
                        if combined is not None:
                            info=dict(opening=m["variant"],bagua=s.s.day,pre_otm=s.total_otm,
                                      pre_tax=m["pre_tax_exact"],macro=record["macro"],
                                      reference_opening=record["opening"],flexible=flexible)
                            add(combined,info)
            coupled=[x for x in states if 'reference_opening' in x[2]]
            for _,s,row in sorted(coupled,key=lambda x:-x[0])[:args.couple]:
                info={k:row[k] for k in ('opening','bagua','pre_otm','pre_tax','macro','reference_opening','flexible')}
                add(optimize_flights(s),dict(info,refit='coupled flight inventory'))
                add(rethread(s,21,verbose=False),dict(info,refit='coupled landmarks'))
        if args.routing:
            from solver.opening.corridor_routing import route_corridor
            from solver.opening.relay_origins import branch_origins
            from solver.macro.rethread import _landmarks
            from solver.opening.transplant import splice_itinerary
            for _,template,row in leaders(args.routing):
                base=_landmarks(template,False,True)[0]
                origins=[None]+branch_origins(base,args.births) if args.births else [None]
                meta=dict(variant=row["opening"])
                for j,origin in enumerate(origins):
                    for new,m in route_corridor(base,meta,origin=origin,starts=args.routes):
                        trial=splice_itinerary(template,new)
                        if trial is not None:
                            info=dict(opening=m["variant"],bagua=new.s.day,pre_otm=new.total_otm,
                                      pre_tax=m["pre_tax_exact"],macro=row["macro"],crew_birth=j,
                                      parent_macro=row.get("refit","base"))
                            add(trial,info)
                            print("CORRIDOR",season,j,new.s.day,new.total_otm,trial.total_otm,trial.wm_gained,
                                  trial.camp_food_gained,round(portfolio_estimate(trial,ledger),1),flush=True)
                winner=leaders(1)[0]
                trial=optimize_flights(winner[1])
                add(trial,{k:v for k,v in winner[2].items() if k in
                           ("opening","bagua","pre_otm","pre_tax","macro","crew_birth","parent_macro")}|
                    {"refit":"corridor flight inventory"})
        if args.weave:
            from solver.macro.deadlines import weave_camps
            original=list(states)
            for _,s,row in leaders(max(2,args.keep),diverse=True):
                donors=[x for x in original if x[2]['camp']>row['camp']]
                donors.sort(key=lambda x:(x[2]['camp'],x[0]),reverse=True)
                used=set()
                for _,donor,donor_row in donors:
                    signature=donor_row['opening'],donor_row['macro']
                    if signature in used:
                        continue
                    used.add(signature)
                    combined=weave_camps(s,donor)
                    if combined is not None:
                        info={k:row[k] for k in ("opening","bagua","pre_otm","pre_tax","macro")}
                        add(combined,dict(info,refit="camp and merit itinerary merge",donor=signature))
                    if len(used)>=args.weave:
                        break
        if args.footprint:
            from solver.macro.footprint import shift_footprint
            for _,s,row in leaders(max(2,args.keep)):
                info={k:row[k] for k in ("opening","bagua","pre_otm","pre_tax","macro")}
                for design in args.footprint:
                    trial=shift_footprint(s,design)
                    if trial is not None:
                        alt,stats=trial
                        add(alt,dict(info,refit=f"deferred sweep gates {design}",parent_macro=row.get("refit","base"),footprint=stats))
                        print('FOOTPRINT',season,design,stats,'camp',alt.camp_food_gained,'WM',alt.wm_gained,flush=True)
        if args.supply_tours:
            from solver.macro.supply import supply_excursions
            for _,s,row in leaders(max(2,args.keep),diverse=True):
                info={k:row[k] for k in ("opening","bagua","pre_otm","pre_tax","macro")}
                best_score=best_savings=None
                for alt,stats in supply_excursions(s,args.supply_tours):
                    details=dict(info,refit="supply tour",supply_tour=stats,parent_macro=row.get('refit','base'))
                    add(alt,details)
                    print('SUPPLY TOUR',season,stats,alt.supply_saved,alt.camp_food_gained,alt.total_otm,flush=True)
                    if alt.supply_saved>s.supply_saved and macro_inventory(alt)['sweep_eligible']:
                        value=portfolio_estimate(alt,ledger)
                        if best_score is None or value>best_score[0]:
                            best_score=value,alt,details
                        if best_savings is None or (alt.supply_saved,value)>best_savings[0]:
                            best_savings=(alt.supply_saved,value),alt,details
                refitted=set()
                for proposal in (best_score,best_savings):
                    if proposal is None or id(proposal[1]) in refitted:
                        continue
                    _,alt,details=proposal
                    refitted.add(id(alt))
                    flown=optimize_flights(alt)
                    add(flown,dict(details,refit='supply tour with joint flights'))
        if args.calendar:
            from solver.macro.calendar import retime_camps
            for _,s,row in leaders(max(2,args.keep),diverse=True):
                info={k:row[k] for k in ("opening","bagua","pre_otm","pre_tax","macro")}
                for alt,design in retime_camps(s,args.calendar):
                    add(alt,dict(info,refit=f"crew calendar {design}",parent_macro=row.get("refit","base")))
        if args.time_beam:
            from solver.macro.calendar import calendar_beam
            for _,s,row in leaders(max(2,args.keep),diverse=True):
                alt=calendar_beam(s,args.time_beam)
                if alt is not None:
                    info={k:row[k] for k in ("opening","bagua","pre_otm","pre_tax","macro")}
                    add(alt,dict(info,refit="joint crew calendar",parent_macro=row.get('refit','base')))
        for _ in range(args.alternate):
            from solver.macro.calendar import retime_camps
            from solver.sweep.matching import matched_dispatch
            before=leaders(1)[0] if states else None
            if before is None:
                break
            for _,s,row in leaders(max(2,args.keep),diverse=True):
                info={k:row[k] for k in ("opening","bagua","pre_otm","pre_tax","macro")}
                candidates2=[optimize_flights(s)]+matched_dispatch(s,alternatives=2)
                for alt in candidates2:
                    add(alt,dict(info,refit="alternating dispatch",parent_macro=row.get('refit','base')))
                best=max(candidates2,key=lambda x:portfolio_estimate(x,ledger))
                for alt,design in retime_camps(best,args.calendar or 5):
                    add(alt,dict(info,refit=f"alternating calendar {design}",parent_macro=row.get('refit','base')))
            if leaders(1)[0][0]<=before[0]+.01:
                break
        if args.merit_tail or states:
            from solver.macro.merit_tours import drain_residual_wm
            for _,s,row in leaders(max(3,args.keep),diverse=True):
                if row['rem_wm']:
                    used=drain_residual_wm(s, max_charges=10)
                    if used is not None and used.wm_gained > s.wm_gained:
                        info={k:row[k] for k in ('opening','bagua','pre_otm','pre_tax','macro')}
                        add(used,dict(info,refit='residual merit tour',parent_macro=row.get('refit','base')))
        finalists=leaders(args.keep,diverse=True)
        seen_finals={tuple(s.lines) for _,s,_ in finalists}
        objectives={'movement':lambda r:-r['otm'],'opening':lambda r:-r['pre_otm'],
                    'components':lambda r:-r['fresh']['components'],'camp':lambda r:r['camp'],
                    'supply':lambda r:r['supply'],'merit':lambda r:r['wm']}
        for name in args.measure:
            if not states:
                break
            value,s,row=max(states,key=lambda x:(objectives[name](x[2]),x[0]))
            if tuple(s.lines) not in seen_finals:
                finalists.append((value,s,dict(row,selected_for=name)))
                seen_finals.add(tuple(s.lines))
        for _,start,details in finalists:
            print("FINALIST",season,details,flush=True)
            signature=hashlib.sha256('\n'.join(start.lines).encode()).hexdigest()
            for seed,cover in ((v,c) for c in args.cover for v in args.sweep):
                index=output/'champion.json'
                prior_rank=(-1,0,0,0,0,0,0)
                if index.exists():
                    previous=json.loads(index.read_text(encoding='utf-8'))
                    if matches_scenario(previous,scenario):
                        prior_rank=publication_rank(previous)
                if any(r.get('macro_digest')==signature and r['seed']==seed and r['cover']==cover and
                       (not r['eligible'] or prior_rank>=(r['score'],r.get('merchants',0),r.get('ornaments',0),-r['food'],-r['otm'],r['camp'],r['wm'])) for r in finals):
                    print('RESUMED completed sweep',season,seed,cover,flush=True)
                    continue
                rank,sim,diagnostics=finish(start,seed,args.seconds,details,cover,args.price_rounds,args.exchanges,args.capacity,args.suffix)
                if rank[0] and rank[1:]>prior_rank:
                    verify_and_save(sim,output,ledger,{**diagnostics,"parameters":vars(args)})
                finals.append({"score":sim.pure_exp(),"food":sim.s.food,"eligible":rank[0],"macro_digest":signature,
                               "merchants":coverage(sim)["merchants"]["taken"],"ornaments":ornament_coverage(sim)["taken"],
                               "otm":sim.total_otm,"wm":sim.wm_gained,"camp":sim.camp_food_gained,"supply":sim.supply_saved,
                               "seed":seed,"cover":cover,"macro":details})
                checkpoint("sweep search")
        report=dict(parameters=vars(args),macros=summary,sweeps=finals,scenario=scenario)
        previous_report=output/'continuous_search.json'
        if previous_report.exists():
            earlier=json.loads(previous_report.read_text(encoding='utf-8'))
            if earlier.get("scenario")==scenario:
                record_measurements(output,earlier,playable_days=mm.playable_days)
        record_measurements(output,report,playable_days=mm.playable_days)
        _json(output/"continuous_search.json",report)
        checkpoint("finished")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    from solver.core.scenario import add_options
    add_options(parser)
    parser.add_argument("--purchase-exp", type=int, default=19000)
    parser.add_argument("--out-dir")
    parser.add_argument("--season",type=int,nargs="+",required=True)
    parser.add_argument("--configs",type=int,nargs="+",default=[5,6,7,8,13,14,15,17,22,24])
    parser.add_argument("--v10",type=int,default=0,help="include top N universal v10 anti-leapfrog & fork-split openings")
    parser.add_argument("--opening-limit",type=int,default=0,help="diverse direct macro starts by camp access, inventory and opening movement")
    parser.add_argument("--geometry",type=int,nargs="*",default=[])
    parser.add_argument("--macro",type=int,nargs="+",default=[8,22,32,201,216,217,218,220,312,314,316,324,328,332,336,337,338,348,349,350],
                        help="macro dispatch variants (baseline + S2-deadline WingMacro 216..220 + P1 drain-aware 324..332 + S2 deadline 336..338 + Steiner 0-S3 348..350)")
    parser.add_argument("--rescue",action="store_true",help="finish outstanding strategic jobs from the last productive capture")
    parser.add_argument("--width",type=int,default=64)
    parser.add_argument("--joint",type=int,default=2)
    parser.add_argument("--chains",type=int,default=0)
    parser.add_argument("--origins",type=int,default=0,help="alternative physical Day 1 crew births for joint chain scheduling")
    parser.add_argument("--carriers",type=int,choices=(0,1,2),default=0,help="jointly route opening crews with reserved tower and badge assignments")
    parser.add_argument("--chain-merit",type=float,nargs="+",default=[0.],
                        help="price the replayable merit ceiling of an opening in food equivalents")
    parser.add_argument("--station",type=int,default=0,help="tower insertions in blind unbuffed openings")
    parser.add_argument("--shortcuts",type=int,default=0,help="build shared physical shortcuts across costly badge transfers")
    parser.add_argument("--iterations",type=int,default=60 * 40)
    parser.add_argument("--wings",type=int,nargs="*",default=[1],
                        help="wing rethread designs, with design 1 when supplied without numbers")
    parser.add_argument("--no-wings",action="store_true",help="skip wing rethreading")
    parser.add_argument("--merit",type=int,nargs="*",default=[12,13,15],
                        help="merit tour designs (>=12 drain-aware + rem_wm==0; >=14 adds wing-aware rethread; pass bare --merit to disable)")
    parser.add_argument("--merit-tail",action="store_true",help="redeem residual merit on connected fresh battles before the sweep")
    parser.add_argument("--match",type=int,default=1)
    parser.add_argument("--match-open",type=int,default=0)
    parser.add_argument("--couple",type=int,default=0)
    parser.add_argument("--transfer-limit",type=int,default=0,help="number of distinct opening inventories to transfer each complete template onto")
    parser.add_argument("--movement-template",action="store_true",help="also transfer the lowest-movement complete strategic itinerary")
    parser.add_argument("--camps",type=int,default=4)
    parser.add_argument("--calendar",type=int,default=0,help="shared-food crew schedules for the same physical occupations")
    parser.add_argument("--weave",type=int,default=0,help="merge high-camp and high-merit itineraries from independently generated macros")
    parser.add_argument("--time-beam",type=int,default=0,help="labels for joint crew calendars with state-dependent occupied roads")
    parser.add_argument("--footprint",type=int,nargs="*",default=[],help="defer physical macro cuts and sweep adjacent small components in stride")
    parser.add_argument("--templates",action="store_true")
    parser.add_argument("--forecast",action="store_true")
    parser.add_argument("--pockets",nargs="*",type=int,default=[])
    parser.add_argument("--supply",type=int,default=0)
    parser.add_argument("--supply-tours",type=int,nargs="*",default=[],help="price cross-zone supply walks with a return to the next real job")
    parser.add_argument("--cover",nargs="+",choices=("full","pruned","islands","polygon"),default=["full","pruned"])
    parser.add_argument("--routing",type=int,default=1)
    parser.add_argument("--routes",type=int,default=5)
    parser.add_argument("--births",type=int,default=2)
    parser.add_argument("--price-rounds",type=int,default=2)
    parser.add_argument("--exchanges",type=int,default=0,help="reoptimize the food budget on the engine's realized full sweep")
    parser.add_argument("--capacity",action="store_true",help="reserve sufficient crew actions when buying optional sweep tiles")
    parser.add_argument("--suffix",type=int,nargs="*",default=[],help="reoptimize these final-day windows from their actual live crew and food state")
    parser.add_argument("--endpoints",action="store_true")
    parser.add_argument("--release-badges",type=int,default=0,help="joint final badge assignments with optional unbuffed captures")
    parser.add_argument("--alternate",type=int,default=0,help="alternate physical crew assignment, scroll inventory and crew calendar")
    parser.add_argument("--reprice",type=int,default=3)
    parser.add_argument("--keep",type=int,default=24,help="diverse macro finalists to sweep via select_diverse_macros")
    parser.add_argument("--measure",nargs="*",choices=('movement','opening','components','camp','supply','merit'),default=[],
                        help="also finish eligible macros that lead a measured structural objective")
    parser.add_argument("--sweep",type=int,nargs="+",default=[2])
    parser.add_argument("--seconds",type=float,default=8.)
    args=parser.parse_args()
    args.wings=[] if args.no_wings else (args.wings or [1])
    for season in args.season:
        search(args,season)


if __name__ == "__main__":
    main()
