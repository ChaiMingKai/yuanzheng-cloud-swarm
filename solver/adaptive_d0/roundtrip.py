"""Reprice an undirected late sweep with a guarded, still-fresh portal excursion.

Never add the portal to the initial state. Keep its edges in the model at their
original multiplicities and require the same local sequence after threading.
Other operators may still propose an entirely different set of gates.
"""
from __future__ import annotations
from collections import Counter
from itertools import pairwise
from time import perf_counter
from random import Random
from solver.alternative.undirected import Mosaic,neighborhoods
from solver.alternative.patch_bank import Inventory
from solver.alternative.fourth_circuit import dispatch,report
from solver.alternative.recombine import materialize,value
from solver.sweep.stitch import sweep_ap_room, projected_cost
from solver.sweep.sweep_pricing import realized_trails

def corridors(m,paths,old):
    obligations=[]
    for t,p in paths.items():
        stack={}
        for i,(a,b) in enumerate(pairwise(p)):
            if m.portals.get(a)!=b or (a in old and b in old):continue
            if (b,a) in stack:
                k=stack.pop((b,a))
                obligations.append(tuple(p[max(k-1,0):i+3]))
            else:stack[a,b]=i
        if stack:return None
    return obligations

def preserves(paths,contracts):
    for block in contracts:
        if not any(tuple(p[i:i+len(block)])==block for p in paths.values() for i,v in enumerate(p) if v==block[0]):
            return False
    return True

class Bank(Inventory):
    def __init__(self,base,paths,guard):
        self.guard=guard
        super().__init__(base,paths)
        self.allowed.difference_update(guard)
    def offer(self,removed,added,ends=(),*,tolerance=7.):
        removed=list(removed);added=list(added)
        if any(x in self.guard or y in self.guard for x,y in removed+added):return
        return super().offer(removed,added,ends,tolerance=tolerance)

def search(base,incumbent,paths,args,deadline,log):
    seed=args['seed'];rng=Random(seed)
    model=args['kind']
    contracts=corridors(base.mm,paths,base.s.occupied_tiles)
    if contracts is None:return incumbent,dict(skip='unpaired')
    guard={v for row in contracts for v in row}
    log('guard',len(contracts),len(guard),[len(b) for b in contracts])
    history=[];stats=Counter();records=[];pool=None
    current=paths;keep=paths;best_metric=value(base,paths)
    initial=incumbent.pure_exp()
    visited=set()
    def rank(z):return (z.pure_exp(),z.s.food,-z.total_otm)
    for k in range(240):
        remaining=deadline-perf_counter()
        if remaining<3:break
        tic=perf_counter()
        if not k%5:current=keep;pool=None
        info=[];trials=[]
        hard=k%5 in (1,2,4)
        if model=='mosaic':
            cells,mode=neighborhoods(base,current,k,rng)
            cells-=guard
            # Occasionally search the expensive portions and both sides at once.
            if k%11==4:
                near={u for u in guard}
                for _ in range(4):near.update(v for u in list(near) for v in base.mm.G[u])
                cells|=near-guard
            cfg=Mosaic(base,current,cells,rng.randrange(2**29),hard=hard,toll=rng.choice([.5,2.,6.,12.]),
                       max_changes=None if k%3==0 else rng.randint(38,135))
            budget=min(max(1.,len(cells)*.023),23.,max(.20,deadline-perf_counter()-1))
            try:
                for trial in cfg.solutions(rng,budget,info,history):
                    if preserves(trial,contracts):trials.append(trial)
                    else:stats['changed_portal']+=1
            except AssertionError as e:
                stats['inconsistent_price_or_walk']+=1
                if stats['inconsistent_price_or_walk']==1:log('invalid proposal',repr(e))
        else:
            mode='bank'
            if pool is None:
                pool=Bank(base,current,guard)
                pool.segments()
            if k%3!=2:pool.ribbons(rng,depth=rng.choice([8,13,16,20]))
            options=pool.sample(rng,limit=rng.choice([450,730,1150,1750]))
            if not options:break
            stats['sampled']+=len(options)
            try:
                for trial,item in pool.plan(rng,options,seconds=min(12.,max(.1,deadline-perf_counter()-2)),strict=hard):
                    info.append(item)
                    if not trial:continue
                    if preserves(trial,contracts):trials.append(trial)
                    else:stats['changed_portal']+=1
            except ArithmeticError as e:
                stats['inconsistent_price_or_walk']+=1
                if stats['inconsistent_price_or_walk']==1:log('invalid price',repr(e))
        stats.update(models=1,solutions=len(info),proposals=len(trials))
        for trial in trials:
            if perf_counter()+.65>deadline:break
            key=tuple(tuple(p) for t,p in sorted(trial.items()))
            if key in visited:continue
            visited.add(key)
            merit=value(base,trial)
            if merit>=best_metric or merit>=best_metric-rng.uniform(0,30):
                current=trial;pool=None
            if merit>best_metric:keep=trial;best_metric=merit
            if min(sweep_ap_room(base,trial).values())<-2:continue
            price=report(base,trial)
            stats['tested']+=1
            if price['food']>=0 and price['food']<90:
                z,res=materialize(base,trial,seed+k)
                if rank(z)>rank(incumbent):
                    incumbent=z;log.offer(z,'guarded replay')
            elif perf_counter()+4<deadline:
                z,res=dispatch(base,incumbent,trial,seed+k,log,hard=k%5==3)
                if rank(z)>rank(incumbent):incumbent=z
            else:break
            stats['replays']+=1
            records.append([k,mode,round(merit,3),price['food'],round(perf_counter()-tic,3),incumbent.pure_exp(),incumbent.s.food])
            if incumbent.pure_exp()>initial and not k%4:
                warm=realized_trails(base,incumbent)
                if warm and preserves(warm,contracts):
                    keep=current=warm;pool=None;best_metric=value(base,warm)
        if not k%3 or len(trials):log('guarded',k,mode,dict(stats),round(perf_counter()-tic,2),rank(incumbent))
    return incumbent,dict(rows=records,stats=dict(stats),unique=len(visited))

