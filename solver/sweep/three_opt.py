"""Three-edge tour exchanges using physical-neighbor candidate sets."""
import numpy as np
from numba import njit


@njit(cache=False)
def improve(initial,cost,near,rounds,seed):
    np.random.seed(seed)
    best=initial.copy()
    order=initial.copy()
    n=len(order)
    best_cost=0.
    for i in range(n):
        best_cost+=cost[order[i-1],order[i]]
    current=best_cost
    positions=np.zeros(len(cost),np.int32)
    for run in range(rounds):
        for i in range(n):
            positions[order[i]]=i
        gain=.00001
        cut=(0,0,0,0)
        for i in range(n):
            a,b=order[i],order[(i+1)%n]
            if cost[a,b]<.0001:
                continue
            for length in range(1,n-1):
                j=(i+length)%n
                c,d=order[j],order[(j+1)%n]
                base=cost[a,b]+cost[c,d]
                for u in (a,b,c,d):
                    for v in near[u]:
                        for offset in (0,1):
                            k=(positions[v]-offset)%n
                            span=(k-i)%n
                            if span<=length or span>=n-1:
                                continue
                            e,f=order[k],order[(k+1)%n]
                            credit=base+cost[e,f]
                            savings=(credit-cost[a,c]-cost[b,e]-cost[d,f],
                                     credit-cost[a,d]-cost[e,b]-cost[c,f],
                                     credit-cost[a,e]-cost[d,b]-cost[c,f],
                                     credit-cost[a,d]-cost[e,c]-cost[b,f])
                            for mode in range(4):
                                if savings[mode]>gain:
                                    gain=savings[mode]
                                    cut=i,length,span,mode
        if gain>.00001:
            i,length,span,mode=cut
            r=np.roll(order,-i)
            ablock=r[1:length+1]
            bblock=r[length+1:span+1]
            if mode==0:
                middle=np.concatenate((ablock[::-1],bblock[::-1]))
            elif mode==1:
                middle=np.concatenate((bblock,ablock))
            elif mode==2:
                middle=np.concatenate((bblock[::-1],ablock))
            else:
                middle=np.concatenate((bblock,ablock[::-1]))
            order=np.concatenate((r[:1],middle,r[span+1:]))
            current-=gain
            if current<best_cost-.00001:
                best_cost=current
                best=order.copy()
        else:
            if run+2>=rounds or n<16:
                break
            r=np.roll(best,np.random.randint(0,n))
            i=np.random.randint(1,n//4)
            j=np.random.randint(n//4,n//2)
            k=np.random.randint(n//2,3*n//4)
            l=np.random.randint(3*n//4,n)
            order=np.concatenate((r[:i],r[k:l],r[j:k],r[i:j],r[l:]))
            current=0.
            for j in range(n):
                current+=cost[order[j-1],order[j]]
    return best,best_cost
