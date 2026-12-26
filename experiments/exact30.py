import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from functools import lru_cache
from math import fsum
import numpy as np
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.data_generation import dataset
from experiments.evaluation import metrics
from orderrc_core.orderrc import local_score, fit_order, exact_order_search

ROOT = Path(__file__).resolve().parents[1]


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit



def cycle_or_order(support):
    """Remove sources, then trace a cycle in the remaining graph."""
    remaining = (1 << len(support))-1
    order = []
    while remaining:
        j = next((i for i in indices(remaining) if not support[i] & remaining),None)
        if j is None:
            break
        order.append(j)
        remaining ^= 1<<j
    if not remaining:
        return [],order
    for j in indices(remaining):
        for i in indices(support[j] & remaining):
            if support[i] & (1<<j):
                return [(i,j),(j,i)],None
    path=[]
    j=next(indices(remaining))
    while j not in path:
        path.append(j)
        j=next(indices(support[j] & remaining))
    cycle = path[path.index(j):]
    return list(zip(cycle[1:]+cycle[:1],cycle)),None


def exact_sparse_dp(X, lam=0., max_states=250000):
    """Exact cycle-branching DP. No true graph is provided to the solver.
    F(A) minimizes the objective over DAGs using allowed parent masks A.
    Independent LP minima sum to a lower bound. If their support is acyclic
    they attain F(A). Otherwise every feasible DAG omits at least one edge
    of the selected cycle, so F(A) = min_e F(A without e) over that cycle.
    Only branches bounded by an attained feasible cost can be skipped.
    """
    d=X.shape[1]
    initial=tuple(((1<<d)-1) ^ (1<<j) for j in range(d))
    states=pruned=0

    @lru_cache(maxsize=None)
    def local(j,mask):
        S=list(indices(mask))
        value,beta=local_score(X,j,S,lam)
        return value,sum(1<<i for i,w in zip(S,beta) if w!=0.)

    def relaxation(A):
        values=[local(j,m) for j,m in enumerate(A)]
        return fsum(v for v,_ in values),[s for _,s in values]

    @lru_cache(maxsize=None)
    def dp(A):
        nonlocal states,pruned
        states+=1
        if states>max_states:
            raise RuntimeError('State budget reached. No exact result returned. Increase --max-states.')
        lower,support=relaxation(A)
        cycle,order=cycle_or_order(support)
        if not cycle:
            return lower,order
        children=[]
        for i,j in cycle:
            child=A[:j]+(A[j] ^ (1<<i),)+A[j+1:]
            children.append((relaxation(child)[0],child))
        best=float('inf')
        for bound,child in sorted(children):
            if bound>=best:
                pruned+=1
                continue
            cost,order=dp(child)
            if cost<best:
                best,best_order=cost,order
        return best,best_order

    cost,order=dp(initial)
    stats=dict(states=states,local_calls=local.cache_info().misses,
               reused_states=dp.cache_info().hits,pruned=pruned)
    dp.cache_clear()
    local.cache_clear()
    return order,cost,stats


def run(d=30,n=150,seed=0,check=False,max_states=250000,noise=0.):
    if not 3<=d<=30 or n<1 or (check and d>8):
        raise ValueError('Use 3 to 30 nodes, positive n and at most 8 nodes for --check.')
    if not np.isfinite(noise) or noise < 0:
        raise ValueError('Noise SD must be finite and nonnegative.')
    cfg=dict(n=n,k=1,p=.1,std=noise)
    X,C,B=dataset(d,seed,cfg)
    start=perf_counter()
    order,J,stats=exact_sparse_dp(X,max_states=max_states)
    W=fit_order(X,order,0.)
    seconds=perf_counter()-start
    assert sorted(order)==list(range(d)) and not np.tril(W[np.ix_(order,order)]).any()
    np.testing.assert_allclose(np.abs(X-X@W).sum(),J,atol=1e-6,rtol=1e-8)
    if check:
        _,baseline=exact_order_search(X,0.)
        np.testing.assert_allclose(baseline,J,atol=1e-7,rtol=1e-9)
    H=np.where(abs(W)>.09,W,0.)
    report=dict(d=d,seed=seed,**cfg,lam=0.,omega=.09,order=order,objective=J,loss=J/(2*n),
                seconds=seconds,**stats,checked_original=check)
    for name,v in zip('edges shd tpr fdr B_error C_error shock_tpr shock_fpr'.split(),metrics(X,H,B,C,.1)):
        report[name]=float(v) if np.isfinite(v) else None
    folder=ROOT/'results'/'exact30'/f'd{d}_n{n}_seed{seed}'
    if noise > 0:
        folder = folder.with_name(f"{folder.name}_std{noise}")
    folder.mkdir(exist_ok=True,parents=True)
    np.savez(folder/'matrices.npz',X=X,C=C,B_true=B,B_raw=W,B_est=H)
    result=json.dumps(report,indent=2)
    (folder/'result.json').write_text(result)
    print(result)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--noise',type=float,default=0.,help='Gaussian noise standard deviation')
    parser.add_argument('--n',type=int,default=150)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--d',type=int,default=30)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--max-states',type=int,default=250000)
    run(**vars(parser.parse_args()))
