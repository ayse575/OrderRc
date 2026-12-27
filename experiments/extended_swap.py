"""Paired comparison on archived initial permutations. Run python -m experiments.extended_swap."""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from experiments.evaluation import metrics
from experiments.benchmark import FIELDS
from orderrc_core.orderrc import local_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'extended_swap_r2'


def source(d):
    return ROOT/'results'/'multistart'/f'reference{d}_n500'


@lru_cache(None)
def data(d):
    with np.load(source(d)/'matrices.npz') as f:
        return f['X'],f['C'],f['B_true']


def extended_swap(X,initial,radius=2,tol=1e-8,*,insertion=False):
    d=X.shape[1]
    order=list(initial)
    assert sorted(order)==list(range(d)) and radius in (1,2)
    @lru_cache(None)
    def score(j,parents):
        return local_score(X,j,parents,0.)
    def block(prefix,segment):
        parents=list(prefix)
        vals=[]
        for j in segment:
            vals.append(score(j,tuple(sorted(parents)))[0])
            parents.append(j)
        return vals
    costs=block([],order)
    moves=[0,0]
    while True:
        improved=False
        for i in range(d-1):
            for dist in range(1,min(radius,d-1-i)+1):
                end=i+dist+1
                # A one-step insertion is the same as an adjacent swap.
                for direction in range(2 if insertion and dist>1 else 1):
                    segment=order[i:end]
                    if not insertion:
                        segment[0],segment[-1]=segment[-1],segment[0]
                    elif direction==0:
                        segment.append(segment.pop(0))
                    else:
                        segment.insert(0,segment.pop())
                    new=block(order[:i],segment)
                    if sum(new)<sum(costs[i:end])-tol:
                        order[i:end]=segment
                        costs[i:end]=new
                        improved=True
                        moves[dist-1]+=1
        if not improved:
            break
    W=np.zeros((d,d))
    for i,j in enumerate(order):
        parents=tuple(sorted(order[:i]))
        W[list(parents),j]=score(j,parents)[1]
    J=float(sum(costs))
    np.testing.assert_allclose(J,np.abs(X-X@W).sum(),rtol=1e-8,atol=1e-6)
    assert not np.tril(W[np.ix_(order,order)]).any()
    return order,J,W,moves,score.cache_info().misses


def trial(d,record,insertion=False):
    X,C,B=data(d)
    start=perf_counter()
    order,J,W,moves,calls=extended_swap(X,record['initial'],insertion=insertion)
    elapsed=perf_counter()-start
    H=np.where(np.abs(W)>.09,W,0.)
    return dict(d=d,index=record['index'],initial=record['initial'],order=order,J=J,
                old_J=record['J'],seconds=elapsed,calls=calls,adjacent=moves[0],distance2=moves[1],
                ovr=np.count_nonzero(np.tril(B[np.ix_(order,order)]))/np.count_nonzero(B),
                **dict(zip(FIELDS,map(float,metrics(X,H,B,C,.1)))))


def run(workers=6, insertion=False):
    OUT=ROOT/"results"/("insertion_r2" if insertion else "extended_swap_r2")
    OUT.mkdir(exist_ok=True,parents=True)
    for d in (50,100):
        records=list(map(json.loads,(source(d)/'starts.jsonl').read_text().splitlines()))
        assert sorted(x['index'] for x in records)==list(range(50))
        assert len({tuple(x['initial']) for x in records})==50
        t=perf_counter()
        with ProcessPoolExecutor(workers) as pool, (OUT/f'd{d}.jsonl').open('w') as f:
            futures=[pool.submit(trial,d,r,insertion) for r in records]
            rows=[]
            for done in as_completed(futures):
                row=done.result()
                rows.append(row)
                print(json.dumps(row),file=f,flush=True)
                if len(rows)%5==0:
                    print(d,len(rows),round(perf_counter()-t,1),min(r['J'] for r in rows),flush=True)
        best=min(rows,key=lambda r:(r['J'],r['index']))
        summary=dict(best,workers=workers,elapsed=perf_counter()-t)
        (OUT/f'best{d}.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--insertion",action="store_true")
    run(insertion=parser.parse_args().insertion)
