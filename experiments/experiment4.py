"""Re-evaluate saved permutations without repeating the ordering search."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from experiments.evaluation import metrics
from experiments.benchmark import FIELDS
from orderrc_core.orderrc import fit_order

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'experiment4_objective'
CASES = [(50,500,50), (100,500,50)]


def source(d,n):
    return ROOT/'results'/'multistart'/f'reference{d}_n{n}'


@lru_cache(None)
def matrices(d,n):
    with np.load(source(d,n)/'matrices.npz') as f:
        return f['X'], f['C'], f['B_true']


def evaluate(task):
    d,n,index,stage,order,expected = task
    X,C,B = matrices(d,n)
    assert sorted(order)==list(range(d))
    W = fit_order(X,order,0.)
    J = float(np.abs(X-X@W).sum())
    if expected is not None:
        np.testing.assert_allclose(J,expected,rtol=1e-8,atol=1e-6)
    H = np.where(abs(W)>.09,W,0.)
    assert not np.tril(H[np.ix_(order,order)]).any()
    violations = np.count_nonzero(np.tril(B[np.ix_(order,order)]))
    return dict(d=d,n=n,seed=0,index=index,stage=stage,objective=J,loss=J/(2*n),
                ovr=violations/np.count_nonzero(B), order=' '.join(map(str,order)),
                **dict(zip(FIELDS,metrics(X,H,B,C,.1))))


def save(name,rows):
    tmp=OUT/(name+'.tmp')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUT/(name+'.csv'))


def summarize(rows):
    summary=[]
    for d,n,k in CASES:
        group=[r for r in rows if (r['d'],r['n'])==(d,n)]
        ref=next(r for r in group if r['stage']=='true_order')
        X,C,B=matrices(d,n)
        true_J=float(np.abs(X-X@B).sum())
        for limit in sorted({50,k}):
            subset=[r for r in group if 0<=r['index']<limit]
            initial=sorted([r for r in subset if r['stage']=='initial'],key=lambda r:r['index'])
            final=sorted([r for r in subset if r['stage']=='final'],key=lambda r:r['index'])
            assert len(initial)==len(final)==limit
            assert all(a['index']==b['index'] and a['objective']+1e-6>=b['objective'] for a,b in zip(initial,final))
            best=min(final,key=lambda r:r['objective'])
            oracle=min(final,key=lambda r:(r['shd'],r['objective']))
            x,y=np.array([(r['objective'],r['shd']) for r in final]).T
            delta=y-np.array([r['shd'] for r in initial])
            summary.append(dict(d=d,n=n,K=limit,unique=len(set(r['order'] for r in final)),
                pearson=np.corrcoef(x,y)[0,1],spearman=spearmanr(x,y).statistic,
                best_index=best['index'],best_J=best['objective'],selected_shd=best['shd'],
                oracle_index=oracle['index'],oracle_J=oracle['objective'],min_shd=oracle['shd'],
                median_shd=np.median(y),true_J=true_J,refit_J=ref['objective'],refit_shd=ref['shd'],
                lower=(delta<0).sum(),equal=(delta==0).sum(),higher=(delta>0).sum()))
    save('summary',summary)


def run(workers=5):
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[]
    for d,n,k in CASES:
        folder=source(d,n)
        meta=json.loads((folder/'result.json').read_text())
        assert (meta['d'],meta['n'],meta['seed'],meta['lam'],meta['omega'])==(d,n,0,0,.09)
        X,C,B=matrices(d,n)
        np.testing.assert_allclose(X-X@B,C,atol=1e-8)
        topo=list(TopologicalSorter({j:np.flatnonzero(B[:,j]).tolist() for j in range(d)}).static_order())
        jobs.append((d,n,-1,'true_order',topo,None))
        records=sorted(map(json.loads,(folder/'starts.jsonl').read_text().splitlines()),key=lambda a:a['index'])
        assert [a['index'] for a in records]==list(range(k))
        for a in records:
            jobs.append((d,n,a['index'],'final',a['order'],a['J']))
            jobs.append((d,n,a['index'],'initial',a['initial'],a.get('greedy_J')))
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(evaluate,jobs),1):
            rows.append(row)
            if i%50==0:
                save('progress',rows)
                print(i,'/',len(jobs),flush=True)
    save('orders',rows)
    summarize(rows)
    print(len(rows),'verified fits',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=5)
    run(**vars(parser.parse_args()))

