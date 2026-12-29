"""Experiment 7 with light source and measurement noise. Resume by rerunning."""
from experiments.experiment7 import GRID, OMEGA, EPS, save, dataset, sparsity_order, fit_order, metrics
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np
from time import perf_counter

OUT = Path(__file__).resolve().parents[1]/"results"/"experiment7_light"
SIGMA = .01
# Three noise SDs at a source node. Propagated noise may be larger downstream.
TAU = 3*np.sqrt(2)*SIGMA


def generate(key):
    d,n,p,s = key
    return dataset(d,s,dict(n=n,k=1,p=p,std=SIGMA,low=.1,high=.9))


def ordering(key,X,B):
    d,n,p,s = key
    row = dict(d=d,n=n,p=p,seed=s,std=SIGMA,tau=TAU,omega=OMEGA)
    for threshold,prefix in [(EPS,'original_'),(TAU,'')]:
        order = sparsity_order(X,threshold)
        bad = np.count_nonzero(np.tril(B[np.ix_(order,order)]))
        row[prefix+'valid_order'] = int(bad==0)
        row[prefix+'ovr'] = bad/np.count_nonzero(B)
    return row, order


def report(rows,name,fields):
    groups = defaultdict(list)
    for row in rows:
        groups[int(row['d']),int(row['n']),float(row['p'])].append(row)
    summary = []
    for (d,n,p),group in sorted(groups.items()):
        record = dict(d=d,n=n,p=p,completed=len(group))
        for field in fields:
            vals = [float(r[field]) for r in group if np.isfinite(float(r[field]))]
            record[field] = np.mean(vals) if vals else np.nan
        summary.append(record)
    save(OUT/(name+'runs.csv'),rows)
    save(OUT/(name+'summary.csv'),summary)


def run():
    cache = OUT/'checkpoints'
    cache.mkdir(parents=True,exist_ok=True)
    if not (OUT/'ordering_summary.csv').exists():
        audit = []
        for k in GRID:
            X,_,B = generate(k)
            audit.append(ordering(k,X,B)[0])
        report(audit,'ordering_',('original_valid_order','valid_order','original_ovr','ovr'))
        print('Ordering checks complete',flush=True)
    rows = []
    priority = [(d,500,p,0) for p in (.1,.5,.05,.3) for d in (20,50,100)]
    for key in dict.fromkeys(priority+GRID):
        path = cache/('d%d_n%d_p%g_seed%d.csv'%key)
        if path.exists():
            with path.open() as f:
                rows.append(next(csv.DictReader(f)))
            continue
        X,C,B = generate(key)
        row,order = ordering(key,X,B)
        start = perf_counter()
        W = fit_order(X,order,0.)
        seconds = perf_counter()-start
        H = np.where(abs(W)>OMEGA,W,0.)
        edges,shd,tpr,fdr,*_ = metrics(X,H,B,C,.1)
        row.update(shd=shd,tpr=tpr,fdr=fdr,edges=edges,recovered=int(shd==0),
                   fit_seconds=seconds,order=' '.join(map(str,order)))
        save(path,[row])
        rows.append(row)
        print(len(rows),key,'SHD',shd,flush=True)
        report(rows,'',('valid_order','ovr','shd','recovered','tpr','fdr','fit_seconds'))
    report(rows,'',('valid_order','ovr','shd','recovered','tpr','fdr','fit_seconds'))


if __name__=='__main__':
    run()
