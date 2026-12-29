"""Noise-free sparsity ordering and LAD recovery. Run from the OrderRc root."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import numpy as np
from experiments.sparsity_initialization import sparsity_order
from experiments.data_generation import dataset
from experiments.evaluation import metrics
from orderrc_core.orderrc import fit_order

OUT = Path(__file__).resolve().parents[1] / "results" / "experiment7"
GRID = [(d,n,p,s) for s,n,d,p in product(range(10), (150,300,500,1000),
                                        (20,50,100,200), (.05,.1,.3,.5))]
EPS, OMEGA = 1e-8, .09


def trial(task, fit=True):
    d,n,p,seed = task
    X,C,B = dataset(d, seed, dict(n=n,k=1,p=p,std=0.,low=.1,high=.9))
    t = perf_counter()
    order = sparsity_order(X, EPS)
    order_seconds = perf_counter()-t
    bad = np.count_nonzero(np.tril(B[np.ix_(order,order)]))
    counts = (abs(X)>EPS).sum(axis=0)
    ties = np.count_nonzero((B!=0) & (counts[:,None]==counts))
    row = dict(d=d,n=n,p=p,seed=seed,valid_order=int(bad==0),violations=bad,
               tied_edges=ties,ovr=bad/np.count_nonzero(B),order_seconds=order_seconds)
    if fit:
        t = perf_counter()
        W = fit_order(X, order, 0.)
        seconds = perf_counter()-t+order_seconds
        H = np.where(abs(W)>OMEGA,W,0.)
        edges,shd,tpr,fdr,*_ = metrics(X,H,B,C,.1)
        row.update(edges=edges,shd=shd,tpr=tpr,fdr=fdr,recovered=int(shd==0),
                   seconds=seconds,objective=abs(X-X@W).sum(),order=" ".join(map(str,order)))
    return row


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(data, prefix=""):
    if not data:
        return
    groups = {}
    for key in sorted(data):
        groups.setdefault(key[:3], []).append(data[key])
    summary = []
    for (d,n,p), rows in groups.items():
        line = dict(d=d,n=n,p=p,completed=len(rows))
        for k in ("valid_order","ovr","tied_edges","recovered","shd","tpr","fdr","seconds"):
            vals = [float(r[k]) for r in rows if k in r and np.isfinite(float(r[k]))]
            if vals:
                line[k] = mean(vals)
                if k=="shd":
                    line["shd_sd"] = stdev(vals) if len(vals)>1 else ""
                if k=="fdr":
                    line["fdr_count"] = len(vals)
        summary.append(line)
    save(OUT/(prefix+"runs.csv"),[data[k] for k in sorted(data)])
    save(OUT/(prefix+"summary.csv"),summary)


def run(workers, audit_only=False):
    cache = OUT/"checkpoints"
    cache.mkdir(parents=True,exist_ok=True)
    if audit_only or not (OUT/"ordering_summary.csv").exists():
        report({key:trial(key,False) for key in GRID},"ordering_")
    if audit_only:
        return
    paths = {key:cache/("d%d_n%d_p%g_seed%d.csv"%key) for key in GRID}
    done = {}
    for key,path in paths.items():
        if path.exists():
            with path.open() as f:
                done[key] = next(csv.DictReader(f))
    report(done)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(trial,k):k for k in GRID if k not in done}
        for future in as_completed(pending):
            key = pending[future]
            try:
                row = future.result()
            except Exception as exc:
                print("Failed",key,repr(exc),flush=True)
                continue
            save(paths[key],[row])
            done[key] = row
            print(len(done),"/",len(GRID),key,"SHD",row["shd"],flush=True)
            if len(done)%5==0 or len(done)<5:
                report(done)
    report(done)
    if len(done)!=len(GRID):
        raise RuntimeError("Incomplete grid. Check failed cases and resume.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--audit-only",action="store_true")
    args = parser.parse_args()
    run(args.workers,args.audit_only)
