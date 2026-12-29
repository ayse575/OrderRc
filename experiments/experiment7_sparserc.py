"""Paired SparseRC baseline for Experiment 7. Run with python -m experiments.experiment7_sparserc."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import mean
from math import isfinite
from experiments.experiment7 import GRID, OMEGA, OUT as LP, save

OUT = LP.parent / "experiment7_sparserc"
CACHE = OUT / "checkpoints"


def path(folder, key):
    return folder / ("d%d_n%d_p%g_seed%d.csv" % key)


def read(file, key):
    with file.open(newline="") as stream:
        r, = csv.DictReader(stream)
    assert (int(r['d']),int(r['n']),float(r['p']),int(r['seed'])) == key
    return r


def trial(key):
    import numpy as np
    import torch
    from experiments.data_generation import dataset
    from experiments.experiment5 import run_sparserc, is_dag, structural_hamming_distance, OUTPUT
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    d,n,p,seed = key
    X,_,B = dataset(d,seed,dict(n=n,k=1,p=p,std=0.,low=.1,high=.9))
    W, seconds = run_sparserc(X,seed)
    if not np.isfinite(W).all():
        raise ValueError("Non-finite weights")
    H = np.where(abs(W)>OMEGA,W,0.)
    edges = int(np.count_nonzero(H))
    tp = int(np.count_nonzero((B!=0)&(H!=0)))
    shd = structural_hamming_distance(B,H)
    row = dict(d=d,n=n,p=p,seed=seed,shd=shd,recovered=int(shd==0),
               tpr=tp/np.count_nonzero(B),fdr=(edges-tp)/edges if edges else float('nan'),
               dag_valid=int(is_dag(H)),self_loops=int(np.count_nonzero(H.diagonal())),
               edges=edges,seconds=seconds)
    save(path(CACHE,key),[row])
    return row


def report(done, matched):
    rows, groups = [], {}
    for key in sorted(done):
        f = path(LP/'checkpoints',key)
        if key not in matched and f.exists():
            matched[key] = read(f,key)
        if key not in matched:
            continue
        a,b = matched[key],done[key]
        r = dict(zip(('d','n','p','seed'),key))
        for name,source in [('lp',a),('sr',b)]:
            for m in ('shd','tpr','fdr','recovered','seconds','edges'):
                r[name+'_'+m] = float(source[m])
        r['sr_dag_valid'] = int(b['dag_valid'])
        r['delta_shd'] = r['lp_shd'] - r['sr_shd']
        rows.append(r)
        groups.setdefault(key[:3],[]).append(r)
    if not rows:
        return
    summary = []
    for (d,n,p),group in groups.items():
        s = dict(d=d,n=n,p=p,pairs=len(group))
        for m in list(group[0])[4:]:
            vals = [r[m] for r in group if isfinite(r[m])]
            s[m] = mean(vals) if vals else float('nan')
            if m.endswith('fdr'):
                s[m+'_count'] = len(vals)
        summary.append(s)
    save(OUT/'paired.csv',rows)
    save(OUT/'summary.csv',summary)
    print(f'{len(done)}/640 SparseRC fits, {len(rows)} matched pairs',flush=True)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    done = {k:read(path(CACHE,k),k) for k in GRID if path(CACHE,k).exists()}
    matched = {}
    report(done,matched)
    if args.report_only:
        return
    priority = [(100,500,p,0) for p in (.1,.5,.05,.3)]
    todo = [k for k in priority+GRID if k not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(trial,k):k for k in dict.fromkeys(todo)}
        for future in as_completed(pending):
            k = pending[future]
            try:
                done[k] = future.result()
            except Exception as exc:
                print('Failed',k,repr(exc),flush=True)
                continue
            report(done,matched)
    if len(done)!=len(GRID):
        raise RuntimeError('Incomplete grid. Inspect the log and resume.')


if __name__ == '__main__':
    run()
