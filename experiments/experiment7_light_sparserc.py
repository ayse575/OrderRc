"""SparseRC on the same light-noise draws as Experiment 7 single-start swap."""
from experiments.experiment7_light import generate, SIGMA, TAU, OMEGA, GRID, save
from experiments.experiment7_light_swap import OUT as SWAP
from experiments.experiment7_sparserc import path, read
import argparse
from collections import defaultdict
from statistics import mean, median
from math import isfinite
import numpy as np

OUT = SWAP.with_name("experiment7_light_sparserc")
CACHE = OUT/"checkpoints"


def trial(key):
    import torch
    from experiments.experiment5 import run_sparserc, structural_hamming_distance, is_dag, OUTPUT
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    d,n,p,seed = key
    X,_,B = generate(key)
    W,seconds = run_sparserc(X,seed)
    if not np.isfinite(W).all():
        raise ValueError("Non-finite weights")
    H = np.where(abs(W)>OMEGA,W,0.)
    shd = structural_hamming_distance(B,H)
    tp = np.count_nonzero((H!=0)&(B!=0))
    edges = np.count_nonzero(H)
    r = dict(d=d,n=n,p=p,seed=seed,std=SIGMA,omega=OMEGA,shd=shd,
             tpr=tp/np.count_nonzero(B),fdr=(edges-tp)/edges if edges else np.nan,
             edges=edges,dag_valid=int(is_dag(H)),recovered=int(shd==0),
             seconds=seconds,self_loops=np.count_nonzero(H.diagonal()))
    save(path(CACHE,key),[r])
    return r


def report(done):
    rows = []
    groups = defaultdict(list)
    for k,b in sorted(done.items()):
        f = path(SWAP/"checkpoints",k)
        if not f.exists():
            continue
        a = read(f,k)
        assert float(a['tau']) == TAU
        for r in (a,b):
            assert float(r['std']) == SIGMA and float(r['omega']) == OMEGA
        pair = dict(zip(('d','n','p','seed'),k))
        for m in ('shd','tpr','fdr','recovered','edges'):
            pair['swap_'+m] = float(a['after_'+m])
            pair['sr_'+m] = float(b[m])
        pair.update(swap_seconds=float(a['after_total_seconds']),sr_seconds=float(b['seconds']),
                    sr_dag_valid=int(b['dag_valid']),sr_self_loops=int(b['self_loops']),
                    shd_gain=pair['sr_shd']-pair['swap_shd'])
        rows.append(pair)
        groups[k[:3]].append(pair)
    if rows:
        summary = []
        for (d,n,p),group in groups.items():
            s = dict(d=d,n=n,p=p,pairs=len(group))
            for m in list(group[0])[4:]:
                vals = [r[m] for r in group if isfinite(r[m])]
                s[m] = (median if m.endswith('seconds') else mean)(vals) if vals else np.nan
            summary.append(s)
        save(OUT/'paired.csv',rows)
        save(OUT/'summary.csv',summary)
    print(len(done),'SparseRC runs,',len(rows),'matched pairs',flush=True)


GRID = [key for key in GRID if key[1] in (500, 1000)]

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-only',action='store_true')
    args = parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    done = {k:read(path(CACHE,k),k) for k in GRID if path(CACHE,k).exists()}
    report(done)
    if args.report_only:
        return
    first = [(d,500,p,0) for d in (20,50,100) for p in (.1,.5,.3,.05)]
    for k in dict.fromkeys(first + GRID):
        if k in done:
            continue
        try:
            done[k] = trial(k)
        except Exception as exc:
            print('Failed',k,repr(exc),flush=True)
            continue
        report(done)
    if len(done)!=len(GRID):
        raise RuntimeError('Check failed cases and resume.')


if __name__=='__main__':
    run()
