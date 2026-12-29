"""Single-start adjacent swap from the Experiment 7 light-noise order."""
from experiments.experiment7_light import (generate, ordering, GRID, OMEGA, OUT as BASE,
                                          metrics, fit_order, save)
from orderrc_core.orderrc import adjacent_swap_search
import numpy as np
import csv
from time import perf_counter
from collections import defaultdict

OUT = BASE.with_name("experiment7_light_swap")


def read(path):
    with path.open(newline="") as f:
        row, = csv.DictReader(f)
    return row


def trial(key, filename):
    X,C,B = generate(key)
    row,initial = ordering(key,X,B)
    baseline = BASE/'checkpoints'/filename
    if baseline.exists():
        before = read(baseline)
        assert list(map(int,before['order'].split())) == initial
        assert float(before['omega']) == OMEGA
    else:
        start = perf_counter()
        W = fit_order(X,initial,0.)
        before = dict(fit_seconds=perf_counter()-start)
        vals = metrics(X,np.where(abs(W)>OMEGA,W,0.),B,C,.1)
        before.update(zip(('edges','shd','tpr','fdr'),vals))
    for name in ('valid_order','ovr'):
        row['before_'+name] = row.pop(name)
    for name in ('edges','shd','tpr','fdr','fit_seconds'):
        row['before_'+name] = float(before[name])
    start = perf_counter()
    order,J = adjacent_swap_search(X,initial_order=initial,lam=0.,starts=1,seed=key[-1])
    search = perf_counter()-start
    W = fit_order(X,order,0.)
    total = perf_counter()-start
    np.testing.assert_allclose(abs(X-X@W).sum(),J,rtol=1e-7,atol=1e-6)
    H = np.where(abs(W)>OMEGA,W,0.)
    edges,shd,tpr,fdr,*_ = metrics(X,H,B,C,.1)
    bad = np.count_nonzero(np.tril(B[np.ix_(order,order)]))
    gain = row['before_shd']-shd
    row.update(after_valid_order=int(bad==0),after_ovr=bad/np.count_nonzero(B),
               after_edges=edges,after_shd=shd,after_tpr=tpr,after_fdr=fdr,
               before_recovered=int(row['before_shd']==0),after_recovered=int(shd==0),
               shd_reduction=gain,improved=int(gain>0),worse=int(gain<0),
               search_seconds=search,after_total_seconds=total,objective=J,
               initial_order=' '.join(map(str,initial)),final_order=' '.join(map(str,order)))
    return row


def report(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[int(r['d']),int(r['n']),float(r['p'])].append(r)
    summary = []
    for (d,n,p),group in sorted(groups.items()):
        line = dict(d=d,n=n,p=p,pairs=len(group))
        for field in group[0]:
            if field.startswith(('before_','after_')) or field in ('improved','worse','shd_reduction'):
                values = [float(r[field]) for r in group if np.isfinite(float(r[field]))]
                line[field] = np.mean(values) if values else np.nan
        summary.append(line)
    save(OUT/'runs.csv',rows)
    save(OUT/'summary.csv',summary)


GRID = [key for key in GRID if key[1] in (500, 1000)]

def run():
    folder = OUT/'checkpoints'
    folder.mkdir(parents=True,exist_ok=True)
    first = [(d,500,p,0) for p in (.1,.5,.05,.3) for d in (20,50,100)]
    files = {key:folder/('d%d_n%d_p%g_seed%d.csv'%key) for key in first+GRID}
    rows = [read(path) for path in files.values() if path.exists()]
    if rows:
        report(rows)
    for key,path in files.items():
        if path.exists():
            continue
        try:
            row = trial(key,path.name)
        except Exception as exc:
            print('Failed',key,repr(exc),flush=True)
            continue
        save(path,[row])
        rows.append(row)
        report(rows)
        print(len(rows),key,'SHD',row['before_shd'],'->',row['after_shd'],flush=True)
    if len(rows)!=len(GRID):
        raise RuntimeError('Incomplete runs. Check log before resuming.')


if __name__=='__main__':
    run()
