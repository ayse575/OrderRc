"""Experiment 2: paired sample-size sweeps. Run python -m experiments.experiment2."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exact20 import solve_lazy
from experiments.data_generation import dataset
from experiments.evaluation import metrics
from experiments.runner import evaluate_search
from orderrc_core.orderrc import exact_order_search, greedy_sink_peeling, adjacent_swap_search

ROOT = Path(__file__).resolve().parents[1]
SIZES = (8, 10, 12)
SAMPLES = (20, 30, 50, 75, 100, 125, 150, 200, 300, 500)
FIELDS = 'edges shd tpr fdr B_error C_error shock_tpr shock_fpr'.split()
METHODS = ('Exact DP', 'Greedy', 'Multi-Start Swap')


def trial(task):
    d, n, seed, exact_limit = task
    cfg = dict(n=n, k=1, p=.1, std=0., low=.1, high=.9, uniform=False)
    X, C, B = dataset(d, seed, cfg)
    searches = [lambda: solve_lazy(X) if d == 12 else exact_order_search(X, 0.),
                lambda: greedy_sink_peeling(X, 0.),
                lambda: adjacent_swap_search(X, greedy_sink_peeling(X, 0.)[0], 0., seed=seed)]
    results = []
    best = np.nan
    for i in range(0 if d <= exact_limit else 1, 3):
        order, J, W, seconds = evaluate_search(X, 0., searches[i])
        if i == 0:
            best = J
        if i == 1:
            greedy = J
        if i == 2:
            assert J <= greedy + 1e-6
        if d <= exact_limit:
            assert J >= best - 1e-6
        H = np.where(abs(W) > .09, W, 0.)
        values = metrics(X, H, B, C, .1)
        results.append(dict(d=d, seed=seed, method=METHODS[i], **cfg,
            omega=.09, epsilon=.1, lam=0., seconds=seconds, loss=J/(2*n),
            gap=(J-best)/(2*n), recovered=int(values[1]==0),
            inactive_nodes=int((~C.any(axis=0)).sum()), order=' '.join(map(str,order)),
            **dict(zip(FIELDS,values))))
    return results


def write_csv(file, rows):
    tmp = file.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((int(r['d']), int(r['n']), r['method']), []).append(r)
    summary = []
    for (d,n,method), group in sorted(groups.items()):
        count = len(group)
        hits = sum(int(r['recovered']) for r in group)
        ci = binomtest(hits, count).proportion_ci(confidence_level=.95, method='exact')
        row = dict(d=d,n=n,method=method,trials=count,hits=hits,recovery=hits/count,
                   ci_low=ci.low,ci_high=ci.high)
        for field in FIELDS+['seconds','loss','gap','inactive_nodes']:
            a = np.array([float(r[field]) for r in group])
            a = a[np.isfinite(a)]
            row[field+'_mean'] = a.mean() if len(a) else np.nan
            row[field+'_sd'] = a.std(ddof=1) if len(a)>1 else np.nan
            row[field+'_count'] = len(a)
        summary.append(row)
    return summary


def run(sizes=SIZES, samples=SAMPLES, repeats=5, start=0, exact_limit=12,
        workers=3, folder='results/multistart/experiment2'):
    """Resume complete dataset checkpoints. Use a fresh folder after changing model settings."""
    if min(repeats, workers, *samples)<1 or min(sizes)<3 or start<0:
        raise ValueError('Use positive sample counts, workers and repeats, d >= 3 and seed >= 0.')
    path = ROOT / folder
    cache = path/'checkpoints'
    cache.mkdir(exist_ok=True, parents=True)
    tasks = [(d,n,s,exact_limit) for d in sorted(set(sizes)) for n in sorted(set(samples))
             for s in range(start,start+repeats)]
    def checkpoint(t):
        d,n,s,limit=t
        return cache/f'd{d}_n{n}_seed{s}_exact{int(d<=limit)}.csv'
    pending = [t for t in tasks if not checkpoint(t).exists()]
    print(f'{len(pending)} of {len(tasks)} datasets remaining',flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,(task,rows) in enumerate(zip(pending,pool.map(trial,pending)),1):
                write_csv(checkpoint(task),rows)
                print(f'{i}/{len(pending)}  d={task[0]} n={task[1]} seed={task[2]}',flush=True)
    rows = []
    for task in tasks:
        with checkpoint(task).open() as f:
            rows.extend(csv.DictReader(f))
    write_csv(path/'runs.csv',rows)
    write_csv(path/'summary.csv',summarize(rows))
    print(f'{len(rows)} method runs saved in {path}')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes',nargs='+',type=int,default=SIZES)
    parser.add_argument('--samples',nargs='+',type=int,default=SAMPLES)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--exact-limit',type=int,default=12)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--folder',default='results/multistart/experiment2')
    run(**vars(parser.parse_args()))
