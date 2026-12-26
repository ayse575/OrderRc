"""Run from the project root with python -m experiments.experiment4."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.data_generation import dataset
from experiments.benchmark import FIELDS
from experiments.evaluation import metrics
from orderrc_core.orderrc import greedy_sink_peeling, adjacent_swap_search, fit_order

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (1, 5, 10, 25, 50)


def trial(task):
    d, seed = task
    X, C, B = dataset(d, seed, dict(n=150, p=.1, k=1, std=0.))
    rng = np.random.default_rng([42, d, seed])
    start = perf_counter()
    starts = [tuple(greedy_sink_peeling(X, 0.)[0])]
    while len(starts) < 50:
        order = tuple(rng.permutation(d).tolist())
        if order not in starts:
            starts.append(order)
    history = []
    encode = lambda order: ' '.join(map(str, order))
    for i, initial in enumerate(starts, 1):
        order, J = adjacent_swap_search(X, initial, 0.)
        history.append(dict(d=d, seed=seed, index=i, initial=encode(initial),
                            order=encode(order), objective=J, seconds=perf_counter()-start))
    # Choose by training objective only. Ties retain the earliest start.
    winners = [min(history[:k], key=lambda r: r['objective']) for k in BUDGETS]
    best = winners[-1]
    order = list(map(int, best['order'].split()))
    start = perf_counter()
    again, cost = adjacent_swap_search(X, order, 0.)
    repeat = dict(d=d, seed=seed, before=best['order'], after=encode(again),
                  before_J=best['objective'], after_J=cost, changed=int(order != again),
                  seconds=perf_counter()-start)
    results = []
    for k, win in zip(BUDGETS, winners):
        order = list(map(int, win['order'].split()))
        W = fit_order(X, order, 0.)
        np.testing.assert_allclose(np.abs(X-X@W).sum(), win['objective'], atol=1e-6)
        H = np.where(abs(W)>.09, W, 0.)
        violations = np.count_nonzero(np.tril(B[np.ix_(order, order)]))
        results.append(dict(d=d, seed=seed, K=k, winner=win['index'], order=win['order'],
                            objective=win['objective'], seconds=history[k-1]['seconds'],
                            ovr=violations/np.count_nonzero(B), valid_order=int(violations==0),
                            **dict(zip(FIELDS, metrics(X,H,B,C,.1)))))
    return history, results, [repeat]


def run(sizes=(8,10,12,20), seeds=range(5), workers=4, folder='results/experiment4'):
    tasks = [(d,s) for d in sorted(set(sizes)) for s in sorted(set(seeds))]
    if not tasks or any(d<5 or s<0 for d,s in tasks):
        raise ValueError('Use at least five nodes and nonnegative seeds.')
    out = ROOT / folder
    out.mkdir(parents=True, exist_ok=True)
    tables = [[], [], []]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task, batch in zip(tasks, pool.map(trial, tasks)):
            for table, rows in zip(tables, batch):
                table.extend(rows)
            print(task, 'SHD', [r['shd'] for r in batch[1]], 'changed', batch[2][0]['changed'], flush=True)
    for name, rows in zip(('starts','runs','repeat'), tables):
        with (out / (name+'.csv')).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', nargs='+', type=int, default=[8,10,12,20])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--folder', default='results/experiment4')
    run(**vars(parser.parse_args()))
