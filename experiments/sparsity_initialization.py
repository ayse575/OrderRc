"""Sparsity ordering on the saved noise-free reference graphs from Experiment 4."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np

from orderrc_core.orderrc import adjacent_swap_search


def sparsity_order(X, eps=1e-8):
    counts = np.count_nonzero(np.abs(X) > eps, axis=0)
    return np.argsort(counts, kind="stable").tolist()


def run():
    from experiments.experiment4 import matrices, evaluate
    output = Path(__file__).resolve().parents[1] / "results" / "sparsity_initialization"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in (100, 50):
        X, _, _ = matrices(d, 500)
        for swap in (False, True):
            start = perf_counter()
            order = sparsity_order(X)
            expected = None
            stage = "Sparsity"
            if swap:
                stage += " + Swap"
                order, expected = adjacent_swap_search(X, initial_order=order, starts=1, lam=0.)
            row = evaluate((d, 500, 0, stage, order, expected))
            row.update(seconds=perf_counter()-start, eps=1e-8, omega=.09)
            rows.append(row)
            print({k:v for k,v in row.items() if k in ('d','stage','shd','tpr','fdr','objective','seconds','ovr')}, flush=True)
    with (output/'runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
