import csv

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.data_generation import dataset
from experiments.evaluation import metrics
from experiments.benchmark import FIELDS

from experiments.exact30 import exact_sparse_dp

from experiments.experiment5 import (
    run_sparserc,
    structural_hamming_distance,
    is_dag,
    write_csv,
    summarize,
    OUTPUT as SPARSERC_TEMP
)

from orderrc_core.orderrc import (
    adjacent_swap_search,
    fit_order
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "results" / "experiment5_30"


# Experimental configuration

D = 30
N = 500

SEEDS = range(5)

OMEGA = 0.09
EPSILON = 0.1

MAX_STATES = 250000
STARTS = 100


BASE = dict(
    n=N,
    k=1,
    p=0.1,
    std=0.0,
    low=0.1,
    high=0.9,
    uniform=False,
    scale=False
)


SCENARIOS = {

    "Reference": {},

    "Moderate shocks": dict(
        p=0.3
    ),

    "Frequent shocks": dict(
        p=0.5
    ),

    "Larger weights": dict(
        low=0.5,
        high=2.0
    )
}


METHODS = (
    "Exact DP",
    "Multi-Start Swap",
    "SparseRC"
)

def run_method(X, method, seed):
    """
    Estimate the weighted adjacency matrix
    using the selected algorithm.
    """

    start = perf_counter()

    states = np.nan
    local_calls = np.nan

    if method == "Exact DP":

        order, objective, stats = exact_sparse_dp(
            X,
            lam=0.0,
            max_states=MAX_STATES
        )

        W = fit_order(X, order, 0.0)

        states = stats["states"]
        local_calls = stats["local_calls"]

    elif method == "Multi-Start Swap":

        order, objective = adjacent_swap_search(
            X,
            initial_order=None,
            lam=0.0,
            seed=seed,
            starts=STARTS
        )

        W = fit_order(X, order, 0.0)

    elif method == "SparseRC":

        W, _ = run_sparserc(X, seed)

        objective = np.abs(X - X @ W).sum()

        order = None

    else:

        raise ValueError(
            f"Unknown method: {method}"
        )

    seconds = perf_counter() - start

    if not np.isfinite(W).all():

        raise ValueError(
            f"Non-finite coefficients: {method}"
        )

    if method != "SparseRC":

        np.testing.assert_allclose(
            np.abs(X - X @ W).sum(),
            objective,
            atol=1e-6,
            rtol=1e-7
        )

    return (
        W,
        objective,
        seconds,
        states,
        local_calls,
        order
    )
def evaluate(X, C, B, W):
    """
    Evaluate graph recovery and DAG validity
    using a common edge threshold.
    """

    H = np.where(
        np.abs(W) > OMEGA,
        W,
        0.0
    )

    values = metrics(
        X, H, B, C, EPSILON
    )

    scores = dict(zip(FIELDS, values))

    scores["shd"] = (
        structural_hamming_distance(B, H)
    )

    H_no_diag = H.copy()

    np.fill_diagonal(H_no_diag, 0.0)

    scores.update(

        recovered=int(scores["shd"] == 0),

        dag_valid=int(is_dag(H)),

        dag_valid_no_diag=int(
            is_dag(H_no_diag)
        ),

        self_loops=int(
            np.count_nonzero(np.diag(H))
        ),

        shd_no_diag=structural_hamming_distance(
            B, H_no_diag
        ),

        evaluation_loss=(
            np.abs(X - X @ H).sum()
            / (2 * len(X))
        )
    )

    return scores
def trial(label, seed, method):
    """
    Generate one paired dataset and evaluate
    the requested method.
    """

    cfg = {
        **BASE,
        **SCENARIOS[label]
    }

    X, C, B = dataset(D, seed, cfg)

    start = perf_counter()

    try:

        (
            W,
            objective,
            seconds,
            states,
            local_calls,
            order
        ) = run_method(X, method, seed)

    except RuntimeError as error:

        if (
            method != "Exact DP"
            or "State budget reached" not in str(error)
        ):
            raise

        seconds = perf_counter() - start

        print(
            f"Exact DP state limit reached "
            f"for {label}, seed={seed}",
            flush=True
        )

        return dict(
            d=D,
            seed=seed,
            scenario=label,
            method=method,
            status="state_limit",
            seconds=seconds,
            max_states=MAX_STATES
        )

    scores = evaluate(X, C, B, W)

    row = dict(

        d=D,
        seed=seed,
        scenario=label,
        method=method,

        status="success",

        **cfg,

        omega=OMEGA,

        seconds=seconds,

        objective=objective,

        loss=objective / (2 * len(X)),

        states=states,

        local_calls=local_calls,

        order=(
            " ".join(map(str, order))
            if order is not None
            else ""
        ),

        **scores
    )

    return row

def run():
    """
    Run all scenarios with method-level
    checkpointing.
    """

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    SPARSERC_TEMP.mkdir(
        parents=True,
        exist_ok=True
    )

    cache = OUTPUT / "checkpoints"

    cache.mkdir(exist_ok=True)

    successful = []
    failed = []

    tasks = [
        (label, seed, method)
        for label in SCENARIOS
        for seed in SEEDS
        for method in METHODS
    ]

    for i, (label, seed, method) in enumerate(
        tasks, 1
    ):

        filename = (
            f"{label.replace(' ', '_')}_"
            f"seed{seed}_"
            f"{method.replace(' ', '_')}.csv"
        )

        checkpoint = cache / filename

        print(
            f"{i}/{len(tasks)} | "
            f"{label} | "
            f"seed={seed} | "
            f"{method}",
            flush=True
        )

        if checkpoint.exists():

            with checkpoint.open() as f:

                row = next(csv.DictReader(f))

        else:

            row = trial(
                label,
                seed,
                method
            )

            write_csv(
                checkpoint,
                [row]
            )

        if row["status"] == "success":

            successful.append(row)

            print(
                f"SHD={float(row['shd']):.1f} | "
                f"TPR={float(row['tpr']):.3f} | "
                f"FDR={float(row['fdr']):.3f} | "
                f"Time={float(row['seconds']):.2f}s",
                flush=True
            )

        else:

            failed.append(row)

    if successful:

        write_csv(
            OUTPUT / "runs.csv",
            successful
        )

        write_csv(
            OUTPUT / "summary.csv",
            summarize(successful)
        )

    if failed:

        write_csv(
            OUTPUT / "failures.csv",
            failed
        )

    print("\nExperiment completed.")

    print(
        f"Successful runs: {len(successful)}"
    )

    print(
        f"Failed runs: {len(failed)}"
    )


if __name__ == "__main__":

    torch.set_num_threads(1)

    run()