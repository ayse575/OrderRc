import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.data_generation import dataset
from experiments.evaluation import metrics
from experiments.benchmark import FIELDS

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

OUTPUT = ROOT / "results" / "experiment5_100"


# Experimental configuration

D = 100
N = 300

SEEDS = range(5)

STARTS = 50

OMEGA = 0.09
EPSILON = 0.1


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

    "Moderate shocks": dict(
        p=0.3
    ),

    "Larger weights": dict(
        low=0.5,
        high=2.0
    )
}


METHODS = (
    "SparseRC",
    "Multi-Start Swap"
)


def trial(label, seed, method):
    """
    Generate a paired dataset and evaluate
    the specified learning method.
    """

    cfg = {
        **BASE,
        **SCENARIOS[label]
    }

    X, C, B = dataset(D, seed, cfg)

    start = perf_counter()

    if method == "Multi-Start Swap":

        order, objective = adjacent_swap_search(
            X,
            initial_order=None,
            lam=0.0,
            seed=seed,
            starts=STARTS
        )

        W = fit_order(
            X,
            order,
            0.0
        )

        np.testing.assert_allclose(
            np.abs(X - X @ W).sum(),
            objective,
            atol=1e-6,
            rtol=1e-7
        )

        assert is_dag(W)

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

    # Apply the same threshold to both methods.

    H = np.where(
        np.abs(W) > OMEGA,
        W,
        0.0
    )

    # Evaluate structural recovery.

    values = metrics(
        X,
        H,
        B,
        C,
        EPSILON
    )

    scores = dict(zip(FIELDS, values))

    scores["shd"] = (
        structural_hamming_distance(B, H)
    )

    # Evaluate the effect of self-loop removal.

    H_no_diag = H.copy()

    np.fill_diagonal(
        H_no_diag,
        0.0
    )

    shd_no_diag = (
        structural_hamming_distance(
            B,
            H_no_diag
        )
    )

    self_loops = int(
        np.count_nonzero(np.diag(H))
    )

    # Compute residual losses.

    loss = objective / (2 * N)

    evaluation_loss = (
        np.abs(X - X @ H).sum()
        / (2 * N)
    )

    true_loss = (
        np.abs(X - X @ B).sum()
        / (2 * N)
    )

    row = dict(

        d=D,
        seed=seed,
        scenario=label,
        method=method,

        **cfg,

        starts=(
            STARTS
            if method == "Multi-Start Swap"
            else 0
        ),

        omega=OMEGA,

        seconds=seconds,

        objective=objective,

        loss=loss,

        true_loss=true_loss,

        evaluation_loss=evaluation_loss,

        dag_valid=int(is_dag(H)),

        dag_valid_no_diag=int(
            is_dag(H_no_diag)
        ),

        self_loops=self_loops,

        shd_no_diag=shd_no_diag,

        recovered=int(scores["shd"] == 0),

        normalized_shd=(
            scores["shd"]
            / np.count_nonzero(B)
        ),

        order=(
            " ".join(map(str, order))
            if order is not None
            else ""
        ),

        **scores
    )

    # Save matrices for further analysis.

    matrix_folder = OUTPUT / "matrices"

    matrix_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"{label.replace(' ', '_')}_"
        f"seed{seed}_"
        f"{method.replace(' ', '_')}.npz"
    )

    np.savez_compressed(
        matrix_folder / filename,
        X=X,
        C=C,
        B_true=B,
        B_raw=W,
        B_est=H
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

    rows = []

    tasks = [
        (label, seed, method)
        for method in METHODS
        for label in SCENARIOS
        for seed in SEEDS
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
            f"\n{i}/{len(tasks)} | "
            f"{label} | "
            f"seed={seed} | "
            f"{method}",
            flush=True
        )

        if checkpoint.exists():

            print(
                "Loading checkpoint...",
                flush=True
            )

            with checkpoint.open() as f:

                row = next(csv.DictReader(f))

            row["d"] = int(row["d"])
            row["seed"] = int(row["seed"])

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

        rows.append(row)

        print(
            f"SHD={float(row['shd']):.1f} | "
            f"TPR={float(row['tpr']):.3f} | "
            f"FDR={float(row['fdr']):.3f} | "
            f"DAG={int(row['dag_valid'])} | "
            f"Time={float(row['seconds']):.2f}s",
            flush=True
        )

        # Update the results after every run.

        write_csv(
            OUTPUT / "runs.csv",
            rows
        )

        write_csv(
            OUTPUT / "summary.csv",
            summarize(rows)
        )

    print(
        "\nExperiment completed.",
        flush=True
    )


if __name__ == "__main__":

    torch.set_num_threads(1)

    run()