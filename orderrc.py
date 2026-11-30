import numpy as np
from scipy.optimize import linprog
from itertools import combinations


def local_score(X, j, S, lam):
    X = np.asarray(X, dtype=float)
    S = sorted(S)

    n = X.shape[0]
    q = len(S)

    y = X[:, j]
    D = X[:, S]

    if q == 0:
        return float(np.abs(y).sum()), np.empty(0)

    c = np.concatenate([
        np.zeros(q),
        np.ones(n),
        lam * np.ones(q)
    ])

    I_n = np.eye(n)
    zeros_nq = np.zeros((n, q))

    A_residual = np.vstack([
        np.hstack([ D, -I_n, zeros_nq]),
        np.hstack([-D, -I_n, zeros_nq])
    ])

    rhs_residual = np.concatenate([y, -y])

    I_q = np.eye(q)
    zeros_qn = np.zeros((q, n))

    A_coeff = np.vstack([
        np.hstack([ I_q, zeros_qn, -I_q]),
        np.hstack([-I_q, zeros_qn, -I_q])
    ])

    rhs_coeff = np.zeros(2 * q)

    A_ub = np.vstack([A_residual, A_coeff])
    b_ub = np.concatenate([rhs_residual, rhs_coeff])

    A_ub.shape   # (2*n + 2*q, n + 2*q)
    b_ub.shape   # (2*n + 2*q,)

    bounds = (
        [(None, None)] * q
        + [(0, None)] * n
        + [(0, None)] * q
    )

    result = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs"
    )

    if not result.success:
        raise RuntimeError(
            f"Local LP failed for node {j}: {result.message}"
        )

    score = float(result.fun)
    coefficients = result.x[:q]

    return score, coefficients


def order_score(X, order, lam):
    total_score = 0.0

    for position, j in enumerate(order):
        S = order[:position]

        score, coefficients = local_score(X, j, S, lam)
        total_score += score

    return total_score


def exact_order_search(X, lam):
    d = X.shape[1]
    nodes = range(d)

    OPT = {frozenset(): 0.0}
    last = {}

    for size in range(1, d + 1):
        for subset in combinations(nodes, size):
            S = frozenset(subset)

            OPT[S] = float("inf")

            for j in sorted(S):
                previous = S - {j}

                local, _ = local_score(X, j, previous, lam)
                candidate = OPT[previous] + local

                if candidate < OPT[S]:
                    OPT[S] = candidate
                    last[S] = j
    
    S = frozenset(nodes)
    reverse_order = []

    while S:
        j = last[S]
        reverse_order.append(j)
        S = S - {j}

    order = list(reversed(reverse_order))
    best_score = OPT[frozenset(nodes)]

    return order, best_score


def fit_order(X, order, lam):
    X = np.asarray(X, dtype=float)
    d = X.shape[1]

    B = np.zeros((d, d))

    for position, j in enumerate(order):
        S = sorted(order[:position])

        _, coefficients = local_score(X, j, S, lam)

        B[S, j] = coefficients

    return B

def greedy_sink_peeling(X, lam):
    X = np.asarray(X, dtype=float)
    d = X.shape[1]

    S = set(range(d))
    reverse_order = []
    total_score = 0.0

    while S:
        best_node = None
        best_local = float("inf")

        for j in sorted(S):
            predecessors = S - {j}

            score, _ = local_score(X, j, predecessors, lam)

            if score < best_local:
                best_local = score
                best_node = j

        reverse_order.append(best_node)
        total_score += best_local
        S.remove(best_node)

    order = list(reversed(reverse_order))

    return order, total_score

def adjacent_swap_search(X, initial_order, lam, tol=1e-8):
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    order = list(initial_order)

    if len(order) != d or set(order) != set(range(d)):
        raise ValueError(
            "initial_order must contain every node exactly once."
        )

    if tol < 0:
        raise ValueError("tol must be nonnegative.")

    local_scores = {}

    for position, j in enumerate(order):
        S = order[:position]
        score, _ = local_score(X, j, S, lam)
        local_scores[j] = score

    while True:
        improved = False

        for position in range(d - 1):
            a = order[position]
            b = order[position + 1]

            P = order[:position]

            new_b, _ = local_score(X, b, P, lam)
            new_a, _ = local_score(X, a, P + [b], lam)

            old_pair_score = local_scores[a] + local_scores[b]
            new_pair_score = new_a + new_b

            if new_pair_score < old_pair_score - tol:
                order[position], order[position + 1] = b, a

                local_scores[a] = new_a
                local_scores[b] = new_b

                improved = True

        if not improved:
            break

    total_score = float(sum(local_scores.values()))

    return order, total_score
