import numpy as np
from scipy.optimize import linprog
from itertools import combinations   #For generate every subset of particular size


def local_score(X, j, S, lam):
    X = np.asarray(X, dtype=float)
    S = sorted(S)

    n = X.shape[0]
    q = len(S)

    y = X[:, j]
    D = X[:, S]

    if q == 0:   #A node with no predecessors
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


def order_score(X, order, lam):   #Evaluates one supplied order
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

    for size in range(1, d + 1):  #Iterate over subset sizes
        for subset in combinations(nodes, size):
            S = frozenset(subset)   #Elements cannot be changed after creation

            OPT[S] = float("inf")

            for j in sorted(S):
                previous = S - {j}

                local, _ = local_score(X, j, previous, lam)
                candidate = OPT[previous] + local    #Implements recurrence

                if candidate < OPT[S]:
                    OPT[S] = candidate
                    last[S] = j
    
    S = frozenset(nodes)
    reverse_order = []

    while S:   #Until the set becomes empty
        j = last[S]
        reverse_order.append(j)
        S = S - {j}

    order = list(reversed(reverse_order))
    best_score = OPT[frozenset(nodes)]

    return order, best_score


def fit_order(X, order, lam):   #Reconstruct the weighted adjacency matrix for the selected order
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

    S = set(range(d))   #Start with all nodes
    reverse_order = []
    total_score = 0.0

    while S:
        best_node = None
        best_local = float("inf")

        for j in sorted(S):  #Evaluate every candidate
            predecessors = S - {j}

            score, _ = local_score(X, j, predecessors, lam)

            if score < best_local:  #Select the smallest score
                best_local = score
                best_node = j

        reverse_order.append(best_node)
        total_score += best_local
        S.remove(best_node)   #Record and remove selected node

    order = list(reversed(reverse_order))  #Reverse the sequence

    return order, total_score

def _swap_descent(X, initial_order, tol, score_fn):
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    order = list(initial_order)   #Creates a seperate list, does not modify the original one

    if len(order) != d or set(order) != set(range(d)):
        raise ValueError(
            "initial_order must contain every node exactly once."
        )

    if tol < 0:
        raise ValueError("tol must be nonnegative.")

    local_scores = {}  #Storing the current local scores

    for position, j in enumerate(order):
        S = order[:position]
        score = score_fn(j, S)
        local_scores[j] = score

    while True:
        improved = False

        for position in range(d - 1):
            a = order[position]
            b = order[position + 1]   
            #Selecting the pair

            P = order[:position]

            new_b = score_fn(b, P)
            new_a = score_fn(a, P + [b])

            old_pair_score = local_scores[a] + local_scores[b]
            new_pair_score = new_a + new_b

            if new_pair_score < old_pair_score - tol:   #Accept the swap only if it improves the score
                order[position], order[position + 1] = b, a   #Exchanges two nodes

                local_scores[a] = new_a
                local_scores[b] = new_b   #Update stored scores

                improved = True

        if not improved:
            break

    total_score = float(sum(local_scores.values()))

    return order, total_score
def swap_budget(d):
    return 100 if d >= 20 else 50


def adjacent_swap_search(X, initial_order=None, lam=0., tol=1e-8, *, seed=0, starts=None):
    """Keep the lowest original objective across distinct starts, first order included."""
    from math import factorial
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    count = swap_budget(d) if starts is None else starts
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= 100:
        raise ValueError("starts must be an integer from 1 to 100")
    count = min(count, factorial(d))
    if initial_order is None:
        initial_order = greedy_sink_peeling(X, lam)[0]
    orders = [tuple(initial_order)]
    if sorted(orders[0]) != list(range(d)):
        raise ValueError("Expected a permutation of node indices")
    rng = np.random.default_rng([42, d, seed])
    seen = set(orders)
    while len(orders) < count:
        candidate = tuple(rng.permutation(d).tolist())
        if candidate not in seen:
            orders.append(candidate)
            seen.add(candidate)

    # Cache scalar scores only within this dataset and regularization setting.
    cache = {}
    def score_fn(j, parents):
        key = (j, tuple(sorted(parents)))
        if key not in cache:
            cache[key] = local_score(X, j, key[1], lam)[0]
        return cache[key]

    return min((_swap_descent(X, order, tol, score_fn) for order in orders),
               key=lambda result: result[1])


if __name__ == "__main__":

    # --------------------------------------------------
    # Create a known four-node DAG
    # B_true[i, j] is the weight of edge i -> j.
    # --------------------------------------------------
    d = 4

    B_true = np.zeros((d, d))

    B_true[2, 0] = 0.5
    B_true[0, 3] = -0.4
    B_true[2, 3] = 0.2
    B_true[3, 1] = 0.3

    true_order = [2, 0, 3, 1]

    # One active root cause per observation.
    C = np.vstack([
        np.eye(d),
        -np.eye(d)
    ])

    # Solve X @ (I - B_true) = C.
    X = np.linalg.solve(
        (np.eye(d) - B_true).T,
        C.T
    ).T

    lam = 0.0

    assert np.allclose(
        X - X @ B_true,
        C,
        atol=1e-7
    )

    # --------------------------------------------------
    # Test 1: Local score with nonempty predecessors
    # --------------------------------------------------
    # x3 = -0.4*x0 + 0.2*x2 + c3
    #
    # local_score sorts S internally:
    # sorted([2, 0]) = [0, 2]
    # Therefore coefficients must be [-0.4, 0.2].
    score, coefficients = local_score(
        X,
        j=3,
        S=[2, 0],
        lam=lam
    )

    print("TEST 1 — Local score")
    print("Coefficients:", coefficients)
    print("Local score:", score)

    assert np.allclose(
        coefficients,
        [-0.4, 0.2],
        atol=1e-7
    )

    assert np.isclose(score, 2.0, atol=1e-7)

    print("PASSED")

    # --------------------------------------------------
    # Test 2: Score of the true order
    # --------------------------------------------------
    true_score = order_score(X, true_order, lam)

    print("\nTEST 2 — True-order score")
    print("Order:", true_order)
    print("Score:", true_score)

    assert np.isclose(true_score, 8.0, atol=1e-7)

    print("PASSED")

    # --------------------------------------------------
    # Test 3: Exact DP versus all 24 possible orders
    # --------------------------------------------------
    from itertools import permutations

    exact_order, exact_score = exact_order_search(X, lam)

    brute_order = None
    brute_score = float("inf")

    for candidate_order in permutations(range(d)):
        candidate_score = order_score(
            X,
            candidate_order,
            lam
        )

        if candidate_score < brute_score:
            brute_score = candidate_score
            brute_order = list(candidate_order)

    print("\nTEST 3 — Exact search")
    print("Exact order:", exact_order)
    print("Exact score:", exact_score)
    print("Exhaustive-search order:", brute_order)
    print("Exhaustive-search score:", brute_score)

    assert sorted(exact_order) == list(range(d))

    assert np.isclose(
        exact_score,
        brute_score,
        atol=1e-7
    )

    assert np.isclose(exact_score, 8.0, atol=1e-7)

    # Check that the returned order achieves the reported score.
    assert np.isclose(
        order_score(X, exact_order, lam),
        exact_score,
        atol=1e-7
    )

    print("PASSED")

    # --------------------------------------------------
    # Test 4: Reconstruct the matrix for the selected order
    # --------------------------------------------------
    B_est = fit_order(X, exact_order, lam)

    direct_score = (
        np.abs(X - X @ B_est).sum()
        + lam * np.abs(B_est).sum()
    )

    # Reorder both axes: allowed edges must be above the diagonal.
    B_ordered = B_est[np.ix_(exact_order, exact_order)]

    print("\nTEST 4 — Matrix reconstruction")
    print("Estimated weighted adjacency:")
    print(B_est)
    print("Direct matrix objective:", direct_score)

    assert np.allclose(
        np.tril(B_ordered),
        0.0,
        atol=1e-7
    )

    assert np.isclose(
        direct_score,
        exact_score,
        atol=1e-7
    )

    print("PASSED")

    print("\nAll tests passed.")

    # --------------------------------------------------
    # Test 5: Greedy sink peeling
    # --------------------------------------------------
    greedy_order, greedy_score = greedy_sink_peeling(X, lam)

    recalculated_score = order_score(X, greedy_order, lam)

    print("\nTEST 5 — Greedy sink peeling")
    print("Greedy order:", greedy_order)
    print("Greedy score:", greedy_score)
    print("Recalculated score:", recalculated_score)
    print("Exact score:", exact_score)

    # Every node must appear exactly once.
    assert sorted(greedy_order) == list(range(d))

    # The reported score must match the returned order.
    assert np.isclose(
        greedy_score,
        recalculated_score,
        atol=1e-7
    )

    # A heuristic cannot beat the global minimum.
    assert greedy_score >= exact_score - 1e-7

    # Check the fitted matrix and its objective.
    B_greedy = fit_order(X, greedy_order, lam)

    greedy_matrix_score = (
        np.abs(X - X @ B_greedy).sum()
        + lam * np.abs(B_greedy).sum()
    )

    assert np.isclose(
        greedy_matrix_score,
        greedy_score,
        atol=1e-7
    )

    assert np.allclose(
        np.tril(B_greedy[np.ix_(greedy_order, greedy_order)]),
        0.0,
        atol=1e-7
    )

    print("PASSED")

    # --------------------------------------------------
    # Test 6: Adjacent swaps from different starting orders
    # --------------------------------------------------
    tol = 1e-8

    starting_orders = [
        ("Greedy start", list(greedy_order)),
        ("Node-index order", [0, 1, 2, 3]),
        ("Reversed true order", list(reversed(true_order)))
    ]

    for name, initial_order in starting_orders:
        original_order = initial_order.copy()
        initial_score = order_score(X, initial_order, lam)

        swap_order, swap_score = adjacent_swap_search(
            X,
            initial_order,
            lam,
            tol=tol
        )

        print(f"\nTEST 6 — Adjacent swaps: {name}")
        print("Initial order:", initial_order)
        print("Initial score:", initial_score)
        print("Final order:", swap_order)
        print("Final score:", swap_score)

        assert sorted(swap_order) == list(range(d))

        # The input list must not have been modified.
        assert initial_order == original_order

        # Search must not increase the score.
        assert swap_score <= initial_score + 1e-7

        assert swap_score >= exact_score - 1e-7

        # Check the reported score independently.
        checked_score = order_score(X, swap_order, lam)

        assert np.isclose(
            swap_score,
            checked_score,
            atol=1e-7
        )

        # Independently evaluate every final adjacent neighbor.
        for position in range(d - 1):
            neighbor = swap_order.copy()

            neighbor[position], neighbor[position + 1] = (
                neighbor[position + 1],
                neighbor[position]
            )

            neighbor_score = order_score(X, neighbor, lam)

            assert neighbor_score >= checked_score - tol - 1e-7

        # Check adjacency reconstruction.
        B_swap = fit_order(X, swap_order, lam)

        swap_matrix_score = (
            np.abs(X - X @ B_swap).sum()
            + lam * np.abs(B_swap).sum()
        )

        assert np.isclose(
            swap_matrix_score,
            swap_score,
            atol=1e-7
        )

        assert np.allclose(
            np.tril(B_swap[np.ix_(swap_order, swap_order)]),
            0.0,
            atol=1e-7
        )

        print("PASSED")

    print("\nAll greedy and adjacent-swap tests passed.")