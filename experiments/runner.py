import numpy as np
from time import perf_counter
from orderrc_core.orderrc import fit_order

def evaluate_search(X, lam, search):
    d = X.shape[1]
    start = perf_counter()
    order, score = search()
    B = fit_order(X, order, lam)
    elapsed = perf_counter() - start
    assert sorted(order) == list(range(d))
    assert not np.tril(B[np.ix_(order, order)]).any()
    np.testing.assert_allclose(score, np.abs(X-X@B).sum()+lam*np.abs(B).sum(), atol=1e-7)
    return order, score, B, elapsed
