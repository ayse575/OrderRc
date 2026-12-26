import numpy as np


def generate(n=1000, d=20, k=4, p=0.1, std=0.01, seed=42, fixed=False):
    """Preserve the original demo and pilot random sequence."""
    config = dict(n=n, k=k, p=p, std=std, fixed=fixed)
    return dataset(d, seed, config, paired=False)


def dataset(d, seed, c, *, paired=True):
    """Return observations, shocks and edge weights. Paired scenarios share random draws."""
    n, p, std = c['n'], c['p'], c['std']
    m = c['k'] * d
    i, j = np.triu_indices(d, 1)
    if not 0 <= p <= 1 or std < 0:
        raise ValueError("Expected 0 <= p <= 1 and nonnegative noise SD")
    if not 0 <= m <= len(i):
        raise ValueError("Invalid edge count for this DAG")
    if paired:
        streams = np.random.SeedSequence([seed, d]).spawn(6)
        graph, weights, activation, amplitude, source, measurement = map(np.random.default_rng, streams)
        order = graph.permutation(d)
        pos = graph.permutation(len(i))[:m]
        count = len(i)
    else:
        graph = weights = activation = amplitude = source = measurement = np.random.default_rng(seed)
        pos = graph.choice(len(i), m, replace=False)
        order = graph.permutation(d)
        count = m
    B = np.zeros((d, d))
    signs = weights.choice([-1, 1], count)
    magnitudes = weights.uniform(c.get('low', .1), c.get('high', .9), count)
    B[order[i[pos]], order[j[pos]]] = (signs * magnitudes)[:m]
    shape = (n, d)
    mask = activation.random((1 if c.get('fixed') else n, d)) < p
    C = mask * (amplitude.random(shape) if c.get('uniform') else amplitude.standard_normal(shape))
    Nf = std * source.standard_normal(shape)
    Ns = std * measurement.standard_normal(shape)
    X = np.linalg.solve((np.eye(d) - B).T, (C + Nf).T).T + Ns
    if std == 0:
        np.testing.assert_allclose(X - X @ B, C, atol=1e-8)
    return X, C, B