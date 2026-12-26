import numpy as np
def ratio(a,b):
    return a/b if b else np.nan

def relative(est, true):
    return ratio(np.linalg.norm(est-true), np.linalg.norm(true))

def metrics(X, B, B_true, C_true, epsilon):
    T, E = B_true != 0, B != 0
    tp = (T & E).sum()
    shd = np.logical_xor(T | T.T, E | E.T).sum()//2 + (T & E.T).sum()
    C = X-X@B
    active, found = C_true != 0, np.abs(C) > epsilon*np.abs(C).max()
    return [E.sum(), shd, ratio(tp,T.sum()), ratio(E.sum()-tp,E.sum()),
            relative(B,B_true), relative(C,C_true),
            ratio((active & found).sum(),active.sum()), ratio((~active & found).sum(),(~active).sum())]
