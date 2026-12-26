from pathlib import Path
from time import perf_counter
import argparse, hashlib, json, sys
import numpy as np
if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.data_generation import dataset
from experiments.evaluation import metrics
from orderrc_core.orderrc import local_score, exact_order_search, fit_order

ROOT = Path(__file__).resolve().parents[1]


def score_table(X, j):
    # Index masks by the remaining nodes in ascending order.
    nodes = [i for i in range(X.shape[1]) if i != j]
    table = np.empty(1 << len(nodes))
    calls = 0
    def visit(required, allowed):
        # For required subset S subset allowed, the LP optimum on allowed
        # is a lower bound. If S contains its support the bound is attained.
        nonlocal calls
        bits = [i for i in range(len(nodes)) if allowed & (1 << i)]
        score, beta = local_score(X, j, [nodes[i] for i in bits], 0.)
        calls += 1
        for i, weight in zip(bits, beta):
            bit = 1 << i
            if weight != 0 and not (required & bit):
                # Disjoint branch for the first omitted active coefficient.
                visit(required, allowed ^ bit)
                required |= bit
        # Fill every remaining mask with one NumPy slice.
        index = tuple(1 if required & (1<<i) else slice(None) if allowed & (1<<i)
                      else 0 for i in reversed(range(len(nodes))))
        table.reshape((2,)*len(nodes))[index] = score
    visit(0,len(table)-1)
    return table,calls


def solve(X, folder, check=False):
    d=X.shape[1]
    tables=[]
    total=0
    for j in range(d):
        path=folder/f'node_{j}.npz'
        if not path.exists():
            start=perf_counter()
            table,calls=score_table(X,j)
            tmp=folder/f'node_{j}.tmp.npz'
            np.savez(tmp,table=table,calls=calls,seconds=perf_counter()-start)
            tmp.replace(path)
        with np.load(path) as entry:
            table=entry['table']
            total+=int(entry['calls'])
            print(f"Target {j+1}/{d} | {int(entry['calls'])} local solves | {float(entry['seconds']):.2f} s",flush=True)
        if check:
            nodes=[i for i in range(d) if i!=j]
            for mask,value in enumerate(table):
                S=[i for k,i in enumerate(nodes) if mask & (1<<k)]
                assert np.isclose(local_score(X,j,S,0.)[0],value,atol=1e-7,rtol=1e-9)
        tables.append(table)
    order,cost = subset_dp(tables)
    seconds=0.
    for j in range(d):
        with np.load(folder/f'node_{j}.npz') as entry:
            seconds+=float(entry['seconds'])
    return order,cost,total,seconds


def run(n=150,seed=0,d=20,check=False):
    if not 3<=d<=20 or n<1 or (check and d>8):
        raise ValueError('Use 3 to 20 nodes, positive n and at most 8 nodes for exhaustive checks.')
    X,C,B=dataset(d,seed,dict(n=n,k=1,p=.1,std=0.))
    key=hashlib.sha256(X.tobytes()).hexdigest()[:16]
    folder=ROOT/'results'/'exact20'/f'd{d}_n{n}_seed{seed}_{key}'
    folder.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    order,J,calls,table_seconds=solve(X,folder,check)
    W=fit_order(X,order,0.)
    seconds=perf_counter()-start
    assert sorted(order)==list(range(d)) and not np.tril(W[np.ix_(order,order)]).any()
    np.testing.assert_allclose(np.abs(X-X@W).sum(),J,rtol=1e-8,atol=1e-6)
    if check:
        _,baseline=exact_order_search(X,0.)
        np.testing.assert_allclose(baseline,J,rtol=1e-9,atol=1e-7)
        print('All local scores and original DP optimum verified.')
    H=np.where(abs(W)>.09,W,0.)
    vals=metrics(X,H,B,C,.1)
    report=dict(d=d,n=n,seed=seed,p=.1,k=1,std=0.,lam=0.,omega=.09,
                order=order,objective=J,loss=J/(2*n),transitions=d*2**(d-1),
                table_calls=calls,table_seconds=table_seconds,elapsed_this_run=seconds)
    for name,v in zip('edges shd tpr fdr B_error C_error shock_tpr shock_fpr'.split(),vals):
        report[name]=float(v) if np.isfinite(v) else None
    np.savez(folder/'matrices.npz',X=X,C=C,B_true=B,B_raw=W,B_est=H)
    result=json.dumps(report,indent=2)
    (folder/'result.json').write_text(result)
    print(result)
    return report

def subset_dp(tables):
    d=len(tables)
    masks=np.arange(1<<d,dtype=np.int32)
    sizes=np.zeros(len(masks),dtype=np.int32)
    for j in range(d):
        sizes+=(masks>>j)&1
    dp=np.full(len(masks),np.inf)
    dp[0]=0.
    last=np.full(len(masks),-1,dtype=np.int8)
    for size in range(1,d+1):
        layer=masks[sizes==size]
        for j in range(d):
            bit=1<<j
            cur=layer[(layer&bit)!=0]
            prev=cur^bit
            # Remove the target bit to index its compact table.
            idx=(prev&(bit-1)) | ((prev>>(j+1))<<j)
            cost=dp[prev]+tables[j][idx]
            better=cost<dp[cur]
            dp[cur[better]]=cost[better]
            last[cur[better]]=j
    order=[]
    mask=len(dp)-1
    while mask:
        j=int(last[mask])
        if j<0: raise RuntimeError('Invalid DP state')
        order.append(j)
        mask^=1<<j
    return order[::-1],float(dp[-1])


def solve_lazy(X):
    """Exact20 subset DP with lower bounds for unresolved predecessor sets.

    For each candidate set T, solve first on its superset U. Its score
    lower-bounds T. If T contains the optimal support, equality holds.
    Otherwise exclude a missing active predictor and tighten the bound
    for all subsets of that reduced U. Stop only when an optimal DP
    path attains its lower bound at every node.
    """
    d=X.shape[1]
    full=(1<<(d-1))-1
    tables=[np.zeros(1<<(d-1)) for _ in range(d)]
    cache=[{} for _ in range(d)]
    nodes=[[k for k in range(d) if k!=j] for j in range(d)]
    def solve_set(j,U):
        if U not in cache[j]:
            bits=[i for i in range(d-1) if U & (1<<i)]
            score,beta=local_score(X,j,[nodes[j][i] for i in bits],0.)
            active=sorted(((abs(w),1<<i) for w,i in zip(beta,bits) if w!=0),reverse=True)
            cache[j][U]=(score,active)
            view=tables[j].reshape((2,)*(d-1))[tuple(slice(None) if U&(1<<i) else slice(0,1)
                                                     for i in reversed(range(d-1)))]
            np.maximum(view,score,out=view)
        return cache[j][U]
    for j in range(d):
        solve_set(j,full)
    while True:
        order,bound=subset_dp(tables)
        prefix=set()
        for j in order:
            T=sum(1<<i for i,k in enumerate(nodes[j]) if k in prefix)
            prefix.add(j)
            U=full
            while True:
                score,active=solve_set(j,U)
                missing=next((bit for _,bit in active if not T&bit),0)
                if not missing:break
                U ^= missing
        cost=sum(tables[j][sum(1<<i for i,k in enumerate(nodes[j]) if k in order[:pos])]
                 for pos,j in enumerate(order))
        if cost<=bound+1e-8:
            return order,float(cost)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n',type=int,default=150)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--d',type=int,default=20)
    parser.add_argument('--check',action='store_true')
    run(**vars(parser.parse_args()))


