import csv
from pathlib import Path
from itertools import product
import numpy as np
from experiments.data_generation import generate
from experiments.evaluation import metrics
from experiments.runner import evaluate_search
from orderrc_core.orderrc import exact_order_search, greedy_sink_peeling, adjacent_swap_search

FIELDS = "edges shd tpr fdr B_error C_error shock_tpr shock_fpr".split()

def run(seeds=range(10), probabilities=(.05,.1,.3), noise=(0.,.01), d=5, n=150, k=1,
        omega=.09, epsilon=.1, lambda1=0., folder="results/multistart/pilot", exact=True):
    path = Path(folder)
    path.mkdir(exist_ok=True, parents=True)
    lam = 2*n*lambda1
    rows = []
    for seed in seeds:
        references = {}
        for p, std in product(probabilities, noise):
            X,C,B = generate(n,d,k,p,std,seed,False)
            ref = references.setdefault(p,(C,B))
            assert np.array_equal(C,ref[0]) and np.array_equal(B,ref[1])
            if std == 0:
                np.testing.assert_allclose(X-X@B,C,atol=1e-9)
            searches = {}
            if exact:
                searches["Exact DP"] = lambda: exact_order_search(X,lam)
            searches["Greedy"] = lambda: greedy_sink_peeling(X,lam)
            searches["Multi-Start Swap"] = lambda: adjacent_swap_search(X,greedy_sink_peeling(X,lam)[0],lam, seed=seed)
            scores = {}
            for name, search in searches.items():
                order,J,W,seconds = evaluate_search(X,lam,search)
                scores[name] = J
                if exact:
                    assert J >= scores["Exact DP"]-1e-6
                estimate = np.where(abs(W)>omega,W,0.)
                values = metrics(X,estimate,B,C,epsilon)
                rows.append(dict(seed=seed,d=d,n=n,k=k,p=p,std=std,omega=omega,epsilon=epsilon,
                    lambda1=lambda1,method=name,order=" ".join(map(str,order)),seconds=seconds,
                    loss=J/(2*n),gap=(J-scores["Exact DP"])/(2*n) if exact else np.nan,
                    recovered=int(values[1]==0),**dict(zip(FIELDS,values))))
            assert scores["Multi-Start Swap"] <= scores["Greedy"]+1e-6
        print("Completed seed",seed,flush=True)
    summary=[]
    for p,std,name in product(probabilities,noise,searches):
        group=[r for r in rows if (r["p"],r["std"],r["method"])==(p,std,name)]
        row=dict(p=p,std=std,method=name,trials=len(group))
        for field in ["recovered","loss","gap","seconds"]+FIELDS:
            a=np.array([r[field] for r in group])
            a=a[np.isfinite(a)]
            row[field+"_mean"]=a.mean() if len(a) else np.nan
            row[field+"_sd"]=a.std(ddof=1) if len(a)>1 else np.nan
            row[field+"_count"]=len(a)
        summary.append(row)
    for filename,records in [('runs',rows),('summary',summary)]:
        with (path/(filename+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    return summary

if __name__ == '__main__':
    run()
