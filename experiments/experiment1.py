import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .data_generation import dataset
from .benchmark import FIELDS
from .evaluation import metrics
from .runner import evaluate_search
from orderrc_core.orderrc import exact_order_search,greedy_sink_peeling,adjacent_swap_search

BASE = dict(n=150,k=1,p=.1,std=0.,low=.1,high=.9,uniform=False,scale=False)
SCENARIOS = {
    'Reference': {},
    'Fewer samples':dict(n=50),
    'Dense DAG':dict(k=2),
    'Moderate shocks':dict(p=.3),
    'Frequent shocks':dict(p=.5),
    'Light noise':dict(std=.01),
    'Strong noise':dict(std=.1),
    'Larger weights':dict(low=.5,high=2.),
    'Uniform amplitudes':dict(uniform=True),
    'Unit variance':dict(scale=True),
}
METHODS = ['Exact DP','Greedy','Multi-Start Swap']

def trial(task):
    d,seed,label,limit=task
    c={**BASE,**SCENARIOS[label]}
    X,C,B=dataset(d,seed,c)
    scale=X.std(axis=0) if c['scale'] else np.ones(d)
    scale[scale==0]=1.
    Z=X/scale
    use20 = d == 20 and c['std'] == 0
    exact = use20 or (d != 20 and d <= limit)
    def search_exact():
        if use20:
            from .exact20 import solve_lazy
            return solve_lazy(Z)
        return exact_order_search(Z,0.)
    searches=[search_exact,lambda:greedy_sink_peeling(Z,0.),
              lambda:adjacent_swap_search(Z,greedy_sink_peeling(Z,0.)[0],0., seed=seed)]
    rows=[]
    for idx in range(0 if exact else 1,3):
        order,J,W,t=evaluate_search(Z,0.,searches[idx])
        if idx==0: optimum=J
        if idx==1: greedy=J
        if idx==2: assert J<=greedy+1e-6
        if exact: assert J>=optimum-1e-6
        # Convert coefficients back to original units before applying the edge threshold.
        W=W*scale[None,:]/scale[:,None]
        H=np.where(abs(W)>.09,W,0.)
        values=metrics(X,H,B,C,.1)
        rows.append(dict(d=d,seed=seed,scenario=label,method=METHODS[idx],**c, exact_limit=20 if use20 else limit,order=' '.join(map(str,order)),seconds=t,loss=J/(2*len(X)),
            gap=(J-optimum)/(2*len(X)) if exact else '',
            recovered=int(values[1]==0),normalized_shd=values[1]/np.count_nonzero(B),
            **dict(zip(FIELDS,values))))
    return rows

def write(file,rows):
    with file.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def run(sizes=(6,8,10,12,20),seeds=range(5),exact_limit=12,workers=5,folder='results/multistart/experiment1_exact20'):
    path=Path(folder)
    path.mkdir(exist_ok=True,parents=True)
    tasks=[(d,s,label,exact_limit) for d in sizes for label in SCENARIOS for s in seeds]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task,result in zip(tasks,pool.map(trial,tasks)):
            rows.extend(result)
            if task[1]==seeds[-1]:
                write(path/'runs.csv',rows)
                print(task[0],task[2],len(rows),flush=True)
    summarize(path,rows)

def summarize(path,rows):
    summary=[]
    for d,label,name in dict.fromkeys((r['d'],r['scenario'],r['method']) for r in rows):
        group=[r for r in rows if (r['d'],r['scenario'],r['method'])==(d,label,name)]
        row=dict(d=d,scenario=label,method=name,trials=len(group))
        for field in ['recovered','normalized_shd','seconds','loss','gap']+FIELDS:
            vals=np.array([r[field] for r in group if r[field]!=''],float)
            vals=vals[np.isfinite(vals)]
            row[field+'_mean']=vals.mean() if len(vals) else ''
            row[field+'_sd']=vals.std(ddof=1) if len(vals)>1 else ''
            row[field+'_count']=len(vals)
        summary.append(row)
    write(path/'summary.csv',summary)


def reference40():
    """Two prespecified 40-node reference datasets, outside the five-seed sweep."""
    path=Path('results/multistart/reference40_k100')
    path.mkdir(exist_ok=True,parents=True)
    rows=[]
    for seed in (1,2):
        rows.extend(trial((40,seed,'Reference',12)))
    write(path/'runs.csv',rows)
    summarize(path,rows)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference40',action='store_true')
    if parser.parse_args().reference40:
        reference40()
    else:
        run()
