import argparse,csv,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.data_generation import dataset
from experiments.runner import evaluate_search
from experiments.evaluation import metrics
from orderrc_core.orderrc import exact_order_search,greedy_sink_peeling,adjacent_swap_search,fit_order

ROOT=Path(__file__).resolve().parents[1]
METHODS=('Exact DP','Greedy','Multi-Start Swap')
FIELDS='edges shd tpr fdr B_error C_error shock_tpr shock_fpr'.split()
OMEGAS=(.05,.09,.10,.12,.15,.18,.20,.25,.30)
NOISE=(0.,.01,.025,.05,.075,.1)
LABELS={0.:'Reference',.01:'Light noise',.1:'Strong noise'}

def write(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def trial(task):
    d,seed,std,saved=task
    X,C,B=dataset(d,seed,dict(n=150,k=1,p=.1,std=std))
    searches=(lambda:exact_order_search(X,0.),lambda:greedy_sink_peeling(X,0.),
              lambda:adjacent_swap_search(X,greedy_sink_peeling(X,0.)[0],0., seed=seed))
    rows=[]
    losses=[]
    for method,search in zip(METHODS,searches):
        if d==20 and method=='Exact DP':
            continue
        if method in saved:
            r=saved[method]
            order=list(map(int,r['order'].split()))
            W=fit_order(X,order,0.)
            J=np.abs(X-X@W).sum()
            np.testing.assert_allclose(J/300,float(r['loss']),rtol=1e-7,atol=1e-8)
            np.testing.assert_allclose(metrics(X,np.where(abs(W)>.09,W,0.),B,C,.1),
                [float(r[k]) for k in FIELDS],rtol=1e-6,atol=1e-7)
        else:
            order,J,W,_=evaluate_search(X,0.,search)
        losses.append(J)
        valid=int(not np.tril(B[np.ix_(order,order)]).any())
        for omega in OMEGAS:
            H=np.where(abs(W)>omega,W,0.)
            values=metrics(X,H,B,C,.1)
            truth,pred=B!=0,H!=0
            rev=int((truth & pred.T).sum())
            extra=int((pred & ~(truth|truth.T)).sum())
            missed=int((truth & ~(pred|pred.T)).sum())
            assert rev+extra+missed==values[1]
            rows.append(dict(d=d,n=150,k=1,p=.1,std=std,seed=seed,method=method,
                omega=omega,source='Experiment 1' if method in saved else 'new',
                order=' '.join(map(str,order)),valid_order=valid,loss=J/300,
                recovered=int(values[1]==0),extra=extra,missing=missed,reversed=rev,
                **dict(zip(FIELDS,values))))
    assert losses[-1]<=losses[-2]+1e-6
    if d<=12: assert losses[0]<=losses[-1]+1e-6
    return rows

def run(sizes=(8,10,12),noise=NOISE,start=0,repeats=5,workers=3,folder=None,seeds=None):
    if 20 in sizes and set(sizes)!={20}:
        raise ValueError('Run 20 separately with --sizes 20.')
    only20=set(sizes)=={20}
    if folder is None:
        folder='results/multistart/experiment3_20' if only20 else 'results/multistart/experiment3'
    if seeds is None:
        seeds=range(start,start+repeats)
    seeds=sorted(set(seeds))
    if only20 and (ROOT/folder).resolve() in [(ROOT/'results'/'multistart'/s).resolve() for s in ['experiment3','experiment3_exact20','experiment3_pilot']]:
        raise ValueError('Use the default separate heuristic results folder.')

    out=ROOT/folder
    out.mkdir(exist_ok=True,parents=True)
    cache=out/'checkpoints'
    cache.mkdir(exist_ok=True)
    saved={}
    source=ROOT/'results/multistart/experiment1/runs.csv'
    if source.exists():
        with source.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                std=float(r['std'])
                if r['scenario']==LABELS.get(std) and int(r['n'])==150 and float(r['p'])==.1 and int(r['k'])==1:
                    saved.setdefault((int(r['d']),int(r['seed']),std),{})[r['method']]=r
    tasks=[]
    for d in sorted(set(sizes)):
        for std in sorted(set(noise)):
            for seed in seeds:
                key=(d,seed,std)
                tasks.append((*key,saved.get(key,{})))
    def target(t):
        return cache / f'd{t[0]}_seed{t[1]}_std{t[2]}.csv'
    todo=[t for t in tasks if not target(t).exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,(task,rows) in enumerate(zip(todo,pool.map(trial,todo)),1):
                write(target(task),rows)
                print(i,'/',len(todo),task[:3],flush=True)
    rows=[]
    for t in tasks:
        with target(t).open() as f:
            rows.extend(csv.DictReader(f))
    groups={}
    for r in rows:
        key=tuple(r[k] for k in ('d','std','method','omega'))
        groups.setdefault(key,[]).append(r)
    summary=[]
    for (d,std,m,w),group in groups.items():
        rec=dict(d=d,std=std,method=m,omega=w,trials=len(group))
        for field in FIELDS+['extra','missing','reversed','recovered','valid_order','loss']:
            a=np.array([float(r[field]) for r in group])
            a=a[np.isfinite(a)]
            rec[field+'_mean']=a.mean() if len(a) else np.nan
            rec[field+'_sd']=a.std(ddof=1) if len(a)>1 else np.nan
            rec[field+'_count']=len(a)
        summary.append(rec)
    write(out/'runs.csv',rows)
    write(out/'summary.csv',summary)
    print(len(tasks),'requested datasets,',len(rows),'threshold evaluations')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes',nargs='+',type=int,choices=[*range(3,13),20],default=(8,10,12),help="Use --sizes 20 separately for Greedy and Multi-Start Swap.")
    parser.add_argument('--noise',nargs='+',type=float,default=NOISE)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--folder')
    parser.add_argument('--seeds',type=int,nargs='+')
    run(**vars(parser.parse_args()))
