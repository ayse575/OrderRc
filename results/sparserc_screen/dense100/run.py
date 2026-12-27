import os,sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,sys.argv[1])
import numpy as np
from experiments.experiment1 import BASE
from experiments.data_generation import dataset
from experiments.evaluation import metrics
from experiments.benchmark import FIELDS
from orderrc_core.orderrc import adjacent_swap_search,greedy_sink_peeling,fit_order
out=Path(__file__).resolve().parent
BASE=dict(BASE,n=500,p=.5)
X,C,B=dataset(100,0,BASE)
def solve(i,initial):
    t=time.perf_counter()
    if initial is None:
        initial,J0=greedy_sink_peeling(X,0.)
    order,J=adjacent_swap_search(X,initial,0.,starts=1)
    r=dict(index=i,initial=list(initial),order=order,J=J,seconds=time.perf_counter()-t)
    if i==0:r['greedy_J']=J0
    return r

if __name__=='__main__':
    t=time.perf_counter()
    rng=np.random.default_rng([42,100,0])
    orders=[None]+[rng.permutation(100).tolist() for _ in range(49)]
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        futures=[pool.submit(solve,i,x) for i,x in enumerate(orders)]
        with (out/'starts.jsonl').open('w') as f:
            for future in as_completed(futures):
                r=future.result()
                rows.append(r)
                print(json.dumps(r),file=f,flush=True)
                if len(rows)%5==0 or r['index']==0:print(len(rows),round(time.perf_counter()-t,1),min(x['J'] for x in rows),flush=True)
    elapsed=time.perf_counter()-t
    rows.sort(key=lambda r:r['index'])
    assert len(set(tuple(r['initial']) for r in rows))==50
    stats=[]
    for k in (0,1,50):
        r=min(rows[:max(1,k)],key=lambda x:x['J'])
        order=r['order'] if k else r['initial']
        J=r['J'] if k else r['greedy_J']
        W=fit_order(X,order,0.)
        np.testing.assert_allclose(J,np.abs(X-X@W).sum(),atol=1e-6)
        H=np.where(abs(W)>.09,W,0.)
        assert not np.tril(H[np.ix_(order,order)]).any()
        vals=metrics(X,H,B,C,.1)
        item=dict(K=k,index=r['index'],objective=J,**dict(zip(FIELDS,map(float,vals))))
        print(item,flush=True)
        stats.append(item)
    np.savez(out/'matrices.npz',X=X,C=C,B_true=B,B_raw=W,B_est=H)
    print('seconds',elapsed)
    (out/'result.json').write_text(json.dumps(dict(d=100,seed=0,**BASE,omega=.09,lam=0,workers=6,search_seconds=elapsed,total_seconds=time.perf_counter()-t,order=order,stats=stats),indent=2))


