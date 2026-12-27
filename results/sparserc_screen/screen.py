"""Usage: python screen.py OrderRc SparseRC. Requires torch, numpy, scipy and networkx."""
from pathlib import Path
import sys,json,csv,tempfile,contextlib,os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
project,upstream=[Path(x).resolve() for x in sys.argv[1:]]
sys.path[:0]=[str(project),str(upstream/'sparserc')]
from experiments.experiment1 import dataset,BASE,SCENARIOS
from experiments.evaluation import metrics
from orderrc_core.orderrc import fit_order
out=Path(__file__).resolve().parent
source=project/'results/multistart/experiment1_exact20/runs.csv'
saved={(int(r['d']),r['scenario'],int(r['seed']),r['method']):r for r in csv.DictReader(source.open())}
def trial(task):
    import torch,networkx as nx,sparserc
    torch.set_num_threads(1)
    sparserc.device='cpu'
    d,label,seed=task
    cfg={**BASE,**SCENARIOS[label]}
    X,C,B=dataset(d,seed,cfg)
    scale=X.std(0) if cfg['scale'] else np.ones(d)
    scale[scale==0]=1
    Z=X/scale
    records=[]
    for method in ['Exact DP','Multi-Start Swap','SparseRC']:
        if method=='SparseRC':
            torch.manual_seed(seed)
            with tempfile.TemporaryDirectory(dir=out) as tmp,contextlib.chdir(tmp),open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
                Path('results').mkdir()
                W=sparserc.sparserc_solver(Z,lambda1=0,lambda2=1,epochs=5000,omega=0.)
        else:
            r=saved.get((*task,method))
            if not r:continue
            W=fit_order(Z,list(map(int,r['order'].split())),0.)
            np.testing.assert_allclose(np.abs(Z-Z@W).sum()/(2*len(X)),float(r['loss']),atol=1e-7)
        W=W*scale[None,:]/scale[:,None]
        assert np.isfinite(W).all()
        H=np.where(abs(W)>.09,W,0.)
        edges,shd,tpr,fdr=metrics(X,H,B,C,.1)[:4]
        if method!='SparseRC':assert shd==float(r['shd'])
        T,E=B!=0,H!=0
        # Each insertion, deletion or reversal costs one, including cyclic predictions.
        edits=int((T!=E).sum()-((T & ~E) & (E & ~T).T).sum())
        dag=nx.is_directed_acyclic_graph(nx.from_numpy_array(H,create_using=nx.DiGraph))
        if dag:assert edits==shd
        records.append(dict(d=d,scenario=label,seed=seed,method=method,shd=edits,tpr=tpr,fdr=fdr,edges=edges,dag=int(dag),loops=np.trace(E),**cfg))
    return records
if __name__=='__main__':
    jobs=[(d,label,seed) for d in (10,20,12,8) for label in SCENARIOS for seed in range(5)]
    with ProcessPoolExecutor(4) as pool,(out/'runs.csv').open('w',newline='') as f:
        for i,rows in enumerate(pool.map(trial,jobs)):
            if i==0:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
            w.writerows(rows);f.flush()
            if i%5==4:print(i+1,jobs[i][:2],flush=True)
