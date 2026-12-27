"""Usage: python compare.py PATH_TO_ORDERRC PATH_TO_SPARSE_RC"""
from pathlib import Path
import sys,os,json,csv,time,tempfile,contextlib,hashlib
import torch
import numpy as np
import networkx as nx
project,upstream=[Path(x).resolve() for x in sys.argv[1:]]
sys.path[:0]=[str(project),str(upstream/'sparserc')]
import sparserc
from experiments.evaluation import metrics
from experiments.benchmark import FIELDS
out=Path(__file__).resolve().parent
folder=project/'results/multistart/reference100_n500'
with np.load(folder/'matrices.npz') as f:
    X,B,C,W=[f[k] for k in ['X','B_true','C','B_est']]
assert X.shape==(500,100)
np.testing.assert_allclose(X-X@B,C,atol=1e-8)
torch.set_num_threads(2)
sparserc.device='cpu'
rows=[]
def report(method,seed,H,seconds):
    assert np.isfinite(H).all()
    dag=nx.is_directed_acyclic_graph(nx.from_numpy_array(H,create_using=nx.DiGraph))
    v=metrics(X,H,B,C,.1)
    row=dict(method=method,init_seed=seed,dag=dag,seconds=seconds,thresholded_loss=np.abs(X-X@H).sum()/(2*len(X)),**dict(zip(FIELDS,map(float,v))))
    rows.append(row)
    print(row,flush=True)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=row)
        w.writeheader()
        w.writerows(rows)
meta=json.loads((folder/'result.json').read_text())
assert meta['stats'][-1]['K']==50 and meta['omega']==.09
report('Multi-Start Adjacent Swap',0,W,meta['search_seconds'])
for seed in [0,1,2]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    with tempfile.TemporaryDirectory(dir=out) as tmp,contextlib.chdir(tmp):
        Path('results').mkdir()
        with (out/f'train_{seed}.log').open('w') as log,contextlib.redirect_stdout(log):
            t=time.perf_counter()
            H=sparserc.sparserc_solver(X,lambda1=0,lambda2=1,epochs=5000,omega=.09)
            seconds=time.perf_counter()-t
        np.save(out/f'sparserc_{seed}.npy',H)
        report('SparseRC',seed,H,seconds)
(out/'settings.json').write_text(json.dumps(dict(torch=torch.__version__,solver_sha256=hashlib.sha256(Path(sparserc.__file__).read_bytes()).hexdigest(),data_seed=0,d=100,n=500,p=.1,std=0,omega=.09,lambda1=0,lambda2=1,epochs=5000,device='cpu',threads=2),indent=2))
