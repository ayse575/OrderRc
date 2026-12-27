import numpy as np,csv
from graphlib import TopologicalSorter,CycleError
from pathlib import Path
p=Path(__file__).resolve().parent
f=np.load(p/'matrices.npz')
T=f['B_true']!=0
rows=[]
for i in [-1,0,1,2]:
 E=(f['B_est'] if i==-1 else np.load(p/f'sparserc_{i}.npy'))!=0
 for clean in [False,True]:
    if clean:np.fill_diagonal(E,False)
    dag=True
    try:list(TopologicalSorter({j:np.flatnonzero(E[:,j]).tolist() for j in range(100)}).static_order())
    except CycleError:dag=False
    shd=int((T!=E).sum()-((T & ~E) & (E & ~T).T).sum())
    rows.append(dict(method='Multi-Start Swap' if i==-1 else 'SparseRC',training_seed=i,remove_diagonal=clean,shd=shd,edges=E.sum(),loops=np.trace(E),tpr=(E&T).sum()/T.sum(),fdr=(E&~T).sum()/E.sum(),dag=dag))
with (p/'comparison.csv').open('w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
