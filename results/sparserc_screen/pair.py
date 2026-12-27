import csv,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
data=list(csv.DictReader((p/'runs.csv').open()))
result=[]
for label in dict.fromkeys(r['scenario'] for r in data):
    sub=[r for r in data if r['scenario']==label]
    for method in ['Exact DP','Multi-Start Swap']:
        a=[r for r in sub if r['method']==method]
        b=[next(v for v in sub if v['d']==r['d'] and v['seed']==r['seed'] and v['method']=='SparseRC') for r in a]
        x=[int(r['shd']) for r in a]
        y=[int(r['shd']) for r in b]
        z=[v-int(r['loops']) for v,r in zip(y,b)]
        def wins(ref):return sum(v<w for v,w in zip(x,ref))
        rec=dict(scenario=label,method=method,N=len(x),mean_SHD=st.mean(x),SparseRC=st.mean(y),no_self_SparseRC=st.mean(z),wins=wins(y),wins_no_self=wins(z),SparseRC_DAGs=sum(int(r['dag']) for r in b))
        result.append(rec)
with (p/'paired.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
