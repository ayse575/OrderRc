import csv,statistics as st,math
from pathlib import Path
out=Path(__file__).resolve().parent
rows=list(csv.DictReader((out/'runs.csv').open()))
groups={}
for r in rows:groups.setdefault((int(r['d']),r['scenario'],r['method']),{})[int(r['seed'])]=r
summary=[]
for (d,s,m),g in groups.items():
    if len(g)!=5:continue
    rec=dict(d=d,scenario=s,method=m)
    for k in ['shd','tpr','fdr','edges','dag','loops']:
        a=[float(r[k]) for r in g.values() if math.isfinite(float(r[k]))]
        rec[k]=round(st.mean(a),4) if a else ''
    rec['sd_shd']=round(st.stdev(float(r['shd']) for r in g.values()),3)
    if m!='SparseRC':
        delta=[int(r['shd'])-int(groups[d,s,'SparseRC'][i]['shd']) for i,r in g.items()]
        rec.update(wins=sum(x<0 for x in delta),ties=delta.count(0),losses=sum(x>0 for x in delta))
    else:rec.update(wins='',ties='',losses='')
    summary.append(rec)
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
for d,s in dict.fromkeys((r['d'],r['scenario']) for r in summary):
    print(d,s,[(r['shd'],r['wins'] if r['wins']!='' else r['dag']) for r in summary if r['d']==d and r['scenario']==s])
