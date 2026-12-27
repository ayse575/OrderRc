"""Compare 50 paired starts per size using the archived r=1 results."""
from experiments.extended_swap import ROOT, OUT, data, source, extended_swap
from orderrc_core.orderrc import fit_order
from experiments.evaluation import metrics
import numpy as np
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def compare():
    target=ROOT/'results'/'insertion_r2'
    with (ROOT/'results/experiment4_objective/orders.csv').open() as f:
        baseline={(int(r['d']),int(r['index'])):r for r in csv.DictReader(f)
                  if r['stage']=='final' and int(r['n'])==500}
    pairs=[]
    summary=[]
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for col,d in enumerate((50,100)):
        X,C,B=data(d)
        original=sorted(map(json.loads,(source(d)/'starts.jsonl').read_text().splitlines()),key=lambda r:r['index'])
        groups=[]
        names=['Adjacent','Extended','Insertion']
        for folder in (None,OUT,target):
            if folder is None:
                group=[]
                for i in range(50):
                    old=baseline[d,i]
                    assert list(map(int,old['order'].split()))==original[i]['order']
                    np.testing.assert_allclose(float(old['objective']),original[i]['J'])
                    group.append(dict(original[i],**{k:float(old[k]) for k in ['shd','tpr','fdr','edges','ovr']}))
            else:
                group=sorted(map(json.loads,(folder/f'd{d}.jsonl').read_text().splitlines()),key=lambda r:r['index'])
            assert len(group)==50
            for i,r in enumerate(group):
                assert r['index']==i and r['initial']==original[i]['initial']
                pairs.append(dict(d=d,method=names[len(groups)],**{k:r[k] for k in ['index','J','shd','tpr','fdr','ovr','edges']}))
            best=min(group,key=lambda r:r['J'])
            W=fit_order(X,best['order'],0.)
            np.testing.assert_allclose(np.abs(X-X@W).sum(),best['J'],rtol=1e-8)
            vals=metrics(X,np.where(abs(W)>.09,W,0.),B,C,.1)
            np.testing.assert_allclose(vals[:4],[best[k] for k in ('edges','shd','tpr','fdr')])
            summary.append(dict(d=d,method=names[len(groups)],**{k:best[k] for k in ['index','J','shd','tpr','fdr','ovr','edges']},
                                mean_shd=np.mean([r['shd'] for r in group]),min_shd=min(r['shd'] for r in group)))
            groups.append(group)
        for j in (0,1):
            ax=axes[j,col]
            x,y=[np.array([r['shd'] for r in groups[l]]) for l in (j,2)]
            lo,hi=min(x.min(),y.min()),max(x.max(),y.max())
            ax.plot([lo,hi],[lo,hi],ls='--',color='#939393')
            ax.scatter(x,y,c=np.where(x>y,'#008574',np.where(x<y,'#ca4b32','#788597')),alpha=.65)
            counts=(sum(y<x),sum(y==x),sum(y>x))
            print(d,names[j],*counts,flush=True)
            ax.set(title=f'{d} nodes · insertion lower / equal / higher: %d / %d / %d'%counts,
                   xlabel=names[j]+' swap SHD',ylabel='Insertion SHD')
            ax.grid(alpha=.15)
    save(target/'summary.csv',summary)
    save(target/'paired.csv',pairs)
    fig.suptitle('Same starting orders · 500 observations · seed 0')
    fig.savefig(target/'comparison.png',dpi=160)

if __name__=='__main__':
    compare()
