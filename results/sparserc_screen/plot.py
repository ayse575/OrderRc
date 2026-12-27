from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
records=list(csv.DictReader(open('summary.csv')))
fig,axes=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
for ax,sc,title in zip(axes,['Frequent shocks','Larger weights','Strong noise'],['Shock activation p = 0.5','Weight magnitude 0.5–2','Noise SD = 0.1']):
    for m,lab,col,mark in [('SparseRC','SparseRC','#c85b32','s'),('Multi-Start Swap','Multi-Start Swap','#146c88','o'),('Exact DP','Exact DP','#49955d','^')]:
        sub=sorted([r for r in records if r['scenario']==sc and r['method']==m],key=lambda x:int(x['d']))
        ax.plot([int(r['d']) for r in sub],[float(r['shd']) for r in sub],color=col,label=lab,marker=mark,lw=2)
        if sc=='Frequent shocks' and m=='SparseRC':
            ax.plot([int(r['d']) for r in sub],[float(r['shd'])-float(r['loops']) for r in sub],color=col,ls='--',label='SparseRC, diagonal removed')
    ax.set(title=title,xlabel='Nodes',xticks=[8,10,12,20],ylabel='Mean SHD',ylim=(-.7,None))
    ax.grid(alpha=.2)
axes[0].legend(frameon=False,fontsize=8)
fig.suptitle('OrderRC and SparseRC on matched graphs · 5 seeds per size · 150 observations')
fig.savefig('conditions.png',dpi=160)
