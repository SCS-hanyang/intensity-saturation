#!/usr/bin/env python3
"""Plot baseline and cubic mean scores for cumulative ECA-reduction subsets."""
from pathlib import Path
import csv
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'app15-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app15/source/plot_quality_scores_5pct.py').parent
OUTPUT=SOURCE.parent
MODELS=['EDM2-S','EDM2-XXL','DiT-XL/2']
METHODS=['CFG','APG','CFG++']
COLORS=['#2878a5','#b9513c','#30936b']
PERCENTAGES=list(range(5,101,5))

def main():
 with (SOURCE/'quality_change_5pct_data.csv').open(newline='') as f:
  rows=list(csv.DictReader(f))
 assert len(rows)==180
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
  'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
 fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True,sharey='row')
 x=np.array(PERCENTAGES)
 for j,model in enumerate(MODELS):
  for i,(metric,label) in enumerate([('hps','HPSv2.1'),('precision','Precision')]):
   ax=axes[i,j]
   ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f' if metric=='hps' else '%.2f'))
   ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
   for method,color in zip(METHODS,COLORS):
    by_percent={int(r['top_percent']):r for r in rows if r['model']==model and r['guidance']==method}
    assert set(by_percent)==set(PERCENTAGES)
    group=[by_percent[k] for k in PERCENTAGES]
    assert [int(r['n']) for r in group]==[500*p for p in PERCENTAGES]
    for r in group:
     assert abs(float(r[f'{metric}_cubic'])-float(r[f'{metric}_base'])-float(r[f'{metric}_delta']))<1e-12
    for side,style,marker in [('base','--',None),('cubic','-','o')]:
     y=np.array([float(r[f'{metric}_{side}']) for r in group])
     assert np.isfinite(y).all() and np.all((y>=0)&(y<=1))
     ax.plot(x,y,color=color,ls=style,marker=marker,lw=2,ms=3.5)
   ax.grid(axis='y',alpha=.18);ax.set_xticks(x,PERCENTAGES)
   ax.tick_params(axis='x',labelsize=8,labelrotation=45)
   if i==0:ax.set_title(model,fontsize=13,fontweight='bold')
   if j==0:ax.set_ylabel(label)
 handles=[Line2D([0],[0],color=c,lw=2,label=m) for m,c in zip(METHODS,COLORS)]
 handles += [Line2D([0],[0],color='#444444',lw=2,ls='--',label='Baseline'),Line2D([0],[0],color='#444444',lw=2,marker='o',ms=3.5,label='+ Cubic (z=2)')]
 fig.suptitle('Image-quality scores in cumulative ECA-reduction subsets',fontsize=15,y=.99)
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.95),ncol=5,frameon=False)
 fig.supxlabel('Cumulative top fraction (%); largest ECA reduction first',y=.055)
 fig.text(.5,.014,'Mean scores over the same class/seed pairs. Top 5% to 100% of 50k pairs; independent ranking per method. HPS: raw score. Precision: proportion.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.08,1,.90))
 for ext in ['png','pdf']:fig.savefig(OUTPUT/f'quality_scores_5pct.{ext}',dpi=230)
 plt.close(fig)
 print('Saved',OUTPUT/'quality_scores_5pct.png')

if __name__=='__main__':main()
