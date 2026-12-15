#!/usr/bin/env python3
"""Render cumulative paired HPSv2.1 and Precision changes in 5-percent increments."""
from pathlib import Path
import csv
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'app15-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np

SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app15/source/plot_quality_change_5pct.py').parent
OUTPUT=SOURCE.parent
MODELS=['EDM2-S','EDM2-XXL','DiT-XL/2']
METHODS=['CFG','APG','CFG++','CFG_L']
PERCENTAGES=list(range(5,101,5))
COLORS=['#2878a5','#b9513c','#30936b','#8a63b8']

def main():
 with (SOURCE/'quality_change_5pct_data.csv').open(newline='') as f:
  rows=list(csv.DictReader(f))
 assert len(rows)==180
 with (SOURCE/'quality_change_5pct_cfg_l_data.csv').open(newline='') as f:
  extra=list(csv.DictReader(f))
 assert len(extra)==60 and all(r['guidance']=='CFG_L' for r in extra)
 rows+=extra
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,
  'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
 fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True,sharey='row')
 x=np.array(PERCENTAGES)
 for j,model in enumerate(MODELS):
  for i,(metric,scale,label) in enumerate([
   ('hps',1,'Δ HPSv2.1'),('precision',1,'Δ Precision')]):
   ax=axes[i,j]
   if metric=='precision':
    ax.yaxis.set_major_locator(MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
   for method,color in zip(METHODS,COLORS):
    by_interval={int(r['top_percent']):r for r in rows if r['model']==model and r['guidance']==method}
    assert set(by_interval)==set(PERCENTAGES)
    group=[by_interval[k] for k in PERCENTAGES]
    assert [int(r['n']) for r in group]==[500*p for p in PERCENTAGES]
    for r in group:
     assert abs(float(r[f'{metric}_delta'])-(float(r[f'{metric}_cubic'])-float(r[f'{metric}_base'])))<1e-12
    y=np.array([float(r[f'{metric}_delta']) for r in group])*scale
    ax.plot(x,y,marker='o',color=color,lw=2,ms=3.5,
     label='guidance interval' if method=='CFG_L' else method)
   ax.axhline(0,color='#444444',lw=.9,ls='--')
   ax.grid(axis='y',alpha=.18);ax.set_xticks(np.arange(10,101,10));ax.tick_params(axis='both',labelsize=10);ax.tick_params(axis='x',labelrotation=0)
   if i==0:ax.set_title(model,fontsize=16.9,fontweight='bold')
   if j==0:ax.set_ylabel(label,fontsize=13)
 handles,labels=axes[0,0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.995),ncol=4,frameon=False,fontsize=13)
 fig.tight_layout(rect=(0,0,1,.94))
 for ext in ['png','pdf']:
  fig.savefig(OUTPUT/f'quality_change_5pct.{ext}',dpi=230)
 plt.close(fig)
 print('Saved',OUTPUT/'quality_change_5pct.png')

if __name__=='__main__':main()
