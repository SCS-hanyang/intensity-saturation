#!/usr/bin/env python3
"""Render paired HPSv2.1 and Precision changes from the bundled rank-bin table."""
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

SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app15/source/plot_quality_change_bins.py').parent
OUTPUT=SOURCE.parent
MODELS=['EDM2-S','EDM2-XXL','DiT-XL/2']
METHODS=['CFG','APG','CFG++']
INTERVALS=['0-10%','10-20%','20-30%','30-40%','40-50%','50-100%']
LABELS=['0–10','10–20','20–30','30–40','40–50','50–100']
COLORS=['#2878a5','#b9513c','#30936b']

def main():
 with (SOURCE/'quality_change_bins_data.csv').open(newline='') as f:
  rows=list(csv.DictReader(f))
 assert len(rows)==54
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
  'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
 fig,axes=plt.subplots(2,3,figsize=(12.5,7),sharex=True,sharey='row')
 x=np.arange(6)
 for j,model in enumerate(MODELS):
  for i,(metric,scale,label) in enumerate([
   ('hps',1,'Δ HPSv2.1'),('precision',1,'Δ Precision')]):
   ax=axes[i,j]
   if metric=='precision':
    ax.yaxis.set_major_locator(MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
   for method,color in zip(METHODS,COLORS):
    by_interval={r['rank_interval']:r for r in rows if r['model']==model and r['guidance']==method}
    assert set(by_interval)==set(INTERVALS)
    group=[by_interval[k] for k in INTERVALS]
    assert [int(r['n']) for r in group]==[5000]*5+[25000]
    for r in group:
     assert abs(float(r[f'{metric}_delta'])-(float(r[f'{metric}_cubic'])-float(r[f'{metric}_base'])))<1e-12
    y=np.array([float(r[f'{metric}_delta']) for r in group])*scale
    ax.plot(x,y,marker='o',color=color,lw=2,ms=5,label=method)
   ax.axhline(0,color='#444444',lw=.9,ls='--')
   ax.grid(axis='y',alpha=.18);ax.set_xticks(x,LABELS)
   if i==0:ax.set_title(model,fontsize=13,fontweight='bold')
   if j==0:ax.set_ylabel(label)
 fig.suptitle('Image-quality change by non-overlapping ECA-reduction rank interval',fontsize=15,y=.99)
 handles,labels=axes[0,0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False)
 fig.supxlabel('Non-overlapping rank interval (%); largest ECA reduction first',y=.055)
 fig.text(.5,.014,'Δ = cubic − baseline. First five bins: 5k pairs each; last bin: 25k. Same pairs before/after; independent ranking per method. Cubic z=2.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.08,1,.90))
 for ext in ['png','pdf']:
  fig.savefig(OUTPUT/f'quality_change_bins.{ext}',dpi=230)
 plt.close(fig)
 print('Saved',OUTPUT/'quality_change_bins.png')

if __name__=='__main__':main()
