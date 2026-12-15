from pathlib import Path
import os,csv
ROOT=Path('/path/to/workspace/Linear_CFG/brightness_guidance_3models_20260925/plot_gap_reduction.py').parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
OUT=ROOT/'figures'
rows=list(csv.DictReader((OUT/'brightness_vs_only_gaps_data.csv').open()))
D={(r['model'],r['guidance'],r['metric'],r['comparison']):float(r['value']) for r in rows}
models=['EDM2-S','EDM2-XXL','DiT-XL/2'];guides=['CFG','APG','CFG++','guidance interval']
records=[]
for metric in ['fid','recall']:
 for model in models:
  for guide in guides:
   a=D[model,guide,metric,'cubic_minus_only'];b=D[model,guide,metric,'brightness_minus_only']
   assert abs(a)>0
   records.append(dict(model=model,guidance=guide,metric=metric,before=a,after=b,reduction_pct=100*(1-abs(b)/abs(a)),cubic_better_after=(b<0 if metric=='fid' else b>0)))
n=sum(r['reduction_pct']>0 for r in records);assert n==20
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdc7cc','text.color':'#263442','axes.labelcolor':'#263442','xtick.color':'#52616e','ytick.color':'#263442','pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(15,9.5),sharex=True,sharey=True)
fig.suptitle('Brightness correction narrows 20 of 24 metric gaps',fontsize=23,fontweight='bold',y=.98)
fig.text(.5,.935,'Absolute distance to the unchanged only baseline  •  3 models × 4 guidance methods × 2 metrics',ha='center',fontsize=12,color='#52616e')
colors=['#23967b','#c46b45'];ys=np.arange(12)+np.repeat([0,.7,1.4],4)
labels=[g for m in models for g in guides]
for ax,metric,title in zip(axs,['fid','recall'],['FID','Recall']):
 rs=[r for r in records if r['metric']==metric];v=np.array([r['reduction_pct'] for r in rs]);count=int((v>0).sum())
 ax.set_title(f'{title}: {count}/12 gaps reduced',fontsize=18,fontweight='bold',pad=22)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#e6e9ed',lw=.8)
 ax.axvspan(0,100,color='#eef8f4',zorder=0)
 ax.barh(ys,v,height=.62,color=np.where(v>0,colors[0],colors[1]),zorder=2)
 ax.axvline(0,color='#263442',lw=1.2)
 ax.set_yticks(ys,labels);ax.set_ylim(ys[-1]+.7,-1.0)
 ax.tick_params(axis='y',length=0,pad=10,labelleft=True)
 for y,x,r in zip(ys,v,rs):
  mark=' *' if x<0 and r['cubic_better_after'] else ''
  ax.text(x+(3 if x>=0 else -3),y,f'{x:+.1f}%{mark}',ha='left' if x>=0 else 'right',va='center',fontsize=11,fontweight='bold' if x>=0 else 'normal')
 for k,model in enumerate(models):
  y=ys[4*k]-.73
  ax.text(0,y,model,transform=ax.get_yaxis_transform(),fontsize=12,fontweight='bold',va='center')
  if k:ax.axhline(y-.24,color='#d4dce1',lw=.8)
 ax.set_xlim(-165,119);ax.set_xticks([-150,-100,-50,0,50,100])
 ax.set_xlabel('Reduction in absolute gap (%)',fontsize=12,labelpad=10)
fig.legend(handles=[Patch(color=colors[0],label='Narrower gap'),Patch(color=colors[1],label='Wider gap')],loc='lower center',bbox_to_anchor=(.55,.108),ncol=2,frameon=False,fontsize=12)
fig.text(.02,.090,'Reduction = 100 × (1 − |brightness cubic − only| / |original cubic − only|). Positive values indicate gap reduction.',fontsize=10.5,color='#52616e')
fig.text(.02,.063,'* Starred wider-gap cases favor cubic after correction; their larger absolute gap reflects an advantage for cubic.',fontsize=10.5,color='#52616e')
fig.text(.02,.036,'The remaining wider-gap case is DiT guidance interval FID, which increases after correction. Gap size and metric quality are distinct.',fontsize=10.5,color='#52616e')
fig.text(.02,.009,'50,000 images per condition  |  z_max = 2, r = 5  |  Descriptive comparisons; no significance test is implied.',fontsize=10.5,color='#52616e')
fig.subplots_adjust(left=.15,right=.97,top=.85,bottom=.21,wspace=.36)
for ext in ['png','pdf']:fig.savefig(OUT/f'brightness_absolute_gap_reduction.{ext}',dpi=230,facecolor='white')
with (OUT/'brightness_absolute_gap_reduction_data.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print('Reduced gaps',n,'of',len(records))
