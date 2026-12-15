"""Paired metric gaps against unchanged only images, from completed measurements."""
from pathlib import Path
import os,csv
ROOT=Path('/path/to/workspace/Linear_CFG/brightness_guidance_3models_20260925/plot_gaps.py').parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
MODELS=['EDM2-S','EDM2-XXL','DiT-XL/2'];GUIDES=['CFG','APG','CFG++','guidance interval']
rows=list(csv.DictReader((ROOT/'summary.csv').open()));assert len(rows)==9
D={(r['model'],r['guidance']):r for r in rows};assert len(D)==9
cfg_rows=list(csv.DictReader((ROOT.parent/'cfg_component_ablation_3models_20260925/summary.csv').open()))
cfg={(r['method'],r['condition']):r for r in cfg_rows}
for key,model in zip(['edm2s','edm2xxl','dit'],MODELS):
 original=cfg[key,'original'];brightness=cfg[key,'brightness']
 record=dict(model=model,guidance='CFG')
 for metric in ['fid','recall']:
  assert np.isclose(float(original[f'only_{metric}']),float(brightness[f'only_{metric}']),atol=1e-12,rtol=0)
  record[f'only_{metric}']=original[f'only_{metric}']
  record[f'cubic_{metric}']=original[f'cubic_{metric}']
  record[f'brightness_{metric}']=brightness[f'cubic_{metric}']
 D[model,'CFG']=record
assert len(D)==12
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':19,'axes.titleweight':'bold',
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bec6ce',
 'text.color':'#263442','axes.labelcolor':'#263442','xtick.color':'#52616e','ytick.color':'#263442','pdf.fonttype':42})
COLORS=['#bc5a43','#27957e']
fig,axs=plt.subplots(2,3,figsize=(16,10),sharex='row')
fig.suptitle('Effect of brightness correction on the gap to only',fontsize=21,fontweight='bold',y=.975)
fig.legend(handles=[Patch(color=COLORS[0],label='Cubic − only'),Patch(color=COLORS[1],label='Brightness cubic − only')],
 loc='upper center',bbox_to_anchor=(.56,.929),ncol=2,frameon=False,fontsize=13)
export=[]
for col,model in enumerate(MODELS):
 for row,metric in enumerate(['fid','recall']):
  ax=axs[row,col];scale=100 if metric=='recall' else 1
  ax.set_yticks(range(len(GUIDES)),GUIDES);ax.set_ylim(len(GUIDES)-.35,-.65)
  ax.tick_params(axis='y',length=0,labelleft=col==0,pad=10)
  ax.set_axisbelow(True);ax.grid(axis='x',color='#e6e9ed',lw=.8)
  for y in np.arange(len(GUIDES)-1)+.5:ax.axhline(y,color='#e6e9ed',lw=.8)
  ax.axvline(0,color='#263442',lw=1.2,zorder=3)
  for j,variant in enumerate(['cubic','brightness']):
   v=np.array([(float(D[model,g][f'{variant}_{metric}'])-float(D[model,g][f'only_{metric}']))*scale for g in GUIDES])
   yy=np.arange(len(GUIDES))+(-.17 if j==0 else .17)
   ax.barh(yy,v,height=.28,color=COLORS[j],zorder=2)
   for y,x,g in zip(yy,v,GUIDES):
    pad=.013 if metric=='fid' else .05
    ax.text(x+(pad if x>=0 else -pad),y,f'{x:+.3f}' if metric=='fid' else f'{x:+.2f}',
      va='center',ha='left' if x>=0 else 'right',fontsize=10.5)
    export.append(dict(model=model,guidance=g,metric=metric,comparison=f'{variant}_minus_only',value=float(x),unit='FID' if metric=='fid' else 'percentage points'))
  if row==0:ax.set_title(model,pad=15);ax.set_xlim(-.48,.53);ax.set_xlabel('ΔFID  (negative is better)',labelpad=9)
  else:ax.set_xlim(-2.48,.63);ax.set_xlabel('ΔRecall (%p)  (positive is better)',labelpad=9)
fig.text(.015,.059,'Both differences use the same unchanged only baseline. Values closer to zero indicate a smaller absolute gap.',fontsize=10.5,color='#52616e')
fig.text(.015,.034,'Brightness cubic: each image shifted toward its guidance-matched only-set RGB mean, followed by clipping and rounding.',fontsize=10.5,color='#52616e')
fig.text(.015,.009,'50,000 images per condition  |  Cubic: z_max = 2, r = 5  |  Recall differences are in percentage points.',fontsize=10.5,color='#52616e')
fig.subplots_adjust(left=.145,right=.985,top=.82,bottom=.16,wspace=.19,hspace=.37)
for ext in ['png','pdf']:fig.savefig(OUT/f'brightness_vs_only_gaps.{ext}',dpi=230,facecolor='white')
with (OUT/'brightness_vs_only_gaps_data.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(export[0]));w.writeheader();w.writerows(export)
print('Saved',OUT/'brightness_vs_only_gaps.png')
