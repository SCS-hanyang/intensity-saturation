"""Render the completed CFG pilot from its full-precision summary table."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT=Path('/path/to/workspace/Linear_CFG/cfg_component_ablation_3models_20260925/plot_results.py').parent
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
MODELS=[('edm2s','EDM2-S'),('edm2xxl','EDM2-XXL'),('dit','DiT-XL/2')]
CONDS=['original','roundtrip','latent_own','latent_only','pixel_own','pixel_only','brightness']
LABELS=['Original','VAE roundtrip','Latent top-5 / own mean','Latent top-5 / only mean',
        'RGB top-5 / own mean','RGB top-5 / only mean','Brightness / only mean']
rows=list(csv.DictReader((ROOT/'summary.csv').open()))
assert len(rows)==21
DATA={(r['method'],r['condition']):r for r in rows}
assert len(DATA)==21
for r in rows:
 for metric in ['fid','recall']:
  assert np.isclose(float(r[f'cubic_{metric}'])-float(r[f'only_{metric}']),float(r[f'delta_{metric}']),atol=1e-12)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':17,
 'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':'#b7bec5','axes.labelcolor':'#263442',
 'text.color':'#263442','xtick.color':'#52616e','ytick.color':'#263442',
 'pdf.fonttype':42,'savefig.facecolor':'white'})
BLUE='#2878a5';ORANGE='#ba5941';TEAL='#269077';Y=np.arange(len(CONDS))

def vals(model,key):return np.array([float(DATA[model,c][key]) for c in CONDS])
def base(ax,col):
 ax.set_yticks(Y,LABELS);ax.set_ylim(6.65,-.65)
 ax.tick_params(axis='y',length=0,labelleft=(col==0),pad=9)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#e6e9ed',lw=.8)
 for y in [1.5,3.5,5.5]:ax.axhline(y,color='#dce1e6',lw=.8)
 ax.axhspan(-.5,1.5,color='#f4f6f8',zorder=0)

def footer(fig):
 fig.text(.02,.054,'Own mean: separate generated class means. Only mean: the CFG-only generated class mean.',fontsize=10,color='#52616e')
 fig.text(.02,.032,'Brightness: each cubic image shifted toward the CFG-only dataset mean; only images remain unchanged. Clipping follows each transform.',fontsize=10,color='#52616e')
 fig.text(.02,.010,'50,000 images per set  |  Cubic: z_max = 2, r = 5  |  Latent interventions include VAE reconstruction; compare with the roundtrip control.',fontsize=10,color='#52616e')

def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=220)
 plt.close(fig)

# Paired absolute values, with a separate range for each model.
fig,axs=plt.subplots(2,3,figsize=(17,10))
fig.suptitle('CFG only and cubic: component intervention results',fontsize=21,fontweight='bold',y=.985)
fig.legend(handles=[Line2D([],[],color=BLUE,marker='o',lw=0,label='CFG only'),
                    Line2D([],[],color=ORANGE,marker='D',lw=0,label='CFG cubic')],
           loc='upper center',bbox_to_anchor=(.56,.95),ncol=2,frameon=False,fontsize=12)
for col,(model,title) in enumerate(MODELS):
 for row,metric in enumerate(['fid','recall']):
  ax=axs[row,col];base(ax,col);scale=100 if metric=='recall' else 1
  b=vals(model,f'only_{metric}')*scale;c=vals(model,f'cubic_{metric}')*scale
  for y,x1,x2 in zip(Y,b,c):ax.plot([x1,x2],[y,y],color='#b6c0c8',lw=2.2,zorder=2)
  ax.scatter(b,Y,s=47,color=BLUE,edgecolor='white',linewidth=.7,zorder=3)
  ax.scatter(c,Y,s=43,color=ORANGE,marker='D',edgecolor='white',linewidth=.7,zorder=4)
  span=max(np.ptp(np.r_[b,c]),.05);ax.set_xlim(min(b.min(),c.min())-.16*span,max(b.max(),c.max())+.16*span)
  ax.set_xlabel('FID  (lower is better)' if metric=='fid' else 'Recall (%)  (higher is better)',labelpad=8)
  if row==0:ax.set_title(title,pad=12)
footer(fig);fig.subplots_adjust(left=.205,right=.985,top=.865,bottom=.13,wspace=.18,hspace=.29)
save(fig,'cfg_component_absolute')

# Common scales across models preserve cross-model difference comparisons.
fig,axs=plt.subplots(2,3,figsize=(17,10),sharex='row')
fig.suptitle('Cubic − only: remaining FID and recall gaps',fontsize=21,fontweight='bold',y=.985)
fig.legend(handles=[Patch(color=TEAL,label='Cubic better'),Patch(color=ORANGE,label='Only better'),
 Line2D([],[],color='#7b8792',ls='--',lw=1.3,label='Original gap')],
 loc='upper center',bbox_to_anchor=(.56,.95),ncol=3,frameon=False,fontsize=12)
for col,(model,title) in enumerate(MODELS):
 for row,metric in enumerate(['fid','recall']):
  ax=axs[row,col];base(ax,col);v=vals(model,f'delta_{metric}')*(100 if metric=='recall' else 1)
  good=v<0 if metric=='fid' else v>0
  ax.barh(Y,v,height=.55,color=np.where(good,TEAL,ORANGE),zorder=2)
  ax.axvline(0,color='#263442',lw=1.15,zorder=3)
  ax.axvline(v[0],color='#7b8792',ls='--',lw=1.3,zorder=3)
  for y,x in zip(Y,v):
   pad=.018 if metric=='fid' else .06
   ax.text(x+(pad if x>=0 else -pad),y,f'{x:+.3f}' if metric=='fid' else f'{x:+.2f}',
           va='center',ha='left' if x>=0 else 'right',fontsize=10)
  if metric=='fid':ax.set_xlim(-.30,.94);ax.set_xlabel('ΔFID  (negative favors cubic)',labelpad=8)
  else:ax.set_xlim(-3.08,.20);ax.set_xlabel('ΔRecall (percentage points; positive favors cubic)',labelpad=8,fontsize=10)
  if row==0:ax.set_title(title,pad=12)
footer(fig);fig.subplots_adjust(left=.205,right=.985,top=.865,bottom=.13,wspace=.18,hspace=.29)
save(fig,'cfg_component_gaps')
print('Saved two figures as PNG and PDF:',OUT)
