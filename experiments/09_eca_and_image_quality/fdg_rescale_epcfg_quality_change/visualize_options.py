import pathlib,csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
P=pathlib.Path(__file__).resolve().parent;O=P/'visualization_options';O.mkdir(exist_ok=True)
names=['CFG','APG','CFG++','Guidance interval','FDG','CFG rescale','EP-CFG']
summary={r['method']:r for r in csv.DictReader((P/'summary_all_methods.csv').open()) if float(r['top_percent'])==100}
rows=[]
for name in names:
 if name in ['CFG','APG','CFG++']:
  stem={'CFG':'CFG','APG':'APG','CFG++':'CFGpp'}[name]
  with gzip.open(P.parent/'ECA_to_image_quality/data'/f'generated_50k_{stem}_paired.csv.gz','rt') as f: data=list(csv.DictReader(f))
  b=np.mean([float(r['eca_base']) for r in data]);a=np.mean([float(r['eca_cubic']) for r in data])
 else:
  base,ours,suffix={'FDG':('fdg_low1_high4','fdg_low1_high4_ours_r5_z2p5','per_image'),'CFG rescale':('rescale_phi0p5','rescale_phi0p5_ours_r5_z2p5','per_image'),'EP-CFG':('epcfg_p45_p55','epcfg_p45_p55_ours_r5_z2p5','per_image'),'Guidance interval':('edm2-s-limited_interval','edm2-s-limited_interval_with_ours','paired_metrics')}[name]
  with np.load(P/f'{base}_{suffix}.npz') as z:b=z['eca'].mean()
  with np.load(P/f'{ours}_{suffix}.npz') as z:a=z['eca'].mean()
 r=summary[name];assert abs(b-a-float(r['eca_reduction']))<1e-10
 rows.append(dict(method=name,eca_base=b,eca_ours=a,eca_reduction=b-a,hps_delta=float(r['hps_delta']),precision_delta_pp=float(r['precision_delta_pp'])))
with (O/'data.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
b=np.array([r['eca_base'] for r in rows]);a=np.array([r['eca_ours'] for r in rows]);d=b-a;h=np.array([r['hps_delta'] for r in rows]);pr=np.array([r['precision_delta_pp'] for r in rows]);ref=.02656453
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
foot='EDM2-S · 50k pairs/method · Δ = Ours − baseline. Ours: r=5; z_max=2 (CFG/APG/CFG++/interval), 2.5 (FDG/rescale/EP-CFG).\nTrain mean is a reference, not a threshold: original-resolution train images vs. 512×512 generated images.'
def save(fig,name):
 fig.text(.5,.012,foot,ha='center',fontsize=8,color='#555')
 for ext in ['png','pdf','svg']:fig.savefig(O/f'{name}.{ext}',dpi=190,bbox_inches='tight')
 plt.close(fig)
# A: area proportional to absolute ECA reduction; diverging precision colors.
fig,ax=plt.subplots(figsize=(10.5,7));fig.subplots_adjust(bottom=.30,top=.87,right=.86)
norm=TwoSlopeNorm(vmin=-1.4,vcenter=0,vmax=1.4)
sc=ax.scatter(b,h,s=d*44000,c=pr,cmap='RdBu',norm=norm,edgecolors='#333',linewidth=.8,alpha=.9,zorder=3)
ax.axvline(ref,color='#777',ls='--',lw=1.2);ax.axhline(0,color='#999',ls=':',lw=1)
ax.text(ref+.001,.285,'ImageNet train mean\n0.02656453',fontsize=9,va='top',color='#555')
offsets=[(14,8),(10,12),(10,10),(12,-15),(-60,15),(12,-23),(12,3)]
for x,y,n,off in zip(b,h,names,offsets):ax.annotate(n,(x,y),xytext=off,textcoords='offset points',fontsize=10)
ax.set(xlabel='Baseline ECA@10',ylabel='Δ HPSv2.1',xlim=(-.003,.115),ylim=(-.10,.32));ax.grid(alpha=.15)
fig.suptitle('A  |  Baseline ECA, quality change and reduction magnitude',fontsize=16,y=.97)
cax=fig.add_axes([.885,.28,.022,.46]);cb=fig.colorbar(sc,cax=cax);cb.set_label('Δ Precision (percentage points)')
handles=[plt.scatter([],[],s=v*44000,facecolors='#ddd',edgecolors='#555') for v in [.005,.015,.03]]
ax.legend(handles,['0.005','0.015','0.030'],title='ECA reduction (bubble area)',ncol=3,loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,labelspacing=1.2,handletextpad=1.7,columnspacing=3)
save(fig,'A_bubble')
# B: aligned rows, no multivariate size decoding needed.
fig,axs=plt.subplots(1,3,figsize=(14,6.8),sharey=True,gridspec_kw={'width_ratios':[2.25,1,1]});fig.subplots_adjust(left=.14,right=.97,top=.79,bottom=.17,wspace=.25)
y=np.arange(7)
for i in y:axs[0].plot([a[i],b[i]],[i,i],color='#6c91aa',lw=4,alpha=.7)
axs[0].scatter(b,y,facecolors='white',edgecolors='#315b7c',s=65,zorder=3,label='Baseline');axs[0].scatter(a,y,c='#315b7c',s=65,zorder=3,label='+ Ours')
axs[0].axvline(ref,color='#b34e32',ls='--',lw=1.2,label='ImageNet train mean')
axs[0].set_yticks(y,names);axs[0].invert_yaxis();axs[0].set(xlabel='ECA@10',title='Baseline → + Ours',xlim=(0,.108));axs[0].legend(loc='lower left',bbox_to_anchor=(-.02,1.12),ncol=3,fontsize=9,frameon=False)
for ax,vals,title in [(axs[1],h,'Δ HPSv2.1'),(axs[2],pr,'Δ Precision (pp)')]:
 ax.barh(y,vals,color=['#287f94' if v>=0 else '#bd554d' for v in vals],height=.48);ax.axvline(0,c='#666',lw=.8);ax.set_title(title)
 for i,v in enumerate(vals):ax.annotate(f'{v:+.3f}',(v,i),xytext=(4 if v>=0 else -4,0),textcoords='offset points',va='center',ha='left' if v>=0 else 'right',fontsize=9)
 ax.set_xlim(min(-.10,vals.min()*1.6),vals.max()*1.4)
for ax in axs:ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('B  |  ECA before and after Ours, alongside quality changes',fontsize=16,y=.97)
fig.text(.14,.855,'Dashed line: ImageNet train mean ECA@10 = 0.02656453',fontsize=10,color='#b34e32')
save(fig,'B_aligned_comparison')
# C: before-after plane: distance below equality reflects absolute reduction.
fig,ax=plt.subplots(figsize=(10.5,7.5));fig.subplots_adjust(bottom=.30,top=.88,right=.84)
normh=TwoSlopeNorm(vmin=-.28,vcenter=0,vmax=.28)
sc=ax.scatter(b,a,s=100+pr*360,c=h,cmap='RdBu',norm=normh,edgecolors='#333',alpha=.95,zorder=3)
ax.plot([0,.11],[0,.11],ls=':',c='#888',label='No ECA change');ax.axvline(ref,c='#b34e32',ls='--',lw=1);ax.axhline(ref,c='#b34e32',ls='--',lw=1)
ax.text(.105,ref+.002,'Train mean',color='#b34e32',ha='right',fontsize=9)
for i,n in enumerate(names):
 off=[(10,10),(10,-15),(10,8),(32,32),(35,-35),(45,0),(10,1)][i];ax.annotate(n,(b[i],a[i]),xytext=off,textcoords='offset points',fontsize=10,arrowprops=dict(arrowstyle='-',color='#888',lw=.7) if i in [3,4,5] else None)
ax.set(xlabel='Baseline ECA@10',ylabel='ECA@10 with Ours',xlim=(-.002,.11),ylim=(-.003,.105));ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.12)
fig.suptitle('C  |  ECA before–after map',fontsize=16,y=.97)
cax=fig.add_axes([.865,.30,.022,.44]);fig.colorbar(sc,cax=cax).set_label('Δ HPSv2.1')
handles=[plt.scatter([],[],s=100+v*360,facecolors='#ddd',edgecolors='#555') for v in [0,.5,1.0]]
ax.legend(handles,['0.0','+0.5','+1.0'],title='Δ Precision (pp)',ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,columnspacing=2)
save(fig,'C_before_after_map')
print(json.dumps(rows,indent=2));print('SAVED',O)
