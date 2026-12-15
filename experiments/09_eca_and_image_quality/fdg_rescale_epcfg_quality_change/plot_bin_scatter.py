import pathlib,csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=pathlib.Path(__file__).resolve().parent
names=['CFG','APG','CFG++','Guidance interval','FDG','CFG rescale','EP-CFG']
colors=['#287fa6','#bf5139','#2e9873','#8b63b8','#222222','#d49a00','#ce69a8']
pairs={}
for name,stem in [('CFG','CFG'),('APG','APG'),('CFG++','CFGpp')]:
 with gzip.open(P.parent/'ECA_to_image_quality/data'/f'generated_50k_{stem}_paired.csv.gz','rt') as f:data=sorted(csv.DictReader(f),key=lambda r:int(r['index']))
 assert [int(r['index']) for r in data]==list(range(50000))
 pairs[name]=[tuple(np.array([float(r[k+'_'+s]) for r in data]) for k in ['eca','hps','precision']) for s in ['base','cubic']]
for name,base,ours,suffix in [('Guidance interval','edm2-s-limited_interval','edm2-s-limited_interval_with_ours','paired_metrics'),('FDG','fdg_low1_high4','fdg_low1_high4_ours_r5_z2p5','per_image'),('CFG rescale','rescale_phi0p5','rescale_phi0p5_ours_r5_z2p5','per_image'),('EP-CFG','epcfg_p45_p55','epcfg_p45_p55_ours_r5_z2p5','per_image')]:
 pairs[name]=[]
 for run in [base,ours]:
  with np.load(P/f'{run}_{suffix}.npz') as z:
   assert np.array_equal(z['indices'],np.arange(50000))
   pairs[name].append(tuple(z[k].astype(float) for k in ['eca','hps','precision']))
old=list(csv.DictReader((P/'summary_all_methods_bins.csv').open()));rows=[]
for name in names:
 b,c=pairs[name];de=b[0]-c[0];ix=np.lexsort((np.random.default_rng(20260923).permutation(50000),-de))
 for i in range(10):
  s=ix[i*5000:(i+1)*5000];r=dict(method=name,bin=i+1,start_percent=i*10,end_percent=(i+1)*10,n=5000,eca_base=float(b[0][s].mean()),eca_ours=float(c[0][s].mean()),eca_reduction=float(de[s].mean()),total_eca_reduction_contribution=float(de[s].sum()/50000),hps_delta=float((c[1][s]-b[1][s]).mean()*100),precision_delta_pp=float((c[2][s]-b[2][s]).mean()*100))
  check=next(x for x in old if x['method']==name and int(x['bin_start_percent'])==i*10)
  for k in ['eca_reduction','hps_delta','precision_delta_pp']:assert abs(r[k]-float(check[k]))<1e-11
  rows.append(r)
 assert abs(sum(r['total_eca_reduction_contribution'] for r in rows if r['method']==name)-de.mean())<1e-12
with (P/'bin_scatter_data.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
for key,title,stem,limits in [('hps_delta','Δ HPSv2.1','eca_hps_by_bin',(-.16,.65)),('precision_delta_pp','Δ Precision (percentage points)','eca_precision_by_bin',(-1.6,5.1))]:
 fig,axs=plt.subplots(2,4,figsize=(16,8.6),sharex=True,sharey=True)
 fig.subplots_adjust(left=.065,right=.98,bottom=.17,top=.84,hspace=.3,wspace=.15)
 fig.suptitle('ECA contribution and '+('HPSv2.1' if key=='hps_delta' else 'precision')+' change by rank interval',fontsize=19,y=.98)
 fig.text(.5,.925,'EDM2-S · Disjoint 10% bins · 5,000 paired images per bin',ha='center',fontsize=12,color='#555')
 for ax,name,col in zip(axs.flat,names,colors):
  rr=[r for r in rows if r['method']==name];x=np.array([r['eca_base'] for r in rr]);y=np.array([r[key] for r in rr]);d=np.array([r['eca_reduction'] for r in rr]);sizes=np.abs(d)*4200
  ax.set(xlim=(-.055,.48),ylim=limits,title=name);ax.grid(alpha=.12);ax.axvline(.02656453,c='#aaa',ls='--',lw=1);ax.axhline(0,c='#999',ls=':',lw=1)
  ax.plot(x,y,c=col,alpha=.35,lw=1,zorder=1)
  pos=d>1e-14;neg=d< -1e-14;zero=~(pos|neg)
  ax.scatter(x[pos],y[pos],s=sizes[pos],c=col,alpha=.7,edgecolors='white',lw=.7,zorder=3)
  ax.scatter(x[neg],y[neg],s=sizes[neg],facecolors='none',edgecolors=col,lw=1.7,zorder=3)
  ax.scatter(x[zero],y[zero],s=35,marker='x',c=col,lw=1.4,zorder=3)
  ax.set_xticks([0,.1,.2,.3,.4])
 legend=axs.flat[7];legend.axis('off')
 legend.text(0,1,'How to read',transform=legend.transAxes,fontsize=13,fontweight='bold',va='top')
 legend.text(0,.87,'1: 0–10%    …    10: 90–100%\nRanked by ECA reduction\n\nFilled circle: ECA decreases\nOpen circle: ECA increases\n×: no ECA change\n\nDashed line: train mean\nECA@10 = 0.02656453',transform=legend.transAxes,va='top',linespacing=1.6,fontsize=10)
 handles=[legend.scatter([],[],s=v*4200,facecolors='#bbb',edgecolors='#666') for v in [.01,.10,.25]]
 legend.legend(handles,['0.01','0.10','0.25'],title='|Bin-mean ECA change|\n(circle area)',loc='lower left',bbox_to_anchor=(-.03,-.15),frameon=False,ncol=3,fontsize=9,handletextpad=1.5,columnspacing=2)
 fig.supxlabel('Baseline mean ECA contribution within each bin',y=.105,fontsize=13);fig.supylabel(title,x=.012,fontsize=13)
 fig.text(.5,.025,'Δ = Ours − baseline. Each bin contributes 1/10 of its mean ECA reduction to the overall ECA@10 reduction.\nOurs: r=5; z_max=2 (CFG/APG/CFG++/interval), 2.5 (FDG/rescale/EP-CFG). Train mean is a reference, not a threshold.\nOriginal-resolution train vs. 512×512 generated images; tied reductions use fixed-seed ordering.',ha='center',fontsize=9,color='#555')
 fig.canvas.draw()
 # Place bin labels in display coordinates, avoiding other labels and markers.
 for ax,name,col in zip(axs.flat,names,colors):
  rr=[r for r in rows if r['method']==name];points=[ax.transData.transform((r['eca_base'],r[key])) for r in rr];used=[];bb=ax.get_window_extent()
  for j,(r,point) in enumerate(zip(rr,points)):
   candidates=[]
   for radius in [14,24,36,50,66]:
    for angle in [45,135,-45,-135,0,180,90,-90]:
     off=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])*radius;center=point+off;rect=(center[0]-9,center[1]-8,center[0]+9,center[1]+8)
     if rect[0]<bb.x0+2 or rect[2]>bb.x1-2 or rect[1]<bb.y0+2 or rect[3]>bb.y1-2:continue
     overlaps=sum(not(rect[2]<q[0] or rect[0]>q[2] or rect[3]<q[1] or rect[1]>q[3]) for q in used)
     near=sum(np.linalg.norm(center-q)<12 for q in points)
     candidates.append((overlaps*1000+near*100+radius,off,rect))
   _,off,rect=min(candidates,key=lambda v:v[0]);used.append(rect)
   ax.annotate(str(j+1),xy=(r['eca_base'],r[key]),xytext=off*72/fig.dpi,textcoords='offset points',ha='center',va='center',fontsize=8,color='#222',bbox=dict(fc='white',ec='none',alpha=.75,pad=.2),arrowprops=dict(arrowstyle='-',color=col,alpha=.4,lw=.6),zorder=4)
 for ext in ['png','pdf','svg']:fig.savefig(P/f'{stem}.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)
(P/'bin_scatter_validation.json').write_text(json.dumps(dict(status='passed',bins=70,all_bin_metrics_match_previous=True,weighted_bin_contributions_match_overall=True,tie_seed=20260923),indent=2))
print('Created 2 figures; all 70 bin metrics verified.')
