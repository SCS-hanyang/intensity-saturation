import pathlib,csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=pathlib.Path(__file__).resolve().parent
OLD=OUT.parent/'ECA_to_image_quality/data'
names=['CFG','APG','CFG++','Guidance interval','FDG','CFG rescale','EP-CFG']
pairs={}
for name,stem in [('CFG','CFG'),('APG','APG'),('CFG++','CFGpp')]:
 with gzip.open(OLD/f'generated_50k_{stem}_paired.csv.gz','rt') as f:data=sorted(csv.DictReader(f),key=lambda r:int(r['index']))
 assert [int(r['index']) for r in data]==list(range(50000))
 pairs[name]=[tuple(np.array([float(r[k+'_'+s]) for r in data]) for k in ['eca','hps','precision']) for s in ['base','cubic']]
for name,base,ours,suffix in [('Guidance interval','edm2-s-limited_interval','edm2-s-limited_interval_with_ours','paired_metrics'),('FDG','fdg_low1_high4','fdg_low1_high4_ours_r5_z2p5','per_image'),('CFG rescale','rescale_phi0p5','rescale_phi0p5_ours_r5_z2p5','per_image'),('EP-CFG','epcfg_p45_p55','epcfg_p45_p55_ours_r5_z2p5','per_image')]:
 pairs[name]=[]
 for run in [base,ours]:
  with np.load(OUT/f'{run}_{suffix}.npz') as z:
   assert np.array_equal(z['indices'],np.arange(50000))
   pairs[name].append(tuple(z[k].astype(float) for k in ['eca','hps','precision']))
rows=[];checks=[]
cumulative=list(csv.DictReader((OUT/'summary_all_methods.csv').open()))
for name in names:
 b,c=pairs[name];de=b[0]-c[0];order=np.lexsort((np.random.default_rng(20260923).permutation(50000),-de))
 assert np.array_equal(np.sort(order),np.arange(50000))
 for i in range(10):
  sel=order[i*5000:(i+1)*5000]
  r=dict(method=name,bin_start_percent=i*10,bin_end_percent=(i+1)*10,n=5000,positive_reduction_n=int((de[sel]>0).sum()),zero_reduction_n=int((de[sel]==0).sum()),negative_reduction_n=int((de[sel]<0).sum()),eca_reduction=float(de[sel].mean()))
  for label,k,scale in [('hps',1,100),('precision',2,1)]:
   for s,v in [('base',b[k]),('ours',c[k]),('delta',c[k]-b[k])]:r[label+'_'+s]=float(v[sel].mean())*scale
  r['precision_delta_pp']=r['precision_delta']*100;rows.append(r)
  cr=next(x for x in cumulative if x['method']==name and float(x['top_percent'])==(i+1)*10)
  for k in ['hps_base','hps_ours','hps_delta','precision_base','precision_ours','precision_delta']:
   mean=np.mean([x[k] for x in rows if x['method']==name]);assert abs(mean-float(cr[k]))<1e-11,(name,k,mean,cr[k])
 checks.append(dict(method=name,disjoint_bins=10,images_per_bin=5000,total=50000,all_cumulative_points_reconstructed=True))
with (OUT/'summary_all_methods_bins.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
(OUT/'validation_bins.json').write_text(json.dumps(dict(status='passed',checks=checks,ranking='descending baseline minus Ours ECA contribution',tie_seed=20260923,hps_display_factor=100),indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,1,figsize=(12,8.5),sharex=True)
colors=['#287fa6','#bf5139','#2e9873','#8b63b8','#222222','#d49a00','#ce69a8'];markers=['o','s','^','D','v','P','X']
for name,col,marker in zip(names,colors,markers):
 rr=[r for r in rows if r['method']==name]
 for ax,key in [(axs[0],'hps_delta'),(axs[1],'precision_delta_pp')]:ax.plot(range(10),[r[key] for r in rr],label=name,color=col,marker=marker,lw=2,ms=5.5,ls='-' if name in names[:4] else '--')
for ax in axs:
 ax.axhline(0,color='#777',ls=':',lw=1);ax.grid(axis='y',alpha=.15);ax.set_xticks(range(10))
axs[0].set_ylabel('Δ HPSv2.1');axs[1].set_ylabel('Δ Precision (percentage points)')
axs[1].set_xticklabels([f'{i*10}–{(i+1)*10}%' for i in range(10)],fontsize=10)
axs[1].set_xlabel('Rank interval by baseline − Ours ECA contribution',labelpad=12)
fig.suptitle('Image-quality change across ECA-reduction rank intervals\nEDM2-S · 5,000 paired images per bin',fontsize=17,y=.98)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.5,.905),frameon=False,fontsize=11)
fig.text(.5,.015,'Δ = Ours − baseline. Disjoint 10% bins; fixed real50k precision manifold (k=3).\nOurs: r=5 throughout; z_max=2 for CFG/APG/CFG++/Guidance interval, 2.5 for FDG/CFG rescale/EP-CFG.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.065,1,.82])
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'quality_change_all_methods_bins.{ext}',dpi=220,bbox_inches='tight')
print('Verified all 70 bins and reconstructed all cumulative means.')
for name in names:
 for r in rows:
  if r['method']==name and r['bin_start_percent'] in [0,90]:print(name,r['bin_start_percent'],r['hps_delta'],r['precision_delta_pp'],r['negative_reduction_n'])
