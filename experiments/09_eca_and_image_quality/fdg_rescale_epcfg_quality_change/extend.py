import pathlib,json,csv,gzip,sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import R,OUT,REF,arr,sha
OLD=R/'Intensity_Saturation/major/09_eca_and_image_quality/source/ECA_to_image_quality'
EVAL=R/'Intensity_Saturation/major/07_regulation_benchmark/source/Linear_CFG/limited_interval_eval/results'
def summarize(label,b,c):
 de=b[0]-c[0];order=np.lexsort((np.random.default_rng(20260923).permutation(50000),-de));rows=[]
 for pct in range(10,101,10):
  s=order[:pct*500];row=dict(method=label,top_percent=pct,n=len(s),positive_reduction_n=int((de[s]>0).sum()),zero_reduction_n=int((de[s]==0).sum()),negative_reduction_n=int((de[s]<0).sum()),eca_reduction=float(de[s].mean()))
  for name,k in [('hps',1),('precision',2)]:
   for suffix,vals in [('base',b[k]),('ours',c[k]),('delta',c[k]-b[k])]:row[name+'_'+suffix]=float(vals[s].mean())
  rows.append(row)
 return rows
@torch.inference_mode()
def main():
 rows=list(csv.DictReader((OUT/'summary.csv').open()))
 rows=[{k:v if k=='method' else float(v) for k,v in r.items()} for r in rows];audit=[]
 for name,stem in [('CFG','CFG'),('APG','APG'),('CFG++','CFGpp')]:
  path=OLD/'data'/f'generated_50k_{stem}_paired.csv.gz'
  with gzip.open(path,'rt') as f: data=sorted(csv.DictReader(f),key=lambda r:int(r['index']))
  assert [int(r['index']) for r in data]==list(range(50000))
  pairs=[tuple(np.array([float(r[k+'_'+suffix]) for r in data]) for k in ['eca','hps','precision']) for suffix in ['base','cubic']]
  rows+=summarize(name,*pairs);audit.append(dict(method=name,source=str(path),sha256=sha(path)))
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
 sys.path.insert(0,str(R/'Intensity_Saturation/_workspace/Linear_CFG/edm2'));import metrics_common as mc
 assert sha(REF)=='a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64'
 real=torch.load(REF,map_location='cpu',weights_only=False)['features'].float().cuda();rad=mc.kth_nn_radii(real,3,512);r2=rad.square();rs=real.square().sum(1);pairs=[];manifests=[]
 for run in ['edm2-s-limited_interval','edm2-s-limited_interval_with_ours']:
  q=pathlib.Path('/path/to/outputs/generated_50k_limited_interval')/run
  manifests.append([(r['index'],r['class_idx'],r['noise_seed']) for r in csv.DictReader((q/'manifest_50k.csv').open())])
  e=np.maximum(arr(EVAL/f'{run}_per_image.npz','f_ext').astype(float)-.1,0);h=arr(q/'hpsv2_1_50k.npz','scores').astype(float)
  fake=torch.from_numpy(arr(q/'limited_eval_inception.npz','features')).float().cuda();fs=fake.square().sum(1);hits=[]
  for a in range(0,50000,512):
   d=(fs[a:a+512,None]+rs[None,:]-2*(fake[a:a+512]@real.T)).clamp_min_(0);hits.append((d<=r2[None,:]).any(1).cpu().numpy())
  p=np.concatenate(hits).astype(float);del fake
  expected=json.loads((EVAL/f'{run}_pr.json').read_text())['precision'];assert abs(p.mean()-expected)<=4.1e-5
  assert abs(h.mean()-json.loads((EVAL/f'{run}_hps.json').read_text())['hpsv2_1'])<1e-6
  assert abs(e.mean()-json.loads((EVAL/f'{run}.json').read_text())['ECA@10'])<1e-10
  pairs.append((e,h,p));np.savez_compressed(OUT/f'{run}_paired_metrics.npz',indices=np.arange(50000),eca=e,hps=h,precision=p)
  audit.append(dict(method=run,measured_precision=float(p.mean()),expected_precision=expected,sources={str(f):sha(f) for f in [q/'manifest_50k.csv',q/'limited_eval_inception.npz',q/'hpsv2_1_50k.npz',EVAL/f'{run}_per_image.npz']}));print(run,p.mean(),h.mean(),flush=True)
 assert manifests[0]==manifests[1];rows+=summarize('Guidance interval',*pairs)
 names=['CFG','APG','CFG++','Guidance interval','FDG','CFG rescale','EP-CFG']
 assert len(rows)==70 and all(len([r for r in rows if r['method']==n])==10 for n in names)
 # CSV contains display-scale HPS and percentage-point precision delta, plus raw precision fractions.
 for r in rows:
  for k in ['hps_base','hps_ours','hps_delta']:r[k]*=100
  r['precision_delta_pp']=r['precision_delta']*100
 with (OUT/'summary_all_methods.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 (OUT/'validation_all_methods.json').write_text(json.dumps(dict(status='passed',rows=70,tie_seed=20260923,reference=str(REF),new_sources=audit,previous_validation=str(OUT/'validation.json'),hps_display_factor=100,ours_settings={'CFG/APG/CFG++/Guidance interval':'r=5,z_max=2','FDG/CFG rescale/EP-CFG':'r=5,z_max=2.5'}),indent=2))
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,axs=plt.subplots(2,1,figsize=(12,8.5),sharex=True)
 colors=['#287fa6','#bf5139','#2e9873','#8b63b8','#222222','#d49a00','#ce69a8'];markers=['o','s','^','D','v','P','X']
 for name,col,marker in zip(names,colors,markers):
  rr=sorted([r for r in rows if r['method']==name],key=lambda r:r['top_percent']);x=[r['top_percent'] for r in rr]
  for ax,key in [(axs[0],'hps_delta'),(axs[1],'precision_delta_pp')]:ax.plot(x,[r[key] for r in rr],label=name,color=col,marker=marker,lw=2,ms=5.5,ls='-' if name in names[:4] else '--')
 for ax in axs:ax.axhline(0,color='#777',ls=':',lw=1);ax.grid(axis='y',alpha=.15);ax.set_xticks(range(10,101,10))
 axs[0].set_ylabel('Δ HPSv2.1');axs[1].set_ylabel('Δ Precision (percentage points)');axs[1].set_xticklabels([f'{p}%' for p in range(10,101,10)])
 axs[1].set_xlabel('Top fraction ranked by baseline − Ours ECA contribution',labelpad=12)
 fig.suptitle('Image-quality change in pairs with the largest ECA reduction\nEDM2-S · 50,000 paired images per method',fontsize=17,y=.98)
 fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.5,.905),frameon=False,fontsize=11)
 fig.text(.5,.015,'Δ = Ours − baseline. Cumulative subsets; fixed real50k precision manifold (k=3).\nOurs: r=5 throughout; z_max=2 for CFG/APG/CFG++/Guidance interval, 2.5 for FDG/CFG rescale/EP-CFG.',ha='center',fontsize=9)
 fig.tight_layout(rect=[0,.065,1,.82])
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'quality_change_all_methods.{ext}',dpi=220,bbox_inches='tight')
 print('DONE',flush=True)
if __name__=='__main__':main()
