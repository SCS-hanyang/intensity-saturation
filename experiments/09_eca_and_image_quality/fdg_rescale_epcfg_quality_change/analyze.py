import pathlib,json,csv,hashlib,sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path('/path/to/workspace'); OUT=pathlib.Path(__file__).resolve().parent
B=R/'Intensity_Saturation/07_regulation_benchmark/source/Linear_CFG'
REF=R/'Intensity_Saturation/_workspace/Linear_CFG/cfgpp_experiment/assets/real_a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64.pt'
PAIRS=[('FDG',B/'FDG/results','fdg_low1_high4','fdg_low1_high4_ours_r5_z2p5','_50k'),('CFG rescale',B/'CFG_rescale_EP_CFG/full/results','rescale_phi0p5','rescale_phi0p5_ours_r5_z2p5',''),('EP-CFG',B/'CFG_rescale_EP_CFG/full/results','epcfg_p45_p55','epcfg_p45_p55_ours_r5_z2p5','')]
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arr(p,key):
 with np.load(p) as z:
  ix=z['indices'];o=np.argsort(ix);assert np.array_equal(ix[o],np.arange(50000));return z[key][o]
@torch.inference_mode()
def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
 sys.path.insert(0,str(R/'Intensity_Saturation/_workspace/Linear_CFG/edm2'))
 import metrics_common as mc
 assert sha(REF)=='a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64'
 real=torch.load(REF,map_location='cpu',weights_only=False)['features'].float().cuda()
 assert real.shape==(50000,2048)
 rad=mc.kth_nn_radii(real,3,512);r2=rad.square();rs=real.square().sum(1)
 rows=[];audit=[]
 for label,folder,base,ours,suffix in PAIRS:
  pair=[]
  for run in [base,ours]:
   q=folder/run;metric=json.loads((q/f'metrics{suffix}.json').read_text());ep=folder/f'{run}_per_image.npz';hp=q/f'hpsv2_1{suffix}.npz';fp=q/f'inception{suffix}.npz'
   assert metric['manifest_sha256']=='da66954b2ab66b10e8e68063fd434a68622766037a2b98f7cf02db5282b5661d'
   e=np.maximum(arr(ep,'f_ext').astype(float)-.1,0);h=arr(hp,'scores').astype(float)
   features=arr(fp,'features');assert features.shape==(50000,2048) and np.isfinite(features).all()
   fake=torch.from_numpy(features).float().cuda();fs=fake.square().sum(1);hits=[]
   for a in range(0,50000,512):
    d=(fs[a:a+512,None]+rs[None,:]-2*(fake[a:a+512]@real.T)).clamp_min_(0)
    hits.append((d<=r2[None,:]).any(1).cpu().numpy())
   p=np.concatenate(hits).astype(float);del fake
   delta=float(p.mean()-metric['precision']);assert abs(delta)<=4.1e-5,(run,delta)
   assert abs(h.mean()-metric['hpsv2_1'])<1e-6
   er=json.loads((folder/f'{run}.json').read_text());assert abs(e.mean()-er['ECA@10'])<1e-10
   np.savez_compressed(OUT/f'{run}_per_image.npz',indices=np.arange(50000),eca=e,hps=h,precision=p)
   audit.append(dict(run=run,full_precision=float(p.mean()),reported_precision=metric['precision'],difference=delta,sources={str(f):sha(f) for f in [ep,hp,fp,q/f'metrics{suffix}.json']}))
   pair.append((e,h,p));print(run,'precision',p.mean(),'HPS',h.mean(),flush=True)
  b,c=pair;de=b[0]-c[0];tie=np.random.default_rng(20260923).permutation(50000);order=np.lexsort((tie,-de))
  np.savez_compressed(OUT/f'{label.replace(" ","_")}_ranking.npz',indices_ranked=order,eca_reduction=de[order])
  for pct in range(10,101,10):
   sel=order[:500*pct];row=dict(method=label,top_percent=pct,n=len(sel),positive_reduction_n=int((de[sel]>0).sum()),zero_reduction_n=int((de[sel]==0).sum()),negative_reduction_n=int((de[sel]<0).sum()),eca_reduction=float(de[sel].mean()))
   for name,j in [('hps',1),('precision',2)]:
    row[name+'_base']=float(b[j][sel].mean());row[name+'_ours']=float(c[j][sel].mean());row[name+'_delta']=float((c[j][sel]-b[j][sel]).mean())
   rows.append(row)
 with (OUT/'summary.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 (OUT/'validation.json').write_text(json.dumps(dict(status='passed',runs=audit,torch=torch.__version__,gpu=torch.cuda.get_device_name(),tf32=False,real_reference=str(REF),tie_seed=20260923,precision_k=3,ours='r=5,z_max=2.5',ranking='descending baseline ECA contribution minus Ours contribution; contribution=max(f_ext-0.10,0)',delta='Ours minus baseline',subsets='cumulative 10,20,...,100 percent; fixed real50k manifold'),indent=2))
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,axes=plt.subplots(2,1,figsize=(10.5,8),sharex=True)
 colors=['#287fa6','#bf5139','#2e9873']
 for (name,_,_,_,_),color in zip(PAIRS,colors):
  rr=[r for r in rows if r['method']==name];x=[r['top_percent'] for r in rr]
  for ax,key,scale in [(axes[0],'hps_delta',1),(axes[1],'precision_delta',100)]:
   ax.plot(x,[r[key]*scale for r in rr],'-o',color=color,label=name,lw=2.4,ms=6)
 for ax in axes:
  ax.axhline(0,color='#555',ls='--',lw=1);ax.grid(axis='y',alpha=.18);ax.set_xticks(list(range(10,101,10)))
 axes[0].set_ylabel('Δ HPSv2.1');axes[1].set_ylabel('Δ Precision (percentage points)')
 axes[1].set_xticklabels([f'{p}%' for p in range(10,101,10)])
 axes[1].set_xlabel('Top fraction ranked by baseline − Ours ECA contribution',labelpad=14)
 fig.suptitle('Image-quality change in pairs with the largest ECA reduction\nEDM2-S · 50,000 paired images',fontsize=17,y=.98)
 fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.89),ncol=3,frameon=False)
 fig.text(.5,.015,'Δ = Ours − baseline. Ours: r=5, z_max=2.5. FDG: low=1/high=4; rescale: φ=0.5; EP-CFG: p45–55.\nCumulative subsets; fixed real50k precision manifold (k=3); HPSv2.1 raw cosine scores.',ha='center',fontsize=9)
 fig.tight_layout(rect=[0,.065,1,.83])
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'quality_change.{ext}',dpi=220,bbox_inches='tight')
 print('DONE',OUT,flush=True)
if __name__=='__main__':main()
