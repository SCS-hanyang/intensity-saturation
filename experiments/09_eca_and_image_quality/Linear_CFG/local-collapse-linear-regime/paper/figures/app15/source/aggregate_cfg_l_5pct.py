#!/usr/bin/env python3
"""Compute CFG_L paired quality changes with the existing top-percent protocol."""
from pathlib import Path
import csv,gzip,hashlib,json,os,time
import numpy as np
import torch

SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app15/source/aggregate_cfg_l_5pct.py').parent
WORK=Path('/path/to/workspace')
EVAL=WORK/'Linear_CFG/eval_cubic175_limited_20260925/results'
ANALYSIS=WORK/'ECA_to_image_quality'
ASSETS=WORK/'Linear_CFG/cfgpp_experiment/assets'
MODELS=[
 ('EDM2-S','edm2-s','generated_50k','a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64'),
 ('EDM2-XXL','edm2-xxl','generated_50k_edm2-xxl','74a43b4d99ccca4e13e081b0b019c045233c298e4836d3365b8ff31306d9a323'),
 ('DiT-XL/2','dit-xl2','generated_50k_dit-xl2','55331ed1d80c51be35609dd6d454c68c3cadbfb03786724a2b55a0fdf9d8f932'),
]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

@torch.inference_mode()
def membership(features,real,rad):
 fake=torch.from_numpy(features).float().cuda();sq=real.square().sum(1);r2=rad.square();hits=[]
 for a in range(0,len(fake),512):
  q=fake[a:a+512]
  d=(q.square().sum(1)[:,None]+sq[None,:]-2*(q@real.T)).clamp_min_(0)
  hits.append((d<=r2[None,:]).any(1).cpu().numpy())
 return np.concatenate(hits)

def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 rows=[];provenance=[];indices=np.arange(50000);cache=SOURCE/'cfg_l_pairs';cache.mkdir(exist_ok=True)
 for title,model,folder,realhash in MODELS:
  ref=ASSETS/f'real_{realhash}.pt';assert sha(ref)==realhash
  real=torch.load(ref,map_location='cpu',weights_only=False)['features'].float().cuda()
  radpath=ANALYSIS/'data'/f'{folder}_real_radii.npy'
  rad=torch.from_numpy(np.load(radpath)).cuda();assert real.shape==(50000,2048) and rad.shape==(50000,)
  runs=[];sources=[]
  for variant in ['limited','limited_ours']:
   root=EVAL/f'{model}__{variant}'
   info=json.loads((root/'input.json').read_text());cfg=info['source_config']['identity']
   core=json.loads((root/'core.json').read_text());hps=json.loads((root/'hps.json').read_text())
   assert core['input_hash']==hps['input_hash']==info['input_hash']
   assert cfg['ours']==(variant=='limited_ours')
   if variant=='limited_ours':assert cfg['z_max']==2. and cfg['r']==5
   with np.load(root/'pixels.npz') as z:
    assert np.array_equal(z['indices'],indices)
    f=np.round(z['f_ext'].astype(np.float64),8)
   e=np.maximum(f-.1,0)
   with np.load(root/'hpsv2_1.npz') as z:
    assert np.array_equal(z['indices'],indices);h=z['scores'].astype(np.float64)
   with np.load(root/'inception.npz') as z:
    assert np.array_equal(z['indices'],indices);features=z['features']
   assert features.shape==(50000,2048)
   hits=membership(features,real,rad);del features
   assert abs(hits.mean()-core['precision'])<=4.1e-5,(model,variant,hits.mean(),core['precision'])
   assert abs(h.mean()-hps['hpsv2_1'])<1e-6
   np.savez_compressed(cache/f'{model}_{variant}_precision.npz',indices=indices,hits=hits)
   runs.append(dict(e=e,h=h,p=hits.astype(float),cfg=cfg))
   sources.append(dict(root=str(root),input_hash=info['input_hash'],full_precision=float(hits.mean()),
     evaluated_precision=core['precision'],precision_error=float(hits.mean()-core['precision']),
     hashes={name:sha(root/name) for name in ['input.json','core.json','hps.json','pixels.npz','hpsv2_1.npz','inception.npz']}))
   print(model,variant,'HPS',h.mean(),'Precision',hits.mean(),flush=True)
  b,c=runs
  assert b['cfg']['spec']==c['cfg']['spec'] and b['cfg']['schedule']==c['cfg']['schedule']
  reduction=b['e']-c['e'];tie=np.random.default_rng(20260923).permutation(50000)
  order=np.lexsort((tie,-reduction));rank=np.empty(50000,int);rank[order]=np.arange(1,50001)
  with gzip.open(cache/f'{model}_CFG_L_paired.csv.gz','wt',newline='') as f:
   w=csv.writer(f);w.writerow(['index','class_idx','rank','eca_base','eca_cubic','eca_reduction','hps_base','hps_cubic','precision_base','precision_cubic'])
   for i in indices:w.writerow([i,i//50,rank[i],b['e'][i],c['e'][i],reduction[i],b['h'][i],c['h'][i],b['p'][i],c['p'][i]])
  for pct in range(5,101,5):
   n=500*pct;sel=order[:n];de=reduction[sel]
   r=dict(model=title,guidance='CFG_L',top_percent=pct,n=n,positive_reduction_n=int((de>0).sum()),
    zero_reduction_n=int((de==0).sum()),negative_reduction_n=int((de<0).sum()),eca_reduction=float(de.mean()))
   for metric,key in [('hps','h'),('precision','p')]:
    r[f'{metric}_base']=float(b[key][sel].mean());r[f'{metric}_cubic']=float(c[key][sel].mean())
    r[f'{metric}_delta']=float((c[key][sel]-b[key][sel]).mean())
   rows.append(r)
  provenance.append(dict(model=title,real_sha256=realhash,radii_path=str(radpath),radii_sha256=sha(radpath),sources=sources))
 assert len(rows)==60
 with (SOURCE/'quality_change_5pct_cfg_l_data.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (SOURCE/'quality_change_5pct_cfg_l_provenance.json').write_text(json.dumps(dict(
  rows=60,z_max=2,r=5,tie_break_seed=20260923,eca_rounding_decimals=8,
  selection='cumulative top 5%,10%,...,100% by paired ECA decrease; independent ranking per model',
  delta='limited interval with cubic minus limited interval baseline',precision='fixed real 50k manifold, k=3, proportion',
  torch=torch.__version__,gpu=torch.cuda.get_device_name(),code_sha256=sha(__file__),sources=provenance),indent=2)+'\n')
 print('Validated and saved 60 CFG_L rows.',flush=True)
if __name__=='__main__':main()
