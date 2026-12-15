#!/usr/bin/env python3
"""Paired ECA-reduction strata: HPSv2.1 and fixed-real-manifold precision."""
import os
from pathlib import Path
ROOT = Path('/path/to/workspace/ECA_to_image_quality/analyze.py').parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
import argparse, csv, gzip, hashlib, json, time
import numpy as np
import torch
WORK = ROOT.parent
ASSETS = WORK / 'Linear_CFG/cfgpp_experiment/assets'
OLD = WORK / 'Linear_CFG/edm/model_performance/results'
MODELS = [
 ('EDM2-S', 'generated_50k', 'a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64', 'cfgpp_lam1p22', 4, 1.22),
 ('EDM2-XXL', 'generated_50k_edm2-xxl', '74a43b4d99ccca4e13e081b0b019c045233c298e4836d3365b8ff31306d9a323', 'cfgpp_only', 2, .6),
 ('DiT-XL/2', 'generated_50k_dit-xl2', '55331ed1d80c51be35609dd6d454c68c3cadbfb03786724a2b55a0fdf9d8f932', 'cfgpp_lam0p09', 4, .09),
]
FRACTIONS = [.1, .15, .2, .3, .4, .5, 1.]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
 with open(p, newline='') as f: return list(csv.DictReader(f))
def writecsv(p, rows):
 with open(p, 'w', newline='') as f:
  w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load_run(folder, method, pp, weight, lam):
 run=Path('/path/to/outputs')/folder/method if pp else ROOT/'data'/folder/method
 cfg=json.loads((run/'config.json').read_text())
 if pp:
  identity=cfg['identity']; assert identity['lambda']==lam
  assert identity['z_max']==(2. if 'cubic' in method else None)
 else:
  g=cfg['guidance'];assert g['weight']==weight
  if method.startswith('apg'):
   assert (g['eta'],g['radius'],g['beta'])==(0.,2.5,-.75)
  if 'cubic' in method: assert cfg['treatment']['z_max']==2.
 manifest=run/('manifest_50k.csv' if pp else 'manifest.csv')
 rows=readcsv(manifest); idx=np.array([int(r['index']) for r in rows]);classes=np.array([int(r['class_idx']) for r in rows])
 assert len(idx)==50000 and len(set(idx))==50000
 assert np.array_equal(np.sort(idx),np.arange(50000))
 order=np.argsort(idx); idx=idx[order];classes=classes[order]
 assert np.array_equal(classes,idx//50)
 eca_path=run/'clip_v2_50k.csv'
 if not eca_path.exists(): eca_path=ROOT/'data'/folder/method/'clip_v2_50k.csv'
 ec=readcsv(eca_path);ec.sort(key=lambda r:int(r['index']))
 assert np.array_equal([int(r['index']) for r in ec],idx)
 assert all(r['image']==rows[j]['image'] and int(r['class_idx'])==int(rows[j]['class_idx']) for r,j in zip(ec,order))
 f=np.array([float(r['f_ext']) for r in ec]); e=np.maximum(f-.1,0)
 if pp:
  hp=run/'hpsv2_1_50k.npz';feat=run/'inception_50k.npz'
  with np.load(hp) as z:
   horder=np.argsort(z['indices']); assert np.array_equal(z['indices'][horder],idx);h=z['scores'][horder].astype(float)
  metrics=json.loads((run/'metrics_50k.json').read_text()); expected=metrics['precision']; expected_h=metrics['hpsv2_1']
 else:
  cached=OLD/folder/method
  meta=json.loads((cached/'inputs.json').read_text()); assert meta['manifest_sha256']==sha(manifest)
  hp=cached/'hpsv2_1.npy';feat=cached/'inception.npy'
  h=np.load(hp)[order].astype(float)
  expected=json.loads((cached/'distribution.json').read_text())['precision']
  expected_h=json.loads((cached/'hps.json').read_text())['hpsv2']
 assert h.shape==(50000,) and np.isfinite(h).all()
 assert abs(h.mean()-expected_h)<1e-6
 return dict(indices=idx,classes=classes,f=f,e=e,h=h,feature=str(feat),order=order,pp=pp,expected_precision=expected,
  provenance=dict(config=str(run/'config.json'),config_sha256=sha(run/'config.json'),manifest=str(manifest),manifest_sha256=sha(manifest),eca=str(eca_path),eca_sha256=sha(eca_path),hps=str(hp),hps_sha256=sha(hp),features=str(feat)))

@torch.inference_mode()
def radii(real, path):
 if path.exists(): return torch.from_numpy(np.load(path)).cuda()
 sq=real.square().sum(1);r=torch.empty(len(real),device='cuda')
 for a in range(0,len(real),512):
  d=(sq[a:a+512,None]+sq[None,:]-2*(real[a:a+512]@real.T)).clamp_min_(0)
  r[a:a+512]=d.topk(4,largest=False,dim=1).values[:,3].sqrt()
 np.save(path,r.cpu().numpy());return r

@torch.inference_mode()
def precision(run, real, rad, cache):
 if cache.exists():
  with np.load(cache) as z:
   assert np.array_equal(z['indices'],run['indices']); hits=z['hits']
 else:
  if run['pp']:
   with np.load(run['feature']) as z:
    order=np.argsort(z['indices']);assert np.array_equal(z['indices'][order],run['indices']);f=z['features'][order]
  else: f=np.load(run['feature'])[run['order']]
  assert f.shape==(50000,2048) and np.isfinite(f).all()
  fake=torch.from_numpy(f).float().cuda();sq_r=real.square().sum(1);r2=rad.square();parts=[]
  for a in range(0,len(fake),512):
   q=fake[a:a+512];d=(q.square().sum(1)[:,None]+sq_r[None,:]-2*(q@real.T)).clamp_min_(0)
   parts.append((d<=r2[None,:]).any(1).cpu().numpy())
  hits=np.concatenate(parts);np.savez_compressed(cache,indices=run['indices'],hits=hits)
 err=abs(hits.mean()-run['expected_precision'])
 assert err<=4.1e-5,(cache, hits.mean(),run['expected_precision'],err)
 return hits.astype(float)

def plot(rows, binned=False):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
 models=[m[0] for m in MODELS];methods=['CFG','APG','CFG++']
 labels=['0–10','10–20','20–30','30–40','40–50','50–100'] if binned else ['10%','15%','20%','30%','40%','50%','All']
 x=np.arange(len(labels));suffix='_bins' if binned else ''
 xlabel='Non-overlapping rank interval (%); largest ECA reduction first' if binned else 'Top fraction of all 50,000 pairs; largest baseline − cubic ECA contribution first'
 metrics=[('hps','HPSv2.1',1),('precision','Precision (%)',100)]
 if all('is_base' in r for r in rows):metrics.append(('is','Inception Score (IS)',1))
 if all('saturation_base' in r for r in rows):metrics.append(('saturation','HSV saturation',1))
 for metric,title,scale in metrics:
  fig,axes=plt.subplots(3,3,figsize=(12.4,9.0),sharex=True)
  for i,model in enumerate(models):
   for j,method in enumerate(methods):
    ax=axes[i,j];rs=[r for r in rows if r['model']==model and r['guidance']==method]
    for side,name,color,marker in [('base','Baseline','#526779','o'),('cubic','+ Cubic (z=2)','#d66135','s')]:
     y=np.array([r[f'{metric}_{side}'] for r in rs])*scale
     ax.plot(x,y,color=color,marker=marker,lw=2,ms=5,label=name)
    ax.set_title(f'{model} | {method}',fontsize=11,fontweight='bold');ax.grid(axis='y',alpha=.2);ax.set_xticks(x,labels)
    if j==0:ax.set_ylabel(title)
    ax.margins(y=.2)
  handles,legend=axes[0,0].get_legend_handles_labels();fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.5,.955),ncol=2,frameon=False)
  fig.suptitle(f'{title}: non-overlapping ECA-reduction rank intervals' if binned else f'{title}: paired samples ranked by ECA reduction',fontsize=16,y=.99)
  fig.supxlabel(xlabel,y=.048,fontsize=11)
  note='IS: 10 shuffled splits, seed=0. Compare baseline/cubic within the same subset; IS also depends on subset size and class composition.' if metric=='is' else 'Same class/seed pairs on both curves. Each panel uses its own ranking. HPS is raw cosine similarity; precision uses a fixed real 50k manifold (k=3).'
  if metric=='saturation':note='Mean pixel HSV S at native resolution (0–1), then mean over images. Same paired IDs; higher/lower saturation is not inherently better.'
  fig.text(.5,.014,note,ha='center',fontsize=8)
  fig.tight_layout(rect=(0,.075,1,.93))
  for ext in ['png','pdf']:fig.savefig(ROOT/'figures'/f'{metric}_comparison{suffix}.{ext}',dpi=220)
  plt.close(fig)
 nmetrics=len(metrics)
 fig,axes=plt.subplots(nmetrics,3,figsize=(12.5,2.5*nmetrics+2),sharex=True,sharey='row')
 colors=['#2878a5','#b9513c','#30936b']
 for j,model in enumerate(models):
  delta_metrics=[('hps',1,'Δ HPSv2.1'),('precision',100,'Δ Precision (percentage points)')]
  if any(m[0]=='is' for m in metrics):delta_metrics.append(('is',1,'Δ Inception Score'))
  if any(m[0]=='saturation' for m in metrics):delta_metrics.append(('saturation',1,'Δ HSV saturation'))
  for i,(metric,scale,label) in enumerate(delta_metrics):
   ax=axes[i,j]
   for method,color in zip(methods,colors):
    rs=[r for r in rows if r['model']==model and r['guidance']==method]
    y=np.array([r[f'{metric}_delta'] for r in rs])*scale
    ax.plot(x,y,marker='o',color=color,lw=2,ms=5,label=method)
   ax.axhline(0,color='#444444',lw=.9,ls='--');ax.grid(axis='y',alpha=.18);ax.set_xticks(x,labels)
   if i==0:ax.set_title(model,fontsize=13,fontweight='bold')
   if j==0:ax.set_ylabel(label)
 fig.suptitle('Image-quality change by non-overlapping ECA-reduction rank interval' if binned else 'Image-quality change in pairs with the largest ECA reduction',fontsize=15,y=.99)
 h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False)
 fig.supxlabel(xlabel if binned else 'Top fraction ranked by baseline − cubic ECA contribution',y=.055)
 foot='Δ = cubic − baseline. First five bins: 5k pairs each; last bin: 25k. Same pairs before/after; independent ranking per method. Cubic z=2.' if binned else 'Δ = cubic − baseline. Top 10 / 15 / 20 / 30 / 40 / 50% of 50k pairs; All = 50k. Cubic z=2 throughout.'
 fig.text(.5,.014,foot,ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.08,1,.90))
 for ext in ['png','pdf']:fig.savefig(ROOT/'figures'/f'quality_change{suffix}.{ext}',dpi=230)
 plt.close(fig)

def aggregate():
 """Re-aggregate saved paired scores on CPU, keeping all sample rankings fixed."""
 old=json.loads((ROOT/'summary.json').read_text());output=[]
 for model,folder,*_ in MODELS:
  for guide in ['CFG','APG','CFG++']:
   template=next(r for r in old if r['model']==model and r['guidance']==guide)
   with gzip.open(ROOT/'data'/f'{folder}_{guide.replace("+","p")}_paired.csv.gz','rt') as f:
    data=np.genfromtxt(f,delimiter=',',names=True)
   assert len(data)==50000
   data=data[np.argsort(data['rank'])];assert np.array_equal(data['rank'],np.arange(1,50001))
   de=data['eca_reduction']
   for frac in FRACTIONS:
    n=round(50000*frac);d=data[:n];row={k:v for k,v in template.items() if not k.startswith(('is_','saturation_'))}
    previous=next((r for r in old if r['model']==model and r['guidance']==guide and r['subset_fraction']==frac),{})
    row.update({k:v for k,v in previous.items() if k.startswith(('is_','saturation_'))})
    row.update(subset_fraction=frac,n=n,positive_reduction_n=int((de[:n]>0).sum()),zero_reduction_n=int((de[:n]==0).sum()),negative_reduction_n=int((de[:n]<0).sum()),eca_base=float(d['eca_base'].mean()),eca_cubic=float(d['eca_cubic'].mean()),eca_reduction=float(de[:n].mean()),cutoff_reduction=float(de[n-1]),cutoff_tie_total=int((de==de[n-1]).sum()))
    for metric in ['hps','precision']:
     row[f'{metric}_base']=float(d[f'{metric}_base'].mean())
     row[f'{metric}_cubic']=float(d[f'{metric}_cubic'].mean())
     row[f'{metric}_delta']=float((d[f'{metric}_cubic']-d[f'{metric}_base']).mean())
    output.append(row)
 # Ensure original fractions retain the same values (up to summation roundoff).
 for before in old:
  after=next(r for r in output if (r['model'],r['guidance'],r['subset_fraction'])==(before['model'],before['guidance'],before['subset_fraction']))
  for key,value in before.items():
   if isinstance(value,(float,int)): assert abs(value-after[key])<1e-12,(key,value,after[key])
   else: assert value==after[key]
 (ROOT/'summary.json').write_text(json.dumps(output,indent=2));writecsv(ROOT/'summary.csv',output)
 protocol=json.loads((ROOT/'protocol.json').read_text());protocol['subset_fractions']=FRACTIONS
 (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 plot(output);print('DONE',len(output),'summary rows; original fractions unchanged')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plot-only',action='store_true');ap.add_argument('--aggregate-only',action='store_true');a=ap.parse_args()
 if a.aggregate_only:
  aggregate();return
 if a.plot_only:
  plot(json.loads((ROOT/'summary.json').read_text()));return
 torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.is_available()
 print('GPU',torch.cuda.get_device_name(),flush=True)
 (ROOT/'protocol.json').write_text(json.dumps(dict(torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(),precision_k=3,real_n=50000,tf32=False,eca_threshold=0.10,tie_break_seed=20260923,subset_fractions=FRACTIONS,cubic_z_max=2,hps_scale='raw cosine similarity',delta_direction='cubic minus baseline'),indent=2))
 output=[];audit=[]
 for model,folder,refhash,ppmethod,weight,lam in MODELS:
  ref=ASSETS/f'real_{refhash}.pt';assert sha(ref)==refhash
  bank=torch.load(ref,map_location='cpu',weights_only=False);real=bank['features'].float().cuda();assert real.shape==(50000,2048)
  print(model,'computing real manifold',flush=True)
  rad=radii(real,ROOT/'data'/f'{folder}_real_radii.npy')
  for guide,base,cubic in [('CFG','cfg_only','cfg_cubic_z2'),('APG','apg_only','apg_cubic_z2'),('CFG++',ppmethod,ppmethod.replace('_only','')+'_cubic_z2')]:
   t=time.time();runs=[]
   for method in [base,cubic]:
    run=load_run(folder,method,guide=='CFG++',weight,lam)
    run['p']=precision(run,real,rad,ROOT/'data'/f'{folder}_{method}_precision.npz');runs.append(run)
    print(model,method,'HPS',run['h'].mean(),'Precision',run['p'].mean(),flush=True)
   b,c=runs;assert np.array_equal(b['indices'],c['indices'])
   de=b['e']-c['e'];tie_key=np.random.default_rng(20260923).permutation(50000);ranking=np.lexsort((tie_key, -de));rank=np.empty(50000,int);rank[ranking]=np.arange(1,50001)
   with gzip.open(ROOT/'data'/f'{folder}_{guide.replace("+","p")}_paired.csv.gz','wt',newline='') as f:
    w=csv.writer(f);w.writerow(['index','class_idx','rank','eca_base','eca_cubic','eca_reduction','hps_base','hps_cubic','precision_base','precision_cubic'])
    w.writerows(zip(b['indices'],b['classes'],rank,b['e'],c['e'],de,b['h'],c['h'],b['p'],c['p']))
   for frac in FRACTIONS:
    n=int(50000*frac);sel=ranking[:n]
    row=dict(model=model,guidance=guide,weight=lam if guide=='CFG++' else weight,base_method=base,cubic_method=cubic,subset_fraction=frac,n=n,positive_reduction_n=int((de[sel]>0).sum()),zero_reduction_n=int((de[sel]==0).sum()),negative_reduction_n=int((de[sel]<0).sum()),eca_base=float(b['e'][sel].mean()),eca_cubic=float(c['e'][sel].mean()),eca_reduction=float(de[sel].mean()),cutoff_reduction=float(de[ranking[n-1]]),cutoff_tie_total=int((de==de[ranking[n-1]]).sum()))
    for metric,key in [('hps','h'),('precision','p')]:
     diff=c[key][sel]-b[key][sel];row.update({f'{metric}_base':float(b[key][sel].mean()),f'{metric}_cubic':float(c[key][sel].mean()),f'{metric}_delta':float(diff.mean())})
    output.append(row)
   audit.append(dict(model=model,guidance=guide,real_reference=str(ref),real_reference_sha256=refhash,baseline=b['provenance'],cubic=c['provenance'],full_precision_expected=[b['expected_precision'],c['expected_precision']],full_precision_measured=[b['p'].mean(),c['p'].mean()],seconds=time.time()-t))
   (ROOT/'summary.json').write_text(json.dumps(output,indent=2));writecsv(ROOT/'summary.csv',output)
   (ROOT/'provenance.json').write_text(json.dumps(audit,indent=2))
   print('COMPLETE',model,guide,round(time.time()-t,1),'seconds',flush=True)
  del real,rad;torch.cuda.empty_cache()
 plot(output);print('DONE',len(output),'summary rows',flush=True)
if __name__=='__main__':main()
