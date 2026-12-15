"""Class-balanced evaluation: 1000 classes x10, six metrics, shared real reference."""
import argparse,csv,json,time,socket,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import evaluate_10k as core
import evaluate_kid as kid
H=Path('/path/to/workspace/z_max_sweep/evaluate_balanced10k.py').parent;W=H/'evaluation_balanced10k';mc=core.mc

def selection(run):
 rows=list(csv.DictReader((run/'manifest.csv').open()));chosen=[]
 for c in range(1000):
  group=sorted((r for r in rows if int(r['class_idx'])==c),key=lambda r:int(r['index']))[:10]
  assert len(group)==10,(run,c);chosen.extend(group)
 assert Counter(int(r['class_idx']) for r in chosen)==Counter({c:10 for c in range(1000)})
 assert len({int(r['noise_seed']) for r in chosen})==10000
 return chosen

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['reference','worker']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=8);p.add_argument('--all',action='store_true');a=p.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
 detector=mc.InceptionV3Detector();ref=W/'real_10k.pt'
 if a.mode=='reference':
  if ref.exists():return
  train=Path('/path/to/datasets/imagenet/train');classes=sorted(d for d in train.iterdir() if d.is_dir());assert len(classes)==1000
  paths=[];labels=[]
  for c,d in enumerate(classes):
   files=sorted(f for f in d.iterdir() if f.suffix.lower() in ['.jpeg','.jpg','.png'])[:10];assert len(files)==10
   paths+=files;labels += [c]*10
  feats,_=core.extract(paths,detector,real=True)
  core.atomic_json(W/'real_manifest.json',[{'path':str(f),'class_idx':c,'size':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns} for f,c in zip(paths,labels)])
  torch.save({'features':feats.cpu(),'class_indices':labels,'paths':[str(f) for f in paths],'preprocessing':'EDM2 center-crop-dhariwal 512','selection':'first 10 sorted training images per class; 1000 classes','manifest_sha256':core.sha(W/'real_manifest.json')},ref)
  return
 payload=torch.load(ref,map_location='cpu',weights_only=False);real=payload['features'].cuda();assert real.shape==(10000,2048)
 assert Counter(payload['class_indices'])==Counter({c:10 for c in range(1000)})
 ra=mc.FeatureAccumulator(2048,torch.device('cuda'));ra.add(real);stats=ra.finalize();radii=mc.kth_nn_radii(real,k=3);rk=kid.kernel(real.double(),real.double())
 rng=np.random.default_rng(kid.SEED);indices=[(rng.choice(10000,1000,replace=False),rng.choice(10000,1000,replace=False)) for _ in range(100)]
 indexhash=hashlib.sha256(np.asarray(indices).tobytes()).hexdigest()
 tasks=json.loads((W/'plan.json').read_text())['tasks'];tasks=tasks if a.all else [t for t in tasks if t['ready_at_submission']]
 for t in tasks[a.rank::a.world]:
  name=t['run'];run=Path(t['source']);dest=W/'results'/f'{name}.json'
  config=json.loads((run/'config.json').read_text());assert config['status']=='complete' and config['guidance']=={'kind':'cfg','weight':4.0}
  assert config['sampler']['num_steps']==32
  baseline_config=json.loads(Path('/path/to/outputs/generated_50k/cfg_only/config.json').read_text())
  for branch in ['cond','uncond']:assert config['model'][branch]==baseline_config['model'][branch]
  if name=='cfg_only':assert config['treatment']['kind']=='none'
  else:assert config['protocol_signature']['n_images']==14000
  rows=selection(run);paths=[run/r['image'] for r in rows];assert all(f.is_file() for f in paths)
  provenance={'source':str(run),'config_sha256':core.sha(run/'config.json'),'manifest_sha256':core.sha(run/'manifest.csv'),'reference_sha256':core.sha(ref),'subset_indices_sha256':indexhash,'selected_images_metadata_sha256':hashlib.sha256(json.dumps([(r['image'],f.stat().st_size,f.stat().st_mtime_ns) for r,f in zip(rows,paths)]).encode()).hexdigest()}
  if dest.exists():assert json.loads(dest.read_text())['provenance']==provenance;continue
  start=time.time();print('Evaluate',name,flush=True);fake,pixels=core.extract(paths,detector)
  fa=mc.FeatureAccumulator(2048,torch.device('cuda'));fa.add(fake);fid=mc.frechet_distance(*fa.finalize(),*stats)
  fr=mc.kth_nn_radii(fake,k=3);precision=mc.fraction_covered(fake,real,radii);recall=mc.fraction_covered(real,fake,fr)
  full,values=kid.scores(fake,real,rk,indices);fe=pixels[:,0]+pixels[:,1]
  result=dict(run=name,pcs=t['pcs'],n_pcs=t['n_pcs'],z_max=t['z_max'],n_images=10000,cfg_weight=4.,fid=fid,precision=precision,recall=recall,eca10=float(np.maximum(fe-.1,0).mean()),saturation=float(pixels[:,2].mean()),contrast=float(pixels[:,3].mean()),cr10=float((fe>.1).mean()),mean_f_ext=float(fe.mean()),kid=float(values.mean()),kid_std=float(values.std()),kid_full=full,kid_x1000=float(values.mean()*1000),kid_std_x1000=float(values.std()*1000),kid_full_x1000=full*1000)
  assert all(np.isfinite(result[k]) for k in ['fid','kid','precision','recall','eca10','saturation'])
  with (W/'results'/f'{name}_selection.csv').open('w') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  np.savez_compressed(W/'results'/f'{name}_pixels.npz',pixel_metrics=pixels,columns=np.array(['f_white','f_black','saturation','contrast']),image=np.array([r['image'] for r in rows]),index=np.array([int(r['index']) for r in rows]),noise_seed=np.array([int(r['noise_seed']) for r in rows]),class_idx=np.array([int(r['class_idx']) for r in rows]))
  np.savez_compressed(W/'results'/f'{name}_kid_subsets.npz',kid=values)
  core.atomic_json(dest,{'metrics':result,'provenance':provenance,'protocol':{'selection':'1000 classes x10; first 10 local indices per class for generated images; first 10 sorted training files per real class','features':'StyleGAN3 InceptionV3 2048-d','precision_recall':'Kynkaanniemi k=3','fid':'10000 generated vs 10000 shared real images; not FID-50k','kid':'unbiased cubic polynomial MMD2; 100 subsets x1000; seed 20260923; same subset draws across methods; population subset SD, not CI','kid_full':'unbiased MMD2 over all 10000 real and fake features','eca10':'mean(max(f_white+f_black-0.10,0)); white all RGB>=249; black all RGB<=6','saturation':'mean pixel HSV S then mean across images','seed_note':'Cubic settings share class/seed pairs; CFG-only has different seeds; not paired with baseline','real_preprocessing':payload['preprocessing']},'env':{'seconds':time.time()-start,'host':socket.gethostname(),'torch':torch.__version__}})
  print('DONE',name,json.dumps(result),flush=True)
  del fake,fa,fr
if __name__=='__main__':main()
