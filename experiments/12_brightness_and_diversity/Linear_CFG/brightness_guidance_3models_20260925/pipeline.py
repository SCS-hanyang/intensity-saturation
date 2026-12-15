import sys,os,json,csv,time,socket,argparse,traceback
from pathlib import Path
from experiment import *
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
sys.path[:0]=[str(LINEAR/'edm2'),str(LINEAR/'cfgpp_lambda_stage2')]
import metrics_common as mc
from metric_ops import frechet_distance
NODE2=socket.gethostname().split('.')[0]=='node2'

def paths(pair,side):
 root=PAIRS[pair]['roots'][side]
 return [str(root/f'images/class{i//50:04d}/img{i:08d}.png') for i in range(N)]
class Images(Dataset):
 def __init__(self,p):self.p=p
 def __len__(self):return len(self.p)
 def __getitem__(self,i):
  with Image.open(self.p[i]) as im:a=np.array(im.convert('RGB'),copy=True)
  assert a.shape==(512,512,3);return torch.from_numpy(a).permute(2,0,1)
def loader(ps,bs=32):return DataLoader(Images(ps),batch_size=bs,num_workers=2,pin_memory=True,shuffle=False)

def audit(pair):
 records=[]
 for side,root in enumerate(PAIRS[pair]['roots']):
  mf=next((root/n for n in ['manifest_50k.csv','manifest.csv'] if (root/n).exists()),None)
  if mf is not None:rows=sorted(csv.DictReader(mf.open()),key=lambda r:int(r['index']))
  else:
   assert PAIRS[pair]['guide']=='interval'
   completion=json.loads((root/'completion.json').read_text());assert completion['complete'] and completion['count']==N
   rows=sorted([dict(index=int(f.stem.removeprefix('img')),class_idx=int(f.parent.name.removeprefix('class')),image=str(f.relative_to(root))) for f in (root/'images').glob('class*/*.png')],key=lambda r:r['index'])
  ps=paths(pair,side)
  assert len(rows)==N
  assert all(int(r['index'])==i and int(r['class_idx'])==i//50 and root/r['image']==Path(ps[i]) and Path(ps[i]).is_file() for i,r in enumerate(rows))
  cfg=json.loads((root/'config.json').read_text());zs=[]
  def walk(d):
   if isinstance(d,dict):
    for k,v in d.items():
     if k=='z_max' and v is not None:zs.append(v)
     walk(v)
   elif isinstance(d,list):
    for v in d:walk(v)
  walk(cfg)
  if side:assert zs and all(float(z)==2 for z in zs),(pair,zs)
  records.append(dict(root=str(root),manifest_sha256=sha(mf) if mf is not None else None,config_sha256=sha(root/'config.json'),input_layout='manifest' if mf is not None else 'completed indexed image set'))
 atomic(ROOT/'stats'/f'{pair}_inputs.json',dict(pair=pair,n=N,records=records))

def mean_shard(pair,shard):
 lo=shard*CHUNK;hi=lo+CHUNK;total=0;n=0;t=time.time()
 with torch.inference_mode():
  for x in loader(paths(pair,0)[lo:hi],64):
   total+=int(x.cuda(non_blocking=True).sum(dtype=torch.int64).item());n+=len(x)
 assert n==CHUNK
 atomic(ROOT/'stats'/f'{pair}_{shard:02d}.json',dict(n=n,pixel_sum=total,pixel_count=n*3*512*512,seconds=time.time()-t))

def mean_total(pair):
 r=[json.loads((ROOT/'stats'/f'{pair}_{s:02d}.json').read_text()) for s in range(10)]
 total=sum(a['pixel_sum'] for a in r);pixels=sum(a['pixel_count'] for a in r)
 assert sum(a['n'] for a in r)==N
 atomic(ROOT/'stats'/f'{pair}_mean.json',dict(n=N,pixel_sum=total,pixel_count=pixels,mean_rgb=total/pixels/255.))

def transform(x,target):
 x=x.float()/255.;y=x-x.flatten(1).mean(1)[:,None,None,None]+target
 clipped=((y<0)|(y>1)).float().flatten(1).mean(1)
 before_err=(y.flatten(1).mean(1)-target).abs().max()
 assert float(before_err)<2e-6
 return y.clamp(0,1).mul(255).round().to(torch.uint8),clipped

def bright(pair,shard):
 target=json.loads((ROOT/'stats'/f'{pair}_mean.json').read_text())['mean_rgb']
 lo=shard*CHUNK;hi=lo+CHUNK;det=mc.InceptionV3Detector();features=[];means=[];clips=[];t=time.time();n=0
 with torch.inference_mode():
  for x in loader(paths(pair,1)[lo:hi],32):
   y,clip=transform(x.cuda(non_blocking=True),target)
   features.append(det(y).cpu().numpy());means.append((y.float().flatten(1).mean(1)/255).cpu().numpy());clips.append(clip.cpu().numpy());n+=len(x)
   if n%800==0:print(json.dumps(dict(stage='brightness',pair=pair,shard=shard,n=n,seconds=time.time()-t)),flush=True)
 assert n==CHUNK
 save(ROOT/'features'/f'{pair}_{shard:02d}.npz',indices=np.arange(lo,hi),features=np.concatenate(features),mean_rgb=np.concatenate(means),clipped_fraction=np.concatenate(clips))

def original_features(pair,side):
 c=PAIRS[pair];sp=MODELS[c['model']];root=c['roots'][side]
 observed=json.loads((ROOT/'stats'/f'{pair}_inputs.json').read_text())['records'][side]
 if c['guide']=='apg':
  f=LINEAR/'edm/model_performance/results'/sp[2]/root.name/'inception.npy';meta=json.loads((f.parent/'inputs.json').read_text())
  assert meta['manifest_sha256']==observed['manifest_sha256'];a=np.load(f)
 elif c['guide']=='cfgpp':
  f=root/'inception_50k.npz';z=np.load(f);assert np.array_equal(np.sort(z['indices']),np.arange(N));a=z['features'][np.argsort(z['indices'])]
 else:
  f=LINEAR/'eval_cubic175_limited_20260925/results'/(sp[1]+'__limited'+('_ours' if side else ''))/'inception.npz'
  z=np.load(f);assert np.array_equal(np.sort(z['indices']),np.arange(N));a=z['features'][np.argsort(z['indices'])]
 assert a.shape==(N,2048);return a,str(f)

def metric(pair,variant):
 sp=MODELS[PAIRS[pair]['model']];diag=None
 if variant=='brightness_cubic':
  ds=[np.load(ROOT/'features'/f'{pair}_{s:02d}.npz') for s in range(10)]
  assert np.array_equal(np.concatenate([d['indices'] for d in ds]),np.arange(N))
  a=np.concatenate([d['features'] for d in ds]);m=np.concatenate([d['mean_rgb'] for d in ds]).astype(float)
  diag=dict(target_mean=json.loads((ROOT/'stats'/f'{pair}_mean.json').read_text())['mean_rgb'],actual_mean=float(m.mean()),image_mean_std=float(m.std()),clipped_fraction=float(np.concatenate([d['clipped_fraction'] for d in ds]).astype(float).mean()))
  src='streaming brightness correction'
 else:a,src=original_features(pair,0 if variant=='original_only' else 1)
 assert a.shape==(N,2048) and np.isfinite(a).all()
 fake=torch.from_numpy(a).cuda();acc=mc.FeatureAccumulator(2048,torch.device('cuda'));acc.add(fake);mu,cov=acc.finalize()
 ref=mc.load_reference_stats(mc.IMG512_REF_URL);fid=frechet_distance(mu,cov,ref['fid']['mu'],ref['fid']['sigma'])
 rp=LINEAR/'cfgpp_experiment/assets'/f'real_{sp[5]}.pt';assert sha(rp)==sp[5]
 real=torch.load(rp,map_location='cpu',weights_only=False)['features'].float().cuda()
 radii=mc.kth_nn_radii(fake,3,512);recall=mc.fraction_covered(real,fake,radii,512)
 r=dict(pair=pair,model=sp[0],guidance=PAIRS[pair]['guide'],variant=variant,n=N,fid=float(fid),recall=float(recall),diagnostics=diag,source=src,real_sha256=sp[5],pr_k=3)
 atomic(ROOT/'results'/f'{pair}_{variant}.json',r);print(json.dumps(r),flush=True)

def tasks():
 out=[]
 def add(stage,pair,shard=None,deps=()):out.append(dict(key=taskkey(stage,pair,shard),stage=stage,pair=pair,shard=shard,deps=list(deps)))
 for p in PAIRS:add('audit',p)
 for s in range(10):
  for p in PAIRS:add('mean',p,s,[taskkey('audit',p)])
 for p in PAIRS:add('combine',p,deps=[taskkey('mean',p,s) for s in range(10)])
 for s in range(10):
  for p in PAIRS:add('bright',p,s,[taskkey('combine',p)])
 for p in PAIRS:
  for v in ['original_only','original_cubic']:add('metric',p+'__'+v,deps=[taskkey('audit',p)])
  add('metric',p+'__brightness_cubic',deps=[taskkey('bright',p,s) for s in range(10)])
 return out

def summary():
 rows=[json.loads(f.read_text()) for f in sorted((ROOT/'results').glob('*.json'))];assert len(rows)==27
 by={(r['pair'],r['variant']):r for r in rows};out=[]
 for pair in PAIRS:
  b=by[pair,'original_only'];c=by[pair,'original_cubic'];v=by[pair,'brightness_cubic']
  out.append(dict(model=b['model'],guidance={'apg':'APG','cfgpp':'CFG++','interval':'guidance interval'}[b['guidance']],only_fid=b['fid'],cubic_fid=c['fid'],brightness_fid=v['fid'],only_recall=b['recall'],cubic_recall=c['recall'],brightness_recall=v['recall'],fid_change=v['fid']-c['fid'],recall_change=v['recall']-c['recall']))
 atomic(ROOT/'summary.json',dict(results=rows,comparisons=out))
 tmp=ROOT/f'summary.{os.getpid()}.csv'
 with tmp.open('w') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 os.replace(tmp,ROOT/'summary.csv')
 lines=['# Brightness correction comparison','','Only images and real reference are unchanged. Cubic z_max=2, r=5. Each row uses 50k images per condition.','',
 '| Model | Guidance | Only FID | Cubic FID | Brightness cubic FID | Only recall | Cubic recall | Brightness cubic recall |',
 '|---|---|---:|---:|---:|---:|---:|---:|']
 for r in out:lines.append('| '+r['model']+' | '+r['guidance']+' | '+' | '.join(f'{r[k]:.5f}' for k in ['only_fid','cubic_fid','brightness_fid','only_recall','cubic_recall','brightness_recall'])+' |')
 lines.extend(['','Brightness uses one scalar CFG/APG/CFG++/interval-specific only-set RGB mean. After shifting, values are clipped and rounded to uint8. Realized means and clipping diagnostics are in summary.json.'])
 tmp=ROOT/f'summary.{os.getpid()}.md';tmp.write_text('\n'.join(lines)+'\n');os.replace(tmp,ROOT/'summary.md')
 atomic(ROOT/'COMPLETE.json',dict(time=time.time(),comparisons=9,results=27,complete=True))

def worker():
 ts=tasks()
 while True:
  todo=[t for t in ts if not done(t['key']).exists()]
  if not todo:summary();return
  ran=False
  for t in todo:
   st=t['stage'];p=t['pair'];sh=t['shard'];base=p.split('__')[0];host=PAIRS[base]['host']
   if st in ['audit','mean','bright'] and ((host=='node2')!=NODE2):continue
   if st=='metric' and PAIRS[base]['guide']=='cfgpp' and NODE2 and not p.endswith('brightness_cubic'):continue
   if not all(done(d).exists() for d in t['deps']):continue
   claim=ROOT/'claims'/t['key']
   try:claim.mkdir()
   except FileExistsError:continue
   atomic(claim/'owner.json',dict(job=os.getenv('SLURM_JOB_ID'),host=socket.gethostname(),gpu=torch.cuda.get_device_name()))
   start=time.time()
   try:
    if st=='audit':audit(p)
    elif st=='mean':mean_shard(p,sh)
    elif st=='combine':mean_total(p)
    elif st=='bright':bright(p,sh)
    else:metric(*p.split('__'))
    atomic(done(t['key']),dict(**t,seconds=time.time()-start,gpu=torch.cuda.get_device_name()));print('DONE',t['key'],time.time()-start,flush=True);ran=True;torch.cuda.empty_cache();break
   except Exception:atomic(claim/'error.json',dict(error=traceback.format_exc()));raise
  if not ran:time.sleep(10)

if __name__=='__main__':
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['worker','smoke','summary']);args=parser.parse_args()
 if args.action=='worker':worker()
 elif args.action=='summary':summary()
 else:
  pair='edm2s_apg' if NODE2 else 'edm2s_cfgpp';x=next(iter(loader(paths(pair,1)[:32],32))).cuda()
  with torch.inference_mode():
   y,clip=transform(x,.45);f=mc.InceptionV3Detector()(y);assert f.shape==(32,2048) and torch.isfinite(f).all()
  print(json.dumps(dict(smoke='passed',pair=pair,gpu=torch.cuda.get_device_name(),shape=list(f.shape))),flush=True)
