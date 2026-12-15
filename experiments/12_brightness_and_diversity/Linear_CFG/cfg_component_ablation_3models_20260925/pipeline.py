"""EDM2-S only: streaming image/latent interventions and fixed-reference FID/recall."""
import os,sys,json,time,csv,hashlib,socket,argparse,traceback,fcntl,shutil
from pathlib import Path
ROOT=Path('/path/to/workspace/Linear_CFG/cfg_component_ablation_3models_20260925/pipeline.py').parent
WORK=ROOT.parents[1]; LINEAR=ROOT.parent
sys.path[:0]=[str(LINEAR/'edm2'),str(LINEAR/'cfgpp_lambda_stage2')]
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
import metrics_common as mc
from metric_ops import frechet_distance
N=50000; CHUNK=5000; METHODS=['edm2s','edm2xxl','dit']; SIDES=['only','cubic']
ON_NODE2=socket.gethostname().split('.')[0]=='node2'
RGB_DIR=Path('/path/to/outputs/cfg_component_ablation_3models_cache')
SPECS={
 'edm2s':dict(name='EDM2-S',folder='generated_50k',basis='edm2/edm2-img512-s-uncond/basis_0-4.pt',real='a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64'),
 'edm2xxl':dict(name='EDM2-XXL',folder='generated_50k_edm2-xxl',basis='edm2-xxl/uncond_stats/basis_0-4.pt',real='74a43b4d99ccca4e13e081b0b019c045233c298e4836d3365b8ff31306d9a323'),
 'dit':dict(name='DiT-XL/2',folder='generated_50k_dit-xl2',basis='dit-xl2/uncond_stats/basis_0-4.pt',real='55331ed1d80c51be35609dd6d454c68c3cadbfb03786724a2b55a0fdf9d8f932')}
CASES={m+'_'+side:Path('/path/to/outputs')/sp['folder']/('cfg_only' if side=='only' else 'cfg_cubic_z2') for m,sp in SPECS.items() for side in SIDES}
if not ON_NODE2:CASES['edm2s_cubic']=LINEAR/'edm2s_component_ablation_20260925/inputs/cfg_cubic_z2'
NODE2_CASES={c for c in CASES if not c.startswith('edm2s_')}
def spec(case):return SPECS[case.rsplit('_',1)[0] if '_' in case else case]
def basis(case):return LINEAR/spec(case)['basis']
def atomic(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,path)
def save(path,**kw):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez(f,**kw)
 os.replace(tmp,path)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def done(key):return ROOT/'done'/f'{key}.json'
def key(stage,case='',shard=None):return '_'.join(str(v) for v in [stage,case,shard] if v is not None and v!='')
def paths(case):return [str(CASES[case]/f'images/class{i//50:04d}/img{i:08d}.png') for i in range(N)]
class Images(Dataset):
 def __init__(self,p):self.p=p
 def __len__(self):return len(self.p)
 def __getitem__(self,i):
  with Image.open(self.p[i]) as im:a=np.array(im.convert('RGB'),copy=True)
  assert a.shape==(512,512,3)
  return torch.from_numpy(a).permute(2,0,1)
def loader(p,bs=16):return DataLoader(Images(p),batch_size=bs,num_workers=2,pin_memory=True,shuffle=False)
def latent_path(case,shard):return ROOT/'latents'/f'{case}__{shard:02d}.npy'
def array_batches(path,bs):
 a=np.load(path,mmap_mode='r')
 for i in range(0,len(a),bs):yield torch.from_numpy(np.array(a[i:i+bs],copy=True))
def build_rgb(ps,path):
 a=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(ps),3,512,512))
 off=0;t=time.time()
 for x in loader(ps,32):
  a[off:off+len(x)]=x.numpy();off+=len(x)
  if off%8000==0:print(json.dumps(dict(stage='rgb_cache_build',n=off,seconds=time.time()-t)),flush=True)
 a.flush();del a
 return time.time()-t
def rgb_benchmark():
 RGB_DIR.mkdir(parents=True,exist_ok=True)
 ps=paths('edm2s_only')[:2048];path=RGB_DIR/'benchmark.npy'
 q=torch.linalg.qr(torch.randn(3*512*512,24,device='cuda'),mode='reduced')[0]
 build=build_rgb(ps,path)
 # Both paths feed identical full-resolution covariance operations.
 def timed(stream):
  torch.cuda.synchronize();t=time.time();cq=torch.zeros_like(q);n=0
  for x in stream:
   x=x.cuda().float().flatten(1)/255.;cq.add_(x.T@(x@q));n+=len(x)
  torch.cuda.synchronize();return time.time()-t,cq.cpu().numpy(),n
 png=[];raw=[]
 for order in [('png','raw'),('raw','png')]:
  for kind in order:
   if kind=='raw' and hasattr(os,'posix_fadvise'):
    with path.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
   elapsed,result,n=timed(loader(ps,32) if kind=='png' else array_batches(path,32))
   (png if kind=='png' else raw).append(elapsed)
   if kind=='png':expected=result
   else:assert np.allclose(result,expected,rtol=1e-5,atol=1e-3)
 path.unlink()
 png_s=float(np.median(png));raw_s=float(np.median(raw));passes=5
 enabled=build+passes*raw_s<0.9*passes*png_s
 result=dict(n=n,build_seconds=build,png_seconds=png,raw_seconds=raw,assumed_passes=passes,enabled=enabled,
  gpu=torch.cuda.get_device_name(),host=socket.gethostname(),note='Build cost included; require 10% net saving over five PCA passes; one RGB pair at a time.')
 atomic(ROOT/f'rgb_benchmark_{socket.gethostname()}.json',result);print(json.dumps(result),flush=True)
 return result

class SharedCacheLock:
 def __init__(self):
  self.path=LINEAR/'edm2s_component_ablation_20260925/rgb_cache/occupied';self.path.mkdir()
  atomic(self.path/'owner.json',dict(host=socket.gethostname(),job=os.getenv('SLURM_JOB_ID')))
 def close(self):
  (self.path/'owner.json').unlink();self.path.rmdir()

def pca_input(method):
 ps=paths(method+'_only')+paths(method+'_cubic')
 try:lock=SharedCacheLock()
 except FileExistsError:return None,None
 RGB_DIR.mkdir(parents=True,exist_ok=True)
 decision=ROOT/f'rgb_benchmark_{socket.gethostname()}.json'
 enabled=(json.loads(decision.read_text()) if decision.exists() else rgb_benchmark())['enabled']
 if not enabled:
  lock.close();return None,None
 # Budget includes copied inputs, all FP32 latents, all feature shards,
 # one full RGB pair, and 8 GB allowance for bases/temp files and logs.
 inputs=sum(p.stat().st_size for p in (LINEAR/'edm2s_component_ablation_20260925/inputs').rglob('*') if p.is_file())
 ceiling=inputs+300000*4*64*64*4+1350000*2048*4+100000*3*512*512+8_000_000_000
 assert ceiling<200_000_000_000,ceiling
 if shutil.disk_usage(RGB_DIR).free<=100000*3*512*512+5_000_000_000:
  print('RGB cache skipped: insufficient local cache space',flush=True);lock.close();return None,None
 path=RGB_DIR/f'{method}.npy'
 for old in RGB_DIR.glob('*.npy'):old.unlink()
 build_rgb(ps,path)
 atomic(ROOT/'rgb_cache/current.json',dict(method=method,path=str(path),planned_max_bytes=ceiling))
 return path,lock
def features_path(case,variant,shard):return ROOT/'features'/f'{case}__{variant}__{shard:02d}.npz'
def stats_path(case,shard=None):return ROOT/'stats'/f'{case}{"" if shard is None else "__"+str(shard)}.npz'
def variants(case,stage):
 if stage=='latent':return ['latent_own']+(['latent_only'] if case.endswith('cubic') else [])
 if stage=='pixel':return ['pixel_own']+(['pixel_only','brightness'] if case.endswith('cubic') else [])
 raise ValueError(stage)
def audit(case):
 root=CASES[case];mf=next((root/n for n in ['manifest_50k.csv','manifest.csv'] if (root/n).exists()),None)
 if mf is None:return False
 ps=paths(case)
 if not all(Path(p).is_file() for p in ps):return False
 rows=sorted(csv.DictReader(mf.open()),key=lambda r:int(r['index']))
 assert len(rows)==N and [int(r['index']) for r in rows]==list(range(N))
 assert all(int(r['class_idx'])==i//50 and Path(ps[i])==root/r['image'] for i,r in enumerate(rows))
 cfg=json.loads((root/'config.json').read_text())
 if case.endswith('cubic'):
  z=cfg.get('treatment',{}).get('z_max',cfg.get('identity',{}).get('z_max'))
  if z is None:
   # Limited-interval manifests keep treatment parameters in the identity record.
   vals=[]
   def walk(v):
    if isinstance(v,dict):
     for k,x in v.items():
      if k=='z_max':vals.append(x)
      walk(x)
    elif isinstance(v,list):
     for x in v:walk(x)
   walk(cfg);assert vals and all(float(v)==2 for v in vals if v is not None),(case,vals)
  else:assert float(z)==2,(case,z)
 atomic(done(key('audit',case)),dict(case=case,n=N,config=cfg,manifest_sha256=sha(mf),sizes_sha256=hashlib.sha256(np.array([Path(p).stat().st_size for p in ps],dtype=np.int64).tobytes()).hexdigest()))
 return True

def encoder(case):
 if case.startswith('dit_'):
  from diffusers import AutoencoderKL
  e=AutoencoderKL.from_pretrained(str(LINEAR/'dit-xl2/pretrained/DiT-XL-2-512/vae'),local_files_only=True,torch_dtype=torch.float32).eval().requires_grad_(False).cuda()
  e._ablation_dit=True;return e
 from training.encoders import StabilityVAEEncoder
 e=StabilityVAEEncoder(batch_size=4);e.init(torch.device('cuda'));return e

def encode(e,x):
 if getattr(e,'_ablation_dit',False):
  return torch.cat([e.encode(b.float()/127.5-1).latent_dist.mean for b in x.split(4)])*e.config.scaling_factor
 # Deterministic posterior mean; use the original EDM2 pixel and whitening conventions.
 raw=e.encode_pixels(x).chunk(2,1)[0]
 return raw*torch.as_tensor(e.scale,device='cuda')[None,:,None,None]+torch.as_tensor(e.bias,device='cuda')[None,:,None,None]
def decode(e,h):
 if getattr(e,'_ablation_dit',False):
  y=torch.cat([e.decode(b/e.config.scaling_factor).sample for b in h.split(4)])/2+0.5
  return y.clamp(0,1).mul(255).round().to(torch.uint8),float(((y<0)|(y>1)).float().mean())
 raw=(h-torch.as_tensor(e.bias,device='cuda')[None,:,None,None])/torch.as_tensor(e.scale,device='cuda')[None,:,None,None]
 y=torch.cat([e._run_vae_decoder(b) for b in raw.split(4)])
 clip=float(((y<0)|(y>1)).float().mean())
 return y.clamp(0,1).mul(255).to(torch.uint8),clip

def prep(case,shard):
 start=shard*CHUNK;end=start+CHUNK;e=encoder(case)
 u=torch.load(basis(case),map_location='cpu',weights_only=False)['U'][:,:5].float().cuda()
 assert torch.allclose(u.T@u,torch.eye(5,device='cuda'),atol=1e-4)
 coords=[];brightness=[];t=time.time()
 cache=latent_path(case,shard);tmp=cache.with_suffix('.pending.npy')
 latent=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(CHUNK,4,64,64));offset=0
 with torch.inference_mode():
  for j,x in enumerate(loader(paths(case)[start:end],8)):
   x=x.cuda(non_blocking=True);h=encode(e,x);coords.append((h.flatten(1)@u).cpu().numpy())
   latent[offset:offset+len(h)]=h.cpu().numpy();offset+=len(h)
   brightness.append(x.float().flatten(1).mean(1).cpu().numpy())
   if j%50==0:print(json.dumps(dict(stage='prep',case=case,shard=shard,n=min((j+1)*8,CHUNK),seconds=time.time()-t)),flush=True)
 assert offset==CHUNK
 latent.flush();del latent;os.replace(tmp,cache)
 save(stats_path(case,shard),coords=np.concatenate(coords),brightness=np.concatenate(brightness),indices=np.arange(start,end))

def roundtrip(case,shard):
 e=encoder(case);det=mc.InceptionV3Detector();feats=[];clips=[];t=time.time();n=0
 with torch.inference_mode():
  for h in array_batches(latent_path(case,shard),8):
   y,clip=decode(e,h.cuda());clips.append(clip);feats.append(det(y).cpu().numpy());n+=len(h)
   if n%400==0:print(json.dumps(dict(stage='roundtrip',case=case,shard=shard,n=n,seconds=time.time()-t)),flush=True)
 assert n==CHUNK
 save(features_path(case,'roundtrip',shard),features=np.concatenate(feats),indices=np.arange(shard*CHUNK,(shard+1)*CHUNK),clip_fraction=np.mean(clips))

def aggregate(case):
 ds=[np.load(stats_path(case,s)) for s in range(N//CHUNK)]
 ids=np.concatenate([d['indices'] for d in ds]);assert np.array_equal(ids,np.arange(N))
 c=np.concatenate([d['coords'] for d in ds]).astype(np.float64);b=np.concatenate([d['brightness'] for d in ds]).astype(np.float64)
 save(stats_path(case),class_coords=c.reshape(1000,50,5).mean(1),brightness_mean=b.mean(),brightness_std=b.std(),n=N)

def pca(method):
 ps=paths(method+'_only')+paths(method+'_cubic');d=3*512*512;qwidth=24
 torch.manual_seed(20260925);q=torch.linalg.qr(torch.randn(d,qwidth,device='cuda'),mode='reduced')[0]
 cache,cache_lock=pca_input(method)
 prior=ROOT/'basis'/f'{method}_iteration.npz';history=[]
 if prior.exists():
  z=np.load(prior);q=torch.from_numpy(z['q']).cuda();history=json.loads(str(z['history']))
 for iteration in range(len(history),20):
  cq=torch.zeros_like(q);sx=torch.zeros(d,device='cuda',dtype=torch.float64)
  classes=torch.zeros(2000,qwidth,device='cuda',dtype=torch.float64);brightness=torch.zeros(2,device='cuda',dtype=torch.float64)
  off=0;t=time.time()
  with torch.inference_mode():
   for j,x in enumerate(array_batches(cache,32) if cache else loader(ps,32)):
    x=x.cuda(non_blocking=True).float().flatten(1)/255.;z=x@q
    cq.add_(x.T@z);sx.add_(x.sum(0,dtype=torch.float64))
    ids=torch.arange(off,off+len(x),device='cuda');classes.index_add_(0,ids//50,z.double())
    brightness.index_add_(0,ids//N,x.mean(1).double());off+=len(x)
    if j%250==0:print(json.dumps(dict(stage='pca',method=method,iteration=iteration,n=off,seconds=time.time()-t)),flush=True)
  assert off==2*N
  mean=sx/(2*N);cq=(cq.double()-(2*N)*mean[:,None]*(mean@q.double())[None,:])/(2*N-1);cq=cq.float()
  small=(q.T@cq).double();eig,rot=torch.linalg.eigh((small+small.T)/2);order=torch.argsort(eig,descending=True);eig=eig[order];rot=rot[:,order].float()
  u=q@rot[:,:5];cu=cq@rot[:,:5]
  residual=(torch.linalg.vector_norm(cu-u*eig[:5].float()[None],dim=0)/eig[:5]).cpu().numpy()
  rec=dict(iteration=iteration,seconds=time.time()-t,eigenvalues=eig[:8].cpu().tolist(),relative_residual=residual.tolist());history.append(rec);print(json.dumps(rec),flush=True)
  if iteration>=2 and float(residual.max())<0.002:
   cc=(classes/50)@rot[:,:5].double()
   save(ROOT/'basis'/f'{method}.npz',U=u.cpu().numpy(),mean=mean.cpu().numpy(),eigenvalues=eig[:5].cpu().numpy(),class_coords=cc.cpu().numpy().reshape(2,1000,5),brightness_means=(brightness/N).cpu().numpy(),history=json.dumps(history),n=2*N)
   if cache:
    cache.unlink();(ROOT/'rgb_cache/current.json').unlink(missing_ok=True);cache_lock.close()
   return
  q=torch.linalg.qr(cq,mode='reduced')[0]
  save(prior,q=q.cpu().numpy(),history=json.dumps(history))
 raise RuntimeError(f'{method}: PCA residual did not converge; no transformed metrics released')

def intervention(case,stage,shard):
 method,side=case.rsplit('_',1);start=shard*CHUNK;end=start+CHUNK;vs=variants(case,stage)
 det=mc.InceptionV3Detector();out={v:[] for v in vs};diag={v:[] for v in vs};t=time.time()
 if stage=='latent':
  e=encoder(case);u=torch.load(basis(case),map_location='cpu',weights_only=False)['U'][:,:5].float().cuda()
  own=torch.from_numpy(np.load(stats_path(case))['class_coords']).float().cuda()
  target=torch.from_numpy(np.load(stats_path(method+'_only'))['class_coords']).float().cuda();bs=8
 else:
  z=np.load(ROOT/'basis'/f'{method}.npz');u=torch.from_numpy(z['U']).cuda()
  own=torch.from_numpy(z['class_coords'][SIDES.index(side)]).float().cuda();target=torch.from_numpy(z['class_coords'][0]).float().cuda()
  bm=float(z['brightness_means'][0]);bs=16
 off=start
 with torch.inference_mode():
  stream=array_batches(latent_path(case,shard),bs) if stage=='latent' else loader(paths(case)[start:end],bs)
  for j,x in enumerate(stream):
   x=x.cuda(non_blocking=True);cls=torch.arange(off,off+len(x),device='cuda')//50
   h=x if stage=='latent' else x.float()/255.;flat=h.flatten(1);coeff=flat@u
   for v in vs:
    if v=='brightness':y=(flat-flat.mean(1,keepdim=True)+bm).reshape_as(h)
    else:
     targets=(target if v.endswith('_only') else own)[cls]
     shifted=flat+(targets-coeff)@u.T
     err=float(((shifted@u)-targets).abs().max())
     assert err<0.005,(v,err)
     y=shifted.reshape_as(h)
    if stage=='latent':y,clip=decode(e,y)
    else:
     clip=float(((y<0)|(y>1)).float().mean());y=y.clamp(0,1).mul(255).round().to(torch.uint8)
    out[v].append(det(y).cpu().numpy())
    ym=y.float().flatten(1).mean(1)/255.
    diag[v].append([len(x),clip,float(ym.sum()),float(ym.square().sum())])
   off+=len(x)
   if j%50==0:print(json.dumps(dict(stage=stage,case=case,shard=shard,n=off-start,seconds=time.time()-t)),flush=True)
 assert off==end
 for v in vs:save(features_path(case,v,shard),features=np.concatenate(out[v]),indices=np.arange(start,end),diagnostics=np.array(diag[v]))

def original(case):
 method,side=case.rsplit('_',1)
 p=LINEAR/'edm/model_performance/results'/spec(case)['folder']/('cfg_only' if side=='only' else 'cfg_cubic_z2')/'inception.npy'
 meta=json.loads((p.parent/'inputs.json').read_text())
 observed=json.loads(done(key('audit',case)).read_text())
 assert meta['manifest_sha256']==observed['manifest_sha256'],case
 f=np.load(p,mmap_mode='r');assert f.shape==(N,2048)
 return np.array(f),str(p)
def metric(case,variant):
 if variant=='original':f,source=original(case);diag=None
 else:
  ds=[np.load(features_path(case,variant,s)) for s in range(N//CHUNK)]
  ids=np.concatenate([a['indices'] for a in ds]);assert np.array_equal(ids,np.arange(N))
  f=np.concatenate([a['features'] for a in ds]);source='streamed intervention feature shards';diag=None
  if 'diagnostics' in ds[0]:
   a=np.concatenate([d['diagnostics'] for d in ds]);n=a[:,0].sum();m=a[:,2].sum()/n
   diag=dict(clipped_pixel_fraction=float((a[:,0]*a[:,1]).sum()/n),mean_brightness=float(m),std_image_brightness=float(np.sqrt(max(0,a[:,3].sum()/n-m*m))))
 assert f.shape==(N,2048) and np.isfinite(f).all()
 fake=torch.from_numpy(f).cuda();acc=mc.FeatureAccumulator(2048,torch.device('cuda'));acc.add(fake);mu,cov=acc.finalize()
 ref=mc.load_reference_stats(mc.IMG512_REF_URL);fid=frechet_distance(mu,cov,ref['fid']['mu'],ref['fid']['sigma'])
 rh=spec(case)['real'];rp=LINEAR/'cfgpp_experiment/assets'/f'real_{rh}.pt'
 assert sha(rp)==rh
 real=torch.load(rp,map_location='cpu',weights_only=False)['features'].float().cuda()
 radius=mc.kth_nn_radii(fake,k=3,chunk=512);recall=mc.fraction_covered(real,fake,radius,chunk=512)
 result=dict(case=case,variant=variant,n=N,fid=float(fid),recall=float(recall),real_hash=rh,reference=mc.IMG512_REF_URL,pr_k=3,source=source,diagnostics=diag)
 atomic(ROOT/'results'/f'{case}__{variant}.json',result);print(json.dumps(result),flush=True)

def tasks():
 ts=[]
 def add(stage,case='',shard=None,deps=()):ts.append(dict(key=key(stage,case,shard),stage=stage,case=case,shard=shard,deps=list(deps)))
 for c in CASES:add('audit',c)
 for m in METHODS:add('pca',m,deps=[key('audit',m+'_'+s) for s in SIDES])
 # Interleave datasets across workers.
 for sh in range(N//CHUNK):
  for c in CASES:
   add('prep',c,sh,[key('audit',c)])
   add('roundtrip',c,sh,[key('prep',c,sh)])
 for c in CASES:add('aggregate',c,deps=[key('prep',c,s) for s in range(N//CHUNK)])
 for sh in range(N//CHUNK):
  for c in CASES:
   m=c.rsplit('_',1)[0]
   add('latent',c,sh,[key('aggregate',c),key('aggregate',m+'_only')])
   add('pixel',c,sh,[key('pca',m)])
 for c in CASES:
  add('metric',c+'__original',deps=[key('audit',c)])
  add('metric',c+'__roundtrip',deps=[key('roundtrip',c,s) for s in range(N//CHUNK)])
  for st in ['latent','pixel']:
   for v in variants(c,st):add('metric',c+'__'+v,deps=[key(st,c,s) for s in range(N//CHUNK)])
 return ts

def worker():
 ts=tasks();is_bk='RTX' in torch.cuda.get_device_name() or '6000' in torch.cuda.get_device_name()
 # Reserve Blackwell throughput for VAE work while A40 computes pixel covariance.
 if is_bk:ts.sort(key=lambda t:{'audit':0,'aggregate':1,'prep':2,'roundtrip':3,'latent':4,'metric':5,'pixel':6,'pca':7}[t['stage']])
 if ON_NODE2:ts.sort(key=lambda t:{'audit':0,'prep':1,'aggregate':2,'pca':3,'pixel':4,'latent':5,'roundtrip':6,'metric':7}[t['stage']])
 while True:
  if (ROOT/'STOP').exists():return
  unfinished=[t for t in ts if not done(t['key']).exists()]
  if not unfinished:
   summarize();return
  ran=False
  for task in unfinished:
   stage=task['stage'];case=task['case']
   # Image-reading stages stay with the node holding the original input.
   if stage in ['audit','prep','pixel'] and ((case in NODE2_CASES)!=ON_NODE2):continue
   if stage=='pca' and ((case!='edm2s')!=ON_NODE2):continue
   if not all(done(d).exists() for d in task['deps']):continue
   claim=ROOT/'claims'/task['key']
   try:claim.mkdir()
   except FileExistsError:continue
   atomic(claim/'owner.json',dict(host=socket.gethostname(),job=os.getenv('SLURM_JOB_ID'),gpu=torch.cuda.get_device_name(),time=time.time()))
   t=time.time();stage=task['stage'];c=task['case'];s=task['shard']
   try:
    if stage=='audit':
     if not audit(c):
      (claim/'owner.json').unlink();claim.rmdir();continue
    elif stage=='aggregate':aggregate(c)
    elif stage=='pca':pca(c)
    elif stage=='prep':prep(c,s)
    elif stage=='roundtrip':roundtrip(c,s)
    elif stage in ['latent','pixel']:intervention(c,stage,s)
    elif stage=='metric':metric(*c.split('__'))
    if stage!='audit':atomic(done(task['key']),dict(**task,seconds=time.time()-t,gpu=torch.cuda.get_device_name(),host=socket.gethostname()))
    print('DONE',task['key'],time.time()-t,flush=True);ran=True
    torch.cuda.empty_cache();break
   except Exception:
    atomic(claim/'error.json',dict(error=traceback.format_exc(),time=time.time()));traceback.print_exc();raise
  if not ran:time.sleep(15)

def summarize():
 rs=[json.loads(p.read_text()) for p in sorted((ROOT/'results').glob('*.json'))]
 assert len(rs)==33,len(rs)
 by={(r['case'],r['variant']):r for r in rs};comparisons=[]
 for m in METHODS:
  for v in ['original','roundtrip','latent_own','latent_only','pixel_own','pixel_only','brightness']:
   bv={'latent_only':'latent_own','pixel_only':'pixel_own','brightness':'original'}.get(v,v)
   b=by[m+'_only',bv];c=by[m+'_cubic',v]
   comparisons.append(dict(method=m,condition=v,only_fid=b['fid'],cubic_fid=c['fid'],delta_fid=c['fid']-b['fid'],only_recall=b['recall'],cubic_recall=c['recall'],delta_recall=c['recall']-b['recall']))
 atomic(ROOT/'summary.json',dict(models=[s['name'] for s in SPECS.values()],guidance='CFG',z_max=2,r=5,results=rs,comparisons=comparisons,complete=True))
 tmp=ROOT/f'summary.{os.getpid()}.csv'
 with tmp.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
 os.replace(tmp,ROOT/'summary.csv')
 lines=['# CFG component ablation results','',
  '| Model | Condition | Only FID | Cubic FID | ΔFID | Only recall | Cubic recall | ΔRecall |',
  '|---|---|---:|---:|---:|---:|---:|---:|']
 for r in comparisons:
  lines.append('| '+spec(r['method'])['name']+' | '+r['condition']+' | '+' | '.join(f'{r[k]:.5f}' for k in ['only_fid','cubic_fid','delta_fid','only_recall','cubic_recall','delta_recall'])+' |')
 lines.extend(['','Δ = cubic − only. Lower FID and higher recall are favorable.','',
  'Latent interventions should also be compared with the roundtrip control. Pixel clipping diagnostics are in summary.json.',
  'This pilot is complete. Additional guidance experiments require user approval.'])
 temp=ROOT/f'summary.{os.getpid()}.md';temp.write_text('\n'.join(lines)+'\n');os.replace(temp,ROOT/'summary.md')
 atomic(ROOT/'COMPLETE.json',dict(time=time.time(),models=[s['name'] for s in SPECS.values()],unique_metric_sets=33,comparisons=21,awaiting_user_approval=True))

if __name__=='__main__':
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','smoke','validate','summary']);p.add_argument('--case',default='edm2s_only');a=p.parse_args()
 if a.action=='worker':worker()
 elif a.action=='summary':summarize()
 else:
  case=a.case;assert torch.cuda.is_available();e=encoder(case);u=torch.load(basis(case),map_location='cpu',weights_only=False)['U'][:,:5].float().cuda()
  x=next(iter(loader(paths(case)[:8],8))).cuda();det=mc.InceptionV3Detector();t=time.time()
  with torch.inference_mode():
   h=encode(e,x)
   cp=ROOT/'latents'/f'smoke_{os.getpid()}.npy';np.save(cp,h.cpu().numpy())
   cached=next(array_batches(cp,8)).cuda();assert torch.equal(h,cached);cp.unlink()
   y,clip=decode(e,h);f=det(y);c=h.flatten(1)@u;target=c.mean(0);h2=(cached.flatten(1)+(target-c)@u.T).reshape_as(h)
   assert torch.allclose(h2.flatten(1)@u,target.expand_as(c),atol=0.003)
   y2,_=decode(e,h2);f2=det(y2)
  torch.cuda.synchronize();print(json.dumps(dict(smoke='passed',case=case,fp32_cache_exact=True,gpu=torch.cuda.get_device_name(),shape=list(h.shape),features=list(f.shape),finite=bool(torch.isfinite(f2).all()),seconds=time.time()-t,clip=clip)),flush=True)
  if a.action=='validate':
   del e,det,h,cached,y,y2,f,f2;torch.cuda.empty_cache();rgb_benchmark()
