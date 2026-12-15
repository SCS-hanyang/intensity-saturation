"""DINOv2 ViT-L/14 Frechet distance on the existing balanced20k selections."""
import argparse,csv,json,time,socket,hashlib,os
os.environ["XFORMERS_DISABLED"]="1"
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import evaluate_10k as core
mc=core.mc
H=Path('/path/to/workspace/z_max_sweep/evaluate_dinov2_20k.py').parent;W=H/'evaluation_dinov2_20k';OLD=H/'evaluation_balanced20k'
CACHE=Path('~/.cache/dnnlib/torch_hub')
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=11);p.add_argument('--task-indices');a=p.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
 detector=mc.DINOv2Detector.__new__(mc.DINOv2Detector);detector.resize_mode='torch'
 detector.model=torch.hub.load(str(CACHE/'facebookresearch_dinov2_main'),'dinov2_vitl14',source='local',pretrained=False)
 checkpoint=CACHE/'checkpoints/dinov2_vitl14_pretrain.pth'
 detector.model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));detector.model.eval().requires_grad_(False).cuda()
 model_sha=core.sha(checkpoint)
 tasks=[{'run':'real20k'}]+json.loads((OLD/'plan.json').read_text())['tasks']
 if a.task_indices:tasks=[tasks[int(i)] for i in a.task_indices.split(',')]
 for t in tasks[a.rank::a.world]:
  name=t['run'];dest=W/'results'/f'{name}.json'
  if dest.exists():continue
  start=time.time()
  if name=='real20k':
   selection=OLD/'real_manifest.json';rows=json.loads(selection.read_text());paths=[Path(r['path']) for r in rows]
  else:
   selection=OLD/'results'/f'{name}_selection.csv';rows=list(csv.DictReader(selection.open()));paths=[Path(t['source'])/r['image'] for r in rows]
  assert len(paths)==20000 and Counter(int(r['class_idx']) for r in rows)==Counter({c:20 for c in range(1000)})
  metadata=hashlib.sha256(json.dumps([(str(f),f.stat().st_size,f.stat().st_mtime_ns) for f in paths]).encode()).hexdigest()
  loader=mc.make_loader([str(f) for f in paths],64,4,transform=core.crop if name=='real20k' else None)
  acc=mc.FeatureAccumulator(1024,torch.device('cuda'));features=[]
  print('START',name,flush=True)
  for i,im in enumerate(loader):
   f=detector(im.cuda().permute(0,3,1,2).contiguous()).float();assert f.shape[1]==1024 and torch.isfinite(f).all()
   acc.add(f);features.append(f.cpu())
   if i%40==0:print(name,min((i+1)*64,20000),'seconds',round(time.time()-start,1),flush=True)
  assert acc.n==20000
  mu,sigma=acc.finalize();np.savez(W/'results'/f'{name}_stats.npz',mu=mu,sigma=sigma,n=acc.n)
  torch.save(torch.cat(features),W/'results'/f'{name}_features.pt')
  core.atomic_json(dest,{'run':name,'n_images':acc.n,'classes':1000,'images_per_class':20,'model':'DINOv2 ViT-L/14, 1024-d CLS, float32','checkpoint_sha256':model_sha,'selection_sha256':core.sha(selection),'selection_path':str(selection),'image_metadata_sha256':metadata,'resize':'torch bicubic antialias 224x224; ImageNet mean/std','real_preprocessing':'EDM2 center-crop-dhariwal 512','stats_sha256':core.sha(W/'results'/f'{name}_stats.npz'),'seconds':time.time()-start,'host':socket.gethostname(),'torch':torch.__version__,'attention':'PyTorch SDPA; xFormers disabled'})
  print('DONE',name,round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
