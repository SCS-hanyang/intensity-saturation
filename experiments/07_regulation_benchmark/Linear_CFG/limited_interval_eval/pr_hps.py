import argparse,csv,hashlib,json,os,sys,time
from pathlib import Path
WORK=Path('/path/to/workspace');LINEAR=WORK/'Linear_CFG'
os.environ['HF_HOME']=str(WORK/'.cache/huggingface')
sys.path.insert(0,str(LINEAR/'dt_full_range'))
import evaluate_run as ev
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--task',choices=['pr','hps'],required=True);a=p.parse_args()
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
 ev.assert_no_triton_kernels();device=torch.device('cuda');start=time.time()
 manifest=a.run/'manifest_50k.csv';rows=list(csv.DictReader(manifest.open()));assert len(rows)==50000
 paths=[str(a.run/r['image']) for r in rows];classes=[int(r['class_idx']) for r in rows]
 indices=np.asarray([int(r['index']) for r in rows]);assert np.array_equal(indices,np.arange(50000))
 result=dict(method=a.run.name,task=a.task,n=50000,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),config_hash=json.loads((a.run/'config.json').read_text())['config_hash'])
 if a.task=='pr':
  rp=torch.load(ev.REAL,map_location='cpu');assert rp['n_images']==50000 and rp['feature_dim']==2048
  detector=ev.mc.InceptionV3Detector();features=[]
  with torch.inference_mode():
   for b,img in enumerate(ev.mc.make_loader(paths,64,4)):
    features.append(detector(img.permute(0,3,1,2).to(device)).float().cpu())
    if b%100==0:print(f'Inception {min((b+1)*64,50000)}/50000',flush=True)
  del detector;torch.cuda.empty_cache()
  fake=torch.cat(features).to(device);real=rp['features'].to(device,torch.float32)
  print('Computing k=3 precision/recall',flush=True)
  precision,recall=ev.mc.precision_recall(real,fake,k=3,chunk=512)
  np.savez(a.run/'limited_eval_inception.npz',indices=indices,features=fake.cpu().numpy())
  result.update(precision=precision,recall=recall,reference=str(ev.REAL),real_sha256=ev.sha(ev.REAL),pr_k=3,feature_space='InceptionV3, 2048 dimensions')
 else:
  names=ResNet50_Weights.IMAGENET1K_V2.meta['categories'];prompts=[f'a photo of a {n}' for n in names]
  model,transform,text=ev.load_hps('v2.1',prompts,device);values=[]
  loader=DataLoader(ev.HPSImages(paths,classes,transform),batch_size=32,num_workers=4,shuffle=False,pin_memory=True)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
   for b,(imgs,cls) in enumerate(loader):
    features=model.encode_image(imgs.to(device),normalize=True).float()
    values.append((features*text[cls.to(device)]).sum(1).cpu().numpy())
    if b%100==0:print(f'HPSv2.1 {min((b+1)*32,50000)}/50000',flush=True)
  values=np.concatenate(values);assert len(values)==50000 and np.isfinite(values).all()
  np.savez(a.run/'hpsv2_1_50k.npz',indices=indices,scores=values)
  from huggingface_hub import hf_hub_download
  from hpsv2.utils import hps_version_map
  checkpoint=hf_hub_download('xswu/HPSv2',hps_version_map['v2.1'],local_files_only=True)
  result.update(hpsv2_1=float(values.mean()),hpsv2_1_std=float(values.std(ddof=1)),hps_checkpoint_sha256=ev.sha(checkpoint),prompt_template='a photo of a {class_name}',prompts_sha256=ev.digest(prompts))
 result.update(seconds=time.time()-start,gpu=torch.cuda.get_device_name(),torch=torch.__version__)
 out=Path('/path/to/workspace/Linear_CFG/limited_interval_eval/pr_hps.py').parent/'results'/f'{a.run.name}_{a.task}.json';ev.atomic_json(out,result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
