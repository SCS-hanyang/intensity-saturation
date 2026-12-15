"""Evaluate HPSv2.1 on the exact 20k indices used by the recall sweep."""
import os
os.environ['HF_HOME']='/path/to/workspace/.cache/huggingface'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['XFORMERS_DISABLED']='1'
import argparse, hashlib, json, socket, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import ResNet50_Weights
SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app17/source/evaluate_hps.py').parent
OUT=SOURCE.parent
sys.path.insert(0,'/path/to/workspace/Linear_CFG/edm2')
from evaluate_hps_clipiqa import load_hps

def selected():
    pairs=json.loads((SOURCE/'matching.json').read_text())['rows']
    names=sorted({r[k+'_run'] for r in pairs for k in ('baseline','ours')})
    records={r['run']:r for r in json.loads((SOURCE/'metrics_20k.json').read_text())}
    return [records[n] for n in names]

class Images(Dataset):
    def __init__(self, paths, indices, transform):
        self.paths,self.indices,self.transform=paths,indices,transform
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im: x=self.transform(im.convert('RGB'))
        return x,int(self.indices[i]//50)

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);a=p.parse_args()
    record=selected()[a.task];run=record['run'];out=OUT/'results'/run;out.mkdir(parents=True,exist_ok=True)
    if (out/'hps.json').exists(): print('Already complete:',run);return
    indices=np.array([50*c+j for c in range(1000) for j in range(20)])
    root=Path(record['images_root']);paths=[root/f'images/class{i//50:04d}/img{i:08d}.png' for i in indices]
    assert len(paths)==record['n_images']==20000 and all(p.is_file() for p in paths)
    features=Path('/path/to/outputs/cfg_weight_sweep_20k')/run/'features_20k.npz'
    with np.load(features) as f: assert np.array_equal(f['indices'],indices)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    prompts=[f'a photo of a {name}' for name in ResNet50_Weights.IMAGENET1K_V2.meta['categories']]
    start=time.time();device=torch.device('cuda');model,transform,text=load_hps('v2.1',prompts,device)
    values=[]
    loader=DataLoader(Images(paths,indices,transform),batch_size=32,num_workers=4,shuffle=False,pin_memory=True)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for b,(imgs,cls) in enumerate(loader):
            emb=model.encode_image(imgs.to(device),normalize=True).float()
            values.append((emb*text[cls.to(device)]).sum(1).cpu().numpy())
            if b%100==0: print(run,min((b+1)*32,20000),flush=True)
    scores=np.concatenate(values);assert len(scores)==20000 and np.isfinite(scores).all()
    np.savez(out/'hpsv2_1.npz',indices=indices,scores=scores)
    from huggingface_hub import hf_hub_download
    from hpsv2.utils import hps_version_map
    checkpoint=Path(hf_hub_download('xswu/HPSv2',hps_version_map['v2.1'],local_files_only=True))
    sha=hashlib.sha256()
    with checkpoint.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''): sha.update(chunk)
    result=dict(run=run,n=20000,hpsv2_1=float(scores.mean()),std=float(scores.std(ddof=1)),
        prompt_template='a photo of a {class_name}',prompts_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        checkpoint_sha256=sha.hexdigest(),indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
        images_root=str(root),host=socket.gethostname(),gpu=torch.cuda.get_device_name(),seconds=time.time()-start)
    temp=out/'hps.pending.json';temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(out/'hps.json')
    print(json.dumps(result),flush=True)
if __name__=='__main__': main()
