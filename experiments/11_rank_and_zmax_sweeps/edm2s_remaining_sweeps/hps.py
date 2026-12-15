"""Paired ImageNet-prompt HPSv2.1; raw scores retained per image."""
import argparse, os, json
import common as c
os.environ['HF_HOME']=str(c.WORKSPACE/'.cache/huggingface')
os.environ['TORCH_COMPILE_DISABLE']='1'
os.environ['TORCHDYNAMO_DISABLE']='1'
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import ResNet50_Weights
from evaluate_hps_clipiqa import load_hps
import cache_io
class Images(Dataset):
    def __init__(self,run,rows,t): self.run,self.rows,self.t=run,rows,t
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(self.run/r['image']) as im: return self.t(im.convert('RGB')),int(r['class_idx'])
def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',type=int,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    c.install_signals();c.checkpoint_boundary();c.check_protocol()
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
    task=c.tasks()[a.task]; run=c.OUT/task['run']; rows=c.rows()
    config=json.loads((run/'config.json').read_text())
    if a.smoke: rows=rows[:64]
    else: assert config['status']=='complete'
    work=c.HERE/('_smoke' if a.smoke else 'results')/task['run']; work.mkdir(parents=True,exist_ok=True)
    provenance=dict(protocol_sha256=c.sha(c.HERE/'protocol.json'),config_sha256=c.sha(run/'config.json'),manifest_sha256=c.sha(run/'manifest.csv'),evaluator_sha256=c.sha(__file__))
    if (work/'hps.json').exists():
        assert json.loads((work/'hps.json').read_text())['provenance']==provenance
        return
    prompts=[f'a photo of a {n}' for n in ResNet50_Weights.IMAGENET1K_V2.meta['categories']]
    device=torch.device('cuda'); model,t,text=load_hps('v2.1',prompts,device); values=[]
    checkpoint=work/'checkpoints/hps'; checkpoint.mkdir(parents=True,exist_ok=True)
    identity=checkpoint/'identity.json'
    if identity.exists(): assert json.loads(identity.read_text())==provenance
    else: c.atomic_json(identity,provenance)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for start in range(0,len(rows),512):
            c.checkpoint_boundary();dest=checkpoint/f'{start:05d}.pt'
            if dest.exists(): scores=torch.load(dest,map_location='cpu',weights_only=True)
            else:
                pieces=[]
                loader=DataLoader(Images(run,rows[start:start+512],t),batch_size=32,num_workers=4,shuffle=False)
                for im,cls in loader:
                    f=model.encode_image(im.to(device),normalize=True).float()
                    pieces.append((f*text[cls.to(device)]).sum(1).cpu())
                scores=torch.cat(pieces);cache_io.save(dest,scores)
            assert len(scores)==len(rows[start:start+512]);values.append(scores.numpy())
            c.atomic_json(work/'hps_progress.json',dict(completed=start+len(scores),total=len(rows)))
            print('HPS',start+len(scores),flush=True)
    scores=np.concatenate(values); assert scores.shape==(len(rows),) and np.isfinite(scores).all()
    np.savez_compressed(work/'hpsv2_1.npz',scores=scores,index=[int(r['index']) for r in rows],noise_seed=[int(r['noise_seed']) for r in rows],class_idx=[int(r['class_idx']) for r in rows])
    c.atomic_json(work/'hps.json',dict(n_images=len(rows),hpsv2_1=float(scores.mean()),hpsv2_1_std=float(scores.std()),provenance=provenance,prompts=prompts))
    print('HPS COMPLETE',float(scores.mean()),flush=True)
if __name__=='__main__': main()
