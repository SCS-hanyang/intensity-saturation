"""Portable feature chunks; no CUDA tensors or live model objects on disk."""
import os
import common as c
import numpy as np
import torch

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp');torch.save(data,tmp);tmp.replace(path)

def extract(paths,detector,work,provenance,stage,core):
    checkpoint=work/'checkpoints'/stage;checkpoint.mkdir(parents=True,exist_ok=True)
    identity=checkpoint/'identity.json'
    if identity.exists():assert __import__('json').loads(identity.read_text())==provenance
    else:c.atomic_json(identity,provenance)
    parts=[];pixels=[]
    for start in range(0,len(paths),512):
        c.checkpoint_boundary();dest=checkpoint/f'{start:05d}.pt';subset=paths[start:start+512]
        if dest.exists():
            data=torch.load(dest,map_location='cpu',weights_only=True)
        else:
            if stage=='inception':
                f,p=core.extract(subset,detector)
                data=dict(features=f.cpu(),pixels=torch.from_numpy(p))
            else:
                f=[]
                for im in core.mc.make_loader([str(p) for p in subset],64,4):
                    f.append(detector(im.cuda().permute(0,3,1,2).contiguous()).float().cpu())
                data=dict(features=torch.cat(f))
            save(dest,data)
        features=data['features'];assert features.shape==(len(subset),2048 if stage=='inception' else 1024)
        assert torch.isfinite(features).all();parts.append(features)
        if 'pixels' in data:pixels.append(data['pixels'].numpy())
        c.atomic_json(work/'evaluation_progress.json',dict(stage=stage,completed=start+len(subset),total=len(paths)))
        print(stage,start+len(subset),'/',len(paths),flush=True)
    c.checkpoint_boundary()
    return torch.cat(parts).cuda(),np.concatenate(pixels) if pixels else None
