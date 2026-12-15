"""Recompute all five metrics for the 35-cell matched 10k CFG cubic grid."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
HERE=Path('/path/to/workspace/z_max_sweep/evaluate_10k.py').parent
WORK=HERE/'evaluation_10k'
sys.path.insert(0,str(HERE.parent/'Linear_CFG/edm2'))
sys.path.insert(0,str(HERE.parent/'cubic_tuning_10k'))
os.environ.setdefault('MPLCONFIGDIR','/tmp/user-metrics10k-matplotlib')
import numpy as np
import torch
import metrics_common as mc
import tuning_10k_common as protocol

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def crop(a): return mc.center_crop_imagenet(512,a)
def atomic_json(p,data):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(data,indent=2)); t.replace(p)

@torch.no_grad()
def extract(paths,detector,real=False):
    features=[]; pixels=[]
    loader=mc.make_loader([str(p) for p in paths],64,6,transform=crop if real else None)
    for i,im in enumerate(loader):
        im=im.cuda(); assert im.shape[1:]==(512,512,3)
        features.append(detector(im.permute(0,3,1,2).contiguous()).float())
        if not real:
            low=im.amin(-1); high=im.amax(-1)
            fw=(low>=249).double().mean((1,2)); fb=(high<=6).double().mean((1,2))
            sat,contrast=mc.saturation_contrast(im)
            pixels.append(torch.stack([fw,fb,sat.double(),contrast.double()],1).cpu().numpy())
        if i%40==0: print(f'features {min((i+1)*64,len(paths))}/{len(paths)}',flush=True)
    return torch.cat(features), np.concatenate(pixels) if pixels else None

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['reference','worker']); p.add_argument('--rank',type=int,default=0); a=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    refpath=WORK/'real_10k.pt'
    detector=mc.InceptionV3Detector()
    if a.mode=='reference':
        train=Path('/path/to/datasets/imagenet/train'); synsets=sorted(d.name for d in train.iterdir() if d.is_dir()); assert len(synsets)==1000
        paths=[]; labels=[]
        for ci in protocol.CLASS_INDICES:
            files=sorted(f for f in (train/synsets[ci]).iterdir() if f.suffix.lower() in ['.jpeg','.jpg','.png'])[:100]
            assert len(files)==100; paths+=files; labels += [ci]*100
        feats,_=extract(paths,detector,real=True)
        manifest=[dict(path=str(f),class_idx=ci,size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns) for f,ci in zip(paths,labels)]
        atomic_json(WORK/'real_manifest.json',manifest)
        torch.save(dict(features=feats.cpu(),class_indices=labels,paths=[str(f) for f in paths],
                        preprocessing='EDM2 center-crop-dhariwal 512',selection='sorted first 100 images per selected class',
                        manifest_sha256=sha(WORK/'real_manifest.json')),refpath)
        print('Reference complete: 100 classes × 100 = 10000',flush=True); return
    payload=torch.load(refpath,map_location='cpu',weights_only=False)
    real=payload['features'].cuda(); assert real.shape==(10000,2048)
    refsha=sha(refpath); ra=mc.FeatureAccumulator(2048,torch.device('cuda')); ra.add(real); realstats=ra.finalize()
    realradii=mc.kth_nn_radii(real,k=3)
    for task in range(a.rank,35,3):
        pc,z=protocol.combo_from_task(task); name=protocol.run_name('cfg',pc,z)
        run=Path('/path/to/outputs/generated_cubic_tuning_stage1')/name
        dest=WORK/'results'/f'{name}.json'
        config=json.loads((run/'config.json').read_text()); sig=config['protocol_signature']
        assert config['status']=='complete' and sig['n_images']==10000
        assert sig['pcs']==pc and sig['z_max']==z and config['guidance']=={'kind':'cfg','weight':4.0}
        rows=list(csv.DictReader((run/'manifest.csv').open())); assert len(rows)==10000
        for i,r in enumerate(rows):
            assert (int(r['index']),int(r['noise_seed']),int(r['class_idx']),r['image'])==(i,i,protocol.class_for_index(i),protocol.relative_image_path(i))
        paths=[run/r['image'] for r in rows]
        assert set(paths)==set((run/'images').rglob('*.png'))
        provenance={'source':str(run),'config_sha256':sha(run/'config.json'),'manifest_sha256':sha(run/'manifest.csv'),'reference_sha256':refsha,
                    'image_metadata_sha256':hashlib.sha256(json.dumps([(r['image'],f.stat().st_size,f.stat().st_mtime_ns) for r,f in zip(rows,paths)]).encode()).hexdigest()}
        if dest.exists():
            old=json.loads(dest.read_text()); assert old['provenance']==provenance
            print('Reuse',name,flush=True); continue
        start=time.time(); print('Evaluate',name,flush=True)
        fake,pixels=extract(paths,detector)
        fa=mc.FeatureAccumulator(2048,torch.device('cuda')); fa.add(fake)
        fid=mc.frechet_distance(*fa.finalize(),*realstats)
        fakeradii=mc.kth_nn_radii(fake,k=3)
        precision=mc.fraction_covered(fake,real,realradii)
        recall=mc.fraction_covered(real,fake,fakeradii)
        fext=pixels[:,0]+pixels[:,1]
        result=dict(run=name,pcs=pc,n_pcs=int(pc.split('-')[1])+1,z_max=z,n_images=10000,cfg_weight=4.0,
                    fid=fid,precision=precision,recall=recall,eca10=float(np.maximum(fext-.1,0).mean()),
                    saturation=float(pixels[:,2].mean()),contrast=float(pixels[:,3].mean()),cr10=float((fext>.1).mean()),mean_f_ext=float(fext.mean()))
        assert all(np.isfinite(result[k]) for k in ['fid','precision','recall','eca10','saturation'])
        np.savez_compressed(WORK/'results'/f'{name}_pixels.npz',pixel_metrics=pixels,
                            columns=np.array(['f_white','f_black','saturation','contrast']),image=np.array([r['image'] for r in rows]),
                            index=np.arange(10000),class_idx=np.array([int(r['class_idx']) for r in rows]),provenance=json.dumps(provenance))
        atomic_json(dest,dict(metrics=result,provenance=provenance,protocol={
            'features':'StyleGAN3 InceptionV3 2048-d','fid':'EDM2 Frechet; matched 10k subset, not FID-50k',
            'precision_recall':'Kynkaanniemi k=3; 10000 real and 10000 generated',
            'reference_manifest':str(WORK/'real_manifest.json'),'eca10':'mean(max(f_white+f_black-0.10,0)); white all RGB>=249; black all RGB<=6',
            'saturation':'mean pixel HSV S, then image mean','real_preprocessing':payload['preprocessing']},
            env={'host':socket.gethostname(),'seconds':time.time()-start,'torch':torch.__version__}))
        print(f'DONE {name}: {json.dumps(result)} seconds={time.time()-start:.1f}',flush=True)
        del fake,fa,fakeradii

if __name__=='__main__': main()
