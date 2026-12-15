"""Evaluate 35 cubic cells and CFG-only using the same 100 classes × 50 images."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import socket
import time
from collections import Counter
import evaluate_10k as core
import numpy as np
import torch

HERE=Path('/path/to/workspace/z_max_sweep/evaluate_5k.py').parent
WORK=HERE/'evaluation_5k'
mc=core.mc
protocol=core.protocol

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['reference','worker']); p.add_argument('--rank',type=int,default=0); a=p.parse_args()
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=True
    refpath=WORK/'real_5k.pt'
    if a.mode=='reference':
        old=torch.load(HERE/'evaluation_10k/real_10k.pt',map_location='cpu',weights_only=False)
        labels=np.asarray(old['class_indices']); idx=np.concatenate([np.flatnonzero(labels==c)[:50] for c in protocol.CLASS_INDICES])
        assert len(idx)==5000 and Counter(labels[idx])==Counter({c:50 for c in protocol.CLASS_INDICES})
        payload={'features':old['features'][idx], 'class_indices':labels[idx].tolist(), 'paths':[old['paths'][i] for i in idx],
                 'preprocessing':old['preprocessing'],'selection':'first 50 sorted real files in each of the same 100 classes',
                 'source_sha256':core.sha(HERE/'evaluation_10k/real_10k.pt')}
        torch.save(payload,refpath)
        core.atomic_json(WORK/'real_manifest.json',[{'path':path,'class_idx':ci} for path,ci in zip(payload['paths'],payload['class_indices'])])
        print('Reference complete: same 100 classes × 50 = 5000; existing exact real features subset',flush=True); return
    payload=torch.load(refpath,map_location='cpu',weights_only=False); real=payload['features'].cuda(); assert real.shape==(5000,2048)
    refsha=core.sha(refpath); acc=mc.FeatureAccumulator(2048,torch.device('cuda')); acc.add(real); stats=acc.finalize(); radii=mc.kth_nn_radii(real,k=3)
    detector=mc.InceptionV3Detector()
    # Baseline first; remaining 35 cubic settings split across three GPUs.
    for task in range(a.rank,36,3):
        baseline=task==0
        if baseline:
            name='cfg_only'; pc=None; z=None; run=Path('/path/to/outputs/generated_50k/cfg_only')
        else:
            pc,z=protocol.combo_from_task(task-1); name=protocol.run_name('cfg',pc,z); run=Path('/path/to/outputs/generated_cubic_tuning_stage1')/name
        config=json.loads((run/'config.json').read_text()); assert config['status']=='complete' and config['guidance']=={'kind':'cfg','weight':4.0}
        assert config['sampler']['num_steps']==32
        comparison=json.loads((Path('/path/to/outputs/generated_cubic_tuning_stage1')/'cfg_cubic_pcs0-0_z1/config.json').read_text())
        for branch in ['cond','uncond']: assert config['model'][branch]==comparison['model'][branch]
        rows=list(csv.DictReader((run/'manifest.csv').open()))
        if baseline:
            assert config['treatment']['kind']=='none'
            rows=[r for r in rows if int(r['class_idx']) in protocol.CLASS_INDICES]
        else:
            rows=rows[:5000]
            for i,r in enumerate(rows): assert (int(r['index']),int(r['noise_seed']),int(r['class_idx']))==(i,i,protocol.class_for_index(i))
        assert len(rows)==5000 and Counter(int(r['class_idx']) for r in rows)==Counter({c:50 for c in protocol.CLASS_INDICES})
        paths=[run/r['image'] for r in rows]; assert len(set(paths))==5000 and all(p.is_file() for p in paths)
        provenance={'source':str(run),'config_sha256':core.sha(run/'config.json'),'manifest_sha256':core.sha(run/'manifest.csv'),'reference_sha256':refsha,
                    'selected_images_metadata_sha256':hashlib.sha256(json.dumps([(r['image'],p.stat().st_size,p.stat().st_mtime_ns) for r,p in zip(rows,paths)]).encode()).hexdigest()}
        dest=WORK/'results'/f'{name}.json'
        if dest.exists():
            assert json.loads(dest.read_text())['provenance']==provenance; continue
        print('Evaluate',name,flush=True); start=time.time(); fake,pixels=core.extract(paths,detector)
        fa=mc.FeatureAccumulator(2048,torch.device('cuda')); fa.add(fake)
        fid=mc.frechet_distance(*fa.finalize(),*stats); fr=mc.kth_nn_radii(fake,k=3)
        precision=mc.fraction_covered(fake,real,radii); recall=mc.fraction_covered(real,fake,fr); fe=pixels[:,0]+pixels[:,1]
        result=dict(run=name,pcs=pc,n_pcs=0 if baseline else int(pc.split('-')[1])+1,z_max=z,n_images=5000,cfg_weight=4.,
            fid=fid,precision=precision,recall=recall,eca10=float(np.maximum(fe-.1,0).mean()),saturation=float(pixels[:,2].mean()),
            contrast=float(pixels[:,3].mean()),cr10=float((fe>.1).mean()),mean_f_ext=float(fe.mean()))
        assert all(np.isfinite(result[k]) for k in ['fid','precision','recall','eca10','saturation'])
        np.savez_compressed(WORK/'results'/f'{name}_pixels.npz',pixel_metrics=pixels,
            columns=np.array(['f_white','f_black','saturation','contrast']),image=np.array([r['image'] for r in rows]),
            index=np.array([int(r['index']) for r in rows]),noise_seed=np.array([int(r['noise_seed']) for r in rows]),
            class_idx=np.array([int(r['class_idx']) for r in rows]),provenance=json.dumps(provenance))
        with (WORK/'results'/f'{name}_selection.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        core.atomic_json(dest,dict(metrics=result,provenance=provenance,protocol={
            'features':'StyleGAN3 InceptionV3 2048-d','fid':'matched 5k subset; identical 100 classes × 50 real and generated',
            'precision_recall':'Kynkaanniemi k=3','real_preprocessing':payload['preprocessing'],
            'selection':'all 50 images of the selected 100 classes' if baseline else 'first 5000 local indices (50 per class)',
            'seed_note':'Class counts match; CFG-only and cubic noise seeds differ. This is not a paired-seed comparison.',
            'eca10':'mean(max(f_white+f_black-0.10,0)); white all RGB>=249; black all RGB<=6',
            'saturation':'mean pixel HSV S, then image mean'},env={'seconds':time.time()-start,'host':socket.gethostname(),'torch':torch.__version__}))
        print('DONE',name,json.dumps(result),flush=True)
        del fake,fa,fr

if __name__=='__main__': main()
