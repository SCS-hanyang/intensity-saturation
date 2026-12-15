"""KID for the existing class-matched 5k comparison; shared subset sampling."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import socket
import time
import evaluate_10k as core
import numpy as np
import torch

HERE=Path('/path/to/workspace/z_max_sweep/evaluate_kid.py').parent
WORK=HERE/'evaluation_kid'
mc=core.mc
SEED=20260923
SUBSETS=100
SUBSET_SIZE=1000

def kernel(x,y):
    return (x @ y.T / x.shape[1] + 1).pow(3)

def mmd_unbiased(xx,yy,xy):
    n,m=xx.shape[0],yy.shape[0]
    return (xx.sum()-xx.diagonal().sum())/(n*(n-1)) + (yy.sum()-yy.diagonal().sum())/(m*(m-1)) - 2*xy.mean()

def scores(fake,real,real_kernel,indices):
    fake=fake.double(); real=real.double()
    kk=kernel(fake,fake); cross=kernel(fake,real)
    full=float(mmd_unbiased(kk,real_kernel,cross))
    vals=[]
    for fi,ri in indices:
        fi=torch.as_tensor(fi,device=fake.device); ri=torch.as_tensor(ri,device=fake.device)
        vals.append(float(mmd_unbiased(kk[fi[:,None],fi[None,:]],real_kernel[ri[:,None],ri[None,:]],cross[fi[:,None],ri[None,:]])))
    return full,np.asarray(vals,dtype=np.float64)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--rank',type=int,default=0); a=p.parse_args()
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=True
    refpath=HERE/'evaluation_5k/real_5k.pt'
    payload=torch.load(refpath,map_location='cpu',weights_only=False); real=payload['features'].cuda().double(); assert real.shape==(5000,2048)
    refsha=core.sha(refpath); real_kernel=kernel(real,real)
    rng=np.random.default_rng(SEED)
    indices=[(rng.choice(5000,SUBSET_SIZE,replace=False),rng.choice(5000,SUBSET_SIZE,replace=False)) for _ in range(SUBSETS)]
    indexhash=hashlib.sha256(np.asarray(indices).tobytes()).hexdigest()
    names=['cfg_only']+[r['run'] for r in json.loads((HERE/'results/metrics.json').read_text())]
    assert len(names)==36
    detector=mc.InceptionV3Detector()
    for name in names[a.rank::3]:
        previous=HERE/'evaluation_5k/results'/f'{name}.json'; old=json.loads(previous.read_text())
        assert old['provenance']['reference_sha256']==refsha
        source=Path(old['provenance']['source'])
        rows=list(csv.DictReader((HERE/'evaluation_5k/results'/f'{name}_selection.csv').open()))
        paths=[source/r['image'] for r in rows]; assert len(paths)==5000
        current=hashlib.sha256(json.dumps([(r['image'],p.stat().st_size,p.stat().st_mtime_ns) for r,p in zip(rows,paths)]).encode()).hexdigest()
        assert current==old['provenance']['selected_images_metadata_sha256']
        dest=WORK/'results'/f'{name}.json'
        provenance=dict(previous_evaluation_sha256=core.sha(previous),reference_sha256=refsha,selection_sha256=core.sha(HERE/'evaluation_5k/results'/f'{name}_selection.csv'),subset_indices_sha256=indexhash)
        if dest.exists():
            assert json.loads(dest.read_text())['provenance']==provenance; continue
        start=time.time(); print('KID:',name,flush=True)
        parts=[]
        for i,im in enumerate(mc.make_loader([str(p) for p in paths],64,6)):
            im=im.cuda(); parts.append(detector(im.permute(0,3,1,2).contiguous()).float())
        fake=torch.cat(parts); del parts
        full,values=scores(fake,real,real_kernel,indices)
        row={k:old['metrics'][k] for k in ['run','pcs','n_pcs','z_max','n_images','cfg_weight']}
        row.update(kid=float(values.mean()),kid_std=float(values.std(ddof=0)),kid_full=full,
                   kid_x1000=float(values.mean()*1000),kid_std_x1000=float(values.std(ddof=0)*1000),kid_full_x1000=full*1000,
                   fid=old['metrics']['fid'])
        assert np.isfinite(values).all() and np.isfinite(full)
        np.savez_compressed(WORK/'results'/f'{name}_subsets.npz',kid=values)
        core.atomic_json(dest,dict(metrics=row,provenance=provenance,protocol={
            'kernel':'(dot(x,y)/2048 + 1)^3','estimator':'unbiased MMD squared (within-set diagonals excluded)',
            'feature_detector':'same StyleGAN3 InceptionV3 as FID','feature_precision':'float32, kernel/reductions float64',
            'n_real':5000,'n_generated':5000,'subsets':SUBSETS,'subset_size':SUBSET_SIZE,'seed':SEED,
            'sampling':'uniform without replacement within each subset; same real/fake index draws for every method',
            'std_note':'Standard deviation across subset scores (ddof=0), not a confidence interval or seed-to-seed variation.',
            'full_note':'kid_full is the unbiased MMD using all 5000 real and all 5000 generated features without subset sampling.',
            'implementation_reference':'https://github.com/NVlabs/stylegan3/blob/main/metrics/kernel_inception_distance.py',
            'seed_pairing':'Image generation seeds differ between CFG-only and cubic; class counts match.'},
            env={'host':socket.gethostname(),'torch':torch.__version__,'seconds':time.time()-start}))
        print('DONE',name,json.dumps(row),f'seconds={time.time()-start:.1f}',flush=True)
        del fake

if __name__=='__main__': main()
