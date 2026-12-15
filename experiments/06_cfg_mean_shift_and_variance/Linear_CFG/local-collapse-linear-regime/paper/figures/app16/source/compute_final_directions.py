"""Final variance and mean-shift direction checks on the matched 50 classes."""
from pathlib import Path
import json,time
import numpy as np
import torch
HERE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/compute_final_directions.py').parent
ROOT=Path('/path/to/outputs/Covariance_ImageNetGenerated')
OUT=HERE/'data/final_directions'; OUT.mkdir(parents=True,exist_ok=True)
manifest=json.loads((HERE/'data/cohort_manifest.json').read_text())
classes=manifest['classes']; weights=np.array([1.,2.,2.5,3.,3.5]); assert len(classes)==50
torch.set_num_threads(4)
def load(p): return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def mean(p):
    a=load(p)
    if isinstance(a,dict): a=next(v for v in a.values() if isinstance(v,torch.Tensor))
    return a.reshape(-1).float()
def normalize(u): return u/torch.linalg.vector_norm(u,dim=0).clamp_min(torch.finfo(u.dtype).eps)[None,:]
uc=load(ROOT/'uncond/covariance.pt'); uuc=normalize(uc[0].float()); suc=uc[1].float().clamp_min(0); muc=mean(ROOT/'uncond/mean.pt')
started=time.time()
for c in classes:
    dest=OUT/f'class_{c:03d}.npz'
    if dest.exists(): continue
    root=ROOT/f'class_{c}'; cov=load(root/'covariance.pt'); u=normalize(cov[0][:,:5].float().contiguous()); lc=cov[1][:5].float().double().numpy(); del cov
    overlap=uuc.T@u; lu=(suc[:,None]*overlap.square()).sum(0).double().numpy()
    delta=(u.T@(mean(root/'mean.pt')-muc)).double().numpy()
    logh=np.log(lu+80.**2)-np.log(lc+80.**2)+np.log(lc)-np.log(lu)
    means=[]; variances=[]; sums=[]; sumsquares=[]
    for w in weights:
        a=np.load(root/f'cfg_samples/cfg/w{w:g}/final.npy',mmap_mode='r'); assert a.shape==(10000,3,64,64)
        total=np.zeros(5); total2=np.zeros(5)
        for start in range(0,len(a),500):
            raw=torch.from_numpy(np.array(a[start:start+500],dtype=np.float32)).reshape(-1,12288)
            proj=(raw@u).double().numpy(); total+=proj.sum(0); total2+=(proj**2).sum(0)
        m=total/len(a); v=(total2-len(a)*m*m)/(len(a)-1)
        assert np.isfinite(m).all() and (v>0).all()
        means.append(m); variances.append(v); sums.append(total); sumsquares.append(total2)
    np.savez_compressed(dest,class_id=c,weights=weights,n_samples=10000,lambda_c=lc,lambda_uc_projected=lu,delta_pc=delta,log_h=logh,h=np.exp(logh),empirical_mean=means,empirical_variance=variances,projection_sum=sums,projection_sum_squares=sumsquares)
    print(f'class {c}: {len(list(OUT.glob("class_*.npz")))}/50; {time.time()-started:.1f}s',flush=True)
rows=[np.load(OUT/f'class_{c:03d}.npz') for c in classes]
np.savez_compressed(HERE/'data/final_directions_top5.npz',class_ids=classes,weights=weights,n_samples=10000,**{k:np.array([a[k] for a in rows]) for k in ['lambda_c','lambda_uc_projected','delta_pc','log_h','h','empirical_mean','empirical_variance','projection_sum','projection_sum_squares']})
print('Completed final direction inputs',flush=True)
