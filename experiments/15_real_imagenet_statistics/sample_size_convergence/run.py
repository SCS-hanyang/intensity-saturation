"""Sample-size PCA on archived raw EDM outputs; never generates images."""
import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh
import torch

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
COV = PARENT.parent / 'Supplementary_experiments/covariance_inconsistency'
HELD = PARENT.parent / 'Supplementary_experiments/est_eval_independence'
GEN = Path('/path/to/outputs/Covariance_ImageNetGenerated')
SIZES = [25, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
CLASSES = json.loads((PARENT/'manifest.json').read_text())['classes']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8*1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def fit(x, seed):
    """ARPACK solves the full pixel covariance via GPU matrix-vector products."""
    n, d = x.shape
    # Float64 accumulation for mean; float32 matvec, TF32 off.
    mu = x.double().mean(0).float()
    y = x-mu
    def mv(v):
        v = torch.as_tensor(np.array(v, dtype=np.float32), device=x.device)
        return (y.T@(y@v)/n).cpu().numpy()
    op = LinearOperator((d,d), matvec=mv, dtype=np.float32)
    val, u = eigsh(op, k=6, which='LA', tol=2e-7, ncv=32,
                   v0=np.random.default_rng(seed).normal(size=d).astype(np.float32), maxiter=3000)
    ix = np.argsort(val)[::-1]
    val, u = val[ix].astype(np.float64), u[:,ix].astype(np.float64)
    u /= np.linalg.norm(u, axis=0)
    residual = np.linalg.norm(mv(u)-u*val, axis=0)/val
    orth = np.max(np.abs(u.T@u-np.eye(6)))
    assert residual.max()<3e-5, residual
    assert orth<3e-5, orth
    return mu.double().cpu().numpy(), val, u, float(residual.max()), float(orth)


def metrics(mu, val, u, ref):
    v = ref['u'][:,:5]
    w = u[:,:5]
    cross = v.T@w
    pc = np.clip(np.linalg.svd(np.linalg.qr(v)[0].T@np.linalg.qr(w)[0],compute_uv=False),0,1)
    rows, cols = linear_sum_assignment(-np.abs(cross))
    assert np.array_equal(rows, np.arange(5))
    a = v.T@ref['mu']
    b = v.T@mu
    own = w.T@mu
    den = np.linalg.norm(a)
    out = dict(overlap=float(np.mean(pc**2)), max_angle_deg=float(np.degrees(np.arccos(pc[-1]))),
               cosine_mean=float(np.abs(cross.diagonal()).mean()),
               cosine_min=float(np.abs(cross.diagonal()).min()),
               matched_cosine_mean=float(np.abs(cross[rows,cols]).mean()),
               mean_fixed_signed_rel=float(np.linalg.norm(b-a)/den),
               mean_fixed_magnitude_rel=float(np.linalg.norm(np.abs(b)-np.abs(a))/den),
               mean_own_magnitude_rel=float(np.linalg.norm(np.abs(own)-np.abs(a))/den),
               mean_matched_magnitude_rel=float(np.linalg.norm(np.abs(own[cols])-np.abs(a))/den),
               mean_projected_norm_ratio=float(np.linalg.norm(b)/den),
               eigenvalue_rel=float(np.linalg.norm(val[:5]-ref['lam'][:5])/np.linalg.norm(ref['lam'][:5])))
    for i in range(5):
        out.update({f'cosine_{i+1}':float(abs(cross[i,i])),
                    f'matched_cosine_{i+1}':float(abs(cross[i,cols[i]])),
                    f'matched_rank_{i+1}':int(cols[i]+1),
                    f'mean_ref_{i+1}':float(a[i]), f'mean_fixed_{i+1}':float(b[i]),
                    f'mean_own_magnitude_{i+1}':float(abs(own[i])),
                    f'mean_fixed_error_sd_{i+1}':float((b[i]-a[i])/np.sqrt(ref['lam'][i]))})
    return out


def theory(ref):
    lam = ref['lam']
    a = ref['u'][:,:5].T@ref['mu']
    all_a = []
    for i in range(5):
        others = np.delete(lam, i)
        all_a.append(float(np.sum(lam[i]*others/(lam[i]-others)**2)))
    sub = float(sum(np.sum(lam[i]*lam[5:]/(lam[i]-lam[5:])**2) for i in range(5))/5)
    coeff = float(lam[:5].sum()/np.sum(a*a))
    return dict(mean_coefficients=a.tolist(),eigenvector_sin2_constants=all_a,
                overlap_loss_constant=sub, mean_relative_mse_constant=coeff,
                n_mean_rms_10pct=coeff/.1**2,n_mean_rms_5pct=coeff/.05**2,
                n_overlap_095=sub/.05,n_overlap_099=sub/.01,
                n_each_cosine_095=[v/(1-.95**2) for v in all_a],
                n_each_cosine_099=[v/(1-.99**2) for v in all_a],
                n_each_mean_rms_10pct=(lam[:5]/np.maximum(a*a,1e-300)/.1**2).tolist())


def run(c, repeats):
    out = ROOT/'results'/f'class_{c:03d}'
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        print(f'class {c} already complete',flush=True)
        return
    start = time.time()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    zpath = COV/'results'/f'class_{c:03d}'/'statistics.npz'
    z = np.load(zpath)
    realpath = PARENT/'results'/f'class_{c:03d}'/'real_basis.npz'
    rb = np.load(realpath)
    refs = {s:dict(mu=z[s+'_mean'],u=z[s+'_vectors'],lam=(rb['eigenvalues'] if s=='real' else z[s+'_values']))
            for s in ('generated','real')}
    for ref in refs.values():
        ref['u'] = ref['u']/np.linalg.norm(ref['u'],axis=0)
    baseline = metrics(refs['generated']['mu'],refs['generated']['lam'],refs['generated']['u'],refs['real'])
    save(out/'reference.json', dict(class_id=c,n_real=int(z['real_n']),generated_vs_real=baseline,
                                  theory={s:theory(ref) for s,ref in refs.items()}))
    records=[]
    provenance=[]
    checks=[]
    for panel,path in [('archive',GEN/f'class_{c}/cfg_samples/cfg/w1/final.npy'),
                       ('heldout',HELD/'results'/f'class_{c:03d}'/'final.npy')]:
        arr=np.load(path,mmap_mode='r')
        assert arr.shape==(10000,3,64,64) and arr.dtype==np.float16
        raw=torch.from_numpy(np.array(arr,dtype=np.float32).reshape(10000,-1)).to(device)
        assert bool(torch.isfinite(raw).all())
        provenance.append(dict(panel=panel,path=str(path),sha256=sha(path),shape=list(arr.shape),dtype=str(arr.dtype)))
        for rep in range(repeats):
            seed=20261109+c*1009+rep*100003+(10000019 if panel=='heldout' else 0)
            perm=np.random.default_rng(seed).permutation(len(arr))
            for n in SIZES:
                # n=10000 is the same set in every repetition; do not pseudoreplicate.
                if n==10000 and rep>0:continue
                indices=perm[:n]
                x=raw[torch.as_tensor(indices,device=device)]
                mu,val,u,res,orth=fit(x,seed+n)
                # An independent float64 Gram eigendecomposition on 100 images.
                if rep==0 and n==100:
                    y=x.cpu().numpy().astype(np.float64)
                    m=y.mean(0);y-=m
                    ev,ew=np.linalg.eigh(y@y.T/n)
                    ve=ev[-6:][::-1]
                    ue=y.T@ew[:,-6:][:,::-1]/np.sqrt(n*ve)
                    cos=np.abs(np.sum(ue*u,axis=0))
                    assert cos.min()>1-1e-6,cos
                    assert np.max(np.abs(ve-val)/ve)<1e-5
                    checks.append(dict(panel=panel,cpu64_cosine_min=float(cos.min()),
                                       cpu64_eigenvalue_relative_error_max=float(np.max(np.abs(ve-val)/ve))))
                if n==10000:
                    np.savez(out/f'{panel}_full_basis.npz',mean=mu,eigenvalues=val,vectors=u)
                for target,ref in refs.items():
                    records.append(dict(class_id=c,panel=panel,rep=rep,permutation_seed=seed,n=n,target=target,
                                        eigen_residual=res,orth_error=orth,**metrics(mu,val,u,ref)))
                print(json.dumps(dict(c=c,panel=panel,rep=rep,n=n,seconds=round(time.time()-start,1))),flush=True)
        del raw
    save(out/'measurements.json',records)
    save(out/'complete.json',dict(class_id=c,repeats=repeats,seconds=time.time()-start,
          host=socket.gethostname(),device=device,gpu=torch.cuda.get_device_name() if device=='cuda' else None,
          numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
          inputs=provenance,statistics_sha256=sha(zpath),real_basis_sha256=sha(realpath),
          code_sha256=sha(Path(__file__)),checks=checks,
          eigen_residual_max=max(r['eigen_residual'] for r in records)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--class-index',type=int,default=int(os.environ.get('SLURM_ARRAY_TASK_ID',0)))
    p.add_argument('--repeats',type=int,default=5)
    args=p.parse_args()
    run(CLASSES[args.class_index],args.repeats)
