"""Evaluate all five conditions from raw samples on the identical 50-class cohort."""
from pathlib import Path
import json, time
import numpy as np
import torch
from cpc_equation import analytic_cfg_affines
HERE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/recompute_50classes.py').parent
ROOT=Path('/path/to/outputs/Covariance_ImageNetGenerated')
CACHE=HERE.parents[3]/'edm/ris_and_initial_noise_correlation/results/cfg_ris/cfg_ris_mask_prediction/operator_cache'
DEST=HERE/'data/raw_50classes'; DEST.mkdir(parents=True,exist_ok=True)
WEIGHTS=[1.,2.,2.5,3.,3.5]
torch.set_num_threads(4)
def load(path): return torch.load(path,map_location='cpu',weights_only=False,mmap=True)
def mean(path):
    v=load(path)
    if isinstance(v,dict): v=next(x for x in v.values() if isinstance(x,torch.Tensor))
    return v.reshape(-1).float()
classes=sorted(int(p.name.split('_')[1]) for p in ROOT.glob('class_*') if all((p/f'cfg_samples/cfg/w{w:g}/final.npy').exists() for w in WEIGHTS[1:]))
assert len(classes)==50
settings={'num_steps':32,'sigma_min':.002,'sigma_max':80.,'rho':7.}
assumed=[]
for c in classes:
    p=ROOT/f'class_{c}/cfg_samples/config.json'
    if p.exists():
        cfg=json.loads(p.read_text())
        assert all(cfg[k]==v for k,v in settings.items())
        assert cfg['seeds']['start']==0 and cfg['seeds']['n']==10000
    else: assumed.append(c)
assert assumed==[534,535,555]
(HERE/'data/cohort_manifest.json').write_text(json.dumps(dict(data_root=str(ROOT),classes=classes,weights=WEIGHTS,samples_per_class=10000,seeds=[0,9999],settings=settings,metadata_missing_classes=assumed,metadata_assumption='Same settings and seed range as existing 47 classes, explicitly confirmed by user'),indent=2))
# Reproduce float32 CPU noise independently for each seed, exactly as the generator.
noise=torch.empty((10000,12288),dtype=torch.float32)
for i in range(10000): noise[i]=torch.randn((3,64,64),generator=torch.Generator().manual_seed(i)).reshape(-1)
t=torch.arange(32,dtype=torch.float64)
schedule=torch.cat([(80.**(1/7)+t/31*(.002**(1/7)-80.**(1/7)))**7,torch.zeros(1,dtype=torch.float64)])
uc=None; started=time.time()
for c in classes:
    dest=DEST/f'class_{c:03d}.npz'
    if dest.exists(): continue
    root=ROOT/f'class_{c}'; payload=load(root/'covariance.pt')
    basis=payload[0][:,:30].float().contiguous(); lc=payload[1][:30].float().clamp_min(0).numpy().astype('float64'); del payload
    mu=mean(root/'mean.pt'); op=CACHE/f'class_{c:03d}.npz'
    if op.exists():
        a=np.load(op); np.testing.assert_allclose(lc,a['lambda_c'][:30],rtol=1e-6)
        lu=a['lambda_uc_projected'][:30]; delta=a['delta_pc'][:30]
    else:
        if uc is None: uc=load(ROOT/'uncond/covariance.pt')
        overlap=uc[0].float().T@basis
        lu=(uc[1].float().reshape(-1,1)*overlap.square()).sum(0).double().numpy()
        delta=(basis.T@(mu-mean(ROOT/'uncond/mean.pt'))).double().numpy()
    gain,shift=analytic_cfg_affines(lc,lu,np.array(WEIGHTS[1:])-1,80.,2048)
    initial=(noise*80.-mu)@basis
    pred_cfg=initial[None]*torch.from_numpy(gain).float()[:,None]+torch.from_numpy(shift).float()[:,None]*torch.from_numpy(delta).float()[None,None]
    # Same scalar Heun recurrence used by the original no-guidance figure.
    hg=torch.ones(30,dtype=torch.float64); lam=torch.from_numpy(lc)
    for i in range(32):
        s,n=schedule[i:i+2]; dt=n-s; d=s/(lam+s*s)*hg; nxt=hg+dt*d
        if i<31: nxt=hg+dt*.5*(d+n/(lam+n*n)*nxt)
        hg=nxt
    # Float64 projection for the no-guidance scalar Heun predictor (same formula).
    initial64=(noise.double()@basis.double())*80.-(mu.double()@basis.double())
    pred_base=initial64*hg
    errors=[]; energies=[]
    for wi,w in enumerate(WEIGHTS):
        a=np.load(root/f'cfg_samples/cfg/w{w:g}/final.npy',mmap_mode='r'); assert a.shape==(10000,3,64,64)
        sse=np.zeros(30); energy=np.zeros(30)
        for start in range(0,10000,500):
            end=min(start+500,10000); raw=torch.from_numpy(np.array(a[start:end],dtype=np.float32)).reshape(-1,12288)
            if wi==0:
                actual=(raw.double()-mu.double())@basis.double(); pred=pred_base[start:end]
            else:
                actual=(raw-mu)@basis; pred=pred_cfg[wi-1,start:end]
            sse+=(pred-actual).double().square().sum(0).numpy(); energy+=actual.double().square().sum(0).numpy()
        errors.append(sse); energies.append(energy)
    nrmse=np.sqrt(np.array(errors)/np.array(energies)); assert np.isfinite(nrmse).all()
    np.savez_compressed(dest,class_idx=c,n_samples=10000,weights=WEIGHTS,lambda_c=lc,lambda_uc_projected=lu,delta_pc=delta,equation_gain=gain,equation_shift=shift,squared_error=errors,target_energy=energies,nrmse=nrmse)
    print(f'class {c}: completed {len(list(DEST.glob("*.npz")))}/50; elapsed {time.time()-started:.1f}s',flush=True)
rows=[np.load(DEST/f'class_{c:03d}.npz') for c in classes]
common=dict(class_ids=classes,n_samples=np.full(50,10000),lambda_c=np.array([a['lambda_c'] for a in rows]))
np.savez_compressed(HERE/'data/no_guidance_inputs.npz',**common,squared_error=np.array([a['squared_error'][0] for a in rows]),target_energy=np.array([a['target_energy'][0] for a in rows]))
np.savez_compressed(HERE/'data/cfg_inputs.npz',**common,weights=WEIGHTS[1:],sigma_max=80.,lambda_uc_projected=np.array([a['lambda_uc_projected'] for a in rows]),delta_pc=np.array([a['delta_pc'] for a in rows]),equation_gain=np.array([a['equation_gain'] for a in rows]),equation_shift=np.array([a['equation_shift'] for a in rows]),squared_error_equation=np.array([a['squared_error'][1:] for a in rows]),target_energy=np.array([a['target_energy'][1:] for a in rows]),nrmse_equation=np.array([a['nrmse'][1:] for a in rows]))
print('Finished raw evaluation for identical 50-class cohort',flush=True)
