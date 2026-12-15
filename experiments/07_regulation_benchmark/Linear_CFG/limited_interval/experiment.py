"""Authorized 2026-09-24: paired limited-interval CFG / cubic PC damping."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

HERE = Path('/path/to/workspace/Linear_CFG/limited_interval/experiment.py').parent
LINEAR = HERE.parent
ROOT = Path('/path/to/outputs/generated_50k_limited_interval')
SPECS = {
    'edm2-s': dict(steps=32, weight=4., bounds=[.60, 5.], sampler='Heun, deterministic, no churn',
        cond=str(LINEAR/'edm2/pretrained/edm2-img512-s-2147483-0.070.pkl'),
        uncond=str(LINEAR/'edm2/pretrained/edm2-img512-s-uncond-2147483-0.070.pkl'),
        basis=str(LINEAR/'edm2/edm2-img512-s-uncond/basis_0-4.pt')),
    'edm2-xxl': dict(steps=32, weight=2., bounds=[.60, 5.], sampler='Heun, deterministic, no churn',
        cond=str(LINEAR/'edm2-xxl/pretrained/edm2-img512-xxl-0939524-0.015.pkl'),
        uncond=str(LINEAR/'edm2-xxl/pretrained/edm2-img512-xs-uncond-2147483-0.015.pkl'),
        basis=str(LINEAR/'edm2-xxl/uncond_stats/basis_0-4.pt')),
    'dit-xl2': dict(steps=250, weight=4., bounds=[.45, 1.23], sampler='official DiT iDDPM, LEARNED_RANGE, ancestral',
        model=str(LINEAR/'dit-xl2/pretrained/DiT-XL-2-512'),
        basis=str(LINEAR/'dit-xl2/uncond_stats/basis_0-4.pt')),
}

def name(model, ours=False):
    return model + '-limited_interval' + ('_with_ours' if ours else '')

def digest(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def atomic(p,d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.pending-')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(d,f,indent=2,sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def image_rel(i):
    return f'images/class{i//50:04d}/img{i:08d}.png'

def schedule(model):
    import numpy as np
    if model.startswith('edm2'):
        sigmas=(80**(1/7)+np.arange(32)/31*(.002**(1/7)-80**(1/7)))**7
        timesteps=None
    else:
        import sys
        sys.path.insert(0,str(HERE/'vendor'))
        from diffusion import create_diffusion
        diffusion=create_diffusion('250')
        sigmas=np.sqrt((1-diffusion.alphas_cumprod)/diffusion.alphas_cumprod)[::-1]
        timesteps=list(reversed(diffusion.timestep_map))
    lo,hi=SPECS[model]['bounds']
    start=int(np.abs(sigmas-hi).argmin()); stop=int(np.abs(sigmas-lo).argmin())
    assert 0<start<stop<len(sigmas)
    return dict(sigmas=sigmas.tolist(),timesteps=timesteps,active_steps=list(range(start,stop)),
                sigma_hi=float(sigmas[start]),sigma_lo=float(sigmas[stop]),
                boundary_policy='nearest actual schedule boundary; entering indices start <= i < stop')
