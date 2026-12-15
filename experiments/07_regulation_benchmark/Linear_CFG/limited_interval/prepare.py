import json
from pathlib import Path
from experiment import HERE, ROOT, SPECS, name, schedule, atomic, digest, sha

def main():
    import sys
    import torch
    sys.path.insert(0,str(HERE.parent/'edm2'))
    from generate_50k_variants import CubicPCDamping
    sources=list(HERE.glob('*.py'))+list((HERE/'vendor/diffusion').glob('*.py'))
    sources += [HERE.parent/'edm2/generate_50k_variants.py',HERE.parents[1]/'generate_cfg_cubic.py',
                HERE.parent/'edm2/training/encoders.py']
    code={str(p):sha(p) for p in sources}
    for model,spec in SPECS.items():
        sched=schedule(model)
        cubic=CubicPCDamping(spec['basis'],2.,torch.device('cpu'),16384,
                torch.tensor(sched['sigmas'],dtype=torch.float64),sched['active_steps'])
        assert cubic.U.shape[1]==5
        assets=[Path(spec[k]) for k in ['cond','uncond','basis'] if k in spec]
        if 'model' in spec:
            assets += [p for p in Path(spec['model']).rglob('*') if p.is_file() and '.cache' not in p.parts]
        hashes={str(p):sha(p) for p in assets}
        for ours in [False,True]:
            identity=dict(model=model,name=name(model,ours),spec=spec,schedule=schedule(model),
                guidance_outside=1.,ours=ours,r=5 if ours else None,z_max=2. if ours else None,
                cubic=cubic.config() if ours else None,
                ours_normalization='renormalize over active steps; reference=last active entering sigma',
                ours_placement='state entering active step, once; no extra corrector damping',
                images=50000,classes=1000,images_per_class=50,resolution=512,format='RGB PNG',
                seed='CPU float32 torch.randn seed=index; class=index//50',
                ancestral_seed='CUDA per-image generator seed=1000000000+index, reused across steps',
                precision='EDM state float64/network float32; DiT state float32/network+VAE float16',
                dit_cfg_channels=3,code_sha256=code,asset_sha256=hashes,
                dit_provenance=json.loads((HERE/'vendor/provenance.json').read_text()))
            cfg=dict(identity=identity,config_hash=digest(identity))
            run=ROOT/name(model,ours); p=run/'config.json'
            if p.exists() and json.loads(p.read_text())!=cfg: raise RuntimeError(f'Existing config differs: {p}')
            atomic(p,cfg)
            print(run,flush=True)
    (ROOT/'queue').mkdir(exist_ok=True)

if __name__=='__main__': main()
