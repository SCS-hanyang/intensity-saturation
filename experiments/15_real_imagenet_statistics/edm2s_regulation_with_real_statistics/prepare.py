import json
from pathlib import Path
import numpy as np
import experiment as e

def main():
    if (e.ROOT/'protocol.json').exists():
        e.check();print('Existing immutable protocol validated.');return
    rows=json.loads(e.INDEX.read_text());total=sum(len(r['paths']) for r in rows);assert total==1281167
    ix=np.random.default_rng(20261109).permutation(total)[:200000]
    np.save(e.ROOT/'reference/selected_indices.npy',ix)
    classes=np.repeat(np.arange(1000),[len(r['paths']) for r in rows])[ix]
    e.atomic(e.ROOT/'reference/class_counts.json',{str(n):np.bincount(classes[:n],minlength=1000).tolist() for n in e.STAGES})
    cache=Path('~/.cache/dnnlib')
    vae=cache/'diffusers/models--stabilityai--sd-vae-ft-mse/snapshots/31f26fdeee1355a5c34592e401dd41e45d25a493'
    model=e.WORK/'Linear_CFG/edm2/pretrained'
    cfg=dict(models={'edm2-s':dict(basis=str(e.BASIS),real_features='/path/to/outputs/generated_50k/_reference/real_inception_50k.pt',
             cond=str(model/'edm2-img512-s-2147483-0.070.pkl'),uncond=str(model/'edm2-img512-s-uncond-2147483-0.070.pkl'),vae=str(vae))},
        evaluation=dict(inception=str(next((cache/'downloads').glob('*inception-2015-12-05.pkl'))),
            dino_checkpoint=str(cache/'torch_hub/checkpoints/dinov2_vitl14_pretrain.pth'),
            reference_stats=str(next((cache/'downloads').glob('*img512.pkl'))),
            hps_checkpoint=str(e.WORK/'.cache/huggingface/hub/models--xswu--HPSv2/snapshots/697403c78157020a1ae59d23f111aa58ced35b0a/HPS_v2.1_compressed.pt')))
    e.atomic(e.ROOT/'assets.json',cfg)
    old=json.loads(json.dumps(cfg));old['models']['edm2-s']['basis']=str(e.PAPER/'assets/bases/edm2-s.pt')
    e.atomic(e.ROOT/'assets_paper.json',old)
    from regbench.generate import asset_hashes
    from regbench.config import get_case
    verified=asset_hashes(get_case('edm2-s__cfg__ours'),old['models']['edm2-s'])
    expected=json.loads((e.PAPER/'assets/checkpoint_hashes.json').read_text())
    for key,name in [('inception','inception-2015-12-05.pkl'),('dino_checkpoint','dinov2_vitl14_pretrain.pth'),
                     ('reference_stats','img512.pkl'),('hps_checkpoint','HPS_v2.1_compressed.pt')]:
        assert e.sha(cfg['evaluation'][key])==expected[name][''],key
    real=Path(cfg['models']['edm2-s']['real_features'])
    assert e.sha(real)==json.loads((e.PAPER/'assets/references/provenance.json').read_text())['edm2-s']['original_file_sha256']
    dependencies=[e.INDEX,e.ROOT/'reference/selected_indices.npy',e.ROOT/'assets.json',e.ROOT/'assets_paper.json',real,
                 *map(Path,cfg['evaluation'].values()),model/'edm2-img512-s-2147483-0.070.pkl',model/'edm2-img512-s-uncond-2147483-0.070.pkl',
                 vae/'config.json',vae/'diffusion_pytorch_model.safetensors']
    code=list((e.ROOT/'code').glob('*.py'))+list((e.PAPER/'regbench').rglob('*.py'))+[e.PAPER/'configs/cases.json']
    protocol=dict(experiment='Actual ImageNet latent moments with adaptive calibration N; Table 2 CFG+ours EDM2-S',
        date='2026-11-09',sample_sizes=e.STAGES,selection_seed=20261109,dataset_images=total,selection='Uniform without replacement; nested prefixes',
        stopping_rule=dict(metric='individual_cosine',threshold=.99,require_previous_stage=True,require_disjoint_halves=True,
                           user_confirmed=True,earliest_acceptance=100000,maximum_n=200000),
        representation='EDM2 normalized final latent, 4x64x64; RGB center-crop-dhariwal 512; official sd-vae-ft-mse encoder',
        statistics='Empirical mixture of VAE posteriors, mu=E[m], covariance=E[mmT]-mu muT+diag(E[v]), denominator N',
        arithmetic='VAE and covariance products FP32, TF32 off; accumulated moments and eigensolver FP64',
        generation_case=get_case(e.CASE),generation_batch=32,generation_shards=3,evaluation_batch=32,
        metrics=['eca10','hsv_saturation','precision','hpsv2_1','fd_dinov2','recall','fid'],
        code_sha256={str(p.relative_to(e.ROOT)):e.sha(p) for p in code},
        dependencies={str(p):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=e.sha(p)) for p in dependencies},
        verified_generation_assets=verified)
    e.atomic(e.ROOT/'protocol.json',protocol)
    differences=[]
    for f in e.SOURCE.rglob('*'):
        if f.is_file() and '__pycache__' not in f.parts:
            dest=e.PAPER/f.relative_to(e.SOURCE)
            if dest.exists() and e.sha(f)!=e.sha(dest):differences.append(str(f.relative_to(e.SOURCE)))
    assert sorted(differences)==['configs/cases.json','regbench/generate.py'],differences
    e.atomic(e.ROOT/'reference/table2_source_audit.json',dict(source=str(e.SOURCE),local_copy=str(e.PAPER),modified_files=differences,
        note='Sampling kernels, correction, schedules, VAE, detector and metric formulas are byte-identical. Changes only register the explicit real-statistics case and verify its accepted basis hash.'))
    print('Prepared protocol, verified all model/evaluation assets, source audit and 200k random index list.',flush=True)

if __name__=='__main__':main()
