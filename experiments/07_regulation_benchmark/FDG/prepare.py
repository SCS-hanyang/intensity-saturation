"""Freeze local dependencies and settings before submission (no GPU needed)."""
import json
import fdg_common as c
import dnnlib
import metrics_common as mc
from pathlib import Path

def main():
    c.rows()
    files=[c.COND,c.UNCOND,c.REAL,c.EDM/'edm2-img512-s-uncond/basis_0-4.pt',
           c.DINO_CACHE/'checkpoints/dinov2_vitl14_pretrain.pth',c.HERE/'shared_manifest.csv']
    files+=list(c.HERE.glob('*.py'))+[c.HERE/'run.sh']+list((c.HERE/'deps').rglob('*.py'))
    files += [c.EDM/name for name in ['generate_50k_variants.py','apg_guidance.py',
              'analyze_black_bg_real_edm2.py','metrics_common.py',
              'evaluate_hps_clipiqa.py','training/encoders.py']]
    files += [c.WORK/'Linear_CFG/cfgpp_experiment/common.py',c.WORK/'Linear_CFG/cfgpp_experiment/metric_ops.py']
    for url in [mc.INCEPTION_URL,mc.IMG512_REF_URL]:
        with dnnlib.util.open_url(url,verbose=False) as f: files.append(Path(f.name))
    vae=Path(dnnlib.make_cache_dir_path('diffusers'))/'models--stabilityai--sd-vae-ft-mse/snapshots/31f26fdeee1355a5c34592e401dd41e45d25a493'
    files += [vae/'config.json',vae/'diffusion_pytorch_model.safetensors']
    # HPS and OpenCLIP pretrained weights are already cached; freeze their content.
    hub=c.WORK/'.cache/huggingface/hub'
    for pattern in ['models--xswu--HPSv2/snapshots/*/HPS_v2.1_compressed.pt',
                    'models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/*/open_clip_pytorch_model.bin']:
        matches=list(hub.glob(pattern)); assert matches, pattern
        files.extend(matches)
    protocol=dict(tasks=c.tasks(),images_per_method=50000,total_images=150000,
                  sampler=dict(kind='Heun',steps=32,sigma_min=.002,sigma_max=80.,rho=7.,churn=0),
                  active_steps=list(range(1,32)),initial_noise_unchanged=True,
                  guidance=dict(space='x0 latent',pyramid_levels=2,kornia='0.8.1',parallel_weights=[1.,1.]),
                  generation_batch=32,decode_batch=16,output=str(c.OUT),
                  metrics=dict(fid='EDM2 official img512 reference',fd_dinov2='EDM2 official img512 reference, ViT-L/14',
                    precision_recall='Inception 2048-d, real balanced 50k, k=3',
                    eca10='mean(max(f_white+f_black-0.10,0)); RGB>=249 or RGB<=6',
                    hpsv2_1='raw cosine, a photo of a {class_name}, torchvision ImageNet categories'),
                  dependencies={str(p):c.sha(p) for p in sorted(set(files))})
    dest=c.HERE/'protocol.json'
    if dest.exists(): assert json.loads(dest.read_text())==protocol, 'Existing protocol differs; do not mutate a queued experiment'
    else: c.atomic_json(dest,protocol)
    for task in c.tasks(): c.atomic_json(c.HERE/'settings'/f'{task["run"]}.json',task)
    print('Frozen',len(files),'dependencies; 3 x paired 50k settings')

if __name__=='__main__':main()
