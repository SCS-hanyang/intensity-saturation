"""Frozen APG balanced-20k protocol; reuse the published APG selections exactly."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
WORKSPACE = Path('/path/to/workspace')
EDM = WORKSPACE / 'Linear_CFG/edm2'
OLD = WORKSPACE / 'z_max_sweep'
OUT = Path('/path/to/outputs/generated_50k_edm2-xxl/apg_rank_zmax_sweep_20k')
XXL = WORKSPACE / 'Linear_CFG/edm2-xxl'
for directory in [EDM, OLD]:
    sys.path.insert(0, str(directory))
ZS = [1, 1.5, 1.75, 2, 2.25, 2.5, 3]
COND = XXL / 'pretrained/edm2-img512-xxl-0939524-0.015.pkl'
UNCOND = XXL / 'pretrained/edm2-img512-xs-uncond-2147483-0.015.pkl'
REAL = OLD / 'evaluation_balanced20k/real_20k.pt'
DINO_REAL = OLD / 'evaluation_dinov2_20k/results/real20k_stats.npz'
DINO_CACHE = Path('~/.cache/dnnlib/torch_hub')

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)

def tasks():
    grid = [dict(run=f'apg_cubic_pcs0-{r-1}_z{str(float(z)).rstrip("0").rstrip(".").replace(".", "p")}',
                 n_pcs=r, pcs=f'0-{r-1}', z_max=z) for r in range(1, 6) for z in ZS]
    priority = [grid[-4], grid[6]]  # rank5/z2, rank1/z3
    return [dict(run='apg_only', n_pcs=0, pcs=None, z_max=None), *priority,
            *[t for t in grid if t not in priority]]

def rows():
    with (HERE / 'shared_manifest.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 20000
    assert Counter(int(r['class_idx']) for r in data) == Counter({c: 20 for c in range(1000)})
    assert len({r['noise_seed'] for r in data}) == 20000
    assert len({r['image'] for r in data}) == 20000
    return data

def prepare():
    source = OLD / 'results/cfg_cubic_pcs0-0_z1_selection.csv'
    original = list(csv.DictReader(source.open()))
    files = sorted((OLD / 'results').glob('cfg_cubic_*_selection.csv'))
    assert len(files) == 35
    for f in files:
        assert list(csv.DictReader(f.open())) == original, f
    manifest = HERE / 'shared_manifest.csv'
    if manifest.exists():
        assert manifest.read_bytes() == source.read_bytes()
    else:
        manifest.write_bytes(source.read_bytes())
    rows()
    import torch
    assets = HERE/'assets'; assets.mkdir(exist_ok=True)
    original_basis = XXL/'uncond_stats/basis_0-4.pt'
    payload = torch.load(original_basis,map_location='cpu',weights_only=False)
    for r in range(1,6):
        dest = assets/f'basis_0-{r-1}.pt'
        if not dest.exists():
            sliced = dict(payload, U=payload['U'][:,:r].clone(), eigenvalues=payload['eigenvalues'][:r].clone(), selected=list(range(r)), shrink_pcs=f'0-{r-1}')
            torch.save(sliced,dest)
    dependencies = [COND, UNCOND, REAL, DINO_REAL,
                    OLD / 'evaluation_balanced20k/official_fid_stats.npz',
                    DINO_CACHE / 'checkpoints/dinov2_vitl14_pretrain.pth']
    dependencies += [HERE / f'assets/basis_0-{r}.pt' for r in range(5)]
    dependencies += [EDM / n for n in ['generate_50k_variants.py', 'apg_guidance.py',
                                     'analyze_black_bg_real_edm2.py', 'metrics_common.py']]
    dependencies += [OLD / 'evaluate_10k.py', OLD / 'evaluate_kid.py', original_basis, EDM/'evaluate_hps_clipiqa.py', EDM/'training/encoders.py']
    dependencies += sorted(HERE.glob('*.py'))
    dependencies += [HERE/'run.sh']
    atomic_json(HERE / 'protocol.json', dict(
        tasks=tasks(), images_per_method=20000, total_images=720000,
        manifest_sha256=sha(manifest), source_selection=str(source),
        guidance=dict(kind='apg', weight=2., eta=0., radius=2.5, beta=-.75, momentum_per='eval'),
        sampler=dict(kind='Heun', steps=32, sigma_min=.002, sigma_max=80., rho=7., churn=0),
        active_steps=list(range(1,32)), output=str(OUT),
        dependencies={str(p): sha(p) for p in dependencies}))
    print('Verified all 35 APG selections; 36 APG methods x 20,000 images.', flush=True)

if __name__ == '__main__':
    prepare()
