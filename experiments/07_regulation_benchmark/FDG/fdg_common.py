"""Frozen paired EDM2-S FDG 50k experiment."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
WORK = Path('/path/to/workspace')
EDM = WORK/'Linear_CFG/edm2'
OUT = Path('/path/to/outputs/generated_50k/fdg')
COND = EDM/'pretrained/edm2-img512-s-2147483-0.070.pkl'
UNCOND = EDM/'pretrained/edm2-img512-s-uncond-2147483-0.070.pkl'
REAL = WORK/'Linear_CFG/cfgpp_experiment/assets/real_a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64.pt'
DINO_CACHE = Path('~/.cache/dnnlib/torch_hub')
for directory in [EDM, HERE/'deps']:
    sys.path.insert(0, str(directory))

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)

def tasks():
    return [dict(run='fdg_low1_high3', low=1., high=3., n_pcs=0, pcs=None, z_max=None),
            dict(run='fdg_low1_high4', low=1., high=4., n_pcs=0, pcs=None, z_max=None),
            dict(run='fdg_low1_high4_ours_r5_z2p5', low=1., high=4., n_pcs=5, pcs='0-4', z_max=2.5)]

def rows():
    data = list(csv.DictReader((HERE/'shared_manifest.csv').open()))
    assert len(data) == 50000
    assert Counter(int(r['class_idx']) for r in data) == Counter({i:50 for i in range(1000)})
    for i, r in enumerate(data):
        assert (int(r['index']), int(r['noise_seed']), int(r['class_idx'])) == (i,i,i//50)
        assert r['image'] == f'images/class{i//50:04d}/img{i:08d}.png'
    return data

def check_protocol():
    protocol = json.loads((HERE/'protocol.json').read_text())
    assert protocol['tasks'] == tasks()
    for name, expected in protocol['dependencies'].items():
        assert sha(name) == expected, f'Dependency changed: {name}'
    rows()
    return protocol
