"""EDM2-S remaining rank/zmax sweeps, isolated from historical experiments."""
import csv
import hashlib
import json
import os
import sys
import signal
from contextlib import contextmanager
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ['interval', 'fdg', 'epcfg', 'rescale']
METHOD = os.environ.get('SWEEP_METHOD', 'interval')
assert METHOD in METHODS
HERE = ROOT / METHOD
WORKSPACE = Path('/path/to/workspace')
EDM = WORKSPACE / 'Linear_CFG/edm2'
OLD = WORKSPACE / 'z_max_sweep'
BENCHMARK = ROOT.parents[2] / '07_regulation_benchmark/source'
IMAGE_ROOT = Path('/path/to/outputs/edm2s_remaining_rank_zmax_20k_v2')
OUT = IMAGE_ROOT / METHOD
COND = EDM / 'pretrained/edm2-img512-s-2147483-0.070.pkl'
UNCOND = EDM / 'pretrained/edm2-img512-s-uncond-2147483-0.070.pkl'
REAL = OLD / 'evaluation_balanced20k/real_20k.pt'
DINO_REAL = OLD / 'evaluation_dinov2_20k/results/real20k_stats.npz'
DINO_CACHE = Path('~/.cache/dnnlib/torch_hub')
ZS = [1, 1.5, 1.75, 2, 2.25, 2.5, 3]
STOP_REQUESTED = False

def _stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True

def install_signals():
    signal.signal(signal.SIGUSR1, _stop)
    signal.signal(signal.SIGTERM, _stop)

def stopping():
    return STOP_REQUESTED or (ROOT/'PAUSE').exists()

def checkpoint_boundary():
    if stopping():
        print('PAUSED at durable checkpoint; resume using workflow.py.', flush=True)
        raise SystemExit(75)

@contextmanager
def run_lock(run):
    lock=Path(run)/'.active_lock'
    lock.mkdir()  # atomic across both nodes; never break an existing live lock
    atomic_json(lock/'owner.json', dict(job=os.getenv('SLURM_ARRAY_JOB_ID') or os.getenv('SLURM_JOB_ID'),pid=os.getpid()))
    try: yield
    finally:
        (lock/'owner.json').unlink();lock.rmdir()
for directory in [EDM, OLD, BENCHMARK/'FDG', BENCHMARK/'FDG/deps']:
    sys.path.append(str(directory))

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n'); tmp.replace(path)

def tasks(method=None):
    method = method or METHOD
    grid = [dict(run=f'{method}_r{r}_z{str(z).replace(".","p")}', n_pcs=r,
                 pcs=f'0-{r-1}', z_max=z) for r in range(1,6) for z in ZS]
    return [dict(run=f'{method}_only', n_pcs=0, pcs=None, z_max=None), *grid]

def rows():
    data = list(csv.DictReader((ROOT/'shared_manifest.csv').open()))
    assert len(data) == 20000
    assert Counter(int(r['class_idx']) for r in data) == Counter({i:20 for i in range(1000)})
    assert len({r['noise_seed'] for r in data}) == 20000
    assert len({r['image'] for r in data}) == 20000
    for r in data:
        assert r['image'] == f"images/class{int(r['class_idx']):04d}/img{int(r['index']):08d}.png"
    return data

def settings(method=None):
    method = method or METHOD
    return dict(interval=dict(weight=4., sigma_low=.6, sigma_high=5., active_steps=list(range(13,20))),
                fdg=dict(low=1., high=4.), epcfg=dict(weight=4., low=45., high=55.),
                rescale=dict(weight=4., phi=.5))[method]

def selection(method=None):
    data=json.loads((ROOT/'selection.json').read_text())
    assert data['protocol_sha256']==sha(ROOT/'protocol.json')
    selected=data['methods'][method or METHOD]
    assert sha(selected['reference_file'])==selected['reference_sha256']
    return selected

def check_protocol():
    data = json.loads((ROOT/'protocol.json').read_text())
    assert sha(ROOT/'shared_manifest.csv') == data['manifest_sha256']
    for p, expected in data['dependencies'].items():
        assert sha(p) == expected, f'Changed dependency: {p}'
    return data
