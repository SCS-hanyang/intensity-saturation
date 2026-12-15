"""Pilot-selected guidance; paired disjoint pilot and production manifests."""
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=Path('/path/to/workspace')
EDM=WORK/'Linear_CFG/edm2'
OUT=Path('/path/to/outputs/generated_50k/rescale_epcfg')
sys.path.insert(0,str(EDM))
COND=EDM/'pretrained/edm2-img512-s-2147483-0.070.pkl'
UNCOND=EDM/'pretrained/edm2-img512-s-uncond-2147483-0.070.pkl'
BASIS=EDM/'edm2-img512-s-uncond/basis_0-4.pt'

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def immutable_json(path,value):
    path=Path(path)
    if path.exists(): assert json.loads(path.read_text())==value,f'Frozen value changed: {path}'
    else: atomic_json(path,value)

def pilots():
    return [dict(run='pilot_cfg_w4',kind='cfg',weight=4.,phi=0.,n_pcs=0,z_max=None),
            dict(run='pilot_rescale_phi0p5',kind='rescale',weight=4.,phi=.5,n_pcs=0,z_max=None),
            dict(run='pilot_rescale_phi0p7',kind='rescale',weight=4.,phi=.7,n_pcs=0,z_max=None),
            dict(run='pilot_epcfg_p45_p55',kind='epcfg',weight=4.,low=45.,high=55.,n_pcs=0,z_max=None)]

def finals():
    selection=json.loads((HERE/'selection.json').read_text())
    assert selection['criterion']=='fd_dinov2' and selection['phi'] in [.5,.7]
    phi=selection['phi'];s=str(phi).replace('.','p')
    return [dict(run=f'rescale_phi{s}',kind='rescale',weight=4.,phi=phi,n_pcs=0,z_max=None),
            dict(run=f'rescale_phi{s}_ours_r5_z2p5',kind='rescale',weight=4.,phi=phi,n_pcs=5,z_max=2.5),
            dict(run='epcfg_p45_p55',kind='epcfg',weight=4.,low=45.,high=55.,n_pcs=0,z_max=None),
            dict(run='epcfg_p45_p55_ours_r5_z2p5',kind='epcfg',weight=4.,low=45.,high=55.,n_pcs=5,z_max=2.5)]

def tasks(stage): return pilots() if stage=='pilot' else finals()
def manifest(stage): return HERE/f'manifest_{stage}.csv'
def run_dir(stage,task): return OUT/stage/task['run']

def rows(stage):
    values=list(csv.DictReader(manifest(stage).open()))
    per=5 if stage=='pilot' else 50
    assert len(values)==1000*per
    assert Counter(int(r['class_idx']) for r in values)==Counter({i:per for i in range(1000)})
    for i,r in enumerate(values):
        assert int(r['index'])==i and int(r['class_idx'])==i//per
        assert int(r['noise_seed'])==i+(1000000 if stage=='pilot' else 0)
        assert r['image']==f'images/class{i//per:04d}/img{i:08d}.png'
    return values

def batches_for_shard(values,shard,n_shards):
    # Preserve original 32-image batches across every method and FDG.
    return [values[i:i+32] for i in range(0,len(values),32) if (i//32)%n_shards==shard]

def check_protocol():
    p=json.loads((HERE/'protocol.json').read_text())
    assert p['pilots']==pilots()
    for path,expected in p['dependencies'].items(): assert sha(path)==expected,f'Dependency changed: {path}'
    return p
