import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORK=Path('/path/to/workspace')
PAPER=ROOT/'table2_code'
SOURCE=ROOT.parents[2]/'major/07_regulation_benchmark/source/paper_source_code'
INDEX=ROOT.parent.parent/'Supplementary_experiments/covariance_inconsistency/reference/dataset_index.json'
TRAIN=Path('/path/to/datasets/imagenet/train')
PY=WORK/'.venv/bin/python'
IQA=WORK/'.venv-iqa/bin/python'
STAGES=[50000,100000,200000]
D=16384
CASE='edm2-s__cfg__ours_real'
RUN=ROOT/'generated/paper-50k'/CASE
BASIS=ROOT/'statistics/basis_0-4.pt'
sys.path.insert(0,str(PAPER))
import regbench

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def protocol():return json.loads((ROOT/'protocol.json').read_text())

def check():
    p=protocol()
    for name,digest in p['code_sha256'].items():assert sha(ROOT/name)==digest, name
    for name,info in p['dependencies'].items():
        st=Path(name).stat()
        assert st.st_size==info['size'] and st.st_mtime_ns==info['mtime_ns'],name
    if 'data_signature' in p:
        original=ROOT/'reference/pre_optimization/protocol.json'
        assert sha(original)==p['data_signature'], 'Original scientific protocol changed'
        base=json.loads(original.read_text())
        for key,value in base.items():
            if key not in {'code_sha256','execution','revision_note'}:
                assert p[key]==value, 'Scientific protocol changed: '+key
        return p['data_signature']
    return sha(ROOT/'protocol.json')

def hw():
    import torch,socket
    assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
    return dict(host=socket.gethostname(),gpu=torch.cuda.get_device_name(0),uuid=str(torch.cuda.get_device_properties(0).uuid),
                visible=os.getenv('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,slurm_job=os.getenv('SLURM_JOB_ID'))

def blocks(n):
    start=0
    for end in STAGES:
        for a in range(start,min(end,n),256):yield a,min(a+256,end,n)
        start=end
        if end>=n:break

def cache_path(a,b):return ROOT/'statistics/cache'/f'{a:06d}_{b:06d}.npz'

def paths():
    import numpy as np
    rows=json.loads(INDEX.read_text())
    allpaths=[str(TRAIN/p) for r in rows for p in r['paths']]
    assert len(allpaths)==1281167
    ix=np.load(ROOT/'reference/selected_indices.npy')
    return [allpaths[i] for i in ix]
