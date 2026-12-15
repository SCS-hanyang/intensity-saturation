"""Atomic batch-sharded generation, immutable pilot selection and paired noise."""
import argparse
import fcntl
import json
import os
import socket
import time
from pathlib import Path
import experiment as c
import torch
from PIL import Image
from guidance import Guidance
import generate_50k_variants as gen
import analyze_black_bg_real_edm2 as base

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','full'],required=True)
    p.add_argument('--task',type=int,required=True);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    c.check_protocol();task=c.tasks(a.stage)[a.task];values=c.rows(a.stage)
    nshards=1 if a.stage=='pilot' else 3
    assert 0<=a.shard<nshards
    run=c.run_dir(a.stage,task);run.mkdir(parents=True,exist_ok=True)
    lock=(run/f'generation_shard{a.shard}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    batches=c.batches_for_shard(values,a.shard,nshards)
    assigned=[r for b in batches for r in b]
    identity=dict(task=task,stage=a.stage,n_shards=nshards,protocol_sha256=c.sha(c.HERE/'protocol.json'),
                  manifest_sha256=c.sha(c.manifest(a.stage)),batch=32,decode_batch=16,
                  selection_sha256=c.sha(c.HERE/'selection.json') if a.stage=='full' else None)
    with (run/'config.lock').open('w') as cfglock:
        fcntl.flock(cfglock,fcntl.LOCK_EX)
        if (run/'config.json').exists(): assert json.loads((run/'config.json').read_text())['identity']==identity
        else:
            assert not list(run.glob('images/*/*.png'))
            c.atomic_json(run/'config.json',dict(identity=identity,config_hash=c.digest(identity)))
        for name in ['manifest.csv','manifest_50k.csv']:
            dest=run/name
            if dest.exists(): assert c.sha(dest)==identity['manifest_sha256']
            else:
                temp=dest.with_suffix(f'.{os.getpid()}.tmp');temp.write_bytes(c.manifest(a.stage).read_bytes());temp.replace(dest)
    pending=[b for b in batches if any(not (run/r['image']).is_file() for r in b)]
    if a.smoke: pending=pending[:2]
    if not pending:
        if all((run/r['image']).is_file() for r in assigned):
            dest=run/f'shard{a.shard}.json'
            record=json.loads(dest.read_text()) if dest.exists() else {}
            record.update(identity_sha256=c.digest(identity),complete=True,assigned=len(assigned))
            c.atomic_json(dest,record)
        print('No missing batches',task['run'],a.shard,flush=True);return
    dev=torch.device('cuda')
    cond=base.load_edm2_model(str(c.COND),dev,name='cond');uncond=base.load_edm2_model(str(c.UNCOND),dev,name='uncond')
    schedule=base.build_sigma_schedule(32,.002,80.,7.,device=dev);op=Guidance(task)
    active=frozenset(range(1,32));damping=None
    if task['n_pcs']:
        damping=gen.CubicPCDamping(str(c.BASIS),task['z_max'],dev,16384,schedule,sorted(active))
        assert damping.selected==list(range(5))
    from training.encoders import StabilityVAEEncoder
    vae=StabilityVAEEncoder();vae.init(dev)
    started=time.time();done=0
    for batch in pending:
        noise=gen.make_initial_noise([int(r['noise_seed']) for r in batch],(4,64,64),dev)
        z=gen.sample_batch(cond,uncond,noise,[int(r['class_idx']) for r in batch],schedule,op,active,damping,None,False)
        assert torch.isfinite(z).all()
        decoded=torch.cat([vae.decode(part.float()) for part in z.split(16)])
        assert decoded.dtype==torch.uint8 and decoded.shape[1:]==(3,512,512)
        for row,img in zip(batch,decoded.permute(0,2,3,1).cpu().numpy()):
            dest=run/row['image'];dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix(f'.{os.getpid()}.tmp');Image.fromarray(img).save(temp,format='PNG');temp.replace(dest)
        done+=len(batch)
        if done%512==0 or done==len(batch):
            progress=dict(task=task,shard=a.shard,generated_this_session=done,seconds=time.time()-started,
                          images_per_second=done/(time.time()-started),host=socket.gethostname(),job=os.getenv('SLURM_JOB_ID'))
            c.atomic_json(run/f'progress_shard{a.shard}.json',progress);print(json.dumps(progress),flush=True)
    complete=all((run/r['image']).is_file() for r in assigned)
    c.atomic_json(run/f'shard{a.shard}.json',dict(identity_sha256=c.digest(identity),complete=complete,
        assigned=len(assigned),seconds=time.time()-started,generated_this_session=done,
        guidance=op.config(),stats=op.stats(),treatment=damping.config() if damping else None,
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,job=os.getenv('SLURM_JOB_ID')))
    if not a.smoke: assert complete
    print('complete' if complete else 'smoke complete',task['run'],a.shard,flush=True)

if __name__=='__main__':main()
