"""11 GPU workers claim paired chunks using server-atomic mkdir (not NFS flock)."""
import argparse
import gc
import json
import os
from pathlib import Path
import socket
import time
from PIL import Image
import torch
from experiment import ROOT, HERE, SPECS, name, atomic, digest, sha, image_rel
from runtime import Runtime

def valid(run,i,h):
    try:
        r=json.loads((run/'records'/f'{i:08d}.json').read_text())
        p=run/image_rel(i)
        return r['config_hash']==h and r['index']==i and p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
    except (OSError,ValueError,KeyError):return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--hardware',choices=['bk','a40'],required=True)
    a=p.parse_args(); worker=f'{socket.gethostname()}_{os.getenv("SLURM_JOB_ID",os.getpid())}_{os.getenv("SLURM_ARRAY_TASK_ID","0")}'
    for model in SPECS:
        if not json.loads((HERE/'smoke'/model/'result.json').read_text())['passed']:raise RuntimeError('Smoke missing')
        configs={ours:json.loads((ROOT/name(model,ours)/'config.json').read_text()) for ours in [False,True]}
        for cfg in configs.values():
            assert digest(cfg['identity'])==cfg['config_hash']
        for path,h in configs[False]['identity']['code_sha256'].items():
            assert sha(path)==h, f'Code changed: {path}'
        for path,h in configs[False]['identity']['asset_sha256'].items():
            assert sha(path)==h, f'Asset changed: {path}'
        rt=None
        chunk=128 if model=='dit-xl2' else 512
        batch=({'edm2-s':128,'edm2-xxl':32,'dit-xl2':64} if a.hardware=='bk'
               else {'edm2-s':32,'edm2-xxl':8,'dit-xl2':16})[model]
        for start in range(0,50000,chunk):
            done=ROOT/'queue'/f'{model}_{start:05d}.done.json'
            if done.exists():continue
            claim=ROOT/'queue'/f'{model}_{start:05d}.claim'
            try:claim.mkdir()
            except FileExistsError:continue
            atomic(claim/'owner.json',dict(worker=worker,host=socket.gethostname(),pid=os.getpid(),time=time.time()))
            try:
                if done.exists():continue
                if rt is None:
                    t=time.monotonic();rt=Runtime(model)
                    print(json.dumps(dict(event='loaded',worker=worker,model=model,seconds=time.monotonic()-t,gpu=torch.cuda.get_device_name())),flush=True)
                chunk_start=time.monotonic(); results={}
                selected=list(range(start,min(start+chunk,50000)))
                for ours in [False,True]:
                    run=ROOT/name(model,ours); h=configs[ours]['config_hash']
                    pending=[i for i in selected if not valid(run,i,h)]
                    pos=0; generated=0; began=time.monotonic()
                    while pos<len(pending):
                        ids=pending[pos:pos+batch];t=time.monotonic()
                        try:
                            latent=rt.sample(ids,ours); imgs=rt.decode(latent)
                        except torch.cuda.OutOfMemoryError:
                            if batch==1:raise
                            gc.collect();torch.cuda.empty_cache();batch=max(1,batch//2)
                            print(json.dumps(dict(event='oom_retry',batch=batch,model=model)),flush=True);continue
                        for i,img in zip(ids,imgs):
                            path=run/image_rel(i);path.parent.mkdir(parents=True,exist_ok=True)
                            tmp=path.with_suffix(f'.{worker}.tmp')
                            Image.fromarray(img).save(tmp,format='PNG');os.replace(tmp,path)
                            atomic(run/'records'/f'{i:08d}.json',dict(index=i,class_idx=i//50,noise_seed=i,
                                   config_hash=h,bytes=path.stat().st_size,sha256=sha(path),worker=worker))
                        del latent,imgs
                        elapsed=time.monotonic()-t;generated+=len(ids);pos+=len(ids)
                        progress=dict(event='batch',worker=worker,model=model,ours=ours,batch=len(ids),
                                      seconds=elapsed,images_per_second=len(ids)/elapsed,chunk_start=start,
                                      last_index=ids[-1],hardware=a.hardware,time=time.time())
                        atomic(ROOT/'progress'/f'{worker}.json',progress);print(json.dumps(progress),flush=True)
                    results[str(ours)]=dict(generated=generated,seconds=time.monotonic()-began,config_hash=h)
                atomic(done,dict(model=model,indices=selected,worker=worker,results=results,seconds=time.monotonic()-chunk_start))
            except BaseException:
                # Preserve owner for diagnosis. Never steal an existing claim:
                # recovery requires checking that its SLURM owner is stopped.
                atomic(claim/'failed.json',dict(worker=worker,time=time.time()))
                raise
        if rt is not None:del rt
        gc.collect();torch.cuda.empty_cache()
    print(json.dumps(dict(event='worker_complete',worker=worker)),flush=True)

if __name__=='__main__':main()
