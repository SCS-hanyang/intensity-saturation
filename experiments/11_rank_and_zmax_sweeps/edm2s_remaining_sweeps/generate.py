"""Portable batch checkpoints; a move never changes the frozen scientific settings."""
import argparse
import json
import os
import shutil
import time
import common as c
import torch
from runtime import Runtime, Writer


def valid_batch(run, offset, rows, signature):
    path=run/'batches'/f'{offset:05d}.json'
    if not path.exists():return False
    data=json.loads(path.read_text())
    assert data['signature']==signature
    assert [x['image'] for x in data['files']]==[r['image'] for r in rows]
    return all((run/x['image']).is_file() and (run/x['image']).stat().st_size==x['bytes'] for x in data['files'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    c.install_signals();c.checkpoint_boundary();c.check_protocol()
    selected=c.selection();task=c.tasks()[a.task]
    run=c.OUT/task['run'];run.mkdir(parents=True,exist_ok=True)
    with c.run_lock(run):
        generate(a,run,selected,task)


def generate(a,run,selected,task):
    assert not (c.HERE/'report/cleanup_complete.json').exists(), 'Method already evaluated and cleaned'
    rows=c.rows();batch=selected['batch'];limit=512 if a.smoke else len(rows)
    sig=dict(task=task,method=c.METHOD,protocol_sha256=c.sha(c.ROOT/'protocol.json'),
             selection_sha256=c.sha(c.ROOT/'selection.json'),batch=batch,decode_batch=16)
    cfgpath=run/'config.json'
    old=json.loads(cfgpath.read_text()) if cfgpath.exists() else {}
    if old:assert old['signature']==sig, 'Incompatible resume'
    else:assert not list((run/'images').glob('*/*.png'))
    manifest=run/'manifest.csv'
    if manifest.exists():assert c.sha(manifest)==c.sha(c.ROOT/'shared_manifest.csv')
    else:shutil.copyfile(c.ROOT/'shared_manifest.csv',manifest)
    chunks=[(i,rows[i:min(i+batch,limit)]) for i in range(0,limit,batch)]
    pending=[(i,r) for i,r in chunks if not valid_batch(run,i,r,sig)]
    if not pending and (old.get('status')=='complete' or (a.smoke and old.get('status')=='smoke')):return
    assert shutil.disk_usage(c.IMAGE_ROOT).free>100*10**9, 'Less than 100 GB free'
    session=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,job=os.getenv('SLURM_JOB_ID'),
                 host=__import__('socket').gethostname(),started_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    config=dict(signature=sig,status='running',method=c.METHOD,task=task,guidance=c.settings(),
                active_steps=list(range(13,20)) if c.METHOD=='interval' else list(range(1,32)),
                sampler=dict(kind='Heun',steps=32,sigma_min=.002,sigma_max=80.,rho=7.,state_dtype='float64'),
                sessions=old.get('sessions',[]))
    config['sessions'].append(session);c.atomic_json(cfgpath,config)
    rt=Runtime();writer=Writer();started=time.monotonic();done=0;uncommitted=None
    def commit(item):
        if item is None:return
        offset,chunk=item
        files=[dict(image=r['image'],bytes=(run/r['image']).stat().st_size) for r in chunk]
        c.atomic_json(run/'batches'/f'{offset:05d}.json',dict(signature=sig,files=files,session=session))
        completed=sum(len(json.loads(f.read_text())['files']) for f in (run/'batches').glob('*.json'))
        elapsed=time.monotonic()-started
        rec=dict(total_present=completed,generated_this_session=done,seconds=elapsed,
                 images_per_second=done/max(elapsed,.001),batch=batch,task=task['run'],
                 gpu_peak_bytes=torch.cuda.max_memory_allocated(),session=session)
        c.atomic_json(run/'progress.json',rec)
        if completed%512==0:print(json.dumps(rec),flush=True)
    try:
        for i,chunk in pending:
            if c.stopping():
                writer.drain();commit(uncommitted);uncommitted=None
                config['status']='paused';session['seconds']=time.monotonic()-started
                c.atomic_json(cfgpath,config);c.checkpoint_boundary()
            if done%1024==0:assert shutil.disk_usage(c.IMAGE_ROOT).free>100*10**9
            prefix=None
            if c.METHOD=='interval':
                cache=c.IMAGE_ROOT/'prefix'/f'b{batch}'/f'{i:05d}.pt'
                data=torch.load(cache,map_location='cpu',weights_only=True)
                assert data['indices']==[int(r['index']) for r in chunk]
                assert data['protocol_sha256']==sig['protocol_sha256'] and data['selection_sha256']==sig['selection_sha256']
                prefix=data['state']
            x=rt.sample(c.METHOD,chunk,task,prefix=prefix);images=rt.decode(x)
            writer.drain();commit(uncommitted);uncommitted=None
            for row,im in zip(chunk,images):writer.submit(run/row['image'],im)
            done+=len(chunk);uncommitted=(i,chunk)
        writer.drain();commit(uncommitted);uncommitted=None
    finally:
        writer.close()
    present=all(valid_batch(run,i,rows[i:i+batch],sig) for i in range(0,len(rows),batch))
    config['status']='complete' if present else 'smoke'
    session.update(seconds=time.monotonic()-started,generated=done)
    c.atomic_json(cfgpath,config);assert a.smoke or present
    print('GENERATION',config['status'],task['run'],flush=True)

if __name__=='__main__':main()
