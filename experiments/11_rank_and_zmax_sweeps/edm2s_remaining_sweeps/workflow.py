"""Submit/status/pause/resume/migrate only this isolated workflow's jobs."""
import argparse
import datetime
import json
import os
import subprocess
import time
import common as c


def command(args):
    return subprocess.check_output(args,text=True).strip()


def history():
    p=c.ROOT/'submissions.json'
    return json.loads(p.read_text()) if p.exists() else []


def known_jobs():
    return {str(x['job']) for rec in history() for x in rec['jobs']}


def live_jobs():
    ids=known_jobs()
    if not ids:return []
    lines=command(['squeue','-h','-r','-u',os.environ.get('USER','user'),'-o','%F|%i|%T|%j']).splitlines()
    return [line.split('|') for line in lines if line.split('|')[0].split('_')[0] in ids]


def stale_locks():
    assert not live_jobs(), 'Stop all workflow jobs before recovering locks'
    for path in c.IMAGE_ROOT.glob('*/*/.active_lock'):
        owner=json.loads((path/'owner.json').read_text())
        assert str(owner['job']).split('_')[0] in known_jobs(), f'Unknown lock owner {path}'
        (path/'owner.json').unlink();path.rmdir()


def status():
    result=dict(live_jobs=live_jobs(),paused=(c.ROOT/'PAUSE').exists(),methods={})
    for method in c.METHODS:
        here=c.ROOT/method
        complete=list((here/'results').glob('*/metrics.json'))
        hps=list((here/'results').glob('*/hps.json'))
        generated=0
        for f in (c.IMAGE_ROOT/method).glob('*/progress.json'):
            generated+=json.loads(f.read_text()).get('total_present',0)
        result['methods'][method]=dict(generated=generated,target=720000,evaluated=len(complete),hps=len(hps),
            images_deleted=(here/'report/cleanup_complete.json').exists())
    if (c.ROOT/'selection.json').exists():result['selection']=json.loads((c.ROOT/'selection.json').read_text())
    print(json.dumps(result,indent=2))
    c.atomic_json(c.ROOT/'status_latest.json',result)


def pause():
    c.atomic_json(c.ROOT/'PAUSE',dict(reason='Requested portable pause',time=time.time()))
    # Cancel queued tasks to prevent new starts. Running tasks notice PAUSE at a durable boundary.
    jobs=live_jobs()
    for _,job,state,_ in jobs:
        if state in ['PENDING','CONFIGURING']:
            subprocess.run(['scancel',job],check=True)
    print('Pause requested. Running stages drain their current batch/chunk and exit. Completed files remain intact.',flush=True)


def submit(hardware):
    assert not live_jobs(), 'Workflow already has live jobs; use migrate or pause first'
    c.check_protocol();stale_locks()
    (c.ROOT/'PAUSE').unlink(missing_ok=True)
    records=history();rec=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),hardware=hardware,jobs=[])
    records.append(rec);c.atomic_json(c.ROOT/'submissions.json',records)
    def add(mode,dependency=None,array=None,method=None,gpu=True):
        cmd=['sbatch','--parsable','--account=ms',f'--job-name=sweepS_{mode}_{method or hardware}',
             f'--chdir={c.ROOT}',f'--output={c.ROOT}/logs/%x_%A_%a.out',f'--error={c.ROOT}/logs/%x_%A_%a.err',
             '--time=24:00:00','--signal=B:USR1@300']
        if gpu:
            cmd += ['--partition='+('main' if hardware=='a40' else 'node1'),
                    '--gres=gpu:'+('a40' if hardware=='a40' else 'bk')+':1','--cpus-per-task=8','--mem=48G']
        else:cmd+=['--partition=main','--cpus-per-task=2','--mem=12G']
        if dependency:cmd+=['--dependency=afterok:'+str(dependency),'--kill-on-invalid-dep=yes']
        if array:cmd+=['--array='+array]
        cmd += [str(c.ROOT/'run.sh'),mode,hardware]
        if method:cmd.append(method)
        job=command(cmd).split(';')[0]
        rec['jobs'].append(dict(job=job,mode=mode,method=method,command=cmd))
        c.atomic_json(c.ROOT/'submissions.json',records)
        print(mode,method or '',job,flush=True)
        return job
    dep=None
    if not (c.ROOT/'selection.json').exists():
        dep=add('benchmark',array='0-2%3')
        dep=add('select',dep,gpu=False)
    else:
        # Always verify a destination against the retained A40 paired outputs before a resumption.
        dep=add('transfer',array='0-2%3')
    if not (c.ROOT/'interval/report/cleanup_complete.json').exists():dep=add('prefix',dep,array='0-2%3')
    if not (c.ROOT/'smoke_validation.json').exists():
        dep=add('smoke',dep,array='0-11%3')
        dep=add('validate_smoke',dep,gpu=False)
    for method in c.METHODS:
        here=c.ROOT/method
        if (here/'report/cleanup_complete.json').exists():continue
        if (here/'report/cleanup_plan.json').exists():
            dep=add('finalize',dep,method=method,gpu=False);continue
        pending=[]
        for i,task in enumerate(c.tasks(method)):
            work=here/'results'/task['run']
            if not (work/'metrics.json').exists() or not (work/'hps.json').exists():pending.append(i)
        if pending:dep=add('full',dep,array=','.join(map(str,pending))+'%3',method=method)
        dep=add('finalize',dep,method=method,gpu=False)
    status()


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','status','pause','resume','migrate'])
    p.add_argument('--gpu',choices=['a40','blackwell'],default='a40');a=p.parse_args()
    if a.action=='status':status()
    elif a.action=='pause':pause()
    elif a.action in ['submit','resume']:submit(a.gpu)
    else:
        pause()
        # Checkpoint-aware, no forced kills and no edits to other users' jobs.
        deadline=time.monotonic()+3600
        while live_jobs():
            assert time.monotonic()<deadline, 'Pause still draining; inspect status and resume after the jobs stop'
            print('Waiting for checkpoint boundaries:',live_jobs(),flush=True);time.sleep(15)
        submit(a.gpu)

if __name__=='__main__':main()
