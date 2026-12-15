"""One allocated A40 joins immediately and takes any unclaimed ready task."""
import json,os,signal,subprocess,time
import experiment as e
from pool_queue import Queue,plan

def main():
    sig=e.check();worker=os.environ.get('SLURM_ARRAY_TASK_ID','0');job=os.environ.get('SLURM_JOB_ID','local')
    shards=e.protocol()['execution']['logical_shards']
    queue=Queue(e.ROOT/'queue',sig)
    def convergence(n):return json.loads((e.ROOT/'statistics'/f'n{n}'/'convergence.json').read_text())
    hw=None;active=None
    def heartbeat(state,**kwargs):
        e.atomic(e.ROOT/'workers'/f'{worker}.json',dict(worker=worker,job=job,state=state,hardware=hw,
                 updated_unix=time.time(),**kwargs))
    def state(stage,**kwargs):
        e.atomic(e.ROOT/'status.json',dict(stage=stage,signature=sig,execution='elastic_single_gpu_workers',
            max_workers=3,last_worker=worker,updated_unix=time.time(),**kwargs))
    def stop(signum,frame):raise InterruptedError(f'Worker received signal {signum}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def own(name,*args):return [e.PY,e.ROOT/'code'/name,*map(str,args)]
    def commands(name):
        if name=='preflight':
            image=e.ROOT/'smoke_generation/smoke/edm2-s__cfg__ours/images/class0000/img00000000.png'
            return [own('encode_real.py','--n',50000,'--shard',0,'--shards',shards,'--smoke'),
                [e.PY,'-m','regbench.generate','--case','edm2-s__cfg__ours','--assets',e.ROOT/'assets_paper.json',
                 '--output',e.ROOT/'smoke_generation','--batch','32','--shards','1','--shard','0','--smoke','12'],
                [e.IQA,'-m','regbench.smoke_metrics','--assets',e.ROOT/'assets.json','--images',image,
                 '--output',e.ROOT/'smoke/metric_detectors.json']]
        parts=name.split('_')
        if parts[0]=='encode':return [own('encode_real.py','--n',parts[1],'--shard',parts[2],'--shards',shards)]
        if parts[0]=='moments':return [own('moments.py','--n',parts[1],'--part',parts[2])]
        if parts[0]=='convergence':return [own('convergence.py','--n',parts[1]),own('report.py')]
        if parts[0]=='generate':
            return [[e.PY,'-m','regbench.generate','--case',e.CASE,'--assets',e.ROOT/'assets.json',
                     '--output',e.ROOT/'generated','--batch','32','--shards',str(shards),'--shard',parts[1]]]
        if name=='finalize':return [[e.PY,'-m','regbench.finalize','--run',e.RUN]]
        if parts[0]=='evaluate':
            return [[e.IQA,'-m','regbench.evaluate','--run',e.RUN,'--assets',e.ROOT/'assets.json',
                     '--stage',parts[1],'--batch','32','--workers','4']]
        if name=='report':return [own('report.py')]
        raise ValueError(name)
    def execute(name):
        nonlocal active
        with (e.ROOT/'logs'/f'pool_{name}.log').open('a') as log:
            for cmd in commands(name):
                log.write(f'worker={worker} job={job} command={list(map(str,cmd))}\n');log.flush()
                active=subprocess.Popen(list(map(str,cmd)),cwd=e.PAPER,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while active.poll() is None:
                    if (e.ROOT/'queue/failure.json').exists():raise RuntimeError('Another worker failed; see queue/failure.json')
                    heartbeat('running',task=name,pid=active.pid);time.sleep(8)
                if active.returncode:raise RuntimeError(f'Task {name} returned {active.returncode}; see {log.name}')
                active=None
    def terminate_active():
        nonlocal active
        if active is not None and active.poll() is None:
            os.killpg(active.pid,signal.SIGTERM)
            try:active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid,signal.SIGKILL);active.wait()
        active=None
    try:
        while True:
            if (e.ROOT/'queue/failure.json').exists():
                heartbeat('halted_after_failure');return
            stage,tasks=plan(queue.done,e.STAGES,shards,convergence)
            if not tasks:
                state(stage);heartbeat('finished',outcome=stage);return
            if hw is None:
                hw=e.hw();heartbeat('joined')
            claimed=False
            for name in tasks:
                lock=queue.claim(name)
                if lock is None:continue
                claimed=True;started=time.time()
                try:
                    state(stage,task=name);heartbeat('running',task=name)
                    execute(name)
                    queue.finish(name,dict(worker=worker,job=job,hardware=hw,seconds=time.time()-started))
                except InterruptedError:
                    # Keep the task lock until child/data-loader processes stop.
                    terminate_active();raise
                except BaseException as ex:
                    e.atomic(e.ROOT/'queue/failure.json',dict(worker=worker,job=job,error=repr(ex),signature=sig))
                    terminate_active();raise
                finally:lock.close()
                break
            if not claimed:
                heartbeat('waiting_for_dependencies',stage=stage);time.sleep(10)
    except InterruptedError as ex:
        heartbeat('interrupted',error=str(ex));raise
    except BaseException as ex:
        e.atomic(e.ROOT/'queue/failure.json',dict(worker=worker,job=job,error=repr(ex),signature=sig))
        state('failed',error=repr(ex));heartbeat('failed',error=repr(ex));raise
    finally:
        terminate_active()

if __name__=='__main__':main()
