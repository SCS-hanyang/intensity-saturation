"""Durable three-A40 pipeline with explicit failed/not-converged/completed states."""
import json,os,subprocess,sys,time
from pathlib import Path
import experiment as e

def main():
    signature=e.check()
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert len(devices)==3 and len(set(devices))==3,devices
    start=time.time()
    def state(stage,**kw):e.atomic(e.ROOT/'status.json',dict(stage=stage,signature=signature,job=os.getenv('SLURM_JOB_ID'),seconds=time.time()-start,**kw))
    def parallel(tasks,tag):
        processes=[];handles=[]
        try:
            for gpu,cmd in tasks:
                env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[gpu]
                log=e.ROOT/'logs'/f'{tag}_{gpu}.log';h=log.open('a');handles.append(h)
                proc=subprocess.Popen([str(x) for x in cmd],cwd=e.PAPER,env=env,stdout=h,stderr=subprocess.STDOUT)
                processes.append((proc,str(log)))
            while any(p.poll() is None for p,_ in processes):
                failed=[(p.returncode,l) for p,l in processes if p.poll() not in (None,0)]
                if failed:raise RuntimeError(f'Worker failed: {failed}')
                time.sleep(5)
            assert all(p.returncode==0 for p,_ in processes),[(p.returncode,l) for p,l in processes]
        except BaseException:
            for p,_ in processes:
                if p.poll() is None:p.terminate()
            for p,_ in processes:
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:p.kill()
            raise
        finally:
            for h in handles:h.close()
    def own(name,*args):return [e.PY,e.ROOT/'code'/name,*map(str,args)]
    def generation(shard,smoke=False):
        return [e.PY,'-m','regbench.generate','--case','edm2-s__cfg__ours' if smoke else e.CASE,
                '--assets',e.ROOT/('assets_paper.json' if smoke else 'assets.json'),
                '--output',e.ROOT/('smoke_generation' if smoke else 'generated'),
                '--batch','32','--shards','3','--shard',str(shard),*(['--smoke','12'] if smoke else [])]
    try:
        state('preflight')
        parallel([(i,own('encode_real.py','--n',50000,'--shard',i,'--smoke')) for i in range(3)],'preflight_encode')
        hardware=[json.loads((e.ROOT/'logs'/f'encoding_hw_{i}.json').read_text()) for i in range(3)]
        assert len({h['uuid'] for h in hardware})==3
        e.atomic(e.ROOT/'hardware.json',hardware)
        parallel([(i,generation(i,True)) for i in range(3)],'preflight_generation')
        image=e.ROOT/'smoke_generation/smoke/edm2-s__cfg__ours/images/class0000/img00000000.png'
        parallel([(0,[e.IQA,'-m','regbench.smoke_metrics','--assets',e.ROOT/'assets.json','--images',image,
                       '--output',e.ROOT/'smoke/metric_detectors.json'])],'preflight_metrics')
        for n in e.STAGES:
            state('encoding',target_n=n)
            parallel([(i,own('encode_real.py','--n',n,'--shard',i)) for i in range(3)],f'encode_{n}')
            state('moments_and_pca',target_n=n)
            parallel([(i,own('moments.py','--n',n,'--part',part)) for i,part in enumerate(['full','even','odd'])],f'moments_{n}')
            parallel([(0,own('convergence.py','--n',n))],f'convergence_{n}')
            subprocess.run(own('report.py'),check=True)
            result=json.loads((e.ROOT/'statistics'/f'n{n}'/'convergence.json').read_text())
            if result['passed']:break
        selected=json.loads((e.ROOT/'statistics/selection.json').read_text())
        if not selected['passed']:
            state('threshold_not_met',max_n=200000,decision='Generation not started. A larger calibration sample or a user-approved changed criterion is required.')
            return
        state('generation',calibration_n=selected['n'],evaluation_n=50000)
        parallel([(i,generation(i)) for i in range(3)],'generation')
        subprocess.run([e.PY,'-m','regbench.finalize','--run',e.RUN],cwd=e.PAPER,check=True)
        state('evaluation',calibration_n=selected['n'],evaluation_n=50000)
        parallel([(i,[e.IQA,'-m','regbench.evaluate','--run',e.RUN,'--assets',e.ROOT/'assets.json',
                       '--stage',stage,'--batch','32','--workers','4']) for i,stage in enumerate(['core','dino','hps'])],'evaluation')
        subprocess.run(own('report.py'),check=True)
        assert (e.RUN/'evaluation/metrics.json').exists()
        state('complete',calibration_n=selected['n'],evaluation_n=50000)
    except BaseException as ex:
        state('failed',error=repr(ex));raise

if __name__=='__main__':main()
