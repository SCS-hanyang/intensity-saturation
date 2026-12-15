import json
import subprocess
from experiment import HERE, ROOT, SPECS, atomic

def main():
    ledger=HERE/'jobs.json'
    if ledger.exists():raise RuntimeError('Already submitted: inspect jobs.json before resubmitting')
    for model in SPECS:
        for filename in ['result.json','result_a40.json']:
            assert json.loads((HERE/'smoke'/model/filename).read_text())['passed']
    jobs=[]
    for hw,partition,gres,n,mem in [('bk','node1','gpu:bk:1',3,'40G'),('a40','main','gpu:a40:1',8,'32G')]:
        cmd=['sbatch','--parsable','--account=ms',f'--partition={partition}',f'--gres={gres}',
             '--ntasks=1','--cpus-per-task=4',f'--mem={mem}','--time=3-00:00:00',
             f'--array=0-{n-1}%{n}',f'--job-name=li50k-{hw}',
             f'--output={HERE}/logs/generate_{hw}_%A_%a.log',str(HERE/'run.sh'),'worker.py','--hardware',hw]
        job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        jobs.append(dict(hardware=hw,job_id=job,workers=n,command=cmd));atomic(ledger,jobs)
    deps=':'.join(j['job_id'] for j in jobs)
    cmd=['sbatch','--parsable','--account=ms','--partition=main','--ntasks=1','--cpus-per-task=2','--mem=4G',
         '--time=02:00:00',f'--dependency=afterany:{deps}','--job-name=li50k-verify',
         f'--output={HERE}/logs/finalize_%j.log',str(HERE/'run.sh'),'finalize.py']
    job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
    jobs.append(dict(action='verify_all_300k',job_id=job,command=cmd));atomic(ledger,jobs)
    print(json.dumps(jobs,indent=2))

if __name__=='__main__':main()
