"""Queue one FDG setting after each existing Blackwell job; never modify predecessors."""
import datetime
import json
import subprocess
import fdg_common as c

def run(args):
    result=subprocess.run(args,text=True,capture_output=True,check=True)
    return result.stdout.strip()

def main():
    c.check_protocol()
    dest=c.HERE/'submission.json'
    assert not dest.exists(), 'Already submitted; inspect submission.json instead of duplicating jobs'
    predecessors=['63523','63498','63499']
    journal=dict(created_at=datetime.datetime.now().isoformat(),jobs=[],status='submitting')
    c.atomic_json(dest,journal)
    for i,old in enumerate(predecessors):
        job=run(['sbatch','--parsable','--hold',f'--dependency=afterany:{old}',
                 f'--job-name=fdg50k_{i}',f'--output={c.HERE}/logs/fdg_{i}_%j.out',
                 f'--error={c.HERE}/logs/fdg_{i}_%j.err',str(c.HERE/'run.sh'),str(i)]).split(';')[0]
        journal['jobs'].append(dict(task=i,run=c.tasks()[i]['run'],job_id=job,predecessor=old,dependency=f'afterany:{old}'))
        c.atomic_json(dest,journal)
    ids=[j['job_id'] for j in journal['jobs']]
    report=run(['sbatch','--parsable','--hold','--account=ms','--partition=node1','--nodelist=node1',
                '--job-name=fdg_report','--ntasks=1','--cpus-per-task=1','--mem=2G','--time=00:10:00',
                '--dependency=afterany:'+':'.join(ids),f'--output={c.HERE}/logs/report_%j.out',
                f'--chdir={c.HERE}',
                '--wrap',f'{c.WORK}/.venv/bin/python {c.HERE}/report.py']).split(';')[0]
    journal['report_job']=report;c.atomic_json(dest,journal)
    run(['scontrol','release',','.join(ids+[report])])
    journal['status']='queued';c.atomic_json(dest,journal)
    print(json.dumps(journal,indent=2))

if __name__=='__main__':main()
