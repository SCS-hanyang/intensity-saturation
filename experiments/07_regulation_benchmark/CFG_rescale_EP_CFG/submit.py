"""Static dependency graph: FDG -> pilot -> selection -> sharded 50k -> evaluation."""
import datetime
import subprocess
import experiment as c

def main():
    c.check_protocol()
    dest=c.HERE/'submission.json';assert not dest.exists(),'Already submitted'
    journal=dict(created_at=datetime.datetime.now().isoformat(),status='submitting',jobs={})
    c.atomic_json(dest,journal)
    def submit(key,args):
        cmd=['sbatch','--parsable','--hold','--kill-on-invalid-dep=yes',
             f'--job-name=rep_{key}',f'--output={c.HERE}/logs/{key}_%A_%a.out',
             f'--error={c.HERE}/logs/{key}_%A_%a.err',*args]
        result=subprocess.run(cmd,text=True,capture_output=True,check=True)
        job=result.stdout.strip().split(';')[0]
        journal['jobs'][key]=dict(id=job,command=cmd);c.atomic_json(dest,journal)
        return job
    pilot=submit('pilot',['--array=0-3%3','--dependency=afterany:63524:63525:63526',str(c.HERE/'run.sh'),'pilot'])
    cpu=['--account=ms','--partition=node1','--nodelist=node1','--ntasks=1','--cpus-per-task=1','--mem=2G',
         '--time=00:20:00',f'--chdir={c.HERE}']
    select=submit('select',[*cpu,f'--dependency=afterok:{pilot}','--wrap',f'{c.WORK}/.venv/bin/python {c.HERE}/results.py select'])
    generate=submit('generate',['--array=0-11%3',f'--dependency=afterok:{select}',str(c.HERE/'run.sh'),'generate'])
    evaluate=submit('evaluate',['--array=0-3%3',f'--dependency=afterok:{generate}',str(c.HERE/'run.sh'),'evaluate'])
    report=submit('report',[*cpu,f'--dependency=afterany:{evaluate}','--wrap',f'{c.WORK}/.venv/bin/python {c.HERE}/results.py report'])
    ids=[pilot,select,generate,evaluate,report]
    subprocess.run(['scontrol','release',','.join(ids)],check=True)
    journal['status']='queued';c.atomic_json(dest,journal)
    print({key:value['id'] for key,value in journal['jobs'].items()})

if __name__=='__main__':main()
