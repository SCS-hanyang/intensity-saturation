"""Execute the user-approved 16-setting migration with a durable action journal."""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT/'benchmark_a40/migration_execution.json'
ORIGINAL = '61345'
REPORT = '61349'

def command(args):
    p = subprocess.run(args, check=True, text=True, capture_output=True)
    return p.stdout.strip()

def save(data):
    data['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = JOURNAL.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(JOURNAL)

def states():
    text = command(['squeue','-h','-r','-j',ORIGINAL,'-o','%i|%T'])
    return dict(line.split('|') for line in text.splitlines() if line)

def main():
    assert not JOURNAL.exists(), 'Journal already exists: inspect before resuming any action.'
    plan = json.loads((ROOT/'benchmark_a40/migration_plan.json').read_text())
    indices = plan['transfer_indices']
    assert indices == [3,5,8,10,12,15,16,18,20,22,24,26,28,30,33,35]
    selected = [f'{ORIGINAL}_{i}' for i in indices]
    current = states()
    assert all(current.get(j)=='PENDING' for j in selected),current
    assert all(current.get(f'{ORIGINAL}_{i}')=='RUNNING' for i in [0,1,2]),current
    data = dict(status='holding_selected',approved_indices=indices,original_array=ORIGINAL,
                report_job=REPORT,held=[],a40_array=None,cancelled=[],initial_states=current)
    save(data)
    for job in selected:
        command(['scontrol','hold',job])
        data['held'].append(job);save(data)
    assert all(states().get(j)=='PENDING' for j in selected)
    array = ','.join(map(str,indices))+'%8'
    new = command(['sbatch','--parsable','--hold','--job-name=apg_sweep_a40',
        '--partition=main','--nodelist=gpu-node','--gres=gpu:a40:1',
        '--cpus-per-task=6','--mem=32G',f'--array={array}',
        f'--output={ROOT}/logs/a40_full_%A_%a.out',f'--error={ROOT}/logs/a40_full_%A_%a.err',
        str(ROOT/'run.sh'),'full']).split(';')[0]
    assert new.isdigit()
    data.update(a40_array=new,status='a40_submitted_held');save(data)
    dependency=f'afterany:{ORIGINAL}:{new}'
    command(['scontrol','update',f'JobId={REPORT}',f'Dependency={dependency}'])
    info=command(['scontrol','show','job','-o',REPORT])
    assert f'afterany:{ORIGINAL}' in info and f'afterany:{new}' in info,info
    data.update(report_dependency=dependency,status='dependency_updated');save(data)
    for job in selected:
        assert states().get(job)=='PENDING',job
        command(['scancel','--state=PENDING',job])
        # Cancel only the held original element; never cancel a running method.
        info=command(['scontrol','show','job','-o',job])
        assert 'JobState=CANCELLED' in info,info
        data['cancelled'].append(job);save(data)
    current=states()
    assert not any(j in current for j in selected)
    assert all(current.get(f'{ORIGINAL}_{i}')=='RUNNING' for i in [0,1,2])
    command(['scontrol','release',new])
    data.update(status='released',remaining_blackwell_indices=plan['keep_indices']);save(data)
    path=ROOT/'submission.json'
    submission=json.loads(path.read_text())
    submission.update(status='running_blackwell_and_a40',a40_array_job=new,
        blackwell_array_job=ORIGINAL,report_dependency=dependency,
        a40_task_indices=indices,blackwell_task_indices=plan['keep_indices'],
        migrated_at=time.strftime('%Y-%m-%d %H:%M:%S'),migration_journal=str(JOURNAL))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(submission,indent=2)+'\n');tmp.replace(path)
    print(json.dumps(data,indent=2),flush=True)

if __name__=='__main__':main()
