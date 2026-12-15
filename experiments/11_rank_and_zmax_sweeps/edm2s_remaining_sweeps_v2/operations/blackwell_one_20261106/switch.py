"""Replace pending full arrays with A40 x3 and Blackwell x1, preserving finalizers."""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import common as c
HERE=Path(__file__).resolve().parent
OLD=[('interval','70621','70622','70620'),('fdg','70623','70624','70622'),
     ('epcfg','70625','70626','70624'),('rescale','70627','70628','70626')]
VALIDATION='70646'

def run(args):
    return subprocess.check_output(args,text=True).strip()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    plans=[]
    for method,old,finalizer,dependency in OLD:
        groups={'a40':[i for i in range(36) if i%4], 'blackwell':list(range(0,36,4))}
        assert sorted(groups['a40']+groups['blackwell'])==list(range(36))
        assert set(groups['a40']).isdisjoint(groups['blackwell'])
        plans.append(dict(method=method,old=old,finalizer=finalizer,dependency=dependency,groups=groups))
    if not a.execute:
        print(json.dumps(plans,indent=2));return
    assert not (HERE/'switch_state.json').exists(), 'Transition already attempted; inspect saved state'
    c.check_protocol()
    records=json.loads((ROOT/'submissions.json').read_text())
    known={str(j['job']) for record in records for j in record['jobs']}
    assert {VALIDATION,*[x['old'] for x in plans],*[x['finalizer'] for x in plans]}<=known
    lines=run(['squeue','-h','-r','-u','user','-o','%F|%i|%T']).splitlines()
    for plan in plans:
        matches=[x.split('|') for x in lines if x.split('|')[0]==plan['old']]
        assert len(matches)==36 and all(x[2]=='PENDING' for x in matches), (plan,matches)
    run(['scontrol','hold',*[x['old'] for x in plans]])
    state=dict(status='preparing',plans=plans,validation_job=VALIDATION,new_jobs=[])
    rec=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),hardware='mixed_a40x3_blackwellx1',jobs=[])
    records.append(rec)
    def save():
        c.atomic_json(HERE/'switch_state.json',state)
        c.atomic_json(ROOT/'submissions.json',records)
    save()
    for plan in plans:
        plan['replacement_jobs']=[]
        for hardware,indices in plan['groups'].items():
            dependency=plan['dependency']+(':'+VALIDATION if hardware=='blackwell' else '')
            cmd=['sbatch','--parsable','--hold','--account=ms',
                 '--job-name=sweepS_full_'+plan['method']+'_'+hardware,
                 '--partition='+('main' if hardware=='a40' else 'node1'),
                 '--gres=gpu:'+('a40' if hardware=='a40' else 'bk')+':1',
                 '--cpus-per-task=8','--mem=48G','--time=24:00:00','--signal=B:USR1@300',
                 '--chdir='+str(ROOT),'--output='+str(ROOT/'logs/%x_%A_%a.out'),
                 '--error='+str(ROOT/'logs/%x_%A_%a.err'),
                 '--array='+','.join(map(str,indices))+('%3' if hardware=='a40' else '%1'),
                 '--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes',
                 str(ROOT/'run.sh'),'full',hardware,plan['method']]
            job=run(cmd).split(';')[0]
            rec['jobs'].append(dict(job=job,mode='full',method=plan['method'],hardware=hardware,command=cmd))
            plan['replacement_jobs'].append(job);state['new_jobs'].append(job);save()
    # Rewire every finalizer before cancelling any old parent, avoiding dependent cancellation.
    for plan in plans:
        run(['scontrol','update','JobId='+plan['finalizer'],'Dependency=afterok:'+':'.join(plan['replacement_jobs'])])
    state['status']='dependencies_rewired';save()
    run(['scancel',*[x['old'] for x in plans]])
    state['status']='old_pending_arrays_cancelled';save()
    run(['scontrol','release',*state['new_jobs']])
    state['status']='active';save()
    print(json.dumps(state,indent=2))

if __name__=='__main__':main()
