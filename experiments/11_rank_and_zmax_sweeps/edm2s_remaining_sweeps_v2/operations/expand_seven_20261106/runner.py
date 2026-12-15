"""Apply a validated hardware batch to untouched runs; pin resumed run batches."""
import argparse,json,os,runpy,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def choose_batch(config,decision,selected):
 if decision is not None:
  if config:assert config['signature']['batch']==decision['batch'], 'Resume batch conflict'
  return decision['batch'],'saved_execution'
 if config:return config['signature']['batch'],'existing_config'
 return selected['batch'],'hardware_tuning'

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['generate','prefix']);p.add_argument('--hardware',required=True)
 p.add_argument('--method',default='interval');p.add_argument('--task',type=int,default=0);p.add_argument('--shard',type=int,default=0);a=p.parse_args()
 os.environ['SWEEP_METHOD']=a.method;sys.path.insert(0,str(ROOT));import common as c
 policy=json.loads((HERE/'policy.json').read_text())
 assert policy['protocol_sha256']==c.sha(ROOT/'protocol.json')
 for name,digest in policy['runner_sha256'].items():assert c.sha(HERE/name)==digest
 original=c.selection
 selected=policy['methods'][a.hardware][a.method]
 if a.mode=='generate':
  task=c.tasks()[a.task];run=c.OUT/task['run'];run.mkdir(parents=True,exist_ok=True)
  config=json.loads((run/'config.json').read_text()) if (run/'config.json').exists() else None
  decision=json.loads((run/'execution.json').read_text()) if (run/'execution.json').exists() else None
  batch,source=choose_batch(config,decision,selected)
  if decision is None:
   decision=dict(batch=batch,source=source,initial_hardware=a.hardware,policy_file=str(HERE/'policy.json'),
       policy_sha256=c.sha(HERE/'policy.json'),protocol_sha256=policy['protocol_sha256'])
   c.atomic_json(run/'execution.json',decision)
  else:
   assert c.sha(decision['policy_file'])==decision['policy_sha256'], 'Changed pinned execution policy'
 else:batch=selected['batch']
 def selection(method=None):
  value=dict(original(method));value['batch']=batch;return value
 c.selection=selection
 if a.mode=='generate':
  sys.argv=[str(ROOT/'generate.py'),'--task',str(a.task)]
  runpy.run_path(str(ROOT/'generate.py'),run_name='__main__')
  # Retained alongside metrics and covered by the finalizer's artifact hashes.
  c.atomic_json(c.HERE/'results'/task['run']/'execution.json',decision)
 else:
  sys.argv=[str(ROOT/'prefix.py'),'--shard',str(a.shard)]
  runpy.run_path(str(ROOT/'prefix.py'),run_name='__main__')
  c.atomic_json(HERE/f'prefix_{a.hardware}_{a.shard}.json',dict(batch=batch,hardware=a.hardware,
       policy_sha256=c.sha(HERE/'policy.json'),job=os.getenv('SLURM_JOB_ID')))
if __name__=='__main__':main()
