"""Resume saved batches using tested A40/Blackwell capacity after a portable pause."""
import argparse,datetime,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import common as c
import workflow,adopt

def main():
 p=argparse.ArgumentParser();p.add_argument('--a40',type=int,default=4);p.add_argument('--blackwell',type=int,default=3);a=p.parse_args()
 assert 0<=a.a40<=4 and 0<=a.blackwell<=3 and a.a40+a.blackwell>0
 limits={h:n for h,n in [('a40',a.a40),('blackwell',a.blackwell)] if n}
 assert not workflow.live_jobs(),'Pause with workflow.py, then wait for recorded jobs to drain before resuming'
 c.check_protocol();policy=json.loads((HERE/'policy.json').read_text());base=json.loads((ROOT/'selection.json').read_text())
 valid={h:{m:{base['methods'][m]['batch']} for m in c.METHODS} for h in limits}
 for h in limits:
  for m in c.METHODS:
   if h=='blackwell':assert json.loads((ROOT/'transfers'/f'blackwell_{m}.json').read_text())['passed']
   for item in policy['evidence'][h+'_'+m]:
    if item['accepted']:valid[h][m].add(item['measurement']['batch'])
   assert policy['methods'][h][m]['batch'] in valid[h][m]
 plans=[];adopt.LIMITS=limits
 for m in c.METHODS:
  if (ROOT/m/'report/cleanup_complete.json').exists():continue
  groups={h:[] for h in limits}
  if not (ROOT/m/'report/cleanup_plan.json').exists():
   pending=[];remaining={};allowed={}
   for i,task in enumerate(c.tasks(m)):
    result=ROOT/m/'results'/task['run'];run=c.IMAGE_ROOT/m/task['run']
    if (result/'metrics.json').exists() and (result/'hps.json').exists():continue
    pending.append(i);remaining[i]=21000
    cfg=json.loads((run/'config.json').read_text()) if (run/'config.json').exists() else None
    saved=json.loads((run/'execution.json').read_text()) if (run/'execution.json').exists() else None
    batch=cfg['signature']['batch'] if cfg else saved['batch'] if saved else None
    allowed[i]={h for h in limits if batch is None or batch in valid[h][m]}
    assert allowed[i],f'{m} task {i} batch {batch}: validate this batch on the requested destination first'
    if (run/'progress.json').exists():remaining[i]=max(0,20000-json.loads((run/'progress.json').read_text())['total_present'])+1000
   groups=adopt.allocation(pending,[],{h:policy['methods'][h][m]['images_per_second'] for h in limits},remaining,allowed)
  plans.append(dict(method=m,groups=groups))
 if not plans:print('All methods completed');return
 workflow.stale_locks();(ROOT/'PAUSE').unlink(missing_ok=True)
 records=workflow.history();rec=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),hardware='mixed_resume',capacity=limits,jobs=[]);records.append(rec)
 def submit(mode,h=None,indices=None,method=None,deps=()):
  argv=['sbatch','--parsable','--account=ms','--time=24:00:00','--signal=B:USR1@300','--chdir='+str(ROOT),
      '--job-name=sweepS_resume_'+mode+'_'+str(method or h),'--output='+str(ROOT/'logs/%x_%A_%a.out'),'--error='+str(ROOT/'logs/%x_%A_%a.err')]
  if h:
   argv+=['--partition='+('main' if h=='a40' else 'node1'),'--gres=gpu:'+('a40' if h=='a40' else 'bk')+':1','--cpus-per-task=8','--mem=48G',
       '--array='+','.join(map(str,indices))+'%'+str(limits[h])]
  else:argv+=['--partition=main','--cpus-per-task=2','--mem=12G']
  if deps:argv+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
  argv+=([str(HERE/'run.sh'),mode,h]+([method] if method else [])) if h else [str(ROOT/'run.sh'),'finalize','a40',method]
  job=subprocess.check_output(argv,text=True).strip().split(';')[0]
  rec['jobs'].append(dict(job=job,mode=mode,method=method,hardware=h,command=argv));c.atomic_json(ROOT/'submissions.json',records);print(mode,h,method,job,flush=True);return job
 prefix={}
 if any(p['method']=='interval' and any(p['groups'].values()) for p in plans):
  for h in limits:
   if policy['methods'][h]['interval']['batch']!=base['methods']['interval']['batch']:prefix[h]=submit('prefix',h,range(4))
 previous=[]
 for plan in plans:
  jobs=[]
  for h,indices in plan['groups'].items():
   if indices:jobs.append(submit('full',h,indices,plan['method'],previous+([prefix[h]] if plan['method']=='interval' and h in prefix else [])))
  previous=[submit('finalize',method=plan['method'],deps=jobs or previous)]
if __name__=='__main__':main()
