"""Select measured batches, rebalance pending settings, and expand to A40 x4 + BK x3."""
import datetime,json,subprocess,sys,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));import common as c
LIMITS={'a40':4,'blackwell':3}

def cmd(args):return subprocess.check_output(args,text=True).strip()
def queue():
 return [line.split('|') for line in cmd(['squeue','-h','-r','-u','user','-o','%F|%i|%T']).splitlines()]

def allocation(indices,running,rates,remaining,allowed=None):
 loads={h:[0.]*n for h,n in LIMITS.items()};groups={h:[] for h in LIMITS}
 for h in LIMITS:
  for i,job in enumerate(j for j in running if j['hardware']==h):
   loads[h][i]=remaining[job['task']]/rates[h]
 for index in sorted(indices,key=lambda i:remaining[i],reverse=True):
  hardware,slot=min(((h,i) for h in LIMITS for i in range(LIMITS[h]) if allowed is None or h in allowed[index]),
       key=lambda hi:loads[hi[0]][hi[1]]+remaining[index]/rates[hi[0]])
  groups[hardware].append(index);loads[hardware][slot]+=remaining[index]/rates[hardware]
 return {h:sorted(v) for h,v in groups.items()}

def make_policy():
 base=json.loads((ROOT/'selection.json').read_text());chosen={h:{} for h in LIMITS};evidence={}
 for profile in ['bk_base','bk_large','a40_large']:
  assert (HERE/profile/'complete.json').exists(),profile
 for h in LIMITS:
  for method in c.METHODS:
   initial=base['methods'][method]
   fallback_rate=initial['images_per_second']
   if h=='blackwell':
    fresh=json.loads((HERE/'bk_base'/f'{method}.json').read_text())
    assert fresh['status']=='measured','Current Blackwell batch failed runtime check'
    fallback_rate=fresh['images_per_second']
   options=[dict(batch=initial['batch'],images_per_second=fallback_rate,
       source='Existing approved selection and destination validation',changed_batch=False)]
   seen=[]
   for profile in (['a40_large'] if h=='a40' else ['bk_base','bk_large']):
    record=HERE/profile/f'{method}.json'
    if not record.exists():continue
    m=json.loads(record.read_text());entry=dict(profile=profile,measurement=m,accepted=False)
    if m['status']=='measured':
     visual=HERE/profile/f'{method}_visual.json';v=json.loads(visual.read_text())
     entry.update(accepted=v['passed'],visual=v)
     if v['passed']:options.append(dict(batch=m['batch'],images_per_second=m['images_per_second'],
         source=str(record),source_sha256=c.sha(record),visual_file=str(visual),visual_sha256=c.sha(visual),
         changed_batch=m['batch']!=initial['batch']))
    seen.append(entry)
   chosen[h][method]=max(options,key=lambda x:x['images_per_second']);evidence[h+'_'+method]=seen
 return dict(methods=chosen,evidence=evidence,concurrency=LIMITS,
       protocol_sha256=c.sha(ROOT/'protocol.json'),base_selection_sha256=c.sha(ROOT/'selection.json'),
       runner_sha256={name:c.sha(HERE/name) for name in ['runner.py','run.sh']},
       policy='Fastest measured eligible candidate; existing runs retain their committed batch. Same 2% paired-change screen.',
       coverage='128 paired images at rank5/zmax1; finite screen, not a full-distribution equivalence claim.')

def main():
 assert not (HERE/'placement.json').exists(),'Transition already attempted; inspect durable state before recovery'
 c.check_protocol();assert (ROOT/'smoke_validation.json').exists()
 policy=make_policy();c.atomic_json(HERE/'policy.json',policy)
 previous=json.loads((ROOT/'operations/blackwell_one_20261106/switch_state.json').read_text())['plans']
 old_parents={j for p in previous for j in p['replacement_jobs']}
 records=json.loads((ROOT/'submissions.json').read_text())
 assert old_parents <= {str(j['job']) for r in records for j in r['jobs']}
 pending=[j for parent,j,state in queue() if parent in old_parents and state=='PENDING']
 if pending:subprocess.run(['scontrol','hold',*pending],check=True)
 rows=queue();plans=[]
 assert all(status in ['PENDING','RUNNING','COMPLETING','CONFIGURING'] for parent,job,status in rows if parent in old_parents), 'Unexpected old job state'
 for p in previous:
  method=p['method'];running=[]
  parent_hardware=dict(zip(p['replacement_jobs'],['a40','blackwell']))
  for parent,job,status in rows:
   if parent in parent_hardware and status in ['RUNNING','COMPLETING','CONFIGURING']:
    running.append(dict(id=job,task=int(job.split('_')[1]),hardware=parent_hardware[parent]))
  complete=[];remaining={}
  for i,task in enumerate(c.tasks(method)):
   result=ROOT/method/'results'/task['run'];run=c.IMAGE_ROOT/method/task['run']
   if (result/'metrics.json').exists() and (result/'hps.json').exists():complete.append(i)
   progress=json.loads((run/'progress.json').read_text()) if (run/'progress.json').exists() else {}
   remaining[i]=max(0,20000-progress.get('total_present',0))+1000 # conservative evaluation allowance
  active={j['task'] for j in running};indices=set(range(36))-active-set(complete)
  groups=allocation(indices,running,{h:policy['methods'][h][method]['images_per_second'] for h in LIMITS},remaining)
  assert set(groups['a40']).isdisjoint(groups['blackwell'])
  assert set(groups['a40']+groups['blackwell'])|active|set(complete)==set(range(36))
  plans.append(dict(method=method,finalizer=p['finalizer'],dependency=p['dependency'],groups=groups,
      running=running,complete=complete,replacement={}))
 state=dict(status='prepared',plans=plans,old_pending=pending,new_jobs=[],concurrency=LIMITS)
 record=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),hardware='a40x4_blackwellx3',jobs=[])
 records.append(record)
 def save():
  c.atomic_json(HERE/'placement.json',state);c.atomic_json(ROOT/'submissions.json',records)
 save()
 def submit(mode,h,array,method=None,deps=()):
  argv=['sbatch','--parsable','--hold','--account=ms','--partition='+('main' if h=='a40' else 'node1'),
       '--gres=gpu:'+('a40' if h=='a40' else 'bk')+':1','--cpus-per-task=8','--mem=48G',
       '--time=24:00:00','--signal=B:USR1@300','--job-name=sweepS_7_'+mode+'_'+(method or '')+'_'+h,
       '--chdir='+str(ROOT),'--output='+str(ROOT/'logs/%x_%A_%a.out'),'--error='+str(ROOT/'logs/%x_%A_%a.err'),'--array='+array]
  if deps:argv+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
  argv += [str(HERE/'run.sh'),mode,h]
  if method:argv.append(method)
  job=cmd(argv).split(';')[0];record['jobs'].append(dict(job=job,mode=mode,method=method,hardware=h,command=argv));state['new_jobs'].append(job);save();return job
 prefix={}
 for h in LIMITS:
  if policy['methods'][h]['interval']['batch']!=json.loads((ROOT/'selection.json').read_text())['methods']['interval']['batch']:
   slots=LIMITS[h]-sum(j['hardware']==h for j in plans[0]['running']);assert slots>=1
   prefix[h]=submit('prefix',h,'0-3%'+str(slots))
 state['prefix']=prefix;save()
 for plan in plans:
  for h,indices in plan['groups'].items():
   if not indices:continue
   # Completed smoke validation is retained on disk; its Slurm ID may be purged.
   deps=[] if plan['method']=='interval' else [plan['dependency']]
   if plan['method']=='interval' and h in prefix:deps.append(prefix[h])
   slots=LIMITS[h]-sum(j['hardware']==h for j in plan['running']);assert slots>=1
   job=submit('full',h,','.join(map(str,indices))+'%'+str(slots),plan['method'],deps)
   plan['replacement'][h]=job;save()
 for plan in plans:
  deps=list(plan['replacement'].values())+[j['id'] for j in plan['running']]
  assert deps
  cmd(['scontrol','update','JobId='+plan['finalizer'],'Dependency=afterok:'+':'.join(deps)])
 state['status']='dependencies_rewired';save()
 # Cancel queued elements only: all original running tasks retain their exact batch/config.
 currently_pending={job for parent,job,status in queue() if parent in old_parents and status=='PENDING'}
 assert currently_pending<=set(pending)
 if currently_pending:cmd(['scancel',*sorted(currently_pending)])
 state['status']='pending_replaced';save()
 cmd(['scontrol','release',*state['new_jobs']])
 controller=['sbatch','--parsable','--account=ms','--partition=main','--cpus-per-task=1','--mem=1G','--time=24:00:00',
      '--job-name=sweepS_7_capacity','--output='+str(HERE/'capacity_%j.out'),'--error='+str(HERE/'capacity_%j.err'),
      '--wrap=python3 '+str(HERE/'control.py')]
 job=cmd(controller).split(';')[0];record['jobs'].append(dict(job=job,mode='capacity_controller',method=None,command=controller))
 state.update(status='active',controller=job);save()
 with tarfile.open(HERE/'execution_snapshot.tar.gz','w:gz') as archive:
  for path in sorted(HERE.glob('*.py'))+sorted(HERE.glob('*.sh'))+[HERE/'policy.json',HERE/'placement.json']:
   archive.add(path,arcname=path.name)
 print(json.dumps(dict(policy=policy['methods'],placement=state),indent=2),flush=True)
if __name__=='__main__':main()
