"""File-locked tasks shared by any number of workers; no GPU-count barrier."""
import fcntl,json
from pathlib import Path

class Queue:
    def __init__(self,root,signature):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.signature=signature
    def done(self,name):
        p=self.root/(name+'.done.json')
        if not p.exists():return False
        data=json.loads(p.read_text())
        if data['signature']!=self.signature:raise RuntimeError('Task belongs to another protocol: '+name)
        return True
    def claim(self,name):
        if self.done(name):return None
        lock=(self.root/(name+'.lock')).open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:lock.close();return None
        if self.done(name):lock.close();return None
        return lock
    def finish(self,name,metadata):
        import os
        p=self.root/(name+'.done.json');tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(dict(metadata,signature=self.signature),indent=2)+'\n');tmp.replace(p)

def plan(done,stages,shards,convergence):
    """Pure dependency planner, deliberately independent of active worker count."""
    if not done('preflight'):return 'preflight',['preflight']
    accepted=None
    for n in stages:
        names=[f'encode_{n}_{i}' for i in range(shards)]
        if not all(done(x) for x in names):return f'encoding_{n}',[x for x in names if not done(x)]
        names=[f'moments_{n}_{p}' for p in ['full','even','odd']]
        if not all(done(x) for x in names):return f'moments_{n}',[x for x in names if not done(x)]
        name=f'convergence_{n}'
        if not done(name):return f'convergence_{n}',[name]
        if convergence(n)['passed']:accepted=n;break
    if accepted is None:return 'threshold_not_met',[]
    names=[f'generate_{i}' for i in range(shards)]
    if not all(done(x) for x in names):return 'generation',[x for x in names if not done(x)]
    if not done('finalize'):return 'finalize',['finalize']
    names=[f'evaluate_{part}' for part in ['core','dino','hps']]
    if not all(done(x) for x in names):return 'evaluation',[x for x in names if not done(x)]
    if not done('report'):return 'report',['report']
    return 'complete',[]
