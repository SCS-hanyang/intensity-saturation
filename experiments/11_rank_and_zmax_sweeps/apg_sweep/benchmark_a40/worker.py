"""Isolated hardware benchmark using unchanged production generation/evaluation."""
import argparse
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import common as c

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);a=p.parse_args()
    work=ROOT/'benchmark_a40'/f'worker_{a.worker}'
    work.mkdir(parents=True,exist_ok=True)
    for name in ['shared_manifest.csv','protocol.json']:
        shutil.copyfile(ROOT/name,work/name)
    # Keep every benchmark file outside production method directories and results.
    c.HERE=work
    c.OUT=c.OUT/'_benchmarks'/'a40_20261006'/f'worker_{a.worker}'
    task=1 if a.worker%2 else 2  # rank5/z1 and rank1/z3, fixed published seeds
    start=time.time()
    sys.argv=[str(ROOT/'generate.py'),'--task',str(task),'--limit','256']
    runpy.run_path(str(ROOT/'generate.py'),run_name='__main__')
    generation_wall=time.time()-start
    run=c.OUT/c.tasks()[task]['run']
    progress=json.loads((run/'progress.json').read_text())
    start=time.time()
    sys.argv=[str(ROOT/'evaluate.py'),'--task',str(task),'--smoke']
    runpy.run_path(str(ROOT/'evaluate.py'),run_name='__main__')
    evaluation_wall=time.time()-start
    config=json.loads((run/'config.json').read_text())
    result=json.loads((work/'_smoke'/c.tasks()[task]['run']/'metrics.json').read_text())
    c.atomic_json(work/'benchmark.json',dict(worker=a.worker,task=task,
        gpu=config['env']['gpu'],progress=progress,generation_wall_seconds=generation_wall,
        evaluation_wall_seconds=evaluation_wall,evaluation_kernel_seconds=result['env']['seconds'],
        output=str(run),completed_at=time.strftime('%Y-%m-%d %H:%M:%S'),slurm_job=os.getenv('SLURM_JOB_ID')))

if __name__=='__main__':
    main()
