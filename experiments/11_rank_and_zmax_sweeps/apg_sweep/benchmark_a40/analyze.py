"""Measured whole-setting scheduling proposal; does not change Slurm jobs."""
import heapq
import json
import statistics
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import common as c

def simulate(bk, a40, n_a40, bk_overhead=300, a40_overhead=420):
    # Existing three methods stay on their currently assigned Blackwell GPUs.
    q=[((20000-v['generated'])/v['rate']+bk_overhead,i) for i,v in enumerate(bk)]
    heapq.heapify(q)
    for _ in range(33-n_a40):
        finish,i=heapq.heappop(q)
        heapq.heappush(q,(finish+20000/bk[i]['rate']+bk_overhead,i))
    qa=[(0.,i) for i in range(8)];heapq.heapify(qa)
    for _ in range(n_a40):
        finish,i=heapq.heappop(qa)
        heapq.heappush(qa,(finish+20000/a40[i]+a40_overhead,i))
    tb=max(t for t,_ in q)/3600;ta=max(t for t,_ in qa)/3600
    return dict(a40_methods=n_a40,blackwell_methods=36-n_a40,
                blackwell_hours=tb,a40_hours=ta,total_hours=max(tb,ta))

def main():
    records=[json.loads((ROOT/'benchmark_a40'/f'worker_{i}'/'benchmark.json').read_text()) for i in range(8)]
    a40=[r['progress']['images_per_second'] for r in records]
    bk=[]
    for t in c.tasks()[:3]:
        run=c.OUT/t['run'];p=json.loads((run/'progress.json').read_text())
        bk.append(dict(run=t['run'],rate=p['images_per_second'],generated=len(list((run/'images').glob('*/*.png')))))
    options=[simulate(bk,a40,n) for n in range(34)]
    best=min(options,key=lambda r:r['total_hours'])
    # Interleave ranks and zmax values to avoid assigning one entire rank to a GPU architecture.
    selected=[3,5,8,10,12,15,16,18,20,22,24,26,28,30,33,35]
    assert best['a40_methods']==len(selected),best
    comparisons=[]
    for worker,task in [(0,2),(1,1)]:
        name=c.tasks()[task]['run']
        run=c.OUT/'_benchmarks/a40_20261006'/f'worker_{worker}'/name
        mae=[]; exact=0
        for row in c.rows()[:256]:
            with Image.open(run/row['image']) as im:a=np.array(im,dtype=np.float32)
            with Image.open(c.OUT/name/row['image']) as im:b=np.array(im,dtype=np.float32)
            mae.append(float(np.abs(a-b).mean()/255));exact+=int(np.array_equal(a,b))
        ap=np.load(ROOT/'benchmark_a40'/f'worker_{worker}'/'_smoke'/name/'pixels.npz')['pixel_metrics']
        bp=np.load(ROOT/'_smoke'/name/'pixels.npz')['pixel_metrics'][:256]
        eca=lambda x:float(np.maximum(x[:,0]+x[:,1]-.1,0).mean())
        comparisons.append(dict(run=name,n=256,exact_images=exact,mean_pixel_mae_0to1=statistics.mean(mae),
            p95_pixel_mae_0to1=float(np.quantile(mae,.95)),eca_a40=eca(ap),eca_blackwell=eca(bp),
            hsv_a40=float(ap[:,2].mean()),hsv_blackwell=float(bp[:,2].mean())))
    plan=dict(status='awaiting_user_approval',created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        benchmark_job='61350',benchmark_images=2048,blackwell=bk,a40_rates=a40,
        full_setting_overhead_assumptions_seconds={'blackwell':300,'a40':420},
        original=options[0],proposed=best,all_options=options,hardware_comparison=comparisons,
        transfer_indices=selected,transfer_tasks=[dict(array_index=i,**c.tasks()[i]) for i in selected],
        keep_indices=[i for i in range(36) if i not in selected],
        migration_steps=['Confirm selected original elements still PENDING.',
            'Hold selected pending elements; keep running 0,1,2 unchanged.',
            'Submit held A40 array with selected indices, concurrency 8, same run.sh full and batch32.',
            'Update report job dependency to afterany of both arrays.',
            'Cancel only the selected held Blackwell elements; verify cancellation.',
            'Release A40 array; verify eight workers and unchanged seeds/protocol.'],
        note='Whole-setting scheduling, no image sharding. Runtime estimates exclude queue wait; overhead is an allowance, not a full20k A40 measurement.')
    c.atomic_json(ROOT/'benchmark_a40/migration_plan.json',plan)
    print(json.dumps({k:plan[k] for k in ['blackwell','a40_rates','original','proposed','transfer_indices','hardware_comparison']},indent=2))
    print('Options',json.dumps([options[n] for n in [8,16,17,20,24]],indent=2))

if __name__=='__main__':main()
