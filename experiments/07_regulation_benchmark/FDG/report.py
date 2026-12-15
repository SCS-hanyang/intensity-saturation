"""Validate final 50k results; produce per-setting and aggregate comparisons."""
import argparse
import csv
import json
import numpy as np
import fdg_common as c

def collect(task):
    name=task['run']; run=c.OUT/name
    quality=json.loads((c.HERE/'results'/name/'metrics_50k.json').read_text())
    extra=json.loads((c.HERE/'results'/f'{name}.json').read_text())
    config=json.loads((run/'config.json').read_text())
    assert config['status']=='complete' and config['task']==task
    assert quality['n_generated']==extra['n']==50000
    assert quality['stage']=='50k' and not extra['smoke_only']
    assert quality['manifest_sha256']==c.sha(c.HERE/'shared_manifest.csv')
    assert len(list((run/'images').glob('*/*.png')))==50000
    result=dict(**task,n=50000,fid=quality['fid'],fd_dinov2=extra['fd_dinov2'],
                eca10=extra['ECA@10'],precision=quality['precision'],recall=quality['recall'],
                hpsv2_1=quality['hpsv2_1'])
    assert all(np.isfinite(result[k]) for k in ['fid','fd_dinov2','eca10','precision','recall','hpsv2_1'])
    c.atomic_json(c.HERE/'results'/name/'complete.json',result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int);a=p.parse_args()
    if a.task is not None:
        print(json.dumps(collect(c.tasks()[a.task])));return
    rows=[]; errors={}
    for task in c.tasks():
        try: rows.append(collect(task))
        except Exception as exc: errors[task['run']]=repr(exc)
    c.atomic_json(c.HERE/'validation.json',dict(complete=not errors,completed=[r['run'] for r in rows],errors=errors))
    if errors:
        print(json.dumps(errors)); raise SystemExit('Some FDG settings failed or remain incomplete; see validation.json')
    with (c.HERE/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    baseline=rows[1]
    c.atomic_json(c.HERE/'comparison.json',dict(results=rows,ours_minus_fdg14={
        k:rows[2][k]-baseline[k] for k in ['fid','fd_dinov2','eca10','precision','recall','hpsv2_1']}))
    text='| Setting | FID ↓ | FD-DINOv2 ↓ | ECA@10 ↓ | Precision ↑ | Recall ↑ | HPSv2.1 ↑ |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in rows:
        text+='| '+r['run']+' | '+' | '.join(f'{r[k]:.6f}' for k in ['fid','fd_dinov2','eca10','precision','recall','hpsv2_1'])+' |\n'
    (c.HERE/'comparison.md').write_text(text)
    print(text)

if __name__=='__main__':main()
