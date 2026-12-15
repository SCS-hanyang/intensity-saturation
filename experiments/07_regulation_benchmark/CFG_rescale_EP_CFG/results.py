"""Validated pilot selection and final paired comparisons."""
import argparse
import csv
import json
import math
import experiment as c

METRICS=['fid','fd_dinov2','eca10','precision','recall','hpsv2_1']

def validate_images(stage,task):
    run=c.run_dir(stage,task);values=c.rows(stage)
    config=json.loads((run/'config.json').read_text())
    assert config['identity']['task']==task
    assert config['identity']['protocol_sha256']==c.sha(c.HERE/'protocol.json')
    if stage=='full': assert config['identity']['selection_sha256']==c.sha(c.HERE/'selection.json')
    nshards=1 if stage=='pilot' else 3
    for shard in range(nshards):
        record=json.loads((run/f'shard{shard}.json').read_text())
        assert record['complete'] and record['identity_sha256']==config['config_hash']
    assert len(list((run/'images').glob('*/*.png')))==len(values)
    assert all((run/r['image']).is_file() for r in values)
    assert c.sha(run/'manifest.csv')==c.sha(c.manifest(stage))

def collect(stage,task):
    validate_images(stage,task);name=task['run'];root=c.HERE/stage/'results'
    q=json.loads((root/name/'metrics.json').read_text());d=json.loads((root/f'{name}.json').read_text())
    expected=5000 if stage=='pilot' else 50000
    assert q['n_generated']==d['n']==expected and not d['smoke_only']
    assert q['stage']==d['stage']==stage and q['manifest_sha256']==c.sha(c.manifest(stage))
    row=dict(**task,n=expected,fid=q['fid'],fd_dinov2=d['fd_dinov2'],eca10=d['ECA@10'],
             precision=q['precision'],recall=q['recall'],hpsv2_1=q['hpsv2_1'])
    assert all(math.isfinite(row[k]) for k in METRICS)
    return row

def write_table(stage,rows):
    root=c.HERE/stage
    # Heterogeneous method parameters are retained in JSON; CSV includes their union.
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (root/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    c.atomic_json(root/'comparison.json',rows)
    text='| Setting | FID ↓ | FD-DINOv2 ↓ | ECA@10 ↓ | Precision ↑ | Recall ↑ | HPSv2.1 ↑ |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for row in rows:text+='| '+row['run']+' | '+' | '.join(f'{row[k]:.6f}' for k in METRICS)+' |\n'
    (root/'comparison.md').write_text(text)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['validate','select','report'])
    p.add_argument('--stage',choices=['pilot','full']);p.add_argument('--task',type=int);a=p.parse_args()
    if a.action=='validate':
        validate_images(a.stage,c.tasks(a.stage)[a.task]);print('Images complete and consistent');return
    c.check_protocol()
    stage='pilot' if a.action=='select' else 'full'
    try:
        rows=[collect(stage,task) for task in c.tasks(stage)]
    except Exception as exc:
        c.atomic_json(c.HERE/stage/'validation.json',dict(complete=False,error=repr(exc)))
        raise
    write_table(stage,rows)
    if a.action=='select':
        candidates=[r for r in rows if r['kind']=='rescale']
        # Primary criterion chosen by user; FID then phi=0.7 only break exact ties.
        winner=min(candidates,key=lambda r:(r['fd_dinov2'],r['fid'],-r['phi']))
        selection=dict(criterion='fd_dinov2',tie_break=['fid','prefer phi=0.7'],phi=winner['phi'],
                       selected_run=winner['run'],pilot_results=rows,
                       pilot_manifest_sha256=c.sha(c.manifest('pilot')),
                       protocol_sha256=c.sha(c.HERE/'protocol.json'))
        c.immutable_json(c.HERE/'selection.json',selection)
        for task in c.finals():c.immutable_json(c.HERE/'settings'/f'{task["run"]}.json',task)
        measurements={}
        for task in c.pilots():
            run=c.run_dir('pilot',task)
            record=json.loads((run/'shard0.json').read_text())
            sizes=[p.stat().st_size for p in (run/'images').glob('*/*.png')]
            measurements[task['run']]=dict(images_per_second=record.get('generated_this_session',0)/max(record.get('seconds',0),1e-9),
                                          mean_png_bytes=sum(sizes)/len(sizes))
        chosen=[winner['run'],'pilot_epcfg_p45_p55']
        rates=[measurements[name]['images_per_second'] for name in chosen]
        if all(rate>0 for rate in rates):
            gpu_hours=sum(2*50000/rate/3600 for rate in rates)
            image_bytes=sum(2*50000*measurements[name]['mean_png_bytes'] for name in chosen)
            c.atomic_json(c.HERE/'pilot'/'runtime_estimate.json',dict(measurements=measurements,
                full_generation_gpu_hours=gpu_hours,full_generation_wall_hours_3gpus=gpu_hours/3,
                full_image_GB=image_bytes/1e9,
                note='Extrapolation from pilot; excludes queue, evaluations, load time and Ours overhead.'))
        print('FROZEN PHI',winner['phi'],'FD-DINOv2',winner['fd_dinov2'])
    else:
        delta={name:{k:rows[ours][k]-rows[base][k] for k in METRICS}
               for name,base,ours in [('rescale',0,1),('epcfg',2,3)]}
        c.atomic_json(c.HERE/'full'/'deltas_ours_minus_baseline.json',delta)
        c.atomic_json(c.HERE/'full'/'validation.json',dict(complete=True,n_runs=4,n_images=200000))
        print(json.dumps(delta))

if __name__=='__main__':main()
