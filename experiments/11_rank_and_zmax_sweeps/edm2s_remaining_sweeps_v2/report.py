"""All-36 validation, durable reports, and strictly scoped post-evaluation cleanup."""
import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path
from collections import Counter
import common as c

METRICS=['fid','fid_official','fd_dinov2','precision','recall','kid_x1000','eca10','saturation','hpsv2_1']

def csv_write(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def validate(method,smoke=False):
    here=c.ROOT/method;output=c.IMAGE_ROOT/method;manifest=c.rows();metrics=[]
    selected=[c.tasks(method)[i] for i in [0,1,29]] if smoke else c.tasks(method)
    for task in selected:
        c.checkpoint_boundary()
        run=output/task['run'];work=here/('_smoke' if smoke else 'results')/task['run']
        config=json.loads((run/'config.json').read_text());payload=json.loads((work/'metrics.json').read_text())
        hps=json.loads((work/'hps.json').read_text());m=payload['metrics']
        assert config['status'] in (['smoke','complete'] if smoke else ['complete'])
        assert payload['protocol']['smoke_only']==smoke
        assert m['n_images']==(512 if smoke else 20000)
        assert hps['n_images']==(64 if smoke else 20000)
        for item in [payload,hps]:
            assert item['provenance']['config_sha256']==c.sha(run/'config.json')
            assert item['provenance']['manifest_sha256']==c.sha(c.ROOT/'shared_manifest.csv')
            assert item['provenance']['protocol_sha256']==c.sha(c.ROOT/'protocol.json')
        expected=manifest[:512] if smoke else manifest
        files=[run/r['image'] for r in expected]
        assert all(f.is_file() and f.stat().st_size>0 for f in files)
        if not smoke:
            assert len(list((run/'images').glob('*/*.png')))==20000
            assert Counter(p.parent.name for p in files)==Counter({f'class{i:04d}':20 for i in range(1000)})
        metadata=[(r['image'],p.stat().st_size,p.stat().st_mtime_ns) for r,p in zip(expected,files)]
        assert __import__('hashlib').sha256(json.dumps(metadata).encode()).hexdigest()==payload['provenance']['images_sha256']
        m=dict(m,hpsv2_1=hps['hpsv2_1']);assert all(math.isfinite(m[k]) for k in METRICS)
        for filename in ['inception_features.pt','dinov2_features.pt','pixels.npz','kid_subsets.npz','hpsv2_1.npz']:
            assert (work/filename).is_file() and (work/filename).stat().st_size>0
        metrics.append(m)
    return metrics

def finalize(method):
    report=c.ROOT/method/'report';report.mkdir(parents=True,exist_ok=True)
    complete=report/'cleanup_complete.json';planpath=report/'cleanup_plan.json'
    if complete.exists():return
    if not planpath.exists():
        metrics=validate(method);csv_write(report/'metrics.csv',metrics)
        baseline=metrics[0]
        csv_write(report/'baseline_deltas.csv',[dict(run=m['run'],n_pcs=m['n_pcs'],z_max=m['z_max'],
                  **{k:m[k]-baseline[k] for k in METRICS}) for m in metrics[1:]])
        # Preserve predetermined qualitative samples for every setting before deletion.
        sample_rows=[next(r for r in c.rows() if int(r['class_idx'])==ci) for ci in [0,1,9,100,250,500,750,999]]
        for task in c.tasks(method):
            for row in sample_rows:
                src=c.IMAGE_ROOT/method/task['run']/row['image']
                dest=report/'examples'/task['run']/Path(row['image']).name
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
                assert c.sha(src)==c.sha(dest)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        lookup={(m['n_pcs'],m['z_max']):m for m in metrics[1:]}
        for key in METRICS:
            fig,ax=plt.subplots(figsize=(7,4))
            for rank in range(1,6):ax.plot(c.ZS,[lookup[rank,z][key] for z in c.ZS],'-o',label=f'r={rank}')
            ax.axhline(baseline[key],ls='--',c='k',label='baseline');ax.legend();ax.set(xlabel='z_max',ylabel=key,title=f'EDM2-S {method}, balanced 20k')
            fig.tight_layout();fig.savefig(report/f'{key}.png',dpi=160);plt.close(fig)
        artifacts={str(f.relative_to(c.ROOT)):c.sha(f) for task in c.tasks(method)
            for f in (c.ROOT/method/'results'/task['run']).glob('*') if f.is_file()}
        c.atomic_json(report/'validation.json',dict(status='passed',completed=36,images_per_setting=20000,
                      protocol_sha256=c.sha(c.ROOT/'protocol.json'),artifacts=artifacts))
        # A durable validated plan permits recovery from a stop partway through deletion.
        c.atomic_json(planpath,dict(method=method,root=str(c.IMAGE_ROOT/method),runs=[t['run'] for t in c.tasks(method)],
            manifest_sha256=c.sha(c.ROOT/'shared_manifest.csv'),validation_sha256=c.sha(report/'validation.json'),
            authorization='User requested method-by-method evaluation followed by image deletion.',created=time.time()))
    plan=json.loads(planpath.read_text())
    assert plan['root']==str(c.IMAGE_ROOT/method) and plan['runs']==[t['run'] for t in c.tasks(method)]
    assert plan['manifest_sha256']==c.sha(c.ROOT/'shared_manifest.csv')
    assert plan['validation_sha256']==c.sha(report/'validation.json')
    validation=json.loads((report/'validation.json').read_text())
    assert validation['status']=='passed'
    for relative,expected in validation['artifacts'].items():assert c.sha(c.ROOT/relative)==expected
    deleted=0
    for name in plan['runs']:
        c.checkpoint_boundary();run=c.IMAGE_ROOT/method/name
        for row in c.rows():
            path=run/row['image']
            assert path.resolve().is_relative_to(c.IMAGE_ROOT.resolve()) and not path.is_symlink()
            if path.exists():path.unlink();deleted+=1
        c.atomic_json(report/'cleanup_progress.json',dict(last_run=name,deleted_this_session=deleted))
    c.atomic_json(complete,dict(status='complete',planned_images=720000,deleted_this_session=deleted,
                 retained='All metrics, per-image features/scores, manifests, configs, batch records, and eight examples per setting',time=time.time()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--method',choices=c.METHODS);a=p.parse_args()
    c.install_signals();c.check_protocol()
    if a.smoke:
        for method in c.METHODS:validate(method,True)
        c.atomic_json(c.ROOT/'smoke_validation.json',dict(status='passed',settings=12,protocol_sha256=c.sha(c.ROOT/'protocol.json')))
    else:
        assert a.method;finalize(a.method)

if __name__=='__main__':main()
