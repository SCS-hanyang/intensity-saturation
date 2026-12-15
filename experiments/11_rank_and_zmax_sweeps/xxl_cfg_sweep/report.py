"""Validate complete 36-run sweep and publish paired deltas and heatmaps."""
import csv,json
import common as c
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    records=[]; errors=[]; manifest=c.rows()
    for task in c.tasks():
        try:
            run=c.OUT/task['run']; work=c.HERE/'results'/task['run']
            cfg=json.loads((run/'config.json').read_text()); assert cfg['status']=='complete'
            assert len(list((run/'images').glob('*/*.png')))==20000
            assert all((run/r['image']).is_file() for r in manifest)
            obj=json.loads((work/'metrics.json').read_text()); hps=json.loads((work/'hps.json').read_text())
            for p in [obj['provenance'],hps['provenance']]:
                assert p['protocol_sha256']==c.sha(c.HERE/'protocol.json')
                assert p['config_sha256']==c.sha(run/'config.json')
                assert p['manifest_sha256']==c.sha(c.HERE/'shared_manifest.csv')
            row=obj['metrics']; assert row['n_images']==hps['n_images']==20000
            row.update(hpsv2_1=hps['hpsv2_1']); records.append(row)
        except Exception as e: errors.append(dict(run=task['run'],error=repr(e)))
    out=c.HERE/'report'; out.mkdir(exist_ok=True)
    c.atomic_json(out/'validation.json',dict(status='passed' if len(records)==36 and not errors else 'incomplete',completed=len(records),errors=errors))
    assert len(records)==36 and not errors, errors
    def write(name,data):
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    write('metrics.csv',records)
    metrics=['precision','fd_dinov2','fid','saturation','eca10','recall','hpsv2_1','kid_x1000']
    baseline=records[0]
    write('paired_deltas.csv',[dict(run=r['run'],n_pcs=r['n_pcs'],z_max=r['z_max'],**{m:r[m]-baseline[m] for m in metrics}) for r in records[1:]])
    ranked=sorted(records[1:],key=lambda r:(-r['precision'],r['fd_dinov2'],r['fid'],r['saturation'],r['eca10'],-r['recall']))
    write('ranking.csv',[dict(rank=i+1,**r) for i,r in enumerate(ranked)])
    fig,axes=plt.subplots(2,4,figsize=(20,8),constrained_layout=True)
    for ax,m in zip(axes.flat,metrics):
        vals=np.array([[next(t[m] for t in records[1:] if t['n_pcs']==r and t['z_max']==z) for z in c.ZS] for r in range(1,6)])
        im=ax.imshow(vals,aspect='auto'); ax.set_xticks(range(7),c.ZS); ax.set_yticks(range(5),range(1,6)); ax.set_xlabel('z_max'); ax.set_ylabel('r'); ax.set_title(f'{m} (CFG: {baseline[m]:.5g})'); fig.colorbar(im,ax=ax)
    fig.suptitle('EDM2-XXL, CFG w=2, paired balanced 20k')
    fig.savefig(out/'heatmaps.png',dpi=180); fig.savefig(out/'heatmaps.pdf')
    print('REPORT COMPLETE',out,flush=True)
if __name__=='__main__': main()
