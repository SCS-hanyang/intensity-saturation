"""Validate completed runs; publish tables, plots, and fixed-seed image panels."""
import argparse
import csv
import json
import time
from collections import Counter
import common as c
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

METRICS = [('fid','FID'),('fd_dinov2','FD DINOv2'),('kid_x1000','KID x1000'),
           ('precision','Precision'),('recall','Recall'),('eca10','ECA@10'),('saturation','HSV saturation')]

def write_csv(path, rows):
    if not rows:
        return
    with path.open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--partial',action='store_true'); a=p.parse_args()
    report = c.HERE/'report'; report.mkdir(exist_ok=True)
    manifest = c.rows()
    complete = []; missing = []; errors = []
    for task in c.tasks():
        run = c.OUT/task['run']; result = c.HERE/'results'/task['run']/'metrics.json'
        if not result.exists():
            missing.append(task['run']); continue
        try:
            payload = json.loads(result.read_text()); m=payload['metrics']
            assert not payload['protocol']['smoke_only'] and m['n_images']==20000
            config = json.loads((run/'config.json').read_text())
            assert config['status']=='complete'
            assert c.sha(run/'manifest.csv')==c.sha(c.HERE/'shared_manifest.csv')
            assert payload['provenance']['config_sha256']==c.sha(run/'config.json')
            assert payload['provenance']['protocol_sha256']==c.sha(c.HERE/'protocol.json')
            files=list((run/'images').glob('*/*.png'))
            assert len(files)==20000 and all((run/r['image']).is_file() for r in manifest)
            assert Counter(f.parent.name for f in files)==Counter({f'class{i:04d}':20 for i in range(1000)})
            metadata = [(r['image'],(run/r['image']).stat().st_size,(run/r['image']).stat().st_mtime_ns) for r in manifest]
            assert __import__('hashlib').sha256(json.dumps(metadata).encode()).hexdigest()==payload['provenance']['images_sha256']
            assert all(size>0 for _,size,_ in metadata)
            complete.append(m)
        except Exception as exc:
            errors.append({'run':task['run'],'error':repr(exc)})
    c.atomic_json(report/'validation.json',dict(status='passed' if len(complete)==36 and not errors else 'incomplete',
        complete=len(complete),expected=36,missing=missing,errors=errors,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        checks='20k files, 1000 x20, exact manifest, image metadata, completed decoding during feature extraction, provenance'))
    write_csv(report/'metrics.csv',complete)
    if len(complete)!=36 or errors:
        print('INCOMPLETE',len(complete),missing,errors,flush=True)
        if not a.partial:
            raise SystemExit(1)
        return
    baseline=next(m for m in complete if m['run']=='cfgpp_lam1p22_only')
    grid=sorted([m for m in complete if m['n_pcs']],key=lambda m:(m['n_pcs'],m['z_max']))
    write_csv(report/'delta_vs_cfgpp_lam1p22_only.csv',[dict(run=m['run'],n_pcs=m['n_pcs'],z_max=m['z_max'],
        **{k:m[k]-baseline[k] for k,_ in METRICS}) for m in grid])
    historical = list(csv.DictReader((c.OLD/'results/metrics.csv').open()))
    lookup_cfg = {(int(m['n_pcs']),float(m['z_max'])):m for m in historical}
    comparison=[]
    for m in grid:
        old=lookup_cfg[m['n_pcs'],float(m['z_max'])]
        comparison.append(dict(run=m['run'],n_pcs=m['n_pcs'],z_max=m['z_max'],
            **{f'{k}_{method}':(m[k] if method=='cfgpp' else float(old[k]) if method=='cfg' else m[k]-float(old[k]))
               for k,_ in METRICS for method in ['cfgpp','cfg','delta']}))
    write_csv(report/'comparison_with_cfg.csv',comparison)
    apg_rows=list(csv.DictReader((c.HERE.parent/'apg_sweep/report/metrics.csv').open()))
    apg_lookup={(int(r['n_pcs']),float(r['z_max'])):r for r in apg_rows if int(r['n_pcs'])}
    write_csv(report/'comparison_with_apg.csv',[dict(run=m['run'],n_pcs=m['n_pcs'],z_max=m['z_max'],
        **{f'{k}_{method}':(m[k] if method=='cfgpp' else float(apg_lookup[m['n_pcs'],float(m['z_max'])][k])
           if method=='apg' else m[k]-float(apg_lookup[m['n_pcs'],float(m['z_max'])][k]))
           for k,_ in METRICS for method in ['cfgpp','apg','delta']}) for m in grid])
    ranked=sorted(complete,key=lambda m:(-m['precision'],m['fd_dinov2'],m['fid'],m['saturation'],m['eca10'],-m['recall']))
    write_csv(report/'ranking_precision_first.csv',[dict(priority_rank=i+1,**m) for i,m in enumerate(ranked)])
    lookup={(m['n_pcs'],m['z_max']):m for m in grid}
    plotdir=report/'plots'; plotdir.mkdir(exist_ok=True)
    for key,label in METRICS:
        for orientation in ['rank','zmax']:
            fig,ax=plt.subplots(figsize=(7,4.5))
            if orientation=='rank':
                for z in c.ZS:
                    ax.plot(range(1,6),[lookup[r,z][key] for r in range(1,6)],'o-',label=f'z={z:g}')
                ax.set_xlabel('r'); ax.set_xticks(range(1,6))
            else:
                for r in range(1,6):
                    ax.plot(c.ZS,[lookup[r,z][key] for z in c.ZS],'o-',label=f'r={r}')
                ax.set_xlabel('z_max'); ax.set_xticks(c.ZS)
            ax.axhline(baseline[key],ls='--',color='black',label='CFG++ only')
            ax.set_ylabel(label);ax.set_title('EDM2-S CFG++ lambda=1.22, balanced 20k');ax.legend(fontsize=8);ax.grid(alpha=.2)
            fig.tight_layout()
            for ext in ['png','pdf']:fig.savefig(plotdir/f'{orientation}_{key}.{ext}',dpi=160)
            plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4.5))
        vals=np.array([[lookup[r,z][key] for z in c.ZS] for r in range(1,6)])
        im=ax.imshow(vals,aspect='auto');fig.colorbar(im,ax=ax,label=label)
        ax.set_xticks(range(7),[f'{z:g}' for z in c.ZS]);ax.set_yticks(range(5),range(1,6))
        ax.set_xlabel('z_max');ax.set_ylabel('r');ax.set_title(label)
        for y in range(5):
            for x in range(7):ax.text(x,y,f'{vals[y,x]:.4g}',ha='center',va='center',fontsize=8,color='white')
        fig.tight_layout();fig.savefig(plotdir/f'heatmap_{key}.png',dpi=160);plt.close(fig)
    # Fixed classes and first selected seed, chosen before viewing results.
    panels=report/'panels';panels.mkdir(exist_ok=True)
    selected_methods=['cfgpp_lam1p22_only','cfgpp_lam1p22_cubic_pcs0-0_z1','cfgpp_lam1p22_cubic_pcs0-4_z1','cfgpp_lam1p22_cubic_pcs0-4_z2','cfgpp_lam1p22_cubic_pcs0-4_z3']
    for ci in [0,1,9,100,250,500,750,999]:
        row=next(r for r in manifest if int(r['class_idx'])==ci)
        canvas=Image.new('RGB',(256*len(selected_methods),290),'white');draw=ImageDraw.Draw(canvas)
        for i,name in enumerate(selected_methods):
            with Image.open(c.OUT/name/row['image']) as image:
                canvas.paste(image.resize((256,256)),(i*256,30))
            draw.text((i*256+4,4),name.replace('cfgpp_lam1p22_cubic_pcs','rPC='),fill='black')
        canvas.save(panels/f'class{ci:04d}_seed{int(row["noise_seed"]):05d}.png')
    lines=['# CFG++ rank and zmax sweep','',
        'EDM2-S, CFG++ lambda=1.22, 36 methods x20,000 images; same class/seed pairs as the CFG cubic sweep.',
        'All methods use the same real20k reference. KID error is subset SD, not a confidence interval.',
        '', '| Method | FID | FD DINOv2 | KID x1000 | Precision | Recall | ECA@10 | HSV S |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in [baseline,*grid]:lines.append('| '+m['run']+' | '+' | '.join(f'{m[k]:.5f}' for k,_ in METRICS)+' |')
    (report/'summary.md').write_text('\n'.join(lines)+'\n')
    (report/'comparison_note.txt').write_text('CFG++ uses DDIM 32 steps; historical CFG/APG use Heun 32 steps. Cross-method comparisons compare full sampling methods. All cubic grids share the same 20k class/seed pairs.\nPriority: precision descending, FD-DINO ascending, FID ascending, saturation ascending, ECA ascending, recall descending.\n')
    print('COMPLETE: 36 methods validated; tables, plots, and paired panels published.',flush=True)

if __name__=='__main__':
    main()
