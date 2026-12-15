import csv,html,json
from pathlib import Path
import experiment as e

def main():
    stages=[]
    for n in e.STAGES:
        p=e.ROOT/'statistics'/f'n{n}'/'convergence.json'
        if p.exists():stages.append(json.loads(p.read_text()))
    lines=['EDM2-S: actual ImageNet latent statistics, Table 2 protocol','',
      'Only the source of the unconditional mean/covariance is changed. CFG w=4, r=5, z_max=2, 32-step deterministic Heun, 512x512, seeds 0..49999, 50 images for each of 1000 classes.',
      'Real images: uniform random permutation of ImageNet train without replacement, seed 20261109. Nested prefixes: 50k, 100k, 200k. The actual VAE posterior is integrated analytically after EDM2 scale/bias.',
      'C = E[m m^T] - E[m] E[m]^T + diag(E[v]), denominator N. No image-generation calls for statistics. VAE means are cached so extending N never re-encodes earlier images.',
      'Stopping rule: all five same-rank absolute cosines >= 0.99, both successive full-prefix estimates and disjoint even/odd halves. Earliest acceptance 100k. This is an empirical stability check, not a confidence bound relative to population truth.',
      'Eigenvalues, top-5 mean projections, subspace overlap, and maximum principal angle are also recorded; they are diagnostics, not additional stopping criteria.',
      'The real-image calibration set and the generated 50k evaluation set serve different purposes. This experiment uses an explicit new case name and does not overwrite any paper result.',
      '', 'CONVERGENCE']
    for r in stages:
        lines.append(json.dumps(r,indent=2))
    metric=e.RUN/'evaluation/metrics.json'
    ref=list(csv.DictReader((e.SOURCE/'results/table_50k.csv').open()))
    ref=[{k:(float(v) if k not in ['case','n'] else int(v) if k=='n' else v) for k,v in r.items()} for r in ref if r['case'].startswith('edm2-s__')]
    if metric.exists():
        new=json.loads(metric.read_text());assert new['n']==50000
        columns=['case','n','eca10','hsv_saturation','precision','hpsv2_1','fd_dinov2','recall']
        rows=ref+[{k:new[k] for k in columns}]
        with (e.ROOT/'results/comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
        changes={r['case']:{k:new[k]-r[k] for k in columns[2:]} for r in ref if r['case'] in ['edm2-s__cfg__base','edm2-s__cfg__ours']}
        e.atomic(e.ROOT/'results/comparison.json',dict(new=new,table2_edm2s_reference=ref,deltas_new_minus_reference=changes))
        lines+=['','FULL 50K EVALUATION',json.dumps(new,indent=2),'','DELTAS (new minus baseline)',json.dumps(changes,indent=2),
                'ECA and HPS are fractions here; multiply by 100 for the paper display. FID is retained as an extra diagnostic, not a Table 2 column.']
    else:lines+=['','The new full 50k evaluation is not complete. No new performance numbers are claimed.']
    text='\n'.join(lines)+'\n'
    (e.ROOT/'REPORT.txt').write_text(text)
    (e.ROOT/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>Real ImageNet latent statistics</title><style>body{font-family:system-ui;max-width:1100px;margin:40px auto}pre{white-space:pre-wrap}</style><pre>'+html.escape(text)+'</pre>')

if __name__=='__main__':main()
