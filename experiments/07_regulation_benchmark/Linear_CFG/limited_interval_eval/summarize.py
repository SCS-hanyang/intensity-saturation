import csv,json
from pathlib import Path
import numpy as np
HERE=Path('/path/to/workspace/Linear_CFG/limited_interval_eval/summarize.py').parent
names=['edm2-s-limited_interval','edm2-s-limited_interval_with_ours']
rows=[]
for name in names:
 v=json.loads((HERE/'results'/f'{name}_validation.json').read_text())
 e=json.loads((HERE/'results'/f'{name}.json').read_text())
 p=json.loads((HERE/'results'/f'{name}_pr.json').read_text())
 h=json.loads((HERE/'results'/f'{name}_hps.json').read_text())
 assert v['n']==e['n']==p['n']==h['n']==50000
 assert p['manifest_sha256']==h['manifest_sha256']==v['manifest_sha256']
 assert p['config_hash']==h['config_hash']==v['config_hash']
 rows.append(dict(method=name,n=50000,fd_dinov2=e['fd_dinov2'],precision=p['precision'],recall=p['recall'],eca_at_10=e['ECA@10'],hsv_saturation=e['saturation'],hpsv2_1=h['hpsv2_1']))
for r in rows:
 assert all(np.isfinite(v) for k,v in r.items() if k!='method')
keys=list(rows[0])[2:]
delta={k:rows[1][k]-rows[0][k] for k in keys}
relative={k:delta[k]/rows[0][k]*100 if rows[0][k]!=0 else None for k in keys}
report=dict(rows=rows,delta_ours_minus_baseline=delta,relative_change_percent=relative,
 protocol={'n_per_method':50000,'fd_dino':'DINOv2 ViT-L/14, FP32, torch bicubic antialias 224, official EDM2 img512 reference',
 'precision_recall':'InceptionV3 2048 dimensions, k=3, same class-matched 50k real reference as prior EDM2-S experiments',
 'eca_at_10':'E[max(f_ext-0.10,0)]; f_ext is fraction of pixels all RGB>=249 or all RGB<=6',
 'hsv_saturation':'mean HSV S at native 512x512, then mean over 50k images; [0,1]',
 'hps':'HPSv2.1 raw cosine score, prompt=a photo of a {ImageNet class}'})
(HERE/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
with (HERE/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# EDM2-S: Limited-interval CFG vs + Ours','', 'Each method: 50,000 verified images, w=4, interval (0.60,5.00], Heun 32 steps. Ours: r=5, z_max=2, active-window normalized cubic PC damping.','',
 '| Metric | Limited-interval CFG | + Ours | Delta (Ours - baseline) |','|---|---:|---:|---:|']
for k in keys:lines.append(f'| {k} | {rows[0][k]:.8f} | {rows[1][k]:.8f} | {delta[k]:+.8f} |')
lines+=['','Protocols:','']+[f'- {k}: {v}' for k,v in report['protocol'].items()]
(HERE/'comparison.md').write_text('\n'.join(lines)+'\n');print(json.dumps(report,indent=2))
