import csv, hashlib, json
from pathlib import Path
HERE = Path('/path/to/workspace/Linear_CFG/dt_selected_eval_50k_20260926/summarize.py').parent
OLD = HERE.parent / 'dt_percentile_eval_20260926'
rows = []
for tag in ['cfg_only', 'p0.95', 'p0.97', 'p0.99', 'p0.995', 'p0.999', 'p0.9999']:
    source = HERE if tag in ['p0.95', 'p0.97', 'p0.99'] else OLD
    metrics = json.loads((source/tag/'metrics_50k.json').read_text())
    extra = json.loads((source/tag/'extra.json').read_text())
    assert metrics['n_generated'] == extra['n'] == 50000
    manifest = Path(metrics['run'])/'manifest.csv'
    assert metrics['manifest_sha256'] == extra['manifest_sha256'] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows.append(dict(method=tag, n=50000, FD_DINOv2=extra['fd_dinov2'], precision=metrics['precision'], recall=metrics['recall'], HPSv2_1=100*metrics['hpsv2_1'], ECA_at_10_percent=100*extra['ECA@10'], HSV_saturation=extra['saturation'], source=str(source/tag)))
(HERE/'comparison.json').write_text(json.dumps(rows,indent=2))
with (HERE/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
lines=['50,000 images per method. HPSv2.1 and ECA@10 scaled by 100.','', '| Method | FD_DINOv2 ↓ | Precision ↑ | Recall ↑ | HPSv2.1 ↑ | ECA@10 (%) ↓ | HSV saturation |','|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append('| '+r['method']+' | '+' | '.join(f'{r[k]:.2f}' for k in ['FD_DINOv2','precision','recall','HPSv2_1','ECA_at_10_percent','HSV_saturation'])+' |')
lines += ['', 'FD_DINOv2: ViT-L/14 CLS, FP32, torch bicubic antialias 224, EDM2 img512 reference. Precision/recall: Inception, k=3, balanced 50k real reference. HSV saturation is descriptive (no preferred direction).', 'p0.95/p0.97/p0.99 newly evaluated; remaining results reused from dt_percentile_eval_20260926 with matching run paths, counts and manifest hashes.']
(HERE/'comparison.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
