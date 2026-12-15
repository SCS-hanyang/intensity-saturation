import csv
import json
from pathlib import Path

root = Path('/path/to/workspace/sd35_eval_30k_20260923/summarize.py').parent
rows = []
for method in ('cfg', 'cfg_cubic_z15'):
    base = json.loads((root / method / 'requested_n30000.json').read_text())
    hps = json.loads((root / method / 'hps_eca_n30000.json').read_text())
    dino = json.loads((root / method / 'fd_dinov2_n30000.json').read_text())
    assert base['n'] == hps['n_images'] == dino['n'] == 30000
    rows.append(dict(method=method, n=base['n'], FID=base['fid'],
                     precision=base['precision'], recall=base['recall'],
                     HSV_saturation=base['saturation'], ECA10_percent=100*hps['eca']['ECA'],
                     HPSv21=hps['hpsv2_1']['mean'], HPSv21_SE=hps['hpsv2_1']['sem'],
                     FD_DINOv2=dino['fd_dinov2']))
(root / 'results_n30000.json').write_text(json.dumps(rows, indent=2)+'\n')
with (root / 'results_n30000.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
lines = ['# SD-3.5: 30,000 images per method', '',
         '| Method | FID ↓ | Precision ↑ | Recall ↑ | HSV saturation | ECA@10 (%) ↓ | HPSv2.1 ↑ (mean ± SE) | FD_DINOv2 ↓ |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"| {r['method']} | {r['FID']:.4f} | {r['precision']:.5f} | {r['recall']:.5f} | {r['HSV_saturation']:.5f} | {r['ECA10_percent']:.4f} | {r['HPSv21']:.4f} ± {r['HPSv21_SE']:.4f} | {r['FD_DINOv2']:.4f} |")
lines += ['', 'Reference: all 5,000 COCO 2017 validation images; ADM center crop at 1024.',
          'FID and precision/recall: StyleGAN3 InceptionV3 features, k=3.',
          'FD_DINOv2: DINOv2 ViT-L/14 CLS features, torch bicubic resize to 224.',
          'HSV saturation: mean pixel saturation per image, averaged over 30,000 images; scale 0–1.',
          'ECA@10: mean(max(f−0.10, 0)) × 100%, with f the fraction of pixels whose channels are each ≤6 or ≥249.',
          'HPSv2.1: paired COCO caption, 100 × cosine; uncertainty is standard error of the mean.']
(root / 'results_n30000.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
