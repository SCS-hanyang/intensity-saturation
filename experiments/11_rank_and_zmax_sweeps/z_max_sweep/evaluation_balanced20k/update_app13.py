"""Synchronize Appendix 13 with the complete balanced 20k sweep."""
import csv,json,shutil,subprocess,sys,hashlib,datetime,re
from pathlib import Path
ROOT=Path('/path/to/workspace');H=ROOT/'Linear_CFG/local-collapse-linear-regime/paper/figures/app13';S=H/'source';W=ROOT/'z_max_sweep/evaluation_balanced20k'
archive=H/'_archive_balanced10k'
if not archive.exists():
 archive.mkdir()
 shutil.copytree(S,archive/'source')
 for f in H.iterdir():
  if f.is_file() and f.suffix in ['.png','.pdf']:shutil.copy2(f,archive/f.name)
for a,b in [('metrics.csv','sweep_metrics.csv'),('cfg_only_baseline.json','cfg_only_baseline.json')]:shutil.copy2(ROOT/'z_max_sweep/results'/a,S/b)
rows=list(csv.DictReader((S/'sweep_metrics.csv').open()));assert len(rows)==35 and all(int(r['n_images'])==20000 for r in rows)
# Preserve the current Appendix 13 layout, labels, legends, and font sizes.
p=S/'plot_app13_sweeps.py';code=p.read_text().replace('CFG-only (10k)','CFG-only (20k)');p.write_text(code)
subprocess.run([sys.executable,str(p)],check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(S/'sweep_metrics.csv')==sha(ROOT/'pc_sweep/results/metrics.csv')==sha(ROOT/'z_max_sweep/results/metrics.csv')
files=[H/f'{o}_{m}.{ext}' for o in ['pcsweep','zmaxsweep'] for m in ['FID','FD_DINOv2','KID','precision','recall','ECA10','HSV_saturation'] for ext in ['png','pdf']]
assert all(f.exists() and f.stat().st_size>1000 for f in files)
manifest={'updated_at':datetime.datetime.now().astimezone().isoformat(),'cubic_settings':35,'baseline':'CFG-only','classes':1000,'images_per_class':20,'images_per_method':20000,'selection':'Previous balanced10k + all newly appended10k; baseline first20 per class','generation_verification':str(ROOT/'cubic_tuning_24k/final_verification.json'),'evaluation_verification':str(W/'validation.json'),'input_sha256':{p.name:sha(p) for p in [S/'sweep_metrics.csv',S/'cfg_only_baseline.json',S/'plot_app13_sweeps.py']},'figure_sha256':{p.name:sha(p) for p in files},'style':{'legends':'KID only','pc_axis':re.findall(r'ax.set_xlabel\("([^"]+)"',code)[-1],'pc_ticks':[1,2,3,4,5],'x_axis_label_fontsize':15}}
(S/'sync_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(S/'README.md').write_text('''# Appendix 13: balanced 20k evaluation

All 35 completed cubic settings and CFG-only use 1,000 classes ×20 images, CFG weight 4.0. Cubic selections combine the previous balanced 10k with all 10k newly generated images; CFG-only uses the first 20 local indices per class. Cubic settings share class/seed pairs. The baseline uses its existing generation seeds.

Fourteen figures are generated in PNG and PDF. Metrics: FID, FD_DINOv2, KID ×1000 (100 subsets ×1000), precision, recall, ECA@10 and mean HSV saturation. KID figures retain legends; the other figures omit legends. The existing axis wording, ticks 1–5, and font sizes are preserved. X-axis titles use 15pt.

The shared real reference contains 1,000 classes ×20 images. Source CSV includes fid against this reference and fid_official against official full ImageNet statistics. FID and FD_DINOv2 use the shared real20k reference. FD_DINOv2 uses all 20,000 images per method with DINOv2 ViT-L/14 1024-dimensional CLS features, float32 inference, torch bicubic antialiased resize to 224×224 and ImageNet normalization. Evaluation records are in /path/to/workspace/z_max_sweep/evaluation_dinov2_20k.

Inputs match both sweep result directories. The previous 10k data and figures are preserved in ../_archive_balanced10k. Completion evidence and hashes are in sync_manifest.json.

Regenerate with: .venv/bin/python Linear_CFG/local-collapse-linear-regime/paper/figures/app13/source/plot_app13_sweeps.py
''')
print('App13 updated: 35 settings + baseline, 20k per method, 28 output files',flush=True)
