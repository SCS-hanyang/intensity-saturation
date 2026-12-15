import csv,json,hashlib
from pathlib import Path
R=Path('/path/to/workspace');W=Path('/path/to/workspace/z_max_sweep/evaluation_balanced20k/verify_published.py').parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.loads((R/'z_max_sweep/results/metrics.json').read_text());assert len(rows)==35
assert rows==json.loads((R/'pc_sweep/results/metrics.json').read_text())
assert all(r['n_images']==20000 and r['cfg_weight']==4 for r in rows)
for folder in ['z_max_sweep','pc_sweep']:
 h=R/folder
 assert len(list(csv.DictReader((h/'results/metrics_with_cfg_only.csv').open())))==36
 assert json.loads((h/'results/cfg_only_baseline.json').read_text())['n_images']==20000
 assert json.loads((h/'provenance/validation.json').read_text())['images_per_class']==20
 assert all(r['n_images']==10000 for r in json.loads((h/'_archive_balanced10k/results/metrics.json').read_text()))
 for key in ['fd_dinov2','fid','fid_official','kid_x1000','precision','recall','eca10','saturation']:assert (h/'results'/f'{key}_matrix.csv').is_file()
app=R/'Linear_CFG/local-collapse-linear-regime/paper/figures/app13';sync=json.loads((app/'source/sync_manifest.json').read_text());assert sync['images_per_class']==20 and sync['images_per_method']==20000
assert sha(app/'source/sweep_metrics.csv')==sha(R/'z_max_sweep/results/metrics.csv')==sha(R/'pc_sweep/results/metrics.csv')
assert sha(app/'source/cfg_only_baseline.json')==sha(R/'z_max_sweep/results/cfg_only_baseline.json')
for filename,digest in sync['figure_sha256'].items():assert sha(app/filename)==digest
assert len(sync['figure_sha256'])==28
plots=sum(len(list((R/folder/'plots').glob('*.*'))) for folder in ['z_max_sweep','pc_sweep']);assert plots==48
report={'status':'complete','cubic_settings':35,'baselines':1,'images_per_method':20000,'classes':1000,'images_per_class':20,'evaluated_generated_images':720000,'selection':'Previous balanced10k plus appended10k for each cubic method','sweep_figure_files':plots,'app13_figure_files':28,'official_fid_added':True,'previous_balanced10k_archived':True,'both_sweeps_and_app13_synchronized':True}
(W/'final_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
