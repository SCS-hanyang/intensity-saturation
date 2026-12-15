"""Validate all 20k DINOv2 evaluations and publish the new sweep metric."""
import csv,datetime,hashlib,json,shutil,subprocess,sys
from pathlib import Path
from collections import Counter
import numpy as np
import scipy.linalg
import torch
R=Path('/path/to/workspace');H=R/'z_max_sweep';W=Path('/path/to/workspace/z_max_sweep/evaluation_dinov2_20k/finalize.py').parent;OLD=H/'evaluation_balanced20k'
sys.path.insert(0,str(H));import evaluate_10k as core
sha=core.sha
plan=json.loads((OLD/'plan.json').read_text())['tasks'];names=['real20k']+[t['run'] for t in plan]
assert len(names)==37
records={};stats={}
for name in names:
 p=W/'results'/f'{name}.json';record=json.loads(p.read_text());records[name]=record
 assert record['n_images']==20000 and record['classes']==1000 and record['images_per_class']==20
 selection=Path(record['selection_path']);assert sha(selection)==record['selection_sha256']
 rows=json.loads(selection.read_text()) if name=='real20k' else list(csv.DictReader(selection.open()))
 assert len(rows)==20000 and Counter(int(r['class_idx']) for r in rows)==Counter({c:20 for c in range(1000)})
 assert record['attention']=='PyTorch SDPA; xFormers disabled'
 statpath=W/'results'/f'{name}_stats.npz';assert sha(statpath)==record['stats_sha256']
 s=np.load(statpath);mu,sigma=s['mu'],s['sigma'];assert int(s['n'])==20000
 assert mu.shape==(1024,) and sigma.shape==(1024,1024) and np.isfinite(mu).all() and np.isfinite(sigma).all()
 assert np.allclose(sigma,sigma.T,atol=1e-10)
 features=torch.load(W/'results'/f'{name}_features.pt',map_location='cpu',weights_only=True)
 assert features.shape==(20000,1024) and features.dtype==torch.float32 and torch.isfinite(features).all()
 assert np.allclose(features.double().mean(0).numpy(),mu,rtol=1e-10,atol=1e-10)
 if name in ['real20k','cfg_only']:
  assert np.allclose(np.cov(features.numpy().astype(np.float64),rowvar=False),sigma,rtol=1e-8,atol=1e-10)
 stats[name]=(mu,sigma)
 print('Verified',name,flush=True)
assert len({r['checkpoint_sha256'] for r in records.values()})==1
# Independently check the Frechet trace with a symmetric eigenvalue formulation.
rm,rs=stats['real20k'];e,v=scipy.linalg.eigh(rs);assert e.min()>-1e-9
root=(v*np.sqrt(np.maximum(e,0)))@v.T
results=[]
for t in plan:
 name=t['run'];mu,sigma=stats[name];fd=core.mc.frechet_distance(mu,sigma,rm,rs)
 cross=root@sigma@root;cross=(cross+cross.T)/2
 ev=scipy.linalg.eigvalsh(cross);assert ev.min()>-1e-8
 check=float(np.square(mu-rm).sum()+np.trace(sigma)+np.trace(rs)-2*np.sqrt(np.maximum(ev,0)).sum())
 assert np.isfinite(fd) and fd>=0 and abs(fd-check)<1e-6,(name,fd,check)
 results.append({'run':name,'pcs':t['pcs'],'z_max':t['z_max'],'n_images':20000,'fd_dinov2':fd,'independent_check':check})
 print('FD_DINOv2',name,fd,flush=True)
archive=W/'metrics_before_fd_dinov2';archive.mkdir(exist_ok=True)
for r in results:
 name=r['run'];p=OLD/'results'/f'{name}.json';payload=json.loads(p.read_text())
 if not (archive/p.name).exists():shutil.copy2(p,archive/p.name)
 payload['metrics']['fd_dinov2']=r['fd_dinov2']
 payload['protocol']['fd_dinov2']='All 20,000 selected generated images vs shared real20k; DINOv2 ViT-L/14 1024-d CLS, float32, EDM2 torch resize and normalization, PyTorch SDPA'
 payload['provenance']['fd_dinov2']={'evaluation_record':str(W/'results'/f'{name}.json'),'evaluation_record_sha256':sha(W/'results'/f'{name}.json'),'reference_stats_sha256':records['real20k']['stats_sha256'],'checkpoint_sha256':records[name]['checkpoint_sha256'],'selection_sha256':records[name]['selection_sha256']}
 core.atomic_json(p,payload)
with (W/'metrics.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
report={'status':'verified','evaluated_generated_images':720000,'real_images':20000,'methods':36,'classes':1000,'images_per_class':20,'images_per_method':20000,'all_features_finite':True,'all_selection_hashes_match_existing_balanced20k':True,'covariances_independently_checked':['real20k','cfg_only'],'all_distances_independently_checked':True,'model_sha256':records['real20k']['checkpoint_sha256'],'updated_at':datetime.datetime.now().astimezone().isoformat()}
core.atomic_json(W/'validation.json',report)
for script in [H/'publish_balanced20k.py',OLD/'update_app13.py',OLD/'verify_published.py']:
 subprocess.run([sys.executable,str(script)],check=True)
app=R/'Linear_CFG/local-collapse-linear-regime/paper/figures/app13';source=app/'source'
for filename in ['pcsweep_FD_DINOv2.png','pcsweep_FD_DINOv2.pdf','zmaxsweep_FD_DINOv2.png','zmaxsweep_FD_DINOv2.pdf']:assert (app/filename).stat().st_size>1000
for folder in [H,R/'pc_sweep']:
 published=list(csv.DictReader((folder/'results/metrics_with_cfg_only.csv').open()))
 assert len(published)==36
 lookup={r['run']:float(r['fd_dinov2']) for r in published}
 assert all(lookup[r['run']]==r['fd_dinov2'] for r in results)
 for r in results:
  before=json.loads((archive/f'{r["run"]}.json').read_text())['metrics'];after=json.loads((OLD/'results'/f'{r["run"]}.json').read_text())['metrics']
  assert all(after[k]==v for k,v in before.items() if k!='fd_dinov2')
report.update(status='complete',both_sweeps_updated=True,app13_updated=True,existing_metrics_preserved=True,figure_sha256={f.name:sha(f) for f in app.glob('*_FD_DINOv2.*')})
core.atomic_json(W/'completion.json',report)
(W/'README.md').write_text('''# FD_DINOv2: balanced 20k

35 cubic settings and CFG-only, each with all 20,000 previously selected images (1,000 classes ×20). Cubic selections combine the previous balanced10k with the appended10k. Real reference: the same 20,000 ImageNet training images used by the existing FID evaluation, center-cropped to 512 with EDM2 center-crop-dhariwal.

Detector: DINOv2 ViT-L/14, 1024-d CLS embedding, torch bicubic antialiased resize to 224×224, ImageNet normalization, float32 inference, TF32 matmul disabled, PyTorch SDPA with xFormers disabled on all GPUs. Mean and unbiased covariance use float64 accumulation. Fréchet distance follows EDM2 and every value is independently checked using symmetric eigenvalues. No feature subsampling is used.

Implementation reference: https://github.com/NVlabs/edm2/blob/main/calculate_metrics.py

Generated features and statistics are saved in results/. Exact image lists remain in evaluation_balanced20k/results/*_selection.csv and real_manifest.json. Evaluation records include selection, checkpoint, and statistics SHA256 digests. validation.json and completion.json record checks and publication. metrics.csv contains all 36 scores. Original metric JSONs are preserved in metrics_before_fd_dinov2/.

Both sweep tables and plots and app13 include fd_dinov2. App13 keeps its existing fonts, colors, axis labels and KID-only legends.
''')
print(json.dumps(report),flush=True)
