"""Recover missing full ECA CSV from verified existing per-image NPZ (no image inference)."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
root=Path('/path/to/workspace/ECA_to_image_quality/prepare_dit_eca.py').parent
base=Path('/path/to/outputs/generated_50k_dit-xl2')
metrics=root.parent/'Linear_CFG/cfgpp_lam0p09_metrics/results'
checks=[]
for method in ['cfgpp_lam0p09','cfgpp_lam0p09_cubic_z2']:
 run=base/method
 rows=sorted(csv.DictReader((run/'manifest_50k.csv').open()),key=lambda r:int(r['index']))
 p=metrics/f'{method}_per_image.npz'
 with np.load(p) as z:
  ids=z['indices'];assert np.array_equal(ids,[int(r['index']) for r in rows])
  fields={k:z[k] for k in ['f_ext','f_white','f_black']}
 available=run/('clip_v2_50k.csv' if method=='cfgpp_lam0p09' else 'clip_v2_partial.csv')
 prior=list(csv.DictReader(available.open()))
 for r in prior:
  i=int(r['index'])
  for k in fields:assert abs(fields[k][i]-float(r[k]))<=5.01e-9
 for i in [0,1,49,50,1234,10000,20000,30000,40000,49999]:
  x=np.asarray(Image.open(run/rows[i]['image']).convert('RGB'))
  w=(x>=249).all(-1);b=(x<=6).all(-1)
  assert abs((w|b).mean()-fields['f_ext'][i])<1e-12
 out=root/'data'/'generated_50k_dit-xl2'/method;out.mkdir(parents=True,exist_ok=True)
 with (out/'clip_v2_50k.csv').open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['index','class_idx','image','f_ext','f_white','f_black'])
  for j,r in enumerate(rows):writer.writerow([r['index'],r['class_idx'],r['image']]+[f'{fields[k][j]:.8f}' for k in fields])
 checks.append(dict(method=method,source=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),n=50000,prior_csv=str(available),prior_rows_verified=len(prior),actual_images_verified=10,output=str(out/'clip_v2_50k.csv')))
(root/'data/dit_eca_recovery.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
