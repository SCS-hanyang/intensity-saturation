import csv,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
H=Path('/path/to/workspace/z_max_sweep/evaluation_balanced20k/validate.py').parent;old=[999*i//100 for i in range(100)];new=[c for c in range(1000) if c not in old]
refs=set();official_refs=set();draws=set();mapping=set();total=0
for file in sorted((H/'results').glob('*.json')):
 p=json.loads(file.read_text());r=p['metrics'];name=r['run'];rows=list(csv.DictReader((H/'results'/f'{name}_selection.csv').open()))
 assert len(rows)==20000 and Counter(int(row['class_idx']) for row in rows)==Counter({c:20 for c in range(1000)})
 for j,row in enumerate(rows):
  c,k=divmod(j,20);index=int(row['index']);seed=int(row['noise_seed'])
  expected=c*50+k if name=='cfg_only' else (14000+c*10+k-10) if k>=10 else old.index(c)*50+k if c in old else 5000+new.index(c)*10+k
  assert int(row['class_idx'])==c and index==expected
  assert seed==(index if name=='cfg_only' or index<5000 else index+5000)
 if name!='cfg_only':mapping.add(hashlib.sha256(json.dumps(rows).encode()).hexdigest())
 assert np.isfinite(r['fid_official'])
 official_refs.add(p['provenance']['official_reference_sha256'])
 refs.add(p['provenance']['reference_sha256']);draws.add(p['provenance']['subset_indices_sha256'])
 pixels=np.load(H/'results'/f'{name}_pixels.npz')['pixel_metrics'];assert pixels.shape==(20000,4)
 assert np.isclose(r['eca10'],np.maximum(pixels[:,0]+pixels[:,1]-.1,0).mean(),atol=1e-14)
 assert np.isclose(r['saturation'],pixels[:,2].mean(),atol=1e-14)
 scores=np.load(H/'results'/f'{name}_kid_subsets.npz')['kid'];assert len(scores)==100 and np.isclose(r['kid'],scores.mean(),atol=1e-14)
 im=np.asarray(Image.open(Path(p['provenance']['source'])/rows[0]['image'])).astype(np.float64);high=im.max(-1);low=im.min(-1);sat=np.divide(high-low,high,out=np.zeros_like(high),where=high!=0).mean()
 assert abs(sat-pixels[0,2])<1e-6
 assert abs((low>=249).mean()-pixels[0,0])<1e-14 and abs((high<=6).mean()-pixels[0,1])<1e-14
 total+=1
assert total==36
assert len(refs)==len(official_refs)==len(draws)==len(mapping)==1
report={'status':'verified','methods':total,'classes_per_method':1000,'images_per_class':20,'identical_cubic_selections':True,'shared_real_reference_and_KID_draws':True,'pixel_reductions_and_independent_HSV_checked':True}
(H/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
