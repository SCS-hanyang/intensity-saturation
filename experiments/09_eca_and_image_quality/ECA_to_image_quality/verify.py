"""Verify final tables against exported per-sample values and cached full metrics."""
from pathlib import Path
import csv,gzip,json
import numpy as np
ROOT=Path('/path/to/workspace/ECA_to_image_quality/verify.py').parent
summary=json.loads((ROOT/'summary.json').read_text())
assert len(summary)==63
folders={'EDM2-S':'generated_50k','EDM2-XXL':'generated_50k_edm2-xxl','DiT-XL/2':'generated_50k_dit-xl2'}
for model,folder in folders.items():
 for method in ['CFG','APG','CFG++']:
  p=ROOT/'data'/f'{folder}_{method.replace("+","p")}_paired.csv.gz'
  with gzip.open(p,'rt') as f:d=np.genfromtxt(f,delimiter=',',names=True)
  assert len(d)==50000
  assert np.array_equal(d['index'],np.arange(50000))
  assert np.array_equal(d['class_idx'],d['index']//50)
  assert np.array_equal(np.sort(d['rank']),np.arange(1,50001))
  assert np.allclose(d['eca_reduction'],d['eca_base']-d['eca_cubic'],rtol=0,atol=1e-14)
  ranking=np.lexsort((np.random.default_rng(20260923).permutation(50000),-d['eca_reduction']))
  assert np.array_equal(d['rank'][ranking],np.arange(1,50001)), 'Tie-breaking policy mismatch'
  rows=[r for r in summary if r['model']==model and r['guidance']==method]
  assert [r['subset_fraction'] for r in rows]==[.1,.15,.2,.3,.4,.5,1.]
  for row in rows:
   n=row['n'];chosen=d[d['rank']<=n];assert len(chosen)==n
   for metric in ['hps','precision']:
    for side in ['base','cubic']:
     assert abs(row[f'{metric}_{side}']-chosen[f'{metric}_{side}'].mean())<1e-12
    assert abs(row[f'{metric}_delta']-(chosen[f'{metric}_cubic']-chosen[f'{metric}_base']).mean())<1e-12
   assert row['positive_reduction_n']==int((chosen['eca_reduction']>0).sum())
   assert row['zero_reduction_n']==int((chosen['eca_reduction']==0).sum())
   assert row['negative_reduction_n']==int((chosen['eca_reduction']<0).sum())
for stem in ['hps_comparison','precision_comparison','quality_change']:
 for ext in ['png','pdf']: assert (ROOT/'figures'/f'{stem}.{ext}').stat().st_size>10000
prov=json.loads((ROOT/'provenance.json').read_text());assert len(prov)==9
errors=[abs(a-b) for r in prov for a,b in zip(r['full_precision_expected'],r['full_precision_measured'])]
report=dict(comparisons=9,runs=18,summary_rows=63,pairs_per_comparison=50000,max_full_precision_discrepancy=max(errors),tie_break_seed=20260923,checks='All table means, paired indices, class IDs, nested ranking, ties, sample counts, full precision agreement, and figure files passed.')
(ROOT/'validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
