#!/usr/bin/env python3
"""Aggregate cumulative top-5%, top-10%, ..., top-100% paired quality scores."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json
import numpy as np
SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app15/source/aggregate_quality_change_5pct.py').parent
MODELS=[('EDM2-S','generated_50k'),('EDM2-XXL','generated_50k_edm2-xxl'),('DiT-XL/2','generated_50k_dit-xl2')]
def main():
 p=argparse.ArgumentParser();p.add_argument('--analysis-dir',type=Path,default=Path('/path/to/workspace/ECA_to_image_quality'));a=p.parse_args()
 old=json.loads((a.analysis_dir/'summary.json').read_text());rows=[];sources=[];checks=0
 for model,folder in MODELS:
  for method in ['CFG','APG','CFG++']:
   path=a.analysis_dir/'data'/f'{folder}_{method.replace("+","p")}_paired.csv.gz'
   with gzip.open(path,'rt') as f:data=np.genfromtxt(f,delimiter=',',names=True)
   data=data[np.argsort(data['rank'])]
   assert np.array_equal(data['rank'],np.arange(1,50001))
   assert np.array_equal(np.sort(data['index']),np.arange(50000))
   for pct in range(5,101,5):
    n=500*pct;d=data[:n]
    r=dict(model=model,guidance=method,top_percent=pct,n=n,positive_reduction_n=int((d['eca_reduction']>0).sum()),zero_reduction_n=int((d['eca_reduction']==0).sum()),negative_reduction_n=int((d['eca_reduction']<0).sum()),eca_reduction=float(d['eca_reduction'].mean()))
    for metric in ['hps','precision']:
     r[f'{metric}_base']=float(d[f'{metric}_base'].mean());r[f'{metric}_cubic']=float(d[f'{metric}_cubic'].mean());r[f'{metric}_delta']=float((d[f'{metric}_cubic']-d[f'{metric}_base']).mean())
    previous=next((v for v in old if v['model']==model and v['guidance']==method and v['n']==n),None)
    if previous:
     for key in r:
      if key in previous and isinstance(r[key],(float,int)):assert abs(r[key]-previous[key])<1e-12
     checks+=1
    rows.append(r)
   sources.append(dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 assert len(rows)==180 and checks==63
 with (SOURCE/'quality_change_5pct_data.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (SOURCE/'quality_change_5pct_provenance.json').write_text(json.dumps(dict(selection='cumulative top 5%, 10%, ..., 100% of each existing ECA-reduction ranking',n_per_step=2500,rows=180,prior_rows_verified=checks,tie_break_seed=20260923,delta='cubic minus baseline',precision_scale='proportion',sources=sources),indent=2)+'\n')
 print('Saved 180 rows; all 63 existing cumulative results match.')
if __name__=='__main__':main()
