#!/usr/bin/env python3
"""Disjoint rank-bin analysis from existing, validated paired sample scores."""
import gzip,json
import numpy as np
from analyze import ROOT,MODELS,writecsv,plot
EDGES=[0,.1,.2,.3,.4,.5,1.]
def main():
 cumulative=json.loads((ROOT/'summary.json').read_text());output=[]
 prior=json.loads((ROOT/'summary_bins.json').read_text()) if (ROOT/'summary_bins.json').exists() else []
 for model,folder,*_ in MODELS:
  for guide in ['CFG','APG','CFG++']:
   reference=[r for r in cumulative if r['model']==model and r['guidance']==guide]
   with gzip.open(ROOT/'data'/f'{folder}_{guide.replace("+","p")}_paired.csv.gz','rt') as f:
    data=np.genfromtxt(f,delimiter=',',names=True)
   data=data[np.argsort(data['rank'])]
   assert len(data)==50000 and np.array_equal(data['rank'],np.arange(1,50001))
   assert len(np.unique(data['index']))==50000
   per_pair=[];coverage=np.zeros(50000,dtype=int)
   for lo,hi in zip(EDGES[:-1],EDGES[1:]):
    start,end=round(50000*lo),round(50000*hi);d=data[start:end];coverage[start:end]+=1
    r={k:reference[0][k] for k in ['model','guidance','weight','base_method','cubic_method']}
    de=d['eca_reduction']
    r.update(rank_interval=f'{lo*100:g}-{hi*100:g}%',lower_fraction=lo,upper_fraction=hi,rank_first=start+1,rank_last=end,n=len(d),positive_reduction_n=int((de>0).sum()),zero_reduction_n=int((de==0).sum()),negative_reduction_n=int((de<0).sum()),eca_base=float(d['eca_base'].mean()),eca_cubic=float(d['eca_cubic'].mean()),eca_reduction=float(de.mean()),largest_reduction=float(de.max()),smallest_reduction=float(de.min()))
    for metric in ['hps','precision']:
     for side in ['base','cubic']:r[f'{metric}_{side}']=float(d[f'{metric}_{side}'].mean())
     r[f'{metric}_delta']=float((d[f'{metric}_cubic']-d[f'{metric}_base']).mean())
    previous=next((old for old in prior if old['model']==model and old['guidance']==guide and old['rank_interval']==r['rank_interval']),{})
    r.update({k:v for k,v in previous.items() if k.startswith(('is_','saturation_'))})
    per_pair.append(r)
   assert np.all(coverage==1)
   # Weighted disjoint-bin means must reproduce all available cumulative endpoints.
   for upper in EDGES[1:]:
    rows=[r for r in per_pair if r['upper_fraction']<=upper]
    old=next(r for r in reference if r['subset_fraction']==upper)
    n=sum(r['n'] for r in rows);assert n==old['n']
    for key in ['eca_base','eca_cubic','eca_reduction','hps_base','hps_cubic','hps_delta','precision_base','precision_cubic','precision_delta']:
     assert abs(sum(r[key]*r['n'] for r in rows)/n-old[key])<1e-12,(model,guide,upper,key)
   output.extend(per_pair)
 assert len(output)==54
 (ROOT/'summary_bins.json').write_text(json.dumps(output,indent=2));writecsv(ROOT/'summary_bins.csv',output)
 plot(output,binned=True)
 for name in ['hps_comparison_bins','precision_comparison_bins','quality_change_bins']:
  for ext in ['png','pdf']:assert (ROOT/'figures'/f'{name}.{ext}').stat().st_size>10000
 protocol=dict(rank_interval_edges=EDGES,selection='existing rank: descending baseline minus cubic ECA@10 contribution',tie_break_seed=20260923,rank_convention='lower rank excluded, upper rank included; e.g. 10-20% = ranks 5001-10000',n_per_bin=[5000]*5+[25000],comparisons=9,summary_rows=54,validation='Bins are disjoint and cover all 50k pairs exactly once. Weighted means reproduce cumulative 10%, 20%, 30%, 40%, 50%, and all results within 1e-12.')
 (ROOT/'validation_bins.json').write_text(json.dumps(protocol,indent=2))
 print(json.dumps(protocol,indent=2))
if __name__=='__main__':main()
