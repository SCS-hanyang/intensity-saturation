from pathlib import Path
import csv,json
import numpy as np
HERE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/validate_final_directions.py').parent
ROOT=next(p for p in HERE.parents if p.name=='Linear_CFG')
z=np.load(HERE/'data/final_directions_top5.npz')
ci={int(c):i for i,c in enumerate(z['class_ids'])}; wi={float(w):i for i,w in enumerate(z['weights'])}
errors={k:[] for k in ['h','empirical_variance_ratio','empirical_mean_shift']}; mismatches=[0,0]; count=0
with (ROOT/'edm/equation_accuracy/results/tables/top10_per_mode.csv').open() as f:
    for row in csv.DictReader(f):
        w=float(row['stored_weight']); r=int(row['rank'])-1
        if row['checkpoint']!='final' or w not in wi or r>=5: continue
        c=ci[int(row['class_id'])]; j=wi[w]
        h=z['h'][c,r]; ratio=z['empirical_variance'][c,j,r]/z['empirical_variance'][c,0,r]; shift=z['empirical_mean'][c,j,r]-z['empirical_mean'][c,0,r]
        for key,v in [('h',h),('empirical_variance_ratio',ratio),('empirical_mean_shift',shift)]: errors[key].append(abs(v-float(row[key])))
        mismatches[0]+=int((np.sign(h-1)==np.sign(ratio-1))!=bool(int(row['variance_direction_agreement'])))
        mismatches[1]+=int((np.sign(z['delta_pc'][c,r])==np.sign(shift))!=bool(int(row['mean_direction_agreement'])))
        count+=1
assert count==47*4*5 and mismatches==[0,0]
report=dict(prior_classes=47,compared_class_weight_rank_rows=count,variance_direction_mismatches=mismatches[0],mean_shift_direction_mismatches=mismatches[1],maximum_absolute_numerical_differences={k:max(v) for k,v in errors.items()})
(HERE/'final_directions_prior_comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
