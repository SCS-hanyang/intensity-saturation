from pathlib import Path
import json
import numpy as np
HERE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/validate_raw_evaluation.py').parent
ROOT=HERE.parents[3]
cfg=np.load(HERE/'data/cfg_inputs.npz'); base=np.load(HERE/'data/no_guidance_inputs.npz')
np.testing.assert_array_equal(cfg['class_ids'],base['class_ids'])
np.testing.assert_array_equal(cfg['lambda_c'],base['lambda_c'])
assert len(cfg['class_ids'])==50
errors_cfg=[]; errors_base=[]
for c in cfg['class_ids']:
    a=np.load(HERE/f'data/raw_50classes/class_{c:03d}.npz')
    assert a['nrmse'].shape==(5,30) and np.isfinite(a['nrmse']).all()
    old=ROOT/f'edm/linear_cfg_nrmse/results/per_class/class_{c:03d}.npz'
    if old.exists():
        b=np.load(old); errors_cfg.append(float(np.max(np.abs(a['nrmse'][1:]-b['nrmse_equation'][:4,:30]))))
    old=ROOT/f'edm/eigenvectors_linearity/results/per_class/class_{c:03d}_metrics.npz'
    if old.exists():
        b=np.load(old); errors_base.append(float(np.max(np.abs(a['nrmse'][0]-b['nrmse'][:30]))))
assert max(errors_cfg)<1e-5 and max(errors_base)<1e-5
report=dict(identical_50_class_ids=True,identical_eigenvalue_x_coordinates=True,raw_samples_per_class_per_condition=10000,conditions=5,ranks=30,total_class_condition_sample_evaluations=2500000,previous_cfg_classes_compared=len(errors_cfg),max_cfg_nrmse_difference_vs_previous=max(errors_cfg),previous_no_guidance_classes_compared=len(errors_base),max_no_guidance_nrmse_difference_vs_previous=max(errors_base),added_metadata_missing_classes=[534,535,555])
(HERE/'raw_evaluation_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
