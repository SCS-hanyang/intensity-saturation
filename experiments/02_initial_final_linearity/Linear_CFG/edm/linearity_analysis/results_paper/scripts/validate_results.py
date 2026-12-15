from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
ROOT=Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/validate_results.py').parents[1]
sys.path.insert(0,str(ROOT.parent.parent/'eigenvectors_linearity'))
import analyze_eigen_linearity as terminal

def main():
 manifest=json.loads((ROOT/'cohort_manifest.json').read_text());classes=manifest['classes'];checks={}
 for r in manifest['copied_files']:
  assert hashlib.sha256((ROOT/r['destination']).read_bytes()).hexdigest()==r['sha256']
 checks['copied_input_hashes_verified']=len(manifest['copied_files'])
 eigen_diffs=[]
 for c in classes:
  folder=ROOT/'_shared/per_class'/f'class_{c:03d}'
  with np.load(folder/'trajectory_coefficients.npz') as p:
   assert np.array_equal(p['seed'],np.arange(100000,101024));assert p['state_coeff'].shape==(1024,33,10)
   assert np.isfinite(p['state_coeff']).all()
  with np.load(ROOT/'denoiser_linearity/per_class'/f'class_{c:03d}'/'pair_coefficients.npz') as p:
   assert np.array_equal(p['seed_x1'],np.arange(100000,101024,2));assert np.array_equal(p['seed_x2'],np.arange(100001,101024,2))
  with np.load(folder/'basis.npz') as a,np.load(ROOT/'terminal_consistency/per_class'/f'class_{c:03d}_metrics.npz') as b:
   eigen_diffs.append(float(np.max(np.abs(a['eigenvalues']-b['lambda'][:10]))))
 checks['exact_cohort_class_count']=len(classes);checks['trajectory_and_denoiser_seeds_verified']=True;checks['max_eigenvalue_difference_between_experiments']=max(eigen_diffs)
 for name,key in [('logsnr_collapse','dataset'),('absolute_h_factorization','dataset'),('strict_terminal_ordering','dataset'),('denoiser_residual_mediation','design')]:
  j=json.loads((ROOT/name/'summary.json').read_text());assert j[key].get('class_count',j[key].get('classes'))==50
 assert all(r['exit_code']==0 for r in json.loads((ROOT/'analysis_runs.json').read_text()))
 # Recompute a reference class from stored images using the same CPU projection as the new 3.
 torch.set_num_threads(4);terminal.DATA_ROOT=Path(manifest['data_root']);paths=terminal.class_paths(18)
 cache=ROOT.parent.parent/'eigenvectors_linearity/results/basis_cache/class_018.npz'
 u,_,_=terminal.load_top_basis(paths,50,cache)
 y,_=terminal.project_samples(paths['final'],torch.from_numpy(u),torch.from_numpy(terminal.load_mean(paths)),10000,512,torch.device('cpu'))
 x=(terminal.make_latents(10000)@torch.from_numpy(u)).numpy().astype(float)
 _,_,corr=terminal._ols(x,y)
 with np.load(ROOT/'terminal_consistency/per_class/class_018_metrics.npz') as p:diff=float(np.max(np.abs(corr**2-p['r2_q'])))
 assert diff<1e-5
 checks['reference_class18_full_image_reprojection_max_r2_difference']=diff
 checks['validation_passed']=True
 (ROOT/'validation.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
