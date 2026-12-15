"""Render consistent class plots and write the approved pilot report."""
import json
from pathlib import Path
import numpy as np
from run import plot

root=Path('/path/to/workspace/Linear_CFG/edm2/linearity')
classes=[0,31,64,207,430,483,504,817,933,947]
lines=['# EDM2 w=1 latent linearity: 2,000 samples per class', '',
       'Completed 20,000 samples across ten classes using three RTX PRO 6000 Blackwell Server Edition GPUs.', '',
       '- Slurm generation/analysis array: 59082; aggregation: 59085. All jobs completed successfully.',
       '- Wall time from first GPU job start through aggregation completion: 20 minutes 31 seconds.',
       '- GPU allocation time summed across three workers: 52 minutes 51 seconds (0.881 GPU-hours).',
       '- Stored space: approximately 2.511 GiB, including initial noise, final latents, projections, bootstrap arrays and plots.',
       '- Existing mean and covariance files were preserved.', '',
       '## Class-mean results', '',
       'Equal-weight average across the ten fixed classes. Intervals are pointwise 95% paired bootstrap intervals, conditional on the existing mean and covariance estimates.', '',
       '| Eigenvalue rank | R² (95% CI) | NRMSE (95% CI) |',
       '|---:|---:|---:|']
t=np.genfromtxt(root/'class_mean_metrics.csv',delimiter=',',names=True)
for i in [0,4,9,19,49]:
    lines.append(f"| {i+1} | {t['r2'][i]:.3f} ({t['r2_ci_low'][i]:.3f}–{t['r2_ci_high'][i]:.3f}) | {t['nrmse'][i]:.3f} ({t['nrmse_ci_low'][i]:.3f}–{t['nrmse_ci_high'][i]:.3f}) |")
lines += ['', '![Class mean](class_mean_linearity.png)', '',
          'Solid curves show class means, shading shows sampling confidence intervals, and dotted curves show the class 10th–90th percentile range. The horizontal coordinate is the natural logarithm of the mean eigenvalue at each rank.', '',
          '## Per-class results', '',
          '| Class | R² rank 1 | NRMSE rank 1 | R² rank 50 | NRMSE rank 50 |',
          '|---:|---:|---:|---:|---:|']
all_tables=[]
for c in classes:
    out=root/f'class_{c}'
    a=np.genfromtxt(out/'metrics.csv',delimiter=',',names=True); all_tables.append(a)
    bands={k:(a[k+'_ci_low'],a[k+'_ci_high']) for k in ['r2','nrmse']}
    plot(out/'linearity.png',a['eigenvalue'],{k:a[k] for k in bands},bands)
    lines.append(f"| {c} | {a['r2'][0]:.3f} | {a['nrmse'][0]:.3f} | {a['r2'][-1]:.3f} | {a['nrmse'][-1]:.3f} |")
lines += ['', '## Interpretation and precision', '',
          'Larger-eigenvalue directions generally exhibit stronger linear dependence on the initial noise and smaller Gaussian linear-prediction errors. Rank-1 mean R² is 0.906, while rank-1 NRMSE is 0.324; substantial prediction residual remains even in this direction. Individual curves can be nonmonotonic.', '',
          'Across the 500 class-by-mode measurements, the maximum 95% interval half-width is 0.0349 for R² and 0.0362 for NRMSE. Thus 2,000 samples support the observed class-mean trend, while some individual modes need more samples for a ±0.02 target. No additional samples were generated.', '',
          'Intervals quantify sampling variation with fixed reference statistics. They omit covariance-estimation uncertainty and do not provide simultaneous coverage over all modes or generalization to all ImageNet classes.', '',
          '## Validation', '',
          'All ten classes have completion manifests and both saved arrays have shape (2000, 4, 64, 64), float32 dtype, and finite values. All 50 metric rows per class are finite. Before launch, synthetic affine-data and Gaussian-denoiser tests checked the metrics, paired bootstrap weights, and finite-sigma Heun prediction.', '',
          '## Definitions', '',
          'a_i = u_i^T epsilon; b_i = u_i^T(z_final - mu). R² = Corr(a_i,b_i)². Predicted b_i = g_i(80 a_i - u_i^T mu), where g_i is the Gaussian drift gain from the same 32-step Heun schedule. NRMSE = sqrt(sum((predicted b_i-b_i)²)/sum(b_i²)). The exact Gaussian ODE gain is included as a secondary diagnostic in each class metrics.csv.', '',
          'Each class folder contains paired arrays, projections, 2,000 bootstrap replicates, metrics.csv, figures and complete.json. all_metrics.csv contains the 500 class-by-mode rows. class_mean_metrics.csv contains the aggregate metrics and uncertainty bands.', '']
(root/'REPORT.md').write_text('\n'.join(lines))
summary=json.loads((root/'summary.json').read_text())
summary.update(wall_seconds_including_aggregation=1231,gpu_allocation_seconds=3171,
               validation='All 20,000 paired arrays and 500 metric rows verified',
               storage_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()))
(root/'summary.json').write_text(json.dumps(summary,indent=2))
print('Report written:',root/'REPORT.md')
print('Storage GiB:',summary['storage_bytes']/2**30)
