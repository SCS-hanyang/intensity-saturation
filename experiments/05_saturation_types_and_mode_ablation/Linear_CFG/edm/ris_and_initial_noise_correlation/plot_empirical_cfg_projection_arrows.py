#!/usr/bin/env python3
"""Measure w2-w1 output projection moments and compare with stored-stat arrows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from plot_cfg_weight_projection_ris import (
    SCRIPT_DIR, DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT,
    load_class_statistics, plot_class_grid, draw_class_row,
    draw_direction_arrows, arrow_magnitude_scales, weight_styles, legend_handles,
    plt,
)

ROOT = Path('/path/to/outputs/Covariance_ImageNetGenerated')
RESULTS = SCRIPT_DIR / 'results'
WEIGHTS = (1., 2., 2.5, 3., 3.5)
RANKS = (1, 2, 3, 4, 5)


def measure(class_idx, n_samples):
    sample_root = ROOT / f'class_{class_idx}/cfg_samples'
    config = json.loads((sample_root / 'config.json').read_text())
    assert config['class_idx'] == class_idx
    with np.load(DEFAULT_CFG_ROOT / 'raw' / f'class_{class_idx:03d}.npz') as stored:
        seeds = stored['seeds'].astype(np.int64)
    start = config.get('seeds', {}).get('start', config.get('seed_offset', 0))
    np.testing.assert_array_equal(seeds, np.arange(start, start + n_samples))
    cache = sorted((RESULTS / 'cache').glob(f'class_{class_idx:03d}_top*.npz'))[0]
    with np.load(cache) as data:
        basis = data['basis'][:, :5].astype(np.float64)
    projected = []
    for weight in (1, 2):
        folder = sample_root / 'cfg' / f'w{weight}'
        meta = json.loads((folder / 'meta.json').read_text())
        assert meta['class_idx'] == class_idx and meta['weight'] == weight
        assert meta['n_samples'] == n_samples
        samples = np.load(folder / 'final.npy', mmap_mode='r')
        assert samples.shape == (n_samples, 3, 64, 64)
        values = np.empty((n_samples, 5), dtype=np.float64)
        for offset in range(0, n_samples, 256):
            batch = samples[offset:offset + 256].reshape(-1, basis.shape[0]).astype(np.float64)
            if not np.isfinite(batch).all():
                raise ValueError(f'nonfinite sample: class {class_idx}, w{weight}')
            values[offset:offset + len(batch)] = batch @ basis
        projected.append(values)
    cache_root = RESULTS / 'empirical_cfg_arrows/projections'
    cache_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_root / f'class_{class_idx:03d}.npz',
                        seeds=seeds, ranks=RANKS, w1=projected[0], w2=projected[1])
    means = [p.mean(axis=0) for p in projected]
    variances = [p.var(axis=0, ddof=1) for p in projected]
    # Independent identity checks on the actual sample projections.
    np.testing.assert_allclose(means[1] - means[0],
                               (projected[1] - projected[0]).mean(axis=0), atol=1e-10)
    for p, variance in zip(projected, variances):
        np.testing.assert_allclose(np.diag(np.cov(p, rowvar=False)), variance, rtol=1e-10)
    return means, variances


def comparison_figure(statistics, table):
    mismatch = table[(table['rank'] == 1) & (table.mean_direction_mismatch | table.variance_direction_mismatch)]
    mismatch.to_csv(RESULTS / 'tables/empirical_cfg_u1_direction_mismatches.csv', index=False)
    by_class = {stat.class_idx: stat for stat in statistics}
    count = len(mismatch)
    if not count:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.axis('off')
        ax.text(.5, .5, 'No u1 direction mismatches across 47 classes.', ha='center')
    else:
        fig, axes = plt.subplots(count, 2, figsize=(11, 1.5 * count + 2.0), squeeze=False)
        styles = weight_styles(WEIGHTS)
        for row_index, row in enumerate(mismatch.itertuples(index=False)):
            stat = by_class[row.class_idx]
            kind = 'mean + variance' if row.mean_direction_mismatch and row.variance_direction_mismatch else 'mean' if row.mean_direction_mismatch else 'variance'
            for column, axis in enumerate(axes[row_index]):
                draw_class_row(
                    [axis], stat, WEIGHTS, [1], styles, linewidth=1.05,
                    markersize=1.3, show_column_titles=False,
                    show_x_labels=row_index == count - 1, center_projections=True,
                )
                if column == 0:
                    values = row.theory_mean_shift, row.theory_lambda_difference
                    scales = row.theory_mean_scale, row.theory_variance_scale
                else:
                    values = row.empirical_mean_shift, row.empirical_variance_change
                    scales = row.empirical_mean_scale, row.empirical_variance_scale
                draw_direction_arrows(axis, *values, scales=scales)
                axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                axis.tick_params(labelsize=7, labelbottom=row_index == count - 1)
                if column == 0:
                    axis.set_ylabel(f'class {row.class_idx:03d}\nRIS coverage', fontsize=8)
                axis.text(.5, .49, f'Direction mismatch: {kind}', transform=axis.transAxes,
                          color='#a52a2a', fontsize=7, ha='center', va='center',
                          bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=1))
                if row_index == 0:
                    axis.set_title('Stored mean / covariance' if column == 0 else 'Generated samples: w2 - w1', fontsize=11)
        fig.suptitle(f'$u_1$: all {count} classes with mean or variance direction disagreement', y=.997, fontsize=12)
        height = fig.get_figheight()
        fig.legend(handles=legend_handles(styles), loc='upper center',
                   bbox_to_anchor=(.53, 1 - .35 / height), ncol=5, frameon=False, fontsize=8)
        fig.text(.53, 1 - .92 / height,
                 'Left: projected class - uncond mean; separately ranked eigenvalue difference.\n'
                 'Right: sample mean / sample variance differences on the same class eigenvector (10,000 samples/weight).\n'
                 'Lengths: 0.5-1.5x; each source/quantity uses its full 235-panel range. Labels: signed values.',
                 ha='center', va='center', fontsize=7)
        fig.subplots_adjust(left=.09, right=.99, bottom=.65 / height,
                            top=1 - 1.65 / height, hspace=.28, wspace=.12)
    stem = RESULTS / 'figures/empirical_vs_stored_cfg_u1_direction_mismatches'
    for ext in ('png', 'pdf'):
        fig.savefig(stem.with_suffix('.' + ext), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'[comparison] {count} classes; mean={mismatch.mean_direction_mismatch.sum()}, variance={mismatch.variance_direction_mismatch.sum()}', flush=True)


def main():
    statistics = load_class_statistics(DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT,
                                       WEIGHTS, RANKS, .95, 47, True)
    theory = pd.read_csv(RESULTS / 'tables/cfg_weight_projection_ris_direction_arrows.csv')
    rows = []
    for stat in statistics:
        means, variances = measure(stat.class_idx, stat.n_samples)
        for i, rank in enumerate(RANKS):
            rows.append(dict(class_idx=stat.class_idx, rank=rank, n_samples_per_weight=stat.n_samples,
                             mean_w1=means[0][i], mean_w2=means[1][i],
                             variance_w1=variances[0][i], variance_w2=variances[1][i],
                             empirical_mean_shift=means[1][i] - means[0][i],
                             empirical_variance_change=variances[1][i] - variances[0][i]))
        print(f'[samples] class {stat.class_idx:03d}: {stat.n_samples} per weight', flush=True)
    table = pd.DataFrame(rows).merge(
        theory[['class_idx', 'rank', 'mean_shift', 'lambda_difference']].rename(
            columns={'mean_shift': 'theory_mean_shift', 'lambda_difference': 'theory_lambda_difference'}),
        on=['class_idx', 'rank'], validate='one_to_one', how='left',
    )
    assert len(table) == 235 and not table.isna().any().any()
    for output, source in (
        ('empirical_mean_scale', 'empirical_mean_shift'),
        ('empirical_variance_scale', 'empirical_variance_change'),
        ('theory_mean_scale', 'theory_mean_shift'),
        ('theory_variance_scale', 'theory_lambda_difference'),
    ):
        table[output] = arrow_magnitude_scales(table[source].to_numpy())
    table['mean_direction_mismatch'] = np.sign(table.empirical_mean_shift) != np.sign(table.theory_mean_shift)
    table['variance_direction_mismatch'] = np.sign(table.empirical_variance_change) != np.sign(table.theory_lambda_difference)
    table.to_csv(RESULTS / 'tables/empirical_cfg_projection_moments_and_arrows.csv', index=False)
    arrows = {(r.class_idx, r.rank): (r.empirical_mean_shift, r.empirical_variance_change)
              for r in table.itertuples(index=False)}
    plot_class_grid(
        RESULTS / 'figures/main_projection_ris_cfg_47_classes_centered_empirical_w2_minus_w1_arrows_scaled',
        statistics, WEIGHTS, RANKS, .95, center_projections=True,
        direction_arrows=arrows, scale_arrow_magnitudes=True,
        arrow_caption=r'Generated samples (10,000/weight): center = $E[u_{c,i}^{\top}x_{w=2}]-E[u_{c,i}^{\top}x_{w=1}]$'
        '\n' r'Sides = $\mathrm{Var}(u_{c,i}^{\top}x_{w=2})-\mathrm{Var}(u_{c,i}^{\top}x_{w=1})$; sample variance (ddof=1); raw outputs, no clipping',
    )
    comparison_figure(statistics, table)
    (RESULTS / 'empirical_cfg_arrows/methods.txt').write_text(
        '47 classes, 10000 matched seeds per weight; raw final.npy outputs, no clipping or quantization added.\n'
        'Project flattened CHW outputs on the exact signed cached class eigenvectors used by the initial-noise plot.\n'
        'Mean change = mean(projection_w2) - mean(projection_w1).\n'
        'Variance change = var(projection_w2, ddof=1) - var(projection_w1, ddof=1).\n'
        'Variances are centered separately at each weight mean (not second moments or variance of paired differences).\n'
        'Theory arrows retain the earlier definition: u_c,i.T(mu_c-mu_uc) and separately ranked lambda_c,i-lambda_uc,i.\n'
        'Thus the earlier uncond eigenvalue is not the uncond variance projected onto the class eigenvector.\n'
        'Lengths independently map absolute extrema over all 235 panels to 0.5x and 1.5x for each source and quantity.\n'
        'Comparison includes every u1 class with either mean or variance sign mismatch; no significance threshold.\n'
    )


if __name__ == '__main__':
    main()
