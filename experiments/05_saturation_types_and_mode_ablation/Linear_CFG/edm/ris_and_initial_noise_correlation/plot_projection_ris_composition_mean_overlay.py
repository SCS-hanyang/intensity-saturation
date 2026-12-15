#!/usr/bin/env python3
"""Split original conditional RIS coverage by image-level black/white composition."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from visualize import DEFAULT_RESULTS_ROOT, load_raw_arrays


def main():
    root = DEFAULT_RESULTS_ROOT
    classes, _, z, coverage, _ = load_raw_arrays(root, alpha=.95, tau=.20)
    black, white = [], []
    for c in classes:
        with np.load(root / 'raw' / f'class_{c:03d}.npz') as d:
            ai = int(np.argmin(abs(d['alphas'] - .95)))
            black.append(d['black_count'][ai].astype(np.int64))
            white.append(d['white_count'][ai].astype(np.int64))
    black, white = np.stack(black), np.stack(white)
    major, minor = np.maximum(black, white), np.minimum(black, white)
    # Integer comparison preserves strict <5%, including the exact boundary.
    one = (major > 0) & (20 * minor < major)
    both = (major > 0) & (20 * minor >= major)
    neither = major == 0
    assert np.all(one.astype(int) + both + neither == 1)
    coverage = coverage.astype(np.float64)
    components = [coverage * one, coverage * both, coverage * neither]
    global_means = [float(component.mean()) for component in components]
    np.testing.assert_array_equal(sum(components), coverage)
    edges = np.linspace(-4, 4, 65)
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.2))
    rows = []
    for rank in range(5):
        values = z[:, :, rank].reshape(-1)
        counts = np.histogram(values, edges)[0]
        density = counts / (values.size * np.diff(edges))
        x = np.linspace(-4, 4, 401)
        means = []
        for component in components:
            sums = np.histogram(values, edges, weights=component.reshape(-1))[0]
            means.append(np.divide(sums, counts, out=np.full(64, np.nan), where=counts > 0))
        total_sums = np.histogram(values, edges, weights=coverage.reshape(-1))[0]
        np.testing.assert_allclose(sum(means) * counts, total_sums, atol=1e-10)
        for row, (mean, color, label) in enumerate(zip(
                means[:2], ['#d62728', '#1f77b4'], ['one color', 'coexistence'])):
            ax = axes[row, rank]
            ax.stairs(density, edges, fill=True, color='#707070', alpha=.35)
            ax.plot(x, np.exp(-x*x/2)/np.sqrt(2*np.pi), '--', color='#333333', lw=1.2)
            right = ax.twinx()
            right.stairs(mean, edges, baseline=None, color=color, lw=1.7)
            right.axhline(global_means[row], color=color, ls='--', lw=1.3)
            right.text(.5, .94, f'Dashed: mean satu area = {global_means[row]:.5f}',
                       transform=right.transAxes, ha='center', va='top',
                       fontsize=8, color=color,
                       bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=2))
            for threshold in [-2, 2]:
                ax.axvline(threshold, color='.55', ls=':', lw=1)
            ax.set(xlim=(-3.5, 3.5), ylim=(0, .43), xticks=range(-3, 4),
                   title=rf'$u_{{{rank+1}}}$', xlabel=rf'$z_{{{rank+1}}}=u_{{{rank+1}}}^\top x_T/\sigma_T$')
            # Separate coverage scales by composition, shared across ranks.
            coverage_max = [.6, .1][row]
            right.set(ylim=(0, coverage_max), yticks=np.linspace(0, coverage_max, 6))
            right.tick_params(axis='y', colors=color)
            if rank == 0:
                ax.set_ylabel(f'{label}\ndensity')
            if rank == 4:
                right.set_ylabel('mean RIS coverage', color=color)
        for k in range(64):
            rows.append(dict(rank=rank+1, bin_left=edges[k], bin_right=edges[k+1],
                             n_samples=int(counts[k]), density=density[k],
                             mean_one_color=means[0][k], mean_coexistence=means[1][k],
                             mean_no_pure_bw=means[2][k], mean_total=sum(m[k] for m in means)))
    fig.suptitle('Initial-noise projection and mean RIS coverage by black/white composition', y=.99, fontsize=15)
    legend = [Patch(facecolor='#707070', alpha=.35, label='all samples'),
              Line2D([], [], color='#333333', ls='--', label=r'$\mathcal{N}(0,1)$'),
              Line2D([], [], color='#d62728', label=r'$m_i^{\mathrm{one}}(z)$: one color (minor/major < 5%)'),
              Line2D([], [], color='#1f77b4', label=r'$m_i^{\mathrm{both}}(z)$: coexistence (minor/major $\geq$ 5%)')]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .055), ncol=4, frameon=False)
    fig.text(.5, .025, 'Coverage × image-type indicator: curves = bin means; colored dashed lines = overall means across ALL samples. No coverage cutoff.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, .95), w_pad=2, h_pad=2.5)
    stem = root / 'figures' / 'projection_ris_one_color_vs_coexistence_mean_overlay'
    for ext in ['png', 'pdf']:
        fig.savefig(stem.with_suffix('.'+ext), dpi=220, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(root/'tables'/f'{stem.name}.csv', index=False)
    metadata = dict(class_ids=classes, n_samples=coverage.size, alpha=.95, coverage_cutoff=None,
                    one_color_definition='max(B,W)>0 and min(B,W)/max(B,W)<0.05',
                    coexistence_definition='max(B,W)>0 and min(B,W)/max(B,W)>=0.05',
                    coverage_definition='fraction of pixels with all three abs(RGB)>0.95, including mixed channel signs',
                    denominator='all samples in each projection bin',
                    dashed_line_definition='mean of coverage times image-type indicator over all samples, without projection binning',
                    no_pure_bw_handling='excluded from both curves, retained in denominator',
                    n_one_color=int(one.sum()), n_coexistence=int(both.sum()),
                    n_no_pure_bw_with_ris=int(np.sum(neither & (coverage>0))),
                    mean_total=float(coverage.mean()), mean_one_color=float(components[0].mean()),
                    mean_coexistence=float(components[1].mean()), mean_no_pure_bw=float(components[2].mean()),
                    validation='disjoint exhaustive image masks; per-sample and per-bin coverage decomposition checked')
    (root/'tables'/f'{stem.name}.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2))
    print(stem.with_suffix('.png'))


if __name__ == '__main__':
    main()
