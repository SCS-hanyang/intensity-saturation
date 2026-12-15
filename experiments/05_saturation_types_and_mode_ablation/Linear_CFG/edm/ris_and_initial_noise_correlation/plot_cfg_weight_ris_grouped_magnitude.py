#!/usr/bin/env python3
"""Group the measured signed RIS magnitude attribution into u1, u2–u9, rest."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_cfg_weight_ris_grouped_magnitude.py').parent / 'results'
STEM = 'cfg_weight_ris_u1_u2_u9_rest_magnitude'


def group(source):
    out = source[[c for c in ('class_idx', 'weight', 'ris_min_coverage',
                              'n_ris_samples', 'n_ris_pixels', 'total_absolute_magnitude')
                  if c in source]].copy()
    out['u1_signed_magnitude'] = source.u1_signed_magnitude
    out['u2_u9_signed_magnitude'] = source[[f'u{i}_signed_magnitude' for i in range(2, 10)]].sum(axis=1)
    out['rest_signed_magnitude'] = (source.total_absolute_magnitude
                                   - out.u1_signed_magnitude - out.u2_u9_signed_magnitude)
    for key in ('u1', 'u2_u9', 'rest'):
        out[f'{key}_percent'] = 100 * out[f'{key}_signed_magnitude'] / out.total_absolute_magnitude
    valid = out.total_absolute_magnitude > 0
    np.testing.assert_allclose(out.loc[valid, ['u1_percent', 'u2_u9_percent', 'rest_percent']].sum(axis=1), 100, atol=1e-10)
    np.testing.assert_allclose(out.loc[valid, 'rest_percent'],
                               source.loc[valid, 'residual_percent'] + source.loc[valid, 'u10_percent'], atol=1e-10)
    return out


def main():
    tables = ROOT / 'tables'
    source = pd.read_csv(tables / 'cfg_weight_ris_top10_magnitude.csv')
    summary = group(source)
    per_class = group(pd.read_csv(tables / 'cfg_weight_ris_top10_magnitude_per_class.csv'))
    summary.to_csv(tables / f'{STEM}.csv', index=False)
    per_class.to_csv(tables / f'{STEM}_per_class.csv', index=False)
    keys = ['u1_percent', 'u2_u9_percent', 'rest_percent']
    labels = [r'$u_1$', r'$u_2$–$u_9$', 'Rest (including u10)']
    colors = ['#2563eb', '#e58b22', '#94a3b8']
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
    for ax, threshold in zip(axes, (.05, .10, .20)):
        sub = summary[summary.ris_min_coverage == threshold].sort_values('weight')
        x = np.arange(len(sub))
        bottom = np.zeros(len(sub))
        for key, label, color in zip(keys, labels, colors):
            values = sub[key].to_numpy()
            if (values < 0).any():
                raise ValueError('Negative group attribution cannot be shown as a 100% stacked bar.')
            ax.bar(x, values, bottom=bottom, width=.66, color=color, edgecolor='white', linewidth=.8, label=label)
            for xi, base, val in zip(x, bottom, values):
                ax.text(xi, base+val/2, f'{val:.1f}%', ha='center', va='center',
                        color='white' if key == 'u1_percent' else '#172033', fontsize=11, fontweight='medium')
            bottom += values
        ax.set_title(f'RIS ≥ {threshold:.0%}', fontsize=15, pad=12)
        ax.set_xticks(x, [f'{w:g}' for w in sub.weight])
        ax.set_xlabel('CFG weight', fontsize=12)
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Signed contribution to RIS pixel magnitude (%)', fontsize=12)
    fig.suptitle('RIS pixel magnitude: u1, u2–u9, and rest', fontsize=21, y=.98)
    fig.text(.5, .91, '47 common classes · 10,000 images/class/weight · all RIS colors · fixed class covariance eigenvectors',
             ha='center', fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False, loc='lower center', bbox_to_anchor=(.5,.055), fontsize=12)
    fig.text(.5,.025, 'Same signed |pixel value| attribution as before. Rest = x − Σᵢ₌₁⁹ (uᵢᵀx)uᵢ; all three groups sum to 100%.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(.01,.14,.99,.87), w_pad=2)
    for ext in ('png','pdf'):
        fig.savefig(ROOT / 'figures' / f'{STEM}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    lines = ['# RIS magnitude: u1, u2–u9, rest', '',
             'Regrouping of cfg_weight_ris_top10_magnitude.csv with the identical samples, masks, basis, and denominator.',
             'a_i = u_i^T x for raw uncentered outputs; signed magnitude contribution = sum_RIS sign(x) a_i u_i / sum_RIS |x|.',
             'u2–u9 is the sum of ranks 2 through 9. Rest = x - sum_{i=1}^9 a_i u_i; it includes u10 and all remaining directions.',
             'All three contributions sum to 100% before rounding. This is signed magnitude attribution, not explained variance.',
             'RIS samples and pixel masks are selected independently at each weight. All color compositions are included.', '',
             '| RIS threshold | w | u1 (%) | u2–u9 (%) | Rest (%) |', '|---:|---:|---:|---:|---:|']
    for _, row in summary.sort_values(['ris_min_coverage','weight']).iterrows():
        lines.append(f'| ≥{row.ris_min_coverage:.0%} | {row.weight:g} | {row.u1_percent:.2f} | {row.u2_u9_percent:.2f} | {row.rest_percent:.2f} |')
    (tables / f'{STEM}.md').write_text('\n'.join(lines)+'\n')
    print(summary[['weight','ris_min_coverage',*keys]].round(2).to_string(index=False))
    print('Validated: grouped shares sum to 100%; rest equals prior residual plus u10, for pooled and per-class results.')


if __name__ == '__main__':
    main()
