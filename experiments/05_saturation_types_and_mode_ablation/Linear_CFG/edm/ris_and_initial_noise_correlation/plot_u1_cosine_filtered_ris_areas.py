#!/usr/bin/env python3
"""Integrate displayed eigenmode RIS polylines on either side of zero for signed cos>=.97."""
import argparse
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from plot_cfg_weight_projection_ris import (
    SCRIPT_DIR, DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT, plt,
    load_class_statistics, class_curve_arrays, draw_class_row,
    draw_direction_arrows, weight_styles, legend_handles,
)

RESULTS = SCRIPT_DIR / 'results'
STEM = RESULTS / 'figures/u1_cosine_ge_0p97_ris_left_right_area_mean_shift'
WEIGHTS = (1., 2., 2.5, 3., 3.5)


def integrate_sides(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    assert np.all(np.diff(x) > 0)
    lo, hi = max(-3.5, float(x[0])), min(3.5, float(x[-1]))
    assert lo < 0 < hi
    # Integrate the actual plotted piecewise-linear curve, without extrapolation.
    left_x = np.r_[lo, x[(x > lo) & (x < 0)], 0.]
    right_x = np.r_[0., x[(x > 0) & (x < hi)], hi]
    left_y, right_y = np.interp(left_x, x, y), np.interp(right_x, x, y)
    left, right = float(np.trapezoid(left_y, left_x)), float(np.trapezoid(right_y, right_x))
    all_x = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    np.testing.assert_allclose(left + right, np.trapezoid(np.interp(all_x, x, y), all_x), atol=1e-12)
    return left, right, lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank', type=int, default=1, choices=range(1, 6))
    parser.add_argument('--empirical', action='store_true',
                        help='Use measured w2-w1 output mean/variance arrows.')
    args = parser.parse_args()
    rank = args.rank
    prefix = f'u{rank}_cosine_ge_0p97_' + ('empirical_' if args.empirical else '')
    output_stem = RESULTS / ('figures/' + prefix + 'ris_left_right_area_mean_shift')
    source_label = 'empirical w2-w1' if args.empirical else 'stored-statistics'
    mean_definition = (f'mean(u_c,{rank}.T x_w2) - mean(u_c,{rank}.T x_w1), from 10000 raw outputs per weight'
                       if args.empirical else f'u_c,{rank}.T(mu_c-mu_uc)')
    cosine = pd.read_csv(RESULTS / f'tables/u{rank}_cond_uncond_cosine_similarity_47_classes.csv')
    cosine = cosine[cosine.cosine_similarity >= .97].set_index('class_idx')
    arrow_table = pd.read_csv(RESULTS / 'tables/cfg_weight_projection_ris_direction_arrows_scaled.csv')
    if args.empirical:
        arrow_table = pd.read_csv(RESULTS / 'tables/empirical_cfg_projection_moments_and_arrows.csv')
        arrow_table = arrow_table.rename(columns={
            'empirical_mean_shift': 'mean_shift',
            'empirical_variance_change': 'lambda_difference',
            'empirical_mean_scale': 'mean_shift_length_scale',
            'empirical_variance_scale': 'lambda_difference_length_scale',
        })
    arrow_table = arrow_table[arrow_table['rank'] == rank].set_index('class_idx')
    # Put the displayed mode first, retaining all modes for original row y limits.
    ordered_ranks = (rank,) + tuple(r for r in range(1, 6) if r != rank)
    all_stats = load_class_statistics(DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT,
                                     WEIGHTS, ordered_ranks, .95, 47, True)
    stats = [s for s in all_stats if s.class_idx in cosine.index]
    rows = []
    for stat in stats:
        x, y = class_curve_arrays(stat)
        shift = float(arrow_table.loc[stat.class_idx, 'mean_shift'])
        assert shift != 0
        direction = 'right' if shift > 0 else 'left'
        for i, weight in enumerate(WEIGHTS):
            left, right, lo, hi = integrate_sides(x[0], y[i, 0])
            directed, opposite = (right, left) if shift > 0 else (left, right)
            difference = directed - opposite
            status = 'Equal' if abs(difference) <= 1e-12 else 'Yes' if difference > 0 else 'No'
            rows.append(dict(class_idx=stat.class_idx, rank=rank, arrow_source=source_label, cosine_similarity=cosine.loc[stat.class_idx, 'cosine_similarity'],
                             weight=weight, mean_shift=shift, mean_shift_direction=direction,
                             x_left=lo, x_right=hi, area_left=left, area_right=right,
                             area_toward_shift=directed, area_opposite_shift=opposite,
                             area_toward_minus_opposite=difference, shift_side_has_larger_area=status))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / ('tables/' + prefix + 'ris_left_right_areas.csv'), index=False)
    summary = table.groupby('weight').agg(
        n_classes=('class_idx', 'size'),
        shift_side_larger=('shift_side_has_larger_area', lambda x: (x == 'Yes').sum()),
        shift_side_smaller=('shift_side_has_larger_area', lambda x: (x == 'No').sum()),
        equal=('shift_side_has_larger_area', lambda x: (x == 'Equal').sum()),
    ).reset_index()
    summary.to_csv(RESULTS / ('tables/' + prefix + 'ris_area_summary.csv'), index=False)
    print(summary.to_string(index=False), flush=True)
    count = len(stats)
    height = 1.60 * count + 2.0
    fig, axes = plt.subplots(count, 2, figsize=(11.8, height), squeeze=False,
                             gridspec_kw={'width_ratios': [1.05, 1.0]})
    styles = weight_styles(WEIGHTS)
    for row_index, stat in enumerate(stats):
        axis, tab_axis = axes[row_index]
        ar = arrow_table.loc[stat.class_idx]
        entries = table[table.class_idx == stat.class_idx]
        first = entries.iloc[0]
        draw_class_row([axis], stat, WEIGHTS, [rank], styles, linewidth=1.0, markersize=1.3,
                       show_column_titles=False, show_x_labels=row_index == count - 1,
                       center_projections=True)
        axis.axvline(0, color='0.4', linestyle='--', linewidth=.8, zorder=0)
        draw_direction_arrows(axis, ar.mean_shift, ar.lambda_difference,
                              (ar.mean_shift_length_scale, ar.lambda_difference_length_scale))
        axis.text(.5, .62, f'cos = {first.cosine_similarity:.4f}; mean shift: {first.mean_shift_direction}',
                  transform=axis.transAxes, ha='center', fontsize=7,
                  bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=.5))
        axis.set_ylabel(f'class {stat.class_idx:03d}\nRIS coverage', fontsize=8)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.tick_params(labelsize=7)
        tab_axis.axis('off')
        tab_axis.text(.5, .96, f'Left: [{first.x_left:.4f}, 0]    Right: [0, {first.x_right:.4f}]',
                      ha='center', va='top', fontsize=7, transform=tab_axis.transAxes)
        cell_text = [[f'{r.weight:g}', f'{r.area_left:.4f}', f'{r.area_right:.4f}',
                      f'{r.area_toward_minus_opposite:+.4f}', r.shift_side_has_larger_area]
                     for r in entries.itertuples()]
        cells = tab_axis.table(cellText=cell_text,
                               colLabels=['w', 'Left AUC', 'Right AUC', 'Toward - opp.', 'Toward larger?'],
                               cellLoc='center', colWidths=[.08, .21, .21, .24, .26],
                               bbox=[0, .02, 1, .78])
        cells.auto_set_font_size(False)
        cells.set_fontsize(7)
        for (r, c), cell in cells.get_celld().items():
            cell.set_edgecolor('#dddddd')
            cell.set_linewidth(.4)
            if r == 0:
                cell.set_facecolor('#eeeeee')
            elif c == 0:
                cell.get_text().set_color(styles[r - 1]['color'])
            elif c == 4:
                cell.set_facecolor({'Yes': '#e2f2e6', 'No': '#fbe5e5', 'Equal': '#eeeeee'}[cell.get_text().get_text()])
    fig.suptitle(f'$u_{rank}$: {source_label} mean shift vs. RIS area; {count} classes with signed cosine $\\geq 0.97$',
                 y=.997, fontsize=12)
    fig.legend(handles=legend_handles(styles), ncol=5, frameon=False,
               loc='upper center', bbox_to_anchor=(.53, 1 - .36 / height), fontsize=8)
    counts_text = '; '.join(f'w={r.weight:g}: {r.shift_side_larger}/{r.n_classes}' for r in summary.itertuples())
    fig.text(.53, 1 - 1.05 / height,
             'AUC: piecewise-linear integration of each displayed RIS curve, split at x=0; no extrapolation.\n'
             'Bounds are the actual curve endpoints (shown per class); AUC units: coverage fraction x normalized projection.\n'
             f'Toward = side indicated by the {source_label} mean-shift arrow; Yes if AUC(toward) > AUC(opposite).\n'
             f'Yes counts: {counts_text}. Arrow magnitudes retain the original 235-panel scaling.',
             ha='center', va='center', fontsize=7)
    fig.subplots_adjust(left=.075, right=.99, bottom=.65 / height, top=1 - 1.8 / height,
                        hspace=.32, wspace=.09)
    for suffix in ('.png', '.pdf'):
        fig.savefig(output_stem.with_suffix(suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'[figure] {output_stem}', flush=True)
    (RESULTS / ('tables/' + prefix + 'ris_area_methods.txt')).write_text(
        'Filter: signed cosine >= 0.97, using full precision (not rounded labels or absolute cosine).\n'
        f'All five original CFG weights are measured separately. Mean shift is {mean_definition}.\n'
        + (f'Side arrows: var(u_c,{rank}.T x_w2, ddof=1) - var(u_c,{rank}.T x_w1, ddof=1).\n' if args.empirical else '') +
        'AUC uses trapezoidal integration of the plotted line, with x=0 inserted by linear interpolation.\n'
        'Bounds are each curve actual endpoints intersected with [-3.5,3.5]; no endpoint extrapolation.\n'
        'The left and right intervals can differ in width; exact bounds are recorded in the CSV.\n'
        'This is geometric area, not sample-count/density-weighted RIS mass. Coverage is a fraction, not percent.\n'
        'A positive toward-minus-opposite difference yields Yes, negative No, abs difference <=1e-12 Equal.\n'
        'Original class y limits and arrow scaling over 235 panels are retained.\n'
    )


if __name__ == '__main__':
    main()
