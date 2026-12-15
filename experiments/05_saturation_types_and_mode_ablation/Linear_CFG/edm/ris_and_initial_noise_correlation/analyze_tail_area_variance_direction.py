#!/usr/bin/env python3
"""Compare two-tail RIS area changes with the previously defined variance arrows.

No figures are generated. Both transitions use the stored empirical w2-w1
variance arrow, or the stored class-minus-unconditional ranked eigenvalue arrow.
"""
import numpy as np
import pandas as pd

from plot_cfg_weight_projection_ris import (
    SCRIPT_DIR, DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT,
    load_class_statistics, class_curve_arrays,
)

RESULTS = SCRIPT_DIR / 'results'
WEIGHTS = (1., 2., 2.5, 3., 3.5)


def area(x, y, lo, hi):
    assert x[0] <= lo < hi <= x[-1]
    points = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    return float(np.trapezoid(np.interp(points, x, y), points))


def main():
    stats = load_class_statistics(DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT,
                                  WEIGHTS, (1, 2, 3, 4, 5), .95, 47, True)
    arrows = pd.read_csv(RESULTS / 'tables/empirical_cfg_projection_moments_and_arrows.csv').set_index(['class_idx', 'rank'])
    cosine = {
        rank: pd.read_csv(RESULTS / f'tables/u{rank}_cond_uncond_cosine_similarity_47_classes.csv').set_index('class_idx').cosine_similarity
        for rank in (1, 2)
    }
    rows = []
    for stat in stats:
        mean_x, coverage = class_curve_arrays(stat)
        for rank in (1, 2):
            x = mean_x[rank - 1]
            assert np.isfinite(x).all() and (np.diff(x) > 0).all()
            lo, hi = max(-3.5, float(x[0])), min(3.5, float(x[-1]))
            assert lo < -2 < 2 < hi
            tail_areas = {}
            for weight in (1., 2., 3.5):
                y = coverage[WEIGHTS.index(weight), rank - 1]
                assert np.isfinite(y).all()
                left, right = area(x, y, lo, -2), area(x, y, 2, hi)
                np.testing.assert_allclose(left + area(x, y, -2, 2) + right,
                                           area(x, y, lo, hi), atol=1e-12)
                tail_areas[weight] = left, right
            ar = arrows.loc[(stat.class_idx, rank)]
            for before, after in ((1., 2.), (2., 3.5)):
                left_before, right_before = tail_areas[before]
                left_after, right_after = tail_areas[after]
                dl, dr = left_after - left_before, right_after - right_before
                for source, value in [('stored', ar.theory_lambda_difference),
                                      ('empirical_w2_minus_w1', ar.empirical_variance_change)]:
                    sign = np.sign(value)
                    assert sign != 0
                    left_match, right_match = bool(sign * dl > 1e-12), bool(sign * dr > 1e-12)
                    rows.append(dict(
                        class_idx=stat.class_idx, rank=rank,
                        cosine_similarity=cosine[rank].loc[stat.class_idx],
                        source=source, before=before, after=after,
                        variance_arrow_value=value, variance_direction='up' if sign > 0 else 'down',
                        x_left=lo, left_tail_end=-2., right_tail_start=2., x_right=hi,
                        left_area_before=left_before, left_area_after=left_after,
                        right_area_before=right_before, right_area_after=right_after,
                        left_area_change=dl, right_area_change=dr,
                        left_match=left_match, right_match=right_match,
                        both_match=left_match and right_match,
                        either_match=left_match or right_match,
                        exactly_one_match=left_match != right_match,
                    ))
    table = pd.DataFrame(rows)
    assert len(table) == 47 * 2 * 2 * 2
    assert (table.both_match.astype(int) + table.exactly_one_match.astype(int) == table.either_match.astype(int)).all()
    summary_rows = []
    for group in ('cosine_gt_0.97', 'all'):
        subset = table[table.cosine_similarity > .97] if group != 'all' else table
        for (rank, before, after, source), data in subset.groupby(['rank', 'before', 'after', 'source']):
            summary_rows.append(dict(
                rank=rank, group=group, before=before, after=after, source=source,
                n_classes=len(data), both_match=int(data.both_match.sum()),
                either_match=int(data.either_match.sum()),
                exactly_one_match=int(data.exactly_one_match.sum()),
                neither_match=int((~data.either_match).sum()),
                both_percent=100 * data.both_match.mean(),
                either_percent=100 * data.either_match.mean(),
            ))
    summary = pd.DataFrame(summary_rows).sort_values(['rank', 'group', 'before', 'source'])
    table.to_csv(RESULTS / 'tables/u1_u2_tail_area_variance_direction_per_class.csv', index=False)
    summary.to_csv(RESULTS / 'tables/u1_u2_tail_area_variance_direction_summary.csv', index=False)
    print(summary.to_string(index=False), flush=True)
    print('Zero tail changes:', int((table.left_area_change.abs() <= 1e-12).sum()),
          int((table.right_area_change.abs() <= 1e-12).sum()), flush=True)
    (RESULTS / 'tables/u1_u2_tail_area_variance_direction_methods.txt').write_text(
        'Modes: u1 and u2; each mode uses its own signed cosine > 0.97 filter, or all 47 classes.\n'
        'Tail areas: [max(x_min,-3.5),-2] and [2,min(x_max,3.5)] of original class-centered RIS curves.\n'
        'Piecewise-linear trapezoidal integration; interpolate at +-2; no extrapolation or density weighting.\n'
        'Within each class/mode the domains are identical across weights.\n'
        'Transitions: w1->w2 and w2->w3.5. Changes are after-minus-before tail AUC.\n'
        'Stored arrow: separately ranked lambda_c,i-lambda_uc,i.\n'
        'Empirical arrow: measured var(u_c,i.T x_w2)-var(u_c,i.T x_w1), ddof=1; fixed for both transitions.\n'
        'A tail matches if sign(arrow)*delta_AUC > 1e-12; zero changes do not count as matches.\n'
        'Both=left AND right; either=left OR right, including both. Exactly-one is separately reported.\n'
    )


if __name__ == '__main__':
    main()
