#!/usr/bin/env python3
"""Redraw signed RIS composition for the original 47 classes plus 534, 535, 555."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cfg_weight_signed_ris_balance import (
    DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS, aggregate,
    save_csv, save_markdown, plot_summary, valid_cache,
)
from ris_overlap_common import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minority-to-majority-ratio', type=float, default=.05)
    args = parser.parse_args()
    ratio = args.minority_to_majority_ratio
    if not 0 < ratio <= 1:
        parser.error('--minority-to-majority-ratio must lie in (0, 1]')
    root = DEFAULT_RESULTS_ROOT
    cache = root / 'cfg_weight_signed_ris_balance'
    original = json.loads((cache / 'manifest.json').read_text())['common_class_ids']
    classes = sorted(set(original) | {534, 535, 555})
    assert len(original) == 47 and len(classes) == 50
    for c in classes:
        path = cache / 'raw' / f'class_{c:03d}.npz'
        assert valid_cache(path, c, WEIGHTS, .95), f'Missing or invalid signed-count cache: {path}'
    rows, per_class = aggregate(classes, cache, WEIGHTS, RIS_COVERAGE_THRESHOLDS, .95, ratio)
    summary = pd.DataFrame(rows)
    previous = pd.read_csv(root / 'tables/cfg_weight_ris_composition_grouped_magnitude_50classes.csv')
    for category, field in [('both_black_white', 'n_balanced_black_white'),
                            ('one_color_dominant', 'n_one_color_dominant'),
                            ('no_pure_black_white', 'n_no_pure_black_or_white')]:
        actual = summary.set_index(['weight', 'ris_min_coverage']).sort_index()
        expected = previous[previous.category == category].set_index(['weight', 'ris_min_coverage']).sort_index()
        if ratio == .05 or category == 'no_pure_black_white':
            np.testing.assert_array_equal(actual[field], expected.n_ris_samples)
        elif ratio > .05 and category == 'both_black_white':
            assert (actual[field].to_numpy() <= expected.n_ris_samples.to_numpy()).all()
        elif ratio > .05 and category == 'one_color_dominant':
            assert (actual[field].to_numpy() >= expected.n_ris_samples.to_numpy()).all()
    expected_totals = previous.groupby(['weight', 'ris_min_coverage']).n_ris_samples.sum().sort_index()
    np.testing.assert_array_equal(actual.n_ris_samples, expected_totals)
    np.testing.assert_array_equal(summary.n_ris_samples, summary.n_balanced_black_white + summary.n_one_color_dominant + summary.n_no_pure_black_or_white)
    stem = 'cfg_weight_signed_ris_balance_50classes'
    if ratio != .05:
        stem += f'_ratio{100 * ratio:g}pct'
    save_csv(rows, root / 'tables' / f'{stem}.csv')
    save_csv(per_class, root / 'tables' / f'{stem}_per_class.csv')
    save_markdown(rows, root / 'tables' / f'{stem}.md', WEIGHTS, RIS_COVERAGE_THRESHOLDS)
    plot_summary(rows, root / 'figures' / stem, WEIGHTS, RIS_COVERAGE_THRESHOLDS,
                 cohort_description='50 common classes, 10,000 samples per class')
    atomic_json(root / f'{stem}_manifest.json', dict(
        common_class_ids=classes, added_classes=[534, 535, 555],
        samples_per_class_weight=10000, samples_per_weight=500000, weights=WEIGHTS,
        pixel_threshold=.95, ris_coverage_thresholds=RIS_COVERAGE_THRESHOLDS,
        minority_to_majority_min_ratio=ratio,
        source_count_cache=str(cache / 'raw'),
        validation='RIS cohort totals and no-pure-color counts match the 50-class magnitude analysis; category counts sum to total RIS counts; increasing the ratio cannot decrease one-color-dominant counts.',
        figure_png=str(root / 'figures' / f'{stem}.png'),
    ))
    print(summary[['weight', 'ris_min_coverage', 'percent_balanced_black_white', 'percent_one_color_dominant']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
