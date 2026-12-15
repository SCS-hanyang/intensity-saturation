#!/usr/bin/env python3
"""Fixed-baseline RIS reductions for alternative black/white area ratios."""
import csv
import json
from pathlib import Path

import numpy as np


def main():
    root = Path('/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/summarize_color_ratio_sweep.py').parent / 'results'
    source = root / 'color_ris_reduction'
    out = root / 'color_ratio_sweep'
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((source / 'analysis.json').read_text())
    arrays = []
    for cid in metadata['class_ids']:
        with np.load(source / 'counts' / f'class_{cid:03d}.npz') as data:
            assert int(data['class_idx']) == cid and float(data['alpha']) == .95
            for record in json.loads(str(data['source_signatures'])):
                stat = Path(record['path']).stat()
                assert (stat.st_size, stat.st_mtime_ns) == (record['size'], record['mtime_ns'])
            counts = data['counts'].copy()
        assert counts.shape == (6, 10000, 3)
        arrays.append(counts)
    counts = np.concatenate(arrays, axis=1)
    area = counts[..., 0] / 4096.
    before = area[0]
    major = counts[0, :, 1:].max(-1)
    minor = counts[0, :, 1:].min(-1)
    valid = major > 0
    rows = []
    previous_one = np.zeros(before.shape, dtype=bool)
    # Include 5% to verify agreement with the preceding analysis.
    for ratio_pct in (5, 10, 20, 40):
        one = valid & (100 * minor < ratio_pct * major)
        coexist = valid & (100 * minor >= ratio_pct * major)
        np.testing.assert_array_equal(one.astype(int) + coexist, valid.astype(int))
        assert not np.any(previous_one & ~one)
        previous_one = one
        for threshold in (None, .05, .10, .20):
            eligible = np.ones(before.shape, dtype=bool) if threshold is None else before >= threshold
            for group, mask in [('one_color', one), ('coexistence', coexist)]:
                selected = mask & eligible
                n = int(selected.sum())
                assert n > 0
                b = before[selected]
                for rank in range(1, 6):
                    a = area[rank, selected]
                    below = None if threshold is None else int((a < threshold).sum())
                    rows.append(dict(color_ratio_pct=ratio_pct, group=group, rank=rank,
                        baseline_ris_threshold=threshold, cohort_count=n,
                        baseline_mean_area_pct=float(100 * b.mean()),
                        ablated_mean_area_pct=float(100 * a.mean()),
                        mean_sample_area_reduction_pp=float(100 * np.mean(b - a)),
                        below_threshold_count=below,
                        below_threshold_pct_of_original_cohort=None if below is None else 100 * below / n,
                        remaining_above_threshold_count=None if below is None else n - below))
            for rank in range(1, 6):
                pair = [r for r in rows if r['color_ratio_pct'] == ratio_pct and r['baseline_ris_threshold'] == threshold and r['rank'] == rank]
                assert len(pair) == 2
                selected = valid & eligible
                assert sum(r['cohort_count'] for r in pair) == int(selected.sum())
                np.testing.assert_allclose(sum(r['cohort_count'] * r['mean_sample_area_reduction_pp'] for r in pair),
                    100 * np.sum(before[selected] - area[rank, selected]), atol=1e-8)
                if threshold is not None:
                    assert sum(r['below_threshold_count'] for r in pair) == int(np.sum(area[rank, selected] < threshold))
    with (root / 'requested_ris_thresholds/summary.csv').open() as f:
        old = {(r['group'], int(r['rank']), r['baseline_ris_threshold']): r for r in csv.DictReader(f)}
    for r in rows:
        if r['color_ratio_pct'] == 5:
            prior = old[r['group'], r['rank'], '' if r['baseline_ris_threshold'] is None else str(r['baseline_ris_threshold'])]
            assert r['cohort_count'] == int(prior['cohort_count'])
            np.testing.assert_allclose(r['mean_sample_area_reduction_pp'], float(prior['mean_sample_area_reduction_pp']), atol=1e-12)
            if r['below_threshold_count'] is not None:
                assert r['below_threshold_count'] == int(prior['below_threshold_count'])
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    definitions = dict(n_classes=len(arrays), n_pairs=len(before), class_ids=metadata['class_ids'],
        color_ratio_pct=[5, 10, 20, 40], baseline_ris_thresholds=[None, .05, .10, .20],
        baseline='cfg_samples/cfg/w1; same class and seed; color groups and RIS cohorts fixed before removal.',
        one_color='max(B,W)>0 and 100*min(B,W) < color_ratio_pct*max(B,W); integer count comparison.',
        coexistence='max(B,W)>0 and 100*min(B,W) >= color_ratio_pct*max(B,W).',
        area_reduction='Mean(original RIS area - removed RIS area), full-image percentage points; increases included.',
        below_threshold='Count with original RIS area >= threshold and removed RIS area < threshold; percent denominator is original type/threshold cohort.',
        excluded='Original max(B,W)=0 is excluded from both groups.',
        validation='Source file fingerprints checked; 5% reproduces prior results; type partition and nesting checked; type-weighted area changes and crossing counts reconstruct the eligible population for every ratio.')
    (out / 'analysis.json').write_text(json.dumps(definitions, indent=2) + '\n')
    index = {(r['color_ratio_pct'], r['group'], r['rank'], r['baseline_ris_threshold']): r for r in rows}
    lines = ['# RIS reductions by black/white composition threshold', '',
        'Groups fixed at original w1. One color: min/max < ratio; coexistence: min/max >= ratio. Mean area reduction is in percentage points; crossing percentages use each original type/threshold cohort.', '',
        '| Ratio | Type | All samples | RIS >=5% | RIS >=10% | RIS >=20% |', '|---|---|---:|---:|---:|---:|']
    for pct in (10, 20, 40):
        for group in ('one_color', 'coexistence'):
            lines.append(f'| {pct}% | {group} | ' + ' | '.join(f'{index[pct, group, 1, t]["cohort_count"]:,}' for t in (None, .05, .10, .20)) + ' |')
    for pct in (10, 20, 40):
        lines += ['', f'## Color ratio {pct}%', '', 'Mean paired area reduction (%p)', '',
            '| Type | Mode | All | Original >=5% | Original >=10% | Original >=20% |', '|---|---|---:|---:|---:|---:|']
        for group in ('one_color', 'coexistence'):
            for rank in range(1, 6):
                lines.append(f'| {group} | u{rank} | ' + ' | '.join(f'{index[pct, group, rank, t]["mean_sample_area_reduction_pp"]:.4f}' for t in (None, .05, .10, .20)) + ' |')
        lines += ['', 'Number crossing below threshold (% of original cohort)', '',
            '| Type | Mode | >=5% to <5% | >=10% to <10% | >=20% to <20% |', '|---|---|---:|---:|---:|']
        for group in ('one_color', 'coexistence'):
            for rank in range(1, 6):
                rr = [index[pct, group, rank, t] for t in (.05, .10, .20)]
                lines.append(f'| {group} | u{rank} | ' + ' | '.join(f'{r["below_threshold_count"]:,} ({r["below_threshold_pct_of_original_cohort"]:.2f}%)' for r in rr) + ' |')
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
