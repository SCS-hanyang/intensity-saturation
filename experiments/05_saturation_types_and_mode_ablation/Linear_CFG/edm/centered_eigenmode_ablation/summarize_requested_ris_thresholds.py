#!/usr/bin/env python3
"""Mean paired area decrease and threshold exits in fixed original-w1 cohorts."""
import csv
import json
from pathlib import Path

import numpy as np


def main():
    root = Path('/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/summarize_requested_ris_thresholds.py').parent / 'results'
    source = root / 'color_ris_reduction'
    out = root / 'requested_ris_thresholds'
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((source / 'analysis.json').read_text())
    arrays = []
    for cid in metadata['class_ids']:
        with np.load(source / 'counts' / f'class_{cid:03d}.npz') as data:
            assert int(data['class_idx']) == cid and float(data['alpha']) == .95
            for record in json.loads(str(data['source_signatures'])):
                stat = Path(record['path']).stat()
                assert stat.st_size == record['size'] and stat.st_mtime_ns == record['mtime_ns']
            counts = data['counts'].copy()
        assert counts.shape == (6, 10000, 3)
        arrays.append(counts)
    counts = np.concatenate(arrays, axis=1)
    area = counts[..., 0] / 4096.
    before = area[0]
    major = counts[0, :, 1:].max(-1)
    minor = counts[0, :, 1:].min(-1)
    groups = dict(all=np.ones(before.shape, dtype=bool),
                  one_color=(major > 0) & (20 * minor < major),
                  coexistence=(major > 0) & (20 * minor >= major))
    rows = []
    for group, mask in groups.items():
        for threshold in (None, .05, .10, .20):
            selected = mask if threshold is None else mask & (before >= threshold)
            n = int(selected.sum())
            assert n > 0
            b = before[selected]
            for rank in range(1, 6):
                a = area[rank, selected]
                below = None if threshold is None else int((a < threshold).sum())
                if below is not None:
                    assert below <= int((a < b).sum())
                rows.append(dict(group=group, rank=rank, baseline_ris_threshold=threshold,
                    cohort_count=n, baseline_mean_area_pct=float(b.mean() * 100),
                    ablated_mean_area_pct=float(a.mean() * 100),
                    mean_sample_area_reduction_pp=float(np.mean(b - a) * 100),
                    relative_reduction_of_mean_pct=float((b.mean() - a.mean()) / b.mean() * 100),
                    below_threshold_count=below,
                    below_threshold_pct_of_original_cohort=None if below is None else 100 * below / n,
                    remaining_above_threshold_count=None if below is None else n - below,
                    area_decreased_count=int((a < b).sum()), area_increased_count=int((a > b).sum())))
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Independently reconcile with the earlier fixed-cohort analysis, if present.
    previous = root / 'baseline_ris_cohorts/baseline_cohort_summary.csv'
    if previous.exists():
        with previous.open() as f:
            old = {(int(r['rank']), float(r['threshold'])): r for r in csv.DictReader(f)}
        for row in rows:
            if row['group'] != 'all' or row['baseline_ris_threshold'] is None:
                continue
            prior = old[(row['rank'], row['baseline_ris_threshold'])]
            assert int(prior['cohort_count']) == row['cohort_count']
            assert int(prior['below_threshold_count']) == row['below_threshold_count']
            np.testing.assert_allclose(float(prior['mean_area_reduction']) * 100,
                                       row['mean_sample_area_reduction_pp'], atol=1e-12)
    definitions = dict(class_ids=metadata['class_ids'], total_pairs=len(before),
        baseline='cfg_samples/cfg/w1, same class and seed as each removed mode',
        ris='Fraction of pixels with all three abs(RGB)>0.95; stored image values converted to float32.',
        cohort='Fixed baseline RIS area >= threshold; thresholds are nested. All includes zero-RIS originals.',
        area_reduction='Mean of per-sample (original RIS area - removed RIS area), in full-image percentage points, including increases.',
        sample_count_reduction='Within each original threshold cohort, count of samples whose removed RIS area is strictly below that same threshold.',
        sample_count_denominator='Original number of samples in the corresponding threshold cohort.',
        color_groups='Additional CSV rows use fixed original-w1 groups: one color min(B,W)/max(B,W)<0.05, coexistence >=0.05, max(B,W)>0.',
        validation='Source file sizes and modification times match verified pixel-count caches; exact agreement with prior baseline cohort analysis.')
    (out / 'analysis.json').write_text(json.dumps(definitions, indent=2) + '\n')
    main_rows = {(r['rank'], r['baseline_ris_threshold']): r for r in rows if r['group'] == 'all'}
    lines = ['# RIS decrease in fixed original-w1 cohorts', '',
        f'{len(metadata["class_ids"])} classes; {len(before):,} paired samples per mode.', '',
        'Mean of individual (original - removed) RIS area, in percentage points of the full image. Groups fixed before removal; increases included.', '',
        '| Removed | All | Original >=5% | Original >=10% | Original >=20% |',
        '|---|---:|---:|---:|---:|']
    for rank in range(1, 6):
        lines.append(f'| u{rank} | ' + ' | '.join(f'{main_rows[rank, t]["mean_sample_area_reduction_pp"]:.6f}' for t in (None, .05, .10, .20)) + ' |')
    lines += ['', 'Number falling strictly below the same threshold (percentage of original cohort):', '',
        '| Removed | Below 5% | Below 10% | Below 20% |', '|---|---:|---:|---:|']
    for rank in range(1, 6):
        lines.append(f'| u{rank} | ' + ' | '.join(f'{main_rows[rank, t]["below_threshold_count"]:,} ({main_rows[rank, t]["below_threshold_pct_of_original_cohort"]:.2f}%)' for t in (.05, .10, .20)) + ' |')
    lines += ['', 'Original cohorts (nested):', '']
    for t in (.05, .10, .20):
        r = main_rows[1, t]
        lines.append(f'- >={t * 100:g}%: {r["cohort_count"]:,} images, mean original RIS area {r["baseline_mean_area_pct"]:.6f}%.')
    lines += ['', 'Crossing counts exclude newly introduced above-threshold images outside the original cohort; these are cohort exits, not net prevalence changes.']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
