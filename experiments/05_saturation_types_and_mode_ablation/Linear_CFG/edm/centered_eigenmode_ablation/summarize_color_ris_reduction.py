#!/usr/bin/env python3
"""Paired RIS area changes, with per-state and fixed-baseline color groups."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_pixels(path):
    images = np.load(path, mmap_mode='r')
    assert images.shape == (10000, 3, 64, 64), (path, images.shape)
    counts = np.empty((len(images), 3), dtype=np.int32)
    for start in range(0, len(images), 256):
        x = np.asarray(images[start:start + 256], dtype=np.float32)
        assert np.isfinite(x).all(), path
        counts[start:start + len(x), 0] = (np.abs(x) > .95).all(1).sum((1, 2))
        counts[start:start + len(x), 1] = (x > .95).all(1).sum((1, 2))
        counts[start:start + len(x), 2] = (x < -.95).all(1).sum((1, 2))
    assert np.all(counts[:, 1] + counts[:, 2] <= counts[:, 0])
    return counts


def groups(counts):
    major = counts[..., 1:].max(-1)
    minor = counts[..., 1:].min(-1)
    return {
        'all': np.ones(major.shape, dtype=bool),
        'one_color': (major > 0) & (20 * minor < major),
        'coexistence': (major > 0) & (20 * minor >= major),
        'no_black_or_white': major == 0,
    }


def reduction_row(before, after, **metadata):
    b, a = float(np.mean(before)), float(np.mean(after))
    return dict(**metadata, baseline_mean_area=b, ablated_mean_area=a,
                reduction_pp=100 * (b - a),
                relative_reduction_pct=100 * (b - a) / b if b else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/path/to/outputs/Covariance_ImageNetGenerated'))
    parser.add_argument('--output-root', type=Path, default=Path('/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/summarize_color_ris_reduction.py').parent / 'results/color_ris_reduction')
    args = parser.parse_args()
    out = args.output_root
    (out / 'counts').mkdir(parents=True, exist_ok=True)
    classes = sorted((p for p in args.data_root.glob('class_*')
                      if p.name[6:].isdigit() and (p / 'centered_eigenmode_ablation/w1/u1_removed').is_dir()),
                     key=lambda p: int(p.name[6:]))
    assert classes
    all_counts, source_records = [], []
    started = time.monotonic()
    for ci, class_dir in enumerate(classes):
        cid = int(class_dir.name[6:])
        root = class_dir / 'centered_eigenmode_ablation/w1'
        config = json.loads((root / 'config.json').read_text())
        assert config['class_idx'] == cid and config['n_samples'] == 10000
        assert config['seeds'] == {'start': 0, 'end': 9999}
        assert config['ranks'] == [1, 2, 3, 4, 5]
        paths = [class_dir / 'cfg_samples/cfg/w1/final.npy']
        paths += [root / f'u{k}_removed/final.npy' for k in range(1, 6)]
        signatures = [dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in paths]
        cache = out / 'counts' / f'class_{cid:03d}.npz'
        signature_json = json.dumps(signatures, sort_keys=True)
        counts = None
        if cache.exists():
            with np.load(cache) as saved:
                if str(saved['source_signatures']) == signature_json:
                    counts = saved['counts'].copy()
        if counts is None:
            counts = np.stack([count_pixels(p) for p in paths])
            assert signatures == [dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in paths]
            np.savez_compressed(cache, counts=counts, source_signatures=signature_json,
                                class_idx=cid, alpha=.95, columns=['absolute', 'white', 'black'])
        assert counts.shape == (6, 10000, 3)
        with np.load(root / 'ris_metrics.npz') as old:
            assert int(old['class_idx']) == cid and float(old['alpha']) == .95
            np.testing.assert_array_equal(old['ranks'], np.arange(1, 6))
            np.testing.assert_array_equal(counts[0, :, 0] / 4096., old['baseline_coverage'])
            np.testing.assert_array_equal(counts[1:, :, 0].T / 4096., old['ablated_coverage'])
        all_counts.append(counts)
        source_records.extend(signatures)
        print(f'Validated {ci + 1}/{len(classes)}: class {cid}, elapsed {time.monotonic() - started:.1f}s', flush=True)

    # State, pooled class/seed, count type; every state has exactly the same pairs.
    counts = np.concatenate(all_counts, axis=1)
    area = counts[..., 0] / 4096.
    masks = groups(counts)
    np.testing.assert_array_equal(sum(masks[g].astype(int) for g in list(masks)[1:]), np.ones(area.shape))
    rows, fixed_rows, prevalence, transitions, per_class, paired_rows = [], [], [], [], [], []
    for rank in range(1, 6):
        for name, mask in masks.items():
            # User's requested statistic: paired differences in fixed baseline groups.
            selected = mask[0]
            if selected.any():
                b, a = area[0, selected], area[rank, selected]
                paired = reduction_row(b, a, rank=rank, group=name, n_pairs=int(selected.sum()))
                paired.update(mean_sample_area_reduction_pp=float(100 * np.mean(b - a)),
                    decreased_count=int((a < b).sum()), increased_count=int((a > b).sum()),
                    unchanged_count=int((a == b).sum()),
                    positive_baseline_count=int((b > 0).sum()),
                    mean_sample_relative_reduction_pct=float(100 * np.mean((b[b > 0] - a[b > 0]) / b[b > 0])) if (b > 0).any() else None)
                np.testing.assert_allclose(paired['reduction_pp'], paired['mean_sample_area_reduction_pp'], atol=1e-12)
                paired_rows.append(paired)
            row = reduction_row(area[0] * mask[0], area[rank] * mask[rank], rank=rank, group=name,
                                n_pairs=area.shape[1], baseline_group_count=int(mask[0].sum()),
                                ablated_group_count=int(mask[rank].sum()))
            rows.append(row)
            for threshold in (0., .05, .10, .20, .50):
                cohort = mask[0] & ((area[0] > 0) if threshold == 0 else (area[0] >= threshold))
                if cohort.any():
                    b, a = area[0, cohort], area[rank, cohort]
                    fixed_rows.append(reduction_row(b, a, rank=rank, group=name, baseline_area_threshold=threshold,
                        cohort_count=int(cohort.sum()), area_decreased_fraction=float(np.mean(a < b)),
                        area_increased_fraction=float(np.mean(a > b))))
                b = mask[0] & ((area[0] > 0) if threshold == 0 else (area[0] >= threshold))
                a = mask[rank] & ((area[rank] > 0) if threshold == 0 else (area[rank] >= threshold))
                prevalence.append(dict(rank=rank, group=name, area_threshold=threshold,
                    baseline_count=int(b.sum()), ablated_count=int(a.sum()),
                    reduction_pp=float(100 * (b.mean() - a.mean())),
                    relative_reduction_pct=float(100 * (b.sum() - a.sum()) / b.sum()) if b.any() else None))
        current = [r for r in rows if r['rank'] == rank]
        np.testing.assert_allclose(current[0]['reduction_pp'], sum(r['reduction_pp'] for r in current[1:]), atol=1e-12)
        labels = dict(one_color=masks['one_color'], coexistence=masks['coexistence'],
                      mixed_color_only=masks['no_black_or_white'] & (area > 0), no_ris=area == 0)
        for before_name, before_mask in labels.items():
            for after_name, after_mask in labels.items():
                transitions.append(dict(rank=rank, baseline_type=before_name, ablated_type=after_name,
                                        count=int((before_mask[0] & after_mask[rank]).sum())))
        assert sum(r['count'] for r in transitions if r['rank'] == rank) == area.shape[1]
        for class_dir, class_counts in zip(classes, all_counts):
            class_area = class_counts[..., 0] / 4096.
            for name, mask in groups(class_counts).items():
                per_class.append(reduction_row(class_area[0] * mask[0], class_area[rank] * mask[rank],
                                               class_idx=int(class_dir.name[6:]), rank=rank, group=name))
    write_csv(out / 'area_reduction.csv', rows)
    write_csv(out / 'paired_sample_area_reduction.csv', paired_rows)
    write_csv(out / 'fixed_baseline_cohorts.csv', fixed_rows)
    write_csv(out / 'prevalence_reduction.csv', prevalence)
    write_csv(out / 'type_transitions.csv', transitions)
    write_csv(out / 'per_class_area_reduction.csv', per_class)
    definitions = dict(n_classes=len(classes), n_pairs=area.shape[1], class_ids=[int(p.name[6:]) for p in classes],
        ris='All three RGB channels satisfy abs(x)>0.95, evaluated in float32 on stored images.',
        white='All three channels >0.95.', black='All three channels <-0.95.',
        one_color='max(white,black)>0 and 20*min(white,black)<max(white,black).',
        coexistence='max(white,black)>0 and 20*min(white,black)>=max(white,black).',
        main_metric='paired_sample_area_reduction.csv: mean(original RIS area - ablated RIS area) across paired class/seed samples. Color groups fixed from original cfg_samples/cfg/w1. All-sample group includes zero-RIS originals. No image-level RIS area cutoff.',
        supplementary_state_metric='area_reduction.csv: mean(area * group indicator) over ALL paired images, classified separately before/after.',
        mean_sample_relative_reduction_pct='Supplement: mean of (original area - ablated area)/original area over positive-baseline samples only. Distinct from primary absolute area difference and ratio of group means.',
        reduction_pp='100*(baseline mean area - ablated mean area); positive means reduction.',
        relative_reduction_pct='100*(baseline mean area - ablated mean area)/baseline mean area.',
        residual='RIS with no white or black pixels is excluded from both color groups and recorded separately.',
        fixed_cohorts='Supplement: groups fixed from baseline, RIS area measured on the same images after ablation; threshold 0 means strictly positive area.',
        validation='All 342 image arrays recomputed; class/seed metadata and all RIS counts matched against existing metrics; exact type partitions and area decomposition checked.',
        sources=source_records)
    (out / 'analysis.json').write_text(json.dumps(definitions, indent=2) + '\n')
    report = [f'# Paired RIS area reduction\n\n{len(classes)} classes, {area.shape[1]:,} class/seed pairs per mode.',
        'Baseline: cfg_samples/cfg/w1. Groups are fixed using baseline white/black area: one color has min/max < 0.05; coexistence has min/max >= 0.05. No RIS-area cutoff.',
        'Each value is mean(original RIS area - removed RIS area), in percentage points of the full image. Increases are included as negative reductions.',
        '| Removed mode | All samples | Baseline one color | Baseline coexistence |\n|---|---:|---:|---:|']
    for rank in range(1, 6):
        rr = {r['group']: r for r in paired_rows if r['rank'] == rank}
        report[-1] += f"\n| u{rank} | " + ' | '.join(f"{rr[g]['mean_sample_area_reduction_pp']:.6f}" for g in ('all', 'one_color', 'coexistence')) + ' |'
        np.testing.assert_allclose(rr['all']['mean_sample_area_reduction_pp'],
            sum(r['n_pairs'] * r['mean_sample_area_reduction_pp'] for g, r in rr.items() if g != 'all') / area.shape[1], atol=1e-12)
    report.append('\nBaseline group sizes and mean RIS areas:')
    for r in paired_rows:
        if r['rank'] == 1:
            report.append(f"- {r['group']}: {r['n_pairs']:,} samples, {100 * r['baseline_mean_area']:.6f}% mean RIS area.")
    report.append('\nAll image pixel counts exactly match existing RIS metric caches. Paired group changes reconstruct the all-sample change after sample-count weighting. Sources and full definitions: analysis.json.')
    (out / 'README.md').write_text('\n\n'.join(report) + '\n')
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
