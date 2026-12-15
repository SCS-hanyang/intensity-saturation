#!/usr/bin/env python3
"""Attribute raw RIS pixel magnitude to fixed class covariance eigenvectors.

For each image x (raw, unclipped CHW output), a_i = u_i.T @ x.
L1 attribution = sum_RIS sign(x) * a_i*u_i / sum_RIS abs(x).
This is an exact signed attribution of magnitude, not explained variance, a
regression fit, or a percentage normalized over only the selected PCs.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from analyze_cfg_weight_signed_ris_balance import (
    DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, WEIGHTS,
    RIS_COVERAGE_THRESHOLDS, discover_common_classes,
)

TOP_K = 5
STEM = 'cfg_weight_ris_top5_magnitude'


def source_signature(paths):
    return [{ 'path': str(p.resolve()), 'size': p.stat().st_size,
              'mtime_ns': p.stat().st_mtime_ns } for p in paths]


def measure(class_idx, args):
    basis_path = sorted((args.results_root / 'cache').glob(f'class_{class_idx:03d}_top*.npz'))[0]
    reference = args.results_root / 'cfg_weight_signed_ris_balance/raw' / f'class_{class_idx:03d}.npz'
    sources = [args.data_root / f'class_{class_idx}/cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
    signature = source_signature([basis_path, reference, *sources])
    cache = args.results_root / STEM / f'class_{class_idx:03d}.json'
    if cache.exists() and not args.overwrite:
        old = json.loads(cache.read_text())
        if old['sources'] == signature and old['schema_version'] == 1:
            return old['rows']
    with np.load(basis_path) as d:
        u = d['basis'][:, :TOP_K].astype(np.float64)
    np.testing.assert_allclose(u.T @ u, np.eye(TOP_K), atol=2e-6)
    with np.load(reference) as d:
        counts = d['absolute_count']
        np.testing.assert_array_equal(d['weights'], WEIGHTS)
    rows = []
    for wi, (w, path) in enumerate(zip(WEIGHTS, sources)):
        images = np.load(path, mmap_mode='r')
        assert images.shape == (10000, 3, 64, 64)
        total = np.zeros((3, 3 + 2 * TOP_K), np.float64)
        # n, RIS pixels, |x|, signed component magnitudes (TOP_K),
        # unsigned component magnitudes (TOP_K).
        for start in range(0, len(images), args.batch_size):
            end = min(start + args.batch_size, len(images))
            original = np.asarray(images[start:end], dtype=np.float32)
            mask = (np.abs(original) > .95).all(axis=1)
            count = mask.sum(axis=(1, 2))
            np.testing.assert_array_equal(count, counts[wi, start:end])
            selected = count >= math.ceil(.05 * 4096)
            if not selected.any():
                continue
            x = original[selected].reshape(-1, 12288).astype(np.float64)
            if not np.isfinite(x).all():
                raise ValueError(f'Nonfinite image: {class_idx}, {w}')
            m = np.broadcast_to(mask[selected, None], (len(x), 3, 64, 64)).reshape(-1, 12288)
            a = x @ u
            denominator = (np.abs(x) * m).sum(axis=1)
            signed = a * ((np.sign(x) * m) @ u)
            unsigned = np.abs(a) * (m.astype(np.float64) @ np.abs(u))
            # Independent explicit reconstruction identity on one batch per weight.
            if start == 0:
                residual = x - a @ u.T
                np.testing.assert_allclose(signed.sum(axis=1) + (np.sign(x)*residual*m).sum(axis=1), denominator, rtol=1e-10, atol=1e-8)
            for ti, threshold in enumerate(RIS_COVERAGE_THRESHOLDS):
                keep = count[selected] >= math.ceil(threshold * 4096)
                total[ti, 0] += keep.sum()
                total[ti, 1] += count[selected][keep].sum()
                total[ti, 2] += denominator[keep].sum()
                total[ti, 3:3+TOP_K] += signed[keep].sum(axis=0)
                total[ti, 3+TOP_K:3+2*TOP_K] += unsigned[keep].sum(axis=0)
        for ti, t in enumerate(RIS_COVERAGE_THRESHOLDS):
            row = dict(class_idx=class_idx, weight=w, ris_min_coverage=t,
                       n_ris_samples=int(total[ti, 0]), n_ris_pixels=int(total[ti, 1]),
                       total_absolute_magnitude=float(total[ti, 2]))
            for i in range(TOP_K):
                row[f'u{i+1}_signed_magnitude'] = float(total[ti, 3+i])
                row[f'u{i+1}_unsigned_magnitude'] = float(total[ti, 3+TOP_K+i])
            rows.append(row)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(schema_version=1, sources=signature, rows=rows), indent=2))
    return rows


def percent_columns(table):
    for i in range(1, TOP_K+1):
        table[f'u{i}_percent'] = 100 * table[f'u{i}_signed_magnitude'] / table.total_absolute_magnitude
        table[f'u{i}_unsigned_percent'] = 100 * table[f'u{i}_unsigned_magnitude'] / table.total_absolute_magnitude
    table[f'top{TOP_K}_percent'] = table[[f'u{i}_percent' for i in range(1, TOP_K+1)]].sum(axis=1)
    table['top5_percent'] = table[[f'u{i}_percent' for i in range(1, 6)]].sum(axis=1)
    table['residual_percent'] = 100 - table[f'top{TOP_K}_percent']
    return table


def plot(table, root, n_classes):
    colors = ['#2563eb', '#e58b22', '#1b9e77', '#a456b5', '#dd5263',
              '#0891b2', '#8b6a36', '#64748b', '#a3a318', '#d946ae']
    groups = [list(range(1, min(TOP_K, 5)+1))]
    if TOP_K > 5:
        groups.append(list(range(6, TOP_K+1)))
    fig, axes = plt.subplots(len(groups)+1, 3, figsize=(17, 13 if TOP_K > 5 else 10),
                             gridspec_kw={'height_ratios': [1]*len(groups)+[1.45]})
    for ti, threshold in enumerate(RIS_COVERAGE_THRESHOLDS):
        sub = table[table.ris_min_coverage == threshold].sort_values('weight')
        for gi, ranks in enumerate(groups):
            ax = axes[gi, ti]
            for i in ranks:
                ax.plot(range(len(WEIGHTS)), sub[f'u{i}_percent'], 'o-', color=colors[i-1], label=f'$u_{{{i}}}$', lw=2)
            ax.axhline(0, color='#999999', lw=.8)
            ax.set_title(f'RIS ≥ {threshold:.0%} · u{ranks[0]}–u{ranks[-1]}', fontsize=14)
            ax.set_xticks(range(len(WEIGHTS)), [f'{w:g}' for w in WEIGHTS])
            ax.set_xlabel('CFG weight')
            ax.grid(axis='y', alpha=.22)
            values = table[[f'u{i}_percent' for i in ranks]]
            pad = max(.25, values.max().max()*.08)
            ax.set_ylim(min(0, values.min().min()-pad), values.max().max()+pad)
            if ti == 0:
                ax.set_ylabel('Signed magnitude contribution (%)')
            if ti == 1:
                ax.legend(ncol=len(ranks), fontsize=9, loc='upper center', frameon=False)
        ax = axes[-1, ti]
        ax.axis('off')
        fields = [(f'u{i}', f'u{i}_percent') for i in range(1, TOP_K+1)]
        fields += [('Top 5', 'top5_percent')]
        if TOP_K > 5:
            fields += [(f'Top {TOP_K}', f'top{TOP_K}_percent')]
        fields += [('Rest', 'residual_percent')]
        cells = [[label, *[f'{v:.2f}' for v in sub[key]]] for label, key in fields]
        tab = ax.table(cellText=cells, colLabels=['Component', *[f'w={w:g}' for w in WEIGHTS]],
                       loc='center', cellLoc='center')
        tab.auto_set_font_size(False)
        tab.set_fontsize(10)
        tab.scale(1, 1.5)
        for (r,c), obj in tab.get_celld().items():
            obj.set_edgecolor('#dddddd')
            if r == 0 or r > TOP_K:
                obj.set_facecolor('#edf1f7')
            elif c == 0:
                obj.get_text().set_color(colors[r-1])
        ax.set_title('Magnitude attribution (%)', fontsize=11, pad=4)
    fig.suptitle(f'Top-{TOP_K} eigenvector contributions to RIS pixel magnitude', fontsize=20, y=.985)
    fig.text(.5, .949, f'{n_classes} common classes · 10,000 images/class/weight · all RIS colors · raw, unclipped outputs\n'
             r'$a_i=u_i^T x$; contribution $=100\,\sum_{n,p\in RIS}\mathrm{sign}(x_{np})a_{ni}u_{ip}/\sum_{n,p\in RIS}|x_{np}|$',
             ha='center', va='top', fontsize=11)
    fig.text(.5,.015, f'Fixed class covariance basis; pooled RGB magnitude. u1–u{TOP_K} + Rest = 100%. Top totals are cumulative.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(.01,.035,.99,.91), h_pad=2)
    for ext in ('png','pdf'):
        fig.savefig(root / 'figures' / f'{STEM}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    global TOP_K, STEM
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA_ROOT)
    p.add_argument('--results-root',type=Path,default=DEFAULT_RESULTS_ROOT)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--top-k', type=int, choices=(5, 10), default=5)
    args=p.parse_args()
    TOP_K=args.top_k
    STEM=f'cfg_weight_ris_top{TOP_K}_magnitude'
    manifest=json.loads((args.results_root/'cfg_weight_signed_ris_balance/manifest.json').read_text())
    classes=manifest['common_class_ids']
    available=discover_common_classes(args.data_root,WEIGHTS)
    assert set(classes).issubset(available), 'Missing original dataset classes'
    assert len(classes)==47, f'Expected original 47 common classes, got {len(classes)}'
    all_rows=[]
    started=time.monotonic()
    for j,c in enumerate(classes):
        all_rows.extend(measure(c,args))
        print(f'[{j+1}/{len(classes)}] class {c:03d}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    per_class=pd.DataFrame(all_rows)
    summary=per_class.drop(columns='class_idx').groupby(['weight','ris_min_coverage'],as_index=False).sum()
    reference=pd.read_csv(args.results_root / 'tables/cfg_weight_signed_ris_balance.csv')
    joined=summary.merge(reference,on=['weight','ris_min_coverage'],suffixes=('','_reference'),validate='one_to_one')
    np.testing.assert_array_equal(joined.n_ris_samples,joined.n_ris_samples_reference)
    summary=percent_columns(summary)
    per_class=percent_columns(per_class)
    tables=args.results_root/'tables'
    previous_path=tables/'cfg_weight_ris_top5_magnitude.csv'
    if TOP_K == 10 and previous_path.exists():
        previous=pd.read_csv(previous_path).set_index(['weight','ris_min_coverage']).sort_index()
        current=summary.set_index(['weight','ris_min_coverage']).sort_index()
        columns=['n_ris_samples','n_ris_pixels','total_absolute_magnitude',
                 *[f'u{i}_percent' for i in range(1,6)]]
        np.testing.assert_allclose(current[columns], previous[columns], rtol=1e-12, atol=1e-8)
        print('[validated] u1–u5 and cohort quantities match previous top-five analysis', flush=True)
    summary.to_csv(tables/f'{STEM}.csv',index=False)
    per_class.to_csv(tables/f'{STEM}_per_class.csv',index=False)
    plot(summary,args.results_root,len(classes))
    lines=['# RIS pixel magnitude attribution across CFG weights','',
           'Uses the exact 47-class, 10,000-image/class/weight dataset of cfg_weight_signed_ris_balance.png.',
           'RIS pixel mask: all three raw RGB channel magnitudes > 0.95. Cohorts: mask area >= 5%, 10%, 20% (nested, not disjoint bins).',
           'All RIS samples are included, including both-color, one-color-dominant, and mixed-sign-only samples.',
           'Cohort membership is selected independently at each weight, as in the original figure; differences combine changed outputs and changed cohort composition, not a fixed-cohort causal comparison.',
           '',
           'For each raw, unclipped image x, use the same fixed class-conditional covariance eigenvectors across weights: a_i = u_i^T x. No centering, no coefficient refitting inside the RIS mask, and no new PCA on the selected cohort.',
           'Signed magnitude attribution (%) = 100 * sum_RIS sign(x) a_i u_i / sum_RIS |x|, summing over samples and RGB channel values.',
           'The denominator is the actual RIS magnitude, not the sum of just the selected components. Results pool magnitude across all selected pixels/classes; they are not averages of per-image percentages.',
           f'Residual = x - sum_i a_i u_i. Its signed magnitude attribution plus u1–u{TOP_K} is exactly 100%. Negative contribution opposes the observed sign; values above 100% can occur with cancellation. This is an attribution identity, not causal effect or statistical explained variance.',
           'Raw projection includes the mean component along each u_i because the target is the actual pixel magnitude. It does not measure the centered variation around the class mean.',
           'CSV also reports unsigned component magnitude ratios, sum_RIS |a_i u_i| / sum_RIS |x|; these are non-additive and should not be read as an explained partition.',
           '', 'Validation: basis orthonormality; every image RIS count exactly matches the original signed-RIS cache; all 15 aggregate cohort sizes match the original figure table; direct residual reconstruction identity checked on available first batches.', '']
    for t in RIS_COVERAGE_THRESHOLDS:
        lines.extend([f'## RIS ≥ {t:.0%}', '', '| w | N | ' + ' | '.join(f'u{i} (%)' for i in range(1, TOP_K+1)) + f' | Top {TOP_K} (%) | Rest (%) |', '|' + '---:|' * (TOP_K+4)])
        for _,r in summary[summary.ris_min_coverage==t].iterrows():
            vals=[r[f'u{i}_percent'] for i in range(1,TOP_K+1)]+[r[f'top{TOP_K}_percent'],r.residual_percent]
            lines.append(f'| {r.weight:g} | {int(r.n_ris_samples):,} | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
        lines.append('')
    (tables/f'{STEM}.md').write_text('\n'.join(lines))
    print(summary[['weight','ris_min_coverage',*[f'u{i}_percent' for i in range(1,TOP_K+1)],'residual_percent']].to_string(index=False),flush=True)

if __name__=='__main__':
    main()
