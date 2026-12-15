#!/usr/bin/env python3
"""RIS magnitude attribution separated by the original black/white composition categories."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analyze_cfg_weight_ris_magnitude as base
from analyze_cfg_weight_ris_magnitude import source_signature
from analyze_cfg_weight_signed_ris_balance import (
    DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS,
    discover_common_classes, balanced_both_mask, one_color_dominant_mask, aggregate,
)
from plot_cfg_weight_ris_grouped_magnitude import group
TOP_K = 10
STEM = 'cfg_weight_ris_composition_grouped_magnitude'
CACHE_STEM = STEM
CATEGORIES = ('both_black_white', 'one_color_dominant', 'no_pure_black_white')

def prepare_inputs(class_idx, args):
    """Build missing basis and signed-count caches for newly requested classes."""
    from analyze import load_prefix_basis
    from ris_overlap_common import atomic_savez
    basis_path=args.results_root/'cache'/f'class_{class_idx:03d}_top25.npz'
    load_prefix_basis(args.data_root/f'class_{class_idx}/covariance.pt',basis_path,25)
    reference=args.results_root/'cfg_weight_signed_ris_balance/raw'/f'class_{class_idx:03d}.npz'
    if not reference.exists() or args.overwrite:
        absolute=np.empty((len(WEIGHTS),10000),dtype=np.uint16)
        white=np.empty_like(absolute)
        black=np.empty_like(absolute)
        for wi,w in enumerate(WEIGHTS):
            path=args.data_root/f'class_{class_idx}/cfg_samples/cfg/w{w:g}/final.npy'
            images=np.load(path,mmap_mode='r')
            assert images.shape==(10000,3,64,64)
            for start in range(0,len(images),args.batch_size):
                end=min(start+args.batch_size,len(images))
                x=np.asarray(images[start:end],dtype=np.float32)
                absolute[wi,start:end]=(np.abs(x)>.95).all(axis=1).sum(axis=(1,2))
                white[wi,start:end]=(x>.95).all(axis=1).sum(axis=(1,2))
                black[wi,start:end]=(x<-.95).all(axis=1).sum(axis=(1,2))
        atomic_savez(reference,schema_version=np.asarray(1),class_idx=np.asarray(class_idx),
                     weights=np.asarray(WEIGHTS),pixel_threshold=np.asarray(.95),
                     absolute_count=absolute,white_count=white,black_count=black)
    print(f'[prepared] class {class_idx}',flush=True)


def measure(class_idx, args):
    basis_path = sorted((args.results_root / 'cache').glob(f'class_{class_idx:03d}_top*.npz'))[0]
    reference = args.results_root / 'cfg_weight_signed_ris_balance/raw' / f'class_{class_idx:03d}.npz'
    sources = [args.data_root / f'class_{class_idx}/cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
    signature = source_signature([basis_path, reference, *sources])
    cache = args.results_root / CACHE_STEM / f'class_{class_idx:03d}.json'
    if cache.exists() and not args.overwrite:
        old = json.loads(cache.read_text())
        if old['sources'] == signature and old['schema_version'] == 1:
            return old['rows']
    with np.load(basis_path) as d:
        u = d['basis'][:, :TOP_K].astype(np.float64)
    np.testing.assert_allclose(u.T @ u, np.eye(TOP_K), atol=2e-6)
    with np.load(reference) as d:
        counts = d['absolute_count']
        both = balanced_both_mask(d['white_count'], d['black_count'], .05)
        one = one_color_dominant_mask(d['white_count'], d['black_count'], .05)
        categories = np.where(both, 0, np.where(one, 1, 2))
        np.testing.assert_array_equal(d['weights'], WEIGHTS)
    rows = []
    for wi, (w, path) in enumerate(zip(WEIGHTS, sources)):
        images = np.load(path, mmap_mode='r')
        assert images.shape == (10000, 3, 64, 64)
        total = np.zeros((3, 3, 3 + 2 * TOP_K), np.float64)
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
                for ci in range(3):
                    keep = (count[selected] >= math.ceil(threshold * 4096)) & (categories[wi, start:end][selected] == ci)
                    total[ci, ti, 0] += keep.sum()
                    total[ci, ti, 1] += count[selected][keep].sum()
                    total[ci, ti, 2] += denominator[keep].sum()
                    total[ci, ti, 3:3+TOP_K] += signed[keep].sum(axis=0)
                    total[ci, ti, 3+TOP_K:3+2*TOP_K] += unsigned[keep].sum(axis=0)
        for ci, category in enumerate(CATEGORIES):
            for ti, t in enumerate(RIS_COVERAGE_THRESHOLDS):
                values = total[ci, ti]
                row = dict(class_idx=class_idx, category=category, weight=w, ris_min_coverage=t,
                           n_ris_samples=int(values[0]), n_ris_pixels=int(values[1]),
                           total_absolute_magnitude=float(values[2]))
                for i in range(TOP_K):
                    row[f'u{i+1}_signed_magnitude'] = float(values[3+i])
                    row[f'u{i+1}_unsigned_magnitude'] = float(values[3+TOP_K+i])
                rows.append(row)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(schema_version=1, sources=signature, rows=rows), indent=2))
    return rows


def grouped(table):
    base.TOP_K = TOP_K
    result = group(base.percent_columns(table.copy()))
    result.insert(0, 'category', table.category.to_numpy())
    return result


def plot(summary, root, n_classes):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), sharey=True)
    keys = ['u1_percent', 'u2_u9_percent', 'rest_percent']
    labels = [r'$u_1$', r'$u_2$–$u_9$', 'Rest (including u10)']
    colors = ['#2563eb', '#e58b22', '#94a3b8']
    titles = ['Both black and white', 'One-color-dominant']
    for ci, category in enumerate(CATEGORIES[:2]):
        for ti, threshold in enumerate(RIS_COVERAGE_THRESHOLDS):
            ax = axes[ci, ti]
            sub = summary[(summary.category == category) & (summary.ris_min_coverage == threshold)].sort_values('weight')
            x = np.arange(len(sub))
            bottom = np.zeros(len(sub))
            for key, label, color in zip(keys, labels, colors):
                values = sub[key].to_numpy()
                if not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError('Stacked bars require finite nonnegative group contributions')
                ax.bar(x, values, bottom=bottom, width=.68, color=color, edgecolor='white', linewidth=.8, label=label)
                for xi, bot, val in zip(x, bottom, values):
                    ax.text(xi, bot+val/2, f'{val:.1f}%', ha='center', va='center', fontsize=10,
                            color='white' if key == 'u1_percent' else '#172033')
                bottom += values
            ax.set_title(f'{titles[ci]} · RIS ≥ {threshold:.0%}', fontsize=13, pad=12)
            ax.set_xticks(x, [f'{w:g}\nN={n:,}' for w,n in zip(sub.weight,sub.n_ris_samples)])
            ax.tick_params(axis='x',labelsize=9)
            ax.set_xlabel('CFG weight',fontsize=11)
            ax.set_ylim(0,100)
            ax.set_yticks(np.arange(0,101,20))
            ax.set_axisbelow(True)
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
            if ti == 0:
                ax.set_ylabel('Signed RIS magnitude contribution (%)')
    fig.suptitle('RIS pixel magnitude by black/white composition', fontsize=21,y=.985)
    fig.text(.5,.94,f'{n_classes} common classes · 10,000 images/class/weight · same class covariance eigenvectors\n'
             'Both: min(black, white)/max(black, white) ≥ 5%; one-color-dominant: ratio < 5%; both require max > 0',
             ha='center',va='top',fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=3, loc='lower center',bbox_to_anchor=(.5,.035),frameon=False,fontsize=12)
    fig.text(.5,.015,'Each bar sums to 100% of its own cohort RIS magnitude. No-pure-color samples are recorded separately in CSV.',ha='center',fontsize=10)
    fig.tight_layout(rect=(.01,.08,.99,.88),h_pad=2.5,w_pad=2)
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{STEM}.{ext}',dpi=210,bbox_inches='tight')
    plt.close(fig)


def main():
    global STEM
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA_ROOT)
    p.add_argument('--results-root',type=Path,default=DEFAULT_RESULTS_ROOT)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--additional-classes', type=int, nargs='*', default=[])
    args=p.parse_args()
    classes=json.loads((args.results_root/'cfg_weight_signed_ris_balance/manifest.json').read_text())['common_class_ids']
    assert len(classes)==47
    original_classes=classes.copy()
    classes=sorted(set(classes) | set(args.additional_classes))
    assert set(classes).issubset(discover_common_classes(args.data_root, WEIGHTS))
    if args.additional_classes:
        STEM=f'{CACHE_STEM}_{len(classes)}classes'
    for c in sorted(set(classes)-set(original_classes)):
        prepare_inputs(c,args)
    rows=[]
    started=time.monotonic()
    for j,c in enumerate(classes):
        rows.extend(measure(c,args))
        print(f'[{j+1}/{len(classes)}] class {c:03d}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    raw=pd.DataFrame(rows)
    tables=args.results_root/'tables'
    # Recombining all three categories must recover the prior full-RIS analysis,
    # including all per-class magnitudes, all ten components, and counts.
    cols=['n_ris_samples','n_ris_pixels','total_absolute_magnitude',
          *[f'u{i}_{kind}_magnitude' for i in range(1,11) for kind in ('signed','unsigned')]]
    index=['class_idx','weight','ris_min_coverage']
    combined=raw.groupby(index)[cols].sum().sort_index()
    old=pd.read_csv(tables/'cfg_weight_ris_top10_magnitude_per_class.csv').set_index(index).sort_index()
    base.TOP_K=TOP_K
    base.STEM='cfg_weight_ris_top10_magnitude'
    extra=[]
    for c in sorted(set(classes)-set(original_classes)):
        extra.extend(base.measure(c,args))
    if extra:
        old=pd.concat([old,pd.DataFrame(extra).set_index(index)[cols]]).sort_index()
    np.testing.assert_allclose(combined[cols],old[cols],rtol=1e-11,atol=1e-7)
    summary_raw=raw.groupby(['category','weight','ris_min_coverage'],as_index=False)[cols].sum()
    ref_rows,_=aggregate(classes,args.results_root/'cfg_weight_signed_ris_balance',WEIGHTS,RIS_COVERAGE_THRESHOLDS,.95,.05)
    ref=pd.DataFrame(ref_rows).set_index(['weight','ris_min_coverage']).sort_index()
    if args.additional_classes:
        ref.reset_index().to_csv(tables/f'cfg_weight_signed_ris_balance_{len(classes)}classes.csv',index=False)
    for category, field in zip(CATEGORIES, ('n_balanced_black_white','n_one_color_dominant','n_no_pure_black_or_white')):
        current=summary_raw[summary_raw.category==category].set_index(['weight','ris_min_coverage']).sort_index()
        np.testing.assert_array_equal(current.n_ris_samples,ref[field])
    summary=grouped(summary_raw)
    per_class=grouped(raw)
    summary.to_csv(tables/f'{STEM}.csv',index=False)
    per_class.to_csv(tables/f'{STEM}_per_class.csv',index=False)
    base.TOP_K=TOP_K
    base.percent_columns(summary_raw.copy()).to_csv(tables/f'{STEM}_top10.csv',index=False)
    plot(summary,args.results_root,len(classes))
    lines=['# RIS magnitude by black/white composition','',
           f'{len(classes)} classes, 10,000 samples/class/weight, fixed class covariance eigenvectors, and raw uncentered projections a_i = u_i^T x as the prior analysis.',
           'RIS pixels: all three RGB magnitudes > 0.95. Samples selected with RIS area >= 5%, 10%, or 20%.',
           'Classify each image using n_black (all RGB < -0.95) and n_white (all RGB > 0.95). Both black and white: max > 0 and min/max >= 0.05. One-color-dominant: max > 0 and min/max < 0.05. No-pure-color: both counts zero, reported separately.',
           'Within each image category use ALL its RIS pixels, not just black or white pixels. Each category is normalized by its own pooled RGB magnitude sum_RIS |x|.',
           'Signed contribution = 100 sum_RIS sign(x) a_i u_i / sum_RIS |x|. u2–u9 sums ranks 2 to 9. Rest = x - sum_{i=1}^9 a_i u_i (includes u10). Shares sum to 100%; this is magnitude attribution, not explained variance.',
           'Category and RIS cohort membership can change with weight. Zero-magnitude per-class cohorts have undefined percentages (blank CSV cells).',
           'Validated every image RIS count against cache; all 45 category cohort counts against signed-count aggregation for the selected classes; recombined categories reproduce independently computed full-RIS per-class counts, magnitude denominators, and all ten signed/unsigned contributions.', '']
    for category in CATEGORIES:
        lines += [f'## {category}', '', '| RIS | w | N | u1 (%) | u2–u9 (%) | Rest (%) |','|---:|---:|---:|---:|---:|---:|']
        for _,r in summary[summary.category==category].sort_values(['ris_min_coverage','weight']).iterrows():
            lines.append(f'| ≥{r.ris_min_coverage:.0%} | {r.weight:g} | {r.n_ris_samples:,} | {r.u1_percent:.2f} | {r.u2_u9_percent:.2f} | {r.rest_percent:.2f} |')
        lines.append('')
    (args.results_root/f'{STEM}_manifest.json').write_text(json.dumps(dict(class_ids=classes, added_classes=sorted(set(classes)-set(original_classes)), n_classes=len(classes), samples_per_class_weight=10000, weights=WEIGHTS),indent=2))
    (tables/f'{STEM}.md').write_text('\n'.join(lines)+'\n')
    print('[validated] all category counts and recombined per-class magnitudes match previous analyses',flush=True)
    print(summary[['category','weight','ris_min_coverage','u1_percent','u2_u9_percent','rest_percent']].round(2).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
