#!/usr/bin/env python3
"""Measure per-image RIS attribution concentration without changing samples or basis."""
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

from analyze_cfg_weight_signed_ris_balance import (
    DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS,
    balanced_both_mask, one_color_dominant_mask,
)
from analyze_cfg_weight_ris_magnitude import source_signature

STEM = 'sample_ris_concentration_50classes'
CATEGORIES = ('both_black_white', 'one_color_dominant', 'no_pure_black_white')


def measure(c, args):
    root = args.results_root
    bp = root / 'cache' / f'class_{c:03d}_top25.npz'
    cp = root / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz'
    paths = [args.data_root / f'class_{c}/cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
    signature = source_signature([bp, cp, *paths])
    cache = root / STEM / f'class_{c:03d}.npz'
    if cache.exists() and not args.overwrite:
        with np.load(cache) as d:
            if str(d['signature']) == json.dumps(signature) and int(d['schema']) == 1:
                return {k: d[k] for k in d.files if k not in ('signature', 'schema')}
    with np.load(bp) as d:
        u = d['basis'].astype(np.float64)
    assert u.shape == (12288, 25)
    np.testing.assert_allclose(u.T @ u, np.eye(25), atol=2e-6)
    with np.load(cp) as d:
        counts = d['absolute_count']
        white, black = d['white_count'], d['black_count']
        category = np.where(balanced_both_mask(white, black, .05), 0,
                            np.where(one_color_dominant_mask(white, black, .05), 1, 2))
        np.testing.assert_array_equal(d['weights'], WEIGHTS)
    chunks = []
    for wi, path in enumerate(paths):
        images = np.load(path, mmap_mode='r')
        assert images.shape == (10000, 3, 64, 64)
        checked = False
        for start in range(0, len(images), args.batch_size):
            end = min(start + args.batch_size, len(images))
            original = np.asarray(images[start:end], dtype=np.float32)
            mask = (np.abs(original) > .95).all(axis=1)
            count = mask.sum(axis=(1, 2))
            np.testing.assert_array_equal(count, counts[wi, start:end])
            np.testing.assert_array_equal((original > .95).all(axis=1).sum(axis=(1, 2)), white[wi, start:end])
            np.testing.assert_array_equal((original < -.95).all(axis=1).sum(axis=(1, 2)), black[wi, start:end])
            keep = count >= math.ceil(.05 * 4096)
            if not keep.any():
                continue
            x = original[keep].reshape(-1, 12288).astype(np.float64)
            assert np.isfinite(x).all()
            m = np.broadcast_to(mask[keep, None], (len(x), 3, 64, 64)).reshape(-1, 12288)
            a = x @ u
            denominator = (np.abs(x) * m).sum(axis=1)
            signed = a * ((np.sign(x) * m) @ u)
            unsigned = np.abs(a) * (m.astype(np.float64) @ np.abs(u))
            order = np.argsort(-signed, axis=1, kind='stable')
            # Independent spatial reconstruction check, including all pixels of the RIS mask.
            if not checked:
                residual = x - a @ u.T
                np.testing.assert_allclose(signed.sum(axis=1) + (np.sign(x)*residual*m).sum(axis=1), denominator, rtol=1e-10, atol=1e-8)
                explicit = np.stack([(np.sign(x)*a[:, i, None]*u[:, i]*m).sum(axis=1) for i in range(25)], axis=1)
                np.testing.assert_allclose(signed, explicit, rtol=1e-10, atol=1e-8)
                checked = True
            # Check whether top-2 signed attribution also reconstructs the spatial RIS values.
            ids = order[:, :2]
            q = np.sum(a[np.arange(len(x))[:, None], ids][:, :, None] * u.T[ids], axis=1)
            reconstruction_l1 = 1 - (np.abs(x-q)*m).sum(axis=1)/denominator
            chunks.append(dict(class_idx=np.full(len(x), c, np.int16),
                               weight_index=np.full(len(x), wi, np.uint8),
                               sample_index=(start+np.flatnonzero(keep)).astype(np.int16),
                               category=category[wi, start:end][keep].astype(np.uint8),
                               ris_count=count[keep].astype(np.uint16), denominator=denominator,
                               signed=signed, unsigned=unsigned,
                               top2_reconstruction_l1=reconstruction_l1))
    result = {k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, schema=1, signature=json.dumps(signature), **result)
    return result


def metrics(d):
    s, mag, denom = d['signed'], d['unsigned'], d['denominator']
    result = {}
    for k in (9, 25):
        ranked = np.sort(s[:, :k], axis=1)[:, ::-1]
        for n in (1, 2):
            result[f'top{n}_signed_u1_u{k}'] = ranked[:, :n].sum(axis=1)/denom
        result[f'residual_signed_after_u{k}'] = 1-s[:, :k].sum(axis=1)/denom
        result[f'negative_signed_mass_u1_u{k}'] = -np.minimum(s[:, :k], 0).sum(axis=1)/denom
    # A separate conditional measure; never interpreted as the fraction of actual RIS magnitude.
    for name, block in [('u2_u9', mag[:, 1:9]), ('u1_u25', mag)]:
        p = np.divide(block, block.sum(axis=1, keepdims=True),
                      out=np.full_like(block, np.nan), where=block.sum(axis=1, keepdims=True)>0)
        ranked = np.sort(p, axis=1)[:, ::-1]
        result[f'top1_unsigned_within_{name}'] = ranked[:, 0]
        result[f'top2_unsigned_within_{name}'] = ranked[:, :2].sum(axis=1)
        result[f'effective_modes_unsigned_within_{name}'] = 1/(p*p).sum(axis=1)
    result['top2_reconstruction_l1'] = d['top2_reconstruction_l1']
    return result


def validate_and_summarize(d, root):
    old = pd.read_csv(root/'tables/cfg_weight_ris_composition_grouped_magnitude_50classes_per_class.csv')
    for r in old.itertuples():
        keep = ((d['class_idx']==r.class_idx) & (d['weight_index']==WEIGHTS.index(r.weight)) &
                (d['category']==CATEGORIES.index(r.category)) & (d['ris_count']>=math.ceil(r.ris_min_coverage*4096)))
        assert keep.sum() == r.n_ris_samples
        assert d['ris_count'][keep].sum() == r.n_ris_pixels
        sums = d['signed'][keep].sum(axis=0)
        np.testing.assert_allclose(d['denominator'][keep].sum(), r.total_absolute_magnitude, rtol=1e-10, atol=1e-7)
        for actual, expected in [(sums[0], r.u1_signed_magnitude), (sums[1:9].sum(), r.u2_u9_signed_magnitude)]:
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-7)
    vals = metrics(d)
    rows, identities = [], []
    for ci, category in enumerate(CATEGORIES):
        for wi, w in enumerate(WEIGHTS):
            for t in RIS_COVERAGE_THRESHOLDS:
                keep = (d['category']==ci) & (d['weight_index']==wi) & (d['ris_count']>=math.ceil(t*4096))
                common = dict(category=category, weight=w, ris_min_coverage=t, n_samples=int(keep.sum()))
                for name, values in vals.items():
                    v = values[keep]
                    finite = v[np.isfinite(v)]
                    row = dict(**common, metric=name, n_defined=len(finite))
                    if len(finite):
                        row.update(mean=float(finite.mean()), p10=float(np.quantile(finite,.1)),
                                   p25=float(np.quantile(finite,.25)), median=float(np.median(finite)),
                                   p75=float(np.quantile(finite,.75)), p90=float(np.quantile(finite,.9)),
                                   min=float(finite.min()), max=float(finite.max()))
                        for cutoff in (.5,.8,.9,1.):
                            row[f'fraction_ge_{cutoff:g}'] = float((finite>=cutoff).mean())
                    rows.append(row)
                order = np.argsort(-d['signed'][keep], axis=1, kind='stable')[:, :2]+1
                for mode in range(1,26):
                    identities.append(dict(**common, mode=mode, top1_count=int((order[:,0]==mode).sum()),
                                           top2_count=int((order==mode).sum())))
    return pd.DataFrame(rows), pd.DataFrame(identities), vals


def plot(d, vals, root):
    colors = plt.cm.viridis(np.linspace(.08,.9,5))
    for suffix, metric, xlabel in [
        ('actual_magnitude', 'top2_signed_u1_u25', 'Top-2 signed contribution / actual RIS magnitude (%)'),
        ('within_u2_u9', 'top2_unsigned_within_u2_u9', 'Top-2 share of summed mode L1 magnitudes within u2–u9 (%)'),
    ]:
        fig, axes = plt.subplots(2,3,figsize=(16,8),sharex=True,sharey=True)
        for ci, label in enumerate(('Both black and white','One-color-dominant')):
            for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                ax = axes[ci,ti]
                for wi,w in enumerate(WEIGHTS):
                    keep = (d['category']==ci)&(d['weight_index']==wi)&(d['ris_count']>=math.ceil(t*4096))
                    v = vals[metric][keep]*100
                    v = np.sort(v[np.isfinite(v)])
                    # Exact empirical CDF; plotting every point preserves all tails.
                    ax.plot(v, np.arange(1,len(v)+1)/len(v)*100, color=colors[wi],lw=1.8,label=f'w={w:g}')
                ax.axvline(80,color='#777777',ls=':',lw=1)
                ax.axhline(50,color='#aaaaaa',ls=':',lw=1)
                ax.set_title(f'{label} · RIS ≥ {t:.0%}',fontsize=12)
                ax.grid(alpha=.15)
                ax.spines[['top','right']].set_visible(False)
                if ti==0: ax.set_ylabel('Samples at or below x (%)')
                if ci==1: ax.set_xlabel(xlabel,fontsize=9)
        axes[0,0].set_ylim(0,100)
        fig.suptitle('Per-sample concentration: modes ranked separately for each image',fontsize=18,y=.985)
        fig.text(.5,.935,'50 classes · same images, masks, raw projections and class basis · every image has equal weight',ha='center')
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.5,.035),frameon=False)
        note = ('Top-2 selected from u1–u25; denominator includes all RIS magnitude. Signed values are not clipped.'
                if suffix=='actual_magnitude' else 'Conditional concentration only: excludes u1 and u10 onward; not the fraction of total RIS magnitude.')
        fig.text(.5,.01,note,ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.09,1,.91))
        for ext in ('png','pdf'):
            fig.savefig(root/'figures'/f'{STEM}_{suffix}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(16,9),sharey=True)
    labels=('Largest mode per sample','Second-largest mode per sample','Remaining signed attribution')
    for ci,label in enumerate(('Both black and white','One-color-dominant')):
        for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
            ax=axes[ci,ti]
            ticks=[]
            for wi,w in enumerate(WEIGHTS):
                keep=(d['category']==ci)&(d['weight_index']==wi)&(d['ris_count']>=math.ceil(t*4096))
                first=vals['top1_signed_u1_u25'][keep].mean()*100
                both=vals['top2_signed_u1_u25'][keep].mean()*100
                heights=(first,both-first,100-both)
                # Diverging stacking preserves negative cohort means if encountered.
                positive=negative=0.
                for hi,(height,color,legend) in enumerate(zip(heights,('#2563eb','#e58b22','#94a3b8'),labels)):
                    bottom=positive if height>=0 else negative
                    ax.bar(wi,height,bottom=bottom,width=.68,color=color,edgecolor='white',label=legend if wi==0 else None)
                    ax.text(wi,bottom+height/2,f'{height:.1f}%',ha='center',va='center',fontsize=9,color='white' if hi==0 else '#172033')
                    if height>=0: positive+=height
                    else: negative+=height
                ticks.append(f'{w:g}\nN={keep.sum():,}')
            ax.set_xticks(range(5),ticks,fontsize=8)
            ax.set_xlabel('CFG weight')
            ax.set_title(f'{label} · RIS ≥ {t:.0%}',fontsize=12)
            ax.grid(axis='y',alpha=.15)
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            if ti==0: ax.set_ylabel('Mean per-sample signed RIS contribution (%)')
    fig.suptitle('RIS magnitude concentration after ranking modes within each sample',fontsize=18,y=.985)
    fig.text(.5,.935,'50 classes · each sample has equal weight · largest modes selected separately from u1–u25',ha='center')
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,.035),frameon=False)
    fig.text(.5,.012,'Rank 1 can be u2 in one image and u3 in another. Remaining attribution includes all unselected modes and the residual.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.095,1,.9),h_pad=2.5)
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{STEM}_ranked_mean.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)


def report(summary, root, classes):
    lines = ['# Sample-level RIS eigenmode concentration', '',
        '## Method', '',
        'All 50 original classes and all 10,000 stored images per class/weight were scanned. RIS and color categories are unchanged: all RGB |x|>0.95; sample RIS area >=5%, 10%, 20%; both means max(black,white)>0 and min/max>=0.05. Cohorts are nested and may change with CFG weight.',
        'No generated image, eigenvector, coefficient, mask, threshold, or sample selection was optimized or modified. Raw uncentered projection a_i=x^T u_i is identical to the original plot. Only within-image sorting and descriptive measurement are added.',
        'For each sample, D=sum_RIS |x| and s_i=a_i sum_RIS sign(x)u_i. Primary T_k=sum of k largest s_i / D. Each sample chooses its own modes; u2 for one image and u3 for another both count as rank 1. Report u1–u9 and u1–u25 candidate sets separately. No normalization over only the selected modes and no clipping of signed values. Negative attribution and values over 100% are retained; this is additive signed magnitude attribution, not explained variance or causality.',
        'Only the saved first 25 modes are individually measured. The residual is 1-sum_{i<=25}s_i/D, not a single eigenmode. These results do not establish which mode dominates among all 12,288 eigenmodes.',
        'Conditional concentration within u2–u9 uses b_i=sum_RIS |a_i u_i| and p_i=b_i/sum_{j=2..9}b_j. Top-2=sum of two largest p_i; effective mode count=1/sum p_i^2. This quantifies distribution of component L1 magnitudes within the orange group only, includes absolute component magnitudes before cancellation, and must not be read as total RIS coverage. The same conditional statistic for u1–u25 is saved in CSV.',
        'A spatial check for the primary top-2 pair is 1-sum_RIS |x-sum_selected a_i u_i|/D. It can be negative and is not clipped. Unlike signed attribution, it penalizes spatial over/undershoot. Modes are selected by signed contribution, not refit to minimize this error.',
        'All summaries weight individual images equally. Thresholds 50%, 80%, 90% are reported together; none is selected based on a favorable result. Undefined conditional metrics (zero denominator) remain NaN with n_defined reported.', '',
        '## Validation', '',
        'Every stored image RIS/white/black pixel count matches the reference cache. All 2,250 per-class/category/weight/threshold cohorts reproduce original sample counts, pixel counts, actual magnitude, u1 attribution, and summed u2–u9 attribution (floating-point tolerance). Explicit spatial projection and signed residual identity are checked once per class and weight. Source paths, sizes, and mtimes are stored in every per-class NPZ.', '',
        '## Measurements', '',
        'Values below are percentages except N. Top-1 and top-2 are selected from u1–u25. Conditional column uses u2–u9 only.', '']
    for category in CATEGORIES[:2]:
        lines += [f'### {category}', '', '| RIS ≥ | CFG | N | Top-1 median | Top-2 median | Top-2 ≥50% (samples) | ≥80% | ≥90% | Spatial score median | Conditional top-2 median |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for t in RIS_COVERAGE_THRESHOLDS:
            for w in WEIGHTS:
                sub=summary[(summary.category==category)&(summary.weight==w)&(summary.ris_min_coverage==t)].set_index('metric')
                one,two,spatial,cond=[sub.loc[k] for k in ('top1_signed_u1_u25','top2_signed_u1_u25','top2_reconstruction_l1','top2_unsigned_within_u2_u9')]
                lines.append(f'| {t:.0%} | {w:g} | {int(two.n_samples):,} | {100*one["median"]:.1f} | {100*two["median"]:.1f} | {100*two["fraction_ge_0.5"]:.1f} | {100*two["fraction_ge_0.8"]:.1f} | {100*two["fraction_ge_0.9"]:.1f} | {100*spatial["median"]:.1f} | {100*cond["median"]:.1f} |')
        lines.append('')
    lines += ['## Outputs', '', 'Per-class NPZ files contain every RIS>=5% sample with class, weight index, original sample index, category, RIS pixel count, D, all 25 signed/unsigned contributions, and top-2 spatial score. Summary CSV contains quantiles and exceedance rates; mode-identities CSV preserves the identity of dominant modes. Figures include per-sample rank-1/rank-2/remaining mean attribution and empirical CDFs without tail truncation.', '',
              'Reproduce: `OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/ris-mpl .venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_sample_ris_concentration.py`', '']
    (root/'tables'/f'{STEM}.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA_ROOT)
    p.add_argument('--results-root',type=Path,default=DEFAULT_RESULTS_ROOT)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--limit-classes',type=int,help='Smoke check only; does not write final summaries')
    args=p.parse_args()
    classes=json.loads((args.results_root/'cfg_weight_ris_composition_grouped_magnitude_50classes_manifest.json').read_text())['class_ids']
    assert len(classes)==50
    blocks=[]
    started=time.monotonic()
    for j,c in enumerate(classes[:args.limit_classes]):
        blocks.append(measure(c,args))
        print(f'[{j+1}/{args.limit_classes or len(classes)}] class {c}; {time.monotonic()-started:.1f}s',flush=True)
    if args.limit_classes:
        return
    data={k:np.concatenate([d[k] for d in blocks]) for k in blocks[0]}
    del blocks
    summary,identities,vals=validate_and_summarize(data,args.results_root)
    summary.to_csv(args.results_root/'tables'/f'{STEM}.csv',index=False)
    identities.to_csv(args.results_root/'tables'/f'{STEM}_mode_identities.csv',index=False)
    plot(data,vals,args.results_root)
    report(summary,args.results_root,classes)
    print(f'Done: {len(data["denominator"]):,} RIS>=5% image/weight observations; all reference checks passed.',flush=True)


if __name__=='__main__':
    main()
