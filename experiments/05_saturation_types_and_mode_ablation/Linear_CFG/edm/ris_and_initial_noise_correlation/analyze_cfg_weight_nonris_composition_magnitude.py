#!/usr/bin/env python3
"""Add non-RIS region attribution for the same 50-class RIS image cohorts."""
import json
import math
import time
import shutil
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_cfg_weight_signed_ris_balance import (
    DEFAULT_RESULTS_ROOT, DEFAULT_DATA_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS,
    balanced_both_mask, one_color_dominant_mask,
)
from analyze_cfg_weight_ris_magnitude import source_signature
from analyze_cfg_weight_ris_composition_magnitude import grouped, CATEGORIES
ROOT=DEFAULT_RESULTS_ROOT
TOP_K=10
CACHE_STEM='cfg_weight_nonris_composition_magnitude_50classes'
ORIGINAL='cfg_weight_ris_composition_grouped_magnitude_50classes'
STEM=ORIGINAL+'_with_nonris'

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
            m = ~m  # Complement of the spatial RIS mask, including all RGB channels.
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


def plot(table, low=None, output_stem=None):
    if low is None:
        fig,axes=plt.subplots(4,3,figsize=(17,17),sharey=True)
    else:
        fig=plt.figure(figsize=(17,21))
        grid=fig.add_gridspec(5,3)
        axes=np.asarray([[fig.add_subplot(grid[r,c]) for c in range(3)] for r in range(4)])
        low_ax=fig.add_subplot(grid[4,:])
    colors=['#2563eb','#e58b22','#94a3b8']
    keys=['u1_percent','u2_u9_percent','rest_percent']
    labels=[r'$u_1$',r'$u_2$–$u_9$','Rest (including u10)']
    ymin,ymax=0.,100.
    for ri,region in enumerate(('ris','nonris')):
        for ci,category in enumerate(CATEGORIES[:2]):
            for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                ax=axes[2*ri+ci,ti]
                sub=table[(table.region==region)&(table.category==category)&(table.ris_min_coverage==t)].sort_values('weight')
                x=np.arange(len(sub))
                pos=np.zeros(len(sub)); neg=np.zeros(len(sub))
                for key,label,color in zip(keys,labels,colors):
                    v=sub[key].to_numpy()
                    assert np.isfinite(v).all()
                    bottom=np.where(v>=0,pos,neg)
                    ax.bar(x,v,bottom=bottom,width=.68,color=color,edgecolor='white',linewidth=.8,label=label)
                    for xi,b,y in zip(x,bottom,v):
                        ax.text(xi,b+y/2,f'{y:.1f}%',ha='center',va='center',fontsize=10,
                                color='white' if key=='u1_percent' else '#172033')
                    pos+=np.maximum(v,0); neg+=np.minimum(v,0)
                ymax=max(ymax,float(pos.max())); ymin=min(ymin,float(neg.min()))
                title='Both black and white' if ci==0 else 'One-color-dominant'
                area='RIS pixels' if ri==0 else 'Non-RIS pixels'
                ax.set_title(f'{title} · RIS ≥ {t:.0%}\n{area}',fontsize=13,pad=10)
                ax.set_xticks(x,[f'{w:g}\nN={n:,}' for w,n in zip(sub.weight,sub.n_ris_samples)])
                ax.tick_params(axis='x',labelsize=9)
                ax.set_xlabel('CFG weight')
                ax.set_axisbelow(True); ax.grid(axis='y',alpha=.2)
                ax.spines[['top','right']].set_visible(False)
                if ti==0:
                    ax.set_ylabel('Signed magnitude contribution (%)')
    if low is not None:
        low=low.sort_values('weight')
        x=np.arange(len(low)); pos=np.zeros(len(low)); neg=np.zeros(len(low))
        for key,label,color in zip(keys,labels,colors):
            v=low[key].to_numpy()
            assert np.isfinite(v).all()
            bottom=np.where(v>=0,pos,neg)
            low_ax.bar(x,v,bottom=bottom,width=.6,color=color,edgecolor='white',linewidth=.8)
            for xi,b,y in zip(x,bottom,v):
                low_ax.text(xi,b+y/2,f'{y:.1f}%',ha='center',va='center',fontsize=12,
                            color='white' if key=='u1_percent' else '#172033')
            pos+=np.maximum(v,0); neg+=np.minimum(v,0)
        ymin=min(ymin,float(neg.min())); ymax=max(ymax,float(pos.max()))
        low_ax.set_title('RIS ≤ 5% samples · All color compositions · Entire image',fontsize=15,pad=12)
        low_ax.set_xticks(x,[f'w={w:g}\nN={n:,}' for w,n in zip(low.weight,low.n_samples)])
        low_ax.set_xlabel('CFG weight')
        low_ax.set_ylabel('Signed magnitude contribution (%)')
        low_ax.set_axisbelow(True); low_ax.grid(axis='y',alpha=.2)
        low_ax.spines[['top','right']].set_visible(False)
        low_ax.set_ylim(ymin-3 if ymin<0 else 0,ymax+3 if ymax>100 else 100)
    for ax in axes.flat:
        ax.set_ylim(ymin-3 if ymin<0 else 0,ymax+3 if ymax>100 else 100)
    title='RIS and non-RIS pixel magnitude by black/white composition' if low is None else 'Eigenmode magnitude: RIS, non-RIS, and low-RIS samples'
    fig.suptitle(title,fontsize=21,y=.99)
    fig.text(.5,.957,'50 classes · 10,000 images/class/weight · fixed class covariance eigenvectors\n'
             'Each region uses its own magnitude denominator. Non-RIS = spatial complement of all-RGB |x| > 0.95.',
             ha='center',va='top',fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,.027),frameon=False,fontsize=12)
    fig.text(.5,.014,'u1 + u2–u9 + rest = 100% per region. Sample color categories retain the original 5% minority/majority ratio rule.',ha='center',fontsize=10)
    fig.tight_layout(rect=(.01,.053,.99,.935),h_pad=2.5,w_pad=2)
    for ext in ('png','pdf'):
        path=ROOT/'figures'/f'{ORIGINAL}.{ext}'
        archive=ROOT/'figures'/f'{ORIGINAL}_ris_only.{ext}'
        if not archive.exists():
            shutil.copy2(path,archive)
        target=output_stem or STEM
        fig.savefig(ROOT/'figures'/f'{target}.{ext}',dpi=190,bbox_inches='tight')
        shutil.copy2(ROOT/'figures'/f'{target}.{ext}',path)
    plt.close(fig)


def main():
    classes=json.loads((ROOT/f'{ORIGINAL}_manifest.json').read_text())['class_ids']
    assert len(classes)==50 and {534,535,555}.issubset(classes)
    args=SimpleNamespace(results_root=ROOT,data_root=DEFAULT_DATA_ROOT,overwrite=False,batch_size=256)
    rows=[]; start=time.monotonic()
    for j,c in enumerate(classes):
        rows.extend(measure(c,args))
        print(f'[{j+1}/50] class {c}; elapsed {time.monotonic()-start:.1f}s',flush=True)
    raw=pd.DataFrame(rows)
    nonris=grouped(raw)
    nonris['n_region_pixels']=4096*nonris.n_ris_samples-nonris.n_ris_pixels
    nonris['region']='nonris'
    ris=pd.read_csv(ROOT/'tables'/f'{ORIGINAL}_per_class.csv')
    ris['n_region_pixels']=ris.n_ris_pixels
    ris['region']='ris'
    index=['class_idx','category','weight','ris_min_coverage']
    a=nonris.set_index(index).sort_index(); b=ris.set_index(index).sort_index()
    np.testing.assert_array_equal(a.n_ris_samples,b.n_ris_samples)
    np.testing.assert_array_equal(a.n_ris_pixels,b.n_ris_pixels)
    np.testing.assert_array_equal(a.n_region_pixels+b.n_region_pixels,4096*a.n_ris_samples)
    # Independent full-image validation from the preceding 50-class magnitude run.
    columns=['total_absolute_magnitude','u1_signed_magnitude','u2_u9_signed_magnitude','rest_signed_magnitude']
    combined=(a[columns]+b[columns]).groupby(['class_idx','weight','ris_min_coverage']).sum().sort_index()
    full=pd.read_csv(ROOT/'tables/cfg_weight_ris_absolute_mode_magnitude_50classes_per_class.csv').set_index(['class_idx','weight','ris_min_coverage']).sort_index()
    for key,ref in zip(columns,['full_image_actual_l1','full_image_u1_signed','full_image_u2_u9_signed','full_image_rest_signed']):
        np.testing.assert_allclose(combined[key],full[ref],rtol=1e-10,atol=1e-7)
    per=pd.concat([ris,nonris],ignore_index=True)
    cols=['n_ris_samples','n_ris_pixels','n_region_pixels',*columns]
    summary=per.groupby(['region','category','weight','ris_min_coverage'],as_index=False)[cols].sum()
    for key in ('u1','u2_u9','rest'):
        summary[f'{key}_percent']=100*summary[f'{key}_signed_magnitude']/summary.total_absolute_magnitude
    np.testing.assert_allclose(summary[['u1_percent','u2_u9_percent','rest_percent']].sum(axis=1),100,atol=1e-10)
    summary.to_csv(ROOT/'tables'/f'{STEM}.csv',index=False)
    per.to_csv(ROOT/'tables'/f'{STEM}_per_class.csv',index=False)
    plot(summary)
    lines=['# RIS versus non-RIS region attribution (50 classes)','',
           'Identical image cohorts and color categories to the previous 50-class figure. 50 classes including 534,535,555; 10,000 samples/class/weight.',
           'RIS = every RGB channel has strict |x| > .95. Non-RIS is its spatial complement (at least one channel has |x| <= .95), using all three channels at those pixels.',
           'For each region S and component q, percent = 100 sum_{samples,p in S} sign(x_p) q_p / sum_{samples,p in S} |x_p|.',
           'q1 = (u1^T x)u1; q2_9 = sum_{i=2}^9 (ui^T x)ui; rest = x-q1-q2_9. Raw uncentered coefficients from the entire image and the same class covariance basis are reused in both regions.',
           'No regional refit. Each region has its own denominator; this is signed magnitude attribution, not explained variance. Rest includes u10 onward. The three contributions sum to 100%.',
           'Both and one-color-dominant retain max(black,white)>0 and minority/majority ratios >=.05 and <.05, respectively. No-pure-color images are separately recorded in CSV.',
           'Validated identical per-class image cohorts and complementary pixel counts. Across all color categories, RIS plus non-RIS reconstructs the independently measured full-image magnitude and grouped signed contributions for every class, weight, and RIS threshold.',
           'The original figure PNG/PDF is updated to four rows. The prior two-row version is preserved with _ris_only suffix. Extended CSVs use _with_nonris suffix.', '']
    for cat in CATEGORIES[:2]:
        lines += [f'## Non-RIS: {cat}','', '| RIS threshold | w | u1 (%) | u2–u9 (%) | rest (%) |','|---:|---:|---:|---:|---:|']
        for _,r in summary[(summary.region=='nonris')&(summary.category==cat)].sort_values(['ris_min_coverage','weight']).iterrows():
            lines.append(f'| ≥{r.ris_min_coverage:.0%} | {r.weight:g} | {r.u1_percent:.2f} | {r.u2_u9_percent:.2f} | {r.rest_percent:.2f} |')
    (ROOT/'tables'/f'{STEM}.md').write_text('\n'.join(lines)+'\n')
    print('[validated] identical cohorts; RIS + non-RIS matches independently computed full images',flush=True)
    print(summary[(summary.region=='nonris')&(summary.category!='no_pure_black_white')][['category','weight','ris_min_coverage','u1_percent','u2_u9_percent','rest_percent']].round(2).to_string(index=False),flush=True)

if __name__=='__main__':
    main()
