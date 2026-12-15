#!/usr/bin/env python3
"""Per-image signed attribution ranks, rank identities, and same-weight region comparisons."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import plot_fixed_eigenmode_region_attribution as fixed

STEM = 'top10_eigenmode_region_attribution'
SETS = {'all_50': 'All 50 classes', 'retained_40': 'Retained 40 classes'}
REGIONS = {'ris': 'RIS region', 'nonris': 'Non-RIS region', 'low_ris_full': 'RIS <5%: whole image'}
REGION_COLORS = ['#d55e00', '#0072b2', '#009e73']
KEYS = ['class_set', 'category', 'region', 'weight', 'ris_min_coverage']


def prepare(s, d):
    """Sort all 25 signed shares independently within each image/region."""
    valid = d > 0
    assert np.isfinite(s).all() and np.isfinite(d).all() and (d >= 0).all()
    if (~valid).any():
        np.testing.assert_allclose(s[~valid], 0, atol=1e-8)
    shares = np.zeros_like(s)
    shares[valid] = s[valid] / d[valid, None]
    order = np.argsort(-shares, axis=1, kind='stable')
    ranked = np.take_along_axis(shares, order, axis=1)
    assert (np.diff(ranked, axis=1) <= 0).all()
    np.testing.assert_allclose(ranked.sum(axis=1), shares.sum(axis=1), atol=1e-12)
    return dict(valid=valid, shares=shares, order=order, ranked=ranked)


def sufficient(p, keep):
    valid = keep & p['valid']
    ranked = p['ranked'][valid]
    order = p['order'][valid]
    n = len(ranked)
    identity = np.zeros((10, 25), dtype=np.float64)
    if n:
        identity = np.bincount((order[:, :10] + 25*np.arange(10)).ravel(), minlength=250).reshape(10, 25).astype(np.float64)
    # Exact ties get equal membership across all tied modes, including a tie crossing rank 10.
    tied_rows = np.flatnonzero((np.diff(ranked, axis=1)[:, :10] == 0).any(axis=1))
    for j in tied_rows:
        boundaries = np.r_[0, np.flatnonzero(np.diff(ranked[j]) != 0)+1, 25]
        for begin, end in zip(boundaries[:-1], boundaries[1:]):
            if end-begin <= 1 or begin >= 10:
                continue
            for rank in range(begin, min(end, 10)):
                identity[rank, order[j, rank]] -= 1
                identity[rank, order[j, begin:end]] += 1/(end-begin)
    np.testing.assert_allclose(identity.sum(axis=1), n, atol=1e-8)
    assert (identity >= -1e-10).all()
    return dict(n_samples=int(keep.sum()), n_defined=int(n), n_tied_top10=int(len(tied_rows)),
                ranked_sum=ranked.sum(axis=0), fixed_sum=p['shares'][valid].sum(axis=0), identity=identity)


def measure(root):
    manifest = json.loads((root/fixed.REGION_CACHE/'manifest.json').read_text())
    retained = set(manifest['retained_class_ids'])
    classes = sorted(retained | set(manifest['excluded_class_ids']))
    acc = {}
    started = time.monotonic()

    def add(c, category, region, w, t, stats):
        for class_set in SETS:
            if class_set == 'retained_40' and c not in retained:
                continue
            key = (class_set, category, region, w, t)
            if key not in acc:
                acc[key] = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in stats.items()}
            else:
                for k, v in stats.items():
                    acc[key][k] += v

    for j, c in enumerate(classes):
        with np.load(root/fixed.STEM/f'class_{c:03d}.npz') as z:
            full, full_d = z['full_signed'], z['full_denominator']
        with np.load(root/fixed.RIS_CACHE/f'class_{c:03d}.npz') as z:
            hi = {k: z[k] for k in ('sample_index', 'weight_index', 'ris_count', 'category', 'signed', 'denominator')}
        with np.load(root/fixed.REGION_CACHE/f'class_{c:03d}.npz') as z:
            np.testing.assert_array_equal(hi['sample_index'], z['sample_index'])
            np.testing.assert_array_equal(hi['weight_index'], z['weight_index'])
            non_d = z['nonris_denominator']
        with np.load(root/fixed.LOW_CACHE/f'class_{c:03d}.npz') as z:
            lo = {k: z[k] for k in ('sample_index', 'weight_index', 'denominator', 'ris_count')}
        selected_full = full[hi['weight_index'], hi['sample_index']]
        non_s = selected_full - hi['signed']
        np.testing.assert_allclose(full_d[hi['weight_index'], hi['sample_index']], hi['denominator'] + non_d, atol=1e-8)
        np.testing.assert_allclose(full_d[lo['weight_index'], lo['sample_index']], lo['denominator'], atol=1e-8)
        assert (lo['ris_count'] < .05*4096).all()
        prep = {'ris': prepare(hi['signed'], hi['denominator']), 'nonris': prepare(non_s, non_d),
                'low_ris_full': prepare(full[lo['weight_index'], lo['sample_index']], lo['denominator'])}
        for wi, w in enumerate(fixed.WEIGHTS):
            hk, lk = hi['weight_index'] == wi, lo['weight_index'] == wi
            np.testing.assert_array_equal(np.sort(np.r_[hi['sample_index'][hk], lo['sample_index'][lk]]), np.arange(10000))
            add(c, 'all_colors', 'low_ris_full', w, 0., sufficient(prep['low_ris_full'], lk))
            for t in fixed.RIS_COVERAGE_THRESHOLDS:
                base = hk & (hi['ris_count'] > t*4096)
                for category in fixed.CAT_NAMES:
                    keep = base.copy()
                    if category != 'all_colors':
                        keep &= hi['category'] == fixed.CATEGORIES.index(category)
                    for region in ('ris', 'nonris'):
                        add(c, category, region, w, t, sufficient(prep[region], keep))
        print(f'[{j+1}/50] class {c}; {time.monotonic()-started:.1f}s', flush=True)

    previous = pd.read_csv(root/'tables'/f'{fixed.STEM}_summary.csv').set_index(KEYS)
    rank_rows, identity_rows = [], []
    for key, s in acc.items():
        n = s['n_defined']
        old = previous.loc[key]
        assert n == old.n_defined and s['n_samples'] == old.n_samples
        info = dict(zip(KEYS, key), n_samples=s['n_samples'], n_defined=n, n_tied_top10=s['n_tied_top10'])
        ranked_mean = 100*s['ranked_sum']/n if n else np.full(25, np.nan)
        fixed_mean = 100*s['fixed_sum']/n if n else np.full(25, np.nan)
        np.testing.assert_allclose(fixed_mean, old[[f'u{i}_mean_percent' for i in range(1, 26)]].to_numpy(dtype=float), rtol=1e-10, atol=1e-9)
        if n:
            np.testing.assert_allclose(ranked_mean.sum(), old.top25_mean_percent, atol=1e-9)
            np.testing.assert_allclose(100*s['identity'].sum(axis=1)/n, 100, atol=1e-9)
        for i in range(25):
            rank_rows.append(dict(**info, rank=i+1, mean_percent=ranked_mean[i], cumulative_mean_percent=ranked_mean[:i+1].sum()))
        for rank in range(10):
            for mode in range(25):
                identity_rows.append(dict(**info, rank=rank+1, mode=mode+1, fractional_count=s['identity'][rank, mode],
                                          sample_percent=100*s['identity'][rank, mode]/n if n else np.nan))
    ranks, identities = pd.DataFrame(rank_rows), pd.DataFrame(identity_rows)
    ranks.to_csv(root/'tables'/f'{STEM}_ranked.csv', index=False)
    identities.to_csv(root/'tables'/f'{STEM}_rank_identity.csv', index=False)
    print('Validated fixed means, 25-mode sums, sample partitions, and rank membership totals.', flush=True)
    return ranks, identities


def selection(table, name, category, region, w, t):
    mask = (table.class_set == name) & (table.region == region) & (table.weight == w)
    if region == 'low_ris_full':
        mask &= table.category == 'all_colors'
    else:
        mask &= (table.category == category) & (table.ris_min_coverage == t)
    return table[mask]


def curve(table, kind, *args):
    rows = selection(table, *args)
    if kind == 'fixed':
        assert len(rows) == 1
        return rows.iloc[0][[f'u{i}_mean_percent' for i in range(1, 11)]].to_numpy(dtype=float)
    return rows.sort_values('rank').head(10).mean_percent.to_numpy()


def axes_style(ax, kind, limits):
    ax.set_xticks(range(1, 11), [f'u{i}' if kind == 'fixed' else str(i) for i in range(1, 11)], fontsize=10)
    ax.set_xlim(.7, 10.3)
    ax.set_ylim(*limits)
    ax.tick_params(axis='x', labelbottom=True)
    ax.axhline(0, color='#666666', lw=.7)
    ax.grid(axis='y', alpha=.16)
    ax.spines[['top', 'right']].set_visible(False)


def save(fig, root, stem):
    for ext in ('png', 'pdf'):
        output = root/fixed.figure_relative_path(f'{stem}.{ext}')
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_profiles(table, kind, root):
    weight_colors = plt.cm.viridis(np.linspace(.06, .92, 5))
    for category, title in fixed.CAT_NAMES.items():
        values = np.concatenate([curve(table, kind, name, category, region, w, t)
                                 for name in SETS for region in REGIONS for w in fixed.WEIGHTS for t in fixed.RIS_COVERAGE_THRESHOLDS])
        limits = (min(0, np.floor(np.nanmin(values)/5)*5)-1, max(5, np.ceil(np.nanmax(values)/5)*5)+1)
        xlabel = 'Fixed covariance eigenmode' if kind == 'fixed' else 'Contribution rank within sample (among u1–u25)'
        label = 'Fixed u1–u10' if kind == 'fixed' else 'Per-sample contribution ranks 1–10'
        for name, set_title in SETS.items():
            # Same-weight comparison: one panel has exactly three region/reference curves.
            fig, axes = plt.subplots(5, 3, figsize=(17.5, 18), sharex=True, sharey=True)
            for wi, w in enumerate(fixed.WEIGHTS):
                for ti, t in enumerate(fixed.RIS_COVERAGE_THRESHOLDS):
                    ax = axes[wi, ti]
                    for ri, (region, rlabel) in enumerate(REGIONS.items()):
                        ax.plot(range(1, 11), curve(table, kind, name, category, region, w, t), 'o-',
                                color=REGION_COLORS[ri], ms=3.5, lw=1.8, label=rlabel)
                    axes_style(ax, kind, limits)
                    ax.set_title(f'CFG w={w:g} | High-RIS area >{t:.0%}', fontsize=12)
                    if ti == 0:
                        ax.set_ylabel('Mean signed magnitude share (%)', fontsize=10)
                    if wi == 4:
                        ax.set_xlabel(xlabel, fontsize=10)
            fig.suptitle(f'{label}: compare regions at the same CFG weight\n{title} · {set_title}', fontsize=21, y=.994)
            fig.text(.5, .943, 'RIS and non-RIS use the same high-RIS cohort. Low-RIS whole-image reference pools all colors and repeats across columns.', ha='center', fontsize=11)
            fig.text(.5, .925, 'Sample percentages are averaged equally. Actual regional magnitude denominator; no renormalization over 10 or 25 modes.', ha='center', fontsize=11)
            fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc='lower center', bbox_to_anchor=(.5, .02), frameon=False, fontsize=12)
            fig.text(.5, .009, 'Linear y-range is shared within this category across both class sets and comparison layouts.', ha='center', fontsize=10)
            fig.subplots_adjust(left=.065, right=.99, top=.885, bottom=.09, hspace=.54, wspace=.10)
            save(fig, root, f'{STEM}_{kind}_same_weight_{category}_{name}')
            if kind == 'ranked':
                fig, axes = plt.subplots(3, 3, figsize=(17.5, 12), sharex=True, sharey=True)
                for ri, (region, rlabel) in enumerate(REGIONS.items()):
                    for ti, t in enumerate(fixed.RIS_COVERAGE_THRESHOLDS):
                        ax = axes[ri, ti]
                        for wi, w in enumerate(fixed.WEIGHTS):
                            ax.plot(range(1, 11), curve(table, kind, name, category, region, w, t), 'o-',
                                    color=weight_colors[wi], ms=3.5, lw=1.8, label=f'w={w:g}')
                        axes_style(ax, kind, limits)
                        ax.set_title(f'High-RIS area >{t:.0%}\n{rlabel}' if ri < 2 else rlabel+'\nSame all-color reference in each column', fontsize=12)
                        if ti == 0:
                            ax.set_ylabel('Mean signed magnitude share (%)', fontsize=10)
                        if ri == 2:
                            ax.set_xlabel('Within-sample contribution rank', fontsize=11)
                fig.suptitle(f'{label}: compare CFG weights\n{title} · {set_title}', fontsize=21, y=.994)
                fig.text(.5, .927, 'Sort signed shares within EACH sample/region among u1–u25, then average each rank. Display ranks 1–10.', ha='center', fontsize=11)
                fig.text(.5, .902, 'Actual regional magnitude denominator; no renormalization. A given rank may represent a different eigenmode in each sample.', ha='center', fontsize=11)
                fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc='lower center', bbox_to_anchor=(.5, .015), frameon=False, fontsize=12)
                fig.subplots_adjust(left=.065, right=.99, top=.825, bottom=.12, hspace=.62, wspace=.10)
                save(fig, root, f'{STEM}_ranked_weight_comparison_{category}_{name}')
            print(f'Plotted {kind}: {category}, {name}', flush=True)


def plot_identity(identities, root):
    for category, title in fixed.CAT_NAMES.items():
        for name, set_title in SETS.items():
            for w in fixed.WEIGHTS:
                fig, axes = plt.subplots(3, 3, figsize=(16, 15))
                for ri, (region, rlabel) in enumerate(REGIONS.items()):
                    for ti, t in enumerate(fixed.RIS_COVERAGE_THRESHOLDS):
                        ax = axes[ri, ti]
                        q = selection(identities, name, category, region, w, t)
                        mat = q.pivot(index='mode', columns='rank', values='sample_percent').reindex(index=range(1, 26), columns=range(1, 11)).to_numpy()
                        np.testing.assert_allclose(mat.sum(axis=0), 100, atol=1e-8)
                        im = ax.imshow(mat, origin='upper', aspect='auto', cmap='viridis',
                                       norm=PowerNorm(gamma=.5, vmin=0, vmax=100), interpolation='nearest')
                        ax.set_xticks(range(10), range(1, 11), fontsize=9)
                        ax.set_yticks(range(25), [f'u{i}' for i in range(1, 26)], fontsize=8)
                        ax.set_title((f'High-RIS area >{t:.0%}\n' if ri < 2 else '') + rlabel + f' | N={int(q.n_defined.iloc[0]):,}', fontsize=10)
                        # Label the most frequent eigenmode(s) at each rank for easy reading.
                        for col in range(10):
                            for row in np.flatnonzero(mat[:, col] == np.max(mat[:, col])):
                                ax.text(col, row, f'{mat[row, col]:.0f}', ha='center', va='center', fontsize=6.5,
                                        color='black' if mat[row, col] > 25 else 'white')
                        if ri == 2:
                            ax.set_xlabel('Within-sample contribution rank', fontsize=10)
                        if ti == 0:
                            ax.set_ylabel('Original covariance eigenmode', fontsize=10)
                fig.suptitle(f'Which eigenmode occupies each contribution rank?\n{title} · {set_title} · CFG w={w:g}', fontsize=20, y=.995)
                fig.text(.5, .936, 'Columns: displayed ranks 1–10 after sorting all 25 signed contributions within each sample/region.', ha='center', fontsize=11)
                fig.text(.5, .917, 'Each rank column sums to 100% of valid samples. All candidate identities u1–u25 are retained; exact ties split equally.', ha='center', fontsize=11)
                fig.text(.5, .025, 'Cell numbers: most frequent identity (%). Square-root color scale makes small frequencies visible; colorbar ticks show actual percentages.', ha='center', fontsize=9)
                fig.subplots_adjust(left=.062, right=.91, top=.85, bottom=.08, hspace=.38, wspace=.24)
                cax = fig.add_axes([.935, .22, .014, .53])
                fig.colorbar(im, cax=cax, ticks=[0, 1, 5, 10, 25, 50, 100], label='Share of samples at this rank (%)')
                save(fig, root, f'{STEM}_rank_identity_{category}_{name}_w{w:g}')
            print(f'Plotted rank identities: {category}, {name}', flush=True)


def write_index(root):
    out = root/STEM
    out.mkdir(exist_ok=True)
    html = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Eigenmode contribution plots</title>
<style>body{font:16px system-ui;margin:28px;color:#17212b;background:#f5f7fa}select{font:inherit;padding:8px;margin:5px}img{display:block;width:100%;background:white;margin-top:16px}p{line-height:1.6}a{color:#175bbb}.controls{position:sticky;top:0;background:#f5f7fa;padding:10px 0}</style>
<h1>Eigenmode 기여도: 상위 10개 표시</h1>
<p>정렬 그림은 샘플마다 u1–u25 전체에서 signed 기여도를 내림차순 정렬한 뒤, 순위별 비율을 평균합니다.
고정 mode 그림은 u1–u10을 표시합니다. 실제 영역 magnitude를 분모로 사용하며, 10개 또는 25개 합을 100%로 맞추지 않습니다.</p>
<div class="controls">
<label>대상 <select id="cat"><option value="all_colors">전체 RIS</option><option value="one_color_dominant">One-color</option><option value="both_black_white" selected>Both</option></select></label>
<label>Classes <select id="set"><option value="all_50">전체 50</option><option value="retained_40">상위 20% 제외: 40</option></select></label>
<label>그림 <select id="view"><option value="ranked_same_weight">정렬: 동일 weight에서 세 영역 비교</option><option value="fixed_same_weight">고정 mode: 동일 weight에서 세 영역 비교</option><option value="ranked_weight_comparison">정렬: weight 간 비교</option><option value="fixed_weight_comparison">고정 mode: weight 간 비교 (기존)</option><option value="rank_identity">순위별 eigenvector 구성 비율</option></select></label>
<label id="weightlabel">CFG <select id="w"><option>1</option><option selected>2</option><option>2.5</option><option>3</option><option>3.5</option></select></label>
<a id="png">PNG 열기</a> · <a id="pdf">PDF</a></div>
<p>열은 RIS >5%, >10%, >20% 조건입니다. 동일 weight 비교 그림에서 선은 RIS / non-RIS / RIS &lt;5% 샘플의 전체 영역을 나타냅니다.
RIS·non-RIS는 같은 샘플 집단이며 각각 독립적으로 정렬합니다. 낮은 RIS 기준선은 별도 샘플 집단이고, 색상 구분 없이 전체 영역을 측정합니다.
순위 구성 heatmap의 각 열은 샘플 비율 100%입니다. 기여 magnitude의 비율과는 다릅니다.
작은 빈도도 보이도록 heatmap 색상에 제곱근 눈금을 적용했으며, 색상표 눈금과 셀 숫자는 실제 비율(%)입니다.</p>
<img id="plot" alt="Selected eigenmode contribution figure">
<p><a href="../tables/top10_eigenmode_region_attribution.md">측정 정의·검증 및 전체 파일 목록</a> · <a href="../tables/top10_eigenmode_region_attribution_ranked.csv">순위별 값 CSV</a> · <a href="../tables/top10_eigenmode_region_attribution_rank_identity.csv">순위 구성 CSV</a></p>
<script>const el=id=>document.getElementById(id);function update(){const c=el('cat').value,s=el('set').value,v=el('view').value,w=el('w').value;
let stem=v==='fixed_weight_comparison'?`fixed_u1_u25_region_magnitude_${c}_${s}`:`top10_eigenmode_region_attribution_${v}_${c}_${s}`;
if(v==='rank_identity')stem+=`_w${w}`;const folders=__EXPERIMENT_FOLDERS__;const path=`../figures/eigenmode_region_attribution/${folders[v]}/${s}/${c}/${stem}`;el('weightlabel').hidden=v!=='rank_identity';el('plot').src=`${path}.png`;el('png').href=el('plot').src;el('pdf').href=`${path}.pdf`;}
for(const id of ['cat','set','view','w'])el(id).addEventListener('change',update);update();</script></html>'''
    (out/'index.html').write_text(html.replace('__EXPERIMENT_FOLDERS__', json.dumps(fixed.FIGURE_EXPERIMENTS)))
    lines = ['# Top-10 eigenmode contribution displays', '',
             '- Candidate basis and raw data unchanged: u1–u25 of each class covariance basis.',
             '- Signed contribution: s_i(R)=(u_i^T x) sum_R sign(x)u_i. Per-image share is s_i(R)/sum_R |x|. Arithmetic mean across valid images; no magnitude-weighted pooling.',
             '- Ranked profiles: sort the 25 signed shares separately in EACH image and EACH region, descending, before averaging rank positions. No absolute-value sorting, clipping, or renormalization. Display ranks 1–10; CSV retains all 25 ranks.',
             '- Fixed profiles: display covariance modes u1–u10; existing u1–u25 measurements and CSV remain intact.',
             '- Identity heatmaps: percentage of valid images in which each u_i occupies rank r. All 25 identities remain visible even though only 10 ranks are displayed. Exact ties receive equal fractional membership, including ties crossing rank 10. Each rank column sums to 100%. This is a sample-frequency percentage, not a magnitude-weighted contribution percentage.',
             '- RIS and non-RIS share the same high-RIS sample cohort and are ranked independently. Low-RIS reference is a separate cohort with RIS area <5%, all colors and all pixels pooled. The reference repeats across high-RIS thresholds and color categories.',
             '- Class sets, color definitions, pixel masks, and thresholds remain unchanged. Each class is assigned its own covariance basis; u_i refers to its covariance rank, not a common vector shared across classes.',
             '- Zero regional magnitude gives an undefined share and is excluded from both rank averages and identity frequencies, with n_samples and n_defined reported. Negative shares remain unchanged. Signed shares may exceed 100% due to cancellation.',
             '- Validation: all class/weight high+low indices partition 10,000 images; region denominators add to full magnitude; fixed per-mode means and counts reproduce the preceding table; sorting preserves the 25-mode total per sample and cohort; ranked values are descending; each identity column sums to the valid sample count. Exact-tie cases are counted in CSV.',
             '- Plot y-ranges are shared across weights, thresholds, regions, and both class sets within each category/profile type. Different categories/profile types may use different labeled ranges. Identity heatmaps all use the same 0–100% square-root color normalization (gamma=0.5) to make small frequencies visible, without clipping. Colorbar ticks and cell annotations show actual percentages; source values are unchanged.', '',
             '[Interactive figure browser](../top10_eigenmode_region_attribution/index.html)', '',
             '## Figure files', '']
    for cat, title in fixed.CAT_NAMES.items():
        for name, set_title in SETS.items():
            lines += [f'### {title} — {set_title}', '']
            for view, label in [('fixed_weight_comparison', 'Fixed modes: compare weights'), ('ranked_weight_comparison', 'Ranked modes: compare weights'),
                                ('fixed_same_weight', 'Fixed modes: compare regions at same weight'), ('ranked_same_weight', 'Ranked modes: compare regions at same weight')]:
                stem = f'{fixed.STEM}_{cat}_{name}' if view == 'fixed_weight_comparison' else f'{STEM}_{view}_{cat}_{name}'
                lines.append(f'- {label}: [PNG](../{fixed.figure_relative_path(stem+".png")}) · [PDF](../{fixed.figure_relative_path(stem+".pdf")})')
            for w in fixed.WEIGHTS:
                stem = f'{STEM}_rank_identity_{cat}_{name}_w{w:g}'
                lines.append(f'- Rank identities, CFG w={w:g}: [PNG](../{fixed.figure_relative_path(stem+".png")}) · [PDF](../{fixed.figure_relative_path(stem+".pdf")})')
            lines.append('')
    (root/'tables'/f'{STEM}.md').write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root', type=Path, default=fixed.DEFAULT_RESULTS_ROOT)
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    root = args.results_root
    if args.plot_only:
        ranks = pd.read_csv(root/'tables'/f'{STEM}_ranked.csv')
        identities = pd.read_csv(root/'tables'/f'{STEM}_rank_identity.csv')
    else:
        ranks, identities = measure(root)
    original = pd.read_csv(root/'tables'/f'{fixed.STEM}_summary.csv')
    fixed.plot(original, root)
    fixed.report(original, args, [])
    plot_profiles(original, 'fixed', root)
    plot_profiles(ranks, 'ranked', root)
    plot_identity(identities, root)
    write_index(root)
    print('Saved 54 PNG/PDF pairs (including six updated existing figures), CSV tables, and interactive index.', flush=True)


if __name__ == '__main__':
    main()
