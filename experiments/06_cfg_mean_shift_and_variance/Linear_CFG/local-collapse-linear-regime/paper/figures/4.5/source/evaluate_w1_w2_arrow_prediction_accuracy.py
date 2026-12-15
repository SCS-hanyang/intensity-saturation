#!/usr/bin/env python3
"""Per-sample w1->w2 one-color RIS area changes versus arrow-predicted directions.

Data are the same arrays that produced
``main_projection_ris_cfg_weights_w1_reference_2_2p5_3_3p5_50_classes_centered_arrows_scaled_u1_cosine_one_color``:
``results/cfg_weight_signed_ris_balance/raw/class_XXX.npz`` (A/W/B pixel counts per weight),
``results/u1_direction_one_color_50classes/projection_XXX.npz`` (z = u_c1^T(x_T-mu_c)/sigma_T),
and ``results/tables/u1_one_color_50classes_arrows.csv`` (mean shift, lambda difference, cosine).

For every class the paired per-sample change ``delta_n = Y_n(w2) - Y_n(w1)`` (percentage points of
the 64x64 image) is computed on the same seed.  Seven sample-level statistics are evaluated on
each region:

* ``total``      : sum of delta over the region (sign identical to the mean delta);
* ``geK_total``  : sum of delta over samples with |delta| >= K pp, K in {3, 5, 10};
* ``geK_count``  : (#samples with delta >= K) - (#samples with delta <= -K).

Mean-shift test: region = mean-shift side (sign(shift)*z > 0) versus opposite side.  Prediction:
positive statistic on the mean-shift side and negative on the opposite side.

Variance test: region = the two tails sign(shift)*z > cutoff and sign(shift)*z < -cutoff.  Prediction:
both tails share the sign of lambda_c1 - lambda_uc1.  If exactly one tail is wrong, the class is
rescued when that tail is the mean-shift tail and increased, or the opposite tail and decreased.

Sample sets: all seeds, and seeds whose one-color coverage exceeds 10% at w1 or at w2.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_cfg_weight_signed_ris_balance import WEIGHTS, one_color_dominant_mask, valid_cache

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.5/source/evaluate_w1_w2_arrow_prediction_accuracy.py').parent
R = ROOT / 'results'
SOURCE = R / 'u1_direction_one_color_50classes'
OUT = R / 'w1_w2_arrow_prediction_accuracy_50classes'
PP = (3., 5., 10.)
CUTOFFS = (2., 2.5, 3.)
METRICS = ['total'] + [f'ge{k:g}_{kind}' for k in PP for kind in ('total', 'count')]
METRIC_LABEL = {'total': '전체 변화량', **{f'ge{k:g}_total': f'≥{k:g}pp 변화량' for k in PP},
                **{f'ge{k:g}_count': f'≥{k:g}pp 개수' for k in PP}}
SET_LABEL = {'all': '전체 샘플', 'ris10': 'RIS>10% (w1 또는 w2)'}


def region_stats(delta):
    """Signed statistics of per-sample changes (pp) inside one region."""
    n = len(delta)
    out = dict(n=n, total_pp=float(delta.sum()), mean_pp=float(delta.mean()) if n else np.nan,
               n_inc=int((delta > 0).sum()), n_dec=int((delta < 0).sum()))
    signs = {'total': np.sign(out['total_pp']) if n else 0.}
    for k in PP:
        big = np.abs(delta) >= k
        inc, dec = int((delta >= k).sum()), int((delta <= -k).sum())
        out[f'ge{k:g}_total_pp'] = float(delta[big].sum())
        out[f'ge{k:g}_n_inc'], out[f'ge{k:g}_n_dec'] = inc, dec
        signs[f'ge{k:g}_total'] = np.sign(out[f'ge{k:g}_total_pp'])
        signs[f'ge{k:g}_count'] = np.sign(inc - dec)
    return out, signs


def per_sample(row, side, metric):
    """Per-sample normalised statistic of a region (comparable across regions of different size)."""
    n = row[f'{side}_n']
    if n == 0:
        return np.nan
    if metric == 'total':
        return row[f'{side}_total_pp'] / n
    k, kind = metric[2:].split('_')
    if kind == 'total':
        return row[f'{side}_ge{k}_total_pp'] / n
    return (row[f'{side}_ge{k}_n_inc'] - row[f'{side}_ge{k}_n_dec']) / n


def variance_verdict(sign_toward, sign_opposite, expected):
    """Strict/rescued verdict for one metric.  Ties (sign 0) never count as correct."""
    toward_ok = sign_toward * expected > 0
    opposite_ok = sign_opposite * expected > 0
    strict = toward_ok and opposite_ok
    one_wrong = toward_ok != opposite_ok
    rescued = one_wrong and ((not toward_ok and sign_toward > 0) or (not opposite_ok and sign_opposite < 0))
    return dict(toward_ok=toward_ok, opposite_ok=opposite_ok, strict=strict,
                rescued=rescued, adjusted=strict or rescued)


def dominant_mask(w, b, ratio):
    """ratio>0: min(B,W) < ratio*max(B,W); ratio==0: strictly one color, min(B,W) == 0."""
    if ratio == 0:
        return (np.maximum(w, b) > 0) & (np.minimum(w, b) == 0)
    return one_color_dominant_mask(w, b, ratio)


def load_class(c, meta, arrows, ratio=.05):
    with np.load(SOURCE / f'projection_{c:03d}.npz') as p:
        z, seeds, shift = p['z_normalized'].copy(), p['seeds'].copy(), float(p['mean_shift'])
    np.testing.assert_array_equal(seeds, np.arange(meta['seed_start'], meta['seed_end'] + 1))
    np.testing.assert_allclose(shift, arrows.loc[c, 'mean_shift'], atol=1e-7)
    cache = R / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz'
    assert valid_cache(cache, c, WEIGHTS, .95)
    with np.load(cache) as d:
        a, w, b = [d[k].astype(np.int64) for k in ('absolute_count', 'white_count', 'black_count')]
    assert a.shape == (len(WEIGHTS), len(z)) and np.all(w + b <= a) and np.all(a <= 4096)
    dominant = dominant_mask(w, b, ratio)
    coverage_pct = 100. * np.where(dominant, a, 0) / 4096.  # identical definition to the figure
    return z, shift, coverage_pct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-weight', type=float, default=2., help='Weight compared against w1.')
    parser.add_argument('--ris-threshold', type=float, default=10., help='pp threshold for the high-RIS sample set.')
    parser.add_argument('--minority-ratio', type=float, default=.05, help='One-color rule min(B,W) < ratio*max(B,W); 0 = strictly one color.')
    args = parser.parse_args()
    out = OUT if args.target_weight == 2. else OUT.with_name(OUT.name + f'_w{args.target_weight:g}')
    if args.minority_ratio != .05:
        out = out.with_name(out.name + ('_pure' if args.minority_ratio == 0 else f'_ratio{args.minority_ratio:g}'))
    np.testing.assert_array_equal(dominant_mask(np.array([0, 0, 4, 100]), np.array([0, 100, 100, 0]), 0.), [False, True, False, True])
    out.mkdir(parents=True, exist_ok=True)
    wi = list(WEIGHTS).index(args.target_weight)
    assert WEIGHTS[0] == 1.
    # Unit checks of the sign logic.
    s, g = region_stats(np.array([4., -1., 0.5, -6., 11.]))
    assert (s['n'], s['ge3_n_inc'], s['ge3_n_dec'], s['ge10_n_inc']) == (5, 2, 1, 1)
    assert g['total'] > 0 and g['ge5_total'] > 0 and g['ge3_count'] > 0 and g['ge5_count'] == 0
    assert variance_verdict(-1, -1, -1)['strict'] and variance_verdict(1, -1, -1)['rescued']
    assert not variance_verdict(-1, 1, -1)['adjusted'] and variance_verdict(1, -1, 1)['rescued']
    assert not variance_verdict(-1, 1, 1)['adjusted'] and not variance_verdict(0, -1, -1)['adjusted']

    meta = json.loads((SOURCE / 'manifest.json').read_text())
    classes = meta['classes']
    assert len(classes) == len(set(classes)) == 50
    arrows = pd.read_csv(R / 'tables/u1_one_color_50classes_arrows.csv')
    arrows = arrows[arrows['rank'] == 1].set_index('class_idx')
    direction_rows, variance_rows, class_rows = [], [], []
    for c in classes:
        z, shift, cov = load_class(c, meta, arrows, args.minority_ratio)
        lam = float(arrows.loc[c, 'lambda_difference'])
        cosine = float(arrows.loc[c, 'cosine_similarity'])
        assert shift != 0 and lam != 0
        delta = cov[wi] - cov[0]
        aligned = np.sign(shift) * z
        sets = {'all': np.ones(len(z), bool),
                'ris10': (cov[0] > args.ris_threshold) | (cov[wi] > args.ris_threshold)}
        base = dict(class_idx=c, mean_shift=shift, mean_shift_side='positive' if shift > 0 else 'negative',
                    lambda_difference=lam, arrow='down' if lam < 0 else 'up', cosine_similarity=cosine,
                    n_total=len(z), mean_coverage_w1_pct=float(cov[0].mean()),
                    mean_coverage_target_pct=float(cov[wi].mean()))
        # Supplementary even/odd decomposition of delta(z): odd part <-> mean shift, even part <-> variance.
        X = np.stack([np.ones_like(z), z, z ** 2 - 1.], 1)
        coef = np.linalg.lstsq(X, delta, rcond=None)[0]
        center = np.abs(z) < 1.
        even_tail = {}
        for cutoff in CUTOFFS:
            t, o = delta[aligned > cutoff], delta[aligned < -cutoff]
            even_tail[cutoff] = .5 * (t.mean() + o.mean()) - delta[center].mean() if len(t) and len(o) else np.nan
        class_rows.append(dict(base, n_ris10=int(sets['ris10'].sum()),
                               n_ris10_w1=int((cov[0] > args.ris_threshold).sum()),
                               n_ris10_target=int((cov[wi] > args.ris_threshold).sum()),
                               reg_intercept=coef[0], reg_linear=coef[1], reg_quadratic=coef[2],
                               reg_linear_ok=np.sign(coef[1]) == np.sign(shift),
                               reg_quadratic_ok=np.sign(coef[2]) == np.sign(lam),
                               **{f'even_tail_minus_center_{c_:g}': even_tail[c_] for c_ in CUTOFFS},
                               **{f'even_tail_ok_{c_:g}': np.sign(even_tail[c_]) == np.sign(lam) for c_ in CUTOFFS}))
        for set_name, keep in sets.items():
            # 1) mean-shift direction: half-planes around the class-centered origin.
            row = dict(base, sample_set=set_name)
            signs = {}
            for side, mask in [('toward', keep & (aligned > 0)), ('opposite', keep & (aligned < 0))]:
                stats, signs[side] = region_stats(delta[mask])
                row.update({f'{side}_{k}': v for k, v in stats.items()})
            n_correct = 0
            for m in METRICS:
                t_ok, o_ok = signs['toward'][m] > 0, signs['opposite'][m] < 0
                row[f'{m}_toward_ok'], row[f'{m}_opposite_ok'], row[f'{m}_both_ok'] = t_ok, o_ok, t_ok and o_ok
                n_correct += t_ok and o_ok
                # Supplementary relative test: per-sample statistic larger on the mean-shift side.
                row[f'{m}_relative_ok'] = per_sample(row, 'toward', m) > per_sample(row, 'opposite', m)
            row['n_metrics_both_ok'] = n_correct
            direction_rows.append(row)
            # 2) variance scaling: the two tails beyond each cutoff.
            for cutoff in CUTOFFS:
                row = dict(base, sample_set=set_name, cutoff=cutoff)
                signs = {}
                for side, mask in [('toward', keep & (aligned > cutoff)), ('opposite', keep & (aligned < -cutoff))]:
                    stats, signs[side] = region_stats(delta[mask])
                    row.update({f'{side}_{k}': v for k, v in stats.items()})
                n_adj = n_strict = 0
                for m in METRICS:
                    v = variance_verdict(signs['toward'][m], signs['opposite'][m], np.sign(lam))
                    row.update({f'{m}_{k}': val for k, val in v.items()})
                    n_strict += v['strict']
                    n_adj += v['adjusted']
                row['n_metrics_strict'], row['n_metrics_adjusted'] = n_strict, n_adj
                variance_rows.append(row)
        print(f'[done] class {c:03d}', flush=True)

    classes_df = pd.DataFrame(class_rows)
    direction = pd.DataFrame(direction_rows)
    variance = pd.DataFrame(variance_rows)
    assert len(direction) == 100 and len(variance) == 100 * len(CUTOFFS)
    classes_df.to_csv(out / 'class_overview.csv', index=False)
    direction.to_csv(out / 'mean_shift_per_class.csv', index=False)
    variance.to_csv(out / 'variance_per_class.csv', index=False)

    # Summaries -----------------------------------------------------------------------------
    drows = []
    for set_name, g in direction.groupby('sample_set'):
        for m in METRICS:
            drows.append(dict(sample_set=set_name, metric=m, n_classes=len(g),
                              toward_ok=int(g[f'{m}_toward_ok'].sum()), opposite_ok=int(g[f'{m}_opposite_ok'].sum()),
                              both_ok=int(g[f'{m}_both_ok'].sum()), relative_ok=int(g[f'{m}_relative_ok'].sum()),
                              both_ok_classes=' '.join(str(x) for x in g.loc[g[f'{m}_both_ok'], 'class_idx']),
                              failed_classes=' '.join(str(x) for x in g.loc[~g[f'{m}_both_ok'], 'class_idx'])))
    dsum = pd.DataFrame(drows)
    dsum.to_csv(out / 'mean_shift_summary.csv', index=False)
    vrows = []
    for (set_name, cutoff), g in variance.groupby(['sample_set', 'cutoff']):
        for arrow, gg in [('all', g), ('down', g[g.arrow == 'down']), ('up', g[g.arrow == 'up'])]:
            for m in METRICS:
                vrows.append(dict(sample_set=set_name, cutoff=cutoff, arrow=arrow, metric=m, n_classes=len(gg),
                                  toward_ok=int(gg[f'{m}_toward_ok'].sum()), opposite_ok=int(gg[f'{m}_opposite_ok'].sum()),
                                  strict=int(gg[f'{m}_strict'].sum()), rescued=int(gg[f'{m}_rescued'].sum()),
                                  adjusted=int(gg[f'{m}_adjusted'].sum()),
                                  failed_classes=' '.join(str(x) for x in gg.loc[~gg[f'{m}_adjusted'], 'class_idx'])))
    vsum = pd.DataFrame(vrows)
    vsum.to_csv(out / 'variance_summary.csv', index=False)

    # Report ----------------------------------------------------------------------------------
    tw = args.target_weight
    def rate(n, total=50):
        return f'{int(n)}/{total} ({100 * n / total:.0f}%)' if total else 'n/a'
    def mark(b):
        return '✓' if b else '✗'
    L = [f'# w1→w{tw:g} 단색 RIS 면적 변화와 화살표 예측의 일치도 (50 classes)', '',
         '## 데이터·판정 기준', '',
         '- 데이터: figure 생성에 사용된 A/W/B 픽셀 수 캐시(`cfg_weight_signed_ris_balance/raw`), z 투영(`u1_direction_one_color_50classes`), 화살표 표(`tables/u1_one_color_50classes_arrows.csv`). 그림 픽셀은 사용하지 않았다.',
         '- z = u_c,1ᵀ(x_T−μ_c)/σ_T. mean shift 방향 = sign[u_c,1ᵀ(μ_c−μ_uc)]. 분산 화살표 = sign[λ_c,1−λ_uc,1] (down 37, up 13).',
         ('- Y = D·A/4096×100 (pp). D = [max(B,W)>0 및 min(B,W)=0] (완전 단색)는' if args.minority_ratio == 0 else
          f'- Y = D·A/4096×100 (pp). D = [max(B,W)>0 및 min(B,W)<{args.minority_ratio:g}·max(B,W)]는') + ' weight별로 따로 판정한다(figure와 동일). 단색 우세가 아니면 Y=0.',
         f'- 샘플 단위 변화량 δ_n = Y_n(w{tw:g}) − Y_n(w1), 동일 seed(동일 initial noise) 쌍.',
         f'- 샘플 집합: (a) 전체 10,000개, (b) w1 또는 w{tw:g}에서 Y>{args.ris_threshold:g}%인 샘플.',
         '- 7개 통계: 전체 변화량 Σδ; |δ|≥3/5/10pp인 샘플의 Σδ; (δ≥K인 샘플 수)−(δ≤−K인 샘플 수), K=3/5/10pp.',
         '- Mean shift 정답: mean shift 방향 반평면(sign(shift)·z>0)에서 통계>0 **그리고** 반대 반평면에서 통계<0. 0(동률)은 오답.',
         '- Variance 기본 정답: 두 tail(sign(shift)·z>cutoff, <−cutoff) 모두 통계 부호 = sign(λ_c,1−λ_uc,1).',
         '- Variance 보정 정답: 한 tail만 틀린 경우, 틀린 tail이 mean shift 방향 tail이고 증가했거나, 반대 방향 tail이고 감소했으면 정답으로 인정.',
         '- 샘플 수가 0인 영역은 부호 0으로 처리되어 오답이 된다(표의 n 확인).', '']
    L += ['## 1) Mean shift 방향 예측', '',
          '| 샘플 집합 | 통계 | shift 방향 ✓ (증가) | 반대 방향 ✓ (감소) | 양쪽 ✓ (요청 기준) | 보조: shift 방향 > 반대 방향 |', '|---|---|---:|---:|---:|---:|']
    for r in dsum.itertuples():
        L.append(f'| {SET_LABEL[r.sample_set]} | {METRIC_LABEL[r.metric]} | {rate(r.toward_ok)} | {rate(r.opposite_ok)} | {rate(r.both_ok)} | {rate(r.relative_ok)} |')
    L += ['', '보조 열은 요청 기준이 아니다. 샘플 수로 나눈 통계(pp/sample 또는 (증가−감소)/n)가 mean shift 방향 반평면에서 반대 반평면보다 큰 클래스 수이며, 두 반평면이 같은 부호로 변한 경우에도 상대적 방향 일치를 본다.']
    L += ['', '### 클래스별 판정 (✓ = 양쪽 반평면 모두 예측대로)', '']
    short = {'total': 'Σδ', 'ge3_total': 'Σδ≥3', 'ge5_total': 'Σδ≥5', 'ge10_total': 'Σδ≥10',
             'ge3_count': '#≥3', 'ge5_count': '#≥5', 'ge10_count': '#≥10'}
    for set_name in ('all', 'ris10'):
        g = direction[direction.sample_set == set_name].set_index('class_idx')
        L += [f'**{SET_LABEL[set_name]}**', '',
              '| class | shift | cos | n(toward/opp) | Σδ toward pp/sample | Σδ opp pp/sample | ' + ' | '.join(short[m] for m in METRICS) + ' | 정답 수 | 보조(Σδ 상대) |',
              '|---:|---|---:|---|---:|---:|' + '---:|' * len(METRICS) + '---:|---:|']
        for c in classes:
            r = g.loc[c]
            L.append(f'| {c} | {"+" if r.mean_shift > 0 else "−"} | {r.cosine_similarity:.3f} | {int(r.toward_n)}/{int(r.opposite_n)} | '
                     f'{r.toward_mean_pp:+.2f} | {r.opposite_mean_pp:+.2f} | ' + ' | '.join(mark(r[f'{m}_both_ok']) for m in METRICS) + f' | {int(r.n_metrics_both_ok)}/7 | {mark(r.total_relative_ok)} |')
        full = g.index[g.n_metrics_both_ok == 7].tolist()
        none = g.index[g.n_metrics_both_ok == 0].tolist()
        L += ['', f'- 7개 통계 모두 일치: {len(full)}개 — {full}', f'- 7개 통계 모두 불일치: {len(none)}개 — {none}', '']
    L += ['## 2) Variance scaling 예측 (tail 변화)', '',
          '| 샘플 집합 | tail | 통계 | shift tail ✓ | 반대 tail ✓ | 양쪽 ✓ (기본) | 예외 구제 | 보정 정답 | down 보정 | up 보정 |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for (set_name, cutoff), g in vsum.groupby(['sample_set', 'cutoff']):
        ga = g[g.arrow == 'all'].set_index('metric')
        gd = g[g.arrow == 'down'].set_index('metric')
        gu = g[g.arrow == 'up'].set_index('metric')
        for m in METRICS:
            a, d, u = ga.loc[m], gd.loc[m], gu.loc[m]
            L.append(f'| {SET_LABEL[set_name]} | ∣z∣>{cutoff:g} | {METRIC_LABEL[m]} | {rate(a.toward_ok)} | {rate(a.opposite_ok)} | {rate(a.strict)} | {rate(a.rescued)} | {rate(a.adjusted)} | {rate(d.adjusted, d.n_classes)} | {rate(u.adjusted, u.n_classes)} |')
    L += ['', '### 클래스별 판정, ∣z∣>2 (✓ = 보정 정답, ✓✓ = 기본 정답)', '']
    for set_name in ('all', 'ris10'):
        g = variance[(variance.sample_set == set_name) & (variance.cutoff == 2.)].set_index('class_idx')
        L += [f'**{SET_LABEL[set_name]}**', '',
              '| class | arrow | cos | n(toward/opp tail) | Σδ toward pp/sample | Σδ opp pp/sample | ' + ' | '.join(short[m] for m in METRICS) + ' | 보정 정답 수 |',
              '|---:|---|---:|---|---:|---:|' + '---:|' * len(METRICS) + '---:|']
        for c in classes:
            r = g.loc[c]
            cells = ['✓✓' if r[f'{m}_strict'] else '✓' if r[f'{m}_adjusted'] else '✗' for m in METRICS]
            L.append(f'| {c} | {r.arrow} | {r.cosine_similarity:.3f} | {int(r.toward_n)}/{int(r.opposite_n)} | '
                     f'{r.toward_mean_pp:+.2f} | {r.opposite_mean_pp:+.2f} | ' + ' | '.join(cells) + f' | {int(r.n_metrics_adjusted)}/7 |')
        full = g.index[g.n_metrics_adjusted == 7].tolist()
        none = g.index[g.n_metrics_adjusted == 0].tolist()
        L += ['', f'- 7개 통계 모두 보정 정답: {len(full)}개 — {full}', f'- 7개 통계 모두 오답: {len(none)}개 — {none}', '']
    # cosine >= 0.99 -------------------------------------------------------------------------
    hi = classes_df[classes_df.cosine_similarity >= .99].class_idx.tolist()
    L += [f'## 3) cos(u_c,1, u_uc,1) ≥ 0.99 인 클래스 ({len(hi)}개)', '', f'클래스: {hi}', '',
          '| 샘플 집합 | 통계 | mean shift 양쪽 ✓ | variance ∣z∣>2 보정 ✓ | variance ∣z∣>2 기본 ✓ |', '|---|---|---:|---:|---:|']
    for set_name in ('all', 'ris10'):
        gd = direction[(direction.sample_set == set_name) & direction.class_idx.isin(hi)]
        gv = variance[(variance.sample_set == set_name) & (variance.cutoff == 2.) & variance.class_idx.isin(hi)]
        for m in METRICS:
            L.append(f'| {SET_LABEL[set_name]} | {METRIC_LABEL[m]} | {rate(gd[f"{m}_both_ok"].sum(), len(hi))} | {rate(gv[f"{m}_adjusted"].sum(), len(hi))} | {rate(gv[f"{m}_strict"].sum(), len(hi))} |')
    L += ['', '| class | shift | arrow | cos | mean shift 정답 수(all) | mean shift 정답 수(ris10) | var ∣z∣>2 보정 정답 수(all) | var ∣z∣>2 보정 정답 수(ris10) |',
          '|---:|---|---|---:|---:|---:|---:|---:|']
    for c in hi:
        d0 = direction[(direction.class_idx == c)].set_index('sample_set')
        v0 = variance[(variance.class_idx == c) & (variance.cutoff == 2.)].set_index('sample_set')
        L.append(f'| {c} | {"+" if d0.loc["all", "mean_shift"] > 0 else "−"} | {d0.loc["all", "arrow"]} | {d0.loc["all", "cosine_similarity"]:.4f} | '
                 f'{int(d0.loc["all", "n_metrics_both_ok"])}/7 | {int(d0.loc["ris10", "n_metrics_both_ok"])}/7 | '
                 f'{int(v0.loc["all", "n_metrics_adjusted"])}/7 | {int(v0.loc["ris10", "n_metrics_adjusted"])}/7 |')
    # Supplementary even/odd section -----------------------------------------------------------
    cd = classes_df.set_index('class_idx')
    L += ['## 4) 보조 분석: δ(z)의 odd/even 분해 (제안 방법, 전체 샘플)', '',
          '- 회귀 δ_n = a + b·z_n + c·(z_n²−1) (최소제곱, 10,000 샘플). 예측: sign(b)=sign(mean shift), sign(c)=sign(λ_c,1−λ_uc,1).',
          '- Even tail 차: ½[mean δ(shift tail) + mean δ(반대 tail)] − mean δ(|z|<1). 두 tail 평균으로 odd(mean shift) 성분을 상쇄하고 중심을 빼서 전체 offset을 제거한다. 예측: 부호 = sign(λ_c,1−λ_uc,1).', '',
          '| 판정 | 정답 클래스 | down (37) | up (13) |', '|---|---:|---:|---:|']
    down, up = cd[cd.arrow == 'down'], cd[cd.arrow == 'up']
    L.append(f'| sign(b) = mean shift 방향 | {rate(cd.reg_linear_ok.sum())} | {rate(down.reg_linear_ok.sum(), 37)} | {rate(up.reg_linear_ok.sum(), 13)} |')
    L.append(f'| sign(c) = λ 차 부호 | {rate(cd.reg_quadratic_ok.sum())} | {rate(down.reg_quadratic_ok.sum(), 37)} | {rate(up.reg_quadratic_ok.sum(), 13)} |')
    for c_ in CUTOFFS:
        L.append(f'| even tail(∣z∣>{c_:g}) − center 부호 = λ 차 부호 | {rate(cd[f"even_tail_ok_{c_:g}"].sum())} | {rate(down[f"even_tail_ok_{c_:g}"].sum(), 37)} | {rate(up[f"even_tail_ok_{c_:g}"].sum(), 13)} |')
    L += ['', '| class | shift | arrow | cos | b (pp/σ) | c (pp/σ²) | b ✓ | c ✓ | even tail−center ∣z∣>2 (pp) | ✓ |', '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in classes:
        r = cd.loc[c]
        L.append(f'| {c} | {"+" if r.mean_shift > 0 else "−"} | {r.arrow} | {r.cosine_similarity:.3f} | {r.reg_linear:+.3f} | {r.reg_quadratic:+.3f} | {mark(r.reg_linear_ok)} | {mark(r.reg_quadratic_ok)} | {r["even_tail_minus_center_2"]:+.2f} | {mark(r.even_tail_ok_2)} |')
    L += ['', f'- sign(c) 오답 클래스: {cd.index[~cd.reg_quadratic_ok].tolist()}',
          f'- even tail(∣z∣>2)−center 오답 클래스: {cd.index[~cd.even_tail_ok_2].tolist()}',
          f'- sign(b) 오답 클래스: {cd.index[~cd.reg_linear_ok].tolist()}', '']
    L += ['', '## 산출물', '',
          '- [class_overview.csv](class_overview.csv): 클래스별 shift/λ 차/cos, 샘플 수.',
          '- [mean_shift_per_class.csv](mean_shift_per_class.csv), [mean_shift_summary.csv](mean_shift_summary.csv)',
          '- [variance_per_class.csv](variance_per_class.csv) (cutoff 2/2.5/3), [variance_summary.csv](variance_summary.csv)',
          f'- 재현: `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/evaluate_w1_w2_arrow_prediction_accuracy.py --target-weight {tw:g}`', '']
    (out / 'REPORT_KO.md').write_text('\n'.join(L))
    (out / 'manifest.json').write_text(json.dumps(dict(
        classes=classes, target_weight=tw, reference_weight=1., ris_threshold_pct=args.ris_threshold,
        pp_thresholds=list(PP), cutoffs=list(CUTOFFS), metrics=METRICS,
        source_manifest=str(SOURCE / 'manifest.json'),
        coverage_definition='Y = 100*D*A/4096, D=one-color-dominant(min(B,W)<0.05 max(B,W), max>0), per weight',
        rescue_rule='exactly one tail wrong and (toward tail increased or opposite tail decreased)',
        minority_ratio=args.minority_ratio), indent=2) + '\n')
    print(dsum[['sample_set', 'metric', 'toward_ok', 'opposite_ok', 'both_ok']].to_string(index=False))
    print(vsum[vsum.arrow == 'all'][['sample_set', 'cutoff', 'metric', 'strict', 'rescued', 'adjusted']].to_string(index=False))
    print(out / 'REPORT_KO.md')


if __name__ == '__main__':
    main()
