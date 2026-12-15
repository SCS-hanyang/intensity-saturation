#!/usr/bin/env python3
"""Evaluate classwise mean direction and tail variance predictions on one-color RIS."""
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_cfg_weight_signed_ris_balance import WEIGHTS, one_color_dominant_mask, valid_cache

ROOT = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/evaluate_one_color_direction_variance.py').parent
R = ROOT / 'results'
SOURCE = R / 'u1_direction_one_color_50classes'
OUT = R / 'one_color_direction_variance_accuracy_50classes'


def tail_verdict(delta_toward, delta_opposite, variance_sign):
    """Apply the user's literal exceptions only to exactly one incorrect tail."""
    toward_ok = variance_sign * delta_toward > 0
    opposite_ok = variance_sign * delta_opposite > 0
    both = toward_ok and opposite_ok
    one = toward_ok != opposite_ok
    exception_down = one and variance_sign < 0 and not toward_ok and delta_toward > 0
    exception_up = one and variance_sign > 0 and not opposite_ok and delta_opposite > 0
    return toward_ok, opposite_ok, both, one, exception_down, exception_up, both or exception_down or exception_up


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoints', action='store_true', help='Use the original figure endpoint bins: z<-3 and z>=3.')
    parser.add_argument('--all-ris', action='store_true', help='Use all absolute RGB RIS without a one-color filter.')
    args = parser.parse_args()
    cutoffs = (3.,) if args.endpoints else (2., 2.5)
    if args.endpoints:
        OUT = R / 'one_color_direction_variance_endpoints_50classes'
    if args.all_ris:
        OUT = OUT.with_name(OUT.name.replace('one_color_', 'all_ris_'))
    OUT.mkdir(parents=True, exist_ok=True)
    # Strict changes, equality, one-tail rescue, and the literal upward exception.
    assert tail_verdict(-1, -2, -1)[2]
    assert tail_verdict(1, -2, -1)[4:7] == (True, False, True)
    assert not tail_verdict(-1, 2, -1)[6]
    assert not tail_verdict(0, -2, -1)[6]
    assert not tail_verdict(1, -2, 1)[6]
    assert tail_verdict(1, 2, 1)[2]
    meta = json.loads((SOURCE / 'manifest.json').read_text())
    classes = meta['classes']
    assert len(classes) == len(set(classes)) == 50
    arrows = pd.read_csv(R / 'tables/u1_one_color_50classes_arrows.csv')
    arrows = arrows[arrows['rank'] == 1].set_index('class_idx')
    drows, trows, audit = [], [], []
    for c in classes:
        with np.load(SOURCE / f'projection_{c:03d}.npz') as p:
            z = p['z_normalized']
            seeds = p['seeds']
            shift = float(p['mean_shift'])
        np.testing.assert_array_equal(seeds, np.arange(meta['seed_start'], meta['seed_end'] + 1))
        np.testing.assert_allclose(shift, arrows.loc[c, 'mean_shift'], atol=1e-7)
        variance = float(arrows.loc[c, 'lambda_difference'])
        assert shift != 0 and variance != 0 and np.isfinite(z).all()
        cache = R / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz'
        assert valid_cache(cache, c, WEIGHTS, .95)
        with np.load(cache) as d:
            a, w, b = [d[k].astype(np.int64) for k in ('absolute_count', 'white_count', 'black_count')]
        dominant = one_color_dominant_mask(w, b, .05)
        filtered = np.where(dominant, a, 0)
        y = a if args.all_ris else filtered
        for region, mask in [('all', np.ones(len(z), dtype=bool)), ('left_endpoint', z < -3), ('right_endpoint', z >= 3)]:
            for wi, weight in enumerate(WEIGHTS):
                audit.append(dict(class_idx=c, weight=weight, region=region,
                    n_samples=int(mask.sum()), n_one_color=int(dominant[wi, mask].sum()),
                    all_ris_pixel_sum=int(a[wi, mask].sum()), one_color_pixel_sum=int(filtered[wi, mask].sum()),
                    removed_pixel_sum=int((a[wi, mask]-filtered[wi, mask]).sum())))
        assert y.shape == (5, len(z)) and np.all((y >= 0) & (y <= 4096))
        aligned = np.sign(shift) * z
        toward, opposite = aligned > 0, aligned < 0
        nt, no = int(toward.sum()), int(opposite.sum())
        assert nt > 0 and no > 0
        direction = {}
        for wi, weight in enumerate(WEIGHTS[1:], 1):
            st, so = int(y[wi, toward].sum()), int(y[wi, opposite].sum())
            # Exact integer cross multiplication avoids rounding at equal means.
            contrast = st * no - so * nt
            direction[weight] = contrast > 0
            drows.append(dict(class_idx=c, weight=weight, mean_shift=shift,
                mean_shift_side='positive' if shift > 0 else 'negative',
                n_toward=nt, n_opposite=no, n_zero=int((z == 0).sum()),
                toward_pixel_sum=st, opposite_pixel_sum=so,
                toward_coverage_pct=100*st/nt/4096, opposite_coverage_pct=100*so/no/4096,
                difference_pp=100*(st/nt-so/no)/4096,
                correct=contrast > 0, tie=contrast == 0))
        for cutoff in cutoffs:
            masks = {'toward': aligned > cutoff, 'opposite': aligned < -cutoff}
            if args.endpoints:
                # Match np.digitize(..., right=False) in the plotted figure.
                left, right = z < -3., z >= 3.
                masks = {'toward': right if shift > 0 else left,
                         'opposite': left if shift > 0 else right}
            assert all(mask.sum() > 0 for mask in masks.values())
            for wi, weight in [(1, 2.), (4, 3.5)]:
                row = dict(class_idx=c, weight=weight, cutoff=cutoff, mean_shift=shift,
                    mean_shift_side='positive' if shift > 0 else 'negative',
                    lambda_difference=variance, arrow='down' if variance < 0 else 'up',
                    direction_correct=direction[weight], direction_w2_correct=direction[2.])
                changes = {}
                for side, mask in masks.items():
                    n = int(mask.sum())
                    before, after = int(y[0, mask].sum()), int(y[wi, mask].sum())
                    changes[side] = after - before
                    row.update({f'n_{side}': n, f'{side}_w1_pixel_sum': before,
                        f'{side}_target_pixel_sum': after,
                        f'{side}_w1_coverage_pct': 100*before/n/4096,
                        f'{side}_target_coverage_pct': 100*after/n/4096,
                        f'{side}_delta_pp': 100*(after-before)/n/4096,
                        f'{side}_tie': after == before})
                verdict = tail_verdict(changes['toward'], changes['opposite'], np.sign(variance))
                row.update(zip(('toward_correct', 'opposite_correct', 'both_correct',
                    'exactly_one_correct', 'exception_down', 'exception_up', 'adjusted_correct'), verdict))
                row['exception_rescued'] = row['exception_down'] or row['exception_up']
                row['joint_strict'] = direction[weight] and row['both_correct']
                row['joint_adjusted'] = direction[weight] and row['adjusted_correct']
                row['joint_exception_only'] = direction[weight] and row['exception_rescued']
                row['joint_w2_direction_strict'] = direction[2.] and row['both_correct']
                row['joint_w2_direction_adjusted'] = direction[2.] and row['adjusted_correct']
                trows.append(row)
    directions, tails = pd.DataFrame(drows), pd.DataFrame(trows)
    assert len(directions) == 200 and len(tails) == 100 * len(cutoffs)
    assert not tails.exception_up.any()
    assert (tails.adjusted_correct == (tails.both_correct | tails.exception_rescued)).all()
    directions.to_csv(OUT / 'direction_per_class.csv', index=False)
    pd.DataFrame(audit).to_csv(OUT / 'filter_audit.csv', index=False)
    tails.to_csv(OUT / 'variance_per_class.csv', index=False)
    ds = directions.groupby('weight').agg(n_classes=('class_idx', 'size'), correct=('correct', 'sum'), ties=('tie', 'sum')).reset_index()
    ds['accuracy_pct'] = ds.correct / ds.n_classes * 100
    ds.to_csv(OUT / 'direction_summary.csv', index=False)
    metrics = ['toward_correct', 'opposite_correct', 'both_correct', 'exactly_one_correct',
        'exception_down', 'exception_up', 'exception_rescued', 'adjusted_correct',
        'joint_strict', 'joint_adjusted', 'joint_exception_only',
        'joint_w2_direction_strict', 'joint_w2_direction_adjusted', 'toward_tie', 'opposite_tie']
    srows = []
    for (cutoff, weight), g in tails.groupby(['cutoff', 'weight']):
        for arrow, group in [('all', g), ('down', g[g.arrow == 'down']), ('up', g[g.arrow == 'up'])]:
            row = dict(cutoff=cutoff, weight=weight, arrow=arrow, n_classes=len(group))
            for metric in metrics:
                row[metric] = int(group[metric].sum())
                row[metric + '_pct'] = 100*row[metric]/len(group) if len(group) else np.nan
            srows.append(row)
    summary = pd.DataFrame(srows)
    summary.to_csv(OUT / 'variance_summary.csv', index=False)
    def rate(n, total=50):
        return f'{int(n)}/{total} ({100*n/total:.0f}%)'
    w2 = ds[ds.weight == 2].iloc[0]
    lines = ['# 단색 우세 RIS: 방향·분산 예측 정답률', '',
        f'방향 예측은 **w2에서 {rate(w2.correct)}** 클래스가 맞았다.', '',
        '## 데이터 및 판정 기준', '',
        '- 기존 47개 + 534, 535, 555의 50개 클래스, 클래스·weight별 10,000개 샘플. 동일 seed끼리 비교.',
        '- z = u_c,1ᵀ(x_T−μ_c)/σ_T, σ_T=80. mean shift 방향은 sign[u_c,1ᵀ(μ_c−μ_uc)].',
        '- D = [max(B,W)>0 및 min(B,W)<0.05 max(B,W)]. Y=D·A/4096. A는 모든 RGB 절댓값이 0.95를 넘는 픽셀 수, W/B는 모든 RGB가 각각 0.95 초과/−0.95 미만인 픽셀 수.',
        '- 각 영역의 면적은 해당 영역 전체 샘플의 Y 평균이다. 단색 우세가 아닌 이미지는 0으로 기여한다. 샘플 수 차이를 제거하기 위해 총면적이 아닌 평균 면적을 비교한다.',
        '- 방향 정답: 해당 weight에서 z=0 기준 mean shift 방향 평균 면적 > 반대 방향 평균 면적. w1 대비 증가량 비교가 아니다. z=0인 샘플은 양쪽에서 제외.',
        '- tail 값은 마지막 plot 점이 아닌 z>cutoff 및 z<−cutoff 구간 각각의 전체 샘플 평균. cutoff=2와 2.5에 대해 독립 계산한다.',
        '- 분산 기본 정답: λ_c,1<λ_uc,1이면 두 tail 모두 w1 대비 감소, λ_c,1>λ_uc,1이면 두 tail 모두 증가. 같은 tail에서 동일 seed 집합을 사용한다.',
        '- 동률(방향 차이 0 또는 tail 변화 0)은 정답으로 세지 않는다. 모든 전체 정답률의 분모는 50이며 클래스별 동일 가중이다.',
        '- 보정 정답은 기본 정답 또는 정확히 한 tail만 맞고 틀린 tail이 요청한 예외 조건을 충족한 경우다.',
        '- 예외 1: 아래 화살표이고 틀린 tail이 mean shift 방향이며 증가한 경우. 예외 2: 위 화살표이고 틀린 tail이 mean shift 반대 방향이며 증가한 경우.',
        '- **예외 2는 문구 그대로라면 발생 불가능하다.** 위 화살표에서 증가한 tail은 이미 맞은 tail이므로 추가 정답이 없다. 감소 조건으로 바꾸어 해석하지 않았다.',
        '- 동시 정답은 방향과 분산을 같은 target weight에서 판정한다. CSV에는 방향만 w2로 고정한 교차 판정도 별도로 포함한다.', '',
        '## 방향 예측 (보고 기준: w2)', '',
        f'- 맞음: **{rate(w2.correct)}**, 동률: {int(w2.ties)}개.',
        '- w2.5, w3, w3.5 결과도 direction_summary.csv 및 direction_per_class.csv에 저장했다.', '',
        '## 분산 예측 및 동시 정답률', '',
        '| Tail 구간 | 변화 | 양쪽 tail 정답 | 예외로 추가 정답 | 보정 정답 | 방향+양쪽 tail | 방향+보정 tail |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in summary[summary.arrow == 'all'].itertuples():
        lines.append(f'| |z|>{row.cutoff:g} | w1→w{row.weight:g} | {rate(row.both_correct)} | {rate(row.exception_rescued)} | {rate(row.adjusted_correct)} | {rate(row.joint_strict)} | {rate(row.joint_adjusted)} |'.replace('| |z|>', '| ∣z∣>'))
    lines += ['', '“방향+보정 tail”은 “방향+양쪽 tail”에 “방향+한쪽 tail+예외”를 더한 누적 정답률이다.', '',
        '| Tail 구간 | 변화 | 방향+한쪽 tail+예외만 |', '|---|---|---:|']
    for row in summary[summary.arrow == 'all'].itertuples():
        lines.append(f'| ∣z∣>{row.cutoff:g} | w1→w{row.weight:g} | {rate(row.joint_exception_only)} |')
    lines += ['', '## 화살표 방향별 분산 정답률', '',
        '| Tail 구간 | 변화 | 화살표 | 클래스 수 | 양쪽 tail 정답 | 보정 정답 |', '|---|---|---|---:|---:|---:|']
    for row in summary[summary.arrow != 'all'].itertuples():
        lines.append(f'| ∣z∣>{row.cutoff:g} | w1→w{row.weight:g} | {row.arrow} | {row.n_classes} | {rate(row.both_correct, row.n_classes)} | {rate(row.adjusted_correct, row.n_classes)} |')
    lines += ['', '## 검증 및 산출물', '',
        f'- tail당 샘플 수 범위: {min(tails.n_toward.min(), tails.n_opposite.min())}–{max(tails.n_toward.max(), tails.n_opposite.max())}.',
        f'- 방향 동률(모든 weight): {int(directions.tie.sum())}건. tail 변화 동률(모든 cutoff·target): {int(tails.toward_tie.sum()+tails.opposite_tie.sum())}건.',
        '- 정답률은 관측된 평균의 부호로 판정한 기술 통계이며 유의성 검정 통과율은 아니다.',
        '- seed 순서, 50개 클래스와 5개 weight의 캐시 shape·threshold, mean shift 일치, 엄격한 증가/감소 및 예외 판정 사례를 검증했다. 앞선 figure 생성에서 원본 이미지 4,750개의 A/W/B 캐시 일치를 검증했다.',
        '- [클래스별 방향](direction_per_class.csv), [방향 요약: 모든 weight](direction_summary.csv)',
        '- [클래스별 tail 값·변화·판정](variance_per_class.csv), [분산·동시 정답률 요약](variance_summary.csv)',
        '- 재현: 프로젝트 루트에서 `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/evaluate_one_color_direction_variance.py`', '']
    report = '\n'.join(lines)
    if args.endpoints:
        report = report.replace('# 단색 우세 RIS: 방향·분산 예측 정답률', '# 단색 우세 RIS: figure 양쪽 끝 점 기준 방향·분산 예측 정답률')
        report = report.replace('tail 값은 마지막 plot 점이 아닌 z>cutoff 및 z<−cutoff 구간 각각의 전체 샘플 평균. cutoff=2와 2.5에 대해 독립 계산한다.', 'tail 값은 figure의 양쪽 마지막 plot 점이다. 왼쪽 z<−3, 오른쪽 z≥3 bin의 평균 coverage를 사용한다. 개별 이미지 최댓값이 아니다. 표의 ∣z∣>3 표기는 이 두 endpoint bin을 뜻한다.')
        report = report.replace('evaluate_one_color_direction_variance.py`', 'evaluate_one_color_direction_variance.py --endpoints`')
    if args.endpoints and not args.all_ris:
        plotted = pd.read_csv(R / 'tables/u1_one_color_50classes_bins.csv')
        for row in tails.itertuples():
            for side in ('toward', 'opposite'):
                right = (row.mean_shift > 0) == (side == 'toward')
                bin_index = 13 if right else 0
                for weight, label in [(1., 'w1'), (row.weight, 'target')]:
                    point = plotted[(plotted.class_idx == row.class_idx) & (plotted.weight == weight) & (plotted.bin_index == bin_index)].iloc[0]
                    assert point.n_samples == getattr(row, 'n_' + side)
                    np.testing.assert_allclose(100 * point.mean_coverage, getattr(row, f'{side}_{label}_coverage_pct'), atol=1e-12)
        report += '\n- 모든 클래스의 endpoint 샘플 수와 coverage를 실제 figure bin CSV와 대조하여 일치 확인.\n'
    if args.all_ris:
        report = report.replace('단색 우세 RIS:', '전체 RIS (단색 필터 없음):')
        report = report.replace('D = [max(B,W)>0 및 min(B,W)<0.05 max(B,W)]. Y=D·A/4096.', '단색 판정 없이 Y=A/4096.')
        report = report.replace('단색 우세가 아닌 이미지는 0으로 기여한다.', '흑백 공존 여부와 관계없이 모든 RIS 면적을 포함한다.')
        report = report.replace('evaluate_one_color_direction_variance.py --endpoints`', 'evaluate_one_color_direction_variance.py --endpoints --all-ris`')
        if not args.endpoints:
            report = report.replace('evaluate_one_color_direction_variance.py`', 'evaluate_one_color_direction_variance.py --all-ris`')
    (OUT / 'REPORT_KO.md').write_text(report)
    (OUT / 'manifest.json').write_text(json.dumps(dict(classes=classes, one_color_filter=not args.all_ris, weights=list(WEIGHTS), cutoffs=list(cutoffs), tail_definition='figure endpoint bins z<-3 and z>=3' if args.endpoints else 'threshold tail averages', variance_target_weights=[2, 3.5], source_manifest=str(SOURCE / 'manifest.json'), exception_2='literal increase; logically cannot rescue an incorrect upward tail', joint_direction_weight='same as variance target'), indent=2) + '\n')
    print(ds.to_string(index=False))
    print(summary[summary.arrow == 'all'][['cutoff', 'weight', 'both_correct', 'exception_rescued', 'adjusted_correct', 'joint_strict', 'joint_adjusted', 'joint_exception_only']].to_string(index=False))
    print(OUT / 'REPORT_KO.md')


if __name__ == '__main__':
    main()
