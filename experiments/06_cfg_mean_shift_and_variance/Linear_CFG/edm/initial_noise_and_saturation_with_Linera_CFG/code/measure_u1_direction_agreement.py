#!/usr/bin/env python3
"""Class-level signed w2-w1 RIS changes: mean shift and two-tail variance rules."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/path/to/workspace/Linear_CFG/edm/initial_noise_and_saturation_with_Linera_CFG/code/measure_u1_direction_agreement.py').parents[1]
STEM = 'u1_w1_to_w2_direction_agreement'


def variance_rules(left, right, variance_sign, mean_sign):
    """Strict sign agreement; rescue exactly one failing tail with opposing mean effect."""
    left_ok = variance_sign * left > 0
    right_ok = variance_sign * right > 0
    strict = left_ok and right_ok
    rescue_decrease = False
    rescue_increase = False
    if left_ok != right_ok:
        failed_side = 1 if left_ok else -1
        failed_delta = right if left_ok else left
        rescue_decrease = variance_sign < 0 and failed_delta > 0 and mean_sign == failed_side
        rescue_increase = variance_sign > 0 and failed_delta < 0 and mean_sign == -failed_side
    return bool(left_ok), bool(right_ok), bool(strict), bool(rescue_decrease), bool(rescue_increase)


def main():
    # Sign-sensitive checks: equality does not pass; neither-tail success cannot be rescued.
    assert variance_rules(-.1,.2,-1,1) == (True,False,False,True,False)
    assert variance_rules(-.1,.2,-1,-1) == (True,False,False,False,False)
    assert variance_rules(-.1,.2,1,1) == (False,True,False,False,True)
    assert variance_rules(.1,.2,-1,1)[2:] == (False,False,False)
    assert variance_rules(-.1,0.,-1,1)[2:] == (False,False,False)
    manifest = json.loads((ROOT/'data/manifest.json').read_text())
    arrows = pd.read_csv(ROOT/'data/arrows.csv').query('rank == 1').set_index('class_idx')
    rows = []
    for c in manifest['classes']:
        a = arrows.loc[c]
        ms, vs = int(np.sign(a.mean_shift)), int(np.sign(a.lambda_difference))
        with np.load(ROOT/f'data/class_{c:03d}.npz') as d:
            z = d['z_centered'][:,0]
            weights = d['weights']
            w1 = np.flatnonzero(weights == 1.).item()
            w2 = np.flatnonzero(weights == 2.).item()
            before = d['absolute_count'][w1].astype(np.int64)
            after = d['absolute_count'][w2].astype(np.int64)
            delta = after-before
        row = dict(class_idx=c,n_samples=len(z),mean_shift=a.mean_shift,
            mean_shift_direction={-1:'left',0:'zero',1:'right'}[ms],
            lambda_difference=a.lambda_difference,
            variance_direction={-1:'decrease',0:'zero',1:'increase'}[vs],
            n_z_equal_zero=int((z==0).sum()),n_abs_z_equal_2=int((abs(z)==2).sum()))
        means = {}
        for name,mask in [('left',z<0),('right',z>0),('left_tail',z < -2),('right_tail',z>2)]:
            n = int(mask.sum())
            if n == 0:
                raise ValueError(f'class {c}: empty {name}')
            signed_sum = int(delta[mask].sum())
            means[name] = signed_sum/n
            row.update({f'{name}_n':n,f'{name}_w1_area_pct':float(before[mask].mean()/4096*100),
                f'{name}_w2_area_pct':float(after[mask].mean()/4096*100),
                f'{name}_delta_pp':signed_sum/n/4096*100,
                f'{name}_delta_pixel_sum':signed_sum})
        # Integer cross multiplication avoids roundoff when comparing the two means.
        contrast = row['right_delta_pixel_sum']*row['left_n'] - row['left_delta_pixel_sum']*row['right_n']
        row['right_minus_left_delta_pp']=(means['right']-means['left'])/4096*100
        row['mean_shift_eligible'] = ms != 0
        row['mean_shift_pass'] = ms*contrast > 0
        row['variance_eligible'] = vs != 0
        lo,ro,strict,exc1,exc2 = variance_rules(means['left_tail'],means['right_tail'],vs,ms)
        row.update(left_tail_variance_pass=lo,right_tail_variance_pass=ro,
            variance_both_tails_pass=strict,variance_exactly_one_tail_pass=lo != ro,
            variance_exception_1_pass=exc1,variance_exception_2_pass=exc2,
            variance_with_exceptions_pass=strict or exc1 or exc2,
            variance_exception_failed_side=('right' if lo else 'left') if exc1 or exc2 else '',
            mean_and_variance_strict_pass=row['mean_shift_pass'] and strict,
            mean_and_variance_with_exceptions_pass=row['mean_shift_pass'] and (strict or exc1 or exc2))
        rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 50 and df.class_idx.nunique() == 50
    assert (df.variance_both_tails_pass <= df.variance_with_exceptions_pass).all()
    assert not (df.variance_exception_1_pass & df.variance_exception_2_pass).any()
    summary = []
    metrics = {
        'mean_shift_pass':'mean_shift_eligible',
        'variance_both_tails_pass':'variance_eligible',
        'variance_exactly_one_tail_pass':'variance_eligible',
        'variance_exception_1_pass':'variance_eligible',
        'variance_exception_2_pass':'variance_eligible',
        'variance_with_exceptions_pass':'variance_eligible',
        'mean_and_variance_strict_pass':None,
        'mean_and_variance_with_exceptions_pass':None,
    }
    for group,part in [('all',df),('variance_decrease',df[df.variance_direction=='decrease']),('variance_increase',df[df.variance_direction=='increase'])]:
        for metric,eligible in metrics.items():
            n = len(part)
            ne = int(part[eligible].sum()) if eligible else int((part.mean_shift_eligible & part.variance_eligible).sum())
            passed = int(part[metric].sum())
            summary.append(dict(group=group,metric=metric,n_classes=n,n_eligible=ne,n_pass=passed,
                percent_all_classes=100*passed/n if n else None,percent_eligible_classes=100*passed/ne if ne else None))
    out = ROOT/'results/tables'
    df.to_csv(out/f'{STEM}_per_class.csv',index=False)
    sd = pd.DataFrame(summary)
    sd.to_csv(out/f'{STEM}_summary.csv',index=False)
    settings = dict(weights=[1,2],classes=manifest['classes'],coordinate='z=u1^T(xT-mu_c)/sigma_T; sigma_T=80',
        mean_regions='left z<0; right z>0',tail_regions='left z<-2; right z>2 (normalized coordinate)',
        area='all RGB abs(x)>0.95 pixel count / 4096; all samples, no composition filter',
        delta='mean(area_w2-area_w1) within a fixed same-seed region; signed, not absolute; tables use percentage points',
        mean_rule='mean_shift * (right mean delta - left mean delta) > 0',
        variance_strict='lambda_difference * left_tail_delta > 0 AND lambda_difference * right_tail_delta > 0',
        exception_1='Exactly one tail passes; variance decreases; failed tail delta>0; mean shift points toward failed tail',
        exception_2='Exactly one tail passes; variance increases; failed tail delta<0; mean shift points away from failed tail',
        ties='Zero change is not increase/decrease and cannot be rescued; zero arrows ineligible, reported separately',
        aggregation='Equal class weight; main denominator is all 50 classes; eligible denominator also reported',
        source='Packaged cached per-image measurements; original images not remeasured')
    (out/f'{STEM}_settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    lines=['# u1: w1 → w2 saturation 변화와 방향 일치','',
        '각 클래스에서 동일 seed의 saturation 면적 변화(w2−w1)를 계산하고, 해당 영역 전체 샘플에 대해 평균했다. 변화량은 절댓값이 아닌 부호 있는 값이며 단위는 percentage points(pp)다.',
        '', 'z = u1ᵀ(xT−μc)/σT, σT=80. Mean shift는 z<0과 z>0을 비교하고, variance는 z<−2와 z>2를 각각 확인한다. 정규화 전 좌표에서 tail 경계는 ±160이다.',
        '', 'Mean shift가 오른쪽이면 Δ오른쪽 > Δ왼쪽, 왼쪽이면 Δ왼쪽 > Δ오른쪽일 때 통과한다. Variance 감소는 양쪽 tail 모두 Δ<0, 증가는 모두 Δ>0이어야 엄격 기준을 통과한다.',
        '', '예외는 정확히 한쪽 tail만 엄격 기준을 만족할 때 적용한다. (1) variance 감소인데 반대 tail이 증가하면 그 tail 방향으로 mean shift가 있을 때 통과. (2) variance 증가인데 반대 tail이 감소하면 그 tail 반대 방향으로 mean shift가 있을 때 통과. 변화가 0이면 엄격 기준과 예외 모두 통과하지 않는다.',
        '', '| 측정 | 통과 클래스 | 비율 (전체 50개 기준) |','|---|---:|---:|']
    labels={'mean_shift_pass':'Mean shift 방향 일치','variance_both_tails_pass':'Variance: 양쪽 tail 모두 일치','variance_exactly_one_tail_pass':'Variance: 정확히 한쪽 tail만 일치 (예외 적용 전)',
        'variance_exception_1_pass':'예외 1로 추가 통과','variance_exception_2_pass':'예외 2로 추가 통과','variance_with_exceptions_pass':'Variance: 예외 포함 통과',
        'mean_and_variance_strict_pass':'Mean shift 및 variance 엄격 기준 모두 통과','mean_and_variance_with_exceptions_pass':'Mean shift 및 variance 예외 포함 모두 통과'}
    for r in sd[sd.group=='all'].itertuples():
        lines.append(f'| {labels[r.metric]} | {r.n_pass}/50 | {r.percent_all_classes:.1f}% |')
    lines += ['',f'Zero mean-shift classes: {int((~df.mean_shift_eligible).sum())}; zero variance-arrow classes: {int((~df.variance_eligible).sum())}.',
        '', '## 클래스 목록','']
    for key in ['mean_shift_pass','variance_both_tails_pass','variance_exception_1_pass','variance_exception_2_pass','variance_with_exceptions_pass']:
        lines.append(f'- {labels[key]}: '+', '.join(map(str,df.loc[df[key],'class_idx'].tolist())))
    lines += ['', '## 파일','',f'- `{STEM}_per_class.csv`: 클래스별 방향, 구간별 샘플 수, w1/w2 평균 면적, 부호 있는 변화량, 각 판정.',
        f'- `{STEM}_summary.csv`: 전체 및 variance 증가/감소 그룹별 비율.',f'- `{STEM}_settings.json`: 판정 정의와 입력 설정.',
        '', '기존에 저장된 전체 RIS 측정값을 사용했으며 one color/coexistence 필터는 적용하지 않았다. 원본 이미지 재측정은 수행하지 않았다.',
        '', '재현: 프로젝트 루트에서 `.venv/bin/python Linear_CFG/edm/initial_noise_and_saturation_with_Linera_CFG/code/measure_u1_direction_agreement.py` 실행.','']
    (out/f'{STEM}.md').write_text('\n'.join(lines))
    print(sd[sd.group=='all'].to_string(index=False))

if __name__=='__main__':
    main()
