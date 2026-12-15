#!/usr/bin/env python3
"""Compare stored-statistic and actual w2-w1 output-moment RIS predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_cfg_weight_signed_ris_balance import WEIGHTS, valid_cache, one_color_dominant_mask
from evaluate_one_color_direction_variance import tail_verdict
from plot_cfg_weight_projection_ris_arrows import DATA_ROOT, load_modes

R = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/evaluate_empirical_ris_accuracy.py').parent / 'results'
OUT = R / 'empirical_ris_accuracy_50classes'
SOURCE = R / 'u1_direction_one_color_50classes'


def projections(c, seeds):
    basis, _ = load_modes(DATA_ROOT / f'class_{c}/covariance.pt')
    u = basis[:, 0].astype(np.float64)
    old_basis = sorted((R / 'cache').glob(f'class_{c:03d}_top*.npz'))
    if old_basis:
        with np.load(old_basis[0]) as d:
            np.testing.assert_array_equal(u, d['basis'][:, 0])
    old = R / 'empirical_cfg_arrows/projections' / f'class_{c:03d}.npz'
    own = OUT / 'projections' / f'class_{c:03d}.npz'
    cache = old if old.exists() else own
    values = []
    for weight in (1, 2):
        path = DATA_ROOT / f'class_{c}/cfg_samples/cfg/w{weight}/final.npy'
        images = np.load(path, mmap_mode='r')
        assert images.shape == (len(seeds), 3, 64, 64)
        if cache.exists():
            with np.load(cache) as d:
                np.testing.assert_array_equal(d['seeds'], seeds)
                p = d[f'w{weight}']
                if p.ndim == 2:
                    p = p[:, 0]
            ids = np.linspace(0, len(seeds)-1, 19, dtype=int)
            raw = np.asarray(images[ids], dtype=np.float64).reshape(len(ids), -1) @ u
            np.testing.assert_allclose(p[ids], raw, rtol=1e-10, atol=1e-9)
        else:
            p = np.empty(len(seeds), dtype=np.float64)
            for start in range(0, len(seeds), 256):
                batch = np.asarray(images[start:start+256], dtype=np.float64).reshape(-1, len(u))
                p[start:start+len(batch)] = batch @ u
        assert p.shape == seeds.shape and np.isfinite(p).all()
        values.append(p)
    if not cache.exists():
        np.savez_compressed(own, seeds=seeds, w1=values[0], w2=values[1])
    return values


def main():
    torch.set_num_threads(4)
    (OUT / 'projections').mkdir(parents=True, exist_ok=True)
    meta = json.loads((SOURCE / 'manifest.json').read_text())
    classes = meta['classes']
    assert len(classes) == len(set(classes)) == 50
    theory = pd.read_csv(R / 'tables/u1_one_color_50classes_arrows.csv').query('rank == 1').set_index('class_idx')
    moments, directions, tails = [], [], []
    for c in classes:
        with np.load(SOURCE / f'projection_{c:03d}.npz') as d:
            seeds, z = d['seeds'], d['z_normalized']
        np.testing.assert_array_equal(seeds, np.arange(meta['seed_start'], meta['seed_end']+1))
        p1, p2 = projections(c, seeds)
        mean_change = p2.mean() - p1.mean()
        variance_change = p2.var(ddof=1) - p1.var(ddof=1)
        np.testing.assert_allclose(mean_change, (p2-p1).mean(), atol=1e-10)
        for p in (p1, p2):
            np.testing.assert_allclose(p.var(ddof=1), ((p-p.mean())**2).sum()/(len(p)-1), rtol=1e-12)
        tm, tv = theory.loc[c, ['mean_shift', 'lambda_difference']]
        assert all(np.isfinite(v) and v != 0 for v in (tm, tv, mean_change, variance_change))
        moments.append(dict(class_idx=c, n_samples=len(seeds), mean_w1=p1.mean(), mean_w2=p2.mean(),
            variance_w1=p1.var(ddof=1), variance_w2=p2.var(ddof=1), variance_ratio=p2.var(ddof=1)/p1.var(ddof=1),
            empirical_mean_shift=mean_change, empirical_variance_change=variance_change,
            theory_mean_shift=tm, theory_lambda_difference=tv,
            mean_sign_changed=np.sign(tm)!=np.sign(mean_change), variance_sign_changed=np.sign(tv)!=np.sign(variance_change)))
        cache = R / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz'
        assert valid_cache(cache, c, WEIGHTS, .95)
        with np.load(cache) as d:
            a, w, b = [d[k][:2].astype(np.int64) for k in ('absolute_count','white_count','black_count')]
        for ris_type, pixels in [('one_color', np.where(one_color_dominant_mask(w,b,.05), a, 0)), ('all_ris', a)]:
            for source, mean, variance in [('theory', tm, tv), ('empirical', mean_change, variance_change)]:
                toward, opposite = np.sign(mean)*z > 0, np.sign(mean)*z < 0
                nt, no = int(toward.sum()), int(opposite.sum())
                st, so = int(pixels[1,toward].sum()), int(pixels[1,opposite].sum())
                direction_ok = st*no > so*nt
                directions.append(dict(class_idx=c, ris_type=ris_type, source=source, mean_shift=mean,
                    toward_coverage_pct=100*st/nt/4096, opposite_coverage_pct=100*so/no/4096,
                    n_toward=nt,n_opposite=no,correct=direction_ok))
                for cutoff in (2., 2.5, 3.):
                    left, right = z < -cutoff, z >= cutoff if cutoff == 3 else z > cutoff
                    masks = {'toward': right if mean > 0 else left, 'opposite': left if mean > 0 else right}
                    changes = {}
                    row = dict(class_idx=c, ris_type=ris_type, source=source, cutoff=cutoff,
                        mean_shift=mean, variance_change=variance, arrow='down' if variance < 0 else 'up', direction_correct=direction_ok)
                    for side, mask in masks.items():
                        n = int(mask.sum()); assert n > 0
                        before, after = int(pixels[0,mask].sum()), int(pixels[1,mask].sum())
                        changes[side] = after-before
                        row.update({f'n_{side}': n, f'{side}_w1_pct':100*before/n/4096,
                            f'{side}_w2_pct':100*after/n/4096, f'{side}_delta_pp':100*(after-before)/n/4096})
                    verdict = tail_verdict(changes['toward'], changes['opposite'], np.sign(variance))
                    row.update(zip(('toward_correct','opposite_correct','both_correct','exactly_one_correct',
                        'exception_down','exception_up','adjusted_correct'),verdict))
                    row['joint_strict'] = direction_ok and row['both_correct']
                    row['joint_adjusted'] = direction_ok and row['adjusted_correct']
                    row['exception_rescued'] = row['adjusted_correct'] and not row['both_correct']
                    row['joint_exception_only'] = direction_ok and row['exception_rescued']
                    tails.append(row)
        print(f'[verified] class {c:03d}', flush=True)
    m, d, t = pd.DataFrame(moments), pd.DataFrame(directions), pd.DataFrame(tails)
    assert len(m)==50 and len(d)==200 and len(t)==600
    assert not t.exception_up.any()
    # Reproduce all previously reported one-color w2 classwise verdicts.
    for folder, cuts, ris_type in [('one_color_direction_variance_accuracy_50classes',[2.,2.5],'one_color'),
                                  ('one_color_direction_variance_endpoints_50classes',[3.],'one_color'),
                                  ('all_ris_direction_variance_endpoints_50classes',[3.],'all_ris')]:
        old = pd.read_csv(R/folder/'variance_per_class.csv').query('weight == 2').set_index(['class_idx','cutoff']).sort_index()
        new = t[(t.source=='theory') & (t.ris_type==ris_type) & t.cutoff.isin(cuts)].set_index(['class_idx','cutoff']).sort_index()
        for col in ['direction_correct','both_correct','adjusted_correct','joint_strict','joint_adjusted']:
            np.testing.assert_array_equal(old[col], new[col])
    m.to_csv(OUT/'moments_per_class.csv',index=False)
    d.to_csv(OUT/'direction_per_class.csv',index=False)
    t.to_csv(OUT/'variance_per_class.csv',index=False)
    ds = d.groupby(['ris_type','source']).agg(n_classes=('class_idx','size'),correct=('correct','sum')).reset_index()
    ds['accuracy_pct']=2*ds.correct
    ds.to_csv(OUT/'direction_summary.csv',index=False)
    metrics=['direction_correct','both_correct','adjusted_correct','joint_strict','joint_adjusted','exception_rescued','joint_exception_only']
    summary=t.groupby(['ris_type','source','cutoff'])[metrics].sum().reset_index()
    summary['n_classes']=50
    summary.to_csv(OUT/'accuracy_summary.csv',index=False)
    comparison=t[t.source=='theory'].merge(t[t.source=='empirical'],on=['class_idx','ris_type','cutoff'],suffixes=('_theory','_empirical'),validate='one_to_one')
    transitions=[]
    for (kind,cutoff),g in comparison.groupby(['ris_type','cutoff']):
        for metric in metrics:
            before,after=g[metric+'_theory'],g[metric+'_empirical']
            transitions.append(dict(ris_type=kind,cutoff=cutoff,metric=metric,
                wrong_to_correct=int((~before & after).sum()),correct_to_wrong=int((before & ~after).sum()),
                both_correct=int((before & after).sum()),both_wrong=int((~before & ~after).sum())))
    pd.DataFrame(transitions).to_csv(OUT/'accuracy_transitions.csv',index=False)
    lines=['# 실제 생성 이미지의 평균·분산 변화로 RIS 정답률 재평가','',
        '50개 클래스, w1→w2, 각 weight당 클래스별 10,000개 이미지. 기존 u_c,1 및 initial-noise z축을 고정하고 예측 화살표의 부호만 바꿔 비교했다.','',
        '## 정의','',
        '- 실제 평균 이동: mean(u_c,1ᵀx_w2)−mean(u_c,1ᵀx_w1).',
        '- 실제 분산 변화: Var(u_c,1ᵀx_w2)−Var(u_c,1ᵀx_w1), 각 weight 평균을 따로 빼고 표본분산(ddof=1) 사용. 음수는 수축, 양수는 증폭.',
        '- 생성된 final.npy 원본 값을 사용하며 추가 clipping/양자화 없이 CHW로 펼쳐 같은 u_c,1에 투영한다. 고유벡터를 w2에 맞춰 다시 계산하지 않는다.',
        '- 모멘트는 RIS 여부와 관계없이 각 weight의 전체 10,000개 이미지에서 측정한다. 분산은 픽셀별 공간 분산이나 paired difference의 분산이 아니다.',
        '- 기존 예측: u_c,1ᵀ(μ_c−μ_uc), λ_c,1−λ_uc,1. 기존 eigenvalue는 각각 정렬한 값이고, 실제 분산은 동일 u_c,1 축에서의 w2−w1 비교다.',
        '- 단색 RIS는 max(B,W)>0 및 min(B,W)<0.05 max(B,W)일 때 A/4096, 나머지 이미지는 0. 전체 RIS는 필터 없이 A/4096. RGB 절댓값 saturation threshold=0.95.',
        '- 방향 정답: z=0 양쪽 중 예측 mean shift 방향에서 w2 평균 RIS 면적이 더 큼. empirical 평가에서는 실제 평균 이동 방향으로 toward/opposite를 재정의한다.',
        '- 분산 정답: 양쪽 tail의 w1→w2 RIS 면적 변화가 예측 분산 변화와 같은 부호. ∣z∣>2, >2.5는 각 tail 평균, endpoints는 z<−3 및 z≥3 평균.',
        '- 예외 조건은 이전 요청 그대로: 아래 화살표에서 틀린 tail이 mean shift 방향으로 증가하면 보정 정답. 위 화살표에서 틀린 tail이 반대 방향으로 증가한다는 조건은 논리적으로 발생하지 않아 추가 정답 0.',
        '- 방향+보정은 방향+양쪽 정답과 방향+한쪽 정답+예외의 합집합. 변화 0은 정답이 아니며 정답률 분모는 항상 50.', '',
        f'평균 이동 부호가 달라진 클래스: {int(m.mean_sign_changed.sum())}/50, 분산 변화 부호가 달라진 클래스: {int(m.variance_sign_changed.sum())}/50.',
        f'평균 부호 변경 class: {m.loc[m.mean_sign_changed,"class_idx"].tolist()}.',
        f'분산 부호 변경 class: {m.loc[m.variance_sign_changed,"class_idx"].tolist()}.', '',
        '## 정답률 비교', '', '| RIS | Tail | 예측 기준 | 방향 | 양쪽 tail | 보정 tail | 방향+양쪽 | 방향+보정 |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for kind in ['one_color','all_ris']:
        for cut in [2.5,2.,3.]:
            for src in ['theory','empirical']:
                row=summary[(summary.ris_type==kind)&(summary.cutoff==cut)&(summary.source==src)].iloc[0]
                vals=[f'{int(row[k])}/50 ({2*int(row[k])}%)' for k in metrics[:5]]
                lines.append('| '+('단색' if kind=='one_color' else '전체')+' | '+('끝 점' if cut==3 else f'∣z∣>{cut:g}')+' | '+('기존' if src=='theory' else '실제 이미지')+' | '+' | '.join(vals)+' |')
    lines += ['', '## 검증 및 해석', '',
        '- 기존 47개 클래스의 출력 projection 캐시를 재사용하고 각 class·weight에서 원본 이미지 19개씩 다시 투영하여 대조했다. 추가 3개 클래스는 전체 이미지를 투영했다. 후속 재실행에서도 캐시를 같은 방식으로 대조한다.',
        '- 기존 단색 >2, >2.5, 끝 점 및 전체 RIS 끝 점의 w2 클래스별 기본·보정·동시 판정이 이전 CSV와 모두 일치했다.',
        '- 실제 이미지 모멘트와 RIS를 동일 출력에서 측정했으므로 이 비교는 관측된 분포 변화와 RIS의 일치율이다. 생성 전 예측력 또는 인과적 설명력의 검증으로 해석하지 않는다.',
        '- [모멘트 및 부호 변경](moments_per_class.csv), [방향 판정](direction_per_class.csv), [tail 값 및 판정](variance_per_class.csv), [정답률 요약](accuracy_summary.csv), [오답→정답/정답→오답](accuracy_transitions.csv).',
        '- 재현: `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/evaluate_empirical_ris_accuracy.py`', '']
    (OUT/'REPORT_KO.md').write_text('\n'.join(lines))
    (OUT/'manifest.json').write_text(json.dumps(dict(classes=classes,weights=[1,2],n_samples_per_class=10000,
        projection='fixed signed u_c,1',variance_ddof=1,raw_outputs_no_clipping=True,cutoffs=[2,2.5,3],
        ris_types=['one_color','all_ris']),indent=2)+'\n')
    print(ds.to_string(index=False))
    print(summary.to_string(index=False))
    print(OUT/'REPORT_KO.md')


if __name__=='__main__':
    main()
