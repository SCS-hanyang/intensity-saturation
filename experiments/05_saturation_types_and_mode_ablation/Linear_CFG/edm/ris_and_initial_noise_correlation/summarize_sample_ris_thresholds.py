#!/usr/bin/env python3
"""Accuracy versus minimum RIS area change, with the original 5% color rule."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cfg_weight_signed_ris_balance import one_color_dominant_mask, valid_cache, WEIGHTS

R=Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/summarize_sample_ris_thresholds.py').parent/'results'
OUT=R/'sample_ris_mode_changes_thresholds'


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-ris',action='store_true',help='Remove the one-color selection filter.')
    args=parser.parse_args()
    if args.all_ris:
        OUT=R/'sample_ris_mode_changes_thresholds_all_ris'
    OUT.mkdir(exist_ok=True)
    classes=json.loads((R/'sample_ris_mode_changes/manifest.json').read_text())['available_classes']
    assert len(classes)==50
    rows=[]; selected10=[]
    for c in classes:
        cache=R/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz'
        assert valid_cache(cache,c,WEIGHTS,.95)
        with np.load(cache) as d:
            a,w,b=[d[k][:2].astype(np.int64) for k in ('absolute_count','white_count','black_count')]
        path=R/'empirical_cfg_arrows/projections'/f'class_{c:03d}.npz'
        if not path.exists():path=R/'empirical_ris_accuracy_50classes/projections'/f'class_{c:03d}.npz'
        with np.load(path) as d:
            seeds=d['seeds'];p1=d['w1'];p2=d['w2']
            if p1.ndim==2:p1,p2=p1[:,0],p2[:,0]
        np.testing.assert_array_equal(seeds,np.arange(10000))
        assert a.shape==(2,len(p1)) and p1.shape==p2.shape
        eligible=one_color_dominant_mask(w,b,.05).any(axis=0)
        if args.all_ris:
            eligible=np.ones(len(seeds),dtype=bool)
        delta=a[1]-a[0];dm=abs(p2)-abs(p1)
        assert np.isfinite(dm).all()
        for threshold,min_pixels in [(0.1,5),(5.,205),(10.,410),(20.,820)]:
            mask=eligible&(abs(delta)>=min_pixels)
            np.testing.assert_array_equal(mask,eligible&(100*abs(delta)/4096>=threshold))
            for group,part in [('all',mask),('increase',mask&(delta>0)),('decrease',mask&(delta<0))]:
                n=int(part.sum());correct=int(((delta*dm>0)&part).sum());ties=int(((dm==0)&part).sum())
                rows.append(dict(class_idx=c,threshold_pp=threshold,min_pixels=min_pixels,group=group,
                    n=n,correct=correct,incorrect=n-correct,ties=ties))
            if threshold==10:
                selected10.extend((c,int(seed),float(change),bool(ok)) for seed,change,ok in zip(seeds[mask],dm[mask],(delta*dm>0)[mask]))
    prior=pd.read_csv(R/'sample_ris_mode_changes/selected_samples.csv').set_index(['class_idx','seed']).sort_index()
    current=pd.DataFrame(selected10,columns=['class_idx','seed','delta_magnitude','correct']).set_index(['class_idx','seed']).sort_index()
    if args.all_ris:
        # The former one-color sample set must be a subset with identical verdicts.
        check=current.loc[prior.index]
    else:
        pd.testing.assert_index_equal(prior.index,current.index)
        check=current
    np.testing.assert_allclose(prior.delta_magnitude,check.delta_magnitude,rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(prior.correct,check.correct)
    per_class=pd.DataFrame(rows)
    per_class.to_csv(OUT/'per_class.csv',index=False)
    summary=per_class.groupby(['threshold_pp','group'])[['n','correct','incorrect','ties']].sum().reset_index()
    summary['accuracy_pct']=100*summary.correct/summary.n
    summary.to_csv(OUT/'summary.csv',index=False)
    lines=['# RIS 면적 변화 threshold별 정답률','',
        '50개 클래스, w1→w2. w1 또는 w2에서 max(B,W)>0 및 min(B,W)<0.05 max(B,W)인 샘플을 선택한다. A는 모든 RGB 절댓값 >0.95인 픽셀 수. 실제 ΔRIS=100(A_w2−A_w1)/4096이며 비단색 이미지의 면적을 0으로 바꾸지 않는다.', '',
        'magnitude=|u_c,1ᵀx|, Δmagnitude=|u_c,1ᵀx_w2|−|u_c,1ᵀx_w1|. 정답은 ΔRIS·Δmagnitude>0, 동률은 오답에 포함. 모든 수치는 클래스별 비율 평균이 아닌 샘플별 정답률이다.', '',
        '| 최소 절대 면적 변화 | 샘플 | 정답 | 오답 | 정답률 | 증가 정답률 | 감소 정답률 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for threshold in (0.1,5.,10.,20.):
        g=summary[summary.threshold_pp==threshold].set_index('group');v=g.loc['all']
        lines.append(f'| {threshold:g} pp | {int(v.n):,} | {int(v.correct):,} | {int(v.incorrect):,} | {v.accuracy_pct:.2f}% | {g.loc["increase","accuracy_pct"]:.2f}% | {g.loc["decrease","accuracy_pct"]:.2f}% |')
    lines+=['','각 threshold는 누적 조건(|ΔRIS|≥threshold)이며 서로 배타적인 구간이 아니다. 64×64 픽셀에서 0.1/5/10/20 pp 기준은 각각 최소 5/205/410/820픽셀 변화에 해당한다.', '',
        '10 pp 샘플 집합·magnitude 변화·정답 판정이 기존 selected_samples.csv와 일치하는지 검증했다.', '',
        '[요약 CSV](summary.csv), [클래스별 CSV](per_class.csv)', '',
        '재현: `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/summarize_sample_ris_thresholds.py`','']
    report='\n'.join(lines)
    if args.all_ris:
        report=report.replace('w1 또는 w2에서 max(B,W)>0 및 min(B,W)<0.05 max(B,W)인 샘플을 선택한다.', '단색 조건 없이 전체 500,000쌍을 대상으로 면적 변화 threshold만 적용한다.')
        report=report.replace('# RIS 면적', '# 전체 RIS (단색 필터 없음): 면적')
        report=report.replace('10 pp 샘플 집합·magnitude 변화·정답 판정이 기존 selected_samples.csv와 일치하는지 검증했다.', '기존 단색 10 pp 샘플이 전체 RIS 10 pp 집합의 부분집합이며 magnitude 변화·정답 판정이 동일함을 검증했다.')
        report=report.replace('summarize_sample_ris_thresholds.py`','summarize_sample_ris_thresholds.py --all-ris`')
        baseline=pd.read_csv(R/'sample_ris_mode_changes_thresholds/summary.csv')
        comparison=baseline.merge(summary,on=['threshold_pp','group'],suffixes=('_one_color','_all_ris'),validate='one_to_one')
        comparison['accuracy_change_pp']=comparison.accuracy_pct_all_ris-comparison.accuracy_pct_one_color
        comparison.to_csv(OUT/'comparison_to_one_color.csv',index=False)
    (OUT/'REPORT_KO.md').write_text(report)
    print(summary.to_string(index=False))


if __name__=='__main__':main()
