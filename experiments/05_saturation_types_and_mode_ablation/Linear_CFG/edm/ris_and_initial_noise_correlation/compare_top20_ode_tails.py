#!/usr/bin/env python3
"""Tail variance and top-decile magnitude from paired cached projections."""
import json
from pathlib import Path

from compare_top20_ode_variance import OUT as SOURCE, trimmed, write_csv
import matplotlib.pyplot as plt
import numpy as np

OUT = SOURCE / 'tails'


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    rows, counts = [], []
    for source in manifest['sources']:
        c = source['class_idx']
        with np.load(SOURCE/f'class_{c:03d}_projections.npz') as d:
            p, a = d['predicted_centered'], d['actual_centered']
            z = d['initial_centered']/source['sigma_max']
        assert p.shape == a.shape == z.shape == (source['n'], 20)
        assert np.isfinite(p).all() and np.isfinite(a).all()
        for k in range(20):
            pp, aa = p[:, k], a[:, k]
            tail = np.abs(z[:, k]) > 2
            n_top = int(np.ceil(len(aa)*.1))
            ia = np.argsort(np.abs(aa), kind='stable')[-n_top:]
            ip = np.argsort(np.abs(pp), kind='stable')[-n_top:]
            assert tail.sum() > 1
            groups = [('initial_abs_z_gt2', pp[tail], aa[tail]),
                      ('own_top10', pp[ip], aa[ia]),
                      ('actual_top10_paired', pp[ia], aa[ia]),
                      ('ode_top10_paired', pp[ip], aa[ip]),
                      ('initial_z_gt2', pp[z[:,k]>2], aa[z[:,k]>2]),
                      ('initial_z_lt_minus2', pp[z[:,k]<-2], aa[z[:,k]<-2])]
            counts.append(dict(class_idx=c, mode=k+1, n_tail=int(tail.sum()),
                n_positive=int((z[:,k]>2).sum()), n_negative=int((z[:,k]<-2).sum()),
                n_top=n_top, top10_overlap_fraction=len(np.intersect1d(ia,ip))/n_top))
            for name, pred, actual in groups:
                assert len(pred)>1 and len(actual)>1
                for metric, fn in [('variance', lambda v: v.var(ddof=1)),
                                   ('mean_abs', lambda v: np.abs(v).mean()),
                                   ('rms', lambda v: np.sqrt(np.mean(v*v)))]:
                    pv, av = fn(pred), fn(actual)
                    rows.append(dict(class_idx=c, mode=k+1, group=name, metric=metric,
                        n_pred=len(pred), n_actual=len(actual), predicted=pv, actual=av,
                        difference=av-pv, ratio=av/pv, percent_change=100*(av/pv-1)))
            for name, pv, av in [('magnitude_q90',np.quantile(abs(pp),.9),np.quantile(abs(aa),.9))]:
                rows.append(dict(class_idx=c,mode=k+1,group='full',metric=name,
                    n_pred=len(pp),n_actual=len(aa),predicted=pv,actual=av,
                    difference=av-pv,ratio=av/pv,percent_change=100*(av/pv-1)))
    write_csv(OUT/'per_class_tail_metrics.csv',rows)
    write_csv(OUT/'selection_counts.csv',counts)
    summary, memberships = [], []
    keys = sorted({(r['group'],r['metric']) for r in rows})
    for group, metric in keys:
        for mode in range(1,21):
            rr = [r for r in rows if (r['group'],r['metric'],r['mode'])==(group,metric,mode)]
            assert len(rr)==len(manifest['sources'])
            for statistic in ['predicted','actual','difference','ratio','percent_change']:
                values = np.array([r[statistic] for r in rr])
                stats, keep = trimmed(values)
                summary.append(dict(group=group,metric=metric,mode=mode,statistic=statistic,
                    **stats,untrimmed_mean=values.mean(),untrimmed_variance=values.var(ddof=1),
                    n_increased=sum(r['actual']>r['predicted'] for r in rr)))
                memberships.extend(dict(group=group,metric=metric,mode=mode,statistic=statistic,
                    class_idx=r['class_idx'],retained=int(keep[i])) for i,r in enumerate(rr))
    write_csv(OUT/'summary_trimmed.csv',summary)
    write_csv(OUT/'trim_membership.csv',memberships)
    def get(g,m,s='percent_change',field='mean'):
        return np.array([r[field] for r in summary if (r['group'],r['metric'],r['statistic'])==(g,m,s)])
    specs = [('initial_abs_z_gt2','variance','Initial |z| > 2: variance'),
             ('initial_abs_z_gt2','mean_abs','Initial |z| > 2: mean magnitude'),
             ('own_top10','mean_abs','Each output’s own top 10%: mean magnitude'),
             ('actual_top10_paired','mean_abs','Actual top 10%, same seeds: mean magnitude')]
    x = np.arange(1,21)
    fig, axes = plt.subplots(2,2,figsize=(14,9))
    for ax,(g,m,title) in zip(axes.flat,specs):
        v=get(g,m)
        ax.bar(x,v,color=np.where(v>0,'#d95319','#2878b5'))
        ax.errorbar(x,v,yerr=get(g,m,field='std'),fmt='none',ecolor='black',capsize=2)
        ax.axhline(0,color='black',lw=.8)
        ax.set(title=title,xlabel='Within-class eigenmode rank',ylabel='100 × (actual / ODE − 1) [%]',xticks=x)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Tail changes: actual w1 vs analytic Gaussian ODE | 60 classes\nClasswise percent changes: 10th–90th percentile trimmed mean ± between-class SD')
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(OUT/f'tail_changes.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,(g,m,title) in zip(axes,specs[:1]+specs[2:3]):
        for s,label,dx in [('predicted','Analytic ODE',-.12),('actual','Actual w1',.12)]:
            ax.errorbar(x+dx,get(g,m,s),yerr=get(g,m,s,'std'),fmt='o-',ms=4,capsize=2,label=label)
        ax.set(title=title,xlabel='Within-class eigenmode rank',yscale='log',xticks=x,
               ylabel='Variance' if m=='variance' else 'Mean absolute centered coordinate')
        ax.legend();ax.grid(axis='y',alpha=.2)
    fig.suptitle('Absolute tail metrics: central 80% class mean ± between-class SD')
    fig.tight_layout()
    fig.savefig(OUT/'tail_absolute_metrics.png',dpi=180);plt.close(fig)
    report=['# 극한 initial noise 및 최종 mode 상위 10% 분석','',
        '60개 클래스 × 10,000개 이미지의 기존 top-20 projection을 사용했다. 실제 w1과 같은 seed의 analytic Gaussian ODE 예측을 비교했다.','',
        '## 정의','',
        '- initial-noise 좌표 z = u_kᵀ(x_T−μ)/σ_T. |z|>2는 실제·예측에 동일한 샘플 마스크를 적용한다. 이는 최종 생성 mode 자체를 표준화한 z가 아니다.',
        '- 최종 magnitude = |u_kᵀ(x_final−μ)|. μ는 저장된 클래스 평균이며 각 분포의 표본평균으로 재중심화하지 않았다.',
        '- `own_top10`: 실제와 예측에서 각각 magnitude가 가장 큰 1,000개를 선택한다. 두 분포의 상위 10% 크기를 비교하므로 seed 집합은 다를 수 있다.',
        '- `actual_top10_paired`: 실제 생성 mode의 magnitude 상위 1,000개 seed를 고정하고, 그 seed의 ODE 예측과 비교한다. 실제 출력으로 선택하므로 선택 효과가 포함된다.',
        '- `ode_top10_paired`: ODE 상위 1,000개 seed를 고정한 역방향 비교도 CSV에 포함했다.',
        '- |z|>2 분산은 양쪽 꼬리를 합한 signed coordinate의 표본분산(ddof=1)이다. 꼬리 내부 폭만을 뜻하지 않으므로 +꼬리와 −꼬리 각각의 분산, mean magnitude, RMS도 CSV에 저장했다.',
        '- 클래스 내 선택 후에는 추가 절삭하지 않는다. 클래스별 지표·paired 변화율을 먼저 계산한 뒤 각 지표의 클래스 간 10–90 percentile로 평균·분산을 집계했다. 모든 집계에서 48개 클래스가 유지되는지 검증했다. error bar는 클래스 간 SD이며 신뢰구간이 아니다.',
        '- 실제와 예측의 절삭된 절대 평균은 서로 다른 클래스를 포함할 수 있다. 아래 변화율은 같은 클래스의 비율을 먼저 계산한 뒤 절삭한 평균이므로 절대 평균들의 비율과 다를 수 있다.','',
        '## 결과','', '![꼬리 변화율](tail_changes.png)','',
        '| Mode | initial 꼬리 분산 변화 % | initial 꼬리 magnitude 변화 % | 각자 상위 10% magnitude 변화 % | 실제 상위 10% 동일 seed magnitude 변화 % |',
        '|---:|---:|---:|---:|---:|']
    for k in range(20):
        report.append('| '+str(k+1)+' | '+' | '.join(f'{get(g,m)[k]:+.2f}' for g,m,_ in specs)+' |')
    report += ['', '![절대 통계](tail_absolute_metrics.png)','', '## 데이터와 검증','',
        f'|z|>2 선택 샘플 수는 클래스·mode별 {min(r["n_tail"] for r in counts)}–{max(r["n_tail"] for r in counts)}개다. 실제/ODE 상위 10% seed 교집합 비율의 전체 클래스·mode 평균은 {np.mean([r["top10_overlap_fraction"] for r in counts])*100:.2f}%다.', '',
        '원 분석의 동일 seed 재현과 저장된 eigenbasis를 사용하므로 기존 SVD 직교성 오차도 그대로 적용된다. projection shape·유한성, 선택 수, 클래스 수 및 절삭 후 집계 수를 검증했다.','',
        '`per_class_tail_metrics.csv`: 클래스별 예측·실제·차이·비율. `summary_trimmed.csv`: 클래스 간 평균·분산·SD 및 절삭 전 통계. `selection_counts.csv`: 꼬리 표본 수·상위 10% 겹침. `trim_membership.csv`: 포함 클래스.','',
        '재현: `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/compare_top20_ode_tails.py`']
    assert all(r['n']==48 for r in summary)
    (OUT/'REPORT_KO.md').write_text('\n'.join(report)+'\n')
    print(OUT)
    for k in [0,1,2,9,19]:
        print(k+1,[(g,m,round(get(g,m)[k],3)) for g,m,_ in specs])


if __name__=='__main__':
    main()
