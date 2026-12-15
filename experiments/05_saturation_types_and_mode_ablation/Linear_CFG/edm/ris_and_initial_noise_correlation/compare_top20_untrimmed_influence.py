#!/usr/bin/env python3
"""Untrimmed class means and exact leave-one-class-out influence."""
import csv
from compare_top20_ode_variance import OUT as ROOT, write_csv
import matplotlib.pyplot as plt
import numpy as np

OUT = ROOT/'untrimmed_influence'


def main():
    OUT.mkdir(exist_ok=True)
    full = list(csv.DictReader((ROOT/'per_class_mode.csv').open()))
    tails = list(csv.DictReader((ROOT/'tails/per_class_tail_metrics.csv').open()))
    tails = [r for r in tails if r['group']=='initial_abs_z_gt2' and r['metric']=='mean_abs']
    summary, influences = [], []
    definitions = [('full_variance',full,'predicted_variance','actual_variance'),
                   ('initial_tail_mean_abs',tails,'predicted','actual')]
    for metric, rows, pk, ak in definitions:
        for mode in range(1,21):
            rr = sorted([r for r in rows if int(r['mode'])==mode],key=lambda r:int(r['class_idx']))
            classes = np.array([int(r['class_idx']) for r in rr])
            assert len(rr)==60 and len(set(classes))==60
            pred, actual, change = [np.array([float(r[key]) for r in rr]) for key in [pk,ak,'percent_change']]
            np.testing.assert_allclose(change,100*(actual/pred-1),atol=1e-12)
            for statistic, values in [('percent_change',change),('predicted',pred),('actual',actual)]:
                mean=values.mean()
                loo=(values.sum()-values)/(len(values)-1)
                delta=loo-mean
                relative=100*np.abs(delta)/abs(mean) if mean!=0 else np.full(len(values),np.nan)
                # Verify exact leave-one-out formula independently.
                np.testing.assert_allclose(loo,[np.delete(values,i).mean() for i in range(len(values))],atol=1e-12)
                worst=int(np.argmax(np.abs(delta)))
                summary.append(dict(metric=metric,mode=mode,statistic=statistic,n=60,
                    mean=mean,variance=values.var(ddof=1),std=values.std(ddof=1),
                    max_abs_loo_shift=abs(delta[worst]),max_relative_loo_shift_pct=relative[worst],
                    most_influential_class=classes[worst],mean_without_that_class=loo[worst],
                    n_ge5=int((relative>=5).sum()),n_ge10=int((relative>=10).sum()),
                    classes_ge5=','.join(map(str,classes[relative>=5])),
                    classes_ge10=','.join(map(str,classes[relative>=10])),
                    n_sign_flips=int((mean*loo<0).sum())))
                for i,c in enumerate(classes):
                    influences.append(dict(metric=metric,mode=mode,statistic=statistic,class_idx=c,
                        class_value=values[i],all_class_mean=mean,mean_without_class=loo[i],
                        signed_mean_shift=delta[i],relative_abs_mean_shift_pct=relative[i],
                        ge5=int(relative[i]>=5),ge10=int(relative[i]>=10),sign_flip=int(mean*loo[i]<0)))
    write_csv(OUT/'summary_all_classes.csv',summary)
    write_csv(OUT/'leave_one_class_out.csv',influences)
    def select(metric,stat='percent_change'):
        return [r for r in summary if r['metric']==metric and r['statistic']==stat]
    fig,axes=plt.subplots(1,2,figsize=(15,5.5))
    x=np.arange(1,21)
    for ax,(metric,title) in zip(axes,[('full_variance','Full-sample variance change'),('initial_tail_mean_abs','Initial |z| > 2: mean magnitude change')]):
        ss=select(metric); y=np.array([r['mean'] for r in ss])
        ax.bar(x,y,color=np.where(y>=0,'#d95319','#2878b5'))
        ax.errorbar(x,y,yerr=[r['std'] for r in ss],fmt='none',ecolor='black',capsize=2,label='Between-class SD')
        ax.axhline(0,color='black',lw=.8)
        ax.set(title=title,xlabel='Within-class eigenmode rank',ylabel='100 × (actual / ODE − 1) [%]',xticks=x)
        ax.grid(axis='y',alpha=.2);ax.legend()
    fig.suptitle('All 60 classes, equal weights, no percentile trimming\nMean of paired classwise percent changes ± between-class SD')
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(OUT/f'all_class_changes.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(15,5.5))
    for ax,(metric,title) in zip(axes,[('full_variance','Full-sample variance change'),('initial_tail_mean_abs','Initial |z| > 2: mean magnitude change')]):
        ss=select(metric)
        ax.plot(x,[r['mean'] for r in ss],'o-',label='All-class mean')
        lows,highs=[],[]
        for mode in x:
            vv=[r['mean_without_class'] for r in influences if r['metric']==metric and r['statistic']=='percent_change' and r['mode']==mode]
            lows.append(min(vv));highs.append(max(vv))
        ax.fill_between(x,lows,highs,alpha=.3,label='Range after removing any one class')
        ax.axhline(0,color='black',lw=.8)
        ax.set(title=title,xlabel='Within-class eigenmode rank',ylabel='Mean percent change [%]',xticks=x)
        ax.grid(axis='y',alpha=.2);ax.legend()
    fig.suptitle('Sensitivity of the untrimmed mean to one class')
    fig.tight_layout();fig.savefig(OUT/'leave_one_out_ranges.png',dpi=180);plt.close(fig)
    report=['# 전체 클래스 평균과 단일 클래스 영향','',
        '60개 클래스 전체를 동일 가중치로 집계했다. percentile 절삭이나 클래스 제외는 하지 않았다.','',
        '변화율은 클래스별 100×(실제/ODE−1)을 계산한 뒤 평균했다. 전체 분산은 클래스 내 모든 10,000개 이미지의 표본분산이고, 꼬리 magnitude는 초기 z=uᵀ(x_T−μ)/σ_T에서 |z|>2인 동일 seed의 |uᵀ(x_final−μ)| 평균이다. 클래스별 꼬리 샘플 수로 가중하지 않는다.','',
        '단일 클래스 영향은 해당 클래스를 제외한 59개 평균과 전체 60개 평균의 차이로 정의했다. 상대 영향=100×|제외 후 평균−전체 평균|/|전체 평균|. 평균 변화율에 대한 절대 영향의 단위는 %p다. 상대 영향 5%와 5%p는 다르며, 전체 평균이 0에 가까우면 작은 절대 영향도 큰 상대 영향이 된다.','',
        '![전체 결과](all_class_changes.png)','',
        '![클래스 하나 제외 시 평균 범위](leave_one_out_ranges.png)','']
    for metric,title in [('full_variance','전체 분산 변화'),('initial_tail_mean_abs','|z|>2 평균 magnitude 변화')]:
        ss=select(metric)
        report += [f'## {title}','',
            '| Mode | 전체 평균 (%) | 클래스 간 SD (%p) | 최대 영향 class | 제외 후 평균 (%) | 절대 영향 (%p) | 상대 영향 (%) | ≥5% 클래스 수 | ≥10% 클래스 수 |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in ss:
            report.append(f'| {r["mode"]} | {r["mean"]:+.3f} | {r["std"]:.3f} | {r["most_influential_class"]} | {r["mean_without_that_class"]:+.3f} | {r["max_abs_loo_shift"]:.3f} | {r["max_relative_loo_shift_pct"]:.2f} | {r["n_ge5"]} | {r["n_ge10"]} |')
        report += ['', '5%/10% 기준을 넘는 클래스 목록:', '', '| Mode | ≥5% | ≥10% |','|---:|---|---|']
        for r in ss:
            if r['n_ge5']:
                report.append(f'| {r["mode"]} | {r["classes_ge5"]} | {r["classes_ge10"] or "없음"} |')
        flips=[r['mode'] for r in ss if r['n_sign_flips']]
        report += ['',f'한 클래스를 제외할 때 평균 부호가 바뀌는 mode: {flips or "없음"}.','']
    report += ['## 변화율 대신 실제·예측 절대량 평균에 대한 영향','',
        '변화율 평균이 0에 가까울 때의 상대 영향과 구분하기 위해, 실제·ODE 각각의 분산 또는 magnitude 자체의 클래스 평균도 검사했다.','',
        '| 지표 | 평균 대상 | 전체 mode 최대 단일 클래스 상대 영향 (%) | Mode | Class |', '|---|---|---:|---:|---:|']
    for metric,_,_,_ in definitions:
        for stat in ['predicted','actual']:
            r=max(select(metric,stat),key=lambda r:r['max_relative_loo_shift_pct'])
            report.append(f'| {metric} | {stat} | {r["max_relative_loo_shift_pct"]:.3f} | {r["mode"]} | {r["most_influential_class"]} |')
    report += ['', '## 파일 및 검증','',
        '`summary_all_classes.csv`에 전체 평균·분산·SD와 영향 요약, `leave_one_class_out.csv`에 모든 클래스의 제거 전후 평균과 기준 판정을 저장했다. 기존 클래스별 통계를 사용하며, 60개 고유 클래스, 변화율 공식, 모든 leave-one-out 평균을 직접 제외 계산과 대조했다. 원 분석의 저장 eigenbasis 수치 오차는 동일하게 적용된다.','',
        '재현: `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/compare_top20_untrimmed_influence.py`']
    (OUT/'REPORT_KO.md').write_text('\n'.join(report)+'\n')
    for metric,_,_,_ in definitions:
        for r in select(metric):
            print(metric,r['mode'],round(r['mean'],3),r['most_influential_class'],round(r['max_abs_loo_shift'],3),round(r['max_relative_loo_shift_pct'],2),r['n_ge5'],r['n_ge10'],r['n_sign_flips'])


if __name__=='__main__':
    main()
