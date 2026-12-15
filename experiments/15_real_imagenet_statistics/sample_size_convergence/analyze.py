"""Aggregate class-first, preserving repeated-subsample and class variability."""
import csv
import html
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run import ROOT, CLASSES, SIZES, save


def write_csv(name,rows):
    with (ROOT/'tables'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def stats(a):
    a=np.asarray(a)
    return dict(mean=float(a.mean()),median=float(np.median(a)),p10=float(np.quantile(a,.1)),
                p90=float(np.quantile(a,.9)),min=float(a.min()),max=float(a.max()))


def main():
    raw=[];refs=[];completes=[]
    for c in CLASSES:
        p=ROOT/'results'/f'class_{c:03d}'
        completes.append(json.loads((p/'complete.json').read_text()))
        raw.extend(json.loads((p/'measurements.json').read_text()))
        refs.append(json.loads((p/'reference.json').read_text()))
    write_csv('all_measurements.csv',raw)
    keys=[k for k in raw[0] if k not in ('class_id','panel','rep','permutation_seed','n','target')]
    byclass=[];summary=[]
    for panel in ['archive','heldout']:
        for target in ['generated','real']:
            for n in SIZES:
                subset=[]
                for c in CLASSES:
                    rr=[r for r in raw if (r['class_id'],r['panel'],r['target'],r['n'])==(c,panel,target,n)]
                    row=dict(class_id=c,panel=panel,target=target,n=n,repeats=len(rr))
                    row.update({k:float(np.mean([r[k] for r in rr])) for k in keys})
                    row['mean_fixed_signed_rel_rms']=float(np.sqrt(np.mean([r['mean_fixed_signed_rel']**2 for r in rr])))
                    subset.append(row);byclass.append(row)
                ss=dict(panel=panel,target=target,n=n)
                for k in keys+['mean_fixed_signed_rel_rms']:
                    ss.update({k+'_'+a:b for a,b in stats([r[k] for r in subset]).items()})
                for t in [.90,.95,.99]:
                    ss[f'classes_overlap_ge_{t}']=sum(r['overlap']>=t for r in subset)
                    ss[f'classes_all5_cosine_ge_{t}']=sum(r['cosine_min']>=t for r in subset)
                for t in [.05,.1,.2]:
                    ss[f'classes_mean_fixed_le_{t}']=sum(r['mean_fixed_signed_rel']<=t for r in subset)
                    ss[f'classes_mean_own_le_{t}']=sum(r['mean_own_magnitude_rel']<=t for r in subset)
                    ss[f'classes_joint_overlap095_mean_le_{t}']=sum(r['overlap']>=.95 and r['mean_fixed_signed_rel']<=t for r in subset)
                summary.append(ss)
    write_csv('per_class.csv',byclass)
    write_csv('summary.csv',summary)
    rankrows=[]
    for panel in ['archive','heldout']:
        for target in ['generated','real']:
            for n in SIZES:
                rr=[r for r in raw if (r['panel'],r['target'],r['n'])==(panel,target,n)]
                for rank in range(1,6):
                    # Each class contributes equally; repeated subsets first averaged.
                    a=np.array([r[f'mean_ref_{rank}'] for r in rr])
                    b=np.array([r[f'mean_fixed_{rank}'] for r in rr])
                    own=np.array([r[f'mean_own_magnitude_{rank}'] for r in rr])
                    fixed=[];estimated=[]
                    for c in CLASSES:
                        ix=np.array([r['class_id']==c for r in rr])
                        fixed.append(float(np.mean(np.abs(np.abs(b[ix])-np.abs(a[ix]))/np.maximum(np.abs(a[ix]),1e-12))))
                        estimated.append(float(np.mean(np.abs(own[ix]-np.abs(a[ix]))/np.maximum(np.abs(a[ix]),1e-12))))
                    rankrows.append(dict(panel=panel,target=target,n=n,rank=rank,
                        cosine_mean=float(np.mean([r[f'cosine_{rank}'] for r in rr])),
                        fixed_magnitude_relative_error_class_median=float(np.median(fixed)),
                        fixed_magnitude_relative_error_class_p90=float(np.quantile(fixed,.9)),
                        own_magnitude_relative_error_class_median=float(np.median(estimated)),
                        own_magnitude_relative_error_class_p90=float(np.quantile(estimated,.9)),
                        fixed_magnitude_absolute_error_mean=float(np.mean(np.abs(np.abs(b)-np.abs(a)))),
                        mean_abs_reference_coefficient=float(np.mean(np.abs(a)))))
    write_csv('per_rank_summary.csv',rankrows)
    base=[dict(class_id=r['class_id'],n_real=r['n_real'],**r['generated_vs_real']) for r in refs]
    write_csv('reference_50000_vs_real.csv',base)
    theory_rows=[]
    for r in refs:
        for source,t in r['theory'].items():
            row=dict(class_id=r['class_id'],source=source)
            for k,v in t.items():
                if isinstance(v,list):row.update({f'{k}_{i+1}':x for i,x in enumerate(v)})
                else:row[k]=v
            theory_rows.append(row)
    write_csv('gaussian_plug_in.csv',theory_rows)
    theory_summary={}
    for s in ['generated','real']:
        theory_summary[s]={k:stats([r[k] for r in theory_rows if r['source']==s])
                            for k in theory_rows[0] if k not in ['source','class_id']}
    baseline={k:stats([r[k] for r in base]) for k in base[0] if k not in ['class_id','n_real']}
    # First tested N for which the criterion remains met at every larger tested N.
    thresholds=[]
    criteria=[('overlap_095','overlap_mean',.95,True),('overlap_099','overlap_mean',.99,True),
              ('mean_cosine_095','cosine_mean_mean',.95,True),
              ('mean_cosine_099','cosine_mean_mean',.99,True),
              ('worst_rank_cosine_095','cosine_min_mean',.95,True),
              ('fixed_mean_error_10pct','mean_fixed_signed_rel_mean',.1,False),
              ('fixed_mean_error_5pct','mean_fixed_signed_rel_mean',.05,False),
              ('own_mean_magnitude_error_10pct','mean_own_magnitude_rel_mean',.1,False),
              ('own_mean_magnitude_error_5pct','mean_own_magnitude_rel_mean',.05,False),
              ('45classes_overlap095','classes_overlap_ge_0.95',45,True),
              ('45classes_joint_overlap095_mean10pct','classes_joint_overlap095_mean_le_0.1',45,True)]
    for panel in ['archive','heldout']:
        for target in ['generated','real']:
            ss=[r for r in summary if (r['panel'],r['target'])==(panel,target)]
            for label,key,t,up in criteria:
                passes=[r[key]>=t if up else r[key]<=t for r in ss]
                n=next((r['n'] for i,r in enumerate(ss) if all(passes[i:])),None)
                thresholds.append(dict(panel=panel,target=target,criterion=label,first_sustained_tested_n=n))
    write_csv('thresholds.csv',thresholds)
    validation=dict(classes=len(CLASSES),fits=len(raw)//2,
        cpu64_checks=sum(len(r['checks']) for r in completes),
        cpu64_cosine_min=min(x['cpu64_cosine_min'] for r in completes for x in r['checks']),
        cpu64_eigenvalue_relative_error_max=max(x['cpu64_eigenvalue_relative_error_max'] for r in completes for x in r['checks']),
        eigen_residual_max=max(r['eigen_residual_max'] for r in completes),
        input_images=2*10000*len(CLASSES),
        note='Repeated subsets overlap. Class p10-p90 bands are descriptive, not confidence intervals. Full 10000-image estimates occur once per panel/class.')
    bias=json.loads((ROOT/'mean_bias_theory.json').read_text())
    bias_summary=dict(relative_bias_floor=stats([r['relative_bias_floor'] for r in bias['classes']]),
        classes_bias_floor_le_10pct=sum(r['relative_bias_floor']<=.1 for r in bias['classes']),
        classes_bias_floor_le_5pct=sum(r['relative_bias_floor']<=.05 for r in bias['classes']))
    save(ROOT/'summary.json',dict(summary=summary,baseline_50000=baseline,
                                  generated_to_real_mean_bias=bias_summary,
                                  theory=theory_summary,thresholds=thresholds,validation=validation))
    save(ROOT/'validation.json',validation)
    plt.rcParams.update({'font.size':10})
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    specs=[('overlap','Top-5 subspace overlap'),('cosine_mean','Mean same-rank |cosine|'),
           ('mean_fixed_signed_rel','Mean coefficient relative error (fixed basis)'),
           ('mean_own_magnitude_rel','Mean magnitude relative error (estimated basis)')]
    colors={'generated':'#1263b3','real':'#d15b1c'}
    for ax,(key,label) in zip(axs.flat,specs):
        for target in ['generated','real']:
            for panel in ['archive','heldout']:
                rr=[r for r in summary if (r['panel'],r['target'])==(panel,target)]
                ys=[r[key+'_mean'] for r in rr]
                ax.plot(SIZES,ys,color=colors[target],linestyle='-' if panel=='heldout' else '--',marker='o',ms=3,
                        label=f'{target} reference / {panel}')
                if panel=='heldout':ax.fill_between(SIZES,[r[key+'_p10'] for r in rr],[r[key+'_p90'] for r in rr],color=colors[target],alpha=.10)
        ax.set_xscale('log');ax.set_xlabel('Generated images per class');ax.set_ylabel(label)
        ax.grid(alpha=.2)
        if 'rel' in key:ax.axhline(.1,color='gray',ls=':',lw=1)
        else:ax.axhline(.95,color='gray',ls=':',lw=1)
        ax.axhline(baseline[key]['mean'],color=colors['real'],ls=':',lw=1)
    axs[0,0].legend(fontsize=8)
    fig.suptitle('50 classes; 5 nested random subsets per size; independent heldout panel\nShading: class 10–90 percentiles; dotted orange: archived 50k generated vs real')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(ROOT/'figures'/f'convergence.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,target in zip(axs,['generated','real']):
        rr=[r for r in summary if (r['panel'],r['target'])==('heldout',target)]
        for i in range(1,6):ax.plot(SIZES,[r[f'cosine_{i}_mean'] for r in rr],marker='o',ms=3,label=f'PC{i}')
        ax.set_xscale('log');ax.set_xlabel('Generated images per class');ax.set_ylabel('Mean same-rank |cosine|')
        ax.set_title(f'Reference: {target}');ax.grid(alpha=.2);ax.legend();ax.axhline(.95,color='gray',ls=':')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(ROOT/'figures'/f'per_rank.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    lookup={(r['panel'],r['target'],r['n']):r for r in summary}
    a5=lookup['archive','generated',5000];a10=lookup['archive','generated',10000]
    r10=lookup['archive','real',10000];h10=lookup['heldout','real',10000]
    lines=['이미지 수에 따른 top-5 PCA 및 평균 투영 수렴 실험','',
      '핵심 결과 (50개 클래스 동일 가중 평균; 각 클래스의 모든 5방향에 대한 보장이 아님)',
      f"요청한 Covariance_ImageNetGenerated 원본에서 클래스당 5,000장: top-5 overlap={a5['overlap_mean']:.4f}, 평균 same-rank cosine={a5['cosine_mean_mean']:.4f}.",
      f"이때 기준 방향을 고정한 평균 크기 상대오차={100*a5['mean_fixed_magnitude_rel_mean']:.2f}%, 방향까지 추정한 평균 크기 상대오차={100*a5['mean_own_magnitude_rel_mean']:.2f}%.",
      f"10,000장에서 생성 기준 PC1..5 cosine={', '.join(format(a10[f'cosine_{i}_mean'],'.4f') for i in range(1,6))}. 부분공간 수렴이 개별 5개 방향 모두의 수렴을 뜻하지 않는다.",
      f"실제 ImageNet 기준 10,000장: overlap={r10['overlap_mean']:.4f}, 고정 기준 방향의 평균 크기 오차={100*r10['mean_fixed_magnitude_rel_mean']:.2f}%.",
      f"독립 seed 패널에서도 실제 기준 평균 크기 오차={100*h10['mean_fixed_magnitude_rel_mean']:.2f}%. 저장 50k 생성 기준과 실제 기준 사이 오차도 {100*baseline['mean_fixed_magnitude_rel']['mean']:.2f}%.",
      '따라서 생성 통계 자체의 근사에는 수천 장이 유용하지만, 생성 표본을 늘리는 것만으로 실제 ImageNet의 평균 투영을 정밀하게 대체한다는 결론은 지지되지 않는다.',
      '',
      '범위: 기존 Appendix B.6의 50개 클래스. 모든 n은 클래스당 이미지 수이다.',
      'archive: /path/to/outputs/Covariance_ImageNetGenerated/class_*/cfg_samples/cfg/w1/final.npy, seed 0–9999.',
      'heldout: est_eval_independence/results/class_*/final.npy, seed 50000–59999.',
      '두 패널은 별도 분석한다. archive는 50,000장 기준 통계의 calibration seed와 겹친다.',
      'heldout은 calibration seed 0–49999와 독립이므로 필요 이미지 수의 주된 판단에는 heldout을 사용한다.',
      '실제 ImageNet 기준은 클래스당 전체 training 이미지의 경험적 통계이며 무한 모집단의 참값은 아니다.',
      '64×64 RGB, CHW, d=12288. 생성 이미지는 raw float16 출력이며 clip/uint8 변환하지 않았다.',
      '공분산은 표본 자체 평균을 제거하고 분모 n으로 계산했다. 이미지 새 생성이나 모델 호출은 없다.',
      '', '지표',
      'subspace overlap = ||U_ref^T U_hat||_F²/5 = principal cosine²의 평균. 1이면 같은 부분공간.',
      'same-rank cosine = |u_ref,i^T u_hat,i|. 부호 불변이며 순위 교환은 그대로 반영한다.',
      'matched cosine은 top-5 안에서 Hungarian 일대일 매칭. 부분공간 일치와 개별 방향 일치는 다르다.',
      'fixed mean signed relative error = ||U_ref^T(mu_hat-mu_ref)||₂ / ||U_ref^T mu_ref||₂.',
      'fixed mean magnitude relative error = || |U_ref^T mu_hat| - |U_ref^T mu_ref| ||₂ / ||U_ref^T mu_ref||₂.',
      'own mean magnitude relative error = || |U_hat^T mu_hat| - |U_ref^T mu_ref| ||₂ / ||U_ref^T mu_ref||₂.',
      'own은 고유벡터 추정/순위 변화까지 포함한다. matched 버전도 CSV에 제공한다.',
      '평균 계수가 0에 가까운 방향에서는 개별 상대오차가 불안정하므로 주 결과는 top-5 계수 벡터의 상대 L2 오차다.',
      'CSV에는 모든 방향의 기준/측정 계수와 방향별 표준편차로 정규화한 오차도 있다.',
      '', '반복과 집계',
      '각 클래스/패널에서 5개의 독립 permutation을 만들고 각 n에는 앞 n장을 사용했다(비복원, nested subsets).',
      '같은 클래스의 반복은 평균한 뒤 50개 클래스를 동일 가중치로 평균했다. n=10000은 한 번만 계산했다.',
      '반복 간 sample은 겹치므로 독립 실험 5회나 신뢰구간으로 해석하지 않는다.',
      'p10/p90는 반복 평균 이후의 클래스 간 분포다. 95% confidence 또는 모든 클래스 보장이 아니다.',
      'thresholds.csv는 해당 조건을 그 n과 모든 더 큰 측정 n에서 만족하는 최초 grid n이다. 최소 필요 n의 정밀 추정은 아니다.',
      '', '요청 폴더 archive 측정 (클래스 평균)',
      'target n overlap cosine(mean) fixed-mean-magnitude-error own-mean-magnitude-error']
    for r in summary:
        if r['panel']=='archive':lines.append(f"{r['target']:9} {r['n']:5d} {r['overlap_mean']:.6f} {r['cosine_mean_mean']:.6f} {r['mean_fixed_magnitude_rel_mean']:.6f} {r['mean_own_magnitude_rel_mean']:.6f}")
    lines+=['', '독립 heldout 측정 (클래스 평균)',
      'target n overlap cosine(mean) cosine(worst) fixed-mean-error own-mean-magnitude-error classes(overlap>=.95)']
    for r in summary:
        if r['panel']=='heldout':lines.append(f"{r['target']:9} {r['n']:5d} {r['overlap_mean']:.6f} {r['cosine_mean_mean']:.6f} {r['cosine_min_mean']:.6f} {r['mean_fixed_signed_rel_mean']:.6f} {r['mean_own_magnitude_rel_mean']:.6f} {r['classes_overlap_ge_0.95']}/50")
    lines+=['','50,000장 생성 통계 vs 실제 ImageNet (기존 저장 통계 비교)']
    for k in ['overlap','cosine_mean','cosine_min','mean_fixed_signed_rel','mean_own_magnitude_rel']:
        lines.append(k+': '+json.dumps(baseline[k],ensure_ascii=False))
    lines+=['','지속 달성한 첫 측정 n (독립 heldout)']
    for r in thresholds:
        if r['panel']=='heldout':lines.append(f"{r['target']} {r['criterion']}: {r['first_sustained_tested_n'] or '10,000장 이내 미달'}")
    lines+=['','평균·공분산으로 계산한 이론적 근사',
      '고정 방향 a_i=u_i^T mu의 표본평균 MSE는 lambda_i/n (iid, 유한 2차 moment).',
      'top-5 평균계수 벡터의 상대 RMS 오차² = sum(lambda_1..5)/(n*||a||²).',
      'Gaussian + 분리된 eigenvalue + 충분히 큰 n 가정에서,',
      'E[sin²(angle(u_hat_i,u_i))] ≈ A_i/n, A_i=sum_{j!=i} lambda_i*lambda_j/(lambda_i-lambda_j)².',
      'E[1-overlap] ≈ B/n, B=(1/5)*sum_{i<=5,j>5} lambda_i*lambda_j/(lambda_i-lambda_j)².',
      '따라서 목표 cosine c에는 n≈A_i/(1-c²), overlap t에는 n≈B/(1-t). 확률 보장이 아닌 1차 기댓값 근사다.',
      'generated에는 전체 저장 스펙트럼, real에는 전체 양의 경험적 스펙트럼을 사용했다.',
      'real 이론 행은 실제 분포에서 표본을 뽑는 가정이다. 생성 이미지로 real을 추정하는 sample complexity가 아니다.',
      '이미지의 4차 moment와 eigengap이 고유벡터 변동을 결정하므로 mean/covariance만으로 정확한 필요 n을 정할 수 없다.',
      '일반 iid 분포의 1차 고유벡터 오차 상수에는 E[z_i² z_j²]가 들어간다(z_i=u_i^T(X-mu)).',
      'Gaussian일 때 이 항이 lambda_i*lambda_j로 단순화된다. 따라서 이론 표는 실제 출력 분포의 보장된 sample complexity가 아니다.',
      '평균 이론식은 signed 계수의 MSE이다. 계수 절댓값의 오차는 그보다 작거나 같지만 동일한 식이 정확히 성립하는 것은 아니다.',
      '생성 분포의 평균을 실제 기준 방향에 투영하는 경우:',
      'E||U_real^T(mean_n-mean_real)||² = ||U_real^T(mu_gen-mu_real)||² + tr(U_real^T C_gen U_real)/n.',
      'mean_bias_theory.json은 원본 full covariance의 U diag(S) Vh를 이용해 이 식의 bias와 variance를 직접 계산했다.',
      '이는 저장된 50k 통계를 생성 모집단의 plug-in 값으로 취급한 예측이다. bias floor가 허용오차보다 크면 유한한 필요 n은 없다.',
      '생성 기준도 유한한 50k 추정치다. 생성 모집단 평균에 대한 이론식과 저장 기준에 대한 실측은 정확히 같지 않다.',
      '독립 표본평균과 50k 기준평균의 차이에 대한 모집단 기대 MSE는 C_gen*(1/n+1/50000),',
      '동일 50k 집합 안의 n개 부분집합이면 C_gen*(1/n-1/50000)이다(동일한 iid 출력/전처리 가정).',
      '큰 n에서도 생성 분포와 실제 분포 사이의 차이는 사라지지 않는다. 50k 기준 또한 유한 표본이다.',
      '출처: T. W. Anderson (1963), Asymptotic Theory for Principal Component Analysis, DOI 10.1214/aoms/1177704248.',
      'https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-34/issue-1/Asymptotic-Theory-for-Principal-Component-Analysis/10.1214/aoms/1177704248.full',
      '', '이론적 필요 n 분포 (median / p90; rms mean error는 확률 구간이 아님)']
    for s,t in theory_summary.items():
        for k in ['n_overlap_095','n_overlap_099','n_mean_rms_10pct','n_mean_rms_5pct']:
            lines.append(f"{s} {k}: {t[k]['median']:.1f} / {t[k]['p90']:.1f}")
    lines+=['','생성→실제 평균의 plug-in bias floor',json.dumps(bias_summary,indent=2,ensure_ascii=False),
            '', '방향별 cosine 및 평균 크기 오차는 tables/per_rank_summary.csv에 있다.',
            '방향별 상대 크기 오차는 0에 가까운 기준 계수 때문에 매우 커질 수 있다. 해당 CSV의 기준 크기와 절대오차도 함께 확인해야 한다.']
    lines+=['','수치 검증',json.dumps(validation,indent=2,ensure_ascii=False),
      '', '재현: sbatch code/run.sbatch ; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/pca_mpl /path/to/workspace/.venv/bin/python code/analyze.py',
      '각 클래스 complete.json에는 입력 SHA256, 코드 SHA256, 라이브러리 버전, GPU, CPU float64 검증이 있다.',
      '50,000장의 원본 전체를 재표본화하지 않았다. 실측 범위는 각 패널 10,000장이며, 그 이상은 저장 기준 통계 또는 이론적 추정이다.']
    report='\n'.join(lines)+'\n'
    (ROOT/'REPORT_KO.txt').write_text(report)
    (ROOT/'REPORT_KO.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>PCA sample-size convergence</title><style>body{font-family:system-ui;max-width:1200px;margin:40px auto;padding:0 24px;line-height:1.6}pre{white-space:pre-wrap;font-size:14px}img{max-width:100%}</style><h1>이미지 수에 따른 top-5 PCA 수렴</h1><img src="figures/convergence.png"><img src="figures/per_rank.png"><pre>'+html.escape(report)+'</pre></html>')
    print(json.dumps(dict(validation=validation,thresholds=[r for r in thresholds if r['panel']=='heldout']),indent=2))


if __name__=='__main__':main()
