"""Aggregate paired 50-class results and write tables, figures, and checks."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def eigenspaces(cov, classes):
    rows=[]
    for label in ['unconditional']+[f'class_{c:03d}' for c in classes]:
        z=np.load(cov/'results'/label/'statistics.npz')
        a,b=z['real_vectors'][:,:5],z['generated_vectors'][:,:5]
        a=a/np.linalg.norm(a,axis=0);b=b/np.linalg.norm(b,axis=0)
        cross=np.abs(a.T@b)
        ri,gi=linear_sum_assignment(-cross)
        sv=np.linalg.svd(np.linalg.qr(a)[0].T@np.linalg.qr(b)[0],compute_uv=False)
        row=dict(group=label,overlap=float(np.mean(sv**2)),
                 maximum_principal_angle_degrees=float(np.degrees(np.arccos(np.clip(sv[-1],-1,1)))))
        for j in range(5):
            row[f'pc{j+1}_same_rank_cosine']=float(cross[j,j])
            row[f'pc{j+1}_generated_matched_rank']=int(gi[j]+1)
            row[f'pc{j+1}_matched_cosine']=float(cross[j,gi[j]])
            row[f'pc{j+1}_matched_eigenvalue_ratio']=float(z['generated_values'][gi[j]]/z['real_values'][j])
        rows.append(row)
    write_csv(ROOT/'tables/top5_eigenspaces.csv',rows)
    values=np.array([r['overlap'] for r in rows[1:]])
    return dict(unconditional=rows[0],conditional=dict(mean=float(values.mean()),
        median=float(np.median(values)),min=float(values.min()),max=float(values.max()),
        p10=float(np.quantile(values,.1)),p90=float(np.quantile(values,.9)),
        n_ge_095=int(np.sum(values>=.95))))


def sat_row(c, source, mask, coverage, group, z):
    a,p,i=[z[f'{mask}_{kind}'] for kind in ('actual','predicted','intersection')]
    major,minor=np.maximum(z['white'],z['black']),np.minimum(z['white'],z['black'])
    sel=a>=int(np.ceil(4096*coverage))
    if group=='one_color': sel &= (major>0)&(20*minor<major)
    if group=='coexistence': sel &= (major>0)&(20*minor>=major)
    a,p,i=a[sel],p[sel],i[sel]
    row=dict(class_idx=c,statistics=source,mask=mask,coverage=coverage,group=group,
        n_samples=int(sel.sum()),actual_pixels=int(a.sum()),predicted_pixels=int(p.sum()),
        intersection_pixels=int(i.sum()),
        pooled_precision=float(i.sum()/p.sum()) if p.sum() else None,
        pooled_recall=float(i.sum()/a.sum()) if a.sum() else None,
        sample_mean_precision=float(np.mean(i[p>0]/p[p>0])) if np.any(p>0) else None,
        sample_mean_recall=float(np.mean(i[a>0]/a[a>0])) if np.any(a>0) else None,
        precision_valid_n=int(np.sum(p>0)),recall_valid_n=int(np.sum(a>0)))
    return row


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    classes=manifest['classes'];ind=Path(manifest['evaluation_root']);cov=Path(manifest['real_statistics_root'])
    current_hash=hashlib.sha256((ROOT/'code/run_class.py').read_bytes()).hexdigest()
    allm={s:[] for s in ['real','generated','original_generated']}
    allcounts={s:[] for s in ['real','generated']}
    perclass=[];satclass=[];validations=[];completes=[]
    for c in classes:
        p=ROOT/'results'/f'class_{c:03d}'
        complete=json.loads((p/'complete.json').read_text())
        validation=json.loads((p/'validation.json').read_text())
        assert validation['passed'] and complete['validation_passed']
        assert complete['code_sha256'] in json.loads((ROOT/'code_versions.json').read_text())['accepted_sha256']
        assert complete['samples']==10000 and complete['seed_start']==50000 and complete['seed_end']==59999
        validations.append(validation);completes.append(complete)
        for source in ('real','generated'):
            z=np.load(p/f'{source}_metrics.npz');allm[source].append({k:z[k] for k in z.files})
            counts=np.load(p/f'{source}_saturation.npz')
            np.testing.assert_array_equal(counts['seeds'],np.arange(50000,60000))
            allcounts[source].append({k:counts[k] for k in counts.files})
            coef=np.load(p/f'{source}_coefficients.npz')
            np.testing.assert_array_equal(coef['seeds'],np.arange(50000,60000))
            q,a=coef['alignment'],coef['coeff_gen'];q=q-q.mean(0);a=a-a.mean(0)
            r2=np.sum(q*a,0)**2/(np.sum(q*q,0)*np.sum(a*a,0))
            np.testing.assert_allclose(r2,z['r2_q'],atol=1e-12,rtol=0)
            po=z['gain_ode']*(80*coef['alignment']-z['mu_proj'])
            nr=np.sqrt(np.mean((po-coef['coeff_gen'])**2,0)/np.mean(coef['coeff_gen']**2,0))
            np.testing.assert_allclose(nr,z['nrmse_ode'],atol=1e-12,rtol=0)
            for rank in range(50):
                perclass.append(dict(class_idx=c,statistics=source,rank=rank+1,
                    **{key:float(z[key][rank]) for key in ('r2_q','nrmse','nrmse_ode','eigenvalues')}))
            for mask in ['signed','absolute']:
                for coverage in [0,.05,.1,.2,.5]:
                    for group in ['all','one_color','coexistence']:
                        satclass.append(sat_row(c,source,mask,coverage,group,counts))
        old=np.load(ind/'reference/per_class'/f'class_{c:03d}_metrics.npz')
        oldc=np.load(ind/'reference/per_class'/f'class_{c:03d}_coeffs.npz')
        po=old['gain_ode']*(float(old['sigma_t'])*oldc['alignment']-old['mu_proj'])
        allm['original_generated'].append(dict(r2_q=old['r2_q'],nrmse=old['nrmse'],
            nrmse_ode=np.sqrt(np.mean((po-oldc['coeff_gen'])**2,0)/np.mean(oldc['coeff_gen']**2,0)),
            eigenvalues=old['lambda']))
    metrics={source:{key:np.stack([z[key] for z in zs]) for key in ('r2_q','nrmse','nrmse_ode','eigenvalues')}
             for source,zs in allm.items()}
    rankrows=[]
    for j in range(50):
        row=dict(rank=j+1)
        for key in ('r2_q','nrmse','nrmse_ode','eigenvalues'):
            for source in metrics:
                row[f'{key}_{source}']=float(metrics[source][key][:,j].mean())
            row[f'{key}_real_minus_generated']=float((metrics['real'][key][:,j]-metrics['generated'][key][:,j]).mean())
        rankrows.append(row)
    write_csv(ROOT/'tables/linearity_by_rank.csv',rankrows)
    write_csv(ROOT/'tables/linearity_per_class.csv',perclass)
    write_csv(ROOT/'tables/saturation_per_class.csv',satclass)
    sat=[]
    for source in ('real','generated'):
        z={key:np.concatenate([d[key] for d in allcounts[source]]) for key in allcounts[source][0]}
        for mask in ['signed','absolute']:
            for coverage in [0,.05,.1,.2,.5]:
                for group in ['all','one_color','coexistence']:
                    sat.append(sat_row('all_50',source,mask,coverage,group,z))
    write_csv(ROOT/'tables/saturation_comparison.csv',sat)
    oldpath=ROOT.parents[1]/'major/04_saturation_prediction/source/Linear_CFG/local-collapse-linear-regime/paper/tables/w1_full_ode_saturation_precision_recall_50classes.csv'
    oldsat=list(csv.DictReader(oldpath.open()))
    comparison=[]
    for row in sat:
        if row['mask']!='absolute':continue
        old=next(z for z in oldsat if float(z['coverage_threshold'] or 0)==row['coverage'] and z['composition']==row['group'])
        comparison.append(dict(**row,original_seed_pooled_precision=float(old['pooled_precision']),
            original_seed_pooled_recall=float(old['pooled_recall']),original_seed_n_samples=int(old['n_samples'])))
    write_csv(ROOT/'tables/saturation_vs_original_seeds.csv',comparison)
    eigen=eigenspaces(cov,classes)
    summary=dict(classes=classes,n_classes=50,n_samples=500000,seeds=[50000,59999],
        top5_eigenspaces=eigen,coefficient_summary={},saturation=sat,
        analysis_gpu_seconds=sum(d['elapsed_seconds'] for d in completes),
        original_saturation_reference=str(oldpath),
        note='Same held-out images; all metrics class-averaged except pixel-pooled saturation. No denoiser calls.')
    for key in ('r2_q','nrmse','nrmse_ode'):
        summary['coefficient_summary'][key]={}
        for top in [1,5,10,30,50]:
            summary['coefficient_summary'][key][f'top{top}']={s:float(metrics[s][key][:,:top].mean()) for s in metrics}
    validation=dict(passed=True,classes=50,samples=500000,coefficient_metrics_independently_recomputed=True,
        seeds_verified=True,current_code_sha256=current_hash,
        max_generated_r2_error_vs_saved=max(z['generated_numeric']['archived_r2_q_max_error'] for z in validations),
        max_generated_nrmse_error_vs_saved=max(z['generated_numeric']['archived_nrmse_max_error'] for z in validations),
        max_prediction_error_vs_cpu_float64=max(z[s]['float32_prediction_max_error_vs_cpu_float64_4_samples'] for z in validations for s in ['real_numeric','generated_numeric']),
        cpu_float64_threshold_channel_flips_total=sum(z[s]['threshold_channel_flips_4_samples'] for z in validations for s in ['real_numeric','generated_numeric']),
        real_rank_range=[min(z['real_basis']['rank'] for z in validations),max(z['real_basis']['rank'] for z in validations)],
        max_real_trace_relative_error=max(z['real_basis']['trace_relative_error'] for z in validations))
    (ROOT/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':11,'figure.dpi':150})
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,key,title in zip(axs,['r2_q','nrmse','nrmse_ode'],['Coefficient $R^2$','NRMSE: linear Heun','NRMSE: exact ODE']):
        for source,color,label in [('generated','#2878b5','Generated moments, held-out'),('real','#c64e22','Real ImageNet moments, held-out'),('original_generated','#888888','Generated moments, original seeds')]:
            v=metrics[source][key][:,:30]
            ax.plot(np.arange(1,31),v.mean(0),label=label,color=color,linestyle='--' if source=='original_generated' else '-')
            if source!='original_generated':ax.fill_between(np.arange(1,31),np.quantile(v,.1,axis=0),np.quantile(v,.9,axis=0),color=color,alpha=.10)
        ax.set(xlabel='Eigenvalue rank (within each statistics source)',title=title);ax.grid(alpha=.2)
    axs[0].legend(fontsize=8);fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'figures/linearity_comparison.{ext}')
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axs,['pooled_precision','pooled_recall']):
        for source,color in [('generated','#2878b5'),('real','#c64e22')]:
            rows=[r for r in sat if r['statistics']==source and r['mask']=='signed' and r['group']=='all']
            ax.plot(range(5),[r[key] for r in rows],marker='o',color=color,label=source+' moments')
        ax.set_xticks(range(5),['All','≥5%','≥10%','≥20%','≥50%'])
        ax.set(xlabel='Observed saturation coverage',ylabel=key.replace('_',' '),ylim=(0,1));ax.grid(alpha=.2)
    axs[0].legend();fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'figures/saturation_comparison.{ext}')
    plt.close(fig)
    lines=['# 실제 ImageNet 통계 기반 no-guidance 재평가','',
        '50개 클래스 × 10,000개 평가 seed(50,000–59,999), 총 500,000개 고정 생성 이미지를 두 통계로 분석했다. w=1은 class-conditional no guidance이다. 기존 raw float16 이미지를 재사용했으며 denoiser는 다시 실행하지 않았다.','',
        '## 계수 선형성','',
        '각 통계의 eigenvalue 순위를 기준으로 클래스별 지표를 평균했다. 순위 교환을 포함한 실제 통계 대체 결과이며, 서로 완전히 같은 방향끼리의 비교라는 뜻은 아니다.','',
        '| Rank | 기존 seed R² | 새 seed 생성 통계 R² | 새 seed 실제 통계 R² | 생성 통계 NRMSE (ODE) | 실제 통계 NRMSE (ODE) |',
        '|---|---:|---:|---:|---:|---:|']
    for j in [0,1,2,4,9,29,49]:
        r=rankrows[j];lines.append(f"| {j+1} | {r['r2_q_original_generated']:.6f} | {r['r2_q_generated']:.6f} | {r['r2_q_real']:.6f} | {r['nrmse_ode_generated']:.6f} | {r['nrmse_ode_real']:.6f} |")
    lines+=['','R²는 initial-noise coefficient와 final centered coefficient 사이 Pearson correlation의 제곱(절편 포함 OLS)이다. NRMSE는 학습/피팅하지 않은 Gaussian 선형 예측의 오차를 관측 계수의 RMS로 나눈다. 따라서 R² 유지와 NRMSE 유지는 서로 다른 주장이다.','',
        '## 포화 영역 예측','',
        '주 결과는 모든 RGB > 0.95 또는 모든 RGB < −0.95인 백색·흑색 mask이다. 원본 코드의 모든 |RGB| > 0.95 mask는 absolute로 별도 제공한다. 아래 수치는 pixel-pooled precision/recall이며 coverage cohort는 실제 생성 이미지의 mask로 정의해 두 예측에 동일하게 적용한다.','',
        '| 실제 포화 coverage | N | 생성 통계 Precision | 실제 통계 Precision | 생성 통계 Recall | 실제 통계 Recall |','|---|---:|---:|---:|---:|---:|']
    for coverage in [0,.05,.1,.2,.5]:
        g=next(r for r in sat if r['statistics']=='generated' and r['mask']=='signed' and r['group']=='all' and r['coverage']==coverage)
        r=next(r for r in sat if r['statistics']=='real' and r['mask']=='signed' and r['group']=='all' and r['coverage']==coverage)
        label='전체' if not coverage else f'≥{coverage:.0%}'
        lines.append(f"| {label} | {r['n_samples']:,} | {g['pooled_precision']:.6f} | {r['pooled_precision']:.6f} | {g['pooled_recall']:.6f} | {r['pooled_recall']:.6f} |")
    lines+=['','Table 1과 같은 sample-mean 집계도 아래에 제시한다. Precision과 recall은 각각 분모가 양수인 sample에서 평균하므로 유효 sample 수가 서로 다를 수 있다.','',
        '| 실제 포화 coverage | 생성 통계 Precision | 실제 통계 Precision | 생성 통계 Recall | 실제 통계 Recall |',
        '|---|---:|---:|---:|---:|']
    for coverage in [0,.1]:
        g=next(r for r in sat if r['statistics']=='generated' and r['mask']=='signed' and r['group']=='all' and r['coverage']==coverage)
        r=next(r for r in sat if r['statistics']=='real' and r['mask']=='signed' and r['group']=='all' and r['coverage']==coverage)
        label='전체' if not coverage else f'≥{coverage:.0%}'
        lines.append(f"| {label} | {g['sample_mean_precision']:.6f} | {r['sample_mean_precision']:.6f} | {g['sample_mean_recall']:.6f} | {r['sample_mean_recall']:.6f} |")
    lines+=['','## 주요 결과의 범위','',
        '상위 방향의 선형성은 실제 통계로도 높게 유지된다. 다만 통계 대체 전후의 결과가 동일하다는 주장은 하지 않는다. 아래는 클래스와 해당 rank 구간에 대한 산술평균이다.','',
        '| 구간 | 생성 통계 R² | 실제 통계 R² | 생성 통계 NRMSE (ODE) | 실제 통계 NRMSE (ODE) |',
        '|---|---:|---:|---:|---:|']
    for top in [5,30]:
        g,r=metrics['generated'],metrics['real']
        lines.append(f"| 상위 {top}개 평균 | {g['r2_q'][:,:top].mean():.6f} | {r['r2_q'][:,:top].mean():.6f} | {g['nrmse_ode'][:,:top].mean():.6f} | {r['nrmse_ode'][:,:top].mean():.6f} |")
    lines+=['',
        '포화 예측에서는 실제 통계로도 포화 면적이 큰 이미지의 precision이 높지만, recall은 낮아진다. 특히 전체 sample-mean recall의 감소는 무시할 수 없으므로 “거의 동일한 성능”으로 표현하면 안 된다. Covariance 출처를 바꿔도 주요 방향의 선형성과 포화 영역의 부분적 예측 가능성은 관찰되지만, 정량적인 정확도는 통계 출처에 영향을 받는다. 방향, 평균, eigenvalue 또는 유한 표본 rank 중 무엇이 차이를 유발했는지는 이번 동시 대체 실험만으로 분리할 수 없다.',
        '', 'linearity_comparison 그림의 음영은 클래스 간 10–90 percentile이며 신뢰구간이 아니다. 각 통계 자체의 eigenvalue 순위를 사용한다. saturation_comparison 그림은 signed mask의 pixel-pooled 지표다.']
    lines+=['','## 재현 및 검증','',
        '- 모델: EDM ImageNet-64 conditional ADM, w=1, 32-step deterministic Heun, sigma_min=0.002, sigma_max=80, rho=7, churn=0. 원 생성 batch=16, 재분석 batch=256.',
        '- 평가 RNG: seed마다 별도 CPU torch.Generator, float32 randn(3,64,64). 보관된 평가 seed 배열 전부 검증. Calibration 0–49,999와의 독립성은 저자의 반복 cross-check로 확인됐다.',
        '- 실제 통계: 기존 검증된 RGB 64×64 center-crop-dhariwal cache, x=uint8/127.5−1, 클래스당 모든 training 이미지, covariance 분모 N. 재표본추출·shrinkage·scale fitting 없음.',
        '- 실제 covariance 전체 유효 basis: float64 Gram eigen-decomposition, 양의 eigenvalue cutoff=최대값×1e−12. 기존 평균·상위 11개 eigensystem·trace와 교차검증. 결과 basis는 클래스별 real_basis.npz에 저장.',
        '- 선형성: 상위 50개, 본문 비교 그림은 상위 30개. Heun gain 및 exact ODE gain을 모두 보고. 포화 예측은 full-spectrum sqrt(λ/(λ+80²))를 사용해 sigma=0까지 예측하며 상위 5/50개로 자르지 않음.',
        '- 계산: projection float32, TF32 비활성화, metric float64. 클래스별 두 통계 각각 첫 4개 예측을 독립 CPU float64 계산과 비교. generated coefficient metrics는 이전 결과와 비교. 모든 클래스의 입력·코드 hash와 GPU 정보는 complete.json에 기록.',
        '- signed/absolute mask, coverage 0/5/10/20/50%, all/one_color/coexistence 그룹, pixel-pooled 및 sample-mean 지표는 CSV에 모두 기록. Sample-mean은 해당 분모가 0인 sample을 제외하고 유효 N을 별도 기록. Coexistence는 min(W,B)/max(W,B) ≥ 0.05.',
        '- 과거 seed 0–9,999의 기존 saturation 표와의 비교는 tables/saturation_vs_original_seeds.csv에 저장. 이번 주요 비교는 같은 새 seed에서 생성 통계 vs 실제 통계이다.',
        '',f"검증 상태: {validation['passed']}; 기존 R² 재현 최대 오차 {validation['max_generated_r2_error_vs_saved']:.3g}; CPU float64 대비 예측 최대 오차 {validation['max_prediction_error_vs_cpu_float64']:.3g}. 첫 4개 sample × 50개 클래스 × 2개 통계의 수치 점검에서 threshold를 넘는지 여부가 바뀐 RGB scalar는 총 {validation['cpu_float64_threshold_channel_flips_total']}개였다. 전체 saturation 수치는 기록된 float32 구현 기준이다.",
        '', '이 실험은 no-guidance 분석 재평가에 해당한다. 보정 적용 성능(FID 등)이나 EDM2/DiT latent 통계 대체 성능을 측정하지 않았다.']
    (ROOT/'RESULTS_KO.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(coefficient_summary=summary['coefficient_summary'],validation=validation,
        saturation_main=[r for r in sat if r['mask']=='signed' and r['group']=='all']),indent=2))


if __name__=='__main__':main()
