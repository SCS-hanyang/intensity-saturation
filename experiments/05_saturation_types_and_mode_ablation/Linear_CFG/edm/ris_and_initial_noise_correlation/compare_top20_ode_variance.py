#!/usr/bin/env python3
"""Compare paired Gaussian probability-flow ODE and w1 mode variances."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-top20-variance')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from ris_overlap_common import make_initial_noise

ROOT = Path('/path/to/outputs/Covariance_ImageNetGenerated')
OUT = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/compare_top20_ode_variance.py').parent / 'results/top20_ode_variance'


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def trimmed(values):
    lo, hi = np.quantile(values, [.1, .9])
    keep = (values >= lo) & (values <= hi)
    v = values[keep]
    return dict(n=int(keep.sum()), q10=float(lo), q90=float(hi),
                mean=float(v.mean()), variance=float(v.var(ddof=1)),
                std=float(v.std(ddof=1))), keep


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(ROOT.glob('class_*/cfg_samples/cfg/w1/final.npy'),
                   key=lambda p: int(p.parents[3].name.split('_')[1]))
    rows, sources = [], []
    noise_key, noise = None, None
    for index, path in enumerate(paths):
        cp = path.parents[3]
        c = int(cp.name.split('_')[1])
        config_path = cp / 'cfg_samples/config.json'
        fallback = not config_path.exists()
        if fallback:
            assert c in [534, 535, 555]
            config_path = ROOT / 'class_523/cfg_samples/config.json'
        cfg = json.loads(config_path.read_text())
        images = np.load(path, mmap_mode='r')
        n = len(images)
        assert images.shape == (cfg['n_samples'], 3, 64, 64)
        meta_path = path.parent / 'meta.json'
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            assert meta['class_idx'] == c and meta['weight'] == 1 and meta['n_samples'] == n
        seed_start = cfg.get('seeds', {}).get('start', cfg['seed_offset'])
        assert cfg.get('seeds', {}).get('n', n) == n
        key = (seed_start, n)
        if key != noise_key:
            noise = make_initial_noise(range(seed_start, seed_start+n))
            noise_key = key
        sigma = float(cfg['sigma_max'])
        payload = torch.load(cp/'covariance.pt', map_location='cpu', weights_only=False, mmap=True)
        eigenvalues = payload[1].flatten()
        order = torch.argsort(eigenvalues, descending=True)[:20]
        basis = payload[0][:, order].float().contiguous()
        lam = eigenvalues[order].double().numpy()
        assert np.all(lam > 0)
        gram_error = float(np.max(np.abs((basis.T@basis).numpy()-np.eye(20))))
        # Preserve the saved modes, as in existing analyses; audit their SVD error.
        np.testing.assert_allclose((basis.T@basis).numpy(), np.eye(20), atol=.005)
        mean = torch.as_tensor(torch.load(cp/'mean.pt', map_location='cpu', weights_only=False)).float().flatten()
        mu = (mean@basis).double().numpy()
        initial = (noise@basis).double().numpy()*sigma - mu
        pred = initial*np.sqrt(lam/(lam+sigma**2))
        actual = np.empty((n,20), dtype=np.float64)
        for start in range(0,n,512):
            block = torch.from_numpy(np.array(images[start:start+512], dtype=np.float32)).reshape(-1,12288)
            assert torch.isfinite(block).all()
            actual[start:start+512] = (block@basis).double().numpy()-mu
        assert np.isfinite(pred).all() and np.isfinite(actual).all()
        vp, va, vi = [x.var(axis=0,ddof=1) for x in [pred,actual,initial]]
        np.testing.assert_allclose(vp, vi*lam/(lam+sigma**2), rtol=1e-12)
        np.savez_compressed(OUT/f'class_{c:03d}_projections.npz', seeds=np.arange(seed_start,seed_start+n),
                            eigenvalues=lam, initial_centered=initial, predicted_centered=pred, actual_centered=actual)
        for k in range(20):
            rows.append(dict(class_idx=c,mode=k+1,n_samples=n,eigenvalue=lam[k],
                initial_variance=vi[k], predicted_mean=pred[:,k].mean(), actual_mean=actual[:,k].mean(),
                predicted_variance=vp[k],actual_variance=va[k],difference=va[k]-vp[k],
                ratio=va[k]/vp[k],percent_change=100*(va[k]/vp[k]-1),increased=int(va[k]>vp[k])))
        sources.append(dict(class_idx=c,config=str(config_path),fallback=fallback,n=n,seed_start=seed_start,sigma_max=sigma,basis_gram_max_error=gram_error))
        print(f'[{index+1}/{len(paths)}] class {c} complete',flush=True)
        del payload, images
    write_csv(OUT/'per_class_mode.csv',rows)
    metrics=['predicted_variance','actual_variance','difference','ratio','percent_change']
    summary, membership = [], []
    for k in range(1,21):
        rr=[r for r in rows if r['mode']==k]
        for metric in metrics:
            values=np.array([r[metric] for r in rr])
            stats,keep=trimmed(values)
            summary.append(dict(mode=k,metric=metric,n_classes=len(rr),**stats,
                                untrimmed_mean=values.mean(),untrimmed_variance=values.var(ddof=1),
                                increase_fraction_all=np.mean([r['increased'] for r in rr])))
            membership.extend(dict(mode=k,metric=metric,class_idx=r['class_idx'],retained=int(keep[j])) for j,r in enumerate(rr))
    write_csv(OUT/'summary_trimmed.csv',summary)
    write_csv(OUT/'trim_membership.csv',membership)
    def get(metric,key):
        return np.array([s[key] for s in summary if s['metric']==metric])
    x=np.arange(1,21)
    fig,axs=plt.subplots(2,2,figsize=(14,9))
    for metric,label,color,dx in [('predicted_variance','Analytic ODE','#2878b5',-.12),('actual_variance','Actual w1','#d95319',.12)]:
        axs[0,0].errorbar(x+dx,get(metric,'mean'),yerr=get(metric,'std'),fmt='o-',ms=4,capsize=2,label=label,color=color)
        axs[0,1].plot(x,get(metric,'variance'),'o-',ms=4,label=label,color=color)
    axs[0,0].set(ylabel='Within-class projection variance',title='Central 80% class mean ± between-class SD',yscale='log')
    axs[0,1].set(ylabel='Between-class variance of projection variances',title='Central 80% between-class variance',yscale='log')
    axs[0,0].legend();axs[0,1].legend()
    delta=get('percent_change','mean')
    axs[1,0].bar(x,delta,color=np.where(delta>0,'#d95319','#2878b5'))
    axs[1,0].errorbar(x,delta,yerr=get('percent_change','std'),fmt='none',ecolor='black',capsize=2)
    axs[1,0].axhline(0,color='black',lw=.8)
    axs[1,0].set(ylabel='100 × (actual / ODE − 1) [%]',title='Paired class changes: central 80% mean ± SD')
    fractions=get('ratio','increase_fraction_all')*100
    axs[1,1].bar(x,fractions,color='#d95319',label='Actual > ODE')
    axs[1,1].bar(x,100-fractions,bottom=fractions,color='#2878b5',label='Actual ≤ ODE')
    axs[1,1].set(ylabel='Classes [%]',ylim=(0,100),title=f'Increase / decrease across all {len(paths)} classes')
    axs[1,1].legend()
    for ax in axs.flat:
        ax.set_xticks(x);ax.set_xlabel('Within-class eigenmode rank');ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'w1 vs Gaussian analytic probability-flow ODE | {len(paths)} classes | top 20 modes\nAll samples within each class; 10th–90th percentile trimming across classes')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'top20_variance_comparison.{ext}',dpi=180)
    plt.close(fig)
    matrix=np.array([[r['percent_change'] for r in rows if r['class_idx']==s['class_idx']] for s in sources])
    fig,ax=plt.subplots(figsize=(12,15))
    limit=float(np.max(np.abs(matrix)))
    im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
    ax.set_xticks(np.arange(20),x);ax.set_yticks(np.arange(len(sources)),[s['class_idx'] for s in sources],fontsize=8)
    ax.set(xlabel='Within-class eigenmode rank',ylabel='Class',title='Actual variance relative to analytic ODE: percent change (all classes)')
    fig.colorbar(im,ax=ax,label='100 × (actual / ODE − 1) [%]');fig.tight_layout()
    fig.savefig(OUT/'per_class_percent_change.png',dpi=180);plt.close(fig)
    (OUT/'manifest.json').write_text(json.dumps(dict(sources=sources,ddof=1,quantiles=[.1,.9],trim='Each metric separately, inclusive linear quantile bounds',endpoint_sigma=0),indent=2))
    report=['# Top 20 eigenmode: analytic ODE와 실제 w1 분산 비교','',
        f'{len(paths)}개 클래스, 클래스별 10,000개, 총 {sum(s["n"] for s in sources):,}개 이미지를 사용했다. 모든 클래스의 동일 eigenvalue 순위를 비교하며, 클래스별 eigenvector 자체는 서로 다르다.','',
        '## 계산 방법','',
        '저장된 mean.pt와 covariance.pt의 μ, U, λ를 사용했다. w=1은 conditional denoiser이므로 Gaussian denoiser는 D(x,σ)=μ+Σ(Σ+σ²I)⁻¹(x−μ)다. 같은 CPU seed의 ε를 재현하고 x_T=σ_T ε로 놓았다. σ=0에서 중심화된 mode 예측은 â_k=√[λ_k/(λ_k+σ_T²)] u_kᵀ(x_T−μ)이며, 실제 좌표는 a_k=u_kᵀ(x_final−μ)다. σ_T는 각 생성 설정에서 읽었다. 평균을 빼는 상수 이동은 분산에 영향을 주지 않는다.','',
        '각 클래스 내에서는 10,000개 전체 좌표의 표본분산(ddof=1)을 계산했다. 이후 mode별·지표별로 60개 클래스 값의 10th–90th percentile(선형 보간, 양끝 포함)에 해당하는 클래스만 남겨 동일 가중치 평균과 표본분산을 계산했다. 이미지 projection을 절삭하거나 eigenvalue를 다시 추정하지 않았다.','',
        '예측·실제 분산은 각각 독립적으로 절삭하므로 유지되는 클래스가 다를 수 있다. 증가/감소 비교는 먼저 같은 클래스의 실제−예측 차이와 실제/예측 비율을 구한 뒤 각 paired 지표를 절삭했다. 증가 클래스 비율과 heatmap은 전체 클래스를 사용한다. error bar는 클래스 간 표준편차이며 신뢰구간이 아니다. 절삭 전 통계와 포함 클래스 목록도 CSV에 저장했다.','',
        f'저장된 eigenbasis는 완전히 직교하지 않으며 max |UᵀU−I|는 {max(s["basis_gram_max_error"] for s in sources):.3g}이다. 기존 분석과 동일한 저장 mode를 그대로 사용한 mode별 Gaussian 해석해이며, 저장 SVD의 수치 오차는 남아 있다. 클래스별 오차는 manifest에 기록했다.','',
        '## 결과','', '![분산 비교](top20_variance_comparison.png)','',
        '| Mode | ODE 평균 분산 | 실제 평균 분산 | ODE 클래스 간 분산 | 실제 클래스 간 분산 | Paired 변화 평균 (%) | 증가 클래스 / 전체 |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for i in range(20):
        report.append(f'| {i+1} | {get("predicted_variance","mean")[i]:.4f} | {get("actual_variance","mean")[i]:.4f} | {get("predicted_variance","variance")[i]:.4f} | {get("actual_variance","variance")[i]:.4f} | {delta[i]:+.2f} | {round(fractions[i]*len(paths)/100)}/{len(paths)} |')
    report += ['', '![클래스별 변화](per_class_percent_change.png)','', '## 검증 및 재현','',
        '모든 이미지 shape·유한성, metadata가 있는 클래스의 class/weight/sample 수, top-20 basis 직교성, analytic variance = initial variance × λ/(λ+σ_T²)를 검증했다. 534·535·555는 `_old/generate_cfg_final_next3.py`에 명시된 class_523 설정과 seed를 사용했다. 원본 float16 이미지를 float32로 projection한 후 float64로 분산을 계산했다. Gaussian 통계의 추정 오차와 실제 sampler의 수치 오차는 별도로 분리하지 않았다.','',
        '재현: 프로젝트 루트에서 `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/compare_top20_ode_variance.py` 실행.','',
        '`per_class_mode.csv`: 클래스별 원 통계. `summary_trimmed.csv`: 절삭 후 평균·분산·표준편차와 절삭 전 통계. `trim_membership.csv`: 지표별 포함 클래스. `class_*_projections.npz`: 동일 seed별 초기·예측·실제 중심화 좌표. `manifest.json`: 설정 출처.']
    (OUT/'REPORT_KO.md').write_text('\n'.join(report)+'\n')
    print('Complete:',OUT,flush=True)


if __name__=='__main__':
    main()
