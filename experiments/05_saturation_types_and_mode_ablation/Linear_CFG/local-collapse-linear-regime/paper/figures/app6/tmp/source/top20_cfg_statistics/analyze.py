#!/usr/bin/env python3
"""Uncentered final-sample coordinates in fixed class covariance top-20 modes."""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-cfg-top20')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch

WEIGHTS = [1., 2., 2.5, 3., 3.5]
COLORS = ['#64748b', '#2563eb', '#16a34a', '#e58b22', '#dc2626']


def signature(paths):
    return [dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in paths]


def save(fig, out, name):
    fig.savefig(out / f'{name}.png', dpi=170, bbox_inches='tight')
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=Path('/path/to/outputs/Covariance_ImageNetGenerated'))
    ap.add_argument('--output', type=Path, default=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app6/tmp/source/top20_cfg_statistics/analyze.py').parent / 'results')
    args = ap.parse_args()
    root, out = args.data_root, args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / 'projections').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    classes = sorted([p for p in root.glob('class_*') if all((p / f'cfg_samples/cfg/w{w:g}/final.npy').is_file() for w in WEIGHTS)], key=lambda p: int(p.name.split('_')[1]))
    assert len(classes) == 50, f'Expected 50 complete classes, got {len(classes)}'
    rows, norm_rows, audits, all_shares = [], [], [], []
    start_time = time.monotonic()
    for ci, cp in enumerate(classes):
        cid = int(cp.name.split('_')[1])
        paths = [cp / f'cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
        sig = signature([cp / 'covariance.pt', *paths])
        cache = out / 'projections' / f'class_{cid:03d}.npz'
        cached = False
        if cache.exists():
            with np.load(cache) as d:
                if json.loads(str(d['signature'])) == sig:
                    a, lam, gram_error, precision_error = [d[k].copy() for k in ['raw', 'eigenvalues', 'gram_error', 'precision_error']]
                    cached = True
        if not cached:
            payload = torch.load(cp / 'covariance.pt', map_location='cpu', weights_only=True, mmap=True)
            eig = payload[1].flatten()
            order = torch.argsort(eig, descending=True)[:20]
            u = payload[0][:, order].float().contiguous()
            lam = eig[order].double().numpy()
            assert np.all(lam > 0) and np.all(np.diff(lam) <= 0)
            gram_error = float(torch.max(torch.abs(u.T @ u - torch.eye(20))))
            assert gram_error < .005, gram_error
            aa, precision_error = [], 0.
            for wi, path in enumerate(paths):
                images = np.load(path, mmap_mode='r')
                assert images.shape == (10000, 3, 64, 64), (path, images.shape)
                p = np.empty((len(images), 20), dtype=np.float32)
                for s in range(0, len(images), 512):
                    block = torch.from_numpy(np.array(images[s:s+512], dtype=np.float32)).reshape(-1, 12288)
                    assert torch.isfinite(block).all(), path
                    projection = block @ u
                    p[s:s+len(block)] = projection.numpy()
                    if s == 0:
                        exact = (block[:3].double() @ u.double()).numpy()
                        precision_error = max(precision_error, float(np.max(np.abs(exact - p[:3]))))
                        np.testing.assert_allclose(p[:3], exact, rtol=2e-4, atol=2e-4)
                aa.append(p)
                del images
            a = np.stack(aa)
            np.savez_compressed(cache, raw=a, weights=WEIGHTS, eigenvalues=lam, gram_error=gram_error,
                                precision_error=precision_error, signature=json.dumps(sig))
            del payload, u
        assert a.shape == (5, 10000, 20) and np.isfinite(a).all()
        # The sample coordinates, rather than a reconstructed pixel vector, define the norm.
        a = a.astype(np.float64)
        mag = np.abs(a)
        squared = a*a
        norm = np.sqrt(squared.sum(axis=2))
        valid = norm > 0
        share = np.divide(squared, norm[:, :, None]**2, out=np.full_like(a, np.nan), where=valid[:, :, None])
        np.testing.assert_allclose(share.sum(axis=2)[valid], 1., atol=1e-12)
        all_shares.append(share.astype(np.float32))
        n_tail = math.ceil(.2*a.shape[1])
        tail = np.partition(mag, mag.shape[1]-n_tail, axis=1)[:, -n_tail:, :].mean(axis=1)
        means = a.mean(axis=1)
        absmeans = mag.mean(axis=1)
        mean_shares = np.nanmean(share, axis=1)
        for wi, w in enumerate(WEIGHTS):
            meta_path = paths[wi].parent / 'meta.json'
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                assert meta['class_idx'] == cid and float(meta['weight']) == w and meta['n_samples'] == a.shape[1]
            for k in range(20):
                q = np.nanquantile(share[wi, :, k], [.1, .25, .5, .75, .9])
                rows.append(dict(class_idx=cid, weight=w, mode=k+1, n_samples=a.shape[1], eigenvalue=lam[k],
                    signed_mean=means[wi,k], absolute_mean=np.abs(means[wi,k]), mean_magnitude=absmeans[wi,k],
                    mean_delta=means[wi,k]-means[0,k], abs_mean_delta=abs(means[wi,k]-means[0,k]),
                    mean_magnitude_pct=100*(absmeans[wi,k]/absmeans[0,k]-1),
                    magnitude_q80=np.quantile(mag[wi,:,k], .8), top20_magnitude=tail[wi,k],
                    top20_magnitude_delta=tail[wi,k]-tail[0,k], top20_magnitude_pct=100*(tail[wi,k]/tail[0,k]-1),
                    mean_energy=squared[wi,:,k].mean(), rms_magnitude=np.sqrt(squared[wi,:,k].mean()),
                    norm_share=mean_shares[wi,k], norm_share_delta_pp=100*(mean_shares[wi,k]-mean_shares[0,k]),
                    pooled_energy_share=squared[wi,:,k].sum()/squared[wi].sum(),
                    norm_fraction_mean=np.nanmean(np.sqrt(share[wi,:,k])),
                    **{f'share_q{p}': v for p,v in zip([10,25,50,75,90],q)}))
            nq = np.quantile(norm[wi], [.1,.25,.5,.75,.9])
            norm_rows.append(dict(class_idx=cid, weight=w, n_samples=a.shape[1], zero_norm_count=int((~valid[wi]).sum()),
                mean_norm=norm[wi].mean(), rms_norm=np.sqrt(squared[wi].sum(axis=1).mean()),
                mean_norm_pct=100*(norm[wi].mean()/norm[0].mean()-1),
                mean_shift_l2=np.linalg.norm(means[wi]-means[0]),
                **{f'norm_q{p}':v for p,v in zip([10,25,50,75,90],nq)}))
        audits.append(dict(class_idx=cid, sources=sig, basis_gram_max_error=float(gram_error), projection_max_abs_error_vs_float64=float(precision_error),
                           metadata_present=[(p.parent/'meta.json').exists() for p in paths]))
        print(f'[{ci+1}/50] class {cid} complete ({time.monotonic()-start_time:.1f}s)', flush=True)
    per = pd.DataFrame(rows)
    norms = pd.DataFrame(norm_rows)
    per.to_csv(out/'per_class_mode.csv', index=False)
    norms.to_csv(out/'per_class_norm.csv', index=False)
    numeric = list(per.columns.difference(['class_idx','weight','mode','n_samples']))
    summary = per.groupby(['weight','mode'])[numeric].mean().reset_index()
    rms_delta = per.groupby(['weight','mode']).mean_delta.agg(lambda x: np.sqrt(np.mean(x*x))).to_numpy()
    summary['rms_class_mean_delta'] = rms_delta
    summary.to_csv(out/'summary_by_mode.csv', index=False)
    ns = norms.groupby('weight').mean(numeric_only=True).drop(columns='class_idx').reset_index()
    ns.to_csv(out/'summary_norm.csv', index=False)
    dist = np.concatenate(all_shares, axis=1)
    distribution_rows = []
    for wi,w in enumerate(WEIGHTS):
        for k in range(20):
            vals = dist[wi,:,k]
            distribution_rows.append(dict(weight=w,mode=k+1,mean=np.nanmean(vals),**{f'q{p}':v for p,v in zip([10,25,50,75,90],np.nanquantile(vals,[.1,.25,.5,.75,.9]))}))
    pd.DataFrame(distribution_rows).to_csv(out/'pooled_norm_share_distribution.csv', index=False)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axs = plt.subplots(2,3,figsize=(17,9))
    panels = [('absolute_mean','Absolute value of each class mean','Mean across classes of |E[a_k]|'),
              ('mean_magnitude','Absolute component magnitude','E[|a_k|]'),
              ('top20_magnitude','Largest 20% magnitudes (per class/mode/w)','Mean of largest 2,000 |a_k|'),
              ('rms_class_mean_delta','Mean displacement from w=1','RMS across classes of mean change'),
              ('norm_share','Share of squared top-20 norm','E[a_k² / sum(a_j²)] [%]')]
    for ax,(metric,title,ylabel) in zip(axs.flat,panels):
        for w,color in zip(WEIGHTS,COLORS):
            sub = summary[summary.weight==w]
            ax.plot(sub['mode'],sub[metric]*(100 if metric=='norm_share' else 1), 'o-', ms=3, color=color,label=f'w={w:g}')
        ax.set(title=title,xlabel='Eigenmode rank',ylabel=ylabel,xticks=[1,5,10,15,20]);ax.grid(alpha=.2)
    ax=axs[1,2]
    for col,style,label in [('mean_norm','o-','Mean sample norm'),('rms_norm','s--','RMS sample norm')]:
        ax.plot(ns.weight, ns[col],style,label=label)
    ax.set(title='Absolute top-20 vector norm',xlabel='CFG weight',ylabel='||a_1:20||₂',xticks=WEIGHTS);ax.legend();ax.grid(alpha=.2)
    axs[0,0].legend(ncol=2)
    fig.suptitle('Raw uncentered final samples | 50 classes × 10,000 samples × 5 weights\nFixed saved class eigenvectors; equal class weighting; no trimming',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.94));save(fig,out,'overview')
    fig,axs=plt.subplots(1,3,figsize=(17,5))
    for ax,metric,title in zip(axs,['mean_magnitude_pct','top20_magnitude_pct','norm_share_delta_pp'],['Mean magnitude change [%]','Top-20% magnitude change [%]','Squared-norm share change [pp]']):
        for w,color in zip(WEIGHTS[1:],COLORS[1:]):
            sub=summary[summary.weight==w];ax.plot(sub['mode'],sub[metric],'o-',ms=3,color=color,label=f'w={w:g}')
        ax.axhline(0,color='.4',lw=.8);ax.set(title=title,xlabel='Eigenmode rank',xticks=[1,5,10,15,20]);ax.grid(alpha=.2)
    axs[0].legend();fig.suptitle('Change from w=1: calculate within each class, then average 50 classes');fig.tight_layout();save(fig,out,'changes_vs_w1')
    fig,axs=plt.subplots(4,5,figsize=(17,12))
    for k,ax in enumerate(axs.flat):
        stats=[]
        for wi in range(5):
            q=np.nanquantile(dist[wi,:,k]*100,[.1,.25,.5,.75,.9])
            stats.append(dict(whislo=q[0],q1=q[1],med=q[2],q3=q[3],whishi=q[4],fliers=[]))
        bp=ax.bxp(stats,positions=range(5),showfliers=False,patch_artist=True,widths=.65)
        for patch,color in zip(bp['boxes'],COLORS):patch.set_facecolor(color);patch.set_alpha(.5)
        ax.set(title=f'Mode {k+1}',xticks=range(5),xticklabels=[f'{w:g}' for w in WEIGHTS],xlabel='CFG weight',ylabel='Squared-norm share [%]');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Distribution across all 500,000 samples per weight\nBox: 25–75%; line: median; whiskers: 10–90%; panel-specific y scales',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.94));save(fig,out,'norm_share_distribution')
    for metric,label,slug in [('mean_delta','Signed mean change (raw coefficient units)','signed_mean_change'),('top20_magnitude_pct','Top-20% magnitude change [%]','tail_change'),('norm_share_delta_pp','Squared-norm share change [pp]','share_change')]:
        fig,axs=plt.subplots(1,4,figsize=(19,14),sharey=True)
        limit=float(per[metric].abs().max())
        for ax,w in zip(axs,WEIGHTS[1:]):
            mat=per[per.weight==w].pivot(index='class_idx',columns='mode',values=metric)
            im=ax.imshow(mat,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
            ax.set(title=f'w={w:g} vs w=1',xlabel='Eigenmode rank',xticks=[0,4,9,14,19],xticklabels=[1,5,10,15,20],yticks=range(50),yticklabels=mat.index)
            ax.tick_params(axis='y',labelsize=7)
        fig.suptitle(label+' | all 50 classes (no clipping of color scale)')
        fig.tight_layout(rect=(0,0,.92,.97));fig.colorbar(im,ax=axs.ravel().tolist(),fraction=.025,pad=.02,label=label)
        save(fig,out,slug)
    with PdfPages(out/'all_50_classes.pdf') as pdf:
        for cp in classes:
            cid=int(cp.name.split('_')[1]); sub=per[per.class_idx==cid]
            fig,axs=plt.subplots(2,2,figsize=(12,8))
            for ax,metric,title in zip(axs.flat,['signed_mean','mean_magnitude','top20_magnitude','norm_share'],['Signed mean E[a_k]','Mean |a_k|','Mean of top 20% |a_k|','Mean squared-norm share']):
                for w,color in zip(WEIGHTS,COLORS):
                    ss=sub[sub.weight==w];ax.plot(ss['mode'],ss[metric],'o-',ms=3,color=color,label=f'w={w:g}')
                ax.set(title=title,xlabel='Eigenmode rank',xticks=[1,5,10,15,20]);ax.grid(alpha=.2)
            axs[0,0].legend(ncol=3);fig.suptitle(f'Class {cid} | raw uncentered coefficients | 10,000 samples/weight');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    manifest=dict(data_root=str(root),weights=WEIGHTS,class_ids=[int(p.name.split('_')[1]) for p in classes],samples_per_class_weight=10000,
        projection='a = flatten_CHW(final.npy) @ saved_class_U_top20; no mean subtraction, clipping, whitening, sign flips, or PCA refitting',
        top20_percent='largest ceil(0.2*N) absolute coefficients selected separately for each class, weight, and mode; membership may change',
        norm_share='a_k^2 / sum_{j=1}^{20} a_j^2; squared coordinate norm, not full-image explained variance',
        aggregation='equal class weights, no trimming; percent changes computed per class before averaging; signed means use saved eigenvector signs',
        audit=audits)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# CFG weight에 따른 상위 20 eigenmode 변화','',
        '50개 클래스 × w별 10,000개 × 5개 w = 2,500,000개 final.npy 샘플. 클래스 평균을 빼지 않은 원본 float16 값을 float32로 투영하고 통계는 float64로 계산했다. clipping·whitening·PCA 재추정·클래스 절삭은 하지 않았다.','',
        '## 정의','',
        '- 각 클래스 covariance.pt의 eigenvalue 내림차순 상위 20개 고정 eigenvector를 사용: a_k = u_kᵀx. w 간 같은 basis와 저장된 부호를 유지한다.',
        '- 평균: E[a_k]. 부호가 다른 클래스끼리 상쇄될 수 있어 요약 그림은 클래스별 |E[a_k]|의 평균과 평균 변화의 RMS도 표시한다. 실제 signed mean과 delta는 CSV 및 클래스별 PDF에 모두 있다.',
        '- 절대 크기: E[|a_k|]. 상위 20% magnitude: 클래스·w·mode별 |a_k|가 가장 큰 정확히 2,000개의 평균. w마다 선택 샘플이 달라지므로 고정 cohort의 변화는 아니다.',
        '- norm 분포: 샘플별 p_k=a_k²/Σⱼ₌₁²⁰a_j². 이 비중의 합은 1이다. sqrt(p_k)=|a_k|/||a||₂의 평균도 CSV에 제공하나 이 값들의 합은 1이 아니다. 전체 이미지 분산 설명률이 아니라 상위 20차원 좌표의 제곱 norm 기여율이다.',
        '- 클래스마다 요약한 뒤 50개 클래스를 동일 가중치로 평균한다. 상대 변화는 클래스별 w=1 대비 %를 계산한 뒤 평균하며, norm 기여율 변화는 percentage point(pp)다. 분포 그림은 w별 전체 500,000개 샘플의 분위수다.',
        '- 저장된 eigenvector 부호는 임의이므로 클래스 간 signed mean의 방향을 공통 물리 방향으로 해석하지 않는다. 같은 클래스 내 w 비교에는 동일 부호를 사용한다.',
        f'- max |UᵀU−I|={max(s["basis_gram_max_error"] for s in audits):.6g}. 저장 basis를 그대로 사용했으므로 pixel 공간 재구성 norm과 좌표 norm에는 작은 수치 차이가 있을 수 있다. 여기서는 요청한 20차원 벡터의 좌표 norm을 직접 계산한다.','',
        '## 전체 요약','', '![전체 요약](overview.png)','', '![w=1 대비 변화](changes_vs_w1.png)','',
        '| w | 평균 20차원 norm | 클래스별 norm 변화 평균 (%) | 평균 벡터 이동 L2 평균 |','|---:|---:|---:|---:|']
    for _,r in ns.iterrows():lines.append(f'| {r.weight:g} | {r.mean_norm:.4f} | {r.mean_norm_pct:+.2f} | {r.mean_shift_l2:.4f} |')
    lines += ['', '## w=3.5 vs w=1: mode별 결과','',
        '| Mode | 클래스별 평균 이동 RMS | 평균 magnitude 변화 (%) | 상위 20% magnitude 변화 (%) | norm 기여율 w=1 (%) | w=3.5 (%) | 변화 (pp) |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for k in range(1,21):
        r=summary[(summary.weight==3.5)&(summary['mode']==k)].iloc[0];b=summary[(summary.weight==1)&(summary['mode']==k)].iloc[0]
        lines.append(f'| {k} | {r.rms_class_mean_delta:.4f} | {r.mean_magnitude_pct:+.2f} | {r.top20_magnitude_pct:+.2f} | {100*b.norm_share:.3f} | {100*r.norm_share:.3f} | {r.norm_share_delta_pp:+.3f} |')
    lines += ['', '## 분포 및 클래스별 결과','', '![norm 기여율 분포](norm_share_distribution.png)','',
        '[50개 클래스별 평균·절대 크기·상위 20%·기여율 PDF](all_50_classes.pdf)','',
        '![signed 평균 변화](signed_mean_change.png)','', '![상위 20% 크기 변화](tail_change.png)','', '![norm 기여율 변화](share_change.png)','',
        '## 파일과 검증','',
        '`per_class_mode.csv`: 5,000개 class×w×mode 행의 원 통계·변화·기여율 분위수. `summary_by_mode.csv`: 동일 가중치 클래스 평균. `per_class_norm.csv`, `summary_norm.csv`: 절대 20차원 norm. `pooled_norm_share_distribution.csv`: 전체 샘플 기여율 분위수. `projections/`: 모든 원본 top-20 투영값. `manifest.json`: 입력 경로·크기·mtime, 정의, 수치 검증.',
        '250개 final.npy의 shape와 모든 값의 유한성, eigenvalue 순서·양수, basis 직교 오차, 각 파일 첫 3개 샘플의 float64 투영 대비 오차, 존재하는 metadata의 class/w/N, 샘플별 기여율 합=1을 확인했다. 누락된 metadata는 추정하지 않고 manifest에 표시했다.',
        f'클래스 목록: {", ".join(str(s["class_idx"]) for s in audits)}','',
        '재현: 프로젝트 루트에서 `.venv/bin/python Linear_CFG/edm/top20_cfg_statistics/analyze.py`. 입력 signature가 일치하는 투영 캐시만 재사용한다.','']
    (out/'REPORT_KO.md').write_text('\n'.join(lines))
    print(ns.to_string(index=False),flush=True)
    print('Complete:',out,flush=True)


if __name__ == '__main__':
    main()
