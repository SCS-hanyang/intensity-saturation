#!/usr/bin/env python3
"""All paired samples: signed RIS change versus top-mode magnitude change."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_cfg_weight_signed_ris_balance import valid_cache, WEIGHTS

R=Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_all_ris_zero_threshold.py').parent/'results'
OUT=R/'all_ris_zero_threshold_scatter'


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--min-change-pp',type=float,default=0.)
    args=parser.parse_args()
    threshold=args.min_change_pp
    if not np.isfinite(threshold) or threshold<0 or threshold>=100:
        raise ValueError('Minimum change must be finite and in [0,100).')
    if threshold:
        OUT=R/f'all_ris_{threshold:g}pp_threshold_scatter'
    OUT.mkdir(exist_ok=True)
    classes=json.loads((R/'sample_ris_mode_changes/manifest.json').read_text())['available_classes']
    assert len(classes)==50
    blocks=[]
    for c in classes:
        cache=R/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz'
        assert valid_cache(cache,c,WEIGHTS,.95)
        with np.load(cache) as d:a=d['absolute_count'][:2].astype(np.int64)
        path=R/'empirical_cfg_arrows/projections'/f'class_{c:03d}.npz'
        if not path.exists():path=R/'empirical_ris_accuracy_50classes/projections'/f'class_{c:03d}.npz'
        with np.load(path) as d:
            seeds=d['seeds'];p1=d['w1'];p2=d['w2']
            if p1.ndim==2:p1,p2=p1[:,0],p2[:,0]
        np.testing.assert_array_equal(seeds,np.arange(10000))
        assert a.shape==(2,len(p1)) and p1.shape==p2.shape
        blocks.append(pd.DataFrame(dict(class_idx=c,seed=seeds,ris_w1_pct=100*a[0]/4096,
            ris_w2_pct=100*a[1]/4096,delta_ris_pp=100*(a[1]-a[0])/4096,
            magnitude_w1=abs(p1),magnitude_w2=abs(p2),delta_magnitude=abs(p2)-abs(p1))))
    df=pd.concat(blocks,ignore_index=True)
    assert len(df)==500000 and not df.duplicated(['class_idx','seed']).any()
    x=df.delta_ris_pp.to_numpy();y=df.delta_magnitude.to_numpy()
    assert np.isfinite(x).all() and np.isfinite(y).all()
    # Reproduce the existing unfiltered 10 pp counts as a consistency check.
    previous=pd.read_csv(R/'sample_ris_mode_changes_thresholds_all_ris/summary.csv')
    row=previous[(previous.threshold_pp==10)&(previous['group']=='all')].iloc[0]
    selected=abs(x)>=10
    assert selected.sum()==row.n and ((x*y>0)&selected).sum()==row.correct
    df=df[abs(df.delta_ris_pp)>=threshold].copy()
    x=df.delta_ris_pp.to_numpy();y=df.delta_magnitude.to_numpy()
    if threshold in previous.threshold_pp.values:
        reference=previous[(previous.threshold_pp==threshold)&(previous['group']=='all')].iloc[0]
        assert len(df)==reference.n and (x*y>0).sum()==reference.correct
    pearson=float(pearsonr(x,y).statistic);spearman=float(spearmanr(x,y).statistic)
    summary=dict(n_classes=50,n_pairs=len(df),min_absolute_delta_ris_pp=threshold,
        pearson_r=pearson,spearman_rho=spearman,n_increase=int((x>0).sum()),
        n_decrease=int((x<0).sum()),n_unchanged=int((x==0).sum()),
        ris_filter='none',magnitude='abs(u_c1.T @ raw generated image)',
        x='100*(RIS_pixels_w2-RIS_pixels_w1)/4096',y='magnitude_w2-magnitude_w1')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    df.to_csv(OUT/'samples.csv.gz',index=False,compression='gzip')
    fig,ax=plt.subplots(figsize=(9,6.8))
    # Deterministic random draw order, retaining every point.
    order=np.random.default_rng(20260909).permutation(len(df))
    ax.scatter(x[order],y[order],s=2,alpha=.055,color='#1768ac',edgecolors='none',rasterized=True)
    ax.axhline(0,color='0.4',lw=.8);ax.axvline(0,color='0.4',lw=.8)
    ax.set_xlabel('RIS area change w2 - w1 (percentage points)')
    ax.set_ylabel(r'Top-mode magnitude change $|u_{c,1}^{\top}x_{w2}|-|u_{c,1}^{\top}x_{w1}|$')
    ax.set_title(f'All RIS: no color filter; |RIS area change| >= {threshold:g} pp\n'
        f'50 classes; N={len(df):,}; Pearson r={pearson:.4f}; Spearman rho={spearman:.4f}')
    ax.grid(alpha=.15)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(OUT/f'delta_ris_vs_delta_magnitude.{ext}',dpi=220)
    plt.close(fig)
    (OUT/'REPORT_KO.md').write_text(
        f'# 전체 RIS: 최소 절대 변화 {threshold:g} pp scatter\n\n'
        f'50개 클래스, w1/w2 동일 seed 500,000쌍 중 |ΔRIS|≥{threshold:g} pp인 {len(df):,}쌍. 단색 필터 없음. 증가 및 감소 양쪽을 포함한다.\n\n'
        '- x축: ΔRIS=100(A_w2−A_w1)/4096, A는 모든 RGB 절댓값이 0.95를 넘는 픽셀 수.\n'
        '- y축: |u_c,1ᵀx_w2|−|u_c,1ᵀx_w1|. 기존과 동일한 클래스 top eigenvector, raw 생성 이미지, 평균 중심화 없음.\n'
        f'- Pearson r: **{pearson:.6f}**\n- Spearman ρ: **{spearman:.6f}**\n'
        f'- RIS 증가 {summary["n_increase"]:,}쌍, 감소 {summary["n_decrease"]:,}쌍, 변화 없음 {summary["n_unchanged"]:,}쌍.\n\n'
        '모든 점을 표시했고 축 범위 자르기나 다운샘플링은 하지 않았다. seed·shape·유한값을 확인하고 기존 전체 RIS 10 pp의 선택 수와 정답 수를 재현했다. 상관은 전체 샘플을 합친 관측 상관이다.\n\n'
        '![scatter](delta_ris_vs_delta_magnitude.png)\n\n'
        '[PDF](delta_ris_vs_delta_magnitude.pdf), [전체 샘플 CSV.gz](samples.csv.gz), [요약](summary.json)\n\n'
        f'재현: `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/plot_all_ris_zero_threshold.py --min-change-pp {threshold:g}`\n')
    print(json.dumps(summary,indent=2),flush=True)
    print(OUT,flush=True)


if __name__=='__main__':main()
