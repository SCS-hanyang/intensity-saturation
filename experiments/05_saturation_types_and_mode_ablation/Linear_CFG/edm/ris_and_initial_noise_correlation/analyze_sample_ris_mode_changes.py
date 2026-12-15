#!/usr/bin/env python3
"""Paired image RIS changes >=10 pp versus top-mode magnitude changes."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_cfg_weight_signed_ris_balance import discover_common_classes, one_color_dominant_mask, valid_cache, WEIGHTS
from plot_cfg_weight_projection_ris_arrows import DATA_ROOT, load_mean, load_modes
import evaluate_empirical_ris_accuracy as empirical

R = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_sample_ris_mode_changes.py').parent / 'results'
OUT = R / 'sample_ris_mode_changes'


def correlation(x, y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
        return float('nan'),float('nan')
    return float(pearsonr(x,y).statistic),float(spearmanr(x,y).statistic)


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-one-color',action='store_true',help='Require min(B,W)=0 and max(B,W)>0.')
    args=parser.parse_args()
    if args.strict_one_color:
        OUT=R/'sample_ris_mode_changes_strict_one_color'
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    classes=discover_common_classes(DATA_ROOT,(1.,2.))
    w1_classes=discover_common_classes(DATA_ROOT,(1.,))
    missing=sorted(set(w1_classes)-set(classes))
    assert classes
    ref=json.loads((DATA_ROOT/'class_523/cfg_samples/config.json').read_text())
    blocks=[]; counts=[]
    for c in classes:
        root=DATA_ROOT/f'class_{c}'
        config=root/'cfg_samples/config.json'
        if config.exists():
            cfg=json.loads(config.read_text())
        else:
            assert c in (534,535,555)
            cfg=ref
        seeds=np.arange(cfg['seed_offset'],cfg['seed_offset']+cfg['n_samples'])
        p1,p2=empirical.projections(c,seeds)
        cache=R/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz'
        if valid_cache(cache,c,WEIGHTS,.95):
            with np.load(cache) as d:
                a,w,b=[d[k][:2].astype(np.int64) for k in ('absolute_count','white_count','black_count')]
        else:
            arrays=[]
            for weight in (1,2):
                images=np.load(root/f'cfg_samples/cfg/w{weight}/final.npy',mmap_mode='r')
                result=np.empty((3,len(seeds)),dtype=np.int64)
                for start in range(0,len(seeds),256):
                    x=np.asarray(images[start:start+256],dtype=np.float32)
                    for j,mask in enumerate([np.all(abs(x)>.95,axis=1),np.all(x>.95,axis=1),np.all(x<-.95,axis=1)]):
                        result[j,start:start+len(x)]=mask.sum((1,2))
                arrays.append(result)
            a,w,b=np.stack(arrays).transpose(1,0,2)
        assert a.shape==(2,len(seeds))
        # Recheck actual pixels, independent of the saturation count cache.
        ids=np.linspace(0,len(seeds)-1,19,dtype=int)
        for wi,weight in enumerate((1,2)):
            images=np.load(root/f'cfg_samples/cfg/w{weight}/final.npy',mmap_mode='r')
            assert images.shape==(len(seeds),3,64,64)
            x=np.asarray(images[ids],dtype=np.float32)
            for count,mask in [(a,np.all(abs(x)>.95,axis=1)),(w,np.all(x>.95,axis=1)),(b,np.all(x<-.95,axis=1))]:
                np.testing.assert_array_equal(count[wi,ids],mask.sum((1,2)))
        dominant=one_color_dominant_mask(w,b,.05)
        if args.strict_one_color:
            dominant=(np.minimum(w,b)==0)&(np.maximum(w,b)>0)
        eligible=dominant.any(axis=0)
        delta=a[1]-a[0]
        # Exact 10 pp boundary: integer pixel change must be >=410 on 64x64.
        selected=eligible & (np.abs(delta)*100 >= 10*4096)
        assert np.array_equal(np.abs(delta)*100>=10*4096,np.abs(delta)>=410)
        basis,_=load_modes(root/'covariance.pt')
        mu_proj=float(load_mean(root/'mean.pt')@basis[:,0].astype(float))
        frame=pd.DataFrame(dict(class_idx=c,seed=seeds[selected],
            one_color_w1=dominant[0,selected],one_color_w2=dominant[1,selected],
            black_pixels_w1=b[0,selected],white_pixels_w1=w[0,selected],
            black_pixels_w2=b[1,selected],white_pixels_w2=w[1,selected],
            ris_pixels_w1=a[0,selected],ris_pixels_w2=a[1,selected],
            ris_w1_pct=100*a[0,selected]/4096,ris_w2_pct=100*a[1,selected]/4096,
            delta_ris_pp=100*delta[selected]/4096,
            coefficient_w1=p1[selected],coefficient_w2=p2[selected],
            centered_coefficient_w1=p1[selected]-mu_proj,centered_coefficient_w2=p2[selected]-mu_proj))
        for prefix,col in [('', 'coefficient'),('centered_','centered_coefficient')]:
            frame[prefix+'magnitude_w1']=abs(frame[col+'_w1'])
            frame[prefix+'magnitude_w2']=abs(frame[col+'_w2'])
            dy=frame[prefix+'magnitude_w2']-frame[prefix+'magnitude_w1']
            frame[prefix+'delta_magnitude']=dy
            frame[prefix+'correct']=frame.delta_ris_pp*dy>0
            frame[prefix+'tie']=dy==0
        frame['area_change']=np.where(frame.delta_ris_pp>0,'increase','decrease')
        blocks.append(frame)
        counts.append(dict(class_idx=c,n_pairs=len(seeds),one_color_either=int(eligible.sum()),
            one_color_both=int(dominant.all(axis=0).sum()),selected=int(selected.sum())))
        print(f'[class {c:03d}] eligible={eligible.sum()} selected={selected.sum()}',flush=True)
    df=pd.concat(blocks,ignore_index=True)
    assert not df.duplicated(['class_idx','seed']).any()
    assert (abs(df.delta_ris_pp)>=10).all() and (df.one_color_w1|df.one_color_w2).all()
    df.to_csv(OUT/'selected_samples.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'selection_per_class.csv',index=False)
    summaries=[]; per_class=[]
    for prefix in ('','centered_'):
        mode='raw' if not prefix else 'class_centered'
        for group,g in [('all',df),('increase',df[df.delta_ris_pp>0]),('decrease',df[df.delta_ris_pp<0]),('both_one_color',df[df.one_color_w1&df.one_color_w2])]:
            x=g.delta_ris_pp.to_numpy(); y=g[prefix+'delta_magnitude'].to_numpy()
            pearson,spearman=correlation(x,y)
            k=int(g[prefix+'correct'].sum()); tie=int(g[prefix+'tie'].sum())
            summaries.append(dict(mode=mode,group=group,n=len(g),correct=k,incorrect=len(g)-k,
                ties=tie,accuracy_pct=100*k/len(g) if len(g) else np.nan,pearson_r=pearson,spearman_rho=spearman))
        for c,g in df.groupby('class_idx'):
            pearson,spearman=correlation(g.delta_ris_pp.to_numpy(),g[prefix+'delta_magnitude'].to_numpy())
            per_class.append(dict(class_idx=c,mode=mode,n=len(g),correct=int(g[prefix+'correct'].sum()),
                accuracy_pct=100*g[prefix+'correct'].mean(),pearson_r=pearson,spearman_rho=spearman))
    s=pd.DataFrame(summaries); pc=pd.DataFrame(per_class)
    s.to_csv(OUT/'summary.csv',index=False); pc.to_csv(OUT/'per_class_metrics.csv',index=False)
    # Pearson after class centering checks whether pooling class offsets drives association.
    within=[]
    for prefix in ('','centered_'):
        cols=['delta_ris_pp',prefix+'delta_magnitude']
        residual=df[cols]-df.groupby('class_idx')[cols].transform('mean')
        r,rho=correlation(residual.iloc[:,0].to_numpy(),residual.iloc[:,1].to_numpy())
        within.append(dict(mode='raw' if not prefix else 'class_centered',within_class_pearson=r,within_class_spearman=rho))
    pd.DataFrame(within).to_csv(OUT/'within_class_correlations.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    for ax,prefix,title in zip(axes,('','centered_'),('Raw top-mode magnitude','Class-centered top-mode magnitude')):
        correct=df[prefix+'correct']
        for flag,color,label in [(False,'#d55e00','Incorrect'),(True,'#0072b2','Correct')]:
            g=df[correct==flag]
            ax.scatter(g.delta_ris_pp,g[prefix+'delta_magnitude'],s=5,alpha=.22,color=color,label=f'{label} (n={len(g):,})',rasterized=True,edgecolors='none')
        row=s[(s['mode']==('raw' if not prefix else 'class_centered'))&(s['group']=='all')].iloc[0]
        ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8)
        ax.set_xlabel('RIS area change w2 - w1 (percentage points)')
        ax.set_ylabel('Top-mode magnitude change w2 - w1')
        ax.set_title(f'{title}\nPearson r={row.pearson_r:.3f}; Spearman rho={row.spearman_rho:.3f}; accuracy={row.accuracy_pct:.1f}%')
        ax.legend(markerscale=3,loc='best');ax.grid(alpha=.12)
    filter_label='strict one-color (minority=0)' if args.strict_one_color else 'one-color (minority/majority<5%)'
    fig.suptitle(f'{len(classes)} available classes; {filter_label} at w1 OR w2; |RIS change| >= 10 pp\n{len(df):,} paired samples; no downsampling or axis trimming')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(OUT/f'scatter_ris_vs_top_mode.{ext}',dpi=200)
    plt.close(fig)
    lines=['# 샘플별 RIS 면적 변화와 top eigenmode magnitude 변화','',
        f'사용자 확인에 따라 w1과 w2가 모두 존재하는 **{len(classes)}개 클래스**를 분석했다. 최초 60개 목록 중 w2가 없어 제외된 클래스: {missing}.','',
        f'총 {sum(c["n_pairs"] for c in counts):,}쌍 → w1 또는 w2에서 단색 우세 {sum(c["one_color_either"] for c in counts):,}쌍 → 실제 RIS 면적 변화 ≥10 pp **{len(df):,}쌍**.','',
        '## 정의','',
        '- 동일 class·seed의 w1/w2 final.npy 원본 이미지. 단색 우세 D: max(B,W)>0 및 min(B,W)<0.05 max(B,W). B/W는 RGB 모두 <−0.95 / >0.95인 픽셀 수.',
        '- 선택: (D_w1 OR D_w2) AND |100(A_w2−A_w1)/4096|≥10. A는 모든 RGB 절댓값 >0.95인 픽셀 수. 64×64에서 최소 410픽셀 변화다.',
        '- 면적은 두 weight의 실제 A를 그대로 비교한다. 한쪽이 단색 조건을 벗어났다고 그 면적을 0으로 만들지 않는다.',
        '- 주 지표: p_w=u_c,1ᵀx_w, magnitude=|p_w|, delta=|p_w2|−|p_w1|. 기존 클래스 covariance의 저장된 top eigenvector를 고정한다. 초기 noise 성분이 아닌 생성 이미지 성분이다.',
        '- 보조 지표: |u_c,1ᵀ(x_w−μ_c)|. 양쪽 weight 모두 같은 기존 클래스 평균 μ_c로 중심화한다.',
        '- 정답: ΔRIS·Δmagnitude>0. magnitude 변화 0은 동률이며 오답 수에 포함한다. 샘플별 가중이며 클래스별 수가 다르다.',
        '- Pearson은 선형 상관, Spearman은 순위 상관. 증가/감소 집단을 따로 분석하고 클래스별·클래스 내 중심화 결과도 저장했다. 선택된 |ΔRIS|≥10 pp 표본에 대한 상관이며 전체 이미지 또는 인과관계로 일반화하지 않는다.','',
        '## 정답 및 상관관계','',
        '| 성분 | 집단 | 샘플 | 정답 | 오답 | 정답률 | Pearson r | Spearman ρ |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in s.itertuples():
        lines.append(f'| {row.mode} | {row.group} | {row.n:,} | {row.correct:,} | {row.incorrect:,} | {row.accuracy_pct:.2f}% | {row.pearson_r:.4f} | {row.spearman_rho:.4f} |')
    lines+=['','## 클래스 내 상관','']
    for row in within:lines.append(f'- {row["mode"]}: 클래스별 ΔRIS와 Δmagnitude 평균을 각각 제거한 Pearson r={row["within_class_pearson"]:.4f}.')
    lines+=['','## 산출물 및 검증','',
        '![scatter](scatter_ris_vs_top_mode.png)','',
        '- [선택된 모든 샘플·성분·판정](selected_samples.csv), [요약](summary.csv), [클래스별 선택 수](selection_per_class.csv), [클래스별 정답·상관](per_class_metrics.csv).',
        '- 각 class·weight 원본 이미지 19개에서 투영값 및 A/W/B 픽셀 수를 캐시와 대조했다. seed 순서·shape·선택 조건·중복 없음·410픽셀 경계를 확인했다.',
        '- 추가 534/535/555 seed 설정은 기존 generate_cfg_final_next3.py의 class_523 reference를 사용했다.',
        '- 재현: `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_sample_ris_mode_changes.py`','']
    report='\n'.join(lines)
    if args.strict_one_color:
        report=report.replace('min(B,W)<0.05 max(B,W)','min(B,W)=0')
        report=report.replace('analyze_sample_ris_mode_changes.py`','analyze_sample_ris_mode_changes.py --strict-one-color`')
        report=report.replace('# 샘플별 RIS', '# 반대 색 saturation 픽셀 0개: 샘플별 RIS')
    (OUT/'REPORT_KO.md').write_text(report)
    (OUT/'manifest.json').write_text(json.dumps(dict(initial_requested_classes=60,approved_scope='available 50 classes',available_classes=classes,
        missing_w2_classes=missing,weights=[1,2],threshold=.95,one_color_rule='min(B,W)=0 and max(B,W)>0' if args.strict_one_color else 'min(B,W)<0.05 max(B,W) and max(B,W)>0',min_area_change_pp=10,
        one_color_selection='w1 OR w2',area='actual absolute RGB RIS at both weights; no zeroing',selected_samples=len(df)),indent=2)+'\n')
    print(s.to_string(index=False));print(OUT/'REPORT_KO.md')


if __name__=='__main__':main()
